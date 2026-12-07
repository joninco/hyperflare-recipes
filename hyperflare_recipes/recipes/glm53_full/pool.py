# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Attention pages and continuation rows of GLM 5.3 requests on one rank.

Each decoder layer stores 256 rank-local records per page, with a 656-byte
latent record and, for layers with an indexer, a 132-byte index key at each
slot. Across W decode context ranks, a page covers 256 * W interleaved global
positions. A continuation row stores each region's partial page, the final
normalized hidden state, and the consumed token count.
"""

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist

from ignition.components.state import StateLayout

from hyperflare_recipes.components.paged_state import PagedStateStorage

from .attention import PAGE_RECORDS, PAGE_TOKENS, RECORD_BYTES
from .dcp import require_contiguous_peer_cache, validate_peer_addresses
from .indexer import INDEX_RECORD_BYTES


def page_specs(config, *, draft=False):
    """Name and byte shape of every region of one page.

    The draft layer's regions are named `draft.*`: state maintenance of graphs
    that run without the draft layer leaves regions of that prefix untouched.
    """
    for index in range(config.layers + int(draft)):
        owner = "draft" if index == config.draft_layer else f"layer{index}"
        yield f"{owner}.latent", (PAGE_TOKENS * RECORD_BYTES,)
        if config.selects(index):
            yield f"{owner}.indexer", (PAGE_TOKENS * INDEX_RECORD_BYTES,)


def page_bytes(config, *, draft=False):
    return sum(shape[0] for _, shape in page_specs(config, draft=draft))


def continuation_layout(config, *, draft=False):
    regions = [
        (name, (2, *shape) if name.startswith("draft.") else shape, torch.uint8)
        for name, shape in page_specs(config, draft=draft)
    ]
    regions.extend((("last_hidden", (config.hidden,), torch.bfloat16), ("consumed_tokens", (1,), torch.int64)))
    return StateLayout.from_specs(regions)


class ImportedCacheMappings:
    """Own the remote latent and index-key mappings opened for a context group."""

    def __init__(self, peer_storage, context):
        self.peer_storage = peer_storage
        # Track each imported mapping by identity so closing one owner never unmaps a replacement opened at a reused address.
        tables = torch.stack((*context.peers.values(), *context.index_peers.values())).tolist()
        remote_pointers = {pointer for table in tables for rank, pointer in enumerate(table)
                           if rank != context.shards.rank}
        self.mappings = {pointer: peer_storage.imported_mappings[pointer] for pointer in remote_pointers
                         if pointer in peer_storage.imported_mappings}

    def close(self):
        for pointer, mapping in self.mappings.items():
            if self.peer_storage.imported_mappings.get(pointer) is mapping:
                self.peer_storage.cudaIpcCloseMemHandle(pointer)
        self.mappings.clear()


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    storage: object | None = None
    min_model_pages: int | None = None

    @classmethod
    def for_model(cls, config, slots, pages, device, *, draft=False, **storage):
        pool = cls.allocate(continuation_layout(config, draft=draft), page_specs(config, draft=draft), slots, pages,
                            device, **storage)
        return replace(pool, storage=storage.get("storage"), min_model_pages=pages)

    def partial_pages(self):
        return tuple((name, tensor) for name, tensor in self.pages.items() if not name.startswith("draft."))

    def draft_pages(self):
        return tuple((name, tensor) for name, tensor in self.pages.items() if name.startswith("draft."))

    def _owner(self, layer):
        """Region prefix of a layer; the draft layer follows the target layers."""
        targets = sum(name.startswith("layer") and name.endswith(".latent") for name in self.pages)
        return "draft" if layer == targets and "draft.latent" in self.pages else f"layer{layer}"

    def latent(self, layer):
        """Latent records of one layer as four 64-record blocks per page."""
        return self.pages[self._owner(layer) + ".latent"].view(-1, PAGE_RECORDS, RECORD_BYTES)

    def index(self, layer):
        """Index keys of one layer as four planar 64-record blocks per page, or None without an indexer."""
        pages = self.pages.get(self._owner(layer) + ".indexer")
        return None if pages is None else pages.view(-1, PAGE_RECORDS * INDEX_RECORD_BYTES)

    def share_layer_pages(self, storage, group, kind):
        """Every rank's address of each layer's 'latent' or 'indexer' page pool, [world] int64 keyed by
        decoder layer, or by 'draft' for the draft layer."""
        names = [name for name in self.pages if name.endswith("." + kind)]
        for name in names:
            require_contiguous_peer_cache(self.pages[name])
        rank, world = dist.get_rank(group), dist.get_world_size(group)
        tables = {}
        for name, pointers in self.share_named_pages(storage, group, names).items():
            validate_peer_addresses(pointers, self.pages[name], rank, world)
            owner = name.split(".")[0]
            tables[owner if owner == "draft" else int(owner.removeprefix("layer"))] = pointers
        return tables
