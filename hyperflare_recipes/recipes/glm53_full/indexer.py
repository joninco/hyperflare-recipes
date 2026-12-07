# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Select up to 2048 causal positions for each GLM 5.3 sparse attention query.

The index query and key both rotate the first 64 checkpoint dimensions and
store them in the last 64 FP8 lanes. Prefill and decode share that layout so
each query can score keys written by either graph.
"""

import torch
from b12x.attention import dsa_indexer

from ignition.preparation.tuning import register_finalizer

from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.glm_mla_cache import quantize_glm_index_query, store_glm_index_key
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rotary import PreparedRotaryAngles

from .attention import PAGE_RECORDS, PAGE_TOKENS, QUERY_RANK, TOPK, AttentionMetadata, ExampleBuffers, Selection
from .dcp import (
    ContextShards, global_records, pull_keys, validate_key_slab, validate_latent_slab, validate_prefill_marks,
    validate_prefill_slab_presence,
)

INDEX_HEADS, INDEX_WIDTH, INDEX_RECORD_BYTES = 32, 128, 132
SELECT_ROWS = 128
_K_NORM_EPS = 1e-6


def index_page_table(block_table):
    """Expand each model page into four index pages and keep unassigned entries at -1."""
    count = PAGE_TOKENS // PAGE_RECORDS
    blocks = block_table.unsqueeze(-1)
    pages = blocks * count + torch.arange(count, dtype=blocks.dtype, device=blocks.device)
    return torch.where(blocks >= 0, pages, -1).flatten(1)


def index_tables(block_table, requests, *, mode="decode", shards=ContextShards()):
    """Return index pages by request and by token row, sharing storage for single-request prefill."""
    by_request = index_page_table(block_table) if shards.world == 1 else shards.index_pages(block_table)
    if mode == "prefill":
        if by_request.shape[0] != 1:
            raise ValueError("GLM 5.3 prefill indexes the pages of one request")
        return by_request, by_request.expand(requests.numel(), -1)
    if by_request.shape[0] == 1 and requests.numel() == 1:
        return by_request, by_request
    return by_request, by_request[requests.long()]


def slab_index_table(blocks, positions, visible, page_count, world):
    """Return assigned slab pages in position order and each query's visible token count within them."""
    if positions.numel() == 0 or page_count == 0:
        return (torch.full((1, page_count), -1, dtype=torch.int32, device=blocks.device),
                torch.zeros_like(visible, dtype=torch.int32))
    pages = torch.arange(page_count, dtype=torch.int32, device=blocks.device)
    logical = pages // (world * PAGE_TOKENS // PAGE_RECORDS)
    # Slab pages past the request's table read the appended unassigned entry.
    padded = torch.nn.functional.pad(blocks, (0, 1), value=-1)
    assigned = ((padded[logical.clamp_max(blocks.numel())] >= 0)
                & (pages.to(torch.int64) <= positions.max() // PAGE_RECORDS))

    # The packed prefill scorer ranks a contiguous prefix. Keep holes outside that prefix even when
    # it enumerates a short row without scoring. Physical output slots refer back to the slab.
    prefix = torch.nn.functional.pad(assigned.cumsum(0, dtype=torch.int32), (1, 0))
    # prefix[i] counts assigned pages before i. Unassigned pages occupy the remaining columns.
    destinations = torch.where(assigned, prefix[:-1], prefix[-1] + pages - prefix[:-1])
    table = torch.empty_like(pages).scatter_(0, destinations.long(), pages.masked_fill(~assigned, -1))
    end = visible.clamp(0, page_count * PAGE_RECORDS).to(torch.int32)
    full_pages = end // PAGE_RECORDS
    tail = torch.where(assigned[full_pages.clamp_max(page_count - 1)], end % PAGE_RECORDS, 0)
    return table[None], prefix[full_pages] * PAGE_RECORDS + tail


def selection_pages(tables, row_pages, mode):
    """Expose one shared table for a prefill slice or one contiguous table per decode row."""
    if mode == "prefill":
        return tables[:1].expand(row_pages.shape[0], -1)
    if not row_pages.is_contiguous():
        raise ValueError("GLM 5.3 decode selection requires contiguous per-row index page tables")
    return row_pages


def selected_records(logical, positions, pages):
    """Map causal selections on assigned pages to physical records in logical token order."""
    page_index = logical // PAGE_RECORDS
    live = (logical >= 0) & (logical <= positions[:, None]) & (page_index < pages.shape[1])
    page = pages.gather(1, page_index.clamp(0, pages.shape[1] - 1).long())
    live &= page >= 0
    records = torch.where(live, page * PAGE_RECORDS + logical % PAGE_RECORDS, -1)
    order = logical.masked_fill(~live, torch.iinfo(logical.dtype).max).sort(dim=1).indices
    return Selection(records.gather(1, order).to(torch.int32), live.sum(1, dtype=torch.int32))


class PreparedIndexer:
    """Write this layer's planar FP8 index keys and score them with FP32 head weights."""

    def __init__(self, weights, query_residual, index_key, index_weights, metadata: AttentionMetadata, cache,
                 angles: PreparedRotaryAngles, *, mode, session, name, workspace,
                 buffers: ExampleBuffers | None = None, cache_only=False, context=None, layer=None,
                 min_model_pages=None, storage=None):
        rows, device = query_residual.shape[0], query_residual.device
        if (query_residual.shape != (rows, QUERY_RANK) or index_key.shape != (rows, INDEX_WIDTH)
                or index_weights.shape != (rows, INDEX_HEADS)):
            raise ValueError("GLM 5.3 index rows require 2048 query channels, 128 key channels, and 32 head weights")
        if index_weights.dtype != torch.float32:
            raise ValueError("GLM 5.3 index head weights must retain FP32 projection precision")
        if weights["indexer.wq_b"].shape != (INDEX_HEADS * INDEX_WIDTH, QUERY_RANK):
            raise ValueError("GLM 5.3 index queries require a [4096, 2048] projection")
        if mode not in ("decode", "prefill"):
            raise ValueError("GLM 5.3 index selection mode must be decode or prefill")
        self.shards = ContextShards() if context is None else context.shards
        self.min_model_pages = getattr(context, "min_model_pages", None) if min_model_pages is None else min_model_pages
        self.storage = getattr(context, "storage", None) if storage is None else storage
        self.shards.validate_cache(cache, (PAGE_RECORDS * INDEX_RECORD_BYTES,), device, alignment=16,
                                   min_model_pages=self.min_model_pages, storage=self.storage)
        self.slab_pages = context.slab_positions // PAGE_RECORDS if context is not None and mode == "prefill" else 0
        self.peers = None
        if self.slab_pages:
            self.peers = context.index_peers[layer].clone()
            self.shards.rebind_peers(self.peers, cache, None, alignment=16)
        self.weights, self.cache, self.mode = weights, cache, mode
        self.gather = None
        self.projection, self.bounds, self.selectors = None, (), {}
        if cache_only:
            return

        buffers = ExampleBuffers(device) if buffers is None else buffers
        self.projection = UnquantizedProjection(
            query_residual, weights["indexer.wq_b"], buffers("indexer.query", rows, INDEX_HEADS * INDEX_WIDTH),
            session=session, name=f"{name}.wq_b")
        width = metadata.block_table.shape[1] * (PAGE_TOKENS // PAGE_RECORDS)
        if self.slab_pages:
            width = self.slab_pages
            cache = buffers("indexer.key_slab", width, PAGE_RECORDS * INDEX_RECORD_BYTES, dtype=torch.uint8)
        merge = context is not None and mode == "decode"
        if merge:
            # Each int64 candidate occupies four columns of the BF16 gather.
            self.gather = PreparedAllGather(
                buffers("indexer.candidates", rows, TOPK * 4),
                buffers("indexer.gathered", rows, self.shards.world * TOPK * 4),
                runtime=context.candidates, session=session, coordinator=context.coordinator,
                name=f"{name}.candidates")
        step = SELECT_ROWS if mode == "prefill" else rows
        self.bounds = tuple((start, min(start + step, rows)) for start in range(0, rows, step))
        for start, end in self.bounds:
            count = end - start
            if count in self.selectors:
                continue
            pages = buffers("indexer.pages", 1 if mode == "prefill" else count, width, dtype=torch.int32)
            caps = dsa_indexer.Caps(
                device=device, num_q_heads=INDEX_HEADS, max_q_rows=count, max_page_table_width=width,
                output_index_space="physical" if self.slab_pages else "logical",
                topk=TOPK, mode=mode, supertile_k=min(131072, width * PAGE_RECORDS) if mode == "prefill" else 0)
            self.selectors[count] = PreparedSparseIndexer(
                buffers("indexer.q_fp8", count, INDEX_HEADS, INDEX_WIDTH, dtype=torch.float8_e4m3fn),
                buffers("indexer.weights", count, INDEX_HEADS, dtype=torch.float32), cache,
                pages.expand(count, -1) if mode == "prefill" else pages,
                buffers("indexer.lengths", count, dtype=torch.int32), None,
                buffers("indexer.selected", count, TOPK, dtype=torch.int32),
                caps=caps, session=session, name=f"{name}.select{count}", workspace=workspace,
                scores=buffers("indexer.scores", count, TOPK, dtype=torch.float32) if merge else None)

    def rebind_pages(self, cache, *, peers=None, storage=None):
        """Bind the index-key cache and refresh prefill peer addresses when its allocation moves."""
        self.shards.validate_cache(cache, (PAGE_RECORDS * INDEX_RECORD_BYTES,), self.cache.device, alignment=16,
                                   min_model_pages=self.min_model_pages,
                                   storage=self.storage if storage is None else storage)
        if self.peers is not None:
            self.shards.rebind_peers(self.peers, cache, peers, alignment=16)
        if not self.slab_pages:
            for selector in self.selectors.values():
                selector.rebind_cache(cache)
        self.cache = cache
        if storage is not None:
            self.storage = storage

    def _release_slab(self):
        for selector in self.selectors.values():
            selector.inputs["index_k_cache"] = None

    def functional(self, *, session):
        if self.projection is not None:
            self.projection.functional(session=session)
        for selector in self.selectors.values():
            selector.functional(session=session)
        if self.gather is not None:
            self.gather.functional(session=session)
        if self.slab_pages:
            register_finalizer(session, self._release_slab)
        return self

    def store(self, index_key, metadata, angles, *, slabs=None):
        """Normalize, rotate, and store keys for rows with an assigned token slot."""
        validate_prefill_slab_presence(slabs, self.slab_pages)
        if slabs is not None:
            validate_key_slab(slabs.keys, min_pages=self.slab_pages, device=self.cache.device)
        rows = index_key.shape[0]
        weight, bias = self.weights["indexer.k_norm.weight"], self.weights["indexer.k_norm.bias"]
        store_glm_index_key(index_key, weight, bias, angles, metadata.record_slots(rows, self.shards),
                            self.cache, _K_NORM_EPS)
        if slabs is not None:
            store_glm_index_key(index_key, weight, bias, angles, metadata.positions[:rows].long().contiguous(),
                                slabs.keys, _K_NORM_EPS)

    def __call__(self, query_residual, index_key, index_weights, metadata, angles, *, slabs=None):
        validate_prefill_slab_presence(slabs, self.slab_pages)
        if slabs is not None:
            validate_key_slab(slabs.keys, min_pages=self.slab_pages, device=self.cache.device)
            validate_latent_slab(slabs.records, min_positions=self.slab_pages * PAGE_RECORDS, device=self.cache.device)
            validate_prefill_marks(slabs.marks, slabs.records)
        rows, device = query_residual.shape[0], query_residual.device
        query = self.projection(query_residual)
        q_fp8 = torch.empty((rows, INDEX_HEADS, INDEX_WIDTH), dtype=torch.float8_e4m3fn, device=device)
        scaled_weights = torch.empty((rows, INDEX_HEADS), dtype=torch.float32, device=device)
        quantize_glm_index_query(query, angles, index_weights, q_fp8, scaled_weights)
        self.store(index_key, metadata, angles, slabs=slabs)
        positions = metadata.positions[:rows]
        visible = (metadata.visible[:rows] if metadata.visible is not None
                   else (positions + 1).clamp(min=0).to(torch.int32))
        cache = self.cache
        if slabs is not None:
            cache = slabs.keys
            blocks = metadata.block_table[0]
            pull_keys(self.peers, blocks, positions[:1].long(), cache, self.shards)
            tables, visible = slab_index_table(blocks, positions, visible, self.slab_pages, self.shards.world)
            row_pages = tables.expand(rows, -1)
        else:
            tables, row_pages = (metadata.index_tables if metadata.index_tables is not None else
                                 index_tables(metadata.block_table, metadata.requests[:rows],
                                              mode=self.mode, shards=self.shards))

        def select(start, end):
            pages = selection_pages(tables, row_pages[start:end], self.mode)
            return self.selectors[end - start](q_fp8[start:end], scaled_weights[start:end], pages,
                                               visible[start:end], None, cache=cache)

        if self.gather is not None:
            visible = self.shards.local_tokens(visible).to(torch.int32)
            logical, scores = select(0, rows)
            packed = self.shards.pack_candidates(logical, scores)
            gathered = self.gather(packed.view(torch.bfloat16)).view(torch.int64)
            return Selection(*self.shards.merged_records(gathered.view(rows, self.shards.world, TOPK), positions,
                                                         metadata.pages_for_rows(rows), first=0))
        if len(self.bounds) == 1:
            selected = select(*self.bounds[0])
        else:
            selected = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
            for start, end in self.bounds:
                selected[start:end].copy_(select(start, end))
        if slabs is not None:
            return Selection(*global_records(selected, positions, marks=slabs.marks[:slabs.records.shape[0]]))
        return selected_records(selected, positions, row_pages[:rows])
