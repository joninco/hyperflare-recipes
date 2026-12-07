# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head-sharded GLM 5.3 attention over paged latent records.

Each 656-byte record contains 512 FP8 latent values, four FP32 scales, and
64 BF16 rotary key values. Each rank holds four 64-record kernel pages per
model page. Context-parallel ranks interleave positions across those pages.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from b12x.attention import sparse_mla

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tuning import register_finalizer

from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.glm_mla_cache import store_glm_latent
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA

from .dcp import (
    ContextShards, pull_marked, validate_latent_slab, validate_prefill_marks, validate_prefill_slab_presence,
)

RECORD_BYTES = 656
PAGE_RECORDS = 64
PAGE_TOKENS = 256
TOPK = 2048
QUERY_RANK, LATENT, ROTARY, NOPE, VALUE = 2048, 512, 64, 192, 256
INPUT_WIDTH = QUERY_RANK + LATENT + ROTARY
INDEX_WIDTH = 128


def rotary_frequencies(theta, device):
    """Return one persistent FP32 frequency per interleaved rotary pair."""
    pairs = ROTARY // 2
    return persistent_copy(1 / theta ** (torch.arange(pairs, dtype=torch.float32, device=device) / pairs))


@dataclass(frozen=True)
class AttentionMetadata:
    """Token placement and causal visibility shared across a forward's layers.

    Unmapped, inactive, and peer-owned positions have local slot -1. Sharded
    placement retains the model page table by token row for candidate merges.
    The index tables address 64-record kernel pages by request and by token
    row. Each global visible length includes the query itself.
    """

    positions: torch.Tensor
    token_slots: torch.Tensor
    requests: torch.Tensor
    block_table: torch.Tensor
    index_tables: tuple[torch.Tensor, ...] | None = None
    visible: torch.Tensor | None = None
    token_page_table: torch.Tensor | None = None

    @classmethod
    def for_positions(cls, positions, requests, block_table, *, shards, index_tables=None):
        """Resolve the physical slots shared by the latent and index-key writers for this rank."""
        if not isinstance(positions, torch.Tensor) or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("GLM 5.3 attention positions must be an int32 or int64 tensor")
        tables = None
        if shards.world == 1:
            position = positions.clamp(min=0)
            pages = block_table[requests, position // PAGE_TOKENS].long()
            slots = torch.where((positions >= 0) & (pages >= 0), pages * PAGE_TOKENS + position % PAGE_TOKENS, -1)
        else:
            positions = positions.long().contiguous()
            tables = (block_table.expand(positions.numel(), -1) if block_table.shape[0] == 1
                      else block_table[requests])
            slots = shards.record_slots(positions, tables)
        visible = (positions + 1).clamp(min=0).to(torch.int32)
        return cls(positions, slots, requests, block_table, index_tables, visible, tables)

    def pages_for_rows(self, rows):
        if self.token_page_table is not None:
            return self.token_page_table[:rows]
        return self.block_table[self.requests[:rows]]

    def record_slots(self, rows, shards):
        if shards.world > 1 and self.token_page_table is None:
            return shards.record_slots(self.positions[:rows], self.pages_for_rows(rows))
        return self.token_slots[:rows]

    @classmethod
    def allocate(cls, tokens, sequences, blocks, device):
        if min(tokens, sequences, blocks) <= 0:
            raise ValueError("GLM 5.3 attention metadata requires positive token, request, and page capacities")
        return cls(
            torch.full((tokens,), -1, dtype=torch.int64, device=device),
            torch.full((tokens,), -1, dtype=torch.int64, device=device),
            torch.zeros(tokens, dtype=torch.int32, device=device),
            torch.full((sequences, blocks), -1, dtype=torch.int32, device=device),
        )


class ExampleBuffers:
    """Share zeroed declaration operands across serial operator tuning calls."""

    def __init__(self, device):
        self.device = device
        self.tensors = {}

    def __call__(self, role, *shape, dtype=torch.bfloat16):
        return declaration_tensor(self.tensors, f"glm53_full.{role}", shape, dtype, self.device)

    def clear(self):
        self.tensors.clear()


class Selection(NamedTuple):
    """Per-row indices into the rank's cache or prefill slab, with the valid count for each row."""

    records: torch.Tensor
    lengths: torch.Tensor


class Projected(NamedTuple):
    """Normalized low-rank queries, absorbed queries, and optional indexer inputs."""

    query_residual: torch.Tensor
    absorbed: torch.Tensor
    index_key: torch.Tensor | None
    index_weights: torch.Tensor | None


class PreparedAttention:
    """Write latent records and compute one head partition's contribution to the residual."""

    def __init__(self, weights, source, metadata: AttentionMetadata, cache, angles: PreparedRotaryAngles, *,
                 heads, selects, eps, softmax_scale, mode, session, name, workspace, max_cache_pages=None,
                 buffers: ExampleBuffers | None = None, cache_only=False, context=None, layer=None,
                 min_model_pages=None, storage=None):
        rows = source.shape[0]
        width = INPUT_WIDTH + (INDEX_WIDTH if selects else 0)
        if source.shape != (rows, 6144) or source.dtype != torch.bfloat16:
            raise ValueError("GLM 5.3 attention requires BF16 input with 6144 columns")
        if mode not in ("decode", "prefill"):
            raise ValueError("GLM 5.3 attention mode must be decode or prefill")
        if (weights["input_proj"].shape != (width, 6144)
                or weights["q_b_proj"].shape != (heads * (NOPE + ROTARY), QUERY_RANK)
                or weights["key"].shape != (heads, NOPE, LATENT)
                or weights["value"].shape != (heads, LATENT, VALUE)
                or weights["o_proj"].shape != (6144, heads * VALUE)):
            raise ValueError("GLM 5.3 projection dimensions disagree with the attention head partition")
        if selects and weights["indexer.weights_proj"].shape != (32, 6144):
            raise ValueError("GLM 5.3 index head weights require a [32, 6144] projection")

        self.shards = ContextShards() if context is None else context.shards
        self.min_model_pages = getattr(context, "min_model_pages", None) if min_model_pages is None else min_model_pages
        self.storage = getattr(context, "storage", None) if storage is None else storage
        self.shards.validate_cache(cache, (PAGE_RECORDS, RECORD_BYTES), source.device, alignment=16,
                                   min_model_pages=self.min_model_pages, storage=self.storage)
        self.slab_positions = context.slab_positions if context is not None and mode == "prefill" else 0
        self.peers = None
        if self.slab_positions:
            self.peers = context.peers[layer].clone()
            self.shards.rebind_peers(self.peers, cache, None, alignment=16)
        self.weights, self.cache, self.angles = weights, cache, angles
        self.heads, self.selects, self.eps = heads, selects, eps
        buffers = ExampleBuffers(source.device) if buffers is None else buffers
        self.projections = {
            "input_proj": prepare_projection(source, weights["input_proj"], buffers("attention.input", rows, width),
                                             session=session, name=f"{name}.input_proj", workspace=workspace)
        }
        self.absorb = self.expand = self.attention = self.gather = self.combine = None
        if cache_only:
            return

        self.projections["q_b_proj"] = prepare_projection(
            buffers("attention.query_residual", rows, QUERY_RANK), weights["q_b_proj"],
            buffers("attention.query", rows, heads * (NOPE + ROTARY)),
            session=session, name=f"{name}.q_b_proj", workspace=workspace)
        self.projections["o_proj"] = prepare_projection(
            buffers("attention.expanded", rows, heads * VALUE), weights["o_proj"],
            buffers("attention.output", rows, 6144), session=session, name=f"{name}.o_proj", workspace=workspace)
        if selects:
            self.projections["indexer.weights_proj"] = UnquantizedProjection(
                source, weights["indexer.weights_proj"], buffers("indexer.head_weights", rows, 32, dtype=torch.float32),
                session=session, name=f"{name}.indexer.weights_proj")

        self.absorb = BatchedUnquantizedProjection(
            buffers("attention.content_by_head", heads, rows, NOPE), weights["key"],
            buffers("attention.absorbed_by_head", heads, rows, LATENT),
            major="n", session=session, name=f"{name}.absorb_query")
        self.expand = BatchedUnquantizedProjection(
            buffers("attention.attended_by_head", heads, rows, LATENT), weights["value"],
            buffers("attention.expanded_by_head", heads, rows, VALUE),
            major="n", session=session, name=f"{name}.expand_value")
        query = buffers("attention.absorbed", rows, heads, LATENT + ROTARY)
        output = buffers("attention.attended", rows, heads, LATENT)
        lse = None
        max_kv_rows = max(cache.shape[0] * PAGE_RECORDS, (max_cache_pages or 0) * PAGE_TOKENS)
        if context is not None and mode == "decode":
            total_heads = heads * self.shards.world
            gathered = buffers("attention.gathered", rows, total_heads, LATENT + ROTARY)
            partial = buffers("attention.partial", rows, total_heads, LATENT)
            lse = buffers("attention.lse", rows, total_heads, dtype=torch.float32)
            exchange = dict(runtime=context.heads, coordinator=context.coordinator, session=session)
            self.gather = PreparedAllGather(query.view(rows, -1), gathered.view(rows, -1),
                                            name=f"{name}.gather_heads", **exchange)
            self.combine = PreparedLseReduceScatter(partial, lse, output, name=f"{name}.combine", **exchange)
            query, output = gathered, partial
        elif self.peers is not None:
            max_kv_rows = self.slab_positions
            cache = buffers("attention.record_slab", max_kv_rows // PAGE_RECORDS, PAGE_RECORDS, RECORD_BYTES,
                            dtype=torch.uint8)
        caps = sparse_mla.Caps(
            device=source.device, num_q_heads=query.shape[1], max_q_rows=rows, max_width=TOPK,
            softmax_scale=softmax_scale, max_batch=rows, max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8, head_dim=LATENT + ROTARY, v_head_dim=LATENT, page_size=PAGE_RECORDS,
            model_type=sparse_mla.ModelType.GLM_NSA, cache_record_bytes=RECORD_BYTES,
            return_lse=lse is not None, lse_scale="natural" if lse is not None else "base2",
            mode="decode" if mode == "decode" else "extend")
        self.attention = PreparedSparseMLA(
            query, cache, buffers("attention.selected", rows, TOPK, dtype=torch.int32),
            buffers("attention.visible", rows, dtype=torch.int32),
            buffers("attention.lengths", rows, dtype=torch.int32), output,
            caps=caps, session=session, name=f"{name}.attention", workspace=workspace, lse=lse)

    @staticmethod
    def _by_head(value):
        """[rows, heads, width] as a [heads, rows, width] stack whose head matrices do not interleave.

        One row's heads already lie in that order, and more rows are gathered head by head.
        """
        return value.transpose(0, 1) if value.shape[0] == 1 else value.transpose(0, 1).contiguous()

    def rebind_pages(self, cache, *, peers=None, storage=None):
        """Bind the latent cache and refresh prefill peer addresses when its allocation moves."""
        self.shards.validate_cache(cache, (PAGE_RECORDS, RECORD_BYTES), self.cache.device, alignment=16,
                                   min_model_pages=self.min_model_pages,
                                   storage=self.storage if storage is None else storage)
        if self.peers is not None:
            self.shards.rebind_peers(self.peers, cache, peers, alignment=16)
        if self.attention is not None and self.peers is None:
            self.attention.rebind_cache(cache)
        self.cache = cache
        if storage is not None:
            self.storage = storage

    def _release_slab(self):
        self.attention.inputs["kv_cache"] = None

    def functional(self, *, session):
        for projection in self.projections.values():
            projection.functional(session=session)
        for operator in (self.absorb, self.expand, self.attention, self.gather, self.combine):
            if operator is not None:
                operator.functional(session=session)
        if self.peers is not None and self.attention is not None:
            register_finalizer(session, self._release_slab)
        return self

    def _store(self, projected, metadata, angles, *, query=None):
        store_glm_latent(projected, self.weights.get("q_a_layernorm.weight"), self.weights["kv_a_layernorm.weight"],
                         angles, metadata.record_slots(projected.shape[0], self.shards), self.cache, self.eps, query=query)

    def store(self, source, metadata, angles):
        """Store latent records and return the key input for layers with an indexer."""
        projected = self.projections["input_proj"](source)
        self._store(projected, metadata, angles)
        return projected[:, INPUT_WIDTH:] if self.selects else None

    def project(self, source, metadata, angles, *, slabs=None):
        """Store latent records and form attention queries and indexer operands."""
        validate_prefill_slab_presence(slabs, self.slab_positions)
        if slabs is not None:
            validate_latent_slab(slabs.records, min_positions=self.slab_positions, device=self.cache.device)
        rows = source.shape[0]
        projected = self.projections["input_proj"](source)
        residual = source.new_empty((rows, QUERY_RANK))
        self._store(projected, metadata, angles, query=residual)
        if slabs is not None:
            store_glm_latent(projected, None, self.weights["kv_a_layernorm.weight"], angles,
                             metadata.positions[:rows].long().contiguous(),
                             slabs.records.view(-1, PAGE_RECORDS, RECORD_BYTES), self.eps)
        query = self.projections["q_b_proj"](residual).view(rows, self.heads, NOPE + ROTARY)
        self.angles.apply(query, angles)
        content = self.absorb(self._by_head(query[:, :, :NOPE])).transpose(0, 1)
        absorbed = torch.cat((content, query[:, :, NOPE:]), dim=-1)
        if self.selects:
            head_weights = self.projections["indexer.weights_proj"](source)
            return Projected(residual, absorbed, projected[:, INPUT_WIDTH:], head_weights)
        return Projected(residual, absorbed, None, None)

    def attend(self, absorbed, selection: Selection, metadata, *, slabs=None):
        """Attend to the visible selection and project this rank's values back to hidden space."""
        validate_prefill_slab_presence(slabs, self.slab_positions)
        if slabs is not None:
            validate_latent_slab(slabs.records, min_positions=self.slab_positions, device=self.cache.device)
            validate_prefill_marks(slabs.marks, slabs.records)
        rows = absorbed.shape[0]
        visible = (metadata.visible[:rows] if metadata.visible is not None
                   else (metadata.positions[:rows] + 1).clamp(min=0).to(torch.int32))
        if self.gather is not None:
            gathered = self.gather(absorbed.view(rows, -1)).view(rows, self.heads * self.shards.world, LATENT + ROTARY)
            local_visible = self.shards.local_tokens(visible).to(torch.int32)
            partial, lse = self.attention(gathered, selection.records, local_visible, selection.lengths, cache=self.cache)
            attended = self.combine(partial, lse)
        else:
            cache = self.cache
            if slabs is not None:
                pull_marked(self.peers, metadata.block_table[0], slabs.marks, metadata.positions[:1].long(),
                            slabs.records, self.shards)
                cache = slabs.records.view(-1, PAGE_RECORDS, RECORD_BYTES)
            attended = self.attention(absorbed, selection.records, visible, selection.lengths, cache=cache)
        expanded = self.expand(self._by_head(attended)).transpose(0, 1)
        return self.projections["o_proj"](expanded.reshape(rows, -1))
