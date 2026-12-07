# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head-sharded GLM 5.3 attention over replicated latent records.

Each 656-byte record contains 512 FP8 latent values, four FP32 scales, and
64 BF16 rotary key values. A 256-token model page holds four 64-record
pages in the layout consumed by b12x sparse latent attention.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from b12x.attention import sparse_mla

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from hyperflare_recipes.components.glm_mla_cache import store_glm_latent
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA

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

    Inactive tokens have position and physical slot -1. Requests index the rows
    of the model page table. The optional index tables address 64-record pages
    by request and by query row. Each visible length includes the query itself.
    """

    positions: torch.Tensor
    token_slots: torch.Tensor
    requests: torch.Tensor
    block_table: torch.Tensor
    index_tables: tuple[torch.Tensor, ...] | None = None
    visible: torch.Tensor | None = None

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
    """Physical record indices in causal order and the valid count for each row."""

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
                 buffers: ExampleBuffers | None = None, cache_only=False):
        rows = source.shape[0]
        width = INPUT_WIDTH + (INDEX_WIDTH if selects else 0)
        if source.shape != (rows, 6144) or source.dtype != torch.bfloat16:
            raise ValueError("GLM 5.3 attention requires BF16 input with 6144 columns")
        if mode not in ("decode", "prefill"):
            raise ValueError("GLM 5.3 attention mode must be decode or prefill")
        if (cache.ndim != 3 or cache.shape[1:] != (PAGE_RECORDS, RECORD_BYTES) or cache.dtype != torch.uint8
                or weights["input_proj"].shape != (width, 6144)
                or weights["q_b_proj"].shape != (heads * (NOPE + ROTARY), QUERY_RANK)
                or weights["key"].shape != (heads, NOPE, LATENT)
                or weights["value"].shape != (heads, LATENT, VALUE)
                or weights["o_proj"].shape != (6144, heads * VALUE)):
            raise ValueError("GLM 5.3 latent cache or projection dimensions disagree with the attention head partition")
        if selects and weights["indexer.weights_proj"].shape != (32, 6144):
            raise ValueError("GLM 5.3 index head weights require a [32, 6144] projection")

        self.weights, self.cache, self.angles = weights, cache, angles
        self.heads, self.selects, self.eps = heads, selects, eps
        buffers = ExampleBuffers(source.device) if buffers is None else buffers
        self.projections = {
            "input_proj": prepare_projection(source, weights["input_proj"], buffers("attention.input", rows, width),
                                             session=session, name=f"{name}.input_proj", workspace=workspace)
        }
        self.absorb = self.expand = self.attention = None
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
        caps = sparse_mla.Caps(
            device=source.device, num_q_heads=heads, max_q_rows=rows, max_width=TOPK,
            softmax_scale=softmax_scale, max_batch=rows,
            max_kv_rows=max(cache.shape[0] * PAGE_RECORDS, (max_cache_pages or 0) * PAGE_TOKENS),
            kv_dtype=torch.uint8, head_dim=LATENT + ROTARY, v_head_dim=LATENT, page_size=PAGE_RECORDS,
            model_type=sparse_mla.ModelType.GLM_NSA, cache_record_bytes=RECORD_BYTES,
            mode="decode" if mode == "decode" else "extend")
        self.attention = PreparedSparseMLA(
            buffers("attention.absorbed", rows, heads, LATENT + ROTARY), cache,
            buffers("attention.selected", rows, TOPK, dtype=torch.int32),
            buffers("attention.visible", rows, dtype=torch.int32),
            buffers("attention.lengths", rows, dtype=torch.int32),
            buffers("attention.attended", rows, heads, LATENT),
            caps=caps, session=session, name=f"{name}.attention", workspace=workspace)

    @staticmethod
    def _by_head(value):
        """[rows, heads, width] as a [heads, rows, width] stack whose head matrices do not interleave.

        One row's heads already lie in that order, and more rows are gathered head by head.
        """
        return value.transpose(0, 1) if value.shape[0] == 1 else value.transpose(0, 1).contiguous()

    def rebind_pages(self, cache):
        """Bind both the latent writer and the attention reader to the replacement pool."""
        self.cache = cache
        if self.attention is not None:
            self.attention.rebind_cache(cache)

    def functional(self, *, session):
        for projection in self.projections.values():
            projection.functional(session=session)
        for operator in (self.absorb, self.expand, self.attention):
            if operator is not None:
                operator.functional(session=session)
        return self

    def _store(self, projected, metadata, angles, *, query=None):
        store_glm_latent(projected, self.weights.get("q_a_layernorm.weight"), self.weights["kv_a_layernorm.weight"],
                         angles, metadata.token_slots[:projected.shape[0]], self.cache, self.eps, query=query)

    def store(self, source, metadata, angles):
        """Store latent records and return the key input for layers with an indexer."""
        projected = self.projections["input_proj"](source)
        self._store(projected, metadata, angles)
        return projected[:, INPUT_WIDTH:] if self.selects else None

    def project(self, source, metadata, angles):
        """Store latent records and form attention queries and indexer operands."""
        rows = source.shape[0]
        projected = self.projections["input_proj"](source)
        residual = source.new_empty((rows, QUERY_RANK))
        self._store(projected, metadata, angles, query=residual)
        query = self.projections["q_b_proj"](residual).view(rows, self.heads, NOPE + ROTARY)
        self.angles.apply(query, angles)
        content = self.absorb(self._by_head(query[:, :, :NOPE])).transpose(0, 1)
        absorbed = torch.cat((content, query[:, :, NOPE:]), dim=-1)
        if self.selects:
            head_weights = self.projections["indexer.weights_proj"](source)
            return Projected(residual, absorbed, projected[:, INPUT_WIDTH:], head_weights)
        return Projected(residual, absorbed, None, None)

    def attend(self, absorbed, selection: Selection, metadata):
        """Attend to the visible selection and project this rank's values back to hidden space."""
        rows = absorbed.shape[0]
        visible = (metadata.visible[:rows] if metadata.visible is not None
                   else (metadata.positions[:rows] + 1).clamp(min=0).to(torch.int32))
        attended = self.attention(absorbed, selection.records, visible, selection.lengths, cache=self.cache)
        expanded = self.expand(self._by_head(attended)).transpose(0, 1)
        return self.projections["o_proj"](expanded.reshape(rows, -1))
