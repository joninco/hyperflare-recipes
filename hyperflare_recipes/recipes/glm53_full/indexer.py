# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Select up to 2048 causal positions for each GLM 5.3 sparse attention query.

The index query and key both rotate the first 64 checkpoint dimensions and
store them in the last 64 FP8 lanes. Prefill and decode share that layout so
each query can score keys written by either graph.
"""

import torch
from b12x.attention import dsa_indexer

from hyperflare_recipes.components.glm_mla_cache import quantize_glm_index_query, store_glm_index_key
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rotary import PreparedRotaryAngles

from .attention import PAGE_RECORDS, PAGE_TOKENS, QUERY_RANK, TOPK, AttentionMetadata, ExampleBuffers, Selection

INDEX_HEADS, INDEX_WIDTH, INDEX_RECORD_BYTES = 32, 128, 132
SELECT_ROWS = 128
_K_NORM_EPS = 1e-6


def index_page_table(block_table):
    """Expand each model page into four index pages and keep unassigned entries at -1."""
    count = PAGE_TOKENS // PAGE_RECORDS
    blocks = block_table.unsqueeze(-1)
    pages = blocks * count + torch.arange(count, dtype=blocks.dtype, device=blocks.device)
    return torch.where(blocks >= 0, pages, -1).flatten(1)


def index_tables(block_table, requests, *, mode="decode"):
    """Return index pages by request and by token row, sharing storage for single-request prefill."""
    by_request = index_page_table(block_table)
    if mode == "prefill":
        if by_request.shape[0] != 1:
            raise ValueError("GLM 5.3 prefill indexes the pages of one request")
        return by_request, by_request.expand(requests.numel(), -1)
    if by_request.shape[0] == 1 and requests.numel() == 1:
        return by_request, by_request
    return by_request, by_request[requests.long()]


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
                 buffers: ExampleBuffers | None = None, cache_only=False):
        rows, device = query_residual.shape[0], query_residual.device
        if (query_residual.shape != (rows, QUERY_RANK) or index_key.shape != (rows, INDEX_WIDTH)
                or index_weights.shape != (rows, INDEX_HEADS)):
            raise ValueError("GLM 5.3 index rows require 2048 query channels, 128 key channels, and 32 head weights")
        if index_weights.dtype != torch.float32:
            raise ValueError("GLM 5.3 index head weights must retain FP32 projection precision")
        if weights["indexer.wq_b"].shape != (INDEX_HEADS * INDEX_WIDTH, QUERY_RANK):
            raise ValueError("GLM 5.3 index queries require a [4096, 2048] projection")
        if cache.dtype != torch.uint8 or cache.ndim != 2 or cache.shape[1] != PAGE_RECORDS * INDEX_RECORD_BYTES:
            raise ValueError("GLM 5.3 index cache requires planar 64-record uint8 pages")
        if mode not in ("decode", "prefill"):
            raise ValueError("GLM 5.3 index selection mode must be decode or prefill")
        self.weights, self.cache, self.mode = weights, cache, mode
        self.projection, self.bounds, self.selectors = None, (), {}
        if cache_only:
            return

        buffers = ExampleBuffers(device) if buffers is None else buffers
        self.projection = UnquantizedProjection(
            query_residual, weights["indexer.wq_b"], buffers("indexer.query", rows, INDEX_HEADS * INDEX_WIDTH),
            session=session, name=f"{name}.wq_b")
        width = metadata.block_table.shape[1] * (PAGE_TOKENS // PAGE_RECORDS)
        step = SELECT_ROWS if mode == "prefill" else rows
        self.bounds = tuple((start, min(start + step, rows)) for start in range(0, rows, step))
        for start, end in self.bounds:
            count = end - start
            if count in self.selectors:
                continue
            pages = buffers("indexer.pages", 1 if mode == "prefill" else count, width, dtype=torch.int32)
            caps = dsa_indexer.Caps(
                device=device, num_q_heads=INDEX_HEADS, max_q_rows=count, max_page_table_width=width,
                topk=TOPK, mode=mode, supertile_k=min(131072, width * PAGE_RECORDS) if mode == "prefill" else 0)
            self.selectors[count] = PreparedSparseIndexer(
                buffers("indexer.q_fp8", count, INDEX_HEADS, INDEX_WIDTH, dtype=torch.float8_e4m3fn),
                buffers("indexer.weights", count, INDEX_HEADS, dtype=torch.float32), cache,
                pages.expand(count, -1) if mode == "prefill" else pages,
                buffers("indexer.lengths", count, dtype=torch.int32), None,
                buffers("indexer.selected", count, TOPK, dtype=torch.int32),
                caps=caps, session=session, name=f"{name}.select{count}", workspace=workspace)

    def rebind_pages(self, cache):
        """Bind both the index writer and the selectors to the replacement pool."""
        self.cache = cache
        for selector in self.selectors.values():
            selector.rebind_cache(cache)

    def functional(self, *, session):
        if self.projection is not None:
            self.projection.functional(session=session)
        for selector in self.selectors.values():
            selector.functional(session=session)
        return self

    def store(self, index_key, metadata, angles):
        """Normalize, rotate, and store keys for rows with an assigned token slot."""
        store_glm_index_key(index_key, self.weights["indexer.k_norm.weight"], self.weights["indexer.k_norm.bias"],
                            angles, metadata.token_slots[:index_key.shape[0]], self.cache, _K_NORM_EPS)

    def __call__(self, query_residual, index_key, index_weights, metadata, angles):
        rows, device = query_residual.shape[0], query_residual.device
        query = self.projection(query_residual)
        q_fp8 = torch.empty((rows, INDEX_HEADS, INDEX_WIDTH), dtype=torch.float8_e4m3fn, device=device)
        scaled_weights = torch.empty((rows, INDEX_HEADS), dtype=torch.float32, device=device)
        quantize_glm_index_query(query, angles, index_weights, q_fp8, scaled_weights)
        self.store(index_key, metadata, angles)
        positions = metadata.positions[:rows]
        visible = (metadata.visible[:rows] if metadata.visible is not None
                   else (positions + 1).clamp(min=0).to(torch.int32))
        tables, row_pages = (metadata.index_tables if metadata.index_tables is not None
                             else index_tables(metadata.block_table, metadata.requests[:rows], mode=self.mode))

        def select(start, end):
            pages = selection_pages(tables, row_pages[start:end], self.mode)
            return self.selectors[end - start](q_fp8[start:end], scaled_weights[start:end], pages,
                                               visible[start:end], None, cache=self.cache)

        if len(self.bounds) == 1:
            logical = select(*self.bounds[0])
        else:
            logical = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
            for start, end in self.bounds:
                logical[start:end].copy_(select(start, end))
        return selected_records(logical, positions, row_pages[:rows])
