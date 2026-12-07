# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Context-parallel placement of GLM MoE DSA cache records.

Context ranks own single interleaved positions: with W context ranks, global
position p belongs to context rank p % W as local record p // W. Every rank
addresses its local records through the shared page tables: a page holds
PAGE_RECORDS local latent records of each layer and PAGE_RECORDS index keys of
each layer that owns an indexer, which cover PAGE_RECORDS * W global positions.

Decode selects among the keys a rank owns. Each rank packs its selection as
candidates, the ranks gather every rank's candidates, and each keeps its own
candidates among the 2048 highest. It then gathers every context rank's
absorbed query heads, attends the records it kept, and the ranks combine the
partial results by their log-sum-exp.

Prefill selects and attends with a rank's own heads over two slabs indexed by
global position. The key slab holds one layer's index keys: the chunk's own,
and every earlier position's, copied from the ranks that own them. The record
slab holds the chunk's latent records and the earlier positions its rows
selected, copied the same way.
"""

import math
from dataclasses import InitVar, dataclass
from itertools import batched
from typing import NamedTuple, Never

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError

from .config import INDEX_RECORD_BYTES, KERNEL_PAGE_RECORDS, LATENT_RECORD_BYTES, PAGE_RECORDS

# Positions one pull program scans. A program copies the marked ones in turn.
_PULL_TOKENS = 16
_RECORD_WORDS = LATENT_RECORD_BYTES // 4
_SIGNED_INT_DTYPES = (torch.int32, torch.int64)


def _read_peer_pointers(addresses, alignment):
    # Preparation and warmup can read the table. CUDA graph capture forbids a synchronous host copy.
    if addresses.is_cuda and torch.cuda.is_current_stream_capturing():
        return None
    pointers = addresses.tolist()
    if any(pointer <= 0 or pointer % alignment for pointer in pointers):
        raise ValueError(f"context-parallel caches require positive page-pool addresses aligned to {alignment} bytes")
    return pointers


@torch.library.custom_op("flare::check_dcp_cache_addresses", mutates_args=())
def _check_cache_addresses(cache: torch.Tensor, addresses: torch.Tensor | None, rank: int, alignment: int) -> None:
    local = cache.data_ptr()
    if local % alignment:
        raise ValueError(f"GLM 5.3 requires contiguous cache pages aligned to {alignment} bytes")
    element_bytes = cache.element_size()
    if (cache.storage_offset() * element_bytes % 4
            or any(stride * element_bytes % 4 for stride in cache.stride()[:-1])):
        raise ValueError("GLM 5.3 cache storage offsets and outer strides in bytes "
                         "must be divisible by 4 for 32-bit views")
    if addresses is not None:
        pointers = _read_peer_pointers(addresses, alignment)
        if pointers is not None and pointers[rank] != local:
            raise ValueError("the group-local page-pool address must equal this rank's cache address")


@_check_cache_addresses.register_fake
def _fake_check_cache_addresses(cache, addresses, rank, alignment):
    pass


_check_cache_addresses.register_effect(torch.library.EffectType.ORDERED)


@torch.library.custom_op("flare::check_dcp_peer_addresses", mutates_args=())
def _check_peer_addresses(addresses: torch.Tensor, alignment: int = 16) -> None:
    if addresses.is_meta:
        raise ValueError("prefill pulls require allocated page-pool addresses")
    _read_peer_pointers(addresses, alignment)


@_check_peer_addresses.register_fake
def _fake_check_peer_addresses(addresses, alignment=16):
    pass


_check_peer_addresses.register_effect(torch.library.EffectType.ORDERED)


@torch.library.custom_op("flare::check_dcp_rank_tensor", mutates_args=())
def _check_rank_tensor(index: torch.Tensor, rank: int) -> None:
    if index.is_meta or (index.is_cuda and torch.cuda.is_current_stream_capturing()):
        return
    if int(index.item()) != rank:
        raise ValueError("the context rank tensor must equal the declared rank")


@_check_rank_tensor.register_fake
def _fake_check_rank_tensor(index, rank):
    pass


_check_rank_tensor.register_effect(torch.library.EffectType.ORDERED)


@torch.library.custom_op("flare::check_dcp_vmm_cache", mutates_args=())
def _check_vmm_cache(cache: torch.Tensor, region_bounds: list[int], required_pages: int, required_bytes: int) -> None:
    address = cache.data_ptr()
    for base, extent, nbytes in batched(region_bounds, 3):
        end = base + extent
        if base <= address < end:
            if address + cache.nbytes > end:
                raise ValueError("GLM 5.3 VMM cache view extends past its dynamic region's virtual extent")
            mapped_bytes = max(0, base + nbytes - address)
            if mapped_bytes < required_bytes:
                raise ValueError(f"mapped physical VMM backing is too small for {required_pages} model pages "
                                 f"({mapped_bytes} bytes mapped, {required_bytes} bytes required)")
            return
    raise ValueError("GLM 5.3 VMM cache allocation must belong to a dynamic region in the supplied storage owner "
                     "(KV_PAGES)")


@_check_vmm_cache.register_fake
def _fake_check_vmm_cache(cache, region_bounds, required_pages, required_bytes):
    pass


_check_vmm_cache.register_effect(torch.library.EffectType.ORDERED)


def require_contiguous_peer_cache(cache, *, alignment=16):
    if not cache.is_contiguous():
        raise ValueError(f"GLM 5.3 requires contiguous cache pages aligned to {alignment} bytes")
    _check_cache_addresses(cache, None, 0, alignment)


def validate_peer_addresses(addresses, cache, rank, world, *, alignment=16):
    """Check an exchanged address table against the local allocation during preparation."""
    if not isinstance(addresses, torch.Tensor) or addresses.shape != (world,) or addresses.dtype != torch.int64:
        raise ValueError("context-parallel caches require one int64 page-pool address per context rank")
    if not isinstance(cache, torch.Tensor):
        raise ValueError("context-parallel page-pool addresses require a local cache tensor")
    if addresses.is_meta or cache.is_meta:
        raise ValueError("context-parallel page-pool addresses require allocated cache and address-table storage")
    if not cache.is_contiguous():
        raise ValueError(f"GLM 5.3 requires contiguous cache pages aligned to {alignment} bytes")
    _check_cache_addresses(cache, addresses, rank, alignment)


def _validate_candidate_width(width):
    if width > 0 and width & (width - 1):
        raise ValueError("a nonempty candidate list requires a power-of-two width")


def _validate_record_selection(selection, positions, tables=None, *, selection_dtype=torch.int32, require_tables=False):
    dimensions = 3 if selection_dtype == torch.int64 else 2
    if not isinstance(selection, torch.Tensor) or selection.dtype != selection_dtype or selection.ndim != dimensions:
        raise ValueError(f"record selection requires a {dimensions}-dimensional {selection_dtype} tensor")
    _validate_candidate_width(selection.shape[-1])
    rows = selection.shape[0]
    if (not isinstance(positions, torch.Tensor) or positions.dtype not in _SIGNED_INT_DTYPES
            or positions.shape != (rows,) or positions.device != selection.device):
        raise ValueError("record selection requires one position per row as int32 or int64 on the selection device")
    if tables is None and not require_tables:
        return
    if (not isinstance(tables, torch.Tensor) or tables.dtype not in _SIGNED_INT_DTYPES
            or tables.ndim != 2 or tables.shape[0] != rows or tables.device != selection.device):
        raise ValueError("each selection row requires one page-table row of int32 or int64 entries on the selection device")


def _empty_records(selection):
    rows, width = selection.shape[0], selection.shape[-1]
    return (selection.new_full((rows, width), -1, dtype=torch.int32),
            selection.new_zeros((rows,), dtype=torch.int32))


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the context.

    Compiled forwards are shared by every rank, so the rank they use is a
    device tensor bound per rank rather than a traced constant. A world of one
    keeps the whole context on every rank.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self):
        if type(self.rank) is not int or type(self.world) is not int or not 0 <= self.rank < self.world:
            raise ValueError("GLM MoE DSA context shards require an integer rank within a positive integer world")
        if self.index is None and self.world == 1:
            return
        if not isinstance(self.index, torch.Tensor) or self.index.shape != (1,) or self.index.dtype != torch.int64:
            raise ValueError("GLM MoE DSA context shards require the rank as a one-element int64 device tensor")
        if not self.index.is_meta:
            _check_rank_tensor(self.index, self.rank)

    @classmethod
    def on(cls, rank, world, device):
        return cls(rank, world, torch.tensor([rank], dtype=torch.int64, device=device))

    @property
    def owner(self):
        return 0 if self.index is None else self.index.squeeze(0)

    def _rank_tensor(self, device):
        if self.index is None:
            return torch.zeros((1,), dtype=torch.int64, device=device)
        if self.index.device != device:
            raise ValueError("context-shard rank tensor must be on the operand device")
        return self.index

    def validate_cache(self, cache, page_shape, device, *, alignment=16, min_model_pages=None, storage=None):
        if not isinstance(cache, torch.Tensor) or cache.dtype != torch.uint8 or cache.shape[1:] != page_shape:
            raise ValueError(f"GLM 5.3 cache requires uint8 pages of shape {page_shape}")
        per_page = PAGE_RECORDS // KERNEL_PAGE_RECORDS
        if cache.device != device or (self.index is not None and cache.device != self.index.device):
            raise ValueError("GLM 5.3 cache pages must be on the local operand and rank device")
        require_contiguous_peer_cache(cache, alignment=alignment)
        if cache.shape[0] == 0 or cache.shape[0] % per_page:
            raise ValueError(f"GLM 5.3 cache requires a positive multiple of {per_page} kernel pages")
        if min_model_pages is not None:
            if type(min_model_pages) is not int or min_model_pages <= 0:
                raise ValueError("the minimum model-page count must be a positive integer")
            if cache.shape[0] < min_model_pages * per_page:
                raise ValueError(f"GLM 5.3 cache requires backing for at least {min_model_pages} model pages")
        if storage is not None and not cache.is_meta:
            required_pages = 1 if min_model_pages is None else min_model_pages
            required_bytes = required_pages * per_page * math.prod(page_shape)
            region_bounds = [value for region in getattr(storage, "dynamic_regions", ())
                             if getattr(region, "group", None) == "KV_PAGES"
                             for value in (int(region.address), int(region.extent), int(region.nbytes))]
            _check_vmm_cache(cache, region_bounds, required_pages, required_bytes)

    def rebind_peers(self, addresses, cache, peers, *, alignment=16):
        """Keep the address table used by prefill pulls bound to this rank's cache."""
        source = addresses if peers is None else peers
        validate_peer_addresses(source, cache, self.rank, self.world, alignment=alignment)
        if peers is not None:
            addresses.copy_(peers)

    def record_slots(self, positions, tables):
        """Local physical record of each global position, -1 where inactive, unmapped, or another rank's.

        A position's latent record and index key have the same slot in their layer's pools. `tables`
        holds the page-table row of every position.
        """
        if not isinstance(positions, torch.Tensor) or positions.dtype not in _SIGNED_INT_DTYPES:
            raise ValueError("record slots require int32 or int64 positions")
        if (not isinstance(tables, torch.Tensor) or tables.dtype not in _SIGNED_INT_DTYPES
                or tables.device != positions.device):
            raise ValueError("record slots require int32 or int64 page tables on the same device as the positions")
        if tables.ndim != positions.ndim + 1 or tables.shape[:-1] != positions.shape:
            raise ValueError("record slots require one page-table row per position")
        if self.index is not None and self.index.device != positions.device:
            raise ValueError("context-shard rank tensor must be on the operand device")
        width = tables.shape[-1]
        if width == 0:
            return torch.full_like(positions, -1, dtype=torch.int64)
        local = positions.clamp_min(0) // self.world
        block = local // PAGE_RECORDS
        column = block.clamp(max=width - 1)
        page = tables.gather(-1, column[..., None].long()).squeeze(-1).long()
        live = (positions >= 0) & (positions % self.world == self.owner) & (block < width) & (page >= 0)
        return torch.where(live, page * PAGE_RECORDS + local % PAGE_RECORDS, -1)

    def index_pages(self, tables):
        """Map each page-table entry to its 64-key index pages, int32 [rows, width * PAGE_RECORDS / 64]."""
        per_page = PAGE_RECORDS // KERNEL_PAGE_RECORDS
        offsets = torch.arange(per_page, dtype=tables.dtype, device=tables.device)
        return torch.where(tables[..., None] >= 0, tables[..., None] * per_page + offsets, -1).flatten(-2).to(torch.int32)

    def local_tokens(self, lengths):
        """This rank's share of the first `lengths` global positions."""
        if self.index is not None and self.index.device != lengths.device:
            raise ValueError("context-shard rank tensor must be on the operand device")
        return lengths // self.world + (lengths % self.world > self.owner).to(lengths.dtype)

    def local_records(self, selected, positions, tables, *, first=0):
        """Local physical latent records among selected positions, compacted to the front, with each row's count.

        `selected` holds sorted global positions padded with -1, int32 [rows, 2048]. A position must
        belong to this rank, have an assigned page-table entry, and lie between `first` and the row's
        own position, inclusive.
        """
        first = max(first, 0)
        _validate_record_selection(selected, positions, tables, require_tables=True)
        rows, topk = selected.shape
        # The single-rank kernel ignores the rank operand.
        rank = positions if self.index is None else self._rank_tensor(selected.device)
        if selected.numel() == 0 or tables.shape[1] == 0:
            return _empty_records(selected)
        max_pos = tables.shape[1] * PAGE_RECORDS * self.world - 1
        positions = positions.clamp_max(max_pos).contiguous()
        selected = selected.contiguous()
        if tables.stride(-1) != 1:
            tables = tables.contiguous()
        records = torch.empty_like(selected)
        counts = torch.empty((rows,), dtype=torch.int32, device=selected.device)
        _launch(_local_records, (rows,),
                (selected, positions, tables, records, counts, rank, tables.stride(0), tables.shape[1]),
                WORLD=self.world, PAGE=PAGE_RECORDS, FIRST=first, TOPK=topk, num_warps=8)
        return records, counts

    def pack_candidates(self, selected, scores):
        """This rank's selection as candidates in descending order, int64 [rows, 2048].

        `selected` holds local key indices padded with -1, int32 [rows, 2048], and `scores` their FP32
        scores. A candidate orders by score, then by the lower global position, so no two are equal.
        An empty selection becomes a value below every candidate.
        """
        if not isinstance(selected, torch.Tensor) or selected.ndim != 2 or selected.dtype != torch.int32:
            raise ValueError("candidate indices must be a two-dimensional int32 tensor")
        if (not isinstance(scores, torch.Tensor) or scores.shape != selected.shape
                or scores.dtype != torch.float32 or scores.device != selected.device):
            raise ValueError("candidate scores must be float32 and match the shape and device of the indices")
        _validate_candidate_width(selected.shape[1])
        rank = self._rank_tensor(selected.device)
        packed = torch.empty(selected.shape, dtype=torch.int64, device=selected.device)
        if selected.numel() == 0:
            return packed
        # The packed key compares FP32 bits, so both signs of zero need the same representation.
        scores = scores.masked_fill(scores == 0, 0.0).contiguous()
        selected = selected.contiguous()
        _launch(_pack_candidates, (selected.shape[0],), (selected, scores, packed, rank),
                WORLD=self.world, TOPK=selected.shape[1], num_warps=16)
        return packed

    def merged_records(self, candidates, positions, tables, *, first=0):
        """Return this rank's physical records in ascending logical position order, as in unsharded decode.

        `candidates` holds each rank's descending list, int64 [rows, world, 2048]. Of the global top 2048,
        each rank keeps its positions from `first` through the row's own position on assigned pages.
        Each row's count excludes trailing -1 padding.
        The default `first=0` keeps global slot 0 eligible. With more than 2048 visible keys on a rank,
        FlashInfer can discard an earlier position tied at the local cutoff before candidate packing.
        """
        first = max(first, 0)
        _validate_record_selection(candidates, positions, tables, selection_dtype=torch.int64, require_tables=True)
        rows, world, topk = candidates.shape
        if world != self.world or world & (world - 1):
            raise ValueError("candidate merging requires one list per context rank and a power-of-two rank count")
        rank = self._rank_tensor(candidates.device)
        if candidates.numel() == 0 or tables.shape[1] == 0:
            return _empty_records(candidates)
        max_pos = tables.shape[1] * PAGE_RECORDS * self.world - 1
        positions = positions.clamp_max(max_pos).contiguous()
        candidates = candidates.contiguous()
        if tables.stride(-1) != 1:
            tables = tables.contiguous()
        pages = torch.arange(tables.shape[1], dtype=torch.int32, device=tables.device)
        logical_table = torch.where(tables >= 0, pages, -1)
        local = torch.empty((rows, topk), dtype=torch.int32, device=candidates.device)
        counts = torch.empty((rows,), dtype=torch.int32, device=candidates.device)
        _launch(_merge_records, (rows,),
                (candidates, positions, logical_table, local, counts, rank, logical_table.stride(0),
                 logical_table.shape[1]),
                WORLD=world, PAGE=PAGE_RECORDS, FIRST=first, TOPK=topk, STEPS=topk.bit_length() - 1,
                LISTS=min(world, 4), num_warps=16)
        padding = torch.iinfo(torch.int32).max
        ordered = local.masked_fill(local < 0, padding).sort(dim=1).values
        valid = ordered < padding
        block = (ordered // PAGE_RECORDS).masked_fill(~valid, 0).long()
        page = tables.gather(1, block).to(torch.int32)
        records = torch.where(valid, page * PAGE_RECORDS + ordered % PAGE_RECORDS, -1)
        return records, counts


def global_records(selected, positions, *, first=0, marks=None):
    """Selected global positions from `first` through each row's own in ascending order, with each row's count.

    The positions address a slab that holds one record per global position. With a contiguous uint8
    vector `marks`, keep only positions within the vector, mark each kept position, and clear every
    other mark. The vector covers only addressable slab records.
    """
    first = max(first, 0)
    _validate_record_selection(selected, positions)
    rows, topk = selected.shape
    if marks is not None:
        if (not isinstance(marks, torch.Tensor) or marks.dtype != torch.uint8
                or marks.ndim != 1 or not marks.is_contiguous() or marks.device != selected.device):
            raise ValueError("position marks must be a contiguous uint8 vector on the selection device")
        if marks.numel() == 0:
            return _empty_records(selected)
        positions = positions.clamp_max(marks.numel() - 1)
        marks.zero_()
    if selected.numel() == 0:
        return _empty_records(selected)
    selected = selected.contiguous()
    positions = positions.contiguous()
    records = torch.empty_like(selected)
    counts = torch.empty((rows,), dtype=torch.int32, device=selected.device)
    # Rows that keep the same position store the same mark.
    _launch(_global_records, (rows,),
            (selected, positions, records, counts, records if marks is None else marks),
            FIRST=first, TOPK=topk, MARK=marks is not None, num_warps=8)
    padding = torch.iinfo(torch.int32).max
    ordered = records.masked_fill(records < 0, padding).sort(dim=1).values
    columns = torch.arange(topk, dtype=torch.int32, device=records.device)
    return ordered.masked_fill(columns >= counts[:, None], -1), counts


@triton.jit
def _local_records(Selected, Positions, Tables, Output, Counts, Rank, table_stride, columns,
                   WORLD: tl.constexpr, PAGE: tl.constexpr, FIRST: tl.constexpr, TOPK: tl.constexpr):
    # One row's selected global positions as this rank's physical records, compacted to the front in
    # their selected order.
    row = tl.program_id(0)
    column = tl.arange(0, TOPK)
    selected = tl.load(Selected + row * TOPK + column).to(tl.int64)
    live = (selected >= FIRST) & (selected <= tl.load(Positions + row).to(tl.int64))
    if WORLD > 1:
        live &= selected % WORLD == tl.load(Rank)
    local = tl.maximum(selected, 0) // WORLD
    block = tl.minimum(local // PAGE, columns - 1)
    page = tl.load(Tables + row * table_stride + block, mask=live, other=-1).to(tl.int64)
    live &= page >= 0
    position = tl.cumsum(live.to(tl.int32), 0) - 1
    tl.store(Output + row * TOPK + column, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    tl.store(Output + row * TOPK + position, (page * PAGE + local % PAGE).to(tl.int32), mask=live)
    tl.store(Counts + row, tl.sum(live.to(tl.int32), 0))


@triton.jit
def _global_records(Selected, Positions, Output, Counts, Marks, FIRST: tl.constexpr, TOPK: tl.constexpr,
                    MARK: tl.constexpr):
    # One row's selected global positions from FIRST through its own, compacted to the front in their
    # selected order. MARK also flags each kept position.
    row = tl.program_id(0)
    column = tl.arange(0, TOPK)
    selected = tl.load(Selected + row * TOPK + column)
    live = (selected >= FIRST) & (selected.to(tl.int64) <= tl.load(Positions + row).to(tl.int64))
    position = tl.cumsum(live.to(tl.int32), 0) - 1
    tl.store(Output + row * TOPK + column, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    tl.store(Output + row * TOPK + position, selected, mask=live)
    tl.store(Counts + row, tl.sum(live.to(tl.int32), 0))
    if MARK:
        tl.store(Marks + selected, tl.full((TOPK,), 1, tl.uint8), mask=live)


@triton.jit
def _orderable(scores):
    # FP32 bits as int32 values that order as the scores do.
    bits = scores.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 2147483647, bits)


@triton.jit
def _pack_candidates(Selected, Scores, Packed, Rank, WORLD: tl.constexpr, TOPK: tl.constexpr):
    # One row's selected local keys as candidates in descending order: by score, then by the lower
    # global position. An empty selection becomes the value below every candidate.
    row = tl.program_id(0)
    column = tl.arange(0, TOPK)
    local = tl.load(Selected + row * TOPK + column).to(tl.int64)
    score = tl.load(Scores + row * TOPK + column)
    position = local * WORLD + tl.load(Rank)
    keys = (_orderable(score).to(tl.int64) << 32) | (2147483647 - position)
    keys = tl.where(local >= 0, keys, -9223372036854775808)
    tl.store(Packed + row * TOPK + column, tl.sort(keys, descending=True))


@triton.jit
def _merge_records(Candidates, Positions, Tables, Output, Counts, Rank, table_stride, columns,
                   WORLD: tl.constexpr, PAGE: tl.constexpr, FIRST: tl.constexpr, TOPK: tl.constexpr,
                   STEPS: tl.constexpr, LISTS: tl.constexpr):
    # One row's own candidates among the TOPK highest of every rank's, as this rank's physical records
    # compacted to the front. Every rank's list is descending and no two candidates are equal, so a
    # candidate's place among all of them is the number above it in each list, found by bisection.
    row = tl.program_id(0)
    column = tl.arange(0, TOPK)
    lists = Candidates + row * WORLD * TOPK
    keys = tl.load(lists + tl.load(Rank) * TOPK + column)
    above = tl.zeros((TOPK,), tl.int32)
    for group in tl.static_range(WORLD // LISTS):
        # LISTS lists bisect side by side, so their reads overlap instead of following one another.
        entries = lists + (group * LISTS + tl.arange(0, LISTS))[:, None] * TOPK
        # A halving step adds its width to the count when the entry that far ahead is above the
        # candidate, and the last read tests the entry the steps leave. Each step refers to the count
        # twice: torch's access analysis of a wrapped kernel walks every dependency path of a read's
        # address, which a bisection over two bounds multiplies eightfold a step.
        count = tl.zeros((LISTS, TOPK), tl.int32)
        for step in tl.static_range(STEPS):
            width = TOPK >> (step + 1)
            count += tl.where(tl.load(entries + count + (width - 1)) > keys[None, :], width, 0)
        count += (tl.load(entries + count) > keys[None, :]).to(tl.int32)
        above += tl.sum(count, axis=0)
    selected = 2147483647 - (keys & 4294967295)
    live = ((keys != -9223372036854775808) & (above < TOPK) & (selected >= FIRST)
            & (selected <= tl.load(Positions + row).to(tl.int64)))
    local = selected // WORLD
    block = tl.minimum(local // PAGE, columns - 1)
    page = tl.load(Tables + row * table_stride + block, mask=live, other=-1).to(tl.int64)
    live &= page >= 0
    position = tl.cumsum(live.to(tl.int32), 0) - 1
    tl.store(Output + row * TOPK + column, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    tl.store(Output + row * TOPK + position, (page * PAGE + local % PAGE).to(tl.int32), mask=live)
    tl.store(Counts + row, tl.sum(live.to(tl.int32), 0))


@triton.jit
def _pull_keys(Addresses, Table, Begin, Slab, columns, WORLD: tl.constexpr, PAGE: tl.constexpr,
               TOKENS: tl.constexpr, KERNEL_PAGE: tl.constexpr, KEY_WORDS: tl.constexpr,
               PAGE_WORDS: tl.constexpr):
    # Copy the index keys of global positions before Begin into the slab at their positions, reading
    # each from its owner's pool: this rank's own memory or a peer's through CUDA IPC. A 64-key page
    # holds every key's values, then every key's scale.
    token = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS).to(tl.int64)
    begin = tl.load(Begin).to(tl.int64)
    if tl.program_id(0).to(tl.int64) * TOKENS < begin:
        live = token < begin
        local = token // WORLD
        page = tl.load(Table + tl.minimum(local // PAGE, columns - 1), mask=live, other=-1).to(tl.int64)
        live &= page >= 0
        record = page * PAGE + local % PAGE
        source = tl.load(Addresses + token % WORLD).to(tl.pointer_type(tl.int32))
        source += record // KERNEL_PAGE * PAGE_WORDS
        target = Slab + token // KERNEL_PAGE * PAGE_WORDS
        word = tl.arange(0, KEY_WORDS)
        values = tl.load(source[:, None] + (record % KERNEL_PAGE)[:, None] * KEY_WORDS + word[None, :],
                         mask=live[:, None], other=0)
        tl.store(target[:, None] + (token % KERNEL_PAGE)[:, None] * KEY_WORDS + word[None, :], values,
                 mask=live[:, None])
        scales = tl.load(source + KERNEL_PAGE * KEY_WORDS + record % KERNEL_PAGE, mask=live, other=0)
        tl.store(target + KERNEL_PAGE * KEY_WORDS + token % KERNEL_PAGE, scales, mask=live)


@triton.jit
def _pull_marked(Addresses, Table, Marks, Begin, Slab, columns, WORLD: tl.constexpr, PAGE: tl.constexpr,
                 TOKENS: tl.constexpr, WORDS: tl.constexpr, WORD_BLOCK: tl.constexpr):
    # Copy the latent records of marked global positions before Begin into the slab at their positions, reading
    # each from its owner's cache: this rank's own memory or a peer's through CUDA IPC.
    first = tl.program_id(0) * TOKENS
    begin = tl.load(Begin).to(tl.int64)
    if first < begin:
        word = tl.arange(0, WORD_BLOCK)
        for offset in tl.range(0, TOKENS):
            token = first + offset
            if token < begin:
                if tl.load(Marks + token) != 0:
                    owner = token % WORLD
                    local = token // WORLD
                    page = tl.load(Table + tl.minimum(local // PAGE, columns - 1)).to(tl.int64)
                    if page >= 0:
                        source = tl.load(Addresses + owner).to(tl.pointer_type(tl.int32))
                        values = tl.load(source + (page * PAGE + local % PAGE) * WORDS + word, mask=word < WORDS)
                        tl.store(Slab + token * WORDS + word, values, mask=word < WORDS)


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def _pull_capacity(addresses, table, begin, shards, device):
    if isinstance(addresses, torch.Tensor) and addresses.is_meta:
        _invalid_prefill("prefill pulls require allocated page-pool addresses")
    if (not isinstance(addresses, torch.Tensor) or addresses.shape != (shards.world,)
            or addresses.dtype != torch.int64 or addresses.device != device):
        raise ValueError("prefill pulls require one int64 page-pool address per context rank on the slab device")
    if (not isinstance(table, torch.Tensor) or table.ndim != 1
            or table.dtype not in _SIGNED_INT_DTYPES or table.device != device):
        raise ValueError("prefill pulls require a one-dimensional int32 or int64 page-table row on the slab device")
    if (not isinstance(begin, torch.Tensor) or begin.numel() != 1
            or begin.dtype != torch.int64 or begin.device != device):
        raise ValueError("prefill pulls require begin to contain one int64 position on the slab device")
    _check_peer_addresses(addresses, 16)
    return table.shape[0] * PAGE_RECORDS * shards.world


@torch.library.custom_op("flare::check_dcp_slab_alignment", mutates_args=())
def _check_slab_alignment(slab: torch.Tensor, alignment: int = 16) -> None:
    if slab.data_ptr() % alignment:
        raise ValueError(f"prefill slab storage must be aligned to {alignment} bytes")
    # Pulls view the two-dimensional key and latent slabs as int32 words. Marks are single bytes.
    if slab.ndim == 2 and (slab.storage_offset() % 4 or slab.stride(0) % 4):
        raise ValueError("prefill slab storage offsets and row strides must be divisible by four for an int32 word view")


@_check_slab_alignment.register_fake
def _fake_check_slab_alignment(slab: torch.Tensor, alignment: int = 16) -> None:
    pass


_check_slab_alignment.register_effect(torch.library.EffectType.ORDERED)


class _PrefillConstraintError(ValueError, ConstraintViolationError):
    """A caller's prefill operands violate the prepared graph's input contract."""


@torch.compiler.assume_constant_result
def _invalid_prefill(reason: str) -> Never:
    # A failed metadata check has a constant diagnostic. Raising it during specialization
    # preserves ValueError at a fullgraph entry point and stops tracing before the first write.
    raise _PrefillConstraintError(reason)


def validate_prefill_slab_presence(slabs, capacity):
    if slabs is None:
        if capacity:
            _invalid_prefill("GLM 5.3 context-parallel prefill requires prefill slabs")
    elif not capacity:
        _invalid_prefill("GLM 5.3 prefill slabs require an operation prepared for context-parallel prefill")


def validate_latent_slab(slab, *, min_positions=None, device=None):
    if (not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8 or slab.ndim != 2
            or slab.shape[1] != LATENT_RECORD_BYTES or slab.shape[0] % KERNEL_PAGE_RECORDS or not slab.is_contiguous()):
        _invalid_prefill(f"prefill requires a contiguous uint8 latent slab with {LATENT_RECORD_BYTES} bytes per record "
                         f"and a multiple of {KERNEL_PAGE_RECORDS} records")
    if device is not None and slab.device != device:
        _invalid_prefill("the prefill latent slab must be on the latent cache device")
    if min_positions is not None:
        if type(min_positions) is not int or min_positions <= 0:
            _invalid_prefill("the minimum prefill position count must be a positive integer")
        if slab.shape[0] < min_positions:
            _invalid_prefill(f"the prefill latent slab requires at least {min_positions} positions")
    _check_slab_alignment(slab, 16)


def validate_key_slab(slab, *, min_pages=None, device=None):
    page_bytes = KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES
    if (not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8 or slab.ndim != 2
            or slab.shape[1] != page_bytes or not slab.is_contiguous()):
        _invalid_prefill(f"prefill requires a contiguous uint8 key slab with {page_bytes} bytes per page")
    if device is not None and slab.device != device:
        _invalid_prefill("the prefill key slab must be on the index-key cache device")
    if min_pages is not None:
        if type(min_pages) is not int or min_pages <= 0:
            _invalid_prefill("the minimum prefill key page count must be a positive integer")
        if slab.shape[0] < min_pages:
            _invalid_prefill(f"the prefill key slab requires at least {min_pages} pages")
    _check_slab_alignment(slab, 16)


def validate_prefill_marks(marks, records):
    if (not isinstance(marks, torch.Tensor) or marks.dtype != torch.uint8 or marks.shape != (records.shape[0] + 1,)
            or not marks.is_contiguous() or marks.device != records.device):
        _invalid_prefill("position marks must cover the slab and one discard entry as contiguous uint8 on its device")
    _check_slab_alignment(marks, 16)


def _slab_words(slab, *, alignment=16):
    _check_slab_alignment(slab, alignment)
    try:
        return slab.view(torch.int32)
    except RuntimeError:
        _invalid_prefill(f"prefill slab storage must be aligned to {alignment} bytes and support an int32 word view")


def pull_marked(addresses, table, marks, begin, slab, shards):
    """Copy marked latent records at mapped positions before `begin` into `slab` [positions, 656] uint8.

    `addresses` is every context rank's address of one layer's latent page pool, [world] int64, `table` the
    request's page-table row, and `begin` a one-element int64 tensor. The contiguous uint8 vector `marks`
    covers the slab and one discard entry. The caller writes the chunk's own positions starting at `begin`.
    """
    if slab.dtype != torch.uint8 or slab.shape[1:] != (LATENT_RECORD_BYTES,) or not slab.is_contiguous():
        raise ValueError("the context slab holds contiguous 656-byte records")
    validate_prefill_marks(marks, slab)
    capacity = _pull_capacity(addresses, table, begin, shards, slab.device)
    words = _slab_words(slab, alignment=16)
    if capacity == 0 or slab.shape[0] == 0:
        return
    begin = begin.clamp_max(min(capacity, slab.shape[0]))
    _launch(_pull_marked, (triton.cdiv(slab.shape[0], _PULL_TOKENS),),
            (addresses.contiguous(), table.contiguous(), marks, begin, words, table.shape[0]),
            WORLD=shards.world, PAGE=PAGE_RECORDS, TOKENS=_PULL_TOKENS, WORDS=_RECORD_WORDS,
            WORD_BLOCK=triton.next_power_of_2(_RECORD_WORDS), num_warps=4)


def pull_keys(addresses, table, begin, slab, shards):
    """Copy the index keys of mapped positions before `begin` from their owning ranks into `slab`.

    `slab` holds one layer's keys by global position as planar 64-key pages, [positions / 64, 64 * 132]
    uint8. `addresses` is every context rank's address of that layer's key pool, [world] int64, `table`
    the request's page-table row, and `begin` a one-element int64 tensor. Positions from `begin` on, the
    chunk's own, are written by the caller.
    """
    page_bytes = KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES
    if slab.dtype != torch.uint8 or slab.shape[1:] != (page_bytes,) or not slab.is_contiguous():
        raise ValueError("the key slab holds contiguous planar pages of 64 index keys")
    capacity = _pull_capacity(addresses, table, begin, shards, slab.device)
    words = _slab_words(slab, alignment=16)
    if capacity == 0 or slab.shape[0] == 0:
        return
    begin = begin.clamp_max(min(capacity, slab.shape[0] * KERNEL_PAGE_RECORDS))
    _launch(_pull_keys, (triton.cdiv(slab.shape[0] * KERNEL_PAGE_RECORDS, _PULL_TOKENS),),
            (addresses.contiguous(), table.contiguous(), begin, words, table.shape[0]),
            WORLD=shards.world, PAGE=PAGE_RECORDS, TOKENS=_PULL_TOKENS, KERNEL_PAGE=KERNEL_PAGE_RECORDS,
            KEY_WORDS=(INDEX_RECORD_BYTES - 4) // 4, PAGE_WORDS=page_bytes // 4, num_warps=4)


class PrefillSlabs(NamedTuple):
    """One prefill forward's storage by global position, which every layer of the forward reuses.

    `records` holds one latent record per position, uint8 [positions, 656], and every layer rewrites
    the positions its rows attend. `marks` flags the positions the rows selected, uint8 [positions + 1]
    whose last entry is a discard. `keys` holds one index key per position as planar 64-key pages,
    uint8 [positions / 64, 64 * 132], and every layer that selects rewrites them.
    """

    records: torch.Tensor
    marks: torch.Tensor
    keys: torch.Tensor

    @classmethod
    def allocate(cls, positions, device):
        if positions < 0 or positions % KERNEL_PAGE_RECORDS:
            raise ValueError("prefill slabs require whole 64-record key pages")
        return cls(torch.empty((positions, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
                   torch.empty((positions + 1,), dtype=torch.uint8, device=device),
                   torch.empty((positions // KERNEL_PAGE_RECORDS, KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES),
                               dtype=torch.uint8, device=device))


@dataclass(frozen=True)
class ContextParallel:
    """Context-parallel resources shared by every attention layer of a rank.

    `heads` is the b12x head exchange that gathers absorbed queries and combines partial attention, and
    `candidates` the gather of every context rank's packed selection. `peers` and `index_peers` hold
    every context rank's address of each layer's latent and index-key page pool ({layer: [world] int64}),
    and `slab_positions` counts the global positions the prefill slabs hold. Construction checks each
    group-local address against the layer's exported tensor supplied in `local_pages`.
    During preparation, `min_model_pages` is the number of model pages required for tuning and capture.
    When supplied, `storage` describes the physically mapped prefix of each dynamic region.
    """

    shards: ContextShards
    heads: object
    candidates: object
    coordinator: object
    peers: dict
    index_peers: dict
    slab_positions: int
    local_pages: InitVar[dict[str, torch.Tensor]]
    min_model_pages: int | None = None
    storage: object | None = None

    def __post_init__(self, local_pages):
        if self.slab_positions <= 0 or self.slab_positions % KERNEL_PAGE_RECORDS:
            raise ValueError("the context slab holds whole 64-record kernel pages")
        for kind, tables in (("latent", self.peers), ("indexer", self.index_peers)):
            for layer, addresses in tables.items():
                owner = "draft" if layer == "draft" else f"layer{layer}"
                cache = local_pages[f"{owner}.{kind}"]
                validate_peer_addresses(addresses, cache, self.shards.rank, self.shards.world, alignment=16)
                if addresses.device != cache.device:
                    raise ValueError("context-parallel page-pool addresses must be on the local cache device")

