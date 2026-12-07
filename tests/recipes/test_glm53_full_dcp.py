# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM 5.3 context-parallel cache placement, selection, attention, and resource ownership."""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import replace
from datetime import timedelta
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.glm53_full import attention, dcp, indexer
from hyperflare_recipes.recipes.glm53_full.attention import (
    INPUT_WIDTH, LATENT, QUERY_RANK, TOPK, AttentionMetadata, ExampleBuffers, PreparedAttention, rotary_frequencies,
)
from hyperflare_recipes.recipes.glm53_full.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm53_full.config import INDEX_RECORD_BYTES, KERNEL_PAGE_RECORDS, PAGE_RECORDS
from hyperflare_recipes.recipes.glm53_full.dcp import ContextParallel, ContextShards, PrefillSlabs, global_records
from hyperflare_recipes.recipes.glm53_full.decoder import PreparedLayer, attention_metadata
from hyperflare_recipes.recipes.glm53_full.indexer import PreparedIndexer, slab_index_table
from hyperflare_recipes.recipes.glm53_full.pool import ContinuationPool, ImportedCacheMappings
from hyperflare_recipes.recipes.glm53_full.recipe import RECIPE


requires_cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
                                   reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU")


def _sm120_host(count: int = 8) -> tuple[Gpu, ...]:
    return tuple(Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 96 << 30, (12, 0)) for i in range(count))


def test_context_shards_record_slots_local_tokens_and_index_pages():
    tables = torch.tensor([[3, 7, -1], [5, -1, -1]], dtype=torch.int32)
    # W=1 keeps all positions on rank 0.
    single = ContextShards()
    pos = torch.tensor([0, 255, 256, 512, -1], dtype=torch.int64)
    row_tables = tables[torch.tensor([0, 0, 0, 0, 1])]
    assert single.record_slots(pos, row_tables).tolist() == [3 * 256, 3 * 256 + 255, 7 * 256, -1, -1]
    assert single.local_tokens(torch.tensor([0, 1, 256, 2049])).tolist() == [0, 1, 256, 2049]
    assert single.index_pages(tables[:1]).tolist() == [[12, 13, 14, 15, 28, 29, 30, 31, -1, -1, -1, -1]]

    # W=8 interleaves global position p onto context rank p % 8 as local record p // 8.
    rank3 = ContextShards.on(3, 8, torch.device("cpu"))
    # Global 3 -> local 0 (page 0 -> phys 3, offset 0); global 2043 -> local 255 (page 0 -> phys 3, offset 255);
    # global 2051 -> local 256 (page 1 -> phys 7, offset 0); global 4 -> owned by rank 4 -> -1.
    gpos = torch.tensor([3, 4, 2043, 2051, 4099, -1], dtype=torch.int64)
    gtab = tables[:1].expand(len(gpos), -1)
    assert rank3.record_slots(gpos, gtab).tolist() == [3 * 256, -1, 3 * 256 + 255, 7 * 256, -1, -1]
    # Across all 8 ranks, local_tokens sums exactly to global lengths.
    lengths = torch.tensor([0, 1, 3, 4, 8, 2049, 131072], dtype=torch.int64)
    totals = sum(ContextShards.on(r, 8, torch.device("cpu")).local_tokens(lengths) for r in range(8))
    assert torch.equal(totals, lengths)

    # W=4 hybrid shards interleave across 4 ranks (1024 global tokens per page).
    rank2_w4 = ContextShards.on(2, 4, torch.device("cpu"))
    assert rank2_w4.record_slots(
        torch.tensor([2, 1022, 1026, 3], dtype=torch.int64),
        tables[:1].expand(4, -1),
    ).tolist() == [3 * 256, 3 * 256 + 255, 7 * 256, -1]


@pytest.mark.parametrize("rank,world,index", [
    (1, 4, torch.tensor([0])), (0, 4, torch.tensor([4])), (0, 1, torch.tensor([1])),
    (True, 4, torch.tensor([1])), (0, 4.0, torch.tensor([0])), (0, 4, None),
    (0, 1, [0]), (0, 1, torch.tensor(0)), (0, 1, torch.tensor([0], dtype=torch.int32)),
])
def test_context_shards_validate_the_declared_rank_and_device_tensor(rank, world, index):
    with pytest.raises(ValueError, match="rank"):
        ContextShards(rank, world, index)


@pytest.mark.parametrize("world", [1, 4, 8])
def test_context_shards_check_the_bound_rank_value(world, run_mode):
    rank = world - 1
    index = torch.tensor([rank])

    @run_mode
    def construct(index):
        return ContextShards(rank, world, index)

    assert construct(index).index is index
    index.add_(1)
    with pytest.raises(ValueError, match="the context rank tensor must equal the declared rank"):
        construct(index)


def test_context_shards_accept_rank_metadata_without_storage():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fake = torch.empty(1, dtype=torch.int64)
        assert ContextShards(1, 4, fake).index is fake
    meta = torch.empty(1, dtype=torch.int64, device="meta")
    assert ContextShards(1, 4, meta).index is meta


@pytest.mark.parametrize("shards", [
    ContextShards.on(2, 4, "meta"),
    ContextShards(0, 1, torch.tensor([0], dtype=torch.int64, device="meta")),
], ids=["sharded", "single-rank"])
@pytest.mark.parametrize("rows,topk,pages", [(1, 2, 1), (0, 2, 1), (1, 0, 1), (1, 2, 0)],
                         ids=["nonempty", "empty-rows", "empty-selection", "empty-page-table"])
def test_context_shards_require_rank_on_operand_device(shards, rows, topk, pages, forbid_kernel_launch):
    positions = torch.zeros(rows, dtype=torch.int64)
    tables = torch.zeros((rows, pages), dtype=torch.int32)
    selected = torch.zeros((rows, topk), dtype=torch.int32)
    candidates = torch.zeros((rows, shards.world, topk), dtype=torch.int64)
    error = "context-shard rank tensor must be on the operand device"
    with pytest.raises(ValueError, match=error):
        shards.record_slots(positions, tables)
    with pytest.raises(ValueError, match=error):
        shards.local_tokens(positions)
    with pytest.raises(ValueError, match=error):
        shards.local_records(selected, positions, tables)
    with pytest.raises(ValueError, match=error):
        shards.pack_candidates(selected, selected.float())
    with pytest.raises(ValueError, match=error):
        shards.merged_records(candidates, positions, tables)


def test_sharded_scalar_positions_keep_scalar_slots_and_lengths():
    shards = ContextShards.on(0, 4, "cpu")
    position = torch.tensor(0)
    for pages, expected in (([], -1), ([3], 3 * PAGE_RECORDS)):
        slot = shards.record_slots(position, torch.tensor(pages, dtype=torch.int32))
        assert slot.shape == () and slot.item() == expected
    length = shards.local_tokens(position + 1)
    assert length.shape == () and length.item() == 1


@pytest.mark.parametrize("world", [1, 4, 8])
def test_record_slots_reject_positions_beyond_the_table(world):
    rank = world - 1
    shards = ContextShards.on(rank, world, "cpu")
    positions = torch.tensor([rank + local * world for local in (0, 255, 256, 512)])
    tables = torch.tensor([[3]], dtype=torch.int32).expand(positions.numel(), -1)
    assert shards.record_slots(positions, tables).tolist() == [768, 1023, -1, -1]
    assert shards.record_slots(positions, tables[:, :0]).tolist() == [-1] * positions.numel()


@pytest.mark.parametrize("tables", [
    torch.tensor([[3], [5]], dtype=torch.int32),
    torch.empty((0, 1), dtype=torch.int32),
    torch.tensor(3, dtype=torch.int32),
    torch.empty((2, 0), dtype=torch.int32),
], ids=["extra-row", "missing-row", "scalar", "zero-width-extra-row"])
def test_record_slots_require_one_page_table_row_per_position(tables):
    with pytest.raises(ValueError, match="one page-table row per position"):
        ContextShards().record_slots(torch.tensor([0]), tables)


@pytest.mark.parametrize("width", [0, 1])
def test_record_slots_require_signed_positions_and_page_tables_on_one_device(width):
    shards = ContextShards()
    position = torch.tensor([0])
    table = torch.ones((1, width), dtype=torch.int32)
    for invalid in (position.float(), position.bool(), position.tolist()):
        with pytest.raises(ValueError, match="positions"):
            shards.record_slots(invalid, table)
    for invalid in (table.float(), table.bool(), table.to("meta"), table.tolist()):
        with pytest.raises(ValueError, match="page tables"):
            shards.record_slots(position, invalid)


@pytest.mark.parametrize("world", [1, 4])
@pytest.mark.parametrize("positions", [
    torch.tensor([-0.5], dtype=torch.float32), torch.tensor([-0.5], dtype=torch.float16),
    torch.tensor([0], dtype=torch.uint8), torch.tensor([False]), [0],
], ids=["float32", "float16", "uint8", "bool", "list"])
def test_attention_metadata_requires_integer_positions(world, positions):
    shards = ContextShards.on(0, world, "cpu")
    with pytest.raises(ValueError, match="attention positions must be an int32 or int64 tensor"):
        AttentionMetadata.for_positions(positions, torch.tensor([0]), torch.tensor([[0]]), shards=shards)


@pytest.mark.parametrize("world", [1, 4, 8])
def test_prefill_requires_one_request_before_resolving_sharded_slots(world):
    packed = Metadata.allocate(2, 2, 1, "cpu")
    packed.positions.zero_()
    packed.requests.copy_(torch.tensor([0, 1]))
    packed.page_table.copy_(torch.tensor([[0], [1]]))
    shards = ContextShards.on(0, world, "cpu")
    with pytest.raises(ValueError, match="one request"):
        attention_metadata(packed, mode="prefill", shards=shards)
    assert attention_metadata(packed, mode="decode", shards=shards).token_slots.tolist() == [0, PAGE_RECORDS]


@pytest.mark.parametrize("positions,page_count", [([], 3), ([], 0), ([0, 64], 0)])
def test_slab_index_table_without_queries_or_pages(positions, page_count):
    blocks = torch.tensor([0], dtype=torch.int32)
    positions = torch.tensor(positions, dtype=torch.int64)
    visible = positions + 1
    table, lengths = slab_index_table(blocks, positions, visible, page_count, world=4)
    torch.testing.assert_close(table, torch.full((1, page_count), -1, dtype=torch.int32))
    torch.testing.assert_close(lengths, torch.zeros_like(visible, dtype=torch.int32))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_slab_index_table_returns_int32_lengths_for_int64_visibility(compiled):
    build = torch.compile(slab_index_table, fullgraph=True) if compiled else slab_index_table
    blocks = torch.tensor([0], dtype=torch.int32)
    positions = torch.tensor([0, 64, 2**32], dtype=torch.int64)
    for queries, expected in ((positions[:0], []), (positions, [1, 65, 128])):
        _, lengths = build(blocks, queries, queries + 1, page_count=2, world=4)
        assert lengths.dtype == torch.int32
        assert lengths.tolist() == expected


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_slab_index_table_preserves_pages_at_the_int32_page_index_limit(compiled):
    build = torch.compile(slab_index_table, fullgraph=True) if compiled else slab_index_table
    blocks = torch.tensor([0], dtype=torch.int32)
    for position in (2**37 - 1, 2**37):
        positions = torch.tensor([position], dtype=torch.int64)
        table, lengths = build(blocks, positions, positions + 1, page_count=2, world=4)
        assert table.tolist() == [[0, 1]]
        assert lengths.tolist() == [128]


@pytest.mark.parametrize("world", [4, 8])
def test_traced_slab_index_table_tracks_page_reassignment_and_partial_pages(world):
    from torch.fx.experimental.proxy_tensor import make_fx

    block_tokens = world * PAGE_RECORDS
    pages_per_block = block_tokens // KERNEL_PAGE_RECORDS
    page_count = 3 * pages_per_block + 1
    positions = torch.tensor([-1, 0, block_tokens - 1, block_tokens + 5, 2 * block_tokens, 3 * block_tokens])
    blocks = torch.empty(3, dtype=torch.int32)

    def build(blocks, positions):
        return slab_index_table(blocks, positions, (positions + 1).int(), page_count, world)

    traced = make_fx(build, tracing_mode="fake")(blocks, positions)
    for entries in ([-1, 7, 3], [5, -1, 0], [-1, -1, -1]):
        blocks.copy_(torch.tensor(entries))
        table, visible = traced(blocks, positions)
        pages = [page for page in range(3 * pages_per_block) if entries[page // pages_per_block] >= 0]
        assert table.tolist() == [pages + [-1] * (page_count - len(pages))]
        assert visible.tolist() == [
            sum(max(0, min(KERNEL_PAGE_RECORDS, position + 1 - page * KERNEL_PAGE_RECORDS)) for page in pages)
            for position in positions.tolist()
        ]


def test_glm53_full_dcp_planning_modes_and_reproduction_args():
    gpus = _sm120_host(8)
    checkpoint = RECIPE.checkpoints[1]  # plain NVFP4 plans cleanly with or without NVFP4-CSF reader
    base = RECIPE.parameters

    # Default W=8 -> 2048 tokens per page, no extra DCP reproduction flag.
    p8 = plan(RECIPE, checkpoint, gpus, parameters=base)
    assert p8.page_tokens == 2048
    ctx8 = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, gpus=gpus, world_size=8, root=p8.parameters)
    assert p8.parameters.context_parallel.reproduction_args(ctx8) == []

    # Hybrid W=4 (--dcp-size 4) -> 1024 tokens per page, emits --dcp-size 4.
    params4 = replace(base, context_parallel=replace(base.context_parallel, size=4))
    p4 = plan(RECIPE, checkpoint, gpus, parameters=params4)
    assert p4.page_tokens == 1024
    ctx4 = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, gpus=gpus, world_size=8, root=p4.parameters)
    assert p4.parameters.context_parallel.reproduction_args(ctx4) == ["--dcp-size", "4"]

    # Disabled (--no-context-parallel) -> 256 tokens per page, emits --no-context-parallel.
    params_off = replace(base, context_parallel=replace(base.context_parallel, enabled=False))
    poff = plan(RECIPE, checkpoint, gpus, parameters=params_off)
    assert poff.page_tokens == 256
    settings = poff.to_dict()
    assert settings["context_parallel"] is False
    assert settings["context_parallel_size"] == 1
    ctx_off = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, gpus=gpus, world_size=8, root=poff.parameters)
    assert poff.parameters.context_parallel.reproduction_args(ctx_off) == ["--no-context-parallel"]

    # Combining --no-context-parallel with --dcp-size raises UsageError.
    conflict = replace(base, context_parallel=replace(base.context_parallel, enabled=False, size=4))
    with pytest.raises(UsageError, match="--no-context-parallel cannot accompany --dcp-size"):
        plan(RECIPE, checkpoint, gpus, parameters=conflict)

    # Unsupported hybrid size (e.g., --dcp-size 2 on TP8) raises UsageError.
    bad_size = replace(base, context_parallel=replace(base.context_parallel, size=2))
    with pytest.raises(UsageError, match="--dcp-size 2: supported values"):
        plan(RECIPE, checkpoint, gpus, parameters=bad_size)


@pytest.mark.parametrize("enabled,size,world", [(False, None, 1), (True, None, 8), (True, 4, 4), (True, 8, 8)])
def test_direct_preparation_context_parallel_width(enabled, size, world):
    params = RECIPE.parameters
    cp = replace(params.context_parallel, enabled=enabled, size=size)
    config = PreparationConfig(parameters=replace(params, context_parallel=cp))
    assert config.context_parallel_size == world


@pytest.mark.parametrize("enabled,size,error,message", [
    (False, 4, ValueError, "--no-context-parallel cannot accompany --dcp-size"),
    (True, 1, ValueError, "--dcp-size must be 4 or 8"),
    (True, 4.0, ValueError, "--dcp-size must be 4 or 8"),
    (1, None, TypeError, "boolean"),
])
def test_direct_preparation_rejects_invalid_context_parallel_parameters(enabled, size, error, message):
    params = RECIPE.parameters
    cp = replace(params.context_parallel, enabled=enabled, size=size)
    with pytest.raises(error, match=message):
        PreparationConfig(parameters=replace(params, context_parallel=cp))


@pytest.fixture
def kimi_pool_with_peer_storage():
    from ignition.components.state import StateLayout
    from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool as KimiPool

    names = ("layer0.latent", "layer0.indexer", "layer2.latent", "draft0.latent")
    layout = StateLayout.from_specs([("last_hidden", (1,), torch.bfloat16)])
    pool = KimiPool.allocate(layout, [(name, (16,)) for name in names], slots=2, pages=2, device="cpu")
    regions = [SimpleNamespace(address=page.data_ptr(), group="KV_PAGES") for page in pool.pages.values()]
    peer_storage = Mock()
    peer_storage.share_regions.side_effect = lambda group, regions: [[r.address, r.address + 16] for r in regions]
    return pool, SimpleNamespace(dynamic_regions=regions, peer_storage=peer_storage)


def test_kimi3_pool_share_pages_delegates_to_paged_state_storage(kimi_pool_with_peer_storage):
    from hyperflare_recipes.components.paged_state import PagedStateStorage

    pool, storage = kimi_pool_with_peer_storage
    group = object()
    with patch.object(PagedStateStorage, "share_named_pages", autospec=True,
                      side_effect=PagedStateStorage.share_named_pages) as share:
        shared = pool.share_pages(storage, group)
    share.assert_called_once_with(pool, storage, group, ["layer0.latent", "layer2.latent"])
    assert set(shared) == {0, 2}
    for layer, pointers in shared.items():
        address = pool.pages[f"layer{layer}.latent"].data_ptr()
        assert pointers.tolist() == [address, address + 16]


def test_kimi3_pool_shares_page_names_from_a_generator(kimi_pool_with_peer_storage):
    pool, storage = kimi_pool_with_peer_storage
    group = object()
    names = ("layer2.latent", "layer0.indexer")
    shared = pool.share_named_pages(storage, group, (name for name in names))
    regions = [SimpleNamespace(address=pool.pages[name].data_ptr(), group="KV_PAGES") for name in names]
    storage.peer_storage.share_regions.assert_called_once_with(group, regions)
    assert tuple(shared) == names
    for name, region in zip(names, regions, strict=True):
        assert shared[name].tolist() == [region.address, region.address + 16]


def _one_byte_offset_view(tensor):
    return tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)


def _frombuffer_at_offset(tensor, offset):
    view = torch.frombuffer(bytearray(tensor.nbytes + offset), dtype=tensor.dtype, offset=offset).view_as(tensor)
    assert view.storage_offset() == 0 and view.data_ptr() % 16 == offset
    return view


def _aligned_view_with_byte_offset_15(tensor):
    backing = torch.frombuffer(bytearray(tensor.nbytes + 16), dtype=torch.uint8, offset=1)
    assert backing.data_ptr() % 16 == 1
    view = backing[15:].view_as(tensor)
    assert view.is_contiguous() and view.data_ptr() % 16 == 0 and view.storage_offset() == 15
    return view


@pytest.fixture(params=["eager", "compiled"])
def run_mode(request):
    if request.param == "compiled":
        torch.compiler.reset()
        return lambda fn: torch.compile(fn, fullgraph=True, backend="eager")
    return lambda fn: fn


@pytest.mark.parametrize("kind", ["latent", "indexer"])
@pytest.mark.parametrize("offset", [None, 1, 4], ids=["strided", "offset1", "offset4"])
def test_share_layer_pages_rejects_invalid_layout_before_address_exchange(kind, offset):
    config = SimpleNamespace(layers=1, draft_layer=1, hidden=6144, selects=lambda layer: True)
    pool = ContinuationPool.for_model(config, slots=2, pages=4, device="cpu")
    name = f"layer0.{kind}"
    backing = pool.pages[name]
    pool.pages[name] = backing[::2] if offset is None else _frombuffer_at_offset(backing, offset)
    region = SimpleNamespace(address=backing.data_ptr(), group="KV_PAGES")
    storage = SimpleNamespace(dynamic_regions=[region], peer_storage=Mock())
    with pytest.raises(ValueError, match="contiguous cache pages"):
        pool.share_layer_pages(storage, None, kind)
    storage.peer_storage.share_regions.assert_not_called()


@pytest.mark.parametrize("kind", ["latent", "indexer"])
def test_initial_peer_tables_require_positive_addresses_and_the_local_allocation(kind, monkeypatch):
    config = SimpleNamespace(layers=1, draft_layer=1, hidden=6144, selects=lambda layer: True)
    pool = ContinuationPool.for_model(config, slots=2, pages=1, device="cpu")
    local = pool.pages[f"layer0.{kind}"].data_ptr()
    shards = ContextShards.on(2, 4, "cpu")
    group = object()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: shards.rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: shards.world)
    region = SimpleNamespace(address=local, group="KV_PAGES")
    storage = SimpleNamespace(dynamic_regions=[region], peer_storage=Mock())

    def context(tables):
        return ContextParallel(shards, None, None, None, tables if kind == "latent" else {},
                               tables if kind == "indexer" else {}, KERNEL_PAGE_RECORDS, local_pages=pool.pages)

    for pointers, error in (([0, 32, local, 48], "positive"), ([16, -1, local, 48], "positive"),
                            ([11, 32, local, 48], "aligned"), ([local, 32, 16, 48], "group-local")):
        storage.peer_storage.share_regions.return_value = [pointers]
        with pytest.raises(ValueError, match=error):
            pool.share_layer_pages(storage, group, kind)
        with pytest.raises(ValueError, match=error):
            context({0: torch.tensor(pointers)})
    with pytest.raises(ValueError, match="address-table storage"):
        context({0: torch.empty(shards.world, dtype=torch.int64, device="meta")})
    pointers = [16, 32, local, 48]
    storage.peer_storage.share_regions.return_value = [pointers]
    tables = pool.share_layer_pages(storage, group, kind)
    assert tables[0].tolist() == pointers
    context(tables)


@pytest.mark.parametrize("kind", ["latent", "indexer"])
@pytest.mark.parametrize("world", [4, 8])
def test_peer_addresses_reject_aligned_strided_local_pages(kind, world):
    config = SimpleNamespace(layers=1, draft_layer=1, hidden=6144, selects=lambda layer: True)
    pool = ContinuationPool.for_model(config, slots=2, pages=4, device="cpu")
    name = f"layer0.{kind}"
    cache = pool.pages[name][::2]
    assert cache.data_ptr() % 16 == 0 and not cache.is_contiguous()
    addresses = torch.full((world,), cache.data_ptr(), dtype=torch.int64)
    shards = ContextShards.on(world - 1, world, "cpu")
    with pytest.raises(ValueError, match="contiguous cache pages"):
        dcp.validate_peer_addresses(addresses, cache, shards.rank, world)
    tables = {0: addresses}
    with pytest.raises(ValueError, match="contiguous cache pages"):
        ContextParallel(shards, None, None, None, tables if kind == "latent" else {},
                        tables if kind == "indexer" else {}, KERNEL_PAGE_RECORDS, local_pages={name: cache})


def test_peer_addresses_require_an_allocated_local_tensor():
    addresses = torch.full((4,), 16, dtype=torch.int64)
    with pytest.raises(ValueError, match="local cache tensor"):
        dcp.validate_peer_addresses(addresses, None, 0, 4)
    with pytest.raises(ValueError, match="allocated cache"):
        dcp.validate_peer_addresses(addresses, torch.empty(1, device="meta"), 0, 4)


@pytest.mark.parametrize("component", [PreparedAttention, PreparedIndexer])
def test_prefill_rebind_preserves_sibling_cache_and_peer_table(component, monkeypatch):
    shape = (8, 64, 656) if component is PreparedAttention else (8, 64 * 132)
    backing = torch.empty(shape, dtype=torch.uint8)
    allocation = backing[:4]
    addresses = torch.tensor([16, 32, allocation.data_ptr(), 48])
    context = SimpleNamespace(shards=ContextShards.on(2, 4, "cpu"), slab_positions=KERNEL_PAGE_RECORDS,
                              peers={0: addresses}, index_peers={0: addresses})
    monkeypatch.setattr(attention, "prepare_projection", Mock())
    options = dict(mode="prefill", context=context, cache_only=True)
    prepared = _prepare_with_cache(component, allocation, **options)
    sibling = _prepare_with_cache(component, allocation, rows=2, **options)
    peers, sibling_peers = prepared.peers, sibling.peers
    table_address = peers.data_ptr()
    for table in (peers, sibling_peers):
        assert torch.equal(table, addresses) and table is not addresses

    prepared.rebind_pages(allocation)
    assert prepared.cache is allocation
    replacement = torch.empty_like(allocation)
    updated = torch.tensor([64, 80, replacement.data_ptr(), 96])
    misaligned = updated.clone()
    misaligned[0] += 4
    original = addresses.clone()
    for invalid in (None, torch.tensor([64, 80, backing.data_ptr(), 96])):
        with pytest.raises(ValueError, match="contiguous cache pages"):
            prepared.rebind_pages(backing[::2], peers=invalid)
        assert prepared.cache is allocation
        assert torch.equal(prepared.peers, original)
    for invalid in (None, updated[:3], updated.double(), updated.tolist(), original, misaligned):
        with pytest.raises(ValueError, match="page-pool address"):
            prepared.rebind_pages(replacement, peers=invalid)
        assert prepared.cache is allocation
        assert torch.equal(prepared.peers, original)

    prepared.rebind_pages(replacement, peers=updated)
    assert prepared.cache is replacement and prepared.peers is peers
    assert peers.data_ptr() == table_address and torch.equal(peers, updated)
    assert sibling.cache is allocation and sibling.peers is sibling_peers
    assert torch.equal(sibling_peers, original) and torch.equal(addresses, original)


def _cache_weights(*, selects):
    width = INPUT_WIDTH + (indexer.INDEX_WIDTH if selects else 0)
    shapes = {"input_proj": (width, 6144), "q_b_proj": (256, QUERY_RANK), "key": (1, 192, LATENT),
              "value": (1, LATENT, 256), "o_proj": (6144, 256)}
    if selects:
        shapes.update({"indexer.weights_proj": (32, 6144), "indexer.wq_b": (4096, QUERY_RANK)})
    scalar = torch.zeros((), dtype=torch.bfloat16)
    return {key: scalar.expand(shape) for key, shape in shapes.items()}


def _prepare_with_cache(component, cache, *, mode, context, cache_only, max_cache_pages=None, rows=1,
                        min_model_pages=None, storage=None):
    source = torch.zeros((rows, 6144), dtype=torch.bfloat16)
    metadata = AttentionMetadata.allocate(rows, 1, max_cache_pages or 1, "cpu")
    options = dict(context=context, mode=mode, cache_only=cache_only, layer=0, session=None, name=mode, workspace=None,
                   min_model_pages=min_model_pages, storage=storage)
    weights = _cache_weights(selects=component is PreparedIndexer)
    if component is PreparedIndexer:
        return component(weights, source[:, :QUERY_RANK], source[:, :128], source[:, :32].float(),
                         metadata, cache, None, **options)
    return component(weights, source, metadata, cache, None, heads=1, selects=False, eps=1e-6,
                     softmax_scale=256 ** -0.5, max_cache_pages=max_cache_pages, **options)


@pytest.mark.parametrize("component,page", [
    (PreparedAttention, (KERNEL_PAGE_RECORDS, attention.RECORD_BYTES)),
    (PreparedIndexer, (KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES,)),
])
def test_sharded_prefill_constructor_validates_peer_table(component, page, monkeypatch):
    cache = torch.empty((4, *page), dtype=torch.uint8)
    addresses = torch.tensor([16, 32, cache.data_ptr(), 48])
    tables = {0: addresses}
    context = SimpleNamespace(shards=ContextShards.on(2, 4, "cpu"), slab_positions=KERNEL_PAGE_RECORDS,
                              peers=tables if component is PreparedAttention else {},
                              index_peers=tables if component is PreparedIndexer else {})
    options = dict(mode="prefill", context=context, cache_only=True)
    monkeypatch.setattr(attention, "prepare_projection", Mock())
    prepared = _prepare_with_cache(component, cache, **options)
    assert prepared.cache is cache
    assert torch.equal(prepared.peers, addresses) and prepared.peers is not addresses
    with pytest.raises(ValueError, match="group-local"):
        _prepare_with_cache(component, torch.empty_like(cache), **options)
    misaligned = addresses.clone()
    misaligned[0] += 4
    for invalid, error in ((addresses[:3], "one int64"), (addresses.double(), "one int64"),
                           (torch.tensor([0, 32, cache.data_ptr(), 48]), "positive"), (misaligned, "aligned")):
        tables[0] = invalid
        with pytest.raises(ValueError, match=error):
            _prepare_with_cache(component, cache, **options)


@pytest.mark.parametrize("component", [PreparedAttention, PreparedIndexer])
@pytest.mark.parametrize("world", [1, 4, 8])
def test_peer_address_tables_require_16_byte_alignment(component, world, run_mode):
    pages = PrefillSlabs.allocate(PAGE_RECORDS, "cpu")
    latent = component is PreparedAttention
    cache = pages.records.view(-1, KERNEL_PAGE_RECORDS, attention.RECORD_BYTES) if latent else pages.keys
    addresses = torch.full((world,), cache.data_ptr())
    shards = ContextShards.on(0, world, "cpu")

    @run_mode
    def context(local, peers):
        return ContextParallel(shards, None, None, None, {0: peers} if latent else {}, {} if latent else {0: peers},
                               KERNEL_PAGE_RECORDS, local_pages={"layer0.latent" if latent else "layer0.indexer": local})

    context(cache, addresses)
    error = "cache pages aligned to 16 bytes" if world == 1 else "page-pool addresses aligned to 16 bytes"
    for offset in (1, 4):
        misaligned = _frombuffer_at_offset(cache, offset)
        invalid = addresses.clone()
        invalid[-1] = misaligned.data_ptr()
        with pytest.raises(ValueError, match=error):
            context(misaligned if world == 1 else cache, invalid)
    byte_slice = _aligned_view_with_byte_offset_15(cache)
    with pytest.raises(ValueError, match="divisible by 4 for 32-bit views"):
        context(byte_slice, torch.full_like(addresses, byte_slice.data_ptr()))


def test_peer_cache_checks_outer_strides_in_bytes(run_mode):
    # A singleton dimension can have any stride in a contiguous tensor.
    shape, strides = (2, 1, 8), (8, 1, 1)
    check = run_mode(dcp.require_contiguous_peer_cache)
    check(torch.empty_strided(shape, strides, dtype=torch.int32))
    cache = torch.empty_strided(shape, strides, dtype=torch.uint8)
    assert cache.is_contiguous() and cache.data_ptr() % 16 == 0
    with pytest.raises(ValueError, match="outer strides in bytes must be divisible by 4"):
        check(cache)


@pytest.mark.parametrize("component", [PreparedAttention, PreparedIndexer])
@pytest.mark.parametrize("world", [1, 4, 8])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_cache_construction_and_rebind_require_aligned_word_views(component, world, mode, run_mode, monkeypatch):
    pages = PrefillSlabs.allocate(PAGE_RECORDS, "cpu")
    cache = (pages.records.view(-1, KERNEL_PAGE_RECORDS, attention.RECORD_BYTES)
             if component is PreparedAttention else pages.keys)
    addresses = torch.full((world,), cache.data_ptr())
    tables = {0: addresses}
    context = None if world == 1 else SimpleNamespace(shards=ContextShards.on(0, world, "cpu"),
        slab_positions=KERNEL_PAGE_RECORDS, peers=tables, index_peers=tables)
    declarations = torch.tensor(0)

    def projection(source, *args, **kwargs):
        declarations.add_(1)
        return source

    monkeypatch.setattr(attention, "prepare_projection", projection)

    @run_mode
    def prepare(local):
        return _prepare_with_cache(component, local, mode=mode, context=context, cache_only=True)

    bound = prepare(cache)
    rebind = run_mode(bound.rebind_pages)
    declarations.zero_()
    replacement = torch.empty_like(cache)
    peers = torch.full_like(addresses, replacement.data_ptr())
    for offset in (1, 4):
        misaligned = _frombuffer_at_offset(cache, offset)
        with pytest.raises(ValueError, match="cache pages aligned to 16 bytes"):
            prepare(misaligned)
        with pytest.raises(ValueError, match="cache pages aligned to 16 bytes"):
            rebind(misaligned, peers=peers)
        if bound.peers is not None:
            addresses[-1] += offset
            with pytest.raises(ValueError, match="page-pool addresses aligned to 16 bytes"):
                prepare(cache)
            addresses[-1] -= offset
            invalid = peers.clone()
            invalid[-1] += offset
            with pytest.raises(ValueError, match="page-pool addresses aligned to 16 bytes"):
                rebind(replacement, peers=invalid)
            assert torch.equal(bound.peers, addresses)
        assert bound.cache is cache and declarations.item() == 0
    byte_slice = _aligned_view_with_byte_offset_15(cache).fill_(73)
    tables[0] = torch.full_like(addresses, byte_slice.data_ptr())
    with pytest.raises(ValueError, match="divisible by 4 for 32-bit views"):
        prepare(byte_slice)
    with pytest.raises(ValueError, match="divisible by 4 for 32-bit views"):
        rebind(byte_slice, peers=tables[0])
    assert (byte_slice == 73).all() and bound.cache is cache and declarations.item() == 0
    if bound.peers is not None:
        assert torch.equal(bound.peers, addresses)
    rebind(replacement, peers=peers)
    assert bound.cache is replacement


@pytest.mark.parametrize("component", [PreparedAttention, PreparedIndexer])
@pytest.mark.parametrize("cache_only", [False, True])
@pytest.mark.parametrize("world", [1, 4])
def test_decode_and_cache_only_bindings_require_packed_pages(component, cache_only, world, monkeypatch):
    page = ((KERNEL_PAGE_RECORDS, 656) if component is PreparedAttention
            else (KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES,))
    backing = torch.empty((8, *page), dtype=torch.uint8)
    context = None if world == 1 else SimpleNamespace(shards=ContextShards.on(1, world, "cpu"))
    original = backing[:4]
    monkeypatch.setattr(attention, "prepare_projection", Mock())
    bound = _prepare_with_cache(component, original, mode="decode", context=context, cache_only=True)
    reader = Mock()
    if not cache_only:
        if component is PreparedAttention:
            bound.attention = reader
        else:
            bound.selectors[1] = reader
    short_pages = [(backing[:count], "positive multiple of 4 kernel pages") for count in (0, 1, 2, 3, 5, 6, 7)]
    for invalid, error in (
        *short_pages, (backing[::2], "contiguous cache pages"), (_one_byte_offset_view(backing), "aligned"),
        (backing[..., :-1].contiguous(), "shape"), (backing.to(torch.int8), "uint8"), (backing.to("meta"), "device"),
    ):
        with pytest.raises(ValueError, match=error):
            _prepare_with_cache(component, invalid, mode="decode", context=context, cache_only=cache_only)
        with pytest.raises(ValueError, match=error):
            bound.rebind_pages(invalid)
        assert bound.cache is original
        reader.rebind_cache.assert_not_called()
    bound.rebind_pages(backing)
    assert bound.cache is backing
    if not cache_only:
        reader.rebind_cache.assert_called_once_with(backing)


@pytest.mark.parametrize("component", [PreparedAttention, PreparedIndexer])
def test_sharded_cache_bindings_cover_declared_pool_pages_within_a_larger_context(component, monkeypatch):
    page = ((KERNEL_PAGE_RECORDS, attention.RECORD_BYTES) if component is PreparedAttention
            else (KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES,))
    backing = torch.empty((12, *page), dtype=torch.uint8)
    context = ContextParallel(ContextShards.on(0, 4, "cpu"), None, None, None, {}, {}, KERNEL_PAGE_RECORDS,
                              local_pages={}, min_model_pages=2)
    options = dict(mode="decode", context=context, cache_only=True, max_cache_pages=16)
    monkeypatch.setattr(attention, "prepare_projection", Mock())
    prepared = _prepare_with_cache(component, backing, **options)
    two_pages = backing[:8]
    prepared.rebind_pages(two_pages)
    with pytest.raises(ValueError, match="at least 2 model pages"):
        prepared.rebind_pages(backing[:4])
    assert prepared.cache is two_pages
    with pytest.raises(ValueError, match="at least 2 model pages"):
        _prepare_with_cache(component, backing[:4], **options)


@pytest.mark.parametrize("component,page", [
    (PreparedAttention, (KERNEL_PAGE_RECORDS, attention.RECORD_BYTES)),
    (PreparedIndexer, (KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES,)),
])
@pytest.mark.parametrize("world", [1, 4])
def test_cache_bindings_require_physically_mapped_model_pages(component, page, world, monkeypatch):
    maximum, required_pages = 64, 32
    per_page = PAGE_RECORDS // KERNEL_PAGE_RECORDS
    cache = torch.empty((maximum * per_page, *page), dtype=torch.uint8)
    model_page_bytes = cache.nbytes // maximum
    region = SimpleNamespace(group="KV_PAGES", address=cache.data_ptr(), extent=cache.nbytes, maximum=maximum,
                             nbytes=model_page_bytes)
    storage = SimpleNamespace(dynamic_regions=[region])
    shards = ContextShards.on(0, world, "cpu")
    options = dict(mode="decode", cache_only=True)
    monkeypatch.setattr(attention, "prepare_projection", Mock())

    def prepare(tensor, owner=None):
        if world == 1:
            return _prepare_with_cache(component, tensor, context=None, min_model_pages=required_pages,
                                       storage=owner, **options)
        context = ContextParallel(shards, None, None, None, {}, {}, KERNEL_PAGE_RECORDS,
                                  local_pages={}, min_model_pages=required_pages, storage=owner)
        return _prepare_with_cache(component, tensor, context=context, **options)

    original = torch.empty_like(cache[:required_pages * per_page])
    bound = prepare(original)
    with pytest.raises(ValueError, match="at least 32 model pages"):
        prepare(original[:per_page])
    with pytest.raises(ValueError, match="at least 32 model pages"):
        bound.rebind_pages(original[:per_page])

    with pytest.raises(ValueError, match="mapped physical VMM backing"):
        shards.validate_cache(cache, page, cache.device, min_model_pages=required_pages, storage=storage)
    with pytest.raises(ValueError, match="mapped physical VMM backing"):
        prepare(cache, storage)
    with pytest.raises(ValueError, match="mapped physical VMM backing"):
        bound.rebind_pages(cache, storage=storage)
    assert bound.cache is original and bound.storage is None

    region.nbytes = required_pages * model_page_bytes
    shards.validate_cache(cache, page, cache.device, min_model_pages=required_pages, storage=storage)
    constructed = prepare(cache, storage)
    bound.rebind_pages(cache, storage=storage)
    for prepared in (constructed, bound):
        # The view starts one model page into the region and has only 31 backed pages left.
        with pytest.raises(ValueError, match="mapped physical VMM backing"):
            prepared.rebind_pages(cache[per_page:])
        assert prepared.cache is cache and prepared.storage is storage
    with pytest.raises(ValueError, match="mapped physical VMM backing"):
        shards.validate_cache(cache[required_pages * per_page:], page, cache.device, storage=storage)

    other_region = SimpleNamespace(group="KV_PAGES", address=original.data_ptr(), extent=original.nbytes,
                                   nbytes=model_page_bytes)
    other_storage = SimpleNamespace(dynamic_regions=[other_region])
    with pytest.raises(ValueError, match="must belong to a dynamic region in the supplied storage owner"):
        constructed.rebind_pages(original)
    with pytest.raises(ValueError, match="mapped physical VMM backing is too small for 32 model pages"):
        constructed.rebind_pages(original, storage=other_storage)
    assert constructed.cache is cache and constructed.storage is storage
    other_region.nbytes = required_pages * model_page_bytes
    constructed.rebind_pages(original, storage=other_storage)
    assert constructed.cache is original and constructed.storage is other_storage


@pytest.mark.parametrize("component,page", [
    (PreparedAttention, (KERNEL_PAGE_RECORDS, attention.RECORD_BYTES)),
    (PreparedIndexer, (KERNEL_PAGE_RECORDS * INDEX_RECORD_BYTES,)),
])
@pytest.mark.parametrize("world", [1, 4, 8])
def test_cache_bindings_validate_vmm_regions(component, page, world, run_mode, monkeypatch):
    per_page = PAGE_RECORDS // KERNEL_PAGE_RECORDS
    backing = torch.empty((3 * per_page, *page), dtype=torch.uint8)
    reserved = backing[:2 * per_page]
    region = SimpleNamespace(group="KV_PAGES", address=reserved.data_ptr(), extent=reserved.nbytes,
                             nbytes=reserved[:per_page].nbytes)
    storage = SimpleNamespace(dynamic_regions=[region])
    non_kv_pages = torch.empty_like(backing).split(per_page)
    for pages, tags in zip(non_kv_pages, ({"group": "STATE_ROWS"}, {"group": "OTHER"}, {}), strict=True):
        storage.dynamic_regions.append(SimpleNamespace(address=pages.data_ptr(), extent=pages.nbytes,
                                                       nbytes=pages.nbytes, **tags))
    context = None if world == 1 else SimpleNamespace(shards=ContextShards.on(0, world, "cpu"))
    options = dict(mode="decode", cache_only=True, context=context, min_model_pages=1, storage=storage)
    monkeypatch.setattr(attention, "prepare_projection", lambda source, *args, **kwargs: source)

    @run_mode
    def prepare(cache):
        return _prepare_with_cache(component, cache, **options)

    prepared = prepare(reserved)
    assert prepared.cache is reserved and prepared.storage is storage
    rebind = run_mode(prepared.rebind_pages)
    region.nbytes = region.extent
    last_page = reserved[per_page:]
    assert prepare(last_page).cache is last_page
    rebind(last_page, storage=storage)

    def reject(cache, error):
        with pytest.raises(ValueError, match=error):
            prepare(cache)
        with pytest.raises(ValueError, match=error):
            rebind(cache, storage=storage)
        assert prepared.cache is last_page and prepared.storage is storage

    reject(backing[per_page:], "extends past its dynamic region's virtual extent")
    reject(backing[2 * per_page:], "must belong to a dynamic region")
    for pages in non_kv_pages:
        reject(pages, "must belong to a dynamic region")
    region.nbytes -= 1
    reject(last_page, "mapped physical VMM backing is too small")
    storage.dynamic_regions.clear()
    reject(reserved, "must belong to a dynamic region")


@pytest.fixture
def vmm_layer_setup(monkeypatch):
    required_pages = 32
    config = SimpleNamespace(layers=1, draft_layer=1, hidden=6144, selects=lambda layer: True,
                             norm_eps=1e-6, qk_head_dim=256)
    regions = {}

    def allocate(name, shape, dtype, *, group, maximum, units):
        tensor = torch.empty(shape, dtype=dtype)
        regions[name] = SimpleNamespace(group=group, address=tensor.data_ptr(), extent=tensor.nbytes, maximum=maximum,
                                        nbytes=units * tensor[0].nbytes)
        return tensor

    storage = SimpleNamespace(device_allocate=allocate, dynamic_regions=regions.values())
    pool = ContinuationPool.for_model(config, 2, required_pages, "cpu", draft=True, storage=storage,
                                      maximum_pages=64, maximum_rows=2)
    weights = SimpleNamespace(attention=_cache_weights(selects=True), norms={})
    metadata = AttentionMetadata.allocate(1, 1, required_pages, "cpu")
    monkeypatch.setattr(attention, "prepare_projection", Mock())

    def prepare(layer_index, world, *, min_model_pages=required_pages, context_storage=storage):
        context = None
        if world > 1:
            context = ContextParallel(ContextShards.on(0, world, "cpu"), None, None, None, {}, {}, KERNEL_PAGE_RECORDS,
                                      local_pages=pool.pages, min_model_pages=min_model_pages, storage=context_storage)
        return PreparedLayer(config, layer_index, weights, pool, metadata, None, rows=1, heads=1, mode="decode",
                             runtime=None, coordinator=None, session=None, name="layer", workspace=None,
                             buffers=ExampleBuffers("cpu"), cache_only=True, context=context)

    return pool, regions, prepare


@pytest.mark.parametrize("layer_index", [0, 1], ids=["target", "draft"])
@pytest.mark.parametrize("world", [1, 4, 8])
def test_layer_rejects_index_cache_in_continuation_rows(layer_index, world, vmm_layer_setup):
    pool, regions, prepare = vmm_layer_setup
    indexer = prepare(layer_index, world).indexer
    original = indexer.cache
    required = original[:pool.min_model_pages * (PAGE_RECORDS // KERNEL_PAGE_RECORDS)]
    state_pages = pool.backing.flatten()[:required.numel()].view_as(required)
    region = regions["continuations"]
    assert region.group == "STATE_ROWS" and state_pages.data_ptr() == region.address
    assert state_pages.nbytes <= region.nbytes
    with pytest.raises(ValueError, match="must belong to a dynamic region"):
        indexer.rebind_pages(state_pages)
    assert indexer.cache is original and indexer.storage is pool.storage


@pytest.mark.parametrize("layer_index", [0, 1], ids=["target", "draft"])
@pytest.mark.parametrize("world", [4, 8])
def test_layer_rejects_conflicting_pool_requirements(layer_index, world, vmm_layer_setup):
    pool, _, prepare = vmm_layer_setup
    with pytest.raises(ValueError, match="context and continuation pool minimum model-page requirements must match"):
        prepare(layer_index, world, min_model_pages=1)
    other_storage = SimpleNamespace(**vars(pool.storage))
    with pytest.raises(ValueError, match="context and continuation pool VMM storage owners must match"):
        prepare(layer_index, world, context_storage=other_storage)


@pytest.mark.parametrize("layer_index", [0, 1], ids=["target", "draft"])
@pytest.mark.parametrize("kind", ["latent", "indexer"])
@pytest.mark.parametrize("world", [1, 4, 8])
def test_layer_enforces_pool_backing_at_construction_and_rebind(layer_index, kind, world, vmm_layer_setup):
    pool, regions, prepare = vmm_layer_setup
    required_pages = pool.min_model_pages
    name = f"layer0.{kind}" if layer_index == 0 else f"draft.{kind}"
    region = regions[name]
    model_page_bytes = pool.pages[name][0].nbytes
    region.nbytes = model_page_bytes
    with pytest.raises(ValueError, match="mapped physical VMM backing is too small for 32 model pages"):
        prepare(layer_index, world)
    region.nbytes = required_pages * model_page_bytes
    layer = prepare(layer_index, world)
    bound = layer.attention if kind == "latent" else layer.indexer
    original = bound.cache
    per_page = PAGE_RECORDS // KERNEL_PAGE_RECORDS
    replacement = original[(required_pages - 1) * per_page:]
    with pytest.raises(ValueError, match="mapped physical VMM backing is too small for 32 model pages"):
        bound.rebind_pages(replacement)
    assert bound.cache is original and bound.storage is pool.storage
    region.nbytes += (required_pages - 1) * model_page_bytes
    bound.rebind_pages(replacement)
    assert bound.cache is replacement and bound.storage is pool.storage


@pytest.mark.parametrize("remote,error", [(0, "positive"), (-1, "positive"), (17, "aligned"), (20, "aligned")])
def test_rebind_peers_rejects_invalid_remote_addresses(remote, error):
    shards = ContextShards.on(0, 4, "cpu")
    cache = torch.empty(1)
    addresses = torch.tensor([cache.data_ptr(), 16, 32, 48])
    invalid = addresses.clone()
    invalid[1] = remote
    with pytest.raises(ValueError, match=error):
        shards.rebind_peers(addresses, cache, invalid)
    assert addresses[1].item() == 16
    with pytest.raises(ValueError, match=error):
        shards.rebind_peers(invalid, cache, None)


def test_close_imported_cache_mappings_releases_only_original_remote_mappings():
    from ignition.preparation.peer_storage import PeerStorage

    storage = PeerStorage.__new__(PeerStorage)
    unmapped = []

    def record_unmap(operation, address, size):
        assert operation == "cuMemUnmap"
        unmapped.append((address.value, size.value))

    storage.storage = SimpleNamespace(cuda=SimpleNamespace(call=record_unmap))
    local_cache, local_draft = torch.empty(1), torch.empty(1)
    local, draft = local_cache.data_ptr(), local_draft.data_ptr()
    # Remote 16 is shared by two views, 32 spans two mappings,
    # 64 has no import at construction, and 112 belongs to a separate IPC allocation.
    storage.imported_mappings = {p: [(p, 1)] for p in (16, 32, local, draft, 48, 80, 96, 112)}
    storage.imported_mappings[32].append((36, 1))
    storage.imported = {p: len(parts) for p, parts in storage.imported_mappings.items()}
    context = ContextParallel(ContextShards.on(1, 4, "cpu"), None, None, None,
                              {0: torch.tensor([16, local, 48, 80]), "draft": torch.tensor([32, draft, 64, 96])},
                              {0: torch.tensor([16, draft, 64, 96])}, 64,
                              local_pages={"layer0.latent": local_cache, "draft.latent": local_draft,
                                           "layer0.indexer": local_draft})
    owner = ImportedCacheMappings(storage, context)
    assert unmapped == []
    context.peers[0].fill_(112)
    storage.cudaIpcCloseMemHandle(48)
    assert unmapped == [(48, 1)]
    unmapped.clear()
    # A reopened import can have the same address and extents as the released mapping.
    replacement = [(48, 1)]
    storage.imported_mappings.update({48: replacement, 64: [(64, 1)]})
    storage.imported.update({48: 1, 64: 1})
    owner.close()
    owner.close()
    assert sorted(unmapped) == [(p, 1) for p in (16, 32, 36, 80, 96)]
    assert storage.imported_mappings[48] is replacement
    assert set(storage.imported_mappings) == set(storage.imported) == {local, draft, 48, 64, 112}


def _strided_columns(values):
    return values.repeat_interleave(2, dim=-1)[..., ::2]


@pytest.fixture
def prefill_writers():
    shards = ContextShards.on(0, 4, "cpu")
    cache = PrefillSlabs.allocate(PAGE_RECORDS, "cpu")
    latent = PreparedAttention.__new__(PreparedAttention)
    latent.shards, latent.cache = shards, cache.records.view(-1, KERNEL_PAGE_RECORDS, attention.RECORD_BYTES)
    latent.slab_positions = KERNEL_PAGE_RECORDS
    latent.weights, latent.eps = {"kv_a_layernorm.weight": torch.ones(LATENT)}, 1e-6
    latent.projections = {"input_proj": lambda x: x, "q_b_proj": lambda residual: residual[:, :256]}
    latent.heads, latent.selects = 1, False
    latent.angles, latent.absorb = SimpleNamespace(apply=lambda query, angles: None), lambda x: x
    keys = PreparedIndexer.__new__(PreparedIndexer)
    keys.shards, keys.cache = shards, cache.keys
    keys.slab_pages = 1
    keys.weights = {"indexer.k_norm.weight": torch.ones(128), "indexer.k_norm.bias": torch.zeros(128)}
    return latent, keys


def test_sharded_prefill_writers_read_contiguous_global_slots(prefill_writers):
    latent, keys = prefill_writers
    positions = torch.tensor([0, 5, 1, 6, 2, 7])[::2]
    metadata = AttentionMetadata.for_positions(positions, torch.zeros_like(positions), torch.tensor([[0]]),
                                               shards=latent.shards)
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    source = torch.zeros((3, 256), dtype=torch.bfloat16)
    with (patch.object(attention, "store_glm_latent") as write_latent,
          patch.object(indexer, "store_glm_index_key") as write_key):
        latent.project(source, metadata, None, slabs=slabs)
        keys.store(source[:, :128], metadata, None, slabs=slabs)
    for writer, slab in ((write_latent, slabs.records), (write_key, slabs.keys)):
        slots, cache = writer.call_args.args[4:6]
        assert cache.data_ptr() == slab.data_ptr()
        assert slots.dtype == torch.int64 and slots.data_ptr() == metadata.positions.data_ptr()
        # The cache kernels read slots + row with unit stride.
        assert slots.as_strided((3,), (1,)).tolist() == [0, 1, 2]


@pytest.mark.parametrize("field,validate", [("records", dcp.validate_latent_slab), ("keys", dcp.validate_key_slab)])
def test_prefill_writers_require_contiguous_uint8_pages(field, validate):
    slab = getattr(PrefillSlabs.allocate(2 * KERNEL_PAGE_RECORDS, "cpu"), field)
    for invalid in (None, slab.to(torch.int8), slab[0], slab.unsqueeze(-1), slab[:, :-1].contiguous(),
                    _strided_columns(slab)):
        with pytest.raises(ValueError, match="contiguous uint8"):
            validate(invalid)
    if field == "records":
        with pytest.raises(ValueError, match="multiple of 64 records"):
            validate(slab[:-1])


@pytest.mark.parametrize("field,validate,minimum", [
    ("records", dcp.validate_latent_slab, "min_positions"), ("keys", dcp.validate_key_slab, "min_pages"),
])
def test_slab_validators_require_positive_integer_minimums(field, validate, minimum, run_mode):
    slab = getattr(PrefillSlabs.allocate(2 * KERNEL_PAGE_RECORDS, "cpu"), field)
    run = run_mode(validate)
    for capacity in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            run(slab, **{minimum: capacity})
    for capacity in (1, slab.shape[0]):
        run(slab, **{minimum: capacity}, device=slab.device)


@pytest.mark.parametrize("field,validate", [("records", dcp.validate_latent_slab), ("keys", dcp.validate_key_slab)])
def test_slab_validators_require_16_byte_alignment(field, validate, run_mode):
    slab = getattr(PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu"), field)
    run = run_mode(validate)
    run(slab)
    for offset in (1, 4):
        with pytest.raises(ValueError, match="aligned to 16 bytes"):
            run(_frombuffer_at_offset(slab, offset))


@pytest.fixture
def prefill_operations(prefill_writers, monkeypatch):
    latent, keys = prefill_writers
    keys.slab_pages = 64
    latent.slab_positions = keys.slab_pages * KERNEL_PAGE_RECORDS
    slabs = PrefillSlabs.allocate(latent.slab_positions, "cpu")
    source = torch.zeros((1, 6144), dtype=torch.bfloat16)
    metadata = AttentionMetadata.for_positions(torch.tensor([2048]), torch.tensor([0]),
                                               torch.tensor([[-1, -1, 0]], dtype=torch.int32), shards=latent.shards)
    calls = torch.tensor(0)

    def observe(fn=None):
        def counted(*args, **kwargs):
            # Tensor mutations count execution in both the eager and compiled forwards.
            calls.add_(1)
            if fn is not None:
                return fn(*args, **kwargs)
        return counted

    monkeypatch.setattr(attention, "store_glm_latent", observe())
    monkeypatch.setattr(indexer, "store_glm_index_key", observe())
    monkeypatch.setattr(attention, "pull_marked", observe())
    monkeypatch.setattr(indexer, "pull_keys", observe())
    monkeypatch.setattr(indexer, "quantize_glm_index_query", observe())
    latent.peers = torch.full((latent.shards.world,), latent.cache.data_ptr())
    latent.selects, latent.gather = True, None
    latent.projections.update({"input_proj": observe(lambda x: x[:, :INPUT_WIDTH + 128]),
                               "indexer.weights_proj": lambda x: x[:, :32].float(), "o_proj": lambda x: x})
    latent.absorb = lambda x: x.new_zeros((*x.shape[:-1], LATENT))
    latent.expand = lambda x: x[..., :256]
    latent.attention = observe(lambda q, *args, **kwargs: q[..., :LATENT])
    keys.peers = torch.full((keys.shards.world,), keys.cache.data_ptr())
    keys.mode, keys.gather, keys.bounds = "prefill", None, ((0, 1),)
    keys.projection = observe(lambda x: x)
    keys.selectors = {1: observe(lambda q, *args, **kwargs: q.new_empty((1, 0), dtype=torch.int32))}
    layer = PreparedLayer.__new__(PreparedLayer)
    layer.attention, layer.indexer = latent, keys
    layer._normalized = observe(lambda hidden, name: hidden)
    selection = attention.Selection(torch.empty((1, 0), dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
    residual, key, weights = source[:, :QUERY_RANK], source[:, :128], source[:, :32].float()
    entries = {
        "project": (latent.project, (source, metadata, None), 3),
        "attend": (latent.attend, (source[:, None, :LATENT + attention.ROTARY], selection, metadata), 2),
        "store": (keys.store, (key, metadata, None), 2),
        "index": (keys, (residual, key, weights, metadata, None), 6),
        "layer": (layer.attention_part, (source, metadata, None, selection), 12),
    }
    return slabs, layer, calls, entries


@pytest.mark.parametrize("entry,field", [
    ("project", "records"), ("attend", "records"), ("attend", "marks"), ("store", "keys"),
    ("index", "keys"), ("index", "records"), ("index", "marks"),
    ("layer", "keys"), ("layer", "records"), ("layer", "marks"),
])
def test_prefill_operand_errors_precede_writes_and_launches(entry, field, run_mode, prefill_operations):
    slabs, _, calls, entries = prefill_operations
    operation, args, valid_calls = entries[entry]
    run = run_mode(operation)
    run(*args, slabs=slabs)
    assert calls.item() == valid_calls
    calls.zero_()
    tensor = getattr(slabs, field)
    invalid = [(slabs._replace(**{field: _frombuffer_at_offset(tensor, offset)}), "aligned to 16 bytes")
               for offset in (1, 4)]
    invalid.append((slabs._replace(**{field: tensor.to("meta")}), "device"))
    if field != "marks":
        byte_slice = _aligned_view_with_byte_offset_15(tensor)
        invalid.append((slabs._replace(**{field: byte_slice}), "int32 word view"))
    if field == "keys":
        invalid.append((slabs._replace(keys=tensor[:32]), "at least 64 pages"))
    elif field == "records":
        invalid.append((slabs._replace(records=tensor[:2048], marks=slabs.marks[:2049]), "at least 4096 positions"))
    else:
        for marks in (tensor[:-1], _strided_columns(tensor), tensor.to(torch.int8), None):
            invalid.append((slabs._replace(marks=marks), "position marks"))
    for supplied, message in invalid:
        with pytest.raises(ValueError, match=message):
            run(*args, slabs=supplied)
        assert calls.item() == 0


@pytest.mark.parametrize("entry", ["project", "attend", "store", "index", "layer"])
def test_prefill_slab_presence_matches_preparation(entry, run_mode, prefill_operations):
    slabs, layer, calls, entries = prefill_operations
    operation, args, _ = entries[entry]
    run = run_mode(operation)
    with pytest.raises(ValueError, match="requires prefill slabs"):
        run(*args)
    layer.attention.slab_positions = layer.indexer.slab_pages = 0
    layer.attention.peers = layer.indexer.peers = None
    with pytest.raises(ValueError, match="prepared for context-parallel prefill"):
        run(*args, slabs=slabs)
    assert calls.item() == 0


@pytest.mark.parametrize("reuse", [False, True], ids=["no-indexer", "reuse-selection"])
def test_layer_with_a_supplied_selection_only_requires_latent_records_and_marks(reuse, run_mode, prefill_operations):
    slabs, layer, calls, entries = prefill_operations
    if not reuse:
        layer.indexer = None
    operation, args, _ = entries["layer"]
    run = run_mode(operation)
    slabs = slabs._replace(keys=slabs.keys[:0])
    run(*args, slabs=slabs, reuse_selection=reuse)
    assert calls.item() == 6
    calls.zero_()
    with pytest.raises(ValueError, match="position marks"):
        run(*args, slabs=slabs._replace(marks=slabs.marks[:-1]), reuse_selection=reuse)
    assert calls.item() == 0


@pytest.fixture
def forbid_kernel_launch(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("context kernel launched with empty or invalid metadata")

    monkeypatch.setattr(dcp, "_launch", fail)


@pytest.mark.parametrize("pull", [dcp.pull_keys, dcp.pull_marked])
def test_prefill_pull_validates_tables_and_skips_empty_tables_or_slabs(pull, forbid_kernel_launch):
    shards = ContextShards.on(0, 2, "cpu")
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    begin = torch.tensor([1])
    if pull is dcp.pull_keys:
        slab = slabs.keys
        operands = (begin, slab, shards)
        empty_slab = (begin, slab[:0], shards)
    else:
        slab = slabs.records
        operands = (slabs.marks, begin, slab, shards)
        empty_slab = (slabs.marks[:1], begin, slab[:0], shards)
    addresses = torch.tensor([slab.data_ptr()] * shards.world)
    table = torch.tensor([0], dtype=torch.int32)
    for invalid in (addresses.int(), addresses[:1], addresses[None], addresses.tolist()):
        with pytest.raises(ValueError, match="page-pool address"):
            pull(invalid, table, *operands)
    for invalid in (table[None], table.tolist(), table.float(), table.bool(), table[:0].float(), table[:0].bool()):
        with pytest.raises(ValueError, match="page-table row"):
            pull(addresses, invalid, *operands)
    for offset in (1, 4):
        misaligned = _frombuffer_at_offset(slab, offset)
        for pages in (table, table[:0]):
            with pytest.raises(ValueError, match="aligned to 16 bytes"):
                pull(addresses, pages, *operands[:-2], misaligned, shards)
    slab.fill_(73)
    pull(addresses, table[:0], *operands)
    pull(addresses, table, *empty_slab)
    assert (slab == 73).all()


@pytest.mark.parametrize("pull", [dcp.pull_keys, dcp.pull_marked])
@pytest.mark.parametrize("world", [1, 4, 8])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_prefill_pull_rejects_invalid_peer_pointers(pull, world, compiled, monkeypatch):
    shards = ContextShards.on(0, world, "cpu")
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    slab = slabs.keys if pull is dcp.pull_keys else slabs.records
    slab.fill_(73)
    slabs.marks.fill_(1)
    source = torch.zeros_like(slab)
    addresses = torch.full((world,), source.data_ptr(), dtype=torch.int64)
    table, begin = torch.tensor([0], dtype=torch.int32), torch.tensor([world])
    run = pull
    if compiled:
        # A CPU tensor write makes reaching the Triton launch visible in the full graph.
        def write_slab(kernel, grid, args, **meta):
            args[-2].zero_()

        monkeypatch.setattr(dcp, "_launch", write_slab)
        torch.compiler.reset()
        run = torch.compile(pull, fullgraph=True, backend="eager")

    for pages, dest in ((table, slab), (table[:0], slab), (table, slab[:0])):
        marks = () if pull is dcp.pull_keys else (slabs.marks[:dest.shape[0] + 1],)
        args = (pages, *marks, begin, dest, shards)
        for pointer in (source.data_ptr() + 4, 0, -16):
            addresses[-1] = pointer
            # A non-positive pointer must be rejected even when no token will dereference it.
            begin.fill_(world if pointer > 0 else 0)
            with pytest.raises(ValueError, match="positive page-pool addresses aligned to 16 bytes"):
                run(addresses, *args)
            assert (slab == 73).all()
        with pytest.raises(ValueError, match="prefill pulls require allocated page-pool addresses"):
            run(addresses.to("meta"), *args)


@requires_cuda
def test_prefill_pulls_capture_with_device_rank_and_peer_tables():
    source = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cuda")
    dest = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cuda")
    key_addresses = torch.tensor([source.keys.data_ptr()], device="cuda")
    record_addresses = torch.tensor([source.records.data_ptr()], device="cuda")
    table = torch.zeros(1, dtype=torch.int32, device="cuda")
    index = torch.zeros(1, dtype=torch.int64, device="cuda")
    begin = torch.full_like(index, KERNEL_PAGE_RECORDS)
    source.keys.zero_()
    source.records.zero_()
    dest.marks.fill_(1)

    def pull():
        shards = ContextShards(0, 1, index)
        dcp.validate_peer_addresses(key_addresses, source.keys, shards.rank, shards.world)
        dcp.pull_keys(key_addresses, table, begin, dest.keys, shards)
        dcp.pull_marked(record_addresses, table, dest.marks, begin, dest.records, shards)

    pull()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pull()
    source.keys.fill_(37)
    source.records.fill_(73)
    graph.replay()
    assert torch.equal(dest.keys, source.keys) and torch.equal(dest.records, source.records)


@pytest.mark.parametrize("pull", [dcp.pull_keys, dcp.pull_marked])
@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("width", [0, 1], ids=["empty-table", "mapped-page"])
def test_compiled_prefill_pull_checks_slab_address_before_launch(pull, backend, width, monkeypatch):
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    slab, marks = (slabs.keys, ()) if pull is dcp.pull_keys else (slabs.records, (slabs.marks,))
    addresses = torch.tensor([slab.data_ptr()])
    table = torch.zeros(width, dtype=torch.int32)
    begin, shards = torch.tensor([1]), ContextShards()
    if width:
        # A write to the page table makes entry into the Triton launch observable on CPU.
        def record_launch(kernel, grid, args, **meta):
            args[1].fill_(1)

        monkeypatch.setattr(dcp, "_launch", record_launch)
    run = torch.compile(pull, fullgraph=True, backend=backend)
    with pytest.raises(ValueError, match="aligned to 16 bytes"):
        run(addresses, table, *marks, begin, _one_byte_offset_view(slab), shards)
    assert table.tolist() == [0] * width
    run(addresses, table, *marks, begin, slab, shards)
    assert table.tolist() == [1] * width
    table.zero_()

    for offset in (1, 4):
        with pytest.raises(ValueError, match="aligned to 16 bytes"):
            run(addresses, table, *marks, begin, _frombuffer_at_offset(slab, offset), shards)
        assert table.tolist() == [0] * width


@pytest.mark.parametrize("pull", [dcp.pull_keys, dcp.pull_marked])
def test_prefill_pull_requires_one_int64_begin_on_the_slab_device(pull, forbid_kernel_launch):
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    addresses, table = torch.tensor([12]), torch.tensor([0], dtype=torch.int32)
    for begin in (torch.empty(0, dtype=torch.int64), torch.tensor([0, 1]), torch.tensor([0], dtype=torch.int32),
                  torch.empty(1, dtype=torch.int64, device="meta")):
        for pages, capacity in ((table, slabs), (table[:0], slabs), (table, PrefillSlabs.allocate(0, "cpu"))):
            with pytest.raises(ValueError, match="begin.*one int64 position"):
                if pull is dcp.pull_marked:
                    pull(addresses, pages, capacity.marks, begin, capacity.records, ContextShards())
                else:
                    pull(addresses, pages, begin, capacity.keys, ContextShards())


def test_selection_validates_position_and_page_table_rows_before_launch(forbid_kernel_launch):
    shards = ContextShards.on(1, 4, "cpu")
    selected = torch.zeros((2, 4), dtype=torch.int32)
    candidates = selected.long()[:, None].expand(-1, shards.world, -1)
    positions = torch.tensor([1, 2])
    tables = torch.zeros((2, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="one position per row"):
        global_records(selected, positions[:1])
    for select, indices in ((shards.local_records, selected), (shards.merged_records, candidates)):
        for pages in (tables, tables[:, :0]):
            with pytest.raises(ValueError, match="one position per row"):
                select(indices, positions[:1], pages)
            with pytest.raises(ValueError, match="one page-table row"):
                select(indices, positions, pages[:1])


@pytest.mark.parametrize("width", [0, 1, 2])
def test_record_selection_requires_integer_kernel_operands(width, forbid_kernel_launch):
    shards = ContextShards.on(0, 4, "cpu")
    selected = torch.zeros((1, width), dtype=torch.int32)
    candidates = selected.long()[:, None].expand(-1, shards.world, -1)
    positions = torch.tensor([0])
    tables = torch.tensor([[0]], dtype=torch.int32)
    for select, indices, args in ((shards.local_records, selected, (tables,)), (global_records, selected, ()),
                                  (shards.merged_records, candidates, (tables,))):
        wrong_dtype = torch.int32 if indices.dtype == torch.int64 else torch.int64
        for invalid in (indices.to(wrong_dtype), indices.float(), indices.tolist()):
            with pytest.raises(ValueError, match=str(indices.dtype)):
                select(invalid, positions, *args)
        for invalid in (positions.float(), positions.bool()):
            with pytest.raises(ValueError, match="one position per row"):
                select(indices, invalid, *args)
    for select, indices in ((shards.local_records, selected), (shards.merged_records, candidates)):
        for invalid in (None, torch.tensor([[1.9]]), tables.bool()):
            with pytest.raises(ValueError, match="page-table row"):
                select(indices, positions, invalid)


def test_zero_column_selections_return_empty_records_and_clear_marks(forbid_kernel_launch):
    shards = ContextShards.on(1, 4, "cpu")
    selected = torch.empty((2, 0), dtype=torch.int32)
    tables = torch.zeros((2, 1), dtype=torch.int32)
    positions = torch.tensor([1, 2])
    marks = torch.ones(3, dtype=torch.uint8)
    packed = shards.pack_candidates(selected, selected.float())
    assert packed.shape == (2, 0) and packed.dtype == torch.int64
    candidates = packed[:, None].expand(-1, shards.world, -1)
    for records, counts in (global_records(selected, positions, marks=marks),
                            shards.local_records(selected, positions, tables),
                            shards.merged_records(candidates, positions, tables)):
        assert records.shape == (2, 0) and counts.tolist() == [0, 0]
        assert records.dtype == counts.dtype == torch.int32
    assert marks.tolist() == [0, 0, 0]


def test_selection_rejects_non_power_of_two_widths(forbid_kernel_launch):
    shards = ContextShards.on(1, 4, "cpu")
    selected = torch.zeros((1, 3), dtype=torch.int32)
    candidates = selected.long()[:, None].expand(-1, shards.world, -1)
    positions, tables = torch.tensor([2]), torch.tensor([[0]], dtype=torch.int32)
    for select, args in ((shards.pack_candidates, (selected, selected.float())),
                         (shards.local_records, (selected, positions, tables)),
                         (shards.merged_records, (candidates, positions, tables)),
                         (global_records, (selected, positions))):
        with pytest.raises(ValueError, match="power-of-two width"):
            select(*args)


@pytest.mark.parametrize("width", [0, 4], ids=["empty", "nonempty"])
def test_pack_candidates_rejects_incompatible_indices_and_scores(width, forbid_kernel_launch):
    shards = ContextShards()
    selected = torch.zeros((2, width), dtype=torch.int32)
    scores = torch.zeros_like(selected, dtype=torch.float32)
    for indices, values in ((selected[0], scores[0]), (selected.long(), scores), (selected.tolist(), scores)):
        with pytest.raises(ValueError, match="candidate indices"):
            shards.pack_candidates(indices, values)
    for invalid in (scores[:1], scores.T, scores.half(), scores.to("meta"), scores.tolist()):
        with pytest.raises(ValueError, match="candidate scores"):
            shards.pack_candidates(selected, invalid)


def test_position_mark_layout_and_empty_marks(forbid_kernel_launch):
    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    with pytest.raises(ValueError, match="whole 64-record key pages"):
        PrefillSlabs.allocate(KERNEL_PAGE_RECORDS + 1, "cpu")
    selected = torch.tensor([[0, 1], [-1, 2]], dtype=torch.int32)
    positions = torch.tensor([1, 2])
    for invalid in (_strided_columns(slabs.marks), slabs.marks.int(), slabs.marks[None], []):
        with pytest.raises(ValueError, match="position marks"):
            global_records(selected, positions, marks=invalid)
        with pytest.raises(ValueError, match="position marks"):
            dcp.pull_marked(torch.tensor([slabs.records.data_ptr()]), torch.tensor([0]), invalid,
                            positions[:1], slabs.records, ContextShards())
    records, counts = global_records(selected, positions, marks=slabs.marks[:0])
    assert records.dtype == counts.dtype == torch.int32
    assert records.tolist() == [[-1, -1], [-1, -1]]
    assert counts.tolist() == [0, 0]


def _check_prefill_pull_page_bounds():
    shards = ContextShards.on(0, 2, "cpu")
    table = _strided_columns(torch.tensor([-1, 0], dtype=torch.int32))
    page_tokens = PAGE_RECORDS * shards.world
    capacity = table.numel() * page_tokens
    slabs = PrefillSlabs.allocate(capacity + KERNEL_PAGE_RECORDS, "cpu")
    peers = [PrefillSlabs.allocate(PAGE_RECORDS, "cpu") for _ in range(shards.world)]
    for rank, peer in enumerate(peers):
        peer.keys.fill_(rank + 1)
        peer.records.fill_(rank + 1)
    key_addresses = _strided_columns(torch.tensor([peer.keys.data_ptr() for peer in peers]))
    record_addresses = _strided_columns(torch.tensor([peer.records.data_ptr() for peer in peers]))
    slabs.marks.zero_()
    slabs.marks[[0, page_tokens, page_tokens + 1, capacity - 1, capacity]] = 1
    tokens = torch.arange(slabs.records.shape[0])
    for chunk_start in (page_tokens + 1, capacity + 1):
        slabs.keys.zero_()
        slabs.records.zero_()
        begin = torch.tensor([chunk_start])
        dcp.pull_keys(key_addresses, table, begin, slabs.keys, shards)
        dcp.pull_marked(record_addresses, table, slabs.marks, begin, slabs.records, shards)

        mapped = (tokens >= page_tokens) & (tokens < min(chunk_start, capacity))
        expected = torch.where(mapped, tokens % shards.world + 1, 0).byte()
        pages = expected.view(-1, KERNEL_PAGE_RECORDS)
        values = pages.repeat_interleave(INDEX_RECORD_BYTES - 4, dim=1)
        scales = pages.repeat_interleave(4, dim=1)
        assert torch.equal(slabs.keys, torch.cat((values, scales), dim=1))
        marked = expected.masked_fill(slabs.marks[:-1] == 0, 0)
        assert torch.equal(slabs.records, marked[:, None].expand_as(slabs.records))


def _check_prefill_pull_slab_bounds():
    shards = ContextShards()
    table = torch.tensor([0], dtype=torch.int32)
    peer = PrefillSlabs.allocate(PAGE_RECORDS, "cpu")
    slabs = PrefillSlabs.allocate(2 * KERNEL_PAGE_RECORDS, "cpu")

    peer.records.fill_(1)
    slabs.records.fill_(73)
    marks = slabs.marks[:2].fill_(1)
    dcp.pull_marked(torch.tensor([peer.records.data_ptr()]), table, marks, torch.tensor([2]), slabs.records[:1], shards)
    assert torch.equal(slabs.records[0], peer.records[0])
    assert (slabs.records[1:] == 73).all()

    peer.keys.fill_(2)
    slabs.keys.fill_(73)
    begin = torch.tensor([KERNEL_PAGE_RECORDS + 1])
    # Whole key pages contain an exact number of launch tiles, so guard bytes alone cannot detect an oversized bound.
    with patch.object(dcp, "_launch", wraps=dcp._launch) as launch:
        dcp.pull_keys(torch.tensor([peer.keys.data_ptr()]), table, begin, slabs.keys[:1], shards)
    _, _, kernel_begin, _, _ = launch.call_args.args[2]
    assert kernel_begin.item() == KERNEL_PAGE_RECORDS
    assert torch.equal(slabs.keys[0], peer.keys[0])
    assert (slabs.keys[1] == 73).all()


def _check_negative_first_excludes_padding():
    shards = ContextShards()
    selected = torch.tensor([[-1, 1]], dtype=torch.int32)
    positions = torch.tensor([1])
    table = torch.tensor([[0]], dtype=torch.int32)
    candidates = shards.pack_candidates(selected, selected.float()).unsqueeze(1)
    # Packed candidates also carry a padding sentinel independent of the lower position bound.
    with patch.object(dcp, "_launch", wraps=dcp._launch) as launch:
        merged = shards.merged_records(candidates, positions, table, first=-1)
    assert launch.call_args.kwargs["FIRST"] == 0
    for records, counts in (merged, shards.local_records(selected, positions, table, first=-1),
                            global_records(selected, positions, first=-1)):
        assert records.tolist() == [[1, -1]]
        assert counts.tolist() == [1]


def _check_global_mark_bounds():
    backing = torch.full((6,), 73, dtype=torch.uint8)
    selected = torch.tensor([[1, 2, 3, 0], [1, 0, -1, 3], [2, 1, 3, 0]], dtype=torch.int32)
    records, counts = global_records(selected, torch.tensor([3, 0, -1]), first=-1, marks=backing[1:3])
    assert records.tolist() == [[0, 1, -1, -1], [0, -1, -1, -1], [-1] * 4]
    assert counts.tolist() == [2, 1, 0]
    assert backing.tolist() == [73, 1, 1, 73, 73, 73]


def _check_sharded_prefill_slab_selection():
    from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference

    def reference(query, weights, pages, lengths, active, *, cache):
        logits = paged_decode_logits_reference(q_fp8=torch.zeros_like(query), weights=torch.ones_like(weights),
            index_k_cache=cache, real_page_table=pages, query_row_to_batch=torch.zeros_like(lengths),
            seqlens_per_query=lengths)
        # b12x can enumerate the entire visible prefix for short rows, including any hole inside it.
        assert logits[:, :lengths.item()].isfinite().all()
        scores, indices = logits.topk(TOPK)
        slab_pages = pages.gather(1, indices // KERNEL_PAGE_RECORDS)
        physical = slab_pages * KERNEL_PAGE_RECORDS + indices % KERNEL_PAGE_RECORDS
        return physical.int().masked_fill(~scores.isfinite(), -1)

    shards = ContextShards.on(0, 4, "cpu")
    page_tokens = shards.world * PAGE_RECORDS
    peer_keys = PrefillSlabs.allocate(PAGE_RECORDS, "cpu").keys.zero_()
    peers = torch.full((shards.world,), peer_keys.data_ptr(), dtype=torch.int64)
    source = torch.empty((1, QUERY_RANK), dtype=torch.bfloat16)
    weights = {"indexer.wq_b": source[0, :1].expand(4096, QUERY_RANK)}
    head_weights = torch.ones((1, 32), dtype=torch.float32)

    def select(slabs, selector, blocks, position):
        table = torch.tensor([blocks], dtype=torch.int32)
        metadata = AttentionMetadata.for_positions(torch.tensor([position]), torch.tensor([0]), table, shards=shards)
        context = SimpleNamespace(shards=shards, slab_positions=slabs.records.shape[0], index_peers={0: peers})
        with (patch.object(indexer, "PreparedSparseIndexer", return_value=selector) as operator,
              patch.object(indexer, "UnquantizedProjection", return_value=lambda tensor: tensor)):
            prepared = PreparedIndexer(weights, source, source[:, :128], head_weights, metadata, peer_keys, None,
                                       mode="prefill", session=None, name="prefill", workspace=None, context=context,
                                       layer=0)
        assert operator.call_args.kwargs["caps"].output_index_space == "physical"
        with patch.object(indexer, "quantize_glm_index_query"), patch.object(prepared, "store"):
            return prepared(source, source[:, :128], head_weights, metadata, None, slabs=slabs)

    slabs = PrefillSlabs.allocate(2 * page_tokens + KERNEL_PAGE_RECORDS, "cpu")
    slabs.keys.zero_()
    for blocks, position, expected in (([-1, 0], page_tokens, [page_tokens]),
                                       ([-1, 0], 2 * page_tokens, list(range(page_tokens, 2 * page_tokens))),
                                       ([0, -1, 0], 2 * page_tokens + 17,
                                        [*range(page_tokens), *range(2 * page_tokens, 2 * page_tokens + 18)]),
                                       ([], 2 * page_tokens, [])):
        records, counts = select(slabs, reference, blocks, position)
        assert counts.tolist() == [len(expected)]
        assert records[0, :len(expected)].tolist() == expected
        assert (records[0, len(expected):] == -1).all()
        assert slabs.marks[:-1].nonzero().flatten().tolist() == expected

    slabs = PrefillSlabs.allocate(KERNEL_PAGE_RECORDS, "cpu")
    discard = slabs.records.shape[0]
    assert slabs.keys.shape[0] * KERNEL_PAGE_RECORDS == discard == slabs.marks.numel() - 1
    slabs.marks.fill_(73)
    records, counts = select(slabs, Mock(return_value=torch.tensor([[discard]], dtype=torch.int32)), [0], discard)
    assert counts.tolist() == [0] and records.tolist() == [[-1]]
    assert slabs.marks.tolist() == [0] * discard + [73]


def _check_global_record_order(device):
    selected = torch.tensor([[9, 4, -1, 0, 6, 8, 1, 3], [3, 1, -1, 2, 9, 0, 5, 8],
                             [1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32, device=device)
    positions = _strided_columns(torch.tensor([7, 3, -1], device=device))
    expected = selected.new_tensor([[1, 3, 4, 6, -1, -1, -1, -1], [1, 2, 3, -1, -1, -1, -1, -1], [-1] * 8])
    marks = torch.empty(11, dtype=torch.uint8, device=device)
    for columns in ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [5, 3, 0, 1, 7, 6, 2, 4]):
        marks.fill_(255)
        records, counts = global_records(_strided_columns(selected[:, columns]), positions, first=1, marks=marks)
        assert torch.equal(records, expected)
        assert counts.tolist() == [4, 3, 0]
        assert marks.tolist() == [0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0]

    largest = torch.iinfo(torch.int32).max
    selected = torch.tensor([[largest, -1]], dtype=torch.int32, device=device)
    records, counts = global_records(selected, torch.tensor([largest], dtype=torch.int64, device=device), marks=None)
    assert records.tolist() == [[largest, -1]] and counts.tolist() == [1]


def _check_decode_cutoff(world, device, topk=TOPK):
    # One row ranks position zero first and every other position by descending ID.
    # The other has one more tied position than the selection can hold.
    longest = topk + topk // 8 + 1
    sizes = torch.tensor([longest, topk + 1], device=device)
    local = torch.arange(topk, dtype=torch.int32, device=device)
    shards = [ContextShards.on(rank, world, device) for rank in range(world)]
    pages = torch.arange((longest + 256 * world - 1) // (256 * world), dtype=torch.int32, device=device)
    highest_ids = torch.arange(longest - topk + 1, longest, device=device)
    winners_by_row = (torch.cat((local[:1], highest_ids)), local)
    positions = _strided_columns(sizes - 1)
    for columns in (local, local.flip(0)):
        candidates = []
        for rank, shard in enumerate(shards):
            logical = columns * world + rank
            indices = torch.where(logical < sizes[:, None], columns, -1)
            scores = torch.stack((torch.where(logical == 0, longest, logical).float(),
                                  torch.where(logical == 0, -0.0, 0.0)))
            candidates.append(shard.pack_candidates(_strided_columns(indices), _strided_columns(scores)))
        gathered = _strided_columns(torch.stack(candidates, dim=1))
        for table in (pages, pages.flip(0) + 3):
            tables = _strided_columns(table).expand(2, -1)
            for first in (0, 1):
                for rank, shard in enumerate(shards):
                    records, counts = shard.merged_records(gathered, positions, tables, first=first)
                    for row, winners in enumerate(winners_by_row):
                        owned = winners[(winners >= first) & (winners % world == rank)] // world
                        expected = table[owned.long() // 256] * 256 + owned % 256
                        count = counts[row].item()
                        assert count == expected.numel()
                        assert torch.equal(records[row, :count], expected)
                        assert (records[row, count:] == -1).all()


def _check_record_page_bounds(shard, device):
    rank, world = shard.rank, shard.world
    local = torch.tensor([[0, 255, 256, 512], [1, 256, 511, 512]], dtype=torch.int32, device=device)
    selected = _strided_columns(local * world + rank)
    positions = _strided_columns(local.new_tensor([512, 256]) * world + rank)
    tables = _strided_columns(local.new_tensor([[3, 1], [-1, 7]]))
    packed = shard.pack_candidates(local, local.float())
    candidates = packed.new_full((2, world, 4), torch.iinfo(torch.int64).min)
    candidates[:, rank] = packed
    for table, expected, lengths in (
        (tables, [[768, 1023, 256, -1], [1792, -1, -1, -1]], [3, 1]),
        (tables[:, :0], [[-1] * 4] * 2, [0, 0]),
    ):
        for records, counts in (shard.local_records(selected, positions, table),
                                shard.merged_records(candidates, positions, table)):
            assert records.dtype == counts.dtype == torch.int32
            assert records.tolist() == expected
            assert counts.tolist() == lengths
    if tables.is_cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            records, counts = shard.merged_records(candidates, positions, tables)
        tables[:, 1].fill_(-1)
        graph.replay()
        assert records.tolist() == [[768, 1023, -1, -1], [-1] * 4]
        assert counts.tolist() == [2, 0]


def test_selection_kernels_with_triton_interpreter():
    subprocess.run([sys.executable, __file__], env=dict(os.environ, TRITON_INTERPRET="1"), check=True)


@requires_cuda
def test_prefill_records_and_marks_are_permutation_invariant():
    _check_global_record_order("cuda")


@requires_cuda
@pytest.mark.parametrize("world", [4, 8])
def test_decode_cutoff_keeps_exact_positions_across_enumerations_and_allocations(world):
    _check_decode_cutoff(world, "cuda")
    _check_record_page_bounds(ContextShards.on(world - 1, world, "cuda"), "cuda")


def _attention_inputs(device, rank):
    """Each token group supplies a distinct value channel. Head zero weights two groups equally."""
    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)

    heads = torch.arange(8, device=device)
    tokens = torch.arange(TOPK + 1, device=device)
    source = zeros(TOPK + 1, 6144)
    source[:, 0] = 1
    source[1:, 1] = 1
    source[tokens, 2 + tokens % 8] = 1
    weights = {
        "input_proj": zeros(2752, 6144), "q_b_proj": zeros(8 * 256, 2048),
        "key": zeros(8, 192, 512), "value": zeros(8, 512, 256), "o_proj": zeros(6144, 8 * 256),
        "indexer.wq_b": zeros(32 * 128, 2048), "indexer.weights_proj": zeros(32, 6144),
        "q_a_layernorm.weight": zeros(2048).fill_(1), "kv_a_layernorm.weight": zeros(512).fill_(1),
        "indexer.k_norm.weight": zeros(128).fill_(1), "indexer.k_norm.bias": zeros(128),
    }
    projection = weights["input_proj"]
    projection[0, 0] = 1
    projection[QUERY_RANK + heads, 2 + heads] = 1
    projection[QUERY_RANK + LATENT, 0] = 1
    # The first unrotated index dimension scores positions 1 through 2048 above position zero.
    # The rotary dimensions also distinguish records within each token group.
    projection[INPUT_WIDTH + 64, 1] = 1
    projection[INPUT_WIDTH + heads, 2 + heads] = 1
    weights["indexer.wq_b"][64, 0] = 1
    weights["indexer.weights_proj"][0, 0] = 1
    weights["q_b_proj"][heads * 256, 0] = 1
    weights["key"][heads, 0, (heads + rank) % 8] = 4
    weights["key"][0, 0, (rank + 1) % 8] = 4
    weights["value"][:, heads, heads] = 1
    lanes = torch.arange(64, device=device)
    weights["o_proj"][lanes, lanes // 8 * 256 + lanes % 8] = 1
    return source, weights


def _prepare_attention_modes(source, weights, cache, keys, context, session, arena):
    from hyperflare_recipes.components.rotary import PreparedRotaryAngles

    buffers = ExampleBuffers(source.device)
    modes = {}
    for mode, rows in (("prefill", TOPK // 2), ("decode", 1)):
        meta = AttentionMetadata.allocate(rows, 1, cache.shape[0] // 4, source.device)
        angles = PreparedRotaryAngles(meta.positions, rotary_frequencies(1_000_000, source.device))
        width = 1 if context is None else context.shards.world
        common = dict(mode=mode, session=session, workspace=arena, buffers=buffers, context=context, layer=0)
        attention = PreparedAttention(weights, source[:rows], meta, cache, angles, heads=8, selects=True,
                                      eps=1e-6, softmax_scale=256 ** -0.5, name=f"w{width}.{mode}.mla", **common)
        indexer = PreparedIndexer(weights, buffers("residual", rows, 2048), buffers("key", rows, 128),
                                  buffers("weights", rows, 32, dtype=torch.float32), meta, keys, angles,
                                  name=f"w{width}.{mode}.index", **common)
        modes[mode] = attention.functional(session=session), indexer.functional(session=session), angles.functional()
    return modes


def _run_attention_chunk(operators, source, positions, table, slabs):
    attention, indexer, rotary = operators
    metadata = AttentionMetadata.for_positions(positions, torch.zeros_like(positions), table, shards=attention.shards)
    angles = rotary(metadata.positions)
    projected = attention.project(source, metadata, angles, slabs=slabs)
    selection = indexer(projected.query_residual, projected.index_key, projected.index_weights,
                        metadata, angles, slabs=slabs)
    return selection, attention.attend(projected.absorbed, selection, metadata, slabs=slabs)


@torch.no_grad()
def _compare_attention_width(rank, group, coordinator, source, weights):
    import torch.distributed as dist
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.collectives import create_all_gather_runtime
    from hyperflare_recipes.components.head_exchange import create_head_exchange
    from hyperflare_recipes.components.shared_pages import SharedPages

    device, world = source.device, dist.get_world_size(group)
    shards = ContextShards.on(dist.get_rank(group), world, device)
    pages = (source.shape[0] + 256 * world - 1) // (256 * world)
    local_slots = pages * 256
    capacity = local_slots * world
    with ExitStack() as resources:
        latent = resources.enter_context(closing(SharedPages(group, device, local_slots * 656)))
        index = resources.enter_context(closing(SharedPages(group, device, local_slots * 132)))
        heads = resources.enter_context(closing(create_head_exchange(
            group, device, max_rows=1, heads=8 * world, head_dim=512, query_head_dim=576)))
        candidates = resources.enter_context(closing(create_all_gather_runtime(
            group, device, max_rows=1, columns=TOPK * 4 * world)))
        context = ContextParallel(shards, heads, candidates, coordinator, {0: latent.addresses},
                                  {0: index.addresses}, capacity,
                                  local_pages={"layer0.latent": latent.tensor, "layer0.indexer": index.tensor})
        arena = ScratchArena(device, overlap=False)
        session = resources.enter_context(RecordedPreparationSession(
            device=device, checkpoint="glm53-context-parity", workload_schema="two-chunk-decode",
            numerical_policy="default", coordinator=coordinator, autotune_effort="off"))
        session.register_scratch(arena)
        ref_cache = torch.zeros((capacity // 64, 64, 656), dtype=torch.uint8, device=device)
        ref_keys = torch.zeros((capacity // 64, 64 * 132), dtype=torch.uint8, device=device)
        reference = _prepare_attention_modes(source, weights, ref_cache, ref_keys, None, session, arena)
        sharded = _prepare_attention_modes(source, weights, latent.tensor.view(-1, 64, 656),
                                          index.tensor.view(-1, 64 * 132), context, session, arena)
        session.tune(show_progress=False)
        arena.release_preparation()
        table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        ref_table = torch.arange(capacity // 256, dtype=torch.int32, device=device)[None]
        for start, end in ((0, TOPK // 2), (TOPK // 2, TOPK), (TOPK, TOPK + 1)):
            mode = "decode" if end - start == 1 else "prefill"
            slabs = PrefillSlabs.allocate(capacity, device) if mode == "prefill" else None
            if slabs is not None:
                slabs.keys.fill_(173)
                slabs.records.fill_(173)
            positions = torch.arange(start, end, device=device)
            chunk = source[start:end]
            expected, output = _run_attention_chunk(reference[mode], chunk, positions, ref_table, None)
            # Prefill pulls earlier chunks from peer-owned caches after their writers finish.
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            actual, result = _run_attention_chunk(sharded[mode], chunk, _strided_columns(positions), table, slabs)
            if slabs is not None:
                assert torch.equal(actual.records, expected.records) and torch.equal(actual.lengths, expected.lengths)
                assert torch.equal(slabs.keys[:end // 64], ref_keys[:end // 64])
                assert torch.equal(slabs.records[:end], ref_cache.view(-1, 656)[:end])
            else:
                winners = expected.records[0, :expected.lengths.item()]
                assert torch.equal(winners, torch.arange(1, TOPK + 1, device=device))
                owned = winners[winners % world == shards.rank] // world
                assert actual.lengths.item() == owned.numel()
                assert torch.equal(actual.records[0, :owned.numel()], owned)
                assert (actual.records[0, owned.numel():] == -1).all()
                values = output[0, :64].view(8, 8)
                groups = (torch.arange(8, device=device) + rank) % 8
                assert torch.equal(values[1:].argmax(1), groups[1:])
                # Equal scores and key counts give head zero half of a single group's value from each rank.
                half = values[1, groups[1]] / 2
                assert half > 0
                torch.testing.assert_close(values[0, groups[:2]], half.expand(2),
                                           rtol=torch.finfo(torch.bfloat16).eps, atol=0)
            # Decode combines BF16 partial values before rounding the owning head shard to BF16.
            torch.testing.assert_close(result, output, rtol=torch.finfo(torch.bfloat16).eps, atol=0)

        # The second logical page occupies physical page zero. Every token in the first page is unmapped.
        start = PAGE_RECORDS * world
        chunk = source[:TOPK // 2]
        positions = torch.arange(start, start + chunk.shape[0], device=device)
        table.fill_(-1)
        table[0, 1] = 0
        slabs = PrefillSlabs.allocate(capacity, device)
        actual, _ = _run_attention_chunk(sharded["prefill"], chunk, positions, table, slabs)
        counts = torch.arange(1, chunk.shape[0] + 1, dtype=torch.int32, device=device)
        offsets = torch.arange(TOPK, dtype=torch.int32, device=device)
        assert torch.equal(actual.lengths, counts)
        assert torch.equal(actual.records, torch.where(offsets < counts[:, None], start + offsets, -1))


def _attention_rank(rank, rendezvous):
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(minutes=10))
    try:
        source, weights = _attention_inputs(torch.device("cuda", rank), rank)
        coordinator = CollectivePreparation(dist.group.WORLD)
        for ranks in ((0, 1, 2, 3), (4, 5, 6, 7)):
            subgroup = dist.new_group(ranks=list(ranks), backend="gloo")
            coordinator.register_group(ranks, subgroup)
            if rank in ranks:
                local_group = subgroup
        for group in (local_group, dist.group.WORLD):
            _compare_attention_width(rank, group, coordinator, source, weights)
    finally:
        dist.destroy_process_group()


@requires_cuda
@pytest.mark.skipif(os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1" or torch.cuda.device_count() < 8,
                    reason="requires eight assigned CUDA devices and FLARE_RUN_TP_CUDA_TESTS=1")
def test_two_prefill_chunks_and_decode_match_unsharded_attention(tmp_path):
    subprocess.run([sys.executable, __file__, (tmp_path / "rendezvous").as_uri()], check=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 2:
        torch.multiprocessing.spawn(_attention_rank, args=(sys.argv[1],), nprocs=8)
    else:
        _check_prefill_pull_page_bounds()
        _check_prefill_pull_slab_bounds()
        _check_negative_first_excludes_padding()
        _check_global_mark_bounds()
        _check_sharded_prefill_slab_selection()
        _check_global_record_order("cpu")
        _check_record_page_bounds(ContextShards(), "cpu")
        for width in (4, 8):
            _check_decode_cutoff(width, "cpu", topk=16)
            _check_record_page_bounds(ContextShards.on(width - 1, width, "cpu"), "cpu")
