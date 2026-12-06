# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for hoisted tiered MoE offloading components and dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
import dataclasses

import pytest
import torch

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe_offload import (
    ALIGN_4K,
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
    DEFAULT_PREDICTOR_REVISIONS,
    EMBED_RESHAPER_KEYS,
    OffloadedLayerScales,
    PreparedTieredRoutedExperts,
    SHADOW_ATTN_DIM,
    SHADOW_CTX_KEYS,
    SHADOW_CTX_OPTIONAL_KEYS,
    SHADOW_LAYER_NVME_KEYS,
    SHADOW_LAYER_REQUIRED_KEYS,
    SHADOW_SHARED_KEYS,
    TieredExpertExtentPacker,
    TieredMoeAttachment,
    TieredMoeConfig,
    TieredMoeRuntime,
    TrellisSlabLayout,
    default_predictor_revision,
    parse_hf_weights_uri,
    resolve_predictor_weights,
    validate_offload_checkpoint,
)
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.rebuild_manifest import weight_views


def _dummy_scales(layer: int = 0) -> OffloadedLayerScales:
    return OffloadedLayerScales(
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
        num_experts=4,
        hidden_size=64,
        intermediate_size=32,
        layer=layer,
    )


def _fake_prepared_experts(num_experts: int = 4, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w1s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    w2s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    a1g = torch.linspace(1.0 + seed, 2.0 + seed, num_experts, dtype=torch.float32)
    w1a = torch.linspace(2.0 + seed, 3.0 + seed, num_experts, dtype=torch.float32)
    a2g = torch.linspace(3.0 + seed, 4.0 + seed, num_experts, dtype=torch.float32)
    w2a = torch.linspace(4.0 + seed, 5.0 + seed, num_experts, dtype=torch.float32)

    @dataclass(frozen=True)
    class _FakeGeometry:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeometry
        _impl: _FakeImplPlan

    impl_plan = _FakeImplPlan(num_experts=num_experts)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeometry(num_experts=num_experts), _impl=impl_plan)
    impl = SimpleNamespace(
        plan=impl_plan,
        nvfp4_csf=None,
        representation=None,
        w1_fp4=w1,
        w2_fp4=w2,
        w1_blockscale=w1s,
        w2_blockscale=w2s,
        a1_gscale=a1g,
        w1_alphas=w1a,
        a2_gscale=a2g,
        w2_alphas=w2a,
    )
    return SimpleNamespace(
        plan=outer_plan,
        _impl=impl,
        num_experts=num_experts,
        hidden_size=64,
        intermediate_size=32,
    )


def test_offloaded_layer_scales_hides_runtime_from_weight_views():
    scales = _dummy_scales(layer=3)
    fake_runtime = SimpleNamespace(tag="runtime", extra_tensor=torch.zeros(16))
    scales.bind_runtime(fake_runtime)

    assert scales.runtime is fake_runtime
    assert "runtime" not in {f.name for f in dataclasses.fields(scales)}
    assert "_runtime" not in {f.name for f in dataclasses.fields(scales)}

    views = list(weight_views({"scales": scales}))
    names = {name for name, _, _ in views}
    assert names == {
        "scales.a1_gscale",
        "scales.w1_alphas",
        "scales.a2_gscale",
        "scales.w2_alphas",
    }


def test_tiered_runtime_from_weights_handles_glm_qwen_and_direct_layouts():
    fake_rt = SimpleNamespace(marker="bound")
    bound_scales = _dummy_scales(layer=0)
    bound_scales.bind_runtime(fake_rt)

    @dataclass
    class _GlmLayer:
        mlp: object

    @dataclass
    class _QwenLayer:
        moe: object

    glm_weights = SimpleNamespace(layers=[
        _GlmLayer(mlp=SimpleNamespace(dense=True)),
        _GlmLayer(mlp=SimpleNamespace(experts=bound_scales)),
    ])
    qwen_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=bound_scales)),
    ])
    direct_weights = SimpleNamespace(layers=[bound_scales])
    plain_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=SimpleNamespace(not_offloaded=True))),
    ])

    assert TieredMoeRuntime.from_weights(glm_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(qwen_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(direct_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(plain_weights) is None


def test_prepared_routed_experts_dispatches_offloaded_scales_and_validates(monkeypatch):
    scales = _dummy_scales(layer=2)
    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    output = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="must be bound to a TieredMoeRuntime"):
        PreparedRoutedExperts(source, scales, ids, weights, output, session=None, name="l2.experts")

    fake_rt = SimpleNamespace(name="rt")
    scales.bind_runtime(fake_rt)

    for bad_kw in (
        {"router": object()},
        {"route_output": torch.zeros((4, 2, 64))},
        {"a_scales": torch.ones((4, 4))},
        {"routing": object()},
        {"activation_mode": "custom"},
    ):
        with pytest.raises(ValueError, match="tiered MoE offloading does not support"):
            PreparedRoutedExperts(
                source, scales, ids, weights, output, session=None, name="l2.experts", **bad_kw,
            )

    captured = {}

    def _fake_init(self, src, rt, layer, r_ids, r_weights, out, **kwargs):
        captured.update(src=src, rt=rt, layer=layer, r_ids=r_ids, r_weights=r_weights, out=out, kwargs=kwargs)

    monkeypatch.setattr(PreparedTieredRoutedExperts, "__init__", _fake_init)
    inst = PreparedRoutedExperts(
        source, scales, ids, weights, output, session="sess", name="l2.experts",
        workspace="ws", a4_prefill=True, reserve_sms=2,
    )
    assert isinstance(inst, PreparedTieredRoutedExperts)
    assert captured["rt"] is fake_rt
    assert captured["layer"] == 2
    assert captured["kwargs"]["session"] == "sess"
    assert captured["kwargs"]["name"] == "l2.experts"
    assert captured["kwargs"]["workspace"] == "ws"
    assert captured["kwargs"]["a4_prefill"] is True
    assert captured["kwargs"]["reserve_sms"] == 2


def test_prepared_tiered_routed_experts_selects_tiled_prefill_against_s_active_decode(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(plan="stub_plan"))

    def _make_runtime(s_active_decode: int, s_active_prefill: int, top_k: int) -> SimpleNamespace:
        cfg = TieredMoeConfig(
            num_layers=2,
            num_experts=64,
            hidden_size=64,
            intermediate_size=32,
            top_k=top_k,
            extents_dir=tmp_path / "extents",
            predictor_mode="none",
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
        )
        return SimpleNamespace(
            stream_handle=0,
            layout=SimpleNamespace(slab_bytes=4096, b_w1=1024, b_w2=1024, b_w1s=512, b_w2s=512),
            config=cfg,
            layer_scales=(_dummy_scales(layer=0), _dummy_scales(layer=1)),
            horizons_for_layer=lambda _layer: (-1, -1),
            router_weights=(),
            router_biases=(),
            staged_experts_weights=object(),
        )

    def _build(rt: SimpleNamespace, tokens: int, top_k: int) -> PreparedTieredRoutedExperts:
        src = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, top_k), dtype=torch.int32)
        wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
        out = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        return PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")

    # Preset where s_active_decode < tokens * top_k <= s_active_max at tokens <= 8 must select tiled prefill.
    rt_asym = _make_runtime(s_active_decode=32, s_active_prefill=64, top_k=8)
    fit_decode = _build(rt_asym, tokens=4, top_k=8)
    assert fit_decode.is_tiled_prefill is False
    assert fit_decode.s_active == 32

    exceed_decode = _build(rt_asym, tokens=6, top_k=8)  # 48 > 32, even though 48 <= 64 and 6 <= 8.
    assert exceed_decode.is_tiled_prefill is True
    assert exceed_decode.s_active == 64

    exceed_tokens = _build(_make_runtime(s_active_decode=32, s_active_prefill=64, top_k=2), tokens=9, top_k=2)
    assert exceed_tokens.is_tiled_prefill is True
    assert exceed_tokens.s_active == 64

    # Shipped qwen38 (96/128, top_k=10) and glm53 (64/64, top_k=8) presets stay on the decode path up to 8 tokens.
    qwen_decode = _build(_make_runtime(s_active_decode=96, s_active_prefill=128, top_k=10), tokens=8, top_k=10)
    assert qwen_decode.is_tiled_prefill is False
    assert qwen_decode.s_active == 96

    glm_decode = _build(_make_runtime(s_active_decode=64, s_active_prefill=64, top_k=8), tokens=8, top_k=8)
    assert glm_decode.is_tiled_prefill is False
    assert glm_decode.s_active == 64


def test_tiered_moe_attachment_disabled_is_a_clean_noop(tmp_path):
    params = TieredMoeOffloadParameters(offloaded_expert_bytes=1234)
    att = TieredMoeAttachment.configure(
        params,
        model_tag="glm53",
        num_layers=42, num_experts=288, hidden_size=4096, intermediate_size=2048, top_k=8,
        kernel_cache=tmp_path,
    )
    assert not att.enabled
    assert att.packer is None
    assert att.runtime is None
    assert att.identity_fields() == {}
    assert TieredMoeAttachment.identity_fields_for(params) == {}
    assert att.bind_weights(object(), device=torch.device("cpu"), core_storage=None) is None
    buffers = {"a": torch.zeros(1)}
    att.register_buffers(buffers)
    assert list(buffers) == ["a"]

    existing_graph = TuningGraph(graph="g", outputs=("out",), status_buffer="st")
    existing_binding = TunedBinding(buffer="out", tuning_graph="g")
    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_graph},
        tuned_bindings={"decode1": (existing_binding,)},
    )
    assert extras["tuning_graphs"] == {"existing": existing_graph}
    assert extras["tuned_bindings"] == {"decode1": (existing_binding,)}
    assert extras["async_transfers"] == ()
    assert att.zero_ranges() == ()
    assert att.resources() == ()
    assert att.close_resources() == ()
    att.close()


def test_tiered_moe_attachment_enabled_configures_and_merges_export_kwargs(tmp_path):
    params = TieredMoeOffloadParameters(
        enabled=True,
        predictor_mode="none",
        offloaded_expert_bytes=10 << 30,
    )
    att = TieredMoeAttachment.configure(
        params,
        model_tag="qwen38",
        num_layers=4, num_experts=8, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path, s_active_decode=16, s_active_prefill=32,
    )
    assert att.enabled
    assert att.packer is not None
    assert att.config is not None
    assert att.config.extents_dir == tmp_path / "tiered-moe-extents" / "qwen38"
    assert att.identity_fields() == {"tiered_moe_offload": "none", "tiered_moe_weights": ""}

    existing_tuner = TuningGraph(graph="g0", outputs=("o0",), status_buffer="s0")
    existing_bind = TunedBinding(buffer="o0", tuning_graph="g0")
    new_tuner = TuningGraph(graph="g1", outputs=("tiered_moe_dir_meta",), status_buffer="tiered_moe_init_status")
    new_bind = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
    new_channel = AsyncTransferChannel(
        name="tiered_moe", device_pool="tiered_moe_device_pool",
        control_buffer="tiered_moe_control", completion_slots=64, ring_capacity=64,
    )
    closed = []
    att.runtime = SimpleNamespace(
        build_startup_tuning_graph=lambda **kw: ({"tiered_moe_init": new_tuner}, {"decode1": (new_bind,)}),
        async_transfer_channel=lambda: new_channel,
        zero_ranges=lambda: ((0x1000, 4096),),
        close=lambda: closed.append(True),
    )

    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_tuner},
        tuned_bindings={"decode1": (existing_bind,)},
    )
    assert set(extras["tuning_graphs"]) == {"existing", "tiered_moe_init"}
    assert extras["tuned_bindings"]["decode1"] == (existing_bind, new_bind)
    assert extras["async_transfers"] == (new_channel,)
    assert att.zero_ranges() == ((0x1000, 4096),)
    assert att.resources() == (att.runtime,)
    assert att.close_resources() == (att.runtime,)
    att.close()
    assert closed == [True]


def test_packer_load_or_ingest_uses_cache_fast_path_or_streams_and_cleans_up(tmp_path, monkeypatch):
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=tmp_path / "extents",
    )
    packer = TieredExpertExtentPacker(cfg)
    cached_scales = _dummy_scales(layer=1)
    ingested_scales = _dummy_scales(layer=0)
    calls = []

    monkeypatch.setattr(packer, "can_reuse_cached_scales", lambda idx: idx == 1)
    monkeypatch.setattr(packer, "load_cached_layer", lambda idx, device: calls.append(("cached", idx)) or cached_scales)
    monkeypatch.setattr(packer, "ingest_layer", lambda idx, full, device: calls.append(("ingest", idx, full)) or ingested_scales)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache",)))

    out0 = packer.load_or_ingest(0, lambda: calls.append(("load_fn", 0)) or "full_l0", device=torch.device("cpu"))
    assert out0 is ingested_scales
    assert calls == [("load_fn", 0), ("ingest", 0, "full_l0"), ("empty_cache",)]

    calls.clear()
    out1 = packer.load_or_ingest(
        1, lambda: pytest.fail("load_fn must not run when cached scales exist"), device=torch.device("cpu"),
    )
    assert out1 is cached_scales
    assert calls == [("cached", 1)]


def test_packer_ingest_finalize_and_reuse_existing_roundtrip(tmp_path):
    extents_dir = tmp_path / "extents"
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=extents_dir, s_active_decode=4, s_active_prefill=4,
    )
    l0 = _fake_prepared_experts(num_experts=4, seed=11)
    l1 = _fake_prepared_experts(num_experts=4, seed=29)

    packer = TieredExpertExtentPacker(cfg)
    s0 = packer.ingest_layer(0, l0, device=torch.device("cpu"))
    s1 = packer.ingest_layer(1, l1, device=torch.device("cpu"))
    dir_path, seg_paths, layout = packer.finalize()

    assert layout.slab_bytes == ALIGN_4K
    assert len(seg_paths) == 1
    assert dir_path.stat().st_size == 2 * 4 * 24

    seg_bytes = seg_paths[0].read_bytes()
    assert len(seg_bytes) == 2 * 4 * layout.slab_bytes
    for idx in range(8):
        seg_idx, pad, rel_off, nbytes = struct.unpack("<IIQQ", dir_path.read_bytes()[idx * 24 : (idx + 1) * 24])
        assert (seg_idx, pad, rel_off, nbytes) == (0, 0, idx * layout.slab_bytes, layout.slab_bytes)

    # Verify packed byte layout for layer 1, expert 2.
    off = (4 + 2) * layout.slab_bytes
    raw = seg_bytes[off : off + layout.b_w1 + layout.b_w2 + layout.b_w1s + layout.b_w2s]
    expected = torch.cat([
        l1._impl.w1_fp4[2].reshape(-1),
        l1._impl.w2_fp4[2].reshape(-1),
        l1._impl.w1_blockscale[2].reshape(-1),
        l1._impl.w2_blockscale[2].reshape(-1),
    ]).numpy().tobytes()
    assert raw == expected

    # Second packer over the same directory reuses segments and cached scales for layer >= 1.
    packer2 = TieredExpertExtentPacker(cfg)
    s0_reuse = packer2.ingest_layer(0, l0, device=torch.device("cpu"))
    assert packer2._reuse_existing is True
    assert packer2.can_reuse_cached_scales(1) is True
    s1_reuse = packer2.load_cached_layer(1, device=torch.device("cpu"))
    assert torch.equal(s0_reuse.a1_gscale, s0.a1_gscale)
    assert torch.equal(s1_reuse.w2_alphas, s1.w2_alphas)
    dir_path2, seg_paths2, layout2 = packer2.finalize()
    assert dir_path2 == dir_path
    assert seg_paths2 == seg_paths
    assert layout2.slab_bytes == layout.slab_bytes


def test_tiered_moe_offload_parameters_validation_and_reproduction_args(tmp_path):
    off = TieredMoeOffloadParameters(offloaded_expert_bytes=50 << 30)
    assert off.predictor_mode == "auto"
    assert off.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (100 << 30)
    assert off.reproduction_args(SimpleNamespace()) == []
    assert off.status_parts(SimpleNamespace()) == []

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)

    shared_ext = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path))
    shared_ext.validate(ParameterContext(world_size=1, gpus=sm120))
    assert shared_ext.reproduction_args(SimpleNamespace()) == ["--offload-extents-dir", str(tmp_path)]
    assert shared_ext.status_parts(SimpleNamespace()) == ["shared slab extents"]
    with pytest.raises(UsageError, match="SM120/SM121"):
        shared_ext.validate(ParameterContext(world_size=1, gpus=sm103))
    bad_mode = TieredMoeOffloadParameters(enabled=False, predictor_mode="direct")
    with pytest.raises(UsageError, match="require --enable-offload"):
        bad_mode.validate(ParameterContext(world_size=1, gpus=()))
    bad_only = TieredMoeOffloadParameters(enabled=False, offload_only=True)
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        bad_only.validate(ParameterContext(world_size=1, gpus=()))

    on = TieredMoeOffloadParameters(
        enabled=True, extents_dir=str(tmp_path), offloaded_expert_bytes=50 << 30,
    )
    assert on.resolved_predictor_mode() == "none"
    assert on.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (50 << 30)
    assert on.adjust_weights_bytes(100 << 30, ParameterContext(world_size=2, gpus=())) == (75 << 30)
    assert on.reproduction_args(SimpleNamespace()) == ["--enable-offload", "--offload-extents-dir", str(tmp_path)]
    assert on.status_parts(SimpleNamespace()) == ["tiered MoE offload (none)"]

    on_glm = TieredMoeOffloadParameters(
        enabled=True, offloaded_expert_bytes=50 << 30, default_predictor_model="glm53",
    )
    assert on_glm.resolved_predictor_mode() == "learned"
    assert on_glm.reproduction_args(SimpleNamespace()) == ["--enable-offload"]
    assert on_glm.status_parts(SimpleNamespace()) == ["tiered MoE offload (learned)"]

    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    on.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    on.validate(ParameterContext(world_size=2, gpus=sm120 * 2, root=no_mixed))
    on_glm.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    with pytest.raises(UsageError, match="--offload-predictor learned requires --offload-predictor-weights"):
        TieredMoeOffloadParameters(enabled=True, predictor_mode="learned").validate(
            ParameterContext(world_size=1, gpus=sm120, root=no_mixed),
        )
    with pytest.raises(UsageError, match="SM120/SM121"):
        on.validate(ParameterContext(world_size=1, gpus=sm103, root=no_mixed))
    with pytest.raises(UsageError, match=r"^--enable-offload cannot accompany --mixed-prefill$"):
        on.validate(ParameterContext(world_size=1, gpus=sm120, root=with_mixed))


def test_tiered_moe_config_bounds(tmp_path):
    with pytest.raises(ValueError, match="num_layers"):
        TieredMoeConfig(0, 8, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="num_experts"):
        TieredMoeConfig(2, 1025, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="staging capacity"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, s_active_prefill=257)
    with pytest.raises(ValueError, match="unsupported predictor_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="invalid")
    with pytest.raises(ValueError, match="predictor_mode='learned' requires predictor_weights_path"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="learned")
    with pytest.raises(ValueError, match="unsupported router_score_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="bogus")
    with pytest.raises(ValueError, match="invalid tensor-parallel rank/world_size"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, rank=2, world_size=2)
    cfg_sqrt = TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="sqrtsoftplus", rank=1, world_size=2)
    assert cfg_sqrt.router_score_code == 2


def test_deepseek41_tp2_offload_planning_and_rank_extent_namespacing(tmp_path: Path):
    from dataclasses import replace
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe

    # Without --tiered-moe-offload, TP2 is excluded from candidate world sizes.
    default_params = ds41_recipe.RECIPE.parameters
    ctx = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        root=default_params,
        defaults=default_params,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
    )
    assert 2 not in default_params.filter_world_sizes((2, 3, 4, 6), ctx)

    # With --tiered-moe-offload, TP2 is allowed and per-rank resident weight estimate fits on 96 GiB.
    off_params = replace(
        default_params,
        tiered_moe_offload=replace(default_params.tiered_moe_offload, enabled=True),
    )
    ctx_off = replace(ctx, root=off_params, world_size=2)
    assert 2 in off_params.filter_world_sizes((2, 3, 4, 6), ctx_off)
    off_params.validate(ctx_off)
    est_tp2 = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 2, off_params)
    assert 5 << 30 < est_tp2 < 20 << 30

    # TP2 ranks get distinct per-rank extent directories even when sharing --offload-extents-dir.
    params_dir = replace(off_params.tiered_moe_offload, extents_dir=str(tmp_path / "ext"))
    att0 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=0, world_size=2,
    )
    att1 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    assert att0.config is not None and att1.config is not None
    assert att0.config.extents_dir == tmp_path / "ext" / "tp2_rank0"
    assert att1.config.extents_dir == tmp_path / "ext" / "tp2_rank1"
    assert att0.config.router_score_code == 2


def _build_synthetic_shadow_recur_ckpt(
    *,
    num_layers: int = 5,
    num_experts: int = 8,
    hidden_size: int = 32,
    d_model: int = 16,
    r_in: int = 8,
    e_dim: int = 8,
    embed_r: int = 16,
) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = {
        "knapsack.layer_weights": torch.full((num_layers,), 1.0 / num_layers, dtype=torch.float32),
        "knapsack.priority_order": torch.arange(num_experts, dtype=torch.int32).unsqueeze(0).expand(num_layers, num_experts).clone(),
        "predictor.k_dma": torch.tensor([2], dtype=torch.int32),
        "predictor.k_nvme": torch.tensor([4], dtype=torch.int32),
        "shared.p_in": torch.zeros((d_model, hidden_size), dtype=torch.bfloat16),
        "shared.e_up": torch.zeros((d_model, e_dim), dtype=torch.bfloat16),
        "shared.gru_ns": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_nu": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_gz_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gz_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gr_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gr_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gc_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gc_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.da_nw": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.da_qw": torch.zeros((SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_kvw": torch.zeros((2 * SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_ow": torch.zeros((d_model, SHADOW_ATTN_DIM), dtype=torch.bfloat16),
    }
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        raw[f"{prefix}.nw"] = torch.ones((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.gw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.gb"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.uw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.ub"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.dw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
    for l in range(num_layers - 1):
        raw[f"L{l}.lora_a"] = torch.zeros((r_in, hidden_size), dtype=torch.bfloat16)
        raw[f"L{l}.lora_b"] = torch.zeros((d_model, r_in), dtype=torch.bfloat16)
        raw[f"L{l}.p_in_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"L{l}.e_emb"] = torch.zeros((num_experts, e_dim), dtype=torch.bfloat16)
        raw[f"L{l}.film_g"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.film_b"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.q_dma_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
        raw[f"L{l}.q_dma_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"L{l}.meta"] = torch.tensor([1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1.0], dtype=torch.float32)
        if l + 4 < num_layers:
            raw[f"L{l}.nv_film_g"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{l}.nv_film_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{l}.q_nvme_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
            raw[f"L{l}.q_nvme_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
    for el in range(min(4, num_layers)):
        raw[f"embed_L{el}.fc1_w"] = torch.zeros((embed_r, hidden_size), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc1_b"] = torch.zeros((embed_r,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_w"] = torch.zeros((num_experts, embed_r), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.meta"] = torch.tensor([1.0, 2.0, 0.0, 2.0], dtype=torch.float32)
    return raw


def test_validate_offload_checkpoint_accepts_shadow_recur_and_rejects_malformed():
    valid = _build_synthetic_shadow_recur_ckpt()
    assert len(SHADOW_SHARED_KEYS) == 44
    assert len(SHADOW_LAYER_REQUIRED_KEYS) == 8
    assert len(SHADOW_LAYER_NVME_KEYS) == 4
    assert len(EMBED_RESHAPER_KEYS) == 4

    info = validate_offload_checkpoint(
        valid, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    )
    assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    knapsack_only = {
        "knapsack.layer_weights": valid["knapsack.layer_weights"],
        "knapsack.priority_order": valid["knapsack.priority_order"],
    }
    assert validate_offload_checkpoint(
        knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
    ) == {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
    with pytest.raises(ValueError, match="not a valid ShadowRecurDepthAttn file"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )
    with pytest.raises(ValueError, match="knapsack.priority_order"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=16, hidden_size=32, require_shadow_recur=False,
        )

    missing_layer = {k: v for k, v in valid.items() if not k.startswith("L2.")}
    with pytest.raises(ValueError, match="missing required ShadowRecurDepthAttn layer tensors for L2"):
        validate_offload_checkpoint(
            missing_layer, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    partial_nvme = dict(valid)
    del partial_nvme["L0.q_nvme_b"]
    with pytest.raises(ValueError, match="partial NVMe horizon tensors for L0"):
        validate_offload_checkpoint(
            partial_nvme, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_attn = dict(valid)
    bad_attn["shared.da_qw"] = torch.zeros((128, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shared.da_qw"):
        validate_offload_checkpoint(
            bad_attn, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    stray_key = dict(valid)
    stray_key["L0.unexpected_tensor"] = torch.zeros((8,), dtype=torch.int32)
    with pytest.raises(ValueError, match="unsupported tensors: L0.unexpected_tensor"):
        validate_offload_checkpoint(
            stray_key, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )


def test_predictor_weights_hf_uri_and_pinned_auto_download(tmp_path, monkeypatch):
    assert parse_hf_weights_uri("/tmp/local.safetensors") is None
    assert parse_hf_weights_uri("hf://org/repo/glm53/model.safetensors") == (
        "org/repo", "glm53/model.safetensors", None,
    )
    assert parse_hf_weights_uri("hf://org/repo/glm53/knapsack.safetensors@abc123") == (
        "org/repo", "glm53/knapsack.safetensors", "abc123",
    )
    with pytest.raises(ValueError, match="must have the form"):
        parse_hf_weights_uri("hf://org/repo")
    with pytest.raises(ValueError, match="empty revision"):
        parse_hf_weights_uri("hf://org/repo/file.safetensors@")

    downloads: list[dict[str, object]] = []

    def _fake_download(**kwargs):
        downloads.append(kwargs)
        out = tmp_path / Path(kwargs["filename"]).name
        out.write_bytes(b"ok")
        return str(out)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    # Local path and demand/direct modes never touch the network.
    assert resolve_predictor_weights("none", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("direct", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("learned", "/tmp/x.safetensors", model_tag="glm53") == Path("/tmp/x.safetensors")
    assert downloads == []

    # Auto-resolved learned mode pulls the pinned checkpoint from local-inference-lab/hyperflare-offload-predictors.
    params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="glm53")
    assert TieredMoeAttachment.identity_fields_for(params) == {
        "tiered_moe_offload": "learned",
        "tiered_moe_weights": f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:glm53/model.safetensors",
    }
    resolved = TieredMoeAttachment.resolve_parameters(params, model_tag="glm53", hub_cache=tmp_path)
    assert resolved.predictor_mode == "learned"
    assert resolved.predictor_weights == str(tmp_path / "model.safetensors")
    assert downloads == [{
        "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
        "filename": "glm53/model.safetensors",
        "revision": DEFAULT_PREDICTOR_REVISION,
        "cache_dir": str(tmp_path),
    }]

    # Explicit hf:// URI supports arbitrary repos and knapsack-only files.
    downloads.clear()
    knap = resolve_predictor_weights(
        "none",
        "hf://local-inference-lab/hyperflare-offload-predictors/qwen38/knapsack.safetensors@rev42",
        hub_cache=tmp_path,
    )
    assert knap == tmp_path / "knapsack.safetensors"
    assert downloads == [{
        "repo_id": "local-inference-lab/hyperflare-offload-predictors",
        "filename": "qwen38/knapsack.safetensors",
        "revision": "rev42",
        "cache_dir": str(tmp_path),
    }]

    with pytest.raises(ValueError, match="no published offload predictor"):
        resolve_predictor_weights("learned", None, model_tag="unknown_model", hub_cache=tmp_path)


def test_recipes_and_parameters_remain_lazy_without_torch_import():
    code = (
        "import sys; "
        "import hyperflare_recipes.parameters; "
        "import hyperflare_recipes.recipes.glm53.recipe; "
        "import hyperflare_recipes.recipes.qwen38.recipe; "
        "import hyperflare_recipes.recipes.deepseek41.recipe; "
        "import hyperflare_recipes.recipes.kimi31.recipe; "
        "bad = [m for m in ('torch', 'transformers', 'flare_heliopause', 'pynvml', 'huggingface_hub') if m in sys.modules]; "
        "assert not bad, f'eagerly imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_recipe_prepare_resolves_default_learned_predictor_before_rank_launch(tmp_path: Path, monkeypatch):
    from dataclasses import dataclass, replace
    from types import SimpleNamespace
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod
    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds41_bootstrap
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe
    import hyperflare_recipes.recipes.qwen38.bootstrap as qwen38_bootstrap
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe

    @dataclass(frozen=True)
    class _StubConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        chat_template: object = None
        draft_snapshot: object = None
        geometry: object = None
        draft_checkpoint: object = None
        sm103: object = None

    def _fake_resolve(mode, weights, *, model_tag=None, hub_cache=None):
        assert mode == "learned"
        assert weights is None
        return tmp_path / f"{model_tag}_model.safetensors"

    monkeypatch.setattr(runtime_mod, "resolve_predictor_weights", _fake_resolve)

    # Exercise qwen38.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    qwen_seen = {}
    qwen_params = replace(
        qwen38_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(qwen38_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    qwen_plan = SimpleNamespace(
        parameters=qwen_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        qwen38_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(qwen38_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        qwen38_bootstrap,
        "prepare_model",
        lambda snapshot, config, **kw: qwen_seen.setdefault("config", config),
    )
    qwen38_recipe.prepare(tmp_path, qwen_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "qwen38_model.safetensors")
    assert qwen_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert qwen_plan.parameters.tiered_moe_offload.predictor_weights is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.default_predictor_model is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.resolved_predictor_mode() == "none"

    # Exercise glm53.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    glm_seen = {}
    glm_params = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    glm_plan = SimpleNamespace(
        parameters=glm_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        glm53_bootstrap,
        "prepare_rank",
        lambda snapshot, config, **kw: glm_seen.setdefault("config", config),
    )
    glm53_recipe.prepare(tmp_path, glm_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "glm53_model.safetensors")
    assert glm_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert glm_plan.parameters.tiered_moe_offload.predictor_weights is None

    # Exercise deepseek41.recipe.prepare with default --tiered-moe-offload (auto -> learned, TP2).
    import ignition.preparation.rank_group as rank_group_mod

    ds41_seen = {}
    ds41_params = replace(
        ds41_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(ds41_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ds41_plan = SimpleNamespace(
        parameters=ds41_params,
        speculation=None,
        world_size=2,
        gpus=(0, 1),
        hub_cache=tmp_path,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        ds41_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(ds41_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        rank_group_mod,
        "prepare_group",
        lambda snapshot, config, fn, **kw: ds41_seen.setdefault("config", config),
    )
    ds41_recipe.prepare(tmp_path, ds41_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "deepseek41_model.safetensors")
    assert ds41_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert ds41_plan.parameters.tiered_moe_offload.predictor_weights is None


def test_kimi31_tp8_offload_parameter_contracts_and_dict_runtime_recovery(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    import hyperflare_recipes.recipes.kimi31.recipe as kimi31_recipe
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        TieredMoeAttachment,
        TieredMoeRuntime,
    )

    sm120_tp8 = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(8))
    ckpt = kimi31_recipe.RECIPE.checkpoints[0]
    p_def = kimi31_recipe.RECIPE.parameters
    p_off = replace(p_def, tiered_moe_offload=replace(p_def.tiered_moe_offload, enabled=True))
    ctx = ParameterContext(world_size=8, gpus=sm120_tp8, recipe=kimi31_recipe.RECIPE, checkpoint=ckpt, root=p_off)
    p_off.validate(ctx)
    assert 8 in p_off.filter_world_sizes((8, 16), ctx)
    w_tp8 = kimi31_recipe.RECIPE.weights_bytes(ckpt, 8, p_off)
    assert 10 << 30 < w_tp8 < 20 << 30

    p_bad = replace(p_off, row_shard_prefill=True)
    with pytest.raises(UsageError, match="row-shard-prefill"):
        p_bad.validate(replace(ctx, root=p_bad))

    params_dir = replace(p_off.tiered_moe_offload, extents_dir=str(tmp_path / "ext"))
    att7 = TieredMoeAttachment.configure(
        params_dir, model_tag="kimi31", num_layers=92, num_experts=896, hidden_size=7168,
        intermediate_size=384, top_k=16, kernel_cache=tmp_path,
        s_active_decode=128, s_active_prefill=128, router_score_mode="sigmoid",
        rank=7, world_size=8,
    )
    assert att7.config is not None
    assert att7.config.extents_dir == tmp_path / "ext" / "tp8_rank7"
    assert att7.config.router_score_code == 1
    assert att7.config.s_active_decode == 128

    # Verify TieredMoeRuntime.from_weights recovers runtime from dict-valued Kimi layer maps.
    sentinel_rt = SimpleNamespace(name="kimi_rt")
    dummy_scales = OffloadedLayerScales(
        a1_gscale=torch.ones(1), w1_alphas=torch.ones(1),
        a2_gscale=torch.ones(1), w2_alphas=torch.ones(1),
        num_experts=896, hidden_size=3584, intermediate_size=384, layer=0,
    )
    dummy_scales.bind_runtime(sentinel_rt)
    fake_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": dummy_scales}))
    assert TieredMoeRuntime.from_weights(fake_weights) is sentinel_rt


def test_tiered_moe_offload_deployment_scope_and_shared_resident_slabs(tmp_path):
    from dataclasses import fields
    from ignition.parameters import ParameterScope

    # Both enabled and predictor_weights are deployment-scoped so resident and offloaded
    # exports pass combine compatibility checks.
    by_name = {
        f.name: f.metadata["ignition_param_spec"]
        for f in fields(TieredMoeOffloadParameters)
        if "ignition_param_spec" in f.metadata
    }
    assert by_name["enabled"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_mode"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_weights"].scope is ParameterScope.DEPLOYMENT
    assert by_name["extents_dir"].scope is ParameterScope.NONE

    # Create two synthetic unpacked 4-tensor PreparedExperts layers matching b12x layout.
    E = 4
    def fake_layer(seed: int):
        g = torch.Generator().manual_seed(seed)
        impl = SimpleNamespace(
            nvfp4_csf=None,
            representation=None,
            plan="impl-plan",
            w1_fp4=torch.randint(0, 256, (E, 32), dtype=torch.uint8, generator=g),
            w2_fp4=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w1_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w2_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            a1_gscale=torch.ones(E, dtype=torch.float32),
            w1_alphas=torch.ones(E, dtype=torch.float32),
            a2_gscale=torch.ones(E, dtype=torch.float32),
            w2_alphas=torch.ones(E, dtype=torch.float32),
        )
        return SimpleNamespace(_impl=impl, plan="outer-plan", num_experts=E, hidden_size=64, intermediate_size=32)

    layers = [fake_layer(101), fake_layer(202)]

    # 1. Pack via offload ingest_layer, then attach resident layers reusing those exact segments.
    ext_a = tmp_path / "ext_a"
    cfg_a = TieredMoeConfig(2, E, 64, 32, 2, ext_a, s_active_decode=4, s_active_prefill=4)
    offload_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        offload_packer.ingest_layer(idx, layer, device=torch.device("cpu"))
    dir_off, segs_off, layout_off = offload_packer.finalize()
    assert layout_off.slab_bytes == 4096

    resident_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        seg_idx, base_off = resident_packer.attach_resident_layer(idx, layer)
        assert seg_idx == 0
        assert base_off == idx * E * 4096
    specs = resident_packer.build_strided_initializers()
    assert len(specs) == 2
    assert specs[0].source_path == str(segs_off[0].resolve())
    assert specs[0].source_offset == 0
    assert specs[1].source_offset == E * 4096
    assert specs[0].record_stride == 4096
    assert specs[0].record_count == E
    assert specs[0].payload_name == "extents-tiered_moe-seg-0"
    assert [f.nbytes for f in specs[0].fields] == [32, 16, 16, 16]
    assert [f.source_offset for f in specs[0].fields] == [0, 32, 48, 64]
    assert [f.address for f in specs[0].fields] == [
        layers[0]._impl.w1_fp4.data_ptr(),
        layers[0]._impl.w2_fp4.data_ptr(),
        layers[0]._impl.w1_blockscale.data_ptr(),
        layers[0]._impl.w2_blockscale.data_ptr(),
    ]

    # 2. Packing freshly from resident layers produces byte-for-byte identical segments and directory.
    ext_b = tmp_path / "ext_b"
    cfg_b = TieredMoeConfig(2, E, 64, 32, 2, ext_b, s_active_decode=4, s_active_prefill=4)
    fresh_resident = TieredExpertExtentPacker(cfg_b)
    for idx, layer in enumerate(layers):
        fresh_resident.attach_resident_layer(idx, layer)
    dir_res, segs_res, _ = fresh_resident.finalize()
    assert dir_res.read_bytes() == dir_off.read_bytes()
    assert len(segs_res) == len(segs_off)
    assert segs_res[0].read_bytes() == segs_off[0].read_bytes()

    # 3. Spot-check rejects a modified segment file.
    tampered = bytearray(segs_off[0].read_bytes())
    tampered[0] ^= 0xFF
    segs_off[0].write_bytes(bytes(tampered))
    bad_packer = TieredExpertExtentPacker(cfg_a)
    with pytest.raises(ValueError, match="does not match resident weights"):
        bad_packer.attach_resident_layer(0, layers[0])


def test_enable_offload_single_switch_validation_and_unified_plan(tmp_path):
    from dataclasses import replace
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)
    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    combo = TieredMoeOffloadParameters(
        enabled=True,
        offload_only=False,
        offloaded_expert_bytes=50 << 30,
        default_predictor_model="qwen38",
    )
    offload_only = replace(combo, offload_only=True)
    ctx_export = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="export",
    )
    ctx_serve = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="debug-serve",
    )
    combo.validate(ctx_export)
    combo.validate(ctx_serve)
    offload_only.validate(ctx_export)
    # Combo export plans full resident weights; --offload-only and debug-serve subtract offloaded bytes.
    assert combo.adjust_weights_bytes(100 << 30, ctx_export) == (100 << 30)
    assert offload_only.adjust_weights_bytes(100 << 30, ctx_export) == (50 << 30)
    assert combo.adjust_weights_bytes(100 << 30, ctx_serve) == (50 << 30)
    assert combo.status_parts(ctx_export) == ["unified resident + tiered MoE offload (learned)"]
    assert offload_only.status_parts(ctx_export) == ["tiered MoE offload (learned)"]
    assert combo.reproduction_args(ctx_export) == ["--enable-offload"]
    assert offload_only.reproduction_args(ctx_export) == ["--enable-offload", "--offload-only"]

    # Rejects --offload-only without --enable-offload, non-export --offload-only, SM103, and --mixed-prefill.
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        TieredMoeOffloadParameters(enabled=False, offload_only=True).validate(ctx_export)
    with pytest.raises(UsageError, match="ignition export only"):
        offload_only.validate(ctx_serve)
    with pytest.raises(UsageError, match="SM120/SM121"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm103, root=no_mixed, command="export"))
    with pytest.raises(UsageError, match="--mixed-prefill"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm120, root=with_mixed, command="export"))

    # --enable-offload produces ordered (resident, offload) child specs; --offload-only returns None.
    root_combo = replace(RECIPE.parameters, tiered_moe_offload=combo)
    root_only = replace(RECIPE.parameters, tiered_moe_offload=offload_only)
    assert root_only.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels") is None
    plan = root_combo.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    assert [label for label, _, _, _ in plan] == ["resident", "offload"]
    _res_label, res_params, res_strip, res_extra = plan[0]
    _off_label, off_params, off_strip, off_extra = plan[1]
    expected_dir = str(tmp_path / "kernels" / "tiered-moe-extents" / "qwen38-tp1")
    assert res_params.tiered_moe_offload.enabled is False
    assert res_params.tiered_moe_offload.offload_only is False
    assert res_params.tiered_moe_offload.uses_shared_extents is True
    assert res_params.tiered_moe_offload.extents_dir == expected_dir
    assert off_params.tiered_moe_offload.enabled is True
    assert off_params.tiered_moe_offload.offload_only is True
    assert off_params.tiered_moe_offload.uses_shared_extents is True
    assert off_params.tiered_moe_offload.extents_dir == expected_dir
    assert "--enable-offload" in res_strip and "--offload-predictor" in res_strip
    assert res_extra == ("--offload-extents-dir", expected_dir)
    assert "--enable-offload" in off_strip and "--offload-predictor" not in off_strip
    assert off_extra == ("--enable-offload", "--offload-only", "--offload-extents-dir", expected_dir)

    # When staging_dir is provided, auto-created shared slabs live inside staging_dir;
    # explicit --offload-extents-dir overrides staging_dir so user-managed dirs persist.
    staged = root_combo.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert staged is not None
    staged_dir = str(tmp_path / "stage" / "tiered-moe-extents")
    assert staged[0][1].tiered_moe_offload.extents_dir == staged_dir
    assert staged[1][1].tiered_moe_offload.extents_dir == staged_dir

    explicit_root = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(combo, extents_dir=str(tmp_path / "user-ext")),
    )
    explicit_staged = explicit_root.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert explicit_staged is not None
    assert explicit_staged[0][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")
    assert explicit_staged[1][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")


def test_offload_defaults_clamp_concurrency_and_speculation_when_omitted(tmp_path):
    from ignition.cli import parse_args, preparation
    from hyperflare_recipes.recipes import recipes, resolve

    model = resolve("qwen3.8-flash")
    # 1. --offload-only with omitted flags clamps to c=4, D=3, cap=8, graph_budget=None.
    args_only = parse_args(["export", "qwen3.8-flash", "--enable-offload", "--offload-only"], recipes=recipes())
    resolved_only = preparation.resolve_parameters(model, args_only, None)
    assert resolved_only.max_concurrency == 4
    assert resolved_only.speculation.draft_tokens == 3
    assert resolved_only.speculation.token_capacity == 8
    assert resolved_only.speculation.graph_budget is None

    # 2. Explicit flags win over offload defaults.
    args_explicit = parse_args(
        ["export", "qwen3.8-flash", "--enable-offload", "--offload-only",
         "--max-concurrency", "8", "--mtp-draft-tokens", "5", "--speculative-token-capacity", "16"],
        recipes=recipes(),
    )
    resolved_explicit = preparation.resolve_parameters(model, args_explicit, None)
    assert resolved_explicit.max_concurrency == 8
    assert resolved_explicit.speculation.draft_tokens == 5
    assert resolved_explicit.speculation.token_capacity == 16

    # 3. Unified --enable-offload keeps full resident defaults (c=32, D=5, cap=128)
    #    while clamping the offload child deployment (c=4, D=3, cap=8).
    args_combo = parse_args(["export", "qwen3.8-flash", "--enable-offload"], recipes=recipes())
    resolved_combo = preparation.resolve_parameters(model, args_combo, None)
    assert resolved_combo.max_concurrency == 32
    assert resolved_combo.speculation.draft_tokens == 5
    assert resolved_combo.speculation.token_capacity == 128
    ctx = ParameterContext(
        recipe=model.recipe, world_size=1, gpus=(SimpleNamespace(capability=(12, 0)),),
        root=resolved_combo, command="export",
    )
    plan = resolved_combo.unified_export_plan(ctx, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    (_, res_p, _, _), (_, off_p, _, _) = plan
    assert (res_p.max_concurrency, res_p.speculation.draft_tokens, res_p.speculation.token_capacity) == (32, 5, 128)
    assert (off_p.max_concurrency, off_p.speculation.draft_tokens, off_p.speculation.token_capacity) == (4, 3, 8)


def test_unified_resident_child_expands_scales_and_separates_checkpoint_extents(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe

    @dataclass(frozen=True)
    class _StubGlmConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        chat_template: object = None

    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubGlmConfig)

    # 1. GLM-5.3 TP1/TP2 resident child with --offload-extents-dir expands CSF expert scales
    #    so attach_resident_layer receives 4-tensor PreparedExperts; plain TP1 keeps CSF.
    seen: list[_StubGlmConfig] = []
    monkeypatch.setattr(glm53_bootstrap, "prepare_rank", lambda snapshot, config, **kw: seen.append(config))
    resident_shared = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(
            glm53_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "shared"),
        ),
    )
    glm_plan_shared = SimpleNamespace(
        parameters=resident_shared,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_shared, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is True

    glm_plan_plain = SimpleNamespace(
        parameters=glm53_recipe.RECIPE.parameters,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_plain, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is False

    # 2. DeepSeek V4.1 resident child with shared extents accounts for native (uncompressed) scales.
    ds_ckpt = ds41_recipe.RECIPE.checkpoints[0]
    ds_default = ds41_recipe.RECIPE.parameters
    ds_shared_res = replace(
        ds_default,
        tiered_moe_offload=replace(ds_default.tiered_moe_offload, enabled=False, extents_dir=str(tmp_path / "ds")),
    )
    w_csf = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_default)
    w_shared_res = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_shared_res)
    w_native = ds41_recipe.RECIPE.base_weights_bytes(ds_ckpt, 4, ds_shared_res.speculation)
    assert w_shared_res == w_native
    assert w_shared_res > w_csf

    # 3. Distinct checkpoints under one recipe family receive distinct default extents directories.
    glm_combo = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ctx_a = ParameterContext(
        recipe=glm53_recipe.RECIPE,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        world_size=2,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
        root=glm_combo,
        command="export",
    )
    ctx_b = replace(ctx_a, checkpoint=glm53_recipe.RECIPE.checkpoints[1])
    ctx_tp4 = replace(ctx_a, world_size=4)
    dir_a = glm_combo.unified_export_plan(ctx_a, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_b = glm_combo.unified_export_plan(ctx_b, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_tp4 = glm_combo.unified_export_plan(ctx_tp4, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    assert dir_a != dir_b
    assert dir_a != dir_tp4

    # 4. TieredMoeAttachment.configure separates default extents_dir by checkpoint_key and
    #    handles dict-valued resident layers plus safe no-op bind_routers when disabled.
    manifest_a = SimpleNamespace(shards=(SimpleNamespace(header_sha256="aaaa"),))
    manifest_b = SimpleNamespace(shards=(SimpleNamespace(header_sha256="bbbb"),))
    key_a = TieredMoeAttachment.checkpoint_key_for(manifest_a)
    key_b = TieredMoeAttachment.checkpoint_key_for(manifest_b)
    assert key_a is not None and key_b is not None and key_a != key_b

    off_p = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
    att_a = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_a,
    )
    att_b = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_b,
    )
    assert att_a.config.extents_dir != att_b.config.extents_dir

    # bind_routers with disabled attachment + active slab_packer must return None cleanly.
    res_p = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "slab_dict"))
    att_res = TieredMoeAttachment.configure(
        res_p, model_tag="kimi3", num_layers=1, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels",
    )
    assert att_res.shares_resident_slabs
    assert att_res.bind_routers((), device=torch.device("cpu"), core_storage=None) is None

    # bind_weights discovers PreparedExperts inside dict-valued layers (Kimi layout).
    from b12x.moe import fused_moe

    g = torch.Generator().manual_seed(7)
    fake_impl = SimpleNamespace(
        nvfp4_csf=None,
        representation=None,
        plan="impl-plan",
        w1_fp4=torch.randint(0, 256, (4, 32), dtype=torch.uint8, generator=g),
        w2_fp4=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w1_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w2_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
    )
    fake_prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(fake_prepared, "plan", "outer-plan")
    object.__setattr__(fake_prepared, "_impl", fake_impl)
    dict_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": fake_prepared}))
    assert att_res.bind_weights(dict_weights, device=torch.device("cpu"), core_storage=None) is None
    specs = att_res.export_kwargs(stream=None, graph_pool=None, core_storage=None, serving_graph_names=())
    assert len(specs["strided_initializers"]) == 1

    # 5. Qwen3.8 rejects --expert-scale-compression csf whenever shared slab extents are active.
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    qwen_csf_shared = replace(
        qwen38_recipe.RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        tiered_moe_offload=replace(
            qwen38_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "qwen-shared"),
        ),
    )
    qwen_ctx = ParameterContext(
        recipe=qwen38_recipe.RECIPE,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=qwen_csf_shared,
        command="export",
    )
    with pytest.raises(UsageError, match="--expert-scale-compression cannot accompany tiered MoE offload"):
        qwen_csf_shared.validate(qwen_ctx)


def _with_shadow_ctx_keys(
    base: dict[str, torch.Tensor],
    *,
    hidden_size: int = 32,
    d_model: int = 16,
    ctx_r: int = 16,
    ctx_mode: int = 0,
    include_h0_gate: bool = False,
    include_h0_null: bool = False,
    include_embed_ctx: bool = False,
) -> dict[str, torch.Tensor]:
    ckpt = dict(base)
    ckpt["ctx.norm_w"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
    ckpt["ctx.fc1_w"] = torch.zeros((ctx_r, hidden_size), dtype=torch.bfloat16)
    ckpt["ctx.fc1_b"] = torch.zeros((ctx_r,), dtype=torch.bfloat16)
    ckpt["ctx.fc2_w"] = torch.zeros((d_model, ctx_r), dtype=torch.bfloat16)
    ckpt["ctx.fc2_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    ckpt["ctx.meta"] = torch.tensor([float(ctx_mode)], dtype=torch.float32)
    if include_h0_gate:
        ckpt["ctx.h0_gate"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    if include_h0_null:
        ckpt["ctx.h0_null"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    if include_embed_ctx:
        embed_r = int(ckpt["embed_L0.fc1_w"].shape[0])
        ckpt["embed_L0.fc1_ctx_w"] = torch.zeros((embed_r, hidden_size), dtype=torch.bfloat16)
        ckpt["embed_L0.meta"] = torch.tensor([1.0, 2.0, 0.0, 2.0, 0.25], dtype=torch.float32)
    return ckpt


def _make_mock_runtime(
    cfg: TieredMoeConfig,
    tmp_path: Path,
    *,
    has_ctx: bool,
    ctx_mode: int = 0,
    has_h0_null: bool = False,
    has_embed_ctx: bool = False,
) -> TieredMoeRuntime:
    """Build a realistic CPU-only TieredMoeRuntime stub with distinct 22-tensor state and 5-tensor pred_scratch."""
    rt = object.__new__(TieredMoeRuntime)
    rt.config = cfg
    rt.k_dma = 2
    rt.k_nvme = 4
    rt.cache_dir = str(tmp_path)
    rt.state_tensors = [torch.zeros(1) for _ in range(22)]
    rt.dir_meta = rt.state_tensors[2]
    rt._state_reads = [t for idx, t in enumerate(rt.state_tensors) if idx != 2]
    rt.pred_scratch = [torch.zeros(1) for _ in range(5)]
    rt.feat_scratch = rt.pred_scratch[0]
    rt._pred_reads = rt.pred_scratch[1:]
    rt.shadow_shared_weights = [torch.zeros(1) for _ in range(44)]
    rt.shadow_ctx_weights = [torch.zeros(1) for _ in range(5)] + [None, torch.zeros(1) if has_h0_null else None]
    rt.has_ctx_predictor = has_ctx
    rt.ctx_mode = ctx_mode
    rt.has_ctx_h0_null = has_h0_null
    rt.embed_pred_weights = {0: (torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))}
    rt.embed_pred_ctx_weights = {0: torch.zeros(1) if has_embed_ctx else None}
    rt.embed_pred_meta = {0: (1.0, 0.0, 0.0, 0, 0, 0.5 if has_embed_ctx else 0.0)}
    rt.router_weights = tuple(torch.zeros((cfg.num_experts, cfg.hidden_size), dtype=torch.bfloat16) for _ in range(cfg.num_layers))
    rt.pred_router_weights = rt.router_weights
    rt.router_biases = (None,) * cfg.num_layers
    rt.is_trellis_p8 = False
    rt.vram_slot_byte_off = None
    rt.ram_slot_byte_off = None
    rt.expert_rate_all = None
    rt.rate_bytes = None
    rt.num_rates = 1
    return rt


def test_validate_offload_checkpoint_shadow_ctx_all_or_nothing_and_shapes():
    v1 = _build_synthetic_shadow_recur_ckpt()
    assert len(SHADOW_SHARED_KEYS) == 44
    assert len(SHADOW_CTX_KEYS) == 5
    assert SHADOW_CTX_OPTIONAL_KEYS == ("ctx.h0_gate", "ctx.h0_null", "ctx.meta")

    assert validate_offload_checkpoint(
        v1, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    ) == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    for mode in (0, 1, 2):
        v2 = _with_shadow_ctx_keys(
            v1,
            ctx_mode=mode,
            include_h0_gate=(mode == 2),
            include_h0_null=(mode == 1),
            include_embed_ctx=True,
        )
        info = validate_offload_checkpoint(
            v2, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )
        assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    for drop_key in SHADOW_CTX_KEYS:
        partial = _with_shadow_ctx_keys(v1)
        del partial[drop_key]
        with pytest.raises(ValueError, match="partial draft-context tensors"):
            validate_offload_checkpoint(
                partial, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
            )

    only_meta = dict(v1)
    only_meta["ctx.meta"] = torch.tensor([0.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="partial draft-context tensors"):
        validate_offload_checkpoint(
            only_meta, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_norm = _with_shadow_ctx_keys(v1)
    bad_norm["ctx.norm_w"] = torch.ones((16,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.norm_w"):
        validate_offload_checkpoint(
            bad_norm, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_rank = _with_shadow_ctx_keys(v1, ctx_r=12)
    with pytest.raises(ValueError, match="ctx.fc1_w"):
        validate_offload_checkpoint(
            bad_rank, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_fc2 = _with_shadow_ctx_keys(v1)
    bad_fc2["ctx.fc2_w"] = torch.zeros((8, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.fc2_w"):
        validate_offload_checkpoint(
            bad_fc2, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_gate = _with_shadow_ctx_keys(v1, include_h0_gate=True)
    bad_gate["ctx.h0_gate"] = torch.zeros((8,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.h0_gate"):
        validate_offload_checkpoint(
            bad_gate, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_null_dtype = _with_shadow_ctx_keys(v1, include_h0_null=True)
    bad_null_dtype["ctx.h0_null"] = torch.zeros((16,), dtype=torch.int32)
    with pytest.raises(ValueError, match="ctx.h0_null.*floating-point"):
        validate_offload_checkpoint(
            bad_null_dtype, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_mode = _with_shadow_ctx_keys(v1, ctx_mode=3)
    with pytest.raises(ValueError, match="ctx_mode must be 0, 1, or 2"):
        validate_offload_checkpoint(
            bad_mode, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_embed_ctx = _with_shadow_ctx_keys(v1, include_embed_ctx=True)
    bad_embed_ctx["embed_L0.fc1_ctx_w"] = torch.zeros((16, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="embed_L0.fc1_ctx_w"):
        validate_offload_checkpoint(
            bad_embed_ctx, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )


def test_default_predictor_revisions_preserves_existing_model_identities():
    assert default_predictor_revision("glm53") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("qwen38") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("deepseek41") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("deepseek41-trellismx-2.35bpw") == (
        DEFAULT_PREDICTOR_REVISIONS["deepseek41-trellismx-2.35bpw"]
    )
    assert default_predictor_revision("deepseek41-trellismx-2.35bpw") != DEFAULT_PREDICTOR_REVISION

    std_params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="deepseek41")
    tmx_params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="deepseek41-trellismx-2.35bpw")
    assert TieredMoeAttachment.identity_fields_for(std_params)["tiered_moe_weights"].startswith(
        f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:"
    )
    assert TieredMoeAttachment.identity_fields_for(tmx_params)["tiered_moe_weights"].startswith(
        f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISIONS['deepseek41-trellismx-2.35bpw']}:"
    )


def test_runtime_step_shadow_params_and_prepare_step_context(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod

    cfg = TieredMoeConfig(
        num_layers=5,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        top_k=2,
        extents_dir=tmp_path / "ext",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
        max_decode_tokens=16,
    )

    rt_v1 = _make_mock_runtime(cfg, tmp_path, has_ctx=False)
    assert rt_v1.uses_draft_ctx is False
    assert rt_v1.step_shadow_params(False) == (0, 0, 0, 0)
    assert rt_v1.step_shadow_params(True) == (0, 0, 0, 0)

    rt_m0 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=0)
    assert rt_m0.uses_draft_ctx is True
    assert rt_m0.step_shadow_params(True) == (1, 0, 0, 0)
    assert rt_m0.step_shadow_params(False) == (1, 1, 0, 0)

    rt_m1_null = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=True)
    assert rt_m1_null.step_shadow_params(True) == (1, 0, 1, 0)
    assert rt_m1_null.step_shadow_params(False) == (1, 1, 1, 0)

    rt_m1_nonull = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=False)
    assert rt_m1_nonull.step_shadow_params(True) == (1, 0, 1, 0)
    assert rt_m1_nonull.step_shadow_params(False) == (1, 1, 0, 0)

    rt_m2 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    assert rt_m2.step_shadow_params(True) == (1, 0, 0, 1)
    assert rt_m2.step_shadow_params(False) == (1, 1, 0, 0)

    surv_calls: list[tuple] = []
    init_calls: list[tuple] = []
    embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_shadow_init_ctx", lambda *args: init_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: embed_calls.append(args))

    emb = torch.zeros((4, 32), dtype=torch.bfloat16)
    ctx = torch.ones((4, 32), dtype=torch.bfloat16)
    nv = torch.tensor([4], dtype=torch.int32)

    # Mid-batch decode (8 < T <= max_decode_tokens=16) clears stale step_tok_surv without running ctx/embed.
    rt_m2.prepare_step_context(
        torch.zeros((12, 32), dtype=torch.bfloat16),
        torch.tensor([12], dtype=torch.int32),
        draft_ctx=torch.zeros((12, 32), dtype=torch.bfloat16),
    )
    assert len(surv_calls) == 1
    assert surv_calls[0][3] is None and surv_calls[0][4] is None
    assert init_calls == [] and embed_calls == []

    # True prefill (> max_decode_tokens) skips surv/init_ctx/embed_prefetch completely.
    surv_calls.clear()
    rt_m2.prepare_step_context(
        torch.zeros((20, 32), dtype=torch.bfloat16),
        torch.tensor([20], dtype=torch.int32),
    )
    assert surv_calls == [] and init_calls == [] and embed_calls == []

    # Decode/verify with draft_ctx invokes set_tok_surv, shadow_init_ctx, and embed_prefetch with ctx + gamma_ctx.
    rt_m2.prepare_step_context(emb, nv, draft_ctx=ctx)
    assert len(surv_calls) == 1
    assert len(init_calls) == 1
    assert init_calls[0][4] is ctx
    assert init_calls[0][9] == 2
    assert init_calls[0][10] == 4
    assert len(embed_calls) == 1
    assert embed_calls[0][24] is ctx
    assert embed_calls[0][25] is rt_m2.embed_pred_ctx_weights[0]
    assert embed_calls[0][26] == 0.5

    # v1 runtime never calls init_ctx and passes None/0.0 to embed_prefetch even if draft_ctx is supplied.
    init_calls.clear()
    embed_calls.clear()
    rt_v1.prepare_step_context(emb, nv, draft_ctx=ctx)
    assert init_calls == []
    assert len(embed_calls) == 1
    assert embed_calls[0][24] is None
    assert embed_calls[0][25] is None
    assert embed_calls[0][26] == 0.0

    assert hasattr(torch.ops.flare, "tiered_moe_set_tok_surv")
    assert hasattr(torch.ops.flare, "tiered_moe_shadow_init_ctx")
    assert hasattr(torch.ops.flare, "tiered_moe_wait_and_bind_p8")
    assert hasattr(torch.ops.flare, "tiered_moe_fork_predict_shadow_recur_handle")
    assert hasattr(torch.ops.flare, "tiered_moe_embed_prefetch")


@pytest.mark.parametrize("logit_offset", [0, 1])
def test_gather_packed_draft_ctx_ragged_dspark_and_dflash2(logit_offset: int):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import gather_packed_draft_ctx

    batch, block, width, hidden, cap = 2, 5, 5, 8, 8
    hh = torch.zeros((batch, block, hidden), dtype=torch.bfloat16)
    for r in range(batch):
        for c in range(block):
            hh[r, c] = float(r * 100 + c + 1)

    starts = torch.tensor([10, 20], dtype=torch.int64)
    limits = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([0, 1], dtype=torch.int64)
    pages = torch.zeros((batch, 2), dtype=torch.int32)
    candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width)
    live_rows = torch.tensor([2], dtype=torch.int32)

    meta = Metadata.pack(
        starts, limits, state_rows, pages, candidates, live_rows,
        token_capacity=cap, sample_count=batch * width, max_query_tokens=width,
    )
    packed = gather_packed_draft_ctx({"head_hidden": hh}, meta, batch=batch, logit_offset=logit_offset)
    assert packed is not None
    assert packed.shape == (cap, hidden)
    assert packed.dtype == torch.bfloat16

    expected = torch.zeros((cap, hidden), dtype=torch.bfloat16)
    for row_idx, (req_idx, col_idx) in enumerate(((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))):
        src_col = max(0, min(block - 1, col_idx - 1 + logit_offset))
        expected[row_idx] = hh[req_idx, src_col]
    assert torch.equal(packed, expected)
    assert torch.all(meta.positions[5:] == -1)
    assert torch.all(packed[5:] == 0)

    meta_inactive = Metadata.pack(
        starts, torch.tensor([0, 2], dtype=torch.int32), state_rows, pages, candidates,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=cap, sample_count=batch * width, max_query_tokens=width,
    )
    packed_inact = gather_packed_draft_ctx({"head_hidden": hh}, meta_inactive, batch=batch, logit_offset=logit_offset)
    assert packed_inact is not None
    expected_inact = torch.zeros((cap, hidden), dtype=torch.bfloat16)
    for row_idx, col_idx in enumerate((0, 1)):
        src_col = max(0, min(block - 1, col_idx - 1 + logit_offset))
        expected_inact[row_idx] = hh[1, src_col]
    assert torch.equal(packed_inact, expected_inact)


def test_parallel_draft_verify_forwards_draft_ctx_only_when_decoder_accepts(monkeypatch):
    from hyperflare_recipes.components import parallel_draft

    batch, width, block, hidden, vocab, cap = 2, 4, 4, 8, 6, 6

    def _run_verify(decoder_obj):
        rnd = object.__new__(parallel_draft.PreparedParallelDraftRound)
        rnd.batch = batch
        rnd.width = width
        rnd.target_token_capacity = cap
        rnd.vocabulary_parallel = False
        rnd.use_compact_target_logits = False
        rnd.decoder = decoder_obj
        rnd.context = None
        rnd.owner = SimpleNamespace(
            logit_offset=0,
            inputs=SimpleNamespace(
                row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
                query_lengths=torch.tensor([3, 2], dtype=torch.int32),
                request_state_rows=torch.tensor([[0], [1]], dtype=torch.int64),
                page_tables=torch.zeros((2, 2), dtype=torch.int32),
                live_rows=torch.tensor([2], dtype=torch.int32),
            ),
            requests=SimpleNamespace(capacity=2),
            pool=SimpleNamespace(last_hidden=torch.zeros((2, hidden), dtype=torch.bfloat16)),
            weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden})),
            completion=None,
        )
        target_op = SimpleNamespace(
            layout={"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)},
            run=lambda scratch, logits, **kw: (scratch["probabilities"].fill_(1.0 / vocab), scratch["valid"].fill_(True)),
        )
        verify_op = SimpleNamespace(
            layout={},
            run=lambda scratch, *a, **kw: SimpleNamespace(valid=torch.ones((batch, width), dtype=torch.bool)),
        )
        commit_op = lambda logits, **kw: SimpleNamespace(emitted_count=torch.ones(batch, dtype=torch.int64))
        rnd.operations = (target_op, (), verify_op, commit_op)

        hh = torch.arange(batch * block * hidden, dtype=torch.bfloat16).view(batch, block, hidden)
        proposal = parallel_draft.DraftProposalState(
            before=torch.tensor([5, 9], dtype=torch.int64),
            active=torch.tensor([True, True]),
            candidates=torch.zeros((batch, width), dtype=torch.int64),
            drafts=torch.zeros((batch, width - 1), dtype=torch.int64),
            valid=torch.ones((batch, width - 1), dtype=torch.bool),
            base_offset=torch.zeros(batch, dtype=torch.int64),
            metadata=None,
            features={"head_hidden": hh},
        )
        monkeypatch.setattr(parallel_draft, "save_hidden", lambda *a, **kw: None)
        rnd.verify(probabilities=torch.full((batch, width - 1, vocab), 1.0 / vocab), proposal=proposal)

    seen_ctx = {}

    class _CtxDecoder:
        accepts_draft_ctx = True

        def __call__(self, metadata, *, draft_ctx=None):
            seen_ctx["draft_ctx"] = draft_ctx
            seen_ctx["metadata"] = metadata
            return (
                torch.zeros((batch * width, hidden), dtype=torch.bfloat16),
                torch.zeros((batch * width, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    _run_verify(_CtxDecoder())
    assert seen_ctx["draft_ctx"] is not None
    assert seen_ctx["draft_ctx"].shape == (cap, hidden)
    assert torch.all(seen_ctx["draft_ctx"][5:] == 0)

    called_legacy = []

    class _LegacyDecoder:
        def __call__(self, metadata):
            called_legacy.append(metadata)
            return (
                torch.zeros((batch * width, hidden), dtype=torch.bfloat16),
                torch.zeros((batch * width, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    _run_verify(_LegacyDecoder())
    assert len(called_legacy) == 1


def test_dflash2_prepared_draft_call_returns_head_hidden_features():
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block_size, hidden_size, vocab = 2, 4, 16, 32
    draft = object.__new__(PreparedDraft)
    draft.block_size = block_size
    draft.hidden_size = hidden_size

    hidden = torch.arange(batch * block_size * hidden_size, dtype=torch.bfloat16).view(batch * block_size, hidden_size)
    logits = torch.zeros((batch * block_size, vocab), dtype=torch.float32)
    sel_feats = torch.ones((batch, block_size, 8), dtype=torch.bfloat16)
    draft.forward = lambda metadata: (hidden, logits, sel_feats)

    result = draft(metadata=SimpleNamespace())
    assert len(result) == 3
    out_logits, out_sel, features = result
    assert out_logits is logits
    assert out_sel is sel_feats
    assert isinstance(features, dict) and "head_hidden" in features
    assert features["head_hidden"].shape == (batch, block_size, hidden_size)
    assert torch.equal(features["head_hidden"], hidden.view(batch, block_size, hidden_size))


def test_prepare_step_context_skip_embed_prefetch_preserves_shadow_init_ctx(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod

    cfg = TieredMoeConfig(
        num_layers=5,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        top_k=2,
        extents_dir=tmp_path / "ext",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
    )

    surv_calls: list[tuple] = []
    init_calls: list[tuple] = []
    embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_shadow_init_ctx", lambda *args: init_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: embed_calls.append(args))

    emb = torch.zeros((4, 32), dtype=torch.bfloat16)
    ctx = torch.ones((4, 32), dtype=torch.bfloat16)
    nv = torch.tensor([4], dtype=torch.int32)

    rt_v2 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    assert rt_v2.supports_early_embed_prefetch is True
    rt_v2.prepare_step_context(emb, nv, draft_ctx=ctx, skip_embed_prefetch=True)
    assert len(init_calls) == 1
    assert init_calls[0][4] is ctx
    assert init_calls[0][9] == 2
    assert init_calls[0][10] == 4
    assert embed_calls == []

    init_calls.clear()
    rt_m1 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=True, has_embed_ctx=False)
    assert rt_m1.supports_early_embed_prefetch is True
    rt_m1.prepare_step_context(emb, nv, draft_ctx=None, skip_embed_prefetch=True)
    assert len(init_calls) == 1
    assert init_calls[0][4] is None
    assert init_calls[0][9] == 1
    assert embed_calls == []

    emb_w = torch.arange(10 * 32, dtype=torch.bfloat16).view(10, 32)
    tok_ids = torch.tensor([[-1, 2, 5, 99]], dtype=torch.int64)
    assert rt_v2.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is True
    assert len(embed_calls) == 1
    assert embed_calls[0][5] is None
    assert embed_calls[0][15] == 4
    assert torch.equal(embed_calls[0][4], emb_w[torch.tensor([0, 2, 5, 9], dtype=torch.int64)])
    assert torch.equal(embed_calls[0][24], ctx)

    embed_calls.clear()
    assert rt_v2.prefetch_early_from_tokens(
        torch.zeros((3, 3), dtype=torch.int64),
        emb_w,
        draft_ctx=torch.zeros((9, 32), dtype=torch.bfloat16),
        spec_width=3,
    ) is False
    assert rt_v2.prefetch_early_from_tokens(
        tok_ids,
        emb_w,
        draft_ctx=torch.zeros((4, 16), dtype=torch.bfloat16),
        spec_width=4,
    ) is False
    rt_v1 = _make_mock_runtime(cfg, tmp_path, has_ctx=False, has_embed_ctx=False)
    assert rt_v1.supports_early_embed_prefetch is False
    assert rt_v1.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is False
    rt_no_embed = _make_mock_runtime(cfg, tmp_path, has_ctx=True, has_embed_ctx=False)
    rt_no_embed.embed_pred_weights = {}
    assert rt_no_embed.supports_early_embed_prefetch is False
    assert rt_no_embed.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is False
    assert embed_calls == []


def test_decoder_early_prefetch_and_skip_embed_prefetch_wiring():
    import inspect
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder as DS41Decoder

    sig = inspect.signature(DS41Decoder.__call__)
    assert "skip_embed_prefetch" in sig.parameters
    assert sig.parameters["skip_embed_prefetch"].default is False

    emb_w = torch.randn((16, 32), dtype=torch.bfloat16)
    toks = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    ctx = torch.randn((4, 32), dtype=torch.bfloat16)
    seen_rt: list[tuple] = []

    class _FakeRuntime:
        def __init__(self, *, v2: bool, mode: str = "learned"):
            self.uses_draft_ctx = v2
            self.supports_early_embed_prefetch = v2
            self.config = SimpleNamespace(predictor_mode=mode)

        def prefetch_early_from_tokens(self, token_ids, embedding_weight, *, draft_ctx, spec_width, draft_surv=None):
            seen_rt.append((token_ids, embedding_weight, draft_ctx, spec_width, draft_surv))
            return self.supports_early_embed_prefetch

    ds_dec = object.__new__(DS41Decoder)
    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="learned")
    ds_dec.mode = "verify"
    ds_dec.weights = SimpleNamespace(embedding=emb_w)
    assert ds_dec.accepts_draft_ctx is True
    assert ds_dec.accepts_draft_surv is True
    assert ds_dec.supports_early_embed_prefetch is True
    assert ds_dec.prefetch_early_from_draft(toks, ctx, spec_width=4) is True
    assert len(seen_rt) == 1 and seen_rt[0][1] is emb_w and seen_rt[0][3] == 4

    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="none")
    assert ds_dec.accepts_draft_surv is False

    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="learned")
    ds_dec.mode = "prefill"
    assert ds_dec.accepts_draft_surv is False
    assert ds_dec.supports_early_embed_prefetch is False
    assert ds_dec.prefetch_early_from_draft(toks, ctx, spec_width=4) is False


@pytest.mark.parametrize(
    ("logit_offset", "batch", "width", "block"),
    [
        (0, 1, 8, 7),
        (0, 2, 4, 4),
        (0, 1, 6, 4),
        (0, 2, 4, 3),
        (1, 1, 8, 8),
        (1, 2, 4, 4),
        (1, 1, 6, 4),
    ],
)
def test_align_proposal_draft_ctx_matches_gather_packed_draft_ctx(
    logit_offset: int,
    batch: int,
    width: int,
    block: int,
):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import (
        align_proposal_draft_ctx,
        gather_packed_draft_ctx,
    )

    hidden = 8
    hh = torch.zeros((batch, block, hidden), dtype=torch.bfloat16)
    for r in range(batch):
        for c in range(block):
            hh[r, c] = float(r * 100 + c + 1)

    aligned = align_proposal_draft_ctx(
        {"head_hidden": hh},
        batch=batch,
        width=width,
        logit_offset=logit_offset,
    )
    assert aligned is not None
    assert aligned.shape == (batch * width, hidden)
    assert aligned.is_contiguous()

    if logit_offset == 0:
        for r in range(batch):
            assert torch.equal(aligned[r * width + 0], hh[r, 0])
            for k in range(1, width):
                assert torch.equal(aligned[r * width + k], hh[r, min(k - 1, block - 1)])

    starts = torch.arange(batch, dtype=torch.int64) * 10 + 5
    limits = torch.full((batch,), width, dtype=torch.int32)
    state_rows = torch.arange(batch, dtype=torch.int64)
    pages = torch.zeros((batch, 2), dtype=torch.int32)
    candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    meta = Metadata.pack(
        starts, limits, state_rows, pages, candidates, live_rows,
        token_capacity=batch * width, sample_count=batch * width, max_query_tokens=width,
    )
    gathered = gather_packed_draft_ctx(
        {"head_hidden": hh},
        meta,
        batch=batch,
        logit_offset=logit_offset,
    )
    assert gathered is not None
    assert torch.equal(aligned, gathered)

    aligned_2d = align_proposal_draft_ctx(
        {"head_hidden": hh.reshape(batch * block, hidden)},
        batch=batch,
        width=width,
        logit_offset=logit_offset,
    )
    assert aligned_2d is not None
    assert torch.equal(aligned_2d, aligned)

    if batch >= 2:
        active = torch.tensor([True] + [False] * (batch - 1), dtype=torch.bool)
        aligned_masked = align_proposal_draft_ctx(
            {"head_hidden": hh},
            batch=batch,
            width=width,
            logit_offset=logit_offset,
            active=active,
        )
        assert aligned_masked is not None
        assert torch.equal(aligned_masked[:width], aligned[:width])
        assert torch.all(aligned_masked[width:] == 0)


def test_parallel_draft_propose_early_embed_prefetch_overlap_and_guards(tmp_path, monkeypatch):
    from hyperflare_recipes.components import parallel_draft
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    monkeypatch.setattr(seams_mod, "loaded_if_ready", lambda device: None)
    monkeypatch.setattr(parallel_draft, "save_hidden", lambda *a, **kw: None)

    hidden, vocab = 8, 6

    def _make_round(
        *,
        batch: int,
        width: int,
        block: int,
        decoder_obj,
        proposal_only: bool = False,
        weights_obj=None,
        include_head_hidden: bool = True,
        logit_offset: int = 0,
    ):
        rnd = object.__new__(parallel_draft.PreparedParallelDraftRound)
        rnd.batch = batch
        rnd.width = width
        rnd.generate_proposals = True
        rnd.proposal_only = proposal_only
        rnd.target_token_capacity = batch * width
        rnd.vocabulary_parallel = False
        rnd.use_compact_target_logits = False
        rnd.distribution_confidence = False
        rnd.decoder = decoder_obj
        rnd.context = None
        rnd.selector = None
        rnd.shortlisted_selector = None
        rnd.markov = None
        rnd.recurrent = None
        rnd.proposal_block = None
        rnd.validator = SimpleNamespace(
            validate=lambda: (None, None),
            begin=lambda val, present=None: SimpleNamespace(
                lengths=torch.full((batch,), width, dtype=torch.int32),
            ),
        )
        rnd.validation = lambda x: x

        hh = torch.arange(batch * block * hidden, dtype=torch.bfloat16).view(batch, block, hidden)
        draft_features = {"head_hidden": hh} if include_head_hidden else {}

        def _fake_draft(draft_meta):
            logits = torch.zeros((batch, block, vocab), dtype=torch.float32)
            return logits, None, draft_features

        rnd.draft = None if width == 1 else _fake_draft

        def _full_proposal_run(base, markov_token, drafts, probabilities, valid, seed, base_offset):
            for r in range(batch):
                for k in range(width - 1):
                    drafts[r, k] = (r + 1) * 10 + k + 1
            valid.fill_(True)
            probabilities.fill_(1.0 / vocab)

        rnd.full_proposal = None if width == 1 else SimpleNamespace(run=_full_proposal_run)

        target_op = SimpleNamespace(
            layout={"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)},
            run=lambda scratch, logits, **kw: (scratch["probabilities"].fill_(1.0 / vocab), scratch["valid"].fill_(True)),
        )
        verify_op = SimpleNamespace(
            layout={},
            run=lambda scratch, *a, **kw: SimpleNamespace(valid=torch.ones((batch, width), dtype=torch.bool)),
        )
        commit_op = lambda logits, **kw: SimpleNamespace(emitted_count=torch.ones(batch, dtype=torch.int64))
        rnd.operations = (target_op, (), verify_op, commit_op)

        pending = torch.arange(1, batch + 1, dtype=torch.int64)
        base_weights = (
            weights_obj
            if weights_obj is not None
            else SimpleNamespace(
                config=SimpleNamespace(
                    text={"hidden_size": hidden},
                    draft=SimpleNamespace(noise_token=0),
                ),
                shard=SimpleNamespace(world_size=1),
            )
        )
        rnd.owner = SimpleNamespace(
            logit_offset=logit_offset,
            block_size=block,
            weights=base_weights,
            inputs=SimpleNamespace(
                row_slot_ids=torch.arange(batch, dtype=torch.int32),
                row_generations=torch.zeros(batch, dtype=torch.int64),
                query_lengths=torch.full((batch,), width, dtype=torch.int32),
                request_state_rows=torch.arange(batch, dtype=torch.int64)[:, None],
                page_tables=torch.zeros((batch, 2), dtype=torch.int32),
                live_rows=torch.tensor([batch], dtype=torch.int32),
            ),
            requests=SimpleNamespace(
                capacity=max(batch, 2),
                histogram=torch.zeros(1),
                consumed_tokens=torch.full((max(batch, 2),), 5, dtype=torch.int64),
                pending_token=torch.cat((pending, torch.zeros(max(batch, 2) - batch, dtype=torch.int64))),
                generation=torch.zeros(max(batch, 2), dtype=torch.int64),
                seed=torch.zeros(max(batch, 2), dtype=torch.int64),
            ),
            generation=torch.zeros(max(batch, 2), dtype=torch.int64),
            offset=torch.zeros(max(batch, 2), dtype=torch.int64),
            pool=SimpleNamespace(last_hidden=torch.zeros((max(batch, 2), hidden), dtype=torch.bfloat16)),
            completion=None,
        )
        return rnd, hh

    early_calls: list[tuple] = []
    verify_calls: list[dict] = []

    class _V2Decoder:
        accepts_draft_ctx = True
        supports_early_embed_prefetch = True

        def prefetch_early_from_draft(self, token_ids, draft_ctx, *, spec_width):
            early_calls.append((token_ids.clone(), draft_ctx.clone(), spec_width))
            return True

        def __call__(self, metadata, *, draft_ctx=None, skip_embed_prefetch=False):
            verify_calls.append({"draft_ctx": draft_ctx, "skip_embed_prefetch": skip_embed_prefetch})
            t = int(metadata.positions.shape[0])
            return (
                torch.zeros((t, hidden), dtype=torch.bfloat16),
                torch.zeros((t, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    rnd_v2, hh_v2 = _make_round(batch=1, width=4, block=4, decoder_obj=_V2Decoder())
    probs = torch.zeros((1, 3, vocab), dtype=torch.float32)
    proposal = rnd_v2.propose(probabilities=probs)
    assert proposal.early_embed_prefetched is True
    assert len(early_calls) == 1
    tok_seen, ctx_seen, width_seen = early_calls[0]
    assert width_seen == 4
    assert torch.equal(tok_seen, torch.tensor([[1, 11, 12, 13]], dtype=torch.int64))
    expected_ctx = parallel_draft.align_proposal_draft_ctx({"head_hidden": hh_v2}, batch=1, width=4, logit_offset=0)
    assert torch.equal(ctx_seen, expected_ctx)

    rnd_v2.verify(probabilities=probs, proposal=proposal)
    assert len(verify_calls) == 1
    assert verify_calls[0]["draft_ctx"] is not None
    assert verify_calls[0]["skip_embed_prefetch"] is True

    # proposal_only=True packed speculative round with runtime bound to weights.
    op_surv_calls: list[tuple] = []
    op_embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: op_surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: op_embed_calls.append(args))

    cfg_packed = TieredMoeConfig(
        num_layers=2,
        num_experts=4,
        hidden_size=hidden,
        intermediate_size=8,
        top_k=2,
        extents_dir=tmp_path / "ext_packed",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
    )
    rt = _make_mock_runtime(cfg_packed, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    scales = _dummy_scales(layer=0)
    scales.bind_runtime(rt)
    emb_w = torch.arange(32 * hidden, dtype=torch.bfloat16).view(32, hidden)
    packed_weights = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": hidden}, draft=SimpleNamespace(noise_token=0)),
        shard=SimpleNamespace(world_size=1),
        embedding=emb_w,
        layers=(SimpleNamespace(moe=SimpleNamespace(experts=scales)),),
    )

    src_round, hh_src = _make_round(
        batch=2, width=4, block=4, decoder_obj=None, proposal_only=True, weights_obj=packed_weights,
    )
    probs2 = torch.zeros((2, 3, vocab), dtype=torch.float32)
    packed_prop = src_round.propose(advance_rng=False, probabilities=probs2)
    assert packed_prop.early_embed_prefetched is True
    assert len(op_embed_calls) == 1
    assert op_embed_calls[0][5] is None
    assert op_embed_calls[0][15] == 4
    expected_packed_ctx = parallel_draft.align_proposal_draft_ctx(
        {"head_hidden": hh_src}, batch=2, width=4, logit_offset=0,
    )
    assert torch.equal(op_embed_calls[0][24], expected_packed_ctx)

    verify_calls.clear()
    tgt_round, _ = _make_round(batch=2, width=4, block=4, decoder_obj=_V2Decoder(), weights_obj=packed_weights)
    handed_off = dataclasses.replace(packed_prop, active=packed_prop.active & torch.tensor([True, True]))
    assert handed_off.early_embed_prefetched is True
    tgt_round.verify(probabilities=probs2, proposal=handed_off)
    assert len(verify_calls) == 1
    assert verify_calls[0]["skip_embed_prefetch"] is True

    early_calls.clear()
    verify_calls.clear()
    rnd_wide, _ = _make_round(batch=3, width=4, block=4, decoder_obj=_V2Decoder())
    probs_wide = torch.zeros((3, 3, vocab), dtype=torch.float32)
    prop_wide = rnd_wide.propose(probabilities=probs_wide)
    assert prop_wide.early_embed_prefetched is False
    assert early_calls == []
    rnd_wide.verify(probabilities=probs_wide, proposal=prop_wide)
    assert verify_calls[-1]["draft_ctx"] is not None
    assert verify_calls[-1]["skip_embed_prefetch"] is False


def test_align_and_gather_packed_draft_surv_ragged_batch():
    from hyperflare_recipes.components.parallel_draft import (
        align_proposal_draft_surv,
        gather_packed_draft_surv,
    )

    conf = torch.tensor([[0.9, 0.8, 0.2], [0.7, 0.1, 0.1]], dtype=torch.float32)
    ql = torch.tensor([3, 2], dtype=torch.int32)
    flat = align_proposal_draft_surv(conf, batch=2, width=4, query_lengths=ql)
    assert flat is not None and flat.shape == (8,)
    v = flat.tolist()
    assert abs(v[0] - 1.0) < 1e-5 and abs(v[1] - 0.975) < 1e-5 and abs(v[2] - 0.93) < 1e-5 and v[3] == 0.0
    assert abs(v[4] - 1.0) < 1e-5 and abs(v[5] - 0.925) < 1e-5 and v[6] == 0.0 and v[7] == 0.0

    meta = SimpleNamespace(
        requests=torch.tensor([0, 0, 0, 1, 1, 0, 0, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        positions=torch.tensor([10, 11, 12, 20, 21, -1, -1, -1], dtype=torch.int32),
    )
    packed = gather_packed_draft_surv(conf, meta, batch=2)
    assert packed is not None and packed.shape == (8,)
    p = packed.tolist()
    assert abs(p[0] - 1.0) < 1e-5 and abs(p[1] - 0.975) < 1e-5 and abs(p[2] - 0.93) < 1e-5
    assert abs(p[3] - 1.0) < 1e-5 and abs(p[4] - 0.925) < 1e-5
    assert p[5:] == [0.0, 0.0, 0.0]


def test_trellismx_rate_grouped_resident_strided_init_zero_duplication_roundtrip(tmp_path, monkeypatch):
    """Verify rate-grouped TrellisMX slabs support zero-duplication resident StridedInitializer + offload reuse."""
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    # 2 layers x 6 experts, hidden=256 (16 tiles), inter=256 (16 tiles) -> n_tiles=256.
    # Tile words u32: k2=16 (49152 B/expert), p25=20 (61440 B), k3=24 (73728 B), k4=32 (98304 B) — all 4 KiB-aligned.
    L, E, H, I = 2, 6, 256, 256
    tile_u32 = {"k2": 16, "p25": 20, "k3": 24, "k4": 32}
    rate_codes = {"k2": 0, "p25": 1, "k3": 2, "k4": 3}
    rate_set = ("k2", "p25", "k3", "k4")
    layer_rate_assignments = [
        ("k2", "k4", "p25", "k2", "k3", "k4"),
        ("k3", "k3", "k2", "k4", "k2", "p25"),
    ]
    n_tiles = (H // 16) * (I // 16)

    def _build_fake_p8_runtime(layer_idx: int, seed: int):
        gen = torch.Generator().manual_seed(seed)
        assign = layer_rate_assignments[layer_idx]
        rates_i32 = torch.tensor([rate_codes[r] for r in assign], dtype=torch.int32)
        slots_i32 = torch.empty(E, dtype=torch.int32)
        counts: dict[str, int] = {r: 0 for r in rate_set}
        for e, r in enumerate(assign):
            slots_i32[e] = counts[r]
            counts[r] += 1

        w13_parts: list[torch.Tensor] = []
        w2_parts: list[torch.Tensor] = []
        w13_base = torch.empty((2, E), dtype=torch.int64)
        w2_base = torch.empty((E,), dtype=torch.int64)
        w13_cur = 0
        w2_cur = 0
        for r in rate_set:
            c = counts[r]
            if c == 0:
                continue
            half_u32 = n_tiles * tile_u32[r]
            g_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            u_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            d_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            w13_parts.append(torch.cat((g_bank.reshape(-1), u_bank.reshape(-1))))
            w2_parts.append(d_bank.reshape(-1))
            for e in range(E):
                if assign[e] != r:
                    continue
                s = int(slots_i32[e].item())
                w13_base[0, e] = w13_cur + s * half_u32
                w13_base[1, e] = w13_cur + (c + s) * half_u32
                w2_base[e] = w2_cur + s * half_u32
            w13_cur += 2 * c * half_u32
            w2_cur += c * half_u32

        w13_stream = torch.cat(w13_parts).contiguous()
        w2_stream = torch.cat(w2_parts).contiguous()
        return SimpleNamespace(
            experts=E,
            hidden=H,
            intermediate=I,
            rate_set=rate_set,
            expert_rate=rates_i32,
            w13_stream=w13_stream,
            w2_stream=w2_stream,
            w13_expert_base=w13_base,
            w2_expert_base=w2_base,
            sidecar_manifest_sha256="deadbeef" * 8,
        )

    rts = [_build_fake_p8_runtime(0, 100), _build_fake_p8_runtime(1, 200)]
    fake_prepared = [SimpleNamespace(p8_rt=rt) for rt in rts]
    monkeypatch.setattr(packer_mod, "_trellismx_p8_runtime", lambda obj: obj.p8_rt)

    ext_dir = tmp_path / "tmx_shared"
    cfg = TieredMoeConfig(L, E, H, I, 2, ext_dir, s_active_decode=4, s_active_prefill=4)
    packer = TieredExpertExtentPacker(cfg)
    for l_idx in range(L):
        packer.attach_resident_layer(l_idx, fake_prepared[l_idx])
    dir_path, seg_paths, layout = packer.finalize()
    assert isinstance(layout, TrellisSlabLayout)
    assert len(seg_paths) == 1
    assert dir_path.stat().st_size == L * E * 24

    # 1. Simulate StridedInitializerSpecs into zeroed copies and assert 100% bit-exact stream reconstruction.
    specs = packer.build_strided_initializers()
    assert len(specs) == 8  # 2 layers x 4 active rates
    seg_bytes = seg_paths[0].read_bytes()
    recon_w13 = [torch.zeros_like(rt.w13_stream) for rt in rts]
    recon_w2 = [torch.zeros_like(rt.w2_stream) for rt in rts]

    for spec in specs:
        assert spec.payload_name == "extents-tiered_moe-seg-0"
        assert spec.source_path == str(seg_paths[0].resolve())
        for rec_idx in range(spec.record_count):
            rec_off = spec.source_offset + rec_idx * spec.record_stride
            for fld in spec.fields:
                src_slice = seg_bytes[rec_off + fld.source_offset : rec_off + fld.source_offset + fld.nbytes]
                # Map original w13/w2 pointer to our zeroed reconstruction buffer.
                matched = False
                for l_idx, rt in enumerate(rts):
                    for orig_t, dst_t in ((rt.w13_stream, recon_w13[l_idx]), (rt.w2_stream, recon_w2[l_idx])):
                        base = int(orig_t.data_ptr())
                        end = base + orig_t.numel() * orig_t.element_size()
                        dst_addr = fld.address + rec_idx * fld.destination_stride
                        if base <= dst_addr < end:
                            rel = dst_addr - base
                            dst_bytes = dst_t.view(torch.uint8).reshape(-1)
                            dst_bytes[rel : rel + fld.nbytes].copy_(
                                torch.frombuffer(bytearray(src_slice), dtype=torch.uint8)
                            )
                            matched = True
                            break
                    if matched:
                        break
                assert matched

    for l_idx, rt in enumerate(rts):
        assert torch.equal(recon_w13[l_idx], rt.w13_stream)
        assert torch.equal(recon_w2[l_idx], rt.w2_stream)

    # 2. Verify directory.bin points every (layer, expert) to exact 4 KiB-aligned [gate|up|down] slab for offload!
    dir_raw = dir_path.read_bytes()
    for l_idx, rt in enumerate(rts):
        w13_u8 = rt.w13_stream.view(torch.uint8).reshape(-1)
        w2_u8 = rt.w2_stream.view(torch.uint8).reshape(-1)
        for e in range(E):
            idx = l_idx * E + e
            seg_i, _pad, rel_off, nbytes = struct.unpack("<IIQQ", dir_raw[idx * 24 : (idx + 1) * 24])
            assert seg_i == 0
            assert rel_off % ALIGN_4K == 0
            assert nbytes % ALIGN_4K == 0
            half_b = nbytes // 3
            g_off = int(rt.w13_expert_base[0, e].item()) * 4
            u_off = int(rt.w13_expert_base[1, e].item()) * 4
            d_off = int(rt.w2_expert_base[e].item()) * 4
            expected_slab = bytes(w13_u8[g_off : g_off + half_b].numpy()) + bytes(
                w13_u8[u_off : u_off + half_b].numpy()
            ) + bytes(w2_u8[d_off : d_off + half_b].numpy())
            assert seg_bytes[rel_off : rel_off + nbytes] == expected_slab

    # 3. Second resident packer over the same directory reuses segments with 0 B duplication!
    packer2 = TieredExpertExtentPacker(cfg)
    for l_idx in range(L):
        packer2.attach_resident_layer(l_idx, fake_prepared[l_idx])
    assert packer2._reuse_existing is True
    dir_path2, seg_paths2, _ = packer2.finalize()
    assert dir_path2 == dir_path
    assert seg_paths2 == seg_paths
