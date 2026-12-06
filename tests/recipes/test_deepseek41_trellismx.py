# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for unified DeepSeek V4.1 TrellisMX TP=1 / TP=2 resolution, merge, and recipe contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    _TRELLISMX_NON_MOE_BYTES,
    _inspect_trellismx_replacement,
)
from hyperflare_recipes.recipes.deepseek41.trellismx import (
    TRELLISMX_PREDICTOR_MODEL_TAG,
    decode_row_base_csf_plane,
    has_trellismx_p8_attachment,
    load_trellismx_layer_payload,
    merge_tp2_layer_to_tp1,
    resolve_trellismx_source,
    trellismx_predictor_model_tag,
)
from ignition.parameters import ParameterContext


def _encode_row_base_csf(plane: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = plane.contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    base = flat.min(dim=1).values.clamp(max=254).to(torch.uint8)
    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = ((bits.reshape(rows, -1, 8) << shifts).sum(dim=-1, dtype=torch.int16)).to(torch.uint8).contiguous()
    exc_idx = torch.nonzero((~in_range).reshape(-1), as_tuple=False).squeeze(-1).to(torch.int64)
    exc_val = flat.reshape(-1)[exc_idx].to(torch.uint8).contiguous()
    return base.contiguous(), bitplane, exc_val, exc_idx.to(torch.uint32).contiguous()


def _write_synthetic_sidecar_dir(
    root: Path,
    *,
    tp_size: int,
    num_layers: int = 2,
    experts: int = 4,
    hidden: int = 64,
    local_inter: int = 32,
    seed: int = 7,
) -> tuple[Path, dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]]:
    sub = root / f"trellismx_tp{tp_size}"
    sub.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    h_tiles, i_tiles = hidden // 16, local_inter // 16
    rates_list = ["k2", "p25", "k3", "k4"][:experts]
    rate_code = {"k2": 0, "p25": 1, "k3": 2, "k4": 3}
    tile_i16 = {"k2": 32, "p25": 40, "k3": 48, "k4": 64}
    rates_u8 = torch.tensor([rate_code[r] for r in rates_list], dtype=torch.uint8)
    slots_u16 = torch.zeros(experts, dtype=torch.uint16)
    counts = {r: 0 for r in rate_code}
    for e, r in enumerate(rates_list):
        slots_u16[e] = counts[r]
        counts[r] += 1

    raw_scales: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    for layer in range(num_layers):
        suh = torch.randn((hidden,), generator=gen).to(torch.float16)
        svh = torch.randn((hidden,), generator=gen).to(torch.float16)
        draws = torch.zeros((experts,), dtype=torch.uint8)
        per_rank_plain: list[dict[str, torch.Tensor]] = []
        for rank in range(tp_size):
            inter = torch.randn((experts, 3 * local_inter), generator=gen).to(torch.float16)
            s13 = torch.randint(120, 122, (experts, 2 * local_inter, hidden // 32), generator=gen, dtype=torch.uint8)
            s2 = torch.randint(121, 123, (experts, hidden, local_inter // 32), generator=gen, dtype=torch.uint8)
            s13.reshape(-1)[::13] = 134
            s2.reshape(-1)[::11] = 111
            b13, bp13, ex13, idx13 = _encode_row_base_csf(s13)
            b2, bp2, ex2, idx2 = _encode_row_base_csf(s2)
            tensors: dict[str, torch.Tensor] = {
                "gate_up_suh_fp16": suh,
                "down_svh_fp16": svh,
                "coupled_sign_draw_u8": draws,
                "expert_rate_u8": rates_u8,
                "expert_slot_u16": slots_u16,
                "intermediate_scales_fp16": inter,
                "w13_scale_csf_base": b13,
                "w13_scale_csf_bitplane": bp13,
                "w13_scale_csf_exceptions": ex13,
                "w13_scale_csf_exc_index": idx13,
                "w2_scale_csf_base": b2,
                "w2_scale_csf_bitplane": bp2,
                "w2_scale_csf_exceptions": ex2,
                "w2_scale_csf_exc_index": idx2,
            }
            for r, c in counts.items():
                if c == 0:
                    continue
                tensors[f"w13_trellis_{r}"] = torch.randint(
                    -32768, 32768, (2, c, h_tiles, i_tiles, tile_i16[r]), generator=gen, dtype=torch.int16,
                )
                tensors[f"w2_trellis_{r}"] = torch.randint(
                    -32768, 32768, (c, i_tiles, h_tiles, tile_i16[r]), generator=gen, dtype=torch.int16,
                )
            meta = {
                "schema": "trellismx-p8-coupled-per-expert-rank.v2",
                "layer": str(layer),
                "rank": str(rank),
                "tp_size": str(tp_size),
                "world_size": str(tp_size),
                "num_experts": str(experts),
                "hidden_size": str(hidden),
                "local_intermediate_size": str(local_inter),
                "rate_set": "k2,p25,k3,k4",
                "scale_storage": "csf",
                "csf_encoding": "ue8m0-row-base-offset1-u32-exceptions.v1",
                "weight_payload_bits": "1024",
            }
            save_file(tensors, str(sub / f"layer-{layer:03d}-rank-{rank}.safetensors"), metadata=meta)
            per_rank_plain.append({"s13": s13, "s2": s2, **tensors})
        if tp_size == 2:
            raw_scales[layer] = (per_rank_plain[0], per_rank_plain[1])
    return sub, raw_scales


def test_resolve_trellismx_source_world_size_gating_and_cardinality(tmp_path):
    assert resolve_trellismx_source(tmp_path, num_layers=2) is None
    assert trellismx_predictor_model_tag(None) == "deepseek41"

    _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=2)

    # Unsupported world sizes (TP=3/4/6) MUST return None even when trellismx_tp2/ exists.
    for ws in (3, 4, 6):
        assert resolve_trellismx_source(tmp_path, world_size=ws, num_layers=2) is None

    # TP=2 resolves directly without merge.
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=2)
    assert src_tp2 is not None
    assert src_tp2.source_tp_size == 2
    assert src_tp2.needs_tp2_to_tp1_merge is False
    assert src_tp2.total_sidecar_bytes > 0
    assert trellismx_predictor_model_tag(src_tp2) == TRELLISMX_PREDICTOR_MODEL_TAG

    # TP=1 seamlessly falls back to canonical trellismx_tp2/ with on-the-fly lossless merge.
    src_tp1_merged = resolve_trellismx_source(tmp_path, world_size=1, num_layers=2)
    assert src_tp1_merged is not None
    assert src_tp1_merged.source_tp_size == 2
    assert src_tp1_merged.needs_tp2_to_tp1_merge is True
    assert src_tp1_merged.manifest_sha256 == src_tp2.manifest_sha256

    # Native trellismx_tp1/ takes precedence when present for world_size=1.
    _write_synthetic_sidecar_dir(tmp_path, tp_size=1, num_layers=2, local_inter=64, seed=19)
    src_tp1_native = resolve_trellismx_source(tmp_path, world_size=1, num_layers=2)
    assert src_tp1_native is not None
    assert src_tp1_native.source_tp_size == 1
    assert src_tp1_native.needs_tp2_to_tp1_merge is False

    # Incomplete sidecar directory raises ValueError rather than silently failing later.
    (tmp_path / "trellismx_tp2" / "layer-001-rank-1.safetensors").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        resolve_trellismx_source(tmp_path, world_size=2, num_layers=2)


def test_merge_tp2_layer_to_tp1_is_bit_exact_and_validates_invariants(tmp_path):
    _, raw_scales = _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=2, experts=4, hidden=64, local_inter=32)
    src_tp1 = resolve_trellismx_source(tmp_path, world_size=1, num_layers=2)
    assert src_tp1 is not None and src_tp1.needs_tp2_to_tp1_merge is True

    for layer in range(2):
        merged, meta = load_trellismx_layer_payload(src_tp1, layer=layer, rank=0)
        r0, r1 = raw_scales[layer]
        assert meta["tp_size"] == "1"
        assert meta["world_size"] == "1"
        assert meta["rank"] == "0"
        assert meta["local_intermediate_size"] == "64"
        assert meta["scale_storage"] == "ue8m0"
        assert meta["weight_payload_bits"] == "2048"
        assert "csf_encoding" not in meta

        expected_inter = torch.cat(
            (r0["intermediate_scales_fp16"].reshape(4, 3, 32), r1["intermediate_scales_fp16"].reshape(4, 3, 32)),
            dim=2,
        ).reshape(4, 192)
        assert torch.equal(merged["intermediate_scales_fp16"], expected_inter)

        expected_s13 = torch.cat(
            (r0["s13"].reshape(4, 2, 32, 2), r1["s13"].reshape(4, 2, 32, 2)), dim=2
        ).reshape(4, 128, 2)
        expected_s2 = torch.cat((r0["s2"], r1["s2"]), dim=2)
        assert torch.equal(merged["w13_scale_ue8m0"], expected_s13)
        assert torch.equal(merged["w2_scale_ue8m0"], expected_s2)

        for rate in ("k2", "p25", "k3", "k4"):
            assert torch.equal(merged[f"w13_trellis_{rate}"], torch.cat((r0[f"w13_trellis_{rate}"], r1[f"w13_trellis_{rate}"]), dim=3))
            assert torch.equal(merged[f"w2_trellis_{rate}"], torch.cat((r0[f"w2_trellis_{rate}"], r1[f"w2_trellis_{rate}"]), dim=1))

    # Mismatched replicated tensor across ranks fails closed.
    r0, r1 = raw_scales[0]
    bad_r1 = dict(r1)
    bad_r1["gate_up_suh_fp16"] = r1["gate_up_suh_fp16"] + 1.0
    m0 = {"tp_size": "2", "rank": "0", "layer": "0", "num_experts": "4", "hidden_size": "64", "local_intermediate_size": "32"}
    m1 = {"tp_size": "2", "rank": "1", "layer": "0", "num_experts": "4", "hidden_size": "64", "local_intermediate_size": "32"}
    with pytest.raises(ValueError, match="replicated tensor"):
        merge_tp2_layer_to_tp1(r0, m0, bad_r1, m1, layer=0)

    # Direct decode_row_base_csf_plane round-trip check.
    plane = torch.randint(115, 130, (4, 16, 8), dtype=torch.uint8)
    b, bp, ex, idx = _encode_row_base_csf(plane)
    assert torch.equal(decode_row_base_csf_plane(b, bp, ex, idx, shape=(4, 16, 8)), plane)


def test_has_trellismx_p8_attachment_handles_missing_optional_module(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "b12x.moe.fused_moe.trellismx_p8":
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    assert has_trellismx_p8_attachment(object()) is False


def test_deepseek41_trellismx_planning_for_2p35bpw_and_3bpw_without_env_vars(tmp_path, monkeypatch):
    # Standard capability sets must stay intact (no TP=2 leak into row_shard_prefill / vocabulary_parallel).
    assert RECIPE.parameters.vocabulary_parallel_world_sizes == (4, 6)
    assert RECIPE.parameters.row_shard_prefill_world_sizes == (4,)

    # Simulate _inspect_trellismx_replacement for 2.35 bpw (~151 GiB) and 3.00 bpw (~193 GiB) checkpoints.
    base_ckpt = RECIPE.checkpoints[0]
    for sidecar_bytes in (151_200_000_000, 193_000_000_000):
        fake_src = SimpleNamespace(
            total_sidecar_bytes=sidecar_bytes,
            manifest_sha256="a" * 64,
            predictor_model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        )
        monkeypatch.setattr(
            "hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source",
            lambda _path, **kw: fake_src,
        )
        tmx_ckpt = _inspect_trellismx_replacement(tmp_path, base_ckpt)
        assert tmx_ckpt is not None
        assert tmx_ckpt.device_bytes == sidecar_bytes + _TRELLISMX_NON_MOE_BYTES
        assert tmx_ckpt.ranks[2].graph_bytes == 4 << 30

        # Resident TP=2 allowed for TrellisMX checkpoints without env vars; TP=1 requires --enable-offload.
        sm120_2 = (SimpleNamespace(capability=(12, 0)),) * 2
        ctx_res = ParameterContext(
            recipe=RECIPE, checkpoint=tmx_ckpt, root=RECIPE.parameters,
            defaults=RECIPE.parameters, gpus=sm120_2, world_size=2, command="export",
        )
        assert RECIPE.parameters.filter_world_sizes((1, 2, 3, 4, 6), ctx_res) == (2, 3, 4, 6)
        assert RECIPE.parameters.adjust_headroom_bytes(4 << 30, ctx_res) == 0

        # Offload-only subtracts exact sidecar_bytes / world_size (zero hardcoded 2.35 bpw constant!).
        off_only = replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True, offload_only=True),
        )
        for ws in (1, 2):
            ctx_off = ParameterContext(
                recipe=RECIPE, checkpoint=tmx_ckpt, root=off_only,
                defaults=RECIPE.parameters, gpus=sm120_2[:ws], world_size=ws, command="export",
            )
            assert ws in off_only.filter_world_sizes((1, 2, 3, 4, 6), ctx_off)
            assert off_only.adjust_headroom_bytes(4 << 30, ctx_off) == 4 << 30
            est = RECIPE.weights_bytes(tmx_ckpt, ws, off_only)
            expected = RECIPE.base_weights_bytes(tmx_ckpt, ws, off_only.speculation) - sidecar_bytes // ws
            assert est == expected

    # PreparationConfig admits TP=2 resident with trellismx_sidecar_sha256 and TP=1/TP=2 with offload,
    # and rejects TP=1/TP=2 plain without env vars.
    with pytest.raises(ValueError, match="DeepSeek V4.1 Flash preparation requires"):
        PreparationConfig(devices=(0, 1))
    with pytest.raises(ValueError, match="DeepSeek V4.1 Flash preparation requires"):
        PreparationConfig(devices=(0,))
    cfg_tp2_tmx = PreparationConfig(devices=(0, 1), trellismx_sidecar_sha256="b" * 64)
    assert cfg_tp2_tmx.devices == (0, 1)
    cfg_tp1_off = PreparationConfig(
        devices=(0,),
        parameters=replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
        ),
    )
    assert cfg_tp1_off.devices == (0,)


def test_deepseek_weight_loader_requires_layer_for_trellismx():
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    loader = object.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(text={"hidden_size": 5120, "moe_intermediate_size": 2304})
    loader.trellismx_source = SimpleNamespace(root_dir=Path("/tmp"))
    with pytest.raises(ValueError, match="requires layer index"):
        loader.load_experts([], (0, 1152), layer=None, draft=False)
