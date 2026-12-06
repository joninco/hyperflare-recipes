# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash unified TP=1 / TP=2 Hybrid TrellisMX P8 sidecar resolution and loading."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import torch
from safetensors import safe_open

from hyperflare_recipes.components.tiered_moe_offload import persist_p8_runtime_fields
from ignition.preparation.persistent import active_core_storage, persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

DS41_NUM_LAYERS = 40
TRELLISMX_PREDICTOR_MODEL_TAG = "deepseek41-trellismx-2.35bpw"
_ACCEPTED_CSF_ENCODINGS = frozenset({
    "ue8m0-row-base-offset1-u32-exceptions.v1",
    "ue8m0-row-base-offset1-u24-exceptions.v1",
})
_REPLICATED_TENSORS = (
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "coupled_sign_draw_u8",
    "expert_rate_u8",
    "expert_slot_u16",
)
_RATE_CODES = {"k2": 0, "p25": 1, "k3": 2, "k4": 3, "k5": 4}
_RATE_TILE_U32 = {"k2": 16, "p25": 20, "k3": 24, "k4": 32, "k5": 40}
_DEFAULT_RATE_ORDER = ("k2", "p25", "k3", "k4", "k5")


@dataclass(frozen=True)
class TrellisMxStridedField3D:
    """2D/3D strided scatter field matching Helios ``core.proto`` ``StridedField`` fields 1-8."""

    allocation: str
    destination_offset: int
    destination_stride: int
    source_offset: int
    nbytes: int
    inner_count: int = 1
    inner_source_stride: int = 0
    inner_destination_stride: int = 0


@dataclass(frozen=True)
class TrellisMxStridedInit3D:
    """One per-(shard, rate) strided initializer referencing a rate-grouped canonical LCM shard."""

    shard_index: int
    rate: str
    source_offset: int
    record_stride: int
    record_count: int
    fields: tuple[TrellisMxStridedField3D, ...]


@dataclass(frozen=True)
class TrellisMxSource:
    """Validated snapshot-local TrellisMX sidecar source for TP=1 or TP=2 serving."""

    root_dir: Path
    source_tp_size: int
    target_world_size: int | None
    total_sidecar_bytes: int
    manifest_sha256: str
    num_layers: int = DS41_NUM_LAYERS

    @property
    def needs_tp2_to_tp1_merge(self) -> bool:
        return self.target_world_size == 1 and self.source_tp_size == 2

    @property
    def predictor_model_tag(self) -> str:
        return TRELLISMX_PREDICTOR_MODEL_TAG


def trellismx_predictor_model_tag(source: TrellisMxSource | None) -> str:
    """Return the offload predictor model tag for a standard or TrellisMX DeepSeek V4.1 checkpoint."""
    return source.predictor_model_tag if source is not None else "deepseek41"


def has_trellismx_p8_attachment(experts: object) -> bool:
    """Return whether ``experts`` carries a TrellisMX P8 runtime attachment without requiring optional P8 modules."""
    try:
        from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    except ModuleNotFoundError:
        return False
    return trellismx_p8_attachment(experts) is not None


def _compute_manifest_sha256(sidecar_dir: Path, files: list[Path]) -> str:
    for cand in (sidecar_dir.parent / "manifest.json", sidecar_dir / "manifest.json"):
        if cand.is_file():
            return hashlib.sha256(cand.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.name}:{path.stat().st_size}\n".encode())
    return digest.hexdigest()


def resolve_trellismx_source(
    snapshot: str | Path | None = None,
    *,
    world_size: int | None = None,
    num_layers: int = DS41_NUM_LAYERS,
) -> TrellisMxSource | None:
    """Resolve and validate snapshot-local TrellisMX sidecars for ``world_size`` in ``(None, 1, 2)``.

    Returns ``None`` for standard MXFP4 checkpoints and for unsupported world sizes (e.g. TP=3/4/6)
    so non-TrellisMX tensor-parallel deployments on checkpoints carrying sidecar directories never
    mis-trigger TrellisMX loading.

    For ``world_size == 1``, prefers native ``trellismx_tp1/`` when present and seamlessly falls
    back to canonical ``trellismx_tp2/`` merged losslessly on the fly in memory.
    """
    if snapshot is None:
        return None
    if world_size is not None and world_size not in (1, 2):
        return None

    base = Path(snapshot).expanduser().resolve()
    if world_size == 1:
        candidates = (("trellismx_tp1", 1), ("trellismx_tp2", 2))
    elif world_size == 2:
        candidates = (("trellismx_tp2", 2),)
    else:
        candidates = (("trellismx_tp2", 2), ("trellismx_tp1", 1))

    for name, expected_src_tp in candidates:
        cand = base / name
        if not cand.is_dir():
            continue
        expected_files: list[Path] = []
        missing: list[str] = []
        for layer in range(num_layers):
            for rank in range(expected_src_tp):
                path = cand / f"layer-{layer:03d}-rank-{rank}.safetensors"
                if not path.is_file():
                    missing.append(path.name)
                else:
                    expected_files.append(path)
        if missing:
            sample = ", ".join(missing[:4])
            raise ValueError(
                f"TrellisMX sidecar directory {cand} is incomplete: missing {len(missing)} "
                f"expected file(s) (e.g. {sample})"
            )
        with safe_open(str(expected_files[0]), framework="pt", device="cpu") as fh:
            meta0 = dict(fh.metadata() or {})
        meta_tp = meta0.get("tp_size", meta0.get("world_size"))
        if meta_tp != str(expected_src_tp):
            raise ValueError(
                f"TrellisMX sidecar {expected_files[0]} declares tp_size={meta_tp!r}, "
                f"expected {expected_src_tp!r} for {name}"
            )
        total_bytes = sum(path.stat().st_size for path in expected_files)
        manifest_sha256 = _compute_manifest_sha256(cand, expected_files)
        return TrellisMxSource(
            root_dir=cand,
            source_tp_size=expected_src_tp,
            target_world_size=world_size,
            total_sidecar_bytes=total_bytes,
            manifest_sha256=manifest_sha256,
            num_layers=num_layers,
        )
    return None


def decode_row_base_csf_plane(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Losslessly expand a row-base 1-bit + exception CSF plane into uint8 UE8M0 scales."""
    rows = math.prod(shape[:-1])
    cols = shape[-1]
    packed_cols = (cols + 7) // 8
    rb = row_base.detach().cpu().contiguous()
    bp = bitplane.detach().cpu().contiguous()
    exc = exceptions.detach().cpu().contiguous()
    idx = exc_index.detach().cpu().contiguous()
    if rb.dtype != torch.uint8 or tuple(rb.shape) != (rows,):
        raise ValueError(f"row_base expected uint8 {(rows,)}, got {rb.dtype} {tuple(rb.shape)}")
    if bp.dtype != torch.uint8 or tuple(bp.shape) != (rows, packed_cols):
        raise ValueError(f"bitplane expected uint8 {(rows, packed_cols)}, got {bp.dtype} {tuple(bp.shape)}")
    shifts = torch.arange(8, dtype=torch.uint8)
    unpacked = ((bp[..., None] >> shifts) & 1).reshape(rows, -1)[:, :cols]
    out = (rb[:, None].to(torch.int16) + unpacked.to(torch.int16)).to(torch.uint8).contiguous()
    if exc.numel():
        flat_idx = idx.to(torch.int64)
        if int(flat_idx.min().item()) < 0 or int(flat_idx.max().item()) >= rows * cols:
            raise ValueError("row-base CSF exception index out of bounds")
        out.reshape(-1)[flat_idx] = exc
    return out.reshape(shape).contiguous()


def _expand_rank_scales(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, str],
    *,
    experts: int,
    hidden: int,
    local: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    w13_shape = (experts, 2 * local, hidden // 32)
    w2_shape = (experts, hidden, local // 32)
    if "w13_scale_ue8m0" in tensors and "w2_scale_ue8m0" in tensors:
        w13 = tensors["w13_scale_ue8m0"].detach().cpu().contiguous()
        w2 = tensors["w2_scale_ue8m0"].detach().cpu().contiguous()
    elif "w13_scale_csf_base" in tensors and "w2_scale_csf_base" in tensors:
        enc = meta.get("csf_encoding")
        if enc not in _ACCEPTED_CSF_ENCODINGS:
            raise ValueError(f"unsupported TrellisMX CSF scale encoding: {enc!r}")
        w13 = decode_row_base_csf_plane(
            tensors["w13_scale_csf_base"],
            tensors["w13_scale_csf_bitplane"],
            tensors["w13_scale_csf_exceptions"],
            tensors["w13_scale_csf_exc_index"],
            shape=w13_shape,
        )
        w2 = decode_row_base_csf_plane(
            tensors["w2_scale_csf_base"],
            tensors["w2_scale_csf_bitplane"],
            tensors["w2_scale_csf_exceptions"],
            tensors["w2_scale_csf_exc_index"],
            shape=w2_shape,
        )
    else:
        raise ValueError("TrellisMX TP=2 sidecar is missing UE8M0 or row-base CSF scale tensors")
    if w13.dtype != torch.uint8 or tuple(w13.shape) != w13_shape:
        raise ValueError(f"w13 scale mismatch: expected uint8 {w13_shape}, got {w13.dtype} {tuple(w13.shape)}")
    if w2.dtype != torch.uint8 or tuple(w2.shape) != w2_shape:
        raise ValueError(f"w2 scale mismatch: expected uint8 {w2_shape}, got {w2.dtype} {tuple(w2.shape)}")
    return w13, w2


def _slice_tp2_pair_along_dim(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    dim: int,
    start: int,
    end: int,
    split: int,
) -> torch.Tensor:
    """Extract contiguous range ``[start, end)`` across concatenated TP=2 halves ``(a, b)`` along ``dim``."""
    parts: list[torch.Tensor] = []
    if start < split:
        lo0 = start
        hi0 = min(end, split)
        if hi0 > lo0:
            parts.append(a.narrow(dim, lo0, hi0 - lo0))
    if end > split:
        lo1 = max(start, split) - split
        hi1 = end - split
        if hi1 > lo1:
            parts.append(b.narrow(dim, lo1, hi1 - lo1))
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=dim).contiguous()


def reshard_tp2_layer(
    tensors_0: Mapping[str, torch.Tensor],
    meta_0: Mapping[str, str],
    tensors_1: Mapping[str, torch.Tensor],
    meta_1: Mapping[str, str],
    *,
    target_world_size: int,
    target_rank: int,
    layer: int,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Losslessly reshard a canonical TP=2 ``(rank 0, rank 1)`` TrellisMX layer to any target ``(W, r)``.

    Supports every divisor ``W`` of ``global_intermediate = 2 * local2`` whose shard width
    ``local_target = global_intermediate // W`` is divisible by 32 (covering ``W in (1, 2, 3, 4, 6)``
    for DeepSeek-V4.1's ``I = 2304``). Emits ``scale_storage="ue8m0"`` matching ``b12x`` ``tp2_merge``.
    """
    if target_world_size <= 0 or not (0 <= target_rank < target_world_size):
        raise ValueError(
            f"invalid target TP geometry: target_world_size={target_world_size}, target_rank={target_rank}"
        )
    for label, meta, expected_rank in (("rank 0", meta_0, "0"), ("rank 1", meta_1, "1")):
        tp_val = meta.get("tp_size", meta.get("world_size"))
        if tp_val != "2":
            raise ValueError(f"TP=2 reshard requires tp_size='2' on {label}, got {tp_val!r}")
        if meta.get("rank") != expected_rank:
            raise ValueError(f"TP=2 reshard expected rank {expected_rank!r} on {label}, got {meta.get('rank')!r}")
        if meta.get("layer") != str(layer):
            raise ValueError(f"TP=2 reshard expected layer {layer!r} on {label}, got {meta.get('layer')!r}")

    experts = int(meta_0["num_experts"])
    hidden = int(meta_0["hidden_size"])
    local2 = int(meta_0["local_intermediate_size"])
    if (
        int(meta_1["num_experts"]) != experts
        or int(meta_1["hidden_size"]) != hidden
        or int(meta_1["local_intermediate_size"]) != local2
    ):
        raise ValueError(f"TP=2 reshard geometry mismatch across ranks at layer {layer}")

    global_inter = 2 * local2
    if global_inter % target_world_size != 0:
        raise ValueError(
            f"global_intermediate={global_inter} is not divisible by target_world_size={target_world_size}"
        )
    local_target = global_inter // target_world_size
    if local_target % 32 != 0:
        raise ValueError(
            f"target local_intermediate={local_target} must be divisible by 32 for UE8M0 & trellis tiles"
        )
    col_start = target_rank * local_target
    col_end = col_start + local_target

    out: dict[str, torch.Tensor] = {}
    for name in _REPLICATED_TENSORS:
        in0, in1 = name in tensors_0, name in tensors_1
        if in0 != in1:
            raise ValueError(f"TP=2 pair disagrees on presence of {name!r} at layer {layer}")
        if not in0:
            continue
        ta = tensors_0[name].detach().cpu().contiguous()
        tb = tensors_1[name].detach().cpu().contiguous()
        if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            raise ValueError(f"replicated tensor {name!r} differs across TP=2 ranks at layer {layer}")
        out[name] = ta

    inter0 = tensors_0["intermediate_scales_fp16"].detach().cpu().contiguous()
    inter1 = tensors_1["intermediate_scales_fp16"].detach().cpu().contiguous()
    if tuple(inter0.shape) != (experts, 3 * local2) or tuple(inter1.shape) != (experts, 3 * local2):
        raise ValueError(f"unexpected intermediate_scales_fp16 shape at layer {layer}: {inter0.shape} vs {inter1.shape}")
    out["intermediate_scales_fp16"] = (
        _slice_tp2_pair_along_dim(
            inter0.reshape(experts, 3, local2),
            inter1.reshape(experts, 3, local2),
            dim=2,
            start=col_start,
            end=col_end,
            split=local2,
        )
        .reshape(experts, 3 * local_target)
        .contiguous()
    )

    w13_s0, w2_s0 = _expand_rank_scales(tensors_0, meta_0, experts=experts, hidden=hidden, local=local2)
    w13_s1, w2_s1 = _expand_rank_scales(tensors_1, meta_1, experts=experts, hidden=hidden, local=local2)
    out["w13_scale_ue8m0"] = (
        _slice_tp2_pair_along_dim(
            w13_s0.reshape(experts, 2, local2, hidden // 32),
            w13_s1.reshape(experts, 2, local2, hidden // 32),
            dim=2,
            start=col_start,
            end=col_end,
            split=local2,
        )
        .reshape(experts, 2 * local_target, hidden // 32)
        .contiguous()
    )
    out["w2_scale_ue8m0"] = _slice_tp2_pair_along_dim(
        w2_s0,
        w2_s1,
        dim=2,
        start=col_start // 32,
        end=col_end // 32,
        split=local2 // 32,
    )

    rates_u8 = out["expert_rate_u8"]
    rate_set = [r.strip() for r in meta_0.get("rate_set", "k2,p25,k3,k4").split(",") if r.strip()]
    tile_start = col_start // 16
    tile_end = col_end // 16
    tile_split = local2 // 16
    for rate in rate_set:
        code = _RATE_CODES[rate]
        count = int((rates_u8 == code).sum().item())
        if count == 0:
            continue
        k13 = f"w13_trellis_{rate}"
        k2 = f"w2_trellis_{rate}"
        a13 = tensors_0[k13].detach().cpu().contiguous()
        b13 = tensors_1[k13].detach().cpu().contiguous()
        a2 = tensors_0[k2].detach().cpu().contiguous()
        b2 = tensors_1[k2].detach().cpu().contiguous()
        out[k13] = _slice_tp2_pair_along_dim(a13, b13, dim=3, start=tile_start, end=tile_end, split=tile_split)
        out[k2] = _slice_tp2_pair_along_dim(a2, b2, dim=1, start=tile_start, end=tile_end, split=tile_split)

    out_meta = {
        k: str(v)
        for k, v in meta_0.items()
        if not k.startswith("sha256_") and k != "csf_encoding"
    }
    out_meta["tp_size"] = str(target_world_size)
    out_meta["world_size"] = str(target_world_size)
    out_meta["rank"] = str(target_rank)
    out_meta["local_intermediate_size"] = str(local_target)
    out_meta["scale_storage"] = "ue8m0"
    if "weight_payload_bits" in meta_0:
        bits_rank2 = int(meta_0["weight_payload_bits"])
        total_bits = bits_rank2 * 2
        if total_bits % target_world_size == 0:
            out_meta["weight_payload_bits"] = str(total_bits // target_world_size)
    return out, out_meta


def merge_tp2_layer_to_tp1(
    tensors_0: Mapping[str, torch.Tensor],
    meta_0: Mapping[str, str],
    tensors_1: Mapping[str, torch.Tensor],
    meta_1: Mapping[str, str],
    *,
    layer: int,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Losslessly merge a TP=2 (rank 0, rank 1) TrellisMX sidecar pair into one TP=1 layer payload."""
    return reshard_tp2_layer(
        tensors_0,
        meta_0,
        tensors_1,
        meta_1,
        target_world_size=1,
        target_rank=0,
        layer=layer,
    )


def trellismx_lcm_atom_bytes(
    rate: str,
    *,
    hidden: int,
    global_intermediate: int,
    lcm_shards: int,
) -> tuple[int, int]:
    """Return ``(half_atom_bytes, atom_bytes)`` for one ``[gate, up, down]`` LCM canonical atom."""
    if rate not in _RATE_TILE_U32:
        raise ValueError(f"unsupported TrellisMX rate {rate!r}")
    if lcm_shards <= 0 or global_intermediate % lcm_shards != 0:
        raise ValueError(
            f"global_intermediate={global_intermediate} must be divisible by lcm_shards={lcm_shards}"
        )
    atom_inter = global_intermediate // lcm_shards
    if hidden % 16 != 0 or atom_inter % 16 != 0:
        raise ValueError(
            f"TrellisMX LCM atoms require 16-aligned tiles; got hidden={hidden}, atom_inter={atom_inter}"
        )
    tile_bytes = 4 * _RATE_TILE_U32[rate]
    half_atom_bytes = (hidden // 16) * (atom_inter // 16) * tile_bytes
    return half_atom_bytes, 3 * half_atom_bytes


def pack_trellismx_lcm_atoms(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, str],
    *,
    lcm_shards: int,
    align_bytes: int = 4096,
) -> tuple[dict[int, torch.Tensor], dict[str, tuple[int, int, int]]]:
    """Slice one TP-rank (or TP=1 full) TrellisMX layer into canonical rate-grouped LCM shard slabs.

    Each returned shard ``s`` (for the ``C = lcm_shards // src_tp`` canonical shards owned by ``rank``)
    is a flat contiguous ``uint8`` tensor grouped contiguously by rate in ``meta["rate_set"]`` order.
    Within each rate group, expert slot ``j`` stores ``[gate_atom | up_atom | down_atom]`` with
    exact ``align_bytes`` (4 KiB) alignment and zero padding.

    Returns ``(shard_bytes, rate_layout)`` where ``rate_layout[rate] = (source_offset, atom_bytes, count)``.
    """
    src_tp = int(meta.get("tp_size", meta.get("world_size", "1")))
    src_rank = int(meta.get("rank", "0"))
    hidden = int(meta["hidden_size"])
    local_inter = int(meta["local_intermediate_size"])
    global_inter = local_inter * src_tp
    if lcm_shards <= 0 or lcm_shards % src_tp != 0:
        raise ValueError(f"lcm_shards={lcm_shards} must be a positive multiple of source tp_size={src_tp}")
    if not (0 <= src_rank < src_tp):
        raise ValueError(f"source rank={src_rank} out of range for source tp_size={src_tp}")

    chunks_per_rank = lcm_shards // src_tp
    atom_inter = global_inter // lcm_shards
    atom_tiles = atom_inter // 16
    rates_u8 = tensors["expert_rate_u8"].detach().cpu().contiguous()
    rate_set = [r.strip() for r in meta.get("rate_set", "k2,p25,k3,k4").split(",") if r.strip()]

    shard_ids = [src_rank * chunks_per_rank + c for c in range(chunks_per_rank)]
    shard_parts: dict[int, list[torch.Tensor]] = {sid: [] for sid in shard_ids}
    rate_layout: dict[str, tuple[int, int, int]] = {}
    running_offset = 0

    for rate in rate_set:
        code = _RATE_CODES[rate]
        count = int((rates_u8 == code).sum().item())
        if count == 0:
            continue
        half_atom_bytes, atom_bytes = trellismx_lcm_atom_bytes(
            rate,
            hidden=hidden,
            global_intermediate=global_inter,
            lcm_shards=lcm_shards,
        )
        if align_bytes > 0 and (atom_bytes % align_bytes) != 0:
            raise ValueError(
                f"TrellisMX LCM atom for rate={rate!r} (M={lcm_shards}) is {atom_bytes} B, "
                f"not aligned to {align_bytes} B"
            )
        w13 = tensors[f"w13_trellis_{rate}"].detach().cpu().contiguous()
        w2 = tensors[f"w2_trellis_{rate}"].detach().cpu().contiguous()
        tile_i16 = 2 * _RATE_TILE_U32[rate]
        expected_w13 = (2, count, hidden // 16, local_inter // 16, tile_i16)
        expected_w2 = (count, local_inter // 16, hidden // 16, tile_i16)
        if tuple(w13.shape) != expected_w13:
            raise ValueError(f"w13_trellis_{rate} expected {expected_w13}, got {tuple(w13.shape)}")
        if tuple(w2.shape) != expected_w2:
            raise ValueError(f"w2_trellis_{rate} expected {expected_w2}, got {tuple(w2.shape)}")

        rate_layout[rate] = (running_offset, atom_bytes, count)
        running_offset += count * atom_bytes

        for c, sid in enumerate(shard_ids):
            t0 = c * atom_tiles
            gate_c = w13[0, :, :, t0 : t0 + atom_tiles, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            up_c = w13[1, :, :, t0 : t0 + atom_tiles, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            down_c = w2[:, t0 : t0 + atom_tiles, :, :].contiguous().view(torch.uint8).reshape(count, half_atom_bytes)
            packed = torch.cat((gate_c, up_c, down_c), dim=1).reshape(-1).contiguous()
            shard_parts[sid].append(packed)

    shard_bytes = {
        sid: (torch.cat(parts, dim=0).contiguous() if parts else torch.empty((0,), dtype=torch.uint8))
        for sid, parts in shard_parts.items()
    }
    return shard_bytes, rate_layout


def build_trellismx_lcm_strided_initializers(
    *,
    hidden: int,
    global_intermediate: int,
    world_size: int,
    rank: int,
    lcm_shards: int,
    rate_counts: Mapping[str, int],
    rate_source_offsets: Mapping[str, int],
    rate_order: tuple[str, ...] = _DEFAULT_RATE_ORDER,
    w13_alloc: str = "w13_stream",
    w2_alloc: str = "w2_stream",
) -> tuple[TrellisMxStridedInit3D, ...]:
    """Build exact 2D/3D ``StridedInitializer`` descriptors reassembling resident P8 streams from LCM atoms.

    - ``w2_stream`` uses pure 2D strided scatters (``inner_count=1``) because TP sharding is outer along ``I``.
    - ``w13_stream`` uses pure 2D when ``C == 1`` and 3D strided scatters (``inner_count = hidden // 16``)
      when ``C = lcm_shards // world_size > 1`` so ``cuMemcpy2DAsync_v2`` interleaves ``N_tiles`` directly
      into the exact final P8 execution layout with zero startup repack kernel.
    """
    if world_size <= 0 or not (0 <= rank < world_size):
        raise ValueError(f"invalid (world_size={world_size}, rank={rank})")
    if lcm_shards <= 0 or lcm_shards % world_size != 0:
        raise ValueError(f"lcm_shards={lcm_shards} must be divisible by world_size={world_size}")

    chunks_per_rank = lcm_shards // world_size
    atom_inter = global_intermediate // lcm_shards
    k_tiles = hidden // 16
    atom_n_tiles = atom_inter // 16

    w13_cursor = 0
    w2_cursor = 0
    specs: list[TrellisMxStridedInit3D] = []

    for rate in rate_order:
        count = int(rate_counts.get(rate, 0))
        if count <= 0:
            continue
        half_atom_bytes, atom_bytes = trellismx_lcm_atom_bytes(
            rate,
            hidden=hidden,
            global_intermediate=global_intermediate,
            lcm_shards=lcm_shards,
        )
        tile_bytes = 4 * _RATE_TILE_U32[rate]
        row_bytes = atom_n_tiles * tile_bytes
        half_local_bytes = chunks_per_rank * half_atom_bytes
        gate_base = w13_cursor
        up_base = w13_cursor + count * half_local_bytes
        w2_base = w2_cursor
        src_offset = int(rate_source_offsets[rate])

        for c in range(chunks_per_rank):
            sid = rank * chunks_per_rank + c
            if chunks_per_rank == 1:
                gate_field = TrellisMxStridedField3D(
                    allocation=w13_alloc,
                    destination_offset=gate_base,
                    destination_stride=half_local_bytes,
                    source_offset=0,
                    nbytes=half_atom_bytes,
                )
                up_field = TrellisMxStridedField3D(
                    allocation=w13_alloc,
                    destination_offset=up_base,
                    destination_stride=half_local_bytes,
                    source_offset=half_atom_bytes,
                    nbytes=half_atom_bytes,
                )
            else:
                gate_field = TrellisMxStridedField3D(
                    allocation=w13_alloc,
                    destination_offset=gate_base + c * row_bytes,
                    destination_stride=half_local_bytes,
                    source_offset=0,
                    nbytes=row_bytes,
                    inner_count=k_tiles,
                    inner_source_stride=row_bytes,
                    inner_destination_stride=chunks_per_rank * row_bytes,
                )
                up_field = TrellisMxStridedField3D(
                    allocation=w13_alloc,
                    destination_offset=up_base + c * row_bytes,
                    destination_stride=half_local_bytes,
                    source_offset=half_atom_bytes,
                    nbytes=row_bytes,
                    inner_count=k_tiles,
                    inner_source_stride=row_bytes,
                    inner_destination_stride=chunks_per_rank * row_bytes,
                )
            down_field = TrellisMxStridedField3D(
                allocation=w2_alloc,
                destination_offset=w2_base + c * half_atom_bytes,
                destination_stride=half_local_bytes,
                source_offset=2 * half_atom_bytes,
                nbytes=half_atom_bytes,
            )
            specs.append(
                TrellisMxStridedInit3D(
                    shard_index=sid,
                    rate=rate,
                    source_offset=src_offset,
                    record_stride=atom_bytes,
                    record_count=count,
                    fields=(gate_field, up_field, down_field),
                )
            )

        w13_cursor += 2 * count * half_local_bytes
        w2_cursor += count * half_local_bytes

    return tuple(specs)


def load_trellismx_layer_payload(
    source: TrellisMxSource,
    *,
    layer: int,
    rank: int,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read one layer's CPU TrellisMX sidecar payload, merging TP=2 ranks losslessly when targeting TP=1."""
    if source.needs_tp2_to_tp1_merge:
        if rank != 0:
            raise ValueError(f"TP=2->TP=1 on-the-fly merge only supports rank 0, got {rank}")
        p0 = source.root_dir / f"layer-{layer:03d}-rank-0.safetensors"
        p1 = source.root_dir / f"layer-{layer:03d}-rank-1.safetensors"
        with safe_open(str(p0), framework="pt", device="cpu") as f0:
            meta0 = dict(f0.metadata() or {})
            t0 = {k: f0.get_tensor(k) for k in f0.keys()}
        with safe_open(str(p1), framework="pt", device="cpu") as f1:
            meta1 = dict(f1.metadata() or {})
            t1 = {k: f1.get_tensor(k) for k in f1.keys()}
        return merge_tp2_layer_to_tp1(t0, meta0, t1, meta1, layer=layer)

    sidecar_path = source.root_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing DS41 TrellisMX sidecar: {sidecar_path}")
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as fh:
        metadata = dict(fh.metadata() or {})
        cpu_tensors = {k: fh.get_tensor(k) for k in fh.keys()}
    return cpu_tensors, metadata


def make_trellismx_layer_loader(
    source: TrellisMxSource,
    *,
    rank: int,
) -> Callable[[int], tuple[dict[str, torch.Tensor], dict[str, str]]]:
    """Return a per-layer CPU payload loader suitable for ``TieredExpertExtentPacker.ingest_trellismx_layer``."""
    return lambda layer: load_trellismx_layer_payload(source, layer=layer, rank=rank)


def ds41_inline_csf_options():
    from b12x.moe._shared.p8.options import GLM53_PER_EXPERT_SERVING_OPTIONS

    return dataclasses.replace(
        GLM53_PER_EXPERT_SERVING_OPTIONS,
        csf_inline_scales=True,
    )


def _persist_tiny_prepared_fields(prepared):
    """Move any remaining tiny non-P8 tensors (gate_suh, up_suh, down_svh, alphas) into persistent arena."""
    from b12x.moe.fused_moe.trellismx_p8 import _record, _with_record

    rec = _record(prepared)
    rec_updates = {}
    for attr in ("gate_suh", "up_suh", "down_svh"):
        t = getattr(rec, attr, None)
        if isinstance(t, torch.Tensor) and t.is_cuda:
            pt = persistent_copy(t)
            record_numeric_tensor(pt)
            rec_updates[attr] = pt
    if rec_updates:
        prepared = _with_record(prepared, dataclasses.replace(rec, **rec_updates))

    impl = prepared._impl
    impl_updates = {}
    for f in dataclasses.fields(impl):
        if f.name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale", "representation"):
            continue
        val = getattr(impl, f.name)
        if isinstance(val, torch.Tensor) and val.is_cuda:
            pt = persistent_copy(val)
            record_numeric_tensor(pt)
            impl_updates[f.name] = pt
    if impl_updates:
        prepared = dataclasses.replace(prepared, _impl=dataclasses.replace(impl, **impl_updates))
    return prepared


def load_ds41_trellis_experts(
    source: TrellisMxSource,
    *,
    layer: int,
    rank: int,
    world_size: int,
    hidden_size: int,
    global_intermediate_size: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float,
    device: torch.device,
):
    """Load one DS41 layer's Hybrid TrellisMX inline-CSF P8 experts into CoreStorage."""
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import (
        P8NativeTPMoE,
        P8TensorSource,
        in_tree_p8_backend,
    )

    if world_size not in (1, 2):
        raise ValueError(f"DS41 TrellisMX sidecars require world_size in (1, 2), got {world_size}")
    local_inter = global_intermediate_size // world_size
    cpu_tensors, metadata = load_trellismx_layer_payload(source, layer=layer, rank=rank)

    storage = active_core_storage()

    def _layer_pool():
        if storage is not None and not storage._retention_scope:
            return storage.transient()
        return contextlib.nullcontext()

    # Phase 1: Construct P8NativeTPMoE in an isolated per-layer transient pool, persist all fields
    # (including w13_stream/w2_stream) into CoreStorage, then release the transient pool immediately.
    with _layer_pool():
        runtime = P8NativeTPMoE(
            P8TensorSource(cpu_tensors, metadata),
            layer=layer,
            tp_rank=rank,
            world_size=world_size,
            device=device,
            topk=top_k,
            hidden=hidden_size,
            intermediate=local_inter,
            swiglu_limit=float(swiglu_limit),
            options=ds41_inline_csf_options(),
        )
        persist_p8_runtime_fields(runtime, include_streams=True)
        runtime.sidecar_manifest_sha256 = source.manifest_sha256

    # Phase 2: Build temporary PreparedExperts bundle in a second isolated transient pool, persist
    # its tiny metadata vectors (~30 KiB), attach runtime (adopting persistent runtime buffers),
    # drop temporary expanded scales, and release the transient pool immediately.
    with _layer_pool():
        dev_payload = {k: v.to(device=device) for k, v in cpu_tensors.items()}
        del cpu_tensors
        prepared = prepare_trellismx_experts(
            dev_payload,
            metadata,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=local_inter,
            top_k=top_k,
            device=device,
            global_intermediate_size=global_intermediate_size,
            verify_sha256=False,
        )
        del dev_payload
        prepared = _persist_tiny_prepared_fields(prepared)
        attached = attach_trellismx_p8_runtime(prepared, runtime, backend=in_tree_p8_backend())
        del prepared
        gc.collect()

    return attached
