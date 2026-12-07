# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Predictor checkpoint schema, configuration, slab layout, and external extent packer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from typing import TYPE_CHECKING, Any, ClassVar
import uuid

import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.tiered_moe.ops import temporary_expert_loading
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

ALIGN_4K = 4096
DEFAULT_RING_CAPACITY = 1024
DEFAULT_COMPLETION_SLOTS = 8192
SEGMENT_TARGET_BYTES = 4 << 30  # ~4 GiB per 4 KiB-aligned external extent shard
SCALES_CACHE_VERSION = 2
CANONICAL_SEGMENT_MAX_BYTES = 2 << 30  # 2 GiB whole-record cap for canonical atom and SFB segments
MAX_CANONICAL_ATOMS_PER_EXPERT = 254  # n_cmds = atoms_per_expert + 1 <= 255 fits in uint8_t
CANONICAL_ATOM_FORMAT = "canonical_mxfp4_atom_v2"
CANONICAL_SFB_FORMAT = "canonical_mxfp4_sfb_v2"
CANONICAL_DIR_FORMAT = "canonical_mxfp4_v2"

DEFAULT_PREDICTOR_REPOSITORY = "local-inference-lab/hyperflare-offload-predictors"
DEFAULT_PREDICTOR_REVISION = "1ce9d152dbce94db317fa7314e11530b0d27520d"
DEFAULT_PREDICTOR_MODELS: frozenset[str] = frozenset({"glm53", "qwen38", "deepseek41"})

MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128
SHADOW_ATTN_DIM = 256

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in", "shared.e_up",
    "shared.gru_ns", "shared.gru_nu",
    "shared.gru_gz_w", "shared.gru_gz_b",
    "shared.gru_gr_w", "shared.gru_gr_b",
    "shared.gru_gc_w", "shared.gru_gc_b",
    "shared.da_nw", "shared.da_qw", "shared.da_kvw", "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)
SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a", "lora_b", "p_in_b", "e_emb", "film_g", "film_b", "q_dma_w", "q_dma_b",
)
SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g", "nv_film_b", "q_nvme_w", "q_nvme_b",
)
SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
SHADOW_LAYER_QUANT_KEYS: frozenset[str] = frozenset({"lora_a", "lora_b", "e_emb", "q_dma_w", "q_nvme_w"})
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")

ROUTER_SCORE_MODES: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _write_bytes_atomic(path, json.dumps(payload, indent=2).encode("utf-8"))


def _save_torch_atomic(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        digest = _file_sha256(tmp)
        tmp.replace(path)
        return digest
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _safe_rel_subdir(parent: Path, name: Any) -> Path | None:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    return parent / name


def _has_trustworthy_checkpoint_key(checkpoint_key: str | None) -> bool:
    return isinstance(checkpoint_key, str) and bool(checkpoint_key) and not checkpoint_key.startswith("hdr:")


def _validate_n64_geometry(size_n: int, group_rows: int, q_cols: int, *, label: str = "N64 W4A8") -> None:
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"{label}: size_n must be a positive integer, got {size_n!r}")
    if type(group_rows) is not int or group_rows <= 0:
        raise ValueError(f"{label}: group_rows must be a positive integer, got {group_rows!r}")
    if type(q_cols) is not int or q_cols <= 0:
        raise ValueError(f"{label}: q_cols must be a positive integer, got {q_cols!r}")
    if size_n % group_rows != 0:
        raise ValueError(f"{label}: size_n ({size_n}) must be divisible by group_rows ({group_rows})")
    if group_rows % 32 != 0:
        raise ValueError(f"{label}: group_rows ({group_rows}) must be a multiple of 32")
    if q_cols % 4 != 0:
        raise ValueError(f"{label}: q_cols ({q_cols}, K={q_cols * 8}) must be a multiple of 4 (K % 32 == 0)")


@lru_cache(maxsize=32)
def _w4a8_n64_perm_indices(size_n: int, group_rows: int, q_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(forward_src_idx, inverse_dst_idx)`` int64 permutations for b12x N64 W4A8 repack.

    ``forward_src_idx[dst_word] = logical_word`` matches b12x ``_qweight_to_w4a8_n64_kernel`` with
    ``row_rotation = 0``; ``inverse_dst_idx[logical_word] = dst_word`` recovers exact logical order.
    """
    _validate_n64_geometry(size_n, group_rows, q_cols)
    expert_words = size_n * q_cols
    local = torch.arange(expert_words, dtype=torch.int64)
    group_words = group_rows * q_cols
    group = local // group_words
    group_local = local - group * group_words

    full_n_tiles = group_rows // 128
    full_n_words = full_n_tiles * 128 * q_cols
    if group_rows % 128:
        n_tail = group_local >= full_n_words
        nt = torch.where(n_tail, full_n_tiles, group_local // (128 * q_cols))
        n_rows = torch.where(n_tail, group_rows % 128, 128)
        within_n = torch.where(
            n_tail,
            group_local - full_n_words,
            group_local - nt * 128 * q_cols,
        )
    else:
        nt = group_local // (128 * q_cols)
        n_rows = torch.full_like(local, 128)
        within_n = group_local - nt * 128 * q_cols

    full_k_tiles = q_cols // 16
    full_k_words = full_k_tiles * n_rows * 16
    if q_cols % 16:
        k_tail = within_n >= full_k_words
        kt = torch.where(k_tail, full_k_tiles, within_n // (n_rows * 16))
        within_kt = torch.where(
            k_tail,
            within_n - full_k_words,
            within_n - kt * n_rows * 16,
        )
    else:
        kt = within_n // (n_rows * 16)
        within_kt = within_n - kt * n_rows * 16

    n32_count = n_rows // 32
    k32 = within_kt // (n32_count * 128)
    within_k32 = within_kt - k32 * n32_count * 128
    n32 = within_k32 // 128
    inner = within_k32 - n32 * 128
    n8 = inner & 3
    combined = inner >> 2
    cgrp = combined & 3
    r8 = combined >> 2
    row = group * group_rows + nt * 128 + n32 * 32 + n8 * 8 + r8
    col = kt * 16 + k32 * 4 + cgrp
    fwd_idx = row * q_cols + col
    inv_idx = torch.empty_like(fwd_idx)
    inv_idx[fwd_idx] = local
    return fwd_idx, inv_idx


def repack_w4a8_weight(
    logical: torch.Tensor,
    *,
    size_n: int,
    size_k: int,
    n64_repack: bool,
    group_rows: int | None = None,
) -> torch.Tensor:
    """Repack logical MXFP4 ``[E, size_n, size_k // 2]`` uint8 into b12x W4A8 int32 storage."""
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"size_n must be a positive integer, got {size_n!r}")
    if type(size_k) is not int or size_k <= 0 or size_k % 8 != 0:
        raise ValueError(f"size_k must be a positive multiple of 8, got {size_k!r}")
    if logical.ndim != 3 or logical.dtype != torch.uint8 or tuple(logical.shape[1:]) != (size_n, size_k // 2):
        raise ValueError(
            f"logical MXFP4 weight must be uint8 [E, {size_n}, {size_k // 2}], "
            f"got {logical.dtype} {tuple(logical.shape)}"
        )
    E = int(logical.shape[0])
    q_cols = size_k // 8
    src_i32 = logical.contiguous().view(torch.int32).reshape(E, size_n, q_cols)
    if n64_repack:
        g_rows = size_n if group_rows is None else int(group_rows)
        _validate_n64_geometry(size_n, g_rows, q_cols, label="repack_w4a8_weight")
        fwd_idx, _ = _w4a8_n64_perm_indices(size_n, g_rows, q_cols)
        if fwd_idx.device != src_i32.device:
            fwd_idx = fwd_idx.to(device=src_i32.device)
        return src_i32.reshape(E, size_n * q_cols).index_select(1, fwd_idx).contiguous()

    nt = -(-size_n // 256)
    kt = -(-size_k // 128)
    padded_n = nt * 256
    padded_k_words = kt * 16
    if padded_n == size_n and padded_k_words == q_cols:
        padded = src_i32
    elif group_rows is not None and padded_n != size_n:
        half_rows = int(group_rows)
        if half_rows <= 0 or size_n != 2 * half_rows:
            raise ValueError(f"gated RP tail requires size_n == 2 * group_rows, got {size_n} vs {half_rows}")
        half_pad = -(-half_rows // 128) * 128
        padded = torch.zeros((E, padded_n, padded_k_words), dtype=torch.int32, device=src_i32.device)
        padded[:, :half_rows, :q_cols].copy_(src_i32[:, :half_rows, :])
        padded[:, half_pad : half_pad + half_rows, :q_cols].copy_(src_i32[:, half_rows : 2 * half_rows, :])
    else:
        padded = torch.zeros((E, padded_n, padded_k_words), dtype=torch.int32, device=src_i32.device)
        padded[:, :size_n, :q_cols].copy_(src_i32)
    return (
        padded.reshape(E, nt, 8, 4, 8, kt, 4, 4)
        .permute(0, 1, 5, 6, 2, 4, 7, 3)
        .contiguous()
        .reshape(E, nt, kt, 4, 8, 32, 4)
    )


def unrepack_w4a8_weight(
    repacked: torch.Tensor,
    *,
    size_n: int,
    size_k: int,
    n64_repack: bool,
    group_rows: int | None = None,
) -> torch.Tensor:
    """Invert b12x W4A8 repacked int32 storage back to logical ``[E, size_n, size_k // 2]`` uint8."""
    if type(size_n) is not int or size_n <= 0:
        raise ValueError(f"size_n must be a positive integer, got {size_n!r}")
    if type(size_k) is not int or size_k <= 0 or size_k % 8 != 0:
        raise ValueError(f"size_k must be a positive multiple of 8, got {size_k!r}")
    if repacked.ndim < 2:
        raise ValueError(f"repacked W4A8 weight must have at least 2 dims, got {tuple(repacked.shape)}")
    E = int(repacked.shape[0])
    q_cols = size_k // 8
    dst_i32 = repacked.contiguous().view(torch.int32)
    if n64_repack:
        g_rows = size_n if group_rows is None else int(group_rows)
        _validate_n64_geometry(size_n, g_rows, q_cols, label="unrepack_w4a8_weight")
        expected_words = E * size_n * q_cols
        if dst_i32.numel() != expected_words:
            raise ValueError(
                f"N64 repacked weight word count {dst_i32.numel()} != expected {expected_words}"
            )
        _, inv_idx = _w4a8_n64_perm_indices(size_n, g_rows, q_cols)
        if inv_idx.device != dst_i32.device:
            inv_idx = inv_idx.to(device=dst_i32.device)
        logical_i32 = dst_i32.reshape(E, size_n * q_cols).index_select(1, inv_idx).contiguous()
        return logical_i32.view(torch.uint8).reshape(E, size_n, size_k // 2)

    nt = -(-size_n // 256)
    kt = -(-size_k // 128)
    expected_words = E * nt * kt * 4096
    if dst_i32.numel() != expected_words:
        raise ValueError(
            f"W4A8 RP repacked weight word count {dst_i32.numel()} != expected {expected_words}"
        )
    logical_i32 = (
        dst_i32.reshape(E, nt, kt, 4, 8, 8, 4, 4)
        .permute(0, 1, 4, 7, 5, 2, 3, 6)
        .contiguous()
        .reshape(E, nt * 256, kt * 16)
    )
    if group_rows is not None and nt * 256 != size_n:
        half_rows = int(group_rows)
        half_pad = -(-half_rows // 128) * 128
        logical_i32 = torch.cat(
            (logical_i32[:, :half_rows, :q_cols], logical_i32[:, half_pad : half_pad + half_rows, :q_cols]),
            dim=1,
        ).contiguous()
    else:
        logical_i32 = logical_i32[:, :size_n, :q_cols].contiguous()
    return logical_i32.view(torch.uint8).reshape(E, size_n, size_k // 2)


def unrepack_w4a8_to_logical(
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    n64_repack: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover canonical logical ``(w3_up, w1_gate, w2_down)`` uint8 tensors from b12x W4A8 storage."""
    w13_u8 = unrepack_w4a8_weight(
        w13_rp,
        size_n=2 * intermediate_size,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=intermediate_size,
    )
    w2_u8 = unrepack_w4a8_weight(
        w2_rp,
        size_n=hidden_size,
        size_k=intermediate_size,
        n64_repack=n64_repack,
        group_rows=hidden_size,
    )
    return (
        w13_u8[:, :intermediate_size, :].contiguous(),
        w13_u8[:, intermediate_size:, :].contiguous(),
        w2_u8.contiguous(),
    )


def _is_w4a8_mxfp4_layer(impl: Any) -> bool:
    """Return True when ``impl`` holds b12x MXFP4 ``w4a8_mx`` (``fp4_e8m0_k32``, ``w13``) repacked experts."""
    rep = getattr(impl, "representation", None)
    if rep is None:
        return False
    rep_val = getattr(rep, "value", None)
    if rep_val is None:
        return False
    quant_mode = str(getattr(rep, "quant_mode", "")).lower()
    source_fmt = str(
        getattr(rep_val, "source_format", getattr(getattr(impl, "plan", None), "source_format", ""))
    ).lower()
    w13_layout = str(getattr(getattr(impl, "plan", None), "w13_layout", "w13")).lower()
    return (
        quant_mode == "w4a8_mx"
        and source_fmt == "fp4_e8m0_k32"
        and w13_layout == "w13"
        and all(
            isinstance(getattr(rep_val, attr, None), torch.Tensor)
            for attr in ("w13_rp", "w2_rp", "w13_sfb", "w2_sfb")
        )
    )


def _segment_slices_for_layer(
    layer_idx: int,
    num_experts: int,
    recs_per_seg: int,
) -> list[tuple[int, int, int, int]]:
    """Split layer ``layer_idx`` records into ``(seg_idx, rec_in_seg, e_start, count)`` slices."""
    out: list[tuple[int, int, int, int]] = []
    e = 0
    while e < num_experts:
        global_rec = layer_idx * num_experts + e
        seg_idx = global_rec // recs_per_seg
        rec_in_seg = global_rec % recs_per_seg
        take = min(num_experts - e, recs_per_seg - rec_in_seg)
        out.append((seg_idx, rec_in_seg, e, take))
        e += take
    return out


@dataclass
class _SegmentWriterState:
    staging_dir: Path | None = None
    seg_idx: int = -1
    recs_in_seg: int = 0
    total_recs: int = 0
    file: Any = None
    _hasher: Any = None
    segment_paths: list[Path] = field(default_factory=list)
    segment_digests: list[str] = field(default_factory=list)

    def _finish_current_segment(self) -> None:
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.file.close()
            self.file = None
            assert self._hasher is not None
            self.segment_digests.append(self._hasher.hexdigest())
            self._hasher = None

    def write_records(
        self,
        packed_u8: torch.Tensor,
        *,
        recs_per_seg: int,
        seg_name_fn: Callable[[int], str],
    ) -> None:
        assert self.staging_dir is not None
        mv = memoryview(packed_u8.contiguous().numpy())
        total = int(packed_u8.shape[0])
        written = 0
        while written < total:
            if self.file is None or self.recs_in_seg >= recs_per_seg:
                self._finish_current_segment()
                self.seg_idx += 1
                self.staging_dir.mkdir(parents=True, exist_ok=True)
                seg_path = self.staging_dir / seg_name_fn(self.seg_idx)
                self.file = seg_path.open("wb")
                self._hasher = hashlib.sha256()
                self.segment_paths.append(seg_path)
                self.recs_in_seg = 0
            take = min(total - written, recs_per_seg - self.recs_in_seg)
            chunk = mv[written : written + take]
            self.file.write(chunk)
            assert self._hasher is not None
            self._hasher.update(chunk)
            self.recs_in_seg += take
            self.total_recs += take
            written += take

    def close(self) -> None:
        self._finish_current_segment()

    def cleanup(self) -> None:
        if self.file is not None:
            try:
                self.file.close()
            finally:
                self.file = None
                self._hasher = None
        if self.staging_dir is not None and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)


def parse_hf_weights_uri(spec: str) -> tuple[str, str, str | None] | None:
    """Parse ``hf://<owner>/<repo>/<filename>[@<revision>]`` into ``(repo_id, filename, revision)``.

    Returns ``None`` for ordinary filesystem paths that do not start with ``hf://``.
    """
    if not spec.startswith("hf://"):
        return None
    rest = spec[len("hf://"):]
    revision: str | None = None
    if "@" in rest:
        rest, rev = rest.rsplit("@", 1)
        if not rev:
            raise ValueError(f"empty revision in Hugging Face predictor URI {spec!r}")
        revision = rev
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"Hugging Face predictor URI {spec!r} must have the form "
            "'hf://<owner>/<repo>/<filename>[@<revision>]'"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


def resolve_predictor_weights(
    predictor_mode: str,
    predictor_weights: str | Path | None,
    *,
    model_tag: str | None = None,
    hub_cache: Path | str | None = None,
) -> Path | None:
    """Resolve local or Hugging Face predictor weights into a local safetensors path.

    - Explicit local paths are returned as-is without network access.
    - Explicit ``hf://<owner>/<repo>/<filename>[@<revision>]`` URIs download the named
      file into ``hub_cache``.
    - When ``predictor_weights`` is omitted and ``predictor_mode == "learned"``, fetches
      ``{model_tag}/model.safetensors`` from :data:`DEFAULT_PREDICTOR_REPOSITORY` at
      :data:`DEFAULT_PREDICTOR_REVISION`.
    - When ``predictor_weights`` is omitted and ``predictor_mode`` is ``"direct"`` or
      ``"none"``, returns ``None`` without network access.
    """
    if predictor_weights is not None:
        spec_str = str(predictor_weights)
        parsed = parse_hf_weights_uri(spec_str)
        if parsed is None:
            return Path(spec_str)
        repo_id, filename, revision = parsed
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    if predictor_mode == "learned":
        if model_tag is None or model_tag not in DEFAULT_PREDICTOR_MODELS:
            raise ValueError(
                f"no published offload predictor for model {model_tag!r}; "
                "pass --offload-predictor-weights PATH"
            )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DEFAULT_PREDICTOR_REPOSITORY,
            filename=f"{model_tag}/model.safetensors",
            revision=DEFAULT_PREDICTOR_REVISION,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    return None


def quantize_rowwise_int8_packed(weight: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D matrix ``[M, K]`` (``K % 16 == 0``) into ``[M, K + 16]`` int8 with FP32 row scales.

    Bytes ``[0..K)`` hold symmetric signed int8 weights and bytes ``[K..K+4)`` hold the
    little-endian float32 scale for each row, keeping every row 16-byte aligned for ``uint4`` loads.
    """
    if weight.ndim != 2 or weight.shape[1] < 16 or (weight.shape[1] % 16) != 0:
        raise ValueError(f"rowwise INT8 packing requires 2D tensor with K % 16 == 0, got {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).contiguous()
    q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
    packed = torch.zeros((rows, cols + 16), dtype=torch.int8, device=weight.device)
    packed[:, :cols] = q
    packed[:, cols : cols + 4] = scale.view(torch.int8)
    return packed


def validate_offload_checkpoint(
    raw: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool,
) -> dict[str, int]:
    """Validate knapsack and ShadowRecurDepthAttn checkpoint keys and tensor shapes."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for horizon_key in ("predictor.k_dma", "predictor.k_nvme"):
        if horizon_key in raw and raw[horizon_key].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {horizon_key!r} must have at least 1 element")

    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    if num_layers <= 1 or num_layers > MAX_SHADOW_LAYERS:
        raise ValueError(f"ShadowRecurDepthAttn requires 2 <= num_layers <= {MAX_SHADOW_LAYERS}, got {num_layers}")
    if num_experts <= 0 or num_experts > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"ShadowRecurDepthAttn requires 1 <= num_experts <= {MAX_SUPPORTED_EXPERTS}, got {num_experts}"
        )
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn requires hidden_size to be a positive multiple of 8, got {hidden_size}")

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        preview = ", ".join(missing_shared[:5])
        suffix = f" (+{len(missing_shared) - 5} more)" if len(missing_shared) > 5 else ""
        raise ValueError(
            f"predictor checkpoint is not a valid ShadowRecurDepthAttn file; missing shared tensors: {preview}{suffix}"
        )
    allowed_keys.update(SHADOW_SHARED_KEYS)

    p_in_shape = tuple(raw["shared.p_in"].shape)
    if len(p_in_shape) != 2 or p_in_shape[1] != hidden_size:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.p_in' has shape {p_in_shape}, expected (D, {hidden_size})"
        )
    d_model = int(p_in_shape[0])
    if d_model <= 0 or d_model > 1024 or (d_model % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn d_model must be a multiple of 8 in (0, 1024], got {d_model}")

    e_up_shape = tuple(raw["shared.e_up"].shape)
    if len(e_up_shape) != 2 or e_up_shape[0] != d_model:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.e_up' has shape {e_up_shape}, expected ({d_model}, E_dim)"
        )
    e_dim = int(e_up_shape[1])
    if e_dim <= 0 or e_dim > 512 or (e_dim % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn e_dim must be a multiple of 8 in (0, 512], got {e_dim}")

    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for l in range(num_layers - 1):
        missing_req = [f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS if f"L{l}.{k}" not in raw]
        if missing_req:
            raise ValueError(
                f"predictor checkpoint missing required ShadowRecurDepthAttn layer tensors for L{l}: "
                f"{', '.join(missing_req)}"
            )
        allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{l}.meta")

        lora_a_shape = tuple(raw[f"L{l}.lora_a"].shape)
        if len(lora_a_shape) != 2 or lora_a_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'L{l}.lora_a' has shape {lora_a_shape}, expected (R_in, {hidden_size})"
            )
        r_in = int(lora_a_shape[0])
        if r_in <= 0 or r_in > 512 or (r_in % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn L{l}.lora_a rank must be a multiple of 8 in (0, 512], got {r_in}")
        _expect_shape(f"L{l}.lora_b", (d_model, r_in))
        _expect_shape(f"L{l}.p_in_b", (d_model,))
        _expect_shape(f"L{l}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{l}.film_g", (4, d_model))
        _expect_shape(f"L{l}.film_b", (4, d_model))
        _expect_shape(f"L{l}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{l}.q_dma_b", (num_experts,))

        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" in raw]
        if nvme_present and len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
            missing_nv = [f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" not in raw]
            raise ValueError(
                f"predictor checkpoint has partial NVMe horizon tensors for L{l}; missing: {', '.join(missing_nv)}"
            )
        if nvme_present:
            allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{l}.nv_film_g", (d_model,))
            _expect_shape(f"L{l}.nv_film_b", (d_model,))
            _expect_shape(f"L{l}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{l}.q_nvme_b", (num_experts,))

        meta_k = f"L{l}.meta"
        if meta_k in raw and (raw[meta_k].ndim != 1 or raw[meta_k].numel() < 6):
            raise ValueError(
                f"predictor checkpoint tensor {meta_k!r} has shape {tuple(raw[meta_k].shape)}, expected 1D with >= 6 elements"
            )

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        if el >= num_layers:
            continue
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        missing_emb = [f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS if f"{prefix}{k}" not in raw]
        if missing_emb:
            raise ValueError(f"predictor checkpoint missing Embed-Reshaper tensors: {', '.join(missing_emb)}")
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")

        fc1_shape = tuple(raw[f"{prefix}fc1_w"].shape)
        if len(fc1_shape) != 2 or fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}fc1_w' has shape {fc1_shape}, expected (R_e, {hidden_size})"
            )
        r_e = int(fc1_shape[0])
        if r_e <= 0 or r_e > 1024 or (r_e % 8) != 0:
            raise ValueError(f"Embed-Reshaper '{prefix}fc1_w' rank must be a multiple of 8 in (0, 1024], got {r_e}")
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}meta" in raw and (raw[f"{prefix}meta"].ndim != 1 or raw[f"{prefix}meta"].numel() < 3):
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}meta' has shape {tuple(raw[f'{prefix}meta'].shape)}, "
                f"expected 1D with >= 3 elements"
            )
        max_embed_r = max(max_embed_r, r_e)

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        suffix = f" (+{len(unexpected) - 5} more)" if len(unexpected) > 5 else ""
        raise ValueError(f"predictor checkpoint contains unsupported tensors: {preview}{suffix}")

    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}


@dataclass(frozen=True)
class TieredMoeConfig:
    """Model-agnostic geometry and predictor configuration for 3-tier MoE offload."""

    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    extents_dir: Path
    predictor_mode: str = "none"  # "learned", "direct", or "none"
    predictor_weights_path: Path | None = None
    s_active_decode: int = 96
    s_active_prefill: int = 128
    max_decode_tokens: int = 8
    is_sigmoid_router: bool = False
    router_score_mode: str | None = None  # "softmax", "sigmoid", or "sqrtsoftplus"
    k_dma: int = 2
    k_nvme: int = 4
    rank: int = 0
    world_size: int = 1
    ring_capacity: int = DEFAULT_RING_CAPACITY
    completion_slots: int = DEFAULT_COMPLETION_SLOTS
    max_host_pool_bytes: int = 0
    channel_name: str = "tiered_moe"
    max_bg_inflight: int = 48
    lcm_shards: int | None = None
    shared_base_dir: Path | None = None
    model_tag: str = ""
    checkpoint_key: str | None = None

    def __post_init__(self) -> None:
        if self.predictor_mode not in ("learned", "direct", "none"):
            raise ValueError(f"unsupported predictor_mode {self.predictor_mode!r}")
        if self.predictor_mode == "learned" and self.predictor_weights_path is None:
            raise ValueError("predictor_mode='learned' requires predictor_weights_path")
        if self.router_score_mode is None:
            object.__setattr__(self, "router_score_mode", "sigmoid" if self.is_sigmoid_router else "softmax")
        elif self.router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router_score_mode {self.router_score_mode!r}")
        if self.world_size <= 0 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid tensor-parallel rank/world_size: rank={self.rank}, world_size={self.world_size}")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError(f"lcm_shards must be a positive integer, got {self.lcm_shards!r}")
            if self.lcm_shards > 1 and (self.lcm_shards % self.world_size) != 0:
                raise ValueError(
                    f"lcm_shards ({self.lcm_shards}) must be divisible by world_size ({self.world_size})"
                )
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_experts <= 0 or self.num_experts > MAX_SUPPORTED_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.s_active_decode <= 0 or self.s_active_prefill <= 0:
            raise ValueError("staging capacities must be positive")
        if self.s_active_max > 256:
            raise ValueError("staging capacity must not exceed 256")
        if self.max_decode_tokens <= 0:
            raise ValueError("max_decode_tokens must be positive")

    @property
    def router_score_code(self) -> int:
        assert self.router_score_mode is not None
        return ROUTER_SCORE_MODES[self.router_score_mode]

    @property
    def s_active_max(self) -> int:
        return max(self.s_active_decode, self.s_active_prefill)


@dataclass(frozen=True)
class _RepresentationSpec:
    """Metadata needed to reconstruct a b12x repacked representation on the shared staging buffer."""

    rep_cls: type
    quant_mode: str
    layout: Any
    val_cls: type
    field_names: tuple[str, str, str, str]  # (w1, w2, w1s, w2s) attribute names on val_cls
    has_global_scales: bool
    workspace_spec: tuple[tuple[int, ...], torch.dtype] | None
    scalar_meta: dict[str, Any]


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte geometry of one 4 KiB-aligned packed 4-tensor b12x FP4 expert slab."""

    b_w1: int
    b_w2: int
    b_w1s: int
    b_w2s: int
    slab_bytes: int
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1s_shape: tuple[int, ...]
    w2s_shape: tuple[int, ...]
    w1_dtype: torch.dtype
    w2_dtype: torch.dtype
    w1s_dtype: torch.dtype
    w2s_dtype: torch.dtype
    template_outer_plan: Any
    template_impl_plan: Any
    template_impl_type: type
    template_rep_spec: _RepresentationSpec | None = None
    template_a4_prefill_scales: bool = False
    atoms_per_expert: int = 0
    atom_bytes: int = 0
    sfb_aligned_bytes: int = 0
    n64_repack: bool = False
    i_atom: int = 0
    first_atom: int = 0
    lcm_shards: int = 0


@weight_container(("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"))
@dataclass(frozen=True)
class OffloadedLayerScales:
    """Tiny resident per-expert FP32 scales kept in VRAM (~8 KiB per layer).

    Carries its MoE layer index and a private back-reference to the bound
    :class:`TieredMoeRuntime` so shared ``PreparedRoutedExperts`` dispatches
    automatically without threading offload handles through recipe layers.
    """

    _is_offloaded_layer_scales: ClassVar[bool] = True

    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    layer: int = -1

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)


def _normalize_expert_scale_cpu(
    tensor: torch.Tensor, *, num_experts: int, name: str
) -> torch.Tensor:
    """Normalize scalar/1-element or per-expert scale tensors to contiguous float32 (num_experts,)."""
    flat = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return flat.expand(num_experts).contiguous()
    if flat.numel() == num_experts:
        return flat.contiguous()
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


def _normalize_expert_scale(
    tensor: torch.Tensor, *, num_experts: int, device: torch.device, name: str
) -> torch.Tensor:
    """Normalize a layer scale tensor to a persistent contiguous float32 (num_experts,) vector."""
    flat = tensor.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return persistent_copy(flat.expand(num_experts).contiguous())
    if flat.numel() == num_experts:
        return persistent_copy(flat.contiguous())
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


class TieredExpertExtentPacker:
    """Streams one MoE layer at a time into 4 KiB-aligned external extent segments.

    In single-extent mode, packs each expert's 4-tensor b12x slab contiguously and reuses
    serialized segments when ``extents_manifest.json`` matches. In canonical multi-extent
    mode (``lcm_shards > 1`` on MXFP4 ``w4a8_mx`` layers), writes shared logical weight atoms
    under ``canonical_mxfp4_atoms/`` plus per-TP SFB segments under ``sfb_tp{W}_r{r}/``.
    """

    def __init__(
        self,
        config: TieredMoeConfig,
        *,
        lcm_shards: int | None = None,
        canonical_segment_max_bytes: int = CANONICAL_SEGMENT_MAX_BYTES,
    ) -> None:
        self.config = config
        eff_lcm = config.lcm_shards if lcm_shards is None else lcm_shards
        if eff_lcm is not None:
            if type(eff_lcm) is not int or eff_lcm <= 0:
                raise ValueError(f"lcm_shards must be a positive integer, got {eff_lcm!r}")
            if eff_lcm > 1 and (eff_lcm % config.world_size) != 0:
                raise ValueError(
                    f"lcm_shards ({eff_lcm}) must be divisible by world_size ({config.world_size})"
                )
        self.lcm_shards: int | None = eff_lcm
        if canonical_segment_max_bytes <= 0:
            raise ValueError("canonical_segment_max_bytes must be positive")
        self._canonical_segment_max_bytes = int(canonical_segment_max_bytes)

        self.extents_dir = Path(config.extents_dir)
        self.extents_dir.mkdir(parents=True, exist_ok=True)
        self.shared_base_dir = (
            Path(config.shared_base_dir) if config.shared_base_dir is not None else self.extents_dir
        )
        self.canonical_dir = self.shared_base_dir / "canonical_mxfp4_atoms"
        self.sfb_dir = self.shared_base_dir / f"sfb_tp{config.world_size}_r{config.rank}"

        self.layout: ExpertSlabLayout | None = None
        self.layer_scales: list[OffloadedLayerScales] = []
        self._gen_id = f"gen-{uuid.uuid4().hex[:16]}"
        self._reuse_existing = False
        self._canonical_mode = False
        self._atom_reuse: dict[int, bool] = {}
        self._atom_writers: dict[int, _SegmentWriterState] = {}
        self._atom_seg_dirs: dict[int, Path] = {}
        self._atom_old_seg_dirs: dict[int, Path] = {}
        self._atom_generations: dict[int, str] = {}
        self._atom_seg_sha256: dict[int, list[str]] = {}
        self._atom_layer_sha256: dict[int, list[str]] = {}
        self._sfb_reuse = False
        self._sfb_writer = _SegmentWriterState()
        self._sfb_seg_dir: Path | None = None
        self._sfb_old_seg_dir: Path | None = None
        self._sfb_generation: str | None = None
        self._sfb_seg_sha256: list[str] = []
        self._sfb_layer_sha256: list[str] = []
        self._rank_old_gen_dir: Path | None = None
        self._rank_staging_dir: Path | None = None
        self._atom_recs_per_seg = 0
        self._sfb_recs_per_seg = 0
        self._manifest_path = self.extents_dir / "extents_manifest.json"
        self._dir_path = self.extents_dir / "directory.bin"
        self._scales_path = self.extents_dir / "layer_scales.pt"
        self._cached_scales_cpu: list[dict[str, torch.Tensor]] | None = None
        self._scales_to_save: list[dict[str, torch.Tensor]] = []
        self._seg_paths: list[Path] = []
        self._seg_names: list[str] = []
        self._cur_seg_file: Any = None
        self._cur_seg_idx = -1
        self._cur_seg_offset = 0
        self._dir_entries: list[tuple[int, int, int]] = []
        self._existing_dir_entries: list[tuple[int, int, int]] | None = None
        self._resident_layers: list[tuple[fused_moe.PreparedExperts, int, int]] = []
        self._finalized = False

    @property
    def uses_canonical_atoms(self) -> bool:
        """True when canonical multi-extent MXFP4 logical atom packing is active."""
        return self._canonical_mode

    @property
    def segment_names(self) -> tuple[str, ...]:
        """Canonical payload names aligned with finalized segment paths, or empty in legacy mode."""
        return tuple(self._seg_names)

    def resident_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, nbytes)`` ranges covering all attached resident MoE weight/scale buffers."""
        ranges: list[tuple[int, int]] = []
        for prepared, _, _ in self._resident_layers:
            impl = prepared._impl
            for tensor in (impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale):
                ranges.append((int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size())))
        return tuple(ranges)

    def _load_cached_scales_if_present(
        self,
        *,
        a4_prefill_scales: bool | None = None,
    ) -> None:
        if self._cached_scales_cpu is not None or not self._scales_path.exists():
            return
        try:
            loaded = torch.load(self._scales_path, map_location="cpu", weights_only=True)
            if (
                isinstance(loaded, dict)
                and loaded.get("version") == SCALES_CACHE_VERSION
                and (a4_prefill_scales is None or loaded.get("a4_prefill_scales") is a4_prefill_scales)
                and loaded.get("num_experts") == self.config.num_experts
                and isinstance(loaded.get("layers"), list)
                and len(loaded["layers"]) == self.config.num_layers
            ):
                self._cached_scales_cpu = loaded["layers"]
        except Exception:
            self._cached_scales_cpu = None

    def _check_existing(self, layout: ExpertSlabLayout) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        if (
            meta.get("format", "single_slab_v1") != "single_slab_v1"
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size", self.config.intermediate_size) != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
        ):
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * 24
        if self._dir_path.stat().st_size != expected_dir_bytes:
            return False
        if (
            self._scales_path.exists()
            and meta.get("scales_version") == SCALES_CACHE_VERSION
            and meta.get("a4_prefill_scales") is layout.template_a4_prefill_scales
        ):
            self._load_cached_scales_if_present(a4_prefill_scales=layout.template_a4_prefill_scales)
        self._seg_paths = segs
        raw_dir = self._dir_path.read_bytes()
        self._existing_dir_entries = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", raw_dir)
        ]
        return True

    def _canonical_atom_manifest_path(self, atom_idx: int) -> Path:
        return self.canonical_dir / f"atom_{atom_idx:02d}.manifest.json"

    def _canonical_atom_seg_path(self, atom_idx: int, seg_idx: int) -> Path:
        return self._atom_seg_dirs[atom_idx] / f"atom_{atom_idx:02d}_seg_{seg_idx:03d}.bin"

    def _sfb_manifest_path(self) -> Path:
        return self.sfb_dir / "sfb.manifest.json"

    def _sfb_seg_path(self, seg_idx: int) -> Path:
        assert self._sfb_seg_dir is not None
        return self._sfb_seg_dir / f"sfb_seg_{seg_idx:03d}.bin"

    def _expected_segment_record_counts(self, recs_per_seg: int) -> list[int]:
        total = self.config.num_layers * self.config.num_experts
        counts: list[int] = []
        rem = total
        while rem > 0:
            take = min(rem, recs_per_seg)
            counts.append(take)
            rem -= take
        return counts

    def _check_existing_atom(self, atom_idx: int, layout: ExpertSlabLayout, recs_per_seg: int) -> bool:
        manifest_path = self._canonical_atom_manifest_path(atom_idx)
        if not manifest_path.exists():
            return False
        try:
            meta = json.loads(manifest_path.read_text())
        except Exception:
            return False
        old_dir = _safe_rel_subdir(self.canonical_dir, meta.get("segments_dir"))
        if old_dir is not None:
            self._atom_old_seg_dirs[atom_idx] = old_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        expected_counts = self._expected_segment_record_counts(recs_per_seg)
        expected_names = [f"atom_{atom_idx:02d}_seg_{k:03d}.bin" for k in range(len(expected_counts))]
        seg_digests = meta.get("segment_sha256")
        layer_digests = meta.get("layer_sha256")
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_ATOM_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_dir is None
            or not old_dir.is_dir()
            or meta.get("model_tag") != self.config.model_tag
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("atom_index") != atom_idx
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("i_atom") != layout.i_atom
            or meta.get("atom_bytes") != layout.atom_bytes
            or meta.get("records_per_segment") != recs_per_seg
            or meta.get("segments") != expected_names
            or not isinstance(seg_digests, list)
            or len(seg_digests) != len(expected_names)
            or not all(isinstance(d, str) and len(d) == 64 for d in seg_digests)
            or not isinstance(layer_digests, list)
            or len(layer_digests) != self.config.num_layers
            or not all(isinstance(d, str) and len(d) == 64 for d in layer_digests)
        ):
            return False
        for k, (name, rec_count, expected_sha) in enumerate(
            zip(expected_names, expected_counts, seg_digests, strict=True)
        ):
            seg_path = old_dir / name
            if not seg_path.is_file() or seg_path.stat().st_size != rec_count * layout.atom_bytes:
                return False
            actual_sha = _file_sha256(seg_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"existing canonical atom segment {seg_path} failed SHA-256 verification "
                    f"(corrupted or does not match resident weights); use a fresh --offload-extents-dir"
                )
        self._atom_seg_dirs[atom_idx] = old_dir
        self._atom_generations[atom_idx] = generation
        self._atom_seg_sha256[atom_idx] = list(seg_digests)
        self._atom_layer_sha256[atom_idx] = list(layer_digests)
        return True

    def _check_existing_sfb(self, layout: ExpertSlabLayout, recs_per_seg: int) -> bool:
        manifest_path = self._sfb_manifest_path()
        if not manifest_path.exists():
            return False
        try:
            meta = json.loads(manifest_path.read_text())
        except Exception:
            return False
        old_dir = _safe_rel_subdir(self.sfb_dir, meta.get("segments_dir"))
        if old_dir is not None:
            self._sfb_old_seg_dir = old_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        expected_counts = self._expected_segment_record_counts(recs_per_seg)
        expected_names = [f"sfb_seg_{k:03d}.bin" for k in range(len(expected_counts))]
        seg_digests = meta.get("segment_sha256")
        layer_digests = meta.get("layer_sha256")
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_SFB_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_dir is None
            or not old_dir.is_dir()
            or meta.get("model_tag") != self.config.model_tag
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("world_size") != self.config.world_size
            or meta.get("rank") != self.config.rank
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("hidden_size") != self.config.hidden_size
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
            or meta.get("sfb_aligned_bytes") != layout.sfb_aligned_bytes
            or meta.get("n64_repack") != layout.n64_repack
            or meta.get("records_per_segment") != recs_per_seg
            or meta.get("segments") != expected_names
            or not isinstance(seg_digests, list)
            or len(seg_digests) != len(expected_names)
            or not all(isinstance(d, str) and len(d) == 64 for d in seg_digests)
            or not isinstance(layer_digests, list)
            or len(layer_digests) != self.config.num_layers
            or not all(isinstance(d, str) and len(d) == 64 for d in layer_digests)
        ):
            return False
        for k, (name, rec_count, expected_sha) in enumerate(
            zip(expected_names, expected_counts, seg_digests, strict=True)
        ):
            seg_path = old_dir / name
            if not seg_path.is_file() or seg_path.stat().st_size != rec_count * layout.sfb_aligned_bytes:
                return False
            actual_sha = _file_sha256(seg_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"existing canonical SFB segment {seg_path} failed SHA-256 verification "
                    f"(corrupted or does not match resident scales); use a fresh --offload-extents-dir"
                )
        self._sfb_seg_dir = old_dir
        self._sfb_generation = generation
        self._sfb_seg_sha256 = list(seg_digests)
        self._sfb_layer_sha256 = list(layer_digests)
        return True

    def _check_existing_canonical_dir(self, layout: ExpertSlabLayout) -> bool:
        if not self._manifest_path.exists():
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        old_gen_dir = _safe_rel_subdir(self.extents_dir, meta.get("generation_dir"))
        if old_gen_dir is not None:
            self._rank_old_gen_dir = old_gen_dir
        if not _has_trustworthy_checkpoint_key(self.config.checkpoint_key):
            return False
        generation = meta.get("generation")
        if (
            meta.get("format") != CANONICAL_DIR_FORMAT
            or not isinstance(generation, str)
            or not generation
            or old_gen_dir is None
            or not old_gen_dir.is_dir()
            or meta.get("checkpoint_key") != self.config.checkpoint_key
            or meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size") != self.config.intermediate_size
            or meta.get("rank") != self.config.rank
            or meta.get("world_size") != self.config.world_size
            or meta.get("lcm_shards") != layout.lcm_shards
            or meta.get("atoms_per_expert") != layout.atoms_per_expert
            or meta.get("atom_bytes") != layout.atom_bytes
            or meta.get("sfb_aligned_bytes") != layout.sfb_aligned_bytes
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
            or meta.get("a4_prefill_scales") is not layout.template_a4_prefill_scales
            or meta.get("scales_version") != SCALES_CACHE_VERSION
        ):
            return False

        my_atoms = tuple(range(layout.first_atom, layout.first_atom + layout.atoms_per_expert))
        expected_atom_gens = {str(c): self._atom_generations.get(c) for c in my_atoms}
        expected_atom_shas = {str(c): self._atom_seg_sha256.get(c) for c in my_atoms}
        if (
            meta.get("atom_generations") != expected_atom_gens
            or meta.get("atom_segment_sha256") != expected_atom_shas
            or meta.get("sfb_generation") != self._sfb_generation
            or meta.get("sfb_segment_sha256") != self._sfb_seg_sha256
        ):
            return False

        dir_path = old_gen_dir / "directory.bin"
        expected_dir_bytes = (
            self.config.num_layers * self.config.num_experts * (layout.atoms_per_expert + 1) * 24
        )
        dir_sha = meta.get("dir_sha256")
        if (
            not dir_path.is_file()
            or dir_path.stat().st_size != expected_dir_bytes
            or not isinstance(dir_sha, str)
            or len(dir_sha) != 64
        ):
            return False
        if _file_sha256(dir_path) != dir_sha:
            raise ValueError(
                f"existing canonical extent directory {dir_path} failed SHA-256 verification; "
                "use a fresh --offload-extents-dir"
            )

        scales_sha = meta.get("scales_sha256")
        if isinstance(scales_sha, str) and len(scales_sha) == 64:
            scales_path = old_gen_dir / "layer_scales.pt"
            if not scales_path.is_file():
                return False
            if _file_sha256(scales_path) != scales_sha:
                raise ValueError(
                    f"existing canonical layer scales {scales_path} failed SHA-256 verification; "
                    "use a fresh --offload-extents-dir"
                )
            try:
                loaded = torch.load(scales_path, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ValueError(f"existing canonical layer scales {scales_path} could not be loaded") from exc
            if (
                isinstance(loaded, dict)
                and loaded.get("version") == SCALES_CACHE_VERSION
                and loaded.get("generation") == generation
                and loaded.get("checkpoint_key") == self.config.checkpoint_key
                and loaded.get("a4_prefill_scales") is layout.template_a4_prefill_scales
                and loaded.get("num_experts") == self.config.num_experts
                and isinstance(loaded.get("layers"), list)
                and len(loaded["layers"]) == self.config.num_layers
            ):
                self._cached_scales_cpu = loaded["layers"]
            else:
                return False

        self._dir_path = dir_path
        return True

    def _init_canonical_layout(
        self,
        *,
        prepared: fused_moe.PreparedExperts,
        impl: Any,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1s: torch.Tensor,
        w2s: torch.Tensor,
        b_w1: int,
        b_w2: int,
        b_w1s: int,
        b_w2s: int,
        rep_spec: _RepresentationSpec | None,
        template_a4_prefill_scales: bool = False,
    ) -> ExpertSlabLayout:
        assert self.lcm_shards is not None and self.lcm_shards > 1
        M = self.lcm_shards
        C = M // self.config.world_size
        if C > MAX_CANONICAL_ATOMS_PER_EXPERT:
            raise ValueError(
                f"canonical MXFP4 atoms_per_expert ({C}) exceeds maximum supported count "
                f"{MAX_CANONICAL_ATOMS_PER_EXPERT} (transfer group width fits in uint8)"
            )
        first_atom = self.config.rank * C
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        if I_local % C != 0:
            raise ValueError(
                f"canonical MXFP4 atom packing requires intermediate_size ({I_local}) "
                f"divisible by atoms_per_expert ({C})"
            )
        i_atom = I_local // C
        if H % 8 != 0 or i_atom % 8 != 0:
            raise ValueError(
                f"canonical MXFP4 atom packing requires hidden_size ({H}) and i_atom ({i_atom}) multiples of 8"
            )
        b_half_atom = i_atom * (H // 2)
        b_w2_atom = H * (i_atom // 2)
        atom_bytes = 2 * b_half_atom + b_w2_atom
        if atom_bytes % ALIGN_4K != 0:
            raise ValueError(
                f"canonical MXFP4 atom_bytes ({atom_bytes}) must be a multiple of {ALIGN_4K} "
                f"(H={H}, i_atom={i_atom})"
            )
        if b_w1 + b_w2 != C * atom_bytes:
            raise ValueError(
                f"canonical MXFP4 atom packing requires exact repacked weight size "
                f"b_w1 + b_w2 ({b_w1 + b_w2}) == atoms_per_expert * atom_bytes ({C * atom_bytes})"
            )
        sfb_aligned_bytes = _round_up(b_w1s + b_w2s, ALIGN_4K)
        slab_bytes = C * atom_bytes + sfb_aligned_bytes
        n64_repack = bool(getattr(impl.representation.value, "n64_repack", False))
        if n64_repack:
            _validate_n64_geometry(2 * I_local, I_local, H // 8, label="canonical N64 w13")
            _validate_n64_geometry(H, H, I_local // 8, label="canonical N64 w2")

        layout = ExpertSlabLayout(
            b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
            w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
            w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
            w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
            template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
            template_rep_spec=rep_spec,
            template_a4_prefill_scales=template_a4_prefill_scales,
            atoms_per_expert=C,
            atom_bytes=atom_bytes,
            sfb_aligned_bytes=sfb_aligned_bytes,
            n64_repack=n64_repack,
            i_atom=i_atom,
            first_atom=first_atom,
            lcm_shards=M,
        )
        self._canonical_mode = True
        self._atom_recs_per_seg = max(1, self._canonical_segment_max_bytes // atom_bytes)
        self._sfb_recs_per_seg = max(1, self._canonical_segment_max_bytes // sfb_aligned_bytes)
        my_atoms = range(first_atom, first_atom + C)
        self._atom_reuse = {
            c: self._check_existing_atom(c, layout, self._atom_recs_per_seg)
            for c in my_atoms
        }
        self._atom_writers = {
            c: _SegmentWriterState(staging_dir=self.canonical_dir / f".staging_{self._gen_id}_atom_{c:02d}")
            for c in my_atoms
            if not self._atom_reuse[c]
        }
        for c in self._atom_writers:
            self._atom_layer_sha256[c] = []
        self._sfb_reuse = self._check_existing_sfb(layout, self._sfb_recs_per_seg)
        if not self._sfb_reuse:
            self._sfb_writer = _SegmentWriterState(staging_dir=self.sfb_dir / f".staging_{self._gen_id}_sfb")
            self._sfb_layer_sha256 = []
        dir_reuse = self._check_existing_canonical_dir(layout)
        self._reuse_existing = (
            all(self._atom_reuse.values())
            and self._sfb_reuse
            and dir_reuse
        )
        return layout

    def _validate_logical_tensors(
        self,
        logical_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(logical_tensors) != 3:
            raise ValueError(f"logical_loader must return (w3_u8, w1_u8, w2_u8), got {len(logical_tensors)} tensors")
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        expected_shapes = (
            (num_experts, I_local, H // 2),
            (num_experts, I_local, H // 2),
            (num_experts, H, I_local // 2),
        )
        out: list[torch.Tensor] = []
        for name, tensor, expected in zip(("w3_u8", "w1_u8", "w2_u8"), logical_tensors, expected_shapes, strict=True):
            if tensor.dtype == torch.int8:
                tensor = tensor.view(torch.uint8)
            if tensor.dtype != torch.uint8:
                raise ValueError(f"logical_loader {name} must be uint8, got {tensor.dtype}")
            if tuple(tensor.shape) != expected:
                raise ValueError(f"logical_loader {name} shape {tuple(tensor.shape)} != expected {expected}")
            out.append(tensor.detach().to(device="cpu", dtype=torch.uint8).contiguous())
        return out[0], out[1], out[2]

    def _pack_canonical_layer(
        self,
        layer_idx: int,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1s: torch.Tensor,
        w2s: torch.Tensor,
        *,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None,
        verify_existing: bool,
        allow_logical_loader_for_verify: bool = True,
    ) -> None:
        assert self.layout is not None
        layout = self.layout
        E = self.config.num_experts
        H = self.config.hidden_size
        I_local = self.config.intermediate_size
        I_atom = layout.i_atom
        C = layout.atoms_per_expert
        first_atom = layout.first_atom
        my_atoms = tuple(range(first_atom, first_atom + C))
        b_half_atom = I_atom * (H // 2)
        b_w2_atom = H * (I_atom // 2)
        atom_bytes = layout.atom_bytes

        atoms_to_write = [c for c in my_atoms if not self._atom_reuse[c]]
        reused_atoms = [c for c in my_atoms if self._atom_reuse[c]] if verify_existing else []
        cached_logical: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if atoms_to_write or reused_atoms:
            use_loader = logical_loader is not None and (bool(atoms_to_write) or allow_logical_loader_for_verify)
            if use_loader:
                assert logical_loader is not None
                with temporary_expert_loading():
                    raw_logical = logical_loader()
                cached_logical = self._validate_logical_tensors(raw_logical, num_experts=E)
                del raw_logical
            else:
                with temporary_expert_loading():
                    w3_u8, w1_u8, w2_u8 = unrepack_w4a8_to_logical(
                        w1, w2, hidden_size=H, intermediate_size=I_local, n64_repack=layout.n64_repack,
                    )
                    cached_logical = (w3_u8.cpu(), w1_u8.cpu(), w2_u8.cpu())
                    del w3_u8, w1_u8, w2_u8

        if cached_logical is not None:
            w3_cpu, w1_cpu, w2_cpu = cached_logical
            for c in atoms_to_write:
                j = c - first_atom
                atom_packed = torch.empty((E, atom_bytes), dtype=torch.uint8)
                atom_packed[:, 0:b_half_atom].copy_(
                    w3_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, b_half_atom : 2 * b_half_atom].copy_(
                    w1_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, 2 * b_half_atom : atom_bytes].copy_(
                    w2_cpu[:, :, j * (I_atom // 2) : (j + 1) * (I_atom // 2)].contiguous().reshape(E, b_w2_atom)
                )
                self._atom_layer_sha256[c].append(hashlib.sha256(memoryview(atom_packed.numpy())).hexdigest())
                self._atom_writers[c].write_records(
                    atom_packed,
                    recs_per_seg=self._atom_recs_per_seg,
                    seg_name_fn=lambda k, c=c: f"atom_{c:02d}_seg_{k:03d}.bin",
                )

            # Verify every expert in the layer (not just endpoints) against the persisted layer digest.
            for c in reused_atoms:
                j = c - first_atom
                atom_packed = torch.empty((E, atom_bytes), dtype=torch.uint8)
                atom_packed[:, 0:b_half_atom].copy_(
                    w3_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, b_half_atom : 2 * b_half_atom].copy_(
                    w1_cpu[:, j * I_atom : (j + 1) * I_atom, :].contiguous().reshape(E, b_half_atom)
                )
                atom_packed[:, 2 * b_half_atom : atom_bytes].copy_(
                    w2_cpu[:, :, j * (I_atom // 2) : (j + 1) * (I_atom // 2)].contiguous().reshape(E, b_w2_atom)
                )
                actual_layer_sha = hashlib.sha256(memoryview(atom_packed.numpy())).hexdigest()
                if actual_layer_sha != self._atom_layer_sha256[c][layer_idx]:
                    raise ValueError(
                        f"existing canonical atom {c} does not match resident weights at "
                        f"layer {layer_idx}; use a fresh --offload-extents-dir"
                    )

        b_w1s, b_w2s = layout.b_w1s, layout.b_w2s
        sfb_aligned = layout.sfb_aligned_bytes
        if not self._sfb_reuse or verify_existing:
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            sfb_packed = torch.zeros((E, sfb_aligned), dtype=torch.uint8)
            sfb_packed[:, 0:b_w1s].copy_(w1s_cpu)
            sfb_packed[:, b_w1s : b_w1s + b_w2s].copy_(w2s_cpu)
            layer_sfb_sha = hashlib.sha256(memoryview(sfb_packed.numpy())).hexdigest()
            if not self._sfb_reuse:
                self._sfb_layer_sha256.append(layer_sfb_sha)
                self._sfb_writer.write_records(
                    sfb_packed,
                    recs_per_seg=self._sfb_recs_per_seg,
                    seg_name_fn=lambda k: f"sfb_seg_{k:03d}.bin",
                )
            elif layer_sfb_sha != self._sfb_layer_sha256[layer_idx]:
                raise ValueError(
                    f"existing canonical SFB segment does not match resident scales at "
                    f"layer {layer_idx}; use a fresh --offload-extents-dir"
                )

    def can_reuse_cached_scales(self, layer_idx: int) -> bool:
        """Return True when segments and layer scales are already verified on disk (layer_idx >= 1)."""
        return (
            layer_idx > 0
            and self._reuse_existing
            and self._cached_scales_cpu is not None
            and self.layout is not None
        )

    def load_cached_layer(self, layer_idx: int, *, device: torch.device) -> OffloadedLayerScales:
        """Fast-path layer ingest when verified external extents and layer scales already exist."""
        if not self.can_reuse_cached_scales(layer_idx):
            raise RuntimeError(f"cached layer scales unavailable for layer {layer_idx}")
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        assert self._cached_scales_cpu is not None and self.layout is not None
        entry = self._cached_scales_cpu[layer_idx]
        num_experts = self.config.num_experts
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(entry["a1_gscale"], num_experts=num_experts, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(entry["w1_alphas"], num_experts=num_experts, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(entry["a2_gscale"], num_experts=num_experts, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(entry["w2_alphas"], num_experts=num_experts, device=device, name="w2_alphas"),
            num_experts=num_experts,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        return scales

    def load_or_ingest(
        self,
        layer_idx: int,
        load_fn: Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> OffloadedLayerScales:
        """Reuse verified cached scales or stream-load, pack, and release one MoE layer.

        When ``logical_loader`` is provided in canonical MXFP4 mode and any atom owned by
        this rank is not yet present on disk, ``logical_loader()`` supplies logical uint8
        ``(w3_u8, w1_u8, w2_u8)`` slices of shapes ``[E, I_local, H // 2]``,
        ``[E, I_local, H // 2]``, and ``[E, H, I_local // 2]`` directly, avoiding inverse
        W4A8 unrepacking.
        """
        if self.can_reuse_cached_scales(layer_idx):
            return self.load_cached_layer(layer_idx, device=device)
        with temporary_expert_loading():
            full_experts = load_fn()
        try:
            if logical_loader is None:
                return self.ingest_layer(layer_idx, full_experts, device=device)
            return self.ingest_layer(layer_idx, full_experts, device=device, logical_loader=logical_loader)
        finally:
            del full_experts
            torch.cuda.empty_cache()

    def _open_next_segment(self) -> None:
        if self._cur_seg_file is not None:
            self._cur_seg_file.close()
        self._cur_seg_idx += 1
        seg_path = self.extents_dir / f"seg_{self._cur_seg_idx:03d}.bin"
        self._seg_paths.append(seg_path)
        self._cur_seg_file = seg_path.open("wb")
        self._cur_seg_offset = 0

    def ingest_layer(
        self,
        layer_idx: int,
        prepared: fused_moe.PreparedExperts | Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> OffloadedLayerScales:
        """Extract resident scales, write packed 4 KiB-aligned extents for one layer, and let caller free GPU weights."""
        if callable(prepared):
            return self.load_or_ingest(layer_idx, prepared, device=device, logical_loader=logical_loader)
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("tiered MoE packer requires unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        rep_spec: _RepresentationSpec | None = None
        if impl.representation is not None:
            rep = impl.representation
            rep_val = getattr(rep, "value", None)
            field_names: tuple[str, str, str, str] | None = None
            for candidate in (("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"), ("w13", "w2", "w13_scale", "w2_scale")):
                if rep_val is not None and all(hasattr(rep_val, attr) for attr in candidate):
                    field_names = candidate
                    break
            if field_names is None:
                raise ValueError(
                    f"unsupported prepared expert representation {type(rep_val).__name__}; "
                    "expected 4-tensor repacked weights aliasing w1_fp4/w2_fp4/w1_blockscale/w2_blockscale"
                )
            if (
                getattr(rep_val, field_names[0]).data_ptr() != impl.w1_fp4.data_ptr()
                or getattr(rep_val, field_names[1]).data_ptr() != impl.w2_fp4.data_ptr()
                or getattr(rep_val, field_names[2]).data_ptr() != impl.w1_blockscale.data_ptr()
                or getattr(rep_val, field_names[3]).data_ptr() != impl.w2_blockscale.data_ptr()
            ):
                raise ValueError(
                    "repacked expert representation must alias w1_fp4, w2_fp4, w1_blockscale, and w2_blockscale"
                )
            has_global_scales = (
                hasattr(rep_val, "w13_global_scale")
                and hasattr(rep_val, "w2_global_scale")
                and isinstance(rep_val.w13_global_scale, torch.Tensor)
                and isinstance(rep_val.w2_global_scale, torch.Tensor)
            )
            ws = getattr(rep_val, "workspace", None)
            workspace_spec = (tuple(ws.shape), ws.dtype) if isinstance(ws, torch.Tensor) else None
            skip_fields = {*field_names, "num_experts", "w13_global_scale", "w2_global_scale", "workspace"}
            scalar_meta = {
                k: v for k, v in vars(rep_val).items()
                if k not in skip_fields and not isinstance(v, torch.Tensor)
            }
            rep_spec = _RepresentationSpec(
                rep_cls=type(rep),
                quant_mode=rep.quant_mode,
                layout=rep.layout,
                val_cls=type(rep_val),
                field_names=field_names,
                has_global_scales=has_global_scales,
                workspace_spec=workspace_spec,
                scalar_meta=scalar_meta,
            )

        w1 = impl.w1_fp4.contiguous()
        w2 = impl.w2_fp4.contiguous()
        w1s = impl.w1_blockscale.contiguous()
        w2s = impl.w2_blockscale.contiguous()
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        want_canonical = (
            self.lcm_shards is not None
            and self.lcm_shards > 1
            and _is_w4a8_mxfp4_layer(impl)
        )
        if self.layout is None:
            if want_canonical:
                self.layout = self._init_canonical_layout(
                    prepared=prepared, impl=impl, w1=w1, w2=w2, w1s=w1s, w2s=w2s,
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, rep_spec=rep_spec,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                )
            else:
                self.layout = ExpertSlabLayout(
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                    w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                    w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
                    w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
                    template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                    template_rep_spec=rep_spec,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                )
                self._reuse_existing = self._check_existing(self.layout)
        elif want_canonical != self._canonical_mode:
            raise ValueError(f"layer {layer_idx} canonical MXFP4 mode ({want_canonical}) differs from layer 0 ({self._canonical_mode})")
        elif (b_w1, b_w2, b_w1s, b_w2s, slab_bytes) != (
            self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes,
        ):
            raise ValueError(
                f"layer {layer_idx} slab geometry {(b_w1, b_w2, b_w1s, b_w2s, slab_bytes)} "
                f"differs from layer 0 {(self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes)}"
            )
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )

        # Persist tiny FP32 per-expert scales in VRAM (~8 KiB/layer), broadcasting shared
        # 1-element calibration scales to (num_experts,) so staged gathers index safely by expert ID.
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(impl.a1_gscale, num_experts=E, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(impl.w1_alphas, num_experts=E, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(impl.a2_gscale, num_experts=E, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(impl.w2_alphas, num_experts=E, device=device, name="w2_alphas"),
            num_experts=prepared.num_experts,
            hidden_size=prepared.hidden_size,
            intermediate_size=prepared.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        live_scales_cpu = {
            "a1_gscale": scales.a1_gscale.detach().cpu(),
            "w1_alphas": scales.w1_alphas.detach().cpu(),
            "a2_gscale": scales.a2_gscale.detach().cpu(),
            "w2_alphas": scales.w2_alphas.detach().cpu(),
        }
        if self._canonical_mode and layer_idx == 0 and self._cached_scales_cpu is not None:
            cached0 = self._cached_scales_cpu[0]
            if any(
                not torch.equal(
                    live_scales_cpu[key],
                    _normalize_expert_scale_cpu(cached0[key], num_experts=E, name=key),
                )
                for key in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")
            ):
                # Layer 0 per-expert scales changed; reject cached scales and rebuild this rank generation.
                self._cached_scales_cpu = None
                self._reuse_existing = False
        if not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append(live_scales_cpu)

        if self._canonical_mode:
            if layer_idx == 0 or not self._reuse_existing:
                self._pack_canonical_layer(
                    layer_idx, w1, w2, w1s, w2s,
                    logical_loader=logical_loader,
                    verify_existing=True,
                    allow_logical_loader_for_verify=False,
                )
        elif not self._reuse_existing:
            if self._cur_seg_file is None or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0):
                self._open_next_segment()

            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)

            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((self._cur_seg_idx, self._cur_seg_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        return scales

    def attach_resident_layer(
        self,
        layer_idx: int,
        prepared: fused_moe.PreparedExperts,
        *,
        logical_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[int, int]:
        """Bind one resident MoE layer to 4 KiB-aligned extent segments for strided initialization.

        Reuses and spot-verifies existing segments when manifests match; otherwise packs the
        resident layer into the same format produced by :meth:`ingest_layer` so resident and
        offloaded exports share one set of weight payloads.
        """
        if layer_idx != len(self._resident_layers):
            raise ValueError(
                f"resident layers must be attached in order: expected {len(self._resident_layers)}, got {layer_idx}"
            )
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("shared slab extents require unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        w1 = impl.w1_fp4
        w2 = impl.w2_fp4
        w1s = impl.w1_blockscale
        w2s = impl.w2_blockscale
        if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
            raise ValueError(f"resident routed expert tensors at layer {layer_idx} must be contiguous for strided init")
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        want_canonical = (
            self.lcm_shards is not None
            and self.lcm_shards > 1
            and _is_w4a8_mxfp4_layer(impl)
        )
        if self.layout is None:
            if want_canonical:
                self.layout = self._init_canonical_layout(
                    prepared=prepared, impl=impl, w1=w1, w2=w2, w1s=w1s, w2s=w2s,
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, rep_spec=None,
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                )
            else:
                self.layout = ExpertSlabLayout(
                    b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                    w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                    w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
                    w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
                    template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                    template_a4_prefill_scales=layer_a4_prefill_scales,
                )
                self._reuse_existing = self._check_existing(self.layout)
        elif want_canonical != self._canonical_mode:
            raise ValueError(f"layer {layer_idx} canonical MXFP4 mode ({want_canonical}) differs from layer 0 ({self._canonical_mode})")
        elif (b_w1, b_w2, b_w1s, b_w2s, slab_bytes) != (
            self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes,
        ):
            raise ValueError(
                f"layer {layer_idx} slab geometry {(b_w1, b_w2, b_w1s, b_w2s, slab_bytes)} "
                f"differs from layer 0 {(self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes)}"
            )
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )

        live_scales_cpu = {
            "a1_gscale": _normalize_expert_scale_cpu(impl.a1_gscale, num_experts=E, name="a1_gscale"),
            "w1_alphas": _normalize_expert_scale_cpu(impl.w1_alphas, num_experts=E, name="w1_alphas"),
            "a2_gscale": _normalize_expert_scale_cpu(impl.a2_gscale, num_experts=E, name="a2_gscale"),
            "w2_alphas": _normalize_expert_scale_cpu(impl.w2_alphas, num_experts=E, name="w2_alphas"),
        }
        if self._canonical_mode and self._cached_scales_cpu is not None:
            cached_l = self._cached_scales_cpu[layer_idx]
            if any(
                not torch.equal(
                    live_scales_cpu[key],
                    _normalize_expert_scale_cpu(cached_l[key], num_experts=E, name=key),
                )
                for key in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")
            ):
                self._cached_scales_cpu = None
                self._reuse_existing = False
        if self._canonical_mode or not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append(live_scales_cpu)

        if self._canonical_mode:
            self._pack_canonical_layer(
                layer_idx, w1, w2, w1s, w2s, logical_loader=logical_loader, verify_existing=True,
            )
            global_rec = layer_idx * E
            seg_idx = global_rec // self._atom_recs_per_seg
            base_offset = (global_rec % self._atom_recs_per_seg) * self.layout.atom_bytes
            self._resident_layers.append((prepared, seg_idx, base_offset))
            return seg_idx, base_offset

        if self._reuse_existing:
            assert self._existing_dir_entries is not None
            base_idx = layer_idx * E
            seg_idx, base_offset, first_nbytes = self._existing_dir_entries[base_idx]
            if first_nbytes != slab_bytes or seg_idx >= len(self._seg_paths):
                raise ValueError(f"existing directory entry for layer {layer_idx} has incompatible slab size or segment")
            for e in range(E):
                entry_seg, entry_off, entry_len = self._existing_dir_entries[base_idx + e]
                if entry_seg != seg_idx or entry_off != base_offset + e * slab_bytes or entry_len != slab_bytes:
                    raise ValueError(
                        f"existing slab directory at layer {layer_idx} expert {e} is not contiguous in segment {seg_idx}"
                    )
            seg_path = self._seg_paths[seg_idx]
            with seg_path.open("rb") as sf:
                sf.seek(base_offset)
                disk_layer = sf.read(E * slab_bytes)
            if len(disk_layer) != E * slab_bytes:
                raise ValueError(
                    f"existing slab segment {seg_path} truncated at layer {layer_idx}"
                )
            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            expected_layer = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            expected_layer[:, 0:b_w1].copy_(w1_cpu)
            expected_layer[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            expected_layer[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            expected_layer[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)
            if bytes(expected_layer.numpy()) != disk_layer:
                raise ValueError(
                    f"existing slab segment {seg_path} does not match resident weights at "
                    f"layer {layer_idx}; use a fresh --offload-extents-dir"
                )
        else:
            if (
                self._cur_seg_file is None
                or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0)
            ):
                self._open_next_segment()
            seg_idx = self._cur_seg_idx
            base_offset = self._cur_seg_offset
            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)
            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((seg_idx, base_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        self._resident_layers.append((prepared, seg_idx, base_offset))
        return seg_idx, base_offset

    def build_strided_initializers(
        self,
        *,
        channel_name: str = "tiered_moe",
        repack_flag: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Build StridedInitializerSpec entries for all attached resident layers."""
        from ignition.preparation.execution import StridedFieldSpec, StridedInitializerSpec

        if not self._resident_layers:
            return ()
        _dir_path, seg_paths, layout = self.finalize()
        E = self.config.num_experts
        b_w1, b_w2, b_w1s, b_w2s = layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s
        specs: list[StridedInitializerSpec] = []

        if self._canonical_mode:
            C = layout.atoms_per_expert
            first_atom = layout.first_atom
            H = self.config.hidden_size
            I_atom = layout.i_atom
            b_half_atom = I_atom * (H // 2)
            b_w2_atom = H * (I_atom // 2)
            atom_bytes = layout.atom_bytes
            sfb_aligned = layout.sfb_aligned_bytes
            W = self.config.world_size
            rank = self.config.rank

            for layer_idx, (prepared, _, _) in enumerate(self._resident_layers):
                impl = prepared._impl
                w1, w2, w1s, w2s = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
                if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
                    raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
                if (
                    int(w1.shape[0]) != E
                    or w1[0].numel() * w1.element_size() != b_w1
                    or w2[0].numel() * w2.element_size() != b_w2
                    or w1s[0].numel() * w1s.element_size() != b_w1s
                    or w2s[0].numel() * w2s.element_size() != b_w2s
                ):
                    raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")

                atom_slices = _segment_slices_for_layer(layer_idx, E, self._atom_recs_per_seg)
                if C == 1:
                    c = first_atom
                    for seg_k, rec_in_seg, e_start, count in atom_slices:
                        seg_path = self._canonical_atom_seg_path(c, seg_k)
                        fields = (
                            StridedFieldSpec(
                                address=int(w1.data_ptr()) + e_start * b_w1,
                                destination_stride=b_w1,
                                source_offset=0,
                                nbytes=2 * b_half_atom,
                            ),
                            StridedFieldSpec(
                                address=int(w2.data_ptr()) + e_start * b_w2,
                                destination_stride=b_w2,
                                source_offset=2 * b_half_atom,
                                nbytes=b_w2_atom,
                            ),
                        )
                        specs.append(
                            StridedInitializerSpec(
                                source_path=str(seg_path.resolve()),
                                source_offset=rec_in_seg * atom_bytes,
                                record_stride=atom_bytes,
                                record_count=count,
                                fields=fields,
                                payload_name=f"shard-{c:02d}/extents-experts-seg-{seg_k:03d}",
                            )
                        )
                else:
                    row_bytes_atom = I_atom // 2
                    row_bytes_local = C * row_bytes_atom
                    for j in range(C):
                        c = first_atom + j
                        for seg_k, rec_in_seg, e_start, count in atom_slices:
                            seg_path = self._canonical_atom_seg_path(c, seg_k)
                            fields = (
                                StridedFieldSpec(
                                    address=int(w1.data_ptr()) + e_start * b_w1 + j * b_half_atom,
                                    destination_stride=b_w1,
                                    source_offset=0,
                                    nbytes=b_half_atom,
                                ),
                                StridedFieldSpec(
                                    address=int(w1.data_ptr()) + e_start * b_w1 + (C + j) * b_half_atom,
                                    destination_stride=b_w1,
                                    source_offset=b_half_atom,
                                    nbytes=b_half_atom,
                                ),
                                StridedFieldSpec(
                                    address=int(w2.data_ptr()) + e_start * b_w2 + j * row_bytes_atom,
                                    destination_stride=b_w2,
                                    source_offset=2 * b_half_atom,
                                    nbytes=row_bytes_atom,
                                    inner_count=H,
                                    inner_source_stride=row_bytes_atom,
                                    inner_destination_stride=row_bytes_local,
                                ),
                            )
                            specs.append(
                                StridedInitializerSpec(
                                    source_path=str(seg_path.resolve()),
                                    source_offset=rec_in_seg * atom_bytes,
                                    record_stride=atom_bytes,
                                    record_count=count,
                                    fields=fields,
                                    payload_name=f"shard-{c:02d}/extents-experts-seg-{seg_k:03d}",
                                )
                            )

                sfb_slices = _segment_slices_for_layer(layer_idx, E, self._sfb_recs_per_seg)
                for seg_k, rec_in_seg, e_start, count in sfb_slices:
                    seg_path = self._sfb_seg_path(seg_k)
                    fields = (
                        StridedFieldSpec(
                            address=int(w1s.data_ptr()) + e_start * b_w1s,
                            destination_stride=b_w1s,
                            source_offset=0,
                            nbytes=b_w1s,
                        ),
                        StridedFieldSpec(
                            address=int(w2s.data_ptr()) + e_start * b_w2s,
                            destination_stride=b_w2s,
                            source_offset=b_w1s,
                            nbytes=b_w2s,
                        ),
                    )
                    specs.append(
                        StridedInitializerSpec(
                            source_path=str(seg_path.resolve()),
                            source_offset=rec_in_seg * sfb_aligned,
                            record_stride=sfb_aligned,
                            record_count=count,
                            fields=fields,
                            payload_name=f"tp{W}/rank-{rank}/extents-experts-sfb-{seg_k:03d}",
                        )
                    )
            if repack_flag is not None:
                if (
                    repack_flag.dtype != torch.int32
                    or repack_flag.numel() != 1
                    or not repack_flag.is_contiguous()
                ):
                    raise ValueError(
                        "repack_flag must be a contiguous 1-element int32 tensor"
                    )
                flag_bytes = struct.pack("<I", 1)
                flag_path = self.shared_base_dir / "w4a8_repack_flag.bin"
                if not flag_path.exists() or flag_path.read_bytes() != flag_bytes:
                    _write_bytes_atomic(flag_path, flag_bytes)
                specs.append(
                    StridedInitializerSpec(
                        source_path=str(flag_path.resolve()),
                        source_offset=0,
                        record_stride=4,
                        record_count=1,
                        fields=(
                            StridedFieldSpec(
                                address=int(repack_flag.data_ptr()),
                                destination_stride=4,
                                source_offset=0,
                                nbytes=4,
                            ),
                        ),
                        payload_name="shared/w4a8-repack-flag",
                    )
                )
            return tuple(specs)

        for layer_idx, (prepared, seg_idx, base_offset) in enumerate(self._resident_layers):
            impl = prepared._impl
            w1, w2, w1s, w2s = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
            if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
                raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
            if (
                int(w1.shape[0]) != E
                or w1[0].numel() * w1.element_size() != b_w1
                or w2[0].numel() * w2.element_size() != b_w2
                or w1s[0].numel() * w1s.element_size() != b_w1s
                or w2s[0].numel() * w2s.element_size() != b_w2s
            ):
                raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")
            fields = (
                StridedFieldSpec(address=int(w1.data_ptr()), destination_stride=b_w1, source_offset=0, nbytes=b_w1),
                StridedFieldSpec(address=int(w2.data_ptr()), destination_stride=b_w2, source_offset=b_w1, nbytes=b_w2),
                StridedFieldSpec(
                    address=int(w1s.data_ptr()),
                    destination_stride=b_w1s,
                    source_offset=b_w1 + b_w2,
                    nbytes=b_w1s,
                ),
                StridedFieldSpec(
                    address=int(w2s.data_ptr()),
                    destination_stride=b_w2s,
                    source_offset=b_w1 + b_w2 + b_w1s,
                    nbytes=b_w2s,
                ),
            )
            specs.append(
                StridedInitializerSpec(
                    source_path=str(seg_paths[seg_idx].resolve()),
                    source_offset=base_offset,
                    record_stride=layout.slab_bytes,
                    record_count=E,
                    fields=fields,
                    payload_name=f"extents-{channel_name}-seg-{seg_idx}",
                )
            )
        return tuple(specs)

    def _finalize_canonical(self) -> tuple[Path, tuple[Path, ...], ExpertSlabLayout]:
        assert self.layout is not None
        layout = self.layout
        L, E = self.config.num_layers, self.config.num_experts
        total_recs = L * E
        C = layout.atoms_per_expert
        first_atom = layout.first_atom
        my_atoms = tuple(range(first_atom, first_atom + C))
        atom_counts = self._expected_segment_record_counts(self._atom_recs_per_seg)
        sfb_counts = self._expected_segment_record_counts(self._sfb_recs_per_seg)
        num_atom_segs = len(atom_counts)
        num_sfb_segs = len(sfb_counts)

        # 1. Close and verify all newly written canonical atom and SFB writers before publishing anything.
        pending_atom_pubs: list[tuple[int, Path, str, Path]] = []
        for c in my_atoms:
            if not self._atom_reuse[c]:
                writer = self._atom_writers[c]
                writer.close()
                if writer.total_recs != total_recs or len(writer.segment_digests) != num_atom_segs:
                    raise RuntimeError(
                        f"canonical atom {c} wrote {writer.total_recs} records across "
                        f"{len(writer.segment_digests)} segments, expected {total_recs} across {num_atom_segs}"
                    )
                if len(self._atom_layer_sha256[c]) != L:
                    raise RuntimeError(
                        f"canonical atom {c} recorded {len(self._atom_layer_sha256[c])} layer digests, expected {L}"
                    )
                assert writer.staging_dir is not None
                for k, rec_count in enumerate(atom_counts):
                    staged_seg = writer.staging_dir / f"atom_{c:02d}_seg_{k:03d}.bin"
                    if not staged_seg.is_file() or staged_seg.stat().st_size != rec_count * layout.atom_bytes:
                        raise RuntimeError(f"staged canonical atom segment {staged_seg} has unexpected size")
                pub_dir_name = f"atom_{c:02d}_{self._gen_id}"
                pending_atom_pubs.append((c, writer.staging_dir, pub_dir_name, self.canonical_dir / pub_dir_name))

        pending_sfb_pub: tuple[Path, str, Path] | None = None
        if not self._sfb_reuse:
            self._sfb_writer.close()
            if self._sfb_writer.total_recs != total_recs or len(self._sfb_writer.segment_digests) != num_sfb_segs:
                raise RuntimeError(
                    f"canonical SFB wrote {self._sfb_writer.total_recs} records across "
                    f"{len(self._sfb_writer.segment_digests)} segments, expected {total_recs} across {num_sfb_segs}"
                )
            if len(self._sfb_layer_sha256) != L:
                raise RuntimeError(
                    f"canonical SFB recorded {len(self._sfb_layer_sha256)} layer digests, expected {L}"
                )
            assert self._sfb_writer.staging_dir is not None
            for k, rec_count in enumerate(sfb_counts):
                staged_seg = self._sfb_writer.staging_dir / f"sfb_seg_{k:03d}.bin"
                if not staged_seg.is_file() or staged_seg.stat().st_size != rec_count * layout.sfb_aligned_bytes:
                    raise RuntimeError(f"staged canonical SFB segment {staged_seg} has unexpected size")
            pub_sfb_name = f"sfb_{self._gen_id}"
            pending_sfb_pub = (self._sfb_writer.staging_dir, pub_sfb_name, self.sfb_dir / pub_sfb_name)

        # 2. Build and stage directory.bin + layer_scales.pt into an isolated rank staging directory
        #    before replacing any live manifest so an error leaves every previous generation untouched.
        need_rank_publish = (not self._reuse_existing) or (
            len(self._scales_to_save) == L and self._cached_scales_cpu is None
        )
        rank_staging_dir: Path | None = None
        dir_sha: str | None = None
        scales_sha: str | None = None
        if need_rank_publish:
            dir_buf = bytearray(total_recs * (C + 1) * 24)
            pos = 0
            atom_bytes = layout.atom_bytes
            sfb_bytes = layout.sfb_aligned_bytes
            sfb_seg_base = C * num_atom_segs
            for idx in range(total_recs):
                ak = idx // self._atom_recs_per_seg
                a_off = (idx % self._atom_recs_per_seg) * atom_bytes
                for j in range(C):
                    struct.pack_into("<IIQQ", dir_buf, pos, j * num_atom_segs + ak, 0, a_off, atom_bytes)
                    pos += 24
                sk = idx // self._sfb_recs_per_seg
                s_off = (idx % self._sfb_recs_per_seg) * sfb_bytes
                struct.pack_into("<IIQQ", dir_buf, pos, sfb_seg_base + sk, 0, s_off, sfb_bytes)
                pos += 24
            dir_bytes = bytes(dir_buf)
            dir_sha = hashlib.sha256(dir_bytes).hexdigest()

            rank_staging_dir = self.extents_dir / f".staging_{self._gen_id}"
            self._rank_staging_dir = rank_staging_dir
            rank_staging_dir.mkdir(parents=True, exist_ok=True)
            _write_bytes_atomic(rank_staging_dir / "directory.bin", dir_bytes)

            scales_layers = (
                self._scales_to_save
                if len(self._scales_to_save) == L
                else self._cached_scales_cpu
            )
            if scales_layers is not None and len(scales_layers) == L:
                scales_sha = _save_torch_atomic(
                    rank_staging_dir / "layer_scales.pt",
                    {
                        "version": SCALES_CACHE_VERSION,
                        "generation": self._gen_id,
                        "checkpoint_key": self.config.checkpoint_key,
                        "a4_prefill_scales": layout.template_a4_prefill_scales,
                        "num_experts": self.config.num_experts,
                        "layers": scales_layers,
                    },
                )

        # 3. Promote staged generation directories to immutable paths, then atomically swap manifests.
        old_dirs_to_cleanup: list[tuple[Path, Path]] = []
        for c, staged_dir, pub_dir_name, pub_dir in pending_atom_pubs:
            staged_dir.replace(pub_dir)
            self._atom_writers[c].staging_dir = None
            self._atom_seg_dirs[c] = pub_dir
            self._atom_generations[c] = self._gen_id
            self._atom_seg_sha256[c] = list(self._atom_writers[c].segment_digests)
            _write_json_atomic(
                self._canonical_atom_manifest_path(c),
                {
                    "format": CANONICAL_ATOM_FORMAT,
                    "generation": self._gen_id,
                    "segments_dir": pub_dir_name,
                    "model_tag": self.config.model_tag,
                    "checkpoint_key": self.config.checkpoint_key,
                    "atom_index": c,
                    "lcm_shards": layout.lcm_shards,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "i_atom": layout.i_atom,
                    "atom_bytes": layout.atom_bytes,
                    "records_per_segment": self._atom_recs_per_seg,
                    "segments": [f"atom_{c:02d}_seg_{k:03d}.bin" for k in range(num_atom_segs)],
                    "segment_sha256": self._atom_seg_sha256[c],
                    "layer_sha256": self._atom_layer_sha256[c],
                },
            )
            old_dir = self._atom_old_seg_dirs.get(c)
            if old_dir is not None:
                old_dirs_to_cleanup.append((old_dir, pub_dir))

        if pending_sfb_pub is not None:
            staged_sfb_dir, pub_sfb_name, pub_sfb_dir = pending_sfb_pub
            staged_sfb_dir.replace(pub_sfb_dir)
            self._sfb_writer.staging_dir = None
            self._sfb_seg_dir = pub_sfb_dir
            self._sfb_generation = self._gen_id
            self._sfb_seg_sha256 = list(self._sfb_writer.segment_digests)
            _write_json_atomic(
                self._sfb_manifest_path(),
                {
                    "format": CANONICAL_SFB_FORMAT,
                    "generation": self._gen_id,
                    "segments_dir": pub_sfb_name,
                    "model_tag": self.config.model_tag,
                    "checkpoint_key": self.config.checkpoint_key,
                    "world_size": self.config.world_size,
                    "rank": self.config.rank,
                    "lcm_shards": layout.lcm_shards,
                    "num_layers": L,
                    "num_experts": E,
                    "hidden_size": self.config.hidden_size,
                    "intermediate_size": self.config.intermediate_size,
                    "b_w1s": layout.b_w1s,
                    "b_w2s": layout.b_w2s,
                    "sfb_aligned_bytes": layout.sfb_aligned_bytes,
                    "n64_repack": layout.n64_repack,
                    "records_per_segment": self._sfb_recs_per_seg,
                    "segments": [f"sfb_seg_{k:03d}.bin" for k in range(num_sfb_segs)],
                    "segment_sha256": self._sfb_seg_sha256,
                    "layer_sha256": self._sfb_layer_sha256,
                },
            )
            if self._sfb_old_seg_dir is not None:
                old_dirs_to_cleanup.append((self._sfb_old_seg_dir, pub_sfb_dir))

        seg_paths: list[Path] = []
        seg_names: list[str] = []
        for c in my_atoms:
            for k in range(num_atom_segs):
                seg_paths.append(self._canonical_atom_seg_path(c, k))
                seg_names.append(f"shard-{c:02d}/extents-experts-seg-{k:03d}")
        for k in range(num_sfb_segs):
            seg_paths.append(self._sfb_seg_path(k))
            seg_names.append(
                f"tp{self.config.world_size}/rank-{self.config.rank}/extents-experts-sfb-{k:03d}"
            )
        self._seg_paths = seg_paths
        self._seg_names = seg_names

        if need_rank_publish:
            assert rank_staging_dir is not None and dir_sha is not None
            pub_rank_dir = self.extents_dir / self._gen_id
            rank_staging_dir.replace(pub_rank_dir)
            self._rank_staging_dir = None
            self._dir_path = pub_rank_dir / "directory.bin"
            _write_json_atomic(
                self._manifest_path,
                {
                    "format": CANONICAL_DIR_FORMAT,
                    "generation": self._gen_id,
                    "generation_dir": self._gen_id,
                    "checkpoint_key": self.config.checkpoint_key,
                    "num_layers": L,
                    "num_experts": E,
                    "intermediate_size": self.config.intermediate_size,
                    "rank": self.config.rank,
                    "world_size": self.config.world_size,
                    "lcm_shards": layout.lcm_shards,
                    "atoms_per_expert": C,
                    "atom_bytes": layout.atom_bytes,
                    "sfb_aligned_bytes": layout.sfb_aligned_bytes,
                    "slab_bytes": layout.slab_bytes,
                    "b_w1": layout.b_w1,
                    "b_w2": layout.b_w2,
                    "b_w1s": layout.b_w1s,
                    "b_w2s": layout.b_w2s,
                    "scales_version": SCALES_CACHE_VERSION,
                    "a4_prefill_scales": layout.template_a4_prefill_scales,
                    "dir_sha256": dir_sha,
                    "scales_sha256": scales_sha,
                    "atom_generations": {str(c): self._atom_generations[c] for c in my_atoms},
                    "atom_segment_sha256": {str(c): self._atom_seg_sha256[c] for c in my_atoms},
                    "sfb_generation": self._sfb_generation,
                    "sfb_segment_sha256": self._sfb_seg_sha256,
                    "segment_names": seg_names,
                },
            )
            if self._rank_old_gen_dir is not None:
                old_dirs_to_cleanup.append((self._rank_old_gen_dir, pub_rank_dir))

        # 4. Retire superseded generation directories only after every manifest points to the new generation.
        for old_dir, pub_dir in old_dirs_to_cleanup:
            if old_dir != pub_dir and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), layout

    def finalize(self) -> tuple[Path, tuple[Path, ...], ExpertSlabLayout]:
        """Flush segment files and write the packed 24-byte little-endian directory."""
        if self._finalized:
            assert self.layout is not None
            return self._dir_path, tuple(self._seg_paths), self.layout
        attached = max(len(self.layer_scales), len(self._resident_layers))
        if self.layout is None or attached != self.config.num_layers:
            raise RuntimeError(f"expected {self.config.num_layers} ingested layers, found {attached}")
        if self._canonical_mode:
            return self._finalize_canonical()
        manifest_data = {
            "num_layers": self.config.num_layers,
            "num_experts": self.config.num_experts,
            "intermediate_size": self.config.intermediate_size,
            "rank": self.config.rank,
            "world_size": self.config.world_size,
            "slab_bytes": self.layout.slab_bytes,
            "b_w1": self.layout.b_w1,
            "b_w2": self.layout.b_w2,
            "b_w1s": self.layout.b_w1s,
            "b_w2s": self.layout.b_w2s,
            "scales_version": SCALES_CACHE_VERSION,
            "a4_prefill_scales": self.layout.template_a4_prefill_scales,
            "segments": [p.name for p in self._seg_paths],
        }
        if not self._reuse_existing:
            if self._cur_seg_file is not None:
                self._cur_seg_file.flush()
                self._cur_seg_file.close()
                self._cur_seg_file = None
            with self._dir_path.open("wb") as df:
                for seg_idx, rel_off, nbytes in self._dir_entries:
                    df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
            self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        if len(self._scales_to_save) == self.config.num_layers:
            torch.save(
                {
                    "version": SCALES_CACHE_VERSION,
                    "a4_prefill_scales": self.layout.template_a4_prefill_scales,
                    "num_experts": self.config.num_experts,
                    "layers": self._scales_to_save,
                },
                self._scales_path,
            )
            if self._reuse_existing:
                self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.layout

    def close(self) -> None:
        """Close any open segment files and discard unpublished staging directories on early failure."""
        if self._cur_seg_file is not None:
            try:
                self._cur_seg_file.close()
            finally:
                self._cur_seg_file = None
        for writer in self._atom_writers.values():
            writer.cleanup()
        self._sfb_writer.cleanup()
        if self._rank_staging_dir is not None and self._rank_staging_dir.exists():
            shutil.rmtree(self._rank_staging_dir, ignore_errors=True)
            self._rank_staging_dir = None
