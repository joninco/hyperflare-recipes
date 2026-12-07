# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA kernel, b12x W4A8 MoE parity, and ABI v1 state-machine tests for canonical MXFP4 offload."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA canonical MXFP4 offload tests", allow_module_level=True)

from b12x.moe import fused_moe as moe
from b12x.sequence import MappedHostAllocation
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.packer import (
    TieredExpertExtentPacker,
    TieredMoeConfig,
    repack_w4a8_weight,
)
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

ABI_VERSION = 1
OPCODE_DISK_TO_HOST = 1
OPCODE_HOST_TO_DEV = 2
OPCODE_DISK_TO_DEV = 3
OPCODE_DEV_TO_HOST = 5
STATE_RUNNING = 1
STATE_STOPPED = 2
FLAG_DEVICE_COMPLETIONS = 1 << 0
BOUNCE_HOST_OFFSET = (1 << 64) - 1

RAM_FMT_RAW = 0
RAM_FMT_CANONICAL = 1

HEADER_FMT = "<IIIIIIQQQQQ"  # 64 bytes (cache line 0)
CMD_FMT = "<IIIIQQQQQQ"  # 64 bytes per ring entry


class _CanonicalHostTransferWorker:
    """In-process Helios AsyncTransfer ABI v1 worker serving multi-extent directory.bin + segment files."""

    def __init__(
        self,
        *,
        control: MappedHostAllocation,
        device_pool: torch.Tensor,
        device_completions: torch.Tensor,
        dir_path: Path,
        seg_paths: tuple[Path, ...],
        host_pool_bytes: int,
        ring_capacity: int,
        completion_slots: int,
        use_device_completions: bool = True,
        reverse_group_order: bool = False,
        delay_last_s: float = 0.0,
        initial_ring_pos: int = 0,
    ) -> None:
        self.control = control
        self.host_buf = control.host_view.numpy()
        self.device_pool = device_pool
        self.device_completions = device_completions
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.use_device_completions = use_device_completions
        self.reverse_group_order = reverse_group_order
        self.delay_last_s = delay_last_s
        self.initial_ring_pos = initial_ring_pos
        self.device = device_pool.device

        raw_dir = dir_path.read_bytes()
        self.dir_entries: list[tuple[int, int, int]] = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", raw_dir)
        ]
        self.segments: list[torch.Tensor] = [
            torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.uint8).clone().pin_memory()
            for p in seg_paths
        ]
        self.host_pool = torch.zeros((max(host_pool_bytes, 4096),), dtype=torch.uint8, pin_memory=True)
        self._signal_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self.commands_seen: list[tuple[int, int, int, int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        flags = FLAG_DEVICE_COMPLETIONS if use_device_completions else 0
        struct.pack_into(
            HEADER_FMT,
            self.host_buf,
            0,
            ABI_VERSION,
            flags,
            ring_capacity,
            completion_slots,
            len(self.dir_entries),
            4096,
            device_pool.data_ptr(),
            device_pool.numel() * device_pool.element_size(),
            host_pool_bytes,
            device_completions.data_ptr() if use_device_completions else 0,
            0,
        )
        struct.pack_into("<Q", self.host_buf, 64, initial_ring_pos)  # cmd_tail
        struct.pack_into("<Q", self.host_buf, 72, 1)  # active_epoch
        struct.pack_into("<QII", self.host_buf, 128, initial_ring_pos, STATE_RUNNING, 0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def set_worker_state(self, state: int) -> None:
        struct.pack_into("<I", self.host_buf, 136, state)

    def wait_idle(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            (head,) = struct.unpack_from("<Q", self.host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("host transfer worker did not drain queued commands in time")

    def _read_extent(self, extent_id: int, nbytes: int) -> torch.Tensor:
        seg_idx, rel_off, ent_bytes = self.dir_entries[extent_id]
        assert nbytes <= ent_bytes, f"extent {extent_id}: requested {nbytes} > entry {ent_bytes}"
        return self.segments[seg_idx][rel_off : rel_off + nbytes]

    def _execute_one(
        self,
        copy_stream: torch.cuda.Stream,
        flat_dev: torch.Tensor,
        comp_offset: int,
        cmd: tuple[int, int, int, int, int, int, int],
    ) -> None:
        opcode, extent_id, comp_slot, host_off, dev_off, nbytes, signal_value = cmd
        if opcode == OPCODE_DISK_TO_HOST:
            src = self._read_extent(extent_id, nbytes)
            self.host_pool[host_off : host_off + nbytes].copy_(src)
        elif opcode == OPCODE_HOST_TO_DEV:
            with torch.cuda.stream(copy_stream):
                flat_dev[dev_off : dev_off + nbytes].copy_(
                    self.host_pool[host_off : host_off + nbytes], non_blocking=True,
                )
            copy_stream.synchronize()
        elif opcode == OPCODE_DISK_TO_DEV:
            src = self._read_extent(extent_id, nbytes)
            if host_off != BOUNCE_HOST_OFFSET:
                self.host_pool[host_off : host_off + nbytes].copy_(src)
            with torch.cuda.stream(copy_stream):
                flat_dev[dev_off : dev_off + nbytes].copy_(src, non_blocking=True)
            copy_stream.synchronize()
        elif opcode == OPCODE_DEV_TO_HOST:
            with torch.cuda.stream(copy_stream):
                tmp = flat_dev[dev_off : dev_off + nbytes].clone()
            copy_stream.synchronize()
            self.host_pool[host_off : host_off + nbytes].copy_(tmp.cpu())
        else:
            raise AssertionError(f"unexpected opcode {opcode}")

        if self.use_device_completions:
            self._signal_buf[0] = signal_value
            with torch.cuda.stream(copy_stream):
                self.device_completions[comp_slot : comp_slot + 1].copy_(self._signal_buf, non_blocking=True)
            copy_stream.synchronize()
        else:
            struct.pack_into("<Q", self.host_buf, comp_offset + comp_slot * 8, signal_value)

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        copy_stream = torch.cuda.Stream(device=self.device)
        head = self.initial_ring_pos
        mask = self.ring_capacity - 1
        comp_offset = 256 + self.ring_capacity * 64
        flat_dev = self.device_pool.view(-1)

        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            batch: list[tuple[int, int, int, int, int, int, int]] = []
            while head < tail:
                slot_off = 256 + (head & mask) * 64
                (
                    opcode,
                    _prio,
                    extent_id,
                    comp_slot,
                    host_off,
                    dev_off,
                    nbytes,
                    _epoch,
                    signal_value,
                    _res,
                ) = struct.unpack_from(CMD_FMT, self.host_buf, slot_off)
                cmd = (opcode, extent_id, comp_slot, host_off, dev_off, nbytes, signal_value)
                self.commands_seen.append(cmd)
                batch.append(cmd)
                head += 1

            if self.reverse_group_order and len(batch) > 1:
                # Reorder contiguous commands that share one signal_value (atom C first, atom 0 last).
                idx = 0
                while idx < len(batch):
                    end = idx + 1
                    while end < len(batch) and batch[end][6] == batch[idx][6]:
                        end += 1
                    group = list(reversed(batch[idx:end]))
                    for pos, cmd in enumerate(group):
                        if pos == len(group) - 1 and self.delay_last_s > 0.0 and len(group) > 1:
                            time.sleep(self.delay_last_s)
                        self._execute_one(copy_stream, flat_dev, comp_offset, cmd)
                    idx = end
            else:
                for cmd in batch:
                    self._execute_one(copy_stream, flat_dev, comp_offset, cmd)
            struct.pack_into("<Q", self.host_buf, 128, head)


def _alloc_canonical_harness(
    *,
    device: torch.device,
    L: int,
    E: int,
    slab_bytes: int,
    vram_slots: int,
    s_active: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    ring_capacity: int = 64,
    completion_slots: int = 256,
):
    total_exp = L * E
    control_bytes = 256 + ring_capacity * 64 + completion_slots * 8
    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    device_pool = torch.zeros((vram_slots, slab_bytes), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((completion_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)
    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    state = [
        control.device_view,                                                   # 0
        dev_comp,                                                              # 1
        dir_meta,                                                              # 2
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 3: vram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 4: ram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 5: inflight_slot
        torch.zeros((total_exp,), dtype=torch.int32, device=device),           # 6: inflight_is_bypass
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 7: inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 8: inflight_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 9: ram_inflight_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 10: ram_inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 11: ram_inflight_cookie
        torch.zeros((total_exp,), dtype=torch.int32, device=device),           # 12: admit_score
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 13: vram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 14: vram_last_use
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 15: vram_pin_step
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 16: vram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 17: vram_slot_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 18: ram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 19: ram_last_use
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),        # 20: ram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),           # 21: ram_slot_cookie
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 22: vram_slot_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 23: ram_slot_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 24: inflight_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 25: ram_inflight_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 26: ram_slot_format
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),           # 27: vram_slot_needs_unpack
    ]
    active = [
        torch.zeros((1,), dtype=torch.int32, device=device),                   # 0: active_count
        torch.zeros((s_active,), dtype=torch.int32, device=device),            # 1: active_expert_ids
        torch.zeros((s_active,), dtype=torch.int32, device=device),            # 2: gather_src_slots
        torch.full((s_active,), -1, dtype=torch.int32, device=device),         # 3: wait_comp_slots
        torch.zeros((s_active,), dtype=torch.int64, device=device),            # 4: wait_cookies
        torch.zeros((s_active,), dtype=torch.uint8, device=device),            # 5: wait_n_cmds
    ]
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    return control, device_pool, status_out, layer_weights, priority_order, state, active, staging


def _make_b12x_w4a8_layer(
    *,
    device: torch.device,
    E: int,
    H: int,
    I_local: int,
    seed: int,
    swiglu_limit: float | None = 10.0,
) -> tuple[moe.PreparedExperts, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    w13_logical = torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_logical = torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_scales = torch.randint(120, 132, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device, generator=gen)
    w2_scales = torch.randint(120, 132, (E, H, I_local // 32), dtype=torch.uint8, device=device, generator=gen)
    ones = torch.ones((E,), dtype=torch.float32, device=device)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=swiglu_limit,
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    packed = moe.PackedWeights(
        w13=w13_logical.clone(),
        w2=w2_logical.clone(),
        w13_block_scales=w13_scales.clone(),
        w2_block_scales=w2_scales.clone(),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    prepared = moe.prepare_weights(plan=plan, weights=packed)
    return prepared, w13_logical, w2_logical, w13_scales, w2_scales


def _build_canonical_pack_for_layers(
    tmp_path: Path,
    layers: list[moe.PreparedExperts],
    *,
    H: int,
    I_local: int,
    world_size: int,
    rank: int = 0,
    lcm_shards: int = 4,
    top_k: int = 2,
    canonical_segment_max_bytes: int | None = None,
) -> tuple[TieredExpertExtentPacker, Path, tuple[Path, ...]]:
    L = len(layers)
    E = int(layers[0].num_experts)
    cfg = TieredMoeConfig(
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_local,
        top_k=top_k,
        extents_dir=tmp_path / f"tp{world_size}_rank{rank}",
        predictor_mode="none",
        s_active_decode=min(E, 16),
        s_active_prefill=min(E, 16),
        router_score_mode="sqrtsoftplus",
        rank=rank,
        world_size=world_size,
        lcm_shards=lcm_shards,
        shared_base_dir=tmp_path,
        model_tag="deepseek41",
    )
    kwargs = {}
    if canonical_segment_max_bytes is not None:
        kwargs["canonical_segment_max_bytes"] = canonical_segment_max_bytes
    packer = TieredExpertExtentPacker(cfg, **kwargs)
    for l, prepared in enumerate(layers):
        packer.ingest_layer(l, prepared, device=prepared._impl.w1_fp4.device)
    dir_path, seg_paths, _layout = packer.finalize()
    return packer, dir_path, seg_paths


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("tiered_moe_canonical_cuda_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


@pytest.mark.parametrize(
    ("world_size", "intermediate_size", "expected_c", "expect_n64"),
    [
        (4, 576, 1, True),    # TP4: partial N-tail (576 % 128 == 64) and K-tail (576 % 128 == 64)
        (2, 1152, 2, False),  # TP2: C=2 atoms, 256x128 tile rp layout
        (1, 2304, 4, False),  # TP1: C=4 atoms, 256x128 tile rp layout
    ],
)
def test_cuda_unpack_w4a8_kernels_bit_exact_vs_b12x(
    tmp_path: Path,
    kernel_mod,
    world_size: int,
    intermediate_size: int,
    expected_c: int,
    expect_n64: bool,
):
    device = torch.device("cuda:0")
    mod = kernel_mod
    H, E = 5120, 4
    prepared, w13_logical, w2_logical, _, _ = _make_b12x_w4a8_layer(
        device=device, E=E, H=H, I_local=intermediate_size, seed=100 + world_size,
    )
    impl = prepared._impl
    assert bool(impl.representation.value.n64_repack) is expect_n64
    ref_w1 = impl.w1_fp4.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w2 = impl.w2_fp4.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w1s = impl.w1_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w2s = impl.w2_blockscale.contiguous().view(torch.uint8).reshape(E, -1)

    packer, dir_path, seg_paths = _build_canonical_pack_for_layers(
        tmp_path, [prepared], H=H, I_local=intermediate_size, world_size=world_size,
    )
    layout = packer.layout
    assert layout is not None and packer.uses_canonical_atoms is True
    assert layout.atoms_per_expert == expected_c
    assert layout.n64_repack is expect_n64
    assert layout.i_atom == 576
    C = layout.atoms_per_expert
    slab_bytes = layout.slab_bytes
    atom_bytes = layout.atom_bytes
    sfb_bytes = layout.sfb_aligned_bytes
    b_w1, b_w2, b_w1s, b_w2s = layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s

    # Assemble raw canonical slabs [atom_0..atom_{C-1}, sfb] from directory.bin + segment files.
    entries = list(struct.iter_unpack("<IIQQ", dir_path.read_bytes()))
    seg_bytes = [p.read_bytes() for p in seg_paths]
    raw_slabs = torch.zeros((E, slab_bytes), dtype=torch.uint8)
    for e in range(E):
        for j in range(C):
            seg_i, _pad, rel_off, nb = entries[e * (C + 1) + j]
            raw_slabs[e, j * atom_bytes : j * atom_bytes + nb] = torch.frombuffer(
                bytearray(seg_bytes[seg_i][rel_off : rel_off + nb]), dtype=torch.uint8,
            )
        seg_i, _pad, rel_off, nb = entries[e * (C + 1) + C]
        raw_slabs[e, C * atom_bytes : C * atom_bytes + nb] = torch.frombuffer(
            bytearray(seg_bytes[seg_i][rel_off : rel_off + nb]), dtype=torch.uint8,
        )
    raw_slabs_gpu = raw_slabs.to(device)

    # 1. Direct tiered_moe_unpack_w4a8_from_atoms matches b12x bit-for-bit.
    out_w1 = torch.empty((E, b_w1), dtype=torch.uint8, device=device)
    out_w2 = torch.empty((E, b_w2), dtype=torch.uint8, device=device)
    mod.tiered_moe_unpack_w4a8_from_atoms(
        raw_slabs_gpu, out_w1, out_w2, slab_bytes, C, atom_bytes, H, layout.i_atom, int(expect_n64),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_w1, ref_w1)
    assert torch.equal(out_w2, ref_w2)

    # 2. tiered_moe_wait_and_gather: gather_or_unpack + writeback + clear_unpacked_flags.
    control, device_pool, status_out, layer_weights, priority_order, state, active, staging = _alloc_canonical_harness(
        device=device, L=1, E=E, slab_bytes=slab_bytes, vram_slots=E, s_active=E,
        b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
    )
    try:
        state[2][0] = 1   # live
        state[2][12] = 0  # non-full-resident so vram_slot_needs_unpack is honored
        device_pool.copy_(raw_slabs_gpu)
        sfb_before = device_pool[:, C * atom_bytes : C * atom_bytes + sfb_bytes].clone()
        state[27][:E].fill_(1)  # vram_slot_needs_unpack = 1
        active[0][0] = E
        active[1][:E].copy_(torch.arange(E, dtype=torch.int32, device=device))
        active[2][:E].copy_(torch.arange(E, dtype=torch.int32, device=device))
        active[3][:E].fill_(-1)
        layer_scales = (impl.a1_gscale, impl.w1_alphas, impl.a2_gscale, impl.w2_alphas)

        mod.tiered_moe_wait_and_gather(
            state[0], state[1], state[2], device_pool,
            state[3], state[4], state[5], state[6], state[9], state[10],
            state[13], state[16], state[18], state[20],
            active[0], active[1], active[2], active[3], active[4],
            *staging, *layer_scales,
            0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            state[22], state[23], state[24], state[25], state[27], active[5],
            C, atom_bytes, sfb_bytes, H, layout.i_atom, int(expect_n64),
        )
        torch.cuda.synchronize(device)

        assert torch.equal(staging[0], ref_w1)
        assert torch.equal(staging[1], ref_w2)
        assert torch.equal(staging[2], ref_w1s)
        assert torch.equal(staging[3], ref_w2s)
        # SFB region at [C * atom_bytes .. C * atom_bytes + sfb_bytes) must remain 100% untouched!
        assert torch.equal(device_pool[:, C * atom_bytes : C * atom_bytes + sfb_bytes], sfb_before)
        # device_pool[0..b_w1+b_w2) now holds written-back unpacked W4A8 weights and flag cleared to 0.
        assert torch.equal(device_pool[:, 0:b_w1], ref_w1)
        assert torch.equal(device_pool[:, b_w1 : b_w1 + b_w2], ref_w2)
        assert state[27][:E].cpu().tolist() == [0] * E

        # Re-running wait_and_gather with needs_unpack == 0 must gather directly without re-unpacking.
        for s_buf in staging[:4]:
            s_buf.zero_()
        mod.tiered_moe_wait_and_gather(
            state[0], state[1], state[2], device_pool,
            state[3], state[4], state[5], state[6], state[9], state[10],
            state[13], state[16], state[18], state[20],
            active[0], active[1], active[2], active[3], active[4],
            *staging, *layer_scales,
            0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            state[22], state[23], state[24], state[25], state[27], active[5],
            C, atom_bytes, sfb_bytes, H, layout.i_atom, int(expect_n64),
        )
        torch.cuda.synchronize(device)
        assert torch.equal(staging[0], ref_w1)
        assert torch.equal(staging[1], ref_w2)
        assert torch.equal(staging[2], ref_w1s)
        assert torch.equal(staging[3], ref_w2s)

        # 3. tiered_moe_init + tiered_moe_init_unpack_w4a8_kernel end-to-end via live ABI v1 worker.
        device_pool.zero_()
        torch.cuda.synchronize(device)
        worker = _CanonicalHostTransferWorker(
            control=control, device_pool=device_pool, device_completions=state[1],
            dir_path=dir_path, seg_paths=seg_paths, host_pool_bytes=0,
            ring_capacity=64, completion_slots=256, use_device_completions=True,
        )
        worker.start()
        try:
            compute_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    state[0], state[1], state[2], layer_weights, priority_order,
                    *state[3:22], status_out,
                    1, E, slab_bytes, E, E, E, E,
                    state[22], state[23], state[24], state[25], state[26], state[27],
                    device_pool, staging[0], staging[1],
                    C, atom_bytes, sfb_bytes, b_w1, b_w2, H, layout.i_atom, int(expect_n64),
                )
            compute_stream.synchronize()
            assert int(status_out.item()) == 0
            assert state[27][:E].cpu().tolist() == [0] * E
            assert torch.equal(device_pool[:, 0:b_w1], ref_w1)
            assert torch.equal(device_pool[:, b_w1 : b_w1 + b_w2], ref_w2)
            assert torch.equal(device_pool[:, C * atom_bytes : C * atom_bytes + sfb_bytes], sfb_before)
        finally:
            worker.stop()
    finally:
        control.close()

    # 4. Gated tiered_moe_repack_w4a8_resident (repack_needed=0 no-op, repack_needed=1 bit-exact,
    #    finish_w4a8_repack reset, and 4-byte-shifted non-16B-aligned pointer copy-back path).
    w1_work = w13_logical.reshape(E, b_w1).clone()
    w2_work = w2_logical.reshape(E, b_w2).clone()
    scratch = torch.empty((2 * max(b_w1, b_w2),), dtype=torch.uint8, device=device)
    flag_needed = torch.zeros((1,), dtype=torch.int32, device=device)
    flag_ready = torch.zeros((1,), dtype=torch.int32, device=device)
    flag_status = torch.full((1,), -1, dtype=torch.int32, device=device)

    # Flag == 0 must leave tensors 100% untouched.
    mod.tiered_moe_repack_w4a8_resident(
        w1_work, w2_work, scratch, scratch, H, intermediate_size, int(expect_n64), flag_needed,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(w1_work, w13_logical.reshape(E, b_w1))
    assert torch.equal(w2_work, w2_logical.reshape(E, b_w2))

    # Flag == 1 repacks bit-for-bit to match b12x, then finish_w4a8_repack clears flag_needed -> 0.
    flag_needed.fill_(1)
    mod.tiered_moe_repack_w4a8_resident(
        w1_work, w2_work, scratch, scratch, H, intermediate_size, int(expect_n64), flag_needed,
    )
    mod.tiered_moe_finish_w4a8_repack(flag_needed, flag_ready, flag_status)
    torch.cuda.synchronize(device)
    assert torch.equal(w1_work, ref_w1)
    assert torch.equal(w2_work, ref_w2)
    assert int(flag_needed.item()) == 0
    assert int(flag_ready.item()) == 1
    assert int(flag_status.item()) == 0

    # Second replay with flag_needed == 0 must be strictly idempotent.
    mod.tiered_moe_repack_w4a8_resident(
        w1_work, w2_work, scratch, scratch, H, intermediate_size, int(expect_n64), flag_needed,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(w1_work, ref_w1)
    assert torch.equal(w2_work, ref_w2)

    # Non-16-byte-aligned buffer pointer (+4 bytes) exercises the uint32 fallback copy-back path.
    if world_size == 4:
        w1_pad = torch.empty((E * b_w1 + 16,), dtype=torch.uint8, device=device)
        w2_pad = torch.empty((E * b_w2 + 16,), dtype=torch.uint8, device=device)
        w1_unaligned = w1_pad[4 : 4 + E * b_w1].view(E, b_w1)
        w2_unaligned = w2_pad[4 : 4 + E * b_w2].view(E, b_w2)
        assert (w1_unaligned.data_ptr() % 16) == 4
        w1_unaligned.copy_(w13_logical.reshape(E, b_w1))
        w2_unaligned.copy_(w2_logical.reshape(E, b_w2))
        flag_needed.fill_(1)
        mod.tiered_moe_repack_w4a8_resident(
            w1_unaligned, w2_unaligned, scratch, scratch, H, intermediate_size, int(expect_n64), flag_needed,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(w1_unaligned, ref_w1)
        assert torch.equal(w2_unaligned, ref_w2)


@pytest.mark.parametrize(
    ("world_size", "intermediate_size", "expect_n64"),
    [
        (4, 576, True),
        (2, 1152, False),
        (1, 2304, False),
    ],
)
def test_cuda_b12x_w4a8_moe_gemm_numerical_parity_tp4_tp2_tp1(
    tmp_path: Path,
    kernel_cache_dir: Path,
    world_size: int,
    intermediate_size: int,
    expect_n64: bool,
):
    device = torch.device("cuda:0")
    L, E, H, top_k, T = 2, 8, 5120, 2, 4
    torch.manual_seed(300 + world_size)

    ref_layers = [
        _make_b12x_w4a8_layer(
            device=device, E=E, H=H, I_local=intermediate_size, seed=400 + world_size * 10 + l,
        )[0]
        for l in range(L)
    ]
    assert all(bool(layer._impl.representation.value.n64_repack) is expect_n64 for layer in ref_layers)

    cfg = TieredMoeConfig(
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=intermediate_size,
        top_k=top_k,
        extents_dir=tmp_path / f"gemm_tp{world_size}",
        predictor_mode="none",
        s_active_decode=E,
        s_active_prefill=E,
        router_score_mode="sqrtsoftplus",
        rank=0,
        world_size=world_size,
        lcm_shards=4,
        shared_base_dir=tmp_path / f"gemm_shared_tp{world_size}",
        model_tag="deepseek41",
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_layers[l], device=device) for l in range(L)]
    assert packer.uses_canonical_atoms is True

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    biases = tuple(torch.zeros((E,), dtype=torch.float32, device=device) for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=biases,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    # Force partial 3-tier split: bypass=8 + persist=4 (2 per layer), ram=8 (4 per layer) -> disk misses on experts 6,7.
    vram_slots = min(rt.device_pool.shape[0], 12)
    ram_slots = 8
    worker = _CanonicalHostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        dir_path=rt.dir_path,
        seg_paths=rt.seg_paths,
        host_pool_bytes=ram_slots * rt.slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        layout = rt.layout
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, rt.slab_bytes, rt.max_vram_slots, rt.max_ram_slots, E, E,
                rt.vram_slot_n_cmds, rt.ram_slot_n_cmds, rt.inflight_n_cmds, rt.ram_inflight_n_cmds,
                rt.ram_slot_format, rt.vram_slot_needs_unpack,
                rt.device_pool, rt.stg_w1, rt.stg_w2,
                layout.atoms_per_expert, layout.atom_bytes, layout.sfb_aligned_bytes,
                layout.b_w1, layout.b_w2, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        # Route across VRAM-resident (0, 1), RAM-resident (2, 3), and disk-only (6, 7) experts.
        ids = torch.tensor([[0, 6], [1, 7], [2, 6], [3, 7]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 0.75, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint=f"canonical-w4a8-parity-tp{world_size}",
            workload_schema="canonical-w4a8",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    x, ref_layers[l], ids, wts, out_ref, session=session, name=f"ref_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    x, scales[l], ids, wts, out_off, session=session, name=f"off_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                # Run twice: pass 0 hits cold disk/RAM misses (unpacks on the fly); pass 1 hits warm/cached state.
                for _pass_idx in range(2):
                    for k in range(top_k):
                        wts_single = torch.zeros_like(wts)
                        wts_single[:, k] = wts[:, k]
                        with torch.cuda.stream(compute_stream):
                            y_ref_1 = ref_ops[l](x, ids, wts_single).clone()
                            y_ref_1_repeat = ref_ops[l](x, ids, wts_single).clone()
                            y_off_1 = off_ops[l](x, ids, wts_single).clone()
                        compute_stream.synchronize()
                        if expect_n64:
                            # n64_repack materializes the intermediate in b12x -> deterministic 0-ULP bit parity.
                            assert torch.equal(y_ref_1, y_ref_1_repeat)
                            assert torch.equal(y_off_1, y_ref_1), (
                                f"TP{world_size} layer {l} slot {k} single-expert W4A8 mismatch"
                            )
                        else:
                            # Non-n64 b12x W4A8 reduces N128 slices with scatter_add_bf16x2; bound error by
                            # measured reference repeatability rather than assuming bitwise atomicAdd order.
                            ref_norm = y_ref_1.float().norm().clamp_min(1e-6)
                            self_rel_l2 = float((y_ref_1_repeat.float() - y_ref_1.float()).norm().item() / ref_norm.item())
                            off_rel_l2 = float((y_off_1.float() - y_ref_1.float()).norm().item() / ref_norm.item())
                            assert off_rel_l2 <= max(1.5 * self_rel_l2, 1e-3) and off_rel_l2 < 1e-2, (
                                f"TP{world_size} layer {l} slot {k} off_rel_l2={off_rel_l2:.6e} "
                                f"exceeds reference repeatability self_rel_l2={self_rel_l2:.6e}"
                            )
                    with torch.cuda.stream(compute_stream):
                        y_ref = ref_ops[l](x, ids, wts).clone()
                        y_ref_repeat = ref_ops[l](x, ids, wts).clone()
                        y_off = off_ops[l](x, ids, wts).clone()
                    compute_stream.synchronize()
                    ref_full_norm = y_ref.float().norm().clamp_min(1e-6)
                    self_full_rel_l2 = float((y_ref_repeat.float() - y_ref.float()).norm().item() / ref_full_norm.item())
                    rel_l2 = float((y_off.float() - y_ref.float()).norm().item() / ref_full_norm.item())
                    assert rel_l2 <= max(1.5 * self_full_rel_l2, 5e-3) and rel_l2 < 1.2e-2, (
                        f"TP{world_size} layer {l} rel_l2={rel_l2:.6e} "
                        f"exceeds reference repeatability self_rel_l2={self_full_rel_l2:.6e}"
                    )

                    u = int(rt.active_count.item())
                    eids = rt.active_expert_ids[:u].cpu().tolist()
                    assert sorted(eids) == [0, 1, 2, 3, 6, 7]
                    impl = ref_layers[l]._impl
                    for i, e in enumerate(eids):
                        assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                        assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                        assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                        assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
    finally:
        worker.stop()
        rt.close()


@pytest.mark.parametrize("use_device_completions", [True, False])
def test_cuda_abi_v1_ring_wrap_and_out_of_order_completions(
    tmp_path: Path, kernel_mod, use_device_completions: bool,
):
    device = torch.device("cuda:0")
    mod = kernel_mod
    H, I_local, E = 256, 512, 8
    prepared, _, _, _, _ = _make_b12x_w4a8_layer(device=device, E=E, H=H, I_local=I_local, seed=555)
    packer, dir_path, seg_paths = _build_canonical_pack_for_layers(
        tmp_path / f"wrap_dev{int(use_device_completions)}",
        [prepared], H=H, I_local=I_local, world_size=1, lcm_shards=4,
    )
    layout = packer.layout
    assert layout is not None and layout.atoms_per_expert == 4  # C+1 = 5 commands per expert
    C = layout.atoms_per_expert
    ring_cap = 16
    comp_slots = 16
    s_active = 4

    control, device_pool, status_out, layer_weights, priority_order, state, active, staging = _alloc_canonical_harness(
        device=device, L=1, E=E, slab_bytes=layout.slab_bytes, vram_slots=6, s_active=s_active,
        b_w1=layout.b_w1, b_w2=layout.b_w2, b_w1s=layout.b_w1s, b_w2s=layout.b_w2s,
        ring_capacity=ring_cap, completion_slots=comp_slots,
    )
    worker = _CanonicalHostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        dir_path=dir_path, seg_paths=seg_paths, host_pool_bytes=0,
        ring_capacity=ring_cap, completion_slots=comp_slots,
        use_device_completions=use_device_completions,
        reverse_group_order=True,
        delay_last_s=0.006,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:22], status_out,
                1, E, layout.slab_bytes, E, E, s_active, s_active,
                state[22], state[23], state[24], state[25], state[26], state[27],
                device_pool, staging[0], staging[1],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
                layout.b_w1, layout.b_w2, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert int(status_out.item()) == 0
        worker.wait_idle()

        # Position both command ring and completion cursor at 13 (mod 16) so C+1=5 commands wrap 13,14,15,0,1.
        worker.stop()
        tail_now = struct.unpack_from("<Q", control.host_view.numpy(), 64)[0]
        target_tail = ((tail_now // ring_cap) + 1) * ring_cap + 13
        struct.pack_into("<Q", control.host_view.numpy(), 64, target_tail)
        struct.pack_into("<Q", control.host_view.numpy(), 128, target_tail)
        worker.initial_ring_pos = target_tail
        state[2][11] = ((int(state[2][11].item()) // comp_slots) + 1) * comp_slots + 13
        worker._stop.clear()
        worker.set_worker_state(STATE_RUNNING)
        worker.start()

        # Cold miss expert 7 (not preloaded into the 2 persistent VRAM slots).
        assert int(state[3][7].item()) == -1
        r_ids = torch.tensor([[7, 0]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.full_like(r_wts, -1.0)
        impl = prepared._impl
        layer_scales = (impl.a1_gscale, impl.w1_alphas, impl.a2_gscale, impl.w2_alphas)
        cmds_before = len(worker.commands_seen)

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state[:22], r_ids, r_wts, None, out_ids, out_wts, *active[:5],
                0, E, s_active, -1, -1,
                state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active[:5], *staging, *layer_scales,
                0, E, layout.slab_bytes, layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s,
                state[22], state[23], state[24], state[25], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()

        issued = worker.commands_seen[cmds_before:]
        assert len(issued) == C + 1
        assert [c[0] for c in issued] == [OPCODE_DISK_TO_DEV] * (C + 1)
        assert [c[1] for c in issued] == [7 * (C + 1) + j for j in range(C + 1)]
        assert [c[2] for c in issued] == [13, 14, 15, 0, 1]
        assert len({c[6] for c in issued}) == 1
        tail_after = struct.unpack_from("<Q", control.host_view.numpy(), 64)[0]
        assert tail_after == target_tail + C + 1

        # Verify bit-exact unpacked weights for both cold-miss expert 7 and hit expert 0 (no partial-read race!).
        u = int(active[0].item())
        assert u == 2
        eids = active[1][:u].cpu().tolist()
        ref_w1 = impl.w1_fp4.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w2 = impl.w2_fp4.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w1s = impl.w1_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w2s = impl.w2_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
        for pos, e in enumerate(eids):
            assert torch.equal(staging[0][pos], ref_w1[e])
            assert torch.equal(staging[1][pos], ref_w2[e])
            assert torch.equal(staging[2][pos], ref_w1s[e])
            assert torch.equal(staging[3][pos], ref_w2s[e])
    finally:
        worker.stop()
        control.close()


def test_cuda_canonical_format_lifecycle_d2h_h2d_dual_write_and_unused_speculative(
    tmp_path: Path, kernel_mod,
):
    """Exercise every raw<->canonical format transition across VRAM, exclusive RAM, and Disk tiers."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    L, E, H, I_local = 1, 14, 256, 256
    prepared, _, _, _, _ = _make_b12x_w4a8_layer(device=device, E=E, H=H, I_local=I_local, seed=606)
    packer, dir_path, seg_paths = _build_canonical_pack_for_layers(
        tmp_path / "lifecycle", [prepared], H=H, I_local=I_local, world_size=2, lcm_shards=4,
    )
    layout = packer.layout
    assert layout is not None and layout.atoms_per_expert == 2 and layout.n64_repack is False
    C = layout.atoms_per_expert
    s_active = 4
    # vram_slots=12 -> bypass=4, persist vcap=8 (clean_ring=2, v_warm=6 -> experts 0..5 in VRAM, slots 6..7 free).
    # ram_slots=4 -> exclusive RAM rcap=4 (experts 6..9 in RAM with RAM_FMT_RAW; 10..13 disk-only).
    vram_slots = 12
    ram_slots = 4

    control, device_pool, status_out, layer_weights, priority_order, state, active, staging = _alloc_canonical_harness(
        device=device, L=L, E=E, slab_bytes=layout.slab_bytes, vram_slots=vram_slots, s_active=s_active,
        b_w1=layout.b_w1, b_w2=layout.b_w2, b_w1s=layout.b_w1s, b_w2s=layout.b_w2s,
        ring_capacity=128, completion_slots=256,
    )
    impl = prepared._impl
    layer_scales = (impl.a1_gscale, impl.w1_alphas, impl.a2_gscale, impl.w2_alphas)
    ref_w1 = impl.w1_fp4.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w2 = impl.w2_fp4.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w1s = impl.w1_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
    ref_w2s = impl.w2_blockscale.contiguous().view(torch.uint8).reshape(E, -1)

    worker = _CanonicalHostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        dir_path=dir_path, seg_paths=seg_paths, host_pool_bytes=ram_slots * layout.slab_bytes,
        ring_capacity=128, completion_slots=256, use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:22], status_out,
                L, E, layout.slab_bytes, E, E, s_active, s_active,
                state[22], state[23], state[24], state[25], state[26], state[27],
                device_pool, staging[0], staging[1],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
                layout.b_w1, layout.b_w2, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert int(status_out.item()) == 0
        assert int(state[2][17].item()) == 8  # vcap == 8
        assert int(state[2][19].item()) == 4  # rcap == 4
        # Experts 0..5 preloaded and unpacked in VRAM; 6..9 preloaded RAW in RAM.
        assert state[27][:6].cpu().tolist() == [0] * 6
        assert state[26][:4].cpu().tolist() == [RAM_FMT_RAW] * 4

        def demand_only(experts_row: list[int]):
            r_ids = torch.tensor([experts_row], dtype=torch.int32, device=device)
            r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state[:22], r_ids, r_wts, None, out_ids, out_wts, *active[:5],
                    0, E, s_active, -1, -1,
                    state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                    C, layout.atom_bytes, layout.sfb_aligned_bytes,
                )
            compute_stream.synchronize()

        def wait_and_verify():
            for buf in staging[:4]:
                buf.zero_()
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6], state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active[:5], *staging, *layer_scales,
                    0, E, layout.slab_bytes, layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s,
                    state[22], state[23], state[24], state[25], state[27], active[5],
                    C, layout.atom_bytes, layout.sfb_aligned_bytes, H, layout.i_atom, int(layout.n64_repack),
                )
            compute_stream.synchronize()
            u = int(active[0].item())
            eids = active[1][:u].cpu().tolist()
            for pos, e in enumerate(eids):
                assert torch.equal(staging[0][pos], ref_w1[e]), f"w1 mismatch for expert {e}"
                assert torch.equal(staging[1][pos], ref_w2[e]), f"w2 mismatch for expert {e}"
                assert torch.equal(staging[2][pos], ref_w1s[e]), f"w1s mismatch for expert {e}"
                assert torch.equal(staging[3][pos], ref_w2s[e]), f"w2s mismatch for expert {e}"
            return eids

        # --- Lifecycle (d): DISK_TO_HOST (RAM_FMT_RAW) -> HOST_TO_DEV -> unpack + writeback ---
        # Expert 6 starts in RAM with RAM_FMT_RAW; clean ring slot 6 is free; LRU VRAM victim is expert 5 (unpacked).
        cmds_before = len(worker.commands_seen)
        demand_only([6])
        vslot_6 = int(active[2][0].item())
        assert vslot_6 in (6, 7)
        assert int(state[27][vslot_6].item()) == 1  # H2D from RAM_FMT_RAW must request unpack
        wait_and_verify()
        worker.wait_idle()
        assert int(state[27][vslot_6].item()) == 0  # cleared after writeback
        step_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 6 for op, ext, *_ in step_cmds)
        d2h_cmds = [c for c in step_cmds if c[0] == OPCODE_DEV_TO_HOST]
        assert len(d2h_cmds) == 1
        demoted_e = d2h_cmds[0][1]
        assert demoted_e == 5
        rslot_5 = int(state[9][demoted_e].item())  # ram_inflight_slot for demoted victim 5
        assert rslot_5 >= 0
        # Victim 5 was already unpacked in VRAM -> DEV_TO_HOST must tag RAM_FMT_CANONICAL (1).
        assert int(state[26][rslot_5].item()) == RAM_FMT_CANONICAL

        # --- Lifecycle (c): exclusive DEV_TO_HOST (RAM_FMT_CANONICAL) -> warm HOST_TO_DEV skips unpack ---
        cmds_before = len(worker.commands_seen)
        demand_only([5])
        vslot_5_new = int(active[2][0].item())
        assert int(state[27][vslot_5_new].item()) == 0  # MUST stay 0 so gather does NOT double-unpack!
        wait_and_verify()
        worker.wait_idle()
        warm_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 5 for op, ext, *_ in warm_cmds)

        # --- Lifecycle (d2): cold DISK_TO_DEV dual-write (RAM_FMT_RAW) -> unpack -> subsequent H2D unpack ---
        assert int(state[3][10].item()) == -1 and int(state[4][10].item()) == -1
        cmds_before = len(worker.commands_seen)
        demand_only([10])
        bypass_10 = int(active[2][0].item())
        assert int(state[27][bypass_10].item()) == 1
        wait_and_verify()
        worker.wait_idle()
        dual_cmds = worker.commands_seen[cmds_before:]
        assert len(dual_cmds) == C + 1
        assert all(op == OPCODE_DISK_TO_DEV and h_off != BOUNCE_HOST_OFFSET for op, _, _, h_off, *_ in dual_cmds)
        rslot_10 = int(state[4][10].item())
        assert rslot_10 >= 0
        assert int(state[26][rslot_10].item()) == RAM_FMT_RAW

        # Promote expert 10 from RAM (RAM_FMT_RAW) via HOST_TO_DEV -> must set needs_unpack == 1 and unpack bit-exact.
        cmds_before = len(worker.commands_seen)
        demand_only([10])
        vslot_10 = int(active[2][0].item())
        assert int(state[27][vslot_10].item()) == 1
        wait_and_verify()
        worker.wait_idle()
        assert int(state[27][vslot_10].item()) == 0
        assert any(op == OPCODE_HOST_TO_DEV and ext == 10 for op, ext, *_ in worker.commands_seen[cmds_before:])

        # --- Lifecycle (e): unused speculative DISK_TO_DEV demoted via DEV_TO_HOST preserves RAM_FMT_RAW ---
        # Preload cold expert 11 into a persistent VRAM slot WITHOUT gathering it so needs_unpack remains 1,
        # then force exclusive DEV_TO_HOST to demote it and verify its RAM slot stays RAM_FMT_RAW.
        # Put expert 11 into VRAM via direct_prefetch in non-exclusive? Even cleaner: use demand_and_wait
        # (wait_inline=1, NO gather!) after putting expert 11 in RAM first via DISK_TO_DEV dual-write.
        # Step e1: cold dual-write of expert 11 -> RAM slot has RAM_FMT_RAW (without gathering into VRAM cache).
        r_ids_11 = torch.tensor([[11]], dtype=torch.int32, device=device)
        r_wts_11 = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        out_ids_11 = torch.full_like(r_ids_11, -1)
        out_wts_11 = torch.full_like(r_wts_11, -1.0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(
                *state[:22], r_ids_11, r_wts_11, None, out_ids_11, out_wts_11, *active[:5],
                0, E, s_active, -1, -1,
                state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        # Retire expert 11 into RAM, then promote into a persistent VRAM slot WITHOUT gathering (needs_unpack == 1!).
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(
                *state[:22], r_ids_11, r_wts_11, None, out_ids_11, out_wts_11, *active[:5],
                0, E, s_active, -1, -1,
                state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        vslot_11 = int(state[3][11].item())
        assert 0 <= vslot_11 < 8
        assert int(state[27][vslot_11].item()) == 1  # Never gathered -> still raw canonical atoms in VRAM!

        # Make vslot_11 the oldest LRU slot so the next RAM hit's exclusive DEV_TO_HOST demotes expert 11.
        state[14][:8].fill_(10_000)
        state[14][vslot_11] = 1
        state[15][vslot_11] = 0
        # Pick any expert currently residing in RAM (retire any inflight RAM first by inspecting ram_slot/ram_inflight_slot).
        ram_candidates = [e for e in range(E) if int(state[4][e].item()) >= 0 or int(state[9][e].item()) >= 0]
        assert ram_candidates
        ram_hit_e = ram_candidates[0]
        cmds_before = len(worker.commands_seen)
        demand_only([ram_hit_e])
        wait_and_verify()
        worker.wait_idle()
        d2h_11 = [c for c in worker.commands_seen[cmds_before:] if c[0] == OPCODE_DEV_TO_HOST]
        assert len(d2h_11) == 1 and d2h_11[0][1] == 11
        rslot_11_demoted = int(state[9][11].item()) if int(state[9][11].item()) >= 0 else int(state[4][11].item())
        assert rslot_11_demoted >= 0
        # Demoting an unused raw VRAM slot MUST preserve RAM_FMT_RAW (0)!
        assert int(state[26][rslot_11_demoted].item()) == RAM_FMT_RAW

        # Promoting expert 11 back via HOST_TO_DEV must set needs_unpack == 1 and unpack bit-for-bit!
        demand_only([11])
        vslot_11_reloaded = int(active[2][0].item())
        assert int(state[27][vslot_11_reloaded].item()) == 1
        wait_and_verify()
        worker.wait_idle()
        assert int(state[27][vslot_11_reloaded].item()) == 0
    finally:
        worker.stop()
        control.close()


@pytest.mark.parametrize(
    ("world_size", "intermediate_size", "expected_c", "expect_n64"),
    [
        (4, 192, 1, True),
        (2, 384, 2, False),
        (1, 768, 4, False),
    ],
)
def test_cuda_prefill_prefetch_tile_multi_extent_and_demand_hit(
    tmp_path: Path,
    kernel_mod,
    world_size: int,
    intermediate_size: int,
    expected_c: int,
    expect_n64: bool,
):
    device = torch.device("cuda:0")
    mod = kernel_mod
    L, E, H = 1, 8, 256
    prepared, _, _, _, _ = _make_b12x_w4a8_layer(
        device=device, E=E, H=H, I_local=intermediate_size, seed=700 + world_size,
    )
    packer, dir_path, seg_paths = _build_canonical_pack_for_layers(
        tmp_path / f"prefill_tile_tp{world_size}",
        [prepared], H=H, I_local=intermediate_size, world_size=world_size, lcm_shards=4,
    )
    layout = packer.layout
    assert layout is not None and layout.atoms_per_expert == expected_c and layout.n64_repack is expect_n64
    C = layout.atoms_per_expert
    s_active = 4
    # vram_slots=6 -> bypass=4, persist=2 (experts 0,1 in VRAM; tile [4,8) is 100% cold on disk).
    control, device_pool, status_out, layer_weights, priority_order, state, active, staging = _alloc_canonical_harness(
        device=device, L=L, E=E, slab_bytes=layout.slab_bytes, vram_slots=6, s_active=s_active,
        b_w1=layout.b_w1, b_w2=layout.b_w2, b_w1s=layout.b_w1s, b_w2s=layout.b_w2s,
        ring_capacity=128, completion_slots=256,
    )
    worker = _CanonicalHostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        dir_path=dir_path, seg_paths=seg_paths, host_pool_bytes=0,
        ring_capacity=128, completion_slots=256, use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:22], status_out,
                L, E, layout.slab_bytes, E, E, s_active, s_active,
                state[22], state[23], state[24], state[25], state[26], state[27],
                device_pool, staging[0], staging[1],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
                layout.b_w1, layout.b_w2, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert int(status_out.item()) == 0

        route_ids = torch.tensor([[4, 5], [6, 7], [4, 7], [5, 6]], dtype=torch.int32, device=device)
        route_wts = torch.full_like(route_ids, 0.5, dtype=torch.float32)
        cmds_before = len(worker.commands_seen)

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_prefill_prefetch_tile(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                route_ids, None,
                0, E, 4, 8,
                state[22], state[23], state[24], state[25], state[26], state[27],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        worker.wait_idle()

        prefetch_cmds = worker.commands_seen[cmds_before:]
        assert len(prefetch_cmds) == 4 * (C + 1)
        assert all(op == OPCODE_DISK_TO_DEV for op, *_ in prefetch_cmds)
        for e in (4, 5, 6, 7):
            assert int(state[5][e].item()) >= 0
            assert int(state[24][e].item()) == C + 1

        # Next demand_and_remap + wait_and_gather on tile [4, 8) must hit all 4 prefetched experts with zero new I/O.
        cmds_before = len(worker.commands_seen)
        out_ids = torch.full_like(route_ids, -1)
        out_wts = torch.full_like(route_wts, -1.0)
        impl = prepared._impl
        layer_scales = (impl.a1_gscale, impl.w1_alphas, impl.a2_gscale, impl.w2_alphas)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state[:22], route_ids, route_wts, None, out_ids, out_wts, *active[:5],
                0, E, s_active, 4, 8,
                state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active[:5], *staging, *layer_scales,
                0, E, layout.slab_bytes, layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s,
                state[22], state[23], state[24], state[25], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_before

        u = int(active[0].item())
        assert u == 4 and active[1][:u].cpu().tolist() == [4, 5, 6, 7]
        ref_w1 = impl.w1_fp4.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w2 = impl.w2_fp4.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w1s = impl.w1_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
        ref_w2s = impl.w2_blockscale.contiguous().view(torch.uint8).reshape(E, -1)
        for pos, e in enumerate((4, 5, 6, 7)):
            assert torch.equal(staging[0][pos], ref_w1[e])
            assert torch.equal(staging[1][pos], ref_w2[e])
            assert torch.equal(staging[2][pos], ref_w1s[e])
            assert torch.equal(staging[3][pos], ref_w2s[e])
    finally:
        worker.stop()
        control.close()


def test_cuda_fault_injection_worker_stopped_no_corruption_or_hang(tmp_path: Path, kernel_mod):
    """Verify worker_state != STATE_RUNNING causes clean non-blocking failure without poisoning cache metadata."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    L, E, H, I_local = 1, 14, 256, 256
    prepared, _, _, _, _ = _make_b12x_w4a8_layer(device=device, E=E, H=H, I_local=I_local, seed=808)
    packer, dir_path, seg_paths = _build_canonical_pack_for_layers(
        tmp_path / "fault_inject", [prepared], H=H, I_local=I_local, world_size=2, lcm_shards=4,
    )
    layout = packer.layout
    assert layout is not None
    C = layout.atoms_per_expert
    s_active = 4
    vram_slots = 12  # bypass=4, persist=8 (clean_ring=2, v_warm=6) -> exercises exclusive D2H path too
    ram_slots = 4

    control, device_pool, status_out, layer_weights, priority_order, state, active, staging = _alloc_canonical_harness(
        device=device, L=L, E=E, slab_bytes=layout.slab_bytes, vram_slots=vram_slots, s_active=s_active,
        b_w1=layout.b_w1, b_w2=layout.b_w2, b_w1s=layout.b_w1s, b_w2s=layout.b_w2s,
        ring_capacity=64, completion_slots=256,
    )
    worker = _CanonicalHostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        dir_path=dir_path, seg_paths=seg_paths, host_pool_bytes=ram_slots * layout.slab_bytes,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:22], status_out,
                L, E, layout.slab_bytes, E, E, s_active, s_active,
                state[22], state[23], state[24], state[25], state[26], state[27],
                device_pool, staging[0], staging[1],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
                layout.b_w1, layout.b_w2, H, layout.i_atom, int(layout.n64_repack),
            )
        compute_stream.synchronize()
        assert int(status_out.item()) == 0
        worker.wait_idle()

        # Stop the host worker before injecting misses into demand_and_wait, prefill_planner, and predictor_int8.
        worker.stop()
        tail_before = struct.unpack_from("<Q", control.host_view.numpy(), 64)[0]
        snap_indices = (3, 4, 5, 6, 9, 13, 16, 18, 20, 22, 23, 24, 25, 26, 27)
        snapshot = {idx: state[idx].clone() for idx in snap_indices}

        # 1. demand_and_wait on both RAM-hit (6 -> exclusive D2H path) and disk-only miss (12).
        r_ids = torch.tensor([[6, 12]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.full_like(r_wts, -1.0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(
                *state[:22], r_ids, r_wts, None, out_ids, out_wts, *active[:5],
                0, E, s_active, -1, -1,
                state[22], state[23], state[24], state[25], state[26], state[27], active[5],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        assert active[3][:2].cpu().tolist() == [-1, -1]  # wait_comp_slots must NOT publish fake 0
        assert active[4][:2].cpu().tolist() == [0, 0]
        assert active[5][:2].cpu().tolist() == [0, 0]
        assert struct.unpack_from("<Q", control.host_view.numpy(), 64)[0] == tail_before
        for idx, ref_t in snapshot.items():
            assert torch.equal(state[idx], ref_t), f"demand_and_wait poisoned state[{idx}] on stopped worker"

        # 2. prefill_plan + prefill_wave_prepare on cold experts (RAM hit 6 + disk miss 12).
        wave_cap = 2
        expert_tile_base = torch.zeros((E + 1,), dtype=torch.int32, device=device)
        for e in range(E):
            expert_tile_base[e + 1] = expert_tile_base[e] + (1 if e in (6, 12) else 0)
        slot_map = torch.full((E,), -1, dtype=torch.int32, device=device)
        active_flag = torch.full((1,), -1, dtype=torch.int32, device=device)
        cold_experts = torch.zeros((E,), dtype=torch.int32, device=device)
        cold_count = torch.zeros((1,), dtype=torch.int32, device=device)
        wave_slots = torch.full((2 * wave_cap,), 99, dtype=torch.int32, device=device)
        wave_comp = torch.full((2 * wave_cap,), 99, dtype=torch.int32, device=device)
        wave_cookies = torch.full((2 * wave_cap,), 99, dtype=torch.int64, device=device)
        wave_rslots = torch.full((2 * wave_cap,), 99, dtype=torch.int32, device=device)
        wave_n_cmds = torch.full((2 * wave_cap,), 99, dtype=torch.uint8, device=device)

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_prefill_plan(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                expert_tile_base, slot_map, active_flag, cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                0, E, wave_cap,
                state[22], state[23], state[24], state[25], state[26], state[27], wave_n_cmds,
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
            mod.tiered_moe_prefill_wave_prepare(
                state[0], state[1], state[2],
                state[4], state[5], state[6],
                state[13], state[14], state[15], state[16], state[17],
                state[19], state[20], state[21],
                slot_map, active_flag, cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                0, E, 0, wave_cap,
                state[22], state[23], state[24], state[26], state[27], wave_n_cmds,
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        assert int(cold_count.item()) == 2
        assert wave_slots[:2].cpu().tolist() == [-1, -1]
        assert wave_comp[:2].cpu().tolist() == [-1, -1]
        assert wave_n_cmds[:2].cpu().tolist() == [0, 0]
        assert slot_map[6].item() == -1 and slot_map[12].item() == -1
        assert int(active_flag.item()) == 0
        assert struct.unpack_from("<Q", control.host_view.numpy(), 64)[0] == tail_before
        for idx, ref_t in snapshot.items():
            assert torch.equal(state[idx], ref_t), f"prefill_planner poisoned state[{idx}] on stopped worker"

        # 3. predictor_int8 (direct_prefetch on exclusive D2H direct-promotion path + bypass path).
        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([1], dtype=torch.int32, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        w_router = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        bias_dma = torch.full((E,), -10.0, dtype=torch.float32, device=device)
        bias_dma[6] = 10.0   # RAM hit -> triggers exclusive D2H direct-promotion branch (predictor_int8.cu:2979)
        bias_dma[12] = 9.0   # Disk miss -> triggers DISK_TO_DEV branch
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                *state[:22],
                h_in, nv, logits_scratch,
                w_router, bias_dma, 0, 4,
                None, None, -1, 0,
                1, 1, 48,
                state[22], state[23], state[24], state[25], state[26], state[27],
                C, layout.atom_bytes, layout.sfb_aligned_bytes,
            )
        compute_stream.synchronize()
        assert struct.unpack_from("<Q", control.host_view.numpy(), 64)[0] == tail_before
        for idx, ref_t in snapshot.items():
            assert torch.equal(state[idx], ref_t), f"predictor_int8 poisoned state[{idx}] on stopped worker"
    finally:
        worker.stop()
        control.close()
