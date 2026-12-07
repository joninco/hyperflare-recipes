// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Helios AsyncTransfer ABI v1 definitions, command ring staging helpers,
// parallel SMEM reductions, and persistent directory metadata layout.
#pragma once

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tiered_moe {

// ==================== Helios AsyncTransfer ABI v1 (matches helios/src/async_transfer/ring.rs) ====================

constexpr uint32_t ABI_VERSION = 1;
constexpr uint32_t OPCODE_DISK_TO_HOST = 1;
constexpr uint32_t OPCODE_HOST_TO_DEV = 2;
constexpr uint32_t OPCODE_DISK_TO_DEV = 3;
constexpr uint32_t OPCODE_CANCEL_EPOCH = 4;
constexpr uint32_t OPCODE_DEV_TO_HOST = 5;

constexpr uint32_t PRIO_DEMAND = 0;
constexpr uint32_t PRIO_PREFETCH = 1;
constexpr uint32_t PRIO_WARM = 2;

constexpr uint32_t STATE_RUNNING = 1;
constexpr uint32_t FLAG_DEVICE_COMPLETIONS = 1u << 0;
constexpr uint64_t BOUNCE_HOST_OFFSET = 0xffffffffffffffffULL;

constexpr int SMEM_CAP = 1024;
constexpr int MAX_STAGING_SLOTS = 256;

struct alignas(64) ControlHeader {
    // Cache line 0 (0..64): startup geometry populated by Helios before tuning graphs run.
    uint32_t abi_version;
    uint32_t flags;
    uint32_t ring_capacity;
    uint32_t completion_slots;
    uint32_t extent_count;
    uint32_t alignment;
    uint64_t device_pool_base;
    uint64_t device_pool_bytes;
    uint64_t host_pool_bytes;
    uint64_t device_completions_base;
    uint64_t _pad0;
    // Cache line 1 (64..128): GPU producer doorbells.
    uint64_t cmd_tail;
    uint64_t active_epoch;
    uint64_t _pad1[6];
    // Cache line 2 (128..192): host consumer progress and status.
    uint64_t cmd_head;
    uint32_t worker_state;
    uint32_t last_error;
    uint64_t _pad2[6];
    // Cache line 3 (192..256): host telemetry counters.
    uint64_t submitted_cmds;
    uint64_t completed_cmds;
    uint64_t canceled_cmds;
    uint64_t rejected_cmds;
    uint64_t bytes_disk_to_host;
    uint64_t bytes_host_to_dev;
    uint64_t bytes_disk_to_dev;
    uint64_t active_inflight;
};
static_assert(sizeof(ControlHeader) == 256, "ControlHeader ABI size mismatch");

struct alignas(64) TransferCommand {
    uint32_t opcode;
    uint32_t priority;
    uint32_t extent_id;
    uint32_t completion_slot;
    uint64_t host_offset;
    uint64_t device_offset;
    uint64_t nbytes;
    uint64_t epoch;
    uint64_t signal_value;
    uint64_t _reserved;
};
static_assert(sizeof(TransferCommand) == 64, "TransferCommand ABI size mismatch");
static_assert(offsetof(TransferCommand, opcode) == 0, "TransferCommand::opcode offset mismatch");
static_assert(offsetof(TransferCommand, priority) == 4, "TransferCommand::priority offset mismatch");
static_assert(offsetof(TransferCommand, extent_id) == 8, "TransferCommand::extent_id offset mismatch");
static_assert(offsetof(TransferCommand, completion_slot) == 12, "TransferCommand::completion_slot offset mismatch");
static_assert(offsetof(TransferCommand, host_offset) == 16, "TransferCommand::host_offset offset mismatch");
static_assert(offsetof(TransferCommand, device_offset) == 24, "TransferCommand::device_offset offset mismatch");
static_assert(offsetof(TransferCommand, nbytes) == 32, "TransferCommand::nbytes offset mismatch");
static_assert(offsetof(TransferCommand, epoch) == 40, "TransferCommand::epoch offset mismatch");
static_assert(offsetof(TransferCommand, signal_value) == 48, "TransferCommand::signal_value offset mismatch");
static_assert(offsetof(TransferCommand, _reserved) == 56, "TransferCommand::_reserved offset mismatch");

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_comp_u64(const uint64_t* ptr, bool is_dev) {
    return is_dev ? ld_acquire_gpu_u64(ptr) : ld_acquire_sys_u64(ptr);
}

__device__ __forceinline__ uint64_t shfl_down_u64(uint64_t v, int off) {
    unsigned long long ull = static_cast<unsigned long long>(v);
    return static_cast<uint64_t>(__shfl_down_sync(0xffffffffu, ull, off));
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ bool is_dev_completions(const ControlHeader* hdr, const uint64_t* dev_comp) {
    return (dev_comp != nullptr) && ((hdr->flags & FLAG_DEVICE_COMPLETIONS) != 0);
}

__device__ __forceinline__ uint64_t* completions_ptr(ControlHeader* hdr, uint64_t* dev_comp) {
    if (is_dev_completions(hdr, dev_comp)) {
        return dev_comp;
    }
    return reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint8_t*>(hdr) + 256 + static_cast<size_t>(hdr->ring_capacity) * 64);
}

__device__ __forceinline__ TransferCommand* ring_ptr(ControlHeader* hdr) {
    return reinterpret_cast<TransferCommand*>(reinterpret_cast<uint8_t*>(hdr) + 256);
}

__device__ __forceinline__ void commit_ring_tail(ControlHeader* hdr, uint64_t ring_cap, uint64_t new_tail);

// Ensure `need` ring slots are available without flushing uncommitted commands unnecessarily.
__device__ __forceinline__ bool ring_ensure_space(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t tail,
    uint64_t& cached_head,
    uint64_t need,
    bool blocking
) {
    const uint64_t limit = blocking ? ring_cap : (ring_cap * 3 / 4);
    if (need > limit) return false;
    if ((tail - cached_head) + need <= limit) return true;
    cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    if ((tail - cached_head) + need <= limit) return true;
    if (!blocking) return false;
    // Publish uncommitted staged commands once before spinning so the host consumer can drain them.
    commit_ring_tail(hdr, ring_cap, tail);
    uint32_t spins = 0;
    while ((tail - cached_head) + need > limit) {
        cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        if ((tail - cached_head) + need <= limit) break;
        if ((++spins & 0x3ffu) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) return false;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
    return true;
}

// Stage one command into the ring without flushing the PCIe doorbell yet.
// Uses system-scope stores (`st.relaxed.sys.global.u64`) for all 8 words of the 64-byte ring
// entry so the compiler cannot emit weak L2-cached stores to mapped-host PCIe memory.
// Caller commits a whole batch with ONE `commit_ring_tail(hdr, ring_cap, tail)`.
__device__ __forceinline__ bool stage_cmd(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t& tail,
    uint64_t& cached_head,
    const TransferCommand& cmd,
    bool blocking
) {
    const uint64_t mask = ring_cap - 1;
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1, blocking)) {
        return false;
    }
    auto* dst = reinterpret_cast<uint64_t*>(ring_ptr(hdr) + (tail & mask));
    const uint64_t w0 = static_cast<uint64_t>(cmd.opcode) | (static_cast<uint64_t>(cmd.priority) << 32);
    const uint64_t w1 = static_cast<uint64_t>(cmd.extent_id) | (static_cast<uint64_t>(cmd.completion_slot) << 32);
    st_relaxed_sys_u64(dst + 0, w0);
    st_relaxed_sys_u64(dst + 1, w1);
    st_relaxed_sys_u64(dst + 2, cmd.host_offset);
    st_relaxed_sys_u64(dst + 3, cmd.device_offset);
    st_relaxed_sys_u64(dst + 4, cmd.nbytes);
    st_relaxed_sys_u64(dst + 5, cmd.epoch);
    st_relaxed_sys_u64(dst + 6, cmd.signal_value);
    st_relaxed_sys_u64(dst + 7, 0ULL);
    ++tail;
    return true;
}

__device__ __forceinline__ void commit_ring_tail(ControlHeader* hdr, uint64_t ring_cap, uint64_t new_tail) {
    __threadfence_system();
    if (new_tail > 0 && ring_cap > 0) {
        const uint64_t mask = ring_cap - 1ULL;
        const TransferCommand* last = ring_ptr(hdr) + ((new_tail - 1ULL) & mask);
        // Mandatory PCIe Non-Posted Read-Back Flush (PCIe Base Spec §2.4.1):
        // Under NVreg_EnablePCIERelaxedOrderingMode=1 across PCIe switches and host Root Complex,
        // Posted Writes to ring[..new_tail-1] can otherwise be overtaken by cmd_tail. Because a
        // Non-Posted Read (MRd) cannot pass any prior Posted Write (MWr) in the PCIe fabric,
        // consuming the read-back value via a scoreboard-dependent trap check forces the GPU
        // to wait for the PCIe Read Completion (CplD) — guaranteeing all staged TransferCommands
        // have landed in coherent host RAM — before st.release.sys publishes cmd_tail.
        const uint64_t flush_val = ld_acquire_sys_u64(&last->signal_value);
        if (flush_val == UINT64_MAX) {
            __trap();
        }
    }
    st_release_sys_u64(&hdr->cmd_tail, new_tail);
}

// Single-thread command ring enqueue (used by startup init).
__device__ __forceinline__ bool push_cmd(
    ControlHeader* hdr,
    const TransferCommand& cmd,
    bool blocking
) {
    uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    uint64_t tail = hdr->cmd_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    if (!stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking)) return false;
    commit_ring_tail(hdr, ring_cap, tail);
    return true;
}

__device__ __forceinline__ bool wait_cookie(
    ControlHeader* hdr,
    uint64_t* comp,
    uint32_t slot,
    uint64_t expected,
    bool is_dev
) {
    uint32_t spins = 0;
    while (ld_comp_u64(comp + slot, is_dev) < expected) {
        if ((++spins & 0x3ffffu) == 0u) {
            if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) return false;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    return true;
}

// Parallel 256-thread argmin over SMEM u64 array `scores[0..cap)`.
// Writes winning index (`-1` if all `UINT64_MAX`) and score into `out_idx`, `out_val`.
__device__ __forceinline__ void smem_pick_min_u64(
    const uint64_t* s_scores,
    int cap,
    int tid,
    uint64_t* s_red_v,
    int32_t* s_red_i,
    int32_t& out_idx,
    uint64_t& out_val
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint64_t bv = UINT64_MAX;
    int32_t bi = -1;
    for (int i = tid; i < cap; i += 256) {
        uint64_t v = s_scores[i];
        if (v < bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t ov = shfl_down_u64(bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov < bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_red_v[warp] = bv;
        s_red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t gv = UINT64_MAX;
        int32_t gi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_red_v[w] < gv) { gv = s_red_v[w]; gi = s_red_i[w]; }
        }
        s_red_v[0] = gv;
        s_red_i[0] = gi;
    }
    __syncthreads();
    out_val = s_red_v[0];
    out_idx = s_red_i[0];
}

// Parallel 256-thread argmin over SMEM u64 array `scores[0..cap)`, ignoring 0ULL (clean free slots)
// so only occupied resident slots (`score in [1, UINT64_MAX)`) are eligible as demotion victims.
__device__ __forceinline__ void smem_pick_min_ge1_u64(
    const uint64_t* s_scores,
    int cap,
    int tid,
    uint64_t* s_red_v,
    int32_t* s_red_i,
    int32_t& out_idx,
    uint64_t& out_val
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint64_t bv = UINT64_MAX;
    int32_t bi = -1;
    for (int i = tid; i < cap; i += 256) {
        uint64_t v = s_scores[i];
        if (v == 0ULL) v = UINT64_MAX;
        if (v < bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t ov = shfl_down_u64(bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov < bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_red_v[warp] = bv;
        s_red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t gv = UINT64_MAX;
        int32_t gi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_red_v[w] < gv) { gv = s_red_v[w]; gi = s_red_i[w]; }
        }
        s_red_v[0] = gv;
        s_red_i[0] = gi;
    }
    __syncthreads();
    out_val = s_red_v[0];
    out_idx = s_red_i[0];
}

// ==================== Persistent Directory Metadata Layout ====================
// dir_meta (int64[16 + 4*L]):
//   [0]=L, [1]=E, [2]=slab_bytes, [3]=total_vram_slots, [4]=total_ram_slots,
//   [5]=bypass_base, [6]=bypass_cap, [7]=step_clock, [8]=bypass_cursor,
//   [9]=next_cookie, [10]=current_epoch, [11]=comp_cursors (lo32=demand, hi32=bg), [12]=full_resident_flag,
//   [13]=vram_hits_stat, [14]=ram_hits_stat, [15]=nvme_misses_stat
// Per layer l (offset 16 + 4*l):
//   [0]=vram_base, [1]=vram_cap, [2]=ram_base, [3]=ram_cap

constexpr int META_HEADER = 16;
constexpr int ADMIT_THRESHOLD = 2;

__device__ __forceinline__ int64_t& m_vram_base(int64_t* m, int l) { return m[META_HEADER + 4 * l + 0]; }
__device__ __forceinline__ int64_t& m_vram_cap(int64_t* m, int l)  { return m[META_HEADER + 4 * l + 1]; }
__device__ __forceinline__ int64_t& m_ram_base(int64_t* m, int l)  { return m[META_HEADER + 4 * l + 2]; }
__device__ __forceinline__ int64_t& m_ram_cap(int64_t* m, int l)   { return m[META_HEADER + 4 * l + 3]; }

__device__ __forceinline__ int64_t excl_clean_ring(int64_t vcap) {
    return (vcap >= 16) ? min(int64_t{8}, vcap / 8) : ((vcap >= 8) ? int64_t{2} : int64_t{0});
}

__device__ __forceinline__ bool is_exclusive_ram_layer(int64_t vcap, int64_t rcap, int E) {
    return rcap > 0 && rcap < E && vcap > 0;
}

__device__ __forceinline__ bool layer_no_nvme_needed(int64_t vcap, int64_t rcap, int E) {
    if (rcap <= 0 || rcap >= E) return true;
    return (vcap > 0) && ((vcap - excl_clean_ring(vcap)) + rcap >= E);
}

// Partition completion_slots (>= 2, enforced by tiered_moe_init_kernel) into [0, half) for
// PRIO_DEMAND and [half, comp_slots) for background (PRIO_PREFETCH / PRIO_WARM) using packed
// 32-bit cursors in dir_meta[11]. Isolating demand vs background cursors prevents demand
// preemption from wrapping a shared cursor onto an older background completion slot before
// its io_uring/DMA transfer completes.
__device__ __forceinline__ void next_cookie_slot(
    uint32_t comp_slots,
    int64_t* dir_meta,
    uint32_t& out_cslot,
    uint64_t& out_cookie,
    uint32_t priority
) {
    const uint64_t c = static_cast<uint64_t>(++dir_meta[9]);
    const uint32_t half = comp_slots >> 1;
    const uint32_t bg_len = comp_slots - half;
    const uint64_t packed = static_cast<uint64_t>(dir_meta[11]);
    if (priority == PRIO_DEMAND) {
        uint32_t cur = static_cast<uint32_t>(packed & 0xffffffffULL);
        if (cur >= half) cur = 0;
        out_cslot = cur;
        const uint32_t next_cur = (cur + 1u >= half) ? 0u : (cur + 1u);
        dir_meta[11] = static_cast<int64_t>(
            (packed & 0xffffffff00000000ULL) | static_cast<uint64_t>(next_cur));
    } else {
        uint32_t cur = static_cast<uint32_t>(packed >> 32);
        if (cur >= bg_len) cur = 0;
        out_cslot = half + cur;
        const uint32_t next_cur = (cur + 1u >= bg_len) ? 0u : (cur + 1u);
        dir_meta[11] = static_cast<int64_t>(
            (packed & 0x00000000ffffffffULL) | (static_cast<uint64_t>(next_cur) << 32));
    }
    out_cookie = c;
}

// ==================== Canonical Multi-Extent Helpers (Unmodified Helios ABI v1) ====================

constexpr uint8_t RAM_FMT_RAW = 0;
constexpr uint8_t RAM_FMT_CANONICAL = 1;
constexpr int32_t MAX_CANONICAL_ATOMS_PER_EXPERT = 254;  // n_cmds = atoms_per_expert + 1 <= 255 fits in uint8_t

struct CanonicalAtomConfig {
    int32_t atoms_per_expert;  // 0 = single-extent slab; 1..254 = C logical atoms + 1 SFB record
    uint32_t atom_bytes;       // bytes per logical MXFP4 atom (multiple of 4096)
    uint32_t sfb_bytes;        // 4 KiB-aligned SFB record bytes
};

__device__ __host__ __forceinline__ bool canonical_atom_config_valid(const CanonicalAtomConfig& cfg) {
    if (cfg.atoms_per_expert < 0 || cfg.atoms_per_expert > MAX_CANONICAL_ATOMS_PER_EXPERT) {
        return false;
    }
    if (cfg.atoms_per_expert > 0) {
        if (cfg.atom_bytes == 0u || (cfg.atom_bytes & 4095u) != 0u) return false;
        if (cfg.sfb_bytes == 0u || (cfg.sfb_bytes & 4095u) != 0u) return false;
    }
    return true;
}

__device__ __host__ __forceinline__ uint8_t canonical_disk_cmds(const CanonicalAtomConfig& cfg) {
    return (cfg.atoms_per_expert > 0)
        ? static_cast<uint8_t>(cfg.atoms_per_expert + 1)
        : uint8_t{1};
}

__device__ __forceinline__ uint8_t read_n_cmds(const uint8_t* arr, int64_t idx) {
    if (arr == nullptr) return uint8_t{1};
    uint8_t n = arr[idx];
    return (n > 0) ? n : uint8_t{1};
}

// Map element `k` of a completion group starting at `base` strictly within its partition:
// `[0, half)` for PRIO_DEMAND and `[half, comp_slots)` for background (PRIO_PREFETCH / PRIO_WARM).
__device__ __forceinline__ uint32_t comp_group_slot(
    uint32_t comp_slots,
    uint32_t base,
    uint32_t k
) {
    const uint32_t half = comp_slots >> 1;
    if (base < half) {
        return (base + k) % half;
    }
    const uint32_t bg_len = comp_slots - half;
    return half + ((base - half + k) % bg_len);
}

// Reserve `n_cmds` contiguous completion slots in the priority partition (`[0, half)` for
// PRIO_DEMAND, `[half, comp_slots)` for background) without reusing any slot whose prior
// command has not yet completed. When `comp_slot_expected != nullptr`, each candidate slot is
// checked against its last issued cookie: non-blocking callers abort cleanly before mutating
// any cursor or cookie; blocking callers flush uncommitted commands once and wait for the prior
// owner to complete (aborting cleanly if the host worker stops).
__device__ __forceinline__ bool acquire_cookie_group(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t* comp,
    uint32_t comp_slots,
    bool is_dev,
    uint64_t tail,
    int64_t* dir_meta,
    uint64_t* comp_slot_expected,
    uint8_t n_cmds,
    uint32_t priority,
    bool blocking,
    uint32_t& out_cslot_base,
    uint64_t& out_cookie
) {
    const uint32_t half = comp_slots >> 1;
    const uint32_t bg_len = comp_slots - half;
    const uint32_t part_len = (priority == PRIO_DEMAND) ? half : bg_len;
    const uint32_t count = (n_cmds > 0) ? static_cast<uint32_t>(n_cmds) : 1u;
    if (count > part_len) {
        return false;
    }
    const uint64_t packed = static_cast<uint64_t>(dir_meta[11]);
    uint32_t cur = (priority == PRIO_DEMAND)
        ? static_cast<uint32_t>(packed & 0xffffffffULL)
        : static_cast<uint32_t>(packed >> 32);
    if (cur >= part_len) cur = 0;
    const uint32_t base = (priority == PRIO_DEMAND) ? cur : (half + cur);

    if (comp_slot_expected != nullptr) {
        const uint64_t cur_cookie = static_cast<uint64_t>(dir_meta[9]);
        const uint64_t cur_gen_mask = cur_cookie & 0x7fffff0000000000ULL;
        bool flushed = false;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t slot = comp_group_slot(comp_slots, base, k);
            const uint64_t prev = comp_slot_expected[slot];
            const bool prev_live = (prev > 0)
                && ((prev & 0x7fffff0000000000ULL) == cur_gen_mask)
                && (prev <= cur_cookie);
            if (prev_live && ld_comp_u64(comp + slot, is_dev) < prev) {
                if (!blocking) {
                    return false;
                }
                if (!flushed) {
                    commit_ring_tail(hdr, ring_cap, tail);
                    flushed = true;
                }
                if (!wait_cookie(hdr, comp, slot, prev, is_dev)) {
                    return false;
                }
            }
        }
    }

    const uint64_t c = static_cast<uint64_t>(++dir_meta[9]);
    const uint32_t next_cur = (cur + count) % part_len;
    if (priority == PRIO_DEMAND) {
        dir_meta[11] = static_cast<int64_t>(
            (packed & 0xffffffff00000000ULL) | static_cast<uint64_t>(next_cur));
    } else {
        dir_meta[11] = static_cast<int64_t>(
            (packed & 0x00000000ffffffffULL) | (static_cast<uint64_t>(next_cur) << 32));
    }
    if (comp_slot_expected != nullptr) {
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t slot = comp_group_slot(comp_slots, base, k);
            comp_slot_expected[slot] = c;
        }
    }
    out_cslot_base = base;
    out_cookie = c;
    return true;
}

// Check that all `n_cmds` contiguous completion slots starting at `base` (within its partition)
// reached `>= cookie`, handling out-of-order io_uring completions across multi-extent reads.
__device__ __forceinline__ bool slot_group_done(
    const uint64_t* comp,
    uint32_t comp_slots,
    int32_t base,
    uint8_t n_cmds,
    uint64_t cookie,
    bool is_dev
) {
    if (base < 0) return true;
    const uint32_t count = (n_cmds > 0) ? static_cast<uint32_t>(n_cmds) : 1u;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t slot = comp_group_slot(comp_slots, static_cast<uint32_t>(base), k);
        if (ld_comp_u64(comp + slot, is_dev) < cookie) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool wait_cookie_group(
    ControlHeader* hdr,
    uint64_t* comp,
    uint32_t comp_slots,
    uint32_t base,
    uint8_t n_cmds,
    uint64_t expected,
    bool is_dev
) {
    const uint32_t count = (n_cmds > 0) ? static_cast<uint32_t>(n_cmds) : 1u;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t slot = comp_group_slot(comp_slots, base, k);
        if (!wait_cookie(hdr, comp, slot, expected, is_dev)) {
            return false;
        }
    }
    return true;
}

// Stage 1 (legacy) or C + 1 (canonical) DISK_TO_DEV commands into `dst_vram` (with optional dual-write
// into `dst_rslot` when `dst_rslot >= 0`, else bounce). All-or-nothing on ring and completion slots.
__device__ __forceinline__ bool submit_expert_disk_to_dev(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t* comp,
    uint32_t comp_slots,
    bool is_dev,
    uint64_t* comp_slot_expected,
    uint64_t& tail,
    uint64_t& cached_head,
    int64_t* dir_meta,
    const CanonicalAtomConfig& cfg,
    int32_t expert_idx,
    int32_t dst_vram,
    int32_t dst_rslot,
    int64_t slab_bytes,
    uint32_t priority,
    uint64_t epoch,
    bool blocking,
    uint8_t* vram_slot_needs_unpack,
    uint8_t* ram_slot_format,
    uint32_t& out_cslot_base,
    uint64_t& out_cookie,
    uint8_t& out_n_cmds
) {
    if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING || !canonical_atom_config_valid(cfg)) {
        return false;
    }
    const uint8_t n_cmds = canonical_disk_cmds(cfg);
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, n_cmds, blocking)) {
        return false;
    }
    uint32_t cslot_base = 0;
    uint64_t cookie = 0;
    if (!acquire_cookie_group(
            hdr, ring_cap, comp, comp_slots, is_dev, tail, dir_meta, comp_slot_expected,
            n_cmds, priority, blocking, cslot_base, cookie)) {
        return false;
    }

    const uint64_t dev_base = static_cast<uint64_t>(dst_vram) * static_cast<uint64_t>(slab_bytes);
    const bool dual_ram = (dst_rslot >= 0);
    const uint64_t host_base = dual_ram
        ? (static_cast<uint64_t>(dst_rslot) * static_cast<uint64_t>(slab_bytes))
        : BOUNCE_HOST_OFFSET;

    if (cfg.atoms_per_expert <= 0) {
        TransferCommand cmd{};
        cmd.opcode = OPCODE_DISK_TO_DEV;
        cmd.priority = priority;
        cmd.extent_id = static_cast<uint32_t>(expert_idx);
        cmd.completion_slot = cslot_base;
        cmd.host_offset = host_base;
        cmd.device_offset = dev_base;
        cmd.nbytes = static_cast<uint64_t>(slab_bytes);
        cmd.epoch = epoch;
        cmd.signal_value = cookie;
        stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);
    } else {
        const uint32_t C = static_cast<uint32_t>(cfg.atoms_per_expert);
        const uint32_t ext_base = static_cast<uint32_t>(expert_idx) * (C + 1u);
        const uint64_t ab = static_cast<uint64_t>(cfg.atom_bytes);
        for (uint32_t j = 0; j < C; ++j) {
            TransferCommand cmd{};
            cmd.opcode = OPCODE_DISK_TO_DEV;
            cmd.priority = priority;
            cmd.extent_id = ext_base + j;
            cmd.completion_slot = comp_group_slot(comp_slots, cslot_base, j);
            cmd.host_offset = dual_ram ? (host_base + j * ab) : BOUNCE_HOST_OFFSET;
            cmd.device_offset = dev_base + j * ab;
            cmd.nbytes = ab;
            cmd.epoch = epoch;
            cmd.signal_value = cookie;
            stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);
        }
        TransferCommand sfb_cmd{};
        sfb_cmd.opcode = OPCODE_DISK_TO_DEV;
        sfb_cmd.priority = priority;
        sfb_cmd.extent_id = ext_base + C;
        sfb_cmd.completion_slot = comp_group_slot(comp_slots, cslot_base, C);
        sfb_cmd.host_offset = dual_ram ? (host_base + C * ab) : BOUNCE_HOST_OFFSET;
        sfb_cmd.device_offset = dev_base + C * ab;
        sfb_cmd.nbytes = static_cast<uint64_t>(cfg.sfb_bytes);
        sfb_cmd.epoch = epoch;
        sfb_cmd.signal_value = cookie;
        stage_cmd(hdr, ring_cap, tail, cached_head, sfb_cmd, blocking);

        if (vram_slot_needs_unpack != nullptr) {
            vram_slot_needs_unpack[dst_vram] = 1;
        }
        if (dual_ram && ram_slot_format != nullptr) {
            ram_slot_format[dst_rslot] = RAM_FMT_RAW;
        }
    }

    out_cslot_base = cslot_base;
    out_cookie = cookie;
    out_n_cmds = n_cmds;
    return true;
}

// Stage 1 (legacy) or C + 1 (canonical) DISK_TO_HOST commands into `dst_rslot`.
__device__ __forceinline__ bool submit_expert_disk_to_host(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t* comp,
    uint32_t comp_slots,
    bool is_dev,
    uint64_t* comp_slot_expected,
    uint64_t& tail,
    uint64_t& cached_head,
    int64_t* dir_meta,
    const CanonicalAtomConfig& cfg,
    int32_t expert_idx,
    int32_t dst_rslot,
    int64_t slab_bytes,
    uint32_t priority,
    uint64_t epoch,
    bool blocking,
    uint8_t* ram_slot_format,
    uint32_t& out_cslot_base,
    uint64_t& out_cookie,
    uint8_t& out_n_cmds
) {
    if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING || !canonical_atom_config_valid(cfg)) {
        return false;
    }
    const uint8_t n_cmds = canonical_disk_cmds(cfg);
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, n_cmds, blocking)) {
        return false;
    }
    uint32_t cslot_base = 0;
    uint64_t cookie = 0;
    if (!acquire_cookie_group(
            hdr, ring_cap, comp, comp_slots, is_dev, tail, dir_meta, comp_slot_expected,
            n_cmds, priority, blocking, cslot_base, cookie)) {
        return false;
    }

    const uint64_t host_base = static_cast<uint64_t>(dst_rslot) * static_cast<uint64_t>(slab_bytes);
    if (cfg.atoms_per_expert <= 0) {
        TransferCommand cmd{};
        cmd.opcode = OPCODE_DISK_TO_HOST;
        cmd.priority = priority;
        cmd.extent_id = static_cast<uint32_t>(expert_idx);
        cmd.completion_slot = cslot_base;
        cmd.host_offset = host_base;
        cmd.device_offset = 0;
        cmd.nbytes = static_cast<uint64_t>(slab_bytes);
        cmd.epoch = epoch;
        cmd.signal_value = cookie;
        stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);
    } else {
        const uint32_t C = static_cast<uint32_t>(cfg.atoms_per_expert);
        const uint32_t ext_base = static_cast<uint32_t>(expert_idx) * (C + 1u);
        const uint64_t ab = static_cast<uint64_t>(cfg.atom_bytes);
        for (uint32_t j = 0; j < C; ++j) {
            TransferCommand cmd{};
            cmd.opcode = OPCODE_DISK_TO_HOST;
            cmd.priority = priority;
            cmd.extent_id = ext_base + j;
            cmd.completion_slot = comp_group_slot(comp_slots, cslot_base, j);
            cmd.host_offset = host_base + j * ab;
            cmd.device_offset = 0;
            cmd.nbytes = ab;
            cmd.epoch = epoch;
            cmd.signal_value = cookie;
            stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);
        }
        TransferCommand sfb_cmd{};
        sfb_cmd.opcode = OPCODE_DISK_TO_HOST;
        sfb_cmd.priority = priority;
        sfb_cmd.extent_id = ext_base + C;
        sfb_cmd.completion_slot = comp_group_slot(comp_slots, cslot_base, C);
        sfb_cmd.host_offset = host_base + C * ab;
        sfb_cmd.device_offset = 0;
        sfb_cmd.nbytes = static_cast<uint64_t>(cfg.sfb_bytes);
        sfb_cmd.epoch = epoch;
        sfb_cmd.signal_value = cookie;
        stage_cmd(hdr, ring_cap, tail, cached_head, sfb_cmd, blocking);

        if (ram_slot_format != nullptr) {
            ram_slot_format[dst_rslot] = RAM_FMT_RAW;
        }
    }

    out_cslot_base = cslot_base;
    out_cookie = cookie;
    out_n_cmds = n_cmds;
    return true;
}

// Stage 1 HOST_TO_DEV command of `slab_bytes` from `src_rslot` into `dst_vram`, propagating
// whether the destination VRAM slot requires W4A8 unpacking from `ram_slot_format[src_rslot]`.
__device__ __forceinline__ bool submit_expert_host_to_dev(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t* comp,
    uint32_t comp_slots,
    bool is_dev,
    uint64_t* comp_slot_expected,
    uint64_t& tail,
    uint64_t& cached_head,
    int64_t* dir_meta,
    const CanonicalAtomConfig& cfg,
    int32_t expert_idx,
    int32_t src_rslot,
    int32_t dst_vram,
    int64_t slab_bytes,
    uint32_t priority,
    uint64_t epoch,
    bool blocking,
    const uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint32_t& out_cslot_base,
    uint64_t& out_cookie,
    uint8_t& out_n_cmds
) {
    if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) {
        return false;
    }
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1, blocking)) {
        return false;
    }
    uint32_t cslot = 0;
    uint64_t cookie = 0;
    if (!acquire_cookie_group(
            hdr, ring_cap, comp, comp_slots, is_dev, tail, dir_meta, comp_slot_expected,
            1, priority, blocking, cslot, cookie)) {
        return false;
    }

    TransferCommand cmd{};
    cmd.opcode = OPCODE_HOST_TO_DEV;
    cmd.priority = priority;
    cmd.extent_id = static_cast<uint32_t>(expert_idx);
    cmd.completion_slot = cslot;
    cmd.host_offset = static_cast<uint64_t>(src_rslot) * static_cast<uint64_t>(slab_bytes);
    cmd.device_offset = static_cast<uint64_t>(dst_vram) * static_cast<uint64_t>(slab_bytes);
    cmd.nbytes = static_cast<uint64_t>(slab_bytes);
    cmd.epoch = epoch;
    cmd.signal_value = cookie;
    stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);

    if (cfg.atoms_per_expert > 0 && vram_slot_needs_unpack != nullptr) {
        const uint8_t rfmt = (ram_slot_format != nullptr) ? ram_slot_format[src_rslot] : RAM_FMT_RAW;
        vram_slot_needs_unpack[dst_vram] = (rfmt == RAM_FMT_RAW) ? uint8_t{1} : uint8_t{0};
    }

    out_cslot_base = cslot;
    out_cookie = cookie;
    out_n_cmds = 1;
    return true;
}

// Stage 1 DEV_TO_HOST demotion of `slab_bytes` from `vic_vram` into `dst_ram`.
// Preserves the exact payload format so even an unused speculative prefetch demoted back to RAM
// is tagged `RAM_FMT_RAW` and unpacked on its next H2D promotion.
__device__ __forceinline__ bool submit_expert_dev_to_host(
    ControlHeader* hdr,
    uint64_t ring_cap,
    uint64_t* comp,
    uint32_t comp_slots,
    bool is_dev,
    uint64_t* comp_slot_expected,
    uint64_t& tail,
    uint64_t& cached_head,
    int64_t* dir_meta,
    const CanonicalAtomConfig& cfg,
    int32_t old_expert_idx,
    int32_t vic_vram,
    int32_t dst_ram,
    int64_t slab_bytes,
    uint32_t priority,
    uint64_t epoch,
    bool blocking,
    const uint8_t* vram_slot_needs_unpack,
    uint8_t* ram_slot_format,
    uint32_t& out_cslot_base,
    uint64_t& out_cookie,
    uint8_t& out_n_cmds
) {
    if (ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING) {
        return false;
    }
    if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, 1, blocking)) {
        return false;
    }
    uint32_t cslot = 0;
    uint64_t cookie = 0;
    if (!acquire_cookie_group(
            hdr, ring_cap, comp, comp_slots, is_dev, tail, dir_meta, comp_slot_expected,
            1, priority, blocking, cslot, cookie)) {
        return false;
    }

    TransferCommand cmd{};
    cmd.opcode = OPCODE_DEV_TO_HOST;
    cmd.priority = priority;
    cmd.extent_id = static_cast<uint32_t>(old_expert_idx);
    cmd.completion_slot = cslot;
    cmd.host_offset = static_cast<uint64_t>(dst_ram) * static_cast<uint64_t>(slab_bytes);
    cmd.device_offset = static_cast<uint64_t>(vic_vram) * static_cast<uint64_t>(slab_bytes);
    cmd.nbytes = static_cast<uint64_t>(slab_bytes);
    cmd.epoch = epoch;
    cmd.signal_value = cookie;
    stage_cmd(hdr, ring_cap, tail, cached_head, cmd, blocking);

    if (cfg.atoms_per_expert > 0 && ram_slot_format != nullptr) {
        const uint8_t needs = (vram_slot_needs_unpack != nullptr) ? vram_slot_needs_unpack[vic_vram] : uint8_t{0};
        ram_slot_format[dst_ram] = (needs != 0) ? RAM_FMT_RAW : RAM_FMT_CANONICAL;
    }

    out_cslot_base = cslot;
    out_cookie = cookie;
    out_n_cmds = 1;
    return true;
}

inline CanonicalAtomConfig make_validated_canonical_atom_config(
    int atoms_per_expert,
    int64_t atom_bytes,
    int64_t sfb_bytes,
    const char* label
) {
    TORCH_CHECK(
        atoms_per_expert >= 0 && atoms_per_expert <= MAX_CANONICAL_ATOMS_PER_EXPERT,
        label, ": atoms_per_expert must be in [0, ", MAX_CANONICAL_ATOMS_PER_EXPERT, "], got ", atoms_per_expert);
    if (atoms_per_expert > 0) {
        TORCH_CHECK(
            atom_bytes > 0 && (atom_bytes % 4096) == 0 && atom_bytes <= static_cast<int64_t>(UINT32_MAX),
            label, ": atom_bytes must be a positive 4 KiB-aligned u32, got ", atom_bytes);
        TORCH_CHECK(
            sfb_bytes > 0 && (sfb_bytes % 4096) == 0 && sfb_bytes <= static_cast<int64_t>(UINT32_MAX),
            label, ": sfb_bytes must be a positive 4 KiB-aligned u32, got ", sfb_bytes);
    }
    return CanonicalAtomConfig{
        atoms_per_expert,
        static_cast<uint32_t>(atom_bytes),
        static_cast<uint32_t>(sfb_bytes),
    };
}

inline uint64_t* extract_comp_slot_expected_ptr(
    const c10::optional<torch::Tensor>& comp_slot_expected,
    const torch::Tensor& dev_comp,
    const char* label
) {
    if (!comp_slot_expected.has_value()) {
        return nullptr;
    }
    TORCH_CHECK(
        comp_slot_expected->is_cuda()
            && comp_slot_expected->scalar_type() == torch::kInt64
            && comp_slot_expected->is_contiguous(),
        label, ": comp_slot_expected must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(
        comp_slot_expected->numel() >= dev_comp.numel(),
        label, ": comp_slot_expected numel (", comp_slot_expected->numel(),
        ") must be >= dev_comp numel (", dev_comp.numel(), ")");
    return reinterpret_cast<uint64_t*>(comp_slot_expected->data_ptr<int64_t>());
}

}  // namespace tiered_moe
