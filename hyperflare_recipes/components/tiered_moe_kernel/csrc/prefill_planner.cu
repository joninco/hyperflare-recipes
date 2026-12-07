// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Resident-first direct-pool prefill planner, double-buffered cold-wave DMA
// pipelining, and legacy staged-tile prefill prefetch.
#include "abi_ring.cuh"
#include "kernels_decl.cuh"

namespace tiered_moe {

// Enqueue one wave of cold prefill experts into bypass_ring[buf_idx] with a single
// batched doorbell commit. Caller executes this on thread 0 only.
__device__ __forceinline__ void issue_prefill_wave_dma(
    ControlHeader* hdr,
    uint64_t* comp,
    bool is_dev,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* cold_experts,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int w_start, int w_cnt, int buf_idx, int wave_cap, uint64_t step_clock,
    CanonicalAtomConfig atom_cfg
) {
    if (w_cnt <= 0) return;
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint32_t comp_slots = hdr->completion_slots;
    const int base_off = buf_idx * wave_cap;
    const int64_t slot_off = (bypass_cap >= static_cast<int64_t>(2 * wave_cap))
        ? static_cast<int64_t>(base_off)
        : int64_t{0};

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    uint32_t wave_slots_used = 0;
    int wave_drain_start = 0;
    const uint32_t half_comp = comp_slots >> 1;

    for (int i = 0; i < w_cnt; ++i) {
        const int e = cold_experts[w_start + i];
        const int idx = layer * E + e;
        const int32_t dst_slot = static_cast<int32_t>(bypass_base + slot_off + i);

        // Drain any prior transfer targeting this bypass slot before overwriting it.
        int32_t prev_cs = vram_slot_comp[dst_slot];
        if (prev_cs >= 0) {
            if (tail > start_tail) {
                commit_ring_tail(hdr, ring_cap, tail);
                start_tail = tail;
            }
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(prev_cs),
                    read_n_cmds(vram_slot_n_cmds, dst_slot), vram_slot_cookie[dst_slot], is_dev)) {
                wave_slots[base_off + i] = -1;
                wave_comp[base_off + i] = -1;
                wave_cookies[base_off + i] = 0;
                wave_rslots[base_off + i] = -1;
                if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
                continue;
            }
            vram_slot_comp[dst_slot] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = 0;
        }

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        uint8_t n_cmds = 1;
        int32_t rslot = ram_slot[idx];
        bool submitted = false;
        bool drain_ok = true;
        if (comp_slot_expected == nullptr) {
            const uint32_t need_comp = (rslot >= 0)
                ? 1u
                : static_cast<uint32_t>(canonical_disk_cmds(atom_cfg));
            if (wave_slots_used + need_comp > half_comp) {
                if (tail > start_tail) {
                    commit_ring_tail(hdr, ring_cap, tail);
                    start_tail = tail;
                }
                for (int di = wave_drain_start; di < i; ++di) {
                    int32_t dcs = wave_comp[base_off + di];
                    if (dcs < 0) continue;
                    if (!wait_cookie_group(
                            hdr, comp, comp_slots, static_cast<uint32_t>(dcs),
                            read_n_cmds(wave_n_cmds, base_off + di), wave_cookies[base_off + di], is_dev)) {
                        wave_slots[base_off + di] = -1;
                        drain_ok = false;
                        break;
                    }
                }
                if (drain_ok) {
                    wave_slots_used = 0;
                    wave_drain_start = i;
                }
            }
        }
        if (drain_ok) {
            if (rslot >= 0) {
                submitted = submit_expert_host_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    idx, rslot, dst_slot, slab_bytes, PRIO_DEMAND, epoch, true,
                    ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds);
            } else {
                submitted = submit_expert_disk_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    idx, dst_slot, -1, slab_bytes, PRIO_DEMAND, epoch, true,
                    vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds);
            }
        }
        if (!submitted) {
            wave_slots[base_off + i] = -1;
            wave_comp[base_off + i] = -1;
            wave_cookies[base_off + i] = 0;
            wave_rslots[base_off + i] = -1;
            if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
            continue;
        }
        wave_slots_used += static_cast<uint32_t>(n_cmds);

        int32_t old_idx = vram_owner[dst_slot];
        if (old_idx >= 0 && inflight_slot[old_idx] == dst_slot && inflight_is_bypass[old_idx] == 1) {
            inflight_slot[old_idx] = -1;
            inflight_is_bypass[old_idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
        }
        vram_owner[dst_slot] = -1;
        vram_pin_step[dst_slot] = step_clock;
        vram_last_use[dst_slot] = step_clock;

        if (rslot >= 0) {
            ram_last_use[rslot] = step_clock;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
            dir_meta[14] += 1;
        } else {
            dir_meta[15] += 1;
        }

        vram_slot_comp[dst_slot] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_slot] = cookie;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = n_cmds;
        wave_slots[base_off + i] = dst_slot;
        wave_comp[base_off + i] = static_cast<int32_t>(cslot);
        wave_cookies[base_off + i] = cookie;
        wave_rslots[base_off + i] = rslot;
        if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = n_cmds;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

// Partition active prefill experts (read in O(E) from expert_tile_base) into
// resident Pass-0 hits (slot_map[e] >= 0) and cold misses (cold_experts[0..n_cold)),
// then immediately kick off Cold Wave 0 DMA into bypass_ring[0] so transfers
// overlap with Pass-0 resident compute.
__global__ void tiered_moe_prefill_plan_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* expert_tile_base,
    int32_t* slot_map,
    int32_t* active_flag,
    int32_t* cold_experts,
    int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    // Warmup/capture outside Helios runs against a zeroed directory header.
    if (dir_meta[0] <= 0) {
        for (int e = tid; e < E; e += 256) {
            slot_map[e] = -1;
        }
        if (tid == 0) {
            active_flag[0] = 0;
            cold_count[0] = 0;
        }
        return;
    }

    // 100%-resident fast path: zero ControlHeader reads, zero DMA, single Pass 0.
    if (dir_meta[12] != 0) {
        const int total_tiles = expert_tile_base[E];
        for (int e = tid; e < E; e += 256) {
            const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
            slot_map[e] = active ? vram_slot[layer * E + e] : -1;
        }
        if (tid == 0) {
            active_flag[0] = (total_tiles > 0) ? 1 : 0;
            cold_count[0] = 0;
        }
        return;
    }

    __shared__ uint8_t s_cold_flag[SMEM_CAP];
    __shared__ uint64_t s_step_clock;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
    }
    __syncthreads();

    const uint64_t step_clock = s_step_clock;
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    for (int e = tid; e < E; e += 256) {
        const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
        if (!active) {
            slot_map[e] = -1;
            s_cold_flag[e] = 0;
            continue;
        }
        const int idx = layer * E + e;
        // Retire completed background RAM or persistent-VRAM transfers before classifying.
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && slot_group_done(
                comp, comp_slots, ram_inflight_comp[idx],
                read_n_cmds(ram_inflight_n_cmds, idx), ram_inflight_cookie[idx], is_dev)) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        }
        int32_t v_inf = inflight_slot[idx];
        if (v_inf >= 0 && slot_group_done(
                comp, comp_slots, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev)) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
            } else {
                if (vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
            }
            vram_slot_comp[v_inf] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }

        int32_t vs = vram_slot[idx];
        if (vs >= 0) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            slot_map[e] = vs;
            s_cold_flag[e] = 0;
        } else {
            slot_map[e] = -1;
            s_cold_flag[e] = 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int res_cnt = 0;
        int n_cold = 0;
        for (int e = 0; e < E; ++e) {
            if (slot_map[e] >= 0) {
                ++res_cnt;
            } else if (s_cold_flag[e] != 0) {
                cold_experts[n_cold++] = e;
            }
        }
        dir_meta[13] += res_cnt;
        active_flag[0] = (res_cnt > 0) ? 1 : 0;
        cold_count[0] = n_cold;

        if (n_cold > 0) {
            const int w0_cnt = min(wave_cap, n_cold);
            issue_prefill_wave_dma(
                hdr, comp, is_dev, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, 0, w0_cnt, 0, wave_cap, step_clock, atom_cfg
            );
        }
    }
}

// Prepare Cold Wave `wave_idx`: enqueue Cold Wave `wave_idx + 1` into the
// alternate bypass ring buffer (when double-buffering fits), wait for Cold Wave
// `wave_idx` completions in parallel, and publish `slot_map` for direct-pool compute.
__global__ void tiered_moe_prefill_wave_prepare_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    int32_t* slot_map,
    int32_t* active_flag,
    const int32_t* cold_experts,
    const int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int wave_idx, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    if (dir_meta[0] <= 0 || dir_meta[12] != 0) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int n_cold = cold_count[0];
    const int w_start = wave_idx * wave_cap;
    if (w_start >= n_cold) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int w_cnt = min(wave_cap, n_cold - w_start);
    const int64_t bypass_cap = dir_meta[6];
    const bool double_buf = (bypass_cap >= static_cast<int64_t>(2 * wave_cap));
    const int cur_buf = double_buf ? (wave_idx & 1) : 0;
    const int nxt_buf = cur_buf ^ 1;
    const int cur_off = cur_buf * wave_cap;

    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
        const uint64_t step_clock = static_cast<uint64_t>(dir_meta[7]);

        if (double_buf) {
            const int w_next_start = (wave_idx + 1) * wave_cap;
            if (w_next_start < n_cold) {
                const int w_next_cnt = min(wave_cap, n_cold - w_next_start);
                issue_prefill_wave_dma(
                    hdr, s_comp, dev_c, dir_meta,
                    ram_slot, inflight_slot, inflight_is_bypass,
                    vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                    ram_last_use, ram_slot_comp, ram_slot_cookie,
                    vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                    comp_slot_expected,
                    cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                    layer, E, w_next_start, w_next_cnt, nxt_buf, wave_cap, step_clock, atom_cfg
                );
            }
        } else if (wave_idx > 0) {
            issue_prefill_wave_dma(
                hdr, s_comp, dev_c, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, w_start, w_cnt, 0, wave_cap, step_clock, atom_cfg
            );
        }
    }
    __syncthreads();

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    __shared__ int32_t s_any_valid;
    if (tid == 0) s_any_valid = 0;
    __syncthreads();

    for (int i = tid; i < w_cnt; i += 256) {
        const int32_t cs = wave_comp[cur_off + i];
        if (cs >= 0) {
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                    read_n_cmds(wave_n_cmds, cur_off + i), wave_cookies[cur_off + i], is_dev)) {
                wave_slots[cur_off + i] = -1;
                continue;
            }
            const int32_t dst_slot = wave_slots[cur_off + i];
            if (dst_slot >= 0 && vram_slot_comp[dst_slot] == cs) {
                vram_slot_comp[dst_slot] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = 0;
            }
            const int32_t rslot = wave_rslots[cur_off + i];
            if (rslot >= 0 && ram_slot_comp[rslot] == cs) {
                ram_slot_comp[rslot] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = 0;
            }
        }
    }

    for (int e = tid; e < E; e += 256) {
        slot_map[e] = -1;
    }
    __syncthreads();

    for (int i = tid; i < w_cnt; i += 256) {
        const int32_t s = wave_slots[cur_off + i];
        if (s >= 0) {
            const int e = cold_experts[w_start + i];
            slot_map[e] = s;
            s_any_valid = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        active_flag[0] = s_any_valid;
    }
}

// Asynchronous exact next-tile prefetch for staged tiled prefill sweeps (non-direct-pool formats).
__global__ void tiered_moe_prefill_prefetch_tile_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* route_ids,
    const int32_t* num_valid_ptr,
    int layer, int E, int T_cap, int top_k, int next_tile_start, int next_tile_end,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0 || threadIdx.x >= 256) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    if (bypass_cap <= 0 || next_tile_start < 0 || next_tile_start >= E) return;

    const int tid = threadIdx.x;
    const int e_hi = min(E, next_tile_end);
    __shared__ uint8_t s_active[SMEM_CAP];
    __shared__ int32_t s_n_tok;
    if (tid == 0) {
        s_n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    }
    for (int e = next_tile_start + tid; e < e_hi; e += 256) {
        s_active[e] = 0;
    }
    __syncthreads();

    const int valid_rk = s_n_tok * top_k;
    for (int i = tid; i < valid_rk; i += 256) {
        int e = route_ids[i];
        if (e >= next_tile_start && e < e_hi) {
            s_active[e] = 1;
        }
    }
    __syncthreads();

    if (tid != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = is_dev ? dev_comp : completions_ptr(hdr, dev_comp);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint32_t comp_slots = hdr->completion_slots;
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t cur_step = static_cast<uint64_t>(dir_meta[7]);
    const uint64_t next_step = cur_step + 1;
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    const int64_t disk_cmds = static_cast<int64_t>(canonical_disk_cmds(atom_cfg));
    const int64_t max_sub = min(
        bypass_cap,
        min(static_cast<int64_t>(ring_cap / static_cast<uint64_t>(2 * disk_cmds)),
            static_cast<int64_t>(static_cast<uint64_t>(comp_slots) / static_cast<uint64_t>(2 * disk_cmds))));
    int64_t submitted = 0;

    for (int e = next_tile_start; e < e_hi && submitted < max_sub; ++e) {
        if (s_active[e] == 0) continue;
        const int idx = layer * E + e;

        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && slot_group_done(
                comp, comp_slots, ram_inflight_comp[idx],
                read_n_cmds(ram_inflight_n_cmds, idx), ram_inflight_cookie[idx], is_dev)) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        }
        if (vram_slot[idx] >= 0 || inflight_slot[idx] >= 0) continue;

        int32_t rslot = ram_slot[idx];
        const uint64_t need_cmds = (rslot >= 0) ? uint64_t{1} : static_cast<uint64_t>(disk_cmds);
        if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, need_cmds, false)) break;

        int32_t dst_vram = -1;
        for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
            int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
            if (vram_pin_step[cand] > cur_step) continue;
            int32_t cs = vram_slot_comp[cand];
            if (cs >= 0) {
                if (!slot_group_done(
                        comp, comp_slots, cs,
                        read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                    continue;
                }
                vram_slot_comp[cand] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
            }
            dst_vram = cand;
            break;
        }
        if (dst_vram < 0) break;

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        uint8_t n_cmds = 1;
        bool staged = false;
        if (rslot >= 0) {
            staged = submit_expert_host_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, rslot, dst_vram, slab_bytes, PRIO_PREFETCH, epoch, false,
                ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds);
        } else {
            staged = submit_expert_disk_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, dst_vram, -1, slab_bytes, PRIO_PREFETCH, epoch, false,
                vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds);
        }
        if (!staged) break;

        int32_t old_idx = vram_owner[dst_vram];
        if (old_idx >= 0) {
            if (inflight_slot[old_idx] == dst_vram && inflight_is_bypass[old_idx] == 1) {
                inflight_slot[old_idx] = -1;
                inflight_is_bypass[old_idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
            }
        }
        vram_owner[dst_vram] = idx;
        vram_pin_step[dst_vram] = next_step;
        vram_last_use[dst_vram] = next_step;

        if (rslot >= 0) {
            ram_last_use[rslot] = next_step;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
        }

        vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_vram] = cookie;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_vram] = n_cmds;
        inflight_slot[idx] = dst_vram;
        inflight_is_bypass[idx] = 1;
        inflight_comp[idx] = static_cast<int32_t>(cslot);
        inflight_cookie[idx] = cookie;
        if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;

        ++submitted;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

void tiered_moe_prefill_plan(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor expert_tile_base,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_plan");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_plan");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_plan_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        expert_tile_base.data_ptr<int32_t>(),
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, wave_cap, atom_cfg);
}

void tiered_moe_prefill_wave_prepare(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_last_use, torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_idx, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_wave_prepare");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_wave_prepare");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_wave_prepare_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, wave_idx, wave_cap, atom_cfg);
}

void tiered_moe_prefill_prefetch_tile(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, c10::optional<torch::Tensor> num_valid_tokens,
    int layer, int E, int next_tile_start, int next_tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_prefetch_tile");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_prefetch_tile");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_prefill_prefetch_tile_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        route_ids.data_ptr<int32_t>(), nv_ptr,
        layer, E, T_cap, top_k, next_tile_start, next_tile_end, atom_cfg);
}

}  // namespace tiered_moe
