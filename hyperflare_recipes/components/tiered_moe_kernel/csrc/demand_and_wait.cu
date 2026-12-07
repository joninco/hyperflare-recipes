// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "unpack_w4a8.cuh"

namespace tiered_moe {

// Invalidate directory and staging handoff state for an expert whose transfer wait failed
// (e.g., host worker stopped mid-group) so partial bytes are never gathered, written back,
// promoted to resident slots, or cleared of `vram_slot_needs_unpack`.
__device__ __forceinline__ void invalidate_failed_transfer(
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* ram_owner,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    int32_t* gather_src_slots,
    int u,
    int e,
    int idx,
    int32_t cs
) {
    if (gather_src_slots != nullptr) {
        gather_src_slots[u] = -1;
    }
    int32_t s = inflight_slot[idx];
    if (s >= 0) {
        if (vram_slot[idx] == s) vram_slot[idx] = -1;
        if (vram_owner[s] == e || vram_owner[s] == idx) vram_owner[s] = -1;
        inflight_slot[idx] = -1;
        inflight_is_bypass[idx] = 0;
        if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
    }
    int32_t rs = ram_inflight_slot[idx];
    if (rs >= 0 && ram_inflight_comp[idx] == cs) {
        if (ram_slot[idx] == rs) ram_slot[idx] = -1;
        if (ram_owner[rs] == e) ram_owner[rs] = -1;
        ram_inflight_slot[idx] = -1;
        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
    }
}

// ==================== Kernel 2: Parallel 256-Thread Demand Miss Resolution, Remap & Active List ====================
// Runs immediately after router top-k so Layer l demand misses begin DMA/NVMe transfer
// in a single batched ring doorbell before any concurrent lookahead predictor runs.
// All slot-table scans and victim selections execute in parallel across 256 threads in SMEM.

__global__ void tiered_moe_demand_and_remap_kernel(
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
    int32_t* admit_score,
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
    const float* route_weights,
    const int32_t* num_valid_tokens_ptr,
    int32_t* out_local_ids,
    float* out_weights,
    int32_t* active_count_out,
    int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    int32_t* wait_comp_slots,
    uint64_t* wait_cookies,
    uint8_t* wait_n_cmds,
    int layer, int E, int T_cap, int top_k, int S_active,
    int tile_start, int tile_end, int wait_inline,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int n_tok = (num_valid_tokens_ptr != nullptr)
        ? min(T_cap, max(0, *num_valid_tokens_ptr))
        : T_cap;

    const bool live = (dir_meta[0] > 0);
    if (!live) {
        const int total_rk = T_cap * top_k;
        for (int i = tid; i < total_rk; i += 256) {
            int t = i / top_k;
            int k = i - t * top_k;
            int e = route_ids[i];
            if (t < n_tok && e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                out_local_ids[i] = (tile_start >= 0) ? (e - tile_start) : (k % S_active);
                out_weights[i] = route_weights[i];
            } else {
                out_local_ids[i] = k % S_active;
                out_weights[i] = 0.0f;
            }
        }
        if (tid == 0) *active_count_out = 0;
        return;
    }

    const bool full_res = (dir_meta[12] != 0);
    const int s_cap = min(S_active, MAX_STAGING_SLOTS);

    // Zero-SMEM, single-warp fast path for 100%-resident single-token decode:
    // avoids SMEM clearing, block barriers, step_clock global writes, and PCIe reads.
    if (full_res && T_cap == 1 && tile_start < 0 && top_k <= 32 && top_k <= s_cap) {
        if (tid >= 32) return;
        const int e = (n_tok > 0 && tid < top_k) ? route_ids[tid] : -1;
        const bool ok = (n_tok > 0 && tid < top_k && e >= 0 && e < E);
        const int match_key = ok ? e : (-2 - tid);
        const uint32_t eq_mask = __match_any_sync(0xffffffffu, match_key);
        const int leader = __ffs(eq_mask) - 1;
        const bool is_unique = ok && (tid == leader);
        const uint32_t uniq_mask = __ballot_sync(0xffffffffu, is_unique);
        if (ok) {
            const int pos = __popc(uniq_mask & ((1u << leader) - 1u));
            out_local_ids[tid] = pos;
            out_weights[tid] = route_weights[tid];
            if (is_unique) {
                active_expert_ids[pos] = e;
                gather_src_slots[pos] = vram_slot[layer * E + e];
                wait_comp_slots[pos] = -1;
                wait_cookies[pos] = 0;
                if (wait_n_cmds != nullptr) wait_n_cmds[pos] = 0;
            }
        } else if (tid < top_k) {
            out_local_ids[tid] = 0;
            out_weights[tid] = 0.0f;
        }
        if (tid == 0) {
            *active_count_out = __popc(uniq_mask);
        }
        return;
    }

    __shared__ int16_t s_exp_to_loc[SMEM_CAP];
    __shared__ int32_t s_active_e[MAX_STAGING_SLOTS];
    __shared__ int8_t s_resolved[MAX_STAGING_SLOTS];
    __shared__ int32_t s_miss_u[MAX_STAGING_SLOTS];
    __shared__ int32_t s_U;
    __shared__ int32_t s_M;
    __shared__ uint64_t s_step_clock;
    __shared__ int64_t s_vbase, s_vcap, s_rbase, s_rcap;
    __shared__ uint64_t s_vscore[SMEM_CAP];
    __shared__ uint64_t s_rscore[SMEM_CAP];
    __shared__ uint64_t s_red_v[8];
    __shared__ int32_t s_red_i[8];
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint64_t s_ring_cap;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);

    for (int e = tid; e < E; e += 256) s_exp_to_loc[e] = -1;
    if (tid == 0) {
        if (!full_res) {
            s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
            s_vbase = m_vram_base(dir_meta, layer);
            s_vcap = m_vram_cap(dir_meta, layer);
            s_rbase = m_ram_base(dir_meta, layer);
            s_rcap = m_ram_cap(dir_meta, layer);
        }
        s_U = 0;
        s_M = 0;
    }
    __syncthreads();

    const int total_rk = T_cap * top_k;
    const int valid_rk = n_tok * top_k;

    // Phase 1: Deterministic deduplication & local-id remapping
    if (T_cap <= 8 && tile_start < 0) {
        if (tid == 0) {
            int U = 0;
            for (int i = 0; i < valid_rk; ++i) {
                int e = route_ids[i];
                if (e < 0 || e >= E) {
                    out_local_ids[i] = 0;
                    out_weights[i] = 0.0f;
                    continue;
                }
                int16_t loc = s_exp_to_loc[e];
                if (loc < 0) {
                    if (U < s_cap) {
                        loc = static_cast<int16_t>(U);
                        s_exp_to_loc[e] = loc;
                        s_active_e[U] = e;
                        active_expert_ids[U] = e;
                        ++U;
                    } else {
                        out_local_ids[i] = 0;
                        out_weights[i] = 0.0f;
                        continue;
                    }
                }
                out_local_ids[i] = static_cast<int32_t>(loc);
                out_weights[i] = route_weights[i];
            }
            s_U = U;
            *active_count_out = U;
        }
        for (int i = valid_rk + tid; i < total_rk; i += 256) {
            out_local_ids[i] = 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    } else {
        for (int i = tid; i < valid_rk; i += 256) {
            int e = route_ids[i];
            if (e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                s_exp_to_loc[e] = 1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int U = 0;
            const int e_lo = (tile_start >= 0) ? tile_start : 0;
            const int e_hi = (tile_start >= 0) ? min(E, tile_end) : E;
            for (int e = e_lo; e < e_hi; ++e) {
                if (s_exp_to_loc[e] > 0 && U < s_cap) {
                    s_exp_to_loc[e] = static_cast<int16_t>(U);
                    s_active_e[U] = e;
                    active_expert_ids[U] = e;
                    ++U;
                } else {
                    s_exp_to_loc[e] = -1;
                }
            }
            s_U = U;
            *active_count_out = U;
        }
        __syncthreads();
        for (int i = tid; i < total_rk; i += 256) {
            if (i < valid_rk) {
                int e = route_ids[i];
                int16_t loc = (e >= 0 && e < E) ? s_exp_to_loc[e] : static_cast<int16_t>(-1);
                if (loc >= 0) {
                    out_local_ids[i] = static_cast<int32_t>(loc);
                    out_weights[i] = route_weights[i];
                    continue;
                }
            }
            out_local_ids[i] = 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    }

    const int U = s_U;
    if (U == 0) return;

    // Fast path for 100%-resident VRAM: avoid PCIe ControlHeader reads completely.
    if (full_res) {
        if (tid < U) {
            int e = s_active_e[tid];
            int idx = layer * E + e;
            int32_t s = vram_slot[idx];
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
        }
        return;
    }
    const uint64_t step_clock = s_step_clock;

    if (tid == 0) {
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
        s_comp_slots = hdr->completion_slots;
    }
    __syncthreads();
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    // Phase 2: Parallel Pass 1 across U threads — retire completed inflight transfers & pin all active hits
    if (tid < U) {
        int e = s_active_e[tid];
        int idx = layer * E + e;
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
        bool bypass_ready_hit = false;
        int32_t bypass_ready_slot = -1;
        if (v_inf >= 0 && slot_group_done(
                comp, comp_slots, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev)) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
            } else {
                bypass_ready_hit = true;
                bypass_ready_slot = v_inf;
                if (vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
            }
            vram_slot_comp[v_inf] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }
        admit_score[idx] += 1;
        int32_t vs = vram_slot[idx];
        if (vs >= 0) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = vs;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
            s_resolved[tid] = 1;
        } else if (bypass_ready_hit) {
            vram_pin_step[bypass_ready_slot] = step_clock;
            vram_last_use[bypass_ready_slot] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = bypass_ready_slot;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
            s_resolved[tid] = 1;
        } else if (inflight_slot[idx] >= 0) {
            int32_t s = inflight_slot[idx];
            vram_pin_step[s] = step_clock;
            vram_last_use[s] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = inflight_comp[idx];
            wait_cookies[tid] = inflight_cookie[idx];
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = read_n_cmds(inflight_n_cmds, idx);
            s_resolved[tid] = 1;
        } else {
            s_resolved[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int M = 0;
        for (int u = 0; u < U; ++u) {
            if (!s_resolved[u]) s_miss_u[M++] = u;
        }
        s_M = M;
        dir_meta[13] += (U - M);
    }
    __syncthreads();
    const int M = s_M;
    if (M > 0) {
    // Phase 3: Parallel snapshot of layer's VRAM & RAM eviction scores into SMEM
    const int vcap = static_cast<int>(min(s_vcap, static_cast<int64_t>(SMEM_CAP)));
    const int rcap = static_cast<int>(min(s_rcap, static_cast<int64_t>(SMEM_CAP)));
    const int64_t vbase = s_vbase;
    const int64_t rbase = s_rbase;

    for (int i = tid; i < vcap; i += 256) {
        int32_t s = static_cast<int32_t>(vbase + i);
        uint64_t sc = UINT64_MAX;
        if (vram_pin_step[s] < step_clock) {
            int32_t cs = vram_slot_comp[s];
            bool busy = false;
            if (cs >= 0) {
                if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                    busy = true;
                } else {
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                }
            }
            if (!busy) {
                int32_t own = vram_owner[s];
                sc = (own < 0) ? uint64_t{0} : (vram_last_use[s] > 1 ? vram_last_use[s] : uint64_t{1});
            }
        }
        s_vscore[i] = sc;
    }
    for (int i = tid; i < rcap; i += 256) {
        int32_t s = static_cast<int32_t>(rbase + i);
        uint64_t sc = UINT64_MAX;
        int32_t cs = ram_slot_comp[s];
        bool busy = false;
        if (cs >= 0) {
            if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(ram_slot_n_cmds, s), ram_slot_cookie[s], is_dev)) {
                busy = true;
            } else {
                ram_slot_comp[s] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
            }
        }
        if (!busy) {
            int32_t own = ram_owner[s];
            if (own < 0) {
                sc = 0ULL;
            } else if (s_exp_to_loc[own] < 0) {
                uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                sc = (!is_exclusive_ram_layer(vcap, rcap, E))
                    ? lu
                    : ((vram_slot[layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu));
            }
        }
        s_rscore[i] = sc;
    }
    __syncthreads();

    // Phase 4: Parallel victim selection + batched DEMAND submission across M misses
    __shared__ uint64_t s_tail;
    __shared__ uint64_t s_cached_head;
    __shared__ uint64_t s_start_tail;
    __shared__ int32_t s_need_ram;
    __shared__ uint32_t s_demand_slots_used;
    __shared__ int32_t s_demand_drain_start;
    if (tid == 0) {
        s_start_tail = hdr->cmd_tail;
        s_tail = s_start_tail;
        s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        s_demand_slots_used = 0;
        s_demand_drain_start = 0;
    }
    __syncthreads();

    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const uint64_t ring_cap = s_ring_cap;

    for (int m = 0; m < M; ++m) {
        const int u = s_miss_u[m];
        const int e = s_active_e[u];
        const int idx = layer * E + e;
        const bool exclusive_ram = is_exclusive_ram_layer(vcap, rcap, E);
        const bool use_excl_d2h = (exclusive_ram && vcap >= 8 && tile_start < 0);

        if (tid == 0) {
            if (ram_slot[idx] < 0 && ram_inflight_slot[idx] >= 0) {
                int32_t r_inf = ram_inflight_slot[idx];
                if (wait_cookie_group(
                        hdr, comp, comp_slots,
                        static_cast<uint32_t>(ram_inflight_comp[idx]),
                        read_n_cmds(ram_inflight_n_cmds, idx),
                        ram_inflight_cookie[idx], is_dev)) {
                    ram_slot[idx] = r_inf;
                    ram_owner[r_inf] = e;
                    ram_slot_comp[r_inf] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
                    ram_inflight_slot[idx] = -1;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
                    if (r_inf >= rbase && r_inf < rbase + rcap) {
                        s_rscore[r_inf - rbase] = UINT64_MAX;
                    }
                }
            }
            s_need_ram = (tile_start < 0 && rcap > 0 && (use_excl_d2h || (ram_slot[idx] < 0 && ram_inflight_slot[idx] < 0))) ? 1 : 0;
        }
        __syncthreads();

        int32_t best_vi = -1;
        uint64_t best_vv = UINT64_MAX;
        int32_t vic_vi = -1;
        uint64_t vic_vv = UINT64_MAX;
        if (vcap > 0) {
            smem_pick_min_u64(s_vscore, vcap, tid, s_red_v, s_red_i, best_vi, best_vv);
            if (use_excl_d2h && best_vi >= 0 && best_vv == 0ULL) {
                smem_pick_min_ge1_u64(s_vscore, vcap, tid, s_red_v, s_red_i, vic_vi, vic_vv);
            }
        }

        int32_t best_ri = -1;
        uint64_t best_rv = UINT64_MAX;
        if (s_need_ram) {
            smem_pick_min_u64(s_rscore, rcap, tid, s_red_v, s_red_i, best_ri, best_rv);
        }

        if (tid == 0) {
            const int32_t rslot_cur = ram_slot[idx];
            int32_t dst_vram = -1;
            int32_t dst_vi = -1;
            bool is_bypass = false;
            bool do_excl_d2h_demote = false;

            if (use_excl_d2h) {
                if (rslot_cur >= 0 && best_vi >= 0 && best_vv == 0ULL && vic_vi >= 0 && best_ri >= 0
                    && vram_owner[vbase + vic_vi] >= 0) {
                    dst_vram = static_cast<int32_t>(vbase + best_vi);
                    dst_vi = best_vi;
                    do_excl_d2h_demote = true;
                }
            } else {
                const bool want_promote = (vcap > 0) && (tile_start < 0) && (
                    (bypass_cap == 0) || (admit_score[idx] >= ADMIT_THRESHOLD)
                );
                if (best_vi >= 0 && tile_start < 0 && (want_promote || best_vv == 0ULL)) {
                    dst_vram = static_cast<int32_t>(vbase + best_vi);
                    dst_vi = best_vi;
                }
            }
            if (dst_vram < 0 && bypass_cap > 0) {
                // Pass A: prefer expired (< step_clock) and completed bypass slots.
                for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                    int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                    if (vram_pin_step[cand] >= step_clock) continue;
                    int32_t cs = vram_slot_comp[cand];
                    if (cs >= 0) {
                        if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                            continue;
                        }
                        vram_slot_comp[cand] = -1;
                        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                    }
                    dst_vram = cand;
                    is_bypass = true;
                    break;
                }
                // Pass B: reclaim a completed future-pinned slot.
                if (dst_vram < 0) {
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] == step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                                continue;
                            }
                            vram_slot_comp[cand] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                        }
                        dst_vram = cand;
                        is_bypass = true;
                        break;
                    }
                }
                // Pass C: rare fallback if every unpinned bypass slot is simultaneously in-flight.
                if (dst_vram < 0) {
                    if (s_tail > s_start_tail) {
                        commit_ring_tail(hdr, ring_cap, s_tail);
                        s_start_tail = s_tail;
                    }
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] == step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            if (!wait_cookie_group(
                                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                                    read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                                continue;
                            }
                            vram_slot_comp[cand] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                        }
                        dst_vram = cand;
                        is_bypass = true;
                        break;
                    }
                }
            }
            if (dst_vram < 0 && best_vi >= 0) {
                dst_vram = static_cast<int32_t>(vbase + best_vi);
                dst_vi = best_vi;
                is_bypass = false;
            }
            if (dst_vram < 0 && vcap > 0) {
                for (int i = 0; i < vcap; ++i) {
                    int32_t s = static_cast<int32_t>(vbase + i);
                    if (vram_pin_step[s] == step_clock) continue;
                    int32_t cs = vram_slot_comp[s];
                    if (cs >= 0 && !slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                        continue;
                    }
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                    dst_vram = s;
                    dst_vi = i;
                    is_bypass = false;
                    break;
                }
            }

            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            int32_t rslot = rslot_cur;
            int32_t new_rslot = -1;
            bool submitted = false;
            if (dst_vram >= 0 && comp_slot_expected == nullptr) {
                const uint32_t half_comp = comp_slots >> 1;
                const uint32_t need_comp = (rslot >= 0)
                    ? 1u
                    : static_cast<uint32_t>(canonical_disk_cmds(atom_cfg));
                if (s_demand_slots_used + need_comp > half_comp) {
                    if (s_tail > s_start_tail) {
                        commit_ring_tail(hdr, ring_cap, s_tail);
                        s_start_tail = s_tail;
                    }
                    bool drain_ok = true;
                    for (int dm = s_demand_drain_start; dm < m; ++dm) {
                        int du = s_miss_u[dm];
                        int32_t dcs = wait_comp_slots[du];
                        if (dcs < 0) continue;
                        if (!wait_cookie_group(
                                hdr, comp, comp_slots, static_cast<uint32_t>(dcs),
                                read_n_cmds(wait_n_cmds, du), wait_cookies[du], is_dev)) {
                            int de = s_active_e[du];
                            invalidate_failed_transfer(
                                vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                                ram_inflight_slot, ram_inflight_comp,
                                vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                                gather_src_slots, du, de, layer * E + de, dcs);
                            drain_ok = false;
                            break;
                        }
                    }
                    if (!drain_ok) {
                        dst_vram = -1;
                    } else {
                        s_demand_slots_used = 0;
                        s_demand_drain_start = m;
                    }
                }
            }
            if (dst_vram >= 0) {
                if (rslot >= 0) {
                    submitted = submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, rslot, dst_vram, slab_bytes, PRIO_DEMAND, epoch, true,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds);
                } else {
                    if (best_ri >= 0 && tile_start < 0 && (!exclusive_ram || is_bypass)) {
                        new_rslot = static_cast<int32_t>(rbase + best_ri);
                    }
                    submitted = submit_expert_disk_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, dst_vram, new_rslot, slab_bytes, PRIO_DEMAND, epoch, true,
                        vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds);
                }
            }

            if (!submitted) {
                gather_src_slots[u] = -1;
                wait_comp_slots[u] = -1;
                wait_cookies[u] = 0;
                if (wait_n_cmds != nullptr) wait_n_cmds[u] = 0;
            } else {
                s_demand_slots_used += static_cast<uint32_t>(n_cmds);
                if (!is_bypass) {
                    if (dst_vi >= 0) s_vscore[dst_vi] = UINT64_MAX;
                    if (do_excl_d2h_demote) {
                        vram_owner[dst_vram] = e;
                        admit_score[idx] = ADMIT_THRESHOLD;
                    } else {
                        int32_t old_e = vram_owner[dst_vram];
                        if (old_e >= 0) {
                            int old_idx = layer * E + old_e;
                            if (vram_slot[old_idx] == dst_vram) vram_slot[old_idx] = -1;
                            if (inflight_slot[old_idx] == dst_vram) {
                                inflight_slot[old_idx] = -1;
                                inflight_is_bypass[old_idx] = 0;
                                if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                            }
                            if (exclusive_ram) admit_score[old_idx] = 0;
                        }
                        vram_owner[dst_vram] = e;
                    }
                } else {
                    int32_t old_idx = vram_owner[dst_vram];
                    if (old_idx >= 0) {
                        if (inflight_slot[old_idx] == dst_vram && inflight_is_bypass[old_idx] == 1) {
                            inflight_slot[old_idx] = -1;
                            inflight_is_bypass[old_idx] = 0;
                            if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                        }
                    }
                    vram_owner[dst_vram] = idx;
                    if (exclusive_ram && rslot_cur < 0 && tile_start < 0) {
                        admit_score[idx] = 1;
                    }
                }

                vram_pin_step[dst_vram] = step_clock;
                vram_last_use[dst_vram] = step_clock;

                if (rslot >= 0) {
                    if (exclusive_ram && !is_bypass) {
                        ram_slot[idx] = -1;
                        ram_owner[rslot] = -1;
                        ram_last_use[rslot] = 0;
                    } else {
                        ram_last_use[rslot] = step_clock;
                    }
                    ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[rslot] = cookie;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
                    if (rslot >= rbase && rslot < rbase + rcap) {
                        s_rscore[rslot - rbase] = UINT64_MAX;
                    }
                    dir_meta[14] += 1;
                } else {
                    if (new_rslot >= 0) {
                        s_rscore[best_ri] = UINT64_MAX;
                        int32_t old_re = ram_owner[new_rslot];
                        if (old_re >= 0) {
                            int old_ridx = layer * E + old_re;
                            if (ram_slot[old_ridx] == new_rslot) ram_slot[old_ridx] = -1;
                            if (ram_inflight_slot[old_ridx] == new_rslot) {
                                ram_inflight_slot[old_ridx] = -1;
                                if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                            }
                        }
                        ram_owner[new_rslot] = e;
                        ram_last_use[new_rslot] = step_clock;
                        ram_slot_comp[new_rslot] = static_cast<int32_t>(cslot);
                        ram_slot_cookie[new_rslot] = cookie;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[new_rslot] = n_cmds;
                        ram_inflight_slot[idx] = new_rslot;
                        ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                        ram_inflight_cookie[idx] = cookie;
                        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = n_cmds;
                    }
                    dir_meta[15] += 1;
                }

                vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
                vram_slot_cookie[dst_vram] = cookie;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_vram] = n_cmds;
                inflight_slot[idx] = dst_vram;
                inflight_is_bypass[idx] = is_bypass ? 1 : 0;
                inflight_comp[idx] = static_cast<int32_t>(cslot);
                inflight_cookie[idx] = cookie;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;
                gather_src_slots[u] = dst_vram;
                wait_comp_slots[u] = static_cast<int32_t>(cslot);
                wait_cookies[u] = cookie;
                if (wait_n_cmds != nullptr) wait_n_cmds[u] = n_cmds;

                if (do_excl_d2h_demote && !is_bypass) {
                    int32_t vic_vram = static_cast<int32_t>(vbase + vic_vi);
                    int32_t dst_ram = static_cast<int32_t>(rbase + best_ri);
                    int32_t old_e = vram_owner[vic_vram];
                    if (old_e >= 0) {
                        int old_idx = layer * E + old_e;
                        uint32_t d2h_cslot = 0;
                        uint64_t d2h_cookie = 0;
                        uint8_t d2h_ncmds = 1;
                        if (submit_expert_dev_to_host(
                                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                                s_tail, s_cached_head, dir_meta, atom_cfg,
                                old_idx, vic_vram, dst_ram, slab_bytes, PRIO_WARM, epoch, true,
                                vram_slot_needs_unpack, ram_slot_format, d2h_cslot, d2h_cookie, d2h_ncmds)) {
                            s_vscore[vic_vi] = UINT64_MAX;
                            s_rscore[best_ri] = UINT64_MAX;
                            if (vram_slot[old_idx] == vic_vram) vram_slot[old_idx] = -1;
                            if (inflight_slot[old_idx] == vic_vram) {
                                inflight_slot[old_idx] = -1;
                                inflight_is_bypass[old_idx] = 0;
                                if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                            }
                            admit_score[old_idx] = 0;
                            vram_owner[vic_vram] = -1;
                            vram_last_use[vic_vram] = 0;
                            vram_slot_comp[vic_vram] = static_cast<int32_t>(d2h_cslot);
                            vram_slot_cookie[vic_vram] = d2h_cookie;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[vic_vram] = d2h_ncmds;

                            int32_t old_re = ram_owner[dst_ram];
                            if (old_re >= 0) {
                                int old_ridx = layer * E + old_re;
                                if (ram_slot[old_ridx] == dst_ram) ram_slot[old_ridx] = -1;
                                if (ram_inflight_slot[old_ridx] == dst_ram) {
                                    ram_inflight_slot[old_ridx] = -1;
                                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                                }
                            }
                            ram_owner[dst_ram] = old_e;
                            ram_last_use[dst_ram] = step_clock;
                            ram_slot_comp[dst_ram] = static_cast<int32_t>(d2h_cslot);
                            ram_slot_cookie[dst_ram] = d2h_cookie;
                            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[dst_ram] = d2h_ncmds;
                            ram_inflight_slot[old_idx] = dst_ram;
                            ram_inflight_comp[old_idx] = static_cast<int32_t>(d2h_cslot);
                            ram_inflight_cookie[old_idx] = d2h_cookie;
                            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_idx] = d2h_ncmds;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_tail > s_start_tail) {
        commit_ring_tail(hdr, ring_cap, s_tail);
    }
    }  // if (M > 0)

    if (wait_inline != 0) {
        __syncthreads();
        for (int u = tid; u < U; u += 256) {
            int32_t cs = wait_comp_slots[u];
            if (cs < 0) continue;
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                    read_n_cmds(wait_n_cmds, u), wait_cookies[u], is_dev)) {
                int e = s_active_e[u];
                invalidate_failed_transfer(
                    vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                    ram_inflight_slot, ram_inflight_comp,
                    vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                    gather_src_slots, u, e, layer * E + e, cs);
                continue;
            }
            int e = s_active_e[u];
            int idx = layer * E + e;
            int32_t s = inflight_slot[idx];
            if (s >= 0) {
                if (inflight_is_bypass[idx] == 0) {
                    vram_slot[idx] = s;
                    vram_owner[s] = e;
                } else {
                    if (vram_owner[s] == idx) vram_owner[s] = -1;
                }
                vram_slot_comp[s] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                inflight_slot[idx] = -1;
                inflight_is_bypass[idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
            }
            int32_t rs = ram_inflight_slot[idx];
            if (rs >= 0 && ram_inflight_comp[idx] == cs) {
                ram_slot[idx] = rs;
                ram_owner[rs] = e;
                ram_slot_comp[rs] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
                ram_inflight_slot[idx] = -1;
                if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
            } else {
                int32_t rhit = ram_slot[idx];
                if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                    ram_slot_comp[rhit] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
                }
            }
        }
    }
}

// ==================== Kernel 4: Wait on Pending Demand Cookies & Coalesced 188-SM uint4 Gather / Unpack ====================

__global__ void tiered_moe_wait_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    const int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* vram_slot_comp,
    int32_t* ram_owner,
    int32_t* ram_slot_comp,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    const int32_t* active_count_ptr,
    const int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    const int32_t* wait_comp_slots,
    const uint64_t* wait_cookies,
    const uint8_t* wait_n_cmds,
    int layer, int E
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int U = *active_count_ptr;
    const int tid = threadIdx.x;
    if (tid >= U) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint32_t comp_slots = hdr->completion_slots;
    for (int u = tid; u < U; u += blockDim.x) {
        int32_t cs = wait_comp_slots[u];
        if (cs < 0) continue;
        int e = active_expert_ids[u];
        int idx = layer * E + e;
        if (!wait_cookie_group(
                hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                read_n_cmds(wait_n_cmds, u), wait_cookies[u], is_dev)) {
            invalidate_failed_transfer(
                vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                ram_inflight_slot, ram_inflight_comp,
                vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                gather_src_slots, u, e, idx, cs);
            continue;
        }
        int32_t s = inflight_slot[idx];
        if (s >= 0) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = s;
                vram_owner[s] = e;
            } else {
                if (vram_owner[s] == idx) vram_owner[s] = -1;
            }
            vram_slot_comp[s] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }
        int32_t rs = ram_inflight_slot[idx];
        if (rs >= 0 && ram_inflight_comp[idx] == cs) {
            ram_slot[idx] = rs;
            ram_owner[rs] = e;
            ram_slot_comp[rs] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        } else {
            int32_t rhit = ram_slot[idx];
            if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                ram_slot_comp[rhit] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
            }
        }
    }
}

// 188-SM coalesced 16-byte (uint4) copy from DEVICE_POOL slots into shared contiguous b12x staging buffers.
// Zero int64 divisions and zero inner-loop branches for full GDDR7 saturation (~1.6 TB/s).
__global__ void tiered_moe_gather_kernel(
    const uint8_t* __restrict__ device_pool,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    float* __restrict__ stg_a1g,
    float* __restrict__ stg_w1a,
    float* __restrict__ stg_a2g,
    float* __restrict__ stg_w2a,
    const float* __restrict__ layer_a1g,
    const float* __restrict__ layer_w1a,
    const float* __restrict__ layer_a2g,
    const float* __restrict__ layer_w2a,
    int64_t slab_bytes,
    int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s
) {
    const int U = *active_count_ptr;
    if (U <= 0) return;

    // Copy per-expert FP32 scales on block 0; zero failed entries (`gather_src_slots[u] < 0`).
    if (blockIdx.x == 0) {
        for (int u = threadIdx.x; u < U; u += blockDim.x) {
            if (gather_src_slots[u] < 0) {
                stg_a1g[u] = 0.0f;
                stg_w1a[u] = 0.0f;
                stg_a2g[u] = 0.0f;
                stg_w2a[u] = 0.0f;
            } else {
                int e = active_expert_ids[u];
                stg_a1g[u] = layer_a1g[e];
                stg_w1a[u] = layer_w1a[e];
                stg_a2g[u] = layer_a2g[e];
                stg_w2a[u] = layer_w2a[e];
            }
        }
    }

    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const int64_t off_w2 = v_w1;
    const int64_t off_w1s = v_w1 + v_w2;
    const int64_t off_w2s = off_w1s + v_w1s;

    uint4* dst_w1 = reinterpret_cast<uint4*>(stg_w1);
    uint4* dst_w2 = reinterpret_cast<uint4*>(stg_w2);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = zero4;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = zero4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = zero4;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = zero4;
            continue;
        }
        const uint4* src = reinterpret_cast<const uint4*>(
            device_pool + static_cast<int64_t>(src_slot) * slab_bytes);

        uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
        for (int64_t i = start; i < v_w1; i += stride) d1[i] = __ldg(src + i);

        const uint4* s2 = src + off_w2;
        uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
        for (int64_t i = start; i < v_w2; i += stride) d2[i] = __ldg(s2 + i);

        const uint4* s1s = src + off_w1s;
        uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
        for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

        const uint4* s2s = src + off_w2s;
        uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
        for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
    }
}

// Fused canonical gather-or-unpack kernel: VRAM hits run the coalesced uint4 gather loop;
// misses (`vram_slot_needs_unpack[src_slot] != 0`) unpack raw MXFP4 atoms directly into
// `stg_w1[u]`/`stg_w2[u]` and copy SFB into `stg_w1s[u]`/`stg_w2s[u]` with zero redundant copy.
__global__ void tiered_moe_gather_or_unpack_w4a8_kernel(
    const int64_t* __restrict__ dir_meta,
    const uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    float* __restrict__ stg_a1g,
    float* __restrict__ stg_w1a,
    float* __restrict__ stg_a2g,
    float* __restrict__ stg_w2a,
    const float* __restrict__ layer_a1g,
    const float* __restrict__ layer_w1a,
    const float* __restrict__ layer_a2g,
    const float* __restrict__ layer_w2a,
    int64_t slab_bytes,
    int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s,
    CanonicalAtomConfig atom_cfg,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack
) {
    const int U = *active_count_ptr;
    if (U <= 0) return;

    if (blockIdx.x == 0) {
        for (int u = threadIdx.x; u < U; u += blockDim.x) {
            if (gather_src_slots[u] < 0) {
                stg_a1g[u] = 0.0f;
                stg_w1a[u] = 0.0f;
                stg_a2g[u] = 0.0f;
                stg_w2a[u] = 0.0f;
            } else {
                int e = active_expert_ids[u];
                stg_a1g[u] = layer_a1g[e];
                stg_w1a[u] = layer_w1a[e];
                stg_a2g[u] = layer_a2g[e];
                stg_w2a[u] = layer_w2a[e];
            }
        }
    }

    const bool full_res = (dir_meta[12] != 0);
    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const int64_t off_w2 = v_w1;
    const int64_t off_w1s = v_w1 + v_w2;
    const int64_t off_w2s = off_w1s + v_w1s;
    const int64_t raw_sfb_off_u4 =
        (static_cast<int64_t>(atom_cfg.atoms_per_expert) * static_cast<int64_t>(atom_cfg.atom_bytes)) >> 4;

    uint4* dst_w1 = reinterpret_cast<uint4*>(stg_w1);
    uint4* dst_w2 = reinterpret_cast<uint4*>(stg_w2);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = zero4;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = zero4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = zero4;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = zero4;
            continue;
        }
        const uint8_t* slot_ptr = device_pool + static_cast<int64_t>(src_slot) * slab_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(slot_ptr);
        const bool needs_unpack = (!full_res) && (vram_slot_needs_unpack[src_slot] != 0);

        if (!needs_unpack) {
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = __ldg(src + i);

            const uint4* s2 = src + off_w2;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = __ldg(s2 + i);

            const uint4* s1s = src + off_w1s;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

            const uint4* s2s = src + off_w2s;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
        } else {
            unpack_canonical_w4a8_slot_range(
                slot_ptr,
                stg_w1 + static_cast<int64_t>(u) * b_w1,
                stg_w2 + static_cast<int64_t>(u) * b_w2,
                start, stride,
                atom_cfg.atoms_per_expert, atom_cfg.atom_bytes,
                hidden_size, i_atom, n64_repack, b_w1, b_w2);

            const uint4* s1s = src + raw_sfb_off_u4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

            const uint4* s2s = src + raw_sfb_off_u4 + v_w1s;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
        }
    }
}

// Write canonical unpacked w13/w2 from staging back into `device_pool[src_slot]` for miss slots
// so subsequent VRAM hits and DEV_TO_HOST demotions observe canonical b12x W4A8 storage.
__global__ void tiered_moe_writeback_unpacked_kernel(
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ gather_src_slots,
    const uint8_t* __restrict__ stg_w1,
    const uint8_t* __restrict__ stg_w2,
    int64_t slab_bytes,
    int64_t b_w1,
    int64_t b_w2
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const uint4* src_w1 = reinterpret_cast<const uint4*>(stg_w1);
    const uint4* src_w2 = reinterpret_cast<const uint4*>(stg_w2);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0 || vram_slot_needs_unpack[src_slot] == 0) continue;

        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        uint4* dst = reinterpret_cast<uint4*>(device_pool + static_cast<int64_t>(src_slot) * slab_bytes);

        const uint4* s1 = src_w1 + static_cast<int64_t>(u) * v_w1;
        for (int64_t i = start; i < v_w1; i += stride) dst[i] = __ldg(s1 + i);

        uint4* dst2 = dst + v_w1;
        const uint4* s2 = src_w2 + static_cast<int64_t>(u) * v_w2;
        for (int64_t i = start; i < v_w2; i += stride) dst2[i] = __ldg(s2 + i);
    }
}

__global__ void tiered_moe_clear_unpacked_flags_kernel(
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ gather_src_slots
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const int32_t s = gather_src_slots[u];
        if (s >= 0 && vram_slot_needs_unpack[s] != 0) {
            vram_slot_needs_unpack[s] = 0;
        }
    }
}

static void launch_demand_and_remap_impl(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end, int wait_inline,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_demand_and_remap");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_demand_and_remap");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_demand_and_remap_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(),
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
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_local_ids.data_ptr<int32_t>(), out_weights.data_ptr<float>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(), wait_comp_slots.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, T_cap, top_k, S_active, tile_start, tile_end, wait_inline, atom_cfg);
}

void tiered_moe_demand_and_remap(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    launch_demand_and_remap_impl(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_expert_ids, gather_src_slots, wait_comp_slots, wait_cookies,
        layer, E, S_active, tile_start, tile_end, 0,
        vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_inflight_n_cmds,
        ram_slot_format, vram_slot_needs_unpack, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_slot_expected);
}

void tiered_moe_demand_and_wait(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    launch_demand_and_remap_impl(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_expert_ids, gather_src_slots, wait_comp_slots, wait_cookies,
        layer, E, S_active, tile_start, tile_end, 1,
        vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_inflight_n_cmds,
        ram_slot_format, vram_slot_needs_unpack, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_slot_expected);
}

void tiered_moe_wait_and_gather(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta, torch::Tensor device_pool,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    torch::Tensor stg_w1, torch::Tensor stg_w2, torch::Tensor stg_w1s, torch::Tensor stg_w2s,
    torch::Tensor stg_a1g, torch::Tensor stg_w1a, torch::Tensor stg_a2g, torch::Tensor stg_w2a,
    torch::Tensor layer_a1g, torch::Tensor layer_w1a, torch::Tensor layer_a2g, torch::Tensor layer_w2a,
    int layer, int E, int64_t slab_bytes, int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    int hidden_size, int i_atom, int n64_repack
) {
    // Materialize post-wait kernels before tiered_moe_wait_kernel launches so
    // CUDA lazy module loading cannot serialize against the concurrent host DMA stream.
    static uint64_t gather_loaded_mask = 0;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
        const uint64_t bit = uint64_t{1} << cur_dev;
        if ((gather_loaded_mask & bit) == 0) {
            cudaFuncAttributes attr{};
            bool ok = (cudaFuncGetAttributes(&attr, tiered_moe_gather_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_gather_or_unpack_w4a8_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_writeback_unpacked_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_clear_unpacked_flags_kernel) == cudaSuccess);
            if (ok) {
                gather_loaded_mask |= bit;
            }
        }
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_wait_and_gather");
    if (atoms_per_expert > 0) {
        TORCH_CHECK(
            vram_slot_needs_unpack.has_value(),
            "canonical multi-extent wait_and_gather requires vram_slot_needs_unpack");
        validate_canonical_unpack_geometry(
            atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, b_w1, b_w2,
            "tiered_moe_wait_and_gather", /*require_inplace_fit=*/true);
        const int64_t expected_slab =
            static_cast<int64_t>(atoms_per_expert) * atom_bytes + sfb_bytes;
        TORCH_CHECK(
            slab_bytes == expected_slab,
            "tiered_moe_wait_and_gather: canonical slab_bytes (", slab_bytes,
            ") != atoms_per_expert * atom_bytes + sfb_bytes (", expected_slab, ")");
        TORCH_CHECK(
            b_w1s >= 0 && b_w2s >= 0 && (b_w1s % 16) == 0 && (b_w2s % 16) == 0
                && b_w1s + b_w2s <= sfb_bytes,
            "tiered_moe_wait_and_gather: SFB bytes (", b_w1s, " + ", b_w2s,
            ") must be non-negative 16-byte multiples within sfb_bytes (", sfb_bytes, ")");
    }
    tiered_moe_wait_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E);

    if (atoms_per_expert <= 0) {
        tiered_moe_gather_kernel<<<752, 256, 0, stream>>>(
            device_pool.data_ptr<uint8_t>(),
            active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(stg_w1.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2.data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
            stg_a1g.data_ptr<float>(), stg_w1a.data_ptr<float>(),
            stg_a2g.data_ptr<float>(), stg_w2a.data_ptr<float>(),
            layer_a1g.data_ptr<float>(), layer_w1a.data_ptr<float>(),
            layer_a2g.data_ptr<float>(), layer_w2a.data_ptr<float>(),
            slab_bytes, b_w1, b_w2, b_w1s, b_w2s);
    } else {
        uint8_t* v_unpk_ptr = vram_slot_needs_unpack->data_ptr<uint8_t>();
        tiered_moe_gather_or_unpack_w4a8_kernel<<<752, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            device_pool.data_ptr<uint8_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(stg_w1.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2.data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
            stg_a1g.data_ptr<float>(), stg_w1a.data_ptr<float>(),
            stg_a2g.data_ptr<float>(), stg_w2a.data_ptr<float>(),
            layer_a1g.data_ptr<float>(), layer_w1a.data_ptr<float>(),
            layer_a2g.data_ptr<float>(), layer_w2a.data_ptr<float>(),
            slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            atom_cfg, hidden_size, i_atom, n64_repack);

        tiered_moe_writeback_unpacked_kernel<<<752, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            device_pool.data_ptr<uint8_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(stg_w1.data_ptr()),
            reinterpret_cast<const uint8_t*>(stg_w2.data_ptr()),
            slab_bytes, b_w1, b_w2);

        tiered_moe_clear_unpacked_flags_kernel<<<1, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>());
    }
}

void tiered_moe_wait_only(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> wait_n_cmds
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_wait_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        nullptr,
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E);
}

}  // namespace tiered_moe
