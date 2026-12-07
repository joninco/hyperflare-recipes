// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "unpack_w4a8.cuh"

namespace tiered_moe {

// ==================== Kernel 1: Startup Tuning Graph Initialization & Pre-Warm ====================

__global__ void tiered_moe_init_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const float* layer_weights,
    const int32_t* priority_order,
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
    int64_t comp_slot_expected_len,
    int32_t* status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint32_t state = ld_acquire_sys_u32(&hdr->worker_state);
    const uint32_t abi = ld_acquire_sys_u32(&hdr->abi_version);
    if (abi == 0 && state == 0) {
        // Warmup/capture outside Helios runs against a zeroed control region.
        *status_out = 0;
        return;
    }
    if (abi != ABI_VERSION || state != STATE_RUNNING) {
        // Non-zero control header with non-running worker or incompatible ABI must fail startup.
        *status_out = 1;
        return;
    }

    const uint32_t comp_slots = hdr->completion_slots;
    if (!canonical_atom_config_valid(atom_cfg)) {
        *status_out = 1;
        return;
    }
    if (comp_slot_expected != nullptr && comp_slot_expected_len < static_cast<int64_t>(comp_slots)) {
        *status_out = 1;
        return;
    }
    const int disk_cmds = static_cast<int>(canonical_disk_cmds(atom_cfg));
    if (L <= 0 || E <= 0 || E > SMEM_CAP || slab_bytes <= 0
        || hdr->ring_capacity < static_cast<uint32_t>(2 * disk_cmds)
        || comp_slots < static_cast<uint32_t>(2 * disk_cmds)) {
        *status_out = 1;
        return;
    }
    if (atom_cfg.atoms_per_expert > 0) {
        const int64_t expected_slab =
            static_cast<int64_t>(atom_cfg.atoms_per_expert) * static_cast<int64_t>(atom_cfg.atom_bytes)
            + static_cast<int64_t>(atom_cfg.sfb_bytes);
        if (expected_slab != slab_bytes) {
            *status_out = 1;
            return;
        }
    }

    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    int64_t total_vram = static_cast<int64_t>(hdr->device_pool_bytes / static_cast<uint64_t>(slab_bytes));
    int64_t total_ram = static_cast<int64_t>(hdr->host_pool_bytes / static_cast<uint64_t>(slab_bytes));
    if (total_vram > max_vram_slots) total_vram = max_vram_slots;
    if (total_ram > max_ram_slots) total_ram = max_ram_slots;

    const int64_t total_exp = static_cast<int64_t>(L) * static_cast<int64_t>(E);
    const int64_t min_step_slots = min(static_cast<int64_t>(E), static_cast<int64_t>(min(s_active_max, MAX_STAGING_SLOTS)));
    if (total_vram < min_step_slots) {
        *status_out = 1;
        return;
    }

    const bool full_resident = (total_vram >= total_exp);
    int64_t bypass_cap = 0;
    if (!full_resident) {
        // Guarantee bypass_cap >= min_step_slots so a single step's active experts can always
        // be pinned simultaneously even when a layer receives zero persistent VRAM slots.
        bypass_cap = max(static_cast<int64_t>(min_bypass), min_step_slots);
        if (bypass_cap > total_vram / 4) {
            bypass_cap = max(min_step_slots, total_vram / 4);
        }
        if (bypass_cap > total_vram) bypass_cap = total_vram;
    }
    const int64_t persist_vram = total_vram - bypass_cap;

    // Advance the 23-bit init generation tag in bits [40..62] of dir_meta[9] (keeping bit 63 clear
    // so cookies stay positive int64 values and never collide with UINT64_MAX). Stale entries in
    // comp_slot_expected from an earlier init generation are ignored even if re-init omits that buffer.
    const uint64_t prev_cookie_gen = (static_cast<uint64_t>(dir_meta[9]) >> 40) & 0x7fffffULL;
    const uint64_t next_cookie_gen = (prev_cookie_gen == 0x7fffffULL) ? 1ULL : (prev_cookie_gen + 1ULL);

    dir_meta[0] = L;
    dir_meta[1] = E;
    dir_meta[2] = slab_bytes;
    dir_meta[3] = total_vram;
    dir_meta[4] = total_ram;
    dir_meta[5] = persist_vram;  // bypass_base
    dir_meta[6] = bypass_cap;
    dir_meta[7] = 1;  // step_clock
    dir_meta[8] = 0;  // bypass_cursor
    dir_meta[9] = static_cast<int64_t>(next_cookie_gen << 40);  // next_cookie (hi23=init_gen, lo40=seq)
    dir_meta[10] = 1; // current_epoch
    dir_meta[11] = 0; // comp_cursor
    dir_meta[12] = full_resident ? 1 : 0;
    dir_meta[13] = 0;
    dir_meta[14] = 0;
    dir_meta[15] = 0;

    // Reset tables and completion slots so re-initialization starts from clean cookie state.
    for (uint32_t i = 0; i < comp_slots; ++i) {
        comp[i] = 0;
        if (comp_slot_expected != nullptr) {
            comp_slot_expected[i] = 0;
        }
    }
    for (int i = 0; i < L * E; ++i) {
        vram_slot[i] = -1;
        ram_slot[i] = -1;
        inflight_slot[i] = -1;
        inflight_is_bypass[i] = 0;
        inflight_comp[i] = -1;
        inflight_cookie[i] = 0;
        ram_inflight_slot[i] = -1;
        ram_inflight_comp[i] = -1;
        ram_inflight_cookie[i] = 0;
        admit_score[i] = 0;
        if (inflight_n_cmds != nullptr) inflight_n_cmds[i] = 0;
        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[i] = 0;
    }
    for (int64_t s = 0; s < total_vram; ++s) {
        vram_owner[s] = -1;
        vram_last_use[s] = 0;
        vram_pin_step[s] = 0;
        vram_slot_comp[s] = -1;
        vram_slot_cookie[s] = 0;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
        if (vram_slot_needs_unpack != nullptr) vram_slot_needs_unpack[s] = 0;
    }
    for (int64_t s = 0; s < total_ram; ++s) {
        ram_owner[s] = -1;
        ram_last_use[s] = 0;
        ram_slot_comp[s] = -1;
        ram_slot_cookie[s] = 0;
        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
        if (ram_slot_format != nullptr) ram_slot_format[s] = RAM_FMT_RAW;
    }

    // Partition persistent VRAM slots non-uniformly by layer_weights[L]
    float w_sum = 0.0f;
    for (int l = 0; l < L; ++l) w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
    int64_t v_assigned = 0;
    for (int l = 0; l < L; ++l) {
        float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
        int64_t cap = full_resident
            ? E
            : static_cast<int64_t>(floorf((wl / w_sum) * static_cast<float>(persist_vram)));
        if (cap > E) cap = E;
        if (cap < 0) cap = 0;
        m_vram_cap(dir_meta, l) = cap;
        v_assigned += cap;
    }
    // Distribute remainder round-robin to layers below E
    for (int pass = 0; pass < 4 && v_assigned < persist_vram; ++pass) {
        for (int l = 0; l < L && v_assigned < persist_vram; ++l) {
            if (m_vram_cap(dir_meta, l) < E) {
                m_vram_cap(dir_meta, l) += 1;
                v_assigned += 1;
            }
        }
    }
    int64_t v_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = v_cur;
        v_cur += m_vram_cap(dir_meta, l);
    }

    // Partition RAM slots across layers.
    int64_t r_assigned = 0;
    if (!full_resident && total_ram > 0) {
        if (total_ram >= total_exp) {
            for (int l = 0; l < L; ++l) {
                m_ram_cap(dir_meta, l) = E;
                r_assigned += E;
            }
        } else {
            int64_t rem_exp_total = 0;
            float rem_w_sum = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int64_t vcap_l = m_vram_cap(dir_meta, l);
                const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                const int64_t need = E - v_warm_l;
                if (need > 0) {
                    rem_exp_total += need;
                    rem_w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                }
                m_ram_cap(dir_meta, l) = 0;
            }
            const int64_t r_target = min(total_ram, rem_exp_total);
            if (rem_w_sum > 0.0f && r_target > 0) {
                for (int l = 0; l < L; ++l) {
                    const int64_t vcap_l = m_vram_cap(dir_meta, l);
                    const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                    const int64_t need = E - v_warm_l;
                    if (need <= 0) continue;
                    float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                    int64_t cap = static_cast<int64_t>(floorf((wl / rem_w_sum) * static_cast<float>(r_target)));
                    if (cap > need) cap = need;
                    if (cap < 0) cap = 0;
                    m_ram_cap(dir_meta, l) = cap;
                    r_assigned += cap;
                }
                while (r_assigned < r_target) {
                    int64_t prev = r_assigned;
                    for (int l = 0; l < L && r_assigned < r_target; ++l) {
                        const int64_t vcap_l = m_vram_cap(dir_meta, l);
                        const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                        if (m_ram_cap(dir_meta, l) < E - v_warm_l) {
                            m_ram_cap(dir_meta, l) += 1;
                            r_assigned += 1;
                        }
                    }
                    if (r_assigned == prev) break;
                }
            }
        }
    } else {
        for (int l = 0; l < L; ++l) m_ram_cap(dir_meta, l) = 0;
    }
    int64_t r_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_ram_base(dir_meta, l) = r_cur;
        r_cur += m_ram_cap(dir_meta, l);
    }

    // Pre-warm VRAM + RAM experts in pipelined batches, scaling batch size by `disk_cmds` so
    // multi-extent experts never exceed half the ring or completion table before flushing.
    constexpr int MAX_INIT_BATCH = 256;
    uint32_t batch_cslots[MAX_INIT_BATCH];
    uint64_t batch_cookies[MAX_INIT_BATCH];
    uint8_t batch_ncmds[MAX_INIT_BATCH];
    int batch_cnt = 0;
    const int batch_limit = max(1, min(MAX_INIT_BATCH, min(
        static_cast<int>(hdr->ring_capacity / static_cast<uint32_t>(2 * disk_cmds)),
        static_cast<int>(comp_slots / static_cast<uint32_t>(2 * disk_cmds)))));

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

    auto flush_init_batch = [&]() -> bool {
        if (tail > start_tail) {
            commit_ring_tail(hdr, ring_cap, tail);
            start_tail = tail;
        }
        for (int b = 0; b < batch_cnt; ++b) {
            if (!wait_cookie_group(hdr, comp, comp_slots, batch_cslots[b], batch_ncmds[b], batch_cookies[b], is_dev)) {
                return false;
            }
        }
        batch_cnt = 0;
        return true;
    };

    for (int l = 0; l < L; ++l) {
        const int64_t vbase = m_vram_base(dir_meta, l);
        const int64_t vcap = m_vram_cap(dir_meta, l);
        const int64_t rbase = m_ram_base(dir_meta, l);
        const int64_t rcap = m_ram_cap(dir_meta, l);
        const bool inclusive = (!full_resident && rcap >= E);

        if (inclusive) {
            // 1. Stream top rcap experts [0 .. rcap) from NVMe into Host RAM
            for (int64_t i = 0; i < rcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_disk_to_host(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        l * E + e, rs, slab_bytes, PRIO_DEMAND, 1, true,
                        ram_slot_format, cslot, cookie, n_cmds)) {
                    *status_out = 4;
                    return;
                }
                ram_slot[l * E + e] = rs;
                ram_owner[rs] = e;
                ram_last_use[rs] = static_cast<uint64_t>(rcap - i);
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 5; return; }
                }
            }
            if (!flush_init_batch()) { *status_out = 5; return; }

            // 2. Copy top vcap experts [0 .. vcap) from Host RAM -> VRAM over PCIe
            for (int64_t i = 0; i < vcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                int32_t vs = static_cast<int32_t>(vbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        l * E + e, rs, vs, slab_bytes, PRIO_DEMAND, 1, true,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds)) {
                    *status_out = 2;
                    return;
                }
                vram_slot[l * E + e] = vs;
                vram_owner[vs] = e;
                vram_last_use[vs] = static_cast<uint64_t>(vcap - i);
                admit_score[l * E + e] = ADMIT_THRESHOLD;
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 3; return; }
                }
            }
            continue;
        }

        const bool exclusive_ram_l = (!full_resident && is_exclusive_ram_layer(vcap, rcap, E));
        const int64_t clean_ring = exclusive_ram_l ? excl_clean_ring(vcap) : int64_t{0};
        const int64_t v_warm = vcap - clean_ring;

        for (int64_t i = 0; i < v_warm; ++i) {
            int e = priority_order[l * E + i];
            int32_t s = static_cast<int32_t>(vbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            if (!submit_expert_disk_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    l * E + e, s, -1, slab_bytes, PRIO_DEMAND, 1, true,
                    vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds)) {
                *status_out = 2;
                return;
            }
            vram_slot[l * E + e] = s;
            vram_owner[s] = e;
            vram_last_use[s] = static_cast<uint64_t>(v_warm - i);
            admit_score[l * E + e] = ADMIT_THRESHOLD;
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            batch_ncmds[batch_cnt] = n_cmds;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 3; return; }
            }
        }

        for (int64_t i = 0; i < rcap && (v_warm + i) < E; ++i) {
            int e = priority_order[l * E + v_warm + i];
            int32_t s = static_cast<int32_t>(rbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            if (!submit_expert_disk_to_host(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    l * E + e, s, slab_bytes, PRIO_DEMAND, 1, true,
                    ram_slot_format, cslot, cookie, n_cmds)) {
                *status_out = 4;
                return;
            }
            ram_slot[l * E + e] = s;
            ram_owner[s] = e;
            ram_last_use[s] = static_cast<uint64_t>(rcap - i);
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            batch_ncmds[batch_cnt] = n_cmds;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 5; return; }
            }
        }
    }

    if (!flush_init_batch()) { *status_out = 6; return; }
    // Advance step_clock past initial priority timestamps so runtime touches strictly dominate startup order.
    dir_meta[7] = static_cast<int64_t>(E) + 2;

    *status_out = 0;
}

// Fixed-grid CUDA-graph-safe startup unpacker: each block `b < s_active_max` owns staging slot `b`
// exclusively (`stg_w1[b]`, `stg_w2[b]`) and converts every preloaded VRAM slot `slot = b + k * gridDim.x`
// from raw canonical MXFP4 atoms into canonical b12x W4A8 layout in place, clearing `vram_slot_needs_unpack`.
__global__ void tiered_moe_init_unpack_w4a8_kernel(
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ status_out,
    uint8_t* __restrict__ device_pool,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ vram_slot_needs_unpack,
    int64_t slab_bytes,
    int64_t b_w1,
    int64_t b_w2,
    CanonicalAtomConfig atom_cfg,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack
) {
    if (dir_meta[0] <= 0 || *status_out != 0) return;
    const int64_t total_vram = dir_meta[3];
    const int b = static_cast<int>(blockIdx.x);
    uint8_t* scratch_w1 = stg_w1 + static_cast<int64_t>(b) * b_w1;
    uint8_t* scratch_w2 = stg_w2 + static_cast<int64_t>(b) * b_w2;
    const uint4* s1_u4 = reinterpret_cast<const uint4*>(scratch_w1);
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(scratch_w2);
    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;

    for (int64_t slot = b; slot < total_vram; slot += gridDim.x) {
        if (vram_slot_needs_unpack[slot] == 0) continue;
        uint8_t* slot_ptr = device_pool + slot * slab_bytes;
        unpack_canonical_w4a8_slot_range(
            slot_ptr, scratch_w1, scratch_w2,
            static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x),
            atom_cfg.atoms_per_expert, atom_cfg.atom_bytes,
            hidden_size, i_atom, n64_repack, b_w1, b_w2);
        __syncthreads();
        uint4* dst_w1 = reinterpret_cast<uint4*>(slot_ptr);
        uint4* dst_w2 = reinterpret_cast<uint4*>(slot_ptr + b_w1);
        for (int64_t i = threadIdx.x; i < v_w1; i += blockDim.x) dst_w1[i] = s1_u4[i];
        for (int64_t i = threadIdx.x; i < v_w2; i += blockDim.x) dst_w2[i] = s2_u4[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            vram_slot_needs_unpack[slot] = 0;
        }
    }
}

void tiered_moe_init(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor layer_weights, torch::Tensor priority_order,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> stg_w1,
    c10::optional<torch::Tensor> stg_w2,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    int64_t b_w1, int64_t b_w2, int hidden_size, int i_atom, int n64_repack,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_init");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_init");
    int64_t comp_expected_len = comp_slot_expected.has_value() ? comp_slot_expected->numel() : 0;
    auto stream = c10::cuda::getCurrentCUDAStream();
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;

    if (atoms_per_expert > 0) {
        TORCH_CHECK(
            device_pool.has_value() && stg_w1.has_value() && stg_w2.has_value() && v_unpk_ptr != nullptr,
            "canonical multi-extent init requires device_pool, stg_w1, stg_w2, and vram_slot_needs_unpack");
        TORCH_CHECK(s_active_max > 0, "canonical init unpack requires positive s_active_max");
        validate_canonical_unpack_geometry(
            atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, b_w1, b_w2,
            "tiered_moe_init", /*require_inplace_fit=*/true);
        const int64_t expected_slab =
            static_cast<int64_t>(atoms_per_expert) * atom_bytes + sfb_bytes;
        TORCH_CHECK(
            slab_bytes == expected_slab,
            "tiered_moe_init: canonical slab_bytes (", slab_bytes,
            ") != atoms_per_expert * atom_bytes + sfb_bytes (", expected_slab, ")");
        // Materialize tiered_moe_init_unpack_w4a8_kernel before tiered_moe_init_kernel launches so
        // CUDA lazy module loading cannot deadlock against the concurrent host DMA worker.
        static uint64_t init_unpack_loaded_mask = 0;
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t{1} << cur_dev;
            if ((init_unpack_loaded_mask & bit) == 0) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, tiered_moe_init_unpack_w4a8_kernel) == cudaSuccess) {
                    init_unpack_loaded_mask |= bit;
                }
            }
        }
    }

    tiered_moe_init_kernel<<<1, 1, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        layer_weights.data_ptr<float>(),
        priority_order.data_ptr<int32_t>(),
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
        v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr,
        comp_expected_ptr, comp_expected_len,
        status_out.data_ptr<int32_t>(),
        L, E, slab_bytes, max_vram_slots, max_ram_slots, min_bypass, s_active_max,
        atom_cfg);

    if (atoms_per_expert > 0) {
        tiered_moe_init_unpack_w4a8_kernel<<<s_active_max, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            status_out.data_ptr<int32_t>(),
            device_pool->data_ptr<uint8_t>(),
            reinterpret_cast<uint8_t*>(stg_w1->data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w2->data_ptr()),
            v_unpk_ptr,
            slab_bytes, b_w1, b_w2, atom_cfg, hidden_size, i_atom, n64_repack);
    }
}

}  // namespace tiered_moe
