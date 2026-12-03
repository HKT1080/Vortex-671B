#include "memory/deepseek_memory_planner.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace vortex::deepseek {

namespace {

double to_mib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double to_gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

uint64_t compute_layer_norms_f32_bytes(const DeepSeekLayerDiskDesc& layer) noexcept {
    using vortex::moe::align_up_u64;
    using vortex::moe::kTensorAlignBytes;

    uint64_t total = 0ULL;
    auto add_vec = [&](const vortex::moe::GgufTensorSpan& s) {
        if (s.is_valid()) {
            const uint64_t elems = s.ne[0] * s.ne[1];
            total += align_up_u64(elems * sizeof(float), kTensorAlignBytes);
        }
    };
    add_vec(layer.attn_norm);
    add_vec(layer.attn_q_a_norm);
    add_vec(layer.attn_kv_a_norm);
    add_vec(layer.ffn_norm);
    add_vec(layer.exp_probs_bias);
    return total;
}

} // namespace

bool DeepSeekMemoryPlanner::build_plan(
    const DeepSeekModelIndex&     index,
    const DeepSeekPlannerOptions& opts,
    DeepSeekDetailedPlan&         out,
    std::string&                  out_error
) {
    out = DeepSeekDetailedPlan{};
    out_error.clear();

    if (!index.is_valid()) {
        out_error = "DeepSeekModelIndex khong hop le khi lap ke hoach bo nho.";
        return false;
    }

    out.options                   = opts;
    out.dual_slab_threshold_bytes = opts.dual_slab_threshold_bytes;

    const auto&    cfg        = index.config;
    const uint32_t num_layers = cfg.num_layers;

    out.layer_layouts.resize(num_layers);
    out.layer_hot_tier.assign(num_layers, vortex::moe::ResidencyTier::kRamPageable);
    out.layer_slab_kind.assign(num_layers, DeepSeekSlabKind::kStandard);

    // 1. Quet VRAM & Host RAM thuc te cua he thong
    size_t cu_free  = 0ULL;
    size_t cu_total = 0ULL;
    const cudaError_t cu_err = cudaMemGetInfo(&cu_free, &cu_total);
    if (cu_err == cudaSuccess && cu_total > 0ULL) {
        out.vram_free_at_plan_bytes = static_cast<uint64_t>(cu_free);
        out.vram_total_phys_bytes   = static_cast<uint64_t>(cu_total);
    } else {
        out.vram_total_phys_bytes   = 6144ULL * 1024ULL * 1024ULL;
        out.vram_free_at_plan_bytes = 5080ULL * 1024ULL * 1024ULL;
    }

    MEMORYSTATUSEX mem_st{};
    mem_st.dwLength = sizeof(mem_st);
    if (GlobalMemoryStatusEx(&mem_st)) {
        out.ram_total_phys_bytes           = static_cast<uint64_t>(mem_st.ullTotalPhys);
        out.ram_avail_phys_at_plan_bytes   = static_cast<uint64_t>(mem_st.ullAvailPhys);
        out.ram_avail_commit_at_plan_bytes = static_cast<uint64_t>(mem_st.ullAvailPageFile);
    } else {
        out.ram_total_phys_bytes           = 16384ULL * 1024ULL * 1024ULL;
        out.ram_avail_phys_at_plan_bytes   = 10240ULL * 1024ULL * 1024ULL;
        out.ram_avail_commit_at_plan_bytes = 16384ULL * 1024ULL * 1024ULL;
    }

    // 2. Tinh layout Hot Weights tung layer va phan tach Dual-Slab cho 58 lop MoE
    uint64_t max_moe_hot_pack   = 0ULL;
    uint64_t max_dense_mla_pack = 0ULL;
    uint64_t max_dense_ffn_pack = 0ULL;
    uint64_t total_routers_norms_vram = vortex::moe::align_up_u64(
        index.output_norm.ne[0] * sizeof(float),
        vortex::moe::kTensorAlignBytes
    );

    uint32_t max_std_packed   = 0U;
    uint32_t max_super_packed = 0U;

    for (uint32_t l = 0U; l < num_layers; ++l) {
        const auto& desc = index.layers[l];
        out.layer_layouts[l] = DeepSeekLayerHotLayout::from_disk_desc(desc);
        const auto& lay      = out.layer_layouts[l];

        total_routers_norms_vram += compute_layer_norms_f32_bytes(desc);
        if (!desc.is_dense) {
            total_routers_norms_vram += vortex::moe::align_up_u64(
                desc.router_vram_f16_bytes(),
                vortex::moe::kTensorAlignBytes
            );
            max_moe_hot_pack = std::max(max_moe_hot_pack, lay.total_pack_bytes);

            const uint32_t packed = desc.single_expert_packed_bytes();
            if (packed > out.dual_slab_threshold_bytes) {
                out.layer_slab_kind[l] = DeepSeekSlabKind::kSuperWeight;
                ++out.num_super_moe_layers;
                max_super_packed = std::max(max_super_packed, packed);
            } else {
                out.layer_slab_kind[l] = DeepSeekSlabKind::kStandard;
                ++out.num_std_moe_layers;
                max_std_packed = std::max(max_std_packed, packed);
            }
        } else {
            max_dense_mla_pack = std::max(max_dense_mla_pack, lay.mla_pack_bytes);
            max_dense_ffn_pack = std::max(max_dense_ffn_pack, lay.ffn_pack_bytes);
        }
    }

    // Neu tat ca lop deu vuot nguong (model quant cao), gop ve Standard Slab duy nhat
    if (out.num_std_moe_layers == 0U && out.num_super_moe_layers > 0U) {
        out.num_std_moe_layers   = out.num_super_moe_layers;
        max_std_packed           = max_super_packed;
        out.num_super_moe_layers = 0U;
        max_super_packed         = 0U;
        for (uint32_t l = 0U; l < num_layers; ++l) {
            out.layer_slab_kind[l] = DeepSeekSlabKind::kStandard;
        }
    }

    // 3. Lap ngan sach VRAM (RTX 4050 6GB, tran cung 5000 MiB, hieu chinh Base WDDM 920 MiB)
    const uint64_t vram_safe_phys = (out.vram_total_phys_bytes > 1024ULL * 1024ULL * 1024ULL)
        ? (out.vram_total_phys_bytes - 1024ULL * 1024ULL * 1024ULL)
        : out.vram_total_phys_bytes;
    out.vram_effective_ceiling_bytes = std::min(opts.vram_hard_ceiling_bytes, vram_safe_phys);

    out.vram_cuda_overhead_bytes = opts.cuda_context_overhead_bytes;
    out.vram_routers_norms_bytes = total_routers_norms_vram;
    out.vram_scratchpad_bytes    = opts.scratchpad_bytes;
    out.vram_draft_reserve_bytes = opts.reserve_draft_vram ? opts.draft_vram_reserve_bytes : 0ULL;

    const uint64_t mla_kv_bytes = cfg.mla_kv_cache_total_bytes(opts.runtime_max_seq_len, opts.kv_k_pe_fp16);

    const uint32_t ring_slot_bytes = static_cast<uint32_t>(
        vortex::moe::align_up_u64(index.max_expert_packed_bytes, vortex::moe::kTensorAlignBytes)
    );
    const uint64_t ring_total_bytes = static_cast<uint64_t>(opts.vram_expert_ring_slots) * ring_slot_bytes;

    // 1 khe Staging chua du 1 lop MoE (MLA+Shared ~136.25 MiB) hoac Dense MLA (~105.51 MiB);
    // 2 khe Staging lien ke (~272.50 MiB) chua tron Dense FFN (~245.11 MiB) cua L0..L2!
    const uint64_t half_dense_ffn = vortex::moe::align_up_u64(
        (max_dense_ffn_pack + 1ULL) / 2ULL,
        vortex::moe::kTensorAlignBytes
    );
    const uint64_t staging_slot_u64 = vortex::moe::align_up_u64(
        std::max({ max_moe_hot_pack, max_dense_mla_pack, half_dense_ffn }),
        vortex::moe::kTensorAlignBytes
    );
    const uint64_t staging_total_bytes = static_cast<uint64_t>(kDsVramHotStagingSlots) * staging_slot_u64;

    const uint64_t fixed_vram_bytes =
        out.vram_cuda_overhead_bytes +
        out.vram_routers_norms_bytes +
        mla_kv_bytes +
        out.vram_scratchpad_bytes +
        ring_total_bytes +
        staging_total_bytes +
        out.vram_draft_reserve_bytes;

    if (fixed_vram_bytes > out.vram_effective_ceiling_bytes) {
        out_error = "Tong hang muc VRAM co dinh (" + std::to_string(static_cast<uint64_t>(to_mib(fixed_vram_bytes))) +
                    " MiB) vuot qua tran VRAM (" +
                    std::to_string(static_cast<uint64_t>(to_mib(out.vram_effective_ceiling_bytes))) + " MiB).";
        return false;
    }

    const uint64_t vram_hot_budget = out.vram_effective_ceiling_bytes - fixed_vram_bytes;

    // Uu tien ghim toi da cac lop MoE dau (L3..L26, ~23-24 lop) tren VRAM
    // va giu L0..L2 Dense (350.62 MiB/lop) tren Pageable RAM.
    uint64_t static_hot_used = 0ULL;
    for (uint32_t l = cfg.leading_dense_blocks; l < num_layers; ++l) {
        const uint64_t need = out.layer_layouts[l].total_pack_bytes;
        if (static_hot_used + need <= vram_hot_budget) {
            out.layer_hot_tier[l] = vortex::moe::ResidencyTier::kVramResident;
            static_hot_used      += need;
            ++out.vram_resident_moe_layers;
            if (out.first_vram_moe_layer < 0) {
                out.first_vram_moe_layer = static_cast<int32_t>(l);
            }
            out.last_vram_moe_layer = static_cast<int32_t>(l);
        }
    }

    // Neu con du VRAM (VD: GPU >= 12GB), ghim them cac lop Dense L0..L2
    for (uint32_t l = 0U; l < cfg.leading_dense_blocks && l < num_layers; ++l) {
        const uint64_t need = out.layer_layouts[l].total_pack_bytes;
        if (static_hot_used + need <= vram_hot_budget) {
            out.layer_hot_tier[l] = vortex::moe::ResidencyTier::kVramResident;
            static_hot_used      += need;
            ++out.vram_resident_dense_layers;
        }
    }

    bool     lm_head_in_vram = false;
    uint64_t lm_head_vram_b  = 0ULL;
    if (opts.allow_lm_head_in_vram &&
        (static_hot_used + index.output.total_bytes <= vram_hot_budget)) {
        lm_head_in_vram = true;
        lm_head_vram_b  = index.output.total_bytes;
    }

    out.vram_expert_ring_total_bytes = ring_total_bytes;
    out.vram_hot_staging_total_bytes = staging_total_bytes;
    out.vram_static_hot_pool_bytes   = static_hot_used;

    // 4. Lap ngan sach Host RAM (16GB DDR5, siet chat Pinned <= 1.75 GiB cho Hot Spillover)
    const uint32_t bounce_slot_bytes = static_cast<uint32_t>(
        vortex::moe::align_up_u64(index.max_expert_bounce_bytes, vortex::moe::kSectorBytes)
    );
    const uint64_t bounce_total_bytes = static_cast<uint64_t>(opts.ram_bounce_slots) * bounce_slot_bytes;

    // Gioi han Pinned RAM cho Hot Spillover o muc opts.max_pinned_ram_bytes (1792 MiB)
    // va khong vuot qua 45% RAM trong sau khi tru du phong OS -> phan con lai dung Pageable RAM (>6 GiB/s PCIe).
    const uint64_t avail_above_os = (out.ram_avail_phys_at_plan_bytes > opts.ram_os_free_reserve_bytes)
        ? (out.ram_avail_phys_at_plan_bytes - opts.ram_os_free_reserve_bytes)
        : 0ULL;
    const uint64_t hot_pinned_cap = std::min(
        opts.max_pinned_ram_bytes,
        (avail_above_os * 45ULL) / 100ULL
    );

    uint64_t hot_pinned_used = 0ULL;

    // Phan bo spillover cho cac lop MoE: toi da hot_pinned_cap vao Pinned, phan con lai vao Pageable
    for (uint32_t l = cfg.leading_dense_blocks; l < num_layers; ++l) {
        if (out.layer_hot_tier[l] == vortex::moe::ResidencyTier::kVramResident) {
            continue;
        }
        const uint64_t need = out.layer_layouts[l].total_pack_bytes;
        ++out.ram_spillover_moe_layers;
        if (hot_pinned_used + need <= hot_pinned_cap) {
            out.layer_hot_tier[l]     = vortex::moe::ResidencyTier::kRamPinned;
            hot_pinned_used          += need;
            out.ram_hot_pinned_bytes += need;
        } else {
            out.layer_hot_tier[l]       = vortex::moe::ResidencyTier::kRamPageable;
            out.ram_hot_pageable_bytes += need;
        }
    }

    // Cac lop Dense L0..L2 spillover dat o Pageable RAM (chi dung 1 lan dau luot)
    for (uint32_t l = 0U; l < cfg.leading_dense_blocks && l < num_layers; ++l) {
        if (out.layer_hot_tier[l] == vortex::moe::ResidencyTier::kVramResident) {
            continue;
        }
        const uint64_t need = out.layer_layouts[l].total_pack_bytes;
        ++out.ram_spillover_dense_layers;
        out.layer_hot_tier[l]       = vortex::moe::ResidencyTier::kRamPageable;
        out.ram_hot_pageable_bytes += need;
    }

    const uint64_t ram_hot_total    = out.ram_hot_pinned_bytes + out.ram_hot_pageable_bytes;
    const uint64_t ram_lm_head      = lm_head_in_vram ? 0ULL : index.output.total_bytes;
    const uint64_t ram_fixed_needed =
        bounce_total_bytes +
        ram_hot_total +
        ram_lm_head +
        opts.host_metadata_reserve_bytes;

    // Quy Dual-Slab Expert Cache:
    //  - Neu RAM trong hien tai du doi (avail_above_os > ram_fixed_needed), lay tron phan du.
    //  - Neu Windows 11 dang giu standby cache khien AvailPhys thap (~7.2 GiB tren may 16 GB),
    //    van mo khoa san toi thieu opts.min_expert_cache_bytes (2.50 GiB, Pageable) trong nguong an toan
    //    cua tong RAM vat ly (<= 66% TotalPhys) va han muc commit he thong (ullAvailPageFile).
    uint64_t avail_surplus = 0ULL;
    if (avail_above_os > ram_fixed_needed) {
        avail_surplus = avail_above_os - ram_fixed_needed;
    }

    const uint64_t total_phys_cap = (out.ram_total_phys_bytes > opts.ram_os_free_reserve_bytes)
        ? std::min(out.ram_total_phys_bytes - opts.ram_os_free_reserve_bytes,
                   (out.ram_total_phys_bytes * 66ULL) / 100ULL)
        : 0ULL;
    const uint64_t phys_cap_surplus = (total_phys_cap > ram_fixed_needed)
        ? (total_phys_cap - ram_fixed_needed)
        : 0ULL;

    const uint64_t commit_above_os = (out.ram_avail_commit_at_plan_bytes > opts.ram_os_free_reserve_bytes)
        ? (out.ram_avail_commit_at_plan_bytes - opts.ram_os_free_reserve_bytes)
        : 0ULL;
    const uint64_t commit_surplus = (commit_above_os > ram_fixed_needed)
        ? (commit_above_os - ram_fixed_needed)
        : 0ULL;

    const uint64_t guaranteed_floor = std::min({
        opts.min_expert_cache_bytes,
        phys_cap_surplus,
        commit_surplus
    });

    const uint64_t expert_cache_budget = std::max(avail_surplus, guaranteed_floor);
    out.ram_expert_cache_budget_bytes  = expert_cache_budget;

    const uint32_t std_slot_bytes = static_cast<uint32_t>(
        vortex::moe::align_up_u64(max_std_packed, vortex::moe::kTensorAlignBytes)
    );
    const uint32_t super_slot_bytes = static_cast<uint32_t>(
        vortex::moe::align_up_u64(max_super_packed, vortex::moe::kTensorAlignBytes)
    );

    uint32_t std_slots   = 0U;
    uint32_t super_slots = 0U;

    if (expert_cache_budget > 0ULL && std_slot_bytes > 0U) {
        if (out.num_super_moe_layers > 0U && super_slot_bytes > 0U) {
            const uint32_t max_possible_super = out.num_super_moe_layers * cfg.num_experts;
            const double   ratio              = std::clamp(opts.super_slab_budget_ratio, 0.03, 0.35);
            const uint64_t super_target       = static_cast<uint64_t>(static_cast<double>(expert_cache_budget) * ratio);

            super_slots = static_cast<uint32_t>(super_target / super_slot_bytes);
            if (super_slots == 0U && expert_cache_budget >= static_cast<uint64_t>(super_slot_bytes) * 4ULL) {
                super_slots = 2U;
            }
            super_slots = std::min(super_slots, max_possible_super);

            const uint64_t super_used       = static_cast<uint64_t>(super_slots) * super_slot_bytes;
            const uint64_t std_rem          = (expert_cache_budget > super_used) ? (expert_cache_budget - super_used) : 0ULL;
            const uint32_t max_possible_std = out.num_std_moe_layers * cfg.num_experts;
            std_slots = std::min(static_cast<uint32_t>(std_rem / std_slot_bytes), max_possible_std);
        } else {
            const uint32_t max_possible_std = out.num_std_moe_layers * cfg.num_experts;
            std_slots = std::min(static_cast<uint32_t>(expert_cache_budget / std_slot_bytes), max_possible_std);
        }
    }

    // Chi dung phan du (neu co) cua han muc hot_pinned_cap cho Expert Cache;
    // phan con lai dat o Pageable RAM de khong khoa cung RAM vat ly cua Windows 11.
    uint64_t pinned_rem = (hot_pinned_cap > hot_pinned_used) ? (hot_pinned_cap - hot_pinned_used) : 0ULL;
    uint64_t total_pinned_used = bounce_total_bytes + hot_pinned_used;

    if (super_slots > 0U && super_slot_bytes > 0U && pinned_rem >= super_slot_bytes) {
        out.ram_super_pinned_slots = std::min<uint32_t>(
            super_slots,
            static_cast<uint32_t>(pinned_rem / super_slot_bytes)
        );
        const uint64_t used = static_cast<uint64_t>(out.ram_super_pinned_slots) * super_slot_bytes;
        pinned_rem        -= used;
        total_pinned_used += used;
    }
    out.ram_super_pageable_slots = super_slots - out.ram_super_pinned_slots;

    if (std_slots > 0U && std_slot_bytes > 0U && pinned_rem >= std_slot_bytes) {
        out.ram_std_pinned_slots = std::min<uint32_t>(
            std_slots,
            static_cast<uint32_t>(pinned_rem / std_slot_bytes)
        );
        const uint64_t used = static_cast<uint64_t>(out.ram_std_pinned_slots) * std_slot_bytes;
        pinned_rem        -= used;
        total_pinned_used += used;
    }
    out.ram_std_pageable_slots = std_slots - out.ram_std_pinned_slots;

    out.ram_bounce_total_bytes = bounce_total_bytes;
    out.est_pinned_ram_bytes   = total_pinned_used;

    // 5. Dien tom tat DeepSeekMemoryPlan
    auto& p                     = out.plan;
    p.vram_resident_hot_layers  = out.vram_resident_moe_layers + out.vram_resident_dense_layers;
    p.vram_hot_staging_slots    = kDsVramHotStagingSlots;
    p.vram_hot_staging_bytes    = static_cast<uint32_t>(staging_slot_u64);
    p.vram_expert_ring_slots    = opts.vram_expert_ring_slots;
    p.vram_expert_ring_slot_b   = ring_slot_bytes;
    p.lm_head_in_vram           = lm_head_in_vram;
    p.reserve_draft_vram        = opts.reserve_draft_vram;
    p.mla_kv_cache_bytes        = mla_kv_bytes;
    p.est_vram_used_bytes       = fixed_vram_bytes + static_hot_used + lm_head_vram_b;

    p.ram_bounce_slots          = opts.ram_bounce_slots;
    p.ram_bounce_slot_bytes     = bounce_slot_bytes;
    p.ram_hot_spillover_bytes   = ram_hot_total;
    p.ram_lm_head_bytes         = ram_lm_head;
    p.ram_std_slab_slots        = std_slots;
    p.ram_std_slab_slot_bytes   = std_slot_bytes;
    p.ram_super_slab_slots      = super_slots;
    p.ram_super_slab_slot_bytes = super_slot_bytes;
    p.est_ram_used_bytes        = ram_fixed_needed
                                + static_cast<uint64_t>(std_slots) * std_slot_bytes
                                + static_cast<uint64_t>(super_slots) * super_slot_bytes;

    return true;
}

std::string DeepSeekMemoryPlanner::format_plan(const DeepSeekDetailedPlan& d) {
    const auto& p = d.plan;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    oss << "================================================================================\n";
    oss << "  VORTEX-671B HYBRID MEMORY PLAN (RTX 4050 6GB + 16GB DDR5 + Dual-Slab Cache)\n";
    oss << "================================================================================\n";
    oss << "  [1. VRAM Budget - Ceiling: " << to_mib(d.vram_effective_ceiling_bytes)
        << " MiB / Phys: " << to_mib(d.vram_total_phys_bytes)
        << " MiB (Free now: " << to_mib(d.vram_free_at_plan_bytes) << " MiB)]\n";
    oss << "    CUDA + WDDM + IQ Grids   : " << std::setw(8) << to_mib(d.vram_cuda_overhead_bytes) << " MiB\n";
    oss << "    58 F16 Routers + 61 Norms: " << std::setw(8) << to_mib(d.vram_routers_norms_bytes) << " MiB  (100% VRAM)\n";
    oss << "    MLA KV Cache (seq=" << d.options.runtime_max_seq_len << ")  : "
        << std::setw(8) << to_mib(p.mla_kv_cache_bytes) << " MiB  (c_KV FP8 + k_PE FP16)\n";
    oss << "    Compute Scratchpad       : " << std::setw(8) << to_mib(d.vram_scratchpad_bytes) << " MiB\n";
    oss << "    Expert VRAM Ring         : " << std::setw(8) << to_mib(d.vram_expert_ring_total_bytes)
        << " MiB  (" << p.vram_expert_ring_slots << " x " << to_mib(p.vram_expert_ring_slot_b) << " MiB)\n";
    oss << "    Hot Staging Double-Buf   : " << std::setw(8) << to_mib(d.vram_hot_staging_total_bytes)
        << " MiB  (" << p.vram_hot_staging_slots << " x " << to_mib(p.vram_hot_staging_bytes)
        << " MiB; 2-slot spans Dense FFN)\n";
    if (p.reserve_draft_vram) {
        oss << "    Draft Model Reserve      : " << std::setw(8) << to_mib(d.vram_draft_reserve_bytes) << " MiB\n";
    }
    oss << "    Static Resident Hot Pool : " << std::setw(8) << to_mib(d.vram_static_hot_pool_bytes)
        << " MiB  (" << d.vram_resident_moe_layers << " MoE layers";
    if (d.first_vram_moe_layer >= 0) {
        oss << " [L" << d.first_vram_moe_layer << "..L" << d.last_vram_moe_layer << "]";
    }
    if (d.vram_resident_dense_layers > 0U) {
        oss << " + " << d.vram_resident_dense_layers << " Dense";
    }
    oss << ")\n";
    oss << "    --------------------------------------------------------------------------\n";
    oss << "    ESTIMATED VRAM TOTAL     : " << std::setw(8) << to_mib(p.est_vram_used_bytes)
        << " MiB  (" << to_gib(p.est_vram_used_bytes) << " GiB) | WDDM Headroom: "
        << to_mib((d.vram_total_phys_bytes > p.est_vram_used_bytes) ? (d.vram_total_phys_bytes - p.est_vram_used_bytes) : 0ULL)
        << " MiB\n";
    oss << "--------------------------------------------------------------------------------\n";
    oss << "  [2. Host RAM Budget - Phys: " << to_gib(d.ram_total_phys_bytes)
        << " GiB | Avail: " << to_gib(d.ram_avail_phys_at_plan_bytes)
        << " GiB | CommitAvail: " << to_gib(d.ram_avail_commit_at_plan_bytes)
        << " GiB | OS Reserve: " << to_gib(d.options.ram_os_free_reserve_bytes) << " GiB]\n";
    oss << "    NVMe Pinned Bounce Pool  : " << std::setw(8) << to_mib(d.ram_bounce_total_bytes)
        << " MiB  (" << p.ram_bounce_slots << " x " << to_mib(p.ram_bounce_slot_bytes) << " MiB)\n";
    oss << "    Hot Spillover (Pinned)   : " << std::setw(8) << to_mib(d.ram_hot_pinned_bytes)
        << " MiB  (Cap: " << to_mib(d.options.max_pinned_ram_bytes) << " MiB)\n";
    oss << "    Hot Spillover (Pageable) : " << std::setw(8) << to_mib(d.ram_hot_pageable_bytes)
        << " MiB  (" << d.ram_spillover_dense_layers << " Dense + spillover MoE)\n";
    oss << "    LM Head (output.weight)  : " << std::setw(8) << to_mib(p.ram_lm_head_bytes)
        << " MiB  (" << (p.lm_head_in_vram ? "VRAM" : "Host RAM stream") << ")\n";
    oss << "    Dual-Slab Expert Cache   : " << std::setw(8)
        << to_mib(static_cast<uint64_t>(p.ram_std_slab_slots) * p.ram_std_slab_slot_bytes
                + static_cast<uint64_t>(p.ram_super_slab_slots) * p.ram_super_slab_slot_bytes)
        << " MiB  (Total " << (p.ram_std_slab_slots + p.ram_super_slab_slots) << " experts cached)\n";
    oss << "      - Standard Slab (" << d.num_std_moe_layers << "L)   : "
        << p.ram_std_slab_slots << " slots x " << to_mib(p.ram_std_slab_slot_bytes)
        << " MiB (Pinned=" << d.ram_std_pinned_slots << ", Pageable=" << d.ram_std_pageable_slots << ")\n";
    oss << "      - Super Slab    (" << d.num_super_moe_layers << "L)    : "
        << p.ram_super_slab_slots << " slots x " << to_mib(p.ram_super_slab_slot_bytes)
        << " MiB (Pinned=" << d.ram_super_pinned_slots << ", Pageable=" << d.ram_super_pageable_slots << ")\n";
    oss << "    --------------------------------------------------------------------------\n";
    oss << "    ESTIMATED RAM TOTAL      : " << std::setw(8) << to_mib(p.est_ram_used_bytes)
        << " MiB  (" << to_gib(p.est_ram_used_bytes) << " GiB) | Est. Pinned: "
        << to_gib(d.est_pinned_ram_bytes) << " GiB\n";
    oss << "================================================================================\n";

    return oss.str();
}

} // namespace vortex::deepseek
