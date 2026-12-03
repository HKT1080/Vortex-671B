#include "memory/moe_memory_planner.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>

namespace vortex::moe {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

void distribute_slots_across_classes(
    uint64_t                          budget_bytes,
    uint32_t                          total_layers,
    std::vector<ExpertSizeClassPlan>& classes,
    bool                              for_pinned
) {
    if (classes.empty() || total_layers == 0U || budget_bytes == 0ULL) {
        return;
    }

    uint64_t used_bytes = 0ULL;

    // Buoc 1: Phan bo theo ty le so layer cua tung lop kich thuoc
    for (auto& cls : classes) {
        const uint64_t share = (budget_bytes * static_cast<uint64_t>(cls.layer_count))
                             / static_cast<uint64_t>(total_layers);
        const uint32_t slots = static_cast<uint32_t>(share / static_cast<uint64_t>(cls.slot_bytes));
        if (for_pinned) {
            cls.pinned_slots = slots;
        } else {
            cls.pageable_slots = slots;
        }
        used_bytes += static_cast<uint64_t>(slots) * static_cast<uint64_t>(cls.slot_bytes);
    }

    // Buoc 2: Tan dung phan du ngan sach de bo sung khe cho cac lop con trong
    uint64_t remain = (budget_bytes > used_bytes) ? (budget_bytes - used_bytes) : 0ULL;
    bool progress = true;
    while (progress && remain > 0ULL) {
        progress = false;
        for (auto& cls : classes) {
            if (remain >= static_cast<uint64_t>(cls.slot_bytes)) {
                if (for_pinned) {
                    cls.pinned_slots += 1U;
                } else {
                    cls.pageable_slots += 1U;
                }
                remain -= static_cast<uint64_t>(cls.slot_bytes);
                progress = true;
            }
        }
    }
}

} // namespace

uint64_t MemoryTierPlanner::compute_kv_cache_bytes(const Qwen3MoeConfig& cfg, uint32_t max_seq_len) noexcept {
    // FP8 E4M3 cho K va V + FP16 scale moi head cho K va V
    const uint64_t per_tok_data   = static_cast<uint64_t>(cfg.kv_dim()) * 2ULL;          // K + V (1 B/el)
    const uint64_t per_tok_scales = static_cast<uint64_t>(cfg.num_kv_heads) * 2ULL * 2ULL; // K + V (__half)
    return static_cast<uint64_t>(cfg.num_layers) * static_cast<uint64_t>(max_seq_len)
         * (per_tok_data + per_tok_scales);
}

uint32_t MemoryTierPlanner::compute_layer_attn_packed_bytes(const MoeLayerDiskDesc& layer) noexcept {
    const uint64_t b = align_up_u64(layer.attn_q.total_bytes, kTensorAlignBytes)
                     + align_up_u64(layer.attn_k.total_bytes, kTensorAlignBytes)
                     + align_up_u64(layer.attn_v.total_bytes, kTensorAlignBytes)
                     + align_up_u64(layer.attn_o.total_bytes, kTensorAlignBytes);
    return static_cast<uint32_t>(align_up_u64(b, kSectorBytes));
}

uint32_t MemoryTierPlanner::compute_layer_router_norm_packed_bytes(const MoeLayerDiskDesc& layer) noexcept {
    const uint64_t b = align_up_u64(layer.attn_norm.total_bytes,    kTensorAlignBytes)
                     + align_up_u64(layer.attn_q_norm.total_bytes,  kTensorAlignBytes)
                     + align_up_u64(layer.attn_k_norm.total_bytes,  kTensorAlignBytes)
                     + align_up_u64(layer.ffn_norm.total_bytes,     kTensorAlignBytes)
                     + align_up_u64(layer.ffn_gate_inp.total_bytes, kTensorAlignBytes);
    return static_cast<uint32_t>(align_up_u64(b, kTensorAlignBytes));
}

bool MemoryTierPlanner::query_system_ram(
    uint64_t& out_total_phys,
    uint64_t& out_avail_phys,
    bool      trim_working_set
) noexcept {
    if (trim_working_set) {
        SetProcessWorkingSetSize(
            GetCurrentProcess(),
            static_cast<SIZE_T>(-1),
            static_cast<SIZE_T>(-1)
        );
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(MEMORYSTATUSEX);
    if (!GlobalMemoryStatusEx(&ms)) {
        out_total_phys = 0ULL;
        out_avail_phys = 0ULL;
        return false;
    }
    out_total_phys = static_cast<uint64_t>(ms.ullTotalPhys);
    out_avail_phys = static_cast<uint64_t>(ms.ullAvailPhys);
    return true;
}

bool MemoryTierPlanner::compute_plan(
    const MoeModelIndex&     index,
    const MemoryPlanOptions& opts,
    MemoryPlanDetails&       out_details,
    std::string&             out_error
) {
    out_details = MemoryPlanDetails{};
    out_error.clear();

    if (!index.is_valid()) {
        out_error = "MemoryTierPlanner: MoeModelIndex khong hop le.";
        return false;
    }

    // Khoi tao CUDA context va doc dung luong VRAM trong thuc te
    size_t free_vram  = 0ULL;
    size_t total_vram = 0ULL;
    const cudaError_t cerr = cudaMemGetInfo(&free_vram, &total_vram);
    if (cerr != cudaSuccess) {
        out_error = std::string("cudaMemGetInfo that bai: ") + cudaGetErrorString(cerr);
        return false;
    }

    out_details.vram_total_bytes   = static_cast<uint64_t>(total_vram);
    out_details.vram_free_at_start = static_cast<uint64_t>(free_vram);

    if (!query_system_ram(out_details.ram_total_phys_bytes, out_details.ram_avail_phys_bytes, true)) {
        out_error = "GlobalMemoryStatusEx that bai.";
        return false;
    }

    // 1. Tinh thanh phan co dinh bat buoc tren VRAM
    const uint32_t num_layers = index.config.num_layers;

    uint64_t total_router_norm = align_up_u64(index.output_norm.total_bytes, kTensorAlignBytes);
    uint64_t total_attn_all    = 0ULL;
    uint32_t max_attn_layer    = 0U;
    std::vector<uint32_t> per_layer_attn(num_layers, 0U);

    std::map<uint32_t, uint32_t> size_class_counts;
    for (uint32_t l = 0U; l < num_layers; ++l) {
        const auto& L = index.layers[l];
        total_router_norm += compute_layer_router_norm_packed_bytes(L);
        per_layer_attn[l]  = compute_layer_attn_packed_bytes(L);
        total_attn_all    += per_layer_attn[l];
        max_attn_layer     = std::max(max_attn_layer, per_layer_attn[l]);
        size_class_counts[L.single_expert_packed_bytes()] += 1U;
    }

    const uint32_t ring_slot_bytes = static_cast<uint32_t>(
        align_up_u64(index.max_expert_packed_bytes, kSectorBytes)
    );
    const uint64_t kv_bytes      = compute_kv_cache_bytes(index.config, opts.runtime_max_seq_len);
    const uint64_t ring_bytes    = static_cast<uint64_t>(opts.vram_ring_slots) * static_cast<uint64_t>(ring_slot_bytes);
    const uint64_t scratch_bytes = opts.vram_scratchpad_bytes;

    // Ngan sach VRAM kha dung thuc te = free_vram - WDDM safety - (optional) Draft 1.7B reserve
    const uint64_t vram_reserved_base = opts.vram_wddm_safety_bytes
                                      + (opts.reserve_draft_vram ? opts.draft_reserve_bytes : 0ULL);
    if (out_details.vram_free_at_start <= vram_reserved_base) {
        out_error = "VRAM trong khong du sau khi tru vung an toan WDDM va Draft reserve.";
        return false;
    }

    // Cho phep vuot moc kVramHardCeilingBytes (5000 MiB) neu GPU thuc te > 6 GiB,
    // nhung tren RTX 4050 6 GiB luon khoa trong gioi han free_vram - wddm_safety
    const uint64_t usable_vram = out_details.vram_free_at_start - vram_reserved_base;
    const uint64_t fixed_vram  = total_router_norm + kv_bytes + ring_bytes + scratch_bytes;

    if (usable_vram <= fixed_vram) {
        std::ostringstream oss;
        oss << "Ngan sach VRAM kha dung (" << (static_cast<double>(usable_vram) / kMiB)
            << " MiB) khong du cho Router+KV+Ring+Scratch (" << (static_cast<double>(fixed_vram) / kMiB) << " MiB).";
        out_error = oss.str();
        return false;
    }

    out_details.vram_usable_budget     = usable_vram;
    out_details.vram_kv_cache_bytes    = kv_bytes;
    out_details.vram_router_norm_bytes = total_router_norm;
    out_details.vram_expert_ring_bytes = ring_bytes;
    out_details.vram_scratchpad_bytes  = scratch_bytes;
    out_details.max_attn_layer_bytes   = max_attn_layer;

    // 2. Phan bo Attention layers: uu tien ghim toi da (94/94 neu du VRAM)
    const uint64_t avail_for_attn_and_lm = usable_vram - fixed_vram;
    uint32_t vram_attn_layers = 0U;
    uint64_t vram_attn_bytes  = 0ULL;
    uint64_t ram_attn_bytes   = 0ULL;
    uint64_t attn_staging     = 0ULL;

    if (total_attn_all <= avail_for_attn_and_lm) {
        // Ca 94/94 lop Attention nam gon trong VRAM -> 0 MiB staging!
        vram_attn_layers = num_layers;
        vram_attn_bytes  = total_attn_all;
        attn_staging     = 0ULL;
    } else {
        // Phai spill mot phan Attention xuong Pinned RAM -> tru 2-slot Attention Staging Ring tren VRAM
        attn_staging = 2ULL * static_cast<uint64_t>(max_attn_layer);
        const uint64_t cap_for_attn = (avail_for_attn_and_lm > attn_staging)
                                    ? (avail_for_attn_and_lm - attn_staging) : 0ULL;
        for (uint32_t l = 0U; l < num_layers; ++l) {
            if (vram_attn_bytes + per_layer_attn[l] <= cap_for_attn) {
                vram_attn_bytes += per_layer_attn[l];
                ++vram_attn_layers;
            } else {
                ram_attn_bytes += per_layer_attn[l];
            }
        }
    }

    // 3. Quyet dinh vi tri LM Head (output.weight)
    const uint64_t lm_head_aligned = align_up_u64(index.output.total_bytes, kSectorBytes);
    const uint64_t vram_used_so_far = fixed_vram + vram_attn_bytes + attn_staging;
    const uint64_t vram_leftover    = (usable_vram > vram_used_so_far) ? (usable_vram - vram_used_so_far) : 0ULL;

    bool lm_head_in_vram = false;
    if (opts.prefer_lm_head_in_vram && !opts.reserve_draft_vram && vram_leftover >= lm_head_aligned) {
        lm_head_in_vram = true;
    }

    out_details.vram_attn_bytes         = vram_attn_bytes;
    out_details.vram_attn_staging_bytes = attn_staging;
    out_details.vram_lm_head_bytes      = lm_head_in_vram ? lm_head_aligned : 0ULL;

    // 4. Tinh ngan sach Host RAM (Pinned Tier-1A + Pageable Tier-1B co gian dong)
    const uint32_t bounce_slot_bytes = static_cast<uint32_t>(
        align_up_u64(index.max_expert_bounce_bytes, kSectorBytes)
    );
    const uint64_t bounce_pool_bytes = static_cast<uint64_t>(opts.bounce_pool_slots)
                                     * static_cast<uint64_t>(bounce_slot_bytes);
    const uint64_t static_pinned_bytes = ram_attn_bytes + (lm_head_in_vram ? 0ULL : lm_head_aligned);

    out_details.bounce_pool_slots       = opts.bounce_pool_slots;
    out_details.bounce_slot_bytes       = bounce_slot_bytes;
    out_details.ram_bounce_pool_bytes   = bounce_pool_bytes;
    out_details.ram_static_pinned_bytes = static_pinned_bytes;

    // Tong RAM kha dung de cap phat cho ca static pinned + bounce + expert cache
    const uint64_t ram_avail_after_os = (out_details.ram_avail_phys_bytes > opts.ram_os_free_reserve)
                                      ? (out_details.ram_avail_phys_bytes - opts.ram_os_free_reserve)
                                      : 0ULL;

    const uint64_t mandatory_ram = static_pinned_bytes + bounce_pool_bytes;
    const uint64_t total_cache_budget = (ram_avail_after_os > mandatory_ram)
                                      ? (ram_avail_after_os - mandatory_ram)
                                      : 0ULL;

    // Tier-1A Pinned Cache: khong vuot qua tran tong cudaHostAlloc (ram_pinned_total_cap)
    const uint64_t max_pinned_for_cache = (opts.ram_pinned_total_cap > mandatory_ram)
                                        ? (opts.ram_pinned_total_cap - mandatory_ram)
                                        : 0ULL;
    const uint64_t pinned_cache_budget  = std::min(total_cache_budget, max_pinned_for_cache);

    // Tier-1B Pageable Cache: phan con lai cua RAM trong (khong vuot ram_pageable_hard_cap)
    const uint64_t remain_for_pageable  = (total_cache_budget > pinned_cache_budget)
                                        ? (total_cache_budget - pinned_cache_budget)
                                        : 0ULL;
    const uint64_t pageable_cache_budget = std::min(remain_for_pageable, opts.ram_pageable_hard_cap);

    // Xay dung bang Size-Class Slab Plans (vd. 6.52 MiB x 79L va 7.31 MiB x 15L -> 0% phan manh noi)
    out_details.size_classes.clear();
    out_details.size_classes.reserve(size_class_counts.size());
    for (const auto& [packed_b, lcnt] : size_class_counts) {
        ExpertSizeClassPlan cls{};
        cls.packed_bytes = packed_b;
        cls.slot_bytes   = static_cast<uint32_t>(align_up_u64(packed_b, kSectorBytes));
        cls.layer_count  = lcnt;
        out_details.size_classes.push_back(cls);
    }

    distribute_slots_across_classes(pinned_cache_budget,   num_layers, out_details.size_classes, true);
    distribute_slots_across_classes(pageable_cache_budget, num_layers, out_details.size_classes, false);

    uint32_t total_pinned_slots   = 0U;
    uint32_t total_pageable_slots = 0U;
    uint64_t actual_pinned_cache  = 0ULL;
    uint64_t actual_page_cache    = 0ULL;

    for (const auto& cls : out_details.size_classes) {
        total_pinned_slots   += cls.pinned_slots;
        total_pageable_slots += cls.pageable_slots;
        actual_pinned_cache  += static_cast<uint64_t>(cls.pinned_slots)   * static_cast<uint64_t>(cls.slot_bytes);
        actual_page_cache    += static_cast<uint64_t>(cls.pageable_slots) * static_cast<uint64_t>(cls.slot_bytes);
    }

    out_details.ram_pinned_cache_bytes   = actual_pinned_cache;
    out_details.ram_pageable_cache_bytes = actual_page_cache;

    // Dien vao MemoryTierPlan chuan
    auto& p = out_details.plan;
    p.vram_attn_layers       = vram_attn_layers;
    p.lm_head_in_vram        = lm_head_in_vram;
    p.reserve_draft_vram     = opts.reserve_draft_vram;
    p.vram_ring_slots        = opts.vram_ring_slots;
    p.vram_ring_slot_bytes   = ring_slot_bytes;
    p.vram_hot_expert_slots  = 0U;
    p.ram_pinned_exp_slots   = total_pinned_slots;
    p.ram_page_exp_slots     = total_pageable_slots;
    p.ram_page_budget_bytes  = actual_page_cache;
    p.est_vram_used_bytes    = vram_used_so_far + out_details.vram_lm_head_bytes;
    p.est_ram_used_bytes     = static_pinned_bytes + bounce_pool_bytes + actual_pinned_cache + actual_page_cache;

    return true;
}

std::string MemoryTierPlanner::format_plan(const MemoryPlanDetails& d, const MoeModelIndex& index) {
    const auto& p = d.plan;
    const uint32_t total_experts = index.config.num_layers * index.config.num_experts;
    const uint32_t total_cached  = p.ram_pinned_exp_slots + p.ram_page_exp_slots;
    const double   cache_pct     = (total_experts > 0U)
        ? (100.0 * static_cast<double>(total_cached) / static_cast<double>(total_experts)) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "=== Vortex-MoE Tiered Memory Plan ===\n";
    oss << "  [VRAM] Total=" << (static_cast<double>(d.vram_total_bytes) / kMiB)
        << " MiB | Free@Start=" << (static_cast<double>(d.vram_free_at_start) / kMiB)
        << " MiB | Usable=" << (static_cast<double>(d.vram_usable_budget) / kMiB)
        << " MiB (DraftReserve=" << (p.reserve_draft_vram ? "ON" : "OFF") << ")\n";
    oss << "    Attention VRAM : " << p.vram_attn_layers << "/" << index.config.num_layers
        << " layers (" << (static_cast<double>(d.vram_attn_bytes) / kMiB) << " MiB)";
    if (d.vram_attn_staging_bytes > 0ULL) {
        oss << " + StagingRing " << (static_cast<double>(d.vram_attn_staging_bytes) / kMiB) << " MiB";
    }
    oss << "\n";
    oss << "    Router + Norms : " << (static_cast<double>(d.vram_router_norm_bytes) / kMiB) << " MiB\n";
    oss << "    FP8 KV Cache   : " << (static_cast<double>(d.vram_kv_cache_bytes) / kMiB) << " MiB\n";
    oss << "    Expert Ring    : " << p.vram_ring_slots << " slots x "
        << (static_cast<double>(p.vram_ring_slot_bytes) / kMiB) << " MiB = "
        << (static_cast<double>(d.vram_expert_ring_bytes) / kMiB) << " MiB\n";
    oss << "    Scratchpad     : " << (static_cast<double>(d.vram_scratchpad_bytes) / kMiB) << " MiB\n";
    oss << "    LM Head        : " << (p.lm_head_in_vram ? "VRAM" : "Pinned RAM")
        << " (" << (static_cast<double>(index.output.total_bytes) / kMiB) << " MiB)\n";
    oss << "    Est VRAM Used  : " << (static_cast<double>(p.est_vram_used_bytes) / kMiB)
        << " MiB (Headroom vs Free@Start: "
        << (static_cast<double>(d.vram_free_at_start - p.est_vram_used_bytes) / kMiB) << " MiB)\n";

    oss << "  [HOST RAM] Total=" << (static_cast<double>(d.ram_total_phys_bytes) / kGiB)
        << " GiB | Avail@Start=" << (static_cast<double>(d.ram_avail_phys_bytes) / kGiB) << " GiB\n";
    oss << "    Static Pinned  : " << (static_cast<double>(d.ram_static_pinned_bytes) / kMiB)
        << " MiB (Spill Attn + LM Head)\n";
    oss << "    Bounce Pool    : " << d.bounce_pool_slots << " x "
        << (static_cast<double>(d.bounce_slot_bytes) / kMiB) << " MiB = "
        << (static_cast<double>(d.ram_bounce_pool_bytes) / kMiB) << " MiB\n";
    oss << "    Tier-1A Pinned : " << p.ram_pinned_exp_slots << " experts ("
        << (static_cast<double>(d.ram_pinned_cache_bytes) / kMiB) << " MiB)\n";
    oss << "    Tier-1B Page   : " << p.ram_page_exp_slots << " experts ("
        << (static_cast<double>(d.ram_pageable_cache_bytes) / kMiB) << " MiB)\n";
    oss << "    Cache Coverage : " << total_cached << "/" << total_experts
        << " experts (" << cache_pct << "% of all experts)\n";
    for (size_t i = 0; i < d.size_classes.size(); ++i) {
        const auto& c = d.size_classes[i];
        oss << "      Class[" << i << "] " << (static_cast<double>(c.packed_bytes) / kMiB)
            << " MiB (" << c.layer_count << "L): Pinned=" << c.pinned_slots
            << ", Pageable=" << c.pageable_slots << "\n";
    }
    oss << "    Est RAM Used   : " << (static_cast<double>(p.est_ram_used_bytes) / kGiB) << " GiB\n";
    return oss.str();
}

} // namespace vortex::moe
