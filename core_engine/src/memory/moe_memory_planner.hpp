#pragma once

#include "io/gguf_split_loader.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::moe {

struct MemoryPlanOptions {
    bool     reserve_draft_vram       = false; // True: chua 1260 MiB VRAM cho Qwen3-1.7B (~1204 MiB thuc te) + overhead
    uint64_t draft_reserve_bytes      = 1260ULL * 1024ULL * 1024ULL; // Can doi tren RTX 4050 6 GB -> ~75/94 Attn tren VRAM
    bool     prefer_lm_head_in_vram   = false; // Mac dinh false -> dat output.weight tren Pinned RAM
    uint32_t runtime_max_seq_len      = 4096U;
    uint32_t vram_ring_slots          = 8U;
    uint32_t bounce_pool_slots        = 16U;
    uint64_t vram_wddm_safety_bytes   =  520ULL * 1024ULL * 1024ULL; // Giu du phong ngoai cudaMemGetInfo cho WDDM/cuBLAS
    uint64_t vram_scratchpad_bytes    =   48ULL * 1024ULL * 1024ULL; // Compute + Tensor Core FP16 tile scratchpad
    uint64_t ram_pinned_total_cap     = 4608ULL * 1024ULL * 1024ULL; // Tran tong cudaHostAlloc (4.5 GiB an toan tren 16 GB Windows)
    uint64_t ram_os_free_reserve      =  960ULL * 1024ULL * 1024ULL; // Giu 960 MiB RAM trong cho Windows (mo rong toi da Tier-1B Pageable)
    uint64_t ram_pageable_hard_cap    = 6144ULL * 1024ULL * 1024ULL; // Tran toi da cho Tier-1B VirtualAlloc
};

struct ExpertSizeClassPlan {
    uint32_t packed_bytes        = 0U; // Kich thuoc goc single_expert_packed_bytes()
    uint32_t slot_bytes          = 0U; // Can chinh 4096 B
    uint32_t layer_count         = 0U; // So layer thuoc lop kich thuoc nay
    uint32_t pinned_slots        = 0U; // So khe Tier-1A Pinned
    uint32_t pageable_slots      = 0U; // So khe Tier-1B Pageable
};

struct MemoryPlanDetails {
    MemoryTierPlan                   plan{};
    uint64_t                         vram_total_bytes         = 0ULL;
    uint64_t                         vram_free_at_start       = 0ULL;
    uint64_t                         vram_usable_budget       = 0ULL;
    uint64_t                         vram_kv_cache_bytes      = 0ULL;
    uint64_t                         vram_router_norm_bytes   = 0ULL;
    uint64_t                         vram_attn_bytes          = 0ULL;
    uint64_t                         vram_attn_staging_bytes  = 0ULL; // 2-slot ring neu vram_attn_layers < num_layers
    uint64_t                         vram_expert_ring_bytes   = 0ULL;
    uint64_t                         vram_lm_head_bytes       = 0ULL;
    uint64_t                         vram_scratchpad_bytes    = 0ULL;

    uint64_t                         ram_total_phys_bytes     = 0ULL;
    uint64_t                         ram_avail_phys_bytes     = 0ULL;
    uint64_t                         ram_static_pinned_bytes  = 0ULL; // Spillover Attn + LM Head (neu dat tren RAM)
    uint64_t                         ram_bounce_pool_bytes    = 0ULL; // 16 x bounce_slot_bytes
    uint64_t                         ram_pinned_cache_bytes   = 0ULL;
    uint64_t                         ram_pageable_cache_bytes = 0ULL;
    uint32_t                         bounce_pool_slots        = 16U;
    uint32_t                         bounce_slot_bytes        = 0U;
    uint32_t                         max_attn_layer_bytes     = 0U;

    std::vector<ExpertSizeClassPlan> size_classes;
};

class MemoryTierPlanner {
public:
    static uint64_t compute_kv_cache_bytes(const Qwen3MoeConfig& cfg, uint32_t max_seq_len) noexcept;
    static uint32_t compute_layer_attn_packed_bytes(const MoeLayerDiskDesc& layer) noexcept;
    static uint32_t compute_layer_router_norm_packed_bytes(const MoeLayerDiskDesc& layer) noexcept;

    // Thu hoi standby working set hien tai va doc thong so RAM trong thuc te cua Windows
    static bool query_system_ram(uint64_t& out_total_phys, uint64_t& out_avail_phys, bool trim_working_set = true) noexcept;

    static bool compute_plan(
        const MoeModelIndex&     index,
        const MemoryPlanOptions& opts,
        MemoryPlanDetails&       out_details,
        std::string&             out_error
    );

    static std::string format_plan(const MemoryPlanDetails& details, const MoeModelIndex& index);
};

} // namespace vortex::moe
