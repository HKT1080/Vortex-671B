#pragma once

#include "deepseek_v3_contracts.hpp"
#include "memory/deepseek_memory_planner.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vortex::deepseek {

// Con tro 1 Routed Expert da dong goi lien ke (256-byte aligned) trong RAM Cache
// Co the cudaMemcpyAsync 1 lenh duy nhat [0 .. packed_bytes) len ExpertVramRing.
struct CachedExpertView {
    const void*                      base_ptr     = nullptr;
    vortex::moe::ExpertBounceLayout  layout{};
    uint32_t                         packed_bytes = 0U;
    uint32_t                         slot_idx     = 0U;
    DeepSeekSlabKind                 slab_kind    = DeepSeekSlabKind::kStandard;
    vortex::moe::ResidencyTier       tier         = vortex::moe::ResidencyTier::kDiskNvme;

    constexpr bool is_valid() const noexcept {
        return base_ptr != nullptr && packed_bytes > 0U;
    }
};

struct DeepSeekExpertCacheStats {
    uint64_t lookups          = 0ULL;
    uint64_t hits             = 0ULL;
    uint64_t misses           = 0ULL;
    uint64_t std_hits         = 0ULL;
    uint64_t std_misses       = 0ULL;
    uint64_t super_hits       = 0ULL;
    uint64_t super_misses     = 0ULL;
    uint64_t admits           = 0ULL;
    uint64_t rejects_tinylfu  = 0ULL;
    uint64_t evictions        = 0ULL;
    uint64_t aging_cycles     = 0ULL;

    uint32_t std_used_slots   = 0U;
    uint32_t std_total_slots  = 0U;
    uint32_t std_pinned_slots = 0U;
    uint32_t super_used_slots   = 0U;
    uint32_t super_total_slots  = 0U;
    uint32_t super_pinned_slots = 0U;
    uint64_t total_allocated_bytes = 0ULL;

    double hit_rate_pct() const noexcept {
        return (lookups > 0ULL) ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    }

    double std_hit_rate_pct() const noexcept {
        const uint64_t tot = std_hits + std_misses;
        return (tot > 0ULL) ? (100.0 * static_cast<double>(std_hits) / static_cast<double>(tot)) : 0.0;
    }

    double super_hit_rate_pct() const noexcept {
        const uint64_t tot = super_hits + super_misses;
        return (tot > 0ULL) ? (100.0 * static_cast<double>(super_hits) / static_cast<double>(tot)) : 0.0;
    }
};

// Bo nho dem Routed Experts Dual-Slab tren Host RAM (Pinned + Pageable):
//  - Standard Slab   : 12.14 MiB/slot (55 lop MoE: 9.73 MiB & 12.14 MiB)
//  - Super-Weight Slab: 14.00 MiB/slot (3 lop dau L3..L5)
//  - TinyLFU frequency-gated admission voi bang tan suat toan cuc uint16_t global_freq_[14848] (~29 KiB)
//    chong tu duoi vong tron (cyclic scan thrashing) trong suy luan 58 lop MoE.
class DeepSeekExpertCache {
public:
    static constexpr uint32_t kVictimSampleDepth = 2U; // So sanh 2 ung vien cuoi LRU chon tan suat thap hon

    DeepSeekExpertCache();
    ~DeepSeekExpertCache();

    DeepSeekExpertCache(const DeepSeekExpertCache&) = delete;
    DeepSeekExpertCache& operator=(const DeepSeekExpertCache&) = delete;

    bool init(
        const DeepSeekModelIndex&   index,
        const DeepSeekDetailedPlan& detailed_plan,
        std::string&                out_error
    );

    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    // Tra cuu O(1) khong dung hash map: tang tan suat global_freq_, cap nhat MRU neu trung.
    bool lookup(
        vortex::moe::ExpertKey key,
        CachedExpertView&      out_view
    ) noexcept;

    // Chi kiem tra nhanh xem expert co dang nam trong cache hay khong (khong tang tan suat)
    bool contains(vortex::moe::ExpertKey key) const noexcept;

    // Xet duyet dua expert vua doc tu NVMe Bounce Buffer vao Cache theo bo loc TinyLFU.
    // Neu duoc nhan, sao chep gon 3 slice (da bo sector padding) vao slot va tra ve true.
    bool try_admit_from_bounce(
        vortex::moe::ExpertKey                 key,
        const void*                            bounce_base,
        const vortex::moe::ExpertBounceLayout& bounce_layout,
        CachedExpertView*                      out_view = nullptr
    ) noexcept;

    // Phien ban mo phong khong copy payload (phuc vu benchmark ty le Hit% Zipf cuc nhanh)
    bool try_admit_metadata_only(
        vortex::moe::ExpertKey key,
        uint32_t               bytes_gate,
        uint32_t               bytes_up,
        uint32_t               bytes_down
    ) noexcept;

    uint16_t global_frequency(vortex::moe::ExpertKey key) const noexcept;
    void     reset_stats() noexcept;
    void     clear_entries() noexcept;

    DeepSeekExpertCacheStats stats() const noexcept;

private:
    struct SlabPool {
        DeepSeekSlabKind                 kind           = DeepSeekSlabKind::kStandard;
        uint32_t                         slot_bytes     = 0U;
        uint32_t                         total_slots    = 0U;
        uint32_t                         pinned_slots   = 0U;
        uint32_t                         used_slots     = 0U;

        uint8_t*                         pinned_mem     = nullptr;
        uint8_t*                         pageable_mem   = nullptr;

        // O(1) Intrusive LRU + Free Stack
        std::vector<int32_t>             prev;
        std::vector<int32_t>             next;
        int32_t                          lru_head       = -1; // MRU
        int32_t                          lru_tail       = -1; // LRU
        std::vector<uint32_t>            free_stack;

        // Metadata moi khe
        std::vector<int32_t>             slot_to_moe_id; // -1 neu trong, nguoc lai [0..14847]
        std::vector<vortex::moe::ExpertBounceLayout> slot_layouts;
        std::vector<uint32_t>            slot_packed_bytes;

        uint8_t* slot_ptr(uint32_t slot_idx) const noexcept {
            if (slot_idx < pinned_slots) {
                return pinned_mem + static_cast<size_t>(slot_idx) * static_cast<size_t>(slot_bytes);
            }
            const uint32_t page_idx = slot_idx - pinned_slots;
            return pageable_mem + static_cast<size_t>(page_idx) * static_cast<size_t>(slot_bytes);
        }

        vortex::moe::ResidencyTier slot_tier(uint32_t slot_idx) const noexcept {
            return (slot_idx < pinned_slots)
                ? vortex::moe::ResidencyTier::kRamPinned
                : vortex::moe::ResidencyTier::kRamPageable;
        }
    };

    bool allocate_slab(
        SlabPool&        slab,
        DeepSeekSlabKind kind,
        uint32_t         slot_bytes,
        uint32_t         req_pinned_slots,
        uint32_t         req_pageable_slots
    ) noexcept;

    void free_slab(SlabPool& slab) noexcept;
    void lru_detach(SlabPool& slab, uint32_t slot_idx) noexcept;
    void lru_push_front(SlabPool& slab, uint32_t slot_idx) noexcept;
    void lru_touch(SlabPool& slab, uint32_t slot_idx) noexcept;
    void perform_aging() noexcept;

    inline int32_t to_moe_linear_id(vortex::moe::ExpertKey key) const noexcept {
        if (key.layer_idx < leading_dense_blocks_ ||
            key.layer_idx >= num_layers_ ||
            key.expert_id >= num_experts_) {
            return -1;
        }
        return static_cast<int32_t>(
            (static_cast<uint32_t>(key.layer_idx) - leading_dense_blocks_) * num_experts_ +
            static_cast<uint32_t>(key.expert_id)
        );
    }

    bool                         initialized_          = false;
    uint32_t                     num_layers_           = 0U;
    uint32_t                     leading_dense_blocks_ = 0U;
    uint32_t                     num_moe_layers_       = 0U;
    uint32_t                     num_experts_          = 0U;
    uint32_t                     total_moe_experts_    = 0U; // 58 * 256 = 14848

    std::vector<DeepSeekSlabKind> layer_slab_kind_;
    std::vector<uint16_t>         global_freq_;        // [14848] = 29.0 KiB
    std::vector<int32_t>          moe_id_to_slot_;     // [14848] = -1 neu miss, nguoc lai slot_idx

    SlabPool                      std_slab_;
    SlabPool                      super_slab_;

    uint64_t                      aging_window_        = 8192ULL;
    uint64_t                      lookups_since_age_   = 0ULL;
    DeepSeekExpertCacheStats      stats_{};
};

} // namespace vortex::deepseek
