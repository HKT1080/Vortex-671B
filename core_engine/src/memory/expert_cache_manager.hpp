#pragma once

#include "io/gguf_split_loader.hpp"
#include "memory/moe_memory_planner.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vortex::moe {

inline constexpr uint64_t kInvalidCacheHandle = 0ULL;

// Layout nen gon 256-byte aligned [gate | up | down] cua 1 expert trong Cache va VRAM Ring
struct ExpertPackedLayout {
    uint32_t off_gate    = 0U;
    uint32_t bytes_gate  = 0U;
    uint32_t off_up      = 0U;
    uint32_t bytes_up    = 0U;
    uint32_t off_down    = 0U;
    uint32_t bytes_down  = 0U;
    uint32_t total_bytes = 0U;

    static constexpr ExpertPackedLayout from_layer(const MoeLayerDiskDesc& L) noexcept {
        ExpertPackedLayout p{};
        p.off_gate    = 0U;
        p.bytes_gate  = L.ffn_gate_exps.expert_slice_bytes;
        p.off_up      = static_cast<uint32_t>(align_up_u64(p.bytes_gate, kTensorAlignBytes));
        p.bytes_up    = L.ffn_up_exps.expert_slice_bytes;
        p.off_down    = static_cast<uint32_t>(
            align_up_u64(static_cast<uint64_t>(p.off_up) + p.bytes_up, kTensorAlignBytes)
        );
        p.bytes_down  = L.ffn_down_exps.expert_slice_bytes;
        p.total_bytes = static_cast<uint32_t>(
            align_up_u64(static_cast<uint64_t>(p.off_down) + p.bytes_down, kTensorAlignBytes)
        );
        return p;
    }
};

// Vong dem Pinned 4096-byte aligned dung chung cho NVMe DirectIO va copy trung gian tu Tier-1B Pageable
class PinnedBouncePool {
public:
    PinnedBouncePool() = default;
    ~PinnedBouncePool();

    PinnedBouncePool(const PinnedBouncePool&) = delete;
    PinnedBouncePool& operator=(const PinnedBouncePool&) = delete;

    bool allocate(uint32_t num_slots, uint32_t per_slot_bytes, std::string& out_error);
    void free_all() noexcept;

    uint8_t* slot_ptr(uint32_t idx) const noexcept {
        return static_cast<uint8_t*>(raw_ptr_) + static_cast<size_t>(idx) * static_cast<size_t>(slot_bytes_);
    }

    uint32_t num_slots() const noexcept { return num_slots_; }
    uint32_t slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    bool     is_allocated() const noexcept { return raw_ptr_ != nullptr; }

private:
    void*    raw_ptr_     = nullptr;
    uint32_t num_slots_   = 0U;
    uint32_t slot_bytes_  = 0U;
    uint64_t total_bytes_ = 0ULL;
};

struct CachedExpertView {
    ResidencyTier      tier                    = ResidencyTier::kDiskNvme;
    const uint8_t*     host_ptr                = nullptr;
    ExpertPackedLayout layout{};
    uint64_t           pin_handle              = kInvalidCacheHandle;
    bool               eligible_for_promotion  = false; // True neu hit o Tier-1B Pageable & du dieu kien len Pinned
};

struct ExpertCacheStats {
    uint64_t lookups          = 0ULL;
    uint64_t hits_pinned      = 0ULL;
    uint64_t hits_pageable    = 0ULL;
    uint64_t misses           = 0ULL;
    uint64_t insertions       = 0ULL;
    uint64_t promotions       = 0ULL; // Tier-1B Pageable -> Tier-1A Pinned
    uint64_t demotions        = 0ULL; // Tier-1A Pinned -> Tier-1B Pageable
    uint64_t evictions        = 0ULL;
    uint64_t skipped_frozen   = 0ULL;
    uint64_t skipped_all_pin  = 0ULL;

    double hit_rate() const noexcept {
        return (lookups > 0ULL)
            ? (static_cast<double>(hits_pinned + hits_pageable) / static_cast<double>(lookups))
            : 0.0;
    }
    double pinned_hit_rate() const noexcept {
        return (lookups > 0ULL)
            ? (static_cast<double>(hits_pinned) / static_cast<double>(lookups))
            : 0.0;
    }
};

// Quan ly Cache 2 tang Host RAM (Tier-1A Pinned + Tier-1B Pageable VirtualAlloc)
// Su dung Size-Class Slab Pools (0% phan manh noi) + TinyLFU Frequency-Gated Admission + 2-Tier SLRU
class ExpertCacheManager {
public:
    ExpertCacheManager();
    ~ExpertCacheManager();

    ExpertCacheManager(const ExpertCacheManager&) = delete;
    ExpertCacheManager& operator=(const ExpertCacheManager&) = delete;

    bool init(
        const MoeModelIndex&     index,
        const MemoryPlanDetails& plan_details,
        const MemoryPlanOptions& opts,
        std::string&             out_error
    );

    void free_all() noexcept;
    bool is_initialized() const noexcept;

    // Khoa/mo tang bac & chen moi (bat = true trong Bulk Prefill de bao toan hot experts)
    void set_freeze_promotion(bool freeze) noexcept;
    bool is_promotion_frozen() const noexcept;

    // Tra cuu expert trong Cache (cap nhat TinyLFU global_freq & SLRU); neu Hit se pin slot chong bi ghi de
    bool lookup_and_pin(ExpertKey key, CachedExpertView& out_view) noexcept;

    // Tra cuu chi doc cho cac nut nhap xa (b >= 2) trong Speculative Tree:
    //   - Pin slot an toan neu Hit (de DMA/memcpy)
    //   - KHONG tang global_freq, KHONG doi thu tu SLRU, KHONG thang bac Tier-1B -> Tier-1A!
    bool lookup_and_pin_readonly(ExpertKey key, CachedExpertView& out_view) noexcept;

    void unpin(uint64_t pin_handle) noexcept;

    // Nen [gate | up | down] tu bounce slot NVMe vao Cache (co cong loc TinyLFU Admission)
    bool insert_from_nvme_bounce(
        ExpertKey                 key,
        const uint8_t*            bounce_ptr,
        const ExpertBounceLayout& bounce_layout
    ) noexcept;

    // Ho tro Tier-1B Pageable Hit: copy packed expert sang Pinned bounce_dst de H2D,
    // nha pin va tu dong thang bac len Tier-1A Pinned neu view.eligible_for_promotion == true.
    bool copy_pageable_hit_to_bounce(
        ExpertKey               key,
        const CachedExpertView& view,
        uint8_t*                pinned_bounce_dst,
        size_t                  bounce_slot_bytes
    ) noexcept;

    PinnedBouncePool&       bounce_pool() noexcept;
    const PinnedBouncePool& bounce_pool() const noexcept;

    const ExpertPackedLayout& layer_packed_layout(uint32_t layer_idx) const noexcept;

    uint32_t total_pinned_slots() const noexcept;
    uint32_t total_pageable_slots() const noexcept;
    uint32_t resident_count() const noexcept;
    uint64_t pinned_cache_bytes() const noexcept;
    uint64_t pageable_cache_bytes() const noexcept;

    ExpertCacheStats get_stats() const noexcept;
    void             reset_stats() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::moe
