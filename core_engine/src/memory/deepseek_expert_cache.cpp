#include "memory/deepseek_expert_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <malloc.h>

namespace vortex::deepseek {

DeepSeekExpertCache::DeepSeekExpertCache() = default;

DeepSeekExpertCache::~DeepSeekExpertCache() {
    release();
}

void DeepSeekExpertCache::free_slab(SlabPool& slab) noexcept {
    if (slab.pinned_mem != nullptr) {
        cudaFreeHost(slab.pinned_mem);
        slab.pinned_mem = nullptr;
    }
    if (slab.pageable_mem != nullptr) {
        _aligned_free(slab.pageable_mem);
        slab.pageable_mem = nullptr;
    }
    slab.prev.clear();
    slab.next.clear();
    slab.free_stack.clear();
    slab.slot_to_moe_id.clear();
    slab.slot_layouts.clear();
    slab.slot_packed_bytes.clear();
    slab.total_slots  = 0U;
    slab.pinned_slots = 0U;
    slab.used_slots   = 0U;
    slab.lru_head     = -1;
    slab.lru_tail     = -1;
}

bool DeepSeekExpertCache::allocate_slab(
    SlabPool&        slab,
    DeepSeekSlabKind kind,
    uint32_t         slot_bytes,
    uint32_t         req_pinned_slots,
    uint32_t         req_pageable_slots
) noexcept {
    free_slab(slab);
    slab.kind       = kind;
    slab.slot_bytes = slot_bytes;

    const uint32_t req_total = req_pinned_slots + req_pageable_slots;
    if (slot_bytes == 0U || req_total == 0U) {
        return true;
    }

    uint32_t actual_pinned   = req_pinned_slots;
    uint32_t actual_pageable = req_pageable_slots;

    // 1. Cap phat Pinned (co gian mem neu Windows het quota pinned -> don sang Pageable)
    while (actual_pinned > 0U) {
        const size_t bytes = static_cast<size_t>(actual_pinned) * static_cast<size_t>(slot_bytes);
        if (cudaHostAlloc(&slab.pinned_mem, bytes, cudaHostAllocDefault) == cudaSuccess) {
            break;
        }
        cudaGetLastError();
        const uint32_t dropped = actual_pinned - (actual_pinned / 2U);
        actual_pinned   -= dropped;
        actual_pageable += dropped;
    }

    // 2. Cap phat Pageable (co gian mem neu he thong dang thieu RAM lien mach)
    while (actual_pageable > 0U) {
        const size_t bytes = static_cast<size_t>(actual_pageable) * static_cast<size_t>(slot_bytes);
        slab.pageable_mem  = static_cast<uint8_t*>(_aligned_malloc(bytes, 64ULL));
        if (slab.pageable_mem != nullptr) {
            break;
        }
        actual_pageable = (actual_pageable * 3U) / 4U;
    }

    slab.pinned_slots = actual_pinned;
    slab.total_slots  = actual_pinned + actual_pageable;
    slab.used_slots   = 0U;

    if (slab.total_slots == 0U) {
        return true;
    }

    slab.prev.assign(slab.total_slots, -1);
    slab.next.assign(slab.total_slots, -1);
    slab.slot_to_moe_id.assign(slab.total_slots, -1);
    slab.slot_layouts.assign(slab.total_slots, vortex::moe::ExpertBounceLayout{});
    slab.slot_packed_bytes.assign(slab.total_slots, 0U);
    slab.free_stack.reserve(slab.total_slots);
    for (uint32_t s = slab.total_slots; s > 0U; --s) {
        slab.free_stack.push_back(s - 1U);
    }
    slab.lru_head = -1;
    slab.lru_tail = -1;
    return true;
}

void DeepSeekExpertCache::release() noexcept {
    free_slab(std_slab_);
    free_slab(super_slab_);
    layer_slab_kind_.clear();
    global_freq_.clear();
    moe_id_to_slot_.clear();
    stats_                = DeepSeekExpertCacheStats{};
    num_layers_           = 0U;
    leading_dense_blocks_ = 0U;
    num_moe_layers_       = 0U;
    num_experts_          = 0U;
    total_moe_experts_    = 0U;
    lookups_since_age_    = 0ULL;
    initialized_          = false;
}

bool DeepSeekExpertCache::init(
    const DeepSeekModelIndex&   index,
    const DeepSeekDetailedPlan& dp,
    std::string&                out_error
) {
    release();
    out_error.clear();

    if (!index.is_valid() || dp.layer_slab_kind.size() != index.config.num_layers) {
        out_error = "Index hoac DeepSeekDetailedPlan khong hop le khi khoi tao DeepSeekExpertCache.";
        return false;
    }

    num_layers_           = index.config.num_layers;
    leading_dense_blocks_ = index.config.leading_dense_blocks;
    num_moe_layers_       = index.config.num_moe_layers();
    num_experts_          = index.config.num_experts;
    total_moe_experts_    = num_moe_layers_ * num_experts_; // 58 * 256 = 14848

    layer_slab_kind_ = dp.layer_slab_kind;
    global_freq_.assign(total_moe_experts_, 0U);
    moe_id_to_slot_.assign(total_moe_experts_, -1);

    allocate_slab(
        std_slab_,
        DeepSeekSlabKind::kStandard,
        dp.plan.ram_std_slab_slot_bytes,
        dp.ram_std_pinned_slots,
        dp.ram_std_pageable_slots
    );

    allocate_slab(
        super_slab_,
        DeepSeekSlabKind::kSuperWeight,
        dp.plan.ram_super_slab_slot_bytes,
        dp.ram_super_pinned_slots,
        dp.ram_super_pageable_slots
    );

    const uint64_t total_slots = static_cast<uint64_t>(std_slab_.total_slots)
                               + static_cast<uint64_t>(super_slab_.total_slots);
    // Cua so TinyLFU Aging (~24x suc chua cache, toi thieu 4096 luot tra cuu)
    // Giup nhay voi doi chu de nhung giu on dinh phan phoi Zipf tren 58 lop MoE.
    aging_window_      = std::max<uint64_t>(4096ULL, total_slots * 24ULL);
    lookups_since_age_ = 0ULL;

    stats_                       = DeepSeekExpertCacheStats{};
    stats_.std_total_slots       = std_slab_.total_slots;
    stats_.std_pinned_slots      = std_slab_.pinned_slots;
    stats_.super_total_slots     = super_slab_.total_slots;
    stats_.super_pinned_slots    = super_slab_.pinned_slots;
    stats_.total_allocated_bytes =
        static_cast<uint64_t>(std_slab_.total_slots) * std_slab_.slot_bytes +
        static_cast<uint64_t>(super_slab_.total_slots) * super_slab_.slot_bytes;

    initialized_ = true;
    return true;
}

void DeepSeekExpertCache::lru_detach(SlabPool& slab, uint32_t slot_idx) noexcept {
    const int32_t p = slab.prev[slot_idx];
    const int32_t n = slab.next[slot_idx];

    if (p >= 0) {
        slab.next[static_cast<size_t>(p)] = n;
    } else {
        slab.lru_head = n;
    }
    if (n >= 0) {
        slab.prev[static_cast<size_t>(n)] = p;
    } else {
        slab.lru_tail = p;
    }
    slab.prev[slot_idx] = -1;
    slab.next[slot_idx] = -1;
}

void DeepSeekExpertCache::lru_push_front(SlabPool& slab, uint32_t slot_idx) noexcept {
    const int32_t s = static_cast<int32_t>(slot_idx);
    slab.prev[slot_idx] = -1;
    slab.next[slot_idx] = slab.lru_head;
    if (slab.lru_head >= 0) {
        slab.prev[static_cast<size_t>(slab.lru_head)] = s;
    } else {
        slab.lru_tail = s;
    }
    slab.lru_head = s;
}

void DeepSeekExpertCache::lru_touch(SlabPool& slab, uint32_t slot_idx) noexcept {
    if (slab.lru_head == static_cast<int32_t>(slot_idx)) {
        return;
    }
    lru_detach(slab, slot_idx);
    lru_push_front(slab, slot_idx);
}

void DeepSeekExpertCache::perform_aging() noexcept {
    for (uint16_t& f : global_freq_) {
        f = static_cast<uint16_t>(f >> 1U);
    }
    ++stats_.aging_cycles;
    lookups_since_age_ = 0ULL;
}

bool DeepSeekExpertCache::lookup(
    vortex::moe::ExpertKey key,
    CachedExpertView&      out_view
) noexcept {
    out_view = CachedExpertView{};
    if (!initialized_) {
        return false;
    }

    const int32_t moe_id = to_moe_linear_id(key);
    if (moe_id < 0) {
        return false;
    }

    const size_t uid = static_cast<size_t>(moe_id);
    if (global_freq_[uid] < std::numeric_limits<uint16_t>::max()) {
        ++global_freq_[uid];
    }
    ++stats_.lookups;
    if (++lookups_since_age_ >= aging_window_) {
        perform_aging();
    }

    const DeepSeekSlabKind kind = layer_slab_kind_[key.layer_idx];
    const int32_t          slot = moe_id_to_slot_[uid];

    if (slot < 0) {
        ++stats_.misses;
        if (kind == DeepSeekSlabKind::kSuperWeight) {
            ++stats_.super_misses;
        } else {
            ++stats_.std_misses;
        }
        return false;
    }

    SlabPool&      slab = (kind == DeepSeekSlabKind::kSuperWeight) ? super_slab_ : std_slab_;
    const uint32_t u    = static_cast<uint32_t>(slot);
    lru_touch(slab, u);

    ++stats_.hits;
    if (kind == DeepSeekSlabKind::kSuperWeight) {
        ++stats_.super_hits;
    } else {
        ++stats_.std_hits;
    }

    out_view.base_ptr     = slab.slot_ptr(u);
    out_view.layout       = slab.slot_layouts[u];
    out_view.packed_bytes = slab.slot_packed_bytes[u];
    out_view.slot_idx     = u;
    out_view.slab_kind    = kind;
    out_view.tier         = slab.slot_tier(u);
    return true;
}

bool DeepSeekExpertCache::contains(vortex::moe::ExpertKey key) const noexcept {
    if (!initialized_) {
        return false;
    }
    const int32_t moe_id = to_moe_linear_id(key);
    return (moe_id >= 0) && (moe_id_to_slot_[static_cast<size_t>(moe_id)] >= 0);
}

bool DeepSeekExpertCache::try_admit_from_bounce(
    vortex::moe::ExpertKey                 key,
    const void*                            bounce_base,
    const vortex::moe::ExpertBounceLayout& bounce_layout,
    CachedExpertView*                      out_view
) noexcept {
    if (out_view != nullptr) {
        *out_view = CachedExpertView{};
    }
    if (!initialized_ || bounce_base == nullptr) {
        return false;
    }

    const int32_t moe_id = to_moe_linear_id(key);
    if (moe_id < 0) {
        return false;
    }

    const DeepSeekSlabKind kind = layer_slab_kind_[key.layer_idx];
    SlabPool&              slab = (kind == DeepSeekSlabKind::kSuperWeight) ? super_slab_ : std_slab_;
    if (slab.total_slots == 0U) {
        return false;
    }

    const size_t uid = static_cast<size_t>(moe_id);

    // Neu da nam trong cache (trung lap): chi cap nhat MRU
    if (moe_id_to_slot_[uid] >= 0) {
        const uint32_t existing = static_cast<uint32_t>(moe_id_to_slot_[uid]);
        lru_touch(slab, existing);
        if (out_view != nullptr) {
            out_view->base_ptr     = slab.slot_ptr(existing);
            out_view->layout       = slab.slot_layouts[existing];
            out_view->packed_bytes = slab.slot_packed_bytes[existing];
            out_view->slot_idx     = existing;
            out_view->slab_kind    = kind;
            out_view->tier         = slab.slot_tier(existing);
        }
        return true;
    }

    // Tinh layout dong goi 256-byte aligned (bo 4096-byte sector head/tail padding)
    const uint32_t off_g  = 0U;
    const uint32_t off_u  = static_cast<uint32_t>(
        vortex::moe::align_up_u64(bounce_layout.bytes_gate, vortex::moe::kTensorAlignBytes)
    );
    const uint32_t off_d  = off_u + static_cast<uint32_t>(
        vortex::moe::align_up_u64(bounce_layout.bytes_up, vortex::moe::kTensorAlignBytes)
    );
    const uint32_t packed = off_d + static_cast<uint32_t>(
        vortex::moe::align_up_u64(bounce_layout.bytes_down, vortex::moe::kTensorAlignBytes)
    );
    if (packed > slab.slot_bytes) {
        return false;
    }

    uint32_t target_slot = 0U;
    if (!slab.free_stack.empty()) {
        target_slot = slab.free_stack.back();
        slab.free_stack.pop_back();
        ++slab.used_slots;
    } else {
        // TinyLFU Admission Filter: quet kVictimSampleDepth phan tu cuoi LRU chon nan nhan tan suat thap nhat
        const uint16_t cand_freq = global_freq_[uid];
        int32_t        best_slot = slab.lru_tail;
        uint16_t       best_freq = std::numeric_limits<uint16_t>::max();

        int32_t cur = slab.lru_tail;
        for (uint32_t step = 0U; step < kVictimSampleDepth && cur >= 0; ++step) {
            const int32_t  v_moe  = slab.slot_to_moe_id[static_cast<size_t>(cur)];
            const uint16_t v_freq = (v_moe >= 0) ? global_freq_[static_cast<size_t>(v_moe)] : 0U;
            if (v_freq < best_freq) {
                best_freq = v_freq;
                best_slot = cur;
            }
            cur = slab.prev[static_cast<size_t>(cur)];
        }

        // Tu choi neu tan suat ung vien khong vuot troi nan nhan -> chan dung cyclic scan thrashing!
        if (best_slot < 0 || cand_freq <= best_freq) {
            ++stats_.rejects_tinylfu;
            return false;
        }

        target_slot = static_cast<uint32_t>(best_slot);
        const int32_t victim_moe = slab.slot_to_moe_id[target_slot];
        if (victim_moe >= 0) {
            moe_id_to_slot_[static_cast<size_t>(victim_moe)] = -1;
        }
        lru_detach(slab, target_slot);
        ++stats_.evictions;
    }

    // Sao chep 3 slice payload lien mach vao slot dich
    const auto* src_bytes = static_cast<const uint8_t*>(bounce_base);
    uint8_t*    dst_bytes = slab.slot_ptr(target_slot);
    std::memcpy(dst_bytes + off_g, src_bytes + bounce_layout.off_gate, bounce_layout.bytes_gate);
    std::memcpy(dst_bytes + off_u, src_bytes + bounce_layout.off_up,   bounce_layout.bytes_up);
    std::memcpy(dst_bytes + off_d, src_bytes + bounce_layout.off_down, bounce_layout.bytes_down);

    vortex::moe::ExpertBounceLayout packed_layout{};
    packed_layout.off_gate   = off_g;
    packed_layout.bytes_gate = bounce_layout.bytes_gate;
    packed_layout.off_up     = off_u;
    packed_layout.bytes_up   = bounce_layout.bytes_up;
    packed_layout.off_down   = off_d;
    packed_layout.bytes_down = bounce_layout.bytes_down;

    slab.slot_to_moe_id[target_slot]    = moe_id;
    slab.slot_layouts[target_slot]      = packed_layout;
    slab.slot_packed_bytes[target_slot] = packed;
    moe_id_to_slot_[uid]                = static_cast<int32_t>(target_slot);
    lru_push_front(slab, target_slot);

    ++stats_.admits;

    if (out_view != nullptr) {
        out_view->base_ptr     = dst_bytes;
        out_view->layout       = packed_layout;
        out_view->packed_bytes = packed;
        out_view->slot_idx     = target_slot;
        out_view->slab_kind    = kind;
        out_view->tier         = slab.slot_tier(target_slot);
    }
    return true;
}

bool DeepSeekExpertCache::try_admit_metadata_only(
    vortex::moe::ExpertKey key,
    uint32_t               bytes_gate,
    uint32_t               bytes_up,
    uint32_t               bytes_down
) noexcept {
    if (!initialized_) {
        return false;
    }
    const int32_t moe_id = to_moe_linear_id(key);
    if (moe_id < 0) {
        return false;
    }

    const DeepSeekSlabKind kind = layer_slab_kind_[key.layer_idx];
    SlabPool&              slab = (kind == DeepSeekSlabKind::kSuperWeight) ? super_slab_ : std_slab_;
    if (slab.total_slots == 0U) {
        return false;
    }

    const size_t uid = static_cast<size_t>(moe_id);
    if (moe_id_to_slot_[uid] >= 0) {
        lru_touch(slab, static_cast<uint32_t>(moe_id_to_slot_[uid]));
        return true;
    }

    const uint32_t off_u  = static_cast<uint32_t>(vortex::moe::align_up_u64(bytes_gate, vortex::moe::kTensorAlignBytes));
    const uint32_t off_d  = off_u + static_cast<uint32_t>(vortex::moe::align_up_u64(bytes_up, vortex::moe::kTensorAlignBytes));
    const uint32_t packed = off_d + static_cast<uint32_t>(vortex::moe::align_up_u64(bytes_down, vortex::moe::kTensorAlignBytes));
    if (packed > slab.slot_bytes) {
        return false;
    }

    uint32_t target_slot = 0U;
    if (!slab.free_stack.empty()) {
        target_slot = slab.free_stack.back();
        slab.free_stack.pop_back();
        ++slab.used_slots;
    } else {
        const uint16_t cand_freq = global_freq_[uid];
        int32_t        best_slot = slab.lru_tail;
        uint16_t       best_freq = std::numeric_limits<uint16_t>::max();

        int32_t cur = slab.lru_tail;
        for (uint32_t step = 0U; step < kVictimSampleDepth && cur >= 0; ++step) {
            const int32_t  v_moe  = slab.slot_to_moe_id[static_cast<size_t>(cur)];
            const uint16_t v_freq = (v_moe >= 0) ? global_freq_[static_cast<size_t>(v_moe)] : 0U;
            if (v_freq < best_freq) {
                best_freq = v_freq;
                best_slot = cur;
            }
            cur = slab.prev[static_cast<size_t>(cur)];
        }

        if (best_slot < 0 || cand_freq <= best_freq) {
            ++stats_.rejects_tinylfu;
            return false;
        }

        target_slot = static_cast<uint32_t>(best_slot);
        const int32_t victim_moe = slab.slot_to_moe_id[target_slot];
        if (victim_moe >= 0) {
            moe_id_to_slot_[static_cast<size_t>(victim_moe)] = -1;
        }
        lru_detach(slab, target_slot);
        ++stats_.evictions;
    }

    vortex::moe::ExpertBounceLayout packed_layout{};
    packed_layout.off_gate   = 0U;
    packed_layout.bytes_gate = bytes_gate;
    packed_layout.off_up     = off_u;
    packed_layout.bytes_up   = bytes_up;
    packed_layout.off_down   = off_d;
    packed_layout.bytes_down = bytes_down;

    slab.slot_to_moe_id[target_slot]    = moe_id;
    slab.slot_layouts[target_slot]      = packed_layout;
    slab.slot_packed_bytes[target_slot] = packed;
    moe_id_to_slot_[uid]                = static_cast<int32_t>(target_slot);
    lru_push_front(slab, target_slot);

    ++stats_.admits;
    return true;
}

uint16_t DeepSeekExpertCache::global_frequency(vortex::moe::ExpertKey key) const noexcept {
    if (!initialized_) {
        return 0U;
    }
    const int32_t moe_id = to_moe_linear_id(key);
    return (moe_id >= 0) ? global_freq_[static_cast<size_t>(moe_id)] : 0U;
}

void DeepSeekExpertCache::reset_stats() noexcept {
    const uint32_t std_tot   = stats_.std_total_slots;
    const uint32_t std_pin   = stats_.std_pinned_slots;
    const uint32_t sup_tot   = stats_.super_total_slots;
    const uint32_t sup_pin   = stats_.super_pinned_slots;
    const uint64_t alloc_b   = stats_.total_allocated_bytes;
    stats_                   = DeepSeekExpertCacheStats{};
    stats_.std_total_slots   = std_tot;
    stats_.std_pinned_slots  = std_pin;
    stats_.super_total_slots = sup_tot;
    stats_.super_pinned_slots = sup_pin;
    stats_.total_allocated_bytes = alloc_b;
}

void DeepSeekExpertCache::clear_entries() noexcept {
    if (!initialized_) {
        return;
    }
    std::fill(global_freq_.begin(), global_freq_.end(), 0U);
    std::fill(moe_id_to_slot_.begin(), moe_id_to_slot_.end(), -1);
    lookups_since_age_ = 0ULL;

    auto reset_slab_meta = [](SlabPool& slab) {
        slab.used_slots = 0U;
        slab.lru_head   = -1;
        slab.lru_tail   = -1;
        std::fill(slab.prev.begin(), slab.prev.end(), -1);
        std::fill(slab.next.begin(), slab.next.end(), -1);
        std::fill(slab.slot_to_moe_id.begin(), slab.slot_to_moe_id.end(), -1);
        std::fill(slab.slot_packed_bytes.begin(), slab.slot_packed_bytes.end(), 0U);
        slab.free_stack.clear();
        for (uint32_t s = slab.total_slots; s > 0U; --s) {
            slab.free_stack.push_back(s - 1U);
        }
    };
    reset_slab_meta(std_slab_);
    reset_slab_meta(super_slab_);
    reset_stats();
}

DeepSeekExpertCacheStats DeepSeekExpertCache::stats() const noexcept {
    DeepSeekExpertCacheStats out = stats_;
    out.std_used_slots           = std_slab_.used_slots;
    out.super_used_slots         = super_slab_.used_slots;
    return out;
}

} // namespace vortex::deepseek
