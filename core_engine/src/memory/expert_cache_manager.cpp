#include "memory/expert_cache_manager.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>

namespace vortex::moe {

namespace {

inline constexpr uint32_t kInvalidIdx          = 0xFFFFFFFFU;
inline constexpr uint16_t kFreqDecayMaxCounter = 4096U;
inline constexpr uint64_t kFreqDecayWindow     = 65536ULL;
inline constexpr uint64_t kStaleVictimAge      = 16384ULL;
inline constexpr uint32_t kVictimScanWindow    = 8U;

enum SlotListId : uint8_t {
    kListFree     = 0,
    kListPinProt  = 1,
    kListPinProb  = 2,
    kListPageProt = 3,
    kListPageProb = 4
};

struct IntrusiveLru {
    uint32_t head  = kInvalidIdx; // MRU
    uint32_t tail  = kInvalidIdx; // LRU
    uint32_t count = 0U;
};

struct SlabSlotMeta {
    uint32_t           linear_key       = kInvalidIdx;
    uint32_t           prev             = kInvalidIdx;
    uint32_t           next             = kInvalidIdx;
    uint64_t           last_access_tick = 0ULL;
    uint16_t           pin_count        = 0U;
    uint16_t           hit_count        = 0U;
    uint8_t            list_id          = kListFree;
    ExpertPackedLayout layout{};
};

struct SlabClass {
    uint32_t                  class_id       = 0U;
    uint32_t                  packed_bytes   = 0U;
    uint32_t                  slot_bytes     = 0U;
    uint32_t                  layer_count    = 0U;
    uint32_t                  num_pinned     = 0U;
    uint32_t                  num_pageable   = 0U;
    uint32_t                  pin_prot_cap   = 0U;
    uint32_t                  page_prot_cap  = 0U;

    uint8_t*                  pinned_base    = nullptr;
    uint8_t*                  pageable_base  = nullptr;

    std::vector<SlabSlotMeta> slots;
    std::vector<uint32_t>     pin_free;
    std::vector<uint32_t>     page_free;

    IntrusiveLru              pin_prot;
    IntrusiveLru              pin_prob;
    IntrusiveLru              page_prot;
    IntrusiveLru              page_prob;

    bool is_pinned_slot(uint32_t idx) const noexcept {
        return idx < num_pinned;
    }

    uint8_t* slot_ptr(uint32_t idx) const noexcept {
        if (idx < num_pinned) {
            return pinned_base + static_cast<size_t>(idx) * static_cast<size_t>(slot_bytes);
        }
        return pageable_base + static_cast<size_t>(idx - num_pinned) * static_cast<size_t>(slot_bytes);
    }

    IntrusiveLru* list_by_id(uint8_t id) noexcept {
        switch (id) {
            case kListPinProt:  return &pin_prot;
            case kListPinProb:  return &pin_prob;
            case kListPageProt: return &page_prot;
            case kListPageProb: return &page_prob;
            default:            return nullptr;
        }
    }

    void detach(uint32_t idx) noexcept {
        SlabSlotMeta& s = slots[idx];
        IntrusiveLru* L = list_by_id(s.list_id);
        if (L == nullptr) return;

        if (s.prev != kInvalidIdx) {
            slots[s.prev].next = s.next;
        } else {
            L->head = s.next;
        }
        if (s.next != kInvalidIdx) {
            slots[s.next].prev = s.prev;
        } else {
            L->tail = s.prev;
        }
        s.prev    = kInvalidIdx;
        s.next    = kInvalidIdx;
        s.list_id = kListFree;
        if (L->count > 0U) --L->count;
    }

    void push_front(uint8_t list_id, uint32_t idx) noexcept {
        IntrusiveLru* L = list_by_id(list_id);
        if (L == nullptr) return;

        SlabSlotMeta& s = slots[idx];
        s.prev    = kInvalidIdx;
        s.next    = L->head;
        s.list_id = list_id;
        if (L->head != kInvalidIdx) {
            slots[L->head].prev = idx;
        } else {
            L->tail = idx;
        }
        L->head = idx;
        ++L->count;
    }

    uint32_t find_coldest_unpinned(
        const IntrusiveLru&          L,
        const std::vector<uint16_t>& global_freq,
        uint32_t                     max_scan = kVictimScanWindow
    ) const noexcept {
        uint32_t best_idx  = kInvalidIdx;
        uint16_t best_freq = std::numeric_limits<uint16_t>::max();
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();

        uint32_t scanned = 0U;
        uint32_t cur     = L.tail;
        while (cur != kInvalidIdx && scanned < max_scan) {
            const SlabSlotMeta& s = slots[cur];
            if (s.pin_count == 0U && s.linear_key != kInvalidIdx) {
                const uint16_t f = global_freq[s.linear_key];
                if (best_idx == kInvalidIdx ||
                    f < best_freq ||
                    (f == best_freq && s.last_access_tick < best_tick)) {
                    best_idx  = cur;
                    best_freq = f;
                    best_tick = s.last_access_tick;
                    if (best_freq == 0U) {
                        break;
                    }
                }
                ++scanned;
            }
            cur = s.prev;
        }
        return best_idx;
    }

    uint32_t pick_tier_victim(
        const IntrusiveLru&          prob_list,
        const IntrusiveLru&          prot_list,
        const std::vector<uint16_t>& global_freq
    ) const noexcept {
        const uint32_t cand_prob = find_coldest_unpinned(prob_list, global_freq);
        const uint32_t cand_prot = find_coldest_unpinned(prot_list, global_freq);

        if (cand_prob == kInvalidIdx) return cand_prot;
        if (cand_prot == kInvalidIdx) return cand_prob;

        const uint16_t f_prob = global_freq[slots[cand_prob].linear_key];
        const uint16_t f_prot = global_freq[slots[cand_prot].linear_key];
        return (f_prot < f_prob) ? cand_prot : cand_prob;
    }

    void enforce_prot_cap(uint8_t prot_id, uint8_t prob_id, uint32_t cap) noexcept {
        IntrusiveLru* Lprot = list_by_id(prot_id);
        while (Lprot != nullptr && Lprot->count > cap && Lprot->tail != kInvalidIdx) {
            const uint32_t victim = Lprot->tail;
            detach(victim);
            push_front(prob_id, victim);
        }
    }

    void free_memory() noexcept {
        if (pinned_base != nullptr) {
            cudaFreeHost(pinned_base);
            pinned_base = nullptr;
        }
        if (pageable_base != nullptr) {
            VirtualFree(pageable_base, 0, MEM_RELEASE);
            pageable_base = nullptr;
        }
        slots.clear();
        pin_free.clear();
        page_free.clear();
        pin_prot     = IntrusiveLru{};
        pin_prob     = IntrusiveLru{};
        page_prot    = IntrusiveLru{};
        page_prob    = IntrusiveLru{};
        num_pinned   = 0U;
        num_pageable = 0U;
    }
};

uint64_t encode_handle(uint32_t class_id, uint32_t slot_idx) noexcept {
    return (1ULL << 63) | (static_cast<uint64_t>(class_id) << 32) | static_cast<uint64_t>(slot_idx);
}

void decode_handle(uint64_t handle, uint32_t& out_class_id, uint32_t& out_slot_idx) noexcept {
    out_class_id = static_cast<uint32_t>((handle >> 32) & 0x7FFFFFFFULL);
    out_slot_idx = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
}

void pack_expert_from_bounce(
    uint8_t*                  dst_packed,
    const ExpertPackedLayout& dst_layout,
    const uint8_t*            bounce_ptr,
    const ExpertBounceLayout& bounce_layout
) noexcept {
    std::memcpy(dst_packed + dst_layout.off_gate, bounce_ptr + bounce_layout.off_gate, dst_layout.bytes_gate);
    std::memcpy(dst_packed + dst_layout.off_up,   bounce_ptr + bounce_layout.off_up,   dst_layout.bytes_up);
    std::memcpy(dst_packed + dst_layout.off_down, bounce_ptr + bounce_layout.off_down, dst_layout.bytes_down);
}

bool should_admit_over_victim(
    uint16_t new_freq,
    uint16_t victim_freq,
    uint64_t access_clock,
    uint64_t victim_last_tick
) noexcept {
    if (new_freq > victim_freq) {
        return true;
    }
    if (new_freq == victim_freq && new_freq >= 2U) {
        const uint64_t age = (access_clock > victim_last_tick) ? (access_clock - victim_last_tick) : 0ULL;
        return age >= kStaleVictimAge;
    }
    return false;
}

} // namespace

// ============================================================================
// PinnedBouncePool
// ============================================================================

PinnedBouncePool::~PinnedBouncePool() {
    free_all();
}

bool PinnedBouncePool::allocate(uint32_t num_slots, uint32_t per_slot_bytes, std::string& out_error) {
    free_all();
    out_error.clear();

    if (num_slots == 0U || per_slot_bytes == 0U) {
        out_error = "PinnedBouncePool: tham so num_slots hoac per_slot_bytes khong hop le.";
        return false;
    }

    slot_bytes_  = static_cast<uint32_t>(align_up_u64(per_slot_bytes, kSectorBytes));
    num_slots_   = num_slots;
    total_bytes_ = static_cast<uint64_t>(num_slots_) * static_cast<uint64_t>(slot_bytes_);

    const cudaError_t err = cudaHostAlloc(&raw_ptr_, static_cast<size_t>(total_bytes_), cudaHostAllocDefault);
    if (err != cudaSuccess || raw_ptr_ == nullptr) {
        std::ostringstream oss;
        oss << "PinnedBouncePool cudaHostAlloc (" << (static_cast<double>(total_bytes_) / (1024.0 * 1024.0))
            << " MiB) that bai: " << cudaGetErrorString(err);
        out_error = oss.str();
        raw_ptr_  = nullptr;
        free_all();
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(raw_ptr_) & (kSectorBytes - 1ULL)) != 0ULL) {
        out_error = "PinnedBouncePool: con tro cudaHostAlloc khong can chinh 4096 B.";
        free_all();
        return false;
    }
    return true;
}

void PinnedBouncePool::free_all() noexcept {
    if (raw_ptr_ != nullptr) {
        cudaFreeHost(raw_ptr_);
        raw_ptr_ = nullptr;
    }
    num_slots_   = 0U;
    slot_bytes_  = 0U;
    total_bytes_ = 0ULL;
}

// ============================================================================
// ExpertCacheManager (TinyLFU Frequency-Gated Admission + 2-Tier SLRU)
// ============================================================================

struct ExpertCacheManager::Impl {
    bool                            initialized          = false;
    bool                            freeze_promotion     = false;
    uint32_t                        num_layers           = 0U;
    uint32_t                        num_experts          = 0U;

    PinnedBouncePool                bounce_pool;
    std::vector<SlabClass>          classes;
    std::vector<uint32_t>           layer_to_class;
    std::vector<ExpertPackedLayout> layer_layouts;

    std::vector<uint32_t>           key_to_slot;
    std::vector<uint16_t>           global_freq;
    uint64_t                        access_clock         = 0ULL;
    uint64_t                        lookups_since_decay  = 0ULL;

    uint32_t                        resident_count       = 0U;
    uint32_t                        total_pinned_slots   = 0U;
    uint32_t                        total_pageable_slots = 0U;
    uint64_t                        pinned_bytes         = 0ULL;
    uint64_t                        pageable_bytes       = 0ULL;

    ExpertCacheStats                stats{};
    mutable std::mutex              mu;

    void record_frequency_access(uint32_t lid) noexcept {
        ++access_clock;
        if (freeze_promotion) {
            return;
        }
        uint16_t& cnt = global_freq[lid];
        if (cnt < std::numeric_limits<uint16_t>::max()) {
            ++cnt;
        }
        ++lookups_since_decay;

        if (cnt >= kFreqDecayMaxCounter || lookups_since_decay >= kFreqDecayWindow) {
            for (uint16_t& f : global_freq) {
                f >>= 1U;
            }
            lookups_since_decay = 0ULL;
        }
    }

    void clear_all() noexcept {
        for (auto& c : classes) {
            c.free_memory();
        }
        classes.clear();
        bounce_pool.free_all();
        layer_to_class.clear();
        layer_layouts.clear();
        key_to_slot.clear();
        global_freq.clear();
        access_clock         = 0ULL;
        lookups_since_decay  = 0ULL;
        resident_count       = 0U;
        total_pinned_slots   = 0U;
        total_pageable_slots = 0U;
        pinned_bytes         = 0ULL;
        pageable_bytes       = 0ULL;
        num_layers           = 0U;
        num_experts          = 0U;
        stats                = ExpertCacheStats{};
        initialized          = false;
    }
};

ExpertCacheManager::ExpertCacheManager()
    : impl_(std::make_unique<Impl>()) {}

ExpertCacheManager::~ExpertCacheManager() {
    free_all();
}

bool ExpertCacheManager::init(
    const MoeModelIndex&     index,
    const MemoryPlanDetails& plan_details,
    const MemoryPlanOptions& opts,
    std::string&             out_error
) {
    free_all();
    out_error.clear();

    if (!index.is_valid()) {
        out_error = "ExpertCacheManager: MoeModelIndex khong hop le.";
        return false;
    }

    if (!impl_->bounce_pool.allocate(
            plan_details.bounce_pool_slots,
            plan_details.bounce_slot_bytes,
            out_error)) {
        free_all();
        return false;
    }

    impl_->num_layers  = index.config.num_layers;
    impl_->num_experts = index.config.num_experts;
    const size_t total_keys = static_cast<size_t>(impl_->num_layers) * static_cast<size_t>(impl_->num_experts);

    impl_->layer_layouts.resize(impl_->num_layers);
    impl_->layer_to_class.assign(impl_->num_layers, 0U);
    impl_->key_to_slot.assign(total_keys, kInvalidIdx);
    impl_->global_freq.assign(total_keys, 0U);
    impl_->access_clock        = 0ULL;
    impl_->lookups_since_decay = 0ULL;

    std::map<uint32_t, uint32_t> packed_to_class;
    impl_->classes.reserve(plan_details.size_classes.size());
    for (size_t i = 0; i < plan_details.size_classes.size(); ++i) {
        const auto& pc = plan_details.size_classes[i];
        SlabClass sc{};
        sc.class_id     = static_cast<uint32_t>(i);
        sc.packed_bytes = pc.packed_bytes;
        sc.slot_bytes   = pc.slot_bytes;
        sc.layer_count  = pc.layer_count;
        sc.num_pinned   = pc.pinned_slots;
        packed_to_class[pc.packed_bytes] = sc.class_id;
        impl_->classes.push_back(std::move(sc));
    }

    for (uint32_t l = 0U; l < impl_->num_layers; ++l) {
        impl_->layer_layouts[l] = ExpertPackedLayout::from_layer(index.layers[l]);
        const auto it = packed_to_class.find(impl_->layer_layouts[l].total_bytes);
        if (it == packed_to_class.end()) {
            out_error = "ExpertCacheManager: khong tim thay size class cho layer " + std::to_string(l);
            free_all();
            return false;
        }
        impl_->layer_to_class[l] = it->second;
    }

    for (auto& sc : impl_->classes) {
        while (sc.num_pinned > 0U) {
            const size_t bytes = static_cast<size_t>(sc.num_pinned) * static_cast<size_t>(sc.slot_bytes);
            void* ptr = nullptr;
            if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) == cudaSuccess && ptr != nullptr) {
                sc.pinned_base = static_cast<uint8_t*>(ptr);
                break;
            }
            sc.num_pinned = (sc.num_pinned * 3U) / 4U;
        }
        impl_->total_pinned_slots += sc.num_pinned;
        impl_->pinned_bytes       += static_cast<uint64_t>(sc.num_pinned) * static_cast<uint64_t>(sc.slot_bytes);
    }

    uint64_t cur_total_ram = 0ULL;
    uint64_t cur_avail_ram = 0ULL;
    if (MemoryTierPlanner::query_system_ram(cur_total_ram, cur_avail_ram, true)) {
        const uint64_t safe_avail = (cur_avail_ram > opts.ram_os_free_reserve)
                                  ? (cur_avail_ram - opts.ram_os_free_reserve)
                                  : 0ULL;
        const uint64_t dynamic_page_budget = std::min(safe_avail, opts.ram_pageable_hard_cap);

        uint64_t used = 0ULL;
        for (auto& sc : impl_->classes) {
            const uint64_t share = (dynamic_page_budget * static_cast<uint64_t>(sc.layer_count))
                                 / static_cast<uint64_t>(impl_->num_layers);
            sc.num_pageable = static_cast<uint32_t>(share / static_cast<uint64_t>(sc.slot_bytes));
            used += static_cast<uint64_t>(sc.num_pageable) * static_cast<uint64_t>(sc.slot_bytes);
        }
        uint64_t rem = (dynamic_page_budget > used) ? (dynamic_page_budget - used) : 0ULL;
        bool progress = true;
        while (progress && rem > 0ULL) {
            progress = false;
            for (auto& sc : impl_->classes) {
                if (rem >= static_cast<uint64_t>(sc.slot_bytes)) {
                    sc.num_pageable += 1U;
                    rem -= static_cast<uint64_t>(sc.slot_bytes);
                    progress = true;
                }
            }
        }
    }

    for (auto& sc : impl_->classes) {
        while (sc.num_pageable > 0U) {
            const size_t bytes = static_cast<size_t>(sc.num_pageable) * static_cast<size_t>(sc.slot_bytes);
            void* ptr = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (ptr != nullptr) {
                sc.pageable_base = static_cast<uint8_t*>(ptr);
                break;
            }
            sc.num_pageable = (sc.num_pageable * 3U) / 4U;
        }

        const uint32_t total_slots = sc.num_pinned + sc.num_pageable;
        sc.slots.assign(total_slots, SlabSlotMeta{});
        sc.pin_prot_cap  = (sc.num_pinned   * 4U) / 5U;
        sc.page_prot_cap = (sc.num_pageable * 3U) / 5U;

        sc.pin_free.reserve(sc.num_pinned);
        for (uint32_t i = sc.num_pinned; i > 0U; --i) {
            sc.pin_free.push_back(i - 1U);
        }
        sc.page_free.reserve(sc.num_pageable);
        for (uint32_t i = total_slots; i > sc.num_pinned; --i) {
            sc.page_free.push_back(i - 1U);
        }

        impl_->total_pageable_slots += sc.num_pageable;
        impl_->pageable_bytes       += static_cast<uint64_t>(sc.num_pageable) * static_cast<uint64_t>(sc.slot_bytes);
    }

    impl_->initialized = true;
    return true;
}

void ExpertCacheManager::free_all() noexcept {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->clear_all();
    }
}

bool ExpertCacheManager::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

void ExpertCacheManager::set_freeze_promotion(bool freeze) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->freeze_promotion = freeze;
}

bool ExpertCacheManager::is_promotion_frozen() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->freeze_promotion;
}

bool ExpertCacheManager::lookup_and_pin(ExpertKey key, CachedExpertView& out_view) noexcept {
    out_view = CachedExpertView{};
    if (!impl_ || !impl_->initialized) return false;
    if (key.layer_idx >= impl_->num_layers || key.expert_id >= impl_->num_experts) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    ++impl_->stats.lookups;

    const uint32_t lid = key.linear_id(impl_->num_experts);
    impl_->record_frequency_access(lid);

    const uint32_t local_slot = impl_->key_to_slot[lid];
    if (local_slot == kInvalidIdx) {
        ++impl_->stats.misses;
        return false;
    }

    const uint32_t class_id = impl_->layer_to_class[key.layer_idx];
    SlabClass&     sc       = impl_->classes[class_id];
    SlabSlotMeta&  meta     = sc.slots[local_slot];

    ++meta.pin_count;
    meta.last_access_tick = impl_->access_clock;
    if (meta.hit_count < std::numeric_limits<uint16_t>::max()) {
        ++meta.hit_count;
    }

    const bool is_pinned = sc.is_pinned_slot(local_slot);
    if (is_pinned) {
        ++impl_->stats.hits_pinned;
    } else {
        ++impl_->stats.hits_pageable;
    }

    if (!impl_->freeze_promotion) {
        if (is_pinned) {
            const uint8_t target = (meta.list_id == kListPinProb && sc.pin_prot_cap > 0U)
                                 ? kListPinProt : meta.list_id;
            sc.detach(local_slot);
            sc.push_front(target, local_slot);
            if (target == kListPinProt) {
                sc.enforce_prot_cap(kListPinProt, kListPinProb, sc.pin_prot_cap);
            }
        } else {
            const uint8_t target = (meta.list_id == kListPageProb && sc.page_prot_cap > 0U)
                                 ? kListPageProt : meta.list_id;
            sc.detach(local_slot);
            sc.push_front(target, local_slot);
            if (target == kListPageProt) {
                sc.enforce_prot_cap(kListPageProt, kListPageProb, sc.page_prot_cap);
            }
        }
    }

    out_view.tier                   = is_pinned ? ResidencyTier::kRamPinned : ResidencyTier::kRamPageable;
    out_view.host_ptr               = sc.slot_ptr(local_slot);
    out_view.layout                 = meta.layout;
    out_view.pin_handle             = encode_handle(class_id, local_slot);
    out_view.eligible_for_promotion = (!is_pinned && !impl_->freeze_promotion
                                       && sc.num_pinned > 0U && impl_->global_freq[lid] >= 2U);
    return true;
}

bool ExpertCacheManager::lookup_and_pin_readonly(ExpertKey key, CachedExpertView& out_view) noexcept {
    out_view = CachedExpertView{};
    if (!impl_ || !impl_->initialized) return false;
    if (key.layer_idx >= impl_->num_layers || key.expert_id >= impl_->num_experts) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    ++impl_->stats.lookups;

    const uint32_t lid        = key.linear_id(impl_->num_experts);
    const uint32_t local_slot = impl_->key_to_slot[lid];
    if (local_slot == kInvalidIdx) {
        ++impl_->stats.misses;
        return false;
    }

    const uint32_t class_id = impl_->layer_to_class[key.layer_idx];
    SlabClass&     sc       = impl_->classes[class_id];
    SlabSlotMeta&  meta     = sc.slots[local_slot];

    // Chi pin slot de DMA/memcpy an toan; KHONG cham global_freq, KHONG doi SLRU, KHONG thang bac!
    ++meta.pin_count;

    const bool is_pinned = sc.is_pinned_slot(local_slot);
    if (is_pinned) {
        ++impl_->stats.hits_pinned;
    } else {
        ++impl_->stats.hits_pageable;
    }

    out_view.tier                   = is_pinned ? ResidencyTier::kRamPinned : ResidencyTier::kRamPageable;
    out_view.host_ptr               = sc.slot_ptr(local_slot);
    out_view.layout                 = meta.layout;
    out_view.pin_handle             = encode_handle(class_id, local_slot);
    out_view.eligible_for_promotion = false;
    return true;
}

void ExpertCacheManager::unpin(uint64_t pin_handle) noexcept {
    if (!impl_ || pin_handle == kInvalidCacheHandle) return;
    uint32_t class_id = 0U;
    uint32_t slot_idx = 0U;
    decode_handle(pin_handle, class_id, slot_idx);

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->initialized || class_id >= impl_->classes.size()) return;
    auto& sc = impl_->classes[class_id];
    if (slot_idx >= sc.slots.size()) return;
    if (sc.slots[slot_idx].pin_count > 0U) {
        --sc.slots[slot_idx].pin_count;
    }
}

bool ExpertCacheManager::insert_from_nvme_bounce(
    ExpertKey                 key,
    const uint8_t*            bounce_ptr,
    const ExpertBounceLayout& bounce_layout
) noexcept {
    if (!impl_ || !impl_->initialized || bounce_ptr == nullptr) return false;
    if (key.layer_idx >= impl_->num_layers || key.expert_id >= impl_->num_experts) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);

    if (impl_->freeze_promotion) {
        ++impl_->stats.skipped_frozen;
        return false;
    }

    const uint32_t lid = key.linear_id(impl_->num_experts);
    if (impl_->key_to_slot[lid] != kInvalidIdx) {
        return true;
    }

    const uint32_t            class_id = impl_->layer_to_class[key.layer_idx];
    SlabClass&                sc       = impl_->classes[class_id];
    const ExpertPackedLayout& layout   = impl_->layer_layouts[key.layer_idx];

    if (sc.slots.empty()) {
        return false;
    }

    const uint16_t new_freq = impl_->global_freq[lid];
    uint32_t       dst_slot = kInvalidIdx;
    uint8_t        dst_list = kListPageProb;

    if (!sc.pin_free.empty()) {
        dst_slot = sc.pin_free.back();
        sc.pin_free.pop_back();
        dst_list = kListPinProb;
    } else if (!sc.page_free.empty()) {
        dst_slot = sc.page_free.back();
        sc.page_free.pop_back();
        dst_list = kListPageProb;
    } else {
        const bool use_pageable = (sc.num_pageable > 0U);
        const uint32_t victim = use_pageable
            ? sc.pick_tier_victim(sc.page_prob, sc.page_prot, impl_->global_freq)
            : sc.pick_tier_victim(sc.pin_prob,  sc.pin_prot,  impl_->global_freq);

        if (victim == kInvalidIdx) {
            ++impl_->stats.skipped_all_pin;
            return false;
        }

        const SlabSlotMeta& vm       = sc.slots[victim];
        const uint16_t      vic_freq = (vm.linear_key != kInvalidIdx) ? impl_->global_freq[vm.linear_key] : 0U;

        if (!should_admit_over_victim(new_freq, vic_freq, impl_->access_clock, vm.last_access_tick)) {
            return false;
        }

        const uint32_t old_key = vm.linear_key;
        sc.detach(victim);
        if (old_key != kInvalidIdx) {
            impl_->key_to_slot[old_key] = kInvalidIdx;
            --impl_->resident_count;
            ++impl_->stats.evictions;
        }

        dst_slot = victim;
        dst_list = use_pageable ? kListPageProb : kListPinProb;
    }

    pack_expert_from_bounce(sc.slot_ptr(dst_slot), layout, bounce_ptr, bounce_layout);

    SlabSlotMeta& meta    = sc.slots[dst_slot];
    meta.linear_key       = lid;
    meta.last_access_tick = impl_->access_clock;
    meta.pin_count        = 0U;
    meta.hit_count        = 1U;
    meta.layout           = layout;

    sc.push_front(dst_list, dst_slot);
    impl_->key_to_slot[lid] = dst_slot;
    ++impl_->resident_count;
    ++impl_->stats.insertions;
    return true;
}

bool ExpertCacheManager::copy_pageable_hit_to_bounce(
    ExpertKey               key,
    const CachedExpertView& view,
    uint8_t*                pinned_bounce_dst,
    size_t                  bounce_slot_bytes
) noexcept {
    if (!impl_ || !impl_->initialized || view.host_ptr == nullptr || pinned_bounce_dst == nullptr) {
        return false;
    }
    if (view.layout.total_bytes > bounce_slot_bytes) {
        unpin(view.pin_handle);
        return false;
    }

    std::memcpy(pinned_bounce_dst, view.host_ptr, view.layout.total_bytes);

    uint32_t class_id  = 0U;
    uint32_t page_slot = 0U;
    decode_handle(view.pin_handle, class_id, page_slot);

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (class_id >= impl_->classes.size()) return true;
    SlabClass& sc = impl_->classes[class_id];
    if (page_slot >= sc.slots.size()) return true;

    if (sc.slots[page_slot].pin_count > 0U) {
        --sc.slots[page_slot].pin_count;
    }

    if (!view.eligible_for_promotion || impl_->freeze_promotion || sc.num_pinned == 0U) {
        return true;
    }

    const uint32_t lid = key.linear_id(impl_->num_experts);
    if (impl_->key_to_slot[lid] != page_slot || sc.slots[page_slot].pin_count != 0U) {
        return true;
    }

    if (!sc.pin_free.empty()) {
        const uint32_t pin_slot = sc.pin_free.back();
        sc.pin_free.pop_back();

        std::memcpy(sc.slot_ptr(pin_slot), pinned_bounce_dst, view.layout.total_bytes);

        const uint16_t           hits   = sc.slots[page_slot].hit_count;
        const ExpertPackedLayout layout = sc.slots[page_slot].layout;

        sc.detach(page_slot);
        sc.slots[page_slot].linear_key       = kInvalidIdx;
        sc.slots[page_slot].hit_count        = 0U;
        sc.slots[page_slot].last_access_tick = 0ULL;
        sc.page_free.push_back(page_slot);

        SlabSlotMeta& pm    = sc.slots[pin_slot];
        pm.linear_key       = lid;
        pm.last_access_tick = impl_->access_clock;
        pm.pin_count        = 0U;
        pm.hit_count        = hits;
        pm.layout           = layout;
        sc.push_front(kListPinProt, pin_slot);
        sc.enforce_prot_cap(kListPinProt, kListPinProb, sc.pin_prot_cap);

        impl_->key_to_slot[lid] = pin_slot;
        ++impl_->stats.promotions;
        return true;
    }

    const uint32_t victim_pin = sc.pick_tier_victim(sc.pin_prob, sc.pin_prot, impl_->global_freq);
    if (victim_pin == kInvalidIdx) {
        return true;
    }

    const SlabSlotMeta& vm       = sc.slots[victim_pin];
    const uint16_t      hot_freq = impl_->global_freq[lid];
    const uint16_t      vic_freq = (vm.linear_key != kInvalidIdx) ? impl_->global_freq[vm.linear_key] : 0U;

    if (!should_admit_over_victim(hot_freq, vic_freq, impl_->access_clock, vm.last_access_tick)) {
        return true;
    }

    const uint32_t           victim_key    = vm.linear_key;
    const uint64_t           victim_tick   = vm.last_access_tick;
    const uint16_t           victim_hits   = vm.hit_count;
    const ExpertPackedLayout victim_layout = vm.layout;

    const uint16_t           hot_hits      = sc.slots[page_slot].hit_count;
    const ExpertPackedLayout hot_layout    = sc.slots[page_slot].layout;

    std::memcpy(sc.slot_ptr(page_slot), sc.slot_ptr(victim_pin), victim_layout.total_bytes);
    std::memcpy(sc.slot_ptr(victim_pin), pinned_bounce_dst, hot_layout.total_bytes);

    sc.detach(victim_pin);
    sc.detach(page_slot);

    SlabSlotMeta& pm    = sc.slots[victim_pin];
    pm.linear_key       = lid;
    pm.last_access_tick = impl_->access_clock;
    pm.pin_count        = 0U;
    pm.hit_count        = hot_hits;
    pm.layout           = hot_layout;
    sc.push_front(kListPinProt, victim_pin);
    sc.enforce_prot_cap(kListPinProt, kListPinProb, sc.pin_prot_cap);
    impl_->key_to_slot[lid] = victim_pin;

    SlabSlotMeta& gm    = sc.slots[page_slot];
    gm.linear_key       = victim_key;
    gm.last_access_tick = victim_tick;
    gm.pin_count        = 0U;
    gm.hit_count        = victim_hits;
    gm.layout           = victim_layout;
    sc.push_front(kListPageProb, page_slot);
    if (victim_key != kInvalidIdx) {
        impl_->key_to_slot[victim_key] = page_slot;
    }

    ++impl_->stats.promotions;
    ++impl_->stats.demotions;
    return true;
}

PinnedBouncePool& ExpertCacheManager::bounce_pool() noexcept {
    return impl_->bounce_pool;
}

const PinnedBouncePool& ExpertCacheManager::bounce_pool() const noexcept {
    return impl_->bounce_pool;
}

const ExpertPackedLayout& ExpertCacheManager::layer_packed_layout(uint32_t layer_idx) const noexcept {
    return impl_->layer_layouts[layer_idx];
}

uint32_t ExpertCacheManager::total_pinned_slots() const noexcept {
    return impl_ ? impl_->total_pinned_slots : 0U;
}

uint32_t ExpertCacheManager::total_pageable_slots() const noexcept {
    return impl_ ? impl_->total_pageable_slots : 0U;
}

uint32_t ExpertCacheManager::resident_count() const noexcept {
    if (!impl_) return 0U;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->resident_count;
}

uint64_t ExpertCacheManager::pinned_cache_bytes() const noexcept {
    return impl_ ? impl_->pinned_bytes : 0ULL;
}

uint64_t ExpertCacheManager::pageable_cache_bytes() const noexcept {
    return impl_ ? impl_->pageable_bytes : 0ULL;
}

ExpertCacheStats ExpertCacheManager::get_stats() const noexcept {
    if (!impl_) return ExpertCacheStats{};
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->stats;
}

void ExpertCacheManager::reset_stats() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->stats = ExpertCacheStats{};
}

} // namespace vortex::moe
