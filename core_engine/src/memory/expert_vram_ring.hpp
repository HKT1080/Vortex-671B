#pragma once

#include "memory/expert_cache_manager.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::moe {

struct VramExpertSliceView {
    const void* d_gate      = nullptr;
    const void* d_up        = nullptr;
    const void* d_down      = nullptr;
    uint32_t    slot_idx    = 0U;
    uint32_t    total_bytes = 0U;
};

// Vong dem VRAM 8 slots bao ve bang cap cudaEvent_t hai chieu (h2d_done & compute_done)
// cho phep chong lap tuyet doi H2D DMA va GPU Compute, dong thoi giai phong pin Tier-1A Pinned an toan.
class ExpertVramRing {
public:
    ExpertVramRing() = default;
    ~ExpertVramRing();

    ExpertVramRing(const ExpertVramRing&) = delete;
    ExpertVramRing& operator=(const ExpertVramRing&) = delete;

    bool allocate(uint32_t num_slots, uint32_t per_slot_bytes, std::string& out_error);
    void free_all() noexcept;

    bool     is_allocated() const noexcept { return d_pool_ != nullptr; }
    uint32_t num_slots() const noexcept { return num_slots_; }
    uint32_t slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }

    // Chon khe tiep theo tren ring:
    //  1) Neu khe cu con gan pin Tier-1A Pinned Cache, dam bao H2D truoc da xong roi unpin()
    //  2) Cho h2d_stream doi compute_done_event cua khe (non-blocking tren CPU!)
    uint32_t acquire_slot_for_h2d(
        cudaStream_t        h2d_stream,
        ExpertCacheManager* cache_to_unpin = nullptr
    );

    // Day 1 expert da nen gon (tu Tier-1A Pinned Cache hoac Bounce da copy tu Tier-1B Pageable)
    bool enqueue_packed_h2d(
        uint32_t                  slot_idx,
        const void*               h_packed_pinned_src,
        const ExpertPackedLayout& packed_layout,
        cudaStream_t              h2d_stream,
        uint64_t                  attached_cache_pin_handle = kInvalidCacheHandle
    );

    // Day 1 expert truc tiep tu NVMe Bounce Slot (bo qua head_pad, 0 CPU memcpy)
    bool enqueue_nvme_bounce_h2d(
        uint32_t                  slot_idx,
        const uint8_t*            h_bounce_pinned_src,
        const ExpertBounceLayout& bounce_layout,
        const ExpertPackedLayout& packed_layout,
        cudaStream_t              h2d_stream
    );

    // Cho compute_stream doi h2d_done_event cua khe va tra ve con tro GPU (gate, up, down)
    bool wait_h2d_on_compute(
        uint32_t             slot_idx,
        cudaStream_t         compute_stream,
        VramExpertSliceView& out_view
    ) const;

    // Danh dau compute_stream da tinh xong khe nay -> cho phep H2D tai su dung
    bool mark_compute_done(uint32_t slot_idx, cudaStream_t compute_stream);

    // Giai phong toan bo pin Tier-1A Pinned con gan tren ring (goi cuoi token/layer neu can)
    void release_all_cache_pins(ExpertCacheManager* cache_to_unpin);

    // Cho phep tai su dung raw VRAM buffer cua ring (vd. stream tung lat LM Head cuoi layer 93)
    void* raw_device_ptr() const noexcept { return d_pool_; }

private:
    struct SlotState {
        void*              d_ptr                 = nullptr;
        cudaEvent_t        h2d_done_event        = nullptr;
        cudaEvent_t        compute_done_event    = nullptr;
        ExpertPackedLayout active_layout{};
        uint64_t           attached_cache_handle = kInvalidCacheHandle;
        bool               h2d_recorded          = false;
    };

    void*                  d_pool_      = nullptr;
    uint32_t               num_slots_   = 0U;
    uint32_t               slot_bytes_  = 0U;
    uint64_t               total_bytes_ = 0ULL;
    uint32_t               next_slot_   = 0U;
    std::vector<SlotState> slots_;
};

} // namespace vortex::moe
