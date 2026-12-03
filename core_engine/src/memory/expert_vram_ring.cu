#include "memory/expert_vram_ring.hpp"

#include <sstream>

namespace vortex::moe {

ExpertVramRing::~ExpertVramRing() {
    free_all();
}

bool ExpertVramRing::allocate(uint32_t num_slots, uint32_t per_slot_bytes, std::string& out_error) {
    free_all();
    out_error.clear();

    if (num_slots == 0U || per_slot_bytes == 0U) {
        out_error = "ExpertVramRing: num_slots hoac per_slot_bytes khong hop le.";
        return false;
    }

    num_slots_   = num_slots;
    slot_bytes_  = static_cast<uint32_t>(align_up_u64(per_slot_bytes, kSectorBytes));
    total_bytes_ = static_cast<uint64_t>(num_slots_) * static_cast<uint64_t>(slot_bytes_);
    next_slot_   = 0U;

    const cudaError_t err = cudaMalloc(&d_pool_, static_cast<size_t>(total_bytes_));
    if (err != cudaSuccess || d_pool_ == nullptr) {
        std::ostringstream oss;
        oss << "ExpertVramRing cudaMalloc (" << (static_cast<double>(total_bytes_) / (1024.0 * 1024.0))
            << " MiB) that bai: " << cudaGetErrorString(err);
        out_error = oss.str();
        d_pool_   = nullptr;
        free_all();
        return false;
    }

    slots_.resize(num_slots_);
    auto* base = static_cast<uint8_t*>(d_pool_);

    for (uint32_t i = 0U; i < num_slots_; ++i) {
        SlotState& s = slots_[i];
        s.d_ptr                 = base + static_cast<size_t>(i) * static_cast<size_t>(slot_bytes_);
        s.attached_cache_handle = kInvalidCacheHandle;
        s.h2d_recorded          = false;

        if (cudaEventCreateWithFlags(&s.h2d_done_event, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.compute_done_event, cudaEventDisableTiming) != cudaSuccess) {
            out_error = "ExpertVramRing: cudaEventCreateWithFlags that bai.";
            free_all();
            return false;
        }
    }

    return true;
}

void ExpertVramRing::free_all() noexcept {
    for (auto& s : slots_) {
        if (s.h2d_done_event != nullptr) {
            cudaEventDestroy(s.h2d_done_event);
            s.h2d_done_event = nullptr;
        }
        if (s.compute_done_event != nullptr) {
            cudaEventDestroy(s.compute_done_event);
            s.compute_done_event = nullptr;
        }
        s.d_ptr                 = nullptr;
        s.attached_cache_handle = kInvalidCacheHandle;
        s.h2d_recorded          = false;
    }
    slots_.clear();

    if (d_pool_ != nullptr) {
        cudaFree(d_pool_);
        d_pool_ = nullptr;
    }
    num_slots_   = 0U;
    slot_bytes_  = 0U;
    total_bytes_ = 0ULL;
    next_slot_   = 0U;
}

uint32_t ExpertVramRing::acquire_slot_for_h2d(
    cudaStream_t        h2d_stream,
    ExpertCacheManager* cache_to_unpin
) {
    const uint32_t idx = next_slot_;
    next_slot_ = (next_slot_ + 1U) % num_slots_;

    SlotState& s = slots_[idx];

    // Neu khe cu dang giu pin tren Tier-1A Pinned Cache, dam bao lenh H2D truoc da xong roi nha pin
    if (s.attached_cache_handle != kInvalidCacheHandle) {
        if (s.h2d_recorded && cudaEventQuery(s.h2d_done_event) == cudaErrorNotReady) {
            cudaEventSynchronize(s.h2d_done_event);
        }
        if (cache_to_unpin != nullptr) {
            cache_to_unpin->unpin(s.attached_cache_handle);
        }
        s.attached_cache_handle = kInvalidCacheHandle;
    }

    // Bat buoc h2d_stream doi compute_stream dung xong khe nay (hoan toan bat dong bo tren GPU)
    cudaStreamWaitEvent(h2d_stream, s.compute_done_event, 0U);
    return idx;
}

bool ExpertVramRing::enqueue_packed_h2d(
    uint32_t                  slot_idx,
    const void*               h_packed_pinned_src,
    const ExpertPackedLayout& packed_layout,
    cudaStream_t              h2d_stream,
    uint64_t                  attached_cache_pin_handle
) {
    if (slot_idx >= num_slots_ || h_packed_pinned_src == nullptr || packed_layout.total_bytes > slot_bytes_) {
        return false;
    }

    SlotState& s = slots_[slot_idx];
    if (cudaMemcpyAsync(s.d_ptr, h_packed_pinned_src, packed_layout.total_bytes,
                        cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(s.h2d_done_event, h2d_stream) != cudaSuccess) {
        return false;
    }

    s.active_layout         = packed_layout;
    s.attached_cache_handle = attached_cache_pin_handle;
    s.h2d_recorded          = true;
    return true;
}

bool ExpertVramRing::enqueue_nvme_bounce_h2d(
    uint32_t                  slot_idx,
    const uint8_t*            h_bounce_pinned_src,
    const ExpertBounceLayout& bounce_layout,
    const ExpertPackedLayout& packed_layout,
    cudaStream_t              h2d_stream
) {
    if (slot_idx >= num_slots_ || h_bounce_pinned_src == nullptr || packed_layout.total_bytes > slot_bytes_) {
        return false;
    }

    SlotState& s     = slots_[slot_idx];
    auto*      d_dst = static_cast<uint8_t*>(s.d_ptr);

    if (cudaMemcpyAsync(d_dst + packed_layout.off_gate,
                        h_bounce_pinned_src + bounce_layout.off_gate,
                        packed_layout.bytes_gate,
                        cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_dst + packed_layout.off_up,
                        h_bounce_pinned_src + bounce_layout.off_up,
                        packed_layout.bytes_up,
                        cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_dst + packed_layout.off_down,
                        h_bounce_pinned_src + bounce_layout.off_down,
                        packed_layout.bytes_down,
                        cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(s.h2d_done_event, h2d_stream) != cudaSuccess) {
        return false;
    }

    s.active_layout         = packed_layout;
    s.attached_cache_handle = kInvalidCacheHandle;
    s.h2d_recorded          = true;
    return true;
}

bool ExpertVramRing::wait_h2d_on_compute(
    uint32_t             slot_idx,
    cudaStream_t         compute_stream,
    VramExpertSliceView& out_view
) const {
    out_view = VramExpertSliceView{};
    if (slot_idx >= num_slots_) {
        return false;
    }

    const SlotState& s = slots_[slot_idx];
    if (cudaStreamWaitEvent(compute_stream, s.h2d_done_event, 0U) != cudaSuccess) {
        return false;
    }

    const auto* base     = static_cast<const uint8_t*>(s.d_ptr);
    out_view.d_gate      = base + s.active_layout.off_gate;
    out_view.d_up        = base + s.active_layout.off_up;
    out_view.d_down      = base + s.active_layout.off_down;
    out_view.slot_idx    = slot_idx;
    out_view.total_bytes = s.active_layout.total_bytes;
    return true;
}

bool ExpertVramRing::mark_compute_done(uint32_t slot_idx, cudaStream_t compute_stream) {
    if (slot_idx >= num_slots_) {
        return false;
    }
    return cudaEventRecord(slots_[slot_idx].compute_done_event, compute_stream) == cudaSuccess;
}

void ExpertVramRing::release_all_cache_pins(ExpertCacheManager* cache_to_unpin) {
    for (auto& s : slots_) {
        if (s.attached_cache_handle != kInvalidCacheHandle) {
            if (s.h2d_recorded) {
                cudaEventSynchronize(s.h2d_done_event);
            }
            if (cache_to_unpin != nullptr) {
                cache_to_unpin->unpin(s.attached_cache_handle);
            }
            s.attached_cache_handle = kInvalidCacheHandle;
        }
    }
}

} // namespace vortex::moe
