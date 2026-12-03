#pragma once

#include "vortex_contracts.h"
#include "io/hybrid_streamer.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vortex::memory {

struct VramRingConfig {
    uint32_t max_vram_pinned    = 4;             // Tran so layer NVMe ghim co dinh trong VRAM
    size_t   vram_reserve_bytes = 260ULL << 20;  // Du phong VRAM cho Windows WDDM
    bool     print_stats        = false;         // In thong ke moi pass (co dong bo GPU cuoi pass, chi debug)
};

struct PassStats {
    uint64_t pass_index       = 0;
    double   wall_s           = 0.0;  // Thoi gian pass (da dong bo GPU)
    double   io_wait_s        = 0.0;  // Main cho worker dua layer vao hang doi H2D
    double   gpu_s            = 0.0;  // Span GPU (cudaEvent) cua pass
    double   nvme_busy_s      = 0.0;  // Reader dang ReadFile trong cua so pass
    double   worker_starve_s  = 0.0;  // Worker cho buffer staging NVMe
    double   reader_blocked_s = 0.0;  // Reader cho buffer staging trong
    uint32_t ram_layers       = 0;
    uint32_t nvme_layers      = 0;
    uint32_t vram_layers      = 0;
};

class VramRingPipeline {
public:
    static constexpr uint32_t kNumVramSlots   = 3;
    static constexpr uint32_t kEventRing      = 8;
    static constexpr size_t   kSlotAlignBytes = 65536ULL;  // Can le 64 KiB

    // Callback chay tren compute_stream cho moi layer co du lieu tren VRAM
    using ComputeCallback = std::function<void(void* d_layer_ptr, uint32_t layer_idx, size_t layer_size,
                                               uint64_t step, cudaStream_t compute_stream)>;

    VramRingPipeline();
    ~VramRingPipeline();

    VramRingPipeline(const VramRingPipeline&) = delete;
    VramRingPipeline& operator=(const VramRingPipeline&) = delete;
    VramRingPipeline(VramRingPipeline&&) = delete;
    VramRingPipeline& operator=(VramRingPipeline&&) = delete;

    // streamer phai song lau hon pipeline. Goi sau streamer->open() va sau khi cap phat cac buffer VRAM khac.
    bool init(io::HybridTieredStreamer* streamer, size_t max_layer_bytes = 0,
              const VramRingConfig& cfg = VramRingConfig{});
    void shutdown();

    // Chay 1 pass day du num_layers layer. Tham so prefetch giu de tuong thich, khong con tac dung:
    // reader NVMe chay lien tuc nen khong can goi truoc.
    bool run_pass(const ComputeCallback& compute_cb, uint32_t prefetch_next_layers = 0);

    // Giu de tuong thich, no-op.
    void prefetch_layers(uint32_t /*count*/ = kNumVramSlots) {}

    uint64_t         get_completed_steps() const { return next_step_to_run_; }
    size_t           get_slot_bytes() const { return slot_bytes_; }
    uint32_t         get_num_vram_pinned() const { return num_vram_pinned_; }
    const PassStats& last_pass_stats() const { return last_stats_; }

private:
    void     worker_loop();
    uint64_t streamed_index(uint64_t step) const;

    io::HybridTieredStreamer* streamer_;
    bool                      initialized_;
    size_t                    slot_bytes_;
    uint32_t                  num_layers_;
    VramRingConfig            cfg_;

    std::vector<uint8_t>      is_ram_;          // 1 = layer nam tren RAM pinned (H2D truc tiep)
    std::vector<uint8_t>      is_vram_pinned_;  // 1 = layer ghim co dinh tren VRAM (khong H2D)
    std::vector<void*>        vram_pinned_ptr_; // con tro VRAM cua layer ghim
    std::vector<uint32_t>     stream_prefix_;   // so layer di qua ring truoc layer l trong chu ky
    uint32_t                  streamed_per_cycle_;
    uint32_t                  num_vram_pinned_;
    uint32_t                  num_ram_layers_;
    uint32_t                  num_nvme_layers_;

    std::array<void*, kNumVramSlots>      vram_slots_;
    cudaStream_t                          transfer_stream_;
    cudaStream_t                          compute_stream_;
    std::array<cudaEvent_t, kEventRing>   ev_vram_ready_;
    std::array<cudaEvent_t, kEventRing>   ev_vram_free_;
    cudaEvent_t                           ev_pass_begin_;
    cudaEvent_t                           ev_pass_end_;

    std::thread             worker_thread_;
    std::mutex              mtx_;
    std::condition_variable cv_;
    int64_t                 h2d_queued_step_;  // step lon nhat da enqueue xong (H2D hoac pinned)
    int64_t                 cmp_done_k_;       // streamed index lon nhat da record ev_vram_free
    bool                    stop_worker_;
    bool                    worker_failed_;

    uint64_t                  next_step_to_run_;
    uint64_t                  pass_counter_;
    std::atomic<uint64_t>     worker_wait_ns_;  // worker cho NVMe staging (tich luy)
    PassStats                 last_stats_;
};

} // namespace vortex::memory
