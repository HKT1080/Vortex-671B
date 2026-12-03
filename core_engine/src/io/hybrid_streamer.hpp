#pragma once

#include "vortex_contracts.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vortex::io {

// Buffer staging (pinned) da duoc reader nap xong tu NVMe, cho worker lay ra de H2D.
struct StagingLease {
    void*    ptr   = nullptr;
    uint32_t buf   = 0;    // chi so buffer, dung de release
    uint32_t layer = 0;
    size_t   bytes = 0;
};

// Bo dem tich luy (nanosecond). VramRingPipeline lay hieu so truoc/sau moi pass.
struct IoCounters {
    uint64_t nvme_busy_ns      = 0;  // ReadFile dang chay
    uint64_t reader_blocked_ns = 0;  // Reader cho buffer staging trong (backpressure)
    uint64_t nvme_bytes        = 0;
};

class HybridTieredStreamer final : public INvmeStreamer {
public:
    static constexpr uint64_t kDefaultReserveRamBytes = 3500ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kMinReserveRamBytes     = 900ULL  * 1024ULL * 1024ULL;
    static constexpr uint32_t kDefaultStagingBuffers  = 4;
    static constexpr uint32_t kMinStagingBuffers      = 2;
    static constexpr uint32_t kMaxStagingBuffers      = 8;
    static constexpr size_t   kIoQueueDepth           = 8;
    static constexpr size_t   kIoChunkBytes           = 4ULL * 1024ULL * 1024ULL;

    HybridTieredStreamer();
    ~HybridTieredStreamer() override;

    HybridTieredStreamer(const HybridTieredStreamer&) = delete;
    HybridTieredStreamer& operator=(const HybridTieredStreamer&) = delete;
    HybridTieredStreamer(HybridTieredStreamer&&) = delete;
    HybridTieredStreamer& operator=(HybridTieredStreamer&&) = delete;

    bool open(const std::wstring& model_path, const std::vector<LayerDescriptor>& descs);

    // staging_buffers: so buffer pinned cho NVMe prefetch (2..8).
    // Moi buffer lay tu cung ngan sach RAM voi 1 layer, nen moi buffer tang them ~1 layer tren NVMe moi pass.
    bool open(const std::wstring& model_path, const std::vector<LayerDescriptor>& descs,
              uint32_t max_ram_layers_override,
              uint64_t reserve_ram_bytes = kDefaultReserveRamBytes,
              uint32_t staging_buffers   = kDefaultStagingBuffers);

    void close();

    uint64_t get_file_size() const override { return 0ULL; }
    uint32_t get_num_layers() const override { return static_cast<uint32_t>(offsets_.size()); }
    size_t   get_layer_size(uint32_t layer_idx) const override;
    bool     stage_to_pinned(uint32_t layer_idx, void* pinned_dst) override;  // duong dong bo (du phong)

    // ---- API cho VramRingPipeline ----
    bool        is_ram_resident(uint32_t layer_idx) const;
    const void* ram_layer_ptr(uint32_t layer_idx) const;             // pinned: H2D truc tiep, khong memcpy
    bool        read_layer_sync(uint32_t layer_idx, void* dst);      // dst phai la pinned, >= layer size
    bool        start_prefetch(const std::vector<uint8_t>& vram_resident);
    void        stop_prefetch();
    bool        pop_ready(uint32_t expected_layer, StagingLease& out);  // block den khi reader nap xong
    void        release_staging(uint32_t buf);
    IoCounters  io_counters() const;
    size_t      get_staging_bytes() const { return max_layer_bytes_ * staging_.size(); }

    void     reset_stats();
    uint32_t get_num_ram_layers() const { return num_ram_layers_; }
    uint64_t get_ram_hits() const { return ram_hits_.load(std::memory_order_relaxed); }
    uint64_t get_nvme_reads() const { return nvme_reads_.load(std::memory_order_relaxed); }
    size_t   get_ram_cache_bytes() const { return ram_cache_bytes_; }

private:
    struct ReadyItem {
        uint32_t buf;
        uint32_t layer;
    };

    bool read_nvme_overlapped(uint64_t file_offset, void* dst, size_t bytes);
    void reader_loop();

    void*                             h_file_;
    std::array<void*, kIoQueueDepth>  io_events_;
    std::vector<uint64_t>             offsets_;
    std::vector<size_t>               sizes_;
    std::vector<void*>                ram_layers_;     // pinned (cudaHostAlloc)
    uint32_t                          num_ram_layers_;
    size_t                            ram_cache_bytes_;
    size_t                            max_layer_bytes_;

    std::vector<void*>                staging_;        // pinned (cudaHostAlloc)
    std::vector<uint32_t>             nvme_seq_;       // thu tu layer NVMe trong 1 chu ky

    std::mutex                        mtx_;            // bao ve free_bufs_, ready_, flags
    std::condition_variable           cv_;
    std::mutex                        io_mtx_;         // bao ve h_file_/io_events_ (reader va doc dong bo)
    std::deque<uint32_t>              free_bufs_;
    std::deque<ReadyItem>             ready_;
    std::thread                       reader_;
    bool                              prefetch_stop_;
    bool                              reader_failed_;

    std::atomic<uint64_t>             ram_hits_;
    std::atomic<uint64_t>             nvme_reads_;
    std::atomic<uint64_t>             nvme_busy_ns_;
    std::atomic<uint64_t>             reader_blocked_ns_;
    std::atomic<uint64_t>             nvme_bytes_;
};

} // namespace vortex::io
