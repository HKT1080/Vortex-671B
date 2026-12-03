#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "io/hybrid_streamer.hpp"

#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace vortex::io {

namespace {

using Clock = std::chrono::steady_clock;

inline uint64_t elapsed_ns(Clock::time_point t0) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
}

} // namespace

HybridTieredStreamer::HybridTieredStreamer()
    : h_file_(INVALID_HANDLE_VALUE),
      io_events_{},
      num_ram_layers_(0),
      ram_cache_bytes_(0),
      max_layer_bytes_(0),
      prefetch_stop_(true),
      reader_failed_(false),
      ram_hits_(0),
      nvme_reads_(0),
      nvme_busy_ns_(0),
      reader_blocked_ns_(0),
      nvme_bytes_(0) {}

HybridTieredStreamer::~HybridTieredStreamer() {
    close();
}

bool HybridTieredStreamer::open(const std::wstring& model_path,
                                const std::vector<LayerDescriptor>& descs) {
    return open(model_path, descs, UINT32_MAX, kDefaultReserveRamBytes, kDefaultStagingBuffers);
}

bool HybridTieredStreamer::open(const std::wstring& model_path,
                                const std::vector<LayerDescriptor>& descs,
                                uint32_t max_ram_layers_override,
                                uint64_t reserve_ram_bytes,
                                uint32_t staging_buffers) {
    close();

    if (descs.empty()) {
        std::fprintf(stderr, "[HybridStreamer] Danh sach layer rong!\n");
        return false;
    }
    staging_buffers = std::clamp(staging_buffers, kMinStagingBuffers, kMaxStagingBuffers);

    offsets_.reserve(descs.size());
    sizes_.reserve(descs.size());
    bool all_4k_aligned = true;
    for (const auto& d : descs) {
        const auto [off, sz] = d;
        offsets_.push_back(static_cast<uint64_t>(off));
        sizes_.push_back(static_cast<size_t>(sz));
        if ((static_cast<uint64_t>(off) & 4095ULL) != 0ULL ||
            (static_cast<size_t>(sz) & 4095ULL) != 0ULL) {
            all_4k_aligned = false;
        }
    }
    max_layer_bytes_ = *std::max_element(sizes_.begin(), sizes_.end());

    const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN
                      | (all_4k_aligned ? FILE_FLAG_NO_BUFFERING : 0UL);
    HANDLE hf = CreateFileW(model_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, flags, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[HybridStreamer] Khong mo duoc file model (err=%lu).\n", GetLastError());
        close();
        return false;
    }
    h_file_ = static_cast<void*>(hf);

    for (size_t i = 0; i < kIoQueueDepth; ++i) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (ev == nullptr) {
            close();
            return false;
        }
        io_events_[i] = static_cast<void*>(ev);
    }

    SetProcessWorkingSetSize(GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));

    const uint64_t eff_reserve  = std::max<uint64_t>(reserve_ram_bytes, kMinReserveRamBytes);
    const uint32_t total_layers = static_cast<uint32_t>(sizes_.size());
    const uint32_t max_allowed  = std::min<uint32_t>(total_layers, max_ram_layers_override);

    ram_layers_.assign(total_layers, nullptr);
    num_ram_layers_  = 0;
    ram_cache_bytes_ = 0;

    // Cap phat staging truoc: ngan sach RAM con lai moi duoc tinh cho layer RAM.
    staging_.assign(staging_buffers, nullptr);
    for (auto& s : staging_) {
        if (cudaHostAlloc(&s, max_layer_bytes_, cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[HybridStreamer] cudaHostAlloc staging (%zu B) that bai.\n",
                         max_layer_bytes_);
            close();
            return false;
        }
    }

    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        std::printf("[HybridStreamer] RAM trong: %.2f GiB | Giu lai: %.2f GiB | Staging: %u x %.0f MiB\n",
                    static_cast<double>(mem.ullAvailPhys) / 1073741824.0,
                    static_cast<double>(eff_reserve) / 1073741824.0,
                    staging_buffers,
                    static_cast<double>(max_layer_bytes_) / 1048576.0);
    }

    for (uint32_t l = 0; l < max_allowed; ++l) {
        const size_t sz = sizes_[l];
        if (sz == 0ULL) break;

        mem.dwLength = sizeof(mem);
        if (!GlobalMemoryStatusEx(&mem)) break;
        if (mem.ullAvailPhys <= eff_reserve + static_cast<uint64_t>(sz)) break;

        // Pinned (cudaHostAlloc): H2D DMA truc tiep tu day, khong can memcpy trung gian.
        void* buf = nullptr;
        if (cudaHostAlloc(&buf, sz, cudaHostAllocDefault) != cudaSuccess) break;
        if (!read_nvme_overlapped(offsets_[l], buf, sz)) {
            cudaFreeHost(buf);
            std::fprintf(stderr, "[HybridStreamer] Loi doc NVMe khi warmup Layer %u.\n", l);
            close();
            return false;
        }
        ram_layers_[l]    = buf;
        num_ram_layers_   = l + 1U;
        ram_cache_bytes_ += sz;
    }

    std::printf("[HybridStreamer] Ghim %u/%u layers len RAM pinned (%.2f GiB) | Con lai %u tren NVMe | %s\n",
                num_ram_layers_, total_layers,
                static_cast<double>(ram_cache_bytes_) / 1073741824.0,
                total_layers - num_ram_layers_,
                all_4k_aligned ? "DirectIO" : "Buffered");
    return true;
}

void HybridTieredStreamer::close() {
    stop_prefetch();

    for (void*& p : ram_layers_) {
        if (p != nullptr) { cudaFreeHost(p); p = nullptr; }
    }
    for (void*& p : staging_) {
        if (p != nullptr) { cudaFreeHost(p); p = nullptr; }
    }
    ram_layers_.clear();
    staging_.clear();
    nvme_seq_.clear();
    offsets_.clear();
    sizes_.clear();
    num_ram_layers_  = 0;
    ram_cache_bytes_ = 0;
    max_layer_bytes_ = 0;

    for (void*& ev : io_events_) {
        if (ev != nullptr) {
            CloseHandle(static_cast<HANDLE>(ev));
            ev = nullptr;
        }
    }
    if (h_file_ != INVALID_HANDLE_VALUE && h_file_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(h_file_));
    }
    h_file_ = INVALID_HANDLE_VALUE;
}

size_t HybridTieredStreamer::get_layer_size(uint32_t layer_idx) const {
    return (layer_idx < sizes_.size()) ? sizes_[layer_idx] : 0ULL;
}

void HybridTieredStreamer::reset_stats() {
    ram_hits_.store(0ULL, std::memory_order_relaxed);
    nvme_reads_.store(0ULL, std::memory_order_relaxed);
}

bool HybridTieredStreamer::is_ram_resident(uint32_t layer_idx) const {
    return layer_idx < ram_layers_.size() && ram_layers_[layer_idx] != nullptr;
}

const void* HybridTieredStreamer::ram_layer_ptr(uint32_t layer_idx) const {
    return is_ram_resident(layer_idx) ? ram_layers_[layer_idx] : nullptr;
}

IoCounters HybridTieredStreamer::io_counters() const {
    IoCounters c;
    c.nvme_busy_ns      = nvme_busy_ns_.load(std::memory_order_relaxed);
    c.reader_blocked_ns = reader_blocked_ns_.load(std::memory_order_relaxed);
    c.nvme_bytes        = nvme_bytes_.load(std::memory_order_relaxed);
    return c;
}

bool HybridTieredStreamer::read_layer_sync(uint32_t layer_idx, void* dst) {
    if (layer_idx >= sizes_.size() || dst == nullptr) return false;
    std::lock_guard<std::mutex> io(io_mtx_);
    return read_nvme_overlapped(offsets_[layer_idx], dst, sizes_[layer_idx]);
}

bool HybridTieredStreamer::stage_to_pinned(uint32_t layer_idx, void* pinned_dst) {
    if (layer_idx >= sizes_.size() || pinned_dst == nullptr) return false;
    if (is_ram_resident(layer_idx)) {
        std::memcpy(pinned_dst, ram_layers_[layer_idx], sizes_[layer_idx]);
        ram_hits_.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }
    if (!read_layer_sync(layer_idx, pinned_dst)) return false;
    nvme_reads_.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

bool HybridTieredStreamer::start_prefetch(const std::vector<uint8_t>& vram_resident) {
    stop_prefetch();

    nvme_seq_.clear();
    const uint32_t total = get_num_layers();
    for (uint32_t l = 0; l < total; ++l) {
        const bool on_ram  = ram_layers_[l] != nullptr;
        const bool on_vram = (l < vram_resident.size()) && (vram_resident[l] != 0U);
        if (!on_ram && !on_vram) {
            nvme_seq_.push_back(l);
        }
    }
    if (nvme_seq_.empty()) {
        return true;  // Khong con layer NVMe nao can doc
    }
    if (staging_.empty()) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        free_bufs_.clear();
        ready_.clear();
        for (uint32_t i = 0; i < staging_.size(); ++i) {
            free_bufs_.push_back(i);
        }
        prefetch_stop_ = false;
        reader_failed_ = false;
    }
    reader_ = std::thread(&HybridTieredStreamer::reader_loop, this);
    return true;
}

void HybridTieredStreamer::stop_prefetch() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        prefetch_stop_ = true;
    }
    cv_.notify_all();
    if (reader_.joinable()) {
        reader_.join();
    }
    std::lock_guard<std::mutex> lk(mtx_);
    free_bufs_.clear();
    ready_.clear();
}

void HybridTieredStreamer::reader_loop() {
    const size_t n = nvme_seq_.size();
    size_t seq = 0;

    for (;;) {
        uint32_t buf = 0;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            const auto t0 = Clock::now();
            cv_.wait(lk, [this]() {
                return prefetch_stop_ || reader_failed_ || !free_bufs_.empty();
            });
            reader_blocked_ns_.fetch_add(elapsed_ns(t0), std::memory_order_relaxed);
            if (prefetch_stop_ || reader_failed_) return;
            buf = free_bufs_.front();
            free_bufs_.pop_front();
        }

        // Reader chay vong tron qua cac layer NVMe, khong dung lai giua cac pass.
        const uint32_t layer = nvme_seq_[seq % n];
        const size_t   bytes = sizes_[layer];
        bool ok = false;
        {
            std::lock_guard<std::mutex> io(io_mtx_);
            const auto t1 = Clock::now();
            ok = read_nvme_overlapped(offsets_[layer], staging_[buf], bytes);
            nvme_busy_ns_.fetch_add(elapsed_ns(t1), std::memory_order_relaxed);
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ok) {
                reader_failed_ = true;
                cv_.notify_all();
                std::fprintf(stderr, "[HybridStreamer] Reader loi doc layer %u.\n", layer);
                return;
            }
            ready_.push_back(ReadyItem{buf, layer});
        }
        nvme_reads_.fetch_add(1ULL, std::memory_order_relaxed);
        nvme_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
        cv_.notify_all();
        ++seq;
    }
}

bool HybridTieredStreamer::pop_ready(uint32_t expected_layer, StagingLease& out) {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait(lk, [this]() {
        return prefetch_stop_ || reader_failed_ || !ready_.empty();
    });
    if (prefetch_stop_ || reader_failed_ || ready_.empty()) {
        return false;
    }

    const ReadyItem it = ready_.front();
    ready_.pop_front();
    if (it.layer != expected_layer) {
        std::fprintf(stderr, "[HybridStreamer] Sai thu tu prefetch: can layer %u, reader tra layer %u.\n",
                     expected_layer, it.layer);
        reader_failed_ = true;
        cv_.notify_all();
        return false;
    }

    out.ptr   = staging_[it.buf];
    out.buf   = it.buf;
    out.layer = it.layer;
    out.bytes = sizes_[it.layer];
    return true;
}

void HybridTieredStreamer::release_staging(uint32_t buf) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (buf < staging_.size()) {
            free_bufs_.push_back(buf);
        }
    }
    cv_.notify_all();
}

bool HybridTieredStreamer::read_nvme_overlapped(uint64_t file_offset, void* dst, size_t bytes) {
    HANDLE hf = static_cast<HANDLE>(h_file_);
    if (hf == INVALID_HANDLE_VALUE || hf == nullptr) {
        return false;
    }

    uint8_t* out_ptr = static_cast<uint8_t*>(dst);
    std::array<OVERLAPPED, kIoQueueDepth> ovs{};
    std::array<DWORD, kIoQueueDepth>      expected{};
    std::array<bool, kIoQueueDepth>       in_flight{};

    size_t submitted = 0;
    size_t completed = 0;
    size_t next_slot = 0;
    size_t wait_slot = 0;
    size_t active    = 0;

    auto cancel_and_drain = [&]() {
        if (active > 0) {
            CancelIo(hf);
            for (size_t i = 0; i < kIoQueueDepth; ++i) {
                if (in_flight[i]) {
                    DWORD dummy = 0;
                    GetOverlappedResult(hf, &ovs[i], &dummy, TRUE);
                    in_flight[i] = false;
                }
            }
            active = 0;
        }
    };

    while (completed < bytes) {
        while (active < kIoQueueDepth && submitted < bytes) {
            const size_t   slot  = next_slot;
            next_slot            = (next_slot + 1ULL) % kIoQueueDepth;
            const DWORD    chunk = static_cast<DWORD>(std::min<size_t>(kIoChunkBytes, bytes - submitted));
            const uint64_t off   = file_offset + submitted;

            OVERLAPPED& ov = ovs[slot];
            std::memset(&ov, 0, sizeof(ov));
            ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            ov.hEvent     = static_cast<HANDLE>(io_events_[slot]);
            ResetEvent(ov.hEvent);

            DWORD got = 0;
            const BOOL ok = ReadFile(hf, out_ptr + submitted, chunk, &got, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    cancel_and_drain();
                    return false;
                }
            }
            expected[slot]  = chunk;
            in_flight[slot] = true;
            submitted += chunk;
            ++active;
        }

        const size_t slot = wait_slot;
        wait_slot         = (wait_slot + 1ULL) % kIoQueueDepth;
        DWORD transferred = 0;
        if (!GetOverlappedResult(hf, &ovs[slot], &transferred, TRUE) || transferred != expected[slot]) {
            in_flight[slot] = false;
            --active;
            cancel_and_drain();
            return false;
        }
        in_flight[slot] = false;
        --active;
        completed += transferred;
    }

    return true;
}

} // namespace vortex::io
