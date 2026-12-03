#include "memory/vram_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace vortex::memory {

namespace {

using Clock = std::chrono::steady_clock;

inline double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline uint64_t ns_since(Clock::time_point t0) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
}

inline size_t align_up_64k(size_t bytes) {
    constexpr size_t kAlign = VramRingPipeline::kSlotAlignBytes;
    return (bytes + (kAlign - 1ULL)) & ~(kAlign - 1ULL);
}

struct ReleaseCtx {
    io::HybridTieredStreamer* streamer;
    uint32_t                  buf;
};

// Chay tren thread noi bo cua CUDA sau khi H2D tu buffer staging hoan tat.
// Khong duoc goi CUDA API o day: release_staging chi khoa mutex va notify.
void CUDART_CB on_h2d_done(void* user) {
    auto* ctx = static_cast<ReleaseCtx*>(user);
    ctx->streamer->release_staging(ctx->buf);
    delete ctx;
}

} // namespace

VramRingPipeline::VramRingPipeline()
    : streamer_(nullptr),
      initialized_(false),
      slot_bytes_(0),
      num_layers_(0),
      streamed_per_cycle_(0),
      num_vram_pinned_(0),
      num_ram_layers_(0),
      num_nvme_layers_(0),
      vram_slots_{},
      transfer_stream_(nullptr),
      compute_stream_(nullptr),
      ev_vram_ready_{},
      ev_vram_free_{},
      ev_pass_begin_(nullptr),
      ev_pass_end_(nullptr),
      h2d_queued_step_(-1),
      cmp_done_k_(-1),
      stop_worker_(false),
      worker_failed_(false),
      next_step_to_run_(0),
      pass_counter_(0),
      worker_wait_ns_(0) {}

VramRingPipeline::~VramRingPipeline() {
    shutdown();
}

bool VramRingPipeline::init(io::HybridTieredStreamer* streamer, size_t max_layer_bytes,
                            const VramRingConfig& cfg) {
    shutdown();
    if (streamer == nullptr || streamer->get_num_layers() == 0U) {
        std::fprintf(stderr, "[VramRingPipeline] Streamer khong hop le!\n");
        return false;
    }

    streamer_   = streamer;
    cfg_        = cfg;
    num_layers_ = streamer->get_num_layers();
    const uint32_t n = num_layers_;

    size_t required = max_layer_bytes;
    for (uint32_t l = 0; l < n; ++l) {
        required = std::max(required, streamer->get_layer_size(l));
    }
    if (required == 0ULL) {
        required = kStagingSlotBytes;
    }
    slot_bytes_ = align_up_64k(required);

    is_ram_.assign(n, 0);
    is_vram_pinned_.assign(n, 0);
    vram_pinned_ptr_.assign(n, nullptr);
    stream_prefix_.assign(n, 0);

    num_ram_layers_ = 0;
    for (uint32_t l = 0; l < n; ++l) {
        if (streamer->is_ram_resident(l)) {
            is_ram_[l] = 1;
            ++num_ram_layers_;
        }
    }

    // 1) 3 ring slot tren VRAM
    for (uint32_t k = 0; k < kNumVramSlots; ++k) {
        if (cudaMalloc(&vram_slots_[k], slot_bytes_) != cudaSuccess) {
            std::fprintf(stderr, "[VramRingPipeline] cudaMalloc ring slot %u (%zu B) that bai!\n",
                         k, slot_bytes_);
            shutdown();
            return false;
        }
    }

    // 2) Ghim tinh cac layer NVMe o cuoi chu ky, dua tren VRAM trong sau khi tru du phong.
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        free_b = 0;
    }
    size_t budget = (free_b > cfg.vram_reserve_bytes) ? (free_b - cfg.vram_reserve_bytes) : 0ULL;

    std::vector<uint32_t> pin_list;
    for (int64_t l = static_cast<int64_t>(n) - 1;
         l >= 0 && pin_list.size() < cfg.max_vram_pinned; --l) {
        const uint32_t ul = static_cast<uint32_t>(l);
        if (is_ram_[ul]) continue;  // Chi ghim layer nam tren NVMe
        const size_t sz = streamer->get_layer_size(ul);
        if (sz == 0ULL || sz > budget) break;
        budget -= sz;
        pin_list.push_back(ul);
    }

    if (!pin_list.empty()) {
        void* tmp = nullptr;
        if (cudaHostAlloc(&tmp, slot_bytes_, cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[VramRingPipeline] cudaHostAlloc buffer tam that bai.\n");
            shutdown();
            return false;
        }
        bool ok = true;
        for (uint32_t l : pin_list) {
            const size_t sz = streamer->get_layer_size(l);
            void* d = nullptr;
            if (cudaMalloc(&d, sz) != cudaSuccess) { ok = false; break; }
            vram_pinned_ptr_[l] = d;
            is_vram_pinned_[l]  = 1;
            if (!streamer->read_layer_sync(l, tmp) ||
                cudaMemcpy(d, tmp, sz, cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        cudaFreeHost(tmp);
        if (!ok) {
            std::fprintf(stderr, "[VramRingPipeline] Ghim layer vao VRAM that bai.\n");
            shutdown();
            return false;
        }
    }
    num_vram_pinned_ = static_cast<uint32_t>(pin_list.size());

    // 3) Chi so streamed: layer khong ghim VRAM deu di qua ring 3 slot.
    uint32_t acc = 0;
    num_nvme_layers_ = 0;
    for (uint32_t l = 0; l < n; ++l) {
        stream_prefix_[l] = acc;
        if (!is_vram_pinned_[l]) ++acc;
        if (!is_ram_[l] && !is_vram_pinned_[l]) ++num_nvme_layers_;
    }
    streamed_per_cycle_ = acc;

    // 4) Reader NVMe chay lien tuc tu day (bo qua layer da ghim VRAM).
    if (!streamer->start_prefetch(is_vram_pinned_)) {
        std::fprintf(stderr, "[VramRingPipeline] Khong khoi dong duoc NVMe prefetch.\n");
        shutdown();
        return false;
    }

    // 5) Stream va event.
    if (cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&compute_stream_,  cudaStreamNonBlocking) != cudaSuccess) {
        shutdown();
        return false;
    }
    for (auto& ev : ev_vram_ready_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { shutdown(); return false; }
    }
    for (auto& ev : ev_vram_free_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { shutdown(); return false; }
    }
    if (cudaEventCreate(&ev_pass_begin_) != cudaSuccess ||
        cudaEventCreate(&ev_pass_end_)   != cudaSuccess) {
        shutdown();
        return false;
    }

    h2d_queued_step_  = -1;
    cmp_done_k_       = -1;
    stop_worker_      = false;
    worker_failed_    = false;
    next_step_to_run_ = 0;
    pass_counter_     = 0;
    worker_wait_ns_.store(0ULL, std::memory_order_relaxed);
    initialized_      = true;

    worker_thread_ = std::thread(&VramRingPipeline::worker_loop, this);

    std::printf("[VramRing] Slot %.0f MiB x%u | VRAM ghim: %u layer | Layer RAM/NVMe: %u/%u | Staging: %zu MiB\n",
                static_cast<double>(slot_bytes_) / 1048576.0, kNumVramSlots,
                num_vram_pinned_, num_ram_layers_, num_nvme_layers_,
                streamer->get_staging_bytes() / 1048576ULL);
    return true;
}

void VramRingPipeline::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_worker_ = true;
    }
    cv_.notify_all();
    if (streamer_ != nullptr) {
        streamer_->stop_prefetch();  // Mo khoa pop_ready neu worker dang cho NVMe
    }
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }

    // Cho het H2D va callback release staging truoc khi giai phong.
    if (transfer_stream_ != nullptr) cudaStreamSynchronize(transfer_stream_);
    if (compute_stream_  != nullptr) cudaStreamSynchronize(compute_stream_);

    for (auto& ev : ev_vram_free_)  { if (ev) { cudaEventDestroy(ev); ev = nullptr; } }
    for (auto& ev : ev_vram_ready_) { if (ev) { cudaEventDestroy(ev); ev = nullptr; } }
    if (ev_pass_begin_) { cudaEventDestroy(ev_pass_begin_); ev_pass_begin_ = nullptr; }
    if (ev_pass_end_)   { cudaEventDestroy(ev_pass_end_);   ev_pass_end_   = nullptr; }
    if (transfer_stream_) { cudaStreamDestroy(transfer_stream_); transfer_stream_ = nullptr; }
    if (compute_stream_)  { cudaStreamDestroy(compute_stream_);  compute_stream_  = nullptr; }

    for (auto& p : vram_slots_) {
        if (p) { cudaFree(p); p = nullptr; }
    }
    for (auto& p : vram_pinned_ptr_) {
        if (p) { cudaFree(p); p = nullptr; }
    }

    streamer_           = nullptr;
    slot_bytes_         = 0;
    num_layers_         = 0;
    streamed_per_cycle_ = 0;
    num_vram_pinned_    = 0;
    num_ram_layers_     = 0;
    num_nvme_layers_    = 0;
    initialized_        = false;
    stop_worker_        = false;
    worker_failed_      = false;
    h2d_queued_step_    = -1;
    cmp_done_k_         = -1;
    next_step_to_run_   = 0;
}

uint64_t VramRingPipeline::streamed_index(uint64_t step) const {
    const uint64_t cycle = step / num_layers_;
    const uint32_t l     = static_cast<uint32_t>(step % num_layers_);
    return cycle * streamed_per_cycle_ + stream_prefix_[l];
}

// Worker: H2D theo thu tu step. Layer ghim VRAM chi danh dau da san sang.
// Layer RAM: H2D truc tiep tu pinned RAM. Layer NVMe: lay buffer staging do reader nap san.
void VramRingPipeline::worker_loop() {
    const uint32_t n = num_layers_;
    const auto fail = [this]() {
        std::lock_guard<std::mutex> lk(mtx_);
        worker_failed_ = true;
        cv_.notify_all();
    };

    for (uint64_t step = 0;; ++step) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stop_worker_) return;
        }

        const uint32_t layer = static_cast<uint32_t>(step % n);
        if (is_vram_pinned_[layer]) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                h2d_queued_step_ = static_cast<int64_t>(step);
            }
            cv_.notify_all();
            continue;
        }

        const uint64_t k = streamed_index(step);
        const size_t layer_size = streamer_->get_layer_size(layer);
        if (layer_size == 0ULL || layer_size > slot_bytes_) {
            fail();
            return;
        }

        // Cho slot VRAM cu (k - kNumVramSlots) da duoc compute xong.
        if (k >= kNumVramSlots) {
            const int64_t need = static_cast<int64_t>(k - kNumVramSlots);
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this, need]() {
                    return stop_worker_ || worker_failed_ || cmp_done_k_ >= need;
                });
                if (stop_worker_ || worker_failed_) return;
            }
            if (cudaStreamWaitEvent(transfer_stream_, ev_vram_free_[need % kEventRing], 0) != cudaSuccess) {
                fail();
                return;
            }
        }

        const bool on_ram = is_ram_[layer] != 0U;
        const void* src   = nullptr;
        io::StagingLease lease{};
        if (on_ram) {
            src = streamer_->ram_layer_ptr(layer);
        } else {
            const auto t0 = Clock::now();
            const bool ok = streamer_->pop_ready(layer, lease);
            worker_wait_ns_.fetch_add(ns_since(t0), std::memory_order_relaxed);
            if (!ok) {
                fail();
                return;
            }
            src = lease.ptr;
        }

        const uint32_t vslot = static_cast<uint32_t>(k % kNumVramSlots);
        const uint32_t rdy   = static_cast<uint32_t>(k % kEventRing);
        if (src == nullptr ||
            cudaMemcpyAsync(vram_slots_[vslot], src, layer_size, cudaMemcpyHostToDevice,
                            transfer_stream_) != cudaSuccess ||
            cudaEventRecord(ev_vram_ready_[rdy], transfer_stream_) != cudaSuccess) {
            fail();
            return;
        }

        // Tra buffer staging ve pool khi H2D xong (callback, khong polling, khong deadlock).
        if (!on_ram) {
            auto* ctx = new ReleaseCtx{streamer_, lease.buf};
            if (cudaLaunchHostFunc(transfer_stream_, on_h2d_done, ctx) != cudaSuccess) {
                delete ctx;
                fail();
                return;
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            h2d_queued_step_ = static_cast<int64_t>(step);
        }
        cv_.notify_all();
    }
}

bool VramRingPipeline::run_pass(const ComputeCallback& cb, uint32_t /*prefetch_next_layers*/) {
    if (!initialized_ || !cb) {
        return false;
    }

    const uint32_t n     = num_layers_;
    const uint64_t start = next_step_to_run_;
    const bool want_stats = cfg_.print_stats;

    const io::IoCounters io0 = streamer_->io_counters();
    const uint64_t starve0   = worker_wait_ns_.load(std::memory_order_relaxed);
    const auto     t_wall0   = Clock::now();
    cudaEventRecord(ev_pass_begin_, compute_stream_);
    double io_wait_s = 0.0;

    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t step = start + i;
        {
            const auto t0 = Clock::now();
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this, step]() {
                return worker_failed_ || h2d_queued_step_ >= static_cast<int64_t>(step);
            });
            io_wait_s += secs_since(t0);
            if (worker_failed_) {
                return false;
            }
        }

        const size_t layer_size = streamer_->get_layer_size(i);

        if (is_vram_pinned_[i]) {
            cb(vram_pinned_ptr_[i], i, layer_size, step, compute_stream_);
            continue;
        }

        const uint64_t k    = streamed_index(step);
        const uint32_t vslot = static_cast<uint32_t>(k % kNumVramSlots);
        const uint32_t ev    = static_cast<uint32_t>(k % kEventRing);

        if (cudaStreamWaitEvent(compute_stream_, ev_vram_ready_[ev], 0) != cudaSuccess) {
            return false;
        }
        cb(vram_slots_[vslot], i, layer_size, step, compute_stream_);
        if (cudaEventRecord(ev_vram_free_[ev], compute_stream_) != cudaSuccess) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cmp_done_k_ = static_cast<int64_t>(k);
        }
        cv_.notify_all();
    }

    next_step_to_run_ = start + n;

    // Thong ke: chi dong bo GPU khi bat print_stats (debug). Production khong bi cham them.
    cudaEventRecord(ev_pass_end_, compute_stream_);
    double gpu_s = 0.0;
    if (want_stats) {
        cudaEventSynchronize(ev_pass_end_);
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev_pass_begin_, ev_pass_end_) == cudaSuccess) {
            gpu_s = static_cast<double>(ms) / 1000.0;
        }

        const io::IoCounters io1 = streamer_->io_counters();
        const uint64_t starve1   = worker_wait_ns_.load(std::memory_order_relaxed);

        PassStats s;
        s.pass_index       = ++pass_counter_;
        s.wall_s           = secs_since(t_wall0);
        s.io_wait_s        = io_wait_s;
        s.gpu_s            = gpu_s;
        s.nvme_busy_s      = static_cast<double>(io1.nvme_busy_ns - io0.nvme_busy_ns) * 1e-9;
        s.worker_starve_s  = static_cast<double>(starve1 - starve0) * 1e-9;
        s.reader_blocked_s = static_cast<double>(io1.reader_blocked_ns - io0.reader_blocked_ns) * 1e-9;
        s.ram_layers       = num_ram_layers_;
        s.nvme_layers      = num_nvme_layers_;
        s.vram_layers      = num_vram_pinned_;
        last_stats_        = s;

        const double pct = (s.wall_s > 0.0) ? 100.0 * s.nvme_busy_s / s.wall_s : 0.0;
        std::printf("[PASS %llu] IO Wait: %.2fs | H2D+GPU: %.2fs | wall: %.2fs | "
                    "NVMe busy: %.2fs (%.0f%%) | worker starve: %.2fs | reader blocked: %.2fs | "
                    "RAM/NVMe/VRAM: %u/%u/%u\n",
                    static_cast<unsigned long long>(s.pass_index),
                    s.io_wait_s, s.gpu_s, s.wall_s,
                    s.nvme_busy_s, pct, s.worker_starve_s, s.reader_blocked_s,
                    s.ram_layers, s.nvme_layers, s.vram_layers);
    } else {
        ++pass_counter_;
    }
    return true;
}

} // namespace vortex::memory

