#include "io/gguf_split_loader.hpp"
#include "io/moe_nvme_streamer.hpp"
#include "memory/expert_cache_manager.hpp"
#include "memory/expert_vram_ring.hpp"
#include "memory/moe_memory_planner.hpp"
#include "memory/static_hot_weights.hpp"
#include "vortex_moe_contracts.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

// Lightweight dummy touch kernel tren compute_stream:
// Cham vao dau/giua/cuoi cua 3 slice (gate, up, down) tren VRAM Ring de xac thuc du lieu
// da H2D thanh cong, bo nho hop le va ep compute_stream thuc su dong bo 2 chieu voi h2d_stream.
__global__ void touch_expert_slices_kernel(
    const uint32_t* __restrict__ d_gate,
    uint32_t                     gate_words,
    const uint32_t* __restrict__ d_up,
    uint32_t                     up_words,
    const uint32_t* __restrict__ d_down,
    uint32_t                     down_words,
    uint64_t* __restrict__       d_accum_out
) {
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;

    if (tid < 32U) {
        const uint32_t g_idx = (gate_words > 32U) ? ((gate_words - 1U) * tid / 31U) : (tid % gate_words);
        const uint32_t u_idx = (up_words   > 32U) ? ((up_words   - 1U) * tid / 31U) : (tid % up_words);
        const uint32_t d_idx = (down_words > 32U) ? ((down_words - 1U) * tid / 31U) : (tid % down_words);

        acc ^= static_cast<uint64_t>(d_gate[g_idx]);
        acc ^= static_cast<uint64_t>(d_up[u_idx]) << 17;
        acc ^= static_cast<uint64_t>(d_down[d_idx]) << 31;
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc ^= __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (tid == 0U) {
        atomicXor(reinterpret_cast<unsigned long long*>(d_accum_out), static_cast<unsigned long long>(acc));
    }
}

// Kernel cham nhanh vao Spillover Attention staging (neu reserve_draft_vram = true)
__global__ void touch_attn_staging_kernel(
    const uint32_t* __restrict__ d_attn_base,
    uint32_t                     total_words,
    uint64_t* __restrict__       d_accum_out
) {
    if (threadIdx.x == 0U && total_words > 1U) {
        const uint64_t v = static_cast<uint64_t>(d_attn_base[0])
                         ^ (static_cast<uint64_t>(d_attn_base[total_words - 1U]) << 13);
        atomicXor(reinterpret_cast<unsigned long long*>(d_accum_out), static_cast<unsigned long long>(v));
    }
}

// Quan ly 16 Pinned Bounce Slots co bao ve bang cudaEvent_t:
// Dam bao khong tai su dung bounce slot cho NVMe Read / Pageable Copy truoc khi H2D DMA doc xong!
class BounceSlotTracker {
public:
    bool init(uint32_t num_slots) {
        destroy();
        events_.assign(num_slots, nullptr);
        recorded_.assign(num_slots, false);
        for (uint32_t i = 0U; i < num_slots; ++i) {
            if (cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
            available_.push_back(i);
        }
        return true;
    }

    void destroy() noexcept {
        for (auto& ev : events_) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        events_.clear();
        recorded_.clear();
        available_.clear();
    }

    ~BounceSlotTracker() { destroy(); }

    uint32_t acquire() {
        // Uu tien lay slot da hoan tat H2D (non-blocking)
        const size_t n = available_.size();
        for (size_t i = 0; i < n; ++i) {
            const uint32_t idx = available_.front();
            available_.pop_front();
            if (!recorded_[idx] || cudaEventQuery(events_[idx]) == cudaSuccess) {
                recorded_[idx] = false;
                return idx;
            }
            available_.push_back(idx);
        }

        // Tat ca slot trong queue dang cho H2D -> cho slot cu nhat hoan tat
        const uint32_t idx = available_.front();
        available_.pop_front();
        if (recorded_[idx]) {
            cudaEventSynchronize(events_[idx]);
            recorded_[idx] = false;
        }
        return idx;
    }

    void release_after_h2d(uint32_t slot_idx, cudaStream_t h2d_stream) {
        cudaEventRecord(events_[slot_idx], h2d_stream);
        recorded_[slot_idx] = true;
        available_.push_back(slot_idx);
    }

    void release_immediate(uint32_t slot_idx) {
        recorded_[slot_idx] = false;
        available_.push_back(slot_idx);
    }

private:
    std::vector<cudaEvent_t> events_;
    std::vector<bool>        recorded_;
    std::deque<uint32_t>     available_;
};

// Bo sinh lich trinh routing Zipf(s=1.15) moi layer co tap hot experts rieng
class ZipfRouterSimulator {
public:
    ZipfRouterSimulator(uint32_t num_layers, uint32_t num_experts, double s, uint32_t seed)
        : num_experts_(num_experts), rng_(seed) {
        cdf_.resize(num_experts_);
        double sum = 0.0;
        for (uint32_t r = 0U; r < num_experts_; ++r) {
            sum += 1.0 / std::pow(static_cast<double>(r + 1U), s);
            cdf_[r] = sum;
        }
        for (double& v : cdf_) {
            v /= sum;
        }

        // Moi layer co 1 hoan vi co dinh cua [0..127] de phan bo hot experts thuc te
        perms_.resize(num_layers);
        for (uint32_t l = 0U; l < num_layers; ++l) {
            perms_[l].resize(num_experts_);
            std::iota(perms_[l].begin(), perms_[l].end(), static_cast<uint16_t>(0U));
            std::shuffle(perms_[l].begin(), perms_[l].end(), rng_);
        }
    }

    void sample_topk(uint32_t layer_idx, uint32_t topk, std::vector<uint16_t>& out_experts) {
        out_experts.clear();
        out_experts.reserve(topk);

        std::uniform_real_distribution<double> u01(0.0, 1.0);
        while (out_experts.size() < topk) {
            const double u = u01(rng_);
            const auto it  = std::lower_bound(cdf_.begin(), cdf_.end(), u);
            uint32_t rank  = static_cast<uint32_t>(std::distance(cdf_.begin(), it));
            if (rank >= num_experts_) rank = num_experts_ - 1U;

            const uint16_t eid = perms_[layer_idx][rank];
            if (std::find(out_experts.begin(), out_experts.end(), eid) == out_experts.end()) {
                out_experts.push_back(eid);
            }
        }
    }

private:
    uint32_t                           num_experts_;
    std::mt19937                       rng_;
    std::vector<double>                cdf_;
    std::vector<std::vector<uint16_t>> perms_;
};

void query_process_memory(uint64_t& out_working_set, uint64_t& out_private_bytes) noexcept {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        out_working_set   = static_cast<uint64_t>(pmc.WorkingSetSize);
        out_private_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
    } else {
        out_working_set   = 0ULL;
        out_private_bytes = 0ULL;
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path         = R"(D:\VortexModels\Qwen3_235B)";
    bool        reserve_draft_vram = false;
    uint32_t    total_steps        = 280U;
    uint32_t    warmup_steps       = 80U;
    double      zipf_s             = 1.15;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--draft-reserve") {
            reserve_draft_vram = true;
        } else if (arg == "--steps" && i + 1 < argc) {
            total_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--zipf" && i + 1 < argc) {
            zipf_s = std::stod(argv[++i]);
        } else if (!arg.empty() && arg[0] != '-') {
            model_path = arg;
        }
    }
    if (warmup_steps >= total_steps) {
        warmup_steps = total_steps / 3U;
    }

    std::cout << "=== Vortex-MoE Ch2 Benchmark: 3-Tier Memory, Static Hot Weights & Expert Cache ===\n";
    std::cout << "Model Path : " << model_path << "\n";
    std::cout << "Steps      : " << total_steps << " (warmup=" << warmup_steps
              << ", steady=" << (total_steps - warmup_steps) << ", Zipf s=" << zipf_s
              << ", active_mode=" << (reserve_draft_vram ? "DraftReserve=ON" : "DraftReserve=OFF") << ")\n\n";

    // 1. Doc GGUF Split Index
    vortex::moe::MoeModelIndex index;
    std::string err;
    if (!vortex::moe::GgufSplitLoader::load(model_path, index, err)) {
        std::cerr << "[FAIL] GgufSplitLoader::load: " << err << "\n";
        return 1;
    }

    // 2. Doi chieu ke hoach bo nho o ca 2 che do (DraftReserve = OFF vs ON)
    vortex::moe::MemoryPlanOptions opts_no_draft{};
    opts_no_draft.reserve_draft_vram = false;
    vortex::moe::MemoryPlanDetails plan_no_draft{};
    if (!vortex::moe::MemoryTierPlanner::compute_plan(index, opts_no_draft, plan_no_draft, err)) {
        std::cerr << "[FAIL] compute_plan (DraftReserve=OFF): " << err << "\n";
        return 1;
    }

    vortex::moe::MemoryPlanOptions opts_with_draft{};
    opts_with_draft.reserve_draft_vram = true;
    vortex::moe::MemoryPlanDetails plan_with_draft{};
    if (!vortex::moe::MemoryTierPlanner::compute_plan(index, opts_with_draft, plan_with_draft, err)) {
        std::cerr << "[FAIL] compute_plan (DraftReserve=ON): " << err << "\n";
        return 1;
    }

    std::cout << "--- [PLAN COMPARISON A: reserve_draft_vram = FALSE] ---\n"
              << vortex::moe::MemoryTierPlanner::format_plan(plan_no_draft, index) << "\n";
    std::cout << "--- [PLAN COMPARISON B: reserve_draft_vram = TRUE (Ch6 Qwen3-1.7B)] ---\n"
              << vortex::moe::MemoryTierPlanner::format_plan(plan_with_draft, index) << "\n";

    const auto& active_opts = reserve_draft_vram ? opts_with_draft : opts_no_draft;
    const auto& active_plan = reserve_draft_vram ? plan_with_draft : plan_no_draft;

    // 3. Mo MoeNvmeStreamer DirectIO IOCP
    vortex::moe::MoeNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::cerr << "[FAIL] MoeNvmeStreamer::open: " << err << "\n";
        return 2;
    }

    // 4. Nap that toan bo StaticHotWeightsStore (Attention + Router + Norms + output.weight)
    size_t vram_free_before = 0ULL, vram_total = 0ULL;
    cudaMemGetInfo(&vram_free_before, &vram_total);

    vortex::moe::StaticHotWeightsStore hot_store;
    const auto load_t0 = Clock::now();
    if (!hot_store.load_from_streamer(index, active_plan, streamer, err)) {
        std::cerr << "[FAIL] StaticHotWeightsStore::load_from_streamer: " << err << "\n";
        return 3;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_t0).count();
    const uint64_t hot_total_bytes = hot_store.vram_allocated_bytes() + hot_store.host_pinned_allocated_bytes();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[INIT 1] StaticHotWeightsStore loaded in " << load_ms << " ms ("
              << ((static_cast<double>(hot_total_bytes) / kGiB) / (load_ms / 1000.0)) << " GiB/s)\n"
              << "         VRAM Attn Layers = " << hot_store.vram_attn_layers() << "/" << index.config.num_layers
              << " | VRAM Alloc = " << (static_cast<double>(hot_store.vram_allocated_bytes()) / kMiB) << " MiB"
              << " | Pinned RAM = " << (static_cast<double>(hot_store.host_pinned_allocated_bytes()) / kMiB) << " MiB\n";

    // 5. Khoi tao ExpertCacheManager (Tier-1A Pinned + Tier-1B Pageable co gian dong)
    vortex::moe::ExpertCacheManager cache;
    if (!cache.init(index, active_plan, active_opts, err)) {
        std::cerr << "[FAIL] ExpertCacheManager::init: " << err << "\n";
        return 4;
    }
    std::cout << "[INIT 2] ExpertCacheManager ready:\n"
              << "         Bounce Pool   = " << cache.bounce_pool().num_slots() << " slots ("
              << (static_cast<double>(cache.bounce_pool().total_bytes()) / kMiB) << " MiB Pinned)\n"
              << "         Tier-1A Pin   = " << cache.total_pinned_slots() << " experts ("
              << (static_cast<double>(cache.pinned_cache_bytes()) / kMiB) << " MiB)\n"
              << "         Tier-1B Page  = " << cache.total_pageable_slots() << " experts ("
              << (static_cast<double>(cache.pageable_cache_bytes()) / kMiB) << " MiB, dynamic)\n";

    // 6. Khoi tao ExpertVramRing (8 slots, 2-way cudaEvent_t)
    vortex::moe::ExpertVramRing vram_ring;
    if (!vram_ring.allocate(active_plan.plan.vram_ring_slots, active_plan.plan.vram_ring_slot_bytes, err)) {
        std::cerr << "[FAIL] ExpertVramRing::allocate: " << err << "\n";
        return 5;
    }
    std::cout << "[INIT 3] ExpertVramRing ready: " << vram_ring.num_slots() << " slots x "
              << (static_cast<double>(vram_ring.slot_bytes()) / kMiB) << " MiB = "
              << (static_cast<double>(vram_ring.total_bytes()) / kMiB) << " MiB VRAM\n";

    // 7. Kiem tra nhanh co freeze_promotion truoc khi chay benchmark
    cache.set_freeze_promotion(true);
    if (!cache.is_promotion_frozen()) {
        std::cerr << "[FAIL] freeze_promotion state mismatch.\n";
        return 6;
    }
    cache.set_freeze_promotion(false);

    // 8. Tao 2 CUDA Streams (h2d_stream & compute_stream), BounceSlotTracker va device checksum
    cudaStream_t h2d_stream     = nullptr;
    cudaStream_t compute_stream = nullptr;
    uint64_t*    d_checksum     = nullptr;
    if (cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d_checksum, sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(d_checksum, 0, sizeof(uint64_t)) != cudaSuccess) {
        std::cerr << "[FAIL] Tao CUDA streams / d_checksum that bai.\n";
        return 7;
    }

    BounceSlotTracker bounce_tracker;
    if (!bounce_tracker.init(cache.bounce_pool().num_slots())) {
        std::cerr << "[FAIL] BounceSlotTracker::init that bai.\n";
        return 7;
    }

    size_t vram_free_after_init = 0ULL;
    cudaMemGetInfo(&vram_free_after_init, &vram_total);
    uint64_t proc_ws = 0ULL, proc_priv = 0ULL;
    query_process_memory(proc_ws, proc_priv);
    std::cout << "[MEM@INIT] VRAM Free=" << (static_cast<double>(vram_free_after_init) / kMiB)
              << " MiB / " << (static_cast<double>(vram_total) / kMiB)
              << " MiB (Used by engine ~"
              << (static_cast<double>(vram_free_before - vram_free_after_init) / kMiB) << " MiB)\n"
              << "           Process WorkingSet=" << (static_cast<double>(proc_ws) / kGiB)
              << " GiB | PrivateBytes=" << (static_cast<double>(proc_priv) / kGiB) << " GiB\n\n";

    // 9. Vong lap mo phong decode Zipf(s=1.15) ket hop NVMe that + Cache + H2D + Compute
    ZipfRouterSimulator router_sim(index.config.num_layers, index.config.num_experts, zipf_s, 20261202U);
    std::vector<uint16_t> topk_ids;

    struct PendingMiss {
        uint32_t                        bounce_slot;
        vortex::moe::ExpertKey          key;
        vortex::moe::ExpertBounceLayout bounce_layout;
    };
    std::unordered_map<uint64_t, PendingMiss> pending_misses;
    pending_misses.reserve(16ULL);

    struct HitItem {
        vortex::moe::ExpertKey        key;
        vortex::moe::CachedExpertView view;
    };
    std::vector<HitItem> layer_hits;
    layer_hits.reserve(index.config.top_k_experts);

    double   steady_total_ms        = 0.0;
    double   steady_h2d_only_ms     = 0.0; // Do thoi gian cac token hoat dong chu yeu tu Cache
    uint64_t steady_h2d_bytes       = 0ULL;
    uint64_t steady_spill_attn_bytes = 0ULL;
    uint32_t steady_tokens          = 0U;

    cudaEvent_t ev_step_start = nullptr;
    cudaEvent_t ev_step_end   = nullptr;
    cudaEventCreate(&ev_step_start);
    cudaEventCreate(&ev_step_end);

    std::cout << "[SIM] Dang chay " << total_steps << " buoc decode (94L x Top-8 = "
              << (static_cast<uint64_t>(total_steps) * index.config.num_layers * index.config.top_k_experts)
              << " expert dispatches)...\n";

    for (uint32_t step = 0U; step < total_steps; ++step) {
        if (step == warmup_steps) {
            // Reset thong ke de do chuan giai doan Steady-State (sau warm-up)
            cudaStreamSynchronize(h2d_stream);
            cudaStreamSynchronize(compute_stream);
            vram_ring.release_all_cache_pins(&cache);
            cache.reset_stats();
            streamer.reset_stats();
        }

        const auto step_t0 = Clock::now();
        uint64_t step_h2d_bytes = 0ULL;

        for (uint32_t l = 0U; l < index.config.num_layers; ++l) {
            // 9a. Neu layer Attention nam o Pinned RAM (che do DraftReserve=ON), stream bat dong bo len VRAM
            const auto& hot_l = hot_store.layer(l);
            if (!hot_l.attn_on_vram) {
                const void* d_attn_base = nullptr;
                if (!hot_store.stage_spill_attention_async(l, l & 1U, h2d_stream, d_attn_base)) {
                    std::cerr << "[FAIL] stage_spill_attention_async loi tai L" << l << "\n";
                    return 8;
                }
                if (step >= warmup_steps) {
                    steady_spill_attn_bytes += hot_l.attn_layout.total_bytes;
                }
                step_h2d_bytes += hot_l.attn_layout.total_bytes;

                cudaEvent_t attn_ev = nullptr;
                cudaEventCreateWithFlags(&attn_ev, cudaEventDisableTiming);
                cudaEventRecord(attn_ev, h2d_stream);
                cudaStreamWaitEvent(compute_stream, attn_ev, 0U);
                touch_attn_staging_kernel<<<1, 32, 0, compute_stream>>>(
                    static_cast<const uint32_t*>(d_attn_base),
                    hot_l.attn_layout.total_bytes / 4U,
                    d_checksum
                );
                cudaEventDestroy(attn_ev);
            }

            // 9b. Lay Top-8 experts tu Zipf Router, tach Hit vs Miss
            router_sim.sample_topk(l, index.config.top_k_experts, topk_ids);
            layer_hits.clear();
            pending_misses.clear();

            const auto& packed_layout = cache.layer_packed_layout(l);

            for (uint16_t eid : topk_ids) {
                const vortex::moe::ExpertKey key{static_cast<uint16_t>(l), eid};
                vortex::moe::CachedExpertView view{};
                if (cache.lookup_and_pin(key, view)) {
                    layer_hits.push_back(HitItem{key, view});
                } else {
                    // Phat lenh doc NVMe bat dong bo NGAY LAP TUC cho cac Miss
                    const uint32_t bslot = bounce_tracker.acquire();
                    vortex::moe::ExpertBounceLayout blayout{};
                    const uint64_t req_id = streamer.submit_expert_async(
                        key,
                        cache.bounce_pool().slot_ptr(bslot),
                        cache.bounce_pool().slot_bytes(),
                        blayout
                    );
                    if (req_id == 0ULL) {
                        std::cerr << "[FAIL] submit_expert_async that bai tai step " << step
                                  << " L" << l << " E" << eid << ": " << streamer.last_error() << "\n";
                        return 9;
                    }
                    pending_misses[req_id] = PendingMiss{bslot, key, blayout};
                }
            }

            // 9c. HIT-FIRST PIPELINE: Day H2D + Compute toan bo Hits SONG SONG voi thoi gian NVMe doc Misses
            for (const auto& hit : layer_hits) {
                const uint32_t vslot = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

                if (hit.view.tier == vortex::moe::ResidencyTier::kRamPinned) {
                    // Tier-1A Pinned Hit: 1 lenh cudaMemcpyAsync truc tiep -> VRAM (0 CPU memcpy)
                    if (!vram_ring.enqueue_packed_h2d(
                            vslot, hit.view.host_ptr, hit.view.layout, h2d_stream, hit.view.pin_handle)) {
                        std::cerr << "[FAIL] enqueue_packed_h2d (Pinned Hit) loi.\n";
                        return 10;
                    }
                } else {
                    // Tier-1B Pageable Hit: AVX2 memcpy -> Pinned Bounce (+ auto promote) -> H2D
                    const uint32_t bslot = bounce_tracker.acquire();
                    uint8_t*       bptr  = cache.bounce_pool().slot_ptr(bslot);
                    if (!cache.copy_pageable_hit_to_bounce(
                            hit.key, hit.view, bptr, cache.bounce_pool().slot_bytes())) {
                        std::cerr << "[FAIL] copy_pageable_hit_to_bounce loi.\n";
                        return 10;
                    }
                    if (!vram_ring.enqueue_packed_h2d(
                            vslot, bptr, hit.view.layout, h2d_stream, vortex::moe::kInvalidCacheHandle)) {
                        std::cerr << "[FAIL] enqueue_packed_h2d (Pageable Hit) loi.\n";
                        return 10;
                    }
                    bounce_tracker.release_after_h2d(bslot, h2d_stream);
                }

                step_h2d_bytes += hit.view.layout.total_bytes;

                vortex::moe::VramExpertSliceView sv{};
                vram_ring.wait_h2d_on_compute(vslot, compute_stream, sv);
                touch_expert_slices_kernel<<<1, 32, 0, compute_stream>>>(
                    static_cast<const uint32_t*>(sv.d_gate), hit.view.layout.bytes_gate / 4U,
                    static_cast<const uint32_t*>(sv.d_up),   hit.view.layout.bytes_up   / 4U,
                    static_cast<const uint32_t*>(sv.d_down), hit.view.layout.bytes_down / 4U,
                    d_checksum
                );
                vram_ring.mark_compute_done(vslot, compute_stream);
            }

            // 9d. MISS-ASYNC COMPLETION: Thu hoi tung expert xong tu IOCP -> H2D ngay + ghi nguoc RAM Cache
            while (!pending_misses.empty()) {
                uint64_t               done_req = 0ULL;
                vortex::moe::ExpertKey done_key{};
                if (!streamer.poll_completed(done_req, done_key, 10000U)) {
                    std::cerr << "[FAIL] poll_completed loi tai step " << step
                              << " L" << l << ": " << streamer.last_error() << "\n";
                    return 11;
                }

                const auto it = pending_misses.find(done_req);
                if (it == pending_misses.end()) {
                    std::cerr << "[FAIL] request_id khong khop trong pending_misses.\n";
                    return 11;
                }
                const PendingMiss pm = it->second;
                pending_misses.erase(it);

                const uint8_t* bptr  = cache.bounce_pool().slot_ptr(pm.bounce_slot);
                const uint32_t vslot = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

                // 1) Day 3 slice truc tiep tu NVMe Bounce -> VRAM (bo qua head_pad, 0 CPU copy tren duong gang)
                if (!vram_ring.enqueue_nvme_bounce_h2d(
                        vslot, bptr, pm.bounce_layout, packed_layout, h2d_stream)) {
                    std::cerr << "[FAIL] enqueue_nvme_bounce_h2d loi.\n";
                    return 12;
                }
                step_h2d_bytes += packed_layout.total_bytes;

                // 2) Phong dummy touch kernel tren compute_stream
                vortex::moe::VramExpertSliceView sv{};
                vram_ring.wait_h2d_on_compute(vslot, compute_stream, sv);
                touch_expert_slices_kernel<<<1, 32, 0, compute_stream>>>(
                    static_cast<const uint32_t*>(sv.d_gate), packed_layout.bytes_gate / 4U,
                    static_cast<const uint32_t*>(sv.d_up),   packed_layout.bytes_up   / 4U,
                    static_cast<const uint32_t*>(sv.d_down), packed_layout.bytes_down / 4U,
                    d_checksum
                );
                vram_ring.mark_compute_done(vslot, compute_stream);

                // 3) Ghi nen expert vao RAM Cache (chi doc bptr song song an toan voi DMA H2D!)
                cache.insert_from_nvme_bounce(pm.key, bptr, pm.bounce_layout);

                // 4) Chi cho phep tai su dung bounce slot sau khi H2D doc xong
                bounce_tracker.release_after_h2d(pm.bounce_slot, h2d_stream);
            }
        }

        // Doi GPU ket thuc buoc hien tai (mo phong dong bo logit cuoi layer 93)
        cudaStreamSynchronize(compute_stream);
        const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - step_t0).count();

        if (step >= warmup_steps) {
            steady_total_ms  += step_ms;
            steady_h2d_bytes += step_h2d_bytes;
            ++steady_tokens;
        }

        if (step == 0U || step == warmup_steps - 1U || step == warmup_steps ||
            ((step + 1U) % 50U == 0U) || step + 1U == total_steps) {
            const auto cs = cache.get_stats();
            std::cout << "  Step " << std::setw(3) << (step + 1U) << "/" << total_steps
                      << (step < warmup_steps ? " [WARMUP]" : " [STEADY]")
                      << " | " << std::setw(7) << step_ms << " ms/tok"
                      << " | Resident=" << cache.resident_count()
                      << " | Hit=" << std::setw(5) << (cs.hit_rate() * 100.0) << "%"
                      << " (Pin=" << (cs.pinned_hit_rate() * 100.0) << "%)\n";
        }
    }

    // 10. Dong bo hoan toan, kiem tra 0 loi CUDA va 0 ro ri pin
    cudaStreamSynchronize(h2d_stream);
    cudaStreamSynchronize(compute_stream);
    vram_ring.release_all_cache_pins(&cache);

    const cudaError_t last_cuda_err = cudaGetLastError();
    uint64_t h_checksum = 0ULL;
    cudaMemcpy(&h_checksum, d_checksum, sizeof(uint64_t), cudaMemcpyDeviceToHost);

    // 11. Do thong so H2D thuan (100% Pinned Cache Hit bandwidth) tren 1 pass 94L x Top-8 khong NVMe
    {
        const uint32_t sample_slots = std::min(cache.bounce_pool().num_slots(), 8U);
        const auto& l0_layout = cache.layer_packed_layout(0U);
        const auto t_h2d0 = Clock::now();
        constexpr uint32_t kH2dIters = 128U;
        for (uint32_t i = 0U; i < kH2dIters; ++i) {
            const uint32_t vslot = vram_ring.acquire_slot_for_h2d(h2d_stream, nullptr);
            vram_ring.enqueue_packed_h2d(
                vslot,
                cache.bounce_pool().slot_ptr(i % sample_slots),
                l0_layout,
                h2d_stream,
                vortex::moe::kInvalidCacheHandle
            );
            vortex::moe::VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vslot, compute_stream, sv);
            vram_ring.mark_compute_done(vslot, compute_stream);
        }
        cudaStreamSynchronize(compute_stream);
        steady_h2d_only_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_h2d0).count();
        const double h2d_gib = (static_cast<double>(kH2dIters) * static_cast<double>(l0_layout.total_bytes)) / kGiB;
        std::cout << "\n[PURE H2D RING BENCH] " << kH2dIters << " experts (" << (h2d_gib * 1024.0)
                  << " MiB) in " << steady_h2d_only_ms << " ms -> "
                  << (h2d_gib / (steady_h2d_only_ms / 1000.0)) << " GiB/s PCIe H2D\n";
    }

    // 12. Tong ket chi tiet
    size_t vram_free_end = 0ULL;
    cudaMemGetInfo(&vram_free_end, &vram_total);
    uint64_t ram_total_end = 0ULL, ram_avail_end = 0ULL;
    vortex::moe::MemoryTierPlanner::query_system_ram(ram_total_end, ram_avail_end, false);
    query_process_memory(proc_ws, proc_priv);

    const auto cs      = cache.get_stats();
    const auto io_st   = streamer.get_stats();
    const double avg_ms     = (steady_tokens > 0U) ? (steady_total_ms / static_cast<double>(steady_tokens)) : 0.0;
    const double tok_s      = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
    const double steady_sec = steady_total_ms / 1000.0;
    const double nvme_bw    = (steady_sec > 0.0) ? ((static_cast<double>(io_st.total_payload_bytes) / kGiB) / steady_sec) : 0.0;
    const double h2d_eff_bw = (steady_sec > 0.0) ? ((static_cast<double>(steady_h2d_bytes) / kGiB) / steady_sec) : 0.0;

    std::cout << "\n==================== CH2 STEADY-STATE SUMMARY (" << steady_tokens << " tokens) ====================\n";
    std::cout << "  CUDA Status        : " << cudaGetErrorString(last_cuda_err)
              << " | Kernel Checksum = 0x" << std::hex << h_checksum << std::dec << "\n";
    std::cout << "  VRAM Actual Used   : "
              << (static_cast<double>(vram_total - vram_free_end) / kMiB) << " MiB / "
              << (static_cast<double>(vram_total) / kMiB) << " MiB (Free="
              << (static_cast<double>(vram_free_end) / kMiB) << " MiB)\n";
    std::cout << "  RAM Process / OS   : WorkingSet=" << (static_cast<double>(proc_ws) / kGiB)
              << " GiB | Private=" << (static_cast<double>(proc_priv) / kGiB)
              << " GiB | OS Avail=" << (static_cast<double>(ram_avail_end) / kGiB) << " GiB\n";
    std::cout << "  Cache Lookups      : " << cs.lookups
              << " | Hits=" << (cs.hits_pinned + cs.hits_pageable) << " (" << (cs.hit_rate() * 100.0) << "%)\n";
    std::cout << "    - Tier-1A Pinned : " << cs.hits_pinned << " (" << (cs.pinned_hit_rate() * 100.0) << "%)\n";
    std::cout << "    - Tier-1B Page   : " << cs.hits_pageable << " ("
              << (cs.lookups > 0ULL ? (100.0 * static_cast<double>(cs.hits_pageable) / static_cast<double>(cs.lookups)) : 0.0)
              << "%)\n";
    std::cout << "    - NVMe Misses    : " << cs.misses << " ("
              << (cs.lookups > 0ULL ? (100.0 * static_cast<double>(cs.misses) / static_cast<double>(cs.lookups)) : 0.0)
              << "%)\n";
    std::cout << "  SLRU Dynamics      : Insertions=" << cs.insertions
              << " | Promotions(1B->1A)=" << cs.promotions
              << " | Demotions(1A->1B)=" << cs.demotions
              << " | Evictions=" << cs.evictions
              << " | SkippedAllPin=" << cs.skipped_all_pin << "\n";
    std::cout << "  Data Moved/Token   : H2D=" << (static_cast<double>(steady_h2d_bytes) / kGiB / static_cast<double>(steady_tokens))
              << " GiB/tok | NVMe Read="
              << (static_cast<double>(io_st.total_payload_bytes) / kGiB / static_cast<double>(steady_tokens))
              << " GiB/tok";
    if (steady_spill_attn_bytes > 0ULL) {
        std::cout << " (incl. Spill Attn "
                  << (static_cast<double>(steady_spill_attn_bytes) / kMiB / static_cast<double>(steady_tokens))
                  << " MiB/tok)";
    }
    std::cout << "\n";
    std::cout << "  Effective BW       : H2D=" << h2d_eff_bw << " GiB/s | NVMe=" << nvme_bw << " GiB/s\n";
    std::cout << "  Latency / Speed    : " << avg_ms << " ms/token (" << tok_s << " tok/s)\n";
    std::cout << "===================================================================================\n";

    cudaEventDestroy(ev_step_start);
    cudaEventDestroy(ev_step_end);
    bounce_tracker.destroy();
    cudaFree(d_checksum);
    cudaStreamDestroy(h2d_stream);
    cudaStreamDestroy(compute_stream);
    vram_ring.free_all();
    cache.free_all();
    hot_store.free_all();
    streamer.close();

    if (last_cuda_err != cudaSuccess || cs.skipped_all_pin > 0ULL) {
        return 13;
    }
    std::cout << "\n[DONE] Ch2 3-Tier Memory + Expert Cache + VRAM Ring hoan tat 100%.\n";
    return 0;
}
