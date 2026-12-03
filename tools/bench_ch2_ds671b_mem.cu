#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "io/deepseek_nvme_streamer.hpp"
#include "memory/deepseek_expert_cache.hpp"
#include "memory/deepseek_hot_weights.hpp"
#include "memory/deepseek_memory_planner.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <Psapi.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using vortex::deepseek::CachedExpertView;
using vortex::deepseek::DeepSeekDetailedPlan;
using vortex::deepseek::DeepSeekExpertCache;
using vortex::deepseek::DeepSeekGgufLoader;
using vortex::deepseek::DeepSeekHotWeightsStore;
using vortex::deepseek::DeepSeekMemoryPlanner;
using vortex::deepseek::DeepSeekModelIndex;
using vortex::deepseek::DeepSeekNvmeStreamer;
using vortex::deepseek::DeepSeekPlannerOptions;
using vortex::moe::ExpertBounceLayout;
using vortex::moe::ExpertKey;

double to_mib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double to_gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

struct ProcessMemSnapshot {
    uint64_t vram_total_bytes      = 0ULL;
    uint64_t vram_free_bytes       = 0ULL;
    uint64_t vram_used_bytes       = 0ULL;
    uint64_t ram_total_bytes       = 0ULL;
    uint64_t ram_avail_bytes       = 0ULL;
    uint64_t proc_working_set      = 0ULL;
    uint64_t proc_private_commit   = 0ULL;
};

ProcessMemSnapshot capture_mem_snapshot() noexcept {
    ProcessMemSnapshot snap{};
    size_t cu_free = 0ULL;
    size_t cu_tot  = 0ULL;
    if (cudaMemGetInfo(&cu_free, &cu_tot) == cudaSuccess) {
        snap.vram_total_bytes = static_cast<uint64_t>(cu_tot);
        snap.vram_free_bytes  = static_cast<uint64_t>(cu_free);
        snap.vram_used_bytes  = (cu_tot >= cu_free) ? static_cast<uint64_t>(cu_tot - cu_free) : 0ULL;
    }

    MEMORYSTATUSEX mst{};
    mst.dwLength = sizeof(mst);
    if (GlobalMemoryStatusEx(&mst)) {
        snap.ram_total_bytes = static_cast<uint64_t>(mst.ullTotalPhys);
        snap.ram_avail_bytes = static_cast<uint64_t>(mst.ullAvailPhys);
    }

    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        snap.proc_working_set    = static_cast<uint64_t>(pmc.WorkingSetSize);
        snap.proc_private_commit = static_cast<uint64_t>(pmc.PrivateUsage);
    }
    return snap;
}

// Vong dem VRAM 8 khe x 14.00 MiB (112 MiB) voi su kien dong bo tung khe
class DsExpertVramRing {
public:
    DsExpertVramRing() = default;
    ~DsExpertVramRing() { release(); }

    DsExpertVramRing(const DsExpertVramRing&) = delete;
    DsExpertVramRing& operator=(const DsExpertVramRing&) = delete;

    bool init(uint32_t num_slots, uint32_t slot_bytes, std::string& out_error) {
        release();
        num_slots_   = num_slots;
        slot_bytes_  = slot_bytes;
        total_bytes_ = static_cast<uint64_t>(num_slots) * slot_bytes;

        const cudaError_t err = cudaMalloc(&d_pool_, static_cast<size_t>(total_bytes_));
        if (err != cudaSuccess) {
            out_error = std::string("cudaMalloc DsExpertVramRing that bai: ") + cudaGetErrorString(err);
            release();
            return false;
        }

        ready_events_.resize(num_slots, nullptr);
        done_events_.resize(num_slots, nullptr);
        for (uint32_t i = 0U; i < num_slots; ++i) {
            if (cudaEventCreateWithFlags(&ready_events_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&done_events_[i],  cudaEventDisableTiming) != cudaSuccess) {
                out_error = "cudaEventCreateWithFlags that bai cho DsExpertVramRing.";
                release();
                return false;
            }
        }
        next_slot_ = 0U;
        return true;
    }

    void release() noexcept {
        for (cudaEvent_t e : ready_events_) {
            if (e != nullptr) cudaEventDestroy(e);
        }
        for (cudaEvent_t e : done_events_) {
            if (e != nullptr) cudaEventDestroy(e);
        }
        ready_events_.clear();
        done_events_.clear();
        if (d_pool_ != nullptr) {
            cudaFree(d_pool_);
            d_pool_ = nullptr;
        }
        num_slots_   = 0U;
        slot_bytes_  = 0U;
        total_bytes_ = 0ULL;
        next_slot_   = 0U;
    }

    uint32_t acquire_slot(cudaStream_t h2d_stream) noexcept {
        const uint32_t s = next_slot_;
        next_slot_       = (next_slot_ + 1U) % num_slots_;
        // Khong ghi de khe cho den khi stream_compute dung xong du lieu cu cua khe nay
        cudaStreamWaitEvent(h2d_stream, done_events_[s], 0);
        return s;
    }

    // Upload 1 lenh lien mach tu CachedExpertView (da nen 256 B aligned trong RAM Cache)
    bool upload_from_cache_async(
        uint32_t                slot_idx,
        const CachedExpertView& view,
        cudaStream_t            h2d_stream,
        cudaStream_t            compute_stream
    ) noexcept {
        if (slot_idx >= num_slots_ || !view.is_valid() || view.packed_bytes > slot_bytes_) {
            return false;
        }
        uint8_t* dst = d_pool_ + static_cast<size_t>(slot_idx) * slot_bytes_;
        if (cudaMemcpyAsync(dst, view.base_ptr, view.packed_bytes, cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess) {
            return false;
        }
        cudaEventRecord(ready_events_[slot_idx], h2d_stream);
        cudaStreamWaitEvent(compute_stream, ready_events_[slot_idx], 0);
        cudaEventRecord(done_events_[slot_idx], compute_stream);
        return true;
    }

    // Upload 3 slice truc tiep tu Pinned NVMe Bounce Slot (bo qua 4096 B sector padding)
    bool upload_from_bounce_async(
        uint32_t                  slot_idx,
        const void*               bounce_base,
        const ExpertBounceLayout& layout,
        cudaStream_t              h2d_stream,
        cudaStream_t              compute_stream,
        cudaEvent_t               bounce_release_evt
    ) noexcept {
        if (slot_idx >= num_slots_ || bounce_base == nullptr) {
            return false;
        }
        const uint32_t off_u = static_cast<uint32_t>(
            vortex::moe::align_up_u64(layout.bytes_gate, vortex::moe::kTensorAlignBytes)
        );
        const uint32_t off_d = off_u + static_cast<uint32_t>(
            vortex::moe::align_up_u64(layout.bytes_up, vortex::moe::kTensorAlignBytes)
        );
        const uint32_t packed = off_d + static_cast<uint32_t>(
            vortex::moe::align_up_u64(layout.bytes_down, vortex::moe::kTensorAlignBytes)
        );
        if (packed > slot_bytes_) {
            return false;
        }

        const auto* src = static_cast<const uint8_t*>(bounce_base);
        uint8_t*    dst = d_pool_ + static_cast<size_t>(slot_idx) * slot_bytes_;

        if (cudaMemcpyAsync(dst,         src + layout.off_gate, layout.bytes_gate, cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess ||
            cudaMemcpyAsync(dst + off_u, src + layout.off_up,   layout.bytes_up,   cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess ||
            cudaMemcpyAsync(dst + off_d, src + layout.off_down, layout.bytes_down, cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess) {
            return false;
        }
        if (bounce_release_evt != nullptr) {
            cudaEventRecord(bounce_release_evt, h2d_stream);
        }
        cudaEventRecord(ready_events_[slot_idx], h2d_stream);
        cudaStreamWaitEvent(compute_stream, ready_events_[slot_idx], 0);
        cudaEventRecord(done_events_[slot_idx], compute_stream);
        return true;
    }

    uint64_t total_bytes() const noexcept { return total_bytes_; }
    uint32_t num_slots() const noexcept { return num_slots_; }
    uint32_t slot_bytes() const noexcept { return slot_bytes_; }

private:
    uint8_t*                 d_pool_      = nullptr;
    uint32_t                 num_slots_   = 0U;
    uint32_t                 slot_bytes_  = 0U;
    uint64_t                 total_bytes_ = 0ULL;
    uint32_t                 next_slot_   = 0U;
    std::vector<cudaEvent_t> ready_events_;
    std::vector<cudaEvent_t> done_events_;
};

// Bo sinh lich dinh tuyen Zipf (s = 1.15, Top-8 khong lap lai tren 256 experts cho moi lop MoE)
class ZipfMoeRouterSim {
public:
    ZipfMoeRouterSim(uint32_t num_moe_layers, uint32_t num_experts, double s, uint32_t seed)
        : num_moe_layers_(num_moe_layers)
        , num_experts_(num_experts)
        , rng_(seed)
        , uni_(0.0, 1.0)
    {
        cdf_.resize(num_experts_);
        double sum = 0.0;
        for (uint32_t r = 0U; r < num_experts_; ++r) {
            sum += 1.0 / std::pow(static_cast<double>(r + 1U), s);
            cdf_[r] = sum;
        }
        for (double& v : cdf_) {
            v /= sum;
        }
        cdf_.back() = 1.0;

        // Moi lop MoE co 1 hoan vi thu hang rieng biet (mo phong hot experts khac nhau giua cac tang)
        layer_perms_.resize(num_moe_layers_);
        for (uint32_t l = 0U; l < num_moe_layers_; ++l) {
            layer_perms_[l].resize(num_experts_);
            std::iota(layer_perms_[l].begin(), layer_perms_[l].end(), 0U);
            std::shuffle(layer_perms_[l].begin(), layer_perms_[l].end(), rng_);
        }
    }

    void sample_topk(uint32_t moe_layer_offset, uint32_t top_k, std::vector<uint32_t>& out_ids) {
        out_ids.clear();
        out_ids.reserve(top_k);
        const auto& perm = layer_perms_[moe_layer_offset];

        while (out_ids.size() < top_k) {
            const double u = uni_(rng_);
            const auto   it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
            const uint32_t rank = static_cast<uint32_t>(
                std::min<size_t>(static_cast<size_t>(std::distance(cdf_.begin(), it)), num_experts_ - 1U)
            );
            const uint32_t eid = perm[rank];
            if (std::find(out_ids.begin(), out_ids.end(), eid) == out_ids.end()) {
                out_ids.push_back(eid);
            }
        }
        std::sort(out_ids.begin(), out_ids.end()); // Tang dan theo offset tren NVMe
    }

private:
    uint32_t                           num_moe_layers_ = 0U;
    uint32_t                           num_experts_    = 0U;
    std::mt19937                       rng_;
    std::uniform_real_distribution<double> uni_;
    std::vector<double>                cdf_;
    std::vector<std::vector<uint32_t>> layer_perms_;
};

void print_plan_comparison(const DeepSeekDetailedPlan& no_draft, const DeepSeekDetailedPlan& with_draft) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n================================================================================\n";
    std::cout << "  DOI CHIEU 2 CHE DO QUY HOACH VRAM (Draft=OFF vs Draft=ON ~1150 MiB)\n";
    std::cout << "================================================================================\n";
    std::cout << "  Hang muc                     | reserve_draft = FALSE | reserve_draft = TRUE\n";
    std::cout << "  -----------------------------+-----------------------+----------------------\n";
    std::cout << "  MoE Layers Resident (VRAM)   | "
              << std::setw(5) << no_draft.vram_resident_moe_layers << "L [L"
              << no_draft.first_vram_moe_layer << "..L" << no_draft.last_vram_moe_layer << "]      | "
              << std::setw(5) << with_draft.vram_resident_moe_layers << "L [L"
              << with_draft.first_vram_moe_layer << "..L" << with_draft.last_vram_moe_layer << "]\n";
    std::cout << "  MoE Layers Spillover (RAM)   | "
              << std::setw(18) << no_draft.ram_spillover_moe_layers << " L  | "
              << std::setw(17) << with_draft.ram_spillover_moe_layers << " L\n";
    std::cout << "  Static Hot Pool (VRAM)       | "
              << std::setw(16) << to_mib(no_draft.vram_static_hot_pool_bytes) << " MiB | "
              << std::setw(15) << to_mib(with_draft.vram_static_hot_pool_bytes) << " MiB\n";
    std::cout << "  Estimated VRAM Total         | "
              << std::setw(16) << to_mib(no_draft.plan.est_vram_used_bytes) << " MiB | "
              << std::setw(15) << to_mib(with_draft.plan.est_vram_used_bytes) << " MiB\n";
    std::cout << "  Hot Spillover (RAM Total)    | "
              << std::setw(16) << to_mib(no_draft.plan.ram_hot_spillover_bytes) << " MiB | "
              << std::setw(15) << to_mib(with_draft.plan.ram_hot_spillover_bytes) << " MiB\n";
    std::cout << "  Dual-Slab Cache (Std/Super)  | "
              << std::setw(7) << no_draft.plan.ram_std_slab_slots << " / "
              << std::setw(4) << no_draft.plan.ram_super_slab_slots << " slots   | "
              << std::setw(6) << with_draft.plan.ram_std_slab_slots << " / "
              << std::setw(4) << with_draft.plan.ram_super_slab_slots << " slots\n";
    std::cout << "================================================================================\n\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path     = "D:\\VortexModels\\DeepSeek_V3_671B";
    bool        use_draft_mode = false;
    uint32_t    warmup_steps   = 60U;
    uint32_t    steady_steps   = 60U;
    double      zipf_s         = 1.15;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--draft") {
            use_draft_mode = true;
        } else if (arg == "--steps" && i + 1 < argc) {
            steady_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--zipf" && i + 1 < argc) {
            zipf_s = std::stod(argv[++i]);
        } else if (!arg.empty() && arg[0] != '-') {
            model_path = arg;
        }
    }

    // Khoi tao CUDA context som de cudaMemGetInfo phan anh chinh xac VRAM
    cudaFree(0);
    const ProcessMemSnapshot snap_base = capture_mem_snapshot();

    std::cout << "================================================================================\n";
    std::cout << "  VORTEX-671B - CHANG 2 BENCHMARK (Hybrid VRAM/RAM + Dual-Slab + 3-Stream DMA)\n";
    std::cout << "  Model Path   : " << model_path << "\n";
    std::cout << "  Active Mode  : reserve_draft_vram = " << (use_draft_mode ? "TRUE" : "FALSE")
              << " | Trace: " << warmup_steps << " warm-up + " << steady_steps
              << " steady-state (Zipf s=" << std::fixed << std::setprecision(2) << zipf_s << ")\n";
    std::cout << "================================================================================\n\n";

    // [1/5] Nap chi muc GGUF
    DeepSeekModelIndex index{};
    std::string        err;
    if (!DeepSeekGgufLoader::load(model_path, index, err)) {
        std::cerr << "[ERROR] DeepSeekGgufLoader::load that bai: " << err << "\n";
        return 1;
    }

    // [2/5] Chay DeepSeekMemoryPlanner cho ca 2 che do de doi chieu
    DeepSeekPlannerOptions opts_no_draft{};
    opts_no_draft.reserve_draft_vram = false;
    DeepSeekDetailedPlan plan_no_draft{};
    if (!DeepSeekMemoryPlanner::build_plan(index, opts_no_draft, plan_no_draft, err)) {
        std::cerr << "[ERROR] build_plan(reserve_draft=false) that bai: " << err << "\n";
        return 1;
    }

    DeepSeekPlannerOptions opts_with_draft = opts_no_draft;
    opts_with_draft.reserve_draft_vram     = true;
    DeepSeekDetailedPlan plan_with_draft{};
    if (!DeepSeekMemoryPlanner::build_plan(index, opts_with_draft, plan_with_draft, err)) {
        std::cerr << "[ERROR] build_plan(reserve_draft=true) that bai: " << err << "\n";
        return 1;
    }

    const DeepSeekDetailedPlan& active_plan = use_draft_mode ? plan_with_draft : plan_no_draft;
    std::cout << DeepSeekMemoryPlanner::format_plan(active_plan);
    print_plan_comparison(plan_no_draft, plan_with_draft);

    // [3/5] Khoi tao thuc te Streamer + HotWeightsStore + Dual-Slab ExpertCache + ExpertVramRing
    DeepSeekNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::cerr << "[ERROR] DeepSeekNvmeStreamer::open that bai: " << err << "\n";
        return 1;
    }

    std::cout << "[1/4] Dang nap toan bo Hot Weights (MLA + Shared + Dense + F16 Routers + Norms + LM Head)...\n";
    DeepSeekHotWeightsStore hot_store;
    if (!hot_store.load_all(index, active_plan, streamer, err)) {
        std::cerr << "[ERROR] DeepSeekHotWeightsStore::load_all that bai: " << err << "\n";
        return 1;
    }

    const auto hst = hot_store.stats();
    const double load_bw_gibs = (hst.load_time_ms > 0.0)
        ? (to_gib(hst.total_disk_bytes_read) / (hst.load_time_ms / 1000.0))
        : 0.0;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  [PASS] Nap Hot Weights xong trong " << hst.load_time_ms << " ms ("
              << to_gib(hst.total_disk_bytes_read) << " GiB @ " << load_bw_gibs << " GiB/s)\n";
    std::cout << "         VRAM Routers+Norms=" << to_mib(hst.vram_routers_norms_bytes)
              << " MiB | StaticHot=" << to_mib(hst.vram_static_hot_bytes)
              << " MiB | Staging=" << to_mib(hst.vram_staging_bytes) << " MiB\n";
    std::cout << "         RAM Hot Pinned=" << to_mib(hst.ram_hot_pinned_bytes)
              << " MiB | Pageable=" << to_mib(hst.ram_hot_pageable_bytes)
              << " MiB | LMHead=" << to_mib(hst.ram_lm_head_bytes)
              << " MiB (pinned_fallbacks=" << hst.pinned_fallback_count << ")\n";

    std::cout << "\n[2/4] Dang khoi tao Dual-Slab ExpertCache + ExpertVramRing (8x14 MiB) + Pinned Bounce (16x14 MiB)...\n";
    DeepSeekExpertCache expert_cache;
    if (!expert_cache.init(index, active_plan, err)) {
        std::cerr << "[ERROR] DeepSeekExpertCache::init that bai: " << err << "\n";
        return 1;
    }

    DsExpertVramRing expert_ring;
    if (!expert_ring.init(active_plan.plan.vram_expert_ring_slots, active_plan.plan.vram_expert_ring_slot_b, err)) {
        std::cerr << "[ERROR] DsExpertVramRing::init that bai: " << err << "\n";
        return 1;
    }

    // Cap phat mo phong MLA KV Cache + Compute Scratchpad de kiem tra tran VRAM thuc te 100%
    void* d_mock_kv_cache  = nullptr;
    void* d_mock_scratch   = nullptr;
    if (cudaMalloc(&d_mock_kv_cache, static_cast<size_t>(active_plan.plan.mla_kv_cache_bytes)) != cudaSuccess ||
        cudaMalloc(&d_mock_scratch,  static_cast<size_t>(active_plan.vram_scratchpad_bytes)) != cudaSuccess) {
        std::cerr << "[ERROR] cudaMalloc mock MLA KV Cache / Scratchpad that bai!\n";
        if (d_mock_kv_cache) cudaFree(d_mock_kv_cache);
        if (d_mock_scratch)  cudaFree(d_mock_scratch);
        return 1;
    }

    const uint32_t bounce_slots      = active_plan.plan.ram_bounce_slots;
    const size_t   bounce_slot_bytes = static_cast<size_t>(active_plan.plan.ram_bounce_slot_bytes);
    void*          h_bounce_pool     = nullptr;
    if (cudaHostAlloc(&h_bounce_pool, static_cast<size_t>(bounce_slots) * bounce_slot_bytes, cudaHostAllocDefault) != cudaSuccess) {
        std::cerr << "[ERROR] cudaHostAlloc Pinned Bounce Pool that bai!\n";
        cudaFree(d_mock_kv_cache);
        cudaFree(d_mock_scratch);
        return 1;
    }

    const ProcessMemSnapshot snap_init = capture_mem_snapshot();
    const bool vram_ok = snap_init.vram_used_bytes <= (active_plan.vram_effective_ceiling_bytes + 256ULL * 1024ULL * 1024ULL);
    std::cout << "  [MEM CHECK @ INIT]\n";
    std::cout << "    VRAM Thuc Dung (cudaMemGetInfo) : " << to_mib(snap_init.vram_used_bytes)
              << " MiB / " << to_mib(snap_init.vram_total_bytes)
              << " MiB (Free: " << to_mib(snap_init.vram_free_bytes) << " MiB | Base: "
              << to_mib(snap_base.vram_used_bytes) << " MiB) -> " << (vram_ok ? "PASS" : "WARN") << "\n";
    std::cout << "    RAM He Thong Con Trong          : " << to_gib(snap_init.ram_avail_bytes)
              << " GiB / " << to_gib(snap_init.ram_total_bytes)
              << " GiB (Process WS: " << to_gib(snap_init.proc_working_set)
              << " GiB, Commit: " << to_gib(snap_init.proc_private_commit) << " GiB)\n";
    const auto cinit = expert_cache.stats();
    std::cout << "    Dual-Slab Cache Cap Phat Thuc   : Std=" << cinit.std_total_slots
              << " (Pinned=" << cinit.std_pinned_slots << ") + Super=" << cinit.super_total_slots
              << " (Pinned=" << cinit.super_pinned_slots << ") = "
              << (cinit.std_total_slots + cinit.super_total_slots) << " experts ("
              << to_mib(cinit.total_allocated_bytes) << " MiB)\n";

    // Tao 3 CUDA streams doc lap + cac su kien dong bo & do PCIe
    cudaStream_t stream_compute    = nullptr;
    cudaStream_t stream_hot_h2d    = nullptr;
    cudaStream_t stream_expert_h2d = nullptr;
    cudaStreamCreateWithFlags(&stream_compute,    cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&stream_hot_h2d,    cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&stream_expert_h2d, cudaStreamNonBlocking);

    std::array<cudaEvent_t, vortex::deepseek::kDsVramHotStagingSlots> hot_ready_evt{};
    std::array<cudaEvent_t, vortex::deepseek::kDsVramHotStagingSlots> hot_done_evt{};
    for (uint32_t s = 0U; s < vortex::deepseek::kDsVramHotStagingSlots; ++s) {
        cudaEventCreateWithFlags(&hot_ready_evt[s], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&hot_done_evt[s],  cudaEventDisableTiming);
    }

    std::vector<cudaEvent_t> bounce_h2d_done(bounce_slots, nullptr);
    for (uint32_t b = 0U; b < bounce_slots; ++b) {
        cudaEventCreateWithFlags(&bounce_h2d_done[b], cudaEventDisableTiming);
    }

    const uint32_t num_layers     = index.config.num_layers;
    const uint32_t first_moe      = index.config.leading_dense_blocks;
    const uint32_t num_moe_layers = index.config.num_moe_layers();
    const uint32_t top_k          = index.config.top_k_experts;

    std::vector<cudaEvent_t> hot_t0(num_layers, nullptr);
    std::vector<cudaEvent_t> hot_t1(num_layers, nullptr);
    for (uint32_t l = 0U; l < num_layers; ++l) {
        cudaEventCreate(&hot_t0[l]);
        cudaEventCreate(&hot_t1[l]);
    }

    // [3/4] Do bang thong PCIe co lap cua Hot Spillover (1 luot tat ca lop MoE spillover)
    double isolated_hot_ms    = 0.0;
    uint64_t isolated_hot_b   = 0ULL;
    {
        cudaEvent_t iso_start = nullptr;
        cudaEvent_t iso_stop  = nullptr;
        cudaEventCreate(&iso_start);
        cudaEventCreate(&iso_stop);
        cudaEventRecord(iso_start, stream_hot_h2d);
        uint32_t slot = 0U;
        for (uint32_t l = first_moe; l < num_layers; ++l) {
            if (!hot_store.is_layer_vram_resident(l)) {
                hot_store.stage_spillover_layer_async(l, slot, stream_hot_h2d);
                slot ^= 1U;
                isolated_hot_b += active_plan.layer_layouts[l].total_pack_bytes;
            }
        }
        cudaEventRecord(iso_stop, stream_hot_h2d);
        cudaEventSynchronize(iso_stop);
        float ms_f = 0.0f;
        cudaEventElapsedTime(&ms_f, iso_start, iso_stop);
        isolated_hot_ms = static_cast<double>(ms_f);
        cudaEventDestroy(iso_start);
        cudaEventDestroy(iso_stop);
    }
    const double isolated_pcie_gibs = (isolated_hot_ms > 0.0)
        ? (to_gib(isolated_hot_b) / (isolated_hot_ms / 1000.0))
        : 0.0;
    std::cout << "\n[3/4] Do PCIe Hot Spillover doc lap (" << active_plan.ram_spillover_moe_layers
              << " MoE layers = " << to_gib(isolated_hot_b) << " GiB): "
              << isolated_hot_ms << " ms -> " << isolated_pcie_gibs << " GiB/s\n";

    // [4/4] Mo phong 120 buoc decode (60 warm-up + 60 steady-state) Zipf s = 1.15
    ZipfMoeRouterSim router_sim(num_moe_layers, index.config.num_experts, zipf_s, 6710324U);
    std::vector<uint32_t> topk_ids;

    // Giai doan 1: 60 buoc warm-up de on dinh phan phoi TinyLFU global_freq_ va Dual-Slab residency
    for (uint32_t step = 0U; step < warmup_steps; ++step) {
        for (uint32_t l = first_moe; l < num_layers; ++l) {
            router_sim.sample_topk(l - first_moe, top_k, topk_ids);
            const auto& layer_desc = index.layers[l];
            for (uint32_t eid : topk_ids) {
                ExpertKey        key{ static_cast<uint16_t>(l), static_cast<uint16_t>(eid) };
                CachedExpertView cv{};
                if (!expert_cache.lookup(key, cv)) {
                    expert_cache.try_admit_metadata_only(
                        key,
                        layer_desc.ffn_gate_exps.expert_slice_bytes,
                        layer_desc.ffn_up_exps.expert_slice_bytes,
                        layer_desc.ffn_down_exps.expert_slice_bytes
                    );
                }
            }
        }
    }

    const auto cwarm = expert_cache.stats();
    std::cout << "\n[4/4] Hoan tat " << warmup_steps << " buoc Warm-Up Zipf (Hit% warm-up="
              << cwarm.hit_rate_pct() << "%, Std=" << cwarm.std_used_slots << "/" << cwarm.std_total_slots
              << ", Super=" << cwarm.super_used_slots << "/" << cwarm.super_total_slots << ").\n";
    std::cout << "      Bat dau " << steady_steps
              << " buoc Steady-State thuc te (3-Stream Overlap: NVMe IOCP + Hot H2D + Expert Ring H2D)...\n";

    expert_cache.reset_stats();
    streamer.reset_stats();

    struct PendingMiss {
        uint32_t           bounce_slot = 0U;
        ExpertBounceLayout layout{};
    };

    std::vector<uint32_t> free_bounce;
    free_bounce.reserve(bounce_slots);
    for (uint32_t b = bounce_slots; b > 0U; --b) {
        free_bounce.push_back(b - 1U);
    }
    std::unordered_map<uint64_t, PendingMiss> req_map;
    req_map.reserve(bounce_slots * 2ULL);

    auto* bounce_base_u8 = static_cast<uint8_t*>(h_bounce_pool);

    double   total_steady_ms        = 0.0;
    double   total_hot_dma_gpu_ms   = 0.0;
    uint64_t total_hot_dma_bytes    = 0ULL;
    uint64_t total_expert_h2d_bytes = 0ULL;
    double   total_lm_head_ms       = 0.0;
    uint64_t total_lm_head_bytes    = 0ULL;

    cudaEvent_t lm_t0 = nullptr;
    cudaEvent_t lm_t1 = nullptr;
    cudaEventCreate(&lm_t0);
    cudaEventCreate(&lm_t1);

    const auto bench_t0 = std::chrono::steady_clock::now();

    for (uint32_t step = 0U; step < steady_steps; ++step) {
        const auto step_t0 = std::chrono::steady_clock::now();

        std::vector<uint8_t> hot_timed(num_layers, 0U);
        std::vector<uint64_t> hot_layer_bytes_step(num_layers, 0ULL);

        // 1) Cac lop Dense dau (L0..L2): MLA -> Dense FFN qua 2 khe Staging
        for (uint32_t l = 0U; l < first_moe; ++l) {
            if (!hot_store.is_layer_vram_resident(l)) {
                cudaEventRecord(hot_t0[l], stream_hot_h2d);
                hot_store.stage_spillover_layer_async(l, 0U, stream_hot_h2d);
                cudaEventRecord(hot_ready_evt[0], stream_hot_h2d);
                cudaStreamWaitEvent(stream_compute, hot_ready_evt[0], 0);
                cudaEventRecord(hot_done_evt[0], stream_compute);

                cudaStreamWaitEvent(stream_hot_h2d, hot_done_evt[0], 0);
                hot_store.stage_dense_ffn_async(l, stream_hot_h2d);
                cudaEventRecord(hot_t1[l], stream_hot_h2d);
                cudaEventRecord(hot_ready_evt[0], stream_hot_h2d);
                cudaStreamWaitEvent(stream_compute, hot_ready_evt[0], 0);
                cudaEventRecord(hot_done_evt[0], stream_compute);

                hot_timed[l]            = 1U;
                hot_layer_bytes_step[l] = active_plan.layer_layouts[l].total_pack_bytes;
            }
        }

        // 2) 58 lop MoE (L3..L60): chong lap stream_hot_h2d(L+1) voi NVMe IOCP + stream_expert_h2d(L)
        int32_t  prefetched_layer = -1;
        uint32_t cur_slot         = 0U;

        for (uint32_t l = first_moe; l < num_layers; ++l) {
            const bool cur_resident = hot_store.is_layer_vram_resident(l);
            if (!cur_resident) {
                if (prefetched_layer != static_cast<int32_t>(l)) {
                    cudaStreamWaitEvent(stream_hot_h2d, hot_done_evt[cur_slot], 0);
                    cudaEventRecord(hot_t0[l], stream_hot_h2d);
                    hot_store.stage_spillover_layer_async(l, cur_slot, stream_hot_h2d);
                    cudaEventRecord(hot_t1[l], stream_hot_h2d);
                    cudaEventRecord(hot_ready_evt[cur_slot], stream_hot_h2d);
                    hot_timed[l]            = 1U;
                    hot_layer_bytes_step[l] = active_plan.layer_layouts[l].total_pack_bytes;
                }
                cudaStreamWaitEvent(stream_compute, hot_ready_evt[cur_slot], 0);
            }

            // Kich hoat DMA PCIe truoc cho lop L+1 (neu spillover) NGAY LUC NAY de chong lap voi NVMe cua lop L!
            const uint32_t next_l    = l + 1U;
            const uint32_t next_slot = cur_slot ^ 1U;
            bool           did_prefetch_next = false;
            if (next_l < num_layers && !hot_store.is_layer_vram_resident(next_l)) {
                cudaStreamWaitEvent(stream_hot_h2d, hot_done_evt[next_slot], 0);
                cudaEventRecord(hot_t0[next_l], stream_hot_h2d);
                hot_store.stage_spillover_layer_async(next_l, next_slot, stream_hot_h2d);
                cudaEventRecord(hot_t1[next_l], stream_hot_h2d);
                cudaEventRecord(hot_ready_evt[next_slot], stream_hot_h2d);
                hot_timed[next_l]            = 1U;
                hot_layer_bytes_step[next_l] = active_plan.layer_layouts[next_l].total_pack_bytes;
                prefetched_layer             = static_cast<int32_t>(next_l);
                did_prefetch_next            = true;
            }

            // Lay Top-8 experts Zipf cua lop L
            router_sim.sample_topk(l - first_moe, top_k, topk_ids);

            uint32_t misses_submitted = 0U;
            for (uint32_t eid : topk_ids) {
                ExpertKey        key{ static_cast<uint16_t>(l), static_cast<uint16_t>(eid) };
                CachedExpertView cached{};
                if (expert_cache.lookup(key, cached)) {
                    const uint32_t rslot = expert_ring.acquire_slot(stream_expert_h2d);
                    expert_ring.upload_from_cache_async(rslot, cached, stream_expert_h2d, stream_compute);
                    total_expert_h2d_bytes += cached.packed_bytes;
                } else {
                    if (free_bounce.empty()) {
                        std::cerr << "[ERROR] Het Pinned Bounce Slot trong qua trinh submit!\n";
                        return 1;
                    }
                    const uint32_t bslot = free_bounce.back();
                    free_bounce.pop_back();
                    // Dam bao lenh H2D truoc do tu khe bounce nay da xong truoc khi NVMe ghi de
                    cudaEventSynchronize(bounce_h2d_done[bslot]);

                    void*              bptr = bounce_base_u8 + static_cast<size_t>(bslot) * bounce_slot_bytes;
                    ExpertBounceLayout blay{};
                    const uint64_t     req_id = streamer.submit_expert_async(key, bptr, bounce_slot_bytes, blay);
                    if (req_id == 0ULL) {
                        std::cerr << "[ERROR] submit_expert_async loi tai L" << l << " E" << eid
                                  << ": " << streamer.last_error() << "\n";
                        return 1;
                    }
                    req_map[req_id] = PendingMiss{ bslot, blay };
                    ++misses_submitted;
                }
            }

            // Thu hoi cac experts Miss cua lop L tu IOCP -> day len ExpertVramRing -> xet duyet TinyLFU
            uint32_t misses_done = 0U;
            while (misses_done < misses_submitted) {
                uint64_t  done_req = 0ULL;
                ExpertKey done_key{};
                if (!streamer.poll_completed(done_req, done_key, 10000U)) {
                    std::cerr << "[ERROR] poll_completed loi/timeout: " << streamer.last_error() << "\n";
                    return 1;
                }
                const auto it = req_map.find(done_req);
                if (it == req_map.end()) {
                    std::cerr << "[ERROR] Khong tim thay req_id=" << done_req << "\n";
                    return 1;
                }
                const PendingMiss pm   = it->second;
                req_map.erase(it);

                const void*    bptr  = bounce_base_u8 + static_cast<size_t>(pm.bounce_slot) * bounce_slot_bytes;
                const uint32_t rslot = expert_ring.acquire_slot(stream_expert_h2d);
                expert_ring.upload_from_bounce_async(
                    rslot,
                    bptr,
                    pm.layout,
                    stream_expert_h2d,
                    stream_compute,
                    bounce_h2d_done[pm.bounce_slot]
                );
                total_expert_h2d_bytes += static_cast<uint64_t>(pm.layout.bytes_gate)
                                        + static_cast<uint64_t>(pm.layout.bytes_up)
                                        + static_cast<uint64_t>(pm.layout.bytes_down);

                // Xet duyet TinyLFU ngay tren CPU (khong chan H2D vi chi doc read-only tu bounce)
                expert_cache.try_admit_from_bounce(done_key, bptr, pm.layout);

                free_bounce.push_back(pm.bounce_slot);
                ++misses_done;
            }

            if (!cur_resident) {
                cudaEventRecord(hot_done_evt[cur_slot], stream_compute);
            }
            if (did_prefetch_next) {
                cur_slot = next_slot;
            }
        }

        // 3) Stream LM Head (724.95 MiB) theo lat 64 MiB cuoi L60 vao vung Staging
        if (!hot_store.lm_head_in_vram() && hot_store.lm_head_host_ptr() != nullptr) {
            cudaStreamWaitEvent(stream_hot_h2d, hot_done_evt[0], 0);
            cudaStreamWaitEvent(stream_hot_h2d, hot_done_evt[1], 0);
            const auto*    lm_src    = static_cast<const uint8_t*>(hot_store.lm_head_host_ptr());
            void*          lm_dst    = hot_store.staging_slot_ptr(0U);
            const uint64_t chunk_cap = std::min<uint64_t>(64ULL * 1024ULL * 1024ULL, hot_store.staging_slot_bytes());
            uint64_t       off       = 0ULL;
            const uint64_t tot       = hot_store.lm_head_bytes();

            cudaEventRecord(lm_t0, stream_hot_h2d);
            while (off < tot) {
                const size_t step_b = static_cast<size_t>(std::min<uint64_t>(chunk_cap, tot - off));
                cudaMemcpyAsync(lm_dst, lm_src + off, step_b, cudaMemcpyHostToDevice, stream_hot_h2d);
                off += step_b;
            }
            cudaEventRecord(lm_t1, stream_hot_h2d);
            cudaStreamWaitEvent(stream_compute, lm_t1, 0);
            total_lm_head_bytes += tot;
        }

        cudaStreamSynchronize(stream_compute);
        cudaStreamSynchronize(stream_hot_h2d);
        cudaStreamSynchronize(stream_expert_h2d);

        const auto   step_t1 = std::chrono::steady_clock::now();
        const double step_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        total_steady_ms     += step_ms;

        for (uint32_t l = 0U; l < num_layers; ++l) {
            if (hot_timed[l]) {
                float ms_f = 0.0f;
                if (cudaEventElapsedTime(&ms_f, hot_t0[l], hot_t1[l]) == cudaSuccess) {
                    total_hot_dma_gpu_ms += static_cast<double>(ms_f);
                }
                total_hot_dma_bytes += hot_layer_bytes_step[l];
            }
        }
        if (!hot_store.lm_head_in_vram() && hot_store.lm_head_host_ptr() != nullptr) {
            float lm_ms = 0.0f;
            if (cudaEventElapsedTime(&lm_ms, lm_t0, lm_t1) == cudaSuccess) {
                total_lm_head_ms += static_cast<double>(lm_ms);
            }
        }

        if (((step + 1U) % 10U) == 0U || (step + 1U) == steady_steps) {
            const auto cs = expert_cache.stats();
            std::cout << "      Step " << std::setw(2) << (step + 1U) << "/" << steady_steps
                      << " | last=" << std::setw(7) << step_ms << " ms"
                      << " | avg=" << std::setw(7) << (total_steady_ms / static_cast<double>(step + 1U)) << " ms/tok"
                      << " | Hit=" << std::setw(5) << cs.hit_rate_pct() << "%\n";
        }
    }

    const auto   bench_t1  = std::chrono::steady_clock::now();
    const double wall_sec  = std::chrono::duration<double>(bench_t1 - bench_t0).count();
    const ProcessMemSnapshot snap_peak = capture_mem_snapshot();

    const auto cstat  = expert_cache.stats();
    const auto iostat = streamer.get_stats();

    const double avg_ms_per_tok      = (steady_steps > 0U) ? (total_steady_ms / static_cast<double>(steady_steps)) : 0.0;
    const double avg_tok_per_s       = (avg_ms_per_tok > 0.0) ? (1000.0 / avg_ms_per_tok) : 0.0;
    const double avg_lm_ms_per_tok   = (steady_steps > 0U) ? (total_lm_head_ms / static_cast<double>(steady_steps)) : 0.0;
    const double nvme_eff_gibs       = (wall_sec > 0.0) ? (to_gib(iostat.total_payload_bytes) / wall_sec) : 0.0;
    const double nvme_raw_gibs       = (wall_sec > 0.0) ? (to_gib(iostat.total_disk_bytes) / wall_sec) : 0.0;
    const double hot_pcie_conc_gibs  = (total_hot_dma_gpu_ms > 0.0)
        ? (to_gib(total_hot_dma_bytes) / (total_hot_dma_gpu_ms / 1000.0))
        : 0.0;
    const double avg_hot_dma_per_tok = (steady_steps > 0U) ? (total_hot_dma_gpu_ms / static_cast<double>(steady_steps)) : 0.0;
    const double saved_nvme_gib      = to_gib(total_expert_h2d_bytes - iostat.total_payload_bytes);

    std::cout << "\n================================================================================\n";
    std::cout << "  BAO CAO NGHIEM THU CHANG 2 (DEEPSEEK-V3 671B - " << steady_steps << " STEADY-STATE TOKENS)\n";
    std::cout << "================================================================================\n";
    std::cout << "  [1. Dual-Slab Expert Cache (Zipf s=" << zipf_s << ", TinyLFU Frequency-Gated)]\n";
    std::cout << "    Tong Hit Rate          : " << cstat.hit_rate_pct() << "% ("
              << cstat.hits << " hits / " << cstat.lookups << " lookups)\n";
    std::cout << "    - Standard Slab (55L)  : " << cstat.std_hit_rate_pct() << "% ("
              << cstat.std_hits << " / " << (cstat.std_hits + cstat.std_misses)
              << ") | Slots: " << cstat.std_used_slots << "/" << cstat.std_total_slots << "\n";
    std::cout << "    - Super Slab    ( 3L)  : " << cstat.super_hit_rate_pct() << "% ("
              << cstat.super_hits << " / " << (cstat.super_hits + cstat.super_misses)
              << ") | Slots: " << cstat.super_used_slots << "/" << cstat.super_total_slots << "\n";
    std::cout << "    TinyLFU Telemetry      : Admits=" << cstat.admits
              << " | Rejects=" << cstat.rejects_tinylfu
              << " | Evictions=" << cstat.evictions
              << " | Aging=" << cstat.aging_cycles << "\n";
    std::cout << "    NVMe Traffic Tiet Kiem : " << saved_nvme_gib << " GiB (trong " << steady_steps << " tokens)\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "  [2. Hieu Nang 3-Stream Overlap (NVMe IOCP + Hot Spillover H2D + Expert Ring)]\n";
    std::cout << "    NVMe Payload / Disk    : " << to_gib(iostat.total_payload_bytes) << " GiB / "
              << to_gib(iostat.total_disk_bytes) << " GiB (" << iostat.total_experts_read << " experts miss)\n";
    std::cout << "    NVMe Bandwidth (Avg)   : " << nvme_eff_gibs << " GiB/s effective ("
              << nvme_raw_gibs << " GiB/s raw)\n";
    std::cout << "    PCIe Hot Spillover     : " << hot_pcie_conc_gibs << " GiB/s concurrent ("
              << isolated_pcie_gibs << " GiB/s isolated) | " << avg_hot_dma_per_tok << " ms DMA/tok (hidden!)\n";
    std::cout << "    LM Head Stream (L60)   : " << avg_lm_ms_per_tok << " ms/tok ("
              << to_mib(hot_store.lm_head_bytes()) << " MiB/tok)\n";
    std::cout << "    TONG DO TRE THUC TE    : " << avg_ms_per_tok << " ms/token  ==>  "
              << avg_tok_per_s << " tok/s (B=1)\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "  [3. Kiem Soat Bo Nho Thuc Te @ Peak Load]\n";
    std::cout << "    VRAM Thuc Dung (Peak)  : " << to_mib(snap_peak.vram_used_bytes) << " MiB / "
              << to_mib(snap_peak.vram_total_bytes) << " MiB (Free: "
              << to_mib(snap_peak.vram_free_bytes) << " MiB)\n";
    std::cout << "    RAM Trong Cho Windows  : " << to_gib(snap_peak.ram_avail_bytes) << " GiB / "
              << to_gib(snap_peak.ram_total_bytes) << " GiB (Process WS: "
              << to_gib(snap_peak.proc_working_set) << " GiB)\n";
    std::cout << "================================================================================\n";

    // Giai phong sach tai nguyen
    cudaEventDestroy(lm_t0);
    cudaEventDestroy(lm_t1);
    for (uint32_t l = 0U; l < num_layers; ++l) {
        cudaEventDestroy(hot_t0[l]);
        cudaEventDestroy(hot_t1[l]);
    }
    for (cudaEvent_t e : bounce_h2d_done) cudaEventDestroy(e);
    for (cudaEvent_t e : hot_ready_evt)   cudaEventDestroy(e);
    for (cudaEvent_t e : hot_done_evt)    cudaEventDestroy(e);

    cudaStreamDestroy(stream_compute);
    cudaStreamDestroy(stream_hot_h2d);
    cudaStreamDestroy(stream_expert_h2d);

    cudaFreeHost(h_bounce_pool);
    cudaFree(d_mock_kv_cache);
    cudaFree(d_mock_scratch);
    expert_ring.release();
    expert_cache.release();
    hot_store.release();
    streamer.close();

    return 0;
}
