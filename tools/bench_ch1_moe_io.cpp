#include "io/gguf_split_loader.hpp"
#include "io/moe_nvme_streamer.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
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

struct PinnedBouncePool {
    void*    raw_ptr    = nullptr;
    uint32_t num_slots  = 0U;
    size_t   slot_bytes = 0ULL;
    size_t   total_bytes = 0ULL;

    bool allocate(uint32_t slots, size_t per_slot_bytes) {
        free_all();
        slot_bytes  = static_cast<size_t>(vortex::moe::align_up_u64(per_slot_bytes, vortex::moe::kSectorBytes));
        num_slots   = slots;
        total_bytes = static_cast<size_t>(slots) * slot_bytes;

        const cudaError_t err = cudaHostAlloc(&raw_ptr, total_bytes, cudaHostAllocDefault);
        if (err != cudaSuccess || raw_ptr == nullptr) {
            std::cerr << "[FAIL] cudaHostAlloc (" << (static_cast<double>(total_bytes) / kMiB)
                      << " MiB) that bai: " << cudaGetErrorString(err) << "\n";
            raw_ptr = nullptr;
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(raw_ptr) & (vortex::moe::kSectorBytes - 1ULL)) != 0ULL) {
            std::cerr << "[FAIL] Pinned memory khong can chinh 4096 B.\n";
            free_all();
            return false;
        }
        return true;
    }

    uint8_t* slot_ptr(uint32_t idx) const noexcept {
        return static_cast<uint8_t*>(raw_ptr) + static_cast<size_t>(idx) * slot_bytes;
    }

    void free_all() noexcept {
        if (raw_ptr != nullptr) {
            cudaFreeHost(raw_ptr);
            raw_ptr = nullptr;
        }
        num_slots   = 0U;
        slot_bytes  = 0ULL;
        total_bytes = 0ULL;
    }

    ~PinnedBouncePool() { free_all(); }
};

bool read_file_ref(const std::string& path, uint64_t offset, size_t bytes, std::vector<uint8_t>& out) {
    out.resize(bytes);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs.good()) return false;
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return static_cast<size_t>(ifs.gcount()) == bytes;
}

uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool verify_sync_reads(
    const vortex::moe::MoeModelIndex& index,
    vortex::moe::MoeNvmeStreamer&     streamer
) {
    std::cout << "\n[TEST 1] Doi chieu byte-chinh-xac read_span_sync() (token_embd & unaligned slice)...\n";

    const uint64_t row_bytes = vortex::moe::moe_quant_row_bytes(
        index.token_embd.quant_type, index.token_embd.ne[0]
    );
    const std::vector<uint64_t> test_tokens = {
        0ULL,
        1ULL,
        static_cast<uint64_t>(index.config.vocab_size / 2U),
        static_cast<uint64_t>(index.config.vocab_size - 1U)
    };

    std::vector<uint8_t> got_buf;
    std::vector<uint8_t> ref_buf;

    for (uint64_t tok : test_tokens) {
        const uint64_t rel_off = tok * row_bytes;
        got_buf.assign(static_cast<size_t>(row_bytes), 0xCC);
        if (!streamer.read_span_sync(index.token_embd, rel_off, static_cast<size_t>(row_bytes), got_buf.data())) {
            std::cerr << "[FAIL] read_span_sync token_embd[" << tok << "]: " << streamer.last_error() << "\n";
            return false;
        }
        const auto& shard = index.shards[index.token_embd.shard_id];
        if (!read_file_ref(shard.file_path, index.token_embd.data_offset + rel_off, static_cast<size_t>(row_bytes), ref_buf)) {
            std::cerr << "[FAIL] Doc ifstream tham chieu token_embd[" << tok << "] that bai.\n";
            return false;
        }
        if (std::memcmp(got_buf.data(), ref_buf.data(), static_cast<size_t>(row_bytes)) != 0) {
            std::cerr << "[FAIL] Sai lech byte tai token_embd[" << tok << "]!\n";
            return false;
        }
    }

    // Kiem tra them 1 doan le offset (> 1 MiB de kich hoat multi-chunk scratch) tren layer 0 attn_q
    const auto& wq = index.layers[0].attn_q;
    const uint64_t odd_rel_off = 137ULL;
    const size_t   test_len    = static_cast<size_t>(std::min<uint64_t>(1500000ULL, wq.total_bytes - odd_rel_off));
    got_buf.assign(test_len, 0xAA);
    if (!streamer.read_span_sync(wq, odd_rel_off, test_len, got_buf.data())) {
        std::cerr << "[FAIL] read_span_sync blk.0.attn_q: " << streamer.last_error() << "\n";
        return false;
    }
    if (!read_file_ref(index.shards[wq.shard_id].file_path, wq.data_offset + odd_rel_off, test_len, ref_buf)) {
        std::cerr << "[FAIL] Doc ifstream tham chieu blk.0.attn_q that bai.\n";
        return false;
    }
    if (std::memcmp(got_buf.data(), ref_buf.data(), test_len) != 0) {
        std::cerr << "[FAIL] Sai lech byte tai blk.0.attn_q (multi-chunk unaligned)!\n";
        return false;
    }

    std::cout << "  [PASS] read_span_sync khop 100% (4 dong token_embd + " << test_len
              << " B unaligned multi-chunk blk.0.attn_q).\n";
    return true;
}

bool verify_async_experts(
    const vortex::moe::MoeModelIndex& index,
    vortex::moe::MoeNvmeStreamer&     streamer,
    PinnedBouncePool&                 pool
) {
    constexpr uint32_t kNumVerifyExperts = 16U;
    std::cout << "\n[TEST 2] Doi chieu byte-chinh-xac " << kNumVerifyExperts
              << " experts ngau nhien qua DirectIO IOCP vs std::ifstream...\n";

    std::mt19937 rng(20260501U);
    std::uniform_int_distribution<uint32_t> dist_layer(0U, index.config.num_layers - 1U);
    std::uniform_int_distribution<uint32_t> dist_exp(0U, index.config.num_experts - 1U);

    // Dam bao test luon bao gom layer dau, layer giua va layer cuoi (bao phu ca 2 manh split)
    std::vector<vortex::moe::ExpertKey> keys;
    keys.reserve(kNumVerifyExperts);
    keys.push_back(vortex::moe::ExpertKey{0U, 0U});
    keys.push_back(vortex::moe::ExpertKey{
        static_cast<uint16_t>(index.config.num_layers - 1U),
        static_cast<uint16_t>(index.config.num_experts - 1U)
    });
    while (keys.size() < kNumVerifyExperts) {
        keys.push_back(vortex::moe::ExpertKey{
            static_cast<uint16_t>(dist_layer(rng)),
            static_cast<uint16_t>(dist_exp(rng))
        });
    }

    struct SubmittedMeta {
        uint32_t                        slot_idx;
        vortex::moe::ExpertKey          key;
        vortex::moe::ExpertBounceLayout layout;
    };
    std::unordered_map<uint64_t, SubmittedMeta> inflight;

    for (uint32_t i = 0U; i < kNumVerifyExperts; ++i) {
        vortex::moe::ExpertBounceLayout layout{};
        std::memset(pool.slot_ptr(i), 0xCD, pool.slot_bytes);
        const uint64_t req_id = streamer.submit_expert_async(
            keys[i], pool.slot_ptr(i), pool.slot_bytes, layout
        );
        if (req_id == 0ULL) {
            std::cerr << "[FAIL] submit_expert_async that bai o expert #" << i
                      << ": " << streamer.last_error() << "\n";
            return false;
        }
        inflight[req_id] = SubmittedMeta{i, keys[i], layout};
    }

    uint32_t verified = 0U;
    std::vector<uint8_t> ref_buf;

    while (!inflight.empty()) {
        uint64_t               done_req = 0ULL;
        vortex::moe::ExpertKey done_key{};
        if (!streamer.poll_completed(done_req, done_key, 10000U)) {
            std::cerr << "[FAIL] poll_completed that bai hoac timeout: " << streamer.last_error() << "\n";
            return false;
        }

        const auto it = inflight.find(done_req);
        if (it == inflight.end() || !(it->second.key == done_key)) {
            std::cerr << "[FAIL] request_id hoac ExpertKey tra ve khong khop!\n";
            return false;
        }

        const SubmittedMeta meta = it->second;
        inflight.erase(it);

        const auto& L = index.layers[meta.key.layer_idx];
        const uint8_t* base = pool.slot_ptr(meta.slot_idx);

        struct SliceCheck {
            const char*                      name;
            const vortex::moe::GgufTensorSpan& span;
            uint32_t                         off;
            uint32_t                         bytes;
        };
        const SliceCheck checks[3] = {
            {"gate", L.ffn_gate_exps, meta.layout.off_gate, meta.layout.bytes_gate},
            {"up",   L.ffn_up_exps,   meta.layout.off_up,   meta.layout.bytes_up},
            {"down", L.ffn_down_exps, meta.layout.off_down, meta.layout.bytes_down}
        };

        uint64_t combined_hash = 0ULL;
        for (const auto& sc : checks) {
            const uint64_t exact_off =
                sc.span.data_offset + static_cast<uint64_t>(meta.key.expert_id) * sc.span.expert_slice_bytes;
            if (!read_file_ref(index.shards[sc.span.shard_id].file_path, exact_off, sc.bytes, ref_buf)) {
                std::cerr << "[FAIL] Khong doc duoc ifstream cho L" << meta.key.layer_idx
                          << " E" << meta.key.expert_id << " (" << sc.name << ")\n";
                return false;
            }
            if (std::memcmp(base + sc.off, ref_buf.data(), sc.bytes) != 0) {
                std::cerr << "[FAIL] SAI LECH BYTE tai L" << meta.key.layer_idx
                          << " E" << meta.key.expert_id << " (" << sc.name << ")!\n";
                return false;
            }
            combined_hash ^= fnv1a_64(base + sc.off, sc.bytes);
        }

        ++verified;
        if (verified <= 4U || verified == kNumVerifyExperts) {
            std::cout << "  [OK " << std::setw(2) << verified << "/" << kNumVerifyExperts
                      << "] L" << std::setw(2) << meta.key.layer_idx
                      << " E" << std::setw(3) << meta.key.expert_id
                      << " | shard(g/u/d)=" << L.ffn_gate_exps.shard_id << "/"
                      << L.ffn_up_exps.shard_id << "/" << L.ffn_down_exps.shard_id
                      << " | hash=0x" << std::hex << std::setw(16) << std::setfill('0')
                      << combined_hash << std::dec << std::setfill(' ') << "\n";
        }
    }

    std::cout << "  [PASS] Ca " << verified << "/" << kNumVerifyExperts
              << " experts (48 slices) khop 100% tung byte.\n";
    return true;
}

std::vector<vortex::moe::ExpertKey> build_full_miss_schedule(
    const vortex::moe::Qwen3MoeConfig& cfg,
    uint32_t                           seed
) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> ids(cfg.num_experts);
    std::iota(ids.begin(), ids.end(), static_cast<uint16_t>(0U));

    std::vector<vortex::moe::ExpertKey> schedule;
    schedule.reserve(static_cast<size_t>(cfg.num_layers) * cfg.top_k_experts);

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        std::shuffle(ids.begin(), ids.end(), rng);
        std::vector<uint16_t> topk(ids.begin(), ids.begin() + cfg.top_k_experts);
        std::sort(topk.begin(), topk.end());
        for (uint16_t e : topk) {
            schedule.push_back(vortex::moe::ExpertKey{static_cast<uint16_t>(l), e});
        }
    }
    return schedule;
}

bool run_benchmark_pass(
    const char*                                title,
    const vortex::moe::MoeModelIndex&          index,
    vortex::moe::MoeNvmeStreamer&              streamer,
    PinnedBouncePool&                          pool,
    const std::vector<vortex::moe::ExpertKey>& schedule,
    bool                                       per_layer_barrier
) {
    streamer.reset_stats();

    std::vector<uint32_t> free_slots(pool.num_slots);
    std::iota(free_slots.begin(), free_slots.end(), 0U);
    std::unordered_map<uint64_t, uint32_t> req_to_slot;
    req_to_slot.reserve(pool.num_slots * 2ULL);

    const auto t0 = Clock::now();

    size_t idx = 0ULL;
    const uint32_t topk = index.config.top_k_experts;

    if (per_layer_barrier) {
        // Mo phong decode 1 token khong Lookahead: moi layer phat dong thoi 8 experts (24 sub-IO) va doi xong layer
        for (uint32_t l = 0U; l < index.config.num_layers; ++l) {
            for (uint32_t k = 0U; k < topk; ++k, ++idx) {
                const uint32_t slot = free_slots.back();
                free_slots.pop_back();

                vortex::moe::ExpertBounceLayout layout{};
                const uint64_t req_id = streamer.submit_expert_async(
                    schedule[idx], pool.slot_ptr(slot), pool.slot_bytes, layout
                );
                if (req_id == 0ULL) {
                    std::cerr << "[FAIL] Benchmark submit loi: " << streamer.last_error() << "\n";
                    return false;
                }
                req_to_slot[req_id] = slot;
            }
            while (!req_to_slot.empty()) {
                uint64_t               done_req = 0ULL;
                vortex::moe::ExpertKey done_key{};
                if (!streamer.poll_completed(done_req, done_key, 10000U)) {
                    std::cerr << "[FAIL] Benchmark poll loi: " << streamer.last_error() << "\n";
                    return false;
                }
                const auto it = req_to_slot.find(done_req);
                free_slots.push_back(it->second);
                req_to_slot.erase(it);
            }
        }
    } else {
        // Mo phong pipelining bao hoa 16 Pinned Bounce Slots (Queue Depth = 48 sub-IO)
        while (idx < schedule.size() || !req_to_slot.empty()) {
            while (idx < schedule.size() && !free_slots.empty()) {
                const uint32_t slot = free_slots.back();
                free_slots.pop_back();

                vortex::moe::ExpertBounceLayout layout{};
                const uint64_t req_id = streamer.submit_expert_async(
                    schedule[idx], pool.slot_ptr(slot), pool.slot_bytes, layout
                );
                if (req_id == 0ULL) {
                    std::cerr << "[FAIL] Benchmark submit loi: " << streamer.last_error() << "\n";
                    return false;
                }
                req_to_slot[req_id] = slot;
                ++idx;
            }

            if (!req_to_slot.empty()) {
                uint64_t               done_req = 0ULL;
                vortex::moe::ExpertKey done_key{};
                if (!streamer.poll_completed(done_req, done_key, 10000U)) {
                    std::cerr << "[FAIL] Benchmark poll loi: " << streamer.last_error() << "\n";
                    return false;
                }
                const auto it = req_to_slot.find(done_req);
                free_slots.push_back(it->second);
                req_to_slot.erase(it);
            }
        }
    }

    const auto t1 = Clock::now();
    const double elapsed_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double elapsed_sec = elapsed_ms / 1000.0;
    const auto   st          = streamer.get_stats();

    const double payload_gib = static_cast<double>(st.total_payload_bytes) / kGiB;
    const double disk_gib    = static_cast<double>(st.total_disk_bytes) / kGiB;
    const double payload_bw  = (elapsed_sec > 0.0) ? (payload_gib / elapsed_sec) : 0.0;
    const double disk_bw     = (elapsed_sec > 0.0) ? (disk_gib / elapsed_sec) : 0.0;
    const double overread_pc = (st.total_payload_bytes > 0ULL)
        ? (100.0 * static_cast<double>(st.total_disk_bytes - st.total_payload_bytes) / static_cast<double>(st.total_payload_bytes))
        : 0.0;
    const double tok_per_sec = (elapsed_sec > 0.0) ? (1.0 / elapsed_sec) : 0.0;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n[" << title << "]\n";
    std::cout << "  Experts Read      : " << st.total_experts_read
              << " (" << st.total_sub_ios << " sub-IOs)\n";
    std::cout << "  Payload / Disk    : " << (static_cast<double>(st.total_payload_bytes) / kMiB)
              << " MiB / " << (static_cast<double>(st.total_disk_bytes) / kMiB)
              << " MiB (sector over-read +" << overread_pc << "%)\n";
    std::cout << "  Latency           : " << elapsed_ms << " ms/pass | "
              << (elapsed_ms / static_cast<double>(index.config.num_layers)) << " ms/layer | "
              << (elapsed_ms / static_cast<double>(st.total_experts_read)) << " ms/expert\n";
    std::cout << "  Throughput        : " << payload_bw << " GiB/s (effective) | "
              << disk_bw << " GiB/s (raw NVMe)\n";
    std::cout << "  0%-Cache Ceiling  : " << tok_per_sec << " tok/s (pure NVMe full-miss)\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_path = (argc >= 2)
        ? std::string(argv[1])
        : std::string(R"(D:\VortexModels\Qwen3_235B)");

    std::cout << "=== Vortex-MoE Ch1 Benchmark: Direct GGUF Split & IOCP NVMe ===\n";
    std::cout << "Model Path: " << model_path << "\n\n";

    vortex::moe::MoeModelIndex index;
    std::string err;

    const auto parse_t0 = Clock::now();
    if (!vortex::moe::GgufSplitLoader::load(model_path, index, err)) {
        std::cerr << "[FAIL] GgufSplitLoader::load that bai:\n  " << err << "\n";
        return 1;
    }
    const double parse_ms = std::chrono::duration<double, std::milli>(Clock::now() - parse_t0).count();

    std::cout << vortex::moe::GgufSplitLoader::format_summary(index);
    std::cout << std::fixed << std::setprecision(2)
              << "  Header Parse Time : " << parse_ms << " ms\n";

    vortex::moe::MoeNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::cerr << "[FAIL] MoeNvmeStreamer::open that bai:\n  " << err << "\n";
        return 1;
    }

    constexpr uint32_t kNumBounceSlots = 16U;
    PinnedBouncePool pool;
    if (!pool.allocate(kNumBounceSlots, index.max_expert_bounce_bytes)) {
        return 1;
    }
    std::cout << "  Pinned Bounce Pool: " << kNumBounceSlots << " slots x "
              << (static_cast<double>(pool.slot_bytes) / kMiB) << " MiB = "
              << (static_cast<double>(pool.total_bytes) / kMiB) << " MiB (4096 B aligned)\n";

    if (!verify_sync_reads(index, streamer)) {
        return 2;
    }
    if (!verify_async_experts(index, streamer, pool)) {
        return 3;
    }

    // Tao 2 lich trinh khac seed de tranh hieu ung warm cache controller NVMe giua 2 luot do
    const auto sched_barrier  = build_full_miss_schedule(index.config, 1001U);
    const auto sched_pipeline = build_full_miss_schedule(index.config, 2002U);

    if (!run_benchmark_pass(
            "BENCH A: 1 Token Full-Miss — Per-Layer Top-8 Barrier (QD=24)",
            index, streamer, pool, sched_barrier, true)) {
        return 4;
    }

    if (!run_benchmark_pass(
            "BENCH B: 1 Token Full-Miss — Continuous 16-Slot Pipeline (QD=48)",
            index, streamer, pool, sched_pipeline, false)) {
        return 5;
    }

    streamer.close();
    std::cout << "\n[DONE] Ch1 Direct GGUF Split + IOCP NVMe hoan tat 100%.\n";
    return 0;
}
