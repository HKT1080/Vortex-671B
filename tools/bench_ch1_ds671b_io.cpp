#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "io/deepseek_nvme_streamer.hpp"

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

using vortex::deepseek::DeepSeekGgufLoader;
using vortex::deepseek::DeepSeekModelIndex;
using vortex::deepseek::DeepSeekNvmeStreamer;
using vortex::moe::ExpertBounceLayout;
using vortex::moe::ExpertKey;
using vortex::moe::GgufTensorSpan;

bool read_file_ref_ifstream(
    const std::string& path,
    uint64_t           abs_offset,
    size_t             bytes,
    std::vector<uint8_t>& out_buf,
    std::string&       out_error
) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        out_error = "std::ifstream khong mo duoc file: " + path;
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(abs_offset), std::ios::beg);
    if (!ifs) {
        out_error = "std::ifstream seekg that bai tai offset " + std::to_string(abs_offset);
        return false;
    }
    out_buf.resize(bytes);
    ifs.read(reinterpret_cast<char*>(out_buf.data()), static_cast<std::streamsize>(bytes));
    if (static_cast<size_t>(ifs.gcount()) != bytes) {
        out_error = "std::ifstream doc thieu byte (" + std::to_string(ifs.gcount()) +
                    " != " + std::to_string(bytes) + ").";
        return false;
    }
    return true;
}

bool verify_sync_span(
    const DeepSeekModelIndex& index,
    DeepSeekNvmeStreamer&     streamer,
    const char*               label,
    const GgufTensorSpan&     span,
    uint64_t                  rel_offset,
    size_t                    test_bytes
) {
    if (!span.is_valid() || rel_offset >= span.total_bytes) {
        std::cerr << "[FAIL] Span khong hop le cho test sync: " << label << "\n";
        return false;
    }
    const size_t clamped = static_cast<size_t>(
        std::min<uint64_t>(static_cast<uint64_t>(test_bytes), span.total_bytes - rel_offset)
    );

    std::vector<uint8_t> direct_buf(clamped, 0U);
    if (!streamer.read_span_sync(span, rel_offset, clamped, direct_buf.data())) {
        std::cerr << "[FAIL] read_span_sync(" << label << ") loi: " << streamer.last_error() << "\n";
        return false;
    }

    std::vector<uint8_t> ref_buf;
    std::string          err;
    if (!read_file_ref_ifstream(
            index.shards[span.shard_id].file_path,
            span.data_offset + rel_offset,
            clamped,
            ref_buf,
            err)) {
        std::cerr << "[FAIL] Doc tham chieu " << label << " loi: " << err << "\n";
        return false;
    }

    if (std::memcmp(direct_buf.data(), ref_buf.data(), clamped) != 0) {
        std::cerr << "[FAIL] Sai lech byte tai read_span_sync(" << label << ")!\n";
        return false;
    }

    std::cout << "  [PASS] read_span_sync(" << label << "): rel_off=" << rel_offset
              << ", bytes=" << std::fixed << std::setprecision(2)
              << (static_cast<double>(clamped) / (1024.0 * 1024.0)) << " MiB -> BYTE-EXACT\n";
    return true;
}

bool verify_16_random_experts(
    const DeepSeekModelIndex& index,
    DeepSeekNvmeStreamer&     streamer,
    void*                     pinned_slot,
    size_t                    slot_bytes
) {
    const uint32_t first_moe   = index.config.leading_dense_blocks;
    const uint32_t last_moe    = index.config.num_layers - 1U;
    const uint32_t num_experts = index.config.num_experts;

    if (first_moe > last_moe) {
        std::cerr << "[FAIL] Model khong co lop MoE nao de kiem chung.\n";
        return false;
    }

    std::mt19937 rng(6710324U);
    std::uniform_int_distribution<uint32_t> dist_layer(first_moe, last_moe);
    std::uniform_int_distribution<uint32_t> dist_exp(0U, num_experts - 1U);

    constexpr int kNumVerifyExperts = 16;
    std::vector<uint8_t> ref_buf;
    std::string          err;

    std::cout << "\n[2/3] Kiem chung Byte-Exact 16 Routed Experts ngau nhien (L"
              << first_moe << "..L" << last_moe << ") qua IOCP vs std::ifstream...\n";

    // Kiem tra nhanh read_span_sync voi offset le va kich thuoc > 4 MiB (vuot 1 vong scratch)
    if (!verify_sync_span(index, streamer, "L0.attn_q_b (unaligned 9 MiB)", index.layers[0].attn_q_b, 137ULL, 9ULL * 1024ULL * 1024ULL + 513ULL)) {
        return false;
    }
    if (!verify_sync_span(index, streamer, "L3.ffn_gate_shexp (unaligned 6 MiB)", index.layers[first_moe].ffn_gate_shexp, 4099ULL, 6ULL * 1024ULL * 1024ULL + 19ULL)) {
        return false;
    }

    for (int t = 0; t < kNumVerifyExperts; ++t) {
        // Dam bao test ca lop dau MoE (co the la Super-Weight) va lop cuoi MoE
        uint32_t layer_idx = dist_layer(rng);
        if (t == 0) layer_idx = first_moe;
        if (t == 1) layer_idx = last_moe;
        const uint32_t expert_id = dist_exp(rng);

        ExpertKey          key{ static_cast<uint16_t>(layer_idx), static_cast<uint16_t>(expert_id) };
        ExpertBounceLayout layout{};

        const uint64_t req_id = streamer.submit_expert_async(key, pinned_slot, slot_bytes, layout);
        if (req_id == 0ULL) {
            std::cerr << "[FAIL] submit_expert_async L" << layer_idx << " E" << expert_id
                      << " loi: " << streamer.last_error() << "\n";
            return false;
        }

        uint64_t  done_req = 0ULL;
        ExpertKey done_key{};
        if (!streamer.poll_completed(done_req, done_key, 10000U)) {
            std::cerr << "[FAIL] poll_completed L" << layer_idx << " E" << expert_id
                      << " loi: " << streamer.last_error() << "\n";
            return false;
        }
        if (done_req != req_id || !(done_key == key)) {
            std::cerr << "[FAIL] Sai khop request_id/key khi poll expert!\n";
            return false;
        }

        const auto& layer    = index.layers[layer_idx];
        const auto* base_ptr = static_cast<const uint8_t*>(pinned_slot);

        struct SliceCheck {
            const char*           name;
            const GgufTensorSpan* span;
            uint32_t              buf_off;
            uint32_t              bytes;
        };
        const SliceCheck checks[3] = {
            { "gate", &layer.ffn_gate_exps, layout.off_gate, layout.bytes_gate },
            { "up",   &layer.ffn_up_exps,   layout.off_up,   layout.bytes_up   },
            { "down", &layer.ffn_down_exps, layout.off_down, layout.bytes_down }
        };

        for (const auto& sc : checks) {
            const uint64_t exact_off = sc.span->data_offset
                + static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(sc.span->expert_slice_bytes);
            if (!read_file_ref_ifstream(
                    index.shards[sc.span->shard_id].file_path,
                    exact_off,
                    sc.bytes,
                    ref_buf,
                    err)) {
                std::cerr << "[FAIL] Doc tham chieu L" << layer_idx << " E" << expert_id
                          << " (" << sc.name << "): " << err << "\n";
                return false;
            }
            if (std::memcmp(base_ptr + sc.buf_off, ref_buf.data(), sc.bytes) != 0) {
                std::cerr << "[FAIL] SAI LECH BYTE tai L" << layer_idx << " E" << expert_id
                          << " slice=" << sc.name << "!\n";
                return false;
            }
        }
    }

    std::cout << "  [PASS] 16/16 Routed Experts (48 slices gate/up/down) KHOP BYTE 100%!\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_path = (argc > 1)
        ? std::string(argv[1])
        : std::string("D:\\VortexModels\\DeepSeek_V3_671B");

    std::cout << "================================================================================\n";
    std::cout << "  VORTEX-671B - CHANG 1 BENCHMARK (DeepSeek-V3-0324 GGUF + Win32 IOCP DirectIO)\n";
    std::cout << "  Model Path: " << model_path << "\n";
    std::cout << "================================================================================\n\n";

    std::cout << "[1/3] Dang doc metadata & lap chi muc 4 shards GGUF...\n";
    const auto t_load0 = std::chrono::steady_clock::now();

    DeepSeekModelIndex index{};
    std::string        err;
    if (!DeepSeekGgufLoader::load(model_path, index, err)) {
        std::cerr << "[ERROR] DeepSeekGgufLoader::load that bai: " << err << "\n";
        return 1;
    }

    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "  Da lap chi muc xong trong " << std::fixed << std::setprecision(1) << load_ms << " ms.\n\n";

    std::cout << DeepSeekGgufLoader::format_summary(index) << "\n";
    std::cout << DeepSeekGgufLoader::format_layer_table(index) << "\n";

    DeepSeekNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::cerr << "[ERROR] DeepSeekNvmeStreamer::open that bai: " << err << "\n";
        return 1;
    }

    const size_t bounce_slot_bytes = static_cast<size_t>(
        vortex::moe::align_up_u64(index.max_expert_bounce_bytes, vortex::moe::kSectorBytes)
    );

    // Uu tien 32 Pinned Bounce Slots (QD=32); tu dong ha xuong 16 neu RAM dang cang
    uint32_t num_bounce_slots = 32U;
    void*    pinned_pool      = nullptr;
    cudaError_t cu_err = cudaHostAlloc(
        &pinned_pool,
        static_cast<size_t>(num_bounce_slots) * bounce_slot_bytes,
        cudaHostAllocDefault
    );
    if (cu_err != cudaSuccess) {
        num_bounce_slots = 16U;
        cu_err = cudaHostAlloc(
            &pinned_pool,
            static_cast<size_t>(num_bounce_slots) * bounce_slot_bytes,
            cudaHostAllocDefault
        );
        if (cu_err != cudaSuccess) {
            std::cerr << "[ERROR] cudaHostAlloc that bai cho Pinned Bounce Pool ("
                      << cudaGetErrorString(cu_err) << ").\n";
            streamer.close();
            return 1;
        }
    }

    std::cout << "  Da cap phat " << num_bounce_slots << " Pinned Bounce Slots x "
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(bounce_slot_bytes) / (1024.0 * 1024.0))
              << " MiB = "
              << (static_cast<double>(static_cast<size_t>(num_bounce_slots) * bounce_slot_bytes) / (1024.0 * 1024.0))
              << " MiB (cudaHostAlloc).\n";

    if (!verify_16_random_experts(index, streamer, pinned_pool, bounce_slot_bytes)) {
        cudaFreeHost(pinned_pool);
        streamer.close();
        return 1;
    }

    // [3/3] Mo phong 1 token full-miss: 58 lop MoE x Top-8 = 464 experts
    const uint32_t first_moe   = index.config.leading_dense_blocks;
    const uint32_t num_layers  = index.config.num_layers;
    const uint32_t num_experts = index.config.num_experts;
    const uint32_t top_k       = index.config.top_k_experts;

    std::vector<ExpertKey> token_schedule;
    token_schedule.reserve(static_cast<size_t>(index.config.num_moe_layers()) * top_k);

    std::mt19937          rng(20260324U);
    std::vector<uint32_t> perm(num_experts);
    std::iota(perm.begin(), perm.end(), 0U);

    for (uint32_t l = first_moe; l < num_layers; ++l) {
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<uint32_t> chosen(perm.begin(), perm.begin() + top_k);
        std::sort(chosen.begin(), chosen.end()); // Sap xep tang dan theo offset tren dia
        for (uint32_t eid : chosen) {
            token_schedule.push_back(ExpertKey{ static_cast<uint16_t>(l), static_cast<uint16_t>(eid) });
        }
    }

    std::cout << "\n[3/3] Benchmark 1 Token Full-Miss (" << index.config.num_moe_layers()
              << " MoE layers x Top-" << top_k << " = " << token_schedule.size()
              << " experts, QD=" << num_bounce_slots << ")...\n";

    streamer.reset_stats();

    std::vector<uint32_t> free_slots;
    free_slots.reserve(num_bounce_slots);
    for (uint32_t s = num_bounce_slots; s > 0U; --s) {
        free_slots.push_back(s - 1U);
    }

    std::unordered_map<uint64_t, uint32_t> req_to_slot;
    req_to_slot.reserve(num_bounce_slots * 2ULL);

    auto* pool_bytes = static_cast<uint8_t*>(pinned_pool);

    size_t next_idx  = 0ULL;
    size_t completed = 0ULL;

    const auto t_bench0 = std::chrono::steady_clock::now();

    while (completed < token_schedule.size()) {
        while (next_idx < token_schedule.size() && !free_slots.empty()) {
            const uint32_t     slot_idx = free_slots.back();
            free_slots.pop_back();

            void*              slot_ptr = pool_bytes + static_cast<size_t>(slot_idx) * bounce_slot_bytes;
            ExpertBounceLayout layout{};
            const uint64_t     req_id   = streamer.submit_expert_async(
                token_schedule[next_idx],
                slot_ptr,
                bounce_slot_bytes,
                layout
            );
            if (req_id == 0ULL) {
                std::cerr << "[ERROR] submit_expert_async that bai o task " << next_idx
                          << ": " << streamer.last_error() << "\n";
                cudaFreeHost(pinned_pool);
                streamer.close();
                return 1;
            }
            req_to_slot[req_id] = slot_idx;
            ++next_idx;
        }

        uint64_t  done_req = 0ULL;
        ExpertKey done_key{};
        if (!streamer.poll_completed(done_req, done_key, 10000U)) {
            std::cerr << "[ERROR] poll_completed that bai/timeout: " << streamer.last_error() << "\n";
            cudaFreeHost(pinned_pool);
            streamer.close();
            return 1;
        }

        const auto it = req_to_slot.find(done_req);
        if (it == req_to_slot.end()) {
            std::cerr << "[ERROR] Khong tim thay slot cho request_id=" << done_req << "\n";
            cudaFreeHost(pinned_pool);
            streamer.close();
            return 1;
        }
        free_slots.push_back(it->second);
        req_to_slot.erase(it);
        ++completed;

        // Vet them cac expert da xong san trong IOCP khong chan de giu hang doi luon cang
        while (completed < token_schedule.size() &&
               streamer.poll_completed(done_req, done_key, 0U)) {
            const auto it2 = req_to_slot.find(done_req);
            if (it2 == req_to_slot.end()) {
                std::cerr << "[ERROR] Khong tim thay slot cho request_id=" << done_req << "\n";
                cudaFreeHost(pinned_pool);
                streamer.close();
                return 1;
            }
            free_slots.push_back(it2->second);
            req_to_slot.erase(it2);
            ++completed;
        }
    }

    const auto t_bench1 = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(t_bench1 - t_bench0).count();
    const double elapsed_ms  = elapsed_sec * 1000.0;

    const auto   st             = streamer.get_stats();
    const double payload_gib    = static_cast<double>(st.total_payload_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double disk_gib       = static_cast<double>(st.total_disk_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double eff_bw_gibs    = (elapsed_sec > 0.0) ? (payload_gib / elapsed_sec) : 0.0;
    const double raw_bw_gibs    = (elapsed_sec > 0.0) ? (disk_gib / elapsed_sec) : 0.0;
    const double overread_pct   = (st.total_payload_bytes > 0ULL)
        ? (100.0 * static_cast<double>(st.total_disk_bytes - st.total_payload_bytes) / static_cast<double>(st.total_payload_bytes))
        : 0.0;
    const double cold_tok_s     = (elapsed_sec > 0.0) ? (1.0 / elapsed_sec) : 0.0;
    const double warm20_tok_s   = cold_tok_s / 0.80;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n================================================================================\n";
    std::cout << "  KET QUA BENCHMARK CHANG 1 (1 TOKEN FULL-MISS - 671B UD-IQ1_M)\n";
    std::cout << "================================================================================\n";
    std::cout << "  Experts hoan tat      : " << st.total_experts_read << " (" << st.total_sub_ios << " sub-IOs)\n";
    std::cout << "  Payload thuc te       : " << payload_gib << " GiB (Disk read: " << disk_gib
              << " GiB, over-read: " << overread_pct << "%)\n";
    std::cout << "  Thoi gian 1 token     : " << elapsed_ms << " ms/token\n";
    std::cout << "  Bang thong hieu dung  : " << eff_bw_gibs << " GiB/s (Raw NVMe: " << raw_bw_gibs << " GiB/s)\n";
    std::cout << "  Toc do I/O du kien    : Cold (0% hit) = " << cold_tok_s
              << " tok/s | Warm (20% hit) = " << warm20_tok_s << " tok/s\n";
    std::cout << "================================================================================\n";

    cudaFreeHost(pinned_pool);
    streamer.close();
    return 0;
}
