// apps/vortex_671b_chat.cpp
#include "runtime/deepseek_v3_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop_requested{false};

void handle_sigint(int) noexcept {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

#ifdef _WIN32
BOOL WINAPI handle_console_ctrl(DWORD ctrl_type) noexcept {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        g_stop_requested.store(true, std::memory_order_relaxed);
        return TRUE;
    }
    return FALSE;
}
#endif

inline double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double>(t1 - t0).count();
}

std::string trim_line(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    size_t pos = 0U;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) {
        ++pos;
    }
    return (pos > 0U) ? s.substr(pos) : s;
}

template <int N>
struct PriorityTag : PriorityTag<N - 1> {};
template <>
struct PriorityTag<0> {};

// Nap DeepSeekTokenizer tuong thich nhieu chu ky ham load/init
template <typename Tok, typename IndexT>
auto load_tokenizer_impl(Tok& tok, const IndexT&, const std::string& path, std::string& err, PriorityTag<4>)
    -> decltype(static_cast<bool>(tok.load_from_gguf(path, err))) {
    return static_cast<bool>(tok.load_from_gguf(path, err));
}
template <typename Tok, typename IndexT>
auto load_tokenizer_impl(Tok& tok, const IndexT&, const std::string& path, std::string& err, PriorityTag<3>)
    -> decltype(static_cast<bool>(tok.load(path, err))) {
    return static_cast<bool>(tok.load(path, err));
}
template <typename Tok, typename IndexT>
auto load_tokenizer_impl(Tok& tok, const IndexT& index, const std::string&, std::string& err, PriorityTag<2>)
    -> decltype(static_cast<bool>(tok.load_from_index(index, err))) {
    return static_cast<bool>(tok.load_from_index(index, err));
}
template <typename Tok, typename IndexT>
auto load_tokenizer_impl(Tok& tok, const IndexT& index, const std::string&, std::string& err, PriorityTag<1>)
    -> decltype(static_cast<bool>(tok.load(index, err))) {
    return static_cast<bool>(tok.load(index, err));
}
template <typename Tok, typename IndexT>
auto load_tokenizer_impl(Tok& tok, const IndexT&, const std::string& path, std::string& err, PriorityTag<0>)
    -> decltype(static_cast<bool>(tok.init(path, err))) {
    return static_cast<bool>(tok.init(path, err));
}

template <typename Tok, typename IndexT>
bool load_tokenizer_compat(Tok& tok, const IndexT& index, const std::string& path, std::string& err) {
    return load_tokenizer_impl(tok, index, path, err, PriorityTag<4>{});
}

// Encode chuoi UTF-8 -> vector<int32_t> tuong thich moi overload cua DeepSeekTokenizer::encode
template <typename Tok>
auto encode_text_impl(const Tok& tok, const std::string& text, bool add_bos, bool parse_special, PriorityTag<4>)
    -> std::enable_if_t<
        std::is_same_v<decltype(tok.encode(text, add_bos, parse_special)), std::vector<int32_t>>,
        std::vector<int32_t>> {
    return tok.encode(text, add_bos, parse_special);
}
template <typename Tok>
auto encode_text_impl(const Tok& tok, const std::string& text, bool add_bos, bool, PriorityTag<3>)
    -> std::enable_if_t<
        std::is_same_v<decltype(tok.encode(text, add_bos)), std::vector<int32_t>>,
        std::vector<int32_t>> {
    return tok.encode(text, add_bos);
}
template <typename Tok>
auto encode_text_impl(const Tok& tok, const std::string& text, bool, bool, PriorityTag<2>)
    -> std::enable_if_t<
        std::is_same_v<decltype(tok.encode(text)), std::vector<int32_t>>,
        std::vector<int32_t>> {
    return tok.encode(text);
}
template <typename Tok>
auto encode_text_impl(const Tok& tok, const std::string& text, bool add_bos, bool, PriorityTag<1>)
    -> decltype(tok.encode(text, std::declval<std::vector<int32_t>&>(), add_bos), std::vector<int32_t>{}) {
    std::vector<int32_t> out;
    tok.encode(text, out, add_bos);
    return out;
}
template <typename Tok>
std::vector<int32_t> encode_text_impl(const Tok&, const std::string&, bool, bool, PriorityTag<0>) {
    return {};
}

template <typename Tok>
std::vector<int32_t> encode_text_compat(const Tok& tok, const std::string& text, bool add_bos, bool parse_special) {
    return encode_text_impl(tok, text, add_bos, parse_special, PriorityTag<4>{});
}

// Xay dung token dau vao cho 1 luot chat theo dinh dang DeepSeek-V3 (<|User|> / <|Assistant|>)
// Dung ma UTF-8 escape cho ky tu full-width '|' (EF BD 9C) va '_' (E2 96 81) de an toan tren moi codepage MSVC
template <typename Tok>
auto encode_chat_turn_impl(
    const Tok&         tok,
    const std::string& system_prompt,
    const std::string& user_msg,
    bool               is_first_turn,
    PriorityTag<2>
) -> std::enable_if_t<
    std::is_same_v<decltype(tok.encode_chat_turn(user_msg, is_first_turn, system_prompt)), std::vector<int32_t>>,
    std::vector<int32_t>> {
    return tok.encode_chat_turn(user_msg, is_first_turn, system_prompt);
}

template <typename Tok>
auto encode_chat_turn_impl(
    const Tok&         tok,
    const std::string& system_prompt,
    const std::string& user_msg,
    bool               is_first_turn,
    PriorityTag<1>
) -> std::enable_if_t<
    std::is_same_v<decltype(tok.format_chat_turn(user_msg, is_first_turn, system_prompt)), std::string>,
    std::vector<int32_t>> {
    const std::string formatted = tok.format_chat_turn(user_msg, is_first_turn, system_prompt);
    return encode_text_compat(tok, formatted, is_first_turn, /*parse_special=*/true);
}

template <typename Tok>
std::vector<int32_t> encode_chat_turn_impl(
    const Tok&         tok,
    const std::string& system_prompt,
    const std::string& user_msg,
    bool               is_first_turn,
    PriorityTag<0>
) {
    static constexpr const char* kDsEosTag       = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
    static constexpr const char* kDsUserTag      = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
    static constexpr const char* kDsAssistantTag = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";

    std::string prompt;
    if (is_first_turn) { prompt += tok.bos_token_str(); if (!system_prompt.empty()) {
            prompt += system_prompt;
            prompt += "\n\n";
        }
        prompt += kDsUserTag;
        prompt += user_msg;
        prompt += kDsAssistantTag;
        return encode_text_compat(tok, prompt, /*add_bos=*/true, /*parse_special=*/true);
    }

    prompt += kDsEosTag;
    prompt += kDsUserTag;
    prompt += user_msg;
    prompt += kDsAssistantTag;
    return encode_text_compat(tok, prompt, /*add_bos=*/false, /*parse_special=*/true);
}

template <typename Tok>
std::vector<int32_t> build_turn_tokens(
    const Tok&         tok,
    const std::string& system_prompt,
    const std::string& user_msg,
    bool               is_first_turn,
    bool               raw_mode
) {
    if (raw_mode) {
        return encode_text_compat(tok, user_msg, is_first_turn, /*parse_special=*/true);
    }
    return encode_chat_turn_impl(tok, system_prompt, user_msg, is_first_turn, PriorityTag<2>{});
}

struct CliConfig {
    std::string model_path = R"(D:\VortexModels\DeepSeek_V3_671B)";
    std::string                              single_prompt;
    std::string                              system_prompt = "You are DeepSeek-V3, a helpful, concise, and accurate AI assistant.";
    uint32_t                                 max_new_tokens = 512U;
    bool                                     raw_mode       = false;
    vortex::deepseek::DeepSeekRuntimeOptions ropts{};
    vortex::deepseek::DeepSeekSamplingParams sampling{};
};

void print_usage(const char* prog) {
    std::printf(
        "Vortex-671B Ultra (DeepSeek-V3-0324 671B | RTX 4050 6GB + 16GB RAM)\n"
        "Usage: %s --model <shard-00001-of-00004.gguf> [options]\n\n"
        "Model & Runtime Options:\n"
        "  -m, --model <path>           Duong dan file GGUF (shard dau tien)\n"
        "  -p, --prompt <text>          Chay 1 luot (non-interactive) roi thoat\n"
        "  -s, --system <text>          System prompt mac dinh\n"
        "  -n, --max-tokens <N>         So token sinh toi da moi luot (mac dinh: 512)\n"
        "      --ctx <N>                Do dai ngu canh MLA KV Cache (mac dinh: 2048)\n"
        "      --chunk <N>              Kich thuoc Chunked Prefill <= 64 (mac dinh: 32)\n"
        "      --vram-mb <N>            Tran VRAM cung MiB (mac dinh: 5350)\n"
        "      --cuda-overhead-mb <N>   Du phong CUDA/WDDM MiB (mac dinh: 620)\n"
        "      --stream-lm-head-disk    Doc LM Head tu NVMe thay vi Host RAM (mac dinh: OFF)\n"
        "      --raw                    Bo qua chat template (<|User|>/<|Assistant|>)\n"
        "      --quiet                  An log chi tiet luc khoi tao\n\n"
        "Vortex-671B Ultra Acceleration Options:\n"
        "      --spec                   Bat Zero-VRAM Suffix Automaton / Multi-Order N-Gram Speculation\n"
        "      --spec-draft <1..7>      So token nhap de xuat toi da moi buoc (mac dinh: 5)\n"
        "      --spec-draft-topk <1..8> Adaptive Top-K cho nut nhap b >= 1 (mac dinh: 4)\n"
        "      --fast-moe               Dat Cache-Aware Adaptive Top-K = 6 (bo miss duoi, giu Cache Hit)\n"
        "      --active-topk <1..8>     Dat Cache-Aware Adaptive Top-K tuy chinh (mac dinh: 8)\n"
        "      --no-lookahead           Tat Cross-Layer Lookahead Router Prefetching\n"
        "      --lookahead-topk <1..8>  So experts du kien doc truoc cho tang l+1 (mac dinh: 5)\n\n"
        "Sampling Options:\n"
        "      --temp <F>               Nhiet do lay mau, <= 0 de dung GPU Argmax Greedy (mac dinh: 0.60)\n"
        "      --top-p <F>              Top-P nucleus (mac dinh: 0.95)\n"
        "      --top-k <N>              Top-K (mac dinh: 40)\n"
        "      --repeat-penalty <F>     He so phat lap (mac dinh: 1.05)\n"
        "      --seed <U>               Seed RNG (mac dinh: 42)\n"
        "  -h, --help                   Hien thi huong dan nay\n",
        prog
    );
}

void print_interactive_help() {
    std::printf(
        "\nLenh tuong tac trong phien chat Vortex-671B Ultra:\n"
        "  /spec [on|off|1..7]  Bat/tat Zero-VRAM Speculative (hoac dat so token nhap)\n"
        "  /fast                Chuyen doi giua Top-8 chuan va Cache-Aware Adaptive Top-6\n"
        "  /topk <1..8>         Dat active_routed_topk tuy chinh (luon giu them Cache Hits)\n"
        "  /lookahead           Bat/tat Cross-Layer Lookahead Router Prefetching\n"
        "  /stats               Xem thong so VRAM/RAM/Expert Cache/Telemetry tich luy\n"
        "  /reset               Xoa lich su hoi thoai, MLA KV Cache va Suffix Automaton\n"
        "  /help                Hien thi danh sach lenh\n"
        "  /exit                Thoat chuong trinh\n\n"
    );
    std::fflush(stdout);
}

bool parse_args(int argc, char** argv, CliConfig& cfg) {
    // Mac dinh Vortex-671B Ultra: stream LM Head tu Host RAM (~65 ms)
    cfg.ropts.stream_lm_head_from_disk = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Thieu gia tri cho tham so %s\n", opt);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "-m" || arg == "--model") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.model_path = v;
        } else if (arg == "-p" || arg == "--prompt") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.single_prompt = v;
        } else if (arg == "-s" || arg == "--system") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.system_prompt = v;
        } else if (arg == "-n" || arg == "--max-tokens") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.max_new_tokens = static_cast<uint32_t>(std::max(1, std::atoi(v)));
        } else if (arg == "--ctx" || arg == "--max-seq") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.max_seq_len = static_cast<uint32_t>(std::max(16, std::atoi(v)));
        } else if (arg == "--chunk") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.max_prefill_chunk = std::clamp(std::atoi(v), 1, 64);
        } else if (arg == "--vram-mb") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            const uint64_t mb = static_cast<uint64_t>(std::max(1024, std::atoi(v)));
            cfg.ropts.vram_hard_ceiling_bytes = mb * 1024ULL * 1024ULL;
        } else if (arg == "--cuda-overhead-mb") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            const uint64_t mb = static_cast<uint64_t>(std::max(128, std::atoi(v)));
            cfg.ropts.cuda_context_overhead_bytes = mb * 1024ULL * 1024ULL;
        } else if (arg == "--stream-lm-head-disk") {
            cfg.ropts.stream_lm_head_from_disk = true;
        } else if (arg == "--spec") {
            cfg.ropts.enable_speculative = true;
        } else if (arg == "--spec-draft") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.spec_max_draft_tokens = std::clamp(
                std::atoi(v),
                1,
                vortex::deepseek::kDsMaxSpecVerifyBatch - 1
            );
        } else if (arg == "--spec-draft-topk") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.spec_draft_routed_topk = std::clamp(std::atoi(v), 1, 8);
        } else if (arg == "--fast-moe") {
            cfg.ropts.active_routed_topk = 6;
        } else if (arg == "--active-topk") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.active_routed_topk = std::clamp(std::atoi(v), 1, 8);
        } else if (arg == "--no-lookahead") {
            cfg.ropts.enable_lookahead_prefetch = false;
        } else if (arg == "--lookahead-topk") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.ropts.lookahead_topk = std::clamp(std::atoi(v), 1, 8);
        } else if (arg == "--temp") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.sampling.temperature = static_cast<float>(std::atof(v));
        } else if (arg == "--top-p") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.sampling.top_p = static_cast<float>(std::atof(v));
        } else if (arg == "--top-k") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.sampling.top_k = std::atoi(v);
        } else if (arg == "--repeat-penalty") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.sampling.repeat_penalty = static_cast<float>(std::atof(v));
        } else if (arg == "--seed") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            cfg.sampling.seed = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--raw") {
            cfg.raw_mode = true;
        } else if (arg == "--quiet") {
            cfg.ropts.verbose_init = false;
        } else if (!arg.empty() && arg[0] != '-' && cfg.model_path.empty()) {
            cfg.model_path = arg;
        } else {
            std::fprintf(stderr, "Tham so khong hop le: %s\n", arg.c_str());
            return false;
        }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Thieu --model <path-to-gguf>.\n");
        print_usage(argv[0]);
        return false;
    }
    return true;
}

uint32_t total_expert_cache_slots(const vortex::deepseek::DeepSeekDetailedPlan& plan) noexcept {
    return plan.ram_std_pinned_slots
         + plan.ram_std_pageable_slots
         + plan.ram_super_pinned_slots
         + plan.ram_super_pageable_slots;
}

void print_ultra_banner(const vortex::deepseek::DeepSeekV3Runtime& runtime, double load_seconds) {
    const auto& plan = runtime.memory_plan();
    const auto& opts = runtime.options();
    const uint32_t cache_slots = total_expert_cache_slots(plan);

    std::printf(
        "\n==============================================================================\n"
        "  VORTEX-671B ULTRA | DeepSeek-V3-0324 Ready in %.2f s\n"
        "  VRAM Resident MoE : %u/58 layers (Static Hot Pool: %.1f MiB)\n"
        "  Dual-Slab Cache   : %u slots (%.1f MiB Host RAM) | LM-Head: %s\n"
        "  Ultra Pipeline    : Top-K=%d (%s) | Lookahead=%s (Top-%d) | Spec=%s (draft=%d)\n"
        "==============================================================================\n",
        load_seconds,
        plan.vram_resident_moe_layers,
        static_cast<double>(plan.vram_static_hot_pool_bytes) / (1024.0 * 1024.0),
        cache_slots,
        static_cast<double>(plan.ram_expert_cache_budget_bytes) / (1024.0 * 1024.0),
        opts.stream_lm_head_from_disk ? "NVMe Disk" : "Host RAM",
        opts.active_routed_topk,
        (opts.active_routed_topk < 8) ? "Cache-Aware Adaptive" : "Exact Top-8",
        opts.enable_lookahead_prefetch ? "ON" : "OFF",
        opts.lookahead_topk,
        opts.enable_speculative ? "ON" : "OFF",
        opts.spec_max_draft_tokens
    );
    std::fflush(stdout);
}

void print_turn_perf(
    const vortex::deepseek::DeepSeekV3Runtime& runtime,
    const vortex::deepseek::DeepSeekPerfStats& st
) {
    const double dec_ms_per_tok = (st.generated_tokens > 0U)
        ? (st.decode_ms / static_cast<double>(st.generated_tokens))
        : 0.0;
    const double lm_ms_per_tok = (st.generated_tokens > 0U)
        ? (st.lm_head_ms / static_cast<double>(st.generated_tokens))
        : 0.0;
    const double nvme_gib = static_cast<double>(st.nvme_bytes_read) / (1024.0 * 1024.0 * 1024.0);
    const uint64_t cache_total = st.expert_cache_hits + st.expert_cache_misses;
    const uint32_t cache_slots = total_expert_cache_slots(runtime.memory_plan());
    const auto& opts = runtime.options();

    std::printf(
        "\n[PERF] Prefill: %u tok (%.1f ms, %.2f tok/s, TTFT=%.1f ms) | "
        "Decode: %u tok (%.2f tok/s, %.1f ms/tok, LM-Head=%.1f ms/tok)\n",
        st.prompt_tokens,
        st.prefill_ms,
        st.prefill_tok_per_s(),
        st.ttft_ms,
        st.generated_tokens,
        st.decode_tok_per_s(),
        dec_ms_per_tok,
        lm_ms_per_tok
    );

    std::printf(
        "[PERF] Expert Cache (%u slots): %llu/%llu (Hit=%.2f%%) | "
        "Adaptive Pruned: %llu (Top-%d) | "
        "Lookahead: %llu/%llu (Hit=%.2f%%)\n",
        cache_slots,
        static_cast<unsigned long long>(st.expert_cache_hits),
        static_cast<unsigned long long>(cache_total),
        st.expert_hit_rate_pct(),
        static_cast<unsigned long long>(st.experts_pruned_adaptive),
        opts.active_routed_topk,
        static_cast<unsigned long long>(st.lookahead_hits),
        static_cast<unsigned long long>(st.lookahead_prefetched),
        st.lookahead_hit_rate_pct()
    );

    std::printf(
        "[PERF] Spec: %s (%u/%u, Accept=%.2f%%, Avg=%.2f tok/step over %u fwd) | "
        "NVMe: %.2f GiB (%.2f GiB/s) | KV: %u/%u\n",
        opts.enable_speculative ? "ON" : "OFF",
        st.spec_draft_accepted,
        st.spec_draft_proposed,
        st.spec_accept_rate_pct(),
        st.avg_tokens_per_forward(),
        st.decode_forward_steps,
        nvme_gib,
        st.nvme_effective_gbps(),
        st.kv_seq_len,
        runtime.max_seq_len()
    );
    std::fflush(stdout);
}

void print_runtime_stats(const vortex::deepseek::DeepSeekV3Runtime& runtime) {
    const auto& plan     = runtime.memory_plan();
    const auto& opts     = runtime.options();
    const auto  cstats   = runtime.expert_cache_stats();
    const auto  iostats  = runtime.nvme_io_stats();
    const auto& last_st  = runtime.last_perf_stats();

    const uint64_t total_lookups = cstats.hits + cstats.misses;
    const double   cum_hit_pct   = (total_lookups > 0ULL)
        ? (100.0 * static_cast<double>(cstats.hits) / static_cast<double>(total_lookups))
        : 0.0;
    const uint64_t total_nvme_b  = (iostats.total_disk_bytes > 0ULL)
        ? iostats.total_disk_bytes
        : iostats.total_payload_bytes;
    const double   total_nvme_gb = static_cast<double>(total_nvme_b) / (1024.0 * 1024.0 * 1024.0);

    std::printf(
        "\n--- Vortex-671B Ultra Status ---\n"
        "  KV Context        : %u / %u tokens\n"
        "  VRAM Static Pool  : %u/58 MoE layers (%.1f MiB) | Ceiling: %.0f MiB (CUDA ovh: %.0f MiB)\n"
        "  Dual-Slab Cache   : %u slots (Std: %uP+%uG, Super: %uP+%uG) | Cumulative Hit: %.2f%% (%llu/%llu)\n"
        "  NVMe Direct I/O   : %.2f GiB total (%llu experts read) | LM-Head: %s\n"
        "  Ultra Controls    : active_routed_topk=%d | lookahead=%s (Top-%d) | spec=%s (draft=%d, draft_topk=%d)\n",
        runtime.current_seq_len(),
        runtime.max_seq_len(),
        plan.vram_resident_moe_layers,
        static_cast<double>(plan.vram_static_hot_pool_bytes) / (1024.0 * 1024.0),
        static_cast<double>(opts.vram_hard_ceiling_bytes) / (1024.0 * 1024.0),
        static_cast<double>(opts.cuda_context_overhead_bytes) / (1024.0 * 1024.0),
        total_expert_cache_slots(plan),
        plan.ram_std_pinned_slots,
        plan.ram_std_pageable_slots,
        plan.ram_super_pinned_slots,
        plan.ram_super_pageable_slots,
        cum_hit_pct,
        static_cast<unsigned long long>(cstats.hits),
        static_cast<unsigned long long>(total_lookups),
        total_nvme_gb,
        static_cast<unsigned long long>(iostats.total_experts_read),
        opts.stream_lm_head_from_disk ? "NVMe Disk" : "Host RAM",
        opts.active_routed_topk,
        opts.enable_lookahead_prefetch ? "ON" : "OFF",
        opts.lookahead_topk,
        opts.enable_speculative ? "ON" : "OFF",
        opts.spec_max_draft_tokens,
        opts.spec_draft_routed_topk
    );
    if (last_st.prompt_tokens > 0U || last_st.generated_tokens > 0U) {
        print_turn_perf(runtime, last_st);
    }
    std::printf("--------------------------------\n\n");
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    SetConsoleCtrlHandler(handle_console_ctrl, TRUE);
#endif
    std::signal(SIGINT, handle_sigint);

    CliConfig cfg{};
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }

    const auto t_init0 = Clock::now();

    vortex::deepseek::DeepSeekV3Runtime runtime;
    std::string err;
    if (!runtime.init(cfg.model_path, cfg.ropts, err)) {
        std::fprintf(stderr, "[ERROR] Khoi tao DeepSeekV3Runtime that bai: %s\n", err.c_str());
        return 1;
    }

    vortex::deepseek::DeepSeekTokenizer tokenizer;
    if (!load_tokenizer_compat(tokenizer, runtime.model_index(), cfg.model_path, err)) {
        std::fprintf(stderr, "[ERROR] Nap DeepSeekTokenizer that bai: %s\n", err.c_str());
        runtime.shutdown();
        return 1;
    }

    if (runtime.speculative_enabled()) {
        runtime.seed_speculator(tokenizer);
    }

    const double load_sec = elapsed_sec(t_init0, Clock::now());
    print_ultra_banner(runtime, load_sec);

    auto run_turn = [&](const std::string& user_text, bool& is_first_turn) -> bool {
        const std::vector<int32_t> prompt_tokens = build_turn_tokens(
            tokenizer,
            cfg.system_prompt,
            user_text,
            is_first_turn,
            cfg.raw_mode
        );
        if (prompt_tokens.empty()) {
            std::fprintf(stderr, "[WARN] Tokenizer tra ve 0 token cho dau vao.\n");
            return true;
        }

        if (runtime.current_seq_len() + static_cast<uint32_t>(prompt_tokens.size()) >= runtime.max_seq_len()) {
            std::fprintf(stderr, "[WARN] Ngu canh gan day (%u/%u). Hay dung /reset de bat dau phien moi.\n",
                         runtime.current_seq_len(), runtime.max_seq_len());
            return true;
        }

        g_stop_requested.store(false, std::memory_order_relaxed);
        if (cfg.single_prompt.empty()) {
            std::printf("\nDeepSeek-V3> ");
            std::fflush(stdout);
        }

        vortex::deepseek::DeepSeekPerfStats turn_stats{};
        std::string gen_err;
        const bool ok = runtime.generate(
            prompt_tokens,
            tokenizer,
            cfg.max_new_tokens,
            cfg.sampling,
            [](int32_t, const std::string& utf8_piece) -> bool {
                if (!utf8_piece.empty()) {
                    std::fwrite(utf8_piece.data(), 1, utf8_piece.size(), stdout);
                    std::fflush(stdout);
                }
                return !g_stop_requested.load(std::memory_order_relaxed);
            },
            turn_stats,
            gen_err
        );

        std::printf("\n");
        if (!ok) {
            std::fprintf(stderr, "[ERROR] Sinh van ban that bai: %s\n", gen_err.c_str());
            return false;
        }

        if (g_stop_requested.load(std::memory_order_relaxed)) {
            std::printf("[INFO] Da dung sinh theo yeu cau (Ctrl+C).\n");
            g_stop_requested.store(false, std::memory_order_relaxed);
        }

        is_first_turn = false;
        print_turn_perf(runtime, turn_stats);
        return true;
    };

    bool is_first_turn = true;

    // Che do chay 1 luot (--prompt)
    if (!cfg.single_prompt.empty()) {
        const bool ok = run_turn(cfg.single_prompt, is_first_turn);
        runtime.shutdown();
        return ok ? 0 : 1;
    }

    // Che do chat tuong tac
    std::printf("Go tin nhan de chat, hoac go /help de xem cac lenh (/spec, /fast, /topk, /stats, /reset, /exit).\n\n");
    std::fflush(stdout);

    std::string line;
    while (true) {
        std::printf("You> ");
        std::fflush(stdout);

        if (!std::getline(std::cin, line)) {
            if (g_stop_requested.load(std::memory_order_relaxed)) {
                g_stop_requested.store(false, std::memory_order_relaxed);
                std::cin.clear();
                std::printf("\n");
                continue;
            }
            break;
        }

        const std::string cmd = trim_line(line);
        if (cmd.empty()) {
            continue;
        }

        if (cmd == "/exit" || cmd == "/quit") {
            break;
        }
        if (cmd == "/help") {
            print_interactive_help();
            continue;
        }
        if (cmd == "/reset") {
            runtime.reset_session();
            is_first_turn = true;
            std::printf("[CMD] Da reset MLA KV Cache, lich su hoi thoai va Suffix Automaton.\n\n");
            std::fflush(stdout);
            continue;
        }
        if (cmd == "/stats") {
            print_runtime_stats(runtime);
            continue;
        }
        if (cmd == "/fast") {
            const int32_t next_k = (runtime.active_routed_topk() == 6) ? 8 : 6;
            runtime.set_active_routed_topk(next_k);
            std::printf(
                "[CMD] Cache-Aware Adaptive Top-K -> %d (%s)\n\n",
                runtime.active_routed_topk(),
                (runtime.active_routed_topk() < 8) ? "Fast MoE: giu Top-6 + moi Cache Hit" : "Exact Top-8"
            );
            std::fflush(stdout);
            continue;
        }
        if (cmd == "/lookahead") {
            const bool next_state = !runtime.lookahead_enabled();
            runtime.set_lookahead_enabled(next_state);
            std::printf("[CMD] Cross-Layer Lookahead Router Prefetching -> %s\n\n", next_state ? "ON" : "OFF");
            std::fflush(stdout);
            continue;
        }
        if (cmd == "/spec" || cmd.rfind("/spec ", 0) == 0) {
            std::string arg = (cmd.size() > 5U) ? trim_line(cmd.substr(5U)) : "";
            if (arg.empty()) {
                const bool next_state = !runtime.speculative_enabled();
                runtime.set_speculative_enabled(next_state);
                if (next_state) {
                    runtime.seed_speculator(tokenizer);
                }
            } else if (arg == "on" || arg == "ON" || arg == "1" && false) {
                runtime.set_speculative_enabled(true);
                runtime.seed_speculator(tokenizer);
            } else if (arg == "off" || arg == "OFF" || arg == "0") {
                runtime.set_speculative_enabled(false);
            } else {
                const int val = std::atoi(arg.c_str());
                if (val >= 1 && val < vortex::deepseek::kDsMaxSpecVerifyBatch) {
                    runtime.set_spec_max_draft_tokens(val);
                    runtime.set_speculative_enabled(true);
                    runtime.seed_speculator(tokenizer);
                } else {
                    std::printf("[WARN] Cu phap: /spec [on|off|1..%d]\n\n",
                                vortex::deepseek::kDsMaxSpecVerifyBatch - 1);
                    std::fflush(stdout);
                    continue;
                }
            }
            std::printf(
                "[CMD] Zero-VRAM Suffix Automaton Speculative -> %s (max_draft=%d)\n\n",
                runtime.speculative_enabled() ? "ON" : "OFF",
                runtime.spec_max_draft_tokens()
            );
            std::fflush(stdout);
            continue;
        }
        if (cmd.rfind("/topk", 0) == 0) {
            std::string arg = (cmd.size() > 5U) ? trim_line(cmd.substr(5U)) : "";
            const int val = std::atoi(arg.c_str());
            if (arg.empty() || val < 1 || val > 8) {
                std::printf("[WARN] Cu phap: /topk <1..8> (hien tai: %d)\n\n", runtime.active_routed_topk());
                std::fflush(stdout);
                continue;
            }
            runtime.set_active_routed_topk(val);
            std::printf(
                "[CMD] Cache-Aware Adaptive Top-K -> %d (luon giu them Cache Hits = 0 ms NVMe)\n\n",
                runtime.active_routed_topk()
            );
            std::fflush(stdout);
            continue;
        }

        if (!run_turn(cmd, is_first_turn)) {
            break;
        }
        std::printf("\n");
    }

    runtime.shutdown();
    return 0;
}

