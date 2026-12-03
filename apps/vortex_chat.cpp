#include "runtime/llama1b_draft.hpp"
#include "runtime/vortex_runtime.hpp"
#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace vortex::runtime;
using namespace vortex::tokenizer;

namespace {

std::wstring utf8_to_wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

double get_used_vram_mib() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

void print_usage() {
    std::printf("Cach dung:\n");
    std::printf("  1) Chat Draft (1B / 3B) doc lap:\n");
    std::printf("     vortex_chat.exe --draft-only <draft.gguf> <tok.vtx> [--max-seq 4096] [--max-tokens 128] [--temp 0.0] [--prompt \"...\"]\n");
    std::printf("  2) Hop the 70B + Draft (1B/3B) Tree Speculation (mac dinh B=192, Depth=48, N-Gram=ON):\n");
    std::printf("     vortex_chat.exe <70b.vtx70b> <tok.vtx> [--draft <draft.gguf>] [--tree | --linear]\n");
    std::printf("                     [--tree-nodes 192] [--tree-depth 48] [--no-ngram] [--k 6]\n");
    std::printf("                     [--max-seq 4096] [--max-tokens 128] [--temp 0.0] [--ram-reserve-gb 3.5] [--prompt \"...\"]\n");
}

} // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    if (argc < 3) { print_usage(); return 1; }

    bool        draft_only     = false;
    bool        use_tree       = true;
    bool        enable_ngram   = true;
    std::string model_70b_path;
    std::string tok_path;
    std::string draft_path;
    std::string single_prompt;
    int         spec_k         = 6;
    int         tree_nodes     = vortex::kernels::kMaxTreeNodes; // 192
    int         tree_depth     = vortex::kernels::kMaxTreeDepth; // 48
    int         max_seq_len    = 4096;
    int         max_new_tokens = 128;
    float       temperature    = 0.0f;
    double      ram_reserve_gb = 3.5;

    int idx = 1;
    if (std::strcmp(argv[1], "--draft-only") == 0) {
        if (argc < 4) { print_usage(); return 1; }
        draft_only = true;
        draft_path = argv[2];
        tok_path   = argv[3];
        idx = 4;
    } else {
        model_70b_path = argv[1];
        tok_path       = argv[2];
        idx = 3;
    }

    while (idx < argc) {
        const std::string arg = argv[idx++];
        if (arg == "--draft" && idx < argc)               draft_path     = argv[idx++];
        else if (arg == "--tree")                         use_tree       = true;
        else if (arg == "--linear")                       use_tree       = false;
        else if (arg == "--no-ngram")                     enable_ngram   = false;
        else if (arg == "--tree-nodes" && idx < argc)     tree_nodes     = std::stoi(argv[idx++]);
        else if (arg == "--tree-depth" && idx < argc)     tree_depth     = std::stoi(argv[idx++]);
        else if (arg == "--max-seq" && idx < argc)        max_seq_len    = std::stoi(argv[idx++]);
        else if (arg == "--k" && idx < argc)              spec_k         = std::stoi(argv[idx++]);
        else if (arg == "--max-tokens" && idx < argc)     max_new_tokens = std::stoi(argv[idx++]);
        else if (arg == "--temp" && idx < argc)           temperature    = std::stof(argv[idx++]);
        else if (arg == "--ram-reserve-gb" && idx < argc) ram_reserve_gb = std::stod(argv[idx++]);
        else if (arg == "--prompt" && idx < argc)         single_prompt  = argv[idx++];
    }

    max_seq_len = std::clamp(max_seq_len, 256, vortex::kernels::kMaxSeqLen);
    tree_nodes  = std::clamp(tree_nodes, 2, vortex::kernels::kMaxTreeNodes);
    tree_depth  = std::clamp(tree_depth, 1, vortex::kernels::kMaxTreeDepth);

    Llama3Tokenizer tok;
    if (!tok.load(utf8_to_wide(tok_path))) return 1;
    std::printf("[VortexChat] Tokenizer ready (vocab=%u, eot=%d).\n", tok.vocab_size(), tok.eot_id());

    Llama1BDraftModel draft_model;
    bool has_draft = false;
    if (!draft_path.empty()) {
        std::printf("[VortexChat] Dang nap Draft Model (FP8 KV, max_seq=%d) len VRAM...\n", max_seq_len);
        if (!draft_model.init(utf8_to_wide(draft_path), max_seq_len)) return 1;
        draft_model.set_sampling(temperature, 42ULL);
        has_draft = true;
    }

    VortexRuntime rt;
    if (!draft_only) {
        RuntimeConfig rcfg{};
        rcfg.max_seq_len = max_seq_len;
        rcfg.max_batch_tokens = vortex::kernels::kMaxPrefillBatch;
        rcfg.max_ram_layers_override = UINT32_MAX;
        rcfg.reserve_ram_bytes = static_cast<uint64_t>(std::max(0.9, ram_reserve_gb) * 1024.0 * 1024.0 * 1024.0);

        std::printf("[VortexChat] Dang khoi dong Vortex 70B Engine (max_seq=%d, Prefill B=256, RAM Reserve=%.1f GiB)...\n",
                    max_seq_len, ram_reserve_gb);
        if (!rt.init(utf8_to_wide(model_70b_path), rcfg)) return 1;
    }

    std::printf("==================================================================================\n");
    if (draft_only) {
        std::printf("  VORTEX DRAFT STANDALONE (%dL, dim=%d) | max_seq=%d | VRAM: %.1f MiB\n",
                    draft_model.get_num_layers(), draft_model.get_hidden_dim(), max_seq_len, get_used_vram_mib());
    } else if (has_draft && use_tree) {
        std::printf("  VORTEX 70B TREE ENGINE | Draft: %dL | B=%d, D=%d, N-Gram=%s | RAM: %u/80 | VRAM: %.1f MiB\n",
                    draft_model.get_num_layers(), tree_nodes, tree_depth, enable_ngram ? "ON" : "OFF",
                    rt.get_ram_cached_layers(), get_used_vram_mib());
    } else {
        std::printf("  VORTEX 70B ENGINE | Draft: %s (Linear K=%d) | RAM: %u/80 | VRAM: %.1f MiB\n",
                    has_draft ? "ON" : "OFF", has_draft ? spec_k : 0,
                    rt.get_ram_cached_layers(), get_used_vram_mib());
    }
    if (single_prompt.empty()) {
        std::printf("  Go cau hoi (tieng Viet/Anh), 'exit' de thoat, '/reset' de xoa ngu canh.\n");
    }
    std::printf("==================================================================================\n");

    std::vector<ChatMessage> history;
    history.push_back({ "system", "You are a helpful, concise AI assistant. Respond naturally in the user's language." });

    bool need_reset_kv = true;
    std::string line;

    for (;;) {
        if (!single_prompt.empty()) {
            line = single_prompt;
            std::printf("\nBan > %s\n", line.c_str());
        } else {
            std::printf("\nBan > ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "exit" || line == "quit") break;
            if (line.empty()) continue;
            if (line == "/reset") {
                history.resize(1);
                need_reset_kv = true;
                std::printf("[Da xoa lich su & KV Cache (giu Persistent N-Gram Cache)]\n");
                continue;
            }
        }

        history.push_back({ "user", line });
        const std::vector<int32_t> prompt_ids = tok.build_chat_prompt(history);

        std::printf("%s > ", draft_only ? "DRF" : "70B");
        std::fflush(stdout);

        Utf8StreamDecoder stream_dec;
        std::string full_reply;
        std::vector<int32_t> out_ids;

        auto on_tok = [&](int32_t tid) -> bool {
            const std::string piece = stream_dec.push_bytes(tok.decode_token_bytes(tid, true));
            if (!piece.empty()) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                full_reply.append(piece);
            }
            return true;
        };

        bool ok = false;
        if (draft_only) {
            double tps = 0.0;
            ok = draft_model.generate_standalone(prompt_ids, max_new_tokens, tok.eot_id(), need_reset_kv, out_ids, &tps, on_tok);
            const std::string tail = stream_dec.flush();
            if (!tail.empty()) { std::fwrite(tail.data(), 1, tail.size(), stdout); full_reply.append(tail); }
            if (ok) {
                need_reset_kv = false;
                history.push_back({ "assistant", full_reply });
                std::printf("\n  [Speed: %.2f tok/s | Gen: %zu toks | KV: %d | VRAM: %.1f MiB]\n",
                            tps, out_ids.size(), draft_model.get_kv_len(), get_used_vram_mib());
            }
        } else {
            GenerationConfig gcfg{};
            gcfg.max_new_tokens = max_new_tokens;
            gcfg.use_tree_spec  = has_draft && use_tree;
            gcfg.tree_max_nodes = tree_nodes;
            gcfg.tree_max_depth = tree_depth;
            gcfg.enable_ngram   = enable_ngram;
            gcfg.speculative_k  = has_draft ? spec_k : 0;
            gcfg.temperature    = temperature;
            gcfg.eos_token_id   = tok.eot_id();
            gcfg.reset_kv       = need_reset_kv;

            GenerationStats stats{};
            ok = rt.generate(prompt_ids, gcfg, has_draft ? &draft_model : nullptr, out_ids, &stats, on_tok);
            const std::string tail = stream_dec.flush();
            if (!tail.empty()) { std::fwrite(tail.data(), 1, tail.size(), stdout); full_reply.append(tail); }

            if (ok) {
                need_reset_kv = false;
                history.push_back({ "assistant", full_reply });
                const double avg_tpp = (stats.decode_passes > 0)
                                     ? (static_cast<double>(stats.generated_tokens) / static_cast<double>(stats.decode_passes))
                                     : 0.0;
                std::printf("\n  [Speed: %.2f tok/s | Gen: %d toks in %d passes (Avg: %.1f tok/pass) | Tree Acc: %d (N-Gram: %d) | Prefill: %.2fs | VRAM: %.1f MiB]\n",
                            stats.tokens_per_sec,
                            stats.generated_tokens,
                            stats.decode_passes,
                            avg_tpp,
                            stats.total_accepted,
                            stats.ngram_accepted,
                            stats.prefill_ms / 1000.0,
                            get_used_vram_mib());
            }
        }

        if (!ok) {
            std::printf("\n[Loi sinh token]\n");
            history.pop_back();
        }
        if (!single_prompt.empty()) break;
    }

    if (!draft_only) rt.shutdown();
    if (has_draft) draft_model.shutdown();
    return 0;
}
