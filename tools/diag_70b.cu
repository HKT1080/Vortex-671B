#include "runtime/vortex_runtime.hpp"
#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace vortex::runtime;
using namespace vortex::tokenizer;

int main() {
    SetConsoleOutputCP(CP_UTF8);
    const std::wstring vtx_path = L"C:\\Vortex70B\\models\\llama33_70b.vtx70b";
    const std::wstring tok_path = L"C:\\Vortex70B\\models\\tokenizer_llama3.vtx";

    Llama3Tokenizer tok;
    if (!tok.load(tok_path)) return 1;

    VortexRuntime rt;
    RuntimeConfig rcfg{};
    rcfg.max_seq_len = 512;
    rcfg.max_batch_tokens = 8;
    rcfg.max_ram_layers_override = UINT32_MAX;
    if (!rt.init(vtx_path, rcfg)) return 1;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("[DIAG V2] VRAM toan may: %.1f MiB / %.1f MiB | Static VRAM: %.1f MiB\n",
                (total_b - free_b) / 1048576.0, total_b / 1048576.0, rt.get_static_vram_bytes() / 1048576.0);

    const std::vector<int32_t> ids = tok.encode("The capital of France is", true);
    const int B = static_cast<int>(ids.size());
    const int V = static_cast<int>(rt.get_header().vocab_size);
    std::vector<float> logits(static_cast<size_t>(B) * V);

    if (!rt.forward_batch(ids.data(), B, 0, true, logits.data())) {
        std::fprintf(stderr, "FAIL: forward_batch that bai!\n");
        return 1;
    }

    const float* last_logits = logits.data() + static_cast<size_t>(B - 1) * V;
    std::vector<std::pair<float, int32_t>> top10;
    for (int i = 0; i < V; ++i) {
        if (top10.size() < 10 || last_logits[i] > top10.back().first) {
            top10.emplace_back(last_logits[i], i);
            std::sort(top10.begin(), top10.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (top10.size() > 10) top10.pop_back();
        }
    }

    std::printf("\nTOP-10 NEXT TOKENS (GPU Native Q2_K/Q3_K/Q5_K/Q6_K) cho \"The capital of France is\":\n");
    for (size_t i = 0; i < top10.size(); ++i) {
        std::printf("  #%2zu | id=%6d | logit=%9.4f | text=\"%s\"\n",
                    i + 1, top10[i].second, top10[i].first, tok.decode_token_bytes(top10[i].second, false).c_str());
    }
    rt.shutdown();
    return 0;
}
