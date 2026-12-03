#pragma once

#include "vortex_contracts.h"
#include "vortex_format.h"
#include "io/hybrid_streamer.hpp"
#include "kernels/layer_executor.hpp"
#include "memory/vram_ring.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vortex::runtime {

using TokenStreamCallback = std::function<bool(int32_t token_id)>;

struct TreeNode {
    int32_t token_id   = 0;
    int32_t parent     = -1;
    int32_t depth      = 0;
    float   prob       = 1.0f;
    bool    from_ngram = false;
};

class IDraftModel {
public:
    virtual ~IDraftModel() = default;
    virtual void reset_kv() = 0;
    virtual void prefill(const int32_t* tokens, int count) = 0;
    virtual void propose(
        int32_t               anchor_token,
        int                   k_draft,
        std::vector<int32_t>& out_draft_tokens,
        std::vector<float>&   out_draft_probs
    ) = 0;
    virtual void rollback_kv(int new_kv_len) = 0;
    virtual void accept_last_draft_token(int32_t last_draft_token) = 0;

    virtual void propose_tree(
        std::vector<TreeNode>& tree,
        int                    max_nodes,
        int                    max_depth,
        float                  temperature
    ) {
        (void)temperature;
        if (tree.empty() || max_nodes <= 1 || max_depth <= 0) return;
        std::vector<int32_t> linear_toks;
        std::vector<float>   linear_probs;
        const int k = std::min(max_depth, max_nodes - static_cast<int>(tree.size()));
        if (k <= 0) return;
        propose(tree[0].token_id, k, linear_toks, linear_probs);
        int cur_parent = 0;
        for (int i = 0; i < static_cast<int>(linear_toks.size()) && static_cast<int>(tree.size()) < max_nodes; ++i) {
            const int32_t tok = linear_toks[static_cast<size_t>(i)];
            int existing = -1;
            for (int n = 1; n < static_cast<int>(tree.size()); ++n) {
                if (tree[static_cast<size_t>(n)].parent == cur_parent &&
                    tree[static_cast<size_t>(n)].token_id == tok) {
                    existing = n;
                    break;
                }
            }
            if (existing >= 0) {
                cur_parent = existing;
            } else {
                const int new_idx = static_cast<int>(tree.size());
                tree.push_back(TreeNode{ tok, cur_parent, i + 1, 1.0f, false });
                cur_parent = new_idx;
            }
        }
    }
};

struct RuntimeConfig {
    int      max_seq_len             = 4096;
    int      max_batch_tokens        = kernels::kMaxPrefillBatch; // 256 cho Prefill
    uint32_t max_ram_layers_override = UINT32_MAX;
    uint64_t reserve_ram_bytes       = io::HybridTieredStreamer::kDefaultReserveRamBytes;
};

struct GenerationConfig {
    int      max_new_tokens   = 128;
    int      speculative_k    = 6;
    bool     use_tree_spec    = false;
    int      tree_max_nodes   = kernels::kMaxTreeNodes; // 224
    int      tree_max_depth   = kernels::kMaxTreeDepth; // 64
    bool     enable_ngram     = true;
    int      ngram_max_len    = 28;
    float    accept_ratio     = 1.0f; // 1.0 = Exact Lossless Greedy; <1.0 (vd 0.75): P_70B(d) >= ratio * P_70B(best) trong Top-8
    float    temperature      = 0.0f;
    uint64_t seed             = 42ULL;
    int32_t  eos_token_id     = -1;
    bool     reset_kv         = true;
};

struct GenerationStats {
    int      prompt_tokens       = 0;
    int      reused_kv_tokens    = 0;
    int      generated_tokens    = 0;
    int      final_past_len      = 0;
    int      target_passes       = 0;
    int      decode_passes       = 0;
    int      total_drafted       = 0;
    int      total_accepted      = 0;
    int      relaxed_accepted    = 0;
    int      ngram_accepted      = 0;
    int      total_tree_nodes    = 0;
    double   prefill_ms          = 0.0;
    double   decode_ms           = 0.0;
    double   tokens_per_sec      = 0.0;
    uint32_t ram_cached_layers   = 0;
    uint64_t ram_layer_hits      = 0;
    uint64_t nvme_layer_reads    = 0;
};

class VortexRuntime {
public:
    static constexpr int    kLmHeadTcThreshold     = 16;
    static constexpr int    kVerifyTopK            = 8; // Chi copy 14 KiB thay vi 115 MiB logits D2H!
    static constexpr size_t kLmWeightTileHalfs     = 4ULL * 1024ULL * 1024ULL; // 8 MiB FP16 tile
    static constexpr size_t kMaxPersistentNgramTok = 32768ULL;

    VortexRuntime();
    ~VortexRuntime();

    VortexRuntime(const VortexRuntime&) = delete;
    VortexRuntime& operator=(const VortexRuntime&) = delete;
    VortexRuntime(VortexRuntime&&) = delete;
    VortexRuntime& operator=(VortexRuntime&&) = delete;

    bool init(const std::wstring& model_path, const RuntimeConfig& cfg = RuntimeConfig{});
    void shutdown();

    void reset_kv_cache();
    void clear_ngram_cache() { persistent_ngram_history_.clear(); }

    bool forward_batch(
        const int32_t* token_ids,
        int            batch_tokens,
        int            past_len,
        bool           compute_logits,
        float*         h_logits_out,
        uint32_t       prefetch_next = 0
    );

    bool forward_batch_tree(
        const int32_t*  token_ids,
        const int32_t*  h_pos_ids,
        const uint64_t* h_tree_mask,
        int             num_nodes,
        int             base_past_len,
        float*          h_logits_out,
        uint32_t        prefetch_next = 0
    );

    bool generate(
        const std::vector<int32_t>& prompt_tokens,
        const GenerationConfig&     gen_cfg,
        IDraftModel*                draft,
        std::vector<int32_t>&       out_generated_tokens,
        GenerationStats*            out_stats = nullptr,
        TokenStreamCallback         on_token  = nullptr
    );

    const Vtx70bHeader& get_header() const { return header_; }
    int                 get_past_len() const { return past_len_; }
    uint32_t            get_ram_cached_layers() const { return streamer_.get_num_ram_layers(); }
    size_t              get_static_vram_bytes() const { return static_vram_bytes_; }
    size_t              get_kv_vram_bytes() const { return kv_vram_bytes_; }

private:
    bool load_static_weights(const std::wstring& model_path);
    void embedding_lookup_native_cpu(const int32_t* token_ids, int batch_tokens, float* h_out) const;
    bool run_lm_head_gpu_internal(
        int      batch_tokens,
        float*   h_logits_out,
        int32_t* h_top8_ids_out,
        float*   h_top8_vals_out
    );
    bool forward_batch_top8(
        const int32_t* token_ids,
        int            batch_tokens,
        int            past_len,
        int32_t*       h_top8_ids_out,
        float*         h_top8_vals_out,
        uint32_t       prefetch_next
    );
    bool forward_batch_tree_top8(
        const int32_t*  token_ids,
        const int32_t*  h_pos_ids,
        const uint64_t* h_tree_mask,
        int             num_nodes,
        int             base_past_len,
        int32_t*        h_top8_ids_out,
        float*          h_top8_vals_out,
        uint32_t        prefetch_next
    );
    bool compact_kv_cache_gpu(int base_past_len, const std::vector<int32_t>& accepted_nodes);
    void record_persistent_ngram(const std::vector<int32_t>& tokens);

    bool                 initialized_;
    Vtx70bHeader         header_;
    RuntimeConfig        cfg_;
    int                  past_len_;
    std::vector<int32_t> kv_tokens_;
    std::vector<int32_t> persistent_ngram_history_;

    io::HybridTieredStreamer streamer_;
    memory::VramRingPipeline pipeline_;
    kernels::LayerExecutor   executor_;

    std::vector<uint8_t> h_tok_embeddings_;
    size_t               tok_emb_row_bytes_;
    float*               d_output_norm_;
    void*                d_lm_head_;
    size_t               static_vram_bytes_;

    kernels::Fp8KvCacheView kv_cache_;
    size_t                  kv_vram_bytes_;

    float*               h_hidden_stage_;
    float*               d_hidden_;
    float*               d_final_norm_out_;
    kernels::block_q8_K* d_final_q8_;
    __half*              d_lm_act_fp16_;    // [kMaxDecodeBatch (224), 8192] FP16 (3.5 MiB)
    __half*              d_lm_w_tile_;      // 8.0 MiB FP16 weight tile cho Tensor Core lm_head
    float*               d_logits_;         // [kMaxDecodeBatch (224), vocab]
    std::vector<float>   h_logits_buf_;     // Chi cap phat khi temperature > 0 (tiet kiem 115 MiB RAM!)

    // GPU Fast Top-8 Verify buffers (14 KiB tong cong -> xoa sach 115 MiB D2H logits copy!)
    int32_t*             d_verify_ids_;
    float*               d_verify_vals_;
    std::vector<int32_t> h_verify_ids_;
    std::vector<float>   h_verify_vals_;

    int32_t*             d_tree_pos_ids_;
    uint64_t*            d_tree_mask_;
    int32_t*             d_accepted_nodes_;

    cublasHandle_t       cublas_handle_;
    cudaStream_t         aux_stream_;
    cudaEvent_t          ev_hidden_ready_;
    cudaEvent_t          ev_layers_done_;
};

} // namespace vortex::runtime