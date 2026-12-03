#pragma once

#include "runtime/vortex_runtime.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace vortex::runtime {

// Ho tro doc dong kien truc tu GGUF:
// - Llama-3.2-1B-Instruct (16L, dim=2048, ffn=8192, GQA 32:8, head_dim=64)
// - Llama-3.2-3B-Instruct (28L, dim=3072, ffn=8192, GQA 24:8, head_dim=128)
class Llama1BDraftModel final : public IDraftModel {
public:
    static constexpr int    kMaxDraftBatch        = 16; // Mo rong toi da 16 nut bien song song moi dot
    static constexpr int    kDraftTcThreshold     = 8;  // < 8 dung __dp4a, >= 8 dung Tensor Core FP16
    static constexpr int    kTreeTopK             = 4;
    static constexpr size_t kDraftWeightTileHalfs = 4ULL * 1024ULL * 1024ULL; // 8 MiB FP16 weight tile

    Llama1BDraftModel();
    ~Llama1BDraftModel() override;

    Llama1BDraftModel(const Llama1BDraftModel&) = delete;
    Llama1BDraftModel& operator=(const Llama1BDraftModel&) = delete;
    Llama1BDraftModel(Llama1BDraftModel&&) = delete;
    Llama1BDraftModel& operator=(Llama1BDraftModel&&) = delete;

    bool init(const std::wstring& gguf_path, int max_seq_len = 4096);
    void shutdown();

    void set_sampling(float temperature, uint64_t seed);

    void reset_kv() override;
    void prefill(const int32_t* tokens, int count) override;
    void propose(
        int32_t               anchor_token,
        int                   k_draft,
        std::vector<int32_t>& out_draft_tokens,
        std::vector<float>&   out_draft_probs
    ) override;
    void rollback_kv(int new_kv_len) override;
    void accept_last_draft_token(int32_t last_draft_token) override;

    // Best-First Search Dynamic Tree (B <= 192, MaxDepth <= 48, 256-bit Mask) voi FP8 KV Cache
    void propose_tree(
        std::vector<TreeNode>& tree,
        int                    max_nodes,
        int                    max_depth,
        float                  temperature
    ) override;

    bool generate_standalone(
        const std::vector<int32_t>& prompt_tokens,
        int                         max_new_tokens,
        int32_t                     eos_token_id,
        bool                        reset_kv_flag,
        std::vector<int32_t>&       out_tokens,
        double*                     out_tok_per_sec = nullptr,
        TokenStreamCallback         on_token = nullptr
    );

    size_t get_vram_bytes() const { return total_vram_bytes_; }
    int    get_kv_len() const { return kv_len_; }
    int    get_vocab_size() const { return vocab_size_; }
    int    get_num_layers() const { return num_layers_; }
    int    get_hidden_dim() const { return hidden_dim_; }
    int    get_head_dim() const { return head_dim_; }

private:
    struct NativeWeight {
        void*   ptr  = nullptr;
        uint8_t type = 0;
    };

    struct DraftLayerWeights {
        float*       attn_norm = nullptr;
        float*       ffn_norm  = nullptr;
        NativeWeight wq{};
        NativeWeight wk{};
        NativeWeight wv{};
        NativeWeight wo{};
        NativeWeight w_gate{};
        NativeWeight w_up{};
        NativeWeight w_down{};
    };

    bool gemm_draft_tc(
        const NativeWeight& w,
        const __half*       d_X_fp16,
        float*              d_Y,
        int                 out_rows,
        int                 in_cols,
        int                 batch_tokens,
        bool                add_residual
    );

    bool forward_internal(
        const int32_t*  h_tokens,
        int             batch_tokens,
        int             slot_base,
        bool            compute_last_logit,
        bool            compute_all_logits,
        const int32_t*  h_pos_ids,
        const uint64_t* h_all_masks,
        int             total_mask_nodes,
        int             tree_base_past_len,
        int             wave_start
    );

    bool forward_batch(const int32_t* h_tokens, int batch_tokens, int past_len, bool compute_logits);

    bool forward_tree_wave(
        const int32_t*  h_tokens,
        const int32_t*  h_pos_ids,
        const uint64_t* h_all_masks,
        int             total_mask_nodes,
        int             wave_start,
        int             wave_size,
        int             base_past_len,
        float           eval_temp,
        int32_t*        h_topk_ids_out,
        float*          h_topk_probs_out
    );

    int32_t sample_next_token(float* out_probs_row);

    bool initialized_;

    // Cau hinh kien truc doc dong tu GGUF (1B & 3B)
    int   vocab_size_;
    int   hidden_dim_;
    int   intermediate_dim_;
    int   num_layers_;
    int   num_q_heads_;
    int   num_kv_heads_;
    int   head_dim_;
    int   max_seq_len_;
    float rope_theta_;
    float rope_factor_;
    float rms_eps_;

    int                  kv_len_;
    std::vector<int32_t> kv_tokens_;

    float           temperature_;
    std::mt19937_64 rng_;

    NativeWeight                   d_tok_embd_{};
    NativeWeight                   d_lm_head_{};
    bool                           tied_embeddings_;
    float*                         d_output_norm_;
    float*                         d_rope_freqs_;
    std::vector<DraftLayerWeights> layers_;

    // FP8 E4M3 KV Cache (~227.5 MiB cho 3B @ 4K context, ~70 MiB cho 1B @ 4K context)
    __nv_fp8_e4m3* d_k_cache_;
    __nv_fp8_e4m3* d_v_cache_;
    __half*        d_k_scales_;
    __half*        d_v_scales_;

    // Workspace __dp4a + Tensor Core FP16
    int32_t*             d_token_ids_;
    float*               d_hidden_;
    float*               d_norm_;
    kernels::block_q8_K* d_q8_hidden_;
    float*               d_q_;
    float*               d_k_;
    float*               d_v_;
    float*               d_attn_out_;
    float*               d_gate_;
    float*               d_up_;
    kernels::block_q8_K* d_q8_ffn_;
    __half*              d_ffn_fp16_;  // [kMaxDraftBatch, intermediate_dim_] FP16
    __half*              d_act_fp16_;  // Alias tro vao d_ffn_fp16_ cho [kMaxDraftBatch, hidden_dim_]
    __half*              d_w_tile_;    // 8 MiB FP16 weight tile cho Tensor Core
    float*               d_logits_;    // [kMaxDraftBatch (16), vocab_size]
    int32_t*             d_argmax_out_;
    std::vector<float>   h_logits_;

    // Buffer cho Tree Attention 256-bit Mask + GPU Top-4 Softmax
    int32_t*             d_tree_pos_ids_;
    uint64_t*            d_tree_mask_;
    int32_t*             d_topk_ids_;
    float*               d_topk_probs_;

    cublasHandle_t cublas_handle_;
    cudaStream_t   stream_;
    size_t         total_vram_bytes_;
};

} // namespace vortex::runtime