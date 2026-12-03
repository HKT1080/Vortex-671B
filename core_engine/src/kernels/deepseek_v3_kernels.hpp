#pragma once

#include "deepseek_v3_contracts.hpp"
#include "kernels/gguf_iq_grids.cuh"
#include "memory/deepseek_hot_weights.hpp"
#include "vortex_moe_contracts.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace vortex::deepseek::kernels {

inline constexpr int kMaxDsBatchTokens = 256; // Ho tro Chunked Prefill & Speculative Tree <= 256
inline constexpr int kDsTreeMaskWords  = 4;   // 4 x uint64_t = 256 bits/node

// ============================================================================
// MLA Compressed KV Cache (SoA layout tren VRAM: ~76.5 MiB cho 61L x 2048 seq)
//   - c_kv_fp8   : [num_layers, max_seq_len, kv_lora_rank (512)] (__nv_fp8_e4m3)
//   - c_kv_scales: [num_layers, max_seq_len]                     (__half, per-token scale)
//   - k_pe_fp16  : [num_layers, max_seq_len, qk_rope_head_dim (64)] (__half, giu pha RoPE chinh xac)
// ============================================================================
struct DeepSeekMlaKvCacheView {
    __nv_fp8_e4m3* c_kv_fp8         = nullptr;
    __half*        c_kv_scales      = nullptr;
    __half*        k_pe_fp16        = nullptr;
    int            num_layers       = 0;
    int            max_seq_len      = 0;
    int            kv_lora_rank     = 512;
    int            qk_rope_head_dim = 64;

    constexpr bool is_valid() const noexcept {
        return c_kv_fp8 != nullptr
            && c_kv_scales != nullptr
            && k_pe_fp16 != nullptr
            && num_layers > 0
            && max_seq_len > 0
            && kv_lora_rank > 0
            && qk_rope_head_dim > 0;
    }

    constexpr size_t total_bytes() const noexcept {
        const size_t slots = static_cast<size_t>(num_layers) * static_cast<size_t>(max_seq_len);
        return slots * static_cast<size_t>(kv_lora_rank) * sizeof(__nv_fp8_e4m3)
             + slots * sizeof(__half)
             + slots * static_cast<size_t>(qk_rope_head_dim) * sizeof(__half);
    }
};

// Metadata cho Speculative Tree Attention (256-bit ancestor mask, tuong thich Chang 6)
struct DeepSeekTreeAttentionMeta {
    const int32_t*  d_pos_ids   = nullptr; // [B] vi tri RoPE tuyet doi: past_len + depth[b]
    const uint64_t* d_tree_mask = nullptr; // [B * 4] bit j = 1 <=> j la to tien cua b hoac j == b
};

// Con tro ket qua Router Sigmoid + Group-Limited Top-8
struct DeepSeekRouterOutputView {
    const int32_t* d_topk_ids     = nullptr; // [B, top_k]
    const float*   d_topk_weights = nullptr; // [B, top_k] (unbiased sigmoid, da chuan hoa & nhan scale 2.5)
    const float*   d_logits       = nullptr; // [B, num_experts] raw logits truoc sigmoid
};

// Con tro 3 slice cua 1 Routed Expert da nap len ExpertVramRing
struct DsExpertSliceView {
    const void* d_gate = nullptr;
    const void* d_up   = nullptr;
    const void* d_down = nullptr;

    constexpr bool is_valid() const noexcept {
        return d_gate != nullptr && d_up != nullptr && d_down != nullptr;
    }
};

// ============================================================================
// Ham tien ich toan hoc YaRN (dung chung giua GPU Kernel va CPU Reference)
// ============================================================================

inline float compute_yarn_mscale(const DeepSeekYarnParams& yarn) noexcept {
    if (yarn.type != DeepSeekRopeScalingType::kYarn || yarn.factor <= 1.0f) {
        return 1.0f;
    }
    const float log_mult = (yarn.yarn_log_multiplier > 0.0f) ? yarn.yarn_log_multiplier : 0.1f;
    const float m_all    = (yarn.mscale_all_dim > 0.0f) ? yarn.mscale_all_dim : 1.0f;
    return log_mult * m_all * std::log(yarn.factor) + 1.0f;
}

inline float compute_mla_softmax_scale(const DeepSeekV3Config& cfg) noexcept {
    const float base_scale = 1.0f / std::sqrt(static_cast<float>(cfg.qk_head_dim()));
    const float mscale     = compute_yarn_mscale(cfg.yarn);
    return base_scale * mscale * mscale;
}

// ============================================================================
// Cap phat / Giai phong / Nen MLA Compressed KV Cache
// ============================================================================

bool allocate_mla_kv_cache(
    const DeepSeekV3Config& cfg,
    int                     max_seq_len,
    DeepSeekMlaKvCacheView& out_cache,
    std::string&            out_error
);

void free_mla_kv_cache(DeepSeekMlaKvCacheView& cache) noexcept;

// Nen in-place MLA KV Cache sau khi chon nhanh thang cuoc cua Speculative Tree (Chang 6)
bool compact_deepseek_mla_kv_cache(
    const DeepSeekMlaKvCacheView& kv_cache,
    int                           base_past_len,
    const int32_t*                d_accepted_nodes,
    int                           num_accepted,
    cudaStream_t                  stream
);

// ============================================================================
// Primitive CUDA Kernels (co the goi doc lap de kiem dinh tung buoc toan hoc)
// ============================================================================

bool launch_ds_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    int          rows,
    int          dim,
    float        eps,
    cudaStream_t stream
);

bool launch_ds_fp32_to_fp16(
    const float* d_in,
    __half*      d_out,
    int          num_elems,
    cudaStream_t stream
);

bool launch_ds_fp16_to_fp32(
    const __half* d_in,
    float*        d_out,
    int           num_elems,
    cudaStream_t  stream
);

// SwiGLU in-place: gate[i] = silu(gate[i]) * up[i]
bool launch_ds_swiglu_inplace(
    float*       d_gate,
    const float* d_up,
    int          num_elems,
    cudaStream_t stream
);

// YaRN Interleaved RoPE (GGML_ROPE_TYPE_NORM, cap (2i, 2i+1)) tren:
//  - phan q_pe [qk_nope..qk_nope+qk_rope-1] cua ca 128 Q heads trong d_q_full [B, 128, 192]
//  - phan k_pe [kv_lora..kv_lora+qk_rope-1] trong d_kv_a [B, 576]
// Dong thoi luong tu hoa c_kv_norm [B, 512] -> FP8 E4M3 va ghi (c_kv_fp8, c_kv_scale, k_pe_fp16) vao KV Cache.
bool launch_ds_yarn_rope_and_mla_kv_write(
    float*                        d_q_full,      // [B, num_heads * (qk_nope + qk_rope)] in-place update q_pe
    float*                        d_kv_a,        // [B, kv_lora_rank + qk_rope] in-place update k_pe
    const float*                  d_c_kv_norm,   // [B, kv_lora_rank] da qua attn_kv_a_norm
    const DeepSeekMlaKvCacheView& kv_cache,
    int                           layer_idx,
    int                           past_len,
    int                           batch_tokens,
    int                           num_heads,
    int                           qk_nope_dim,
    int                           qk_rope_dim,
    int                           kv_lora_rank,
    float                         rope_theta,
    const DeepSeekYarnParams&     yarn,
    const int32_t*                d_pos_ids,     // nullptr neu khong dung Tree Attention
    cudaStream_t                  stream
);

// MLA Compressed Attention (Online Softmax, 128 heads, khong bao gio mo rong KV ra 128 heads):
//   score(b, h, t) = softmax_scale * (dot(q_abs[b,h], c_kv[t]) + dot(q_pe[b,h], k_pe[t]))
//   o_latent[b, h] = sum_t softmax(score(b, h, t)) * c_kv[t]
bool launch_ds_mla_attention_fp8(
    const float*                     d_q_abs,       // [B, num_heads, kv_lora_rank (512)]
    const float*                     d_q_full,      // [B, num_heads, qk_nope + qk_rope (192)] (lay q_pe)
    const DeepSeekMlaKvCacheView&    kv_cache,
    float*                           d_o_latent,    // [B, num_heads, kv_lora_rank (512)]
    int                              layer_idx,
    int                              past_len,
    int                              batch_tokens,
    int                              num_heads,
    int                              qk_nope_dim,
    int                              qk_rope_dim,
    int                              kv_lora_rank,
    float                            softmax_scale,
    const DeepSeekTreeAttentionMeta* tree_meta,     // nullptr neu Causal thuong
    cudaStream_t                     stream
);

// DeepSeek-V3 Group-Limited Top-K Router:
//   1) z = ffn_gate_inp_f16 @ norm_h
//   2) s = sigmoid(z) (hoac softmax(z))
//   3) s_bias = s + d_router_bias
//   4) Chia num_experts (256) thanh n_group (8) nhom x 32 experts -> diem nhom = tong 2 gia tri s_bias lon nhat
//   5) Giu topk_group (4) nhom cao nhat (128 ung vien) -> chon Top-8 theo s_bias
//   6) Lay trong so goc s (khong bias), chuan hoa tong = 1.0 (neu norm_weights) va nhan routed_scale (2.5f)
bool launch_ds_router_group_limited_topk(
    const __half*      d_router_f16,    // [num_experts, hidden_dim]
    const float*       d_router_bias,   // [num_experts] (co the nullptr)
    const float*       d_ffn_norm,      // [B, hidden_dim]
    float*             d_logits_out,    // [B, num_experts] raw logits
    int32_t*           d_topk_ids_out,  // [B, top_k]
    float*             d_topk_w_out,    // [B, top_k]
    int                batch_tokens,
    int                hidden_dim,
    int                num_experts,
    int                top_k,
    int                n_group,
    int                topk_group,
    float              routed_scale,
    bool               norm_weights,
    DeepSeekGatingFunc gating_func,
    cudaStream_t       stream
);

// Nhan ma tran tong quat cho moi kieu quant GGUF cua DeepSeek-V3-671B:
//   Y[b, m] = alpha * dot(W[m, :], X[b, :]) + (add_residual ? Y[b, m] : 0)
// Ho tro: IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS,
//         Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q8_0, F16, BF16, F32.
bool launch_ds_quant_gemv_batch(
    uint8_t      quant_type,
    const void*  d_W,
    const float* d_X,
    float*       d_Y,
    int          out_rows,
    int          in_cols,
    int          batch_tokens,
    int          y_row_stride,  // >= out_rows (cho phep ghi vao lat LM Head hoac full row)
    float        alpha,
    bool         add_residual,
    cudaStream_t stream
);

// Giai nen ma tran quant [num_rows, in_cols] -> __half [num_rows, in_cols] (cho cuBLAS Tensor Core & MLA kv_b)
bool launch_ds_dequant_rows_to_fp16(
    uint8_t      quant_type,
    const void*  d_W,
    __half*      d_out_fp16,
    int          num_rows,
    int          in_cols,
    cudaStream_t stream
);

// Giai nen 1 hang token_embd da luong tu hoa -> FP32 [cols]
bool launch_ds_dequant_single_row_to_fp32(
    uint8_t      quant_type,
    const void*  d_quant_row,
    int          cols,
    float*       d_out_fp32,
    cudaStream_t stream
);

// ============================================================================
// DeepSeekV3LayerKernels: Bo dieu phoi tinh toan 61 layers + Aliased Scratchpad
//   - max_batch = 64 -> tong VRAM scratchpad ~70.5 MiB (nam gon trong 128 MiB budget)
//   - max_batch = 1  -> tong VRAM scratchpad ~17.2 MiB
// ============================================================================
class DeepSeekV3LayerKernels {
public:
    static constexpr int    kTensorCoreBatchThreshold = 16;
    static constexpr int    kMlaTcBatchThreshold      = 8;
    static constexpr int    kMlaHeadChunk             = 32; // 32 heads x 128 x 512 x 2B = 4.0 MiB (nam trong L2)
    static constexpr size_t kWeightTileHalfs          = 8ULL * 1024ULL * 1024ULL; // 16.0 MiB (__half)

    DeepSeekV3LayerKernels();
    ~DeepSeekV3LayerKernels();

    DeepSeekV3LayerKernels(const DeepSeekV3LayerKernels&) = delete;
    DeepSeekV3LayerKernels& operator=(const DeepSeekV3LayerKernels&) = delete;

    bool init(const DeepSeekV3Config& cfg, int max_batch_tokens, std::string& out_error);
    void free_workspace() noexcept;

    bool   is_initialized() const noexcept { return initialized_; }
    size_t workspace_bytes() const noexcept { return workspace_bytes_; }
    int    max_batch_tokens() const noexcept { return max_batch_; }

    // 1. Nua dau 1 layer (chay cho ca 61 layers L0..L60):
    //    attn_norm -> q_a -> q_a_norm -> q_b -> kv_a_mqa -> kv_a_norm
    //    -> YaRN Interleaved RoPE + FP8/FP16 MLA KV Write
    //    -> Weight Absorption (q_nope @ W_UK) -> MLA Compressed Attention
    //    -> Value Projection (o_latent @ W_UV^T) -> attn_output + Residual -> d_hidden
    bool forward_mla_attention(
        const DeepSeekLayerHotView&      hot_w,
        float*                           d_hidden, // [B, 7168] in-place residual update
        const DeepSeekMlaKvCacheView&    kv_cache,
        int                              layer_idx,
        int                              past_len,
        int                              batch_tokens,
        cudaStream_t                     stream,
        const DeepSeekTreeAttentionMeta* tree_meta = nullptr
    );

    // 2. Dense FFN cho 3 lop dau L0, L1, L2 (inter = 18432):
    //    ffn_norm -> gate/up -> SwiGLU -> down + Residual -> d_hidden
    //    (Luu y: voi lop Dense spillover, goi sau khi da stage_dense_ffn_async!)
    bool forward_dense_ffn(
        const DeepSeekLayerHotView& ffn_w,
        float*                      d_hidden, // [B, 7168] in-place residual update
        int                         batch_tokens,
        cudaStream_t                stream
    );

    // 3. Chuan bi FFN MoE cho L3..L60:
    //    ffn_norm(d_hidden) -> luu vao d_norm_ -> Group-Limited Sigmoid Top-8 Router -> out_router
    bool forward_moe_prep_and_router(
        const DeepSeekLayerHotView& hot_w,
        const float*                d_hidden, // [B, 7168]
        int                         batch_tokens,
        DeepSeekRouterOutputView&   out_router,
        cudaStream_t                stream
    );

    // 4. Shared Expert thuong truc (L3..L60, inter = 2048):
    //    Dung san d_norm_ tu buoc 3 -> SwiGLU(gate_shexp, up_shexp) -> down_shexp + Residual -> d_hidden
    bool forward_shared_expert(
        const DeepSeekLayerHotView& hot_w,
        float*                      d_hidden, // [B, 7168] in-place residual update
        int                         batch_tokens,
        cudaStream_t                stream
    );

    // 5a. Routed Expert sieu nhanh cho Decode B = 1:
    //     Dung san d_norm_ -> routing_weight * down(silu(gate(norm)) * up(norm)) cong thang vao d_hidden
    bool forward_routed_expert_decode1(
        const DsExpertSliceView& slices,
        uint8_t                  qtype_gate,
        uint8_t                  qtype_up,
        uint8_t                  qtype_down,
        float                    routing_weight,
        float*                   d_hidden, // [1, 7168]
        cudaStream_t             stream
    );

    // 5b. Routed Expert tong quat cho M_e = 1..B tokens (Prefill & Speculative Tree):
    //     Gather tu d_norm_ -> gate/up -> SwiGLU -> down -> Scatter Weighted Add vao d_hidden
    bool forward_routed_expert_grouped(
        const DsExpertSliceView& slices,
        uint8_t                  qtype_gate,
        uint8_t                  qtype_up,
        uint8_t                  qtype_down,
        const int32_t*           d_token_indices, // [num_routed] trong [0..B-1]
        const float*             d_token_weights, // [num_routed]
        int                      num_routed,
        float*                   d_hidden,        // [B, 7168]
        cudaStream_t             stream
    );

    // 6. Chuan hoa cuoi mo hinh (output_norm) len d_norm_
    bool forward_final_norm(
        const float* d_hidden,      // [B, 7168]
        const float* d_output_norm, // [7168]
        int          batch_tokens,
        cudaStream_t stream
    );

    // 7. Chieu 1 lat LM Head [chunk_rows, 7168] tu d_norm_ -> d_logits_chunk
    bool forward_lm_head_chunk(
        uint8_t      lm_head_qtype,
        const void*  d_lm_head_chunk,
        int          chunk_rows,
        int          batch_tokens,
        float*       d_logits_chunk,
        int          logits_row_stride, // == vocab_size (hoac chunk_rows neu B == 1)
        cudaStream_t stream
    );

    // 8. Giai nen 1 hang token_embd -> FP32 [hidden_dim]
    bool dequant_single_row_to_fp32(
        uint8_t      qtype,
        const void*  d_quant_row,
        int          cols,
        float*       d_out_fp32,
        cudaStream_t stream
    );

    // Con tro truy cap buffer trung gian (phuc vu verify_ch3_ds671b_layers)
    const float*   d_norm_buf() const noexcept { return d_norm_; }
    const float*   d_q_full_buf() const noexcept { return d_q_full_; }
    const float*   d_c_kv_norm_buf() const noexcept { return d_c_kv_norm_; }
    const float*   d_q_abs_buf() const noexcept { return d_q_abs_; }
    const float*   d_o_latent_buf() const noexcept { return d_o_latent_; }
    const float*   d_attn_out_buf() const noexcept { return d_attn_out_; }
    const float*   d_router_logits_buf() const noexcept { return d_router_logits_; }
    const int32_t* d_topk_ids_buf() const noexcept { return d_topk_ids_; }
    const float*   d_topk_weights_buf() const noexcept { return d_topk_weights_; }

private:
    bool gemm_dispatch(
        uint8_t      quant_type,
        const void*  d_W,
        const float* d_X_fp32,
        float*       d_Y_fp32,
        int          out_rows,
        int          in_cols,
        int          batch_tokens,
        int          y_row_stride,
        float        alpha,
        bool         add_residual,
        cudaStream_t stream
    );

    bool gemm_tensorcore_tiled(
        uint8_t       quant_type,
        const void*   d_W,
        const __half* d_X_fp16,
        float*        d_Y_fp32,
        int           out_rows,
        int           in_cols,
        int           batch_tokens,
        int           y_row_stride,
        float         alpha,
        bool          add_residual,
        cudaStream_t  stream
    );

    // Weight Absorption: q_abs[B, 128, 512] = q_nope[B, 128, 128] @ W_UK
    bool run_mla_q_absorb(
        const DeepSeekLayerHotView& hot_w,
        int                         batch_tokens,
        cudaStream_t                stream
    );

    // Value Projection: attn_out[B, 128, 128] = o_latent[B, 128, 512] @ W_UV^T
    bool run_mla_v_project(
        const DeepSeekLayerHotView& hot_w,
        int                         batch_tokens,
        cudaStream_t                stream
    );

    bool             initialized_     = false;
    DeepSeekV3Config cfg_{};
    int              max_batch_       = 0;
    size_t           workspace_bytes_ = 0ULL;
    cublasHandle_t   cublas_handle_   = nullptr;
    void*            d_workspace_raw_ = nullptr;

    // Permanent (non-aliased) workspace buffers
    float*           d_norm_          = nullptr; // [B, hidden_dim]
    __half*          d_tc_act_fp16_   = nullptr; // [B, max(hidden, dense_inter, num_heads*v_dim)]
    __half*          d_tc_w_tile_     = nullptr; // 8M halfs = 16.0 MiB (TC tile & MLA kv_b tile)
    float*           d_router_logits_ = nullptr; // [B, num_experts]
    int32_t*         d_topk_ids_      = nullptr; // [B, top_k]
    float*           d_topk_weights_  = nullptr; // [B, top_k]

    // Aliased Pool (chia se giua MLA Attention, Dense FFN, va MoE Experts)
    uint8_t*         d_aliased_pool_  = nullptr;

    // Phase A: MLA Attention aliases
    float*           d_q_a_           = nullptr; // [B, q_lora_rank (1536)]
    float*           d_q_full_        = nullptr; // [B, num_heads * qk_head_dim (24576)]
    float*           d_kv_a_          = nullptr; // [B, kv_lora_rank + qk_rope (576)]
    float*           d_c_kv_norm_     = nullptr; // [B, kv_lora_rank (512)]
    float*           d_q_abs_         = nullptr; // [B, num_heads * kv_lora_rank (65536)]
    float*           d_o_latent_      = nullptr; // [B, num_heads * kv_lora_rank (65536)]
    float*           d_attn_out_      = nullptr; // [B, num_heads * v_head_dim (16384)]
    __half*          d_mla_tc_a_      = nullptr; // [kMlaHeadChunk, B, kv_lora_rank]
    float*           d_mla_tc_c_      = nullptr; // [kMlaHeadChunk, B, kv_lora_rank]

    // Phase B: Dense FFN aliases (L0..L2)
    float*           d_dense_gate_    = nullptr; // [B, dense_inter_dim (18432)]
    float*           d_dense_up_      = nullptr; // [B, dense_inter_dim (18432)]

    // Phase C: Shared & Routed MoE Expert aliases (L3..L60)
    float*           d_exp_in_        = nullptr; // [B, hidden_dim (7168)]
    float*           d_exp_gate_      = nullptr; // [B, moe_inter_dim (2048)]
    float*           d_exp_up_        = nullptr; // [B, moe_inter_dim (2048)]
    float*           d_exp_down_      = nullptr; // [B, hidden_dim (7168)]
};

} // namespace vortex::deepseek::kernels
