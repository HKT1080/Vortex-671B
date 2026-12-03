#pragma once

#include "kernels/gguf_quants.cuh"
#include "kernels/layer_executor.hpp"
#include "memory/expert_vram_ring.hpp"
#include "memory/static_hot_weights.hpp"
#include "vortex_moe_contracts.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace vortex::moe::kernels {

inline constexpr int kMaxMoeBatchTokens = 256; // Ho tro Chunked Prefill & Speculative Tree <= 256
inline constexpr int kMoeTreeMaskWords  = 4;   // 4 x uint64_t = 256 bits/node

// Layout KV Cache FP8 E4M3 cho Qwen3-MoE:
//   k_cache / v_cache : [num_layers, max_seq_len, num_kv_heads, head_dim] (__nv_fp8_e4m3)
//   k_scales / v_scales: [num_layers, max_seq_len, num_kv_heads] (__half)
struct Qwen3Fp8KvCacheView {
    __nv_fp8_e4m3* k_cache      = nullptr;
    __nv_fp8_e4m3* v_cache      = nullptr;
    __half*        k_scales     = nullptr;
    __half*        v_scales     = nullptr;
    int            num_layers   = 0;
    int            max_seq_len  = 0;
    int            num_kv_heads = 4;
    int            head_dim     = 128;
};

struct Qwen3TreeAttentionMeta {
    const int32_t*  d_pos_ids   = nullptr; // [B] vi tri RoPE tuyet doi: past_len + depth[b]
    const uint64_t* d_tree_mask = nullptr; // [B * 4] bit j = 1 <=> j la to tien cua b hoac j == b
};

struct Qwen3RouterOutputView {
    const int32_t* d_topk_ids     = nullptr; // [B, top_k]
    const float*   d_topk_weights = nullptr; // [B, top_k]
    const float*   d_logits       = nullptr; // [B, num_experts]
};

// ============================================================================
// Primitive CUDA Kernels (co the goi doc lap de kiem dinh tung buoc toan hoc)
// ============================================================================

bool launch_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    int          rows,
    int          dim,
    float        eps,
    cudaStream_t stream
);

bool launch_fp32_to_fp16(
    const float* d_in,
    __half*      d_out,
    int          num_elems,
    cudaStream_t stream
);

bool launch_fp16_to_fp32(
    const __half* d_in,
    float*        d_out,
    int           num_elems,
    cudaStream_t  stream
);

bool launch_quantize_fp32_to_q8_k(
    const float*                d_in,
    vortex::kernels::block_q8_K* d_out,
    int                         rows,
    int                         cols,
    cudaStream_t                stream
);

// Per-Head RMSNorm doc lap (dung rieng de doi chieu QK-Norm truoc RoPE)
bool launch_per_head_rmsnorm_inplace(
    float*       d_qk,
    const float* d_head_weight, // [head_dim] dung chung cho moi head
    int          batch_tokens,
    int          num_heads,
    int          head_dim,
    float        eps,
    cudaStream_t stream
);

// NeoX Half-Split RoPE doc lap (x[i], x[i + head_dim/2])
bool launch_neox_rope_inplace(
    float*         d_qk,
    int            batch_tokens,
    int            num_heads,
    int            head_dim,
    int            past_len,
    float          rope_theta,
    const int32_t* d_pos_ids, // nullptr -> past_len + b
    cudaStream_t   stream
);

// Kernel hop nhat cho duong suy luan chinh:
// Per-Head QK-Norm -> NeoX Half-Split RoPE -> Luong tu hoa & ghi K, V vao FP8 KV Cache
// Dong thoi ghi Q, K da qua Norm+RoPE tro lai d_q, d_k.
bool launch_fused_qknorm_neox_rope_fp8_kv(
    float*                     d_q,           // [B, num_q_heads * head_dim]
    float*                     d_k,           // [B, num_kv_heads * head_dim]
    const float*               d_v,           // [B, num_kv_heads * head_dim]
    const float*               d_q_norm_w,    // [head_dim] FP32
    const float*               d_k_norm_w,    // [head_dim] FP32
    const Qwen3Fp8KvCacheView& kv_cache,
    int                        layer_idx,
    int                        past_len,
    int                        batch_tokens,
    int                        num_q_heads,
    int                        num_kv_heads,
    int                        head_dim,
    float                      rms_eps,
    float                      rope_theta,
    const int32_t*             d_pos_ids,     // nullptr neu khong dung Tree Attention
    cudaStream_t               stream
);

// GQA Attention (ho tro 16:1, 64 Q / 4 KV, head_dim = 128) doc FP8 KV Cache
// Ho tro Decode (B=1), Causal Prefill va 256-bit Speculative Tree Mask
bool launch_gqa_attention_fp8(
    const float*                  d_q,        // [B, num_q_heads * head_dim]
    const Qwen3Fp8KvCacheView&    kv_cache,
    float*                        d_attn_out, // [B, num_q_heads * head_dim]
    int                           layer_idx,
    int                           past_len,
    int                           batch_tokens,
    int                           num_q_heads,
    int                           num_kv_heads,
    int                           head_dim,
    const Qwen3TreeAttentionMeta* tree_meta,  // nullptr neu Causal thuong
    cudaStream_t                  stream
);

// Nen in-place FP8 KV Cache cho Qwen3-MoE (num_kv_heads linh hoat, chuan bi cho Chang 6 Tree)
bool compact_qwen3_fp8_kv_cache(
    const Qwen3Fp8KvCacheView& kv_cache,
    int                        base_past_len,
    const int32_t*             d_accepted_nodes,
    int                        num_accepted,
    cudaStream_t               stream
);

// MoE Router: F32/F16 GEMV [num_experts, hidden_dim] + Top-K Softmax (norm_topk_prob = true/false)
bool launch_moe_router_topk(
    const void*  d_router_w,     // [num_experts, hidden_dim]
    uint8_t      router_qtype,   // kQuantF32 hoac kQuantF16
    const float* d_ffn_norm,     // [B, hidden_dim]
    float*       d_logits_out,   // [B, num_experts]
    int32_t*     d_topk_ids_out, // [B, top_k]
    float*       d_topk_w_out,   // [B, top_k]
    int          batch_tokens,
    int          hidden_dim,
    int          num_experts,
    int          top_k,
    bool         norm_topk_prob,
    cudaStream_t stream
);

// ============================================================================
// Qwen3MoeLayerKernels: Lop dieu phoi toan hoc & Scratchpad (< 48 MiB VRAM)
// ============================================================================

class Qwen3MoeLayerKernels {
public:
    static constexpr int    kTensorCoreBatchThreshold = 16;
    static constexpr size_t kWeightTileHalfs          = 8ULL * 1024ULL * 1024ULL; // 16 MiB (__half)

    Qwen3MoeLayerKernels();
    ~Qwen3MoeLayerKernels();

    Qwen3MoeLayerKernels(const Qwen3MoeLayerKernels&) = delete;
    Qwen3MoeLayerKernels& operator=(const Qwen3MoeLayerKernels&) = delete;

    bool init(const Qwen3MoeConfig& cfg, int max_batch_tokens, std::string& out_error);
    void free_workspace() noexcept;

    bool   is_initialized() const noexcept { return initialized_; }
    size_t workspace_bytes() const noexcept { return workspace_bytes_; }
    int    max_batch_tokens() const noexcept { return max_batch_; }

    // Nua dau 1 layer Qwen3-MoE:
    //   1. attn_norm -> Q/K/V -> Fused QK-Norm + NeoX RoPE + FP8 KV Write
    //   2. GQA-16 Attention -> Wo + Residual -> d_hidden
    //   3. ffn_norm -> d_norm (+ quantize d_q8_ffn_norm neu B < 16)
    //   4. Router F32 [128, 4096] -> Top-8 Softmax -> out_router
    bool forward_attention_and_router(
        const LayerHotWeightsView&    hot_w,
        const void*                   d_attn_base, // hot_w.d_attn_base hoac staging slot neu spillover
        float*                        d_hidden,    // [B, hidden_dim] in-place update sau Attn residual
        const Qwen3Fp8KvCacheView&    kv_cache,
        int                           layer_idx,
        int                           past_len,
        int                           batch_tokens,
        Qwen3RouterOutputView&        out_router,
        cudaStream_t                  stream,
        const Qwen3TreeAttentionMeta* tree_meta = nullptr
    );

    // Duong sieu nhanh cho Decode B = 1: tinh 1 expert da nam tren VRAM Ring va cong
    // routing_weight * down(silu(gate(x)) * up(x)) thang vao d_hidden [1, hidden_dim].
    // Yeu cau da goi forward_attention_and_router() truoc do de co san d_q8_ffn_norm_.
    bool forward_expert_decode1(
        const VramExpertSliceView& expert_slices,
        uint8_t                    type_gate,
        uint8_t                    type_up,
        uint8_t                    type_down,
        float                      routing_weight,
        float*                     d_hidden, // [1, hidden_dim]
        cudaStream_t               stream
    );

    // Duong tong quat cho M_e = 1..B tokens (Speculative Micro-Batch & Chunked Prefill):
    //   - M_e < 16  : Gather -> Q8_K -> __dp4a micro-tile (<= 8) -> SwiGLU -> __dp4a -> Scatter Weighted Add
    //   - M_e >= 16 : Gather -> FP16 -> Dequant FP16 + cublasGemmEx TC -> SwiGLU FP16 -> TC -> Scatter Weighted Add
    bool forward_expert_grouped(
        const VramExpertSliceView& expert_slices,
        uint8_t                    type_gate,
        uint8_t                    type_up,
        uint8_t                    type_down,
        const int32_t*             d_token_indices, // [num_routed] trong [0..B-1]
        const float*               d_token_weights, // [num_routed]
        int                        num_routed,
        float*                     d_hidden,        // [B, hidden_dim]
        cudaStream_t               stream
    );

    // Chuan hoa cuoi mo hinh (output_norm) len d_norm_
    bool forward_final_norm(
        const float* d_hidden,      // [B, hidden_dim]
        const float* d_output_norm, // [hidden_dim]
        int          batch_tokens,
        cudaStream_t stream
    );

    // Chieu 1 lat trong so LM Head [chunk_rows, hidden_dim] tu d_norm_ -> d_logits_chunk [B, chunk_rows]
    // Ho tro stream tung lat LM Head tu Pinned RAM o cuoi layer 93.
    bool forward_lm_head_chunk(
        uint8_t      lm_head_qtype,
        const void*  d_lm_head_chunk,
        int          chunk_rows,
        int          batch_tokens,
        float*       d_logits_chunk, // [B, chunk_rows] (hoac offset trong [B, vocab_size] neu B==1)
        cudaStream_t stream
    );

    // Chuyen 1 hang token_embd da luong tu hoa (tren device) -> vector FP32 [hidden_dim]
    bool dequant_single_row_to_fp32(
        uint8_t      qtype,
        const void*  d_quant_row,
        int          cols,
        float*       d_out_fp32,
        cudaStream_t stream
    );

    // Con tro truy cap buffer trung gian (phuc vu kiem dinh tung buoc o verify_ch3_moe_layer0)
    const float*   d_norm_buf() const noexcept { return d_norm_; }
    const float*   d_q_buf() const noexcept { return d_q_; }
    const float*   d_k_buf() const noexcept { return d_k_; }
    const float*   d_v_buf() const noexcept { return d_v_; }
    const float*   d_attn_out_buf() const noexcept { return d_attn_out_; }
    const float*   d_router_logits_buf() const noexcept { return d_router_logits_; }
    const int32_t* d_topk_ids_buf() const noexcept { return d_topk_ids_; }
    const float*   d_topk_weights_buf() const noexcept { return d_topk_weights_; }

private:
    bool gemm_kquant_dp4a_chunked(
        uint8_t                            quant_type,
        const void*                        d_W,
        const vortex::kernels::block_q8_K* d_X_q8,
        float*                             d_Y,
        int                                out_rows,
        int                                in_cols,
        int                                batch_tokens,
        bool                               add_residual,
        cudaStream_t                       stream
    );

    bool gemm_kquant_tensorcore(
        uint8_t       quant_type,
        const void*   d_W,
        const __half* d_X_fp16,
        float*        d_Y,
        int           out_rows,
        int           in_cols,
        int           batch_tokens,
        bool          add_residual,
        cudaStream_t  stream
    );

    bool           initialized_     = false;
    Qwen3MoeConfig cfg_{};
    int            max_batch_       = 0;
    size_t         workspace_bytes_ = 0ULL;
    cublasHandle_t cublas_handle_   = nullptr;

    void*          d_workspace_raw_ = nullptr;

    // Cac vung nho tach biet (tong ~46.1 MiB cho max_batch = 256)
    float*                       d_norm_          = nullptr; // [B, 4096] FP32 (4.00 MiB)
    vortex::kernels::block_q8_K* d_q8_ffn_norm_   = nullptr; // [B, 16] Q8_K (1.14 MiB)
    vortex::kernels::block_q8_K* d_q8_exp_in_     = nullptr; // [B, 16] Q8_K (1.14 MiB)
    vortex::kernels::block_q8_K* d_q8_attn_o_     = nullptr; // [B, 32] Q8_K (2.28 MiB)
    vortex::kernels::block_q8_K* d_q8_exp_inter_  = nullptr; // [B, 6]  Q8_K (0.43 MiB)
    __half*                      d_tc_act_fp16_   = nullptr; // [B, 8192] FP16 (4.00 MiB)
    __half*                      d_tc_w_tile_     = nullptr; // 8M halfs (16.00 MiB)
    float*                       d_router_logits_ = nullptr; // [B, 128] FP32 (0.125 MiB)
    int32_t*                     d_topk_ids_      = nullptr; // [B, 8] int32
    float*                       d_topk_weights_  = nullptr; // [B, 8] float

    // Vung nho dung chung (Aliased) giua Attention (17 MiB) va MoE Expert (7 MiB)
    uint8_t*                     d_aliased_pool_  = nullptr; // 17.00 MiB
    // Alias cho Attention:
    float*                       d_q_             = nullptr; // [B, 8192] (8.00 MiB)
    float*                       d_k_             = nullptr; // [B, 512]  (0.50 MiB)
    float*                       d_v_             = nullptr; // [B, 512]  (0.50 MiB)
    float*                       d_attn_out_      = nullptr; // [B, 8192] (8.00 MiB)
    // Alias cho MoE Expert (vong doi tach biet 100% voi Attention):
    float*                       d_exp_gate_      = nullptr; // [B, 1536] (1.50 MiB)
    float*                       d_exp_up_        = nullptr; // [B, 1536] (1.50 MiB)
    float*                       d_exp_down_      = nullptr; // [B, 4096] (4.00 MiB)
};

} // namespace vortex::moe::kernels
