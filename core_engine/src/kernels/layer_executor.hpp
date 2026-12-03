#pragma once

#include "kernels/gguf_quants.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace vortex::kernels {

bool launch_kquant_gemm(
    uint8_t           quant_type,
    const void*       d_W,
    const block_q8_K* d_X,
    float*            d_Y,
    int               out_rows,
    int               num_k_blocks,
    int               batch_tokens,
    bool              add_residual,
    cudaStream_t      stream
);

// Dequant 1 tile trong so K-Quant -> FP16 tren GPU (dung chung cho LayerExecutor & Draft 3B)
bool launch_dequant_kquant_to_fp16(
    uint8_t      quant_type,
    const void*  d_W_tile_src,
    __half*      d_out_fp16,
    int          tile_rows,
    int          num_k_blocks,
    cudaStream_t stream
);

// Nen in-place KV Cache FP8 (don ca k_cache, v_cache, k_scales, v_scales tu [L + n_i] -> [L + i])
// Yeu cau: d_accepted_nodes[0] == 0, tang dan nghiem ngat (n_i >= i)
bool compact_fp8_kv_cache(
    const Fp8KvCacheView& kv_cache,
    int                   num_layers,
    int                   base_past_len,
    const int32_t*        d_accepted_nodes,
    int                   num_accepted,
    cudaStream_t          stream
);

class LayerExecutor {
public:
    // batch_tokens < 16: dung __dp4a micro-tile; >= 16: dequant FP16 tile + cublasGemmEx Tensor Core
    static constexpr int    kTensorCoreBatchThreshold = 16;
    static constexpr size_t kWeightTileHalfs          = 8ULL * 1024ULL * 1024ULL; // 16 MiB (__half)

    LayerExecutor();
    ~LayerExecutor();

    LayerExecutor(const LayerExecutor&) = delete;
    LayerExecutor& operator=(const LayerExecutor&) = delete;
    LayerExecutor(LayerExecutor&&) = delete;
    LayerExecutor& operator=(LayerExecutor&&) = delete;

    bool init_workspace(int max_batch_tokens = kMaxBatchTokens);
    void free_workspace();

    bool forward_layer(
        const void*           d_layer_weights_base,
        float*                d_hidden,
        const Fp8KvCacheView& kv_cache,
        int                   layer_idx,
        int                   past_len,
        int                   batch_tokens,
        cudaStream_t          stream
    );

    bool forward_layer_dynamic(
        const void*              d_layer_weights_base,
        const LayerLayoutDesc&   layout,
        float*                   d_hidden,
        const Fp8KvCacheView&    kv_cache,
        int                      layer_idx,
        int                      past_len,
        int                      batch_tokens,
        cudaStream_t             stream,
        const TreeAttentionMeta* tree_meta = nullptr
    );

    size_t get_workspace_bytes() const { return workspace_bytes_ + tc_workspace_bytes_; }

private:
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

    bool           initialized_;
    int            max_batch_;
    size_t         workspace_bytes_;
    size_t         tc_workspace_bytes_;
    cublasHandle_t cublas_handle_;

    // Scratchpad __dp4a (batch_tokens < 16, micro-tile <= 8) ~3.13 MiB
    void*       d_workspace_raw_;
    float*      d_norm_;
    block_q8_K* d_q8_hidden_;
    float*      d_q_;
    float*      d_k_;
    float*      d_v_;
    float*      d_attn_out_;
    float*      d_proj_out_;
    float*      d_gate_;
    float*      d_up_;
    block_q8_K* d_q8_ffn_;

    // Scratchpad Tensor Core FP16 (batch_tokens <= 256, Alias Attention vao d_tc_gate_ -> chi 86.0 MiB)
    void*   d_tc_workspace_raw_;
    float*  d_tc_gate_;      // [256, 28672] FP32 (28.0 MiB) - chia se vung nho voi q/k/v/attn_out (18.0 MiB)
    float*  d_tc_up_;        // [256, 28672] FP32 (28.0 MiB)
    __half* d_tc_ffn_fp16_;  // [256, 28672] FP16 (14.0 MiB) - chia se voi d_tc_act_fp16_ (4.0 MiB)
    __half* d_tc_w_tile_;    // Tile trong so da dequant sang FP16 (16.0 MiB)

    // Con tro Alias (khong chiem them VRAM, vong doi Attention & FFN tach biet 100%)
    float*  d_tc_q_;         // Alias trong d_tc_gate_: [256, 8192] FP32 (8.0 MiB)
    float*  d_tc_k_;         // Alias trong d_tc_gate_: [256, 1024] FP32 (1.0 MiB)
    float*  d_tc_v_;         // Alias trong d_tc_gate_: [256, 1024] FP32 (1.0 MiB)
    float*  d_tc_attn_out_;  // Alias trong d_tc_gate_: [256, 8192] FP32 (8.0 MiB)
    __half* d_tc_act_fp16_;  // Alias vao d_tc_ffn_fp16_: [256, 8192] FP16 (4.0 MiB)
};

} // namespace vortex::kernels