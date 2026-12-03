#include "kernels/qwen3_moe_kernels.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <sstream>

namespace vortex::moe::kernels {

namespace {

inline constexpr int   kWarpSize       = 32;
inline constexpr float kFp8E4M3Max     = 448.0f;
inline constexpr float kFp8ScaleFloor  = 1e-5f; // Giu trong pham vi FP16 an toan (khong underflow thanh 0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : -FLT_MAX;
    if (warp == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ bool is_tree_token_visible(
    const uint64_t* __restrict__ tree_mask,
    int                          query_idx,
    int                          key_idx
) {
    const int word = key_idx >> 6;
    const int bit  = key_idx & 63;
    return ((tree_mask[query_idx * kMoeTreeMaskWords + word] >> bit) & 1ULL) != 0ULL;
}

// ============================================================================
// 1. RMSNorm (dim = 4096, 1 block / row, 256 threads)
// ============================================================================

__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__       out,
    int                       dim,
    float                     eps
) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const float* x_row   = x   + static_cast<size_t>(row) * dim;
    float*       out_row = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }

    const float total_sq = block_reduce_sum_256(sum_sq, smem);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_row[i] = x_row[i] * inv_rms * w[i];
    }
}

// ============================================================================
// 2. FP32 <-> FP16 Conversion & Gather Helpers
// ============================================================================

__global__ void fp32_to_fp16_kernel(
    const float* __restrict__ in,
    __half* __restrict__      out,
    int                       n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half_rn(in[idx]);
    }
}

__global__ void fp16_to_fp32_kernel(
    const __half* __restrict__ in,
    float* __restrict__        out,
    int                        n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __half2float(in[idx]);
    }
}

__global__ void gather_rows_to_fp16_kernel(
    const float* __restrict__   src,
    const int32_t* __restrict__ token_indices,
    __half* __restrict__        dst_fp16,
    int                         cols
) {
    const int m   = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        const int tok = token_indices[m];
        dst_fp16[static_cast<size_t>(m) * cols + col] =
            __float2half_rn(src[static_cast<size_t>(tok) * cols + col]);
    }
}

// ============================================================================
// 3. Quantize FP32 -> block_q8_K (truc tiep & ket hop Gather / SwiGLU)
// ============================================================================

__device__ __forceinline__ void write_block_q8_k_256(
    float                        val,
    vortex::kernels::block_q8_K& dst_blk,
    float*                       smem
) {
    const int tid = threadIdx.x;
    const float amax = block_reduce_max_256(fabsf(val), smem);

    const float d      = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float iscale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q = __float2int_rn(val * iscale);
    q = max(-127, min(127, q));
    dst_blk.qs[tid] = static_cast<int8_t>(q);

    // Tinh bsums[0..15]: moi nhom 16 threads lien tiep trong cung warp
    int gsum = q;
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 8);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 4);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 2);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 1);

    if ((tid & 15) == 0) {
        dst_blk.bsums[tid >> 4] = static_cast<int16_t>(gsum);
    }
    if (tid == 0) {
        dst_blk.d = d;
    }
}

__global__ void quantize_fp32_to_q8_k_kernel(
    const float* __restrict__                in,
    vortex::kernels::block_q8_K* __restrict__ out,
    int                                      num_k_blocks
) {
    __shared__ float smem[8];
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // 0..255

    const size_t in_idx = (static_cast<size_t>(row) * num_k_blocks + blk) * vortex::kernels::QK_K + tid;
    const float  val    = in[in_idx];

    write_block_q8_k_256(val, out[static_cast<size_t>(row) * num_k_blocks + blk], smem);
}

__global__ void gather_and_quantize_q8_k_kernel(
    const float* __restrict__                src,
    const int32_t* __restrict__              token_indices,
    vortex::kernels::block_q8_K* __restrict__ out,
    int                                      num_k_blocks
) {
    __shared__ float smem[8];
    const int m   = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // 0..255

    const int    tok    = token_indices[m];
    const size_t in_idx = (static_cast<size_t>(tok) * num_k_blocks + blk) * vortex::kernels::QK_K + tid;
    const float  val    = src[in_idx];

    write_block_q8_k_256(val, out[static_cast<size_t>(m) * num_k_blocks + blk], smem);
}

__global__ void swiglu_and_quantize_q8_k_kernel(
    const float* __restrict__                gate,
    const float* __restrict__                up,
    vortex::kernels::block_q8_K* __restrict__ out_q8,
    int                                      num_k_blocks
) {
    __shared__ float smem[8];
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // 0..255

    const size_t idx = (static_cast<size_t>(row) * num_k_blocks + blk) * vortex::kernels::QK_K + tid;
    const float  val = silu_f32(gate[idx]) * up[idx];

    write_block_q8_k_256(val, out_q8[static_cast<size_t>(row) * num_k_blocks + blk], smem);
}

__global__ void swiglu_to_fp16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__      out_fp16,
    int                       num_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elems) {
        out_fp16[idx] = __float2half_rn(silu_f32(gate[idx]) * up[idx]);
    }
}

// ============================================================================
// 4. Per-Head QK-Norm, NeoX Half-Split RoPE & Fused FP8 KV Write
// ============================================================================

// Quy tac toan hoc #1: Per-Head RMSNorm doc lap (head_dim = 128, 1 block / (head, token))
__global__ void per_head_rmsnorm_inplace_kernel(
    float* __restrict__       qk,
    const float* __restrict__ head_w,
    int                       num_heads,
    int                       head_dim,
    float                     eps
) {
    __shared__ float smem[4];
    const int head = blockIdx.x;
    const int tok  = blockIdx.y;
    const int d    = threadIdx.x; // 0..head_dim-1 (128 threads = 4 warps)

    float* ptr = qk + (static_cast<size_t>(tok) * num_heads + head) * head_dim;
    const float v = (d < head_dim) ? ptr[d] : 0.0f;

    float wsum = warp_reduce_sum(v * v);
    if ((d & 31) == 0) smem[d >> 5] = wsum;
    __syncthreads();

    float total_sq = 0.0f;
    if (d < 4) total_sq = smem[d];
    if (d < 32) {
        total_sq = warp_reduce_sum(total_sq);
        if (d == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (d < head_dim) {
        ptr[d] = v * smem[0] * head_w[d];
    }
}

// Quy tac toan hoc #2: NeoX Half-Split RoPE doc lap (ghep cap i va i + head_dim/2)
__global__ void neox_rope_inplace_kernel(
    float* __restrict__         qk,
    int                         num_heads,
    int                         head_dim,
    int                         past_len,
    float                       rope_theta,
    const int32_t* __restrict__ d_pos_ids
) {
    const int head     = blockIdx.x;
    const int tok      = blockIdx.y;
    const int half_dim = head_dim >> 1;
    const int i        = threadIdx.x; // 0..half_dim-1
    if (i >= half_dim) return;

    const int pos = (d_pos_ids != nullptr) ? d_pos_ids[tok] : (past_len + tok);

    // Dung double cho pow() de dam bao chinh xac tuyet doi voi rope_theta = 5,000,000.0
    const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
    const double angle    = static_cast<double>(pos) * pow(static_cast<double>(rope_theta), exponent);
    const float  c        = static_cast<float>(cos(angle));
    const float  s        = static_cast<float>(sin(angle));

    float* ptr = qk + (static_cast<size_t>(tok) * num_heads + head) * head_dim;
    const float x0 = ptr[i];
    const float x1 = ptr[i + half_dim];
    ptr[i]            = x0 * c - x1 * s;
    ptr[i + half_dim] = x0 * s + x1 * c;
}

// Kernel hop nhat: QK-Norm -> NeoX RoPE -> FP8 E4M3 KV Cache Write
// Grid: (num_q_heads + num_kv_heads, B), Block: 128 threads (= head_dim)
__global__ void fused_qknorm_neox_rope_fp8_kv_kernel(
    float* __restrict__         d_q,
    float* __restrict__         d_k,
    const float* __restrict__   d_v,
    const float* __restrict__   d_q_norm_w,
    const float* __restrict__   d_k_norm_w,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    __half* __restrict__        k_scales,
    __half* __restrict__        v_scales,
    int                         layer_idx,
    int                         max_seq_len,
    int                         past_len,
    int                         num_q_heads,
    int                         num_kv_heads,
    int                         head_dim,
    float                       rms_eps,
    float                       rope_theta,
    const int32_t* __restrict__ d_pos_ids
) {
    __shared__ float s_head[128];
    __shared__ float s_reduce[4];

    const int h_global = blockIdx.x;
    const int tok      = blockIdx.y;
    const int d        = threadIdx.x; // 0..127 (head_dim == 128)
    const int half_dim = head_dim >> 1;
    const int lane     = d & 31;
    const int warp     = d >> 5;

    const int rope_pos = (d_pos_ids != nullptr) ? d_pos_ids[tok] : (past_len + tok);
    const int kv_slot  = past_len + tok;

    if (h_global < num_q_heads) {
        // --- Nhanh Q-Head: QK-Norm -> NeoX RoPE -> ghi in-place d_q ---
        float* q_ptr = d_q + (static_cast<size_t>(tok) * num_q_heads + h_global) * head_dim;
        const float q_raw = q_ptr[d];

        float wsum = warp_reduce_sum(q_raw * q_raw);
        if (lane == 0) s_reduce[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_reduce[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_reduce[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();

        s_head[d] = q_raw * s_reduce[0] * d_q_norm_w[d];
        __syncthreads();

        if (d < half_dim) {
            const double exponent = -2.0 * static_cast<double>(d) / static_cast<double>(head_dim);
            const double angle    = static_cast<double>(rope_pos) * pow(static_cast<double>(rope_theta), exponent);
            const float  c        = static_cast<float>(cos(angle));
            const float  s        = static_cast<float>(sin(angle));

            const float x0 = s_head[d];
            const float x1 = s_head[d + half_dim];
            q_ptr[d]            = x0 * c - x1 * s;
            q_ptr[d + half_dim] = x0 * s + x1 * c;
        }
    } else {
        // --- Nhanh KV-Head: K (QK-Norm -> NeoX RoPE -> FP8) + V (FP8) ---
        const int kvh = h_global - num_q_heads;
        float*       k_ptr = d_k + (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim;
        const float* v_ptr = d_v + (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim;

        // 1) Per-Head RMSNorm tren K
        const float k_raw = k_ptr[d];
        float wsum = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) s_reduce[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_reduce[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_reduce[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();

        s_head[d] = k_raw * s_reduce[0] * d_k_norm_w[d];
        __syncthreads();

        // 2) NeoX Half-Split RoPE tren K
        if (d < half_dim) {
            const double exponent = -2.0 * static_cast<double>(d) / static_cast<double>(head_dim);
            const double angle    = static_cast<double>(rope_pos) * pow(static_cast<double>(rope_theta), exponent);
            const float  c        = static_cast<float>(cos(angle));
            const float  s        = static_cast<float>(sin(angle));

            const float x0 = s_head[d];
            const float x1 = s_head[d + half_dim];
            const float r0 = x0 * c - x1 * s;
            const float r1 = x0 * s + x1 * c;

            s_head[d]            = r0;
            s_head[d + half_dim] = r1;
            k_ptr[d]             = r0;
            k_ptr[d + half_dim]  = r1;
        }
        __syncthreads();

        // 3) Luong tu hoa K sang FP8 E4M3 va luu vao KV Cache
        const float k_rot  = s_head[d];
        float k_wmax = warp_reduce_max(fabsf(k_rot));
        if (lane == 0) s_reduce[warp] = k_wmax;
        __syncthreads();
        if (warp == 0) {
            float amax = (lane < 4) ? s_reduce[lane] : 0.0f;
            amax = warp_reduce_max(amax);
            if (lane == 0) {
                const __half h_scale = __float2half_rn(fmaxf(amax / kFp8E4M3Max, kFp8ScaleFloor));
                const size_t sc_idx  = (static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh;
                k_scales[sc_idx]     = h_scale;
                s_reduce[0]          = 1.0f / __half2float(h_scale);
            }
        }
        __syncthreads();

        const size_t kv_base =
            ((static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh) * head_dim;
        const float k_scaled = fminf(fmaxf(k_rot * s_reduce[0], -kFp8E4M3Max), kFp8E4M3Max);
        k_cache[kv_base + d] = __nv_fp8_e4m3(k_scaled);

        // 4) Luong tu hoa V sang FP8 E4M3 va luu vao KV Cache
        const float v_val  = v_ptr[d];
        float v_wmax = warp_reduce_max(fabsf(v_val));
        if (lane == 0) s_reduce[warp] = v_wmax;
        __syncthreads();
        if (warp == 0) {
            float amax = (lane < 4) ? s_reduce[lane] : 0.0f;
            amax = warp_reduce_max(amax);
            if (lane == 0) {
                const __half h_scale = __float2half_rn(fmaxf(amax / kFp8E4M3Max, kFp8ScaleFloor));
                const size_t sc_idx  = (static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh;
                v_scales[sc_idx]     = h_scale;
                s_reduce[0]          = 1.0f / __half2float(h_scale);
            }
        }
        __syncthreads();

        const float v_scaled = fminf(fmaxf(v_val * s_reduce[0], -kFp8E4M3Max), kFp8E4M3Max);
        v_cache[kv_base + d] = __nv_fp8_e4m3(v_scaled);
    }
}

// ============================================================================
// 5. GQA-16 Online Softmax Attention (FP8 KV Cache + Causal / Tree Mask)
//    Grid: (num_q_heads, B), Block: 256 threads (8 warps, moi warp xu ly 1 vi tri t)
// ============================================================================

__global__ void gqa_attention_fp8_kernel(
    const float* __restrict__         d_q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __half* __restrict__        k_scales,
    const __half* __restrict__        v_scales,
    float* __restrict__               d_attn_out,
    int                               layer_idx,
    int                               max_seq_len,
    int                               past_len,
    int                               batch_tokens,
    int                               num_q_heads,
    int                               num_kv_heads,
    int                               head_dim, // 128
    const uint64_t* __restrict__      d_tree_mask
) {
    constexpr int kNumWarps = 8;
    __shared__ float s_m[kNumWarps];
    __shared__ float s_l[kNumWarps];
    __shared__ float s_o[kNumWarps][128];

    const int qh   = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh       = qh / gqa_ratio;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    // Tai 4 phan tu Q cua lane (coalesced 4-way: lane, lane+32, lane+64, lane+96)
    const float* q_ptr = d_q + (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim;
    const float q0 = q_ptr[lane];
    const float q1 = q_ptr[lane + 32];
    const float q2 = q_ptr[lane + 64];
    const float q3 = q_ptr[lane + 96];

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int kv_len = (d_tree_mask != nullptr) ? (past_len + batch_tokens) : (past_len + tok + 1);
    const size_t layer_scale_base = static_cast<size_t>(layer_idx) * max_seq_len;

    for (int t = warp; t < kv_len; t += kNumWarps) {
        if (d_tree_mask != nullptr && t >= past_len) {
            const int tree_j = t - past_len;
            if (!is_tree_token_visible(d_tree_mask, tok, tree_j)) {
                continue;
            }
        }

        const size_t sc_idx  = (layer_scale_base + t) * num_kv_heads + kvh;
        const size_t kv_base = sc_idx * head_dim;
        const float  k_sc    = __half2float(k_scales[sc_idx]);
        const float  v_sc    = __half2float(v_scales[sc_idx]);

        const float k0 = static_cast<float>(k_cache[kv_base + lane]);
        const float k1 = static_cast<float>(k_cache[kv_base + lane + 32]);
        const float k2 = static_cast<float>(k_cache[kv_base + lane + 64]);
        const float k3 = static_cast<float>(k_cache[kv_base + lane + 96]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        dot = warp_reduce_sum(dot) * k_sc * inv_sqrt_d;

        const float m_new  = fmaxf(m_w, dot);
        const float alpha  = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p_val  = expf(dot - m_new);
        const float pv_sc  = p_val * v_sc;

        const float v0 = static_cast<float>(v_cache[kv_base + lane]);
        const float v1 = static_cast<float>(v_cache[kv_base + lane + 32]);
        const float v2 = static_cast<float>(v_cache[kv_base + lane + 64]);
        const float v3 = static_cast<float>(v_cache[kv_base + lane + 96]);

        o0 = o0 * alpha + pv_sc * v0;
        o1 = o1 * alpha + pv_sc * v1;
        o2 = o2 * alpha + pv_sc * v2;
        o3 = o3 * alpha + pv_sc * v3;
        l_w = l_w * alpha + p_val;
        m_w = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp][lane]      = o0;
    s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2;
    s_o[warp][lane + 96] = o3;
    __syncthreads();

    // Merge Online Softmax giua 8 warps bang 128 threads dau tien (moi thread 1 chieu d)
    const int d = threadIdx.x;
    if (d < head_dim) {
        float m_global = -FLT_MAX;
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) {
                m_global = fmaxf(m_global, s_m[w]);
            }
        }

        float l_global = 0.0f;
        float o_global = 0.0f;
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - m_global);
                l_global += s_l[w] * scale_w;
                o_global += s_o[w][d] * scale_w;
            }
        }

        float* out_ptr = d_attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim;
        out_ptr[d] = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
    }
}

// ============================================================================
// 6. Compact Qwen3 FP8 KV Cache (cho Speculative Tree Chang 6)
// ============================================================================

__global__ void compact_qwen3_fp8_kv_kernel(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    __half* __restrict__        k_scales,
    __half* __restrict__        v_scales,
    int                         max_seq_len,
    int                         num_kv_heads,
    int                         head_dim,
    int                         base_past_len,
    const int32_t* __restrict__ accepted_nodes,
    int                         num_accepted
) {
    const int layer = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int d     = threadIdx.x; // 0..head_dim-1

    const size_t layer_base = static_cast<size_t>(layer) * max_seq_len;
    for (int i = 0; i < num_accepted; ++i) {
        const int src_slot = base_past_len + accepted_nodes[i];
        const int dst_slot = base_past_len + i;
        if (src_slot == dst_slot) continue;

        const size_t src_sc = (layer_base + src_slot) * num_kv_heads + kvh;
        const size_t dst_sc = (layer_base + dst_slot) * num_kv_heads + kvh;

        k_cache[dst_sc * head_dim + d] = k_cache[src_sc * head_dim + d];
        v_cache[dst_sc * head_dim + d] = v_cache[src_sc * head_dim + d];
        if (d == 0) {
            k_scales[dst_sc] = k_scales[src_sc];
            v_scales[dst_sc] = v_scales[src_sc];
        }
    }
}

// ============================================================================
// 7. MoE Router GEMV (F32 / F16) & Top-K Softmax Normalization
// ============================================================================

__global__ void router_gemv_f32_kernel(
    const float* __restrict__ router_w,  // [num_experts, hidden_dim]
    const float* __restrict__ ffn_norm,  // [B, hidden_dim]
    float* __restrict__       logits_out,// [B, num_experts]
    int                       hidden_dim,
    int                       num_experts
) {
    __shared__ float smem[4];
    const int e   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 128 threads

    const float4* w4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(e) * hidden_dim);
    const float4* x4 = reinterpret_cast<const float4*>(ffn_norm + static_cast<size_t>(tok) * hidden_dim);
    const int vec_len = hidden_dim >> 2;

    float acc = 0.0f;
    for (int i = tid; i < vec_len; i += blockDim.x) {
        const float4 wv = w4[i];
        const float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }

    float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 4) ? smem[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) {
            logits_out[static_cast<size_t>(tok) * num_experts + e] = tot;
        }
    }
}

__global__ void router_gemv_f16_kernel(
    const __half* __restrict__ router_w,
    const float* __restrict__  ffn_norm,
    float* __restrict__        logits_out,
    int                        hidden_dim,
    int                        num_experts
) {
    __shared__ float smem[4];
    const int e   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;

    const __half* w_row = router_w + static_cast<size_t>(e) * hidden_dim;
    const float*  x_row = ffn_norm + static_cast<size_t>(tok) * hidden_dim;

    float acc = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        acc += __half2float(w_row[i]) * x_row[i];
    }

    float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 4) ? smem[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) {
            logits_out[static_cast<size_t>(tok) * num_experts + e] = tot;
        }
    }
}

// Quy tac toan hoc #4: Chon Top-K lon nhat (uu tien chi so nho khi hoa) + Softmax Normalization
__global__ void router_topk_softmax_kernel(
    const float* __restrict__ logits,     // [B, num_experts]
    int32_t* __restrict__     topk_ids,   // [B, top_k]
    float* __restrict__       topk_w,     // [B, top_k]
    int                       num_experts,
    int                       top_k,
    bool                      norm_topk_prob
) {
    __shared__ float s_logits[256];
    __shared__ float s_probs[256];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // >= num_experts (vd. 128 hoac 256)

    const float* row_in = logits + static_cast<size_t>(tok) * num_experts;
    if (tid < num_experts) {
        s_logits[tid] = row_in[tid];
    }
    __syncthreads();

    // Thread 0 tinh softmax on dinh so hoc va chon Top-K deterministic (num_experts=128 chi mat ~1 us)
    if (tid == 0) {
        float max_val = -FLT_MAX;
        for (int e = 0; e < num_experts; ++e) {
            max_val = fmaxf(max_val, s_logits[e]);
        }
        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const float p = expf(s_logits[e] - max_val);
            s_probs[e] = p;
            sum_exp += p;
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            s_probs[e] *= inv_sum;
        }

        int32_t* out_ids = topk_ids + static_cast<size_t>(tok) * top_k;
        float*   out_w   = topk_w   + static_cast<size_t>(tok) * top_k;

        float topk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   best_e = -1;
            float best_p = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                const float p = s_probs[e];
                if (p > best_p) {
                    best_p = p;
                    best_e = e;
                }
            }
            out_ids[k] = best_e;
            out_w[k]   = best_p;
            topk_sum  += best_p;
            if (best_e >= 0) {
                s_probs[best_e] = -2.0f; // Danh dau da chon
            }
        }

        if (norm_topk_prob && topk_sum > 0.0f) {
            const float inv_topk = 1.0f / topk_sum;
            for (int k = 0; k < top_k; ++k) {
                out_w[k] *= inv_topk;
            }
        }
    }
}

// ============================================================================
// 8. Expert Weighted Residual Accumulation (Decode B=1 & Grouped M_e)
// ============================================================================

__global__ void weighted_residual_add_decode1_kernel(
    float* __restrict__       hidden,
    const float* __restrict__ expert_out,
    float                     weight,
    int                       hidden_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_dim) {
        hidden[i] += weight * expert_out[i];
    }
}

__global__ void scatter_weighted_residual_add_kernel(
    float* __restrict__         hidden,
    const float* __restrict__   expert_out,
    const int32_t* __restrict__ token_indices,
    const float* __restrict__   token_weights,
    int                         hidden_dim
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden_dim) {
        const int   tok = token_indices[m];
        const float w   = token_weights[m];
        hidden[static_cast<size_t>(tok) * hidden_dim + d] +=
            w * expert_out[static_cast<size_t>(m) * hidden_dim + d];
    }
}

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

} // namespace

// ============================================================================
// Public Primitive Launchers
// ============================================================================

bool launch_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    int          rows,
    int          dim,
    float        eps,
    cudaStream_t stream
) {
    if (d_x == nullptr || d_weight == nullptr || d_out == nullptr || rows <= 0 || dim <= 0) {
        return false;
    }
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(d_x, d_weight, d_out, dim, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp32_to_fp16(
    const float* d_in,
    __half*      d_out,
    int          num_elems,
    cudaStream_t stream
) {
    if (d_in == nullptr || d_out == nullptr || num_elems <= 0) return false;
    const int threads = 256;
    const int blocks  = (num_elems + threads - 1) / threads;
    fp32_to_fp16_kernel<<<blocks, threads, 0, stream>>>(d_in, d_out, num_elems);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp16_to_fp32(
    const __half* d_in,
    float*        d_out,
    int           num_elems,
    cudaStream_t  stream
) {
    if (d_in == nullptr || d_out == nullptr || num_elems <= 0) return false;
    const int threads = 256;
    const int blocks  = (num_elems + threads - 1) / threads;
    fp16_to_fp32_kernel<<<blocks, threads, 0, stream>>>(d_in, d_out, num_elems);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_quantize_fp32_to_q8_k(
    const float*                 d_in,
    vortex::kernels::block_q8_K* d_out,
    int                          rows,
    int                          cols,
    cudaStream_t                 stream
) {
    if (d_in == nullptr || d_out == nullptr || rows <= 0 || cols <= 0 || (cols % vortex::kernels::QK_K) != 0) {
        return false;
    }
    const int num_k_blocks = cols / vortex::kernels::QK_K;
    const dim3 grid(static_cast<unsigned int>(num_k_blocks), static_cast<unsigned int>(rows));
    quantize_fp32_to_q8_k_kernel<<<grid, 256, 0, stream>>>(d_in, d_out, num_k_blocks);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_per_head_rmsnorm_inplace(
    float*       d_qk,
    const float* d_head_weight,
    int          batch_tokens,
    int          num_heads,
    int          head_dim,
    float        eps,
    cudaStream_t stream
) {
    if (d_qk == nullptr || d_head_weight == nullptr || batch_tokens <= 0 || num_heads <= 0 || head_dim != 128) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch_tokens));
    per_head_rmsnorm_inplace_kernel<<<grid, 128, 0, stream>>>(d_qk, d_head_weight, num_heads, head_dim, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_neox_rope_inplace(
    float*         d_qk,
    int            batch_tokens,
    int            num_heads,
    int            head_dim,
    int            past_len,
    float          rope_theta,
    const int32_t* d_pos_ids,
    cudaStream_t   stream
) {
    if (d_qk == nullptr || batch_tokens <= 0 || num_heads <= 0 || (head_dim & 1) != 0 || head_dim > 256) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch_tokens));
    const int threads = head_dim >> 1;
    neox_rope_inplace_kernel<<<grid, threads, 0, stream>>>(
        d_qk, num_heads, head_dim, past_len, rope_theta, d_pos_ids
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fused_qknorm_neox_rope_fp8_kv(
    float*                     d_q,
    float*                     d_k,
    const float*               d_v,
    const float*               d_q_norm_w,
    const float*               d_k_norm_w,
    const Qwen3Fp8KvCacheView& kv_cache,
    int                        layer_idx,
    int                        past_len,
    int                        batch_tokens,
    int                        num_q_heads,
    int                        num_kv_heads,
    int                        head_dim,
    float                      rms_eps,
    float                      rope_theta,
    const int32_t*             d_pos_ids,
    cudaStream_t               stream
) {
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr ||
        d_q_norm_w == nullptr || d_k_norm_w == nullptr ||
        kv_cache.k_cache == nullptr || kv_cache.v_cache == nullptr ||
        kv_cache.k_scales == nullptr || kv_cache.v_scales == nullptr ||
        batch_tokens <= 0 || head_dim != 128 || (past_len + batch_tokens) > kv_cache.max_seq_len) {
        return false;
    }
    const dim3 grid(
        static_cast<unsigned int>(num_q_heads + num_kv_heads),
        static_cast<unsigned int>(batch_tokens)
    );
    fused_qknorm_neox_rope_fp8_kv_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_k, d_v, d_q_norm_w, d_k_norm_w,
        kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scales, kv_cache.v_scales,
        layer_idx, kv_cache.max_seq_len, past_len,
        num_q_heads, num_kv_heads, head_dim, rms_eps, rope_theta, d_pos_ids
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gqa_attention_fp8(
    const float*                  d_q,
    const Qwen3Fp8KvCacheView&    kv_cache,
    float*                        d_attn_out,
    int                           layer_idx,
    int                           past_len,
    int                           batch_tokens,
    int                           num_q_heads,
    int                           num_kv_heads,
    int                           head_dim,
    const Qwen3TreeAttentionMeta* tree_meta,
    cudaStream_t                  stream
) {
    if (d_q == nullptr || d_attn_out == nullptr ||
        kv_cache.k_cache == nullptr || kv_cache.v_cache == nullptr ||
        batch_tokens <= 0 || head_dim != 128 || (num_q_heads % num_kv_heads) != 0) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(batch_tokens));
    const uint64_t* d_mask = (tree_meta != nullptr) ? tree_meta->d_tree_mask : nullptr;
    gqa_attention_fp8_kernel<<<grid, 256, 0, stream>>>(
        d_q, kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scales, kv_cache.v_scales,
        d_attn_out, layer_idx, kv_cache.max_seq_len, past_len, batch_tokens,
        num_q_heads, num_kv_heads, head_dim, d_mask
    );
    return cudaGetLastError() == cudaSuccess;
}

bool compact_qwen3_fp8_kv_cache(
    const Qwen3Fp8KvCacheView& kv_cache,
    int                        base_past_len,
    const int32_t*             d_accepted_nodes,
    int                        num_accepted,
    cudaStream_t               stream
) {
    if (kv_cache.k_cache == nullptr || d_accepted_nodes == nullptr || num_accepted <= 0) {
        return false;
    }
    const dim3 grid(
        static_cast<unsigned int>(kv_cache.num_layers),
        static_cast<unsigned int>(kv_cache.num_kv_heads)
    );
    compact_qwen3_fp8_kv_kernel<<<grid, static_cast<unsigned int>(kv_cache.head_dim), 0, stream>>>(
        kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scales, kv_cache.v_scales,
        kv_cache.max_seq_len, kv_cache.num_kv_heads, kv_cache.head_dim,
        base_past_len, d_accepted_nodes, num_accepted
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_router_topk(
    const void*  d_router_w,
    uint8_t      router_qtype,
    const float* d_ffn_norm,
    float*       d_logits_out,
    int32_t*     d_topk_ids_out,
    float*       d_topk_w_out,
    int          batch_tokens,
    int          hidden_dim,
    int          num_experts,
    int          top_k,
    bool         norm_topk_prob,
    cudaStream_t stream
) {
    if (d_router_w == nullptr || d_ffn_norm == nullptr ||
        d_logits_out == nullptr || d_topk_ids_out == nullptr || d_topk_w_out == nullptr ||
        batch_tokens <= 0 || num_experts <= 0 || num_experts > 256 || top_k <= 0 || top_k > num_experts) {
        return false;
    }

    const dim3 gemv_grid(static_cast<unsigned int>(num_experts), static_cast<unsigned int>(batch_tokens));
    if (router_qtype == kQuantF32) {
        if ((hidden_dim & 3) != 0) return false;
        router_gemv_f32_kernel<<<gemv_grid, 128, 0, stream>>>(
            static_cast<const float*>(d_router_w), d_ffn_norm, d_logits_out, hidden_dim, num_experts
        );
    } else if (router_qtype == kQuantF16) {
        router_gemv_f16_kernel<<<gemv_grid, 128, 0, stream>>>(
            static_cast<const __half*>(d_router_w), d_ffn_norm, d_logits_out, hidden_dim, num_experts
        );
    } else {
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const int topk_threads = (num_experts <= 128) ? 128 : 256;
    router_topk_softmax_kernel<<<batch_tokens, topk_threads, 0, stream>>>(
        d_logits_out, d_topk_ids_out, d_topk_w_out, num_experts, top_k, norm_topk_prob
    );
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Qwen3MoeLayerKernels Implementation
// ============================================================================

Qwen3MoeLayerKernels::Qwen3MoeLayerKernels() = default;

Qwen3MoeLayerKernels::~Qwen3MoeLayerKernels() {
    free_workspace();
}

bool Qwen3MoeLayerKernels::init(const Qwen3MoeConfig& cfg, int max_batch_tokens, std::string& out_error) {
    free_workspace();
    out_error.clear();

    if (max_batch_tokens <= 0 || max_batch_tokens > kMaxMoeBatchTokens) {
        out_error = "Qwen3MoeLayerKernels: max_batch_tokens phai nam trong [1..256].";
        return false;
    }
    if (cfg.head_dim != 128U || (cfg.hidden_dim % vortex::kernels::QK_K) != 0U ||
        (cfg.moe_inter_dim % vortex::kernels::QK_K) != 0U || (cfg.q_dim() % vortex::kernels::QK_K) != 0U) {
        out_error = "Qwen3MoeLayerKernels: kich thuoc kien truc khong chia het cho QK_K=256 hoac head_dim!=128.";
        return false;
    }

    if (cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
        out_error = "Qwen3MoeLayerKernels: cublasCreate that bai.";
        cublas_handle_ = nullptr;
        return false;
    }
    cublasSetMathMode(cublas_handle_, CUBLAS_DEFAULT_MATH);

    cfg_       = cfg;
    max_batch_ = max_batch_tokens;

    const size_t B      = static_cast<size_t>(max_batch_);
    const size_t H      = static_cast<size_t>(cfg.hidden_dim);
    const size_t Q      = static_cast<size_t>(cfg.q_dim());
    const size_t KV     = static_cast<size_t>(cfg.kv_dim());
    const size_t I_moe  = static_cast<size_t>(cfg.moe_inter_dim);
    const size_t E      = static_cast<size_t>(cfg.num_experts);
    const size_t K_top  = static_cast<size_t>(cfg.top_k_experts);
    const size_t kBlkSz = sizeof(vortex::kernels::block_q8_K);

    // Tinh layout 256-byte aligned cho toan bo scratchpad
    const size_t sz_norm       = align_up_sz(B * H * sizeof(float), 256ULL);
    const size_t sz_q8_ffn     = align_up_sz(B * (H / vortex::kernels::QK_K) * kBlkSz, 256ULL);
    const size_t sz_q8_exp_in  = align_up_sz(B * (H / vortex::kernels::QK_K) * kBlkSz, 256ULL);
    const size_t sz_q8_attn_o  = align_up_sz(B * (Q / vortex::kernels::QK_K) * kBlkSz, 256ULL);
    const size_t sz_q8_inter   = align_up_sz(B * (I_moe / vortex::kernels::QK_K) * kBlkSz, 256ULL);
    const size_t sz_tc_act     = align_up_sz(B * std::max(H, Q) * sizeof(__half), 256ULL);
    const size_t sz_tc_w_tile  = align_up_sz(kWeightTileHalfs * sizeof(__half), 256ULL);
    const size_t sz_r_logits   = align_up_sz(B * E * sizeof(float), 256ULL);
    const size_t sz_topk_ids   = align_up_sz(B * K_top * sizeof(int32_t), 256ULL);
    const size_t sz_topk_w     = align_up_sz(B * K_top * sizeof(float), 256ULL);

    // Vung nho Aliased giua Attention (Q + K + V + AttnOut) va MoE Expert (Gate + Up + Down)
    const size_t off_a_q       = 0ULL;
    const size_t off_a_k       = align_up_sz(off_a_q + B * Q * sizeof(float), 256ULL);
    const size_t off_a_v       = align_up_sz(off_a_k + B * KV * sizeof(float), 256ULL);
    const size_t off_a_out     = align_up_sz(off_a_v + B * KV * sizeof(float), 256ULL);
    const size_t attn_need     = align_up_sz(off_a_out + B * Q * sizeof(float), 256ULL);

    const size_t off_m_gate    = 0ULL;
    const size_t off_m_up      = align_up_sz(off_m_gate + B * I_moe * sizeof(float), 256ULL);
    const size_t off_m_down    = align_up_sz(off_m_up   + B * I_moe * sizeof(float), 256ULL);
    const size_t moe_need      = align_up_sz(off_m_down + B * H     * sizeof(float), 256ULL);

    const size_t sz_aliased    = std::max(attn_need, moe_need);

    workspace_bytes_ = sz_norm + sz_q8_ffn + sz_q8_exp_in + sz_q8_attn_o + sz_q8_inter
                     + sz_tc_act + sz_tc_w_tile + sz_r_logits + sz_topk_ids + sz_topk_w + sz_aliased;

    const cudaError_t cerr = cudaMalloc(&d_workspace_raw_, workspace_bytes_);
    if (cerr != cudaSuccess || d_workspace_raw_ == nullptr) {
        std::ostringstream oss;
        oss << "Qwen3MoeLayerKernels cudaMalloc (" << (static_cast<double>(workspace_bytes_) / (1024.0 * 1024.0))
            << " MiB) that bai: " << cudaGetErrorString(cerr);
        out_error = oss.str();
        free_workspace();
        return false;
    }

    auto* cur = static_cast<uint8_t*>(d_workspace_raw_);
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = cur;
        cur += bytes;
        return p;
    };

    d_norm_          = reinterpret_cast<float*>(take(sz_norm));
    d_q8_ffn_norm_   = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_ffn));
    d_q8_exp_in_     = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_exp_in));
    d_q8_attn_o_     = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_attn_o));
    d_q8_exp_inter_  = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_inter));
    d_tc_act_fp16_   = reinterpret_cast<__half*>(take(sz_tc_act));
    d_tc_w_tile_     = reinterpret_cast<__half*>(take(sz_tc_w_tile));
    d_router_logits_ = reinterpret_cast<float*>(take(sz_r_logits));
    d_topk_ids_      = reinterpret_cast<int32_t*>(take(sz_topk_ids));
    d_topk_weights_  = reinterpret_cast<float*>(take(sz_topk_w));
    d_aliased_pool_  = take(sz_aliased);

    // Con tro Alias Attention
    d_q_             = reinterpret_cast<float*>(d_aliased_pool_ + off_a_q);
    d_k_             = reinterpret_cast<float*>(d_aliased_pool_ + off_a_k);
    d_v_             = reinterpret_cast<float*>(d_aliased_pool_ + off_a_v);
    d_attn_out_      = reinterpret_cast<float*>(d_aliased_pool_ + off_a_out);

    // Con tro Alias MoE Expert
    d_exp_gate_      = reinterpret_cast<float*>(d_aliased_pool_ + off_m_gate);
    d_exp_up_        = reinterpret_cast<float*>(d_aliased_pool_ + off_m_up);
    d_exp_down_      = reinterpret_cast<float*>(d_aliased_pool_ + off_m_down);

    initialized_ = true;
    return true;
}

void Qwen3MoeLayerKernels::free_workspace() noexcept {
    if (d_workspace_raw_ != nullptr) {
        cudaFree(d_workspace_raw_);
        d_workspace_raw_ = nullptr;
    }
    if (cublas_handle_ != nullptr) {
        cublasDestroy(cublas_handle_);
        cublas_handle_ = nullptr;
    }

    d_norm_          = nullptr;
    d_q8_ffn_norm_   = nullptr;
    d_q8_exp_in_     = nullptr;
    d_q8_attn_o_     = nullptr;
    d_q8_exp_inter_  = nullptr;
    d_tc_act_fp16_   = nullptr;
    d_tc_w_tile_     = nullptr;
    d_router_logits_ = nullptr;
    d_topk_ids_      = nullptr;
    d_topk_weights_  = nullptr;
    d_aliased_pool_  = nullptr;
    d_q_             = nullptr;
    d_k_             = nullptr;
    d_v_             = nullptr;
    d_attn_out_      = nullptr;
    d_exp_gate_      = nullptr;
    d_exp_up_        = nullptr;
    d_exp_down_      = nullptr;
    workspace_bytes_ = 0ULL;
    max_batch_       = 0;
    initialized_     = false;
}

bool Qwen3MoeLayerKernels::gemm_kquant_dp4a_chunked(
    uint8_t                            quant_type,
    const void*                        d_W,
    const vortex::kernels::block_q8_K* d_X_q8,
    float*                             d_Y,
    int                                out_rows,
    int                                in_cols,
    int                                batch_tokens,
    bool                               add_residual,
    cudaStream_t                       stream
) {
    const int num_k_blocks = in_cols / vortex::kernels::QK_K;
    int offset = 0;
    while (offset < batch_tokens) {
        // Dam bao khong bao gio vuot kMaxBatchTokens = 8 cua micro-tile __dp4a trong layer_executor.cu
        const int chunk = std::min(vortex::kernels::kMaxBatchTokens, batch_tokens - offset);
        if (!vortex::kernels::launch_kquant_gemm(
                quant_type,
                d_W,
                d_X_q8 + static_cast<size_t>(offset) * num_k_blocks,
                d_Y    + static_cast<size_t>(offset) * out_rows,
                out_rows,
                num_k_blocks,
                chunk,
                add_residual,
                stream)) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

bool Qwen3MoeLayerKernels::gemm_kquant_tensorcore(
    uint8_t       quant_type,
    const void*   d_W,
    const __half* d_X_fp16,
    float*        d_Y,
    int           out_rows,
    int           in_cols,
    int           batch_tokens,
    bool          add_residual,
    cudaStream_t  stream
) {
    if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    const int    num_k_blocks   = in_cols / vortex::kernels::QK_K;
    const size_t w_row_bytes    = vortex::kernels::ggml_type_row_bytes(quant_type, in_cols);
    if (w_row_bytes == 0ULL) return false;

    const int max_tile_rows = std::max(1, static_cast<int>(kWeightTileHalfs / static_cast<size_t>(in_cols)));
    const float alpha = 1.0f;
    const float beta  = add_residual ? 1.0f : 0.0f;

    const auto* w_base = static_cast<const uint8_t*>(d_W);

    for (int row_start = 0; row_start < out_rows; row_start += max_tile_rows) {
        const int tile_rows = std::min(max_tile_rows, out_rows - row_start);
        const void* d_w_src = w_base + static_cast<size_t>(row_start) * w_row_bytes;

        // 1. Dequant 1 tile trong so K-Quant -> FP16 [tile_rows, in_cols] (row-major)
        if (!vortex::kernels::launch_dequant_kquant_to_fp16(
                quant_type, d_w_src, d_tc_w_tile_, tile_rows, num_k_blocks, stream)) {
            return false;
        }

        // 2. cublasGemmEx: C_col[tile_rows, B] = W_col^T[tile_rows, in_cols] * X_col[in_cols, B]
        //    Tuong duong Y_row[b, row_start + r] = dot(W[row_start + r, :], X[b, :])
        const cublasStatus_t st = cublasGemmEx(
            cublas_handle_,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            tile_rows,
            batch_tokens,
            in_cols,
            &alpha,
            d_tc_w_tile_, CUDA_R_16F, in_cols,
            d_X_fp16,     CUDA_R_16F, in_cols,
            &beta,
            d_Y + row_start, CUDA_R_32F, out_rows,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    return true;
}

bool Qwen3MoeLayerKernels::forward_attention_and_router(
    const LayerHotWeightsView&    hot_w,
    const void*                   d_attn_base,
    float*                        d_hidden,
    const Qwen3Fp8KvCacheView&    kv_cache,
    int                           layer_idx,
    int                           past_len,
    int                           batch_tokens,
    Qwen3RouterOutputView&        out_router,
    cudaStream_t                  stream,
    const Qwen3TreeAttentionMeta* tree_meta
) {
    out_router = Qwen3RouterOutputView{};
    if (!initialized_ || d_attn_base == nullptr || d_hidden == nullptr ||
        batch_tokens <= 0 || batch_tokens > max_batch_) {
        return false;
    }

    const int H        = static_cast<int>(cfg_.hidden_dim);
    const int Q_dim    = static_cast<int>(cfg_.q_dim());
    const int KV_dim   = static_cast<int>(cfg_.kv_dim());
    const int n_q      = static_cast<int>(cfg_.num_q_heads);
    const int n_kv     = static_cast<int>(cfg_.num_kv_heads);
    const int head_dim = static_cast<int>(cfg_.head_dim);
    const int n_exp    = static_cast<int>(cfg_.num_experts);
    const int top_k    = static_cast<int>(cfg_.top_k_experts);

    // 1. Attention RMSNorm: d_hidden [B, 4096] -> d_norm_ [B, 4096]
    if (!launch_rmsnorm(d_hidden, static_cast<const float*>(hot_w.d_attn_norm),
                        d_norm_, batch_tokens, H, cfg_.rms_eps, stream)) {
        return false;
    }

    // 2. Q [B, 8192], K [B, 512], V [B, 512]
    const void* d_wq = hot_w.ptr_wq(d_attn_base);
    const void* d_wk = hot_w.ptr_wk(d_attn_base);
    const void* d_wv = hot_w.ptr_wv(d_attn_base);
    const void* d_wo = hot_w.ptr_wo(d_attn_base);

    const bool use_tc = (batch_tokens >= kTensorCoreBatchThreshold);
    if (!use_tc) {
        if (!launch_quantize_fp32_to_q8_k(d_norm_, d_q8_exp_in_, batch_tokens, H, stream)) {
            return false;
        }
        if (!gemm_kquant_dp4a_chunked(hot_w.attn_layout.type_q, d_wq, d_q8_exp_in_, d_q_, Q_dim,  H, batch_tokens, false, stream) ||
            !gemm_kquant_dp4a_chunked(hot_w.attn_layout.type_k, d_wk, d_q8_exp_in_, d_k_, KV_dim, H, batch_tokens, false, stream) ||
            !gemm_kquant_dp4a_chunked(hot_w.attn_layout.type_v, d_wv, d_q8_exp_in_, d_v_, KV_dim, H, batch_tokens, false, stream)) {
            return false;
        }
    } else {
        if (!launch_fp32_to_fp16(d_norm_, d_tc_act_fp16_, batch_tokens * H, stream)) {
            return false;
        }
        if (!gemm_kquant_tensorcore(hot_w.attn_layout.type_q, d_wq, d_tc_act_fp16_, d_q_, Q_dim,  H, batch_tokens, false, stream) ||
            !gemm_kquant_tensorcore(hot_w.attn_layout.type_k, d_wk, d_tc_act_fp16_, d_k_, KV_dim, H, batch_tokens, false, stream) ||
            !gemm_kquant_tensorcore(hot_w.attn_layout.type_v, d_wv, d_tc_act_fp16_, d_v_, KV_dim, H, batch_tokens, false, stream)) {
            return false;
        }
    }

    // 3. Fused Per-Head QK-Norm (rms_eps=1e-6) + NeoX Half-Split RoPE + FP8 KV Cache Write
    const int32_t* d_pos_ids = (tree_meta != nullptr) ? tree_meta->d_pos_ids : nullptr;
    if (!launch_fused_qknorm_neox_rope_fp8_kv(
            d_q_, d_k_, d_v_,
            static_cast<const float*>(hot_w.d_attn_q_norm),
            static_cast<const float*>(hot_w.d_attn_k_norm),
            kv_cache, layer_idx, past_len, batch_tokens,
            n_q, n_kv, head_dim, cfg_.rms_eps, cfg_.rope_theta, d_pos_ids, stream)) {
        return false;
    }

    // 4. GQA-16 Online Softmax Attention -> d_attn_out_ [B, 8192]
    if (!launch_gqa_attention_fp8(
            d_q_, kv_cache, d_attn_out_, layer_idx, past_len, batch_tokens,
            n_q, n_kv, head_dim, tree_meta, stream)) {
        return false;
    }

    // 5. Output Projection Wo [4096, 8192] + Residual Add vao d_hidden [B, 4096]
    if (!use_tc) {
        if (!launch_quantize_fp32_to_q8_k(d_attn_out_, d_q8_attn_o_, batch_tokens, Q_dim, stream)) {
            return false;
        }
        if (!gemm_kquant_dp4a_chunked(hot_w.attn_layout.type_o, d_wo, d_q8_attn_o_, d_hidden, H, Q_dim, batch_tokens, true, stream)) {
            return false;
        }
    } else {
        if (!launch_fp32_to_fp16(d_attn_out_, d_tc_act_fp16_, batch_tokens * Q_dim, stream)) {
            return false;
        }
        if (!gemm_kquant_tensorcore(hot_w.attn_layout.type_o, d_wo, d_tc_act_fp16_, d_hidden, H, Q_dim, batch_tokens, true, stream)) {
            return false;
        }
    }

    // 6. Post-Attention FFN RMSNorm: d_hidden [B, 4096] -> d_norm_ [B, 4096]
    if (!launch_rmsnorm(d_hidden, static_cast<const float*>(hot_w.d_ffn_norm),
                        d_norm_, batch_tokens, H, cfg_.rms_eps, stream)) {
        return false;
    }

    // Khi B == 1, quantize san d_norm_ -> d_q8_ffn_norm_ 1 lan duy nhat dung chung cho ca Top-8 experts!
    if (batch_tokens == 1) {
        if (!launch_quantize_fp32_to_q8_k(d_norm_, d_q8_ffn_norm_, 1, H, stream)) {
            return false;
        }
    }

    // 7. MoE Router F32 [128, 4096] + Top-8 Softmax Normalization
    if (!launch_moe_router_topk(
            hot_w.d_router_w, hot_w.type_router, d_norm_,
            d_router_logits_, d_topk_ids_, d_topk_weights_,
            batch_tokens, H, n_exp, top_k, cfg_.norm_topk_prob, stream)) {
        return false;
    }

    out_router.d_topk_ids     = d_topk_ids_;
    out_router.d_topk_weights = d_topk_weights_;
    out_router.d_logits       = d_router_logits_;
    return true;
}

bool Qwen3MoeLayerKernels::forward_expert_decode1(
    const VramExpertSliceView& expert_slices,
    uint8_t                    type_gate,
    uint8_t                    type_up,
    uint8_t                    type_down,
    float                      routing_weight,
    float*                     d_hidden,
    cudaStream_t               stream
) {
    if (!initialized_ || d_hidden == nullptr ||
        expert_slices.d_gate == nullptr || expert_slices.d_up == nullptr || expert_slices.d_down == nullptr) {
        return false;
    }

    const int H     = static_cast<int>(cfg_.hidden_dim);
    const int I_moe = static_cast<int>(cfg_.moe_inter_dim);

    // 1. Gate & Up projections [1536, 4096] dung d_q8_ffn_norm_ da tinh san
    if (!gemm_kquant_dp4a_chunked(type_gate, expert_slices.d_gate, d_q8_ffn_norm_, d_exp_gate_, I_moe, H, 1, false, stream) ||
        !gemm_kquant_dp4a_chunked(type_up,   expert_slices.d_up,   d_q8_ffn_norm_, d_exp_up_,   I_moe, H, 1, false, stream)) {
        return false;
    }

    // 2. Fused SwiGLU + Quantize Q8_K [1, 1536] -> 6 blocks
    const int inter_k_blocks = I_moe / vortex::kernels::QK_K;
    swiglu_and_quantize_q8_k_kernel<<<dim3(static_cast<unsigned int>(inter_k_blocks), 1U), 256, 0, stream>>>(
        d_exp_gate_, d_exp_up_, d_q8_exp_inter_, inter_k_blocks
    );
    if (cudaGetLastError() != cudaSuccess) return false;

    // 3. Down projection [4096, 1536] -> d_exp_down_ [1, 4096]
    if (!gemm_kquant_dp4a_chunked(type_down, expert_slices.d_down, d_q8_exp_inter_, d_exp_down_, H, I_moe, 1, false, stream)) {
        return false;
    }

    // 4. Weighted Residual Accumulate: d_hidden += routing_weight * d_exp_down_
    const int blocks = (H + 255) / 256;
    weighted_residual_add_decode1_kernel<<<blocks, 256, 0, stream>>>(d_hidden, d_exp_down_, routing_weight, H);
    return cudaGetLastError() == cudaSuccess;
}

bool Qwen3MoeLayerKernels::forward_expert_grouped(
    const VramExpertSliceView& expert_slices,
    uint8_t                    type_gate,
    uint8_t                    type_up,
    uint8_t                    type_down,
    const int32_t*             d_token_indices,
    const float*               d_token_weights,
    int                        num_routed,
    float*                     d_hidden,
    cudaStream_t               stream
) {
    if (!initialized_ || d_hidden == nullptr || d_token_indices == nullptr || d_token_weights == nullptr ||
        num_routed <= 0 || num_routed > max_batch_ ||
        expert_slices.d_gate == nullptr || expert_slices.d_up == nullptr || expert_slices.d_down == nullptr) {
        return false;
    }

    const int H     = static_cast<int>(cfg_.hidden_dim);
    const int I_moe = static_cast<int>(cfg_.moe_inter_dim);

    if (num_routed < kTensorCoreBatchThreshold) {
        // --- Small Batch (__dp4a micro-tile <= 8) ---
        const int h_k_blocks     = H / vortex::kernels::QK_K;
        const int inter_k_blocks = I_moe / vortex::kernels::QK_K;

        gather_and_quantize_q8_k_kernel<<<
            dim3(static_cast<unsigned int>(h_k_blocks), static_cast<unsigned int>(num_routed)), 256, 0, stream>>>(
            d_norm_, d_token_indices, d_q8_exp_in_, h_k_blocks
        );
        if (cudaGetLastError() != cudaSuccess) return false;

        if (!gemm_kquant_dp4a_chunked(type_gate, expert_slices.d_gate, d_q8_exp_in_, d_exp_gate_, I_moe, H, num_routed, false, stream) ||
            !gemm_kquant_dp4a_chunked(type_up,   expert_slices.d_up,   d_q8_exp_in_, d_exp_up_,   I_moe, H, num_routed, false, stream)) {
            return false;
        }

        swiglu_and_quantize_q8_k_kernel<<<
            dim3(static_cast<unsigned int>(inter_k_blocks), static_cast<unsigned int>(num_routed)), 256, 0, stream>>>(
            d_exp_gate_, d_exp_up_, d_q8_exp_inter_, inter_k_blocks
        );
        if (cudaGetLastError() != cudaSuccess) return false;

        if (!gemm_kquant_dp4a_chunked(type_down, expert_slices.d_down, d_q8_exp_inter_, d_exp_down_, H, I_moe, num_routed, false, stream)) {
            return false;
        }
    } else {
        // --- Large Batch (Dequant FP16 + cublasGemmEx Tensor Core) ---
        const dim3 g_grid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(num_routed));
        gather_rows_to_fp16_kernel<<<g_grid, 256, 0, stream>>>(d_norm_, d_token_indices, d_tc_act_fp16_, H);
        if (cudaGetLastError() != cudaSuccess) return false;

        if (!gemm_kquant_tensorcore(type_gate, expert_slices.d_gate, d_tc_act_fp16_, d_exp_gate_, I_moe, H, num_routed, false, stream) ||
            !gemm_kquant_tensorcore(type_up,   expert_slices.d_up,   d_tc_act_fp16_, d_exp_up_,   I_moe, H, num_routed, false, stream)) {
            return false;
        }

        const int inter_elems = num_routed * I_moe;
        swiglu_to_fp16_kernel<<<(inter_elems + 255) / 256, 256, 0, stream>>>(
            d_exp_gate_, d_exp_up_, d_tc_act_fp16_, inter_elems
        );
        if (cudaGetLastError() != cudaSuccess) return false;

        if (!gemm_kquant_tensorcore(type_down, expert_slices.d_down, d_tc_act_fp16_, d_exp_down_, H, I_moe, num_routed, false, stream)) {
            return false;
        }
    }

    // Scatter Weighted Residual Accumulate vao d_hidden [B, 4096]
    const dim3 s_grid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(num_routed));
    scatter_weighted_residual_add_kernel<<<s_grid, 256, 0, stream>>>(
        d_hidden, d_exp_down_, d_token_indices, d_token_weights, H
    );
    return cudaGetLastError() == cudaSuccess;
}

bool Qwen3MoeLayerKernels::forward_final_norm(
    const float* d_hidden,
    const float* d_output_norm,
    int          batch_tokens,
    cudaStream_t stream
) {
    if (!initialized_ || d_hidden == nullptr || d_output_norm == nullptr ||
        batch_tokens <= 0 || batch_tokens > max_batch_) {
        return false;
    }
    const int H = static_cast<int>(cfg_.hidden_dim);
    if (!launch_rmsnorm(d_hidden, d_output_norm, d_norm_, batch_tokens, H, cfg_.rms_eps, stream)) {
        return false;
    }
    if (batch_tokens < kTensorCoreBatchThreshold) {
        return launch_quantize_fp32_to_q8_k(d_norm_, d_q8_ffn_norm_, batch_tokens, H, stream);
    }
    return launch_fp32_to_fp16(d_norm_, d_tc_act_fp16_, batch_tokens * H, stream);
}

bool Qwen3MoeLayerKernels::forward_lm_head_chunk(
    uint8_t      lm_head_qtype,
    const void*  d_lm_head_chunk,
    int          chunk_rows,
    int          batch_tokens,
    float*       d_logits_chunk,
    cudaStream_t stream
) {
    if (!initialized_ || d_lm_head_chunk == nullptr || d_logits_chunk == nullptr ||
        chunk_rows <= 0 || batch_tokens <= 0 || batch_tokens > max_batch_) {
        return false;
    }
    const int H = static_cast<int>(cfg_.hidden_dim);
    if (batch_tokens < kTensorCoreBatchThreshold) {
        return gemm_kquant_dp4a_chunked(
            lm_head_qtype, d_lm_head_chunk, d_q8_ffn_norm_, d_logits_chunk, chunk_rows, H, batch_tokens, false, stream
        );
    }
    return gemm_kquant_tensorcore(
        lm_head_qtype, d_lm_head_chunk, d_tc_act_fp16_, d_logits_chunk, chunk_rows, H, batch_tokens, false, stream
    );
}

bool Qwen3MoeLayerKernels::dequant_single_row_to_fp32(
    uint8_t      qtype,
    const void*  d_quant_row,
    int          cols,
    float*       d_out_fp32,
    cudaStream_t stream
) {
    if (!initialized_ || d_quant_row == nullptr || d_out_fp32 == nullptr ||
        cols <= 0 || (cols % vortex::kernels::QK_K) != 0) {
        return false;
    }
    const int num_k_blocks = cols / vortex::kernels::QK_K;
    if (!vortex::kernels::launch_dequant_kquant_to_fp16(qtype, d_quant_row, d_tc_w_tile_, 1, num_k_blocks, stream)) {
        return false;
    }
    return launch_fp16_to_fp32(d_tc_w_tile_, d_out_fp32, cols, stream);
}

} // namespace vortex::moe::kernels
