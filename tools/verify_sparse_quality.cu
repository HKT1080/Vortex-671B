#include "vortex_contracts.h"
#include "vortex_format.h"
#include "io/hybrid_streamer.hpp"
#include "kernels/gguf_quants.cuh"
#include "memory/vram_ring.hpp"
#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace verify_sparse_detail {

using namespace vortex::kernels;

inline constexpr int    kMaxVerifyBatch  = 128;
inline constexpr int    kMaxVerifySeqLen = 256;
inline constexpr size_t kWeightTileHalfs = 8ULL * 1024ULL * 1024ULL; // 16 MiB

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

__device__ __forceinline__ float llama3_rope_freq(int pair) {
    constexpr float kTwoPi          = 6.28318530717958647692f;
    constexpr float kFactor         = 8.0f;
    constexpr float kLowFreqFactor  = 1.0f;
    constexpr float kHighFreqFactor = 4.0f;
    constexpr float kOldContextLen  = 8192.0f;

    float inv_freq = 1.0f / powf(kRopeTheta, static_cast<float>(2 * pair) / static_cast<float>(kHeadDim));
    const float wavelen           = kTwoPi / inv_freq;
    const float low_freq_wavelen  = kOldContextLen / kLowFreqFactor;
    const float high_freq_wavelen = kOldContextLen / kHighFreqFactor;

    if (wavelen > low_freq_wavelen) {
        inv_freq /= kFactor;
    } else if (wavelen >= high_freq_wavelen) {
        const float smooth = (kOldContextLen / wavelen - kLowFreqFactor) / (kHighFreqFactor - kLowFreqFactor);
        inv_freq = (1.0f - smooth) * (inv_freq / kFactor) + smooth * inv_freq;
    }
    return inv_freq;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float load_half_unaligned(const __half* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    const uint16_t raw = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ __half float_to_half_clamped(float v) {
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// ============================================================================
// 1. RMSNorm, Cast, Residual Scaling & Neuron-Masked SwiGLU
// ============================================================================
__global__ void rmsnorm_fp32_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __half* __restrict__      out_fp16,
    int                       dim,
    float                     eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * dim;
    __half*      o_row = out_fp16 + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_warp[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        o_row[i] = float_to_half_clamped(x_row[i] * inv * w[i]);
    }
}

__global__ void cast_fp32_to_fp16_kernel(
    const float* __restrict__ src,
    __half* __restrict__      dst,
    size_t                    total_elements) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        dst[idx] = float_to_half_clamped(src[idx]);
    }
}

__global__ void scale_fp32_inplace_kernel(
    float* __restrict__ data,
    float               scale,
    size_t              total_elements) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        data[idx] *= scale;
    }
}

__global__ void swiglu_neuron_masked_fp32_to_fp16_kernel(
    const float* __restrict__   gate,
    const float* __restrict__   up,
    const uint8_t* __restrict__ neuron_mask, // [28672], nullptr = 100% Dense
    float                       gamma,
    __half* __restrict__        out_fp16,
    int                         batch_tokens) {
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(batch_tokens) * kIntermediateDim;
    if (idx < total) {
        const int col = static_cast<int>(idx % static_cast<size_t>(kIntermediateDim));
        if (neuron_mask != nullptr && neuron_mask[col] == 0U) {
            out_fp16[idx] = __float2half(0.0f);
        } else {
            const float g = gate[idx];
            const float v = gamma * (g / (1.0f + expf(-g))) * up[idx];
            out_fp16[idx] = float_to_half_clamped(v);
        }
    }
}

// ============================================================================
// 2. On-the-Fly K-Quant -> FP16 Dequantizers
// ============================================================================
__global__ void dequant_q2_K_to_fp16_kernel(const block_q2_K* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(r) * nb + b;
    const block_q2_K& blk = W[idx];
    const float d = __half2float(blk.dm.x), dmin = __half2float(blk.dm.y);
    const int is = tid >> 4, l = tid & 15, chunk = is >> 3, rem = is & 7, shift = (rem >> 1) * 2, side = rem & 1;
    const uint8_t sc = blk.scales[is];
    const uint8_t qv = static_cast<uint8_t>((blk.qs[chunk * 32 + side * 16 + l] >> shift) & 3U);
    out[idx * QK_K + tid] = __float2half((d * (sc & 0x0FU)) * qv - (dmin * (sc >> 4)));
}

__global__ void dequant_q3_K_to_fp16_kernel(const block_q3_K* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(r) * nb + b;
    const block_q3_K& blk = W[idx];
    const float d_all = load_half_unaligned(&blk.d);
    constexpr uint32_t km1 = 0x03030303U, km2 = 0x0f0f0f0fU;
    const uint32_t a0 = load_u32_unaligned(blk.scales + 0), a1 = load_u32_unaligned(blk.scales + 4), tmp = load_u32_unaligned(blk.scales + 8);
    uint32_t aux[4];
    aux[0] = (a0 & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
    aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    const int is = tid >> 4, l = tid & 15, chunk = is >> 3, rem = is & 7, j = rem >> 1, side = rem & 1;
    const uint8_t rsc = static_cast<uint8_t>((aux[is >> 2] >> ((is & 3) * 8)) & 0xFFU);
    const float dl = d_all * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(rsc)) - 32);
    const uint8_t m = static_cast<uint8_t>(1U << (chunk * 4 + j));
    const int32_t q3 = static_cast<int32_t>((blk.qs[chunk * 32 + side * 16 + l] >> (j * 2)) & 3U) - ((blk.hmask[side * 16 + l] & m) ? 0 : 4);
    out[idx * QK_K + tid] = __float2half(dl * static_cast<float>(q3));
}

__global__ void dequant_q4_K_to_fp16_kernel(const block_q4_K* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(r) * nb + b;
    const block_q4_K& blk = W[idx];
    const float d = __half2float(blk.dm.x), dmin = __half2float(blk.dm.y);
    const int sub = tid >> 5, g = sub >> 1, is_hi = sub & 1, l = tid & 31;
    uint8_t sc = 0, mn = 0; get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qbyte = blk.qs[g * 32 + l];
    const uint8_t qv = is_hi ? static_cast<uint8_t>(qbyte >> 4) : static_cast<uint8_t>(qbyte & 0x0FU);
    out[idx * QK_K + tid] = __float2half((d * sc) * qv - (dmin * mn));
}

__global__ void dequant_q5_K_to_fp16_kernel(const block_q5_K* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(r) * nb + b;
    const block_q5_K& blk = W[idx];
    const float d = __half2float(blk.dm.x), dmin = __half2float(blk.dm.y);
    const int sub = tid >> 5, g = sub >> 1, is_hi = sub & 1, l = tid & 31;
    uint8_t sc = 0, mn = 0; get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qbyte = blk.qs[g * 32 + l];
    const uint8_t lo4 = is_hi ? static_cast<uint8_t>(qbyte >> 4) : static_cast<uint8_t>(qbyte & 0x0FU);
    const uint8_t hi1 = (blk.qh[l] & static_cast<uint8_t>(1U << sub)) ? 16U : 0U;
    out[idx * QK_K + tid] = __float2half((d * sc) * (lo4 + hi1) - (dmin * mn));
}

__global__ void dequant_q6_K_to_fp16_kernel(const block_q6_K* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(r) * nb + b;
    const block_q6_K& blk = W[idx];
    const float d = load_half_unaligned(&blk.d);
    const int n_half = tid >> 7, rem = tid & 127, g = rem >> 5, l = rem & 31;
    const int is = n_half * 8 + g * 2 + (l >> 4);
    const int ql_idx = n_half * 64 + (g & 1) * 32 + l, ql_sh = (g >> 1) * 4;
    const int qh_idx = n_half * 32 + l, qh_sh = g * 2;
    const int32_t q6 = static_cast<int32_t>(((blk.ql[ql_idx] >> ql_sh) & 0x0FU) | (((blk.qh[qh_idx] >> qh_sh) & 3U) << 4)) - 32;
    out[idx * QK_K + tid] = __float2half(d * static_cast<float>(blk.scales[is]) * static_cast<float>(q6));
}

__global__ void dequant_q8_0_to_fp16_kernel(const block_q8_0* __restrict__ W, __half* __restrict__ out, int nb) {
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t sidx = static_cast<size_t>(r) * nb + b;
    const block_q8_0& blk = W[sidx * 8ULL + static_cast<size_t>(tid >> 5)];
    out[sidx * QK_K + tid] = __float2half(load_half_unaligned(&blk.d) * static_cast<float>(blk.qs[tid & 31]));
}

// ============================================================================
// 3. RoPE + FP8 KV Cache + Causal GQA Attention
// ============================================================================
__global__ void rope_q_kernel(float* __restrict__ q, int past_len) {
    const int b = blockIdx.y, head = blockIdx.x, pair = threadIdx.x;
    const float angle = static_cast<float>(past_len + b) * llama3_rope_freq(pair);
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);
    const size_t base = (static_cast<size_t>(b) * kNumQHeads + head) * kHeadDim + 2 * pair;
    const float x0 = q[base], x1 = q[base + 1];
    q[base]     = x0 * c - x1 * s;
    q[base + 1] = x0 * s + x1 * c;
}

__global__ void rope_and_store_kv_fp8_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    Fp8KvCacheView            kv_cache,
    int                       layer_idx,
    int                       past_len) {
    const int b = blockIdx.y, kv_head = blockIdx.x, tid = threadIdx.x;
    const int pos = past_len + b;
    const size_t in_base = (static_cast<size_t>(b) * kNumKvHeads + kv_head) * kHeadDim;

    const int pair = tid >> 1;
    const float angle = static_cast<float>(pos) * llama3_rope_freq(pair);
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);

    const float k0 = k_in[in_base + 2 * pair], k1 = k_in[in_base + 2 * pair + 1];
    const float k_val = ((tid & 1) == 0) ? (k0 * c - k1 * s) : (k0 * s + k1 * c);
    const float v_val = v_in[in_base + tid];

    float k_max = warp_reduce_max(fabsf(k_val));
    float v_max = warp_reduce_max(fabsf(v_val));

    __shared__ float s_kmax[4], s_vmax[4];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { s_kmax[warp] = k_max; s_vmax[warp] = v_max; }
    __syncthreads();

    __shared__ float s_k_inv, s_v_inv;
    const size_t scale_idx = (static_cast<size_t>(layer_idx) * kv_cache.max_seq_len + pos) * kNumKvHeads + kv_head;
    if (warp == 0) {
        float km = (lane < 4) ? s_kmax[lane] : 0.0f;
        float vm = (lane < 4) ? s_vmax[lane] : 0.0f;
        km = warp_reduce_max(km);
        vm = warp_reduce_max(vm);
        if (lane == 0) {
            kv_cache.k_scales[scale_idx] = __float2half(fmaxf(km / 448.0f, 1e-8f));
            kv_cache.v_scales[scale_idx] = __float2half(fmaxf(vm / 448.0f, 1e-8f));
            s_k_inv = 1.0f / __half2float(kv_cache.k_scales[scale_idx]);
            s_v_inv = 1.0f / __half2float(kv_cache.v_scales[scale_idx]);
        }
    }
    __syncthreads();

    const size_t kv_idx = scale_idx * kHeadDim + tid;
    kv_cache.k_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(k_val * s_k_inv, -448.0f), 448.0f));
    kv_cache.v_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(v_val * s_v_inv, -448.0f), 448.0f));
}

__global__ void gqa_fp8_attention_kernel(
    const float* __restrict__ q,
    Fp8KvCacheView            kv_cache,
    float* __restrict__       out,
    int                       layer_idx,
    int                       past_len) {
    const int b = blockIdx.y, q_head = blockIdx.x, tid = threadIdx.x;
    const int kv_head = q_head / kGqaRatio;
    const int q_pos   = past_len + b;

    const float inv_sd = rsqrtf(static_cast<float>(kHeadDim));
    const size_t q_idx = (static_cast<size_t>(b) * kNumQHeads + q_head) * kHeadDim + tid;
    const float q_val  = q[q_idx] * inv_sd;

    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_warp[4], s_score;
    float m_prev = -1e30f, l_prev = 0.0f, acc = 0.0f;
    const size_t layer_base = static_cast<size_t>(layer_idx) * kv_cache.max_seq_len;

    for (int k_pos = 0; k_pos <= q_pos; ++k_pos) {
        const size_t scale_idx = (layer_base + k_pos) * kNumKvHeads + kv_head;
        const size_t kv_idx    = scale_idx * kHeadDim + tid;
        const float k_val      = static_cast<float>(kv_cache.k_cache[kv_idx]) * __half2float(kv_cache.k_scales[scale_idx]);

        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_warp[warp] = dot;
        __syncthreads();

        if (warp == 0) {
            float tot = (lane < 4) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_score = tot;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float beta  = expf(score - m_new);
        l_prev = l_prev * alpha + beta;
        m_prev = m_new;

        const float v_val = static_cast<float>(kv_cache.v_cache[kv_idx]) * __half2float(kv_cache.v_scales[scale_idx]);
        acc = acc * alpha + beta * v_val;
    }
    out[q_idx] = (l_prev > 0.0f) ? (acc / l_prev) : 0.0f;
}

// ============================================================================
// 4. Static Neuron Importance & Per-Neuron Energy Calibration Kernels
// ============================================================================
__global__ void row_l2_norms_kernel(
    const __half* __restrict__ w_tile,
    int                        cols,
    float* __restrict__        row_norms_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* ptr = w_tile + static_cast<size_t>(row) * cols;

    float acc = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float v = __half2float(ptr[c]);
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);

    __shared__ float sw[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sw[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) row_norms_out[row] = sqrtf(fmaxf(tot, 0.0f));
    }
}

__global__ void accum_col_sq_norms_kernel(
    const __half* __restrict__ w_tile,
    int                        tile_rows,
    int                        cols,
    float* __restrict__        col_sq_out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < tile_rows; ++r) {
        const float v = __half2float(w_tile[static_cast<size_t>(r) * cols + c]);
        acc += v * v;
    }
    col_sq_out[c] += acc;
}

__global__ void compute_neuron_imp_and_energy_kernel(
    const float* __restrict__  norm_gate,   // [28672]
    const float* __restrict__  norm_up,     // [28672]
    const float* __restrict__  col_sq_down, // [28672]
    const __half* __restrict__ ffn_act,     // [B, 28672]
    int                        batch_tokens,
    float* __restrict__        imp_out,     // [28672] ||Wg[i]|| * ||Wu[i]|| * ||Wd[:,i]||
    float* __restrict__        energy_out) { // [28672] sum_b (act[b,i] * ||Wd[:,i]||)^2
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kIntermediateDim) return;

    const float nd = sqrtf(fmaxf(col_sq_down[i], 0.0f));
    imp_out[i] = norm_gate[i] * norm_up[i] * nd;

    float e = 0.0f;
    for (int b = 0; b < batch_tokens; ++b) {
        const float a = __half2float(ffn_act[static_cast<size_t>(b) * kIntermediateDim + i]) * nd;
        e += a * a;
    }
    energy_out[i] = e;
}

} // namespace verify_sparse_detail

// ============================================================================
// HOST ENGINE & VERIFICATION DRIVER
// ============================================================================
namespace {

using namespace vortex;
using namespace vortex::kernels;
using namespace vortex::tokenizer;
using namespace verify_sparse_detail;

inline float fp16_to_fp32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant, e = 113U;
            while ((m & 0x0400U) == 0) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x03FFU) << 13);
        }
    } else if (exp == 31U) bits = sign | 0x7F800000U | (mant << 13);
    else bits = sign | ((exp + 112U) << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

size_t quant_row_bytes(uint32_t qtype, int cols) {
    const size_t nb = static_cast<size_t>(cols / QK_K);
    switch (qtype) {
        case kQuantQ8_0: return static_cast<size_t>(cols / 32) * sizeof(block_q8_0);
        case kQuantQ2_K: return nb * sizeof(block_q2_K);
        case kQuantQ3_K: return nb * sizeof(block_q3_K);
        case kQuantQ4_K: return nb * sizeof(block_q4_K);
        case kQuantQ5_K: return nb * sizeof(block_q5_K);
        case kQuantQ6_K: return nb * sizeof(block_q6_K);
        default:         return 0ULL;
    }
}

void dequant_row_host(uint32_t qtype, const uint8_t* src, float* y, int cols) {
    if (qtype == kQuantQ8_0) {
        const auto* x = reinterpret_cast<const block_q8_0*>(src);
        for (int i = 0; i < cols / 32; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d = fp16_to_fp32_host(rd);
            for (int l = 0; l < 32; ++l) *y++ = d * static_cast<float>(x[i].qs[l]);
        }
        return;
    }
    const int nb = cols / QK_K;
    if (qtype == kQuantQ2_K) {
        const auto* x = reinterpret_cast<const block_q2_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32_host(dm[0]), dmin = fp16_to_fp32_host(dm[1]);
            const uint8_t* q = x[i].qs; int is = 0;
            for (int n = 0; n < QK_K; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = x[i].scales[is++]; float dl = d * (sc & 0xFU), ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l] >> shift) & 3U) - ml;
                    sc = x[i].scales[is++]; dl = d * (sc & 0xFU); ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16] >> shift) & 3U) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
    } else if (qtype == kQuantQ3_K) {
        const auto* x = reinterpret_cast<const block_q3_K*>(src);
        constexpr uint32_t km1 = 0x03030303U, km2 = 0x0f0f0f0fU;
        for (int i = 0; i < nb; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d_all = fp16_to_fp32_host(rd);
            const uint8_t* q = x[i].qs; const uint8_t* hm = x[i].hmask;
            uint32_t aux[4]{}; std::memcpy(aux, x[i].scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
            aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
            uint8_t m = 1; int is = 0;
            for (int n = 0; n < QK_K; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int>((q[l] >> shift) & 3U) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int>((q[l + 16] >> shift) & 3U) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2; m = static_cast<uint8_t>(m << 1);
                }
                q += 32;
            }
        }
    } else if (qtype == kQuantQ4_K) {
        const auto* x = reinterpret_cast<const block_q4_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32_host(dm[0]), dmin = fp16_to_fp32_host(dm[1]);
            const uint8_t* q = x[i].qs; int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is, x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, x[i].scales, sc, m); const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xFU) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)   - m2;
                q += 32; is += 2;
            }
        }
    } else if (qtype == kQuantQ5_K) {
        const auto* x = reinterpret_cast<const block_q5_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32_host(dm[0]), dmin = fp16_to_fp32_host(dm[1]);
            const uint8_t* ql = x[i].qs; const uint8_t* qh = x[i].qh;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is, x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, x[i].scales, sc, m); const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xFU) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 = static_cast<uint8_t>(u1 << 2); u2 = static_cast<uint8_t>(u2 << 2);
            }
        }
    } else if (qtype == kQuantQ6_K) {
        const auto* x = reinterpret_cast<const block_q6_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d = fp16_to_fp32_host(rd);
            const uint8_t* ql = x[i].ql; const uint8_t* qh = x[i].qh; const int8_t* sc = x[i].scales;
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xFU) | (((qh[l] >> 0) & 3U) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xFU) | (((qh[l] >> 2) & 3U) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3U) << 4)) - 32);
                    const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3U) << 4)) - 32);
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    }
}

bool read_file_exact(HANDLE h, uint64_t off, void* dst, size_t bytes) {
    LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(off);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = bytes;
    while (rem > 0) {
        const DWORD c = static_cast<DWORD>(std::min<size_t>(rem, 64ULL * 1024ULL * 1024ULL));
        DWORD g = 0;
        if (!ReadFile(h, p, c, &g, nullptr) || g != c) return false;
        p += c; rem -= c;
    }
    return true;
}

double vec_cosine(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) return 0.0;
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

size_t count_nonfinite(const std::vector<float>& v) {
    size_t bad = 0;
    for (float x : v) {
        if (!std::isfinite(x)) ++bad;
    }
    return bad;
}

struct PruneConfig {
    std::string          name;
    std::vector<uint8_t> is_skip_ffn;   // [80] 1 = bo FFN, giu 100% Attention
    std::vector<float>   keep_ratio;    // [80] 1.0 = Dense 100%, <1.0 = giu Top-K sorted neurons
    bool                 use_res_scale = true;
    bool                 use_energy_sort = false; // false = static weight norm; true = calibration energy
};

struct EvalMetrics {
    double est_nvme_gib   = 0.0; // Uoc tinh luu luong NVMe/pass o V3 (80 Attn RAM + 4 FFN VRAM)
    double energy_kept    = 100.0;
    double logits_cosine  = 1.0;
    double top1_match_pct = 100.0;
    double top5_match_pct = 100.0;
    size_t nan_count      = 0;
};

class PruningVerifier {
public:
    bool init(const std::wstring& vtx_path) {
        HANDLE h = CreateFileW(vtx_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "[VerifyPrune] Khong mo duoc %ls\n", vtx_path.c_str());
            return false;
        }
        if (!read_file_exact(h, 0, &hdr_, sizeof(hdr_)) || hdr_.magic != kVtx70bMagic) {
            std::fprintf(stderr, "[VerifyPrune] Header VTX70B02 khong hop le!\n");
            CloseHandle(h);
            return false;
        }

        tok_emb_rb_ = quant_row_bytes(hdr_.tok_emb_type, kHiddenDim);
        h_tok_emb_.resize(hdr_.tok_emb_bytes);
        if (!read_file_exact(h, hdr_.tok_emb_offset, h_tok_emb_.data(), hdr_.tok_emb_bytes)) {
            CloseHandle(h);
            return false;
        }

        std::vector<float> h_out_norm(kHiddenDim);
        if (!read_file_exact(h, hdr_.output_norm_offset, h_out_norm.data(), hdr_.output_norm_bytes)) {
            CloseHandle(h);
            return false;
        }
        if (cudaMalloc(&d_output_norm_, hdr_.output_norm_bytes) != cudaSuccess ||
            cudaMemcpy(d_output_norm_, h_out_norm.data(), hdr_.output_norm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            CloseHandle(h);
            return false;
        }

        if (cudaMalloc(&d_lm_head_, hdr_.lm_head_bytes) != cudaSuccess) {
            CloseHandle(h);
            return false;
        }
        std::vector<uint8_t> tmp(32ULL * 1024ULL * 1024ULL);
        size_t done = 0;
        while (done < hdr_.lm_head_bytes) {
            const size_t cur = std::min(tmp.size(), static_cast<size_t>(hdr_.lm_head_bytes - done));
            if (!read_file_exact(h, hdr_.lm_head_offset + done, tmp.data(), cur) ||
                cudaMemcpy(static_cast<uint8_t*>(d_lm_head_) + done, tmp.data(), cur, cudaMemcpyHostToDevice) != cudaSuccess) {
                CloseHandle(h);
                return false;
            }
            done += cur;
        }
        CloseHandle(h);

        std::vector<LayerDescriptor> descs;
        descs.reserve(hdr_.num_layers);
        for (uint32_t l = 0; l < hdr_.num_layers; ++l) {
            descs.push_back(LayerDescriptor{ hdr_.layers[l].file_offset, static_cast<size_t>(hdr_.layers[l].size_bytes) });
        }
        if (!streamer_.open(vtx_path, descs, UINT32_MAX, 3500ULL * 1024ULL * 1024ULL) ||
            !pipeline_.init(&streamer_)) {
            return false;
        }

        kv_.max_seq_len = kMaxVerifySeqLen;
        const size_t kv_b = static_cast<size_t>(hdr_.num_layers) * kMaxVerifySeqLen * kNumKvHeads * kHeadDim;
        const size_t sc_b = static_cast<size_t>(hdr_.num_layers) * kMaxVerifySeqLen * kNumKvHeads * sizeof(__half);

        auto alloc_ok = [](auto** p, size_t bytes) -> bool {
            return cudaMalloc(p, bytes) == cudaSuccess;
        };

        bool ok = alloc_ok(&kv_.k_cache, kv_b)
               && alloc_ok(&kv_.v_cache, kv_b)
               && alloc_ok(&kv_.k_scales, sc_b)
               && alloc_ok(&kv_.v_scales, sc_b)
               && alloc_ok(&d_hidden_,       static_cast<size_t>(kMaxVerifyBatch) * kHiddenDim * sizeof(float))
               && alloc_ok(&d_h_pre_ffn_,    static_cast<size_t>(kMaxVerifyBatch) * kHiddenDim * sizeof(float))
               && alloc_ok(&d_q_,            static_cast<size_t>(kMaxVerifyBatch) * kHiddenDim * sizeof(float))
               && alloc_ok(&d_k_,            static_cast<size_t>(kMaxVerifyBatch) * kKvDim * sizeof(float))
               && alloc_ok(&d_v_,            static_cast<size_t>(kMaxVerifyBatch) * kKvDim * sizeof(float))
               && alloc_ok(&d_attn_out_,     static_cast<size_t>(kMaxVerifyBatch) * kHiddenDim * sizeof(float))
               && alloc_ok(&d_gate_,         static_cast<size_t>(kMaxVerifyBatch) * kIntermediateDim * sizeof(float))
               && alloc_ok(&d_up_,           static_cast<size_t>(kMaxVerifyBatch) * kIntermediateDim * sizeof(float))
               && alloc_ok(&d_act_fp16_,     static_cast<size_t>(kMaxVerifyBatch) * kIntermediateDim * sizeof(__half))
               && alloc_ok(&d_w_tile_,       kWeightTileHalfs * sizeof(__half))
               && alloc_ok(&d_logits_,       static_cast<size_t>(kMaxVerifyBatch) * hdr_.vocab_size * sizeof(float))
               && alloc_ok(&d_norm_gate_,    static_cast<size_t>(kIntermediateDim) * sizeof(float))
               && alloc_ok(&d_norm_up_,      static_cast<size_t>(kIntermediateDim) * sizeof(float))
               && alloc_ok(&d_col_sq_down_,  static_cast<size_t>(kIntermediateDim) * sizeof(float))
               && alloc_ok(&d_imp_tmp_,      static_cast<size_t>(kIntermediateDim) * sizeof(float))
               && alloc_ok(&d_energy_tmp_,   static_cast<size_t>(kIntermediateDim) * sizeof(float))
               && alloc_ok(&d_neuron_mask_,  static_cast<size_t>(kIntermediateDim) * sizeof(uint8_t));

        if (!ok) {
            std::fprintf(stderr, "[VerifyPrune] cudaMalloc that bai!\n");
            shutdown();
            return false;
        }

        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
            shutdown();
            return false;
        }
        cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH);

        bi_scores_.assign(hdr_.num_layers, 0.0);
        skip_scales_.assign(hdr_.num_layers, 1.0f);
        neuron_imp_.assign(hdr_.num_layers, std::vector<float>(kIntermediateDim, 0.0f));
        neuron_energy_.assign(hdr_.num_layers, std::vector<float>(kIntermediateDim, 0.0f));
        return true;
    }

    void shutdown() {
        pipeline_.shutdown();
        streamer_.close();
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_neuron_mask_); freep(d_energy_tmp_); freep(d_imp_tmp_);
        freep(d_col_sq_down_); freep(d_norm_up_); freep(d_norm_gate_);
        freep(d_logits_); freep(d_w_tile_); freep(d_act_fp16_);
        freep(d_up_); freep(d_gate_); freep(d_attn_out_);
        freep(d_v_); freep(d_k_); freep(d_q_);
        freep(d_h_pre_ffn_); freep(d_hidden_);
        freep(kv_.v_scales); freep(kv_.k_scales); freep(kv_.v_cache); freep(kv_.k_cache);
        freep(d_lm_head_); freep(d_output_norm_);
    }

    const Vtx70bHeader& header() const { return hdr_; }
    const std::vector<double>& bi_scores() const { return bi_scores_; }
    const std::vector<float>&  skip_scales() const { return skip_scales_; }

    // Pass 1: Chay Full Dense 80L + Do BI_l, Residual Scale s_l, va Neuron Importance / Energy
    bool run_dense_and_calibrate(
        const std::vector<int32_t>& tokens,
        std::vector<float>&         out_logits
    ) {
        const int B = static_cast<int>(tokens.size());
        if (B <= 0 || B > kMaxVerifyBatch || B > kMaxVerifySeqLen) return false;

        upload_embeddings(tokens.data(), B);
        clear_kv_cache();

        std::vector<float> h_pre(static_cast<size_t>(B) * kHiddenDim);
        std::vector<float> h_post(static_cast<size_t>(B) * kHiddenDim);
        bool ok = true;

        const auto t0 = std::chrono::steady_clock::now();
        pipeline_.run_pass([&](void* d_layer, uint32_t l, size_t, uint64_t, cudaStream_t stream) {
            if (!ok) return;
            cublasSetStream(cublas_, stream);
            const auto& e = hdr_.layers[l];
            const auto* base = static_cast<const uint8_t*>(d_layer);

            run_attention_block(base, e, B, 0, static_cast<int>(l), stream);
            cudaMemcpyAsync(d_h_pre_ffn_, d_hidden_, static_cast<size_t>(B) * kHiddenDim * sizeof(float), cudaMemcpyDeviceToDevice, stream);

            rmsnorm_fp32_to_fp16_kernel<<<B, 256, 0, stream>>>(
                d_hidden_, reinterpret_cast<const float*>(base + e.off_ffn_norm), d_act_fp16_, kHiddenDim, kRmsEps);

            gemm_kquant_tc(e.type_wgate, base + e.off_wgate, d_act_fp16_, d_gate_, kIntermediateDim, kHiddenDim, B, false, stream, d_norm_gate_, nullptr);
            gemm_kquant_tc(e.type_wup,   base + e.off_wup,   d_act_fp16_, d_up_,   kIntermediateDim, kHiddenDim, B, false, stream, d_norm_up_,   nullptr);

            const size_t total_ffn = static_cast<size_t>(B) * kIntermediateDim;
            swiglu_neuron_masked_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_gate_, d_up_, nullptr, 1.0f, d_act_fp16_, B);

            cudaMemsetAsync(d_col_sq_down_, 0, static_cast<size_t>(kIntermediateDim) * sizeof(float), stream);
            gemm_kquant_tc(e.type_wdown, base + e.off_wdown, d_act_fp16_, d_hidden_, kHiddenDim, kIntermediateDim, B, true, stream, nullptr, d_col_sq_down_);

            compute_neuron_imp_and_energy_kernel<<<(kIntermediateDim + 255) / 256, 256, 0, stream>>>(
                d_norm_gate_, d_norm_up_, d_col_sq_down_, d_act_fp16_, B, d_imp_tmp_, d_energy_tmp_);

            cudaMemcpyAsync(neuron_imp_[l].data(),    d_imp_tmp_,    static_cast<size_t>(kIntermediateDim) * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(neuron_energy_[l].data(), d_energy_tmp_, static_cast<size_t>(kIntermediateDim) * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_pre.data(),             d_h_pre_ffn_,  static_cast<size_t>(B) * kHiddenDim * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_post.data(),            d_hidden_,     static_cast<size_t>(B) * kHiddenDim * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) { ok = false; return; }

            if (count_nonfinite(h_post) > 0) {
                std::fprintf(stderr, "[VerifyPrune] FATAL: NaN tai Layer %u!\n", l);
                ok = false; return;
            }

            double sum_cos = 0.0;
            double sum_dot = 0.0;
            double sum_pre2 = 0.0;
            for (int b = 0; b < B; ++b) {
                const float* pr = h_pre.data()  + static_cast<size_t>(b) * kHiddenDim;
                const float* po = h_post.data() + static_cast<size_t>(b) * kHiddenDim;
                sum_cos += vec_cosine(pr, po, kHiddenDim);
                for (int d = 0; d < kHiddenDim; ++d) {
                    sum_dot  += static_cast<double>(pr[d]) * po[d];
                    sum_pre2 += static_cast<double>(pr[d]) * pr[d];
                }
            }
            bi_scores_[l]   = 1.0 - (sum_cos / static_cast<double>(B));
            const double s  = (sum_pre2 > 1e-12) ? (sum_dot / sum_pre2) : 1.0;
            skip_scales_[l] = static_cast<float>(std::clamp(s, 0.98, 1.15));
        });

        if (!ok) return false;
        if (!run_lm_head(B, out_logits)) return false;

        const size_t nans = count_nonfinite(out_logits);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[Pass 1 Dense + Calibrate BI_l & Neuron Sorting] Hoan tat 80L trong %.2fs | Logits NaN=%zu\n", secs, nans);
        return (nans == 0);
    }

    // In bao cao do tap trung nang luong sau khi sap xep 28,672 no-ron theo trong so tinh vs nang luong
    void print_neuron_concentration_report() const {
        double static_50 = 0.0, static_60 = 0.0, static_70 = 0.0;
        double calib_50  = 0.0, calib_60  = 0.0, calib_70  = 0.0;
        int cnt = 0;

        std::vector<int> idx(kIntermediateDim);
        for (uint32_t l = 4; l <= 75; ++l) {
            const auto& imp = neuron_imp_[l];
            const auto& ene = neuron_energy_[l];
            double tot_e = 0.0;
            for (float v : ene) tot_e += static_cast<double>(v);
            if (tot_e <= 1e-12) continue;

            // 1. Sap xep theo Static Weight Norm (khong phu thuoc prompt)
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return imp[static_cast<size_t>(a)] > imp[static_cast<size_t>(b)]; });
            double acc = 0.0;
            for (int i = 0; i < kIntermediateDim; ++i) {
                acc += static_cast<double>(ene[static_cast<size_t>(idx[static_cast<size_t>(i)])]);
                if (i == kIntermediateDim * 50 / 100 - 1) static_50 += 100.0 * acc / tot_e;
                if (i == kIntermediateDim * 60 / 100 - 1) static_60 += 100.0 * acc / tot_e;
                if (i == kIntermediateDim * 70 / 100 - 1) static_70 += 100.0 * acc / tot_e;
            }

            // 2. Sap xep theo Calibration Energy (tran ly thuyet Static Permutation co imatrix)
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ene[static_cast<size_t>(a)] > ene[static_cast<size_t>(b)]; });
            acc = 0.0;
            for (int i = 0; i < kIntermediateDim; ++i) {
                acc += static_cast<double>(ene[static_cast<size_t>(idx[static_cast<size_t>(i)])]);
                if (i == kIntermediateDim * 50 / 100 - 1) calib_50 += 100.0 * acc / tot_e;
                if (i == kIntermediateDim * 60 / 100 - 1) calib_60 += 100.0 * acc / tot_e;
                if (i == kIntermediateDim * 70 / 100 - 1) calib_70 += 100.0 * acc / tot_e;
            }
            ++cnt;
        }

        if (cnt > 0) {
            std::printf("\n  [Khao sat tap trung nang luong 28,672 no-ron tren 72 lop giua]\n");
            std::printf("    Static Weight Norm (||Wg||*||Wu||*||Wd||) -> Top-50%%: %5.1f%% | Top-60%%: %5.1f%% | Top-70%%: %5.1f%%\n",
                        static_50 / cnt, static_60 / cnt, static_70 / cnt);
            std::printf("    Calibration Energy (Offline imatrix)      -> Top-50%%: %5.1f%% | Top-60%%: %5.1f%% | Top-70%%: %5.1f%%\n",
                        calib_50 / cnt, calib_60 / cnt, calib_70 / cnt);
        }
    }

    EvalMetrics evaluate_config(
        const std::vector<int32_t>& tokens,
        const std::vector<float>&   dense_logits,
        const PruneConfig&          cfg
    ) {
        const int B = static_cast<int>(tokens.size());
        EvalMetrics m{};
        if (B <= 0 || B > kMaxVerifyBatch || B > kMaxVerifySeqLen) { m.nan_count = 1; return m; }

        std::vector<std::vector<uint8_t>> masks;
        std::vector<float> gammas;
        double avg_kept_e = 100.0;
        build_static_masks(cfg, masks, gammas, avg_kept_e, m.est_nvme_gib);
        m.energy_kept = avg_kept_e;

        upload_embeddings(tokens.data(), B);
        clear_kv_cache();

        pipeline_.run_pass([&](void* d_layer, uint32_t l, size_t, uint64_t, cudaStream_t stream) {
            cublasSetStream(cublas_, stream);
            const auto& e = hdr_.layers[l];
            const auto* base = static_cast<const uint8_t*>(d_layer);

            run_attention_block(base, e, B, 0, static_cast<int>(l), stream);

            if (cfg.is_skip_ffn[l]) {
                if (cfg.use_res_scale && std::fabs(skip_scales_[l] - 1.0f) > 1e-4f) {
                    const size_t n = static_cast<size_t>(B) * kHiddenDim;
                    scale_fp32_inplace_kernel<<<static_cast<unsigned int>((n + 255ULL) / 256ULL), 256, 0, stream>>>(
                        d_hidden_, skip_scales_[l], n);
                }
                if (l == hdr_.num_layers - 1U) cudaStreamSynchronize(stream);
                return;
            }

            const uint8_t* mask_gpu = nullptr;
            if (!masks[l].empty()) {
                cudaMemcpyAsync(d_neuron_mask_, masks[l].data(), kIntermediateDim * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
                mask_gpu = d_neuron_mask_;
            }

            rmsnorm_fp32_to_fp16_kernel<<<B, 256, 0, stream>>>(
                d_hidden_, reinterpret_cast<const float*>(base + e.off_ffn_norm), d_act_fp16_, kHiddenDim, kRmsEps);
            gemm_kquant_tc(e.type_wgate, base + e.off_wgate, d_act_fp16_, d_gate_, kIntermediateDim, kHiddenDim, B, false, stream, nullptr, nullptr);
            gemm_kquant_tc(e.type_wup,   base + e.off_wup,   d_act_fp16_, d_up_,   kIntermediateDim, kHiddenDim, B, false, stream, nullptr, nullptr);

            const size_t total_ffn = static_cast<size_t>(B) * kIntermediateDim;
            swiglu_neuron_masked_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_gate_, d_up_, mask_gpu, gammas[l], d_act_fp16_, B);

            gemm_kquant_tc(e.type_wdown, base + e.off_wdown, d_act_fp16_, d_hidden_, kHiddenDim, kIntermediateDim, B, true, stream, nullptr, nullptr);
            if (l == hdr_.num_layers - 1U) cudaStreamSynchronize(stream);
        });

        std::vector<float> test_logits;
        run_lm_head(B, test_logits);

        m.nan_count = count_nonfinite(test_logits);
        if (m.nan_count > 0) {
            m.logits_cosine = 0.0; m.top1_match_pct = 0.0; m.top5_match_pct = 0.0;
            return m;
        }

        const int V = static_cast<int>(hdr_.vocab_size);
        double sum_cos = 0.0;
        int top1_hits = 0, top5_hits = 0;

        for (int b = 0; b < B; ++b) {
            const float* dl = dense_logits.data() + static_cast<size_t>(b) * V;
            const float* sl = test_logits.data()  + static_cast<size_t>(b) * V;
            sum_cos += vec_cosine(dl, sl, V);

            int32_t d_best = 0;
            float   d_max  = dl[0];
            for (int v = 1; v < V; ++v) {
                if (dl[v] > d_max) { d_max = dl[v]; d_best = v; }
            }

            int32_t s_top5[5] = { 0, 0, 0, 0, 0 };
            float   s_val5[5] = { -1e38f, -1e38f, -1e38f, -1e38f, -1e38f };
            for (int v = 0; v < V; ++v) {
                const float val = sl[v];
                if (val > s_val5[4]) {
                    s_val5[4] = val; s_top5[4] = v;
                    for (int k = 4; k > 0 && s_val5[k] > s_val5[k - 1]; --k) {
                        std::swap(s_val5[k], s_val5[k - 1]);
                        std::swap(s_top5[k], s_top5[k - 1]);
                    }
                }
            }
            if (s_top5[0] == d_best) ++top1_hits;
            for (int k = 0; k < 5; ++k) {
                if (s_top5[k] == d_best) { ++top5_hits; break; }
            }
        }

        m.logits_cosine  = sum_cos / static_cast<double>(B);
        m.top1_match_pct = 100.0 * static_cast<double>(top1_hits) / static_cast<double>(B);
        m.top5_match_pct = 100.0 * static_cast<double>(top5_hits) / static_cast<double>(B);
        return m;
    }

    void generate_sample(
        const std::vector<int32_t>& prompt_ids,
        const PruneConfig&          cfg,
        const Llama3Tokenizer&      tok,
        int                         max_new_tokens
    ) {
        const int P = static_cast<int>(prompt_ids.size());
        if (P <= 0 || P > kMaxVerifyBatch || P + max_new_tokens > kMaxVerifySeqLen) {
            std::printf("[ERROR: Prompt qua dai]\n");
            return;
        }

        std::vector<std::vector<uint8_t>> masks;
        std::vector<float> gammas;
        double dummy_e = 0.0, dummy_nvme = 0.0;
        build_static_masks(cfg, masks, gammas, dummy_e, dummy_nvme);

        clear_kv_cache();
        int past_len = 0;

        auto run_step = [&](const int32_t* ids, int B, std::vector<float>& logits_out) -> bool {
            upload_embeddings(ids, B);
            pipeline_.run_pass([&](void* d_layer, uint32_t l, size_t, uint64_t, cudaStream_t stream) {
                cublasSetStream(cublas_, stream);
                const auto& e = hdr_.layers[l];
                const auto* base = static_cast<const uint8_t*>(d_layer);

                run_attention_block(base, e, B, past_len, static_cast<int>(l), stream);

                if (cfg.is_skip_ffn[l]) {
                    if (cfg.use_res_scale && std::fabs(skip_scales_[l] - 1.0f) > 1e-4f) {
                        const size_t n = static_cast<size_t>(B) * kHiddenDim;
                        scale_fp32_inplace_kernel<<<static_cast<unsigned int>((n + 255ULL) / 256ULL), 256, 0, stream>>>(
                            d_hidden_, skip_scales_[l], n);
                    }
                    if (l == hdr_.num_layers - 1U) cudaStreamSynchronize(stream);
                    return;
                }

                const uint8_t* mask_gpu = nullptr;
                if (!masks[l].empty()) {
                    cudaMemcpyAsync(d_neuron_mask_, masks[l].data(), kIntermediateDim * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
                    mask_gpu = d_neuron_mask_;
                }

                rmsnorm_fp32_to_fp16_kernel<<<B, 256, 0, stream>>>(
                    d_hidden_, reinterpret_cast<const float*>(base + e.off_ffn_norm), d_act_fp16_, kHiddenDim, kRmsEps);
                gemm_kquant_tc(e.type_wgate, base + e.off_wgate, d_act_fp16_, d_gate_, kIntermediateDim, kHiddenDim, B, false, stream, nullptr, nullptr);
                gemm_kquant_tc(e.type_wup,   base + e.off_wup,   d_act_fp16_, d_up_,   kIntermediateDim, kHiddenDim, B, false, stream, nullptr, nullptr);

                const size_t total_ffn = static_cast<size_t>(B) * kIntermediateDim;
                swiglu_neuron_masked_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_gate_, d_up_, mask_gpu, gammas[l], d_act_fp16_, B);
                gemm_kquant_tc(e.type_wdown, base + e.off_wdown, d_act_fp16_, d_hidden_, kHiddenDim, kIntermediateDim, B, true, stream, nullptr, nullptr);
                if (l == hdr_.num_layers - 1U) cudaStreamSynchronize(stream);
            });

            past_len += B;
            if (!run_lm_head(B, logits_out)) return false;
            return (count_nonfinite(logits_out) == 0);
        };

        std::vector<float> logits;
        if (!run_step(prompt_ids.data(), P, logits)) {
            std::printf("[NaN/Error tai Prefill]\n");
            return;
        }

        const int V = static_cast<int>(hdr_.vocab_size);
        auto pick_argmax = [&](const float* row) -> int32_t {
            int32_t best = 0; float mx = row[0];
            for (int v = 1; v < V; ++v) if (row[v] > mx) { mx = row[v]; best = v; }
            return best;
        };

        Utf8StreamDecoder sdec;
        int32_t next_tok = pick_argmax(logits.data() + static_cast<size_t>(P - 1) * V);

        for (int step = 0; step < max_new_tokens; ++step) {
            if (next_tok == tok.eot_id() || next_tok == tok.eos_id()) break;
            const std::string piece = sdec.push_bytes(tok.decode_token_bytes(next_tok, true));
            if (!piece.empty()) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            if (step + 1 >= max_new_tokens || past_len >= kMaxVerifySeqLen) break;
            if (!run_step(&next_tok, 1, logits)) {
                std::printf(" [NaN!]");
                break;
            }
            next_tok = pick_argmax(logits.data());
        }
        const std::string tail = sdec.flush();
        if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
        std::printf("\n");
    }

private:
    void build_static_masks(
        const PruneConfig&                 cfg,
        std::vector<std::vector<uint8_t>>& masks_out,
        std::vector<float>&                gammas_out,
        double&                            avg_kept_energy_pct,
        double&                            est_nvme_gib
    ) const {
        const uint32_t NL = hdr_.num_layers;
        masks_out.assign(NL, {});
        gammas_out.assign(NL, 1.0f);

        constexpr double kFfnLayerMiB = 243.3; // W_gate(Q2_K) + W_up(Q2_K) + W_down(Q3_K)
        double nvme_mib = 0.0;
        double sum_e_pct = 0.0;
        int    pruned_cnt = 0;
        std::vector<int> order(kIntermediateDim);

        for (uint32_t l = 0; l < NL; ++l) {
            if (cfg.is_skip_ffn[l]) continue;

            // 4 lop bien (0, 1, 78, 79) co the ghim chet tren 1.0 GiB VRAM du (0 MiB NVMe)
            const bool pinned_vram = (l <= 1U || l >= NL - 2U);
            const float kr = cfg.keep_ratio[l];

            if (kr >= 0.999f) {
                if (!pinned_vram) nvme_mib += kFfnLayerMiB;
                continue;
            }

            const int keep_k = std::clamp(static_cast<int>(std::lround(kr * kIntermediateDim)), 256, kIntermediateDim);
            const auto& score_vec = cfg.use_energy_sort ? neuron_energy_[l] : neuron_imp_[l];
            std::iota(order.begin(), order.end(), 0);
            std::nth_element(order.begin(), order.begin() + keep_k, order.end(),
                             [&](int a, int b) { return score_vec[static_cast<size_t>(a)] > score_vec[static_cast<size_t>(b)]; });

            masks_out[l].assign(kIntermediateDim, 0U);
            double kept_e = 0.0, tot_e = 0.0;
            for (float v : neuron_energy_[l]) tot_e += static_cast<double>(v);
            for (int i = 0; i < keep_k; ++i) {
                const int nid = order[static_cast<size_t>(i)];
                masks_out[l][static_cast<size_t>(nid)] = 1U;
                kept_e += static_cast<double>(neuron_energy_[l][static_cast<size_t>(nid)]);
            }

            const double rho = (tot_e > 1e-12) ? (kept_e / tot_e) : static_cast<double>(kr);
            sum_e_pct += 100.0 * rho;
            ++pruned_cnt;

            // Bu phuong sai nhe tranh qua da (clamp 1.0 .. 1.08)
            gammas_out[l] = cfg.use_res_scale
                          ? static_cast<float>(std::clamp(std::sqrt(1.0 / std::max(rho, 0.2)), 1.0, 1.08))
                          : 1.0f;

            if (!pinned_vram) nvme_mib += kFfnLayerMiB * (static_cast<double>(keep_k) / static_cast<double>(kIntermediateDim));
        }

        avg_kept_energy_pct = (pruned_cnt > 0) ? (sum_e_pct / static_cast<double>(pruned_cnt)) : 100.0;
        est_nvme_gib        = nvme_mib / 1024.0;
    }

    void clear_kv_cache() {
        const size_t kv_b = static_cast<size_t>(hdr_.num_layers) * kMaxVerifySeqLen * kNumKvHeads * kHeadDim;
        const size_t sc_b = static_cast<size_t>(hdr_.num_layers) * kMaxVerifySeqLen * kNumKvHeads * sizeof(__half);
        cudaMemset(kv_.k_cache, 0, kv_b);
        cudaMemset(kv_.v_cache, 0, kv_b);
        cudaMemset(kv_.k_scales, 0, sc_b);
        cudaMemset(kv_.v_scales, 0, sc_b);
    }

    void upload_embeddings(const int32_t* ids, int B) {
        std::vector<float> h_emb(static_cast<size_t>(B) * kHiddenDim);
        for (int b = 0; b < B; ++b) {
            int32_t t = ids[b];
            if (t < 0 || static_cast<uint32_t>(t) >= hdr_.vocab_size) t = 0;
            dequant_row_host(hdr_.tok_emb_type, h_tok_emb_.data() + static_cast<size_t>(t) * tok_emb_rb_,
                             h_emb.data() + static_cast<size_t>(b) * kHiddenDim, kHiddenDim);
        }
        cudaMemcpy(d_hidden_, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    void dequant_tile_to_fp16(uint8_t qtype, const uint8_t* w_src, int tile_rows, int num_k_blocks, cudaStream_t stream) {
        const dim3 grid(static_cast<unsigned int>(num_k_blocks), static_cast<unsigned int>(tile_rows));
        switch (qtype) {
            case kQuantQ2_K: dequant_q2_K_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q2_K*>(w_src), d_w_tile_, num_k_blocks); break;
            case kQuantQ3_K: dequant_q3_K_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q3_K*>(w_src), d_w_tile_, num_k_blocks); break;
            case kQuantQ4_K: dequant_q4_K_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q4_K*>(w_src), d_w_tile_, num_k_blocks); break;
            case kQuantQ5_K: dequant_q5_K_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q5_K*>(w_src), d_w_tile_, num_k_blocks); break;
            case kQuantQ6_K: dequant_q6_K_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q6_K*>(w_src), d_w_tile_, num_k_blocks); break;
            case kQuantQ8_0: dequant_q8_0_to_fp16_kernel<<<grid, QK_K, 0, stream>>>(reinterpret_cast<const block_q8_0*>(w_src), d_w_tile_, num_k_blocks); break;
            default: break;
        }
    }

    void gemm_kquant_tc(
        uint8_t       qtype,
        const void*   d_W,
        const __half* d_X_fp16,
        float*        d_Y,
        int           out_rows,
        int           in_cols,
        int           B,
        bool          add_res,
        cudaStream_t  stream,
        float*        d_row_norms_out,
        float*        d_col_sq_acc
    ) {
        const int nb = in_cols / QK_K;
        const size_t rb = quant_row_bytes(qtype, in_cols);
        int max_tr = static_cast<int>(kWeightTileHalfs / static_cast<size_t>(in_cols));
        max_tr = (max_tr >= 64) ? (max_tr & ~63) : std::max(1, max_tr);

        const float alpha = 1.0f;
        const float beta  = add_res ? 1.0f : 0.0f;

        for (int r0 = 0; r0 < out_rows; r0 += max_tr) {
            const int tr = std::min(max_tr, out_rows - r0);
            dequant_tile_to_fp16(qtype, static_cast<const uint8_t*>(d_W) + static_cast<size_t>(r0) * rb, tr, nb, stream);

            if (d_row_norms_out != nullptr) {
                row_l2_norms_kernel<<<tr, 256, 0, stream>>>(d_w_tile_, in_cols, d_row_norms_out + r0);
            }
            if (d_col_sq_acc != nullptr) {
                accum_col_sq_norms_kernel<<<(in_cols + 255) / 256, 256, 0, stream>>>(d_w_tile_, tr, in_cols, d_col_sq_acc);
            }

            cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                tr, B, in_cols,
                &alpha,
                d_w_tile_, CUDA_R_16F, in_cols,
                d_X_fp16,  CUDA_R_16F, in_cols,
                &beta,
                d_Y + r0,  CUDA_R_32F, out_rows,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
    }

    void run_attention_block(const uint8_t* base, const Vtx70bLayerEntry& e, int B, int past_len, int layer_idx, cudaStream_t stream) {
        rmsnorm_fp32_to_fp16_kernel<<<B, 256, 0, stream>>>(
            d_hidden_, reinterpret_cast<const float*>(base + e.off_attn_norm), d_act_fp16_, kHiddenDim, kRmsEps);

        gemm_kquant_tc(e.type_wq, base + e.off_wq, d_act_fp16_, d_q_, kHiddenDim, kHiddenDim, B, false, stream, nullptr, nullptr);
        gemm_kquant_tc(e.type_wk, base + e.off_wk, d_act_fp16_, d_k_, kKvDim,     kHiddenDim, B, false, stream, nullptr, nullptr);
        gemm_kquant_tc(e.type_wv, base + e.off_wv, d_act_fp16_, d_v_, kKvDim,     kHiddenDim, B, false, stream, nullptr, nullptr);

        rope_q_kernel<<<dim3(kNumQHeads, B), kHeadDim / 2, 0, stream>>>(d_q_, past_len);
        rope_and_store_kv_fp8_kernel<<<dim3(kNumKvHeads, B), kHeadDim, 0, stream>>>(d_k_, d_v_, kv_, layer_idx, past_len);
        gqa_fp8_attention_kernel<<<dim3(kNumQHeads, B), kHeadDim, 0, stream>>>(d_q_, kv_, d_attn_out_, layer_idx, past_len);

        const size_t total_hid = static_cast<size_t>(B) * kHiddenDim;
        cast_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_hid + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_attn_out_, d_act_fp16_, total_hid);
        gemm_kquant_tc(e.type_wo, base + e.off_wo, d_act_fp16_, d_hidden_, kHiddenDim, kHiddenDim, B, true, stream, nullptr, nullptr);
    }

    bool run_lm_head(int B, std::vector<float>& h_logits_out) {
        if (B <= 0 || B > kMaxVerifyBatch) return false;
        cublasSetStream(cublas_, nullptr);
        rmsnorm_fp32_to_fp16_kernel<<<B, 256>>>(d_hidden_, d_output_norm_, d_act_fp16_, kHiddenDim, kRmsEps);
        gemm_kquant_tc(static_cast<uint8_t>(hdr_.lm_head_type), d_lm_head_, d_act_fp16_, d_logits_,
                       static_cast<int>(hdr_.vocab_size), kHiddenDim, B, false, nullptr, nullptr, nullptr);
        h_logits_out.resize(static_cast<size_t>(B) * hdr_.vocab_size);
        return (cudaMemcpy(h_logits_out.data(), d_logits_, h_logits_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    }

    Vtx70bHeader             hdr_{};
    io::HybridTieredStreamer streamer_;
    memory::VramRingPipeline pipeline_;
    cublasHandle_t           cublas_ = nullptr;

    std::vector<uint8_t> h_tok_emb_;
    size_t               tok_emb_rb_ = 0;
    float*               d_output_norm_ = nullptr;
    void*                d_lm_head_ = nullptr;
    Fp8KvCacheView       kv_{};

    float*   d_hidden_      = nullptr;
    float*   d_h_pre_ffn_   = nullptr;
    float*   d_q_           = nullptr;
    float*   d_k_           = nullptr;
    float*   d_v_           = nullptr;
    float*   d_attn_out_    = nullptr;
    float*   d_gate_        = nullptr;
    float*   d_up_          = nullptr;
    __half*  d_act_fp16_    = nullptr;
    __half*  d_w_tile_      = nullptr;
    float*   d_logits_      = nullptr;
    float*   d_norm_gate_   = nullptr;
    float*   d_norm_up_     = nullptr;
    float*   d_col_sq_down_ = nullptr;
    float*   d_imp_tmp_     = nullptr;
    float*   d_energy_tmp_  = nullptr;
    uint8_t* d_neuron_mask_ = nullptr;

    std::vector<double>             bi_scores_;
    std::vector<float>              skip_scales_;
    std::vector<std::vector<float>> neuron_imp_;
    std::vector<std::vector<float>> neuron_energy_;
};

} // namespace

int main() {
    SetConsoleOutputCP(CP_UTF8);

    const std::wstring vtx_path = L"C:\\Vortex70B\\models\\llama33_70b.vtx70b";
    const std::wstring tok_path = L"C:\\Vortex70B\\models\\tokenizer_llama3.vtx";

    std::printf("==========================================================================================\n");
    std::printf("  VORTEX 70B - CHANG 7A-3: PURE FFN-SKIP + RESIDUAL SCALE + NEURON IMPORTANCE SORTING\n");
    std::printf("==========================================================================================\n");

    Llama3Tokenizer tok;
    if (!tok.load(tok_path)) {
        std::fprintf(stderr, "FAIL: Khong nap duoc tokenizer.\n");
        return 1;
    }

    PruningVerifier verifier;
    if (!verifier.init(vtx_path)) {
        std::fprintf(stderr, "FAIL: Khong khoi tao duoc PruningVerifier.\n");
        return 1;
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("  VRAM toan may: %.1f MiB / %.1f MiB\n",
                (total_b - free_b) / 1048576.0, total_b / 1048576.0);

    const std::string eval_text =
        "The capital of France is Paris. The capital of Vietnam is Hanoi.\n"
        "// C++ binary search\n"
        "int binary_search(const std::vector<int>& a, int target) {\n"
        "    int l = 0, r = static_cast<int>(a.size()) - 1;\n"
        "    while (l <= r) {";
    const std::vector<int32_t> eval_ids = tok.encode(eval_text, true);
    std::printf("  Eval Prompt: %zu tokens (kMaxVerifyBatch = %d)\n\n", eval_ids.size(), kMaxVerifyBatch);

    // 1. Pass 1: Full Dense + Do BI_l, Residual Scale s_l, Neuron Importance & Energy
    std::vector<float> dense_logits;
    if (!verifier.run_dense_and_calibrate(eval_ids, dense_logits)) {
        std::fprintf(stderr, "FAIL: Pass 1 Dense gap loi/NaN!\n");
        verifier.shutdown();
        return 1;
    }

    // Xep hang 72 lop giua [4..75] theo BI_l tang dan
    const auto& bi = verifier.bi_scores();
    const auto& sc = verifier.skip_scales();
    std::vector<int> mid_layers;
    for (int l = 4; l <= 75; ++l) mid_layers.push_back(l);
    std::sort(mid_layers.begin(), mid_layers.end(),
              [&](int a, int b) { return bi[static_cast<size_t>(a)] < bi[static_cast<size_t>(b)]; });

    std::printf("\n  Top-40 lop giua [4..75] co FFN BI_l thap nhat (kem Residual Scale s_l):\n  ");
    for (int i = 0; i < 40; ++i) {
        const int lid = mid_layers[static_cast<size_t>(i)];
        std::printf("L%02d(%.3f,s=%.2f)%s", lid, bi[static_cast<size_t>(lid)], sc[static_cast<size_t>(lid)],
                    ((i + 1) % 5 == 0) ? "\n  " : " ");
    }

    verifier.print_neuron_concentration_report();

    const uint32_t NL = verifier.header().num_layers;

    auto make_base = [&](const std::string& name, bool use_scale, bool use_e_sort) {
        PruneConfig c{};
        c.name = name;
        c.is_skip_ffn.assign(NL, 0U);
        c.keep_ratio.assign(NL, 1.0f);
        c.use_res_scale   = use_scale;
        c.use_energy_sort = use_e_sort;
        return c;
    };

    PruneConfig cfg_dense = make_base("dense-baseline (80/80 Full Dense)", false, false);

    // THI NGHIEM 1: Pure FFN-Skip (100% Dense tren cac lop giu lai, 80/80 Attention)
    PruneConfig cfg_skip16 = make_base("Exp1A: Skip-16 FFN + ResScale", true, false);
    for (int i = 0; i < 16; ++i) cfg_skip16.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;

    PruneConfig cfg_skip24_nos = make_base("Exp1B: Skip-24 FFN (s=1.0, NoScale)", false, false);
    for (int i = 0; i < 24; ++i) cfg_skip24_nos.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;

    PruneConfig cfg_skip24 = make_base("Exp1C: Skip-24 FFN + ResScale", true, false);
    for (int i = 0; i < 24; ++i) cfg_skip24.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;

    PruneConfig cfg_skip32 = make_base("Exp1D: Skip-32 FFN + ResScale", true, false);
    for (int i = 0; i < 32; ++i) cfg_skip32.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;

    PruneConfig cfg_skip40 = make_base("Exp1E: Skip-40 FFN + ResScale", true, false);
    for (int i = 0; i < 40; ++i) cfg_skip40.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;

    // THI NGHIEM 2: Static Neuron Importance Sorting & Hybrid (Skip + Sorted Pruning)
    PruneConfig cfg_sort50 = make_base("Exp2A: 0 Skip + Sort-50% (48 low-BI)", true, false);
    for (int i = 0; i < 48; ++i) cfg_sort50.keep_ratio[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 0.50f;

    PruneConfig cfg_hyb_t4 = make_base("Exp2B: Skip-24 + Sort-60% (next 24L)", true, false);
    for (int i = 0; i < 24; ++i) cfg_hyb_t4.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;
    for (int i = 24; i < 48; ++i) cfg_hyb_t4.keep_ratio[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 0.60f;

    PruneConfig cfg_hyb_ex = make_base("Exp2C: Skip-32 + Sort-50% (next 24L)", true, true);
    for (int i = 0; i < 32; ++i) cfg_hyb_ex.is_skip_ffn[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 1U;
    for (int i = 32; i < 56; ++i) cfg_hyb_ex.keep_ratio[static_cast<size_t>(mid_layers[static_cast<size_t>(i)])] = 0.50f;

    const std::vector<PruneConfig> configs = {
        cfg_skip16, cfg_skip24_nos, cfg_skip24, cfg_skip32, cfg_skip40,
        cfg_sort50, cfg_hyb_t4, cfg_hyb_ex
    };

    std::printf("\n==========================================================================================\n");
    std::printf("  %-38s | NVMe(V3) | EneKept | LogCos | Top-1  | Top-5  | NaN\n", "Cau hinh (80/80 Attn luon giu 100%)");
    std::printf("------------------------------------------------------------------------------------------\n");
    std::vector<EvalMetrics> results;
    results.reserve(configs.size());
    for (const auto& cfg : configs) {
        const EvalMetrics m = verifier.evaluate_config(eval_ids, dense_logits, cfg);
        results.push_back(m);
        std::printf("  %-38s | %5.2f GiB|  %5.1f%% | %.4f | %5.1f%% | %5.1f%% | %zu\n",
                    cfg.name.c_str(), m.est_nvme_gib, m.energy_kept,
                    m.logits_cosine, m.top1_match_pct, m.top5_match_pct, m.nan_count);
    }
    std::printf("==========================================================================================\n");

    // 3. Sinh thu thuc te (Tieng Viet + Code C++) tren cac cau hinh chien luoc
    const std::vector<ChatMessage> vn_q = {
        { "system", "You are a helpful, concise AI assistant. Respond naturally in the user's language." },
        { "user",   "Thủ đô của Việt Nam là gì?" }
    };
    const std::vector<int32_t> vn_ids = tok.build_chat_prompt(vn_q);

    std::printf("\n[Sinh thu Greedy max 14 tokens] Cau hoi: \"Thủ đô của Việt Nam là gì?\"\n");
    std::printf("  dense-baseline > "); std::fflush(stdout);
    verifier.generate_sample(vn_ids, cfg_dense, tok, 14);

    std::printf("  Exp1C Skip-24  > "); std::fflush(stdout);
    verifier.generate_sample(vn_ids, cfg_skip24, tok, 14);

    std::printf("  Exp1D Skip-32  > "); std::fflush(stdout);
    verifier.generate_sample(vn_ids, cfg_skip32, tok, 14);

    std::printf("  Exp1E Skip-40  > "); std::fflush(stdout);
    verifier.generate_sample(vn_ids, cfg_skip40, tok, 14);

    std::printf("  Exp2B Hybrid   > "); std::fflush(stdout);
    verifier.generate_sample(vn_ids, cfg_hyb_t4, tok, 14);

    // Sinh thu tiep noi Code C++ (16 tokens) cho cac cau hinh dat nguong IQ (Top-1 >= 60%)
    const std::vector<int32_t> code_ids = tok.encode(
        "int binary_search(const std::vector<int>& a, int target) {\n"
        "    int l = 0, r = static_cast<int>(a.size()) - 1;\n"
        "    while (l <= r) {\n", true);

    std::printf("\n[Sinh thu Code C++ max 16 tokens] Tiep noi binary_search:\n");
    std::printf("  dense-baseline > "); std::fflush(stdout);
    verifier.generate_sample(code_ids, cfg_dense, tok, 16);

    for (size_t i = 0; i < configs.size(); ++i) {
        if (results[i].top1_match_pct >= 60.0 && (i == 2 || i == 3 || i == 6 || i == 7)) {
            std::printf("  %-14s > ", configs[i].name.substr(0, 14).c_str());
            std::fflush(stdout);
            verifier.generate_sample(code_ids, configs[i], tok, 16);
        }
    }

    verifier.shutdown();
    return 0;
}