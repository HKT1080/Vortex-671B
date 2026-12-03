#include "runtime/llama1b_draft.hpp"

#include <Windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <queue>
#include <unordered_map>

namespace vortex::runtime::draft_detail {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, off));
    return v;
}

__device__ __forceinline__ float load_half_u(const __half* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    const uint16_t raw = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ uint32_t load_u32_u(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ __half float_to_half_clamped(float v) {
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__device__ __forceinline__ float draft_rope_freq(
    int pair, int head_dim, float theta, float factor, const float* d_rope_freqs
) {
    float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * pair) / static_cast<float>(head_dim));
    if (d_rope_freqs != nullptr) return inv_freq / d_rope_freqs[pair];
    if (factor > 1.0f) {
        constexpr float kTwoPi          = 6.28318530717958647692f;
        constexpr float kLowFreqFactor  = 1.0f;
        constexpr float kHighFreqFactor = 4.0f;
        constexpr float kOldContextLen  = 8192.0f;
        const float wavelen = kTwoPi / inv_freq;
        if (wavelen > kOldContextLen / kLowFreqFactor) {
            inv_freq /= factor;
        } else if (wavelen >= kOldContextLen / kHighFreqFactor) {
            const float smooth = (kOldContextLen / wavelen - kLowFreqFactor) / (kHighFreqFactor - kLowFreqFactor);
            inv_freq = (1.0f - smooth) * (inv_freq / factor) + smooth * inv_freq;
        }
    }
    return inv_freq;
}

__global__ void emb_lookup_native_kernel(
    const void* __restrict__    emb_table,
    uint8_t                     qtype,
    const int32_t* __restrict__ token_ids,
    float* __restrict__         out,
    int                         vocab_size,
    int                         nb_hidden
) {
    using namespace kernels;
    const int b   = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;

    int32_t tok = token_ids[b];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const size_t blk_idx = static_cast<size_t>(tok) * nb_hidden + blk;
    float val = 0.0f;

    if (qtype == kQuantQ4_K) {
        const block_q4_K& qb = static_cast<const block_q4_K*>(emb_table)[blk_idx];
        const float d = __half2float(qb.dm.x), dmin = __half2float(qb.dm.y);
        const int sub = tid >> 5, g = sub >> 1, is_hi = sub & 1, l = tid & 31;
        uint8_t sc = 0, mn = 0;
        get_scale_min_k4(sub, qb.scales, sc, mn);
        const uint8_t qb_val = qb.qs[g * 32 + l];
        const uint8_t qv = is_hi ? static_cast<uint8_t>(qb_val >> 4) : static_cast<uint8_t>(qb_val & 0x0FU);
        val = (d * sc) * qv - (dmin * mn);
    } else if (qtype == kQuantQ6_K) {
        const block_q6_K& qb = static_cast<const block_q6_K*>(emb_table)[blk_idx];
        const float d = load_half_u(&qb.d);
        const int n_half = tid >> 7, rem = tid & 127, g = rem >> 5, l = rem & 31;
        const int is     = n_half * 8 + g * 2 + (l >> 4);
        const int ql_idx = n_half * 64 + (g & 1) * 32 + l;
        const int ql_sh  = (g >> 1) * 4;
        const int qh_idx = n_half * 32 + l;
        const int qh_sh  = g * 2;
        const int qv = static_cast<int>(((qb.ql[ql_idx] >> ql_sh) & 0x0FU) | (((qb.qh[qh_idx] >> qh_sh) & 3U) << 4)) - 32;
        val = d * static_cast<float>(qb.scales[is]) * static_cast<float>(qv);
    } else if (qtype == kQuantQ5_K) {
        const block_q5_K& qb = static_cast<const block_q5_K*>(emb_table)[blk_idx];
        const float d = __half2float(qb.dm.x), dmin = __half2float(qb.dm.y);
        const int sub = tid >> 5, g = sub >> 1, is_hi = sub & 1, l = tid & 31;
        uint8_t sc = 0, mn = 0;
        get_scale_min_k4(sub, qb.scales, sc, mn);
        const uint8_t qb_val = qb.qs[g * 32 + l];
        const uint8_t lo4 = is_hi ? static_cast<uint8_t>(qb_val >> 4) : static_cast<uint8_t>(qb_val & 0x0FU);
        const uint8_t hi1 = (qb.qh[l] & static_cast<uint8_t>(1U << sub)) ? 16U : 0U;
        val = (d * sc) * (lo4 + hi1) - (dmin * mn);
    } else if (qtype == kQuantQ8_0) {
        const block_q8_0* ptr = static_cast<const block_q8_0*>(emb_table) + blk_idx * 8 + (tid >> 5);
        val = load_half_u(&ptr->d) * static_cast<float>(ptr->qs[tid & 31]);
    } else if (qtype == kQuantQ2_K) {
        const block_q2_K& qb = static_cast<const block_q2_K*>(emb_table)[blk_idx];
        const float d = __half2float(qb.dm.x), dmin = __half2float(qb.dm.y);
        const int is = tid >> 4, chunk = is >> 3, rem = is & 7, shift = (rem >> 1) * 2, side = rem & 1, l = tid & 15;
        const uint8_t sc = qb.scales[is];
        const uint8_t qv = static_cast<uint8_t>((qb.qs[chunk * 32 + side * 16 + l] >> shift) & 3U);
        val = (d * (sc & 0x0FU)) * qv - (dmin * (sc >> 4));
    } else if (qtype == kQuantQ3_K) {
        const block_q3_K& qb = static_cast<const block_q3_K*>(emb_table)[blk_idx];
        const float d_all = load_half_u(&qb.d);
        constexpr uint32_t km1 = 0x03030303U, km2 = 0x0f0f0f0fU;
        const uint32_t a0 = load_u32_u(qb.scales + 0), a1 = load_u32_u(qb.scales + 4), tmp = load_u32_u(qb.scales + 8);
        uint32_t aux[4];
        aux[0] = (a0 & km2) | (((tmp >> 0) & km1) << 4);
        aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
        aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        const int is = tid >> 4, chunk = is >> 3, rem = is & 7, j = rem >> 1, side = rem & 1, l = tid & 15;
        const uint8_t rsc = static_cast<uint8_t>((aux[is >> 2] >> ((is & 3) * 8)) & 0xFFU);
        const float dl = d_all * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(rsc)) - 32);
        const uint8_t m = static_cast<uint8_t>(1U << (chunk * 4 + j));
        const int q3 = static_cast<int>((qb.qs[chunk * 32 + side * 16 + l] >> (j * 2)) & 3U) - ((qb.hmask[side * 16 + l] & m) ? 0 : 4);
        val = dl * static_cast<float>(q3);
    }

    out[(static_cast<size_t>(b) * nb_hidden + blk) * QK_K + tid] = val;
}

__global__ void rmsnorm_draft_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__       out,
    int                       dim,
    float                     eps
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(b) * dim;
    float*       yr = out + static_cast<size_t>(b) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = warp_sum(sum_sq);

    __shared__ float sw[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sw[warp] = sum_sq;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void rmsnorm_draft_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __half* __restrict__      out_fp16,
    int                       dim,
    float                     eps
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(b) * dim;
    __half*      yr = out_fp16 + static_cast<size_t>(b) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = warp_sum(sum_sq);

    __shared__ float sw[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sw[warp] = sum_sq;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = float_to_half_clamped(xr[i] * inv * w[i]);
    }
}

__global__ void cast_fp32_to_fp16_draft_kernel(
    const float* __restrict__ src,
    __half* __restrict__      dst,
    size_t                    total
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = float_to_half_clamped(src[i]);
}

__global__ void swiglu_fp32_to_fp16_draft_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__      out_fp16,
    size_t                    total
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out_fp16[i] = float_to_half_clamped((g / (1.0f + expf(-g))) * up[i]);
    }
}

__global__ void quant_q8_K_draft_kernel(
    const float* __restrict__         x,
    kernels::block_q8_K* __restrict__ out,
    int                               nb_per_row
) {
    const int b = blockIdx.y, blk = blockIdx.x, tid = threadIdx.x;
    const float v = x[(static_cast<size_t>(b) * nb_per_row + blk) * kernels::QK_K + tid];
    float amax = warp_max(fabsf(v));

    __shared__ float sm[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();

    __shared__ float s_inv_d;
    kernels::block_q8_K* dst = out + static_cast<size_t>(b) * nb_per_row + blk;
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) { dst->d = m / 127.0f; s_inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f; }
    }
    __syncthreads();

    int q = max(-127, min(127, __float2int_rn(v * s_inv_d)));
    dst->qs[tid] = static_cast<int8_t>(q);

    int s16 = q;
    s16 += __shfl_down_sync(0xFFFFFFFFU, s16, 8);
    s16 += __shfl_down_sync(0xFFFFFFFFU, s16, 4);
    s16 += __shfl_down_sync(0xFFFFFFFFU, s16, 2);
    s16 += __shfl_down_sync(0xFFFFFFFFU, s16, 1);
    if ((tid & 15) == 0) dst->bsums[tid >> 4] = static_cast<int16_t>(s16);
}

__global__ void rope_q_draft_kernel(
    float* __restrict__          q,
    int                          num_q_heads,
    int                          head_dim,
    int                          slot_base,
    float                        rope_theta,
    float                        rope_factor,
    const float* __restrict__    d_rope_freqs,
    const int32_t* __restrict__  d_pos_ids
) {
    const int b = blockIdx.y, head = blockIdx.x, pair = threadIdx.x;
    const int pos = (d_pos_ids != nullptr) ? d_pos_ids[b] : (slot_base + b);
    const float freq  = draft_rope_freq(pair, head_dim, rope_theta, rope_factor, d_rope_freqs);
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);

    const size_t base = (static_cast<size_t>(b) * num_q_heads + head) * head_dim + 2 * pair;
    const float x0 = q[base], x1 = q[base + 1];
    q[base]     = x0 * c - x1 * s;
    q[base + 1] = x0 * s + x1 * c;
}

__global__ void rope_and_store_kv_fp8_draft_kernel(
    const float* __restrict__    k_in,
    const float* __restrict__    v_in,
    __nv_fp8_e4m3* __restrict__  k_cache,
    __nv_fp8_e4m3* __restrict__  v_cache,
    __half* __restrict__         k_scales,
    __half* __restrict__         v_scales,
    int                          layer_idx,
    int                          max_seq_len,
    int                          num_kv_heads,
    int                          head_dim,
    int                          slot_base,
    float                        rope_theta,
    float                        rope_factor,
    const float* __restrict__    d_rope_freqs,
    const int32_t* __restrict__  d_pos_ids
) {
    const int b = blockIdx.y, kv_head = blockIdx.x, tid = threadIdx.x;
    const int kv_slot  = slot_base + b;
    const int rope_pos = (d_pos_ids != nullptr) ? d_pos_ids[b] : kv_slot;

    const size_t in_base = (static_cast<size_t>(b) * num_kv_heads + kv_head) * head_dim;
    const int pair = tid >> 1;
    const float freq = draft_rope_freq(pair, head_dim, rope_theta, rope_factor, d_rope_freqs);
    const float angle = static_cast<float>(rope_pos) * freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);

    const float k0 = k_in[in_base + 2 * pair], k1 = k_in[in_base + 2 * pair + 1];
    const float k_val = ((tid & 1) == 0) ? (k0 * c - k1 * s) : (k0 * s + k1 * c);
    const float v_val = v_in[in_base + tid];

    float k_max = warp_max(fabsf(k_val));
    float v_max = warp_max(fabsf(v_val));

    __shared__ float s_kmax[8];
    __shared__ float s_vmax[8];
    const int warp_id   = tid >> 5;
    const int lane_id   = tid & 31;
    const int num_warps = blockDim.x >> 5;
    if (lane_id == 0) {
        s_kmax[warp_id] = k_max;
        s_vmax[warp_id] = v_max;
    }
    __syncthreads();

    __shared__ float s_k_inv_scale;
    __shared__ float s_v_inv_scale;
    const size_t scale_idx =
        (static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kv_head;

    if (warp_id == 0) {
        float km = (lane_id < num_warps) ? s_kmax[lane_id] : 0.0f;
        float vm = (lane_id < num_warps) ? s_vmax[lane_id] : 0.0f;
        km = warp_max(km);
        vm = warp_max(vm);
        if (lane_id == 0) {
            const float ks = fmaxf(km / 448.0f, 1e-8f);
            const float vs = fmaxf(vm / 448.0f, 1e-8f);
            k_scales[scale_idx] = __float2half(ks);
            v_scales[scale_idx] = __float2half(vs);
            s_k_inv_scale = 1.0f / __half2float(k_scales[scale_idx]);
            s_v_inv_scale = 1.0f / __half2float(v_scales[scale_idx]);
        }
    }
    __syncthreads();

    const size_t kv_idx = scale_idx * head_dim + tid;
    k_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(k_val * s_k_inv_scale, -448.0f), 448.0f));
    v_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(v_val * s_v_inv_scale, -448.0f), 448.0f));
}

__global__ void gqa_fp8_attention_draft_kernel(
    const float* __restrict__          q,
    const __nv_fp8_e4m3* __restrict__  k_cache,
    const __nv_fp8_e4m3* __restrict__  v_cache,
    const __half* __restrict__         k_scales,
    const __half* __restrict__         v_scales,
    float* __restrict__                out,
    int                                layer_idx,
    int                                max_seq_len,
    int                                num_q_heads,
    int                                num_kv_heads,
    int                                head_dim,
    int                                slot_base,
    int                                tree_base_past_len,
    int                                wave_start,
    const uint64_t* __restrict__       d_tree_mask
) {
    const int b        = blockIdx.y;
    const int q_head   = blockIdx.x;
    const int tid      = threadIdx.x;
    const int kv_head  = q_head / (num_q_heads / num_kv_heads);
    const int q_pos    = slot_base + b;
    const int node_idx = wave_start + b;

    const size_t mbase   = static_cast<size_t>(node_idx) * kernels::kTreeMaskWords;
    const uint64_t mask0 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 0] : ~0ULL;
    const uint64_t mask1 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 1] : ~0ULL;
    const uint64_t mask2 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 2] : ~0ULL;
    const uint64_t mask3 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 3] : ~0ULL;

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const size_t q_idx     = (static_cast<size_t>(b) * num_q_heads + q_head) * head_dim + tid;
    const float q_val      = q[q_idx] * inv_sqrt_d;

    const int warp_id = tid >> 5, lane_id = tid & 31, num_warps = blockDim.x >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_score;

    float m_prev = -1e30f, l_prev = 0.0f, acc = 0.0f;
    const size_t layer_base = static_cast<size_t>(layer_idx) * max_seq_len;

    for (int k_pos = 0; k_pos <= q_pos; ++k_pos) {
        if (d_tree_mask != nullptr && k_pos >= tree_base_past_len) {
            const int j        = k_pos - tree_base_past_len;
            const int word_idx = j >> 6;
            uint64_t word      = 0ULL;
            if (word_idx == 0)      word = mask0;
            else if (word_idx == 1) word = mask1;
            else if (word_idx == 2) word = mask2;
            else if (word_idx == 3) word = mask3;
            if (((word >> (j & 63)) & 1ULL) == 0ULL) {
                continue;
            }
        }

        const size_t scale_idx = (layer_base + k_pos) * num_kv_heads + kv_head;
        const size_t kv_idx    = scale_idx * head_dim + tid;
        const float k_val      = static_cast<float>(k_cache[kv_idx]) * __half2float(k_scales[scale_idx]);

        float dot = warp_sum(q_val * k_val);
        if (lane_id == 0) s_warp[warp_id] = dot;
        __syncthreads();

        if (warp_id == 0) {
            float tot = (lane_id < num_warps) ? s_warp[lane_id] : 0.0f;
            tot = warp_sum(tot);
            if (lane_id == 0) s_score = tot;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float beta  = expf(score - m_new);
        l_prev = l_prev * alpha + beta;
        m_prev = m_new;

        const float v_val = static_cast<float>(v_cache[kv_idx]) * __half2float(v_scales[scale_idx]);
        acc = acc * alpha + beta * v_val;
    }
    out[q_idx] = (l_prev > 0.0f) ? (acc / l_prev) : 0.0f;
}

__global__ void swiglu_draft_kernel(float* __restrict__ gate, const float* __restrict__ up, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits, int vocab_size, int32_t* __restrict__ out_id) {
    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e38f;
        int32_t idx = (lane < 8) ? s_idx[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFU, v, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) *out_id = idx;
    }
}

__global__ void logits_topk4_softmax_kernel(
    const float* __restrict__ logits,
    int                       vocab_size,
    float                     inv_temp,
    int32_t* __restrict__     out_ids,
    float* __restrict__       out_probs
) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lrow = logits + static_cast<size_t>(row) * vocab_size;

    float   lv[4] = { -1e38f, -1e38f, -1e38f, -1e38f };
    int32_t li[4] = { 0, 0, 0, 0 };

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = lrow[i];
        if (v > lv[3]) {
            lv[3] = v;
            li[3] = i;
            if (lv[3] > lv[2]) { float tv = lv[2]; lv[2] = lv[3]; lv[3] = tv; int32_t ti = li[2]; li[2] = li[3]; li[3] = ti; }
            if (lv[2] > lv[1]) { float tv = lv[1]; lv[1] = lv[2]; lv[2] = tv; int32_t ti = li[1]; li[1] = li[2]; li[2] = ti; }
            if (lv[1] > lv[0]) { float tv = lv[0]; lv[0] = lv[1]; lv[1] = tv; int32_t ti = li[0]; li[0] = li[1]; li[1] = ti; }
        }
    }

    __shared__ float   s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ float   s_row_max;
    __shared__ float   s_inv_sum;
    __shared__ int32_t s_picked_idx;

    float t_max = warp_max(lv[0]);
    if (lane == 0) s_wval[warp] = t_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_wval[lane] : -1e38f;
        m = warp_max(m);
        if (lane == 0) s_row_max = m;
    }
    __syncthreads();

    const float row_max = s_row_max;
    float sum_e = 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        sum_e += expf((lrow[i] - row_max) * inv_temp);
    }
    sum_e = warp_sum(sum_e);
    if (lane == 0) s_wval[warp] = sum_e;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_wval[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();

    const float inv_sum = s_inv_sum;

    int cur = 0;
    for (int k = 0; k < 4; ++k) {
        float   bv = (cur < 4) ? lv[cur] : -1e38f;
        int32_t bi = (cur < 4) ? li[cur] : -1;

        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();

        if (warp == 0) {
            float   v = (lane < 8) ? s_wval[lane] : -1e38f;
            int32_t i = (lane < 8) ? s_widx[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xFFFFFFFFU, v, off);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, i, off);
                if (ov > v) { v = ov; i = oi; }
            }
            if (lane == 0) {
                s_picked_idx = i;
                out_ids[row * 4 + k]   = (i >= 0) ? i : 0;
                out_probs[row * 4 + k] = (i >= 0) ? (expf((v - row_max) * inv_temp) * inv_sum) : 0.0f;
            }
        }
        __syncthreads();

        if (cur < 4 && li[cur] == s_picked_idx) {
            ++cur;
        }
    }
}

} // namespace vortex::runtime::draft_detail

namespace vortex::runtime {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747U;
enum GgufMetaType : uint32_t {
    MT_UINT8 = 0, MT_INT8 = 1, MT_UINT16 = 2, MT_INT16 = 3,
    MT_UINT32 = 4, MT_INT32 = 5, MT_FLOAT32 = 6, MT_BOOL = 7,
    MT_STRING = 8, MT_ARRAY = 9, MT_UINT64 = 10, MT_INT64 = 11, MT_FLOAT64 = 12
};

inline float fp16_bits_to_fp32(uint16_t h) {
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

class BufReader {
public:
    explicit BufReader(HANDLE h) : h_(h), buf_(2ULL * 1024ULL * 1024ULL), pos_(0), len_(0), fpos_(0) {}
    bool read(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ == len_) {
                DWORD g = 0; if (!ReadFile(h_, buf_.data(), static_cast<DWORD>(buf_.size()), &g, nullptr) || g == 0) return false;
                pos_ = 0; len_ = g;
            }
            const size_t t = std::min(len_ - pos_, n);
            std::memcpy(p, buf_.data() + pos_, t); pos_ += t; fpos_ += t; p += t; n -= t;
        }
        return true;
    }
    bool skip(uint64_t n) {
        if (n <= len_ - pos_) { pos_ += static_cast<size_t>(n); fpos_ += n; return true; }
        LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(fpos_ + n);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) return false;
        pos_ = len_ = 0; fpos_ += n; return true;
    }
    template <typename T> bool val(T& v) { return read(&v, sizeof(T)); }
    bool str(std::string& s) { uint64_t n = 0; if (!val(n)) return false; s.resize(static_cast<size_t>(n)); return n == 0 || read(s.data(), static_cast<size_t>(n)); }
    uint64_t tell() const { return fpos_; }
private:
    HANDLE h_; std::vector<uint8_t> buf_; size_t pos_, len_; uint64_t fpos_;
};

size_t meta_sz(uint32_t t) {
    switch (t) {
        case MT_UINT8: case MT_INT8: case MT_BOOL: return 1;
        case MT_UINT16: case MT_INT16: return 2;
        case MT_UINT32: case MT_INT32: case MT_FLOAT32: return 4;
        case MT_UINT64: case MT_INT64: case MT_FLOAT64: return 8;
        default: return 0;
    }
}

bool skip_meta(BufReader& r, uint32_t t) {
    if (t == MT_STRING) { uint64_t n = 0; return r.val(n) && r.skip(n); }
    if (t == MT_ARRAY) {
        uint32_t et = 0; uint64_t cnt = 0; if (!r.val(et) || !r.val(cnt)) return false;
        const size_t s = meta_sz(et); if (s > 0) return r.skip(cnt * s);
        for (uint64_t i = 0; i < cnt; ++i) if (!skip_meta(r, et)) return false;
        return true;
    }
    const size_t s = meta_sz(t); return s > 0 && r.skip(s);
}

struct DraftTensorInfo {
    uint32_t n_dims = 0;
    uint64_t dims[4]{};
    uint32_t type = 0;
    uint64_t rel_offset = 0;
    uint64_t total_elems() const {
        uint64_t elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) elems *= dims[d];
        return elems;
    }
    size_t total_bytes() const {
        const size_t be = kernels::ggml_type_block_elems(type);
        const size_t bb = kernels::ggml_type_block_bytes(type);
        if (be == 0ULL || bb == 0ULL) return 0ULL;
        return static_cast<size_t>((total_elems() / be) * bb);
    }
};

bool read_at_exact(HANDLE h, uint64_t off, void* dst, size_t bytes) {
    LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(off);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    uint8_t* p = static_cast<uint8_t*>(dst); size_t rem = bytes;
    while (rem > 0) {
        const DWORD c = static_cast<DWORD>(std::min<size_t>(rem, 64ULL * 1024ULL * 1024ULL));
        DWORD g = 0; if (!ReadFile(h, p, c, &g, nullptr) || g != c) return false;
        p += c; rem -= c;
    }
    return true;
}

bool upload_raw_to_vram(HANDLE h, uint64_t data_off, const DraftTensorInfo& ti, void** d_out, size_t& vram_acc) {
    const size_t bytes = ti.total_bytes();
    if (bytes == 0ULL) {
        std::fprintf(stderr, "[LlamaDraft] Khong ho tro ggml_type=%u (%s)!\n", ti.type, kernels::ggml_type_name(ti.type));
        return false;
    }
    std::vector<uint8_t> buf(bytes);
    if (!read_at_exact(h, data_off + ti.rel_offset, buf.data(), bytes)) return false;
    if (cudaMalloc(d_out, bytes) != cudaSuccess ||
        cudaMemcpy(*d_out, buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    vram_acc += bytes;
    return true;
}

bool upload_f32_to_vram(HANDLE h, uint64_t data_off, const DraftTensorInfo& ti, float** d_out, size_t& vram_acc) {
    using namespace kernels;
    const size_t n = static_cast<size_t>(ti.total_elems());
    const size_t out_bytes = n * sizeof(float);
    std::vector<float> f32(n);
    if (ti.type == kQuantF32) {
        if (!read_at_exact(h, data_off + ti.rel_offset, f32.data(), out_bytes)) return false;
    } else if (ti.type == kQuantF16) {
        std::vector<uint16_t> f16(n);
        if (!read_at_exact(h, data_off + ti.rel_offset, f16.data(), n * sizeof(uint16_t))) return false;
        for (size_t i = 0; i < n; ++i) f32[i] = fp16_bits_to_fp32(f16[i]);
    } else {
        std::fprintf(stderr, "[LlamaDraft] Norm/RoPE khong ho tro ggml_type=%u!\n", ti.type);
        return false;
    }
    if (cudaMalloc(d_out, out_bytes) != cudaSuccess ||
        cudaMemcpy(*d_out, f32.data(), out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    vram_acc += out_bytes;
    return true;
}

struct FrontierCand {
    float   priority;
    float   cum_prob;
    float   cond_prob;
    int32_t token_id;
    int32_t parent;
    int32_t depth;
    bool operator<(const FrontierCand& o) const { return priority < o.priority; }
};

struct SpineSlot {
    bool         active = false;
    FrontierCand cand{};
};

} // namespace

Llama1BDraftModel::Llama1BDraftModel()
    : initialized_(false),
      vocab_size_(128256),
      hidden_dim_(2048),
      intermediate_dim_(8192),
      num_layers_(16),
      num_q_heads_(32),
      num_kv_heads_(8),
      head_dim_(64),
      max_seq_len_(4096),
      rope_theta_(500000.0f),
      rope_factor_(32.0f),
      rms_eps_(1e-5f),
      kv_len_(0),
      temperature_(0.0f),
      rng_(42ULL),
      tied_embeddings_(true),
      d_output_norm_(nullptr),
      d_rope_freqs_(nullptr),
      d_k_cache_(nullptr),
      d_v_cache_(nullptr),
      d_k_scales_(nullptr),
      d_v_scales_(nullptr),
      d_token_ids_(nullptr),
      d_hidden_(nullptr),
      d_norm_(nullptr),
      d_q8_hidden_(nullptr),
      d_q_(nullptr),
      d_k_(nullptr),
      d_v_(nullptr),
      d_attn_out_(nullptr),
      d_gate_(nullptr),
      d_up_(nullptr),
      d_q8_ffn_(nullptr),
      d_ffn_fp16_(nullptr),
      d_act_fp16_(nullptr),
      d_w_tile_(nullptr),
      d_logits_(nullptr),
      d_argmax_out_(nullptr),
      d_tree_pos_ids_(nullptr),
      d_tree_mask_(nullptr),
      d_topk_ids_(nullptr),
      d_topk_probs_(nullptr),
      cublas_handle_(nullptr),
      stream_(nullptr),
      total_vram_bytes_(0) {}

Llama1BDraftModel::~Llama1BDraftModel() { shutdown(); }

void Llama1BDraftModel::set_sampling(float temperature, uint64_t seed) {
    temperature_ = temperature;
    rng_.seed(seed);
}

bool Llama1BDraftModel::init(const std::wstring& gguf_path, int max_seq_len) {
    shutdown();
    max_seq_len_ = max_seq_len;

    HANDLE h = CreateFileW(gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[LlamaDraft] Khong mo duoc file GGUF Draft.\n");
        return false;
    }

    BufReader r(h);
    uint32_t magic = 0, ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (!r.val(magic) || !r.val(ver) || !r.val(n_tensors) || !r.val(n_kv) || magic != kGgufMagic) {
        CloseHandle(h); return false;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key; uint32_t vt = 0;
        if (!r.str(key) || !r.val(vt)) { CloseHandle(h); return false; }

        if (key == "general.alignment" && vt == MT_UINT32) { r.val(alignment); }
        else if (key == "llama.embedding_length" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); hidden_dim_ = static_cast<int>(v); }
        else if (key == "llama.feed_forward_length" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); intermediate_dim_ = static_cast<int>(v); }
        else if (key == "llama.block_count" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); num_layers_ = static_cast<int>(v); }
        else if (key == "llama.attention.head_count" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); num_q_heads_ = static_cast<int>(v); }
        else if (key == "llama.attention.head_count_kv" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); num_kv_heads_ = static_cast<int>(v); }
        else if (key == "llama.rope.freq_base" && vt == MT_FLOAT32) { r.val(rope_theta_); }
        else if (key == "llama.rope.scaling.factor" && vt == MT_FLOAT32) { r.val(rope_factor_); }
        else if (key == "llama.attention.layer_norm_rms_epsilon" && vt == MT_FLOAT32) { r.val(rms_eps_); }
        else { if (!skip_meta(r, vt)) { CloseHandle(h); return false; } }
    }

    if (num_q_heads_ <= 0 || num_kv_heads_ <= 0 || (hidden_dim_ % num_q_heads_) != 0 || (num_q_heads_ % num_kv_heads_) != 0) {
        std::fprintf(stderr, "[LlamaDraft] Cau hinh GGUF khong hop le!\n");
        CloseHandle(h); return false;
    }
    head_dim_ = hidden_dim_ / num_q_heads_;

    std::unordered_map<std::string, DraftTensorInfo> tensors;
    std::map<uint32_t, int> hist;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name; DraftTensorInfo ti{};
        if (!r.str(name) || !r.val(ti.n_dims)) { CloseHandle(h); return false; }
        for (uint32_t d = 0; d < ti.n_dims; ++d) r.val(ti.dims[d]);
        if (!r.val(ti.type) || !r.val(ti.rel_offset)) { CloseHandle(h); return false; }
        hist[ti.type]++;
        tensors[name] = ti;
    }

    const uint64_t align = std::max<uint32_t>(alignment, 32U);
    const uint64_t data_off = (r.tell() + align - 1ULL) & ~(align - 1ULL);

    auto emb_it = tensors.find("token_embd.weight");
    if (emb_it == tensors.end()) { CloseHandle(h); return false; }
    vocab_size_ = static_cast<int>(emb_it->second.dims[1]);

    size_t vram_acc = 0;
    d_tok_embd_.type = static_cast<uint8_t>(emb_it->second.type);
    if (!upload_raw_to_vram(h, data_off, emb_it->second, &d_tok_embd_.ptr, vram_acc)) {
        CloseHandle(h); shutdown(); return false;
    }

    auto out_it = tensors.find("output.weight");
    if (out_it != tensors.end()) {
        tied_embeddings_ = false;
        d_lm_head_.type  = static_cast<uint8_t>(out_it->second.type);
        if (!upload_raw_to_vram(h, data_off, out_it->second, &d_lm_head_.ptr, vram_acc)) {
            CloseHandle(h); shutdown(); return false;
        }
    } else {
        tied_embeddings_ = true;
        d_lm_head_       = d_tok_embd_;
    }

    if (!upload_f32_to_vram(h, data_off, tensors.at("output_norm.weight"), &d_output_norm_, vram_acc)) {
        CloseHandle(h); shutdown(); return false;
    }

    if (tensors.count("rope_freqs.weight")) {
        if (!upload_f32_to_vram(h, data_off, tensors.at("rope_freqs.weight"), &d_rope_freqs_, vram_acc)) {
            CloseHandle(h); shutdown(); return false;
        }
    }

    layers_.resize(static_cast<size_t>(num_layers_));
    auto load_w = [&](const std::string& nm, NativeWeight& w) -> bool {
        const auto& ti = tensors.at(nm);
        w.type = static_cast<uint8_t>(ti.type);
        return upload_raw_to_vram(h, data_off, ti, &w.ptr, vram_acc);
    };

    for (int l = 0; l < num_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        bool ok = upload_f32_to_vram(h, data_off, tensors.at(p + "attn_norm.weight"), &lw.attn_norm, vram_acc)
               && upload_f32_to_vram(h, data_off, tensors.at(p + "ffn_norm.weight"),  &lw.ffn_norm,  vram_acc)
               && load_w(p + "attn_q.weight",      lw.wq)
               && load_w(p + "attn_k.weight",      lw.wk)
               && load_w(p + "attn_v.weight",      lw.wv)
               && load_w(p + "attn_output.weight", lw.wo)
               && load_w(p + "ffn_gate.weight",    lw.w_gate)
               && load_w(p + "ffn_up.weight",      lw.w_up)
               && load_w(p + "ffn_down.weight",    lw.w_down);
        if (!ok) { CloseHandle(h); shutdown(); return false; }
    }
    CloseHandle(h);

    const size_t kv_bytes = static_cast<size_t>(num_layers_) * max_seq_len_ * num_kv_heads_ * head_dim_ * sizeof(__nv_fp8_e4m3);
    const size_t sc_bytes = static_cast<size_t>(num_layers_) * max_seq_len_ * num_kv_heads_ * sizeof(__half);
    if (cudaMalloc(&d_k_cache_, kv_bytes) != cudaSuccess ||
        cudaMalloc(&d_v_cache_, kv_bytes) != cudaSuccess ||
        cudaMalloc(&d_k_scales_, sc_bytes) != cudaSuccess ||
        cudaMalloc(&d_v_scales_, sc_bytes) != cudaSuccess) {
        shutdown(); return false;
    }
    vram_acc += 2ULL * (kv_bytes + sc_bytes);

    const int kv_dim       = num_kv_heads_ * head_dim_;
    const size_t b_ids     = static_cast<size_t>(kMaxDraftBatch) * sizeof(int32_t);
    const size_t b_hid     = static_cast<size_t>(kMaxDraftBatch) * hidden_dim_ * sizeof(float);
    const size_t b_q8_h    = static_cast<size_t>(kMaxDraftBatch) * (hidden_dim_ / kernels::QK_K) * sizeof(kernels::block_q8_K);
    const size_t b_kv      = static_cast<size_t>(kMaxDraftBatch) * kv_dim * sizeof(float);
    const size_t b_ffn     = static_cast<size_t>(kMaxDraftBatch) * intermediate_dim_ * sizeof(float);
    const size_t b_q8_ffn  = static_cast<size_t>(kMaxDraftBatch) * (intermediate_dim_ / kernels::QK_K) * sizeof(kernels::block_q8_K);
    const size_t b_ffn16   = static_cast<size_t>(kMaxDraftBatch) * std::max(hidden_dim_, intermediate_dim_) * sizeof(__half);
    const size_t b_wtile   = kDraftWeightTileHalfs * sizeof(__half);
    const size_t b_logits  = static_cast<size_t>(kMaxDraftBatch) * vocab_size_ * sizeof(float);
    const size_t b_tmask   = static_cast<size_t>(kernels::kMaxPrefillBatch) * kernels::kTreeMaskWords * sizeof(uint64_t);

    if (cudaMalloc(&d_token_ids_, b_ids) != cudaSuccess ||
        cudaMalloc(&d_hidden_, b_hid) != cudaSuccess ||
        cudaMalloc(&d_norm_, b_hid) != cudaSuccess ||
        cudaMalloc(&d_q8_hidden_, b_q8_h) != cudaSuccess ||
        cudaMalloc(&d_q_, b_hid) != cudaSuccess ||
        cudaMalloc(&d_k_, b_kv) != cudaSuccess ||
        cudaMalloc(&d_v_, b_kv) != cudaSuccess ||
        cudaMalloc(&d_attn_out_, b_hid) != cudaSuccess ||
        cudaMalloc(&d_gate_, b_ffn) != cudaSuccess ||
        cudaMalloc(&d_up_, b_ffn) != cudaSuccess ||
        cudaMalloc(&d_q8_ffn_, b_q8_ffn) != cudaSuccess ||
        cudaMalloc(&d_ffn_fp16_, b_ffn16) != cudaSuccess ||
        cudaMalloc(&d_w_tile_, b_wtile) != cudaSuccess ||
        cudaMalloc(&d_logits_, b_logits) != cudaSuccess ||
        cudaMalloc(&d_argmax_out_, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_tree_pos_ids_, b_ids) != cudaSuccess ||
        cudaMalloc(&d_tree_mask_, b_tmask) != cudaSuccess ||
        cudaMalloc(&d_topk_ids_, static_cast<size_t>(kMaxDraftBatch) * kTreeTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_topk_probs_, static_cast<size_t>(kMaxDraftBatch) * kTreeTopK * sizeof(float)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
        shutdown(); return false;
    }
    cublasSetMathMode(cublas_handle_, CUBLAS_DEFAULT_MATH);
    d_act_fp16_ = d_ffn_fp16_;

    vram_acc += b_ids * 2ULL + 4ULL * b_hid + b_q8_h + 2ULL * b_kv + 2ULL * b_ffn + b_q8_ffn
              + b_ffn16 + b_wtile + b_logits + b_tmask + 1024ULL;

    h_logits_.resize(static_cast<size_t>(vocab_size_));
    total_vram_bytes_ = vram_acc;
    reset_kv();
    initialized_ = true;

    const double kv_mib = static_cast<double>(2ULL * (kv_bytes + sc_bytes)) / 1048576.0;
    std::printf("[LlamaDraft Native+FP8+TC] %dL, dim=%d, ffn=%d, GQA=%d:%d, head_dim=%d, tied=%s, rope=%s\n",
                num_layers_, hidden_dim_, intermediate_dim_, num_q_heads_, num_kv_heads_, head_dim_,
                tied_embeddings_ ? "YES" : "NO", d_rope_freqs_ ? "GGUF" : "Formula");
    std::printf("  Types: ");
    for (const auto& [tp, cnt] : hist) std::printf("%s=%d ", kernels::ggml_type_name(tp), cnt);
    std::printf("| FP8 KV=%.1f MiB | Total VRAM=%.1f MiB\n", kv_mib, static_cast<double>(total_vram_bytes_) / 1048576.0);
    return true;
}

void Llama1BDraftModel::shutdown() {
    initialized_ = false;
    if (cublas_handle_) { cublasDestroy(cublas_handle_); cublas_handle_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (d_topk_probs_) { cudaFree(d_topk_probs_); d_topk_probs_ = nullptr; }
    if (d_topk_ids_) { cudaFree(d_topk_ids_); d_topk_ids_ = nullptr; }
    if (d_tree_mask_) { cudaFree(d_tree_mask_); d_tree_mask_ = nullptr; }
    if (d_tree_pos_ids_) { cudaFree(d_tree_pos_ids_); d_tree_pos_ids_ = nullptr; }
    if (d_argmax_out_) { cudaFree(d_argmax_out_); d_argmax_out_ = nullptr; }
    if (d_logits_) { cudaFree(d_logits_); d_logits_ = nullptr; }
    if (d_w_tile_) { cudaFree(d_w_tile_); d_w_tile_ = nullptr; }
    if (d_ffn_fp16_) { cudaFree(d_ffn_fp16_); d_ffn_fp16_ = nullptr; }
    d_act_fp16_ = nullptr;
    if (d_q8_ffn_) { cudaFree(d_q8_ffn_); d_q8_ffn_ = nullptr; }
    if (d_up_) { cudaFree(d_up_); d_up_ = nullptr; }
    if (d_gate_) { cudaFree(d_gate_); d_gate_ = nullptr; }
    if (d_attn_out_) { cudaFree(d_attn_out_); d_attn_out_ = nullptr; }
    if (d_v_) { cudaFree(d_v_); d_v_ = nullptr; }
    if (d_k_) { cudaFree(d_k_); d_k_ = nullptr; }
    if (d_q_) { cudaFree(d_q_); d_q_ = nullptr; }
    if (d_q8_hidden_) { cudaFree(d_q8_hidden_); d_q8_hidden_ = nullptr; }
    if (d_norm_) { cudaFree(d_norm_); d_norm_ = nullptr; }
    if (d_hidden_) { cudaFree(d_hidden_); d_hidden_ = nullptr; }
    if (d_token_ids_) { cudaFree(d_token_ids_); d_token_ids_ = nullptr; }
    if (d_v_scales_) { cudaFree(d_v_scales_); d_v_scales_ = nullptr; }
    if (d_k_scales_) { cudaFree(d_k_scales_); d_k_scales_ = nullptr; }
    if (d_v_cache_) { cudaFree(d_v_cache_); d_v_cache_ = nullptr; }
    if (d_k_cache_) { cudaFree(d_k_cache_); d_k_cache_ = nullptr; }

    for (auto& lw : layers_) {
        if (lw.attn_norm)  cudaFree(lw.attn_norm);
        if (lw.ffn_norm)   cudaFree(lw.ffn_norm);
        if (lw.wq.ptr)     cudaFree(lw.wq.ptr);
        if (lw.wk.ptr)     cudaFree(lw.wk.ptr);
        if (lw.wv.ptr)     cudaFree(lw.wv.ptr);
        if (lw.wo.ptr)     cudaFree(lw.wo.ptr);
        if (lw.w_gate.ptr) cudaFree(lw.w_gate.ptr);
        if (lw.w_up.ptr)   cudaFree(lw.w_up.ptr);
        if (lw.w_down.ptr) cudaFree(lw.w_down.ptr);
    }
    layers_.clear();

    if (d_rope_freqs_) { cudaFree(d_rope_freqs_); d_rope_freqs_ = nullptr; }
    if (d_output_norm_) { cudaFree(d_output_norm_); d_output_norm_ = nullptr; }
    if (!tied_embeddings_ && d_lm_head_.ptr) cudaFree(d_lm_head_.ptr);
    d_lm_head_ = {};
    if (d_tok_embd_.ptr) { cudaFree(d_tok_embd_.ptr); d_tok_embd_ = {}; }
    total_vram_bytes_ = 0; kv_len_ = 0; kv_tokens_.clear();
}

void Llama1BDraftModel::reset_kv() { kv_len_ = 0; kv_tokens_.clear(); }

void Llama1BDraftModel::rollback_kv(int new_kv_len) {
    kv_len_ = std::max(0, std::min(new_kv_len, max_seq_len_));
    if (static_cast<int>(kv_tokens_.size()) > kv_len_) kv_tokens_.resize(static_cast<size_t>(kv_len_));
}

bool Llama1BDraftModel::gemm_draft_tc(
    const NativeWeight& w,
    const __half*       d_X_fp16,
    float*              d_Y,
    int                 out_rows,
    int                 in_cols,
    int                 batch_tokens,
    bool                add_residual
) {
    const int num_k_blocks = in_cols / kernels::QK_K;
    const size_t row_bytes = kernels::ggml_type_row_bytes(w.type, in_cols);
    if (row_bytes == 0ULL) return false;

    int max_tile_rows = static_cast<int>(kDraftWeightTileHalfs / static_cast<size_t>(in_cols));
    max_tile_rows = (max_tile_rows >= 64) ? (max_tile_rows & ~63) : std::max(1, max_tile_rows);

    const float alpha = 1.0f;
    const float beta  = add_residual ? 1.0f : 0.0f;

    for (int row_start = 0; row_start < out_rows; row_start += max_tile_rows) {
        const int tile_rows = std::min(max_tile_rows, out_rows - row_start);
        const uint8_t* w_tile_src = static_cast<const uint8_t*>(w.ptr) + static_cast<size_t>(row_start) * row_bytes;

        if (!kernels::launch_dequant_kquant_to_fp16(w.type, w_tile_src, d_w_tile_, tile_rows, num_k_blocks, stream_)) {
            return false;
        }

        const cublasStatus_t st = cublasGemmEx(
            cublas_handle_,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            tile_rows,
            batch_tokens,
            in_cols,
            &alpha,
            d_w_tile_,
            CUDA_R_16F,
            in_cols,
            d_X_fp16,
            CUDA_R_16F,
            in_cols,
            &beta,
            d_Y + row_start,
            CUDA_R_32F,
            out_rows,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

bool Llama1BDraftModel::forward_internal(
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
) {
    if (!initialized_ || batch_tokens <= 0 || batch_tokens > kMaxDraftBatch || (slot_base + batch_tokens) > max_seq_len_) {
        return false;
    }

    const int nb_h   = hidden_dim_ / kernels::QK_K;
    const int nb_ffn = intermediate_dim_ / kernels::QK_K;
    const int kv_dim = num_kv_heads_ * head_dim_;

    cudaMemcpyAsync(d_token_ids_, h_tokens, static_cast<size_t>(batch_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    const int32_t*  pos_ptr  = nullptr;
    const uint64_t* mask_ptr = nullptr;
    if (h_pos_ids != nullptr) {
        cudaMemcpyAsync(d_tree_pos_ids_, h_pos_ids, static_cast<size_t>(batch_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        pos_ptr = d_tree_pos_ids_;
    }
    if (h_all_masks != nullptr && total_mask_nodes > 0) {
        cudaMemcpyAsync(d_tree_mask_, h_all_masks,
                        static_cast<size_t>(total_mask_nodes) * kernels::kTreeMaskWords * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream_);
        mask_ptr = d_tree_mask_;
    }

    draft_detail::emb_lookup_native_kernel<<<dim3(nb_h, batch_tokens), 256, 0, stream_>>>(
        d_tok_embd_.ptr, d_tok_embd_.type, d_token_ids_, d_hidden_, vocab_size_, nb_h);

    // 1..8 tokens: 1-shot __dp4a; 9..16 tokens: Tensor Core FP16 cublasGemmEx
    const bool use_tc = (batch_tokens > kernels::kMaxBatchTokens);
    if (use_tc) {
        if (cublasSetStream(cublas_handle_, stream_) != CUBLAS_STATUS_SUCCESS) return false;
    }

    for (int l = 0; l < num_layers_; ++l) {
        const auto& w = layers_[static_cast<size_t>(l)];

        if (use_tc) {
            draft_detail::rmsnorm_draft_to_fp16_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, w.attn_norm, d_act_fp16_, hidden_dim_, rms_eps_);

            if (!gemm_draft_tc(w.wq, d_act_fp16_, d_q_, hidden_dim_, hidden_dim_, batch_tokens, false) ||
                !gemm_draft_tc(w.wk, d_act_fp16_, d_k_, kv_dim,      hidden_dim_, batch_tokens, false) ||
                !gemm_draft_tc(w.wv, d_act_fp16_, d_v_, kv_dim,      hidden_dim_, batch_tokens, false)) {
                return false;
            }
        } else {
            draft_detail::rmsnorm_draft_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, w.attn_norm, d_norm_, hidden_dim_, rms_eps_);
            draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_h, batch_tokens), 256, 0, stream_>>>(
                d_norm_, d_q8_hidden_, nb_h);

            kernels::launch_kquant_gemm(w.wq.type, w.wq.ptr, d_q8_hidden_, d_q_, hidden_dim_, nb_h, batch_tokens, false, stream_);
            kernels::launch_kquant_gemm(w.wk.type, w.wk.ptr, d_q8_hidden_, d_k_, kv_dim,      nb_h, batch_tokens, false, stream_);
            kernels::launch_kquant_gemm(w.wv.type, w.wv.ptr, d_q8_hidden_, d_v_, kv_dim,      nb_h, batch_tokens, false, stream_);
        }

        draft_detail::rope_q_draft_kernel<<<dim3(num_q_heads_, batch_tokens), head_dim_ / 2, 0, stream_>>>(
            d_q_, num_q_heads_, head_dim_, slot_base, rope_theta_, rope_factor_, d_rope_freqs_, pos_ptr);
        draft_detail::rope_and_store_kv_fp8_draft_kernel<<<dim3(num_kv_heads_, batch_tokens), head_dim_, 0, stream_>>>(
            d_k_, d_v_, d_k_cache_, d_v_cache_, d_k_scales_, d_v_scales_,
            l, max_seq_len_, num_kv_heads_, head_dim_, slot_base, rope_theta_, rope_factor_, d_rope_freqs_, pos_ptr);

        draft_detail::gqa_fp8_attention_draft_kernel<<<dim3(num_q_heads_, batch_tokens), head_dim_, 0, stream_>>>(
            d_q_, d_k_cache_, d_v_cache_, d_k_scales_, d_v_scales_, d_attn_out_,
            l, max_seq_len_, num_q_heads_, num_kv_heads_, head_dim_,
            slot_base, tree_base_past_len, wave_start, mask_ptr);

        if (use_tc) {
            const size_t total_hid = static_cast<size_t>(batch_tokens) * hidden_dim_;
            draft_detail::cast_fp32_to_fp16_draft_kernel<<<static_cast<unsigned int>((total_hid + 255ULL) / 256ULL), 256, 0, stream_>>>(
                d_attn_out_, d_act_fp16_, total_hid);
            if (!gemm_draft_tc(w.wo, d_act_fp16_, d_hidden_, hidden_dim_, hidden_dim_, batch_tokens, true)) return false;

            draft_detail::rmsnorm_draft_to_fp16_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, w.ffn_norm, d_act_fp16_, hidden_dim_, rms_eps_);
            if (!gemm_draft_tc(w.w_gate, d_act_fp16_, d_gate_, intermediate_dim_, hidden_dim_, batch_tokens, false) ||
                !gemm_draft_tc(w.w_up,   d_act_fp16_, d_up_,   intermediate_dim_, hidden_dim_, batch_tokens, false)) {
                return false;
            }

            const size_t total_ffn = static_cast<size_t>(batch_tokens) * intermediate_dim_;
            draft_detail::swiglu_fp32_to_fp16_draft_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream_>>>(
                d_gate_, d_up_, d_ffn_fp16_, total_ffn);
            if (!gemm_draft_tc(w.w_down, d_ffn_fp16_, d_hidden_, hidden_dim_, intermediate_dim_, batch_tokens, true)) return false;
        } else {
            draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_h, batch_tokens), 256, 0, stream_>>>(
                d_attn_out_, d_q8_hidden_, nb_h);
            kernels::launch_kquant_gemm(w.wo.type, w.wo.ptr, d_q8_hidden_, d_hidden_, hidden_dim_, nb_h, batch_tokens, true, stream_);

            draft_detail::rmsnorm_draft_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, w.ffn_norm, d_norm_, hidden_dim_, rms_eps_);
            draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_h, batch_tokens), 256, 0, stream_>>>(
                d_norm_, d_q8_hidden_, nb_h);

            kernels::launch_kquant_gemm(w.w_gate.type, w.w_gate.ptr, d_q8_hidden_, d_gate_, intermediate_dim_, nb_h, batch_tokens, false, stream_);
            kernels::launch_kquant_gemm(w.w_up.type,   w.w_up.ptr,   d_q8_hidden_, d_up_,   intermediate_dim_, nb_h, batch_tokens, false, stream_);

            const size_t total_ffn = static_cast<size_t>(batch_tokens) * intermediate_dim_;
            draft_detail::swiglu_draft_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream_>>>(
                d_gate_, d_up_, total_ffn);

            draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_ffn, batch_tokens), 256, 0, stream_>>>(
                d_gate_, d_q8_ffn_, nb_ffn);
            kernels::launch_kquant_gemm(w.w_down.type, w.w_down.ptr, d_q8_ffn_, d_hidden_, hidden_dim_, nb_ffn, batch_tokens, true, stream_);
        }
    }

    if (compute_all_logits) {
        if (use_tc) {
            draft_detail::rmsnorm_draft_to_fp16_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, d_output_norm_, d_act_fp16_, hidden_dim_, rms_eps_);
            if (!gemm_draft_tc(d_lm_head_, d_act_fp16_, d_logits_, vocab_size_, hidden_dim_, batch_tokens, false)) return false;
        } else {
            draft_detail::rmsnorm_draft_kernel<<<batch_tokens, 256, 0, stream_>>>(
                d_hidden_, d_output_norm_, d_norm_, hidden_dim_, rms_eps_);
            draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_h, batch_tokens), 256, 0, stream_>>>(
                d_norm_, d_q8_hidden_, nb_h);
            kernels::launch_kquant_gemm(d_lm_head_.type, d_lm_head_.ptr, d_q8_hidden_, d_logits_, vocab_size_, nb_h, batch_tokens, false, stream_);
        }
    } else if (compute_last_logit) {
        const float* last_h = d_hidden_ + static_cast<size_t>(batch_tokens - 1) * hidden_dim_;
        draft_detail::rmsnorm_draft_kernel<<<1, 256, 0, stream_>>>(last_h, d_output_norm_, d_norm_, hidden_dim_, rms_eps_);
        draft_detail::quant_q8_K_draft_kernel<<<dim3(nb_h, 1), 256, 0, stream_>>>(d_norm_, d_q8_hidden_, nb_h);
        kernels::launch_kquant_gemm(d_lm_head_.type, d_lm_head_.ptr, d_q8_hidden_, d_logits_, vocab_size_, nb_h, 1, false, stream_);
    }

    return (cudaGetLastError() == cudaSuccess);
}

bool Llama1BDraftModel::forward_batch(const int32_t* h_tokens, int batch_tokens, int past_len, bool compute_logits) {
    return forward_internal(h_tokens, batch_tokens, past_len, compute_logits, false, nullptr, nullptr, 0, past_len, 0);
}

bool Llama1BDraftModel::forward_tree_wave(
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
) {
    const int slot_base = base_past_len + wave_start;
    if (!forward_internal(h_tokens, wave_size, slot_base, false, true,
                          h_pos_ids, h_all_masks, total_mask_nodes, base_past_len, wave_start)) {
        return false;
    }

    const float inv_t = (eval_temp > 1e-4f) ? (1.0f / eval_temp) : 1.0f;
    draft_detail::logits_topk4_softmax_kernel<<<wave_size, 256, 0, stream_>>>(
        d_logits_, vocab_size_, inv_t, d_topk_ids_, d_topk_probs_);

    const size_t k_cnt = static_cast<size_t>(wave_size) * kTreeTopK;
    cudaMemcpyAsync(h_topk_ids_out,   d_topk_ids_,   k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_topk_probs_out, d_topk_probs_, k_cnt * sizeof(float),   cudaMemcpyDeviceToHost, stream_);
    return (cudaStreamSynchronize(stream_) == cudaSuccess);
}

void Llama1BDraftModel::propose_tree(
    std::vector<TreeNode>& tree,
    int                    max_nodes,
    int                    max_depth,
    float                  temperature
) {
    if (!initialized_ || tree.empty() || max_depth <= 0) return;

    const int L             = kv_len_;
    const int eff_max_nodes = std::min({ max_nodes, kernels::kMaxTreeNodes, max_seq_len_ - L });
    const int eff_max_depth = std::min(max_depth, kernels::kMaxTreeDepth);
    if (eff_max_nodes <= 1 || eff_max_depth <= 0) return;
    if (static_cast<int>(tree.size()) >= eff_max_nodes) {
        tree.resize(static_cast<size_t>(eff_max_nodes));
        return;
    }

    const float eval_temp = (temperature > 0.0f) ? temperature : 1.0f;
    constexpr int   kW                = kernels::kTreeMaskWords;
    constexpr int   kShallowDepthCut  = 16;
    constexpr float kSpineMinCondProb = 0.35f;

    std::vector<uint64_t> h_mask(static_cast<size_t>(eff_max_nodes) * kW, 0ULL);
    std::vector<float>    cum_prob(static_cast<size_t>(eff_max_nodes), 0.0f);
    cum_prob[0] = 1.0f;

    const int init_n = static_cast<int>(tree.size());
    h_mask[0] = 1ULL;
    for (int i = 1; i < init_n; ++i) {
        const int p = tree[static_cast<size_t>(i)].parent;
        for (int w = 0; w < kW; ++w) {
            h_mask[static_cast<size_t>(i) * kW + w] = h_mask[static_cast<size_t>(p) * kW + w];
        }
        h_mask[static_cast<size_t>(i) * kW + static_cast<size_t>(i >> 6)] |= (1ULL << (i & 63));
    }

    auto has_child = [&](int parent, int32_t tok) -> bool {
        for (int i = 1; i < static_cast<int>(tree.size()); ++i) {
            if (tree[static_cast<size_t>(i)].parent == parent &&
                tree[static_cast<size_t>(i)].token_id == tok) {
                return true;
            }
        }
        return false;
    };

    std::priority_queue<FrontierCand> branch_pq;

    // Day cac nhanh phu vao branch_pq:
    // - Uu tien cao cho cac diem phan nhanh co do bat dinh cao o tang nong (depth <= 16)
    // - Dynamic Confidence Pruning tranh de nhanh rac khi top1_p >= 0.82
    auto push_branch_children = [&](int parent_idx, int parent_depth, float parent_cum_p,
                                    const int32_t* ids4, const float* probs4, int k_start) {
        if (parent_depth >= eff_max_depth) return;
        const float top1_p = probs4[0];
        int   max_branch   = kTreeTopK;
        float min_prob     = 0.015f;

        if (top1_p >= 0.82f) {
            max_branch = 1;
            min_prob   = 0.0f;
        } else if (top1_p >= 0.45f) {
            max_branch = 3;
            min_prob   = 0.06f;
        }

        const int   child_depth    = parent_depth + 1;
        const float uncertainty    = 1.0f - top1_p;
        const float shallow_weight = (child_depth <= kShallowDepthCut)
                                   ? (1.6f + 1.4f * uncertainty)
                                   : 0.65f;

        for (int k = k_start; k < max_branch; ++k) {
            const float cp = probs4[k];
            if (cp <= 1e-6f) break;
            if (k > 0 && cp < min_prob) break;
            const float c_cum = parent_cum_p * cp;
            branch_pq.push(FrontierCand{
                c_cum * shallow_weight,
                c_cum,
                cp,
                ids4[k],
                parent_idx,
                child_depth
            });
        }
    };

    int32_t w_toks[kMaxDraftBatch]{};
    int32_t w_pos[kMaxDraftBatch]{};
    int32_t top_ids[kMaxDraftBatch * kTreeTopK]{};
    float   top_probs[kMaxDraftBatch * kTreeTopK]{};

    // Buoc 1: Danh gia goc 0 + nhanh N-Gram (neu co) theo dot <= 16 nut
    std::vector<int32_t> init_top_ids(static_cast<size_t>(init_n) * kTreeTopK, 0);
    std::vector<float>   init_top_probs(static_cast<size_t>(init_n) * kTreeTopK, 0.0f);

    for (int w0 = 0; w0 < init_n; w0 += kMaxDraftBatch) {
        const int cur_b = std::min(kMaxDraftBatch, init_n - w0);
        for (int b = 0; b < cur_b; ++b) {
            const auto& nd = tree[static_cast<size_t>(w0 + b)];
            w_toks[b] = nd.token_id;
            w_pos[b]  = L + nd.depth;
        }
        if (!forward_tree_wave(w_toks, w_pos, h_mask.data(), init_n, w0, cur_b, L, eval_temp, top_ids, top_probs)) {
            return;
        }
        for (int b = 0; b < cur_b; ++b) {
            const int idx = w0 + b;
            std::memcpy(&init_top_ids[static_cast<size_t>(idx) * kTreeTopK],   &top_ids[b * kTreeTopK],   kTreeTopK * sizeof(int32_t));
            std::memcpy(&init_top_probs[static_cast<size_t>(idx) * kTreeTopK], &top_probs[b * kTreeTopK], kTreeTopK * sizeof(float));

            if (idx + 1 < init_n && tree[static_cast<size_t>(idx + 1)].parent == idx) {
                float p_next = 0.08f;
                const int32_t next_tok = tree[static_cast<size_t>(idx + 1)].token_id;
                for (int k = 0; k < kTreeTopK; ++k) {
                    if (top_ids[b * kTreeTopK + k] == next_tok) {
                        p_next = std::max(p_next, top_probs[b * kTreeTopK + k]);
                        break;
                    }
                }
                cum_prob[static_cast<size_t>(idx + 1)] = cum_prob[static_cast<size_t>(idx)] * p_next;
            }
        }
    }

    // Phan bo ngan sach Spine-First:
    // - Danh rieng ~45% ngan sach nut (toi thieu eff_max_depth) cho truc xuong song chinh (+1 truc phu)
    //   dam sau lien tuc toi eff_max_depth (64) chừng nao cond_prob >= 0.35!
    // - 55% ngan sach con lai (+ phan du neu spine dung som) rai cho nhanh phan tan tang nong (depth <= 16)
    const int remaining_total = eff_max_nodes - init_n;
    const int spine_budget    = std::min(remaining_total, std::max(eff_max_depth, (remaining_total * 45) / 100));
    int       spine_nodes_used = 0;

    SpineSlot spine0{};
    SpineSlot spine1{};

    // Bam theo nhanh N-Gram neu 3B dong thuan Top-1 de spine0 dam noi tiep ngay tu duoi N-Gram!
    int spine0_parent = 0;
    while (spine0_parent + 1 < init_n &&
           tree[static_cast<size_t>(spine0_parent + 1)].parent == spine0_parent &&
           tree[static_cast<size_t>(spine0_parent + 1)].token_id == init_top_ids[static_cast<size_t>(spine0_parent) * kTreeTopK]) {
        ++spine0_parent;
    }

    if (tree[static_cast<size_t>(spine0_parent)].depth < eff_max_depth && spine_budget > 0) {
        const int32_t id0 = init_top_ids[static_cast<size_t>(spine0_parent) * kTreeTopK];
        const float   p0  = init_top_probs[static_cast<size_t>(spine0_parent) * kTreeTopK];
        if ((spine0_parent == 0 || p0 >= kSpineMinCondProb) && !has_child(spine0_parent, id0)) {
            spine0.active = true;
            spine0.cand   = FrontierCand{
                cum_prob[static_cast<size_t>(spine0_parent)] * p0,
                cum_prob[static_cast<size_t>(spine0_parent)] * p0,
                p0,
                id0,
                spine0_parent,
                tree[static_cast<size_t>(spine0_parent)].depth + 1
            };
        }
    }

    // Kiem tra nhanh phu thu 2 (spine1) tai diem phan nhanh bat dinh som nhat tren truc 0..spine0_parent
    int spine1_init_parent = -1;
    if (spine_budget >= 2) {
        for (int s = 0; s <= spine0_parent; ++s) {
            const int sd = tree[static_cast<size_t>(s)].depth;
            if (sd >= eff_max_depth || sd > kShallowDepthCut) break;
            const float   p0  = init_top_probs[static_cast<size_t>(s) * kTreeTopK + 0];
            const float   p1  = init_top_probs[static_cast<size_t>(s) * kTreeTopK + 1];
            const int32_t id1 = init_top_ids[static_cast<size_t>(s) * kTreeTopK + 1];
            if (p0 < 0.80f && p1 >= 0.18f && !has_child(s, id1)) {
                spine1.active      = true;
                spine1_init_parent = s;
                spine1.cand        = FrontierCand{
                    cum_prob[static_cast<size_t>(s)] * p1,
                    cum_prob[static_cast<size_t>(s)] * p1,
                    p1,
                    id1,
                    s,
                    sd + 1
                };
                break;
            }
        }
    }

    for (int idx = 0; idx < init_n; ++idx) {
        int k_start = 0;
        if (spine0.active && idx == spine0_parent) {
            k_start = (spine1.active && idx == spine1_init_parent) ? 2 : 1;
        }
        push_branch_children(
            idx,
            tree[static_cast<size_t>(idx)].depth,
            cum_prob[static_cast<size_t>(idx)],
            &init_top_ids[static_cast<size_t>(idx) * kTreeTopK],
            &init_top_probs[static_cast<size_t>(idx) * kTreeTopK],
            k_start
        );
    }

    // Buoc 2: Spine-First Interleaved Wave Expansion (W <= 16 nut/dot, hard_max_waves = max_depth + 8)
    // Moi wave luon uu tien day spine0 + spine1 di sau truoc, phan trong trong cung wave (<= 16)
    // gom them cac nhanh nong (depth <= 16) ma KHONG XAM PHAM vao ngan sach da giu cho spine!
    int waves = 0;
    const int hard_max_waves = eff_max_depth + 8;

    while (static_cast<int>(tree.size()) < eff_max_nodes &&
           waves < hard_max_waves &&
           (spine0.active || spine1.active || !branch_pq.empty())) {
        const int wave_start = static_cast<int>(tree.size());
        const int room       = std::min(kMaxDraftBatch, eff_max_nodes - wave_start);
        int wave_size        = 0;
        int wave_spine0_pos  = -1;
        int wave_spine1_pos  = -1;

        auto append_to_wave = [&](const FrontierCand& cand) -> bool {
            if (wave_size >= room || static_cast<int>(tree.size()) >= eff_max_nodes) return false;
            if (cand.depth > eff_max_depth || has_child(cand.parent, cand.token_id)) return false;

            const int idx = static_cast<int>(tree.size());
            tree.push_back(TreeNode{ cand.token_id, cand.parent, cand.depth, cand.cond_prob, false });
            cum_prob[static_cast<size_t>(idx)] = cand.cum_prob;

            for (int w = 0; w < kW; ++w) {
                h_mask[static_cast<size_t>(idx) * kW + w] = h_mask[static_cast<size_t>(cand.parent) * kW + w];
            }
            h_mask[static_cast<size_t>(idx) * kW + static_cast<size_t>(idx >> 6)] |= (1ULL << (idx & 63));

            w_toks[wave_size] = cand.token_id;
            w_pos[wave_size]  = L + cand.depth;
            ++wave_size;
            return true;
        };

        // 2A. Uu tien so 1: Dam truc xuong song chinh spine0 & truc phu spine1
        if (spine0.active) {
            const FrontierCand c = spine0.cand;
            spine0.active = false;
            if (append_to_wave(c)) {
                wave_spine0_pos = wave_size - 1;
                ++spine_nodes_used;
            }
        }
        if (spine1.active && spine_nodes_used < spine_budget) {
            const FrontierCand c = spine1.cand;
            spine1.active = false;
            if (append_to_wave(c)) {
                wave_spine1_pos = wave_size - 1;
                ++spine_nodes_used;
            }
        }

        // 2B. Uu tien so 2: Dong goi them nhanh phu vao cung wave (bao ve tuyet doi ngan sach spine)
        const bool spine_running       = (wave_spine0_pos >= 0 || wave_spine1_pos >= 0);
        const int  reserved_for_spines = spine_running ? std::max(0, spine_budget - spine_nodes_used) : 0;
        const int  avail_for_branches  = std::max(0, (eff_max_nodes - static_cast<int>(tree.size())) - reserved_for_spines);
        int        branch_room         = std::min(room - wave_size, avail_for_branches);

        float best_branch_prio = -1.0f;
        while (branch_room > 0 && !branch_pq.empty()) {
            const FrontierCand cand = branch_pq.top();
            if (best_branch_prio > 0.0f && wave_size >= 8 && cand.priority < best_branch_prio * 0.015f) {
                break;
            }
            branch_pq.pop();

            if (append_to_wave(cand)) {
                if (best_branch_prio < 0.0f) best_branch_prio = cand.priority;
                --branch_room;
            }
        }

        if (wave_size == 0) break;
        if (static_cast<int>(tree.size()) >= eff_max_nodes) break;

        bool any_expandable = false;
        for (int b = 0; b < wave_size; ++b) {
            if (tree[static_cast<size_t>(wave_start + b)].depth < eff_max_depth) {
                any_expandable = true;
                break;
            }
        }
        if (!any_expandable) {
            ++waves;
            continue;
        }

        if (!forward_tree_wave(w_toks, w_pos, h_mask.data(), static_cast<int>(tree.size()),
                               wave_start, wave_size, L, eval_temp, top_ids, top_probs)) {
            break;
        }
        ++waves;

        // 2C. Phan nhanh ket qua sau wave: giu lien tuc spine0/spine1 + day nhanh phu vao branch_pq
        for (int b = 0; b < wave_size; ++b) {
            const int idx     = wave_start + b;
            const int d       = tree[static_cast<size_t>(idx)].depth;
            if (d >= eff_max_depth) continue;

            const int32_t* ids4   = &top_ids[b * kTreeTopK];
            const float*   probs4 = &top_probs[b * kTreeTopK];
            const float    p_cum  = cum_prob[static_cast<size_t>(idx)];

            if (b == wave_spine0_pos) {
                if (probs4[0] >= kSpineMinCondProb && spine_nodes_used < spine_budget) {
                    spine0.active = true;
                    spine0.cand   = FrontierCand{ p_cum * probs4[0], p_cum * probs4[0], probs4[0], ids4[0], idx, d + 1 };

                    int k_start = 1;
                    // Neu spine1 dang ranh va gap diem bat dinh o tang nong, re nhanh spine1 tai day
                    if (!spine1.active && wave_spine1_pos < 0 && d <= kShallowDepthCut &&
                        probs4[0] < 0.80f && probs4[1] >= 0.18f && (spine_nodes_used + 1) < spine_budget) {
                        spine1.active = true;
                        spine1.cand   = FrontierCand{ p_cum * probs4[1], p_cum * probs4[1], probs4[1], ids4[1], idx, d + 1 };
                        k_start       = 2;
                    }
                    push_branch_children(idx, d, p_cum, ids4, probs4, k_start);
                } else {
                    // Spine0 het do tu tin (< 0.35): tha toan bo con vao branch_pq va mo khoa ngan sach con du
                    push_branch_children(idx, d, p_cum, ids4, probs4, 0);
                }
            } else if (b == wave_spine1_pos) {
                if (probs4[0] >= kSpineMinCondProb && spine_nodes_used < spine_budget) {
                    spine1.active = true;
                    spine1.cand   = FrontierCand{ p_cum * probs4[0], p_cum * probs4[0], probs4[0], ids4[0], idx, d + 1 };
                    push_branch_children(idx, d, p_cum, ids4, probs4, 1);
                } else {
                    push_branch_children(idx, d, p_cum, ids4, probs4, 0);
                }
            } else {
                push_branch_children(idx, d, p_cum, ids4, probs4, 0);
            }
        }
    }
}

int32_t Llama1BDraftModel::sample_next_token(float* out_probs_row) {
    if (temperature_ <= 0.0f) {
        draft_detail::argmax_f32_kernel<<<1, 256, 0, stream_>>>(d_logits_, vocab_size_, d_argmax_out_);
        int32_t best = 0;
        cudaMemcpyAsync(&best, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        return best;
    }

    cudaMemcpyAsync(h_logits_.data(), d_logits_, static_cast<size_t>(vocab_size_) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    const float inv_t = 1.0f / temperature_;
    float max_v = h_logits_[0] * inv_t;
    for (int i = 1; i < vocab_size_; ++i) {
        const float v = h_logits_[static_cast<size_t>(i)] * inv_t;
        if (v > max_v) max_v = v;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab_size_; ++i) {
        const float e = std::exp(h_logits_[static_cast<size_t>(i)] * inv_t - max_v);
        h_logits_[static_cast<size_t>(i)] = e;
        sum += static_cast<double>(e);
    }
    const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int i = 0; i < vocab_size_; ++i) h_logits_[static_cast<size_t>(i)] *= inv_s;
    if (out_probs_row) std::memcpy(out_probs_row, h_logits_.data(), static_cast<size_t>(vocab_size_) * sizeof(float));

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng_);
    float cdf = 0.0f;
    for (int i = 0; i < vocab_size_; ++i) {
        cdf += h_logits_[static_cast<size_t>(i)];
        if (r <= cdf) return i;
    }
    return vocab_size_ - 1;
}

void Llama1BDraftModel::prefill(const int32_t* tokens, int count) {
    int off = 0;
    while (off < count) {
        const int chunk = std::min(kMaxDraftBatch, count - off);
        forward_batch(tokens + off, chunk, kv_len_, false);
        kv_len_ += chunk;
        off += chunk;
    }
    cudaStreamSynchronize(stream_);
}

void Llama1BDraftModel::propose(
    int32_t               anchor_token,
    int                   k_draft,
    std::vector<int32_t>& out_draft_tokens,
    std::vector<float>&   out_draft_probs
) {
    out_draft_tokens.clear();
    out_draft_tokens.reserve(static_cast<size_t>(k_draft));
    if (temperature_ > 0.0f) out_draft_probs.resize(static_cast<size_t>(k_draft) * vocab_size_);
    else                     out_draft_probs.clear();

    int32_t cur_tok = anchor_token;
    for (int i = 0; i < k_draft; ++i) {
        forward_batch(&cur_tok, 1, kv_len_, true);
        kv_len_ += 1;
        float* probs_dst = (temperature_ > 0.0f) ? (out_draft_probs.data() + static_cast<size_t>(i) * vocab_size_) : nullptr;
        const int32_t next_tok = sample_next_token(probs_dst);
        out_draft_tokens.push_back(next_tok);
        cur_tok = next_tok;
    }
}

void Llama1BDraftModel::accept_last_draft_token(int32_t last_draft_token) {
    if (kv_len_ < max_seq_len_) {
        forward_batch(&last_draft_token, 1, kv_len_, false);
        kv_len_ += 1;
        cudaStreamSynchronize(stream_);
    }
}

bool Llama1BDraftModel::generate_standalone(
    const std::vector<int32_t>& prompt_tokens,
    int                         max_new_tokens,
    int32_t                     eos_token_id,
    bool                        reset_kv_flag,
    std::vector<int32_t>&       out_tokens,
    double*                     out_tok_per_sec,
    TokenStreamCallback         on_token
) {
    if (!initialized_ || prompt_tokens.empty()) return false;
    out_tokens.clear();

    int keep_len = 0;
    if (reset_kv_flag) {
        reset_kv();
    } else {
        const int max_lcp = std::min(static_cast<int>(kv_tokens_.size()), static_cast<int>(prompt_tokens.size()) - 1);
        while (keep_len < max_lcp && kv_tokens_[static_cast<size_t>(keep_len)] == prompt_tokens[static_cast<size_t>(keep_len)]) ++keep_len;
        rollback_kv(keep_len);
    }

    const int prefill_end = static_cast<int>(prompt_tokens.size()) - 1;
    if (prefill_end > keep_len) {
        prefill(prompt_tokens.data() + keep_len, prefill_end - keep_len);
        kv_tokens_.insert(kv_tokens_.end(), prompt_tokens.begin() + keep_len, prompt_tokens.begin() + prefill_end);
    }

    int32_t cur = prompt_tokens.back();
    const auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < max_new_tokens && kv_len_ < max_seq_len_; ++step) {
        forward_batch(&cur, 1, kv_len_, true);
        kv_tokens_.push_back(cur);
        kv_len_ += 1;

        const int32_t next_tok = sample_next_token(nullptr);
        out_tokens.push_back(next_tok);
        cur = next_tok;

        if (eos_token_id >= 0 && next_tok == eos_token_id) break;
        if (on_token && !on_token(next_tok)) break;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_tok_per_sec && secs > 0.0) *out_tok_per_sec = static_cast<double>(out_tokens.size()) / secs;
    return true;
}

} // namespace vortex::runtime