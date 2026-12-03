#include "runtime/vortex_runtime.hpp"
#include "kernels/gguf_iq_grids.cuh"

#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace vortex::runtime::detail {

__global__ void final_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__       y,
    int                       hidden_dim,
    float                     eps
) {
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * hidden_dim;
    float*       y_row = y + static_cast<size_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFFU, sum_sq, offset);
    }

    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        const int num_warps = blockDim.x >> 5;
        float total_sq = (lane < num_warps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xFFFFFFFFU, total_sq, offset);
        }
        if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        y_row[i] = x_row[i] * inv_rms * w[i];
    }
}

__global__ void final_rmsnorm_f32_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __half* __restrict__      y_fp16,
    int                       hidden_dim,
    float                     eps
) {
    const int row = blockIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * hidden_dim;
    __half*      y_row = y_fp16 + static_cast<size_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFFU, sum_sq, offset);
    }

    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        const int num_warps = blockDim.x >> 5;
        float total_sq = (lane < num_warps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xFFFFFFFFU, total_sq, offset);
        }
        if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        const float val = x_row[i] * inv_rms * w[i];
        y_row[i] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
    }
}

__global__ void quantize_f32_to_q8_K_kernel(
    const float* __restrict__         x,
    kernels::block_q8_K* __restrict__ out
) {
    const int blk_global = blockIdx.x;
    const int tid = threadIdx.x;

    const float v = x[static_cast<size_t>(blk_global) * kernels::QK_K + tid];
    float amax = fabsf(v);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFU, amax, offset));
    }

    __shared__ float s_max[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFU, m, offset));
        }
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float max_abs = s_max[0];
    const float d = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
    const float inv_d = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    const int q_int = max(-127, min(127, __float2int_rn(v * inv_d)));
    kernels::block_q8_K* dst = out + blk_global;
    dst->qs[tid] = static_cast<int8_t>(q_int);
    if (tid == 0) dst->d = d;

    int group_sum = q_int;
    for (int offset = 8; offset > 0; offset >>= 1) {
        group_sum += __shfl_down_sync(0xFFFFFFFFU, group_sum, offset);
    }
    if ((tid & 15) == 0) dst->bsums[tid >> 4] = static_cast<int16_t>(group_sum);
}

// GPU Exact Top-8 Logits Extractor (Grid = batch_tokens, Block = 256):
// Thay the viec copy 115 MiB logits D2H bang dung 14 KiB (top-8 ids + raw logits),
// vua phuc vu 100% Exact Greedy (top1) vua phuc vu Near-Optimal Acceptance (--accept-ratio)!
__global__ void logits_top8_verify_kernel(
    const float* __restrict__ logits,
    int                       vocab_size,
    int32_t* __restrict__     out_ids,
    float* __restrict__       out_vals
) {
    constexpr int K = VortexRuntime::kVerifyTopK; // 8
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const float* lrow = logits + static_cast<size_t>(row) * vocab_size;

    float   lv[K];
    int32_t li[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        lv[k] = -1e38f;
        li[k] = -1;
    }

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = lrow[i];
        if (v > lv[K - 1]) {
            lv[K - 1] = v;
            li[K - 1] = i;
            #pragma unroll
            for (int k = K - 1; k > 0; --k) {
                if (lv[k] > lv[k - 1]) {
                    const float tv   = lv[k - 1]; lv[k - 1] = lv[k]; lv[k] = tv;
                    const int32_t ti = li[k - 1]; li[k - 1] = li[k]; li[k] = ti;
                }
            }
        }
    }

    __shared__ float   s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_picked_idx;

    int cur = 0;
    for (int k = 0; k < K; ++k) {
        float   bv = (cur < K) ? lv[cur] : -1e38f;
        int32_t bi = (cur < K) ? li[cur] : -1;

        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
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
                if (ov > v || (ov == v && oi >= 0 && (i < 0 || oi < i))) {
                    v = ov;
                    i = oi;
                }
            }
            if (lane == 0) {
                s_picked_idx        = i;
                out_ids[row * K + k]  = (i >= 0) ? i : 0;
                out_vals[row * K + k] = v;
            }
        }
        __syncthreads();

        if (cur < K && li[cur] == s_picked_idx) {
            ++cur;
        }
    }
}

} // namespace vortex::runtime::detail

namespace vortex::runtime {

namespace {

inline constexpr bool is_iq_quant_type_host(uint32_t qtype) {
    using namespace kernels;
    return qtype == kQuantIQ2_XXS || qtype == kQuantIQ2_XS  || qtype == kQuantIQ3_XXS
        || qtype == kQuantIQ1_S   || qtype == kQuantIQ4_NL  || qtype == kQuantIQ3_S
        || qtype == kQuantIQ2_S   || qtype == kQuantIQ4_XS  || qtype == kQuantIQ1_M;
}

inline uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline float fp16_bits_to_fp32_host(uint16_t h) {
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
    float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
}

void dequant_row_native_host(uint32_t qtype, const uint8_t* src, float* y, int cols) {
    using namespace kernels;

    if (qtype == kQuantF32) {
        std::memcpy(y, src, static_cast<size_t>(cols) * sizeof(float));
        return;
    }
    if (qtype == kQuantF16) {
        for (int i = 0; i < cols; ++i) {
            y[i] = fp16_bits_to_fp32_host(load_u16_le(src + static_cast<size_t>(i) * 2ULL));
        }
        return;
    }
    if (qtype == kQuantQ8_0) {
        const auto* x = reinterpret_cast<const block_q8_0*>(src);
        for (int i = 0; i < cols / 32; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d = fp16_bits_to_fp32_host(rd);
            for (int l = 0; l < 32; ++l) *y++ = d * static_cast<float>(x[i].qs[l]);
        }
        return;
    }
    if (qtype == kQuantIQ4_NL) {
        const IqGridTablePtrs& g = get_iq_grids_host();
        const int nb32 = cols / QK4_NL;
        for (int i = 0; i < nb32; ++i) {
            const uint8_t* sp = src + static_cast<size_t>(i) * sizeof(block_iq4_nl);
            const float d = fp16_bits_to_fp32_host(load_u16_le(sp));
            for (int l = 0; l < 16; ++l) {
                y[l]      = d * static_cast<float>(g.kvalues_iq4nl[sp[2 + l] & 0x0FU]);
                y[l + 16] = d * static_cast<float>(g.kvalues_iq4nl[sp[2 + l] >> 4]);
            }
            y += 32;
        }
        return;
    }

    const int nb = cols / QK_K;
    if (qtype == kQuantQ2_K) {
        const auto* x = reinterpret_cast<const block_q2_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_bits_to_fp32_host(dm[0]), dmin = fp16_bits_to_fp32_host(dm[1]);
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
            const float d_all = fp16_bits_to_fp32_host(rd);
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
            const float d = fp16_bits_to_fp32_host(dm[0]), dmin = fp16_bits_to_fp32_host(dm[1]);
            const uint8_t* q = x[i].qs; int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is,     x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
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
            const float d = fp16_bits_to_fp32_host(dm[0]), dmin = fp16_bits_to_fp32_host(dm[1]);
            const uint8_t* ql = x[i].qs; const uint8_t* qh = x[i].qh;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is,     x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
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
            const float d = fp16_bits_to_fp32_host(rd);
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
    } else if (qtype == kQuantIQ1_M) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        constexpr float kIq1Delta = 0.125f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq1_m);
            const uint16_t sc[4] = {
                load_u16_le(bp + 48), load_u16_le(bp + 50), load_u16_le(bp + 52), load_u16_le(bp + 54)
            };
            const uint16_t d_bits = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
            const float d = fp16_bits_to_fp32_host(d_bits);
            for (int tid = 0; tid < QK_K; ++tid) {
                const int ib64  = tid >> 6;
                const int sub16 = (tid >> 4) & 3;
                const float dl  = d * static_cast<float>(2U * ((sc[ib64] >> (3 * sub16)) & 7U) + 1U);
                const int g = tid >> 3, j = tid & 7;
                const uint8_t qh_b = bp[32 + (g >> 1)];
                const uint8_t nib  = (g & 1) ? static_cast<uint8_t>(qh_b >> 4) : static_cast<uint8_t>(qh_b & 0x0FU);
                const float delta  = (nib & 8U) ? -kIq1Delta : kIq1Delta;
                const uint32_t gidx = static_cast<uint32_t>(bp[g]) | ((static_cast<uint32_t>(nib) & 7U) << 8);
                const int8_t gv = static_cast<int8_t>((grids.iq1s_grid[gidx] >> (j * 8)) & 0xFFU);
                *y++ = dl * (static_cast<float>(gv) + delta);
            }
        }
    } else if (qtype == kQuantIQ1_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        constexpr float kIq1Delta = 0.125f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq1_s);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = load_u16_le(bp + 34 + ib * 2);
                const float dl    = d * static_cast<float>(2U * ((qh >> 12) & 7U) + 1U);
                const float delta = (qh & 0x8000U) ? -kIq1Delta : kIq1Delta;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = static_cast<uint32_t>(bp[2 + ib * 4 + l]) | (((qh >> (3 * l)) & 7U) << 8);
                    const uint64_t g64  = grids.iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((g64 >> (j * 8)) & 0xFFU);
                        *y++ = dl * (static_cast<float>(gv) + delta);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ2_XXS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_xxs);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* sub_p = bp + 2 + ib * 8;
                const uint32_t aux1  = load_u32_le(sub_p + 4);
                const float dl       = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = grids.ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
                    const uint64_t g64  = grids.iq2xxs_grid[sub_p[l]];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (j * 8)) & 0xFFU);
                        *y++ = dl * static_cast<float>(gv) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ2_XS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_xs);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[66 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0FU)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4))    * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl      = (l < 2) ? dl0 : dl1;
                    const uint16_t q16  = load_u16_le(bp + 2 + (ib * 4 + l) * 2);
                    const uint64_t g64  = grids.iq2xs_grid[q16 & 511U];
                    const uint8_t signs = grids.ksigns_iq2xs[q16 >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (j * 8)) & 0xFFU);
                        *y++ = dl * static_cast<float>(gv) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ2_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_s);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[74 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0FU)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4))    * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const int g = ib * 4 + l;
                    const uint32_t gidx = static_cast<uint32_t>(bp[2 + g])
                                        | (((static_cast<uint32_t>(bp[66 + ib]) >> (2 * l)) & 3U) << 8);
                    const uint8_t signs = bp[2 + 32 + g];
                    const uint64_t g64  = grids.iq2s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t gv = static_cast<uint8_t>((g64 >> (j * 8)) & 0xFFU);
                        *y++ = dl * static_cast<float>(gv) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ3_XXS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq3_xxs);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = load_u32_le(bp + 2 + 64 + ib * 4);
                const float dl     = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = grids.ksigns_iq2xs[(aux >> (7 * l)) & 127U];
                    const uint32_t g0   = grids.iq3xxs_grid[bp[2 + ib * 8 + l * 2 + 0]];
                    const uint32_t g1   = grids.iq3xxs_grid[bp[2 + ib * 8 + l * 2 + 1]];
                    for (int j = 0; j < 4; ++j) {
                        *y++ = dl * static_cast<float>((g0 >> (j * 8)) & 0xFFU)
                             * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    for (int j = 0; j < 4; ++j) {
                        *y++ = dl * static_cast<float>((g1 >> (j * 8)) & 0xFFU)
                             * ((signs & grids.kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ3_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq3_s);
            const float d = fp16_bits_to_fp32_host(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[106 + (ib >> 1)];
                const uint8_t sc4  = (ib & 1) ? static_cast<uint8_t>(sc_b >> 4) : static_cast<uint8_t>(sc_b & 0x0FU);
                const float dl     = d * static_cast<float>(1U + 2U * sc4);
                for (int l = 0; l < 4; ++l) {
                    const int k0 = 2 * l;
                    const int k1 = 2 * l + 1;
                    const uint32_t idx0 = static_cast<uint32_t>(bp[2 + ib * 8 + k0])
                                        | (((static_cast<uint32_t>(bp[66 + ib]) >> k0) & 1U) << 8);
                    const uint32_t idx1 = static_cast<uint32_t>(bp[2 + ib * 8 + k1])
                                        | (((static_cast<uint32_t>(bp[66 + ib]) >> k1) & 1U) << 8);
                    const uint32_t g0   = grids.iq3s_grid[idx0];
                    const uint32_t g1   = grids.iq3s_grid[idx1];
                    const uint8_t signs = bp[74 + ib * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        *y++ = dl * static_cast<float>((g0 >> (j * 8)) & 0xFFU)
                             * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    for (int j = 0; j < 4; ++j) {
                        *y++ = dl * static_cast<float>((g1 >> (j * 8)) & 0xFFU)
                             * ((signs & grids.kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (qtype == kQuantIQ4_XS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq4_xs);
            const float d     = fp16_bits_to_fp32_host(load_u16_le(bp));
            const uint16_t sh = load_u16_le(bp + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sl = bp[4 + (ib >> 1)];
                const int ls = static_cast<int>(
                    ((ib & 1) ? (sl >> 4) : (sl & 0x0FU)) | (((sh >> (2 * ib)) & 3U) << 4));
                const float dl    = d * static_cast<float>(ls - 32);
                const uint8_t* qp = bp + 8 + ib * 16;
                for (int l = 0; l < 16; ++l) {
                    y[l]      = dl * static_cast<float>(grids.kvalues_iq4nl[qp[l] & 0x0FU]);
                    y[l + 16] = dl * static_cast<float>(grids.kvalues_iq4nl[qp[l] >> 4]);
                }
                y += 32;
            }
        }
    }
}

void softmax_logits(const float* logits, int vocab_size, float temperature, std::vector<float>& probs) {
    probs.resize(static_cast<size_t>(vocab_size));
    const float inv_t = 1.0f / temperature;
    float max_v = logits[0] * inv_t;
    for (int i = 1; i < vocab_size; ++i) {
        const float v = logits[i] * inv_t;
        if (v > max_v) max_v = v;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float e = std::exp(logits[i] * inv_t - max_v);
        probs[static_cast<size_t>(i)] = e;
        sum += static_cast<double>(e);
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int i = 0; i < vocab_size; ++i) probs[static_cast<size_t>(i)] *= inv_sum;
}

int32_t sample_from_probs(const std::vector<float>& probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng);
    float cdf = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (r <= cdf) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(probs.size() - 1);
}

bool read_file_exact(HANDLE h, uint64_t offset, void* dst, size_t bytes) {
    LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t remaining = bytes;
    while (remaining > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 64ULL * 1024ULL * 1024ULL));
        DWORD read_bytes = 0;
        if (!ReadFile(h, ptr, chunk, &read_bytes, nullptr) || read_bytes != chunk) return false;
        ptr += chunk; remaining -= chunk;
    }
    return true;
}

void append_ngram_branch(
    const std::vector<int32_t>& kv_tokens,
    const std::vector<int32_t>& persistent_history,
    int32_t                     anchor_token,
    int                         max_nodes,
    int                         max_depth,
    int                         ngram_max_len,
    std::vector<TreeNode>&      tree
) {
    if (max_depth <= 0 || static_cast<int>(tree.size()) >= max_nodes) {
        return;
    }

    const int cur_len = static_cast<int>(kv_tokens.size()) + 1;
    auto cur_at = [&](int idx) -> int32_t {
        return (idx < static_cast<int>(kv_tokens.size())) ? kv_tokens[static_cast<size_t>(idx)] : anchor_token;
    };

    auto attach_chain = [&](const auto& get_tok, int start_pos, int avail) {
        const int take = std::min({ avail, ngram_max_len, max_depth, max_nodes - static_cast<int>(tree.size()) });
        int cur_parent = 0;
        for (int step = 0; step < take; ++step) {
            const int32_t tok = get_tok(start_pos + step);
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
                if (static_cast<int>(tree.size()) >= max_nodes) break;
                const int new_idx = static_cast<int>(tree.size());
                tree.push_back(TreeNode{ tok, cur_parent, step + 1, 1.0f, true });
                cur_parent = new_idx;
            }
        }
    };

    if (cur_len >= 3) {
        const int max_n = std::min(5, cur_len - 1);
        for (int n = max_n; n >= 2; --n) {
            for (int end_pos = cur_len - 2; end_pos >= n - 1; --end_pos) {
                bool match = true;
                for (int k = 0; k < n; ++k) {
                    if (cur_at(end_pos - k) != cur_at(cur_len - 1 - k)) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int avail = (cur_len - 1) - end_pos;
                    attach_chain(cur_at, end_pos + 1, avail);
                    return;
                }
            }
        }
    }

    const int p_len = static_cast<int>(persistent_history.size());
    if (cur_len >= 3 && p_len >= 4) {
        auto pers_at = [&](int idx) -> int32_t {
            return persistent_history[static_cast<size_t>(idx)];
        };
        const int max_n = std::min(4, cur_len);
        for (int n = max_n; n >= 3; --n) {
            for (int end_pos = p_len - 2; end_pos >= n - 1; --end_pos) {
                bool match = true;
                for (int k = 0; k < n; ++k) {
                    if (pers_at(end_pos - k) != cur_at(cur_len - 1 - k)) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int avail = (p_len - 1) - end_pos;
                    attach_chain(pers_at, end_pos + 1, avail);
                    return;
                }
            }
        }
    }
}

void build_tree_pos_and_masks(
    const std::vector<TreeNode>& tree,
    int                          base_past_len,
    std::vector<int32_t>&        h_tokens,
    std::vector<int32_t>&        h_pos_ids,
    std::vector<uint64_t>&       h_mask
) {
    constexpr int kW = kernels::kTreeMaskWords;
    const int B = static_cast<int>(tree.size());
    h_tokens.resize(static_cast<size_t>(B));
    h_pos_ids.resize(static_cast<size_t>(B));
    h_mask.assign(static_cast<size_t>(B) * kW, 0ULL);

    for (int i = 0; i < B; ++i) {
        h_tokens[static_cast<size_t>(i)]  = tree[static_cast<size_t>(i)].token_id;
        h_pos_ids[static_cast<size_t>(i)] = base_past_len + tree[static_cast<size_t>(i)].depth;
        if (i == 0) {
            h_mask[0] = 1ULL;
        } else {
            const int p = tree[static_cast<size_t>(i)].parent;
            for (int w = 0; w < kW; ++w) {
                h_mask[static_cast<size_t>(i) * kW + w] = h_mask[static_cast<size_t>(p) * kW + w];
            }
            h_mask[static_cast<size_t>(i) * kW + static_cast<size_t>(i >> 6)] |= (1ULL << (i & 63));
        }
    }
}

} // namespace

VortexRuntime::VortexRuntime()
    : initialized_(false),
      header_{},
      cfg_{},
      past_len_(0),
      tok_emb_row_bytes_(0),
      d_output_norm_(nullptr),
      d_lm_head_(nullptr),
      static_vram_bytes_(0),
      kv_cache_{},
      kv_vram_bytes_(0),
      h_hidden_stage_(nullptr),
      d_hidden_(nullptr),
      d_final_norm_out_(nullptr),
      d_final_q8_(nullptr),
      d_lm_act_fp16_(nullptr),
      d_lm_w_tile_(nullptr),
      d_logits_(nullptr),
      d_verify_ids_(nullptr),
      d_verify_vals_(nullptr),
      d_tree_pos_ids_(nullptr),
      d_tree_mask_(nullptr),
      d_accepted_nodes_(nullptr),
      cublas_handle_(nullptr),
      aux_stream_(nullptr),
      ev_hidden_ready_(nullptr),
      ev_layers_done_(nullptr) {}

VortexRuntime::~VortexRuntime() { shutdown(); }

bool VortexRuntime::load_static_weights(const std::wstring& model_path) {
    HANDLE h = CreateFileW(model_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[VortexRuntime] Khong mo duoc file model.\n");
        return false;
    }

    if (!read_file_exact(h, 0, &header_, sizeof(Vtx70bHeader))) { CloseHandle(h); return false; }

    if (header_.magic != kVtx70bMagic || header_.version != kVtx70bVersion) {
        std::fprintf(stderr, "[VortexRuntime] Sai magic/version (yeu cau VTX70B02)!\n");
        CloseHandle(h); return false;
    }
    if (header_.hidden_dim != static_cast<uint32_t>(kernels::kHiddenDim) ||
        header_.num_layers == 0 || header_.num_layers > kMaxSupportedLayers) {
        CloseHandle(h); return false;
    }

    tok_emb_row_bytes_ = kernels::ggml_type_row_bytes(header_.tok_emb_type, kernels::kHiddenDim);
    const size_t lm_row_bytes        = kernels::ggml_type_row_bytes(header_.lm_head_type, kernels::kHiddenDim);
    const size_t expected_emb_bytes  = static_cast<size_t>(header_.vocab_size) * tok_emb_row_bytes_;
    const size_t expected_lm_bytes   = static_cast<size_t>(header_.vocab_size) * lm_row_bytes;
    const size_t expected_norm_bytes = static_cast<size_t>(kernels::kHiddenDim) * sizeof(float);

    if (tok_emb_row_bytes_ == 0 || lm_row_bytes == 0 ||
        header_.tok_emb_bytes != expected_emb_bytes ||
        header_.lm_head_bytes != expected_lm_bytes ||
        header_.output_norm_bytes != expected_norm_bytes) {
        std::fprintf(stderr, "[VortexRuntime] Kich thuoc static weights V2 khong khop!\n");
        CloseHandle(h); return false;
    }

    h_tok_embeddings_.resize(expected_emb_bytes);
    if (!read_file_exact(h, header_.tok_emb_offset, h_tok_embeddings_.data(), expected_emb_bytes)) {
        CloseHandle(h); return false;
    }

    std::vector<float> h_output_norm(kernels::kHiddenDim);
    if (!read_file_exact(h, header_.output_norm_offset, h_output_norm.data(), expected_norm_bytes)) {
        CloseHandle(h); return false;
    }
    if (cudaMalloc(&d_output_norm_, expected_norm_bytes) != cudaSuccess ||
        cudaMemcpy(d_output_norm_, h_output_norm.data(), expected_norm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        CloseHandle(h); return false;
    }

    if (cudaMalloc(&d_lm_head_, expected_lm_bytes) != cudaSuccess) { CloseHandle(h); return false; }
    const size_t io_chunk = 32ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> tmp_buf(io_chunk);
    size_t done = 0;
    while (done < expected_lm_bytes) {
        const size_t cur = std::min(io_chunk, expected_lm_bytes - done);
        if (!read_file_exact(h, header_.lm_head_offset + done, tmp_buf.data(), cur)) {
            CloseHandle(h); return false;
        }
        if (cudaMemcpy(static_cast<uint8_t*>(d_lm_head_) + done, tmp_buf.data(), cur, cudaMemcpyHostToDevice) != cudaSuccess) {
            CloseHandle(h); return false;
        }
        done += cur;
    }

    CloseHandle(h);
    static_vram_bytes_ = expected_norm_bytes + expected_lm_bytes;
    return true;
}

bool VortexRuntime::init(const std::wstring& model_path, const RuntimeConfig& cfg) {
    shutdown();
    cfg_ = cfg;
    if (cfg_.max_batch_tokens <= 0 || cfg_.max_batch_tokens > kernels::kMaxPrefillBatch) {
        cfg_.max_batch_tokens = kernels::kMaxPrefillBatch;
    }
    if (!load_static_weights(model_path)) { shutdown(); return false; }

    std::vector<LayerDescriptor> descs;
    descs.reserve(header_.num_layers);
    for (uint32_t i = 0; i < header_.num_layers; ++i) {
        descs.push_back(LayerDescriptor{ header_.layers[i].file_offset, static_cast<size_t>(header_.layers[i].size_bytes) });
    }

    if (!streamer_.open(model_path, descs, cfg_.max_ram_layers_override, cfg_.reserve_ram_bytes) ||
        !pipeline_.init(&streamer_, static_cast<size_t>(header_.max_layer_bytes)) ||
        !executor_.init_workspace(kernels::kMaxBatchTokens)) {
        shutdown(); return false;
    }

    const size_t kv_bytes = static_cast<size_t>(header_.num_layers) * cfg_.max_seq_len * kernels::kNumKvHeads * kernels::kHeadDim * sizeof(__nv_fp8_e4m3);
    const size_t sc_bytes = static_cast<size_t>(header_.num_layers) * cfg_.max_seq_len * kernels::kNumKvHeads * sizeof(__half);

    if (cudaMalloc(&kv_cache_.k_cache, kv_bytes) != cudaSuccess ||
        cudaMalloc(&kv_cache_.v_cache, kv_bytes) != cudaSuccess ||
        cudaMalloc(&kv_cache_.k_scales, sc_bytes) != cudaSuccess ||
        cudaMalloc(&kv_cache_.v_scales, sc_bytes) != cudaSuccess) {
        shutdown(); return false;
    }
    kv_cache_.max_seq_len = cfg_.max_seq_len;
    kv_vram_bytes_ = 2ULL * (kv_bytes + sc_bytes);

    const size_t hidden_bytes  = static_cast<size_t>(cfg_.max_batch_tokens) * kernels::kHiddenDim * sizeof(float);
    const size_t norm_bytes    = static_cast<size_t>(kernels::kMaxBatchTokens) * kernels::kHiddenDim * sizeof(float);
    const size_t q8_bytes      = static_cast<size_t>(kernels::kMaxBatchTokens) * (kernels::kHiddenDim / kernels::QK_K) * sizeof(kernels::block_q8_K);
    const size_t lm_act_bytes  = static_cast<size_t>(kernels::kMaxDecodeBatch) * kernels::kHiddenDim * sizeof(__half);
    const size_t lm_tile_bytes = kLmWeightTileHalfs * sizeof(__half);
    const size_t logits_bytes  = static_cast<size_t>(kernels::kMaxDecodeBatch) * header_.vocab_size * sizeof(float);
    const size_t verify_cnt    = static_cast<size_t>(kernels::kMaxDecodeBatch) * kVerifyTopK;
    const size_t tmask_bytes   = static_cast<size_t>(kernels::kMaxPrefillBatch) * kernels::kTreeMaskWords * sizeof(uint64_t);

    if (cudaHostAlloc(&h_hidden_stage_, hidden_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_hidden_, hidden_bytes) != cudaSuccess ||
        cudaMalloc(&d_final_norm_out_, norm_bytes) != cudaSuccess ||
        cudaMalloc(&d_final_q8_, q8_bytes) != cudaSuccess ||
        cudaMalloc(&d_lm_act_fp16_, lm_act_bytes) != cudaSuccess ||
        cudaMalloc(&d_lm_w_tile_, lm_tile_bytes) != cudaSuccess ||
        cudaMalloc(&d_logits_, logits_bytes) != cudaSuccess ||
        cudaMalloc(&d_verify_ids_, verify_cnt * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_verify_vals_, verify_cnt * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_tree_pos_ids_, static_cast<size_t>(kernels::kMaxPrefillBatch) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_tree_mask_, tmask_bytes) != cudaSuccess ||
        cudaMalloc(&d_accepted_nodes_, static_cast<size_t>(kernels::kMaxPrefillBatch) * sizeof(int32_t)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_hidden_ready_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_layers_done_, cudaEventDisableTiming) != cudaSuccess ||
        cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
        shutdown(); return false;
    }
    cublasSetMathMode(cublas_handle_, CUBLAS_DEFAULT_MATH);

    h_verify_ids_.resize(verify_cnt);
    h_verify_vals_.resize(verify_cnt);
    // Khong cap phat h_logits_buf_ (~115 MiB) cho den khi temperature > 0.0f!
    h_logits_buf_.clear();
    reset_kv_cache();
    initialized_ = true;
    return true;
}

void VortexRuntime::shutdown() {
    initialized_ = false;
    pipeline_.shutdown();
    executor_.free_workspace();
    streamer_.close();

    if (cublas_handle_) { cublasDestroy(cublas_handle_); cublas_handle_ = nullptr; }
    if (ev_layers_done_) { cudaEventDestroy(ev_layers_done_); ev_layers_done_ = nullptr; }
    if (ev_hidden_ready_) { cudaEventDestroy(ev_hidden_ready_); ev_hidden_ready_ = nullptr; }
    if (aux_stream_) { cudaStreamDestroy(aux_stream_); aux_stream_ = nullptr; }
    if (d_accepted_nodes_) { cudaFree(d_accepted_nodes_); d_accepted_nodes_ = nullptr; }
    if (d_tree_mask_) { cudaFree(d_tree_mask_); d_tree_mask_ = nullptr; }
    if (d_tree_pos_ids_) { cudaFree(d_tree_pos_ids_); d_tree_pos_ids_ = nullptr; }
    if (d_verify_vals_) { cudaFree(d_verify_vals_); d_verify_vals_ = nullptr; }
    if (d_verify_ids_) { cudaFree(d_verify_ids_); d_verify_ids_ = nullptr; }
    if (d_logits_) { cudaFree(d_logits_); d_logits_ = nullptr; }
    if (d_lm_w_tile_) { cudaFree(d_lm_w_tile_); d_lm_w_tile_ = nullptr; }
    if (d_lm_act_fp16_) { cudaFree(d_lm_act_fp16_); d_lm_act_fp16_ = nullptr; }
    if (d_final_q8_) { cudaFree(d_final_q8_); d_final_q8_ = nullptr; }
    if (d_final_norm_out_) { cudaFree(d_final_norm_out_); d_final_norm_out_ = nullptr; }
    if (d_hidden_) { cudaFree(d_hidden_); d_hidden_ = nullptr; }
    if (h_hidden_stage_) { cudaFreeHost(h_hidden_stage_); h_hidden_stage_ = nullptr; }

    if (kv_cache_.k_cache) { cudaFree(kv_cache_.k_cache); kv_cache_.k_cache = nullptr; }
    if (kv_cache_.v_cache) { cudaFree(kv_cache_.v_cache); kv_cache_.v_cache = nullptr; }
    if (kv_cache_.k_scales) { cudaFree(kv_cache_.k_scales); kv_cache_.k_scales = nullptr; }
    if (kv_cache_.v_scales) { cudaFree(kv_cache_.v_scales); kv_cache_.v_scales = nullptr; }
    kv_cache_.max_seq_len = 0; kv_vram_bytes_ = 0;

    if (d_lm_head_) { cudaFree(d_lm_head_); d_lm_head_ = nullptr; }
    if (d_output_norm_) { cudaFree(d_output_norm_); d_output_norm_ = nullptr; }
    static_vram_bytes_ = 0;

    h_tok_embeddings_.clear(); h_tok_embeddings_.shrink_to_fit();
    h_logits_buf_.clear(); h_logits_buf_.shrink_to_fit();
    h_verify_ids_.clear(); h_verify_vals_.clear();
    kv_tokens_.clear();
    persistent_ngram_history_.clear();
    past_len_ = 0;
}

void VortexRuntime::reset_kv_cache() {
    past_len_ = 0;
    kv_tokens_.clear();
    if (!kv_cache_.k_cache) return;
    const size_t kv_bytes = static_cast<size_t>(header_.num_layers) * cfg_.max_seq_len * kernels::kNumKvHeads * kernels::kHeadDim * sizeof(__nv_fp8_e4m3);
    const size_t sc_bytes = static_cast<size_t>(header_.num_layers) * cfg_.max_seq_len * kernels::kNumKvHeads * sizeof(__half);
    cudaMemset(kv_cache_.k_cache, 0, kv_bytes);
    cudaMemset(kv_cache_.v_cache, 0, kv_bytes);
    cudaMemset(kv_cache_.k_scales, 0, sc_bytes);
    cudaMemset(kv_cache_.v_scales, 0, sc_bytes);
}

void VortexRuntime::record_persistent_ngram(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    persistent_ngram_history_.insert(persistent_ngram_history_.end(), tokens.begin(), tokens.end());
    if (persistent_ngram_history_.size() > kMaxPersistentNgramTok) {
        const size_t drop = persistent_ngram_history_.size() - kMaxPersistentNgramTok;
        persistent_ngram_history_.erase(persistent_ngram_history_.begin(),
                                        persistent_ngram_history_.begin() + static_cast<ptrdiff_t>(drop));
    }
}

void VortexRuntime::embedding_lookup_native_cpu(const int32_t* token_ids, int batch_tokens, float* h_out) const {
    for (int b = 0; b < batch_tokens; ++b) {
        int32_t tok = token_ids[b];
        if (tok < 0 || static_cast<uint32_t>(tok) >= header_.vocab_size) tok = 0;
        const uint8_t* row = h_tok_embeddings_.data() + static_cast<size_t>(tok) * tok_emb_row_bytes_;
        dequant_row_native_host(header_.tok_emb_type, row, h_out + static_cast<size_t>(b) * kernels::kHiddenDim, kernels::kHiddenDim);
    }
}

bool VortexRuntime::run_lm_head_gpu_internal(
    int      batch_tokens,
    float*   h_logits_out,
    int32_t* h_top8_ids_out,
    float*   h_top8_vals_out
) {
    if (batch_tokens <= 0 || batch_tokens > kernels::kMaxDecodeBatch) return false;
    const int nb_hidden  = kernels::kHiddenDim / kernels::QK_K;
    const int vocab_size = static_cast<int>(header_.vocab_size);

    if (cudaStreamWaitEvent(aux_stream_, ev_layers_done_, 0) != cudaSuccess) return false;

    const bool use_tc = (batch_tokens >= kLmHeadTcThreshold) || is_iq_quant_type_host(header_.lm_head_type);

    if (use_tc) {
        if (cublasSetStream(cublas_handle_, aux_stream_) != CUBLAS_STATUS_SUCCESS) return false;

        detail::final_rmsnorm_f32_to_fp16_kernel<<<batch_tokens, 256, 0, aux_stream_>>>(
            d_hidden_, d_output_norm_, d_lm_act_fp16_, kernels::kHiddenDim, kernels::kRmsEps);

        const size_t lm_row_bytes = kernels::ggml_type_row_bytes(header_.lm_head_type, kernels::kHiddenDim);
        if (lm_row_bytes == 0ULL) return false;

        int max_tile_rows = static_cast<int>(kLmWeightTileHalfs / static_cast<size_t>(kernels::kHiddenDim));
        max_tile_rows = (max_tile_rows >= 64) ? (max_tile_rows & ~63) : std::max(1, max_tile_rows);

        const float alpha = 1.0f;
        const float beta  = 0.0f;

        for (int row_start = 0; row_start < vocab_size; row_start += max_tile_rows) {
            const int tile_rows = std::min(max_tile_rows, vocab_size - row_start);
            const uint8_t* w_tile_src = static_cast<const uint8_t*>(d_lm_head_) + static_cast<size_t>(row_start) * lm_row_bytes;

            if (!kernels::launch_dequant_kquant_to_fp16(
                    static_cast<uint8_t>(header_.lm_head_type),
                    w_tile_src, d_lm_w_tile_, tile_rows, nb_hidden, aux_stream_)) {
                return false;
            }

            const cublasStatus_t st = cublasGemmEx(
                cublas_handle_,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tile_rows,
                batch_tokens,
                kernels::kHiddenDim,
                &alpha,
                d_lm_w_tile_,
                CUDA_R_16F,
                kernels::kHiddenDim,
                d_lm_act_fp16_,
                CUDA_R_16F,
                kernels::kHiddenDim,
                &beta,
                d_logits_ + row_start,
                CUDA_R_32F,
                vocab_size,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return false;
        }
    } else {
        for (int t0 = 0; t0 < batch_tokens; t0 += kernels::kMaxBatchTokens) {
            const int cur_b = std::min(kernels::kMaxBatchTokens, batch_tokens - t0);
            const float* d_h_tile = d_hidden_ + static_cast<size_t>(t0) * kernels::kHiddenDim;
            float* d_log_tile     = d_logits_ + static_cast<size_t>(t0) * vocab_size;

            detail::final_rmsnorm_f32_kernel<<<cur_b, 256, 0, aux_stream_>>>(
                d_h_tile, d_output_norm_, d_final_norm_out_, kernels::kHiddenDim, kernels::kRmsEps);

            detail::quantize_f32_to_q8_K_kernel<<<cur_b * nb_hidden, 256, 0, aux_stream_>>>(
                d_final_norm_out_, d_final_q8_);

            if (!kernels::launch_kquant_gemm(
                    static_cast<uint8_t>(header_.lm_head_type),
                    d_lm_head_, d_final_q8_, d_log_tile, vocab_size, nb_hidden, cur_b, false, aux_stream_)) {
                return false;
            }
        }
    }

    if (h_top8_ids_out != nullptr && h_top8_vals_out != nullptr) {
        // Duong Fast GPU Top-8: chi copy <= 14.3 KiB D2H thay vi 115 MiB logits!
        detail::logits_top8_verify_kernel<<<batch_tokens, 256, 0, aux_stream_>>>(
            d_logits_, vocab_size, d_verify_ids_, d_verify_vals_);
        const size_t cnt = static_cast<size_t>(batch_tokens) * kVerifyTopK;
        if (cudaMemcpyAsync(h_top8_ids_out,  d_verify_ids_,  cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream_) != cudaSuccess ||
            cudaMemcpyAsync(h_top8_vals_out, d_verify_vals_, cnt * sizeof(float),   cudaMemcpyDeviceToHost, aux_stream_) != cudaSuccess) {
            return false;
        }
    } else if (h_logits_out != nullptr) {
        const size_t logits_bytes = static_cast<size_t>(batch_tokens) * vocab_size * sizeof(float);
        if (cudaMemcpyAsync(h_logits_out, d_logits_, logits_bytes, cudaMemcpyDeviceToHost, aux_stream_) != cudaSuccess) {
            return false;
        }
    }

    return cudaStreamSynchronize(aux_stream_) == cudaSuccess;
}

bool VortexRuntime::compact_kv_cache_gpu(int base_past_len, const std::vector<int32_t>& accepted_nodes) {
    const int n = static_cast<int>(accepted_nodes.size());
    if (n <= 1) return true;
    if (cudaMemcpyAsync(d_accepted_nodes_, accepted_nodes.data(), static_cast<size_t>(n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess) {
        return false;
    }
    if (!kernels::compact_fp8_kv_cache(kv_cache_, static_cast<int>(header_.num_layers),
                                       base_past_len, d_accepted_nodes_, n, aux_stream_)) {
        return false;
    }
    return cudaStreamSynchronize(aux_stream_) == cudaSuccess;
}

bool VortexRuntime::forward_batch(
    const int32_t* token_ids,
    int            batch_tokens,
    int            past_len,
    bool           compute_logits,
    float*         h_logits_out,
    uint32_t       prefetch_next
) {
    if (!initialized_ || batch_tokens <= 0 || batch_tokens > cfg_.max_batch_tokens) return false;
    if (past_len < 0 || (past_len + batch_tokens) > cfg_.max_seq_len) return false;

    embedding_lookup_native_cpu(token_ids, batch_tokens, h_hidden_stage_);
    const size_t hidden_bytes = static_cast<size_t>(batch_tokens) * kernels::kHiddenDim * sizeof(float);
    if (cudaMemcpyAsync(d_hidden_, h_hidden_stage_, hidden_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaEventRecord(ev_hidden_ready_, aux_stream_) != cudaSuccess) return false;

    bool layer_ok = true;
    const uint32_t last_layer_idx = header_.num_layers - 1U;

    const bool pass_ok = pipeline_.run_pass(
        [&](void* d_layer_ptr, uint32_t layer_idx, size_t, uint64_t, cudaStream_t compute_stream) {
            if (!layer_ok) return;
            if (layer_idx == 0U && cudaStreamWaitEvent(compute_stream, ev_hidden_ready_, 0) != cudaSuccess) {
                layer_ok = false; return;
            }
            const auto& e = header_.layers[layer_idx];
            kernels::LayerLayoutDesc ld{};
            ld.off_attn_norm = e.off_attn_norm; ld.off_ffn_norm = e.off_ffn_norm;
            ld.off_wq = e.off_wq; ld.off_wk = e.off_wk; ld.off_wv = e.off_wv; ld.off_wo = e.off_wo;
            ld.off_wgate = e.off_wgate; ld.off_wup = e.off_wup; ld.off_wdown = e.off_wdown;
            ld.type_wq = e.type_wq; ld.type_wk = e.type_wk; ld.type_wv = e.type_wv; ld.type_wo = e.type_wo;
            ld.type_wgate = e.type_wgate; ld.type_wup = e.type_wup; ld.type_wdown = e.type_wdown;

            if (!executor_.forward_layer_dynamic(d_layer_ptr, ld, d_hidden_, kv_cache_,
                                                 static_cast<int>(layer_idx), past_len, batch_tokens, compute_stream, nullptr)) {
                layer_ok = false; return;
            }
            if (layer_idx == last_layer_idx && cudaEventRecord(ev_layers_done_, compute_stream) != cudaSuccess) {
                layer_ok = false;
            }
        },
        prefetch_next
    );

    if (!pass_ok || !layer_ok) return false;
    if (compute_logits) {
        if (!h_logits_out || !run_lm_head_gpu_internal(batch_tokens, h_logits_out, nullptr, nullptr)) return false;
    } else {
        if (cudaEventSynchronize(ev_layers_done_) != cudaSuccess) return false;
    }
    return true;
}

bool VortexRuntime::forward_batch_top8(
    const int32_t* token_ids,
    int            batch_tokens,
    int            past_len,
    int32_t*       h_top8_ids_out,
    float*         h_top8_vals_out,
    uint32_t       prefetch_next
) {
    if (!initialized_ || batch_tokens <= 0 || batch_tokens > kernels::kMaxDecodeBatch) return false;
    if (past_len < 0 || (past_len + batch_tokens) > cfg_.max_seq_len) return false;

    embedding_lookup_native_cpu(token_ids, batch_tokens, h_hidden_stage_);
    const size_t hidden_bytes = static_cast<size_t>(batch_tokens) * kernels::kHiddenDim * sizeof(float);
    if (cudaMemcpyAsync(d_hidden_, h_hidden_stage_, hidden_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaEventRecord(ev_hidden_ready_, aux_stream_) != cudaSuccess) return false;

    bool layer_ok = true;
    const uint32_t last_layer_idx = header_.num_layers - 1U;

    const bool pass_ok = pipeline_.run_pass(
        [&](void* d_layer_ptr, uint32_t layer_idx, size_t, uint64_t, cudaStream_t compute_stream) {
            if (!layer_ok) return;
            if (layer_idx == 0U && cudaStreamWaitEvent(compute_stream, ev_hidden_ready_, 0) != cudaSuccess) {
                layer_ok = false; return;
            }
            const auto& e = header_.layers[layer_idx];
            kernels::LayerLayoutDesc ld{};
            ld.off_attn_norm = e.off_attn_norm; ld.off_ffn_norm = e.off_ffn_norm;
            ld.off_wq = e.off_wq; ld.off_wk = e.off_wk; ld.off_wv = e.off_wv; ld.off_wo = e.off_wo;
            ld.off_wgate = e.off_wgate; ld.off_wup = e.off_wup; ld.off_wdown = e.off_wdown;
            ld.type_wq = e.type_wq; ld.type_wk = e.type_wk; ld.type_wv = e.type_wv; ld.type_wo = e.type_wo;
            ld.type_wgate = e.type_wgate; ld.type_wup = e.type_wup; ld.type_wdown = e.type_wdown;

            if (!executor_.forward_layer_dynamic(d_layer_ptr, ld, d_hidden_, kv_cache_,
                                                 static_cast<int>(layer_idx), past_len, batch_tokens, compute_stream, nullptr)) {
                layer_ok = false; return;
            }
            if (layer_idx == last_layer_idx && cudaEventRecord(ev_layers_done_, compute_stream) != cudaSuccess) {
                layer_ok = false;
            }
        },
        prefetch_next
    );

    if (!pass_ok || !layer_ok) return false;
    return run_lm_head_gpu_internal(batch_tokens, nullptr, h_top8_ids_out, h_top8_vals_out);
}

bool VortexRuntime::forward_batch_tree(
    const int32_t*  token_ids,
    const int32_t*  h_pos_ids,
    const uint64_t* h_tree_mask,
    int             num_nodes,
    int             base_past_len,
    float*          h_logits_out,
    uint32_t        prefetch_next
) {
    if (!initialized_ || num_nodes <= 0 || num_nodes > kernels::kMaxDecodeBatch || !h_logits_out) return false;
    if (base_past_len < 0 || (base_past_len + num_nodes) > cfg_.max_seq_len) return false;

    embedding_lookup_native_cpu(token_ids, num_nodes, h_hidden_stage_);
    const size_t hidden_bytes = static_cast<size_t>(num_nodes) * kernels::kHiddenDim * sizeof(float);
    const size_t mask_bytes   = static_cast<size_t>(num_nodes) * kernels::kTreeMaskWords * sizeof(uint64_t);

    if (cudaMemcpyAsync(d_hidden_, h_hidden_stage_, hidden_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_tree_pos_ids_, h_pos_ids, static_cast<size_t>(num_nodes) * sizeof(int32_t), cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_tree_mask_, h_tree_mask, mask_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaEventRecord(ev_hidden_ready_, aux_stream_) != cudaSuccess) {
        return false;
    }

    const kernels::TreeAttentionMeta tmeta{ d_tree_pos_ids_, d_tree_mask_ };
    bool layer_ok = true;
    const uint32_t last_layer_idx = header_.num_layers - 1U;

    const bool pass_ok = pipeline_.run_pass(
        [&](void* d_layer_ptr, uint32_t layer_idx, size_t, uint64_t, cudaStream_t compute_stream) {
            if (!layer_ok) return;
            if (layer_idx == 0U && cudaStreamWaitEvent(compute_stream, ev_hidden_ready_, 0) != cudaSuccess) {
                layer_ok = false; return;
            }
            const auto& e = header_.layers[layer_idx];
            kernels::LayerLayoutDesc ld{};
            ld.off_attn_norm = e.off_attn_norm; ld.off_ffn_norm = e.off_ffn_norm;
            ld.off_wq = e.off_wq; ld.off_wk = e.off_wk; ld.off_wv = e.off_wv; ld.off_wo = e.off_wo;
            ld.off_wgate = e.off_wgate; ld.off_wup = e.off_wup; ld.off_wdown = e.off_wdown;
            ld.type_wq = e.type_wq; ld.type_wk = e.type_wk; ld.type_wv = e.type_wv; ld.type_wo = e.type_wo;
            ld.type_wgate = e.type_wgate; ld.type_wup = e.type_wup; ld.type_wdown = e.type_wdown;

            if (!executor_.forward_layer_dynamic(d_layer_ptr, ld, d_hidden_, kv_cache_,
                                                 static_cast<int>(layer_idx), base_past_len, num_nodes, compute_stream, &tmeta)) {
                layer_ok = false; return;
            }
            if (layer_idx == last_layer_idx && cudaEventRecord(ev_layers_done_, compute_stream) != cudaSuccess) {
                layer_ok = false;
            }
        },
        prefetch_next
    );

    if (!pass_ok || !layer_ok) return false;
    return run_lm_head_gpu_internal(num_nodes, h_logits_out, nullptr, nullptr);
}

bool VortexRuntime::forward_batch_tree_top8(
    const int32_t*  token_ids,
    const int32_t*  h_pos_ids,
    const uint64_t* h_tree_mask,
    int             num_nodes,
    int             base_past_len,
    int32_t*        h_top8_ids_out,
    float*          h_top8_vals_out,
    uint32_t        prefetch_next
) {
    if (!initialized_ || num_nodes <= 0 || num_nodes > kernels::kMaxDecodeBatch) return false;
    if (base_past_len < 0 || (base_past_len + num_nodes) > cfg_.max_seq_len) return false;

    embedding_lookup_native_cpu(token_ids, num_nodes, h_hidden_stage_);
    const size_t hidden_bytes = static_cast<size_t>(num_nodes) * kernels::kHiddenDim * sizeof(float);
    const size_t mask_bytes   = static_cast<size_t>(num_nodes) * kernels::kTreeMaskWords * sizeof(uint64_t);

    if (cudaMemcpyAsync(d_hidden_, h_hidden_stage_, hidden_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_tree_pos_ids_, h_pos_ids, static_cast<size_t>(num_nodes) * sizeof(int32_t), cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_tree_mask_, h_tree_mask, mask_bytes, cudaMemcpyHostToDevice, aux_stream_) != cudaSuccess ||
        cudaEventRecord(ev_hidden_ready_, aux_stream_) != cudaSuccess) {
        return false;
    }

    const kernels::TreeAttentionMeta tmeta{ d_tree_pos_ids_, d_tree_mask_ };
    bool layer_ok = true;
    const uint32_t last_layer_idx = header_.num_layers - 1U;

    const bool pass_ok = pipeline_.run_pass(
        [&](void* d_layer_ptr, uint32_t layer_idx, size_t, uint64_t, cudaStream_t compute_stream) {
            if (!layer_ok) return;
            if (layer_idx == 0U && cudaStreamWaitEvent(compute_stream, ev_hidden_ready_, 0) != cudaSuccess) {
                layer_ok = false; return;
            }
            const auto& e = header_.layers[layer_idx];
            kernels::LayerLayoutDesc ld{};
            ld.off_attn_norm = e.off_attn_norm; ld.off_ffn_norm = e.off_ffn_norm;
            ld.off_wq = e.off_wq; ld.off_wk = e.off_wk; ld.off_wv = e.off_wv; ld.off_wo = e.off_wo;
            ld.off_wgate = e.off_wgate; ld.off_wup = e.off_wup; ld.off_wdown = e.off_wdown;
            ld.type_wq = e.type_wq; ld.type_wk = e.type_wk; ld.type_wv = e.type_wv; ld.type_wo = e.type_wo;
            ld.type_wgate = e.type_wgate; ld.type_wup = e.type_wup; ld.type_wdown = e.type_wdown;

            if (!executor_.forward_layer_dynamic(d_layer_ptr, ld, d_hidden_, kv_cache_,
                                                 static_cast<int>(layer_idx), base_past_len, num_nodes, compute_stream, &tmeta)) {
                layer_ok = false; return;
            }
            if (layer_idx == last_layer_idx && cudaEventRecord(ev_layers_done_, compute_stream) != cudaSuccess) {
                layer_ok = false;
            }
        },
        prefetch_next
    );

    if (!pass_ok || !layer_ok) return false;
    return run_lm_head_gpu_internal(num_nodes, nullptr, h_top8_ids_out, h_top8_vals_out);
}

bool VortexRuntime::generate(
    const std::vector<int32_t>& prompt_tokens,
    const GenerationConfig&     gen_cfg,
    IDraftModel*                draft,
    std::vector<int32_t>&       out_generated_tokens,
    GenerationStats*            out_stats,
    TokenStreamCallback         on_token
) {
    if (!initialized_ || prompt_tokens.empty() || gen_cfg.max_new_tokens <= 0) return false;
    out_generated_tokens.clear();
    out_generated_tokens.reserve(static_cast<size_t>(gen_cfg.max_new_tokens));
    streamer_.reset_stats();

    if (gen_cfg.temperature > 0.0f && h_logits_buf_.empty()) {
        h_logits_buf_.resize(static_cast<size_t>(kernels::kMaxDecodeBatch) * header_.vocab_size);
    }

    int keep_len = 0;
    if (gen_cfg.reset_kv) {
        reset_kv_cache();
        if (draft) draft->reset_kv();
    } else {
        const int max_lcp = std::min(static_cast<int>(kv_tokens_.size()),
                                     static_cast<int>(prompt_tokens.size()) - 1);
        while (keep_len < max_lcp &&
               kv_tokens_[static_cast<size_t>(keep_len)] == prompt_tokens[static_cast<size_t>(keep_len)]) {
            ++keep_len;
        }
        past_len_ = keep_len;
        kv_tokens_.resize(static_cast<size_t>(keep_len));
        if (draft) draft->rollback_kv(keep_len);
    }

    GenerationStats stats{};
    stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
    stats.reused_kv_tokens = keep_len;
    stats.ram_cached_layers = streamer_.get_num_ram_layers();

    std::mt19937_64 rng(gen_cfg.seed);
    std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);
    const int vocab_size = static_cast<int>(header_.vocab_size);
    const bool use_greedy_top8 = (gen_cfg.temperature <= 0.0f);
    const bool allow_relaxed   = use_greedy_top8 && (gen_cfg.accept_ratio > 0.0f) && (gen_cfg.accept_ratio < 0.9999f);
    const float min_logit_diff = allow_relaxed ? std::log(gen_cfg.accept_ratio) : 0.0f;

    auto emit_token = [&](int32_t tok) -> bool {
        out_generated_tokens.push_back(tok);
        if (gen_cfg.eos_token_id >= 0 && tok == gen_cfg.eos_token_id) return false;
        if (on_token && !on_token(tok)) return false;
        return true;
    };

    // PHA 1: CHUNKED PREFILL [keep_len .. P - 2] + Async Prefetch 3 layers cho pass Decode dau tien!
    const auto t_prefill_start = std::chrono::steady_clock::now();
    const int prefill_end = static_cast<int>(prompt_tokens.size()) - 1;
    int offset = keep_len;
    while (offset < prefill_end) {
        const int chunk = std::min(cfg_.max_batch_tokens, prefill_end - offset);
        if (!forward_batch(prompt_tokens.data() + offset, chunk, past_len_, false, nullptr, memory::VramRingPipeline::kNumVramSlots)) {
            return false;
        }
        kv_tokens_.insert(kv_tokens_.end(), prompt_tokens.begin() + offset, prompt_tokens.begin() + offset + chunk);
        past_len_ += chunk; offset += chunk; stats.target_passes += 1;
    }
    if (draft && prefill_end > keep_len) {
        draft->prefill(prompt_tokens.data() + keep_len, prefill_end - keep_len);
    }
    // Neu khong co chunk prefill nao (prompt dai 1 token hoac LCP trung 100%), bat prefetch san 3 layers
    if (prefill_end <= keep_len) {
        pipeline_.prefetch_layers(memory::VramRingPipeline::kNumVramSlots);
    }
    stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill_start).count();

    int32_t anchor_token = prompt_tokens.back();
    const auto t_decode_start = std::chrono::steady_clock::now();

    const bool use_tree   = gen_cfg.use_tree_spec && (draft != nullptr || gen_cfg.enable_ngram);
    const bool use_linear = !use_tree && (draft != nullptr) && (gen_cfg.speculative_k > 0);

    std::vector<int32_t> draft_tokens, batch_in;
    std::vector<float>   draft_probs, target_p, residual_p;

    std::vector<TreeNode> tree;
    std::vector<int32_t>  t_tokens, t_pos_ids, accepted_nodes, accepted_kv_seq;
    std::vector<uint64_t> t_mask;
    std::vector<std::vector<int32_t>> children;

    while (static_cast<int>(out_generated_tokens.size()) < gen_cfg.max_new_tokens && past_len_ < cfg_.max_seq_len) {
        const int remaining = gen_cfg.max_new_tokens - static_cast<int>(out_generated_tokens.size());
        const uint32_t next_pref = (remaining > 1) ? memory::VramRingPipeline::kNumVramSlots : 0U;

        // ====================================================================
        // CHE DO 1: TREE SPECULATIVE ENGINE (B <= 224, D <= 64, GPU Top-8 + Async Prefetch)
        // ====================================================================
        if (use_tree) {
            const int max_nodes = std::min({ gen_cfg.tree_max_nodes, kernels::kMaxTreeNodes, cfg_.max_seq_len - past_len_ });
            const int max_depth = std::min({ gen_cfg.tree_max_depth, kernels::kMaxTreeDepth, remaining - 1, max_nodes - 1 });

            tree.clear();
            tree.push_back(TreeNode{ anchor_token, -1, 0, 1.0f, false });

            if (max_depth > 0 && max_nodes > 1) {
                if (gen_cfg.enable_ngram) {
                    append_ngram_branch(kv_tokens_, persistent_ngram_history_, anchor_token,
                                        max_nodes, max_depth, gen_cfg.ngram_max_len, tree);
                }
                if (draft != nullptr) {
                    draft->propose_tree(tree, max_nodes, max_depth, gen_cfg.temperature);
                }
            }

            const int B = static_cast<int>(tree.size());
            const int L = past_len_;
            stats.total_tree_nodes += B;
            stats.total_drafted    += (B - 1);

            build_tree_pos_and_masks(tree, L, t_tokens, t_pos_ids, t_mask);

            if (use_greedy_top8) {
                if (!forward_batch_tree_top8(t_tokens.data(), t_pos_ids.data(), t_mask.data(), B, L,
                                             h_verify_ids_.data(), h_verify_vals_.data(), next_pref)) {
                    return false;
                }
            } else {
                if (!forward_batch_tree(t_tokens.data(), t_pos_ids.data(), t_mask.data(), B, L,
                                        h_logits_buf_.data(), next_pref)) {
                    return false;
                }
            }
            stats.target_passes += 1;
            stats.decode_passes += 1;

            children.assign(static_cast<size_t>(B), {});
            for (int i = 1; i < B; ++i) {
                const int p = tree[static_cast<size_t>(i)].parent;
                if (p >= 0 && p < i) {
                    children[static_cast<size_t>(p)].push_back(i);
                }
            }

            accepted_nodes.clear();
            accepted_kv_seq.clear();
            accepted_nodes.push_back(0);
            accepted_kv_seq.push_back(anchor_token);

            int curr = 0;
            int32_t next_anchor = -1;
            bool stop_gen = false;

            for (;;) {
                const auto& ch = children[static_cast<size_t>(curr)];
                int matched_child = -1;
                bool matched_relaxed = false;
                int32_t emitted_corr = 0;

                if (use_greedy_top8) {
                    const int32_t* top_ids  = h_verify_ids_.data()  + static_cast<size_t>(curr) * kVerifyTopK;
                    const float*   top_vals = h_verify_vals_.data() + static_cast<size_t>(curr) * kVerifyTopK;
                    const int32_t  target_best = top_ids[0];
                    const float    best_logit  = top_vals[0];
                    emitted_corr = target_best;

                    // 1. Uu tien khop tuyet doi Top-1 (Lossless 100%)
                    for (int cid : ch) {
                        if (tree[static_cast<size_t>(cid)].token_id == target_best) {
                            matched_child = cid;
                            break;
                        }
                    }

                    // 2. Near-Optimal Acceptance (--accept-ratio < 1.0):
                    //    Chap nhan con co logit cao nhat trong Top-8 thoa P_70B(d) >= ratio * P_70B(best)
                    //    (Khong bao gio relax-accept EOS de tranh cat cut cau tra loi!)
                    if (matched_child < 0 && allow_relaxed && !ch.empty()) {
                        float best_cand_logit = -1e38f;
                        for (int cid : ch) {
                            const int32_t ctok = tree[static_cast<size_t>(cid)].token_id;
                            if (gen_cfg.eos_token_id >= 0 && ctok == gen_cfg.eos_token_id) {
                                continue;
                            }
                            for (int k = 1; k < kVerifyTopK; ++k) {
                                if (top_ids[k] == ctok) {
                                    if ((top_vals[k] - best_logit) >= min_logit_diff && top_vals[k] > best_cand_logit) {
                                        best_cand_logit = top_vals[k];
                                        matched_child   = cid;
                                        matched_relaxed = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    const float* logits_c = h_logits_buf_.data() + static_cast<size_t>(curr) * vocab_size;
                    softmax_logits(logits_c, vocab_size, gen_cfg.temperature, target_p);
                    if (!ch.empty()) {
                        double sum_a = 0.0;
                        std::vector<float> child_a(ch.size(), 0.0f);
                        for (size_t ci = 0; ci < ch.size(); ++ci) {
                            const auto& nd = tree[static_cast<size_t>(ch[ci])];
                            const float a = std::min(target_p[static_cast<size_t>(nd.token_id)], std::max(0.0f, nd.prob));
                            child_a[ci] = a;
                            sum_a += static_cast<double>(a);
                        }
                        const float u = uniform01(rng);
                        if (static_cast<double>(u) < sum_a) {
                            double cdf = 0.0;
                            for (size_t ci = 0; ci < ch.size(); ++ci) {
                                cdf += static_cast<double>(child_a[ci]);
                                if (static_cast<double>(u) <= cdf || ci + 1 == ch.size()) {
                                    matched_child = ch[ci];
                                    break;
                                }
                            }
                        } else {
                            residual_p = target_p;
                            for (size_t ci = 0; ci < ch.size(); ++ci) {
                                const int32_t tok = tree[static_cast<size_t>(ch[ci])].token_id;
                                residual_p[static_cast<size_t>(tok)] = std::max(0.0f, residual_p[static_cast<size_t>(tok)] - child_a[ci]);
                            }
                            double r_sum = 0.0;
                            for (float rv : residual_p) r_sum += static_cast<double>(rv);
                            if (r_sum > 1e-12) {
                                const float inv_r = static_cast<float>(1.0 / r_sum);
                                for (float& rv : residual_p) rv *= inv_r;
                                emitted_corr = sample_from_probs(residual_p, rng);
                            } else {
                                emitted_corr = sample_from_probs(target_p, rng);
                            }
                        }
                    } else {
                        emitted_corr = sample_from_probs(target_p, rng);
                    }
                }

                if (matched_child >= 0) {
                    const auto& nd = tree[static_cast<size_t>(matched_child)];
                    accepted_nodes.push_back(matched_child);
                    accepted_kv_seq.push_back(nd.token_id);
                    stats.total_accepted += 1;
                    if (matched_relaxed) stats.relaxed_accepted += 1;
                    if (nd.from_ngram)   stats.ngram_accepted   += 1;

                    curr = matched_child;
                    next_anchor = nd.token_id;
                    if (!emit_token(nd.token_id)) {
                        stop_gen = true;
                        break;
                    }
                    if (static_cast<int>(out_generated_tokens.size()) >= gen_cfg.max_new_tokens) {
                        stop_gen = true;
                        break;
                    }
                } else {
                    next_anchor = emitted_corr;
                    if (!emit_token(emitted_corr)) {
                        stop_gen = true;
                    }
                    break;
                }
            }

            if (!compact_kv_cache_gpu(L, accepted_nodes)) {
                return false;
            }
            const int m_plus_1 = static_cast<int>(accepted_nodes.size());
            kv_tokens_.insert(kv_tokens_.end(), accepted_kv_seq.begin(), accepted_kv_seq.end());
            past_len_ = L + m_plus_1;

            if (draft != nullptr) {
                draft->rollback_kv(L);
                draft->prefill(accepted_kv_seq.data(), m_plus_1);
            }

            anchor_token = next_anchor;
            if (stop_gen) break;
            continue;
        }

        // ====================================================================
        // CHE DO 2: AUTOREGRESSIVE B = 1
        // ====================================================================
        if (!use_linear) {
            int32_t next_tok = 0;
            if (use_greedy_top8) {
                if (!forward_batch_top8(&anchor_token, 1, past_len_, h_verify_ids_.data(), h_verify_vals_.data(), next_pref)) {
                    return false;
                }
                next_tok = h_verify_ids_[0];
            } else {
                if (!forward_batch(&anchor_token, 1, past_len_, true, h_logits_buf_.data(), next_pref)) {
                    return false;
                }
                softmax_logits(h_logits_buf_.data(), vocab_size, gen_cfg.temperature, target_p);
                next_tok = sample_from_probs(target_p, rng);
            }
            kv_tokens_.push_back(anchor_token);
            past_len_ += 1; stats.target_passes += 1; stats.decode_passes += 1;
            anchor_token = next_tok;
            if (!emit_token(next_tok)) break;
            continue;
        }

        // ====================================================================
        // CHE DO 3: LINEAR SPECULATIVE DECODING
        // ====================================================================
        const int max_k = std::min(gen_cfg.speculative_k, kernels::kMaxDecodeBatch - 1);
        const int cur_k = std::min(max_k, std::max(0, std::min(remaining - 1, cfg_.max_seq_len - past_len_ - 1)));
        if (cur_k == 0) {
            int32_t next_tok = 0;
            if (use_greedy_top8) {
                if (!forward_batch_top8(&anchor_token, 1, past_len_, h_verify_ids_.data(), h_verify_vals_.data(), 0U)) return false;
                next_tok = h_verify_ids_[0];
            } else {
                if (!forward_batch(&anchor_token, 1, past_len_, true, h_logits_buf_.data(), 0U)) return false;
                softmax_logits(h_logits_buf_.data(), vocab_size, gen_cfg.temperature, target_p);
                next_tok = sample_from_probs(target_p, rng);
            }
            kv_tokens_.push_back(anchor_token);
            past_len_ += 1; draft->accept_last_draft_token(anchor_token);
            stats.target_passes += 1; stats.decode_passes += 1;
            anchor_token = next_tok; emit_token(next_tok); break;
        }

        draft_tokens.clear(); draft_probs.clear();
        draft->propose(anchor_token, cur_k, draft_tokens, draft_probs);
        if (static_cast<int>(draft_tokens.size()) != cur_k) return false;
        stats.total_drafted += cur_k;

        batch_in.resize(static_cast<size_t>(cur_k + 1));
        batch_in[0] = anchor_token;
        for (int i = 0; i < cur_k; ++i) batch_in[static_cast<size_t>(i + 1)] = draft_tokens[static_cast<size_t>(i)];

        const int L = past_len_;
        if (use_greedy_top8) {
            if (!forward_batch_top8(batch_in.data(), cur_k + 1, L, h_verify_ids_.data(), h_verify_vals_.data(), next_pref)) return false;
        } else {
            if (!forward_batch(batch_in.data(), cur_k + 1, L, true, h_logits_buf_.data(), next_pref)) return false;
        }
        stats.target_passes += 1; stats.decode_passes += 1;

        int accepted = 0; int32_t next_anchor = -1; bool stop_gen = false;
        for (int i = 0; i < cur_k; ++i) {
            const int32_t d_tok = draft_tokens[static_cast<size_t>(i)];
            bool is_accepted = false; int32_t corr_tok = 0;
            if (use_greedy_top8) {
                const int32_t* top_ids  = h_verify_ids_.data()  + static_cast<size_t>(i) * kVerifyTopK;
                const float*   top_vals = h_verify_vals_.data() + static_cast<size_t>(i) * kVerifyTopK;
                if (top_ids[0] == d_tok) {
                    is_accepted = true;
                } else {
                    if (allow_relaxed && !(gen_cfg.eos_token_id >= 0 && d_tok == gen_cfg.eos_token_id)) {
                        for (int k = 1; k < kVerifyTopK; ++k) {
                            if (top_ids[k] == d_tok && (top_vals[k] - top_vals[0]) >= min_logit_diff) {
                                is_accepted = true;
                                stats.relaxed_accepted += 1;
                                break;
                            }
                        }
                    }
                    corr_tok = top_ids[0];
                }
            } else {
                const float* logits_i = h_logits_buf_.data() + static_cast<size_t>(i) * vocab_size;
                softmax_logits(logits_i, vocab_size, gen_cfg.temperature, target_p);
                const float* q_i = (draft_probs.size() >= static_cast<size_t>(cur_k) * vocab_size) ? (draft_probs.data() + static_cast<size_t>(i) * vocab_size) : nullptr;
                const float p_val = target_p[static_cast<size_t>(d_tok)];
                const float q_val = q_i ? std::max(q_i[static_cast<size_t>(d_tok)], 1e-12f) : 1.0f;
                if (uniform01(rng) < std::min(1.0f, p_val / q_val)) is_accepted = true;
                else if (q_i) {
                    residual_p.resize(static_cast<size_t>(vocab_size));
                    double r_sum = 0.0;
                    for (int v = 0; v < vocab_size; ++v) {
                        const float diff = std::max(0.0f, target_p[static_cast<size_t>(v)] - q_i[static_cast<size_t>(v)]);
                        residual_p[static_cast<size_t>(v)] = diff;
                        r_sum += static_cast<double>(diff);
                    }
                    if (r_sum > 0.0) {
                        const float inv_r = static_cast<float>(1.0 / r_sum);
                        for (int v = 0; v < vocab_size; ++v) residual_p[static_cast<size_t>(v)] *= inv_r;
                        corr_tok = sample_from_probs(residual_p, rng);
                    } else corr_tok = sample_from_probs(target_p, rng);
                } else corr_tok = sample_from_probs(target_p, rng);
            }
            if (is_accepted) {
                ++accepted; next_anchor = d_tok;
                if (!emit_token(d_tok)) { stop_gen = true; break; }
            } else {
                next_anchor = corr_tok;
                if (!emit_token(corr_tok)) stop_gen = true;
                break;
            }
        }
        if (!stop_gen && accepted == cur_k) {
            int32_t bonus = 0;
            if (use_greedy_top8) {
                bonus = h_verify_ids_[static_cast<size_t>(cur_k) * kVerifyTopK];
            } else {
                const float* lb = h_logits_buf_.data() + static_cast<size_t>(cur_k) * vocab_size;
                softmax_logits(lb, vocab_size, gen_cfg.temperature, target_p);
                bonus = sample_from_probs(target_p, rng);
            }
            next_anchor = bonus;
            if (!emit_token(bonus)) stop_gen = true;
        }
        const int new_past_len = L + accepted + 1;
        kv_tokens_.insert(kv_tokens_.end(), batch_in.begin(), batch_in.begin() + static_cast<ptrdiff_t>(accepted + 1));
        past_len_ = new_past_len; stats.total_accepted += accepted;
        if (accepted < cur_k) draft->rollback_kv(new_past_len);
        else draft->accept_last_draft_token(draft_tokens[static_cast<size_t>(cur_k - 1)]);
        anchor_token = next_anchor;
        if (stop_gen) break;
    }

    if (gen_cfg.enable_ngram) {
        if (keep_len < static_cast<int>(prompt_tokens.size())) {
            std::vector<int32_t> new_prompt_slice(prompt_tokens.begin() + keep_len, prompt_tokens.end());
            record_persistent_ngram(new_prompt_slice);
        }
        record_persistent_ngram(out_generated_tokens);
    }

    stats.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode_start).count();
    stats.generated_tokens = static_cast<int>(out_generated_tokens.size());
    stats.final_past_len = past_len_;
    stats.ram_layer_hits = streamer_.get_ram_hits();
    stats.nvme_layer_reads = streamer_.get_nvme_reads();
    if (stats.decode_ms > 0.0) stats.tokens_per_sec = static_cast<double>(stats.generated_tokens) / (stats.decode_ms / 1000.0);
    if (out_stats) *out_stats = stats;
    return true;
}

} // namespace vortex::runtime