#include "kernels/layer_executor.hpp"
#include "kernels/gguf_iq_grids.cuh"
#include "kernels/fused_iq2_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace vortex::kernels {

namespace {

inline constexpr size_t align_up_256(size_t bytes) {
    return (bytes + 255ULL) & ~255ULL;
}

inline constexpr bool is_iq_quant_type(uint8_t qtype) {
    return qtype == kQuantIQ2_XXS || qtype == kQuantIQ2_XS  || qtype == kQuantIQ3_XXS
        || qtype == kQuantIQ1_S   || qtype == kQuantIQ4_NL  || qtype == kQuantIQ3_S
        || qtype == kQuantIQ2_S   || qtype == kQuantIQ4_XS  || qtype == kQuantIQ1_M;
}

inline size_t superblock_bytes_for_type(uint8_t quant_type) {
    return ggml_type_row_bytes(quant_type, QK_K);
}

inline size_t kquant_row_bytes(uint8_t quant_type, int num_k_blocks) {
    return ggml_type_row_bytes(quant_type, num_k_blocks * QK_K);
}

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

// Doc 16-bit & 32-bit tu dia chi can le 2-byte (moi struct block_iq* deu chan byte)
// Dung truc tiep LDG.E.U32 khi 4-byte aligned, va LDG.E.U16 + __byte_perm khi 2-byte aligned (0 out-of-bounds)
__device__ __forceinline__ uint16_t load_u16_aligned2(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t load_u32_aligned2_perm(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 3ULL) == 0ULL) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return __byte_perm(static_cast<uint32_t>(__ldg(p16)),
                       static_cast<uint32_t>(__ldg(p16 + 1)),
                       0x5410U);
}

__device__ __forceinline__ float load_half_aligned2(const uint8_t* p) {
    return __half2float(__ushort_as_half(load_u16_aligned2(p)));
}

__device__ __forceinline__ float load_half_unaligned(const __half* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    const uint16_t raw = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ __half float_to_half_clamped(float v) {
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// Giai nen 1 phan tu (tid = 0..255) cua 1 super-block IQ-Quant (toi uu aligned load + __byte_perm)
__device__ __forceinline__ float dequant_iq_elem(
    uint8_t                qtype,
    const uint8_t*         blk_ptr,
    int                    tid,
    const IqGridTablePtrs& grids
) {
    constexpr float kIq1Delta = 0.125f;

    switch (qtype) {
        case kQuantIQ1_M: {
            const uint32_t sc01 = load_u32_aligned2_perm(blk_ptr + 48);
            const uint32_t sc23 = load_u32_aligned2_perm(blk_ptr + 52);
            const uint16_t sc0  = static_cast<uint16_t>(sc01 & 0xFFFFU);
            const uint16_t sc1  = static_cast<uint16_t>(sc01 >> 16);
            const uint16_t sc2  = static_cast<uint16_t>(sc23 & 0xFFFFU);
            const uint16_t sc3  = static_cast<uint16_t>(sc23 >> 16);
            const uint16_t d_bits = static_cast<uint16_t>(
                (sc0 >> 12) | ((sc1 >> 8) & 0x00F0U) | ((sc2 >> 4) & 0x0F00U) | (sc3 & 0xF000U));
            const float d = __half2float(__ushort_as_half(d_bits));

            const int ib64  = tid >> 6;
            const int sub16 = (tid >> 4) & 3;
            const uint16_t sc_cur = (ib64 == 0) ? sc0 : ((ib64 == 1) ? sc1 : ((ib64 == 2) ? sc2 : sc3));
            const float dl = d * static_cast<float>(2U * ((sc_cur >> (3 * sub16)) & 7U) + 1U);

            const int g = tid >> 3;
            const int j = tid & 7;
            const uint8_t qh_b = blk_ptr[32 + (g >> 1)];
            const uint8_t nib  = (g & 1) ? static_cast<uint8_t>(qh_b >> 4) : static_cast<uint8_t>(qh_b & 0x0FU);
            const float delta  = (nib & 8U) ? -kIq1Delta : kIq1Delta;
            const uint32_t gidx = static_cast<uint32_t>(blk_ptr[g]) | ((static_cast<uint32_t>(nib) & 7U) << 8);
            const uint64_t g64  = __ldg(&grids.iq1s_grid[gidx]);
            const int8_t gv     = static_cast<int8_t>((g64 >> (j * 8)) & 0xFFU);
            return dl * (static_cast<float>(gv) + delta);
        }
        case kQuantIQ1_S: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int l  = (tid >> 3) & 3;
            const int j  = tid & 7;
            const uint16_t qh = load_u16_aligned2(blk_ptr + 34 + ib * 2);
            const float dl    = d * static_cast<float>(2U * ((qh >> 12) & 7U) + 1U);
            const float delta = (qh & 0x8000U) ? -kIq1Delta : kIq1Delta;
            const uint32_t gidx = static_cast<uint32_t>(blk_ptr[2 + ib * 4 + l]) | (((qh >> (3 * l)) & 7U) << 8);
            const uint64_t g64  = __ldg(&grids.iq1s_grid[gidx]);
            const int8_t gv     = static_cast<int8_t>((g64 >> (j * 8)) & 0xFFU);
            return dl * (static_cast<float>(gv) + delta);
        }
        case kQuantIQ2_XXS: {
            const float    d     = load_half_aligned2(blk_ptr);
            const int      ib    = tid >> 5;
            const int      l     = (tid >> 3) & 3;
            const int      j     = tid & 7;
            const uint8_t* sub_p = blk_ptr + 2 + ib * 8;
            const uint32_t qs32  = load_u32_aligned2_perm(sub_p);
            const uint32_t aux1  = load_u32_aligned2_perm(sub_p + 4);
            const float    dl    = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint8_t  signs = __ldg(&grids.ksigns_iq2xs[(aux1 >> (7 * l)) & 127U]);
            const uint64_t g64   = __ldg(&grids.iq2xxs_grid[(qs32 >> (l * 8)) & 0xFFU]);
            const float    val   = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU);
            return (signs & (1U << j)) ? -val : val;
        }
        case kQuantIQ2_XS: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int h  = (tid >> 4) & 1;
            const int g  = tid >> 3;
            const int j  = tid & 7;
            const uint8_t sc_b  = blk_ptr[66 + ib];
            const uint8_t sc4   = h ? static_cast<uint8_t>(sc_b >> 4) : static_cast<uint8_t>(sc_b & 0x0FU);
            const float dl      = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const uint16_t q16  = load_u16_aligned2(blk_ptr + 2 + g * 2);
            const uint64_t g64  = __ldg(&grids.iq2xs_grid[q16 & 511U]);
            const uint8_t signs = __ldg(&grids.ksigns_iq2xs[q16 >> 9]);
            const float val     = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU);
            return (signs & (1U << j)) ? -val : val;
        }
        case kQuantIQ2_S: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int h  = (tid >> 4) & 1;
            const int l  = (tid >> 3) & 3;
            const int g  = tid >> 3;
            const int j  = tid & 7;
            const uint8_t sc_b  = blk_ptr[74 + ib];
            const uint8_t sc4   = h ? static_cast<uint8_t>(sc_b >> 4) : static_cast<uint8_t>(sc_b & 0x0FU);
            const float dl      = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const uint32_t gidx = static_cast<uint32_t>(blk_ptr[2 + g])
                                | (((static_cast<uint32_t>(blk_ptr[66 + ib]) >> (2 * l)) & 3U) << 8);
            const uint8_t signs = blk_ptr[2 + 32 + g];
            const uint64_t g64  = __ldg(&grids.iq2s_grid[gidx]);
            const float val     = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU);
            return (signs & (1U << j)) ? -val : val;
        }
        case kQuantIQ3_XXS: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int l  = (tid >> 3) & 3;
            const int g4 = tid >> 2;
            const int j8 = tid & 7;
            const int j4 = tid & 3;
            const uint32_t aux  = load_u32_aligned2_perm(blk_ptr + 2 + 64 + ib * 4);
            const float dl      = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t signs = __ldg(&grids.ksigns_iq2xs[(aux >> (7 * l)) & 127U]);
            const uint32_t g32  = __ldg(&grids.iq3xxs_grid[blk_ptr[2 + g4]]);
            const float val     = dl * static_cast<float>((g32 >> (j4 * 8)) & 0xFFU);
            return (signs & (1U << j8)) ? -val : val;
        }
        case kQuantIQ3_S: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int g4 = tid >> 2;
            const int k8 = g4 & 7;
            const int g8 = tid >> 3;
            const int j8 = tid & 7;
            const int j4 = tid & 3;
            const uint8_t sc_b  = blk_ptr[106 + (ib >> 1)];
            const uint8_t sc4   = (ib & 1) ? static_cast<uint8_t>(sc_b >> 4) : static_cast<uint8_t>(sc_b & 0x0FU);
            const float dl      = d * static_cast<float>(1U + 2U * sc4);
            const uint32_t gidx = static_cast<uint32_t>(blk_ptr[2 + g4])
                                | (((static_cast<uint32_t>(blk_ptr[66 + ib]) >> k8) & 1U) << 8);
            const uint32_t g32  = __ldg(&grids.iq3s_grid[gidx]);
            const uint8_t signs = blk_ptr[74 + g8];
            const float val     = dl * static_cast<float>((g32 >> (j4 * 8)) & 0xFFU);
            return (signs & (1U << j8)) ? -val : val;
        }
        case kQuantIQ4_NL: {
            const int sub = tid >> 5;
            const int l   = tid & 31;
            const uint8_t* sp = blk_ptr + sub * sizeof(block_iq4_nl);
            const float d     = load_half_aligned2(sp);
            const uint8_t q   = (l < 16) ? static_cast<uint8_t>(sp[2 + l] & 0x0FU)
                                         : static_cast<uint8_t>(sp[2 + l - 16] >> 4);
            return d * static_cast<float>(__ldg(&grids.kvalues_iq4nl[q]));
        }
        case kQuantIQ4_XS: {
            const float d = load_half_aligned2(blk_ptr);
            const int ib = tid >> 5;
            const int l  = tid & 31;
            const uint16_t sh = load_u16_aligned2(blk_ptr + 2);
            const uint8_t  sl = blk_ptr[4 + (ib >> 1)];
            const int ls = static_cast<int>(
                ((ib & 1) ? (sl >> 4) : (sl & 0x0FU)) | (((sh >> (2 * ib)) & 3U) << 4));
            const float dl    = d * static_cast<float>(ls - 32);
            const uint8_t* qp = blk_ptr + 8 + ib * 16;
            const uint8_t q   = (l < 16) ? static_cast<uint8_t>(qp[l] & 0x0FU)
                                         : static_cast<uint8_t>(qp[l - 16] >> 4);
            return dl * static_cast<float>(__ldg(&grids.kvalues_iq4nl[q]));
        }
        default:
            return 0.0f;
    }
}

} // namespace

// =========================================================================
// 1. RMSNorm & Activation Conversion Kernels
// =========================================================================
__global__ void rmsnorm_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__       out,
    int                       dim,
    float                     eps) {
    const int token_idx = blockIdx.x;
    const int tid       = threadIdx.x;
    const float* x_row  = x + static_cast<size_t>(token_idx) * dim;
    float*       o_row  = out + static_cast<size_t>(token_idx) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_warp[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) s_warp[warp_id] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (warp_id == 0) {
        float total = (lane_id < (blockDim.x >> 5)) ? s_warp[lane_id] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane_id == 0) s_inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int i = tid; i < dim; i += blockDim.x) {
        o_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

__global__ void rmsnorm_fp32_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    __half* __restrict__      out_fp16,
    int                       dim,
    float                     eps) {
    const int token_idx = blockIdx.x;
    const int tid       = threadIdx.x;
    const float* x_row  = x + static_cast<size_t>(token_idx) * dim;
    __half*      o_row  = out_fp16 + static_cast<size_t>(token_idx) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_warp[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) s_warp[warp_id] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (warp_id == 0) {
        float total = (lane_id < (blockDim.x >> 5)) ? s_warp[lane_id] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane_id == 0) s_inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int i = tid; i < dim; i += blockDim.x) {
        o_row[i] = float_to_half_clamped(x_row[i] * inv_rms * weight[i]);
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

__global__ void swiglu_fp32_to_fp16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__      out_fp16,
    size_t                    total_elements) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        const float g = gate[idx];
        const float v = (g / (1.0f + expf(-g))) * up[idx];
        out_fp16[idx] = float_to_half_clamped(v);
    }
}

// =========================================================================
// 2. Dynamic Quantize FP32 -> block_q8_K
// =========================================================================
__global__ void quantize_fp32_to_q8_K_kernel(
    const float* __restrict__ x,
    block_q8_K* __restrict__  out,
    int                       num_blocks_per_row) {
    const int token_idx = blockIdx.y;
    const int blk_idx   = blockIdx.x;
    const int tid       = threadIdx.x;

    const size_t x_offset = (static_cast<size_t>(token_idx) * num_blocks_per_row + blk_idx) * QK_K;
    const float  val      = x[x_offset + tid];

    float amax = warp_reduce_max(fabsf(val));
    __shared__ float s_warp_max[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) s_warp_max[warp_id] = amax;
    __syncthreads();

    __shared__ float s_inv_d;
    block_q8_K* dst = out + static_cast<size_t>(token_idx) * num_blocks_per_row + blk_idx;
    if (warp_id == 0) {
        float m = (lane_id < 8) ? s_warp_max[lane_id] : 0.0f;
        m = warp_reduce_max(m);
        if (lane_id == 0) {
            dst->d  = m / 127.0f;
            s_inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    int q = max(-127, min(127, __float2int_rn(val * s_inv_d)));
    dst->qs[tid] = static_cast<int8_t>(q);

    int sum16 = q;
    sum16 += __shfl_down_sync(0xFFFFFFFFU, sum16, 8);
    sum16 += __shfl_down_sync(0xFFFFFFFFU, sum16, 4);
    sum16 += __shfl_down_sync(0xFFFFFFFFU, sum16, 2);
    sum16 += __shfl_down_sync(0xFFFFFFFFU, sum16, 1);
    if ((tid & 15) == 0) dst->bsums[tid >> 4] = static_cast<int16_t>(sum16);
}

// =========================================================================
// 3. Native __dp4a GEMM Kernels (K-Quants) + Fallback GEMM (9 IQ-Quants)
// =========================================================================
__global__ void gemm_q2_K_q8_K_kernel(
    const block_q2_K* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int is            = lane_id >> 1;
    const int half_sub      = lane_id & 1;
    const int chunk         = is >> 3;
    const int rem_is        = is & 7;
    const int shift         = (rem_is >> 1) * 2;
    const int side          = rem_is & 1;
    const int q_byte_offset = chunk * 32 + side * 16 + half_sub * 8;
    const int x_byte_offset = is * 16 + half_sub * 8;

    const block_q2_K* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q2_K* blk = w_row + kb;
            const float d    = __half2float(blk->dm.x);
            const float dmin = __half2float(blk->dm.y);

            const uint8_t sc = blk->scales[is];
            const float   dl = d * static_cast<float>(sc & 0x0FU);
            const float   ml = (half_sub == 0) ? (dmin * static_cast<float>(sc >> 4)) : 0.0f;

            const uint32_t u32_0 = *reinterpret_cast<const uint32_t*>(blk->qs + q_byte_offset);
            const uint32_t u32_1 = *reinterpret_cast<const uint32_t*>(blk->qs + q_byte_offset + 4);
            const int32_t  q2_0  = static_cast<int32_t>((u32_0 >> shift) & 0x03030303U);
            const int32_t  q2_1  = static_cast<int32_t>((u32_1 >> shift) & 0x03030303U);

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_byte_offset);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_byte_offset + 4);
                int32_t dot = __dp4a(q2_0, x_0, 0);
                dot = __dp4a(q2_1, x_1, dot);
                acc[b] += sh_x[b].d * (dl * static_cast<float>(dot) - ml * static_cast<float>(sh_x[b].bsums[is]));
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q3_K_q8_K_kernel(
    const block_q3_K* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int is       = lane_id >> 1;
    const int half_sub = lane_id & 1;
    const int chunk    = is >> 3;
    const int rem_is   = is & 7;
    const int j        = rem_is >> 1;
    const int side     = rem_is & 1;
    const int shift    = j * 2;
    const uint8_t m    = static_cast<uint8_t>(1U << (chunk * 4 + j));
    const int q_off    = chunk * 32 + side * 16 + half_sub * 8;
    const int hm_off   = side * 16 + half_sub * 8;
    const int x_off    = is * 16 + half_sub * 8;

    const block_q3_K* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));
    constexpr uint32_t km1  = 0x03030303U;
    constexpr uint32_t km2  = 0x0f0f0f0fU;

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q3_K* blk = w_row + kb;
            const float d_all = load_half_unaligned(&blk->d);

            const uint32_t a0  = load_u32_unaligned(blk->scales + 0);
            const uint32_t a1  = load_u32_unaligned(blk->scales + 4);
            const uint32_t tmp = load_u32_unaligned(blk->scales + 8);
            uint32_t aux[4];
            aux[0] = (a0 & km2)        | (((tmp >> 0) & km1) << 4);
            aux[1] = (a1 & km2)        | (((tmp >> 2) & km1) << 4);
            aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);

            const uint8_t raw_sc = static_cast<uint8_t>((aux[is >> 2] >> ((is & 3) * 8)) & 0xFFU);
            const float dl = d_all * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(raw_sc)) - 32);

            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int32_t v0 = static_cast<int32_t>((blk->qs[q_off + k] >> shift) & 3U)
                                 - ((blk->hmask[hm_off + k] & m) ? 0 : 4);
                const int32_t v1 = static_cast<int32_t>((blk->qs[q_off + 4 + k] >> shift) & 3U)
                                 - ((blk->hmask[hm_off + 4 + k] & m) ? 0 : 4);
                p0 |= (static_cast<uint32_t>(v0 & 0xFF) << (k * 8));
                p1 |= (static_cast<uint32_t>(v1 & 0xFF) << (k * 8));
            }
            const int32_t q3_0 = static_cast<int32_t>(p0);
            const int32_t q3_1 = static_cast<int32_t>(p1);

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off + 4);
                int32_t dot = __dp4a(q3_0, x_0, 0);
                dot = __dp4a(q3_1, x_1, dot);
                acc[b] += (sh_x[b].d * dl) * static_cast<float>(dot);
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q4_K_q8_K_kernel(
    const block_q4_K* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int sub           = lane_id >> 2;
    const int qtr           = lane_id & 3;
    const int chunk         = sub >> 1;
    const int shift         = (sub & 1) ? 4 : 0;
    const int q_byte_offset = chunk * 32 + qtr * 8;
    const int x_byte_offset = sub * 32 + qtr * 8;

    const block_q4_K* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q4_K* blk = w_row + kb;
            const float d    = __half2float(blk->dm.x);
            const float dmin = __half2float(blk->dm.y);

            uint8_t sc_u8 = 0, m_u8 = 0;
            get_scale_min_k4(sub, blk->scales, sc_u8, m_u8);
            const float dl = d * static_cast<float>(sc_u8);
            const float ml = (qtr == 0) ? (dmin * static_cast<float>(m_u8)) : 0.0f;

            const uint32_t u32_0 = *reinterpret_cast<const uint32_t*>(blk->qs + q_byte_offset);
            const uint32_t u32_1 = *reinterpret_cast<const uint32_t*>(blk->qs + q_byte_offset + 4);
            const int32_t  q4_0  = static_cast<int32_t>((u32_0 >> shift) & 0x0F0F0F0FU);
            const int32_t  q4_1  = static_cast<int32_t>((u32_1 >> shift) & 0x0F0F0F0FU);

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_byte_offset);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_byte_offset + 4);
                int32_t dot = __dp4a(q4_0, x_0, 0);
                dot = __dp4a(q4_1, x_1, dot);
                const int32_t bsum32 = static_cast<int32_t>(sh_x[b].bsums[sub * 2]) +
                                       static_cast<int32_t>(sh_x[b].bsums[sub * 2 + 1]);
                acc[b] += sh_x[b].d * (dl * static_cast<float>(dot) - ml * static_cast<float>(bsum32));
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q5_K_q8_K_kernel(
    const block_q5_K* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int sub       = lane_id >> 2;
    const int qtr       = lane_id & 3;
    const int chunk     = sub >> 1;
    const int shift     = (sub & 1) ? 4 : 0;
    const uint8_t umask = static_cast<uint8_t>(1U << sub);
    const int q_off     = chunk * 32 + qtr * 8;
    const int qh_off    = qtr * 8;
    const int x_off     = sub * 32 + qtr * 8;

    const block_q5_K* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q5_K* blk = w_row + kb;
            const float d    = __half2float(blk->dm.x);
            const float dmin = __half2float(blk->dm.y);

            uint8_t sc_u8 = 0, m_u8 = 0;
            get_scale_min_k4(sub, blk->scales, sc_u8, m_u8);
            const float dl = d * static_cast<float>(sc_u8);
            const float ml = (qtr == 0) ? (dmin * static_cast<float>(m_u8)) : 0.0f;

            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v0 = static_cast<uint32_t>((blk->qs[q_off + k] >> shift) & 0x0FU)
                                  + ((blk->qh[qh_off + k] & umask) ? 16U : 0U);
                const uint32_t v1 = static_cast<uint32_t>((blk->qs[q_off + 4 + k] >> shift) & 0x0FU)
                                  + ((blk->qh[qh_off + 4 + k] & umask) ? 16U : 0U);
                p0 |= (v0 << (k * 8));
                p1 |= (v1 << (k * 8));
            }
            const int32_t q5_0 = static_cast<int32_t>(p0);
            const int32_t q5_1 = static_cast<int32_t>(p1);

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off + 4);
                int32_t dot = __dp4a(q5_0, x_0, 0);
                dot = __dp4a(q5_1, x_1, dot);
                const int32_t bsum32 = static_cast<int32_t>(sh_x[b].bsums[sub * 2]) +
                                       static_cast<int32_t>(sh_x[b].bsums[sub * 2 + 1]);
                acc[b] += sh_x[b].d * (dl * static_cast<float>(dot) - ml * static_cast<float>(bsum32));
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q6_K_q8_K_kernel(
    const block_q6_K* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int is       = lane_id >> 1;
    const int half_sub = lane_id & 1;
    const int n_half   = is >> 3;
    const int rem_is   = is & 7;
    const int g        = rem_is >> 1;
    const int l_base   = (rem_is & 1) * 16 + half_sub * 8;
    const int ql_off   = n_half * 64 + (g & 1) * 32 + l_base;
    const int ql_shift = (g >> 1) * 4;
    const int qh_off   = n_half * 32 + l_base;
    const int qh_shift = g * 2;
    const int x_off    = is * 16 + half_sub * 8;

    const block_q6_K* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q6_K* blk = w_row + kb;
            const float d  = load_half_unaligned(&blk->d);
            const float dl = d * static_cast<float>(blk->scales[is]);

            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int32_t v0 = static_cast<int32_t>(((blk->ql[ql_off + k] >> ql_shift) & 0x0FU)
                                                      | (((blk->qh[qh_off + k] >> qh_shift) & 3U) << 4)) - 32;
                const int32_t v1 = static_cast<int32_t>(((blk->ql[ql_off + 4 + k] >> ql_shift) & 0x0FU)
                                                      | (((blk->qh[qh_off + 4 + k] >> qh_shift) & 3U) << 4)) - 32;
                p0 |= (static_cast<uint32_t>(v0 & 0xFF) << (k * 8));
                p1 |= (static_cast<uint32_t>(v1 & 0xFF) << (k * 8));
            }
            const int32_t q6_0 = static_cast<int32_t>(p0);
            const int32_t q6_1 = static_cast<int32_t>(p1);

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off + 4);
                int32_t dot = __dp4a(q6_0, x_0, 0);
                dot = __dp4a(q6_1, x_1, dot);
                acc[b] += (sh_x[b].d * dl) * static_cast<float>(dot);
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_q8_0_q8_K_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_K* __restrict__ X,
    float* __restrict__            Y,
    int                            out_rows,
    int                            num_k_blocks,
    int                            batch_tokens,
    bool                           add_residual) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const int sub   = lane_id >> 2;
    const int qtr   = lane_id & 3;
    const int x_off = sub * 32 + qtr * 8;

    const block_q8_0* w_row = (row < out_rows) ? (W + static_cast<size_t>(row) * num_k_blocks * 8) : nullptr;
    constexpr int kQ8Ints   = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const block_q8_0* blk = w_row + static_cast<size_t>(kb) * 8 + sub;
            const float d_w = load_half_unaligned(&blk->d);
            const auto* qp  = reinterpret_cast<const uint8_t*>(blk->qs + qtr * 8);
            const int32_t w_0 = static_cast<int32_t>(load_u32_unaligned(qp));
            const int32_t w_1 = static_cast<int32_t>(load_u32_unaligned(qp + 4));

            for (int b = 0; b < batch_tokens; ++b) {
                const int32_t x_0 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off);
                const int32_t x_1 = *reinterpret_cast<const int32_t*>(sh_x[b].qs + x_off + 4);
                int32_t dot = __dp4a(w_0, x_0, 0);
                dot = __dp4a(w_1, x_1, dot);
                acc[b] += (d_w * sh_x[b].d) * static_cast<float>(dot);
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

__global__ void gemm_iq_q8_K_kernel(
    uint8_t                       qtype,
    size_t                        sb_bytes,
    const uint8_t* __restrict__   W,
    const block_q8_K* __restrict__ X,
    float* __restrict__           Y,
    int                           out_rows,
    int                           num_k_blocks,
    int                           batch_tokens,
    bool                          add_residual,
    IqGridTablePtrs               grids) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row     = blockIdx.x * 4 + warp_id;

    __shared__ block_q8_K sh_x[kMaxBatchTokens];
    float acc[kMaxBatchTokens];
    #pragma unroll
    for (int b = 0; b < kMaxBatchTokens; ++b) acc[b] = 0.0f;

    const size_t row_bytes = static_cast<size_t>(num_k_blocks) * sb_bytes;
    const uint8_t* w_row   = (row < out_rows) ? (W + static_cast<size_t>(row) * row_bytes) : nullptr;
    constexpr int kQ8Ints  = static_cast<int>(sizeof(block_q8_K) / sizeof(uint32_t));
    const int elem_base    = lane_id * 8;

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        for (int b = 0; b < batch_tokens; ++b) {
            const auto* src_u32 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(b) * num_k_blocks + kb);
            auto*       dst_u32 = reinterpret_cast<uint32_t*>(&sh_x[b]);
            if (tid < kQ8Ints) dst_u32[tid] = src_u32[tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* blk_ptr = w_row + static_cast<size_t>(kb) * sb_bytes;
            float wv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                wv[k] = dequant_iq_elem(qtype, blk_ptr, elem_base + k, grids);
            }

            for (int b = 0; b < batch_tokens; ++b) {
                const int8_t* xp = sh_x[b].qs + elem_base;
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot += wv[k] * static_cast<float>(xp[k]);
                }
                acc[b] += sh_x[b].d * dot;
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (int b = 0; b < batch_tokens; ++b) {
            const float sum = warp_reduce_sum(acc[b]);
            if (lane_id == 0) {
                const size_t out_idx = static_cast<size_t>(b) * out_rows + row;
                if (add_residual) Y[out_idx] += sum; else Y[out_idx] = sum;
            }
        }
    }
}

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
) {
    const int grid = (out_rows + 3) / 4;
    switch (quant_type) {
        case kQuantQ8_0:
            gemm_q8_0_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q8_0*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantQ2_K:
            gemm_q2_K_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q2_K*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantQ3_K:
            gemm_q3_K_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q3_K*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantQ4_K:
            gemm_q4_K_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q4_K*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantQ5_K:
            gemm_q5_K_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q5_K*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantQ6_K:
            gemm_q6_K_q8_K_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const block_q6_K*>(d_W), d_X, d_Y, out_rows, num_k_blocks, batch_tokens, add_residual);
            return true;
        case kQuantIQ1_M:
        case kQuantIQ1_S:
        case kQuantIQ2_XXS:
        case kQuantIQ2_XS:
        case kQuantIQ2_S:
        case kQuantIQ3_XXS:
        case kQuantIQ3_S:
        case kQuantIQ4_NL:
        case kQuantIQ4_XS: {
            const IqGridTablePtrs& grids = get_iq_grids_device();
            const size_t sb_bytes = superblock_bytes_for_type(quant_type);
            if (grids.iq1s_grid == nullptr || sb_bytes == 0ULL) return false;
            gemm_iq_q8_K_kernel<<<grid, 128, 0, stream>>>(
                quant_type, sb_bytes, static_cast<const uint8_t*>(d_W), d_X, d_Y,
                out_rows, num_k_blocks, batch_tokens, add_residual, grids);
            return true;
        }
        default:
            return false;
    }
}

// =========================================================================
// 4. On-the-Fly Dequantize K-Quants & IQ-Quants -> FP16 Tile (Tensor Core)
// =========================================================================
__global__ void dequant_q2_K_to_fp16_kernel(
    const block_q2_K* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q2_K& blk = W[idx];

    const float d    = __half2float(blk.dm.x);
    const float dmin = __half2float(blk.dm.y);

    const int is     = tid >> 4;
    const int l      = tid & 15;
    const int chunk  = is >> 3;
    const int rem_is = is & 7;
    const int shift  = (rem_is >> 1) * 2;
    const int side   = rem_is & 1;

    const uint8_t sc = blk.scales[is];
    const uint8_t qv = static_cast<uint8_t>((blk.qs[chunk * 32 + side * 16 + l] >> shift) & 3U);
    const float val  = (d * static_cast<float>(sc & 0x0FU)) * static_cast<float>(qv)
                     - (dmin * static_cast<float>(sc >> 4));

    out_fp16[idx * QK_K + tid] = __float2half(val);
}

__global__ void dequant_q3_K_to_fp16_kernel(
    const block_q3_K* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q3_K& blk = W[idx];
    const float d_all = load_half_unaligned(&blk.d);

    constexpr uint32_t km1 = 0x03030303U;
    constexpr uint32_t km2 = 0x0f0f0f0fU;
    const uint32_t a0  = load_u32_unaligned(blk.scales + 0);
    const uint32_t a1  = load_u32_unaligned(blk.scales + 4);
    const uint32_t tmp = load_u32_unaligned(blk.scales + 8);
    uint32_t aux[4];
    aux[0] = (a0 & km2)        | (((tmp >> 0) & km1) << 4);
    aux[1] = (a1 & km2)        | (((tmp >> 2) & km1) << 4);
    aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);

    const int is     = tid >> 4;
    const int l      = tid & 15;
    const int chunk  = is >> 3;
    const int rem_is = is & 7;
    const int j      = rem_is >> 1;
    const int side   = rem_is & 1;

    const uint8_t raw_sc = static_cast<uint8_t>((aux[is >> 2] >> ((is & 3) * 8)) & 0xFFU);
    const float dl = d_all * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(raw_sc)) - 32);
    const uint8_t m = static_cast<uint8_t>(1U << (chunk * 4 + j));
    const int32_t q3 = static_cast<int32_t>((blk.qs[chunk * 32 + side * 16 + l] >> (j * 2)) & 3U)
                     - ((blk.hmask[side * 16 + l] & m) ? 0 : 4);

    out_fp16[idx * QK_K + tid] = __float2half(dl * static_cast<float>(q3));
}

__global__ void dequant_q4_K_to_fp16_kernel(
    const block_q4_K* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q4_K& blk = W[idx];

    const float d    = __half2float(blk.dm.x);
    const float dmin = __half2float(blk.dm.y);

    const int sub   = tid >> 5;
    const int g     = sub >> 1;
    const int is_hi = sub & 1;
    const int l     = tid & 31;

    uint8_t sc = 0, mn = 0;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qbyte = blk.qs[g * 32 + l];
    const uint8_t qv = is_hi ? static_cast<uint8_t>(qbyte >> 4) : static_cast<uint8_t>(qbyte & 0x0FU);
    const float val  = (d * static_cast<float>(sc)) * static_cast<float>(qv)
                     - (dmin * static_cast<float>(mn));

    out_fp16[idx * QK_K + tid] = __float2half(val);
}

__global__ void dequant_q5_K_to_fp16_kernel(
    const block_q5_K* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q5_K& blk = W[idx];

    const float d    = __half2float(blk.dm.x);
    const float dmin = __half2float(blk.dm.y);

    const int sub   = tid >> 5;
    const int g     = sub >> 1;
    const int is_hi = sub & 1;
    const int l     = tid & 31;

    uint8_t sc = 0, mn = 0;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qbyte = blk.qs[g * 32 + l];
    const uint8_t lo4 = is_hi ? static_cast<uint8_t>(qbyte >> 4) : static_cast<uint8_t>(qbyte & 0x0FU);
    const uint8_t hi1 = (blk.qh[l] & static_cast<uint8_t>(1U << sub)) ? 16U : 0U;
    const float val   = (d * static_cast<float>(sc)) * static_cast<float>(lo4 + hi1)
                      - (dmin * static_cast<float>(mn));

    out_fp16[idx * QK_K + tid] = __float2half(val);
}

__global__ void dequant_q6_K_to_fp16_kernel(
    const block_q6_K* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q6_K& blk = W[idx];
    const float d = load_half_unaligned(&blk.d);

    const int n_half = tid >> 7;
    const int rem    = tid & 127;
    const int g      = rem >> 5;
    const int l      = rem & 31;
    const int is     = n_half * 8 + g * 2 + (l >> 4);
    const int ql_idx = n_half * 64 + (g & 1) * 32 + l;
    const int ql_sh  = (g >> 1) * 4;
    const int qh_idx = n_half * 32 + l;
    const int qh_sh  = g * 2;

    const int32_t q6 = static_cast<int32_t>(((blk.ql[ql_idx] >> ql_sh) & 0x0FU)
                                          | (((blk.qh[qh_idx] >> qh_sh) & 3U) << 4)) - 32;
    const float val  = d * static_cast<float>(blk.scales[is]) * static_cast<float>(q6);

    out_fp16[idx * QK_K + tid] = __float2half(val);
}

__global__ void dequant_q8_0_to_fp16_kernel(
    const block_q8_0* __restrict__ W,
    __half* __restrict__           out_fp16,
    int                            num_k_blocks) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t super_idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const block_q8_0& blk  = W[super_idx * 8ULL + static_cast<size_t>(tid >> 5)];
    const float val        = load_half_unaligned(&blk.d) * static_cast<float>(blk.qs[tid & 31]);

    out_fp16[super_idx * QK_K + tid] = __float2half(val);
}

// Warp-vectorized IQ2_XXS -> FP16 (4 warps/CTA = 4 super-blocks/CTA, 1 lane = 8 weights):
// - 16x LDG.E.U32 coalesced + __shfl_sync + __byte_perm (0 byte-by-byte loads)
// - Giam 8x so luong tra bang iq2xxs_grid & ksigns_iq2xs, xoa bo tra bang kmask_iq2xs
// - Ghi ra 128-bit vectorized uint4 (8 __half/lane) bao hoa bang thong VRAM SM_89
__global__ void dequant_iq2_xxs_to_fp16_fast_kernel(
    const uint8_t* __restrict__ W,
    __half* __restrict__        out_fp16,
    int                         total_superblocks,
    IqGridTablePtrs             grids) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane_id   = threadIdx.x & 31;
    const int super_idx = blockIdx.x * 4 + warp_id;
    if (super_idx >= total_superblocks) {
        return;
    }

    const uint8_t*  blk_ptr = W + static_cast<size_t>(super_idx) * sizeof(block_iq2_xxs);
    const uintptr_t addr    = reinterpret_cast<uintptr_t>(blk_ptr);

    float    d    = 0.0f;
    uint32_t qs32 = 0U;
    uint32_t aux1 = 0U;

    const int ib = lane_id >> 2; // 0..7
    const int l  = lane_id & 3;  // 0..3

    if ((addr & 2ULL) != 0ULL) {
        // Odd super-block: blk_ptr + 2 la 4-byte aligned -> doc 16 uint32_t thang vao register!
        const uint32_t* q32_ptr = reinterpret_cast<const uint32_t*>(blk_ptr + 2);
        const uint32_t  my_w    = (lane_id < 16) ? __ldg(q32_ptr + lane_id) : 0U;
        const uint16_t  d_raw   = (lane_id == 0) ? __ldg(reinterpret_cast<const uint16_t*>(blk_ptr)) : 0U;

        d    = __shfl_sync(0xFFFFFFFFU, __half2float(__ushort_as_half(d_raw)), 0);
        qs32 = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2);
        aux1 = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2 + 1);
    } else {
        // Even super-block: blk_ptr la 4-byte aligned -> 16 uint32_t + 1 tail uint16_t + __byte_perm
        const uint32_t* b32_ptr = reinterpret_cast<const uint32_t*>(blk_ptr);
        uint32_t my_w = 0U;
        if (lane_id < 16) {
            my_w = __ldg(b32_ptr + lane_id);
        } else if (lane_id == 16) {
            my_w = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 64)));
        }

        const uint32_t w0 = __shfl_sync(0xFFFFFFFFU, my_w, 0);
        d                 = __half2float(__ushort_as_half(static_cast<uint16_t>(w0 & 0xFFFFU)));

        const uint32_t wa = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2);
        const uint32_t wb = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2 + 1);
        const uint32_t wc = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2 + 2);

        qs32 = __byte_perm(wa, wb, 0x5432U);
        aux1 = __byte_perm(wb, wc, 0x5432U);
    }

    const float    dl       = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    const uint32_t grid_idx = (qs32 >> (l * 8)) & 0xFFU;
    const uint8_t  signs    = __ldg(&grids.ksigns_iq2xs[(aux1 >> (7 * l)) & 127U]);
    const uint64_t g64      = __ldg(&grids.iq2xxs_grid[grid_idx]);

    const uint32_t g_lo = static_cast<uint32_t>(g64);
    const uint32_t g_hi = static_cast<uint32_t>(g64 >> 32);

    __half2 h2[4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float v0 = dl * static_cast<float>((g_lo >> (p * 16)) & 0xFFU);
        const float v1 = dl * static_cast<float>((g_lo >> (p * 16 + 8)) & 0xFFU);
        const float s0 = (signs & (1U << (p * 2)))     ? -v0 : v0;
        const float s1 = (signs & (1U << (p * 2 + 1))) ? -v1 : v1;
        h2[p] = __floats2half2_rn(s0, s1);
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float v0 = dl * static_cast<float>((g_hi >> (p * 16)) & 0xFFU);
        const float v1 = dl * static_cast<float>((g_hi >> (p * 16 + 8)) & 0xFFU);
        const float s0 = (signs & (1U << (4 + p * 2)))     ? -v0 : v0;
        const float s1 = (signs & (1U << (4 + p * 2 + 1))) ? -v1 : v1;
        h2[2 + p] = __floats2half2_rn(s0, s1);
    }

    const size_t out_elem = static_cast<size_t>(super_idx) * QK_K + static_cast<size_t>(lane_id) * 8ULL;
    *reinterpret_cast<uint4*>(out_fp16 + out_elem) = *reinterpret_cast<const uint4*>(h2);
}

template <uint8_t QType, size_t SuperBlockBytes>
__global__ void dequant_iq_to_fp16_kernel(
    const uint8_t* __restrict__ W,
    __half* __restrict__        out_fp16,
    int                         num_k_blocks,
    IqGridTablePtrs             grids) {
    const int blk_idx = blockIdx.x;
    const int row     = blockIdx.y;
    const int tid     = threadIdx.x;

    const size_t super_idx = static_cast<size_t>(row) * num_k_blocks + blk_idx;
    const uint8_t* blk_ptr = W + super_idx * SuperBlockBytes;
    const float val        = dequant_iq_elem(QType, blk_ptr, tid, grids);

    out_fp16[super_idx * QK_K + tid] = __float2half(val);
}

bool launch_dequant_kquant_to_fp16(
    uint8_t      quant_type,
    const void*  d_W_tile_src,
    __half*      d_out_fp16,
    int          tile_rows,
    int          num_k_blocks,
    cudaStream_t stream
) {
    if (tile_rows <= 0 || num_k_blocks <= 0) return false;
    const dim3 dq_grid(static_cast<unsigned int>(num_k_blocks), static_cast<unsigned int>(tile_rows));

    switch (quant_type) {
        case kQuantQ2_K:
            dequant_q2_K_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q2_K*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantQ3_K:
            dequant_q3_K_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q3_K*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantQ4_K:
            dequant_q4_K_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q4_K*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantQ5_K:
            dequant_q5_K_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q5_K*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantQ6_K:
            dequant_q6_K_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q6_K*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantQ8_0:
            dequant_q8_0_to_fp16_kernel<<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const block_q8_0*>(d_W_tile_src), d_out_fp16, num_k_blocks);
            return true;
        case kQuantIQ1_M: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq1s_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ1_M, sizeof(block_iq1_m)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ1_S: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq1s_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ1_S, sizeof(block_iq1_s)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ2_XXS: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq2xxs_grid == nullptr) return false;
            const int total_sb = tile_rows * num_k_blocks;
            const int grid_1d  = (total_sb + 3) / 4;
            dequant_iq2_xxs_to_fp16_fast_kernel<<<grid_1d, 128, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, total_sb, g);
            return true;
        }
        case kQuantIQ2_XS: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq2xs_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ2_XS, sizeof(block_iq2_xs)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ2_S: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq2s_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ2_S, sizeof(block_iq2_s)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ3_XXS: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq3xxs_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ3_XXS, sizeof(block_iq3_xxs)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ3_S: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.iq3s_grid == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ3_S, sizeof(block_iq3_s)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ4_NL: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.kvalues_iq4nl == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ4_NL, 8ULL * sizeof(block_iq4_nl)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        case kQuantIQ4_XS: {
            const IqGridTablePtrs& g = get_iq_grids_device();
            if (g.kvalues_iq4nl == nullptr) return false;
            dequant_iq_to_fp16_kernel<kQuantIQ4_XS, sizeof(block_iq4_xs)><<<dq_grid, QK_K, 0, stream>>>(
                static_cast<const uint8_t*>(d_W_tile_src), d_out_fp16, num_k_blocks, g);
            return true;
        }
        default:
            return false;
    }
}

// =========================================================================
// 5. RoPE + FP8 KV Cache + 2D Tree Attention (256-bit Mask) + SwiGLU + Compaction
// =========================================================================
__global__ void rope_q_kernel(
    float* __restrict__          q,
    int                          slot_base,
    const int32_t* __restrict__  d_pos_ids) {
    const int b    = blockIdx.y;
    const int head = blockIdx.x;
    const int pair = threadIdx.x;

    const int   pos   = (d_pos_ids != nullptr) ? d_pos_ids[b] : (slot_base + b);
    const float freq  = llama3_rope_freq(pair);
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);

    const size_t base = (static_cast<size_t>(b) * kNumQHeads + head) * kHeadDim + 2 * pair;
    const float x0 = q[base];
    const float x1 = q[base + 1];
    q[base]     = x0 * c - x1 * s;
    q[base + 1] = x0 * s + x1 * c;
}

__global__ void rope_and_store_kv_fp8_kernel(
    const float* __restrict__    k_in,
    const float* __restrict__    v_in,
    Fp8KvCacheView               kv_cache,
    int                          layer_idx,
    int                          slot_base,
    const int32_t* __restrict__  d_pos_ids) {
    const int b       = blockIdx.y;
    const int kv_head = blockIdx.x;
    const int tid     = threadIdx.x;

    const int kv_slot  = slot_base + b;
    const int rope_pos = (d_pos_ids != nullptr) ? d_pos_ids[b] : kv_slot;

    const size_t in_base = (static_cast<size_t>(b) * kNumKvHeads + kv_head) * kHeadDim;

    const int   pair  = tid >> 1;
    const float freq  = llama3_rope_freq(pair);
    const float angle = static_cast<float>(rope_pos) * freq;
    float s = 0.0f, c = 0.0f;
    __sincosf(angle, &s, &c);

    const float k0 = k_in[in_base + 2 * pair];
    const float k1 = k_in[in_base + 2 * pair + 1];
    const float k_val = ((tid & 1) == 0) ? (k0 * c - k1 * s) : (k0 * s + k1 * c);
    const float v_val = v_in[in_base + tid];

    float k_max = warp_reduce_max(fabsf(k_val));
    float v_max = warp_reduce_max(fabsf(v_val));

    __shared__ float s_kmax[4];
    __shared__ float s_vmax[4];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) { s_kmax[warp_id] = k_max; s_vmax[warp_id] = v_max; }
    __syncthreads();

    __shared__ float s_k_inv_scale;
    __shared__ float s_v_inv_scale;
    const size_t scale_idx =
        (static_cast<size_t>(layer_idx) * kv_cache.max_seq_len + kv_slot) * kNumKvHeads + kv_head;

    if (warp_id == 0) {
        float km = (lane_id < 4) ? s_kmax[lane_id] : 0.0f;
        float vm = (lane_id < 4) ? s_vmax[lane_id] : 0.0f;
        km = warp_reduce_max(km);
        vm = warp_reduce_max(vm);
        if (lane_id == 0) {
            const float ks = fmaxf(km / 448.0f, 1e-8f);
            const float vs = fmaxf(vm / 448.0f, 1e-8f);
            kv_cache.k_scales[scale_idx] = __float2half(ks);
            kv_cache.v_scales[scale_idx] = __float2half(vs);
            s_k_inv_scale = 1.0f / __half2float(kv_cache.k_scales[scale_idx]);
            s_v_inv_scale = 1.0f / __half2float(kv_cache.v_scales[scale_idx]);
        }
    }
    __syncthreads();

    const size_t kv_idx = scale_idx * kHeadDim + tid;
    kv_cache.k_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(k_val * s_k_inv_scale, -448.0f), 448.0f));
    kv_cache.v_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(v_val * s_v_inv_scale, -448.0f), 448.0f));
}

__global__ void gqa_fp8_attention_kernel(
    const float* __restrict__    q,
    Fp8KvCacheView               kv_cache,
    float* __restrict__          out,
    int                          layer_idx,
    int                          slot_base,
    int                          tree_base_past_len,
    int                          tile_offset,
    const uint64_t* __restrict__ d_tree_mask) {
    const int b        = blockIdx.y;
    const int q_head   = blockIdx.x;
    const int kv_head  = q_head / kGqaRatio;
    const int tid      = threadIdx.x;
    const int q_pos    = slot_base + b;
    const int node_idx = tile_offset + b;

    const size_t mbase   = static_cast<size_t>(node_idx) * kTreeMaskWords;
    const uint64_t mask0 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 0] : ~0ULL;
    const uint64_t mask1 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 1] : ~0ULL;
    const uint64_t mask2 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 2] : ~0ULL;
    const uint64_t mask3 = (d_tree_mask != nullptr) ? d_tree_mask[mbase + 3] : ~0ULL;

    const float inv_sqrt_d = rsqrtf(static_cast<float>(kHeadDim));
    const size_t q_idx     = (static_cast<size_t>(b) * kNumQHeads + q_head) * kHeadDim + tid;
    const float q_val      = q[q_idx] * inv_sqrt_d;

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    __shared__ float s_warp[4];
    __shared__ float s_score;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc    = 0.0f;

    const size_t layer_scale_base = static_cast<size_t>(layer_idx) * kv_cache.max_seq_len;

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

        const size_t scale_idx = (layer_scale_base + k_pos) * kNumKvHeads + kv_head;
        const size_t kv_idx    = scale_idx * kHeadDim + tid;

        const float k_scale = __half2float(kv_cache.k_scales[scale_idx]);
        const float k_val   = static_cast<float>(kv_cache.k_cache[kv_idx]) * k_scale;

        float dot = warp_reduce_sum(q_val * k_val);
        if (lane_id == 0) s_warp[warp_id] = dot;
        __syncthreads();

        if (warp_id == 0) {
            float total = (lane_id < 4) ? s_warp[lane_id] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane_id == 0) s_score = total;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float beta  = expf(score - m_new);
        l_prev = l_prev * alpha + beta;
        m_prev = m_new;

        const float v_scale = __half2float(kv_cache.v_scales[scale_idx]);
        const float v_val   = static_cast<float>(kv_cache.v_cache[kv_idx]) * v_scale;
        acc = acc * alpha + beta * v_val;
    }

    out[q_idx] = (l_prev > 0.0f) ? (acc / l_prev) : 0.0f;
}

__global__ void swiglu_inplace_kernel(
    float* __restrict__       gate,
    const float* __restrict__ up,
    size_t                    total_elements) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        const float g = gate[idx];
        gate[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

__global__ void compact_fp8_kv_kernel(
    Fp8KvCacheView               kv_cache,
    int                          base_past_len,
    const int32_t* __restrict__  d_accepted_nodes,
    int                          num_accepted) {
    const int layer_idx = blockIdx.y;
    const int kv_head   = blockIdx.x;
    const int tid       = threadIdx.x;

    const size_t layer_base = static_cast<size_t>(layer_idx) * kv_cache.max_seq_len;

    for (int i = 1; i < num_accepted; ++i) {
        const int src_node = d_accepted_nodes[i];
        if (src_node == i) {
            continue;
        }
        const size_t src_scale_idx = (layer_base + base_past_len + src_node) * kNumKvHeads + kv_head;
        const size_t dst_scale_idx = (layer_base + base_past_len + i)        * kNumKvHeads + kv_head;
        const size_t src_kv_idx    = src_scale_idx * kHeadDim + tid;
        const size_t dst_kv_idx    = dst_scale_idx * kHeadDim + tid;

        kv_cache.k_cache[dst_kv_idx] = kv_cache.k_cache[src_kv_idx];
        kv_cache.v_cache[dst_kv_idx] = kv_cache.v_cache[src_kv_idx];
        if (tid == 0) {
            kv_cache.k_scales[dst_scale_idx] = kv_cache.k_scales[src_scale_idx];
            kv_cache.v_scales[dst_scale_idx] = kv_cache.v_scales[src_scale_idx];
        }
        __syncthreads();
    }
}

bool compact_fp8_kv_cache(
    const Fp8KvCacheView& kv_cache,
    int                   num_layers,
    int                   base_past_len,
    const int32_t*        d_accepted_nodes,
    int                   num_accepted,
    cudaStream_t          stream
) {
    if (num_accepted <= 1 || num_layers <= 0) {
        return true;
    }
    const dim3 grid(kNumKvHeads, num_layers);
    compact_fp8_kv_kernel<<<grid, kHeadDim, 0, stream>>>(
        kv_cache, base_past_len, d_accepted_nodes, num_accepted);
    return (cudaGetLastError() == cudaSuccess);
}

// =========================================================================
// 6. LayerExecutor Implementation (Hybrid __dp4a < 16 | Tensor Core <= 256)
// =========================================================================
LayerExecutor::LayerExecutor()
    : initialized_(false),
      max_batch_(0),
      workspace_bytes_(0),
      tc_workspace_bytes_(0),
      cublas_handle_(nullptr),
      d_workspace_raw_(nullptr),
      d_norm_(nullptr),
      d_q8_hidden_(nullptr),
      d_q_(nullptr),
      d_k_(nullptr),
      d_v_(nullptr),
      d_attn_out_(nullptr),
      d_proj_out_(nullptr),
      d_gate_(nullptr),
      d_up_(nullptr),
      d_q8_ffn_(nullptr),
      d_tc_workspace_raw_(nullptr),
      d_tc_gate_(nullptr),
      d_tc_up_(nullptr),
      d_tc_ffn_fp16_(nullptr),
      d_tc_w_tile_(nullptr),
      d_tc_q_(nullptr),
      d_tc_k_(nullptr),
      d_tc_v_(nullptr),
      d_tc_attn_out_(nullptr),
      d_tc_act_fp16_(nullptr) {}

LayerExecutor::~LayerExecutor() { free_workspace(); }

bool LayerExecutor::init_workspace(int max_batch_tokens) {
    free_workspace();
    if (max_batch_tokens <= 0) return false;
    max_batch_ = std::min(max_batch_tokens, kMaxBatchTokens);

    const size_t sz_norm      = align_up_256(static_cast<size_t>(max_batch_) * kHiddenDim * sizeof(float));
    const size_t sz_q8_hidden = align_up_256(static_cast<size_t>(max_batch_) * (kHiddenDim / QK_K) * sizeof(block_q8_K));
    const size_t sz_q         = align_up_256(static_cast<size_t>(max_batch_) * kHiddenDim * sizeof(float));
    const size_t sz_k         = align_up_256(static_cast<size_t>(max_batch_) * kKvDim * sizeof(float));
    const size_t sz_v         = align_up_256(static_cast<size_t>(max_batch_) * kKvDim * sizeof(float));
    const size_t sz_attn_out  = align_up_256(static_cast<size_t>(max_batch_) * kHiddenDim * sizeof(float));
    const size_t sz_proj_out  = align_up_256(static_cast<size_t>(max_batch_) * kHiddenDim * sizeof(float));
    const size_t sz_gate      = align_up_256(static_cast<size_t>(max_batch_) * kIntermediateDim * sizeof(float));
    const size_t sz_up        = align_up_256(static_cast<size_t>(max_batch_) * kIntermediateDim * sizeof(float));
    const size_t sz_q8_ffn    = align_up_256(static_cast<size_t>(max_batch_) * (kIntermediateDim / QK_K) * sizeof(block_q8_K));

    workspace_bytes_ = sz_norm + sz_q8_hidden + sz_q + sz_k + sz_v +
                       sz_attn_out + sz_proj_out + sz_gate + sz_up + sz_q8_ffn;

    if (cudaMalloc(&d_workspace_raw_, workspace_bytes_) != cudaSuccess) {
        workspace_bytes_ = 0;
        return false;
    }

    uint8_t* ptr = static_cast<uint8_t*>(d_workspace_raw_);
    d_norm_      = reinterpret_cast<float*>(ptr);      ptr += sz_norm;
    d_q8_hidden_ = reinterpret_cast<block_q8_K*>(ptr); ptr += sz_q8_hidden;
    d_q_         = reinterpret_cast<float*>(ptr);      ptr += sz_q;
    d_k_         = reinterpret_cast<float*>(ptr);      ptr += sz_k;
    d_v_         = reinterpret_cast<float*>(ptr);      ptr += sz_v;
    d_attn_out_  = reinterpret_cast<float*>(ptr);      ptr += sz_attn_out;
    d_proj_out_  = reinterpret_cast<float*>(ptr);      ptr += sz_proj_out;
    d_gate_      = reinterpret_cast<float*>(ptr);      ptr += sz_gate;
    d_up_        = reinterpret_cast<float*>(ptr);      ptr += sz_up;
    d_q8_ffn_    = reinterpret_cast<block_q8_K*>(ptr);

    const size_t tc_b        = static_cast<size_t>(kMaxPrefillBatch);
    const size_t sz_tc_q     = align_up_256(tc_b * kHiddenDim * sizeof(float));
    const size_t sz_tc_k     = align_up_256(tc_b * kKvDim * sizeof(float));
    const size_t sz_tc_v     = align_up_256(tc_b * kKvDim * sizeof(float));
    const size_t sz_tc_attn  = align_up_256(tc_b * kHiddenDim * sizeof(float));
    const size_t sz_tc_gate  = std::max(align_up_256(tc_b * kIntermediateDim * sizeof(float)),
                                        sz_tc_q + sz_tc_k + sz_tc_v + sz_tc_attn);
    const size_t sz_tc_up    = align_up_256(tc_b * kIntermediateDim * sizeof(float));
    const size_t sz_tc_ffn16 = align_up_256(tc_b * kIntermediateDim * sizeof(__half));
    const size_t sz_tc_wtile = align_up_256(kWeightTileHalfs * sizeof(__half));

    tc_workspace_bytes_ = sz_tc_gate + sz_tc_up + sz_tc_ffn16 + sz_tc_wtile;

    if (cudaMalloc(&d_tc_workspace_raw_, tc_workspace_bytes_) != cudaSuccess) {
        free_workspace();
        return false;
    }

    uint8_t* tc_ptr = static_cast<uint8_t*>(d_tc_workspace_raw_);
    d_tc_gate_      = reinterpret_cast<float*>(tc_ptr);  tc_ptr += sz_tc_gate;
    d_tc_up_        = reinterpret_cast<float*>(tc_ptr);  tc_ptr += sz_tc_up;
    d_tc_ffn_fp16_  = reinterpret_cast<__half*>(tc_ptr); tc_ptr += sz_tc_ffn16;
    d_tc_w_tile_    = reinterpret_cast<__half*>(tc_ptr);

    uint8_t* attn_ptr = reinterpret_cast<uint8_t*>(d_tc_gate_);
    d_tc_q_           = reinterpret_cast<float*>(attn_ptr); attn_ptr += sz_tc_q;
    d_tc_k_           = reinterpret_cast<float*>(attn_ptr); attn_ptr += sz_tc_k;
    d_tc_v_           = reinterpret_cast<float*>(attn_ptr); attn_ptr += sz_tc_v;
    d_tc_attn_out_    = reinterpret_cast<float*>(attn_ptr);
    d_tc_act_fp16_    = d_tc_ffn_fp16_;

    if (cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
        free_workspace();
        return false;
    }
    cublasSetMathMode(cublas_handle_, CUBLAS_DEFAULT_MATH);

    get_iq_grids_device();

    initialized_ = true;
    return true;
}

void LayerExecutor::free_workspace() {
    if (cublas_handle_ != nullptr) {
        cublasDestroy(cublas_handle_);
        cublas_handle_ = nullptr;
    }
    if (d_tc_workspace_raw_ != nullptr) {
        cudaFree(d_tc_workspace_raw_);
        d_tc_workspace_raw_ = nullptr;
    }
    if (d_workspace_raw_ != nullptr) {
        cudaFree(d_workspace_raw_);
        d_workspace_raw_ = nullptr;
    }
    d_norm_ = nullptr; d_q8_hidden_ = nullptr; d_q_ = nullptr; d_k_ = nullptr; d_v_ = nullptr;
    d_attn_out_ = nullptr; d_proj_out_ = nullptr; d_gate_ = nullptr; d_up_ = nullptr; d_q8_ffn_ = nullptr;
    d_tc_gate_ = nullptr; d_tc_up_ = nullptr; d_tc_ffn_fp16_ = nullptr; d_tc_w_tile_ = nullptr;
    d_tc_q_ = nullptr; d_tc_k_ = nullptr; d_tc_v_ = nullptr; d_tc_attn_out_ = nullptr; d_tc_act_fp16_ = nullptr;
    workspace_bytes_ = 0;
    tc_workspace_bytes_ = 0;
    initialized_ = false;
}

bool LayerExecutor::gemm_kquant_tensorcore(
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
    const int num_k_blocks = in_cols / QK_K;
    const size_t row_bytes = kquant_row_bytes(quant_type, num_k_blocks);
    if (row_bytes == 0ULL) return false;
    
    int max_tile_rows = static_cast<int>(kWeightTileHalfs / static_cast<size_t>(in_cols));
    max_tile_rows = (max_tile_rows >= 64) ? (max_tile_rows & ~63) : std::max(1, max_tile_rows);

    const float alpha = 1.0f;
    const float beta  = add_residual ? 1.0f : 0.0f;

    for (int row_start = 0; row_start < out_rows; row_start += max_tile_rows) {
        const int tile_rows = std::min(max_tile_rows, out_rows - row_start);
        const uint8_t* w_tile_src = static_cast<const uint8_t*>(d_W) + static_cast<size_t>(row_start) * row_bytes;

        if (!launch_dequant_kquant_to_fp16(quant_type, w_tile_src, d_tc_w_tile_, tile_rows, num_k_blocks, stream)) {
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
            d_tc_w_tile_,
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
        if (st != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    return true;
}

bool LayerExecutor::forward_layer(
    const void*           d_layer_weights_base,
    float*                d_hidden,
    const Fp8KvCacheView& kv_cache,
    int                   layer_idx,
    int                   past_len,
    int                   batch_tokens,
    cudaStream_t          stream) {
    LayerLayoutDesc fixed{};
    fixed.off_attn_norm = static_cast<uint32_t>(kOffAttnNorm);
    fixed.off_ffn_norm  = static_cast<uint32_t>(kOffFfnNorm);
    fixed.off_wq        = static_cast<uint32_t>(kOffWq);
    fixed.off_wk        = static_cast<uint32_t>(kOffWk);
    fixed.off_wv        = static_cast<uint32_t>(kOffWv);
    fixed.off_wo        = static_cast<uint32_t>(kOffWo);
    fixed.off_wgate     = static_cast<uint32_t>(kOffWgate);
    fixed.off_wup       = static_cast<uint32_t>(kOffWup);
    fixed.off_wdown     = static_cast<uint32_t>(kOffWdown);
    fixed.type_wq       = kQuantQ2_K;
    fixed.type_wk       = kQuantQ4_K;
    fixed.type_wv       = kQuantQ4_K;
    fixed.type_wo       = kQuantQ2_K;
    fixed.type_wgate    = kQuantQ2_K;
    fixed.type_wup      = kQuantQ2_K;
    fixed.type_wdown    = kQuantQ2_K;
    return forward_layer_dynamic(d_layer_weights_base, fixed, d_hidden, kv_cache, layer_idx, past_len, batch_tokens, stream, nullptr);
}

bool LayerExecutor::forward_layer_dynamic(
    const void*              d_layer_weights_base,
    const LayerLayoutDesc&   layout,
    float*                   d_hidden,
    const Fp8KvCacheView&    kv_cache,
    int                      layer_idx,
    int                      past_len,
    int                      batch_tokens,
    cudaStream_t             stream,
    const TreeAttentionMeta* tree_meta) {
    if (!initialized_ || d_layer_weights_base == nullptr || d_hidden == nullptr ||
        batch_tokens <= 0 || batch_tokens > kMaxPrefillBatch ||
        past_len < 0 || (past_len + batch_tokens) > kv_cache.max_seq_len) {
        return false;
    }

    const auto* base            = static_cast<const uint8_t*>(d_layer_weights_base);
    const int32_t*  all_pos_ids = (tree_meta != nullptr) ? tree_meta->d_pos_ids   : nullptr;
    const uint64_t* tree_mask   = (tree_meta != nullptr) ? tree_meta->d_tree_mask : nullptr;

    const bool has_iq = is_iq_quant_type(layout.type_wq)    || is_iq_quant_type(layout.type_wk)
                     || is_iq_quant_type(layout.type_wv)    || is_iq_quant_type(layout.type_wo)
                     || is_iq_quant_type(layout.type_wgate) || is_iq_quant_type(layout.type_wup)
                     || is_iq_quant_type(layout.type_wdown);

    if (batch_tokens >= kTensorCoreBatchThreshold || has_iq) {
        if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        rmsnorm_fp32_to_fp16_kernel<<<batch_tokens, 256, 0, stream>>>(
            d_hidden, reinterpret_cast<const float*>(base + layout.off_attn_norm), d_tc_act_fp16_, kHiddenDim, kRmsEps);

        if (!gemm_kquant_tensorcore(layout.type_wq, base + layout.off_wq, d_tc_act_fp16_, d_tc_q_, kHiddenDim, kHiddenDim, batch_tokens, false, stream) ||
            !gemm_kquant_tensorcore(layout.type_wk, base + layout.off_wk, d_tc_act_fp16_, d_tc_k_, kKvDim,     kHiddenDim, batch_tokens, false, stream) ||
            !gemm_kquant_tensorcore(layout.type_wv, base + layout.off_wv, d_tc_act_fp16_, d_tc_v_, kKvDim,     kHiddenDim, batch_tokens, false, stream)) {
            return false;
        }

        rope_q_kernel<<<dim3(kNumQHeads, batch_tokens), kHeadDim / 2, 0, stream>>>(
            d_tc_q_, past_len, all_pos_ids);
        rope_and_store_kv_fp8_kernel<<<dim3(kNumKvHeads, batch_tokens), kHeadDim, 0, stream>>>(
            d_tc_k_, d_tc_v_, kv_cache, layer_idx, past_len, all_pos_ids);

        gqa_fp8_attention_kernel<<<dim3(kNumQHeads, batch_tokens), kHeadDim, 0, stream>>>(
            d_tc_q_, kv_cache, d_tc_attn_out_, layer_idx, past_len, past_len, 0, tree_mask);

        const size_t total_hid = static_cast<size_t>(batch_tokens) * kHiddenDim;
        cast_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_hid + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_tc_attn_out_, d_tc_act_fp16_, total_hid);
        if (!gemm_kquant_tensorcore(layout.type_wo, base + layout.off_wo, d_tc_act_fp16_, d_hidden, kHiddenDim, kHiddenDim, batch_tokens, true, stream)) {
            return false;
        }

        rmsnorm_fp32_to_fp16_kernel<<<batch_tokens, 256, 0, stream>>>(
            d_hidden, reinterpret_cast<const float*>(base + layout.off_ffn_norm), d_tc_act_fp16_, kHiddenDim, kRmsEps);

        if (!gemm_kquant_tensorcore(layout.type_wgate, base + layout.off_wgate, d_tc_act_fp16_, d_tc_gate_, kIntermediateDim, kHiddenDim, batch_tokens, false, stream) ||
            !gemm_kquant_tensorcore(layout.type_wup,   base + layout.off_wup,   d_tc_act_fp16_, d_tc_up_,   kIntermediateDim, kHiddenDim, batch_tokens, false, stream)) {
            return false;
        }

        const size_t total_ffn = static_cast<size_t>(batch_tokens) * kIntermediateDim;
        swiglu_fp32_to_fp16_kernel<<<static_cast<unsigned int>((total_ffn + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_tc_gate_, d_tc_up_, d_tc_ffn_fp16_, total_ffn);

        if (!gemm_kquant_tensorcore(layout.type_wdown, base + layout.off_wdown, d_tc_ffn_fp16_, d_hidden, kHiddenDim, kIntermediateDim, batch_tokens, true, stream)) {
            return false;
        }

        return (cudaGetLastError() == cudaSuccess);
    }

    constexpr int kHiddenKBlocks = kHiddenDim / QK_K;
    constexpr int kFfnKBlocks    = kIntermediateDim / QK_K;

    for (int t0 = 0; t0 < batch_tokens; t0 += max_batch_) {
        const int cur_b         = std::min(max_batch_, batch_tokens - t0);
        const int cur_slot      = past_len + t0;
        const int32_t* tile_pos = (all_pos_ids != nullptr) ? (all_pos_ids + t0) : nullptr;
        float* d_hid_tile       = d_hidden + static_cast<size_t>(t0) * kHiddenDim;

        rmsnorm_fp32_kernel<<<cur_b, 256, 0, stream>>>(
            d_hid_tile, reinterpret_cast<const float*>(base + layout.off_attn_norm), d_norm_, kHiddenDim, kRmsEps);
        quantize_fp32_to_q8_K_kernel<<<dim3(kHiddenKBlocks, cur_b), 256, 0, stream>>>(
            d_norm_, d_q8_hidden_, kHiddenKBlocks);

        if (!launch_kquant_gemm(layout.type_wq, base + layout.off_wq, d_q8_hidden_, d_q_, kHiddenDim, kHiddenKBlocks, cur_b, false, stream) ||
            !launch_kquant_gemm(layout.type_wk, base + layout.off_wk, d_q8_hidden_, d_k_, kKvDim,     kHiddenKBlocks, cur_b, false, stream) ||
            !launch_kquant_gemm(layout.type_wv, base + layout.off_wv, d_q8_hidden_, d_v_, kKvDim,     kHiddenKBlocks, cur_b, false, stream)) {
            return false;
        }

        rope_q_kernel<<<dim3(kNumQHeads, cur_b), kHeadDim / 2, 0, stream>>>(d_q_, cur_slot, tile_pos);
        rope_and_store_kv_fp8_kernel<<<dim3(kNumKvHeads, cur_b), kHeadDim, 0, stream>>>(
            d_k_, d_v_, kv_cache, layer_idx, cur_slot, tile_pos);

        gqa_fp8_attention_kernel<<<dim3(kNumQHeads, cur_b), kHeadDim, 0, stream>>>(
            d_q_, kv_cache, d_attn_out_, layer_idx, cur_slot, past_len, t0, tree_mask);

        quantize_fp32_to_q8_K_kernel<<<dim3(kHiddenKBlocks, cur_b), 256, 0, stream>>>(
            d_attn_out_, d_q8_hidden_, kHiddenKBlocks);
        if (!launch_kquant_gemm(layout.type_wo, base + layout.off_wo, d_q8_hidden_, d_hid_tile, kHiddenDim, kHiddenKBlocks, cur_b, true, stream)) {
            return false;
        }

        rmsnorm_fp32_kernel<<<cur_b, 256, 0, stream>>>(
            d_hid_tile, reinterpret_cast<const float*>(base + layout.off_ffn_norm), d_norm_, kHiddenDim, kRmsEps);
        quantize_fp32_to_q8_K_kernel<<<dim3(kHiddenKBlocks, cur_b), 256, 0, stream>>>(
            d_norm_, d_q8_hidden_, kHiddenKBlocks);

        if (!launch_kquant_gemm(layout.type_wgate, base + layout.off_wgate, d_q8_hidden_, d_gate_, kIntermediateDim, kHiddenKBlocks, cur_b, false, stream) ||
            !launch_kquant_gemm(layout.type_wup,   base + layout.off_wup,   d_q8_hidden_, d_up_,   kIntermediateDim, kHiddenKBlocks, cur_b, false, stream)) {
            return false;
        }

        const size_t total_ffn_elems = static_cast<size_t>(cur_b) * kIntermediateDim;
        swiglu_inplace_kernel<<<static_cast<unsigned int>((total_ffn_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_gate_, d_up_, total_ffn_elems);

        quantize_fp32_to_q8_K_kernel<<<dim3(kFfnKBlocks, cur_b), 256, 0, stream>>>(
            d_gate_, d_q8_ffn_, kFfnKBlocks);
        if (!launch_kquant_gemm(layout.type_wdown, base + layout.off_wdown, d_q8_ffn_, d_hid_tile, kHiddenDim, kFfnKBlocks, cur_b, true, stream)) {
            return false;
        }
    }

    return (cudaGetLastError() == cudaSuccess);
}

} // namespace vortex::kernels


