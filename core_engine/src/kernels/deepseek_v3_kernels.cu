#include "kernels/deepseek_v3_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace vortex::deepseek::kernels {

namespace {

constexpr float kPiF            = 3.14159265358979323846f;
constexpr float kIq1Delta       = 0.125f;
constexpr float kFp8E4M3Max     = 448.0f;
constexpr int   kMaxMicroBatch  = 8;   // Register-blocked micro-batch trong kernel GEMV truc tiep
constexpr int   kGemvWarpsPerCta = 4;  // 4 warps = 128 threads/CTA

// ============================================================================
// Byte-safe unaligned little-endian loaders (tranh cudaErrorMisalignedAddress
// tren cac block quant co kich thuoc chia het 2 nhung khong chia het 4:
// IQ1_S=50B, IQ2_XXS=66B, IQ2_S=82B, IQ3_XXS=98B, IQ3_S=110B, Q3_K=110B, Q6_K=210B)
// ============================================================================

__device__ __forceinline__ uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(__ldg(p))
         | (static_cast<uint16_t>(__ldg(p + 1)) << 8U);
}

__device__ __forceinline__ uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(p))
         | (static_cast<uint32_t>(__ldg(p + 1)) << 8U)
         | (static_cast<uint32_t>(__ldg(p + 2)) << 16U)
         | (static_cast<uint32_t>(__ldg(p + 3)) << 24U);
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    const uint16_t bits = load_u16_le(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float load_bf16_le(const uint8_t* p) {
    const uint32_t bits = static_cast<uint32_t>(load_u16_le(p)) << 16U;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

__device__ __forceinline__ void get_scale_min_k4(
    int            j,
    const uint8_t* q,
    uint8_t&       d,
    uint8_t&       m
) {
    if (j < 4) {
        d = __ldg(q + j) & 63U;
        m = __ldg(q + j + 4) & 63U;
    } else {
        d = (__ldg(q + j + 4) & 0x0FU) | ((__ldg(q + j - 4) >> 6U) << 4U);
        m = (__ldg(q + j + 4) >> 4U)   | ((__ldg(q + j)     >> 6U) << 4U);
    }
}

// ============================================================================
// Bo giai ma super-block 256 phan tu (hoac block 32 phan tu) chuan 100% ggml-quants.c
// Moi ham giai nen dung 1 block cho 1 lane (hoac chia deu 32 lane trong warp)
// va cong don truc tiep vao mang acc[0..B-1] de chi doc trong so 1 lan cho ca B token!
// ============================================================================

template <int B_MAX>
__device__ __forceinline__ void accum_8_weights(
    const float (&w)[8],
    const float* __restrict__ X,
    int   col_base,
    int   in_cols,
    int   B,
    float (&acc)[B_MAX]
) {
#pragma unroll
    for (int t = 0; t < B_MAX; ++t) {
        if (t < B) {
            const float* xt = X + static_cast<size_t>(t) * in_cols + col_base;
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s = fmaf(w[j], __ldg(xt + j), s);
            }
            acc[t] += s;
        }
    }
}

// ----------------------------------------------------------------------------
// 1. IQ1_M (qtype = 29, 256 elems, 56 bytes: qs[32] + qh[16] + scales[8])
//    Chuan ggml-quants.c: dequantize_row_iq1_m
//    Moi lane (0..31) trong warp tinh 1 nhom 8 phan tu cua super-block 256!
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq1_m_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    // scales[8] -> 4 x uint16_t: top 4 bit moi word ghep thanh FP16 super-scale d
    const uint16_t sc0 = load_u16_le(blk + 48);
    const uint16_t sc1 = load_u16_le(blk + 50);
    const uint16_t sc2 = load_u16_le(blk + 52);
    const uint16_t sc3 = load_u16_le(blk + 54);

    const uint16_t d_u16 = static_cast<uint16_t>(
        (sc0 >> 12U) |
        ((sc1 >> 8U) & 0x00F0U) |
        ((sc2 >> 4U) & 0x0F00U) |
        (sc3 & 0xF000U)
    );
    const float d = __half2float(__ushort_as_half(d_u16));

    // lane = 0..31 -> moi lane xu ly 8 phan tu lien tiep:
    //   sub16 = lane >> 1 (0..15), word_idx = sub16 >> 2 (0..3), pos_in_word = sub16 & 3
    const int      sub16   = lane >> 1;
    const uint16_t sc_word = load_u16_le(blk + 48 + (sub16 >> 2) * 2);
    const uint32_t qsc     = (sc_word >> (3 * (sub16 & 3))) & 0x7U;
    const float    dl      = d * static_cast<float>(2U * qsc + 1U);

    const uint8_t qs_b = __ldg(blk + lane);
    const uint8_t qh_b = __ldg(blk + 32 + sub16);

    uint32_t grid_idx = 0U;
    float    delta    = kIq1Delta;
    if ((lane & 1) == 0) {
        grid_idx = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x07U) << 8U);
        delta    = (qh_b & 0x08U) ? -kIq1Delta : kIq1Delta;
    } else {
        grid_idx = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x70U) << 4U);
        delta    = (qh_b & 0x80U) ? -kIq1Delta : kIq1Delta;
    }

    const uint64_t g64 = __ldg(grids.iq1s_grid + grid_idx);
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
        w[j] = dl * (static_cast<float>(gv) + delta);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 2. IQ1_S (qtype = 19, 256 elems, 50 bytes: f16 d + qs[32] + u16 qh[8])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq1_s_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d        = load_f16_le(blk);
    const int      ib       = lane >> 2; // 0..7 (32 phan tu / ib)
    const int      l        = lane & 3;  // 0..3 (8 phan tu / l)
    const uint16_t h        = load_u16_le(blk + 34 + ib * 2);
    const float    dl       = d * static_cast<float>(2U * ((h >> 12U) & 7U) + 1U);
    const float    delta    = (h & 0x8000U) ? -kIq1Delta : kIq1Delta;
    const uint8_t  qs_b     = __ldg(blk + 2 + lane);
    const uint32_t grid_idx = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>((h >> (3 * l)) & 7U)) << 8U);

    const uint64_t g64 = __ldg(grids.iq1s_grid + grid_idx);
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
        w[j] = dl * (static_cast<float>(gv) + delta);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 3. IQ2_XXS (qtype = 16, 256 elems, 66 bytes: f16 d + u16 qs[32])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq2_xxs_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d      = load_f16_le(blk);
    const int      ib32   = lane >> 2; // 0..7
    const int      l      = lane & 3;  // 0..3
    const uint8_t* p8     = blk + 2 + ib32 * 8;
    const uint8_t  g_idx  = __ldg(p8 + l);
    const uint32_t aux1   = load_u32_le(p8 + 4);
    const float    db     = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
    const uint8_t  signs  = __ldg(grids.ksigns_iq2xs + ((aux1 >> (7 * l)) & 127U));
    const uint64_t g64    = __ldg(grids.iq2xxs_grid + g_idx);

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
        const float sg = (signs & (1U << j)) ? -1.0f : 1.0f;
        w[j] = db * gv * sg;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 4. IQ2_XS (qtype = 17, 256 elems, 74 bytes: f16 d + u16 qs[32] + u8 scales[8])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq2_xs_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d     = load_f16_le(blk);
    const int      ib32  = lane >> 2;
    const int      l     = lane & 3;
    const uint8_t  sc_b  = __ldg(blk + 66 + ib32);
    const uint32_t sc4   = (l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U);
    const float    db    = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
    const uint16_t q     = load_u16_le(blk + 2 + lane * 2);
    const uint64_t g64   = __ldg(grids.iq2xs_grid + (q & 511U));
    const uint8_t  signs = __ldg(grids.ksigns_iq2xs + (q >> 9U));

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
        const float sg = (signs & (1U << j)) ? -1.0f : 1.0f;
        w[j] = db * gv * sg;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 5. IQ2_S (qtype = 22, 256 elems, 82 bytes: f16 d + u8 qs[64] + u8 qh[8] + u8 scales[8])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq2_s_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d     = load_f16_le(blk);
    const int      ib32  = lane >> 2;
    const int      l     = lane & 3;
    const uint8_t  sc_b  = __ldg(blk + 74 + ib32);
    const uint32_t sc4   = (l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U);
    const float    db    = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
    const uint8_t  qs_b  = __ldg(blk + 2 + lane);
    const uint8_t  qh_b  = __ldg(blk + 66 + ib32);
    const uint32_t idx   = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 0x300U);
    const uint64_t g64   = __ldg(grids.iq2s_grid + idx);
    const uint8_t  signs = __ldg(blk + 34 + lane);

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
        const float sg = (signs & (1U << j)) ? -1.0f : 1.0f;
        w[j] = db * gv * sg;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 6. IQ3_XXS (qtype = 18, 256 elems, 98 bytes: f16 d + u8 qs[96])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq3_xxs_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d     = load_f16_le(blk);
    const int      ib32  = lane >> 2;
    const int      l     = lane & 3;
    const uint32_t aux32 = load_u32_le(blk + 2 + 64 + ib32 * 4);
    const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    const uint8_t  signs = __ldg(grids.ksigns_iq2xs + ((aux32 >> (7 * l)) & 127U));
    const uint32_t g1    = __ldg(grids.iq3xxs_grid + __ldg(blk + 2 + lane * 2));
    const uint32_t g2    = __ldg(grids.iq3xxs_grid + __ldg(blk + 2 + lane * 2 + 1));

    float w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j]     = db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f);
        w[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 7. IQ3_S (qtype = 21, 256 elems, 110 bytes: f16 d + qs[64] + qh[8] + signs[32] + scales[4])
//    Chuan ggml-quants.c: dequantize_row_iq3_s
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq3_s_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d     = load_f16_le(blk);
    const int      ib32  = lane >> 2; // 0..7
    const int      l     = lane & 3;  // 0..3
    const uint8_t  sc_b  = __ldg(blk + 106 + (ib32 >> 1));
    const uint32_t sc4   = ((ib32 & 1) == 0) ? (sc_b & 0x0FU) : (sc_b >> 4U);
    const float    db    = d * static_cast<float>(1U + 2U * sc4);
    const uint8_t  qh_b  = __ldg(blk + 66 + ib32);
    const uint8_t  signs = __ldg(blk + 74 + lane);

    const uint32_t idx1 = static_cast<uint32_t>(__ldg(blk + 2 + lane * 2))
                        | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
    const uint32_t idx2 = static_cast<uint32_t>(__ldg(blk + 2 + lane * 2 + 1))
                        | ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);

    const uint32_t g1 = __ldg(grids.iq3s_grid + idx1);
    const uint32_t g2 = __ldg(grids.iq3s_grid + idx2);

    float w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j]     = db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f);
        w[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 8. IQ4_XS (qtype = 23, 256 elems, 136 bytes: f16 d + u16 scales_h + u8 scales_l[4] + u8 qs[128])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_iq4_xs_warp(
    const uint8_t*                      blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    const float* __restrict__           X,
    int                                 blk_col_base,
    int                                 in_cols,
    int                                 B,
    int                                 lane,
    float                               (&acc)[B_MAX]
) {
    const float    d     = load_f16_le(blk);
    const uint16_t sc_h  = load_u16_le(blk + 2);
    const int      ib    = lane >> 2; // 0..7 (32 phan tu / ib)
    const int      sub   = lane & 3;  // 0..3 -> 0,1 = low nibbles [0..15]; 2,3 = high nibbles [16..31]
    const uint8_t  sc_lb = __ldg(blk + 4 + (ib >> 1));
    const int      ls    = static_cast<int>(((sc_lb >> (4 * (ib & 1))) & 0x0FU) | (((sc_h >> (2 * ib)) & 3U) << 4U));
    const float    dl    = d * static_cast<float>(ls - 32);

    const uint8_t* qs    = blk + 8 + ib * 16 + (sub & 1) * 8;
    const bool     hi    = (sub >= 2);

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t q = __ldg(qs + j);
        const uint8_t n = hi ? (q >> 4U) : (q & 0x0FU);
        w[j] = dl * static_cast<float>(__ldg(grids.kvalues_iq4nl + n));
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 9. Q2_K (qtype = 10, 256 elems, 84 bytes: scales[16] + qs[64] + f16 d + f16 dmin)
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_q2_k_warp(
    const uint8_t*            blk,
    const float* __restrict__ X,
    int                       blk_col_base,
    int                       in_cols,
    int                       B,
    int                       lane,
    float                     (&acc)[B_MAX]
) {
    const float d    = load_f16_le(blk + 80);
    const float dmin = load_f16_le(blk + 82);

    const int     is     = lane >> 1;      // 0..15 (16 phan tu / scale)
    const int     half16 = lane & 1;       // 0..1  (8 phan tu dau / sau)
    const uint8_t sc     = __ldg(blk + is);
    const float   dl     = d    * static_cast<float>(sc & 0x0FU);
    const float   ml     = dmin * static_cast<float>(sc >> 4U);

    // 2 nua 128 phan tu: n = is/8 (0..1); trong moi nua: j = (is%8)/2 (0..3), shift = 2*j, l_base = ((is%8)&1)*16
    const int      n      = is >> 3;
    const int      rem    = is & 7;
    const int      shift  = (rem >> 1) * 2;
    const int      l_base = (rem & 1) * 16 + half16 * 8;
    const uint8_t* qs     = blk + 16 + n * 32 + l_base;

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t q = (__ldg(qs + j) >> shift) & 3U;
        w[j] = dl * static_cast<float>(q) - ml;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 10. Q3_K (qtype = 11, 256 elems, 110 bytes: hmask[32] + qs[64] + scales[12] + f16 d)
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_q3_k_warp(
    const uint8_t*            blk,
    const float* __restrict__ X,
    int                       blk_col_base,
    int                       in_cols,
    int                       B,
    int                       lane,
    float                     (&acc)[B_MAX]
) {
    const float d = load_f16_le(blk + 108);

    // Giai nen 16 scale 6-bit (tru 32) chuan ggml-quants.c
    uint32_t aux0 = load_u32_le(blk + 96);
    uint32_t aux1 = load_u32_le(blk + 100);
    uint32_t tmp  = load_u32_le(blk + 104);
    constexpr uint32_t kmask1 = 0x03030303U;
    constexpr uint32_t kmask2 = 0x0F0F0F0FU;
    const uint32_t aux2 = ((aux0 >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
    const uint32_t aux3 = ((aux1 >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
    aux0 = (aux0 & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
    aux1 = (aux1 & kmask2) | (((tmp >> 2U) & kmask1) << 4U);

    const int      is     = lane >> 1; // 0..15
    const int      half16 = lane & 1;  // 0..1
    const uint32_t word   = (is < 4) ? aux0 : ((is < 8) ? aux1 : ((is < 12) ? aux2 : aux3));
    const int      sc_i   = static_cast<int>(static_cast<int8_t>((word >> (8 * (is & 3))) & 0xFFU)) - 32;
    const float    dl     = d * static_cast<float>(sc_i);

    const int      n      = is >> 3;           // 0..1
    const int      rem    = is & 7;            // 0..7
    const int      j_grp  = rem >> 1;          // 0..3
    const int      shift  = j_grp * 2;
    const uint8_t  m_bit  = static_cast<uint8_t>(1U << (4 * n + j_grp));
    const int      l_base = (rem & 1) * 16 + half16 * 8;
    const uint8_t* qs     = blk + 32 + n * 32 + l_base;
    const uint8_t* hm     = blk + l_base;

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q2 = static_cast<int>((__ldg(qs + j) >> shift) & 3U);
        const int h4 = (__ldg(hm + j) & m_bit) ? 0 : 4;
        w[j] = dl * static_cast<float>(q2 - h4);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 11. Q4_K (qtype = 12, 256 elems, 144 bytes: f16 d + f16 dmin + scales[12] + qs[128])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_q4_k_warp(
    const uint8_t*            blk,
    const float* __restrict__ X,
    int                       blk_col_base,
    int                       in_cols,
    int                       B,
    int                       lane,
    float                     (&acc)[B_MAX]
) {
    const float d    = load_f16_le(blk);
    const float dmin = load_f16_le(blk + 2);

    const int     sub32 = lane >> 2; // 0..7 (32 phan tu / scale)
    const int     chunk = sub32 >> 1; // 0..3 (64 phan tu / chunk)
    const bool    hi    = (sub32 & 1) != 0;
    const int     l_off = (lane & 3) * 8;

    uint8_t sc = 0U;
    uint8_t mn = 0U;
    get_scale_min_k4(sub32, blk + 4, sc, mn);
    const float dl = d    * static_cast<float>(sc);
    const float ml = dmin * static_cast<float>(mn);

    const uint8_t* qs = blk + 16 + chunk * 32 + l_off;

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qs + j);
        const uint8_t q  = hi ? (qb >> 4U) : (qb & 0x0FU);
        w[j] = dl * static_cast<float>(q) - ml;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 12. Q5_K (qtype = 13, 256 elems, 176 bytes: f16 d + f16 dmin + scales[12] + qh[32] + qs[128])
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_q5_k_warp(
    const uint8_t*            blk,
    const float* __restrict__ X,
    int                       blk_col_base,
    int                       in_cols,
    int                       B,
    int                       lane,
    float                     (&acc)[B_MAX]
) {
    const float d    = load_f16_le(blk);
    const float dmin = load_f16_le(blk + 2);

    const int     sub32 = lane >> 2;
    const int     chunk = sub32 >> 1;
    const bool    hi    = (sub32 & 1) != 0;
    const int     l_off = (lane & 3) * 8;
    const uint8_t u_bit = static_cast<uint8_t>(1U << sub32);

    uint8_t sc = 0U;
    uint8_t mn = 0U;
    get_scale_min_k4(sub32, blk + 4, sc, mn);
    const float dl = d    * static_cast<float>(sc);
    const float ml = dmin * static_cast<float>(mn);

    const uint8_t* qh = blk + 16 + l_off;
    const uint8_t* qs = blk + 48 + chunk * 32 + l_off;

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb  = __ldg(qs + j);
        const int     q4  = static_cast<int>(hi ? (qb >> 4U) : (qb & 0x0FU));
        const int     q5  = q4 + ((__ldg(qh + j) & u_bit) ? 16 : 0);
        w[j] = dl * static_cast<float>(q5) - ml;
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ----------------------------------------------------------------------------
// 13. Q6_K (qtype = 14, 256 elems, 210 bytes: ql[128] + qh[64] + scales[16] + f16 d)
// ----------------------------------------------------------------------------
template <int B_MAX>
__device__ __forceinline__ void dot_block_q6_k_warp(
    const uint8_t*            blk,
    const float* __restrict__ X,
    int                       blk_col_base,
    int                       in_cols,
    int                       B,
    int                       lane,
    float                     (&acc)[B_MAX]
) {
    const float d = load_f16_le(blk + 208);

    // lane = 0..31 -> 8 phan tu lien tiep [lane*8 .. lane*8 + 7]
    const int n      = lane >> 4;          // 0..1 (128 phan tu/nua)
    const int rem16  = lane & 15;          // 0..15 (16 nhom x 8 phan tu trong 128)
    const int quad   = rem16 >> 2;         // 0..3 (q1=0..31, q2=32..63, q3=64..95, q4=96..127)
    const int l_base = (rem16 & 3) * 8;    // 0, 8, 16, 24 trong [0..31]
    const int is_off = (l_base >= 16) ? 1 : 0;

    const int      sc_idx   = n * 8 + is_off + quad * 2;
    const float    dl       = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192 + sc_idx)));
    const uint8_t* ql       = blk + n * 64 + ((quad & 1) ? 32 : 0) + l_base;
    const uint8_t* qh       = blk + 128 + n * 32 + l_base;
    const bool     hi_nib   = (quad >= 2);
    const int      qh_shift = quad * 2;

    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t ql_b = __ldg(ql + j);
        const uint8_t qh_b = __ldg(qh + j);
        const int     lo4  = static_cast<int>(hi_nib ? (ql_b >> 4U) : (ql_b & 0x0FU));
        const int     hi2  = static_cast<int>((qh_b >> qh_shift) & 3U);
        const int     q6   = (lo4 | (hi2 << 4)) - 32;
        w[j] = dl * static_cast<float>(q6);
    }

    accum_8_weights<B_MAX>(w, X, blk_col_base + lane * 8, in_cols, B, acc);
}

// ============================================================================
// Kernel GEMV / Micro-Batch truc tiep cho moi super-block 256 phan tu
// (IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K..Q6_K)
// ============================================================================
template <int QTYPE, int B_MAX>
__global__ void kernel_quant256_gemv_batch(
    const uint8_t* __restrict__          W,
    const float* __restrict__            X,
    float* __restrict__                  Y,
    vortex::kernels::IqGridTablePtrs     grids,
    int                                  out_rows,
    int                                  in_cols,
    int                                  B,
    int                                  y_row_stride,
    size_t                               row_bytes,
    size_t                               blk_bytes,
    float                                alpha,
    int                                  add_residual
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kGemvWarpsPerCta + warp_id;
    if (row >= out_rows) {
        return;
    }

    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;
    const int      n_blks  = in_cols >> 8; // in_cols / 256

    float acc[B_MAX];
#pragma unroll
    for (int t = 0; t < B_MAX; ++t) {
        acc[t] = 0.0f;
    }

    for (int ib = 0; ib < n_blks; ++ib) {
        const uint8_t* blk      = row_ptr + static_cast<size_t>(ib) * blk_bytes;
        const int      col_base = ib << 8;

        if constexpr (QTYPE == vortex::moe::kQuantIQ1_M) {
            dot_block_iq1_m_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ1_S) {
            dot_block_iq1_s_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ2_XXS) {
            dot_block_iq2_xxs_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ2_XS) {
            dot_block_iq2_xs_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ2_S) {
            dot_block_iq2_s_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ3_XXS) {
            dot_block_iq3_xxs_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ3_S) {
            dot_block_iq3_s_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantIQ4_XS) {
            dot_block_iq4_xs_warp<B_MAX>(blk, grids, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantQ2_K) {
            dot_block_q2_k_warp<B_MAX>(blk, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantQ3_K) {
            dot_block_q3_k_warp<B_MAX>(blk, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantQ4_K) {
            dot_block_q4_k_warp<B_MAX>(blk, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantQ5_K) {
            dot_block_q5_k_warp<B_MAX>(blk, X, col_base, in_cols, B, lane, acc);
        } else if constexpr (QTYPE == vortex::moe::kQuantQ6_K) {
            dot_block_q6_k_warp<B_MAX>(blk, X, col_base, in_cols, B, lane, acc);
        }
    }

#pragma unroll
    for (int t = 0; t < B_MAX; ++t) {
        if (t < B) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float* dst = Y + static_cast<size_t>(t) * y_row_stride + row;
                if (add_residual) {
                    *dst += alpha * sum;
                } else {
                    *dst = alpha * sum;
                }
            }
        }
    }
}

// Kernel GEMV cho block 32 phan tu (Q4_0, Q8_0, IQ4_NL) va Dense (F32, F16, BF16)
template <int QTYPE, int B_MAX>
__global__ void kernel_quant_small_gemv_batch(
    const uint8_t* __restrict__          W,
    const float* __restrict__            X,
    float* __restrict__                  Y,
    vortex::kernels::IqGridTablePtrs     grids,
    int                                  out_rows,
    int                                  in_cols,
    int                                  B,
    int                                  y_row_stride,
    size_t                               row_bytes,
    float                                alpha,
    int                                  add_residual
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kGemvWarpsPerCta + warp_id;
    if (row >= out_rows) {
        return;
    }

    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;
    float acc[B_MAX];
#pragma unroll
    for (int t = 0; t < B_MAX; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (QTYPE == vortex::moe::kQuantF32 ||
                  QTYPE == vortex::moe::kQuantF16 ||
                  QTYPE == vortex::moe::kQuantBF16) {
        for (int col = lane; col < in_cols; col += 32) {
            float wv = 0.0f;
            if constexpr (QTYPE == vortex::moe::kQuantF32) {
                wv = __ldg(reinterpret_cast<const float*>(row_ptr) + col);
            } else if constexpr (QTYPE == vortex::moe::kQuantF16) {
                wv = load_f16_le(row_ptr + static_cast<size_t>(col) * 2ULL);
            } else {
                wv = load_bf16_le(row_ptr + static_cast<size_t>(col) * 2ULL);
            }
#pragma unroll
            for (int t = 0; t < B_MAX; ++t) {
                if (t < B) {
                    acc[t] = fmaf(wv, __ldg(X + static_cast<size_t>(t) * in_cols + col), acc[t]);
                }
            }
        }
    } else if constexpr (QTYPE == vortex::moe::kQuantQ8_0) {
        const int n_blks = in_cols >> 5;
        for (int ib = 0; ib < n_blks; ++ib) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(ib) * 34ULL;
            const float    d   = load_f16_le(blk);
            const float    wv  = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 2 + lane)));
            const int      col = (ib << 5) + lane;
#pragma unroll
            for (int t = 0; t < B_MAX; ++t) {
                if (t < B) {
                    acc[t] = fmaf(wv, __ldg(X + static_cast<size_t>(t) * in_cols + col), acc[t]);
                }
            }
        }
    } else if constexpr (QTYPE == vortex::moe::kQuantQ4_0 || QTYPE == vortex::moe::kQuantIQ4_NL) {
        const int n_blks = in_cols >> 5;
        for (int ib = 0; ib < n_blks; ++ib) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(ib) * 18ULL;
            const float    d   = load_f16_le(blk);
            const uint8_t  qb  = __ldg(blk + 2 + (lane & 15));
            const uint8_t  nib = (lane < 16) ? (qb & 0x0FU) : (qb >> 4U);
            float          wv  = 0.0f;
            if constexpr (QTYPE == vortex::moe::kQuantQ4_0) {
                wv = d * static_cast<float>(static_cast<int>(nib) - 8);
            } else {
                wv = d * static_cast<float>(__ldg(grids.kvalues_iq4nl + nib));
            }
            const int col = (ib << 5) + lane;
#pragma unroll
            for (int t = 0; t < B_MAX; ++t) {
                if (t < B) {
                    acc[t] = fmaf(wv, __ldg(X + static_cast<size_t>(t) * in_cols + col), acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B_MAX; ++t) {
        if (t < B) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float* dst = Y + static_cast<size_t>(t) * y_row_stride + row;
                if (add_residual) {
                    *dst += alpha * sum;
                } else {
                    *dst = alpha * sum;
                }
            }
        }
    }
}

// ============================================================================
// Bo giai nen ma tran Quant -> FP16 hoac FP32 (dung cho Tensor Core Tile,
// MLA attn_kv_b W_UK/W_UV extraction, va Token Embedding Lookup)
// ============================================================================
template <typename OutT>
__device__ __forceinline__ void store_deq(OutT* dst, float val) {
    if constexpr (sizeof(OutT) == 2) {
        *dst = __float2half_rn(val);
    } else {
        *dst = val;
    }
}

template <typename OutT>
__device__ __forceinline__ void dequant_block256_lane8(
    uint8_t                                 qtype,
    const uint8_t*                          blk,
    const vortex::kernels::IqGridTablePtrs& grids,
    int                                     lane, // 0..31 (8 phan tu/lane)
    OutT*                                   dst8
) {
    switch (qtype) {
        case vortex::moe::kQuantIQ1_M: {
            const uint16_t sc0 = load_u16_le(blk + 48);
            const uint16_t sc1 = load_u16_le(blk + 50);
            const uint16_t sc2 = load_u16_le(blk + 52);
            const uint16_t sc3 = load_u16_le(blk + 54);
            const uint16_t d_u16 = static_cast<uint16_t>(
                (sc0 >> 12U) | ((sc1 >> 8U) & 0x00F0U) | ((sc2 >> 4U) & 0x0F00U) | (sc3 & 0xF000U)
            );
            const float    d       = __half2float(__ushort_as_half(d_u16));
            const int      sub16   = lane >> 1;
            const uint16_t sc_word = load_u16_le(blk + 48 + (sub16 >> 2) * 2);
            const float    dl      = d * static_cast<float>(2U * ((sc_word >> (3 * (sub16 & 3))) & 0x7U) + 1U);
            const uint8_t  qs_b    = __ldg(blk + lane);
            const uint8_t  qh_b    = __ldg(blk + 32 + sub16);
            uint32_t       idx     = 0U;
            float          delta   = kIq1Delta;
            if ((lane & 1) == 0) {
                idx   = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x07U) << 8U);
                delta = (qh_b & 0x08U) ? -kIq1Delta : kIq1Delta;
            } else {
                idx   = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x70U) << 4U);
                delta = (qh_b & 0x80U) ? -kIq1Delta : kIq1Delta;
            }
            const uint64_t g64 = __ldg(grids.iq1s_grid + idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
                store_deq(dst8 + j, dl * (static_cast<float>(gv) + delta));
            }
            return;
        }
        case vortex::moe::kQuantIQ1_S: {
            const float    d     = load_f16_le(blk);
            const int      ib    = lane >> 2;
            const int      l     = lane & 3;
            const uint16_t h     = load_u16_le(blk + 34 + ib * 2);
            const float    dl    = d * static_cast<float>(2U * ((h >> 12U) & 7U) + 1U);
            const float    delta = (h & 0x8000U) ? -kIq1Delta : kIq1Delta;
            const uint32_t idx   = static_cast<uint32_t>(__ldg(blk + 2 + lane))
                                 | ((static_cast<uint32_t>((h >> (3 * l)) & 7U)) << 8U);
            const uint64_t g64   = __ldg(grids.iq1s_grid + idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
                store_deq(dst8 + j, dl * (static_cast<float>(gv) + delta));
            }
            return;
        }
        case vortex::moe::kQuantIQ2_XXS: {
            const float    d     = load_f16_le(blk);
            const int      ib32  = lane >> 2;
            const int      l     = lane & 3;
            const uint8_t* p8    = blk + 2 + ib32 * 8;
            const uint32_t aux1  = load_u32_le(p8 + 4);
            const float    db    = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
            const uint8_t  signs = __ldg(grids.ksigns_iq2xs + ((aux1 >> (7 * l)) & 127U));
            const uint64_t g64   = __ldg(grids.iq2xxs_grid + __ldg(p8 + l));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                store_deq(dst8 + j, db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case vortex::moe::kQuantIQ2_XS: {
            const float    d     = load_f16_le(blk);
            const int      ib32  = lane >> 2;
            const int      l     = lane & 3;
            const uint8_t  sc_b  = __ldg(blk + 66 + ib32);
            const float    db    = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U))) * 0.25f;
            const uint16_t q     = load_u16_le(blk + 2 + lane * 2);
            const uint64_t g64   = __ldg(grids.iq2xs_grid + (q & 511U));
            const uint8_t  signs = __ldg(grids.ksigns_iq2xs + (q >> 9U));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                store_deq(dst8 + j, db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case vortex::moe::kQuantIQ2_S: {
            const float    d     = load_f16_le(blk);
            const int      ib32  = lane >> 2;
            const int      l     = lane & 3;
            const uint8_t  sc_b  = __ldg(blk + 74 + ib32);
            const float    db    = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U))) * 0.25f;
            const uint32_t idx   = static_cast<uint32_t>(__ldg(blk + 2 + lane))
                                 | ((static_cast<uint32_t>(__ldg(blk + 66 + ib32)) << (8 - 2 * l)) & 0x300U);
            const uint64_t g64   = __ldg(grids.iq2s_grid + idx);
            const uint8_t  signs = __ldg(blk + 34 + lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                store_deq(dst8 + j, db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f));
            }
            return;
        }
        case vortex::moe::kQuantIQ3_XXS: {
            const float    d     = load_f16_le(blk);
            const int      ib32  = lane >> 2;
            const int      l     = lane & 3;
            const uint32_t aux32 = load_u32_le(blk + 66 + ib32 * 4);
            const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
            const uint8_t  signs = __ldg(grids.ksigns_iq2xs + ((aux32 >> (7 * l)) & 127U));
            const uint32_t g1    = __ldg(grids.iq3xxs_grid + __ldg(blk + 2 + lane * 2));
            const uint32_t g2    = __ldg(grids.iq3xxs_grid + __ldg(blk + 2 + lane * 2 + 1));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store_deq(dst8 + j,     db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f));
                store_deq(dst8 + j + 4, db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f));
            }
            return;
        }
        case vortex::moe::kQuantIQ3_S: {
            const float    d     = load_f16_le(blk);
            const int      ib32  = lane >> 2;
            const int      l     = lane & 3;
            const uint8_t  sc_b  = __ldg(blk + 106 + (ib32 >> 1));
            const uint32_t sc4   = ((ib32 & 1) == 0) ? (sc_b & 0x0FU) : (sc_b >> 4U);
            const float    db    = d * static_cast<float>(1U + 2U * sc4);
            const uint8_t  qh_b  = __ldg(blk + 66 + ib32);
            const uint8_t  signs = __ldg(blk + 74 + lane);
            const uint32_t idx1  = static_cast<uint32_t>(__ldg(blk + 2 + lane * 2))
                                 | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
            const uint32_t idx2  = static_cast<uint32_t>(__ldg(blk + 2 + lane * 2 + 1))
                                 | ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);
            const uint32_t g1    = __ldg(grids.iq3s_grid + idx1);
            const uint32_t g2    = __ldg(grids.iq3s_grid + idx2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store_deq(dst8 + j,     db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f));
                store_deq(dst8 + j + 4, db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f));
            }
            return;
        }
        case vortex::moe::kQuantIQ4_XS: {
            const float    d     = load_f16_le(blk);
            const uint16_t sc_h  = load_u16_le(blk + 2);
            const int      ib    = lane >> 2;
            const int      sub   = lane & 3;
            const uint8_t  sc_lb = __ldg(blk + 4 + (ib >> 1));
            const int      ls    = static_cast<int>(((sc_lb >> (4 * (ib & 1))) & 0x0FU) | (((sc_h >> (2 * ib)) & 3U) << 4U));
            const float    dl    = d * static_cast<float>(ls - 32);
            const uint8_t* qs    = blk + 8 + ib * 16 + (sub & 1) * 8;
            const bool     hi    = (sub >= 2);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = __ldg(qs + j);
                store_deq(dst8 + j, dl * static_cast<float>(__ldg(grids.kvalues_iq4nl + (hi ? (q >> 4U) : (q & 0x0FU)))));
            }
            return;
        }
        case vortex::moe::kQuantQ2_K: {
            const float    d      = load_f16_le(blk + 80);
            const float    dmin   = load_f16_le(blk + 82);
            const int      is     = lane >> 1;
            const uint8_t  sc     = __ldg(blk + is);
            const float    dl     = d    * static_cast<float>(sc & 0x0FU);
            const float    ml     = dmin * static_cast<float>(sc >> 4U);
            const int      n      = is >> 3;
            const int      rem    = is & 7;
            const int      shift  = (rem >> 1) * 2;
            const int      l_base = (rem & 1) * 16 + (lane & 1) * 8;
            const uint8_t* qs     = blk + 16 + n * 32 + l_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                store_deq(dst8 + j, dl * static_cast<float>((__ldg(qs + j) >> shift) & 3U) - ml);
            }
            return;
        }
        case vortex::moe::kQuantQ3_K: {
            const float d = load_f16_le(blk + 108);
            uint32_t aux0 = load_u32_le(blk + 96);
            uint32_t aux1 = load_u32_le(blk + 100);
            uint32_t tmp  = load_u32_le(blk + 104);
            constexpr uint32_t kmask1 = 0x03030303U;
            constexpr uint32_t kmask2 = 0x0F0F0F0FU;
            const uint32_t aux2 = ((aux0 >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
            const uint32_t aux3 = ((aux1 >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
            aux0 = (aux0 & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
            aux1 = (aux1 & kmask2) | (((tmp >> 2U) & kmask1) << 4U);
            const int      is     = lane >> 1;
            const uint32_t word   = (is < 4) ? aux0 : ((is < 8) ? aux1 : ((is < 12) ? aux2 : aux3));
            const int      sc_i   = static_cast<int>(static_cast<int8_t>((word >> (8 * (is & 3))) & 0xFFU)) - 32;
            const float    dl     = d * static_cast<float>(sc_i);
            const int      n      = is >> 3;
            const int      rem    = is & 7;
            const int      j_grp  = rem >> 1;
            const int      shift  = j_grp * 2;
            const uint8_t  m_bit  = static_cast<uint8_t>(1U << (4 * n + j_grp));
            const int      l_base = (rem & 1) * 16 + (lane & 1) * 8;
            const uint8_t* qs     = blk + 32 + n * 32 + l_base;
            const uint8_t* hm     = blk + l_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q2 = static_cast<int>((__ldg(qs + j) >> shift) & 3U);
                const int h4 = (__ldg(hm + j) & m_bit) ? 0 : 4;
                store_deq(dst8 + j, dl * static_cast<float>(q2 - h4));
            }
            return;
        }
        case vortex::moe::kQuantQ4_K: {
            const float    d     = load_f16_le(blk);
            const float    dmin  = load_f16_le(blk + 2);
            const int      sub32 = lane >> 2;
            const int      chunk = sub32 >> 1;
            const bool     hi    = (sub32 & 1) != 0;
            const int      l_off = (lane & 3) * 8;
            uint8_t sc = 0U, mn = 0U;
            get_scale_min_k4(sub32, blk + 4, sc, mn);
            const float    dl    = d    * static_cast<float>(sc);
            const float    ml    = dmin * static_cast<float>(mn);
            const uint8_t* qs    = blk + 16 + chunk * 32 + l_off;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t qb = __ldg(qs + j);
                store_deq(dst8 + j, dl * static_cast<float>(hi ? (qb >> 4U) : (qb & 0x0FU)) - ml);
            }
            return;
        }
        case vortex::moe::kQuantQ5_K: {
            const float    d     = load_f16_le(blk);
            const float    dmin  = load_f16_le(blk + 2);
            const int      sub32 = lane >> 2;
            const int      chunk = sub32 >> 1;
            const bool     hi    = (sub32 & 1) != 0;
            const int      l_off = (lane & 3) * 8;
            const uint8_t  u_bit = static_cast<uint8_t>(1U << sub32);
            uint8_t sc = 0U, mn = 0U;
            get_scale_min_k4(sub32, blk + 4, sc, mn);
            const float    dl    = d    * static_cast<float>(sc);
            const float    ml    = dmin * static_cast<float>(mn);
            const uint8_t* qh    = blk + 16 + l_off;
            const uint8_t* qs    = blk + 48 + chunk * 32 + l_off;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t qb = __ldg(qs + j);
                const int     q5 = static_cast<int>(hi ? (qb >> 4U) : (qb & 0x0FU)) + ((__ldg(qh + j) & u_bit) ? 16 : 0);
                store_deq(dst8 + j, dl * static_cast<float>(q5) - ml);
            }
            return;
        }
        case vortex::moe::kQuantQ6_K: {
            const float    d        = load_f16_le(blk + 208);
            const int      n        = lane >> 4;
            const int      rem16    = lane & 15;
            const int      quad     = rem16 >> 2;
            const int      l_base   = (rem16 & 3) * 8;
            const int      sc_idx   = n * 8 + ((l_base >= 16) ? 1 : 0) + quad * 2;
            const float    dl       = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192 + sc_idx)));
            const uint8_t* ql       = blk + n * 64 + ((quad & 1) ? 32 : 0) + l_base;
            const uint8_t* qh       = blk + 128 + n * 32 + l_base;
            const bool     hi_nib   = (quad >= 2);
            const int      qh_shift = quad * 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t ql_b = __ldg(ql + j);
                const uint8_t qh_b = __ldg(qh + j);
                const int     q6   = (static_cast<int>(hi_nib ? (ql_b >> 4U) : (ql_b & 0x0FU))
                                    | (static_cast<int>((qh_b >> qh_shift) & 3U) << 4)) - 32;
                store_deq(dst8 + j, dl * static_cast<float>(q6));
            }
            return;
        }
        default:
            return;
    }
}

// Kernel giai nen nhieu hang lien tiep (hoac strided theo head cho FUSED attn_kv_b) -> FP16/FP32
template <typename OutT>
__global__ void kernel_dequant_strided_rows(
    uint8_t                                 qtype,
    const uint8_t* __restrict__             W,
    OutT* __restrict__                      out,
    vortex::kernels::IqGridTablePtrs        grids,
    int                                     num_groups,      // 1 neu ma tran phang; H_chunk neu trich W_UK/W_UV
    int                                     rows_per_group,  // out_rows neu phang; 128 neu trich W_UK/W_UV
    int                                     in_cols,
    size_t                                  src_row_bytes,
    size_t                                  src_group_stride_bytes,
    size_t                                  blk_bytes,
    int                                     blk_elems
) {
    const int total_rows = num_groups * rows_per_group;
    const int warp_id    = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int global_row = blockIdx.x * kGemvWarpsPerCta + warp_id;
    if (global_row >= total_rows) {
        return;
    }

    const int      g       = global_row / rows_per_group;
    const int      r       = global_row - g * rows_per_group;
    const uint8_t* row_src = W + static_cast<size_t>(g) * src_group_stride_bytes
                               + static_cast<size_t>(r) * src_row_bytes;
    OutT*          row_dst = out + static_cast<size_t>(global_row) * in_cols;

    if (blk_elems == 256) {
        const int n_blks = in_cols >> 8;
        for (int ib = 0; ib < n_blks; ++ib) {
            const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
            dequant_block256_lane8<OutT>(qtype, blk, grids, lane, row_dst + (ib << 8) + lane * 8);
        }
    } else if (blk_elems == 32) {
        const int n_blks = in_cols >> 5;
        for (int ib = 0; ib < n_blks; ++ib) {
            const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
            float val = 0.0f;
            if (qtype == vortex::moe::kQuantQ8_0) {
                val = load_f16_le(blk) * static_cast<float>(static_cast<int8_t>(__ldg(blk + 2 + lane)));
            } else {
                const float   d   = load_f16_le(blk);
                const uint8_t qb  = __ldg(blk + 2 + (lane & 15));
                const uint8_t nib = (lane < 16) ? (qb & 0x0FU) : (qb >> 4U);
                val = (qtype == vortex::moe::kQuantQ4_0)
                    ? (d * static_cast<float>(static_cast<int>(nib) - 8))
                    : (d * static_cast<float>(__ldg(grids.kvalues_iq4nl + nib)));
            }
            store_deq(row_dst + (ib << 5) + lane, val);
        }
    } else {
        for (int col = lane; col < in_cols; col += 32) {
            float val = 0.0f;
            if (qtype == vortex::moe::kQuantF32) {
                val = __ldg(reinterpret_cast<const float*>(row_src) + col);
            } else if (qtype == vortex::moe::kQuantF16) {
                val = load_f16_le(row_src + static_cast<size_t>(col) * 2ULL);
            } else if (qtype == vortex::moe::kQuantBF16) {
                val = load_bf16_le(row_src + static_cast<size_t>(col) * 2ULL);
            }
            store_deq(row_dst + col, val);
        }
    }
}

// ============================================================================
// Basic Elementwise / Normalization / Gather-Scatter Kernels
// ============================================================================

__global__ void kernel_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__       out,
    int                       rows,
    int                       dim,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x   + static_cast<size_t>(row) * dim;
    float*       yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __ldg(xr + i);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_warp[wid] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        const int num_warps = blockDim.x >> 5;
        total = (lane < num_warps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            s_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = __ldg(xr + i) * inv_rms * __ldg(w + i);
    }
}

// RMSNorm rieng phan c_kv_raw [0..kv_lora_rank-1] ben trong buffer d_kv_a [B, kv_lora_rank + qk_rope]
__global__ void kernel_rmsnorm_strided_in(
    const float* __restrict__ x,
    int                       x_row_stride,
    const float* __restrict__ w,
    float* __restrict__       out,
    int                       rows,
    int                       dim,
    float                     eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x   + static_cast<size_t>(row) * x_row_stride;
    float*       yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __ldg(xr + i);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_warp[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = blockDim.x >> 5;
        float tot = (lane < num_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = __ldg(xr + i) * inv_rms * __ldg(w + i);
    }
}

__global__ void kernel_fp32_to_fp16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2half_rn(in[i]);
    }
}

__global__ void kernel_fp16_to_fp32(const __half* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __half2float(in[i]);
    }
}

__global__ void kernel_swiglu_inplace(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float u = up[i];
        const float s = g / (1.0f + expf(-g));
        gate[i] = s * u;
    }
}

__global__ void kernel_gather_rows(
    const float* __restrict__   src,      // [B, cols]
    const int32_t* __restrict__ indices,  // [num_routed]
    float* __restrict__         dst,      // [num_routed, cols]
    int                         num_routed,
    int                         cols
) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < num_routed && c < cols) {
        const int src_row = indices[r];
        dst[static_cast<size_t>(r) * cols + c] = src[static_cast<size_t>(src_row) * cols + c];
    }
}

__global__ void kernel_scatter_weighted_add(
    const float* __restrict__   src,      // [num_routed, cols]
    const int32_t* __restrict__ indices,  // [num_routed]
    const float* __restrict__   weights,  // [num_routed]
    float* __restrict__         dst,      // [B, cols]
    int                         num_routed,
    int                         cols
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    // Khong co 2 token trung chi so trong cung 1 expert nhung van dung vong tuan tu theo r de tranh race
    for (int r = 0; r < num_routed; ++r) {
        const int   dst_row = indices[r];
        const float w       = weights[r];
        dst[static_cast<size_t>(dst_row) * cols + c] += w * src[static_cast<size_t>(r) * cols + c];
    }
}

// ============================================================================
// YaRN Interleaved RoPE (GGML_ROPE_TYPE_NORM, cap (2i, 2i+1)) + MLA KV Write
// ============================================================================

__device__ __forceinline__ float yarn_corr_dim(
    float num_rotations,
    int   dim,
    float theta,
    int   orig_ctx
) {
    return (static_cast<float>(dim) * logf(static_cast<float>(orig_ctx) / (num_rotations * 2.0f * kPiF)))
         / (2.0f * logf(theta));
}

__device__ __forceinline__ void compute_yarn_cos_sin(
    int                       pair_idx,   // 0 .. qk_rope_dim/2 - 1
    int                       rope_dim,
    float                     pos,
    float                     rope_theta,
    DeepSeekRopeScalingType   scale_type,
    float                     factor,
    int                       orig_ctx,
    float                     beta_fast,
    float                     beta_slow,
    float&                    out_cos,
    float&                    out_sin
) {
    const float inv_freq_extrap = powf(rope_theta, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(rope_dim));
    float inv_freq = inv_freq_extrap;

    if (scale_type == DeepSeekRopeScalingType::kLinear && factor > 1.0f) {
        inv_freq = inv_freq_extrap / factor;
    } else if (scale_type == DeepSeekRopeScalingType::kYarn && factor > 1.0f) {
        const float inv_freq_interp = inv_freq_extrap / factor;
        const float low             = fmaxf(floorf(yarn_corr_dim(beta_fast, rope_dim, rope_theta, orig_ctx)), 0.0f);
        const float high            = fminf(ceilf(yarn_corr_dim(beta_slow, rope_dim, rope_theta, orig_ctx)),
                                            static_cast<float>(rope_dim - 1));
        const float denom           = fmaxf(0.001f, high - low);
        const float y               = (static_cast<float>(pair_idx) - low) / denom;
        const float ramp_mix        = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        inv_freq = inv_freq_interp * (1.0f - ramp_mix) + inv_freq_extrap * ramp_mix;
    }

    const float angle = pos * inv_freq;
    __sincosf(angle, &out_sin, &out_cos);
}

// Grid: (num_heads + 1, batch_tokens)
//   blockIdx.x < num_heads  : xoay q_pe cua head blockIdx.x trong d_q_full
//   blockIdx.x == num_heads : xoay k_pe trong d_kv_a + luong tu hoa c_kv_norm FP8 + ghi vao KV Cache
__global__ void kernel_yarn_rope_and_mla_kv_write(
    float* __restrict__           d_q_full,
    float* __restrict__           d_kv_a,
    const float* __restrict__     d_c_kv_norm,
    __nv_fp8_e4m3* __restrict__   kv_c_fp8,
    __half* __restrict__          kv_c_scales,
    __half* __restrict__          kv_k_pe_fp16,
    int                           layer_idx,
    int                           max_seq_len,
    int                           past_len,
    int                           batch_tokens,
    int                           num_heads,
    int                           qk_nope_dim,
    int                           qk_rope_dim,
    int                           kv_lora_rank,
    float                         rope_theta,
    DeepSeekRopeScalingType       scale_type,
    float                         factor,
    int                           orig_ctx,
    float                         beta_fast,
    float                         beta_slow,
    const int32_t* __restrict__   d_pos_ids
) {
    const int b = blockIdx.y;
    if (b >= batch_tokens) return;

    const int   pos      = (d_pos_ids != nullptr) ? d_pos_ids[b] : (past_len + b);
    const int   half_dim = qk_rope_dim >> 1; // 32
    const int   qk_dim   = qk_nope_dim + qk_rope_dim; // 192

    if (blockIdx.x < num_heads) {
        const int h = blockIdx.x;
        const int i = threadIdx.x;
        if (i < half_dim) {
            float c = 1.0f, s = 0.0f;
            compute_yarn_cos_sin(
                i, qk_rope_dim, static_cast<float>(pos), rope_theta,
                scale_type, factor, orig_ctx, beta_fast, beta_slow, c, s
            );
            float* qp = d_q_full + (static_cast<size_t>(b) * num_heads + h) * qk_dim + qk_nope_dim;
            const float x0 = qp[2 * i];
            const float x1 = qp[2 * i + 1];
            qp[2 * i]     = x0 * c - x1 * s;
            qp[2 * i + 1] = x0 * s + x1 * c;
        }
        return;
    }

    // Block danh rieng cho k_pe RoPE + c_kv FP8 quantization + KV Cache write
    const int    kv_slot    = past_len + b;
    const size_t cache_slot = static_cast<size_t>(layer_idx) * max_seq_len + kv_slot;
    const int    kv_a_dim   = kv_lora_rank + qk_rope_dim;

    // 1) Xoay k_pe (Interleaved (2i, 2i+1)) va ghi thang k_pe_fp16 vao KV Cache
    if (threadIdx.x < half_dim) {
        const int i = threadIdx.x;
        float c = 1.0f, s = 0.0f;
        compute_yarn_cos_sin(
            i, qk_rope_dim, static_cast<float>(pos), rope_theta,
            scale_type, factor, orig_ctx, beta_fast, beta_slow, c, s
        );
        float*  kp      = d_kv_a + static_cast<size_t>(b) * kv_a_dim + kv_lora_rank;
        const float x0  = kp[2 * i];
        const float x1  = kp[2 * i + 1];
        const float y0  = x0 * c - x1 * s;
        const float y1  = x0 * s + x1 * c;
        kp[2 * i]       = y0;
        kp[2 * i + 1]   = y1;

        __half* k_dst   = kv_k_pe_fp16 + cache_slot * qk_rope_dim;
        k_dst[2 * i]     = __float2half_rn(y0);
        k_dst[2 * i + 1] = __float2half_rn(y1);
    }

    // 2) Tinh abs_max cua c_kv_norm [512] va luong tu hoa sang FP8 E4M3
    const float* c_src = d_c_kv_norm + static_cast<size_t>(b) * kv_lora_rank;
    float local_max = 0.0f;
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(c_src[d]));
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float s_max[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_max[wid] = local_max;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = blockDim.x >> 5;
        float m = (lane < num_warps) ? s_max[lane] : 0.0f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            const float  sc_raw = fmaxf(m / kFp8E4M3Max, 1e-6f);
            const __half sc_h   = __float2half_rn(sc_raw);
            kv_c_scales[cache_slot] = sc_h;
            s_max[0]                = 1.0f / __half2float(sc_h);
        }
    }
    __syncthreads();

    const float inv_scale = s_max[0];
    __nv_fp8_e4m3* c_dst  = kv_c_fp8 + cache_slot * kv_lora_rank;
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        const float q = fminf(fmaxf(c_src[d] * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
        c_dst[d] = __nv_fp8_e4m3(q);
    }
}

// ============================================================================
// MLA Weight Absorption (W_UK) & Value Projection (W_UV) Batched Kernels
// ============================================================================

// Small-batch (B < 8): q_abs[b, h_base + hc, d] = sum_{r=0}^{127} q_nope[b, h, r] * W_UK_fp16[hc, r, d]
//   - Fused layout (transposed_w == false): W_UK_fp16 is [H_chunk, qk_nope (128), kv_lora (512)]
//   - Split layout (transposed_w == true) : W_K_B_fp16 is [H_chunk, kv_lora (512), qk_nope (128)]
// Grid: (H_chunk, B), Block: 256 threads (moi thread tinh 2 chieu latent d = tid, tid + 256)
__global__ void kernel_mla_q_absorb_fp16(
    const float* __restrict__  d_q_full,     // [B, num_heads, qk_nope + qk_rope]
    const __half* __restrict__ d_w_uk_chunk, // [H_chunk, 128, 512] hoac [H_chunk, 512, 128]
    float* __restrict__        d_q_abs,      // [B, num_heads, kv_lora_rank]
    int                        h_base,
    int                        num_heads,
    int                        qk_nope_dim,
    int                        qk_head_dim,
    int                        kv_lora_rank,
    int                        split_layout
) {
    const int hc  = blockIdx.x;
    const int b   = blockIdx.y;
    const int h   = h_base + hc;
    const int tid = threadIdx.x;

    __shared__ float s_q_nope[128];
    if (tid < qk_nope_dim) {
        s_q_nope[tid] = d_q_full[(static_cast<size_t>(b) * num_heads + h) * qk_head_dim + tid];
    }
    __syncthreads();

    const __half* w_h = d_w_uk_chunk + static_cast<size_t>(hc) * qk_nope_dim * kv_lora_rank;
    float*        out = d_q_abs + (static_cast<size_t>(b) * num_heads + h) * kv_lora_rank;

    for (int d = tid; d < kv_lora_rank; d += blockDim.x) {
        float acc = 0.0f;
        if (!split_layout) {
            // W_UK[r, d] -> stride kv_lora_rank giua cac r
            const __half* col_ptr = w_h + d;
#pragma unroll 8
            for (int r = 0; r < qk_nope_dim; ++r) {
                acc = fmaf(s_q_nope[r], __half2float(__ldg(col_ptr + static_cast<size_t>(r) * kv_lora_rank)), acc);
            }
        } else {
            // W_K_B[d, r] -> lien tuc theo r
            const __half* row_ptr = w_h + static_cast<size_t>(d) * qk_nope_dim;
#pragma unroll 8
            for (int r = 0; r < qk_nope_dim; ++r) {
                acc = fmaf(s_q_nope[r], __half2float(__ldg(row_ptr + r)), acc);
            }
        }
        out[d] = acc;
    }
}

// Small-batch (B < 8): attn_out[b, h_base + hc, v] = sum_{d=0}^{511} W_UV_fp16[hc, v, d] * o_latent[b, h, d]
// Grid: (H_chunk, B), Block: 128 threads (moi thread phu trach 1 chieu v trong [0..127])
__global__ void kernel_mla_v_project_fp16(
    const float* __restrict__  d_o_latent,   // [B, num_heads, kv_lora_rank]
    const __half* __restrict__ d_w_uv_chunk, // [H_chunk, v_head_dim (128), kv_lora_rank (512)]
    float* __restrict__        d_attn_out,   // [B, num_heads, v_head_dim]
    int                        h_base,
    int                        num_heads,
    int                        v_head_dim,
    int                        kv_lora_rank
) {
    const int hc  = blockIdx.x;
    const int b   = blockIdx.y;
    const int h   = h_base + hc;
    const int tid = threadIdx.x;

    __shared__ float s_o[512];
    const float* o_src = d_o_latent + (static_cast<size_t>(b) * num_heads + h) * kv_lora_rank;
    for (int d = tid; d < kv_lora_rank; d += blockDim.x) {
        s_o[d] = o_src[d];
    }
    __syncthreads();

    if (tid < v_head_dim) {
        const __half* w_row = d_w_uv_chunk + (static_cast<size_t>(hc) * v_head_dim + tid) * kv_lora_rank;
        float acc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kv_lora_rank; ++d) {
            acc = fmaf(s_o[d], __half2float(__ldg(w_row + d)), acc);
        }
        d_attn_out[(static_cast<size_t>(b) * num_heads + h) * v_head_dim + tid] = acc;
    }
}

// Gather/Scatter helpers cho cublasGemmStridedBatchedEx khi B >= kMlaTcBatchThreshold
__global__ void kernel_pack_q_nope_chunk_fp16(
    const float* __restrict__ d_q_full,  // [B, num_heads, qk_head_dim]
    __half* __restrict__      d_dst,     // [H_chunk, B, qk_nope_dim]
    int                       h_base,
    int                       h_chunk,
    int                       B,
    int                       num_heads,
    int                       qk_nope_dim,
    int                       qk_head_dim
) {
    const int total = h_chunk * B * qk_nope_dim;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r  = idx % qk_nope_dim;
    const int t  = idx / qk_nope_dim;
    const int b  = t % B;
    const int hc = t / B;
    const int h  = h_base + hc;
    d_dst[idx]   = __float2half_rn(d_q_full[(static_cast<size_t>(b) * num_heads + h) * qk_head_dim + r]);
}

__global__ void kernel_unpack_q_abs_chunk(
    const float* __restrict__ d_src,     // [H_chunk, B, kv_lora_rank]
    float* __restrict__       d_q_abs,   // [B, num_heads, kv_lora_rank]
    int                       h_base,
    int                       h_chunk,
    int                       B,
    int                       num_heads,
    int                       kv_lora_rank
) {
    const int total = h_chunk * B * kv_lora_rank;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d  = idx % kv_lora_rank;
    const int t  = idx / kv_lora_rank;
    const int b  = t % B;
    const int hc = t / B;
    const int h  = h_base + hc;
    d_q_abs[(static_cast<size_t>(b) * num_heads + h) * kv_lora_rank + d] = d_src[idx];
}

__global__ void kernel_pack_o_latent_chunk_fp16(
    const float* __restrict__ d_o_latent, // [B, num_heads, kv_lora_rank]
    __half* __restrict__      d_dst,      // [H_chunk, B, kv_lora_rank]
    int                       h_base,
    int                       h_chunk,
    int                       B,
    int                       num_heads,
    int                       kv_lora_rank
) {
    const int total = h_chunk * B * kv_lora_rank;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d  = idx % kv_lora_rank;
    const int t  = idx / kv_lora_rank;
    const int b  = t % B;
    const int hc = t / B;
    const int h  = h_base + hc;
    d_dst[idx]   = __float2half_rn(d_o_latent[(static_cast<size_t>(b) * num_heads + h) * kv_lora_rank + d]);
}

__global__ void kernel_unpack_attn_out_chunk(
    const float* __restrict__ d_src,      // [H_chunk, B, v_head_dim]
    float* __restrict__       d_attn_out, // [B, num_heads, v_head_dim]
    int                       h_base,
    int                       h_chunk,
    int                       B,
    int                       num_heads,
    int                       v_head_dim
) {
    const int total = h_chunk * B * v_head_dim;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v  = idx % v_head_dim;
    const int t  = idx / v_head_dim;
    const int b  = t % B;
    const int hc = t / B;
    const int h  = h_base + hc;
    d_attn_out[(static_cast<size_t>(b) * num_heads + h) * v_head_dim + v] = d_src[idx];
}

// ============================================================================
// MLA Compressed Attention Kernel (Online Softmax, 8 warps = 256 threads/CTA)
//   - Grid: (num_heads = 128, batch_tokens = B)
//   - Doc truc tiep c_kv_fp8 [512] + c_kv_scales + k_pe_fp16 [64] (khong expand 128 heads!)
//   - Ho tro Causal Prefill/Decode va 256-bit Speculative Tree Mask
// ============================================================================
__global__ void kernel_mla_attention_fp8(
    const float* __restrict__         d_q_abs,
    const float* __restrict__         d_q_full,
    const __nv_fp8_e4m3* __restrict__ kv_c_fp8,
    const __half* __restrict__        kv_c_scales,
    const __half* __restrict__        kv_k_pe_fp16,
    float* __restrict__               d_o_latent,
    int                               layer_idx,
    int                               max_seq_len,
    int                               past_len,
    int                               batch_tokens,
    int                               num_heads,
    int                               qk_nope_dim,
    int                               qk_rope_dim,
    int                               kv_lora_rank,
    float                             softmax_scale,
    const uint64_t* __restrict__      d_tree_mask
) {
    const int h   = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int ln  = tid & 31;    // 0..31

    __shared__ float s_q_abs[512];
    __shared__ float s_q_pe[64];
    __shared__ float s_scores[8];
    __shared__ float s_scales[8];
    __shared__ float s_weights[8];
    __shared__ int   s_valid[8];
    __shared__ float s_alpha_old;
    __shared__ float s_m_max;
    __shared__ float s_l_sum;

    const int    qk_head_dim = qk_nope_dim + qk_rope_dim;
    const float* q_abs_src   = d_q_abs  + (static_cast<size_t>(b) * num_heads + h) * kv_lora_rank;
    const float* q_pe_src    = d_q_full + (static_cast<size_t>(b) * num_heads + h) * qk_head_dim + qk_nope_dim;

    for (int d = tid; d < kv_lora_rank; d += 256) {
        s_q_abs[d] = q_abs_src[d];
    }
    if (tid < qk_rope_dim) {
        s_q_pe[tid] = q_pe_src[tid];
    }
    if (tid == 0) {
        s_m_max = -FLT_MAX;
        s_l_sum = 0.0f;
    }
    __syncthreads();

    // Moi thread trong 256 threads giu 2 chieu cua o_latent [512] ngay trong thanh ghi!
    float o0 = 0.0f;
    float o1 = 0.0f;

    const int    total_kv   = past_len + batch_tokens;
    const size_t layer_base = static_cast<size_t>(layer_idx) * max_seq_len;

    for (int t0 = 0; t0 < total_kv; t0 += 8) {
        // 8 warps tinh song song 8 diem score cho t = t0 + wid
        const int t = t0 + wid;
        int valid = 0;
        if (t < total_kv) {
            if (d_tree_mask == nullptr) {
                valid = (t <= past_len + b) ? 1 : 0;
            } else if (t < past_len) {
                valid = 1;
            } else {
                const int j = t - past_len;
                valid = static_cast<int>((d_tree_mask[b * kDsTreeMaskWords + (j >> 6)] >> (j & 63)) & 1ULL);
            }
        }

        if (valid) {
            const size_t         slot   = layer_base + t;
            const __nv_fp8_e4m3* c_ptr  = kv_c_fp8 + slot * kv_lora_rank;
            const float          c_sc   = __half2float(__ldg(kv_c_scales + slot));
            const __half*        kp_ptr = kv_k_pe_fp16 + slot * qk_rope_dim;

            float dot_c = 0.0f;
            for (int d = ln; d < kv_lora_rank; d += 32) {
                dot_c = fmaf(s_q_abs[d], static_cast<float>(*(c_ptr + d)), dot_c);
            }
            dot_c = warp_reduce_sum(dot_c) * c_sc;

            float dot_pe = 0.0f;
            for (int d = ln; d < qk_rope_dim; d += 32) {
                dot_pe = fmaf(s_q_pe[d], __half2float(__ldg(kp_ptr + d)), dot_pe);
            }
            dot_pe = warp_reduce_sum(dot_pe);

            if (ln == 0) {
                s_scores[wid] = (dot_c + dot_pe) * softmax_scale;
                s_scales[wid] = c_sc;
                s_valid[wid]  = 1;
            }
        } else {
            if (ln == 0) {
                s_scores[wid] = -FLT_MAX;
                s_scales[wid] = 0.0f;
                s_valid[wid]  = 0;
            }
        }
        __syncthreads();

        // Thread 0 cap nhat Online Softmax cho ca tile 8 tokens
        if (tid == 0) {
            float m_tile = -FLT_MAX;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (s_valid[k]) {
                    m_tile = fmaxf(m_tile, s_scores[k]);
                }
            }
            if (m_tile > -0.5f * FLT_MAX) {
                const float m_old = s_m_max;
                const float m_new = fmaxf(m_old, m_tile);
                const float a_old = (s_l_sum > 0.0f) ? expf(m_old - m_new) : 0.0f;
                float l_add = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (s_valid[k]) {
                        const float p = expf(s_scores[k] - m_new);
                        s_weights[k]  = p * s_scales[k]; // Gop c_sc luon vao trong so cong don!
                        l_add        += p;
                    } else {
                        s_weights[k] = 0.0f;
                    }
                }
                s_alpha_old = a_old;
                s_m_max     = m_new;
                s_l_sum     = s_l_sum * a_old + l_add;
            } else {
                s_alpha_old = 1.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_weights[k] = 0.0f;
                }
            }
        }
        __syncthreads();

        const float a_old = s_alpha_old;
        o0 *= a_old;
        o1 *= a_old;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (s_valid[k]) {
                const float          wk    = s_weights[k];
                const __nv_fp8_e4m3* c_ptr = kv_c_fp8 + (layer_base + t0 + k) * kv_lora_rank;
                if (tid < kv_lora_rank) {
                    o0 = fmaf(wk, static_cast<float>(*(c_ptr + tid)), o0);
                }
                if (tid + 256 < kv_lora_rank) {
                    o1 = fmaf(wk, static_cast<float>(*(c_ptr + tid + 256)), o1);
                }
            }
        }
        __syncthreads();
    }

    const float inv_l = (s_l_sum > 0.0f) ? (1.0f / s_l_sum) : 0.0f;
    float* out_ptr    = d_o_latent + (static_cast<size_t>(b) * num_heads + h) * kv_lora_rank;
    if (tid < kv_lora_rank) {
        out_ptr[tid] = o0 * inv_l;
    }
    if (tid + 256 < kv_lora_rank) {
        out_ptr[tid + 256] = o1 * inv_l;
    }
}

// ============================================================================
// Nen in-place MLA Compressed KV Cache cho Speculative Tree (Chang 6)
// ============================================================================
__global__ void kernel_compact_mla_kv(
    __nv_fp8_e4m3* __restrict__  kv_c_fp8,
    __half* __restrict__         kv_c_scales,
    __half* __restrict__         kv_k_pe_fp16,
    int                          max_seq_len,
    int                          kv_lora_rank,
    int                          qk_rope_dim,
    int                          base_past_len,
    const int32_t* __restrict__  d_accepted_nodes,
    int                          num_accepted
) {
    const int layer = blockIdx.x;
    const int tid   = threadIdx.x;
    const size_t lbase = static_cast<size_t>(layer) * max_seq_len;

    // d_accepted_nodes da sap xep tang dan theo do sau (src_idx >= dst_idx) -> copy tuan tu an toan in-place
    for (int i = 0; i < num_accepted; ++i) {
        const int src_slot = base_past_len + d_accepted_nodes[i];
        const int dst_slot = base_past_len + i;
        if (src_slot != dst_slot) {
            const size_t s_abs = lbase + src_slot;
            const size_t d_abs = lbase + dst_slot;
            for (int d = tid; d < kv_lora_rank; d += blockDim.x) {
                kv_c_fp8[d_abs * kv_lora_rank + d] = kv_c_fp8[s_abs * kv_lora_rank + d];
            }
            for (int d = tid; d < qk_rope_dim; d += blockDim.x) {
                kv_k_pe_fp16[d_abs * qk_rope_dim + d] = kv_k_pe_fp16[s_abs * qk_rope_dim + d];
            }
            if (tid == 0) {
                kv_c_scales[d_abs] = kv_c_scales[s_abs];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// DeepSeek-V3 Router: F16 GEMV + Sigmoid + Bias + Group-Limited Top-8
// ============================================================================

__global__ void kernel_router_f16_gemv(
    const __half* __restrict__ d_router_f16, // [num_experts, hidden_dim]
    const float* __restrict__  d_ffn_norm,   // [B, hidden_dim]
    float* __restrict__        d_logits_out, // [B, num_experts]
    int                        batch_tokens,
    int                        hidden_dim,
    int                        num_experts
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int exp_id  = blockIdx.x * kGemvWarpsPerCta + warp_id;
    const int b       = blockIdx.y;
    if (exp_id >= num_experts || b >= batch_tokens) return;

    const __half* w_row = d_router_f16 + static_cast<size_t>(exp_id) * hidden_dim;
    const float*  x_row = d_ffn_norm   + static_cast<size_t>(b) * hidden_dim;

    float acc = 0.0f;
    for (int col = lane; col < hidden_dim; col += 32) {
        acc = fmaf(__half2float(__ldg(w_row + col)), __ldg(x_row + col), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        d_logits_out[static_cast<size_t>(b) * num_experts + exp_id] = acc;
    }
}

// 1 Block (256 threads) / 1 token b -> chon chinh xac Group-Limited Top-8 cua DeepSeek-V3-0324
__global__ void kernel_router_group_limited_topk(
    const float* __restrict__ d_logits,       // [B, num_experts]
    const float* __restrict__ d_router_bias,  // [num_experts] (co the nullptr)
    int32_t* __restrict__     d_topk_ids,     // [B, top_k]
    float* __restrict__       d_topk_weights, // [B, top_k]
    int                       batch_tokens,
    int                       num_experts,
    int                       top_k,
    int                       n_group,
    int                       topk_group,
    float                     routed_scale,
    int                       norm_weights,
    int                       is_sigmoid
) {
    const int b = blockIdx.x;
    if (b >= batch_tokens) return;

    const int tid = threadIdx.x;
    __shared__ float   s_scores[256];       // s = sigmoid(z) hoac softmax(z) (KHONG bias)
    __shared__ float   s_choice[256];       // s_bias = s + bias (dung de chon group & top-k)
    __shared__ float   s_group_score[32];   // toi da 32 groups (DeepSeek-V3 = 8)
    __shared__ uint8_t s_group_keep[32];

    const float* z_row = d_logits + static_cast<size_t>(b) * num_experts;

    if (is_sigmoid) {
        if (tid < num_experts) {
            const float z = z_row[tid];
            const float s = 1.0f / (1.0f + expf(-z));
            const float bi = (d_router_bias != nullptr) ? d_router_bias[tid] : 0.0f;
            s_scores[tid] = s;
            s_choice[tid] = s + bi;
        }
        __syncthreads();
    } else {
        // Softmax fallback
        float z = (tid < num_experts) ? z_row[tid] : -FLT_MAX;
        float m = warp_reduce_max(z);
        __shared__ float s_wmax[8];
        if ((tid & 31) == 0) s_wmax[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            float gm = -FLT_MAX;
            for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_wmax[w]);
            s_wmax[0] = gm;
        }
        __syncthreads();
        float ex = (tid < num_experts) ? expf(z - s_wmax[0]) : 0.0f;
        float sm = warp_reduce_sum(ex);
        if ((tid & 31) == 0) s_wmax[tid >> 5] = sm;
        __syncthreads();
        if (tid == 0) {
            float gs = 0.0f;
            for (int w = 0; w < 8; ++w) gs += s_wmax[w];
            s_wmax[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        }
        __syncthreads();
        if (tid < num_experts) {
            const float s  = ex * s_wmax[0];
            const float bi = (d_router_bias != nullptr) ? d_router_bias[tid] : 0.0f;
            s_scores[tid]  = s;
            s_choice[tid]  = s + bi;
        }
        __syncthreads();
    }

    // 1) Cham diem moi nhom bang tong 2 gia tri s_choice lon nhat trong nhom (moi nhom 32 experts)
    const int eff_groups      = (n_group > 0 && n_group <= 32 && (num_experts % n_group) == 0) ? n_group : 1;
    const int eff_topk_group  = (topk_group > 0 && topk_group < eff_groups) ? topk_group : eff_groups;
    const int exps_per_group  = num_experts / eff_groups;

    if (tid < eff_groups) {
        const int g_start = tid * exps_per_group;
        float top1 = -FLT_MAX;
        float top2 = -FLT_MAX;
        for (int i = 0; i < exps_per_group; ++i) {
            const float v = s_choice[g_start + i];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        s_group_score[tid] = (exps_per_group >= 2) ? (top1 + top2) : top1;
        s_group_keep[tid]  = 0U;
    }
    __syncthreads();

    // 2) Chon topk_group (4) nhom co diem cao nhat -> chon Top-8 theo s_choice -> lay trong so goc s_scores
    if (tid == 0) {
        if (eff_topk_group >= eff_groups) {
            for (int g = 0; g < eff_groups; ++g) s_group_keep[g] = 1U;
        } else {
            for (int k = 0; k < eff_topk_group; ++k) {
                int   best_g = -1;
                float best_s = -FLT_MAX;
                for (int g = 0; g < eff_groups; ++g) {
                    if (!s_group_keep[g] && s_group_score[g] > best_s) {
                        best_s = s_group_score[g];
                        best_g = g;
                    }
                }
                if (best_g >= 0) {
                    s_group_keep[best_g] = 1U;
                }
            }
        }

        // Mask toan bo expert thuoc cac nhom bi loai
        for (int e = 0; e < num_experts; ++e) {
            const int g = e / exps_per_group;
            if (!s_group_keep[g]) {
                s_choice[e] = -FLT_MAX;
            }
        }

        int32_t* out_ids = d_topk_ids     + static_cast<size_t>(b) * top_k;
        float*   out_w   = d_topk_weights + static_cast<size_t>(b) * top_k;

        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   best_e = 0;
            float best_v = -FLT_MAX;
            for (int e = 0; e < num_experts; ++e) {
                const float v = s_choice[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            s_choice[best_e] = -FLT_MAX;
            out_ids[k]       = best_e;
            const float w0   = s_scores[best_e]; // Trong so goc KHONG bias!
            out_w[k]         = w0;
            sum_w           += w0;
        }

        const float denom = norm_weights ? (sum_w + 1e-20f) : 1.0f;
        const float mult  = routed_scale / denom;
        for (int k = 0; k < top_k; ++k) {
            out_w[k] *= mult;
        }
    }
}

// Helper goi kernel_quant256_gemv_batch theo dung B_MAX nho nhat de toi uu thanh ghi
template <int QTYPE>
bool dispatch_q256_by_batch(
    const void*                             d_W,
    const float*                            d_X,
    float*                                  d_Y,
    const vortex::kernels::IqGridTablePtrs& grids,
    int                                     out_rows,
    int                                     in_cols,
    int                                     batch_tokens,
    int                                     y_row_stride,
    float                                   alpha,
    bool                                    add_residual,
    cudaStream_t                            stream
) {
    const size_t blk_bytes = static_cast<size_t>(vortex::moe::moe_quant_block_bytes(QTYPE));
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(QTYPE, static_cast<uint64_t>(in_cols)));
    const int    threads   = kGemvWarpsPerCta * 32;
    const int    blocks    = (out_rows + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    const int    add_flag  = add_residual ? 1 : 0;

    int b0 = 0;
    while (b0 < batch_tokens) {
        const int rem = batch_tokens - b0;
        const float* x_sub = d_X + static_cast<size_t>(b0) * in_cols;
        float*       y_sub = d_Y + static_cast<size_t>(b0) * y_row_stride;

        if (rem == 1) {
            kernel_quant256_gemv_batch<QTYPE, 1><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(d_W), x_sub, y_sub, grids,
                out_rows, in_cols, 1, y_row_stride, row_bytes, blk_bytes, alpha, add_flag
            );
            b0 += 1;
        } else if (rem <= 4) {
            kernel_quant256_gemv_batch<QTYPE, 4><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(d_W), x_sub, y_sub, grids,
                out_rows, in_cols, rem, y_row_stride, row_bytes, blk_bytes, alpha, add_flag
            );
            b0 += rem;
        } else {
            const int step = (rem < kMaxMicroBatch) ? rem : kMaxMicroBatch;
            kernel_quant256_gemv_batch<QTYPE, kMaxMicroBatch><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(d_W), x_sub, y_sub, grids,
                out_rows, in_cols, step, y_row_stride, row_bytes, blk_bytes, alpha, add_flag
            );
            b0 += step;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int QTYPE>
bool dispatch_qsmall_by_batch(
    const void*                             d_W,
    const float*                            d_X,
    float*                                  d_Y,
    const vortex::kernels::IqGridTablePtrs& grids,
    int                                     out_rows,
    int                                     in_cols,
    int                                     batch_tokens,
    int                                     y_row_stride,
    float                                   alpha,
    bool                                    add_residual,
    cudaStream_t                            stream
) {
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(QTYPE, static_cast<uint64_t>(in_cols)));
    const int    threads   = kGemvWarpsPerCta * 32;
    const int    blocks    = (out_rows + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    const int    add_flag  = add_residual ? 1 : 0;

    int b0 = 0;
    while (b0 < batch_tokens) {
        const int rem = batch_tokens - b0;
        const float* x_sub = d_X + static_cast<size_t>(b0) * in_cols;
        float*       y_sub = d_Y + static_cast<size_t>(b0) * y_row_stride;

        if (rem == 1) {
            kernel_quant_small_gemv_batch<QTYPE, 1><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(d_W), x_sub, y_sub, grids,
                out_rows, in_cols, 1, y_row_stride, row_bytes, alpha, add_flag
            );
            b0 += 1;
        } else {
            const int step = (rem < kMaxMicroBatch) ? rem : kMaxMicroBatch;
            kernel_quant_small_gemv_batch<QTYPE, kMaxMicroBatch><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(d_W), x_sub, y_sub, grids,
                out_rows, in_cols, step, y_row_stride, row_bytes, alpha, add_flag
            );
            b0 += step;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace

// ============================================================================
// Public API Implementations: MLA KV Cache Management
// ============================================================================

bool allocate_mla_kv_cache(
    const DeepSeekV3Config& cfg,
    int                     max_seq_len,
    DeepSeekMlaKvCacheView& out_cache,
    std::string&            out_error
) {
    free_mla_kv_cache(out_cache);
    out_error.clear();

    if (max_seq_len <= 0 || cfg.num_layers == 0U) {
        out_error = "Thong so max_seq_len hoac num_layers khong hop le cho MLA KV Cache.";
        return false;
    }

    const size_t slots     = static_cast<size_t>(cfg.num_layers) * static_cast<size_t>(max_seq_len);
    const size_t c_bytes   = slots * cfg.kv_lora_rank * sizeof(__nv_fp8_e4m3);
    const size_t sc_bytes  = slots * sizeof(__half);
    const size_t kpe_bytes = slots * cfg.qk_rope_head_dim * sizeof(__half);

    cudaError_t err = cudaMalloc(&out_cache.c_kv_fp8, c_bytes);
    if (err != cudaSuccess) {
        out_error = std::string("cudaMalloc MLA c_kv_fp8 that bai: ") + cudaGetErrorString(err);
        free_mla_kv_cache(out_cache);
        return false;
    }
    err = cudaMalloc(&out_cache.c_kv_scales, sc_bytes);
    if (err != cudaSuccess) {
        out_error = std::string("cudaMalloc MLA c_kv_scales that bai: ") + cudaGetErrorString(err);
        free_mla_kv_cache(out_cache);
        return false;
    }
    err = cudaMalloc(&out_cache.k_pe_fp16, kpe_bytes);
    if (err != cudaSuccess) {
        out_error = std::string("cudaMalloc MLA k_pe_fp16 that bai: ") + cudaGetErrorString(err);
        free_mla_kv_cache(out_cache);
        return false;
    }

    cudaMemset(out_cache.c_kv_fp8,    0, c_bytes);
    cudaMemset(out_cache.c_kv_scales, 0, sc_bytes);
    cudaMemset(out_cache.k_pe_fp16,   0, kpe_bytes);

    out_cache.num_layers       = static_cast<int>(cfg.num_layers);
    out_cache.max_seq_len      = max_seq_len;
    out_cache.kv_lora_rank     = static_cast<int>(cfg.kv_lora_rank);
    out_cache.qk_rope_head_dim = static_cast<int>(cfg.qk_rope_head_dim);
    return true;
}

void free_mla_kv_cache(DeepSeekMlaKvCacheView& cache) noexcept {
    if (cache.c_kv_fp8 != nullptr)    { cudaFree(cache.c_kv_fp8);    cache.c_kv_fp8    = nullptr; }
    if (cache.c_kv_scales != nullptr) { cudaFree(cache.c_kv_scales); cache.c_kv_scales = nullptr; }
    if (cache.k_pe_fp16 != nullptr)   { cudaFree(cache.k_pe_fp16);   cache.k_pe_fp16   = nullptr; }
    cache.num_layers  = 0;
    cache.max_seq_len = 0;
}

bool compact_deepseek_mla_kv_cache(
    const DeepSeekMlaKvCacheView& kv_cache,
    int                           base_past_len,
    const int32_t*                d_accepted_nodes,
    int                           num_accepted,
    cudaStream_t                  stream
) {
    if (!kv_cache.is_valid() || num_accepted <= 0 || d_accepted_nodes == nullptr) {
        return num_accepted == 0;
    }
    kernel_compact_mla_kv<<<kv_cache.num_layers, 256, 0, stream>>>(
        kv_cache.c_kv_fp8,
        kv_cache.c_kv_scales,
        kv_cache.k_pe_fp16,
        kv_cache.max_seq_len,
        kv_cache.kv_lora_rank,
        kv_cache.qk_rope_head_dim,
        base_past_len,
        d_accepted_nodes,
        num_accepted
    );
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Public API Implementations: Primitive Kernels
// ============================================================================

bool launch_ds_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    int          rows,
    int          dim,
    float        eps,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0 || d_x == nullptr || d_weight == nullptr || d_out == nullptr) {
        return false;
    }
    kernel_rmsnorm<<<rows, 256, 0, stream>>>(d_x, d_weight, d_out, rows, dim, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_fp32_to_fp16(
    const float* d_in,
    __half*      d_out,
    int          num_elems,
    cudaStream_t stream
) {
    if (num_elems <= 0) return true;
    const int blocks = (num_elems + 255) / 256;
    kernel_fp32_to_fp16<<<blocks, 256, 0, stream>>>(d_in, d_out, num_elems);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_fp16_to_fp32(
    const __half* d_in,
    float*        d_out,
    int           num_elems,
    cudaStream_t  stream
) {
    if (num_elems <= 0) return true;
    const int blocks = (num_elems + 255) / 256;
    kernel_fp16_to_fp32<<<blocks, 256, 0, stream>>>(d_in, d_out, num_elems);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_swiglu_inplace(
    float*       d_gate,
    const float* d_up,
    int          num_elems,
    cudaStream_t stream
) {
    if (num_elems <= 0) return true;
    const int blocks = (num_elems + 255) / 256;
    kernel_swiglu_inplace<<<blocks, 256, 0, stream>>>(d_gate, d_up, num_elems);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_yarn_rope_and_mla_kv_write(
    float*                        d_q_full,
    float*                        d_kv_a,
    const float*                  d_c_kv_norm,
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
    const int32_t*                d_pos_ids,
    cudaStream_t                  stream
) {
    if (!kv_cache.is_valid() || batch_tokens <= 0 || past_len + batch_tokens > kv_cache.max_seq_len) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(num_heads + 1), static_cast<unsigned int>(batch_tokens));
    kernel_yarn_rope_and_mla_kv_write<<<grid, 256, 0, stream>>>(
        d_q_full,
        d_kv_a,
        d_c_kv_norm,
        kv_cache.c_kv_fp8,
        kv_cache.c_kv_scales,
        kv_cache.k_pe_fp16,
        layer_idx,
        kv_cache.max_seq_len,
        past_len,
        batch_tokens,
        num_heads,
        qk_nope_dim,
        qk_rope_dim,
        kv_lora_rank,
        rope_theta,
        yarn.type,
        yarn.factor,
        static_cast<int>(yarn.original_context_length),
        yarn.beta_fast,
        yarn.beta_slow,
        d_pos_ids
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_mla_attention_fp8(
    const float*                     d_q_abs,
    const float*                     d_q_full,
    const DeepSeekMlaKvCacheView&    kv_cache,
    float*                           d_o_latent,
    int                              layer_idx,
    int                              past_len,
    int                              batch_tokens,
    int                              num_heads,
    int                              qk_nope_dim,
    int                              qk_rope_dim,
    int                              kv_lora_rank,
    float                            softmax_scale,
    const DeepSeekTreeAttentionMeta* tree_meta,
    cudaStream_t                     stream
) {
    if (!kv_cache.is_valid() || batch_tokens <= 0 || kv_lora_rank > 512 || qk_rope_dim > 64) {
        return false;
    }
    const dim3      grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch_tokens));
    const uint64_t* d_mask = (tree_meta != nullptr) ? tree_meta->d_tree_mask : nullptr;
    kernel_mla_attention_fp8<<<grid, 256, 0, stream>>>(
        d_q_abs,
        d_q_full,
        kv_cache.c_kv_fp8,
        kv_cache.c_kv_scales,
        kv_cache.k_pe_fp16,
        d_o_latent,
        layer_idx,
        kv_cache.max_seq_len,
        past_len,
        batch_tokens,
        num_heads,
        qk_nope_dim,
        qk_rope_dim,
        kv_lora_rank,
        softmax_scale,
        d_mask
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_router_group_limited_topk(
    const __half*      d_router_f16,
    const float*       d_router_bias,
    const float*       d_ffn_norm,
    float*             d_logits_out,
    int32_t*           d_topk_ids_out,
    float*             d_topk_w_out,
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
) {
    if (d_router_f16 == nullptr || d_ffn_norm == nullptr || d_logits_out == nullptr ||
        d_topk_ids_out == nullptr || d_topk_w_out == nullptr ||
        batch_tokens <= 0 || num_experts <= 0 || num_experts > 256 || top_k <= 0) {
        return false;
    }

    const int  gemv_threads = kGemvWarpsPerCta * 32;
    const dim3 gemv_grid(
        static_cast<unsigned int>((num_experts + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta),
        static_cast<unsigned int>(batch_tokens)
    );
    kernel_router_f16_gemv<<<gemv_grid, gemv_threads, 0, stream>>>(
        d_router_f16, d_ffn_norm, d_logits_out, batch_tokens, hidden_dim, num_experts
    );
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    kernel_router_group_limited_topk<<<batch_tokens, 256, 0, stream>>>(
        d_logits_out,
        d_router_bias,
        d_topk_ids_out,
        d_topk_w_out,
        batch_tokens,
        num_experts,
        top_k,
        n_group,
        topk_group,
        routed_scale,
        norm_weights ? 1 : 0,
        (gating_func == DeepSeekGatingFunc::kSigmoid) ? 1 : 0
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_quant_gemv_batch(
    uint8_t      quant_type,
    const void*  d_W,
    const float* d_X,
    float*       d_Y,
    int          out_rows,
    int          in_cols,
    int          batch_tokens,
    int          y_row_stride,
    float        alpha,
    bool         add_residual,
    cudaStream_t stream
) {
    if (d_W == nullptr || d_X == nullptr || d_Y == nullptr ||
        out_rows <= 0 || in_cols <= 0 || batch_tokens <= 0 || y_row_stride < out_rows) {
        return false;
    }

    const auto& grids = vortex::kernels::get_iq_grids_device();

    switch (quant_type) {
        case vortex::moe::kQuantIQ1_M:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ1_M>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ1_S:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ1_S>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ2_XXS:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ2_XXS>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ2_XS:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ2_XS>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ2_S:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ2_S>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ3_XXS:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ3_XXS>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ3_S:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ3_S>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ4_XS:
            return dispatch_q256_by_batch<vortex::moe::kQuantIQ4_XS>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ2_K:
            return dispatch_q256_by_batch<vortex::moe::kQuantQ2_K>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ3_K:
            return dispatch_q256_by_batch<vortex::moe::kQuantQ3_K>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ4_K:
            return dispatch_q256_by_batch<vortex::moe::kQuantQ4_K>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ5_K:
            return dispatch_q256_by_batch<vortex::moe::kQuantQ5_K>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ6_K:
            return dispatch_q256_by_batch<vortex::moe::kQuantQ6_K>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ4_0:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantQ4_0>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantQ8_0:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantQ8_0>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantIQ4_NL:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantIQ4_NL>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantF16:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantF16>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantBF16:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantBF16>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        case vortex::moe::kQuantF32:
            return dispatch_qsmall_by_batch<vortex::moe::kQuantF32>(d_W, d_X, d_Y, grids, out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream);
        default:
            return false;
    }
}

bool launch_ds_dequant_rows_to_fp16(
    uint8_t      quant_type,
    const void*  d_W,
    __half*      d_out_fp16,
    int          num_rows,
    int          in_cols,
    cudaStream_t stream
) {
    if (d_W == nullptr || d_out_fp16 == nullptr || num_rows <= 0 || in_cols <= 0) {
        return false;
    }
    const size_t blk_elems = static_cast<size_t>(vortex::moe::moe_quant_block_elems(quant_type));
    const size_t blk_bytes = static_cast<size_t>(vortex::moe::moe_quant_block_bytes(quant_type));
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(quant_type, static_cast<uint64_t>(in_cols)));
    if (blk_elems == 0ULL || row_bytes == 0ULL) {
        return false;
    }

    const auto& grids   = vortex::kernels::get_iq_grids_device();
    const int   threads = kGemvWarpsPerCta * 32;
    const int   blocks  = (num_rows + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    kernel_dequant_strided_rows<__half><<<blocks, threads, 0, stream>>>(
        quant_type,
        static_cast<const uint8_t*>(d_W),
        d_out_fp16,
        grids,
        1,
        num_rows,
        in_cols,
        row_bytes,
        0ULL,
        blk_bytes,
        static_cast<int>(blk_elems)
    );
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ds_dequant_single_row_to_fp32(
    uint8_t      quant_type,
    const void*  d_quant_row,
    int          cols,
    float*       d_out_fp32,
    cudaStream_t stream
) {
    if (d_quant_row == nullptr || d_out_fp32 == nullptr || cols <= 0) {
        return false;
    }
    const size_t blk_elems = static_cast<size_t>(vortex::moe::moe_quant_block_elems(quant_type));
    const size_t blk_bytes = static_cast<size_t>(vortex::moe::moe_quant_block_bytes(quant_type));
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(quant_type, static_cast<uint64_t>(cols)));
    if (blk_elems == 0ULL || row_bytes == 0ULL) {
        return false;
    }

    const auto& grids = vortex::kernels::get_iq_grids_device();
    kernel_dequant_strided_rows<float><<<1, kGemvWarpsPerCta * 32, 0, stream>>>(
        quant_type,
        static_cast<const uint8_t*>(d_quant_row),
        d_out_fp32,
        grids,
        1,
        1,
        cols,
        row_bytes,
        0ULL,
        blk_bytes,
        static_cast<int>(blk_elems)
    );
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// DeepSeekV3LayerKernels Implementation
// ============================================================================

DeepSeekV3LayerKernels::DeepSeekV3LayerKernels() = default;

DeepSeekV3LayerKernels::~DeepSeekV3LayerKernels() {
    free_workspace();
}

void DeepSeekV3LayerKernels::free_workspace() noexcept {
    if (cublas_handle_ != nullptr) {
        cublasDestroy(cublas_handle_);
        cublas_handle_ = nullptr;
    }
    if (d_workspace_raw_ != nullptr) {
        cudaFree(d_workspace_raw_);
        d_workspace_raw_ = nullptr;
    }

    d_norm_          = nullptr;
    d_tc_act_fp16_   = nullptr;
    d_tc_w_tile_     = nullptr;
    d_router_logits_ = nullptr;
    d_topk_ids_      = nullptr;
    d_topk_weights_  = nullptr;
    d_aliased_pool_  = nullptr;
    d_q_a_           = nullptr;
    d_q_full_        = nullptr;
    d_kv_a_          = nullptr;
    d_c_kv_norm_     = nullptr;
    d_q_abs_         = nullptr;
    d_o_latent_      = nullptr;
    d_attn_out_      = nullptr;
    d_mla_tc_a_      = nullptr;
    d_mla_tc_c_      = nullptr;
    d_dense_gate_    = nullptr;
    d_dense_up_      = nullptr;
    d_exp_in_        = nullptr;
    d_exp_gate_      = nullptr;
    d_exp_up_        = nullptr;
    d_exp_down_      = nullptr;

    workspace_bytes_ = 0ULL;
    max_batch_       = 0;
    initialized_     = false;
}

bool DeepSeekV3LayerKernels::init(
    const DeepSeekV3Config& cfg,
    int                     max_batch_tokens,
    std::string&            out_error
) {
    free_workspace();
    out_error.clear();

    if (max_batch_tokens <= 0 || max_batch_tokens > kMaxDsBatchTokens) {
        out_error = "max_batch_tokens khong hop le (1..256).";
        return false;
    }

    // Khoi tao truoc bang tra cuu IQ-Quants tren VRAM (33.6 KiB, an toan 1 lan)
    const auto& iq_grids = vortex::kernels::get_iq_grids_device();
    if (iq_grids.iq1s_grid == nullptr) {
        out_error = "Khong the khoi tao bang tra cuu IQ grids tren VRAM.";
        return false;
    }

    if (cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
        out_error = "cublasCreate that bai cho DeepSeekV3LayerKernels.";
        free_workspace();
        return false;
    }
    cublasSetMathMode(cublas_handle_, CUBLAS_TENSOR_OP_MATH);

    cfg_       = cfg;
    max_batch_ = max_batch_tokens;

    const size_t B           = static_cast<size_t>(max_batch_tokens);
    const size_t hidden      = cfg.hidden_dim;
    const size_t dense_inter = cfg.dense_inter_dim;
    const size_t moe_inter   = cfg.moe_inter_dim;
    const size_t n_heads     = cfg.num_heads;
    const size_t q_lora      = (cfg.q_lora_rank > 0U) ? cfg.q_lora_rank : hidden;
    const size_t kv_lora     = cfg.kv_lora_rank;
    const size_t qk_dim      = cfg.qk_head_dim();
    const size_t v_dim       = cfg.v_head_dim;
    const size_t kv_a_dim    = cfg.kv_compressed_dim();
    const size_t n_exps      = cfg.num_experts;
    const size_t top_k       = cfg.top_k_experts;
    const size_t max_tc_cols = std::max({ hidden, dense_inter, n_heads * v_dim, q_lora });

    auto align256 = [](size_t v) -> size_t {
        return static_cast<size_t>(vortex::moe::align_up_u64(v, 256ULL));
    };

    // 1. Tinh kich thuoc cac vung non-aliased
    size_t cur = 0ULL;
    const size_t off_norm       = cur; cur += align256(B * hidden * sizeof(float));
    const size_t off_tc_act     = cur; cur += align256(B * max_tc_cols * sizeof(__half));
    const size_t off_tc_w_tile  = cur; cur += align256(kWeightTileHalfs * sizeof(__half));
    const size_t off_r_logits   = cur; cur += align256(B * n_exps * sizeof(float));
    const size_t off_topk_ids   = cur; cur += align256(B * top_k * sizeof(int32_t));
    const size_t off_topk_w     = cur; cur += align256(B * top_k * sizeof(float));

    // 2. Tinh kich thuoc Aliased Pool = max(Phase A MLA, Phase B Dense FFN, Phase C MoE Expert)
    size_t mla_cur = 0ULL;
    const size_t a_q_a       = mla_cur; mla_cur += align256(B * q_lora * sizeof(float));
    const size_t a_q_full    = mla_cur; mla_cur += align256(B * n_heads * qk_dim * sizeof(float));
    const size_t a_kv_a      = mla_cur; mla_cur += align256(B * kv_a_dim * sizeof(float));
    const size_t a_c_kv_norm = mla_cur; mla_cur += align256(B * kv_lora * sizeof(float));
    const size_t a_q_abs     = mla_cur; mla_cur += align256(B * n_heads * kv_lora * sizeof(float));
    const size_t a_o_latent  = mla_cur; mla_cur += align256(B * n_heads * kv_lora * sizeof(float));
    const size_t a_attn_out  = mla_cur; mla_cur += align256(B * n_heads * v_dim * sizeof(float));
    const size_t a_mla_tc_a  = mla_cur; mla_cur += align256(static_cast<size_t>(kMlaHeadChunk) * B * kv_lora * sizeof(__half));
    const size_t a_mla_tc_c  = mla_cur; mla_cur += align256(static_cast<size_t>(kMlaHeadChunk) * B * kv_lora * sizeof(float));

    size_t dense_cur = 0ULL;
    const size_t b_dense_gate = dense_cur; dense_cur += align256(B * dense_inter * sizeof(float));
    const size_t b_dense_up   = dense_cur; dense_cur += align256(B * dense_inter * sizeof(float));

    size_t moe_cur = 0ULL;
    const size_t c_exp_in   = moe_cur; moe_cur += align256(B * hidden * sizeof(float));
    const size_t c_exp_gate = moe_cur; moe_cur += align256(B * moe_inter * sizeof(float));
    const size_t c_exp_up   = moe_cur; moe_cur += align256(B * moe_inter * sizeof(float));
    const size_t c_exp_down = moe_cur; moe_cur += align256(B * hidden * sizeof(float));

    const size_t aliased_bytes = std::max({ mla_cur, dense_cur, moe_cur });
    const size_t off_aliased   = cur;
    cur += align256(aliased_bytes);

    const cudaError_t cu_err = cudaMalloc(&d_workspace_raw_, cur);
    if (cu_err != cudaSuccess) {
        out_error = std::string("cudaMalloc DeepSeekV3LayerKernels workspace that bai: ") + cudaGetErrorString(cu_err);
        free_workspace();
        return false;
    }
    workspace_bytes_ = cur;

    auto* base       = static_cast<uint8_t*>(d_workspace_raw_);
    d_norm_          = reinterpret_cast<float*>(base + off_norm);
    d_tc_act_fp16_   = reinterpret_cast<__half*>(base + off_tc_act);
    d_tc_w_tile_     = reinterpret_cast<__half*>(base + off_tc_w_tile);
    d_router_logits_ = reinterpret_cast<float*>(base + off_r_logits);
    d_topk_ids_      = reinterpret_cast<int32_t*>(base + off_topk_ids);
    d_topk_weights_  = reinterpret_cast<float*>(base + off_topk_w);

    d_aliased_pool_  = base + off_aliased;
    d_q_a_           = reinterpret_cast<float*>(d_aliased_pool_ + a_q_a);
    d_q_full_        = reinterpret_cast<float*>(d_aliased_pool_ + a_q_full);
    d_kv_a_          = reinterpret_cast<float*>(d_aliased_pool_ + a_kv_a);
    d_c_kv_norm_     = reinterpret_cast<float*>(d_aliased_pool_ + a_c_kv_norm);
    d_q_abs_         = reinterpret_cast<float*>(d_aliased_pool_ + a_q_abs);
    d_o_latent_      = reinterpret_cast<float*>(d_aliased_pool_ + a_o_latent);
    d_attn_out_      = reinterpret_cast<float*>(d_aliased_pool_ + a_attn_out);
    d_mla_tc_a_      = reinterpret_cast<__half*>(d_aliased_pool_ + a_mla_tc_a);
    d_mla_tc_c_      = reinterpret_cast<float*>(d_aliased_pool_ + a_mla_tc_c);

    d_dense_gate_    = reinterpret_cast<float*>(d_aliased_pool_ + b_dense_gate);
    d_dense_up_      = reinterpret_cast<float*>(d_aliased_pool_ + b_dense_up);

    d_exp_in_        = reinterpret_cast<float*>(d_aliased_pool_ + c_exp_in);
    d_exp_gate_      = reinterpret_cast<float*>(d_aliased_pool_ + c_exp_gate);
    d_exp_up_        = reinterpret_cast<float*>(d_aliased_pool_ + c_exp_up);
    d_exp_down_      = reinterpret_cast<float*>(d_aliased_pool_ + c_exp_down);

    initialized_ = true;
    return true;
}

bool DeepSeekV3LayerKernels::gemm_tensorcore_tiled(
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
) {
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(quant_type, static_cast<uint64_t>(in_cols)));
    if (row_bytes == 0ULL) {
        return false;
    }

    const int max_tile_rows = static_cast<int>(kWeightTileHalfs / static_cast<size_t>(in_cols));
    if (max_tile_rows <= 0) {
        return false;
    }

    if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    const float   beta   = add_residual ? 1.0f : 0.0f;
    const auto*   w_base = static_cast<const uint8_t*>(d_W);

    for (int row0 = 0; row0 < out_rows; row0 += max_tile_rows) {
        const int tile_rows = std::min(max_tile_rows, out_rows - row0);
        if (!launch_ds_dequant_rows_to_fp16(
                quant_type,
                w_base + static_cast<size_t>(row0) * row_bytes,
                d_tc_w_tile_,
                tile_rows,
                in_cols,
                stream)) {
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
            d_Y_fp32 + row0,
            CUDA_R_32F,
            y_row_stride,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

bool DeepSeekV3LayerKernels::gemm_dispatch(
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
) {
    if (batch_tokens < kTensorCoreBatchThreshold) {
        return launch_ds_quant_gemv_batch(
            quant_type, d_W, d_X_fp32, d_Y_fp32,
            out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream
        );
    }
    if (!launch_ds_fp32_to_fp16(d_X_fp32, d_tc_act_fp16_, batch_tokens * in_cols, stream)) {
        return false;
    }
    return gemm_tensorcore_tiled(
        quant_type, d_W, d_tc_act_fp16_, d_Y_fp32,
        out_rows, in_cols, batch_tokens, y_row_stride, alpha, add_residual, stream
    );
}

bool DeepSeekV3LayerKernels::run_mla_q_absorb(
    const DeepSeekLayerHotView& hot_w,
    int                         batch_tokens,
    cudaStream_t                stream
) {
    const int num_heads   = static_cast<int>(cfg_.num_heads);
    const int qk_nope_dim = static_cast<int>(cfg_.qk_nope_head_dim);
    const int qk_head_dim = static_cast<int>(cfg_.qk_head_dim());
    const int kv_lora     = static_cast<int>(cfg_.kv_lora_rank);
    const int v_dim       = static_cast<int>(cfg_.v_head_dim);

    const bool    split     = hot_w.has_split_kv_b;
    const uint8_t qtype     = split ? hot_w.qtype_k_b : hot_w.qtype_kv_b;
    const auto*   w_src     = static_cast<const uint8_t*>(split ? hot_w.d_k_b : hot_w.d_kv_b);
    const int     deq_cols  = split ? qk_nope_dim : kv_lora;
    const int     deq_rows  = split ? kv_lora : qk_nope_dim;

    const size_t blk_elems = static_cast<size_t>(vortex::moe::moe_quant_block_elems(qtype));
    const size_t blk_bytes = static_cast<size_t>(vortex::moe::moe_quant_block_bytes(qtype));
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(qtype, static_cast<uint64_t>(deq_cols)));
    if (w_src == nullptr || blk_elems == 0ULL || row_bytes == 0ULL) {
        return false;
    }

    // Fused attn_kv_b: moi head co (qk_nope + v_dim) = 256 hang, W_UK la 128 hang dau
    // Split attn_k_b : moi head co kv_lora (512) hang x qk_nope (128) cot
    const size_t head_stride_bytes = split
        ? (static_cast<size_t>(kv_lora) * row_bytes)
        : (static_cast<size_t>(qk_nope_dim + v_dim) * row_bytes);

    const auto& grids = vortex::kernels::get_iq_grids_device();

    if (batch_tokens >= kMlaTcBatchThreshold) {
        if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    for (int h0 = 0; h0 < num_heads; h0 += kMlaHeadChunk) {
        const int h_chunk    = std::min(kMlaHeadChunk, num_heads - h0);
        const int total_rows = h_chunk * deq_rows;
        const int deq_blocks = (total_rows + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;

        // 1. Giai nen H_chunk heads cua W_UK -> d_tc_w_tile_ (4 MiB FP16, nam tron trong L2 Cache)
        kernel_dequant_strided_rows<__half><<<deq_blocks, kGemvWarpsPerCta * 32, 0, stream>>>(
            qtype,
            w_src + static_cast<size_t>(h0) * head_stride_bytes,
            d_tc_w_tile_,
            grids,
            h_chunk,
            deq_rows,
            deq_cols,
            row_bytes,
            head_stride_bytes,
            blk_bytes,
            static_cast<int>(blk_elems)
        );
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }

        // 2. Nhan q_nope @ W_UK -> d_q_abs
        if (batch_tokens < kMlaTcBatchThreshold) {
            const dim3 grid(static_cast<unsigned int>(h_chunk), static_cast<unsigned int>(batch_tokens));
            kernel_mla_q_absorb_fp16<<<grid, 256, 0, stream>>>(
                d_q_full_,
                d_tc_w_tile_,
                d_q_abs_,
                h0,
                num_heads,
                qk_nope_dim,
                qk_head_dim,
                kv_lora,
                split ? 1 : 0
            );
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        } else {
            const int pack_elems = h_chunk * batch_tokens * qk_nope_dim;
            kernel_pack_q_nope_chunk_fp16<<<(pack_elems + 255) / 256, 256, 0, stream>>>(
                d_q_full_, d_mla_tc_a_, h0, h_chunk, batch_tokens, num_heads, qk_nope_dim, qk_head_dim
            );

            const float alpha    = 1.0f;
            const float beta     = 0.0f;
            const long long sA   = static_cast<long long>(qk_nope_dim) * kv_lora;
            const long long sB   = static_cast<long long>(batch_tokens) * qk_nope_dim;
            const long long sC   = static_cast<long long>(batch_tokens) * kv_lora;

            const cublasStatus_t st = cublasGemmStridedBatchedEx(
                cublas_handle_,
                split ? CUBLAS_OP_T : CUBLAS_OP_N,
                CUBLAS_OP_N,
                kv_lora,
                batch_tokens,
                qk_nope_dim,
                &alpha,
                d_tc_w_tile_,
                CUDA_R_16F,
                split ? qk_nope_dim : kv_lora,
                sA,
                d_mla_tc_a_,
                CUDA_R_16F,
                qk_nope_dim,
                sB,
                &beta,
                d_mla_tc_c_,
                CUDA_R_32F,
                kv_lora,
                sC,
                h_chunk,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) {
                return false;
            }

            const int unpack_elems = h_chunk * batch_tokens * kv_lora;
            kernel_unpack_q_abs_chunk<<<(unpack_elems + 255) / 256, 256, 0, stream>>>(
                d_mla_tc_c_, d_q_abs_, h0, h_chunk, batch_tokens, num_heads, kv_lora
            );
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }
    }
    return true;
}

bool DeepSeekV3LayerKernels::run_mla_v_project(
    const DeepSeekLayerHotView& hot_w,
    int                         batch_tokens,
    cudaStream_t                stream
) {
    const int num_heads   = static_cast<int>(cfg_.num_heads);
    const int qk_nope_dim = static_cast<int>(cfg_.qk_nope_head_dim);
    const int kv_lora     = static_cast<int>(cfg_.kv_lora_rank);
    const int v_dim       = static_cast<int>(cfg_.v_head_dim);

    const bool    split   = hot_w.has_split_kv_b;
    const uint8_t qtype   = split ? hot_w.qtype_v_b : hot_w.qtype_kv_b;
    const auto*   w_raw   = static_cast<const uint8_t*>(split ? hot_w.d_v_b : hot_w.d_kv_b);

    const size_t blk_elems = static_cast<size_t>(vortex::moe::moe_quant_block_elems(qtype));
    const size_t blk_bytes = static_cast<size_t>(vortex::moe::moe_quant_block_bytes(qtype));
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(qtype, static_cast<uint64_t>(kv_lora)));
    if (w_raw == nullptr || blk_elems == 0ULL || row_bytes == 0ULL) {
        return false;
    }

    // Fused attn_kv_b: W_UV nam o 128 hang sau (bat dau tu hang qk_nope_dim) cua moi head!
    const uint8_t* w_base = split ? w_raw : (w_raw + static_cast<size_t>(qk_nope_dim) * row_bytes);
    const size_t   head_stride_bytes = split
        ? (static_cast<size_t>(v_dim) * row_bytes)
        : (static_cast<size_t>(qk_nope_dim + v_dim) * row_bytes);

    const auto& grids = vortex::kernels::get_iq_grids_device();

    if (batch_tokens >= kMlaTcBatchThreshold) {
        if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    for (int h0 = 0; h0 < num_heads; h0 += kMlaHeadChunk) {
        const int h_chunk    = std::min(kMlaHeadChunk, num_heads - h0);
        const int total_rows = h_chunk * v_dim;
        const int deq_blocks = (total_rows + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;

        // 1. Giai nen H_chunk heads cua W_UV [H_chunk, 128, 512] -> d_tc_w_tile_ (4 MiB FP16)
        kernel_dequant_strided_rows<__half><<<deq_blocks, kGemvWarpsPerCta * 32, 0, stream>>>(
            qtype,
            w_base + static_cast<size_t>(h0) * head_stride_bytes,
            d_tc_w_tile_,
            grids,
            h_chunk,
            v_dim,
            kv_lora,
            row_bytes,
            head_stride_bytes,
            blk_bytes,
            static_cast<int>(blk_elems)
        );
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }

        // 2. Nhan o_latent @ W_UV^T -> d_attn_out
        if (batch_tokens < kMlaTcBatchThreshold) {
            const dim3 grid(static_cast<unsigned int>(h_chunk), static_cast<unsigned int>(batch_tokens));
            kernel_mla_v_project_fp16<<<grid, 128, 0, stream>>>(
                d_o_latent_,
                d_tc_w_tile_,
                d_attn_out_,
                h0,
                num_heads,
                v_dim,
                kv_lora
            );
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        } else {
            const int pack_elems = h_chunk * batch_tokens * kv_lora;
            kernel_pack_o_latent_chunk_fp16<<<(pack_elems + 255) / 256, 256, 0, stream>>>(
                d_o_latent_, d_mla_tc_a_, h0, h_chunk, batch_tokens, num_heads, kv_lora
            );

            const float     alpha = 1.0f;
            const float     beta  = 0.0f;
            const long long sA    = static_cast<long long>(v_dim) * kv_lora;
            const long long sB    = static_cast<long long>(batch_tokens) * kv_lora;
            const long long sC    = static_cast<long long>(batch_tokens) * v_dim;

            const cublasStatus_t st = cublasGemmStridedBatchedEx(
                cublas_handle_,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                v_dim,
                batch_tokens,
                kv_lora,
                &alpha,
                d_tc_w_tile_,
                CUDA_R_16F,
                kv_lora,
                sA,
                d_mla_tc_a_,
                CUDA_R_16F,
                kv_lora,
                sB,
                &beta,
                d_mla_tc_c_,
                CUDA_R_32F,
                v_dim,
                sC,
                h_chunk,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) {
                return false;
            }

            const int unpack_elems = h_chunk * batch_tokens * v_dim;
            kernel_unpack_attn_out_chunk<<<(unpack_elems + 255) / 256, 256, 0, stream>>>(
                d_mla_tc_c_, d_attn_out_, h0, h_chunk, batch_tokens, num_heads, v_dim
            );
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }
    }
    return true;
}

bool DeepSeekV3LayerKernels::forward_mla_attention(
    const DeepSeekLayerHotView&      hot_w,
    float*                           d_hidden,
    const DeepSeekMlaKvCacheView&    kv_cache,
    int                              layer_idx,
    int                              past_len,
    int                              batch_tokens,
    cudaStream_t                     stream,
    const DeepSeekTreeAttentionMeta* tree_meta
) {
    if (!initialized_ || d_hidden == nullptr || !kv_cache.is_valid() ||
        batch_tokens <= 0 || batch_tokens > max_batch_) {
        return false;
    }

    const int hidden    = static_cast<int>(cfg_.hidden_dim);
    const int num_heads = static_cast<int>(cfg_.num_heads);
    const int q_lora    = static_cast<int>(cfg_.q_lora_rank);
    const int kv_lora   = static_cast<int>(cfg_.kv_lora_rank);
    const int qk_nope   = static_cast<int>(cfg_.qk_nope_head_dim);
    const int qk_rope   = static_cast<int>(cfg_.qk_rope_head_dim);
    const int qk_dim    = static_cast<int>(cfg_.qk_head_dim());
    const int v_dim     = static_cast<int>(cfg_.v_head_dim);
    const int kv_a_dim  = static_cast<int>(cfg_.kv_compressed_dim());

    // 1. Attention RMSNorm: d_hidden -> d_norm_
    if (!launch_ds_rmsnorm(d_hidden, hot_w.d_attn_norm, d_norm_, batch_tokens, hidden, cfg_.rms_eps, stream)) {
        return false;
    }

    // 2. Q LoRA Projection: d_norm_ -> q_a -> q_a_norm -> q_b -> d_q_full_ [B, 128 * 192]
    if (q_lora > 0) {
        if (!gemm_dispatch(
                hot_w.qtype_q_a, hot_w.d_q_a, d_norm_, d_q_a_,
                q_lora, hidden, batch_tokens, q_lora, 1.0f, false, stream)) {
            return false;
        }
        if (!launch_ds_rmsnorm(d_q_a_, hot_w.d_q_a_norm, d_q_a_, batch_tokens, q_lora, cfg_.rms_eps, stream)) {
            return false;
        }
        if (!gemm_dispatch(
                hot_w.qtype_q_b, hot_w.d_q_b, d_q_a_, d_q_full_,
                num_heads * qk_dim, q_lora, batch_tokens, num_heads * qk_dim, 1.0f, false, stream)) {
            return false;
        }
    } else {
        if (!gemm_dispatch(
                hot_w.qtype_q_a, hot_w.d_q_a, d_norm_, d_q_full_,
                num_heads * qk_dim, hidden, batch_tokens, num_heads * qk_dim, 1.0f, false, stream)) {
            return false;
        }
    }

    // 3. KV Compressed Projection: d_norm_ -> d_kv_a_ [B, 576] -> kv_a_norm tren 512 chieu dau -> d_c_kv_norm_ [B, 512]
    if (!gemm_dispatch(
            hot_w.qtype_kv_a_mqa, hot_w.d_kv_a_mqa, d_norm_, d_kv_a_,
            kv_a_dim, hidden, batch_tokens, kv_a_dim, 1.0f, false, stream)) {
        return false;
    }
    if (hot_w.d_kv_a_norm == nullptr) {
        return false;
    }
    kernel_rmsnorm_strided_in<<<batch_tokens, 256, 0, stream>>>(
        d_kv_a_, kv_a_dim, hot_w.d_kv_a_norm, d_c_kv_norm_, batch_tokens, kv_lora, cfg_.rms_eps
    );
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // 4. YaRN Interleaved RoPE tren q_pe & k_pe + luong tu hoa c_kv_norm FP8 + ghi MLA KV Cache
    const int32_t* d_pos_ids = (tree_meta != nullptr) ? tree_meta->d_pos_ids : nullptr;
    if (!launch_ds_yarn_rope_and_mla_kv_write(
            d_q_full_,
            d_kv_a_,
            d_c_kv_norm_,
            kv_cache,
            layer_idx,
            past_len,
            batch_tokens,
            num_heads,
            qk_nope,
            qk_rope,
            kv_lora,
            cfg_.rope_theta,
            cfg_.yarn,
            d_pos_ids,
            stream)) {
        return false;
    }

    // 5. Weight Absorption: q_abs [B, 128, 512] = q_nope [B, 128, 128] @ W_UK
    if (!run_mla_q_absorb(hot_w, batch_tokens, stream)) {
        return false;
    }

    // 6. MLA Compressed Attention (Online Softmax, doc truc tiep c_kv_fp8 + k_pe_fp16) -> d_o_latent_ [B, 128, 512]
    const float softmax_scale = compute_mla_softmax_scale(cfg_);
    if (!launch_ds_mla_attention_fp8(
            d_q_abs_,
            d_q_full_,
            kv_cache,
            d_o_latent_,
            layer_idx,
            past_len,
            batch_tokens,
            num_heads,
            qk_nope,
            qk_rope,
            kv_lora,
            softmax_scale,
            tree_meta,
            stream)) {
        return false;
    }

    // 7. Value Projection: d_attn_out_ [B, 128, 128] = d_o_latent_ [B, 128, 512] @ W_UV^T
    if (!run_mla_v_project(hot_w, batch_tokens, stream)) {
        return false;
    }

    // 8. Output Projection + Residual Add: d_hidden += W_o @ d_attn_out_
    if (!gemm_dispatch(
            hot_w.qtype_attn_o, hot_w.d_attn_output, d_attn_out_, d_hidden,
            hidden, num_heads * v_dim, batch_tokens, hidden, 1.0f, true, stream)) {
        return false;
    }

    return true;
}

bool DeepSeekV3LayerKernels::forward_dense_ffn(
    const DeepSeekLayerHotView& ffn_w,
    float*                      d_hidden,
    int                         batch_tokens,
    cudaStream_t                stream
) {
    if (!initialized_ || d_hidden == nullptr || batch_tokens <= 0 || batch_tokens > max_batch_ ||
        ffn_w.d_ffn_norm == nullptr || ffn_w.d_ffn_gate == nullptr ||
        ffn_w.d_ffn_up == nullptr || ffn_w.d_ffn_down == nullptr) {
        return false;
    }

    const int hidden      = static_cast<int>(cfg_.hidden_dim);
    const int dense_inter = static_cast<int>(cfg_.dense_inter_dim);

    // 1. FFN RMSNorm: d_hidden -> d_norm_
    if (!launch_ds_rmsnorm(d_hidden, ffn_w.d_ffn_norm, d_norm_, batch_tokens, hidden, cfg_.rms_eps, stream)) {
        return false;
    }

    // 2. Gate & Up Projections (chuyen d_norm_ -> FP16 1 lan duy nhat neu dung Tensor Core)
    if (batch_tokens >= kTensorCoreBatchThreshold) {
        if (!launch_ds_fp32_to_fp16(d_norm_, d_tc_act_fp16_, batch_tokens * hidden, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                ffn_w.qtype_ffn_gate, ffn_w.d_ffn_gate, d_tc_act_fp16_, d_dense_gate_,
                dense_inter, hidden, batch_tokens, dense_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                ffn_w.qtype_ffn_up, ffn_w.d_ffn_up, d_tc_act_fp16_, d_dense_up_,
                dense_inter, hidden, batch_tokens, dense_inter, 1.0f, false, stream)) {
            return false;
        }
    } else {
        if (!launch_ds_quant_gemv_batch(
                ffn_w.qtype_ffn_gate, ffn_w.d_ffn_gate, d_norm_, d_dense_gate_,
                dense_inter, hidden, batch_tokens, dense_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!launch_ds_quant_gemv_batch(
                ffn_w.qtype_ffn_up, ffn_w.d_ffn_up, d_norm_, d_dense_up_,
                dense_inter, hidden, batch_tokens, dense_inter, 1.0f, false, stream)) {
            return false;
        }
    }

    // 3. SwiGLU in-place: d_dense_gate_ = silu(d_dense_gate_) * d_dense_up_
    if (!launch_ds_swiglu_inplace(d_dense_gate_, d_dense_up_, batch_tokens * dense_inter, stream)) {
        return false;
    }

    // 4. Down Projection + Residual Add -> d_hidden
    if (!gemm_dispatch(
            ffn_w.qtype_ffn_down, ffn_w.d_ffn_down, d_dense_gate_, d_hidden,
            hidden, dense_inter, batch_tokens, hidden, 1.0f, true, stream)) {
        return false;
    }

    return true;
}

bool DeepSeekV3LayerKernels::forward_moe_prep_and_router(
    const DeepSeekLayerHotView& hot_w,
    const float*                d_hidden,
    int                         batch_tokens,
    DeepSeekRouterOutputView&   out_router,
    cudaStream_t                stream
) {
    if (!initialized_ || d_hidden == nullptr || batch_tokens <= 0 || batch_tokens > max_batch_ ||
        hot_w.d_ffn_norm == nullptr || hot_w.d_router_f16 == nullptr) {
        return false;
    }

    const int hidden = static_cast<int>(cfg_.hidden_dim);

    // 1. FFN RMSNorm: d_hidden -> d_norm_ (giu co dinh cho Shared Expert + toan bo Routed Experts)
    if (!launch_ds_rmsnorm(d_hidden, hot_w.d_ffn_norm, d_norm_, batch_tokens, hidden, cfg_.rms_eps, stream)) {
        return false;
    }

    // 2. Group-Limited Top-K Router (Sigmoid + Bias + 8 groups -> Top-4 -> Top-8 + scale 2.5)
    if (!launch_ds_router_group_limited_topk(
            hot_w.d_router_f16,
            hot_w.d_router_bias,
            d_norm_,
            d_router_logits_,
            d_topk_ids_,
            d_topk_weights_,
            batch_tokens,
            hidden,
            static_cast<int>(cfg_.num_experts),
            static_cast<int>(cfg_.top_k_experts),
            static_cast<int>(cfg_.expert_group_count),
            static_cast<int>(cfg_.expert_groups_used),
            cfg_.routed_scaling_factor,
            cfg_.expert_weights_norm,
            cfg_.gating_func,
            stream)) {
        return false;
    }

    out_router.d_topk_ids     = d_topk_ids_;
    out_router.d_topk_weights = d_topk_weights_;
    out_router.d_logits       = d_router_logits_;
    return true;
}

bool DeepSeekV3LayerKernels::forward_shared_expert(
    const DeepSeekLayerHotView& hot_w,
    float*                      d_hidden,
    int                         batch_tokens,
    cudaStream_t                stream
) {
    if (!initialized_ || d_hidden == nullptr || batch_tokens <= 0 || batch_tokens > max_batch_ ||
        hot_w.d_ffn_gate == nullptr || hot_w.d_ffn_up == nullptr || hot_w.d_ffn_down == nullptr) {
        return false;
    }

    const int hidden    = static_cast<int>(cfg_.hidden_dim);
    const int moe_inter = static_cast<int>(cfg_.moe_inter_dim);

    if (batch_tokens >= kTensorCoreBatchThreshold) {
        if (!launch_ds_fp32_to_fp16(d_norm_, d_tc_act_fp16_, batch_tokens * hidden, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                hot_w.qtype_ffn_gate, hot_w.d_ffn_gate, d_tc_act_fp16_, d_exp_gate_,
                moe_inter, hidden, batch_tokens, moe_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                hot_w.qtype_ffn_up, hot_w.d_ffn_up, d_tc_act_fp16_, d_exp_up_,
                moe_inter, hidden, batch_tokens, moe_inter, 1.0f, false, stream)) {
            return false;
        }
    } else {
        if (!launch_ds_quant_gemv_batch(
                hot_w.qtype_ffn_gate, hot_w.d_ffn_gate, d_norm_, d_exp_gate_,
                moe_inter, hidden, batch_tokens, moe_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!launch_ds_quant_gemv_batch(
                hot_w.qtype_ffn_up, hot_w.d_ffn_up, d_norm_, d_exp_up_,
                moe_inter, hidden, batch_tokens, moe_inter, 1.0f, false, stream)) {
            return false;
        }
    }

    if (!launch_ds_swiglu_inplace(d_exp_gate_, d_exp_up_, batch_tokens * moe_inter, stream)) {
        return false;
    }

    if (!gemm_dispatch(
            hot_w.qtype_ffn_down, hot_w.d_ffn_down, d_exp_gate_, d_hidden,
            hidden, moe_inter, batch_tokens, hidden, 1.0f, true, stream)) {
        return false;
    }

    return true;
}

bool DeepSeekV3LayerKernels::forward_routed_expert_decode1(
    const DsExpertSliceView& slices,
    uint8_t                  qtype_gate,
    uint8_t                  qtype_up,
    uint8_t                  qtype_down,
    float                    routing_weight,
    float*                   d_hidden,
    cudaStream_t             stream
) {
    if (!initialized_ || !slices.is_valid() || d_hidden == nullptr) {
        return false;
    }

    const int hidden    = static_cast<int>(cfg_.hidden_dim);
    const int moe_inter = static_cast<int>(cfg_.moe_inter_dim);

    if (!launch_ds_quant_gemv_batch(
            qtype_gate, slices.d_gate, d_norm_, d_exp_gate_,
            moe_inter, hidden, 1, moe_inter, 1.0f, false, stream)) {
        return false;
    }
    if (!launch_ds_quant_gemv_batch(
            qtype_up, slices.d_up, d_norm_, d_exp_up_,
            moe_inter, hidden, 1, moe_inter, 1.0f, false, stream)) {
        return false;
    }
    if (!launch_ds_swiglu_inplace(d_exp_gate_, d_exp_up_, moe_inter, stream)) {
        return false;
    }
    if (!launch_ds_quant_gemv_batch(
            qtype_down, slices.d_down, d_exp_gate_, d_hidden,
            hidden, moe_inter, 1, hidden, routing_weight, true, stream)) {
        return false;
    }

    return true;
}

bool DeepSeekV3LayerKernels::forward_routed_expert_grouped(
    const DsExpertSliceView& slices,
    uint8_t                  qtype_gate,
    uint8_t                  qtype_up,
    uint8_t                  qtype_down,
    const int32_t*           d_token_indices,
    const float*             d_token_weights,
    int                      num_routed,
    float*                   d_hidden,
    cudaStream_t             stream
) {
    if (!initialized_) {
        return false;
    }
    if (num_routed == 0) {
        return true;
    }
    if (!slices.is_valid() || d_token_indices == nullptr || d_token_weights == nullptr ||
        d_hidden == nullptr || num_routed < 0 || num_routed > max_batch_) {
        return false;
    }

    const int hidden    = static_cast<int>(cfg_.hidden_dim);
    const int moe_inter = static_cast<int>(cfg_.moe_inter_dim);

    // 1. Gather cac hang token duoc dinh tuyen vao expert nay: d_norm_ -> d_exp_in_ [num_routed, hidden]
    const dim3 gather_grid(
        static_cast<unsigned int>((hidden + 255) / 256),
        static_cast<unsigned int>(num_routed)
    );
    kernel_gather_rows<<<gather_grid, 256, 0, stream>>>(
        d_norm_, d_token_indices, d_exp_in_, num_routed, hidden
    );
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // 2. Gate & Up Projections
    if (num_routed >= kTensorCoreBatchThreshold) {
        if (!launch_ds_fp32_to_fp16(d_exp_in_, d_tc_act_fp16_, num_routed * hidden, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                qtype_gate, slices.d_gate, d_tc_act_fp16_, d_exp_gate_,
                moe_inter, hidden, num_routed, moe_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!gemm_tensorcore_tiled(
                qtype_up, slices.d_up, d_tc_act_fp16_, d_exp_up_,
                moe_inter, hidden, num_routed, moe_inter, 1.0f, false, stream)) {
            return false;
        }
    } else {
        if (!launch_ds_quant_gemv_batch(
                qtype_gate, slices.d_gate, d_exp_in_, d_exp_gate_,
                moe_inter, hidden, num_routed, moe_inter, 1.0f, false, stream)) {
            return false;
        }
        if (!launch_ds_quant_gemv_batch(
                qtype_up, slices.d_up, d_exp_in_, d_exp_up_,
                moe_inter, hidden, num_routed, moe_inter, 1.0f, false, stream)) {
            return false;
        }
    }

    // 3. SwiGLU in-place
    if (!launch_ds_swiglu_inplace(d_exp_gate_, d_exp_up_, num_routed * moe_inter, stream)) {
        return false;
    }

    // 4. Down Projection: d_exp_gate_ -> d_exp_down_ [num_routed, hidden]
    if (!gemm_dispatch(
            qtype_down, slices.d_down, d_exp_gate_, d_exp_down_,
            hidden, moe_inter, num_routed, hidden, 1.0f, false, stream)) {
        return false;
    }

    // 5. Scatter Weighted Add: d_hidden[idx[r]] += w[r] * d_exp_down_[r]
    const int scatter_blocks = (hidden + 255) / 256;
    kernel_scatter_weighted_add<<<scatter_blocks, 256, 0, stream>>>(
        d_exp_down_, d_token_indices, d_token_weights, d_hidden, num_routed, hidden
    );
    return cudaGetLastError() == cudaSuccess;
}

bool DeepSeekV3LayerKernels::forward_final_norm(
    const float* d_hidden,
    const float* d_output_norm,
    int          batch_tokens,
    cudaStream_t stream
) {
    if (!initialized_ || d_hidden == nullptr || d_output_norm == nullptr ||
        batch_tokens <= 0 || batch_tokens > max_batch_) {
        return false;
    }

    return launch_ds_rmsnorm(
        d_hidden,
        d_output_norm,
        d_norm_,
        batch_tokens,
        static_cast<int>(cfg_.hidden_dim),
        cfg_.rms_eps,
        stream
    );
}

bool DeepSeekV3LayerKernels::forward_lm_head_chunk(
    uint8_t      lm_head_qtype,
    const void*  d_lm_head_chunk,
    int          chunk_rows,
    int          batch_tokens,
    float*       d_logits_chunk,
    int          logits_row_stride,
    cudaStream_t stream
) {
    if (!initialized_ || d_lm_head_chunk == nullptr || d_logits_chunk == nullptr ||
        chunk_rows <= 0 || batch_tokens <= 0 || batch_tokens > max_batch_ ||
        logits_row_stride < chunk_rows) {
        return false;
    }

    return gemm_dispatch(
        lm_head_qtype,
        d_lm_head_chunk,
        d_norm_,
        d_logits_chunk,
        chunk_rows,
        static_cast<int>(cfg_.hidden_dim),
        batch_tokens,
        logits_row_stride,
        1.0f,
        false,
        stream
    );
}

bool DeepSeekV3LayerKernels::dequant_single_row_to_fp32(
    uint8_t      qtype,
    const void*  d_quant_row,
    int          cols,
    float*       d_out_fp32,
    cudaStream_t stream
) {
    return launch_ds_dequant_single_row_to_fp32(qtype, d_quant_row, cols, d_out_fp32, stream);
}

} // namespace vortex::deepseek::kernels

