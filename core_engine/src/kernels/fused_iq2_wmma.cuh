#pragma once

// Fused IQ2_XXS x FP16 GEMM tren Tensor Core (WMMA 16x16x16, FP16 in, FP32 acc).
// Giai nen block_iq2_xxs thang vao shared memory -> khong ghi/doc tile FP16 trung gian tren VRAM.
// Y[batch, out_rows] = X[batch, in_cols] * W[out_rows, in_cols]^T   (+ Y neu add_residual)

#include "kernels/gguf_quants.cuh"
#include "kernels/gguf_iq_grids.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>

namespace vortex::kernels {
namespace fused_iq2_detail {

namespace wmma = nvcuda::wmma;

inline constexpr int kBN      = 64;        // hang output moi block = 4 warp x 16
inline constexpr int kWarps   = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kLds     = QK_K + 8;  // 264 halfs: ldm % 8 == 0, moi hang 528 B (16B-aligned)
inline constexpr int kMaxMT   = 6;         // batch <= 96 -> smem ~84 KB, duoi gioi han opt-in 99 KB

static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs phai dai 66 bytes");

// Giai nen 1 super-block (256 weights): ca warp 32 lane, moi lane 8 phan tu.
// Logic lay nguyen tu dequant_iq2_xxs_to_fp16_fast_kernel (da duoc dung trong engine).
// Phan tu k cua super-block nam tai out[k], lane L ghi out[L*8 .. L*8+7].
__device__ __forceinline__ void decode_iq2xxs_sb_to_smem(
    const uint8_t* blk_ptr, __half* out, const IqGridTablePtrs& grids) {
    const int lane = threadIdx.x & 31;
    const int ib   = lane >> 2;  // 0..7 : sub-block 32 phan tu
    const int l    = lane & 3;   // 0..3 : nhom 8 phan tu trong sub-block
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk_ptr);

    float    d;
    uint32_t qs32, aux1;
    if ((addr & 2ULL) != 0ULL) {
        const uint32_t* q32_ptr = reinterpret_cast<const uint32_t*>(blk_ptr + 2);
        const uint32_t  my_w    = (lane < 16) ? __ldg(q32_ptr + lane) : 0U;
        const uint16_t  d_raw   = (lane == 0) ? __ldg(reinterpret_cast<const uint16_t*>(blk_ptr)) : 0U;
        d    = __shfl_sync(0xFFFFFFFFU, __half2float(__ushort_as_half(d_raw)), 0);
        qs32 = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2);
        aux1 = __shfl_sync(0xFFFFFFFFU, my_w, ib * 2 + 1);
    } else {
        const uint32_t* b32_ptr = reinterpret_cast<const uint32_t*>(blk_ptr);
        uint32_t my_w = 0U;
        if (lane < 16) {
            my_w = __ldg(b32_ptr + lane);
        } else if (lane == 16) {
            my_w = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr + 64)));
        }
        const uint32_t w0 = __shfl_sync(0xFFFFFFFFU, my_w, 0);
        d = __half2float(__ushort_as_half(static_cast<uint16_t>(w0 & 0xFFFFU)));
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
    const uint32_t g_lo     = static_cast<uint32_t>(g64);
    const uint32_t g_hi     = static_cast<uint32_t>(g64 >> 32);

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
    *reinterpret_cast<uint4*>(out + lane * 8) = *reinterpret_cast<const uint4*>(h2);
}

// Moi block: 64 hang W x (16*MT) hang batch. Duyet tung super-block theo K (256 cot).
template <int MT>
__global__ void __launch_bounds__(kThreads)
gemm_iq2_xxs_wmma_kernel(
    const uint8_t* __restrict__ W,   // [out_rows, in_cols] IQ2_XXS, row-major
    const __half*  __restrict__ X,   // [batch, in_cols] FP16, row-major
    float*         __restrict__ Y,   // [batch, out_rows] FP32, row-major
    int out_rows, int in_cols, int batch, bool add_residual,
    IqGridTablePtrs grids) {

    extern __shared__ __align__(32) unsigned char smem_raw[];
    __half* X_s = reinterpret_cast<__half*>(smem_raw);  // [16*MT][kLds]
    __half* W_s = X_s + 16 * MT * kLds;                 // [kBN][kLds]

    const int warp       = threadIdx.x >> 5;
    const int n0         = blockIdx.x * kBN;
    const int sb_per_row = in_cols / QK_K;
    const size_t row_bytes = static_cast<size_t>(sb_per_row) * sizeof(block_iq2_xxs);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) wmma::fill_fragment(acc[mt], 0.0f);

    for (int kb = 0; kb < sb_per_row; ++kb) {
        // (a) Nap tile X [16*MT x 256]. Hang m >= batch duoc nap 0 -> an toan khi batch le.
        for (int idx = threadIdx.x; idx < 16 * MT * (QK_K / 8); idx += kThreads) {
            const int m = idx / (QK_K / 8);
            const int c = (idx % (QK_K / 8)) * 8;
            uint4 v = make_uint4(0U, 0U, 0U, 0U);
            if (m < batch) {
                v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * in_cols + kb * QK_K + c);
            }
            *reinterpret_cast<uint4*>(X_s + m * kLds + c) = v;
        }

        // (b) Giai nen super-block kb cua 64 hang W: moi warp 16 hang (dieu kien warp-uniform).
        for (int r = 0; r < 16; ++r) {
            const int lr  = warp * 16 + r;
            const int row = n0 + lr;
            __half* dst = W_s + lr * kLds;
            if (row < out_rows) {
                decode_iq2xxs_sb_to_smem(W + static_cast<size_t>(row) * row_bytes
                                           + static_cast<size_t>(kb) * sizeof(block_iq2_xxs),
                                         dst, grids);
            } else {
                *reinterpret_cast<uint4*>(dst + (threadIdx.x & 31) * 8) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        __syncthreads();

        // (c) WMMA: 16 buoc k cua 16 mat tran A (batch) x B (16 hang W cua warp nay).
        #pragma unroll
        for (int kk = 0; kk < QK_K; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(b, W_s + warp * 16 * kLds + kk, kLds);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, X_s + mt * 16 * kLds + kk, kLds);
                wmma::mma_sync(acc[mt], a, b, acc[mt]);
            }
        }
        __syncthreads();
    }

    // (d) Epilogue: dung lai W_s lam buffer float C[MT][kWarps][16x16] (<= 24 KB < 33 KB).
    float* C_s = reinterpret_cast<float*>(W_s);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        wmma::store_matrix_sync(C_s + (mt * kWarps + warp) * 256, acc[mt], 16, wmma::mem_row_major);
    }
    __syncthreads();

    // Ghi ra Y voi kiem tra bien (batch le, out_rows khong chia het 64).
    for (int mt = 0; mt < MT; ++mt) {
        for (int i = threadIdx.x; i < kWarps * 256; i += kThreads) {
            const int w = i >> 8;
            const int m = (i >> 4) & 15;
            const int n = i & 15;
            const int b = mt * 16 + m;
            const int r = n0 + w * 16 + n;
            if (b < batch && r < out_rows) {
                const float v = C_s[(mt * kWarps + w) * 256 + m * 16 + n];
                float* dst = Y + static_cast<size_t>(b) * out_rows + r;
                *dst = add_residual ? (*dst + v) : v;
            }
        }
    }
}

template <int MT>
bool launch_mt(const uint8_t* W, const __half* X, float* Y, int out_rows, int in_cols,
               int batch, bool add_residual, cudaStream_t stream) {
    constexpr size_t smem = static_cast<size_t>(16 * MT + kBN) * kLds * sizeof(__half);
    static bool attr_ok = false;
    if (!attr_ok) {
        if (cudaFuncSetAttribute(gemm_iq2_xxs_wmma_kernel<MT>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        attr_ok = true;
    }
    const dim3 grid((out_rows + kBN - 1) / kBN);
    gemm_iq2_xxs_wmma_kernel<MT><<<grid, kThreads, smem, stream>>>(
        W, X, Y, out_rows, in_cols, batch, add_residual, get_iq_grids_device());
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace fused_iq2_detail

// Goi tu LayerExecutor::gemm_kquant_tensorcore khi quant_type == kQuantIQ2_XXS.
// Tra ve false -> nhanh cu (dequant tile + cuBLAS) xu ly tiep.
inline bool launch_fused_iq2_xxs_wmma(const void* d_W, const __half* d_X_fp16, float* d_Y,
                                      int out_rows, int in_cols, int batch_tokens,
                                      bool add_residual, cudaStream_t stream) {
    if (!d_W || !d_X_fp16 || !d_Y || out_rows <= 0 || batch_tokens <= 0) return false;
    if (in_cols <= 0 || (in_cols % QK_K) != 0) return false;
    if (batch_tokens > 16 * fused_iq2_detail::kMaxMT) return false;
    if ((reinterpret_cast<uintptr_t>(d_X_fp16) & 15U) != 0U) return false;

    const uint8_t* W = static_cast<const uint8_t*>(d_W);
    const int mt = (batch_tokens + 15) / 16;
    using namespace fused_iq2_detail;
    switch (mt) {
        case 1: return launch_mt<1>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        case 2: return launch_mt<2>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        case 3: return launch_mt<3>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        case 4: return launch_mt<4>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        case 5: return launch_mt<5>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        case 6: return launch_mt<6>(W, d_X_fp16, d_Y, out_rows, in_cols, batch_tokens, add_residual, stream);
        default: return false;
    }
}

}  // namespace vortex::kernels
