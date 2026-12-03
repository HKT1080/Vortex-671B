#include "runtime/qwen3_draft_engine.hpp"

#include "kernels/gguf_quants.cuh"
#include "kernels/layer_executor.hpp"
#include "kernels/qwen3_moe_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace vortex::moe {

namespace {

using Clock = std::chrono::steady_clock;

inline constexpr uint32_t kGgufMagic       = 0x46554747U;
inline constexpr float    kFp8E4M3Max      = 448.0f;
inline constexpr float    kFp8ScaleFloor   = 1e-5f;
inline constexpr int      kTopKStage1Blks  = 128;
inline constexpr size_t   kDraftTcTileHalf = 4ULL * 1024ULL * 1024ULL; // 8 MiB FP16 weight tile
inline constexpr int      kDraftTcBatchThr = 16;

enum GgufMetaType : uint32_t {
    kMetaUint8   = 0,
    kMetaInt8    = 1,
    kMetaUint16  = 2,
    kMetaInt16   = 3,
    kMetaUint32  = 4,
    kMetaInt32   = 5,
    kMetaFloat32 = 6,
    kMetaBool    = 7,
    kMetaString  = 8,
    kMetaArray   = 9,
    kMetaUint64  = 10,
    kMetaInt64   = 11,
    kMetaFloat64 = 12
};

// ============================================================================
// 1. Minimal Single-File GGUF Reader cho Qwen3-1.7B Dense
// ============================================================================

class DraftGgufReader {
public:
    explicit DraftGgufReader(size_t buf_sz = 1024ULL * 1024ULL)
        : buf_(buf_sz) {}

    bool open(const fs::path& p, std::string& err) {
        std::error_code ec;
        file_size_ = fs::file_size(p, ec);
        if (ec || file_size_ == 0ULL) {
            err = "DraftGgufReader: khong doc duoc kich thuoc file: " + p.string();
            return false;
        }
        ifs_.open(p, std::ios::binary);
        if (!ifs_.is_open()) {
            err = "DraftGgufReader: khong mo duoc file: " + p.string();
            return false;
        }
        pos_ = len_ = 0ULL;
        file_pos_ = 0ULL;
        return true;
    }

    uint64_t tell() const noexcept { return file_pos_; }
    uint64_t file_size() const noexcept { return file_size_; }

    bool read_exact(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0ULL) {
            const size_t avail = len_ - pos_;
            if (avail > 0ULL) {
                const size_t take = (rem < avail) ? rem : avail;
                std::memcpy(out, buf_.data() + pos_, take);
                out       += take;
                pos_      += take;
                file_pos_ += static_cast<uint64_t>(take);
                rem       -= take;
                continue;
            }
            if (!refill()) return false;
        }
        return true;
    }

    bool skip(uint64_t n) {
        if (n == 0ULL) return true;
        if (file_pos_ + n > file_size_) return false;
        const uint64_t avail = static_cast<uint64_t>(len_ - pos_);
        if (n <= avail) {
            pos_      += static_cast<size_t>(n);
            file_pos_ += n;
            return true;
        }
        const uint64_t target = file_pos_ + n;
        ifs_.clear();
        ifs_.seekg(static_cast<std::streamoff>(target), std::ios::beg);
        if (!ifs_.good()) return false;
        pos_ = len_ = 0ULL;
        file_pos_ = target;
        return true;
    }

    bool seek_abs(uint64_t off) {
        if (off > file_size_) return false;
        ifs_.clear();
        ifs_.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        if (!ifs_.good()) return false;
        pos_ = len_ = 0ULL;
        file_pos_ = off;
        return true;
    }

    template <typename T>
    bool read_pod(T& v) { return read_exact(&v, sizeof(T)); }

    bool read_string(std::string& out, uint64_t max_len = 64ULL * 1024ULL * 1024ULL) {
        uint64_t n = 0ULL;
        if (!read_pod(n) || n > max_len) return false;
        out.resize(static_cast<size_t>(n));
        if (n > 0ULL && !read_exact(out.data(), static_cast<size_t>(n))) return false;
        return true;
    }

    bool skip_string() {
        uint64_t n = 0ULL;
        if (!read_pod(n)) return false;
        return skip(n);
    }

private:
    bool refill() {
        pos_ = len_ = 0ULL;
        if (file_pos_ >= file_size_) return false;
        const uint64_t rem = file_size_ - file_pos_;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, buf_.size()));
        ifs_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(want));
        const auto got = ifs_.gcount();
        if (got <= 0) return false;
        len_ = static_cast<size_t>(got);
        return true;
    }

    std::ifstream        ifs_;
    std::vector<uint8_t> buf_;
    size_t               pos_       = 0ULL;
    size_t               len_       = 0ULL;
    uint64_t             file_pos_  = 0ULL;
    uint64_t             file_size_ = 0ULL;
};

uint32_t meta_scalar_width(uint32_t t) noexcept {
    switch (t) {
        case kMetaUint8:
        case kMetaInt8:
        case kMetaBool:    return 1U;
        case kMetaUint16:
        case kMetaInt16:   return 2U;
        case kMetaUint32:
        case kMetaInt32:
        case kMetaFloat32: return 4U;
        case kMetaUint64:
        case kMetaInt64:
        case kMetaFloat64: return 8U;
        default:           return 0U;
    }
}

bool skip_meta(DraftGgufReader& r, uint32_t t) {
    const uint32_t w = meta_scalar_width(t);
    if (w > 0U) return r.skip(w);
    if (t == kMetaString) return r.skip_string();
    if (t == kMetaArray) {
        uint32_t et = 0U;
        uint64_t cnt = 0ULL;
        if (!r.read_pod(et) || !r.read_pod(cnt)) return false;
        const uint32_t ew = meta_scalar_width(et);
        if (ew > 0U) return r.skip(cnt * static_cast<uint64_t>(ew));
        for (uint64_t i = 0ULL; i < cnt; ++i) {
            if (!skip_meta(r, et)) return false;
        }
        return true;
    }
    return false;
}

bool read_u64_meta(DraftGgufReader& r, uint32_t t, uint64_t& out) {
    switch (t) {
        case kMetaUint8:  { uint8_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt8:   { int8_t   v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint16: { uint16_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt16:  { int16_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint32: { uint32_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt32:  { int32_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint64: { uint64_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt64:  { int64_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        default:          return false;
    }
}

bool read_f64_meta(DraftGgufReader& r, uint32_t t, double& out) {
    if (t == kMetaFloat32) { float  v = 0.0f; if (!r.read_pod(v)) return false; out = v; return true; }
    if (t == kMetaFloat64) { double v = 0.0;  if (!r.read_pod(v)) return false; out = v; return true; }
    uint64_t iv = 0ULL;
    if (!read_u64_meta(r, t, iv)) return false;
    out = static_cast<double>(iv);
    return true;
}

bool key_has_suffix(const std::string& key, const std::string& arch, const char* suffix) {
    if (!arch.empty()) {
        const size_t alen = arch.size();
        const size_t slen = std::strlen(suffix);
        if (key.size() == alen + 1ULL + slen &&
            key.compare(0ULL, alen, arch) == 0 &&
            key[alen] == '.' &&
            key.compare(alen + 1ULL, slen, suffix) == 0) {
            return true;
        }
    }
    const size_t dot = key.find('.');
    return (dot != std::string::npos && key.compare(dot + 1ULL, std::string::npos, suffix) == 0);
}

float fp16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400U) == 0U) { m <<= 1; --e; }
            m &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

float bf16_bits_to_f32_host(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

bool cuda_ok(cudaError_t err, const char* what, std::string& out_error) {
    if (err == cudaSuccess) return true;
    std::ostringstream oss;
    oss << what << " that bai: " << cudaGetErrorString(err);
    out_error = oss.str();
    return false;
}

// ============================================================================
// 2. CUDA Kernels rieng cho Qwen3DraftEngine:
//    - Fallback Q8_0 / F16 / BF16 / F32 GEMV & Dequant-to-FP16
//    - Single-Node Tree QK-Norm + NeoX RoPE + FP8 KV Write
//    - Single-Node Tree GQA Attention (pass 256-bit mask truc tiep qua tham so)
//    - SwiGLU (Q8_K / FP16) & Exact 2-Stage GPU Top-8 Softmax
// ============================================================================

__device__ __forceinline__ float d_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    return v;
}

__device__ __forceinline__ float d_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
    return v;
}

__device__ __forceinline__ float d_block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = d_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = d_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float d_block_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = d_warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : -FLT_MAX;
    if (warp == 0) {
        out = d_warp_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Dequant Q8_0 / F16 / BF16 / F32 -> FP16 (cho Tensor Core hoac dequant token_embd)
__global__ void dequant_q8_0_to_fp16_kernel(
    const vortex::kernels::block_q8_0* __restrict__ src,
    __half* __restrict__                            dst,
    int                                             num_blocks
) {
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int i   = threadIdx.x; // 0..31
    if (blk < num_blocks) {
        const float d = __half2float(src[blk].d);
        dst[static_cast<size_t>(blk) * 32 + i] = __float2half_rn(d * static_cast<float>(src[blk].qs[i]));
    }
}

__global__ void dequant_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src,
    __half* __restrict__         dst,
    int                          n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float f = __uint_as_float(static_cast<uint32_t>(src[idx]) << 16);
        dst[idx] = __float2half_rn(f);
    }
}

__global__ void dequant_f32_to_fp16_kernel(
    const float* __restrict__ src,
    __half* __restrict__      dst,
    int                       n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

// Warp-per-row Q8_0 GEMV/Small-Batch GEMM (fallback nhanh khi Qwen3-1.7B dung Q8_0 cho embd/output/v)
__global__ void gemm_q8_0_f32_kernel(
    const vortex::kernels::block_q8_0* __restrict__ W,
    const float* __restrict__                       X,
    float* __restrict__                             Y,
    int                                             out_rows,
    int                                             in_cols,
    bool                                            add_residual
) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    const int num_blks = in_cols >> 5;
    const vortex::kernels::block_q8_0* w_row = W + static_cast<size_t>(row) * num_blks;
    const float* x_row = X + static_cast<size_t>(tok) * in_cols;

    float acc = 0.0f;
    for (int b = 0; b < num_blks; ++b) {
        const float d = __half2float(w_row[b].d);
        acc += (d * static_cast<float>(w_row[b].qs[lane])) * x_row[b * 32 + lane];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tok) * out_rows + row];
        dst = add_residual ? (dst + acc) : acc;
    }
}

__global__ void gemm_f16_f32_kernel(
    const __half* __restrict__ W,
    const float* __restrict__  X,
    float* __restrict__        Y,
    int                        out_rows,
    int                        in_cols,
    bool                       add_residual
) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    const __half* w_row = W + static_cast<size_t>(row) * in_cols;
    const float*  x_row = X + static_cast<size_t>(tok) * in_cols;

    float acc = 0.0f;
    for (int c = lane; c < in_cols; c += 32) {
        acc += __half2float(w_row[c]) * x_row[c];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tok) * out_rows + row];
        dst = add_residual ? (dst + acc) : acc;
    }
}

__global__ void gemm_bf16_f32_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__    X,
    float* __restrict__          Y,
    int                          out_rows,
    int                          in_cols,
    bool                         add_residual
) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    const uint16_t* w_row = W + static_cast<size_t>(row) * in_cols;
    const float*    x_row = X + static_cast<size_t>(tok) * in_cols;

    float acc = 0.0f;
    for (int c = lane; c < in_cols; c += 32) {
        const float wv = __uint_as_float(static_cast<uint32_t>(w_row[c]) << 16);
        acc += wv * x_row[c];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tok) * out_rows + row];
        dst = add_residual ? (dst + acc) : acc;
    }
}

__global__ void gemm_f32_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__       Y,
    int                       out_rows,
    int                       in_cols,
    bool                      add_residual
) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    const float* w_row = W + static_cast<size_t>(row) * in_cols;
    const float* x_row = X + static_cast<size_t>(tok) * in_cols;

    float acc = 0.0f;
    for (int c = lane; c < in_cols; c += 32) {
        acc += w_row[c] * x_row[c];
    }
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float& dst = Y[static_cast<size_t>(tok) * out_rows + row];
        dst = add_residual ? (dst + acc) : acc;
    }
}

// SwiGLU + Q8_K quantize (dung chung cho FFN Dense 6144 chieu)
__global__ void draft_swiglu_q8_k_kernel(
    const float* __restrict__                 gate,
    const float* __restrict__                 up,
    vortex::kernels::block_q8_K* __restrict__ out_q8,
    int                                       num_k_blocks
) {
    __shared__ float smem[8];
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;

    const size_t idx = (static_cast<size_t>(row) * num_k_blocks + blk) * vortex::kernels::QK_K + tid;
    const float  val = d_silu(gate[idx]) * up[idx];

    const float amax   = d_block_max_256(fabsf(val), smem);
    const float d      = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float iscale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q = __float2int_rn(val * iscale);
    q = max(-127, min(127, q));

    auto& dst = out_q8[static_cast<size_t>(row) * num_k_blocks + blk];
    dst.qs[tid] = static_cast<int8_t>(q);

    int gsum = q;
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 8);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 4);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 2);
    gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, 1);
    if ((tid & 15) == 0) dst.bsums[tid >> 4] = static_cast<int16_t>(gsum);
    if (tid == 0)        dst.d = d;
}

__global__ void draft_swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__       out,
    int                       n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = d_silu(gate[idx]) * up[idx];
}

__global__ void draft_swiglu_fp16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__      out,
    int                       n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = __float2half_rn(d_silu(gate[idx]) * up[idx]);
}

// Single-node Tree QK-Norm (tuy chon) + NeoX RoPE + FP8 KV Write tai kv_slot = base_past_len + node_slot
__global__ void draft_single_node_qknorm_rope_fp8_kv_kernel(
    float* __restrict__         d_q,
    float* __restrict__         d_k,
    const float* __restrict__   d_v,
    const float* __restrict__   d_q_norm_w, // nullptr neu model khong co QK-Norm
    const float* __restrict__   d_k_norm_w,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    __half* __restrict__        k_scales,
    __half* __restrict__        v_scales,
    int                         layer_idx,
    int                         max_seq_len,
    int                         kv_slot,
    int                         rope_pos,
    int                         num_q_heads,
    int                         num_kv_heads,
    int                         head_dim,
    float                       rms_eps,
    float                       rope_theta
) {
    __shared__ float s_head[128];
    __shared__ float s_red[4];

    const int h_global = blockIdx.x;
    const int d        = threadIdx.x; // 0..127
    const int half_dim = head_dim >> 1;
    const int lane     = d & 31;
    const int warp     = d >> 5;

    if (h_global < num_q_heads) {
        float* q_ptr = d_q + static_cast<size_t>(h_global) * head_dim;
        float val = q_ptr[d];
        if (d_q_norm_w != nullptr) {
            float ws = d_warp_sum(val * val);
            if (lane == 0) s_red[warp] = ws;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = d_warp_sum(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
            }
            __syncthreads();
            val = val * s_red[0] * d_q_norm_w[d];
        }
        s_head[d] = val;
        __syncthreads();

        if (d < half_dim) {
            const double exp_v = -2.0 * static_cast<double>(d) / static_cast<double>(head_dim);
            const double ang   = static_cast<double>(rope_pos) * pow(static_cast<double>(rope_theta), exp_v);
            const float  c     = static_cast<float>(cos(ang));
            const float  s     = static_cast<float>(sin(ang));
            const float  x0    = s_head[d];
            const float  x1    = s_head[d + half_dim];
            q_ptr[d]            = x0 * c - x1 * s;
            q_ptr[d + half_dim] = x0 * s + x1 * c;
        }
    } else {
        const int    kvh   = h_global - num_q_heads;
        float*       k_ptr = d_k + static_cast<size_t>(kvh) * head_dim;
        const float* v_ptr = d_v + static_cast<size_t>(kvh) * head_dim;

        float val = k_ptr[d];
        if (d_k_norm_w != nullptr) {
            float ws = d_warp_sum(val * val);
            if (lane == 0) s_red[warp] = ws;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = d_warp_sum(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
            }
            __syncthreads();
            val = val * s_red[0] * d_k_norm_w[d];
        }
        s_head[d] = val;
        __syncthreads();

        if (d < half_dim) {
            const double exp_v = -2.0 * static_cast<double>(d) / static_cast<double>(head_dim);
            const double ang   = static_cast<double>(rope_pos) * pow(static_cast<double>(rope_theta), exp_v);
            const float  c     = static_cast<float>(cos(ang));
            const float  s     = static_cast<float>(sin(ang));
            const float  x0    = s_head[d];
            const float  x1    = s_head[d + half_dim];
            const float  r0    = x0 * c - x1 * s;
            const float  r1    = x0 * s + x1 * c;
            s_head[d]            = r0;
            s_head[d + half_dim] = r1;
            k_ptr[d]             = r0;
            k_ptr[d + half_dim]  = r1;
        }
        __syncthreads();

        const float k_rot = s_head[d];
        float kw = d_warp_max(fabsf(k_rot));
        if (lane == 0) s_red[warp] = kw;
        __syncthreads();
        if (warp == 0) {
            float amax = (lane < 4) ? s_red[lane] : 0.0f;
            amax = d_warp_max(amax);
            if (lane == 0) {
                const __half hsc    = __float2half_rn(fmaxf(amax / kFp8E4M3Max, kFp8ScaleFloor));
                const size_t sc_idx = (static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh;
                k_scales[sc_idx]    = hsc;
                s_red[0]            = 1.0f / __half2float(hsc);
            }
        }
        __syncthreads();

        const size_t kv_base =
            ((static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh) * head_dim;
        k_cache[kv_base + d] = __nv_fp8_e4m3(fminf(fmaxf(k_rot * s_red[0], -kFp8E4M3Max), kFp8E4M3Max));

        const float v_val = v_ptr[d];
        float vw = d_warp_max(fabsf(v_val));
        if (lane == 0) s_red[warp] = vw;
        __syncthreads();
        if (warp == 0) {
            float amax = (lane < 4) ? s_red[lane] : 0.0f;
            amax = d_warp_max(amax);
            if (lane == 0) {
                const __half hsc    = __float2half_rn(fmaxf(amax / kFp8E4M3Max, kFp8ScaleFloor));
                const size_t sc_idx = (static_cast<size_t>(layer_idx) * max_seq_len + kv_slot) * num_kv_heads + kvh;
                v_scales[sc_idx]    = hsc;
                s_red[0]            = 1.0f / __half2float(hsc);
            }
        }
        __syncthreads();

        v_cache[kv_base + d] = __nv_fp8_e4m3(fminf(fmaxf(v_val * s_red[0], -kFp8E4M3Max), kFp8E4M3Max));
    }
}

// Single-node Tree GQA Attention (truyen truc tiep 256-bit mask qua thanh ghi -> 0 H2D!)
__global__ void draft_single_node_tree_attn_fp8_kernel(
    const float* __restrict__         d_q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __half* __restrict__        k_scales,
    const __half* __restrict__        v_scales,
    float* __restrict__               d_attn_out,
    int                               layer_idx,
    int                               max_seq_len,
    int                               base_past_len,
    int                               node_slot,
    int                               num_q_heads,
    int                               num_kv_heads,
    int                               head_dim,
    uint64_t                          mask0,
    uint64_t                          mask1,
    uint64_t                          mask2,
    uint64_t                          mask3
) {
    constexpr int kNumWarps = 8;
    __shared__ float s_m[kNumWarps];
    __shared__ float s_l[kNumWarps];
    __shared__ float s_o[kNumWarps][128];

    const int qh   = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kvh  = qh / (num_q_heads / num_kv_heads);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const float* q_ptr = d_q + static_cast<size_t>(qh) * head_dim;
    const float q0 = q_ptr[lane];
    const float q1 = q_ptr[lane + 32];
    const float q2 = q_ptr[lane + 64];
    const float q3 = q_ptr[lane + 96];

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint64_t masks[4] = {mask0, mask1, mask2, mask3};
    const int kv_len = base_past_len + node_slot + 1;
    const size_t layer_scale_base = static_cast<size_t>(layer_idx) * max_seq_len;

    for (int t = warp; t < kv_len; t += kNumWarps) {
        if (t >= base_past_len) {
            const int j = t - base_past_len;
            if (((masks[j >> 6] >> (j & 63)) & 1ULL) == 0ULL) {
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
        dot = d_warp_sum(dot) * k_sc * inv_sqrt_d;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p_val = expf(dot - m_new);
        const float pv_sc = p_val * v_sc;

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

    const int d = threadIdx.x;
    if (d < head_dim) {
        float m_global = -FLT_MAX;
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
        }
        float l_global = 0.0f;
        float o_global = 0.0f;
        for (int w = 0; w < kNumWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float sw = expf(s_m[w] - m_global);
                l_global += s_l[w] * sw;
                o_global += s_o[w][d] * sw;
            }
        }
        d_attn_out[static_cast<size_t>(qh) * head_dim + d] = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
    }
}

// 2-Stage Exact Full-Vocab Softmax + Top-8 Extraction tren GPU (tranh D2H 600 KiB logits moi buoc Draft)
struct BlockTopKScratch {
    float   block_max;
    float   block_sum_exp;
    float   top_vals[kDraftTopK];
    int32_t top_ids[kDraftTopK];
};

__global__ void draft_topk_stage1_kernel(
    const float* __restrict__     logits,
    int                           vocab_size,
    BlockTopKScratch* __restrict__ out_blocks
) {
    __shared__ float   smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float   s_picked_v[kDraftTopK];
    __shared__ int32_t s_picked_i[kDraftTopK];

    const int blk   = blockIdx.x;
    const int tid   = threadIdx.x; // 0..255
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const int chunk = (vocab_size + kTopKStage1Blks - 1) / kTopKStage1Blks;
    const int start = blk * chunk;
    const int end   = min(vocab_size, start + chunk);

    // 1. Block max
    float local_max = -FLT_MAX;
    for (int i = start + tid; i < end; i += blockDim.x) {
        local_max = fmaxf(local_max, logits[i]);
    }
    const float b_max = d_block_max_256(local_max, smem_v);

    // 2. Block sum_exp
    float local_sum = 0.0f;
    for (int i = start + tid; i < end; i += blockDim.x) {
        local_sum += expf(logits[i] - b_max);
    }
    const float b_sum = d_block_sum_256(local_sum, smem_v);

    // 3. Exact block Top-K (8 pass tren <= 5 phan tu/thread)
    for (int k = 0; k < kDraftTopK; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = -1;
        for (int i = start + tid; i < end; i += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (i == s_picked_i[p]) { skip = true; break; }
            }
            if (!skip) {
                const float v = logits[i];
                if (v > bv) {
                    bv = v;
                    bi = i;
                }
            }
        }

        // Warp argmax reduction
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp] = bv;
            smem_i[warp] = bi;
        }
        __syncthreads();

        if (warp == 0) {
            float   wv = (lane < 8) ? smem_v[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? smem_i[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFU, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_picked_v[k] = wv;
                s_picked_i[k] = wi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_blocks[blk].block_max     = b_max;
        out_blocks[blk].block_sum_exp = b_sum;
        for (int k = 0; k < kDraftTopK; ++k) {
            out_blocks[blk].top_vals[k] = s_picked_v[k];
            out_blocks[blk].top_ids[k]  = s_picked_i[k];
        }
    }
}

__global__ void draft_topk_stage2_kernel(
    const BlockTopKScratch* __restrict__ blocks,
    DraftTopKResult* __restrict__        out_result
) {
    if (threadIdx.x != 0) return;

    float g_max = -FLT_MAX;
    for (int b = 0; b < kTopKStage1Blks; ++b) {
        g_max = fmaxf(g_max, blocks[b].block_max);
    }

    float g_sum = 0.0f;
    for (int b = 0; b < kTopKStage1Blks; ++b) {
        if (blocks[b].block_sum_exp > 0.0f) {
            g_sum += blocks[b].block_sum_exp * expf(blocks[b].block_max - g_max);
        }
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    float   best_v[kDraftTopK];
    int32_t best_i[kDraftTopK];
    for (int k = 0; k < kDraftTopK; ++k) {
        best_v[k] = -FLT_MAX;
        best_i[k] = 0;
    }

    for (int b = 0; b < kTopKStage1Blks; ++b) {
        for (int j = 0; j < kDraftTopK; ++j) {
            const int32_t id = blocks[b].top_ids[j];
            if (id < 0) continue;
            const float v = blocks[b].top_vals[j];
            if (v > best_v[kDraftTopK - 1]) {
                int pos = kDraftTopK - 1;
                while (pos > 0 && v > best_v[pos - 1]) {
                    best_v[pos] = best_v[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    --pos;
                }
                best_v[pos] = v;
                best_i[pos] = id;
            }
        }
    }

    for (int k = 0; k < kDraftTopK; ++k) {
        out_result->token_ids[k] = best_i[k];
        out_result->probs[k]     = expf(best_v[k] - g_max) * inv_sum;
    }
}

struct DraftLayerWeights {
    float*      d_attn_norm   = nullptr;
    float*      d_attn_q_norm = nullptr; // nullptr neu khong co QK-Norm
    float*      d_attn_k_norm = nullptr;
    float*      d_ffn_norm    = nullptr;
    const void* d_wq          = nullptr;
    const void* d_wk          = nullptr;
    const void* d_wv          = nullptr;
    const void* d_wo          = nullptr;
    const void* d_wgate       = nullptr;
    const void* d_wup         = nullptr;
    const void* d_wdown       = nullptr;
    uint8_t     type_q        = kQuantUnknown;
    uint8_t     type_k        = kQuantUnknown;
    uint8_t     type_v        = kQuantUnknown;
    uint8_t     type_o        = kQuantUnknown;
    uint8_t     type_gate     = kQuantUnknown;
    uint8_t     type_up       = kQuantUnknown;
    uint8_t     type_down     = kQuantUnknown;
};

struct RawDraftTensor {
    std::string name;
    uint32_t    n_dims     = 0U;
    uint64_t    ne[4]      = {1, 1, 1, 1};
    uint32_t    qtype      = 0U;
    uint64_t    abs_offset = 0ULL;
    uint64_t    bytes      = 0ULL;
};

bool is_kquant_supported_by_dp4a(uint8_t qtype) noexcept {
    switch (qtype) {
        case kQuantQ2_K:
        case kQuantQ3_K:
        case kQuantQ4_K:
        case kQuantQ5_K:
        case kQuantQ6_K:
        case kQuantIQ2_XXS:
        case kQuantIQ2_XS:
        case kQuantIQ3_XXS:
        case kQuantIQ1_S:
        case kQuantIQ4_NL:
        case kQuantIQ3_S:
        case kQuantIQ2_S:
        case kQuantIQ4_XS:
        case kQuantIQ1_M:
            return true;
        default:
            return false;
    }
}

} // namespace

// ============================================================================
// PersistentNGramCache Implementation
// ============================================================================

uint64_t PersistentNGramCache::hash_ngram(const int32_t* ptr, int n) noexcept {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

void PersistentNGramCache::insert_capped(
    std::unordered_map<uint64_t, int32_t>& m,
    uint64_t                               k,
    int32_t                                v,
    size_t                                 cap
) {
    if (m.size() >= cap && m.find(k) == m.end()) {
        // Xoa nhe khi qua tran de giu RAM co dinh
        m.clear();
    }
    m[k] = v;
}

void PersistentNGramCache::ingest(const std::vector<int32_t>& tokens, size_t start_idx) {
    const size_t n = tokens.size();
    if (n < 3ULL) return;
    const size_t begin = std::max<size_t>(start_idx, 2ULL);
    for (size_t i = begin; i < n; ++i) {
        const int32_t next_tok = tokens[i];
        insert_capped(map2_, hash_ngram(&tokens[i - 2ULL], 2), next_tok, max_entries_);
        if (i >= 3ULL) {
            insert_capped(map3_, hash_ngram(&tokens[i - 3ULL], 3), next_tok, max_entries_);
        }
        if (i >= 4ULL) {
            insert_capped(map4_, hash_ngram(&tokens[i - 4ULL], 4), next_tok, max_entries_);
        }
    }
}

void PersistentNGramCache::push_tail(const std::vector<int32_t>& history) {
    const size_t n = history.size();
    if (n < 3ULL) return;
    const int32_t next_tok = history[n - 1ULL];
    insert_capped(map2_, hash_ngram(&history[n - 3ULL], 2), next_tok, max_entries_);
    if (n >= 4ULL) {
        insert_capped(map3_, hash_ngram(&history[n - 4ULL], 3), next_tok, max_entries_);
    }
    if (n >= 5ULL) {
        insert_capped(map4_, hash_ngram(&history[n - 5ULL], 4), next_tok, max_entries_);
    }
}

size_t PersistentNGramCache::predict_continuation(
    const std::vector<int32_t>& context,
    size_t                      max_len,
    std::vector<int32_t>&       out_tokens
) const {
    out_tokens.clear();
    if (max_len == 0ULL || context.size() < 2ULL) return 0ULL;

    // Giu cua so truot 4 token gan nhat de mo rong nhieu buoc lien tiep
    std::vector<int32_t> window;
    const size_t keep = std::min<size_t>(context.size(), 4ULL);
    window.assign(context.end() - static_cast<std::ptrdiff_t>(keep), context.end());
    window.reserve(keep + max_len);

    for (size_t step = 0ULL; step < max_len; ++step) {
        const size_t wn = window.size();
        int32_t predicted = -1;

        if (wn >= 4ULL) {
            const auto it4 = map4_.find(hash_ngram(&window[wn - 4ULL], 4));
            if (it4 != map4_.end()) predicted = it4->second;
        }
        if (predicted < 0 && wn >= 3ULL) {
            const auto it3 = map3_.find(hash_ngram(&window[wn - 3ULL], 3));
            if (it3 != map3_.end()) predicted = it3->second;
        }
        if (predicted < 0 && wn >= 2ULL && step == 0ULL) {
            // 2-gram chi dung o buoc dau khi can bat dau khop (tranh drift qua xa)
            const auto it2 = map2_.find(hash_ngram(&window[wn - 2ULL], 2));
            if (it2 != map2_.end()) predicted = it2->second;
        }

        if (predicted < 0) break;
        out_tokens.push_back(predicted);
        window.push_back(predicted);
    }
    return out_tokens.size();
}

// ============================================================================
// Qwen3DraftEngine::Impl
// ============================================================================

struct Qwen3DraftEngine::Impl {
    bool                                 initialized        = false;
    Qwen3DraftConfig                     cfg{};
    int                                  max_batch          = 64;
    int                                  past_len           = 0;
    uint64_t                             vram_alloc_bytes   = 0ULL;

    cublasHandle_t                       cublas             = nullptr;
    cudaStream_t                         stream             = nullptr;

    // Weights Pool (1 khoi cudaMalloc duy nhat -> 0 phan manh VRAM)
    void*                                d_weights_pool     = nullptr;
    const void*                          d_token_embd       = nullptr;
    uint8_t                              type_token_embd    = kQuantUnknown;
    size_t                               embd_row_bytes     = 0ULL;
    const float*                         d_output_norm      = nullptr;
    const void*                          d_lm_head          = nullptr;
    uint8_t                              type_lm_head       = kQuantUnknown;
    std::vector<DraftLayerWeights>       layers;

    // FP8 KV Cache
    kernels::Qwen3Fp8KvCacheView         kv_cache{};

    // Scratchpad
    void*                                d_ws_raw           = nullptr;
    float*                               d_hidden           = nullptr;
    float*                               d_norm             = nullptr;
    float*                               d_q                = nullptr;
    float*                               d_k                = nullptr;
    float*                               d_v                = nullptr;
    float*                               d_attn_out         = nullptr;
    float*                               d_gate             = nullptr;
    float*                               d_up               = nullptr;
    float*                               d_ffn_act          = nullptr;
    vortex::kernels::block_q8_K*         d_q8_h             = nullptr;
    vortex::kernels::block_q8_K*         d_q8_inter         = nullptr;
    __half*                              d_tc_act_fp16      = nullptr;
    __half*                              d_tc_w_tile        = nullptr;
    float*                               d_logits           = nullptr;
    BlockTopKScratch*                    d_topk_stage1      = nullptr;
    DraftTopKResult*                     d_topk_res         = nullptr;
    int32_t*                             d_kv_accepted      = nullptr;

    DraftTopKResult*                     h_topk_res_pin     = nullptr;

    void shutdown_all() noexcept {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (cublas != nullptr) {
            cublasDestroy(cublas);
            cublas = nullptr;
        }

        auto free_dev = [](auto*& p) noexcept {
            if (p != nullptr) { cudaFree(p); p = nullptr; }
        };
        free_dev(d_weights_pool);
        free_dev(d_ws_raw);
        free_dev(kv_cache.k_cache);
        free_dev(kv_cache.v_cache);
        free_dev(kv_cache.k_scales);
        free_dev(kv_cache.v_scales);
        kv_cache = kernels::Qwen3Fp8KvCacheView{};

        if (h_topk_res_pin != nullptr) {
            cudaFreeHost(h_topk_res_pin);
            h_topk_res_pin = nullptr;
        }

        layers.clear();
        d_token_embd     = nullptr;
        d_output_norm    = nullptr;
        d_lm_head        = nullptr;
        d_hidden         = nullptr;
        d_norm           = nullptr;
        d_q              = nullptr;
        d_k              = nullptr;
        d_v              = nullptr;
        d_attn_out       = nullptr;
        d_gate           = nullptr;
        d_up             = nullptr;
        d_ffn_act        = nullptr;
        d_q8_h           = nullptr;
        d_q8_inter       = nullptr;
        d_tc_act_fp16    = nullptr;
        d_tc_w_tile      = nullptr;
        d_logits         = nullptr;
        d_topk_stage1    = nullptr;
        d_topk_res       = nullptr;
        d_kv_accepted    = nullptr;

        past_len         = 0;
        vram_alloc_bytes = 0ULL;
        initialized      = false;
    }

    bool dequant_weight_tile_to_fp16(
        uint8_t     qtype,
        const void* d_src,
        __half*     d_dst_fp16,
        int         tile_rows,
        int         in_cols
    ) const {
        if (is_kquant_supported_by_dp4a(qtype)) {
            return vortex::kernels::launch_dequant_kquant_to_fp16(
                qtype, d_src, d_dst_fp16, tile_rows, in_cols / vortex::kernels::QK_K, stream
            );
        }
        const int total_elems = tile_rows * in_cols;
        if (qtype == kQuantQ8_0) {
            const int num_blks = total_elems / 32;
            const dim3 block(32U, 8U);
            const dim3 grid(static_cast<unsigned int>((num_blks + 7) / 8));
            dequant_q8_0_to_fp16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const vortex::kernels::block_q8_0*>(d_src), d_dst_fp16, num_blks
            );
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype == kQuantF16) {
            return cudaMemcpyAsync(d_dst_fp16, d_src, static_cast<size_t>(total_elems) * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
        }
        if (qtype == kQuantBF16) {
            dequant_bf16_to_fp16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
                static_cast<const uint16_t*>(d_src), d_dst_fp16, total_elems
            );
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype == kQuantF32) {
            dequant_f32_to_fp16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
                static_cast<const float*>(d_src), d_dst_fp16, total_elems
            );
            return cudaGetLastError() == cudaSuccess;
        }
        return false;
    }

    // GEMM/GEMV da dang cho Draft:
    //   - K-Quant + B < 16  : __dp4a micro-tile (<= 8)
    //   - Q8_0/F16/BF16/F32 + B < 16 : Warp-per-row kernel truc tiep (0 overhead dequant)
    //   - B >= 16           : Dequant FP16 tile + cublasGemmEx Tensor Core
    bool linear_forward(
        uint8_t                            qtype,
        const void*                        d_W,
        const float*                       d_X_f32,
        const vortex::kernels::block_q8_K* d_X_q8,
        const __half*                      d_X_fp16,
        float*                             d_Y,
        int                                out_rows,
        int                                in_cols,
        int                                batch,
        bool                               add_residual
    ) const {
        if (batch >= kDraftTcBatchThr) {
            const size_t w_row_bytes   = static_cast<size_t>(moe_quant_row_bytes(qtype, static_cast<uint64_t>(in_cols)));
            const int    max_tile_rows = std::max(1, static_cast<int>(kDraftTcTileHalf / static_cast<size_t>(in_cols)));
            const float  alpha         = 1.0f;
            const float  beta          = add_residual ? 1.0f : 0.0f;
            const auto*  w_base        = static_cast<const uint8_t*>(d_W);

            for (int r0 = 0; r0 < out_rows; r0 += max_tile_rows) {
                const int tile_rows = std::min(max_tile_rows, out_rows - r0);
                const void* d_src   = w_base + static_cast<size_t>(r0) * w_row_bytes;
                const __half* d_w_fp16 = d_tc_w_tile;
                if (qtype == kQuantF16) {
                    d_w_fp16 = static_cast<const __half*>(d_src);
                } else if (!dequant_weight_tile_to_fp16(qtype, d_src, d_tc_w_tile, tile_rows, in_cols)) {
                    return false;
                }
                const cublasStatus_t st = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tile_rows, batch, in_cols,
                    &alpha,
                    d_w_fp16, CUDA_R_16F, in_cols,
                    d_X_fp16, CUDA_R_16F, in_cols,
                    &beta,
                    d_Y + r0, CUDA_R_32F, out_rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                if (st != CUBLAS_STATUS_SUCCESS) return false;
            }
            return true;
        }

        if (is_kquant_supported_by_dp4a(qtype)) {
            const int nb = in_cols / vortex::kernels::QK_K;
            int off = 0;
            while (off < batch) {
                const int chunk = std::min(vortex::kernels::kMaxBatchTokens, batch - off);
                if (!vortex::kernels::launch_kquant_gemm(
                        qtype, d_W,
                        d_X_q8 + static_cast<size_t>(off) * nb,
                        d_Y    + static_cast<size_t>(off) * out_rows,
                        out_rows, nb, chunk, add_residual, stream)) {
                    return false;
                }
                off += chunk;
            }
            return true;
        }

        const dim3 grid(static_cast<unsigned int>((out_rows + 3) / 4), static_cast<unsigned int>(batch));
        if (qtype == kQuantQ8_0) {
            gemm_q8_0_f32_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const vortex::kernels::block_q8_0*>(d_W), d_X_f32, d_Y, out_rows, in_cols, add_residual
            );
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype == kQuantF16) {
            gemm_f16_f32_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const __half*>(d_W), d_X_f32, d_Y, out_rows, in_cols, add_residual
            );
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype == kQuantBF16) {
            gemm_bf16_f32_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const uint16_t*>(d_W), d_X_f32, d_Y, out_rows, in_cols, add_residual
            );
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype == kQuantF32) {
            gemm_f32_f32_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const float*>(d_W), d_X_f32, d_Y, out_rows, in_cols, add_residual
            );
            return cudaGetLastError() == cudaSuccess;
        }
        return false;
    }

    bool lookup_embeddings_on_device(const int32_t* token_ids, int batch) const {
        const int H = static_cast<int>(cfg.hidden_dim);
        const auto* base = static_cast<const uint8_t*>(d_token_embd);
        for (int b = 0; b < batch; ++b) {
            int32_t tid = token_ids[b];
            if (tid < 0 || static_cast<uint32_t>(tid) >= cfg.vocab_size) tid = 0;
            const void* src_row = base + static_cast<size_t>(tid) * embd_row_bytes;
            float*      dst_row = d_hidden + static_cast<size_t>(b) * H;
            if (!dequant_weight_tile_to_fp16(type_token_embd, src_row, d_tc_w_tile, 1, H) ||
                !kernels::launch_fp16_to_fp32(d_tc_w_tile, dst_row, H, stream)) {
                return false;
            }
        }
        return true;
    }

    bool forward_layer_common(
        int                            layer_idx,
        int                            batch,
        bool                           single_tree_mode,
        int                            base_past_len,
        int                            node_slot,
        int                            rope_pos,
        const std::array<uint64_t, 4>& mask4
    ) const {
        const auto& L    = layers[static_cast<size_t>(layer_idx)];
        const int   H    = static_cast<int>(cfg.hidden_dim);
        const int   Q    = static_cast<int>(cfg.q_dim());
        const int   KV   = static_cast<int>(cfg.kv_dim());
        const int   I    = static_cast<int>(cfg.ffn_inter_dim);
        const int   n_q  = static_cast<int>(cfg.num_q_heads);
        const int   n_kv = static_cast<int>(cfg.num_kv_heads);
        const int   hd   = static_cast<int>(cfg.head_dim);
        const bool  tc   = (batch >= kDraftTcBatchThr);

        // 1. Attention RMSNorm
        if (!kernels::launch_rmsnorm(d_hidden, L.d_attn_norm, d_norm, batch, H, cfg.rms_eps, stream)) {
            return false;
        }
        if (tc) {
            if (!kernels::launch_fp32_to_fp16(d_norm, d_tc_act_fp16, batch * H, stream)) return false;
        } else {
            if (!kernels::launch_quantize_fp32_to_q8_k(d_norm, d_q8_h, batch, H, stream)) return false;
        }

        // 2. Q, K, V projections
        if (!linear_forward(L.type_q, L.d_wq, d_norm, d_q8_h, d_tc_act_fp16, d_q, Q,  H, batch, false) ||
            !linear_forward(L.type_k, L.d_wk, d_norm, d_q8_h, d_tc_act_fp16, d_k, KV, H, batch, false) ||
            !linear_forward(L.type_v, L.d_wv, d_norm, d_q8_h, d_tc_act_fp16, d_v, KV, H, batch, false)) {
            return false;
        }

        // 3. QK-Norm + NeoX RoPE + FP8 KV Write + GQA Attention
        if (single_tree_mode) {
            const int kv_slot = base_past_len + node_slot;
            draft_single_node_qknorm_rope_fp8_kv_kernel<<<static_cast<unsigned int>(n_q + n_kv), 128, 0, stream>>>(
                d_q, d_k, d_v, L.d_attn_q_norm, L.d_attn_k_norm,
                kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scales, kv_cache.v_scales,
                layer_idx, kv_cache.max_seq_len, kv_slot, rope_pos,
                n_q, n_kv, hd, cfg.rms_eps, cfg.rope_theta
            );
            if (cudaGetLastError() != cudaSuccess) return false;

            draft_single_node_tree_attn_fp8_kernel<<<static_cast<unsigned int>(n_q), 256, 0, stream>>>(
                d_q, kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scales, kv_cache.v_scales,
                d_attn_out, layer_idx, kv_cache.max_seq_len, base_past_len, node_slot,
                n_q, n_kv, hd, mask4[0], mask4[1], mask4[2], mask4[3]
            );
            if (cudaGetLastError() != cudaSuccess) return false;
        } else {
            if (!kernels::launch_fused_qknorm_neox_rope_fp8_kv(
                    d_q, d_k, d_v, L.d_attn_q_norm, L.d_attn_k_norm,
                    kv_cache, layer_idx, base_past_len, batch,
                    n_q, n_kv, hd, cfg.rms_eps, cfg.rope_theta, nullptr, stream)) {
                return false;
            }
            if (!kernels::launch_gqa_attention_fp8(
                    d_q, kv_cache, d_attn_out, layer_idx, base_past_len, batch,
                    n_q, n_kv, hd, nullptr, stream)) {
                return false;
            }
        }

        // 4. Output Projection Wo + Residual
        if (tc) {
            if (!kernels::launch_fp32_to_fp16(d_attn_out, d_tc_act_fp16, batch * Q, stream)) return false;
        } else if (is_kquant_supported_by_dp4a(L.type_o)) {
            if (!kernels::launch_quantize_fp32_to_q8_k(d_attn_out, d_q8_h, batch, Q, stream)) return false;
        }
        if (!linear_forward(L.type_o, L.d_wo, d_attn_out, d_q8_h, d_tc_act_fp16, d_hidden, H, Q, batch, true)) {
            return false;
        }

        // 5. FFN RMSNorm
        if (!kernels::launch_rmsnorm(d_hidden, L.d_ffn_norm, d_norm, batch, H, cfg.rms_eps, stream)) {
            return false;
        }
        if (tc) {
            if (!kernels::launch_fp32_to_fp16(d_norm, d_tc_act_fp16, batch * H, stream)) return false;
        } else {
            if (!kernels::launch_quantize_fp32_to_q8_k(d_norm, d_q8_h, batch, H, stream)) return false;
        }

        // 6. Dense SwiGLU FFN: gate, up -> SwiGLU -> down + Residual
        if (!linear_forward(L.type_gate, L.d_wgate, d_norm, d_q8_h, d_tc_act_fp16, d_gate, I, H, batch, false) ||
            !linear_forward(L.type_up,   L.d_wup,   d_norm, d_q8_h, d_tc_act_fp16, d_up,   I, H, batch, false)) {
            return false;
        }

        const int inter_elems = batch * I;
        if (tc) {
            draft_swiglu_fp16_kernel<<<(inter_elems + 255) / 256, 256, 0, stream>>>(
                d_gate, d_up, d_tc_act_fp16, inter_elems
            );
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (is_kquant_supported_by_dp4a(L.type_down)) {
            const int nb_i = I / vortex::kernels::QK_K;
            draft_swiglu_q8_k_kernel<<<dim3(static_cast<unsigned int>(nb_i), static_cast<unsigned int>(batch)), 256, 0, stream>>>(
                d_gate, d_up, d_q8_inter, nb_i
            );
            if (cudaGetLastError() != cudaSuccess) return false;
        } else {
            draft_swiglu_f32_kernel<<<(inter_elems + 255) / 256, 256, 0, stream>>>(
                d_gate, d_up, d_ffn_act, inter_elems
            );
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        return linear_forward(L.type_down, L.d_wdown, d_ffn_act, d_q8_inter, d_tc_act_fp16, d_hidden, H, I, batch, true);
    }
};

// ============================================================================
// Qwen3DraftEngine Public API
// ============================================================================

Qwen3DraftEngine::Qwen3DraftEngine()
    : impl_(std::make_unique<Impl>()) {}

Qwen3DraftEngine::~Qwen3DraftEngine() {
    shutdown();
}

Qwen3DraftEngine::Qwen3DraftEngine(Qwen3DraftEngine&&) noexcept = default;
Qwen3DraftEngine& Qwen3DraftEngine::operator=(Qwen3DraftEngine&&) noexcept = default;

bool Qwen3DraftEngine::init(
    const std::string& draft_gguf_path,
    uint32_t           runtime_max_seq_len,
    int                max_batch_tokens,
    std::string&       out_error,
    bool               verbose
) {
    shutdown();
    out_error.clear();

    const auto t0 = Clock::now();
    DraftGgufReader reader;
    if (!reader.open(fs::path(draft_gguf_path), out_error)) {
        return false;
    }

    uint32_t magic = 0U, version = 0U;
    uint64_t tensor_count = 0ULL, kv_count = 0ULL;
    if (!reader.read_pod(magic) || magic != kGgufMagic ||
        !reader.read_pod(version) || (version != 2U && version != 3U) ||
        !reader.read_pod(tensor_count) || !reader.read_pod(kv_count)) {
        out_error = "Qwen3DraftEngine: sai GGUF header trong " + draft_gguf_path;
        return false;
    }

    std::string arch;
    uint32_t    alignment        = 32U;
    uint32_t    explicit_key_len = 0U;
    uint32_t    vocab_from_toks  = 0U;
    bool        has_vocab_meta   = false;
    Qwen3DraftConfig cfg{};
    cfg.runtime_max_seq_len = runtime_max_seq_len;

    for (uint64_t kv = 0ULL; kv < kv_count; ++kv) {
        std::string key;
        uint32_t    vtype = 0U;
        if (!reader.read_string(key) || !reader.read_pod(vtype)) {
            out_error = "Qwen3DraftEngine: loi doc metadata KV #" + std::to_string(kv);
            return false;
        }
        bool handled = false;
        if (key == "general.architecture" && vtype == kMetaString) {
            if (!reader.read_string(arch)) return false;
            handled = true;
        } else if (key == "general.alignment") {
            uint64_t v = 32ULL;
            if (!read_u64_meta(reader, vtype, v)) return false;
            alignment = static_cast<uint32_t>(v);
            handled = true;
        } else if (key == "tokenizer.ggml.tokens" && vtype == kMetaArray) {
            uint32_t et = 0U; uint64_t cnt = 0ULL;
            if (!reader.read_pod(et) || !reader.read_pod(cnt)) return false;
            vocab_from_toks = static_cast<uint32_t>(cnt);
            const uint32_t ew = meta_scalar_width(et);
            if (ew > 0U) {
                if (!reader.skip(cnt * ew)) return false;
            } else {
                for (uint64_t i = 0ULL; i < cnt; ++i) {
                    if (!skip_meta(reader, et)) return false;
                }
            }
            handled = true;
        } else if (key_has_suffix(key, arch, "block_count")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.num_layers = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "embedding_length")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.hidden_dim = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "feed_forward_length")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.ffn_inter_dim = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "context_length")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.model_context_length = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "attention.head_count")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.num_q_heads = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "attention.head_count_kv")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.num_kv_heads = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "attention.key_length")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            explicit_key_len = static_cast<uint32_t>(v); handled = true;
        } else if (key_has_suffix(key, arch, "attention.layer_norm_rms_epsilon")) {
            double v = 1e-6; if (!read_f64_meta(reader, vtype, v)) return false;
            cfg.rms_eps = static_cast<float>(v); handled = true;
        } else if (key_has_suffix(key, arch, "rope.freq_base")) {
            double v = 1000000.0; if (!read_f64_meta(reader, vtype, v)) return false;
            cfg.rope_theta = static_cast<float>(v); handled = true;
        } else if (key_has_suffix(key, arch, "vocab_size")) {
            uint64_t v = 0ULL; if (!read_u64_meta(reader, vtype, v)) return false;
            cfg.vocab_size = static_cast<uint32_t>(v); has_vocab_meta = true; handled = true;
        }
        if (!handled && !skip_meta(reader, vtype)) {
            out_error = "Qwen3DraftEngine: loi bo qua metadata '" + key + "'";
            return false;
        }
    }

    if (explicit_key_len > 0U) cfg.head_dim = explicit_key_len;
    else if (cfg.num_q_heads > 0U) cfg.head_dim = cfg.hidden_dim / cfg.num_q_heads;
    if (!has_vocab_meta && vocab_from_toks > 0U) cfg.vocab_size = vocab_from_toks;

    if (cfg.head_dim != 128U || (cfg.hidden_dim % 256U) != 0U ||
        (cfg.ffn_inter_dim % 256U) != 0U || (cfg.q_dim() % 256U) != 0U) {
        out_error = "Qwen3DraftEngine: kich thuoc mo hinh nhap khong tuong thich (head_dim=128, chia het 256).";
        return false;
    }

    std::vector<RawDraftTensor> tensors;
    tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t t = 0ULL; t < tensor_count; ++t) {
        RawDraftTensor rec{};
        uint64_t rel_off = 0ULL;
        if (!reader.read_string(rec.name) || !reader.read_pod(rec.n_dims) || rec.n_dims == 0U || rec.n_dims > 4U) {
            out_error = "Qwen3DraftEngine: loi doc tensor header #" + std::to_string(t);
            return false;
        }
        for (uint32_t d = 0U; d < rec.n_dims; ++d) {
            if (!reader.read_pod(rec.ne[d])) return false;
        }
        if (!reader.read_pod(rec.qtype) || !reader.read_pod(rel_off)) return false;
        rec.abs_offset = rel_off;
        tensors.push_back(std::move(rec));
    }

    const uint64_t data_base = align_up_u64(reader.tell(), static_cast<uint64_t>(alignment));
    std::unordered_map<std::string, RawDraftTensor> tmap;
    tmap.reserve(tensors.size() * 2ULL);
    for (auto& rec : tensors) {
        rec.abs_offset += data_base;
        rec.bytes = moe_quant_tensor_bytes(rec.qtype, rec.ne[0], rec.ne[1], rec.ne[2], rec.ne[3]);
        if (rec.bytes == 0ULL || rec.abs_offset + rec.bytes > reader.file_size()) {
            out_error = "Qwen3DraftEngine: kich thuoc hoac quant khong hop le cho tensor " + rec.name;
            return false;
        }
        tmap[rec.name] = rec;
    }

    auto find_req = [&](const std::string& name, const RawDraftTensor*& out_t) -> bool {
        const auto it = tmap.find(name);
        if (it == tmap.end()) {
            out_error = "Qwen3DraftEngine: thieu tensor bat buoc '" + name + "'";
            return false;
        }
        out_t = &it->second;
        return true;
    };

    const RawDraftTensor* t_embd     = nullptr;
    const RawDraftTensor* t_out_norm = nullptr;
    if (!find_req("token_embd.weight", t_embd) || !find_req("output_norm.weight", t_out_norm)) {
        return false;
    }
    if (!has_vocab_meta && vocab_from_toks == 0U && t_embd->n_dims == 2U) {
        cfg.vocab_size = static_cast<uint32_t>(t_embd->ne[1]);
    }

    const RawDraftTensor* t_lm_head = nullptr;
    const auto it_out = tmap.find("output.weight");
    if (it_out != tmap.end()) {
        t_lm_head = &it_out->second;
        cfg.tied_embeddings = false;
    } else {
        t_lm_head = t_embd; // Qwen3-1.7B dung Tied Word Embeddings!
        cfg.tied_embeddings = true;
    }

    cfg.has_qk_norm = (tmap.find("blk.0.attn_q_norm.weight") != tmap.end());

    // Tinh tong kich thuoc VRAM pool cho toan bo weights (moi norm chuyen ve FP32)
    auto norm_f32_bytes = [](const RawDraftTensor* t) -> uint64_t {
        return align_up_u64(t->ne[0] * sizeof(float), 256ULL);
    };

    uint64_t pool_bytes = align_up_u64(t_embd->bytes, 256ULL) + norm_f32_bytes(t_out_norm);
    if (!cfg.tied_embeddings) {
        pool_bytes += align_up_u64(t_lm_head->bytes, 256ULL);
    }

    struct LayerRecPtrs {
        const RawDraftTensor* an = nullptr;
        const RawDraftTensor* qn = nullptr;
        const RawDraftTensor* kn = nullptr;
        const RawDraftTensor* fn = nullptr;
        const RawDraftTensor* wq = nullptr;
        const RawDraftTensor* wk = nullptr;
        const RawDraftTensor* wv = nullptr;
        const RawDraftTensor* wo = nullptr;
        const RawDraftTensor* wg = nullptr;
        const RawDraftTensor* wu = nullptr;
        const RawDraftTensor* wd = nullptr;
    };
    std::vector<LayerRecPtrs> lrecs(cfg.num_layers);

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& r = lrecs[l];
        if (!find_req(p + "attn_norm.weight",   r.an) ||
            !find_req(p + "ffn_norm.weight",    r.fn) ||
            !find_req(p + "attn_q.weight",      r.wq) ||
            !find_req(p + "attn_k.weight",      r.wk) ||
            !find_req(p + "attn_v.weight",      r.wv) ||
            !find_req(p + "attn_output.weight", r.wo) ||
            !find_req(p + "ffn_gate.weight",    r.wg) ||
            !find_req(p + "ffn_up.weight",      r.wu) ||
            !find_req(p + "ffn_down.weight",    r.wd)) {
            return false;
        }
        if (cfg.has_qk_norm) {
            if (!find_req(p + "attn_q_norm.weight", r.qn) ||
                !find_req(p + "attn_k_norm.weight", r.kn)) {
                return false;
            }
            pool_bytes += norm_f32_bytes(r.qn) + norm_f32_bytes(r.kn);
        }
        pool_bytes += norm_f32_bytes(r.an) + norm_f32_bytes(r.fn)
                    + align_up_u64(r.wq->bytes, 256ULL) + align_up_u64(r.wk->bytes, 256ULL)
                    + align_up_u64(r.wv->bytes, 256ULL) + align_up_u64(r.wo->bytes, 256ULL)
                    + align_up_u64(r.wg->bytes, 256ULL) + align_up_u64(r.wu->bytes, 256ULL)
                    + align_up_u64(r.wd->bytes, 256ULL);
    }

    // Khoi tao CUDA stream, cuBLAS va cap phat VRAM Weights Pool
    impl_->cfg       = cfg;
    impl_->max_batch = std::clamp(max_batch_tokens, 1, 128);

    if (!cuda_ok(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "Draft stream", out_error)) {
        shutdown();
        return false;
    }
    if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
        out_error = "Qwen3DraftEngine: cublasCreate that bai.";
        shutdown();
        return false;
    }
    cublasSetStream(impl_->cublas, impl_->stream);
    cublasSetMathMode(impl_->cublas, CUBLAS_DEFAULT_MATH);

    if (!cuda_ok(cudaMalloc(&impl_->d_weights_pool, static_cast<size_t>(pool_bytes)), "Draft cudaMalloc weights", out_error)) {
        shutdown();
        return false;
    }
    impl_->vram_alloc_bytes += pool_bytes;

    // Bo dem tam doc tuan tu va day len VRAM
    std::vector<uint8_t> h_tmp;
    std::vector<float>   h_norm_f32;
    auto* d_cur = static_cast<uint8_t*>(impl_->d_weights_pool);

    auto upload_raw = [&](const RawDraftTensor* t, const void*& out_ptr) -> bool {
        h_tmp.resize(static_cast<size_t>(t->bytes));
        if (!reader.seek_abs(t->abs_offset) || !reader.read_exact(h_tmp.data(), h_tmp.size())) {
            out_error = "Qwen3DraftEngine: doc tensor that bai: " + t->name;
            return false;
        }
        if (!cuda_ok(cudaMemcpy(d_cur, h_tmp.data(), h_tmp.size(), cudaMemcpyHostToDevice), "Draft H2D tensor", out_error)) {
            return false;
        }
        out_ptr = d_cur;
        d_cur  += align_up_u64(t->bytes, 256ULL);
        return true;
    };

    auto upload_norm_f32 = [&](const RawDraftTensor* t, float*& out_ptr) -> bool {
        h_tmp.resize(static_cast<size_t>(t->bytes));
        if (!reader.seek_abs(t->abs_offset) || !reader.read_exact(h_tmp.data(), h_tmp.size())) {
            out_error = "Qwen3DraftEngine: doc norm tensor that bai: " + t->name;
            return false;
        }
        const size_t n = static_cast<size_t>(t->ne[0]);
        h_norm_f32.resize(n);
        if (t->qtype == kQuantF32) {
            std::memcpy(h_norm_f32.data(), h_tmp.data(), n * sizeof(float));
        } else if (t->qtype == kQuantF16) {
            const auto* p16 = reinterpret_cast<const uint16_t*>(h_tmp.data());
            for (size_t i = 0ULL; i < n; ++i) h_norm_f32[i] = fp16_bits_to_f32_host(p16[i]);
        } else if (t->qtype == kQuantBF16) {
            const auto* p16 = reinterpret_cast<const uint16_t*>(h_tmp.data());
            for (size_t i = 0ULL; i < n; ++i) h_norm_f32[i] = bf16_bits_to_f32_host(p16[i]);
        } else {
            out_error = "Qwen3DraftEngine: quant norm khong ho tro cho " + t->name;
            return false;
        }
        if (!cuda_ok(cudaMemcpy(d_cur, h_norm_f32.data(), n * sizeof(float), cudaMemcpyHostToDevice), "Draft H2D norm", out_error)) {
            return false;
        }
        out_ptr = reinterpret_cast<float*>(d_cur);
        d_cur  += align_up_u64(n * sizeof(float), 256ULL);
        return true;
    };

    // Upload Global tensors
    if (!upload_raw(t_embd, impl_->d_token_embd)) { shutdown(); return false; }
    impl_->type_token_embd = static_cast<uint8_t>(t_embd->qtype);
    impl_->embd_row_bytes  = static_cast<size_t>(moe_quant_row_bytes(t_embd->qtype, cfg.hidden_dim));

    float* d_onorm = nullptr;
    if (!upload_norm_f32(t_out_norm, d_onorm)) { shutdown(); return false; }
    impl_->d_output_norm = d_onorm;

    if (cfg.tied_embeddings) {
        impl_->d_lm_head    = impl_->d_token_embd;
        impl_->type_lm_head = impl_->type_token_embd;
    } else {
        if (!upload_raw(t_lm_head, impl_->d_lm_head)) { shutdown(); return false; }
        impl_->type_lm_head = static_cast<uint8_t>(t_lm_head->qtype);
    }

    // Upload 28 layers
    impl_->layers.resize(cfg.num_layers);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const auto& r = lrecs[l];
        auto&       L = impl_->layers[l];
        if (!upload_norm_f32(r.an, L.d_attn_norm) ||
            !upload_norm_f32(r.fn, L.d_ffn_norm)  ||
            !upload_raw(r.wq, L.d_wq) || !upload_raw(r.wk, L.d_wk) ||
            !upload_raw(r.wv, L.d_wv) || !upload_raw(r.wo, L.d_wo) ||
            !upload_raw(r.wg, L.d_wgate) || !upload_raw(r.wu, L.d_wup) || !upload_raw(r.wd, L.d_wdown)) {
            shutdown();
            return false;
        }
        if (cfg.has_qk_norm) {
            if (!upload_norm_f32(r.qn, L.d_attn_q_norm) || !upload_norm_f32(r.kn, L.d_attn_k_norm)) {
                shutdown();
                return false;
            }
        }
        L.type_q    = static_cast<uint8_t>(r.wq->qtype);
        L.type_k    = static_cast<uint8_t>(r.wk->qtype);
        L.type_v    = static_cast<uint8_t>(r.wv->qtype);
        L.type_o    = static_cast<uint8_t>(r.wo->qtype);
        L.type_gate = static_cast<uint8_t>(r.wg->qtype);
        L.type_up   = static_cast<uint8_t>(r.wu->qtype);
        L.type_down = static_cast<uint8_t>(r.wd->qtype);
    }

    // Cap phat FP8 KV Cache cho Draft
    impl_->kv_cache.num_layers   = static_cast<int>(cfg.num_layers);
    impl_->kv_cache.max_seq_len  = static_cast<int>(cfg.runtime_max_seq_len);
    impl_->kv_cache.num_kv_heads = static_cast<int>(cfg.num_kv_heads);
    impl_->kv_cache.head_dim     = static_cast<int>(cfg.head_dim);

    const size_t kv_el = static_cast<size_t>(cfg.num_layers) * cfg.runtime_max_seq_len * cfg.kv_dim();
    const size_t sc_el = static_cast<size_t>(cfg.num_layers) * cfg.runtime_max_seq_len * cfg.num_kv_heads;
    const uint64_t kv_bytes = 2ULL * kv_el * sizeof(__nv_fp8_e4m3) + 2ULL * sc_el * sizeof(__half);

    if (!cuda_ok(cudaMalloc(&impl_->kv_cache.k_cache,  kv_el * sizeof(__nv_fp8_e4m3)), "Draft k_cache",  out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.v_cache,  kv_el * sizeof(__nv_fp8_e4m3)), "Draft v_cache",  out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.k_scales, sc_el * sizeof(__half)),        "Draft k_scales", out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.v_scales, sc_el * sizeof(__half)),        "Draft v_scales", out_error)) {
        shutdown();
        return false;
    }
    impl_->vram_alloc_bytes += kv_bytes;

    // Cap phat Scratchpad gon (~16 MiB)
    const size_t B   = static_cast<size_t>(impl_->max_batch);
    const size_t H   = static_cast<size_t>(cfg.hidden_dim);
    const size_t Q   = static_cast<size_t>(cfg.q_dim());
    const size_t KV  = static_cast<size_t>(cfg.kv_dim());
    const size_t I   = static_cast<size_t>(cfg.ffn_inter_dim);
    const size_t V   = static_cast<size_t>(cfg.vocab_size);
    const size_t q8b = sizeof(vortex::kernels::block_q8_K);

    const size_t sz_hid    = align_up_u64(B * H  * sizeof(float), 256ULL);
    const size_t sz_norm   = align_up_u64(B * H  * sizeof(float), 256ULL);
    const size_t sz_q      = align_up_u64(B * Q  * sizeof(float), 256ULL);
    const size_t sz_k      = align_up_u64(B * KV * sizeof(float), 256ULL);
    const size_t sz_v      = align_up_u64(B * KV * sizeof(float), 256ULL);
    const size_t sz_aout   = align_up_u64(B * Q  * sizeof(float), 256ULL);
    const size_t sz_gate   = align_up_u64(B * I  * sizeof(float), 256ULL);
    const size_t sz_up     = align_up_u64(B * I  * sizeof(float), 256ULL);
    const size_t sz_fact   = align_up_u64(B * I  * sizeof(float), 256ULL);
    const size_t sz_q8_h   = align_up_u64(B * (std::max(H, Q) / 256ULL) * q8b, 256ULL);
    const size_t sz_q8_i   = align_up_u64(B * (I / 256ULL) * q8b, 256ULL);
    const size_t sz_tc_act = align_up_u64(B * std::max({H, Q, I}) * sizeof(__half), 256ULL);
    const size_t sz_tc_w   = align_up_u64(kDraftTcTileHalf * sizeof(__half), 256ULL);
    const size_t sz_logits = align_up_u64(V * sizeof(float), 256ULL);
    const size_t sz_s1     = align_up_u64(kTopKStage1Blks * sizeof(BlockTopKScratch), 256ULL);
    const size_t sz_tres   = align_up_u64(sizeof(DraftTopKResult), 256ULL);
    const size_t sz_acc    = align_up_u64(256ULL * sizeof(int32_t), 256ULL);

    const size_t ws_total = sz_hid + sz_norm + sz_q + sz_k + sz_v + sz_aout + sz_gate + sz_up + sz_fact
                          + sz_q8_h + sz_q8_i + sz_tc_act + sz_tc_w + sz_logits + sz_s1 + sz_tres + sz_acc;

    if (!cuda_ok(cudaMalloc(&impl_->d_ws_raw, ws_total), "Draft cudaMalloc workspace", out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_topk_res_pin, sizeof(DraftTopKResult), cudaHostAllocDefault), "Draft pin topk", out_error)) {
        shutdown();
        return false;
    }
    impl_->vram_alloc_bytes += ws_total;

    auto* wp = static_cast<uint8_t*>(impl_->d_ws_raw);
    auto take = [&](size_t bytes) -> uint8_t* { uint8_t* p = wp; wp += bytes; return p; };
    impl_->d_hidden      = reinterpret_cast<float*>(take(sz_hid));
    impl_->d_norm        = reinterpret_cast<float*>(take(sz_norm));
    impl_->d_q           = reinterpret_cast<float*>(take(sz_q));
    impl_->d_k           = reinterpret_cast<float*>(take(sz_k));
    impl_->d_v           = reinterpret_cast<float*>(take(sz_v));
    impl_->d_attn_out    = reinterpret_cast<float*>(take(sz_aout));
    impl_->d_gate        = reinterpret_cast<float*>(take(sz_gate));
    impl_->d_up          = reinterpret_cast<float*>(take(sz_up));
    impl_->d_ffn_act     = reinterpret_cast<float*>(take(sz_fact));
    impl_->d_q8_h        = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_h));
    impl_->d_q8_inter    = reinterpret_cast<vortex::kernels::block_q8_K*>(take(sz_q8_i));
    impl_->d_tc_act_fp16 = reinterpret_cast<__half*>(take(sz_tc_act));
    impl_->d_tc_w_tile   = reinterpret_cast<__half*>(take(sz_tc_w));
    impl_->d_logits      = reinterpret_cast<float*>(take(sz_logits));
    impl_->d_topk_stage1 = reinterpret_cast<BlockTopKScratch*>(take(sz_s1));
    impl_->d_topk_res    = reinterpret_cast<DraftTopKResult*>(take(sz_tres));
    impl_->d_kv_accepted = reinterpret_cast<int32_t*>(take(sz_acc));

    impl_->past_len    = 0;
    impl_->initialized = true;

    if (verbose) {
        constexpr double kMiB = 1024.0 * 1024.0;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "[DRAFT] Qwen3 Draft loaded in " << ms << " ms: "
                  << fs::path(draft_gguf_path).filename().string() << "\n"
                  << "        Arch=" << arch << " | L=" << cfg.num_layers
                  << ", H=" << cfg.hidden_dim << ", I=" << cfg.ffn_inter_dim
                  << ", Q/KV=" << cfg.num_q_heads << "/" << cfg.num_kv_heads << "x" << cfg.head_dim
                  << " | QK-Norm=" << (cfg.has_qk_norm ? "ON" : "OFF")
                  << " | TiedEmbd=" << (cfg.tied_embeddings ? "YES" : "NO") << "\n"
                  << "        VRAM Total=" << (static_cast<double>(impl_->vram_alloc_bytes) / kMiB)
                  << " MiB (Weights=" << (static_cast<double>(pool_bytes) / kMiB)
                  << " MiB, FP8 KV=" << (static_cast<double>(kv_bytes) / kMiB)
                  << " MiB, WS=" << (static_cast<double>(ws_total) / kMiB) << " MiB)\n";
    }
    return true;
}

void Qwen3DraftEngine::shutdown() noexcept {
    if (impl_) impl_->shutdown_all();
}

bool Qwen3DraftEngine::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

void Qwen3DraftEngine::reset_kv_cache() noexcept {
    if (!impl_ || !impl_->initialized) return;
    cudaStreamSynchronize(impl_->stream);
    impl_->past_len = 0;
}

bool Qwen3DraftEngine::prefill(const std::vector<int32_t>& tokens, std::string& out_error) {
    out_error.clear();
    if (!is_initialized() || tokens.empty()) return true;

    const int total = static_cast<int>(tokens.size());
    if (impl_->past_len + total > impl_->kv_cache.max_seq_len) {
        out_error = "Qwen3DraftEngine::prefill: vuot qua runtime_max_seq_len.";
        return false;
    }

    const std::array<uint64_t, 4> dummy_mask{0ULL, 0ULL, 0ULL, 0ULL};
    int offset = 0;
    while (offset < total) {
        const int chunk = std::min(impl_->max_batch, total - offset);
        if (!impl_->lookup_embeddings_on_device(tokens.data() + offset, chunk)) {
            out_error = "Qwen3DraftEngine::prefill: lookup_embeddings_on_device loi.";
            return false;
        }
        for (uint32_t l = 0U; l < impl_->cfg.num_layers; ++l) {
            if (!impl_->forward_layer_common(static_cast<int>(l), chunk, false, impl_->past_len, 0, 0, dummy_mask)) {
                out_error = "Qwen3DraftEngine::prefill: forward_layer loi tai L" + std::to_string(l);
                return false;
            }
        }
        impl_->past_len += chunk;
        offset          += chunk;
    }
    return cuda_ok(cudaStreamSynchronize(impl_->stream), "Draft prefill sync", out_error);
}

bool Qwen3DraftEngine::step_tree_node(
    int32_t                        token_id,
    int                            base_past_len,
    int                            node_slot,
    int                            rope_pos,
    const std::array<uint64_t, 4>& node_mask_4words,
    DraftTopKResult&               out_topk,
    std::string&                   out_error
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "Qwen3DraftEngine::step_tree_node: chua khoi tao.";
        return false;
    }
    if (base_past_len + node_slot >= impl_->kv_cache.max_seq_len) {
        out_error = "Qwen3DraftEngine::step_tree_node: vuot qua max_seq_len.";
        return false;
    }

    if (!impl_->lookup_embeddings_on_device(&token_id, 1)) {
        out_error = "Qwen3DraftEngine::step_tree_node: lookup_embeddings loi.";
        return false;
    }

    for (uint32_t l = 0U; l < impl_->cfg.num_layers; ++l) {
        if (!impl_->forward_layer_common(
                static_cast<int>(l), 1, true, base_past_len, node_slot, rope_pos, node_mask_4words)) {
            out_error = "Qwen3DraftEngine::step_tree_node: loi tai L" + std::to_string(l);
            return false;
        }
    }

    // Final Norm + LM Head -> GPU Exact Top-8 Softmax
    const int H = static_cast<int>(impl_->cfg.hidden_dim);
    const int V = static_cast<int>(impl_->cfg.vocab_size);
    if (!kernels::launch_rmsnorm(impl_->d_hidden, impl_->d_output_norm, impl_->d_norm, 1, H, impl_->cfg.rms_eps, impl_->stream)) {
        out_error = "Qwen3DraftEngine: final rmsnorm loi.";
        return false;
    }
    if (is_kquant_supported_by_dp4a(impl_->type_lm_head)) {
        if (!kernels::launch_quantize_fp32_to_q8_k(impl_->d_norm, impl_->d_q8_h, 1, H, impl_->stream)) {
            out_error = "Qwen3DraftEngine: quantize Q8_K cho LM Head loi.";
            return false;
        }
    }
    if (!impl_->linear_forward(
            impl_->type_lm_head, impl_->d_lm_head,
            impl_->d_norm, impl_->d_q8_h, impl_->d_tc_act_fp16,
            impl_->d_logits, V, H, 1, false)) {
        out_error = "Qwen3DraftEngine: LM Head linear_forward loi.";
        return false;
    }

    draft_topk_stage1_kernel<<<kTopKStage1Blks, 256, 0, impl_->stream>>>(impl_->d_logits, V, impl_->d_topk_stage1);
    draft_topk_stage2_kernel<<<1, 1, 0, impl_->stream>>>(impl_->d_topk_stage1, impl_->d_topk_res);

    if (!cuda_ok(cudaMemcpyAsync(impl_->h_topk_res_pin, impl_->d_topk_res,
                                 sizeof(DraftTopKResult), cudaMemcpyDeviceToHost, impl_->stream),
                 "Draft D2H TopK", out_error) ||
        !cuda_ok(cudaStreamSynchronize(impl_->stream), "Draft TopK sync", out_error)) {
        return false;
    }

    out_topk = *impl_->h_topk_res_pin;
    return true;
}

bool Qwen3DraftEngine::build_compact_tree(
    int32_t                     root_token,
    const std::vector<int32_t>& recent_history,
    const PersistentNGramCache* ngram_cache,
    const CompactTreeParams&    params,
    CompactSpecTree&            out_tree,
    std::string&                out_error
) {
    out_error.clear();
    out_tree = CompactSpecTree{};
    if (!is_initialized()) {
        out_error = "build_compact_tree: Draft engine chua khoi tao.";
        return false;
    }

    const auto t0 = Clock::now();
    const int base_past   = impl_->past_len;
    const int avail_slots = impl_->kv_cache.max_seq_len - base_past;
    if (avail_slots <= 0) {
        out_error = "build_compact_tree: KV Cache Draft da day.";
        return false;
    }

    const int max_nodes = std::clamp(std::min(params.max_nodes, avail_slots), 1, 64);
    const int max_depth = std::clamp(params.max_depth, 1, max_nodes);

    out_tree.base_past_len = base_past;
    out_tree.token_ids.reserve(static_cast<size_t>(max_nodes));
    out_tree.parent_idx.reserve(static_cast<size_t>(max_nodes));
    out_tree.depth.reserve(static_cast<size_t>(max_nodes));
    out_tree.pos_ids.reserve(static_cast<size_t>(max_nodes));
    out_tree.draft_probs.reserve(static_cast<size_t>(max_nodes));
    out_tree.draft_kv_evaluated.reserve(static_cast<size_t>(max_nodes));

    auto add_node = [&](int32_t tok, int32_t parent, float prob) -> int32_t {
        const int32_t id = static_cast<int32_t>(out_tree.token_ids.size());
        const int32_t d  = (parent < 0) ? 0 : (out_tree.depth[static_cast<size_t>(parent)] + 1);
        out_tree.token_ids.push_back(tok);
        out_tree.parent_idx.push_back(parent);
        out_tree.depth.push_back(d);
        out_tree.pos_ids.push_back(base_past + d);
        out_tree.draft_probs.push_back(prob);
        out_tree.draft_kv_evaluated.push_back(0U);

        // Tao 256-bit ancestor mask (ke thua toan bo bit cua parent + bat bit id)
        std::array<uint64_t, 4> m{0ULL, 0ULL, 0ULL, 0ULL};
        if (parent >= 0) {
            const size_t p_off = static_cast<size_t>(parent) * 4ULL;
            for (size_t w = 0ULL; w < 4ULL; ++w) m[w] = out_tree.tree_mask_words[p_off + w];
        }
        m[static_cast<size_t>(id >> 6)] |= (1ULL << (id & 63));
        for (size_t w = 0ULL; w < 4ULL; ++w) out_tree.tree_mask_words.push_back(m[w]);
        return id;
    };

    auto get_mask4 = [&](int32_t id) -> std::array<uint64_t, 4> {
        const size_t off = static_cast<size_t>(id) * 4ULL;
        return {
            out_tree.tree_mask_words[off + 0ULL],
            out_tree.tree_mask_words[off + 1ULL],
            out_tree.tree_mask_words[off + 2ULL],
            out_tree.tree_mask_words[off + 3ULL]
        };
    };

    // Nut 0: root_token (token vua duoc 235B chon)
    int32_t cur_spine = add_node(root_token, -1, 1.0f);
    out_tree.spine_length = 1;

    struct SideBranchCand {
        int32_t parent_node;
        int32_t token_id;
        float   prob;
        int32_t parent_depth;
    };
    std::vector<SideBranchCand> side_cands;

    // 1. Phat trien truc xuong song chinh (Compact Spine) bang Qwen3-1.7B
    while (out_tree.num_nodes() < max_nodes &&
           out_tree.depth[static_cast<size_t>(cur_spine)] + 1 < max_depth) {
        // Chua lai khe cho cac nhanh phu bat dinh da phat hien (khong vuot max_side_branches)
        const int reserved_branches = std::min(
            params.max_side_branches,
            static_cast<int>(side_cands.size())
        );
        if (out_tree.num_nodes() + reserved_branches >= max_nodes) {
            break;
        }

        DraftTopKResult topk{};
        if (!step_tree_node(
                out_tree.token_ids[static_cast<size_t>(cur_spine)],
                base_past,
                cur_spine,
                out_tree.pos_ids[static_cast<size_t>(cur_spine)],
                get_mask4(cur_spine),
                topk,
                out_error)) {
            return false;
        }
        out_tree.draft_kv_evaluated[static_cast<size_t>(cur_spine)] = 1U;

        const int32_t t1 = topk.token_ids[0];
        const float   p1 = topk.probs[0];
        const int32_t t2 = topk.token_ids[1];
        const float   p2 = topk.probs[1];

        // Ghi nhan nhanh con thu 2 tai cac nut co do bat dinh cao (top1_prob < 0.70)
        if (p1 < params.branch_prob_thresh && p2 >= params.branch_min_child_prob && t2 != t1) {
            side_cands.push_back(SideBranchCand{
                cur_spine, t2, p2, out_tree.depth[static_cast<size_t>(cur_spine)]
            });
        }

        // Noi token Top-1 vao truc xuong song
        cur_spine = add_node(t1, cur_spine, p1);
        ++out_tree.spine_length;

        if (p1 < params.min_spine_prob) {
            break;
        }
    }

    // 2. Persistent N-Gram Suffix Extension: noi them duoi khop code/van ban vao cuoi truc xuong song (0 ms Draft!)
    if (params.enable_ngram && ngram_cache != nullptr && params.ngram_max_append > 0) {
        const int reserved_branches = std::min(
            params.max_side_branches,
            static_cast<int>(side_cands.size())
        );
        const int room_nodes = max_nodes - out_tree.num_nodes() - reserved_branches;
        const int room_depth = max_depth - 1 - out_tree.depth[static_cast<size_t>(cur_spine)];
        const int max_ext    = std::min({params.ngram_max_append, room_nodes, room_depth});

        if (max_ext > 0) {
            // Ghep 4 token cuoi cua history + toan bo truc xuong song de tra cuu N-Gram
            std::vector<int32_t> ctx;
            const size_t h_take = std::min<size_t>(recent_history.size(), 4ULL);
            ctx.reserve(h_take + static_cast<size_t>(out_tree.spine_length));
            if (h_take > 0ULL) {
                ctx.insert(ctx.end(),
                           recent_history.end() - static_cast<std::ptrdiff_t>(h_take),
                           recent_history.end());
            }
            for (int i = 0; i < out_tree.spine_length; ++i) {
                ctx.push_back(out_tree.token_ids[static_cast<size_t>(i)]);
            }

            std::vector<int32_t> ext_toks;
            ngram_cache->predict_continuation(ctx, static_cast<size_t>(max_ext), ext_toks);
            for (int32_t nt : ext_toks) {
                cur_spine = add_node(nt, cur_spine, 0.50f);
                ++out_tree.spine_length;
                ++out_tree.ngram_nodes;
            }
        }
    }

    // 3. Tach nhanh con thu 2 tai cac nut bat dinh uu tien (nong + xac suat cao -> loi ich ky vong lon nhat)
    std::sort(side_cands.begin(), side_cands.end(), [](const SideBranchCand& a, const SideBranchCand& b) {
        const float score_a = a.prob / (1.0f + 0.15f * static_cast<float>(a.parent_depth));
        const float score_b = b.prob / (1.0f + 0.15f * static_cast<float>(b.parent_depth));
        return score_a > score_b;
    });

    std::vector<int32_t> added_branches;
    for (const auto& cand : side_cands) {
        if (out_tree.num_nodes() >= max_nodes) break;
        if (out_tree.depth[static_cast<size_t>(cand.parent_node)] + 1 >= max_depth) continue;
        const int32_t bid = add_node(cand.token_id, cand.parent_node, cand.prob);
        added_branches.push_back(bid);
        ++out_tree.branch_nodes;
    }

    // 4. Neu van con ngan sach nut, mo rong them 1 buoc cho nhanh phu manh nhat (prob >= 0.25)
    for (int32_t bid : added_branches) {
        if (out_tree.num_nodes() >= max_nodes) break;
        if (out_tree.draft_probs[static_cast<size_t>(bid)] < 0.25f) continue;
        if (out_tree.depth[static_cast<size_t>(bid)] + 1 >= max_depth) continue;

        DraftTopKResult b_topk{};
        if (!step_tree_node(
                out_tree.token_ids[static_cast<size_t>(bid)],
                base_past,
                bid,
                out_tree.pos_ids[static_cast<size_t>(bid)],
                get_mask4(bid),
                b_topk,
                out_error)) {
            return false;
        }
        out_tree.draft_kv_evaluated[static_cast<size_t>(bid)] = 1U;
        add_node(b_topk.token_ids[0], bid, b_topk.probs[0]);
        ++out_tree.branch_nodes;
    }

    out_tree.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

bool Qwen3DraftEngine::sync_after_tree_verify(
    const CompactSpecTree&      tree,
    const std::vector<int32_t>& accepted_node_indices,
    std::string&                out_error
) {
    out_error.clear();
    if (!is_initialized() || accepted_node_indices.empty()) {
        return true;
    }

    // Tach duong di duoc chap nhan thanh:
    //   - Phan dau da co KV trong Draft (draft_kv_evaluated == 1) -> nen in-place 0 compute!
    //   - Phan duoi chua co KV trong Draft (nut la hoac duoi N-gram) -> prefill bo sung cuc nhanh!
    std::vector<int32_t> eval_nodes;
    std::vector<int32_t> uneval_tokens;
    bool hit_uneval = false;

    for (int32_t node_id : accepted_node_indices) {
        const size_t idx = static_cast<size_t>(node_id);
        if (!hit_uneval && idx < tree.draft_kv_evaluated.size() && tree.draft_kv_evaluated[idx] != 0U) {
            eval_nodes.push_back(node_id);
        } else {
            hit_uneval = true;
            uneval_tokens.push_back(tree.token_ids[idx]);
        }
    }

    if (!eval_nodes.empty()) {
        if (!cuda_ok(cudaMemcpyAsync(impl_->d_kv_accepted, eval_nodes.data(),
                                     eval_nodes.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, impl_->stream),
                     "Draft H2D accepted_nodes", out_error)) {
            return false;
        }
        if (!kernels::compact_qwen3_fp8_kv_cache(
                impl_->kv_cache, tree.base_past_len, impl_->d_kv_accepted,
                static_cast<int>(eval_nodes.size()), impl_->stream)) {
            out_error = "Qwen3DraftEngine: compact_qwen3_fp8_kv_cache that bai.";
            return false;
        }
        if (!cuda_ok(cudaStreamSynchronize(impl_->stream), "Draft compact sync", out_error)) {
            return false;
        }
        impl_->past_len = tree.base_past_len + static_cast<int>(eval_nodes.size());
    } else {
        impl_->past_len = tree.base_past_len;
    }

    if (!uneval_tokens.empty()) {
        if (!prefill(uneval_tokens, out_error)) {
            return false;
        }
    }
    return true;
}

const Qwen3DraftConfig& Qwen3DraftEngine::config() const noexcept { return impl_->cfg; }
int Qwen3DraftEngine::past_len() const noexcept { return impl_ ? impl_->past_len : 0; }
int Qwen3DraftEngine::max_seq_len() const noexcept { return impl_ ? impl_->kv_cache.max_seq_len : 0; }
uint64_t Qwen3DraftEngine::vram_allocated_bytes() const noexcept { return impl_ ? impl_->vram_alloc_bytes : 0ULL; }

} // namespace vortex::moe
