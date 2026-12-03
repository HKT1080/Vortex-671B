#include "memory/deepseek_hot_weights.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <malloc.h>
#include <vector>

namespace vortex::deepseek {

namespace {

constexpr size_t kUploadChunkBytes = 16ULL * 1024ULL * 1024ULL; // 16 MiB pinned chunk upload khong gay dinh RAM

__global__ void kernel_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

__global__ void kernel_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const uint32_t bits = static_cast<uint32_t>(src[idx]) << 16U;
        const float    f    = __uint_as_float(bits);
        dst[idx] = __float2half_rn(f);
    }
}

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16U;
    uint32_t       exp  = (h >> 10U) & 0x1FU;
    uint32_t       mant = (h & 0x03FFU);
    uint32_t       bits = 0U;

    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x03FFU;
            bits = sign | (exp << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float bf16_bits_to_f32_host(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16U;
    float          out  = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

bool read_vector_as_f32(
    vortex::moe::IMoeNvmeStreamer&     streamer,
    const vortex::moe::GgufTensorSpan& span,
    std::vector<float>&                out_f32,
    uint64_t&                          io_bytes_accum,
    std::string&                       out_error
) {
    if (!span.is_valid()) {
        out_f32.clear();
        return true;
    }

    const size_t elems = static_cast<size_t>(span.ne[0] * span.ne[1]);
    out_f32.resize(elems);

    if (span.quant_type == vortex::moe::kQuantF32) {
        if (!streamer.read_span_sync(span, 0ULL, static_cast<size_t>(span.total_bytes), out_f32.data())) {
            out_error = "Doc norm/bias F32 that bai.";
            return false;
        }
        io_bytes_accum += span.total_bytes;
        return true;
    }

    if (span.quant_type == vortex::moe::kQuantF16 || span.quant_type == vortex::moe::kQuantBF16) {
        std::vector<uint16_t> raw(elems);
        if (!streamer.read_span_sync(span, 0ULL, static_cast<size_t>(span.total_bytes), raw.data())) {
            out_error = "Doc norm/bias F16/BF16 that bai.";
            return false;
        }
        io_bytes_accum += span.total_bytes;
        if (span.quant_type == vortex::moe::kQuantF16) {
            for (size_t i = 0ULL; i < elems; ++i) {
                out_f32[i] = fp16_bits_to_f32_host(raw[i]);
            }
        } else {
            for (size_t i = 0ULL; i < elems; ++i) {
                out_f32[i] = bf16_bits_to_f32_host(raw[i]);
            }
        }
        return true;
    }

    out_error = "Quant type khong ho tro cho norm/bias: " +
                std::string(vortex::moe::moe_quant_type_name(span.quant_type));
    return false;
}

bool upload_span_chunked_to_vram(
    vortex::moe::IMoeNvmeStreamer&     streamer,
    const vortex::moe::GgufTensorSpan& span,
    void*                              d_dst,
    void*                              h_pinned_chunk,
    size_t                             chunk_cap,
    uint64_t&                          io_bytes_accum,
    std::string&                       out_error
) {
    if (!span.is_valid()) {
        return true;
    }
    auto*    d_bytes   = static_cast<uint8_t*>(d_dst);
    uint64_t offset    = 0ULL;
    uint64_t remaining = span.total_bytes;

    while (remaining > 0ULL) {
        const size_t step = static_cast<size_t>(std::min<uint64_t>(remaining, static_cast<uint64_t>(chunk_cap)));
        if (!streamer.read_span_sync(span, offset, step, h_pinned_chunk)) {
            out_error = "read_span_sync that bai khi nap tensor len VRAM.";
            return false;
        }
        const cudaError_t err = cudaMemcpy(d_bytes + offset, h_pinned_chunk, step, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            out_error = std::string("cudaMemcpy H2D that bai: ") + cudaGetErrorString(err);
            return false;
        }
        offset         += step;
        remaining      -= step;
        io_bytes_accum += step;
    }
    return true;
}

} // namespace

DeepSeekHotWeightsStore::DeepSeekHotWeightsStore() = default;

DeepSeekHotWeightsStore::~DeepSeekHotWeightsStore() {
    release();
}

void DeepSeekHotWeightsStore::release() noexcept {
    for (auto& rec : layers_) {
        if (rec.h_spillover_buf != nullptr) {
            if (rec.host_pinned) {
                cudaFreeHost(rec.h_spillover_buf);
            } else {
                _aligned_free(rec.h_spillover_buf);
            }
            rec.h_spillover_buf = nullptr;
        }
    }
    layers_.clear();

    if (h_lm_head_ != nullptr) {
        if (lm_head_host_pinned_) {
            cudaFreeHost(h_lm_head_);
        } else {
            _aligned_free(h_lm_head_);
        }
        h_lm_head_ = nullptr;
    }
    if (d_lm_head_ != nullptr) {
        cudaFree(d_lm_head_);
        d_lm_head_ = nullptr;
    }
    if (d_staging_pool_ != nullptr) {
        cudaFree(d_staging_pool_);
        d_staging_pool_ = nullptr;
    }
    if (d_static_hot_pool_ != nullptr) {
        cudaFree(d_static_hot_pool_);
        d_static_hot_pool_ = nullptr;
    }
    if (d_routers_norms_pool_ != nullptr) {
        cudaFree(d_routers_norms_pool_);
        d_routers_norms_pool_ = nullptr;
    }

    d_output_norm_       = nullptr;
    staging_slot_bytes_  = 0ULL;
    staging_total_bytes_ = 0ULL;
    lm_head_in_vram_     = false;
    lm_head_host_pinned_ = false;
    lm_head_bytes_       = 0ULL;
    lm_head_qtype_       = vortex::moe::kQuantUnknown;
    num_layers_          = 0U;
    stats_               = DeepSeekHotLoadStats{};
    loaded_              = false;
}

bool DeepSeekHotWeightsStore::load_all(
    const DeepSeekModelIndex&      index,
    const DeepSeekDetailedPlan&    dp,
    vortex::moe::IMoeNvmeStreamer& streamer,
    std::string&                   out_error
) {
    release();
    out_error.clear();

    if (!index.is_valid() || dp.layer_layouts.size() != index.config.num_layers) {
        out_error = "Index hoac DeepSeekDetailedPlan khong hop le.";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    num_layers_          = index.config.num_layers;
    staging_slot_bytes_  = dp.plan.vram_hot_staging_bytes;
    staging_total_bytes_ = dp.vram_hot_staging_total_bytes;
    layers_.resize(num_layers_);

    // 1. Cap phat cac vung VRAM chinh
    cudaError_t cu_err = cudaMalloc(&d_routers_norms_pool_, static_cast<size_t>(dp.vram_routers_norms_bytes));
    if (cu_err != cudaSuccess) {
        out_error = std::string("cudaMalloc d_routers_norms_pool_ that bai: ") + cudaGetErrorString(cu_err);
        release();
        return false;
    }
    stats_.vram_routers_norms_bytes = dp.vram_routers_norms_bytes;

    if (dp.vram_static_hot_pool_bytes > 0ULL) {
        cu_err = cudaMalloc(&d_static_hot_pool_, static_cast<size_t>(dp.vram_static_hot_pool_bytes));
        if (cu_err != cudaSuccess) {
            out_error = std::string("cudaMalloc d_static_hot_pool_ that bai: ") + cudaGetErrorString(cu_err);
            release();
            return false;
        }
        stats_.vram_static_hot_bytes = dp.vram_static_hot_pool_bytes;
    }

    if (staging_total_bytes_ > 0ULL) {
        cu_err = cudaMalloc(&d_staging_pool_, static_cast<size_t>(staging_total_bytes_));
        if (cu_err != cudaSuccess) {
            out_error = std::string("cudaMalloc d_staging_pool_ that bai: ") + cudaGetErrorString(cu_err);
            release();
            return false;
        }
        stats_.vram_staging_bytes = staging_total_bytes_;
    }

    // Bo dem tam dung chung de upload len VRAM va chuyen Router F32 -> F16 (khong gay dinh RAM)
    void* h_chunk = nullptr;
    cu_err = cudaHostAlloc(&h_chunk, kUploadChunkBytes, cudaHostAllocDefault);
    if (cu_err != cudaSuccess) {
        out_error = std::string("cudaHostAlloc 16 MiB upload chunk that bai: ") + cudaGetErrorString(cu_err);
        release();
        return false;
    }

    // Dung d_staging_pool_ (hoac 8 MiB tam) lam scratch GPU cho buoc ep Router F32 -> F16
    void* d_router_scratch     = d_staging_pool_;
    bool  owns_router_scratch  = false;
    const size_t max_router_b  = static_cast<size_t>(index.config.hidden_dim) * index.config.num_experts * sizeof(float);
    if (d_router_scratch == nullptr || staging_total_bytes_ < max_router_b) {
        cu_err = cudaMalloc(&d_router_scratch, max_router_b);
        if (cu_err != cudaSuccess) {
            cudaFreeHost(h_chunk);
            out_error = std::string("cudaMalloc router scratch that bai: ") + cudaGetErrorString(cu_err);
            release();
            return false;
        }
        owns_router_scratch = true;
    }

    auto cleanup_temp = [&]() {
        if (owns_router_scratch && d_router_scratch != nullptr) {
            cudaFree(d_router_scratch);
            d_router_scratch = nullptr;
        }
        if (h_chunk != nullptr) {
            cudaFreeHost(h_chunk);
            h_chunk = nullptr;
        }
    };

    // 2. Nap output_norm + 61 Layer Norms/Bias (F32) + 58 Routers (ep sang F16 tren VRAM)
    uint64_t rn_cursor = 0ULL;
    std::vector<float> tmp_vec;

    auto upload_f32_vec = [&](const vortex::moe::GgufTensorSpan& span, const float*& out_dev_ptr) -> bool {
        if (!span.is_valid()) {
            out_dev_ptr = nullptr;
            return true;
        }
        if (!read_vector_as_f32(streamer, span, tmp_vec, stats_.total_disk_bytes_read, out_error)) {
            return false;
        }
        rn_cursor = vortex::moe::align_up_u64(rn_cursor, vortex::moe::kTensorAlignBytes);
        const size_t bytes = tmp_vec.size() * sizeof(float);
        if (rn_cursor + bytes > dp.vram_routers_norms_bytes) {
            out_error = "Tran vung d_routers_norms_pool_ khi nap norm/bias.";
            return false;
        }
        float* d_dst = reinterpret_cast<float*>(d_routers_norms_pool_ + rn_cursor);
        const cudaError_t e = cudaMemcpy(d_dst, tmp_vec.data(), bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            out_error = std::string("cudaMemcpy norm/bias that bai: ") + cudaGetErrorString(e);
            return false;
        }
        out_dev_ptr = d_dst;
        rn_cursor  += bytes;
        return true;
    };

    if (!upload_f32_vec(index.output_norm, d_output_norm_)) {
        cleanup_temp();
        release();
        return false;
    }

    for (uint32_t l = 0U; l < num_layers_; ++l) {
        const auto& desc = index.layers[l];
        auto&       rec  = layers_[l];
        rec.layout       = dp.layer_layouts[l];

        if (!upload_f32_vec(desc.attn_norm,      rec.d_attn_norm) ||
            !upload_f32_vec(desc.attn_q_a_norm,  rec.d_q_a_norm) ||
            !upload_f32_vec(desc.attn_kv_a_norm, rec.d_kv_a_norm) ||
            !upload_f32_vec(desc.ffn_norm,       rec.d_ffn_norm) ||
            !upload_f32_vec(desc.exp_probs_bias, rec.d_router_bias)) {
            cleanup_temp();
            release();
            return false;
        }

        if (!desc.is_dense) {
            const auto&  rspan  = desc.ffn_gate_inp;
            const size_t elems  = static_cast<size_t>(rspan.ne[0] * rspan.ne[1]);
            const size_t f16_b  = elems * sizeof(__half);

            rn_cursor = vortex::moe::align_up_u64(rn_cursor, vortex::moe::kTensorAlignBytes);
            if (rn_cursor + f16_b > dp.vram_routers_norms_bytes) {
                cleanup_temp();
                out_error = "Tran vung d_routers_norms_pool_ khi nap Router F16 layer " + std::to_string(l);
                release();
                return false;
            }
            auto* d_router_dst = reinterpret_cast<__half*>(d_routers_norms_pool_ + rn_cursor);

            if (rspan.total_bytes > kUploadChunkBytes) {
                cleanup_temp();
                out_error = "Router tensor vuot qua 16 MiB upload chunk.";
                release();
                return false;
            }
            if (!streamer.read_span_sync(rspan, 0ULL, static_cast<size_t>(rspan.total_bytes), h_chunk)) {
                cleanup_temp();
                out_error = "Doc router ffn_gate_inp that bai tai layer " + std::to_string(l);
                release();
                return false;
            }
            stats_.total_disk_bytes_read += rspan.total_bytes;

            if (rspan.quant_type == vortex::moe::kQuantF16) {
                cu_err = cudaMemcpy(d_router_dst, h_chunk, f16_b, cudaMemcpyHostToDevice);
            } else if (rspan.quant_type == vortex::moe::kQuantF32) {
                cu_err = cudaMemcpy(d_router_scratch, h_chunk, static_cast<size_t>(rspan.total_bytes), cudaMemcpyHostToDevice);
                if (cu_err == cudaSuccess) {
                    const uint32_t threads = 256U;
                    const uint32_t blocks  = static_cast<uint32_t>((elems + threads - 1ULL) / threads);
                    kernel_f32_to_f16<<<blocks, threads>>>(
                        static_cast<const float*>(d_router_scratch),
                        d_router_dst,
                        elems
                    );
                    cu_err = cudaGetLastError();
                }
            } else if (rspan.quant_type == vortex::moe::kQuantBF16) {
                cu_err = cudaMemcpy(d_router_scratch, h_chunk, static_cast<size_t>(rspan.total_bytes), cudaMemcpyHostToDevice);
                if (cu_err == cudaSuccess) {
                    const uint32_t threads = 256U;
                    const uint32_t blocks  = static_cast<uint32_t>((elems + threads - 1ULL) / threads);
                    kernel_bf16_to_f16<<<blocks, threads>>>(
                        static_cast<const uint16_t*>(d_router_scratch),
                        d_router_dst,
                        elems
                    );
                    cu_err = cudaGetLastError();
                }
            } else {
                cleanup_temp();
                out_error = "Quant type khong ho tro cho router ffn_gate_inp: " +
                            std::string(vortex::moe::moe_quant_type_name(rspan.quant_type));
                release();
                return false;
            }

            if (cu_err != cudaSuccess) {
                cleanup_temp();
                out_error = std::string("Chuyen doi Router -> F16 that bai: ") + cudaGetErrorString(cu_err);
                release();
                return false;
            }

            rec.d_router_f16 = d_router_dst;
            rn_cursor       += f16_b;
        }
    }

    cu_err = cudaDeviceSynchronize();
    if (cu_err != cudaSuccess) {
        cleanup_temp();
        out_error = std::string("cudaDeviceSynchronize sau khi nap Routers/Norms loi: ") + cudaGetErrorString(cu_err);
        release();
        return false;
    }

    // 3. Nap MLA + Shared/Dense cho 61 layers vao Static VRAM Pool hoac Host RAM Spillover
    uint64_t static_vram_cursor = 0ULL;

    for (uint32_t l = 0U; l < num_layers_; ++l) {
        const auto& desc         = index.layers[l];
        auto&       rec          = layers_[l];
        const auto& lay          = rec.layout;
        const auto  planned_tier = dp.layer_hot_tier[l];

        if (planned_tier == vortex::moe::ResidencyTier::kVramResident) {
            if (static_vram_cursor + lay.total_pack_bytes > dp.vram_static_hot_pool_bytes) {
                cleanup_temp();
                out_error = "Tran d_static_hot_pool_ tai layer " + std::to_string(l);
                release();
                return false;
            }

            uint8_t* base = d_static_hot_pool_ + static_vram_cursor;
            auto put_vram = [&](const vortex::moe::GgufTensorSpan& s, uint64_t off) -> bool {
                return upload_span_chunked_to_vram(
                    streamer, s, base + off, h_chunk, kUploadChunkBytes, stats_.total_disk_bytes_read, out_error
                );
            };

            bool ok = put_vram(desc.attn_q_a,      lay.off_q_a)
                   && put_vram(desc.attn_q_b,      lay.off_q_b)
                   && put_vram(desc.attn_kv_a_mqa, lay.off_kv_a_mqa)
                   && (lay.has_split_kv_b
                        ? (put_vram(desc.attn_k_b, lay.off_k_b) && put_vram(desc.attn_v_b, lay.off_v_b))
                        : put_vram(desc.attn_kv_b, lay.off_kv_b))
                   && put_vram(desc.attn_output,   lay.off_attn_output);

            const uint64_t ffn_base_off = lay.mla_pack_bytes;
            if (ok) {
                if (desc.is_dense) {
                    ok = put_vram(desc.ffn_gate, ffn_base_off + lay.off_ffn_gate)
                      && put_vram(desc.ffn_up,   ffn_base_off + lay.off_ffn_up)
                      && put_vram(desc.ffn_down, ffn_base_off + lay.off_ffn_down);
                } else {
                    ok = put_vram(desc.ffn_gate_shexp, ffn_base_off + lay.off_ffn_gate)
                      && put_vram(desc.ffn_up_shexp,   ffn_base_off + lay.off_ffn_up)
                      && put_vram(desc.ffn_down_shexp, ffn_base_off + lay.off_ffn_down);
                }
            }

            if (!ok) {
                cleanup_temp();
                release();
                return false;
            }

            rec.actual_tier     = vortex::moe::ResidencyTier::kVramResident;
            rec.d_resident_base = base;
            static_vram_cursor += lay.total_pack_bytes;
        } else {
            // Host RAM Spillover: thu Pinned neu ke hoach yeu cau, tu dong ha Pageable neu het quota Win11
            uint8_t* h_buf     = nullptr;
            bool     is_pinned = false;

            if (planned_tier == vortex::moe::ResidencyTier::kRamPinned) {
                if (cudaHostAlloc(&h_buf, static_cast<size_t>(lay.total_pack_bytes), cudaHostAllocDefault) == cudaSuccess) {
                    is_pinned = true;
                } else {
                    cudaGetLastError(); // Xoa co loi truoc khi ha ve Pageable
                    ++stats_.pinned_fallback_count;
                }
            }

            if (h_buf == nullptr) {
                h_buf = static_cast<uint8_t*>(_aligned_malloc(static_cast<size_t>(lay.total_pack_bytes), 64ULL));
                if (h_buf == nullptr) {
                    cleanup_temp();
                    out_error = "Khong du Host RAM cap phat spillover layer " + std::to_string(l);
                    release();
                    return false;
                }
                is_pinned = false;
            }

            auto put_host = [&](const vortex::moe::GgufTensorSpan& s, uint64_t off) -> bool {
                if (!s.is_valid()) return true;
                if (!streamer.read_span_sync(s, 0ULL, static_cast<size_t>(s.total_bytes), h_buf + off)) {
                    out_error = "Doc spillover tensor that bai tai layer " + std::to_string(l);
                    return false;
                }
                stats_.total_disk_bytes_read += s.total_bytes;
                return true;
            };

            bool ok = put_host(desc.attn_q_a,      lay.off_q_a)
                   && put_host(desc.attn_q_b,      lay.off_q_b)
                   && put_host(desc.attn_kv_a_mqa, lay.off_kv_a_mqa)
                   && (lay.has_split_kv_b
                        ? (put_host(desc.attn_k_b, lay.off_k_b) && put_host(desc.attn_v_b, lay.off_v_b))
                        : put_host(desc.attn_kv_b, lay.off_kv_b))
                   && put_host(desc.attn_output,   lay.off_attn_output);

            const uint64_t ffn_base_off = lay.mla_pack_bytes;
            if (ok) {
                if (desc.is_dense) {
                    ok = put_host(desc.ffn_gate, ffn_base_off + lay.off_ffn_gate)
                      && put_host(desc.ffn_up,   ffn_base_off + lay.off_ffn_up)
                      && put_host(desc.ffn_down, ffn_base_off + lay.off_ffn_down);
                } else {
                    ok = put_host(desc.ffn_gate_shexp, ffn_base_off + lay.off_ffn_gate)
                      && put_host(desc.ffn_up_shexp,   ffn_base_off + lay.off_ffn_up)
                      && put_host(desc.ffn_down_shexp, ffn_base_off + lay.off_ffn_down);
                }
            }

            if (!ok) {
                if (is_pinned) {
                    cudaFreeHost(h_buf);
                } else {
                    _aligned_free(h_buf);
                }
                cleanup_temp();
                release();
                return false;
            }

            rec.h_spillover_buf = h_buf;
            rec.host_pinned     = is_pinned;
            rec.actual_tier     = is_pinned
                ? vortex::moe::ResidencyTier::kRamPinned
                : vortex::moe::ResidencyTier::kRamPageable;

            if (is_pinned) {
                stats_.ram_hot_pinned_bytes += lay.total_pack_bytes;
            } else {
                stats_.ram_hot_pageable_bytes += lay.total_pack_bytes;
            }
        }
    }

    // 4. Nap LM Head (output.weight, ~724.95 MiB)
    lm_head_bytes_   = index.output.total_bytes;
    lm_head_qtype_   = index.output.quant_type;
    lm_head_in_vram_ = dp.plan.lm_head_in_vram;

    if (lm_head_in_vram_) {
        cu_err = cudaMalloc(&d_lm_head_, static_cast<size_t>(lm_head_bytes_));
        if (cu_err != cudaSuccess) {
            cleanup_temp();
            out_error = std::string("cudaMalloc LM Head that bai: ") + cudaGetErrorString(cu_err);
            release();
            return false;
        }
        if (!upload_span_chunked_to_vram(
                streamer, index.output, d_lm_head_, h_chunk, kUploadChunkBytes, stats_.total_disk_bytes_read, out_error)) {
            cleanup_temp();
            release();
            return false;
        }
        stats_.vram_lm_head_bytes = lm_head_bytes_;
    } else {
        h_lm_head_           = _aligned_malloc(static_cast<size_t>(lm_head_bytes_), 64ULL);
        lm_head_host_pinned_ = false;
        if (h_lm_head_ == nullptr) {
            cleanup_temp();
            out_error = "Khong du Host RAM cap phat LM Head (output.weight).";
            release();
            return false;
        }
        if (!streamer.read_span_sync(index.output, 0ULL, static_cast<size_t>(lm_head_bytes_), h_lm_head_)) {
            cleanup_temp();
            out_error = "Doc LM Head (output.weight) tu NVMe that bai.";
            release();
            return false;
        }
        stats_.total_disk_bytes_read += lm_head_bytes_;
        stats_.ram_lm_head_bytes      = lm_head_bytes_;
    }

    cleanup_temp();

    const auto t1 = std::chrono::steady_clock::now();
    stats_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    loaded_ = true;
    return true;
}

bool DeepSeekHotWeightsStore::stage_spillover_layer_async(
    uint32_t     layer_idx,
    uint32_t     staging_slot,
    cudaStream_t h2d_stream
) const noexcept {
    if (!loaded_ || layer_idx >= num_layers_) {
        return false;
    }
    const auto& rec = layers_[layer_idx];
    if (rec.actual_tier == vortex::moe::ResidencyTier::kVramResident) {
        return true; // Da nam san tren VRAM
    }
    if (staging_slot >= kDsVramHotStagingSlots || d_staging_pool_ == nullptr || rec.h_spillover_buf == nullptr) {
        return false;
    }

    void* dst = staging_slot_ptr(staging_slot);
    // Voi MoE spillover: copy tron goi (MLA + Shared ~136.25 MiB) vao 1 khe staging.
    // Voi Dense spillover (L0..L2): copy rieng MLA (~105.51 MiB) vao khe staging (FFN dung stage_dense_ffn_async).
    const size_t bytes_to_copy = (rec.layout.total_pack_bytes <= staging_slot_bytes_)
        ? static_cast<size_t>(rec.layout.total_pack_bytes)
        : static_cast<size_t>(rec.layout.mla_pack_bytes);

    if (bytes_to_copy > staging_slot_bytes_) {
        return false;
    }
    return cudaMemcpyAsync(dst, rec.h_spillover_buf, bytes_to_copy, cudaMemcpyHostToDevice, h2d_stream) == cudaSuccess;
}

bool DeepSeekHotWeightsStore::stage_dense_ffn_async(
    uint32_t     layer_idx,
    cudaStream_t h2d_stream
) const noexcept {
    if (!loaded_ || layer_idx >= num_layers_) {
        return false;
    }
    const auto& rec = layers_[layer_idx];
    if (!rec.layout.is_dense) {
        return false;
    }
    if (rec.actual_tier == vortex::moe::ResidencyTier::kVramResident) {
        return true;
    }
    if (d_staging_pool_ == nullptr || rec.h_spillover_buf == nullptr) {
        return false;
    }
    if (rec.layout.ffn_pack_bytes > staging_total_bytes_) {
        return false;
    }

    const uint8_t* src = rec.h_spillover_buf + rec.layout.mla_pack_bytes;
    return cudaMemcpyAsync(
        d_staging_pool_,
        src,
        static_cast<size_t>(rec.layout.ffn_pack_bytes),
        cudaMemcpyHostToDevice,
        h2d_stream
    ) == cudaSuccess;
}

DeepSeekLayerHotView DeepSeekHotWeightsStore::get_layer_view(
    uint32_t layer_idx,
    uint32_t staging_slot
) const noexcept {
    DeepSeekLayerHotView view{};
    if (!loaded_ || layer_idx >= num_layers_) {
        return view;
    }

    const auto& rec = layers_[layer_idx];
    const auto& lay = rec.layout;

    view.layer_idx      = lay.layer_idx;
    view.is_dense       = lay.is_dense;
    view.has_split_kv_b = lay.has_split_kv_b;
    view.residency      = rec.actual_tier;

    view.d_attn_norm    = rec.d_attn_norm;
    view.d_q_a_norm     = rec.d_q_a_norm;
    view.d_kv_a_norm    = rec.d_kv_a_norm;
    view.d_ffn_norm     = rec.d_ffn_norm;
    view.d_router_f16   = rec.d_router_f16;
    view.d_router_bias  = rec.d_router_bias;

    const uint8_t* mla_base = (rec.actual_tier == vortex::moe::ResidencyTier::kVramResident)
        ? rec.d_resident_base
        : static_cast<const uint8_t*>(staging_slot_ptr(staging_slot));

    if (mla_base != nullptr) {
        view.d_q_a          = mla_base + lay.off_q_a;
        view.qtype_q_a      = lay.qtype_q_a;
        view.d_q_b          = mla_base + lay.off_q_b;
        view.qtype_q_b      = lay.qtype_q_b;
        view.d_kv_a_mqa     = mla_base + lay.off_kv_a_mqa;
        view.qtype_kv_a_mqa = lay.qtype_kv_a_mqa;
        if (lay.has_split_kv_b) {
            view.d_k_b     = mla_base + lay.off_k_b;
            view.qtype_k_b = lay.qtype_k_b;
            view.d_v_b     = mla_base + lay.off_v_b;
            view.qtype_v_b = lay.qtype_v_b;
        } else {
            view.d_kv_b     = mla_base + lay.off_kv_b;
            view.qtype_kv_b = lay.qtype_kv_b;
        }
        view.d_attn_output = mla_base + lay.off_attn_output;
        view.qtype_attn_o  = lay.qtype_attn_output;

        const bool ffn_in_same_base =
            (rec.actual_tier == vortex::moe::ResidencyTier::kVramResident) ||
            (lay.total_pack_bytes <= staging_slot_bytes_);

        const uint8_t* ffn_base = ffn_in_same_base
            ? (mla_base + lay.mla_pack_bytes)
            : d_staging_pool_;

        if (ffn_base != nullptr) {
            view.d_ffn_gate     = ffn_base + lay.off_ffn_gate;
            view.qtype_ffn_gate = lay.qtype_ffn_gate;
            view.d_ffn_up       = ffn_base + lay.off_ffn_up;
            view.qtype_ffn_up   = lay.qtype_ffn_up;
            view.d_ffn_down     = ffn_base + lay.off_ffn_down;
            view.qtype_ffn_down = lay.qtype_ffn_down;
        }
    }

    return view;
}

DeepSeekLayerHotView DeepSeekHotWeightsStore::get_dense_ffn_view(uint32_t layer_idx) const noexcept {
    return get_layer_view(layer_idx, 0U);
}

bool DeepSeekHotWeightsStore::is_layer_vram_resident(uint32_t layer_idx) const noexcept {
    return loaded_ && layer_idx < num_layers_ &&
           layers_[layer_idx].actual_tier == vortex::moe::ResidencyTier::kVramResident;
}

bool DeepSeekHotWeightsStore::is_layer_pinned_ram(uint32_t layer_idx) const noexcept {
    return loaded_ && layer_idx < num_layers_ &&
           layers_[layer_idx].actual_tier == vortex::moe::ResidencyTier::kRamPinned;
}

vortex::moe::ResidencyTier DeepSeekHotWeightsStore::layer_residency(uint32_t layer_idx) const noexcept {
    return (loaded_ && layer_idx < num_layers_)
        ? layers_[layer_idx].actual_tier
        : vortex::moe::ResidencyTier::kDiskNvme;
}

void* DeepSeekHotWeightsStore::staging_slot_ptr(uint32_t staging_slot) const noexcept {
    if (d_staging_pool_ == nullptr || staging_slot >= kDsVramHotStagingSlots) {
        return nullptr;
    }
    return d_staging_pool_ + static_cast<size_t>(staging_slot) * static_cast<size_t>(staging_slot_bytes_);
}

} // namespace vortex::deepseek
