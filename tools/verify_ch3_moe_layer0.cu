#include "io/gguf_split_loader.hpp"
#include "io/moe_nvme_streamer.hpp"
#include "kernels/gguf_quants.cuh"
#include "kernels/qwen3_moe_kernels.hpp"
#include "memory/expert_cache_manager.hpp"
#include "memory/expert_vram_ring.hpp"
#include "memory/static_hot_weights.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// ============================================================================
// 1. Golden CPU FP32 Dequantizers (IEEE 754 FP16 + Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0)
// ============================================================================

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;

    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void half2_to_f32_pair(const __half2& dm, float& out_d, float& out_m) noexcept {
    uint16_t raw[2] = {0U, 0U};
    std::memcpy(raw, &dm, sizeof(raw));
    out_d = fp16_bits_to_f32(raw[0]);
    out_m = fp16_bits_to_f32(raw[1]);
}

inline float half_to_f32(const __half& h) noexcept {
    uint16_t raw = 0U;
    std::memcpy(&raw, &h, sizeof(raw));
    return fp16_bits_to_f32(raw);
}

bool dequant_row_cpu(uint8_t qtype, const void* src_row, int cols, float* dst_f32) noexcept {
    using namespace vortex::kernels;
    const int nb_k = cols / QK_K;

    switch (qtype) {
        case vortex::moe::kQuantF32: {
            std::memcpy(dst_f32, src_row, static_cast<size_t>(cols) * sizeof(float));
            return true;
        }
        case vortex::moe::kQuantF16: {
            const auto* src = static_cast<const uint16_t*>(src_row);
            for (int i = 0; i < cols; ++i) dst_f32[i] = fp16_bits_to_f32(src[i]);
            return true;
        }
        case vortex::moe::kQuantQ8_0: {
            const int nb = cols / 32;
            const auto* blks = static_cast<const block_q8_0*>(src_row);
            for (int b = 0; b < nb; ++b) {
                const float d = half_to_f32(blks[b].d);
                for (int i = 0; i < 32; ++i) {
                    dst_f32[b * 32 + i] = d * static_cast<float>(blks[b].qs[i]);
                }
            }
            return true;
        }
        case vortex::moe::kQuantQ2_K: {
            const auto* blks = static_cast<const block_q2_K*>(src_row);
            float* y = dst_f32;
            for (int i = 0; i < nb_k; ++i) {
                float d = 0.0f, min_v = 0.0f;
                half2_to_f32_pair(blks[i].dm, d, min_v);
                const uint8_t* q = blks[i].qs;
                int is = 0;
                for (int n = 0; n < QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = blks[i].scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0FU);
                        float ml = min_v * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3U)) - ml;
                        }
                        sc = blks[i].scales[is++];
                        dl = d * static_cast<float>(sc & 0x0FU);
                        ml = min_v * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3U)) - ml;
                        }
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return true;
        }
        case vortex::moe::kQuantQ3_K: {
            constexpr uint32_t kmask1 = 0x03030303U;
            constexpr uint32_t kmask2 = 0x0F0F0F0FU;
            const auto* blks = static_cast<const block_q3_K*>(src_row);
            float* y = dst_f32;
            for (int i = 0; i < nb_k; ++i) {
                const float d_all = half_to_f32(blks[i].d);
                const uint8_t* q  = blks[i].qs;
                const uint8_t* hm = blks[i].hmask;

                uint32_t aux[4] = {0U, 0U, 0U, 0U};
                std::memcpy(aux, blks[i].scales, 12);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const auto* scales = reinterpret_cast<const int8_t*>(aux);

                uint8_t m = 1U;
                int is = 0;
                for (int n = 0; n < QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3U) - ((hm[l] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l + 16] >> shift) & 3U) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return true;
        }
        case vortex::moe::kQuantQ4_K: {
            const auto* blks = static_cast<const block_q4_K*>(src_row);
            float* y = dst_f32;
            for (int i = 0; i < nb_k; ++i) {
                float d = 0.0f, min_v = 0.0f;
                half2_to_f32_pair(blks[i].dm, d, min_v);
                const uint8_t* q = blks[i].qs;
                int is = 0;
                for (int j = 0; j < QK_K; j += 64) {
                    uint8_t sc = 0U, m = 0U;
                    get_scale_min_k4(is + 0, blks[i].scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = min_v * static_cast<float>(m);
                    get_scale_min_k4(is + 1, blks[i].scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = min_v * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }
        case vortex::moe::kQuantQ5_K: {
            const auto* blks = static_cast<const block_q5_K*>(src_row);
            float* y = dst_f32;
            for (int i = 0; i < nb_k; ++i) {
                float d = 0.0f, min_v = 0.0f;
                half2_to_f32_pair(blks[i].dm, d, min_v);
                const uint8_t* ql = blks[i].qs;
                const uint8_t* qh = blks[i].qh;
                int is = 0;
                uint8_t u1 = 1U;
                uint8_t u2 = 2U;
                for (int j = 0; j < QK_K; j += 64) {
                    uint8_t sc = 0U, m = 0U;
                    get_scale_min_k4(is + 0, blks[i].scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = min_v * static_cast<float>(m);
                    get_scale_min_k4(is + 1, blks[i].scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = min_v * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d1 * static_cast<float>((ql[l] & 0x0FU) + ((qh[l] & u1) ? 16U : 0U)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16U : 0U)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return true;
        }
        case vortex::moe::kQuantQ6_K: {
            const auto* blks = static_cast<const block_q6_K*>(src_row);
            float* y = dst_f32;
            for (int i = 0; i < nb_k; ++i) {
                const float d = half_to_f32(blks[i].d);
                const uint8_t* ql = blks[i].ql;
                const uint8_t* qh = blks[i].qh;
                const int8_t*  sc = blks[i].scales;
                for (int n = 0; n < QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                        y[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// ============================================================================
// 2. Golden CPU FP32 Operations (Multi-Threaded GEMM, QK-Norm, NeoX RoPE, GQA, Router, SwiGLU)
// ============================================================================

void cpu_matmul_quant(
    uint8_t      qtype,
    const void*  w_quant,   // [out_rows, in_cols]
    const float* x,         // [batch, in_cols]
    float*       y,         // [batch, out_rows]
    int          out_rows,
    int          in_cols,
    int          batch,
    bool         add_residual
) {
    const size_t row_bytes = static_cast<size_t>(vortex::moe::moe_quant_row_bytes(qtype, static_cast<uint64_t>(in_cols)));
    const auto*  w_bytes   = static_cast<const uint8_t*>(w_quant);

    const unsigned int hw      = std::max(1U, std::thread::hardware_concurrency());
    const unsigned int nthread = std::min<unsigned int>(hw, 8U);

    auto worker = [&](int r_begin, int r_end) {
        std::vector<float> row_f32(static_cast<size_t>(in_cols));
        for (int r = r_begin; r < r_end; ++r) {
            dequant_row_cpu(qtype, w_bytes + static_cast<size_t>(r) * row_bytes, in_cols, row_f32.data());
            for (int b = 0; b < batch; ++b) {
                const float* xb = x + static_cast<size_t>(b) * static_cast<size_t>(in_cols);
                double acc = 0.0;
                for (int c = 0; c < in_cols; ++c) {
                    acc += static_cast<double>(row_f32[c]) * static_cast<double>(xb[c]);
                }
                float& dst = y[static_cast<size_t>(b) * static_cast<size_t>(out_rows) + static_cast<size_t>(r)];
                dst = add_residual ? (dst + static_cast<float>(acc)) : static_cast<float>(acc);
            }
        }
    };

    if (out_rows < 256 || nthread == 1U) {
        worker(0, out_rows);
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(nthread);
    const int chunk = (out_rows + static_cast<int>(nthread) - 1) / static_cast<int>(nthread);
    for (unsigned int t = 0U; t < nthread; ++t) {
        const int r0 = static_cast<int>(t) * chunk;
        const int r1 = std::min(out_rows, r0 + chunk);
        if (r0 < r1) {
            threads.emplace_back(worker, r0, r1);
        }
    }
    for (auto& th : threads) th.join();
}

void cpu_rmsnorm(const float* x, const float* w, float* out, int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float*       yr = out + static_cast<size_t>(r) * dim;
        double sum_sq = 0.0;
        for (int i = 0; i < dim; ++i) sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
        for (int i = 0; i < dim; ++i) yr[i] = xr[i] * inv_rms * w[i];
    }
}

void cpu_per_head_qknorm_and_neox_rope(
    float*              qk,
    const float*        head_w,
    int                 batch,
    int                 num_heads,
    int                 head_dim,
    int                 past_len,
    const int32_t*      pos_ids,
    float               eps,
    float               rope_theta
) {
    const int half_dim = head_dim / 2;
    for (int b = 0; b < batch; ++b) {
        const int pos = (pos_ids != nullptr) ? pos_ids[b] : (past_len + b);
        for (int h = 0; h < num_heads; ++h) {
            float* ptr = qk + (static_cast<size_t>(b) * num_heads + h) * head_dim;
            double sum_sq = 0.0;
            for (int d = 0; d < head_dim; ++d) sum_sq += static_cast<double>(ptr[d]) * static_cast<double>(ptr[d]);
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(head_dim)) + eps);
            for (int d = 0; d < head_dim; ++d) ptr[d] = ptr[d] * inv_rms * head_w[d];

            // NeoX Half-Split RoPE: (i, i + head_dim/2)
            for (int i = 0; i < half_dim; ++i) {
                const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
                const double angle    = static_cast<double>(pos) * std::pow(static_cast<double>(rope_theta), exponent);
                const float  c        = static_cast<float>(std::cos(angle));
                const float  s        = static_cast<float>(std::sin(angle));
                const float  x0       = ptr[i];
                const float  x1       = ptr[i + half_dim];
                ptr[i]            = x0 * c - x1 * s;
                ptr[i + half_dim] = x0 * s + x1 * c;
            }
        }
    }
}

struct CpuKvCache {
    int                max_seq_len  = 0;
    int                num_kv_heads = 4;
    int                head_dim     = 128;
    std::vector<float> k;
    std::vector<float> v;

    void init(int seq, int kv_h, int hd) {
        max_seq_len  = seq;
        num_kv_heads = kv_h;
        head_dim     = hd;
        k.assign(static_cast<size_t>(seq) * kv_h * hd, 0.0f);
        v.assign(static_cast<size_t>(seq) * kv_h * hd, 0.0f);
    }

    void write(int past_len, int batch, const float* k_in, const float* v_in) {
        const size_t stride = static_cast<size_t>(num_kv_heads) * head_dim;
        for (int b = 0; b < batch; ++b) {
            std::memcpy(k.data() + static_cast<size_t>(past_len + b) * stride,
                        k_in + static_cast<size_t>(b) * stride, stride * sizeof(float));
            std::memcpy(v.data() + static_cast<size_t>(past_len + b) * stride,
                        v_in + static_cast<size_t>(b) * stride, stride * sizeof(float));
        }
    }
};

void cpu_gqa_attention(
    const float*        q,
    const CpuKvCache&   kv,
    float*              attn_out,
    int                 past_len,
    int                 batch,
    int                 num_q_heads,
    int                 num_kv_heads,
    int                 head_dim,
    const uint64_t*     tree_mask // nullptr -> Causal
) {
    const int   gqa_ratio  = num_q_heads / num_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int   kv_len_max = past_len + batch;

    std::vector<float> scores(static_cast<size_t>(kv_len_max));

    for (int b = 0; b < batch; ++b) {
        const int kv_len = (tree_mask != nullptr) ? (past_len + batch) : (past_len + b + 1);
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa_ratio;
            const float* q_ptr = q + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;

            float max_s = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < kv_len; ++t) {
                if (tree_mask != nullptr && t >= past_len) {
                    const int j = t - past_len;
                    const uint64_t w = tree_mask[b * vortex::moe::kernels::kMoeTreeMaskWords + (j >> 6)];
                    if (((w >> (j & 63)) & 1ULL) == 0ULL) {
                        scores[t] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                }
                const float* k_ptr = kv.k.data() + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                scores[t] = static_cast<float>(dot) * inv_sqrt_d;
                max_s = std::max(max_s, scores[t]);
            }

            double sum_exp = 0.0;
            for (int t = 0; t < kv_len; ++t) {
                if (std::isfinite(scores[t])) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_exp += static_cast<double>(scores[t]);
                } else {
                    scores[t] = 0.0f;
                }
            }

            float* out_ptr = attn_out + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;
            std::fill(out_ptr, out_ptr + head_dim, 0.0f);
            const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (int t = 0; t < kv_len; ++t) {
                if (scores[t] == 0.0f) continue;
                const float p = static_cast<float>(static_cast<double>(scores[t]) * inv_sum);
                const float* v_ptr = kv.v.data() + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    out_ptr[d] += p * v_ptr[d];
                }
            }
        }
    }
}

void cpu_router_topk(
    const float* router_w, // [num_experts, hidden_dim]
    const float* ffn_norm, // [batch, hidden_dim]
    float*       logits,   // [batch, num_experts]
    int32_t*     topk_ids, // [batch, top_k]
    float*       topk_w,   // [batch, top_k]
    int          batch,
    int          hidden_dim,
    int          num_experts,
    int          top_k,
    bool         norm_topk_prob
) {
    cpu_matmul_quant(vortex::moe::kQuantF32, router_w, ffn_norm, logits, num_experts, hidden_dim, batch, false);
    std::vector<float> probs(static_cast<size_t>(num_experts));

    for (int b = 0; b < batch; ++b) {
        const float* row = logits + static_cast<size_t>(b) * num_experts;
        float max_v = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < num_experts; ++e) max_v = std::max(max_v, row[e]);

        double sum_exp = 0.0;
        for (int e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(row[e] - max_v);
            sum_exp += static_cast<double>(probs[e]);
        }
        for (int e = 0; e < num_experts; ++e) probs[e] = static_cast<float>(probs[e] / sum_exp);

        int32_t* ids_b = topk_ids + static_cast<size_t>(b) * top_k;
        float*   w_b   = topk_w   + static_cast<size_t>(b) * top_k;
        float    tsum  = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   best_e = -1;
            float best_p = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = e;
                }
            }
            ids_b[k] = best_e;
            w_b[k]   = best_p;
            tsum    += best_p;
            probs[best_e] = -2.0f;
        }
        if (norm_topk_prob && tsum > 0.0f) {
            for (int k = 0; k < top_k; ++k) w_b[k] /= tsum;
        }
    }
}

void cpu_expert_swiglu_accumulate(
    uint8_t               type_gate,
    uint8_t               type_up,
    uint8_t               type_down,
    const uint8_t*        gate_w,
    const uint8_t*        up_w,
    const uint8_t*        down_w,
    const float*          ffn_norm,       // [B, hidden_dim]
    const std::vector<int32_t>& tok_ids,
    const std::vector<float>&   tok_weights,
    int                   hidden_dim,
    int                   inter_dim,
    float*                hidden_accum    // [B, hidden_dim]
) {
    const int m = static_cast<int>(tok_ids.size());
    if (m == 0) return;

    std::vector<float> x_in(static_cast<size_t>(m) * hidden_dim);
    for (int i = 0; i < m; ++i) {
        std::memcpy(x_in.data() + static_cast<size_t>(i) * hidden_dim,
                    ffn_norm + static_cast<size_t>(tok_ids[i]) * hidden_dim,
                    static_cast<size_t>(hidden_dim) * sizeof(float));
    }

    std::vector<float> gate(static_cast<size_t>(m) * inter_dim);
    std::vector<float> up(static_cast<size_t>(m) * inter_dim);
    cpu_matmul_quant(type_gate, gate_w, x_in.data(), gate.data(), inter_dim, hidden_dim, m, false);
    cpu_matmul_quant(type_up,   up_w,   x_in.data(), up.data(),   inter_dim, hidden_dim, m, false);

    std::vector<float> inter(static_cast<size_t>(m) * inter_dim);
    for (size_t i = 0; i < inter.size(); ++i) {
        const float g = gate[i];
        inter[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }

    std::vector<float> down(static_cast<size_t>(m) * hidden_dim);
    cpu_matmul_quant(type_down, down_w, inter.data(), down.data(), hidden_dim, inter_dim, m, false);

    for (int i = 0; i < m; ++i) {
        float* dst = hidden_accum + static_cast<size_t>(tok_ids[i]) * hidden_dim;
        const float* src = down.data() + static_cast<size_t>(i) * hidden_dim;
        const float w = tok_weights[i];
        for (int d = 0; d < hidden_dim; ++d) {
            dst[d] += w * src[d];
        }
    }
}

// ============================================================================
// 3. Metrics & Helpers
// ============================================================================

struct MetricResult {
    double cosine      = 0.0;
    double max_abs_err = 0.0;
    double rmse        = 0.0;
};

MetricResult compute_metrics(const float* gpu, const float* cpu, size_t n) noexcept {
    double dot = 0.0, ng = 0.0, nc = 0.0, max_e = 0.0, sq_e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(gpu[i]);
        const double c = static_cast<double>(cpu[i]);
        const double e = std::abs(g - c);
        dot  += g * c;
        ng   += g * g;
        nc   += c * c;
        sq_e += e * e;
        if (e > max_e) max_e = e;
    }
    MetricResult m{};
    m.cosine      = (ng > 0.0 && nc > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nc))) : 0.0;
    m.max_abs_err = max_e;
    m.rmse        = (n > 0ULL) ? std::sqrt(sq_e / static_cast<double>(n)) : 0.0;
    return m;
}

bool print_check(const char* name, const MetricResult& m, double min_cos) {
    const bool pass = (m.cosine >= min_cos);
    std::cout << "  [" << (pass ? "PASS" : "FAIL") << "] " << std::left << std::setw(42) << name
              << " | Cos=" << std::fixed << std::setprecision(6) << m.cosine
              << " (req>=" << std::setprecision(4) << min_cos << ")"
              << " | MaxErr=" << std::scientific << std::setprecision(3) << m.max_abs_err
              << " | RMSE=" << m.rmse << std::fixed << "\n";
    return pass;
}

struct Layer0HostAndDevice {
    // Host copies cho Golden CPU FP32
    std::vector<float>   h_attn_norm;
    std::vector<float>   h_q_norm;
    std::vector<float>   h_k_norm;
    std::vector<float>   h_ffn_norm;
    std::vector<float>   h_router_w;
    std::vector<uint8_t> h_wq, h_wk, h_wv, h_wo;

    // Device pools + LayerHotWeightsView cho GPU
    void*                            d_rn_pool   = nullptr;
    void*                            d_attn_pool = nullptr;
    vortex::moe::LayerHotWeightsView view{};

    bool load(const vortex::moe::MoeModelIndex& index, vortex::moe::MoeNvmeStreamer& streamer) {
        const auto& L = index.layers[0];
        auto read_f32 = [&](const vortex::moe::GgufTensorSpan& sp, std::vector<float>& out) {
            out.resize(static_cast<size_t>(sp.total_bytes / sizeof(float)));
            return streamer.read_span_sync(sp, 0ULL, static_cast<size_t>(sp.total_bytes), out.data());
        };
        auto read_u8 = [&](const vortex::moe::GgufTensorSpan& sp, std::vector<uint8_t>& out) {
            out.resize(static_cast<size_t>(sp.total_bytes));
            return streamer.read_span_sync(sp, 0ULL, static_cast<size_t>(sp.total_bytes), out.data());
        };

        if (!read_f32(L.attn_norm,    h_attn_norm) ||
            !read_f32(L.attn_q_norm,  h_q_norm)    ||
            !read_f32(L.attn_k_norm,  h_k_norm)    ||
            !read_f32(L.ffn_norm,     h_ffn_norm)  ||
            !read_f32(L.ffn_gate_inp, h_router_w)  ||
            !read_u8 (L.attn_q,       h_wq)        ||
            !read_u8 (L.attn_k,       h_wk)        ||
            !read_u8 (L.attn_v,       h_wv)        ||
            !read_u8 (L.attn_o,       h_wo)) {
            return false;
        }

        // Upload Router+Norms
        const uint64_t s_an = vortex::moe::align_up_u64(L.attn_norm.total_bytes, 256ULL);
        const uint64_t s_qn = vortex::moe::align_up_u64(L.attn_q_norm.total_bytes, 256ULL);
        const uint64_t s_kn = vortex::moe::align_up_u64(L.attn_k_norm.total_bytes, 256ULL);
        const uint64_t s_fn = vortex::moe::align_up_u64(L.ffn_norm.total_bytes, 256ULL);
        const uint64_t s_rt = vortex::moe::align_up_u64(L.ffn_gate_inp.total_bytes, 256ULL);
        if (cudaMalloc(&d_rn_pool, static_cast<size_t>(s_an + s_qn + s_kn + s_fn + s_rt)) != cudaSuccess) return false;

        auto* p = static_cast<uint8_t*>(d_rn_pool);
        view.d_attn_norm   = p; cudaMemcpy(p, h_attn_norm.data(), L.attn_norm.total_bytes, cudaMemcpyHostToDevice); p += s_an;
        view.d_attn_q_norm = p; cudaMemcpy(p, h_q_norm.data(),    L.attn_q_norm.total_bytes, cudaMemcpyHostToDevice); p += s_qn;
        view.d_attn_k_norm = p; cudaMemcpy(p, h_k_norm.data(),    L.attn_k_norm.total_bytes, cudaMemcpyHostToDevice); p += s_kn;
        view.d_ffn_norm    = p; cudaMemcpy(p, h_ffn_norm.data(),  L.ffn_norm.total_bytes, cudaMemcpyHostToDevice); p += s_fn;
        view.d_router_w    = p; cudaMemcpy(p, h_router_w.data(),  L.ffn_gate_inp.total_bytes, cudaMemcpyHostToDevice);
        view.type_router   = L.ffn_gate_inp.quant_type;

        // Upload Attention Q/K/V/O
        auto& ao = view.attn_layout;
        ao.off_q       = 0U;
        ao.off_k       = static_cast<uint32_t>(vortex::moe::align_up_u64(L.attn_q.total_bytes, 256ULL));
        ao.off_v       = static_cast<uint32_t>(vortex::moe::align_up_u64(ao.off_k + L.attn_k.total_bytes, 256ULL));
        ao.off_o       = static_cast<uint32_t>(vortex::moe::align_up_u64(ao.off_v + L.attn_v.total_bytes, 256ULL));
        ao.total_bytes = static_cast<uint32_t>(vortex::moe::align_up_u64(ao.off_o + L.attn_o.total_bytes, 4096ULL));
        ao.type_q      = L.attn_q.quant_type;
        ao.type_k      = L.attn_k.quant_type;
        ao.type_v      = L.attn_v.quant_type;
        ao.type_o      = L.attn_o.quant_type;

        if (cudaMalloc(&d_attn_pool, ao.total_bytes) != cudaSuccess) return false;
        auto* a = static_cast<uint8_t*>(d_attn_pool);
        cudaMemcpy(a + ao.off_q, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(a + ao.off_k, h_wk.data(), h_wk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(a + ao.off_v, h_wv.data(), h_wv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(a + ao.off_o, h_wo.data(), h_wo.size(), cudaMemcpyHostToDevice);
        view.attn_on_vram = true;
        view.d_attn_base  = d_attn_pool;
        return true;
    }

    ~Layer0HostAndDevice() {
        if (d_rn_pool)   cudaFree(d_rn_pool);
        if (d_attn_pool) cudaFree(d_attn_pool);
    }
};

bool load_real_token_embeddings(
    const vortex::moe::MoeModelIndex& index,
    vortex::moe::MoeNvmeStreamer&     streamer,
    const std::vector<uint32_t>&      token_ids,
    std::vector<float>&               out_fp32,
    std::vector<uint8_t>&             out_tok0_raw
) {
    const int    H         = static_cast<int>(index.config.hidden_dim);
    const size_t row_bytes = static_cast<size_t>(
        vortex::moe::moe_quant_row_bytes(index.token_embd.quant_type, static_cast<uint64_t>(H))
    );
    out_fp32.resize(token_ids.size() * static_cast<size_t>(H));
    std::vector<uint8_t> raw(row_bytes);

    for (size_t i = 0; i < token_ids.size(); ++i) {
        const uint32_t tid = token_ids[i] % index.config.vocab_size;
        if (!streamer.read_span_sync(index.token_embd, static_cast<uint64_t>(tid) * row_bytes, row_bytes, raw.data())) {
            return false;
        }
        if (i == 0ULL) out_tok0_raw = raw;
        if (!dequant_row_cpu(index.token_embd.quant_type, raw.data(), H, out_fp32.data() + i * H)) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_path = (argc >= 2)
        ? std::string(argv[1])
        : std::string(R"(D:\VortexModels\Qwen3_235B)");

    std::cout << "=== Vortex-MoE Ch3 Mathematical Verification: Real Layer 0 (Qwen3-235B) ===\n";
    std::cout << "Model Path: " << model_path << "\n\n";

    vortex::moe::MoeModelIndex index;
    std::string err;
    if (!vortex::moe::GgufSplitLoader::load(model_path, index, err)) {
        std::cerr << "[FAIL] GgufSplitLoader::load: " << err << "\n";
        return 1;
    }

    const auto& cfg   = index.config;
    const int   H     = static_cast<int>(cfg.hidden_dim);
    const int   Q_dim = static_cast<int>(cfg.q_dim());
    const int   KV_d  = static_cast<int>(cfg.kv_dim());
    const int   I_moe = static_cast<int>(cfg.moe_inter_dim);
    const int   n_q   = static_cast<int>(cfg.num_q_heads);
    const int   n_kv  = static_cast<int>(cfg.num_kv_heads);
    const int   hd    = static_cast<int>(cfg.head_dim);
    const int   n_exp = static_cast<int>(cfg.num_experts);
    const int   top_k = static_cast<int>(cfg.top_k_experts);

    const auto& L0 = index.layers[0];
    std::cout << "[MODEL] L0 Quants: Q=" << vortex::moe::moe_quant_type_name(L0.attn_q.quant_type)
              << " K=" << vortex::moe::moe_quant_type_name(L0.attn_k.quant_type)
              << " V=" << vortex::moe::moe_quant_type_name(L0.attn_v.quant_type)
              << " O=" << vortex::moe::moe_quant_type_name(L0.attn_o.quant_type)
              << " | Router=" << vortex::moe::moe_quant_type_name(L0.ffn_gate_inp.quant_type)
              << " | Experts G/U/D=" << vortex::moe::moe_quant_type_name(L0.ffn_gate_exps.quant_type)
              << "/" << vortex::moe::moe_quant_type_name(L0.ffn_up_exps.quant_type)
              << "/" << vortex::moe::moe_quant_type_name(L0.ffn_down_exps.quant_type)
              << " | rope_theta=" << cfg.rope_theta << ", eps=" << cfg.rms_eps << "\n";

    vortex::moe::MoeNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::cerr << "[FAIL] MoeNvmeStreamer::open: " << err << "\n";
        return 2;
    }

    Layer0HostAndDevice layer0;
    if (!layer0.load(index, streamer)) {
        std::cerr << "[FAIL] Nap Layer 0 hot weights that bai.\n";
        return 3;
    }

    // Khoi tao Qwen3MoeLayerKernels (max_batch = 32), 1-layer FP8 KV Cache (seq=128), Bounce + VRAM Ring
    constexpr int kTestMaxBatch = 32;
    constexpr int kTestMaxSeq   = 128;

    vortex::moe::kernels::Qwen3MoeLayerKernels kernels;
    if (!kernels.init(cfg, kTestMaxBatch, err)) {
        std::cerr << "[FAIL] Qwen3MoeLayerKernels::init: " << err << "\n";
        return 4;
    }
    std::cout << "[INIT] Qwen3MoeLayerKernels workspace = "
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(kernels.workspace_bytes()) / (1024.0 * 1024.0)) << " MiB VRAM\n";

    vortex::moe::kernels::Qwen3Fp8KvCacheView gpu_kv{};
    gpu_kv.num_layers   = 1;
    gpu_kv.max_seq_len  = kTestMaxSeq;
    gpu_kv.num_kv_heads = n_kv;
    gpu_kv.head_dim     = hd;
    const size_t kv_elems  = static_cast<size_t>(kTestMaxSeq) * n_kv * hd;
    const size_t sc_elems  = static_cast<size_t>(kTestMaxSeq) * n_kv;
    cudaMalloc(&gpu_kv.k_cache,  kv_elems * sizeof(__nv_fp8_e4m3));
    cudaMalloc(&gpu_kv.v_cache,  kv_elems * sizeof(__nv_fp8_e4m3));
    cudaMalloc(&gpu_kv.k_scales, sc_elems * sizeof(__half));
    cudaMalloc(&gpu_kv.v_scales, sc_elems * sizeof(__half));

    CpuKvCache cpu_kv;
    cpu_kv.init(kTestMaxSeq, n_kv, hd);

    vortex::moe::PinnedBouncePool bounce_pool;
    if (!bounce_pool.allocate(8U, index.max_expert_bounce_bytes, err)) {
        std::cerr << "[FAIL] PinnedBouncePool: " << err << "\n";
        return 5;
    }
    vortex::moe::ExpertVramRing vram_ring;
    const auto l0_packed_layout = vortex::moe::ExpertPackedLayout::from_layer(L0);
    if (!vram_ring.allocate(8U, l0_packed_layout.total_bytes, err)) {
        std::cerr << "[FAIL] ExpertVramRing: " << err << "\n";
        return 5;
    }

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    // Lay 25 token that tu token_embd.weight:
    //   [0..17]  : Prefill B = 18 (kich hoat Tensor Core >= 16)
    //   [18]     : Decode  B = 1  (past_len = 18, kich hoat __dp4a)
    //   [19..24] : Speculative Tree B = 6 (past_len = 19, 256-bit custom tree mask)
    const std::vector<uint32_t> token_ids = {
        151644U, 8948U, 198U, 2610U, 525U, 264U, 10950U, 17847U, 13U,
        151645U, 198U, 151644U, 872U, 198U, 9707U, 11U, 1246U, 525U,
        498U,
        1189U, 30U, 151645U, 198U, 151644U, 77091U
    };

    std::vector<float>   all_embd_cpu;
    std::vector<uint8_t> tok0_raw;
    if (!load_real_token_embeddings(index, streamer, token_ids, all_embd_cpu, tok0_raw)) {
        std::cerr << "[FAIL] Doc token_embd.weight that bai.\n";
        return 6;
    }

    bool all_passed = true;

    // Bonus Check 0: Kiem tra dequant_single_row_to_fp32() tren GPU cho token_embd[0]
    {
        void*  d_raw = nullptr;
        float* d_out = nullptr;
        cudaMalloc(&d_raw, tok0_raw.size());
        cudaMalloc(&d_out, static_cast<size_t>(H) * sizeof(float));
        cudaMemcpy(d_raw, tok0_raw.data(), tok0_raw.size(), cudaMemcpyHostToDevice);
        kernels.dequant_single_row_to_fp32(index.token_embd.quant_type, d_raw, H, d_out, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> gpu_embd0(H);
        cudaMemcpy(gpu_embd0.data(), d_out, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost);
        const auto m = compute_metrics(gpu_embd0.data(), all_embd_cpu.data(), H);
        std::cout << "\n[CHECK 0] GPU Token Embedding Dequant (" << vortex::moe::moe_quant_type_name(index.token_embd.quant_type) << ")\n";
        all_passed &= print_check("token_embd[0] GPU vs CPU FP32", m, 0.9999);
        cudaFree(d_raw);
        cudaFree(d_out);
    }

    float* d_hidden = nullptr;
    cudaMalloc(&d_hidden, static_cast<size_t>(kTestMaxBatch) * H * sizeof(float));

    // ========================================================================
    // PHASE A: PREFILL B = 18 (past_len = 0 -> Tensor Core cublasGemmEx Path)
    // ========================================================================
    constexpr int kPrefillB = 18;
    std::cout << "\n[PHASE A] Prefill B=" << kPrefillB << ", past_len=0 (Tensor Core Path, >= 16)\n";

    std::vector<float> h_hidden_a(all_embd_cpu.begin(), all_embd_cpu.begin() + kPrefillB * H);
    cudaMemcpy(d_hidden, h_hidden_a.data(), h_hidden_a.size() * sizeof(float), cudaMemcpyHostToDevice);

    vortex::moe::kernels::Qwen3RouterOutputView router_a{};
    if (!kernels.forward_attention_and_router(
            layer0.view, layer0.view.d_attn_base, d_hidden, gpu_kv, 0, 0, kPrefillB, router_a, stream, nullptr)) {
        std::cerr << "[FAIL] Phase A forward_attention_and_router that bai.\n";
        return 7;
    }
    cudaStreamSynchronize(stream);

    // Tai ket qua trung gian tu GPU (truoc khi goi expert ghi de aliased pool)
    std::vector<float>   gpu_q_a(kPrefillB * Q_dim), gpu_k_a(kPrefillB * KV_d), gpu_attn_a(kPrefillB * Q_dim);
    std::vector<float>   gpu_hid_post_attn_a(kPrefillB * H), gpu_ffn_norm_a(kPrefillB * H);
    std::vector<float>   gpu_rlogits_a(kPrefillB * n_exp), gpu_topw_a(kPrefillB * top_k);
    std::vector<int32_t> gpu_topids_a(kPrefillB * top_k);

    cudaMemcpy(gpu_q_a.data(),            kernels.d_q_buf(),             gpu_q_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_k_a.data(),            kernels.d_k_buf(),             gpu_k_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_attn_a.data(),         kernels.d_attn_out_buf(),      gpu_attn_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_hid_post_attn_a.data(),d_hidden,                      gpu_hid_post_attn_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_ffn_norm_a.data(),     kernels.d_norm_buf(),          gpu_ffn_norm_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_rlogits_a.data(),      router_a.d_logits,             gpu_rlogits_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_topids_a.data(),       router_a.d_topk_ids,           gpu_topids_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_topw_a.data(),         router_a.d_topk_weights,       gpu_topw_a.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Chay Golden CPU FP32 cho Phase A
    std::vector<float> cpu_norm_a(kPrefillB * H);
    std::vector<float> cpu_q_a(kPrefillB * Q_dim), cpu_k_a(kPrefillB * KV_d), cpu_v_a(kPrefillB * KV_d);
    std::vector<float> cpu_attn_a(kPrefillB * Q_dim);
    std::vector<float> cpu_hid_a = h_hidden_a;

    cpu_rmsnorm(cpu_hid_a.data(), layer0.h_attn_norm.data(), cpu_norm_a.data(), kPrefillB, H, cfg.rms_eps);
    cpu_matmul_quant(L0.attn_q.quant_type, layer0.h_wq.data(), cpu_norm_a.data(), cpu_q_a.data(), Q_dim, H, kPrefillB, false);
    cpu_matmul_quant(L0.attn_k.quant_type, layer0.h_wk.data(), cpu_norm_a.data(), cpu_k_a.data(), KV_d,  H, kPrefillB, false);
    cpu_matmul_quant(L0.attn_v.quant_type, layer0.h_wv.data(), cpu_norm_a.data(), cpu_v_a.data(), KV_d,  H, kPrefillB, false);

    cpu_per_head_qknorm_and_neox_rope(cpu_q_a.data(), layer0.h_q_norm.data(), kPrefillB, n_q,  hd, 0, nullptr, cfg.rms_eps, cfg.rope_theta);
    cpu_per_head_qknorm_and_neox_rope(cpu_k_a.data(), layer0.h_k_norm.data(), kPrefillB, n_kv, hd, 0, nullptr, cfg.rms_eps, cfg.rope_theta);
    cpu_kv.write(0, kPrefillB, cpu_k_a.data(), cpu_v_a.data());

    all_passed &= print_check("Check 1A: Q after QK-Norm + NeoX RoPE", compute_metrics(gpu_q_a.data(), cpu_q_a.data(), cpu_q_a.size()), 0.9995);
    all_passed &= print_check("Check 1A: K after QK-Norm + NeoX RoPE", compute_metrics(gpu_k_a.data(), cpu_k_a.data(), cpu_k_a.size()), 0.9995);

    cpu_gqa_attention(cpu_q_a.data(), cpu_kv, cpu_attn_a.data(), 0, kPrefillB, n_q, n_kv, hd, nullptr);
    cpu_matmul_quant(L0.attn_o.quant_type, layer0.h_wo.data(), cpu_attn_a.data(), cpu_hid_a.data(), H, Q_dim, kPrefillB, true);

    all_passed &= print_check("Check 2A: GQA-16 Attention Out (FP8 KV)", compute_metrics(gpu_attn_a.data(), cpu_attn_a.data(), cpu_attn_a.size()), 0.9990);
    all_passed &= print_check("Check 2A: Post-Attn Hidden (+ Wo Res)",   compute_metrics(gpu_hid_post_attn_a.data(), cpu_hid_a.data(), cpu_hid_a.size()), 0.9990);

    // Check 3A: Isolated Router (tren cung gpu_ffn_norm_a) & End-to-End Router
    std::vector<float>   cpu_ffn_norm_a(kPrefillB * H);
    std::vector<float>   cpu_rlogits_iso(kPrefillB * n_exp), cpu_topw_iso(kPrefillB * top_k);
    std::vector<int32_t> cpu_topids_iso(kPrefillB * top_k);
    cpu_router_topk(layer0.h_router_w.data(), gpu_ffn_norm_a.data(), cpu_rlogits_iso.data(),
                    cpu_topids_iso.data(), cpu_topw_iso.data(), kPrefillB, H, n_exp, top_k, cfg.norm_topk_prob);

    int    iso_id_match = 0;
    double iso_max_werr = 0.0;
    for (int i = 0; i < kPrefillB * top_k; ++i) {
        if (gpu_topids_a[i] == cpu_topids_iso[i]) ++iso_id_match;
        iso_max_werr = std::max(iso_max_werr, std::abs(static_cast<double>(gpu_topw_a[i] - cpu_topw_iso[i])));
    }
    const bool router_a_ok = (iso_id_match == kPrefillB * top_k) && (iso_max_werr < 1e-5);
    all_passed &= router_a_ok;
    std::cout << "  [" << (router_a_ok ? "PASS" : "FAIL") << "] Check 3A: Router Top-8 (B=18 Isolated)    "
              << " | IDs=" << iso_id_match << "/" << (kPrefillB * top_k)
              << " | MaxWeightErr=" << std::scientific << std::setprecision(3) << iso_max_werr
              << " | LogitCos=" << std::fixed << std::setprecision(6)
              << compute_metrics(gpu_rlogits_a.data(), cpu_rlogits_iso.data(), cpu_rlogits_iso.size()).cosine << "\n";

    // Check 4A: Grouped MoE (test ca nhanh M_e < 16 __dp4a va nhanh M_e = 18 Tensor Core)
    {
        // Gom nhom token theo expert (lay top-3 experts xuat hien nhieu nhat de kiem tra nhanh,
        // dong thoi ep expert #0 chay voi toan bo 18 tokens de kiem chung nhanh Tensor Core >= 16!)
        std::unordered_map<int32_t, std::vector<int32_t>> exp_toks;
        std::unordered_map<int32_t, std::vector<float>>   exp_ws;
        for (int b = 0; b < kPrefillB; ++b) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t eid = gpu_topids_a[b * top_k + k];
                exp_toks[eid].push_back(b);
                exp_ws[eid].push_back(gpu_topw_a[b * top_k + k]);
            }
        }

        // Chon 1 expert duoc route nhieu nhat de test ca:
        //   (1) M_e thuc te (neu < 16 -> nhanh __dp4a grouped)
        //   (2) M_e = 18 (tat ca 18 tokens -> bat buoc nhanh Tensor Core cublasGemmEx!)
        int32_t hottest_eid = gpu_topids_a[0];
        size_t  hottest_cnt = 0ULL;
        for (const auto& kvp : exp_toks) {
            if (kvp.second.size() > hottest_cnt) {
                hottest_cnt = kvp.second.size();
                hottest_eid = kvp.first;
            }
        }

        // Doc expert that tu dia qua MoeNvmeStreamer -> Pinned Bounce -> VRAM Ring
        vortex::moe::ExpertBounceLayout bl{};
        uint8_t* bptr = bounce_pool.slot_ptr(0U);
        const uint64_t req = streamer.submit_expert_async(
            vortex::moe::ExpertKey{0U, static_cast<uint16_t>(hottest_eid)}, bptr, bounce_pool.slot_bytes(), bl
        );
        uint64_t done_req = 0ULL;
        vortex::moe::ExpertKey done_key{};
        if (req == 0ULL || !streamer.poll_completed(done_req, done_key, 10000U)) {
            std::cerr << "[FAIL] Doc expert L0 E" << hottest_eid << " tu NVMe that bai.\n";
            return 8;
        }
        const uint32_t vslot = vram_ring.acquire_slot_for_h2d(stream, nullptr);
        vram_ring.enqueue_nvme_bounce_h2d(vslot, bptr, bl, l0_packed_layout, stream);
        vortex::moe::VramExpertSliceView sv{};
        vram_ring.wait_h2d_on_compute(vslot, stream, sv);

        int32_t* d_tidx = nullptr;
        float*   d_tw   = nullptr;
        cudaMalloc(&d_tidx, kPrefillB * sizeof(int32_t));
        cudaMalloc(&d_tw,   kPrefillB * sizeof(float));

        // 4A-1: Nhanh Grouped Small Batch (__dp4a, M_e = 5 tokens)
        const std::vector<int32_t> small_tidx = {0, 3, 7, 11, 17};
        const std::vector<float>   small_tw   = {0.25f, 0.18f, 0.31f, 0.12f, 0.40f};
        cudaMemcpy(d_hidden, gpu_hid_post_attn_a.data(), gpu_hid_post_attn_a.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tidx, small_tidx.data(), small_tidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tw,   small_tw.data(),   small_tw.size()   * sizeof(float),   cudaMemcpyHostToDevice);

        kernels.forward_expert_grouped(
            sv, L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
            d_tidx, d_tw, static_cast<int>(small_tidx.size()), d_hidden, stream
        );
        cudaStreamSynchronize(stream);

        std::vector<float> gpu_out_small(kPrefillB * H);
        cudaMemcpy(gpu_out_small.data(), d_hidden, gpu_out_small.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> cpu_out_small = gpu_hid_post_attn_a;
        cpu_expert_swiglu_accumulate(
            L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
            bptr + bl.off_gate, bptr + bl.off_up, bptr + bl.off_down,
            gpu_ffn_norm_a.data(), small_tidx, small_tw, H, I_moe, cpu_out_small.data()
        );
        all_passed &= print_check("Check 4A: Grouped Expert M=5 (__dp4a)",
                                  compute_metrics(gpu_out_small.data(), cpu_out_small.data(), cpu_out_small.size()), 0.9990);

        // 4A-2: Nhanh Grouped Large Batch (Tensor Core >= 16, M_e = 18 tokens)
        std::vector<int32_t> tc_tidx(kPrefillB);
        std::iota(tc_tidx.begin(), tc_tidx.end(), 0);
        std::vector<float> tc_tw(kPrefillB);
        for (int i = 0; i < kPrefillB; ++i) tc_tw[i] = 0.15f + 0.02f * static_cast<float>(i % 5);

        cudaMemcpy(d_hidden, gpu_hid_post_attn_a.data(), gpu_hid_post_attn_a.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tidx, tc_tidx.data(), tc_tidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tw,   tc_tw.data(),   tc_tw.size()   * sizeof(float),   cudaMemcpyHostToDevice);

        kernels.forward_expert_grouped(
            sv, L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
            d_tidx, d_tw, kPrefillB, d_hidden, stream
        );
        vram_ring.mark_compute_done(vslot, stream);
        cudaStreamSynchronize(stream);

        std::vector<float> gpu_out_tc(kPrefillB * H);
        cudaMemcpy(gpu_out_tc.data(), d_hidden, gpu_out_tc.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> cpu_out_tc = gpu_hid_post_attn_a;
        cpu_expert_swiglu_accumulate(
            L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
            bptr + bl.off_gate, bptr + bl.off_up, bptr + bl.off_down,
            gpu_ffn_norm_a.data(), tc_tidx, tc_tw, H, I_moe, cpu_out_tc.data()
        );
        all_passed &= print_check("Check 4A: Grouped Expert M=18 (TensorCore)",
                                  compute_metrics(gpu_out_tc.data(), cpu_out_tc.data(), cpu_out_tc.size()), 0.9990);

        cudaFree(d_tidx);
        cudaFree(d_tw);
    }

    // ========================================================================
    // PHASE B: DECODE B = 1, past_len = 18 (__dp4a Path + Full Top-8 Real Experts)
    // ========================================================================
    constexpr int kDecodePast = kPrefillB;
    std::cout << "\n[PHASE B] Decode B=1, past_len=" << kDecodePast << " (__dp4a Path + Full Top-8 Real Experts)\n";

    std::vector<float> h_hidden_b(all_embd_cpu.begin() + kDecodePast * H, all_embd_cpu.begin() + (kDecodePast + 1) * H);
    cudaMemcpy(d_hidden, h_hidden_b.data(), H * sizeof(float), cudaMemcpyHostToDevice);

    vortex::moe::kernels::Qwen3RouterOutputView router_b{};
    if (!kernels.forward_attention_and_router(
            layer0.view, layer0.view.d_attn_base, d_hidden, gpu_kv, 0, kDecodePast, 1, router_b, stream, nullptr)) {
        std::cerr << "[FAIL] Phase B forward_attention_and_router that bai.\n";
        return 9;
    }
    cudaStreamSynchronize(stream);

    std::vector<float>   gpu_q_b(Q_dim), gpu_k_b(KV_d), gpu_attn_b(Q_dim), gpu_hid_post_attn_b(H), gpu_ffn_norm_b(H);
    std::vector<float>   gpu_rlogits_b(n_exp), gpu_topw_b(top_k);
    std::vector<int32_t> gpu_topids_b(top_k);

    cudaMemcpy(gpu_q_b.data(),             kernels.d_q_buf(),        Q_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_k_b.data(),             kernels.d_k_buf(),        KV_d  * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_attn_b.data(),          kernels.d_attn_out_buf(), Q_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_hid_post_attn_b.data(), d_hidden,                 H     * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_ffn_norm_b.data(),      kernels.d_norm_buf(),     H     * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_rlogits_b.data(),       router_b.d_logits,        n_exp * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_topids_b.data(),        router_b.d_topk_ids,      top_k * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_topw_b.data(),          router_b.d_topk_weights,  top_k * sizeof(float), cudaMemcpyDeviceToHost);

    // Golden CPU FP32 cho Phase B (past_len = 18)
    std::vector<float> cpu_norm_b(H), cpu_q_b(Q_dim), cpu_k_b(KV_d), cpu_v_b(KV_d), cpu_attn_b(Q_dim);
    std::vector<float> cpu_hid_b = h_hidden_b;

    cpu_rmsnorm(cpu_hid_b.data(), layer0.h_attn_norm.data(), cpu_norm_b.data(), 1, H, cfg.rms_eps);
    cpu_matmul_quant(L0.attn_q.quant_type, layer0.h_wq.data(), cpu_norm_b.data(), cpu_q_b.data(), Q_dim, H, 1, false);
    cpu_matmul_quant(L0.attn_k.quant_type, layer0.h_wk.data(), cpu_norm_b.data(), cpu_k_b.data(), KV_d,  H, 1, false);
    cpu_matmul_quant(L0.attn_v.quant_type, layer0.h_wv.data(), cpu_norm_b.data(), cpu_v_b.data(), KV_d,  H, 1, false);

    cpu_per_head_qknorm_and_neox_rope(cpu_q_b.data(), layer0.h_q_norm.data(), 1, n_q,  hd, kDecodePast, nullptr, cfg.rms_eps, cfg.rope_theta);
    cpu_per_head_qknorm_and_neox_rope(cpu_k_b.data(), layer0.h_k_norm.data(), 1, n_kv, hd, kDecodePast, nullptr, cfg.rms_eps, cfg.rope_theta);
    cpu_kv.write(kDecodePast, 1, cpu_k_b.data(), cpu_v_b.data());

    all_passed &= print_check("Check 1B: Decode Q (pos=18 QK-Norm+RoPE)", compute_metrics(gpu_q_b.data(), cpu_q_b.data(), Q_dim), 0.9995);
    all_passed &= print_check("Check 1B: Decode K (pos=18 QK-Norm+RoPE)", compute_metrics(gpu_k_b.data(), cpu_k_b.data(), KV_d),  0.9995);

    cpu_gqa_attention(cpu_q_b.data(), cpu_kv, cpu_attn_b.data(), kDecodePast, 1, n_q, n_kv, hd, nullptr);
    cpu_matmul_quant(L0.attn_o.quant_type, layer0.h_wo.data(), cpu_attn_b.data(), cpu_hid_b.data(), H, Q_dim, 1, true);

    all_passed &= print_check("Check 2B: Decode GQA-16 Attn (0..18)",  compute_metrics(gpu_attn_b.data(), cpu_attn_b.data(), Q_dim), 0.9990);
    all_passed &= print_check("Check 2B: Decode Post-Attn (+ Wo Res)", compute_metrics(gpu_hid_post_attn_b.data(), cpu_hid_b.data(), H), 0.9990);

    // Check 3B: Router Top-8 cho Decode B=1 (ca Isolated va End-to-End)
    std::vector<float>   cpu_ffn_norm_b(H);
    std::vector<float>   cpu_rlogits_b_iso(n_exp), cpu_topw_b_iso(top_k);
    std::vector<int32_t> cpu_topids_b_iso(top_k);
    cpu_router_topk(layer0.h_router_w.data(), gpu_ffn_norm_b.data(), cpu_rlogits_b_iso.data(),
                    cpu_topids_b_iso.data(), cpu_topw_b_iso.data(), 1, H, n_exp, top_k, cfg.norm_topk_prob);

    cpu_rmsnorm(cpu_hid_b.data(), layer0.h_ffn_norm.data(), cpu_ffn_norm_b.data(), 1, H, cfg.rms_eps);
    std::vector<float>   cpu_rlogits_b_e2e(n_exp), cpu_topw_b_e2e(top_k);
    std::vector<int32_t> cpu_topids_b_e2e(top_k);
    cpu_router_topk(layer0.h_router_w.data(), cpu_ffn_norm_b.data(), cpu_rlogits_b_e2e.data(),
                    cpu_topids_b_e2e.data(), cpu_topw_b_e2e.data(), 1, H, n_exp, top_k, cfg.norm_topk_prob);

    int    b_iso_match = 0, b_e2e_match = 0;
    double b_iso_werr  = 0.0;
    float  w_sum       = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        if (gpu_topids_b[k] == cpu_topids_b_iso[k]) ++b_iso_match;
        if (std::find(cpu_topids_b_e2e.begin(), cpu_topids_b_e2e.end(), gpu_topids_b[k]) != cpu_topids_b_e2e.end()) {
            ++b_e2e_match;
        }
        b_iso_werr = std::max(b_iso_werr, std::abs(static_cast<double>(gpu_topw_b[k] - cpu_topw_b_iso[k])));
        w_sum += gpu_topw_b[k];
    }
    const bool router_b_ok = (b_iso_match == top_k) && (b_iso_werr < 1e-5) && (std::abs(w_sum - 1.0f) < 1e-5f);
    all_passed &= router_b_ok;
    std::cout << "  [" << (router_b_ok ? "PASS" : "FAIL") << "] Check 3B: Decode Router Top-8             "
              << " | IsoIDs=" << b_iso_match << "/8 | E2E_IDs=" << b_e2e_match << "/8"
              << " | MaxWErr=" << std::scientific << std::setprecision(2) << b_iso_werr
              << " | SumW=" << std::fixed << std::setprecision(6) << w_sum << "\n";
    std::cout << "         Selected L0 Experts: ";
    for (int k = 0; k < top_k; ++k) {
        std::cout << "E" << gpu_topids_b[k] << "(" << std::setprecision(3) << gpu_topw_b[k] << ")"
                  << (k + 1 < top_k ? ", " : "\n");
    }

    // Check 4B: Nap THAT ca 8 experts duoc chon cua Layer 0 tu NVMe -> VRAM Ring -> forward_expert_decode1
    {
        std::array<vortex::moe::ExpertBounceLayout, 8> blayouts{};
        std::unordered_map<uint64_t, int> req_to_k;
        for (int k = 0; k < top_k; ++k) {
            const uint64_t req = streamer.submit_expert_async(
                vortex::moe::ExpertKey{0U, static_cast<uint16_t>(gpu_topids_b[k])},
                bounce_pool.slot_ptr(static_cast<uint32_t>(k)),
                bounce_pool.slot_bytes(),
                blayouts[k]
            );
            if (req == 0ULL) {
                std::cerr << "[FAIL] submit_expert_async L0 E" << gpu_topids_b[k] << " that bai.\n";
                return 10;
            }
            req_to_k[req] = k;
        }

        std::vector<float> cpu_moe_iso_out = gpu_hid_post_attn_b;
        std::vector<float> cpu_moe_e2e_out = cpu_hid_b;

        while (!req_to_k.empty()) {
            uint64_t done_req = 0ULL;
            vortex::moe::ExpertKey done_key{};
            if (!streamer.poll_completed(done_req, done_key, 10000U)) {
                std::cerr << "[FAIL] poll_completed L0 Top-8 that bai.\n";
                return 10;
            }
            const int k = req_to_k[done_req];
            req_to_k.erase(done_req);

            const uint8_t* bptr  = bounce_pool.slot_ptr(static_cast<uint32_t>(k));
            const uint32_t vslot = vram_ring.acquire_slot_for_h2d(stream, nullptr);
            vram_ring.enqueue_nvme_bounce_h2d(vslot, bptr, blayouts[k], l0_packed_layout, stream);

            vortex::moe::VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vslot, stream, sv);
            if (!kernels.forward_expert_decode1(
                    sv,
                    L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
                    gpu_topw_b[k], d_hidden, stream)) {
                std::cerr << "[FAIL] forward_expert_decode1 that bai.\n";
                return 11;
            }
            vram_ring.mark_compute_done(vslot, stream);

            // Doi chieu tren CPU FP32 cho chinh expert k vua doc
            cpu_expert_swiglu_accumulate(
                L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
                bptr + blayouts[k].off_gate, bptr + blayouts[k].off_up, bptr + blayouts[k].off_down,
                gpu_ffn_norm_b.data(), {0}, {gpu_topw_b[k]}, H, I_moe, cpu_moe_iso_out.data()
            );
            cpu_expert_swiglu_accumulate(
                L0.ffn_gate_exps.quant_type, L0.ffn_up_exps.quant_type, L0.ffn_down_exps.quant_type,
                bptr + blayouts[k].off_gate, bptr + blayouts[k].off_up, bptr + blayouts[k].off_down,
                cpu_ffn_norm_b.data(), {0}, {gpu_topw_b[k]}, H, I_moe, cpu_moe_e2e_out.data()
            );
        }
        cudaStreamSynchronize(stream);

        std::vector<float> gpu_final_l0(H);
        cudaMemcpy(gpu_final_l0.data(), d_hidden, H * sizeof(float), cudaMemcpyDeviceToHost);

        all_passed &= print_check("Check 4B: Top-8 MoE Decode1 (vs Iso CPU)", compute_metrics(gpu_final_l0.data(), cpu_moe_iso_out.data(), H), 0.9990);
        all_passed &= print_check("Check 4B: Full Layer 0 E2E (vs FP32 CPU)", compute_metrics(gpu_final_l0.data(), cpu_moe_e2e_out.data(), H), 0.9990);
    }

    // ========================================================================
    // PHASE C: CHECK 5 — 256-bit Speculative Tree Mask (6-node branching tree, past_len = 19)
    // ========================================================================
    constexpr int kTreePast = kDecodePast + 1;
    constexpr int kTreeB    = 6;
    std::cout << "\n[PHASE C] Check 5: 256-bit Speculative Tree Mask (B=6 branching, past_len=" << kTreePast << ")\n";

    // Cay phan nhanh:
    //   0 (root, depth=0)
    //   ├── 1 (depth=1) ── 3 (depth=2)
    //   └── 2 (depth=1) ── 4 (depth=2) ── 5 (depth=3)
    const std::array<int32_t, kTreeB> h_pos_ids = {
        kTreePast + 0, kTreePast + 1, kTreePast + 1, kTreePast + 2, kTreePast + 2, kTreePast + 3
    };
    std::array<uint64_t, kTreeB * vortex::moe::kernels::kMoeTreeMaskWords> h_tree_mask{};
    auto set_vis = [&](int q_node, std::initializer_list<int> ancestors) {
        for (int anc : ancestors) {
            h_tree_mask[q_node * vortex::moe::kernels::kMoeTreeMaskWords + (anc >> 6)] |= (1ULL << (anc & 63));
        }
    };
    set_vis(0, {0});
    set_vis(1, {0, 1});
    set_vis(2, {0, 2});
    set_vis(3, {0, 1, 3});
    set_vis(4, {0, 2, 4});
    set_vis(5, {0, 2, 4, 5});

    int32_t*  d_pos_ids   = nullptr;
    uint64_t* d_tree_mask = nullptr;
    cudaMalloc(&d_pos_ids,   h_pos_ids.size()   * sizeof(int32_t));
    cudaMalloc(&d_tree_mask, h_tree_mask.size() * sizeof(uint64_t));
    cudaMemcpy(d_pos_ids,   h_pos_ids.data(),   h_pos_ids.size()   * sizeof(int32_t),  cudaMemcpyHostToDevice);
    cudaMemcpy(d_tree_mask, h_tree_mask.data(), h_tree_mask.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);

    vortex::moe::kernels::Qwen3TreeAttentionMeta tree_meta{d_pos_ids, d_tree_mask};

    std::vector<float> h_hidden_c(all_embd_cpu.begin() + kTreePast * H, all_embd_cpu.begin() + (kTreePast + kTreeB) * H);
    cudaMemcpy(d_hidden, h_hidden_c.data(), h_hidden_c.size() * sizeof(float), cudaMemcpyHostToDevice);

    vortex::moe::kernels::Qwen3RouterOutputView router_c{};
    if (!kernels.forward_attention_and_router(
            layer0.view, layer0.view.d_attn_base, d_hidden, gpu_kv, 0, kTreePast, kTreeB, router_c, stream, &tree_meta)) {
        std::cerr << "[FAIL] Phase C Tree Attention that bai.\n";
        return 12;
    }
    cudaStreamSynchronize(stream);

    std::vector<float> gpu_q_c(kTreeB * Q_dim), gpu_attn_c(kTreeB * Q_dim), gpu_hid_c(kTreeB * H);
    cudaMemcpy(gpu_q_c.data(),    kernels.d_q_buf(),        gpu_q_c.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_attn_c.data(), kernels.d_attn_out_buf(), gpu_attn_c.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_hid_c.data(),  d_hidden,                 gpu_hid_c.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> cpu_norm_c(kTreeB * H), cpu_q_c(kTreeB * Q_dim), cpu_k_c(kTreeB * KV_d), cpu_v_c(kTreeB * KV_d);
    std::vector<float> cpu_attn_c(kTreeB * Q_dim);
    std::vector<float> cpu_hid_c = h_hidden_c;

    cpu_rmsnorm(cpu_hid_c.data(), layer0.h_attn_norm.data(), cpu_norm_c.data(), kTreeB, H, cfg.rms_eps);
    cpu_matmul_quant(L0.attn_q.quant_type, layer0.h_wq.data(), cpu_norm_c.data(), cpu_q_c.data(), Q_dim, H, kTreeB, false);
    cpu_matmul_quant(L0.attn_k.quant_type, layer0.h_wk.data(), cpu_norm_c.data(), cpu_k_c.data(), KV_d,  H, kTreeB, false);
    cpu_matmul_quant(L0.attn_v.quant_type, layer0.h_wv.data(), cpu_norm_c.data(), cpu_v_c.data(), KV_d,  H, kTreeB, false);

    cpu_per_head_qknorm_and_neox_rope(cpu_q_c.data(), layer0.h_q_norm.data(), kTreeB, n_q,  hd, kTreePast, h_pos_ids.data(), cfg.rms_eps, cfg.rope_theta);
    cpu_per_head_qknorm_and_neox_rope(cpu_k_c.data(), layer0.h_k_norm.data(), kTreeB, n_kv, hd, kTreePast, h_pos_ids.data(), cfg.rms_eps, cfg.rope_theta);
    cpu_kv.write(kTreePast, kTreeB, cpu_k_c.data(), cpu_v_c.data());
    cpu_gqa_attention(cpu_q_c.data(), cpu_kv, cpu_attn_c.data(), kTreePast, kTreeB, n_q, n_kv, hd, h_tree_mask.data());
    cpu_matmul_quant(L0.attn_o.quant_type, layer0.h_wo.data(), cpu_attn_c.data(), cpu_hid_c.data(), H, Q_dim, kTreeB, true);

    all_passed &= print_check("Check 5: Tree Q (custom pos_ids RoPE)",  compute_metrics(gpu_q_c.data(),    cpu_q_c.data(),    cpu_q_c.size()),    0.9995);
    all_passed &= print_check("Check 5: Tree GQA-16 Attn (256-bit Mask)", compute_metrics(gpu_attn_c.data(), cpu_attn_c.data(), cpu_attn_c.size()), 0.9990);
    all_passed &= print_check("Check 5: Tree Post-Attn (+ Wo Residual)",  compute_metrics(gpu_hid_c.data(),  cpu_hid_c.data(),  cpu_hid_c.size()),  0.9990);

    // Kiem tra compact_qwen3_fp8_kv_cache cho nhanh duoc chap nhan {0, 2, 4, 5}
    {
        const std::array<int32_t, 4> accepted = {0, 2, 4, 5};
        const size_t stride = static_cast<size_t>(n_kv) * hd;

        std::vector<uint8_t> k_before(kTreeB * stride), k_after(4 * stride);
        std::vector<uint16_t> ks_before(kTreeB * n_kv), ks_after(4 * n_kv);
        cudaMemcpy(k_before.data(),  gpu_kv.k_cache  + kTreePast * stride, k_before.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(ks_before.data(), gpu_kv.k_scales + kTreePast * n_kv,   ks_before.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

        int32_t* d_acc = nullptr;
        cudaMalloc(&d_acc, accepted.size() * sizeof(int32_t));
        cudaMemcpy(d_acc, accepted.data(), accepted.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        vortex::moe::kernels::compact_qwen3_fp8_kv_cache(gpu_kv, kTreePast, d_acc, 4, stream);
        cudaStreamSynchronize(stream);

        cudaMemcpy(k_after.data(),  gpu_kv.k_cache  + kTreePast * stride, k_after.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(ks_after.data(), gpu_kv.k_scales + kTreePast * n_kv,   ks_after.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

        bool compact_ok = true;
        for (int i = 0; i < 4; ++i) {
            const int src = accepted[i];
            if (std::memcmp(k_after.data() + i * stride, k_before.data() + src * stride, stride) != 0 ||
                std::memcmp(ks_after.data() + i * n_kv,  ks_before.data() + src * n_kv,  n_kv * sizeof(uint16_t)) != 0) {
                compact_ok = false;
            }
        }
        all_passed &= compact_ok;
        std::cout << "  [" << (compact_ok ? "PASS" : "FAIL")
                  << "] Check 5: compact_qwen3_fp8_kv_cache {0,2,4,5} exact byte match\n";
        cudaFree(d_acc);
    }

    const cudaError_t final_cuda_err = cudaGetLastError();
    std::cout << "\n[CUDA Status] " << cudaGetErrorString(final_cuda_err) << "\n";

    cudaFree(d_pos_ids);
    cudaFree(d_tree_mask);
    cudaFree(d_hidden);
    cudaFree(gpu_kv.k_cache);
    cudaFree(gpu_kv.v_cache);
    cudaFree(gpu_kv.k_scales);
    cudaFree(gpu_kv.v_scales);
    cudaStreamDestroy(stream);
    vram_ring.free_all();
    bounce_pool.free_all();
    kernels.free_workspace();
    streamer.close();

    if (!all_passed || final_cuda_err != cudaSuccess) {
        std::cerr << "\n[FAIL] Co it nhat 1 kiem dinh Ch3 khong dat nguong!\n";
        return 20;
    }

    std::cout << "\n[DONE] Ch3 Qwen3-MoE Kernels vuot qua 100% kiem dinh toan hoc tren Layer 0 that!\n";
    return 0;
}
