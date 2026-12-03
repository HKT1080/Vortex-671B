#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "io/deepseek_nvme_streamer.hpp"
#include "kernels/deepseek_v3_kernels.hpp"
#include "kernels/gguf_iq_grids.cuh"
#include "memory/deepseek_hot_weights.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace vortex::deepseek;
using namespace vortex::deepseek::kernels;
using namespace vortex::moe;

constexpr float kPiF      = 3.14159265358979323846f;
constexpr float kIq1Delta = 0.125f;

// ============================================================================
// IEEE-754 FP16 / BF16 / Unaligned LE Host Helpers
// ============================================================================

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8U)
         | (static_cast<uint32_t>(p[2]) << 16U)
         | (static_cast<uint32_t>(p[3]) << 24U);
}

inline float host_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
    const uint32_t exp  = (h >> 10U) & 0x1FU;
    uint32_t       mant = h & 0x03FFU;
    uint32_t       bits = 0U;

    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            int32_t e = 127 - 15 + 1;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --e;
            }
            mant &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(e) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t host_fp32_to_fp16_bits(float f) noexcept {
    uint32_t x = 0U;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16U) & 0x8000U;
    int32_t        exp  = static_cast<int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFU;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half  = (1U << (shift - 1U)) - 1U + ((mant >> shift) & 1U);
        return static_cast<uint16_t>(sign | ((mant + half) >> shift));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0U) {
            return static_cast<uint16_t>(sign | 0x7E00U | (mant >> 13U));
        }
        return static_cast<uint16_t>(sign | 0x7C00U);
    }

    const uint32_t round_bias = 0x00000FFFU + ((mant >> 13U) & 1U);
    mant += round_bias;
    if (mant & 0x00800000U) {
        mant = 0U;
        ++exp;
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U));
}

inline float host_read_f16_le(const uint8_t* p) noexcept {
    return host_fp16_to_fp32(read_u16_le(p));
}

inline float host_read_bf16_le(const uint8_t* p) noexcept {
    const uint32_t bits = static_cast<uint32_t>(read_u16_le(p)) << 16U;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void host_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63U;
        m = q[j + 4] & 63U;
    } else {
        d = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U);
        m = (q[j + 4] >> 4U)   | ((q[j]     >> 6U) << 4U);
    }
}

// ============================================================================
// Golden CPU FP32 Dequantizer (100% ggml-quants.c, ho tro du 19 kieu quant)
// ============================================================================

bool cpu_dequant_row(
    uint8_t        qtype,
    const uint8_t* row_src,
    int            cols,
    float*         dst
) {
    const auto& grids = vortex::kernels::get_iq_grids_host();
    const size_t blk_bytes = static_cast<size_t>(moe_quant_block_bytes(qtype));

    switch (qtype) {
        case kQuantF32:
            std::memcpy(dst, row_src, static_cast<size_t>(cols) * sizeof(float));
            return true;
        case kQuantF16:
            for (int i = 0; i < cols; ++i) {
                dst[i] = host_read_f16_le(row_src + static_cast<size_t>(i) * 2ULL);
            }
            return true;
        case kQuantBF16:
            for (int i = 0; i < cols; ++i) {
                dst[i] = host_read_bf16_le(row_src + static_cast<size_t>(i) * 2ULL);
            }
            return true;
        case kQuantQ4_0: {
            const int nb = cols / 32;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qb = blk[2 + j];
                    y[j]      = d * static_cast<float>(static_cast<int>(qb & 0x0FU) - 8);
                    y[j + 16] = d * static_cast<float>(static_cast<int>(qb >> 4U) - 8);
                }
            }
            return true;
        }
        case kQuantIQ4_NL: {
            const int nb = cols / 32;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qb = blk[2 + j];
                    y[j]      = d * static_cast<float>(grids.kvalues_iq4nl[qb & 0x0FU]);
                    y[j + 16] = d * static_cast<float>(grids.kvalues_iq4nl[qb >> 4U]);
                }
            }
            return true;
        }
        case kQuantQ8_0: {
            const int nb = cols / 32;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 32;
                for (int j = 0; j < 32; ++j) {
                    y[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
                }
            }
            return true;
        }
        case kQuantIQ1_M: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const uint16_t sc0 = read_u16_le(blk + 48);
                const uint16_t sc1 = read_u16_le(blk + 50);
                const uint16_t sc2 = read_u16_le(blk + 52);
                const uint16_t sc3 = read_u16_le(blk + 54);
                const uint16_t d_u16 = static_cast<uint16_t>(
                    (sc0 >> 12U) | ((sc1 >> 8U) & 0x00F0U) | ((sc2 >> 4U) & 0x0F00U) | (sc3 & 0xF000U)
                );
                const float d = host_fp16_to_fp32(d_u16);
                float*      y = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      sub16   = lane >> 1;
                    const uint16_t sc_word = read_u16_le(blk + 48 + (sub16 >> 2) * 2);
                    const uint32_t qsc     = (sc_word >> (3 * (sub16 & 3))) & 0x7U;
                    const float    dl      = d * static_cast<float>(2U * qsc + 1U);
                    const uint8_t  qs_b    = blk[lane];
                    const uint8_t  qh_b    = blk[32 + sub16];
                    uint32_t       idx     = 0U;
                    float          delta   = kIq1Delta;
                    if ((lane & 1) == 0) {
                        idx   = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x07U) << 8U);
                        delta = (qh_b & 0x08U) ? -kIq1Delta : kIq1Delta;
                    } else {
                        idx   = static_cast<uint32_t>(qs_b) | ((static_cast<uint32_t>(qh_b) & 0x70U) << 4U);
                        delta = (qh_b & 0x80U) ? -kIq1Delta : kIq1Delta;
                    }
                    const uint64_t g64 = grids.iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
                        y[lane * 8 + j] = dl * (static_cast<float>(gv) + delta);
                    }
                }
            }
            return true;
        }
        case kQuantIQ1_S: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      b32   = lane >> 2;
                    const int      l     = lane & 3;
                    const uint16_t h     = read_u16_le(blk + 34 + b32 * 2);
                    const float    dl    = d * static_cast<float>(2U * ((h >> 12U) & 7U) + 1U);
                    const float    delta = (h & 0x8000U) ? -kIq1Delta : kIq1Delta;
                    const uint32_t idx   = static_cast<uint32_t>(blk[2 + lane])
                                         | ((static_cast<uint32_t>((h >> (3 * l)) & 7U)) << 8U);
                    const uint64_t g64   = grids.iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFULL);
                        y[lane * 8 + j] = dl * (static_cast<float>(gv) + delta);
                    }
                }
            }
            return true;
        }
        case kQuantIQ2_XXS: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      ib32  = lane >> 2;
                    const int      l     = lane & 3;
                    const uint8_t* p8    = blk + 2 + ib32 * 8;
                    const uint32_t aux1  = read_u32_le(p8 + 4);
                    const float    db    = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
                    const uint8_t  signs = grids.ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
                    const uint64_t g64   = grids.iq2xxs_grid[p8[l]];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                        y[lane * 8 + j] = db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f);
                    }
                }
            }
            return true;
        }
        case kQuantIQ2_XS: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      ib32  = lane >> 2;
                    const int      l     = lane & 3;
                    const uint8_t  sc_b  = blk[66 + ib32];
                    const float    db    = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U))) * 0.25f;
                    const uint16_t q     = read_u16_le(blk + 2 + lane * 2);
                    const uint64_t g64   = grids.iq2xs_grid[q & 511U];
                    const uint8_t  signs = grids.ksigns_iq2xs[q >> 9U];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                        y[lane * 8 + j] = db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f);
                    }
                }
            }
            return true;
        }
        case kQuantIQ2_S: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      ib32  = lane >> 2;
                    const int      l     = lane & 3;
                    const uint8_t  sc_b  = blk[74 + ib32];
                    const float    db    = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0FU) : (sc_b >> 4U))) * 0.25f;
                    const uint32_t idx   = static_cast<uint32_t>(blk[2 + lane])
                                         | ((static_cast<uint32_t>(blk[66 + ib32]) << (8 - 2 * l)) & 0x300U);
                    const uint64_t g64   = grids.iq2s_grid[idx];
                    const uint8_t  signs = blk[34 + lane];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((g64 >> (8 * j)) & 0xFFULL);
                        y[lane * 8 + j] = db * gv * ((signs & (1U << j)) ? -1.0f : 1.0f);
                    }
                }
            }
            return true;
        }
        case kQuantIQ3_XXS: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      ib32  = lane >> 2;
                    const int      l     = lane & 3;
                    const uint32_t aux32 = read_u32_le(blk + 66 + ib32 * 4);
                    const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
                    const uint8_t  signs = grids.ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
                    const uint32_t g1    = grids.iq3xxs_grid[blk[2 + lane * 2]];
                    const uint32_t g2    = grids.iq3xxs_grid[blk[2 + lane * 2 + 1]];
                    for (int j = 0; j < 4; ++j) {
                        y[lane * 8 + j]     = db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f);
                        y[lane * 8 + j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f);
                    }
                }
            }
            return true;
        }
        case kQuantIQ3_S: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      ib32  = lane >> 2;
                    const int      l     = lane & 3;
                    const uint8_t  sc_b  = blk[106 + (ib32 >> 1)];
                    const uint32_t sc4   = ((ib32 & 1) == 0) ? (sc_b & 0x0FU) : (sc_b >> 4U);
                    const float    db    = d * static_cast<float>(1U + 2U * sc4);
                    const uint8_t  qh_b  = blk[66 + ib32];
                    const uint8_t  signs = blk[74 + lane];
                    const uint32_t idx1  = static_cast<uint32_t>(blk[2 + lane * 2])
                                         | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
                    const uint32_t idx2  = static_cast<uint32_t>(blk[2 + lane * 2 + 1])
                                         | ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);
                    const uint32_t g1    = grids.iq3s_grid[idx1];
                    const uint32_t g2    = grids.iq3s_grid[idx2];
                    for (int j = 0; j < 4; ++j) {
                        y[lane * 8 + j]     = db * static_cast<float>((g1 >> (8 * j)) & 0xFFU) * ((signs & (1U << j)) ? -1.0f : 1.0f);
                        y[lane * 8 + j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xFFU) * ((signs & (1U << (j + 4))) ? -1.0f : 1.0f);
                    }
                }
            }
            return true;
        }
        case kQuantIQ4_XS: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk  = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d    = host_read_f16_le(blk);
                const uint16_t sc_h = read_u16_le(blk + 2);
                float*         y    = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      b32   = lane >> 2;
                    const int      sub   = lane & 3;
                    const uint8_t  sc_lb = blk[4 + (b32 >> 1)];
                    const int      ls    = static_cast<int>(((sc_lb >> (4 * (b32 & 1))) & 0x0FU) | (((sc_h >> (2 * b32)) & 3U) << 4U));
                    const float    dl    = d * static_cast<float>(ls - 32);
                    const uint8_t* qs    = blk + 8 + b32 * 16 + (sub & 1) * 8;
                    const bool     hi    = (sub >= 2);
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t q = qs[j];
                        y[lane * 8 + j] = dl * static_cast<float>(grids.kvalues_iq4nl[hi ? (q >> 4U) : (q & 0x0FU)]);
                    }
                }
            }
            return true;
        }
        case kQuantQ2_K: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk  = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d    = host_read_f16_le(blk + 80);
                const float    dmin = host_read_f16_le(blk + 82);
                float*         y    = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      is     = lane >> 1;
                    const uint8_t  sc     = blk[is];
                    const float    dl     = d    * static_cast<float>(sc & 0x0FU);
                    const float    ml     = dmin * static_cast<float>(sc >> 4U);
                    const int      n      = is >> 3;
                    const int      rem    = is & 7;
                    const int      shift  = (rem >> 1) * 2;
                    const int      l_base = (rem & 1) * 16 + (lane & 1) * 8;
                    const uint8_t* qs     = blk + 16 + n * 32 + l_base;
                    for (int j = 0; j < 8; ++j) {
                        y[lane * 8 + j] = dl * static_cast<float>((qs[j] >> shift) & 3U) - ml;
                    }
                }
            }
            return true;
        }
        case kQuantQ3_K: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk + 108);
                uint32_t aux0 = read_u32_le(blk + 96);
                uint32_t aux1 = read_u32_le(blk + 100);
                uint32_t tmp  = read_u32_le(blk + 104);
                constexpr uint32_t kmask1 = 0x03030303U;
                constexpr uint32_t kmask2 = 0x0F0F0F0FU;
                const uint32_t aux2 = ((aux0 >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
                const uint32_t aux3 = ((aux1 >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
                aux0 = (aux0 & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
                aux1 = (aux1 & kmask2) | (((tmp >> 2U) & kmask1) << 4U);
                float* y = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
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
                    for (int j = 0; j < 8; ++j) {
                        const int q2 = static_cast<int>((qs[j] >> shift) & 3U);
                        const int h4 = (hm[j] & m_bit) ? 0 : 4;
                        y[lane * 8 + j] = dl * static_cast<float>(q2 - h4);
                    }
                }
            }
            return true;
        }
        case kQuantQ4_K: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk  = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d    = host_read_f16_le(blk);
                const float    dmin = host_read_f16_le(blk + 2);
                float*         y    = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int     sub32 = lane >> 2;
                    const int     chunk = sub32 >> 1;
                    const bool    hi    = (sub32 & 1) != 0;
                    const int     l_off = (lane & 3) * 8;
                    uint8_t sc = 0U, mn = 0U;
                    host_get_scale_min_k4(sub32, blk + 4, sc, mn);
                    const float    dl = d    * static_cast<float>(sc);
                    const float    ml = dmin * static_cast<float>(mn);
                    const uint8_t* qs = blk + 16 + chunk * 32 + l_off;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t qb = qs[j];
                        y[lane * 8 + j] = dl * static_cast<float>(hi ? (qb >> 4U) : (qb & 0x0FU)) - ml;
                    }
                }
            }
            return true;
        }
        case kQuantQ5_K: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk  = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d    = host_read_f16_le(blk);
                const float    dmin = host_read_f16_le(blk + 2);
                float*         y    = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int     sub32 = lane >> 2;
                    const int     chunk = sub32 >> 1;
                    const bool    hi    = (sub32 & 1) != 0;
                    const int     l_off = (lane & 3) * 8;
                    const uint8_t u_bit = static_cast<uint8_t>(1U << sub32);
                    uint8_t sc = 0U, mn = 0U;
                    host_get_scale_min_k4(sub32, blk + 4, sc, mn);
                    const float    dl = d    * static_cast<float>(sc);
                    const float    ml = dmin * static_cast<float>(mn);
                    const uint8_t* qh = blk + 16 + l_off;
                    const uint8_t* qs = blk + 48 + chunk * 32 + l_off;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t qb = qs[j];
                        const int     q5 = static_cast<int>(hi ? (qb >> 4U) : (qb & 0x0FU)) + ((qh[j] & u_bit) ? 16 : 0);
                        y[lane * 8 + j] = dl * static_cast<float>(q5) - ml;
                    }
                }
            }
            return true;
        }
        case kQuantQ6_K: {
            const int nb = cols / 256;
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blk = row_src + static_cast<size_t>(ib) * blk_bytes;
                const float    d   = host_read_f16_le(blk + 208);
                float*         y   = dst + ib * 256;
                for (int lane = 0; lane < 32; ++lane) {
                    const int      n        = lane >> 4;
                    const int      rem16    = lane & 15;
                    const int      quad     = rem16 >> 2;
                    const int      l_base   = (rem16 & 3) * 8;
                    const int      sc_idx   = n * 8 + ((l_base >= 16) ? 1 : 0) + quad * 2;
                    const float    dl       = d * static_cast<float>(static_cast<int8_t>(blk[192 + sc_idx]));
                    const uint8_t* ql       = blk + n * 64 + ((quad & 1) ? 32 : 0) + l_base;
                    const uint8_t* qh       = blk + 128 + n * 32 + l_base;
                    const bool     hi_nib   = (quad >= 2);
                    const int      qh_shift = quad * 2;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t ql_b = ql[j];
                        const uint8_t qh_b = qh[j];
                        const int     q6   = (static_cast<int>(hi_nib ? (ql_b >> 4U) : (ql_b & 0x0FU))
                                            | (static_cast<int>((qh_b >> qh_shift) & 3U) << 4)) - 32;
                        y[lane * 8 + j] = dl * static_cast<float>(q6);
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// ============================================================================
// Multi-Threaded Golden CPU Math Primitives (FP32)
// ============================================================================

struct DiffMetrics {
    double cosine_sim   = 0.0;
    double max_abs_err  = 0.0;
    double mean_abs_err = 0.0;
    double ref_norm     = 0.0;
    double gpu_norm     = 0.0;
    bool   has_nan_inf  = false;
};

DiffMetrics compare_vectors(const std::vector<float>& ref, const std::vector<float>& gpu) {
    DiffMetrics m{};
    const size_t n = std::min(ref.size(), gpu.size());
    double dot = 0.0;
    double nr  = 0.0;
    double ng  = 0.0;
    double mae = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const float r = ref[i];
        const float g = gpu[i];
        if (!std::isfinite(r) || !std::isfinite(g)) {
            m.has_nan_inf = true;
            continue;
        }
        const double dr = static_cast<double>(r);
        const double dg = static_cast<double>(g);
        dot += dr * dg;
        nr  += dr * dr;
        ng  += dg * dg;
        const double ae = std::fabs(dr - dg);
        if (ae > m.max_abs_err) {
            m.max_abs_err = ae;
        }
        mae += ae;
    }

    m.ref_norm     = std::sqrt(nr);
    m.gpu_norm     = std::sqrt(ng);
    m.mean_abs_err = (n > 0ULL) ? (mae / static_cast<double>(n)) : 0.0;
    m.cosine_sim   = (m.ref_norm > 0.0 && m.gpu_norm > 0.0) ? (dot / (m.ref_norm * m.gpu_norm)) : 0.0;
    return m;
}

void print_metric(const char* label, const DiffMetrics& m, double cos_thresh, bool& all_pass) {
    const bool ok = !m.has_nan_inf && (m.cosine_sim >= cos_thresh);
    if (!ok) {
        all_pass = false;
    }
    std::printf(
        "  [%s] %-38s | Cos=%.7f | MaxErr=%.6f | MeanErr=%.6f | Norm(Ref/GPU)=%.3f/%.3f\n",
        ok ? "PASS" : "FAIL",
        label,
        m.cosine_sim,
        m.max_abs_err,
        m.mean_abs_err,
        m.ref_norm,
        m.gpu_norm
    );
}

void cpu_rmsnorm(
    const float* x,
    int          x_row_stride,
    const float* w,
    float*       out,
    int          rows,
    int          dim,
    float        eps
) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * x_row_stride;
        float*       yr = out + static_cast<size_t>(r) * dim;
        double sum_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
        for (int i = 0; i < dim; ++i) {
            yr[i] = xr[i] * inv_rms * w[i];
        }
    }
}

void cpu_quant_gemm(
    uint8_t        qtype,
    const uint8_t* W,
    const float*   X,
    float*         Y,
    int            out_rows,
    int            in_cols,
    int            B,
    float          alpha,
    bool           add_residual
) {
    const size_t row_bytes = static_cast<size_t>(moe_quant_row_bytes(qtype, static_cast<uint64_t>(in_cols)));
    const unsigned int hw_threads = std::max(1U, std::thread::hardware_concurrency());
    const unsigned int n_threads  = std::min<unsigned int>(std::min<unsigned int>(hw_threads, 16U), static_cast<unsigned int>(out_rows));

    auto worker = [&](unsigned int tid) {
        const int r_begin = static_cast<int>((static_cast<uint64_t>(out_rows) * tid) / n_threads);
        const int r_end   = static_cast<int>((static_cast<uint64_t>(out_rows) * (tid + 1U)) / n_threads);
        std::vector<float> w_row(static_cast<size_t>(in_cols));

        for (int r = r_begin; r < r_end; ++r) {
            cpu_dequant_row(qtype, W + static_cast<size_t>(r) * row_bytes, in_cols, w_row.data());
            for (int b = 0; b < B; ++b) {
                const float* xb = X + static_cast<size_t>(b) * in_cols;
                double acc = 0.0;
                for (int c = 0; c < in_cols; ++c) {
                    acc += static_cast<double>(w_row[c]) * static_cast<double>(xb[c]);
                }
                float& dst = Y[static_cast<size_t>(b) * out_rows + r];
                if (add_residual) {
                    dst += alpha * static_cast<float>(acc);
                } else {
                    dst = alpha * static_cast<float>(acc);
                }
            }
        }
    };

    if (n_threads <= 1U) {
        worker(0U);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned int t = 0U; t < n_threads; ++t) {
        pool.emplace_back(worker, t);
    }
    for (auto& th : pool) {
        th.join();
    }
}

void cpu_swiglu_inplace(std::vector<float>& gate, const std::vector<float>& up) {
    for (size_t i = 0; i < gate.size(); ++i) {
        const float g = gate[i];
        const float s = g / (1.0f + std::exp(-g));
        gate[i] = s * up[i];
    }
}

inline float cpu_yarn_corr_dim(float num_rotations, int dim, float theta, int orig_ctx) {
    return (static_cast<float>(dim) * std::log(static_cast<float>(orig_ctx) / (num_rotations * 2.0f * kPiF)))
         / (2.0f * std::log(theta));
}

inline void cpu_yarn_cos_sin(
    int                     pair_idx,
    int                     rope_dim,
    float                   pos,
    float                   rope_theta,
    DeepSeekRopeScalingType scale_type,
    float                   factor,
    int                     orig_ctx,
    float                   beta_fast,
    float                   beta_slow,
    float&                  out_cos,
    float&                  out_sin
) {
    const float inv_freq_extrap = std::pow(rope_theta, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(rope_dim));
    float inv_freq = inv_freq_extrap;

    if (scale_type == DeepSeekRopeScalingType::kLinear && factor > 1.0f) {
        inv_freq = inv_freq_extrap / factor;
    } else if (scale_type == DeepSeekRopeScalingType::kYarn && factor > 1.0f) {
        const float inv_freq_interp = inv_freq_extrap / factor;
        const float low  = std::max(std::floor(cpu_yarn_corr_dim(beta_fast, rope_dim, rope_theta, orig_ctx)), 0.0f);
        const float high = std::min(std::ceil(cpu_yarn_corr_dim(beta_slow, rope_dim, rope_theta, orig_ctx)),
                                    static_cast<float>(rope_dim - 1));
        const float denom    = std::max(0.001f, high - low);
        const float y        = (static_cast<float>(pair_idx) - low) / denom;
        const float ramp_mix = 1.0f - std::min(1.0f, std::max(0.0f, y));
        inv_freq = inv_freq_interp * (1.0f - ramp_mix) + inv_freq_extrap * ramp_mix;
    }

    const float angle = pos * inv_freq;
    out_cos = std::cos(angle);
    out_sin = std::sin(angle);
}

// ============================================================================
// Host + Device Container cho 1 Layer DeepSeek-V3 (Nap gon tu NVMe)
// ============================================================================

struct LoadedLayerData {
    uint32_t             layer_idx = 0U;
    bool                 is_dense  = false;
    bool                 has_split_kv_b = false;

    // Host copies (dung cho Golden CPU FP32)
    std::vector<float>   h_attn_norm;
    std::vector<float>   h_q_a_norm;
    std::vector<float>   h_kv_a_norm;
    std::vector<float>   h_ffn_norm;
    std::vector<float>   h_router_f32;
    std::vector<float>   h_router_bias;

    std::vector<uint8_t> h_q_a;
    std::vector<uint8_t> h_q_b;
    std::vector<uint8_t> h_kv_a_mqa;
    std::vector<uint8_t> h_kv_b;
    std::vector<uint8_t> h_k_b;
    std::vector<uint8_t> h_v_b;
    std::vector<uint8_t> h_attn_output;
    std::vector<uint8_t> h_ffn_gate;
    std::vector<uint8_t> h_ffn_up;
    std::vector<uint8_t> h_ffn_down;

    // Device pointers (owned)
    std::vector<void*>   d_allocs;
    DeepSeekLayerHotView view{};

    ~LoadedLayerData() { release(); }

    void release() noexcept {
        for (void* p : d_allocs) {
            if (p != nullptr) {
                cudaFree(p);
            }
        }
        d_allocs.clear();
        view = DeepSeekLayerHotView{};
    }

    void* alloc_and_upload(const void* host_ptr, size_t bytes) {
        if (bytes == 0ULL || host_ptr == nullptr) return nullptr;
        void* d_ptr = nullptr;
        if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
            return nullptr;
        }
        if (cudaMemcpy(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_ptr);
            return nullptr;
        }
        d_allocs.push_back(d_ptr);
        return d_ptr;
    }
};

bool read_span_raw(
    DeepSeekNvmeStreamer& streamer,
    const GgufTensorSpan& span,
    std::vector<uint8_t>& out
) {
    if (!span.is_valid()) return false;
    out.resize(static_cast<size_t>(span.total_bytes));
    return streamer.read_span_sync(span, 0ULL, out.size(), out.data());
}

bool read_span_to_fp32(
    DeepSeekNvmeStreamer& streamer,
    const GgufTensorSpan& span,
    std::vector<float>&   out
) {
    std::vector<uint8_t> raw;
    if (!read_span_raw(streamer, span, raw)) {
        return false;
    }
    const uint64_t cols = span.ne[0];
    const uint64_t rows = std::max<uint64_t>(1ULL, span.ne[1]);
    const size_t   rb   = static_cast<size_t>(moe_quant_row_bytes(span.quant_type, cols));
    out.resize(static_cast<size_t>(rows * cols));
    for (uint64_t r = 0ULL; r < rows; ++r) {
        if (!cpu_dequant_row(span.quant_type, raw.data() + r * rb, static_cast<int>(cols), out.data() + r * cols)) {
            return false;
        }
    }
    return true;
}

bool load_single_layer(
    const DeepSeekModelIndex& index,
    DeepSeekNvmeStreamer&     streamer,
    uint32_t                  layer_idx,
    LoadedLayerData&          out
) {
    out.release();
    const auto& d = index.layers[layer_idx];
    out.layer_idx      = layer_idx;
    out.is_dense       = d.is_dense;
    out.has_split_kv_b = d.has_split_kv_b();

    out.view.layer_idx      = layer_idx;
    out.view.is_dense       = d.is_dense;
    out.view.has_split_kv_b = d.has_split_kv_b();
    out.view.residency      = ResidencyTier::kVramResident;

    if (!read_span_to_fp32(streamer, d.attn_norm, out.h_attn_norm) ||
        !read_span_to_fp32(streamer, d.attn_kv_a_norm, out.h_kv_a_norm) ||
        !read_span_to_fp32(streamer, d.ffn_norm, out.h_ffn_norm)) {
        return false;
    }
    out.view.d_attn_norm = static_cast<const float*>(out.alloc_and_upload(out.h_attn_norm.data(), out.h_attn_norm.size() * sizeof(float)));
    out.view.d_kv_a_norm = static_cast<const float*>(out.alloc_and_upload(out.h_kv_a_norm.data(), out.h_kv_a_norm.size() * sizeof(float)));
    out.view.d_ffn_norm  = static_cast<const float*>(out.alloc_and_upload(out.h_ffn_norm.data(), out.h_ffn_norm.size() * sizeof(float)));

    if (index.config.q_lora_rank > 0U) {
        if (!read_span_to_fp32(streamer, d.attn_q_a_norm, out.h_q_a_norm) ||
            !read_span_raw(streamer, d.attn_q_a, out.h_q_a) ||
            !read_span_raw(streamer, d.attn_q_b, out.h_q_b)) {
            return false;
        }
        out.view.d_q_a_norm = static_cast<const float*>(out.alloc_and_upload(out.h_q_a_norm.data(), out.h_q_a_norm.size() * sizeof(float)));
        out.view.d_q_a      = out.alloc_and_upload(out.h_q_a.data(), out.h_q_a.size());
        out.view.qtype_q_a  = d.attn_q_a.quant_type;
        out.view.d_q_b      = out.alloc_and_upload(out.h_q_b.data(), out.h_q_b.size());
        out.view.qtype_q_b  = d.attn_q_b.quant_type;
    } else {
        if (!read_span_raw(streamer, d.attn_q_a, out.h_q_a)) return false;
        out.view.d_q_a     = out.alloc_and_upload(out.h_q_a.data(), out.h_q_a.size());
        out.view.qtype_q_a = d.attn_q_a.quant_type;
    }

    if (!read_span_raw(streamer, d.attn_kv_a_mqa, out.h_kv_a_mqa) ||
        !read_span_raw(streamer, d.attn_output, out.h_attn_output)) {
        return false;
    }
    out.view.d_kv_a_mqa     = out.alloc_and_upload(out.h_kv_a_mqa.data(), out.h_kv_a_mqa.size());
    out.view.qtype_kv_a_mqa = d.attn_kv_a_mqa.quant_type;
    out.view.d_attn_output  = out.alloc_and_upload(out.h_attn_output.data(), out.h_attn_output.size());
    out.view.qtype_attn_o   = d.attn_output.quant_type;

    if (out.has_split_kv_b) {
        if (!read_span_raw(streamer, d.attn_k_b, out.h_k_b) ||
            !read_span_raw(streamer, d.attn_v_b, out.h_v_b)) {
            return false;
        }
        out.view.d_k_b     = out.alloc_and_upload(out.h_k_b.data(), out.h_k_b.size());
        out.view.qtype_k_b = d.attn_k_b.quant_type;
        out.view.d_v_b     = out.alloc_and_upload(out.h_v_b.data(), out.h_v_b.size());
        out.view.qtype_v_b = d.attn_v_b.quant_type;
    } else {
        if (!read_span_raw(streamer, d.attn_kv_b, out.h_kv_b)) {
            return false;
        }
        out.view.d_kv_b     = out.alloc_and_upload(out.h_kv_b.data(), out.h_kv_b.size());
        out.view.qtype_kv_b = d.attn_kv_b.quant_type;
    }

    if (d.is_dense) {
        if (!read_span_raw(streamer, d.ffn_gate, out.h_ffn_gate) ||
            !read_span_raw(streamer, d.ffn_up, out.h_ffn_up) ||
            !read_span_raw(streamer, d.ffn_down, out.h_ffn_down)) {
            return false;
        }
        out.view.d_ffn_gate     = out.alloc_and_upload(out.h_ffn_gate.data(), out.h_ffn_gate.size());
        out.view.qtype_ffn_gate = d.ffn_gate.quant_type;
        out.view.d_ffn_up       = out.alloc_and_upload(out.h_ffn_up.data(), out.h_ffn_up.size());
        out.view.qtype_ffn_up   = d.ffn_up.quant_type;
        out.view.d_ffn_down     = out.alloc_and_upload(out.h_ffn_down.data(), out.h_ffn_down.size());
        out.view.qtype_ffn_down = d.ffn_down.quant_type;
    } else {
        if (!read_span_to_fp32(streamer, d.ffn_gate_inp, out.h_router_f32)) {
            return false;
        }
        std::vector<uint16_t> router_f16(out.h_router_f32.size());
        for (size_t i = 0; i < out.h_router_f32.size(); ++i) {
            router_f16[i] = host_fp32_to_fp16_bits(out.h_router_f32[i]);
        }
        out.view.d_router_f16 = static_cast<const __half*>(
            out.alloc_and_upload(router_f16.data(), router_f16.size() * sizeof(uint16_t))
        );

        if (d.has_router_bias()) {
            if (!read_span_to_fp32(streamer, d.exp_probs_bias, out.h_router_bias)) {
                return false;
            }
            out.view.d_router_bias = static_cast<const float*>(
                out.alloc_and_upload(out.h_router_bias.data(), out.h_router_bias.size() * sizeof(float))
            );
        }

        if (!read_span_raw(streamer, d.ffn_gate_shexp, out.h_ffn_gate) ||
            !read_span_raw(streamer, d.ffn_up_shexp, out.h_ffn_up) ||
            !read_span_raw(streamer, d.ffn_down_shexp, out.h_ffn_down)) {
            return false;
        }
        out.view.d_ffn_gate     = out.alloc_and_upload(out.h_ffn_gate.data(), out.h_ffn_gate.size());
        out.view.qtype_ffn_gate = d.ffn_gate_shexp.quant_type;
        out.view.d_ffn_up       = out.alloc_and_upload(out.h_ffn_up.data(), out.h_ffn_up.size());
        out.view.qtype_ffn_up   = d.ffn_up_shexp.quant_type;
        out.view.d_ffn_down     = out.alloc_and_upload(out.h_ffn_down.data(), out.h_ffn_down.size());
        out.view.qtype_ffn_down = d.ffn_down_shexp.quant_type;
    }

    return true;
}

// ============================================================================
// Golden CPU FP32 Forward Passes (MLA, Dense FFN, Group-Limited Router, MoE)
// ============================================================================

struct CpuMlaKvCache {
    int                max_seq_len = 0;
    int                kv_lora     = 512;
    int                qk_rope     = 64;
    std::vector<float> c_kv; // [max_seq_len, kv_lora]
    std::vector<float> k_pe; // [max_seq_len, qk_rope]

    void init(int seq_len, int lora, int rope) {
        max_seq_len = seq_len;
        kv_lora     = lora;
        qk_rope     = rope;
        c_kv.assign(static_cast<size_t>(seq_len) * lora, 0.0f);
        k_pe.assign(static_cast<size_t>(seq_len) * rope, 0.0f);
    }

    void compact(int base_past_len, const std::vector<int32_t>& accepted_nodes) {
        for (size_t i = 0; i < accepted_nodes.size(); ++i) {
            const int src = base_past_len + accepted_nodes[i];
            const int dst = base_past_len + static_cast<int>(i);
            if (src != dst) {
                std::memcpy(c_kv.data() + static_cast<size_t>(dst) * kv_lora,
                            c_kv.data() + static_cast<size_t>(src) * kv_lora,
                            static_cast<size_t>(kv_lora) * sizeof(float));
                std::memcpy(k_pe.data() + static_cast<size_t>(dst) * qk_rope,
                            k_pe.data() + static_cast<size_t>(src) * qk_rope,
                            static_cast<size_t>(qk_rope) * sizeof(float));
            }
        }
    }
};

struct CpuMlaDebugOutputs {
    std::vector<float> q_full;
    std::vector<float> c_kv_norm;
    std::vector<float> q_abs;
    std::vector<float> o_latent;
    std::vector<float> attn_out;
};

void cpu_forward_mla_attention(
    const DeepSeekV3Config&       cfg,
    const LoadedLayerData&        lw,
    std::vector<float>&           hidden, // [B, hidden_dim] in-place residual update
    CpuMlaKvCache&                kv_cache,
    int                           past_len,
    int                           B,
    const std::vector<int32_t>*   pos_ids,   // nullptr -> causal
    const std::vector<uint64_t>*  tree_mask, // nullptr -> causal
    CpuMlaDebugOutputs&           dbg
) {
    const int hidden_dim = static_cast<int>(cfg.hidden_dim);
    const int num_heads  = static_cast<int>(cfg.num_heads);
    const int q_lora     = static_cast<int>(cfg.q_lora_rank);
    const int kv_lora    = static_cast<int>(cfg.kv_lora_rank);
    const int qk_nope    = static_cast<int>(cfg.qk_nope_head_dim);
    const int qk_rope    = static_cast<int>(cfg.qk_rope_head_dim);
    const int qk_dim     = static_cast<int>(cfg.qk_head_dim());
    const int v_dim      = static_cast<int>(cfg.v_head_dim);
    const int kv_a_dim   = static_cast<int>(cfg.kv_compressed_dim());

    // 1. Attention RMSNorm
    std::vector<float> norm(static_cast<size_t>(B) * hidden_dim);
    cpu_rmsnorm(hidden.data(), hidden_dim, lw.h_attn_norm.data(), norm.data(), B, hidden_dim, cfg.rms_eps);

    // 2. Q LoRA Projection
    dbg.q_full.assign(static_cast<size_t>(B) * num_heads * qk_dim, 0.0f);
    if (q_lora > 0) {
        std::vector<float> q_a(static_cast<size_t>(B) * q_lora);
        cpu_quant_gemm(lw.view.qtype_q_a, lw.h_q_a.data(), norm.data(), q_a.data(), q_lora, hidden_dim, B, 1.0f, false);
        cpu_rmsnorm(q_a.data(), q_lora, lw.h_q_a_norm.data(), q_a.data(), B, q_lora, cfg.rms_eps);
        cpu_quant_gemm(lw.view.qtype_q_b, lw.h_q_b.data(), q_a.data(), dbg.q_full.data(), num_heads * qk_dim, q_lora, B, 1.0f, false);
    } else {
        cpu_quant_gemm(lw.view.qtype_q_a, lw.h_q_a.data(), norm.data(), dbg.q_full.data(), num_heads * qk_dim, hidden_dim, B, 1.0f, false);
    }

    // 3. KV Compressed Projection + kv_a_norm
    std::vector<float> kv_a(static_cast<size_t>(B) * kv_a_dim);
    cpu_quant_gemm(lw.view.qtype_kv_a_mqa, lw.h_kv_a_mqa.data(), norm.data(), kv_a.data(), kv_a_dim, hidden_dim, B, 1.0f, false);

    dbg.c_kv_norm.assign(static_cast<size_t>(B) * kv_lora, 0.0f);
    cpu_rmsnorm(kv_a.data(), kv_a_dim, lw.h_kv_a_norm.data(), dbg.c_kv_norm.data(), B, kv_lora, cfg.rms_eps);

    // 4. YaRN Interleaved RoPE + KV Cache write (FP32)
    const int half_rope = qk_rope / 2;
    for (int b = 0; b < B; ++b) {
        const float pos = static_cast<float>((pos_ids != nullptr) ? (*pos_ids)[b] : (past_len + b));
        std::vector<float> cos_t(half_rope), sin_t(half_rope);
        for (int i = 0; i < half_rope; ++i) {
            cpu_yarn_cos_sin(
                i, qk_rope, pos, cfg.rope_theta,
                cfg.yarn.type, cfg.yarn.factor,
                static_cast<int>(cfg.yarn.original_context_length),
                cfg.yarn.beta_fast, cfg.yarn.beta_slow,
                cos_t[i], sin_t[i]
            );
        }

        for (int h = 0; h < num_heads; ++h) {
            float* qp = dbg.q_full.data() + (static_cast<size_t>(b) * num_heads + h) * qk_dim + qk_nope;
            for (int i = 0; i < half_rope; ++i) {
                const float x0 = qp[2 * i];
                const float x1 = qp[2 * i + 1];
                qp[2 * i]     = x0 * cos_t[i] - x1 * sin_t[i];
                qp[2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i];
            }
        }

        float* kp = kv_a.data() + static_cast<size_t>(b) * kv_a_dim + kv_lora;
        for (int i = 0; i < half_rope; ++i) {
            const float x0 = kp[2 * i];
            const float x1 = kp[2 * i + 1];
            kp[2 * i]     = x0 * cos_t[i] - x1 * sin_t[i];
            kp[2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i];
        }

        const int slot = past_len + b;
        std::memcpy(kv_cache.c_kv.data() + static_cast<size_t>(slot) * kv_lora,
                    dbg.c_kv_norm.data() + static_cast<size_t>(b) * kv_lora,
                    static_cast<size_t>(kv_lora) * sizeof(float));
        std::memcpy(kv_cache.k_pe.data() + static_cast<size_t>(slot) * qk_rope,
                    kp,
                    static_cast<size_t>(qk_rope) * sizeof(float));
    }

    // 5. Weight Absorption (q_abs = q_nope @ W_UK) & MLA Attention & Value Projection (o_latent @ W_UV^T)
    dbg.q_abs.assign(static_cast<size_t>(B) * num_heads * kv_lora, 0.0f);
    dbg.o_latent.assign(static_cast<size_t>(B) * num_heads * kv_lora, 0.0f);
    dbg.attn_out.assign(static_cast<size_t>(B) * num_heads * v_dim, 0.0f);

    const float softmax_scale = compute_mla_softmax_scale(cfg);
    const int   total_kv      = past_len + B;
    const unsigned int hw_threads = std::max(1U, std::thread::hardware_concurrency());
    const unsigned int n_threads  = std::min<unsigned int>(std::min<unsigned int>(hw_threads, 16U), static_cast<unsigned int>(num_heads));

    auto head_worker = [&](unsigned int tid) {
        const int h_begin = static_cast<int>((static_cast<uint64_t>(num_heads) * tid) / n_threads);
        const int h_end   = static_cast<int>((static_cast<uint64_t>(num_heads) * (tid + 1U)) / n_threads);

        std::vector<float> w_uk;
        std::vector<float> w_uv(static_cast<size_t>(v_dim) * kv_lora);
        std::vector<float> scores(static_cast<size_t>(total_kv));

        const bool split = lw.has_split_kv_b;
        const size_t kb_rb = split
            ? static_cast<size_t>(moe_quant_row_bytes(lw.view.qtype_k_b, static_cast<uint64_t>(qk_nope)))
            : static_cast<size_t>(moe_quant_row_bytes(lw.view.qtype_kv_b, static_cast<uint64_t>(kv_lora)));
        const size_t vb_rb = split
            ? static_cast<size_t>(moe_quant_row_bytes(lw.view.qtype_v_b, static_cast<uint64_t>(kv_lora)))
            : static_cast<size_t>(moe_quant_row_bytes(lw.view.qtype_kv_b, static_cast<uint64_t>(kv_lora)));

        w_uk.resize(static_cast<size_t>(qk_nope) * kv_lora);

        for (int h = h_begin; h < h_end; ++h) {
            // Dequantize W_UK and W_UV for head h
            if (split) {
                const uint8_t* kb_h = lw.h_k_b.data() + static_cast<size_t>(h) * kv_lora * kb_rb;
                for (int d = 0; d < kv_lora; ++d) {
                    cpu_dequant_row(lw.view.qtype_k_b, kb_h + static_cast<size_t>(d) * kb_rb, qk_nope,
                                    w_uk.data() + static_cast<size_t>(d) * qk_nope);
                }
                const uint8_t* vb_h = lw.h_v_b.data() + static_cast<size_t>(h) * v_dim * vb_rb;
                for (int v = 0; v < v_dim; ++v) {
                    cpu_dequant_row(lw.view.qtype_v_b, vb_h + static_cast<size_t>(v) * vb_rb, kv_lora,
                                    w_uv.data() + static_cast<size_t>(v) * kv_lora);
                }
            } else {
                const size_t head_stride = static_cast<size_t>(qk_nope + v_dim) * kb_rb;
                const uint8_t* kvb_h = lw.h_kv_b.data() + static_cast<size_t>(h) * head_stride;
                for (int r = 0; r < qk_nope; ++r) {
                    cpu_dequant_row(lw.view.qtype_kv_b, kvb_h + static_cast<size_t>(r) * kb_rb, kv_lora,
                                    w_uk.data() + static_cast<size_t>(r) * kv_lora);
                }
                for (int v = 0; v < v_dim; ++v) {
                    cpu_dequant_row(lw.view.qtype_kv_b, kvb_h + static_cast<size_t>(qk_nope + v) * vb_rb, kv_lora,
                                    w_uv.data() + static_cast<size_t>(v) * kv_lora);
                }
            }

            for (int b = 0; b < B; ++b) {
                const float* q_nope_ptr = dbg.q_full.data() + (static_cast<size_t>(b) * num_heads + h) * qk_dim;
                const float* q_pe_ptr   = q_nope_ptr + qk_nope;
                float*       q_abs_ptr  = dbg.q_abs.data() + (static_cast<size_t>(b) * num_heads + h) * kv_lora;

                // q_abs[d] = sum_r q_nope[r] * W_UK
                if (split) {
                    for (int d = 0; d < kv_lora; ++d) {
                        const float* row = w_uk.data() + static_cast<size_t>(d) * qk_nope;
                        double acc = 0.0;
                        for (int r = 0; r < qk_nope; ++r) {
                            acc += static_cast<double>(q_nope_ptr[r]) * static_cast<double>(row[r]);
                        }
                        q_abs_ptr[d] = static_cast<float>(acc);
                    }
                } else {
                    for (int d = 0; d < kv_lora; ++d) {
                        double acc = 0.0;
                        for (int r = 0; r < qk_nope; ++r) {
                            acc += static_cast<double>(q_nope_ptr[r]) * static_cast<double>(w_uk[static_cast<size_t>(r) * kv_lora + d]);
                        }
                        q_abs_ptr[d] = static_cast<float>(acc);
                    }
                }

                // MLA Attention scores
                float max_s = -FLT_MAX;
                for (int t = 0; t < total_kv; ++t) {
                    bool valid = false;
                    if (tree_mask == nullptr) {
                        valid = (t <= past_len + b);
                    } else if (t < past_len) {
                        valid = true;
                    } else {
                        const int j = t - past_len;
                        valid = (((*tree_mask)[static_cast<size_t>(b) * kDsTreeMaskWords + (j >> 6)] >> (j & 63)) & 1ULL) != 0ULL;
                    }

                    if (!valid) {
                        scores[t] = -FLT_MAX;
                        continue;
                    }

                    const float* c_t  = kv_cache.c_kv.data() + static_cast<size_t>(t) * kv_lora;
                    const float* kp_t = kv_cache.k_pe.data() + static_cast<size_t>(t) * qk_rope;
                    double dot_c = 0.0;
                    for (int d = 0; d < kv_lora; ++d) {
                        dot_c += static_cast<double>(q_abs_ptr[d]) * static_cast<double>(c_t[d]);
                    }
                    double dot_p = 0.0;
                    for (int d = 0; d < qk_rope; ++d) {
                        dot_p += static_cast<double>(q_pe_ptr[d]) * static_cast<double>(kp_t[d]);
                    }
                    const float sc = static_cast<float>((dot_c + dot_p) * static_cast<double>(softmax_scale));
                    scores[t] = sc;
                    if (sc > max_s) max_s = sc;
                }

                double sum_e = 0.0;
                for (int t = 0; t < total_kv; ++t) {
                    if (scores[t] > -0.5f * FLT_MAX) {
                        const float p = std::exp(scores[t] - max_s);
                        scores[t] = p;
                        sum_e += static_cast<double>(p);
                    } else {
                        scores[t] = 0.0f;
                    }
                }

                float* o_lat = dbg.o_latent.data() + (static_cast<size_t>(b) * num_heads + h) * kv_lora;
                const float inv_s = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
                for (int d = 0; d < kv_lora; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < total_kv; ++t) {
                        if (scores[t] > 0.0f) {
                            acc += static_cast<double>(scores[t]) * static_cast<double>(kv_cache.c_kv[static_cast<size_t>(t) * kv_lora + d]);
                        }
                    }
                    o_lat[d] = static_cast<float>(acc) * inv_s;
                }

                // Value Projection: attn_out[b, h, v] = dot(W_UV[v], o_lat)
                float* ao = dbg.attn_out.data() + (static_cast<size_t>(b) * num_heads + h) * v_dim;
                for (int v = 0; v < v_dim; ++v) {
                    const float* w_row = w_uv.data() + static_cast<size_t>(v) * kv_lora;
                    double acc = 0.0;
                    for (int d = 0; d < kv_lora; ++d) {
                        acc += static_cast<double>(w_row[d]) * static_cast<double>(o_lat[d]);
                    }
                    ao[v] = static_cast<float>(acc);
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned int t = 0U; t < n_threads; ++t) {
        pool.emplace_back(head_worker, t);
    }
    for (auto& th : pool) {
        th.join();
    }

    // 6. Output Projection + Residual Add -> hidden
    cpu_quant_gemm(
        lw.view.qtype_attn_o, lw.h_attn_output.data(), dbg.attn_out.data(), hidden.data(),
        hidden_dim, num_heads * v_dim, B, 1.0f, true
    );
}

void cpu_forward_dense_ffn(
    const DeepSeekV3Config& cfg,
    const LoadedLayerData&  lw,
    std::vector<float>&     hidden,
    int                     B
) {
    const int hidden_dim  = static_cast<int>(cfg.hidden_dim);
    const int dense_inter = static_cast<int>(cfg.dense_inter_dim);

    std::vector<float> norm(static_cast<size_t>(B) * hidden_dim);
    cpu_rmsnorm(hidden.data(), hidden_dim, lw.h_ffn_norm.data(), norm.data(), B, hidden_dim, cfg.rms_eps);

    std::vector<float> gate(static_cast<size_t>(B) * dense_inter);
    std::vector<float> up(static_cast<size_t>(B) * dense_inter);
    cpu_quant_gemm(lw.view.qtype_ffn_gate, lw.h_ffn_gate.data(), norm.data(), gate.data(), dense_inter, hidden_dim, B, 1.0f, false);
    cpu_quant_gemm(lw.view.qtype_ffn_up,   lw.h_ffn_up.data(),   norm.data(), up.data(),   dense_inter, hidden_dim, B, 1.0f, false);
    cpu_swiglu_inplace(gate, up);
    cpu_quant_gemm(lw.view.qtype_ffn_down, lw.h_ffn_down.data(), gate.data(), hidden.data(), hidden_dim, dense_inter, B, 1.0f, true);
}

void cpu_router_group_limited_topk(
    const DeepSeekV3Config&   cfg,
    const LoadedLayerData&    lw,
    const std::vector<float>& ffn_norm,
    int                       B,
    std::vector<float>&       out_logits,
    std::vector<int32_t>&     out_topk_ids,
    std::vector<float>&       out_topk_w
) {
    const int hidden_dim  = static_cast<int>(cfg.hidden_dim);
    const int num_experts = static_cast<int>(cfg.num_experts);
    const int top_k       = static_cast<int>(cfg.top_k_experts);
    const int n_group     = static_cast<int>(cfg.expert_group_count);
    const int topk_group  = static_cast<int>(cfg.expert_groups_used);

    out_logits.assign(static_cast<size_t>(B) * num_experts, 0.0f);
    out_topk_ids.assign(static_cast<size_t>(B) * top_k, 0);
    out_topk_w.assign(static_cast<size_t>(B) * top_k, 0.0f);

    for (int b = 0; b < B; ++b) {
        const float* x = ffn_norm.data() + static_cast<size_t>(b) * hidden_dim;
        std::vector<float> scores(num_experts, 0.0f);
        std::vector<float> choice(num_experts, 0.0f);

        for (int e = 0; e < num_experts; ++e) {
            const float* w = lw.h_router_f32.data() + static_cast<size_t>(e) * hidden_dim;
            double acc = 0.0;
            for (int c = 0; c < hidden_dim; ++c) {
                acc += static_cast<double>(w[c]) * static_cast<double>(x[c]);
            }
            const float z = static_cast<float>(acc);
            out_logits[static_cast<size_t>(b) * num_experts + e] = z;
        }

        if (cfg.gating_func == DeepSeekGatingFunc::kSigmoid) {
            for (int e = 0; e < num_experts; ++e) {
                const float z  = out_logits[static_cast<size_t>(b) * num_experts + e];
                const float s  = 1.0f / (1.0f + std::exp(-z));
                const float bi = !lw.h_router_bias.empty() ? lw.h_router_bias[e] : 0.0f;
                scores[e] = s;
                choice[e] = s + bi;
            }
        } else {
            float gm = -FLT_MAX;
            for (int e = 0; e < num_experts; ++e) {
                gm = std::max(gm, out_logits[static_cast<size_t>(b) * num_experts + e]);
            }
            double gs = 0.0;
            for (int e = 0; e < num_experts; ++e) {
                scores[e] = std::exp(out_logits[static_cast<size_t>(b) * num_experts + e] - gm);
                gs += static_cast<double>(scores[e]);
            }
            for (int e = 0; e < num_experts; ++e) {
                scores[e] /= static_cast<float>(gs);
                const float bi = !lw.h_router_bias.empty() ? lw.h_router_bias[e] : 0.0f;
                choice[e] = scores[e] + bi;
            }
        }

        const int eff_groups     = (n_group > 0 && (num_experts % n_group) == 0) ? n_group : 1;
        const int eff_topk_group = (topk_group > 0 && topk_group < eff_groups) ? topk_group : eff_groups;
        const int exps_per_group = num_experts / eff_groups;

        std::vector<float>   group_score(eff_groups, 0.0f);
        std::vector<uint8_t> group_keep(eff_groups, 0U);
        for (int g = 0; g < eff_groups; ++g) {
            float top1 = -FLT_MAX;
            float top2 = -FLT_MAX;
            for (int i = 0; i < exps_per_group; ++i) {
                const float v = choice[g * exps_per_group + i];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            group_score[g] = (exps_per_group >= 2) ? (top1 + top2) : top1;
        }

        for (int k = 0; k < eff_topk_group; ++k) {
            int   best_g = -1;
            float best_s = -FLT_MAX;
            for (int g = 0; g < eff_groups; ++g) {
                if (!group_keep[g] && group_score[g] > best_s) {
                    best_s = group_score[g];
                    best_g = g;
                }
            }
            if (best_g >= 0) group_keep[best_g] = 1U;
        }

        for (int e = 0; e < num_experts; ++e) {
            if (!group_keep[e / exps_per_group]) {
                choice[e] = -FLT_MAX;
            }
        }

        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   best_e = 0;
            float best_v = -FLT_MAX;
            for (int e = 0; e < num_experts; ++e) {
                if (choice[e] > best_v) {
                    best_v = choice[e];
                    best_e = e;
                }
            }
            choice[best_e] = -FLT_MAX;
            out_topk_ids[static_cast<size_t>(b) * top_k + k] = best_e;
            out_topk_w[static_cast<size_t>(b) * top_k + k]   = scores[best_e];
            sum_w += scores[best_e];
        }

        const float denom = cfg.expert_weights_norm ? (sum_w + 1e-20f) : 1.0f;
        const float mult  = cfg.routed_scaling_factor / denom;
        for (int k = 0; k < top_k; ++k) {
            out_topk_w[static_cast<size_t>(b) * top_k + k] *= mult;
        }
    }
}

void cpu_forward_expert_tokens(
    const DeepSeekV3Config&     cfg,
    uint8_t                     qtype_gate,
    uint8_t                     qtype_up,
    uint8_t                     qtype_down,
    const uint8_t*              w_gate,
    const uint8_t*              w_up,
    const uint8_t*              w_down,
    const std::vector<float>&   ffn_norm,
    const std::vector<int32_t>& tok_indices,
    const std::vector<float>&   tok_weights,
    std::vector<float>&         hidden
) {
    const int hidden_dim = static_cast<int>(cfg.hidden_dim);
    const int moe_inter  = static_cast<int>(cfg.moe_inter_dim);
    const int m          = static_cast<int>(tok_indices.size());
    if (m == 0) return;

    std::vector<float> x_in(static_cast<size_t>(m) * hidden_dim);
    for (int i = 0; i < m; ++i) {
        std::memcpy(x_in.data() + static_cast<size_t>(i) * hidden_dim,
                    ffn_norm.data() + static_cast<size_t>(tok_indices[i]) * hidden_dim,
                    static_cast<size_t>(hidden_dim) * sizeof(float));
    }

    std::vector<float> gate(static_cast<size_t>(m) * moe_inter);
    std::vector<float> up(static_cast<size_t>(m) * moe_inter);
    std::vector<float> down(static_cast<size_t>(m) * hidden_dim);

    cpu_quant_gemm(qtype_gate, w_gate, x_in.data(), gate.data(), moe_inter, hidden_dim, m, 1.0f, false);
    cpu_quant_gemm(qtype_up,   w_up,   x_in.data(), up.data(),   moe_inter, hidden_dim, m, 1.0f, false);
    cpu_swiglu_inplace(gate, up);
    cpu_quant_gemm(qtype_down, w_down, gate.data(), down.data(), hidden_dim, moe_inter, m, 1.0f, false);

    for (int i = 0; i < m; ++i) {
        const int   dst_b = tok_indices[i];
        const float w     = tok_weights[i];
        float*      dst   = hidden.data() + static_cast<size_t>(dst_b) * hidden_dim;
        const float* src  = down.data() + static_cast<size_t>(i) * hidden_dim;
        for (int c = 0; c < hidden_dim; ++c) {
            dst[c] += w * src[c];
        }
    }
}

// ============================================================================
// Helper doc Routed Experts qua DeepSeekNvmeStreamer (Async Win32 IOCP)
// ============================================================================

struct StreamedExpertData {
    std::vector<uint8_t> gate;
    std::vector<uint8_t> up;
    std::vector<uint8_t> down;
};

bool stream_experts_via_iocp(
    DeepSeekNvmeStreamer&               streamer,
    const DeepSeekLayerDiskDesc&        layer_desc,
    uint32_t                            layer_idx,
    const std::vector<int32_t>&         unique_expert_ids,
    std::map<int32_t, StreamedExpertData>& out_experts
) {
    if (unique_expert_ids.empty()) return true;

    const size_t slot_bytes = static_cast<size_t>(
        align_up_u64(layer_desc.single_expert_bounce_bytes(), kSectorBytes)
    );
    const size_t num_slots = std::min<size_t>(unique_expert_ids.size(), static_cast<size_t>(kDsRamBounceSlots));

    void* bounce_raw = nullptr;
    if (cudaHostAlloc(&bounce_raw, num_slots * slot_bytes, cudaHostAllocDefault) != cudaSuccess) {
        return false;
    }
    auto* bounce_base = static_cast<uint8_t*>(bounce_raw);

    struct SlotState {
        bool               busy   = false;
        uint64_t           req_id = 0ULL;
        int32_t            exp_id = -1;
        ExpertBounceLayout layout{};
    };
    std::vector<SlotState> slots(num_slots);

    size_t next_idx  = 0ULL;
    size_t completed = 0ULL;
    bool   ok        = true;

    while (completed < unique_expert_ids.size()) {
        // Submit vao cac khe trong
        for (size_t s = 0; s < num_slots && next_idx < unique_expert_ids.size(); ++s) {
            if (!slots[s].busy) {
                const int32_t eid = unique_expert_ids[next_idx++];
                ExpertKey key{ static_cast<uint16_t>(layer_idx), static_cast<uint16_t>(eid) };
                ExpertBounceLayout layout{};
                const uint64_t req = streamer.submit_expert_async(
                    key, bounce_base + s * slot_bytes, slot_bytes, layout
                );
                if (req == 0ULL) {
                    ok = false;
                    break;
                }
                slots[s].busy   = true;
                slots[s].req_id = req;
                slots[s].exp_id = eid;
                slots[s].layout = layout;
            }
        }
        if (!ok) break;

        uint64_t  done_req = 0ULL;
        ExpertKey done_key{};
        if (!streamer.poll_completed(done_req, done_key, 5000U)) {
            ok = false;
            break;
        }

        bool matched = false;
        for (size_t s = 0; s < num_slots; ++s) {
            if (slots[s].busy && slots[s].req_id == done_req) {
                const uint8_t* base = bounce_base + s * slot_bytes;
                const auto&    lay  = slots[s].layout;
                auto&          dst  = out_experts[slots[s].exp_id];
                dst.gate.assign(base + lay.off_gate, base + lay.off_gate + lay.bytes_gate);
                dst.up.assign(base + lay.off_up,     base + lay.off_up   + lay.bytes_up);
                dst.down.assign(base + lay.off_down, base + lay.off_down + lay.bytes_down);
                slots[s].busy = false;
                ++completed;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ok = false;
            break;
        }
    }

    cudaFreeHost(bounce_raw);
    return ok;
}

template <typename T>
std::vector<T> download_device_vec(const T* d_ptr, size_t count, cudaStream_t stream) {
    std::vector<T> out(count);
    if (count > 0ULL) {
        cudaMemcpyAsync(out.data(), d_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_path = (argc >= 2) ? argv[1] : "D:\\VortexModels\\DeepSeek_V3_671B";

    // Tu dong don file gguf_iq_grids.cu thua neu ton tai tu cac buoc cu
    {
        std::error_code ec;
        const std::filesystem::path stale_cu = "core_engine/src/kernels/gguf_iq_grids.cu";
        if (std::filesystem::exists(stale_cu, ec)) {
            std::filesystem::remove(stale_cu, ec);
        }
    }

    std::printf("================================================================================\n");
    std::printf(" VORTEX-671B CH3 VERIFIER: DeepSeek-V3-0324 Real Weights GPU vs Golden CPU FP32\n");
    std::printf(" Model Path: %s\n", model_path.c_str());
    std::printf("================================================================================\n");

    const auto t_start = std::chrono::steady_clock::now();

    DeepSeekModelIndex index{};
    std::string err;
    if (!DeepSeekGgufLoader::load(model_path, index, err)) {
        std::fprintf(stderr, "[ERROR] DeepSeekGgufLoader::load failed: %s\n", err.c_str());
        return 1;
    }
    const auto& cfg = index.config;
    std::printf("Loaded GGUF: %s | Layers=%u (Dense=%u, MoE=%u) | Hidden=%u | Heads=%u | Experts=%u TopK=%u\n",
                index.model_name.c_str(), cfg.num_layers, cfg.leading_dense_blocks, cfg.num_moe_layers(),
                cfg.hidden_dim, cfg.num_heads, cfg.num_experts, cfg.top_k_experts);
    std::printf("MLA: q_lora=%u kv_lora=%u qk_nope=%u qk_rope=%u v_dim=%u | YaRN factor=%.1f mscale=%.5f scale=%.6f\n",
                cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim,
                cfg.yarn.factor, compute_yarn_mscale(cfg.yarn), compute_mla_softmax_scale(cfg));

    DeepSeekNvmeStreamer streamer;
    if (!streamer.open(index, err)) {
        std::fprintf(stderr, "[ERROR] DeepSeekNvmeStreamer::open failed: %s\n", err.c_str());
        return 1;
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[ERROR] cudaStreamCreate failed.\n");
        return 1;
    }

    constexpr int kMaxTestBatch = 32;
    constexpr int kTestSeqLen   = 64;

    DeepSeekV3LayerKernels kernels;
    if (!kernels.init(cfg, kMaxTestBatch, err)) {
        std::fprintf(stderr, "[ERROR] DeepSeekV3LayerKernels::init failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("DeepSeekV3LayerKernels workspace: %.2f MiB (max_batch=%d)\n",
                static_cast<double>(kernels.workspace_bytes()) / (1024.0 * 1024.0), kMaxTestBatch);

    DeepSeekMlaKvCacheView kv_cache{};
    if (!allocate_mla_kv_cache(cfg, kTestSeqLen, kv_cache, err)) {
        std::fprintf(stderr, "[ERROR] allocate_mla_kv_cache failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("MLA KV Cache allocated: %.2f MiB (layers=%d, seq=%d)\n\n",
                static_cast<double>(kv_cache.total_bytes()) / (1024.0 * 1024.0), kv_cache.num_layers, kv_cache.max_seq_len);

    bool all_pass = true;
    const int hidden_dim = static_cast<int>(cfg.hidden_dim);

    // ========================================================================
    // CHECK 0: token_embd[0..17] (Real Q4_K / quant rows from GGUF)
    // ========================================================================
    std::printf("[CHECK 0] Token Embedding Dequantization (%s)\n", moe_quant_type_name(index.token_embd.quant_type));
    constexpr int kNumSampleTokens = 18;
    const size_t emb_row_bytes = static_cast<size_t>(
        moe_quant_row_bytes(index.token_embd.quant_type, cfg.hidden_dim)
    );
    std::vector<std::vector<float>> real_token_embs(kNumSampleTokens, std::vector<float>(hidden_dim));
    {
        std::vector<uint8_t> raw_row(emb_row_bytes);
        void*  d_raw_row = nullptr;
        float* d_emb_out = nullptr;
        cudaMalloc(&d_raw_row, emb_row_bytes);
        cudaMalloc(&d_emb_out, static_cast<size_t>(hidden_dim) * sizeof(float));

        const int sample_ids[kNumSampleTokens] = {
            0, 1, 2, 10, 42, 100, 256, 512, 1024, 2048, 3000, 4096, 5000, 6000, 7777, 8192, 10000, 12345
        };

        for (int i = 0; i < kNumSampleTokens; ++i) {
            const uint32_t tok_id = static_cast<uint32_t>(sample_ids[i]) % cfg.vocab_size;
            if (!streamer.read_span_sync(index.token_embd, static_cast<uint64_t>(tok_id) * emb_row_bytes, emb_row_bytes, raw_row.data())) {
                std::fprintf(stderr, "[ERROR] Failed reading token_embd[%u]\n", tok_id);
                return 1;
            }
            cpu_dequant_row(index.token_embd.quant_type, raw_row.data(), hidden_dim, real_token_embs[i].data());

            if (i == 0) {
                cudaMemcpyAsync(d_raw_row, raw_row.data(), emb_row_bytes, cudaMemcpyHostToDevice, stream);
                if (!kernels.dequant_single_row_to_fp32(index.token_embd.quant_type, d_raw_row, hidden_dim, d_emb_out, stream)) {
                    std::fprintf(stderr, "[ERROR] dequant_single_row_to_fp32 failed\n");
                    return 1;
                }
                auto gpu_emb0 = download_device_vec(d_emb_out, hidden_dim, stream);
                auto m0 = compare_vectors(real_token_embs[0], gpu_emb0);
                print_metric("token_embd[0] GPU vs CPU FP32", m0, 0.99999, all_pass);
            }
        }
        cudaFree(d_raw_row);
        cudaFree(d_emb_out);
    }

    float* d_hidden = nullptr;
    cudaMalloc(&d_hidden, static_cast<size_t>(kMaxTestBatch) * hidden_dim * sizeof(float));

    // ========================================================================
    // CHECK 1: Layer 0 (Dense) E2E — B=1 Decode (past=0 & past=1) + B=18 TC Prefill
    // ========================================================================
    std::printf("\n[CHECK 1] Layer 0 (Dense FFN 18432 + MLA %s) E2E\n",
                index.layers[0].has_split_kv_b() ? "Split k_b/v_b" : "Fused kv_b");
    {
        LoadedLayerData l0;
        if (!load_single_layer(index, streamer, 0U, l0)) {
            std::fprintf(stderr, "[ERROR] Failed loading Layer 0 weights.\n");
            return 1;
        }
        std::printf("  L0 Quant Types: q_a=%s q_b=%s kv_a=%s kv_b=%s o=%s | gate=%s up=%s down=%s\n",
                    moe_quant_type_name(l0.view.qtype_q_a),
                    moe_quant_type_name(l0.view.qtype_q_b),
                    moe_quant_type_name(l0.view.qtype_kv_a_mqa),
                    moe_quant_type_name(l0.has_split_kv_b ? l0.view.qtype_k_b : l0.view.qtype_kv_b),
                    moe_quant_type_name(l0.view.qtype_attn_o),
                    moe_quant_type_name(l0.view.qtype_ffn_gate),
                    moe_quant_type_name(l0.view.qtype_ffn_up),
                    moe_quant_type_name(l0.view.qtype_ffn_down));

        // --- Check 1A: B=1 Decode across 2 sequential steps (past_len=0, then past_len=1) ---
        CpuMlaKvCache cpu_kv0;
        cpu_kv0.init(kTestSeqLen, static_cast<int>(cfg.kv_lora_rank), static_cast<int>(cfg.qk_rope_head_dim));

        for (int step = 0; step < 2; ++step) {
            std::vector<float> h_cpu = real_token_embs[step];
            cudaMemcpyAsync(d_hidden, h_cpu.data(), static_cast<size_t>(hidden_dim) * sizeof(float), cudaMemcpyHostToDevice, stream);

            if (!kernels.forward_mla_attention(l0.view, d_hidden, kv_cache, 0, step, 1, stream, nullptr)) {
                std::fprintf(stderr, "[ERROR] L0 forward_mla_attention B=1 step=%d failed\n", step);
                return 1;
            }

            CpuMlaDebugOutputs dbg{};
            cpu_forward_mla_attention(cfg, l0, h_cpu, cpu_kv0, step, 1, nullptr, nullptr, dbg);

            if (step == 1) {
                auto gpu_q_full   = download_device_vec(kernels.d_q_full_buf(),   dbg.q_full.size(),   stream);
                auto gpu_q_abs    = download_device_vec(kernels.d_q_abs_buf(),    dbg.q_abs.size(),    stream);
                auto gpu_o_lat    = download_device_vec(kernels.d_o_latent_buf(), dbg.o_latent.size(), stream);
                auto gpu_attn_out = download_device_vec(kernels.d_attn_out_buf(), dbg.attn_out.size(), stream);
                auto gpu_post_mla = download_device_vec(d_hidden, hidden_dim, stream);

                print_metric("L0 B=1(t=1) q_full (YaRN RoPE)", compare_vectors(dbg.q_full,   gpu_q_full),   0.9999, all_pass);
                print_metric("L0 B=1(t=1) q_abs  (W_UK)",      compare_vectors(dbg.q_abs,    gpu_q_abs),    0.9999, all_pass);
                print_metric("L0 B=1(t=1) o_latent (FP8 MLA)", compare_vectors(dbg.o_latent, gpu_o_lat),    0.9990, all_pass);
                print_metric("L0 B=1(t=1) attn_out (W_UV)",    compare_vectors(dbg.attn_out, gpu_attn_out), 0.9990, all_pass);
                print_metric("L0 B=1(t=1) Post-MLA Residual",  compare_vectors(h_cpu,        gpu_post_mla), 0.9990, all_pass);
            }

            if (!kernels.forward_dense_ffn(l0.view, d_hidden, 1, stream)) {
                std::fprintf(stderr, "[ERROR] L0 forward_dense_ffn B=1 step=%d failed\n", step);
                return 1;
            }
            cpu_forward_dense_ffn(cfg, l0, h_cpu, 1);

            if (step == 1) {
                auto gpu_final = download_device_vec(d_hidden, hidden_dim, stream);
                print_metric("L0 B=1(t=1) Dense E2E Final", compare_vectors(h_cpu, gpu_final), 0.9990, all_pass);
            }
        }

        // --- Check 1B: B=18 Tensor Core Prefill (past_len=0) ---
        constexpr int kPrefillB = 18;
        CpuMlaKvCache cpu_kv0_pf;
        cpu_kv0_pf.init(kTestSeqLen, static_cast<int>(cfg.kv_lora_rank), static_cast<int>(cfg.qk_rope_head_dim));

        std::vector<float> h_pf_cpu(static_cast<size_t>(kPrefillB) * hidden_dim);
        for (int b = 0; b < kPrefillB; ++b) {
            std::memcpy(h_pf_cpu.data() + static_cast<size_t>(b) * hidden_dim,
                        real_token_embs[b].data(),
                        static_cast<size_t>(hidden_dim) * sizeof(float));
        }
        cudaMemcpyAsync(d_hidden, h_pf_cpu.data(), h_pf_cpu.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

        if (!kernels.forward_mla_attention(l0.view, d_hidden, kv_cache, 0, 0, kPrefillB, stream, nullptr)) {
            std::fprintf(stderr, "[ERROR] L0 forward_mla_attention B=18 failed\n");
            return 1;
        }
        CpuMlaDebugOutputs dbg_pf{};
        cpu_forward_mla_attention(cfg, l0, h_pf_cpu, cpu_kv0_pf, 0, kPrefillB, nullptr, nullptr, dbg_pf);

        {
            auto gpu_q_abs    = download_device_vec(kernels.d_q_abs_buf(),    dbg_pf.q_abs.size(),    stream);
            auto gpu_o_lat    = download_device_vec(kernels.d_o_latent_buf(), dbg_pf.o_latent.size(), stream);
            auto gpu_attn_out = download_device_vec(kernels.d_attn_out_buf(), dbg_pf.attn_out.size(), stream);
            auto gpu_post_mla = download_device_vec(d_hidden, h_pf_cpu.size(), stream);

            print_metric("L0 B=18 TC q_abs (StridedBatched)", compare_vectors(dbg_pf.q_abs,    gpu_q_abs),    0.9995, all_pass);
            print_metric("L0 B=18 TC o_latent (FP8 MLA)",      compare_vectors(dbg_pf.o_latent, gpu_o_lat),    0.9990, all_pass);
            print_metric("L0 B=18 TC attn_out (StridedBatch)", compare_vectors(dbg_pf.attn_out, gpu_attn_out), 0.9990, all_pass);
            print_metric("L0 B=18 TC Post-MLA Residual",       compare_vectors(h_pf_cpu,        gpu_post_mla), 0.9990, all_pass);
        }

        if (!kernels.forward_dense_ffn(l0.view, d_hidden, kPrefillB, stream)) {
            std::fprintf(stderr, "[ERROR] L0 forward_dense_ffn B=18 failed\n");
            return 1;
        }
        cpu_forward_dense_ffn(cfg, l0, h_pf_cpu, kPrefillB);
        {
            auto gpu_final_pf = download_device_vec(d_hidden, h_pf_cpu.size(), stream);
            print_metric("L0 B=18 TC Dense E2E Final", compare_vectors(h_pf_cpu, gpu_final_pf), 0.9990, all_pass);
        }
    }

    // ========================================================================
    // CHECK 2 & CHECK 3: Layer 3 (MoE dau tien — Super-Weight Routed Experts)
    // ========================================================================
    const uint32_t kMoeLayer = cfg.leading_dense_blocks; // Layer 3
    const auto&    l3_desc   = index.layers[kMoeLayer];
    std::printf("\n[CHECK 2 & 3] Layer %u (MoE First Super-Weight Layer)\n", kMoeLayer);
    {
        LoadedLayerData l3;
        if (!load_single_layer(index, streamer, kMoeLayer, l3)) {
            std::fprintf(stderr, "[ERROR] Failed loading Layer %u weights.\n", kMoeLayer);
            return 1;
        }
        std::printf("  L%u Quant Types: MLA kv_b=%s | Shared=%s/%s/%s | Routed=%s/%s/%s | RouterBias=%s\n",
                    kMoeLayer,
                    moe_quant_type_name(l3.has_split_kv_b ? l3.view.qtype_k_b : l3.view.qtype_kv_b),
                    moe_quant_type_name(l3.view.qtype_ffn_gate),
                    moe_quant_type_name(l3.view.qtype_ffn_up),
                    moe_quant_type_name(l3.view.qtype_ffn_down),
                    moe_quant_type_name(l3_desc.ffn_gate_exps.quant_type),
                    moe_quant_type_name(l3_desc.ffn_up_exps.quant_type),
                    moe_quant_type_name(l3_desc.ffn_down_exps.quant_type),
                    l3_desc.has_router_bias() ? "YES" : "NO");

        // Cap phat 1 khe VRAM de nap tung Routed Expert
        void* d_exp_gate = nullptr;
        void* d_exp_up   = nullptr;
        void* d_exp_down = nullptr;
        cudaMalloc(&d_exp_gate, l3_desc.ffn_gate_exps.expert_slice_bytes);
        cudaMalloc(&d_exp_up,   l3_desc.ffn_up_exps.expert_slice_bytes);
        cudaMalloc(&d_exp_down, l3_desc.ffn_down_exps.expert_slice_bytes);

        // --------------------------------------------------------------------
        // CHECK 2 & CHECK 3A: Layer 3 Decode B=1 (Router + Shared + 8 Routed via IOCP)
        // --------------------------------------------------------------------
        std::printf("  --- Subcheck 3A: Layer %u Decode B=1 (forward_routed_expert_decode1) ---\n", kMoeLayer);
        {
            CpuMlaKvCache cpu_kv3;
            cpu_kv3.init(kTestSeqLen, static_cast<int>(cfg.kv_lora_rank), static_cast<int>(cfg.qk_rope_head_dim));

            std::vector<float> h_cpu = real_token_embs[0];
            cudaMemcpyAsync(d_hidden, h_cpu.data(), static_cast<size_t>(hidden_dim) * sizeof(float), cudaMemcpyHostToDevice, stream);

            if (!kernels.forward_mla_attention(l3.view, d_hidden, kv_cache, static_cast<int>(kMoeLayer), 0, 1, stream, nullptr)) {
                std::fprintf(stderr, "[ERROR] L3 forward_mla_attention B=1 failed\n");
                return 1;
            }
            CpuMlaDebugOutputs dbg3{};
            cpu_forward_mla_attention(cfg, l3, h_cpu, cpu_kv3, 0, 1, nullptr, nullptr, dbg3);
            print_metric("L3 B=1 Post-MLA Residual", compare_vectors(h_cpu, download_device_vec(d_hidden, hidden_dim, stream)), 0.9990, all_pass);

            DeepSeekRouterOutputView router_out{};
            if (!kernels.forward_moe_prep_and_router(l3.view, d_hidden, 1, router_out, stream)) {
                std::fprintf(stderr, "[ERROR] L3 forward_moe_prep_and_router B=1 failed\n");
                return 1;
            }

            std::vector<float> ffn_norm_cpu(hidden_dim);
            cpu_rmsnorm(h_cpu.data(), hidden_dim, l3.h_ffn_norm.data(), ffn_norm_cpu.data(), 1, hidden_dim, cfg.rms_eps);

            std::vector<float>   cpu_logits, cpu_topk_w;
            std::vector<int32_t> cpu_topk_ids;
            cpu_router_group_limited_topk(cfg, l3, ffn_norm_cpu, 1, cpu_logits, cpu_topk_ids, cpu_topk_w);

            auto gpu_logits   = download_device_vec(router_out.d_logits,       cfg.num_experts,   stream);
            auto gpu_topk_ids = download_device_vec(router_out.d_topk_ids,     cfg.top_k_experts, stream);
            auto gpu_topk_w   = download_device_vec(router_out.d_topk_weights, cfg.top_k_experts, stream);

            print_metric("CHECK 2: L3 B=1 Router Logits", compare_vectors(cpu_logits, gpu_logits), 0.9999, all_pass);

            int matched_ids = 0;
            float max_w_err = 0.0f;
            for (uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                if (gpu_topk_ids[k] == cpu_topk_ids[k]) ++matched_ids;
                max_w_err = std::max(max_w_err, std::fabs(gpu_topk_w[k] - cpu_topk_w[k]));
            }
            const bool router_ok = (matched_ids == static_cast<int>(cfg.top_k_experts)) && (max_w_err < 1e-4f);
            if (!router_ok) all_pass = false;
            std::printf("  [%s] CHECK 2: L3 B=1 Group-Limited Top-8 | Matched=%d/%u | MaxWeightErr=%.7f\n",
                        router_ok ? "PASS" : "FAIL", matched_ids, cfg.top_k_experts, max_w_err);
            std::printf("         Top-8 IDs: [");
            for (uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                std::printf("%d(%.4f)%s", gpu_topk_ids[k], gpu_topk_w[k], (k + 1U < cfg.top_k_experts) ? ", " : "");
            }
            std::printf("]\n");

            // Shared Expert
            if (!kernels.forward_shared_expert(l3.view, d_hidden, 1, stream)) {
                std::fprintf(stderr, "[ERROR] L3 forward_shared_expert B=1 failed\n");
                return 1;
            }
            cpu_forward_expert_tokens(
                cfg, l3.view.qtype_ffn_gate, l3.view.qtype_ffn_up, l3.view.qtype_ffn_down,
                l3.h_ffn_gate.data(), l3.h_ffn_up.data(), l3.h_ffn_down.data(),
                ffn_norm_cpu, {0}, {1.0f}, h_cpu
            );
            print_metric("L3 B=1 Post-Shared Expert", compare_vectors(h_cpu, download_device_vec(d_hidden, hidden_dim, stream)), 0.9990, all_pass);

            // Stream dung 8 Routed Experts tu NVMe qua IOCP
            std::map<int32_t, StreamedExpertData> streamed;
            if (!stream_experts_via_iocp(streamer, l3_desc, kMoeLayer, gpu_topk_ids, streamed)) {
                std::fprintf(stderr, "[ERROR] stream_experts_via_iocp failed for L3 B=1\n");
                return 1;
            }

            for (uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                const int32_t eid = gpu_topk_ids[k];
                const float   w   = gpu_topk_w[k];
                const auto&   ed  = streamed.at(eid);

                cudaMemcpyAsync(d_exp_gate, ed.gate.data(), ed.gate.size(), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_exp_up,   ed.up.data(),   ed.up.size(),   cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_exp_down, ed.down.data(), ed.down.size(), cudaMemcpyHostToDevice, stream);

                DsExpertSliceView sv{ d_exp_gate, d_exp_up, d_exp_down };
                if (!kernels.forward_routed_expert_decode1(
                        sv,
                        l3_desc.ffn_gate_exps.quant_type,
                        l3_desc.ffn_up_exps.quant_type,
                        l3_desc.ffn_down_exps.quant_type,
                        w,
                        d_hidden,
                        stream)) {
                    std::fprintf(stderr, "[ERROR] forward_routed_expert_decode1 failed for expert %d\n", eid);
                    return 1;
                }

                cpu_forward_expert_tokens(
                    cfg,
                    l3_desc.ffn_gate_exps.quant_type,
                    l3_desc.ffn_up_exps.quant_type,
                    l3_desc.ffn_down_exps.quant_type,
                    ed.gate.data(), ed.up.data(), ed.down.data(),
                    ffn_norm_cpu, {0}, {cpu_topk_w[k]}, h_cpu
                );
            }

            auto gpu_l3_b1 = download_device_vec(d_hidden, hidden_dim, stream);
            print_metric("CHECK 3A: L3 B=1 MoE Full E2E (8 Exp)", compare_vectors(h_cpu, gpu_l3_b1), 0.9990, all_pass);
        }

        // --------------------------------------------------------------------
        // CHECK 3B: Layer 3 Speculative Tree B=6 + 256-bit Tree Mask
        //           + forward_routed_expert_grouped + compact_deepseek_mla_kv_cache
        // --------------------------------------------------------------------
        std::printf("  --- Subcheck 3B: Layer %u Tree B=6 (256-bit Mask + Grouped MoE + KV Compact) ---\n", kMoeLayer);
        {
            constexpr int kPrefixLen = 2;
            constexpr int kTreeB     = 6;

            CpuMlaKvCache cpu_kv3_tree;
            cpu_kv3_tree.init(kTestSeqLen, static_cast<int>(cfg.kv_lora_rank), static_cast<int>(cfg.qk_rope_head_dim));

            // 1. Nap 2 prefix tokens vao KV Cache tai past_len = 0
            std::vector<float> h_prefix(static_cast<size_t>(kPrefixLen) * hidden_dim);
            for (int b = 0; b < kPrefixLen; ++b) {
                std::memcpy(h_prefix.data() + static_cast<size_t>(b) * hidden_dim,
                            real_token_embs[b].data(),
                            static_cast<size_t>(hidden_dim) * sizeof(float));
            }
            cudaMemcpyAsync(d_hidden, h_prefix.data(), h_prefix.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (!kernels.forward_mla_attention(l3.view, d_hidden, kv_cache, static_cast<int>(kMoeLayer), 0, kPrefixLen, stream, nullptr)) {
                std::fprintf(stderr, "[ERROR] L3 prefix MLA failed\n");
                return 1;
            }
            CpuMlaDebugOutputs dbg_pre{};
            cpu_forward_mla_attention(cfg, l3, h_prefix, cpu_kv3_tree, 0, kPrefixLen, nullptr, nullptr, dbg_pre);

            // 2. Xay dung Speculative Tree 6 nut tai base_past_len = 2:
            //    Node 0 (depth 0, parent=-1)
            //    Node 1 (depth 1, parent=0), Node 2 (depth 1, parent=0)
            //    Node 3 (depth 2, parent=1), Node 4 (depth 2, parent=2)
            //    Node 5 (depth 3, parent=3)
            const std::vector<int32_t> h_pos_ids = {
                kPrefixLen + 0, kPrefixLen + 1, kPrefixLen + 1,
                kPrefixLen + 2, kPrefixLen + 2, kPrefixLen + 3
            };
            std::vector<uint64_t> h_tree_mask(static_cast<size_t>(kTreeB) * kDsTreeMaskWords, 0ULL);
            auto set_anc = [&](int node, std::initializer_list<int> ancs) {
                for (int a : ancs) {
                    h_tree_mask[static_cast<size_t>(node) * kDsTreeMaskWords + (a >> 6)] |= (1ULL << (a & 63));
                }
            };
            set_anc(0, {0});
            set_anc(1, {0, 1});
            set_anc(2, {0, 2});
            set_anc(3, {0, 1, 3});
            set_anc(4, {0, 2, 4});
            set_anc(5, {0, 1, 3, 5});

            int32_t*  d_pos_ids   = nullptr;
            uint64_t* d_tree_mask = nullptr;
            cudaMalloc(&d_pos_ids,   h_pos_ids.size() * sizeof(int32_t));
            cudaMalloc(&d_tree_mask, h_tree_mask.size() * sizeof(uint64_t));
            cudaMemcpyAsync(d_pos_ids,   h_pos_ids.data(),   h_pos_ids.size() * sizeof(int32_t),   cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_tree_mask, h_tree_mask.data(), h_tree_mask.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);

            DeepSeekTreeAttentionMeta tree_meta{ d_pos_ids, d_tree_mask };

            std::vector<float> h_tree_cpu(static_cast<size_t>(kTreeB) * hidden_dim);
            for (int b = 0; b < kTreeB; ++b) {
                std::memcpy(h_tree_cpu.data() + static_cast<size_t>(b) * hidden_dim,
                            real_token_embs[kPrefixLen + b].data(),
                            static_cast<size_t>(hidden_dim) * sizeof(float));
            }
            cudaMemcpyAsync(d_hidden, h_tree_cpu.data(), h_tree_cpu.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

            if (!kernels.forward_mla_attention(
                    l3.view, d_hidden, kv_cache, static_cast<int>(kMoeLayer), kPrefixLen, kTreeB, stream, &tree_meta)) {
                std::fprintf(stderr, "[ERROR] L3 tree forward_mla_attention B=6 failed\n");
                return 1;
            }
            CpuMlaDebugOutputs dbg_tree{};
            cpu_forward_mla_attention(cfg, l3, h_tree_cpu, cpu_kv3_tree, kPrefixLen, kTreeB, &h_pos_ids, &h_tree_mask, dbg_tree);
            print_metric("L3 Tree B=6 Post-MLA (256b Mask)",
                         compare_vectors(h_tree_cpu, download_device_vec(d_hidden, h_tree_cpu.size(), stream)),
                         0.9990, all_pass);

            // 3. Router B=6
            DeepSeekRouterOutputView router_out{};
            if (!kernels.forward_moe_prep_and_router(l3.view, d_hidden, kTreeB, router_out, stream)) {
                std::fprintf(stderr, "[ERROR] L3 tree router B=6 failed\n");
                return 1;
            }
            std::vector<float> ffn_norm_tree(static_cast<size_t>(kTreeB) * hidden_dim);
            cpu_rmsnorm(h_tree_cpu.data(), hidden_dim, l3.h_ffn_norm.data(), ffn_norm_tree.data(), kTreeB, hidden_dim, cfg.rms_eps);

            std::vector<float>   cpu_logits, cpu_topk_w;
            std::vector<int32_t> cpu_topk_ids;
            cpu_router_group_limited_topk(cfg, l3, ffn_norm_tree, kTreeB, cpu_logits, cpu_topk_ids, cpu_topk_w);

            auto gpu_topk_ids = download_device_vec(router_out.d_topk_ids,     static_cast<size_t>(kTreeB) * cfg.top_k_experts, stream);
            auto gpu_topk_w   = download_device_vec(router_out.d_topk_weights, static_cast<size_t>(kTreeB) * cfg.top_k_experts, stream);

            int matched_all = 0;
            float max_w_err_b6 = 0.0f;
            const int total_pairs = kTreeB * static_cast<int>(cfg.top_k_experts);
            for (int i = 0; i < total_pairs; ++i) {
                if (gpu_topk_ids[i] == cpu_topk_ids[i]) ++matched_all;
                max_w_err_b6 = std::max(max_w_err_b6, std::fabs(gpu_topk_w[i] - cpu_topk_w[i]));
            }
            const bool router_b6_ok = (matched_all == total_pairs) && (max_w_err_b6 < 1e-4f);
            if (!router_b6_ok) all_pass = false;
            std::printf("  [%s] L3 Tree B=6 Router Top-8 Match        | Matched=%d/%d | MaxWeightErr=%.7f\n",
                        router_b6_ok ? "PASS" : "FAIL", matched_all, total_pairs, max_w_err_b6);

            // 4. Shared Expert B=6
            if (!kernels.forward_shared_expert(l3.view, d_hidden, kTreeB, stream)) {
                std::fprintf(stderr, "[ERROR] L3 tree shared expert B=6 failed\n");
                return 1;
            }
            cpu_forward_expert_tokens(
                cfg, l3.view.qtype_ffn_gate, l3.view.qtype_ffn_up, l3.view.qtype_ffn_down,
                l3.h_ffn_gate.data(), l3.h_ffn_up.data(), l3.h_ffn_down.data(),
                ffn_norm_tree, {0, 1, 2, 3, 4, 5}, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, h_tree_cpu
            );

            // 5. Gom nhom theo unique expert_id va stream qua IOCP -> forward_routed_expert_grouped
            struct GroupedRoute {
                std::vector<int32_t> tok_ids;
                std::vector<float>   gpu_ws;
                std::vector<float>   cpu_ws;
            };
            std::map<int32_t, GroupedRoute> groups;
            for (int b = 0; b < kTreeB; ++b) {
                for (uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                    const size_t  idx = static_cast<size_t>(b) * cfg.top_k_experts + k;
                    const int32_t eid = gpu_topk_ids[idx];
                    auto& g = groups[eid];
                    g.tok_ids.push_back(b);
                    g.gpu_ws.push_back(gpu_topk_w[idx]);
                    g.cpu_ws.push_back(cpu_topk_w[idx]);
                }
            }

            std::vector<int32_t> unique_eids;
            unique_eids.reserve(groups.size());
            for (const auto& kv : groups) {
                unique_eids.push_back(kv.first);
            }

            std::map<int32_t, StreamedExpertData> streamed_tree;
            if (!stream_experts_via_iocp(streamer, l3_desc, kMoeLayer, unique_eids, streamed_tree)) {
                std::fprintf(stderr, "[ERROR] stream_experts_via_iocp failed for L3 Tree B=6\n");
                return 1;
            }

            int32_t* d_tok_idx = nullptr;
            float*   d_tok_w   = nullptr;
            cudaMalloc(&d_tok_idx, static_cast<size_t>(kTreeB) * sizeof(int32_t));
            cudaMalloc(&d_tok_w,   static_cast<size_t>(kTreeB) * sizeof(float));

            for (const auto& kv : groups) {
                const int32_t eid = kv.first;
                const auto&   gr  = kv.second;
                const auto&   ed  = streamed_tree.at(eid);
                const int     m   = static_cast<int>(gr.tok_ids.size());

                cudaMemcpyAsync(d_exp_gate, ed.gate.data(), ed.gate.size(), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_exp_up,   ed.up.data(),   ed.up.size(),   cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_exp_down, ed.down.data(), ed.down.size(), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_tok_idx,  gr.tok_ids.data(), static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_tok_w,    gr.gpu_ws.data(),  static_cast<size_t>(m) * sizeof(float),   cudaMemcpyHostToDevice, stream);

                DsExpertSliceView sv{ d_exp_gate, d_exp_up, d_exp_down };
                if (!kernels.forward_routed_expert_grouped(
                        sv,
                        l3_desc.ffn_gate_exps.quant_type,
                        l3_desc.ffn_up_exps.quant_type,
                        l3_desc.ffn_down_exps.quant_type,
                        d_tok_idx,
                        d_tok_w,
                        m,
                        d_hidden,
                        stream)) {
                    std::fprintf(stderr, "[ERROR] forward_routed_expert_grouped failed for expert %d\n", eid);
                    return 1;
                }

                cpu_forward_expert_tokens(
                    cfg,
                    l3_desc.ffn_gate_exps.quant_type,
                    l3_desc.ffn_up_exps.quant_type,
                    l3_desc.ffn_down_exps.quant_type,
                    ed.gate.data(), ed.up.data(), ed.down.data(),
                    ffn_norm_tree, gr.tok_ids, gr.cpu_ws, h_tree_cpu
                );
            }

            auto gpu_tree_final = download_device_vec(d_hidden, h_tree_cpu.size(), stream);
            print_metric("CHECK 3B: L3 Tree B=6 Grouped MoE E2E",
                         compare_vectors(h_tree_cpu, gpu_tree_final),
                         0.9990, all_pass);

            // 6. Kiem dinh compact_deepseek_mla_kv_cache (nhanh thang cuoc {0, 1, 3, 5})
            const std::vector<int32_t> accepted_nodes = {0, 1, 3, 5};
            const int num_accepted = static_cast<int>(accepted_nodes.size());

            const size_t l3_base_slot = static_cast<size_t>(kMoeLayer) * kv_cache.max_seq_len + kPrefixLen;
            const size_t c_bytes_tree = static_cast<size_t>(kTreeB) * kv_cache.kv_lora_rank;
            const size_t s_bytes_tree = static_cast<size_t>(kTreeB) * sizeof(uint16_t);
            const size_t k_bytes_tree = static_cast<size_t>(kTreeB) * kv_cache.qk_rope_head_dim * sizeof(uint16_t);

            std::vector<uint8_t> pre_c(c_bytes_tree), pre_s(s_bytes_tree), pre_k(k_bytes_tree);
            cudaMemcpyAsync(pre_c.data(), reinterpret_cast<const uint8_t*>(kv_cache.c_kv_fp8 + l3_base_slot * kv_cache.kv_lora_rank), c_bytes_tree, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(pre_s.data(), reinterpret_cast<const uint8_t*>(kv_cache.c_kv_scales + l3_base_slot), s_bytes_tree, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(pre_k.data(), reinterpret_cast<const uint8_t*>(kv_cache.k_pe_fp16 + l3_base_slot * kv_cache.qk_rope_head_dim), k_bytes_tree, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            int32_t* d_accepted = nullptr;
            cudaMalloc(&d_accepted, accepted_nodes.size() * sizeof(int32_t));
            cudaMemcpyAsync(d_accepted, accepted_nodes.data(), accepted_nodes.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

            if (!compact_deepseek_mla_kv_cache(kv_cache, kPrefixLen, d_accepted, num_accepted, stream)) {
                std::fprintf(stderr, "[ERROR] compact_deepseek_mla_kv_cache failed\n");
                return 1;
            }
            cpu_kv3_tree.compact(kPrefixLen, accepted_nodes);

            std::vector<uint8_t> post_c(static_cast<size_t>(num_accepted) * kv_cache.kv_lora_rank);
            std::vector<uint8_t> post_s(static_cast<size_t>(num_accepted) * sizeof(uint16_t));
            std::vector<uint8_t> post_k(static_cast<size_t>(num_accepted) * kv_cache.qk_rope_head_dim * sizeof(uint16_t));
            cudaMemcpyAsync(post_c.data(), reinterpret_cast<const uint8_t*>(kv_cache.c_kv_fp8 + l3_base_slot * kv_cache.kv_lora_rank), post_c.size(), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(post_s.data(), reinterpret_cast<const uint8_t*>(kv_cache.c_kv_scales + l3_base_slot), post_s.size(), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(post_k.data(), reinterpret_cast<const uint8_t*>(kv_cache.k_pe_fp16 + l3_base_slot * kv_cache.qk_rope_head_dim), post_k.size(), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            bool compact_bit_exact = true;
            for (int i = 0; i < num_accepted; ++i) {
                const int src = accepted_nodes[i];
                if (std::memcmp(post_c.data() + static_cast<size_t>(i) * kv_cache.kv_lora_rank,
                                pre_c.data()  + static_cast<size_t>(src) * kv_cache.kv_lora_rank,
                                static_cast<size_t>(kv_cache.kv_lora_rank)) != 0 ||
                    std::memcmp(post_s.data() + static_cast<size_t>(i) * sizeof(uint16_t),
                                pre_s.data()  + static_cast<size_t>(src) * sizeof(uint16_t),
                                sizeof(uint16_t)) != 0 ||
                    std::memcmp(post_k.data() + static_cast<size_t>(i) * kv_cache.qk_rope_head_dim * sizeof(uint16_t),
                                pre_k.data()  + static_cast<size_t>(src) * kv_cache.qk_rope_head_dim * sizeof(uint16_t),
                                static_cast<size_t>(kv_cache.qk_rope_head_dim) * sizeof(uint16_t)) != 0) {
                    compact_bit_exact = false;
                    break;
                }
            }
            if (!compact_bit_exact) all_pass = false;
            std::printf("  [%s] L3 MLA KV Compact Bit-Exact ({0,1,3,5}) | BitExact=%s (UniqueExps=%zu)\n",
                        compact_bit_exact ? "PASS" : "FAIL",
                        compact_bit_exact ? "TRUE" : "FALSE",
                        unique_eids.size());

            // 7. Chay tiep 1 buoc Decode B=1 tai past_len = 2 + 4 = 6 tren KV Cache da nen
            std::vector<float> h_next_cpu = real_token_embs[10];
            cudaMemcpyAsync(d_hidden, h_next_cpu.data(), static_cast<size_t>(hidden_dim) * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (!kernels.forward_mla_attention(
                    l3.view, d_hidden, kv_cache, static_cast<int>(kMoeLayer), kPrefixLen + num_accepted, 1, stream, nullptr)) {
                std::fprintf(stderr, "[ERROR] Post-compact MLA decode failed\n");
                return 1;
            }
            CpuMlaDebugOutputs dbg_next{};
            cpu_forward_mla_attention(cfg, l3, h_next_cpu, cpu_kv3_tree, kPrefixLen + num_accepted, 1, nullptr, nullptr, dbg_next);
            print_metric("L3 Post-Compact Decode(t=6) MLA",
                         compare_vectors(h_next_cpu, download_device_vec(d_hidden, hidden_dim, stream)),
                         0.9990, all_pass);

            cudaFree(d_accepted);
            cudaFree(d_tok_idx);
            cudaFree(d_tok_w);
            cudaFree(d_pos_ids);
            cudaFree(d_tree_mask);
        }

        cudaFree(d_exp_gate);
        cudaFree(d_exp_up);
        cudaFree(d_exp_down);
    }

    cudaFree(d_hidden);
    free_mla_kv_cache(kv_cache);
    kernels.free_workspace();
    vortex::kernels::release_iq_grids_device();
    cudaStreamDestroy(stream);
    streamer.close();

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n================================================================================\n");
    std::printf(" CH3 VERIFICATION RESULT: %s (Elapsed: %.2f s)\n", all_pass ? "ALL CHECKS PASSED" : "FAILED", elapsed_s);
    std::printf("================================================================================\n");

    return all_pass ? 0 : 1;
}





