#include "vortex_contracts.h"
#include "vortex_format.h"
#include "kernels/gguf_iq_grids.cuh"
#include "kernels/gguf_quants.cuh"
#include "kernels/layer_executor.hpp"
#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace vortex;
using namespace vortex::kernels;
using namespace vortex::tokenizer;

namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747U;
enum GgufMetaType : uint32_t {
    MT_UINT8 = 0, MT_INT8 = 1, MT_UINT16 = 2, MT_INT16 = 3,
    MT_UINT32 = 4, MT_INT32 = 5, MT_FLOAT32 = 6, MT_BOOL = 7,
    MT_STRING = 8, MT_ARRAY = 9, MT_UINT64 = 10, MT_INT64 = 11, MT_FLOAT64 = 12
};

inline uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { uint32_t m = mant, e = 113U; while ((m & 0x0400U) == 0) { m <<= 1; --e; } bits = sign | (e << 23) | ((m & 0x03FFU) << 13); }
    } else if (exp == 31U) bits = sign | 0x7F800000U | (mant << 13);
    else bits = sign | ((exp + 112U) << 23) | (mant << 13);
    float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
}

void dequant_row_all(uint32_t t, const uint8_t* src, float* y, int k) {
    if (t == kQuantF32) { std::memcpy(y, src, static_cast<size_t>(k) * 4); return; }
    if (t == kQuantF16) {
        for (int i = 0; i < k; ++i) y[i] = fp16_to_fp32(load_u16_le(src + static_cast<size_t>(i) * 2ULL));
        return;
    }
    if (t == kQuantQ8_0) {
        const auto* x = reinterpret_cast<const block_q8_0*>(src);
        for (int i = 0; i < k / 32; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d = fp16_to_fp32(rd);
            for (int l = 0; l < 32; ++l) *y++ = d * static_cast<float>(x[i].qs[l]);
        }
        return;
    }
    if (t == kQuantIQ4_NL) {
        const IqGridTablePtrs& g = get_iq_grids_host();
        for (int i = 0; i < k / 32; ++i) {
            const uint8_t* sp = src + static_cast<size_t>(i) * sizeof(block_iq4_nl);
            const float d = fp16_to_fp32(load_u16_le(sp));
            for (int l = 0; l < 16; ++l) {
                y[l]      = d * static_cast<float>(g.kvalues_iq4nl[sp[2 + l] & 0x0FU]);
                y[l + 16] = d * static_cast<float>(g.kvalues_iq4nl[sp[2 + l] >> 4]);
            }
            y += 32;
        }
        return;
    }

    const int nb = k / QK_K;
    if (t == kQuantQ2_K) {
        const auto* x = reinterpret_cast<const block_q2_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32(dm[0]), dmin = fp16_to_fp32(dm[1]);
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
    } else if (t == kQuantQ3_K) {
        const auto* x = reinterpret_cast<const block_q3_K*>(src);
        constexpr uint32_t km1 = 0x03030303U, km2 = 0x0f0f0f0fU;
        for (int i = 0; i < nb; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d_all = fp16_to_fp32(rd);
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
    } else if (t == kQuantQ4_K) {
        const auto* x = reinterpret_cast<const block_q4_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32(dm[0]), dmin = fp16_to_fp32(dm[1]);
            const uint8_t* q = x[i].qs; int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is, x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, x[i].scales, sc, m); const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xFU) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                q += 32; is += 2;
            }
        }
    } else if (t == kQuantQ5_K) {
        const auto* x = reinterpret_cast<const block_q5_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t dm[2]{}; std::memcpy(dm, &x[i].dm, 4);
            const float d = fp16_to_fp32(dm[0]), dmin = fp16_to_fp32(dm[1]);
            const uint8_t* ql = x[i].qs; const uint8_t* qh = x[i].qh;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is, x[i].scales, sc, m); const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, x[i].scales, sc, m); const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xFU) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 = static_cast<uint8_t>(u1 << 2); u2 = static_cast<uint8_t>(u2 << 2);
            }
        }
    } else if (t == kQuantQ6_K) {
        const auto* x = reinterpret_cast<const block_q6_K*>(src);
        for (int i = 0; i < nb; ++i) {
            uint16_t rd = 0; std::memcpy(&rd, &x[i].d, 2);
            const float d = fp16_to_fp32(rd);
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
    } else if (t == kQuantIQ1_M) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        constexpr float kIq1Delta = 0.125f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq1_m);
            const uint16_t sc[4] = { load_u16_le(bp + 48), load_u16_le(bp + 50), load_u16_le(bp + 52), load_u16_le(bp + 54) };
            const uint16_t d_bits = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
            const float d = fp16_to_fp32(d_bits);
            for (int tid = 0; tid < QK_K; ++tid) {
                const int ib64 = tid >> 6, sub16 = (tid >> 4) & 3, g = tid >> 3, j = tid & 7;
                const float dl = d * static_cast<float>(2U * ((sc[ib64] >> (3 * sub16)) & 7U) + 1U);
                const uint8_t qh_b = bp[32 + (g >> 1)];
                const uint8_t nib  = (g & 1) ? static_cast<uint8_t>(qh_b >> 4) : static_cast<uint8_t>(qh_b & 0x0FU);
                const float delta  = (nib & 8U) ? -kIq1Delta : kIq1Delta;
                const uint32_t gidx = static_cast<uint32_t>(bp[g]) | ((static_cast<uint32_t>(nib) & 7U) << 8);
                const int8_t gv = static_cast<int8_t>((grids.iq1s_grid[gidx] >> (j * 8)) & 0xFFU);
                *y++ = dl * (static_cast<float>(gv) + delta);
            }
        }
    } else if (t == kQuantIQ1_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        constexpr float kIq1Delta = 0.125f;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq1_s);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = load_u16_le(bp + 34 + ib * 2);
                const float dl = d * static_cast<float>(2U * ((qh >> 12) & 7U) + 1U);
                const float delta = (qh & 0x8000U) ? -kIq1Delta : kIq1Delta;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = static_cast<uint32_t>(bp[2 + ib * 4 + l]) | (((qh >> (3 * l)) & 7U) << 8);
                    const uint64_t g64  = grids.iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) *y++ = dl * (static_cast<float>(static_cast<int8_t>((g64 >> (j * 8)) & 0xFFU)) + delta);
                }
            }
        }
    } else if (t == kQuantIQ2_XXS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_xxs);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* sp = bp + 2 + ib * 8;
                const uint32_t aux1 = load_u32_le(sp + 4);
                const float dl = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = grids.ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
                    const uint64_t g64  = grids.iq2xxs_grid[sp[l]];
                    for (int j = 0; j < 8; ++j) {
                        *y++ = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (t == kQuantIQ2_XS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_xs);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[66 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0FU)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4))    * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const uint16_t q16 = load_u16_le(bp + 2 + (ib * 4 + l) * 2);
                    const uint64_t g64 = grids.iq2xs_grid[q16 & 511U];
                    const uint8_t signs = grids.ksigns_iq2xs[q16 >> 9];
                    for (int j = 0; j < 8; ++j) {
                        *y++ = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (t == kQuantIQ2_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq2_s);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[74 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0FU)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4))    * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const int g = ib * 4 + l;
                    const uint32_t gidx = static_cast<uint32_t>(bp[2 + g]) | (((static_cast<uint32_t>(bp[66 + ib]) >> (2 * l)) & 3U) << 8);
                    const uint8_t signs = bp[2 + 32 + g];
                    const uint64_t g64  = grids.iq2s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        *y++ = dl * static_cast<float>((g64 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (t == kQuantIQ3_XXS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq3_xxs);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = load_u32_le(bp + 2 + 64 + ib * 4);
                const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = grids.ksigns_iq2xs[(aux >> (7 * l)) & 127U];
                    const uint32_t g0 = grids.iq3xxs_grid[bp[2 + ib * 8 + l * 2 + 0]];
                    const uint32_t g1 = grids.iq3xxs_grid[bp[2 + ib * 8 + l * 2 + 1]];
                    for (int j = 0; j < 4; ++j) *y++ = dl * static_cast<float>((g0 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    for (int j = 0; j < 4; ++j) *y++ = dl * static_cast<float>((g1 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
            }
        }
    } else if (t == kQuantIQ3_S) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq3_s);
            const float d = fp16_to_fp32(load_u16_le(bp));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc_b = bp[106 + (ib >> 1)];
                const uint8_t sc4 = (ib & 1) ? static_cast<uint8_t>(sc_b >> 4) : static_cast<uint8_t>(sc_b & 0x0FU);
                const float dl = d * static_cast<float>(1U + 2U * sc4);
                for (int l = 0; l < 4; ++l) {
                    const int k0 = 2 * l, k1 = 2 * l + 1;
                    const uint32_t idx0 = static_cast<uint32_t>(bp[2 + ib * 8 + k0]) | (((static_cast<uint32_t>(bp[66 + ib]) >> k0) & 1U) << 8);
                    const uint32_t idx1 = static_cast<uint32_t>(bp[2 + ib * 8 + k1]) | (((static_cast<uint32_t>(bp[66 + ib]) >> k1) & 1U) << 8);
                    const uint32_t g0 = grids.iq3s_grid[idx0], g1 = grids.iq3s_grid[idx1];
                    const uint8_t signs = bp[74 + ib * 4 + l];
                    for (int j = 0; j < 4; ++j) *y++ = dl * static_cast<float>((g0 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    for (int j = 0; j < 4; ++j) *y++ = dl * static_cast<float>((g1 >> (j * 8)) & 0xFFU) * ((signs & grids.kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
            }
        }
    } else if (t == kQuantIQ4_XS) {
        const IqGridTablePtrs& grids = get_iq_grids_host();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bp = src + static_cast<size_t>(i) * sizeof(block_iq4_xs);
            const float d = fp16_to_fp32(load_u16_le(bp));
            const uint16_t sh = load_u16_le(bp + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sl = bp[4 + (ib >> 1)];
                const int ls = static_cast<int>(((ib & 1) ? (sl >> 4) : (sl & 0x0FU)) | (((sh >> (2 * ib)) & 3U) << 4));
                const float dl = d * static_cast<float>(ls - 32);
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

class BufReader {
public:
    explicit BufReader(HANDLE h) : h_(h), buf_(4ULL * 1024ULL * 1024ULL), pos_(0), len_(0), fpos_(0) {}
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

bool read_at(HANDLE h, uint64_t off, void* dst, size_t bytes) {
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

struct TensorInfo {
    uint32_t n_dims = 0;
    uint64_t dims[4]{};
    uint32_t type = 0;
    uint64_t rel_offset = 0;
    size_t   total_bytes() const {
        uint64_t elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) elems *= dims[d];
        const size_t be = ggml_type_block_elems(type);
        const size_t bb = ggml_type_block_bytes(type);
        return (be > 0 && bb > 0) ? static_cast<size_t>((elems / be) * bb) : 0ULL;
    }
};

struct RawTensor { uint32_t type = 0; int rows = 0; int cols = 0; std::vector<uint8_t> data; };

RawTensor load_raw(HANDLE h, uint64_t data_off, const TensorInfo& ti) {
    RawTensor rt{};
    rt.type = ti.type;
    rt.cols = static_cast<int>(ti.dims[0]);
    rt.rows = (ti.n_dims >= 2) ? static_cast<int>(ti.dims[1]) : 1;
    const size_t rb = ggml_type_row_bytes(rt.type, rt.cols);
    rt.data.resize(static_cast<size_t>(rt.rows) * rb);
    read_at(h, data_off + ti.rel_offset, rt.data.data(), rt.data.size());
    return rt;
}

void cpu_rmsnorm(const float* x, const float* w, float* y, int B, int dim) {
    for (int b = 0; b < B; ++b) {
        const float* xr = x + static_cast<size_t>(b) * dim; float* yr = y + static_cast<size_t>(b) * dim;
        double sq = 0.0; for (int i = 0; i < dim; ++i) sq += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim) + kRmsEps);
        for (int i = 0; i < dim; ++i) yr[i] = xr[i] * inv * w[i];
    }
}

void cpu_matmul(const RawTensor& W, const float* X, float* Y, int B, bool add_res) {
    const int rows = W.rows, cols = W.cols;
    const size_t rb = ggml_type_row_bytes(W.type, cols);
    const uint32_t nt = std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (uint32_t tid = 0; tid < nt; ++tid) {
        pool.emplace_back([&, tid, nt]() {
            std::vector<float> wr(static_cast<size_t>(cols));
            for (int r = static_cast<int>(tid); r < rows; r += static_cast<int>(nt)) {
                dequant_row_all(W.type, W.data.data() + static_cast<size_t>(r) * rb, wr.data(), cols);
                for (int b = 0; b < B; ++b) {
                    const float* xb = X + static_cast<size_t>(b) * cols;
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) acc += static_cast<double>(wr[static_cast<size_t>(c)]) * xb[c];
                    const size_t idx = static_cast<size_t>(b) * rows + r;
                    if (add_res) Y[idx] += static_cast<float>(acc); else Y[idx] = static_cast<float>(acc);
                }
            }
        });
    }
    for (auto& t : pool) t.join();
}

void cpu_rope(float* vec, int B, int n_heads, int head_dim, const std::vector<float>& rf) {
    for (int b = 0; b < B; ++b) for (int h = 0; h < n_heads; ++h) {
        float* v = vec + (static_cast<size_t>(b) * n_heads + h) * head_dim;
        for (int p = 0; p < head_dim / 2; ++p) {
            const float freq = (1.0f / std::pow(kRopeTheta, static_cast<float>(2 * p) / head_dim)) / rf[static_cast<size_t>(p)];
            const float c = std::cos(b * freq), s = std::sin(b * freq);
            const float x0 = v[2 * p], x1 = v[2 * p + 1];
            v[2 * p] = x0 * c - x1 * s; v[2 * p + 1] = x0 * s + x1 * c;
        }
    }
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

inline uint32_t align_up_256_u32(uint32_t v) { return (v + 255U) & ~255U; }
inline size_t   align_up_4096_sz(size_t v)   { return (v + 4095ULL) & ~4095ULL; }

std::wstring utf8_to_wide(const char* s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

} // namespace

int main(int argc, char** argv) {
    const std::wstring gguf_path = (argc >= 2)
        ? utf8_to_wide(argv[1])
        : L"D:\\VortexModels\\Llama-3.3-70B-Instruct-IQ1_M.gguf";
    const std::wstring tok_path  = (argc >= 3)
        ? utf8_to_wide(argv[2])
        : L"C:\\Vortex70B\\models\\tokenizer_llama3.vtx";

    HANDLE h_g = CreateFileW(gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_g == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "FAIL: Khong mo duoc file GGUF: %ls\n", gguf_path.c_str());
        return 1;
    }

    BufReader r(h_g);
    uint32_t magic = 0, ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (!r.val(magic) || !r.val(ver) || !r.val(n_tensors) || !r.val(n_kv) || magic != GGUF_MAGIC) {
        CloseHandle(h_g); return 1;
    }
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key; uint32_t vt = 0; r.str(key); r.val(vt);
        if (key == "general.alignment" && vt == MT_UINT32) r.val(alignment);
        else skip_meta(r, vt);
    }

    std::unordered_map<std::string, TensorInfo> tensors;
    std::map<uint32_t, int> hist;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name; TensorInfo ti{};
        r.str(name); r.val(ti.n_dims);
        for (uint32_t d = 0; d < ti.n_dims; ++d) r.val(ti.dims[d]);
        r.val(ti.type); r.val(ti.rel_offset);
        hist[ti.type]++;
        tensors[name] = ti;
    }
    const uint64_t align    = std::max<uint32_t>(alignment, 32U);
    const uint64_t data_off = (r.tell() + align - 1ULL) & ~(align - 1ULL);

    std::printf("========================================================================\n");
    std::printf("  VERIFY LAYER 0 NATIVE K+IQ QUANTS (%ls)\n", gguf_path.c_str());
    std::printf("========================================================================\n");
    std::printf("  Histogram ggml_type (%llu tensors): ", n_tensors);
    bool all_supported = true;
    for (const auto& [tp, cnt] : hist) {
        std::printf("%s(%u)=%d  ", ggml_type_name(tp), tp, cnt);
        if (ggml_type_block_elems(tp) == 0ULL) all_supported = false;
    }
    std::printf("\n");
    if (!all_supported) {
        std::fprintf(stderr, "FAIL: File GGUF chua kieu ggml_type chua duoc ho tro!\n");
        CloseHandle(h_g); return 1;
    }

    // Quet kich thuoc max layer qua toan bo 80 layers
    size_t max_layer_sz = 0, min_layer_sz = SIZE_MAX, sum_layer_sz = 0;
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        uint32_t sz = 0;
        sz = align_up_256_u32(sz + static_cast<uint32_t>(kHiddenDim * 4));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(kHiddenDim * 4));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "attn_q.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "attn_k.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "attn_v.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "attn_output.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "ffn_gate.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "ffn_up.weight").total_bytes()));
        sz = align_up_256_u32(sz + static_cast<uint32_t>(tensors.at(p + "ffn_down.weight").total_bytes()));
        const size_t aligned_sz = align_up_4096_sz(sz);
        max_layer_sz = std::max(max_layer_sz, aligned_sz);
        min_layer_sz = std::min(min_layer_sz, aligned_sz);
        sum_layer_sz += aligned_sz;
    }
    std::printf("  Static: tok_emb=%s (%.1f MiB), lm_head=%s (%.1f MiB)\n",
                ggml_type_name(tensors.at("token_embd.weight").type), tensors.at("token_embd.weight").total_bytes() / 1048576.0,
                ggml_type_name(tensors.at("output.weight").type),     tensors.at("output.weight").total_bytes() / 1048576.0);
    std::printf("  80 Layers Size: min=%.2f MiB | avg=%.2f MiB | max=%.2f MiB | total=%.2f GiB\n",
                min_layer_sz / 1048576.0, (sum_layer_sz / 80.0) / 1048576.0,
                max_layer_sz / 1048576.0, sum_layer_sz / 1073741824.0);

    Llama3Tokenizer tok;
    if (!tok.load(tok_path)) { CloseHandle(h_g); return 1; }
    const std::vector<int32_t> ids = tok.encode("The capital of France is", true);
    const int B = static_cast<int>(ids.size());

    const auto& ti_emb = tensors.at("token_embd.weight");
    const size_t emb_rb = ggml_type_row_bytes(ti_emb.type, kHiddenDim);
    std::vector<float> x_in(static_cast<size_t>(B) * kHiddenDim);
    std::vector<uint8_t> tmp_emb(emb_rb);
    for (int b = 0; b < B; ++b) {
        read_at(h_g, data_off + ti_emb.rel_offset + static_cast<uint64_t>(ids[static_cast<size_t>(b)]) * emb_rb, tmp_emb.data(), emb_rb);
        dequant_row_all(ti_emb.type, tmp_emb.data(), x_in.data() + static_cast<size_t>(b) * kHiddenDim, kHiddenDim);
    }

    std::vector<float> rf(kHeadDim / 2, 1.0f);
    if (tensors.count("rope_freqs.weight")) {
        read_at(h_g, data_off + tensors.at("rope_freqs.weight").rel_offset, rf.data(), rf.size() * 4);
    } else {
        for (int p = 0; p < kHeadDim / 2; ++p) {
            const float inv_f = 1.0f / std::pow(kRopeTheta, static_cast<float>(2 * p) / kHeadDim);
            const float wl = 6.28318530717958647692f / inv_f;
            if (wl > 8192.0f) rf[static_cast<size_t>(p)] = 8.0f;
            else if (wl >= 2048.0f) {
                const float sm = (8192.0f / wl - 1.0f) / 3.0f;
                rf[static_cast<size_t>(p)] = 1.0f / ((1.0f - sm) / 8.0f + sm);
            }
        }
    }

    std::vector<float> anorm(kHiddenDim), fnorm(kHiddenDim);
    read_at(h_g, data_off + tensors.at("blk.0.attn_norm.weight").rel_offset, anorm.data(), kHiddenDim * 4);
    read_at(h_g, data_off + tensors.at("blk.0.ffn_norm.weight").rel_offset,  fnorm.data(), kHiddenDim * 4);

    const RawTensor wq = load_raw(h_g, data_off, tensors.at("blk.0.attn_q.weight"));
    const RawTensor wk = load_raw(h_g, data_off, tensors.at("blk.0.attn_k.weight"));
    const RawTensor wv = load_raw(h_g, data_off, tensors.at("blk.0.attn_v.weight"));
    const RawTensor wo = load_raw(h_g, data_off, tensors.at("blk.0.attn_output.weight"));
    const RawTensor wg = load_raw(h_g, data_off, tensors.at("blk.0.ffn_gate.weight"));
    const RawTensor wu = load_raw(h_g, data_off, tensors.at("blk.0.ffn_up.weight"));
    const RawTensor wd = load_raw(h_g, data_off, tensors.at("blk.0.ffn_down.weight"));
    CloseHandle(h_g);

    std::printf("  Layer 0 Types: Wq=%s Wk=%s Wv=%s Wo=%s Wg=%s Wu=%s Wd=%s\n",
                ggml_type_name(wq.type), ggml_type_name(wk.type), ggml_type_name(wv.type),
                ggml_type_name(wo.type), ggml_type_name(wg.type), ggml_type_name(wu.type),
                ggml_type_name(wd.type));

    // 1. CPU Reference tren GGUF goc
    std::vector<float> h = x_in, norm(x_in.size()), q(x_in.size()), k(static_cast<size_t>(B) * kKvDim), v(static_cast<size_t>(B) * kKvDim), aout(x_in.size(), 0.0f);
    cpu_rmsnorm(h.data(), anorm.data(), norm.data(), B, kHiddenDim);
    cpu_matmul(wq, norm.data(), q.data(), B, false);
    cpu_matmul(wk, norm.data(), k.data(), B, false);
    cpu_matmul(wv, norm.data(), v.data(), B, false);
    cpu_rope(q.data(), B, kNumQHeads, kHeadDim, rf);
    cpu_rope(k.data(), B, kNumKvHeads, kHeadDim, rf);
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (int b = 0; b < B; ++b) for (int qh = 0; qh < kNumQHeads; ++qh) {
        const int kvh = qh / kGqaRatio;
        const float* qv = q.data() + (static_cast<size_t>(b) * kNumQHeads + qh) * kHeadDim;
        std::vector<float> sc(static_cast<size_t>(b + 1)); float mx = -1e30f;
        for (int kp = 0; kp <= b; ++kp) {
            const float* kv = k.data() + (static_cast<size_t>(kp) * kNumKvHeads + kvh) * kHeadDim;
            float dot = 0; for (int d = 0; d < kHeadDim; ++d) dot += qv[d] * kv[d];
            sc[static_cast<size_t>(kp)] = dot * inv_sd; if (sc[static_cast<size_t>(kp)] > mx) mx = sc[static_cast<size_t>(kp)];
        }
        float sum = 0; for (float& s : sc) { s = std::exp(s - mx); sum += s; }
        float* ov = aout.data() + (static_cast<size_t>(b) * kNumQHeads + qh) * kHeadDim;
        for (int kp = 0; kp <= b; ++kp) {
            const float w = sc[static_cast<size_t>(kp)] / sum;
            const float* vv = v.data() + (static_cast<size_t>(kp) * kNumKvHeads + kvh) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) ov[d] += w * vv[d];
        }
    }
    cpu_matmul(wo, aout.data(), h.data(), B, true);
    cpu_rmsnorm(h.data(), fnorm.data(), norm.data(), B, kHiddenDim);
    std::vector<float> gate(static_cast<size_t>(B) * kIntermediateDim), up(static_cast<size_t>(B) * kIntermediateDim);
    cpu_matmul(wg, norm.data(), gate.data(), B, false);
    cpu_matmul(wu, norm.data(), up.data(),   B, false);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    cpu_matmul(wd, gate.data(), h.data(), B, true);

    // 2. Chay GPU LayerExecutor::forward_layer_dynamic tren raw Layer 0
    LayerLayoutDesc ld{}; uint32_t off = 0;
    ld.off_attn_norm = off; off = align_up_256_u32(off + kHiddenDim * 4);
    ld.off_ffn_norm  = off; off = align_up_256_u32(off + kHiddenDim * 4);
    ld.off_wq        = off; off = align_up_256_u32(off + static_cast<uint32_t>(wq.data.size()));
    ld.off_wk        = off; off = align_up_256_u32(off + static_cast<uint32_t>(wk.data.size()));
    ld.off_wv        = off; off = align_up_256_u32(off + static_cast<uint32_t>(wv.data.size()));
    ld.off_wo        = off; off = align_up_256_u32(off + static_cast<uint32_t>(wo.data.size()));
    ld.off_wgate     = off; off = align_up_256_u32(off + static_cast<uint32_t>(wg.data.size()));
    ld.off_wup       = off; off = align_up_256_u32(off + static_cast<uint32_t>(wu.data.size()));
    ld.off_wdown     = off; off = align_up_256_u32(off + static_cast<uint32_t>(wd.data.size()));
    ld.type_wq = static_cast<uint8_t>(wq.type); ld.type_wk = static_cast<uint8_t>(wk.type);
    ld.type_wv = static_cast<uint8_t>(wv.type); ld.type_wo = static_cast<uint8_t>(wo.type);
    ld.type_wgate = static_cast<uint8_t>(wg.type); ld.type_wup = static_cast<uint8_t>(wu.type);
    ld.type_wdown = static_cast<uint8_t>(wd.type);

    std::vector<uint8_t> raw_layer(off, 0);
    std::memcpy(raw_layer.data() + ld.off_attn_norm, anorm.data(),   kHiddenDim * 4);
    std::memcpy(raw_layer.data() + ld.off_ffn_norm,  fnorm.data(),   kHiddenDim * 4);
    std::memcpy(raw_layer.data() + ld.off_wq,        wq.data.data(), wq.data.size());
    std::memcpy(raw_layer.data() + ld.off_wk,        wk.data.data(), wk.data.size());
    std::memcpy(raw_layer.data() + ld.off_wv,        wv.data.data(), wv.data.size());
    std::memcpy(raw_layer.data() + ld.off_wo,        wo.data.data(), wo.data.size());
    std::memcpy(raw_layer.data() + ld.off_wgate,     wg.data.data(), wg.data.size());
    std::memcpy(raw_layer.data() + ld.off_wup,       wu.data.data(), wu.data.size());
    std::memcpy(raw_layer.data() + ld.off_wdown,     wd.data.data(), wd.data.size());

    void* d_layer = nullptr; float* d_hid = nullptr;
    Fp8KvCacheView kv{}; kv.max_seq_len = 16;
    cudaMalloc(&d_layer, raw_layer.size()); cudaMalloc(&d_hid, x_in.size() * 4);
    cudaMalloc(&kv.k_cache, 16ULL * kNumKvHeads * kHeadDim); cudaMalloc(&kv.v_cache, 16ULL * kNumKvHeads * kHeadDim);
    cudaMalloc(&kv.k_scales, 16ULL * kNumKvHeads * 2); cudaMalloc(&kv.v_scales, 16ULL * kNumKvHeads * 2);
    cudaMemcpy(d_layer, raw_layer.data(), raw_layer.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hid, x_in.data(), x_in.size() * 4, cudaMemcpyHostToDevice);

    LayerExecutor exec; exec.init_workspace(8);
    if (!exec.forward_layer_dynamic(d_layer, ld, d_hid, kv, 0, 0, B, nullptr)) {
        std::fprintf(stderr, "FAIL: LayerExecutor::forward_layer_dynamic tra ve false!\n");
        return 1;
    }
    cudaDeviceSynchronize();

    std::vector<float> gpu_out(x_in.size());
    cudaMemcpy(gpu_out.data(), d_hid, x_in.size() * 4, cudaMemcpyDeviceToHost);

    exec.free_workspace(); cudaFree(d_layer); cudaFree(d_hid);
    cudaFree(kv.k_cache); cudaFree(kv.v_cache); cudaFree(kv.k_scales); cudaFree(kv.v_scales);

    const size_t last = static_cast<size_t>(B - 1) * kHiddenDim;
    const double cos = cosine_sim(gpu_out.data() + last, h.data() + last, kHiddenDim);
    std::printf("  Layer 0 Raw Size = %.2f MiB | Cos(GPU_Native, CPU_GGUF_Orig) = %.6f\n",
                raw_layer.size() / 1048576.0, cos);
    std::printf("========================================================================\n");
    return (cos >= 0.999) ? 0 : 2;
}