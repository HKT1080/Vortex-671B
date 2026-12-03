#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace vortex::kernels {

inline constexpr int QK_K             = 256;
inline constexpr int QK4_NL           = 32;
inline constexpr int K_SCALE_SIZE     = 12;

inline constexpr int   kHiddenDim       = 8192;
inline constexpr int   kIntermediateDim = 28672;
inline constexpr int   kNumQHeads       = 64;
inline constexpr int   kNumKvHeads      = 8;
inline constexpr int   kHeadDim         = 128;
inline constexpr int   kKvDim           = kNumKvHeads * kHeadDim;
inline constexpr int   kGqaRatio        = kNumQHeads / kNumKvHeads;
inline constexpr int   kMaxSeqLen       = 4096;
inline constexpr int   kMaxBatchTokens  = 8;   // Micro-tile cua kernel __dp4a (0 Register Spilling)
inline constexpr int   kMaxPrefillBatch = 256; // 1 luot doc NVMe xu ly toi da 256 tokens
inline constexpr int   kMaxTreeNodes    = 224; // So nut toi da cua Speculative Tree (<= 256)
inline constexpr int   kMaxTreeDepth    = 64;  // Do sau toi da cua cay ung vien
inline constexpr int   kTreeMaskWords   = 4;   // 4 x uint64_t = 256 bits/nut
inline constexpr int   kMaxDecodeBatch  = kMaxTreeNodes;
inline constexpr float kRopeTheta       = 500000.0f;
inline constexpr float kRmsEps          = 1e-5f;

static_assert(kMaxTreeNodes <= kMaxPrefillBatch, "kMaxTreeNodes must not exceed kMaxPrefillBatch.");
static_assert(kMaxPrefillBatch <= kTreeMaskWords * 64, "kTreeMaskWords must cover kMaxPrefillBatch bits.");

enum GgmlQuantType : uint8_t {
    kQuantF32     = 0,
    kQuantF16     = 1,
    kQuantQ8_0    = 8,
    kQuantQ2_K    = 10,
    kQuantQ3_K    = 11,
    kQuantQ4_K    = 12,
    kQuantQ5_K    = 13,
    kQuantQ6_K    = 14,
    kQuantIQ2_XXS = 16,
    kQuantIQ2_XS  = 17,
    kQuantIQ3_XXS = 18,
    kQuantIQ1_S   = 19,
    kQuantIQ4_NL  = 20,
    kQuantIQ3_S   = 21,
    kQuantIQ2_S   = 22,
    kQuantIQ4_XS  = 23,
    kQuantIQ1_M   = 29
};

#pragma pack(push, 1)

struct block_q8_0 {
    __half d;      // 2B
    int8_t qs[32]; // 32B
};

struct block_q2_K {
    uint8_t scales[QK_K / 16]; // 16B
    uint8_t qs[QK_K / 4];      // 64B
    __half2 dm;                // 4B
};

struct block_q3_K {
    uint8_t hmask[QK_K / 8];   // 32B
    uint8_t qs[QK_K / 4];      // 64B
    uint8_t scales[12];        // 12B
    __half  d;                 // 2B
};

struct block_q4_K {
    __half2 dm;                  // 4B
    uint8_t scales[K_SCALE_SIZE];// 12B
    uint8_t qs[QK_K / 2];        // 128B
};

struct block_q5_K {
    __half2 dm;                  // 4B
    uint8_t scales[K_SCALE_SIZE];// 12B
    uint8_t qh[QK_K / 8];        // 32B
    uint8_t qs[QK_K / 2];        // 128B
};

struct block_q6_K {
    uint8_t ql[QK_K / 2];      // 128B
    uint8_t qh[QK_K / 4];      // 64B
    int8_t  scales[QK_K / 16]; // 16B
    __half  d;                 // 2B
};

struct block_iq2_xxs {
    __half   d;
    uint16_t qs[QK_K / 8];
};

struct block_iq2_xs {
    __half   d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};

struct block_iq2_s {
    __half  d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t scales[QK_K / 32];
};

struct block_iq3_xxs {
    __half  d;
    uint8_t qs[3 * QK_K / 8];
};

struct block_iq3_s {
    __half  d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};

struct block_iq1_s {
    __half   d;
    uint8_t  qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};

struct block_iq1_m {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};

struct block_iq4_nl {
    __half  d;
    uint8_t qs[QK4_NL / 2];
};

struct block_iq4_xs {
    __half   d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};

#pragma pack(pop)

struct block_q8_K {
    float   d;                 // 4B
    int8_t  qs[QK_K];          // 256B
    int16_t bsums[QK_K / 16];  // 32B
};

static_assert(sizeof(block_q8_0)    == 34,  "block_q8_0 must be 34 bytes.");
static_assert(sizeof(block_q2_K)    == 84,  "block_q2_K must be 84 bytes.");
static_assert(sizeof(block_q3_K)    == 110, "block_q3_K must be 110 bytes.");
static_assert(sizeof(block_q4_K)    == 144, "block_q4_K must be 144 bytes.");
static_assert(sizeof(block_q5_K)    == 176, "block_q5_K must be 176 bytes.");
static_assert(sizeof(block_q6_K)    == 210, "block_q6_K must be 210 bytes.");
static_assert(sizeof(block_q8_K)    == 292, "block_q8_K must be 292 bytes.");
static_assert(sizeof(block_iq2_xxs) == 66,  "block_iq2_xxs must be 66 bytes.");
static_assert(sizeof(block_iq2_xs)  == 74,  "block_iq2_xs must be 74 bytes.");
static_assert(sizeof(block_iq2_s)   == 82,  "block_iq2_s must be 82 bytes.");
static_assert(sizeof(block_iq3_xxs) == 98,  "block_iq3_xxs must be 98 bytes.");
static_assert(sizeof(block_iq3_s)   == 110, "block_iq3_s must be 110 bytes.");
static_assert(sizeof(block_iq1_s)   == 50,  "block_iq1_s must be 50 bytes.");
static_assert(sizeof(block_iq1_m)   == 56,  "block_iq1_m must be 56 bytes.");
static_assert(sizeof(block_iq4_nl)  == 18,  "block_iq4_nl must be 18 bytes.");
static_assert(sizeof(block_iq4_xs)  == 136, "block_iq4_xs must be 136 bytes.");

inline constexpr size_t ggml_type_block_elems(uint32_t qtype) {
    switch (qtype) {
        case kQuantF32:
        case kQuantF16:     return 1ULL;
        case kQuantQ8_0:
        case kQuantIQ4_NL:  return 32ULL;
        case kQuantQ2_K:
        case kQuantQ3_K:
        case kQuantQ4_K:
        case kQuantQ5_K:
        case kQuantQ6_K:
        case kQuantIQ2_XXS:
        case kQuantIQ2_XS:
        case kQuantIQ3_XXS:
        case kQuantIQ1_S:
        case kQuantIQ3_S:
        case kQuantIQ2_S:
        case kQuantIQ4_XS:
        case kQuantIQ1_M:   return static_cast<size_t>(QK_K);
        default:            return 0ULL;
    }
}

inline constexpr size_t ggml_type_block_bytes(uint32_t qtype) {
    switch (qtype) {
        case kQuantF32:     return 4ULL;
        case kQuantF16:     return 2ULL;
        case kQuantQ8_0:    return sizeof(block_q8_0);
        case kQuantQ2_K:    return sizeof(block_q2_K);
        case kQuantQ3_K:    return sizeof(block_q3_K);
        case kQuantQ4_K:    return sizeof(block_q4_K);
        case kQuantQ5_K:    return sizeof(block_q5_K);
        case kQuantQ6_K:    return sizeof(block_q6_K);
        case kQuantIQ2_XXS: return sizeof(block_iq2_xxs);
        case kQuantIQ2_XS:  return sizeof(block_iq2_xs);
        case kQuantIQ3_XXS: return sizeof(block_iq3_xxs);
        case kQuantIQ1_S:   return sizeof(block_iq1_s);
        case kQuantIQ4_NL:  return sizeof(block_iq4_nl);
        case kQuantIQ3_S:   return sizeof(block_iq3_s);
        case kQuantIQ2_S:   return sizeof(block_iq2_s);
        case kQuantIQ4_XS:  return sizeof(block_iq4_xs);
        case kQuantIQ1_M:   return sizeof(block_iq1_m);
        default:            return 0ULL;
    }
}

inline constexpr size_t ggml_type_row_bytes(uint32_t qtype, int cols) {
    const size_t be = ggml_type_block_elems(qtype);
    const size_t bb = ggml_type_block_bytes(qtype);
    if (be == 0ULL || bb == 0ULL || cols <= 0) return 0ULL;
    return (static_cast<size_t>(cols) / be) * bb;
}

inline constexpr const char* ggml_type_name(uint32_t qtype) {
    switch (qtype) {
        case kQuantF32:     return "F32";
        case kQuantF16:     return "F16";
        case kQuantQ8_0:    return "Q8_0";
        case kQuantQ2_K:    return "Q2_K";
        case kQuantQ3_K:    return "Q3_K";
        case kQuantQ4_K:    return "Q4_K";
        case kQuantQ5_K:    return "Q5_K";
        case kQuantQ6_K:    return "Q6_K";
        case kQuantIQ2_XXS: return "IQ2_XXS";
        case kQuantIQ2_XS:  return "IQ2_XS";
        case kQuantIQ3_XXS: return "IQ3_XXS";
        case kQuantIQ1_S:   return "IQ1_S";
        case kQuantIQ4_NL:  return "IQ4_NL";
        case kQuantIQ3_S:   return "IQ3_S";
        case kQuantIQ2_S:   return "IQ2_S";
        case kQuantIQ4_XS:  return "IQ4_XS";
        case kQuantIQ1_M:   return "IQ1_M";
        default:            return "UNSUPPORTED";
    }
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63U);
        m = static_cast<uint8_t>(q[j + 4] & 63U);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

inline constexpr size_t kAttnNormBytes = static_cast<size_t>(kHiddenDim) * sizeof(float);
inline constexpr size_t kFfnNormBytes  = static_cast<size_t>(kHiddenDim) * sizeof(float);
inline constexpr size_t kWqBytes       = static_cast<size_t>(kHiddenDim) * (kHiddenDim / QK_K) * sizeof(block_q2_K);
inline constexpr size_t kWkBytes       = static_cast<size_t>(kKvDim) * (kHiddenDim / QK_K) * sizeof(block_q4_K);
inline constexpr size_t kWvBytes       = static_cast<size_t>(kKvDim) * (kHiddenDim / QK_K) * sizeof(block_q4_K);
inline constexpr size_t kWoBytes       = static_cast<size_t>(kHiddenDim) * (kHiddenDim / QK_K) * sizeof(block_q2_K);
inline constexpr size_t kWgateBytes    = static_cast<size_t>(kIntermediateDim) * (kHiddenDim / QK_K) * sizeof(block_q2_K);
inline constexpr size_t kWupBytes      = static_cast<size_t>(kIntermediateDim) * (kHiddenDim / QK_K) * sizeof(block_q2_K);
inline constexpr size_t kWdownBytes    = static_cast<size_t>(kHiddenDim) * (kIntermediateDim / QK_K) * sizeof(block_q2_K);

inline constexpr size_t kOffAttnNorm   = 0;
inline constexpr size_t kOffFfnNorm    = kOffAttnNorm + kAttnNormBytes;
inline constexpr size_t kOffWq         = kOffFfnNorm  + kFfnNormBytes;
inline constexpr size_t kOffWk         = kOffWq       + kWqBytes;
inline constexpr size_t kOffWv         = kOffWk       + kWkBytes;
inline constexpr size_t kOffWo         = kOffWv       + kWvBytes;
inline constexpr size_t kOffWgate      = kOffWo       + kWoBytes;
inline constexpr size_t kOffWup        = kOffWgate    + kWgateBytes;
inline constexpr size_t kOffWdown      = kOffWup      + kWupBytes;
inline constexpr size_t kLayerTotalBytes = kOffWdown  + kWdownBytes;

struct LayerWeightsView {
    const float*      attn_norm;
    const float*      ffn_norm;
    const block_q2_K* wq;
    const block_q4_K* wk;
    const block_q4_K* wv;
    const block_q2_K* wo;
    const block_q2_K* w_gate;
    const block_q2_K* w_up;
    const block_q2_K* w_down;

    static LayerWeightsView from_base(const void* d_layer_base) {
        const auto* base = static_cast<const uint8_t*>(d_layer_base);
        return LayerWeightsView{
            reinterpret_cast<const float*>(base + kOffAttnNorm),
            reinterpret_cast<const float*>(base + kOffFfnNorm),
            reinterpret_cast<const block_q2_K*>(base + kOffWq),
            reinterpret_cast<const block_q4_K*>(base + kOffWk),
            reinterpret_cast<const block_q4_K*>(base + kOffWv),
            reinterpret_cast<const block_q2_K*>(base + kOffWo),
            reinterpret_cast<const block_q2_K*>(base + kOffWgate),
            reinterpret_cast<const block_q2_K*>(base + kOffWup),
            reinterpret_cast<const block_q2_K*>(base + kOffWdown)
        };
    }
};

struct LayerLayoutDesc {
    uint32_t off_attn_norm;
    uint32_t off_ffn_norm;
    uint32_t off_wq;
    uint32_t off_wk;
    uint32_t off_wv;
    uint32_t off_wo;
    uint32_t off_wgate;
    uint32_t off_wup;
    uint32_t off_wdown;
    uint8_t  type_wq;
    uint8_t  type_wk;
    uint8_t  type_wv;
    uint8_t  type_wo;
    uint8_t  type_wgate;
    uint8_t  type_wup;
    uint8_t  type_wdown;
};

struct Fp8KvCacheView {
    __nv_fp8_e4m3* k_cache;
    __nv_fp8_e4m3* v_cache;
    __half*        k_scales;
    __half*        v_scales;
    int            max_seq_len;
};

struct TreeAttentionMeta {
    const int32_t*  d_pos_ids;   // [B] vi tri RoPE tuyet doi: L + depth[i]
    const uint64_t* d_tree_mask; // [B * 4] bit j = 1 <=> j la to tien cua i hoac j == i
};

} // namespace vortex::kernels