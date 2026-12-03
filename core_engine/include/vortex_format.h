#pragma once

#include <cstddef>
#include <cstdint>

namespace vortex {

inline constexpr uint64_t kVtx70bMagic        = 0x3230423037585456ULL; // "VTX70B02"
inline constexpr uint32_t kVtx70bVersion      = 2U;
inline constexpr size_t   kVtx70bHeaderBytes  = 8192ULL; // 2 sectors (4096B aligned)
inline constexpr uint32_t kMaxSupportedLayers = 96U;

struct Vtx70bLayerEntry {
    uint64_t file_offset;
    uint64_t size_bytes;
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
    uint8_t  pad0;
    uint32_t reserved_u32;
};

static_assert(sizeof(Vtx70bLayerEntry) == 64, "Vtx70bLayerEntry must be 64 bytes.");

struct Vtx70bHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;

    uint32_t tok_emb_type;       // ggml_type goc cua token_embd.weight
    uint32_t lm_head_type;       // ggml_type goc cua output.weight

    uint64_t tok_emb_offset;     // 4096B aligned
    uint64_t tok_emb_bytes;

    uint64_t output_norm_offset; // FP32 [hidden_dim], 4096B aligned
    uint64_t output_norm_bytes;

    uint64_t lm_head_offset;     // 4096B aligned
    uint64_t lm_head_bytes;

    uint64_t max_layer_bytes;
    uint64_t reserved_meta[5];

    Vtx70bLayerEntry layers[kMaxSupportedLayers];

    uint8_t padding[kVtx70bHeaderBytes
                    - (sizeof(uint64_t) * 13 + sizeof(uint32_t) * 10
                       + sizeof(Vtx70bLayerEntry) * kMaxSupportedLayers)];
};

static_assert(sizeof(Vtx70bHeader) == kVtx70bHeaderBytes, "Vtx70bHeader must be exactly 8192 bytes.");

} // namespace vortex
