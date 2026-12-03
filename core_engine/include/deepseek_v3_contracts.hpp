#pragma once

#include "vortex_moe_contracts.hpp"

#include <cstddef>
#include <cstdint>

namespace vortex::deepseek {

// ============================================================================
// Thong so kien truc mac dinh cho DeepSeek-V3-0324 (671B, deepseek2 GGUF)
// (Tu dong ghi de dong tu metadata shard 0 khi nap GGUF)
// ============================================================================

inline constexpr uint32_t kDsDefaultNumLayers          = 61U;
inline constexpr uint32_t kDsDefaultLeadingDenseLayers = 3U;      // L0, L1, L2 la Dense FFN
inline constexpr uint32_t kDsDefaultHiddenDim          = 7168U;
inline constexpr uint32_t kDsDefaultDenseInterDim      = 18432U;
inline constexpr uint32_t kDsDefaultMoeInterDim        = 2048U;
inline constexpr uint32_t kDsDefaultNumHeads           = 128U;
inline constexpr uint32_t kDsDefaultNumKvHeads         = 128U;
inline constexpr uint32_t kDsDefaultQLoraRank          = 1536U;
inline constexpr uint32_t kDsDefaultKvLoraRank         = 512U;
inline constexpr uint32_t kDsDefaultQkNopeHeadDim      = 128U;
inline constexpr uint32_t kDsDefaultQkRopeHeadDim      = 64U;
inline constexpr uint32_t kDsDefaultVHeadDim           = 128U;
inline constexpr uint32_t kDsDefaultNumExperts         = 256U;
inline constexpr uint32_t kDsDefaultTopKExperts        = 8U;
inline constexpr uint32_t kDsDefaultNumSharedExperts   = 1U;
inline constexpr uint32_t kDsDefaultExpertGroupCount   = 8U;
inline constexpr uint32_t kDsDefaultExpertGroupsUsed   = 4U;
inline constexpr uint32_t kDsDefaultVocabSize          = 129280U;
inline constexpr uint32_t kDsDefaultModelContextLen    = 163840U;
inline constexpr uint32_t kDsDefaultRuntimeMaxSeqLen   = 2048U;
inline constexpr float    kDsDefaultRmsEps             = 1e-6f;
inline constexpr float    kDsDefaultRopeTheta          = 10000.0f;
inline constexpr float    kDsDefaultRoutedScale        = 2.5f;

// ============================================================================
// Rang buoc phan cung cho Vortex-671B (RTX 4050 6GB + 16GB RAM + NVMe IOCP)
// ============================================================================

inline constexpr uint64_t kDsVramHardCeilingBytes      = vortex::moe::kVramHardCeilingBytes;   // 5000 MiB
inline constexpr uint64_t kDsRamOsFreeReserveBytes     = vortex::moe::kRamOsFreeReserveBytes;  // 3072 MiB
inline constexpr uint32_t kDsVramHotStagingSlots       = 2U;                                   // Double-buffer H2D MLA+Shared
inline constexpr uint32_t kDsVramExpertRingSlots       = 8U;                                   // 8 slots (~18 MiB/slot)
inline constexpr uint32_t kDsRamBounceSlots            = 16U;                                  // 16 x pinned NVMe bounce
inline constexpr uint32_t kDsNvmeMaxQueueDepth         = 32U;                                  // Toi da 32 experts in-flight
inline constexpr uint32_t kDsBulkScanExpertThresh      = 160U;                                 // > 160/256 unique -> Bulk Scan
inline constexpr uint32_t kDsStandardSlabThresholdBytes = 10752U * 1024U;                      // 10.5 MiB (tach IQ1_M/S vs Super-Weight)

enum class DeepSeekGatingFunc : uint8_t {
    kSoftmax = 1,
    kSigmoid = 2
};

enum class DeepSeekRopeScalingType : uint8_t {
    kNone   = 0,
    kLinear = 1,
    kYarn   = 2
};

enum class DeepSeekSlabKind : uint8_t {
    kStandard    = 0, // Slab nho (~9.2-9.5 MiB) cho IQ1_M / IQ1_S
    kSuperWeight = 1  // Slab lon (~14-18 MiB) cho cac lop dau co down_proj bit cao
};

struct DeepSeekYarnParams {
    DeepSeekRopeScalingType type                    = DeepSeekRopeScalingType::kYarn;
    float                   factor                  = 40.0f;
    uint32_t                original_context_length = 4096U;
    float                   beta_fast               = 32.0f;
    float                   beta_slow               = 1.0f;
    float                   mscale                  = 1.0f;
    float                   mscale_all_dim          = 1.0f;
    float                   yarn_log_multiplier     = 0.1f; // llama.cpp: deepseek2.rope.scaling.yarn_log_multiplier
    float                   attn_factor             = 1.0f;
};

struct DeepSeekV3Config {
    uint32_t           num_layers            = kDsDefaultNumLayers;
    uint32_t           leading_dense_blocks  = kDsDefaultLeadingDenseLayers;
    uint32_t           hidden_dim            = kDsDefaultHiddenDim;
    uint32_t           dense_inter_dim       = kDsDefaultDenseInterDim;
    uint32_t           moe_inter_dim         = kDsDefaultMoeInterDim;
    uint32_t           num_heads             = kDsDefaultNumHeads;
    uint32_t           num_kv_heads          = kDsDefaultNumKvHeads;
    uint32_t           q_lora_rank           = kDsDefaultQLoraRank;
    uint32_t           kv_lora_rank          = kDsDefaultKvLoraRank;
    uint32_t           qk_nope_head_dim      = kDsDefaultQkNopeHeadDim;
    uint32_t           qk_rope_head_dim      = kDsDefaultQkRopeHeadDim;
    uint32_t           v_head_dim            = kDsDefaultVHeadDim;
    uint32_t           num_experts           = kDsDefaultNumExperts;
    uint32_t           top_k_experts         = kDsDefaultTopKExperts;
    uint32_t           num_shared_experts    = kDsDefaultNumSharedExperts;
    uint32_t           expert_group_count    = kDsDefaultExpertGroupCount;
    uint32_t           expert_groups_used    = kDsDefaultExpertGroupsUsed;
    uint32_t           vocab_size            = kDsDefaultVocabSize;
    uint32_t           model_context_length  = kDsDefaultModelContextLen;
    uint32_t           runtime_max_seq_len   = kDsDefaultRuntimeMaxSeqLen;
    float              rms_eps               = kDsDefaultRmsEps;
    float              rope_theta            = kDsDefaultRopeTheta;
    float              routed_scaling_factor = kDsDefaultRoutedScale;
    bool               expert_weights_norm   = true;
    DeepSeekGatingFunc gating_func           = DeepSeekGatingFunc::kSigmoid;
    DeepSeekYarnParams yarn{};
    int32_t            bos_token_id          = 0;
    int32_t            eos_token_id          = 1;
    int32_t            pad_token_id          = -1;

    constexpr uint32_t qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_rope_head_dim; // 192
    }

    constexpr uint32_t kv_compressed_dim() const noexcept {
        return kv_lora_rank + qk_rope_head_dim; // 576
    }

    constexpr uint32_t num_moe_layers() const noexcept {
        return (num_layers > leading_dense_blocks) ? (num_layers - leading_dense_blocks) : 0U;
    }

    constexpr bool is_dense_layer(uint32_t layer_idx) const noexcept {
        return layer_idx < leading_dense_blocks;
    }

    constexpr uint32_t experts_per_group() const noexcept {
        return (expert_group_count > 0U) ? (num_experts / expert_group_count) : 0U;
    }

    // Luu c_KV [512] FP8 E4M3 (512 B) + 1 scale FP16 (2 B) + k_PE [64] FP16 (128 B)
    // hoac thuan FP8 neu k_pe_fp16 == false
    constexpr uint64_t mla_kv_cache_bytes_per_token_layer(bool k_pe_fp16 = true) const noexcept {
        const uint64_t c_kv_bytes  = static_cast<uint64_t>(kv_lora_rank) + 2ULL; // FP8 + FP16 scale
        const uint64_t k_pe_bytes  = k_pe_fp16
            ? (static_cast<uint64_t>(qk_rope_head_dim) * 2ULL)
            : (static_cast<uint64_t>(qk_rope_head_dim) + 2ULL);
        return vortex::moe::align_up_u64(c_kv_bytes + k_pe_bytes, 16ULL);
    }

    constexpr uint64_t mla_kv_cache_total_bytes(
        uint32_t seq_len,
        bool     k_pe_fp16 = true
    ) const noexcept {
        return static_cast<uint64_t>(num_layers)
             * static_cast<uint64_t>(seq_len)
             * mla_kv_cache_bytes_per_token_layer(k_pe_fp16);
    }
};

// Mo ta day du cac tensor tren dia cho 1 layer DeepSeek-V3-0324 (Dense hoac MoE)
struct DeepSeekLayerDiskDesc {
    uint32_t layer_idx = 0U;
    bool     is_dense  = false;

    // 1. Attention MLA (co mat o tat ca 61 layers)
    vortex::moe::GgufTensorSpan attn_norm;
    vortex::moe::GgufTensorSpan attn_q_a;       // [hidden_dim, q_lora_rank] (hoac attn_q neu q_lora_rank == 0)
    vortex::moe::GgufTensorSpan attn_q_a_norm;  // [q_lora_rank]
    vortex::moe::GgufTensorSpan attn_q_b;       // [q_lora_rank, num_heads * (qk_nope + qk_rope)]
    vortex::moe::GgufTensorSpan attn_kv_a_mqa;  // [hidden_dim, kv_lora_rank + qk_rope]
    vortex::moe::GgufTensorSpan attn_kv_a_norm; // [kv_lora_rank]
    vortex::moe::GgufTensorSpan attn_kv_b;      // Dang gop (tuy ban convert): [kv_lora_rank, num_heads * (qk_nope + v)]
    vortex::moe::GgufTensorSpan attn_k_b;       // Dang tach chuan MLA absorption: [qk_nope, kv_lora_rank, num_heads]
    vortex::moe::GgufTensorSpan attn_v_b;       // Dang tach chuan MLA absorption: [kv_lora_rank, v_dim, num_heads]
    vortex::moe::GgufTensorSpan attn_output;    // [num_heads * v_dim, hidden_dim]

    // 2. FFN Norm (co mat o tat ca 61 layers)
    vortex::moe::GgufTensorSpan ffn_norm;

    // 3. Dense FFN (chi dung cho L0..L2)
    vortex::moe::GgufTensorSpan ffn_gate;       // [hidden_dim, dense_inter_dim]
    vortex::moe::GgufTensorSpan ffn_up;         // [hidden_dim, dense_inter_dim]
    vortex::moe::GgufTensorSpan ffn_down;       // [dense_inter_dim, hidden_dim]

    // 4. MoE FFN (chi dung cho L3..L60)
    vortex::moe::GgufTensorSpan ffn_gate_inp;   // Router weight [hidden_dim, 256]
    vortex::moe::GgufTensorSpan exp_probs_bias; // Router bias [256] (ffn_gate_inp.bias hoac exp_probs_b.bias)
    vortex::moe::GgufTensorSpan ffn_gate_shexp; // Shared Expert Gate [hidden_dim, moe_inter_dim]
    vortex::moe::GgufTensorSpan ffn_up_shexp;   // Shared Expert Up   [hidden_dim, moe_inter_dim]
    vortex::moe::GgufTensorSpan ffn_down_shexp; // Shared Expert Down [moe_inter_dim, hidden_dim]
    vortex::moe::GgufTensorSpan ffn_gate_exps;  // 3D Routed Gate [hidden_dim, moe_inter_dim, 256]
    vortex::moe::GgufTensorSpan ffn_up_exps;    // 3D Routed Up   [hidden_dim, moe_inter_dim, 256]
    vortex::moe::GgufTensorSpan ffn_down_exps;  // 3D Routed Down [moe_inter_dim, hidden_dim, 256]

    constexpr bool has_split_kv_b() const noexcept {
        return attn_k_b.is_valid() && attn_v_b.is_valid();
    }

    constexpr bool has_fused_kv_b() const noexcept {
        return attn_kv_b.is_valid();
    }

    constexpr bool has_router_bias() const noexcept {
        return exp_probs_bias.is_valid();
    }

    constexpr bool is_mla_complete(uint32_t q_lora_rank) const noexcept {
        const bool q_ok = (q_lora_rank > 0U)
            ? (attn_q_a.is_valid() && attn_q_a_norm.is_valid() && attn_q_b.is_valid())
            : attn_q_a.is_valid();
        const bool kv_b_ok = has_split_kv_b() || has_fused_kv_b();
        return attn_norm.is_valid()
            && q_ok
            && attn_kv_a_mqa.is_valid()
            && attn_kv_a_norm.is_valid()
            && kv_b_ok
            && attn_output.is_valid();
    }

    constexpr bool is_complete(uint32_t q_lora_rank = kDsDefaultQLoraRank) const noexcept {
        if (!is_mla_complete(q_lora_rank) || !ffn_norm.is_valid()) {
            return false;
        }
        if (is_dense) {
            return ffn_gate.is_valid() && ffn_up.is_valid() && ffn_down.is_valid();
        }
        return ffn_gate_inp.is_valid()
            && ffn_gate_shexp.is_valid()
            && ffn_up_shexp.is_valid()
            && ffn_down_shexp.is_valid()
            && ffn_gate_exps.is_valid()
            && ffn_up_exps.is_valid()
            && ffn_down_exps.is_valid()
            && ffn_gate_exps.expert_slice_bytes > 0U
            && ffn_up_exps.expert_slice_bytes > 0U
            && ffn_down_exps.expert_slice_bytes > 0U;
    }

    // Dung luong MLA thuc su nap vao bo nho suy luan (uu tien k_b + v_b neu co san)
    constexpr uint64_t mla_active_bytes() const noexcept {
        const uint64_t kv_b_bytes = has_split_kv_b()
            ? (attn_k_b.total_bytes + attn_v_b.total_bytes)
            : attn_kv_b.total_bytes;
        return attn_q_a.total_bytes
             + attn_q_b.total_bytes
             + attn_kv_a_mqa.total_bytes
             + kv_b_bytes
             + attn_output.total_bytes;
    }

    constexpr uint64_t shared_expert_bytes() const noexcept {
        return is_dense
            ? 0ULL
            : (ffn_gate_shexp.total_bytes + ffn_up_shexp.total_bytes + ffn_down_shexp.total_bytes);
    }

    constexpr uint64_t dense_ffn_bytes() const noexcept {
        return is_dense
            ? (ffn_gate.total_bytes + ffn_up.total_bytes + ffn_down.total_bytes)
            : 0ULL;
    }

    constexpr uint64_t norms_bytes() const noexcept {
        return attn_norm.total_bytes
             + attn_q_a_norm.total_bytes
             + attn_kv_a_norm.total_bytes
             + ffn_norm.total_bytes
             + exp_probs_bias.total_bytes;
    }

    // Trong so router tren VRAM duoc ep sang F16 (7168 * 256 * 2 = 3.5 MiB/layer) de tiet kiem ~200 MiB VRAM
    constexpr uint64_t router_vram_f16_bytes() const noexcept {
        if (is_dense || !ffn_gate_inp.is_valid()) {
            return 0ULL;
        }
        return ffn_gate_inp.ne[0] * ffn_gate_inp.ne[1] * 2ULL;
    }

    constexpr uint64_t router_and_norms_disk_bytes() const noexcept {
        return norms_bytes() + ffn_gate_inp.total_bytes;
    }

    // Tong trong so Hot (can cho moi token) cua 1 layer, khong tinh Norms/Router (da ghim rieng)
    constexpr uint64_t hot_weights_active_bytes() const noexcept {
        return mla_active_bytes() + (is_dense ? dense_ffn_bytes() : shared_expert_bytes());
    }

    // Kich thuoc dong goi 1 Routed Expert tren RAM Cache / VRAM Ring (can chinh 256 B moi slice)
    constexpr uint32_t single_expert_packed_bytes() const noexcept {
        if (is_dense) {
            return 0U;
        }
        return static_cast<uint32_t>(
            vortex::moe::align_up_u64(ffn_gate_exps.expert_slice_bytes, vortex::moe::kTensorAlignBytes) +
            vortex::moe::align_up_u64(ffn_up_exps.expert_slice_bytes,   vortex::moe::kTensorAlignBytes) +
            vortex::moe::align_up_u64(ffn_down_exps.expert_slice_bytes, vortex::moe::kTensorAlignBytes)
        );
    }

    // Kich thuoc toi thieu cua 1 khe NVMe Bounce Buffer (can chinh sector 4096 B cho ca 3 slice)
    constexpr uint32_t single_expert_bounce_bytes() const noexcept {
        if (is_dense) {
            return 0U;
        }
        const uint64_t g = vortex::moe::align_up_u64(
            static_cast<uint64_t>(ffn_gate_exps.expert_slice_bytes) + 2ULL * vortex::moe::kSectorBytes,
            vortex::moe::kSectorBytes
        );
        const uint64_t u = vortex::moe::align_up_u64(
            static_cast<uint64_t>(ffn_up_exps.expert_slice_bytes) + 2ULL * vortex::moe::kSectorBytes,
            vortex::moe::kSectorBytes
        );
        const uint64_t d = vortex::moe::align_up_u64(
            static_cast<uint64_t>(ffn_down_exps.expert_slice_bytes) + 2ULL * vortex::moe::kSectorBytes,
            vortex::moe::kSectorBytes
        );
        return static_cast<uint32_t>(g + u + d);
    }

    constexpr uint64_t all_routed_experts_bytes() const noexcept {
        return is_dense
            ? 0ULL
            : (ffn_gate_exps.total_bytes + ffn_up_exps.total_bytes + ffn_down_exps.total_bytes);
    }

    constexpr DeepSeekSlabKind slab_kind(
        uint32_t threshold_bytes = kDsStandardSlabThresholdBytes
    ) const noexcept {
        return (single_expert_packed_bytes() > threshold_bytes)
            ? DeepSeekSlabKind::kSuperWeight
            : DeepSeekSlabKind::kStandard;
    }
};

// Ke hoach phan bo bo nho da tang cho DeepSeek-V3-671B (su dung tu Chang 2 tro di)
struct DeepSeekMemoryPlan {
    // VRAM (RTX 4050 6GB, tran cung 5000 MiB)
    uint32_t vram_resident_hot_layers  = 0U;   // So layer duoc ghim tron MLA+Shared tren VRAM
    uint32_t vram_hot_staging_slots    = kDsVramHotStagingSlots;
    uint32_t vram_hot_staging_bytes    = 0U;   // >= max_hot_layer_bytes cua cac layer spillover
    uint32_t vram_expert_ring_slots    = kDsVramExpertRingSlots;
    uint32_t vram_expert_ring_slot_b   = 0U;   // >= max_expert_packed_bytes
    bool     lm_head_in_vram           = false;
    bool     reserve_draft_vram        = false;
    uint64_t mla_kv_cache_bytes        = 0ULL;
    uint64_t est_vram_used_bytes       = 0ULL;

    // Host RAM (16GB DDR5, giu toi thieu 3072 MiB cho OS)
    uint32_t ram_bounce_slots          = kDsRamBounceSlots;
    uint32_t ram_bounce_slot_bytes     = 0U;   // >= max_expert_bounce_bytes
    uint64_t ram_hot_spillover_bytes   = 0ULL; // MLA + Shared + Dense FFN spillover tren RAM
    uint64_t ram_lm_head_bytes         = 0ULL;

    // Dual-Slab Routed Expert Cache tren Host RAM
    uint32_t ram_std_slab_slots        = 0U;   // So khe cho IQ1_M / IQ1_S (~9.2-9.5 MiB/khe)
    uint32_t ram_std_slab_slot_bytes   = 0U;
    uint32_t ram_super_slab_slots      = 0U;   // So khe cho Super-Weight experts (~14-18 MiB/khe)
    uint32_t ram_super_slab_slot_bytes = 0U;
    uint64_t est_ram_used_bytes        = 0ULL;
};

} // namespace vortex::deepseek
