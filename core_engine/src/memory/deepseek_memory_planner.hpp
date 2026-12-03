// core_engine/src/memory/deepseek_memory_planner.hpp
#pragma once

#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::deepseek {

// Bo cuc dong goi (256-byte aligned) cua toan bo trong so Hot ben trong 1 layer
// Dung chung giua DeepSeekMemoryPlanner va DeepSeekHotWeightsStore de khop byte 100%.
struct DeepSeekLayerHotLayout {
    uint32_t layer_idx      = 0U;
    bool     is_dense       = false;
    bool     has_split_kv_b = false;

    // 1. MLA Attention (offset tinh tu goc hot_base)
    uint64_t off_q_a          = 0ULL;
    uint64_t bytes_q_a        = 0ULL;
    uint8_t  qtype_q_a        = vortex::moe::kQuantUnknown;

    uint64_t off_q_b          = 0ULL;
    uint64_t bytes_q_b        = 0ULL;
    uint8_t  qtype_q_b        = vortex::moe::kQuantUnknown;

    uint64_t off_kv_a_mqa     = 0ULL;
    uint64_t bytes_kv_a_mqa   = 0ULL;
    uint8_t  qtype_kv_a_mqa   = vortex::moe::kQuantUnknown;

    uint64_t off_kv_b         = 0ULL; // Fused attn_kv_b.weight
    uint64_t bytes_kv_b       = 0ULL;
    uint8_t  qtype_kv_b       = vortex::moe::kQuantUnknown;

    uint64_t off_k_b          = 0ULL; // Split attn_k_b.weight (neu co)
    uint64_t bytes_k_b        = 0ULL;
    uint8_t  qtype_k_b        = vortex::moe::kQuantUnknown;

    uint64_t off_v_b          = 0ULL; // Split attn_v_b.weight (neu co)
    uint64_t bytes_v_b        = 0ULL;
    uint8_t  qtype_v_b        = vortex::moe::kQuantUnknown;

    uint64_t off_attn_output   = 0ULL;
    uint64_t bytes_attn_output = 0ULL;
    uint8_t  qtype_attn_output = vortex::moe::kQuantUnknown;

    uint64_t mla_pack_bytes    = 0ULL;

    // 2. FFN Hot (Shared Expert cho MoE hoac Dense FFN cho L0..L2)
    // Offset tinh tu goc ffn_base (voi MoE/Resident: ffn_base = hot_base + mla_pack_bytes;
    // voi Dense Spillover staging rieng: ffn_base = d_staging_pool)
    uint64_t off_ffn_gate      = 0ULL;
    uint64_t bytes_ffn_gate    = 0ULL;
    uint8_t  qtype_ffn_gate    = vortex::moe::kQuantUnknown;

    uint64_t off_ffn_up        = 0ULL;
    uint64_t bytes_ffn_up      = 0ULL;
    uint8_t  qtype_ffn_up      = vortex::moe::kQuantUnknown;

    uint64_t off_ffn_down      = 0ULL;
    uint64_t bytes_ffn_down    = 0ULL;
    uint8_t  qtype_ffn_down    = vortex::moe::kQuantUnknown;

    uint64_t ffn_pack_bytes    = 0ULL;
    uint64_t total_pack_bytes  = 0ULL; // mla_pack_bytes + ffn_pack_bytes

    static DeepSeekLayerHotLayout from_disk_desc(const DeepSeekLayerDiskDesc& d) noexcept {
        using vortex::moe::align_up_u64;
        using vortex::moe::kTensorAlignBytes;

        DeepSeekLayerHotLayout out{};
        out.layer_idx      = d.layer_idx;
        out.is_dense       = d.is_dense;
        out.has_split_kv_b = d.has_split_kv_b();

        uint64_t cur = 0ULL;
        auto place = [&](const vortex::moe::GgufTensorSpan& span, uint64_t& off, uint64_t& bytes, uint8_t& qt) {
            if (!span.is_valid()) {
                off   = 0ULL;
                bytes = 0ULL;
                qt    = vortex::moe::kQuantUnknown;
                return;
            }
            cur   = align_up_u64(cur, kTensorAlignBytes);
            off   = cur;
            bytes = span.total_bytes;
            qt    = span.quant_type;
            cur  += bytes;
        };

        place(d.attn_q_a,      out.off_q_a,       out.bytes_q_a,       out.qtype_q_a);
        place(d.attn_q_b,      out.off_q_b,       out.bytes_q_b,       out.qtype_q_b);
        place(d.attn_kv_a_mqa, out.off_kv_a_mqa,  out.bytes_kv_a_mqa,  out.qtype_kv_a_mqa);

        if (out.has_split_kv_b) {
            place(d.attn_k_b, out.off_k_b, out.bytes_k_b, out.qtype_k_b);
            place(d.attn_v_b, out.off_v_b, out.bytes_v_b, out.qtype_v_b);
        } else {
            place(d.attn_kv_b, out.off_kv_b, out.bytes_kv_b, out.qtype_kv_b);
        }

        place(d.attn_output, out.off_attn_output, out.bytes_attn_output, out.qtype_attn_output);
        out.mla_pack_bytes = align_up_u64(cur, kTensorAlignBytes);

        // Phan FFN co offset bat dau tu 0 so voi goc ffn_base
        cur = 0ULL;
        if (d.is_dense) {
            place(d.ffn_gate, out.off_ffn_gate, out.bytes_ffn_gate, out.qtype_ffn_gate);
            place(d.ffn_up,   out.off_ffn_up,   out.bytes_ffn_up,   out.qtype_ffn_up);
            place(d.ffn_down, out.off_ffn_down, out.bytes_ffn_down, out.qtype_ffn_down);
        } else {
            place(d.ffn_gate_shexp, out.off_ffn_gate, out.bytes_ffn_gate, out.qtype_ffn_gate);
            place(d.ffn_up_shexp,   out.off_ffn_up,   out.bytes_ffn_up,   out.qtype_ffn_up);
            place(d.ffn_down_shexp, out.off_ffn_down, out.bytes_ffn_down, out.qtype_ffn_down);
        }
        out.ffn_pack_bytes   = align_up_u64(cur, kTensorAlignBytes);
        out.total_pack_bytes = out.mla_pack_bytes + out.ffn_pack_bytes;
        return out;
    }
};

struct DeepSeekPlannerOptions {
    uint64_t vram_hard_ceiling_bytes     = 5350ULL * 1024ULL * 1024ULL;      // 5350 MiB (chua ~800 MiB an toan WDDM 6GB -> ghim 28/58 lop MoE!)
    bool     reserve_draft_vram          = false;                            // true -> co gian khi bat Draft ngoai
    uint64_t draft_vram_reserve_bytes    = 1150ULL * 1024ULL * 1024ULL;      // 1150 MiB du tru Draft
    uint64_t cuda_context_overhead_bytes =  620ULL * 1024ULL * 1024ULL;      // Ha tu 920 -> 620 MiB de thu hoi VRAM du cho Static Hot Pool
    uint64_t scratchpad_bytes            =  128ULL * 1024ULL * 1024ULL;      // Compute scratchpad
    uint32_t runtime_max_seq_len         = kDsDefaultRuntimeMaxSeqLen;       // 2048
    bool     kv_k_pe_fp16                = true;                             // c_KV FP8 + k_PE FP16 (78.16 MiB)
    uint32_t vram_expert_ring_slots      = kDsVramExpertRingSlots;           // 8 x 14.00 MiB = 112 MiB
    uint32_t ram_bounce_slots            = kDsRamBounceSlots;                // 16 x 14.02 MiB = 224.3 MiB
    uint64_t ram_os_free_reserve_bytes   = 1536ULL * 1024ULL * 1024ULL;      // Giu 1.5 GiB RAM trong cho Windows 11
    uint64_t host_metadata_reserve_bytes =  224ULL * 1024ULL * 1024ULL;      // Tokenizer + IOCP + C++ heap
    uint64_t max_pinned_ram_bytes        = 1792ULL * 1024ULL * 1024ULL;      // Gioi han 1.75 GiB Pinned RAM cho Hot Spillover
    uint64_t min_expert_cache_bytes      = 2560ULL * 1024ULL * 1024ULL;      // San 2.50 GiB (~208+ slots) cho Dual-Slab Expert Cache
    uint32_t dual_slab_threshold_bytes   = 13U * 1024U * 1024U;              // 13.0 MiB -> tach 12.14 MiB (55L) vs 14.00 MiB (3L)
    double   super_slab_budget_ratio     = 0.10;                             // ~10% quy Expert Cache cho 3 lop Super-Weight
    bool     allow_lm_head_in_vram       = false;                            // Mac dinh dat LM Head (725 MiB) tren RAM
};

struct DeepSeekDetailedPlan {
    DeepSeekMemoryPlan                         plan{};
    DeepSeekPlannerOptions                     options{};

    // Thong so Dual-Slab thuc te da hieu chinh theo GGUF
    uint32_t                                   dual_slab_threshold_bytes     = 0U;
    uint32_t                                   num_std_moe_layers            = 0U;
    uint32_t                                   num_super_moe_layers          = 0U;
    std::vector<DeepSeekSlabKind>              layer_slab_kind;              // [num_layers]

    // Phan bo cu tru tung layer (L0..L60)
    std::vector<vortex::moe::ResidencyTier>    layer_hot_tier;               // [num_layers]
    std::vector<DeepSeekLayerHotLayout>        layer_layouts;                // [num_layers]
    uint32_t                                   vram_resident_moe_layers      = 0U;
    uint32_t                                   vram_resident_dense_layers    = 0U;
    uint32_t                                   ram_spillover_moe_layers      = 0U;
    uint32_t                                   ram_spillover_dense_layers    = 0U;
    int32_t                                    first_vram_moe_layer          = -1;
    int32_t                                    last_vram_moe_layer           = -1;

    // Chi tiet ngan sach VRAM
    uint64_t                                   vram_total_phys_bytes         = 0ULL;
    uint64_t                                   vram_free_at_plan_bytes       = 0ULL;
    uint64_t                                   vram_effective_ceiling_bytes  = 0ULL;
    uint64_t                                   vram_cuda_overhead_bytes      = 0ULL;
    uint64_t                                   vram_routers_norms_bytes      = 0ULL;
    uint64_t                                   vram_scratchpad_bytes         = 0ULL;
    uint64_t                                   vram_draft_reserve_bytes      = 0ULL;
    uint64_t                                   vram_expert_ring_total_bytes  = 0ULL;
    uint64_t                                   vram_hot_staging_total_bytes  = 0ULL;
    uint64_t                                   vram_static_hot_pool_bytes    = 0ULL;

    // Chi tiet ngan sach Host RAM
    uint64_t                                   ram_total_phys_bytes          = 0ULL;
    uint64_t                                   ram_avail_phys_at_plan_bytes  = 0ULL;
    uint64_t                                   ram_avail_commit_at_plan_bytes = 0ULL;
    uint64_t                                   ram_bounce_total_bytes        = 0ULL;
    uint64_t                                   ram_hot_pinned_bytes          = 0ULL;
    uint64_t                                   ram_hot_pageable_bytes        = 0ULL;
    uint64_t                                   ram_expert_cache_budget_bytes = 0ULL;
    uint32_t                                   ram_std_pinned_slots          = 0U;
    uint32_t                                   ram_std_pageable_slots        = 0U;
    uint32_t                                   ram_super_pinned_slots        = 0U;
    uint32_t                                   ram_super_pageable_slots      = 0U;
    uint64_t                                   est_pinned_ram_bytes          = 0ULL;
};

class DeepSeekMemoryPlanner {
public:
    static bool build_plan(
        const DeepSeekModelIndex&     index,
        const DeepSeekPlannerOptions& opts,
        DeepSeekDetailedPlan&         out_plan,
        std::string&                  out_error
    );

    static std::string format_plan(const DeepSeekDetailedPlan& detailed);
};

} // namespace vortex::deepseek
