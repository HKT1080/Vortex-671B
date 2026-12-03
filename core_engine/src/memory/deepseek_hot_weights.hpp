#pragma once

#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "memory/deepseek_memory_planner.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vortex::deepseek {

// Con tro thiet bi da giai ma san cho 1 layer khi chay kernel (Chang 3/4)
struct DeepSeekLayerHotView {
    uint32_t                   layer_idx      = 0U;
    bool                       is_dense       = false;
    bool                       has_split_kv_b = false;
    vortex::moe::ResidencyTier residency      = vortex::moe::ResidencyTier::kDiskNvme;

    // 100% Resident tren VRAM cho ca 61 layers
    const float*               d_attn_norm    = nullptr; // [7168] FP32
    const float*               d_q_a_norm     = nullptr; // [1536] FP32
    const float*               d_kv_a_norm    = nullptr; // [512]  FP32
    const float*               d_ffn_norm     = nullptr; // [7168] FP32
    const __half*              d_router_f16   = nullptr; // [256, 7168] FP16 (chi MoE)
    const float*               d_router_bias  = nullptr; // [256] FP32 (optional, chi MoE)

    // MLA Attention (nam tren Static VRAM Pool hoac Staging Slot)
    const void*                d_q_a          = nullptr;
    uint8_t                    qtype_q_a      = vortex::moe::kQuantUnknown;
    const void*                d_q_b          = nullptr;
    uint8_t                    qtype_q_b      = vortex::moe::kQuantUnknown;
    const void*                d_kv_a_mqa     = nullptr;
    uint8_t                    qtype_kv_a_mqa = vortex::moe::kQuantUnknown;
    const void*                d_kv_b         = nullptr;
    uint8_t                    qtype_kv_b     = vortex::moe::kQuantUnknown;
    const void*                d_k_b          = nullptr;
    uint8_t                    qtype_k_b      = vortex::moe::kQuantUnknown;
    const void*                d_v_b          = nullptr;
    uint8_t                    qtype_v_b      = vortex::moe::kQuantUnknown;
    const void*                d_attn_output  = nullptr;
    uint8_t                    qtype_attn_o   = vortex::moe::kQuantUnknown;

    // FFN Hot: Shared Expert (L3..L60) hoac Dense FFN (L0..L2)
    const void*                d_ffn_gate     = nullptr;
    uint8_t                    qtype_ffn_gate = vortex::moe::kQuantUnknown;
    const void*                d_ffn_up       = nullptr;
    uint8_t                    qtype_ffn_up   = vortex::moe::kQuantUnknown;
    const void*                d_ffn_down     = nullptr;
    uint8_t                    qtype_ffn_down = vortex::moe::kQuantUnknown;
};

struct DeepSeekHotLoadStats {
    double   load_time_ms              = 0.0;
    uint64_t total_disk_bytes_read     = 0ULL;
    uint64_t vram_routers_norms_bytes  = 0ULL;
    uint64_t vram_static_hot_bytes     = 0ULL;
    uint64_t vram_staging_bytes        = 0ULL;
    uint64_t vram_lm_head_bytes        = 0ULL;
    uint64_t ram_hot_pinned_bytes      = 0ULL;
    uint64_t ram_hot_pageable_bytes    = 0ULL;
    uint64_t ram_lm_head_bytes         = 0ULL;
    uint32_t pinned_fallback_count     = 0U; // So lop ha tu Pinned -> Pageable neu Win11 het quota
};

// Quan ly toan bo Hot Weights cua DeepSeek-V3-671B:
//  - VRAM co dinh: 58 F16 Routers + 61 F32 Norms/Bias + output_norm + Static Hot Pool (~29 MoE layers)
//  - VRAM Staging Double-Buffer: 2 khe lien ke (~2 x 136.25 MiB = 272.5 MiB)
//  - Host RAM Spillover: L0..L2 Dense + L32..L60 MoE + LM Head (725 MiB)
class DeepSeekHotWeightsStore {
public:
    DeepSeekHotWeightsStore();
    ~DeepSeekHotWeightsStore();

    DeepSeekHotWeightsStore(const DeepSeekHotWeightsStore&) = delete;
    DeepSeekHotWeightsStore& operator=(const DeepSeekHotWeightsStore&) = delete;

    // Nap toan bo Hot Weights tu NVMe theo DeepSeekDetailedPlan (khong tao dinh RAM tam)
    bool load_all(
        const DeepSeekModelIndex&      index,
        const DeepSeekDetailedPlan&    detailed_plan,
        vortex::moe::IMoeNvmeStreamer& streamer,
        std::string&                   out_error
    );

    void release() noexcept;
    bool is_loaded() const noexcept { return loaded_; }

    // Keo bat dong bo 1 lop MoE spillover (MLA + Shared Expert ~136.25 MiB) vao staging_slot (0 hoac 1).
    // Neu layer da nam san tren VRAM (kVramResident), ham la no-op va tra ve true ngay.
    // Neu la lop Dense spillover (L0..L2), ham nay keo phan MLA (~105.51 MiB) vao staging_slot.
    bool stage_spillover_layer_async(
        uint32_t     layer_idx,
        uint32_t     staging_slot,
        cudaStream_t h2d_stream
    ) const noexcept;

    // Keo bat dong bo rieng phan Dense FFN (~245.11 MiB) cua L0..L2 spillover vao vung Staging
    // lien ke 2 khe (d_staging_pool_, kich thuoc ~272.5 MiB).
    bool stage_dense_ffn_async(
        uint32_t     layer_idx,
        cudaStream_t h2d_stream
    ) const noexcept;

    // Tra ve view con tro cho kernel:
    //  - Voi layer kVramResident: staging_slot bi bo qua.
    //  - Voi MoE spillover: d_q_a..d_ffn_down tro vao staging_slot (0 hoac 1).
    //  - Voi Dense spillover: MLA tro vao staging_slot; FFN tro vao d_staging_pool_ (neu stage_dense_ffn_async).
    DeepSeekLayerHotView get_layer_view(
        uint32_t layer_idx,
        uint32_t staging_slot = 0U
    ) const noexcept;

    // Lay rieng con tro Dense FFN tren d_staging_pool_ sau khi goi stage_dense_ffn_async()
    DeepSeekLayerHotView get_dense_ffn_view(uint32_t layer_idx) const noexcept;

    bool is_layer_vram_resident(uint32_t layer_idx) const noexcept;
    bool is_layer_pinned_ram(uint32_t layer_idx) const noexcept;
    vortex::moe::ResidencyTier layer_residency(uint32_t layer_idx) const noexcept;

    void*        staging_slot_ptr(uint32_t staging_slot) const noexcept;
    uint64_t     staging_slot_bytes() const noexcept { return staging_slot_bytes_; }
    uint64_t     staging_total_bytes() const noexcept { return staging_total_bytes_; }

    const float* d_output_norm() const noexcept { return d_output_norm_; }

    // LM Head (output.weight)
    bool         lm_head_in_vram() const noexcept { return lm_head_in_vram_; }
    const void*  lm_head_host_ptr() const noexcept { return h_lm_head_; }
    const void*  lm_head_vram_ptr() const noexcept { return d_lm_head_; }
    uint64_t     lm_head_bytes() const noexcept { return lm_head_bytes_; }
    uint8_t      lm_head_qtype() const noexcept { return lm_head_qtype_; }

    DeepSeekHotLoadStats stats() const noexcept { return stats_; }

private:
    struct LayerRecord {
        DeepSeekLayerHotLayout     layout{};
        vortex::moe::ResidencyTier actual_tier  = vortex::moe::ResidencyTier::kDiskNvme;
        bool                       host_pinned  = false;

        // Con tro VRAM luon thuong tru
        const float*               d_attn_norm   = nullptr;
        const float*               d_q_a_norm    = nullptr;
        const float*               d_kv_a_norm   = nullptr;
        const float*               d_ffn_norm    = nullptr;
        const __half*              d_router_f16  = nullptr;
        const float*               d_router_bias = nullptr;

        // 1 trong 2 con tro khac nullptr tuy thuoc actual_tier
        uint8_t*                   d_resident_base = nullptr;
        uint8_t*                   h_spillover_buf = nullptr;
    };

    bool                     loaded_              = false;
    uint32_t                 num_layers_          = 0U;

    uint8_t*                 d_routers_norms_pool_ = nullptr;
    const float*             d_output_norm_        = nullptr;
    uint8_t*                 d_static_hot_pool_    = nullptr;
    uint8_t*                 d_staging_pool_       = nullptr;
    uint64_t                 staging_slot_bytes_   = 0ULL;
    uint64_t                 staging_total_bytes_  = 0ULL;

    bool                     lm_head_in_vram_      = false;
    bool                     lm_head_host_pinned_  = false;
    void*                    h_lm_head_            = nullptr;
    void*                    d_lm_head_            = nullptr;
    uint64_t                 lm_head_bytes_        = 0ULL;
    uint8_t                  lm_head_qtype_        = vortex::moe::kQuantUnknown;

    std::vector<LayerRecord> layers_;
    DeepSeekHotLoadStats     stats_{};
};

} // namespace vortex::deepseek
