#pragma once

#include "io/gguf_split_loader.hpp"
#include "memory/moe_memory_planner.hpp"
#include "vortex_moe_contracts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::moe {

struct AttnWeightOffsets {
    uint32_t off_q       = 0U;
    uint32_t off_k       = 0U;
    uint32_t off_v       = 0U;
    uint32_t off_o       = 0U;
    uint32_t total_bytes = 0U;
    uint8_t  type_q      = kQuantUnknown;
    uint8_t  type_k      = kQuantUnknown;
    uint8_t  type_v      = kQuantUnknown;
    uint8_t  type_o      = kQuantUnknown;
};

struct LayerHotWeightsView {
    // Luon nam co dinh tren VRAM (94/94 layers)
    const void*     d_attn_norm    = nullptr;
    const void*     d_attn_q_norm  = nullptr;
    const void*     d_attn_k_norm  = nullptr;
    const void*     d_ffn_norm     = nullptr;
    const void*     d_router_w     = nullptr; // ffn_gate_inp.weight (thuong FP32)
    uint8_t         type_router    = kQuantF32;

    // Attention Q/K/V/O: nam tren VRAM neu attn_on_vram == true, nguoc lai nam tren Pinned Host RAM
    bool            attn_on_vram   = true;
    const void*     d_attn_base    = nullptr; // != nullptr neu attn_on_vram == true
    const void*     h_attn_base    = nullptr; // != nullptr neu attn_on_vram == false
    AttnWeightOffsets attn_layout{};

    const void* ptr_wq(const void* base) const noexcept { return static_cast<const uint8_t*>(base) + attn_layout.off_q; }
    const void* ptr_wk(const void* base) const noexcept { return static_cast<const uint8_t*>(base) + attn_layout.off_k; }
    const void* ptr_wv(const void* base) const noexcept { return static_cast<const uint8_t*>(base) + attn_layout.off_v; }
    const void* ptr_wo(const void* base) const noexcept { return static_cast<const uint8_t*>(base) + attn_layout.off_o; }
};

class StaticHotWeightsStore {
public:
    static constexpr uint32_t kAttnStagingSlots = 2U;

    StaticHotWeightsStore() = default;
    ~StaticHotWeightsStore();

    StaticHotWeightsStore(const StaticHotWeightsStore&) = delete;
    StaticHotWeightsStore& operator=(const StaticHotWeightsStore&) = delete;

    // Nap toan bo Router+Norms, Attention (VRAM + spillover Pinned RAM), output_norm va LM Head (output.weight)
    bool load_from_streamer(
        const MoeModelIndex&     index,
        const MemoryPlanDetails& plan_details,
        IMoeNvmeStreamer&        streamer,
        std::string&             out_error
    );

    void free_all() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    uint32_t num_layers() const noexcept { return static_cast<uint32_t>(layer_views_.size()); }
    uint32_t vram_attn_layers() const noexcept { return vram_attn_layers_; }

    const LayerHotWeightsView& layer(uint32_t layer_idx) const noexcept { return layer_views_[layer_idx]; }

    // Stream bat dong bo 1 lop Attention tu Pinned Host RAM len Staging Ring slot (0 hoac 1)
    bool stage_spill_attention_async(
        uint32_t     layer_idx,
        uint32_t     staging_slot,
        cudaStream_t h2d_stream,
        const void*& out_device_base
    ) const noexcept;

    const void* d_output_norm() const noexcept { return d_output_norm_; }
    bool        lm_head_in_vram() const noexcept { return lm_head_in_vram_; }
    const void* d_lm_head() const noexcept { return d_lm_head_; }
    const void* h_lm_head_pinned() const noexcept { return h_lm_head_pinned_; }
    uint64_t    lm_head_bytes() const noexcept { return lm_head_bytes_; }
    uint8_t     lm_head_quant_type() const noexcept { return lm_head_quant_type_; }

    uint64_t vram_allocated_bytes() const noexcept { return vram_allocated_bytes_; }
    uint64_t host_pinned_allocated_bytes() const noexcept { return host_pinned_allocated_bytes_; }

private:
    bool                             loaded_                      = false;
    uint32_t                         vram_attn_layers_            = 0U;
    bool                             lm_head_in_vram_             = false;
    uint64_t                         lm_head_bytes_               = 0ULL;
    uint8_t                          lm_head_quant_type_          = kQuantUnknown;

    void*                            d_router_norm_pool_          = nullptr;
    void*                            d_output_norm_               = nullptr;
    void*                            d_vram_attn_pool_            = nullptr;
    void*                            d_attn_staging_pool_         = nullptr;
    uint32_t                         attn_staging_slot_bytes_     = 0U;
    void*                            d_lm_head_                   = nullptr;

    void*                            h_spill_attn_pinned_         = nullptr;
    void*                            h_lm_head_pinned_            = nullptr;

    uint64_t                         vram_allocated_bytes_        = 0ULL;
    uint64_t                         host_pinned_allocated_bytes_ = 0ULL;
    std::vector<LayerHotWeightsView> layer_views_;
};

} // namespace vortex::moe
