#include "memory/static_hot_weights.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>

namespace vortex::moe {

namespace {

bool cuda_check_str(cudaError_t err, const char* what, std::string& out_error) {
    if (err == cudaSuccess) return true;
    std::ostringstream oss;
    oss << what << " that bai: " << cudaGetErrorString(err);
    out_error = oss.str();
    return false;
}

bool upload_span_to_vram(
    IMoeNvmeStreamer&     streamer,
    const GgufTensorSpan& span,
    void*                 d_dst,
    void*                 h_stage_pinned,
    size_t                stage_cap_bytes,
    std::string&          out_error
) {
    uint64_t offset = 0ULL;
    uint64_t remain = span.total_bytes;
    auto*    d_ptr  = static_cast<uint8_t*>(d_dst);

    while (remain > 0ULL) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(remain, static_cast<uint64_t>(stage_cap_bytes))
        );
        if (!streamer.read_span_sync(span, offset, chunk, h_stage_pinned)) {
            out_error = "read_span_sync that bai khi nap tensor len VRAM.";
            return false;
        }
        if (!cuda_check_str(
                cudaMemcpy(d_ptr + offset, h_stage_pinned, chunk, cudaMemcpyHostToDevice),
                "cudaMemcpy H2D static weight",
                out_error)) {
            return false;
        }
        offset += static_cast<uint64_t>(chunk);
        remain -= static_cast<uint64_t>(chunk);
    }
    return true;
}

AttnWeightOffsets build_attn_offsets(const MoeLayerDiskDesc& L) noexcept {
    AttnWeightOffsets o{};
    o.off_q       = 0U;
    o.off_k       = static_cast<uint32_t>(align_up_u64(L.attn_q.total_bytes, kTensorAlignBytes));
    o.off_v       = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(o.off_k) + L.attn_k.total_bytes, kTensorAlignBytes));
    o.off_o       = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(o.off_v) + L.attn_v.total_bytes, kTensorAlignBytes));
    o.total_bytes = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(o.off_o) + L.attn_o.total_bytes, kSectorBytes));
    o.type_q      = L.attn_q.quant_type;
    o.type_k      = L.attn_k.quant_type;
    o.type_v      = L.attn_v.quant_type;
    o.type_o      = L.attn_o.quant_type;
    return o;
}

} // namespace

StaticHotWeightsStore::~StaticHotWeightsStore() {
    free_all();
}

void StaticHotWeightsStore::free_all() noexcept {
    if (d_router_norm_pool_ != nullptr) {
        cudaFree(d_router_norm_pool_);
        d_router_norm_pool_ = nullptr;
    }
    d_output_norm_ = nullptr;

    if (d_vram_attn_pool_ != nullptr) {
        cudaFree(d_vram_attn_pool_);
        d_vram_attn_pool_ = nullptr;
    }
    if (d_attn_staging_pool_ != nullptr) {
        cudaFree(d_attn_staging_pool_);
        d_attn_staging_pool_ = nullptr;
    }
    if (d_lm_head_ != nullptr) {
        cudaFree(d_lm_head_);
        d_lm_head_ = nullptr;
    }
    if (h_spill_attn_pinned_ != nullptr) {
        cudaFreeHost(h_spill_attn_pinned_);
        h_spill_attn_pinned_ = nullptr;
    }
    if (h_lm_head_pinned_ != nullptr) {
        cudaFreeHost(h_lm_head_pinned_);
        h_lm_head_pinned_ = nullptr;
    }

    layer_views_.clear();
    loaded_                      = false;
    vram_attn_layers_            = 0U;
    lm_head_in_vram_             = false;
    lm_head_bytes_               = 0ULL;
    lm_head_quant_type_          = kQuantUnknown;
    attn_staging_slot_bytes_     = 0U;
    vram_allocated_bytes_        = 0ULL;
    host_pinned_allocated_bytes_ = 0ULL;
}

bool StaticHotWeightsStore::load_from_streamer(
    const MoeModelIndex&     index,
    const MemoryPlanDetails& plan_details,
    IMoeNvmeStreamer&        streamer,
    std::string&             out_error
) {
    free_all();
    out_error.clear();

    if (!index.is_valid()) {
        out_error = "StaticHotWeightsStore: MoeModelIndex khong hop le.";
        return false;
    }

    const uint32_t num_layers = index.config.num_layers;
    vram_attn_layers_         = std::min(plan_details.plan.vram_attn_layers, num_layers);
    lm_head_in_vram_          = plan_details.plan.lm_head_in_vram;
    lm_head_bytes_            = index.output.total_bytes;
    lm_head_quant_type_       = index.output.quant_type;

    // 1. Tinh tong kich thuoc tung pool
    uint64_t router_norm_pool_bytes = align_up_u64(index.output_norm.total_bytes, kTensorAlignBytes);
    uint64_t vram_attn_pool_bytes   = 0ULL;
    uint64_t spill_attn_pool_bytes  = 0ULL;
    uint32_t max_spill_layer_bytes  = 0U;

    layer_views_.assign(num_layers, LayerHotWeightsView{});

    for (uint32_t l = 0U; l < num_layers; ++l) {
        const auto& L = index.layers[l];
        router_norm_pool_bytes += MemoryTierPlanner::compute_layer_router_norm_packed_bytes(L);

        const AttnWeightOffsets ao = build_attn_offsets(L);
        layer_views_[l].attn_layout = ao;
        layer_views_[l].type_router = L.ffn_gate_inp.quant_type;

        if (l < vram_attn_layers_) {
            layer_views_[l].attn_on_vram = true;
            vram_attn_pool_bytes += ao.total_bytes;
        } else {
            layer_views_[l].attn_on_vram = false;
            spill_attn_pool_bytes += ao.total_bytes;
            max_spill_layer_bytes  = std::max(max_spill_layer_bytes, ao.total_bytes);
        }
    }

    // 2. Cap phat cac pool VRAM & Pinned Host
    if (!cuda_check_str(cudaMalloc(&d_router_norm_pool_, router_norm_pool_bytes),
                        "cudaMalloc d_router_norm_pool_", out_error)) {
        free_all();
        return false;
    }
    vram_allocated_bytes_ += router_norm_pool_bytes;

    if (vram_attn_pool_bytes > 0ULL) {
        if (!cuda_check_str(cudaMalloc(&d_vram_attn_pool_, vram_attn_pool_bytes),
                            "cudaMalloc d_vram_attn_pool_", out_error)) {
            free_all();
            return false;
        }
        vram_allocated_bytes_ += vram_attn_pool_bytes;
    }

    if (spill_attn_pool_bytes > 0ULL) {
        attn_staging_slot_bytes_ = max_spill_layer_bytes;
        const uint64_t staging_total = static_cast<uint64_t>(kAttnStagingSlots) * attn_staging_slot_bytes_;
        if (!cuda_check_str(cudaMalloc(&d_attn_staging_pool_, staging_total),
                            "cudaMalloc d_attn_staging_pool_", out_error)) {
            free_all();
            return false;
        }
        vram_allocated_bytes_ += staging_total;

        if (!cuda_check_str(cudaHostAlloc(&h_spill_attn_pinned_, spill_attn_pool_bytes, cudaHostAllocDefault),
                            "cudaHostAlloc h_spill_attn_pinned_", out_error)) {
            free_all();
            return false;
        }
        host_pinned_allocated_bytes_ += spill_attn_pool_bytes;
    }

    const uint64_t lm_alloc_bytes = align_up_u64(index.output.total_bytes, kSectorBytes);
    if (lm_head_in_vram_) {
        if (!cuda_check_str(cudaMalloc(&d_lm_head_, lm_alloc_bytes),
                            "cudaMalloc d_lm_head_", out_error)) {
            free_all();
            return false;
        }
        vram_allocated_bytes_ += lm_alloc_bytes;
    } else {
        if (!cuda_check_str(cudaHostAlloc(&h_lm_head_pinned_, lm_alloc_bytes, cudaHostAllocDefault),
                            "cudaHostAlloc h_lm_head_pinned_", out_error)) {
            free_all();
            return false;
        }
        host_pinned_allocated_bytes_ += lm_alloc_bytes;
    }

    // 3. Bo dem transfer Pinned tam (32 MiB) cho luong NVMe -> VRAM luc khoi dong
    constexpr size_t kTransferBufBytes = 32ULL * 1024ULL * 1024ULL;
    void* h_transfer_buf = nullptr;
    if (!cuda_check_str(cudaHostAlloc(&h_transfer_buf, kTransferBufBytes, cudaHostAllocDefault),
                        "cudaHostAlloc transfer scratch", out_error)) {
        free_all();
        return false;
    }

    auto release_temp = [&]() noexcept {
        if (h_transfer_buf != nullptr) {
            cudaFreeHost(h_transfer_buf);
            h_transfer_buf = nullptr;
        }
    };

    // 4. Nap output_norm + 94 lop Router/Norms + Attention
    auto* d_rn_cursor = static_cast<uint8_t*>(d_router_norm_pool_);
    d_output_norm_    = d_rn_cursor;
    if (!upload_span_to_vram(streamer, index.output_norm, d_output_norm_, h_transfer_buf, kTransferBufBytes, out_error)) {
        release_temp();
        free_all();
        return false;
    }
    d_rn_cursor += align_up_u64(index.output_norm.total_bytes, kTensorAlignBytes);

    auto* d_attn_cursor = static_cast<uint8_t*>(d_vram_attn_pool_);
    auto* h_attn_cursor = static_cast<uint8_t*>(h_spill_attn_pinned_);

    for (uint32_t l = 0U; l < num_layers; ++l) {
        const auto& L = index.layers[l];
        auto&       V = layer_views_[l];

        // 4a. Nap 5 tensor Norms + Router len VRAM
        const GgufTensorSpan* rn_spans[5] = {
            &L.attn_norm, &L.attn_q_norm, &L.attn_k_norm, &L.ffn_norm, &L.ffn_gate_inp
        };
        const void** rn_ptrs[5] = {
            &V.d_attn_norm, &V.d_attn_q_norm, &V.d_attn_k_norm, &V.d_ffn_norm, &V.d_router_w
        };
        for (int i = 0; i < 5; ++i) {
            *rn_ptrs[i] = d_rn_cursor;
            if (!upload_span_to_vram(streamer, *rn_spans[i], d_rn_cursor, h_transfer_buf, kTransferBufBytes, out_error)) {
                release_temp();
                free_all();
                return false;
            }
            d_rn_cursor += align_up_u64(rn_spans[i]->total_bytes, kTensorAlignBytes);
        }

        // 4b. Nap Attention Q/K/V/O vao VRAM hoac Pinned Host RAM
        const auto& ao = V.attn_layout;
        if (V.attn_on_vram) {
            V.d_attn_base = d_attn_cursor;
            if (!upload_span_to_vram(streamer, L.attn_q, d_attn_cursor + ao.off_q, h_transfer_buf, kTransferBufBytes, out_error) ||
                !upload_span_to_vram(streamer, L.attn_k, d_attn_cursor + ao.off_k, h_transfer_buf, kTransferBufBytes, out_error) ||
                !upload_span_to_vram(streamer, L.attn_v, d_attn_cursor + ao.off_v, h_transfer_buf, kTransferBufBytes, out_error) ||
                !upload_span_to_vram(streamer, L.attn_o, d_attn_cursor + ao.off_o, h_transfer_buf, kTransferBufBytes, out_error)) {
                release_temp();
                free_all();
                return false;
            }
            d_attn_cursor += ao.total_bytes;
        } else {
            V.h_attn_base = h_attn_cursor;
            if (!streamer.read_span_sync(L.attn_q, 0ULL, static_cast<size_t>(L.attn_q.total_bytes), h_attn_cursor + ao.off_q) ||
                !streamer.read_span_sync(L.attn_k, 0ULL, static_cast<size_t>(L.attn_k.total_bytes), h_attn_cursor + ao.off_k) ||
                !streamer.read_span_sync(L.attn_v, 0ULL, static_cast<size_t>(L.attn_v.total_bytes), h_attn_cursor + ao.off_v) ||
                !streamer.read_span_sync(L.attn_o, 0ULL, static_cast<size_t>(L.attn_o.total_bytes), h_attn_cursor + ao.off_o)) {
                out_error = "read_span_sync that bai khi nap Spillover Attention vao Pinned RAM tai layer "
                          + std::to_string(l);
                release_temp();
                free_all();
                return false;
            }
            h_attn_cursor += ao.total_bytes;
        }
    }

    // 5. Nap LM Head (output.weight)
    if (lm_head_in_vram_) {
        if (!upload_span_to_vram(streamer, index.output, d_lm_head_, h_transfer_buf, kTransferBufBytes, out_error)) {
            release_temp();
            free_all();
            return false;
        }
    } else {
        if (!streamer.read_span_sync(
                index.output, 0ULL, static_cast<size_t>(index.output.total_bytes), h_lm_head_pinned_)) {
            out_error = "read_span_sync that bai khi nap output.weight (LM Head) vao Pinned RAM.";
            release_temp();
            free_all();
            return false;
        }
    }

    release_temp();
    loaded_ = true;
    return true;
}

bool StaticHotWeightsStore::stage_spill_attention_async(
    uint32_t     layer_idx,
    uint32_t     staging_slot,
    cudaStream_t h2d_stream,
    const void*& out_device_base
) const noexcept {
    out_device_base = nullptr;
    if (!loaded_ || layer_idx >= layer_views_.size()) {
        return false;
    }
    const auto& V = layer_views_[layer_idx];
    if (V.attn_on_vram) {
        out_device_base = V.d_attn_base;
        return true;
    }
    if (d_attn_staging_pool_ == nullptr || V.h_attn_base == nullptr) {
        return false;
    }

    const uint32_t slot = staging_slot % kAttnStagingSlots;
    auto* d_dst = static_cast<uint8_t*>(d_attn_staging_pool_)
                + static_cast<size_t>(slot) * static_cast<size_t>(attn_staging_slot_bytes_);
    if (cudaMemcpyAsync(d_dst, V.h_attn_base, V.attn_layout.total_bytes, cudaMemcpyHostToDevice, h2d_stream) != cudaSuccess) {
        return false;
    }
    out_device_base = d_dst;
    return true;
}

} // namespace vortex::moe
