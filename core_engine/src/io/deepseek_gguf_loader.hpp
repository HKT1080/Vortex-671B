#pragma once

#include "deepseek_v3_contracts.hpp"
#include "io/gguf_split_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::deepseek {

struct DeepSeekModelIndex {
    std::string                                architecture;
    std::string                                model_name;
    DeepSeekV3Config                           config{};
    std::vector<vortex::moe::GgufShardInfo>    shards;

    // Global tensors
    vortex::moe::GgufTensorSpan                token_embd{};
    vortex::moe::GgufTensorSpan                output_norm{};
    vortex::moe::GgufTensorSpan                output{};
    bool                                       tied_embeddings = false;

    // 61 layers (L0..L2 Dense, L3..L60 MoE)
    std::vector<DeepSeekLayerDiskDesc>         layers;

    // Thong ke kich thuoc tong hop (tinh tu byte thuc te trong GGUF)
    uint64_t total_disk_bytes                  = 0ULL;
    uint64_t total_mla_active_bytes            = 0ULL;
    uint64_t total_shared_expert_bytes         = 0ULL;
    uint64_t total_dense_ffn_bytes             = 0ULL;
    uint64_t total_router_norm_disk_bytes      = 0ULL;
    uint64_t total_router_vram_f16_bytes       = 0ULL;
    uint64_t total_routed_experts_bytes        = 0ULL;
    uint64_t max_hot_layer_bytes               = 0ULL;
    uint64_t max_moe_hot_layer_bytes           = 0ULL;

    // Thong ke Dual-Slab cho Routed Experts
    uint32_t min_expert_packed_bytes           = 0U;
    uint32_t max_expert_packed_bytes           = 0U;
    uint32_t avg_expert_packed_bytes           = 0U;
    uint32_t standard_slab_packed_bytes        = 0U;
    uint32_t super_slab_packed_bytes           = 0U;
    uint32_t num_standard_moe_layers           = 0U;
    uint32_t num_super_moe_layers              = 0U;
    uint32_t max_expert_bounce_bytes           = 0U;

    // Thong ke dinh dang & kiem chung
    bool     all_layers_have_split_kv_b        = false;
    bool     all_layers_have_fused_kv_b        = false;
    uint32_t num_layers_with_router_bias       = 0U;
    uint64_t total_tensors_indexed             = 0ULL;
    uint64_t mtp_tensors_skipped               = 0ULL; // blk.61.* hoac nextn.* neu file co giu lai
    uint64_t unknown_tensors_skipped           = 0ULL;

    bool is_valid() const noexcept {
        return !shards.empty()
            && !layers.empty()
            && layers.size() == config.num_layers
            && token_embd.is_valid()
            && output_norm.is_valid()
            && output.is_valid();
    }
};

class DeepSeekGgufLoader {
public:
    // Tai su dung bo phat hien shard da duoc kiem chung cua Vortex-MoE:
    // ho tro duong dan thu muc, file bat ky trong bo split, hoac 1 file .gguf don le.
    static bool discover_shards(
        const std::string&        input_path,
        std::vector<std::string>& out_shard_paths,
        std::string&              out_error
    );

    // Doc metadata (shard 0) + bang chi muc tensor cua toan bo cac manh split deepseek2
    static bool load(
        const std::string&  input_path,
        DeepSeekModelIndex& out_index,
        std::string&        out_error
    );

    // Xuat bao cao tong quan kien truc, YaRN, Dual-Slab va ngan sach byte thuc te
    static std::string format_summary(const DeepSeekModelIndex& index);

    // Xuat bang chi tiet quant & dung luong tung layer L0..L60
    static std::string format_layer_table(const DeepSeekModelIndex& index);
};

} // namespace vortex::deepseek
