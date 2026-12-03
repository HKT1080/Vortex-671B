#pragma once

#include "vortex_moe_contracts.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vortex::moe {

struct GgufShardInfo {
    uint16_t    shard_id            = 0;
    std::string file_path;
    uint64_t    file_size_bytes     = 0;
    uint32_t    gguf_version        = 0;
    uint32_t    alignment           = 32;
    uint64_t    tensor_count        = 0;
    uint64_t    metadata_kv_count   = 0;
    uint64_t    data_section_offset = 0;
};

struct MoeModelIndex {
    std::string                   architecture;
    std::string                   model_name;
    Qwen3MoeConfig                config;
    std::vector<GgufShardInfo>    shards;

    // Global tensors
    GgufTensorSpan                token_embd;
    GgufTensorSpan                output_norm;
    GgufTensorSpan                output; // Neu tied embeddings thi tham chieu sang token_embd
    bool                          tied_embeddings = false;

    // Per-layer descriptors (size == config.num_layers)
    std::vector<MoeLayerDiskDesc> layers;

    // Thong ke kich thuoc tong hop
    uint64_t total_disk_bytes          = 0;
    uint64_t total_attention_bytes     = 0;
    uint64_t total_router_norm_bytes   = 0;
    uint64_t total_experts_bytes       = 0;
    uint32_t max_expert_packed_bytes   = 0;
    uint32_t min_expert_packed_bytes   = 0;
    uint32_t max_expert_bounce_bytes   = 0;
    uint64_t total_tensors_indexed     = 0;
    uint64_t unknown_tensors_skipped   = 0;

    bool is_valid() const noexcept {
        return !shards.empty()
            && !layers.empty()
            && layers.size() == config.num_layers
            && token_embd.is_valid()
            && output_norm.is_valid()
            && output.is_valid();
    }
};

class GgufSplitLoader {
public:
    // Chap nhan 1 trong 3 dang input_path:
    //  1) Duong dan toi manh bat ky *-0000X-of-0000N.gguf (tu dong gom du N manh theo thu tu)
    //  2) Duong dan toi thu muc chua bo split (tu dong bo qua file single .gguf nhu Draft 1.7B)
    //  3) Duong dan toi 1 file .gguf don le (non-split)
    static bool discover_shards(
        const std::string&        input_path,
        std::vector<std::string>& out_shard_paths,
        std::string&              out_error
    );

    // Doc metadata + bang tensor cua toan bo cac manh split va kiem tra chat che kich thuoc tung quant
    static bool load(
        const std::string& input_path,
        MoeModelIndex&     out_index,
        std::string&       out_error
    );

    // Xuat bao cao tong hop kich thuoc va phan bo quant cua bo model
    static std::string format_summary(const MoeModelIndex& index);
};

} // namespace vortex::moe
