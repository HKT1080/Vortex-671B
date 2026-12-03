#include "io/deepseek_gguf_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>

namespace vortex::deepseek {

namespace {

constexpr uint32_t kGgufMagic          = 0x46554747U; // "GGUF" little-endian
constexpr uint32_t kGgufMinVersion     = 2U;
constexpr uint32_t kGgufMaxVersion     = 3U;
constexpr size_t   kReaderBufBytes     = 256ULL * 1024ULL;
constexpr uint64_t kMaxSafeStringBytes = 64ULL * 1024ULL * 1024ULL;

enum GgufValueType : uint32_t {
    kGgufTypeUint8   = 0,
    kGgufTypeInt8    = 1,
    kGgufTypeUint16  = 2,
    kGgufTypeInt16   = 3,
    kGgufTypeUint32  = 4,
    kGgufTypeInt32   = 5,
    kGgufTypeFloat32 = 6,
    kGgufTypeBool    = 7,
    kGgufTypeString  = 8,
    kGgufTypeArray   = 9,
    kGgufTypeUint64  = 10,
    kGgufTypeInt64   = 11,
    kGgufTypeFloat64 = 12
};

inline bool seek64(std::FILE* fp, uint64_t offset, int origin) noexcept {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<__int64>(offset), origin) == 0;
#else
    return fseeko(fp, static_cast<off_t>(offset), origin) == 0;
#endif
}

inline int64_t tell64(std::FILE* fp) noexcept {
#ifdef _WIN32
    return static_cast<int64_t>(_ftelli64(fp));
#else
    return static_cast<int64_t>(ftello(fp));
#endif
}

class BufferedGgufReader {
public:
    BufferedGgufReader() = default;
    ~BufferedGgufReader() { close(); }

    BufferedGgufReader(const BufferedGgufReader&) = delete;
    BufferedGgufReader& operator=(const BufferedGgufReader&) = delete;

    bool open(const std::string& path, std::string& out_error) {
        close();
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) {
            out_error = "Khong the mo file GGUF: " + path;
            return false;
        }

        io_buf_.resize(kReaderBufBytes);
        std::setvbuf(fp_, io_buf_.data(), _IOFBF, io_buf_.size());

        if (!seek64(fp_, 0ULL, SEEK_END)) {
            out_error = "Khong the seek cuoi file GGUF: " + path;
            close();
            return false;
        }
        const int64_t end_pos = tell64(fp_);
        if (end_pos <= 0) {
            out_error = "File GGUF rong hoac loi kich thuoc: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<uint64_t>(end_pos);
        if (!seek64(fp_, 0ULL, SEEK_SET)) {
            out_error = "Khong the seek dau file GGUF: " + path;
            close();
            return false;
        }
        pos_ = 0ULL;
        return true;
    }

    void close() noexcept {
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
        file_size_ = 0ULL;
        pos_       = 0ULL;
    }

    uint64_t file_size() const noexcept { return file_size_; }
    uint64_t pos() const noexcept { return pos_; }
    uint64_t remaining() const noexcept { return (pos_ <= file_size_) ? (file_size_ - pos_) : 0ULL; }

    bool read_exact(void* dst, size_t bytes) noexcept {
        if (bytes == 0ULL) {
            return true;
        }
        if (bytes > remaining()) {
            return false;
        }
        const size_t got = std::fread(dst, 1ULL, bytes, fp_);
        if (got != bytes) {
            return false;
        }
        pos_ += bytes;
        return true;
    }

    bool skip_bytes(uint64_t bytes) noexcept {
        if (bytes == 0ULL) {
            return true;
        }
        if (bytes > remaining()) {
            return false;
        }
        const uint64_t target = pos_ + bytes;
        if (!seek64(fp_, target, SEEK_SET)) {
            return false;
        }
        pos_ = target;
        return true;
    }

    template <typename T>
    bool read_pod(T& out_val) noexcept {
        return read_exact(&out_val, sizeof(T));
    }

    bool read_string(std::string& out_str) {
        uint64_t len = 0ULL;
        if (!read_pod(len)) {
            return false;
        }
        if (len > kMaxSafeStringBytes || len > remaining()) {
            return false;
        }
        out_str.resize(static_cast<size_t>(len));
        if (len > 0ULL && !read_exact(out_str.data(), static_cast<size_t>(len))) {
            return false;
        }
        return true;
    }

    bool skip_string() noexcept {
        uint64_t len = 0ULL;
        if (!read_pod(len)) {
            return false;
        }
        if (len > remaining()) {
            return false;
        }
        return skip_bytes(len);
    }

    static uint64_t scalar_byte_size(uint32_t vtype) noexcept {
        switch (vtype) {
            case kGgufTypeUint8:
            case kGgufTypeInt8:
            case kGgufTypeBool:    return 1ULL;
            case kGgufTypeUint16:
            case kGgufTypeInt16:   return 2ULL;
            case kGgufTypeUint32:
            case kGgufTypeInt32:
            case kGgufTypeFloat32: return 4ULL;
            case kGgufTypeUint64:
            case kGgufTypeInt64:
            case kGgufTypeFloat64: return 8ULL;
            default:               return 0ULL;
        }
    }

    bool skip_value(uint32_t vtype) noexcept {
        const uint64_t fixed = scalar_byte_size(vtype);
        if (fixed > 0ULL) {
            return skip_bytes(fixed);
        }
        if (vtype == kGgufTypeString) {
            return skip_string();
        }
        if (vtype == kGgufTypeArray) {
            uint32_t elem_type = 0U;
            uint64_t count     = 0ULL;
            if (!read_pod(elem_type) || !read_pod(count)) {
                return false;
            }
            const uint64_t elem_fixed = scalar_byte_size(elem_type);
            if (elem_fixed > 0ULL) {
                if (count > remaining() / elem_fixed) {
                    return false;
                }
                return skip_bytes(count * elem_fixed);
            }
            for (uint64_t i = 0ULL; i < count; ++i) {
                if (!skip_value(elem_type)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    bool read_u64_coerced(uint32_t vtype, uint64_t& out_val) noexcept {
        switch (vtype) {
            case kGgufTypeUint8:  { uint8_t  v = 0; if (!read_pod(v)) return false; out_val = v; return true; }
            case kGgufTypeInt8:   { int8_t   v = 0; if (!read_pod(v)) return false; if (v < 0) return false; out_val = static_cast<uint64_t>(v); return true; }
            case kGgufTypeUint16: { uint16_t v = 0; if (!read_pod(v)) return false; out_val = v; return true; }
            case kGgufTypeInt16:  { int16_t  v = 0; if (!read_pod(v)) return false; if (v < 0) return false; out_val = static_cast<uint64_t>(v); return true; }
            case kGgufTypeUint32: { uint32_t v = 0; if (!read_pod(v)) return false; out_val = v; return true; }
            case kGgufTypeInt32:  { int32_t  v = 0; if (!read_pod(v)) return false; if (v < 0) return false; out_val = static_cast<uint64_t>(v); return true; }
            case kGgufTypeUint64: { uint64_t v = 0; if (!read_pod(v)) return false; out_val = v; return true; }
            case kGgufTypeInt64:  { int64_t  v = 0; if (!read_pod(v)) return false; if (v < 0) return false; out_val = static_cast<uint64_t>(v); return true; }
            default: return false;
        }
    }

    bool read_i64_coerced(uint32_t vtype, int64_t& out_val) noexcept {
        switch (vtype) {
            case kGgufTypeUint8:  { uint8_t  v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeInt8:   { int8_t   v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeUint16: { uint16_t v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeInt16:  { int16_t  v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeUint32: { uint32_t v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeInt32:  { int32_t  v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeUint64: { uint64_t v = 0; if (!read_pod(v)) return false; out_val = static_cast<int64_t>(v); return true; }
            case kGgufTypeInt64:  { int64_t  v = 0; if (!read_pod(v)) return false; out_val = v; return true; }
            default: return false;
        }
    }

    bool read_f32_coerced(uint32_t vtype, float& out_val) noexcept {
        switch (vtype) {
            case kGgufTypeFloat32: { float    v = 0.0f; if (!read_pod(v)) return false; out_val = v; return true; }
            case kGgufTypeFloat64: { double   v = 0.0;  if (!read_pod(v)) return false; out_val = static_cast<float>(v); return true; }
            case kGgufTypeUint32:  { uint32_t v = 0U;   if (!read_pod(v)) return false; out_val = static_cast<float>(v); return true; }
            case kGgufTypeInt32:   { int32_t  v = 0;    if (!read_pod(v)) return false; out_val = static_cast<float>(v); return true; }
            default: return false;
        }
    }

    bool read_bool_coerced(uint32_t vtype, bool& out_val) noexcept {
        if (vtype == kGgufTypeBool) {
            uint8_t v = 0U;
            if (!read_pod(v)) return false;
            out_val = (v != 0U);
            return true;
        }
        uint64_t u = 0ULL;
        if (read_u64_coerced(vtype, u)) {
            out_val = (u != 0ULL);
            return true;
        }
        return false;
    }

private:
    std::FILE*        fp_        = nullptr;
    uint64_t          file_size_ = 0ULL;
    uint64_t          pos_       = 0ULL;
    std::vector<char> io_buf_;
};

struct RawTensorEntry {
    std::string name;
    uint16_t    shard_id   = 0U;
    uint8_t     quant_type = vortex::moe::kQuantUnknown;
    uint8_t     n_dims     = 0U;
    uint64_t    ne[4]      = {1ULL, 1ULL, 1ULL, 1ULL};
    uint64_t    rel_offset = 0ULL;
};

struct ParsedMetaFlags {
    bool     has_key_length_nope = false;
    bool     has_key_length      = false;
    bool     has_rope_dim        = false;
    bool     has_vocab_size      = false;
    uint32_t key_length_total    = 0U;
    uint32_t rope_dim            = 0U;
    uint32_t tokenizer_tokens    = 0U;
    uint32_t split_no            = 0U;
    uint32_t split_count         = 1U;
    bool     has_split_no        = false;
};

bool parse_blk_tensor_name(
    std::string_view  name,
    uint32_t&         out_layer_idx,
    std::string_view& out_suffix
) noexcept {
    constexpr std::string_view kPrefix = "blk.";
    if (name.size() <= kPrefix.size() || name.substr(0, kPrefix.size()) != kPrefix) {
        return false;
    }
    size_t pos = kPrefix.size();
    if (pos >= name.size() || name[pos] < '0' || name[pos] > '9') {
        return false;
    }
    uint32_t idx = 0U;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        idx = idx * 10U + static_cast<uint32_t>(name[pos] - '0');
        ++pos;
    }
    if (pos >= name.size() || name[pos] != '.') {
        return false;
    }
    out_layer_idx = idx;
    out_suffix    = name.substr(pos + 1ULL);
    return !out_suffix.empty();
}

const char* rope_scaling_name(DeepSeekRopeScalingType t) noexcept {
    switch (t) {
        case DeepSeekRopeScalingType::kNone:   return "none";
        case DeepSeekRopeScalingType::kLinear: return "linear";
        case DeepSeekRopeScalingType::kYarn:   return "yarn";
        default:                               return "unknown";
    }
}

const char* gating_func_name(DeepSeekGatingFunc g) noexcept {
    switch (g) {
        case DeepSeekGatingFunc::kSoftmax: return "softmax";
        case DeepSeekGatingFunc::kSigmoid: return "sigmoid";
        default:                           return "unknown";
    }
}

double bytes_to_mib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double bytes_to_gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

bool parse_metadata_kv(
    BufferedGgufReader& reader,
    bool                is_primary_shard,
    DeepSeekModelIndex& out_index,
    uint32_t&           shard_alignment,
    ParsedMetaFlags&    flags,
    std::string&        out_error
) {
    std::string key;
    uint32_t    vtype = 0U;
    if (!reader.read_string(key) || !reader.read_pod(vtype)) {
        out_error = "Loi doc metadata key/type trong GGUF.";
        return false;
    }

    auto read_u32 = [&](uint32_t& dst) -> bool {
        uint64_t v = 0ULL;
        if (!reader.read_u64_coerced(vtype, v)) return false;
        dst = static_cast<uint32_t>(v);
        return true;
    };
    auto read_i32 = [&](int32_t& dst) -> bool {
        int64_t v = 0LL;
        if (!reader.read_i64_coerced(vtype, v)) return false;
        dst = static_cast<int32_t>(v);
        return true;
    };

    if (key == "general.alignment") {
        uint32_t al = 32U;
        if (!read_u32(al)) {
            out_error = "Loi doc general.alignment.";
            return false;
        }
        if (al > 0U) {
            shard_alignment = al;
        }
        return true;
    }
    if (key == "split.no") {
        if (!read_u32(flags.split_no)) {
            out_error = "Loi doc split.no.";
            return false;
        }
        flags.has_split_no = true;
        return true;
    }
    if (key == "split.count") {
        if (!read_u32(flags.split_count)) {
            out_error = "Loi doc split.count.";
            return false;
        }
        return true;
    }

    // Cac shard phu (> 0) chi can alignment va split info
    if (!is_primary_shard) {
        if (!reader.skip_value(vtype)) {
            out_error = "Loi bo qua metadata tren shard phu tai key: " + key;
            return false;
        }
        return true;
    }

    auto& cfg = out_index.config;

    if (key == "general.architecture" && vtype == kGgufTypeString) {
        return reader.read_string(out_index.architecture);
    }
    if (key == "general.name" && vtype == kGgufTypeString) {
        return reader.read_string(out_index.model_name);
    }

    // Core DeepSeek2 metadata
    if (key == "deepseek2.block_count") {
        return read_u32(cfg.num_layers);
    }
    if (key == "deepseek2.leading_dense_block_count") {
        return read_u32(cfg.leading_dense_blocks);
    }
    if (key == "deepseek2.embedding_length") {
        return read_u32(cfg.hidden_dim);
    }
    if (key == "deepseek2.feed_forward_length") {
        return read_u32(cfg.dense_inter_dim);
    }
    if (key == "deepseek2.expert_feed_forward_length") {
        return read_u32(cfg.moe_inter_dim);
    }
    if (key == "deepseek2.expert_count") {
        return read_u32(cfg.num_experts);
    }
    if (key == "deepseek2.expert_used_count") {
        return read_u32(cfg.top_k_experts);
    }
    if (key == "deepseek2.expert_shared_count") {
        return read_u32(cfg.num_shared_experts);
    }
    if (key == "deepseek2.expert_group_count") {
        return read_u32(cfg.expert_group_count);
    }
    if (key == "deepseek2.expert_groups_used_count") {
        return read_u32(cfg.expert_groups_used);
    }
    if (key == "deepseek2.expert_weights_scale") {
        return reader.read_f32_coerced(vtype, cfg.routed_scaling_factor);
    }
    if (key == "deepseek2.expert_weights_norm") {
        return reader.read_bool_coerced(vtype, cfg.expert_weights_norm);
    }
    if (key == "deepseek2.expert_gating_func") {
        uint32_t g = 2U;
        if (!read_u32(g)) return false;
        cfg.gating_func = (g == 1U) ? DeepSeekGatingFunc::kSoftmax : DeepSeekGatingFunc::kSigmoid;
        return true;
    }
    if (key == "deepseek2.context_length") {
        return read_u32(cfg.model_context_length);
    }
    if (key == "deepseek2.vocab_size") {
        if (!read_u32(cfg.vocab_size)) return false;
        flags.has_vocab_size = true;
        return true;
    }

    // MLA Attention metadata
    if (key == "deepseek2.attention.head_count") {
        return read_u32(cfg.num_heads);
    }
    if (key == "deepseek2.attention.head_count_kv") {
        return read_u32(cfg.num_kv_heads);
    }
    if (key == "deepseek2.attention.q_lora_rank") {
        return read_u32(cfg.q_lora_rank);
    }
    if (key == "deepseek2.attention.kv_lora_rank") {
        return read_u32(cfg.kv_lora_rank);
    }
    if (key == "deepseek2.attention.key_length_nope") {
        if (!read_u32(cfg.qk_nope_head_dim)) return false;
        flags.has_key_length_nope = true;
        return true;
    }
    if (key == "deepseek2.attention.key_length") {
        if (!read_u32(flags.key_length_total)) return false;
        flags.has_key_length = true;
        return true;
    }
    if (key == "deepseek2.attention.value_length") {
        return read_u32(cfg.v_head_dim);
    }
    if (key == "deepseek2.attention.layer_norm_rms_epsilon") {
        return reader.read_f32_coerced(vtype, cfg.rms_eps);
    }

    // RoPE & YaRN metadata
    if (key == "deepseek2.rope.dimension_count") {
        if (!read_u32(flags.rope_dim)) return false;
        cfg.qk_rope_head_dim = flags.rope_dim;
        flags.has_rope_dim   = true;
        return true;
    }
    if (key == "deepseek2.rope.freq_base") {
        return reader.read_f32_coerced(vtype, cfg.rope_theta);
    }
    if (key == "deepseek2.rope.scaling.type" && vtype == kGgufTypeString) {
        std::string st;
        if (!reader.read_string(st)) return false;
        if (st == "yarn") {
            cfg.yarn.type = DeepSeekRopeScalingType::kYarn;
        } else if (st == "linear") {
            cfg.yarn.type = DeepSeekRopeScalingType::kLinear;
        } else {
            cfg.yarn.type = DeepSeekRopeScalingType::kNone;
        }
        return true;
    }
    if (key == "deepseek2.rope.scaling.factor") {
        return reader.read_f32_coerced(vtype, cfg.yarn.factor);
    }
    if (key == "deepseek2.rope.scaling.original_context_length") {
        return read_u32(cfg.yarn.original_context_length);
    }
    if (key == "deepseek2.rope.scaling.beta_fast" ||
        key == "deepseek2.rope.scaling.yarn_beta_fast") {
        return reader.read_f32_coerced(vtype, cfg.yarn.beta_fast);
    }
    if (key == "deepseek2.rope.scaling.beta_slow" ||
        key == "deepseek2.rope.scaling.yarn_beta_slow") {
        return reader.read_f32_coerced(vtype, cfg.yarn.beta_slow);
    }
    if (key == "deepseek2.rope.scaling.mscale") {
        return reader.read_f32_coerced(vtype, cfg.yarn.mscale);
    }
    if (key == "deepseek2.rope.scaling.mscale_all_dim") {
        return reader.read_f32_coerced(vtype, cfg.yarn.mscale_all_dim);
    }
    if (key == "deepseek2.rope.scaling.yarn_log_multiplier") {
        return reader.read_f32_coerced(vtype, cfg.yarn.yarn_log_multiplier);
    }
    if (key == "deepseek2.rope.scaling.attn_factor") {
        return reader.read_f32_coerced(vtype, cfg.yarn.attn_factor);
    }

    // Tokenizer IDs & vocab size fallback
    if (key == "tokenizer.ggml.bos_token_id") {
        return read_i32(cfg.bos_token_id);
    }
    if (key == "tokenizer.ggml.eos_token_id") {
        return read_i32(cfg.eos_token_id);
    }
    if (key == "tokenizer.ggml.padding_token_id") {
        return read_i32(cfg.pad_token_id);
    }
    if (key == "tokenizer.ggml.tokens" && vtype == kGgufTypeArray) {
        uint32_t elem_type = 0U;
        uint64_t count     = 0ULL;
        if (!reader.read_pod(elem_type) || !reader.read_pod(count)) {
            out_error = "Loi doc mang tokenizer.ggml.tokens.";
            return false;
        }
        flags.tokenizer_tokens = static_cast<uint32_t>(count);
        for (uint64_t i = 0ULL; i < count; ++i) {
            if (!reader.skip_value(elem_type)) {
                out_error = "Loi bo qua phan tu mang tokenizer.ggml.tokens.";
                return false;
            }
        }
        return true;
    }

    if (!reader.skip_value(vtype)) {
        out_error = "Loi bo qua gia tri metadata tai key: " + key;
        return false;
    }
    return true;
}

} // namespace

bool DeepSeekGgufLoader::discover_shards(
    const std::string&        input_path,
    std::vector<std::string>& out_shard_paths,
    std::string&              out_error
) {
    return vortex::moe::GgufSplitLoader::discover_shards(input_path, out_shard_paths, out_error);
}

bool DeepSeekGgufLoader::load(
    const std::string&  input_path,
    DeepSeekModelIndex& out_index,
    std::string&        out_error
) {
    out_index = DeepSeekModelIndex{};
    out_error.clear();

    std::vector<std::string> shard_paths;
    if (!discover_shards(input_path, shard_paths, out_error)) {
        return false;
    }

    out_index.shards.reserve(shard_paths.size());
    std::vector<RawTensorEntry> all_raw_tensors;
    ParsedMetaFlags             primary_flags{};

    for (size_t s = 0ULL; s < shard_paths.size(); ++s) {
        BufferedGgufReader reader;
        if (!reader.open(shard_paths[s], out_error)) {
            return false;
        }

        uint32_t magic      = 0U;
        uint32_t version    = 0U;
        uint64_t n_tensors  = 0ULL;
        uint64_t n_kv       = 0ULL;
        if (!reader.read_pod(magic) ||
            !reader.read_pod(version) ||
            !reader.read_pod(n_tensors) ||
            !reader.read_pod(n_kv)) {
            out_error = "Header GGUF bi cat cut o shard: " + shard_paths[s];
            return false;
        }

        if (magic != kGgufMagic) {
            out_error = "Magic GGUF khong hop le o shard: " + shard_paths[s];
            return false;
        }
        if (version < kGgufMinVersion || version > kGgufMaxVersion) {
            out_error = "Phien ban GGUF khong duoc ho tro (" + std::to_string(version) + "): " + shard_paths[s];
            return false;
        }

        vortex::moe::GgufShardInfo shard_info{};
        shard_info.shard_id          = static_cast<uint16_t>(s);
        shard_info.file_path         = shard_paths[s];
        shard_info.file_size_bytes   = reader.file_size();
        shard_info.gguf_version      = version;
        shard_info.alignment         = 32U;
        shard_info.tensor_count      = n_tensors;
        shard_info.metadata_kv_count = n_kv;

        ParsedMetaFlags shard_flags{};
        for (uint64_t kv = 0ULL; kv < n_kv; ++kv) {
            if (!parse_metadata_kv(
                    reader,
                    (s == 0ULL),
                    out_index,
                    shard_info.alignment,
                    (s == 0ULL) ? primary_flags : shard_flags,
                    out_error)) {
                return false;
            }
        }

        if (s == 0ULL) {
            if (primary_flags.has_split_no && primary_flags.split_no != 0U) {
                out_error = "Shard dau tien khong phai split.no == 0: " + shard_paths[s];
                return false;
            }
            if (primary_flags.split_count > 1U &&
                primary_flags.split_count != static_cast<uint32_t>(shard_paths.size())) {
                out_error = "So manh GGUF thuc te (" + std::to_string(shard_paths.size()) +
                            ") khong khop split.count (" + std::to_string(primary_flags.split_count) + ").";
                return false;
            }
        } else if (shard_flags.has_split_no && shard_flags.split_no != static_cast<uint32_t>(s)) {
            out_error = "Thu tu shard khong khop split.no tai: " + shard_paths[s];
            return false;
        }

        all_raw_tensors.reserve(all_raw_tensors.size() + static_cast<size_t>(n_tensors));
        for (uint64_t t = 0ULL; t < n_tensors; ++t) {
            RawTensorEntry entry{};
            entry.shard_id = static_cast<uint16_t>(s);

            uint32_t n_dims_u32 = 0U;
            uint32_t qtype_u32  = 0U;
            if (!reader.read_string(entry.name) || !reader.read_pod(n_dims_u32)) {
                out_error = "Loi doc ten/so chieu tensor thu " + std::to_string(t) + " o shard " + std::to_string(s);
                return false;
            }
            if (n_dims_u32 == 0U || n_dims_u32 > 4U) {
                out_error = "So chieu tensor khong hop le (" + std::to_string(n_dims_u32) + "): " + entry.name;
                return false;
            }
            entry.n_dims = static_cast<uint8_t>(n_dims_u32);
            for (uint32_t d = 0U; d < n_dims_u32; ++d) {
                if (!reader.read_pod(entry.ne[d])) {
                    out_error = "Loi doc kich thuoc chieu cho tensor: " + entry.name;
                    return false;
                }
            }
            if (!reader.read_pod(qtype_u32) || !reader.read_pod(entry.rel_offset)) {
                out_error = "Loi doc quant_type/offset cho tensor: " + entry.name;
                return false;
            }
            if (qtype_u32 > 254U) {
                entry.quant_type = vortex::moe::kQuantUnknown;
            } else {
                entry.quant_type = static_cast<uint8_t>(qtype_u32);
            }
            all_raw_tensors.push_back(std::move(entry));
        }

        shard_info.data_section_offset = vortex::moe::align_up_u64(reader.pos(), shard_info.alignment);
        if (shard_info.data_section_offset > shard_info.file_size_bytes) {
            out_error = "data_section_offset vuot qua kich thuoc file o shard " + std::to_string(s);
            return false;
        }

        out_index.total_disk_bytes += shard_info.file_size_bytes;
        out_index.shards.push_back(std::move(shard_info));
    }

    // Hoan thien cac thong so suy dien tu metadata
    auto& cfg = out_index.config;
    if (!out_index.architecture.empty() && out_index.architecture != "deepseek2") {
        out_error = "Kien truc GGUF khong phai deepseek2 (doc duoc: '" + out_index.architecture + "').";
        return false;
    }

    if (!primary_flags.has_key_length_nope && primary_flags.has_key_length) {
        if (primary_flags.key_length_total > cfg.qk_rope_head_dim) {
            cfg.qk_nope_head_dim = primary_flags.key_length_total - cfg.qk_rope_head_dim;
        }
    }
    if (!primary_flags.has_rope_dim && primary_flags.has_key_length && primary_flags.has_key_length_nope) {
        if (primary_flags.key_length_total > cfg.qk_nope_head_dim) {
            cfg.qk_rope_head_dim = primary_flags.key_length_total - cfg.qk_nope_head_dim;
        }
    }
    if (!primary_flags.has_vocab_size && primary_flags.tokenizer_tokens > 0U) {
        cfg.vocab_size = primary_flags.tokenizer_tokens;
    }

    if (cfg.num_layers == 0U || cfg.num_layers > 256U) {
        out_error = "deepseek2.block_count khong hop le: " + std::to_string(cfg.num_layers);
        return false;
    }

    out_index.layers.resize(cfg.num_layers);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        out_index.layers[l].layer_idx = l;
        out_index.layers[l].is_dense  = cfg.is_dense_layer(l);
    }

    // Anh xa toan bo tensor vao DeepSeekModelIndex va kiem tra bounds tung byte
    for (const RawTensorEntry& raw : all_raw_tensors) {
        const auto& shard = out_index.shards[raw.shard_id];

        const uint64_t total_bytes = vortex::moe::moe_quant_tensor_bytes(
            raw.quant_type,
            raw.ne[0],
            raw.ne[1],
            raw.ne[2],
            raw.ne[3]
        );
        if (total_bytes == 0ULL) {
            out_error = "Quant type khong duoc ho tro hoac kich thuoc loi cho tensor '" + raw.name +
                        "' (qtype=" + std::to_string(raw.quant_type) +
                        ", ne0=" + std::to_string(raw.ne[0]) + ").";
            return false;
        }

        const uint64_t abs_offset = shard.data_section_offset + raw.rel_offset;
        if (abs_offset > shard.file_size_bytes || total_bytes > (shard.file_size_bytes - abs_offset)) {
            out_error = "Tensor '" + raw.name + "' vuot qua kich thuoc file shard " + std::to_string(raw.shard_id) + ".";
            return false;
        }

        vortex::moe::GgufTensorSpan span{};
        span.shard_id           = raw.shard_id;
        span.quant_type         = raw.quant_type;
        span.n_dims             = raw.n_dims;
        span.ne[0]              = raw.ne[0];
        span.ne[1]              = raw.ne[1];
        span.ne[2]              = raw.ne[2];
        span.ne[3]              = raw.ne[3];
        span.data_offset        = abs_offset;
        span.total_bytes        = total_bytes;
        span.expert_slice_bytes = 0U;

        // Global tensors
        if (raw.name == "token_embd.weight") {
            out_index.token_embd = span;
            if (!primary_flags.has_vocab_size && span.n_dims >= 2U && span.ne[1] > 0ULL) {
                cfg.vocab_size = static_cast<uint32_t>(span.ne[1]);
            }
            ++out_index.total_tensors_indexed;
            continue;
        }
        if (raw.name == "output_norm.weight") {
            out_index.output_norm = span;
            ++out_index.total_tensors_indexed;
            continue;
        }
        if (raw.name == "output.weight") {
            out_index.output = span;
            ++out_index.total_tensors_indexed;
            continue;
        }

        // Per-layer tensors: blk.<L>.<suffix>
        uint32_t         layer_idx = 0U;
        std::string_view suffix;
        if (!parse_blk_tensor_name(raw.name, layer_idx, suffix)) {
            if (raw.name.rfind("nextn.", 0) == 0) {
                ++out_index.mtp_tensors_skipped;
            } else {
                ++out_index.unknown_tensors_skipped;
            }
            continue;
        }

        // Cac ban GGUF giu lai MTP (layer 61) se duoc ghi nhan rieng ma khong bao loi
        if (layer_idx >= cfg.num_layers) {
            ++out_index.mtp_tensors_skipped;
            continue;
        }

        DeepSeekLayerDiskDesc& layer = out_index.layers[layer_idx];
        bool matched = true;

        // Attention MLA
        if (suffix == "attn_norm.weight") {
            layer.attn_norm = span;
        } else if (suffix == "attn_q_a.weight" || suffix == "attn_q.weight") {
            layer.attn_q_a = span;
        } else if (suffix == "attn_q_a_norm.weight") {
            layer.attn_q_a_norm = span;
        } else if (suffix == "attn_q_b.weight") {
            layer.attn_q_b = span;
        } else if (suffix == "attn_kv_a_mqa.weight") {
            layer.attn_kv_a_mqa = span;
        } else if (suffix == "attn_kv_a_norm.weight") {
            layer.attn_kv_a_norm = span;
        } else if (suffix == "attn_kv_b.weight") {
            layer.attn_kv_b = span;
        } else if (suffix == "attn_k_b.weight") {
            layer.attn_k_b = span;
        } else if (suffix == "attn_v_b.weight") {
            layer.attn_v_b = span;
        } else if (suffix == "attn_output.weight") {
            layer.attn_output = span;
        }
        // FFN Norm
        else if (suffix == "ffn_norm.weight") {
            layer.ffn_norm = span;
        }
        // Dense FFN (L0..L2)
        else if (suffix == "ffn_gate.weight") {
            layer.ffn_gate = span;
        } else if (suffix == "ffn_up.weight") {
            layer.ffn_up = span;
        } else if (suffix == "ffn_down.weight") {
            layer.ffn_down = span;
        }
        // MoE Router & Shared Expert (L3..L60)
        else if (suffix == "ffn_gate_inp.weight") {
            layer.ffn_gate_inp = span;
        } else if (suffix == "ffn_gate_inp.bias" || suffix == "exp_probs_b.bias") {
            layer.exp_probs_bias = span;
        } else if (suffix == "ffn_gate_shexp.weight") {
            layer.ffn_gate_shexp = span;
        } else if (suffix == "ffn_up_shexp.weight") {
            layer.ffn_up_shexp = span;
        } else if (suffix == "ffn_down_shexp.weight") {
            layer.ffn_down_shexp = span;
        }
        // 3D Routed Experts (L3..L60)
        else if (suffix == "ffn_gate_exps.weight" ||
                 suffix == "ffn_up_exps.weight" ||
                 suffix == "ffn_down_exps.weight") {
            if (span.n_dims != 3U || span.ne[2] != cfg.num_experts) {
                out_error = "Tensor 3D expert '" + raw.name + "' khong khop so expert (" +
                            std::to_string(span.ne[2]) + " != " + std::to_string(cfg.num_experts) + ").";
                return false;
            }
            const uint64_t slice_b = vortex::moe::moe_quant_tensor_bytes(
                span.quant_type,
                span.ne[0],
                span.ne[1],
                1ULL,
                1ULL
            );
            if (slice_b == 0ULL ||
                slice_b > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                slice_b * span.ne[2] != span.total_bytes) {
                out_error = "Kich thuoc slice expert khong khop cho tensor: " + raw.name;
                return false;
            }
            span.expert_slice_bytes = static_cast<uint32_t>(slice_b);

            if (suffix == "ffn_gate_exps.weight") {
                layer.ffn_gate_exps = span;
            } else if (suffix == "ffn_up_exps.weight") {
                layer.ffn_up_exps = span;
            } else {
                layer.ffn_down_exps = span;
            }
        } else {
            matched = false;
        }

        if (matched) {
            ++out_index.total_tensors_indexed;
        } else {
            ++out_index.unknown_tensors_skipped;
        }
    }

    // Kiem tra tied embeddings va tinh day du cua 61 layers
    if (!out_index.token_embd.is_valid()) {
        out_error = "Thieu tensor toan cuc: token_embd.weight";
        return false;
    }
    if (!out_index.output_norm.is_valid()) {
        out_error = "Thieu tensor toan cuc: output_norm.weight";
        return false;
    }
    if (!out_index.output.is_valid()) {
        out_index.output          = out_index.token_embd;
        out_index.tied_embeddings = true;
    }

    bool all_split_kv = true;
    bool all_fused_kv = true;
    uint32_t min_exp_packed = std::numeric_limits<uint32_t>::max();
    uint32_t max_exp_packed = 0U;
    uint64_t sum_exp_packed = 0ULL;
    uint32_t moe_layer_cnt  = 0U;

    for (const auto& layer : out_index.layers) {
        if (!layer.is_complete(cfg.q_lora_rank)) {
            out_error = "Layer " + std::to_string(layer.layer_idx) +
                        (layer.is_dense ? " (Dense)" : " (MoE)") +
                        " bi thieu tensor bat buoc trong GGUF.";
            return false;
        }

        all_split_kv = all_split_kv && layer.has_split_kv_b();
        all_fused_kv = all_fused_kv && layer.has_fused_kv_b();

        out_index.total_mla_active_bytes       += layer.mla_active_bytes();
        out_index.total_shared_expert_bytes    += layer.shared_expert_bytes();
        out_index.total_dense_ffn_bytes        += layer.dense_ffn_bytes();
        out_index.total_router_norm_disk_bytes += layer.router_and_norms_disk_bytes();
        out_index.total_router_vram_f16_bytes  += layer.router_vram_f16_bytes() + layer.norms_bytes();
        out_index.total_routed_experts_bytes   += layer.all_routed_experts_bytes();

        const uint64_t hot_b = layer.hot_weights_active_bytes();
        out_index.max_hot_layer_bytes = std::max(out_index.max_hot_layer_bytes, hot_b);

        if (!layer.is_dense) {
            ++moe_layer_cnt;
            if (layer.has_router_bias()) {
                ++out_index.num_layers_with_router_bias;
            }
            out_index.max_moe_hot_layer_bytes = std::max(out_index.max_moe_hot_layer_bytes, hot_b);

            const uint32_t packed = layer.single_expert_packed_bytes();
            const uint32_t bounce = layer.single_expert_bounce_bytes();
            min_exp_packed = std::min(min_exp_packed, packed);
            max_exp_packed = std::max(max_exp_packed, packed);
            sum_exp_packed += packed;
            out_index.max_expert_bounce_bytes = std::max(out_index.max_expert_bounce_bytes, bounce);

            if (layer.slab_kind() == DeepSeekSlabKind::kSuperWeight) {
                ++out_index.num_super_moe_layers;
                out_index.super_slab_packed_bytes = std::max(out_index.super_slab_packed_bytes, packed);
            } else {
                ++out_index.num_standard_moe_layers;
                out_index.standard_slab_packed_bytes = std::max(out_index.standard_slab_packed_bytes, packed);
            }
        }
    }

    out_index.all_layers_have_split_kv_b = all_split_kv;
    out_index.all_layers_have_fused_kv_b = all_fused_kv;

    if (moe_layer_cnt > 0U) {
        out_index.min_expert_packed_bytes = min_exp_packed;
        out_index.max_expert_packed_bytes = max_exp_packed;
        out_index.avg_expert_packed_bytes = static_cast<uint32_t>(sum_exp_packed / moe_layer_cnt);

        // Neu mo hinh quant nang (moi layer > 10.5 MiB), gom ve 1 slab duy nhat
        if (out_index.num_standard_moe_layers == 0U) {
            out_index.num_standard_moe_layers    = out_index.num_super_moe_layers;
            out_index.standard_slab_packed_bytes = out_index.super_slab_packed_bytes;
            out_index.num_super_moe_layers       = 0U;
            out_index.super_slab_packed_bytes    = 0U;
        }
    }

    return true;
}

std::string DeepSeekGgufLoader::format_summary(const DeepSeekModelIndex& index) {
    const auto& cfg = index.config;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    oss << "================================================================================\n";
    oss << "  VORTEX-671B GGUF INDEX SUMMARY (DeepSeek-V3 / deepseek2)\n";
    oss << "================================================================================\n";
    oss << "  Model Name      : " << (index.model_name.empty() ? "<unnamed>" : index.model_name) << "\n";
    oss << "  Architecture    : " << index.architecture << " | Shards: " << index.shards.size()
        << " | Disk Total: " << bytes_to_gib(index.total_disk_bytes) << " GiB\n";
    oss << "  Layers          : " << cfg.num_layers << " (" << cfg.leading_dense_blocks
        << " Dense [L0..L" << (cfg.leading_dense_blocks > 0 ? cfg.leading_dense_blocks - 1 : 0)
        << "] + " << cfg.num_moe_layers() << " MoE [L" << cfg.leading_dense_blocks
        << "..L" << (cfg.num_layers - 1) << "])\n";
    oss << "  Dimensions      : hidden=" << cfg.hidden_dim
        << ", dense_inter=" << cfg.dense_inter_dim
        << ", moe_inter=" << cfg.moe_inter_dim
        << ", vocab=" << cfg.vocab_size << "\n";
    oss << "  MLA Attention   : heads=" << cfg.num_heads
        << ", q_lora=" << cfg.q_lora_rank
        << ", kv_lora=" << cfg.kv_lora_rank
        << ", nope=" << cfg.qk_nope_head_dim
        << ", rope=" << cfg.qk_rope_head_dim
        << ", v=" << cfg.v_head_dim << "\n";
    oss << "  KV_B Layout     : "
        << (index.all_layers_have_split_kv_b ? "SPLIT (attn_k_b + attn_v_b)"
           : (index.all_layers_have_fused_kv_b ? "FUSED (attn_kv_b)" : "MIXED")) << "\n";
    oss << "  MoE Router      : " << cfg.num_experts << " experts, Top-" << cfg.top_k_experts
        << ", groups=" << cfg.expert_group_count << " (use " << cfg.expert_groups_used << ")"
        << ", func=" << gating_func_name(cfg.gating_func)
        << ", scale=" << cfg.routed_scaling_factor
        << ", norm=" << (cfg.expert_weights_norm ? "true" : "false")
        << ", bias_layers=" << index.num_layers_with_router_bias << "/" << cfg.num_moe_layers() << "\n";
    oss << "  RoPE / YaRN     : theta=" << cfg.rope_theta
        << ", type=" << rope_scaling_name(cfg.yarn.type)
        << ", factor=" << cfg.yarn.factor
        << ", orig_ctx=" << cfg.yarn.original_context_length
        << ", beta=(" << cfg.yarn.beta_fast << "," << cfg.yarn.beta_slow << ")"
        << ", log_mult=" << cfg.yarn.yarn_log_multiplier << "\n";
    oss << "--------------------------------------------------------------------------------\n";
    oss << "  [Weight Breakdown - Active Runtime Footprint]\n";
    oss << "  MLA Attention (61L)   : " << bytes_to_gib(index.total_mla_active_bytes) << " GiB ("
        << bytes_to_mib(index.total_mla_active_bytes) << " MiB)\n";
    oss << "  Shared Experts (58L)  : " << bytes_to_gib(index.total_shared_expert_bytes) << " GiB ("
        << bytes_to_mib(index.total_shared_expert_bytes) << " MiB)\n";
    oss << "  Dense FFN (3L)        : " << bytes_to_gib(index.total_dense_ffn_bytes) << " GiB ("
        << bytes_to_mib(index.total_dense_ffn_bytes) << " MiB)\n";
    oss << "  Routers+Norms (VRAM)  : " << bytes_to_mib(index.total_router_vram_f16_bytes)
        << " MiB (F16 routers + F32 norms; disk=" << bytes_to_mib(index.total_router_norm_disk_bytes) << " MiB)\n";
    oss << "  Token Embd / LM Head  : " << bytes_to_mib(index.token_embd.total_bytes) << " MiB ("
        << vortex::moe::moe_quant_type_name(index.token_embd.quant_type) << ") / "
        << bytes_to_mib(index.output.total_bytes) << " MiB ("
        << vortex::moe::moe_quant_type_name(index.output.quant_type) << ")\n";
    oss << "  Routed Experts (58L)  : " << bytes_to_gib(index.total_routed_experts_bytes) << " GiB\n";
    oss << "  MLA KV Cache (seq=" << cfg.runtime_max_seq_len << "): "
        << bytes_to_mib(cfg.mla_kv_cache_total_bytes(cfg.runtime_max_seq_len, true))
        << " MiB (c_KV FP8 + k_PE FP16)\n";
    oss << "--------------------------------------------------------------------------------\n";
    oss << "  [Dual-Slab Expert Profile & Per-Token NVMe Traffic]\n";
    oss << "  Single Expert Packed  : min=" << bytes_to_mib(index.min_expert_packed_bytes)
        << " MiB | avg=" << bytes_to_mib(index.avg_expert_packed_bytes)
        << " MiB | max=" << bytes_to_mib(index.max_expert_packed_bytes) << " MiB\n";
    oss << "  Standard Slab Layers  : " << index.num_standard_moe_layers << " layers (slot="
        << bytes_to_mib(index.standard_slab_packed_bytes) << " MiB)\n";
    oss << "  Super-Weight Layers   : " << index.num_super_moe_layers << " layers (slot="
        << bytes_to_mib(index.super_slab_packed_bytes) << " MiB)\n";
    oss << "  Max NVMe Bounce Slot  : " << bytes_to_mib(index.max_expert_bounce_bytes) << " MiB\n";
    oss << "  Max Hot Layer (MLA+S) : " << bytes_to_mib(index.max_moe_hot_layer_bytes)
        << " MiB (overall max=" << bytes_to_mib(index.max_hot_layer_bytes) << " MiB)\n";

    uint64_t cold_token_bytes = 0ULL;
    for (const auto& layer : index.layers) {
        if (!layer.is_dense) {
            cold_token_bytes += static_cast<uint64_t>(layer.single_expert_packed_bytes()) * cfg.top_k_experts;
        }
    }
    oss << "  Cold Traffic/Token    : " << bytes_to_gib(cold_token_bytes) << " GiB ("
        << (cfg.num_moe_layers() * cfg.top_k_experts) << " experts/token)\n";
    oss << "  Indexed Tensors       : " << index.total_tensors_indexed
        << " (MTP skipped=" << index.mtp_tensors_skipped
        << ", unknown skipped=" << index.unknown_tensors_skipped << ")\n";
    oss << "================================================================================\n";

    // Thong ke phan bo quant cua Routed Experts (gate/up/down)
    std::map<std::string, uint32_t> quant_combo_counts;
    for (const auto& layer : index.layers) {
        if (layer.is_dense) continue;
        std::string combo = std::string(vortex::moe::moe_quant_type_name(layer.ffn_gate_exps.quant_type))
                          + "/" + vortex::moe::moe_quant_type_name(layer.ffn_up_exps.quant_type)
                          + "/" + vortex::moe::moe_quant_type_name(layer.ffn_down_exps.quant_type);
        quant_combo_counts[combo]++;
    }
    oss << "  [Routed Expert Quant Distribution (gate/up/down)]\n";
    for (const auto& [combo, count] : quant_combo_counts) {
        oss << "    - " << std::left << std::setw(24) << combo << ": " << count << " layers\n";
    }
    oss << "================================================================================\n";
    return oss.str();
}

std::string DeepSeekGgufLoader::format_layer_table(const DeepSeekModelIndex& index) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "Layer | Type  | Shard | MLA(MiB) | Sh/Dn(MiB) | Hot(MiB) | Exp(MiB) | Slab  | Exp Quants (G/U/D)       | MLA Quants (Qb/KB/O)\n";
    oss << "------+-------+-------+----------+------------+----------+----------+-------+--------------------------+-------------------------\n";

    for (const auto& l : index.layers) {
        const uint16_t main_shard = l.attn_output.shard_id;
        const double mla_mib      = bytes_to_mib(l.mla_active_bytes());
        const double ffn_hot_mib  = bytes_to_mib(l.is_dense ? l.dense_ffn_bytes() : l.shared_expert_bytes());
        const double total_hot    = bytes_to_mib(l.hot_weights_active_bytes());
        const double exp_mib      = bytes_to_mib(l.single_expert_packed_bytes());

        const char* kv_b_q = l.has_split_kv_b()
            ? vortex::moe::moe_quant_type_name(l.attn_k_b.quant_type)
            : vortex::moe::moe_quant_type_name(l.attn_kv_b.quant_type);

        std::string mla_q = std::string(vortex::moe::moe_quant_type_name(l.attn_q_b.quant_type))
                          + "/" + kv_b_q
                          + "/" + vortex::moe::moe_quant_type_name(l.attn_output.quant_type);

        std::string exp_q = "-";
        const char* slab  = "-";
        if (!l.is_dense) {
            exp_q = std::string(vortex::moe::moe_quant_type_name(l.ffn_gate_exps.quant_type))
                  + "/" + vortex::moe::moe_quant_type_name(l.ffn_up_exps.quant_type)
                  + "/" + vortex::moe::moe_quant_type_name(l.ffn_down_exps.quant_type);
            slab = (l.slab_kind() == DeepSeekSlabKind::kSuperWeight) ? "SUPER" : "STD";
        } else {
            exp_q = std::string(vortex::moe::moe_quant_type_name(l.ffn_gate.quant_type))
                  + "/" + vortex::moe::moe_quant_type_name(l.ffn_up.quant_type)
                  + "/" + vortex::moe::moe_quant_type_name(l.ffn_down.quant_type);
        }

        oss << std::right << std::setw(5) << l.layer_idx << " | "
            << std::left  << std::setw(5) << (l.is_dense ? "DENSE" : "MoE") << " | "
            << std::right << std::setw(5) << main_shard << " | "
            << std::setw(8) << mla_mib << " | "
            << std::setw(10) << ffn_hot_mib << " | "
            << std::setw(8) << total_hot << " | "
            << std::setw(8) << exp_mib << " | "
            << std::left  << std::setw(5) << slab << " | "
            << std::setw(24) << exp_q << " | "
            << mla_q << "\n";
    }
    return oss.str();
}

} // namespace vortex::deepseek
