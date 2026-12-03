#include "io/gguf_split_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace fs = std::filesystem;

namespace vortex::moe {

namespace {

inline constexpr uint32_t kGgufMagic = 0x46554747U; // "GGUF" little-endian

enum GgufMetaType : uint32_t {
    kMetaUint8   = 0,
    kMetaInt8    = 1,
    kMetaUint16  = 2,
    kMetaInt16   = 3,
    kMetaUint32  = 4,
    kMetaInt32   = 5,
    kMetaFloat32 = 6,
    kMetaBool    = 7,
    kMetaString  = 8,
    kMetaArray   = 9,
    kMetaUint64  = 10,
    kMetaInt64   = 11,
    kMetaFloat64 = 12
};

// Bo doc tuan tu co bo dem 1 MiB de luot nhanh qua mang tokenizer hang tram nghin phan tu
class BufferedGgufReader {
public:
    explicit BufferedGgufReader(size_t buf_bytes = 1024ULL * 1024ULL)
        : buf_(buf_bytes), buf_pos_(0), buf_len_(0), file_pos_(0), file_size_(0) {}

    bool open(const fs::path& path, std::string& err) {
        std::error_code ec;
        file_size_ = fs::file_size(path, ec);
        if (ec || file_size_ == 0ULL) {
            err = "Khong the doc kich thuoc file: " + path.string();
            return false;
        }
        ifs_.open(path, std::ios::binary);
        if (!ifs_.is_open()) {
            err = "Khong the mo file GGUF: " + path.string();
            return false;
        }
        buf_pos_  = 0;
        buf_len_  = 0;
        file_pos_ = 0;
        return true;
    }

    uint64_t tell() const noexcept { return file_pos_; }
    uint64_t file_size() const noexcept { return file_size_; }

    bool read_exact(void* dst, size_t bytes) {
        auto* out = static_cast<uint8_t*>(dst);
        size_t remaining = bytes;
        while (remaining > 0ULL) {
            const size_t avail = buf_len_ - buf_pos_;
            if (avail > 0ULL) {
                const size_t take = (remaining < avail) ? remaining : avail;
                std::memcpy(out, buf_.data() + buf_pos_, take);
                out       += take;
                buf_pos_  += take;
                file_pos_ += static_cast<uint64_t>(take);
                remaining -= take;
                continue;
            }
            if (!refill()) {
                return false;
            }
        }
        return true;
    }

    bool skip(uint64_t bytes) {
        if (bytes == 0ULL) return true;
        if (file_pos_ + bytes > file_size_) return false;

        const uint64_t avail = static_cast<uint64_t>(buf_len_ - buf_pos_);
        if (bytes <= avail) {
            buf_pos_  += static_cast<size_t>(bytes);
            file_pos_ += bytes;
            return true;
        }

        // Nhay truc tiep bang seekg khi khoang cach lon hon buffer con lai
        const uint64_t target = file_pos_ + bytes;
        ifs_.clear();
        ifs_.seekg(static_cast<std::streamoff>(target), std::ios::beg);
        if (!ifs_.good()) {
            return false;
        }
        buf_pos_  = 0;
        buf_len_  = 0;
        file_pos_ = target;
        return true;
    }

    template <typename T>
    bool read_pod(T& val) {
        return read_exact(&val, sizeof(T));
    }

    bool read_string(std::string& out, uint64_t max_len = 64ULL * 1024ULL * 1024ULL) {
        uint64_t len = 0;
        if (!read_pod(len) || len > max_len) {
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0ULL && !read_exact(out.data(), static_cast<size_t>(len))) {
            return false;
        }
        return true;
    }

    bool skip_string() {
        uint64_t len = 0;
        if (!read_pod(len)) return false;
        return skip(len);
    }

private:
    bool refill() {
        buf_pos_ = 0;
        buf_len_ = 0;
        if (file_pos_ >= file_size_) return false;
        const uint64_t remain_file = file_size_ - file_pos_;
        const size_t to_read = static_cast<size_t>(
            (remain_file < static_cast<uint64_t>(buf_.size())) ? remain_file : static_cast<uint64_t>(buf_.size())
        );
        ifs_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(to_read));
        const auto got = ifs_.gcount();
        if (got <= 0) return false;
        buf_len_ = static_cast<size_t>(got);
        return true;
    }

    std::ifstream        ifs_;
    std::vector<uint8_t> buf_;
    size_t               buf_pos_;
    size_t               buf_len_;
    uint64_t             file_pos_;
    uint64_t             file_size_;
};

uint32_t scalar_byte_width(uint32_t meta_type) noexcept {
    switch (meta_type) {
        case kMetaUint8:
        case kMetaInt8:
        case kMetaBool:    return 1U;
        case kMetaUint16:
        case kMetaInt16:   return 2U;
        case kMetaUint32:
        case kMetaInt32:
        case kMetaFloat32: return 4U;
        case kMetaUint64:
        case kMetaInt64:
        case kMetaFloat64: return 8U;
        default:           return 0U;
    }
}

bool skip_meta_value(BufferedGgufReader& r, uint32_t meta_type) {
    const uint32_t w = scalar_byte_width(meta_type);
    if (w > 0U) {
        return r.skip(w);
    }
    if (meta_type == kMetaString) {
        return r.skip_string();
    }
    if (meta_type == kMetaArray) {
        uint32_t elem_type = 0;
        uint64_t count     = 0;
        if (!r.read_pod(elem_type) || !r.read_pod(count)) return false;
        const uint32_t ew = scalar_byte_width(elem_type);
        if (ew > 0U) {
            return r.skip(count * static_cast<uint64_t>(ew));
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_meta_value(r, elem_type)) return false;
        }
        return true;
    }
    return false;
}

bool read_meta_u64(BufferedGgufReader& r, uint32_t meta_type, uint64_t& out) {
    switch (meta_type) {
        case kMetaUint8:  { uint8_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt8:   { int8_t   v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint16: { uint16_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt16:  { int16_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint32: { uint32_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt32:  { int32_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaUint64: { uint64_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt64:  { int64_t  v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint64_t>(v); return true; }
        case kMetaBool:   { uint8_t  v = 0; if (!r.read_pod(v)) return false; out = (v != 0U) ? 1ULL : 0ULL; return true; }
        default:          return false;
    }
}

bool read_meta_f64(BufferedGgufReader& r, uint32_t meta_type, double& out) {
    switch (meta_type) {
        case kMetaFloat32: { float  v = 0.0f; if (!r.read_pod(v)) return false; out = static_cast<double>(v); return true; }
        case kMetaFloat64: { double v = 0.0;  if (!r.read_pod(v)) return false; out = v; return true; }
        default: {
            uint64_t iv = 0;
            if (!read_meta_u64(r, meta_type, iv)) return false;
            out = static_cast<double>(iv);
            return true;
        }
    }
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        const auto a = static_cast<unsigned char>(s[off + i]);
        const auto b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

bool is_all_digits(const std::string& s, size_t pos, size_t len) {
    if (pos + len > s.size()) return false;
    for (size_t i = 0; i < len; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[pos + i]))) return false;
    }
    return true;
}

// Nhan dien ten file dang "<prefix>-00001-of-00002.gguf"
struct SplitFilenameParts {
    std::string prefix;
    uint32_t    shard_no    = 0; // 1-based
    uint32_t    shard_count = 0;
};

bool parse_split_filename(const std::string& filename, SplitFilenameParts& out) {
    // Hau to co dinh: "-XXXXX-of-YYYYY.gguf" = 20 ky tu
    constexpr size_t kSuffixLen = 20;
    if (filename.size() <= kSuffixLen || !ends_with_ci(filename, ".gguf")) {
        return false;
    }
    const size_t start = filename.size() - kSuffixLen;
    if (filename[start] != '-') return false;
    if (!is_all_digits(filename, start + 1, 5)) return false;
    if (filename.compare(start + 6, 4, "-of-") != 0) return false;
    if (!is_all_digits(filename, start + 10, 5)) return false;

    const uint32_t no    = static_cast<uint32_t>(std::stoul(filename.substr(start + 1, 5)));
    const uint32_t total = static_cast<uint32_t>(std::stoul(filename.substr(start + 10, 5)));
    if (no == 0U || total == 0U || no > total) return false;

    out.prefix      = filename.substr(0, start);
    out.shard_no    = no;
    out.shard_count = total;
    return true;
}

std::string make_split_filename(const std::string& prefix, uint32_t shard_no, uint32_t shard_count) {
    std::ostringstream oss;
    oss << prefix << '-'
        << std::setw(5) << std::setfill('0') << shard_no
        << "-of-"
        << std::setw(5) << std::setfill('0') << shard_count
        << ".gguf";
    return oss.str();
}

// Kiem tra key dang "<arch>.<suffix>" (hoac khop truc tiep voi arch hien tai)
bool key_matches_arch_suffix(
    const std::string& key,
    const std::string& arch,
    const char*        suffix
) {
    if (!arch.empty()) {
        const size_t alen = arch.size();
        const size_t slen = std::strlen(suffix);
        if (key.size() == alen + 1 + slen &&
            key.compare(0, alen, arch) == 0 &&
            key[alen] == '.' &&
            key.compare(alen + 1, slen, suffix) == 0) {
            return true;
        }
    }
    // Fallback khi key kien truc xuat hien truoc general.architecture trong header
    const size_t dot = key.find('.');
    if (dot != std::string::npos && dot > 0 && key.compare(dot + 1, std::string::npos, suffix) == 0) {
        const std::string prefix = key.substr(0, dot);
        return (prefix == "qwen3moe" || prefix == "qwen3" || prefix == "qwen2moe");
    }
    return false;
}

struct RawTensorRecord {
    std::string name;
    uint16_t    shard_id  = 0;
    uint32_t    n_dims    = 0;
    uint64_t    ne[4]     = {1, 1, 1, 1};
    uint32_t    ggml_type = 0;
    uint64_t    rel_off   = 0;
};

bool parse_blk_tensor_name(
    const std::string& name,
    uint32_t&          out_layer_idx,
    std::string&       out_suffix
) {
    if (name.size() < 6 || name.compare(0, 4, "blk.") != 0) {
        return false;
    }
    size_t pos = 4;
    uint32_t idx = 0;
    bool has_digit = false;
    while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) {
        has_digit = true;
        idx = idx * 10U + static_cast<uint32_t>(name[pos] - '0');
        ++pos;
    }
    if (!has_digit || pos >= name.size() || name[pos] != '.') {
        return false;
    }
    out_layer_idx = idx;
    out_suffix    = name.substr(pos + 1);
    return true;
}

bool verify_tensor_dims_2d(
    const std::string&    name,
    const GgufTensorSpan& span,
    uint64_t              exp_ne0,
    uint64_t              exp_ne1,
    std::string&          err
) {
    if (span.n_dims != 2U || span.ne[0] != exp_ne0 || span.ne[1] != exp_ne1) {
        std::ostringstream oss;
        oss << "Sai kich thuoc tensor 2D '" << name << "': nhan ["
            << span.ne[0] << ", " << span.ne[1] << "] (n_dims=" << static_cast<uint32_t>(span.n_dims)
            << "), ky vong [" << exp_ne0 << ", " << exp_ne1 << "]";
        err = oss.str();
        return false;
    }
    return true;
}

bool verify_tensor_dims_3d(
    const std::string&    name,
    const GgufTensorSpan& span,
    uint64_t              exp_ne0,
    uint64_t              exp_ne1,
    uint64_t              exp_ne2,
    std::string&          err
) {
    if (span.n_dims != 3U || span.ne[0] != exp_ne0 || span.ne[1] != exp_ne1 || span.ne[2] != exp_ne2) {
        std::ostringstream oss;
        oss << "Sai kich thuoc tensor 3D '" << name << "': nhan ["
            << span.ne[0] << ", " << span.ne[1] << ", " << span.ne[2]
            << "] (n_dims=" << static_cast<uint32_t>(span.n_dims)
            << "), ky vong [" << exp_ne0 << ", " << exp_ne1 << ", " << exp_ne2 << "]";
        err = oss.str();
        return false;
    }
    return true;
}

} // namespace

bool GgufSplitLoader::discover_shards(
    const std::string&        input_path,
    std::vector<std::string>& out_shard_paths,
    std::string&              out_error
) {
    out_shard_paths.clear();
    out_error.clear();

    std::error_code ec;
    const fs::path p(input_path);
    if (!fs::exists(p, ec) || ec) {
        out_error = "Duong dan khong ton tai: " + input_path;
        return false;
    }

    fs::path anchor_file;
    if (fs::is_directory(p, ec)) {
        // Quet thu muc: uu tien cac bo split *-00001-of-*.gguf (bo qua file don nhu Qwen3-1.7B draft)
        std::vector<fs::path> split_roots;
        std::vector<fs::path> single_files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (!ends_with_ci(fname, ".gguf")) continue;

            SplitFilenameParts parts{};
            if (parse_split_filename(fname, parts)) {
                if (parts.shard_no == 1U) {
                    split_roots.push_back(entry.path());
                }
            } else {
                single_files.push_back(entry.path());
            }
        }

        if (split_roots.size() == 1ULL) {
            anchor_file = split_roots[0];
        } else if (split_roots.size() > 1ULL) {
            // Neu thu muc co nhieu bo split, chon bo co tong dung luong lon nhat hoac bao loi ro rang
            std::ostringstream oss;
            oss << "Tim thay " << split_roots.size()
                << " bo GGUF split trong thu muc, hay chi dinh truc tiep file -00001-of-*.gguf:";
            for (const auto& sp : split_roots) {
                oss << "\n  - " << sp.filename().string();
            }
            out_error = oss.str();
            return false;
        } else if (single_files.size() == 1ULL) {
            anchor_file = single_files[0];
        } else {
            out_error = "Khong tim thay bo GGUF split (*-00001-of-*.gguf) trong thu muc: " + input_path;
            return false;
        }
    } else if (fs::is_regular_file(p, ec)) {
        anchor_file = p;
    } else {
        out_error = "Duong dan khong phai file hoac thu muc hop le: " + input_path;
        return false;
    }

    const std::string fname = anchor_file.filename().string();
    SplitFilenameParts parts{};
    if (!parse_split_filename(fname, parts)) {
        // File GGUF don le (non-split)
        out_shard_paths.push_back(fs::absolute(anchor_file, ec).string());
        return true;
    }

    const fs::path parent_dir = anchor_file.parent_path();
    out_shard_paths.reserve(parts.shard_count);
    for (uint32_t i = 1U; i <= parts.shard_count; ++i) {
        const fs::path shard_path = parent_dir / make_split_filename(parts.prefix, i, parts.shard_count);
        if (!fs::exists(shard_path, ec) || !fs::is_regular_file(shard_path, ec)) {
            out_error = "Thieu manh GGUF split: " + shard_path.string();
            out_shard_paths.clear();
            return false;
        }
        out_shard_paths.push_back(fs::absolute(shard_path, ec).string());
    }
    return true;
}

bool GgufSplitLoader::load(
    const std::string& input_path,
    MoeModelIndex&     out_index,
    std::string&       out_error
) {
    out_index = MoeModelIndex{};
    out_error.clear();

    std::vector<std::string> shard_paths;
    if (!discover_shards(input_path, shard_paths, out_error)) {
        return false;
    }

    std::vector<RawTensorRecord> all_records;
    uint64_t expected_total_split_tensors = 0ULL;
    uint32_t explicit_key_length          = 0U;
    uint32_t vocab_from_tokens_array      = 0U;
    bool     has_explicit_vocab_meta      = false;

    out_index.shards.resize(shard_paths.size());

    for (size_t s = 0; s < shard_paths.size(); ++s) {
        BufferedGgufReader reader;
        if (!reader.open(fs::path(shard_paths[s]), out_error)) {
            return false;
        }

        GgufShardInfo& sinfo = out_index.shards[s];
        sinfo.shard_id        = static_cast<uint16_t>(s);
        sinfo.file_path       = shard_paths[s];
        sinfo.file_size_bytes = reader.file_size();
        sinfo.alignment       = 32U;

        uint32_t magic = 0U;
        if (!reader.read_pod(magic) || magic != kGgufMagic) {
            out_error = "Sai GGUF magic header trong file: " + shard_paths[s];
            return false;
        }
        if (!reader.read_pod(sinfo.gguf_version) || (sinfo.gguf_version != 2U && sinfo.gguf_version != 3U)) {
            out_error = "Phien ban GGUF khong duoc ho tro (" + std::to_string(sinfo.gguf_version) + ") trong: " + shard_paths[s];
            return false;
        }
        if (!reader.read_pod(sinfo.tensor_count) || !reader.read_pod(sinfo.metadata_kv_count)) {
            out_error = "Loi doc tensor_count / metadata_kv_count trong: " + shard_paths[s];
            return false;
        }

        uint64_t meta_split_no    = static_cast<uint64_t>(s);
        uint64_t meta_split_count = static_cast<uint64_t>(shard_paths.size());
        bool     has_split_no     = false;
        bool     has_split_count  = false;

        // Doc toan bo metadata KV cua manh hien tai
        // Manh 0 chua toan bo cau hinh kien truc + tokenizer; manh 1+ chu yeu chua general.alignment & split.*
        for (uint64_t kv = 0; kv < sinfo.metadata_kv_count; ++kv) {
            std::string key;
            uint32_t    vtype = 0U;
            if (!reader.read_string(key) || !reader.read_pod(vtype)) {
                out_error = "Loi doc metadata key #" + std::to_string(kv) + " trong: " + shard_paths[s];
                return false;
            }

            bool handled = false;
            if (key == "general.alignment") {
                uint64_t v = 32ULL;
                if (!read_meta_u64(reader, vtype, v) || v == 0ULL) {
                    out_error = "Gia tri general.alignment khong hop le trong: " + shard_paths[s];
                    return false;
                }
                sinfo.alignment = static_cast<uint32_t>(v);
                handled = true;
            } else if (key == "split.no") {
                if (!read_meta_u64(reader, vtype, meta_split_no)) return false;
                has_split_no = true;
                handled = true;
            } else if (key == "split.count") {
                if (!read_meta_u64(reader, vtype, meta_split_count)) return false;
                has_split_count = true;
                handled = true;
            } else if (key == "split.tensors.count") {
                uint64_t v = 0ULL;
                if (!read_meta_u64(reader, vtype, v)) return false;
                if (s == 0ULL) expected_total_split_tensors = v;
                handled = true;
            } else if (s == 0ULL) {
                // Chi trich xuat metadata kien truc tu manh 0
                if (key == "general.architecture" && vtype == kMetaString) {
                    if (!reader.read_string(out_index.architecture)) return false;
                    handled = true;
                } else if (key == "general.name" && vtype == kMetaString) {
                    if (!reader.read_string(out_index.model_name)) return false;
                    handled = true;
                } else if (key == "tokenizer.ggml.bos_token_id") {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.bos_token_id = static_cast<int32_t>(v);
                    handled = true;
                } else if (key == "tokenizer.ggml.eos_token_id") {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.eos_token_id = static_cast<int32_t>(v);
                    handled = true;
                } else if (key == "tokenizer.ggml.padding_token_id") {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.pad_token_id = static_cast<int32_t>(v);
                    handled = true;
                } else if (key == "tokenizer.ggml.tokens" && vtype == kMetaArray) {
                    // Lay do dai mang de xac dinh vocab_size, roi luot qua nhanh ma khong cap phat RAM
                    uint32_t elem_type = 0U;
                    uint64_t count     = 0ULL;
                    if (!reader.read_pod(elem_type) || !reader.read_pod(count)) return false;
                    vocab_from_tokens_array = static_cast<uint32_t>(count);
                    const uint32_t ew = scalar_byte_width(elem_type);
                    if (ew > 0U) {
                        if (!reader.skip(count * static_cast<uint64_t>(ew))) return false;
                    } else {
                        for (uint64_t i = 0; i < count; ++i) {
                            if (!skip_meta_value(reader, elem_type)) return false;
                        }
                    }
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "block_count")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.num_layers = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "embedding_length")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.hidden_dim = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "context_length")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.model_context_length = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "attention.head_count")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.num_q_heads = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "attention.head_count_kv")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.num_kv_heads = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "attention.key_length")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    explicit_key_length = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "attention.layer_norm_rms_epsilon")) {
                    double v = 1e-6;
                    if (!read_meta_f64(reader, vtype, v)) return false;
                    out_index.config.rms_eps = static_cast<float>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "rope.freq_base")) {
                    double v = 5000000.0;
                    if (!read_meta_f64(reader, vtype, v)) return false;
                    out_index.config.rope_theta = static_cast<float>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "expert_count")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.num_experts = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "expert_used_count")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.top_k_experts = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "expert_feed_forward_length")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.moe_inter_dim = static_cast<uint32_t>(v);
                    handled = true;
                } else if (key_matches_arch_suffix(key, out_index.architecture, "vocab_size")) {
                    uint64_t v = 0ULL;
                    if (!read_meta_u64(reader, vtype, v)) return false;
                    out_index.config.vocab_size = static_cast<uint32_t>(v);
                    has_explicit_vocab_meta = true;
                    handled = true;
                }
            }

            if (!handled) {
                if (!skip_meta_value(reader, vtype)) {
                    out_error = "Loi bo qua metadata value cho key '" + key + "' trong: " + shard_paths[s];
                    return false;
                }
            }
        }

        if (has_split_no && meta_split_no != static_cast<uint64_t>(s)) {
            out_error = "Thu tu split.no khong khop trong file: " + shard_paths[s];
            return false;
        }
        if (has_split_count && meta_split_count != static_cast<uint64_t>(shard_paths.size())) {
            out_error = "split.count khong khop so manh tim thay trong file: " + shard_paths[s];
            return false;
        }

        // Doc bang thong tin tensor cua manh s
        const size_t base_rec_idx = all_records.size();
        all_records.reserve(base_rec_idx + static_cast<size_t>(sinfo.tensor_count));

        for (uint64_t t = 0; t < sinfo.tensor_count; ++t) {
            RawTensorRecord rec{};
            rec.shard_id = sinfo.shard_id;
            if (!reader.read_string(rec.name) || !reader.read_pod(rec.n_dims)) {
                out_error = "Loi doc tensor info #" + std::to_string(t) + " trong: " + shard_paths[s];
                return false;
            }
            if (rec.n_dims == 0U || rec.n_dims > 4U) {
                out_error = "So chieu tensor khong hop le (" + std::to_string(rec.n_dims) + ") cho: " + rec.name;
                return false;
            }
            for (uint32_t d = 0; d < rec.n_dims; ++d) {
                if (!reader.read_pod(rec.ne[d])) {
                    out_error = "Loi doc chieu tensor cho: " + rec.name;
                    return false;
                }
            }
            if (!reader.read_pod(rec.ggml_type) || !reader.read_pod(rec.rel_off)) {
                out_error = "Loi doc quant_type/offset cho: " + rec.name;
                return false;
            }
            all_records.push_back(std::move(rec));
        }

        // Tinh data_section_offset can chinh theo general.alignment cua manh s
        sinfo.data_section_offset = align_up_u64(reader.tell(), static_cast<uint64_t>(sinfo.alignment));
        if (sinfo.data_section_offset > sinfo.file_size_bytes) {
            out_error = "data_section_offset vuot qua kich thuoc file: " + shard_paths[s];
            return false;
        }
        out_index.total_disk_bytes += sinfo.file_size_bytes;
    }

    if (expected_total_split_tensors > 0ULL && all_records.size() != expected_total_split_tensors) {
        out_error = "Tong so tensor doc duoc (" + std::to_string(all_records.size()) +
                    ") khac split.tensors.count (" + std::to_string(expected_total_split_tensors) + ")";
        return false;
    }

    // Hoan thien thong so kien truc (Qwen3 co key_length=128 != hidden_dim/num_q_heads)
    if (explicit_key_length > 0U) {
        out_index.config.head_dim = explicit_key_length;
    } else if (out_index.config.num_q_heads > 0U) {
        out_index.config.head_dim = out_index.config.hidden_dim / out_index.config.num_q_heads;
    }
    if (!has_explicit_vocab_meta && vocab_from_tokens_array > 0U) {
        out_index.config.vocab_size = vocab_from_tokens_array;
    }

    if (out_index.config.num_layers == 0U || out_index.config.num_experts == 0U) {
        out_error = "Thong so num_layers hoac num_experts khong hop le sau khi doc metadata.";
        return false;
    }

    out_index.layers.resize(out_index.config.num_layers);

    // Anh xa toan bo tensor vao MoeModelIndex va kiem tra bien vat ly tung tensor
    for (const auto& rec : all_records) {
        const GgufShardInfo& sinfo = out_index.shards[rec.shard_id];

        const uint64_t row_bytes = moe_quant_row_bytes(rec.ggml_type, rec.ne[0]);
        const uint64_t total_bytes = moe_quant_tensor_bytes(
            rec.ggml_type, rec.ne[0], rec.ne[1], rec.ne[2], rec.ne[3]
        );
        if (row_bytes == 0ULL || total_bytes == 0ULL) {
            std::ostringstream oss;
            oss << "Kieu quant khong ho tro hoac ne[0] khong chia het cho block_elems: tensor='"
                << rec.name << "', ggml_type=" << rec.ggml_type
                << " (" << moe_quant_type_name(rec.ggml_type) << "), ne[0]=" << rec.ne[0];
            out_error = oss.str();
            return false;
        }

        const uint64_t abs_offset = sinfo.data_section_offset + rec.rel_off;
        if (abs_offset + total_bytes > sinfo.file_size_bytes) {
            std::ostringstream oss;
            oss << "Tensor '" << rec.name << "' vuot qua bien cuoi file manh " << rec.shard_id
                << " (end=" << (abs_offset + total_bytes) << " > size=" << sinfo.file_size_bytes << ")";
            out_error = oss.str();
            return false;
        }

        GgufTensorSpan span{};
        span.shard_id    = rec.shard_id;
        span.quant_type  = static_cast<uint8_t>(rec.ggml_type);
        span.n_dims      = static_cast<uint8_t>(rec.n_dims);
        for (uint32_t d = 0; d < 4U; ++d) span.ne[d] = rec.ne[d];
        span.data_offset = abs_offset;
        span.total_bytes = total_bytes;
        if (rec.n_dims == 3U) {
            const uint64_t slice_bytes = row_bytes * rec.ne[1];
            if (slice_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                out_error = "expert_slice_bytes vuot qua uint32_t cho tensor: " + rec.name;
                return false;
            }
            span.expert_slice_bytes = static_cast<uint32_t>(slice_bytes);
        }

        ++out_index.total_tensors_indexed;

        if (rec.name == "token_embd.weight") {
            out_index.token_embd = span;
            if (!has_explicit_vocab_meta && vocab_from_tokens_array == 0U && span.n_dims == 2U) {
                out_index.config.vocab_size = static_cast<uint32_t>(span.ne[1]);
            }
            continue;
        }
        if (rec.name == "output_norm.weight") {
            out_index.output_norm = span;
            continue;
        }
        if (rec.name == "output.weight") {
            out_index.output = span;
            continue;
        }

        uint32_t    layer_idx = 0U;
        std::string suffix;
        if (!parse_blk_tensor_name(rec.name, layer_idx, suffix) || layer_idx >= out_index.config.num_layers) {
            ++out_index.unknown_tensors_skipped;
            continue;
        }

        MoeLayerDiskDesc& L = out_index.layers[layer_idx];
        if      (suffix == "attn_norm.weight")     L.attn_norm     = span;
        else if (suffix == "attn_q_norm.weight")   L.attn_q_norm   = span;
        else if (suffix == "attn_k_norm.weight")   L.attn_k_norm   = span;
        else if (suffix == "attn_q.weight")        L.attn_q        = span;
        else if (suffix == "attn_k.weight")        L.attn_k        = span;
        else if (suffix == "attn_v.weight")        L.attn_v        = span;
        else if (suffix == "attn_output.weight")   L.attn_o        = span;
        else if (suffix == "ffn_norm.weight")      L.ffn_norm      = span;
        else if (suffix == "ffn_gate_inp.weight")  L.ffn_gate_inp  = span;
        else if (suffix == "ffn_gate_exps.weight") L.ffn_gate_exps = span;
        else if (suffix == "ffn_up_exps.weight")   L.ffn_up_exps   = span;
        else if (suffix == "ffn_down_exps.weight") L.ffn_down_exps = span;
        else {
            ++out_index.unknown_tensors_skipped;
        }
    }

    // Ho tro truong hop tied embeddings (neu output.weight khong ton tai rieng)
    if (!out_index.output.is_valid() && out_index.token_embd.is_valid()) {
        out_index.output          = out_index.token_embd;
        out_index.tied_embeddings = true;
    }

    // Kiem tra tinh toan ven va kich thuoc hinh hoc cua toan bo mo hinh
    const auto& cfg = out_index.config;
    if (!out_index.token_embd.is_valid() ||
        !verify_tensor_dims_2d("token_embd.weight", out_index.token_embd, cfg.hidden_dim, cfg.vocab_size, out_error)) {
        if (out_error.empty()) out_error = "Thieu tensor token_embd.weight.";
        return false;
    }
    if (!out_index.output_norm.is_valid() ||
        out_index.output_norm.n_dims != 1U || out_index.output_norm.ne[0] != cfg.hidden_dim) {
        out_error = "Thieu hoac sai kich thuoc tensor output_norm.weight.";
        return false;
    }
    if (!out_index.output.is_valid() ||
        !verify_tensor_dims_2d("output.weight", out_index.output, cfg.hidden_dim, cfg.vocab_size, out_error)) {
        if (out_error.empty()) out_error = "Thieu tensor output.weight.";
        return false;
    }

    out_index.min_expert_packed_bytes = std::numeric_limits<uint32_t>::max();
    out_index.max_expert_packed_bytes = 0U;
    out_index.max_expert_bounce_bytes = 0U;

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const MoeLayerDiskDesc& L = out_index.layers[l];
        if (!L.is_complete()) {
            out_error = "Layer " + std::to_string(l) + " thieu it nhat 1 trong 12 tensor bat buoc cua Qwen3-MoE.";
            return false;
        }

        const std::string pfx = "blk." + std::to_string(l) + ".";
        if (L.attn_q_norm.ne[0] != cfg.head_dim || L.attn_k_norm.ne[0] != cfg.head_dim) {
            out_error = "Sai kich thuoc QK-Norm tai layer " + std::to_string(l);
            return false;
        }
        if (!verify_tensor_dims_2d(pfx + "attn_q.weight",        L.attn_q,       cfg.hidden_dim, cfg.q_dim(),        out_error) ||
            !verify_tensor_dims_2d(pfx + "attn_k.weight",        L.attn_k,       cfg.hidden_dim, cfg.kv_dim(),       out_error) ||
            !verify_tensor_dims_2d(pfx + "attn_v.weight",        L.attn_v,       cfg.hidden_dim, cfg.kv_dim(),       out_error) ||
            !verify_tensor_dims_2d(pfx + "attn_output.weight",   L.attn_o,       cfg.q_dim(),    cfg.hidden_dim,     out_error) ||
            !verify_tensor_dims_2d(pfx + "ffn_gate_inp.weight",  L.ffn_gate_inp, cfg.hidden_dim, cfg.num_experts,    out_error) ||
            !verify_tensor_dims_3d(pfx + "ffn_gate_exps.weight", L.ffn_gate_exps, cfg.hidden_dim,    cfg.moe_inter_dim, cfg.num_experts, out_error) ||
            !verify_tensor_dims_3d(pfx + "ffn_up_exps.weight",   L.ffn_up_exps,   cfg.hidden_dim,    cfg.moe_inter_dim, cfg.num_experts, out_error) ||
            !verify_tensor_dims_3d(pfx + "ffn_down_exps.weight", L.ffn_down_exps, cfg.moe_inter_dim, cfg.hidden_dim,    cfg.num_experts, out_error)) {
            return false;
        }

        out_index.total_attention_bytes   += L.attention_total_bytes();
        out_index.total_router_norm_bytes += L.router_and_norms_bytes();
        out_index.total_experts_bytes     += L.all_experts_total_bytes();

        const uint32_t packed = L.single_expert_packed_bytes();
        const uint32_t bounce = L.single_expert_bounce_bytes();
        out_index.min_expert_packed_bytes = std::min(out_index.min_expert_packed_bytes, packed);
        out_index.max_expert_packed_bytes = std::max(out_index.max_expert_packed_bytes, packed);
        out_index.max_expert_bounce_bytes = std::max(out_index.max_expert_bounce_bytes, bounce);
    }

    return true;
}

std::string GgufSplitLoader::format_summary(const MoeModelIndex& index) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    std::map<uint8_t, uint32_t> attn_quants;
    std::map<uint8_t, uint32_t> router_quants;
    std::map<uint8_t, uint32_t> gate_up_quants;
    std::map<uint8_t, uint32_t> down_quants;

    for (const auto& L : index.layers) {
        attn_quants[L.attn_q.quant_type]++;
        attn_quants[L.attn_k.quant_type]++;
        attn_quants[L.attn_v.quant_type]++;
        attn_quants[L.attn_o.quant_type]++;
        router_quants[L.ffn_gate_inp.quant_type]++;
        gate_up_quants[L.ffn_gate_exps.quant_type]++;
        gate_up_quants[L.ffn_up_exps.quant_type]++;
        down_quants[L.ffn_down_exps.quant_type]++;
    }

    auto fmt_qmap = [](const std::map<uint8_t, uint32_t>& m) {
        std::ostringstream s;
        bool first = true;
        for (const auto& [qt, cnt] : m) {
            if (!first) s << ", ";
            first = false;
            s << moe_quant_type_name(qt) << "(" << static_cast<uint32_t>(qt) << ")x" << cnt;
        }
        return s.str();
    };

    const auto& c = index.config;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "=== Vortex-MoE GGUF Split Index ===\n";
    oss << "  Architecture : " << index.architecture << " (" << index.model_name << ")\n";
    oss << "  Shards       : " << index.shards.size() << " files, total "
        << (static_cast<double>(index.total_disk_bytes) / kGiB) << " GiB\n";
    for (const auto& s : index.shards) {
        oss << "    [" << s.shard_id << "] " << fs::path(s.file_path).filename().string()
            << " | " << (static_cast<double>(s.file_size_bytes) / kGiB) << " GiB"
            << " | tensors=" << s.tensor_count
            << " | align=" << s.alignment
            << " | data_off=" << s.data_section_offset << "\n";
    }
    oss << "  Config       : L=" << c.num_layers
        << ", H=" << c.hidden_dim
        << ", Q=" << c.num_q_heads << "x" << c.head_dim << " (" << c.q_dim() << ")"
        << ", KV=" << c.num_kv_heads << "x" << c.head_dim << " (" << c.kv_dim() << ")"
        << ", Experts=" << c.num_experts << " (Top-" << c.top_k_experts << ", inter=" << c.moe_inter_dim << ")\n";
    oss << "  RoPE / Norm  : theta=" << c.rope_theta << ", rms_eps=" << std::scientific << c.rms_eps
        << std::fixed << ", vocab=" << c.vocab_size << ", max_ctx=" << c.model_context_length << "\n";
    oss << "  Global Sizes : token_embd=" << (static_cast<double>(index.token_embd.total_bytes) / kMiB)
        << " MiB [" << moe_quant_type_name(index.token_embd.quant_type) << "]"
        << ", output=" << (static_cast<double>(index.output.total_bytes) / kMiB)
        << " MiB [" << moe_quant_type_name(index.output.quant_type) << "]\n";
    oss << "  Hot Weights  : Attention=" << (static_cast<double>(index.total_attention_bytes) / kMiB)
        << " MiB, Router+Norms=" << (static_cast<double>(index.total_router_norm_bytes) / kMiB) << " MiB\n";
    oss << "  Cold Experts : Total=" << (static_cast<double>(index.total_experts_bytes) / kGiB)
        << " GiB | 1 Expert packed=[" << (static_cast<double>(index.min_expert_packed_bytes) / kMiB)
        << " .. " << (static_cast<double>(index.max_expert_packed_bytes) / kMiB) << "] MiB"
        << " | max_bounce=" << (static_cast<double>(index.max_expert_bounce_bytes) / kMiB) << " MiB\n";
    oss << "  Quant Mix    :\n";
    oss << "    Attention  : " << fmt_qmap(attn_quants) << "\n";
    oss << "    Router     : " << fmt_qmap(router_quants) << "\n";
    oss << "    Gate/Up    : " << fmt_qmap(gate_up_quants) << "\n";
    oss << "    Down       : " << fmt_qmap(down_quants) << "\n";
    if (index.unknown_tensors_skipped > 0ULL) {
        oss << "  Skipped Misc : " << index.unknown_tensors_skipped << " tensors\n";
    }
    return oss.str();
}

} // namespace vortex::moe
