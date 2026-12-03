#include "tokenizer/qwen3_tokenizer.hpp"

#include "io/gguf_split_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace fs = std::filesystem;

namespace vortex::moe {

namespace {

inline constexpr uint32_t kGgufMagic = 0x46554747U; // "GGUF"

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

// Bo doc tuan tu co dem 2 MiB de nap nhanh ~152k tokens + ~151k merges tu Shard 0
class FastGgufReader {
public:
    explicit FastGgufReader(size_t buf_bytes = 2ULL * 1024ULL * 1024ULL)
        : buf_(buf_bytes), pos_(0), len_(0), file_pos_(0), file_size_(0) {}

    bool open(const fs::path& path, std::string& err) {
        std::error_code ec;
        file_size_ = fs::file_size(path, ec);
        if (ec || file_size_ == 0ULL) {
            err = "Qwen3Tokenizer: khong doc duoc kich thuoc file " + path.string();
            return false;
        }
        ifs_.open(path, std::ios::binary);
        if (!ifs_.is_open()) {
            err = "Qwen3Tokenizer: khong mo duoc file " + path.string();
            return false;
        }
        pos_ = len_ = 0ULL;
        file_pos_ = 0ULL;
        return true;
    }

    bool read_exact(void* dst, size_t bytes) {
        auto* out = static_cast<uint8_t*>(dst);
        size_t rem = bytes;
        while (rem > 0ULL) {
            const size_t avail = len_ - pos_;
            if (avail > 0ULL) {
                const size_t take = (rem < avail) ? rem : avail;
                std::memcpy(out, buf_.data() + pos_, take);
                out       += take;
                pos_      += take;
                file_pos_ += static_cast<uint64_t>(take);
                rem       -= take;
                continue;
            }
            if (!refill()) return false;
        }
        return true;
    }

    bool skip(uint64_t bytes) {
        if (bytes == 0ULL) return true;
        if (file_pos_ + bytes > file_size_) return false;
        const uint64_t avail = static_cast<uint64_t>(len_ - pos_);
        if (bytes <= avail) {
            pos_      += static_cast<size_t>(bytes);
            file_pos_ += bytes;
            return true;
        }
        const uint64_t target = file_pos_ + bytes;
        ifs_.clear();
        ifs_.seekg(static_cast<std::streamoff>(target), std::ios::beg);
        if (!ifs_.good()) return false;
        pos_ = len_ = 0ULL;
        file_pos_ = target;
        return true;
    }

    template <typename T>
    bool read_pod(T& v) {
        return read_exact(&v, sizeof(T));
    }

    bool read_string(std::string& out, uint64_t max_len = 64ULL * 1024ULL * 1024ULL) {
        uint64_t n = 0ULL;
        if (!read_pod(n) || n > max_len) return false;
        out.resize(static_cast<size_t>(n));
        if (n > 0ULL && !read_exact(out.data(), static_cast<size_t>(n))) return false;
        return true;
    }

    bool skip_string() {
        uint64_t n = 0ULL;
        if (!read_pod(n)) return false;
        return skip(n);
    }

private:
    bool refill() {
        pos_ = len_ = 0ULL;
        if (file_pos_ >= file_size_) return false;
        const uint64_t rem = file_size_ - file_pos_;
        const size_t want = static_cast<size_t>(
            (rem < static_cast<uint64_t>(buf_.size())) ? rem : static_cast<uint64_t>(buf_.size())
        );
        ifs_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(want));
        const auto got = ifs_.gcount();
        if (got <= 0) return false;
        len_ = static_cast<size_t>(got);
        return true;
    }

    std::ifstream        ifs_;
    std::vector<uint8_t> buf_;
    size_t               pos_;
    size_t               len_;
    uint64_t             file_pos_;
    uint64_t             file_size_;
};

uint32_t scalar_width(uint32_t t) noexcept {
    switch (t) {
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

bool skip_meta_val(FastGgufReader& r, uint32_t t) {
    const uint32_t w = scalar_width(t);
    if (w > 0U) return r.skip(w);
    if (t == kMetaString) return r.skip_string();
    if (t == kMetaArray) {
        uint32_t et = 0U;
        uint64_t cnt = 0ULL;
        if (!r.read_pod(et) || !r.read_pod(cnt)) return false;
        const uint32_t ew = scalar_width(et);
        if (ew > 0U) return r.skip(cnt * static_cast<uint64_t>(ew));
        for (uint64_t i = 0ULL; i < cnt; ++i) {
            if (!skip_meta_val(r, et)) return false;
        }
        return true;
    }
    return false;
}

bool read_meta_i64(FastGgufReader& r, uint32_t t, int64_t& out) {
    switch (t) {
        case kMetaUint8:  { uint8_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt8:   { int8_t   v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaUint16: { uint16_t v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaInt16:  { int16_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaUint32: { uint32_t v = 0; if (!r.read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
        case kMetaInt32:  { int32_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        case kMetaUint64: { uint64_t v = 0; if (!r.read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
        case kMetaInt64:  { int64_t  v = 0; if (!r.read_pod(v)) return false; out = v; return true; }
        default:          return false;
    }
}

// Ma hoa 1 Unicode codepoint thanh chuoi UTF-8
std::string encode_utf8_cp(uint32_t cp) {
    std::string s;
    if (cp <= 0x7FU) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        s.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        s.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        s.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return s;
}

// Giai ma 1 codepoint UTF-8 tai vi tri pos; tra ve so byte da doc (>= 1)
size_t decode_utf8_cp(const std::string& s, size_t pos, uint32_t& out_cp) noexcept {
    const size_t n = s.size();
    if (pos >= n) {
        out_cp = 0U;
        return 0ULL;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80U) {
        out_cp = b0;
        return 1ULL;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1ULL < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
        if ((b1 & 0xC0U) == 0x80U) {
            out_cp = (static_cast<uint32_t>(b0 & 0x1FU) << 6) | static_cast<uint32_t>(b1 & 0x3FU);
            return 2ULL;
        }
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 2ULL < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2ULL]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            out_cp = (static_cast<uint32_t>(b0 & 0x0FU) << 12)
                   | (static_cast<uint32_t>(b1 & 0x3FU) << 6)
                   | static_cast<uint32_t>(b2 & 0x3FU);
            return 3ULL;
        }
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 3ULL < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2ULL]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3ULL]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            out_cp = (static_cast<uint32_t>(b0 & 0x07U) << 18)
                   | (static_cast<uint32_t>(b1 & 0x3FU) << 12)
                   | (static_cast<uint32_t>(b2 & 0x3FU) << 6)
                   | static_cast<uint32_t>(b3 & 0x3FU);
            return 4ULL;
        }
    }
    // Byte don khong hop le -> xu ly nhu 1 byte raw
    out_cp = b0;
    return 1ULL;
}

// Phan loai ky tu Unicode phuc vu Pre-Tokenizer chuan Qwen2/Qwen3
// Ho tro day du ASCII, Latin Extended & Tieng Viet (U+00C0..U+024F, U+1E00..U+1EFF), CJK, Cyrillic...
bool is_unicode_newline(uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

bool is_unicode_whitespace(uint32_t cp) noexcept {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    if (cp == 0x00A0U || cp == 0x1680U || cp == 0x2028U || cp == 0x2029U ||
        cp == 0x202FU || cp == 0x205FU || cp == 0x3000U) {
        return true;
    }
    return (cp >= 0x2000U && cp <= 0x200AU);
}

bool is_unicode_digit(uint32_t cp) noexcept {
    return (cp >= '0' && cp <= '9');
}

bool is_unicode_letter(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80U) return false;
    // Latin-1 Supplement letters (loai tru dau nhan 0xD7 va chia 0xF7)
    if ((cp >= 0x00C0U && cp <= 0x00D6U) ||
        (cp >= 0x00D8U && cp <= 0x00F6U) ||
        (cp >= 0x00F8U && cp <= 0x02FFU)) {
        return true;
    }
    // Combining marks + Greek/Cyrillic/Hebrew/Arabic/Devanagari/Thai + Vietnamese Latin Extended Additional (1E00..1EFF)
    if (cp >= 0x0300U && cp <= 0x1FFFU) {
        return true;
    }
    // CJK, Hiragana, Katakana, Hangul
    if ((cp >= 0x3040U && cp <= 0x30FFU) ||
        (cp >= 0x3400U && cp <= 0x9FFFU) ||
        (cp >= 0xAC00U && cp <= 0xD7AFU) ||
        (cp >= 0xF900U && cp <= 0xFAFFU) ||
        (cp >= 0x20000U && cp <= 0x2FFFFU)) {
        return true;
    }
    return false;
}

// Kiem tra hau to viet tat tieng Anh: 's, 't, 're, 've, 'm, 'll, 'd (khong phan biet hoa/thuong)
size_t match_en_contraction(const std::string& s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos + 1ULL >= n || s[pos] != '\'') return 0ULL;
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1ULL])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2ULL;
    }
    if (pos + 2ULL < n) {
        const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2ULL])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3ULL;
        }
    }
    return 0ULL;
}

// Pre-tokenizer thuan C++ tuong duong bieu thuc chinh quy Qwen2/Qwen3:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void pretokenize_qwen3(const std::string& text, std::vector<std::pair<size_t, size_t>>& out_spans) {
    out_spans.clear();
    const size_t n = text.size();
    size_t i = 0ULL;

    while (i < n) {
        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        const size_t clen = match_en_contraction(text, i);
        if (clen > 0ULL) {
            out_spans.emplace_back(i, clen);
            i += clen;
            continue;
        }

        uint32_t cp0 = 0U;
        const size_t len0 = decode_utf8_cp(text, i, cp0);

        // 2a. \p{L}+
        if (is_unicode_letter(cp0)) {
            size_t j = i + len0;
            while (j < n) {
                uint32_t cp = 0U;
                const size_t cl = decode_utf8_cp(text, j, cp);
                if (!is_unicode_letter(cp)) break;
                j += cl;
            }
            out_spans.emplace_back(i, j - i);
            i = j;
            continue;
        }

        // 2b. [^\r\n\p{L}\p{N}]\p{L}+ (vd: " hello", "-word", " tiếng")
        if (!is_unicode_newline(cp0) && !is_unicode_digit(cp0) && (i + len0 < n)) {
            uint32_t cp1 = 0U;
            const size_t len1 = decode_utf8_cp(text, i + len0, cp1);
            if (is_unicode_letter(cp1)) {
                size_t j = i + len0 + len1;
                while (j < n) {
                    uint32_t cp = 0U;
                    const size_t cl = decode_utf8_cp(text, j, cp);
                    if (!is_unicode_letter(cp)) break;
                    j += cl;
                }
                out_spans.emplace_back(i, j - i);
                i = j;
                continue;
            }
        }

        // 3. \p{N} (Qwen2/Qwen3 tach RIENG TUNG CHU SO mot!)
        if (is_unicode_digit(cp0)) {
            out_spans.emplace_back(i, len0);
            i += len0;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t p = i;
            if (cp0 == ' ' && (i + len0 < n)) {
                p = i + len0;
            }
            uint32_t cp_p = 0U;
            const size_t len_p = decode_utf8_cp(text, p, cp_p);
            if (len_p > 0ULL && !is_unicode_whitespace(cp_p) && !is_unicode_letter(cp_p) && !is_unicode_digit(cp_p)) {
                size_t j = p + len_p;
                while (j < n) {
                    uint32_t cp = 0U;
                    const size_t cl = decode_utf8_cp(text, j, cp);
                    if (is_unicode_whitespace(cp) || is_unicode_letter(cp) || is_unicode_digit(cp)) break;
                    j += cl;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) {
                    ++j;
                }
                out_spans.emplace_back(i, j - i);
                i = j;
                continue;
            }
        }

        // 5, 6, 7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_whitespace(cp0)) {
            size_t j = i;
            size_t last_nl_end = 0ULL;
            size_t last_ws_start = i;

            while (j < n) {
                uint32_t cp = 0U;
                const size_t cl = decode_utf8_cp(text, j, cp);
                if (!is_unicode_whitespace(cp)) break;
                last_ws_start = j;
                j += cl;
                if (is_unicode_newline(cp)) {
                    last_nl_end = j;
                }
            }

            if (last_nl_end > i) {
                // Rule 5: \s*[\r\n]+
                out_spans.emplace_back(i, last_nl_end - i);
                i = last_nl_end;
            } else if (j < n && last_ws_start > i) {
                // Rule 6: \s+(?!\S) -> giu lai ky tu khoang trang cuoi de ghep voi tu tiep theo
                out_spans.emplace_back(i, last_ws_start - i);
                i = last_ws_start;
            } else {
                // Rule 7: \s+
                out_spans.emplace_back(i, j - i);
                i = j;
            }
            continue;
        }

        // Fallback an toan
        out_spans.emplace_back(i, len0);
        i += len0;
    }
}

struct MergeTarget {
    int32_t rank      = std::numeric_limits<int32_t>::max();
    int32_t merged_id = -1;
};

inline uint64_t pack_pair(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32)
         | static_cast<uint64_t>(static_cast<uint32_t>(b));
}

} // namespace

// ============================================================================
// Utf8StreamDecoder
// ============================================================================

std::string Utf8StreamDecoder::push_bytes(const std::string& raw_bytes) {
    if (raw_bytes.empty()) return {};
    pending_.append(raw_bytes);

    size_t valid_end = 0ULL;
    const size_t n   = pending_.size();

    while (valid_end < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[valid_end]);
        size_t need = 1ULL;
        if (b0 < 0x80U) {
            need = 1ULL;
        } else if ((b0 & 0xE0U) == 0xC0U) {
            need = 2ULL;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            need = 3ULL;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            need = 4ULL;
        } else {
            // Byte continuation lac loai -> xa luon de khong treo luong in
            ++valid_end;
            continue;
        }

        if (valid_end + need > n) {
            // Chuoi nhieu byte chua du -> giu lai trong pending_ cho token sau
            break;
        }

        bool ok = true;
        for (size_t k = 1ULL; k < need; ++k) {
            if ((static_cast<uint8_t>(pending_[valid_end + k]) & 0xC0U) != 0x80U) {
                ok = false;
                break;
            }
        }
        valid_end += ok ? need : 1ULL;
    }

    if (valid_end == 0ULL) return {};
    std::string ready = pending_.substr(0ULL, valid_end);
    pending_.erase(0ULL, valid_end);
    return ready;
}

std::string Utf8StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

// ============================================================================
// Qwen3Tokenizer::Impl
// ============================================================================

struct SpecialEntry {
    std::string text;
    int32_t     id = -1;
};

struct Qwen3Tokenizer::Impl {
    bool                                        loaded       = false;
    int32_t                                     bos_id       = -1;
    int32_t                                     eos_id       = 151645; // <|im_end|>
    int32_t                                     pad_id       = 151643; // <|endoftext|>
    int32_t                                     im_start_id  = 151644; // <|im_start|>
    int32_t                                     im_end_id    = 151645; // <|im_end|>
    int32_t                                     eot_id       = 151643; // <|endoftext|>

    std::vector<std::string>                    vocab_tokens;
    std::vector<std::string>                    id_to_raw_bytes;
    std::vector<uint8_t>                        is_special;
    std::unordered_map<std::string, int32_t>    token_to_id_map;

    // Bang anh xa GPT-2 Byte <-> Unicode
    std::array<std::string, 256>                byte_to_unicode;
    std::array<int32_t, 256>                    byte_to_token_id{};
    std::unordered_map<uint32_t, uint8_t>       unicode_to_byte;

    // Bang rank BPE merge theo cap token ID (0 cap phat chuoi khi encode!)
    std::unordered_map<uint64_t, MergeTarget>   merge_map;

    // Special tokens phan nhom theo ky tu dau, sap xep giam dan theo do dai (longest match)
    std::array<std::vector<SpecialEntry>, 256>  special_buckets;

    void init_gpt2_byte_tables() {
        unicode_to_byte.clear();
        std::array<bool, 256> direct{};
        for (int b = 33;  b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t extra_cp = 256U;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : (extra_cp++);
            byte_to_unicode[static_cast<size_t>(b)] = encode_utf8_cp(cp);
            unicode_to_byte[cp]                     = static_cast<uint8_t>(b);
            byte_to_token_id[static_cast<size_t>(b)] = -1;
        }
    }

    std::string gpt2_unicode_to_raw_bytes(const std::string& tok) const {
        std::string raw;
        raw.reserve(tok.size());
        size_t pos = 0ULL;
        while (pos < tok.size()) {
            uint32_t cp = 0U;
            const size_t len = decode_utf8_cp(tok, pos, cp);
            const auto it = unicode_to_byte.find(cp);
            if (it != unicode_to_byte.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                raw.append(tok, pos, len);
            }
            pos += len;
        }
        return raw;
    }

    void encode_bpe_segment(const std::string& text, size_t seg_start, size_t seg_len, std::vector<int32_t>& out) const {
        if (seg_len == 0ULL) return;
        const std::string sub = text.substr(seg_start, seg_len);

        std::vector<std::pair<size_t, size_t>> spans;
        pretokenize_qwen3(sub, spans);

        std::vector<int32_t> work;
        work.reserve(64ULL);

        for (const auto& [off, len] : spans) {
            work.clear();
            // Kiem tra nhanh xem ca manh da la 1 token co san chua
            if (len <= 64ULL) {
                std::string gpt2_str;
                gpt2_str.reserve(len * 2ULL);
                for (size_t k = 0ULL; k < len; ++k) {
                    const uint8_t b = static_cast<uint8_t>(sub[off + k]);
                    gpt2_str.append(byte_to_unicode[b]);
                }
                const auto exact_it = token_to_id_map.find(gpt2_str);
                if (exact_it != token_to_id_map.end() && !is_special[static_cast<size_t>(exact_it->second)]) {
                    out.push_back(exact_it->second);
                    continue;
                }
            }

            // Chuyen tung byte thanh token ID ban dau
            for (size_t k = 0ULL; k < len; ++k) {
                const uint8_t b   = static_cast<uint8_t>(sub[off + k]);
                const int32_t tid = byte_to_token_id[b];
                if (tid >= 0) {
                    work.push_back(tid);
                }
            }

            // Vong lap ghep cap BPE theo rank nho nhat
            while (work.size() >= 2ULL) {
                int32_t best_rank      = std::numeric_limits<int32_t>::max();
                int32_t best_merged_id = -1;
                size_t  best_idx       = std::numeric_limits<size_t>::max();

                for (size_t idx = 0ULL; idx + 1ULL < work.size(); ++idx) {
                    const auto it = merge_map.find(pack_pair(work[idx], work[idx + 1ULL]));
                    if (it != merge_map.end() && it->second.rank < best_rank) {
                        best_rank      = it->second.rank;
                        best_merged_id = it->second.merged_id;
                        best_idx       = idx;
                    }
                }

                if (best_merged_id < 0) {
                    break;
                }

                // Ghep tat ca cac cap trung nhau tu trai sang phai neu xuat hien lien tiep
                const int32_t left_id  = work[best_idx];
                const int32_t right_id = work[best_idx + 1ULL];
                size_t write_pos = 0ULL;
                size_t read_pos  = 0ULL;
                while (read_pos < work.size()) {
                    if (read_pos + 1ULL < work.size() &&
                        work[read_pos] == left_id && work[read_pos + 1ULL] == right_id) {
                        work[write_pos++] = best_merged_id;
                        read_pos += 2ULL;
                    } else {
                        work[write_pos++] = work[read_pos++];
                    }
                }
                work.resize(write_pos);
            }

            for (int32_t id : work) {
                out.push_back(id);
            }
        }
    }
};

// ============================================================================
// Qwen3Tokenizer Public Methods
// ============================================================================

Qwen3Tokenizer::Qwen3Tokenizer()
    : impl_(std::make_unique<Impl>()) {}

Qwen3Tokenizer::~Qwen3Tokenizer() = default;
Qwen3Tokenizer::Qwen3Tokenizer(Qwen3Tokenizer&&) noexcept = default;
Qwen3Tokenizer& Qwen3Tokenizer::operator=(Qwen3Tokenizer&&) noexcept = default;

bool Qwen3Tokenizer::load_from_gguf(const std::string& model_path, std::string& out_error) {
    out_error.clear();
    impl_ = std::make_unique<Impl>();
    impl_->init_gpt2_byte_tables();

    std::vector<std::string> shard_paths;
    if (!GgufSplitLoader::discover_shards(model_path, shard_paths, out_error) || shard_paths.empty()) {
        return false;
    }

    // Toan bo metadata tokenizer nam trong Shard 0
    FastGgufReader reader;
    if (!reader.open(fs::path(shard_paths[0]), out_error)) {
        return false;
    }

    uint32_t magic = 0U, version = 0U;
    uint64_t tensor_count = 0ULL, kv_count = 0ULL;
    if (!reader.read_pod(magic) || magic != kGgufMagic ||
        !reader.read_pod(version) || (version != 2U && version != 3U) ||
        !reader.read_pod(tensor_count) || !reader.read_pod(kv_count)) {
        out_error = "Qwen3Tokenizer: sai GGUF header trong Shard 0.";
        return false;
    }

    std::vector<std::string> raw_merges;
    std::vector<int32_t>     token_types;

    for (uint64_t kv = 0ULL; kv < kv_count; ++kv) {
        std::string key;
        uint32_t    vtype = 0U;
        if (!reader.read_string(key) || !reader.read_pod(vtype)) {
            out_error = "Qwen3Tokenizer: loi doc metadata KV #" + std::to_string(kv);
            return false;
        }

        if (key == "tokenizer.ggml.tokens" && vtype == kMetaArray) {
            uint32_t et = 0U;
            uint64_t cnt = 0ULL;
            if (!reader.read_pod(et) || et != kMetaString || !reader.read_pod(cnt)) {
                out_error = "Qwen3Tokenizer: dinh dang tokenizer.ggml.tokens khong hop le.";
                return false;
            }
            impl_->vocab_tokens.resize(static_cast<size_t>(cnt));
            for (uint64_t i = 0ULL; i < cnt; ++i) {
                if (!reader.read_string(impl_->vocab_tokens[static_cast<size_t>(i)])) {
                    out_error = "Qwen3Tokenizer: loi doc token #" + std::to_string(i);
                    return false;
                }
            }
        } else if (key == "tokenizer.ggml.merges" && vtype == kMetaArray) {
            uint32_t et = 0U;
            uint64_t cnt = 0ULL;
            if (!reader.read_pod(et) || et != kMetaString || !reader.read_pod(cnt)) {
                out_error = "Qwen3Tokenizer: dinh dang tokenizer.ggml.merges khong hop le.";
                return false;
            }
            raw_merges.resize(static_cast<size_t>(cnt));
            for (uint64_t i = 0ULL; i < cnt; ++i) {
                if (!reader.read_string(raw_merges[static_cast<size_t>(i)])) {
                    out_error = "Qwen3Tokenizer: loi doc merge #" + std::to_string(i);
                    return false;
                }
            }
        } else if (key == "tokenizer.ggml.token_type" && vtype == kMetaArray) {
            uint32_t et = 0U;
            uint64_t cnt = 0ULL;
            if (!reader.read_pod(et) || !reader.read_pod(cnt)) {
                out_error = "Qwen3Tokenizer: dinh dang tokenizer.ggml.token_type khong hop le.";
                return false;
            }
            token_types.resize(static_cast<size_t>(cnt), 1);
            for (uint64_t i = 0ULL; i < cnt; ++i) {
                int64_t tv = 1;
                if (!read_meta_i64(reader, et, tv)) {
                    out_error = "Qwen3Tokenizer: loi doc token_type #" + std::to_string(i);
                    return false;
                }
                token_types[static_cast<size_t>(i)] = static_cast<int32_t>(tv);
            }
        } else if (key == "tokenizer.ggml.bos_token_id") {
            int64_t v = -1;
            if (!read_meta_i64(reader, vtype, v)) return false;
            impl_->bos_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            int64_t v = 151645;
            if (!read_meta_i64(reader, vtype, v)) return false;
            impl_->eos_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            int64_t v = 151643;
            if (!read_meta_i64(reader, vtype, v)) return false;
            impl_->pad_id = static_cast<int32_t>(v);
        } else {
            if (!skip_meta_val(reader, vtype)) {
                out_error = "Qwen3Tokenizer: loi bo qua metadata '" + key + "'";
                return false;
            }
        }
    }

    const size_t V = impl_->vocab_tokens.size();
    if (V == 0ULL) {
        out_error = "Qwen3Tokenizer: khong tim thay tokenizer.ggml.tokens trong Shard 0.";
        return false;
    }

    impl_->token_to_id_map.reserve(V * 2ULL);
    impl_->id_to_raw_bytes.resize(V);
    impl_->is_special.assign(V, 0U);

    for (size_t id = 0ULL; id < V; ++id) {
        const std::string& tok = impl_->vocab_tokens[id];
        impl_->token_to_id_map[tok] = static_cast<int32_t>(id);

        // Token type: 3 = CONTROL, 4 = USER_DEFINED (GGUF standard)
        bool sp = false;
        if (id < token_types.size()) {
            const int32_t tt = token_types[id];
            if (tt == 3 || tt == 4) {
                sp = true;
            }
        } else if (tok.size() >= 5ULL && tok.compare(0ULL, 2ULL, "<|") == 0 &&
                   tok.compare(tok.size() - 2ULL, 2ULL, "|>") == 0) {
            sp = true;
        }

        if (sp && !tok.empty()) {
            impl_->is_special[id]      = 1U;
            impl_->id_to_raw_bytes[id] = tok;
            const uint8_t first_b      = static_cast<uint8_t>(tok[0]);
            impl_->special_buckets[first_b].push_back(SpecialEntry{tok, static_cast<int32_t>(id)});
        } else {
            impl_->id_to_raw_bytes[id] = impl_->gpt2_unicode_to_raw_bytes(tok);
        }
    }

    // Sap xep tung bucket special token theo chieu dai giam dan (longest-match first)
    for (auto& bucket : impl_->special_buckets) {
        std::sort(bucket.begin(), bucket.end(), [](const SpecialEntry& a, const SpecialEntry& b) {
            return a.text.size() > b.text.size();
        });
    }

    // Anh xa 256 single-byte tokens
    for (int b = 0; b < 256; ++b) {
        const auto it = impl_->token_to_id_map.find(impl_->byte_to_unicode[static_cast<size_t>(b)]);
        if (it != impl_->token_to_id_map.end()) {
            impl_->byte_to_token_id[static_cast<size_t>(b)] = it->second;
        }
    }

    // Xay dung bang rank BPE merge bang cap token ID
    impl_->merge_map.reserve(raw_merges.size() * 2ULL);
    for (size_t rank = 0ULL; rank < raw_merges.size(); ++rank) {
        const std::string& m = raw_merges[rank];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos || sp == 0ULL || sp + 1ULL >= m.size()) {
            continue;
        }
        const std::string a = m.substr(0ULL, sp);
        const std::string b = m.substr(sp + 1ULL);

        const auto it_a = impl_->token_to_id_map.find(a);
        const auto it_b = impl_->token_to_id_map.find(b);
        if (it_a == impl_->token_to_id_map.end() || it_b == impl_->token_to_id_map.end()) {
            continue;
        }
        const auto it_ab = impl_->token_to_id_map.find(a + b);
        if (it_ab == impl_->token_to_id_map.end()) {
            continue;
        }

        const uint64_t key = pack_pair(it_a->second, it_b->second);
        impl_->merge_map.emplace(key, MergeTarget{static_cast<int32_t>(rank), it_ab->second});
    }

    // Cap nhat chinh xac cac special ID cot loi cua Qwen3
    const int32_t found_im_start = token_to_id("<|im_start|>");
    const int32_t found_im_end   = token_to_id("<|im_end|>");
    const int32_t found_eot      = token_to_id("<|endoftext|>");
    if (found_im_start >= 0) impl_->im_start_id = found_im_start;
    if (found_im_end   >= 0) impl_->im_end_id   = found_im_end;
    if (found_eot      >= 0) impl_->eot_id      = found_eot;

    impl_->loaded = true;
    return true;
}

bool Qwen3Tokenizer::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

std::vector<int32_t> Qwen3Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!is_loaded() || text.empty()) return out;

    out.reserve(text.size() / 2ULL + 8ULL);

    if (!parse_special) {
        impl_->encode_bpe_segment(text, 0ULL, text.size(), out);
        return out;
    }

    const size_t n = text.size();
    size_t seg_start = 0ULL;
    size_t pos       = 0ULL;

    while (pos < n) {
        const auto& bucket = impl_->special_buckets[static_cast<uint8_t>(text[pos])];
        int32_t matched_id  = -1;
        size_t  matched_len = 0ULL;

        for (const auto& entry : bucket) {
            const size_t elen = entry.text.size();
            if (pos + elen <= n && text.compare(pos, elen, entry.text) == 0) {
                matched_id  = entry.id;
                matched_len = elen;
                break;
            }
        }

        if (matched_id >= 0) {
            if (pos > seg_start) {
                impl_->encode_bpe_segment(text, seg_start, pos - seg_start, out);
            }
            out.push_back(matched_id);
            pos       += matched_len;
            seg_start  = pos;
        } else {
            ++pos;
        }
    }

    if (n > seg_start) {
        impl_->encode_bpe_segment(text, seg_start, n - seg_start, out);
    }
    return out;
}

std::string Qwen3Tokenizer::decode_token_bytes(int32_t token_id, bool skip_special) const {
    if (!is_loaded() || token_id < 0 || static_cast<size_t>(token_id) >= impl_->id_to_raw_bytes.size()) {
        return {};
    }
    if (skip_special && impl_->is_special[static_cast<size_t>(token_id)] != 0U) {
        return {};
    }
    return impl_->id_to_raw_bytes[static_cast<size_t>(token_id)];
}

std::string Qwen3Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    if (!is_loaded()) return out;
    out.reserve(token_ids.size() * 4ULL);
    for (int32_t id : token_ids) {
        out.append(decode_token_bytes(id, skip_special));
    }
    return out;
}

std::string Qwen3Tokenizer::format_chat_prompt(
    const std::vector<ChatMessage>& messages,
    bool                            add_generation_prompt
) const {
    // Dinh dang ChatML chuan Qwen3-235B-A22B-Instruct-2507 (Non-Thinking)
    std::string prompt;
    prompt.reserve(512ULL);
    for (const auto& msg : messages) {
        prompt.append("<|im_start|>");
        prompt.append(msg.role);
        prompt.push_back('\n');
        prompt.append(msg.content);
        prompt.append("<|im_end|>\n");
    }
    if (add_generation_prompt) {
        prompt.append("<|im_start|>assistant\n");
    }
    return prompt;
}

uint32_t Qwen3Tokenizer::vocab_size() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->vocab_tokens.size()) : 0U;
}

int32_t Qwen3Tokenizer::bos_token_id() const noexcept { return impl_ ? impl_->bos_id : -1; }
int32_t Qwen3Tokenizer::eos_token_id() const noexcept { return impl_ ? impl_->eos_id : 151645; }
int32_t Qwen3Tokenizer::pad_token_id() const noexcept { return impl_ ? impl_->pad_id : 151643; }
int32_t Qwen3Tokenizer::im_start_id()  const noexcept { return impl_ ? impl_->im_start_id : 151644; }
int32_t Qwen3Tokenizer::im_end_id()    const noexcept { return impl_ ? impl_->im_end_id : 151645; }

bool Qwen3Tokenizer::is_stop_token(int32_t token_id) const noexcept {
    if (!impl_) return false;
    return token_id == impl_->eos_id || token_id == impl_->im_end_id || token_id == impl_->eot_id;
}

bool Qwen3Tokenizer::is_special_token(int32_t token_id) const noexcept {
    if (!impl_ || token_id < 0 || static_cast<size_t>(token_id) >= impl_->is_special.size()) {
        return false;
    }
    return impl_->is_special[static_cast<size_t>(token_id)] != 0U;
}

int32_t Qwen3Tokenizer::token_to_id(const std::string& token_str) const noexcept {
    if (!impl_) return -1;
    const auto it = impl_->token_to_id_map.find(token_str);
    return (it != impl_->token_to_id_map.end()) ? it->second : -1;
}

} // namespace vortex::moe
