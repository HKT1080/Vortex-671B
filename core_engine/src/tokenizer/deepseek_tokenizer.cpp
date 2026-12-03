// core_engine/src/tokenizer/deepseek_tokenizer.cpp
#include "tokenizer/deepseek_tokenizer.hpp"
#include "io/deepseek_gguf_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vortex::deepseek {

namespace {

// Chuoi UTF-8 chuan cua DeepSeek-V3-0324:
//   U+FF5C (｜) = \xEF\xBD\x9C
//   U+2581 (▁) = \xE2\x96\x81
constexpr const char* kDsBosTag       = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kDsEosTag       = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kDsUserTag      = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
constexpr const char* kDsAssistantTag = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
constexpr const char* kDsThinkOpen    = "<think>";
constexpr const char* kDsThinkClose   = "</think>";

constexpr uint32_t kGgufMagic = 0x46554747U; // "GGUF"

enum GgufValType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

enum GgufTokenType : int32_t {
    TOKEN_TYPE_NORMAL       = 1,
    TOKEN_TYPE_UNKNOWN      = 2,
    TOKEN_TYPE_CONTROL      = 3,
    TOKEN_TYPE_USER_DEFINED = 4,
    TOKEN_TYPE_UNUSED       = 5,
    TOKEN_TYPE_BYTE         = 6
};

FILE* open_file_utf8(const std::string& path) {
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        FILE* f = _wfopen(wpath.c_str(), L"rb");
        if (f != nullptr) {
            return f;
        }
    }
#endif
    return std::fopen(path.c_str(), "rb");
}

class GgufFileReader {
public:
    explicit GgufFileReader(FILE* f) : f_(f) {}

    template <typename T>
    bool read_pod(T& out) {
        return std::fread(&out, sizeof(T), 1, f_) == 1;
    }

    bool skip_bytes(uint64_t n) {
        if (n == 0ULL) {
            return true;
        }
#if defined(_WIN32)
        return _fseeki64(f_, static_cast<__int64>(n), SEEK_CUR) == 0;
#else
        return fseeko(f_, static_cast<off_t>(n), SEEK_CUR) == 0;
#endif
    }

    bool read_string(std::string& out) {
        uint64_t len = 0ULL;
        if (!read_pod(len)) {
            return false;
        }
        if (len > (64ULL * 1024ULL * 1024ULL)) {
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0ULL && std::fread(out.data(), 1, static_cast<size_t>(len), f_) != static_cast<size_t>(len)) {
            return false;
        }
        return true;
    }

    bool read_int_scalar(uint32_t vtype, int64_t& out) {
        switch (vtype) {
            case GGUF_TYPE_UINT8:  { uint8_t  v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_INT8:   { int8_t   v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_UINT16: { uint16_t v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_INT16:  { int16_t  v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_UINT32: { uint32_t v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_INT32:  { int32_t  v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_UINT64: { uint64_t v = 0; if (!read_pod(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GGUF_TYPE_INT64:  { int64_t  v = 0; if (!read_pod(v)) return false; out = v; return true; }
            default: return false;
        }
    }

    static size_t fixed_type_size(uint32_t vtype) noexcept {
        switch (vtype) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:    return 1U;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:   return 2U;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32: return 4U;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64: return 8U;
            default:                return 0U;
        }
    }

    bool skip_value(uint32_t vtype) {
        const size_t fsz = fixed_type_size(vtype);
        if (fsz > 0U) {
            return skip_bytes(fsz);
        }
        if (vtype == GGUF_TYPE_STRING) {
            uint64_t len = 0ULL;
            if (!read_pod(len)) {
                return false;
            }
            return skip_bytes(len);
        }
        if (vtype == GGUF_TYPE_ARRAY) {
            uint32_t elem_type = 0U;
            uint64_t count     = 0ULL;
            if (!read_pod(elem_type) || !read_pod(count)) {
                return false;
            }
            const size_t esz = fixed_type_size(elem_type);
            if (esz > 0U) {
                return skip_bytes(static_cast<uint64_t>(esz) * count);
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

private:
    FILE* f_ = nullptr;
};

// Ma hoa 1 Unicode codepoint -> chuoi UTF-8
std::string encode_utf8_cp(uint32_t cp) {
    std::string out;
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

// Giai ma 1 UTF-8 codepoint tai vi tri pos; tra ve so byte da doc (toi thieu 1)
size_t decode_utf8_cp(const std::string& s, size_t pos, uint32_t& out_cp) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80U) {
        out_cp = b0;
        return 1U;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1U < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1U]);
        if ((b1 & 0xC0U) == 0x80U) {
            out_cp = ((static_cast<uint32_t>(b0 & 0x1FU)) << 6) | static_cast<uint32_t>(b1 & 0x3FU);
            return 2U;
        }
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 2U < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1U]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            out_cp = ((static_cast<uint32_t>(b0 & 0x0FU)) << 12)
                   | ((static_cast<uint32_t>(b1 & 0x3FU)) << 6)
                   | static_cast<uint32_t>(b2 & 0x3FU);
            return 3U;
        }
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 3U < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1U]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2U]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            out_cp = ((static_cast<uint32_t>(b0 & 0x07U)) << 18)
                   | ((static_cast<uint32_t>(b1 & 0x3FU)) << 12)
                   | ((static_cast<uint32_t>(b2 & 0x3FU)) << 6)
                   | static_cast<uint32_t>(b3 & 0x3FU);
            return 4U;
        }
    }
    out_cp = 0xFFFFFFFFU; // Invalid UTF-8 raw byte
    return 1U;
}

inline bool is_cp_newline(uint32_t cp) noexcept {
    return cp == '\n' || cp == '\r';
}

inline bool is_cp_whitespace(uint32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'
        || cp == 0x00A0U || cp == 0x2000U || (cp >= 0x2001U && cp <= 0x200AU) || cp == 0x3000U;
}

inline bool is_cp_digit(uint32_t cp) noexcept {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10U && cp <= 0xFF19U);
}

inline bool is_cp_cjk(uint32_t cp) noexcept {
    return (cp >= 0x4E00U && cp <= 0x9FFFU)   // CJK Unified Ideographs
        || (cp >= 0x3400U && cp <= 0x4DBFU)   // CJK Extension A
        || (cp >= 0x3040U && cp <= 0x309FU)   // Hiragana
        || (cp >= 0x30A0U && cp <= 0x30FFU)   // Katakana
        || (cp >= 0xAC00U && cp <= 0xD7AFU);  // Hangul
}

// Bao phu day du ASCII, Latin-1, Latin Extended-A/B, Latin Extended Additional (Tieng Viet),
// Combining Diacritical Marks, Cyrillic, Greek, Arabic, Thai, v.v.
inline bool is_cp_letter_or_mark(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return true;
    }
    if (cp >= 0x00C0U && cp <= 0x00FFU && cp != 0x00D7U && cp != 0x00F7U) {
        return true; // Latin-1 Supplement letters
    }
    if (cp >= 0x0100U && cp <= 0x024FU) {
        return true; // Latin Extended-A & B (ă, đ, ơ, ư, ...)
    }
    if (cp >= 0x0300U && cp <= 0x036FU) {
        return true; // Combining Diacritical Marks (NFD Vietnamese)
    }
    if (cp >= 0x1E00U && cp <= 0x1EFFU) {
        return true; // Latin Extended Additional (toan bo nguyen am co dau Tieng Viet)
    }
    if ((cp >= 0x0370U && cp <= 0x052FU) || (cp >= 0x0600U && cp <= 0x06FFU) || (cp >= 0x0E00U && cp <= 0x0E7FU)) {
        return true; // Greek, Cyrillic, Arabic, Thai
    }
    return false;
}

struct CpSpan {
    size_t   byte_off = 0U;
    size_t   byte_len = 0U;
    uint32_t cp       = 0U;
};

// Kiem tra hau to rut gon tieng Anh ('s, 't, 're, 've, 'm, 'll, 'd)
size_t match_english_contraction(const std::vector<CpSpan>& cps, size_t idx) noexcept {
    if (idx + 1U >= cps.size() || cps[idx].cp != '\'') {
        return 0U;
    }
    auto lower_ascii = [](uint32_t c) -> uint32_t {
        return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
    };
    const uint32_t c1 = lower_ascii(cps[idx + 1U].cp);
    if (idx + 2U < cps.size()) {
        const uint32_t c2 = lower_ascii(cps[idx + 2U].cp);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3U;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2U;
    }
    return 0U;
}

// Pre-tokenizer tuong thich DeepSeek-V3 (xu ly chuan Tieng Viet, Anh, CJK, so 1..3 chu so, code)
void pretokenize_deepseek_v3(const std::string& text, std::vector<std::string>& out_chunks) {
    if (text.empty()) {
        return;
    }
    std::vector<CpSpan> cps;
    cps.reserve(text.size());
    size_t pos = 0U;
    while (pos < text.size()) {
        uint32_t cp = 0U;
        const size_t len = decode_utf8_cp(text, pos, cp);
        cps.push_back(CpSpan{pos, len, cp});
        pos += len;
    }

    auto emit = [&](size_t first_idx, size_t end_idx) {
        if (first_idx >= end_idx) {
            return;
        }
        const size_t b0 = cps[first_idx].byte_off;
        const size_t b1 = cps[end_idx - 1U].byte_off + cps[end_idx - 1U].byte_len;
        out_chunks.emplace_back(text.data() + b0, b1 - b0);
    };

    const size_t n = cps.size();
    size_t i = 0U;
    while (i < n) {
        const uint32_t cp = cps[i].cp;

        // 1. Contraction tieng Anh: 's, 't, 're, 've, 'm, 'll, 'd
        if (const size_t clen = match_english_contraction(cps, i); clen > 0U) {
            emit(i, i + clen);
            i += clen;
            continue;
        }

        // 2. Nhom so 1..3 chu so: \p{N}{1,3}
        if (is_cp_digit(cp)) {
            size_t j = i + 1U;
            while (j < n && (j - i) < 3U && is_cp_digit(cps[j].cp)) {
                ++j;
            }
            emit(i, j);
            i = j;
            continue;
        }

        // 3. Nhom CJK / Kana / Hangul
        if (is_cp_cjk(cp)) {
            size_t j = i + 1U;
            while (j < n && is_cp_cjk(cps[j].cp)) {
                ++j;
            }
            emit(i, j);
            i = j;
            continue;
        }

        // 4. Chuoi chu cai (hoac 1 ky tu tien to khong phai newline/chu/so + chuoi chu cai):
        //    [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_cp_letter_or_mark(cp)) {
            size_t j = i + 1U;
            while (j < n && is_cp_letter_or_mark(cps[j].cp)) {
                ++j;
            }
            emit(i, j);
            i = j;
            continue;
        }

        if (!is_cp_newline(cp) && !is_cp_cjk(cp) && (i + 1U < n) && is_cp_letter_or_mark(cps[i + 1U].cp)) {
            // Khong gom dau cach don vao neu sau do la contraction
            size_t j = i + 2U;
            while (j < n && is_cp_letter_or_mark(cps[j].cp)) {
                ++j;
            }
            emit(i, j);
            i = j;
            continue;
        }

        // 5. Khoang trang va xuong dong: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_whitespace(cp)) {
            // Neu la 1 dau cach don theo sau boi dau cau -> gom ?[^\s\p{L}\p{N}]+[\r\n]*
            if (cp == ' ' && (i + 1U < n) && !is_cp_whitespace(cps[i + 1U].cp)
                && !is_cp_letter_or_mark(cps[i + 1U].cp) && !is_cp_digit(cps[i + 1U].cp)
                && !is_cp_cjk(cps[i + 1U].cp)) {
                size_t j = i + 2U;
                while (j < n && !is_cp_whitespace(cps[j].cp) && !is_cp_letter_or_mark(cps[j].cp)
                       && !is_cp_digit(cps[j].cp) && !is_cp_cjk(cps[j].cp)) {
                    ++j;
                }
                while (j < n && is_cp_newline(cps[j].cp)) {
                    ++j;
                }
                emit(i, j);
                i = j;
                continue;
            }

            // Gom chuoi khoang trang + newline neu co newline
            size_t j = i;
            bool saw_nl = false;
            size_t last_nl_end = i;
            while (j < n && is_cp_whitespace(cps[j].cp)) {
                if (is_cp_newline(cps[j].cp)) {
                    saw_nl = true;
                    last_nl_end = j + 1U;
                } else if (saw_nl) {
                    break;
                }
                ++j;
            }
            if (saw_nl) {
                emit(i, last_nl_end);
                i = last_nl_end;
                continue;
            }

            // Chi co khoang trang ngang: neu >= 2 ky tu va sau do la non-whitespace,
            // de lai 1 ky tu cuoi de gan vao tu/dau cau tiep theo (\s+(?!\S))
            if ((j - i) > 1U && j < n && !is_cp_whitespace(cps[j].cp)) {
                emit(i, j - 1U);
                i = j - 1U;
            } else {
                emit(i, j);
                i = j;
            }
            continue;
        }

        // 6. Dau cau / ky hieu con lai: [^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t j = i + 1U;
            while (j < n && !is_cp_whitespace(cps[j].cp) && !is_cp_letter_or_mark(cps[j].cp)
                   && !is_cp_digit(cps[j].cp) && !is_cp_cjk(cps[j].cp)) {
                ++j;
            }
            while (j < n && is_cp_newline(cps[j].cp)) {
                ++j;
            }
            emit(i, j);
            i = j;
        }
    }
}

bool parse_byte_token_hex(const std::string& tok, uint8_t& out_byte) noexcept {
    if (tok.size() != 6U || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return false;
    }
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    const int hi = hex_val(tok[3]);
    const int lo = hex_val(tok[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

} // namespace

// ============================================================================
// Utf8StreamDecoder
// ============================================================================

std::string Utf8StreamDecoder::push_bytes(const std::string& raw_bytes) {
    if (raw_bytes.empty()) {
        return {};
    }
    pending_.append(raw_bytes);

    size_t valid_end = 0U;
    const size_t n = pending_.size();
    while (valid_end < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[valid_end]);
        size_t need = 1U;
        if (b0 < 0x80U) {
            need = 1U;
        } else if ((b0 & 0xE0U) == 0xC0U) {
            need = 2U;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            need = 3U;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            need = 4U;
        } else {
            // Byte continuation lac loai -> cho qua 1 byte de khong treo luong
            valid_end += 1U;
            continue;
        }

        if (valid_end + need > n) {
            break; // Cho them byte o token tiep theo
        }
        bool ok = true;
        for (size_t k = 1U; k < need; ++k) {
            if ((static_cast<uint8_t>(pending_[valid_end + k]) & 0xC0U) != 0x80U) {
                ok = false;
                break;
            }
        }
        valid_end += ok ? need : 1U;
    }

    if (valid_end == 0U) {
        return {};
    }
    std::string out = pending_.substr(0U, valid_end);
    pending_.erase(0U, valid_end);
    return out;
}

std::string Utf8StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

// ============================================================================
// DeepSeekTokenizer::Impl
// ============================================================================

struct DeepSeekTokenizer::Impl {
    struct TrieNode {
        std::unordered_map<uint8_t, int32_t> children;
        int32_t token_id = -1;
    };

    bool loaded = false;

    std::vector<std::string> tokens;
    std::vector<int32_t>     token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks; // "left\x01right" -> rank

    // GPT-2 Byte-Level BPE tables
    std::array<std::string, 256>        byte_to_bpe_utf8{};
    std::unordered_map<uint32_t, uint8_t> bpe_cp_to_byte;

    // Special token longest-match Trie
    std::vector<TrieNode>      special_trie;
    std::array<bool, 256>      special_first_byte{};
    std::unordered_set<int32_t> special_ids;
    std::unordered_set<int32_t> stop_ids;

    int32_t bos_id         = -1;
    int32_t eos_id         = -1;
    int32_t pad_id         = -1;
    int32_t begin_sent_id  = -1;
    int32_t end_sent_id    = -1;
    int32_t user_id        = -1;
    int32_t assistant_id   = -1;

    std::string bos_str       = kDsBosTag;
    std::string eos_str       = kDsEosTag;
    std::string user_str      = kDsUserTag;
    std::string assistant_str = kDsAssistantTag;

    void init_gpt2_byte_tables() {
        bpe_cp_to_byte.clear();
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t extra = 256U;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra++;
            byte_to_bpe_utf8[static_cast<size_t>(b)] = encode_utf8_cp(cp);
            bpe_cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }

    void add_special_to_trie(const std::string& s, int32_t id) {
        if (s.empty() || id < 0) {
            return;
        }
        if (special_trie.empty()) {
            special_trie.emplace_back();
        }
        special_first_byte[static_cast<uint8_t>(s[0])] = true;
        int32_t node = 0;
        for (unsigned char ch : s) {
            auto it = special_trie[static_cast<size_t>(node)].children.find(ch);
            if (it == special_trie[static_cast<size_t>(node)].children.end()) {
                const int32_t next_node = static_cast<int32_t>(special_trie.size());
                special_trie[static_cast<size_t>(node)].children.emplace(ch, next_node);
                special_trie.emplace_back();
                node = next_node;
            } else {
                node = it->second;
            }
        }
        special_trie[static_cast<size_t>(node)].token_id = id;
    }

    // Tra ve (matched_len, token_id); matched_len == 0 neu khong khop
    std::pair<size_t, int32_t> match_special_at(const std::string& text, size_t pos) const noexcept {
        if (special_trie.empty() || pos >= text.size()) {
            return {0U, -1};
        }
        const uint8_t b0 = static_cast<uint8_t>(text[pos]);
        if (!special_first_byte[b0]) {
            return {0U, -1};
        }
        int32_t node = 0;
        size_t best_len = 0U;
        int32_t best_id = -1;
        for (size_t i = pos; i < text.size(); ++i) {
            const uint8_t c = static_cast<uint8_t>(text[i]);
            const auto& children = special_trie[static_cast<size_t>(node)].children;
            auto it = children.find(c);
            if (it == children.end()) {
                break;
            }
            node = it->second;
            const int32_t tid = special_trie[static_cast<size_t>(node)].token_id;
            if (tid >= 0) {
                best_len = (i - pos) + 1U;
                best_id  = tid;
            }
        }
        return {best_len, best_id};
    }

    int32_t lookup_id(const std::string& s) const noexcept {
        auto it = token_to_id.find(s);
        return (it != token_to_id.end()) ? it->second : -1;
    }

    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<int32_t>& out_ids) const {
        if (raw_chunk.empty()) {
            return;
        }

        // Fast-path: toan bo chunk sau khi chuyen sang BPE unicode da la 1 token duy nhat
        std::string full_bpe;
        full_bpe.reserve(raw_chunk.size() * 2U);
        for (unsigned char b : raw_chunk) {
            full_bpe.append(byte_to_bpe_utf8[b]);
        }
        if (raw_chunk.size() == 1U) {
            const int32_t tid = lookup_id(full_bpe);
            if (tid >= 0) {
                out_ids.push_back(tid);
                return;
            }
        }

        struct Node {
            std::string sym;
            int32_t     prev    = -1;
            int32_t     next    = -1;
            uint32_t    version = 0U;
            bool        alive   = true;
        };

        std::vector<Node> nodes;
        nodes.reserve(raw_chunk.size());
        for (size_t i = 0U; i < raw_chunk.size(); ++i) {
            Node nd;
            nd.sym  = byte_to_bpe_utf8[static_cast<uint8_t>(raw_chunk[i])];
            nd.prev = (i > 0U) ? static_cast<int32_t>(i - 1U) : -1;
            nd.next = (i + 1U < raw_chunk.size()) ? static_cast<int32_t>(i + 1U) : -1;
            nodes.push_back(std::move(nd));
        }

        struct MergeCand {
            int32_t  rank;
            int32_t  left;
            int32_t  right;
            uint32_t ver_l;
            uint32_t ver_r;

            bool operator>(const MergeCand& o) const noexcept {
                if (rank != o.rank) {
                    return rank > o.rank;
                }
                return left > o.left;
            }
        };

        std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
        std::string key_buf;
        key_buf.reserve(64U);

        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) {
                return;
            }
            const Node& nl = nodes[static_cast<size_t>(l)];
            const Node& nr = nodes[static_cast<size_t>(r)];
            if (!nl.alive || !nr.alive) {
                return;
            }
            key_buf.clear();
            key_buf.append(nl.sym);
            key_buf.push_back('\x01');
            key_buf.append(nr.sym);
            auto it = merge_ranks.find(key_buf);
            if (it != merge_ranks.end()) {
                pq.push(MergeCand{it->second, l, r, nl.version, nr.version});
            }
        };

        for (int32_t i = 0; i + 1 < static_cast<int32_t>(nodes.size()); ++i) {
            try_push(i, i + 1);
        }

        while (!pq.empty()) {
            const MergeCand c = pq.top();
            pq.pop();

            Node& nl = nodes[static_cast<size_t>(c.left)];
            Node& nr = nodes[static_cast<size_t>(c.right)];
            if (!nl.alive || !nr.alive || nl.version != c.ver_l || nr.version != c.ver_r || nl.next != c.right) {
                continue;
            }

            nl.sym.append(nr.sym);
            nl.version += 1U;
            nl.next = nr.next;
            if (nr.next >= 0) {
                nodes[static_cast<size_t>(nr.next)].prev = c.left;
            }
            nr.alive = false;

            try_push(nl.prev, c.left);
            try_push(c.left, nl.next);
        }

        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const Node& nd = nodes[static_cast<size_t>(cur)];
            if (!nd.alive) {
                continue;
            }
            const int32_t tid = lookup_id(nd.sym);
            if (tid >= 0) {
                out_ids.push_back(tid);
                continue;
            }
            // Fallback tung byte neu khong tim thay symbol gop
            size_t p = 0U;
            while (p < nd.sym.size()) {
                uint32_t cp = 0U;
                const size_t clen = decode_utf8_cp(nd.sym, p, cp);
                const std::string single_sym = nd.sym.substr(p, clen);
                const int32_t btid = lookup_id(single_sym);
                if (btid >= 0) {
                    out_ids.push_back(btid);
                } else {
                    auto it_b = bpe_cp_to_byte.find(cp);
                    if (it_b != bpe_cp_to_byte.end()) {
                        char hex_tok[8];
                        std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<unsigned>(it_b->second));
                        const int32_t htid = lookup_id(hex_tok);
                        if (htid >= 0) {
                            out_ids.push_back(htid);
                        }
                    }
                }
                p += clen;
            }
        }
    }
};

// ============================================================================
// DeepSeekTokenizer public methods
// ============================================================================

DeepSeekTokenizer::DeepSeekTokenizer() : impl_(std::make_unique<Impl>()) {}
DeepSeekTokenizer::~DeepSeekTokenizer() = default;
DeepSeekTokenizer::DeepSeekTokenizer(DeepSeekTokenizer&&) noexcept = default;
DeepSeekTokenizer& DeepSeekTokenizer::operator=(DeepSeekTokenizer&&) noexcept = default;

bool DeepSeekTokenizer::load_from_gguf(const std::string& model_path, std::string& out_error) {
    out_error.clear();
    impl_ = std::make_unique<Impl>();
    impl_->init_gpt2_byte_tables();

    std::vector<std::string> shard_paths;
    if (!DeepSeekGgufLoader::discover_shards(model_path, shard_paths, out_error) || shard_paths.empty()) {
        if (out_error.empty()) {
            out_error = "Khong tim thay file GGUF shard 0 tu duong dan: " + model_path;
        }
        return false;
    }

    const std::string& shard0 = shard_paths[0];
    FILE* f = open_file_utf8(shard0);
    if (f == nullptr) {
        out_error = "Khong the mo GGUF Shard 0 de doc Tokenizer: " + shard0;
        return false;
    }

    // Bo dem doc 1 MiB giup doc 129,280 tokens + merges trong < 80 ms
    std::vector<char> io_buf(1024U * 1024U);
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    GgufFileReader reader(f);
    uint32_t magic        = 0U;
    uint32_t version      = 0U;
    uint64_t tensor_count = 0ULL;
    uint64_t kv_count     = 0ULL;

    if (!reader.read_pod(magic) || magic != kGgufMagic) {
        std::fclose(f);
        out_error = "Magic GGUF khong hop le trong file: " + shard0;
        return false;
    }
    if (!reader.read_pod(version) || (version != 2U && version != 3U)) {
        std::fclose(f);
        out_error = "Phien ban GGUF khong duoc ho tro: " + std::to_string(version);
        return false;
    }
    if (!reader.read_pod(tensor_count) || !reader.read_pod(kv_count)) {
        std::fclose(f);
        out_error = "Loi doc header GGUF (tensor_count / kv_count).";
        return false;
    }

    std::vector<std::string> raw_merges;
    bool got_tokens = false;
    bool got_merges = false;
    bool got_types  = false;

    std::string key;
    for (uint64_t i = 0ULL; i < kv_count; ++i) {
        uint32_t vtype = 0U;
        if (!reader.read_string(key) || !reader.read_pod(vtype)) {
            std::fclose(f);
            out_error = "Loi doc cap KV metadata thu " + std::to_string(i) + " trong GGUF.";
            return false;
        }

        if (key == "tokenizer.ggml.tokens" && vtype == GGUF_TYPE_ARRAY) {
            uint32_t elem_type = 0U;
            uint64_t count     = 0ULL;
            if (!reader.read_pod(elem_type) || !reader.read_pod(count) || elem_type != GGUF_TYPE_STRING) {
                std::fclose(f);
                out_error = "tokenizer.ggml.tokens khong phai mang STRING.";
                return false;
            }
            impl_->tokens.resize(static_cast<size_t>(count));
            for (uint64_t k = 0ULL; k < count; ++k) {
                if (!reader.read_string(impl_->tokens[static_cast<size_t>(k)])) {
                    std::fclose(f);
                    out_error = "Loi doc token thu " + std::to_string(k);
                    return false;
                }
            }
            got_tokens = true;
        } else if (key == "tokenizer.ggml.merges" && vtype == GGUF_TYPE_ARRAY) {
            uint32_t elem_type = 0U;
            uint64_t count     = 0ULL;
            if (!reader.read_pod(elem_type) || !reader.read_pod(count) || elem_type != GGUF_TYPE_STRING) {
                std::fclose(f);
                out_error = "tokenizer.ggml.merges khong phai mang STRING.";
                return false;
            }
            raw_merges.resize(static_cast<size_t>(count));
            for (uint64_t k = 0ULL; k < count; ++k) {
                if (!reader.read_string(raw_merges[static_cast<size_t>(k)])) {
                    std::fclose(f);
                    out_error = "Loi doc merge rule thu " + std::to_string(k);
                    return false;
                }
            }
            got_merges = true;
        } else if (key == "tokenizer.ggml.token_type" && vtype == GGUF_TYPE_ARRAY) {
            uint32_t elem_type = 0U;
            uint64_t count     = 0ULL;
            if (!reader.read_pod(elem_type) || !reader.read_pod(count)) {
                std::fclose(f);
                out_error = "Loi doc header tokenizer.ggml.token_type.";
                return false;
            }
            impl_->token_types.resize(static_cast<size_t>(count), TOKEN_TYPE_NORMAL);
            for (uint64_t k = 0ULL; k < count; ++k) {
                int64_t tv = TOKEN_TYPE_NORMAL;
                if (!reader.read_int_scalar(elem_type, tv)) {
                    std::fclose(f);
                    out_error = "Loi doc phan tu tokenizer.ggml.token_type.";
                    return false;
                }
                impl_->token_types[static_cast<size_t>(k)] = static_cast<int32_t>(tv);
            }
            got_types = true;
        } else if (key == "tokenizer.ggml.bos_token_id") {
            int64_t v = -1;
            if (!reader.read_int_scalar(vtype, v)) {
                std::fclose(f);
                out_error = "Loi doc tokenizer.ggml.bos_token_id.";
                return false;
            }
            impl_->bos_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            int64_t v = -1;
            if (!reader.read_int_scalar(vtype, v)) {
                std::fclose(f);
                out_error = "Loi doc tokenizer.ggml.eos_token_id.";
                return false;
            }
            impl_->eos_id = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            int64_t v = -1;
            if (!reader.read_int_scalar(vtype, v)) {
                std::fclose(f);
                out_error = "Loi doc tokenizer.ggml.padding_token_id.";
                return false;
            }
            impl_->pad_id = static_cast<int32_t>(v);
        } else {
            if (!reader.skip_value(vtype)) {
                std::fclose(f);
                out_error = "Loi bo qua metadata GGUF key: " + key;
                return false;
            }
        }
    }

    std::fclose(f);

    if (!got_tokens || impl_->tokens.empty()) {
        out_error = "Khong tim thay tokenizer.ggml.tokens trong GGUF Shard 0: " + shard0;
        return false;
    }

    const size_t vocab_n = impl_->tokens.size();
    if (!got_types || impl_->token_types.size() != vocab_n) {
        impl_->token_types.assign(vocab_n, TOKEN_TYPE_NORMAL);
    }

    // Xay dung bang tra cuu token -> id
    impl_->token_to_id.reserve(vocab_n * 2U);
    for (size_t id = 0U; id < vocab_n; ++id) {
        impl_->token_to_id.emplace(impl_->tokens[id], static_cast<int32_t>(id));
    }

    // Xay dung bang xep hang BPE merges ("left\x01right" -> rank)
    if (got_merges && !raw_merges.empty()) {
        impl_->merge_ranks.reserve(raw_merges.size() * 2U);
        for (size_t r = 0U; r < raw_merges.size(); ++r) {
            const std::string& line = raw_merges[r];
            const size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0U || sp + 1U >= line.size()) {
                continue;
            }
            std::string key_pair;
            key_pair.reserve(line.size());
            key_pair.append(line.data(), sp);
            key_pair.push_back('\x01');
            key_pair.append(line.data() + sp + 1U, line.size() - sp - 1U);
            impl_->merge_ranks.emplace(std::move(key_pair), static_cast<int32_t>(r));
        }
    }

    // Tra ID dong cho cac the dac biet DeepSeek-V3-0324
    impl_->begin_sent_id = impl_->lookup_id(kDsBosTag);
    impl_->end_sent_id   = impl_->lookup_id(kDsEosTag);
    impl_->user_id       = impl_->lookup_id(kDsUserTag);
    impl_->assistant_id  = impl_->lookup_id(kDsAssistantTag);

    if (impl_->bos_id < 0) {
        impl_->bos_id = impl_->begin_sent_id;
    }
    if (impl_->eos_id < 0) {
        impl_->eos_id = impl_->end_sent_id;
    }
    if (impl_->bos_id >= 0 && static_cast<size_t>(impl_->bos_id) < vocab_n) {
        impl_->bos_str = impl_->tokens[static_cast<size_t>(impl_->bos_id)];
    }
    if (impl_->eos_id >= 0 && static_cast<size_t>(impl_->eos_id) < vocab_n) {
        impl_->eos_str = impl_->tokens[static_cast<size_t>(impl_->eos_id)];
    }
    if (impl_->user_id >= 0 && static_cast<size_t>(impl_->user_id) < vocab_n) {
        impl_->user_str = impl_->tokens[static_cast<size_t>(impl_->user_id)];
    }
    if (impl_->assistant_id >= 0 && static_cast<size_t>(impl_->assistant_id) < vocab_n) {
        impl_->assistant_str = impl_->tokens[static_cast<size_t>(impl_->assistant_id)];
    }

    // Dang ky Special Tokens vao Trie (CONTROL + USER_DEFINED + cac the DeepSeek-V3 cot loi)
    impl_->special_trie.clear();
    impl_->special_trie.emplace_back();
    impl_->special_first_byte.fill(false);

    auto register_special = [&](int32_t id) {
        if (id < 0 || static_cast<size_t>(id) >= vocab_n) {
            return;
        }
        impl_->special_ids.insert(id);
        impl_->add_special_to_trie(impl_->tokens[static_cast<size_t>(id)], id);
    };

    for (size_t id = 0U; id < vocab_n; ++id) {
        const int32_t tt = impl_->token_types[id];
        if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) {
            register_special(static_cast<int32_t>(id));
        }
    }

    register_special(impl_->bos_id);
    register_special(impl_->eos_id);
    register_special(impl_->begin_sent_id);
    register_special(impl_->end_sent_id);
    register_special(impl_->user_id);
    register_special(impl_->assistant_id);
    register_special(impl_->lookup_id(kDsThinkOpen));
    register_special(impl_->lookup_id(kDsThinkClose));

    // Tap stop tokens (dung sinh khi gap EOS / end_of_sentence)
    if (impl_->eos_id >= 0) {
        impl_->stop_ids.insert(impl_->eos_id);
    }
    if (impl_->end_sent_id >= 0) {
        impl_->stop_ids.insert(impl_->end_sent_id);
    }

    impl_->loaded = true;
    return true;
}

bool DeepSeekTokenizer::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

std::vector<int32_t> DeepSeekTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!is_loaded() || text.empty()) {
        return out;
    }

    auto encode_plain_segment = [&](size_t start, size_t len) {
        if (len == 0U) {
            return;
        }
        std::vector<std::string> chunks;
        pretokenize_deepseek_v3(text.substr(start, len), chunks);
        for (const std::string& chunk : chunks) {
            impl_->bpe_encode_chunk(chunk, out);
        }
    };

    if (!parse_special) {
        encode_plain_segment(0U, text.size());
        return out;
    }

    size_t seg_start = 0U;
    size_t pos       = 0U;
    while (pos < text.size()) {
        const auto [mlen, tid] = impl_->match_special_at(text, pos);
        if (mlen > 0U && tid >= 0) {
            if (pos > seg_start) {
                encode_plain_segment(seg_start, pos - seg_start);
            }
            out.push_back(tid);
            pos      += mlen;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (pos > seg_start) {
        encode_plain_segment(seg_start, pos - seg_start);
    }
    return out;
}

std::string DeepSeekTokenizer::decode_token_bytes(int32_t token_id, bool skip_special) const {
    if (!is_loaded() || token_id < 0 || static_cast<size_t>(token_id) >= impl_->tokens.size()) {
        return {};
    }
    if (skip_special && is_special_token(token_id)) {
        return {};
    }

    const std::string& tok = impl_->tokens[static_cast<size_t>(token_id)];
    const int32_t tt       = impl_->token_types[static_cast<size_t>(token_id)];

    if (tt == TOKEN_TYPE_BYTE) {
        uint8_t b = 0U;
        if (parse_byte_token_hex(tok, b)) {
            return std::string(1U, static_cast<char>(b));
        }
    }
    if (is_special_token(token_id)) {
        return tok;
    }

    std::string out;
    out.reserve(tok.size());
    size_t pos = 0U;
    while (pos < tok.size()) {
        uint32_t cp = 0U;
        const size_t clen = decode_utf8_cp(tok, pos, cp);
        auto it = impl_->bpe_cp_to_byte.find(cp);
        if (it != impl_->bpe_cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(tok.data() + pos, clen);
        }
        pos += clen;
    }
    return out;
}

std::string DeepSeekTokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    for (int32_t tid : token_ids) {
        out.append(decode_token_bytes(tid, skip_special));
    }
    return out;
}

std::string DeepSeekTokenizer::format_chat_prompt(
    const std::vector<ChatMessage>& messages,
    bool                            add_generation_prompt
) const {
    std::string out;
    out.append(bos_token_str());

    // Gop toan bo system prompt vao ngay sau <｜begin▁of▁sentence｜>
    bool has_system = false;
    for (const auto& msg : messages) {
        if (msg.role == "system" && !msg.content.empty()) {
            if (has_system) {
                out.push_back('\n');
            }
            out.append(msg.content);
            has_system = true;
        }
    }

    for (const auto& msg : messages) {
        if (msg.role == "user") {
            out.append(user_token_str());
            out.append(msg.content);
        } else if (msg.role == "assistant") {
            out.append(assistant_token_str());
            out.append(msg.content);
            out.append(eos_token_str());
        }
    }

    if (add_generation_prompt) {
        out.append(assistant_token_str());
    }
    return out;
}

std::string DeepSeekTokenizer::format_followup_turn(
    const std::string& user_prompt,
    bool               prepend_eos
) const {
    std::string out;
    if (prepend_eos) {
        out.append(eos_token_str());
    }
    out.append(user_token_str());
    out.append(user_prompt);
    out.append(assistant_token_str());
    return out;
}

uint32_t DeepSeekTokenizer::vocab_size() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->tokens.size()) : 0U;
}

int32_t DeepSeekTokenizer::bos_token_id() const noexcept {
    return impl_ ? impl_->bos_id : -1;
}

int32_t DeepSeekTokenizer::eos_token_id() const noexcept {
    return impl_ ? impl_->eos_id : -1;
}

int32_t DeepSeekTokenizer::pad_token_id() const noexcept {
    return impl_ ? impl_->pad_id : -1;
}

int32_t DeepSeekTokenizer::begin_of_sentence_id() const noexcept {
    return impl_ ? impl_->begin_sent_id : -1;
}

int32_t DeepSeekTokenizer::end_of_sentence_id() const noexcept {
    return impl_ ? impl_->end_sent_id : -1;
}

int32_t DeepSeekTokenizer::user_token_id() const noexcept {
    return impl_ ? impl_->user_id : -1;
}

int32_t DeepSeekTokenizer::assistant_token_id() const noexcept {
    return impl_ ? impl_->assistant_id : -1;
}

const std::string& DeepSeekTokenizer::bos_token_str() const noexcept {
    static const std::string kFallback = kDsBosTag;
    return impl_ ? impl_->bos_str : kFallback;
}

const std::string& DeepSeekTokenizer::eos_token_str() const noexcept {
    static const std::string kFallback = kDsEosTag;
    return impl_ ? impl_->eos_str : kFallback;
}

const std::string& DeepSeekTokenizer::user_token_str() const noexcept {
    static const std::string kFallback = kDsUserTag;
    return impl_ ? impl_->user_str : kFallback;
}

const std::string& DeepSeekTokenizer::assistant_token_str() const noexcept {
    static const std::string kFallback = kDsAssistantTag;
    return impl_ ? impl_->assistant_str : kFallback;
}

bool DeepSeekTokenizer::is_stop_token(int32_t token_id) const noexcept {
    return impl_ && impl_->stop_ids.find(token_id) != impl_->stop_ids.end();
}

bool DeepSeekTokenizer::is_special_token(int32_t token_id) const noexcept {
    return impl_ && impl_->special_ids.find(token_id) != impl_->special_ids.end();
}

int32_t DeepSeekTokenizer::token_to_id(const std::string& token_str) const noexcept {
    return impl_ ? impl_->lookup_id(token_str) : -1;
}

} // namespace vortex::deepseek
