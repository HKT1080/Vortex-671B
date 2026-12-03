#include "runtime/qwen3_draft_engine.hpp"
#include "runtime/qwen3_moe_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

// ============================================================================
// Self-Contained GGUF Byte-Level BPE Tokenizer cho ho Qwen3 (235B & 1.7B)
// ============================================================================

class Qwen3GgufTokenizer {
public:
    bool load_from_gguf(const std::string& model_or_dir_path, std::string& out_error) {
        clear();

        std::string gguf_file;
        if (!resolve_first_gguf(model_or_dir_path, gguf_file, out_error)) {
            return false;
        }

        std::ifstream f(gguf_file, std::ios::binary);
        if (!f) {
            out_error = "Khong mo duoc tep GGUF de doc tokenizer: " + gguf_file;
            return false;
        }

        char magic[4]{};
        if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            out_error = "Tep khong dung dinh dang GGUF: " + gguf_file;
            return false;
        }

        uint32_t version = 0U;
        uint64_t tensor_count = 0ULL;
        uint64_t kv_count = 0ULL;
        if (!read_pod(f, version) || (version != 2U && version != 3U) ||
            !read_pod(f, tensor_count) || !read_pod(f, kv_count)) {
            out_error = "Header GGUF khong hop le hoac khong ho tro version=" + std::to_string(version);
            return false;
        }

        bool got_tokens = false;
        for (uint64_t i = 0ULL; i < kv_count; ++i) {
            std::string key;
            uint32_t vtype = 0U;
            if (!read_gguf_string(f, key) || !read_pod(f, vtype)) {
                out_error = "Loi doc metadata KV tai muc " + std::to_string(i);
                return false;
            }

            if (key == "tokenizer.ggml.tokens" && vtype == kGgufTypeArray) {
                uint32_t etype = 0U;
                uint64_t count = 0ULL;
                if (!read_pod(f, etype) || etype != kGgufTypeString || !read_pod(f, count)) {
                    out_error = "tokenizer.ggml.tokens khong phai mang chuoi.";
                    return false;
                }
                id_to_token_.resize(static_cast<size_t>(count));
                token_to_id_.reserve(static_cast<size_t>(count) * 2ULL);
                for (uint64_t idx = 0ULL; idx < count; ++idx) {
                    if (!read_gguf_string(f, id_to_token_[static_cast<size_t>(idx)])) {
                        out_error = "Loi doc token thu " + std::to_string(idx);
                        return false;
                    }
                    token_to_id_.emplace(id_to_token_[static_cast<size_t>(idx)], static_cast<int32_t>(idx));
                }
                got_tokens = true;
            } else if (key == "tokenizer.ggml.merges" && vtype == kGgufTypeArray) {
                uint32_t etype = 0U;
                uint64_t count = 0ULL;
                if (!read_pod(f, etype) || etype != kGgufTypeString || !read_pod(f, count)) {
                    out_error = "tokenizer.ggml.merges khong phai mang chuoi.";
                    return false;
                }
                bpe_ranks_.reserve(static_cast<size_t>(count) * 2ULL);
                std::string merge_entry;
                for (uint64_t idx = 0ULL; idx < count; ++idx) {
                    if (!read_gguf_string(f, merge_entry)) {
                        out_error = "Loi doc merge thu " + std::to_string(idx);
                        return false;
                    }
                    bpe_ranks_.emplace(std::move(merge_entry), static_cast<uint32_t>(idx));
                }
            } else if (key == "tokenizer.ggml.token_type" && vtype == kGgufTypeArray) {
                uint32_t etype = 0U;
                uint64_t count = 0ULL;
                if (!read_pod(f, etype) || !read_pod(f, count)) {
                    out_error = "Loi doc tokenizer.ggml.token_type.";
                    return false;
                }
                token_types_.resize(static_cast<size_t>(count), 1);
                for (uint64_t idx = 0ULL; idx < count; ++idx) {
                    int32_t tt = 1;
                    if (etype == kGgufTypeInt32) {
                        if (!read_pod(f, tt)) return false;
                    } else if (etype == kGgufTypeUint32) {
                        uint32_t ut = 1U;
                        if (!read_pod(f, ut)) return false;
                        tt = static_cast<int32_t>(ut);
                    } else {
                        if (!skip_gguf_value(f, etype)) return false;
                    }
                    token_types_[static_cast<size_t>(idx)] = tt;
                }
            } else if (key == "tokenizer.ggml.eos_token_id") {
                if (!read_gguf_int_scalar(f, vtype, eos_id_)) {
                    out_error = "Loi doc tokenizer.ggml.eos_token_id.";
                    return false;
                }
            } else if (key == "tokenizer.ggml.bos_token_id") {
                if (!read_gguf_int_scalar(f, vtype, bos_id_)) {
                    out_error = "Loi doc tokenizer.ggml.bos_token_id.";
                    return false;
                }
            } else {
                if (!skip_gguf_value(f, vtype)) {
                    out_error = "Loi bo qua metadata KV: " + key;
                    return false;
                }
            }
        }

        if (!got_tokens || id_to_token_.empty()) {
            out_error = "Khong tim thay bang tu vung tokenizer.ggml.tokens trong GGUF.";
            return false;
        }

        init_byte_tables();
        init_special_tokens();
        return true;
    }

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3ULL + 8ULL);

        size_t pos = 0ULL;
        const size_t n = text.size();

        while (pos < n) {
            if (parse_special) {
                int32_t sp_id = -1;
                size_t  sp_len = 0ULL;
                if (match_special_at(text, pos, sp_id, sp_len)) {
                    out.push_back(sp_id);
                    pos += sp_len;
                    continue;
                }

                // Gom doan van ban thuong den special token tiep theo
                size_t seg_end = pos + 1ULL;
                while (seg_end < n) {
                    int32_t tmp_id = -1;
                    size_t  tmp_len = 0ULL;
                    if (match_special_at(text, seg_end, tmp_id, tmp_len)) {
                        break;
                    }
                    ++seg_end;
                }
                encode_ordinary(text.substr(pos, seg_end - pos), out);
                pos = seg_end;
            } else {
                encode_ordinary(text.substr(pos), out);
                break;
            }
        }
        return out;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
            return {};
        }
        const bool is_ctrl = (static_cast<size_t>(id) < token_types_.size())
                          && (token_types_[static_cast<size_t>(id)] == 3 || token_types_[static_cast<size_t>(id)] == 4);
        const std::string& raw = id_to_token_[static_cast<size_t>(id)];
        if (is_ctrl || is_known_special_id(id)) {
            return skip_special ? std::string{} : raw;
        }

        std::string bytes;
        bytes.reserve(raw.size());
        size_t i = 0ULL;
        while (i < raw.size()) {
            const size_t prev = i;
            uint32_t cp = 0U;
            if (!decode_utf8_cp(raw, i, cp)) {
                bytes.push_back(raw[prev]);
                i = prev + 1ULL;
                continue;
            }
            const auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                bytes.push_back(static_cast<char>(it->second));
            } else {
                bytes.append(raw, prev, i - prev);
            }
        }
        return bytes;
    }

    int32_t eos_id() const noexcept    { return eos_id_; }
    int32_t im_end_id() const noexcept { return im_end_id_; }
    int32_t eot_id() const noexcept    { return eot_id_; }
    size_t  vocab_size() const noexcept { return id_to_token_.size(); }

    bool is_stop_token(int32_t tok) const noexcept {
        return tok == eos_id_ || tok == im_end_id_ || tok == eot_id_;
    }

private:
    static constexpr uint32_t kGgufTypeUint8   = 0U;
    static constexpr uint32_t kGgufTypeInt8    = 1U;
    static constexpr uint32_t kGgufTypeUint16  = 2U;
    static constexpr uint32_t kGgufTypeInt16   = 3U;
    static constexpr uint32_t kGgufTypeUint32  = 4U;
    static constexpr uint32_t kGgufTypeInt32   = 5U;
    static constexpr uint32_t kGgufTypeFloat32 = 6U;
    static constexpr uint32_t kGgufTypeBool    = 7U;
    static constexpr uint32_t kGgufTypeString  = 8U;
    static constexpr uint32_t kGgufTypeArray   = 9U;
    static constexpr uint32_t kGgufTypeUint64  = 10U;
    static constexpr uint32_t kGgufTypeInt64   = 11U;
    static constexpr uint32_t kGgufTypeFloat64 = 12U;

    std::vector<std::string>                                      id_to_token_;
    std::vector<int32_t>                                          token_types_;
    std::unordered_map<std::string, int32_t>                      token_to_id_;
    std::unordered_map<std::string, uint32_t>                     bpe_ranks_;
    std::array<std::string, 256>                                  byte_to_utf8_{};
    std::unordered_map<uint32_t, uint8_t>                         unicode_to_byte_;
    std::array<std::vector<std::pair<std::string, int32_t>>, 256> special_by_first_byte_{};

    int32_t bos_id_    = 151643;
    int32_t eos_id_    = 151645;
    int32_t im_end_id_ = 151645;
    int32_t eot_id_    = 151643;

    void clear() noexcept {
        id_to_token_.clear();
        token_types_.clear();
        token_to_id_.clear();
        bpe_ranks_.clear();
        unicode_to_byte_.clear();
        for (auto& bucket : special_by_first_byte_) bucket.clear();
        bos_id_    = 151643;
        eos_id_    = 151645;
        im_end_id_ = 151645;
        eot_id_    = 151643;
    }

    static bool resolve_first_gguf(const std::string& path_str, std::string& out_file, std::string& out_error) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path p(path_str);
        if (fs::is_regular_file(p, ec)) {
            out_file = p.string();
            return true;
        }
        if (fs::is_directory(p, ec)) {
            std::vector<std::string> files;
            for (const auto& entry : fs::directory_iterator(p, ec)) {
                if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
                    files.push_back(entry.path().string());
                }
            }
            if (files.empty()) {
                out_error = "Khong tim thay tep .gguf nao trong thu muc: " + path_str;
                return false;
            }
            std::sort(files.begin(), files.end());
            out_file = files.front();
            return true;
        }
        out_error = "Duong dan GGUF khong ton tai: " + path_str;
        return false;
    }

    template <typename T>
    static bool read_pod(std::ifstream& f, T& val) {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&val), sizeof(T)));
    }

    static bool read_gguf_string(std::ifstream& f, std::string& s) {
        uint64_t len = 0ULL;
        if (!read_pod(f, len) || len > (1ULL << 28)) return false;
        s.resize(static_cast<size_t>(len));
        if (len > 0ULL && !f.read(s.data(), static_cast<std::streamsize>(len))) return false;
        return true;
    }

    static bool read_gguf_int_scalar(std::ifstream& f, uint32_t vtype, int32_t& out_val) {
        if (vtype == kGgufTypeInt32) return read_pod(f, out_val);
        if (vtype == kGgufTypeUint32) {
            uint32_t u = 0U;
            if (!read_pod(f, u)) return false;
            out_val = static_cast<int32_t>(u);
            return true;
        }
        if (vtype == kGgufTypeInt64) {
            int64_t v = 0LL;
            if (!read_pod(f, v)) return false;
            out_val = static_cast<int32_t>(v);
            return true;
        }
        if (vtype == kGgufTypeUint64) {
            uint64_t v = 0ULL;
            if (!read_pod(f, v)) return false;
            out_val = static_cast<int32_t>(v);
            return true;
        }
        return skip_gguf_value(f, vtype);
    }

    static bool skip_gguf_value(std::ifstream& f, uint32_t vtype) {
        switch (vtype) {
            case kGgufTypeUint8:
            case kGgufTypeInt8:
            case kGgufTypeBool:
                return static_cast<bool>(f.seekg(1, std::ios::cur));
            case kGgufTypeUint16:
            case kGgufTypeInt16:
                return static_cast<bool>(f.seekg(2, std::ios::cur));
            case kGgufTypeUint32:
            case kGgufTypeInt32:
            case kGgufTypeFloat32:
                return static_cast<bool>(f.seekg(4, std::ios::cur));
            case kGgufTypeUint64:
            case kGgufTypeInt64:
            case kGgufTypeFloat64:
                return static_cast<bool>(f.seekg(8, std::ios::cur));
            case kGgufTypeString: {
                uint64_t len = 0ULL;
                if (!read_pod(f, len)) return false;
                return static_cast<bool>(f.seekg(static_cast<std::streamoff>(len), std::ios::cur));
            }
            case kGgufTypeArray: {
                uint32_t etype = 0U;
                uint64_t count = 0ULL;
                if (!read_pod(f, etype) || !read_pod(f, count)) return false;
                if (etype == kGgufTypeUint8 || etype == kGgufTypeInt8 || etype == kGgufTypeBool) {
                    return static_cast<bool>(f.seekg(static_cast<std::streamoff>(count), std::ios::cur));
                }
                if (etype == kGgufTypeUint16 || etype == kGgufTypeInt16) {
                    return static_cast<bool>(f.seekg(static_cast<std::streamoff>(count * 2ULL), std::ios::cur));
                }
                if (etype == kGgufTypeUint32 || etype == kGgufTypeInt32 || etype == kGgufTypeFloat32) {
                    return static_cast<bool>(f.seekg(static_cast<std::streamoff>(count * 4ULL), std::ios::cur));
                }
                if (etype == kGgufTypeUint64 || etype == kGgufTypeInt64 || etype == kGgufTypeFloat64) {
                    return static_cast<bool>(f.seekg(static_cast<std::streamoff>(count * 8ULL), std::ios::cur));
                }
                for (uint64_t i = 0ULL; i < count; ++i) {
                    if (!skip_gguf_value(f, etype)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

    static std::string encode_utf8_cp(uint32_t cp) {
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

    static bool decode_utf8_cp(std::string_view s, size_t& pos, uint32_t& out_cp) noexcept {
        if (pos >= s.size()) return false;
        const uint8_t b0 = static_cast<uint8_t>(s[pos]);
        if (b0 < 0x80U) {
            out_cp = b0;
            pos += 1ULL;
            return true;
        }
        if ((b0 & 0xE0U) == 0xC0U && pos + 1ULL < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
            if ((b1 & 0xC0U) != 0x80U) return false;
            out_cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            pos += 2ULL;
            return true;
        }
        if ((b0 & 0xF0U) == 0xE0U && pos + 2ULL < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
            const uint8_t b2 = static_cast<uint8_t>(s[pos + 2ULL]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return false;
            out_cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            pos += 3ULL;
            return true;
        }
        if ((b0 & 0xF8U) == 0xF0U && pos + 3ULL < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1ULL]);
            const uint8_t b2 = static_cast<uint8_t>(s[pos + 2ULL]);
            const uint8_t b3 = static_cast<uint8_t>(s[pos + 3ULL]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) return false;
            out_cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            pos += 4ULL;
            return true;
        }
        return false;
    }

    void init_byte_tables() {
        bool is_direct[256]{};
        for (int b = 0x21; b <= 0x7E; ++b) is_direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

        uint32_t next_cp = 256U;
        unicode_to_byte_.reserve(512ULL);
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
            byte_to_utf8_[static_cast<size_t>(b)] = encode_utf8_cp(cp);
            unicode_to_byte_.emplace(cp, static_cast<uint8_t>(b));
        }
    }

    void register_special_token(const std::string& tok, int32_t id) {
        if (tok.empty()) return;
        auto& bucket = special_by_first_byte_[static_cast<uint8_t>(tok[0])];
        for (const auto& kv : bucket) {
            if (kv.first == tok) return;
        }
        bucket.emplace_back(tok, id);
    }

    void init_special_tokens() {
        if (const auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) {
            im_end_id_ = it->second;
        }
        if (const auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) {
            eot_id_ = it->second;
        }

        for (size_t id = 0ULL; id < id_to_token_.size(); ++id) {
            if (id < token_types_.size() && (token_types_[id] == 3 || token_types_[id] == 4)) {
                register_special_token(id_to_token_[id], static_cast<int32_t>(id));
            }
        }

        const char* kMustSpecial[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"
        };
        for (const char* sp : kMustSpecial) {
            const auto it = token_to_id_.find(sp);
            if (it != token_to_id_.end()) {
                register_special_token(it->first, it->second);
            }
        }

        for (auto& bucket : special_by_first_byte_) {
            std::sort(bucket.begin(), bucket.end(), [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
            });
        }
    }

    bool is_known_special_id(int32_t id) const noexcept {
        return id == eos_id_ || id == im_end_id_ || id == eot_id_ || id == bos_id_;
    }

    bool match_special_at(std::string_view text, size_t pos, int32_t& out_id, size_t& out_len) const noexcept {
        const auto& bucket = special_by_first_byte_[static_cast<uint8_t>(text[pos])];
        if (bucket.empty()) return false;
        for (const auto& [tok, id] : bucket) {
            if (pos + tok.size() <= text.size() && text.compare(pos, tok.size(), tok) == 0) {
                out_id  = id;
                out_len = tok.size();
                return true;
            }
        }
        return false;
    }

    static bool is_cp_space(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f'
            || cp == 0x00A0U || cp == 0x3000U;
    }

    static bool is_cp_digit(uint32_t cp) noexcept {
        return cp >= '0' && cp <= '9';
    }

    static bool is_cp_letter(uint32_t cp) noexcept {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80U) return false;
        if (is_cp_space(cp)) return false;
        if ((cp >= 0x2000U && cp <= 0x206FU) || (cp >= 0x3000U && cp <= 0x303FU) ||
            (cp >= 0xFF00U && cp <= 0xFF0FU) || (cp >= 0xFF1AU && cp <= 0xFF20U) ||
            (cp >= 0xFF3BU && cp <= 0xFF40U) || (cp >= 0xFF5BU && cp <= 0xFF65U)) {
            return false;
        }
        return cp >= 0x00C0U;
    }

    static size_t match_contraction(std::string_view text, size_t pos) noexcept {
        if (pos + 1ULL >= text.size() || text[pos] != '\'') return 0ULL;
        auto low = [](char c) noexcept -> char {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        };
        const char c1 = low(text[pos + 1ULL]);
        if (pos + 2ULL < text.size()) {
            const char c2 = low(text[pos + 2ULL]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return 3ULL;
            }
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2ULL;
        }
        return 0ULL;
    }

    static void pretokenize_qwen3(std::string_view text, std::vector<std::string_view>& out_chunks) {
        size_t pos = 0ULL;
        const size_t n = text.size();

        auto peek = [&](size_t p, uint32_t& cp, size_t& next_p) noexcept -> bool {
            next_p = p;
            if (!decode_utf8_cp(text, next_p, cp)) {
                if (p >= n) return false;
                cp = static_cast<uint8_t>(text[p]);
                next_p = p + 1ULL;
            }
            return true;
        };

        while (pos < n) {
            // 1. Contractions ('s|'t|'re|'ve|'m|'ll|'d)
            if (const size_t clen = match_contraction(text, pos); clen > 0ULL) {
                out_chunks.push_back(text.substr(pos, clen));
                pos += clen;
                continue;
            }

            uint32_t cp0 = 0U;
            size_t   p1  = pos;
            peek(pos, cp0, p1);

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_cp_letter(cp0)) {
                size_t cur = p1;
                while (cur < n) {
                    uint32_t c = 0U;
                    size_t   np = cur;
                    if (!peek(cur, c, np) || !is_cp_letter(c)) break;
                    cur = np;
                }
                out_chunks.push_back(text.substr(pos, cur - pos));
                pos = cur;
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_cp_digit(cp0) && p1 < n) {
                uint32_t cp1 = 0U;
                size_t   p2  = p1;
                if (peek(p1, cp1, p2) && is_cp_letter(cp1)) {
                    size_t cur = p2;
                    while (cur < n) {
                        uint32_t c = 0U;
                        size_t   np = cur;
                        if (!peek(cur, c, np) || !is_cp_letter(c)) break;
                        cur = np;
                    }
                    out_chunks.push_back(text.substr(pos, cur - pos));
                    pos = cur;
                    continue;
                }
            }

            // 3. \p{N} (single digit)
            if (is_cp_digit(cp0)) {
                out_chunks.push_back(text.substr(pos, p1 - pos));
                pos = p1;
                continue;
            }

            // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
            auto is_punct_sym = [&](uint32_t cp) noexcept {
                return !is_cp_space(cp) && !is_cp_letter(cp) && !is_cp_digit(cp);
            };
            size_t punct_start = pos;
            if (cp0 == ' ' && p1 < n) {
                uint32_t cp1 = 0U;
                size_t   p2  = p1;
                if (peek(p1, cp1, p2) && is_punct_sym(cp1)) {
                    punct_start = p1;
                }
            }
            if (punct_start != pos || is_punct_sym(cp0)) {
                size_t cur = punct_start;
                while (cur < n) {
                    uint32_t c = 0U;
                    size_t   np = cur;
                    if (!peek(cur, c, np) || !is_punct_sym(c)) break;
                    cur = np;
                }
                while (cur < n && (text[cur] == '\r' || text[cur] == '\n')) {
                    ++cur;
                }
                out_chunks.push_back(text.substr(pos, cur - pos));
                pos = cur;
                continue;
            }

            // 5/6/7. Whitespace & newlines
            size_t cur = pos;
            size_t last_nl_end = 0ULL;
            while (cur < n) {
                uint32_t c = 0U;
                size_t   np = cur;
                if (!peek(cur, c, np) || !is_cp_space(c)) break;
                cur = np;
                if (c == '\r' || c == '\n') last_nl_end = cur;
            }
            if (last_nl_end > pos) {
                out_chunks.push_back(text.substr(pos, last_nl_end - pos));
                pos = last_nl_end;
                continue;
            }
            if (cur < n && cur > pos + 1ULL) {
                // \s+(?!\S): de lai 1 khoang trang cuoi gan vao tu/dau cau tiep theo
                const size_t back = cur - 1ULL;
                out_chunks.push_back(text.substr(pos, back - pos));
                pos = back;
                continue;
            }
            out_chunks.push_back(text.substr(pos, cur - pos));
            pos = cur;
        }
    }

    void encode_ordinary(std::string_view segment, std::vector<int32_t>& out) const {
        if (segment.empty()) return;

        std::vector<std::string_view> chunks;
        chunks.reserve(segment.size() / 4ULL + 4ULL);
        pretokenize_qwen3(segment, chunks);

        std::vector<std::string> symbols;
        std::vector<std::string> merged;
        std::string pair_key;

        for (std::string_view chunk : chunks) {
            if (chunk.empty()) continue;

            symbols.clear();
            symbols.reserve(chunk.size());
            for (unsigned char b : chunk) {
                symbols.push_back(byte_to_utf8_[b]);
            }

            while (symbols.size() > 1ULL) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                size_t   best_idx  = std::numeric_limits<size_t>::max();

                for (size_t i = 0ULL; i + 1ULL < symbols.size(); ++i) {
                    pair_key.clear();
                    pair_key.append(symbols[i]);
                    pair_key.push_back(' ');
                    pair_key.append(symbols[i + 1ULL]);
                    const auto it = bpe_ranks_.find(pair_key);
                    if (it != bpe_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx  = i;
                    }
                }
                if (best_idx == std::numeric_limits<size_t>::max()) {
                    break;
                }

                const std::string first  = symbols[best_idx];
                const std::string second = symbols[best_idx + 1ULL];

                merged.clear();
                merged.reserve(symbols.size());
                size_t i = 0ULL;
                while (i < symbols.size()) {
                    if (i + 1ULL < symbols.size() && symbols[i] == first && symbols[i + 1ULL] == second) {
                        merged.push_back(first + second);
                        i += 2ULL;
                    } else {
                        merged.push_back(std::move(symbols[i]));
                        ++i;
                    }
                }
                symbols.swap(merged);
            }

            for (const auto& sym : symbols) {
                const auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    for (unsigned char b : sym) {
                        const auto bit = token_to_id_.find(byte_to_utf8_[b]);
                        if (bit != token_to_id_.end()) {
                            out.push_back(bit->second);
                        }
                    }
                }
            }
        }
    }
};

// Bo dem UTF-8 chong cat ngang ky tu da byte (tieng Viet / emoji) khi in streaming
class Utf8StreamPrinter {
public:
    void write(const std::string& bytes) {
        if (bytes.empty()) return;
        buf_.append(bytes);
        emit_complete();
    }

    void flush() {
        if (!buf_.empty()) {
            std::cout << buf_ << std::flush;
            buf_.clear();
        }
    }

private:
    std::string buf_;

    void emit_complete() {
        size_t i = 0ULL;
        const size_t n = buf_.size();
        while (i < n) {
            const uint8_t b = static_cast<uint8_t>(buf_[i]);
            size_t need = 1ULL;
            if ((b & 0x80U) == 0U) {
                need = 1ULL;
            } else if ((b & 0xE0U) == 0xC0U) {
                need = 2ULL;
            } else if ((b & 0xF0U) == 0xE0U) {
                need = 3ULL;
            } else if ((b & 0xF8U) == 0xF0U) {
                need = 4ULL;
            } else {
                // Byte continuation le -> in luon de tranh ket bo dem
                ++i;
                continue;
            }
            if (i + need > n) {
                break;
            }
            i += need;
        }
        if (i > 0ULL) {
            std::cout.write(buf_.data(), static_cast<std::streamsize>(i));
            std::cout.flush();
            buf_.erase(0ULL, i);
        }
    }
};

// Doc 1 dong UTF-8 chuan tu Console (dung ReadConsoleW UTF-16 + WideCharToMultiByte tren Windows
// de go tieng Viet co dau truc tiep khong bi loi font; tu dong fallback std::getline khi pipe/redirect)
bool read_console_line_utf8(std::string& out_line) {
    out_line.clear();
#ifdef _WIN32
    HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD console_mode = 0UL;
    if (h_in != nullptr && h_in != INVALID_HANDLE_VALUE && GetConsoleMode(h_in, &console_mode)) {
        std::wstring wline;
        wchar_t chunk[1024];
        constexpr DWORD kChunkCap = static_cast<DWORD>(sizeof(chunk) / sizeof(chunk[0]));
        while (true) {
            DWORD chars_read = 0UL;
            if (!ReadConsoleW(h_in, chunk, kChunkCap, &chars_read, nullptr)) {
                return false;
            }
            if (chars_read == 0UL) {
                if (wline.empty()) return false;
                break;
            }
            if (wline.empty() && chunk[0] == L'\x1A') {
                return false;
            }
            wline.append(chunk, static_cast<size_t>(chars_read));
            if (wline.back() == L'\n') {
                break;
            }
        }
        while (!wline.empty() && (wline.back() == L'\r' || wline.back() == L'\n')) {
            wline.pop_back();
        }
        if (wline.empty()) {
            return true;
        }
        const int utf8_len = WideCharToMultiByte(
            CP_UTF8, 0UL,
            wline.data(), static_cast<int>(wline.size()),
            nullptr, 0, nullptr, nullptr
        );
        if (utf8_len <= 0) {
            return true;
        }
        out_line.resize(static_cast<size_t>(utf8_len));
        WideCharToMultiByte(
            CP_UTF8, 0UL,
            wline.data(), static_cast<int>(wline.size()),
            out_line.data(), utf8_len, nullptr, nullptr
        );
        return true;
    }
#endif
    if (!std::getline(std::cin, out_line)) {
        return false;
    }
    if (!out_line.empty() && out_line.back() == '\r') {
        out_line.pop_back();
    }
    return true;
}

// ============================================================================
// Cau hinh CLI
// ============================================================================

struct ChatCliArgs {
    std::string model_path;
    std::string draft_path;
    std::string system_prompt = "You are a helpful assistant.";
    std::string single_prompt;

    uint32_t    max_seq_len      = 2048U;
    int         max_batch_tokens = 128;
    int         max_tokens       = 512;

    float       temperature      = 0.7f;
    float       top_p            = 0.8f;
    int32_t     top_k            = 20;
    float       repeat_penalty   = 1.05f;
    int32_t     repeat_last_n    = 64;
    uint64_t    seed             = 42ULL;

    bool        use_spec         = false;
    bool        draft_skip_think = true;  // Tu dong noi <think>\n\n</think>\n\n cho rieng Draft 1.7B
    float       accept_ratio     = 0.85f; // 1.0f = Lossless; < 1.0f = Top-3 Near-Optimal
    int         spec_draft_topk  = 4;     // Per-Token Adaptive Top-K cho nut nhap b >= 1 (0/8 = khong cat duoi)

    vortex::moe::CompactTreeParams tree_params{};

    ChatCliArgs() {
        // Cau hinh mac dinh toi uu khi bat --spec cho MoE 235B
        tree_params.max_nodes             = 8;
        tree_params.max_depth             = 8;
        tree_params.max_side_branches     = 0;
        tree_params.min_spine_prob        = 0.18f;
        tree_params.branch_prob_thresh    = 0.70f;
        tree_params.branch_min_child_prob = 0.15f;
        tree_params.ngram_max_append      = 4;
        tree_params.enable_ngram          = true;
    }
};

void print_usage(const char* prog) {
    std::cout
        << "Su dung: " << prog << " --model <duong_dan_235B_gguf_hoac_thu_muc> [tuy chon]\n"
        << "Tuy chon chinh:\n"
        << "  --model <path>             Duong dan file GGUF split hoac thu muc Qwen3-235B\n"
        << "  --spec                     Bat Speculative Decoding voi Qwen3-1.7B Draft\n"
        << "  --draft <path>             Duong dan file GGUF Qwen3-1.7B Draft (tu bat --spec)\n"
        << "  --prompt <text>            Chay 1 luot prompt roi thoat (bo qua de vao chat REPL)\n"
        << "  --system <text>            System prompt\n"
        << "  --max-seq <int>            runtime_max_seq_len (mac dinh: 2048)\n"
        << "  --max-batch <int>          max_batch_tokens (mac dinh: 128)\n"
        << "  --max-tokens <int>         So token sinh toi da moi luot (mac dinh: 512)\n"
        << "  --temp <float>             Temperature (<= 0 de Greedy; mac dinh: 0.7)\n"
        << "  --top-p <float>            Top-P (mac dinh: 0.8)\n"
        << "  --top-k <int>              Top-K (mac dinh: 20)\n"
        << "  --repeat-penalty <float>   Repeat penalty (mac dinh: 1.05)\n"
        << "  --seed <uint64>            RNG seed (mac dinh: 42)\n"
        << "Tuy chon Speculative MoE (--spec):\n"
        << "  --max-nodes <int>          So nut toi da moi cay (mac dinh: 8)\n"
        << "  --max-depth <int>          Do sau truc xuong song (mac dinh: 8)\n"
        << "  --max-side-branches <int>  So nhanh phu toi da (mac dinh: 0)\n"
        << "  --min-spine-prob <float>   Nguong xac suat dung keo dai spine (mac dinh: 0.18)\n"
        << "  --spec-draft-topk <int>    Per-Token Adaptive Top-K cho nut nhap b>=1 (mac dinh: 4)\n"
        << "  --accept-ratio <float>     Ty le chap nhan Top-3 (1.0 = Lossless; mac dinh: 0.85)\n"
        << "  --ngram-append <int>       So token noi them tu N-Gram (mac dinh: 4)\n"
        << "  --no-ngram                 Tat Persistent N-Gram Suffix Cache\n"
        << "  --no-draft-think-skip      Khong tu dong noi <think>\\n\\n</think>\\n\\n vao Draft\n";
}

bool parse_args(int argc, char** argv, ChatCliArgs& args, std::string& out_error) {
    auto need_val = [&](int& i, const char* opt) -> const char* {
        if (i + 1 >= argc) {
            out_error = std::string("Thieu gia tri cho tham so ") + opt;
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model" || arg == "-m") {
            const char* v = need_val(i, "--model");
            if (!v) return false;
            args.model_path = v;
        } else if (arg == "--draft" || arg == "-d") {
            const char* v = need_val(i, "--draft");
            if (!v) return false;
            args.draft_path = v;
            args.use_spec   = true;
        } else if (arg == "--spec") {
            args.use_spec = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                args.draft_path = argv[++i];
            }
        } else if (arg == "--prompt" || arg == "-p") {
            const char* v = need_val(i, "--prompt");
            if (!v) return false;
            args.single_prompt = v;
        } else if (arg == "--system" || arg == "-s") {
            const char* v = need_val(i, "--system");
            if (!v) return false;
            args.system_prompt = v;
        } else if (arg == "--max-seq") {
            const char* v = need_val(i, "--max-seq");
            if (!v) return false;
            args.max_seq_len = static_cast<uint32_t>(std::stoul(v));
        } else if (arg == "--max-batch") {
            const char* v = need_val(i, "--max-batch");
            if (!v) return false;
            args.max_batch_tokens = std::stoi(v);
        } else if (arg == "--max-tokens" || arg == "-n") {
            const char* v = need_val(i, "--max-tokens");
            if (!v) return false;
            args.max_tokens = std::stoi(v);
        } else if (arg == "--temp") {
            const char* v = need_val(i, "--temp");
            if (!v) return false;
            args.temperature = std::stof(v);
        } else if (arg == "--top-p") {
            const char* v = need_val(i, "--top-p");
            if (!v) return false;
            args.top_p = std::stof(v);
        } else if (arg == "--top-k") {
            const char* v = need_val(i, "--top-k");
            if (!v) return false;
            args.top_k = std::stoi(v);
        } else if (arg == "--repeat-penalty") {
            const char* v = need_val(i, "--repeat-penalty");
            if (!v) return false;
            args.repeat_penalty = std::stof(v);
        } else if (arg == "--seed") {
            const char* v = need_val(i, "--seed");
            if (!v) return false;
            args.seed = std::stoull(v);
        } else if (arg == "--max-nodes") {
            const char* v = need_val(i, "--max-nodes");
            if (!v) return false;
            args.tree_params.max_nodes = std::stoi(v);
        } else if (arg == "--max-depth") {
            const char* v = need_val(i, "--max-depth");
            if (!v) return false;
            args.tree_params.max_depth = std::stoi(v);
        } else if (arg == "--max-side-branches") {
            const char* v = need_val(i, "--max-side-branches");
            if (!v) return false;
            args.tree_params.max_side_branches = std::stoi(v);
        } else if (arg == "--min-spine-prob") {
            const char* v = need_val(i, "--min-spine-prob");
            if (!v) return false;
            args.tree_params.min_spine_prob = std::stof(v);
        } else if (arg == "--branch-prob") {
            const char* v = need_val(i, "--branch-prob");
            if (!v) return false;
            args.tree_params.branch_prob_thresh = std::stof(v);
        } else if (arg == "--branch-min-child") {
            const char* v = need_val(i, "--branch-min-child");
            if (!v) return false;
            args.tree_params.branch_min_child_prob = std::stof(v);
        } else if (arg == "--ngram-append") {
            const char* v = need_val(i, "--ngram-append");
            if (!v) return false;
            args.tree_params.ngram_max_append = std::stoi(v);
        } else if (arg == "--no-ngram") {
            args.tree_params.enable_ngram = false;
        } else if (arg == "--accept-ratio") {
            const char* v = need_val(i, "--accept-ratio");
            if (!v) return false;
            args.accept_ratio = std::stof(v);
        } else if (arg == "--spec-draft-topk") {
            const char* v = need_val(i, "--spec-draft-topk");
            if (!v) return false;
            args.spec_draft_topk = std::stoi(v);
        } else if (arg == "--no-draft-think-skip") {
            args.draft_skip_think = false;
        } else if (!arg.empty() && arg[0] != '-' && args.model_path.empty()) {
            args.model_path = std::string(arg);
        } else {
            out_error = "Tham so khong hop le: " + std::string(arg);
            return false;
        }
    }

    if (args.model_path.empty()) {
        out_error = "Can chi dinh --model <duong_dan_235B_gguf_hoac_thu_muc>.";
        return false;
    }
    if (args.use_spec && args.draft_path.empty()) {
        out_error = "Da bat --spec nhung chua chi dinh --draft <duong_dan_1.7B_gguf>.";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    ChatCliArgs args;
    std::string err;
    if (!parse_args(argc, argv, args, err)) {
        std::cerr << "[Loi] " << err << "\n";
        print_usage(argv[0]);
        return 1;
    }

    // 1. Tai Tokenizer tu GGUF (uu tien Draft neu single file, hoac split 00001 cua Target 235B)
    Qwen3GgufTokenizer tokenizer;
    if (!tokenizer.load_from_gguf(args.model_path, err)) {
        if (!args.draft_path.empty()) {
            std::string draft_tok_err;
            if (!tokenizer.load_from_gguf(args.draft_path, draft_tok_err)) {
                std::cerr << "[Loi Tokenizer] " << err << " | " << draft_tok_err << "\n";
                return 1;
            }
        } else {
            std::cerr << "[Loi Tokenizer] " << err << "\n";
            return 1;
        }
    }

    const std::vector<int32_t> draft_think_skip_ids = tokenizer.encode("<think>\n\n</think>\n\n", true);

    // 2. Khoi tao Target Engine (Qwen3-235B-A22B)
    vortex::moe::RuntimeConfig rt_cfg{};
    rt_cfg.memory_opts.runtime_max_seq_len = args.max_seq_len;
    rt_cfg.memory_opts.reserve_draft_vram  = args.use_spec;
    rt_cfg.max_batch_tokens                = args.max_batch_tokens;
    rt_cfg.freeze_cache_on_prefill         = true;
    rt_cfg.verbose_init                    = true;

    vortex::moe::Qwen3MoeRuntime runtime;
    if (!runtime.init(args.model_path, rt_cfg, err)) {
        std::cerr << "[Loi Khoi Tao Target 235B] " << err << "\n";
        return 1;
    }

    // 3. Khoi tao Draft Engine (Qwen3-1.7B) neu bat --spec
    vortex::moe::Qwen3DraftEngine draft;
    vortex::moe::PersistentNGramCache ngram_cache;
    if (args.use_spec) {
        // Du tru them 256 slot KV cho Draft de chua cac chuoi <think>\n\n</think>\n\n qua nhieu luot hoi thoai
        const uint32_t draft_max_seq = args.max_seq_len + 256U;
        if (!draft.init(args.draft_path, draft_max_seq, args.max_batch_tokens, err, true)) {
            std::cerr << "[Loi Khoi Tao Draft 1.7B] " << err << "\n";
            return 1;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "[SPEC] Kich hoat Speculative Decoding:\n"
                  << "       max_nodes=" << args.tree_params.max_nodes
                  << " | max_depth=" << args.tree_params.max_depth
                  << " | max_side_branches=" << args.tree_params.max_side_branches
                  << " | min_spine_prob=" << args.tree_params.min_spine_prob
                  << " | spec_draft_topk=" << args.spec_draft_topk
                  << " | accept_ratio=" << args.accept_ratio
                  << " | draft_think_skip=" << (args.draft_skip_think ? "ON" : "OFF")
                  << " (" << draft_think_skip_ids.size() << " toks)\n\n";
    }

    vortex::moe::SamplingParams sampling{};
    sampling.temperature    = args.temperature;
    sampling.top_p          = args.top_p;
    sampling.top_k          = args.top_k;
    sampling.repeat_penalty = args.repeat_penalty;
    sampling.repeat_last_n  = args.repeat_last_n;
    sampling.seed           = args.seed;

    uint64_t rng_state = sampling.seed;
    std::vector<int32_t> recent_tokens;
    int32_t pending_tail_token = -1; // Token da in nhung chua nap KV neu luot truoc cham max_tokens
    int turn_index = 0;

    auto reset_conversation = [&]() {
        runtime.reset_kv_cache();
        if (args.use_spec) {
            draft.reset_kv_cache();
            ngram_cache.clear();
        }
        recent_tokens.clear();
        pending_tail_token = -1;
        turn_index = 0;
        std::cout << "[INFO] Da xoa KV Cache (giu nguyen Expert Cache).\n";
    };

    auto print_global_stats = [&]() {
        const auto cs = runtime.cache_stats();
        std::cout << std::fixed << std::setprecision(2)
                  << "[STATS] Expert Cache: " << runtime.cache_resident_count()
                  << "/" << runtime.cache_total_slots()
                  << " | Hit%=" << (cs.hit_rate() * 100.0) << "%"
                  << " (Pinned=" << (cs.pinned_hit_rate() * 100.0) << "%)"
                  << " | TargetKV=" << runtime.past_len() << "/" << runtime.max_seq_len();
        if (args.use_spec) {
            std::cout << " | DraftKV=" << draft.past_len() << "/" << draft.max_seq_len()
                      << " | NGram=" << ngram_cache.total_entries();
        }
        std::cout << "\n";
    };

    auto run_turn = [&](const std::string& user_text) -> bool {
        // 1. Tao chuoi prompt theo Qwen3 ChatML
        std::string prompt_delta;
        if (turn_index == 0) {
            prompt_delta = "<|im_start|>system\n" + args.system_prompt
                         + "<|im_end|>\n<|im_start|>user\n" + user_text
                         + "<|im_end|>\n<|im_start|>assistant\n";
        } else {
            prompt_delta = "<|im_end|>\n<|im_start|>user\n" + user_text
                         + "<|im_end|>\n<|im_start|>assistant\n";
        }

        std::vector<int32_t> target_prompt_ids;
        if (pending_tail_token >= 0) {
            target_prompt_ids.push_back(pending_tail_token);
            pending_tail_token = -1;
        }
        {
            const auto encoded = tokenizer.encode(prompt_delta, true);
            target_prompt_ids.insert(target_prompt_ids.end(), encoded.begin(), encoded.end());
        }

        // 2. Prefill rieng cho Draft 1.7B voi <think>\n\n</think>\n\n noi them de dong bo che do Non-Thinking
        if (args.use_spec) {
            std::vector<int32_t> draft_prompt_ids = target_prompt_ids;
            if (args.draft_skip_think && !draft_think_skip_ids.empty()) {
                draft_prompt_ids.insert(
                    draft_prompt_ids.end(),
                    draft_think_skip_ids.begin(),
                    draft_think_skip_ids.end()
                );
            }
            if (!draft.prefill(draft_prompt_ids, err)) {
                std::cerr << "\n[Loi Draft Prefill] " << err << "\n";
                return false;
            }
        }

        // 3. Prefill Target 235B (giu nguyen target_prompt_ids, khong chen <think>)
        std::vector<float> logits;
        vortex::moe::StepTiming prefill_timing{};
        if (!runtime.prefill(target_prompt_ids, logits, err, &prefill_timing)) {
            std::cerr << "\n[Loi Target Prefill] " << err << "\n";
            return false;
        }

        const size_t prev_hist_sz = recent_tokens.size();
        recent_tokens.insert(recent_tokens.end(), target_prompt_ids.begin(), target_prompt_ids.end());
        if (args.use_spec && args.tree_params.enable_ngram) {
            ngram_cache.ingest(recent_tokens, prev_hist_sz);
        }
        ++turn_index;

        // 4. Chon token dau tien tu logits cua Prefill
        const auto t_gen0 = Clock::now();
        Utf8StreamPrinter printer;
        std::cout << "\nAssistant: " << std::flush;

        int32_t first_tok = vortex::moe::Qwen3MoeRuntime::sample_next_token(
            logits, recent_tokens, sampling, rng_state
        );
        if (tokenizer.is_stop_token(first_tok)) {
            std::cout << "\n";
            return true;
        }

        printer.write(tokenizer.decode_token(first_tok, false));
        recent_tokens.push_back(first_tok);
        if (args.use_spec && args.tree_params.enable_ngram) {
            ngram_cache.push_tail(recent_tokens);
        }

        int generated_tokens = 1;
        int32_t root_token   = first_tok;
        pending_tail_token   = first_tok;

        uint64_t total_steps        = 0ULL;
        uint64_t total_unique_exp   = 0ULL;
        uint64_t total_cache_hits   = 0ULL;
        uint64_t total_cache_misses = 0ULL;
        uint64_t total_skipped_tail = 0ULL;
        uint64_t total_draft_acc    = 0ULL;
        uint64_t total_tree_nodes   = 0ULL;
        double   total_draft_ms     = 0.0;
        double   total_verify_ms    = 0.0;
        double   total_lm_ms        = 0.0;

        // 5. Vong lap sinh token (Speculative Compact Tree hoac Standard Decode B=1)
        if (args.use_spec) {
            vortex::moe::CompactSpecTree  tree;
            vortex::moe::SpecVerifyResult vres;

            while (generated_tokens < args.max_tokens) {
                const int remaining    = args.max_tokens - generated_tokens;
                const int avail_target = runtime.max_seq_len() - runtime.past_len();
                const int avail_draft  = draft.max_seq_len() - draft.past_len();
                const int avail_nodes  = std::min({
                    args.tree_params.max_nodes,
                    rt_cfg.max_batch_tokens,
                    avail_target,
                    avail_draft
                });
                if (avail_nodes <= 0) {
                    std::cerr << "\n[Canh bao] KV Cache da day, dung sinh som.\n";
                    break;
                }

                vortex::moe::CompactTreeParams pass_params = args.tree_params;
                pass_params.max_nodes = avail_nodes;
                pass_params.max_depth = std::min(pass_params.max_depth, std::max(0, avail_nodes - 1));
                if (avail_nodes <= 1) {
                    pass_params.max_side_branches = 0;
                    pass_params.ngram_max_append  = 0;
                }

                if (!draft.build_compact_tree(
                        root_token,
                        recent_tokens,
                        pass_params.enable_ngram ? &ngram_cache : nullptr,
                        pass_params,
                        tree,
                        err)) {
                    std::cerr << "\n[Loi Draft Tree] " << err << "\n";
                    return false;
                }

                if (!runtime.verify_compact_tree(
                        tree,
                        recent_tokens,
                        sampling,
                        args.accept_ratio,
                        tokenizer.eos_id(),
                        tokenizer.im_end_id(),
                        tokenizer.eot_id(),
                        remaining,
                        rng_state,
                        vres,
                        err,
                        args.spec_draft_topk)) {
                    std::cerr << "\n[Loi Target Verify] " << err << "\n";
                    return false;
                }

                if (!runtime.commit_accepted_tree_nodes(
                        vres.target_base_past_len, vres.accepted_nodes, err)) {
                    std::cerr << "\n[Loi Commit Target KV] " << err << "\n";
                    return false;
                }

                if (!draft.sync_after_tree_verify(tree, vres.accepted_nodes, err)) {
                    std::cerr << "\n[Loi Sync Draft KV] " << err << "\n";
                    return false;
                }

                for (int32_t tok : vres.emitted_tokens) {
                    printer.write(tokenizer.decode_token(tok, false));
                    recent_tokens.push_back(tok);
                    if (args.tree_params.enable_ngram) {
                        ngram_cache.push_tail(recent_tokens);
                    }
                    ++generated_tokens;
                }

                ++total_steps;
                total_draft_ms     += tree.build_ms;
                total_verify_ms    += vres.timing.total_ms;
                total_lm_ms        += vres.timing.lm_head_ms;
                total_unique_exp   += vres.timing.unique_experts;
                total_cache_hits   += vres.timing.cache_hits;
                total_cache_misses += vres.timing.cache_misses;
                total_skipped_tail += vres.timing.skipped_tail_experts;
                total_draft_acc    += static_cast<uint64_t>(vres.draft_accepted);
                total_tree_nodes   += static_cast<uint64_t>(tree.num_nodes());

                if (vres.hit_stop_token || vres.next_root_token < 0) {
                    pending_tail_token = -1;
                    break;
                }

                root_token         = vres.next_root_token;
                pending_tail_token = root_token;
            }
        } else {
            vortex::moe::StepTiming st{};
            while (generated_tokens < args.max_tokens) {
                if (runtime.past_len() + 1 > runtime.max_seq_len()) {
                    std::cerr << "\n[Canh bao] KV Cache da day, dung sinh som.\n";
                    break;
                }

                if (!runtime.decode_step(root_token, logits, err, &st)) {
                    std::cerr << "\n[Loi Decode] " << err << "\n";
                    return false;
                }

                ++total_steps;
                total_verify_ms    += st.total_ms;
                total_lm_ms        += st.lm_head_ms;
                total_unique_exp   += st.unique_experts;
                total_cache_hits   += st.cache_hits;
                total_cache_misses += st.cache_misses;
                total_skipped_tail += st.skipped_tail_experts;

                const int32_t next_tok = vortex::moe::Qwen3MoeRuntime::sample_next_token(
                    logits, recent_tokens, sampling, rng_state
                );
                if (tokenizer.is_stop_token(next_tok)) {
                    pending_tail_token = -1;
                    break;
                }

                printer.write(tokenizer.decode_token(next_tok, false));
                recent_tokens.push_back(next_tok);
                ++generated_tokens;
                root_token         = next_tok;
                pending_tail_token = root_token;
            }
        }

        printer.flush();
        const double gen_sec = std::chrono::duration<double>(Clock::now() - t_gen0).count();
        const double tok_s   = (gen_sec > 1e-6) ? (static_cast<double>(generated_tokens) / gen_sec) : 0.0;

        const double num_layers   = static_cast<double>(runtime.config().num_layers);
        const double layer_passes = static_cast<double>(std::max<uint64_t>(1ULL, total_steps)) * num_layers;
        const double uniq_per_l   = static_cast<double>(total_unique_exp) / layer_passes;
        const double skip_per_l   = static_cast<double>(total_skipped_tail) / layer_passes;
        const uint64_t total_lookups = total_cache_hits + total_cache_misses;
        const double hit_pct      = (total_lookups > 0ULL)
            ? (100.0 * static_cast<double>(total_cache_hits) / static_cast<double>(total_lookups))
            : 0.0;

        std::cout << "\n\n" << std::fixed << std::setprecision(2)
                  << "[PERF] Gen=" << generated_tokens << " tok in " << gen_sec << "s (" << tok_s << " tok/s)"
                  << " | Prefill=" << prefill_timing.tokens_processed << " tok (" << prefill_timing.total_ms << " ms)\n";
        if (args.use_spec && total_steps > 0ULL) {
            const double avg_emit   = static_cast<double>(generated_tokens - 1) / static_cast<double>(total_steps);
            const double avg_accept = static_cast<double>(total_draft_acc) / static_cast<double>(total_steps);
            const double avg_nodes  = static_cast<double>(total_tree_nodes) / static_cast<double>(total_steps);
            std::cout << "       Spec: Passes=" << total_steps
                      << " | AvgNodes=" << avg_nodes
                      << " | AvgAccept=" << avg_accept << " (+1 bonus => " << avg_emit << " tok/pass)"
                      << " | Draft=" << (total_draft_ms / static_cast<double>(total_steps)) << " ms/p"
                      << " | Verify=" << (total_verify_ms / static_cast<double>(total_steps)) << " ms/p"
                      << " (LM=" << (total_lm_ms / static_cast<double>(total_steps)) << " ms)\n"
                      << "       MoE : UniqExp/L=" << uniq_per_l
                      << " | SkipTail/L=" << skip_per_l
                      << " | Hit%=" << hit_pct << "%"
                      << " | TargetKV=" << runtime.past_len() << "/" << runtime.max_seq_len()
                      << " | DraftKV=" << draft.past_len() << "/" << draft.max_seq_len() << "\n\n";
        } else {
            std::cout << "       MoE : UniqExp/L=" << uniq_per_l
                      << " | SkipTail/L=" << skip_per_l
                      << " | Hit%=" << hit_pct << "%"
                      << " | TargetKV=" << runtime.past_len() << "/" << runtime.max_seq_len() << "\n\n";
        }
        return true;
    };

    if (!args.single_prompt.empty()) {
        return run_turn(args.single_prompt) ? 0 : 1;
    }

    std::cout << "=== Vortex-MoE Qwen3-235B Chat ===\n"
              << "Lenh ho tro: /reset | /stats | /exit\n\n";

    std::string line;
    while (true) {
        std::cout << "You: " << std::flush;
        if (!read_console_line_utf8(line)) {
            break;
        }
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            reset_conversation();
            continue;
        }
        if (line == "/stats") {
            print_global_stats();
            continue;
        }
        if (!run_turn(line)) {
            std::cerr << "[INFO] Goi y: go /reset neu KV Cache da day.\n";
        }
    }

    return 0;
}
