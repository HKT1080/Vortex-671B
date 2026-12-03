#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>

namespace vortex::tokenizer {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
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

// Giai ma 1 codepoint UTF-8 tu chuoi s tai vi tri pos
uint32_t next_utf8_cp(const std::string& s, size_t& pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80U) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1 < s.size()) {
        const uint32_t cp = ((b0 & 0x1FU) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3FU);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 2 < s.size()) {
        const uint32_t cp = ((b0 & 0x0FU) << 12)
                          | ((static_cast<uint8_t>(s[pos + 1]) & 0x3FU) << 6)
                          | (static_cast<uint8_t>(s[pos + 2]) & 0x3FU);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 3 < s.size()) {
        const uint32_t cp = ((b0 & 0x07U) << 18)
                          | ((static_cast<uint8_t>(s[pos + 1]) & 0x3FU) << 12)
                          | ((static_cast<uint8_t>(s[pos + 2]) & 0x3FU) << 6)
                          | (static_cast<uint8_t>(s[pos + 3]) & 0x3FU);
        pos += 4;
        return cp;
    }
    pos += 1;
    return b0;
}

size_t utf8_char_len(uint8_t lead) {
    if ((lead & 0x80U) == 0x00U) return 1;
    if ((lead & 0xE0U) == 0xC0U) return 2;
    if ((lead & 0xF0U) == 0xE0U) return 3;
    if ((lead & 0xF8U) == 0xF0U) return 4;
    return 1;
}

bool is_ascii_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}

bool is_word_lead(uint8_t c) {
    // Chu cai ASCII hoac bat dau chuoi UTF-8 multi-byte (tieng Viet co dau, v.v.)
    return is_ascii_letter(c) || (c >= 0x80U);
}

bool read_exact(HANDLE h, void* dst, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = bytes;
    while (rem > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 32ULL * 1024ULL * 1024ULL));
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, nullptr) || got != chunk) {
            return false;
        }
        p += chunk;
        rem -= chunk;
    }
    return true;
}

} // namespace

// ============================================================================
// Utf8StreamDecoder
// ============================================================================

std::string Utf8StreamDecoder::push_bytes(const std::string& raw_bytes) {
    pending_.append(raw_bytes);
    std::string ready;
    size_t pos = 0;
    while (pos < pending_.size()) {
        const uint8_t lead = static_cast<uint8_t>(pending_[pos]);
        const size_t need = utf8_char_len(lead);
        if (pos + need > pending_.size()) {
            break; // Cho them byte o token tiep theo
        }
        ready.append(pending_, pos, need);
        pos += need;
    }
    if (pos > 0) {
        pending_.erase(0, pos);
    }
    return ready;
}

std::string Utf8StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

// ============================================================================
// Llama3Tokenizer
// ============================================================================

Llama3Tokenizer::Llama3Tokenizer()
    : bos_id_(128000), eos_id_(128001), eot_id_(128009) {
    init_gpt2_byte_tables();
}

void Llama3Tokenizer::init_gpt2_byte_tables() {
    bool is_direct[256]{};
    for (int b = 33;  b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t extra_cp = 256U;
    gpt2_cp_to_byte_.clear();
    gpt2_cp_to_byte_.reserve(256);

    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra_cp++;
        byte_to_gpt2_utf8_[static_cast<size_t>(b)] = cp_to_utf8(cp);
        gpt2_cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

bool Llama3Tokenizer::load(const std::wstring& tok_path) {
    HANDLE h = CreateFileW(
        tok_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[Tokenizer] Khong mo duoc file tokenizer.\n");
        return false;
    }

    uint64_t magic = 0;
    uint32_t version = 0, vocab_sz = 0, num_merges = 0;
    int32_t bos = 128000, eos = 128001;

    if (!read_exact(h, &magic, sizeof(magic)) ||
        !read_exact(h, &version, sizeof(version)) ||
        !read_exact(h, &vocab_sz, sizeof(vocab_sz)) ||
        !read_exact(h, &num_merges, sizeof(num_merges)) ||
        !read_exact(h, &bos, sizeof(bos)) ||
        !read_exact(h, &eos, sizeof(eos))) {
        CloseHandle(h);
        return false;
    }

    if (magic != kVtxTokMagic || version != kVtxTokVersion || vocab_sz == 0) {
        std::fprintf(stderr, "[Tokenizer] File tokenizer khong hop le!\n");
        CloseHandle(h);
        return false;
    }

    bos_id_ = bos;
    eos_id_ = eos;
    eot_id_ = eos;

    id_to_token_.resize(vocab_sz);
    token_types_.resize(vocab_sz);
    token_to_id_.clear();
    token_to_id_.reserve(vocab_sz * 2);
    special_tokens_.clear();

    for (uint32_t i = 0; i < vocab_sz; ++i) {
        uint32_t len = 0;
        uint8_t ttype = 1;
        if (!read_exact(h, &len, sizeof(len)) || !read_exact(h, &ttype, sizeof(ttype))) {
            CloseHandle(h);
            return false;
        }
        std::string s(len, '\0');
        if (len > 0 && !read_exact(h, s.data(), len)) {
            CloseHandle(h);
            return false;
        }
        id_to_token_[i] = s;
        token_types_[i] = ttype;
        token_to_id_[s] = static_cast<int32_t>(i);

        // Nhan dien special/control tokens cua Llama-3 (vd <|begin_of_text|>, <|eot_id|>)
        if (ttype == 3 || (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' && s.back() == '>')) {
            special_tokens_.emplace_back(s, static_cast<int32_t>(i));
            if (s == "<|eot_id|>") {
                eot_id_ = static_cast<int32_t>(i);
            }
        }
    }

    // Sap xep special tokens theo do dai giam dan de uu tien khop dai nhat
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(num_merges * 2);
    for (uint32_t i = 0; i < num_merges; ++i) {
        uint32_t len = 0;
        if (!read_exact(h, &len, sizeof(len))) {
            CloseHandle(h);
            return false;
        }
        std::string m(len, '\0');
        if (len > 0 && !read_exact(h, m.data(), len)) {
            CloseHandle(h);
            return false;
        }
        merge_ranks_.emplace(std::move(m), i);
    }

    CloseHandle(h);
    return true;
}

bool Llama3Tokenizer::is_special(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) {
        return false;
    }
    return token_types_[static_cast<size_t>(id)] == 3;
}

std::vector<std::string> Llama3Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> pieces;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(text[i]);

        // 1. Xuong dong (\r, \n)
        if (c == '\r' || c == '\n') {
            const size_t start = i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) {
                ++i;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 2. Dau cach don truoc tu (chuan GPT-2/Llama-3: ' ' dinh lien vao tu phia sau)
        if (c == ' ' && i + 1 < n && is_word_lead(static_cast<uint8_t>(text[i + 1]))) {
            const size_t start = i;
            ++i;
            while (i < n && is_word_lead(static_cast<uint8_t>(text[i]))) {
                ++i;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 3. Tu (ASCII letters hoac UTF-8 multi-byte tieng Viet)
        if (is_word_lead(c)) {
            const size_t start = i;
            while (i < n && is_word_lead(static_cast<uint8_t>(text[i]))) {
                ++i;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 4. Chuoi so toi da 3 chu so (chuan regex Llama-3 \p{N}{1,3})
        if (is_ascii_digit(c)) {
            const size_t start = i;
            int cnt = 0;
            while (i < n && is_ascii_digit(static_cast<uint8_t>(text[i])) && cnt < 3) {
                ++i;
                ++cnt;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 5. Khoang trang lien tiep (tru khoang trang don truoc tu da bat o buoc 2)
        if (c == ' ' || c == '\t') {
            const size_t start = i;
            while (i < n && (text[i] == ' ' || text[i] == '\t')) {
                // Neu gap dau cach cuoi cung truoc 1 tu thi chừa lai cho tu sau
                if (text[i] == ' ' && i > start && i + 1 < n && is_word_lead(static_cast<uint8_t>(text[i + 1]))) {
                    break;
                }
                ++i;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 6. Dau cau / ky tu dac biet
        const size_t start = i;
        ++i;
        while (i < n) {
            const uint8_t nc = static_cast<uint8_t>(text[i]);
            if (is_word_lead(nc) || is_ascii_digit(nc) || nc == ' ' || nc == '\t' || nc == '\r' || nc == '\n') {
                break;
            }
            ++i;
        }
        pieces.push_back(text.substr(start, i - start));
    }

    return pieces;
}

void Llama3Tokenizer::bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out_ids) const {
    if (raw_piece.empty()) {
        return;
    }

    // Chuyen tung raw byte sang ky hieu GPT-2 Unicode (dang UTF-8)
    std::vector<std::string> syms;
    syms.reserve(raw_piece.size());
    for (unsigned char b : raw_piece) {
        syms.push_back(byte_to_gpt2_utf8_[b]);
    }

    // Vong lap BPE merge theo thu tu uu tien rank thap nhat trong tokenizer.ggml.merges
    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::string::npos;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key;
            key.reserve(syms[i].size() + 1 + syms[i + 1].size());
            key.append(syms[i]);
            key.push_back(' ');
            key.append(syms[i + 1]);

            const auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }

        if (best_idx == std::string::npos) {
            break;
        }

        syms[best_idx].append(syms[best_idx + 1]);
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& s : syms) {
        const auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out_ids.push_back(it->second);
        }
    }
}

std::vector<int32_t> Llama3Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos) {
        ids.push_back(bos_id_);
    }

    size_t pos = 0;
    while (pos < text.size()) {
        // Kiem tra special token tai vi tri hien tai
        bool matched_special = false;
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= text.size() && text.compare(pos, st.size(), st) == 0) {
                    ids.push_back(sid);
                    pos += st.size();
                    matched_special = true;
                    break;
                }
            }
        }
        if (matched_special) {
            continue;
        }

        // Tim vi tri special token tiep theo (neu co)
        size_t next_sp = text.find("<|", pos);
        const size_t end = (next_sp == std::string::npos) ? text.size() : next_sp;
        const std::string chunk = text.substr(pos, end - pos);

        const auto pieces = pre_tokenize(chunk);
        for (const auto& p : pieces) {
            bpe_encode_piece(p, ids);
        }
        pos = end;
    }

    return ids;
}

std::vector<int32_t> Llama3Tokenizer::build_chat_prompt(const std::vector<ChatMessage>& messages) const {
    std::string formatted = "<|begin_of_text|>";
    for (const auto& msg : messages) {
        formatted += "<|start_header_id|>" + msg.role + "<|end_header_id|>\n\n" + msg.content + "<|eot_id|>";
    }
    formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return encode(formatted, false);
}

std::string Llama3Tokenizer::decode_token_bytes(int32_t token_id, bool skip_special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) {
        return {};
    }
    if (skip_special && is_special(token_id)) {
        return {};
    }

    const std::string& tok = id_to_token_[static_cast<size_t>(token_id)];
    if (is_special(token_id)) {
        return tok;
    }

    std::string raw;
    raw.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        const uint32_t cp = next_utf8_cp(tok, pos);
        const auto it = gpt2_cp_to_byte_.find(cp);
        if (it != gpt2_cp_to_byte_.end()) {
            raw.push_back(static_cast<char>(it->second));
        } else {
            raw.append(cp_to_utf8(cp));
        }
    }
    return raw;
}

std::string Llama3Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string raw;
    for (int32_t id : token_ids) {
        raw.append(decode_token_bytes(id, skip_special));
    }
    return raw;
}

} // namespace vortex::tokenizer
