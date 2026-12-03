#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vortex::tokenizer {

inline constexpr uint64_t kVtxTokMagic   = 0x31304B4F54585456ULL; // "VTXTOK01"
inline constexpr uint32_t kVtxTokVersion = 1U;

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content;
};

// Bo dem UTF-8 de stream tieng Viet khong bi vo ky tu multi-byte giua 2 token
class Utf8StreamDecoder {
public:
    void reset() { pending_.clear(); }
    // Nhan raw UTF-8 bytes, tra ve chuoi UTF-8 hop le da hoan chinh
    std::string push_bytes(const std::string& raw_bytes);
    // Xa not byte con lai (neu co) khi ket thuc cau
    std::string flush();

private:
    std::string pending_;
};

class Llama3Tokenizer {
public:
    Llama3Tokenizer();

    bool load(const std::wstring& tok_path);

    // Encode text thuong + special tokens thanh Token IDs
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;

    // Build chuoi Token IDs dung chuan Chat Template Llama-3.3 Instruct
    std::vector<int32_t> build_chat_prompt(const std::vector<ChatMessage>& messages) const;

    // Decode 1 token ID -> raw UTF-8 bytes (da giai ma nguoc GPT-2 Byte-to-Unicode)
    std::string decode_token_bytes(int32_t token_id, bool skip_special = true) const;

    // Decode toan bo chuoi Token IDs -> UTF-8 string
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = true) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t eot_id() const { return eot_id_; }
    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
    bool is_special(int32_t id) const;

private:
    void init_gpt2_byte_tables();
    std::vector<std::string> pre_tokenize(const std::string& text) const;
    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out_ids) const;

    int32_t bos_id_;
    int32_t eos_id_;
    int32_t eot_id_;

    std::vector<std::string> id_to_token_;
    std::vector<uint8_t>     token_types_; // 1=normal, 3=control/special
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    // Bang anh xa 256 byte <-> UTF-8 string cua GPT-2 Unicode codepoint
    std::array<std::string, 256> byte_to_gpt2_utf8_;
    std::unordered_map<uint32_t, uint8_t> gpt2_cp_to_byte_;
};

} // namespace vortex::tokenizer
