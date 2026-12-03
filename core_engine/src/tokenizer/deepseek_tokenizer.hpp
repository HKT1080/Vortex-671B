// core_engine/src/tokenizer/deepseek_tokenizer.hpp
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vortex::deepseek {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content;
};

// Bo giai ma UTF-8 streaming chong vo dau tieng Viet khi 1 ky tu nhieu byte bi tach qua nhieu BPE token
class Utf8StreamDecoder {
public:
    void reset() noexcept { pending_.clear(); }

    // Nhan chuoi byte tho cua token moi va tra ve tien to UTF-8 hoan chinh co the in ngay
    std::string push_bytes(const std::string& raw_bytes);

    // Xa phan con sot lai o cuoi luong sinh (neu co)
    std::string flush();

private:
    std::string pending_;
};

// Direct GGUF Byte-Level BPE Tokenizer danh rieng cho DeepSeek-V3-0324 (129,280 tokens)
// Doc truc tiep tokenizer.ggml.{tokens,merges,token_type,bos_token_id,eos_token_id} tu Shard 0.
class DeepSeekTokenizer {
public:
    DeepSeekTokenizer();
    ~DeepSeekTokenizer();

    DeepSeekTokenizer(const DeepSeekTokenizer&) = delete;
    DeepSeekTokenizer& operator=(const DeepSeekTokenizer&) = delete;
    DeepSeekTokenizer(DeepSeekTokenizer&&) noexcept;
    DeepSeekTokenizer& operator=(DeepSeekTokenizer&&) noexcept;

    // Chap nhan thu muc model hoac duong dan toi file bat ky trong bo split / single .gguf
    bool load_from_gguf(const std::string& model_path, std::string& out_error);
    bool is_loaded() const noexcept;

    // Ma hoa chuoi UTF-8 thanh danh sach token ID (tu dong tach Special Tokens truoc BPE)
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    // Giai ma 1 token hoac ca chuoi token thanh chuoi byte UTF-8 goc
    std::string decode_token_bytes(int32_t token_id, bool skip_special = false) const;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = true) const;

    // Tao prompt chuan DeepSeek-V3-0324:
    //   <｜begin▁of▁sentence｜>{system}<｜User｜>{prompt}<｜Assistant｜>
    std::string format_chat_prompt(
        const std::vector<ChatMessage>& messages,
        bool                            add_generation_prompt = true
    ) const;

    // Tao phan prompt noi tiep cho luot hoi tiep theo khi giu nguyen MLA KV Cache:
    //   [optional <｜end▁of▁sentence｜>]<｜User｜>{user_prompt}<｜Assistant｜>
    std::string format_followup_turn(
        const std::string& user_prompt,
        bool               prepend_eos = true
    ) const;

    uint32_t vocab_size() const noexcept;
    int32_t  bos_token_id() const noexcept;
    int32_t  eos_token_id() const noexcept;
    int32_t  pad_token_id() const noexcept;
    int32_t  begin_of_sentence_id() const noexcept;
    int32_t  end_of_sentence_id() const noexcept;
    int32_t  user_token_id() const noexcept;
    int32_t  assistant_token_id() const noexcept;

    const std::string& bos_token_str() const noexcept;
    const std::string& eos_token_str() const noexcept;
    const std::string& user_token_str() const noexcept;
    const std::string& assistant_token_str() const noexcept;

    bool    is_stop_token(int32_t token_id) const noexcept;
    bool    is_special_token(int32_t token_id) const noexcept;
    int32_t token_to_id(const std::string& token_str) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::deepseek
