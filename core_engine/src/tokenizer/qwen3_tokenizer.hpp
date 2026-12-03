#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vortex::moe {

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

// Qwen3 GPT-2 Byte-Level BPE Tokenizer doc truc tiep tu GGUF Shard 0 (khong can dong goi ngoai)
class Qwen3Tokenizer {
public:
    Qwen3Tokenizer();
    ~Qwen3Tokenizer();

    Qwen3Tokenizer(const Qwen3Tokenizer&) = delete;
    Qwen3Tokenizer& operator=(const Qwen3Tokenizer&) = delete;
    Qwen3Tokenizer(Qwen3Tokenizer&&) noexcept;
    Qwen3Tokenizer& operator=(Qwen3Tokenizer&&) noexcept;

    // Chap nhan thu muc model hoac duong dan toi file *-00001-of-*.gguf / single .gguf
    bool load_from_gguf(const std::string& model_path, std::string& out_error);
    bool is_loaded() const noexcept;

    // Ma hoa chuoi UTF-8 thanh danh sach token ID (tu dong tach Special Tokens truoc BPE)
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    // Giai ma 1 token hoac ca chuoi token thanh chuoi byte UTF-8 goc
    std::string decode_token_bytes(int32_t token_id, bool skip_special = false) const;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = true) const;

    // Tao prompt ChatML chuan Qwen3-235B-A22B-Instruct-2507 (Non-Thinking)
    std::string format_chat_prompt(
        const std::vector<ChatMessage>& messages,
        bool                            add_generation_prompt = true
    ) const;

    uint32_t vocab_size() const noexcept;
    int32_t  bos_token_id() const noexcept;
    int32_t  eos_token_id() const noexcept;
    int32_t  pad_token_id() const noexcept;
    int32_t  im_start_id() const noexcept;
    int32_t  im_end_id() const noexcept;
    bool     is_stop_token(int32_t token_id) const noexcept;
    bool     is_special_token(int32_t token_id) const noexcept;

    // Tra cuu ID theo ten token chinh xac (-1 neu khong ton tai)
    int32_t  token_to_id(const std::string& token_str) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::moe
