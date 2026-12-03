#pragma once

#include "vortex_moe_contracts.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vortex::moe {

inline constexpr int kDraftTopK = 8;

struct Qwen3DraftConfig {
    uint32_t num_layers           = 28U;
    uint32_t hidden_dim           = 2048U;
    uint32_t ffn_inter_dim        = 6144U;
    uint32_t num_q_heads          = 16U;
    uint32_t num_kv_heads         = 8U;
    uint32_t head_dim             = 128U;
    uint32_t vocab_size           = 151936U;
    uint32_t model_context_length = 40960U;
    uint32_t runtime_max_seq_len  = 2048U;
    float    rms_eps              = 1e-6f;
    float    rope_theta           = 1000000.0f;
    bool     has_qk_norm          = true;
    bool     tied_embeddings      = false;

    constexpr uint32_t q_dim() const noexcept { return num_q_heads * head_dim; }
    constexpr uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
};

// Ket qua Top-K Softmax tinh truc tiep tren GPU (chi copy 64 byte D2H moi buoc Draft!)
struct DraftTopKResult {
    int32_t token_ids[kDraftTopK]{};
    float   probs[kDraftTopK]{};
};

// Persistent N-Gram Suffix Cache (0 MiB VRAM):
// Ghi nho cac chuoi 2/3/4-gram tu prompt va lich su sinh (code, JSON, cum tu lap)
// de noi them duoi cho truc xuong song MoE ma khong ton them luot Draft.
class PersistentNGramCache {
public:
    explicit PersistentNGramCache(size_t max_entries = 65536ULL)
        : max_entries_(max_entries) {}

    void clear() noexcept {
        map4_.clear();
        map3_.clear();
        map2_.clear();
    }

    // Cap nhat toan bo cac n-gram (n=2,3,4) tu chuoi token moi
    void ingest(const std::vector<int32_t>& tokens, size_t start_idx = 0ULL);

    // Noi them 1 token moi vao lich su (chi cap nhat 3 n-gram tai duoi -> O(1))
    void push_tail(const std::vector<int32_t>& history);

    // Tra cuu duoi tiep noi toi da max_len tokens (uu tien khop 4-gram -> 3-gram -> 2-gram)
    size_t predict_continuation(
        const std::vector<int32_t>& context,
        size_t                      max_len,
        std::vector<int32_t>&       out_tokens
    ) const;

    size_t total_entries() const noexcept {
        return map4_.size() + map3_.size() + map2_.size();
    }

private:
    static uint64_t hash_ngram(const int32_t* ptr, int n) noexcept;
    static void insert_capped(std::unordered_map<uint64_t, int32_t>& m, uint64_t k, int32_t v, size_t cap);

    size_t                                 max_entries_;
    std::unordered_map<uint64_t, int32_t>  map4_;
    std::unordered_map<uint64_t, int32_t>  map3_;
    std::unordered_map<uint64_t, int32_t>  map2_;
};

// Cau hinh cay Speculative MoE-Aware Compact Spine (chong MoE Union Explosion)
struct CompactTreeParams {
    int   max_nodes             = 16;    // Mac dinh 16 nut (12..24) de giu so unique experts/layer thap
    int   max_depth             = 14;    // Do sau toi da cua truc xuong song (spine)
    float branch_prob_thresh    = 0.70f; // Chi tach nhanh con thu 2 khi top1_prob < 0.70
    float branch_min_child_prob = 0.15f; // Nhanh phu phai co xac suat >= 0.15 moi dang mo
    float min_spine_prob        = 0.08f; // Dung keo dai truc xuong song neu top1 qua mo ho
    int   max_side_branches     = 4;     // So khe du tru toi da cho nhanh phu tai cac nut bat dinh
    int   ngram_max_append      = 4;     // So token toi da noi them o duoi tu Persistent N-Gram
    bool  enable_ngram          = true;
};

struct CompactSpecTree {
    int                   base_past_len = 0;
    std::vector<int32_t>  token_ids;           // [B] token_ids[0] == root_tok
    std::vector<int32_t>  parent_idx;          // [B] parent_idx[0] == -1
    std::vector<int32_t>  depth;               // [B] depth[0] == 0
    std::vector<int32_t>  pos_ids;             // [B] base_past_len + depth[i]
    std::vector<uint64_t> tree_mask_words;     // [B * 4] 256-bit ancestor mask (tuong thich verify_tree_step)
    std::vector<float>    draft_probs;         // [B] q(tok_i | ancestors) cho Rejection Sampling
    std::vector<uint8_t>  draft_kv_evaluated;  // [B] 1 neu Draft da ghi KV tai slot i, 0 neu la nut la/N-gram
    int                   spine_length     = 0;
    int                   branch_nodes     = 0;
    int                   ngram_nodes      = 0;
    double                build_ms         = 0.0;

    int num_nodes() const noexcept { return static_cast<int>(token_ids.size()); }
};

// Engine mo hinh nhap Qwen3-1.7B-Q4_K_M (Dense 28L, Per-Head QK-Norm, NeoX RoPE, FP8 KV Cache)
// Nam 100% tren VRAM (~1.15 - 1.25 GiB gom weights + FP8 KV + workspace)
class Qwen3DraftEngine {
public:
    Qwen3DraftEngine();
    ~Qwen3DraftEngine();

    Qwen3DraftEngine(const Qwen3DraftEngine&) = delete;
    Qwen3DraftEngine& operator=(const Qwen3DraftEngine&) = delete;
    Qwen3DraftEngine(Qwen3DraftEngine&&) noexcept;
    Qwen3DraftEngine& operator=(Qwen3DraftEngine&&) noexcept;

    bool init(
        const std::string& draft_gguf_path,
        uint32_t           runtime_max_seq_len,
        int                max_batch_tokens,
        std::string&       out_error,
        bool               verbose = true
    );
    void shutdown() noexcept;
    bool is_initialized() const noexcept;

    void reset_kv_cache() noexcept;

    // Prefill chuoi token (dong bo KV Cache cua Draft voi prompt hoac cac token chua danh gia)
    bool prefill(const std::vector<int32_t>& tokens, std::string& out_error);

    // Chay 1 nut don le trong qua trinh mo rong cay Speculative:
    //   - Ghi K, V tai slot (base_past_len + node_slot) voi vi tri RoPE = rope_pos
    //   - Chu y (Attend) vao [0..base_past_len-1] + cac to tien trong node_mask_4words
    //   - Tra ve Top-8 ung vien & xac suat Softmax toan vocab tinh truc tiep tren GPU
    bool step_tree_node(
        int32_t                       token_id,
        int                           base_past_len,
        int                           node_slot,
        int                           rope_pos,
        const std::array<uint64_t, 4>& node_mask_4words,
        DraftTopKResult&              out_topk,
        std::string&                  out_error
    );

    // Xay dung trọn goi MoE-Aware Compact Spine Tree (B = 12..24) ket hop Persistent N-Gram
    bool build_compact_tree(
        int32_t                      root_token,
        const std::vector<int32_t>&  recent_history,
        const PersistentNGramCache*  ngram_cache,
        const CompactTreeParams&     params,
        CompactSpecTree&             out_tree,
        std::string&                 out_error
    );

    // Dong bo KV Cache cua Draft sau khi Target 235B kiem duyet cay:
    //   1) Nen in-place cac nut duoc chap nhan ma Draft da ghi KV (draft_kv_evaluated == 1)
    //   2) Prefill bo sung cac nut la / nut N-gram duoc chap nhan ma Draft chua ghi KV
    bool sync_after_tree_verify(
        const CompactSpecTree&      tree,
        const std::vector<int32_t>& accepted_node_indices,
        std::string&                out_error
    );

    const Qwen3DraftConfig& config() const noexcept;
    int                     past_len() const noexcept;
    int                     max_seq_len() const noexcept;
    uint64_t                vram_allocated_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::moe
