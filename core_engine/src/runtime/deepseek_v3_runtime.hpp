// core_engine/src/runtime/deepseek_v3_runtime.hpp
#pragma once

#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "io/deepseek_nvme_streamer.hpp"
#include "kernels/deepseek_v3_kernels.hpp"
#include "memory/deepseek_expert_cache.hpp"
#include "memory/deepseek_hot_weights.hpp"
#include "memory/deepseek_memory_planner.hpp"
#include "tokenizer/deepseek_tokenizer.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace vortex::deepseek {

inline constexpr uint64_t kDsUltraVramCeilingBytes  = 5350ULL * 1024ULL * 1024ULL; // 5350 MiB (~800 MiB WDDM headroom)
inline constexpr uint64_t kDsUltraCudaOverheadBytes =  620ULL * 1024ULL * 1024ULL; // 620 MiB -> nang len 28/58 lop MoE tren VRAM
inline constexpr int32_t  kDsMaxSpecVerifyBatch     = 8;                           // Ho tro chuoi/cay ung vien B = 2..8 tokens

struct DeepSeekRuntimeOptions {
    uint32_t max_seq_len                 = kDsDefaultRuntimeMaxSeqLen;         // 2048
    int32_t  max_prefill_chunk           = 32;                                 // Chunked prefill <= 64 (duoi 128 MiB scratchpad)
    uint64_t vram_hard_ceiling_bytes     = kDsUltraVramCeilingBytes;           // 5350 MiB (RTX 4050 6GB WDDM)
    uint64_t cuda_context_overhead_bytes = kDsUltraCudaOverheadBytes;          // 620 MiB
    uint64_t ram_os_free_reserve_bytes   = 1536ULL * 1024ULL * 1024ULL;        // Giu RAM trong cho Win11
    uint64_t min_expert_cache_bytes      = 1792ULL * 1024ULL * 1024ULL;        // San toi thieu, tu dong mo rong them ~550 MiB tu VRAM thu hoi
    uint64_t max_pinned_ram_bytes        = 1792ULL * 1024ULL * 1024ULL;        // 1.75 GiB Pinned RAM Hot Spillover
    bool     allow_lm_head_in_vram       = false;                              // Khong chiem VRAM cho LM Head 725 MiB
    bool     stream_lm_head_from_disk    = false;                              // Stream output.weight tu Host RAM hoac NVMe
    bool     verbose_init                = true;

    // Vortex-671B Ultra: Lookahead Prefetching + Cache-Aware Adaptive Top-K + Zero-VRAM Speculation
    bool     enable_lookahead_prefetch   = true;                               // Cross-Layer Lookahead Router Prefetching (MoE-Infinity)
    int32_t  lookahead_topk              = 5;                                  // Doc truoc Top-5 experts du kien cua tang l + 1
    int32_t  active_routed_topk          = 8;                                  // 4..8 (8 mac dinh, 6 voi --fast-moe), luon giu them Cache Hits
    bool     enable_speculative          = false;                              // --spec: Zero-VRAM Suffix Automaton / Multi-Order N-Gram
    int32_t  spec_max_draft_tokens       = 5;                                  // De xuat 1..5 tokens -> verify B = 2..6 tokens/luot
    int32_t  spec_draft_routed_topk      = 4;                                  // Adaptive Top-4 + Cache Hits cho nut nhap b >= 1 (b = 0 giu du Top-8)
};

struct DeepSeekSamplingParams {
    float    temperature    = 0.6f;   // <= 0.0f -> GPU Argmax (Greedy)
    float    top_p          = 0.95f;
    int32_t  top_k          = 40;
    float    repeat_penalty = 1.05f;
    int32_t  repeat_last_n  = 64;
    uint64_t seed           = 42ULL;
};

struct DeepSeekPerfStats {
    uint32_t prompt_tokens           = 0U;
    uint32_t generated_tokens        = 0U;
    double   prefill_ms              = 0.0;
    double   decode_ms               = 0.0;
    double   lm_head_ms              = 0.0;
    double   ttft_ms                 = 0.0;
    uint64_t expert_cache_hits       = 0ULL;
    uint64_t expert_cache_misses     = 0ULL;
    uint64_t nvme_bytes_read         = 0ULL;
    uint32_t kv_seq_len              = 0U;

    // Telemetry Vortex-671B Ultra
    uint64_t lookahead_prefetched    = 0ULL;
    uint64_t lookahead_hits          = 0ULL;
    uint64_t experts_pruned_adaptive = 0ULL;
    uint32_t spec_verify_steps       = 0U;
    uint32_t spec_draft_proposed     = 0U;
    uint32_t spec_draft_accepted     = 0U;
    uint32_t decode_forward_steps    = 0U;

    double prefill_tok_per_s() const noexcept {
        return (prefill_ms > 0.0 && prompt_tokens > 0U)
            ? (static_cast<double>(prompt_tokens) * 1000.0 / prefill_ms)
            : 0.0;
    }

    double decode_tok_per_s() const noexcept {
        return (decode_ms > 0.0 && generated_tokens > 0U)
            ? (static_cast<double>(generated_tokens) * 1000.0 / decode_ms)
            : 0.0;
    }

    double expert_hit_rate_pct() const noexcept {
        const uint64_t tot = expert_cache_hits + expert_cache_misses;
        return (tot > 0ULL) ? (100.0 * static_cast<double>(expert_cache_hits) / static_cast<double>(tot)) : 0.0;
    }

    double nvme_effective_gbps() const noexcept {
        const double total_s = (prefill_ms + decode_ms) * 1e-3;
        return (total_s > 0.0) ? (static_cast<double>(nvme_bytes_read) / (1024.0 * 1024.0 * 1024.0) / total_s) : 0.0;
    }

    double lookahead_hit_rate_pct() const noexcept {
        return (lookahead_prefetched > 0ULL)
            ? (100.0 * static_cast<double>(lookahead_hits) / static_cast<double>(lookahead_prefetched))
            : 0.0;
    }

    double spec_accept_rate_pct() const noexcept {
        return (spec_draft_proposed > 0U)
            ? (100.0 * static_cast<double>(spec_draft_accepted) / static_cast<double>(spec_draft_proposed))
            : 0.0;
    }

    double avg_tokens_per_forward() const noexcept {
        return (decode_forward_steps > 0U)
            ? (static_cast<double>(generated_tokens) / static_cast<double>(decode_forward_steps))
            : 1.0;
    }
};

struct DeepSeekSpecVerifyResult {
    std::vector<int32_t> committed_tokens; // [root_tok, accepted_draft_1, ..., accepted_draft_k]
    int32_t              next_token     = -1;
    uint32_t             draft_proposed = 0U;
    uint32_t             draft_accepted = 0U;
    double               lm_head_ms     = 0.0;
};

// Zero-VRAM CPU Suffix Automaton / Multi-Order 1..5-Gram Speculative Predictor
// Ket hop lich su phien hoi thoai hien tai + bang mau cu phap C++/Python/Markdown
class DeepSeekSuffixSpeculator {
public:
    static constexpr uint32_t kMaxOrder         = 5U;
    static constexpr size_t   kMaxHistoryTokens = 8192U;

    DeepSeekSuffixSpeculator() = default;

    void clear_history() noexcept;
    void reset_all() noexcept;

    // Nap bang mau cu phap pho bien cua C++, Python, Markdown (chi chay 1 lan sau khi load tokenizer)
    void seed_syntax_patterns(const DeepSeekTokenizer& tokenizer);
    bool has_syntax_patterns() const noexcept { return syntax_seeded_; }

    void observe_token(int32_t token_id);
    void observe_tokens(const std::vector<int32_t>& tokens);
    void truncate_history(size_t new_size) noexcept;
    size_t history_size() const noexcept { return history_.size(); }

    // De xuat chuoi 0..max_draft_tokens ung vien tiep theo sau current_token (0 MB VRAM)
    std::vector<int32_t> propose(int32_t current_token, uint32_t max_draft_tokens) const;

private:
    struct PosPair {
        static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
        uint32_t prev_end = kNone; // Vi tri ket thuc (exclusive) cua lan xuat hien truoc do
        uint32_t last_end = kNone; // Vi tri ket thuc (exclusive) cua lan xuat hien gan nhat

        void push(uint32_t end_pos) noexcept {
            if (last_end != end_pos) {
                prev_end = last_end;
                last_end = end_pos;
            }
        }
    };

    static uint64_t hash_ngram(const int32_t* toks, uint32_t len) noexcept;
    void rebuild_live_index() noexcept;

    std::vector<int32_t>                     history_;
    std::unordered_map<uint64_t, PosPair>    live_index_[kMaxOrder];

    bool                                     syntax_seeded_ = false;
    std::vector<int32_t>                     syntax_corpus_; // Ngan cach giua cac snippet bang -1
    std::unordered_map<uint64_t, uint32_t>   syntax_index_[kMaxOrder];
};

// Vong dem VRAM 8 khe (~8 x 14 MiB = 112 MiB) dong thoi lam:
//  1) Pipelined ExpertVramRing cho Routed Experts (L3..L60)
//  2) Double-Buffer (2 khe lien ke) cho LM Head output.weight (724.95 MiB [Q6_K]) sau Layer 60
struct DsExpertVramRing {
    uint8_t*                 d_pool         = nullptr;
    uint32_t                 num_slots      = 0U;
    uint32_t                 slot_bytes     = 0U;
    uint64_t                 total_bytes    = 0ULL;
    std::vector<cudaEvent_t> ev_h2d_done;
    std::vector<cudaEvent_t> ev_compute_done;

    bool init(uint32_t slots, uint32_t bytes_per_slot, std::string& out_error);
    void release() noexcept;

    uint8_t* slot_ptr(uint32_t slot_idx) const noexcept {
        return d_pool + static_cast<size_t>(slot_idx) * static_cast<size_t>(slot_bytes);
    }
};

// Full 61-Layer Inference Runtime cho DeepSeek-V3-0324 (671B, 3 Dense + 58 MoE) - Vortex-671B Ultra
class DeepSeekV3Runtime {
public:
    // Callback tra ve false de dung sinh som (vi du nguoi dung nhan Ctrl+C)
    using TokenCallback = std::function<bool(int32_t token_id, const std::string& utf8_piece)>;

    DeepSeekV3Runtime();
    ~DeepSeekV3Runtime();

    DeepSeekV3Runtime(const DeepSeekV3Runtime&) = delete;
    DeepSeekV3Runtime& operator=(const DeepSeekV3Runtime&) = delete;

    // Khoi tao toan bo pipeline: GGUF Index -> NVMe IOCP -> Memory Plan -> Hot Weights ->
    // Dual-Slab Expert Cache -> ExpertVramRing -> MLA KV Cache -> Layer Kernels
    bool init(
        const std::string&            model_path,
        const DeepSeekRuntimeOptions& opts,
        std::string&                  out_error
    );

    void shutdown() noexcept;
    bool is_ready() const noexcept { return ready_; }

    // Dat lai lich su hoi thoai (xoa MLA KV Cache, repeat penalty & suffix speculator history)
    void reset_session() noexcept;
    bool truncate_kv_cache(uint32_t new_seq_len) noexcept;

    uint32_t current_seq_len() const noexcept { return current_seq_len_; }
    uint32_t max_seq_len() const noexcept { return opts_.max_seq_len; }

    // Dieu chinh dong cac tham so Vortex-671B Ultra trong phien chat
    void set_active_routed_topk(int32_t topk) noexcept;
    int32_t active_routed_topk() const noexcept { return opts_.active_routed_topk; }
    void set_lookahead_enabled(bool enabled) noexcept { opts_.enable_lookahead_prefetch = enabled; }
    bool lookahead_enabled() const noexcept { return opts_.enable_lookahead_prefetch; }
    void set_speculative_enabled(bool enabled) noexcept { opts_.enable_speculative = enabled; }
    bool speculative_enabled() const noexcept { return opts_.enable_speculative; }
    void set_spec_max_draft_tokens(int32_t max_draft) noexcept;
    int32_t spec_max_draft_tokens() const noexcept { return opts_.spec_max_draft_tokens; }
    void seed_speculator(const DeepSeekTokenizer& tokenizer) { speculator_.seed_syntax_patterns(tokenizer); }

    // Prefill 1 chuoi token (tu dong chia Chunked Prefill) va tra ve token du doan dau tien
    bool prefill(
        const std::vector<int32_t>&   tokens,
        const DeepSeekSamplingParams& sampling,
        int32_t&                      out_next_token,
        std::string&                  out_error
    );

    // Chay 1 buoc Decode (B = 1) cho token_id va lay mau token tiep theo
    bool decode_step(
        int32_t                       token_id,
        const DeepSeekSamplingParams& sampling,
        int32_t&                      out_next_token,
        std::string&                  out_error
    );

    // Xac nhan song song chuoi ung vien B = 2..6 tokens ([root_tok, draft_1, ..., draft_{B-1}])
    // trong 1 luot quet 61 layers (Top-8 cho b=0, Adaptive Top-4 + Cache Hits cho b>=1,
    // streaming GPU Argmax/Logits cho ca B vi tri + compact_deepseek_mla_kv_cache BitExact)
    bool verify_spec_chain(
        const std::vector<int32_t>&   candidate_chain,
        const DeepSeekSamplingParams& sampling,
        DeepSeekSpecVerifyResult&     out_result,
        std::string&                  out_error
    );

    // Chay tron ven 1 luot hoi-dap (Prefill + Decode / Zero-VRAM Speculative Loop + [PERF])
    bool generate(
        const std::vector<int32_t>&   prompt_tokens,
        const DeepSeekTokenizer&      tokenizer,
        uint32_t                      max_new_tokens,
        const DeepSeekSamplingParams& sampling,
        const TokenCallback&          on_token,
        DeepSeekPerfStats&            out_stats,
        std::string&                  out_error
    );

    const DeepSeekModelIndex&       model_index() const noexcept { return index_; }
    const DeepSeekV3Config&         config() const noexcept { return index_.config; }
    const DeepSeekDetailedPlan&     memory_plan() const noexcept { return plan_; }
    const DeepSeekRuntimeOptions&   options() const noexcept { return opts_; }
    DeepSeekHotLoadStats            hot_load_stats() const noexcept { return hot_weights_.stats(); }
    DeepSeekExpertCacheStats        expert_cache_stats() const noexcept { return expert_cache_.stats(); }
    vortex::moe::MoeIoStats         nvme_io_stats() const noexcept { return streamer_.get_stats(); }
    const DeepSeekPerfStats&        last_perf_stats() const noexcept { return last_stats_; }

private:
    struct BounceSlot {
        uint8_t*                        ptr      = nullptr; // 4096-byte aligned CUDA pinned host memory
        cudaEvent_t                     h2d_done = nullptr;
        bool                            in_use   = false;
        uint64_t                        req_id   = 0ULL;
        uint32_t                        job_idx  = 0U;
        vortex::moe::ExpertBounceLayout layout{};
    };

    // Khe BounceSlot da duoc doc truoc cho tang l + 1 boi Cross-Layer Lookahead Prefetching
    struct PrefetchedBounce {
        uint16_t                        layer_idx  = 0U;
        uint16_t                        expert_id  = 0U;
        uint32_t                        bounce_idx = 0U;
        uint64_t                        req_id     = 0ULL; // 0 neu da hoan tat poll IOCP
        bool                            completed  = false;
        bool                            orphan     = false; // true neu tang l + 1 khong chon -> bo qua khi xong
        vortex::moe::ExpertBounceLayout layout{};
    };

    struct RoutedExpertJob {
        uint16_t             expert_id = 0U;
        std::vector<int32_t> token_indices;
        std::vector<float>   token_weights;
        CachedExpertView     cache_view{};
        bool                 cache_hit = false;
    };

    bool allocate_runtime_buffers(std::string& out_error);
    void free_runtime_buffers() noexcept;
    void drain_prefetched_bounces() noexcept;

    // Nap B hang token_embd tu dia va giai nen sang FP32 tren d_hidden_
    bool embed_tokens(const int32_t* token_ids, int batch_tokens, std::string& out_error);

    // Chay tron ven 61 layers (L0..L2 Dense + L3..L60 MoE chong lap DMA/IOCP + Lookahead)
    bool forward_all_layers(
        int                                       batch_tokens,
        int                                       past_len,
        bool                                      spec_verify_mode,
        const kernels::DeepSeekTreeAttentionMeta* tree_meta,
        std::string&                              out_error
    );

    // Chay 1 lop Dense (L0..L2) voi Staging Double-Buffer (MLA -> Dense FFN)
    bool run_dense_layer(
        uint32_t                                  layer_idx,
        int                                       batch_tokens,
        int                                       past_len,
        const kernels::DeepSeekTreeAttentionMeta* tree_meta,
        std::string&                              out_error
    );

    // Chay 1 lop MoE (L3..L60): MLA + Router + Cross-Layer Lookahead Router (l+1) +
    // Shared Expert + Cache-Aware Adaptive Top-K + Routed Experts (Cache + Lookahead + NVMe IOCP)
    bool run_moe_layer(
        uint32_t                                  layer_idx,
        int                                       batch_tokens,
        int                                       past_len,
        bool                                      spec_verify_mode,
        const kernels::DeepSeekTreeAttentionMeta* tree_meta,
        uint32_t                                  cur_stage_slot,
        bool&                                     next_layer_prestaged,
        uint32_t&                                 next_stage_slot,
        std::string&                              out_error
    );

    // Thuc thi tap Routed Experts cua 1 lop MoE + tieu thu/phat lenh Lookahead Prefetch tang l+1
    bool execute_routed_experts(
        uint32_t                      layer_idx,
        int                           batch_tokens,
        std::vector<RoutedExpertJob>& jobs,
        std::string&                  out_error
    );

    // Cuoi Layer 60: Final RMSNorm -> Stream lat output.weight (724.95 MiB Q6_K) qua
    // ExpertVramRing Double-Buffer -> GPU Argmax / Top-P Sampling (1 vi tri hoac B vi tri song song)
    bool compute_lm_head_and_sample(
        int                           last_token_idx,
        const DeepSeekSamplingParams& sampling,
        int32_t&                      out_token,
        double&                       out_lm_head_ms,
        std::string&                  out_error
    );

    bool compute_lm_head_and_sample_batch(
        int                           batch_tokens,
        const DeepSeekSamplingParams& sampling,
        std::vector<int32_t>&         out_tokens,
        double&                       out_lm_head_ms,
        std::string&                  out_error
    );

    int32_t sample_from_host_logits(
        float*                        logits_row,
        int                           vocab_size,
        const DeepSeekSamplingParams& sampling,
        const std::vector<int32_t>&   extra_recent
    );

    void record_recent_token(int32_t token_id);

    bool                             ready_           = false;
    DeepSeekRuntimeOptions           opts_{};
    DeepSeekModelIndex               index_{};
    DeepSeekDetailedPlan             plan_{};

    DeepSeekNvmeStreamer             streamer_;
    DeepSeekHotWeightsStore          hot_weights_;
    DeepSeekExpertCache              expert_cache_;
    DsExpertVramRing                 expert_ring_;
    kernels::DeepSeekMlaKvCacheView  kv_cache_{};
    kernels::DeepSeekV3LayerKernels  kernels_;
    DeepSeekSuffixSpeculator         speculator_;

    // CUDA Streams & Sync Events
    cudaStream_t                     compute_stream_    = nullptr;
    cudaStream_t                     h2d_hot_stream_    = nullptr;
    cudaStream_t                     h2d_expert_stream_ = nullptr;

    cudaEvent_t                      ev_hot_ready_[2]      = {nullptr, nullptr};
    cudaEvent_t                      ev_hot_consumed_[2]   = {nullptr, nullptr};
    cudaEvent_t                      ev_dense_ffn_ready_   = nullptr;
    cudaEvent_t                      ev_dense_ffn_done_    = nullptr;
    cudaEvent_t                      ev_router_ready_      = nullptr;
    cudaEvent_t                      ev_lm_h2d_done_[2]    = {nullptr, nullptr};
    cudaEvent_t                      ev_lm_comp_done_[2]   = {nullptr, nullptr};

    // Pinned NVMe Bounce Pool (16 x ~14.02 MiB, can chinh 4096 B)
    uint8_t*                         h_bounce_raw_       = nullptr;
    size_t                           bounce_slot_bytes_  = 0U;
    std::vector<BounceSlot>          bounce_slots_;

    // Cross-Layer Lookahead Router Buffers (~30 KiB VRAM) & Bang PrefetchedBounce
    float*                           d_lookahead_norm_      = nullptr; // [hidden_dim]
    float*                           d_lookahead_logits_    = nullptr; // [num_experts]
    int32_t*                         d_lookahead_topk_ids_  = nullptr; // [top_k]
    float*                           d_lookahead_topk_w_    = nullptr; // [top_k]
    int32_t*                         h_lookahead_topk_ids_  = nullptr; // Pinned [top_k]
    float*                           h_lookahead_topk_w_    = nullptr; // Pinned [top_k]
    std::vector<uint16_t>            lookahead_next_eids_;             // Top-K ung vien du kien tang l+1
    std::vector<PrefetchedBounce>    prefetched_bounces_;

    // Activation & Token Embedding & Router/Sampling Buffers
    float*                           d_hidden_           = nullptr; // [max_batch, 7168]
    void*                            d_embd_row_         = nullptr; // 1 hang token_embd quant tren VRAM
    void*                            h_embd_row_pinned_  = nullptr; // 1 hang token_embd pinned tren RAM
    size_t                           embd_row_bytes_     = 0U;

    int32_t*                         h_topk_ids_         = nullptr; // Pinned [max_batch, top_k]
    float*                           h_topk_weights_     = nullptr; // Pinned [max_batch, top_k]
    int32_t*                         d_routed_tok_idx_   = nullptr; // [max_batch]
    float*                           d_routed_tok_w_     = nullptr; // [max_batch]
    int32_t*                         h_routed_tok_idx_   = nullptr; // Pinned [max_batch]
    float*                           h_routed_tok_w_     = nullptr; // Pinned [max_batch]

    // Speculative KV Compaction & Batched LM Head / GPU Argmax Buffers (B <= kDsMaxSpecVerifyBatch)
    int32_t*                         d_spec_accepted_nodes_ = nullptr; // [kDsMaxSpecVerifyBatch]
    int32_t*                         h_spec_accepted_nodes_ = nullptr; // Pinned [kDsMaxSpecVerifyBatch]
    float*                           d_logits_              = nullptr; // [kDsMaxSpecVerifyBatch, vocab_size]
    float*                           h_logits_              = nullptr; // Pinned [kDsMaxSpecVerifyBatch, vocab_size]
    int32_t*                         d_argmax_idx_          = nullptr; // [kDsMaxSpecVerifyBatch]
    float*                           d_argmax_val_          = nullptr; // [kDsMaxSpecVerifyBatch]
    int32_t*                         h_argmax_idx_          = nullptr; // Pinned [kDsMaxSpecVerifyBatch]

    uint32_t                         ring_cursor_        = 0U;
    uint32_t                         current_seq_len_    = 0U;
    std::vector<int32_t>             recent_tokens_;
    std::mt19937_64                  rng_;
    uint64_t                         rng_seed_loaded_    = 0ULL;

    // Bo dem noi bo cho Telemetry Vortex-671B Ultra
    uint64_t                         total_lookahead_prefetched_    = 0ULL;
    uint64_t                         total_lookahead_hits_          = 0ULL;
    uint64_t                         total_experts_pruned_adaptive_ = 0ULL;

    DeepSeekPerfStats                last_stats_{};
};

} // namespace vortex::deepseek
