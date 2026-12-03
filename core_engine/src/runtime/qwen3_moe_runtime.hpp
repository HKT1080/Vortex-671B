#pragma once

#include "io/gguf_split_loader.hpp"
#include "memory/expert_cache_manager.hpp"
#include "memory/moe_memory_planner.hpp"
#include "runtime/qwen3_draft_engine.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vortex::moe {

struct RuntimeConfig {
    MemoryPlanOptions memory_opts{};
    int               max_batch_tokens        = 128;   // Kich thuoc chunk toi da cho Prefill / Tree (<= 256)
    bool              freeze_cache_on_prefill = true;  // Chong troi hot experts khi prefill nhieu token
    bool              verbose_init            = true;
};

struct SamplingParams {
    float    temperature    = 0.7f;  // <= 0.0f -> Greedy argmax
    float    top_p          = 0.8f;
    int32_t  top_k          = 20;
    float    repeat_penalty = 1.05f;
    int32_t  repeat_last_n  = 64;
    uint64_t seed           = 42ULL;
};

struct StepTiming {
    double   total_ms             = 0.0;
    double   lm_head_ms           = 0.0;
    uint32_t tokens_processed     = 0U;
    uint32_t unique_experts       = 0U;
    uint32_t cache_hits           = 0U;
    uint32_t cache_misses         = 0U;
    uint32_t skipped_tail_experts = 0U;
};

struct SpecVerifyResult {
    std::vector<int32_t> accepted_nodes;        // Chi so nut trong cay duoc giu lai KV (luon bat dau tu 0, tang dan)
    std::vector<int32_t> emitted_tokens;        // Cac token moi phat ra trong pass nay (draft chap nhan + bonus)
    int                  target_base_past_len = 0;  // past_len cua Target truoc pass verify de truyen vao commit_accepted_tree_nodes
    int32_t              next_root_token      = -1; // Token cuoi cung da phat nhung chua nap KV (-1 neu gap stop)
    int                  draft_accepted       = 0;  // So token nhap duoc chap nhan (0 .. depth)
    bool                 hit_stop_token       = false;
    StepTiming           timing{};
};

// Engine suy luan 94-layer day du cho Qwen3-235B-A22B (Direct GGUF Split + TinyLFU Cache + Hit-First Pipeline)
// Dung Pimpl de cac app .cpp thuan khong phu thuoc header CUDA/cuBLAS.
class Qwen3MoeRuntime {
public:
    Qwen3MoeRuntime();
    ~Qwen3MoeRuntime();

    Qwen3MoeRuntime(const Qwen3MoeRuntime&) = delete;
    Qwen3MoeRuntime& operator=(const Qwen3MoeRuntime&) = delete;
    Qwen3MoeRuntime(Qwen3MoeRuntime&&) noexcept;
    Qwen3MoeRuntime& operator=(Qwen3MoeRuntime&&) noexcept;

    bool init(const std::string& model_path, const RuntimeConfig& cfg, std::string& out_error);
    void shutdown() noexcept;
    bool is_initialized() const noexcept;

    // Xoa trang thai KV Cache de bat dau hoi thoai moi (giu nguyen Weights + Expert Cache!)
    void reset_kv_cache() noexcept;

    // Prefill chuoi prompt (tu dong chia chunk <= max_batch_tokens), tra ve logits [vocab_size] cua token cuoi
    bool prefill(
        const std::vector<int32_t>& prompt_tokens,
        std::vector<float>&         out_last_logits,
        std::string&                out_error,
        StepTiming*                 out_timing = nullptr
    );

    // Decode 1 token (B = 1): Hit-First Pipeline + Async NVMe + Double-Buffered Pinned LM Head
    bool decode_step(
        int32_t             token_id,
        std::vector<float>& out_logits,
        std::string&        out_error,
        StepTiming*         out_timing = nullptr
    );

    // Chay 94 layer cho B nut cay Speculative va tra ve toan bo mang logits [B * vocab_size]
    bool verify_tree_step(
        const std::vector<int32_t>&  token_ids,
        const std::vector<int32_t>&  pos_ids,
        const std::vector<uint64_t>& tree_mask_words,
        std::vector<float>&          out_all_logits,
        std::string&                 out_error,
        StepTiming*                  out_timing = nullptr
    );

    // Kiem duyet tron goi CompactSpecTree voi GPU-side Streaming Top-32 + Exact LogSumExp:
    //   - Tach biet past_len giua Target (235B) va Draft (1.7B): tu tinh pos_ids tu past_len hien tai cua Target.
    //   - Hoc TinyLFU/SLRU tren nut goc b == 0 (100% Top-8) va truc Spine chinh (b <= 4 voi rank < 4);
    //     Read-Only Speculative Cache Lookup cho cac nut/duoi xa (chong o nhiem TinyLFU).
    //   - Per-Token Adaptive Top-K Expert Pruning cho nut nhap b >= 1: luon giu Top-K (rank < spec_draft_topk)
    //     va moi Cache Hit; chi bo qua duoi bi NVMe Miss va chuan hoa tong trong so ve 1.0f cho tung nut b >= 1.
    //   - Khong tu dong commit KV Cache; caller goi commit_accepted_tree_nodes(out_result.target_base_past_len, ...).
    bool verify_compact_tree(
        const CompactSpecTree&      tree,
        const std::vector<int32_t>& recent_tokens,
        const SamplingParams&       sampling,
        float                       accept_ratio,
        int32_t                     stop_eos_id,
        int32_t                     stop_im_end_id,
        int32_t                     stop_eot_id,
        int                         max_emit_tokens,
        uint64_t&                   rng_state,
        SpecVerifyResult&           out_result,
        std::string&                out_error,
        int                         spec_draft_topk = 4
    );

    // Nen KV Cache FP8 in-place theo duong di duoc chap nhan va cap nhat past_len_ = base_past_len + accepted.size()
    bool commit_accepted_tree_nodes(
        int                         base_past_len,
        const std::vector<int32_t>& accepted_nodes,
        std::string&                out_error
    );

    // Bo chon mau CPU nhanh (Greedy / Top-K + Top-P + Repetition Penalty)
    static int32_t sample_next_token(
        const std::vector<float>&   logits,
        const std::vector<int32_t>& recent_tokens,
        const SamplingParams&       params,
        uint64_t&                   rng_state
    );

    const MoeModelIndex&     model_index() const noexcept;
    const Qwen3MoeConfig&    config() const noexcept;
    const MemoryPlanDetails& plan_details() const noexcept;
    int                      past_len() const noexcept;
    int                      max_seq_len() const noexcept;

    ExpertCacheStats         cache_stats() const noexcept;
    MoeIoStats               io_stats() const noexcept;
    void                     reset_perf_counters() noexcept;
    uint32_t                 cache_resident_count() const noexcept;
    uint32_t                 cache_total_slots() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::moe
