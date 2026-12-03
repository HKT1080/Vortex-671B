#include "runtime/qwen3_moe_runtime.hpp"

#include "io/moe_nvme_streamer.hpp"
#include "kernels/qwen3_moe_kernels.hpp"
#include "memory/expert_vram_ring.hpp"
#include "memory/static_hot_weights.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace vortex::moe {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double   kMiB                        = 1024.0 * 1024.0;
constexpr double   kGiB                        = 1024.0 * 1024.0 * 1024.0;
constexpr uint32_t kMaxEmbdRamCacheEntries     = 4096U;    // ~9.4 MiB RAM cho 4096 token hay dung nhat
constexpr size_t   kLogitsDevBufFloats         = 524288ULL; // 2.0 MiB VRAM cho LM Head output buffer

// Cho phep hoc TinyLFU/SLRU tren truc Spine chinh b <= 4 voi Top-4 (rank < 4)
constexpr int      kSpecCacheUpdateMaxNodeIdx  = 4;
constexpr int      kSpecCacheUpdateMaxRank     = 4;

// Cross-Layer Lookahead Expert Prefetching (kieu MoE-Infinity)
constexpr int      kLookaheadMaxTokens         = 4;        // Du doan tu toi da 4 nut dau (b = 0..3)
constexpr size_t   kLookaheadPrefetchTopK      = 4ULL;     // Doc truoc Top-4 experts manh nhat cua layer l + 1
constexpr float    kQwen3RmsEps                = 1e-6f;

inline constexpr int kVerifyTopK               = 32;
inline constexpr int kMaxNodeChildren          = 8;
inline constexpr int kLmSubBlocks              = 8;
inline constexpr int kMaxPenaltyToks           = 128;

constexpr uint32_t pack_expert_id(uint16_t layer_idx, uint16_t expert_id) noexcept {
    return (static_cast<uint32_t>(layer_idx) << 16U) | static_cast<uint32_t>(expert_id);
}

// ============================================================================
// GPU Streaming Top-32 + Exact LogSumExp cho Speculative Tree Verification
// (Chi D2H ~5 KiB cho B=16 nut thay vi 10-20 MiB full logits!)
// ============================================================================

struct LmSubBlockSummary {
    float   block_max;
    float   block_sum_exp;
    int32_t top_ids[kVerifyTopK];
    float   top_vals[kVerifyTopK];
};

struct TreeNodeLogitsSummary {
    float   max_logit;
    float   sum_exp;
    int32_t top_ids[kVerifyTopK];
    float   top_vals[kVerifyTopK];
    float   child_logits[kMaxNodeChildren];
};

__device__ __forceinline__ float rt_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    return v;
}

__device__ __forceinline__ float rt_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
    return v;
}

__device__ __forceinline__ float rt_block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = rt_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = rt_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float rt_block_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = rt_warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : -FLT_MAX;
    if (warp == 0) {
        out = rt_warp_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__global__ void init_tree_summary_kernel(TreeNodeLogitsSummary* __restrict__ summaries, int batch_tokens) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_tokens) return;
    summaries[b].max_logit = -FLT_MAX;
    summaries[b].sum_exp   = 0.0f;
    for (int k = 0; k < kVerifyTopK; ++k) {
        summaries[b].top_ids[k]  = -1;
        summaries[b].top_vals[k] = -FLT_MAX;
    }
    for (int c = 0; c < kMaxNodeChildren; ++c) {
        summaries[b].child_logits[c] = -FLT_MAX;
    }
}

__global__ void apply_repeat_penalty_chunk_kernel(
    float* __restrict__         d_logits_buf, // [B, chunk_rows]
    int                         chunk_rows,
    int                         row_start,
    const int32_t* __restrict__ d_penalty_toks,
    int                         num_penalty_toks,
    float                       repeat_penalty
) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_penalty_toks) return;

    const int32_t tok = d_penalty_toks[i];
    if (tok >= row_start && tok < row_start + chunk_rows) {
        const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(chunk_rows)
                         + static_cast<size_t>(tok - row_start);
        const float v = d_logits_buf[idx];
        d_logits_buf[idx] = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
    }
}

__global__ void lm_chunk_reduce_stage1_kernel(
    const float* __restrict__      d_logits_buf, // [B, chunk_rows]
    int                            chunk_rows,
    int                            row_start,
    LmSubBlockSummary* __restrict__ out_subs     // [B, kLmSubBlocks]
) {
    __shared__ float   smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float   s_picked_v[kVerifyTopK];
    __shared__ int32_t s_picked_i[kVerifyTopK];

    const int sub  = blockIdx.x; // 0..kLmSubBlocks-1
    const int b    = blockIdx.y; // 0..B-1
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int sub_len = (chunk_rows + kLmSubBlocks - 1) / kLmSubBlocks;
    const int start   = sub * sub_len;
    const int end     = min(chunk_rows, start + sub_len);

    LmSubBlockSummary& dst = out_subs[b * kLmSubBlocks + sub];
    if (start >= end) {
        if (tid == 0) {
            dst.block_max     = -FLT_MAX;
            dst.block_sum_exp = 0.0f;
            for (int k = 0; k < kVerifyTopK; ++k) {
                dst.top_ids[k]  = -1;
                dst.top_vals[k] = -FLT_MAX;
            }
        }
        return;
    }

    const float* row = d_logits_buf + static_cast<size_t>(b) * static_cast<size_t>(chunk_rows);

    // 1. Sub-block max
    float local_max = -FLT_MAX;
    for (int i = start + tid; i < end; i += blockDim.x) {
        local_max = fmaxf(local_max, row[i]);
    }
    const float b_max = rt_block_max_256(local_max, smem_v);

    // 2. Sub-block sum_exp
    float local_sum = 0.0f;
    for (int i = start + tid; i < end; i += blockDim.x) {
        local_sum += expf(row[i] - b_max);
    }
    const float b_sum = rt_block_sum_256(local_sum, smem_v);

    // 3. Exact sub-block Top-32
    for (int k = 0; k < kVerifyTopK; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = -1;
        for (int i = start + tid; i < end; i += blockDim.x) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (i == s_picked_i[p]) { taken = true; break; }
            }
            if (!taken) {
                const float v = row[i];
                if (v > bv) {
                    bv = v;
                    bi = i;
                }
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp] = bv;
            smem_i[warp] = bi;
        }
        __syncthreads();

        if (warp == 0) {
            float   wv = (lane < 8) ? smem_v[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? smem_i[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFU, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_picked_v[k] = wv;
                s_picked_i[k] = wi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        dst.block_max     = b_max;
        dst.block_sum_exp = b_sum;
        for (int k = 0; k < kVerifyTopK; ++k) {
            const int32_t li = s_picked_i[k];
            dst.top_ids[k]  = (li >= 0) ? (row_start + li) : -1;
            dst.top_vals[k] = s_picked_v[k];
        }
    }
}

__global__ void lm_chunk_merge_stage2_kernel(
    const LmSubBlockSummary* __restrict__ subs,          // [B, kLmSubBlocks]
    const float* __restrict__             d_logits_buf,  // [B, chunk_rows]
    int                                   chunk_rows,
    int                                   row_start,
    const int32_t* __restrict__           d_child_toks,  // [B, kMaxNodeChildren]
    const int32_t* __restrict__           d_child_cnts,  // [B]
    TreeNodeLogitsSummary* __restrict__   summaries      // [B]
) {
    const int b = blockIdx.x;
    if (threadIdx.x != 0) return;

    TreeNodeLogitsSummary& acc = summaries[b];

    // 1. Gop online LogSumExp va Top-32 tu 8 sub-blocks
    for (int s = 0; s < kLmSubBlocks; ++s) {
        const LmSubBlockSummary& sub = subs[b * kLmSubBlocks + s];
        if (sub.block_sum_exp > 0.0f) {
            const float new_max = fmaxf(acc.max_logit, sub.block_max);
            float new_sum = 0.0f;
            if (acc.sum_exp > 0.0f) new_sum += acc.sum_exp * expf(acc.max_logit - new_max);
            new_sum += sub.block_sum_exp * expf(sub.block_max - new_max);
            acc.max_logit = new_max;
            acc.sum_exp   = new_sum;
        }

        for (int j = 0; j < kVerifyTopK; ++j) {
            const int32_t id = sub.top_ids[j];
            if (id < 0) break;
            const float v = sub.top_vals[j];
            if (v > acc.top_vals[kVerifyTopK - 1]) {
                int pos = kVerifyTopK - 1;
                while (pos > 0 && v > acc.top_vals[pos - 1]) {
                    acc.top_vals[pos] = acc.top_vals[pos - 1];
                    acc.top_ids[pos]  = acc.top_ids[pos - 1];
                    --pos;
                }
                acc.top_vals[pos] = v;
                acc.top_ids[pos]  = id;
            }
        }
    }

    // 2. Trich xuat chinh xac logit cua cac nhanh con nam trong chunk hien tai
    const int n_ch = d_child_cnts[b];
    const float* row = d_logits_buf + static_cast<size_t>(b) * static_cast<size_t>(chunk_rows);
    for (int c = 0; c < n_ch; ++c) {
        const int32_t ctok = d_child_toks[b * kMaxNodeChildren + c];
        if (ctok >= row_start && ctok < row_start + chunk_rows) {
            acc.child_logits[c] = row[ctok - row_start];
        }
    }
}

// Quan ly Pinned Bounce Slots co bao ve bang cudaEvent_t tren h2d_stream:
// Dam bao khong tai su dung bounce slot cho NVMe DirectIO hoac Pageable Copy truoc khi DMA H2D xong.
class BounceSlotTracker {
public:
    bool init(uint32_t num_slots) {
        destroy();
        events_.assign(num_slots, nullptr);
        recorded_.assign(num_slots, false);
        for (uint32_t i = 0U; i < num_slots; ++i) {
            if (cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
            available_.push_back(i);
        }
        return true;
    }

    void destroy() noexcept {
        for (auto& ev : events_) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        events_.clear();
        recorded_.clear();
        available_.clear();
    }

    ~BounceSlotTracker() { destroy(); }

    size_t available_count() const noexcept { return available_.size(); }

    uint32_t acquire() {
        const size_t n = available_.size();
        for (size_t i = 0ULL; i < n; ++i) {
            const uint32_t idx = available_.front();
            available_.pop_front();
            if (!recorded_[idx] || cudaEventQuery(events_[idx]) == cudaSuccess) {
                recorded_[idx] = false;
                return idx;
            }
            available_.push_back(idx);
        }

        const uint32_t idx = available_.front();
        available_.pop_front();
        if (recorded_[idx]) {
            cudaEventSynchronize(events_[idx]);
            recorded_[idx] = false;
        }
        return idx;
    }

    // Khong chan: chi cap khe cho Lookahead Prefetch khi con du >= min_keep_available khe va H2D da xong
    bool try_acquire_ready(uint32_t& out_slot, size_t min_keep_available = 2ULL) {
        if (available_.size() <= min_keep_available) {
            return false;
        }
        const size_t n = available_.size();
        for (size_t i = 0ULL; i < n; ++i) {
            const uint32_t idx = available_.front();
            available_.pop_front();
            if (!recorded_[idx] || cudaEventQuery(events_[idx]) == cudaSuccess) {
                recorded_[idx] = false;
                out_slot = idx;
                return true;
            }
            available_.push_back(idx);
        }
        return false;
    }

    void release_after_h2d(uint32_t slot_idx, cudaStream_t h2d_stream) noexcept {
        cudaEventRecord(events_[slot_idx], h2d_stream);
        recorded_[slot_idx] = true;
        available_.push_back(slot_idx);
    }

    void release_immediate(uint32_t slot_idx) noexcept {
        recorded_[slot_idx] = false;
        available_.push_back(slot_idx);
    }

private:
    std::vector<cudaEvent_t> events_;
    std::vector<bool>        recorded_;
    std::deque<uint32_t>     available_;
};

// Cache RAM nho cho cac dong token_embd da doc (tranh doc lap tu NVMe voi token pho bien)
class TokenEmbeddingRamCache {
public:
    void init(size_t row_bytes, uint32_t max_entries = kMaxEmbdRamCacheEntries) {
        clear();
        row_bytes_   = row_bytes;
        max_entries_ = max_entries;
        storage_.resize(static_cast<size_t>(max_entries_) * row_bytes_);
        slot_to_tok_.assign(max_entries_, -1);
        tok_to_slot_.reserve(static_cast<size_t>(max_entries_) * 2ULL);
        next_evict_ = 0U;
    }

    void clear() noexcept {
        tok_to_slot_.clear();
        slot_to_tok_.clear();
        storage_.clear();
        row_bytes_   = 0ULL;
        max_entries_ = 0U;
        next_evict_  = 0U;
    }

    bool fetch_row(
        int32_t               token_id,
        const GgufTensorSpan& embd_span,
        IMoeNvmeStreamer&     streamer,
        uint8_t*              dst_row
    ) {
        const auto it = tok_to_slot_.find(token_id);
        if (it != tok_to_slot_.end()) {
            std::memcpy(dst_row, storage_.data() + static_cast<size_t>(it->second) * row_bytes_, row_bytes_);
            return true;
        }

        const uint64_t rel_off = static_cast<uint64_t>(token_id) * static_cast<uint64_t>(row_bytes_);
        if (!streamer.read_span_sync(embd_span, rel_off, row_bytes_, dst_row)) {
            return false;
        }

        if (max_entries_ > 0U) {
            const uint32_t slot = next_evict_;
            next_evict_ = (next_evict_ + 1U) % max_entries_;
            const int32_t old_tok = slot_to_tok_[slot];
            if (old_tok >= 0) {
                tok_to_slot_.erase(old_tok);
            }
            std::memcpy(storage_.data() + static_cast<size_t>(slot) * row_bytes_, dst_row, row_bytes_);
            slot_to_tok_[slot]     = token_id;
            tok_to_slot_[token_id] = slot;
        }
        return true;
    }

private:
    size_t                                row_bytes_   = 0ULL;
    uint32_t                              max_entries_ = 0U;
    uint32_t                              next_evict_  = 0U;
    std::vector<uint8_t>                  storage_;
    std::vector<int32_t>                  slot_to_tok_;
    std::unordered_map<int32_t, uint32_t> tok_to_slot_;
};

// Muc doc truoc lien tang nam tren Pinned Bounce Pool (duoc cap nhat khi IOCP hoan tat)
struct PrefetchBounceEntry {
    uint32_t           packed_key    = 0U;
    uint16_t           layer_idx     = 0U;
    uint16_t           expert_id     = 0U;
    uint32_t           bounce_slot   = 0U;
    ExpertKey          key{};
    ExpertBounceLayout bounce_layout{};
    bool               discard       = false;
};

uint64_t xorshift64star(uint64_t& state) noexcept {
    if (state == 0ULL) state = 0x9E3779B97F4A7C15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
}

double rand_uniform_01(uint64_t& state) noexcept {
    return static_cast<double>(xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0);
}

bool cuda_ok(cudaError_t err, const char* what, std::string& out_error) {
    if (err == cudaSuccess) return true;
    std::ostringstream oss;
    oss << what << " that bai: " << cudaGetErrorString(err);
    out_error = oss.str();
    return false;
}

} // namespace

// ============================================================================
// Qwen3MoeRuntime::Impl
// ============================================================================

struct Qwen3MoeRuntime::Impl {
    bool                                         initialized      = false;
    RuntimeConfig                                rt_cfg{};
    MoeModelIndex                                index{};
    MemoryPlanDetails                            plan_details{};

    MoeNvmeStreamer                              streamer;
    StaticHotWeightsStore                        hot_store;
    ExpertCacheManager                           cache;
    ExpertVramRing                               vram_ring;
    kernels::Qwen3MoeLayerKernels                layer_kernels;
    BounceSlotTracker                            bounce_tracker;
    TokenEmbeddingRamCache                       embd_cache;

    kernels::Qwen3Fp8KvCacheView                 kv_cache{};
    int                                          past_len         = 0;
    int                                          max_batch        = 128;
    size_t                                       embd_row_bytes   = 0ULL;
    size_t                                       lm_row_bytes     = 0ULL;

    // Cross-Layer Lookahead PrefetchedBounceCache (xoa bo 94 Per-Layer NVMe Barriers)
    std::unordered_map<uint32_t, PrefetchBounceEntry> prefetched_ready;    // packed_key -> completed bounce slot
    std::unordered_map<uint64_t, PrefetchBounceEntry> prefetched_inflight; // req_id -> in-flight NVMe read
    size_t                                            discard_inflight_cnt = 0ULL;
    bool                                              lookahead_valid      = false;
    int                                               lookahead_batch      = 0;
    uint32_t                                          lookahead_target_l   = 0U;
    std::vector<uint16_t>                             lookahead_candidates;
    size_t                                            lookahead_next_idx   = 0ULL;

    // Streams & Events (quan ly dong bo 2 chieu H2D <-> Compute)
    cudaStream_t                                 h2d_stream       = nullptr;
    cudaStream_t                                 compute_stream   = nullptr;
    cudaEvent_t                                  router_done_ev   = nullptr;
    cudaEvent_t                                  lm_ring_ready_ev = nullptr;
    std::array<cudaEvent_t, 2>                   attn_h2d_done{nullptr, nullptr};
    std::array<cudaEvent_t, 2>                   attn_comp_done{nullptr, nullptr};
    std::array<cudaEvent_t, 2>                   lm_h2d_done{nullptr, nullptr};
    std::array<cudaEvent_t, 2>                   lm_comp_done{nullptr, nullptr};

    // Device Buffers
    float*                                       d_hidden           = nullptr; // [max_batch, H]
    uint8_t*                                     d_embd_raw         = nullptr; // [max_batch, embd_row_bytes]
    float*                                       d_logits_buf       = nullptr; // [kLogitsDevBufFloats] (2.0 MiB)
    int32_t*                                     d_grouped_tidx     = nullptr; // [max_batch * top_k]
    float*                                       d_grouped_tw       = nullptr; // [max_batch * top_k]
    int32_t*                                     d_tree_pos_ids     = nullptr; // [max_batch]
    uint64_t*                                    d_tree_mask        = nullptr; // [max_batch * 4]
    int32_t*                                     d_kv_accepted      = nullptr; // [max_batch]
    LmSubBlockSummary*                           d_lm_sub_summary   = nullptr; // [max_batch * kLmSubBlocks]
    TreeNodeLogitsSummary*                       d_tree_summary     = nullptr; // [max_batch]
    int32_t*                                     d_child_toks       = nullptr; // [max_batch * kMaxNodeChildren]
    int32_t*                                     d_child_cnts       = nullptr; // [max_batch]
    int32_t*                                     d_penalty_toks     = nullptr; // [kMaxPenaltyToks]
    float*                                       d_lookahead_norm   = nullptr; // [kLookaheadMaxTokens, H]
    float*                                       d_lookahead_logits = nullptr; // [kLookaheadMaxTokens, num_experts]
    int32_t*                                     d_lookahead_ids    = nullptr; // [kLookaheadMaxTokens, top_k]
    float*                                       d_lookahead_w      = nullptr; // [kLookaheadMaxTokens, top_k]

    // Pinned Host Buffers
    uint8_t*                                     h_embd_raw_pin      = nullptr;
    int32_t*                                     h_topk_ids_pin      = nullptr;
    float*                                       h_topk_w_pin        = nullptr;
    int32_t*                                     h_grp_tidx_pin      = nullptr;
    float*                                       h_grp_tw_pin        = nullptr;
    float*                                       h_logits_1tok_pin   = nullptr;
    TreeNodeLogitsSummary*                       h_tree_summary_pin  = nullptr;
    int32_t*                                     h_lookahead_ids_pin = nullptr;
    float*                                       h_lookahead_w_pin   = nullptr;

    // ------------------------------------------------------------------------
    // Quan ly PrefetchedBounceCache (an toan 100% voi Windows IOCP & BounceSlotTracker)
    // ------------------------------------------------------------------------

    bool has_inflight_prefetch(uint32_t pk) const noexcept {
        for (const auto& kv : prefetched_inflight) {
            if (!kv.second.discard && kv.second.packed_key == pk) {
                return true;
            }
        }
        return false;
    }

    bool claim_ready_prefetch(uint32_t pk, PrefetchBounceEntry& out_entry) {
        const auto it = prefetched_ready.find(pk);
        if (it == prefetched_ready.end()) return false;
        out_entry = it->second;
        prefetched_ready.erase(it);
        return true;
    }

    bool claim_inflight_prefetch(uint32_t pk, uint64_t& out_req_id, PrefetchBounceEntry& out_entry) {
        for (auto it = prefetched_inflight.begin(); it != prefetched_inflight.end(); ++it) {
            if (!it->second.discard && it->second.packed_key == pk) {
                out_req_id = it->first;
                out_entry  = it->second;
                prefetched_inflight.erase(it);
                return true;
            }
        }
        return false;
    }

    // Giai phong toan bo prefetch thua cua cac layer <= current_layer_idx (khong dung toi)
    void discard_unused_prefetches_up_to(uint32_t current_layer_idx) noexcept {
        for (auto it = prefetched_ready.begin(); it != prefetched_ready.end();) {
            if (it->second.layer_idx <= current_layer_idx) {
                bounce_tracker.release_immediate(it->second.bounce_slot);
                it = prefetched_ready.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& kv : prefetched_inflight) {
            if (!kv.second.discard && kv.second.layer_idx <= current_layer_idx) {
                kv.second.discard = true;
                ++discard_inflight_cnt;
            }
        }
    }

    // Xu ly 1 completion tu poll_completed neu no thuoc ve prefetched_inflight
    bool handle_prefetch_completion(uint64_t done_req) {
        const auto it = prefetched_inflight.find(done_req);
        if (it == prefetched_inflight.end()) return false;
        const PrefetchBounceEntry pe = it->second;
        prefetched_inflight.erase(it);
        if (pe.discard) {
            if (discard_inflight_cnt > 0ULL) --discard_inflight_cnt;
            bounce_tracker.release_immediate(pe.bounce_slot);
        } else {
            const auto ins = prefetched_ready.emplace(pe.packed_key, pe);
            if (!ins.second) {
                bounce_tracker.release_immediate(pe.bounce_slot);
            }
        }
        return true;
    }

    // Thu hoi cac prefetch da bi danh dau discard (tranh giu khe bounce qua nhieu layer)
    void drain_discarded_prefetches() noexcept {
        while (discard_inflight_cnt > 0ULL) {
            uint64_t  done_req = 0ULL;
            ExpertKey done_key{};
            if (!streamer.poll_completed(done_req, done_key, 15000U)) {
                break;
            }
            handle_prefetch_completion(done_req);
        }
    }

    // Thu hoi toan bo PrefetchedBounceCache o cuoi luot forward / truoc reset / truoc shutdown
    void drain_all_prefetches() noexcept {
        for (const auto& kv : prefetched_ready) {
            bounce_tracker.release_immediate(kv.second.bounce_slot);
        }
        prefetched_ready.clear();

        for (auto& kv : prefetched_inflight) {
            if (!kv.second.discard) {
                kv.second.discard = true;
                ++discard_inflight_cnt;
            }
        }
        while (!prefetched_inflight.empty()) {
            uint64_t  done_req = 0ULL;
            ExpertKey done_key{};
            if (!streamer.poll_completed(done_req, done_key, 15000U)) {
                break;
            }
            handle_prefetch_completion(done_req);
        }
        discard_inflight_cnt = 0ULL;
        lookahead_valid      = false;
        lookahead_batch      = 0;
        lookahead_candidates.clear();
        lookahead_next_idx   = 0ULL;
    }

    // Xep hang Top-4 ung vien manh nhat cho layer l + 1 tu ket qua Lookahead Router tren CPU
    void build_lookahead_candidates() {
        lookahead_candidates.clear();
        lookahead_next_idx = 0ULL;
        if (!lookahead_valid || lookahead_batch <= 0 || lookahead_target_l >= index.config.num_layers) {
            return;
        }

        const uint32_t num_exp = std::min<uint32_t>(index.config.num_experts, 256U);
        const uint32_t top_k   = index.config.top_k_experts;

        std::array<float, 256> scores{};
        for (int b = 0; b < lookahead_batch; ++b) {
            const float node_boost = (b == 0) ? 1.5f : 1.0f;
            for (uint32_t k = 0U; k < top_k; ++k) {
                const size_t   idx = static_cast<size_t>(b) * top_k + k;
                const uint32_t eid = static_cast<uint32_t>(h_lookahead_ids_pin[idx]);
                if (eid < num_exp) {
                    const float s = h_lookahead_w_pin[idx] * node_boost;
                    if (s > scores[eid]) {
                        scores[eid] = s;
                    }
                }
            }
        }

        std::array<std::pair<float, uint16_t>, 256> ranked{};
        size_t n_ranked = 0ULL;
        for (uint32_t e = 0U; e < num_exp; ++e) {
            if (scores[e] > 0.0f) {
                ranked[n_ranked++] = {scores[e], static_cast<uint16_t>(e)};
            }
        }

        const size_t keep = std::min<size_t>(n_ranked, kLookaheadPrefetchTopK);
        if (keep > 0ULL) {
            std::partial_sort(
                ranked.begin(),
                ranked.begin() + static_cast<std::ptrdiff_t>(keep),
                ranked.begin() + static_cast<std::ptrdiff_t>(n_ranked),
                [](const auto& a, const auto& b) { return a.first > b.first; }
            );
            lookahead_candidates.reserve(keep);
            for (size_t i = 0ULL; i < keep; ++i) {
                lookahead_candidates.push_back(ranked[i].second);
            }
        }
    }

    // Phat lenh doc truoc NVMe cho Top-4 experts Cache Miss cua layer l + 1 vao khe bounce ranh
    void submit_lookahead_prefetches(size_t current_pending_misses) {
        if (!lookahead_valid ||
            lookahead_target_l >= index.config.num_layers ||
            lookahead_next_idx >= lookahead_candidates.size()) {
            return;
        }

        const uint32_t total_bounce = cache.bounce_pool().num_slots();
        const uint32_t max_inflight = std::min<uint32_t>(
            (total_bounce > 2U) ? (total_bounce - 2U) : 1U,
            MoeNvmeStreamer::kMaxInFlightExperts
        );

        while (lookahead_next_idx < lookahead_candidates.size()) {
            if (current_pending_misses + prefetched_inflight.size() >= max_inflight) {
                break;
            }

            const uint16_t next_l = static_cast<uint16_t>(lookahead_target_l);
            const uint16_t eid    = lookahead_candidates[lookahead_next_idx];
            const uint32_t pk     = pack_expert_id(next_l, eid);

            if (prefetched_ready.find(pk) != prefetched_ready.end() || has_inflight_prefetch(pk)) {
                ++lookahead_next_idx;
                continue;
            }

            const ExpertKey key{next_l, eid};
            CachedExpertView view{};
            if (cache.lookup_and_pin_readonly(key, view)) {
                cache.unpin(view.pin_handle);
                ++lookahead_next_idx;
                continue;
            }

            uint32_t bslot = 0U;
            if (!bounce_tracker.try_acquire_ready(bslot, 2ULL)) {
                break;
            }

            ExpertBounceLayout bl{};
            const uint64_t req_id = streamer.submit_expert_async(
                key,
                cache.bounce_pool().slot_ptr(bslot),
                cache.bounce_pool().slot_bytes(),
                bl
            );
            if (req_id == 0ULL) {
                bounce_tracker.release_immediate(bslot);
                break;
            }

            prefetched_inflight.emplace(req_id, PrefetchBounceEntry{
                pk, next_l, eid, bslot, key, bl, false
            });
            ++lookahead_next_idx;
        }
    }

    void shutdown_all() noexcept {
        drain_all_prefetches();

        if (h2d_stream != nullptr)     cudaStreamSynchronize(h2d_stream);
        if (compute_stream != nullptr) cudaStreamSynchronize(compute_stream);

        if (vram_ring.is_allocated()) {
            vram_ring.release_all_cache_pins(&cache);
        }

        auto destroy_ev = [](cudaEvent_t& ev) noexcept {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        };
        destroy_ev(router_done_ev);
        destroy_ev(lm_ring_ready_ev);
        for (int i = 0; i < 2; ++i) {
            destroy_ev(attn_h2d_done[i]);
            destroy_ev(attn_comp_done[i]);
            destroy_ev(lm_h2d_done[i]);
            destroy_ev(lm_comp_done[i]);
        }

        bounce_tracker.destroy();

        if (h2d_stream != nullptr) {
            cudaStreamDestroy(h2d_stream);
            h2d_stream = nullptr;
        }
        if (compute_stream != nullptr) {
            cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }

        auto free_dev = [](auto*& p) noexcept {
            if (p != nullptr) {
                cudaFree(p);
                p = nullptr;
            }
        };
        free_dev(d_hidden);
        free_dev(d_embd_raw);
        free_dev(d_logits_buf);
        free_dev(d_grouped_tidx);
        free_dev(d_grouped_tw);
        free_dev(d_tree_pos_ids);
        free_dev(d_tree_mask);
        free_dev(d_kv_accepted);
        free_dev(d_lm_sub_summary);
        free_dev(d_tree_summary);
        free_dev(d_child_toks);
        free_dev(d_child_cnts);
        free_dev(d_penalty_toks);
        free_dev(d_lookahead_norm);
        free_dev(d_lookahead_logits);
        free_dev(d_lookahead_ids);
        free_dev(d_lookahead_w);
        free_dev(kv_cache.k_cache);
        free_dev(kv_cache.v_cache);
        free_dev(kv_cache.k_scales);
        free_dev(kv_cache.v_scales);
        kv_cache = kernels::Qwen3Fp8KvCacheView{};

        auto free_host = [](auto*& p) noexcept {
            if (p != nullptr) {
                cudaFreeHost(p);
                p = nullptr;
            }
        };
        free_host(h_embd_raw_pin);
        free_host(h_topk_ids_pin);
        free_host(h_topk_w_pin);
        free_host(h_grp_tidx_pin);
        free_host(h_grp_tw_pin);
        free_host(h_logits_1tok_pin);
        free_host(h_tree_summary_pin);
        free_host(h_lookahead_ids_pin);
        free_host(h_lookahead_w_pin);

        vram_ring.free_all();
        layer_kernels.free_workspace();
        hot_store.free_all();
        cache.free_all();
        streamer.close();
        embd_cache.clear();

        past_len       = 0;
        embd_row_bytes = 0ULL;
        lm_row_bytes   = 0ULL;
        initialized    = false;
    }

    // Nap B token embeddings vao d_hidden [B, H] (qua RAM cache -> NVMe fallback -> GPU dequant)
    bool load_embeddings_to_device(const std::vector<int32_t>& tokens, std::string& out_error) {
        const int B = static_cast<int>(tokens.size());
        const int H = static_cast<int>(index.config.hidden_dim);
        const uint32_t V = index.config.vocab_size;

        for (int b = 0; b < B; ++b) {
            int32_t tid = tokens[static_cast<size_t>(b)];
            if (tid < 0 || static_cast<uint32_t>(tid) >= V) {
                tid = 0;
            }
            uint8_t* dst = h_embd_raw_pin + static_cast<size_t>(b) * embd_row_bytes;
            if (!embd_cache.fetch_row(tid, index.token_embd, streamer, dst)) {
                out_error = "Khong the doc token_embd cho token_id=" + std::to_string(tid);
                return false;
            }
        }

        const size_t total_raw = static_cast<size_t>(B) * embd_row_bytes;
        if (!cuda_ok(cudaMemcpyAsync(d_embd_raw, h_embd_raw_pin, total_raw,
                                     cudaMemcpyHostToDevice, compute_stream),
                     "H2D token_embd_raw", out_error)) {
            return false;
        }

        for (int b = 0; b < B; ++b) {
            const void* d_row_src = d_embd_raw + static_cast<size_t>(b) * embd_row_bytes;
            float*      d_row_dst = d_hidden   + static_cast<size_t>(b) * static_cast<size_t>(H);
            if (!layer_kernels.dequant_single_row_to_fp32(
                    index.token_embd.quant_type, d_row_src, H, d_row_dst, compute_stream)) {
                out_error = "dequant_single_row_to_fp32 that bai.";
                return false;
            }
        }
        return true;
    }

    // Giai doan Attention + Router cho layer l, kem du doan Lookahead Router cho layer l + 1
    // (dung chung 1 lan sync router_done_ev, ton ~0.02 ms GPU!)
    bool run_layer_attention_and_router(
        uint32_t                               layer_idx,
        int                                    batch_tokens,
        const kernels::Qwen3TreeAttentionMeta* tree_meta,
        std::string&                           out_error,
        bool                                   enable_lookahead = false
    ) {
        const auto& hot_l = hot_store.layer(layer_idx);
        const void* d_attn_base = hot_l.d_attn_base;
        const uint32_t st_slot  = layer_idx & 1U;

        if (!hot_l.attn_on_vram) {
            cudaStreamWaitEvent(h2d_stream, attn_comp_done[st_slot], 0U);
            if (!hot_store.stage_spill_attention_async(layer_idx, st_slot, h2d_stream, d_attn_base)) {
                out_error = "stage_spill_attention_async that bai tai layer " + std::to_string(layer_idx);
                return false;
            }
            cudaEventRecord(attn_h2d_done[st_slot], h2d_stream);
            cudaStreamWaitEvent(compute_stream, attn_h2d_done[st_slot], 0U);
        }

        kernels::Qwen3RouterOutputView router_out{};
        if (!layer_kernels.forward_attention_and_router(
                hot_l, d_attn_base, d_hidden, kv_cache,
                static_cast<int>(layer_idx), past_len, batch_tokens,
                router_out, compute_stream, tree_meta)) {
            out_error = "forward_attention_and_router that bai tai layer " + std::to_string(layer_idx);
            return false;
        }

        if (!hot_l.attn_on_vram) {
            cudaEventRecord(attn_comp_done[st_slot], compute_stream);
        }

        const size_t n_route = static_cast<size_t>(batch_tokens) * static_cast<size_t>(index.config.top_k_experts);
        if (!cuda_ok(cudaMemcpyAsync(h_topk_ids_pin, router_out.d_topk_ids,
                                     n_route * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream),
                     "D2H topk_ids", out_error) ||
            !cuda_ok(cudaMemcpyAsync(h_topk_w_pin, router_out.d_topk_weights,
                                     n_route * sizeof(float), cudaMemcpyDeviceToHost, compute_stream),
                     "D2H topk_weights", out_error)) {
            return false;
        }

        // Cross-Layer Lookahead Router: dung d_hidden sau Attention cua layer l + ffn_norm/router_w cua layer l + 1
        lookahead_valid    = false;
        lookahead_batch    = 0;
        lookahead_target_l = layer_idx + 1U;

        if (enable_lookahead && (layer_idx + 1U < index.config.num_layers)) {
            const int look_b = std::min(batch_tokens, kLookaheadMaxTokens);
            const auto& next_hot = hot_store.layer(layer_idx + 1U);
            const int H       = static_cast<int>(index.config.hidden_dim);
            const int num_exp = static_cast<int>(index.config.num_experts);
            const int top_k   = static_cast<int>(index.config.top_k_experts);

            if (kernels::launch_rmsnorm(
                    d_hidden,
                    static_cast<const float*>(next_hot.d_ffn_norm),
                    d_lookahead_norm,
                    look_b,
                    H,
                    kQwen3RmsEps,
                    compute_stream) &&
                kernels::launch_moe_router_topk(
                    next_hot.d_router_w,
                    next_hot.type_router,
                    d_lookahead_norm,
                    d_lookahead_logits,
                    d_lookahead_ids,
                    d_lookahead_w,
                    look_b,
                    H,
                    num_exp,
                    top_k,
                    true,
                    compute_stream)) {
                const size_t n_look = static_cast<size_t>(look_b) * static_cast<size_t>(top_k);
                if (cudaMemcpyAsync(h_lookahead_ids_pin, d_lookahead_ids,
                                    n_look * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream) == cudaSuccess &&
                    cudaMemcpyAsync(h_lookahead_w_pin, d_lookahead_w,
                                    n_look * sizeof(float), cudaMemcpyDeviceToHost, compute_stream) == cudaSuccess) {
                    lookahead_valid = true;
                    lookahead_batch = look_b;
                }
            }
        }

        cudaEventRecord(router_done_ev, compute_stream);
        cudaEventSynchronize(router_done_ev);

        build_lookahead_candidates();
        return true;
    }

    // Duong Decode B = 1: Hit-First Pipeline + Cross-Layer Lookahead Prefetching
    bool run_layer_moe_decode1(
        uint32_t     layer_idx,
        StepTiming*  timing,
        std::string& out_error
    ) {
        const auto& L             = index.layers[layer_idx];
        const auto& packed_layout = cache.layer_packed_layout(layer_idx);
        const uint32_t top_k      = index.config.top_k_experts;

        struct HitItem {
            ExpertKey        key;
            CachedExpertView view;
            float            weight;
        };
        struct ReadyBounceItem {
            uint32_t           bounce_slot;
            ExpertKey          key;
            ExpertBounceLayout bounce_layout;
            float              weight;
        };
        struct PendingMiss {
            uint32_t           bounce_slot;
            ExpertKey          key;
            ExpertBounceLayout bounce_layout;
            float              weight;
        };

        std::array<HitItem, 16>         hit_list{};
        uint32_t                        num_hits = 0U;
        std::array<ReadyBounceItem, 16> ready_list{};
        uint32_t                        num_ready = 0U;
        std::unordered_map<uint64_t, PendingMiss> pending_misses;
        pending_misses.reserve(16ULL);

        for (uint32_t k = 0U; k < top_k; ++k) {
            const int32_t eid = h_topk_ids_pin[k];
            const float   w   = h_topk_w_pin[k];
            const uint16_t u_l = static_cast<uint16_t>(layer_idx);
            const uint16_t u_e = static_cast<uint16_t>(eid);
            const uint32_t pk  = pack_expert_id(u_l, u_e);
            const ExpertKey key{u_l, u_e};

            CachedExpertView view{};
            if (cache.lookup_and_pin(key, view)) {
                hit_list[num_hits++] = HitItem{key, view, w};
                if (timing) ++timing->cache_hits;
            } else {
                if (timing) ++timing->cache_misses;

                PrefetchBounceEntry pe{};
                uint64_t existing_req = 0ULL;
                if (claim_ready_prefetch(pk, pe)) {
                    ready_list[num_ready++] = ReadyBounceItem{pe.bounce_slot, key, pe.bounce_layout, w};
                } else if (claim_inflight_prefetch(pk, existing_req, pe)) {
                    pending_misses[existing_req] = PendingMiss{pe.bounce_slot, key, pe.bounce_layout, w};
                } else {
                    const uint32_t bslot = bounce_tracker.acquire();
                    ExpertBounceLayout bl{};
                    const uint64_t req_id = streamer.submit_expert_async(
                        key,
                        cache.bounce_pool().slot_ptr(bslot),
                        cache.bounce_pool().slot_bytes(),
                        bl
                    );
                    if (req_id == 0ULL) {
                        bounce_tracker.release_immediate(bslot);
                        out_error = "submit_expert_async that bai tai L" + std::to_string(layer_idx)
                                  + " E" + std::to_string(eid) + ": " + streamer.last_error();
                        return false;
                    }
                    pending_misses[req_id] = PendingMiss{bslot, key, bl, w};
                }
            }
        }
        if (timing) timing->unique_experts += top_k;

        // Giai phong cac prefetch khong dung toi cua layer hien tai va bat dau doc truoc cho layer l + 1
        discard_unused_prefetches_up_to(layer_idx);
        submit_lookahead_prefetches(pending_misses.size());

        // 1. Xu ly Cache Hits song song voi NVMe
        for (uint32_t i = 0U; i < num_hits; ++i) {
            const auto& hit   = hit_list[i];
            const uint32_t vs = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

            if (hit.view.tier == ResidencyTier::kRamPinned) {
                if (!vram_ring.enqueue_packed_h2d(vs, hit.view.host_ptr, hit.view.layout, h2d_stream, hit.view.pin_handle)) {
                    out_error = "enqueue_packed_h2d (Pinned Hit) that bai.";
                    return false;
                }
            } else {
                const uint32_t bslot = bounce_tracker.acquire();
                uint8_t*       bptr  = cache.bounce_pool().slot_ptr(bslot);
                if (!cache.copy_pageable_hit_to_bounce(hit.key, hit.view, bptr, cache.bounce_pool().slot_bytes()) ||
                    !vram_ring.enqueue_packed_h2d(vs, bptr, hit.view.layout, h2d_stream, kInvalidCacheHandle)) {
                    bounce_tracker.release_immediate(bslot);
                    out_error = "Xu ly Tier-1B Pageable Hit that bai.";
                    return false;
                }
                bounce_tracker.release_after_h2d(bslot, h2d_stream);
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_decode1(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    hit.weight, d_hidden, compute_stream)) {
                out_error = "forward_expert_decode1 (Hit) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);
        }

        // 2. Xu ly ngay cac expert da duoc Lookahead doc san vao Pinned RAM
        for (uint32_t i = 0U; i < num_ready; ++i) {
            const auto& rb      = ready_list[i];
            const uint8_t* bptr = cache.bounce_pool().slot_ptr(rb.bounce_slot);
            const uint32_t vs   = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

            if (!vram_ring.enqueue_nvme_bounce_h2d(vs, bptr, rb.bounce_layout, packed_layout, h2d_stream)) {
                bounce_tracker.release_immediate(rb.bounce_slot);
                out_error = "enqueue_nvme_bounce_h2d (Prefetched) that bai.";
                return false;
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_decode1(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    rb.weight, d_hidden, compute_stream)) {
                out_error = "forward_expert_decode1 (Prefetched) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);

            cache.insert_from_nvme_bounce(rb.key, bptr, rb.bounce_layout);
            bounce_tracker.release_after_h2d(rb.bounce_slot, h2d_stream);
        }

        submit_lookahead_prefetches(pending_misses.size());

        // 3. Doi cac NVMe Miss con lai (dong thoi tiep nhan completion cua Lookahead Prefetch)
        while (!pending_misses.empty()) {
            uint64_t  done_req = 0ULL;
            ExpertKey done_key{};
            if (!streamer.poll_completed(done_req, done_key, 15000U)) {
                out_error = "poll_completed that bai tai L" + std::to_string(layer_idx) + ": " + streamer.last_error();
                return false;
            }

            if (handle_prefetch_completion(done_req)) {
                submit_lookahead_prefetches(pending_misses.size());
                continue;
            }

            const auto it = pending_misses.find(done_req);
            if (it == pending_misses.end()) {
                out_error = "poll_completed tra ve request_id khong khop.";
                return false;
            }
            const PendingMiss pm = it->second;
            pending_misses.erase(it);

            const uint8_t* bptr = cache.bounce_pool().slot_ptr(pm.bounce_slot);
            const uint32_t vs   = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

            if (!vram_ring.enqueue_nvme_bounce_h2d(vs, bptr, pm.bounce_layout, packed_layout, h2d_stream)) {
                bounce_tracker.release_immediate(pm.bounce_slot);
                out_error = "enqueue_nvme_bounce_h2d that bai.";
                return false;
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_decode1(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    pm.weight, d_hidden, compute_stream)) {
                out_error = "forward_expert_decode1 (Miss) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);

            cache.insert_from_nvme_bounce(pm.key, bptr, pm.bounce_layout);
            bounce_tracker.release_after_h2d(pm.bounce_slot, h2d_stream);

            submit_lookahead_prefetches(pending_misses.size());
        }

        drain_discarded_prefetches();
        return true;
    }

    // Duong Grouped Dispatch cho Prefill & Tree Verification (B > 1)
    // Khi is_speculative == true:
    //   - Nut goc b == 0: giu tron ven 100% Top-8 experts va cho phep hoc TinyLFU/SLRU.
    //   - Nut nhap b >= 1: Per-Token Adaptive Top-K Expert Pruning (rank < spec_draft_topk luon duoc giu;
    //     cac duoi rank >= spec_draft_topk van giu neu Cache Hit hoac thuoc tap bat buoc cua nut khac,
    //     chi bo qua khi NVMe Cache Miss; chuan hoa lai tong trong so ve 1.0f cho tung nut b >= 1 bi cat duoi).
    //   - Hoc TinyLFU/SLRU tren truc Spine chinh (b <= 4 voi rank < 4) de Hit% hoi tu nhanh len 40% - 50%.
    //   - Cross-Layer Lookahead Expert Prefetching cho Top-4 experts cua layer l + 1.
    bool run_layer_moe_grouped(
        uint32_t     layer_idx,
        int          batch_tokens,
        StepTiming*  timing,
        std::string& out_error,
        bool         is_speculative  = false,
        int          spec_draft_topk = 0
    ) {
        const auto& L             = index.layers[layer_idx];
        const auto& packed_layout = cache.layer_packed_layout(layer_idx);
        const uint32_t num_exp    = std::min<uint32_t>(index.config.num_experts, 256U);
        const uint32_t top_k      = index.config.top_k_experts;
        const int eff_draft_topk  = (spec_draft_topk > 0 && spec_draft_topk < static_cast<int>(top_k))
                                  ? spec_draft_topk
                                  : static_cast<int>(top_k);

        std::array<uint32_t, 256> raw_counts{};
        std::array<bool, 256>     required_expert{};
        std::array<bool, 256>     allow_cache_learn{};

        for (int b = 0; b < batch_tokens; ++b) {
            std::array<std::pair<float, uint32_t>, 16> node_ranked{};
            uint32_t n_valid = 0U;

            for (uint32_t k = 0U; k < top_k; ++k) {
                const size_t   idx = static_cast<size_t>(b) * top_k + k;
                const uint32_t eid = static_cast<uint32_t>(h_topk_ids_pin[idx]);
                if (eid >= num_exp) continue;

                const float w = h_topk_w_pin[idx];
                ++raw_counts[eid];
                if (n_valid < node_ranked.size()) {
                    node_ranked[n_valid++] = {w, eid};
                }
            }

            if (is_speculative) {
                if (b == 0) {
                    // Nut goc b == 0: luon giu tron ven 100% Top-8 experts va hoc TinyLFU/SLRU
                    for (uint32_t i = 0U; i < n_valid; ++i) {
                        const uint32_t eid = node_ranked[i].second;
                        required_expert[eid]   = true;
                        allow_cache_learn[eid] = true;
                    }
                } else {
                    // Nut nhap b >= 1: xep hang 8 experts theo trong so giam dan (rank 0..7)
                    std::sort(
                        node_ranked.begin(),
                        node_ranked.begin() + static_cast<std::ptrdiff_t>(n_valid),
                        [](const auto& a, const auto& b_item) {
                            if (a.first != b_item.first) return a.first > b_item.first;
                            return a.second < b_item.second;
                        }
                    );
                    for (uint32_t r = 0U; r < n_valid; ++r) {
                        const uint32_t eid = node_ranked[r].second;
                        if (static_cast<int>(r) < eff_draft_topk) {
                            required_expert[eid] = true;
                        }
                        if (b <= kSpecCacheUpdateMaxNodeIdx && static_cast<int>(r) < kSpecCacheUpdateMaxRank) {
                            allow_cache_learn[eid] = true;
                        }
                    }
                }
            }
        }

        struct ExpertBucket {
            uint16_t expert_id = 0U;
            uint32_t offset    = 0U;
            uint32_t count     = 0U;
        };
        struct HitBucket {
            ExpertBucket     bucket;
            ExpertKey        key;
            CachedExpertView view;
        };
        struct ReadyPrefetchBucket {
            ExpertBucket       bucket;
            uint32_t           bounce_slot;
            ExpertKey          key;
            ExpertBounceLayout bounce_layout;
            bool               allow_cache_insert;
        };
        struct MissBucket {
            ExpertBucket bucket;
            bool         allow_cache_insert = true;
        };
        struct PendingMiss {
            uint32_t           bounce_slot;
            ExpertBucket       bucket;
            ExpertKey          key;
            ExpertBounceLayout bounce_layout;
            bool               allow_cache_insert;
        };

        std::vector<HitBucket>           hits;
        std::vector<ReadyPrefetchBucket> ready_prefetches;
        std::vector<MissBucket>          misses;
        hits.reserve(num_exp);
        ready_prefetches.reserve(kLookaheadPrefetchTopK);
        misses.reserve(num_exp);

        std::unordered_map<uint64_t, PendingMiss> pending_misses;
        pending_misses.reserve(32ULL);

        std::array<bool, 256> kept_expert{};
        uint32_t layer_skipped = 0U;

        // 1. Tra cuu Cache (b == 0 hoac b <= 4 & rank < 4 duoc hoc TinyLFU/SLRU) & loc Tail-Expert Miss
        for (uint32_t e = 0U; e < num_exp; ++e) {
            if (raw_counts[e] == 0U) continue;

            const bool allow_cache_update = !is_speculative || allow_cache_learn[e];

            const uint16_t u_l = static_cast<uint16_t>(layer_idx);
            const uint16_t u_e = static_cast<uint16_t>(e);
            const uint32_t pk  = pack_expert_id(u_l, u_e);
            const ExpertKey key{u_l, u_e};

            CachedExpertView view{};
            const bool is_hit = allow_cache_update
                ? cache.lookup_and_pin(key, view)
                : cache.lookup_and_pin_readonly(key, view);

            if (is_hit) {
                if (!allow_cache_update) {
                    view.eligible_for_promotion = false;
                }
                kept_expert[e] = true;
                hits.push_back(HitBucket{
                    ExpertBucket{u_e, 0U, raw_counts[e]},
                    key,
                    view
                });
                if (timing) ++timing->cache_hits;
            } else {
                const bool should_skip = is_speculative
                    && (eff_draft_topk < static_cast<int>(top_k))
                    && !required_expert[e];

                if (should_skip) {
                    ++layer_skipped;
                    if (timing) ++timing->skipped_tail_experts;
                } else {
                    kept_expert[e] = true;
                    if (timing) ++timing->cache_misses;

                    PrefetchBounceEntry pe{};
                    uint64_t existing_req = 0ULL;
                    if (claim_ready_prefetch(pk, pe)) {
                        ready_prefetches.push_back(ReadyPrefetchBucket{
                            ExpertBucket{u_e, 0U, raw_counts[e]},
                            pe.bounce_slot,
                            key,
                            pe.bounce_layout,
                            allow_cache_update
                        });
                    } else if (claim_inflight_prefetch(pk, existing_req, pe)) {
                        pending_misses[existing_req] = PendingMiss{
                            pe.bounce_slot,
                            ExpertBucket{u_e, 0U, raw_counts[e]},
                            key,
                            pe.bounce_layout,
                            allow_cache_update
                        };
                    } else {
                        misses.push_back(MissBucket{
                            ExpertBucket{u_e, 0U, raw_counts[e]},
                            allow_cache_update
                        });
                    }
                }
            }
        }

        // Giai phong ngay cac prefetch khong dung toi cua layer hien tai de tra khe bounce
        discard_unused_prefetches_up_to(layer_idx);

        if (timing) {
            timing->unique_experts += static_cast<uint32_t>(
                hits.size() + ready_prefetches.size() + pending_misses.size() + misses.size()
            );
        }

        // 2. Xep bucket cho cac experts duoc giu lai & chuan hoa lai trong so ve 1.0f cho tung nut b >= 1 bi cat duoi
        std::array<uint32_t, 256> offsets{};
        uint32_t running_off = 0U;
        for (uint32_t e = 0U; e < num_exp; ++e) {
            offsets[e] = running_off;
            if (kept_expert[e]) {
                running_off += raw_counts[e];
            }
        }

        for (auto& h : hits) {
            h.bucket.offset = offsets[h.bucket.expert_id];
        }
        for (auto& rp : ready_prefetches) {
            rp.bucket.offset = offsets[rp.bucket.expert_id];
        }
        for (auto& kv : pending_misses) {
            kv.second.bucket.offset = offsets[kv.second.bucket.expert_id];
        }
        for (auto& m : misses) {
            m.bucket.offset = offsets[m.bucket.expert_id];
        }

        std::array<uint32_t, 256> cursors = offsets;
        for (int b = 0; b < batch_tokens; ++b) {
            float weight_scale = 1.0f;
            if (is_speculative && b >= 1 && layer_skipped > 0U) {
                bool  had_skip = false;
                float sum_kept = 0.0f;
                for (uint32_t k = 0U; k < top_k; ++k) {
                    const size_t   idx = static_cast<size_t>(b) * top_k + k;
                    const uint32_t eid = static_cast<uint32_t>(h_topk_ids_pin[idx]);
                    if (eid < num_exp) {
                        if (kept_expert[eid]) {
                            sum_kept += h_topk_w_pin[idx];
                        } else {
                            had_skip = true;
                        }
                    }
                }
                if (had_skip && sum_kept > 1e-8f) {
                    weight_scale = 1.0f / sum_kept;
                }
            }

            for (uint32_t k = 0U; k < top_k; ++k) {
                const size_t   idx = static_cast<size_t>(b) * top_k + k;
                const uint32_t eid = static_cast<uint32_t>(h_topk_ids_pin[idx]);
                if (eid < num_exp && kept_expert[eid]) {
                    const uint32_t pos = cursors[eid]++;
                    h_grp_tidx_pin[pos] = static_cast<int32_t>(b);
                    h_grp_tw_pin[pos]   = h_topk_w_pin[idx] * weight_scale;
                }
            }
        }

        if (running_off > 0U) {
            if (!cuda_ok(cudaMemcpyAsync(d_grouped_tidx, h_grp_tidx_pin,
                                         static_cast<size_t>(running_off) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, compute_stream),
                         "H2D d_grouped_tidx", out_error) ||
                !cuda_ok(cudaMemcpyAsync(d_grouped_tw, h_grp_tw_pin,
                                         static_cast<size_t>(running_off) * sizeof(float),
                                         cudaMemcpyHostToDevice, compute_stream),
                         "H2D d_grouped_tw", out_error)) {
                for (const auto& h : hits) cache.unpin(h.view.pin_handle);
                for (const auto& rp : ready_prefetches) bounce_tracker.release_immediate(rp.bounce_slot);
                return false;
            }
        }

        // 3. Hit-First Pipeline + Cross-Layer Lookahead NVMe Queue Saturation
        const uint32_t total_bounce = cache.bounce_pool().num_slots();
        const uint32_t max_inflight = std::min<uint32_t>(
            (total_bounce > 2U) ? (total_bounce - 2U) : 1U,
            MoeNvmeStreamer::kMaxInFlightExperts
        );

        size_t next_miss_idx = 0ULL;
        auto refill_nvme_queue = [&]() -> bool {
            while (next_miss_idx < misses.size()) {
                if (pending_misses.size() + prefetched_inflight.size() >= max_inflight) {
                    if (pending_misses.empty() && discard_inflight_cnt > 0ULL) {
                        drain_discarded_prefetches();
                    } else {
                        break;
                    }
                }
                if (bounce_tracker.available_count() <= 1ULL) {
                    if (pending_misses.empty() && discard_inflight_cnt > 0ULL) {
                        drain_discarded_prefetches();
                    }
                    if (bounce_tracker.available_count() <= 1ULL && !pending_misses.empty()) {
                        break;
                    }
                }

                const MissBucket&  mb    = misses[next_miss_idx];
                const ExpertKey    key{static_cast<uint16_t>(layer_idx), mb.bucket.expert_id};
                const uint32_t     bslot = bounce_tracker.acquire();
                ExpertBounceLayout bl{};
                const uint64_t req_id = streamer.submit_expert_async(
                    key,
                    cache.bounce_pool().slot_ptr(bslot),
                    cache.bounce_pool().slot_bytes(),
                    bl
                );
                if (req_id == 0ULL) {
                    bounce_tracker.release_immediate(bslot);
                    out_error = "submit_expert_async (Grouped) that bai tai L" + std::to_string(layer_idx)
                              + " E" + std::to_string(mb.bucket.expert_id) + ": " + streamer.last_error();
                    return false;
                }
                pending_misses[req_id] = PendingMiss{bslot, mb.bucket, key, bl, mb.allow_cache_insert};
                ++next_miss_idx;
            }

            // Khi toan bo miss cua layer l da duoc nap vao hang doi NVMe, nap tiep Top-4 Lookahead cua layer l + 1!
            if (next_miss_idx >= misses.size()) {
                submit_lookahead_prefetches(pending_misses.size());
            }
            return true;
        };

        if (!refill_nvme_queue()) {
            for (const auto& h : hits) cache.unpin(h.view.pin_handle);
            for (const auto& rp : ready_prefetches) bounce_tracker.release_immediate(rp.bounce_slot);
            return false;
        }

        // 4. Tinh toan ngay cac Cache Hits song song voi NVMe
        for (const auto& hit : hits) {
            const uint32_t vs = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);
            if (hit.view.tier == ResidencyTier::kRamPinned) {
                if (!vram_ring.enqueue_packed_h2d(vs, hit.view.host_ptr, hit.view.layout, h2d_stream, hit.view.pin_handle)) {
                    out_error = "enqueue_packed_h2d (Grouped Pinned Hit) that bai.";
                    return false;
                }
            } else {
                const uint32_t bslot = bounce_tracker.acquire();
                uint8_t*       bptr  = cache.bounce_pool().slot_ptr(bslot);
                if (!cache.copy_pageable_hit_to_bounce(hit.key, hit.view, bptr, cache.bounce_pool().slot_bytes()) ||
                    !vram_ring.enqueue_packed_h2d(vs, bptr, hit.view.layout, h2d_stream, kInvalidCacheHandle)) {
                    bounce_tracker.release_immediate(bslot);
                    out_error = "Xu ly Tier-1B Pageable Hit (Grouped) that bai.";
                    return false;
                }
                bounce_tracker.release_after_h2d(bslot, h2d_stream);
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_grouped(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    d_grouped_tidx + hit.bucket.offset,
                    d_grouped_tw   + hit.bucket.offset,
                    static_cast<int>(hit.bucket.count),
                    d_hidden,
                    compute_stream)) {
                out_error = "forward_expert_grouped (Hit) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);
        }

        // 5. Tinh toan ngay cac expert da duoc Lookahead doc san vao Pinned RAM (0 ms cho NVMe!)
        for (const auto& rp : ready_prefetches) {
            const uint8_t* bptr = cache.bounce_pool().slot_ptr(rp.bounce_slot);
            const uint32_t vs   = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

            if (!vram_ring.enqueue_nvme_bounce_h2d(vs, bptr, rp.bounce_layout, packed_layout, h2d_stream)) {
                bounce_tracker.release_immediate(rp.bounce_slot);
                out_error = "enqueue_nvme_bounce_h2d (Grouped Prefetched) that bai.";
                return false;
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_grouped(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    d_grouped_tidx + rp.bucket.offset,
                    d_grouped_tw   + rp.bucket.offset,
                    static_cast<int>(rp.bucket.count),
                    d_hidden,
                    compute_stream)) {
                out_error = "forward_expert_grouped (Prefetched) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);

            if (rp.allow_cache_insert) {
                cache.insert_from_nvme_bounce(rp.key, bptr, rp.bounce_layout);
            }
            bounce_tracker.release_after_h2d(rp.bounce_slot, h2d_stream);
        }

        if (!ready_prefetches.empty()) {
            if (!refill_nvme_queue()) {
                return false;
            }
        }

        // 6. Doi cac NVMe Miss con lai va lien tuc bom them Lookahead cua layer l + 1 vao duoi hang doi
        while (!pending_misses.empty()) {
            uint64_t  done_req = 0ULL;
            ExpertKey done_key{};
            if (!streamer.poll_completed(done_req, done_key, 15000U)) {
                out_error = "poll_completed (Grouped) that bai tai L" + std::to_string(layer_idx)
                          + ": " + streamer.last_error();
                return false;
            }

            if (handle_prefetch_completion(done_req)) {
                if (!refill_nvme_queue()) {
                    return false;
                }
                continue;
            }

            const auto it = pending_misses.find(done_req);
            if (it == pending_misses.end()) {
                out_error = "poll_completed (Grouped) tra ve request_id khong khop.";
                return false;
            }
            const PendingMiss pm = it->second;
            pending_misses.erase(it);

            const uint8_t* bptr = cache.bounce_pool().slot_ptr(pm.bounce_slot);
            const uint32_t vs   = vram_ring.acquire_slot_for_h2d(h2d_stream, &cache);

            if (!vram_ring.enqueue_nvme_bounce_h2d(vs, bptr, pm.bounce_layout, packed_layout, h2d_stream)) {
                bounce_tracker.release_immediate(pm.bounce_slot);
                out_error = "enqueue_nvme_bounce_h2d (Grouped) that bai.";
                return false;
            }

            VramExpertSliceView sv{};
            vram_ring.wait_h2d_on_compute(vs, compute_stream, sv);
            if (!layer_kernels.forward_expert_grouped(
                    sv,
                    L.ffn_gate_exps.quant_type, L.ffn_up_exps.quant_type, L.ffn_down_exps.quant_type,
                    d_grouped_tidx + pm.bucket.offset,
                    d_grouped_tw   + pm.bucket.offset,
                    static_cast<int>(pm.bucket.count),
                    d_hidden,
                    compute_stream)) {
                out_error = "forward_expert_grouped (Miss) that bai tai L" + std::to_string(layer_idx);
                return false;
            }
            vram_ring.mark_compute_done(vs, compute_stream);

            if (pm.allow_cache_insert) {
                cache.insert_from_nvme_bounce(pm.key, bptr, pm.bounce_layout);
            }
            bounce_tracker.release_after_h2d(pm.bounce_slot, h2d_stream);

            if (!refill_nvme_queue()) {
                return false;
            }
        }

        drain_discarded_prefetches();
        return true;
    }

    // Chieu LM Head tra ve full logits (dung cho prefill, decode_step, verify_tree_step)
    bool compute_lm_head_logits(
        int                 hidden_start_row,
        int                 batch_tokens,
        std::vector<float>& out_logits,
        double&             out_lm_ms,
        std::string&        out_error
    ) {
        const auto t0    = Clock::now();
        const int  H     = static_cast<int>(index.config.hidden_dim);
        const int  V     = static_cast<int>(index.config.vocab_size);
        const uint8_t qt = hot_store.lm_head_quant_type();

        const float* d_hid_src = d_hidden + static_cast<size_t>(hidden_start_row) * static_cast<size_t>(H);
        if (!layer_kernels.forward_final_norm(
                d_hid_src, static_cast<const float*>(hot_store.d_output_norm()), batch_tokens, compute_stream)) {
            out_error = "forward_final_norm that bai.";
            return false;
        }

        out_logits.resize(static_cast<size_t>(batch_tokens) * static_cast<size_t>(V));

        if (hot_store.lm_head_in_vram()) {
            const int max_rows_by_buf = (batch_tokens == 1)
                ? V
                : std::max(1, static_cast<int>(kLogitsDevBufFloats / static_cast<size_t>(batch_tokens)));
            const auto* d_w_base = static_cast<const uint8_t*>(hot_store.d_lm_head());

            for (int row_start = 0; row_start < V; row_start += max_rows_by_buf) {
                const int chunk_rows = std::min(max_rows_by_buf, V - row_start);
                float* d_dst = (batch_tokens == 1) ? (d_logits_buf + row_start) : d_logits_buf;
                if (!layer_kernels.forward_lm_head_chunk(
                        qt, d_w_base + static_cast<size_t>(row_start) * lm_row_bytes,
                        chunk_rows, batch_tokens, d_dst, compute_stream)) {
                    out_error = "forward_lm_head_chunk (VRAM) that bai.";
                    return false;
                }
                if (batch_tokens > 1) {
                    if (!cuda_ok(cudaMemcpy2DAsync(
                                     out_logits.data() + row_start, static_cast<size_t>(V) * sizeof(float),
                                     d_logits_buf, static_cast<size_t>(chunk_rows) * sizeof(float),
                                     static_cast<size_t>(chunk_rows) * sizeof(float), static_cast<size_t>(batch_tokens),
                                     cudaMemcpyDeviceToHost, compute_stream),
                                 "D2H LM Head 2D chunk", out_error)) {
                        return false;
                    }
                }
            }
            if (batch_tokens == 1) {
                if (!cuda_ok(cudaMemcpyAsync(h_logits_1tok_pin, d_logits_buf,
                                             static_cast<size_t>(V) * sizeof(float),
                                             cudaMemcpyDeviceToHost, compute_stream),
                             "D2H LM Head 1-tok", out_error)) {
                    return false;
                }
            }
            cudaStreamSynchronize(compute_stream);
            if (batch_tokens == 1) {
                std::memcpy(out_logits.data(), h_logits_1tok_pin, static_cast<size_t>(V) * sizeof(float));
            }
            out_lm_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        }

        cudaEventRecord(lm_ring_ready_ev, compute_stream);
        cudaStreamWaitEvent(h2d_stream, lm_ring_ready_ev, 0U);
        vram_ring.release_all_cache_pins(&cache);

        const size_t half_bytes = static_cast<size_t>(vram_ring.total_bytes() / 2ULL) & ~4095ULL;
        auto* d_ring_raw        = static_cast<uint8_t*>(vram_ring.raw_device_ptr());
        uint8_t* d_lm_buf[2]    = {d_ring_raw, d_ring_raw + half_bytes};

        const int max_rows_by_weight = std::max(1, static_cast<int>(half_bytes / lm_row_bytes));
        const int max_rows_by_out    = (batch_tokens == 1)
            ? V
            : std::max(1, static_cast<int>(kLogitsDevBufFloats / static_cast<size_t>(batch_tokens)));
        const int chunk_cap = std::min(max_rows_by_weight, max_rows_by_out);

        const auto* h_w_base = static_cast<const uint8_t*>(hot_store.h_lm_head_pinned());

        int chunk_idx = 0;
        for (int row_start = 0; row_start < V; row_start += chunk_cap, ++chunk_idx) {
            const int    s          = chunk_idx & 1;
            const int    chunk_rows = std::min(chunk_cap, V - row_start);
            const size_t chunk_b    = static_cast<size_t>(chunk_rows) * lm_row_bytes;

            if (chunk_idx >= 2) {
                cudaStreamWaitEvent(h2d_stream, lm_comp_done[s], 0U);
            }
            if (!cuda_ok(cudaMemcpyAsync(d_lm_buf[s],
                                         h_w_base + static_cast<size_t>(row_start) * lm_row_bytes,
                                         chunk_b, cudaMemcpyHostToDevice, h2d_stream),
                         "H2D LM Head chunk", out_error)) {
                return false;
            }
            cudaEventRecord(lm_h2d_done[s], h2d_stream);

            cudaStreamWaitEvent(compute_stream, lm_h2d_done[s], 0U);
            float* d_dst = (batch_tokens == 1) ? (d_logits_buf + row_start) : d_logits_buf;
            if (!layer_kernels.forward_lm_head_chunk(qt, d_lm_buf[s], chunk_rows, batch_tokens, d_dst, compute_stream)) {
                out_error = "forward_lm_head_chunk (Double-Buffer Pinned) that bai.";
                return false;
            }
            if (batch_tokens > 1) {
                if (!cuda_ok(cudaMemcpy2DAsync(
                                 out_logits.data() + row_start, static_cast<size_t>(V) * sizeof(float),
                                 d_logits_buf, static_cast<size_t>(chunk_rows) * sizeof(float),
                                 static_cast<size_t>(chunk_rows) * sizeof(float), static_cast<size_t>(batch_tokens),
                                 cudaMemcpyDeviceToHost, compute_stream),
                             "D2H LM Head 2D chunk", out_error)) {
                    return false;
                }
            }
            cudaEventRecord(lm_comp_done[s], compute_stream);
        }

        if (batch_tokens == 1) {
            if (!cuda_ok(cudaMemcpyAsync(h_logits_1tok_pin, d_logits_buf,
                                         static_cast<size_t>(V) * sizeof(float),
                                         cudaMemcpyDeviceToHost, compute_stream),
                         "D2H LM Head 1-tok", out_error)) {
                return false;
            }
        }

        cudaStreamSynchronize(compute_stream);
        if (batch_tokens == 1) {
            std::memcpy(out_logits.data(), h_logits_1tok_pin, static_cast<size_t>(V) * sizeof(float));
        }
        out_lm_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return true;
    }

    // Chieu LM Head + Streaming GPU Top-32 & Exact LogSumExp cho B nut Speculative (0 full-logits D2H!)
    bool compute_lm_head_tree_summary(
        int                         batch_tokens,
        const std::vector<int32_t>& child_toks_flat, // [B * kMaxNodeChildren]
        const std::vector<int32_t>& child_cnts,      // [B]
        const std::vector<int32_t>& penalty_toks,    // <= kMaxPenaltyToks (da loai trung)
        float                       repeat_penalty,
        double&                     out_lm_ms,
        std::string&                out_error
    ) {
        const auto t0    = Clock::now();
        const int  V     = static_cast<int>(index.config.vocab_size);
        const uint8_t qt = hot_store.lm_head_quant_type();
        const int num_pen = static_cast<int>(std::min<size_t>(penalty_toks.size(), kMaxPenaltyToks));

        if (!layer_kernels.forward_final_norm(
                d_hidden, static_cast<const float*>(hot_store.d_output_norm()), batch_tokens, compute_stream)) {
            out_error = "forward_final_norm (tree summary) that bai.";
            return false;
        }

        // Day metadata children + penalty tokens (< 2 KiB) va khoi tao summary tren GPU
        if (!cuda_ok(cudaMemcpyAsync(d_child_toks, child_toks_flat.data(),
                                     child_toks_flat.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, compute_stream),
                     "H2D d_child_toks", out_error) ||
            !cuda_ok(cudaMemcpyAsync(d_child_cnts, child_cnts.data(),
                                     child_cnts.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, compute_stream),
                     "H2D d_child_cnts", out_error)) {
            return false;
        }
        if (num_pen > 0 && repeat_penalty > 1.0f) {
            if (!cuda_ok(cudaMemcpyAsync(d_penalty_toks, penalty_toks.data(),
                                         static_cast<size_t>(num_pen) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, compute_stream),
                         "H2D d_penalty_toks", out_error)) {
                return false;
            }
        }

        init_tree_summary_kernel<<<(batch_tokens + 63) / 64, 64, 0, compute_stream>>>(d_tree_summary, batch_tokens);
        if (cudaGetLastError() != cudaSuccess) {
            out_error = "init_tree_summary_kernel that bai.";
            return false;
        }

        auto process_chunk_on_gpu = [&](int row_start, int chunk_rows) -> bool {
            if (num_pen > 0 && repeat_penalty > 1.0f) {
                const dim3 pgrid(1U, static_cast<unsigned int>(batch_tokens));
                apply_repeat_penalty_chunk_kernel<<<pgrid, 128, 0, compute_stream>>>(
                    d_logits_buf, chunk_rows, row_start, d_penalty_toks, num_pen, repeat_penalty
                );
            }
            const dim3 s1_grid(static_cast<unsigned int>(kLmSubBlocks), static_cast<unsigned int>(batch_tokens));
            lm_chunk_reduce_stage1_kernel<<<s1_grid, 256, 0, compute_stream>>>(
                d_logits_buf, chunk_rows, row_start, d_lm_sub_summary
            );
            lm_chunk_merge_stage2_kernel<<<static_cast<unsigned int>(batch_tokens), 1, 0, compute_stream>>>(
                d_lm_sub_summary, d_logits_buf, chunk_rows, row_start,
                d_child_toks, d_child_cnts, d_tree_summary
            );
            return cudaGetLastError() == cudaSuccess;
        };

        const int max_rows_by_out = std::max(1, static_cast<int>(kLogitsDevBufFloats / static_cast<size_t>(batch_tokens)));

        if (hot_store.lm_head_in_vram()) {
            const auto* d_w_base = static_cast<const uint8_t*>(hot_store.d_lm_head());
            for (int row_start = 0; row_start < V; row_start += max_rows_by_out) {
                const int chunk_rows = std::min(max_rows_by_out, V - row_start);
                if (!layer_kernels.forward_lm_head_chunk(
                        qt, d_w_base + static_cast<size_t>(row_start) * lm_row_bytes,
                        chunk_rows, batch_tokens, d_logits_buf, compute_stream) ||
                    !process_chunk_on_gpu(row_start, chunk_rows)) {
                    out_error = "LM Head tree summary (VRAM) that bai.";
                    return false;
                }
            }
        } else {
            cudaEventRecord(lm_ring_ready_ev, compute_stream);
            cudaStreamWaitEvent(h2d_stream, lm_ring_ready_ev, 0U);
            vram_ring.release_all_cache_pins(&cache);

            const size_t half_bytes = static_cast<size_t>(vram_ring.total_bytes() / 2ULL) & ~4095ULL;
            auto* d_ring_raw        = static_cast<uint8_t*>(vram_ring.raw_device_ptr());
            uint8_t* d_lm_buf[2]    = {d_ring_raw, d_ring_raw + half_bytes};

            const int max_rows_by_weight = std::max(1, static_cast<int>(half_bytes / lm_row_bytes));
            const int chunk_cap          = std::min(max_rows_by_weight, max_rows_by_out);
            const auto* h_w_base         = static_cast<const uint8_t*>(hot_store.h_lm_head_pinned());

            int chunk_idx = 0;
            for (int row_start = 0; row_start < V; row_start += chunk_cap, ++chunk_idx) {
                const int    s          = chunk_idx & 1;
                const int    chunk_rows = std::min(chunk_cap, V - row_start);
                const size_t chunk_b    = static_cast<size_t>(chunk_rows) * lm_row_bytes;

                if (chunk_idx >= 2) {
                    cudaStreamWaitEvent(h2d_stream, lm_comp_done[s], 0U);
                }
                if (!cuda_ok(cudaMemcpyAsync(d_lm_buf[s],
                                             h_w_base + static_cast<size_t>(row_start) * lm_row_bytes,
                                             chunk_b, cudaMemcpyHostToDevice, h2d_stream),
                             "H2D LM Head chunk (tree)", out_error)) {
                    return false;
                }
                cudaEventRecord(lm_h2d_done[s], h2d_stream);

                cudaStreamWaitEvent(compute_stream, lm_h2d_done[s], 0U);
                if (!layer_kernels.forward_lm_head_chunk(
                        qt, d_lm_buf[s], chunk_rows, batch_tokens, d_logits_buf, compute_stream) ||
                    !process_chunk_on_gpu(row_start, chunk_rows)) {
                    out_error = "LM Head tree summary (Double-Buffer Pinned) that bai.";
                    return false;
                }
                cudaEventRecord(lm_comp_done[s], compute_stream);
            }
        }

        // Chi D2H B * 296 bytes (~4.7 KiB cho B=16!)
        if (!cuda_ok(cudaMemcpyAsync(h_tree_summary_pin, d_tree_summary,
                                     static_cast<size_t>(batch_tokens) * sizeof(TreeNodeLogitsSummary),
                                     cudaMemcpyDeviceToHost, compute_stream),
                     "D2H h_tree_summary_pin", out_error) ||
            !cuda_ok(cudaStreamSynchronize(compute_stream), "sync tree summary", out_error)) {
            return false;
        }

        out_lm_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return true;
    }
};

// ============================================================================
// Qwen3MoeRuntime Public API
// ============================================================================

Qwen3MoeRuntime::Qwen3MoeRuntime()
    : impl_(std::make_unique<Impl>()) {}

Qwen3MoeRuntime::~Qwen3MoeRuntime() {
    shutdown();
}

Qwen3MoeRuntime::Qwen3MoeRuntime(Qwen3MoeRuntime&&) noexcept = default;
Qwen3MoeRuntime& Qwen3MoeRuntime::operator=(Qwen3MoeRuntime&&) noexcept = default;

bool Qwen3MoeRuntime::init(const std::string& model_path, const RuntimeConfig& cfg, std::string& out_error) {
    shutdown();
    out_error.clear();

    impl_->rt_cfg    = cfg;
    impl_->max_batch = std::clamp(cfg.max_batch_tokens, 1, kernels::kMaxMoeBatchTokens);

    const auto t_start = Clock::now();
    if (!GgufSplitLoader::load(model_path, impl_->index, out_error)) {
        return false;
    }
    impl_->index.config.runtime_max_seq_len = cfg.memory_opts.runtime_max_seq_len;

    if (!MemoryTierPlanner::compute_plan(impl_->index, cfg.memory_opts, impl_->plan_details, out_error)) {
        return false;
    }

    if (cfg.verbose_init) {
        std::cout << GgufSplitLoader::format_summary(impl_->index) << "\n";
        std::cout << MemoryTierPlanner::format_plan(impl_->plan_details, impl_->index) << "\n";
    }

    if (!impl_->streamer.open(impl_->index, out_error)) {
        shutdown();
        return false;
    }

    const auto t_hot0 = Clock::now();
    if (!impl_->hot_store.load_from_streamer(impl_->index, impl_->plan_details, impl_->streamer, out_error)) {
        shutdown();
        return false;
    }
    const double hot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_hot0).count();

    if (!impl_->cache.init(impl_->index, impl_->plan_details, cfg.memory_opts, out_error)) {
        shutdown();
        return false;
    }
    if (!impl_->bounce_tracker.init(impl_->cache.bounce_pool().num_slots())) {
        out_error = "BounceSlotTracker::init that bai.";
        shutdown();
        return false;
    }

    if (!impl_->vram_ring.allocate(
            impl_->plan_details.plan.vram_ring_slots,
            impl_->plan_details.plan.vram_ring_slot_bytes,
            out_error)) {
        shutdown();
        return false;
    }

    if (!impl_->layer_kernels.init(impl_->index.config, impl_->max_batch, out_error)) {
        shutdown();
        return false;
    }

    const auto& mcfg = impl_->index.config;
    const int   seq  = static_cast<int>(cfg.memory_opts.runtime_max_seq_len);
    impl_->kv_cache.num_layers   = static_cast<int>(mcfg.num_layers);
    impl_->kv_cache.max_seq_len  = seq;
    impl_->kv_cache.num_kv_heads = static_cast<int>(mcfg.num_kv_heads);
    impl_->kv_cache.head_dim     = static_cast<int>(mcfg.head_dim);

    const size_t kv_elems = static_cast<size_t>(mcfg.num_layers) * static_cast<size_t>(seq)
                          * static_cast<size_t>(mcfg.num_kv_heads) * static_cast<size_t>(mcfg.head_dim);
    const size_t sc_elems = static_cast<size_t>(mcfg.num_layers) * static_cast<size_t>(seq)
                          * static_cast<size_t>(mcfg.num_kv_heads);

    if (!cuda_ok(cudaMalloc(&impl_->kv_cache.k_cache,  kv_elems * sizeof(__nv_fp8_e4m3)), "cudaMalloc k_cache",  out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.v_cache,  kv_elems * sizeof(__nv_fp8_e4m3)), "cudaMalloc v_cache",  out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.k_scales, sc_elems * sizeof(__half)),        "cudaMalloc k_scales", out_error) ||
        !cuda_ok(cudaMalloc(&impl_->kv_cache.v_scales, sc_elems * sizeof(__half)),        "cudaMalloc v_scales", out_error)) {
        shutdown();
        return false;
    }

    impl_->embd_row_bytes = static_cast<size_t>(
        moe_quant_row_bytes(impl_->index.token_embd.quant_type, mcfg.hidden_dim)
    );
    impl_->lm_row_bytes = static_cast<size_t>(
        moe_quant_row_bytes(impl_->index.output.quant_type, mcfg.hidden_dim)
    );
    impl_->embd_cache.init(impl_->embd_row_bytes, kMaxEmbdRamCacheEntries);

    const size_t B     = static_cast<size_t>(impl_->max_batch);
    const size_t H     = static_cast<size_t>(mcfg.hidden_dim);
    const size_t E     = static_cast<size_t>(mcfg.num_experts);
    const size_t top_k = static_cast<size_t>(mcfg.top_k_experts);
    const size_t V     = static_cast<size_t>(mcfg.vocab_size);
    const size_t LK    = static_cast<size_t>(kLookaheadMaxTokens);

    if (!cuda_ok(cudaMalloc(&impl_->d_hidden,           B * H * sizeof(float)),                               "cudaMalloc d_hidden",         out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_embd_raw,         B * impl_->embd_row_bytes),                           "cudaMalloc d_embd_raw",       out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_logits_buf,       kLogitsDevBufFloats * sizeof(float)),                 "cudaMalloc d_logits_buf",     out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_grouped_tidx,     B * top_k * sizeof(int32_t)),                         "cudaMalloc d_grouped_tidx",   out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_grouped_tw,       B * top_k * sizeof(float)),                           "cudaMalloc d_grouped_tw",     out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_tree_pos_ids,     B * sizeof(int32_t)),                                 "cudaMalloc d_tree_pos_ids",   out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_tree_mask,        B * kernels::kMoeTreeMaskWords * sizeof(uint64_t)),   "cudaMalloc d_tree_mask",      out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_kv_accepted,      B * sizeof(int32_t)),                                 "cudaMalloc d_kv_accepted",    out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_lm_sub_summary,   B * kLmSubBlocks * sizeof(LmSubBlockSummary)),        "cudaMalloc d_lm_sub_sum",     out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_tree_summary,     B * sizeof(TreeNodeLogitsSummary)),                   "cudaMalloc d_tree_summary",   out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_child_toks,       B * kMaxNodeChildren * sizeof(int32_t)),              "cudaMalloc d_child_toks",     out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_child_cnts,       B * sizeof(int32_t)),                                 "cudaMalloc d_child_cnts",     out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_penalty_toks,     kMaxPenaltyToks * sizeof(int32_t)),                   "cudaMalloc d_penalty_toks",   out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_lookahead_norm,   LK * H * sizeof(float)),                              "cudaMalloc d_look_norm",      out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_lookahead_logits, LK * E * sizeof(float)),                              "cudaMalloc d_look_logits",    out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_lookahead_ids,    LK * top_k * sizeof(int32_t)),                        "cudaMalloc d_look_ids",       out_error) ||
        !cuda_ok(cudaMalloc(&impl_->d_lookahead_w,      LK * top_k * sizeof(float)),                          "cudaMalloc d_look_w",         out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_embd_raw_pin,      B * impl_->embd_row_bytes, cudaHostAllocDefault),        "cudaHostAlloc embd",    out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_topk_ids_pin,      B * top_k * sizeof(int32_t), cudaHostAllocDefault),      "cudaHostAlloc topids",  out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_topk_w_pin,        B * top_k * sizeof(float), cudaHostAllocDefault),        "cudaHostAlloc topw",    out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_grp_tidx_pin,      B * top_k * sizeof(int32_t), cudaHostAllocDefault),      "cudaHostAlloc grpi",    out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_grp_tw_pin,        B * top_k * sizeof(float), cudaHostAllocDefault),        "cudaHostAlloc grpw",    out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_logits_1tok_pin,   V * sizeof(float), cudaHostAllocDefault),                "cudaHostAlloc logits",  out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_tree_summary_pin,  B * sizeof(TreeNodeLogitsSummary), cudaHostAllocDefault),"cudaHostAlloc treesum", out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_lookahead_ids_pin, LK * top_k * sizeof(int32_t), cudaHostAllocDefault),     "cudaHostAlloc lookids", out_error) ||
        !cuda_ok(cudaHostAlloc(&impl_->h_lookahead_w_pin,   LK * top_k * sizeof(float), cudaHostAllocDefault),       "cudaHostAlloc lookw",   out_error)) {
        shutdown();
        return false;
    }

    if (!cuda_ok(cudaStreamCreateWithFlags(&impl_->h2d_stream, cudaStreamNonBlocking),     "create h2d_stream",     out_error) ||
        !cuda_ok(cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking), "create compute_stream", out_error) ||
        !cuda_ok(cudaEventCreateWithFlags(&impl_->router_done_ev, cudaEventDisableTiming), "create router_done_ev", out_error) ||
        !cuda_ok(cudaEventCreateWithFlags(&impl_->lm_ring_ready_ev, cudaEventDisableTiming), "create lm_ring_ev",   out_error)) {
        shutdown();
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!cuda_ok(cudaEventCreateWithFlags(&impl_->attn_h2d_done[i],  cudaEventDisableTiming), "create attn_h2d_ev",  out_error) ||
            !cuda_ok(cudaEventCreateWithFlags(&impl_->attn_comp_done[i], cudaEventDisableTiming), "create attn_comp_ev", out_error) ||
            !cuda_ok(cudaEventCreateWithFlags(&impl_->lm_h2d_done[i],    cudaEventDisableTiming), "create lm_h2d_ev",    out_error) ||
            !cuda_ok(cudaEventCreateWithFlags(&impl_->lm_comp_done[i],   cudaEventDisableTiming), "create lm_comp_ev",   out_error)) {
            shutdown();
            return false;
        }
    }

    impl_->past_len    = 0;
    impl_->initialized = true;

    if (cfg.verbose_init) {
        size_t free_v = 0ULL, tot_v = 0ULL;
        cudaMemGetInfo(&free_v, &tot_v);
        const double total_init_s = std::chrono::duration<double>(Clock::now() - t_start).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "[READY] Vortex-MoE 235B khoi tao trong " << total_init_s << " s (Hot Weights "
                  << (hot_ms / 1000.0) << " s)\n"
                  << "        VRAM Used = " << (static_cast<double>(tot_v - free_v) / kMiB)
                  << " MiB / " << (static_cast<double>(tot_v) / kMiB) << " MiB (Free = "
                  << (static_cast<double>(free_v) / kMiB) << " MiB)\n"
                  << "        Expert Cache = " << (impl_->cache.total_pinned_slots() + impl_->cache.total_pageable_slots())
                  << " experts (" << impl_->cache.total_pinned_slots() << " Pinned = "
                  << (static_cast<double>(impl_->cache.pinned_cache_bytes()) / kMiB) << " MiB + "
                  << impl_->cache.total_pageable_slots() << " Pageable = "
                  << (static_cast<double>(impl_->cache.pageable_cache_bytes()) / kMiB) << " MiB)\n\n";
    }

    return true;
}

void Qwen3MoeRuntime::shutdown() noexcept {
    if (impl_) {
        impl_->shutdown_all();
    }
}

bool Qwen3MoeRuntime::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

void Qwen3MoeRuntime::reset_kv_cache() noexcept {
    if (!impl_ || !impl_->initialized) return;
    impl_->drain_all_prefetches();
    cudaStreamSynchronize(impl_->h2d_stream);
    cudaStreamSynchronize(impl_->compute_stream);
    impl_->vram_ring.release_all_cache_pins(&impl_->cache);
    impl_->past_len = 0;
}

bool Qwen3MoeRuntime::prefill(
    const std::vector<int32_t>& prompt_tokens,
    std::vector<float>&         out_last_logits,
    std::string&                out_error,
    StepTiming*                 out_timing
) {
    out_error.clear();
    if (out_timing) *out_timing = StepTiming{};

    if (!is_initialized() || prompt_tokens.empty()) {
        out_error = "prefill: runtime chua khoi tao hoac prompt rong.";
        return false;
    }

    const int total_new = static_cast<int>(prompt_tokens.size());
    if (impl_->past_len + total_new > impl_->kv_cache.max_seq_len) {
        out_error = "prefill: vuot qua gioi han runtime_max_seq_len ("
                  + std::to_string(impl_->kv_cache.max_seq_len) + "). Hay go /reset.";
        return false;
    }

    const auto t_start = Clock::now();

    const bool prev_frozen   = impl_->cache.is_promotion_frozen();
    const bool should_freeze = impl_->rt_cfg.freeze_cache_on_prefill && (total_new >= 8)
                            && (impl_->cache.resident_count() > 0U);
    if (should_freeze) {
        impl_->cache.set_freeze_promotion(true);
    }

    int offset = 0;
    while (offset < total_new) {
        const int chunk_b        = std::min(impl_->max_batch, total_new - offset);
        const bool is_last_chunk = (offset + chunk_b == total_new);
        const bool use_lookahead = (chunk_b <= 16);

        std::vector<int32_t> chunk_toks(
            prompt_tokens.begin() + offset,
            prompt_tokens.begin() + offset + chunk_b
        );
        if (!impl_->load_embeddings_to_device(chunk_toks, out_error)) {
            impl_->drain_all_prefetches();
            if (should_freeze) impl_->cache.set_freeze_promotion(prev_frozen);
            return false;
        }

        for (uint32_t l = 0U; l < impl_->index.config.num_layers; ++l) {
            if (!impl_->run_layer_attention_and_router(l, chunk_b, nullptr, out_error, use_lookahead)) {
                impl_->drain_all_prefetches();
                if (should_freeze) impl_->cache.set_freeze_promotion(prev_frozen);
                return false;
            }
            const bool moe_ok = (chunk_b == 1)
                ? impl_->run_layer_moe_decode1(l, out_timing, out_error)
                : impl_->run_layer_moe_grouped(l, chunk_b, out_timing, out_error);
            if (!moe_ok) {
                impl_->drain_all_prefetches();
                if (should_freeze) impl_->cache.set_freeze_promotion(prev_frozen);
                return false;
            }
        }
        impl_->drain_all_prefetches();

        impl_->past_len += chunk_b;
        offset          += chunk_b;

        if (is_last_chunk) {
            double lm_ms = 0.0;
            if (!impl_->compute_lm_head_logits(chunk_b - 1, 1, out_last_logits, lm_ms, out_error)) {
                if (should_freeze) impl_->cache.set_freeze_promotion(prev_frozen);
                return false;
            }
            if (out_timing) out_timing->lm_head_ms += lm_ms;
        } else {
            cudaStreamSynchronize(impl_->compute_stream);
            impl_->vram_ring.release_all_cache_pins(&impl_->cache);
        }
    }

    if (should_freeze) {
        impl_->cache.set_freeze_promotion(prev_frozen);
    }

    if (out_timing) {
        out_timing->tokens_processed = static_cast<uint32_t>(total_new);
        out_timing->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    }
    return true;
}

bool Qwen3MoeRuntime::decode_step(
    int32_t             token_id,
    std::vector<float>& out_logits,
    std::string&        out_error,
    StepTiming*         out_timing
) {
    out_error.clear();
    if (out_timing) *out_timing = StepTiming{};

    if (!is_initialized()) {
        out_error = "decode_step: runtime chua khoi tao.";
        return false;
    }
    if (impl_->past_len + 1 > impl_->kv_cache.max_seq_len) {
        out_error = "decode_step: KV Cache da day (" + std::to_string(impl_->kv_cache.max_seq_len) + ").";
        return false;
    }

    const auto t_start = Clock::now();

    const std::vector<int32_t> one_tok = {token_id};
    if (!impl_->load_embeddings_to_device(one_tok, out_error)) {
        return false;
    }

    for (uint32_t l = 0U; l < impl_->index.config.num_layers; ++l) {
        if (!impl_->run_layer_attention_and_router(l, 1, nullptr, out_error, true) ||
            !impl_->run_layer_moe_decode1(l, out_timing, out_error)) {
            impl_->drain_all_prefetches();
            return false;
        }
    }
    impl_->drain_all_prefetches();

    impl_->past_len += 1;

    double lm_ms = 0.0;
    if (!impl_->compute_lm_head_logits(0, 1, out_logits, lm_ms, out_error)) {
        return false;
    }

    if (out_timing) {
        out_timing->tokens_processed = 1U;
        out_timing->lm_head_ms       = lm_ms;
        out_timing->total_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    }
    return true;
}

bool Qwen3MoeRuntime::verify_tree_step(
    const std::vector<int32_t>&  token_ids,
    const std::vector<int32_t>&  pos_ids,
    const std::vector<uint64_t>& tree_mask_words,
    std::vector<float>&          out_all_logits,
    std::string&                 out_error,
    StepTiming*                  out_timing
) {
    out_error.clear();
    if (out_timing) *out_timing = StepTiming{};

    if (!is_initialized() || token_ids.empty()) {
        out_error = "verify_tree_step: runtime chua khoi tao hoac token_ids rong.";
        return false;
    }

    const int B = static_cast<int>(token_ids.size());
    if (B > impl_->max_batch ||
        static_cast<int>(pos_ids.size()) != B ||
        tree_mask_words.size() != static_cast<size_t>(B) * static_cast<size_t>(kernels::kMoeTreeMaskWords)) {
        out_error = "verify_tree_step: kich thuoc token_ids / pos_ids / tree_mask khong hop le.";
        return false;
    }
    if (impl_->past_len + B > impl_->kv_cache.max_seq_len) {
        out_error = "verify_tree_step: vuot qua runtime_max_seq_len.";
        return false;
    }

    const auto t_start = Clock::now();

    if (!cuda_ok(cudaMemcpyAsync(impl_->d_tree_pos_ids, pos_ids.data(),
                                 static_cast<size_t>(B) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, impl_->compute_stream),
                 "H2D d_tree_pos_ids", out_error) ||
        !cuda_ok(cudaMemcpyAsync(impl_->d_tree_mask, tree_mask_words.data(),
                                 tree_mask_words.size() * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, impl_->compute_stream),
                 "H2D d_tree_mask", out_error)) {
        return false;
    }

    kernels::Qwen3TreeAttentionMeta tree_meta{impl_->d_tree_pos_ids, impl_->d_tree_mask};

    if (!impl_->load_embeddings_to_device(token_ids, out_error)) {
        return false;
    }

    const bool use_lookahead = (B <= 16);
    for (uint32_t l = 0U; l < impl_->index.config.num_layers; ++l) {
        if (!impl_->run_layer_attention_and_router(l, B, &tree_meta, out_error, use_lookahead)) {
            impl_->drain_all_prefetches();
            return false;
        }
        const bool moe_ok = (B == 1)
            ? impl_->run_layer_moe_decode1(l, out_timing, out_error)
            : impl_->run_layer_moe_grouped(l, B, out_timing, out_error);
        if (!moe_ok) {
            impl_->drain_all_prefetches();
            return false;
        }
    }
    impl_->drain_all_prefetches();

    double lm_ms = 0.0;
    if (!impl_->compute_lm_head_logits(0, B, out_all_logits, lm_ms, out_error)) {
        return false;
    }

    if (out_timing) {
        out_timing->tokens_processed = static_cast<uint32_t>(B);
        out_timing->lm_head_ms       = lm_ms;
        out_timing->total_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    }
    return true;
}

bool Qwen3MoeRuntime::verify_compact_tree(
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
    int                         spec_draft_topk
) {
    out_result = SpecVerifyResult{};
    out_error.clear();

    if (!is_initialized() || tree.num_nodes() <= 0 || max_emit_tokens <= 0) {
        out_error = "verify_compact_tree: tham so khong hop le hoac runtime chua khoi tao.";
        return false;
    }

    const int B = tree.num_nodes();
    if (B > impl_->max_batch ||
        static_cast<int>(tree.depth.size()) != B ||
        static_cast<int>(tree.parent_idx.size()) != B ||
        static_cast<int>(tree.draft_probs.size()) != B ||
        tree.tree_mask_words.size() != static_cast<size_t>(B) * static_cast<size_t>(kernels::kMoeTreeMaskWords) ||
        impl_->past_len + B > impl_->kv_cache.max_seq_len) {
        out_error = "verify_compact_tree: kich thuoc cay khong hop le hoac vuot qua gioi han KV/max_batch.";
        return false;
    }

    const auto t_start = Clock::now();

    // Tach biet past_len giua Target (235B) va Draft (1.7B): tu tinh RoPE pos_ids tu impl_->past_len cua Target
    const int target_base_past_len  = impl_->past_len;
    out_result.target_base_past_len = target_base_past_len;

    std::vector<int32_t> target_pos_ids(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        target_pos_ids[static_cast<size_t>(i)] = target_base_past_len + tree.depth[static_cast<size_t>(i)];
    }

    // 1. Xay dung danh sach con cua tung nut (sap xep giam dan theo xac suat Draft)
    std::vector<std::vector<int32_t>> children_of(static_cast<size_t>(B));
    for (int i = 1; i < B; ++i) {
        const int32_t p = tree.parent_idx[static_cast<size_t>(i)];
        if (p >= 0 && p < B) {
            children_of[static_cast<size_t>(p)].push_back(i);
        }
    }
    std::vector<int32_t> child_toks_flat(static_cast<size_t>(B) * static_cast<size_t>(kMaxNodeChildren), -1);
    std::vector<int32_t> child_cnts(static_cast<size_t>(B), 0);
    for (int u = 0; u < B; ++u) {
        auto& ch = children_of[static_cast<size_t>(u)];
        std::sort(ch.begin(), ch.end(), [&](int32_t a, int32_t b) {
            return tree.draft_probs[static_cast<size_t>(a)] > tree.draft_probs[static_cast<size_t>(b)];
        });
        if (ch.size() > static_cast<size_t>(kMaxNodeChildren)) {
            ch.resize(static_cast<size_t>(kMaxNodeChildren));
        }
        child_cnts[static_cast<size_t>(u)] = static_cast<int32_t>(ch.size());
        for (size_t c = 0ULL; c < ch.size(); ++c) {
            child_toks_flat[static_cast<size_t>(u) * static_cast<size_t>(kMaxNodeChildren) + c] =
                tree.token_ids[static_cast<size_t>(ch[c])];
        }
    }

    // 2. Gom danh sach token phat lap tu (<= kMaxPenaltyToks)
    std::vector<int32_t> penalty_toks;
    if (sampling.repeat_penalty > 1.0f && !recent_tokens.empty() && sampling.repeat_last_n > 0) {
        const size_t start = (recent_tokens.size() > static_cast<size_t>(sampling.repeat_last_n))
                           ? (recent_tokens.size() - static_cast<size_t>(sampling.repeat_last_n))
                           : 0ULL;
        penalty_toks.assign(recent_tokens.begin() + static_cast<std::ptrdiff_t>(start), recent_tokens.end());
        std::sort(penalty_toks.begin(), penalty_toks.end());
        penalty_toks.erase(std::unique(penalty_toks.begin(), penalty_toks.end()), penalty_toks.end());
        if (penalty_toks.size() > static_cast<size_t>(kMaxPenaltyToks)) {
            penalty_toks.resize(static_cast<size_t>(kMaxPenaltyToks));
        }
    }

    // 3. Chay toan bo 94 layers cho B nut cay Speculative (bat Cross-Layer Lookahead Prefetch)
    if (!cuda_ok(cudaMemcpyAsync(impl_->d_tree_pos_ids, target_pos_ids.data(),
                                 static_cast<size_t>(B) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, impl_->compute_stream),
                 "H2D d_tree_pos_ids", out_error) ||
        !cuda_ok(cudaMemcpyAsync(impl_->d_tree_mask, tree.tree_mask_words.data(),
                                 tree.tree_mask_words.size() * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, impl_->compute_stream),
                 "H2D d_tree_mask", out_error)) {
        return false;
    }

    kernels::Qwen3TreeAttentionMeta tree_meta{impl_->d_tree_pos_ids, impl_->d_tree_mask};

    if (!impl_->load_embeddings_to_device(tree.token_ids, out_error)) {
        return false;
    }

    for (uint32_t l = 0U; l < impl_->index.config.num_layers; ++l) {
        if (!impl_->run_layer_attention_and_router(l, B, &tree_meta, out_error, true)) {
            impl_->drain_all_prefetches();
            return false;
        }
        const bool moe_ok = (B == 1)
            ? impl_->run_layer_moe_decode1(l, &out_result.timing, out_error)
            : impl_->run_layer_moe_grouped(l, B, &out_result.timing, out_error, true, spec_draft_topk);
        if (!moe_ok) {
            impl_->drain_all_prefetches();
            return false;
        }
    }
    impl_->drain_all_prefetches();

    // 4. GPU-side Streaming Top-32 + Exact LogSumExp (chi D2H ~5 KiB!)
    double lm_ms = 0.0;
    if (!impl_->compute_lm_head_tree_summary(
            B, child_toks_flat, child_cnts, penalty_toks, sampling.repeat_penalty, lm_ms, out_error)) {
        return false;
    }

    // 5. Kiem duyet cay Speculative tu goc u = 0
    auto is_stop = [&](int32_t tok) noexcept -> bool {
        return tok == stop_eos_id || tok == stop_im_end_id || tok == stop_eot_id;
    };

    const bool greedy_mode = (sampling.temperature <= 0.0f || sampling.top_k == 1);
    const int  eff_top_k   = (sampling.top_k > 0) ? std::min(sampling.top_k, kVerifyTopK) : kVerifyTopK;

    out_result.accepted_nodes.reserve(static_cast<size_t>(B));
    out_result.emitted_tokens.reserve(static_cast<size_t>(B));
    out_result.accepted_nodes.push_back(0); // Nut 0 la root_token da in o luot truoc

    int32_t cur_u = 0;

    for (;;) {
        const TreeNodeLogitsSummary& sum = impl_->h_tree_summary_pin[cur_u];
        const double inv_sum_full = (sum.sum_exp > 0.0f) ? (1.0 / static_cast<double>(sum.sum_exp)) : 0.0;

        // Xac suat Softmax toan vocab cho Top-3 (phuc vu ca Lossless Greedy lan Top-3 Near-Optimal)
        std::array<double, 3> p_full_top3{0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) {
            if (sum.top_ids[i] >= 0) {
                p_full_top3[static_cast<size_t>(i)] =
                    std::exp(static_cast<double>(sum.top_vals[i] - sum.max_logit)) * inv_sum_full;
            }
        }
        const int32_t top1_id  = (sum.top_ids[0] >= 0) ? sum.top_ids[0] : 0;
        const double  p_full_1 = p_full_top3[0];

        // Xay dung phan bo chon mau p_samp (neu stochastic)
        std::array<double, kVerifyTopK> p_samp{};
        int keep_k = 1;
        if (!greedy_mode) {
            const float inv_t = 1.0f / sampling.temperature;
            const float m0    = sum.top_vals[0];
            double s_p = 0.0;
            int valid_k = 0;
            for (int i = 0; i < eff_top_k; ++i) {
                if (sum.top_ids[i] < 0) break;
                const double p = std::exp(static_cast<double>((sum.top_vals[i] - m0) * inv_t));
                p_samp[static_cast<size_t>(i)] = p;
                s_p += p;
                ++valid_k;
            }
            if (valid_k > 0 && s_p > 0.0) {
                for (int i = 0; i < valid_k; ++i) p_samp[static_cast<size_t>(i)] /= s_p;
                keep_k = valid_k;
                if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
                    double cum = 0.0;
                    for (int i = 0; i < valid_k; ++i) {
                        cum += p_samp[static_cast<size_t>(i)];
                        if (cum >= static_cast<double>(sampling.top_p)) {
                            keep_k = i + 1;
                            break;
                        }
                    }
                    double ksum = 0.0;
                    for (int i = 0; i < keep_k; ++i) ksum += p_samp[static_cast<size_t>(i)];
                    if (ksum > 0.0) {
                        for (int i = 0; i < keep_k; ++i) p_samp[static_cast<size_t>(i)] /= ksum;
                    }
                }
            } else {
                p_samp[0] = 1.0;
                keep_k    = 1;
            }
        }

        // Kiem duyet cac nhanh con cua cur_u
        const auto& ch_list = children_of[static_cast<size_t>(cur_u)];
        int32_t accepted_child = -1;

        std::array<double, kVerifyTopK> p_res = p_samp;
        double res_mass = 1.0;

        for (size_t ci = 0ULL; ci < ch_list.size(); ++ci) {
            const int32_t cid  = ch_list[ci];
            const int32_t ctok = tree.token_ids[static_cast<size_t>(cid)];

            if (greedy_mode) {
                if (ctok == top1_id) {
                    accepted_child = cid;
                    break;
                }
                if (accept_ratio < 1.0f) {
                    // Top-3 Near-Optimal Acceptance: chap nhan neu nam trong Top-3 va p >= ratio * p_top1
                    for (int r = 1; r < 3; ++r) {
                        if (sum.top_ids[r] == ctok &&
                            p_full_top3[static_cast<size_t>(r)] >= static_cast<double>(accept_ratio) * p_full_1) {
                            accepted_child = cid;
                            break;
                        }
                    }
                    if (accepted_child >= 0) break;
                }
            } else {
                // Che do Stochastic: kiem tra Top-3 ratio truoc (neu accept_ratio < 1.0), sau do Rejection Sampling
                if (accept_ratio < 1.0f) {
                    for (int r = 0; r < 3; ++r) {
                        if (sum.top_ids[r] == ctok &&
                            p_full_top3[static_cast<size_t>(r)] >= static_cast<double>(accept_ratio) * p_full_1) {
                            accepted_child = cid;
                            break;
                        }
                    }
                    if (accepted_child >= 0) break;
                }

                int found_pos = -1;
                for (int r = 0; r < keep_k; ++r) {
                    if (sum.top_ids[r] == ctok) { found_pos = r; break; }
                }
                const double p_t = (found_pos >= 0) ? p_res[static_cast<size_t>(found_pos)] : 0.0;
                const double q_d = std::max(1e-6, static_cast<double>(tree.draft_probs[static_cast<size_t>(cid)]));

                if (p_t > 0.0) {
                    const double u01 = rand_uniform_01(rng_state);
                    if (u01 <= std::min(1.0, p_t / q_d)) {
                        accepted_child = cid;
                        break;
                    }
                    // Tu choi nhanh -> giam phan xac suat da kiem tra cho residual sampling
                    const double dec = std::min(p_res[static_cast<size_t>(found_pos)], q_d);
                    p_res[static_cast<size_t>(found_pos)] -= dec;
                    res_mass -= dec;
                }
            }
        }

        if (accepted_child >= 0) {
            const int32_t tok = tree.token_ids[static_cast<size_t>(accepted_child)];
            if (is_stop(tok)) {
                // Gap stop token: dung ngay, khong nap stop token vao KV Cache!
                out_result.hit_stop_token  = true;
                out_result.next_root_token = -1;
                break;
            }

            out_result.emitted_tokens.push_back(tok);
            ++out_result.draft_accepted;

            if (static_cast<int>(out_result.emitted_tokens.size()) >= max_emit_tokens) {
                // Cham tran max_tokens: giu tok lam next_root_token (chua nap KV) va dung
                out_result.next_root_token = tok;
                break;
            }

            // Chap nhan nut con va tiep tuc mo rong xuong sau hon
            out_result.accepted_nodes.push_back(accepted_child);
            cur_u = accepted_child;
            continue;
        }

        // Khong co nhanh con nao duoc chap nhan (hoac cur_u la nut la) -> phat 1 Bonus Token tu cur_u!
        int32_t bonus_tok = top1_id;
        if (!greedy_mode) {
            const auto& dist_arr = (res_mass > 1e-9) ? p_res : p_samp;
            double total_w = 0.0;
            for (int r = 0; r < keep_k; ++r) total_w += dist_arr[static_cast<size_t>(r)];
            if (total_w > 0.0) {
                const double u = rand_uniform_01(rng_state) * total_w;
                double acc = 0.0;
                bonus_tok = sum.top_ids[keep_k - 1];
                for (int r = 0; r < keep_k; ++r) {
                    acc += dist_arr[static_cast<size_t>(r)];
                    if (u <= acc) {
                        bonus_tok = sum.top_ids[r];
                        break;
                    }
                }
            }
        }

        if (is_stop(bonus_tok)) {
            out_result.hit_stop_token  = true;
            out_result.next_root_token = -1;
        } else {
            out_result.emitted_tokens.push_back(bonus_tok);
            out_result.next_root_token = bonus_tok;
        }
        break;
    }

    out_result.timing.tokens_processed = static_cast<uint32_t>(B);
    out_result.timing.lm_head_ms       = lm_ms;
    out_result.timing.total_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return true;
}

bool Qwen3MoeRuntime::commit_accepted_tree_nodes(
    int                         base_past_len,
    const std::vector<int32_t>& accepted_nodes,
    std::string&                out_error
) {
    out_error.clear();
    if (!is_initialized() || accepted_nodes.empty()) {
        out_error = "commit_accepted_tree_nodes: tham so khong hop le.";
        return false;
    }
    const int n = static_cast<int>(accepted_nodes.size());
    if (n > impl_->max_batch || base_past_len + n > impl_->kv_cache.max_seq_len) {
        out_error = "commit_accepted_tree_nodes: vuot qua gioi han max_batch hoac max_seq_len.";
        return false;
    }

    if (!cuda_ok(cudaMemcpyAsync(impl_->d_kv_accepted, accepted_nodes.data(),
                                 static_cast<size_t>(n) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, impl_->compute_stream),
                 "H2D d_kv_accepted", out_error)) {
        return false;
    }

    if (!kernels::compact_qwen3_fp8_kv_cache(
            impl_->kv_cache, base_past_len, impl_->d_kv_accepted, n, impl_->compute_stream)) {
        out_error = "compact_qwen3_fp8_kv_cache that bai.";
        return false;
    }

    cudaStreamSynchronize(impl_->compute_stream);
    impl_->past_len = base_past_len + n;
    return true;
}

int32_t Qwen3MoeRuntime::sample_next_token(
    const std::vector<float>&   logits,
    const std::vector<int32_t>& recent_tokens,
    const SamplingParams&       params,
    uint64_t&                   rng_state
) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) return 0;

    std::vector<float> work = logits;

    if (params.repeat_penalty > 1.0f && !recent_tokens.empty() && params.repeat_last_n > 0) {
        const size_t start = (recent_tokens.size() > static_cast<size_t>(params.repeat_last_n))
                           ? (recent_tokens.size() - static_cast<size_t>(params.repeat_last_n))
                           : 0ULL;
        std::vector<int32_t> uniq(recent_tokens.begin() + static_cast<std::ptrdiff_t>(start), recent_tokens.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        for (int32_t tid : uniq) {
            if (tid >= 0 && tid < V) {
                float& val = work[static_cast<size_t>(tid)];
                val = (val > 0.0f) ? (val / params.repeat_penalty) : (val * params.repeat_penalty);
            }
        }
    }

    if (params.temperature <= 0.0f || params.top_k == 1) {
        int32_t best_id  = 0;
        float   best_val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (work[static_cast<size_t>(i)] > best_val) {
                best_val = work[static_cast<size_t>(i)];
                best_id  = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }

    const int k = (params.top_k > 0 && params.top_k < V) ? params.top_k : std::min(V, 256);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        cand.emplace_back(work[static_cast<size_t>(i)], static_cast<int32_t>(i));
    }

    std::partial_sort(
        cand.begin(),
        cand.begin() + k,
        cand.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );
    cand.resize(static_cast<size_t>(k));

    const float inv_temp = 1.0f / params.temperature;
    const float max_l    = cand[0].first;
    std::vector<double> probs(static_cast<size_t>(k), 0.0);
    double sum_p = 0.0;
    for (int i = 0; i < k; ++i) {
        const double p = std::exp(static_cast<double>((cand[static_cast<size_t>(i)].first - max_l) * inv_temp));
        probs[static_cast<size_t>(i)] = p;
        sum_p += p;
    }

    if (sum_p <= 0.0) {
        return cand[0].second;
    }
    for (double& p : probs) p /= sum_p;

    int keep = k;
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[static_cast<size_t>(i)];
            if (cum >= static_cast<double>(params.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    double keep_sum = 0.0;
    for (int i = 0; i < keep; ++i) keep_sum += probs[static_cast<size_t>(i)];

    const double u = rand_uniform_01(rng_state) * keep_sum;

    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (u <= acc) {
            return cand[static_cast<size_t>(i)].second;
        }
    }
    return cand[static_cast<size_t>(keep - 1)].second;
}

const MoeModelIndex& Qwen3MoeRuntime::model_index() const noexcept { return impl_->index; }
const Qwen3MoeConfig& Qwen3MoeRuntime::config() const noexcept { return impl_->index.config; }
const MemoryPlanDetails& Qwen3MoeRuntime::plan_details() const noexcept { return impl_->plan_details; }
int Qwen3MoeRuntime::past_len() const noexcept { return impl_ ? impl_->past_len : 0; }
int Qwen3MoeRuntime::max_seq_len() const noexcept { return impl_ ? impl_->kv_cache.max_seq_len : 0; }

ExpertCacheStats Qwen3MoeRuntime::cache_stats() const noexcept {
    return impl_ ? impl_->cache.get_stats() : ExpertCacheStats{};
}

MoeIoStats Qwen3MoeRuntime::io_stats() const noexcept {
    return impl_ ? impl_->streamer.get_stats() : MoeIoStats{};
}

void Qwen3MoeRuntime::reset_perf_counters() noexcept {
    if (!impl_) return;
    impl_->cache.reset_stats();
    impl_->streamer.reset_stats();
}

uint32_t Qwen3MoeRuntime::cache_resident_count() const noexcept {
    return impl_ ? impl_->cache.resident_count() : 0U;
}

uint32_t Qwen3MoeRuntime::cache_total_slots() const noexcept {
    return impl_ ? (impl_->cache.total_pinned_slots() + impl_->cache.total_pageable_slots()) : 0U;
}

} // namespace vortex::moe
