// core_engine/src/runtime/deepseek_v3_runtime.cu
#include "runtime/deepseek_v3_runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace vortex::deepseek {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool check_cuda(cudaError_t err, const char* what, std::string& out_error) {
    if (err == cudaSuccess) {
        return true;
    }
    std::ostringstream oss;
    oss << "[CUDA Error] " << what << ": " << cudaGetErrorString(err)
        << " (" << static_cast<int>(err) << ")";
    out_error = oss.str();
    return false;
}

template <int N>
struct PriorityTag : PriorityTag<N - 1> {};
template <>
struct PriorityTag<0> {};

// Truy cap tuong thich ten truong trong vortex::moe::ExpertBounceLayout
template <typename T>
auto get_off_gate_impl(const T& l, PriorityTag<3>) noexcept -> decltype(static_cast<uint64_t>(l.off_gate)) {
    return static_cast<uint64_t>(l.off_gate);
}
template <typename T>
auto get_off_gate_impl(const T& l, PriorityTag<2>) noexcept -> decltype(static_cast<uint64_t>(l.gate_offset)) {
    return static_cast<uint64_t>(l.gate_offset);
}
template <typename T>
auto get_off_gate_impl(const T& l, PriorityTag<1>) noexcept -> decltype(static_cast<uint64_t>(l.gate_off)) {
    return static_cast<uint64_t>(l.gate_off);
}
template <typename T>
auto get_off_gate_impl(const T& l, PriorityTag<0>) noexcept -> decltype(static_cast<uint64_t>(l.offset_gate)) {
    return static_cast<uint64_t>(l.offset_gate);
}

template <typename T>
auto get_off_up_impl(const T& l, PriorityTag<3>) noexcept -> decltype(static_cast<uint64_t>(l.off_up)) {
    return static_cast<uint64_t>(l.off_up);
}
template <typename T>
auto get_off_up_impl(const T& l, PriorityTag<2>) noexcept -> decltype(static_cast<uint64_t>(l.up_offset)) {
    return static_cast<uint64_t>(l.up_offset);
}
template <typename T>
auto get_off_up_impl(const T& l, PriorityTag<1>) noexcept -> decltype(static_cast<uint64_t>(l.up_off)) {
    return static_cast<uint64_t>(l.up_off);
}
template <typename T>
auto get_off_up_impl(const T& l, PriorityTag<0>) noexcept -> decltype(static_cast<uint64_t>(l.offset_up)) {
    return static_cast<uint64_t>(l.offset_up);
}

template <typename T>
auto get_off_down_impl(const T& l, PriorityTag<3>) noexcept -> decltype(static_cast<uint64_t>(l.off_down)) {
    return static_cast<uint64_t>(l.off_down);
}
template <typename T>
auto get_off_down_impl(const T& l, PriorityTag<2>) noexcept -> decltype(static_cast<uint64_t>(l.down_offset)) {
    return static_cast<uint64_t>(l.down_offset);
}
template <typename T>
auto get_off_down_impl(const T& l, PriorityTag<1>) noexcept -> decltype(static_cast<uint64_t>(l.down_off)) {
    return static_cast<uint64_t>(l.down_off);
}
template <typename T>
auto get_off_down_impl(const T& l, PriorityTag<0>) noexcept -> decltype(static_cast<uint64_t>(l.offset_down)) {
    return static_cast<uint64_t>(l.offset_down);
}

template <typename T>
inline uint64_t layout_off_gate(const T& l) noexcept {
    return get_off_gate_impl(l, PriorityTag<3>{});
}
template <typename T>
inline uint64_t layout_off_up(const T& l) noexcept {
    return get_off_up_impl(l, PriorityTag<3>{});
}
template <typename T>
inline uint64_t layout_off_down(const T& l) noexcept {
    return get_off_down_impl(l, PriorityTag<3>{});
}

// Truy cap chinh xac tong byte NVMe da doc trong vortex::moe::MoeIoStats
// Uu tien total_disk_bytes / total_sector_bytes / total_payload_bytes de in dung NVMe: X.XX GiB (Y.YY GiB/s)
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<7>) noexcept
    -> decltype(static_cast<uint64_t>(s.total_disk_bytes) + static_cast<uint64_t>(s.total_payload_bytes)) {
    const uint64_t disk_b = static_cast<uint64_t>(s.total_disk_bytes);
    return (disk_b > 0ULL) ? disk_b : static_cast<uint64_t>(s.total_payload_bytes);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<6>) noexcept
    -> decltype(static_cast<uint64_t>(s.total_sector_bytes) + static_cast<uint64_t>(s.total_payload_bytes)) {
    const uint64_t sec_b = static_cast<uint64_t>(s.total_sector_bytes);
    return (sec_b > 0ULL) ? sec_b : static_cast<uint64_t>(s.total_payload_bytes);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<5>) noexcept -> decltype(static_cast<uint64_t>(s.total_sector_bytes)) {
    return static_cast<uint64_t>(s.total_sector_bytes);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<4>) noexcept -> decltype(static_cast<uint64_t>(s.total_payload_bytes)) {
    return static_cast<uint64_t>(s.total_payload_bytes);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<3>) noexcept -> decltype(static_cast<uint64_t>(s.bytes_read)) {
    return static_cast<uint64_t>(s.bytes_read);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<2>) noexcept -> decltype(static_cast<uint64_t>(s.total_bytes_read)) {
    return static_cast<uint64_t>(s.total_bytes_read);
}
template <typename T>
auto get_io_bytes_impl(const T& s, PriorityTag<1>) noexcept
    -> decltype(static_cast<uint64_t>(s.async_bytes_read + s.sync_bytes_read)) {
    return static_cast<uint64_t>(s.async_bytes_read + s.sync_bytes_read);
}
template <typename T>
uint64_t get_io_bytes_impl(const T&, PriorityTag<0>) noexcept {
    return 0ULL;
}

template <typename T>
inline uint64_t io_stats_bytes_read(const T& s) noexcept {
    return get_io_bytes_impl(s, PriorityTag<7>{});
}

// Kiem tra ton tai trong ExpertCache khong lam nhieu bo dem hits/misses (neu co contains/has)
template <typename CacheT>
auto cache_contains_ro_impl(const CacheT& cache, vortex::moe::ExpertKey key, PriorityTag<2>) noexcept
    -> decltype(static_cast<bool>(cache.contains(key))) {
    return static_cast<bool>(cache.contains(key));
}
template <typename CacheT>
auto cache_contains_ro_impl(const CacheT& cache, vortex::moe::ExpertKey key, PriorityTag<1>) noexcept
    -> decltype(static_cast<bool>(cache.has(key))) {
    return static_cast<bool>(cache.has(key));
}
template <typename CacheT>
bool cache_contains_ro_impl(const CacheT&, vortex::moe::ExpertKey, PriorityTag<0>) noexcept {
    return false;
}

template <typename CacheT>
inline bool cache_contains_readonly(const CacheT& cache, vortex::moe::ExpertKey key) noexcept {
    return cache_contains_ro_impl(cache, key, PriorityTag<2>{});
}

// Goi encode() tuong thich tren DeepSeekTokenizer de nap bang mau cu phap C++/Python/Markdown
template <typename Tok>
auto tokenizer_encode_impl(const Tok& tok, const std::string& text, PriorityTag<3>)
    -> std::enable_if_t<std::is_same_v<decltype(tok.encode(text, false)), std::vector<int32_t>>, std::vector<int32_t>> {
    return tok.encode(text, false);
}
template <typename Tok>
auto tokenizer_encode_impl(const Tok& tok, const std::string& text, PriorityTag<2>)
    -> std::enable_if_t<std::is_same_v<decltype(tok.encode(text)), std::vector<int32_t>>, std::vector<int32_t>> {
    return tok.encode(text);
}
template <typename Tok>
auto tokenizer_encode_impl(const Tok& tok, const std::string& text, PriorityTag<1>)
    -> decltype(tok.encode(text, std::declval<std::vector<int32_t>&>(), false), std::vector<int32_t>{}) {
    std::vector<int32_t> out;
    tok.encode(text, out, false);
    return out;
}
template <typename Tok>
std::vector<int32_t> tokenizer_encode_impl(const Tok&, const std::string&, PriorityTag<0>) {
    return {};
}

template <typename Tok>
inline std::vector<int32_t> tokenizer_encode_snippet(const Tok& tok, const std::string& text) {
    return tokenizer_encode_impl(tok, text, PriorityTag<3>{});
}

// GPU Argmax 1024-thread warp-shuffle reduction cho ca B vi tri song song (blockIdx.x = batch_idx)
__global__ void ds_argmax_f32_batch_kernel(
    const float* __restrict__ logits,
    int                       vocab_size,
    int32_t* __restrict__     out_idx,
    float* __restrict__       out_val
) {
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = logits + static_cast<size_t>(b) * static_cast<size_t>(vocab_size);

    float   best_val = -3.402823466e+38f;
    int32_t best_idx = 0;

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = row[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float   other_v = __shfl_down_sync(0xFFFFFFFFU, best_val, offset);
        const int32_t other_i = __shfl_down_sync(0xFFFFFFFFU, best_idx, offset);
        if (other_v > best_val || (other_v == best_val && other_i < best_idx)) {
            best_val = other_v;
            best_idx = other_i;
        }
    }

    __shared__ float   s_vals[32];
    __shared__ int32_t s_idxs[32];

    if (lane == 0) {
        s_vals[warp] = best_val;
        s_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        const int num_warps = blockDim.x >> 5;
        best_val = (lane < num_warps) ? s_vals[lane] : -3.402823466e+38f;
        best_idx = (lane < num_warps) ? s_idxs[lane] : 0;

        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   other_v = __shfl_down_sync(0xFFFFFFFFU, best_val, offset);
            const int32_t other_i = __shfl_down_sync(0xFFFFFFFFU, best_idx, offset);
            if (other_v > best_val || (other_v == best_val && other_i < best_idx)) {
                best_val = other_v;
                best_idx = other_i;
            }
        }

        if (lane == 0) {
            out_idx[b] = best_idx;
            out_val[b] = best_val;
        }
    }
}

void destroy_event_safe(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        cudaEventDestroy(ev);
        ev = nullptr;
    }
}

void destroy_stream_safe(cudaStream_t& st) noexcept {
    if (st != nullptr) {
        cudaStreamDestroy(st);
        st = nullptr;
    }
}

void free_device_safe(void*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
void free_device_typed(T*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
void free_host_pinned_typed(T*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

} // namespace

// ============================================================================
// DeepSeekSuffixSpeculator (Zero-VRAM Multi-Order 1..5-Gram + Syntax Patterns)
// ============================================================================

uint64_t DeepSeekSuffixSpeculator::hash_ngram(const int32_t* toks, uint32_t len) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
    for (uint32_t i = 0U; i < len; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        h ^= x;
        h *= 1099511628211ULL;
    }
    return h;
}

void DeepSeekSuffixSpeculator::clear_history() noexcept {
    history_.clear();
    for (uint32_t o = 0U; o < kMaxOrder; ++o) {
        live_index_[o].clear();
    }
}

void DeepSeekSuffixSpeculator::reset_all() noexcept {
    clear_history();
    syntax_seeded_ = false;
    syntax_corpus_.clear();
    for (uint32_t o = 0U; o < kMaxOrder; ++o) {
        syntax_index_[o].clear();
    }
}

void DeepSeekSuffixSpeculator::rebuild_live_index() noexcept {
    for (uint32_t o = 0U; o < kMaxOrder; ++o) {
        live_index_[o].clear();
    }
    const uint32_t n = static_cast<uint32_t>(history_.size());
    for (uint32_t end_pos = 1U; end_pos <= n; ++end_pos) {
        const uint32_t max_o = std::min(kMaxOrder, end_pos);
        for (uint32_t order = 1U; order <= max_o; ++order) {
            const uint64_t h = hash_ngram(history_.data() + (end_pos - order), order);
            live_index_[order - 1U][h].push(end_pos);
        }
    }
}

void DeepSeekSuffixSpeculator::observe_token(int32_t token_id) {
    if (token_id < 0) {
        return;
    }
    history_.push_back(token_id);
    if (history_.size() > kMaxHistoryTokens) {
        const size_t drop = kMaxHistoryTokens / 4U;
        history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(drop));
        rebuild_live_index();
        return;
    }

    const uint32_t end_pos = static_cast<uint32_t>(history_.size());
    const uint32_t max_o   = std::min(kMaxOrder, end_pos);
    for (uint32_t order = 1U; order <= max_o; ++order) {
        const uint64_t h = hash_ngram(history_.data() + (end_pos - order), order);
        live_index_[order - 1U][h].push(end_pos);
    }
}

void DeepSeekSuffixSpeculator::observe_tokens(const std::vector<int32_t>& tokens) {
    for (int32_t tid : tokens) {
        observe_token(tid);
    }
}

void DeepSeekSuffixSpeculator::truncate_history(size_t new_size) noexcept {
    if (new_size >= history_.size()) {
        return;
    }
    history_.resize(new_size);
    rebuild_live_index();
}

void DeepSeekSuffixSpeculator::seed_syntax_patterns(const DeepSeekTokenizer& tokenizer) {
    if (syntax_seeded_) {
        return;
    }
    syntax_seeded_ = true;
    syntax_corpus_.clear();
    for (uint32_t o = 0U; o < kMaxOrder; ++o) {
        syntax_index_[o].clear();
    }

    // Bang mau cu phap pho bien cua C++, Python va Markdown (0 MB VRAM)
    static const char* kSyntaxSnippets[] = {
        "```cpp\n#include <iostream>\n#include <vector>\n#include <string>\n#include <algorithm>\n\nint main() {\n    return 0;\n}\n```\n",
        "```python\nimport os\nimport sys\nimport math\nimport json\nimport numpy as np\n\ndef main():\n    pass\n\nif __name__ == \"__main__\":\n    main()\n```\n",
        "for (int i = 0; i < n; ++i) {\n",
        "for (size_t i = 0; i < vec.size(); ++i) {\n",
        "std::cout << ",
        "std::vector<int>",
        "std::unordered_map<",
        "std::string ",
        "template <typename T>\n",
        "namespace ",
        "const auto& ",
        "nullptr",
        "return true;\n",
        "return false;\n",
        "def __init__(self",
        "for i in range(len(",
        "return None\n",
        "try:\n    ",
        "except Exception as e:\n",
        "### ",
        "\n1. **",
        "\n2. **",
        "\n3. **",
        "\n- **",
        "\n| ",
        " | ",
        "|\n|---|---|\n",
        "**Lưu ý:** ",
        "**Ví dụ:** ",
        "**Kết luận:** "
    };

    for (const char* snippet : kSyntaxSnippets) {
        std::vector<int32_t> toks = tokenizer_encode_snippet(tokenizer, std::string(snippet));
        if (toks.size() < 2U) {
            continue;
        }
        const uint32_t start = static_cast<uint32_t>(syntax_corpus_.size());
        for (int32_t tid : toks) {
            if (tid >= 0) {
                syntax_corpus_.push_back(tid);
            }
        }
        const uint32_t stop = static_cast<uint32_t>(syntax_corpus_.size());
        for (uint32_t end_pos = start + 1U; end_pos < stop; ++end_pos) {
            const uint32_t avail = end_pos - start;
            const uint32_t max_o = std::min(kMaxOrder, avail);
            for (uint32_t order = 1U; order <= max_o; ++order) {
                const uint64_t h = hash_ngram(syntax_corpus_.data() + (end_pos - order), order);
                syntax_index_[order - 1U][h] = end_pos;
            }
        }
        syntax_corpus_.push_back(-1); // Dau phan cach giua cac snippet
    }
}

std::vector<int32_t> DeepSeekSuffixSpeculator::propose(int32_t current_token, uint32_t max_draft_tokens) const {
    std::vector<int32_t> out;
    if (max_draft_tokens == 0U || current_token < 0) {
        return out;
    }

    // Ghep duoi lich su gan nhat + current_token thanh cua so toi da 5 tokens
    int32_t  tail[kMaxOrder];
    uint32_t tail_len = 0U;
    const size_t hist_n = history_.size();
    const size_t take_h = std::min<size_t>(hist_n, static_cast<size_t>(kMaxOrder - 1U));
    for (size_t i = hist_n - take_h; i < hist_n; ++i) {
        tail[tail_len++] = history_[i];
    }
    tail[tail_len++] = current_token;

    // 1. Uu tien khop da bac 5 -> 2 trong lich su phien hoi thoai (Suffix Automaton / Multi-Order N-Gram)
    for (uint32_t order = tail_len; order >= 2U; --order) {
        const uint64_t h  = hash_ngram(tail + (tail_len - order), order);
        const auto     it = live_index_[order - 1U].find(h);
        if (it == live_index_[order - 1U].end()) {
            continue;
        }
        const PosPair& pp = it->second;
        uint32_t match_end = PosPair::kNone;
        if (pp.last_end != PosPair::kNone && pp.last_end < hist_n) {
            match_end = pp.last_end;
        } else if (pp.prev_end != PosPair::kNone && pp.prev_end < hist_n) {
            match_end = pp.prev_end;
        }
        if (match_end != PosPair::kNone) {
            const uint32_t can_take = std::min<uint32_t>(
                max_draft_tokens,
                static_cast<uint32_t>(hist_n - match_end)
            );
            out.reserve(can_take);
            for (uint32_t k = 0U; k < can_take; ++k) {
                const int32_t cand = history_[match_end + k];
                if (cand < 0) {
                    break;
                }
                out.push_back(cand);
            }
            if (!out.empty()) {
                return out;
            }
        }
    }

    // 2. Neu lich su chua khop, tra cuu bang mau cu phap C++/Python/Markdown (bac 5 -> 2)
    if (!syntax_corpus_.empty()) {
        for (uint32_t order = tail_len; order >= 2U; --order) {
            const uint64_t h  = hash_ngram(tail + (tail_len - order), order);
            const auto     it = syntax_index_[order - 1U].find(h);
            if (it == syntax_index_[order - 1U].end()) {
                continue;
            }
            const uint32_t match_end = it->second;
            if (match_end < syntax_corpus_.size() && syntax_corpus_[match_end] >= 0) {
                const uint32_t cap = std::min<uint32_t>(
                    max_draft_tokens,
                    static_cast<uint32_t>(syntax_corpus_.size() - match_end)
                );
                out.reserve(cap);
                for (uint32_t k = 0U; k < cap; ++k) {
                    const int32_t cand = syntax_corpus_[match_end + k];
                    if (cand < 0) {
                        break;
                    }
                    out.push_back(cand);
                }
                if (!out.empty()) {
                    return out;
                }
            }
        }
    }

    // 3. Du phong 1-gram trong lich su (gioi han 2 token de khong tang NVMe miss vo ich)
    {
        const uint64_t h  = hash_ngram(&current_token, 1U);
        const auto     it = live_index_[0].find(h);
        if (it != live_index_[0].end()) {
            const PosPair& pp = it->second;
            uint32_t match_end = PosPair::kNone;
            if (pp.last_end != PosPair::kNone && pp.last_end < hist_n) {
                match_end = pp.last_end;
            } else if (pp.prev_end != PosPair::kNone && pp.prev_end < hist_n) {
                match_end = pp.prev_end;
            }
            if (match_end != PosPair::kNone) {
                const uint32_t cap = std::min<uint32_t>(
                    std::min<uint32_t>(2U, max_draft_tokens),
                    static_cast<uint32_t>(hist_n - match_end)
                );
                out.reserve(cap);
                for (uint32_t k = 0U; k < cap; ++k) {
                    const int32_t cand = history_[match_end + k];
                    if (cand < 0) {
                        break;
                    }
                    out.push_back(cand);
                }
            }
        }
    }

    return out;
}

// ============================================================================
// DsExpertVramRing
// ============================================================================

bool DsExpertVramRing::init(uint32_t slots, uint32_t bytes_per_slot, std::string& out_error) {
    release();
    if (slots < 2U || bytes_per_slot == 0U) {
        out_error = "DsExpertVramRing: tham so slots hoac bytes_per_slot khong hop le.";
        return false;
    }

    const uint32_t aligned_slot = static_cast<uint32_t>(
        vortex::moe::align_up_u64(bytes_per_slot, vortex::moe::kTensorAlignBytes)
    );
    const uint64_t total = static_cast<uint64_t>(slots) * static_cast<uint64_t>(aligned_slot);

    void* raw = nullptr;
    if (!check_cuda(cudaMalloc(&raw, static_cast<size_t>(total)), "cudaMalloc DsExpertVramRing", out_error)) {
        return false;
    }

    d_pool      = static_cast<uint8_t*>(raw);
    num_slots   = slots;
    slot_bytes  = aligned_slot;
    total_bytes = total;
    ev_h2d_done.assign(slots, nullptr);
    ev_compute_done.assign(slots, nullptr);

    for (uint32_t i = 0U; i < slots; ++i) {
        if (!check_cuda(
                cudaEventCreateWithFlags(&ev_h2d_done[i], cudaEventDisableTiming),
                "cudaEventCreateWithFlags ev_h2d_done",
                out_error
            ) ||
            !check_cuda(
                cudaEventCreateWithFlags(&ev_compute_done[i], cudaEventDisableTiming),
                "cudaEventCreateWithFlags ev_compute_done",
                out_error
            )) {
            release();
            return false;
        }
    }
    return true;
}

void DsExpertVramRing::release() noexcept {
    for (auto& ev : ev_h2d_done) {
        destroy_event_safe(ev);
    }
    for (auto& ev : ev_compute_done) {
        destroy_event_safe(ev);
    }
    ev_h2d_done.clear();
    ev_compute_done.clear();

    if (d_pool != nullptr) {
        cudaFree(d_pool);
        d_pool = nullptr;
    }
    num_slots   = 0U;
    slot_bytes  = 0U;
    total_bytes = 0ULL;
}

// ============================================================================
// DeepSeekV3Runtime (Vortex-671B Ultra)
// ============================================================================

DeepSeekV3Runtime::DeepSeekV3Runtime() : rng_(42ULL), rng_seed_loaded_(42ULL) {}

DeepSeekV3Runtime::~DeepSeekV3Runtime() {
    shutdown();
}

void DeepSeekV3Runtime::set_active_routed_topk(int32_t topk) noexcept {
    const int32_t max_k = (index_.config.top_k_experts > 0U)
        ? static_cast<int32_t>(index_.config.top_k_experts)
        : 8;
    opts_.active_routed_topk = std::clamp(topk, 1, max_k);
}

void DeepSeekV3Runtime::set_spec_max_draft_tokens(int32_t max_draft) noexcept {
    opts_.spec_max_draft_tokens = std::clamp(max_draft, 1, kDsMaxSpecVerifyBatch - 1);
}

bool DeepSeekV3Runtime::init(
    const std::string&            model_path,
    const DeepSeekRuntimeOptions& opts,
    std::string&                  out_error
) {
    shutdown();
    out_error.clear();

    opts_ = opts;
    if (opts_.max_seq_len < 16U) {
        opts_.max_seq_len = 16U;
    }
    if (opts_.max_prefill_chunk < kDsMaxSpecVerifyBatch) {
        opts_.max_prefill_chunk = kDsMaxSpecVerifyBatch;
    } else if (opts_.max_prefill_chunk > 64) {
        opts_.max_prefill_chunk = 64;
    }
    opts_.lookahead_topk         = std::clamp(opts_.lookahead_topk, 1, 8);
    opts_.active_routed_topk     = std::clamp(opts_.active_routed_topk, 1, 8);
    opts_.spec_max_draft_tokens  = std::clamp(opts_.spec_max_draft_tokens, 1, kDsMaxSpecVerifyBatch - 1);
    opts_.spec_draft_routed_topk = std::clamp(opts_.spec_draft_routed_topk, 1, 8);

    // 1. Nap chi muc GGUF 4 shards (DeepSeek-V3-0324)
    if (!DeepSeekGgufLoader::load(model_path, index_, out_error)) {
        return false;
    }
    if (!index_.is_valid()) {
        out_error = "DeepSeekModelIndex khong hop le sau khi doc GGUF.";
        return false;
    }
    index_.config.runtime_max_seq_len = opts_.max_seq_len;
    set_active_routed_topk(opts_.active_routed_topk);

    if (opts_.verbose_init) {
        std::printf("%s\n", DeepSeekGgufLoader::format_summary(index_).c_str());
        std::fflush(stdout);
    }

    // 2. Mo NVMe IOCP Async Streamer
    if (!streamer_.open(index_, out_error)) {
        shutdown();
        return false;
    }

    // 3. Lap ke hoach bo nho da tang (Vortex-671B Ultra: 5350 MiB ceiling, 620 MiB CUDA overhead -> 28/58 lop MoE VRAM)
    DeepSeekPlannerOptions popts{};
    popts.vram_hard_ceiling_bytes     = opts_.vram_hard_ceiling_bytes;
    popts.cuda_context_overhead_bytes = opts_.cuda_context_overhead_bytes;
    popts.runtime_max_seq_len         = opts_.max_seq_len;
    popts.ram_os_free_reserve_bytes   = opts_.ram_os_free_reserve_bytes;
    popts.min_expert_cache_bytes      = opts_.min_expert_cache_bytes;
    popts.max_pinned_ram_bytes        = opts_.max_pinned_ram_bytes;
    popts.allow_lm_head_in_vram       = opts_.allow_lm_head_in_vram;

    if (!DeepSeekMemoryPlanner::build_plan(index_, popts, plan_, out_error)) {
        shutdown();
        return false;
    }
    if (opts_.verbose_init) {
        std::printf("%s\n", DeepSeekMemoryPlanner::format_plan(plan_).c_str());
        std::fflush(stdout);
    }

    // 4. Nap Hot Weights (58 F16 Routers + 61 Norms + VRAM Static Pool + RAM Spillover)
    if (!hot_weights_.load_all(index_, plan_, streamer_, out_error)) {
        shutdown();
        return false;
    }

    // 5. Khoi tao Dual-Slab Expert Cache tren Host RAM
    if (!expert_cache_.init(index_, plan_, out_error)) {
        shutdown();
        return false;
    }

    // 6. Cap phat ExpertVramRing (8 slots ~112 MiB, dung chung lam Double-Buffer LM Head cuoi L60)
    const uint32_t ring_slots = std::max(2U, plan_.plan.vram_expert_ring_slots);
    const uint32_t ring_slot_b = std::max(
        plan_.plan.vram_expert_ring_slot_b,
        static_cast<uint32_t>(
            vortex::moe::align_up_u64(index_.max_expert_packed_bytes, vortex::moe::kTensorAlignBytes)
        )
    );
    if (!expert_ring_.init(ring_slots, ring_slot_b, out_error)) {
        shutdown();
        return false;
    }

    // 7. Cap phat MLA Compressed KV Cache (FP8 c_KV + FP16 k_PE)
    if (!kernels::allocate_mla_kv_cache(index_.config, static_cast<int>(opts_.max_seq_len), kv_cache_, out_error)) {
        shutdown();
        return false;
    }

    // 8. Khoi tao bo Kernel 61 layers & Aliased Scratchpad
    if (!kernels_.init(index_.config, opts_.max_prefill_chunk, out_error)) {
        shutdown();
        return false;
    }

    // 9. Cap phat Streams, Events, NVMe Pinned Bounce Pool & Runtime Buffers
    if (!allocate_runtime_buffers(out_error)) {
        shutdown();
        return false;
    }

    ready_                        = true;
    ring_cursor_                  = 0U;
    current_seq_len_              = 0U;
    total_lookahead_prefetched_   = 0ULL;
    total_lookahead_hits_         = 0ULL;
    total_experts_pruned_adaptive_ = 0ULL;
    recent_tokens_.clear();
    speculator_.reset_all();
    last_stats_                   = DeepSeekPerfStats{};
    return true;
}

void DeepSeekV3Runtime::shutdown() noexcept {
    drain_prefetched_bounces();
    if (ready_) {
        cudaDeviceSynchronize();
    }
    ready_ = false;

    free_runtime_buffers();
    kernels_.free_workspace();
    kernels::free_mla_kv_cache(kv_cache_);
    expert_ring_.release();
    expert_cache_.release();
    hot_weights_.release();
    streamer_.close();

    ring_cursor_                  = 0U;
    current_seq_len_              = 0U;
    total_lookahead_prefetched_   = 0ULL;
    total_lookahead_hits_         = 0ULL;
    total_experts_pruned_adaptive_ = 0ULL;
    recent_tokens_.clear();
    speculator_.reset_all();
}

void DeepSeekV3Runtime::reset_session() noexcept {
    current_seq_len_ = 0U;
    recent_tokens_.clear();
    speculator_.clear_history();
}

bool DeepSeekV3Runtime::truncate_kv_cache(uint32_t new_seq_len) noexcept {
    if (new_seq_len > current_seq_len_) {
        return false;
    }
    const uint32_t removed = current_seq_len_ - new_seq_len;
    current_seq_len_       = new_seq_len;
    if (removed >= recent_tokens_.size()) {
        recent_tokens_.clear();
    } else if (removed > 0U) {
        recent_tokens_.resize(recent_tokens_.size() - removed);
    }
    const size_t cur_hist = speculator_.history_size();
    if (removed >= cur_hist) {
        speculator_.clear_history();
    } else if (removed > 0U) {
        speculator_.truncate_history(cur_hist - removed);
    }
    return true;
}

void DeepSeekV3Runtime::drain_prefetched_bounces() noexcept {
    if (prefetched_bounces_.empty()) {
        return;
    }

    auto has_pending = [&]() noexcept -> bool {
        for (const auto& pb : prefetched_bounces_) {
            if (!pb.completed && pb.req_id != 0ULL) {
                return true;
            }
        }
        return false;
    };

    while (has_pending()) {
        uint64_t               done_req = 0ULL;
        vortex::moe::ExpertKey done_key{};
        if (!streamer_.poll_completed(done_req, done_key, 5000U)) {
            break;
        }
        for (auto& pb : prefetched_bounces_) {
            if (!pb.completed && pb.req_id == done_req) {
                pb.completed = true;
                pb.req_id    = 0ULL;
                break;
            }
        }
    }

    for (const auto& pb : prefetched_bounces_) {
        if (pb.bounce_idx < bounce_slots_.size()) {
            bounce_slots_[pb.bounce_idx].in_use = false;
            bounce_slots_[pb.bounce_idx].req_id = 0ULL;
        }
    }
    prefetched_bounces_.clear();
}

bool DeepSeekV3Runtime::allocate_runtime_buffers(std::string& out_error) {
    // 1. Streams
    if (!check_cuda(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking), "create compute_stream", out_error) ||
        !check_cuda(cudaStreamCreateWithFlags(&h2d_hot_stream_, cudaStreamNonBlocking), "create h2d_hot_stream", out_error) ||
        !check_cuda(cudaStreamCreateWithFlags(&h2d_expert_stream_, cudaStreamNonBlocking), "create h2d_expert_stream", out_error)) {
        return false;
    }

    // 2. Sync Events
    for (int i = 0; i < 2; ++i) {
        if (!check_cuda(cudaEventCreateWithFlags(&ev_hot_ready_[i], cudaEventDisableTiming), "ev_hot_ready", out_error) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_hot_consumed_[i], cudaEventDisableTiming), "ev_hot_consumed", out_error) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_lm_h2d_done_[i], cudaEventDisableTiming), "ev_lm_h2d_done", out_error) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_lm_comp_done_[i], cudaEventDisableTiming), "ev_lm_comp_done", out_error)) {
            return false;
        }
    }
    if (!check_cuda(cudaEventCreateWithFlags(&ev_dense_ffn_ready_, cudaEventDisableTiming), "ev_dense_ffn_ready", out_error) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_dense_ffn_done_, cudaEventDisableTiming), "ev_dense_ffn_done", out_error) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_router_ready_, cudaEventDisableTiming), "ev_router_ready", out_error)) {
        return false;
    }

    // 3. Pinned NVMe Bounce Pool (can chinh tuyet doi 4096 B cho FILE_FLAG_NO_BUFFERING)
    const uint32_t num_bounce = std::max(4U, plan_.plan.ram_bounce_slots);
    const uint64_t raw_slot_b = std::max<uint64_t>(
        plan_.plan.ram_bounce_slot_bytes,
        index_.max_expert_bounce_bytes
    );
    bounce_slot_bytes_ = static_cast<size_t>(
        vortex::moe::align_up_u64(std::max<uint64_t>(raw_slot_b, vortex::moe::kSectorBytes), vortex::moe::kSectorBytes)
    );
    const size_t total_bounce_bytes =
        static_cast<size_t>(num_bounce) * bounce_slot_bytes_ + vortex::moe::kSectorBytes;

    void* bounce_raw = nullptr;
    if (!check_cuda(cudaHostAlloc(&bounce_raw, total_bounce_bytes, cudaHostAllocDefault), "cudaHostAlloc bounce pool", out_error)) {
        return false;
    }
    h_bounce_raw_ = static_cast<uint8_t*>(bounce_raw);

    const uintptr_t aligned_base_addr = static_cast<uintptr_t>(
        vortex::moe::align_up_u64(reinterpret_cast<uint64_t>(h_bounce_raw_), vortex::moe::kSectorBytes)
    );
    uint8_t* aligned_base = reinterpret_cast<uint8_t*>(aligned_base_addr);

    bounce_slots_.resize(num_bounce);
    for (uint32_t i = 0U; i < num_bounce; ++i) {
        bounce_slots_[i].ptr    = aligned_base + static_cast<size_t>(i) * bounce_slot_bytes_;
        bounce_slots_[i].in_use = false;
        bounce_slots_[i].req_id = 0ULL;
        if (!check_cuda(
                cudaEventCreateWithFlags(&bounce_slots_[i].h2d_done, cudaEventDisableTiming),
                "bounce h2d_done event",
                out_error
            )) {
            return false;
        }
    }

    // 4. Hidden state & Token embedding row buffers
    const size_t max_b      = static_cast<size_t>(opts_.max_prefill_chunk);
    const size_t hidden_dim = static_cast<size_t>(index_.config.hidden_dim);
    const size_t top_k      = static_cast<size_t>(index_.config.top_k_experts);
    const size_t vocab_size = static_cast<size_t>(index_.config.vocab_size);
    const size_t spec_b     = static_cast<size_t>(kDsMaxSpecVerifyBatch);

    if (!check_cuda(cudaMalloc(&d_hidden_, max_b * hidden_dim * sizeof(float)), "cudaMalloc d_hidden", out_error)) {
        return false;
    }

    const uint64_t embd_rows = (index_.token_embd.ne[1] > 0ULL)
        ? index_.token_embd.ne[1]
        : static_cast<uint64_t>(vocab_size);
    embd_row_bytes_ = static_cast<size_t>(index_.token_embd.total_bytes / embd_rows);
    if (embd_row_bytes_ == 0U) {
        out_error = "Kich thuoc 1 hang token_embd khong hop le (0 byte).";
        return false;
    }
    if (!check_cuda(cudaMalloc(&d_embd_row_, embd_row_bytes_), "cudaMalloc d_embd_row", out_error) ||
        !check_cuda(cudaHostAlloc(&h_embd_row_pinned_, embd_row_bytes_, cudaHostAllocDefault), "cudaHostAlloc h_embd_row", out_error)) {
        return false;
    }

    // 5. Router, Lookahead Router (Pinned Host) & Grouped Expert Index buffers
    if (!check_cuda(cudaHostAlloc(&h_topk_ids_, max_b * top_k * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc h_topk_ids", out_error) ||
        !check_cuda(cudaHostAlloc(&h_topk_weights_, max_b * top_k * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc h_topk_weights", out_error) ||
        !check_cuda(cudaHostAlloc(&h_lookahead_topk_ids_, top_k * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc h_lookahead_topk_ids", out_error) ||
        !check_cuda(cudaHostAlloc(&h_lookahead_topk_w_, top_k * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc h_lookahead_topk_w", out_error) ||
        !check_cuda(cudaMalloc(&d_routed_tok_idx_, max_b * sizeof(int32_t)), "cudaMalloc d_routed_tok_idx", out_error) ||
        !check_cuda(cudaMalloc(&d_routed_tok_w_, max_b * sizeof(float)), "cudaMalloc d_routed_tok_w", out_error) ||
        !check_cuda(cudaHostAlloc(&h_routed_tok_idx_, max_b * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc h_routed_tok_idx", out_error) ||
        !check_cuda(cudaHostAlloc(&h_routed_tok_w_, max_b * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc h_routed_tok_w", out_error)) {
        return false;
    }

    // 6. Speculative KV Compaction & Batched LM Head / GPU Argmax buffers (B <= kDsMaxSpecVerifyBatch)
    if (!check_cuda(cudaMalloc(&d_spec_accepted_nodes_, spec_b * sizeof(int32_t)), "cudaMalloc d_spec_accepted_nodes", out_error) ||
        !check_cuda(cudaHostAlloc(&h_spec_accepted_nodes_, spec_b * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc h_spec_accepted_nodes", out_error) ||
        !check_cuda(cudaMalloc(&d_logits_, spec_b * vocab_size * sizeof(float)), "cudaMalloc d_logits", out_error) ||
        !check_cuda(cudaHostAlloc(&h_logits_, spec_b * vocab_size * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc h_logits", out_error) ||
        !check_cuda(cudaMalloc(&d_argmax_idx_, spec_b * sizeof(int32_t)), "cudaMalloc d_argmax_idx", out_error) ||
        !check_cuda(cudaMalloc(&d_argmax_val_, spec_b * sizeof(float)), "cudaMalloc d_argmax_val", out_error) ||
        !check_cuda(cudaHostAlloc(&h_argmax_idx_, spec_b * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc h_argmax_idx", out_error)) {
        return false;
    }

    lookahead_next_eids_.reserve(top_k);
    prefetched_bounces_.reserve(bounce_slots_.size());
    return true;
}

void DeepSeekV3Runtime::free_runtime_buffers() noexcept {
    prefetched_bounces_.clear();
    lookahead_next_eids_.clear();

    for (auto& b : bounce_slots_) {
        destroy_event_safe(b.h2d_done);
    }
    bounce_slots_.clear();
    free_host_pinned_typed(h_bounce_raw_);
    bounce_slot_bytes_ = 0U;

    free_device_typed(d_lookahead_norm_);
    free_device_typed(d_lookahead_logits_);
    free_device_typed(d_lookahead_topk_ids_);
    free_device_typed(d_lookahead_topk_w_);
    free_host_pinned_typed(h_lookahead_topk_ids_);
    free_host_pinned_typed(h_lookahead_topk_w_);

    free_device_typed(d_hidden_);
    free_device_safe(d_embd_row_);
    free_host_pinned_typed(h_embd_row_pinned_);
    embd_row_bytes_ = 0U;

    free_host_pinned_typed(h_topk_ids_);
    free_host_pinned_typed(h_topk_weights_);
    free_device_typed(d_routed_tok_idx_);
    free_device_typed(d_routed_tok_w_);
    free_host_pinned_typed(h_routed_tok_idx_);
    free_host_pinned_typed(h_routed_tok_w_);

    free_device_typed(d_spec_accepted_nodes_);
    free_host_pinned_typed(h_spec_accepted_nodes_);
    free_device_typed(d_logits_);
    free_host_pinned_typed(h_logits_);
    free_device_typed(d_argmax_idx_);
    free_device_typed(d_argmax_val_);
    free_host_pinned_typed(h_argmax_idx_);

    for (int i = 0; i < 2; ++i) {
        destroy_event_safe(ev_hot_ready_[i]);
        destroy_event_safe(ev_hot_consumed_[i]);
        destroy_event_safe(ev_lm_h2d_done_[i]);
        destroy_event_safe(ev_lm_comp_done_[i]);
    }
    destroy_event_safe(ev_dense_ffn_ready_);
    destroy_event_safe(ev_dense_ffn_done_);
    destroy_event_safe(ev_router_ready_);

    destroy_stream_safe(compute_stream_);
    destroy_stream_safe(h2d_hot_stream_);
    destroy_stream_safe(h2d_expert_stream_);
}

bool DeepSeekV3Runtime::embed_tokens(const int32_t* token_ids, int batch_tokens, std::string& out_error) {
    const uint32_t vocab_size = index_.config.vocab_size;
    const int      hidden_dim = static_cast<int>(index_.config.hidden_dim);

    for (int b = 0; b < batch_tokens; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
            tid = 0;
        }
        const uint64_t rel_off = static_cast<uint64_t>(tid) * static_cast<uint64_t>(embd_row_bytes_);
        if (!streamer_.read_span_sync(index_.token_embd, rel_off, embd_row_bytes_, h_embd_row_pinned_)) {
            out_error = "Loi doc hang token_embd[" + std::to_string(tid) + "] tu NVMe: " + streamer_.last_error();
            return false;
        }
        if (!check_cuda(
                cudaMemcpyAsync(d_embd_row_, h_embd_row_pinned_, embd_row_bytes_, cudaMemcpyHostToDevice, compute_stream_),
                "H2D token_embd row",
                out_error
            )) {
            return false;
        }
        float* d_dst = d_hidden_ + static_cast<size_t>(b) * static_cast<size_t>(hidden_dim);
        if (!kernels_.dequant_single_row_to_fp32(
                index_.token_embd.quant_type,
                d_embd_row_,
                hidden_dim,
                d_dst,
                compute_stream_
            )) {
            out_error = "Loi dequant_single_row_to_fp32 cho token_embd[" + std::to_string(tid) + "].";
            return false;
        }
        if (b + 1 < batch_tokens) {
            if (!check_cuda(cudaStreamSynchronize(compute_stream_), "sync embed row reuse", out_error)) {
                return false;
            }
        }
    }
    return true;
}

bool DeepSeekV3Runtime::run_dense_layer(
    uint32_t                                  layer_idx,
    int                                       batch_tokens,
    int                                       past_len,
    const kernels::DeepSeekTreeAttentionMeta* tree_meta,
    std::string&                              out_error
) {
    const bool resident = hot_weights_.is_layer_vram_resident(layer_idx);
    if (resident) {
        const DeepSeekLayerHotView hot_view = hot_weights_.get_layer_view(layer_idx, 0U);
        if (!kernels_.forward_mla_attention(
                hot_view,
                d_hidden_,
                kv_cache_,
                static_cast<int>(layer_idx),
                past_len,
                batch_tokens,
                compute_stream_,
                tree_meta
            )) {
            out_error = "forward_mla_attention that bai tai Dense Resident Layer " + std::to_string(layer_idx);
            return false;
        }
        if (!kernels_.forward_dense_ffn(hot_view, d_hidden_, batch_tokens, compute_stream_)) {
            out_error = "forward_dense_ffn that bai tai Dense Resident Layer " + std::to_string(layer_idx);
            return false;
        }
        return true;
    }

    // Dense Spillover (L0..L2): Staging MLA vao slot 0 -> chay MLA -> Staging Dense FFN
    if (layer_idx == 0U) {
        if (!check_cuda(cudaStreamWaitEvent(h2d_hot_stream_, ev_hot_consumed_[0], 0), "wait ev_hot_consumed[0]", out_error) ||
            !check_cuda(cudaStreamWaitEvent(h2d_hot_stream_, ev_hot_consumed_[1], 0), "wait ev_hot_consumed[1]", out_error)) {
            return false;
        }
    } else {
        if (!check_cuda(cudaStreamWaitEvent(h2d_hot_stream_, ev_dense_ffn_done_, 0), "wait ev_dense_ffn_done", out_error)) {
            return false;
        }
    }

    if (!hot_weights_.stage_spillover_layer_async(layer_idx, 0U, h2d_hot_stream_)) {
        out_error = "stage_spillover_layer_async (MLA) that bai tai Dense Layer " + std::to_string(layer_idx);
        return false;
    }
    if (!check_cuda(cudaEventRecord(ev_hot_ready_[0], h2d_hot_stream_), "record ev_hot_ready[0]", out_error) ||
        !check_cuda(cudaStreamWaitEvent(compute_stream_, ev_hot_ready_[0], 0), "compute wait ev_hot_ready[0]", out_error)) {
        return false;
    }

    const DeepSeekLayerHotView mla_view = hot_weights_.get_layer_view(layer_idx, 0U);
    if (!kernels_.forward_mla_attention(
            mla_view,
            d_hidden_,
            kv_cache_,
            static_cast<int>(layer_idx),
            past_len,
            batch_tokens,
            compute_stream_,
            tree_meta
        )) {
        out_error = "forward_mla_attention that bai tai Dense Spillover Layer " + std::to_string(layer_idx);
        return false;
    }
    if (!check_cuda(cudaEventRecord(ev_hot_consumed_[0], compute_stream_), "record ev_hot_consumed[0]", out_error) ||
        !check_cuda(cudaStreamWaitEvent(h2d_hot_stream_, ev_hot_consumed_[0], 0), "h2d wait MLA done", out_error)) {
        return false;
    }

    if (!hot_weights_.stage_dense_ffn_async(layer_idx, h2d_hot_stream_)) {
        out_error = "stage_dense_ffn_async that bai tai Dense Layer " + std::to_string(layer_idx);
        return false;
    }
    if (!check_cuda(cudaEventRecord(ev_dense_ffn_ready_, h2d_hot_stream_), "record ev_dense_ffn_ready", out_error) ||
        !check_cuda(cudaStreamWaitEvent(compute_stream_, ev_dense_ffn_ready_, 0), "compute wait dense_ffn", out_error)) {
        return false;
    }

    const DeepSeekLayerHotView ffn_view = hot_weights_.get_dense_ffn_view(layer_idx);
    if (!kernels_.forward_dense_ffn(ffn_view, d_hidden_, batch_tokens, compute_stream_)) {
        out_error = "forward_dense_ffn that bai tai Dense Spillover Layer " + std::to_string(layer_idx);
        return false;
    }
    if (!check_cuda(cudaEventRecord(ev_dense_ffn_done_, compute_stream_), "record ev_dense_ffn_done", out_error)) {
        return false;
    }

    return true;
}

bool DeepSeekV3Runtime::run_moe_layer(
    uint32_t                                  layer_idx,
    int                                       batch_tokens,
    int                                       past_len,
    bool                                      spec_verify_mode,
    const kernels::DeepSeekTreeAttentionMeta* tree_meta,
    uint32_t                                  cur_stage_slot,
    bool&                                     next_layer_prestaged,
    uint32_t&                                 next_stage_slot,
    std::string&                              out_error
) {
    const bool is_resident   = hot_weights_.is_layer_vram_resident(layer_idx);
    const bool was_prestaged = next_layer_prestaged;
    next_layer_prestaged     = false;
    next_stage_slot          = cur_stage_slot;

    // 1. Bao dam Hot weights (MLA + Shared Expert) cua lop L da san sang tren VRAM
    if (!is_resident) {
        if (!was_prestaged) {
            if (!check_cuda(
                    cudaStreamWaitEvent(h2d_hot_stream_, ev_hot_consumed_[cur_stage_slot], 0),
                    "h2d wait slot consumed",
                    out_error
                )) {
                return false;
            }
            if (!hot_weights_.stage_spillover_layer_async(layer_idx, cur_stage_slot, h2d_hot_stream_)) {
                out_error = "stage_spillover_layer_async that bai tai MoE Layer " + std::to_string(layer_idx);
                return false;
            }
            if (!check_cuda(cudaEventRecord(ev_hot_ready_[cur_stage_slot], h2d_hot_stream_), "record ev_hot_ready", out_error)) {
                return false;
            }
        }
        if (!check_cuda(
                cudaStreamWaitEvent(compute_stream_, ev_hot_ready_[cur_stage_slot], 0),
                "compute wait ev_hot_ready",
                out_error
            )) {
            return false;
        }
    }

    const DeepSeekLayerHotView hot_view = hot_weights_.get_layer_view(layer_idx, cur_stage_slot);

    // 2. MLA Attention
    if (!kernels_.forward_mla_attention(
            hot_view,
            d_hidden_,
            kv_cache_,
            static_cast<int>(layer_idx),
            past_len,
            batch_tokens,
            compute_stream_,
            tree_meta
        )) {
        out_error = "forward_mla_attention that bai tai MoE Layer " + std::to_string(layer_idx);
        return false;
    }

    const size_t   top_k      = static_cast<size_t>(index_.config.top_k_experts);
    const uint32_t next_layer = layer_idx + 1U;

    // 2b. Cross-Layer Lookahead Router Prefetching (MoE-Infinity):
    //     Chay nham forward_moe_prep_and_router voi d_ffn_norm + d_router_f16 + d_router_bias
    //     cua tang l + 1 (100% VRAM resident, ~0.02 ms) tren d_hidden_ hien tai (token 0)
    //     TRUOC khi ghi de d_norm_ bang tang l -> 0 dong bo phu!
    const bool do_lookahead = opts_.enable_lookahead_prefetch
        && (opts_.lookahead_topk > 0)
        && (next_layer < index_.config.num_layers)
        && (!index_.layers[next_layer].is_dense)
        && (batch_tokens == 1 || spec_verify_mode);

    if (do_lookahead) {
        const DeepSeekLayerHotView next_hot_view = hot_weights_.get_layer_view(next_layer, 0U);
        kernels::DeepSeekRouterOutputView la_router{};
        if (!kernels_.forward_moe_prep_and_router(next_hot_view, d_hidden_, 1, la_router, compute_stream_)) {
            out_error = "Lookahead forward_moe_prep_and_router that bai cho Layer " + std::to_string(next_layer);
            return false;
        }
        if (!check_cuda(
                cudaMemcpyAsync(
                    h_lookahead_topk_ids_,
                    la_router.d_topk_ids,
                    top_k * sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    compute_stream_
                ),
                "D2H lookahead topk_ids",
                out_error
            ) ||
            !check_cuda(
                cudaMemcpyAsync(
                    h_lookahead_topk_w_,
                    la_router.d_topk_weights,
                    top_k * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    compute_stream_
                ),
                "D2H lookahead topk_weights",
                out_error
            )) {
            return false;
        }
    }

    // 3. FFN Norm + Group-Limited Sigmoid Top-8 Router cho tang hien tai l
    kernels::DeepSeekRouterOutputView router_out{};
    if (!kernels_.forward_moe_prep_and_router(hot_view, d_hidden_, batch_tokens, router_out, compute_stream_)) {
        out_error = "forward_moe_prep_and_router that bai tai MoE Layer " + std::to_string(layer_idx);
        return false;
    }

    const size_t router_elems = static_cast<size_t>(batch_tokens) * top_k;
    if (!check_cuda(
            cudaMemcpyAsync(
                h_topk_ids_,
                router_out.d_topk_ids,
                router_elems * sizeof(int32_t),
                cudaMemcpyDeviceToHost,
                compute_stream_
            ),
            "D2H topk_ids",
            out_error
        ) ||
        !check_cuda(
            cudaMemcpyAsync(
                h_topk_weights_,
                router_out.d_topk_weights,
                router_elems * sizeof(float),
                cudaMemcpyDeviceToHost,
                compute_stream_
            ),
            "D2H topk_weights",
            out_error
        ) ||
        !check_cuda(cudaEventRecord(ev_router_ready_, compute_stream_), "record ev_router_ready", out_error)) {
        return false;
    }

    // 4. Shared Expert thuong truc (chay ngay tren compute_stream_ trong luc CPU gom Router IDs)
    if (!kernels_.forward_shared_expert(hot_view, d_hidden_, batch_tokens, compute_stream_)) {
        out_error = "forward_shared_expert that bai tai MoE Layer " + std::to_string(layer_idx);
        return false;
    }
    if (!is_resident) {
        if (!check_cuda(
                cudaEventRecord(ev_hot_consumed_[cur_stage_slot], compute_stream_),
                "record ev_hot_consumed",
                out_error
            )) {
            return false;
        }
    }

    // 5. Chong lap DMA PCIe: keo san Hot weights cua lop Spillover L+1 trong luc NVMe IOCP doc Routed Experts cua L
    if (next_layer < index_.config.num_layers && !hot_weights_.is_layer_vram_resident(next_layer)) {
        const uint32_t nslot = is_resident ? cur_stage_slot : (cur_stage_slot ^ 1U);
        if (!check_cuda(
                cudaStreamWaitEvent(h2d_hot_stream_, ev_hot_consumed_[nslot], 0),
                "h2d prestage wait slot consumed",
                out_error
            )) {
            return false;
        }
        if (!hot_weights_.stage_spillover_layer_async(next_layer, nslot, h2d_hot_stream_)) {
            out_error = "Prestage spillover that bai cho Layer " + std::to_string(next_layer);
            return false;
        }
        if (!check_cuda(cudaEventRecord(ev_hot_ready_[nslot], h2d_hot_stream_), "record prestage ev_hot_ready", out_error)) {
            return false;
        }
        next_layer_prestaged = true;
        next_stage_slot      = nslot;
    }

    // 6. Cho Router IDs (ca tang l va Lookahead tang l + 1) ve Host
    if (!check_cuda(cudaEventSynchronize(ev_router_ready_), "sync ev_router_ready", out_error)) {
        return false;
    }

    const uint32_t num_experts = index_.config.num_experts;

    // 6a. Sap xep Top-5 ung vien Lookahead cua tang l + 1 theo trong so giam dan
    lookahead_next_eids_.clear();
    if (do_lookahead) {
        std::vector<std::pair<float, uint16_t>> la_cands;
        la_cands.reserve(top_k);
        for (size_t k = 0U; k < top_k; ++k) {
            const int32_t eid = h_lookahead_topk_ids_[k];
            const float   w   = h_lookahead_topk_w_[k];
            if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts && w > 0.0f) {
                la_cands.emplace_back(w, static_cast<uint16_t>(eid));
            }
        }
        std::sort(la_cands.begin(), la_cands.end(), [](const auto& a, const auto& b) noexcept {
            return a.first > b.first;
        });

        const size_t la_limit = std::min<size_t>(static_cast<size_t>(opts_.lookahead_topk), la_cands.size());
        for (size_t i = 0U; i < la_cands.size() && lookahead_next_eids_.size() < la_limit; ++i) {
            const uint16_t eid = la_cands[i].second;
            vortex::moe::ExpertKey nkey{};
            nkey.layer_idx = static_cast<uint16_t>(next_layer);
            nkey.expert_id = eid;
            if (!cache_contains_readonly(expert_cache_, nkey)) {
                lookahead_next_eids_.push_back(eid);
            }
        }
    }

    // 6b. Cache-Aware Adaptive Top-K Routing:
    //     - Xep hang 8 experts cua moi token theo trong so giam dan (rank 0..7)
    //     - Luon giu rank < token_active_topk CONG VOI moi expert duoi da co san trong expert_cache_ (hoac da duoc
    //       chon boi token khac trong cung batch -> 0 ms NVMe!)
    //     - Chuan hoa lai tong trong so cua cac experts duoc giu ve dung tong goc (routed_scaling_factor = 2.50f)
    struct LayerCacheProbe {
        bool             probed = false;
        bool             hit    = false;
        CachedExpertView view{};
    };
    std::vector<LayerCacheProbe> cache_probes(num_experts);
    auto probe_cache_once = [&](uint16_t eid) -> LayerCacheProbe& {
        LayerCacheProbe& p = cache_probes[eid];
        if (!p.probed) {
            p.probed = true;
            vortex::moe::ExpertKey key{};
            key.layer_idx = static_cast<uint16_t>(layer_idx);
            key.expert_id = eid;
            p.hit = expert_cache_.lookup(key, p.view);
        }
        return p;
    };

    std::vector<int32_t>         eid_to_job(num_experts, -1);
    std::vector<RoutedExpertJob> jobs;
    jobs.reserve(std::min<size_t>(router_elems, num_experts));

    for (int b = 0; b < batch_tokens; ++b) {
        int token_active_topk = static_cast<int>(top_k);
        if (spec_verify_mode) {
            // Nut goc b = 0 luon giu du Top-8; nut nhap b >= 1 dung Adaptive Top-4 + Cache Hits
            token_active_topk = (b == 0)
                ? static_cast<int>(top_k)
                : std::clamp(opts_.spec_draft_routed_topk, 1, static_cast<int>(top_k));
        } else {
            token_active_topk = std::clamp(opts_.active_routed_topk, 1, static_cast<int>(top_k));
        }

        std::vector<std::pair<float, uint16_t>> tok_exps;
        tok_exps.reserve(top_k);
        float orig_weight_sum = 0.0f;

        for (size_t k = 0U; k < top_k; ++k) {
            const size_t  idx = static_cast<size_t>(b) * top_k + k;
            const int32_t eid = h_topk_ids_[idx];
            const float   w   = h_topk_weights_[idx];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts || w <= 0.0f) {
                continue;
            }
            tok_exps.emplace_back(w, static_cast<uint16_t>(eid));
            orig_weight_sum += w;
        }
        if (tok_exps.empty()) {
            continue;
        }

        const bool may_prune = (token_active_topk < static_cast<int>(tok_exps.size()));
        if (may_prune) {
            std::sort(tok_exps.begin(), tok_exps.end(), [](const auto& a, const auto& b) noexcept {
                if (a.first != b.first) {
                    return a.first > b.first;
                }
                return a.second < b.second;
            });
        }

        std::vector<std::pair<uint16_t, float>> kept;
        kept.reserve(tok_exps.size());
        float kept_weight_sum = 0.0f;
        bool  pruned_any      = false;

        for (size_t rank = 0U; rank < tok_exps.size(); ++rank) {
            const float    w   = tok_exps[rank].first;
            const uint16_t eid = tok_exps[rank].second;

            bool keep = (!may_prune) || (static_cast<int>(rank) < token_active_topk);
            if (!keep) {
                // Neu da duoc chon boi token truoc trong cung batch -> 0 ms NVMe -> giu lai
                if (eid_to_job[eid] >= 0) {
                    keep = true;
                } else {
                    // Neu da nam san trong expert_cache_ (Cache Hit = 0 ms NVMe!) -> giu lai
                    LayerCacheProbe& p = probe_cache_once(eid);
                    if (p.hit && p.view.is_valid()) {
                        keep = true;
                    }
                }
            }

            if (keep) {
                kept.emplace_back(eid, w);
                kept_weight_sum += w;
            } else {
                pruned_any = true;
                total_experts_pruned_adaptive_ += 1ULL;
            }
        }

        const float target_sum = (orig_weight_sum > 1e-6f) ? orig_weight_sum : 2.50f;
        const float renorm     = (pruned_any && kept_weight_sum > 1e-8f) ? (target_sum / kept_weight_sum) : 1.0f;

        for (const auto& kv : kept) {
            const uint16_t eid = kv.first;
            const float    w   = kv.second * renorm;
            int32_t jidx       = eid_to_job[eid];
            if (jidx < 0) {
                jidx            = static_cast<int32_t>(jobs.size());
                eid_to_job[eid] = jidx;
                RoutedExpertJob job{};
                job.expert_id = eid;
                jobs.push_back(std::move(job));
            }
            jobs[static_cast<size_t>(jidx)].token_indices.push_back(b);
            jobs[static_cast<size_t>(jidx)].token_weights.push_back(w);
        }
    }

    for (auto& job : jobs) {
        LayerCacheProbe& p = probe_cache_once(job.expert_id);
        job.cache_hit      = p.hit && p.view.is_valid();
        job.cache_view     = p.view;
    }

    // 7. Thuc thi Routed Experts (Cache Hits + Lookahead PrefetchedBounce + NVMe IOCP Misses + Prefetch tang l+1)
    return execute_routed_experts(layer_idx, batch_tokens, jobs, out_error);
}

bool DeepSeekV3Runtime::execute_routed_experts(
    uint32_t                      layer_idx,
    int                           batch_tokens,
    std::vector<RoutedExpertJob>& jobs,
    std::string&                  out_error
) {
    if (jobs.empty()) {
        return true;
    }

    const DeepSeekLayerDiskDesc& ldesc = index_.layers[layer_idx];
    const uint8_t  qt_gate = ldesc.ffn_gate_exps.quant_type;
    const uint8_t  qt_up   = ldesc.ffn_up_exps.quant_type;
    const uint8_t  qt_down = ldesc.ffn_down_exps.quant_type;
    const uint64_t bytes_g = ldesc.ffn_gate_exps.expert_slice_bytes;
    const uint64_t bytes_u = ldesc.ffn_up_exps.expert_slice_bytes;
    const uint64_t bytes_d = ldesc.ffn_down_exps.expert_slice_bytes;

    const uint64_t dst_off_g = 0ULL;
    const uint64_t dst_off_u = vortex::moe::align_up_u64(bytes_g, vortex::moe::kTensorAlignBytes);
    const uint64_t dst_off_d = vortex::moe::align_up_u64(dst_off_u + bytes_u, vortex::moe::kTensorAlignBytes);

    std::vector<uint32_t> hit_jobs;
    std::vector<uint32_t> miss_jobs;
    hit_jobs.reserve(jobs.size());
    miss_jobs.reserve(jobs.size());

    std::unordered_map<uint16_t, uint32_t> miss_eid_to_job;
    miss_eid_to_job.reserve(jobs.size() * 2U);

    for (uint32_t j = 0U; j < static_cast<uint32_t>(jobs.size()); ++j) {
        if (jobs[j].cache_hit && jobs[j].cache_view.is_valid()) {
            hit_jobs.push_back(j);
        } else {
            miss_jobs.push_back(j);
            miss_eid_to_job.emplace(jobs[j].expert_id, j);
        }
    }

    // 1. Kiem tra bang PrefetchedBounce da duoc doc truoc tu tang l - 1
    struct ReadyPrefetch {
        uint32_t job_idx    = 0U;
        uint32_t bounce_idx = 0U;
    };
    std::vector<ReadyPrefetch>              ready_prefetches;
    std::unordered_map<uint64_t, uint32_t>  req_to_bounce;
    req_to_bounce.reserve(bounce_slots_.size() * 2U);

    std::unordered_set<uint32_t> covered_miss_jobs;
    covered_miss_jobs.reserve(prefetched_bounces_.size() * 2U);

    std::vector<PrefetchedBounce> remaining_prefetches;
    remaining_prefetches.reserve(prefetched_bounces_.size());

    for (auto& pb : prefetched_bounces_) {
        bool claimed = false;
        if (!pb.orphan && pb.layer_idx == layer_idx) {
            auto mit = miss_eid_to_job.find(pb.expert_id);
            if (mit != miss_eid_to_job.end()) {
                const uint32_t jidx = mit->second;
                if (covered_miss_jobs.insert(jidx).second) {
                    claimed = true;
                    total_lookahead_hits_ += 1ULL;
                    BounceSlot& slot = bounce_slots_[pb.bounce_idx];
                    slot.in_use      = true;
                    slot.job_idx     = jidx;
                    slot.layout      = pb.layout;
                    if (pb.completed) {
                        slot.req_id = 0ULL;
                        ready_prefetches.push_back(ReadyPrefetch{jidx, pb.bounce_idx});
                    } else {
                        slot.req_id = pb.req_id;
                        req_to_bounce.emplace(pb.req_id, pb.bounce_idx);
                    }
                }
            }
        }
        if (!claimed) {
            if (pb.completed) {
                bounce_slots_[pb.bounce_idx].in_use = false;
                bounce_slots_[pb.bounce_idx].req_id = 0ULL;
            } else {
                pb.orphan = true;
                remaining_prefetches.push_back(pb);
            }
        }
    }
    prefetched_bounces_.swap(remaining_prefetches);

    if (!covered_miss_jobs.empty()) {
        std::vector<uint32_t> filtered_misses;
        filtered_misses.reserve(miss_jobs.size());
        for (uint32_t jidx : miss_jobs) {
            if (covered_miss_jobs.find(jidx) == covered_miss_jobs.end()) {
                filtered_misses.push_back(jidx);
            }
        }
        miss_jobs.swap(filtered_misses);
    }

    auto launch_expert_compute = [&](const RoutedExpertJob& job, uint32_t rslot, const kernels::DsExpertSliceView& slices) -> bool {
        if (!check_cuda(
                cudaStreamWaitEvent(compute_stream_, expert_ring_.ev_h2d_done[rslot], 0),
                "compute wait expert h2d",
                out_error
            )) {
            return false;
        }

        bool ok = false;
        if (batch_tokens == 1 && job.token_indices.size() == 1U) {
            ok = kernels_.forward_routed_expert_decode1(
                slices,
                qt_gate,
                qt_up,
                qt_down,
                job.token_weights[0],
                d_hidden_,
                compute_stream_
            );
        } else {
            const int num_routed = static_cast<int>(job.token_indices.size());
            if (!check_cuda(
                    cudaMemcpyAsync(
                        d_routed_tok_idx_,
                        job.token_indices.data(),
                        static_cast<size_t>(num_routed) * sizeof(int32_t),
                        cudaMemcpyHostToDevice,
                        compute_stream_
                    ),
                    "H2D routed token indices",
                    out_error
                ) ||
                !check_cuda(
                    cudaMemcpyAsync(
                        d_routed_tok_w_,
                        job.token_weights.data(),
                        static_cast<size_t>(num_routed) * sizeof(float),
                        cudaMemcpyHostToDevice,
                        compute_stream_
                    ),
                    "H2D routed token weights",
                    out_error
                )) {
                return false;
            }
            ok = kernels_.forward_routed_expert_grouped(
                slices,
                qt_gate,
                qt_up,
                qt_down,
                d_routed_tok_idx_,
                d_routed_tok_w_,
                num_routed,
                d_hidden_,
                compute_stream_
            );
        }

        if (!ok) {
            out_error = "Routed expert kernel that bai tai Layer " + std::to_string(layer_idx)
                      + " Expert " + std::to_string(job.expert_id);
            return false;
        }
        return check_cuda(
            cudaEventRecord(expert_ring_.ev_compute_done[rslot], compute_stream_),
            "record expert ev_compute_done",
            out_error
        );
    };

    auto is_bounce_protected = [&](size_t bidx) noexcept -> bool {
        for (const auto& pb : prefetched_bounces_) {
            if (pb.bounce_idx == bidx) {
                return true;
            }
        }
        for (const auto& rp : ready_prefetches) {
            if (rp.bounce_idx == bidx) {
                return true;
            }
        }
        return false;
    };

    auto reclaim_finished_h2d_bounces = [&]() {
        for (size_t i = 0U; i < bounce_slots_.size(); ++i) {
            BounceSlot& b = bounce_slots_[i];
            if (b.in_use && b.req_id == 0ULL && !is_bounce_protected(i)) {
                if (cudaEventQuery(b.h2d_done) == cudaSuccess) {
                    b.in_use = false;
                }
            }
        }
    };

    auto acquire_free_bounce = [&]() -> int32_t {
        reclaim_finished_h2d_bounces();
        for (size_t i = 0U; i < bounce_slots_.size(); ++i) {
            if (!bounce_slots_[i].in_use) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    size_t next_miss_idx      = 0U;
    size_t next_lookahead_idx = 0U;
    const uint32_t next_layer = layer_idx + 1U;
    const bool can_lookahead  = opts_.enable_lookahead_prefetch
        && (!lookahead_next_eids_.empty())
        && (next_layer < index_.config.num_layers)
        && (!index_.layers[next_layer].is_dense);
    const size_t max_active_prefetches = std::min<size_t>(
        static_cast<size_t>(std::max(1, opts_.lookahead_topk)),
        std::max<size_t>(1U, bounce_slots_.size() / 2U)
    );

    auto submit_available_misses = [&]() -> bool {
        while (next_miss_idx < miss_jobs.size() &&
               streamer_.pending_experts() < DeepSeekNvmeStreamer::kMaxInFlightExperts) {
            const int32_t bidx = acquire_free_bounce();
            if (bidx < 0) {
                break;
            }
            const uint32_t jidx = miss_jobs[next_miss_idx];
            vortex::moe::ExpertKey key{};
            key.layer_idx = static_cast<uint16_t>(layer_idx);
            key.expert_id = jobs[jidx].expert_id;

            BounceSlot& slot = bounce_slots_[static_cast<size_t>(bidx)];
            const uint64_t req_id = streamer_.submit_expert_async(
                key,
                slot.ptr,
                bounce_slot_bytes_,
                slot.layout
            );
            if (req_id == 0ULL) {
                out_error = "submit_expert_async that bai tai Layer " + std::to_string(layer_idx)
                          + " Expert " + std::to_string(key.expert_id) + ": " + streamer_.last_error();
                return false;
            }
            slot.in_use  = true;
            slot.req_id  = req_id;
            slot.job_idx = jidx;
            req_to_bounce.emplace(req_id, static_cast<uint32_t>(bidx));
            ++next_miss_idx;
        }
        return true;
    };

    // Phat lenh doc truoc cac experts cua tang l + 1 khi tang l da day het miss va con khe Bounce/IOCP ranh
    auto submit_lookahead_prefetches = [&]() {
        if (!can_lookahead || next_miss_idx < miss_jobs.size()) {
            return;
        }
        while (next_lookahead_idx < lookahead_next_eids_.size() &&
               prefetched_bounces_.size() < max_active_prefetches &&
               streamer_.pending_experts() < DeepSeekNvmeStreamer::kMaxInFlightExperts) {
            const int32_t bidx = acquire_free_bounce();
            if (bidx < 0) {
                break;
            }
            const uint16_t next_eid = lookahead_next_eids_[next_lookahead_idx];
            ++next_lookahead_idx;

            vortex::moe::ExpertKey nkey{};
            nkey.layer_idx = static_cast<uint16_t>(next_layer);
            nkey.expert_id = next_eid;

            BounceSlot&      slot = bounce_slots_[static_cast<size_t>(bidx)];
            PrefetchedBounce pb{};
            pb.layer_idx  = static_cast<uint16_t>(next_layer);
            pb.expert_id  = next_eid;
            pb.bounce_idx = static_cast<uint32_t>(bidx);
            pb.completed  = false;
            pb.orphan     = false;

            const uint64_t req_id = streamer_.submit_expert_async(
                nkey,
                slot.ptr,
                bounce_slot_bytes_,
                pb.layout
            );
            if (req_id == 0ULL) {
                break;
            }

            slot.in_use = true;
            slot.req_id = req_id;
            slot.layout = pb.layout;
            pb.req_id   = req_id;
            prefetched_bounces_.push_back(pb);
            total_lookahead_prefetched_ += 1ULL;
        }
    };

    auto dispatch_bounce_slot_to_gpu = [&](BounceSlot& slot, bool& hits_h2d_synced) -> bool {
        const RoutedExpertJob& job   = jobs[slot.job_idx];
        const uint32_t         rslot = ring_cursor_ % expert_ring_.num_slots;
        ++ring_cursor_;

        if (!check_cuda(
                cudaStreamWaitEvent(h2d_expert_stream_, expert_ring_.ev_compute_done[rslot], 0),
                "h2d miss expert wait compute done",
                out_error
            )) {
            return false;
        }

        uint8_t*       d_slot = expert_ring_.slot_ptr(rslot);
        const uint8_t* h_base = slot.ptr;
        if (!check_cuda(
                cudaMemcpyAsync(
                    d_slot + dst_off_g,
                    h_base + layout_off_gate(slot.layout),
                    static_cast<size_t>(bytes_g),
                    cudaMemcpyHostToDevice,
                    h2d_expert_stream_
                ),
                "H2D miss gate",
                out_error
            ) ||
            !check_cuda(
                cudaMemcpyAsync(
                    d_slot + dst_off_u,
                    h_base + layout_off_up(slot.layout),
                    static_cast<size_t>(bytes_u),
                    cudaMemcpyHostToDevice,
                    h2d_expert_stream_
                ),
                "H2D miss up",
                out_error
            ) ||
            !check_cuda(
                cudaMemcpyAsync(
                    d_slot + dst_off_d,
                    h_base + layout_off_down(slot.layout),
                    static_cast<size_t>(bytes_d),
                    cudaMemcpyHostToDevice,
                    h2d_expert_stream_
                ),
                "H2D miss down",
                out_error
            ) ||
            !check_cuda(
                cudaEventRecord(expert_ring_.ev_h2d_done[rslot], h2d_expert_stream_),
                "record miss expert h2d_done",
                out_error
            ) ||
            !check_cuda(
                cudaEventRecord(slot.h2d_done, h2d_expert_stream_),
                "record bounce h2d_done",
                out_error
            )) {
            return false;
        }

        slot.req_id = 0ULL;

        kernels::DsExpertSliceView slices{};
        slices.d_gate = d_slot + dst_off_g;
        slices.d_up   = d_slot + dst_off_u;
        slices.d_down = d_slot + dst_off_d;

        if (!launch_expert_compute(job, rslot, slices)) {
            return false;
        }

        if (!hits_h2d_synced) {
            if (!check_cuda(cudaStreamSynchronize(h2d_expert_stream_), "sync hit h2d before admit", out_error)) {
                return false;
            }
            hits_h2d_synced = true;
            reclaim_finished_h2d_bounces();
        }
        vortex::moe::ExpertKey key{};
        key.layer_idx = static_cast<uint16_t>(layer_idx);
        key.expert_id = job.expert_id;
        expert_cache_.try_admit_from_bounce(key, slot.ptr, slot.layout, nullptr);
        return true;
    };

    // Buoc A: Day ngay cac Cache Miss chua duoc prefetch xuong NVMe IOCP
    if (!submit_available_misses()) {
        return false;
    }
    submit_lookahead_prefetches();

    // Buoc B: Trong luc NVMe dang doc, stream va tinh toan toan bo Cache Hits qua ExpertVramRing
    for (uint32_t jidx : hit_jobs) {
        const RoutedExpertJob&  job  = jobs[jidx];
        const CachedExpertView& view = job.cache_view;
        const uint32_t rslot         = ring_cursor_ % expert_ring_.num_slots;
        ++ring_cursor_;

        if (!check_cuda(
                cudaStreamWaitEvent(h2d_expert_stream_, expert_ring_.ev_compute_done[rslot], 0),
                "h2d expert wait compute done",
                out_error
            )) {
            return false;
        }

        uint8_t* d_slot = expert_ring_.slot_ptr(rslot);
        if (!check_cuda(
                cudaMemcpyAsync(
                    d_slot,
                    view.base_ptr,
                    static_cast<size_t>(view.packed_bytes),
                    cudaMemcpyHostToDevice,
                    h2d_expert_stream_
                ),
                "H2D cached expert packed",
                out_error
            ) ||
            !check_cuda(
                cudaEventRecord(expert_ring_.ev_h2d_done[rslot], h2d_expert_stream_),
                "record cached expert h2d_done",
                out_error
            )) {
            return false;
        }

        kernels::DsExpertSliceView slices{};
        slices.d_gate = d_slot + layout_off_gate(view.layout);
        slices.d_up   = d_slot + layout_off_up(view.layout);
        slices.d_down = d_slot + layout_off_down(view.layout);

        if (!launch_expert_compute(job, rslot, slices)) {
            return false;
        }
    }

    bool hits_h2d_synced = hit_jobs.empty();

    // Buoc B2: Tieu thu ngay cac expert Lookahead da doc xong san tu tang l - 1 (0 ms cho NVMe!)
    {
        std::vector<ReadyPrefetch> to_dispatch;
        to_dispatch.swap(ready_prefetches);
        for (const auto& rp : to_dispatch) {
            BounceSlot& slot = bounce_slots_[rp.bounce_idx];
            if (!dispatch_bounce_slot_to_gpu(slot, hits_h2d_synced)) {
                return false;
            }
        }
    }

    // Buoc C: Thu hoi NVMe IOCP Misses, nap ExpertVramRing tu Pinned Bounce + TinyLFU admit + Prefetch tang l+1
    while (next_miss_idx < miss_jobs.size() || !req_to_bounce.empty()) {
        if (!submit_available_misses()) {
            return false;
        }
        submit_lookahead_prefetches();

        if (req_to_bounce.empty()) {
            bool waited = false;
            for (size_t i = 0U; i < bounce_slots_.size(); ++i) {
                BounceSlot& b = bounce_slots_[i];
                if (b.in_use && b.req_id == 0ULL && !is_bounce_protected(i)) {
                    if (!check_cuda(cudaEventSynchronize(b.h2d_done), "sync bounce h2d_done", out_error)) {
                        return false;
                    }
                    b.in_use = false;
                    waited   = true;
                    break;
                }
            }
            if (!waited) {
                // Neu tat ca slot dang bi giu boi prefetch/orphan in-flight, thu hoi 1 IOCP hoan tat
                if (!prefetched_bounces_.empty()) {
                    uint64_t               done_req = 0ULL;
                    vortex::moe::ExpertKey done_key{};
                    if (streamer_.poll_completed(done_req, done_key, 100U)) {
                        for (auto pit = prefetched_bounces_.begin(); pit != prefetched_bounces_.end(); ++pit) {
                            if (!pit->completed && pit->req_id == done_req) {
                                if (pit->orphan) {
                                    bounce_slots_[pit->bounce_idx].in_use = false;
                                    bounce_slots_[pit->bounce_idx].req_id = 0ULL;
                                    prefetched_bounces_.erase(pit);
                                } else {
                                    pit->completed                        = true;
                                    pit->req_id                           = 0ULL;
                                    bounce_slots_[pit->bounce_idx].req_id = 0ULL;
                                }
                                waited = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!waited) {
                out_error = "Deadlock trong hang doi bounce slot NVMe tai Layer " + std::to_string(layer_idx);
                return false;
            }
            continue;
        }

        uint64_t               done_req = 0ULL;
        vortex::moe::ExpertKey done_key{};
        const uint32_t timeout_ms = (next_miss_idx < miss_jobs.size()) ? 1U : 5000U;
        if (!streamer_.poll_completed(done_req, done_key, timeout_ms)) {
            reclaim_finished_h2d_bounces();
            continue;
        }

        auto it = req_to_bounce.find(done_req);
        if (it == req_to_bounce.end()) {
            // Co the la 1 lenh Lookahead Prefetch (hoac orphan) da doc xong som
            for (auto pit = prefetched_bounces_.begin(); pit != prefetched_bounces_.end(); ++pit) {
                if (!pit->completed && pit->req_id == done_req) {
                    if (pit->orphan) {
                        bounce_slots_[pit->bounce_idx].in_use = false;
                        bounce_slots_[pit->bounce_idx].req_id = 0ULL;
                        prefetched_bounces_.erase(pit);
                    } else {
                        pit->completed                        = true;
                        pit->req_id                           = 0ULL;
                        bounce_slots_[pit->bounce_idx].req_id = 0ULL;
                    }
                    break;
                }
            }
            continue;
        }

        const uint32_t bidx = it->second;
        req_to_bounce.erase(it);

        BounceSlot& slot = bounce_slots_[static_cast<size_t>(bidx)];
        if (!dispatch_bounce_slot_to_gpu(slot, hits_h2d_synced)) {
            return false;
        }
    }

    // Tan dung khe Bounce vua ranh de phat not lenh Lookahead cho tang l + 1 trong luc tang l + 1 chay MLA Attention
    submit_lookahead_prefetches();
    return true;
}

bool DeepSeekV3Runtime::forward_all_layers(
    int                                       batch_tokens,
    int                                       past_len,
    bool                                      spec_verify_mode,
    const kernels::DeepSeekTreeAttentionMeta* tree_meta,
    std::string&                              out_error
) {
    const uint32_t num_layers   = index_.config.num_layers;
    const uint32_t dense_layers = index_.config.leading_dense_blocks;

    // 1. 3 lop Dense dau (L0..L2)
    bool had_dense_spillover = false;
    for (uint32_t l = 0U; l < dense_layers && l < num_layers; ++l) {
        if (!hot_weights_.is_layer_vram_resident(l)) {
            had_dense_spillover = true;
        }
        if (!run_dense_layer(l, batch_tokens, past_len, tree_meta, out_error)) {
            return false;
        }
    }

    // Bao dam h2d_hot_stream_ khong ghi de d_staging_pool_ truoc khi Dense FFN cuoi hoan tat
    if (had_dense_spillover) {
        if (!check_cuda(
                cudaStreamWaitEvent(h2d_hot_stream_, ev_dense_ffn_done_, 0),
                "h2d wait dense_ffn_done before MoE",
                out_error
            )) {
            return false;
        }
    }

    // 2. 58 lop MoE (L3..L60) voi chong lap DMA PCIe + NVMe IOCP + Cross-Layer Lookahead Prefetching
    bool     next_prestaged = false;
    uint32_t cur_stage_slot = 0U;
    for (uint32_t l = dense_layers; l < num_layers; ++l) {
        uint32_t next_slot = cur_stage_slot;
        if (!run_moe_layer(
                l,
                batch_tokens,
                past_len,
                spec_verify_mode,
                tree_meta,
                cur_stage_slot,
                next_prestaged,
                next_slot,
                out_error
            )) {
            drain_prefetched_bounces();
            return false;
        }
        cur_stage_slot = next_slot;
    }

    // Giai phong moi lenh Lookahead/orphan con sot lai truoc khi tai su dung Bounce Pool cho LM Head
    drain_prefetched_bounces();
    return true;
}

int32_t DeepSeekV3Runtime::sample_from_host_logits(
    float*                        logits_row,
    int                           vocab_size,
    const DeepSeekSamplingParams& sampling,
    const std::vector<int32_t>&   extra_recent
) {
    const bool apply_rep_pen = (sampling.repeat_penalty > 1.0f)
        && (sampling.repeat_last_n > 0)
        && (!recent_tokens_.empty() || !extra_recent.empty());

    if (apply_rep_pen) {
        const size_t total_rec = recent_tokens_.size() + extra_recent.size();
        const size_t window    = std::min<size_t>(total_rec, static_cast<size_t>(sampling.repeat_last_n));
        const size_t start_idx = total_rec - window;

        std::unordered_set<int32_t> seen;
        seen.reserve(window * 2U);

        for (size_t pos = start_idx; pos < total_rec; ++pos) {
            const int32_t tid = (pos < recent_tokens_.size())
                ? recent_tokens_[pos]
                : extra_recent[pos - recent_tokens_.size()];
            if (tid >= 0 && tid < vocab_size && seen.insert(tid).second) {
                float& lg = logits_row[tid];
                if (lg > 0.0f) {
                    lg /= sampling.repeat_penalty;
                } else {
                    lg *= sampling.repeat_penalty;
                }
            }
        }
    }

    if (sampling.temperature <= 0.0f) {
        float   best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0;
        for (int i = 0; i < vocab_size; ++i) {
            if (logits_row[i] > best_v) {
                best_v = logits_row[i];
                best_i = i;
            }
        }
        return best_i;
    }

    if (sampling.seed != rng_seed_loaded_) {
        rng_.seed(sampling.seed);
        rng_seed_loaded_ = sampling.seed;
    }

    int k = (sampling.top_k > 0 && sampling.top_k < vocab_size) ? sampling.top_k : vocab_size;
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits_row[i];
        if (std::isfinite(v)) {
            cands.emplace_back(v, i);
        }
    }
    if (cands.empty()) {
        return 0;
    }
    if (k > static_cast<int>(cands.size())) {
        k = static_cast<int>(cands.size());
    }

    auto cmp_desc = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return a.second < b.second;
    };
    if (k < static_cast<int>(cands.size())) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cmp_desc);
        cands.resize(static_cast<size_t>(k));
    }
    std::sort(cands.begin(), cands.end(), cmp_desc);

    const float inv_temp = 1.0f / std::max(1e-5f, sampling.temperature);
    const float max_lg   = cands[0].first;
    std::vector<float> probs(cands.size(), 0.0f);
    double sum_p = 0.0;
    for (size_t i = 0U; i < cands.size(); ++i) {
        const float p = std::exp((cands[i].first - max_lg) * inv_temp);
        probs[i]      = p;
        sum_p        += static_cast<double>(p);
    }

    if (sum_p <= 0.0 || !std::isfinite(sum_p)) {
        return cands[0].second;
    }

    const float inv_sum = static_cast<float>(1.0 / sum_p);
    for (float& p : probs) {
        p *= inv_sum;
    }

    const float top_p = std::clamp(sampling.top_p, 1e-4f, 1.0f);
    size_t keep = 1U;
    double cum  = static_cast<double>(probs[0]);
    while (keep < probs.size() && cum < static_cast<double>(top_p)) {
        cum += static_cast<double>(probs[keep]);
        ++keep;
    }

    std::uniform_real_distribution<double> dist(0.0, cum);
    const double r = dist(rng_);
    double acc     = 0.0;
    int32_t picked = cands[keep - 1U].second;
    for (size_t i = 0U; i < keep; ++i) {
        acc += static_cast<double>(probs[i]);
        if (r <= acc) {
            picked = cands[i].second;
            break;
        }
    }
    return picked;
}

bool DeepSeekV3Runtime::compute_lm_head_and_sample(
    int                           last_token_idx,
    const DeepSeekSamplingParams& sampling,
    int32_t&                      out_token,
    double&                       out_lm_head_ms,
    std::string&                  out_error
) {
    const auto t_lm0 = Clock::now();
    drain_prefetched_bounces();

    const int     hidden_dim = static_cast<int>(index_.config.hidden_dim);
    const int     vocab_size = static_cast<int>(index_.config.vocab_size);
    const float*  d_last_h   = d_hidden_ + static_cast<size_t>(last_token_idx) * static_cast<size_t>(hidden_dim);
    const uint8_t lm_qtype   = index_.output.quant_type;

    // 1. Final RMSNorm cho token cuoi cung -> luu vao kernels_.d_norm_buf()
    if (!kernels_.forward_final_norm(d_last_h, hot_weights_.d_output_norm(), 1, compute_stream_)) {
        out_error = "forward_final_norm that bai tai cuoi Layer 60.";
        return false;
    }

    // 2. Chieu LM Head output.weight (724.95 MiB [Q6_K]) -> d_logits_[0..vocab_size-1]
    if (hot_weights_.lm_head_in_vram() && hot_weights_.lm_head_vram_ptr() != nullptr) {
        if (!kernels_.forward_lm_head_chunk(
                lm_qtype,
                hot_weights_.lm_head_vram_ptr(),
                vocab_size,
                1,
                d_logits_,
                vocab_size,
                compute_stream_
            )) {
            out_error = "forward_lm_head_chunk (VRAM) that bai.";
            return false;
        }
    } else {
        if (!check_cuda(cudaStreamSynchronize(h2d_expert_stream_), "sync h2d_expert_stream before LM Head", out_error)) {
            return false;
        }
        for (auto& b : bounce_slots_) {
            b.in_use = false;
            b.req_id = 0ULL;
        }

        if (!check_cuda(cudaEventRecord(ev_lm_comp_done_[0], compute_stream_), "record pre-LM compute fence", out_error) ||
            !check_cuda(cudaStreamWaitEvent(h2d_expert_stream_, ev_lm_comp_done_[0], 0), "h2d wait pre-LM compute", out_error)) {
            return false;
        }

        const uint64_t out_rows = (index_.output.ne[1] > 0ULL)
            ? index_.output.ne[1]
            : static_cast<uint64_t>(vocab_size);
        const uint64_t row_bytes = index_.output.total_bytes / out_rows;
        if (row_bytes == 0ULL) {
            out_error = "Kich thuoc 1 hang output.weight khong hop le (0 byte).";
            return false;
        }

        const uint64_t half_ring_bytes   = expert_ring_.total_bytes / 2ULL;
        const uint64_t half_bounce_bytes = (static_cast<uint64_t>(bounce_slots_.size()) * bounce_slot_bytes_) / 2ULL;
        const uint64_t buf_cap_bytes     = std::min(half_ring_bytes, half_bounce_bytes);

        int max_rows_per_chunk = static_cast<int>(buf_cap_bytes / row_bytes);
        if (max_rows_per_chunk > 256) {
            max_rows_per_chunk = (max_rows_per_chunk / 256) * 256;
        }
        if (max_rows_per_chunk < 1) {
            out_error = "ExpertVramRing qua nho khong chua noi 1 hang output.weight.";
            return false;
        }

        uint8_t* d_lm_buf[2] = {
            expert_ring_.d_pool,
            expert_ring_.d_pool + half_ring_bytes
        };
        uint8_t* h_lm_buf[2] = {
            bounce_slots_[0].ptr,
            bounce_slots_[0].ptr + buf_cap_bytes
        };

        const bool use_host_ram_copy =
            (!opts_.stream_lm_head_from_disk) && (hot_weights_.lm_head_host_ptr() != nullptr);
        const uint8_t* h_lm_full = static_cast<const uint8_t*>(hot_weights_.lm_head_host_ptr());

        int chunk_idx = 0;
        for (int row_start = 0; row_start < vocab_size; row_start += max_rows_per_chunk, ++chunk_idx) {
            const int      buf         = chunk_idx & 1;
            const int      chunk_rows  = std::min(max_rows_per_chunk, vocab_size - row_start);
            const uint64_t byte_off    = static_cast<uint64_t>(row_start) * row_bytes;
            const size_t   chunk_bytes = static_cast<size_t>(static_cast<uint64_t>(chunk_rows) * row_bytes);

            if (chunk_idx >= 2) {
                if (!check_cuda(cudaEventSynchronize(ev_lm_h2d_done_[buf]), "sync ev_lm_h2d_done", out_error)) {
                    return false;
                }
            }

            if (use_host_ram_copy) {
                std::memcpy(h_lm_buf[buf], h_lm_full + byte_off, chunk_bytes);
            } else {
                if (!streamer_.read_span_sync(index_.output, byte_off, chunk_bytes, h_lm_buf[buf])) {
                    out_error = "read_span_sync output.weight that bai tai row " + std::to_string(row_start)
                              + ": " + streamer_.last_error();
                    return false;
                }
            }

            if (chunk_idx >= 2) {
                if (!check_cuda(
                        cudaStreamWaitEvent(h2d_expert_stream_, ev_lm_comp_done_[buf], 0),
                        "h2d wait ev_lm_comp_done",
                        out_error
                    )) {
                    return false;
                }
            }

            if (!check_cuda(
                    cudaMemcpyAsync(d_lm_buf[buf], h_lm_buf[buf], chunk_bytes, cudaMemcpyHostToDevice, h2d_expert_stream_),
                    "H2D LM Head chunk",
                    out_error
                ) ||
                !check_cuda(cudaEventRecord(ev_lm_h2d_done_[buf], h2d_expert_stream_), "record ev_lm_h2d_done", out_error) ||
                !check_cuda(cudaStreamWaitEvent(compute_stream_, ev_lm_h2d_done_[buf], 0), "compute wait LM chunk", out_error)) {
                return false;
            }

            if (!kernels_.forward_lm_head_chunk(
                    lm_qtype,
                    d_lm_buf[buf],
                    chunk_rows,
                    1,
                    d_logits_ + row_start,
                    vocab_size,
                    compute_stream_
                )) {
                out_error = "forward_lm_head_chunk that bai tai row_start = " + std::to_string(row_start);
                return false;
            }

            if (!check_cuda(cudaEventRecord(ev_lm_comp_done_[buf], compute_stream_), "record ev_lm_comp_done", out_error)) {
                return false;
            }
        }
    }

    // 3. GPU Argmax (Greedy khong repeat_penalty) hoac Repeat-Penalty + Top-K / Top-P Sampling
    const bool apply_rep_pen = (sampling.repeat_penalty > 1.0f) && !recent_tokens_.empty() && (sampling.repeat_last_n > 0);
    if (sampling.temperature <= 0.0f && !apply_rep_pen) {
        ds_argmax_f32_batch_kernel<<<1, 1024, 0, compute_stream_>>>(
            d_logits_,
            vocab_size,
            d_argmax_idx_,
            d_argmax_val_
        );
        if (!check_cuda(cudaGetLastError(), "launch ds_argmax_f32_batch_kernel", out_error) ||
            !check_cuda(
                cudaMemcpyAsync(h_argmax_idx_, d_argmax_idx_, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_),
                "D2H argmax_idx",
                out_error
            ) ||
            !check_cuda(cudaStreamSynchronize(compute_stream_), "sync GPU argmax", out_error)) {
            return false;
        }
        out_token      = h_argmax_idx_[0];
        out_lm_head_ms = elapsed_ms(t_lm0, Clock::now());
        return true;
    }

    if (!check_cuda(
            cudaMemcpyAsync(
                h_logits_,
                d_logits_,
                static_cast<size_t>(vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost,
                compute_stream_
            ),
            "D2H logits for sampling",
            out_error
        ) ||
        !check_cuda(cudaStreamSynchronize(compute_stream_), "sync logits D2H", out_error)) {
        return false;
    }

    static const std::vector<int32_t> kNoExtra{};
    out_token      = sample_from_host_logits(h_logits_, vocab_size, sampling, kNoExtra);
    out_lm_head_ms = elapsed_ms(t_lm0, Clock::now());
    return true;
}

bool DeepSeekV3Runtime::compute_lm_head_and_sample_batch(
    int                           batch_tokens,
    const DeepSeekSamplingParams& sampling,
    std::vector<int32_t>&         out_tokens,
    double&                       out_lm_head_ms,
    std::string&                  out_error
) {
    const auto t_lm0 = Clock::now();
    drain_prefetched_bounces();

    if (batch_tokens < 1 || batch_tokens > kDsMaxSpecVerifyBatch) {
        out_error = "compute_lm_head_and_sample_batch: batch_tokens vuot pham vi [1..kDsMaxSpecVerifyBatch].";
        return false;
    }

    const int     vocab_size = static_cast<int>(index_.config.vocab_size);
    const uint8_t lm_qtype   = index_.output.quant_type;

    // 1. Final RMSNorm song song cho ca B vi tri
    if (!kernels_.forward_final_norm(d_hidden_, hot_weights_.d_output_norm(), batch_tokens, compute_stream_)) {
        out_error = "forward_final_norm (batch) that bai tai cuoi Layer 60.";
        return false;
    }

    // 2. Chieu LM Head output.weight (1 luot doc 724.95 MiB Q6_K chung cho ca B vi tri!)
    if (hot_weights_.lm_head_in_vram() && hot_weights_.lm_head_vram_ptr() != nullptr) {
        if (!kernels_.forward_lm_head_chunk(
                lm_qtype,
                hot_weights_.lm_head_vram_ptr(),
                vocab_size,
                batch_tokens,
                d_logits_,
                vocab_size,
                compute_stream_
            )) {
            out_error = "forward_lm_head_chunk (VRAM batch) that bai.";
            return false;
        }
    } else {
        if (!check_cuda(cudaStreamSynchronize(h2d_expert_stream_), "sync h2d_expert_stream before batch LM Head", out_error)) {
            return false;
        }
        for (auto& b : bounce_slots_) {
            b.in_use = false;
            b.req_id = 0ULL;
        }

        if (!check_cuda(cudaEventRecord(ev_lm_comp_done_[0], compute_stream_), "record pre-LM batch fence", out_error) ||
            !check_cuda(cudaStreamWaitEvent(h2d_expert_stream_, ev_lm_comp_done_[0], 0), "h2d wait pre-LM batch", out_error)) {
            return false;
        }

        const uint64_t out_rows = (index_.output.ne[1] > 0ULL)
            ? index_.output.ne[1]
            : static_cast<uint64_t>(vocab_size);
        const uint64_t row_bytes = index_.output.total_bytes / out_rows;
        if (row_bytes == 0ULL) {
            out_error = "Kich thuoc 1 hang output.weight khong hop le (0 byte).";
            return false;
        }

        const uint64_t half_ring_bytes   = expert_ring_.total_bytes / 2ULL;
        const uint64_t half_bounce_bytes = (static_cast<uint64_t>(bounce_slots_.size()) * bounce_slot_bytes_) / 2ULL;
        const uint64_t buf_cap_bytes     = std::min(half_ring_bytes, half_bounce_bytes);

        int max_rows_per_chunk = static_cast<int>(buf_cap_bytes / row_bytes);
        if (max_rows_per_chunk > 256) {
            max_rows_per_chunk = (max_rows_per_chunk / 256) * 256;
        }
        if (max_rows_per_chunk < 1) {
            out_error = "ExpertVramRing qua nho khong chua noi 1 hang output.weight.";
            return false;
        }

        uint8_t* d_lm_buf[2] = {
            expert_ring_.d_pool,
            expert_ring_.d_pool + half_ring_bytes
        };
        uint8_t* h_lm_buf[2] = {
            bounce_slots_[0].ptr,
            bounce_slots_[0].ptr + buf_cap_bytes
        };

        const bool use_host_ram_copy =
            (!opts_.stream_lm_head_from_disk) && (hot_weights_.lm_head_host_ptr() != nullptr);
        const uint8_t* h_lm_full = static_cast<const uint8_t*>(hot_weights_.lm_head_host_ptr());

        int chunk_idx = 0;
        for (int row_start = 0; row_start < vocab_size; row_start += max_rows_per_chunk, ++chunk_idx) {
            const int      buf         = chunk_idx & 1;
            const int      chunk_rows  = std::min(max_rows_per_chunk, vocab_size - row_start);
            const uint64_t byte_off    = static_cast<uint64_t>(row_start) * row_bytes;
            const size_t   chunk_bytes = static_cast<size_t>(static_cast<uint64_t>(chunk_rows) * row_bytes);

            if (chunk_idx >= 2) {
                if (!check_cuda(cudaEventSynchronize(ev_lm_h2d_done_[buf]), "sync batch ev_lm_h2d_done", out_error)) {
                    return false;
                }
            }

            if (use_host_ram_copy) {
                std::memcpy(h_lm_buf[buf], h_lm_full + byte_off, chunk_bytes);
            } else {
                if (!streamer_.read_span_sync(index_.output, byte_off, chunk_bytes, h_lm_buf[buf])) {
                    out_error = "read_span_sync output.weight (batch) that bai tai row " + std::to_string(row_start)
                              + ": " + streamer_.last_error();
                    return false;
                }
            }

            if (chunk_idx >= 2) {
                if (!check_cuda(
                        cudaStreamWaitEvent(h2d_expert_stream_, ev_lm_comp_done_[buf], 0),
                        "h2d wait batch ev_lm_comp_done",
                        out_error
                    )) {
                    return false;
                }
            }

            if (!check_cuda(
                    cudaMemcpyAsync(d_lm_buf[buf], h_lm_buf[buf], chunk_bytes, cudaMemcpyHostToDevice, h2d_expert_stream_),
                    "H2D batch LM Head chunk",
                    out_error
                ) ||
                !check_cuda(cudaEventRecord(ev_lm_h2d_done_[buf], h2d_expert_stream_), "record batch ev_lm_h2d_done", out_error) ||
                !check_cuda(cudaStreamWaitEvent(compute_stream_, ev_lm_h2d_done_[buf], 0), "compute wait batch LM chunk", out_error)) {
                return false;
            }

            if (!kernels_.forward_lm_head_chunk(
                    lm_qtype,
                    d_lm_buf[buf],
                    chunk_rows,
                    batch_tokens,
                    d_logits_ + row_start,
                    vocab_size,
                    compute_stream_
                )) {
                out_error = "forward_lm_head_chunk (batch) that bai tai row_start = " + std::to_string(row_start);
                return false;
            }

            if (!check_cuda(cudaEventRecord(ev_lm_comp_done_[buf], compute_stream_), "record batch ev_lm_comp_done", out_error)) {
                return false;
            }
        }
    }

    // 3. Streaming GPU Argmax cho ca B vi tri (Greedy khong repeat_penalty) hoac D2H Batched Sampling
    out_tokens.resize(static_cast<size_t>(batch_tokens));
    const bool apply_rep_pen = (sampling.repeat_penalty > 1.0f) && !recent_tokens_.empty() && (sampling.repeat_last_n > 0);
    if (sampling.temperature <= 0.0f && !apply_rep_pen) {
        ds_argmax_f32_batch_kernel<<<static_cast<unsigned int>(batch_tokens), 1024, 0, compute_stream_>>>(
            d_logits_,
            vocab_size,
            d_argmax_idx_,
            d_argmax_val_
        );
        if (!check_cuda(cudaGetLastError(), "launch ds_argmax_f32_batch_kernel (batch)", out_error) ||
            !check_cuda(
                cudaMemcpyAsync(
                    h_argmax_idx_,
                    d_argmax_idx_,
                    static_cast<size_t>(batch_tokens) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    compute_stream_
                ),
                "D2H batch argmax_idx",
                out_error
            ) ||
            !check_cuda(cudaStreamSynchronize(compute_stream_), "sync batch GPU argmax", out_error)) {
            return false;
        }
        for (int b = 0; b < batch_tokens; ++b) {
            out_tokens[static_cast<size_t>(b)] = h_argmax_idx_[b];
        }
        out_lm_head_ms = elapsed_ms(t_lm0, Clock::now());
        return true;
    }

    const size_t total_logits = static_cast<size_t>(batch_tokens) * static_cast<size_t>(vocab_size);
    if (!check_cuda(
            cudaMemcpyAsync(
                h_logits_,
                d_logits_,
                total_logits * sizeof(float),
                cudaMemcpyDeviceToHost,
                compute_stream_
            ),
            "D2H batch logits for sampling",
            out_error
        ) ||
        !check_cuda(cudaStreamSynchronize(compute_stream_), "sync batch logits D2H", out_error)) {
        return false;
    }

    std::vector<int32_t> extra_recent;
    extra_recent.reserve(static_cast<size_t>(batch_tokens));
    for (int b = 0; b < batch_tokens; ++b) {
        float* row = h_logits_ + static_cast<size_t>(b) * static_cast<size_t>(vocab_size);
        const int32_t picked = sample_from_host_logits(row, vocab_size, sampling, extra_recent);
        out_tokens[static_cast<size_t>(b)] = picked;
        extra_recent.push_back(picked);
    }

    out_lm_head_ms = elapsed_ms(t_lm0, Clock::now());
    return true;
}

void DeepSeekV3Runtime::record_recent_token(int32_t token_id) {
    recent_tokens_.push_back(token_id);
    constexpr size_t kMaxRecentKeep = 512U;
    if (recent_tokens_.size() > kMaxRecentKeep) {
        recent_tokens_.erase(recent_tokens_.begin(), recent_tokens_.begin() + (recent_tokens_.size() - kMaxRecentKeep));
    }
}

bool DeepSeekV3Runtime::prefill(
    const std::vector<int32_t>&   tokens,
    const DeepSeekSamplingParams& sampling,
    int32_t&                      out_next_token,
    std::string&                  out_error
) {
    out_error.clear();
    if (!ready_) {
        out_error = "DeepSeekV3Runtime chua duoc khoi tao.";
        return false;
    }
    if (tokens.empty()) {
        out_error = "Danh sach token prefill rong.";
        return false;
    }
    if (current_seq_len_ + static_cast<uint32_t>(tokens.size()) > opts_.max_seq_len) {
        out_error = "Vuot qua gioi han ngu canh max_seq_len (" + std::to_string(opts_.max_seq_len) + ").";
        return false;
    }

    const int max_chunk = opts_.max_prefill_chunk;
    size_t offset = 0U;
    while (offset < tokens.size()) {
        const int chunk   = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), tokens.size() - offset));
        const int past_ln = static_cast<int>(current_seq_len_);

        if (!embed_tokens(tokens.data() + offset, chunk, out_error)) {
            return false;
        }
        if (!forward_all_layers(chunk, past_ln, /*spec_verify_mode=*/false, nullptr, out_error)) {
            return false;
        }

        for (int i = 0; i < chunk; ++i) {
            const int32_t tid = tokens[offset + static_cast<size_t>(i)];
            record_recent_token(tid);
            speculator_.observe_token(tid);
        }
        current_seq_len_ += static_cast<uint32_t>(chunk);
        offset           += static_cast<size_t>(chunk);

        if (offset == tokens.size()) {
            double lm_ms = 0.0;
            if (!compute_lm_head_and_sample(chunk - 1, sampling, out_next_token, lm_ms, out_error)) {
                return false;
            }
            last_stats_.lm_head_ms = lm_ms;
        }
    }

    return true;
}

bool DeepSeekV3Runtime::decode_step(
    int32_t                       token_id,
    const DeepSeekSamplingParams& sampling,
    int32_t&                      out_next_token,
    std::string&                  out_error
) {
    out_error.clear();
    if (!ready_) {
        out_error = "DeepSeekV3Runtime chua duoc khoi tao.";
        return false;
    }
    if (current_seq_len_ >= opts_.max_seq_len) {
        out_error = "Da cham tran ngu canh max_seq_len (" + std::to_string(opts_.max_seq_len) + ").";
        return false;
    }

    const int past_ln = static_cast<int>(current_seq_len_);
    if (!embed_tokens(&token_id, 1, out_error)) {
        return false;
    }
    if (!forward_all_layers(1, past_ln, /*spec_verify_mode=*/false, nullptr, out_error)) {
        return false;
    }

    record_recent_token(token_id);
    speculator_.observe_token(token_id);
    current_seq_len_ += 1U;

    double lm_ms = 0.0;
    if (!compute_lm_head_and_sample(0, sampling, out_next_token, lm_ms, out_error)) {
        return false;
    }
    last_stats_.lm_head_ms = lm_ms;
    return true;
}

bool DeepSeekV3Runtime::verify_spec_chain(
    const std::vector<int32_t>&   candidate_chain,
    const DeepSeekSamplingParams& sampling,
    DeepSeekSpecVerifyResult&     out_result,
    std::string&                  out_error
) {
    out_result = DeepSeekSpecVerifyResult{};
    out_error.clear();

    if (!ready_) {
        out_error = "DeepSeekV3Runtime chua duoc khoi tao.";
        return false;
    }
    if (candidate_chain.empty()) {
        out_error = "verify_spec_chain: candidate_chain rong.";
        return false;
    }

    const int B = static_cast<int>(candidate_chain.size());
    if (B == 1) {
        int32_t next_tok = -1;
        if (!decode_step(candidate_chain[0], sampling, next_tok, out_error)) {
            return false;
        }
        out_result.committed_tokens.push_back(candidate_chain[0]);
        out_result.next_token     = next_tok;
        out_result.draft_proposed = 0U;
        out_result.draft_accepted = 0U;
        out_result.lm_head_ms     = last_stats_.lm_head_ms;
        return true;
    }

    if (B > kDsMaxSpecVerifyBatch) {
        out_error = "verify_spec_chain: do dai chuoi vuot kDsMaxSpecVerifyBatch.";
        return false;
    }
    if (current_seq_len_ + static_cast<uint32_t>(B) > opts_.max_seq_len) {
        out_error = "verify_spec_chain: vuot qua gioi han ngu canh max_seq_len.";
        return false;
    }

    const int base_past_len = static_cast<int>(current_seq_len_);

    // 1. Embed va chay song song ca B tokens trong 1 luot quet 61 layers
    //    (b = 0 giu du Top-8; b >= 1 dung Adaptive Top-4 + Cache Hits)
    if (!embed_tokens(candidate_chain.data(), B, out_error)) {
        return false;
    }
    if (!forward_all_layers(B, base_past_len, /*spec_verify_mode=*/true, nullptr, out_error)) {
        return false;
    }

    // 2. Streaming LM Head + GPU Argmax / Sampling song song cho ca B vi tri
    std::vector<int32_t> target_preds;
    double               lm_ms = 0.0;
    if (!compute_lm_head_and_sample_batch(B, sampling, target_preds, lm_ms, out_error)) {
        return false;
    }

    // 3. So khop chuoi ung vien: luon chap nhan nut goc b = 0, chap nhan lien tiep b = 1..k khi khop target_preds
    out_result.committed_tokens.reserve(static_cast<size_t>(B));
    out_result.committed_tokens.push_back(candidate_chain[0]);
    out_result.draft_proposed = static_cast<uint32_t>(B - 1);
    out_result.draft_accepted = 0U;

    int32_t next_tok = target_preds[0];
    for (int b = 0; b < B - 1; ++b) {
        if (target_preds[static_cast<size_t>(b)] == candidate_chain[static_cast<size_t>(b + 1)]) {
            out_result.committed_tokens.push_back(candidate_chain[static_cast<size_t>(b + 1)]);
            out_result.draft_accepted += 1U;
            next_tok = target_preds[static_cast<size_t>(b + 1)];
        } else {
            next_tok = target_preds[static_cast<size_t>(b)];
            break;
        }
    }

    // 4. Nen BitExact MLA KV Cache theo dung nhanh thang cuoc [0..num_accepted-1]
    const int num_accepted = static_cast<int>(out_result.committed_tokens.size());
    for (int i = 0; i < num_accepted; ++i) {
        h_spec_accepted_nodes_[i] = i;
    }
    if (!check_cuda(
            cudaMemcpyAsync(
                d_spec_accepted_nodes_,
                h_spec_accepted_nodes_,
                static_cast<size_t>(num_accepted) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                compute_stream_
            ),
            "H2D spec accepted nodes",
            out_error
        )) {
        return false;
    }
    if (!kernels::compact_deepseek_mla_kv_cache(
            kv_cache_,
            base_past_len,
            d_spec_accepted_nodes_,
            num_accepted,
            compute_stream_
        )) {
        out_error = "compact_deepseek_mla_kv_cache that bai trong verify_spec_chain.";
        return false;
    }
    if (!check_cuda(cudaStreamSynchronize(compute_stream_), "sync compact_deepseek_mla_kv_cache", out_error)) {
        return false;
    }

    for (int32_t tid : out_result.committed_tokens) {
        record_recent_token(tid);
        speculator_.observe_token(tid);
    }
    current_seq_len_ = static_cast<uint32_t>(base_past_len + num_accepted);

    out_result.next_token  = next_tok;
    out_result.lm_head_ms  = lm_ms;
    last_stats_.lm_head_ms = lm_ms;
    return true;
}

bool DeepSeekV3Runtime::generate(
    const std::vector<int32_t>&   prompt_tokens,
    const DeepSeekTokenizer&      tokenizer,
    uint32_t                      max_new_tokens,
    const DeepSeekSamplingParams& sampling,
    const TokenCallback&          on_token,
    DeepSeekPerfStats&            out_stats,
    std::string&                  out_error
) {
    out_stats = DeepSeekPerfStats{};
    out_error.clear();

    if (!ready_) {
        out_error = "DeepSeekV3Runtime chua duoc khoi tao.";
        return false;
    }
    if (prompt_tokens.empty()) {
        out_error = "Prompt tokens rong.";
        return false;
    }

    if (opts_.enable_speculative && !speculator_.has_syntax_patterns()) {
        speculator_.seed_syntax_patterns(tokenizer);
    }

    const auto     io_before     = streamer_.get_stats();
    const auto     cache_before  = expert_cache_.stats();
    const uint64_t la_pref_0     = total_lookahead_prefetched_;
    const uint64_t la_hit_0      = total_lookahead_hits_;
    const uint64_t pruned_0      = total_experts_pruned_adaptive_;

    double  total_lm_head_ms = 0.0;
    int32_t next_tok         = -1;

    const auto t_prefill0 = Clock::now();
    if (!prefill(prompt_tokens, sampling, next_tok, out_error)) {
        return false;
    }
    const auto t_prefill1 = Clock::now();

    out_stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    out_stats.prefill_ms    = elapsed_ms(t_prefill0, t_prefill1);
    out_stats.ttft_ms       = out_stats.prefill_ms;
    total_lm_head_ms       += last_stats_.lm_head_ms;

    Utf8StreamDecoder utf8_dec;

    while (out_stats.generated_tokens < max_new_tokens) {
        if (tokenizer.is_stop_token(next_tok)) {
            break;
        }

        const std::string raw   = tokenizer.decode_token_bytes(next_tok, /*skip_special=*/true);
        const std::string piece = utf8_dec.push_bytes(raw);
        out_stats.generated_tokens += 1U;

        if (on_token && !on_token(next_tok, piece)) {
            break;
        }

        if (out_stats.generated_tokens >= max_new_tokens || current_seq_len_ >= opts_.max_seq_len) {
            break;
        }

        // Kiem tra co de xuat chuoi Speculative Zero-VRAM khong
        std::vector<int32_t> draft_suffix;
        if (opts_.enable_speculative && opts_.spec_max_draft_tokens > 0) {
            const uint32_t rem_gen = max_new_tokens - out_stats.generated_tokens;
            const uint32_t rem_kv  = (opts_.max_seq_len > current_seq_len_)
                ? (opts_.max_seq_len - current_seq_len_)
                : 0U;
            if (rem_gen >= 1U && rem_kv >= 2U) {
                const uint32_t max_d = std::min<uint32_t>(
                    static_cast<uint32_t>(opts_.spec_max_draft_tokens),
                    std::min<uint32_t>(
                        static_cast<uint32_t>(kDsMaxSpecVerifyBatch - 1),
                        std::min<uint32_t>(rem_gen, rem_kv - 1U)
                    )
                );
                if (max_d >= 1U) {
                    draft_suffix = speculator_.propose(next_tok, max_d);
                    // Cat bo truoc stop token de khong speculate qua EOS
                    for (size_t i = 0U; i < draft_suffix.size(); ++i) {
                        if (tokenizer.is_stop_token(draft_suffix[i])) {
                            draft_suffix.resize(i);
                            break;
                        }
                    }
                }
            }
        }

        if (draft_suffix.empty()) {
            const auto t_dec0 = Clock::now();
            int32_t produced  = -1;
            if (!decode_step(next_tok, sampling, produced, out_error)) {
                return false;
            }
            const auto t_dec1 = Clock::now();

            out_stats.decode_ms            += elapsed_ms(t_dec0, t_dec1);
            out_stats.decode_forward_steps += 1U;
            total_lm_head_ms               += last_stats_.lm_head_ms;
            next_tok                        = produced;
        } else {
            const uint32_t kv_before_verify = current_seq_len_;
            std::vector<int32_t> chain;
            chain.reserve(1U + draft_suffix.size());
            chain.push_back(next_tok);
            chain.insert(chain.end(), draft_suffix.begin(), draft_suffix.end());

            const auto t_dec0 = Clock::now();
            DeepSeekSpecVerifyResult spec_res{};
            if (!verify_spec_chain(chain, sampling, spec_res, out_error)) {
                return false;
            }
            const auto t_dec1 = Clock::now();

            out_stats.decode_ms            += elapsed_ms(t_dec0, t_dec1);
            out_stats.decode_forward_steps += 1U;
            out_stats.spec_verify_steps    += 1U;
            out_stats.spec_draft_proposed  += spec_res.draft_proposed;
            out_stats.spec_draft_accepted  += spec_res.draft_accepted;
            total_lm_head_ms               += spec_res.lm_head_ms;

            // Phat cac token nhap da duoc chap nhan (index 1..k; index 0 la next_tok da phat o tren)
            bool stop_generation = false;
            for (size_t i = 1U; i < spec_res.committed_tokens.size(); ++i) {
                const int32_t acc_tok = spec_res.committed_tokens[i];
                if (tokenizer.is_stop_token(acc_tok)) {
                    truncate_kv_cache(kv_before_verify + static_cast<uint32_t>(i));
                    stop_generation = true;
                    break;
                }
                const std::string acc_raw   = tokenizer.decode_token_bytes(acc_tok, /*skip_special=*/true);
                const std::string acc_piece = utf8_dec.push_bytes(acc_raw);
                out_stats.generated_tokens += 1U;

                if (on_token && !on_token(acc_tok, acc_piece)) {
                    truncate_kv_cache(kv_before_verify + static_cast<uint32_t>(i + 1U));
                    stop_generation = true;
                    break;
                }
                if (out_stats.generated_tokens >= max_new_tokens) {
                    if (i + 1U < spec_res.committed_tokens.size()) {
                        truncate_kv_cache(kv_before_verify + static_cast<uint32_t>(i + 1U));
                    }
                    stop_generation = true;
                    break;
                }
            }

            if (stop_generation) {
                break;
            }
            next_tok = spec_res.next_token;
        }
    }

    const std::string tail = utf8_dec.flush();
    if (!tail.empty() && on_token) {
        on_token(-1, tail);
    }

    const auto io_after    = streamer_.get_stats();
    const auto cache_after = expert_cache_.stats();

    out_stats.lm_head_ms              = total_lm_head_ms;
    out_stats.expert_cache_hits       = (cache_after.hits >= cache_before.hits) ? (cache_after.hits - cache_before.hits) : 0ULL;
    out_stats.expert_cache_misses     = (cache_after.misses >= cache_before.misses) ? (cache_after.misses - cache_before.misses) : 0ULL;
    const uint64_t b0                 = io_stats_bytes_read(io_before);
    const uint64_t b1                 = io_stats_bytes_read(io_after);
    out_stats.nvme_bytes_read         = (b1 >= b0) ? (b1 - b0) : 0ULL;
    out_stats.kv_seq_len              = current_seq_len_;
    out_stats.lookahead_prefetched    = (total_lookahead_prefetched_ >= la_pref_0) ? (total_lookahead_prefetched_ - la_pref_0) : 0ULL;
    out_stats.lookahead_hits          = (total_lookahead_hits_ >= la_hit_0) ? (total_lookahead_hits_ - la_hit_0) : 0ULL;
    out_stats.experts_pruned_adaptive = (total_experts_pruned_adaptive_ >= pruned_0) ? (total_experts_pruned_adaptive_ - pruned_0) : 0ULL;

    last_stats_ = out_stats;
    return true;
}

} // namespace vortex::deepseek
