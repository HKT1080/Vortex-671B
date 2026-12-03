#pragma once

#include <cstddef>
#include <cstdint>

namespace vortex::moe {

// Thong so kien truc mac dinh cho Qwen3-235B-A22B-Instruct-2507 (ghi de dong tu GGUF metadata)
inline constexpr uint32_t kDefaultNumLayers       = 94;
inline constexpr uint32_t kDefaultHiddenDim       = 4096;
inline constexpr uint32_t kDefaultNumQHeads       = 64;
inline constexpr uint32_t kDefaultNumKvHeads      = 4;
inline constexpr uint32_t kDefaultHeadDim         = 128;
inline constexpr uint32_t kDefaultQDim            = kDefaultNumQHeads * kDefaultHeadDim;    // 8192 (!= HiddenDim)
inline constexpr uint32_t kDefaultKvDim           = kDefaultNumKvHeads * kDefaultHeadDim;   // 512
inline constexpr uint32_t kDefaultGqaRatio        = kDefaultNumQHeads / kDefaultNumKvHeads; // 16
inline constexpr uint32_t kDefaultNumExperts      = 128;
inline constexpr uint32_t kDefaultTopKExperts     = 8;
inline constexpr uint32_t kDefaultMoeInterDim     = 1536;
inline constexpr uint32_t kDefaultVocabSize       = 151936;

// Rang buoc phan cung: RTX 4050 6GB + 16GB DDR5 + NVMe Direct I/O (FILE_FLAG_NO_BUFFERING)
inline constexpr uint64_t kSectorBytes            = 4096ULL;
inline constexpr uint64_t kTensorAlignBytes       = 256ULL;
inline constexpr uint64_t kVramHardCeilingBytes   = 5000ULL * 1024ULL * 1024ULL; // 5000 MiB (chua ~1.14 GiB cho WDDM)
inline constexpr uint64_t kVramAttnCapBytes       = 3700ULL * 1024ULL * 1024ULL; // Tran cho Attention neu khong bat Draft
inline constexpr uint64_t kVramDraftReserveBytes  = 1150ULL * 1024ULL * 1024ULL; // Du tru cho Qwen3-1.7B-Q4_K_M o Chang 6
inline constexpr uint64_t kVramExpertRingBytes    =   96ULL * 1024ULL * 1024ULL; // 8 x 12 MiB hoac 6 x 16 MiB
inline constexpr uint64_t kRamBounceRingBytes     =  256ULL * 1024ULL * 1024ULL; // 16 x 16 MiB Pinned NVMe Bounce
inline constexpr uint64_t kRamPinnedCacheBytes    = 4096ULL * 1024ULL * 1024ULL; // 4.0 GiB Tier-1A Pinned Cache
inline constexpr uint64_t kRamOsFreeReserveBytes  = 3072ULL * 1024ULL * 1024ULL; // Giu it nhat 3.0 GiB RAM trong cho Windows
inline constexpr uint32_t kNvmeMaxQueueDepth      = 24; // 8 experts * 3 slices
inline constexpr uint32_t kBulkScanExpertThresh   = 80; // > 80 unique experts -> Bulk Sequential Scan

// Bang ma GGML quant type day du (tuong thich nguoc gguf_quants.cuh, bo sung IQ1_M=29, BF16=30, Q4_0..Q8_1)
enum MoeQuantType : uint8_t {
    kQuantF32     = 0,
    kQuantF16     = 1,
    kQuantQ4_0    = 2,
    kQuantQ4_1    = 3,
    kQuantQ5_0    = 6,
    kQuantQ5_1    = 7,
    kQuantQ8_0    = 8,
    kQuantQ8_1    = 9,
    kQuantQ2_K    = 10,
    kQuantQ3_K    = 11,
    kQuantQ4_K    = 12,
    kQuantQ5_K    = 13,
    kQuantQ6_K    = 14,
    kQuantQ8_K    = 15,
    kQuantIQ2_XXS = 16,
    kQuantIQ2_XS  = 17,
    kQuantIQ3_XXS = 18,
    kQuantIQ1_S   = 19,
    kQuantIQ4_NL  = 20,
    kQuantIQ3_S   = 21,
    kQuantIQ2_S   = 22,
    kQuantIQ4_XS  = 23,
    kQuantI8      = 24,
    kQuantI16     = 25,
    kQuantI32     = 26,
    kQuantI64     = 27,
    kQuantF64     = 28,
    kQuantIQ1_M   = 29,
    kQuantBF16    = 30,
    kQuantTQ1_0   = 34,
    kQuantTQ2_0   = 35,
    kQuantMXFP4   = 39,
    kQuantUnknown = 255
};

inline constexpr uint64_t moe_quant_block_elems(uint32_t qtype) noexcept {
    switch (qtype) {
        case kQuantF32:
        case kQuantF16:
        case kQuantBF16:
        case kQuantI8:
        case kQuantI16:
        case kQuantI32:
        case kQuantI64:
        case kQuantF64:     return 1ULL;
        case kQuantQ4_0:
        case kQuantQ4_1:
        case kQuantQ5_0:
        case kQuantQ5_1:
        case kQuantQ8_0:
        case kQuantQ8_1:
        case kQuantIQ4_NL:
        case kQuantMXFP4:   return 32ULL;
        case kQuantQ2_K:
        case kQuantQ3_K:
        case kQuantQ4_K:
        case kQuantQ5_K:
        case kQuantQ6_K:
        case kQuantQ8_K:
        case kQuantIQ2_XXS:
        case kQuantIQ2_XS:
        case kQuantIQ3_XXS:
        case kQuantIQ1_S:
        case kQuantIQ3_S:
        case kQuantIQ2_S:
        case kQuantIQ4_XS:
        case kQuantIQ1_M:
        case kQuantTQ1_0:
        case kQuantTQ2_0:   return 256ULL;
        default:            return 0ULL;
    }
}

inline constexpr uint64_t moe_quant_block_bytes(uint32_t qtype) noexcept {
    switch (qtype) {
        case kQuantF32:     return 4ULL;
        case kQuantF16:     return 2ULL;
        case kQuantBF16:    return 2ULL;
        case kQuantQ4_0:    return 18ULL;
        case kQuantQ4_1:    return 20ULL;
        case kQuantQ5_0:    return 22ULL;
        case kQuantQ5_1:    return 24ULL;
        case kQuantQ8_0:    return 34ULL;
        case kQuantQ8_1:    return 36ULL;
        case kQuantQ2_K:    return 84ULL;
        case kQuantQ3_K:    return 110ULL;
        case kQuantQ4_K:    return 144ULL;
        case kQuantQ5_K:    return 176ULL;
        case kQuantQ6_K:    return 210ULL;
        case kQuantQ8_K:    return 292ULL;
        case kQuantIQ2_XXS: return 66ULL;
        case kQuantIQ2_XS:  return 74ULL;
        case kQuantIQ3_XXS: return 98ULL;
        case kQuantIQ1_S:   return 50ULL;
        case kQuantIQ4_NL:  return 18ULL;
        case kQuantIQ3_S:   return 110ULL;
        case kQuantIQ2_S:   return 82ULL;
        case kQuantIQ4_XS:  return 136ULL;
        case kQuantI8:      return 1ULL;
        case kQuantI16:     return 2ULL;
        case kQuantI32:     return 4ULL;
        case kQuantI64:     return 8ULL;
        case kQuantF64:     return 8ULL;
        case kQuantIQ1_M:   return 56ULL;
        case kQuantTQ1_0:   return 54ULL;
        case kQuantTQ2_0:   return 66ULL;
        case kQuantMXFP4:   return 17ULL;
        default:            return 0ULL;
    }
}

inline constexpr uint64_t moe_quant_row_bytes(uint32_t qtype, uint64_t cols) noexcept {
    const uint64_t be = moe_quant_block_elems(qtype);
    const uint64_t bb = moe_quant_block_bytes(qtype);
    if (be == 0ULL || bb == 0ULL || cols == 0ULL || (cols % be) != 0ULL) {
        return 0ULL;
    }
    return (cols / be) * bb;
}

inline constexpr uint64_t moe_quant_tensor_bytes(
    uint32_t qtype,
    uint64_t ne0,
    uint64_t ne1 = 1ULL,
    uint64_t ne2 = 1ULL,
    uint64_t ne3 = 1ULL
) noexcept {
    const uint64_t rb = moe_quant_row_bytes(qtype, ne0);
    if (rb == 0ULL || ne1 == 0ULL || ne2 == 0ULL || ne3 == 0ULL) {
        return 0ULL;
    }
    return rb * ne1 * ne2 * ne3;
}

inline constexpr const char* moe_quant_type_name(uint32_t qtype) noexcept {
    switch (qtype) {
        case kQuantF32:     return "F32";
        case kQuantF16:     return "F16";
        case kQuantBF16:    return "BF16";
        case kQuantQ4_0:    return "Q4_0";
        case kQuantQ4_1:    return "Q4_1";
        case kQuantQ5_0:    return "Q5_0";
        case kQuantQ5_1:    return "Q5_1";
        case kQuantQ8_0:    return "Q8_0";
        case kQuantQ8_1:    return "Q8_1";
        case kQuantQ2_K:    return "Q2_K";
        case kQuantQ3_K:    return "Q3_K";
        case kQuantQ4_K:    return "Q4_K";
        case kQuantQ5_K:    return "Q5_K";
        case kQuantQ6_K:    return "Q6_K";
        case kQuantQ8_K:    return "Q8_K";
        case kQuantIQ2_XXS: return "IQ2_XXS";
        case kQuantIQ2_XS:  return "IQ2_XS";
        case kQuantIQ3_XXS: return "IQ3_XXS";
        case kQuantIQ1_S:   return "IQ1_S";
        case kQuantIQ4_NL:  return "IQ4_NL";
        case kQuantIQ3_S:   return "IQ3_S";
        case kQuantIQ2_S:   return "IQ2_S";
        case kQuantIQ4_XS:  return "IQ4_XS";
        case kQuantIQ1_M:   return "IQ1_M";
        case kQuantTQ1_0:   return "TQ1_0";
        case kQuantTQ2_0:   return "TQ2_0";
        case kQuantMXFP4:   return "MXFP4";
        default:            return "UNSUPPORTED";
    }
}

inline constexpr uint64_t align_up_u64(uint64_t val, uint64_t alignment) noexcept {
    return (alignment == 0ULL) ? val : ((val + alignment - 1ULL) / alignment) * alignment;
}

struct Qwen3MoeConfig {
    uint32_t num_layers           = kDefaultNumLayers;
    uint32_t hidden_dim           = kDefaultHiddenDim;
    uint32_t num_q_heads          = kDefaultNumQHeads;
    uint32_t num_kv_heads         = kDefaultNumKvHeads;
    uint32_t head_dim             = kDefaultHeadDim;
    uint32_t num_experts          = kDefaultNumExperts;
    uint32_t top_k_experts        = kDefaultTopKExperts;
    uint32_t moe_inter_dim        = kDefaultMoeInterDim;
    uint32_t vocab_size           = kDefaultVocabSize;
    uint32_t model_context_length = 262144;
    uint32_t runtime_max_seq_len  = 4096;
    float    rms_eps              = 1e-6f;
    float    rope_theta           = 5000000.0f; // Qwen3-235B-A22B-Instruct-2507 (ghi de tu GGUF)
    bool     norm_topk_prob       = true;
    int32_t  bos_token_id         = -1;
    int32_t  eos_token_id         = 151645;     // <|im_end|>
    int32_t  pad_token_id         = 151643;     // <|endoftext|>

    constexpr uint32_t q_dim() const noexcept { return num_q_heads * head_dim; }
    constexpr uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    constexpr uint32_t gqa_ratio() const noexcept {
        return (num_kv_heads > 0U) ? (num_q_heads / num_kv_heads) : 0U;
    }
};

// Vi tri vat ly cua 1 tensor trong tap hop file split .gguf
struct GgufTensorSpan {
    uint16_t shard_id           = 0;
    uint8_t  quant_type         = kQuantUnknown;
    uint8_t  n_dims             = 0;
    uint64_t ne[4]              = {0, 0, 0, 0}; // Thu tu GGML: ne[0] la chieu trong cung (cols)
    uint64_t data_offset        = 0;            // Offset tuyet doi trong shard_id
    uint64_t total_bytes        = 0;            // Kich thuoc byte thuc te cua ca tensor
    uint32_t expert_slice_bytes = 0;            // != 0 voi tensor 3D (*_exps.weight): byte cua 1 expert

    constexpr bool is_valid() const noexcept {
        return quant_type != kQuantUnknown && total_bytes > 0ULL && n_dims > 0U;
    }
};

// Lenh doc da can chinh sector 4096 B cho Win32 FILE_FLAG_NO_BUFFERING
struct AlignedReadOp {
    uint16_t shard_id           = 0;
    uint32_t head_pad           = 0; // Offset du lieu that ben trong bounce buffer (0..4095)
    uint32_t payload_bytes      = 0; // So byte du lieu that
    uint32_t aligned_read_bytes = 0; // Boi so 4096 B truyen cho ReadFile()
    uint64_t aligned_offset     = 0; // Boi so 4096 B truyen cho OVERLAPPED

    static constexpr AlignedReadOp make_range(
        uint16_t shard_id_in,
        uint64_t exact_offset,
        uint32_t exact_bytes
    ) noexcept {
        const uint64_t aligned_off = exact_offset & ~(kSectorBytes - 1ULL);
        const uint32_t pad         = static_cast<uint32_t>(exact_offset - aligned_off);
        const uint32_t aligned_len = static_cast<uint32_t>(
            (static_cast<uint64_t>(pad) + static_cast<uint64_t>(exact_bytes) + (kSectorBytes - 1ULL))
            & ~(kSectorBytes - 1ULL)
        );
        return AlignedReadOp{shard_id_in, pad, exact_bytes, aligned_len, aligned_off};
    }

    static constexpr AlignedReadOp make_expert_slice(
        const GgufTensorSpan& span,
        uint32_t              expert_id
    ) noexcept {
        const uint64_t exact_off =
            span.data_offset + static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(span.expert_slice_bytes);
        return make_range(span.shard_id, exact_off, span.expert_slice_bytes);
    }
};

// Toan bo 12 tensor cua 1 layer Qwen3-MoE tren dia
struct MoeLayerDiskDesc {
    GgufTensorSpan attn_norm;
    GgufTensorSpan attn_q_norm;
    GgufTensorSpan attn_k_norm;
    GgufTensorSpan attn_q;
    GgufTensorSpan attn_k;
    GgufTensorSpan attn_v;
    GgufTensorSpan attn_o;
    GgufTensorSpan ffn_norm;
    GgufTensorSpan ffn_gate_inp;   // Router [hidden_dim, num_experts]
    GgufTensorSpan ffn_gate_exps;  // 3D [hidden_dim, moe_inter_dim, num_experts]
    GgufTensorSpan ffn_up_exps;    // 3D [hidden_dim, moe_inter_dim, num_experts]
    GgufTensorSpan ffn_down_exps;  // 3D [moe_inter_dim, hidden_dim, num_experts]

    constexpr bool is_complete() const noexcept {
        return attn_norm.is_valid()
            && attn_q_norm.is_valid()
            && attn_k_norm.is_valid()
            && attn_q.is_valid()
            && attn_k.is_valid()
            && attn_v.is_valid()
            && attn_o.is_valid()
            && ffn_norm.is_valid()
            && ffn_gate_inp.is_valid()
            && ffn_gate_exps.is_valid()
            && ffn_up_exps.is_valid()
            && ffn_down_exps.is_valid()
            && ffn_gate_exps.expert_slice_bytes > 0U
            && ffn_up_exps.expert_slice_bytes > 0U
            && ffn_down_exps.expert_slice_bytes > 0U;
    }

    constexpr uint32_t single_expert_packed_bytes() const noexcept {
        return static_cast<uint32_t>(
            align_up_u64(ffn_gate_exps.expert_slice_bytes, kTensorAlignBytes) +
            align_up_u64(ffn_up_exps.expert_slice_bytes,   kTensorAlignBytes) +
            align_up_u64(ffn_down_exps.expert_slice_bytes, kTensorAlignBytes)
        );
    }

    constexpr uint32_t single_expert_bounce_bytes() const noexcept {
        // Moi slice tren bounce slot can them toi da 2 sector (8 KiB) cho head_pad & tail alignment
        const uint64_t g = align_up_u64(static_cast<uint64_t>(ffn_gate_exps.expert_slice_bytes) + 2ULL * kSectorBytes, kSectorBytes);
        const uint64_t u = align_up_u64(static_cast<uint64_t>(ffn_up_exps.expert_slice_bytes)   + 2ULL * kSectorBytes, kSectorBytes);
        const uint64_t d = align_up_u64(static_cast<uint64_t>(ffn_down_exps.expert_slice_bytes) + 2ULL * kSectorBytes, kSectorBytes);
        return static_cast<uint32_t>(g + u + d);
    }

    constexpr uint64_t attention_total_bytes() const noexcept {
        return attn_q.total_bytes + attn_k.total_bytes + attn_v.total_bytes + attn_o.total_bytes;
    }

    constexpr uint64_t router_and_norms_bytes() const noexcept {
        return attn_norm.total_bytes + attn_q_norm.total_bytes + attn_k_norm.total_bytes
             + ffn_norm.total_bytes  + ffn_gate_inp.total_bytes;
    }

    constexpr uint64_t all_experts_total_bytes() const noexcept {
        return ffn_gate_exps.total_bytes + ffn_up_exps.total_bytes + ffn_down_exps.total_bytes;
    }
};

enum class ResidencyTier : uint8_t {
    kDiskNvme     = 0,
    kRamPageable  = 1,
    kRamPinned    = 2,
    kVramResident = 3
};

// Ke hoach phan bo bo nho dong tinh luc khoi dong (Chang 2)
// Uu tien dat LM Head tren Pinned RAM de giu du tru VRAM cho Qwen3-1.7B Draft (Chang 6),
// dong thoi co gian Pageable Expert Cache theo GlobalMemoryStatusEx().
struct MemoryTierPlan {
    uint32_t vram_attn_layers        = 0;     // So layer Attention ghim tren VRAM (<= num_layers)
    bool     lm_head_in_vram         = false; // Mac dinh false -> dat tren Pinned RAM stream cuoi layer 93
    bool     reserve_draft_vram      = true;  // True -> chura ~1150 MiB cho Qwen3-1.7B-Q4_K_M
    uint32_t vram_ring_slots         = 8;     // So khe trong ExpertVramRing
    uint32_t vram_ring_slot_bytes    = 0;     // >= max single_expert_packed_bytes()
    uint32_t vram_hot_expert_slots   = 0;     // Tier-0.5 neu con du VRAM sau khi tru Draft & Attn
    uint32_t ram_pinned_exp_slots    = 0;     // Tier-1A Pinned Cache
    uint32_t ram_page_exp_slots      = 0;     // Tier-1B Pageable Cache (co gian dong theo RAM trong)
    uint64_t ram_page_budget_bytes   = 0;     // Ngan sach thuc te cua Tier-1B sau GlobalMemoryStatusEx
    uint64_t est_vram_used_bytes     = 0;
    uint64_t est_ram_used_bytes      = 0;
};

struct ExpertKey {
    uint16_t layer_idx = 0;
    uint16_t expert_id = 0;

    constexpr bool operator==(const ExpertKey& rhs) const noexcept {
        return layer_idx == rhs.layer_idx && expert_id == rhs.expert_id;
    }

    constexpr uint32_t linear_id(uint32_t num_experts = kDefaultNumExperts) const noexcept {
        return static_cast<uint32_t>(layer_idx) * num_experts + static_cast<uint32_t>(expert_id);
    }
};

// Layout con tro 3 slice ben trong 1 bounce slot sau khi doc xong tu NVMe (khong copy CPU)
struct ExpertBounceLayout {
    uint32_t off_gate   = 0;
    uint32_t bytes_gate = 0;
    uint32_t off_up     = 0;
    uint32_t bytes_up   = 0;
    uint32_t off_down   = 0;
    uint32_t bytes_down = 0;
};

struct MoeIoStats {
    uint64_t total_experts_read  = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t total_disk_bytes    = 0; // Bao gom ca sector over-read (~0.3%)
    uint64_t total_sub_ios       = 0;
};

// Giao dien doc NVMe bat dong bo qua Win32 IOCP cho kien truc MoE
class IMoeNvmeStreamer {
public:
    virtual ~IMoeNvmeStreamer() = default;

    // Phat lenh doc bat dong bo 3 slice (gate, up, down) cua 1 expert vao pinned_bounce_dst (4096 B aligned)
    // Tra ve request_id (>0) neu submit thanh cong, 0 neu hang doi day hoac loi
    virtual uint64_t submit_expert_async(
        ExpertKey           key,
        void*               pinned_bounce_dst,
        size_t              bounce_slot_bytes,
        ExpertBounceLayout& out_layout
    ) = 0;

    // Thu hoi 1 expert da hoan tat du ca 3 slice qua IOCP (timeout_ms = 0 de poll non-blocking)
    virtual bool poll_completed(
        uint64_t&  out_request_id,
        ExpertKey& out_key,
        uint32_t   timeout_ms
    ) = 0;

    // Doc dong bo 1 vung bat ky trong 1 tensor (nap Attention/Router luc khoi dong, token_embd, Bulk Scan)
    virtual bool read_span_sync(
        const GgufTensorSpan& span,
        uint64_t              rel_offset,
        size_t                bytes,
        void*                 dst
    ) = 0;

    virtual uint32_t   pending_experts() const noexcept = 0;
    virtual MoeIoStats get_stats() const noexcept = 0;
    virtual void       reset_stats() noexcept = 0;
};

} // namespace vortex::moe
