#pragma once

#include "deepseek_v3_contracts.hpp"
#include "io/deepseek_gguf_loader.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace vortex::deepseek {

// Bo doc NVMe bat dong bo qua Win32 IOCP (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
// danh rieng cho DeepSeek-V3-0324 (4 shards ~158 GB, 58 lop MoE x 256 experts).
class DeepSeekNvmeStreamer final : public vortex::moe::IMoeNvmeStreamer {
public:
    static constexpr uint32_t kMaxInFlightExperts = kDsNvmeMaxQueueDepth;        // 32 experts (96 sub-IOs)
    static constexpr size_t   kSyncScratchBytes   = 4ULL * 1024ULL * 1024ULL;    // 4 MiB sector-aligned scratch

    DeepSeekNvmeStreamer();
    ~DeepSeekNvmeStreamer() override;

    DeepSeekNvmeStreamer(const DeepSeekNvmeStreamer&) = delete;
    DeepSeekNvmeStreamer& operator=(const DeepSeekNvmeStreamer&) = delete;
    DeepSeekNvmeStreamer(DeepSeekNvmeStreamer&&) noexcept;
    DeepSeekNvmeStreamer& operator=(DeepSeekNvmeStreamer&&) noexcept;

    // Mo dong thoi toan bo cac manh .gguf voi FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
    // va gan chung vao 1 IOCP duy nhat.
    bool open(const DeepSeekModelIndex& index, std::string& out_error);
    void close() noexcept;
    bool is_open() const noexcept;

    // Phat lenh doc bat dong bo 3 slice (gate, up, down) cua 1 Routed Expert (layer 3..60, id 0..255)
    // vao pinned_bounce_dst (bat buoc can chinh 4096 B). out_layout da cong san head_pad.
    uint64_t submit_expert_async(
        vortex::moe::ExpertKey           key,
        void*                            pinned_bounce_dst,
        size_t                           bounce_slot_bytes,
        vortex::moe::ExpertBounceLayout& out_layout
    ) override;

    // Thu hoi 1 expert da hoan tat ca 3 slice qua IOCP (timeout_ms = 0 de poll non-blocking).
    bool poll_completed(
        uint64_t&               out_request_id,
        vortex::moe::ExpertKey& out_key,
        uint32_t                timeout_ms
    ) override;

    // Doc dong bo vung bat ky (ho tro offset/size le khong chia het 4096 B va tensor hang tram MiB).
    // Su dung OVERLAPPED event co bit thap = 1 de khong day goi tin nhieu vao IOCP.
    bool read_span_sync(
        const vortex::moe::GgufTensorSpan& span,
        uint64_t                           rel_offset,
        size_t                             bytes,
        void*                              dst
    ) override;

    uint32_t                pending_experts() const noexcept override;
    vortex::moe::MoeIoStats get_stats() const noexcept override;
    void                    reset_stats() noexcept override;

    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::deepseek
