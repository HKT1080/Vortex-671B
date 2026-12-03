#pragma once

#include "io/gguf_split_loader.hpp"
#include "vortex_moe_contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace vortex::moe {

class MoeNvmeStreamer final : public IMoeNvmeStreamer {
public:
    static constexpr uint32_t kMaxInFlightExperts = 32U;
    static constexpr size_t   kSyncScratchBytes   = 1024ULL * 1024ULL; // 1 MiB (boi so 4096 B)

    MoeNvmeStreamer();
    ~MoeNvmeStreamer() override;

    MoeNvmeStreamer(const MoeNvmeStreamer&) = delete;
    MoeNvmeStreamer& operator=(const MoeNvmeStreamer&) = delete;
    MoeNvmeStreamer(MoeNvmeStreamer&&) noexcept;
    MoeNvmeStreamer& operator=(MoeNvmeStreamer&&) noexcept;

    // Mo dong thoi toan bo cac manh .gguf voi FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
    // va gan chung vao 1 IOCP duy nhat.
    bool open(const MoeModelIndex& index, std::string& out_error);
    void close() noexcept;
    bool is_open() const noexcept;

    uint64_t submit_expert_async(
        ExpertKey           key,
        void*               pinned_bounce_dst,
        size_t              bounce_slot_bytes,
        ExpertBounceLayout& out_layout
    ) override;

    bool poll_completed(
        uint64_t&  out_request_id,
        ExpertKey& out_key,
        uint32_t   timeout_ms
    ) override;

    bool read_span_sync(
        const GgufTensorSpan& span,
        uint64_t              rel_offset,
        size_t                bytes,
        void*                 dst
    ) override;

    uint32_t   pending_experts() const noexcept override;
    MoeIoStats get_stats() const noexcept override;
    void       reset_stats() noexcept override;

    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex::moe
