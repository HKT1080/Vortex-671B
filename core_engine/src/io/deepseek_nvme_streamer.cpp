#include "io/deepseek_nvme_streamer.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <malloc.h>
#include <mutex>
#include <vector>

namespace vortex::deepseek {

namespace {

std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) {
        return std::wstring{};
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8,
        0,
        utf8.data(),
        static_cast<int>(utf8.size()),
        nullptr,
        0
    );
    if (needed <= 0) {
        return std::wstring(utf8.begin(), utf8.end());
    }
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(
        CP_UTF8,
        0,
        utf8.data(),
        static_cast<int>(utf8.size()),
        wide.data(),
        needed
    );
    return wide;
}

std::string format_win32_error(const char* context, DWORD err_code) {
    char* msg_buf = nullptr;
    const DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        err_code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&msg_buf),
        0,
        nullptr
    );
    std::string out = std::string(context) + " (Win32 error " + std::to_string(err_code) + ")";
    if (len > 0 && msg_buf != nullptr) {
        std::string sys_msg(msg_buf, len);
        while (!sys_msg.empty() && (sys_msg.back() == '\r' || sys_msg.back() == '\n' || sys_msg.back() == ' ')) {
            sys_msg.pop_back();
        }
        out += ": " + sys_msg;
    }
    if (msg_buf != nullptr) {
        LocalFree(msg_buf);
    }
    return out;
}

struct SubIoCtx {
    OVERLAPPED                 ov{}; // Bat buoc la thanh vien dau tien de ep kieu tu LPOVERLAPPED
    uint32_t                   slot_idx      = 0U;
    uint8_t                    slice_idx     = 0U;
    vortex::moe::AlignedReadOp op{};
};

static_assert(offsetof(SubIoCtx, ov) == 0, "OVERLAPPED phai nam tai offset 0 cua SubIoCtx");

struct InFlightSlot {
    bool                   in_use              = false;
    bool                   abandoned           = false;
    bool                   had_error           = false;
    uint8_t                remaining_subs      = 0U;
    uint64_t               request_id          = 0ULL;
    vortex::moe::ExpertKey key{};
    uint64_t               total_payload_bytes = 0ULL;
    DWORD                  first_error         = ERROR_SUCCESS;
    std::array<SubIoCtx, 3> subs{};
};

struct CompletedExpert {
    uint64_t               request_id = 0ULL;
    vortex::moe::ExpertKey key{};
};

} // namespace

struct DeepSeekNvmeStreamer::Impl {
    bool                               is_open_         = false;
    HANDLE                             iocp_            = nullptr;
    HANDLE                             sync_event_      = nullptr;
    std::vector<HANDLE>                shard_handles_;
    std::vector<uint64_t>              shard_sizes_;
    std::vector<DeepSeekLayerDiskDesc> layers_;
    uint32_t                           num_experts_     = 0U;

    std::array<InFlightSlot, kMaxInFlightExperts> slots_{};
    std::vector<uint32_t>                         free_slots_;
    std::deque<CompletedExpert>                   ready_queue_;
    uint32_t                                      active_experts_  = 0U;
    uint64_t                                      next_request_id_ = 1ULL;

    void*                                         sync_scratch_    = nullptr;
    std::mutex                                    sync_mutex_;

    vortex::moe::MoeIoStats                       stats_{};
    std::string                                   last_error_;

    Impl() {
        free_slots_.reserve(kMaxInFlightExperts);
        for (uint32_t i = kMaxInFlightExperts; i > 0U; --i) {
            free_slots_.push_back(i - 1U);
        }
    }

    ~Impl() {
        close();
    }

    void close() noexcept {
        if (is_open_) {
            // Huy toan bo lenh I/O dang treo tren tung shard truoc khi giai phong slots_
            for (HANDLE h : shard_handles_) {
                if (h != INVALID_HANDLE_VALUE && h != nullptr) {
                    CancelIoEx(h, nullptr);
                }
            }

            // Thu hoi sach cac goi tin IOCP cua cac sub-IO da huy (tranh dangling OVERLAPPED)
            if (iocp_ != nullptr) {
                uint32_t remaining_sub_ios = 0U;
                for (const auto& slot : slots_) {
                    if (slot.in_use) {
                        remaining_sub_ios += slot.remaining_subs;
                    }
                }
                while (remaining_sub_ios > 0U) {
                    DWORD       bytes_done = 0;
                    ULONG_PTR   comp_key   = 0;
                    LPOVERLAPPED lp_ov     = nullptr;
                    GetQueuedCompletionStatus(iocp_, &bytes_done, &comp_key, &lp_ov, 1000);
                    if (lp_ov == nullptr) {
                        break;
                    }
                    --remaining_sub_ios;
                }
            }
        }

        for (HANDLE h : shard_handles_) {
            if (h != INVALID_HANDLE_VALUE && h != nullptr) {
                CloseHandle(h);
            }
        }
        shard_handles_.clear();
        shard_sizes_.clear();
        layers_.clear();

        if (iocp_ != nullptr) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (sync_event_ != nullptr) {
            CloseHandle(sync_event_);
            sync_event_ = nullptr;
        }
        if (sync_scratch_ != nullptr) {
            _aligned_free(sync_scratch_);
            sync_scratch_ = nullptr;
        }

        for (auto& slot : slots_) {
            slot = InFlightSlot{};
        }
        free_slots_.clear();
        for (uint32_t i = kMaxInFlightExperts; i > 0U; --i) {
            free_slots_.push_back(i - 1U);
        }
        ready_queue_.clear();
        active_experts_ = 0U;
        num_experts_    = 0U;
        is_open_        = false;
    }

    bool open(const DeepSeekModelIndex& index, std::string& out_error) {
        close();
        out_error.clear();
        last_error_.clear();

        if (!index.is_valid()) {
            out_error   = "DeepSeekModelIndex khong hop le.";
            last_error_ = out_error;
            return false;
        }

        iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (iocp_ == nullptr) {
            out_error   = format_win32_error("CreateIoCompletionPort that bai", GetLastError());
            last_error_ = out_error;
            close();
            return false;
        }

        sync_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (sync_event_ == nullptr) {
            out_error   = format_win32_error("CreateEventW that bai", GetLastError());
            last_error_ = out_error;
            close();
            return false;
        }

        sync_scratch_ = _aligned_malloc(kSyncScratchBytes, static_cast<size_t>(vortex::moe::kSectorBytes));
        if (sync_scratch_ == nullptr) {
            out_error   = "Khong the cap phat 4 MiB sector-aligned scratch buffer cho read_span_sync.";
            last_error_ = out_error;
            close();
            return false;
        }

        shard_handles_.reserve(index.shards.size());
        shard_sizes_.reserve(index.shards.size());

        for (const auto& shard : index.shards) {
            const std::wstring wpath = utf8_to_wide(shard.file_path);
            HANDLE h = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
            if (h == INVALID_HANDLE_VALUE) {
                out_error   = format_win32_error("CreateFileW DirectIO that bai", GetLastError())
                            + " [" + shard.file_path + "]";
                last_error_ = out_error;
                close();
                return false;
            }

            if (CreateIoCompletionPort(h, iocp_, static_cast<ULONG_PTR>(shard.shard_id), 0) == nullptr) {
                const DWORD err = GetLastError();
                CloseHandle(h);
                out_error   = format_win32_error("Gan shard vao IOCP that bai", err)
                            + " [" + shard.file_path + "]";
                last_error_ = out_error;
                close();
                return false;
            }

            shard_handles_.push_back(h);
            shard_sizes_.push_back(shard.file_size_bytes);
        }

        layers_      = index.layers;
        num_experts_ = index.config.num_experts;
        stats_       = vortex::moe::MoeIoStats{};
        is_open_     = true;
        return true;
    }

    uint64_t submit_expert_async(
        vortex::moe::ExpertKey           key,
        void*                            pinned_bounce_dst,
        size_t                           bounce_slot_bytes,
        vortex::moe::ExpertBounceLayout& out_layout
    ) {
        out_layout = vortex::moe::ExpertBounceLayout{};

        if (!is_open_) {
            last_error_ = "DeepSeekNvmeStreamer chua duoc mo.";
            return 0ULL;
        }
        if (key.layer_idx >= layers_.size()) {
            last_error_ = "layer_idx vuot pham vi: " + std::to_string(key.layer_idx);
            return 0ULL;
        }
        const DeepSeekLayerDiskDesc& layer = layers_[key.layer_idx];
        if (layer.is_dense) {
            last_error_ = "Khong the submit expert cho Dense layer " + std::to_string(key.layer_idx);
            return 0ULL;
        }
        if (key.expert_id >= num_experts_) {
            last_error_ = "expert_id vuot pham vi: " + std::to_string(key.expert_id);
            return 0ULL;
        }
        if (pinned_bounce_dst == nullptr ||
            (reinterpret_cast<uintptr_t>(pinned_bounce_dst) & (vortex::moe::kSectorBytes - 1ULL)) != 0ULL) {
            last_error_ = "pinned_bounce_dst phai khac nullptr va can chinh boi so 4096 B.";
            return 0ULL;
        }
        if (free_slots_.empty()) {
            last_error_ = "Hang doi IOCP da day (toi da " + std::to_string(kMaxInFlightExperts) + " experts).";
            return 0ULL;
        }

        const vortex::moe::AlignedReadOp ops[3] = {
            vortex::moe::AlignedReadOp::make_expert_slice(layer.ffn_gate_exps, key.expert_id),
            vortex::moe::AlignedReadOp::make_expert_slice(layer.ffn_up_exps,   key.expert_id),
            vortex::moe::AlignedReadOp::make_expert_slice(layer.ffn_down_exps, key.expert_id)
        };

        const uint64_t off0         = 0ULL;
        const uint64_t off1         = off0 + static_cast<uint64_t>(ops[0].aligned_read_bytes);
        const uint64_t off2         = off1 + static_cast<uint64_t>(ops[1].aligned_read_bytes);
        const uint64_t total_needed = off2 + static_cast<uint64_t>(ops[2].aligned_read_bytes);

        if (total_needed > static_cast<uint64_t>(bounce_slot_bytes)) {
            last_error_ = "bounce_slot_bytes qua nho (" + std::to_string(bounce_slot_bytes) +
                          " < " + std::to_string(total_needed) + ").";
            return 0ULL;
        }

        for (int i = 0; i < 3; ++i) {
            if (ops[i].shard_id >= shard_handles_.size()) {
                last_error_ = "shard_id khong hop le trong AlignedReadOp.";
                return 0ULL;
            }
        }

        const uint32_t slot_idx = free_slots_.back();
        free_slots_.pop_back();

        InFlightSlot& slot       = slots_[slot_idx];
        slot.in_use              = true;
        slot.abandoned           = false;
        slot.had_error           = false;
        slot.remaining_subs      = 3U;
        slot.request_id          = next_request_id_++;
        slot.key                 = key;
        slot.total_payload_bytes = static_cast<uint64_t>(ops[0].payload_bytes)
                                 + static_cast<uint64_t>(ops[1].payload_bytes)
                                 + static_cast<uint64_t>(ops[2].payload_bytes);
        slot.first_error         = ERROR_SUCCESS;

        const uint64_t buf_offsets[3] = { off0, off1, off2 };
        auto* base_ptr = static_cast<uint8_t*>(pinned_bounce_dst);

        for (uint8_t i = 0U; i < 3U; ++i) {
            SubIoCtx& sub  = slot.subs[i];
            std::memset(&sub.ov, 0, sizeof(OVERLAPPED));
            sub.ov.Offset     = static_cast<DWORD>(ops[i].aligned_offset & 0xFFFFFFFFULL);
            sub.ov.OffsetHigh = static_cast<DWORD>((ops[i].aligned_offset >> 32ULL) & 0xFFFFFFFFULL);
            sub.slot_idx      = slot_idx;
            sub.slice_idx     = i;
            sub.op            = ops[i];

            HANDLE h = shard_handles_[ops[i].shard_id];
            const BOOL ok = ReadFile(
                h,
                base_ptr + buf_offsets[i],
                static_cast<DWORD>(ops[i].aligned_read_bytes),
                nullptr,
                &sub.ov
            );
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    last_error_ = format_win32_error("ReadFile async slice that bai", err);
                    if (i == 0U) {
                        // Chua co sub-IO nao duoc day vao kernel -> tra slot ngay lap tuc
                        slot.in_use         = false;
                        slot.remaining_subs = 0U;
                        free_slots_.push_back(slot_idx);
                    } else {
                        // Da co i sub-IO dang trong kernel -> huy chung va de poll_completed thu hoi an toan
                        slot.abandoned      = true;
                        slot.had_error      = true;
                        slot.first_error    = err;
                        slot.remaining_subs = i;
                        for (uint8_t j = 0U; j < i; ++j) {
                            CancelIoEx(shard_handles_[ops[j].shard_id], &slot.subs[j].ov);
                        }
                    }
                    return 0ULL;
                }
            }
        }

        ++active_experts_;

        out_layout.off_gate   = static_cast<uint32_t>(off0) + ops[0].head_pad;
        out_layout.bytes_gate = ops[0].payload_bytes;
        out_layout.off_up     = static_cast<uint32_t>(off1) + ops[1].head_pad;
        out_layout.bytes_up   = ops[1].payload_bytes;
        out_layout.off_down   = static_cast<uint32_t>(off2) + ops[2].head_pad;
        out_layout.bytes_down = ops[2].payload_bytes;

        return slot.request_id;
    }

    bool poll_completed(
        uint64_t&               out_request_id,
        vortex::moe::ExpertKey& out_key,
        uint32_t                timeout_ms
    ) {
        if (!ready_queue_.empty()) {
            const CompletedExpert item = ready_queue_.front();
            ready_queue_.pop_front();
            out_request_id = item.request_id;
            out_key        = item.key;
            return true;
        }

        if (!is_open_ || iocp_ == nullptr) {
            return false;
        }

        const ULONGLONG start_tick = GetTickCount64();

        for (;;) {
            DWORD wait_ms = 0U;
            if (timeout_ms == INFINITE) {
                wait_ms = INFINITE;
            } else if (timeout_ms > 0U) {
                const ULONGLONG elapsed = GetTickCount64() - start_tick;
                if (elapsed >= static_cast<ULONGLONG>(timeout_ms)) {
                    wait_ms = 0U;
                } else {
                    wait_ms = static_cast<DWORD>(static_cast<ULONGLONG>(timeout_ms) - elapsed);
                }
            }

            DWORD        bytes_done = 0U;
            ULONG_PTR    comp_key   = 0U;
            LPOVERLAPPED lp_ov      = nullptr;
            const BOOL   ok         = GetQueuedCompletionStatus(iocp_, &bytes_done, &comp_key, &lp_ov, wait_ms);

            if (lp_ov == nullptr) {
                const DWORD err = GetLastError();
                if (err != WAIT_TIMEOUT) {
                    last_error_ = format_win32_error("GetQueuedCompletionStatus that bai", err);
                }
                return false;
            }

            auto*         sub  = reinterpret_cast<SubIoCtx*>(lp_ov);
            InFlightSlot& slot = slots_[sub->slot_idx];

            ++stats_.total_sub_ios;
            stats_.total_disk_bytes += static_cast<uint64_t>(bytes_done);

            if (!ok) {
                if (!slot.had_error) {
                    slot.had_error   = true;
                    slot.first_error = GetLastError();
                }
            } else {
                const uint64_t min_required =
                    static_cast<uint64_t>(sub->op.head_pad) + static_cast<uint64_t>(sub->op.payload_bytes);
                if (static_cast<uint64_t>(bytes_done) < min_required) {
                    if (!slot.had_error) {
                        slot.had_error   = true;
                        slot.first_error = ERROR_HANDLE_EOF;
                    }
                }
            }

            if (slot.remaining_subs > 0U) {
                --slot.remaining_subs;
            }

            if (slot.remaining_subs == 0U) {
                const bool                   was_abandoned = slot.abandoned;
                const bool                   had_error     = slot.had_error;
                const DWORD                  err_code      = slot.first_error;
                const uint64_t               req_id        = slot.request_id;
                const vortex::moe::ExpertKey key           = slot.key;
                const uint64_t               payload_b     = slot.total_payload_bytes;

                slot.in_use    = false;
                slot.abandoned = false;
                free_slots_.push_back(sub->slot_idx);

                if (was_abandoned) {
                    // Slot da bi huy trong luc submit -> bo qua va tiep tuc poll
                    if (timeout_ms == 0U) {
                        continue;
                    }
                    continue;
                }

                if (active_experts_ > 0U) {
                    --active_experts_;
                }

                if (had_error) {
                    last_error_ = format_win32_error("Loi hoan tat IOCP cho expert", err_code);
                    return false;
                }

                ++stats_.total_experts_read;
                stats_.total_payload_bytes += payload_b;

                out_request_id = req_id;
                out_key        = key;
                return true;
            }

            // Chua du 3 slice cho expert nay; neu timeout_ms == 0 thi van tiep tuc vet goi tin da san trong IOCP
            if (timeout_ms > 0U && timeout_ms != INFINITE) {
                const ULONGLONG elapsed = GetTickCount64() - start_tick;
                if (elapsed >= static_cast<ULONGLONG>(timeout_ms)) {
                    // Cho phep vet non-blocking them cac goi tin san co trong hang doi o vong sau
                    timeout_ms = 0U;
                }
            }
        }
    }

    bool read_span_sync(
        const vortex::moe::GgufTensorSpan& span,
        uint64_t                           rel_offset,
        size_t                             bytes,
        void*                              dst
    ) {
        if (!is_open_) {
            last_error_ = "DeepSeekNvmeStreamer chua duoc mo.";
            return false;
        }
        if (!span.is_valid() || span.shard_id >= shard_handles_.size()) {
            last_error_ = "GgufTensorSpan khong hop le trong read_span_sync.";
            return false;
        }
        if (bytes == 0ULL) {
            return true;
        }
        if (dst == nullptr) {
            last_error_ = "dst == nullptr trong read_span_sync.";
            return false;
        }
        if (rel_offset > span.total_bytes || static_cast<uint64_t>(bytes) > (span.total_bytes - rel_offset)) {
            last_error_ = "Vung doc vuot qua bien cua tensor trong read_span_sync.";
            return false;
        }

        std::lock_guard<std::mutex> lock(sync_mutex_);

        HANDLE h = shard_handles_[span.shard_id];
        // Dat bit thap cua hEvent = 1 theo chuan Win32 de ngan goi tin completion roi vao IOCP
        HANDLE event_no_iocp = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(sync_event_) | 1ULL);

        auto*       dst_bytes = static_cast<uint8_t*>(dst);
        const auto* scratch   = static_cast<const uint8_t*>(sync_scratch_);

        uint64_t done      = 0ULL;
        uint64_t remaining = static_cast<uint64_t>(bytes);

        while (remaining > 0ULL) {
            const uint64_t exact_off   = span.data_offset + rel_offset + done;
            const uint64_t aligned_off = exact_off & ~(vortex::moe::kSectorBytes - 1ULL);
            const size_t   head_pad    = static_cast<size_t>(exact_off - aligned_off);
            const size_t   max_chunk   = kSyncScratchBytes - head_pad;
            const size_t   chunk_bytes = static_cast<size_t>(std::min<uint64_t>(remaining, static_cast<uint64_t>(max_chunk)));
            const uint64_t aligned_len = vortex::moe::align_up_u64(
                static_cast<uint64_t>(head_pad) + static_cast<uint64_t>(chunk_bytes),
                vortex::moe::kSectorBytes
            );

            ResetEvent(sync_event_);

            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>((aligned_off >> 32ULL) & 0xFFFFFFFFULL);
            ov.hEvent     = event_no_iocp;

            DWORD transferred = 0U;
            BOOL  ok = ReadFile(
                h,
                sync_scratch_,
                static_cast<DWORD>(aligned_len),
                &transferred,
                &ov
            );
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    last_error_ = format_win32_error("ReadFile sync that bai", err);
                    return false;
                }
                if (!GetOverlappedResult(h, &ov, &transferred, TRUE)) {
                    last_error_ = format_win32_error("GetOverlappedResult sync that bai", GetLastError());
                    return false;
                }
            }

            if (static_cast<uint64_t>(transferred) < static_cast<uint64_t>(head_pad) + static_cast<uint64_t>(chunk_bytes)) {
                last_error_ = "read_span_sync nhan thieu du lieu truoc EOF.";
                return false;
            }

            std::memcpy(dst_bytes + done, scratch + head_pad, chunk_bytes);
            done      += static_cast<uint64_t>(chunk_bytes);
            remaining -= static_cast<uint64_t>(chunk_bytes);
        }

        return true;
    }
};

DeepSeekNvmeStreamer::DeepSeekNvmeStreamer()
    : impl_(std::make_unique<Impl>()) {}

DeepSeekNvmeStreamer::~DeepSeekNvmeStreamer() = default;

DeepSeekNvmeStreamer::DeepSeekNvmeStreamer(DeepSeekNvmeStreamer&&) noexcept = default;
DeepSeekNvmeStreamer& DeepSeekNvmeStreamer::operator=(DeepSeekNvmeStreamer&&) noexcept = default;

bool DeepSeekNvmeStreamer::open(const DeepSeekModelIndex& index, std::string& out_error) {
    return impl_->open(index, out_error);
}

void DeepSeekNvmeStreamer::close() noexcept {
    if (impl_) {
        impl_->close();
    }
}

bool DeepSeekNvmeStreamer::is_open() const noexcept {
    return impl_ && impl_->is_open_;
}

uint64_t DeepSeekNvmeStreamer::submit_expert_async(
    vortex::moe::ExpertKey           key,
    void*                            pinned_bounce_dst,
    size_t                           bounce_slot_bytes,
    vortex::moe::ExpertBounceLayout& out_layout
) {
    return impl_->submit_expert_async(key, pinned_bounce_dst, bounce_slot_bytes, out_layout);
}

bool DeepSeekNvmeStreamer::poll_completed(
    uint64_t&               out_request_id,
    vortex::moe::ExpertKey& out_key,
    uint32_t                timeout_ms
) {
    return impl_->poll_completed(out_request_id, out_key, timeout_ms);
}

bool DeepSeekNvmeStreamer::read_span_sync(
    const vortex::moe::GgufTensorSpan& span,
    uint64_t                           rel_offset,
    size_t                             bytes,
    void*                              dst
) {
    return impl_->read_span_sync(span, rel_offset, bytes, dst);
}

uint32_t DeepSeekNvmeStreamer::pending_experts() const noexcept {
    return impl_ ? impl_->active_experts_ : 0U;
}

vortex::moe::MoeIoStats DeepSeekNvmeStreamer::get_stats() const noexcept {
    return impl_ ? impl_->stats_ : vortex::moe::MoeIoStats{};
}

void DeepSeekNvmeStreamer::reset_stats() noexcept {
    if (impl_) {
        impl_->stats_ = vortex::moe::MoeIoStats{};
    }
}

std::string DeepSeekNvmeStreamer::last_error() const {
    return impl_ ? impl_->last_error_ : std::string{};
}

} // namespace vortex::deepseek
