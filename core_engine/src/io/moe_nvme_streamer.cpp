#include "io/moe_nvme_streamer.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <sstream>
#include <vector>

namespace vortex::moe {

namespace {

std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0
    );
    if (needed <= 0) return {};
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), needed
    );
    return wide;
}

std::string format_win32_error(const char* prefix, DWORD err_code) {
    std::ostringstream oss;
    oss << prefix << " (Win32 error=" << err_code << ")";
    return oss.str();
}

// Sub-IO context: OVERLAPPED dat o dau struct de ep kieu truc tiep tu LPOVERLAPPED cua IOCP
struct SubIoContext {
    OVERLAPPED overlapped;
    uint32_t   slot_idx;
    uint32_t   min_valid_bytes; // head_pad + payload_bytes (ho tro manh ket thuc le sector)
    uint8_t    slice_idx;       // 0=gate, 1=up, 2=down
};

struct ExpertInFlightSlot {
    std::array<SubIoContext, 3> sub_ios{};
    uint64_t                    request_id       = 0ULL;
    ExpertKey                   key{};
    uint64_t                    payload_bytes    = 0ULL;
    uint64_t                    disk_bytes       = 0ULL;
    std::atomic<int32_t>        remaining_slices{0};
    std::atomic<bool>           has_error{false};
    DWORD                       first_error_code = ERROR_SUCCESS;
    bool                        in_use           = false;
};

} // namespace

struct MoeNvmeStreamer::Impl {
    std::vector<HANDLE>          shard_handles;
    std::vector<uint64_t>        shard_sizes;
    std::vector<MoeLayerDiskDesc> layers;
    uint32_t                     num_experts = 0U;

    HANDLE                       iocp         = nullptr;
    HANDLE                       sync_event   = nullptr;
    uint8_t*                     sync_scratch = nullptr;
    std::mutex                   sync_mutex;

    std::array<ExpertInFlightSlot, kMaxInFlightExperts> slots{};
    uint32_t                     next_slot_hint  = 0U;
    uint64_t                     next_request_id = 1ULL;
    std::atomic<uint32_t>        pending_count{0U};

    MoeIoStats                   stats{};
    mutable std::mutex           err_mutex;
    std::string                  last_err;
    bool                         opened = false;

    void set_error(const std::string& msg) {
        std::lock_guard<std::mutex> lock(err_mutex);
        last_err = msg;
    }

    int32_t acquire_free_slot() noexcept {
        for (uint32_t i = 0U; i < kMaxInFlightExperts; ++i) {
            const uint32_t idx = (next_slot_hint + i) % kMaxInFlightExperts;
            if (!slots[idx].in_use) {
                next_slot_hint = (idx + 1U) % kMaxInFlightExperts;
                slots[idx].in_use = true;
                return static_cast<int32_t>(idx);
            }
        }
        return -1;
    }

    void close_all() noexcept {
        if (opened) {
            // Huy toan bo IO con dang treo truoc khi giai phong slots & handles
            for (HANDLE h : shard_handles) {
                if (h != INVALID_HANDLE_VALUE) {
                    CancelIoEx(h, nullptr);
                }
            }
            if (iocp != nullptr) {
                while (pending_count.load(std::memory_order_acquire) > 0U) {
                    DWORD       bytes = 0U;
                    ULONG_PTR   ckey  = 0U;
                    LPOVERLAPPED lpov = nullptr;
                    const BOOL ok = GetQueuedCompletionStatus(iocp, &bytes, &ckey, &lpov, 2000U);
                    if (lpov == nullptr) {
                        if (!ok) break;
                        continue;
                    }
                    auto* sub = reinterpret_cast<SubIoContext*>(lpov);
                    ExpertInFlightSlot& slot = slots[sub->slot_idx];
                    if (slot.remaining_slices.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        slot.in_use = false;
                        pending_count.fetch_sub(1U, std::memory_order_acq_rel);
                    }
                }
            }
        }

        if (iocp != nullptr) {
            CloseHandle(iocp);
            iocp = nullptr;
        }
        if (sync_event != nullptr) {
            CloseHandle(sync_event);
            sync_event = nullptr;
        }
        if (sync_scratch != nullptr) {
            VirtualFree(sync_scratch, 0, MEM_RELEASE);
            sync_scratch = nullptr;
        }
        for (HANDLE h : shard_handles) {
            if (h != INVALID_HANDLE_VALUE) {
                CloseHandle(h);
            }
        }
        shard_handles.clear();
        shard_sizes.clear();
        layers.clear();
        for (auto& s : slots) {
            s.in_use = false;
            s.remaining_slices.store(0, std::memory_order_relaxed);
            s.has_error.store(false, std::memory_order_relaxed);
        }
        pending_count.store(0U, std::memory_order_relaxed);
        num_experts = 0U;
        opened      = false;
    }
};

MoeNvmeStreamer::MoeNvmeStreamer()
    : impl_(std::make_unique<Impl>()) {}

MoeNvmeStreamer::~MoeNvmeStreamer() {
    if (impl_) {
        impl_->close_all();
    }
}

MoeNvmeStreamer::MoeNvmeStreamer(MoeNvmeStreamer&&) noexcept = default;
MoeNvmeStreamer& MoeNvmeStreamer::operator=(MoeNvmeStreamer&&) noexcept = default;

bool MoeNvmeStreamer::open(const MoeModelIndex& index, std::string& out_error) {
    out_error.clear();
    impl_->close_all();

    if (!index.is_valid()) {
        out_error = "MoeModelIndex khong hop le hoac chua nap day du.";
        impl_->set_error(out_error);
        return false;
    }

    impl_->iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (impl_->iocp == nullptr) {
        out_error = format_win32_error("CreateIoCompletionPort that bai", GetLastError());
        impl_->set_error(out_error);
        impl_->close_all();
        return false;
    }

    impl_->sync_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (impl_->sync_event == nullptr) {
        out_error = format_win32_error("CreateEventW cho sync_event that bai", GetLastError());
        impl_->set_error(out_error);
        impl_->close_all();
        return false;
    }

    impl_->sync_scratch = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, kSyncScratchBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    );
    if (impl_->sync_scratch == nullptr) {
        out_error = format_win32_error("VirtualAlloc cho sync_scratch that bai", GetLastError());
        impl_->set_error(out_error);
        impl_->close_all();
        return false;
    }

    impl_->shard_handles.reserve(index.shards.size());
    impl_->shard_sizes.reserve(index.shards.size());

    for (const auto& shard : index.shards) {
        const std::wstring wpath = utf8_to_wide(shard.file_path);
        const HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            nullptr
        );
        if (h == INVALID_HANDLE_VALUE) {
            out_error = format_win32_error(
                ("CreateFileW DirectIO that bai cho: " + shard.file_path).c_str(),
                GetLastError()
            );
            impl_->set_error(out_error);
            impl_->close_all();
            return false;
        }

        const HANDLE associated = CreateIoCompletionPort(
            h, impl_->iocp, static_cast<ULONG_PTR>(shard.shard_id), 0
        );
        if (associated == nullptr) {
            CloseHandle(h);
            out_error = format_win32_error(
                ("Gan HANDLE vao IOCP that bai cho manh " + std::to_string(shard.shard_id)).c_str(),
                GetLastError()
            );
            impl_->set_error(out_error);
            impl_->close_all();
            return false;
        }

        impl_->shard_handles.push_back(h);
        impl_->shard_sizes.push_back(shard.file_size_bytes);
    }

    impl_->layers      = index.layers;
    impl_->num_experts = index.config.num_experts;
    impl_->stats       = MoeIoStats{};
    impl_->opened      = true;
    return true;
}

void MoeNvmeStreamer::close() noexcept {
    if (impl_) {
        impl_->close_all();
    }
}

bool MoeNvmeStreamer::is_open() const noexcept {
    return impl_ && impl_->opened;
}

uint64_t MoeNvmeStreamer::submit_expert_async(
    ExpertKey           key,
    void*               pinned_bounce_dst,
    size_t              bounce_slot_bytes,
    ExpertBounceLayout& out_layout
) {
    out_layout = ExpertBounceLayout{};

    if (!impl_->opened || pinned_bounce_dst == nullptr) {
        impl_->set_error("submit_expert_async: streamer chua mo hoac bounce_dst null.");
        return 0ULL;
    }
    if ((reinterpret_cast<uintptr_t>(pinned_bounce_dst) & (kSectorBytes - 1ULL)) != 0ULL) {
        impl_->set_error("submit_expert_async: pinned_bounce_dst khong can chinh 4096 B.");
        return 0ULL;
    }
    if (key.layer_idx >= impl_->layers.size() || key.expert_id >= impl_->num_experts) {
        impl_->set_error("submit_expert_async: layer_idx hoac expert_id vuot pham vi.");
        return 0ULL;
    }

    const MoeLayerDiskDesc& layer = impl_->layers[key.layer_idx];
    const std::array<AlignedReadOp, 3> ops = {
        AlignedReadOp::make_expert_slice(layer.ffn_gate_exps, key.expert_id),
        AlignedReadOp::make_expert_slice(layer.ffn_up_exps,   key.expert_id),
        AlignedReadOp::make_expert_slice(layer.ffn_down_exps, key.expert_id)
    };

    const uint64_t off_buf0 = 0ULL;
    const uint64_t off_buf1 = off_buf0 + static_cast<uint64_t>(ops[0].aligned_read_bytes);
    const uint64_t off_buf2 = off_buf1 + static_cast<uint64_t>(ops[1].aligned_read_bytes);
    const uint64_t total_bounce_needed = off_buf2 + static_cast<uint64_t>(ops[2].aligned_read_bytes);

    if (total_bounce_needed > static_cast<uint64_t>(bounce_slot_bytes)) {
        impl_->set_error("submit_expert_async: bounce_slot_bytes qua nho so voi 3 slice can chinh sector.");
        return 0ULL;
    }

    for (const auto& op : ops) {
        if (op.shard_id >= impl_->shard_handles.size()) {
            impl_->set_error("submit_expert_async: shard_id khong hop le.");
            return 0ULL;
        }
    }

    const int32_t slot_idx = impl_->acquire_free_slot();
    if (slot_idx < 0) {
        return 0ULL; // Hang doi in-flight day, caller can poll_completed() truoc
    }

    ExpertInFlightSlot& slot = impl_->slots[static_cast<size_t>(slot_idx)];
    const uint64_t req_id    = impl_->next_request_id++;
    slot.request_id          = req_id;
    slot.key                 = key;
    slot.payload_bytes       = static_cast<uint64_t>(ops[0].payload_bytes)
                             + static_cast<uint64_t>(ops[1].payload_bytes)
                             + static_cast<uint64_t>(ops[2].payload_bytes);
    slot.disk_bytes          = total_bounce_needed;
    slot.remaining_slices.store(3, std::memory_order_relaxed);
    slot.has_error.store(false, std::memory_order_relaxed);
    slot.first_error_code    = ERROR_SUCCESS;

    out_layout.off_gate   = static_cast<uint32_t>(off_buf0 + ops[0].head_pad);
    out_layout.bytes_gate = ops[0].payload_bytes;
    out_layout.off_up     = static_cast<uint32_t>(off_buf1 + ops[1].head_pad);
    out_layout.bytes_up   = ops[1].payload_bytes;
    out_layout.off_down   = static_cast<uint32_t>(off_buf2 + ops[2].head_pad);
    out_layout.bytes_down = ops[2].payload_bytes;

    const std::array<uint64_t, 3> buf_offsets = {off_buf0, off_buf1, off_buf2};
    auto* dst_base = static_cast<uint8_t*>(pinned_bounce_dst);

    impl_->pending_count.fetch_add(1U, std::memory_order_acq_rel);

    for (uint32_t s = 0U; s < 3U; ++s) {
        SubIoContext& sub = slot.sub_ios[s];
        std::memset(&sub.overlapped, 0, sizeof(OVERLAPPED));
        sub.overlapped.Offset     = static_cast<DWORD>(ops[s].aligned_offset & 0xFFFFFFFFULL);
        sub.overlapped.OffsetHigh = static_cast<DWORD>((ops[s].aligned_offset >> 32) & 0xFFFFFFFFULL);
        sub.slot_idx              = static_cast<uint32_t>(slot_idx);
        sub.min_valid_bytes       = ops[s].head_pad + ops[s].payload_bytes;
        sub.slice_idx             = static_cast<uint8_t>(s);

        const HANDLE h = impl_->shard_handles[ops[s].shard_id];
        const BOOL ok = ReadFile(
            h,
            dst_base + buf_offsets[s],
            ops[s].aligned_read_bytes,
            nullptr,
            &sub.overlapped
        );

        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                slot.has_error.store(true, std::memory_order_release);
                if (slot.first_error_code == ERROR_SUCCESS) {
                    slot.first_error_code = err;
                }
                impl_->set_error(format_win32_error("ReadFile async that bai", err));

                // Giam remaining_slices cho tat ca cac slice chua duoc submit (tu s den 2)
                const int32_t unsubmitted = static_cast<int32_t>(3U - s);
                const int32_t prev = slot.remaining_slices.fetch_sub(unsubmitted, std::memory_order_acq_rel);
                if (prev == unsubmitted) {
                    // Khong co sub-IO nao con dang tren IOCP -> giai phong ngay
                    slot.in_use = false;
                    impl_->pending_count.fetch_sub(1U, std::memory_order_acq_rel);
                    return 0ULL;
                }
                // Cac sub-IO truoc do da vao IOCP; chung se duoc thu hoi trong poll_completed()
                return req_id;
            }
        }
        // Luu y: khi ReadFile tra TRUE ngay lap tuc tren HANDLE gan IOCP (mac dinh),
        // Windows van day goi completion vao IOCP nen remain se duoc tru trong poll_completed().
    }

    return req_id;
}

bool MoeNvmeStreamer::poll_completed(
    uint64_t&  out_request_id,
    ExpertKey& out_key,
    uint32_t   timeout_ms
) {
    out_request_id = 0ULL;
    out_key        = ExpertKey{};

    if (!impl_->opened || impl_->pending_count.load(std::memory_order_acquire) == 0U) {
        return false;
    }

    const bool      infinite_wait = (timeout_ms == INFINITE);
    const ULONGLONG start_tick    = (timeout_ms > 0U && !infinite_wait) ? GetTickCount64() : 0ULL;

    for (;;) {
        DWORD wait_ms = 0U;
        if (infinite_wait) {
            wait_ms = INFINITE;
        } else if (timeout_ms > 0U) {
            const ULONGLONG elapsed = GetTickCount64() - start_tick;
            if (elapsed >= static_cast<ULONGLONG>(timeout_ms)) {
                return false;
            }
            wait_ms = static_cast<DWORD>(static_cast<ULONGLONG>(timeout_ms) - elapsed);
        }

        DWORD        bytes_transferred = 0U;
        ULONG_PTR    completion_key    = 0U;
        LPOVERLAPPED lp_overlapped     = nullptr;

        const BOOL ok = GetQueuedCompletionStatus(
            impl_->iocp,
            &bytes_transferred,
            &completion_key,
            &lp_overlapped,
            wait_ms
        );

        if (lp_overlapped == nullptr) {
            // WAIT_TIMEOUT hoac loi IOCP khong gan voi goi IO nao
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != WAIT_TIMEOUT) {
                    impl_->set_error(format_win32_error("GetQueuedCompletionStatus loi", err));
                }
            }
            return false;
        }

        auto* sub = reinterpret_cast<SubIoContext*>(lp_overlapped);
        ExpertInFlightSlot& slot = impl_->slots[sub->slot_idx];

        if (!ok) {
            const DWORD err = GetLastError();
            slot.has_error.store(true, std::memory_order_release);
            if (slot.first_error_code == ERROR_SUCCESS) {
                slot.first_error_code = err;
            }
            impl_->set_error(format_win32_error("IOCP sub-IO hoan tat voi loi", err));
        } else if (bytes_transferred < sub->min_valid_bytes) {
            slot.has_error.store(true, std::memory_order_release);
            std::ostringstream oss;
            oss << "IOCP sub-IO doc thieu du lieu: nhan " << bytes_transferred
                << " B < toi thieu " << sub->min_valid_bytes << " B";
            impl_->set_error(oss.str());
        }

        // Chi bao hoan tat khi CA 3 SLICE (gate, up, down) da xong
        if (slot.remaining_slices.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const uint64_t req_id        = slot.request_id;
            const ExpertKey completed_key = slot.key;
            const bool     had_error     = slot.has_error.load(std::memory_order_acquire);
            const uint64_t payload_b     = slot.payload_bytes;
            const uint64_t disk_b        = slot.disk_bytes;

            slot.in_use = false;
            impl_->pending_count.fetch_sub(1U, std::memory_order_acq_rel);

            if (had_error) {
                return false;
            }

            impl_->stats.total_experts_read  += 1ULL;
            impl_->stats.total_payload_bytes += payload_b;
            impl_->stats.total_disk_bytes    += disk_b;
            impl_->stats.total_sub_ios       += 3ULL;

            out_request_id = req_id;
            out_key        = completed_key;
            return true;
        }

        // Moi xong 1 trong 3 slice cua expert nay; tiep tuc vong lap de lay goi tiep theo
    }
}

bool MoeNvmeStreamer::read_span_sync(
    const GgufTensorSpan& span,
    uint64_t              rel_offset,
    size_t                bytes,
    void*                 dst
) {
    if (!impl_->opened || !span.is_valid() || dst == nullptr) {
        impl_->set_error("read_span_sync: tham so khong hop le hoac streamer chua mo.");
        return false;
    }
    if (bytes == 0ULL) {
        return true;
    }
    if (span.shard_id >= impl_->shard_handles.size()) {
        impl_->set_error("read_span_sync: shard_id vuot pham vi.");
        return false;
    }
    if (rel_offset > span.total_bytes || static_cast<uint64_t>(bytes) > (span.total_bytes - rel_offset)) {
        impl_->set_error("read_span_sync: pham vi doc vuot qua kich thuoc tensor.");
        return false;
    }

    std::lock_guard<std::mutex> lock(impl_->sync_mutex);

    const HANDLE h = impl_->shard_handles[span.shard_id];
    // Dat bit thap nhat cua hEvent = 1 de ngan Windows day goi completion vao IOCP chung
    const HANDLE bypass_iocp_event = reinterpret_cast<HANDLE>(
        reinterpret_cast<uintptr_t>(impl_->sync_event) | 1ULL
    );

    // Chua 2 sector (8 KiB) trong sync_scratch cho head_pad va tail alignment
    constexpr size_t kMaxChunkBytes = kSyncScratchBytes - (2ULL * static_cast<size_t>(kSectorBytes));

    uint64_t cur_abs_off = span.data_offset + rel_offset;
    auto*    dst_ptr     = static_cast<uint8_t*>(dst);
    size_t   remaining   = bytes;

    while (remaining > 0ULL) {
        const size_t chunk = (remaining < kMaxChunkBytes) ? remaining : kMaxChunkBytes;
        const AlignedReadOp op = AlignedReadOp::make_range(
            span.shard_id, cur_abs_off, static_cast<uint32_t>(chunk)
        );

        ResetEvent(impl_->sync_event);
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(op.aligned_offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((op.aligned_offset >> 32) & 0xFFFFFFFFULL);
        ov.hEvent     = bypass_iocp_event;

        DWORD bytes_read = 0U;
        BOOL ok = ReadFile(
            h,
            impl_->sync_scratch,
            op.aligned_read_bytes,
            &bytes_read,
            &ov
        );
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                impl_->set_error(format_win32_error("read_span_sync ReadFile that bai", err));
                return false;
            }
            if (!GetOverlappedResult(h, &ov, &bytes_read, TRUE)) {
                impl_->set_error(format_win32_error("read_span_sync GetOverlappedResult that bai", GetLastError()));
                return false;
            }
        }

        const uint32_t min_needed = op.head_pad + static_cast<uint32_t>(chunk);
        if (bytes_read < min_needed) {
            impl_->set_error("read_span_sync: doc thieu so byte ky vong.");
            return false;
        }

        std::memcpy(dst_ptr, impl_->sync_scratch + op.head_pad, chunk);
        dst_ptr     += chunk;
        cur_abs_off += static_cast<uint64_t>(chunk);
        remaining   -= chunk;
    }

    return true;
}

uint32_t MoeNvmeStreamer::pending_experts() const noexcept {
    return impl_ ? impl_->pending_count.load(std::memory_order_acquire) : 0U;
}

MoeIoStats MoeNvmeStreamer::get_stats() const noexcept {
    return impl_ ? impl_->stats : MoeIoStats{};
}

void MoeNvmeStreamer::reset_stats() noexcept {
    if (impl_) {
        impl_->stats = MoeIoStats{};
    }
}

std::string MoeNvmeStreamer::last_error() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lock(impl_->err_mutex);
    return impl_->last_err;
}

} // namespace vortex::moe
