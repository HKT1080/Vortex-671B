#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include "io/nvme_streamer.hpp"

#include <algorithm>
#include <iostream>

namespace vortex::io {

NvmeStreamer::NvmeStreamer()
    : h_file_(INVALID_HANDLE_VALUE),
      file_size_(0),
      sector_size_(4096ULL) {
    events_.fill(nullptr);
}

NvmeStreamer::~NvmeStreamer() {
    close();
}

bool NvmeStreamer::open(const std::wstring& file_path, const std::vector<LayerDescriptor>& descriptors) {
    close();

    if (descriptors.empty()) {
        std::cerr << "[NvmeStreamer v2] Error: Empty layer descriptors.\n";
        return false;
    }

    // Truy vấn kích thước Sector vật lý của ổ đĩa (đảm bảo tối thiểu 4096 bytes)
    sector_size_ = 4096ULL;
    if (file_path.size() >= 3 && file_path[1] == L':') {
        std::wstring root_path = file_path.substr(0, 3);
        DWORD sectors_per_cluster = 0, bytes_per_sector = 0, free_clusters = 0, total_clusters = 0;
        if (GetDiskFreeSpaceW(root_path.c_str(), &sectors_per_cluster, &bytes_per_sector, &free_clusters, &total_clusters)) {
            if (bytes_per_sector > sector_size_) {
                sector_size_ = static_cast<uint64_t>(bytes_per_sector);
            }
        }
    }

    h_file_ = CreateFileW(
        file_path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        nullptr
    );

    if (h_file_ == INVALID_HANDLE_VALUE) {
        std::cerr << "[NvmeStreamer v2] CreateFileW failed. Win32 Error: " << GetLastError() << "\n";
        return false;
    }

    LARGE_INTEGER li_size{};
    if (!GetFileSizeEx(h_file_, &li_size) || li_size.QuadPart <= 0) {
        std::cerr << "[NvmeStreamer v2] GetFileSizeEx failed. Win32 Error: " << GetLastError() << "\n";
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(li_size.QuadPart);

    // Kiểm tra căn lề Sector vật lý và chống tràn 64-bit cho toàn bộ layers
    for (size_t i = 0; i < descriptors.size(); ++i) {
        const uint64_t off = descriptors[i].file_offset;
        const uint64_t sz  = static_cast<uint64_t>(descriptors[i].size_bytes);
        if (sz == 0 || sz > kStagingSlotBytes || off > file_size_ || sz > (file_size_ - off)) {
            std::cerr << "[NvmeStreamer v2] Invalid range at layer " << i << "\n";
            close();
            return false;
        }
        if ((off % sector_size_) != 0 || (sz % sector_size_) != 0) {
            std::cerr << "[NvmeStreamer v2] Layer " << i << " is not aligned to sector size " << sector_size_ << "\n";
            close();
            return false;
        }
    }

    // Khởi tạo sẵn 16 Manual-Reset Events dùng lại xuyên suốt 80 layers
    for (uint32_t i = 0; i < kQueueDepth; ++i) {
        events_[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (events_[i] == nullptr) {
            std::cerr << "[NvmeStreamer v2] CreateEventW failed. Win32 Error: " << GetLastError() << "\n";
            close();
            return false;
        }
    }

    layers_ = descriptors;
    return true;
}

void NvmeStreamer::close() {
    for (uint32_t i = 0; i < kQueueDepth; ++i) {
        if (events_[i] != nullptr) {
            CloseHandle(events_[i]);
            events_[i] = nullptr;
        }
    }
    if (h_file_ != INVALID_HANDLE_VALUE) {
        CloseHandle(h_file_);
        h_file_ = INVALID_HANDLE_VALUE;
    }
    file_size_ = 0;
    layers_.clear();
}

bool NvmeStreamer::stage_to_pinned(uint32_t layer_idx, void* pinned_dst) {
    if (h_file_ == INVALID_HANDLE_VALUE || pinned_dst == nullptr || layer_idx >= layers_.size()) {
        return false;
    }

    // Kiểm tra con trỏ đích căn lề Sector vật lý (VirtualAlloc luôn căn lề 64 KB)
    if ((reinterpret_cast<uintptr_t>(pinned_dst) % sector_size_) != 0) {
        std::cerr << "[NvmeStreamer v2] pinned_dst is not sector-aligned.\n";
        return false;
    }

    const uint64_t base_offset = layers_[layer_idx].file_offset;
    const size_t   layer_size  = layers_[layer_idx].size_bytes;
    uint8_t*       dst_bytes   = static_cast<uint8_t*>(pinned_dst);

    std::array<OVERLAPPED, kQueueDepth> ovs{};
    std::array<DWORD, kQueueDepth>      expected_bytes{};
    std::array<bool, kQueueDepth>       active{};
    active.fill(false);

    size_t   next_offset = 0;
    uint32_t in_flight   = 0;

    auto submit_chunk = [&](uint32_t slot) -> bool {
        const size_t   bytes_to_read = std::min(kChunkBytes, layer_size - next_offset);
        const uint64_t file_offset   = base_offset + static_cast<uint64_t>(next_offset);

        ResetEvent(events_[slot]);
        ovs[slot]            = OVERLAPPED{};
        ovs[slot].Offset     = static_cast<DWORD>(file_offset & 0xFFFFFFFFULL);
        ovs[slot].OffsetHigh = static_cast<DWORD>(file_offset >> 32);
        ovs[slot].hEvent     = events_[slot];

        expected_bytes[slot] = static_cast<DWORD>(bytes_to_read);

        const BOOL ok = ReadFile(
            h_file_,
            dst_bytes + next_offset,
            expected_bytes[slot],
            nullptr,
            &ovs[slot]
        );

        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                std::cerr << "[NvmeStreamer v2] ReadFile failed at layer " << layer_idx
                          << " offset " << next_offset << ". Win32 Error: " << err << "\n";
                return false;
            }
        }

        active[slot] = true;
        next_offset += bytes_to_read;
        ++in_flight;
        return true;
    };

    // Bơm đầy cửa sổ trượt ban đầu (tối đa QD = 16 x 4 MB = 64 MB đang bay)
    for (uint32_t slot = 0; slot < kQueueDepth && next_offset < layer_size; ++slot) {
        if (!submit_chunk(slot)) {
            CancelIoEx(h_file_, nullptr);
            return false;
        }
    }

    // Vòng lặp cửa sổ trượt: cứ 1 request 4 MB xong là bơm ngay request kế tiếp
    while (in_flight > 0) {
        HANDLE   wait_handles[kQueueDepth]{};
        uint32_t wait_slots[kQueueDepth]{};
        DWORD    wait_count = 0;

        for (uint32_t slot = 0; slot < kQueueDepth; ++slot) {
            if (active[slot]) {
                wait_handles[wait_count] = events_[slot];
                wait_slots[wait_count]   = slot;
                ++wait_count;
            }
        }

        const DWORD wait_res = WaitForMultipleObjects(wait_count, wait_handles, FALSE, INFINITE);
        if (wait_res < WAIT_OBJECT_0 || wait_res >= WAIT_OBJECT_0 + wait_count) {
            std::cerr << "[NvmeStreamer v2] WaitForMultipleObjects failed. Win32 Error: " << GetLastError() << "\n";
            CancelIoEx(h_file_, nullptr);
            return false;
        }

        const uint32_t done_slot = wait_slots[wait_res - WAIT_OBJECT_0];
        DWORD bytes_transferred  = 0;
        if (!GetOverlappedResult(h_file_, &ovs[done_slot], &bytes_transferred, FALSE) ||
            bytes_transferred != expected_bytes[done_slot]) {
            std::cerr << "[NvmeStreamer v2] GetOverlappedResult failed at layer " << layer_idx
                      << ". Win32 Error: " << GetLastError()
                      << " (got " << bytes_transferred << ", expected " << expected_bytes[done_slot] << ")\n";
            CancelIoEx(h_file_, nullptr);
            return false;
        }

        active[done_slot] = false;
        --in_flight;

        if (next_offset < layer_size) {
            if (!submit_chunk(done_slot)) {
                CancelIoEx(h_file_, nullptr);
                return false;
            }
        }
    }

    return true;
}

size_t NvmeStreamer::get_layer_size(uint32_t layer_idx) const {
    if (layer_idx >= layers_.size()) {
        return 0;
    }
    return layers_[layer_idx].size_bytes;
}

uint32_t NvmeStreamer::get_num_layers() const {
    return static_cast<uint32_t>(layers_.size());
}

uint64_t NvmeStreamer::get_file_size() const {
    return file_size_;
}

} // namespace vortex::io
