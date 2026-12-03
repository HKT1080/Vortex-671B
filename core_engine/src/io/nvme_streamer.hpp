#pragma once

#include "vortex_contracts.h"

#include <Windows.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vortex::io {

class NvmeStreamer final : public INvmeStreamer {
public:
    static constexpr uint32_t kQueueDepth = 16;
    static constexpr size_t   kChunkBytes = 4ULL * 1024ULL * 1024ULL; // 4 MB cố định

    NvmeStreamer();
    ~NvmeStreamer() override;

    NvmeStreamer(const NvmeStreamer&) = delete;
    NvmeStreamer& operator=(const NvmeStreamer&) = delete;
    NvmeStreamer(NvmeStreamer&&) = delete;
    NvmeStreamer& operator=(NvmeStreamer&&) = delete;

    bool open(const std::wstring& file_path, const std::vector<LayerDescriptor>& descriptors);
    void close();

    // Direct NVMe DMA (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, QD=16 x 4MB)
    bool stage_to_pinned(uint32_t layer_idx, void* pinned_dst) override;

    size_t   get_layer_size(uint32_t layer_idx) const override;
    uint32_t get_num_layers() const override;
    uint64_t get_file_size() const override;

private:
    HANDLE                            h_file_;
    uint64_t                          file_size_;
    uint64_t                          sector_size_;
    std::array<HANDLE, kQueueDepth>   events_;
    std::vector<LayerDescriptor>      layers_;
};

} // namespace vortex::io
