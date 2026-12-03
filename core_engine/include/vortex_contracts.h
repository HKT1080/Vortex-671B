#pragma once

#include <cstddef>
#include <cstdint>

namespace vortex {

inline constexpr uint32_t kNumLayers              = 80;
inline constexpr uint64_t kVramBudgetBytes        = 3800ULL * 1024ULL * 1024ULL;
inline constexpr size_t   kStagingSlotBytes       = 320ULL * 1024ULL * 1024ULL; // Du chua layer Q2_K/Q3_K/Q5_K (~300 MiB)
inline constexpr size_t   kSyntheticLayerBytes    = 268ULL * 1024ULL * 1024ULL;
inline constexpr size_t   kTensorAlignmentBytes   = 256ULL;

inline constexpr uint64_t kLayerMagicHead         = 0x5654583730424844ULL;
inline constexpr uint64_t kLayerMagicTail         = 0x565458373042544CULL;
inline constexpr size_t   kLayerMarkerBytes       = 64ULL;

struct alignas(64) LayerMarker {
    uint64_t magic;
    uint64_t layer_id;
    uint64_t layer_bytes;
    uint64_t reserved[5];
};

static_assert(sizeof(LayerMarker) == kLayerMarkerBytes, "LayerMarker must be exactly 64 bytes.");

struct LayerDescriptor {
    uint64_t file_offset;
    size_t   size_bytes;
};

class INvmeStreamer {
public:
    virtual ~INvmeStreamer() = default;

    virtual bool stage_to_pinned(uint32_t layer_idx, void* pinned_dst) = 0;

    virtual size_t   get_layer_size(uint32_t layer_idx) const = 0;
    virtual uint32_t get_num_layers() const = 0;
    virtual uint64_t get_file_size() const = 0;
};

} // namespace vortex
