#pragma once

#include <cstdint>

namespace vortex::kernels {

// Bo con tro bang tra cuu Lookup Grid IQ-Quants chuan 100% ggml-common.h.
// Tong dung luong ~33.6 KiB, nam tron trong L2 Cache (24 MiB) cua RTX 4050 qua __ldg().
struct IqGridTablePtrs {
    const uint64_t* iq1s_grid;     // [2048] 8 x int8_t {-1, 0, +1} / entry
    const uint64_t* iq2xxs_grid;   // [256]  8 x uint8_t / entry
    const uint64_t* iq2xs_grid;    // [512]  8 x uint8_t / entry
    const uint64_t* iq2s_grid;     // [1024] 8 x uint8_t / entry
    const uint32_t* iq3xxs_grid;   // [256]  4 x uint8_t / entry
    const uint32_t* iq3s_grid;     // [512]  4 x uint8_t / entry
    const uint8_t*  ksigns_iq2xs;  // [128]  8-bit even-parity sign masks
    const uint8_t*  kmask_iq2xs;   // [8]    {1, 2, 4, 8, 16, 32, 64, 128}
    const int8_t*   kvalues_iq4nl; // [16]   {-127, -104, -83, ..., 113}
};

// Tra ve con tro bang tren Host RAM (dung cho CPU Embedding Lookup & kiem chung)
const IqGridTablePtrs& get_iq_grids_host();

// Cap phat 1 lan & tra ve con tro bang tren GPU VRAM (thread-safe, khong can CUDA RDC)
const IqGridTablePtrs& get_iq_grids_device();

// Giai phong bo nho GPU khi dong ung dung (tuy chon)
void release_iq_grids_device();

} // namespace vortex::kernels