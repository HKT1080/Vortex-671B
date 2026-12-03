#include "kernels/gguf_iq_grids.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <mutex>

// Nap dung 1 lan duy nhat header goc ggml-common.h cua llama.cpp trong TU rieng biet
// de lay 100% chinh xac 4,608 hang so Lookup Grid ma khong xung dot struct voi vortex::kernels.
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace vortex::kernels {

namespace {

inline constexpr size_t align_up_256(size_t bytes) {
    return (bytes + 255ULL) & ~255ULL;
}

std::mutex      g_iq_dev_mtx;
void*           g_iq_dev_raw = nullptr;
IqGridTablePtrs g_iq_dev_ptrs{};

} // namespace

const IqGridTablePtrs& get_iq_grids_host() {
    static const IqGridTablePtrs kHostPtrs{
        iq1s_grid,
        iq2xxs_grid,
        iq2xs_grid,
        iq2s_grid,
        iq3xxs_grid,
        iq3s_grid,
        ksigns_iq2xs,
        kmask_iq2xs,
        kvalues_iq4nl
    };
    return kHostPtrs;
}

const IqGridTablePtrs& get_iq_grids_device() {
    std::lock_guard<std::mutex> lock(g_iq_dev_mtx);
    if (g_iq_dev_raw != nullptr) {
        return g_iq_dev_ptrs;
    }

    const size_t sz_iq1s   = align_up_256(sizeof(iq1s_grid));
    const size_t sz_iq2xxs = align_up_256(sizeof(iq2xxs_grid));
    const size_t sz_iq2xs  = align_up_256(sizeof(iq2xs_grid));
    const size_t sz_iq2s   = align_up_256(sizeof(iq2s_grid));
    const size_t sz_iq3xxs = align_up_256(sizeof(iq3xxs_grid));
    const size_t sz_iq3s   = align_up_256(sizeof(iq3s_grid));
    const size_t sz_ksigns = align_up_256(sizeof(ksigns_iq2xs));
    const size_t sz_kmask  = align_up_256(sizeof(kmask_iq2xs));
    const size_t sz_iq4nl  = align_up_256(sizeof(kvalues_iq4nl));

    const size_t total_bytes = sz_iq1s + sz_iq2xxs + sz_iq2xs + sz_iq2s
                             + sz_iq3xxs + sz_iq3s + sz_ksigns + sz_kmask + sz_iq4nl;

    if (cudaMalloc(&g_iq_dev_raw, total_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[IqGrids] cudaMalloc (%zu bytes) that bai!\n", total_bytes);
        g_iq_dev_raw = nullptr;
        return g_iq_dev_ptrs;
    }

    auto* base = static_cast<uint8_t*>(g_iq_dev_raw);
    auto upload = [&](const void* src, size_t copy_bytes, size_t stride_bytes) -> const void* {
        uint8_t* dst = base;
        cudaMemcpy(dst, src, copy_bytes, cudaMemcpyHostToDevice);
        base += stride_bytes;
        return dst;
    };

    g_iq_dev_ptrs.iq1s_grid     = static_cast<const uint64_t*>(upload(iq1s_grid,     sizeof(iq1s_grid),     sz_iq1s));
    g_iq_dev_ptrs.iq2xxs_grid   = static_cast<const uint64_t*>(upload(iq2xxs_grid,   sizeof(iq2xxs_grid),   sz_iq2xxs));
    g_iq_dev_ptrs.iq2xs_grid    = static_cast<const uint64_t*>(upload(iq2xs_grid,    sizeof(iq2xs_grid),    sz_iq2xs));
    g_iq_dev_ptrs.iq2s_grid     = static_cast<const uint64_t*>(upload(iq2s_grid,     sizeof(iq2s_grid),     sz_iq2s));
    g_iq_dev_ptrs.iq3xxs_grid   = static_cast<const uint32_t*>(upload(iq3xxs_grid,   sizeof(iq3xxs_grid),   sz_iq3xxs));
    g_iq_dev_ptrs.iq3s_grid     = static_cast<const uint32_t*>(upload(iq3s_grid,     sizeof(iq3s_grid),     sz_iq3s));
    g_iq_dev_ptrs.ksigns_iq2xs  = static_cast<const uint8_t*>( upload(ksigns_iq2xs,  sizeof(ksigns_iq2xs),  sz_ksigns));
    g_iq_dev_ptrs.kmask_iq2xs   = static_cast<const uint8_t*>( upload(kmask_iq2xs,   sizeof(kmask_iq2xs),   sz_kmask));
    g_iq_dev_ptrs.kvalues_iq4nl = static_cast<const int8_t*>(  upload(kvalues_iq4nl, sizeof(kvalues_iq4nl), sz_iq4nl));

    return g_iq_dev_ptrs;
}

void release_iq_grids_device() {
    std::lock_guard<std::mutex> lock(g_iq_dev_mtx);
    if (g_iq_dev_raw != nullptr) {
        cudaFree(g_iq_dev_raw);
        g_iq_dev_raw = nullptr;
        g_iq_dev_ptrs = IqGridTablePtrs{};
    }
}

} // namespace vortex::kernels