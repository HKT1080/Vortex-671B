# CMakeLists.txt (C:\Vortex671B)
cmake_minimum_required(VERSION 3.24)

project(Vortex671B LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA SM architecture (RTX 4050 Ada = 89)")
endif()

find_package(CUDAToolkit REQUIRED)

set(VORTEX_CORE_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src"
)

function(vortex_resolve_source out_var base_no_ext)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_no_ext}.cu")
        set(${out_var} "${CMAKE_CURRENT_SOURCE_DIR}/${base_no_ext}.cu" PARENT_SCOPE)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_no_ext}.cpp")
        set(${out_var} "${CMAKE_CURRENT_SOURCE_DIR}/${base_no_ext}.cpp" PARENT_SCOPE)
    else()
        set(${out_var} "" PARENT_SCOPE)
    endif()
endfunction()

function(vortex_apply_common_options target_name)
    target_include_directories(${target_name} PUBLIC ${VORTEX_CORE_INCLUDE_DIRS})
    if(MSVC)
        target_compile_definitions(${target_name} PUBLIC
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            _CRT_SECURE_NO_WARNINGS
        )
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /bigobj /O2>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/bigobj --expt-relaxed-constexpr>
        )
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
        )
    endif()
endfunction()

# ============================================================================
# 1. vortex_io (GGUF Split Loader + DeepSeek GGUF Loader + Win32 NVMe IOCP)
# ============================================================================
set(VORTEX_IO_SOURCES)
foreach(io_base
    core_engine/src/io/gguf_split_loader
    core_engine/src/io/deepseek_gguf_loader
    core_engine/src/io/deepseek_nvme_streamer
)
    vortex_resolve_source(_src "${io_base}")
    if(_src)
        list(APPEND VORTEX_IO_SOURCES "${_src}")
    endif()
endforeach()

add_library(vortex_io STATIC ${VORTEX_IO_SOURCES})
vortex_apply_common_options(vortex_io)
target_link_libraries(vortex_io PUBLIC CUDA::cudart)

# ============================================================================
# 2. vortex_memory (Memory Planner + Hot Weights Store + Dual-Slab Cache)
# ============================================================================
set(VORTEX_MEMORY_SOURCES)
foreach(mem_base
    core_engine/src/memory/deepseek_memory_planner
    core_engine/src/memory/deepseek_hot_weights
    core_engine/src/memory/deepseek_expert_cache
)
    vortex_resolve_source(_src "${mem_base}")
    if(_src)
        list(APPEND VORTEX_MEMORY_SOURCES "${_src}")
    endif()
endforeach()

add_library(vortex_memory STATIC ${VORTEX_MEMORY_SOURCES})
vortex_apply_common_options(vortex_memory)
target_link_libraries(vortex_memory PUBLIC vortex_io CUDA::cudart)

# ============================================================================
# 3. vortex_kernels (GGUF IQ Grids + DeepSeek-V3 MLA/MoE/Quant CUDA Kernels)
#    (Giu nguyen gguf_iq_grids.cpp trong vortex_kernels)
# ============================================================================
set(VORTEX_KERNEL_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/kernels/gguf_iq_grids.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/kernels/deepseek_v3_kernels.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/kernels/deepseek_v3_kernels.hpp"
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/kernels/gguf_iq_grids.cuh")
    list(APPEND VORTEX_KERNEL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/kernels/gguf_iq_grids.cuh")
endif()

add_library(vortex_kernels STATIC ${VORTEX_KERNEL_SOURCES})
vortex_apply_common_options(vortex_kernels)
set_target_properties(vortex_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_link_libraries(vortex_kernels PUBLIC
    vortex_memory
    CUDA::cudart
    CUDA::cublas
)

# ============================================================================
# 4. vortex_tokenizer (Direct GGUF DeepSeek-V3 + Qwen3 Tokenizers)
# ============================================================================
set(VORTEX_TOKENIZER_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/tokenizer/deepseek_tokenizer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/tokenizer/deepseek_tokenizer.hpp"
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/tokenizer/qwen3_tokenizer.cpp")
    list(APPEND VORTEX_TOKENIZER_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/tokenizer/qwen3_tokenizer.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/tokenizer/qwen3_tokenizer.hpp"
    )
endif()

add_library(vortex_tokenizer STATIC ${VORTEX_TOKENIZER_SOURCES})
vortex_apply_common_options(vortex_tokenizer)
target_link_libraries(vortex_tokenizer PUBLIC vortex_io)

# ============================================================================
# 5. vortex_671b_runtime (Full 61-Layer DeepSeek-V3-0324 Inference Runtime)
# ============================================================================
add_library(vortex_671b_runtime STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/runtime/deepseek_v3_runtime.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/core_engine/src/runtime/deepseek_v3_runtime.hpp"
)
vortex_apply_common_options(vortex_671b_runtime)
set_target_properties(vortex_671b_runtime PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_link_libraries(vortex_671b_runtime PUBLIC
    vortex_io
    vortex_memory
    vortex_kernels
    vortex_tokenizer
    CUDA::cudart
    CUDA::cublas
)

# ============================================================================
# 6. vortex_671b_chat (Interactive Multi-Turn Chat CLI)
# ============================================================================
add_executable(vortex_671b_chat
    "${CMAKE_CURRENT_SOURCE_DIR}/apps/vortex_671b_chat.cpp"
)
vortex_apply_common_options(vortex_671b_chat)
target_link_libraries(vortex_671b_chat PRIVATE
    vortex_671b_runtime
    vortex_tokenizer
    CUDA::cudart
    $<$<PLATFORM_ID:Windows>:shell32>
)

# ============================================================================
# 7. Cac target kiem chung Chang 1, 2, 3 (tu dong dang ky neu file ton tai)
# ============================================================================
foreach(verify_name
    verify_ch1_ds671b_gguf
    verify_ch2_ds671b_memory
    verify_ch3_ds671b_layers
)
    set(_vsrc "")
    foreach(_vdir apps tests)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vdir}/${verify_name}.cu")
            set(_vsrc "${CMAKE_CURRENT_SOURCE_DIR}/${_vdir}/${verify_name}.cu")
            break()
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vdir}/${verify_name}.cpp")
            set(_vsrc "${CMAKE_CURRENT_SOURCE_DIR}/${_vdir}/${verify_name}.cpp")
            break()
        endif()
    endforeach()
    if(_vsrc)
        add_executable(${verify_name} "${_vsrc}")
        vortex_apply_common_options(${verify_name})
        target_link_libraries(${verify_name} PRIVATE
            vortex_io
            vortex_memory
            vortex_kernels
            vortex_tokenizer
            CUDA::cudart
            CUDA::cublas
        )
    endif()
endforeach()
