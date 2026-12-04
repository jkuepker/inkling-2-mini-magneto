# cmake/HipR9700.cmake — ROCm/HIP toolchain and gfx1201 (Radeon AI PRO R9700) build rules
#
# Verified against `magneto-rocm-dev:rocm10.2.0` (ROCm 10.2.0, AMD clang 24, CMake 3.28.3):
#   - Set BOTH `CMAKE_HIP_ARCHITECTURES="gfx1201"` and `GPU_TARGETS="gfx1201"` before `find_package(hip)`
#     to avoid `amdgpu-arch` warnings in CPU-only containers (no /dev/kfd).
#   - Link `hip::device` STRICTLY `PRIVATE` on `.hip` targets (linking `PUBLIC` leaks `-x hip` into GCC `.cpp` TUs).
#   - NEVER link `roc::rocwmma` (ROCm 10.2's `rocwmma-targets.cmake` injects `-fopenmp` + bare `-lamd_smi`);
#     `<rocwmma/rocwmma.hpp>` is header-only under `${ROCM_PATH}/include` (already included via `hip::device`).
#   - Enforce strict IEEE vs fast-math separation across `kernels/*.hip`:
#       * Fast-math:   attn_prefill.hip and *_wmma*.hip
#       * IEEE-strict: dense_gemv.hip, moe_*.hip, attn_decode.hip, loop_ops.hip, kv_ops.hip, dflash_ops.hip, sampler.hip

include_guard(GLOBAL)

if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation root")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation root")
    endif()
endif()

list(APPEND CMAKE_PREFIX_PATH
    "${ROCM_PATH}"
    "${ROCM_PATH}/lib/cmake"
    "${ROCM_PATH}/lib/cmake/hip"
    "${ROCM_PATH}/lib/cmake/hipblaslt"
    "/usr/local"
)

# Optional ccache for C/C++ (HIP ccache stays opt-in to avoid fatbin caching surprises)
option(MAGNETO_USE_CCACHE "Use ccache for C/C++ compilation when available" ON)
option(MAGNETO_CCACHE_HIP "Also wrap HIP compiler with ccache (experimental)" OFF)
if(MAGNETO_USE_CCACHE)
    find_program(MAGNETO_CCACHE_BIN ccache)
    if(MAGNETO_CCACHE_BIN)
        if(NOT CMAKE_C_COMPILER_LAUNCHER)
            set(CMAKE_C_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
            set(CMAKE_CXX_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        if(MAGNETO_CCACHE_HIP AND NOT CMAKE_HIP_COMPILER_LAUNCHER)
            set(CMAKE_HIP_COMPILER_LAUNCHER "${MAGNETO_CCACHE_BIN}")
        endif()
        message(STATUS "Magneto ccache: ${MAGNETO_CCACHE_BIN} (HIP=${MAGNETO_CCACHE_HIP})")
    endif()
endif()

function(magneto_setup_rocm_targets)
    if(NOT MAGNETO_ENABLE_HIP)
        message(STATUS "Magneto HIP disabled (CPU-only configure)")
        return()
    endif()

    set(CMAKE_HIP_STANDARD 20 PARENT_SCOPE)
    set(CMAKE_HIP_STANDARD_REQUIRED ON PARENT_SCOPE)
    set(CMAKE_HIP_EXTENSIONS OFF PARENT_SCOPE)

    # Ensure GPU_TARGETS is populated BEFORE find_package(hip) so CPU-only containers skip amdgpu-arch probes.
    if(NOT DEFINED GPU_TARGETS OR "${GPU_TARGETS}" STREQUAL "")
        set(GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING "Target AMD GPU archs" FORCE)
    endif()

    # 1. HIP runtime targets (hip::host / hip::device)
    find_package(hip CONFIG QUIET PATHS
        "${ROCM_PATH}"
        "${ROCM_PATH}/lib/cmake"
        "${ROCM_PATH}/lib/cmake/hip"
    )
    if(NOT TARGET hip::host)
        find_library(_MAGNETO_AMDHIP_LIB
            NAMES amdhip64
            PATHS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64"
            REQUIRED
        )
        add_library(hip::host INTERFACE IMPORTED GLOBAL)
        target_include_directories(hip::host INTERFACE "${ROCM_PATH}/include")
        target_link_libraries(hip::host INTERFACE "${_MAGNETO_AMDHIP_LIB}")
        target_compile_definitions(hip::host INTERFACE __HIP_PLATFORM_AMD__=1)
        message(STATUS "Magneto hip::host fallback: ${_MAGNETO_AMDHIP_LIB}")
    else()
        message(STATUS "Magneto HIP package found (${hip_VERSION})")
    endif()

    if(NOT TARGET hip::device)
        add_library(hip::device INTERFACE IMPORTED GLOBAL)
        target_link_libraries(hip::device INTERFACE hip::host)
    endif()

    # 2. hipBLASLt target (magneto::hipblaslt -> roc::hipblaslt or direct /opt/rocm/lib/libhipblaslt.so)
    if(NOT TARGET magneto::hipblaslt)
        find_package(hipblaslt CONFIG QUIET PATHS
            "${ROCM_PATH}"
            "${ROCM_PATH}/lib/cmake"
            "${ROCM_PATH}/lib/cmake/hipblaslt"
        )
        add_library(magneto::hipblaslt INTERFACE IMPORTED GLOBAL)
        if(TARGET roc::hipblaslt)
            target_link_libraries(magneto::hipblaslt INTERFACE roc::hipblaslt)
            message(STATUS "Magneto hipBLASLt: roc::hipblaslt")
        else()
            find_library(_MAGNETO_HIPBLASLT_LIB
                NAMES hipblaslt
                PATHS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64"
                REQUIRED
            )
            find_path(_MAGNETO_HIPBLASLT_INC
                NAMES hipblaslt/hipblaslt.h
                PATHS "${ROCM_PATH}/include"
                REQUIRED
            )
            target_include_directories(magneto::hipblaslt INTERFACE "${_MAGNETO_HIPBLASLT_INC}")
            target_link_libraries(magneto::hipblaslt INTERFACE "${_MAGNETO_HIPBLASLT_LIB}")
            message(STATUS "Magneto hipBLASLt fallback: ${_MAGNETO_HIPBLASLT_LIB}")
        endif()
        target_compile_definitions(magneto::hipblaslt INTERFACE MAGNETO_HAS_HIPBLASLT=1)
    endif()

    # 3. Header-only rocWMMA detection (DO NOT link roc::rocwmma on ROCm 10.2!)
    find_path(MAGNETO_ROCWMMA_INC
        NAMES rocwmma/rocwmma.hpp
        PATHS "${ROCM_PATH}/include"
    )
    if(MAGNETO_ROCWMMA_INC)
        set(MAGNETO_HAS_ROCWMMA TRUE PARENT_SCOPE)
        message(STATUS "Magneto rocWMMA headers: ${MAGNETO_ROCWMMA_INC} (header-only; roc::rocwmma NOT linked)")
    else()
        set(MAGNETO_HAS_ROCWMMA FALSE PARENT_SCOPE)
        message(STATUS "Magneto rocWMMA headers: not found")
    endif()
endfunction()

# Classify `.hip` sources into fast-math (prefill/WMMA) vs IEEE-strict (rows-exact decode/verify/sampler).
function(magneto_configure_hip_sources)
    set(_fast_list "")
    set(_strict_list "")

    foreach(_src IN LISTS ARGN)
        get_filename_component(_fname "${_src}" NAME)
        set_source_files_properties("${_src}" PROPERTIES LANGUAGE HIP)

        # Prefill FlashAttention and floating-point WMMA TUs permit controlled fast-math;
        # `fitq_wmma.hip` has an exact integer `v_wmma_i32_16x16x16_iu8` mainloop so keeping it
        # IEEE-strict gives 0-bit-diff prefill==decode parity with zero WMMA throughput penalty!
        # ALL decode/verify/MoE/router/loop/kv/dflash/sampler TUs stay strictly IEEE with contraction off.
        if(_fname MATCHES "(attn_prefill|_wmma|wmma_)" AND NOT _fname STREQUAL "fitq_wmma.hip")
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "-O3;-ffast-math;-ffp-contract=fast;-Wno-unused-result"
                COMPILE_DEFINITIONS "MAGNETO_HIP_FAST_MATH=1;HIP_ENABLE_WARP_SYNC_BUILTINS=1"
            )
            list(APPEND _fast_list "${_fname}")
        else()
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "-O3;-fno-fast-math;-ffp-contract=off;-Wno-unused-result"
                COMPILE_DEFINITIONS "MAGNETO_HIP_IEEE_STRICT=1;HIP_ENABLE_WARP_SYNC_BUILTINS=1"
            )
            list(APPEND _strict_list "${_fname}")
        endif()
    endforeach()

    if(_fast_list)
        message(STATUS "Magneto HIP fast-math TUs:   ${_fast_list}")
    endif()
    if(_strict_list)
        message(STATUS "Magneto HIP IEEE-strict TUs: ${_strict_list}")
    endif()
endfunction()
