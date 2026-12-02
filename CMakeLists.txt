cmake_minimum_required(VERSION 3.25)

# Default ROCm root & gfx1201 architecture BEFORE project() and find_package(hip)
# (both CMAKE_HIP_ARCHITECTURES and GPU_TARGETS prevent amdgpu-arch warnings in CPU-only containers).
if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation root")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation root")
    endif()
endif()

if(EXISTS "${ROCM_PATH}/include/hip/hip_runtime.h")
    set(_MAGNETO_DEFAULT_HIP ON)
else()
    set(_MAGNETO_DEFAULT_HIP OFF)
endif()

option(MAGNETO_ENABLE_HIP "Enable ROCm/HIP device compilation targeting gfx1201" ${_MAGNETO_DEFAULT_HIP})
option(MAGNETO_BUILD_TESTS "Build CTest unit & GPU test targets under tests/" ON)

if(MAGNETO_ENABLE_HIP)
    set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform")
    set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "Target AMD RDNA 4 GPU architecture")
    set(GPU_TARGETS "gfx1201" CACHE STRING "ROCm GPU targets")
    if(NOT CMAKE_HIP_COMPILER AND EXISTS "${ROCM_PATH}/llvm/bin/clang++")
        set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "AMD ROCm clang++ HIP compiler")
    endif()
endif()

project(inkling-2-mini-magneto VERSION 0.1.0 LANGUAGES C CXX)

if(MAGNETO_ENABLE_HIP)
    enable_language(HIP)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HipR9700)
include(CTest)

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

magneto_setup_rocm_targets()

# Common host compiler flags
add_library(magneto_compile_opts INTERFACE)
target_compile_options(magneto_compile_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3>
)

# Public frozen Step-0 header interface (pure C++20, zero HIP header leakage)
add_library(magneto_headers INTERFACE)
target_include_directories(magneto_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(magneto_headers INTERFACE
    magneto_compile_opts
    Threads::Threads
)
if(MAGNETO_ENABLE_HIP)
    target_compile_definitions(magneto_headers INTERFACE MAGNETO_ENABLE_HIP=1)
endif()

# -----------------------------------------------------------------------------
# Third-Party C/C++ Dependencies (simdjson, fmt, llhttp)
# Multi-strategy discovery: CMake Config -> pkg-config -> /usr/local & system paths.
# Matches `magneto-rocm-dev:rocm10.2.0` (`simdjson 4.6.11`, `llhttp 9.4.3`, `fmt 9.1.0`).
# -----------------------------------------------------------------------------
function(_magneto_find_dep ALIAS_NAME DEF_NAME PKG_NAME PC_NAME HEADER LIB_NAME)
    if(TARGET magneto::${ALIAS_NAME})
        return()
    endif()

    set(_cfg_targets ${ARGN})
    find_package(${PKG_NAME} CONFIG QUIET PATHS /usr/local /usr)
    foreach(_ct IN LISTS _cfg_targets)
        if(TARGET ${_ct})
            add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
            target_link_libraries(magneto::${ALIAS_NAME} INTERFACE ${_ct})
            target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
            message(STATUS "Magneto dep ${ALIAS_NAME}: CMake target ${_ct}")
            return()
        endif()
    endforeach()

    if(PkgConfig_FOUND)
        pkg_check_modules(_MAGNETO_PC_${DEF_NAME} QUIET IMPORTED_TARGET ${PC_NAME})
        if(TARGET PkgConfig::_MAGNETO_PC_${DEF_NAME})
            add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
            target_link_libraries(magneto::${ALIAS_NAME} INTERFACE PkgConfig::_MAGNETO_PC_${DEF_NAME})
            target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
            message(STATUS "Magneto dep ${ALIAS_NAME}: pkg-config (${PC_NAME})")
            return()
        endif()
    endif()

    find_path(_MAGNETO_INC_${DEF_NAME}
        NAMES ${HEADER}
        PATHS /usr/local/include /usr/include /opt/homebrew/opt/${PKG_NAME}/include
    )
    find_library(_MAGNETO_LIB_${DEF_NAME}
        NAMES ${LIB_NAME}
        PATHS /usr/local/lib /usr/local/lib64 /usr/lib/x86_64-linux-gnu /usr/lib /opt/homebrew/opt/${PKG_NAME}/lib
    )
    if(_MAGNETO_INC_${DEF_NAME} AND _MAGNETO_LIB_${DEF_NAME})
        add_library(magneto::${ALIAS_NAME} INTERFACE IMPORTED GLOBAL)
        target_include_directories(magneto::${ALIAS_NAME} INTERFACE "${_MAGNETO_INC_${DEF_NAME}}")
        target_link_libraries(magneto::${ALIAS_NAME} INTERFACE "${_MAGNETO_LIB_${DEF_NAME}}")
        target_compile_definitions(magneto::${ALIAS_NAME} INTERFACE MAGNETO_HAS_${DEF_NAME}=1)
        message(STATUS "Magneto dep ${ALIAS_NAME}: ${_MAGNETO_LIB_${DEF_NAME}} (${_MAGNETO_INC_${DEF_NAME}})")
    else()
        message(STATUS "Magneto dep ${ALIAS_NAME}: NOT FOUND (optional until module populated)")
    endif()
endfunction()

_magneto_find_dep(simdjson SIMDJSON simdjson simdjson  simdjson.h simdjson simdjson::simdjson simdjson::simdjson_static)
_magneto_find_dep(fmt      FMT      fmt      fmt       fmt/core.h fmt      fmt::fmt)
_magneto_find_dep(llhttp   LLHTTP   llhttp   libllhttp llhttp.h   llhttp   llhttp::llhttp_shared llhttp::llhttp llhttp::llhttp_static)

# -----------------------------------------------------------------------------
# Modular Static Libraries (auto-enabled as workers populate src/<mod>/ & kernels/)
# Subsequent parallel workers NEVER need to edit CMakeLists.txt!
# IMPORTANT: `hip::device` is ALWAYS linked PRIVATE on targets with `.hip` sources
# so `-x hip` never propagates into GCC `.cpp` targets!
# -----------------------------------------------------------------------------
function(_magneto_add_module TARGET_NAME SRC_DIR)
    file(GLOB _srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.c"
    )
    set(_hip_srcs "")
    if(MAGNETO_ENABLE_HIP)
        file(GLOB _hip_srcs CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.hip"
        )
        if(_hip_srcs)
            magneto_configure_hip_sources(${_hip_srcs})
            list(APPEND _srcs ${_hip_srcs})
        endif()
    endif()

    if(_srcs)
        add_library(${TARGET_NAME} STATIC ${_srcs})
        target_link_libraries(${TARGET_NAME} PUBLIC magneto_headers ${ARGN})
        if(_hip_srcs AND MAGNETO_ENABLE_HIP)
            target_link_libraries(${TARGET_NAME} PRIVATE hip::device)
        endif()
        set(MAGNETO_HAS_MOD_${TARGET_NAME} TRUE PARENT_SCOPE)
    endif()
endfunction()

# Module 1: Discrete-VRAM ROCm/HIP HAL (`src/hip/`)
# Links hip::host & magneto::hipblaslt PRIVATE so ROCm headers never leak into host consumers.
_magneto_add_module(magneto_hip src/hip)
if(TARGET magneto_hip AND MAGNETO_ENABLE_HIP)
    target_link_libraries(magneto_hip PRIVATE hip::host magneto::hipblaslt)
endif()

# Module 2: HIP Device Kernels (`kernels/*.hip` -> `magneto_kernels_device`) +
# Pure-C++20 Host Dispatch Wrappers (`src/kernels/*.cpp` -> `magneto_kernels`).
# Keeping `.hip` TUs in `magneto_kernels_device` prevents ROCm 10.2 `hip::device`
# (`-x hip --offload-arch=gfx1201`) from leaking into GCC `.cpp` compilation units.
file(GLOB _kernel_host_srcs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.c"
)
set(_kernel_hip_srcs "")
if(MAGNETO_ENABLE_HIP)
    file(GLOB _kernel_hip_srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.hip"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.hip"
    )
    if(_kernel_hip_srcs)
        magneto_configure_hip_sources(${_kernel_hip_srcs})
        add_library(magneto_kernels_device STATIC ${_kernel_hip_srcs})
        target_include_directories(magneto_kernels_device PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
        target_link_libraries(magneto_kernels_device PUBLIC magneto_headers)
        target_link_libraries(magneto_kernels_device PRIVATE hip::host hip::device magneto::hipblaslt)
        if(MAGNETO_HAS_ROCWMMA)
            target_compile_definitions(magneto_kernels_device PRIVATE MAGNETO_HAS_ROCWMMA=1)
        endif()
    endif()
endif()
if(_kernel_host_srcs)
    add_library(magneto_kernels STATIC ${_kernel_host_srcs})
    target_include_directories(magneto_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
    target_link_libraries(magneto_kernels PUBLIC magneto_headers)
    if(TARGET magneto_hip)
        target_link_libraries(magneto_kernels PUBLIC magneto_hip)
    endif()
    if(TARGET magneto_kernels_device)
        target_link_libraries(magneto_kernels PRIVATE magneto_kernels_device)
    endif()
elseif(TARGET magneto_kernels_device)
    add_library(magneto_kernels INTERFACE)
    target_link_libraries(magneto_kernels INTERFACE magneto_kernels_device)
    if(TARGET magneto_hip)
        target_link_libraries(magneto_kernels INTERFACE magneto_hip)
    endif()
endif()

# Module 3: Hybrid KV Pool, GPU Ring Snapshots, Radix Tree, O_DIRECT SSD Store, Scheduler (`src/cache/`)
set(_cache_deps "")
foreach(_d IN ITEMS magneto_hip magneto_kernels)
    if(TARGET ${_d})
        list(APPEND _cache_deps ${_d})
    endif()
endforeach()
_magneto_add_module(magneto_cache src/cache ${_cache_deps})

# Module 4: Inkling-2-Mini Graph, Streaming VRAM Loader, DFlash2, Suffix Automaton, Sampler, Engine (`src/model/`)
set(_model_deps "")
foreach(_d IN ITEMS magneto_hip magneto_kernels magneto_cache magneto::simdjson)
    if(TARGET ${_d})
        list(APPEND _model_deps ${_d})
    endif()
endforeach()
_magneto_add_module(magneto_model src/model ${_model_deps})

# Module 5: Portable C++20 Tokenizer, Inkling Chat Template, Reasoning Parser, JSON Grammar (`src/tokenizer/`)
set(_tok_deps "")
if(TARGET magneto::simdjson)
    list(APPEND _tok_deps magneto::simdjson)
endif()
_magneto_add_module(magneto_tokenizer src/tokenizer ${_tok_deps})

# Module 6: Linux epoll + llhttp OpenAI SSE Server & Prometheus /metrics (`src/server/`)
set(_srv_deps "")
foreach(_d IN ITEMS magneto_tokenizer magneto_model magneto_cache magneto_hip magneto::simdjson magneto::llhttp magneto::fmt)
    if(TARGET ${_d})
        list(APPEND _srv_deps ${_d})
    endif()
endforeach()
_magneto_add_module(magneto_server src/server ${_srv_deps})

# -----------------------------------------------------------------------------
# Executables (`magneto-serve`, `magneto-bench`)
# -----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_serve.cpp" AND TARGET magneto_server)
    add_executable(magneto-serve src/main_serve.cpp)
    target_link_libraries(magneto-serve PRIVATE magneto_server)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_bench.cpp" AND TARGET magneto_model)
    add_executable(magneto-bench src/main_bench.cpp)
    target_link_libraries(magneto-bench PRIVATE magneto_model)
    if(TARGET magneto_tokenizer)
        target_link_libraries(magneto-bench PRIVATE magneto_tokenizer)
    endif()
    if(TARGET magneto::fmt)
        target_link_libraries(magneto-bench PRIVATE magneto::fmt)
    endif()
endif()

# -----------------------------------------------------------------------------
# CTest Unit & GPU Suites (`tests/test_*.cpp`, `tests/test_*.hip`)
# CPU-only tests get label `cpu` (`ctest -L cpu` runs safely without /dev/kfd);
# GPU tests get label `gpu` (`ctest -L gpu` runs on a ROCm/HIP GPU host or container).
# -----------------------------------------------------------------------------
if(MAGNETO_BUILD_TESTS)
    file(GLOB _test_srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp"
    )
    if(MAGNETO_ENABLE_HIP)
        file(GLOB _test_hip_srcs CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.hip"
        )
        if(_test_hip_srcs)
            magneto_configure_hip_sources(${_test_hip_srcs})
            list(APPEND _test_srcs ${_test_hip_srcs})
        endif()
    endif()

    foreach(_ts IN LISTS _test_srcs)
        get_filename_component(_tname "${_ts}" NAME_WE)
        add_executable(${_tname} "${_ts}")
        target_link_libraries(${_tname} PRIVATE magneto_headers)
        foreach(_m IN ITEMS
            magneto_server
            magneto_tokenizer
            magneto_model
            magneto_cache
            magneto_kernels
            magneto_hip
            magneto::simdjson
            magneto::llhttp
            magneto::fmt
        )
            if(TARGET ${_m})
                target_link_libraries(${_tname} PRIVATE ${_m})
            endif()
        endforeach()
        if(MAGNETO_ENABLE_HIP)
            target_link_libraries(${_tname} PRIVATE hip::host magneto::hipblaslt)
            if(_ts MATCHES "\\.hip$")
                target_link_libraries(${_tname} PRIVATE hip::device)
            endif()
        endif()

        add_test(NAME ${_tname} COMMAND ${_tname})
        if(_tname MATCHES "(hip|kernel|gpu|model_forward|dflash|sampler|kv_pool|vram|weights_vram)" OR _ts MATCHES "\\.hip$")
            set_tests_properties(${_tname} PROPERTIES LABELS "gpu")
        else()
            set_tests_properties(${_tname} PROPERTIES LABELS "cpu")
        endif()
    endforeach()
endif()
