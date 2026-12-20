cmake_minimum_required(VERSION 3.22)
project(midifier VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MIDIFIER_BUILD_CLI   "Build midifier-cli executable" ON)
option(MIDIFIER_BUILD_TESTS "Build C++ parity test suite"   ON)

# ============================================================================
# Third-Party Dependencies (Offline third_party/ preferred, FetchContent fallback)
# ============================================================================
include(FetchContent)

# 1. ggml with pure Vulkan compute backend (static archives linked into binary)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL   OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN       ON  CACHE BOOL "" FORCE)
set(GGML_CUDA         OFF CACHE BOOL "" FORCE)
set(GGML_METAL        OFF CACHE BOOL "" FORCE)
set(GGML_SYCL         OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL       OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE         OFF CACHE BOOL "" FORCE)

set(MIDIFIER_TP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(NOT Vulkan_INCLUDE_DIR AND EXISTS "${MIDIFIER_TP_DIR}/Vulkan-Headers/include/vulkan/vulkan.h")
    set(Vulkan_INCLUDE_DIR "${MIDIFIER_TP_DIR}/Vulkan-Headers/include" CACHE PATH "Vendored Vulkan-Headers" FORCE)
endif()
if(NOT GGML_VULKAN_SHADERC_SOURCE_DIR AND EXISTS "${MIDIFIER_TP_DIR}/shaderc/CMakeLists.txt")
    set(GGML_VULKAN_SHADERC_SOURCE_DIR "${MIDIFIER_TP_DIR}/shaderc" CACHE PATH "Vendored Shaderc sources" FORCE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/CMakeLists.txt")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" EXCLUDE_FROM_ALL)
else()
    FetchContent_Declare(
        ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG        master
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(ggml)
endif()

# Single-header dependencies (miniaudio, PocketFFT, nlohmann/json)
set(MIDIFIER_TP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
foreach(hdr_check
    "${MIDIFIER_TP_DIR}/miniaudio/miniaudio.h"
    "${MIDIFIER_TP_DIR}/pocketfft/pocketfft_hdronly.h"
    "${MIDIFIER_TP_DIR}/nlohmann/json.hpp"
)
    if(NOT EXISTS "${hdr_check}")
        message(FATAL_ERROR "Missing ${hdr_check}. Run ./scripts/setup_third_party.sh first.")
    endif()
endforeach()

find_package(Threads REQUIRED)

# ============================================================================
# midifier_core — Pure C++20 DSP, ggml-vulkan inference, post-process & MIDI
# ============================================================================
add_library(midifier_core STATIC
    src/core/audio_io.cpp
    src/core/dsp.cpp
    src/core/midi_io.cpp
    src/core/postprocess.cpp
    src/core/vk_engine.cpp
    src/core/models.cpp
    src/core/pipeline.cpp
)

target_include_directories(midifier_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${MIDIFIER_TP_DIR}"
)

target_link_libraries(midifier_core PUBLIC
    ggml
    ggml-base
    ggml-cpu
    ggml-vulkan
    Threads::Threads
)

if(UNIX AND NOT APPLE)
    target_link_libraries(midifier_core PUBLIC dl m)
endif()

if(MSVC)
    target_compile_options(midifier_core PRIVATE /W3 /bigobj)
else()
    target_compile_options(midifier_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# ============================================================================
# midifier-cli — Headless Vulkan Audio-to-MIDI Converter & Benchmark Tool
# ============================================================================
if(MIDIFIER_BUILD_CLI)
    add_executable(midifier-cli src/cli/main_cli.cpp)
    target_link_libraries(midifier-cli PRIVATE midifier_core)
endif()

# ============================================================================
# CTest Numerical Parity Suite (against Phase 1 golden_tensors.gguf)
# ============================================================================
if(MIDIFIER_BUILD_TESTS)
    enable_testing()
    add_executable(midifier_test_parity tests/cpp/test_parity.cpp)
    target_link_libraries(midifier_test_parity PRIVATE midifier_core)
    add_test(
        NAME midifier_vulkan_golden_parity
        COMMAND midifier_test_parity "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
    )
endif()
