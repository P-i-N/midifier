cmake_minimum_required(VERSION 3.22)
project(midifier VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MIDIFIER_BUILD_CLI   "Build midifier-cli executable"            ON)
option(MIDIFIER_BUILD_GUI   "Build midifier interactive GUI executable" ON)
option(MIDIFIER_BUILD_TESTS "Build C++ parity & workstation test suite" ON)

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

# Single-header dependencies (miniaudio, PocketFFT, nlohmann/json, TinySoundFont)
set(MIDIFIER_TP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
foreach(hdr_check
    "${MIDIFIER_TP_DIR}/miniaudio/miniaudio.h"
    "${MIDIFIER_TP_DIR}/pocketfft/pocketfft_hdronly.h"
    "${MIDIFIER_TP_DIR}/nlohmann/json.hpp"
    "${MIDIFIER_TP_DIR}/tinysoundfont/tsf.h"
)
    if(NOT EXISTS "${hdr_check}")
        message(FATAL_ERROR "Missing ${hdr_check}. Run ./scripts/setup_third_party.sh first.")
    endif()
endforeach()

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)

# ============================================================================
# midifier_core — Pure C++20 DSP, ggml-vulkan inference, post-process, MIDI & Project I/O
# ============================================================================
add_library(midifier_glibc_compat OBJECT src/core/linux_glibc_compat.c)

add_library(midifier_core STATIC
    src/core/audio_io.cpp
    src/core/dsp.cpp
    src/core/midi_io.cpp
    src/core/postprocess.cpp
    src/core/vk_engine.cpp
    src/core/models.cpp
    src/core/htdemucs.cpp
    src/core/muscriptor.cpp
    src/core/some_amt.cpp
    src/core/pipeline.cpp
    src/core/project.cpp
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
    midifier_glibc_compat
)

if(UNIX AND NOT APPLE)
    target_link_libraries(midifier_core PUBLIC dl m)
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(midifier_core PRIVATE OpenMP::OpenMP_CXX)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
    target_link_options(midifier_core PUBLIC
        "LINKER:--wrap=cosh"
        "LINKER:--wrap=sinh"
        "LINKER:--wrap=acosf"
        "LINKER:--wrap=atan2f"
        "LINKER:--wrap=log10f"
        "LINKER:--wrap=sqrtf"
    )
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
# SDL3 + Dear ImGui (docking) + midifier_app Workstation Library & GUI Binary
# ============================================================================
if(MIDIFIER_BUILD_GUI OR MIDIFIER_BUILD_TESTS)
    find_package(SDL3 QUIET)
    if(NOT TARGET SDL3::SDL3)
        if(EXISTS "${MIDIFIER_TP_DIR}/SDL/CMakeLists.txt")
            set(SDL_SHARED OFF CACHE BOOL "" FORCE)
            set(SDL_STATIC ON  CACHE BOOL "" FORCE)
            set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
            add_subdirectory("${MIDIFIER_TP_DIR}/SDL" EXCLUDE_FROM_ALL)
        else()
            FetchContent_Declare(
                SDL3
                GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
                GIT_TAG        release-3.2.x
                GIT_SHALLOW    TRUE
            )
            set(SDL_SHARED OFF CACHE BOOL "" FORCE)
            set(SDL_STATIC ON  CACHE BOOL "" FORCE)
            set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
            FetchContent_MakeAvailable(SDL3)
        endif()
    endif()

    set(IMGUI_DIR "${MIDIFIER_TP_DIR}/imgui")
    if(NOT EXISTS "${IMGUI_DIR}/imgui.h")
        message(FATAL_ERROR "Missing ${IMGUI_DIR}/imgui.h. Run ./scripts/setup_third_party.sh first.")
    endif()

    add_library(midifier_imgui STATIC
        "${IMGUI_DIR}/imgui.cpp"
        "${IMGUI_DIR}/imgui_draw.cpp"
        "${IMGUI_DIR}/imgui_tables.cpp"
        "${IMGUI_DIR}/imgui_widgets.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp"
    )
    target_include_directories(midifier_imgui PUBLIC
        "${IMGUI_DIR}"
        "${IMGUI_DIR}/backends"
    )
    target_link_libraries(midifier_imgui PUBLIC
        SDL3::SDL3
        Vulkan::Vulkan
    )

    add_library(midifier_app STATIC
        src/app/audio_engine.cpp
        src/app/command_history.cpp
        src/app/workstation.cpp
    )
    target_include_directories(midifier_app PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${MIDIFIER_TP_DIR}"
    )
    target_link_libraries(midifier_app PUBLIC
        midifier_core
        midifier_imgui
        SDL3::SDL3
        Vulkan::Vulkan
    )
    if(MSVC)
        target_compile_options(midifier_app PRIVATE /W3 /bigobj)
    else()
        target_compile_options(midifier_app PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

if(MIDIFIER_BUILD_GUI)
    add_executable(midifier src/app/main_gui.cpp)
    target_link_libraries(midifier PRIVATE midifier_app)
endif()

# ============================================================================
# CTest Numerical Parity & Phase 3 Workstation Test Suite
# ============================================================================
if(MIDIFIER_BUILD_TESTS)
    enable_testing()
    add_executable(midifier_test_parity tests/cpp/test_parity.cpp)
    target_link_libraries(midifier_test_parity PRIVATE midifier_core)
    add_test(
        NAME midifier_vulkan_golden_parity
        COMMAND midifier_test_parity "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
    )

    add_executable(midifier_test_phase3 tests/cpp/test_phase3.cpp)
    target_link_libraries(midifier_test_phase3 PRIVATE midifier_app)
    add_test(
        NAME midifier_phase3_workstation_suite
        COMMAND midifier_test_phase3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
            "${CMAKE_CURRENT_SOURCE_DIR}/models"
    )

    if(MIDIFIER_BUILD_GUI)
        add_test(
            NAME midifier_gui_headless_smoke
            COMMAND midifier --headless-smoke-test
                --models-dir "${CMAKE_CURRENT_SOURCE_DIR}/models"
                --open-audio "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/golden_clip.wav"
        )
    endif()
endif()
