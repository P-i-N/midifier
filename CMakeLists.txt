cmake_minimum_required(VERSION 3.22)
project(stem VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(STEM_BUILD_CLI   "Build stem-cli executable"                 ON)
option(STEM_BUILD_GUI   "Build stem interactive studio executable"  ON)
option(STEM_BUILD_TESTS "Build C++ parity & studio test suite"      ON)

# ============================================================================
# Third-Party Dependencies (Offline third_party/ preferred, FetchContent fallback)
# ============================================================================
include(FetchContent)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL   OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN       ON  CACHE BOOL "" FORCE)
set(GGML_CUDA         OFF CACHE BOOL "" FORCE)
set(GGML_METAL        OFF CACHE BOOL "" FORCE)
set(GGML_SYCL         OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL       OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE       OFF CACHE BOOL "" FORCE)

set(STEM_TP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(CMAKE_CROSSCOMPILING)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
endif()
if(NOT Vulkan_INCLUDE_DIR AND EXISTS "${STEM_TP_DIR}/Vulkan-Headers/include/vulkan/vulkan.h")
    set(Vulkan_INCLUDE_DIR "${STEM_TP_DIR}/Vulkan-Headers/include" CACHE PATH "Vendored Vulkan-Headers" FORCE)
endif()
if(MINGW AND NOT Vulkan_LIBRARY AND EXISTS "${STEM_TP_DIR}/Vulkan-Headers/registry/vk.xml")
    set(_stem_vk_implib_dir "${CMAKE_BINARY_DIR}/vk-implib")
    set(_stem_vk_implib "${_stem_vk_implib_dir}/libvulkan-1.dll.a")
    if(NOT EXISTS "${_stem_vk_implib}")
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_vulkan_win64_implib.py"
                    --vk-xml "${STEM_TP_DIR}/Vulkan-Headers/registry/vk.xml"
                    --out-dir "${_stem_vk_implib_dir}"
            RESULT_VARIABLE _vk_implib_rc
        )
        if(NOT _vk_implib_rc EQUAL 0)
            message(FATAL_ERROR "Failed to generate Windows Vulkan import library (exit ${_vk_implib_rc})")
        endif()
    endif()
    set(Vulkan_LIBRARY "${_stem_vk_implib}" CACHE FILEPATH "Generated MinGW-w64 Vulkan import library" FORCE)
endif()
if(NOT GGML_VULKAN_SHADERC_SOURCE_DIR AND EXISTS "${STEM_TP_DIR}/shaderc/CMakeLists.txt")
    set(GGML_VULKAN_SHADERC_SOURCE_DIR "${STEM_TP_DIR}/shaderc" CACHE PATH "Vendored Shaderc sources" FORCE)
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

foreach(hdr_check
    "${STEM_TP_DIR}/miniaudio/miniaudio.h"
    "${STEM_TP_DIR}/pocketfft/pocketfft_hdronly.h"
    "${STEM_TP_DIR}/nlohmann/json.hpp"
    "${STEM_TP_DIR}/signalsmith-stretch/signalsmith-stretch.h"
    "${STEM_TP_DIR}/signalsmith-linear/stft.h"
)
    if(NOT EXISTS "${hdr_check}")
        message(FATAL_ERROR "Missing ${hdr_check}. Run ./scripts/setup_third_party.sh first.")
    endif()
endforeach()

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)

# ============================================================================
# stem_core — Pure C++20 DSP, ggml-vulkan separation & beat inference, Stretch, Project I/O
# ============================================================================
add_library(stem_core STATIC
    src/core/audio_io.cpp
    src/core/beat_grid.cpp
    src/core/cqt.cpp
    src/core/dsp.cpp
    src/core/harmony.cpp
    src/core/sections.cpp
    src/core/time_stretch.cpp
    src/core/vk_engine.cpp
    src/core/models.cpp
    src/core/htdemucs.cpp
    src/core/roformer.cpp
    src/core/stem_fission.cpp
    src/core/pipeline.cpp
    src/core/project.cpp
    src/core/youtube_dl.cpp
    src/core/model_converter.cpp
    src/core/model_setup.cpp
)

target_include_directories(stem_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${STEM_TP_DIR}"
)

target_link_libraries(stem_core PUBLIC
    ggml
    ggml-base
    ggml-cpu
    ggml-vulkan
    Threads::Threads
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(stem_glibc_compat OBJECT src/core/linux_glibc_compat.c)
    target_link_libraries(stem_core PUBLIC stem_glibc_compat)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(stem_core PUBLIC dl m)
endif()

if(WIN32)
    target_compile_definitions(stem_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(stem_core PUBLIC ole32)
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(stem_core PRIVATE OpenMP::OpenMP_CXX)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
    target_link_options(stem_core PUBLIC
        "LINKER:--wrap=cosh"
        "LINKER:--wrap=sinh"
        "LINKER:--wrap=acosf"
        "LINKER:--wrap=atan2f"
        "LINKER:--wrap=log10f"
        "LINKER:--wrap=sqrtf"
    )
endif()

if(MSVC)
    target_compile_options(stem_core PRIVATE /W3 /bigobj)
else()
    target_compile_options(stem_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# ============================================================================
# stem-cli — Headless Vulkan Stem Separator, Karaoke, Warp & Export CLI
# ============================================================================
if(STEM_BUILD_CLI)
    add_executable(stem-cli src/cli/main_cli.cpp)
    target_link_libraries(stem-cli PRIVATE stem_core)
    add_custom_command(TARGET stem-cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/models_catalog.json"
            "$<TARGET_FILE_DIR:stem-cli>/models_catalog.json"
        COMMENT "Copying models_catalog.json next to stem-cli binary"
    )
endif()

# ============================================================================
# SDL3 + Dear ImGui (docking) + stem_app Workstation Library & GUI Binary
# ============================================================================
if(STEM_BUILD_GUI OR STEM_BUILD_TESTS)
    find_package(SDL3 QUIET)
    if(NOT TARGET SDL3::SDL3)
        if(EXISTS "${STEM_TP_DIR}/SDL/CMakeLists.txt")
            set(SDL_SHARED OFF CACHE BOOL "" FORCE)
            set(SDL_STATIC ON  CACHE BOOL "" FORCE)
            set(SDL_TESTS  OFF CACHE BOOL "" FORCE)
            set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
            add_subdirectory("${STEM_TP_DIR}/SDL" EXCLUDE_FROM_ALL)
        else()
            FetchContent_Declare(
                SDL3
                GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
                GIT_TAG        release-3.2.x
                GIT_SHALLOW    TRUE
            )
            set(SDL_SHARED OFF CACHE BOOL "" FORCE)
            set(SDL_STATIC ON  CACHE BOOL "" FORCE)
            set(SDL_TESTS  OFF CACHE BOOL "" FORCE)
            set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
            FetchContent_MakeAvailable(SDL3)
        endif()
    endif()

    set(IMGUI_DIR "${STEM_TP_DIR}/imgui")
    if(NOT EXISTS "${IMGUI_DIR}/imgui.h")
        message(FATAL_ERROR "Missing ${IMGUI_DIR}/imgui.h. Run ./scripts/setup_third_party.sh first.")
    endif()

    add_library(stem_imgui STATIC
        "${IMGUI_DIR}/imgui.cpp"
        "${IMGUI_DIR}/imgui_draw.cpp"
        "${IMGUI_DIR}/imgui_tables.cpp"
        "${IMGUI_DIR}/imgui_widgets.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp"
    )
    target_include_directories(stem_imgui PUBLIC
        "${IMGUI_DIR}"
        "${IMGUI_DIR}/backends"
    )
    target_link_libraries(stem_imgui PUBLIC
        SDL3::SDL3
        Vulkan::Vulkan
    )

    add_library(stem_app STATIC
        src/app/audio_engine.cpp
        src/app/command_history.cpp
        src/app/workstation.cpp
    )
    target_include_directories(stem_app PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${STEM_TP_DIR}"
    )
    target_link_libraries(stem_app PUBLIC
        stem_core
        stem_imgui
        SDL3::SDL3
        Vulkan::Vulkan
    )
    if(MSVC)
        target_compile_options(stem_app PRIVATE /W3 /bigobj)
    else()
        target_compile_options(stem_app PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

if(STEM_BUILD_GUI)
    add_executable(stem src/app/main_gui.cpp)
    if(WIN32)
        set_target_properties(stem PROPERTIES WIN32_EXECUTABLE TRUE)
    endif()
    target_link_libraries(stem PRIVATE stem_app)
    add_custom_command(TARGET stem POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/models_catalog.json"
            "$<TARGET_FILE_DIR:stem>/models_catalog.json"
        COMMENT "Copying models_catalog.json next to stem binary"
    )
endif()

# ============================================================================
# CTest Numerical Parity & Stem Studio Verification Suite
# ============================================================================
if(STEM_BUILD_TESTS)
    enable_testing()
    add_executable(stem_test_core tests/cpp/test_parity.cpp)
    target_link_libraries(stem_test_core PRIVATE stem_core)
    add_test(
        NAME stem_vulkan_and_dsp_core
        COMMAND stem_test_core "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
    )

    add_executable(stem_test_studio tests/cpp/test_phase3.cpp)
    target_link_libraries(stem_test_studio PRIVATE stem_app)
    add_custom_command(TARGET stem_test_studio POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/models_catalog.json"
            "$<TARGET_FILE_DIR:stem_test_studio>/models_catalog.json"
        COMMENT "Copying models_catalog.json next to stem_test_studio binary"
    )
    add_test(
        NAME stem_studio_workstation_suite
        COMMAND stem_test_studio
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
            "${CMAKE_CURRENT_SOURCE_DIR}/models"
    )

    if(STEM_BUILD_GUI)
        add_test(
            NAME stem_gui_headless_smoke
            COMMAND stem --headless-smoke-test
                --models-dir "${CMAKE_CURRENT_SOURCE_DIR}/models"
                --open-audio "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/golden_clip.wav"
        )
    endif()
endif()
