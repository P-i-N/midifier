#pragma once

#include "core/model_converter.hpp"
#include "core/youtube_dl.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace stem {

struct VulkanRuntimeStatus {
    bool        available        = false;
    int         device_count     = 0;
    std::string device_name;
    size_t      vram_total_bytes = 0;
    size_t      vram_free_bytes  = 0;
    std::string error_message;
};

struct PythonRuntimeStatus {
    bool                  available = false; // Stock Python 3.8+ found (stdlib only; NO numpy needed!)
    std::filesystem::path executable_path;
    std::string           version_text;
    std::string           error_message;

    bool ready() const { return available && !executable_path.empty(); }
};

struct InstalledModelState {
    ModelCatalogEntry     spec;
    bool                  installed       = false;
    bool                  in_manifest     = false;
    std::filesystem::path installed_path;
    std::string           installed_quant; // "f16", "q8_0", "q4_0", "f32"
    uint64_t              size_bytes      = 0;
};

struct ModelInstallRequest {
    std::string model_id;
    std::string quant; // Empty -> catalog entry default_quant
};

struct ModelSetupStatus {
    bool                             models_ready             = false; // All required models installed
    std::filesystem::path            resolved_models_dir;
    std::filesystem::path            target_models_dir;
    std::filesystem::path            catalog_path; // Non-empty when loaded from disk models_catalog.json
    VulkanRuntimeStatus              vulkan;
    PythonRuntimeStatus              python;
    YtDlpStatus                      yt_dlp;
    std::vector<InstalledModelState> models;
    uint64_t                         total_installed_bytes    = 0;
    int                              required_installed_count = 0;
    int                              required_total_count     = 0;
    int                              optional_installed_count = 0;
    int                              optional_total_count     = 0;
    std::string                      error_message; // Populated if required models missing AND Python unavailable

    const InstalledModelState*       find_model(const std::string& id) const;
    std::vector<ModelInstallRequest> missing_required_requests() const;
};

struct ModelDownloadProgress {
    float       overall_fraction = 0.0f; // 0..1 across all requested models
    int         model_index      = 0;    // 1..model_total
    int         model_total      = 1;
    std::string model_id;
    std::string phase;                   // "Downloading", "Unpacking", "Quantizing (C++)", "Finalizing"
    std::string stage;                   // Short headline
    std::string detail;                  // Current download / conversion detail
    double      eta_sec          = -1.0; // Estimated seconds remaining (-1 if unknown)
    std::string log_line;                // Appended to collapsible setup log
};

// Format a byte count into a concise human-readable string (B / KiB / MiB / GiB).
std::string format_bytes_human(uint64_t bytes);

// Returns the directory containing the currently running binary (best-effort cross-platform).
std::filesystem::path current_executable_dir();

// Returns the default directory where first-run models should be installed if none are found.
std::filesystem::path default_models_install_dir(const std::filesystem::path& models_dir_override = {});

// Probe Vulkan compute availability via ggml-vulkan without allocating VRAM.
VulkanRuntimeStatus detect_vulkan_runtime(int preferred_device = 0);

// Probe for stock Python 3.8+ (stdlib only — NO NumPy or pip required!).
// When `explicit_python` is non-empty or `allow_system_search == false`, only checks `explicit_python`.
PythonRuntimeStatus detect_python_for_models(
    const std::filesystem::path& explicit_python     = {},
    bool                         allow_system_search = true);

// Inspect all prerequisites (Vulkan GPU, Python 3.8+, optional yt-dlp/ffmpeg) and every model
// defined in `models_catalog.json` (required + optional, installed status, detected quant & disk size).
ModelSetupStatus inspect_model_setup(
    const std::filesystem::path& models_dir_override = {},
    const std::filesystem::path& explicit_python     = {},
    const std::filesystem::path& explicit_catalog    = {},
    bool                         allow_system_python = true);

// Low-level helper used internally and by parity tests: writes Stem's tiny stdlib-only Python helper
// to a temporary file and unpacks a PyTorch ZIP checkpoint (.pt/.ckpt/.th) into `unpack_dir`
// (`index.json` + `data/<key>`) with near-zero Python RAM and zero NumPy dependency.
void unpack_pytorch_checkpoint_with_python(
    const PythonRuntimeStatus&                 python,
    const std::filesystem::path&               checkpoint_path,
    const std::filesystem::path&               unpack_dir,
    const std::atomic<bool>*                   cancel_flag = nullptr,
    const std::function<void(const std::string&)>& log_cb  = nullptr);

// Downloads, unpacks (auto-generated stdlib-only Python helper), converts & quantizes in native C++
// (ggml + OpenMP), and atomically updates `manifest.json` for each requested model.
// If `requests` is empty, installs all missing required models.
// Throws PipelineCancelledException if `cancel_flag` is signaled.
std::filesystem::path install_catalog_models(
    const ModelSetupStatus&                                  setup,
    const std::vector<ModelInstallRequest>&                  requests    = {},
    const std::atomic<bool>*                                 cancel_flag = nullptr,
    const std::function<void(const ModelDownloadProgress&)>& progress_cb = nullptr,
    bool                                                     clean_cache = true);

// Deletes installed GGUF file(s) for `model_id` from `models_dir`, removes its entry from `manifest.json`,
// and returns total bytes freed on disk.
uint64_t delete_catalog_model(
    const std::filesystem::path& models_dir,
    const std::string&           model_id,
    const std::filesystem::path& explicit_catalog = {});

} // namespace stem
