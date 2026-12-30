#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>

namespace stem {

struct PythonRuntimeStatus {
    bool                  available       = false; // Python 3.10+ (or uv) found
    bool                  has_numpy       = false; // NumPy importable (or auto-provisioned via uv)
    bool                  using_uv        = false; // True when launching via `uv run`
    std::filesystem::path executable_path;
    std::string           version_text;
    std::string           error_message;

    bool ready() const { return available && has_numpy && !executable_path.empty(); }
};

struct ModelSetupStatus {
    bool                  models_ready = false;
    std::filesystem::path resolved_models_dir;
    std::filesystem::path target_models_dir;
    std::filesystem::path downloader_script_path;
    PythonRuntimeStatus   python;
    std::string           error_message; // Populated if models missing AND cannot auto-download
};

struct ModelDownloadProgress {
    float       overall_fraction = 0.0f; // 0..1 across all models
    int         model_index      = 0;    // 1..model_total
    int         model_total      = 4;
    std::string stage;                   // Short headline (e.g. "Downloading Models (2/4)")
    std::string detail;                  // Current download / conversion detail
    std::string log_line;                // Raw output line from download_models.py
};

// Returns the directory containing the currently running binary (best-effort cross-platform).
std::filesystem::path current_executable_dir();

// Returns the default directory where first-run models should be installed if none are found.
std::filesystem::path default_models_install_dir(const std::filesystem::path& models_dir_override = {});

// Locates `download_models.py` next to the running binary first, falling back to `scripts/download_models.py`.
std::filesystem::path find_model_downloader_script(const std::filesystem::path& explicit_script = {});

// Probes for Python 3.10+ with NumPy (or `uv` for PEP 723 auto-provisioning).
// When `explicit_python` is non-empty or `allow_system_search == false`, only checks `explicit_python`.
PythonRuntimeStatus detect_python_for_models(
    const std::filesystem::path& explicit_python     = {},
    bool                         allow_system_search = true);

// Inspects whether offline GGUF models are available, and if not, whether `download_models.py` + Python are ready.
ModelSetupStatus inspect_model_setup(
    const std::filesystem::path& models_dir_override = {},
    const std::filesystem::path& explicit_python     = {},
    const std::filesystem::path& explicit_script     = {},
    bool                         allow_system_python = true);

// Runs `download_models.py` to download & convert all required models into `setup.target_models_dir`.
// Streams live progress via `progress_cb`, supports cancellation via `cancel_flag` (throws PipelineCancelledException),
// and returns the verified models directory containing `manifest.json`.
std::filesystem::path run_model_downloader_script(
    const ModelSetupStatus&                                setup,
    const std::atomic<bool>*                               cancel_flag   = nullptr,
    const std::function<void(const ModelDownloadProgress&)>& progress_cb = nullptr,
    bool                                                   clean_cache   = true,
    const std::string&                                     models_subset = {});

} // namespace stem
