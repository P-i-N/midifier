#pragma once

#include "ggml.h"
#include "nlohmann/json.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace stem {

// ============================================================================
// Declarative Model Catalog (`models_catalog.json`)
// ============================================================================

struct ModelFileSpec {
    std::string role;     // "checkpoint", "encoder", "separator"
    std::string stems;    // Optional CSV for Stem Fission separator submodels
    std::string filename; // Local cache filename inside temp staging dir
    std::string url;
};

struct StemFissionEncMeta {
    int dim             = 1024;
    int depth           = 24;
    int heads           = 16;
    int loudest_channel = 0;
};

struct StemFissionSepMeta {
    int         stems             = 4;
    int         dim               = 384;
    int         heads             = 6;
    int         bands             = 128;
    int         spectral_dim      = 128;
    int         spectral_heads    = 4;
    int         feature_layers    = 25;
    int         refinement_passes = 0;
    std::string strides           = "1,2,4,8,8,4,2,1";
    int         conv_kernel       = 9;
    int         value_gain        = 1;
    int         band_bias         = 0;
};

struct StemFissionCatalogMeta {
    std::string        variant;
    std::string        residual;
    int                extend_edges = 1;
    StemFissionEncMeta enc;
    StemFissionSepMeta sep;
};

struct ModelCatalogEntry {
    std::string                          id;
    std::string                          manifest_role;
    std::string                          name;
    std::string                          description;
    std::string                          license;
    std::string                          converter; // beat_this | htdemucs | deformer | roformer | stem_fission | direct_gguf
    bool                                 required = false;
    std::string                          default_quant; // "f16" | "q8_0" | "q4_0"
    std::vector<std::string>             supported_quants;
    std::string                          gguf_template; // e.g. "stem-fission-v1-small-{quant}.gguf"
    int                                  approx_download_mib = 0;
    std::unordered_map<std::string, int> approx_gguf_mib;
    std::vector<ModelFileSpec>           files;
    StemFissionCatalogMeta               fission;

    std::string gguf_filename_for_quant(const std::string& quant) const;
    int         approx_gguf_mib_for_quant(const std::string& quant) const;
    bool        supports_quant(const std::string& quant) const;
};

// Built-in default JSON catalog string (always available even when no external file exists).
const char* default_models_catalog_json();

// Locate an optional override `models_catalog.json` (explicit -> models_dir -> exe_dir -> cwd).
std::filesystem::path find_models_catalog_file(
    const std::filesystem::path& explicit_catalog = {},
    const std::filesystem::path& models_dir       = {});

// Parse a catalog JSON string into typed entries.
std::vector<ModelCatalogEntry> parse_model_catalog_json(const std::string& json_text);

// Load model catalog from `explicit_catalog` or auto-discovered `models_catalog.json`,
// falling back to the embedded default catalog if no file is present on disk.
std::vector<ModelCatalogEntry> load_model_catalog(
    const std::filesystem::path& explicit_catalog = {},
    const std::filesystem::path& models_dir       = {},
    std::filesystem::path*       loaded_from_out  = nullptr);

// Parse quantization label ("f32", "f16", "q8_0", "q4_0") into ggml_type.
ggml_type   parse_quant_ggml_type(const std::string& quant);
std::string quant_label_upper(const std::string& quant);

// Inspect an existing GGUF file header (without loading weights) to identify its dominant weight quant ("f16", "q8_0", "q4_0", "f32").
std::string inspect_gguf_quant_label(const std::filesystem::path& gguf_path);

// Compute lowercase hex SHA-256 of any file on disk (streaming 1 MiB chunks).
std::string sha256_file_hex(const std::filesystem::path& path);

// ============================================================================
// Native C++ GGUF v3 Writer & Multi-Threaded Quantizer (F32 / F16 / Q8_0 / Q4_0)
// ============================================================================

class GgufFileWriter {
public:
    explicit GgufFileWriter(const std::string& architecture, uint32_t alignment = 32);

    void add_string(const std::string& key, const std::string& value);
    void add_uint32(const std::string& key, uint32_t value);
    void add_int32(const std::string& key, int32_t value);
    void add_float32(const std::string& key, float value);
    void add_bool(const std::string& key, bool value);
    void add_string_array(const std::string& key, const std::vector<std::string>& values);

    // Add a row-major float32 tensor (PyTorch/NumPy shape order: shape[0]=outermost, shape.back()=innermost/ne[0]).
    // Immediately converts/quantizes into compact bytes so caller float buffers can be freed right away.
    void add_tensor_f32(
        const std::string&          name,
        const std::vector<int64_t>& shape_row_major,
        const float*                data,
        ggml_type                   target_type = GGML_TYPE_F32);

    // Atomically write GGUF v3 file (`*.tmp` -> rename) with 32-byte aligned tensor payloads.
    void write_file(const std::filesystem::path& output_path) const;

    size_t tensor_count() const { return tensors_.size(); }

private:
    struct KvEntry {
        std::string              key;
        uint32_t                 vtype = 0; // GGUF_TYPE_*
        uint32_t                 u32   = 0;
        int32_t                  i32   = 0;
        float                    f32   = 0.0f;
        bool                     b     = false;
        std::string              str;
        std::vector<std::string> str_arr;
    };

    struct PendingTensor {
        std::string          name;
        std::vector<int64_t> shape_row_major;
        ggml_type            type = GGML_TYPE_F32;
        std::vector<uint8_t> payload;
    };

    uint32_t                   alignment_ = 32;
    std::vector<KvEntry>       kv_;
    std::vector<PendingTensor> tensors_;
};

// ============================================================================
// Unpacked PyTorch Checkpoint Reader (Zero-NumPy JSON Index + Raw Storage Blobs)
// ============================================================================

struct UnpackedTensorDesc {
    std::string          storage_key;
    std::string          dtype; // f32, f16, bf16, f64, i64, i32, i16, i8, u8, bool
    int64_t              offset = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
};

struct LoadedFloatTensor {
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

class UnpackedCheckpoint {
public:
    explicit UnpackedCheckpoint(const std::filesystem::path& unpack_dir);

    const nlohmann::json& config() const { return config_; }
    const nlohmann::json& kwargs() const { return kwargs_; }

    bool                                                           has_tensor(const std::string& key) const;
    const std::unordered_map<std::string, UnpackedTensorDesc>&     tensors() const { return tensors_; }
    std::vector<std::string>                                       sorted_keys() const;

    // Stream-read and decode a single tensor from `<unpack_dir>/data/<storage_key>` into contiguous float32.
    LoadedFloatTensor read_tensor_f32(const std::string& key) const;

private:
    std::filesystem::path                               dir_;
    nlohmann::json                                      config_;
    nlohmann::json                                      kwargs_;
    std::unordered_map<std::string, UnpackedTensorDesc> tensors_;
};

// ============================================================================
// Per-Architecture Native C++ GGUF Converters & Atomic Manifest Updater
// ============================================================================

using ConvertProgressCallback = std::function<void(float fraction, const std::string& detail)>;

void convert_beat_this_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type  = GGML_TYPE_F16,
    const std::atomic<bool>*       cancel_flag = nullptr,
    const ConvertProgressCallback& progress_cb = nullptr);

void convert_htdemucs_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type  = GGML_TYPE_F16,
    const std::atomic<bool>*       cancel_flag = nullptr,
    const ConvertProgressCallback& progress_cb = nullptr);

void convert_deformer_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type  = GGML_TYPE_F16,
    const std::atomic<bool>*       cancel_flag = nullptr,
    const ConvertProgressCallback& progress_cb = nullptr);

void convert_roformer_unpacked(
    const std::filesystem::path&   unpack_dir,
    const std::filesystem::path&   output_gguf,
    ggml_type                      quant_type  = GGML_TYPE_F16,
    const std::atomic<bool>*       cancel_flag = nullptr,
    const ConvertProgressCallback& progress_cb = nullptr);

// For Stem Fission, `acquire_unpack_dir(file_index)` returns the directory containing `index.json` + `data/`
// for `entry.files[file_index]` (index 0 = encoder, 1..N = separator submodels), and `release_unpack_dir`
// is called immediately after that checkpoint is quantized into the writer so temp disk & RAM stay minimal.
void convert_stem_fission_unpacked(
    const ModelCatalogEntry&                                    entry,
    const std::function<std::filesystem::path(size_t file_idx)>& acquire_unpack_dir,
    const std::function<void(size_t file_idx)>&                 release_unpack_dir,
    const std::filesystem::path&                                output_gguf,
    ggml_type                                                   quant_type  = GGML_TYPE_Q8_0,
    const std::atomic<bool>*                                    cancel_flag = nullptr,
    const ConvertProgressCallback&                              progress_cb = nullptr);

// Atomically update `<models_dir>/manifest.json` after installing or deleting a catalog model.
void upsert_manifest_model_entry(
    const std::filesystem::path& models_dir,
    const ModelCatalogEntry&     entry,
    const std::filesystem::path& installed_gguf_path);

void remove_manifest_model_entry(
    const std::filesystem::path& models_dir,
    const std::string&           manifest_role);

} // namespace stem
