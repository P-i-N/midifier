#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace stem {

class VulkanEngine {
public:
    explicit VulkanEngine(int vk_device_index = 0, bool force_cpu = false);
    ~VulkanEngine();

    VulkanEngine(const VulkanEngine&)            = delete;
    VulkanEngine& operator=(const VulkanEngine&) = delete;

    ggml_backend_t             backend() const { return backend_; }
    ggml_backend_buffer_type_t buffer_type() const { return ggml_backend_get_default_buffer_type(backend_); }
    bool                       is_vulkan() const { return is_vulkan_; }
    const std::string&         device_name() const { return device_name_; }
    size_t                     vram_total_bytes() const { return vram_total_; }
    size_t                     vram_free_bytes() const;

    // Allocate and execute a computation graph strictly on this backend (pure Vulkan by default).
    void compute(ggml_cgraph* graph) const;
    // Execute a graph that was already allocated via an external `ggml_gallocr_t` (avoids vkAllocateMemory churn!).
    void compute_allocated(ggml_cgraph* graph) const;

private:
    ggml_backend_t backend_      = nullptr;
    bool           is_vulkan_    = false;
    int            device_index_ = 0;
    std::string    device_name_;
    size_t         vram_total_ = 0;
};

class GgufWeightStore {
public:
    GgufWeightStore() = default;
    ~GgufWeightStore();

    GgufWeightStore(const GgufWeightStore&)            = delete;
    GgufWeightStore& operator=(const GgufWeightStore&) = delete;

    // Load GGUF metadata & tensor descriptors into host RAM, and optionally upload weights to backend VRAM.
    // If `promote_quant_to_f16_prefix` is non-empty and uploading to Vulkan, 2D quantized weights matching
    // that prefix are promoted to F16 in VRAM to unlock RDNA3/Vulkan FP16 cooperative-matrix tensor cores!
    void load(
        const std::filesystem::path& path,
        const VulkanEngine*          engine_for_upload          = nullptr,
        int                          extra_tensors              = 128,
        const std::string&           promote_quant_to_f16_prefix = {});

    bool        has_key(const std::string& key) const;
    uint32_t    get_u32(const std::string& key, uint32_t fallback = 0) const;
    int32_t     get_i32(const std::string& key, int32_t fallback = 0) const;
    float       get_f32(const std::string& key, float fallback = 0.0f) const;
    std::string get_str(const std::string& key, const std::string& fallback = "") const;

    bool         has_tensor(const std::string& name) const;
    ggml_tensor* tensor(const std::string& name) const;

    // Read any tensor from the GGUF file converted to host float32 (useful for embedded DSP filterbanks).
    std::vector<float> read_tensor_f32(const std::string& name) const;

    // Releases raw host GGUF bytes after VRAM upload & host DSP extraction (frees 400 MB - 1.1 GB RAM!).
    void release_host_file_bytes();

    // Register & upload a derived F32 constant tensor into a dedicated auxiliary device buffer.
    ggml_tensor* add_constant_f32(
        const VulkanEngine&       engine,
        const std::string&        name,
        const std::vector<int64_t>& ne,
        const std::vector<float>& data);

private:
    std::filesystem::path                       path_;
    gguf_context*                               gguf_        = nullptr;
    ggml_context*                               weights_ctx_ = nullptr;
    ggml_backend_buffer_t                       weights_buf_ = nullptr;
    std::vector<ggml_context*>                  aux_ctxs_;
    std::vector<ggml_backend_buffer_t>          aux_bufs_;
    std::unordered_map<std::string, ggml_tensor*> tensors_;
    std::vector<uint8_t>                        file_bytes_;
};

// Build an interleaved pair-rotation swap matrix R_swap [head_dim, head_dim] such that
// ggml_mul_mat(ctx, R_swap, x) maps (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...).
std::vector<float> make_rope_swap_matrix(int head_dim);

// Expand [seq_len, head_dim/2] half-dim cos/sin tables into repeated-pair [seq_len, head_dim] layout.
std::vector<float> expand_rope_pairs(const std::vector<float>& half_table, int seq_len, int half_dim);

} // namespace stem
