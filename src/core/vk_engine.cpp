#include "core/vk_engine.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace stem {

VulkanEngine::VulkanEngine(int vk_device_index, bool force_cpu) : device_index_(vk_device_index) {
    if (!force_cpu) {
        const int n_vk = ggml_backend_vk_get_device_count();
        if (n_vk <= 0) {
            throw std::runtime_error("No Vulkan compute devices detected by ggml-vulkan");
        }
        if (vk_device_index < 0 || vk_device_index >= n_vk) {
            throw std::runtime_error("Requested Vulkan device index out of range");
        }
        backend_ = ggml_backend_vk_init(static_cast<size_t>(vk_device_index));
        if (!backend_) {
            throw std::runtime_error("ggml_backend_vk_init failed");
        }
        is_vulkan_ = true;
        char desc[256]{};
        ggml_backend_vk_get_device_description(vk_device_index, desc, sizeof(desc));
        device_name_ = desc;
        size_t free_b = 0;
        ggml_backend_vk_get_device_memory(vk_device_index, &free_b, &vram_total_);
    } else {
        backend_ = ggml_backend_cpu_init();
        if (!backend_) {
            throw std::runtime_error("ggml_backend_cpu_init failed");
        }
        ggml_backend_cpu_set_n_threads(backend_, 6);
        is_vulkan_   = false;
        device_name_ = "CPU";
    }
}

VulkanEngine::~VulkanEngine() {
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
}

size_t VulkanEngine::vram_free_bytes() const {
    if (!is_vulkan_) return 0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_vk_get_device_memory(device_index_, &free_b, &total_b);
    return free_b;
}

void VulkanEngine::compute(ggml_cgraph* graph) const {
    ggml_gallocr_t allocr = ggml_gallocr_new(buffer_type());
    if (!allocr) {
        throw std::runtime_error("Failed to create ggml_gallocr on backend");
    }
    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        ggml_gallocr_free(allocr);
        throw std::runtime_error("ggml_gallocr_alloc_graph failed");
    }
    const ggml_status st = ggml_backend_graph_compute(backend_, graph);
    ggml_gallocr_free(allocr);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml_backend_graph_compute failed with status " + std::to_string(static_cast<int>(st)));
    }
}

void VulkanEngine::compute_allocated(ggml_cgraph* graph) const {
    const ggml_status st = ggml_backend_graph_compute(backend_, graph);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml_backend_graph_compute failed with status " + std::to_string(static_cast<int>(st)));
    }
}

GgufWeightStore::~GgufWeightStore() {
    for (auto* b : aux_bufs_) {
        if (b) ggml_backend_buffer_free(b);
    }
    for (auto* c : aux_ctxs_) {
        if (c) ggml_free(c);
    }
    if (weights_buf_) ggml_backend_buffer_free(weights_buf_);
    if (weights_ctx_) ggml_free(weights_ctx_);
    if (gguf_) gguf_free(gguf_);
}

void GgufWeightStore::load(
    const std::filesystem::path& path,
    const VulkanEngine*          engine_for_upload,
    int                          extra_tensors,
    const std::string&           promote_quant_to_f16_prefix) {
    path_ = path;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open GGUF file: " + path.string());
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    file_bytes_.resize(sz);
    if (!ifs.read(reinterpret_cast<char*>(file_bytes_.data()), static_cast<std::streamsize>(sz))) {
        throw std::runtime_error("Failed reading GGUF bytes: " + path.string());
    }

    ggml_context* meta_ctx = nullptr;
    gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx      = &meta_ctx;

    gguf_ = gguf_init_from_buffer(file_bytes_.data(), file_bytes_.size(), gparams);
    if (!gguf_ || !meta_ctx) {
        throw std::runtime_error("gguf_init_from_buffer failed for: " + path.string());
    }
    weights_ctx_ = meta_ctx;
    (void)extra_tensors;

    const int64_t n_tensors = gguf_get_n_tensors(gguf_);
    // Promote 3D/4D F16 tensors (Conv1d/Conv2d kernels & 4D affine broadcasts) to F32 in VRAM
    // so ggml_conv_2d's internal ggml_mul_mat(im2col_f16, kernel) always has src1 == F32,
    // while keeping large 2D Linear transformer matrices in native F16 for RDNA3 WMMA speed.
    ggml_init_params promoted_ip{};
    promoted_ip.mem_size   = ggml_tensor_overhead() * static_cast<size_t>(std::max<int64_t>(1, n_tensors) + 4);
    promoted_ip.mem_buffer = nullptr;
    promoted_ip.no_alloc   = true;
    ggml_context* upload_ctx = ggml_init(promoted_ip);
    aux_ctxs_.push_back(upload_ctx);

    enum class UploadCast : int { None = 0, F16ToF32 = 1, QuantToF16 = 2 };
    struct UploadPlan {
        std::string  name;
        ggml_tensor* meta_t   = nullptr;
        ggml_tensor* device_t = nullptr;
        size_t       file_off = 0;
        UploadCast   cast     = UploadCast::None;
    };
    std::vector<UploadPlan> plans;
    plans.reserve(static_cast<size_t>(n_tensors));
    const size_t data_base = gguf_get_data_offset(gguf_);
    const bool allow_q2f16 = (engine_for_upload != nullptr && engine_for_upload->is_vulkan() &&
                              !promote_quant_to_f16_prefix.empty());

    auto ends_with = [](const std::string& s, const char* suf) {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tname  = gguf_get_tensor_name(gguf_, i);
        ggml_tensor* mt    = ggml_get_tensor(weights_ctx_, tname);
        if (!mt) continue;
        const std::string sname(tname);
        const int nd       = ggml_n_dims(mt);
        // Keep 4D FlashAttention bias masks (`.bias` / `.ab`) in native F16 so ggml_flash_attn_ext needs zero F32->F16 casts!
        const bool is_fa_mask = ends_with(sname, ".bias") || ends_with(sname, ".ab");
        const bool promote_3d = (mt->type == GGML_TYPE_F16 && nd >= 3 && !is_fa_mask);
        const bool promote_q  = allow_q2f16 && (nd == 2) && ggml_is_quantized(mt->type) &&
                                sname.rfind(promote_quant_to_f16_prefix, 0) == 0;
        UploadCast ucast = UploadCast::None;
        ggml_type  dt    = mt->type;
        if (promote_3d) {
            dt    = GGML_TYPE_F32;
            ucast = UploadCast::F16ToF32;
        } else if (promote_q) {
            dt    = GGML_TYPE_F16;
            ucast = UploadCast::QuantToF16;
        }
        ggml_tensor* dev_t = ggml_new_tensor(upload_ctx, dt, nd, mt->ne);
        ggml_set_name(dev_t, tname);
        tensors_[tname] = dev_t;
        plans.push_back({sname, mt, dev_t, data_base + gguf_get_tensor_offset(gguf_, i), ucast});
    }

    if (engine_for_upload && !plans.empty()) {
        weights_buf_ = ggml_backend_alloc_ctx_tensors(upload_ctx, engine_for_upload->backend());
        if (!weights_buf_) {
            throw std::runtime_error("Failed allocating Vulkan VRAM buffer for GGUF weights: " + path.string());
        }
        ggml_backend_buffer_set_usage(weights_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float>       tmp_f32;
        std::vector<ggml_fp16_t> tmp_f16;
        for (const auto& pl : plans) {
            const size_t raw_bytes = ggml_nbytes(pl.meta_t);
            if (pl.file_off + raw_bytes > file_bytes_.size()) {
                throw std::runtime_error("Truncated tensor payload in GGUF: " + pl.name);
            }
            if (pl.cast == UploadCast::None) {
                ggml_backend_tensor_set(pl.device_t, file_bytes_.data() + pl.file_off, 0, raw_bytes);
            } else if (pl.cast == UploadCast::F16ToF32) {
                const int64_t elems = ggml_nelements(pl.meta_t);
                tmp_f32.resize(static_cast<size_t>(elems));
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(file_bytes_.data() + pl.file_off), tmp_f32.data(), elems);
                ggml_backend_tensor_set(pl.device_t, tmp_f32.data(), 0, tmp_f32.size() * sizeof(float));
            } else if (pl.cast == UploadCast::QuantToF16) {
                const int64_t elems = ggml_nelements(pl.meta_t);
                const auto* traits  = ggml_get_type_traits(pl.meta_t->type);
                if (!traits || !traits->to_float) {
                    throw std::runtime_error("Unsupported dequantization type for F16 promotion: " + pl.name);
                }
                tmp_f32.resize(static_cast<size_t>(elems));
                tmp_f16.resize(static_cast<size_t>(elems));
                traits->to_float(file_bytes_.data() + pl.file_off, tmp_f32.data(), elems);
                ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), elems);
                ggml_backend_tensor_set(pl.device_t, tmp_f16.data(), 0, tmp_f16.size() * sizeof(ggml_fp16_t));
            }
        }
    }
}

void GgufWeightStore::release_host_file_bytes() {
    std::vector<uint8_t>().swap(file_bytes_);
}

bool GgufWeightStore::has_key(const std::string& key) const {
    return gguf_ && gguf_find_key(gguf_, key.c_str()) >= 0;
}

uint32_t GgufWeightStore::get_u32(const std::string& key, uint32_t fallback) const {
    if (!gguf_) return fallback;
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf_, id);
        case GGUF_TYPE_INT32:  return static_cast<uint32_t>(gguf_get_val_i32(gguf_, id));
        case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(gguf_, id));
        case GGUF_TYPE_INT64:  return static_cast<uint32_t>(gguf_get_val_i64(gguf_, id));
        default:               return fallback;
    }
}

int32_t GgufWeightStore::get_i32(const std::string& key, int32_t fallback) const {
    if (!gguf_) return fallback;
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(gguf_, id);
        case GGUF_TYPE_UINT32: return static_cast<int32_t>(gguf_get_val_u32(gguf_, id));
        case GGUF_TYPE_INT64:  return static_cast<int32_t>(gguf_get_val_i64(gguf_, id));
        case GGUF_TYPE_UINT64: return static_cast<int32_t>(gguf_get_val_u64(gguf_, id));
        default:               return fallback;
    }
}

float GgufWeightStore::get_f32(const std::string& key, float fallback) const {
    if (!gguf_) return fallback;
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gguf_, id);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(gguf_, id));
        default:                return fallback;
    }
}

std::string GgufWeightStore::get_str(const std::string& key, const std::string& fallback) const {
    if (!gguf_) return fallback;
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    return id >= 0 ? std::string(gguf_get_val_str(gguf_, id)) : fallback;
}

bool GgufWeightStore::has_tensor(const std::string& name) const {
    return tensors_.contains(name);
}

ggml_tensor* GgufWeightStore::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing required tensor '" + name + "' in " + path_.string());
    }
    return it->second;
}

std::vector<float> GgufWeightStore::read_tensor_f32(const std::string& name) const {
    if (!gguf_) throw std::runtime_error("GGUF not loaded");
    const int64_t tid = gguf_find_tensor(gguf_, name.c_str());
    if (tid < 0) {
        throw std::runtime_error("Tensor not found in GGUF: " + name);
    }
    ggml_tensor* t      = ggml_get_tensor(weights_ctx_, name.c_str());
    if (!t) throw std::runtime_error("Meta tensor missing in weights_ctx_: " + name);
    const int64_t elems = ggml_nelements(t);
    const size_t off    = gguf_get_data_offset(gguf_) + gguf_get_tensor_offset(gguf_, tid);
    const uint8_t* src  = file_bytes_.data() + off;

    std::vector<float> out(static_cast<size_t>(elems));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, static_cast<size_t>(elems) * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(src), out.data(), elems);
    } else {
        const auto* traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("Unsupported dequantization type in read_tensor_f32 for " + name);
        }
        traits->to_float(src, out.data(), elems);
    }
    return out;
}

ggml_tensor* GgufWeightStore::add_constant_f32(
    const VulkanEngine&         engine,
    const std::string&          name,
    const std::vector<int64_t>& ne,
    const std::vector<float>&   data) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 4;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* actx = ggml_init(ip);
    if (!actx) throw std::runtime_error("ggml_init failed for constant tensor " + name);
    aux_ctxs_.push_back(actx);

    ggml_tensor* t = nullptr;
    if (ne.size() == 1) t = ggml_new_tensor_1d(actx, GGML_TYPE_F32, ne[0]);
    else if (ne.size() == 2) t = ggml_new_tensor_2d(actx, GGML_TYPE_F32, ne[0], ne[1]);
    else if (ne.size() == 3) t = ggml_new_tensor_3d(actx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
    else if (ne.size() == 4) t = ggml_new_tensor_4d(actx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
    else throw std::runtime_error("Invalid tensor rank for constant " + name);

    ggml_set_name(t, name.c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(actx, engine.backend());
    if (!buf) throw std::runtime_error("Failed allocating device constant buffer for " + name);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    aux_bufs_.push_back(buf);

    if (data.size() * sizeof(float) != ggml_nbytes(t)) {
        throw std::runtime_error("Size mismatch uploading constant tensor " + name);
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    tensors_[name] = t;
    return t;
}

std::vector<float> make_rope_swap_matrix(int head_dim) {
    std::vector<float> mat(static_cast<size_t>(head_dim * head_dim), 0.0f);
    for (int i = 0; i < head_dim; i += 2) {
        // Row i: -x_{i+1}; Row i+1: +x_i
        mat[static_cast<size_t>(i * head_dim + (i + 1))] = -1.0f;
        mat[static_cast<size_t>((i + 1) * head_dim + i)] = +1.0f;
    }
    return mat;
}

std::vector<float> expand_rope_pairs(const std::vector<float>& half_table, int seq_len, int half_dim) {
    std::vector<float> out(static_cast<size_t>(seq_len * half_dim * 2));
    for (int t = 0; t < seq_len; ++t) {
        for (int i = 0; i < half_dim; ++i) {
            const float v = half_table[static_cast<size_t>(t * half_dim + i)];
            out[static_cast<size_t>(t * (half_dim * 2) + 2 * i)]     = v;
            out[static_cast<size_t>(t * (half_dim * 2) + 2 * i + 1)] = v;
        }
    }
    return out;
}

} // namespace stem
