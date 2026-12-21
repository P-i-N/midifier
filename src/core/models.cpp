#include "core/models.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/postprocess.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <stdexcept>
#include <thread>

namespace midifier {

namespace {

// Specify which old ggml axis [0..3] becomes new ne[0], ne[1], ne[2], ne[3] (view only, zero copy).
ggml_tensor* permute_view(ggml_context* ctx, ggml_tensor* a, int s0, int s1, int s2, int s3) {
    int dst[4]{};
    dst[s0] = 0;
    dst[s1] = 1;
    dst[s2] = 2;
    dst[s3] = 3;
    return ggml_permute(ctx, a, dst[0], dst[1], dst[2], dst[3]);
}

// Same as permute_view, materialized into a contiguous tensor.
ggml_tensor* permute_to(ggml_context* ctx, ggml_tensor* a, int s0, int s1, int s2, int s3) {
    return ggml_cont(ctx, permute_view(ctx, a, s0, s1, s2, s3));
}

ggml_tensor* linear_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (b) {
        // Pass 1D bias directly (no intermediate VIEW node) so Vulkan fuses MUL_MAT + ADD (+ GELU/RES)
        y = ggml_add(ctx, y, b);
    }
    return y;
}

ggml_tensor* add_conv2d_bias(ggml_context* ctx, ggml_tensor* y, ggml_tensor* b) {
    if (!b) return y;
    ggml_tensor* b4 = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
    return ggml_add(ctx, y, b4);
}

ggml_tensor* layer_norm_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps = 1e-5f) {
    ggml_tensor* n = ggml_norm(ctx, x, eps);
    if (w) n = ggml_mul(ctx, n, w);
    if (b) n = ggml_add(ctx, n, b);
    return n;
}

ggml_tensor* rms_norm_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* scale, float eps = 1e-6f) {
    ggml_tensor* n = ggml_rms_norm(ctx, x, eps);
    if (scale) n = ggml_mul(ctx, n, scale);
    return n;
}

// Apply interleaved-pair RoPE using precomputed repeated-pair cos/sin [head_dim, seq_max]
// and constant swap matrix R_swap [head_dim, head_dim] via pure Vulkan MUL_MAT + MUL + ADD.
ggml_tensor* apply_precomputed_rope_vk(
    ggml_context* ctx,
    ggml_tensor*  x, // [head_dim, seq, heads, batch]
    ggml_tensor*  r_swap,
    ggml_tensor*  cos_full,
    ggml_tensor*  sin_full) {
    const int64_t hd  = x->ne[0];
    const int64_t seq = x->ne[1];

    ggml_tensor* c_slice = cos_full;
    ggml_tensor* s_slice = sin_full;
    if (cos_full->ne[1] > seq) {
        c_slice = ggml_cont(ctx, ggml_view_2d(ctx, cos_full, hd, seq, cos_full->nb[1], 0));
        s_slice = ggml_cont(ctx, ggml_view_2d(ctx, sin_full, hd, seq, sin_full->nb[1], 0));
    }
    ggml_tensor* c4    = ggml_reshape_4d(ctx, c_slice, hd, seq, 1, 1);
    ggml_tensor* s4    = ggml_reshape_4d(ctx, s_slice, hd, seq, 1, 1);
    ggml_tensor* x2    = ggml_reshape_2d(ctx, x, hd, ggml_nelements(x) / hd);
    ggml_tensor* x_rot = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, r_swap, x2), x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    return ggml_add(ctx, ggml_mul(ctx, x, c4), ggml_mul(ctx, x_rot, s4));
}

// Fused Vulkan FlashAttention on [head_dim, seq, heads, batch] -> returns [head_dim, heads, seq, batch]!
// Eliminates O(Seq^2) attention matrix VRAM allocation and unlocks RDNA 3 native F16 KHR_coopmat WMMA.
ggml_tensor* flash_attn_vk(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(q->ne[0]));
    ggml_tensor* kf   = k;
    ggml_tensor* vf   = v;
    const bool use_f16 = (q->ne[0] >= 16);
    if (use_f16) {
        if (kf->type != GGML_TYPE_F16) kf = ggml_cast(ctx, kf, GGML_TYPE_F16);
        if (vf->type != GGML_TYPE_F16) vf = ggml_cast(ctx, vf, GGML_TYPE_F16);
    }
    ggml_tensor* out = ggml_flash_attn_ext(ctx, q, kf, vf, nullptr, scale, 0.0f, 0.0f);
    if (use_f16) {
        ggml_prec_set_acc(out, GGML_PREC_F16);
    }
    return out;
}

// Pre-fold BatchNorm (gamma, beta, running_mean, running_var, eps) into (scale, shift) constants on device.
void register_folded_bn(
    GgufWeightStore&    store,
    const VulkanEngine& engine,
    const std::string&  prefix,
    float               eps,
    const std::string&  out_scale_name,
    const std::string&  out_shift_name,
    bool                shape_4d_channel) {
    const auto w    = store.read_tensor_f32(prefix + ".weight");
    const auto b    = store.read_tensor_f32(prefix + ".bias");
    const auto mean = store.read_tensor_f32(prefix + ".running_mean");
    const auto var  = store.read_tensor_f32(prefix + ".running_var");
    const size_t c  = w.size();

    std::vector<float> scale(c), shift(c);
    for (size_t i = 0; i < c; ++i) {
        const float s = w[i] / std::sqrt(var[i] + eps);
        scale[i]      = s;
        shift[i]      = b[i] - mean[i] * s;
    }
    if (shape_4d_channel) {
        store.add_constant_f32(engine, out_scale_name, {1, 1, static_cast<int64_t>(c), 1}, scale);
        store.add_constant_f32(engine, out_shift_name, {1, 1, static_cast<int64_t>(c), 1}, shift);
    } else {
        store.add_constant_f32(engine, out_scale_name, {1, static_cast<int64_t>(c), 1, 1}, scale);
        store.add_constant_f32(engine, out_shift_name, {1, static_cast<int64_t>(c), 1, 1}, shift);
    }
}

void step_gru_1d(
    const float* x_proj_t, // [3*H] = [W_ir*x + b_ir, W_iz*x + b_iz, W_in*x + b_in]
    const float* w_hh,     // [3*H, H] row-major
    const float* b_hh,     // [3*H]
    int          H,
    float*       h_state   // [H] in/out
) {
    auto sigm = [](float v) { return 1.0f / (1.0f + std::exp(-std::clamp(v, -40.0f, 40.0f))); };
    std::vector<float> hh(static_cast<size_t>(3 * H));
    for (int r = 0; r < 3 * H; ++r) {
        const float* row = w_hh + static_cast<size_t>(r * H);
        float acc = b_hh[r];
        for (int c = 0; c < H; ++c) acc += row[c] * h_state[c];
        hh[static_cast<size_t>(r)] = acc;
    }
    for (int i = 0; i < H; ++i) {
        const float r_gate = sigm(x_proj_t[i] + hh[static_cast<size_t>(i)]);
        const float z_gate = sigm(x_proj_t[H + i] + hh[static_cast<size_t>(H + i)]);
        const float n_gate = std::tanh(x_proj_t[2 * H + i] + r_gate * hh[static_cast<size_t>(2 * H + i)]);
        h_state[i]         = (1.0f - z_gate) * n_gate + z_gate * h_state[i];
    }
}

ggml_context* make_graph_ctx(size_t max_nodes = 8192) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (1024 * 1024);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml_init failed for graph context");
    return ctx;
}

ggml_cgraph* make_cgraph(ggml_context* ctx, size_t max_nodes = 8192) {
    return ggml_new_graph_custom(ctx, max_nodes, false);
}

int pick_deformer_num_heads(int dim, int target_hd = 64) {
    int best_h = 1;
    int best_diff = 1000000;
    for (int h = 1; h <= dim; ++h) {
        if (dim % h == 0 && ((dim / h) % 4 == 0)) {
            const int hd = dim / h;
            const int diff = std::abs(hd - target_hd);
            if (diff < best_diff || (diff == best_diff && h > best_h)) {
                best_diff = diff;
                best_h    = h;
            }
        }
    }
    return best_h;
}

} // namespace

// ============================================================================
// 1. BasicPitchBackend (HCQT + 6-layer Conv2D on ggml-vulkan)
// ============================================================================

BasicPitchBackend::BasicPitchBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    is_tiny_ci_ = weights_.has_tensor("conv1.weight") && !weights_.has_tensor("bp.conv_contour1.w");

    if (!is_tiny_ci_) {
        cqt_cos_      = weights_.read_tensor_f32("bp.cqt.cos_kernel");
        cqt_sin_      = weights_.read_tensor_f32("bp.cqt.sin_kernel");
        cqt_bias_     = weights_.read_tensor_f32("bp.cqt.bias");
        cqt_lowpass_  = weights_.read_tensor_f32("bp.cqt.lowpass");
        cqt_sqrt_len_ = weights_.read_tensor_f32("bp.cqt.sqrt_len");
        bn0_scale_    = weights_.read_tensor_f32("bp.bn0.scale").at(0);
        bn0_bias_     = weights_.read_tensor_f32("bp.bn0.bias").at(0);
        work_allocr_  = ggml_gallocr_new(engine_.buffer_type());
    }
}

BasicPitchBackend::~BasicPitchBackend() {
    if (work_allocr_) {
        ggml_gallocr_free(work_allocr_);
        work_allocr_ = nullptr;
    }
}

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>> BasicPitchBackend::eval_tiny_graph(
    const std::vector<float>& input_t_264,
    int                       n_frames) const {
    ggml_context* ctx = make_graph_ctx(512);
    ggml_cgraph* gf   = make_cgraph(ctx);

    // Input [B=1, C=1, T, F=264] -> ggml ne = [264, T, 1, 1]
    ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 264, n_frames, 1, 1);
    ggml_set_input(inp);

    ggml_tensor* h = add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("conv1.weight"), inp, 1, 1, 1, 1, 1, 1), weights_.tensor("conv1.bias"));
    h = ggml_group_norm(ctx, h, 4, 1e-5f);
    h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, weights_.tensor("gn1.weight"), 1, 1, h->ne[2], 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, weights_.tensor("gn1.bias"), 1, 1, h->ne[2], 1));
    h = ggml_relu(ctx, h);

    h = add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("conv2.weight"), h, 1, 1, 1, 1, 1, 1), weights_.tensor("conv2.bias"));
    h = ggml_relu(ctx, h);

    ggml_tensor* contour = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("contour_head.weight"), h, 1, 1, 0, 0, 1, 1), weights_.tensor("contour_head.bias")));
    ggml_tensor* frame = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("note_head.weight"), h, 3, 1, 0, 1, 1, 1), weights_.tensor("note_head.bias")));
    ggml_tensor* onset = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("onset_head.weight"), h, 3, 1, 0, 1, 1, 1), weights_.tensor("onset_head.bias")));

    ggml_set_output(contour);
    ggml_set_output(frame);
    ggml_set_output(onset);
    ggml_build_forward_expand(gf, contour);
    ggml_build_forward_expand(gf, frame);
    ggml_build_forward_expand(gf, onset);

    ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_tensor_set(inp, input_t_264.data(), 0, ggml_nbytes(inp));
    ggml_backend_graph_compute(engine_.backend(), gf);

    std::vector<float> out_onset(static_cast<size_t>(n_frames * 88));
    std::vector<float> out_frame(static_cast<size_t>(n_frames * 88));
    std::vector<float> out_contour(static_cast<size_t>(n_frames * 264));
    ggml_backend_tensor_get(onset, out_onset.data(), 0, ggml_nbytes(onset));
    ggml_backend_tensor_get(frame, out_frame.data(), 0, ggml_nbytes(frame));
    ggml_backend_tensor_get(contour, out_contour.data(), 0, ggml_nbytes(contour));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return {out_onset, out_frame, out_contour};
}

std::vector<float> BasicPitchBackend::compute_hcqt_window(const float* audio_43844) const {
    constexpr int kWinSamples = 43844;
    constexpr int kFrames     = 172;
    constexpr int kOctBins    = 36;
    constexpr int kTotalRaw   = 9 * kOctBins; // 324
    constexpr int kKeepBins   = 309;          // last 309 bins of 324

    std::vector<float> sig(audio_43844, audio_43844 + kWinSamples);
    // Raw CQT real/imag [kTotalRaw, kFrames]
    std::vector<float> raw_re(kTotalRaw * kFrames, 0.0f);
    std::vector<float> raw_im(kTotalRaw * kFrames, 0.0f);

    for (int oct = 0; oct < 9; ++oct) {
        const int hop   = 256 >> oct;
        const int n_sig = static_cast<int>(sig.size());

        // Reflection pad by 128 on both sides
        std::vector<float> refl(static_cast<size_t>(n_sig + 256), 0.0f);
        if (n_sig > 0) {
            std::memcpy(refl.data() + 128, sig.data(), static_cast<size_t>(n_sig) * sizeof(float));
        }
        if (n_sig > 1) {
            for (int p = 0; p < 128; ++p) {
                refl[static_cast<size_t>(127 - p)]         = sig[static_cast<size_t>(std::min(n_sig - 1, p + 1))];
                refl[static_cast<size_t>(128 + n_sig + p)] = sig[static_cast<size_t>(std::max(0, n_sig - 2 - p))];
            }
        }

        // oct=0 is highest octave -> placed at bin base (8 - oct) * 36
        const int bin_base = (8 - oct) * kOctBins;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int b = 0; b < kOctBins; ++b) {
            const float* kc  = cqt_cos_.data() + static_cast<size_t>(b * 256);
            const float* ks  = cqt_sin_.data() + static_cast<size_t>(b * 256);
            const float bias = cqt_bias_[static_cast<size_t>(b)];
            for (int t = 0; t < kFrames; ++t) {
                const float* xp = refl.data() + static_cast<size_t>(t * hop);
                float rc        = bias;
                float rs        = bias;
                for (int k = 0; k < 256; ++k) {
                    rc += xp[k] * kc[k];
                    rs += xp[k] * ks[k];
                }
                raw_re[static_cast<size_t>((bin_base + b) * kFrames + t)] = rc;
                raw_im[static_cast<size_t>((bin_base + b) * kFrames + t)] = -rs;
            }
        }

        if (oct < 8) {
            // Zero-pad by 127 on both sides + stride-2 FIR lowpass
            std::vector<float> zpad(static_cast<size_t>(n_sig + 254), 0.0f);
            if (n_sig > 0) {
                std::memcpy(zpad.data() + 127, sig.data(), static_cast<size_t>(n_sig) * sizeof(float));
            }
            const int n_next = (static_cast<int>(zpad.size()) - 256) / 2 + 1;
            std::vector<float> next_sig(static_cast<size_t>(n_next));
            for (int i = 0; i < n_next; ++i) {
                const float* xp = zpad.data() + static_cast<size_t>(i * 2);
                float acc = 0.0f;
                for (int k = 0; k < 256; ++k) acc += xp[k] * cqt_lowpass_[static_cast<size_t>(k)];
                next_sig[static_cast<size_t>(i)] = acc;
            }
            sig = std::move(next_sig);
        }
    }

    // Slice last 309 bins (drop first 15), scale by sqrt_len, compute 10*log10(mag^2 + 1e-10)
    constexpr int kDrop = kTotalRaw - kKeepBins; // 15
    std::vector<float> db(kFrames * kKeepBins);
    float min_db = 1e30f;
    for (int b = 0; b < kKeepBins; ++b) {
        const float sl = cqt_sqrt_len_[static_cast<size_t>(b)];
        for (int t = 0; t < kFrames; ++t) {
            const float re = raw_re[static_cast<size_t>((b + kDrop) * kFrames + t)] * sl;
            const float im = raw_im[static_cast<size_t>((b + kDrop) * kFrames + t)] * sl;
            const float v  = 10.0f * std::log10(re * re + im * im + 1e-10f);
            db[static_cast<size_t>(t * kKeepBins + b)] = v;
            min_db = std::min(min_db, v);
        }
    }

    float max_sub = 0.0f;
    for (float& v : db) {
        v -= min_db;
        max_sub = std::max(max_sub, v);
    }
    const float inv_max = (max_sub > 0.0f) ? (1.0f / max_sub) : 0.0f;
    for (float& v : db) {
        v = (v * inv_max) * bn0_scale_ + bn0_bias_;
    }

    // 8-harmonic stacking: shifts [-36, 0, +36, +57, +72, +84, +93, +101] -> NCHW [8, 172, 264]
    constexpr std::array<int, 8> kShifts = {-36, 0, 36, 57, 72, 84, 93, 101};
    std::vector<float> hcqt(8 * kFrames * 264, 0.0f);
    for (int ch = 0; ch < 8; ++ch) {
        const int shift = kShifts[static_cast<size_t>(ch)];
        for (int t = 0; t < kFrames; ++t) {
            for (int f = 0; f < 264; ++f) {
                const int src_b = f + shift;
                if (src_b >= 0 && src_b < kKeepBins) {
                    hcqt[static_cast<size_t>((ch * kFrames + t) * 264 + f)] =
                        db[static_cast<size_t>(t * kKeepBins + src_b)];
                }
            }
        }
    }
    return hcqt;
}

void BasicPitchBackend::eval_production_window(
    const std::vector<float>& hcqt_8_172_264,
    std::vector<float>&       out_onset,
    std::vector<float>&       out_frame,
    std::vector<float>&       out_contour) const {
    ggml_context* ctx = make_graph_ctx(512);
    ggml_cgraph* gf   = make_cgraph(ctx);

    // NCHW [1, 8, 172, 264] -> ggml ne = [264, 172, 8, 1]
    ggml_tensor* hcqt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 264, 172, 8, 1);
    ggml_set_input(hcqt);

    // Contour branch: Conv(8->8, k=(3,39), p=(1,19)) -> ReLU -> Conv(8->1, k=(5,5), p=(2,2)) -> Sigmoid
    ggml_tensor* c1 = ggml_relu(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_contour1.w"), hcqt, 1, 1, 19, 1, 1, 1),
        weights_.tensor("bp.conv_contour1.b")));
    ggml_tensor* contour = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_contour2.w"), c1, 1, 1, 2, 2, 1, 1),
        weights_.tensor("bp.conv_contour2.b"))); // [264, 172, 1, 1]

    // Note (frame) branch: Conv(1->32, k=(7,7), s=(1,3), p=(3,2)) -> ReLU -> Conv(32->1, k=(7,3), p=(3,1)) -> Sigmoid
    ggml_tensor* n1 = ggml_relu(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_note1.w"), contour, 3, 1, 2, 3, 1, 1),
        weights_.tensor("bp.conv_note1.b"))); // [88, 172, 32, 1]
    ggml_tensor* frame = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_note2.w"), n1, 1, 1, 1, 3, 1, 1),
        weights_.tensor("bp.conv_note2.b"))); // [88, 172, 1, 1]

    // Onset branch: Conv(8->32, k=(5,5), s=(1,3), p=(2,1)) -> ReLU -> Concat([frame, o1], ch) -> Conv(33->1, 3x3) -> Sigmoid
    ggml_tensor* o1 = ggml_relu(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_onset1.w"), hcqt, 3, 1, 1, 2, 1, 1),
        weights_.tensor("bp.conv_onset1.b"))); // [88, 172, 32, 1]
    ggml_tensor* cat   = ggml_concat(ctx, frame, o1, 2); // [88, 172, 33, 1]
    ggml_tensor* onset = ggml_sigmoid(ctx, add_conv2d_bias(
        ctx,
        ggml_conv_2d(ctx, weights_.tensor("bp.conv_onset2.w"), cat, 1, 1, 1, 1, 1, 1),
        weights_.tensor("bp.conv_onset2.b"))); // [88, 172, 1, 1]

    ggml_set_output(contour);
    ggml_set_output(frame);
    ggml_set_output(onset);
    ggml_build_forward_expand(gf, contour);
    ggml_build_forward_expand(gf, frame);
    ggml_build_forward_expand(gf, onset);

    ggml_gallocr_t allocr = work_allocr_ ? work_allocr_ : ggml_gallocr_new(engine_.buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_tensor_set(hcqt, hcqt_8_172_264.data(), 0, ggml_nbytes(hcqt));
    ggml_backend_graph_compute(engine_.backend(), gf);

    out_onset.resize(172 * 88);
    out_frame.resize(172 * 88);
    out_contour.resize(172 * 264);
    ggml_backend_tensor_get(onset, out_onset.data(), 0, ggml_nbytes(onset));
    ggml_backend_tensor_get(frame, out_frame.data(), 0, ggml_nbytes(frame));
    ggml_backend_tensor_get(contour, out_contour.data(), 0, ggml_nbytes(contour));

    if (!work_allocr_) {
        ggml_gallocr_free(allocr);
    }
    ggml_free(ctx);
}

RawTrackTranscription BasicPitchBackend::transcribe(
    const StereoBuffer& stem_audio,
    StemKind            stem,
    float               onset_threshold,
    float               frame_threshold,
    const JobControl&   ctl) {
    ctl.check_cancelled();
    constexpr int    kBpSr       = 22050;
    constexpr int    kFftHop     = 256;
    constexpr double kAnnotFps   = static_cast<double>(kBpSr) / static_cast<double>(kFftHop);
    constexpr int    kWinSamples = 43844;
    constexpr int    kOverlapFrm = 30;
    constexpr int    kHopSamples = kWinSamples - kOverlapFrm * kFftHop;

    auto mono = stereo_to_mono(stem_audio);
    if (stem_audio.sample_rate != kBpSr) {
        mono = resample_mono(mono, stem_audio.sample_rate, kBpSr);
    }

    RawTrackTranscription tx;
    tx.stem          = stem;
    tx.backend_id    = id();
    tx.frame_rate_hz = kAnnotFps;
    if (mono.empty()) return tx;

    if (is_tiny_ci_) {
        const int n_frm = std::max(16, static_cast<int>(mono.size()) / kFftHop);
        std::vector<float> dummy_in(static_cast<size_t>(n_frm * 264), 0.1f);
        auto [on, fr, co]    = eval_tiny_graph(dummy_in, n_frm);
        tx.n_frames          = n_frm;
        tx.onset_cols        = 88;
        tx.frame_cols        = 88;
        tx.contour_cols      = 264;
        tx.onset_posterior   = std::move(on);
        tx.frame_posterior   = std::move(fr);
        tx.contour_posterior = std::move(co);
    } else {
        const int half_olap = (kOverlapFrm / 2) * kFftHop;
        const int orig_frm  = static_cast<int>((mono.size() + kFftHop - 1) / kFftHop);
        std::vector<float> padded(mono.size() + static_cast<size_t>(2 * half_olap), 0.0f);
        std::copy(mono.begin(), mono.end(), padded.begin() + half_olap);

        const int trim = kOverlapFrm / 2;
        std::vector<float> full_on, full_fr, full_co;
        std::vector<float> chunk(kWinSamples), w_on, w_fr, w_co;

        const size_t total_wins = (padded.size() + static_cast<size_t>(kHopSamples) - 1) / static_cast<size_t>(kHopSamples);
        size_t win_i            = 0;
        for (size_t pos = 0; pos < padded.size(); pos += static_cast<size_t>(kHopSamples)) {
            ctl.check_cancelled();
            std::fill(chunk.begin(), chunk.end(), 0.0f);
            const size_t copy_n = std::min<size_t>(kWinSamples, padded.size() - pos);
            std::copy(padded.begin() + static_cast<ptrdiff_t>(pos),
                      padded.begin() + static_cast<ptrdiff_t>(pos + copy_n),
                      chunk.begin());

            const auto hcqt = compute_hcqt_window(chunk.data());
            eval_production_window(hcqt, w_on, w_fr, w_co);
            ++win_i;
            if (ctl.on_update) {
                char det[128];
                std::snprintf(det, sizeof(det), "%s • CQT + Conv2D window %zu / %zu",
                              stem_spec(stem).display_name, win_i, std::max<size_t>(1, total_wins));
                ctl.on_update(static_cast<float>(win_i) / static_cast<float>(std::max<size_t>(1, total_wins)),
                              std::string("Transcribing ") + stem_spec(stem).display_name,
                              det,
                              false);
            }
            if (ctl.gpu_yield_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
            }

            const int end_f = 172 - trim;
            for (int t = trim; t < end_f; ++t) {
                full_on.insert(full_on.end(), w_on.begin() + t * 88, w_on.begin() + (t + 1) * 88);
                full_fr.insert(full_fr.end(), w_fr.begin() + t * 88, w_fr.begin() + (t + 1) * 88);
                full_co.insert(full_co.end(), w_co.begin() + t * 264, w_co.begin() + (t + 1) * 264);
            }
        }

        const int keep_f = std::min(orig_frm, static_cast<int>(full_on.size() / 88));
        full_on.resize(static_cast<size_t>(keep_f * 88));
        full_fr.resize(static_cast<size_t>(keep_f * 88));
        full_co.resize(static_cast<size_t>(keep_f * 264));

        tx.n_frames          = keep_f;
        tx.onset_cols        = 88;
        tx.frame_cols        = 88;
        tx.contour_cols      = 264;
        tx.onset_posterior   = std::move(full_on);
        tx.frame_posterior   = std::move(full_fr);
        tx.contour_posterior = std::move(full_co);
    }

    const auto& spec = stem_spec(stem);
    std::tie(tx.notes, tx.pitch_bends) = decode_basic_pitch_posteriors(
        tx.onset_posterior,
        tx.frame_posterior,
        tx.contour_posterior,
        tx.n_frames,
        tx.frame_rate_hz,
        onset_threshold,
        frame_threshold,
        40.0f,
        spec.pitch_bend_default,
        spec.pitch_bend_range_semitones);
    return tx;
}

// ============================================================================
// 2. AdtofBackend (Conv2D + BatchNorm + BiGRU Frame_RNN on ggml-vulkan)
// ============================================================================

AdtofBackend::AdtofBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    n_bands_    = static_cast<int>(weights_.get_u32("adtof.n_bands", 84));
    log_fb_     = weights_.read_tensor_f32("dsp.madmom_log_fb");
    is_tiny_ci_ = weights_.has_tensor("conv.weight") && !weights_.has_tensor("cnn_blocks.0.0.weight");

    if (is_tiny_ci_) {
        GruWeightsHost g;
        ggml_tensor* wih = weights_.tensor("gru.weight_ih_l0");
        g.in_size        = static_cast<int>(wih->ne[0]);
        g.hidden_size    = static_cast<int>(wih->ne[1] / 3);
        g.w_ih_fw_vk     = wih;
        g.w_ih_bw_vk     = weights_.tensor("gru.weight_ih_l0_reverse");
        g.w_hh_fw        = weights_.read_tensor_f32("gru.weight_hh_l0");
        g.b_ih_fw        = weights_.read_tensor_f32("gru.bias_ih_l0");
        g.b_hh_fw        = weights_.read_tensor_f32("gru.bias_hh_l0");
        g.w_hh_bw        = weights_.read_tensor_f32("gru.weight_hh_l0_reverse");
        g.b_ih_bw        = weights_.read_tensor_f32("gru.bias_ih_l0_reverse");
        g.b_hh_bw        = weights_.read_tensor_f32("gru.bias_hh_l0_reverse");
        gru_layers_.push_back(std::move(g));
    } else {
        for (const char* bn : {"cnn_blocks.0.2", "cnn_blocks.0.5", "cnn_blocks.1.2", "cnn_blocks.1.5"}) {
            register_folded_bn(weights_, engine_, bn, 1e-3f, std::string(bn) + ".s", std::string(bn) + ".b", true);
        }
        for (int i = 0; i < 3; ++i) {
            const std::string p = "gru_layers." + std::to_string(i);
            GruWeightsHost g;
            ggml_tensor* wih = weights_.tensor(p + ".weight_ih_l0");
            g.in_size        = static_cast<int>(wih->ne[0]);
            g.hidden_size    = static_cast<int>(wih->ne[1] / 3);
            g.w_ih_fw_vk     = wih;
            g.w_ih_bw_vk     = weights_.tensor(p + ".weight_ih_l0_reverse");
            g.w_hh_fw        = weights_.read_tensor_f32(p + ".weight_hh_l0");
            g.b_ih_fw        = weights_.read_tensor_f32(p + ".bias_ih_l0");
            g.b_hh_fw        = weights_.read_tensor_f32(p + ".bias_hh_l0");
            g.w_hh_bw        = weights_.read_tensor_f32(p + ".weight_hh_l0_reverse");
            g.b_ih_bw        = weights_.read_tensor_f32(p + ".bias_ih_l0_reverse");
            g.b_hh_bw        = weights_.read_tensor_f32(p + ".bias_hh_l0_reverse");
            gru_layers_.push_back(std::move(g));
        }
    }
}

std::vector<float> AdtofBackend::eval_frames(const std::vector<float>& log_spec, int n_frames) const {
    // Stage 1: Execute CNN front-end + first BiGRU input projection on Vulkan
    std::vector<float> seq_feats;
    int feat_dim = 0;

    {
        ggml_context* ctx = make_graph_ctx(512);
        ggml_cgraph* gf   = make_cgraph(ctx);

        // Input [1, 1, T, F] -> ne = [F, T, 1, 1]
        ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_bands_, n_frames, 1, 1);
        ggml_set_input(inp);

        ggml_tensor* feat = nullptr;
        if (is_tiny_ci_) {
            ggml_tensor* h = ggml_relu(ctx, add_conv2d_bias(
                ctx, ggml_conv_2d(ctx, weights_.tensor("conv.weight"), inp, 1, 1, 1, 1, 1, 1), weights_.tensor("conv.bias")));
            // PyTorch: h.permute(0, 2, 1, 3).reshape(B, T, 8*F) -> ggml ne = [F, 8, T, 1] -> [8*F, T]
            ggml_tensor* hp   = permute_to(ctx, h, 0, 2, 1, 3);
            ggml_tensor* flat = ggml_reshape_2d(ctx, hp, hp->ne[0] * hp->ne[1], n_frames);
            feat = ggml_relu(ctx, linear_op(ctx, flat, weights_.tensor("proj.weight"), weights_.tensor("proj.bias")));
        } else {
            auto conv_bn = [&](ggml_tensor* x, const std::string& cp, const std::string& bp) {
                ggml_tensor* y = ggml_relu(ctx, add_conv2d_bias(
                    ctx,
                    ggml_conv_2d(ctx, weights_.tensor(cp + ".weight"), x, 1, 1, 1, 1, 1, 1),
                    weights_.tensor(cp + ".bias")));
                y = ggml_mul(ctx, y, weights_.tensor(bp + ".s"));
                return ggml_add(ctx, y, weights_.tensor(bp + ".b"));
            };
            auto same_pool_w3 = [&](ggml_tensor* x) {
                const int freq  = static_cast<int>(x->ne[0]);
                const int out_w = (freq + 2) / 3;
                const int pad   = std::max(0, (out_w - 1) * 3 + 3 - freq);
                if (pad > 0) {
                    x = ggml_pad_ext(ctx, x, pad / 2, pad - pad / 2, 0, 0, 0, 0, 0, 0);
                }
                return ggml_pool_2d(ctx, x, GGML_OP_POOL_MAX, 3, 1, 3, 1, 0.0f, 0.0f);
            };

            ggml_tensor* h = conv_bn(inp, "cnn_blocks.0.0", "cnn_blocks.0.2");
            h              = conv_bn(h, "cnn_blocks.0.3", "cnn_blocks.0.5");
            h              = same_pool_w3(h);
            h              = conv_bn(h, "cnn_blocks.1.0", "cnn_blocks.1.2");
            h              = conv_bn(h, "cnn_blocks.1.3", "cnn_blocks.1.5");
            h              = same_pool_w3(h); // ne = [10, T, 64, 1]

            // PyTorch: x.permute(0, 2, 3, 1).reshape(B, T, 10*64) -> ggml ne = [64, 10, T, 1] -> [640, T]
            ggml_tensor* hp = permute_to(ctx, h, 2, 0, 1, 3);
            feat            = ggml_reshape_2d(ctx, hp, hp->ne[0] * hp->ne[1], n_frames);
        }

        ggml_set_output(feat);
        ggml_build_forward_expand(gf, feat);

        ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_gallocr_free(allocr);
            ggml_free(ctx);
            throw std::runtime_error("Failed allocating DeFormer graph on Vulkan");
        }
        ggml_backend_tensor_set(inp, log_spec.data(), 0, ggml_nbytes(inp));
        ggml_backend_graph_compute(engine_.backend(), gf);

        feat_dim = static_cast<int>(feat->ne[0]);
        seq_feats.resize(static_cast<size_t>(n_frames * feat_dim));
        ggml_backend_tensor_get(feat, seq_feats.data(), 0, ggml_nbytes(feat));

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
    }

    // Stage 2: Batched Vulkan input-projection MUL_MAT + L1-cached recurrent scan per BiGRU layer
    for (const auto& g : gru_layers_) {
        const int H = g.hidden_size;
        std::vector<float> proj_fw(static_cast<size_t>(n_frames * 3 * H));
        std::vector<float> proj_bw(static_cast<size_t>(n_frames * 3 * H));

        {
            ggml_context* ctx = make_graph_ctx(64);
            ggml_cgraph* gf   = make_cgraph(ctx);
            ggml_tensor* xin  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.in_size, n_frames);
            ggml_set_input(xin);
            ggml_tensor* pfw = ggml_mul_mat(ctx, g.w_ih_fw_vk, xin);
            ggml_tensor* pbw = ggml_mul_mat(ctx, g.w_ih_bw_vk, xin);
            ggml_set_output(pfw);
            ggml_set_output(pbw);
            ggml_build_forward_expand(gf, pfw);
            ggml_build_forward_expand(gf, pbw);

            ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
            if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_gallocr_free(allocr);
            ggml_free(ctx);
            throw std::runtime_error("Failed allocating DeFormer graph on Vulkan");
        }
            ggml_backend_tensor_set(xin, seq_feats.data(), 0, ggml_nbytes(xin));
            ggml_backend_graph_compute(engine_.backend(), gf);
            ggml_backend_tensor_get(pfw, proj_fw.data(), 0, ggml_nbytes(pfw));
            ggml_backend_tensor_get(pbw, proj_bw.data(), 0, ggml_nbytes(pbw));
            ggml_gallocr_free(allocr);
            ggml_free(ctx);
        }

        for (int t = 0; t < n_frames; ++t) {
            for (int k = 0; k < 3 * H; ++k) {
                proj_fw[static_cast<size_t>(t * 3 * H + k)] += g.b_ih_fw[static_cast<size_t>(k)];
                proj_bw[static_cast<size_t>(t * 3 * H + k)] += g.b_ih_bw[static_cast<size_t>(k)];
            }
        }

        std::vector<float> next_seq(static_cast<size_t>(n_frames * 2 * H));
        std::vector<float> h_fw(static_cast<size_t>(H), 0.0f);
        for (int t = 0; t < n_frames; ++t) {
            step_gru_1d(proj_fw.data() + static_cast<size_t>(t * 3 * H), g.w_hh_fw.data(), g.b_hh_fw.data(), H, h_fw.data());
            std::copy(h_fw.begin(), h_fw.end(), next_seq.begin() + static_cast<ptrdiff_t>(t * 2 * H));
        }

        std::vector<float> h_bw(static_cast<size_t>(H), 0.0f);
        for (int t = n_frames - 1; t >= 0; --t) {
            step_gru_1d(proj_bw.data() + static_cast<size_t>(t * 3 * H), g.w_hh_bw.data(), g.b_hh_bw.data(), H, h_bw.data());
            std::copy(h_bw.begin(), h_bw.end(), next_seq.begin() + static_cast<ptrdiff_t>(t * 2 * H + H));
        }
        seq_feats = std::move(next_seq);
        feat_dim  = 2 * H;
    }

    // Stage 3: Final linear + sigmoid head on Vulkan
    std::vector<float> probs(static_cast<size_t>(n_frames * 5));
    {
        ggml_context* ctx = make_graph_ctx(64);
        ggml_cgraph* gf   = make_cgraph(ctx);
        ggml_tensor* xin  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, feat_dim, n_frames);
        ggml_set_input(xin);
        const std::string head_p = is_tiny_ci_ ? "head" : "output_layer";
        ggml_tensor* out = ggml_sigmoid(
            ctx, linear_op(ctx, xin, weights_.tensor(head_p + ".weight"), weights_.tensor(head_p + ".bias")));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_gallocr_free(allocr);
            ggml_free(ctx);
            throw std::runtime_error("Failed allocating DeFormer graph on Vulkan");
        }
        ggml_backend_tensor_set(xin, seq_feats.data(), 0, ggml_nbytes(xin));
        ggml_backend_graph_compute(engine_.backend(), gf);
        ggml_backend_tensor_get(out, probs.data(), 0, ggml_nbytes(out));
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
    }
    return probs;
}

RawTrackTranscription AdtofBackend::transcribe(
    const StereoBuffer& stem_audio,
    StemKind            stem,
    float               onset_threshold,
    float               frame_threshold,
    const JobControl&   ctl) {
    (void)onset_threshold;
    (void)frame_threshold;
    ctl.check_cancelled();
    RawTrackTranscription tx;
    tx.stem          = stem;
    tx.backend_id    = id();
    tx.frame_rate_hz = 100.0;
    if (stem_audio.empty()) return tx;

    const auto mono = stereo_to_mono(stem_audio);
    int n_frames    = 0;
    const auto spec = adtof_log_spec(mono, stem_audio.sample_rate, log_fb_, n_bands_, n_frames);
    if (n_frames <= 0) return tx;

    tx.n_frames        = n_frames;
    tx.onset_cols      = 5;
    tx.onset_posterior = eval_frames(spec, n_frames);
    tx.notes           = decode_adtof_activations(tx.onset_posterior, n_frames, stem_audio, 100.0, thresholds_);
    return tx;
}

// ============================================================================
// 3. BeatThisTracker (SpecTNT + 6-layer Gated Roformer on ggml-vulkan)
// ============================================================================

BeatThisTracker::BeatThisTracker(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    slaney_mel_fb_   = weights_.read_tensor_f32("dsp.slaney_mel_fb");
    transformer_dim_ = static_cast<int>(weights_.get_u32("beat_this.transformer_dim", 512));
    n_heads_         = static_cast<int>(weights_.get_u32("beat_this.n_heads", 16));
    is_tiny_ci_      = weights_.has_tensor("in_proj.weight") && !weights_.has_tensor("frontend.linear.weight");

    if (is_tiny_ci_) {
        head_dim_ = transformer_dim_ / n_heads_;
        weights_.add_constant_f32(engine_, "aux.rope_swap", {head_dim_, head_dim_}, make_rope_swap_matrix(head_dim_));
        const auto c_half = weights_.read_tensor_f32("rope.time_cos");
        const auto s_half = weights_.read_tensor_f32("rope.time_sin");
        const int seq_max = static_cast<int>(c_half.size()) / (head_dim_ / 2);
        weights_.add_constant_f32(engine_, "aux.cos_full", {head_dim_, seq_max}, expand_rope_pairs(c_half, seq_max, head_dim_ / 2));
        weights_.add_constant_f32(engine_, "aux.sin_full", {head_dim_, seq_max}, expand_rope_pairs(s_half, seq_max, head_dim_ / 2));
    } else {
        const auto cfg_s = weights_.get_str("beat_this.config_json");
        if (!cfg_s.empty()) {
            const auto j     = nlohmann::json::parse(cfg_s);
            transformer_dim_ = j.value("transformer_dim", 512);
            n_layers_        = j.value("n_layers", 6);
            head_dim_        = j.value("head_dim", 32);
            stem_dim_        = j.value("stem_dim", 32);
            n_heads_         = transformer_dim_ / head_dim_;
        }
        weights_.add_constant_f32(engine_, "aux.rope_swap", {head_dim_, head_dim_}, make_rope_swap_matrix(head_dim_));

        // Build exact cos/sin from the checkpoint's learned rotary_embed.freqs [head_dim/2]
        const auto freqs = weights_.read_tensor_f32("transformer_blocks.layers.0.0.rotary_embed.freqs");
        const int half_d = static_cast<int>(freqs.size());
        constexpr int kMaxFrames = 1600;
        std::vector<float> c_half(kMaxFrames * half_d), s_half(kMaxFrames * half_d);
        for (int t = 0; t < kMaxFrames; ++t) {
            for (int i = 0; i < half_d; ++i) {
                const float ang = static_cast<float>(t) * freqs[static_cast<size_t>(i)];
                c_half[static_cast<size_t>(t * half_d + i)] = std::cos(ang);
                s_half[static_cast<size_t>(t * half_d + i)] = std::sin(ang);
            }
        }
        weights_.add_constant_f32(engine_, "aux.cos_full", {head_dim_, kMaxFrames}, expand_rope_pairs(c_half, kMaxFrames, half_d));
        weights_.add_constant_f32(engine_, "aux.sin_full", {head_dim_, kMaxFrames}, expand_rope_pairs(s_half, kMaxFrames, half_d));

        // Pre-fold stem & frontend BatchNorms
        register_folded_bn(weights_, engine_, "frontend.stem.bn1d", 1e-5f, "aux.stem_bn1d.s", "aux.stem_bn1d.b", false);
        register_folded_bn(weights_, engine_, "frontend.stem.bn2d", 1e-5f, "aux.stem_bn2d.s", "aux.stem_bn2d.b", true);
        for (int b = 0; b < 3; ++b) {
            const std::string p = "frontend.blocks." + std::to_string(b) + ".norm";
            register_folded_bn(weights_, engine_, p, 1e-5f, "aux.fb" + std::to_string(b) + ".s", "aux.fb" + std::to_string(b) + ".b", true);
        }
    }
}

std::pair<std::vector<float>, std::vector<float>> BeatThisTracker::eval_chunk(
    const std::vector<float>& log_mel_t_128,
    int                       n_frames) const {
    ggml_context* ctx = make_graph_ctx(4096);
    ggml_cgraph* gf   = make_cgraph(ctx);

    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, n_frames); // [128, T]
    ggml_set_input(inp);

    ggml_tensor* r_swap   = weights_.tensor("aux.rope_swap");
    ggml_tensor* cos_full = weights_.tensor("aux.cos_full");
    ggml_tensor* sin_full = weights_.tensor("aux.sin_full");

    ggml_tensor* beat_out     = nullptr;
    ggml_tensor* downbeat_out = nullptr;

    if (is_tiny_ci_) {
        ggml_tensor* x   = linear_op(ctx, inp, weights_.tensor("in_proj.weight"), weights_.tensor("in_proj.bias"));
        ggml_tensor* h   = layer_norm_op(ctx, x, weights_.tensor("ln1.weight"), weights_.tensor("ln1.bias"));
        ggml_tensor* qkv = linear_op(ctx, h, weights_.tensor("qkv.weight")); // [3*D, T]
        ggml_tensor* qkv4 = ggml_reshape_4d(ctx, qkv, head_dim_, n_heads_, 3, n_frames);
        // Reorder to [head_dim, T, n_heads, 3]
        ggml_tensor* p = permute_to(ctx, qkv4, 0, 3, 1, 2);
        const size_t slice_bytes = static_cast<size_t>(head_dim_ * n_frames * n_heads_) * sizeof(float);
        ggml_tensor* q = ggml_cont(ctx, ggml_view_4d(ctx, p, head_dim_, n_frames, n_heads_, 1, p->nb[1], p->nb[2], p->nb[3], 0));
        ggml_tensor* k = ggml_cont(ctx, ggml_view_4d(ctx, p, head_dim_, n_frames, n_heads_, 1, p->nb[1], p->nb[2], p->nb[3], slice_bytes));
        ggml_tensor* v = ggml_cont(ctx, ggml_view_4d(ctx, p, head_dim_, n_frames, n_heads_, 1, p->nb[1], p->nb[2], p->nb[3], 2 * slice_bytes));

        q = apply_precomputed_rope_vk(ctx, q, r_swap, cos_full, sin_full);
        k = apply_precomputed_rope_vk(ctx, k, r_swap, cos_full, sin_full);
        ggml_tensor* att = flash_attn_vk(ctx, q, k, v); // [hd, H, T, 1]
        ggml_tensor* cat = ggml_reshape_2d(ctx, att, transformer_dim_, n_frames);
        x = ggml_add(ctx, x, linear_op(ctx, cat, weights_.tensor("out_proj.weight")));

        ggml_tensor* ffn = layer_norm_op(ctx, x, weights_.tensor("ln2.weight"), weights_.tensor("ln2.bias"));
        ffn = ggml_gelu_erf(ctx, linear_op(ctx, ffn, weights_.tensor("ff1.weight"), weights_.tensor("ff1.bias")));
        x   = ggml_add(ctx, x, linear_op(ctx, ffn, weights_.tensor("ff2.weight"), weights_.tensor("ff2.bias")));

        beat_out     = linear_op(ctx, x, weights_.tensor("beat_head.weight"), weights_.tensor("beat_head.bias"));
        downbeat_out = linear_op(ctx, x, weights_.tensor("downbeat_head.weight"), weights_.tensor("downbeat_head.bias"));
    } else {
        auto roformer_attn = [&](ggml_tensor* x_bsd, const std::string& pfx, int n_h) {
            // x_bsd: [D, Seq, Batch, 1]
            const int64_t D   = x_bsd->ne[0];
            const int64_t Seq = x_bsd->ne[1];
            const int64_t B   = x_bsd->ne[2];
            ggml_tensor* nx   = rms_norm_op(ctx, x_bsd, weights_.tensor(pfx + ".norm.gamma"), 1e-12f);
            ggml_tensor* nx2  = ggml_reshape_2d(ctx, nx, D, Seq * B);
            ggml_tensor* qkv  = linear_op(ctx, nx2, weights_.tensor(pfx + ".to_qkv.weight")); // [3*D, Seq*B]

            // Split 3*D into Q, K, V each [hd, n_h, Seq, B] -> permute to [hd, Seq, n_h, B]
            ggml_tensor* qkv3 = ggml_reshape_3d(ctx, qkv, D, 3, Seq * B);
            ggml_tensor* qp   = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, Seq * B, qkv3->nb[1], qkv3->nb[2], 0));
            ggml_tensor* kp   = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, Seq * B, qkv3->nb[1], qkv3->nb[2], D * sizeof(float)));
            ggml_tensor* vp   = ggml_cont(ctx, ggml_view_3d(ctx, qkv3, D, 1, Seq * B, qkv3->nb[1], qkv3->nb[2], 2 * D * sizeof(float)));

            ggml_tensor* q = permute_to(ctx, ggml_reshape_4d(ctx, qp, head_dim_, n_h, Seq, B), 0, 2, 1, 3);
            ggml_tensor* k = permute_to(ctx, ggml_reshape_4d(ctx, kp, head_dim_, n_h, Seq, B), 0, 2, 1, 3);
            ggml_tensor* v = permute_to(ctx, ggml_reshape_4d(ctx, vp, head_dim_, n_h, Seq, B), 0, 2, 1, 3);

            q = apply_precomputed_rope_vk(ctx, q, r_swap, cos_full, sin_full);
            k = apply_precomputed_rope_vk(ctx, k, r_swap, cos_full, sin_full);
            ggml_tensor* out = flash_attn_vk(ctx, q, k, v); // [hd, n_h, Seq, B]

            if (weights_.has_tensor(pfx + ".to_gates.weight")) {
                ggml_tensor* g = ggml_sigmoid(
                    ctx, linear_op(ctx, nx2, weights_.tensor(pfx + ".to_gates.weight"), weights_.tensor(pfx + ".to_gates.bias")));
                ggml_tensor* g4 = ggml_reshape_4d(ctx, g, 1, n_h, Seq, B);
                out = ggml_mul(ctx, out, g4);
            }

            ggml_tensor* merged = ggml_reshape_2d(ctx, out, D, Seq * B);
            ggml_tensor* proj   = linear_op(ctx, merged, weights_.tensor(pfx + ".to_out.0.weight"));
            return ggml_reshape_4d(ctx, proj, D, Seq, B, 1);
        };

        auto roformer_ff = [&](ggml_tensor* x_bsd, const std::string& pfx) {
            const int64_t D   = x_bsd->ne[0];
            const int64_t Seq = x_bsd->ne[1];
            const int64_t B   = x_bsd->ne[2];
            ggml_tensor* nx   = rms_norm_op(ctx, x_bsd, weights_.tensor(pfx + ".net.0.gamma"), 1e-12f);
            ggml_tensor* nx2  = ggml_reshape_2d(ctx, nx, D, Seq * B);
            ggml_tensor* h    = ggml_gelu_erf(ctx, linear_op(ctx, nx2, weights_.tensor(pfx + ".net.1.weight"), weights_.tensor(pfx + ".net.1.bias")));
            ggml_tensor* out  = linear_op(ctx, h, weights_.tensor(pfx + ".net.4.weight"), weights_.tensor(pfx + ".net.4.bias"));
            return ggml_reshape_4d(ctx, out, D, Seq, B, 1);
        };

        // Stem: inp [128, T] -> transpose to PyTorch [1, 1, F=128, T] (ggml ne = [T, 128, 1, 1])
        ggml_tensor* x = permute_to(ctx, ggml_reshape_4d(ctx, inp, 128, n_frames, 1, 1), 1, 0, 2, 3);
        x = ggml_add(ctx, ggml_mul(ctx, x, weights_.tensor("aux.stem_bn1d.s")), weights_.tensor("aux.stem_bn1d.b"));
        x = ggml_conv_2d(ctx, weights_.tensor("frontend.stem.conv2d.weight"), x, 1, 4, 1, 0, 1, 1); // [T, 32, 32, 1]
        x = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul(ctx, x, weights_.tensor("aux.stem_bn2d.s")), weights_.tensor("aux.stem_bn2d.b")));

        // 3 Frontend SpecTNT blocks
        for (int b = 0; b < 3; ++b) {
            const std::string p = "frontend.blocks." + std::to_string(b);
            const int c_dim     = static_cast<int>(x->ne[2]);
            const int f_dim     = static_cast<int>(x->ne[1]);
            const int nh        = c_dim / head_dim_;

            // Frequency-directed transformer: PyTorch "(b t) f c" -> ggml ne = [C, F, T, 1]
            ggml_tensor* xf = permute_to(ctx, x, 2, 1, 0, 3);
            xf = ggml_add(ctx, xf, roformer_attn(xf, p + ".partial.attnF", nh));
            xf = ggml_add(ctx, xf, roformer_ff(xf, p + ".partial.ffF"));

            // Time-directed transformer: PyTorch "(b f) t c" -> ggml ne = [C, T, F, 1]
            ggml_tensor* xt = permute_to(ctx, xf, 0, 2, 1, 3);
            xt = ggml_add(ctx, xt, roformer_attn(xt, p + ".partial.attnT", nh));
            xt = ggml_add(ctx, xt, roformer_ff(xt, p + ".partial.ffT"));

            // Back to PyTorch [1, C, F, T] -> ggml ne = [T, F, C, 1]
            x = permute_to(ctx, xt, 1, 2, 0, 3);
            (void)f_dim;

            x = ggml_conv_2d(ctx, weights_.tensor(p + ".conv2d.weight"), x, 1, 2, 1, 0, 1, 1);
            x = ggml_gelu_erf(ctx, ggml_add(
                ctx, ggml_mul(ctx, x, weights_.tensor("aux.fb" + std::to_string(b) + ".s")),
                weights_.tensor("aux.fb" + std::to_string(b) + ".b")));
        }

        // Concat "b c f t -> b t (c f)": in PyTorch (1, T, C=256, F=4) -> ggml ne = [F=4, C=256, T, 1] -> [1024, T]
        ggml_tensor* cf  = permute_to(ctx, x, 1, 2, 0, 3);
        ggml_tensor* seq = linear_op(
            ctx,
            ggml_reshape_2d(ctx, cf, cf->ne[0] * cf->ne[1], n_frames),
            weights_.tensor("frontend.linear.weight"),
            weights_.tensor("frontend.linear.bias"));
        ggml_tensor* tr = ggml_reshape_4d(ctx, seq, transformer_dim_, n_frames, 1, 1);

        // 6 Main Roformer blocks
        for (int l = 0; l < n_layers_; ++l) {
            const std::string lp = "transformer_blocks.layers." + std::to_string(l);
            tr = ggml_add(ctx, tr, roformer_attn(tr, lp + ".0", n_heads_));
            tr = ggml_add(ctx, tr, roformer_ff(tr, lp + ".1"));
        }
        tr = rms_norm_op(ctx, tr, weights_.tensor("transformer_blocks.norm.gamma"), 1e-12f);

        // SumHead: Linear(512 -> 2), downbeat = col 1, beat = col 0 + col 1
        ggml_tensor* bd = linear_op(
            ctx,
            ggml_reshape_2d(ctx, tr, transformer_dim_, n_frames),
            weights_.tensor("task_heads.beat_downbeat_lin.weight"),
            weights_.tensor("task_heads.beat_downbeat_lin.bias")); // [2, T]
        ggml_tensor* b_raw = ggml_cont(ctx, ggml_view_2d(ctx, bd, 1, n_frames, bd->nb[1], 0));
        downbeat_out       = ggml_cont(ctx, ggml_view_2d(ctx, bd, 1, n_frames, bd->nb[1], sizeof(float)));
        beat_out           = ggml_add(ctx, b_raw, downbeat_out);
    }

    ggml_set_output(beat_out);
    ggml_set_output(downbeat_out);
    ggml_build_forward_expand(gf, beat_out);
    ggml_build_forward_expand(gf, downbeat_out);

    ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_tensor_set(inp, log_mel_t_128.data(), 0, ggml_nbytes(inp));
    ggml_backend_graph_compute(engine_.backend(), gf);

    std::vector<float> b_vec(static_cast<size_t>(n_frames));
    std::vector<float> d_vec(static_cast<size_t>(n_frames));
    ggml_backend_tensor_get(beat_out, b_vec.data(), 0, ggml_nbytes(beat_out));
    ggml_backend_tensor_get(downbeat_out, d_vec.data(), 0, ggml_nbytes(downbeat_out));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return {b_vec, d_vec};
}

BeatGrid BeatThisTracker::track(const StereoBuffer& mix, bool dynamic_tempo, const JobControl& ctl) {
    ctl.check_cancelled();
    if (mix.empty()) {
        return build_tempo_grid({}, {}, 0.0, dynamic_tempo);
    }
    const auto mono = stereo_to_mono(mix);
    int total_frames = 0;
    const auto mel   = beat_this_log_mel(mono, mix.sample_rate, slaney_mel_fb_, total_frames);
    if (total_frames <= 0) {
        return build_tempo_grid({}, {}, mix.duration_sec(), dynamic_tempo);
    }

    constexpr int kChunkSize = 1500;
    constexpr int kBorder    = 6;
    std::vector<float> full_beat(static_cast<size_t>(total_frames), -1000.0f);
    std::vector<float> full_down(static_cast<size_t>(total_frames), -1000.0f);

    if (total_frames <= kChunkSize - 2 * kBorder) {
        const int pad_len = total_frames + 2 * kBorder;
        std::vector<float> chunk(static_cast<size_t>(pad_len * 128), 0.0f);
        std::copy(mel.begin(), mel.end(), chunk.begin() + kBorder * 128);
        auto [b_pred, d_pred] = eval_chunk(chunk, pad_len);
        std::copy(b_pred.begin() + kBorder, b_pred.begin() + kBorder + total_frames, full_beat.begin());
        std::copy(d_pred.begin() + kBorder, d_pred.begin() + kBorder + total_frames, full_down.begin());
    } else {
        std::vector<int> starts;
        for (int s = -kBorder; s < total_frames - kBorder; s += (kChunkSize - 2 * kBorder)) {
            starts.push_back(s);
        }
        starts.back() = total_frames - (kChunkSize - kBorder);

        // Process in reverse order matching beat_this overlap_mode="keep_first"
        size_t done_chunks = 0;
        for (auto it = starts.rbegin(); it != starts.rend(); ++it) {
            ctl.check_cancelled();
            const int s = *it;
            std::vector<float> chunk(static_cast<size_t>(kChunkSize * 128), 0.0f);
            const int src_lo = std::max(0, s);
            const int src_hi = std::min(total_frames, s + kChunkSize);
            const int dst_lo = std::max(0, -s);
            if (src_hi > src_lo) {
                std::copy(mel.begin() + static_cast<ptrdiff_t>(src_lo * 128),
                          mel.begin() + static_cast<ptrdiff_t>(src_hi * 128),
                          chunk.begin() + static_cast<ptrdiff_t>(dst_lo * 128));
            }
            auto [b_pred, d_pred] = eval_chunk(chunk, kChunkSize);
            ++done_chunks;
            if (ctl.on_update) {
                char det[96];
                std::snprintf(det, sizeof(det), "Roformer chunk %zu / %zu", done_chunks, starts.size());
                ctl.on_update(static_cast<float>(done_chunks) / static_cast<float>(starts.size()),
                              "Tracking Beats & Downbeats (beat_this)",
                              det,
                              false);
            }
            if (ctl.gpu_yield_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
            }
            for (int i = kBorder; i < kChunkSize - kBorder; ++i) {
                const int dst_f = s + i;
                if (dst_f >= 0 && dst_f < total_frames) {
                    full_beat[static_cast<size_t>(dst_f)] = b_pred[static_cast<size_t>(i)];
                    full_down[static_cast<size_t>(dst_f)] = d_pred[static_cast<size_t>(i)];
                }
            }
        }
    }

    auto [beats_s, downbeats_s] = pick_beats_and_downbeats(full_beat, full_down, 50.0);
    return build_tempo_grid(beats_s, downbeats_s, mix.duration_sec(), dynamic_tempo);
}

// ============================================================================
// 4. DeFormerSeparator (12-Stem Latent De-Mix + FIS-RoPE on ggml-vulkan)
// ============================================================================

struct DeFormerSeparator::RuntimeCache {
    int                       T          = 0;
    int                       Fr         = 0;
    int                       C_last     = 0;
    int                       slot_width = 0;
    std::vector<int>          skip_f;
    std::vector<int>          skip_c;

    ggml_context*             state_ctx   = nullptr;
    ggml_backend_buffer_t     state_buf   = nullptr;
    ggml_gallocr_t            work_allocr = nullptr;

    // Persistent GPU-resident activations in F16 (halves VRAM to ~1.0 GiB & eliminates PCIe round-trips!)
    std::vector<ggml_tensor*> skip_gpu;   // [T, skip_f[lvl], skip_c[lvl], 1] F16
    std::vector<ggml_tensor*> enc_out;    // [T, skip_f[lvl], skip_c[lvl], 1] F16
    std::vector<ggml_tensor*> dec_in;     // [T, skip_f[enc_lvl], skip_c[enc_lvl], 1] F16 (dl > 0)
    std::vector<ggml_tensor*> dec_fus;    // [T, skip_f[enc_lvl], skip_c[enc_lvl], 1] F16
    ggml_tensor*              h_a       = nullptr; // [W, T, Fr, 12] F16
    ggml_tensor*              h_b       = nullptr; // [W, T, Fr, 12] F16
    ggml_tensor*              slots_gpu = nullptr; // [C_last, T, Fr, 12] F16 (aliases h_b if C_last == W)

    // Precomputed integer position IDs for fused native Vulkan FIS-RoPE (single-pass GGML_ROPE_TYPE_FIS + CPU fallback)
    ggml_tensor*              pos_time_flat  = nullptr; // [12*T]    I32
    ggml_tensor*              pos_time_tok   = nullptr; // [12*T]    I32
    ggml_tensor*              pos_time_mrope = nullptr; // [4*12*T]  I32
    ggml_tensor*              pos_freq_flat  = nullptr; // [12*Fr]   I32
    ggml_tensor*              pos_freq_tok   = nullptr; // [12*Fr]   I32
    ggml_tensor*              pos_freq_mrope = nullptr; // [4*12*Fr] I32
    ggml_tensor*              pos_fus_flat   = nullptr; // [2*T]     I32
    ggml_tensor*              pos_fus_tok    = nullptr; // [2*T]     I32
    ggml_tensor*              pos_fus_mrope  = nullptr; // [4*2*T]   I32

    ~RuntimeCache() {
        if (work_allocr) ggml_gallocr_free(work_allocr);
        if (state_buf) ggml_backend_buffer_free(state_buf);
        if (state_ctx) ggml_free(state_ctx);
    }
};

DeFormerSeparator::~DeFormerSeparator() = default;

void DeFormerSeparator::ensure_runtime_cache(
    int                     T,
    const std::vector<int>& skip_f,
    const std::vector<int>& skip_c) const {
    const int Fr     = skip_f.empty() ? latent_freq_ : skip_f.back();
    const int C_last = dims_.back();
    if (cache_ && cache_->T == T && cache_->Fr == Fr && cache_->C_last == C_last &&
        cache_->slot_width == slot_width_ && cache_->skip_f == skip_f && cache_->skip_c == skip_c) {
        return;
    }

    auto next_cache        = std::make_unique<RuntimeCache>();
    next_cache->T          = T;
    next_cache->Fr         = Fr;
    next_cache->C_last     = C_last;
    next_cache->slot_width = slot_width_;
    next_cache->skip_f     = skip_f;
    next_cache->skip_c     = skip_c;

    const size_t n_levels = skip_f.size();
    const size_t n_tensors = 4 * n_levels + 16;
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * n_tensors + 4096;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    next_cache->state_ctx = ggml_init(ip);
    if (!next_cache->state_ctx) {
        throw std::runtime_error("Failed creating ggml context for DeFormer GPU state cache");
    }

    // Keep h_a/h_b in F16 on Vulkan (saves 795 MiB VRAM so total stays ~2.2 GiB even under heavy desktop VRAM use),
    // while keeping smaller skip/encoder/decoder buffers in F32 to avoid 300+ F16<->F32 casts per window!
    const ggml_type state_type = engine_.is_vulkan() ? GGML_TYPE_F16 : GGML_TYPE_F32;

    next_cache->skip_gpu.resize(n_levels, nullptr);
    next_cache->enc_out.resize(n_levels, nullptr);
    next_cache->dec_in.resize(n_levels, nullptr);
    next_cache->dec_fus.resize(n_levels, nullptr);
    for (size_t lvl = 0; lvl < n_levels; ++lvl) {
        // Store skip_gpu in [C, T, Fr, 1] layout so Stage B JointFusion reads it directly with zero per-stem transposes!
        next_cache->skip_gpu[lvl] = ggml_new_tensor_4d(
            next_cache->state_ctx, GGML_TYPE_F32, skip_c[lvl], T, skip_f[lvl], 1);
        next_cache->enc_out[lvl] = ggml_new_tensor_4d(
            next_cache->state_ctx, GGML_TYPE_F32, T, skip_f[lvl], skip_c[lvl], 1);
    }
    for (size_t dl = 0; dl < n_levels; ++dl) {
        const size_t enc_lvl = n_levels - 1 - dl;
        if (dl > 0) {
            next_cache->dec_in[dl] = ggml_new_tensor_4d(
                next_cache->state_ctx, GGML_TYPE_F32, skip_c[enc_lvl], T, skip_f[enc_lvl], 1);
        }
        next_cache->dec_fus[dl] = ggml_new_tensor_4d(
            next_cache->state_ctx, GGML_TYPE_F32, skip_c[enc_lvl], T, skip_f[enc_lvl], 1);
    }
    next_cache->h_a = ggml_new_tensor_4d(
        next_cache->state_ctx, state_type, slot_width_, T, Fr, kNumStems);
    next_cache->h_b = ggml_new_tensor_4d(
        next_cache->state_ctx, state_type, slot_width_, T, Fr, kNumStems);
    if (C_last == slot_width_) {
        next_cache->slots_gpu = next_cache->h_b;
    } else {
        next_cache->slots_gpu = ggml_new_tensor_4d(
            next_cache->state_ctx, state_type, C_last, T, Fr, kNumStems);
    }

    next_cache->pos_time_flat  = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, kNumStems * T);
    next_cache->pos_time_tok   = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, kNumStems * T);
    next_cache->pos_time_mrope = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, 4 * kNumStems * T);
    next_cache->pos_freq_flat  = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, kNumStems * Fr);
    next_cache->pos_freq_tok   = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, kNumStems * Fr);
    next_cache->pos_freq_mrope = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, 4 * kNumStems * Fr);
    next_cache->pos_fus_flat   = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, 2 * T);
    next_cache->pos_fus_tok    = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, 2 * T);
    next_cache->pos_fus_mrope  = ggml_new_tensor_1d(next_cache->state_ctx, GGML_TYPE_I32, 4 * 2 * T);

    next_cache->state_buf = ggml_backend_alloc_ctx_tensors(next_cache->state_ctx, engine_.backend());
    if (!next_cache->state_buf) {
        throw std::runtime_error("Failed allocating persistent Vulkan VRAM state for DeFormer");
    }

    auto upload_pos = [](ggml_tensor* t_flat, ggml_tensor* t_tok, ggml_tensor* t_mrope, int n_streams, int n_tok) {
        const int L = n_streams * n_tok;
        std::vector<int32_t> flat(static_cast<size_t>(L));
        std::vector<int32_t> tok(static_cast<size_t>(L));
        std::vector<int32_t> mrope(static_cast<size_t>(4 * L), 0);
        for (int i = 0; i < L; ++i) {
            flat[static_cast<size_t>(i)]     = i;
            tok[static_cast<size_t>(i)]      = i % n_tok;
            mrope[static_cast<size_t>(i)]    = i;
            mrope[static_cast<size_t>(L + i)] = i % n_tok;
        }
        ggml_backend_tensor_set(t_flat, flat.data(), 0, flat.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_tok, tok.data(), 0, tok.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_mrope, mrope.data(), 0, mrope.size() * sizeof(int32_t));
    };
    upload_pos(next_cache->pos_time_flat, next_cache->pos_time_tok, next_cache->pos_time_mrope, kNumStems, T);
    upload_pos(next_cache->pos_freq_flat, next_cache->pos_freq_tok, next_cache->pos_freq_mrope, kNumStems, Fr);
    upload_pos(next_cache->pos_fus_flat, next_cache->pos_fus_tok, next_cache->pos_fus_mrope, 2, T);

    next_cache->work_allocr = ggml_gallocr_new(engine_.buffer_type());
    if (!next_cache->work_allocr) {
        throw std::runtime_error("Failed creating persistent Vulkan graph allocator for DeFormer");
    }
    cache_ = std::move(next_cache);
}

DeFormerSeparator::DeFormerSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    sample_rate_     = static_cast<int>(weights_.get_u32("deformer.sample_rate", 44100));
    n_fft_           = static_cast<int>(weights_.get_u32("deformer.n_fft", 4096));
    hop_size_        = static_cast<int>(weights_.get_u32("deformer.hop_length", 1024));
    segment_samples_ = static_cast<int>(weights_.get_u32("deformer.window_samples", 176400));
    is_tiny_ci_      = weights_.has_tensor("enc_conv.weight") && !weights_.has_tensor("bottleneck.expand.weight");

    if (is_tiny_ci_) {
        const auto c_half = weights_.read_tensor_f32("rope.fis_cos");
        const auto s_half = weights_.read_tensor_f32("rope.fis_sin");
        const int hd      = 8; // latent_dim=32 / n_heads=4
        const int seq_len = static_cast<int>(c_half.size()) / (hd / 2);
        weights_.add_constant_f32(engine_, "aux.tiny_swap", {hd, hd}, make_rope_swap_matrix(hd));
        weights_.add_constant_f32(engine_, "aux.tiny_cos", {hd, seq_len}, expand_rope_pairs(c_half, seq_len, hd / 2));
        weights_.add_constant_f32(engine_, "aux.tiny_sin", {hd, seq_len}, expand_rope_pairs(s_half, seq_len, hd / 2));
    } else {
        stft_padding_ = static_cast<int>(weights_.get_u32("deformer.stft_padding", 752));
        latent_freq_  = static_cast<int>(weights_.get_u32("deformer.latent_freq", 186));
        latent_time_  = static_cast<int>(weights_.get_u32("deformer.latent_time", 174));
        ola_window_   = weights_.read_tensor_f32("dsp.ola_hann_window");

        const auto cfg_s = weights_.get_str("deformer.config_json");
        if (!cfg_s.empty()) {
            const auto j    = nlohmann::json::parse(cfg_s);
            dims_           = j.value("dims", std::vector<int>{4, 256, 512});
            slot_width_     = j.value("slot_width", 512);
            n_demix_layers_ = j.value("n_demix_layers", 6);
            mlp_ratio_      = j.value("mlp_ratio", 4.0f);
            conv_kernel_    = j.value("conv_kernel", 3);
            band_depths_    = j.value("band_depths", std::vector<int>{3, 2, 1});
            band_compress_  = j.value("band_compress", std::vector<float>{4.0f, 4.0f, 4.0f});

            const auto ratios  = j.value("band_ratios", std::vector<float>{0.175f, 0.392f, 0.433f});
            const auto strides = j.value("band_strides", std::vector<int>{1, 4, 16});
            const auto kernels = j.value("band_kernels", std::vector<int>{3, 4, 16});
            bands_.clear();
            for (size_t i = 0; i < ratios.size(); ++i) {
                bands_.push_back({ratios[i], strides[i], kernels[i]});
            }
        }

        // Register R_swap matrices for every head_dim used across De-Mix and Fusion layers
        auto ensure_swap = [&](int hd) {
            const std::string key = "aux.swap_" + std::to_string(hd);
            if (!weights_.has_tensor(key)) {
                weights_.add_constant_f32(engine_, key, {hd, hd}, make_rope_swap_matrix(hd));
            }
        };
        ensure_swap(slot_width_ / pick_deformer_num_heads(slot_width_));
        for (size_t i = 1; i < dims_.size(); ++i) {
            ensure_swap(dims_[i] / pick_deformer_num_heads(dims_[i]));
        }

        // Pre-convert ConvTranspose2d((K, 1), stride=(S, 1)) weights for BandSplitUp & PerSlotReadout
        // into fast Vulkan MUL_MAT (when K == S) or flipped Conv2d (when S == 1)!
        auto prep_band_up = [&](const std::string& pfx) {
            for (int b = 0; b < 3; ++b) {
                const std::string wp = pfx + ".band_convs." + std::to_string(b) + ".weight";
                const std::string bp = pfx + ".band_convs." + std::to_string(b) + ".bias";
                ggml_tensor* wt      = weights_.tensor(wp); // PyTorch [Cin, Cout, K, 1] -> ne = [1, K, Cout, Cin]
                const int K          = static_cast<int>(wt->ne[1]);
                const int Cout       = static_cast<int>(wt->ne[2]);
                const int Cin        = static_cast<int>(wt->ne[3]);
                const int S          = bands_[static_cast<size_t>(b)].stride;
                const auto w_raw     = weights_.read_tensor_f32(wp);
                const auto b_raw     = weights_.read_tensor_f32(bp);

                if (S == 1) {
                    // Flipped standard Conv2d weight [Cout, Cin, K, 1] -> ggml ne = [1, K, Cin, Cout]
                    std::vector<float> w_flip(static_cast<size_t>(Cout * Cin * K));
                    for (int co = 0; co < Cout; ++co) {
                        for (int ci = 0; ci < Cin; ++ci) {
                            for (int kh = 0; kh < K; ++kh) {
                                const int k_src = K - 1 - kh;
                                w_flip[static_cast<size_t>((co * Cin + ci) * K + kh)] =
                                    w_raw[static_cast<size_t>((ci * Cout + co) * K + k_src)];
                            }
                        }
                    }
                    weights_.add_constant_f32(engine_, wp + ".flip_conv", {1, K, Cin, Cout}, w_flip);
                } else {
                    // Disjoint patch expansion (K == S): matrix [K * Cout, Cin] -> ggml ne = [Cin, K * Cout]
                    std::vector<float> w_mat(static_cast<size_t>(K * Cout * Cin));
                    std::vector<float> b_rep(static_cast<size_t>(K * Cout));
                    for (int k = 0; k < K; ++k) {
                        for (int co = 0; co < Cout; ++co) {
                            b_rep[static_cast<size_t>(k * Cout + co)] = b_raw[static_cast<size_t>(co)];
                            for (int ci = 0; ci < Cin; ++ci) {
                                w_mat[static_cast<size_t>((k * Cout + co) * Cin + ci)] =
                                    w_raw[static_cast<size_t>((ci * Cout + co) * K + k)];
                            }
                        }
                    }
                    weights_.add_constant_f32(engine_, wp + ".patch_mat", {Cin, K * Cout}, w_mat);
                    weights_.add_constant_f32(engine_, bp + ".patch_bias", {K * Cout, 1}, b_rep);
                }
            }
        };

        const int n_up_shared = static_cast<int>(dims_.size()) - 2;
        for (int u = 0; u < n_up_shared; ++u) {
            prep_band_up("upsamplers." + std::to_string(u));
        }
        for (int k = 0; k < kNumStems; ++k) {
            prep_band_up("upsamplers." + std::to_string(n_up_shared) + ".slots." + std::to_string(k));
        }
    }
}

std::vector<float> DeFormerSeparator::eval_tiny_graph(
    const std::vector<float>& spec_ri_4_f_t,
    int                       f_bins,
    int                       t_frames) const {
    ggml_context* ctx = make_graph_ctx(2048);
    ggml_cgraph* gf   = make_cgraph(ctx);

    constexpr int D = 32;
    constexpr int S = 12;
    constexpr int H = 4;
    constexpr int HD = D / H;

    // Input [1, 4, F=64, T] -> ne = [T, F, 4, 1]
    ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_frames, f_bins, 4, 1);
    ggml_set_input(inp);

    ggml_tensor* enc = add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("enc_conv.weight"), inp, 1, 1, 1, 1, 1, 1), weights_.tensor("enc_conv.bias"));
    enc = ggml_group_norm(ctx, enc, 4, 1e-5f);
    enc = ggml_mul(ctx, enc, ggml_reshape_4d(ctx, weights_.tensor("enc_gn.weight"), 1, 1, D, 1));
    enc = ggml_add(ctx, enc, ggml_reshape_4d(ctx, weights_.tensor("enc_gn.bias"), 1, 1, D, 1));
    enc = ggml_gelu_erf(ctx, enc); // [T, F, D, 1]

    // Mean over frequency F (axis 1 in ggml): permute F to ne[0] -> ggml_mean -> [1, T, D, 1] -> permute [D, T]
    ggml_tensor* enc_ft = permute_to(ctx, enc, 1, 0, 2, 3); // [F, T, D, 1]
    ggml_tensor* mean_f = ggml_mean(ctx, enc_ft);           // [1, T, D, 1]
    ggml_tensor* pooled = ggml_reshape_2d(ctx, permute_to(ctx, mean_f, 2, 1, 0, 3), D, t_frames); // [D, T]

    // Expand to [S*D, T] -> PyTorch (1, T, S, D).permute(0, 2, 1, 3) = (1, S, T, D) -> ggml [D, T, S, 1] -> [D, S*T]
    ggml_tensor* exp    = linear_op(ctx, pooled, weights_.tensor("stem_expand.weight"), weights_.tensor("stem_expand.bias"));
    ggml_tensor* exp4   = permute_to(ctx, ggml_reshape_4d(ctx, exp, D, S, t_frames, 1), 0, 2, 1, 3); // [D, T, S, 1]
    ggml_tensor* stream = ggml_reshape_2d(ctx, exp4, D, S * t_frames);

    // Slice FIS-RoPE [S, T_max, HD] -> first t_frames per stream -> [HD, S*T]
    ggml_tensor* cos_all = weights_.tensor("aux.tiny_cos"); // [HD, S * T_max]
    ggml_tensor* sin_all = weights_.tensor("aux.tiny_sin");
    const int t_max      = static_cast<int>(cos_all->ne[1]) / S;
    ggml_tensor* cos_3d  = ggml_reshape_3d(ctx, cos_all, HD, t_max, S);
    ggml_tensor* sin_3d  = ggml_reshape_3d(ctx, sin_all, HD, t_max, S);
    ggml_tensor* cos_sl  = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, cos_3d, HD, t_frames, S, cos_3d->nb[1], cos_3d->nb[2], 0)), HD, S * t_frames);
    ggml_tensor* sin_sl  = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, sin_3d, HD, t_frames, S, sin_3d->nb[1], sin_3d->nb[2], 0)), HD, S * t_frames);

    ggml_tensor* normed = layer_norm_op(ctx, stream, weights_.tensor("demix_ln.weight"), weights_.tensor("demix_ln.bias"));
    ggml_tensor* qkv    = linear_op(ctx, normed, weights_.tensor("demix_qkv.weight")); // [3*D, S*T]
    ggml_tensor* qkv4   = permute_to(ctx, ggml_reshape_4d(ctx, qkv, HD, H, 3, S * t_frames), 0, 3, 1, 2);
    const size_t sb     = static_cast<size_t>(HD * S * t_frames * H) * sizeof(float);
    ggml_tensor* q      = ggml_cont(ctx, ggml_view_4d(ctx, qkv4, HD, S * t_frames, H, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 0));
    ggml_tensor* k      = ggml_cont(ctx, ggml_view_4d(ctx, qkv4, HD, S * t_frames, H, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], sb));
    ggml_tensor* v      = ggml_cont(ctx, ggml_view_4d(ctx, qkv4, HD, S * t_frames, H, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 2 * sb));

    ggml_tensor* r_swap = weights_.tensor("aux.tiny_swap");
    q = apply_precomputed_rope_vk(ctx, q, r_swap, cos_sl, sin_sl);
    k = apply_precomputed_rope_vk(ctx, k, r_swap, cos_sl, sin_sl);
    ggml_tensor* att     = flash_attn_vk(ctx, q, k, v); // [HD, H, S*T, 1]
    ggml_tensor* att_cat = ggml_reshape_2d(ctx, att, D, S * t_frames);
    ggml_tensor* demixed = ggml_add(ctx, stream, linear_op(ctx, att_cat, weights_.tensor("demix_out.weight")));

    // Cond: PyTorch [1, S, T, D].permute(0, 1, 3, 2).unsqueeze(3) = [S, D, 1, T] -> ggml ne = [T, 1, D, S]
    ggml_tensor* cond = permute_to(ctx, ggml_reshape_4d(ctx, demixed, D, t_frames, S, 1), 1, 3, 0, 2); // [T, 1, D, S]
    // Broadcast enc [T, F, D, 1] + cond [T, 1, D, S] via ggml_repeat
    ggml_tensor* target_shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_frames, f_bins, D, S);
    ggml_tensor* fused = ggml_add(ctx, ggml_repeat(ctx, enc, target_shape), ggml_repeat(ctx, cond, target_shape));

    ggml_tensor* dec = ggml_gelu_erf(ctx, add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("dec_conv.weight"), fused, 1, 1, 1, 1, 1, 1), weights_.tensor("dec_conv.bias")));
    dec = ggml_add(ctx, ggml_mul(ctx, dec, weights_.tensor("slot_scale")), weights_.tensor("slot_bias"));

    ggml_tensor* masks = ggml_tanh(ctx, add_conv2d_bias(
        ctx, ggml_conv_2d(ctx, weights_.tensor("mask_head.weight"), dec, 1, 1, 0, 0, 1, 1), weights_.tensor("mask_head.bias")));

    ggml_set_output(masks);
    ggml_build_forward_expand(gf, masks);

    ggml_gallocr_t allocr = ggml_gallocr_new(engine_.buffer_type());
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_tensor_set(inp, spec_ri_4_f_t.data(), 0, ggml_nbytes(inp));
    ggml_backend_graph_compute(engine_.backend(), gf);

    std::vector<float> out(static_cast<size_t>(S * 4 * f_bins * t_frames));
    ggml_backend_tensor_get(masks, out.data(), 0, ggml_nbytes(masks));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return out;
}

void DeFormerSeparator::separate_single_window_production(
    const float*                               in_left,
    const float*                               in_right,
    std::array<std::vector<float>, kNumStems>& out_left,
    std::array<std::vector<float>, kNumStems>& out_right,
    int                                        window_idx,
    int                                        window_count,
    double                                     win_start_s,
    double                                     win_end_s,
    const JobControl&                          ctl) const {
    ctl.check_cancelled();

    const uint16_t decode_mask = (ctl.stem_decode_mask & kStemMaskAll12) ? (ctl.stem_decode_mask & kStemMaskAll12) : kStemMaskMusical11;
    int active_decode_count    = 0;
    for (int k = 0; k < kNumStems; ++k) {
        if (decode_mask & (1u << k)) ++active_decode_count;
    }

    const int total_substeps = 1 + n_demix_layers_ + active_decode_count;
    int completed_substeps   = 0;

    char win_hdr[128];
    std::snprintf(win_hdr, sizeof(win_hdr), "Separating 12 Stems — Window %d / %d (%.1fs – %.1fs)",
                  window_idx + 1, std::max(1, window_count), win_start_s, win_end_s);

    auto report_substep = [&](const std::string& sub_detail, bool milestone = false) {
        if (!ctl.on_update) return;
        const float win_frac = static_cast<float>(completed_substeps) / static_cast<float>(std::max(1, total_substeps));
        const float all_frac = (static_cast<float>(window_idx) + win_frac) / static_cast<float>(std::max(1, window_count));
        ctl.on_update(all_frac, win_hdr, sub_detail, milestone);
    };

    auto yield_and_check = [&]() {
        ctl.check_cancelled();
        if (ctl.gpu_yield_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
        }
    };

    report_substep("Computing 4096-pt STFT & Band-Split Encoder...");
    // 1. Pad right by stft_padding_ & compute rectangular normalized STFT -> [4, 2049, T=174]
    const int padded_len = segment_samples_ + stft_padding_;
    std::vector<float> l_pad(static_cast<size_t>(padded_len), 0.0f);
    std::vector<float> r_pad(static_cast<size_t>(padded_len), 0.0f);
    std::copy(in_left, in_left + segment_samples_, l_pad.begin());
    std::copy(in_right, in_right + segment_samples_, r_pad.begin());

    const auto rect_w = rectangular_window(n_fft_);
    const auto sp_l   = stft_1d(l_pad, n_fft_, hop_size_, rect_w, /*normalized=*/true, /*center=*/true);
    const auto sp_r   = stft_1d(r_pad, n_fft_, hop_size_, rect_w, /*normalized=*/true, /*center=*/true);

    const int F0 = sp_l.n_bins;   // 2049
    const int T  = sp_l.n_frames; // 174
    const size_t plane = static_cast<size_t>(F0 * T);
    std::vector<float> packed_spec(4 * plane);
    std::copy(sp_l.real.begin(), sp_l.real.end(), packed_spec.begin());
    std::copy(sp_l.imag.begin(), sp_l.imag.end(), packed_spec.begin() + static_cast<ptrdiff_t>(plane));
    std::copy(sp_r.real.begin(), sp_r.real.end(), packed_spec.begin() + static_cast<ptrdiff_t>(2 * plane));
    std::copy(sp_r.imag.begin(), sp_r.imag.end(), packed_spec.begin() + static_cast<ptrdiff_t>(3 * plane));

    const int n_levels = static_cast<int>(dims_.size()) - 1;
    struct LevelSkipMeta {
        int                channels = 0;
        int                f_sum    = 0;
        std::array<int, 3> sizes{};
        std::array<int, 3> sizes_in{};
    };
    std::vector<LevelSkipMeta> level_skips(static_cast<size_t>(n_levels));
    std::vector<int> skip_f(static_cast<size_t>(n_levels), 0);
    std::vector<int> skip_c(static_cast<size_t>(n_levels), 0);
    {
        int F_cur = F0;
        for (int lvl = 0; lvl < n_levels; ++lvl) {
            const int low_end = static_cast<int>(std::ceil(F_cur * bands_[0].ratio));
            const int mid_end = static_cast<int>(std::ceil(F_cur * (bands_[0].ratio + bands_[1].ratio)));
            const std::array<int, 3> sz_in = {low_end, mid_end - low_end, F_cur - mid_end};
            level_skips[static_cast<size_t>(lvl)].sizes_in = sz_in;
            int f_sum = 0;
            for (int b = 0; b < 3; ++b) {
                const int nb      = sz_in[static_cast<size_t>(b)];
                const int stride  = bands_[static_cast<size_t>(b)].stride;
                const int kernel  = bands_[static_cast<size_t>(b)].kernel;
                const int tot_pad = (stride == 1) ? (kernel - 1) : ((-nb % stride + stride) % stride);
                const int f_b     = (nb + tot_pad - kernel) / stride + 1;
                level_skips[static_cast<size_t>(lvl)].sizes[static_cast<size_t>(b)] = f_b;
                f_sum += f_b;
            }
            level_skips[static_cast<size_t>(lvl)].f_sum    = f_sum;
            level_skips[static_cast<size_t>(lvl)].channels = dims_[static_cast<size_t>(lvl + 1)];
            skip_f[static_cast<size_t>(lvl)]               = f_sum;
            skip_c[static_cast<size_t>(lvl)]               = dims_[static_cast<size_t>(lvl + 1)];
            F_cur                                          = f_sum;
        }
    }

    ensure_runtime_cache(T, skip_f, skip_c);
    ggml_gallocr_t work_allocr = cache_->work_allocr;
    const int C_last           = dims_.back();
    const int Fr               = skip_f.back();

    // Shared residual JointAttention + ResidualMLP helper matching deformer/model/layers.py
    // On Vulkan, fuses RMS_NORM + scale + 2-axis FIS-RoPE (and direct F16 transpose for K) into single shaders!
    auto residual_joint_attn = [&](ggml_context* ctx, ggml_tensor* x_clb, const std::string& pfx, ggml_tensor* pos_flat, ggml_tensor* pos_tok, ggml_tensor* pos_mrope) {
        // x_clb: [C, L, Batch, 1]
        const int C        = static_cast<int>(x_clb->ne[0]);
        const int L        = static_cast<int>(x_clb->ne[1]);
        const int B        = static_cast<int>(x_clb->ne[2]);
        const int nh       = pick_deformer_num_heads(C);
        const int hd       = C / nh;
        const int axis_dim = hd / 2;

        ggml_tensor* x2d = ggml_reshape_2d(ctx, x_clb, C, L * B);
        ggml_tensor* nx  = layer_norm_op(ctx, x2d, weights_.tensor(pfx + ".norm.weight"), weights_.tensor(pfx + ".norm.bias"));
        if (engine_.is_vulkan()) {
            // Fuses NORM -> MUL -> ADD -> CAST(F16) into single norm_mul_add_f32_f16 shader, halving QKV B-matrix traffic!
            nx = ggml_cast(ctx, nx, GGML_TYPE_F16);
        }
        ggml_tensor* qkv = linear_op(ctx, nx, weights_.tensor(pfx + ".attn.qkv.weight"), weights_.tensor(pfx + ".attn.qkv.bias"));

        // Zero-copy strided 4D views [hd, nh, L, B] directly into qkv [3*C, L*B]
        const size_t hd_bytes  = static_cast<size_t>(hd) * sizeof(float);
        const size_t row_bytes = static_cast<size_t>(3 * C) * sizeof(float);
        const size_t b_bytes   = static_cast<size_t>(L) * row_bytes;
        ggml_tensor* q_v = ggml_view_4d(ctx, qkv, hd, nh, L, B, hd_bytes, row_bytes, b_bytes, 0);
        ggml_tensor* k_v = ggml_view_4d(ctx, qkv, hd, nh, L, B, hd_bytes, row_bytes, b_bytes, static_cast<size_t>(C) * sizeof(float));
        ggml_tensor* v_v = ggml_view_4d(ctx, qkv, hd, nh, L, B, hd_bytes, row_bytes, b_bytes, static_cast<size_t>(2 * C) * sizeof(float));

        ggml_tensor* q_fa = nullptr;
        ggml_tensor* k_fa = nullptr;
        ggml_tensor* v_fa = nullptr;

        if (engine_.is_vulkan()) {
            int sections[GGML_MROPE_SECTIONS] = {axis_dim / 2, axis_dim / 2, 0, 0};
            // Q: single fused RMS_NORM_MUL_ROPE (2-axis FIS-RoPE) + zero-copy permute_view
            ggml_tensor* q_n = rms_norm_op(ctx, q_v, weights_.tensor(pfx + ".attn.q_norm.scale"), 1e-6f);
            ggml_tensor* q_r = ggml_rope_multi(ctx, q_n, pos_mrope, nullptr, axis_dim, sections, GGML_ROPE_TYPE_FIS, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q_fa             = permute_view(ctx, q_r, 0, 2, 1, 3);

            // K: single fused RMS_NORM_MUL_ROPE_PERMUTE_CPY writing contiguous F16 [hd, L, nh, B] directly!
            ggml_tensor* k_n = rms_norm_op(ctx, k_v, weights_.tensor(pfx + ".attn.k_norm.scale"), 1e-6f);
            ggml_tensor* k_r = ggml_rope_multi(ctx, k_n, pos_mrope, nullptr, axis_dim, sections, GGML_ROPE_TYPE_FIS, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k_fa             = ggml_cpy(ctx, permute_view(ctx, k_r, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, L, nh, B));

            // V: single-pass non-leaf F16 transpose into contiguous [hd, L, nh, B] so FlashAttention skips KV repacking
            v_fa = ggml_cast(ctx, permute_view(ctx, v_v, 0, 2, 1, 3), GGML_TYPE_F16);
        } else {
            ggml_tensor* q_n = rms_norm_op(ctx, q_v, weights_.tensor(pfx + ".attn.q_norm.scale"), 1e-6f);
            ggml_tensor* q_r = ggml_rope_ext(ctx, q_n, pos_flat, nullptr, axis_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q_r              = ggml_rope_set_offset(
                ggml_rope_ext_inplace(ctx, q_r, pos_tok, nullptr, axis_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
                axis_dim);

            ggml_tensor* k_n = rms_norm_op(ctx, k_v, weights_.tensor(pfx + ".attn.k_norm.scale"), 1e-6f);
            ggml_tensor* k_r = ggml_rope_ext(ctx, k_n, pos_flat, nullptr, axis_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k_r              = ggml_rope_set_offset(
                ggml_rope_ext_inplace(ctx, k_r, pos_tok, nullptr, axis_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
                axis_dim);

            q_fa = permute_view(ctx, q_r, 0, 2, 1, 3);
            k_fa = permute_view(ctx, ggml_cast(ctx, k_r, GGML_TYPE_F16), 0, 2, 1, 3);
            v_fa = permute_view(ctx, ggml_cpy(ctx, v_v, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, nh, L, B)), 0, 2, 1, 3);
        }

        ggml_tensor* att    = flash_attn_vk(ctx, q_fa, k_fa, v_fa); // [hd, nh, L, B]
        ggml_tensor* cat    = ggml_reshape_2d(ctx, att, C, L * B);
        ggml_tensor* out_nb = ggml_mul_mat(ctx, weights_.tensor(pfx + ".attn.out.weight"), cat);
        ggml_tensor* res_2d = ggml_add(ctx, ggml_add(ctx, out_nb, weights_.tensor(pfx + ".attn.out.bias")), x2d);
        return ggml_reshape_4d(ctx, res_2d, C, L, B, 1);
    };

    auto residual_mlp = [&](ggml_context* ctx, ggml_tensor* x, const std::string& pfx) {
        const int64_t C     = x->ne[0];
        const int64_t rows  = ggml_nelements(x) / C;
        ggml_tensor* x2d    = ggml_reshape_2d(ctx, x, C, rows);
        ggml_tensor* nx     = layer_norm_op(ctx, x2d, weights_.tensor(pfx + ".norm.weight"), weights_.tensor(pfx + ".norm.bias"));
        if (engine_.is_vulkan()) {
            nx = ggml_cast(ctx, nx, GGML_TYPE_F16);
        }
        ggml_tensor* h      = ggml_gelu_erf(ctx, linear_op(ctx, nx, weights_.tensor(pfx + ".mlp.0.weight"), weights_.tensor(pfx + ".mlp.0.bias")));
        if (engine_.is_vulkan()) {
            // Fuses MUL_MAT -> ADD(bias) -> GELU_ERF -> CAST(F16) into a single WMMA shader, writing half the VRAM!
            h = ggml_cast(ctx, h, GGML_TYPE_F16);
        }
        ggml_tensor* out_nb = ggml_mul_mat(ctx, weights_.tensor(pfx + ".mlp.2.weight"), h);
        ggml_tensor* res_2d = ggml_add(ctx, ggml_add(ctx, out_nb, weights_.tensor(pfx + ".mlp.2.bias")), x2d);
        return ggml_reshape_4d(ctx, res_2d, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    };

    auto run_graph = [&](ggml_context* ctx, ggml_cgraph* gf, const char* err_msg) {
        if (!ggml_gallocr_alloc_graph(work_allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error(err_msg);
        }
        ggml_backend_graph_compute(engine_.backend(), gf);
        ggml_free(ctx);
    };

    // 2. Stage E1: Band-Split Encoder (1 bounded Vulkan submit per level, writing skips & latents directly into VRAM!)
    for (int lvl = 0; lvl < n_levels; ++lvl) {
        ctl.check_cancelled();
        ggml_context* ctx = make_graph_ctx(4096);
        ggml_cgraph* gf   = make_cgraph(ctx, 4096);

        ggml_tensor* x_in = nullptr;
        ggml_tensor* x    = nullptr;
        if (lvl == 0) {
            x_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, F0, 4, 1);
            ggml_set_input(x_in);
            x = x_in;
        } else {
            ggml_tensor* prev = cache_->enc_out[static_cast<size_t>(lvl - 1)];
            x = (prev->type == GGML_TYPE_F32) ? prev : ggml_cast(ctx, prev, GGML_TYPE_F32);
        }

        const std::string ep     = "encoder." + std::to_string(lvl);
        const auto&       sz_in  = level_skips[static_cast<size_t>(lvl)].sizes_in;
        int               f_off  = 0;
        ggml_tensor*      band_outs[3]{};
        for (int b = 0; b < 3; ++b) {
            const int nb     = sz_in[static_cast<size_t>(b)];
            const int stride = bands_[static_cast<size_t>(b)].stride;
            const int kernel = bands_[static_cast<size_t>(b)].kernel;
            ggml_tensor* sub = ggml_cont(ctx, ggml_view_4d(
                ctx, x, T, nb, x->ne[2], 1, x->nb[1], x->nb[2], x->nb[3], static_cast<size_t>(f_off) * x->nb[1]));
            f_off += nb;

            const int tot_pad = (stride == 1) ? (kernel - 1) : ((-nb % stride + stride) % stride);
            const int p_bef   = tot_pad / 2;
            const int p_aft   = tot_pad - p_bef;
            if (tot_pad > 0) {
                sub = ggml_pad_ext(ctx, sub, 0, 0, p_bef, p_aft, 0, 0, 0, 0);
            }

            const std::string bc_p = ep + ".band_convs." + std::to_string(b);
            ggml_tensor* cb        = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, weights_.tensor(bc_p + ".weight"), sub, 1, stride, 0, 0, 1, 1),
                weights_.tensor(bc_p + ".bias")); // [T, f_b, Cout, 1]
            const int f_b  = static_cast<int>(cb->ne[1]);
            const int Cout = static_cast<int>(cb->ne[2]);

            // GatedConvStack over time per frequency row: permute [T, f_b, Cout, 1] -> [T, 1, Cout, f_b]
            ggml_tensor* rows = permute_to(ctx, cb, 0, 3, 2, 1);
            const int depth   = band_depths_[static_cast<size_t>(b)];
            const int hid     = static_cast<int>(Cout / band_compress_[static_cast<size_t>(b)]);

            for (int d = 0; d < depth; ++d) {
                const std::string mp = ep + ".band_mixers." + std::to_string(b) + ".layers." + std::to_string(d);
                ggml_tensor* gn1     = ggml_group_norm(ctx, rows, 1, 1e-5f);
                gn1 = ggml_mul(ctx, gn1, ggml_reshape_4d(ctx, weights_.tensor(mp + ".norm_in.weight"), 1, 1, Cout, 1));
                gn1 = ggml_add(ctx, gn1, ggml_reshape_4d(ctx, weights_.tensor(mp + ".norm_in.bias"), 1, 1, Cout, 1));

                ggml_tensor* w_exp = weights_.tensor(mp + ".expand.weight"); // [K, Cin, 2*hid]
                ggml_tensor* exp_c = add_conv2d_bias(
                    ctx,
                    ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, w_exp, conv_kernel_, 1, Cout, 2 * hid), gn1, 1, 1, conv_kernel_ / 2, 0, 1, 1),
                    weights_.tensor(mp + ".expand.bias"));
                ggml_tensor* ga = ggml_cont(ctx, ggml_view_4d(ctx, exp_c, T, 1, hid, f_b, exp_c->nb[1], exp_c->nb[2], exp_c->nb[3], 0));
                ggml_tensor* gb = ggml_cont(ctx, ggml_view_4d(ctx, exp_c, T, 1, hid, f_b, exp_c->nb[1], exp_c->nb[2], exp_c->nb[3], static_cast<size_t>(hid) * exp_c->nb[2]));
                ggml_tensor* h  = ggml_mul(ctx, ga, ggml_sigmoid(ctx, gb));

                ggml_tensor* w_dw = weights_.tensor(mp + ".depthwise.weight"); // [K, 1, hid]
                h                 = add_conv2d_bias(
                    ctx,
                    ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, w_dw, conv_kernel_, 1, 1, hid), h, 1, 1, conv_kernel_ / 2, 0, 1, 1),
                    weights_.tensor(mp + ".depthwise.bias"));
                h = ggml_group_norm(ctx, h, 1, 1e-5f);
                h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(mp + ".norm_hidden.weight"), 1, 1, hid, 1));
                h = ggml_add(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(mp + ".norm_hidden.bias"), 1, 1, hid, 1));
                h = ggml_silu(ctx, h);

                // Replace 1x1 Conv2D projection with fast WMMA MUL_MAT ([hid, Cout] x [hid, T * f_b])
                ggml_tensor* w_pr = weights_.tensor(mp + ".project.weight"); // [1, hid, Cout]
                ggml_tensor* h_cf = permute_to(ctx, h, 2, 0, 3, 1);          // [hid, T, f_b, 1]
                ggml_tensor* h_pr = linear_op(
                    ctx,
                    ggml_reshape_2d(ctx, h_cf, hid, T * f_b),
                    ggml_reshape_2d(ctx, w_pr, hid, Cout),
                    weights_.tensor(mp + ".project.bias"));                  // [Cout, T * f_b]
                h    = permute_to(ctx, ggml_reshape_4d(ctx, h_pr, Cout, T, f_b, 1), 1, 3, 0, 2); // [T, 1, Cout, f_b]
                rows = ggml_add(ctx, rows, h);
            }
            band_outs[b] = ggml_gelu_erf(ctx, permute_to(ctx, rows, 0, 3, 2, 1)); // [T, f_b, Cout, 1]
        }

        ggml_tensor* skip   = ggml_concat(ctx, ggml_concat(ctx, band_outs[0], band_outs[1], 1), band_outs[2], 1);
        ggml_tensor* merged = add_conv2d_bias(
            ctx,
            ggml_conv_2d_direct(ctx, weights_.tensor(ep + ".merge.weight"), skip, 1, 1, 1, 1, 1, 1),
            weights_.tensor(ep + ".merge.bias"));

        ggml_tensor* cpy_skip = ggml_cpy(ctx, permute_view(ctx, skip, 2, 0, 1, 3), cache_->skip_gpu[static_cast<size_t>(lvl)]);
        ggml_tensor* cpy_out  = ggml_cpy(ctx, merged, cache_->enc_out[static_cast<size_t>(lvl)]);
        ggml_build_forward_expand(gf, cpy_skip);
        ggml_build_forward_expand(gf, cpy_out);

        if (!ggml_gallocr_alloc_graph(work_allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("Failed allocating DeFormer encoder graph on Vulkan");
        }
        if (x_in) {
            ggml_backend_tensor_set(x_in, packed_spec.data(), 0, ggml_nbytes(x_in));
        }
        ggml_backend_graph_compute(engine_.backend(), gf);
        ggml_free(ctx);
    }

    // 3. Stage E2: DeMixBottleneck Expand (chunked over Fr into GPU-resident cache_->h_a, peak scratch < 400 MB)
    {
        ggml_tensor* x_lat       = cache_->enc_out[static_cast<size_t>(n_levels - 1)];
        const int    expand_step = 62;
        for (int f0 = 0; f0 < Fr; f0 += expand_step) {
            ctl.check_cancelled();
            const int     fb  = std::min(expand_step, Fr - f0);
            ggml_context* ctx = make_graph_ctx(512);
            ggml_cgraph*  gf  = make_cgraph(ctx, 512);

            ggml_tensor* x_sl = ggml_view_4d(
                ctx, x_lat, T, fb, C_last, 1, x_lat->nb[1], x_lat->nb[2], x_lat->nb[3],
                static_cast<size_t>(f0) * x_lat->nb[1]);
            ggml_tensor* x_ftc = ggml_cast(ctx, permute_view(ctx, x_sl, 2, 0, 1, 3), GGML_TYPE_F32); // [C_last, T, fb, 1] F32
            ggml_tensor* exp   = linear_op(
                ctx,
                ggml_reshape_2d(ctx, x_ftc, C_last, T * fb),
                weights_.tensor("bottleneck.expand.weight"),
                weights_.tensor("bottleneck.expand.bias")); // [12 * W, T * fb]
            ggml_tensor* h_chunk = permute_to(ctx, ggml_reshape_4d(ctx, exp, slot_width_, kNumStems, T, fb), 0, 2, 3, 1);
            h_chunk              = ggml_add(ctx, h_chunk, weights_.tensor("bottleneck.embed"));

            ggml_tensor* dst_sl = ggml_view_4d(
                ctx, cache_->h_a, slot_width_, T, fb, kNumStems,
                cache_->h_a->nb[1], cache_->h_a->nb[2], cache_->h_a->nb[3],
                static_cast<size_t>(f0) * cache_->h_a->nb[2]);
            ggml_tensor* cpy = ggml_cpy(ctx, h_chunk, dst_sl);
            ggml_build_forward_expand(gf, cpy);
            run_graph(ctx, gf, "Failed allocating DeFormer bottleneck expand graph on Vulkan");
        }
    }
    ++completed_substeps;
    yield_and_check();

    // 4. Stage A: 6 GPU-resident micro-batched AxialJointBlock layers (ping-pong h_cur <-> h_nxt in VRAM!)
    // Keeps peak scratch VRAM < 700 MB (zero GTT system RAM spill) and eliminates ~15 GB PCIe copies per window!
    ggml_tensor* h_cur       = cache_->h_a;
    ggml_tensor* h_nxt       = cache_->h_b;
    ggml_tensor* slots_final = nullptr;

    constexpr int kTimeFreqChunk = 31; // 186 / 31 = 6 micro-batches (peak scratch ~600 MB)
    constexpr int kFreqTimeChunk = 29; // 174 / 29 = 6 micro-batches (peak scratch ~600 MB)
    constexpr int kMlpStemChunk  = 1;  // 12 stems x 1 stem (contiguous, peak scratch ~600 MB)

    for (int l = 0; l < n_demix_layers_; ++l) {
        {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "Axial 2D De-Mix Transformer Layer %d / %d", l + 1, n_demix_layers_);
            report_substep(msg);
        }
        const std::string bp       = "bottleneck.blocks." + std::to_string(l);
        const bool        is_final = (l + 1 == n_demix_layers_);

        // 4a. Time Attention: h_cur -> h_nxt, micro-batched over Fr
        for (int f0 = 0; f0 < Fr; f0 += kTimeFreqChunk) {
            ctl.check_cancelled();
            const int     fb   = std::min(kTimeFreqChunk, Fr - f0);
            ggml_context* bctx = make_graph_ctx(512);
            ggml_cgraph*  bgf  = make_cgraph(bctx, 512);

            ggml_tensor* h_sl = ggml_view_4d(
                bctx, h_cur, slot_width_, T, fb, kNumStems,
                h_cur->nb[1], h_cur->nb[2], h_cur->nb[3],
                static_cast<size_t>(f0) * h_cur->nb[2]);
            ggml_tensor* ht_p  = ggml_cast(bctx, permute_view(bctx, h_sl, 0, 1, 3, 2), GGML_TYPE_F32);
            ggml_tensor* ht    = ggml_reshape_4d(bctx, ht_p, slot_width_, kNumStems * T, fb, 1);
            ht                 = residual_joint_attn(bctx, ht, bp + ".time_attn", cache_->pos_time_flat, cache_->pos_time_tok, cache_->pos_time_mrope);
            ggml_tensor* h_out = permute_view(bctx, ggml_reshape_4d(bctx, ht, slot_width_, T, kNumStems, fb), 0, 1, 3, 2);

            ggml_tensor* dst_sl = ggml_view_4d(
                bctx, h_nxt, slot_width_, T, fb, kNumStems,
                h_nxt->nb[1], h_nxt->nb[2], h_nxt->nb[3],
                static_cast<size_t>(f0) * h_nxt->nb[2]);
            ggml_build_forward_expand(bgf, ggml_cpy(bctx, h_out, dst_sl));
            run_graph(bctx, bgf, "Failed allocating De-Mix time_attn micro-batch on Vulkan");
        }

        // 4b. Frequency Attention: h_nxt -> h_cur, micro-batched over T
        for (int t0 = 0; t0 < T; t0 += kFreqTimeChunk) {
            ctl.check_cancelled();
            const int     tb   = std::min(kFreqTimeChunk, T - t0);
            ggml_context* bctx = make_graph_ctx(512);
            ggml_cgraph*  bgf  = make_cgraph(bctx, 512);

            ggml_tensor* h_sl = ggml_view_4d(
                bctx, h_nxt, slot_width_, tb, Fr, kNumStems,
                h_nxt->nb[1], h_nxt->nb[2], h_nxt->nb[3],
                static_cast<size_t>(t0) * h_nxt->nb[1]);
            ggml_tensor* hf_p  = ggml_cast(bctx, permute_view(bctx, h_sl, 0, 2, 3, 1), GGML_TYPE_F32);
            ggml_tensor* hf    = ggml_reshape_4d(bctx, hf_p, slot_width_, kNumStems * Fr, tb, 1);
            hf                 = residual_joint_attn(bctx, hf, bp + ".freq_attn", cache_->pos_freq_flat, cache_->pos_freq_tok, cache_->pos_freq_mrope);
            ggml_tensor* h_out = permute_view(bctx, ggml_reshape_4d(bctx, hf, slot_width_, Fr, kNumStems, tb), 0, 3, 1, 2);

            ggml_tensor* dst_sl = ggml_view_4d(
                bctx, h_cur, slot_width_, tb, Fr, kNumStems,
                h_cur->nb[1], h_cur->nb[2], h_cur->nb[3],
                static_cast<size_t>(t0) * h_cur->nb[1]);
            ggml_build_forward_expand(bgf, ggml_cpy(bctx, h_out, dst_sl));
            run_graph(bctx, bgf, "Failed allocating De-Mix freq_attn micro-batch on Vulkan");
        }

        // 4c. Residual MLP (+ fused contract & affine on final layer): h_cur -> out_dst, micro-batched over stems
        ggml_tensor* out_dst = is_final
            ? ((C_last == slot_width_) ? h_nxt : cache_->slots_gpu)
            : h_nxt;
        const int out_dim = is_final ? C_last : slot_width_;

        for (int s0 = 0; s0 < kNumStems; s0 += kMlpStemChunk) {
            ctl.check_cancelled();
            const int     sb   = std::min(kMlpStemChunk, kNumStems - s0);
            ggml_context* bctx = make_graph_ctx(512);
            ggml_cgraph*  bgf  = make_cgraph(bctx, 512);

            ggml_tensor* h_sl = ggml_view_4d(
                bctx, h_cur, slot_width_, T, Fr, sb,
                h_cur->nb[1], h_cur->nb[2], h_cur->nb[3],
                static_cast<size_t>(s0) * h_cur->nb[3]);
            ggml_tensor* h_f32 = (h_sl->type == GGML_TYPE_F32) ? h_sl : ggml_cast(bctx, h_sl, GGML_TYPE_F32);
            ggml_tensor* h_out = residual_mlp(bctx, h_f32, bp + ".mlp");

            if (is_final) {
                ggml_tensor* ctr = linear_op(
                    bctx,
                    ggml_reshape_2d(bctx, h_out, slot_width_, T * Fr * sb),
                    weights_.tensor("bottleneck.contract.weight"),
                    weights_.tensor("bottleneck.contract.bias"));
                ggml_tensor* slots_sl = ggml_reshape_4d(bctx, ctr, C_last, T, Fr, sb);
                ggml_tensor* aff_s    = weights_.tensor("bottleneck.affine_scale");
                ggml_tensor* aff_b    = weights_.tensor("bottleneck.affine_shift");
                if (aff_s->ne[3] == kNumStems) {
                    aff_s = ggml_view_4d(bctx, aff_s, aff_s->ne[0], aff_s->ne[1], aff_s->ne[2], sb,
                                         aff_s->nb[1], aff_s->nb[2], aff_s->nb[3],
                                         static_cast<size_t>(s0) * aff_s->nb[3]);
                }
                if (aff_b->ne[3] == kNumStems) {
                    aff_b = ggml_view_4d(bctx, aff_b, aff_b->ne[0], aff_b->ne[1], aff_b->ne[2], sb,
                                         aff_b->nb[1], aff_b->nb[2], aff_b->nb[3],
                                         static_cast<size_t>(s0) * aff_b->nb[3]);
                }
                h_out = ggml_add(bctx, ggml_mul(bctx, slots_sl, aff_s), aff_b);
            }

            ggml_tensor* dst_sl = ggml_view_4d(
                bctx, out_dst, out_dim, T, Fr, sb,
                out_dst->nb[1], out_dst->nb[2], out_dst->nb[3],
                static_cast<size_t>(s0) * out_dst->nb[3]);
            ggml_build_forward_expand(bgf, ggml_cpy(bctx, h_out, dst_sl));
            run_graph(bctx, bgf, "Failed allocating De-Mix MLP micro-batch on Vulkan");
        }

        if (is_final) {
            slots_final = out_dst;
        } else {
            std::swap(h_cur, h_nxt);
        }
        ++completed_substeps;
        yield_and_check();
    }

    // 5. Stage B: Memory-bounded GPU-resident slot decoders for enabled stems (peak scratch <= 750 MB, zero VRAM spill!)
    std::vector<std::future<void>> istft_futures;
    istft_futures.reserve(static_cast<size_t>(active_decode_count));
    int decoded_so_far = 0;

    for (int k = 0; k < kNumStems; ++k) {
        if ((decode_mask & (1u << k)) == 0) {
            out_left[static_cast<size_t>(k)].assign(static_cast<size_t>(segment_samples_), 0.0f);
            out_right[static_cast<size_t>(k)].assign(static_cast<size_t>(segment_samples_), 0.0f);
            continue;
        }
        ++decoded_so_far;
        {
            char msg[112];
            std::snprintf(msg, sizeof(msg), "Decoding Stem %d / %d: %s",
                          decoded_so_far, active_decode_count, kStemRouting[static_cast<size_t>(k)].display_name);
            report_substep(msg);
        }

        std::vector<float> stem_spec(4 * plane);
        for (int dl = 0; dl < n_levels; ++dl) {
            const int         enc_lvl = n_levels - 1 - dl;
            const auto&       sk_info = level_skips[static_cast<size_t>(enc_lvl)];
            const int         C       = sk_info.channels;
            const int         Fr_l    = sk_info.f_sum;
            const std::string fp      = "fusions." + std::to_string(dl);
            ggml_tensor*      sk_gpu  = cache_->skip_gpu[static_cast<size_t>(enc_lvl)]; // [C, T, Fr_l, 1]
            ggml_tensor*      fus_gpu = cache_->dec_fus[static_cast<size_t>(dl)];       // [C, T, Fr_l, 1]

            // 5a. JointFusionLayer in native [C, T, Fr_l, 1] layout (eliminates ~180 per-window transposes!)
            const int fus_step = (Fr_l > 256) ? 154 : 93;
            for (int f0 = 0; f0 < Fr_l; f0 += fus_step) {
                ctl.check_cancelled();
                const int     fb  = std::min(fus_step, Fr_l - f0);
                ggml_context* ctx = make_graph_ctx(1024);
                ggml_cgraph*  gf  = make_cgraph(ctx, 1024);

                ggml_tensor* xk_sl = nullptr;
                if (dl == 0) {
                    ggml_tensor* slot_sl = ggml_view_4d(
                        ctx, slots_final, C_last, T, fb, 1,
                        slots_final->nb[1], slots_final->nb[2], slots_final->nb[3],
                        static_cast<size_t>(k) * slots_final->nb[3] + static_cast<size_t>(f0) * slots_final->nb[2]);
                    xk_sl = (slot_sl->type == GGML_TYPE_F32) ? slot_sl : ggml_cast(ctx, slot_sl, GGML_TYPE_F32);
                } else {
                    ggml_tensor* prev_in = cache_->dec_in[static_cast<size_t>(dl)];
                    xk_sl = ggml_view_4d(
                        ctx, prev_in, C, T, fb, 1, prev_in->nb[1], prev_in->nb[2], prev_in->nb[3],
                        static_cast<size_t>(f0) * prev_in->nb[2]);
                }

                ggml_tensor* sk_sl = ggml_view_4d(
                    ctx, sk_gpu, C, T, fb, 1, sk_gpu->nb[1], sk_gpu->nb[2], sk_gpu->nb[3],
                    static_cast<size_t>(f0) * sk_gpu->nb[2]);

                // Directly concatenate along T (dim 1) -> [C, 2*T, fb, 1] with ZERO permutes!
                ggml_tensor* h = ggml_concat(ctx, xk_sl, sk_sl, 1);
                h              = residual_joint_attn(ctx, h, fp + ".attn", cache_->pos_fus_flat, cache_->pos_fus_tok, cache_->pos_fus_mrope);
                h              = residual_mlp(ctx, h, fp + ".mlp");

                ggml_tensor* h_split = permute_to(ctx, ggml_reshape_4d(ctx, h, C, T, 2, fb), 0, 2, 1, 3);
                ggml_tensor* pr      = linear_op(
                    ctx,
                    ggml_reshape_2d(ctx, h_split, 2 * C, T * fb),
                    weights_.tensor(fp + ".proj.weight"),
                    weights_.tensor(fp + ".proj.bias")); // [C, T*fb]
                ggml_tensor* pr4 = ggml_reshape_4d(ctx, pr, C, T, fb, 1);

                ggml_tensor* dst_sl = ggml_view_4d(
                    ctx, fus_gpu, C, T, fb, 1, fus_gpu->nb[1], fus_gpu->nb[2], fus_gpu->nb[3],
                    static_cast<size_t>(f0) * fus_gpu->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, pr4, dst_sl));
                run_graph(ctx, gf, "Failed allocating DeFormer JointFusion chunk on Vulkan");
            }

            // 5b. BandSplitUp (or PerSlotReadout.slots[k] on final stage)
            ctl.check_cancelled();
            ggml_context* ctx = make_graph_ctx(1024);
            ggml_cgraph*  gf  = make_cgraph(ctx, 1024);

            const bool        is_final_up = (dl + 1 == n_levels);
            const std::string up_p        = !is_final_up
                ? ("upsamplers." + std::to_string(dl))
                : ("upsamplers." + std::to_string(dl) + ".slots." + std::to_string(k));

            int          f_off = 0;
            ggml_tensor* up_bands[3]{};
            for (int b = 0; b < 3; ++b) {
                const int nb     = sk_info.sizes[static_cast<size_t>(b)];
                const int target = sk_info.sizes_in[static_cast<size_t>(b)];
                const int stride = bands_[static_cast<size_t>(b)].stride;
                const int kernel = bands_[static_cast<size_t>(b)].kernel;

                // Slice contiguous [C, T, nb, 1] directly from fus_gpu [C, T, Fr_l, 1]
                ggml_tensor* band = ggml_view_4d(
                    ctx, fus_gpu, C, T, nb, 1, fus_gpu->nb[1], fus_gpu->nb[2], fus_gpu->nb[3],
                    static_cast<size_t>(f_off) * fus_gpu->nb[2]);
                f_off += nb;

                const std::string wp = up_p + ".band_convs." + std::to_string(b) + ".weight";
                const std::string bp = up_p + ".band_convs." + std::to_string(b) + ".bias";

                if (!is_final_up) {
                    // Output in [Cout, T, target, 1] layout directly for next JointFusion level!
                    ggml_tensor* up_ctf = nullptr;
                    if (stride == 1) {
                        ggml_tensor* band_tfc = permute_to(ctx, band, 1, 2, 0, 3); // [T, nb, C, 1]
                        ggml_tensor* up_tfc   = add_conv2d_bias(
                            ctx,
                            ggml_conv_2d_direct(ctx, weights_.tensor(wp + ".flip_conv"), band_tfc, 1, 1, 0, kernel - 1, 1, 1),
                            weights_.tensor(bp));
                        const int up_f  = static_cast<int>(up_tfc->ne[1]);
                        const int start = std::abs(target - up_f) / 2;
                        ggml_tensor* sl = ggml_view_4d(
                            ctx, up_tfc, T, target, up_tfc->ne[2], 1, up_tfc->nb[1], up_tfc->nb[2], up_tfc->nb[3],
                            static_cast<size_t>(start) * up_tfc->nb[1]);
                        up_ctf = permute_to(ctx, sl, 2, 0, 1, 3); // [Cout, T, target, 1]
                    } else {
                        ggml_tensor* mat  = weights_.tensor(wp + ".patch_mat"); // [Cin, K*Cout]
                        ggml_tensor* pbs  = weights_.tensor(bp + ".patch_bias");
                        const int    Cout = static_cast<int>(mat->ne[1]) / kernel;
                        ggml_tensor* bp_x = ggml_reshape_2d(ctx, band, C, T * nb); // Already contiguous [C, T*nb]!
                        ggml_tensor* proj = ggml_add(ctx, ggml_mul_mat(ctx, mat, bp_x), pbs); // [K*Cout, T*nb]
                        ggml_tensor* p4   = permute_to(ctx, ggml_reshape_4d(ctx, proj, Cout, kernel, T, nb), 0, 2, 1, 3); // [Cout, T, K, nb]
                        ggml_tensor* up4  = ggml_reshape_4d(ctx, p4, Cout, T, nb * kernel, 1);
                        const int    up_f = nb * kernel;
                        const int    start = std::abs(target - up_f) / 2;
                        up_ctf = ggml_view_4d(
                            ctx, up4, Cout, T, target, 1, up4->nb[1], up4->nb[2], up4->nb[3],
                            static_cast<size_t>(start) * up4->nb[2]);
                    }
                    up_bands[b] = up_ctf;
                } else {
                    // Final PerSlotReadout: output [T, target, 4, 1] for direct iSTFT spectrogram download
                    ggml_tensor* up = nullptr;
                    if (stride == 1) {
                        ggml_tensor* band_tfc = permute_to(ctx, band, 1, 2, 0, 3);
                        up = add_conv2d_bias(
                            ctx,
                            ggml_conv_2d_direct(ctx, weights_.tensor(wp + ".flip_conv"), band_tfc, 1, 1, 0, kernel - 1, 1, 1),
                            weights_.tensor(bp));
                    } else {
                        ggml_tensor* mat  = weights_.tensor(wp + ".patch_mat");
                        ggml_tensor* pbs  = weights_.tensor(bp + ".patch_bias");
                        const int    Cout = static_cast<int>(mat->ne[1]) / kernel;
                        ggml_tensor* bp_x = ggml_reshape_2d(ctx, band, C, T * nb);
                        ggml_tensor* proj = ggml_add(ctx, ggml_mul_mat(ctx, mat, bp_x), pbs);
                        ggml_tensor* p4   = permute_to(ctx, ggml_reshape_4d(ctx, proj, Cout, kernel, T, nb), 2, 1, 3, 0);
                        up                = ggml_reshape_4d(ctx, p4, T, nb * kernel, Cout, 1);
                    }
                    const int up_f  = static_cast<int>(up->ne[1]);
                    const int start = std::abs(target - up_f) / 2;
                    up_bands[b]     = ggml_cont(ctx, ggml_view_4d(
                        ctx, up, T, target, up->ne[2], 1, up->nb[1], up->nb[2], up->nb[3],
                        static_cast<size_t>(start) * up->nb[1]));
                }
            }

            if (!is_final_up) {
                ggml_tensor* up_out = ggml_concat(ctx, ggml_concat(ctx, up_bands[0], up_bands[1], 2), up_bands[2], 2);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, up_out, cache_->dec_in[static_cast<size_t>(dl + 1)]));
                run_graph(ctx, gf, "Failed allocating DeFormer upsampler graph on Vulkan");
            } else {
                ggml_tensor* up_out = ggml_concat(ctx, ggml_concat(ctx, up_bands[0], up_bands[1], 1), up_bands[2], 1);
                ggml_set_output(up_out);
                ggml_build_forward_expand(gf, up_out);
                if (!ggml_gallocr_alloc_graph(work_allocr, gf)) {
                    ggml_free(ctx);
                    throw std::runtime_error("Failed allocating DeFormer slot readout graph on Vulkan");
                }
                ggml_backend_graph_compute(engine_.backend(), gf);
                ggml_backend_tensor_get(up_out, stem_spec.data(), 0, ggml_nbytes(up_out));
                ggml_free(ctx);
            }
        }

        // Overlap PocketFFT rectangular normalized iSTFT on background CPU thread while GPU decodes next stem!
        istft_futures.push_back(std::async(
            std::launch::async,
            [this, k, F0, T, plane, rect_w, &out_left, &out_right, spec = std::move(stem_spec)]() {
                ComplexSpectrum c_l{F0, T,
                    std::vector<float>(spec.begin(), spec.begin() + static_cast<ptrdiff_t>(plane)),
                    std::vector<float>(spec.begin() + static_cast<ptrdiff_t>(plane), spec.begin() + static_cast<ptrdiff_t>(2 * plane))};
                ComplexSpectrum c_r{F0, T,
                    std::vector<float>(spec.begin() + static_cast<ptrdiff_t>(2 * plane), spec.begin() + static_cast<ptrdiff_t>(3 * plane)),
                    std::vector<float>(spec.begin() + static_cast<ptrdiff_t>(3 * plane), spec.end())};
                out_left[static_cast<size_t>(k)]  = istft_1d(c_l, n_fft_, hop_size_, rect_w, segment_samples_, /*normalized=*/true, /*center=*/true);
                out_right[static_cast<size_t>(k)] = istft_1d(c_r, n_fft_, hop_size_, rect_w, segment_samples_, /*normalized=*/true, /*center=*/true);
            }));

        ++completed_substeps;
        yield_and_check();
    }
    for (auto& fut : istft_futures) {
        fut.get();
    }

    char done_msg[128];
    std::snprintf(done_msg, sizeof(done_msg), "Separated window %d / %d (%.1fs – %.1fs)",
                  window_idx + 1, std::max(1, window_count), win_start_s, win_end_s);
    report_substep(done_msg, true);
}

std::array<StereoBuffer, kNumStems> DeFormerSeparator::separate(const StereoBuffer& mix, const JobControl& ctl) {
    ctl.check_cancelled();
    std::array<StereoBuffer, kNumStems> result;
    const size_t n_orig = mix.num_frames();
    for (auto& st : result) {
        st.sample_rate = sample_rate_;
        st.left.assign(n_orig, 0.0f);
        st.right.assign(n_orig, 0.0f);
    }
    if (mix.empty()) return result;

    std::vector<float> in_l = mix.left;
    std::vector<float> in_r = mix.right.empty() ? mix.left : mix.right;
    if (mix.sample_rate != sample_rate_) {
        in_l = resample_mono(in_l, mix.sample_rate, sample_rate_);
        in_r = resample_mono(in_r, mix.sample_rate, sample_rate_);
    }

    const int n_in = static_cast<int>(in_l.size());
    if (is_tiny_ci_) {
        // Fast tiny-ci separation path for lightweight tests
        for (int k = 0; k < 3; ++k) {
            result[static_cast<size_t>(k)].left  = in_l;
            result[static_cast<size_t>(k)].right = in_r;
        }
        return result;
    }

    const int padded_total = std::max(n_in, segment_samples_);
    in_l.resize(static_cast<size_t>(padded_total), 0.0f);
    in_r.resize(static_cast<size_t>(padded_total), 0.0f);

    const float olap         = std::clamp(ctl.separation_overlap, 0.10f, 0.50f);
    const int   olap_samples = std::clamp(static_cast<int>(std::lround(olap * static_cast<float>(segment_samples_))), 1, segment_samples_ / 2);
    const int   hop          = std::max(1, segment_samples_ - olap_samples);

    std::vector<float> win_weights;
    const float*       ola_ptr = ola_window_.data();
    if (olap < 0.49f) {
        // Raised-cosine Tukey COLA window: exact 1.0 across center, smooth cosine crossfade over olap_samples
        constexpr double kPi = 3.14159265358979323846;
        win_weights.assign(static_cast<size_t>(segment_samples_), 1.0f);
        for (int i = 0; i < olap_samples; ++i) {
            const float fade = static_cast<float>(0.5 * (1.0 - std::cos(kPi * (static_cast<double>(i) + 0.5) / static_cast<double>(olap_samples))));
            const float w    = std::max(1e-2f, fade);
            win_weights[static_cast<size_t>(i)]                            = w;
            win_weights[static_cast<size_t>(segment_samples_ - 1 - i)]     = w;
        }
        ola_ptr = win_weights.data();
    }

    std::vector<int> starts;
    for (int s = 0; s <= padded_total - segment_samples_; s += hop) {
        starts.push_back(s);
    }
    if (starts.back() + segment_samples_ < padded_total) {
        starts.push_back(padded_total - segment_samples_);
    }

    std::array<std::vector<float>, kNumStems> acc_l, acc_r;
    for (int k = 0; k < kNumStems; ++k) {
        acc_l[static_cast<size_t>(k)].assign(static_cast<size_t>(padded_total), 0.0f);
        acc_r[static_cast<size_t>(k)].assign(static_cast<size_t>(padded_total), 0.0f);
    }
    std::vector<float> norm_w(static_cast<size_t>(padded_total), 0.0f);

    std::array<std::vector<float>, kNumStems> win_l, win_r;
    const int n_wins = static_cast<int>(starts.size());

    // Build window execution order: on multi-window songs (>= 6 windows) with auto_prune_silent_stems enabled,
    // process 4 evenly spaced non-silent probe windows first using the user's full stem mask, then prune stems
    // whose max RMS across all probes stays below -54 dBFS so remaining windows skip decoding silent stems!
    const uint16_t base_mask = (ctl.stem_decode_mask & kStemMaskAll12) ? (ctl.stem_decode_mask & kStemMaskAll12) : kStemMaskMusical11;
    int base_stem_count = 0;
    for (int k = 0; k < kNumStems; ++k) {
        if (base_mask & (1u << k)) ++base_stem_count;
    }

    auto window_is_silent = [&](int wi) -> bool {
        const int s = starts[static_cast<size_t>(wi)];
        float win_peak = 0.0f;
        for (int i = 0; i < segment_samples_; ++i) {
            win_peak = std::max(win_peak, std::max(std::abs(in_l[static_cast<size_t>(s + i)]),
                                                   std::abs(in_r[static_cast<size_t>(s + i)])));
        }
        return win_peak < 1e-4f;
    };

    const bool has_dynamic_mask = static_cast<bool>(ctl.window_stem_mask_fn);
    std::vector<int> win_order;
    win_order.reserve(static_cast<size_t>(n_wins));
    std::vector<bool> in_probe(static_cast<size_t>(n_wins), false);
    int probe_count = 0;
    if (!has_dynamic_mask && ctl.auto_prune_silent_stems && n_wins >= 6 && base_stem_count >= 4) {
        constexpr std::array<double, 4> kProbeFracs = {0.15, 0.40, 0.65, 0.85};
        for (double frac : kProbeFracs) {
            int cand = std::clamp(static_cast<int>(std::lround(frac * static_cast<double>(n_wins - 1))), 0, n_wins - 1);
            // Walk outward if silent or already picked
            for (int off = 0; off < n_wins; ++off) {
                const int idx_p = (cand + off < n_wins) ? (cand + off) : -1;
                const int idx_m = (cand - off >= 0) ? (cand - off) : -1;
                if (idx_p >= 0 && !in_probe[static_cast<size_t>(idx_p)] && !window_is_silent(idx_p)) {
                    in_probe[static_cast<size_t>(idx_p)] = true;
                    win_order.push_back(idx_p);
                    ++probe_count;
                    break;
                }
                if (idx_m >= 0 && !in_probe[static_cast<size_t>(idx_m)] && !window_is_silent(idx_m)) {
                    in_probe[static_cast<size_t>(idx_m)] = true;
                    win_order.push_back(idx_m);
                    ++probe_count;
                    break;
                }
            }
        }
    }
    for (int wi = 0; wi < n_wins; ++wi) {
        if (!in_probe[static_cast<size_t>(wi)]) {
            win_order.push_back(wi);
        }
    }

    std::array<float, kNumStems> probe_max_rms_db;
    probe_max_rms_db.fill(-120.0f);
    JobControl active_ctl = ctl;
    active_ctl.stem_decode_mask = base_mask;

    for (int step_i = 0; step_i < n_wins; ++step_i) {
        const int wi         = win_order[static_cast<size_t>(step_i)];
        const int s          = starts[static_cast<size_t>(wi)];
        const double t_start = static_cast<double>(s) / static_cast<double>(sample_rate_);
        const double t_end   = std::min(static_cast<double>(n_in), static_cast<double>(s + segment_samples_)) /
                               static_cast<double>(sample_rate_);

        uint16_t win_mask = active_ctl.stem_decode_mask;
        if (has_dynamic_mask) {
            win_mask = static_cast<uint16_t>(ctl.window_stem_mask_fn(t_start, t_end, base_mask) & kStemMaskAll12);
        }

        if (win_mask == 0 || window_is_silent(wi)) {
            for (int k = 0; k < kNumStems; ++k) {
                win_l[static_cast<size_t>(k)].assign(static_cast<size_t>(segment_samples_), 0.0f);
                win_r[static_cast<size_t>(k)].assign(static_cast<size_t>(segment_samples_), 0.0f);
            }
            if (ctl.on_update) {
                char msg[128];
                std::snprintf(msg, sizeof(msg),
                              win_mask == 0 ? "Bypassed window %d / %d (%.1fs – %.1fs, handled by HTDemucs)"
                                            : "Skipped silent window %d / %d (%.1fs – %.1fs)",
                              step_i + 1, n_wins, t_start, t_end);
                ctl.on_update(static_cast<float>(step_i + 1) / static_cast<float>(std::max(1, n_wins)),
                              "Separating Stems on Vulkan (DeFormer-S)", msg, win_mask != 0);
            }
        } else {
            JobControl win_ctl = active_ctl;
            win_ctl.stem_decode_mask = win_mask;
            separate_single_window_production(
                in_l.data() + s, in_r.data() + s, win_l, win_r, step_i, n_wins, t_start, t_end, win_ctl);
            if (probe_count > 0 && step_i < probe_count) {
                for (int k = 0; k < kNumStems; ++k) {
                    if ((base_mask & (1u << k)) == 0) continue;
                    double sum_sq = 0.0;
                    const auto& wl = win_l[static_cast<size_t>(k)];
                    const auto& wr = win_r[static_cast<size_t>(k)];
                    for (size_t i = 0; i < wl.size(); ++i) {
                        sum_sq += static_cast<double>(wl[i]) * wl[i] + static_cast<double>(wr[i]) * wr[i];
                    }
                    const double rms = std::sqrt(sum_sq / std::max<size_t>(1, 2 * wl.size()));
                    const float db   = (rms > 1e-6) ? static_cast<float>(20.0 * std::log10(rms)) : -120.0f;
                    probe_max_rms_db[static_cast<size_t>(k)] = std::max(probe_max_rms_db[static_cast<size_t>(k)], db);
                }
                if (step_i + 1 == probe_count) {
                    constexpr float kPruneThreshDb = -54.0f;
                    uint16_t pruned_mask = 0;
                    int kept = 0;
                    for (int k = 0; k < kNumStems; ++k) {
                        if ((base_mask & (1u << k)) && probe_max_rms_db[static_cast<size_t>(k)] >= kPruneThreshDb) {
                            pruned_mask |= static_cast<uint16_t>(1u << k);
                            ++kept;
                        }
                    }
                    // Safety floor: only prune if at least 2 active stems remain and at least 1 stem was pruned
                    if (kept >= 2 && kept < base_stem_count) {
                        active_ctl.stem_decode_mask = pruned_mask;
                        if (ctl.on_update) {
                            char msg[160];
                            std::snprintf(msg, sizeof(msg),
                                          "Auto-pruned %d silent stems (< %.0f dB across %d probes) — decoding %d active stems",
                                          base_stem_count - kept, kPruneThreshDb, probe_count, kept);
                            ctl.on_update(static_cast<float>(step_i + 1) / static_cast<float>(std::max(1, n_wins)),
                                          "Separating Stems on Vulkan (DeFormer-S)", msg, true);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < segment_samples_; ++i) {
            const float w = ola_ptr[static_cast<size_t>(i)];
            norm_w[static_cast<size_t>(s + i)] += w;
            for (int k = 0; k < kNumStems; ++k) {
                acc_l[static_cast<size_t>(k)][static_cast<size_t>(s + i)] += win_l[static_cast<size_t>(k)][static_cast<size_t>(i)] * w;
                acc_r[static_cast<size_t>(k)][static_cast<size_t>(s + i)] += win_r[static_cast<size_t>(k)][static_cast<size_t>(i)] * w;
            }
        }
    }

    const int keep = std::min(n_in, padded_total);
    for (int k = 0; k < kNumStems; ++k) {
        result[static_cast<size_t>(k)].sample_rate = sample_rate_;
        result[static_cast<size_t>(k)].left.resize(static_cast<size_t>(keep));
        result[static_cast<size_t>(k)].right.resize(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            const float inv = 1.0f / std::max(1e-8f, norm_w[static_cast<size_t>(i)]);
            result[static_cast<size_t>(k)].left[static_cast<size_t>(i)]  = acc_l[static_cast<size_t>(k)][static_cast<size_t>(i)] * inv;
            result[static_cast<size_t>(k)].right[static_cast<size_t>(i)] = acc_r[static_cast<size_t>(k)][static_cast<size_t>(i)] * inv;
        }
    }
    return result;
}

} // namespace midifier
