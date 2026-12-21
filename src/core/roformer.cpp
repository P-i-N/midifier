#include "core/roformer.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace stem {

namespace {

ggml_context* make_rf_graph_ctx(size_t max_nodes = 16384) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (2 * 1024 * 1024);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml_init failed for MelBandRoFormer graph context");
    return ctx;
}

// Balanced binary-tree concat avoids O(N^2) prefix copying when joining 60 band tensors.
ggml_tensor* concat_tree(ggml_context* ctx, std::vector<ggml_tensor*> items, int dim) {
    if (items.empty()) throw std::runtime_error("concat_tree called on empty list");
    while (items.size() > 1) {
        std::vector<ggml_tensor*> next;
        next.reserve((items.size() + 1) / 2);
        for (size_t i = 0; i < items.size(); i += 2) {
            if (i + 1 < items.size()) {
                next.push_back(ggml_concat(ctx, items[i], items[i + 1], dim));
            } else {
                next.push_back(items[i]);
            }
        }
        items = std::move(next);
    }
    return items[0];
}

ggml_tensor* rms_norm_scaled(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma) {
    ggml_tensor* n = ggml_rms_norm(ctx, x, 1e-12f);
    return ggml_mul(ctx, n, gamma);
}

ggml_tensor* linear_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

} // namespace

MelBandRoFormerSeparator::MelBandRoFormerSeparator(
    const VulkanEngine&          engine,
    const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    sample_rate_   = static_cast<int>(weights_.get_u32("roformer.sample_rate", 44100));
    n_fft_         = static_cast<int>(weights_.get_u32("roformer.n_fft", 2048));
    hop_length_    = static_cast<int>(weights_.get_u32("roformer.hop_length", 441));
    chunk_samples_ = static_cast<int>(weights_.get_u32("roformer.chunk_samples", 352800));
    dim_           = static_cast<int>(weights_.get_u32("roformer.dim", 384));
    depth_         = static_cast<int>(weights_.get_u32("roformer.depth", 6));
    num_bands_     = static_cast<int>(weights_.get_u32("roformer.num_bands", 60));
    heads_         = static_cast<int>(weights_.get_u32("roformer.heads", 8));
    dim_head_      = static_cast<int>(weights_.get_u32("roformer.dim_head", 64));
    zero_dc_       = weights_.get_u32("roformer.zero_dc", 1) != 0;

    hann_window_   = weights_.read_tensor_f32("dsp.hann_window");
    inv_num_bands_ = weights_.read_tensor_f32("roformer.inv_num_bands");

    const auto bw_f = weights_.read_tensor_f32("roformer.band_widths");
    const auto fi_f = weights_.read_tensor_f32("roformer.freq_indices");
    band_widths_.resize(bw_f.size());
    band_dim_in_.resize(bw_f.size());
    band_freq_off_.resize(bw_f.size());
    band_dim_off_.resize(bw_f.size());

    int freq_acc = 0;
    int dim_acc  = 0;
    for (size_t b = 0; b < bw_f.size(); ++b) {
        const int w       = static_cast<int>(std::lround(bw_f[b]));
        band_widths_[b]   = w;
        band_dim_in_[b]   = 4 * w;
        band_freq_off_[b] = freq_acc;
        band_dim_off_[b]  = dim_acc;
        freq_acc += w;
        dim_acc  += 4 * w;
    }
    total_dim_in_ = dim_acc;

    freq_indices_.resize(fi_f.size());
    for (size_t i = 0; i < fi_f.size(); ++i) {
        freq_indices_[i] = static_cast<int>(std::lround(fi_f[i]));
    }

    if (static_cast<int>(band_widths_.size()) != num_bands_ ||
        static_cast<int>(freq_indices_.size()) != freq_acc) {
        throw std::runtime_error("Corrupted Mel-Band RoFormer band index tables in GGUF.");
    }

    work_allocr_ = ggml_gallocr_new(engine_.buffer_type());
    if (!work_allocr_) {
        throw std::runtime_error("Failed creating ggml_gallocr for MelBandRoFormerSeparator.");
    }
}

MelBandRoFormerSeparator::~MelBandRoFormerSeparator() {
    if (work_allocr_) {
        ggml_gallocr_free(work_allocr_);
        work_allocr_ = nullptr;
    }
}

StereoBuffer MelBandRoFormerSeparator::separate_vocals_window(
    const float* in_left,
    const float* in_right,
    int          n_samples) const {
    StereoBuffer out;
    out.sample_rate = sample_rate_;
    if (n_samples <= 0) return out;

    std::vector<float> sig_l(in_left, in_left + n_samples);
    std::vector<float> sig_r(in_right, in_right + n_samples);

    // 1. Exact STFT matching torch.stft(n_fft=2048, hop=441, win=2048, hann, normalized=False, center=True)
    const ComplexSpectrum sp_l = stft_1d(sig_l, n_fft_, hop_length_, hann_window_, /*normalized=*/false, /*center=*/true);
    const ComplexSpectrum sp_r = stft_1d(sig_r, n_fft_, hop_length_, hann_window_, /*normalized=*/false, /*center=*/true);
    const int n_bins = sp_l.n_bins;   // 1025
    const int T      = sp_l.n_frames; // 1 + n_samples / 441

    // 2. Pack stereo complex bins per band contiguously: band b occupies [band_dim_off[b]*T .. +dim_in[b]*T] as [dim_in[b], T]
    std::vector<float> x_packed(static_cast<size_t>(total_dim_in_) * static_cast<size_t>(T), 0.0f);
    for (int b = 0; b < num_bands_; ++b) {
        const int    w        = band_widths_[static_cast<size_t>(b)];
        const int    dim_in   = band_dim_in_[static_cast<size_t>(b)];
        const int    f_off    = band_freq_off_[static_cast<size_t>(b)];
        const size_t band_pos = static_cast<size_t>(band_dim_off_[static_cast<size_t>(b)]) * static_cast<size_t>(T);
        for (int t = 0; t < T; ++t) {
            float* dst = x_packed.data() + band_pos + static_cast<size_t>(t) * static_cast<size_t>(dim_in);
            for (int k = 0; k < w; ++k) {
                const int    f   = freq_indices_[static_cast<size_t>(f_off + k)];
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(T) + static_cast<size_t>(t);
                dst[4 * k + 0]   = sp_l.real[idx];
                dst[4 * k + 1]   = sp_l.imag[idx];
                dst[4 * k + 2]   = sp_r.real[idx];
                dst[4 * k + 3]   = sp_r.imag[idx];
            }
        }
    }

    // 3. Build unified Mel-Band RoFormer Vulkan compute graph
    ggml_context* ctx = make_rf_graph_ctx(16384);
    ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 16384, false);

    ggml_tensor* x_in_flat = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(total_dim_in_) * T);
    ggml_tensor* pos_t     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor* pos_f     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, num_bands_);
    ggml_set_input(x_in_flat);
    ggml_set_input(pos_t);
    ggml_set_input(pos_f);

    // 3a. BandSplit: 60 contiguous slices -> RMSNorm + Linear(dim_in[b] -> 384) -> stack [384, T, 60]
    std::vector<ggml_tensor*> bs_outs;
    bs_outs.reserve(static_cast<size_t>(num_bands_));
    for (int b = 0; b < num_bands_; ++b) {
        const int64_t dim_in = band_dim_in_[static_cast<size_t>(b)];
        const size_t  byte_o = static_cast<size_t>(band_dim_off_[static_cast<size_t>(b)]) * static_cast<size_t>(T) * sizeof(float);
        ggml_tensor* xb      = ggml_view_2d(ctx, x_in_flat, dim_in, T, static_cast<size_t>(dim_in) * sizeof(float), byte_o);
        const std::string bp = "bs." + std::to_string(b);
        xb = rms_norm_scaled(ctx, xb, weights_.tensor(bp + ".norm"));
        xb = linear_op(ctx, xb, weights_.tensor(bp + ".w"), weights_.tensor(bp + ".b")); // [384, T]
        bs_outs.push_back(ggml_reshape_3d(ctx, xb, dim_, T, 1));
    }
    ggml_tensor* x = concat_tree(ctx, std::move(bs_outs), 2); // [384, T, 60]

    // 3b. Transformer helper: x [384, L, B], pos [L] -> [384, L, B]
    const int64_t inner_dim = static_cast<int64_t>(heads_) * static_cast<int64_t>(dim_head_); // 512
    const float   attn_scl  = 1.0f / std::sqrt(static_cast<float>(dim_head_));
    const bool    use_f16kv = engine_.is_vulkan();

    auto run_transformer = [&](ggml_tensor* cur, ggml_tensor* pos, const std::string& pfx) -> ggml_tensor* {
        const int64_t L = cur->ne[1];
        const int64_t B = cur->ne[2];

        // Attention
        ggml_tensor* nx  = rms_norm_scaled(ctx, cur, weights_.tensor(pfx + ".attn_norm")); // [384, L, B]
        ggml_tensor* qkv = ggml_mul_mat(ctx, weights_.tensor(pfx + ".qkv.w"), nx);          // [1536, L, B]

        ggml_tensor* q = ggml_cont(ctx, ggml_view_3d(ctx, qkv, inner_dim, L, B, qkv->nb[1], qkv->nb[2], 0));
        ggml_tensor* k = ggml_cont(ctx, ggml_view_3d(ctx, qkv, inner_dim, L, B, qkv->nb[1], qkv->nb[2], static_cast<size_t>(inner_dim) * sizeof(float)));
        ggml_tensor* v = ggml_cont(ctx, ggml_view_3d(ctx, qkv, inner_dim, L, B, qkv->nb[1], qkv->nb[2], static_cast<size_t>(2 * inner_dim) * sizeof(float)));

        // Reshape [512, L, B] -> [64, 8, L, B] for native Vulkan interleaved RoPE!
        q = ggml_reshape_4d(ctx, q, dim_head_, heads_, L, B);
        k = ggml_reshape_4d(ctx, k, dim_head_, heads_, L, B);
        v = ggml_reshape_4d(ctx, v, dim_head_, heads_, L, B);

        q = ggml_rope_ext(ctx, q, pos, nullptr, dim_head_, /*mode=*/0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, dim_head_, /*mode=*/0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Permute [64, 8, L, B] -> [64, L, 8, B] for ggml_flash_attn_ext -> output [64, 8, L, B]
        ggml_tensor* q_fa = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor* k_fa = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        ggml_tensor* v_fa = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        if (use_f16kv) {
            k_fa = ggml_cast(ctx, k_fa, GGML_TYPE_F16);
            v_fa = ggml_cast(ctx, v_fa, GGML_TYPE_F16);
        }
        ggml_tensor* att = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, nullptr, attn_scl, 0.0f, 0.0f); // [64, 8, L, B]

        // Head gating: sigmoid(to_gates(nx)) [8, L, B] -> [1, 8, L, B]
        ggml_tensor* gates = ggml_sigmoid(ctx, linear_op(ctx, nx, weights_.tensor(pfx + ".gates.w"), weights_.tensor(pfx + ".gates.b")));
        att = ggml_mul(ctx, att, ggml_reshape_4d(ctx, gates, 1, heads_, L, B));
        att = ggml_reshape_3d(ctx, att, inner_dim, L, B);
        cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, weights_.tensor(pfx + ".out.w"), att));

        // FeedForward: RMSNorm -> Linear(384->1536) -> GELU -> Linear(1536->384) + residual
        ggml_tensor* ffx = rms_norm_scaled(ctx, cur, weights_.tensor(pfx + ".ff_norm"));
        ggml_tensor* h   = linear_op(ctx, ffx, weights_.tensor(pfx + ".ff_up.w"), weights_.tensor(pfx + ".ff_up.b"));
        h = ggml_gelu_erf(ctx, h);
        h = linear_op(ctx, h, weights_.tensor(pfx + ".ff_dn.w"), weights_.tensor(pfx + ".ff_dn.b"));
        cur = ggml_add(ctx, cur, h);

        // Transformer output RMSNorm
        return rms_norm_scaled(ctx, cur, weights_.tensor(pfx + ".out_norm"));
    };

    // 3c. 6 Axial Time + Freq Transformer layers
    for (int i = 0; i < depth_; ++i) {
        // Time transformer: [384, T, 60]
        x = run_transformer(x, pos_t, "blk." + std::to_string(i) + ".t");
        // Transpose to Freq transformer: [384, 60, T]
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = run_transformer(x, pos_f, "blk." + std::to_string(i) + ".f");
        // Transpose back to [384, T, 60]
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    }

    // 3d. Batched MaskEstimator in band groups (keeps VRAM peak low while using fast batched Vulkan matmuls!)
    ggml_tensor* w_fc1 = weights_.tensor("mask.fc1.w"); // [384, 1536, 60]
    ggml_tensor* b_fc1 = weights_.tensor("mask.fc1.b"); // [1536, 1, 60]
    ggml_tensor* w_fc2 = weights_.tensor("mask.fc2.w"); // [1536, 1536, 60]
    ggml_tensor* b_fc2 = weights_.tensor("mask.fc2.b"); // [1536, 1, 60]
    const int64_t hid_dim = w_fc1->ne[1]; // 1536

    const int group_size = (T > 400 && num_bands_ % 3 == 0) ? (num_bands_ / 3)
                         : (num_bands_ % 2 == 0)            ? (num_bands_ / 2)
                                                            : num_bands_;

    std::vector<ggml_tensor*> mask_flats;
    mask_flats.reserve(static_cast<size_t>(num_bands_));

    for (int b0 = 0; b0 < num_bands_; b0 += group_size) {
        const int g_n = std::min(group_size, num_bands_ - b0);
        ggml_tensor* xg = ggml_view_3d(ctx, x, dim_, T, g_n, x->nb[1], x->nb[2], static_cast<size_t>(b0) * x->nb[2]);
        ggml_tensor* w1 = ggml_view_3d(ctx, w_fc1, dim_, hid_dim, g_n, w_fc1->nb[1], w_fc1->nb[2], static_cast<size_t>(b0) * w_fc1->nb[2]);
        ggml_tensor* b1 = ggml_view_3d(ctx, b_fc1, hid_dim, 1, g_n, b_fc1->nb[1], b_fc1->nb[2], static_cast<size_t>(b0) * b_fc1->nb[2]);
        ggml_tensor* w2 = ggml_view_3d(ctx, w_fc2, hid_dim, hid_dim, g_n, w_fc2->nb[1], w_fc2->nb[2], static_cast<size_t>(b0) * w_fc2->nb[2]);
        ggml_tensor* b2 = ggml_view_3d(ctx, b_fc2, hid_dim, 1, g_n, b_fc2->nb[1], b_fc2->nb[2], static_cast<size_t>(b0) * b_fc2->nb[2]);

        ggml_tensor* h = ggml_tanh(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w1, xg), b1));
        h              = ggml_tanh(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w2, h), b2)); // [1536, T, g_n]

        for (int lb = 0; lb < g_n; ++lb) {
            const int    b      = b0 + lb;
            const int64_t dim_in = band_dim_in_[static_cast<size_t>(b)];
            ggml_tensor* hb     = ggml_view_2d(ctx, h, hid_dim, T, h->nb[1], static_cast<size_t>(lb) * h->nb[2]);
            const std::string mp = "mask.out." + std::to_string(b);
            ggml_tensor* ob     = linear_op(ctx, hb, weights_.tensor(mp + ".w"), weights_.tensor(mp + ".b")); // [2*dim_in, T]

            // GLU along ne[0]: first dim_in * sigmoid(second dim_in)
            ggml_tensor* a    = ggml_cont(ctx, ggml_view_2d(ctx, ob, dim_in, T, ob->nb[1], 0));
            ggml_tensor* gate = ggml_cont(ctx, ggml_view_2d(ctx, ob, dim_in, T, ob->nb[1], static_cast<size_t>(dim_in) * sizeof(float)));
            ggml_tensor* mb   = ggml_mul(ctx, a, ggml_sigmoid(ctx, gate)); // [dim_in, T]
            mask_flats.push_back(ggml_reshape_1d(ctx, mb, dim_in * T));
        }
    }

    ggml_tensor* masks_out = concat_tree(ctx, std::move(mask_flats), 0); // [total_dim_in * T]
    ggml_set_output(masks_out);
    ggml_build_forward_expand(gf, masks_out);

    if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_gallocr_alloc_graph failed for MelBandRoFormer.");
    }

    std::vector<int32_t> pos_t_data(static_cast<size_t>(T));
    std::iota(pos_t_data.begin(), pos_t_data.end(), 0);
    std::vector<int32_t> pos_f_data(static_cast<size_t>(num_bands_));
    std::iota(pos_f_data.begin(), pos_f_data.end(), 0);

    ggml_backend_tensor_set(x_in_flat, x_packed.data(), 0, x_packed.size() * sizeof(float));
    ggml_backend_tensor_set(pos_t, pos_t_data.data(), 0, pos_t_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pos_f, pos_f_data.data(), 0, pos_f_data.size() * sizeof(int32_t));

    if (ggml_backend_graph_compute(engine_.backend(), gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_backend_graph_compute failed for MelBandRoFormer.");
    }

    std::vector<float> masks_packed(static_cast<size_t>(total_dim_in_) * static_cast<size_t>(T));
    ggml_backend_tensor_get(masks_out, masks_packed.data(), 0, masks_packed.size() * sizeof(float));
    ggml_free(ctx);

    // 4. Scatter-add overlapping mel-band complex masks into [n_bins, T], average, complex-multiply, zero DC, iSTFT
    const size_t spec_sz = static_cast<size_t>(n_bins) * static_cast<size_t>(T);
    std::vector<float> ml_re(spec_sz, 0.0f), ml_im(spec_sz, 0.0f);
    std::vector<float> mr_re(spec_sz, 0.0f), mr_im(spec_sz, 0.0f);

    for (int b = 0; b < num_bands_; ++b) {
        const int    w        = band_widths_[static_cast<size_t>(b)];
        const int    dim_in   = band_dim_in_[static_cast<size_t>(b)];
        const int    f_off    = band_freq_off_[static_cast<size_t>(b)];
        const size_t band_pos = static_cast<size_t>(band_dim_off_[static_cast<size_t>(b)]) * static_cast<size_t>(T);
        for (int t = 0; t < T; ++t) {
            const float* src = masks_packed.data() + band_pos + static_cast<size_t>(t) * static_cast<size_t>(dim_in);
            for (int k = 0; k < w; ++k) {
                const int    f   = freq_indices_[static_cast<size_t>(f_off + k)];
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(T) + static_cast<size_t>(t);
                ml_re[idx] += src[4 * k + 0];
                ml_im[idx] += src[4 * k + 1];
                mr_re[idx] += src[4 * k + 2];
                mr_im[idx] += src[4 * k + 3];
            }
        }
    }

    ComplexSpectrum est_l{n_bins, T, std::vector<float>(spec_sz, 0.0f), std::vector<float>(spec_sz, 0.0f)};
    ComplexSpectrum est_r{n_bins, T, std::vector<float>(spec_sz, 0.0f), std::vector<float>(spec_sz, 0.0f)};

    const int f_start = zero_dc_ ? 1 : 0;
    for (int f = f_start; f < n_bins; ++f) {
        const float  inv = inv_num_bands_[static_cast<size_t>(f)];
        const size_t row = static_cast<size_t>(f) * static_cast<size_t>(T);
        for (int t = 0; t < T; ++t) {
            const size_t idx = row + static_cast<size_t>(t);
            const float  al = sp_l.real[idx], bl = sp_l.imag[idx];
            const float  cl = ml_re[idx] * inv, dl = ml_im[idx] * inv;
            est_l.real[idx] = al * cl - bl * dl;
            est_l.imag[idx] = al * dl + bl * cl;

            const float  ar = sp_r.real[idx], br = sp_r.imag[idx];
            const float  cr = mr_re[idx] * inv, dr = mr_im[idx] * inv;
            est_r.real[idx] = ar * cr - br * dr;
            est_r.imag[idx] = ar * dr + br * cr;
        }
    }

    out.left  = istft_1d(est_l, n_fft_, hop_length_, hann_window_, n_samples, /*normalized=*/false, /*center=*/true);
    out.right = istft_1d(est_r, n_fft_, hop_length_, hann_window_, n_samples, /*normalized=*/false, /*center=*/true);
    return out;
}

std::array<StereoBuffer, kNumStems> MelBandRoFormerSeparator::separate(
    const StereoBuffer& mix,
    const JobControl&   ctl) {
    ctl.check_cancelled();
    std::array<StereoBuffer, kNumStems> result;
    if (mix.empty()) return result;

    StereoBuffer src = mix;
    if (src.sample_rate != sample_rate_) {
        src.left        = resample_mono(mix.left, mix.sample_rate, sample_rate_);
        src.right       = resample_mono(mix.right, mix.sample_rate, sample_rate_);
        src.sample_rate = sample_rate_;
    }
    const int n_in   = static_cast<int>(src.num_frames());

    StereoBuffer vocals;
    vocals.sample_rate = sample_rate_;

    if (n_in <= chunk_samples_) {
        if (ctl.on_update) {
            ctl.on_update(0.15f, "Separating Karaoke Vocals (Mel-Band RoFormer)",
                          "Running 60-band axial RoFormer window 1 / 1 on Vulkan...", false);
        }
        vocals = separate_vocals_window(src.left.data(), src.right.data(), n_in);
    } else {
        const float olap         = std::clamp(ctl.separation_overlap, 0.15f, 0.50f);
        const int   olap_samples = std::clamp(static_cast<int>(std::lround(olap * static_cast<float>(chunk_samples_))), 1, chunk_samples_ / 2);
        const int   hop          = std::max(1, chunk_samples_ - olap_samples);

        constexpr double kPi = 3.14159265358979323846;
        std::vector<float> win_w(static_cast<size_t>(chunk_samples_), 1.0f);
        for (int i = 0; i < olap_samples; ++i) {
            const float fade = static_cast<float>(0.5 * (1.0 - std::cos(kPi * (static_cast<double>(i) + 0.5) / static_cast<double>(olap_samples))));
            const float w    = std::max(1e-2f, fade);
            win_w[static_cast<size_t>(i)]                        = w;
            win_w[static_cast<size_t>(chunk_samples_ - 1 - i)]   = w;
        }

        std::vector<int> starts;
        for (int s = 0; s <= n_in - chunk_samples_; s += hop) starts.push_back(s);
        if (starts.empty() || starts.back() + chunk_samples_ < n_in) {
            starts.push_back(std::max(0, n_in - chunk_samples_));
        }

        std::vector<float> acc_l(static_cast<size_t>(n_in), 0.0f);
        std::vector<float> acc_r(static_cast<size_t>(n_in), 0.0f);
        std::vector<float> norm_w(static_cast<size_t>(n_in), 0.0f);

        const int n_wins = static_cast<int>(starts.size());
        for (int wi = 0; wi < n_wins; ++wi) {
            ctl.check_cancelled();
            const int    s       = starts[static_cast<size_t>(wi)];
            const int    len     = std::min(chunk_samples_, n_in - s);
            const double t_start = static_cast<double>(s) / static_cast<double>(sample_rate_);
            const double t_end   = static_cast<double>(s + len) / static_cast<double>(sample_rate_);

            if (ctl.on_update) {
                char hdr[112], det[128];
                std::snprintf(hdr, sizeof(hdr), "Mel-Band RoFormer Vocals — Window %d / %d", wi + 1, n_wins);
                std::snprintf(det, sizeof(det), "60-band Axial RoFormer (%.1fs – %.1fs)", t_start, t_end);
                ctl.on_update(static_cast<float>(wi) / static_cast<float>(std::max(1, n_wins)), hdr, det, false);
            }

            float win_peak = 0.0f;
            for (int i = 0; i < len; ++i) {
                win_peak = std::max(win_peak, std::max(std::abs(src.left[static_cast<size_t>(s + i)]),
                                                       std::abs(src.right[static_cast<size_t>(s + i)])));
            }
            if (win_peak >= 1e-4f) {
                const StereoBuffer wv = separate_vocals_window(src.left.data() + s, src.right.data() + s, len);
                for (int i = 0; i < len; ++i) {
                    const float w = win_w[static_cast<size_t>(i)];
                    norm_w[static_cast<size_t>(s + i)] += w;
                    acc_l[static_cast<size_t>(s + i)]  += wv.left[static_cast<size_t>(i)] * w;
                    acc_r[static_cast<size_t>(s + i)]  += wv.right[static_cast<size_t>(i)] * w;
                }
            } else {
                for (int i = 0; i < len; ++i) {
                    norm_w[static_cast<size_t>(s + i)] += win_w[static_cast<size_t>(i)];
                }
            }

            if (ctl.gpu_yield_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
            }
        }

        vocals.left.resize(static_cast<size_t>(n_in));
        vocals.right.resize(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            const float inv = 1.0f / std::max(1e-8f, norm_w[static_cast<size_t>(i)]);
            vocals.left[static_cast<size_t>(i)]  = acc_l[static_cast<size_t>(i)] * inv;
            vocals.right[static_cast<size_t>(i)] = acc_r[static_cast<size_t>(i)] * inv;
        }
    }

    // Exact lossless Instrumental residual: Instrumental = Mix - Vocals
    StereoBuffer inst;
    inst.sample_rate = sample_rate_;
    inst.left.resize(static_cast<size_t>(n_in));
    inst.right.resize(static_cast<size_t>(n_in));
    for (int i = 0; i < n_in; ++i) {
        inst.left[static_cast<size_t>(i)]  = src.left[static_cast<size_t>(i)] - vocals.left[static_cast<size_t>(i)];
        inst.right[static_cast<size_t>(i)] = src.right[static_cast<size_t>(i)] - vocals.right[static_cast<size_t>(i)];
    }

    result[static_cast<size_t>(StemKind::Vocals)] = std::move(vocals);
    result[static_cast<size_t>(StemKind::Keys)]   = std::move(inst);

    if (ctl.on_update) {
        ctl.on_update(1.0f, "Mel-Band RoFormer Complete",
                      "Extracted studio-grade Vocals + lossless Instrumental residual", true);
    }
    return result;
}

} // namespace stem
