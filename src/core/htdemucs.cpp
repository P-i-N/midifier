#include "core/htdemucs.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <stdexcept>
#include <thread>

namespace stem {

namespace {

ggml_tensor* permute_view(ggml_context* ctx, ggml_tensor* a, int s0, int s1, int s2, int s3) {
    int dst[4]{};
    dst[s0] = 0;
    dst[s1] = 1;
    dst[s2] = 2;
    dst[s3] = 3;
    return ggml_permute(ctx, a, dst[0], dst[1], dst[2], dst[3]);
}

ggml_tensor* permute_to(ggml_context* ctx, ggml_tensor* a, int s0, int s1, int s2, int s3) {
    return ggml_cont(ctx, permute_view(ctx, a, s0, s1, s2, s3));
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

ggml_tensor* linear_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// GLU along channel dim (ne[2]) for 4D tensor [W, H, 2*C, N] -> [W, H, C, N]
ggml_tensor* glu_dim2(ggml_context* ctx, ggml_tensor* x) {
    const int64_t half_c = x->ne[2] / 2;
    ggml_tensor* a = ggml_cont(ctx, ggml_view_4d(
        ctx, x, x->ne[0], x->ne[1], half_c, x->ne[3],
        x->nb[1], x->nb[2], x->nb[3], 0));
    ggml_tensor* b = ggml_cont(ctx, ggml_view_4d(
        ctx, x, x->ne[0], x->ne[1], half_c, x->ne[3],
        x->nb[1], x->nb[2], x->nb[3], static_cast<size_t>(half_c) * x->nb[2]));
    return ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
}

// Fused Vulkan FlashAttention on [hd, L_q, H, 1] x [hd, L_kv, H, 1] -> [hd, H, L_q, 1]
ggml_tensor* flash_attn_op(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, bool use_f16_kv) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(q->ne[0]));
    ggml_tensor* kf   = k;
    ggml_tensor* vf   = v;
    if (use_f16_kv) {
        if (kf->type != GGML_TYPE_F16) kf = ggml_cast(ctx, kf, GGML_TYPE_F16);
        if (vf->type != GGML_TYPE_F16) vf = ggml_cast(ctx, vf, GGML_TYPE_F16);
    }
    ggml_tensor* out = ggml_flash_attn_ext(ctx, q, kf, vf, nullptr, scale, 0.0f, 0.0f);
    if (use_f16_kv) {
        ggml_prec_set_acc(out, GGML_PREC_F16);
    }
    return out;
}

// Reflect-pad a 1D signal (matches demucs pad1d(..., mode='reflect'))
std::vector<float> reflect_pad_1d(const float* src, int n, int pad_left, int pad_right) {
    std::vector<float> out(static_cast<size_t>(n + pad_left + pad_right), 0.0f);
    if (n <= 0) return out;
    std::memcpy(out.data() + pad_left, src, static_cast<size_t>(n) * sizeof(float));
    if (n > 1) {
        for (int i = 0; i < pad_left; ++i) {
            const int idx = std::min(n - 1, i + 1);
            out[static_cast<size_t>(pad_left - 1 - i)] = src[idx];
        }
        for (int i = 0; i < pad_right; ++i) {
            const int idx = std::max(0, n - 2 - i);
            out[static_cast<size_t>(pad_left + n + i)] = src[idx];
        }
    }
    return out;
}

ggml_context* make_ht_graph_ctx(size_t max_nodes = 16384) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (2 * 1024 * 1024);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml_init failed for HTDemucs graph context");
    return ctx;
}

} // namespace

HTDemucsSeparator::HTDemucsSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    sample_rate_     = static_cast<int>(weights_.get_u32("htdemucs.sample_rate", 44100));
    n_fft_           = static_cast<int>(weights_.get_u32("htdemucs.n_fft", 4096));
    hop_length_      = static_cast<int>(weights_.get_u32("htdemucs.hop_length", 1024));
    segment_samples_ = static_cast<int>(weights_.get_u32("htdemucs.segment_samples", 343980));
    depth_           = static_cast<int>(weights_.get_u32("htdemucs.depth", 4));
    channels_        = static_cast<int>(weights_.get_u32("htdemucs.channels", 48));
    t_layers_        = static_cast<int>(weights_.get_u32("htdemucs.t_layers", 5));
    t_heads_         = static_cast<int>(weights_.get_u32("htdemucs.t_heads", 8));
    n_sources_       = static_cast<int>(weights_.get_u32("htdemucs.n_sources", 6));
    hann_window_     = weights_.read_tensor_f32("dsp.hann_window");
    weights_.release_host_file_bytes();
    work_allocr_     = ggml_gallocr_new(engine_.buffer_type());
    if (!work_allocr_) {
        throw std::runtime_error("Failed creating ggml_gallocr for HTDemucsSeparator");
    }
}

HTDemucsSeparator::~HTDemucsSeparator() {
    if (work_allocr_) {
        ggml_gallocr_free(work_allocr_);
        work_allocr_ = nullptr;
    }
}

std::array<StereoBuffer, 6> HTDemucsSeparator::separate_raw_window(
    const float* in_left,
    const float* in_right,
    int          n_samples) const {
    const int train_len = segment_samples_; // 343980
    const int copy_n    = std::min(n_samples, train_len);

    std::vector<float> mix_l(static_cast<size_t>(train_len), 0.0f);
    std::vector<float> mix_r(static_cast<size_t>(train_len), 0.0f);
    if (copy_n > 0) {
        std::memcpy(mix_l.data(), in_left, static_cast<size_t>(copy_n) * sizeof(float));
        std::memcpy(mix_r.data(), in_right, static_cast<size_t>(copy_n) * sizeof(float));
    }

    // 1. Time-branch mean/std normalization (PyTorch unbiased std over [2, train_len])
    double sum_t = 0.0;
    for (int i = 0; i < train_len; ++i) {
        sum_t += static_cast<double>(mix_l[static_cast<size_t>(i)]) + static_cast<double>(mix_r[static_cast<size_t>(i)]);
    }
    const double n_t    = static_cast<double>(2 * train_len);
    const double mean_t = sum_t / n_t;
    double var_t        = 0.0;
    for (int i = 0; i < train_len; ++i) {
        const double dl = static_cast<double>(mix_l[static_cast<size_t>(i)]) - mean_t;
        const double dr = static_cast<double>(mix_r[static_cast<size_t>(i)]) - mean_t;
        var_t += dl * dl + dr * dr;
    }
    const double std_t     = std::sqrt(var_t / std::max(1.0, n_t - 1.0));
    const float  inv_std_t = static_cast<float>(1.0 / (1e-5 + std_t));

    std::vector<float> xt_in(static_cast<size_t>(2 * train_len));
    for (int i = 0; i < train_len; ++i) {
        xt_in[static_cast<size_t>(i)]             = (mix_l[static_cast<size_t>(i)] - static_cast<float>(mean_t)) * inv_std_t;
        xt_in[static_cast<size_t>(train_len + i)] = (mix_r[static_cast<size_t>(i)] - static_cast<float>(mean_t)) * inv_std_t;
    }

    // 2. Freq-branch STFT (_spec): reflect pad (pad, pad + le*hl - train_len), normalized Hann STFT, drop Nyquist bin & 2 edge frames
    const int hl       = hop_length_;
    const int le       = (train_len + hl - 1) / hl; // 336
    const int pad_s    = (hl / 2) * 3;              // 1536
    const int pad_r    = pad_s + le * hl - train_len;
    const auto pad_l   = reflect_pad_1d(mix_l.data(), train_len, pad_s, pad_r);
    const auto pad_rb  = reflect_pad_1d(mix_r.data(), train_len, pad_s, pad_r);
    const auto sp_l    = stft_1d(pad_l, n_fft_, hl, hann_window_, /*normalized=*/true, /*center=*/true);
    const auto sp_r    = stft_1d(pad_rb, n_fft_, hl, hann_window_, /*normalized=*/true, /*center=*/true);

    const int Fq       = n_fft_ / 2; // 2048
    const int T_spec   = le;         // 336
    const size_t plane = static_cast<size_t>(Fq * T_spec);
    std::vector<float> x_in(4 * plane);
    double sum_f = 0.0;
    for (int f = 0; f < Fq; ++f) {
        const size_t src_row = static_cast<size_t>(f * sp_l.n_frames + 2);
        const size_t dst_row = static_cast<size_t>(f * T_spec);
        for (int t = 0; t < T_spec; ++t) {
            const float lr = sp_l.real[src_row + static_cast<size_t>(t)];
            const float li = sp_l.imag[src_row + static_cast<size_t>(t)];
            const float rr = sp_r.real[src_row + static_cast<size_t>(t)];
            const float ri = sp_r.imag[src_row + static_cast<size_t>(t)];
            x_in[0 * plane + dst_row + static_cast<size_t>(t)] = lr;
            x_in[1 * plane + dst_row + static_cast<size_t>(t)] = li;
            x_in[2 * plane + dst_row + static_cast<size_t>(t)] = rr;
            x_in[3 * plane + dst_row + static_cast<size_t>(t)] = ri;
            sum_f += static_cast<double>(lr) + li + rr + ri;
        }
    }
    const double n_f    = static_cast<double>(4 * plane);
    const double mean_f = sum_f / n_f;
    double var_f        = 0.0;
    for (float v : x_in) {
        const double d = static_cast<double>(v) - mean_f;
        var_f += d * d;
    }
    const double std_f     = std::sqrt(var_f / std::max(1.0, n_f - 1.0));
    const float  inv_std_f = static_cast<float>(1.0 / (1e-5 + std_f));
    for (float& v : x_in) {
        v = (v - static_cast<float>(mean_f)) * inv_std_f;
    }

    // 3. Build single unified HTDemucs ggml compute graph (fits comfortably in < 1.2 GiB VRAM!)
    ggml_context* ctx = make_ht_graph_ctx(16384);
    ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 16384, false);

    ggml_tensor* x_inp  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_spec, Fq, 4, 1);
    ggml_tensor* xt_inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, train_len, 1, 2, 1);
    ggml_set_input(x_inp);
    ggml_set_input(xt_inp);

    // DConv residual helper on [T, 1, C, N]
    auto apply_dconv = [&](ggml_tensor* cur, const std::string& pfx) -> ggml_tensor* {
        const int64_t C = cur->ne[2];
        for (int d = 0; d < 2; ++d) {
            const std::string lp = pfx + ".layers." + std::to_string(d);
            const int dil        = 1 << d; // 1, 2
            ggml_tensor* w0      = weights_.tensor(lp + ".0.weight"); // [3, C, hid]
            const int64_t hid    = w0->ne[2];
            ggml_tensor* h       = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, w0, 3, 1, C, hid), cur, 1, 1, dil, 0, dil, 1),
                weights_.tensor(lp + ".0.bias"));
            h = ggml_group_norm(ctx, h, 1, 1e-5f);
            h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(lp + ".1.weight"), 1, 1, hid, 1));
            h = ggml_add(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(lp + ".1.bias"), 1, 1, hid, 1));
            h = ggml_gelu_erf(ctx, h);

            ggml_tensor* w3 = weights_.tensor(lp + ".3.weight"); // [1, hid, 2*C]
            h               = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, w3, 1, 1, hid, 2 * C), h, 1, 1, 0, 0, 1, 1),
                weights_.tensor(lp + ".3.bias"));
            h = ggml_group_norm(ctx, h, 1, 1e-5f);
            h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(lp + ".4.weight"), 1, 1, 2 * C, 1));
            h = ggml_add(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(lp + ".4.bias"), 1, 1, 2 * C, 1));
            h = glu_dim2(ctx, h);
            h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, weights_.tensor(lp + ".6.scale"), 1, 1, C, 1));
            cur = ggml_add(ctx, cur, h);
        }
        return cur;
    };

    // MyGroupNorm(1, C) on sequence [C, L] (normalizes over all C*L elements together)
    auto apply_my_group_norm = [&](ggml_tensor* seq_cl, const std::string& pfx) -> ggml_tensor* {
        const int64_t C = seq_cl->ne[0];
        const int64_t L = seq_cl->ne[1];
        ggml_tensor* t4 = permute_to(ctx, ggml_reshape_4d(ctx, seq_cl, C, L, 1, 1), 1, 2, 0, 3); // [L, 1, C, 1]
        ggml_tensor* gn = ggml_group_norm(ctx, t4, 1, 1e-5f);
        ggml_tensor* n2 = ggml_reshape_2d(ctx, permute_to(ctx, gn, 2, 0, 1, 3), C, L);
        n2              = ggml_mul(ctx, n2, weights_.tensor(pfx + ".weight"));
        return ggml_add(ctx, n2, weights_.tensor(pfx + ".bias"));
    };

    // Exact ConvTranspose(k=8, s=4) via pre-packed patch_mat [Cin, 8*Cout] WMMA + overlap-add
    auto apply_conv_tr_freq = [&](ggml_tensor* y_tfc, const std::string& pfx) -> ggml_tensor* {
        const int64_t T_cur = y_tfc->ne[0];
        const int64_t F_cur = y_tfc->ne[1];
        const int64_t Cin   = y_tfc->ne[2];
        ggml_tensor* mat    = weights_.tensor(pfx + ".weight.patch_mat"); // [Cin, 8*Cout]
        const int64_t Cout  = mat->ne[1] / 8;

        ggml_tensor* x_c = ggml_reshape_2d(ctx, permute_to(ctx, y_tfc, 2, 0, 1, 3), Cin, T_cur * F_cur);
        ggml_tensor* pr  = ggml_mul_mat(ctx, mat, x_c); // [8*Cout, T_cur * F_cur]
        ggml_tensor* p4  = ggml_reshape_4d(ctx, pr, Cout, 4, 2, T_cur * F_cur);

        ggml_tensor* lo_v = ggml_cont(ctx, ggml_view_4d(ctx, p4, Cout, 4, 1, T_cur * F_cur, p4->nb[1], p4->nb[2], p4->nb[3], 0));
        ggml_tensor* hi_v = ggml_cont(ctx, ggml_view_4d(ctx, p4, Cout, 4, 1, T_cur * F_cur, p4->nb[1], p4->nb[2], p4->nb[3], p4->nb[2]));

        ggml_tensor* lo = ggml_reshape_4d(ctx, permute_to(ctx, ggml_reshape_4d(ctx, lo_v, Cout, 4, T_cur, F_cur), 2, 1, 3, 0), T_cur, 4 * F_cur, Cout, 1);
        ggml_tensor* hi = ggml_reshape_4d(ctx, permute_to(ctx, ggml_reshape_4d(ctx, hi_v, Cout, 4, T_cur, F_cur), 2, 1, 3, 0), T_cur, 4 * F_cur, Cout, 1);

        ggml_tensor* lo_p = ggml_pad_ext(ctx, lo, 0, 0, 0, 4, 0, 0, 0, 0);
        ggml_tensor* hi_p = ggml_pad_ext(ctx, hi, 0, 0, 4, 0, 0, 0, 0, 0);
        ggml_tensor* z    = add_conv2d_bias(ctx, ggml_add(ctx, lo_p, hi_p), weights_.tensor(pfx + ".bias"));
        // Trim pad=2 on both sides along F (dim 1) -> exact 4*F_cur
        return ggml_cont(ctx, ggml_view_4d(ctx, z, T_cur, 4 * F_cur, Cout, 1, z->nb[1], z->nb[2], z->nb[3], 2 * z->nb[1]));
    };

    auto apply_conv_tr_time = [&](ggml_tensor* y_l1c, const std::string& pfx, int64_t target_len) -> ggml_tensor* {
        const int64_t L_cur = y_l1c->ne[0];
        const int64_t Cin   = y_l1c->ne[2];
        ggml_tensor* mat    = weights_.tensor(pfx + ".weight.patch_mat"); // [Cin, 8*Cout]
        const int64_t Cout  = mat->ne[1] / 8;

        ggml_tensor* x_c = ggml_reshape_2d(ctx, permute_to(ctx, y_l1c, 2, 0, 1, 3), Cin, L_cur);
        ggml_tensor* pr  = ggml_mul_mat(ctx, mat, x_c); // [8*Cout, L_cur]
        ggml_tensor* p4  = ggml_reshape_4d(ctx, pr, Cout, 4, 2, L_cur);

        ggml_tensor* lo_v = ggml_cont(ctx, ggml_view_4d(ctx, p4, Cout, 4, 1, L_cur, p4->nb[1], p4->nb[2], p4->nb[3], 0));
        ggml_tensor* hi_v = ggml_cont(ctx, ggml_view_4d(ctx, p4, Cout, 4, 1, L_cur, p4->nb[1], p4->nb[2], p4->nb[3], p4->nb[2]));

        ggml_tensor* lo = ggml_reshape_4d(ctx, permute_to(ctx, lo_v, 1, 3, 0, 2), 4 * L_cur, 1, Cout, 1);
        ggml_tensor* hi = ggml_reshape_4d(ctx, permute_to(ctx, hi_v, 1, 3, 0, 2), 4 * L_cur, 1, Cout, 1);

        ggml_tensor* lo_p = ggml_pad_ext(ctx, lo, 0, 4, 0, 0, 0, 0, 0, 0);
        ggml_tensor* hi_p = ggml_pad_ext(ctx, hi, 4, 0, 0, 0, 0, 0, 0, 0);
        ggml_tensor* z    = add_conv2d_bias(ctx, ggml_add(ctx, lo_p, hi_p), weights_.tensor(pfx + ".bias"));
        // Trim [pad=2 : 2 + target_len] along dim 0
        return ggml_cont(ctx, ggml_view_4d(ctx, z, target_len, 1, Cout, 1, z->nb[1], z->nb[2], z->nb[3], 2 * z->nb[0]));
    };

    // 4. Dual Encoders (Freq & Time, depth = 4)
    ggml_tensor* x  = x_inp;
    ggml_tensor* xt = xt_inp;
    std::vector<ggml_tensor*> saved_f, saved_t;
    std::vector<int64_t>      lengths_t;

    for (int idx = 0; idx < depth_; ++idx) {
        // Time encoder
        lengths_t.push_back(xt->ne[0]);
        const int64_t rem = xt->ne[0] % 4;
        if (rem != 0) {
            xt = ggml_pad_ext(ctx, xt, 0, static_cast<int>(4 - rem), 0, 0, 0, 0, 0, 0);
        }
        const std::string tp = "tencoder." + std::to_string(idx);
        ggml_tensor* tw      = weights_.tensor(tp + ".conv.weight"); // [8, Cin, Cout]
        xt = add_conv2d_bias(
            ctx,
            ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, tw, 8, 1, tw->ne[1], tw->ne[2]), xt, 4, 1, 2, 0, 1, 1),
            weights_.tensor(tp + ".conv.bias"));
        xt = ggml_gelu_erf(ctx, xt);
        xt = apply_dconv(xt, tp + ".dconv");
        {
            ggml_tensor* rw = weights_.tensor(tp + ".rewrite.weight"); // [1, Cout, 2*Cout]
            xt = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, rw, 1, 1, rw->ne[1], rw->ne[2]), xt, 1, 1, 0, 0, 1, 1),
                weights_.tensor(tp + ".rewrite.bias"));
            xt = glu_dim2(ctx, xt);
        }
        saved_t.push_back(xt);

        // Freq encoder
        const std::string fp = "encoder." + std::to_string(idx);
        x = add_conv2d_bias(
            ctx,
            ggml_conv_2d_direct(ctx, weights_.tensor(fp + ".conv.weight"), x, 1, 4, 0, 2, 1, 1),
            weights_.tensor(fp + ".conv.bias"));
        x = ggml_gelu_erf(ctx, x);
        {
            const int64_t f_cur = x->ne[1];
            const int64_t c_cur = x->ne[2];
            ggml_tensor* rows   = permute_to(ctx, x, 0, 3, 2, 1); // [T, 1, C, Fr]
            rows                = apply_dconv(rows, fp + ".dconv");
            x                   = permute_to(ctx, rows, 0, 3, 2, 1); // [T, Fr, C, 1]
            (void)f_cur;
            (void)c_cur;
        }
        x = add_conv2d_bias(
            ctx,
            ggml_conv_2d_direct(ctx, weights_.tensor(fp + ".rewrite.weight"), x, 1, 1, 0, 0, 1, 1),
            weights_.tensor(fp + ".rewrite.bias"));
        x = glu_dim2(ctx, x);

        if (idx == 0) {
            // Add pre-scaled frequency embedding [512, 48] -> [1, 512, 48, 1]
            ggml_tensor* fe = weights_.tensor("freq_emb.scaled");
            x = ggml_add(ctx, x, ggml_reshape_4d(ctx, fe, 1, fe->ne[0], fe->ne[1], 1));
        }
        saved_f.push_back(x);
    }

    // 5. Cross-Domain Transformer Bottleneck (5 layers, dim=384, heads=8, hd=48)
    const int64_t T1 = x->ne[0];   // 336
    const int64_t Fr = x->ne[1];   // 8
    const int64_t C  = x->ne[2];   // 384
    const int64_t T2 = xt->ne[0];  // 1344
    const int64_t H  = t_heads_;   // 8
    const int64_t HD = C / H;      // 48

    ggml_tensor* xf = ggml_reshape_2d(ctx, permute_to(ctx, x, 2, 1, 0, 3), C, Fr * T1); // [384, 2688]
    ggml_tensor* xm = ggml_reshape_2d(ctx, permute_to(ctx, xt, 2, 0, 1, 3), C, T2);     // [384, 1344]

    xf = ggml_add(ctx, layer_norm_op(ctx, xf, weights_.tensor("crosstransformer.norm_in.weight"),
                                     weights_.tensor("crosstransformer.norm_in.bias")),
                  weights_.tensor("pos_emb_2d"));
    xm = ggml_add(ctx, layer_norm_op(ctx, xm, weights_.tensor("crosstransformer.norm_in_t.weight"),
                                     weights_.tensor("crosstransformer.norm_in_t.bias")),
                  weights_.tensor("pos_emb_1d"));

    const bool use_f16_vk = engine_.is_vulkan();

    auto apply_self_attn_layer = [&](ggml_tensor* seq, const std::string& pfx) -> ggml_tensor* {
        const int64_t L = seq->ne[1];
        ggml_tensor* nx = layer_norm_op(ctx, seq, weights_.tensor(pfx + ".norm1.weight"), weights_.tensor(pfx + ".norm1.bias"));
        if (use_f16_vk) nx = ggml_cast(ctx, nx, GGML_TYPE_F16);
        ggml_tensor* qkv = linear_op(ctx, nx, weights_.tensor(pfx + ".self_attn.in_proj_weight"),
                                     weights_.tensor(pfx + ".self_attn.in_proj_bias")); // [3*C, L]

        const size_t row_b = static_cast<size_t>(3 * C) * sizeof(float);
        const size_t hd_b  = static_cast<size_t>(HD) * sizeof(float);
        ggml_tensor* q_v   = ggml_view_4d(ctx, qkv, HD, H, L, 1, hd_b, row_b, row_b * static_cast<size_t>(L), 0);
        ggml_tensor* k_v   = ggml_view_4d(ctx, qkv, HD, H, L, 1, hd_b, row_b, row_b * static_cast<size_t>(L), static_cast<size_t>(C) * sizeof(float));
        ggml_tensor* v_v   = ggml_view_4d(ctx, qkv, HD, H, L, 1, hd_b, row_b, row_b * static_cast<size_t>(L), static_cast<size_t>(2 * C) * sizeof(float));

        ggml_tensor* q_fa = permute_to(ctx, q_v, 0, 2, 1, 3); // [HD, L, H, 1]
        ggml_tensor* k_fa = permute_to(ctx, k_v, 0, 2, 1, 3);
        ggml_tensor* v_fa = permute_to(ctx, v_v, 0, 2, 1, 3);
        ggml_tensor* att  = flash_attn_op(ctx, q_fa, k_fa, v_fa, use_f16_vk); // [HD, H, L, 1]
        ggml_tensor* sa   = linear_op(ctx, ggml_reshape_2d(ctx, att, C, L),
                                      weights_.tensor(pfx + ".self_attn.out_proj.weight"),
                                      weights_.tensor(pfx + ".self_attn.out_proj.bias"));
        seq = ggml_add(ctx, seq, ggml_mul(ctx, sa, weights_.tensor(pfx + ".gamma_1.scale")));

        ggml_tensor* n2 = layer_norm_op(ctx, seq, weights_.tensor(pfx + ".norm2.weight"), weights_.tensor(pfx + ".norm2.bias"));
        if (use_f16_vk) n2 = ggml_cast(ctx, n2, GGML_TYPE_F16);
        ggml_tensor* ff = ggml_gelu_erf(ctx, linear_op(ctx, n2, weights_.tensor(pfx + ".linear1.weight"),
                                                       weights_.tensor(pfx + ".linear1.bias")));
        if (use_f16_vk) ff = ggml_cast(ctx, ff, GGML_TYPE_F16);
        ff  = linear_op(ctx, ff, weights_.tensor(pfx + ".linear2.weight"), weights_.tensor(pfx + ".linear2.bias"));
        seq = ggml_add(ctx, seq, ggml_mul(ctx, ff, weights_.tensor(pfx + ".gamma_2.scale")));
        return apply_my_group_norm(seq, pfx + ".norm_out");
    };

    auto apply_cross_attn_layer = [&](ggml_tensor* q_seq, ggml_tensor* k_seq, const std::string& pfx) -> ggml_tensor* {
        const int64_t Lq = q_seq->ne[1];
        const int64_t Lk = k_seq->ne[1];
        ggml_tensor* nq  = layer_norm_op(ctx, q_seq, weights_.tensor(pfx + ".norm1.weight"), weights_.tensor(pfx + ".norm1.bias"));
        ggml_tensor* nk  = layer_norm_op(ctx, k_seq, weights_.tensor(pfx + ".norm2.weight"), weights_.tensor(pfx + ".norm2.bias"));
        if (use_f16_vk) {
            nq = ggml_cast(ctx, nq, GGML_TYPE_F16);
            nk = ggml_cast(ctx, nk, GGML_TYPE_F16);
        }
        ggml_tensor* q_proj  = linear_op(ctx, nq, weights_.tensor(pfx + ".cross_attn.q_weight"),
                                         weights_.tensor(pfx + ".cross_attn.q_bias")); // [C, Lq]
        ggml_tensor* kv_proj = linear_op(ctx, nk, weights_.tensor(pfx + ".cross_attn.kv_weight"),
                                         weights_.tensor(pfx + ".cross_attn.kv_bias")); // [2*C, Lk]

        const size_t hd_b   = static_cast<size_t>(HD) * sizeof(float);
        const size_t row_kv = static_cast<size_t>(2 * C) * sizeof(float);
        ggml_tensor* q_fa   = permute_to(ctx, ggml_reshape_4d(ctx, q_proj, HD, H, Lq, 1), 0, 2, 1, 3);
        ggml_tensor* k_v    = ggml_view_4d(ctx, kv_proj, HD, H, Lk, 1, hd_b, row_kv, row_kv * static_cast<size_t>(Lk), 0);
        ggml_tensor* v_v    = ggml_view_4d(ctx, kv_proj, HD, H, Lk, 1, hd_b, row_kv, row_kv * static_cast<size_t>(Lk), static_cast<size_t>(C) * sizeof(float));
        ggml_tensor* k_fa   = permute_to(ctx, k_v, 0, 2, 1, 3);
        ggml_tensor* v_fa   = permute_to(ctx, v_v, 0, 2, 1, 3);

        ggml_tensor* att = flash_attn_op(ctx, q_fa, k_fa, v_fa, use_f16_vk);
        ggml_tensor* ca  = linear_op(ctx, ggml_reshape_2d(ctx, att, C, Lq),
                                     weights_.tensor(pfx + ".cross_attn.out_proj.weight"),
                                     weights_.tensor(pfx + ".cross_attn.out_proj.bias"));
        ggml_tensor* out = ggml_add(ctx, q_seq, ggml_mul(ctx, ca, weights_.tensor(pfx + ".gamma_1.scale")));

        ggml_tensor* n3 = layer_norm_op(ctx, out, weights_.tensor(pfx + ".norm3.weight"), weights_.tensor(pfx + ".norm3.bias"));
        if (use_f16_vk) n3 = ggml_cast(ctx, n3, GGML_TYPE_F16);
        ggml_tensor* ff = ggml_gelu_erf(ctx, linear_op(ctx, n3, weights_.tensor(pfx + ".linear1.weight"),
                                                       weights_.tensor(pfx + ".linear1.bias")));
        if (use_f16_vk) ff = ggml_cast(ctx, ff, GGML_TYPE_F16);
        ff  = linear_op(ctx, ff, weights_.tensor(pfx + ".linear2.weight"), weights_.tensor(pfx + ".linear2.bias"));
        out = ggml_add(ctx, out, ggml_mul(ctx, ff, weights_.tensor(pfx + ".gamma_2.scale")));
        return apply_my_group_norm(out, pfx + ".norm_out");
    };

    for (int l = 0; l < t_layers_; ++l) {
        const std::string lf = "crosstransformer.layers." + std::to_string(l);
        const std::string lt = "crosstransformer.layers_t." + std::to_string(l);
        if (l % 2 == 0) {
            xf = apply_self_attn_layer(xf, lf);
            xm = apply_self_attn_layer(xm, lt);
        } else {
            ggml_tensor* old_xf = xf;
            xf = apply_cross_attn_layer(xf, xm, lf);
            xm = apply_cross_attn_layer(xm, old_xf, lt);
        }
    }

    // Unflatten back to Freq [T1, Fr, C, 1] and Time [T2, 1, C, 1]
    x  = permute_to(ctx, ggml_reshape_4d(ctx, xf, C, Fr, T1, 1), 2, 1, 0, 3);
    xt = permute_to(ctx, ggml_reshape_4d(ctx, xm, C, T2, 1, 1), 1, 2, 0, 3);

    // 6. Dual Decoders (Freq & Time, depth = 4)
    for (int idx = 0; idx < depth_; ++idx) {
        const bool is_last = (idx == depth_ - 1);

        // Freq decoder
        {
            ggml_tensor* skip    = saved_f.back();
            saved_f.pop_back();
            const std::string dp = "decoder." + std::to_string(idx);
            x                    = ggml_add(ctx, x, skip);
            x                    = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, weights_.tensor(dp + ".rewrite.weight"), x, 1, 1, 1, 1, 1, 1),
                weights_.tensor(dp + ".rewrite.bias"));
            x = glu_dim2(ctx, x);
            {
                ggml_tensor* rows = permute_to(ctx, x, 0, 3, 2, 1);
                rows              = apply_dconv(rows, dp + ".dconv");
                x                 = permute_to(ctx, rows, 0, 3, 2, 1);
            }
            x = apply_conv_tr_freq(x, dp + ".conv_tr");
            if (!is_last) x = ggml_gelu_erf(ctx, x);
        }

        // Time decoder
        {
            ggml_tensor* skip    = saved_t.back();
            saved_t.pop_back();
            const int64_t len_t  = lengths_t.back();
            lengths_t.pop_back();
            const std::string dp = "tdecoder." + std::to_string(idx);
            xt                   = ggml_add(ctx, xt, skip);
            ggml_tensor* rw      = weights_.tensor(dp + ".rewrite.weight"); // [3, C, 2*C]
            xt                   = add_conv2d_bias(
                ctx,
                ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, rw, 3, 1, rw->ne[1], rw->ne[2]), xt, 1, 1, 1, 0, 1, 1),
                weights_.tensor(dp + ".rewrite.bias"));
            xt = glu_dim2(ctx, xt);
            xt = apply_dconv(xt, dp + ".dconv");
            xt = apply_conv_tr_time(xt, dp + ".conv_tr", len_t);
            if (!is_last) xt = ggml_gelu_erf(ctx, xt);
        }
    }

    ggml_set_output(x);
    ggml_set_output(xt);
    ggml_build_forward_expand(gf, x);
    ggml_build_forward_expand(gf, xt);

    if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
        ggml_free(ctx);
        throw std::runtime_error("Failed allocating HTDemucs graph on Vulkan");
    }
    ggml_backend_tensor_set(x_inp, x_in.data(), 0, ggml_nbytes(x_inp));
    ggml_backend_tensor_set(xt_inp, xt_in.data(), 0, ggml_nbytes(xt_inp));
    if (ggml_backend_graph_compute(engine_.backend(), gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("HTDemucs Vulkan graph compute failed");
    }

    std::vector<float> out_spec(static_cast<size_t>(n_sources_ * 4) * plane);
    std::vector<float> out_time(static_cast<size_t>(n_sources_ * 2 * train_len));
    ggml_backend_tensor_get(x, out_spec.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_get(xt, out_time.data(), 0, ggml_nbytes(xt));
    ggml_free(ctx);

    // 7. Parallel iSTFT + time-branch sum across all 6 stems
    const int n_bins_full = Fq + 1;     // 2049
    const int n_frm_full  = T_spec + 4; // 340
    const int le_audio    = hl * T_spec + 2 * pad_s;
    const float std_f32   = static_cast<float>(std_f);
    const float mean_f32  = static_cast<float>(mean_f);
    const float std_t32   = static_cast<float>(std_t);
    const float mean_t32  = static_cast<float>(mean_t);

    std::array<StereoBuffer, 6> stems;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int s = 0; s < 6; ++s) {
        auto make_spec_ch = [&](int ch_offset) {
            ComplexSpectrum cs;
            cs.n_bins   = n_bins_full;
            cs.n_frames = n_frm_full;
            cs.real.assign(static_cast<size_t>(n_bins_full * n_frm_full), 0.0f);
            cs.imag.assign(static_cast<size_t>(n_bins_full * n_frm_full), 0.0f);
            const float* p_re = out_spec.data() + static_cast<size_t>((s * 4 + ch_offset) * plane);
            const float* p_im = out_spec.data() + static_cast<size_t>((s * 4 + ch_offset + 1) * plane);
            for (int f = 0; f < Fq; ++f) {
                const size_t sr = static_cast<size_t>(f * T_spec);
                const size_t dr = static_cast<size_t>(f * n_frm_full + 2);
                for (int t = 0; t < T_spec; ++t) {
                    cs.real[dr + static_cast<size_t>(t)] = p_re[sr + static_cast<size_t>(t)] * std_f32 + mean_f32;
                    cs.imag[dr + static_cast<size_t>(t)] = p_im[sr + static_cast<size_t>(t)] * std_f32 + mean_f32;
                }
            }
            return cs;
        };

        const auto wav_l_full = istft_1d(make_spec_ch(0), n_fft_, hl, hann_window_, le_audio, /*normalized=*/true, /*center=*/true);
        const auto wav_r_full = istft_1d(make_spec_ch(2), n_fft_, hl, hann_window_, le_audio, /*normalized=*/true, /*center=*/true);

        auto& st       = stems[static_cast<size_t>(s)];
        st.sample_rate = sample_rate_;
        st.left.resize(static_cast<size_t>(copy_n));
        st.right.resize(static_cast<size_t>(copy_n));
        const float* tl = out_time.data() + static_cast<size_t>((s * 2 + 0) * train_len);
        const float* tr = out_time.data() + static_cast<size_t>((s * 2 + 1) * train_len);
        for (int i = 0; i < copy_n; ++i) {
            st.left[static_cast<size_t>(i)] =
                wav_l_full[static_cast<size_t>(pad_s + i)] + (tl[i] * std_t32 + mean_t32);
            st.right[static_cast<size_t>(i)] =
                wav_r_full[static_cast<size_t>(pad_s + i)] + (tr[i] * std_t32 + mean_t32);
        }
    }
    return stems;
}

std::array<StereoBuffer, kNumStems> HTDemucsSeparator::separate(const StereoBuffer& mix, const JobControl& ctl) {
    ctl.check_cancelled();
    // Leave unextracted stem slots `.empty()` to avoid allocating/warping/writing ~500 MB of pure zeros!
    std::array<StereoBuffer, kNumStems> result;
    if (mix.empty()) return result;

    std::vector<float> in_l = mix.left;
    std::vector<float> in_r = mix.right.empty() ? mix.left : mix.right;
    if (mix.sample_rate != sample_rate_) {
        in_l = resample_mono(in_l, mix.sample_rate, sample_rate_);
        in_r = resample_mono(in_r, mix.sample_rate, sample_rate_);
    }

    const int n_in = static_cast<int>(in_l.size());
    // Map HTDemucs 6 sources [drums, bass, other, vocals, guitar, piano] -> Midifier StemKind slots
    constexpr std::array<StemKind, 6> kHtMap = {
        StemKind::Drums,          // 0: drums
        StemKind::Bass,           // 1: bass
        StemKind::Keys,           // 2: other (synths, keys, strings, miscellaneous melodic)
        StemKind::Vocals,         // 3: vocals
        StemKind::EGuitar, // 4: guitar
        StemKind::Piano,          // 5: piano
    };

    constexpr uint16_t kHtEmitMask =
        (1u << static_cast<int>(StemKind::Drums))   |
        (1u << static_cast<int>(StemKind::Bass))    |
        (1u << static_cast<int>(StemKind::Keys))    |
        (1u << static_cast<int>(StemKind::Vocals))  |
        (1u << static_cast<int>(StemKind::EGuitar)) |
        (1u << static_cast<int>(StemKind::Piano));

    // Fast path: clip fits inside a single 7.8s HTDemucs training segment
    if (n_in <= segment_samples_) {
        const double dur_s = static_cast<double>(n_in) / static_cast<double>(sample_rate_);
        if (ctl.on_stem_window) {
            LiveStemWindowEvent pre;
            pre.active_start_sec = 0.0;
            pre.active_end_sec   = dur_s;
            pre.sample_rate      = sample_rate_;
            pre.start_frame      = 0;
            pre.total_frames     = static_cast<size_t>(n_in);
            ctl.on_stem_window(pre);
        }
        if (ctl.on_update) {
            ctl.on_update(0.15f, "Separating 6 Stems on Vulkan (HTDemucs 6s)",
                          "Running hybrid time+freq transformer window 1 / 1...", false);
        }
        const auto raw = separate_raw_window(in_l.data(), in_r.data(), n_in);
        for (int s = 0; s < 6; ++s) {
            const size_t dst_idx = static_cast<size_t>(kHtMap[static_cast<size_t>(s)]);
            result[dst_idx]      = raw[static_cast<size_t>(s)];
        }
        if (ctl.on_stem_window) {
            LiveStemWindowEvent ev;
            ev.t_start_sec  = 0.0;
            ev.t_end_sec    = dur_s;
            ev.sample_rate  = sample_rate_;
            ev.start_frame  = 0;
            ev.total_frames = static_cast<size_t>(n_in);
            ev.stem_mask    = kHtEmitMask;
            for (int s = 0; s < 6; ++s) {
                const size_t dst_idx = static_cast<size_t>(kHtMap[static_cast<size_t>(s)]);
                ev.window_stems[dst_idx] = result[dst_idx];
            }
            ctl.on_stem_window(ev);
        }
        if (ctl.on_update) {
            ctl.on_update(1.0f, "Separating 6 Stems on Vulkan (HTDemucs 6s)",
                          "Separated 6 stems (window 1 / 1)", true);
        }
        return result;
    }

    // Multi-window overlap-add with smooth raised-cosine Tukey window
    const float olap         = std::clamp(ctl.separation_overlap, 0.10f, 0.50f);
    const int   olap_samples = std::clamp(static_cast<int>(std::lround(olap * static_cast<float>(segment_samples_))), 1, segment_samples_ / 2);
    const int   hop          = std::max(1, segment_samples_ - olap_samples);

    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> win_w(static_cast<size_t>(segment_samples_), 1.0f);
    for (int i = 0; i < olap_samples; ++i) {
        const float fade = static_cast<float>(0.5 * (1.0 - std::cos(kPi * (static_cast<double>(i) + 0.5) / static_cast<double>(olap_samples))));
        const float w    = std::max(1e-2f, fade);
        win_w[static_cast<size_t>(i)]                            = w;
        win_w[static_cast<size_t>(segment_samples_ - 1 - i)]     = w;
    }

    std::vector<int> starts;
    for (int s = 0; s <= n_in - segment_samples_; s += hop) {
        starts.push_back(s);
    }
    if (starts.empty() || starts.back() + segment_samples_ < n_in) {
        starts.push_back(std::max(0, n_in - segment_samples_));
    }

    std::array<std::vector<float>, 6> acc_l, acc_r;
    for (int s = 0; s < 6; ++s) {
        acc_l[static_cast<size_t>(s)].assign(static_cast<size_t>(n_in), 0.0f);
        acc_r[static_cast<size_t>(s)].assign(static_cast<size_t>(n_in), 0.0f);
    }
    std::vector<float> norm_w(static_cast<size_t>(n_in), 0.0f);

    const int n_wins = static_cast<int>(starts.size());
    for (int wi = 0; wi < n_wins; ++wi) {
        ctl.check_cancelled();
        const int    s       = starts[static_cast<size_t>(wi)];
        const int    len     = std::min(segment_samples_, n_in - s);
        const double t_start = static_cast<double>(s) / static_cast<double>(sample_rate_);
        const double t_end   = static_cast<double>(s + len) / static_cast<double>(sample_rate_);

        if (ctl.on_stem_window) {
            LiveStemWindowEvent pre;
            pre.active_start_sec = t_start;
            pre.active_end_sec   = t_end;
            pre.sample_rate      = sample_rate_;
            pre.start_frame      = static_cast<size_t>(s);
            pre.total_frames     = static_cast<size_t>(n_in);
            ctl.on_stem_window(pre);
        }
        if (ctl.on_update) {
            char hdr[112], det[128];
            std::snprintf(hdr, sizeof(hdr), "Separating 6 Stems (HTDemucs) — Window %d / %d", wi + 1, n_wins);
            std::snprintf(det, sizeof(det), "Hybrid Time+Freq Transformer (%.1fs – %.1fs)", t_start, t_end);
            ctl.on_update(static_cast<float>(wi) / static_cast<float>(std::max(1, n_wins)), hdr, det, false);
        }

        // Fast silent-window bypass
        float win_peak = 0.0f;
        for (int i = 0; i < len; ++i) {
            win_peak = std::max(win_peak, std::max(std::abs(in_l[static_cast<size_t>(s + i)]),
                                                   std::abs(in_r[static_cast<size_t>(s + i)])));
        }
        if (win_peak >= 1e-4f) {
            const auto raw = separate_raw_window(in_l.data() + s, in_r.data() + s, len);
            for (int i = 0; i < len; ++i) {
                const float w = win_w[static_cast<size_t>(i)];
                norm_w[static_cast<size_t>(s + i)] += w;
                for (int k = 0; k < 6; ++k) {
                    acc_l[static_cast<size_t>(k)][static_cast<size_t>(s + i)] += raw[static_cast<size_t>(k)].left[static_cast<size_t>(i)] * w;
                    acc_r[static_cast<size_t>(k)][static_cast<size_t>(s + i)] += raw[static_cast<size_t>(k)].right[static_cast<size_t>(i)] * w;
                }
            }
        } else {
            for (int i = 0; i < len; ++i) {
                norm_w[static_cast<size_t>(s + i)] += win_w[static_cast<size_t>(i)];
            }
        }

        if (ctl.on_stem_window && len > 0) {
            LiveStemWindowEvent ev;
            ev.t_start_sec  = t_start;
            ev.t_end_sec    = t_end;
            ev.sample_rate  = sample_rate_;
            ev.start_frame  = static_cast<size_t>(s);
            ev.total_frames = static_cast<size_t>(n_in);
            ev.stem_mask    = kHtEmitMask;
            for (int k = 0; k < 6; ++k) {
                const size_t dst_idx = static_cast<size_t>(kHtMap[static_cast<size_t>(k)]);
                auto& sb       = ev.window_stems[dst_idx];
                sb.sample_rate = sample_rate_;
                sb.left.resize(static_cast<size_t>(len));
                sb.right.resize(static_cast<size_t>(len));
                for (int i = 0; i < len; ++i) {
                    const float inv = 1.0f / std::max(1e-8f, norm_w[static_cast<size_t>(s + i)]);
                    sb.left[static_cast<size_t>(i)]  = acc_l[static_cast<size_t>(k)][static_cast<size_t>(s + i)] * inv;
                    sb.right[static_cast<size_t>(i)] = acc_r[static_cast<size_t>(k)][static_cast<size_t>(s + i)] * inv;
                }
            }
            ctl.on_stem_window(ev);
        }

        if (ctl.gpu_yield_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
        }
    }

    for (int k = 0; k < 6; ++k) {
        const size_t dst_idx = static_cast<size_t>(kHtMap[static_cast<size_t>(k)]);
        auto& st             = result[dst_idx];
        st.sample_rate       = sample_rate_;
        st.left.resize(static_cast<size_t>(n_in));
        st.right.resize(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            const float inv = 1.0f / std::max(1e-8f, norm_w[static_cast<size_t>(i)]);
            st.left[static_cast<size_t>(i)]  = acc_l[static_cast<size_t>(k)][static_cast<size_t>(i)] * inv;
            st.right[static_cast<size_t>(i)] = acc_r[static_cast<size_t>(k)][static_cast<size_t>(i)] * inv;
        }
    }

    if (ctl.on_update) {
        char done_msg[128];
        std::snprintf(done_msg, sizeof(done_msg), "Separated 6 stems across %d windows (HTDemucs 6s)", n_wins);
        ctl.on_update(1.0f, "Separating 6 Stems (HTDemucs)", done_msg, true);
    }
    return result;
}

} // namespace stem
