#include "core/stem_fission.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace stem {

namespace {

constexpr double kPi = 3.14159265358979323846;

// RAII GPU-resident tensor buffer (allocated once per submodel; keeps activations in VRAM across all layers!)
struct ResidentGpuBuf {
    ggml_context*         ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor*          t   = nullptr;

    ResidentGpuBuf() = default;
    ResidentGpuBuf(const VulkanEngine& engine, ggml_type tp, const std::vector<int64_t>& ne) {
        ggml_init_params ip{};
        ip.mem_size   = ggml_tensor_overhead() * 4;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        ctx = ggml_init(ip);
        if (!ctx) throw std::runtime_error("ggml_init failed for ResidentGpuBuf");
        if (ne.size() == 1)      t = ggml_new_tensor_1d(ctx, tp, ne[0]);
        else if (ne.size() == 2) t = ggml_new_tensor_2d(ctx, tp, ne[0], ne[1]);
        else if (ne.size() == 3) t = ggml_new_tensor_3d(ctx, tp, ne[0], ne[1], ne[2]);
        else if (ne.size() == 4) t = ggml_new_tensor_4d(ctx, tp, ne[0], ne[1], ne[2], ne[3]);
        else {
            ggml_free(ctx);
            ctx = nullptr;
            throw std::runtime_error("Unsupported rank for ResidentGpuBuf");
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, engine.backend());
        if (!buf) {
            ggml_free(ctx);
            ctx = nullptr;
            t   = nullptr;
            throw std::runtime_error("ggml_backend_alloc_ctx_tensors failed for ResidentGpuBuf");
        }
    }
    ~ResidentGpuBuf() { reset(); }
    ResidentGpuBuf(const ResidentGpuBuf&)            = delete;
    ResidentGpuBuf& operator=(const ResidentGpuBuf&) = delete;
    ResidentGpuBuf(ResidentGpuBuf&& o) noexcept : ctx(o.ctx), buf(o.buf), t(o.t) {
        o.ctx = nullptr; o.buf = nullptr; o.t = nullptr;
    }
    ResidentGpuBuf& operator=(ResidentGpuBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ctx = o.ctx; buf = o.buf; t = o.t;
            o.ctx = nullptr; o.buf = nullptr; o.t = nullptr;
        }
        return *this;
    }
    void reset() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        t = nullptr;
    }
};

ggml_tensor* view_3d_f16(ggml_context* ctx, ggml_tensor* raw_1d, int64_t d0, int64_t d1, int64_t d2, int64_t off2 = 0) {
    const size_t nb1 = static_cast<size_t>(d0) * sizeof(ggml_fp16_t);
    const size_t nb2 = nb1 * static_cast<size_t>(d1);
    return ggml_view_3d(ctx, raw_1d, d0, d1, d2, nb1, nb2, static_cast<size_t>(off2) * nb2);
}

ggml_context* make_sf_graph_ctx(size_t max_nodes = 16384) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (2 * 1024 * 1024);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml_init failed for StemFission graph context");
    return ctx;
}

std::vector<int> parse_csv_ints(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

std::vector<std::string> split_csv_strs(const std::string& csv) {
    std::vector<std::string> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

// Exact torchaudio.functional.resample(orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99, sinc_interp_hann).
std::vector<float> resample_sinc_hann(const std::vector<float>& in, int orig_freq, int new_freq) {
    if (in.empty() || orig_freq <= 0 || new_freq <= 0) return {};
    if (orig_freq == new_freq) return in;

    const int g      = std::gcd(orig_freq, new_freq);
    const int orig_f = orig_freq / g;
    const int new_f  = new_freq / g;

    constexpr int    kLowpassWidth = 6;
    constexpr double kRolloff      = 0.99;
    const double base_freq = std::min(static_cast<double>(orig_f), static_cast<double>(new_f)) * kRolloff;
    const int    width     = static_cast<int>(std::ceil(static_cast<double>(kLowpassWidth) * static_cast<double>(orig_f) / base_freq));
    const int    ksize     = 2 * width + 1;
    const double scale     = base_freq / static_cast<double>(orig_f);

    // Precompute polyphase kernel [new_f, ksize] centered at integer offset `center_off[p] = floor(p * orig_f / new_f)`
    std::vector<int>   center_off(static_cast<size_t>(new_f), 0);
    std::vector<float> kernels(static_cast<size_t>(new_f) * static_cast<size_t>(ksize), 0.0f);
    for (int p = 0; p < new_f; ++p) {
        const double exact_pos = static_cast<double>(p) * static_cast<double>(orig_f) / static_cast<double>(new_f);
        const int    c_off     = static_cast<int>(std::floor(exact_pos));
        const double frac_rem  = exact_pos - static_cast<double>(c_off);
        center_off[static_cast<size_t>(p)] = c_off;
        float* row = kernels.data() + static_cast<size_t>(p) * static_cast<size_t>(ksize);
        for (int j = 0; j < ksize; ++j) {
            const int    idx     = j - width;
            const double t_in    = (static_cast<double>(idx) - frac_rem) * scale;
            const double win_arg = std::clamp(t_in / static_cast<double>(kLowpassWidth), -1.0, 1.0);
            const double cw      = std::cos(0.5 * kPi * win_arg);
            const double win     = cw * cw;
            const double x       = t_in * kPi;
            const double sinc    = (std::abs(x) < 1e-12) ? 1.0 : (std::sin(x) / x);
            row[j]               = static_cast<float>(sinc * win * scale);
        }
    }

    const int64_t n_in  = static_cast<int64_t>(in.size());
    const int64_t n_out = (static_cast<int64_t>(new_f) * n_in + orig_f - 1) / orig_f;
    std::vector<float> out(static_cast<size_t>(n_out), 0.0f);

    for (int64_t n = 0; n < n_out; ++n) {
        const int64_t blk  = n / new_f;
        const int     p    = static_cast<int>(n % new_f);
        const int64_t base = blk * orig_f + center_off[static_cast<size_t>(p)] - width;
        const float*  row  = kernels.data() + static_cast<size_t>(p) * static_cast<size_t>(ksize);
        double acc = 0.0;
        for (int j = 0; j < ksize; ++j) {
            const int64_t src_i = base + j;
            if (src_i >= 0 && src_i < n_in) {
                acc += static_cast<double>(in[static_cast<size_t>(src_i)]) * static_cast<double>(row[j]);
            }
        }
        out[static_cast<size_t>(n)] = static_cast<float>(acc);
    }
    return out;
}

// PyTorch F.pad(x, (pad_l, pad_r), mode="reflect") for 1D audio signal.
std::vector<float> reflect_pad_1d(const float* src, int n, int pad_l, int pad_r) {
    if (n <= 0) return std::vector<float>(static_cast<size_t>(std::max(0, pad_l + pad_r)), 0.0f);
    std::vector<float> out(static_cast<size_t>(pad_l + n + pad_r), 0.0f);
    auto reflect_idx = [&](int idx) -> int {
        if (n <= 1) return 0;
        while (idx < 0 || idx >= n) {
            if (idx < 0) idx = -idx;
            if (idx >= n) idx = 2 * (n - 1) - idx;
        }
        return idx;
    };
    for (int i = 0; i < pad_l; ++i) {
        out[static_cast<size_t>(i)] = src[reflect_idx(i - pad_l)];
    }
    std::copy_n(src, n, out.data() + pad_l);
    for (int i = 0; i < pad_r; ++i) {
        out[static_cast<size_t>(pad_l + n + i)] = src[reflect_idx(n + i)];
    }
    return out;
}

ggml_tensor* layer_norm_affine(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps = 1e-5f) {
    ggml_tensor* n = ggml_norm(ctx, x, eps);
    if (w) n = ggml_mul(ctx, n, w);
    if (b) n = ggml_add(ctx, n, b);
    return n;
}

ggml_tensor* rms_norm_scaled(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps = 1e-12f) {
    ggml_tensor* n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, n, w);
}

ggml_tensor* linear_op(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

ggml_tensor* conv2d_op(ggml_context* ctx, bool use_direct, ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1) {
    if (use_direct) {
        return ggml_conv_2d_direct(ctx, w, x, s0, s1, p0, p1, 1, 1);
    }
    return ggml_conv_2d(ctx, w, x, s0, s1, p0, p1, 1, 1);
}

ggml_tensor* conv2d_dw_op(ggml_context* ctx, bool use_direct, ggml_tensor* w, ggml_tensor* x, int s0, int s1, int p0, int p1) {
    if (use_direct) {
        return ggml_conv_2d_dw_direct(ctx, w, x, s0, s1, p0, p1, 1, 1);
    }
    return ggml_conv_2d_dw(ctx, w, x, s0, s1, p0, p1, 1, 1);
}

StemKind stem_name_to_kind(const std::string& name) {
    if (name == "drums")  return StemKind::Drums;
    if (name == "bass")   return StemKind::Bass;
    if (name == "vocals") return StemKind::Vocals;
    return StemKind::Keys; // "other" -> Keys & Synth / Other slot (matches HTDemucs & RoFormer!)
}

} // namespace

struct StemFissionSeparator::GpuWorkCache {
    int                         n_frames_expected = 0;
    std::vector<int>            layer_T;
    ResidentGpuBuf              trunk_a;
    ResidentGpuBuf              trunk_b;
    ResidentGpuBuf              pos_buf;
    std::vector<ResidentGpuBuf> ad_bufs;
    std::vector<ResidentGpuBuf> skip_bufs;
};

void StemFissionSeparator::ensure_gpu_work_cache(
    int                     n_frames_expected,
    const std::vector<int>& layer_T) const {
    if (gpu_cache_ && gpu_cache_->n_frames_expected == n_frames_expected && gpu_cache_->layer_T == layer_T) {
        return;
    }
    auto c = std::make_unique<GpuWorkCache>();
    c->n_frames_expected = n_frames_expected;
    c->layer_T           = layer_T;

    const int64_t trunk_elems = static_cast<int64_t>(sep_dim_) * static_cast<int64_t>(sep_bands_) *
                                static_cast<int64_t>(n_frames_expected);
    c->trunk_a = ResidentGpuBuf(engine_, GGML_TYPE_F16, {trunk_elems});
    c->trunk_b = ResidentGpuBuf(engine_, GGML_TYPE_F16, {trunk_elems});

    const int max_pos_len = std::max(n_frames_expected, sep_bands_);
    c->pos_buf = ResidentGpuBuf(engine_, GGML_TYPE_I32, {static_cast<int64_t>(max_pos_len)});
    {
        std::vector<int32_t> pos_vec(static_cast<size_t>(max_pos_len));
        std::iota(pos_vec.begin(), pos_vec.end(), 0);
        ggml_backend_tensor_set(c->pos_buf.t, pos_vec.data(), 0, pos_vec.size() * sizeof(int32_t));
    }

    c->ad_bufs.reserve(layer_T.size());
    for (size_t a = 0; a < layer_T.size(); ++a) {
        c->ad_bufs.emplace_back(engine_, GGML_TYPE_F32,
                                std::vector<int64_t>{static_cast<int64_t>(sep_dim_), 1, static_cast<int64_t>(layer_T[a])});
    }

    // Pre-allocate exact F16 skip buffers for every Downsample point in `strides_`
    int cur_s = 1, cur_t = n_frames_expected;
    for (size_t l = 0; l < strides_.size(); ++l) {
        const int ns = strides_[l];
        if (ns > cur_s) {
            c->skip_bufs.emplace_back(
                engine_, GGML_TYPE_F16,
                std::vector<int64_t>{static_cast<int64_t>(sep_dim_), static_cast<int64_t>(sep_bands_), static_cast<int64_t>(cur_t)});
            cur_t = (cur_t + 1) / 2;
        } else if (ns < cur_s) {
            cur_t = layer_T[l + 1];
        }
        cur_s = ns;
    }
    gpu_cache_ = std::move(c);
}

StemFissionSeparator::StemFissionSeparator(
    const VulkanEngine&          engine,
    const std::filesystem::path& gguf_path)
    : engine_(engine) {
    // Keep the large AudioEncoder quantized (Q8_0/Q4_0) while promoting Separator 2D linear weights (`s*`)
    // to F16 in VRAM on Vulkan so compute-bound 205k-token AxialBlocks hit RDNA3 FP16 WMMA tensor cores (~1.6x faster!).
    weights_.load(gguf_path, &engine_, 128, "s");

    variant_       = weights_.get_str("fission.variant", "v1-small");
    sample_rate_   = static_cast<int>(weights_.get_u32("fission.sample_rate", 44100));
    n_fft_         = static_cast<int>(weights_.get_u32("fission.n_fft", 2048));
    hop_length_    = static_cast<int>(weights_.get_u32("fission.hop_length", 441));
    chunk_samples_ = static_cast<int>(weights_.get_u32("fission.chunk_samples", 8 * 44100));

    enc_sr_              = static_cast<int>(weights_.get_u32("fission.enc.sample_rate", 24000));
    enc_n_fft_           = static_cast<int>(weights_.get_u32("fission.enc.n_fft", 1024));
    enc_hop_             = static_cast<int>(weights_.get_u32("fission.enc.hop_length", 240));
    enc_n_mels_          = static_cast<int>(weights_.get_u32("fission.enc.n_mels", 128));
    enc_dim_             = static_cast<int>(weights_.get_u32("fission.enc.dim", 1024));
    enc_depth_           = static_cast<int>(weights_.get_u32("fission.enc.depth", 24));
    enc_heads_           = static_cast<int>(weights_.get_u32("fission.enc.heads", 16));
    enc_loudest_channel_ = weights_.get_u32("fission.enc.loudest_channel", 0) != 0;

    sep_stems_          = static_cast<int>(weights_.get_u32("fission.sep.stems", 4));
    sep_dim_            = static_cast<int>(weights_.get_u32("fission.sep.dim", 384));
    sep_heads_          = static_cast<int>(weights_.get_u32("fission.sep.heads", 6));
    sep_bands_          = static_cast<int>(weights_.get_u32("fission.sep.bands", 128));
    sep_spectral_dim_   = static_cast<int>(weights_.get_u32("fission.sep.spectral_dim", 128));
    sep_spectral_heads_ = static_cast<int>(weights_.get_u32("fission.sep.spectral_heads", 4));
    sep_feature_layers_ = static_cast<int>(weights_.get_u32("fission.sep.feature_layers", 25));
    refinement_passes_  = static_cast<int>(weights_.get_u32("fission.sep.refinement_passes", 0));
    conv_kernel_        = static_cast<int>(weights_.get_u32("fission.sep.conv_kernel", 0));
    value_gain_         = weights_.get_u32("fission.sep.value_gain", 0) != 0;
    band_bias_          = weights_.get_u32("fission.sep.band_bias", 0) != 0;
    extend_edges_       = weights_.get_u32("fission.sep.extend_edges", 1) != 0;
    strides_            = parse_csv_ints(weights_.get_str("fission.sep.strides", "1,1,1,1,1,1,1,1"));
    num_submodels_      = static_cast<int>(weights_.get_u32("fission.sep.num_submodels", 1));
    residual_name_      = weights_.get_str("fission.sep.residual", "");

    // Read submodel stem labels from variant defaults (or GGUF metadata)
    if (variant_ == "v1-large") {
        submodel_stems_ = {"vocals", "drums", "bass"};
    } else if (variant_ == "dereverb-v1-large") {
        submodel_stems_ = {"vocals"};
    } else {
        submodel_stems_ = {"drums,bass,other,vocals"};
    }

    hann_1024_ = weights_.read_tensor_f32("dsp.hann_1024");
    hann_2048_ = weights_.read_tensor_f32("dsp.hann_2048");
    mel_fb_    = weights_.read_tensor_f32("dsp.mel_fb"); // [128, 513]

    // Precompute sparse non-zero bin spans per mel filterband (~97% zero-skip in encode_chunk_features!)
    const int enc_nbins = enc_n_fft_ / 2 + 1;
    mel_fb_lo_.assign(static_cast<size_t>(enc_n_mels_), enc_nbins);
    mel_fb_hi_.assign(static_cast<size_t>(enc_n_mels_), -1);
    if (static_cast<int>(mel_fb_.size()) >= enc_n_mels_ * enc_nbins) {
        for (int m = 0; m < enc_n_mels_; ++m) {
            const float* fb = mel_fb_.data() + static_cast<size_t>(m * enc_nbins);
            int lo = enc_nbins, hi = -1;
            for (int f = 0; f < enc_nbins; ++f) {
                if (fb[f] != 0.0f) {
                    if (lo == enc_nbins) lo = f;
                    hi = f;
                }
            }
            mel_fb_lo_[static_cast<size_t>(m)] = lo;
            mel_fb_hi_[static_cast<size_t>(m)] = hi;
        }
    }

    // Preload tiny adapter layer-mix weights (~900 KB total) so we can release 455 MB - 1.1 GB of host GGUF bytes!
    const int n_adapters_cfg = static_cast<int>(strides_.size()) + 1;
    adapter_host_weights_.resize(static_cast<size_t>(num_submodels_));
    for (int m = 0; m < num_submodels_; ++m) {
        const std::string sp = "s" + std::to_string(m);
        adapter_host_weights_[static_cast<size_t>(m)].resize(static_cast<size_t>(n_adapters_cfg));
        for (int a = 0; a < n_adapters_cfg; ++a) {
            const std::string ap = sp + ".ad." + std::to_string(a);
            if (weights_.has_tensor(ap + ".lw") && weights_.has_tensor(ap + ".lb")) {
                adapter_host_weights_[static_cast<size_t>(m)][static_cast<size_t>(a)].lw = weights_.read_tensor_f32(ap + ".lw");
                adapter_host_weights_[static_cast<size_t>(m)][static_cast<size_t>(a)].lb = weights_.read_tensor_f32(ap + ".lb");
            }
        }
    }
    weights_.release_host_file_bytes();

    const int enc_head_dim = enc_dim_ / std::max(1, enc_heads_);
    enc_rope_swap_ = weights_.add_constant_f32(
        engine_, "sf.enc.rope_swap", {enc_head_dim, enc_head_dim}, make_rope_swap_matrix(enc_head_dim));

    // Pre-upload pooling averaging vector [group_size, 1] with values (1 / group_size) for fast GPU channel pooling
    const int pool_g = enc_dim_ / 128;
    std::vector<float> pool_w(static_cast<size_t>(pool_g), 1.0f / static_cast<float>(pool_g));
    weights_.add_constant_f32(engine_, "sf.enc.pool_w", {pool_g, 1}, pool_w);

    work_allocr_ = ggml_gallocr_new(engine_.buffer_type());
    if (!work_allocr_) {
        throw std::runtime_error("Failed creating ggml_gallocr for StemFissionSeparator.");
    }
}

StemFissionSeparator::~StemFissionSeparator() {
    gpu_cache_.reset();
    if (work_allocr_) {
        ggml_gallocr_free(work_allocr_);
        work_allocr_ = nullptr;
    }
}

std::vector<float> StemFissionSeparator::encode_chunk_features(
    const float* in_left,
    const float* in_right,
    int          n_samples,
    int&         out_frames) const {
    constexpr int kPatchT    = 4;
    constexpr int kPatchM    = 16;
    constexpr int kPooledDim = 128;
    constexpr int kFeatDim   = 1024; // 8 * 128
    constexpr float kMelMean = -4.089994845986366f;
    constexpr float kMelStd  =  2.0242277159094813f;

    out_frames = std::max(1, (n_samples + hop_length_ - 1) / hop_length_);
    const int n_layers = enc_depth_ + 1;

    // 1. Downmix stereo chunk -> mono (loudest channel for dereverb-v1-large, mean otherwise)
    std::vector<float> mono_44(static_cast<size_t>(n_samples), 0.0f);
    if (enc_loudest_channel_) {
        double sq_l = 0.0, sq_r = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            sq_l += static_cast<double>(in_left[i]) * in_left[i];
            sq_r += static_cast<double>(in_right[i]) * in_right[i];
        }
        const float* pick = (sq_r > sq_l) ? in_right : in_left;
        std::copy_n(pick, n_samples, mono_44.data());
    } else {
        for (int i = 0; i < n_samples; ++i) {
            mono_44[static_cast<size_t>(i)] = 0.5f * (in_left[i] + in_right[i]);
        }
    }

    // 2. Resample 44100 -> 24000 Hz matching torchaudio.functional.resample & ensure >= 1 step (960 samples)
    std::vector<float> mono_24 = resample_sinc_hann(mono_44, sample_rate_, enc_sr_);
    const int step_len = kPatchT * enc_hop_; // 960
    if (static_cast<int>(mono_24.size()) < step_len) {
        mono_24.resize(static_cast<size_t>(step_len), 0.0f);
    }

    // 3. Log-Mel spectrogram (reflect pad 392, STFT 1024/240 center=False, Slaney 128 mels)
    const int pad_mel = (enc_n_fft_ - enc_hop_) / 2; // 392
    const std::vector<float> padded = reflect_pad_1d(mono_24.data(), static_cast<int>(mono_24.size()), pad_mel, pad_mel);
    const ComplexSpectrum spec = stft_1d(padded, enc_n_fft_, enc_hop_, hann_1024_, /*normalized=*/false, /*center=*/false);
    const int n_bins   = spec.n_bins;   // 513
    const int n_frames = spec.n_frames; // ~800
    const int n_steps  = std::max(1, n_frames / kPatchT);
    const int n_patches_per_step = enc_n_mels_ / kPatchM; // 8
    const int n_tok    = n_steps * n_patches_per_step;

    std::vector<float> mel(static_cast<size_t>(n_frames) * static_cast<size_t>(enc_n_mels_), 0.0f);
    std::vector<float> mag_col(static_cast<size_t>(n_bins), 0.0f);
    for (int t = 0; t < n_frames; ++t) {
        for (int f = 0; f < n_bins; ++f) {
            const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(n_frames) + static_cast<size_t>(t);
            const float  re  = spec.real[idx];
            const float  im  = spec.imag[idx];
            mag_col[static_cast<size_t>(f)] = std::sqrt(re * re + im * im + 1e-9f);
        }
        float* dst = mel.data() + static_cast<size_t>(t) * static_cast<size_t>(enc_n_mels_);
        for (int m = 0; m < enc_n_mels_; ++m) {
            const int f_lo = mel_fb_lo_[static_cast<size_t>(m)];
            const int f_hi = mel_fb_hi_[static_cast<size_t>(m)];
            double acc = 0.0;
            if (f_lo <= f_hi) {
                const float* fb = mel_fb_.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
                for (int f = f_lo; f <= f_hi; ++f) {
                    acc += static_cast<double>(mag_col[static_cast<size_t>(f)]) * static_cast<double>(fb[f]);
                }
            }
            const float v = std::max(1e-5f, static_cast<float>(acc));
            dst[m] = (std::log(v) - kMelMean) / kMelStd;
        }
    }

    // 4. Pack patches [64, n_tok] where token (s * 8 + p) packs 4 frames x 16 mels matching Conv2d(1, dim, (4, 16))
    std::vector<float> patches(static_cast<size_t>(kPatchT * kPatchM) * static_cast<size_t>(n_tok), 0.0f);
    for (int s = 0; s < n_steps; ++s) {
        for (int p = 0; p < n_patches_per_step; ++p) {
            const int tok = s * n_patches_per_step + p;
            float* dst = patches.data() + static_cast<size_t>(tok) * static_cast<size_t>(kPatchT * kPatchM);
            for (int ft = 0; ft < kPatchT; ++ft) {
                const float* row = mel.data() + static_cast<size_t>(s * kPatchT + ft) * static_cast<size_t>(enc_n_mels_) + p * kPatchM;
                std::copy_n(row, kPatchM, dst + ft * kPatchM);
            }
        }
    }

    // 5. Compute 2D Axial Rotary Embedding cos/sin tables [head_dim, n_tok]
    const int head_dim = enc_dim_ / enc_heads_;
    const int half     = head_dim / 2;
    const int quarter  = head_dim / 4;
    std::vector<double> freqs(static_cast<size_t>(quarter), 0.0);
    const double log2_112 = std::log2(112.0);
    for (int q = 0; q < quarter; ++q) {
        const double exp_v = (quarter > 1) ? (static_cast<double>(q) * log2_112 / static_cast<double>(quarter - 1)) : 0.0;
        freqs[static_cast<size_t>(q)] = kPi * std::pow(2.0, exp_v);
    }
    std::vector<float> cos_half(static_cast<size_t>(n_tok) * static_cast<size_t>(half), 0.0f);
    std::vector<float> sin_half(static_cast<size_t>(n_tok) * static_cast<size_t>(half), 0.0f);
    for (int s = 0; s < n_steps; ++s) {
        const double s_pos = (n_steps > 1) ? (-1.0 + 2.0 * static_cast<double>(s) / static_cast<double>(n_steps - 1)) : -1.0;
        for (int p = 0; p < n_patches_per_step; ++p) {
            const double p_pos = -1.0 + 2.0 * static_cast<double>(p) / static_cast<double>(n_patches_per_step - 1);
            const int tok = s * n_patches_per_step + p;
            float* c_row = cos_half.data() + static_cast<size_t>(tok) * static_cast<size_t>(half);
            float* s_row = sin_half.data() + static_cast<size_t>(tok) * static_cast<size_t>(half);
            for (int q = 0; q < quarter; ++q) {
                const double a_s = s_pos * freqs[static_cast<size_t>(q)];
                const double a_p = p_pos * freqs[static_cast<size_t>(q)];
                c_row[q]           = static_cast<float>(std::cos(a_s));
                s_row[q]           = static_cast<float>(std::sin(a_s));
                c_row[quarter + q] = static_cast<float>(std::cos(a_p));
                s_row[quarter + q] = static_cast<float>(std::sin(a_p));
            }
        }
    }
    const std::vector<float> rope_cos = expand_rope_pairs(cos_half, n_tok, half);
    const std::vector<float> rope_sin = expand_rope_pairs(sin_half, n_tok, half);

    // 6. Execute PupuM2D AudioEncoder on Vulkan GPU (single unified graph; gallocr reuses block buffers -> ~150 MB scratch!)
    ggml_context* ctx = make_sf_graph_ctx(16384);
    ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 16384, false);

    ggml_tensor* x_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kPatchT * kPatchM, n_tok);
    ggml_tensor* t_cos  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, 1, n_tok);
    ggml_tensor* t_sin  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, 1, n_tok);
    ggml_set_input(x_in);
    ggml_set_input(t_cos);
    ggml_set_input(t_sin);

    ggml_tensor* pool_w = weights_.tensor("sf.enc.pool_w"); // [pool_g, 1]
    const int    pool_g = enc_dim_ / kPooledDim;
    const float  attn_s = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool   f16kv  = engine_.is_vulkan();

    auto pool_layer = [&](ggml_tensor* cur) -> ggml_tensor* {
        // cur: [enc_dim_, n_tok] -> [pool_g, 128, n_tok] -> matmul([pool_g, 1], ...) -> [1, 128, n_tok] -> [1024, n_steps, 1]
        ggml_tensor* r = ggml_reshape_3d(ctx, cur, pool_g, kPooledDim, n_tok);
        ggml_tensor* p = ggml_mul_mat(ctx, pool_w, r); // [1, 128, n_tok]
        return ggml_reshape_3d(ctx, p, kFeatDim, n_steps, 1);
    };

    // Patch embedding + patch_norm
    ggml_tensor* x = linear_op(ctx, x_in, weights_.tensor("enc.patch.w"), weights_.tensor("enc.patch.b")); // [dim, n_tok]
    x = layer_norm_affine(ctx, x, weights_.tensor("enc.patch.nw"), weights_.tensor("enc.patch.nb"), 1e-5f);

    std::vector<ggml_tensor*> pooled_layers;
    pooled_layers.reserve(static_cast<size_t>(n_layers));
    pooled_layers.push_back(pool_layer(x));

    for (int i = 0; i < enc_depth_; ++i) {
        const std::string pfx = "enc.b." + std::to_string(i);

        // Attention
        ggml_tensor* nx  = layer_norm_affine(ctx, x, weights_.tensor(pfx + ".an.w"), weights_.tensor(pfx + ".an.b"), 1e-5f);
        ggml_tensor* qkv = linear_op(ctx, nx, weights_.tensor(pfx + ".qkv.w"), weights_.tensor(pfx + ".qkv.b")); // [3*dim, n_tok]
        const size_t dim_bytes = static_cast<size_t>(enc_dim_) * sizeof(float);
        ggml_tensor* q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, enc_dim_, n_tok, qkv->nb[1], 0));
        ggml_tensor* k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, enc_dim_, n_tok, qkv->nb[1], dim_bytes));
        ggml_tensor* v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, enc_dim_, n_tok, qkv->nb[1], 2 * dim_bytes));

        q = ggml_reshape_3d(ctx, q, head_dim, enc_heads_, n_tok);
        k = ggml_reshape_3d(ctx, k, head_dim, enc_heads_, n_tok);
        v = ggml_reshape_3d(ctx, v, head_dim, enc_heads_, n_tok);

        // 2D interleaved rotary on Q & K: x*cos + (R_swap @ x)*sin
        ggml_tensor* q_rot = ggml_add(ctx, ggml_mul(ctx, q, t_cos), ggml_mul(ctx, ggml_mul_mat(ctx, enc_rope_swap_, q), t_sin));
        ggml_tensor* k_rot = ggml_add(ctx, ggml_mul(ctx, k, t_cos), ggml_mul(ctx, ggml_mul_mat(ctx, enc_rope_swap_, k), t_sin));

        // Permute [head_dim, heads, n_tok] -> [head_dim, n_tok, heads, 1] for ggml_flash_attn_ext
        ggml_tensor* q_fa = ggml_cont(ctx, ggml_permute(ctx, q_rot, 0, 2, 1, 3));
        ggml_tensor* k_fa = ggml_cont(ctx, ggml_permute(ctx, k_rot, 0, 2, 1, 3));
        ggml_tensor* v_fa = ggml_cont(ctx, ggml_permute(ctx, v,     0, 2, 1, 3));
        if (f16kv) {
            k_fa = ggml_cast(ctx, k_fa, GGML_TYPE_F16);
            v_fa = ggml_cast(ctx, v_fa, GGML_TYPE_F16);
        }
        ggml_tensor* att = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, nullptr, attn_s, 0.0f, 0.0f); // [head_dim, heads, n_tok, 1]
        att = ggml_reshape_2d(ctx, att, enc_dim_, n_tok);
        x = ggml_add(ctx, x, linear_op(ctx, att, weights_.tensor(pfx + ".ao.w"), weights_.tensor(pfx + ".ao.b")));

        // SwiGLU FFN: gate, value = chunk(2) -> silu(gate) * value
        ggml_tensor* fnx  = layer_norm_affine(ctx, x, weights_.tensor(pfx + ".fn.w"), weights_.tensor(pfx + ".fn.b"), 1e-5f);
        ggml_tensor* gv   = linear_op(ctx, fnx, weights_.tensor(pfx + ".fi.w"), weights_.tensor(pfx + ".fi.b")); // [8*dim, n_tok]
        const int64_t h4  = static_cast<int64_t>(4 * enc_dim_);
        ggml_tensor* gate = ggml_cont(ctx, ggml_view_2d(ctx, gv, h4, n_tok, gv->nb[1], 0));
        ggml_tensor* val  = ggml_cont(ctx, ggml_view_2d(ctx, gv, h4, n_tok, gv->nb[1], static_cast<size_t>(h4) * sizeof(float)));
        ggml_tensor* swi  = ggml_mul(ctx, ggml_silu(ctx, gate), val);
        x = ggml_add(ctx, x, linear_op(ctx, swi, weights_.tensor(pfx + ".fo.w"), weights_.tensor(pfx + ".fo.b")));

        if (i == enc_depth_ - 1) {
            x = layer_norm_affine(ctx, x, weights_.tensor("enc.norm.w"), weights_.tensor("enc.norm.b"), 1e-5f);
        }
        pooled_layers.push_back(pool_layer(x));
    }

    // Balanced tree concat along dim 2 -> [1024, n_steps, n_layers]
    while (pooled_layers.size() > 1) {
        std::vector<ggml_tensor*> next;
        next.reserve((pooled_layers.size() + 1) / 2);
        for (size_t i = 0; i < pooled_layers.size(); i += 2) {
            if (i + 1 < pooled_layers.size()) next.push_back(ggml_concat(ctx, pooled_layers[i], pooled_layers[i + 1], 2));
            else                              next.push_back(pooled_layers[i]);
        }
        pooled_layers = std::move(next);
    }
    ggml_tensor* feat_out = pooled_layers[0]; // [1024, n_steps, n_layers]
    ggml_set_output(feat_out);
    ggml_build_forward_expand(gf, feat_out);

    if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission AudioEncoder.");
    }

    ggml_backend_tensor_set(x_in,  patches.data(),  0, patches.size() * sizeof(float));
    ggml_backend_tensor_set(t_cos, rope_cos.data(), 0, rope_cos.size() * sizeof(float));
    ggml_backend_tensor_set(t_sin, rope_sin.data(), 0, rope_sin.size() * sizeof(float));
    engine_.compute_allocated(gf);

    // Download pooled features [n_layers, n_steps, 1024] (GGML ne = {1024, n_steps, n_layers})
    std::vector<float> step_feats(static_cast<size_t>(n_layers) * static_cast<size_t>(n_steps) * kFeatDim);
    ggml_backend_tensor_get(feat_out, step_feats.data(), 0, step_feats.size() * sizeof(float));
    ggml_free(ctx);

    // 7. Linearly interpolate from encoder steps -> separator frames [out_frames, n_layers, 1024] + LayerNorm(1024)
    std::vector<float> out_feats(static_cast<size_t>(out_frames) * static_cast<size_t>(n_layers) * kFeatDim, 0.0f);
    const double last_step = static_cast<double>(n_steps - 1);
    const double hop_sec   = static_cast<double>(hop_length_) / static_cast<double>(sample_rate_);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int f = 0; f < out_frames; ++f) {
        const double sec = static_cast<double>(f) * hop_sec;
        const double pos = std::clamp((sec * static_cast<double>(enc_sr_) - 0.5 * static_cast<double>(step_len - 1)) /
                                          static_cast<double>(step_len),
                                      0.0, last_step);
        const int    l_i = static_cast<int>(std::floor(pos));
        const int    r_i = std::min(l_i + 1, n_steps - 1);
        const float  w   = static_cast<float>(pos - static_cast<double>(l_i));
        const float  iw  = 1.0f - w;

        for (int lay = 0; lay < n_layers; ++lay) {
            const float* src_l = step_feats.data() + (static_cast<size_t>(lay) * static_cast<size_t>(n_steps) + static_cast<size_t>(l_i)) * kFeatDim;
            const float* src_r = step_feats.data() + (static_cast<size_t>(lay) * static_cast<size_t>(n_steps) + static_cast<size_t>(r_i)) * kFeatDim;
            float*       dst   = out_feats.data() + (static_cast<size_t>(f) * static_cast<size_t>(n_layers) + static_cast<size_t>(lay)) * kFeatDim;

            double sum = 0.0;
            for (int c = 0; c < kFeatDim; ++c) {
                const float v = iw * src_l[c] + w * src_r[c];
                dst[c] = v;
                sum += static_cast<double>(v);
            }
            const double mean = sum / static_cast<double>(kFeatDim);
            double var = 0.0;
            for (int c = 0; c < kFeatDim; ++c) {
                const double d = static_cast<double>(dst[c]) - mean;
                var += d * d;
            }
            const float inv_std = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(kFeatDim) + 1e-5));
            for (int c = 0; c < kFeatDim; ++c) {
                dst[c] = static_cast<float>((static_cast<double>(dst[c]) - mean) * static_cast<double>(inv_std));
            }
        }
    }
    return out_feats;
}

std::vector<std::vector<float>> StemFissionSeparator::compute_adapters(
    const std::vector<float>& features,
    int                       feat_frames,
    int                       submodel_idx,
    std::vector<int>&         out_adapter_frames) const {
    constexpr int kFeatDim = 1024;
    const int n_adapters   = static_cast<int>(strides_.size()) + 1;
    const int n_layers     = sep_feature_layers_;
    const bool use_direct  = engine_.is_vulkan();
    const std::string sp   = "s" + std::to_string(submodel_idx);

    std::vector<int> eff_strides;
    eff_strides.reserve(static_cast<size_t>(n_adapters));
    eff_strides.push_back(1);
    for (int s : strides_) eff_strides.push_back(s);

    out_adapter_frames.resize(static_cast<size_t>(n_adapters), 0);
    std::vector<std::vector<float>> results(static_cast<size_t>(n_adapters));

    for (int a = 0; a < n_adapters; ++a) {
        const int stride = eff_strides[static_cast<size_t>(a)];
        const int t_sub  = (feat_frames + stride - 1) / stride;
        out_adapter_frames[static_cast<size_t>(a)] = t_sub;

        const std::string ap = sp + ".ad." + std::to_string(a);
        const auto& aw       = adapter_host_weights_[static_cast<size_t>(submodel_idx)][static_cast<size_t>(a)];
        const auto& lw       = aw.lw; // [n_layers, 1024]
        const auto& lb       = aw.lb; // [1024]

        // Weighted sum over encoder layers on CPU (parallelized across frames, avoids uploading 108 MB raw features!)
        std::vector<float> summed(static_cast<size_t>(t_sub) * kFeatDim, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int ts = 0; ts < t_sub; ++ts) {
            const int f = ts * stride;
            float* dst  = summed.data() + static_cast<size_t>(ts) * kFeatDim;
            std::copy_n(lb.data(), kFeatDim, dst);
            for (int lay = 0; lay < n_layers; ++lay) {
                const float* src = features.data() + (static_cast<size_t>(f) * static_cast<size_t>(n_layers) + static_cast<size_t>(lay)) * kFeatDim;
                const float* w   = lw.data() + static_cast<size_t>(lay) * kFeatDim;
                for (int c = 0; c < kFeatDim; ++c) dst[c] += src[c] * w[c];
            }
        }

        // proj_in -> GELU -> proj_out -> depthwise Conv1d(k=3, pad=1) on GPU
        ggml_context* ctx = make_sf_graph_ctx(512);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 512, false);

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kFeatDim, t_sub);
        ggml_set_input(x_in);
        ggml_tensor* x = linear_op(ctx, x_in, weights_.tensor(ap + ".pi.w"), weights_.tensor(ap + ".pi.b"));
        x = ggml_gelu_erf(ctx, x);
        x = linear_op(ctx, x, weights_.tensor(ap + ".po.w"), weights_.tensor(ap + ".po.b")); // [sep_dim_, t_sub]

        // Transpose [sep_dim_, t_sub] -> [t_sub, 1, sep_dim_, 1] for depthwise Conv1d(k=3, pad=1)
        ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // [t_sub, sep_dim_]
        xt = ggml_reshape_4d(ctx, xt, t_sub, 1, sep_dim_, 1);
        ggml_tensor* yc = conv2d_dw_op(ctx, use_direct, weights_.tensor(ap + ".cw"), xt, 1, 1, 1, 0); // [t_sub, 1, sep_dim_, 1]
        yc = ggml_reshape_2d(ctx, yc, t_sub, sep_dim_);
        ggml_tensor* y  = ggml_cont(ctx, ggml_transpose(ctx, yc)); // [sep_dim_, t_sub]
        y = ggml_add(ctx, y, weights_.tensor(ap + ".cb"));
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission Adapter.");
        }
        ggml_backend_tensor_set(x_in, summed.data(), 0, summed.size() * sizeof(float));
        engine_.compute_allocated(gf);

        results[static_cast<size_t>(a)].resize(static_cast<size_t>(sep_dim_) * static_cast<size_t>(t_sub));
        ggml_backend_tensor_get(y, results[static_cast<size_t>(a)].data(), 0, results[static_cast<size_t>(a)].size() * sizeof(float));
        ggml_free(ctx);
    }
    return results;
}

void StemFissionSeparator::run_spectral_encoder_gpu(
    const std::vector<float>& spec_c_f_t,
    int                       in_channels,
    int                       n_frames,
    int                       submodel_idx,
    int                       pass_step,
    ggml_tensor*              ad0_gpu,
    ggml_tensor*              dst_raw_1d) const {
    const int n_freqs    = n_fft_ / 2 + 1; // 1025
    const int sdim       = sep_spectral_dim_;
    const int sheads     = sep_spectral_heads_;
    const int shead_dim  = sdim / sheads;
    const float att_scl  = 1.0f / std::sqrt(static_cast<float>(shead_dim));
    const bool use_dir   = engine_.is_vulkan();
    const bool f16kv     = engine_.is_vulkan();
    const std::string sp = "s" + std::to_string(submodel_idx);
    const std::string p  = sp + ".se";

    // Tile across frames with 2-frame halo -> bit-exact 3x3 conv_in + SpectralAttention + 3x3 conv_out!
    // Writes directly into GPU-resident F16 `dst_raw_1d` (with pass_emb + ad0_gpu fused on GPU) -> < 240 MB scratch!
    constexpr int kTileT = 64;
    constexpr int kHalo  = 2;

    for (int t0 = 0; t0 < n_frames; t0 += kTileT) {
        const int t1     = std::min(n_frames, t0 + kTileT);
        const int tin0   = std::max(0, t0 - kHalo);
        const int tin1   = std::min(n_frames, t1 + kHalo);
        const int tile_t = tin1 - tin0;

        // Pack tile input [n_freqs, tile_t, in_channels, 1] from spec_c_f_t [n_freqs, n_frames, in_channels]
        std::vector<float> tile_in(static_cast<size_t>(in_channels) * static_cast<size_t>(tile_t) * static_cast<size_t>(n_freqs), 0.0f);
        for (int c = 0; c < in_channels; ++c) {
            const float* src_c = spec_c_f_t.data() + static_cast<size_t>(c) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs) +
                                 static_cast<size_t>(tin0) * static_cast<size_t>(n_freqs);
            float* dst_c = tile_in.data() + static_cast<size_t>(c) * static_cast<size_t>(tile_t) * static_cast<size_t>(n_freqs);
            std::copy_n(src_c, static_cast<size_t>(tile_t) * static_cast<size_t>(n_freqs), dst_c);
        }

        ggml_context* ctx = make_sf_graph_ctx(2048);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 2048, false);

        ggml_tensor* x_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_freqs, tile_t, in_channels, 1);
        ggml_set_input(x_in);

        // 1. conv_in: [n_freqs, tile_t, in_channels, 1] -> [n_freqs, tile_t, sdim, 1]
        ggml_tensor* x = conv2d_op(ctx, use_dir, weights_.tensor(p + ".ci.w"), x_in, 1, 1, 1, 1);
        x = ggml_add(ctx, x, ggml_reshape_4d(ctx, weights_.tensor(p + ".ci.b"), 1, 1, sdim, 1));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)); // [sdim, freqs, tile_t]
        x = rms_norm_scaled(ctx, x, weights_.tensor(p + ".ni"), 1e-6f);

        // 2. SpectralAttention (Q = bands, K = 1025) — 2D F16 WMMA + zero-copy KV views!
        auto mm_act = [&](ggml_tensor* t, ggml_tensor* w) {
            return (f16kv && w->type == GGML_TYPE_F16) ? ggml_cast(ctx, t, GGML_TYPE_F16) : t;
        };
        ggml_tensor* x_2d  = ggml_reshape_2d(ctx, x, sdim, static_cast<int64_t>(n_freqs) * tile_t);
        ggml_tensor* nx_2d = rms_norm_scaled(ctx, x_2d, weights_.tensor(p + ".a.n"), 1e-6f);
        ggml_tensor* w_kv  = weights_.tensor(p + ".a.kv.w");
        ggml_tensor* kv    = ggml_mul_mat(ctx, w_kv, mm_act(nx_2d, w_kv)); // [2*sdim, n_freqs * tile_t]
        const size_t hd_b  = static_cast<size_t>(shead_dim) * sizeof(float);
        const size_t kv_rb = kv->nb[1];
        const size_t kv_bb = kv_rb * static_cast<size_t>(n_freqs);
        ggml_tensor* k_v   = ggml_view_4d(ctx, kv, shead_dim, sheads, n_freqs, tile_t, 2 * hd_b, kv_rb, kv_bb, 0);
        ggml_tensor* v_v   = ggml_view_4d(ctx, kv, shead_dim, sheads, n_freqs, tile_t, 2 * hd_b, kv_rb, kv_bb, hd_b);
        ggml_tensor* k_fa  = f16kv ? ggml_cast(ctx, ggml_permute(ctx, k_v, 0, 2, 1, 3), GGML_TYPE_F16)
                                   : ggml_cont(ctx, ggml_permute(ctx, k_v, 0, 2, 1, 3));
        ggml_tensor* v_fa  = f16kv ? ggml_cast(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3), GGML_TYPE_F16)
                                   : ggml_cont(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3));
        ggml_tensor* q_single = weights_.tensor(p + ".a.q");
        ggml_tensor* q_fa     = ggml_repeat_4d(ctx, q_single, shead_dim, sep_bands_, sheads, tile_t);
        ggml_tensor* mask_fa  = weights_.tensor(p + ".a.bias");
        if (mask_fa->type != GGML_TYPE_F16) mask_fa = ggml_cast(ctx, mask_fa, GGML_TYPE_F16);
        ggml_tensor* att      = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, mask_fa, att_scl, 0.0f, 0.0f);
        const int64_t bt_n    = static_cast<int64_t>(sep_bands_) * tile_t;
        ggml_tensor* att_2d   = ggml_reshape_2d(ctx, att, sdim, bt_n);
        ggml_tensor* w_ao     = weights_.tensor(p + ".a.o.w");
        ggml_tensor* xo_2d    = ggml_mul_mat(ctx, w_ao, mm_act(att_2d, w_ao));

        // SpectralAttention SwiGLU FFN: value, gate = chunk(2) -> value * silu(gate) (2D F16 WMMA Mode 1 + Mode 3!)
        ggml_tensor* fnx_2d = rms_norm_scaled(ctx, xo_2d, weights_.tensor(p + ".a.fn"), 1e-6f);
        ggml_tensor* w_fi   = weights_.tensor(p + ".a.fi.w");
        ggml_tensor* vg     = linear_op(ctx, mm_act(fnx_2d, w_fi), w_fi, weights_.tensor(p + ".a.fi.b"));
        const int64_t h2    = static_cast<int64_t>(2 * sdim);
        ggml_tensor* val    = ggml_cont(ctx, ggml_view_2d(ctx, vg, h2, bt_n, vg->nb[1], 0));
        ggml_tensor* gate   = ggml_cont(ctx, ggml_view_2d(ctx, vg, h2, bt_n, vg->nb[1], static_cast<size_t>(h2) * sizeof(float)));
        ggml_tensor* swi    = ggml_mul(ctx, val, ggml_silu(ctx, gate));
        ggml_tensor* w_fo   = weights_.tensor(p + ".a.fo.w");
        xo_2d = ggml_add(ctx, linear_op(ctx, mm_act(swi, w_fo), w_fo, weights_.tensor(p + ".a.fo.b")), xo_2d);
        x     = ggml_reshape_3d(ctx, xo_2d, sdim, sep_bands_, tile_t);

        // 3. conv_out: [sdim, bands, tile_t] -> [bands, tile_t, sdim, 1] -> [sep_dim_, bands, tile_t]
        ggml_tensor* xc = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        xc = ggml_reshape_4d(ctx, xc, sep_bands_, tile_t, sdim, 1);
        ggml_tensor* y  = conv2d_op(ctx, use_dir, weights_.tensor(p + ".co.w"), xc, 1, 1, 1, 1);
        y = ggml_add(ctx, y, ggml_reshape_4d(ctx, weights_.tensor(p + ".co.b"), 1, 1, sep_dim_, 1));
        y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)); // [sep_dim_, sep_bands_, tile_t]
        y = rms_norm_scaled(ctx, y, weights_.tensor(p + ".no"), 1e-6f);

        // Slice exact interior [t0..t1), fuse pass_emb + ad0_gpu, and copy straight into GPU-resident `dst_raw_1d`!
        const int copy_off = t0 - tin0;
        const int copy_cnt = t1 - t0;
        ggml_tensor* y_int = ggml_view_3d(ctx, y, sep_dim_, sep_bands_, copy_cnt, y->nb[1], y->nb[2],
                                          static_cast<size_t>(copy_off) * y->nb[2]);
        if (refinement_passes_ > 0) {
            const int pidx    = std::clamp(pass_step, 0, refinement_passes_ - 1);
            ggml_tensor* pemb = weights_.tensor(sp + ".pass_emb"); // [D, passes]
            ggml_tensor* pe   = ggml_view_1d(ctx, pemb, sep_dim_, static_cast<size_t>(pidx) * pemb->nb[1]);
            y_int             = ggml_add(ctx, y_int, pe);
        }
        if (ad0_gpu) {
            ggml_tensor* ad_sl = ggml_view_3d(ctx, ad0_gpu, sep_dim_, 1, copy_cnt, ad0_gpu->nb[1], ad0_gpu->nb[2],
                                              static_cast<size_t>(t0) * ad0_gpu->nb[2]);
            y_int              = ggml_add(ctx, y_int, ad_sl);
        }
        ggml_tensor* dst_sl = view_3d_f16(ctx, dst_raw_1d, sep_dim_, sep_bands_, copy_cnt, t0);
        ggml_tensor* out    = ggml_cpy(ctx, y_int, dst_sl);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission SpectralEncoder.");
        }
        ggml_backend_tensor_set(x_in, tile_in.data(), 0, tile_in.size() * sizeof(float));
        engine_.compute_allocated(gf);
        ggml_free(ctx);
    }
}

std::vector<float> StemFissionSeparator::run_spectral_decoder_gpu(
    ggml_tensor* src_raw_1d,
    int          n_frames,
    int          out_channels,
    int          submodel_idx) const {
    const int n_freqs   = n_fft_ / 2 + 1; // 1025
    const int sdim      = sep_spectral_dim_;
    const int sheads    = sep_spectral_heads_;
    const int shead_dim = sdim / sheads;
    const float att_scl = 1.0f / std::sqrt(static_cast<float>(shead_dim));
    const bool use_dir  = engine_.is_vulkan();
    const bool f16kv    = engine_.is_vulkan();
    const std::string p = "s" + std::to_string(submodel_idx) + ".sd";

    // Output layout: [n_freqs, n_frames, out_channels]
    std::vector<float> out_all(static_cast<size_t>(out_channels) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs), 0.0f);

    constexpr int kTileT = 64; // < 240 MB scratch -> stays 100% inside local VRAM!
    constexpr int kHalo  = 2;

    for (int t0 = 0; t0 < n_frames; t0 += kTileT) {
        const int t1     = std::min(n_frames, t0 + kTileT);
        const int tin0   = std::max(0, t0 - kHalo);
        const int tin1   = std::min(n_frames, t1 + kHalo);
        const int tile_t = tin1 - tin0;

        ggml_context* ctx = make_sf_graph_ctx(2048);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 2048, false);

        // Zero-copy GPU view into resident F16 trunk output [sep_dim_, sep_bands_, tile_t] -> cast to F32!
        ggml_tensor* x_in = ggml_cast(ctx, view_3d_f16(ctx, src_raw_1d, sep_dim_, sep_bands_, tile_t, tin0), GGML_TYPE_F32);

        // 1. conv_in: [sep_dim_, bands, tile_t] -> [bands, tile_t, sep_dim_, 1] -> [sdim, bands, tile_t]
        ggml_tensor* xc = ggml_cont(ctx, ggml_permute(ctx, x_in, 2, 0, 1, 3));
        xc = ggml_reshape_4d(ctx, xc, sep_bands_, tile_t, sep_dim_, 1);
        ggml_tensor* x  = conv2d_op(ctx, use_dir, weights_.tensor(p + ".ci.w"), xc, 1, 1, 1, 1);
        x = ggml_add(ctx, x, ggml_reshape_4d(ctx, weights_.tensor(p + ".ci.b"), 1, 1, sdim, 1));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));

        // 2. SpectralAttention (Q = 1025, K = sep_bands_) — 2D F16 WMMA + zero-copy KV views!
        auto mm_act = [&](ggml_tensor* t, ggml_tensor* w) {
            return (f16kv && w->type == GGML_TYPE_F16) ? ggml_cast(ctx, t, GGML_TYPE_F16) : t;
        };
        ggml_tensor* x_2d  = ggml_reshape_2d(ctx, x, sdim, static_cast<int64_t>(sep_bands_) * tile_t);
        ggml_tensor* nx_2d = rms_norm_scaled(ctx, x_2d, weights_.tensor(p + ".a.n"), 1e-6f);
        ggml_tensor* w_kv  = weights_.tensor(p + ".a.kv.w");
        ggml_tensor* kv    = ggml_mul_mat(ctx, w_kv, mm_act(nx_2d, w_kv));
        const size_t hd_b  = static_cast<size_t>(shead_dim) * sizeof(float);
        const size_t kv_rb = kv->nb[1];
        const size_t kv_bb = kv_rb * static_cast<size_t>(sep_bands_);
        ggml_tensor* k_v   = ggml_view_4d(ctx, kv, shead_dim, sheads, sep_bands_, tile_t, 2 * hd_b, kv_rb, kv_bb, 0);
        ggml_tensor* v_v   = ggml_view_4d(ctx, kv, shead_dim, sheads, sep_bands_, tile_t, 2 * hd_b, kv_rb, kv_bb, hd_b);
        ggml_tensor* k_fa  = f16kv ? ggml_cast(ctx, ggml_permute(ctx, k_v, 0, 2, 1, 3), GGML_TYPE_F16)
                                   : ggml_cont(ctx, ggml_permute(ctx, k_v, 0, 2, 1, 3));
        ggml_tensor* v_fa  = f16kv ? ggml_cast(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3), GGML_TYPE_F16)
                                   : ggml_cont(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3));
        ggml_tensor* q_single = weights_.tensor(p + ".a.q");
        ggml_tensor* q_fa     = ggml_repeat_4d(ctx, q_single, shead_dim, n_freqs, sheads, tile_t);
        ggml_tensor* mask_fa  = weights_.tensor(p + ".a.bias");
        if (mask_fa->type != GGML_TYPE_F16) mask_fa = ggml_cast(ctx, mask_fa, GGML_TYPE_F16);
        ggml_tensor* att      = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, mask_fa, att_scl, 0.0f, 0.0f);
        const int64_t ft_n    = static_cast<int64_t>(n_freqs) * tile_t;
        ggml_tensor* att_2d   = ggml_reshape_2d(ctx, att, sdim, ft_n);
        ggml_tensor* w_ao     = weights_.tensor(p + ".a.o.w");
        ggml_tensor* xo_2d    = ggml_mul_mat(ctx, w_ao, mm_act(att_2d, w_ao));

        // SwiGLU FFN: value, gate = chunk(2) -> value * silu(gate) (2D F16 WMMA Mode 1 + Mode 3!)
        ggml_tensor* fnx_2d = rms_norm_scaled(ctx, xo_2d, weights_.tensor(p + ".a.fn"), 1e-6f);
        ggml_tensor* w_fi   = weights_.tensor(p + ".a.fi.w");
        ggml_tensor* vg     = linear_op(ctx, mm_act(fnx_2d, w_fi), w_fi, weights_.tensor(p + ".a.fi.b"));
        const int64_t h2    = static_cast<int64_t>(2 * sdim);
        ggml_tensor* val    = ggml_cont(ctx, ggml_view_2d(ctx, vg, h2, ft_n, vg->nb[1], 0));
        ggml_tensor* gate   = ggml_cont(ctx, ggml_view_2d(ctx, vg, h2, ft_n, vg->nb[1], static_cast<size_t>(h2) * sizeof(float)));
        ggml_tensor* swi    = ggml_mul(ctx, val, ggml_silu(ctx, gate));
        ggml_tensor* w_fo   = weights_.tensor(p + ".a.fo.w");
        xo_2d = ggml_add(ctx, linear_op(ctx, mm_act(swi, w_fo), w_fo, weights_.tensor(p + ".a.fo.b")), xo_2d);
        x     = ggml_reshape_3d(ctx, xo_2d, sdim, n_freqs, tile_t);

        // 3. conv_out: [sdim, n_freqs, tile_t] -> [n_freqs, tile_t, sdim, 1] -> [n_freqs, tile_t, out_channels, 1]
        ggml_tensor* yc = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        yc = ggml_reshape_4d(ctx, yc, n_freqs, tile_t, sdim, 1);
        ggml_tensor* y  = conv2d_op(ctx, use_dir, weights_.tensor(p + ".co.w"), yc, 1, 1, 1, 1);
        y = ggml_add(ctx, y, ggml_reshape_4d(ctx, weights_.tensor(p + ".co.b"), 1, 1, out_channels, 1));

        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission SpectralDecoder.");
        }
        engine_.compute_allocated(gf);

        std::vector<float> tile_out(static_cast<size_t>(out_channels) * static_cast<size_t>(tile_t) * static_cast<size_t>(n_freqs));
        ggml_backend_tensor_get(y, tile_out.data(), 0, tile_out.size() * sizeof(float));
        ggml_free(ctx);

        const int copy_off = t0 - tin0;
        const int copy_cnt = t1 - t0;
        for (int c = 0; c < out_channels; ++c) {
            const float* src_c = tile_out.data() + (static_cast<size_t>(c) * static_cast<size_t>(tile_t) + static_cast<size_t>(copy_off)) * static_cast<size_t>(n_freqs);
            float*       dst_c = out_all.data()  + (static_cast<size_t>(c) * static_cast<size_t>(n_frames) + static_cast<size_t>(t0)) * static_cast<size_t>(n_freqs);
            std::copy_n(src_c, static_cast<size_t>(copy_cnt) * static_cast<size_t>(n_freqs), dst_c);
        }
    }
    return out_all;
}

void StemFissionSeparator::run_axial_trunk_gpu(
    ggml_tensor*&                    buf_a_1d,
    ggml_tensor*&                    buf_b_1d,
    int                              n_frames,
    const std::vector<ggml_tensor*>& adapter_gpu,
    ggml_tensor*                     pos_gpu,
    int                              submodel_idx) const {
    const int D          = sep_dim_;
    const int B          = sep_bands_;
    const int H          = sep_heads_;
    constexpr int kHd    = 64;
    const int inner_dim  = H * kHd;
    const float att_scl  = 1.0f / std::sqrt(static_cast<float>(kHd));
    const bool use_dir   = engine_.is_vulkan();
    const bool f16kv     = engine_.is_vulkan();
    const std::string sp = "s" + std::to_string(submodel_idx);

    // Helper: 100% GPU F16 permute [D, dim1, dim2] -> [D, dim2, dim1] (~2.8 ms vs 85 ms CPU + 260 ms PCIe!)
    auto gpu_transpose_12 = [&](ggml_tensor* src_1d, ggml_tensor* dst_1d, int dim1, int dim2) {
        ggml_context* ctx = make_sf_graph_ctx(64);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor* src  = view_3d_f16(ctx, src_1d, D, dim1, dim2);
        ggml_tensor* dst  = view_3d_f16(ctx, dst_1d, D, dim2, dim1);
        ggml_tensor* perm = ggml_permute(ctx, src, 0, 2, 1, 3);
        ggml_tensor* out  = ggml_cpy(ctx, perm, dst);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission GPU transpose.");
        }
        engine_.compute_allocated(gf);
        ggml_free(ctx);
    };

    // Helper: 100% GPU-resident TransformerBlock reading F16 `src_1d` -> F16 `dst_1d`
    // Uses 2D F16 WMMA fused epilogues (Mode 1/2/3), zero-copy Q/K/V views, and fused ROPE_PERMUTE_CPY!
    auto run_tf_block_gpu = [&](ggml_tensor* src_1d, ggml_tensor* dst_1d, int L, int N_batch,
                                const std::string& pfx, bool has_conv, bool has_bias,
                                ggml_tensor* ad_res_gpu) {
        // F16 FFN + zero-copy Q/K/V halves peak scratch -> 20M elems/slice cuts slices from 3 -> 2 while staying < 250 MB!
        const int max_b_slice = std::max(1, std::min(N_batch, (20 * 1024 * 1024) / std::max(1, L * D)));

        for (int b0 = 0; b0 < N_batch; b0 += max_b_slice) {
            const int bs     = std::min(max_b_slice, N_batch - b0);
            const int64_t N2 = static_cast<int64_t>(L) * bs;

            ggml_context* ctx = make_sf_graph_ctx(1024);
            ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 1024, false);

            auto mm_act = [&](ggml_tensor* t, ggml_tensor* w) {
                return (f16kv && w->type == GGML_TYPE_F16) ? ggml_cast(ctx, t, GGML_TYPE_F16) : t;
            };

            ggml_tensor* x_in = ggml_cast(ctx, view_3d_f16(ctx, src_1d, D, L, bs, b0), GGML_TYPE_F32);
            ggml_tensor* x_2d = ggml_reshape_2d(ctx, x_in, D, N2);
            ggml_tensor* pos  = ggml_view_1d(ctx, pos_gpu, L, 0);

            // 1. Attention (2D F16 WMMA + zero-copy Q/K/V views + fused ROPE_PERMUTE_CPY!)
            ggml_tensor* nx_2d  = rms_norm_scaled(ctx, x_2d, weights_.tensor(pfx + ".an"), 1e-12f);
            ggml_tensor* w_qkv  = weights_.tensor(pfx + ".qkv.w");
            ggml_tensor* nx_mm  = mm_act(nx_2d, w_qkv);
            ggml_tensor* qkv_2d = ggml_mul_mat(ctx, w_qkv, nx_mm); // [3*inner, L*bs]
            const size_t hd_b   = static_cast<size_t>(kHd) * sizeof(float);
            const size_t ib     = static_cast<size_t>(inner_dim) * sizeof(float);
            const size_t rb     = qkv_2d->nb[1];
            const size_t bb     = rb * static_cast<size_t>(L);
            ggml_tensor* q_v    = ggml_view_4d(ctx, qkv_2d, kHd, H, L, bs, hd_b, rb, bb, 0);
            ggml_tensor* k_v    = ggml_view_4d(ctx, qkv_2d, kHd, H, L, bs, hd_b, rb, bb, ib);
            ggml_tensor* v_v    = ggml_view_4d(ctx, qkv_2d, kHd, H, L, bs, hd_b, rb, bb, 2 * ib);

            ggml_tensor* q_r = ggml_rope_ext(ctx, q_v, pos, nullptr, kHd, /*mode=*/0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k_r = ggml_rope_ext(ctx, k_v, pos, nullptr, kHd, /*mode=*/0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* q_fa = f16kv ? ggml_permute(ctx, q_r, 0, 2, 1, 3)
                                      : ggml_cont(ctx, ggml_permute(ctx, q_r, 0, 2, 1, 3));
            ggml_tensor* k_fa = f16kv ? ggml_cpy(ctx, ggml_permute(ctx, k_r, 0, 2, 1, 3),
                                                 ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kHd, L, H, bs))
                                      : ggml_cont(ctx, ggml_permute(ctx, k_r, 0, 2, 1, 3));
            ggml_tensor* v_fa = f16kv ? ggml_cast(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3), GGML_TYPE_F16)
                                      : ggml_cont(ctx, ggml_permute(ctx, v_v, 0, 2, 1, 3));

            ggml_tensor* mask = has_bias ? weights_.tensor(pfx + ".ab") : nullptr;
            if (mask && mask->type != GGML_TYPE_F16) mask = ggml_cast(ctx, mask, GGML_TYPE_F16);
            ggml_tensor* att  = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, mask, att_scl, 0.0f, 0.0f); // [64, H, L, bs]

            if (value_gain_) {
                att = ggml_add(ctx, att, ggml_mul(ctx, v_v, weights_.tensor(pfx + ".vg")));
            }
            ggml_tensor* w_g   = weights_.tensor(pfx + ".g.w");
            ggml_tensor* gates = ggml_sigmoid(ctx, linear_op(ctx, (w_g->type == w_qkv->type) ? nx_mm : mm_act(nx_2d, w_g),
                                                             w_g, weights_.tensor(pfx + ".g.b"))); // [H, L*bs] -> Mode 1!
            att = ggml_mul(ctx, att, ggml_reshape_4d(ctx, gates, 1, H, L, bs));
            ggml_tensor* att_2d = ggml_reshape_2d(ctx, att, inner_dim, N2);
            ggml_tensor* w_ao   = weights_.tensor(pfx + ".ao.w");
            ggml_tensor* cur_2d = ggml_add(ctx, x_2d, ggml_mul_mat(ctx, w_ao, mm_act(att_2d, w_ao)));

            // 2. Optional GatedConv (v1-Small time blocks, kernel=9) — 2D F16 WMMA Mode 1 + Mode 3!
            if (has_conv) {
                ggml_tensor* cnx_2d = rms_norm_scaled(ctx, cur_2d, weights_.tensor(pfx + ".c.ni"), 1e-12f);
                ggml_tensor* w_cpi  = weights_.tensor(pfx + ".c.pi.w");
                ggml_tensor* ab_2d  = linear_op(ctx, mm_act(cnx_2d, w_cpi), w_cpi, weights_.tensor(pfx + ".c.pi.b"));
                const size_t db     = static_cast<size_t>(D) * sizeof(float);
                ggml_tensor* ca     = ggml_cont(ctx, ggml_view_2d(ctx, ab_2d, D, N2, ab_2d->nb[1], 0));
                ggml_tensor* cb     = ggml_cont(ctx, ggml_view_2d(ctx, ab_2d, D, N2, ab_2d->nb[1], db));
                ggml_tensor* g      = ggml_reshape_3d(ctx, ggml_mul(ctx, ca, ggml_sigmoid(ctx, cb)), D, L, bs);
                ggml_tensor* gt     = ggml_cont(ctx, ggml_permute(ctx, g, 1, 0, 2, 3));
                gt = ggml_reshape_4d(ctx, gt, L, 1, D, bs);
                ggml_tensor* cy     = conv2d_dw_op(ctx, use_dir, weights_.tensor(pfx + ".c.w"), gt, 1, 1, conv_kernel_ / 2, 0);
                cy = ggml_reshape_3d(ctx, cy, L, D, bs);
                cy = ggml_cont(ctx, ggml_permute(ctx, cy, 1, 0, 2, 3));
                ggml_tensor* cy_2d  = ggml_reshape_2d(ctx, cy, D, N2);
                cy_2d = ggml_add(ctx, cy_2d, weights_.tensor(pfx + ".c.b"));
                cy_2d = ggml_silu(ctx, rms_norm_scaled(ctx, cy_2d, weights_.tensor(pfx + ".c.no"), 1e-12f));
                ggml_tensor* w_cpo  = weights_.tensor(pfx + ".c.po.w");
                cur_2d = ggml_add(ctx, linear_op(ctx, mm_act(cy_2d, w_cpo), w_cpo, weights_.tensor(pfx + ".c.po.b")), cur_2d);
            }

            // 3. FeedForward (Mode 2 MUL_MAT_BIAS_GELU_F16 + Mode 3 MUL_MAT_BIAS_RES!) + Output RMSNorm + Adapter
            ggml_tensor* ffx_2d = rms_norm_scaled(ctx, cur_2d, weights_.tensor(pfx + ".fn"), 1e-12f);
            ggml_tensor* w_fi   = weights_.tensor(pfx + ".fi.w");
            ggml_tensor* w_fo   = weights_.tensor(pfx + ".fo.w");
            ggml_tensor* h      = ggml_gelu_erf(ctx, linear_op(ctx, mm_act(ffx_2d, w_fi), w_fi, weights_.tensor(pfx + ".fi.b")));
            if (f16kv && w_fo->type == GGML_TYPE_F16) {
                h = ggml_cast(ctx, h, GGML_TYPE_F16);
            }
            cur_2d = ggml_add(ctx, linear_op(ctx, h, w_fo, weights_.tensor(pfx + ".fo.b")), cur_2d);
            cur_2d = rms_norm_scaled(ctx, cur_2d, weights_.tensor(pfx + ".on"), 1e-12f);
            ggml_tensor* cur = ggml_reshape_3d(ctx, cur_2d, D, L, bs);

            if (ad_res_gpu) {
                ggml_tensor* ad_sl = ggml_view_3d(ctx, ad_res_gpu, D, 1, bs, ad_res_gpu->nb[1], ad_res_gpu->nb[2],
                                                  static_cast<size_t>(b0) * ad_res_gpu->nb[2]);
                cur = ggml_add(ctx, cur, ad_sl);
            }

            ggml_tensor* dst_sl = view_3d_f16(ctx, dst_1d, D, L, bs, b0);
            ggml_tensor* out    = ggml_cpy(ctx, cur, dst_sl);
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);

            if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
                ggml_free(ctx);
                throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission AxialBlock.");
            }
            engine_.compute_allocated(gf);
            ggml_free(ctx);
        }
    };

    // Helper: 100% GPU Downsample [D, B, cur_T] (F16 buf_a_1d) -> [D, B, out_T] (F16 buf_a_1d), reusing cached skip_t!
    auto run_downsample_gpu = [&](int cur_T, int dn_idx, int& out_T, ggml_tensor* skip_t) {
        const std::string dp = sp + ".dn." + std::to_string(dn_idx);
        out_T = (cur_T + 1) / 2;

        {
            ggml_context* ctx = make_sf_graph_ctx(128);
            ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 128, false);
            ggml_tensor* src  = view_3d_f16(ctx, buf_a_1d, D, B, cur_T);
            ggml_tensor* c_sk = ggml_cpy(ctx, src, skip_t);
            ggml_tensor* c_tr = ggml_cpy(ctx, ggml_permute(ctx, src, 0, 2, 1, 3), view_3d_f16(ctx, buf_b_1d, D, cur_T, B));
            ggml_set_output(c_sk);
            ggml_set_output(c_tr);
            ggml_build_forward_expand(gf, c_sk);
            ggml_build_forward_expand(gf, c_tr);
            if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
                ggml_free(ctx);
                throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission Downsample save.");
            }
            engine_.compute_allocated(gf);
            ggml_free(ctx);
        }

        ggml_context* ctx = make_sf_graph_ctx(512);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 512, false);
        ggml_tensor* x_in = ggml_cast(ctx, view_3d_f16(ctx, buf_b_1d, D, cur_T, B), GGML_TYPE_F32);
        ggml_tensor* xt   = ggml_cont(ctx, ggml_permute(ctx, x_in, 1, 0, 2, 3)); // [cur_T, D, B]
        xt = ggml_reshape_4d(ctx, xt, cur_T, 1, D, B);
        ggml_tensor* cy = conv2d_dw_op(ctx, use_dir, weights_.tensor(dp + ".cw"), xt, 2, 1, 2, 0);
        cy = ggml_reshape_3d(ctx, cy, out_T, D, B);
        cy = ggml_cont(ctx, ggml_permute(ctx, cy, 1, 0, 2, 3)); // [D, out_T, B]
        ggml_tensor* cy_2d = ggml_reshape_2d(ctx, cy, D, static_cast<int64_t>(out_T) * B);
        cy_2d = ggml_add(ctx, cy_2d, weights_.tensor(dp + ".cb"));
        ggml_tensor* w_dp = weights_.tensor(dp + ".pw");
        if (f16kv && w_dp->type == GGML_TYPE_F16) cy_2d = ggml_cast(ctx, cy_2d, GGML_TYPE_F16);
        cy_2d = linear_op(ctx, cy_2d, w_dp, weights_.tensor(dp + ".pb"));
        cy_2d = ggml_silu(ctx, rms_norm_scaled(ctx, cy_2d, weights_.tensor(dp + ".n"), 1e-12f));
        cy    = ggml_reshape_3d(ctx, cy_2d, D, out_T, B);
        ggml_tensor* out = ggml_cpy(ctx, ggml_permute(ctx, cy, 0, 2, 1, 3), view_3d_f16(ctx, buf_a_1d, D, B, out_T));
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission Downsample.");
        }
        engine_.compute_allocated(gf);
        ggml_free(ctx);
    };

    // Helper: 100% GPU bit-exact 2x linear Upsample writing to buf_b_1d, then zero-cost pointer swap(buf_a, buf_b)!
    auto run_upsample_gpu = [&](int cur_T, ggml_tensor* skip_t, int skip_T, int up_idx) {
        const std::string up = sp + ".up." + std::to_string(up_idx);
        ggml_context* ctx = make_sf_graph_ctx(512);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, 512, false);

        ggml_tensor* cur = ggml_cast(ctx, view_3d_f16(ctx, buf_a_1d, D, B, cur_T), GGML_TYPE_F32);
        ggml_tensor* cur_next = nullptr;
        if (cur_T > 1) {
            ggml_tensor* tail = ggml_view_3d(ctx, cur, D, B, cur_T - 1, cur->nb[1], cur->nb[2], cur->nb[2]);
            ggml_tensor* last = ggml_view_3d(ctx, cur, D, B, 1, cur->nb[1], cur->nb[2], static_cast<size_t>(cur_T - 1) * cur->nb[2]);
            cur_next = ggml_concat(ctx, tail, last, 2);
        } else {
            cur_next = cur;
        }
        ggml_tensor* mid   = ggml_scale(ctx, ggml_add(ctx, cur, cur_next), 0.5f);
        const int64_t db   = static_cast<int64_t>(D) * static_cast<int64_t>(B);
        ggml_tensor* r_cur = ggml_reshape_3d(ctx, cur, db, 1, cur_T);
        ggml_tensor* r_mid = ggml_reshape_3d(ctx, mid, db, 1, cur_T);
        ggml_tensor* cat   = ggml_concat(ctx, r_cur, r_mid, 1);
        ggml_tensor* flat  = ggml_reshape_3d(ctx, cat, D, B, 2 * cur_T);
        ggml_tensor* up_x  = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, flat, D, B, skip_T, flat->nb[1], flat->nb[2], 0)),
                                             D, static_cast<int64_t>(B) * skip_T);
        ggml_tensor* w_up  = weights_.tensor(up + ".pw");
        ggml_tensor* sk_2d = ggml_reshape_2d(ctx, (f16kv && w_up->type == GGML_TYPE_F16)
                                                      ? skip_t
                                                      : ggml_cast(ctx, skip_t, GGML_TYPE_F32),
                                             D, static_cast<int64_t>(B) * skip_T);
        ggml_tensor* y_2d  = ggml_add(ctx, linear_op(ctx, sk_2d, w_up, weights_.tensor(up + ".pb")), up_x); // Mode 3!
        ggml_tensor* y     = ggml_reshape_3d(ctx, y_2d, D, B, skip_T);
        ggml_tensor* out_b = ggml_cpy(ctx, y, view_3d_f16(ctx, buf_b_1d, D, B, skip_T));
        ggml_set_output(out_b);
        ggml_build_forward_expand(gf, out_b);
        if (!ggml_gallocr_alloc_graph(work_allocr_, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("ggml_gallocr_alloc_graph failed for StemFission Upsample.");
        }
        engine_.compute_allocated(gf);
        ggml_free(ctx);

        // Zero-cost ping-pong swap replaces an entire GPU-to-GPU F16 copy graph!
        std::swap(buf_a_1d, buf_b_1d);
    };

    // Run 8 Axial Layers 100% resident in VRAM reusing cached skip buffers (ZERO per-chunk vkAllocateMemory!)
    std::vector<std::pair<ggml_tensor*, int>> skips;
    int cur_stride = 1;
    int cur_T      = n_frames;
    int skip_cursor = 0;

    for (size_t l = 0; l < strides_.size(); ++l) {
        const int next_stride = strides_[l];
        if (next_stride > cur_stride) {
            const int dn_idx = static_cast<int>(skips.size());
            ggml_tensor* sk_t = gpu_cache_->skip_bufs[static_cast<size_t>(skip_cursor++)].t;
            int new_T = cur_T;
            run_downsample_gpu(cur_T, dn_idx, new_T, sk_t);
            skips.push_back({sk_t, cur_T});
            cur_T = new_T;
        } else if (next_stride < cur_stride) {
            auto [sk_t, skip_T] = skips.back();
            skips.pop_back();
            const int up_idx = static_cast<int>(skips.size());
            run_upsample_gpu(cur_T, sk_t, skip_T, up_idx);
            cur_T = skip_T;
        }
        cur_stride = next_stride;

        const std::string lp = sp + ".l." + std::to_string(l);
        gpu_transpose_12(buf_a_1d, buf_b_1d, B, cur_T);
        run_tf_block_gpu(buf_b_1d, buf_a_1d, cur_T, B, lp + ".t", conv_kernel_ > 0, false, nullptr);
        gpu_transpose_12(buf_a_1d, buf_b_1d, cur_T, B);
        run_tf_block_gpu(buf_b_1d, buf_a_1d, B, cur_T, lp + ".b", false, band_bias_, adapter_gpu[l + 1]);
    }
}

std::vector<StereoBuffer> StemFissionSeparator::run_separator_submodel(
    const float*              in_left,
    const float*              in_right,
    int                       n_samples,
    const std::vector<float>& features,
    int                       feat_frames,
    int                       submodel_idx,
    int                       passes) const {
    const bool iterative = (refinement_passes_ > 0);
    const int  n_outputs = iterative ? (sep_stems_ + 1) : sep_stems_;
    const int  n_inputs  = iterative ? n_outputs : 1;
    const int  in_ch     = 2 * 2 * n_inputs;             // 4 (Small/Dereverb) or 8 (Large)
    const int  out_ch    = in_ch * n_outputs;            // 16 (Small/Large) or 4 (Dereverb)
    const int  n_freqs   = n_fft_ / 2 + 1;               // 1025
    const int  n_passes  = iterative ? std::max(1, passes) : 1;
    const int  n_frames_expected = n_samples / hop_length_ + 1; // center=True STFT frames (801 for 352800)

    // 1. Precompute all 9 Adapter residuals ONCE & upload zero-padded to exact layer frame lengths on GPU!
    std::vector<int> adapter_frames;
    const auto adapter_res = compute_adapters(features, feat_frames, submodel_idx, adapter_frames);

    // Compute exact frame length `layer_T[a]` at each adapter injection point (matches Downsample/Upsample exactly)
    std::vector<int> layer_T(strides_.size() + 1, n_frames_expected);
    {
        std::vector<int> skip_Ts;
        int cur_s = 1, cur_t = n_frames_expected;
        for (size_t l = 0; l < strides_.size(); ++l) {
            const int ns = strides_[l];
            if (ns > cur_s) {
                skip_Ts.push_back(cur_t);
                cur_t = (cur_t + 1) / 2;
            } else if (ns < cur_s) {
                cur_t = skip_Ts.back();
                skip_Ts.pop_back();
            }
            cur_s = ns;
            layer_T[l + 1] = cur_t;
        }
    }

    std::vector<int> ad_alloc_T(layer_T.size());
    for (size_t a = 0; a < layer_T.size(); ++a) {
        ad_alloc_T[a] = std::max(layer_T[a], adapter_frames[a]);
    }
    ensure_gpu_work_cache(n_frames_expected, ad_alloc_T);

    std::vector<ggml_tensor*> ad_ptrs;
    ad_ptrs.reserve(layer_T.size());
    std::vector<float> padded_ad;
    for (size_t a = 0; a < layer_T.size(); ++a) {
        const int lt = ad_alloc_T[a];
        padded_ad.assign(static_cast<size_t>(sep_dim_) * static_cast<size_t>(lt), 0.0f);
        const int copy_t = std::min(lt, adapter_frames[a]);
        std::copy_n(adapter_res[a].data(), static_cast<size_t>(sep_dim_) * static_cast<size_t>(copy_t), padded_ad.data());
        ggml_tensor* abt = gpu_cache_->ad_bufs[a].t;
        ggml_backend_tensor_set(abt, padded_ad.data(), 0, padded_ad.size() * sizeof(float));
        ad_ptrs.push_back(abt);
    }

    ggml_tensor* trunk_a_t = gpu_cache_->trunk_a.t;
    ggml_tensor* trunk_b_t = gpu_cache_->trunk_b.t;
    ggml_tensor* pos_t     = gpu_cache_->pos_buf.t;

    // Initialize current estimates: [n_inputs] stereo buffers
    std::vector<StereoBuffer> cur_est(static_cast<size_t>(n_inputs));
    for (int i = 0; i < n_inputs; ++i) {
        cur_est[static_cast<size_t>(i)].sample_rate = sample_rate_;
        cur_est[static_cast<size_t>(i)].left.resize(static_cast<size_t>(n_samples));
        cur_est[static_cast<size_t>(i)].right.resize(static_cast<size_t>(n_samples));
        const float sc = iterative ? (1.0f / static_cast<float>(n_outputs)) : 1.0f;
        for (int n = 0; n < n_samples; ++n) {
            cur_est[static_cast<size_t>(i)].left[static_cast<size_t>(n)]  = in_left[n] * sc;
            cur_est[static_cast<size_t>(i)].right[static_cast<size_t>(n)] = in_right[n] * sc;
        }
    }

    for (int step = 0; step < n_passes; ++step) {
        // 2a. Parallel STFT of each input source -> pack [n_freqs, n_frames, in_ch]
        std::vector<ComplexSpectrum> specs(static_cast<size_t>(n_inputs * 2));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int idx = 0; idx < n_inputs * 2; ++idx) {
            const int inp = idx / 2;
            const int ch  = idx % 2;
            const auto& vec = (ch == 0) ? cur_est[static_cast<size_t>(inp)].left : cur_est[static_cast<size_t>(inp)].right;
            specs[static_cast<size_t>(idx)] = stft_1d(vec, n_fft_, hop_length_, hann_2048_, false, true);
        }
        const int n_frames = specs[0].n_frames;

        std::vector<float> spec_in(static_cast<size_t>(in_ch) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs), 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int idx = 0; idx < n_inputs * 2; ++idx) {
            const auto& sp = specs[static_cast<size_t>(idx)];
            const int c_re = idx * 2 + 0;
            const int c_im = idx * 2 + 1;
            float* dst_re  = spec_in.data() + static_cast<size_t>(c_re) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs);
            float* dst_im  = spec_in.data() + static_cast<size_t>(c_im) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs);
            for (int f = 0; f < n_freqs; ++f) {
                const float* s_re = sp.real.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                const float* s_im = sp.imag.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                for (int t = 0; t < n_frames; ++t) {
                    dst_re[static_cast<size_t>(t) * static_cast<size_t>(n_freqs) + static_cast<size_t>(f)] = s_re[t];
                    dst_im[static_cast<size_t>(t) * static_cast<size_t>(n_freqs) + static_cast<size_t>(f)] = s_im[t];
                }
            }
        }

        // 2b. 100% GPU-resident SpectralEncoder -> Axial Trunk -> SpectralDecoder (ZERO trunk PCIe!)
        run_spectral_encoder_gpu(spec_in, in_ch, n_frames, submodel_idx, step, ad_ptrs[0], trunk_a_t);
        run_axial_trunk_gpu(trunk_a_t, trunk_b_t, n_frames, ad_ptrs, pos_t, submodel_idx);
        const std::vector<float> masks = run_spectral_decoder_gpu(trunk_a_t, n_frames, out_ch, submodel_idx);

        // 2c. Parallel Complex MIMO mask multiplication & iSTFT
        std::vector<StereoBuffer> next_est(static_cast<size_t>(n_outputs));
        for (int o = 0; o < n_outputs; ++o) next_est[static_cast<size_t>(o)].sample_rate = sample_rate_;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int oc = 0; oc < n_outputs * 2; ++oc) {
            const int o  = oc / 2;
            const int ch = oc % 2;
            ComplexSpectrum out_sp;
            out_sp.n_bins   = n_freqs;
            out_sp.n_frames = n_frames;
            out_sp.real.assign(static_cast<size_t>(n_freqs) * static_cast<size_t>(n_frames), 0.0f);
            out_sp.imag.assign(static_cast<size_t>(n_freqs) * static_cast<size_t>(n_frames), 0.0f);

            for (int inp = 0; inp < n_inputs; ++inp) {
                const auto& in_sp = specs[static_cast<size_t>(inp * 2 + ch)];
                const int c_re    = ((0 * n_outputs + o) * n_inputs + inp) * 2 + ch;
                const int c_im    = ((1 * n_outputs + o) * n_inputs + inp) * 2 + ch;
                const float* m_re = masks.data() + static_cast<size_t>(c_re) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs);
                const float* m_im = masks.data() + static_cast<size_t>(c_im) * static_cast<size_t>(n_frames) * static_cast<size_t>(n_freqs);
                for (int f = 0; f < n_freqs; ++f) {
                    const float* s_re = in_sp.real.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                    const float* s_im = in_sp.imag.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                    float*       d_re = out_sp.real.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                    float*       d_im = out_sp.imag.data() + static_cast<size_t>(f) * static_cast<size_t>(n_frames);
                    for (int t = 0; t < n_frames; ++t) {
                        const size_t mi = static_cast<size_t>(t) * static_cast<size_t>(n_freqs) + static_cast<size_t>(f);
                        const float mr = m_re[mi];
                        const float mm = m_im[mi];
                        d_re[t] += mr * s_re[t] - mm * s_im[t];
                        d_im[t] += mr * s_im[t] + mm * s_re[t];
                    }
                }
            }
            std::vector<float> wave = istft_1d(out_sp, n_fft_, hop_length_, hann_2048_, n_samples, false, true);
            if (ch == 0) next_est[static_cast<size_t>(o)].left  = std::move(wave);
            else         next_est[static_cast<size_t>(o)].right = std::move(wave);
        }

        // 2d. Iterative mixture-consistency projection (separator.py:273)
        if (iterative) {
            const float inv_o = 1.0f / static_cast<float>(n_outputs);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int n = 0; n < n_samples; ++n) {
                float sum_l = 0.0f, sum_r = 0.0f;
                for (int o = 0; o < n_outputs; ++o) {
                    sum_l += next_est[static_cast<size_t>(o)].left[static_cast<size_t>(n)];
                    sum_r += next_est[static_cast<size_t>(o)].right[static_cast<size_t>(n)];
                }
                const float corr_l = (in_left[n]  - sum_l) * inv_o;
                const float corr_r = (in_right[n] - sum_r) * inv_o;
                for (int o = 0; o < n_outputs; ++o) {
                    next_est[static_cast<size_t>(o)].left[static_cast<size_t>(n)]  += corr_l;
                    next_est[static_cast<size_t>(o)].right[static_cast<size_t>(n)] += corr_r;
                }
            }
        }
        cur_est = std::move(next_est);
    }

    if (static_cast<int>(cur_est.size()) > sep_stems_) {
        cur_est.resize(static_cast<size_t>(sep_stems_));
    }
    return cur_est;
}

std::array<StereoBuffer, kNumStems> StemFissionSeparator::separate(
    const StereoBuffer& mix,
    const JobControl&   ctl) {
    ctl.check_cancelled();
    StereoBuffer src = mix;
    if (mix.sample_rate != sample_rate_ && mix.sample_rate > 0 && !mix.empty()) {
        src.sample_rate = sample_rate_;
        src.left        = resample_sinc_hann(mix.left, mix.sample_rate, sample_rate_);
        src.right       = (mix.right.size() == mix.left.size())
                              ? resample_sinc_hann(mix.right, mix.sample_rate, sample_rate_)
                              : src.left;
    }
    const int n_in = static_cast<int>(src.num_frames());

    // Leave unextracted stem slots `.empty()` to save 500 MB - 1.2 GB RAM & 2x-3x Tempo Warp / save time!
    std::array<StereoBuffer, kNumStems> result;
    if (n_in <= 0) return result;

    // Determine chunk hop & iterative passes from ctl.separation_overlap:
    //   Turbo   (<= 0.15f): 1 pass, 6.4s hop (1.6s smooth crossfade overlap -> 1.6x fewer chunks on full songs!)
    //   Fast    (<= 0.30f): 1 pass, 4.0s hop (Meta "medium" 2x overlap)
    //   Balanced(<= 0.60f): 3 passes on Large, 4.0s hop (Meta "high")
    //   Highest (>  0.60f): 3 passes on Large, 2.0s hop (Meta "highest" 4x overlap)
    const int passes  = (refinement_passes_ > 0) ? ((ctl.separation_overlap <= 0.30f) ? 1 : refinement_passes_) : 1;
    const int hop     = (ctl.separation_overlap >= 0.65f)
                            ? std::max(1, chunk_samples_ / 4)
                            : ((ctl.separation_overlap <= 0.15f)
                                   ? std::max(1, (chunk_samples_ * 4) / 5)
                                   : std::max(1, chunk_samples_ / 2));
    const int overlap = (ctl.separation_overlap >= 0.65f) ? 4 : 2;

    // Determine which submodels we actually need to run (for v1-Large, single-stem extraction is 3x faster!)
    const uint16_t mask = (ctl.stem_decode_mask & kStemMaskAll12) ? ctl.stem_decode_mask : kStemMaskAll12;
    const bool need_residual = !residual_name_.empty() &&
                               ((mask & (1u << static_cast<int>(stem_name_to_kind(residual_name_)))) != 0);
    std::vector<int> active_submodels;
    for (int m = 0; m < num_submodels_; ++m) {
        if (need_residual || num_submodels_ == 1) {
            active_submodels.push_back(m);
            continue;
        }
        bool wanted = false;
        for (const auto& sname : split_csv_strs(submodel_stems_[static_cast<size_t>(m)])) {
            if ((mask & (1u << static_cast<int>(stem_name_to_kind(sname)))) != 0) {
                wanted = true;
                break;
            }
        }
        if (wanted) active_submodels.push_back(m);
    }
    if (active_submodels.empty()) active_submodels.push_back(0);

    // Build exact Stem Fission chunk grid & reflection edge padding (pipeline.py:140-162)
    const int margin  = chunk_samples_ - hop;
    const int padding = (extend_edges_ && n_in > 2 * margin) ? margin : 0;
    const std::vector<float> pad_l = (padding > 0) ? reflect_pad_1d(src.left.data(),  n_in, padding, padding) : src.left;
    const std::vector<float> pad_r = (padding > 0) ? reflect_pad_1d(src.right.data(), n_in, padding, padding) : src.right;
    const int n_pad = static_cast<int>(pad_l.size());

    std::vector<int> starts;
    if (extend_edges_) {
        for (int s = 0; s < padding + n_in; s += hop) starts.push_back(s);
    } else {
        const int last = std::max(0, n_pad - chunk_samples_);
        for (int s = 0; s < last; s += hop) starts.push_back(s);
        starts.push_back(last);
    }

    // Track output stems accumulated per slot
    std::array<std::vector<float>, kNumStems> acc_l, acc_r;
    std::array<bool, kNumStems> slot_written{};
    std::vector<float> norm_w(static_cast<size_t>(n_pad), 0.0f);

    uint16_t emit_mask = 0;
    for (int m : active_submodels) {
        for (const auto& sname : split_csv_strs(submodel_stems_[static_cast<size_t>(m)])) {
            const int si = static_cast<int>(stem_name_to_kind(sname));
            if (!slot_written[static_cast<size_t>(si)]) {
                acc_l[static_cast<size_t>(si)].assign(static_cast<size_t>(n_pad), 0.0f);
                acc_r[static_cast<size_t>(si)].assign(static_cast<size_t>(n_pad), 0.0f);
                slot_written[static_cast<size_t>(si)] = true;
                emit_mask |= static_cast<uint16_t>(1u << si);
            }
        }
    }
    const bool compute_residual = !residual_name_.empty() && need_residual &&
                                  (static_cast<int>(active_submodels.size()) == num_submodels_);
    const int res_slot = compute_residual ? static_cast<int>(stem_name_to_kind(residual_name_)) : -1;
    if (compute_residual && res_slot >= 0) {
        emit_mask |= static_cast<uint16_t>(1u << res_slot);
    }

    const int n_chunks = static_cast<int>(starts.size());
    const int fade_len = (overlap > 1) ? (chunk_samples_ / 10) : 0;
    const char* title_tag = is_dereverb() ? "Stem Fission De-Reverb"
                                          : (is_large() ? "Stem Fission Large (SOTA)" : "Stem Fission Small (SOTA)");

    for (int ci = 0; ci < n_chunks; ++ci) {
        ctl.check_cancelled();
        const int s       = starts[static_cast<size_t>(ci)];
        const int e       = std::min(s + chunk_samples_, n_pad);
        const int len     = e - s;
        const int orig_s  = std::clamp(s - padding, 0, n_in);
        const int orig_e  = std::clamp(e - padding, 0, n_in);
        const double t0   = static_cast<double>(orig_s) / static_cast<double>(sample_rate_);
        const double t1   = static_cast<double>(orig_e) / static_cast<double>(sample_rate_);

        if (ctl.on_stem_window && orig_e > orig_s) {
            LiveStemWindowEvent pre;
            pre.active_start_sec = t0;
            pre.active_end_sec   = t1;
            pre.sample_rate      = sample_rate_;
            pre.start_frame      = static_cast<size_t>(orig_s);
            pre.total_frames     = static_cast<size_t>(n_in);
            ctl.on_stem_window(pre);
        }
        if (ctl.on_update) {
            char hdr[128], det[160];
            std::snprintf(hdr, sizeof(hdr), "%s — Chunk %d / %d", title_tag, ci + 1, n_chunks);
            if (is_large()) {
                std::snprintf(det, sizeof(det), "PupuM2D + SFC RoFormer (%d pass%s, %.1fs – %.1fs)",
                              passes, passes == 1 ? "" : "es", t0, t1);
            } else {
                std::snprintf(det, sizeof(det), "PupuM2D + SFC RoFormer (%.1fs – %.1fs)", t0, t1);
            }
            ctl.on_update(static_cast<float>(ci) / static_cast<float>(std::max(1, n_chunks)), hdr, det, false);
        }

        // Compute linear cross-fade window (pipeline.py:166-175)
        std::vector<float> win(static_cast<size_t>(len), 1.0f);
        const bool is_first = (s == 0);
        const bool is_last  = (e == n_pad);
        if (fade_len > 0) {
            if (!is_first) {
                const int n_f = std::min(fade_len, len);
                for (int i = 0; i < n_f; ++i) {
                    win[static_cast<size_t>(i)] = (fade_len > 1)
                        ? static_cast<float>(i) / static_cast<float>(fade_len - 1) : 1.0f;
                }
            }
            if (!is_last) {
                const int n_f = std::min(fade_len, len);
                for (int i = 0; i < n_f; ++i) {
                    const float w = (fade_len > 1)
                        ? (1.0f - static_cast<float>(i) / static_cast<float>(fade_len - 1)) : 1.0f;
                    win[static_cast<size_t>(len - n_f + i)] = std::min(win[static_cast<size_t>(len - n_f + i)], w);
                }
            }
        }

        // Skip completely silent chunks fast
        float peak = 0.0f;
        for (int i = 0; i < len; ++i) {
            peak = std::max(peak, std::max(std::abs(pad_l[static_cast<size_t>(s + i)]),
                                           std::abs(pad_r[static_cast<size_t>(s + i)])));
        }

        for (int i = 0; i < len; ++i) norm_w[static_cast<size_t>(s + i)] += win[static_cast<size_t>(i)];

        if (peak >= 1e-5f) {
            // 1. Run shared PupuM2D AudioEncoder ONCE on the unpadded chunk [s..e)
            int feat_frames = 0;
            const std::vector<float> feats = encode_chunk_features(
                pad_l.data() + s, pad_r.data() + s, len, feat_frames);
            ctl.check_cancelled();

            // 2. Pad chunk right to exact CHUNK_LENGTH for Separator (pipeline.py:182-183)
            std::vector<float> sep_l, sep_r;
            if (len < chunk_samples_) {
                const int need_r = chunk_samples_ - len;
                if (extend_edges_ && len > chunk_samples_ / 2) {
                    sep_l = reflect_pad_1d(pad_l.data() + s, len, 0, need_r);
                    sep_r = reflect_pad_1d(pad_r.data() + s, len, 0, need_r);
                } else {
                    sep_l.assign(static_cast<size_t>(chunk_samples_), 0.0f);
                    sep_r.assign(static_cast<size_t>(chunk_samples_), 0.0f);
                    std::copy_n(pad_l.data() + s, len, sep_l.data());
                    std::copy_n(pad_r.data() + s, len, sep_r.data());
                }
            } else {
                sep_l.assign(pad_l.begin() + s, pad_l.begin() + e);
                sep_r.assign(pad_r.begin() + s, pad_r.begin() + e);
            }

            // 3. Run each requested Separator submodel reusing `feats`
            for (size_t mi = 0; mi < active_submodels.size(); ++mi) {
                ctl.check_cancelled();
                const int m = active_submodels[mi];
                const auto ests = run_separator_submodel(
                    sep_l.data(), sep_r.data(), chunk_samples_, feats, feat_frames, m, passes);
                const auto snames = split_csv_strs(submodel_stems_[static_cast<size_t>(m)]);
                for (size_t k = 0; k < ests.size() && k < snames.size(); ++k) {
                    const int si = static_cast<int>(stem_name_to_kind(snames[k]));
                    float* al = acc_l[static_cast<size_t>(si)].data() + s;
                    float* ar = acc_r[static_cast<size_t>(si)].data() + s;
                    const float* el = ests[k].left.data();
                    const float* er = ests[k].right.data();
                    for (int i = 0; i < len; ++i) {
                        const float w = win[static_cast<size_t>(i)];
                        al[i] += el[i] * w;
                        ar[i] += er[i] * w;
                    }
                }
            }
        }

        // Stream live window preview to Studio UI
        if (ctl.on_stem_window && orig_e > orig_s) {
            const int olen = orig_e - orig_s;
            LiveStemWindowEvent ev;
            ev.t_start_sec  = t0;
            ev.t_end_sec    = t1;
            ev.sample_rate  = sample_rate_;
            ev.start_frame  = static_cast<size_t>(orig_s);
            ev.total_frames = static_cast<size_t>(n_in);
            ev.stem_mask    = emit_mask;

            std::vector<float> sum_l(static_cast<size_t>(olen), 0.0f);
            std::vector<float> sum_r(static_cast<size_t>(olen), 0.0f);
            for (int si = 0; si < kNumStems; ++si) {
                if (!slot_written[static_cast<size_t>(si)]) continue;
                auto& wb = ev.window_stems[static_cast<size_t>(si)];
                wb.sample_rate = sample_rate_;
                wb.left.resize(static_cast<size_t>(olen));
                wb.right.resize(static_cast<size_t>(olen));
                for (int i = 0; i < olen; ++i) {
                    const size_t pi = static_cast<size_t>(orig_s + padding + i);
                    const float inv = 1.0f / std::max(1e-8f, norm_w[pi]);
                    const float vl  = acc_l[static_cast<size_t>(si)][pi] * inv;
                    const float vr  = acc_r[static_cast<size_t>(si)][pi] * inv;
                    wb.left[static_cast<size_t>(i)]  = vl;
                    wb.right[static_cast<size_t>(i)] = vr;
                    sum_l[static_cast<size_t>(i)] += vl;
                    sum_r[static_cast<size_t>(i)] += vr;
                }
            }
            if (compute_residual && res_slot >= 0) {
                auto& rb = ev.window_stems[static_cast<size_t>(res_slot)];
                rb.sample_rate = sample_rate_;
                rb.left.resize(static_cast<size_t>(olen));
                rb.right.resize(static_cast<size_t>(olen));
                for (int i = 0; i < olen; ++i) {
                    rb.left[static_cast<size_t>(i)]  = src.left[static_cast<size_t>(orig_s + i)]  - sum_l[static_cast<size_t>(i)];
                    rb.right[static_cast<size_t>(i)] = src.right[static_cast<size_t>(orig_s + i)] - sum_r[static_cast<size_t>(i)];
                }
            }
            ctl.on_stem_window(ev);
        }

        if (ctl.gpu_yield_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
        }
    }

    // Finalize normalized stems & exact lossless residual
    std::vector<float> tot_l(static_cast<size_t>(n_in), 0.0f);
    std::vector<float> tot_r(static_cast<size_t>(n_in), 0.0f);
    for (int si = 0; si < kNumStems; ++si) {
        if (!slot_written[static_cast<size_t>(si)]) continue;
        auto& dst = result[static_cast<size_t>(si)];
        dst.sample_rate = sample_rate_;
        dst.left.resize(static_cast<size_t>(n_in));
        dst.right.resize(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            const size_t pi = static_cast<size_t>(padding + i);
            const float inv = 1.0f / std::max(1e-8f, norm_w[pi]);
            const float vl  = acc_l[static_cast<size_t>(si)][pi] * inv;
            const float vr  = acc_r[static_cast<size_t>(si)][pi] * inv;
            dst.left[static_cast<size_t>(i)]  = vl;
            dst.right[static_cast<size_t>(i)] = vr;
            tot_l[static_cast<size_t>(i)] += vl;
            tot_r[static_cast<size_t>(i)] += vr;
        }
    }
    if (compute_residual && res_slot >= 0) {
        auto& dst = result[static_cast<size_t>(res_slot)];
        dst.sample_rate = sample_rate_;
        dst.left.resize(static_cast<size_t>(n_in));
        dst.right.resize(static_cast<size_t>(n_in));
        for (int i = 0; i < n_in; ++i) {
            dst.left[static_cast<size_t>(i)]  = src.left[static_cast<size_t>(i)]  - tot_l[static_cast<size_t>(i)];
            dst.right[static_cast<size_t>(i)] = src.right[static_cast<size_t>(i)] - tot_r[static_cast<size_t>(i)];
        }
    }

    if (ctl.on_update) {
        ctl.on_update(1.0f, std::string(title_tag) + " Complete",
                      "Extracted studio-grade quantized Stem Fission stems", true);
    }
    return result;
}

std::pair<StereoBuffer, StereoBuffer> StemFissionSeparator::dereverb_vocals(
    const StereoBuffer& vocals,
    const JobControl&   ctl) {
    JobControl dctl = ctl;
    dctl.stem_decode_mask = static_cast<uint16_t>((1u << static_cast<int>(StemKind::Vocals)) |
                                                  (1u << static_cast<int>(StemKind::Keys)));
    // 2x overlap (4s hop with 0.8s linear crossfade) is smooth and 2x faster on 8 GB GPUs;
    // callers can pass separation_overlap >= 0.65f for Meta's 4x "highest" overlap.
    auto stems = separate(vocals, dctl);
    return {
        std::move(stems[static_cast<size_t>(StemKind::Vocals)]),
        std::move(stems[static_cast<size_t>(StemKind::Keys)]),
    };
}

} // namespace stem
