#include "core/some_amt.hpp"

#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace midifier {

namespace {

ggml_context* make_some_graph_ctx(size_t max_nodes = 8192) {
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (1024 * 1024);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("ggml_init failed for SOME graph context");
    return ctx;
}

ggml_tensor* linear_bias(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

ggml_tensor* layer_norm_1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
    ggml_tensor* y = ggml_norm(ctx, x, 1e-5f);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

ggml_tensor* glu_2d(ggml_context* ctx, ggml_tensor* x_2c_t, int dim, int n_frames) {
    const size_t row_bytes = static_cast<size_t>(x_2c_t->nb[1]);
    ggml_tensor* a = ggml_view_2d(ctx, x_2c_t, dim, n_frames, row_bytes, 0);
    ggml_tensor* b = ggml_view_2d(ctx, x_2c_t, dim, n_frames, row_bytes, static_cast<size_t>(dim) * sizeof(float));
    return ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
}

// Soft peak/RMS auto-normalization for quiet stems before mel extraction (keeps silence untouched).
std::vector<float> normalize_for_vocal_amt(const std::vector<float>& mono) {
    if (mono.empty()) return mono;
    float peak = 0.0f;
    double sum_sq = 0.0;
    for (float v : mono) {
        const float av = std::abs(v);
        if (av > peak) peak = av;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (peak < 1e-4f) return mono; // true silence
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(mono.size())));
    // Target ~ -16 dBFS RMS (or 0.85 peak ceiling) so quiet stems are clearly audible to mel log-clamping
    const float gain_rms  = (rms > 1e-5f) ? (0.16f / rms) : 1.0f;
    const float gain_peak = 0.85f / peak;
    const float gain      = std::clamp(std::min(gain_rms, gain_peak), 1.0f, 24.0f);
    if (gain <= 1.05f) return mono;
    std::vector<float> out(mono.size());
    for (size_t i = 0; i < mono.size(); ++i) {
        out[i] = std::clamp(mono[i] * gain, -1.0f, 1.0f);
    }
    return out;
}

} // namespace

SomeVocalBackend::SomeVocalBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);
    sample_rate_   = static_cast<int>(weights_.get_u32("some.sample_rate", 44100));
    win_size_      = static_cast<int>(weights_.get_u32("some.win_size", 2048));
    hop_size_      = static_cast<int>(weights_.get_u32("some.hop_size", 512));
    n_mels_        = static_cast<int>(weights_.get_u32("some.n_mels", 80));
    dim_           = static_cast<int>(weights_.get_u32("some.dim", 512));
    n_layers_      = static_cast<int>(weights_.get_u32("some.n_layers", 8));
    n_heads_       = static_cast<int>(weights_.get_u32("some.n_heads", 8));
    head_dim_      = static_cast<int>(weights_.get_u32("some.head_dim", 64));
    kernel_size_   = static_cast<int>(weights_.get_u32("some.kernel_size", 31));
    midi_num_bins_ = static_cast<int>(weights_.get_u32("some.midi_num_bins", 128));
    midi_min_      = weights_.get_f32("some.midi_min", 0.0f);
    midi_max_      = weights_.get_f32("some.midi_max", 127.0f);
    midi_dev_      = weights_.get_f32("some.midi_prob_deviation", 1.0f);
    rest_thresh_   = weights_.get_f32("some.rest_threshold", 0.10f);

    hann_window_ = weights_.read_tensor_f32("dsp.hann_window");
    mel_basis_   = weights_.read_tensor_f32("dsp.mel_basis");
    work_allocr_ = ggml_gallocr_new(engine_.buffer_type());
}

SomeVocalBackend::~SomeVocalBackend() {
    if (work_allocr_) {
        ggml_gallocr_free(work_allocr_);
        work_allocr_ = nullptr;
    }
}

std::vector<float> SomeVocalBackend::compute_log_mel(const std::vector<float>& mono_44k) const {
    if (mono_44k.empty()) return {};
    // Exact match to modules/rmvpe/spec.py::MelSpectrogram.forward(center=True):
    // pad_left = win_size // 2, pad_right = (win_size + 1) // 2 (zero padding), stft(center=False)
    const size_t pad_left  = static_cast<size_t>(win_size_ / 2);
    const size_t pad_right = static_cast<size_t>((win_size_ + 1) / 2);
    std::vector<float> padded(mono_44k.size() + pad_left + pad_right, 0.0f);
    std::memcpy(padded.data() + pad_left, mono_44k.data(), mono_44k.size() * sizeof(float));

    const auto spec   = stft_1d(padded, win_size_, hop_size_, hann_window_, /*normalized=*/false, /*center=*/false);
    const auto mag    = spec.magnitude(); // [n_bins, T]
    const int n_bins  = spec.n_bins;
    const int n_frm   = spec.n_frames;
    if (n_frm <= 0) return {};

    std::vector<float> mel(static_cast<size_t>(n_frm) * static_cast<size_t>(n_mels_), 0.0f);
    constexpr float kClamp = 1e-5f;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < n_frm; ++t) {
        float* dst = mel.data() + static_cast<size_t>(t) * static_cast<size_t>(n_mels_);
        for (int m = 0; m < n_mels_; ++m) {
            const float* fb_row = mel_basis_.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
            float acc = 0.0f;
            for (int f = 0; f < n_bins; ++f) {
                acc += mag[static_cast<size_t>(f) * static_cast<size_t>(n_frm) + static_cast<size_t>(t)] * fb_row[f];
            }
            dst[m] = std::log(std::max(acc, kClamp));
        }
    }
    return mel;
}

std::pair<std::vector<float>, std::vector<float>> SomeVocalBackend::eval_mel(
    const std::vector<float>& mel_t_80,
    int                       n_frames) const {
    if (n_frames <= 0) return {};
    ggml_context* ctx = make_some_graph_ctx(8192);
    ggml_cgraph* gf   = ggml_new_graph_custom(ctx, 8192, false);

    ggml_tensor* mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mels_, n_frames);
    ggml_set_input(mel_in);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const int   dw_pad     = (kernel_size_ - 1) / 2;
    const int   hidden_dim = n_heads_ * head_dim_;

    auto conform_block = [&](ggml_tensor* x, const std::string& pfx) -> ggml_tensor* {
        // 1. Half-step FFN 1
        {
            ggml_tensor* n = layer_norm_1d(ctx, x, weights_.tensor(pfx + "norm1.weight"), weights_.tensor(pfx + "norm1.bias"));
            ggml_tensor* h = linear_bias(ctx, n, weights_.tensor(pfx + "ffn1.ln1.weight"), weights_.tensor(pfx + "ffn1.ln1.bias"));
            h              = ggml_silu(ctx, h);
            h              = linear_bias(ctx, h, weights_.tensor(pfx + "ffn1.ln2.weight"), weights_.tensor(pfx + "ffn1.ln2.bias"));
            x              = ggml_add(ctx, x, ggml_scale(ctx, h, 0.5f));
        }

        // 2. Multi-Head Self-Attention (FlashAttention on Vulkan)
        {
            ggml_tensor* n  = layer_norm_1d(ctx, x, weights_.tensor(pfx + "norm2.weight"), weights_.tensor(pfx + "norm2.bias"));
            ggml_tensor* q  = ggml_mul_mat(ctx, weights_.tensor(pfx + "att.to_q.weight"), n);   // [hidden_dim, T]
            ggml_tensor* kv = ggml_mul_mat(ctx, weights_.tensor(pfx + "att.to_kv.weight"), n);  // [2*hidden_dim, T]
            const size_t kv_nb1 = static_cast<size_t>(kv->nb[1]);
            ggml_tensor* k  = ggml_view_2d(ctx, kv, hidden_dim, n_frames, kv_nb1, 0);
            ggml_tensor* v  = ggml_view_2d(ctx, kv, hidden_dim, n_frames, kv_nb1, static_cast<size_t>(hidden_dim) * sizeof(float));

            q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim_, n_heads_, n_frames, 1), 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, k), head_dim_, n_heads_, n_frames, 1), 0, 2, 1, 3));
            v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, v), head_dim_, n_heads_, n_frames, 1), 0, 2, 1, 3));

            ggml_tensor* kf = engine_.is_vulkan() ? ggml_cast(ctx, k, GGML_TYPE_F16) : k;
            ggml_tensor* vf = engine_.is_vulkan() ? ggml_cast(ctx, v, GGML_TYPE_F16) : v;

            // ggml_flash_attn_ext output shape: [head_dim, n_heads, T, 1]
            ggml_tensor* attn = ggml_flash_attn_ext(ctx, q, kf, vf, nullptr, attn_scale, 0.0f, 0.0f);
            attn              = ggml_reshape_2d(ctx, attn, hidden_dim, n_frames);
            ggml_tensor* out  = linear_bias(
                ctx, attn, weights_.tensor(pfx + "att.to_out.0.weight"), weights_.tensor(pfx + "att.to_out.0.bias"));
            x = ggml_add(ctx, x, out);
        }

        // 3. Conformer Conv Module: PW1 -> GLU -> DepthwiseConv1D(BN-folded) -> SiLU -> PW2
        {
            ggml_tensor* n  = layer_norm_1d(ctx, x, weights_.tensor(pfx + "norm3.weight"), weights_.tensor(pfx + "norm3.bias"));
            ggml_tensor* h  = linear_bias(
                ctx, n, weights_.tensor(pfx + "conv.pointwise_conv1.weight"), weights_.tensor(pfx + "conv.pointwise_conv1.bias"));
            h               = glu_2d(ctx, h, dim_, n_frames); // [dim, T]
            // Transpose [dim, T] -> contiguous [T, dim] -> [T, 1, dim, 1] for WHCN ggml_conv_2d_dw_direct
            ggml_tensor* ht = ggml_cont(ctx, ggml_transpose(ctx, h));
            ht              = ggml_reshape_4d(ctx, ht, n_frames, 1, dim_, 1);
            ggml_tensor* dw = ggml_conv_2d_dw_direct(
                ctx, weights_.tensor(pfx + "conv.dw.weight"), ht, 1, 1, dw_pad, 0, 1, 1);
            dw              = ggml_reshape_2d(ctx, dw, n_frames, dim_);
            dw              = ggml_cont(ctx, ggml_transpose(ctx, dw)); // [dim, T]
            dw              = ggml_add(ctx, dw, weights_.tensor(pfx + "conv.dw.bias"));
            dw              = ggml_silu(ctx, dw);
            ggml_tensor* co = linear_bias(
                ctx, dw, weights_.tensor(pfx + "conv.pointwise_conv2.weight"), weights_.tensor(pfx + "conv.pointwise_conv2.bias"));
            x = ggml_add(ctx, x, co);
        }

        // 4. Half-step FFN 2
        {
            ggml_tensor* n = layer_norm_1d(ctx, x, weights_.tensor(pfx + "norm4.weight"), weights_.tensor(pfx + "norm4.bias"));
            ggml_tensor* h = linear_bias(ctx, n, weights_.tensor(pfx + "ffn2.ln1.weight"), weights_.tensor(pfx + "ffn2.ln1.bias"));
            h              = ggml_silu(ctx, h);
            h              = linear_bias(ctx, h, weights_.tensor(pfx + "ffn2.ln2.weight"), weights_.tensor(pfx + "ffn2.ln2.bias"));
            x              = ggml_add(ctx, x, ggml_scale(ctx, h, 0.5f));
        }

        // 5. Post-block LayerNorm
        return layer_norm_1d(ctx, x, weights_.tensor(pfx + "norm5.weight"), weights_.tensor(pfx + "norm5.bias"));
    };

    ggml_tensor* x  = linear_bias(ctx, mel_in, weights_.tensor("inln.weight"), weights_.tensor("inln.bias"));
    ggml_tensor* x1 = linear_bias(ctx, mel_in, weights_.tensor("inln1.weight"), weights_.tensor("inln1.bias"));

    for (int l = 0; l < n_layers_; ++l) {
        const std::string lp = "cf_lay." + std::to_string(l) + ".";
        x  = conform_block(x, lp + "att1.");
        x1 = conform_block(x1, lp + "att2.");

        ggml_tensor* xs  = glu_2d(ctx, linear_bias(ctx, x, weights_.tensor(lp + "glu1.0.weight"), weights_.tensor(lp + "glu1.0.bias")), dim_, n_frames);
        ggml_tensor* x1s = glu_2d(ctx, linear_bias(ctx, x1, weights_.tensor(lp + "glu2.0.weight"), weights_.tensor(lp + "glu2.0.bias")), dim_, n_frames);
        x  = ggml_add(ctx, x, x1s);
        x1 = ggml_add(ctx, x1, xs);
    }

    x  = conform_block(x, "att1.");
    x1 = conform_block(x1, "att2.");

    ggml_tensor* probs  = ggml_sigmoid(ctx, linear_bias(ctx, x, weights_.tensor("outln.weight"), weights_.tensor("outln.bias")));
    ggml_tensor* bounds = ggml_sigmoid(ctx, linear_bias(ctx, x1, weights_.tensor("cutheard.weight"), weights_.tensor("cutheard.bias")));

    ggml_set_output(probs);
    ggml_set_output(bounds);
    ggml_build_forward_expand(gf, probs);
    ggml_build_forward_expand(gf, bounds);

    ggml_gallocr_t allocr = work_allocr_ ? work_allocr_ : ggml_gallocr_new(engine_.buffer_type());
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        if (!work_allocr_) ggml_gallocr_free(allocr);
        ggml_free(ctx);
        throw std::runtime_error("Failed allocating Vulkan workspace for SOME Conformer graph");
    }

    ggml_backend_tensor_set(mel_in, mel_t_80.data(), 0, ggml_nbytes(mel_in));
    ggml_backend_graph_compute(engine_.backend(), gf);

    std::vector<float> out_probs(static_cast<size_t>(n_frames) * static_cast<size_t>(midi_num_bins_));
    std::vector<float> out_bounds(static_cast<size_t>(n_frames));
    ggml_backend_tensor_get(probs, out_probs.data(), 0, ggml_nbytes(probs));
    ggml_backend_tensor_get(bounds, out_bounds.data(), 0, ggml_nbytes(bounds));

    if (!work_allocr_) {
        ggml_gallocr_free(allocr);
    }
    ggml_free(ctx);
    return {std::move(out_probs), std::move(out_bounds)};
}

RawTrackTranscription SomeVocalBackend::transcribe(
    const StereoBuffer& stem_audio,
    StemKind            stem,
    float               onset_threshold,
    float               frame_threshold,
    const JobControl&   ctl) {
    ctl.check_cancelled();

    RawTrackTranscription tx;
    tx.stem          = stem;
    tx.backend_id    = id();
    tx.frame_rate_hz = static_cast<double>(sample_rate_) / static_cast<double>(hop_size_);
    if (stem_audio.empty() || stem == StemKind::Drums || stem == StemKind::Sfx) return tx;

    auto mono = stereo_to_mono(stem_audio);
    if (stem_audio.sample_rate != sample_rate_) {
        mono = resample_mono(mono, stem_audio.sample_rate, sample_rate_);
    }
    if (mono.empty()) return tx;

    // Auto-normalize quiet stems (e.g., soft vocals or solo strings) before mel extraction
    const auto norm_mono = normalize_for_vocal_amt(mono);
    const auto full_mel  = compute_log_mel(norm_mono);
    const int  total_frm = static_cast<int>(full_mel.size() / static_cast<size_t>(n_mels_));
    if (total_frm <= 0) return tx;

    // Process in 15s (~1292 frames) overlapping windows with 2s (~172 frames) context margin
    // so self-attention stays O(1) memory & sub-second even on 10-minute vocal tracks.
    constexpr int kWinFrames  = 1292;
    constexpr int kOlapFrames = 172;
    constexpr int kTrimFrames = kOlapFrames / 2; // 86 frames (~1.0s)
    constexpr int kHopFrames  = kWinFrames - kOlapFrames;

    std::vector<float> all_probs(static_cast<size_t>(total_frm) * static_cast<size_t>(midi_num_bins_), 0.0f);
    std::vector<float> all_bounds(static_cast<size_t>(total_frm), 0.0f);

    std::vector<int> starts;
    if (total_frm <= kWinFrames) {
        starts.push_back(0);
    } else {
        for (int s = 0; s < total_frm; s += kHopFrames) {
            starts.push_back(s);
            if (s + kWinFrames >= total_frm) break;
        }
    }

    const std::string stem_name = stem_spec(stem).display_name;
    for (size_t wi = 0; wi < starts.size(); ++wi) {
        ctl.check_cancelled();
        const int s0    = starts[wi];
        const int len   = std::min(kWinFrames, total_frm - s0);
        const int samp0 = std::max(0, s0 * hop_size_);
        const int samp1 = std::min(static_cast<int>(norm_mono.size()), (s0 + len) * hop_size_ + win_size_);

        // Skip completely silent chunks (zero GPU work)
        float chunk_peak = 0.0f;
        for (int si = samp0; si < samp1; ++si) {
            chunk_peak = std::max(chunk_peak, std::abs(norm_mono[static_cast<size_t>(si)]));
        }
        if (chunk_peak >= 1e-4f) {
            std::vector<float> sub_mel(
                full_mel.begin() + static_cast<ptrdiff_t>(s0 * n_mels_),
                full_mel.begin() + static_cast<ptrdiff_t>((s0 + len) * n_mels_));

            auto [w_probs, w_bounds] = eval_mel(sub_mel, len);

            const int keep_lo = (wi == 0) ? 0 : std::min(kTrimFrames, len);
            const int keep_hi = (wi + 1 == starts.size()) ? len : std::max(keep_lo, len - kTrimFrames);
            for (int t = keep_lo; t < keep_hi; ++t) {
                const int dst_t = s0 + t;
                if (dst_t >= total_frm) break;
                std::memcpy(
                    all_probs.data() + static_cast<size_t>(dst_t) * static_cast<size_t>(midi_num_bins_),
                    w_probs.data() + static_cast<size_t>(t) * static_cast<size_t>(midi_num_bins_),
                    static_cast<size_t>(midi_num_bins_) * sizeof(float));
                all_bounds[static_cast<size_t>(dst_t)] = w_bounds[static_cast<size_t>(t)];
            }
        }

        if (ctl.on_update) {
            char det[128];
            std::snprintf(det, sizeof(det), "%s • SOME Vocal Conformer chunk %zu / %zu",
                          stem_name.c_str(), wi + 1, std::max<size_t>(1, starts.size()));
            ctl.on_update(static_cast<float>(wi + 1) / static_cast<float>(std::max<size_t>(1, starts.size())),
                          "Transcribing " + stem_name + " (SOME Vocal)", det, false);
        }
        if (ctl.gpu_yield_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
        }
    }

    tx.n_frames        = total_frm;
    tx.onset_cols      = 1;
    tx.frame_cols      = midi_num_bins_;
    tx.contour_cols    = 0;
    tx.onset_posterior = std::move(all_bounds);
    tx.frame_posterior = std::move(all_probs);

    const auto& spec = stem_spec(stem);
    std::tie(tx.notes, tx.pitch_bends) = decode_some_posteriors(
        tx.frame_posterior,
        tx.onset_posterior,
        tx.n_frames,
        tx.frame_rate_hz,
        onset_threshold,
        frame_threshold,
        40.0f,
        spec.pitch_bend_default,
        spec.pitch_bend_range_semitones,
        &stem_audio);
    return tx;
}

} // namespace midifier
