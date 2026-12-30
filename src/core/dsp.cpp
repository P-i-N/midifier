#include "core/dsp.hpp"
#include "core/audio_io.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace stem {

namespace {
constexpr double kPi = 3.14159265358979323846;
} // namespace

std::vector<float> ComplexSpectrum::magnitude() const {
    const size_t total = real.size();
    std::vector<float> mag(total);
    for (size_t i = 0; i < total; ++i) {
        mag[i] = std::hypot(real[i], imag[i]);
    }
    return mag;
}

std::vector<float> periodic_hann_window(int window_length) {
    std::vector<float> win(static_cast<size_t>(window_length));
    for (int n = 0; n < window_length; ++n) {
        win[static_cast<size_t>(n)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * n / window_length));
    }
    return win;
}

std::vector<float> rectangular_window(int window_length) {
    return std::vector<float>(static_cast<size_t>(window_length), 1.0f);
}

float compute_rms_db(const std::vector<float>& samples, float floor_db) {
    if (samples.empty()) return floor_db;
    double sum_sq = 0.0;
    for (float s : samples) {
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(samples.size()));
    if (rms <= 1e-12) return floor_db;
    return std::max(floor_db, static_cast<float>(20.0 * std::log10(rms)));
}

float compute_rms_db(const StereoBuffer& buf, float floor_db) {
    if (buf.empty()) return floor_db;
    double sum_sq = 0.0;
    const size_t n = buf.num_frames();
    for (size_t i = 0; i < n; ++i) {
        const double l = buf.left[i];
        const double r = i < buf.right.size() ? buf.right[i] : buf.left[i];
        sum_sq += 0.5 * (l * l + r * r);
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(n));
    if (rms <= 1e-12) return floor_db;
    return std::max(floor_db, static_cast<float>(20.0 * std::log10(rms)));
}

ComplexSpectrum stft_1d(
    const std::vector<float>& signal,
    int                       n_fft,
    int                       hop_length,
    const std::vector<float>& window,
    bool                      normalized,
    bool                      center,
    bool                      reflect_pad) {
    std::vector<float> padded;
    if (center) {
        const int pad = n_fft / 2;
        padded.resize(signal.size() + static_cast<size_t>(2 * pad), 0.0f);
        std::copy(signal.begin(), signal.end(), padded.begin() + pad);
        if (reflect_pad && signal.size() > 1) {
            const int max_idx = static_cast<int>(signal.size()) - 1;
            for (int i = 0; i < pad; ++i) {
                int left_src = (i + 1) % (2 * max_idx);
                if (left_src > max_idx) left_src = 2 * max_idx - left_src;
                padded[static_cast<size_t>(pad - 1 - i)] = signal[static_cast<size_t>(left_src)];

                int right_src = max_idx - ((i + 1) % (2 * max_idx));
                if (right_src < 0) right_src = -right_src;
                padded[signal.size() + static_cast<size_t>(pad + i)] = signal[static_cast<size_t>(right_src)];
            }
        }
    } else {
        padded = signal;
    }

    if (static_cast<int>(padded.size()) < n_fft) {
        padded.resize(static_cast<size_t>(n_fft), 0.0f);
    }

    const int n_frames = 1 + (static_cast<int>(padded.size()) - n_fft) / hop_length;
    const int n_bins   = n_fft / 2 + 1;

    ComplexSpectrum out;
    out.n_bins   = n_bins;
    out.n_frames = n_frames;
    out.real.resize(static_cast<size_t>(n_bins * n_frames));
    out.imag.resize(static_cast<size_t>(n_bins * n_frames));

    // Batched 2D r2c: acquires PocketFFT's plan mutex ONCE per 64-frame chunk and unlocks multi-frame SIMD!
    const float scale = normalized ? (1.0f / std::sqrt(static_cast<float>(n_fft))) : 1.0f;
    constexpr int kBatch = 64;
    std::vector<float>               td_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_fft));
    std::vector<std::complex<float>> fd_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_bins));
    const pocketfft::stride_t stride_in{static_cast<ptrdiff_t>(n_fft * sizeof(float)), sizeof(float)};
    const pocketfft::stride_t stride_out{static_cast<ptrdiff_t>(n_bins * sizeof(std::complex<float>)), sizeof(std::complex<float>)};
    const pocketfft::shape_t  axes{1};
    const float* pad_ptr = padded.data();
    const float* win_ptr = window.data();

    for (int t0 = 0; t0 < n_frames; t0 += kBatch) {
        const int blk = std::min(kBatch, n_frames - t0);
        for (int i = 0; i < blk; ++i) {
            const float* src = pad_ptr + static_cast<size_t>(t0 + i) * static_cast<size_t>(hop_length);
            float*       dst = td_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(n_fft);
            for (int k = 0; k < n_fft; ++k) dst[k] = src[k] * win_ptr[k];
        }
        const pocketfft::shape_t shape_2d{static_cast<size_t>(blk), static_cast<size_t>(n_fft)};
        pocketfft::r2c(shape_2d, stride_in, stride_out, axes, pocketfft::FORWARD,
                       td_batch.data(), fd_batch.data(), scale, /*nthreads=*/1);
        for (int f = 0; f < n_bins; ++f) {
            float* dst_re = out.real.data() + static_cast<size_t>(f * n_frames + t0);
            float* dst_im = out.imag.data() + static_cast<size_t>(f * n_frames + t0);
            for (int i = 0; i < blk; ++i) {
                const auto& c = fd_batch[static_cast<size_t>(i * n_bins + f)];
                dst_re[i] = c.real();
                dst_im[i] = c.imag();
            }
        }
    }
    return out;
}

std::vector<float> istft_1d(
    const ComplexSpectrum&    spec,
    int                       n_fft,
    int                       hop_length,
    const std::vector<float>& window,
    int                       target_length,
    bool                      normalized,
    bool                      center) {
    const int n_bins   = spec.n_bins;
    const int n_frames = spec.n_frames;
    const int out_len  = n_fft + (n_frames - 1) * hop_length;

    std::vector<float> y(static_cast<size_t>(out_len), 0.0f);
    std::vector<float> norm_env(static_cast<size_t>(out_len), 0.0f);

    // Batched 2D c2r: avoids per-frame PocketFFT mutex contention during parallel stem iSTFTs!
    const float scale = normalized ? (1.0f / std::sqrt(static_cast<float>(n_fft))) : (1.0f / static_cast<float>(n_fft));
    constexpr int kBatch = 64;
    std::vector<std::complex<float>> fd_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_bins));
    std::vector<float>               td_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_fft));
    const pocketfft::stride_t stride_in{static_cast<ptrdiff_t>(n_bins * sizeof(std::complex<float>)), sizeof(std::complex<float>)};
    const pocketfft::stride_t stride_out{static_cast<ptrdiff_t>(n_fft * sizeof(float)), sizeof(float)};
    const pocketfft::shape_t  axes{1};
    const float* win_ptr = window.data();
    std::vector<float> win_sq(static_cast<size_t>(n_fft));
    for (int k = 0; k < n_fft; ++k) win_sq[static_cast<size_t>(k)] = win_ptr[k] * win_ptr[k];

    for (int t0 = 0; t0 < n_frames; t0 += kBatch) {
        const int blk = std::min(kBatch, n_frames - t0);
        for (int f = 0; f < n_bins; ++f) {
            const float* src_re = spec.real.data() + static_cast<size_t>(f * n_frames + t0);
            const float* src_im = spec.imag.data() + static_cast<size_t>(f * n_frames + t0);
            for (int i = 0; i < blk; ++i) {
                fd_batch[static_cast<size_t>(i * n_bins + f)] = std::complex<float>(src_re[i], src_im[i]);
            }
        }
        const pocketfft::shape_t shape_2d{static_cast<size_t>(blk), static_cast<size_t>(n_fft)};
        pocketfft::c2r(shape_2d, stride_in, stride_out, axes, pocketfft::BACKWARD,
                       fd_batch.data(), td_batch.data(), scale, /*nthreads=*/1);
        for (int i = 0; i < blk; ++i) {
            const int start = (t0 + i) * hop_length;
            const float* tf = td_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(n_fft);
            float* dst_y    = y.data() + static_cast<size_t>(start);
            float* dst_env  = norm_env.data() + static_cast<size_t>(start);
            for (int k = 0; k < n_fft; ++k) {
                dst_y[k]   += tf[k] * win_ptr[k];
                dst_env[k] += win_sq[static_cast<size_t>(k)];
            }
        }
    }

    for (int i = 0; i < out_len; ++i) {
        const float env = norm_env[static_cast<size_t>(i)];
        if (env > 1e-11f) {
            y[static_cast<size_t>(i)] /= env;
        }
    }

    const int start_offset = center ? (n_fft / 2) : 0;
    const int avail = std::max(0, out_len - (center ? n_fft : 0));
    const int final_len = (target_length >= 0) ? target_length : avail;

    std::vector<float> result(static_cast<size_t>(final_len), 0.0f);
    const int copy_n = std::min(final_len, std::max(0, out_len - start_offset));
    if (copy_n > 0) {
        std::copy(y.begin() + start_offset, y.begin() + start_offset + copy_n, result.begin());
    }
    return result;
}

std::vector<float> slaney_mel_filterbank(int sr, int n_fft, int n_mels, float fmin, float fmax) {
    constexpr double f_sp       = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_m  = min_log_hz / f_sp;
    const double     logstep    = std::log(6.4) / 27.0;

    auto hz_to_mel = [&](double f) {
        return (f >= min_log_hz) ? (min_log_m + std::log(f / min_log_hz) / logstep) : (f / f_sp);
    };
    auto mel_to_hz = [&](double m) {
        return (m >= min_log_m) ? (min_log_hz * std::exp(logstep * (m - min_log_m))) : (f_sp * m);
    };

    const double m_min = hz_to_mel(fmin);
    const double m_max = hz_to_mel(fmax);
    std::vector<double> hz_pts(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double m = m_min + (m_max - m_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        hz_pts[static_cast<size_t>(i)] = mel_to_hz(m);
    }

    const int n_bins = n_fft / 2 + 1;
    std::vector<float> weights(static_cast<size_t>(n_mels * n_bins), 0.0f);
    for (int i = 0; i < n_mels; ++i) {
        const double f_left   = hz_pts[static_cast<size_t>(i)];
        const double f_center = hz_pts[static_cast<size_t>(i + 1)];
        const double f_right  = hz_pts[static_cast<size_t>(i + 2)];
        const double enorm    = 2.0 / (f_right - f_left);
        for (int b = 0; b < n_bins; ++b) {
            const double freq  = (static_cast<double>(sr) * 0.5) * static_cast<double>(b) / static_cast<double>(n_fft / 2);
            const double lower = (freq - f_left) / (f_center - f_left);
            const double upper = (f_right - freq) / (f_right - f_center);
            const double w     = std::max(0.0, std::min(lower, upper)) * enorm;
            weights[static_cast<size_t>(i * n_bins + b)] = static_cast<float>(w);
        }
    }
    return weights;
}

std::vector<float> beat_this_log_mel(
    const std::vector<float>& mono_audio,
    int                       sr,
    const std::vector<float>& mel_fb,
    int&                      out_frames) {
    const std::vector<float> sig = (sr == 22050) ? mono_audio : resample_mono(mono_audio, sr, 22050);
    const auto win = periodic_hann_window(1024);
    double win_sq = 0.0;
    for (float w : win) win_sq += static_cast<double>(w) * static_cast<double>(w);
    const float inv_win_norm = static_cast<float>(1.0 / std::sqrt(win_sq));

    const ComplexSpectrum spec = stft_1d(sig, 1024, 441, win, /*normalized=*/false, /*center=*/true);
    const std::vector<float> mag = spec.magnitude();

    const int n_bins = spec.n_bins; // 513
    out_frames       = spec.n_frames;
    constexpr int kMels = 128;
    const std::vector<float> fb = mel_fb.empty() ? slaney_mel_filterbank() : mel_fb;

    // Precompute sparse non-zero frequency ranges per mel band (~97% zeros skipped!)
    std::array<int, kMels> b_lo{}, b_hi{};
    for (int m = 0; m < kMels; ++m) {
        const float* fb_row = fb.data() + static_cast<size_t>(m * n_bins);
        int lo = n_bins, hi = -1;
        for (int b = 0; b < n_bins; ++b) {
            if (fb_row[b] != 0.0f) {
                if (lo == n_bins) lo = b;
                hi = b;
            }
        }
        b_lo[static_cast<size_t>(m)] = lo;
        b_hi[static_cast<size_t>(m)] = hi;
    }

    std::vector<float> out(static_cast<size_t>(out_frames * kMels));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out_frames >= 128)
#endif
    for (int t = 0; t < out_frames; ++t) {
        float* dst = out.data() + static_cast<size_t>(t * kMels);
        for (int m = 0; m < kMels; ++m) {
            const int lo = b_lo[static_cast<size_t>(m)];
            const int hi = b_hi[static_cast<size_t>(m)];
            double sum = 0.0;
            if (lo <= hi) {
                const float* fb_row = fb.data() + static_cast<size_t>(m * n_bins);
                for (int b = lo; b <= hi; ++b) {
                    sum += static_cast<double>(fb_row[b]) * (static_cast<double>(mag[static_cast<size_t>(b * out_frames + t)]) * inv_win_norm);
                }
            }
            dst[m] = static_cast<float>(std::log1p(1000.0 * std::max(0.0, sum)));
        }
    }
    return out;
}

// ============================================================================
// Studio 3-Band Biquad EQ (Audio EQ Cookbook)
// ============================================================================

namespace {

BiquadCoeffs make_low_shelf(float sr, float freq, float q, float gain_db) {
    if (std::abs(gain_db) < 0.05f) return {};
    const double A     = std::pow(10.0, static_cast<double>(gain_db) / 40.0);
    const double w0    = 2.0 * kPi * static_cast<double>(freq) / static_cast<double>(sr);
    const double cosw0 = std::cos(w0);
    const double sinw0 = std::sin(w0);
    const double alpha = sinw0 / (2.0 * static_cast<double>(q));
    const double two_sqrt_A_alpha = 2.0 * std::sqrt(A) * alpha;

    const double b0 = A * ((A + 1.0) - (A - 1.0) * cosw0 + two_sqrt_A_alpha);
    const double b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cosw0);
    const double b2 = A * ((A + 1.0) - (A - 1.0) * cosw0 - two_sqrt_A_alpha);
    const double a0 = (A + 1.0) + (A - 1.0) * cosw0 + two_sqrt_A_alpha;
    const double a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cosw0);
    const double a2 = (A + 1.0) + (A - 1.0) * cosw0 - two_sqrt_A_alpha;
    const double inv_a0 = 1.0 / a0;
    return {static_cast<float>(b0 * inv_a0), static_cast<float>(b1 * inv_a0), static_cast<float>(b2 * inv_a0),
            static_cast<float>(a1 * inv_a0), static_cast<float>(a2 * inv_a0)};
}

BiquadCoeffs make_peaking_eq(float sr, float freq, float q, float gain_db) {
    if (std::abs(gain_db) < 0.05f) return {};
    const double A     = std::pow(10.0, static_cast<double>(gain_db) / 40.0);
    const double w0    = 2.0 * kPi * static_cast<double>(freq) / static_cast<double>(sr);
    const double cosw0 = std::cos(w0);
    const double sinw0 = std::sin(w0);
    const double alpha = sinw0 / (2.0 * static_cast<double>(q));

    const double b0 = 1.0 + alpha * A;
    const double b1 = -2.0 * cosw0;
    const double b2 = 1.0 - alpha * A;
    const double a0 = 1.0 + alpha / A;
    const double a1 = -2.0 * cosw0;
    const double a2 = 1.0 - alpha / A;
    const double inv_a0 = 1.0 / a0;
    return {static_cast<float>(b0 * inv_a0), static_cast<float>(b1 * inv_a0), static_cast<float>(b2 * inv_a0),
            static_cast<float>(a1 * inv_a0), static_cast<float>(a2 * inv_a0)};
}

BiquadCoeffs make_high_shelf(float sr, float freq, float q, float gain_db) {
    if (std::abs(gain_db) < 0.05f) return {};
    const double A     = std::pow(10.0, static_cast<double>(gain_db) / 40.0);
    const double w0    = 2.0 * kPi * static_cast<double>(freq) / static_cast<double>(sr);
    const double cosw0 = std::cos(w0);
    const double sinw0 = std::sin(w0);
    const double alpha = sinw0 / (2.0 * static_cast<double>(q));
    const double two_sqrt_A_alpha = 2.0 * std::sqrt(A) * alpha;

    const double b0 = A * ((A + 1.0) + (A - 1.0) * cosw0 + two_sqrt_A_alpha);
    const double b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosw0);
    const double b2 = A * ((A + 1.0) + (A - 1.0) * cosw0 - two_sqrt_A_alpha);
    const double a0 = (A + 1.0) - (A - 1.0) * cosw0 + two_sqrt_A_alpha;
    const double a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosw0);
    const double a2 = (A + 1.0) - (A - 1.0) * cosw0 - two_sqrt_A_alpha;
    const double inv_a0 = 1.0 / a0;
    return {static_cast<float>(b0 * inv_a0), static_cast<float>(b1 * inv_a0), static_cast<float>(b2 * inv_a0),
            static_cast<float>(a1 * inv_a0), static_cast<float>(a2 * inv_a0)};
}

} // namespace

void StereoEq3Band::configure(float sample_rate, const StemEqState& st) {
    const bool any_gain = std::abs(st.low_db) >= 0.05f || std::abs(st.mid_db) >= 0.05f || std::abs(st.high_db) >= 0.05f;
    active = st.enabled && any_gain && sample_rate > 1000.0f;
    if (!active) {
        low.c  = {};
        mid.c  = {};
        high.c = {};
        return;
    }
    low.c  = make_low_shelf(sample_rate, 120.0f, 0.707f, std::clamp(st.low_db, -15.0f, 15.0f));
    mid.c  = make_peaking_eq(sample_rate, 1200.0f, 0.90f, std::clamp(st.mid_db, -15.0f, 15.0f));
    high.c = make_high_shelf(sample_rate, 6500.0f, 0.707f, std::clamp(st.high_db, -15.0f, 15.0f));
}

} // namespace stem
