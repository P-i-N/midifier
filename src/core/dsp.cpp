#include "core/dsp.hpp"
#include "core/audio_io.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace midifier {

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

    const pocketfft::shape_t shape_in{static_cast<size_t>(n_fft)};
    const pocketfft::stride_t stride_in{sizeof(float)};
    const pocketfft::stride_t stride_out{sizeof(std::complex<float>)};
    const pocketfft::shape_t axes{0};
    const float scale = normalized ? (1.0f / std::sqrt(static_cast<float>(n_fft))) : 1.0f;

    std::vector<float> frame_buf(static_cast<size_t>(n_fft));
    std::vector<std::complex<float>> fft_out(static_cast<size_t>(n_bins));

    for (int t = 0; t < n_frames; ++t) {
        const size_t start = static_cast<size_t>(t * hop_length);
        for (int k = 0; k < n_fft; ++k) {
            frame_buf[static_cast<size_t>(k)] = padded[start + static_cast<size_t>(k)] * window[static_cast<size_t>(k)];
        }
        pocketfft::r2c(shape_in, stride_in, stride_out, axes, pocketfft::FORWARD, frame_buf.data(), fft_out.data(), scale);
        for (int f = 0; f < n_bins; ++f) {
            const size_t idx = static_cast<size_t>(f * n_frames + t);
            out.real[idx] = fft_out[static_cast<size_t>(f)].real();
            out.imag[idx] = fft_out[static_cast<size_t>(f)].imag();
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

    const pocketfft::shape_t shape_out{static_cast<size_t>(n_fft)};
    const pocketfft::stride_t stride_in{sizeof(std::complex<float>)};
    const pocketfft::stride_t stride_out{sizeof(float)};
    const pocketfft::shape_t axes{0};
    const float scale = normalized ? (1.0f / std::sqrt(static_cast<float>(n_fft))) : (1.0f / static_cast<float>(n_fft));

    std::vector<std::complex<float>> fft_in(static_cast<size_t>(n_bins));
    std::vector<float> time_frame(static_cast<size_t>(n_fft));

    for (int t = 0; t < n_frames; ++t) {
        for (int f = 0; f < n_bins; ++f) {
            const size_t idx = static_cast<size_t>(f * n_frames + t);
            fft_in[static_cast<size_t>(f)] = std::complex<float>(spec.real[idx], spec.imag[idx]);
        }
        pocketfft::c2r(shape_out, stride_in, stride_out, axes, pocketfft::BACKWARD, fft_in.data(), time_frame.data(), scale);
        const int start = t * hop_length;
        for (int k = 0; k < n_fft; ++k) {
            const float w = window[static_cast<size_t>(k)];
            y[static_cast<size_t>(start + k)] += time_frame[static_cast<size_t>(k)] * w;
            norm_env[static_cast<size_t>(start + k)] += w * w;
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

    std::vector<float> out(static_cast<size_t>(out_frames * kMels));
    for (int m = 0; m < kMels; ++m) {
        const float* fb_row = fb.data() + static_cast<size_t>(m * n_bins);
        for (int t = 0; t < out_frames; ++t) {
            double sum = 0.0;
            for (int b = 0; b < n_bins; ++b) {
                sum += static_cast<double>(fb_row[b]) * (static_cast<double>(mag[static_cast<size_t>(b * out_frames + t)]) * inv_win_norm);
            }
            const double val = std::log1p(1000.0 * std::max(0.0, sum));
            out[static_cast<size_t>(t * kMels + m)] = static_cast<float>(val);
        }
    }
    return out;
}

std::vector<float> madmom_log_filterbank(
    int   sr,
    int   n_fft,
    int   bands_per_octave,
    float fmin,
    float fmax,
    int*  out_n_bands) {
    const double factor = std::pow(2.0, 1.0 / static_cast<double>(bands_per_octave));
    std::vector<double> centers;
    for (double f = fmin; f <= static_cast<double>(fmax) * (1.0 + 1e-12); f *= factor) {
        centers.push_back(f);
    }

    const int n_fft_half = n_fft / 2;
    const int n_bins     = n_fft / 2 + 1;
    std::vector<int> unique_bins;
    for (double freq : centers) {
        int best_b = 0;
        double best_d = 1e18;
        for (int b = 0; b < n_fft_half; ++b) {
            const double bf = static_cast<double>(b) * static_cast<double>(sr) / static_cast<double>(n_fft);
            const double d  = std::abs(bf - freq);
            if (d < best_d) {
                best_d = d;
                best_b = b;
            }
        }
        if (unique_bins.empty() || best_b > unique_bins.back()) {
            unique_bins.push_back(best_b);
        }
    }

    const int n_filters = std::max(1, static_cast<int>(unique_bins.size()) - 2);
    if (out_n_bands) *out_n_bands = n_filters;

    std::vector<float> fb(static_cast<size_t>(n_filters * n_bins), 0.0f);
    for (int i = 0; i < n_filters; ++i) {
        const int left   = unique_bins[static_cast<size_t>(i)];
        const int center = unique_bins[static_cast<size_t>(i + 1)];
        const int right  = unique_bins[static_cast<size_t>(i + 2)];
        float* row       = fb.data() + static_cast<size_t>(i * n_bins);

        if (right - left < 2) {
            if (left >= 0 && left < n_fft_half) row[left] = 1.0f;
        } else {
            for (int b = left; b < center; ++b) {
                row[b] = static_cast<float>(b - left) / static_cast<float>(center - left);
            }
            if (center >= 0 && center < n_fft_half) row[center] = 1.0f;
            for (int b = center + 1; b < std::min(right, n_fft_half); ++b) {
                row[b] = static_cast<float>(right - b) / static_cast<float>(right - center);
            }
        }

        double s = 0.0;
        for (int b = 0; b < n_bins; ++b) s += row[b];
        if (s > 0.0) {
            for (int b = 0; b < n_bins; ++b) row[b] = static_cast<float>(row[b] / s);
        }
    }
    return fb;
}

std::vector<float> adtof_log_spec(
    const std::vector<float>& mono_audio,
    int                       sr,
    const std::vector<float>& log_fb,
    int                       n_bands,
    int&                      out_frames) {
    const std::vector<float> sig = (sr == 44100) ? mono_audio : resample_mono(mono_audio, sr, 44100);
    const auto win = periodic_hann_window(2048);
    const ComplexSpectrum spec = stft_1d(sig, 2048, 441, win, /*normalized=*/false, /*center=*/true);
    const std::vector<float> mag = spec.magnitude();

    int bands = n_bands;
    const std::vector<float> fb = log_fb.empty() ? madmom_log_filterbank(44100, 2048, 12, 20.0f, 20000.0f, &bands) : log_fb;
    out_frames = spec.n_frames;
    const int n_bins = spec.n_bins;

    std::vector<float> out(static_cast<size_t>(out_frames * bands));
    for (int m = 0; m < bands; ++m) {
        const float* fb_row = fb.data() + static_cast<size_t>(m * n_bins);
        for (int t = 0; t < out_frames; ++t) {
            double sum = 0.0;
            for (int b = 0; b < n_bins; ++b) {
                sum += static_cast<double>(fb_row[b]) * static_cast<double>(mag[static_cast<size_t>(b * out_frames + t)]);
            }
            out[static_cast<size_t>(t * bands + m)] = static_cast<float>(std::log10(1.0 + std::max(0.0, sum)));
        }
    }
    return out;
}

float narrowband_pitch_energy_db(
    const std::vector<float>& spec_mag,
    int                       n_bins,
    int                       n_frames,
    int                       sr,
    int                       n_fft,
    int                       hop_length,
    int                       midi_pitch,
    double                    onset_sec,
    double                    window_sec) {
    if (n_bins <= 0 || n_frames <= 0) return -120.0f;
    const double f0     = 440.0 * std::pow(2.0, (midi_pitch - 69) / 12.0);
    const double bin_hz = static_cast<double>(sr) / static_cast<double>(n_fft);
    const int t0 = std::clamp(static_cast<int>(std::llround(onset_sec * sr / hop_length)), 0, n_frames - 1);
    const int t1 = std::clamp(static_cast<int>(std::llround((onset_sec + window_sec) * sr / hop_length)), t0 + 1, n_frames);

    double energy = 0.0;
    for (double harm : {1.0, 2.0}) {
        const double fh = f0 * harm;
        if (fh >= sr * 0.5) continue;
        const int cbin = static_cast<int>(std::llround(fh / bin_hz));
        const int lo   = std::max(0, cbin - 2);
        const int hi   = std::min(n_bins, cbin + 3);
        if (hi > lo) {
            double patch_sq = 0.0;
            int count = 0;
            for (int b = lo; b < hi; ++b) {
                for (int t = t0; t < t1; ++t) {
                    const double v = spec_mag[static_cast<size_t>(b * n_frames + t)];
                    patch_sq += v * v;
                    ++count;
                }
            }
            if (count > 0) energy += patch_sq / static_cast<double>(count);
        }
    }
    if (energy <= 1e-14) return -120.0f;
    return std::max(-120.0f, static_cast<float>(10.0 * std::log10(energy)));
}

} // namespace midifier
