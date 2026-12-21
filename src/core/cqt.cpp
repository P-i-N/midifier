#include "core/cqt.hpp"
#include "core/dsp.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

namespace stem {

namespace {

constexpr double kPi    = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

// Clean 2:1 anti-aliasing lowpass decimation (25-tap windowed-sinc FIR)
std::vector<float> decimate_2x(const std::vector<float>& x) {
    if (x.size() < 4) return x;
    constexpr int    kHalf   = 12;
    constexpr double kCutoff = 0.46;
    static const auto kKernel = []() {
        std::array<float, 2 * kHalf + 1> k{};
        double sum = 0.0;
        for (int i = -kHalf; i <= kHalf; ++i) {
            const double sinc = (i == 0) ? 1.0 : std::sin(kPi * kCutoff * i) / (kPi * kCutoff * i);
            const double win  = 0.54 + 0.46 * std::cos(kPi * i / kHalf);
            k[static_cast<size_t>(i + kHalf)] = static_cast<float>(kCutoff * sinc * win);
            sum += k[static_cast<size_t>(i + kHalf)];
        }
        for (float& v : k) v = static_cast<float>(v / sum);
        return k;
    }();

    const size_t n_in  = x.size();
    const size_t n_out = (n_in + 1) / 2;
    std::vector<float> out(n_out, 0.0f);
    for (size_t i = 0; i < n_out; ++i) {
        const ptrdiff_t c = static_cast<ptrdiff_t>(i * 2);
        float acc = 0.0f;
        for (int tap = -kHalf; tap <= kHalf; ++tap) {
            const ptrdiff_t idx = c + tap;
            if (idx >= 0 && static_cast<size_t>(idx) < n_in) {
                acc += x[static_cast<size_t>(idx)] * kKernel[static_cast<size_t>(tap + kHalf)];
            }
        }
        out[i] = acc;
    }
    return out;
}

struct SparseKernelRow {
    int                             bin_start = 0;
    std::vector<std::complex<float>> weights; // Conjugated FFT kernel entries
};

// Build sparse frequency-domain CQT kernels for one octave (`bins_per_octave` bins) at sample rate `sr`.
std::vector<SparseKernelRow> build_octave_kernels(
    int    sr,
    int    n_fft,
    int    bins_per_octave,
    double f_oct_min) {
    const double q_factor = 1.0 / (std::pow(2.0, 1.0 / static_cast<double>(bins_per_octave)) - 1.0);
    const int n_spec      = n_fft / 2 + 1;

    const pocketfft::shape_t  shape_in{static_cast<size_t>(n_fft)};
    const pocketfft::stride_t stride_c{sizeof(std::complex<float>)};
    const pocketfft::shape_t  axes{0};

    std::vector<std::complex<float>> td(static_cast<size_t>(n_fft));
    std::vector<std::complex<float>> fd(static_cast<size_t>(n_fft));

    std::vector<SparseKernelRow> rows(static_cast<size_t>(bins_per_octave));
    for (int b = 0; b < bins_per_octave; ++b) {
        const double fk = f_oct_min * std::pow(2.0, static_cast<double>(b) / static_cast<double>(bins_per_octave));
        int nk = static_cast<int>(std::ceil(q_factor * static_cast<double>(sr) / fk));
        nk     = std::clamp(nk, 16, n_fft);
        const int pad_l = (n_fft - nk) / 2;

        std::fill(td.begin(), td.end(), std::complex<float>(0.0f, 0.0f));
        double win_sum = 0.0;
        for (int n = 0; n < nk; ++n) {
            const double w   = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(nk));
            const double ang = kTwoPi * fk * (static_cast<double>(n) - 0.5 * static_cast<double>(nk)) / static_cast<double>(sr);
            td[static_cast<size_t>(pad_l + n)] = std::complex<float>(
                static_cast<float>(w * std::cos(ang)),
                static_cast<float>(w * std::sin(ang)));
            win_sum += w;
        }
        const float norm = (win_sum > 1e-6) ? static_cast<float>(1.0 / win_sum) : 1.0f;
        for (auto& z : td) z *= norm;

        pocketfft::c2c(shape_in, stride_c, stride_c, axes, pocketfft::FORWARD, td.data(), fd.data(), 1.0f);

        // Keep only non-negligible positive-frequency bins around fk (sparsity ~97%!)
        float peak_mag = 0.0f;
        for (int k = 0; k < n_spec; ++k) peak_mag = std::max(peak_mag, std::abs(fd[static_cast<size_t>(k)]));
        const float thr = peak_mag * 0.008f;

        int lo = n_spec - 1, hi = 0;
        for (int k = 0; k < n_spec; ++k) {
            if (std::abs(fd[static_cast<size_t>(k)]) >= thr) {
                lo = std::min(lo, k);
                hi = std::max(hi, k);
            }
        }
        if (hi < lo) { lo = 0; hi = 0; }

        SparseKernelRow row;
        row.bin_start = lo;
        row.weights.resize(static_cast<size_t>(hi - lo + 1));
        const float inv_nfft = 1.0f / static_cast<float>(n_fft);
        for (int k = lo; k <= hi; ++k) {
            // Conjugate for inner product <X, K> = sum X[k] * conj(K[k]) / N_fft
            row.weights[static_cast<size_t>(k - lo)] = std::conj(fd[static_cast<size_t>(k)]) * inv_nfft;
        }
        rows[static_cast<size_t>(b)] = std::move(row);
    }
    return rows;
}

} // namespace

CqtResult compute_cqt(
    const std::vector<float>& mono_audio,
    int                       sample_rate,
    int                       hop_samples,
    int                       bins_per_octave,
    int                       n_octaves,
    int                       min_midi) {
    CqtResult out;
    out.sample_rate     = sample_rate > 0 ? sample_rate : 44100;
    out.hop_samples     = std::max(64, hop_samples);
    out.bins_per_octave = std::clamp(bins_per_octave, 12, 48);
    out.n_octaves       = std::clamp(n_octaves, 1, 8);
    out.min_midi        = min_midi;
    out.n_bins          = out.bins_per_octave * out.n_octaves;
    out.frame_rate_hz   = static_cast<double>(out.sample_rate) / static_cast<double>(out.hop_samples);
    if (mono_audio.empty()) return out;

    const int n_frames = std::max(1, static_cast<int>((mono_audio.size() + static_cast<size_t>(out.hop_samples) - 1) /
                                                      static_cast<size_t>(out.hop_samples)));
    out.n_frames       = n_frames;
    out.mag.assign(static_cast<size_t>(n_frames * out.n_bins), 0.0f);

    // Top octave starting frequency: min_midi + (n_octaves - 1) * 12
    const double top_midi = static_cast<double>(out.min_midi + (out.n_octaves - 1) * 12);
    const double f_top    = 440.0 * std::pow(2.0, (top_midi - 69.0) / 12.0);
    const double q_factor = 1.0 / (std::pow(2.0, 1.0 / static_cast<double>(out.bins_per_octave)) - 1.0);

    // Choose power-of-2 FFT size large enough for the lowest bin of the top octave
    const int min_nk = static_cast<int>(std::ceil(q_factor * static_cast<double>(out.sample_rate) / f_top));
    int n_fft = 1024;
    while (n_fft < min_nk && n_fft < 8192) n_fft *= 2;

    // Build ONE set of sparse spectral kernels for the top octave — reused across all decimated octaves!
    const auto kernels = build_octave_kernels(out.sample_rate, n_fft, out.bins_per_octave, f_top);
    const int n_spec   = n_fft / 2 + 1;

    const pocketfft::shape_t  shape_r{static_cast<size_t>(n_fft)};
    const pocketfft::stride_t stride_f{sizeof(float)};
    const pocketfft::stride_t stride_c{sizeof(std::complex<float>)};
    const pocketfft::shape_t  axes{0};

    std::vector<float> frame_td(static_cast<size_t>(n_fft));
    std::vector<std::complex<float>> frame_fd(static_cast<size_t>(n_spec));

    std::vector<float> sig = mono_audio;
    double cur_hop         = static_cast<double>(out.hop_samples);

    for (int oct = out.n_octaves - 1; oct >= 0; --oct) {
        const size_t sig_n   = sig.size();
        const int    bin_off = oct * out.bins_per_octave;
        // Scale factor compensates energy normalization across octaves
        const float oct_gain = std::sqrt(static_cast<float>(1 << (out.n_octaves - 1 - oct))) * 0.5f;

        for (int t = 0; t < n_frames; ++t) {
            const ptrdiff_t center = static_cast<ptrdiff_t>(std::llround(static_cast<double>(t) * cur_hop));
            const ptrdiff_t start  = center - (n_fft / 2);

            for (int n = 0; n < n_fft; ++n) {
                const ptrdiff_t idx = start + n;
                frame_td[static_cast<size_t>(n)] =
                    (idx >= 0 && static_cast<size_t>(idx) < sig_n) ? sig[static_cast<size_t>(idx)] : 0.0f;
            }

            pocketfft::r2c(shape_r, stride_f, stride_c, axes, pocketfft::FORWARD, frame_td.data(), frame_fd.data(), 1.0f);

            float* dst_row = out.mag.data() + static_cast<size_t>(t * out.n_bins + bin_off);
            for (int b = 0; b < out.bins_per_octave; ++b) {
                const auto& row = kernels[static_cast<size_t>(b)];
                float acc_re = 0.0f, acc_im = 0.0f;
                const int wlen = static_cast<int>(row.weights.size());
                for (int k = 0; k < wlen; ++k) {
                    const auto& x = frame_fd[static_cast<size_t>(row.bin_start + k)];
                    const auto& w = row.weights[static_cast<size_t>(k)];
                    acc_re += x.real() * w.real() - x.imag() * w.imag();
                    acc_im += x.real() * w.imag() + x.imag() * w.real();
                }
                dst_row[b] = std::hypot(acc_re, acc_im) * oct_gain;
            }
        }

        if (oct > 0) {
            sig = decimate_2x(sig);
            cur_hop *= 0.5;
        }
    }

    out.tuning_cents = estimate_tuning_cents(out);
    return out;
}

float estimate_tuning_cents(const CqtResult& cqt) {
    if (cqt.n_frames <= 0 || cqt.n_bins <= 0 || cqt.bins_per_octave < 24) return 0.0f;
    const int sub = cqt.bins_per_octave / 12; // e.g. 3 bins per semitone
    if (sub < 2) return 0.0f;

    // Average spectrum across time in musical mid-range (octaves 1..5)
    const int b_lo = std::clamp(1 * cqt.bins_per_octave, 1, cqt.n_bins - 2);
    const int b_hi = std::clamp(5 * cqt.bins_per_octave, b_lo + 1, cqt.n_bins - 2);
    std::vector<double> mean_spec(static_cast<size_t>(cqt.n_bins), 0.0);
    for (int t = 0; t < cqt.n_frames; ++t) {
        const float* row = cqt.mag.data() + static_cast<size_t>(t * cqt.n_bins);
        for (int b = b_lo; b <= b_hi; ++b) mean_spec[static_cast<size_t>(b)] += row[b];
    }

    double sum_cos = 0.0, sum_sin = 0.0;
    for (int b = b_lo + 1; b < b_hi; ++b) {
        const double y0 = mean_spec[static_cast<size_t>(b - 1)];
        const double y1 = mean_spec[static_cast<size_t>(b)];
        const double y2 = mean_spec[static_cast<size_t>(b + 1)];
        if (y1 > y0 && y1 >= y2 && y1 > 1e-6) {
            const double denom = (y0 - 2.0 * y1 + y2);
            const double delta = (std::abs(denom) > 1e-12) ? std::clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) : 0.0;
            const double exact_semi = (static_cast<double>(b) + delta) / static_cast<double>(sub);
            const double frac_semi  = exact_semi - std::round(exact_semi); // [-0.5, +0.5] semitones
            const double ang        = kTwoPi * frac_semi;
            sum_cos += y1 * std::cos(ang);
            sum_sin += y1 * std::sin(ang);
        }
    }
    if (std::hypot(sum_cos, sum_sin) < 1e-6) return 0.0f;
    const double ang = std::atan2(sum_sin, sum_cos);
    return static_cast<float>(std::clamp((ang / kTwoPi) * 100.0, -50.0, 50.0));
}

std::vector<float> compute_cqt_chroma(
    const CqtResult& cqt,
    int              oct_lo,
    int              oct_hi,
    bool             suppress_2nd_harm) {
    if (cqt.n_frames <= 0 || cqt.n_bins <= 0) return {};
    const int sub = std::max(1, cqt.bins_per_octave / 12);
    const int tuning_shift_bins = static_cast<int>(std::llround((cqt.tuning_cents / 100.0) * static_cast<double>(sub)));

    oct_lo = std::clamp(oct_lo, 0, cqt.n_octaves - 1);
    oct_hi = std::clamp(oct_hi, oct_lo, cqt.n_octaves - 1);

    std::vector<float> chroma(static_cast<size_t>(cqt.n_frames * 12), 0.0f);
    for (int t = 0; t < cqt.n_frames; ++t) {
        const float* row = cqt.mag.data() + static_cast<size_t>(t * cqt.n_bins);
        std::array<double, 12> acc{};

        for (int oct = oct_lo; oct <= oct_hi; ++oct) {
            for (int pc = 0; pc < 12; ++pc) {
                const int center_b = oct * cqt.bins_per_octave + pc * sub + tuning_shift_bins;
                // Take peak energy across the semitone's sub-bins (center ± floor(sub/2))
                const int half = sub / 2;
                double e = 0.0;
                for (int d = -half; d <= half; ++d) {
                    const int bi = std::clamp(center_b + d, 0, cqt.n_bins - 1);
                    e = std::max(e, static_cast<double>(row[bi]));
                }
                if (suppress_2nd_harm && oct > oct_lo) {
                    // Attenuate octave-above 2nd harmonic if the fundamental 1 octave below is strong
                    const int fund_b = std::clamp(center_b - cqt.bins_per_octave, 0, cqt.n_bins - 1);
                    e = std::max(0.0, e - 0.45 * static_cast<double>(row[fund_b]));
                }
                const int abs_pc = ((cqt.min_midi + pc) % 12 + 12) % 12;
                acc[static_cast<size_t>(abs_pc)] += std::log1p(12.0 * e);
            }
        }

        double norm_sq = 0.0;
        for (double v : acc) norm_sq += v * v;
        const double inv = (norm_sq > 1e-12) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
        float* dst = chroma.data() + static_cast<size_t>(t * 12);
        for (int pc = 0; pc < 12; ++pc) {
            dst[pc] = static_cast<float>(acc[static_cast<size_t>(pc)] * inv);
        }
    }
    return chroma;
}

CqtImageRgba render_cqt_spectrogram_rgba(
    const CqtResult& cqt,
    float            tint_r,
    float            tint_g,
    float            tint_b,
    int              max_width) {
    CqtImageRgba img;
    if (cqt.n_frames <= 0 || cqt.n_bins <= 0) return img;

    const int out_w  = std::clamp(cqt.n_frames, 1, std::max(64, max_width));
    const int out_h  = cqt.n_bins;
    img.width        = out_w;
    img.height       = out_h;
    img.min_midi     = static_cast<float>(cqt.min_midi);
    img.max_midi     = static_cast<float>(cqt.min_midi + cqt.n_octaves * 12);
    img.duration_sec = (cqt.frame_rate_hz > 0.0) ? (static_cast<double>(cqt.n_frames) / cqt.frame_rate_hz) : 0.0;
    img.rgba.resize(static_cast<size_t>(out_w * out_h * 4), 0);

    std::vector<float> db_grid(static_cast<size_t>(out_w * out_h), -90.0f);
    float max_db = -90.0f;

    for (int y = 0; y < out_h; ++y) {
        const int bin = (out_h - 1) - y; // row 0 = highest frequency
        for (int x = 0; x < out_w; ++x) {
            const int t0 = (x * cqt.n_frames) / out_w;
            const int t1 = std::max(t0 + 1, ((x + 1) * cqt.n_frames) / out_w);
            float pk = 0.0f;
            for (int t = t0; t < t1; ++t) {
                pk = std::max(pk, cqt.mag[static_cast<size_t>(t * cqt.n_bins + bin)]);
            }
            const float db = 20.0f * std::log10(pk + 1e-6f);
            db_grid[static_cast<size_t>(y * out_w + x)] = db;
            max_db = std::max(max_db, db);
        }
    }

    const float floor_db = max_db - 56.0f;
    const float inv_span = 1.0f / std::max(1.0f, max_db - floor_db);

    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float norm = std::clamp((db_grid[static_cast<size_t>(y * out_w + x)] - floor_db) * inv_span, 0.0f, 1.0f);
            // High-contrast studio spectrogram ramp: deep background -> stem tint -> incandescent hot core
            const float c2   = norm * norm;
            const float hot  = std::pow(norm, 3.6f);
            const float r    = std::clamp(0.04f + c2 * (0.28f + 0.88f * tint_r) + hot * 0.62f, 0.0f, 1.0f);
            const float g    = std::clamp(0.05f + c2 * (0.22f + 0.88f * tint_g) + hot * 0.58f, 0.0f, 1.0f);
            const float b    = std::clamp(0.08f + c2 * (0.34f + 0.88f * tint_b) + hot * 0.42f, 0.0f, 1.0f);
            const size_t p   = static_cast<size_t>((y * out_w + x) * 4);
            img.rgba[p + 0]  = static_cast<uint8_t>(std::lround(r * 255.0f));
            img.rgba[p + 1]  = static_cast<uint8_t>(std::lround(g * 255.0f));
            img.rgba[p + 2]  = static_cast<uint8_t>(std::lround(b * 255.0f));
            img.rgba[p + 3]  = 255;
        }
    }
    return img;
}

} // namespace stem
