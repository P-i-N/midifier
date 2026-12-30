#include "core/cqt.hpp"
#include "core/dsp.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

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
    const size_t i_mid_lo = std::min(n_out, static_cast<size_t>((kHalf + 1) / 2));
    const size_t i_mid_hi = (n_in > static_cast<size_t>(kHalf))
                                ? std::min(n_out, (n_in - static_cast<size_t>(kHalf) + 1) / 2)
                                : i_mid_lo;
    auto eval_edge = [&](size_t i) {
        const ptrdiff_t c = static_cast<ptrdiff_t>(i * 2);
        float acc = 0.0f;
        for (int tap = -kHalf; tap <= kHalf; ++tap) {
            const ptrdiff_t idx = c + tap;
            if (idx >= 0 && static_cast<size_t>(idx) < n_in) {
                acc += x[static_cast<size_t>(idx)] * kKernel[static_cast<size_t>(tap + kHalf)];
            }
        }
        out[i] = acc;
    };
    for (size_t i = 0; i < i_mid_lo; ++i) eval_edge(i);
    // Branchless interior loop (auto-vectorizes cleanly!)
    const float* xp = x.data();
    const float* kp = kKernel.data();
    for (size_t i = i_mid_lo; i < i_mid_hi; ++i) {
        const float* base = xp + i * 2 - kHalf;
        float acc = 0.0f;
        for (int tap = 0; tap <= 2 * kHalf; ++tap) {
            acc += base[tap] * kp[tap];
        }
        out[i] = acc;
    }
    for (size_t i = i_mid_hi; i < n_out; ++i) eval_edge(i);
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

// Cached sparse octave kernels so repeated CQT calls never recompute 36x 4096-pt complex FFTs!
std::shared_ptr<const std::vector<SparseKernelRow>> get_cached_octave_kernels(
    int    sr,
    int    n_fft,
    int    bins_per_octave,
    double f_oct_min) {
    const uint64_t f_mhz = static_cast<uint64_t>(std::llround(f_oct_min * 1000.0));
    uint64_t key = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { key ^= v; key *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(sr));
    mix(static_cast<uint64_t>(n_fft));
    mix(static_cast<uint64_t>(bins_per_octave));
    mix(f_mhz);

    static std::mutex cache_mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<SparseKernelRow>>> cache;
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    auto built = std::make_shared<std::vector<SparseKernelRow>>(
        build_octave_kernels(sr, n_fft, bins_per_octave, f_oct_min));
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        cache[key] = built;
    }
    return built;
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

    // Cached sparse spectral kernels for the top octave — reused across all decimated octaves & calls!
    const auto kernels_sp = get_cached_octave_kernels(out.sample_rate, n_fft, out.bins_per_octave, f_top);
    const auto& kernels   = *kernels_sp;
    const int n_spec      = n_fft / 2 + 1;

    std::vector<float> sig = mono_audio;
    double cur_hop         = static_cast<double>(out.hop_samples);

    constexpr int kBatch = 32; // Batched 2D r2c: 1 PocketFFT plan lock per 32 frames + SIMD multi-frame vectorization!
    const int n_batches  = (n_frames + kBatch - 1) / kBatch;

    for (int oct = out.n_octaves - 1; oct >= 0; --oct) {
        const size_t sig_n   = sig.size();
        const float* sig_ptr = sig.data();
        const int    bin_off = oct * out.bins_per_octave;
        const float oct_gain = std::sqrt(static_cast<float>(1 << (out.n_octaves - 1 - oct))) * 0.5f;

#ifdef _OPENMP
#pragma omp parallel if (n_frames >= 64)
#endif
        {
            std::vector<float>               td_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_fft));
            std::vector<std::complex<float>> fd_batch(static_cast<size_t>(kBatch) * static_cast<size_t>(n_spec));
            const pocketfft::stride_t stride_in{static_cast<ptrdiff_t>(n_fft * sizeof(float)), sizeof(float)};
            const pocketfft::stride_t stride_out{static_cast<ptrdiff_t>(n_spec * sizeof(std::complex<float>)), sizeof(std::complex<float>)};
            const pocketfft::shape_t  axes{1};

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int bi = 0; bi < n_batches; ++bi) {
                const int t0  = bi * kBatch;
                const int blk = std::min(kBatch, n_frames - t0);

                for (int i = 0; i < blk; ++i) {
                    const int t = t0 + i;
                    const ptrdiff_t center = static_cast<ptrdiff_t>(std::llround(static_cast<double>(t) * cur_hop));
                    const ptrdiff_t start  = center - (n_fft / 2);
                    float* dst_td          = td_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(n_fft);

                    if (start >= 0 && static_cast<size_t>(start + n_fft) <= sig_n) {
                        std::copy_n(sig_ptr + start, n_fft, dst_td);
                    } else {
                        for (int n = 0; n < n_fft; ++n) {
                            const ptrdiff_t idx = start + n;
                            dst_td[n] = (idx >= 0 && static_cast<size_t>(idx) < sig_n) ? sig_ptr[idx] : 0.0f;
                        }
                    }
                }

                const pocketfft::shape_t shape_2d{static_cast<size_t>(blk), static_cast<size_t>(n_fft)};
                pocketfft::r2c(shape_2d, stride_in, stride_out, axes, pocketfft::FORWARD,
                               td_batch.data(), fd_batch.data(), 1.0f, /*nthreads=*/1);

                for (int i = 0; i < blk; ++i) {
                    const int t = t0 + i;
                    const std::complex<float>* fd_row = fd_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(n_spec);
                    float* dst_row = out.mag.data() + static_cast<size_t>(t * out.n_bins + bin_off);
                    for (int b = 0; b < out.bins_per_octave; ++b) {
                        const auto& row = kernels[static_cast<size_t>(b)];
                        const std::complex<float>* xp = fd_row + row.bin_start;
                        const std::complex<float>* wp = row.weights.data();
                        const int wlen = static_cast<int>(row.weights.size());
                        float acc_re = 0.0f, acc_im = 0.0f;
                        for (int k = 0; k < wlen; ++k) {
                            acc_re += xp[k].real() * wp[k].real() - xp[k].imag() * wp[k].imag();
                            acc_im += xp[k].real() * wp[k].imag() + xp[k].imag() * wp[k].real();
                        }
                        dst_row[b] = std::sqrt(acc_re * acc_re + acc_im * acc_im) * oct_gain;
                    }
                }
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
    const int n_semi_total = cqt.n_octaves * 12;
    std::vector<double> semi_e(static_cast<size_t>(n_semi_total), 0.0);
    std::vector<double> clean_e(static_cast<size_t>(n_semi_total), 0.0);

    for (int t = 0; t < cqt.n_frames; ++t) {
        const float* row = cqt.mag.data() + static_cast<size_t>(t * cqt.n_bins);
        std::fill(semi_e.begin(), semi_e.end(), 0.0);

        // 1. Center-focused & local-peak semitone extraction (prevents loud notes from bleeding
        //    through the Hann mainlobe into +/-1 adjacent semitones, e.g. A -> G# or F# -> F/G!)
        for (int s = 0; s < n_semi_total; ++s) {
            const int cb = std::clamp(s * sub + tuning_shift_bins, 0, cqt.n_bins - 1);
            double e = static_cast<double>(row[cb]);
            if (sub >= 3) {
                const int half = sub / 2;
                for (int d = -half; d <= half; ++d) {
                    if (d == 0) continue;
                    const int bi = cb + d;
                    if (bi > 0 && bi < cqt.n_bins - 1) {
                        const float v = row[bi];
                        // Only adopt an off-center sub-bin if it is a genuine local spectral peak,
                        // NOT a monotonically rising shoulder belonging to an adjacent semitone!
                        if (v >= row[bi - 1] && v >= row[bi + 1]) {
                            e = std::max(e, static_cast<double>(v));
                        }
                    }
                }
            }
            semi_e[static_cast<size_t>(s)] = e;
        }

        // 2. Suppress spectral leakage shoulders on non-peak semitones sitting next to a much louder note
        std::copy(semi_e.begin(), semi_e.end(), clean_e.begin());
        for (int s = 0; s < n_semi_total; ++s) {
            const double cur = semi_e[static_cast<size_t>(s)];
            const double lo  = (s > 0) ? semi_e[static_cast<size_t>(s - 1)] : 0.0;
            const double hi  = (s + 1 < n_semi_total) ? semi_e[static_cast<size_t>(s + 1)] : 0.0;
            const double nbr = std::max(lo, hi);
            if (cur < nbr) {
                const int cb = std::clamp(s * sub + tuning_shift_bins, 1, cqt.n_bins - 2);
                const bool is_local_pk = (row[cb] >= row[cb - 1] && row[cb] >= row[cb + 1]);
                if (!is_local_pk) {
                    // Pure window mainlobe slope from adjacent semitone -> strongly attenuate!
                    clean_e[static_cast<size_t>(s)] = std::max(0.0, cur - 0.30 * nbr) * 0.45;
                } else if (nbr > 2.4 * cur) {
                    clean_e[static_cast<size_t>(s)] = cur * 0.72;
                }
            }
        }

        // 3. Harmonic overtone deconvolution (2nd, 3rd=+19st fifth, 5th=+28st major-3rd!)
        //    Prevents power-chord / distorted guitar overtones from faking major 3rds (Bm -> B7) or 2nds (F#m -> F#sus2).
        std::array<double, 12> acc{};
        const int s_lo = oct_lo * 12;
        const int s_hi = std::min(n_semi_total - 1, (oct_hi + 1) * 12 - 1);
        for (int s = s_lo; s <= s_hi; ++s) {
            double e = clean_e[static_cast<size_t>(s)];
            if (suppress_2nd_harm) {
                if (s >= 12) e = std::max(0.0, e - 0.50 * clean_e[static_cast<size_t>(s - 12)]);
                if (s >= 19) e = std::max(0.0, e - 0.30 * clean_e[static_cast<size_t>(s - 19)]);
            } else {
                // Gentle overtone subtraction for mid/upper octaves while preserving genuine chord tones
                if (s >= 19) e = std::max(0.0, e - 0.20 * clean_e[static_cast<size_t>(s - 19)]);
                if (s >= 28) e = std::max(0.0, e - 0.16 * clean_e[static_cast<size_t>(s - 28)]);
            }
            const int abs_pc = ((cqt.min_midi + s) % 12 + 12) % 12;
            // Balanced log compression (5.0 instead of 12.0 so quiet overtones/noise don't rival fundamentals)
            acc[static_cast<size_t>(abs_pc)] += std::log1p(5.0 * e);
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
