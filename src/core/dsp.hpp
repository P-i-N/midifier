#pragma once

#include "core/types.hpp"

#include <complex>
#include <vector>

namespace stem {

struct ComplexSpectrum {
    int n_bins   = 0; // n_fft / 2 + 1
    int n_frames = 0;
    // Planar real and imaginary arrays of shape [n_bins * n_frames], row-major (bin * n_frames + frame)
    std::vector<float> real;
    std::vector<float> imag;

    std::vector<float> magnitude() const;
};

std::vector<float> periodic_hann_window(int window_length);
std::vector<float> rectangular_window(int window_length);

float compute_rms_db(const std::vector<float>& samples, float floor_db = -120.0f);
float compute_rms_db(const StereoBuffer& buf, float floor_db = -120.0f);

// 1D real STFT matching torch.stft(..., return_complex=True).
ComplexSpectrum stft_1d(
    const std::vector<float>& signal,
    int                       n_fft,
    int                       hop_length,
    const std::vector<float>& window,
    bool                      normalized  = false,
    bool                      center      = true,
    bool                      reflect_pad = true);

// 1D overlap-add iSTFT matching torch.istft.
std::vector<float> istft_1d(
    const ComplexSpectrum&    spec,
    int                       n_fft,
    int                       hop_length,
    const std::vector<float>& window,
    int                       target_length = -1,
    bool                      normalized    = false,
    bool                      center        = true);

// Slaney-normalized Mel filterbank [n_mels, n_fft/2 + 1] row-major.
std::vector<float> slaney_mel_filterbank(
    int   sr     = 22050,
    int   n_fft  = 1024,
    int   n_mels = 128,
    float fmin   = 30.0f,
    float fmax   = 11000.0f);

// Compute [T, 128] 50-fps Log-Mel spectrogram matching CPJKU/beat_this (power=1, frame_length norm).
std::vector<float> beat_this_log_mel(
    const std::vector<float>& mono_audio,
    int                       sr,
    const std::vector<float>& mel_fb,
    int&                      out_frames);

// ============================================================================
// Studio 3-Band Biquad EQ & Transparent Soft-Limiter (Real-Time + Offline)
// ============================================================================

struct BiquadCoeffs {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
    float a1 = 0.0f, a2 = 0.0f;
};

struct StereoBiquad {
    BiquadCoeffs c;
    float z1_l = 0.0f, z2_l = 0.0f;
    float z1_r = 0.0f, z2_r = 0.0f;

    void reset() { z1_l = z2_l = z1_r = z2_r = 0.0f; }

    inline void process(float& l, float& r) {
        const float yl = c.b0 * l + z1_l;
        z1_l = c.b1 * l - c.a1 * yl + z2_l;
        z2_l = c.b2 * l - c.a2 * yl;
        l    = yl;

        const float yr = c.b0 * r + z1_r;
        z1_r = c.b1 * r - c.a1 * yr + z2_r;
        z2_r = c.b2 * r - c.a2 * yr;
        r    = yr;
    }
};

struct StereoEq3Band {
    StereoBiquad low;
    StereoBiquad mid;
    StereoBiquad high;
    bool         active = false;

    void configure(float sample_rate, const StemEqState& st);
    void reset() { low.reset(); mid.reset(); high.reset(); }

    inline void process_sample(float& l, float& r) {
        if (!active) return;
        low.process(l, r);
        mid.process(l, r);
        high.process(l, r);
    }
};

// Transparent soft-clip brickwall limiter: 100% linear below 0.85 (-1.4 dBFS), smooth tanh knee up to 0.985.
inline float soft_limit_sample(float x) {
    constexpr float kThresh = 0.85f;
    constexpr float kHead   = 0.135f; // max asymptotic = 0.85 + 0.135 = 0.985
    const float ax = std::abs(x);
    if (ax <= kThresh) return x;
    const float sign = (x >= 0.0f) ? 1.0f : -1.0f;
    return sign * (kThresh + kHead * std::tanh((ax - kThresh) / kHead));
}

} // namespace stem
