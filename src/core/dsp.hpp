#pragma once

#include "core/types.hpp"

#include <complex>
#include <vector>

namespace midifier {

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

// 1D real STFT matching torch.stft(..., return_complex=True) and midifier_ref.dsp.stft_complex.
ComplexSpectrum stft_1d(
    const std::vector<float>& signal,
    int                       n_fft,
    int                       hop_length,
    const std::vector<float>& window,
    bool                      normalized = false,
    bool                      center     = true,
    bool                      reflect_pad = true);

// 1D overlap-add iSTFT matching torch.istft and midifier_ref.dsp.istft_complex.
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

// Logarithmic filterbank (~84 bins x 1025) matching ADTOF-pytorch.
std::vector<float> madmom_log_filterbank(
    int   sr               = 44100,
    int   n_fft            = 2048,
    int   bands_per_octave = 12,
    float fmin             = 20.0f,
    float fmax             = 20000.0f,
    int*  out_n_bands      = nullptr);

// Compute [T, n_bands] 100-fps logarithmic spectrogram matching ADTOF-pytorch.
std::vector<float> adtof_log_spec(
    const std::vector<float>& mono_audio,
    int                       sr,
    const std::vector<float>& log_fb,
    int                       n_bands,
    int&                      out_frames);

// Measure local fundamental + 2nd-harmonic energy (dB) around a MIDI pitch & onset time.
float narrowband_pitch_energy_db(
    const std::vector<float>& spec_mag,
    int                       n_bins,
    int                       n_frames,
    int                       sr,
    int                       n_fft,
    int                       hop_length,
    int                       midi_pitch,
    double                    onset_sec,
    double                    window_sec = 0.08);

} // namespace midifier
