#pragma once

#include "core/types.hpp"

#include <cstdint>
#include <vector>

namespace stem {

// High-resolution Constant-Q Transform spectrogram (octave-downsampled via PocketFFT).
// Default: 36 bins/octave (3 bins per semitone = 33.3 cents), 7 octaves C1 (MIDI 24) .. B7 (MIDI 107) = 252 bins.
struct CqtResult {
    int                sample_rate      = 44100;
    int                hop_samples      = 512;
    int                bins_per_octave  = 36;
    int                n_octaves        = 7;
    int                min_midi         = 24;   // C1 = 32.703 Hz
    int                n_bins           = 252;  // bins_per_octave * n_octaves
    int                n_frames         = 0;
    double             frame_rate_hz    = 0.0;
    float              tuning_cents     = 0.0f; // Estimated deviation from A=440 Hz (-50..+50 cents)
    // Magnitude matrix [n_frames * n_bins], row-major (frame * n_bins + bin), bin 0 = C1
    std::vector<float> mag;
};

// Compute true multi-octave Constant-Q Transform on mono audio (< 100 ms for a 3-minute song).
CqtResult compute_cqt(
    const std::vector<float>& mono_audio,
    int                       sample_rate     = 44100,
    int                       hop_samples     = 512,
    int                       bins_per_octave = 36,
    int                       n_octaves       = 7,
    int                       min_midi        = 24);

// Estimate global tuning deviation in cents relative to A4 = 440 Hz (-50 .. +50 cents).
float estimate_tuning_cents(const CqtResult& cqt);

// Compute 12-bin normalized Chroma [n_frames * 12] from a CQT (respecting tuning_cents).
// `oct_lo`..`oct_hi` selects octave range (0 = C1..B1, 1 = C2..B2, ..., 6 = C7..B7).
std::vector<float> compute_cqt_chroma(
    const CqtResult& cqt,
    int              oct_lo              = 1,
    int              oct_hi              = 5,
    bool             suppress_2nd_harm   = false);

// Render CQT magnitude matrix into an RGBA8 image (row 0 = top/highest pitch, width <= max_width).
struct CqtImageRgba {
    int                  width        = 0;
    int                  height       = 0;
    double               duration_sec = 0.0;
    float                min_midi     = 24.0f;
    float                max_midi     = 108.0f;
    std::vector<uint8_t> rgba;
};

CqtImageRgba render_cqt_spectrogram_rgba(
    const CqtResult& cqt,
    float            tint_r,
    float            tint_g,
    float            tint_b,
    int              max_width = 1600);

} // namespace stem
