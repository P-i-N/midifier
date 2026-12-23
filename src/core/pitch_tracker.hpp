#pragma once

#include "core/types.hpp"

#include <vector>

namespace stem {

// Per-frame acoustic cues extracted alongside pYIN F0 for vibrato-resistant note onset/offset decoding.
struct PitchFrameFeatures {
    float rms_db         = -120.0f; // Frame log-RMS energy in dB
    float onset_strength = 0.0f;    // Peak-picked SuperFlux + RMS-dip articulation strength [0..1]
};

// Fast FFT-accelerated pYIN + Viterbi monophonic F0 tracker & Tony-style 3-state HMM note segmenter
// (SuperFlux vibrato-suppressed onset fusion + vibrato-aware center-pitch decomposition + Attack/Stable/Rest HMM).
// Runs at 100 Hz (10 ms hop) across 36 Hz .. 1400 Hz (< 180 ms for a 3-minute vocal or bass stem).
StemPitchTrack analyze_stem_pitch(
    const StereoBuffer& stem_audio,
    float               fmin_hz = 50.0f,
    float               fmax_hz = 1400.0f);

// Re-segment voiced PitchFrames into discrete editable PitchBlobs using the 3-state Attack/Stable/Rest HMM.
// Optional `features` enables SuperFlux + RMS-dip repeated-note articulation splitting and reverb-tail trimming.
std::vector<PitchBlob> segment_pitch_blobs(
    const std::vector<PitchFrame>&         frames,
    double                                 hop_sec,
    int&                                   next_blob_id,
    const std::vector<PitchFrameFeatures>* features = nullptr);

// Interactive Melodyne blob editing operations:
// Split blob `blob_id` cleanly at `split_time_sec` (returns new right-hand blob ID, or -1 if invalid).
int split_pitch_blob(StemPitchTrack& track, int blob_id, double split_time_sec);

// Glue two adjacent blobs into a single continuous blob (returns kept blob ID, or -1 if invalid).
int glue_pitch_blobs(StemPitchTrack& track, int id_a, int id_b);

// Snap a continuous MIDI pitch value to the nearest pitch class present in 12-bit `scale_mask`.
float snap_midi_to_scale_mask(float midi_semi, uint16_t scale_mask);

// Shift a continuous MIDI pitch by `diatonic_steps` inside a 12-bit `scale_mask` (e.g. +2 = diatonic 3rd above).
float shift_midi_diatonic(float midi_semi, int diatonic_steps, uint16_t scale_mask);

} // namespace stem
