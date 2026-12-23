#pragma once

#include "core/types.hpp"

#include <atomic>
#include <vector>

namespace stem {

// Per-frame resolved pitch-edit evaluation (used both by pitch synthesizer and the Melodyne UI curve overlay!)
struct PitchEditCurve {
    std::vector<float> target_midi;      // Desired continuous MIDI pitch per frame (when frames[t].voiced)
    std::vector<float> shift_semitones;  // target_midi[t] - frames[t].midi_semi
    std::vector<float> gain_linear;      // Per-frame amplitude scale from blob gain_db
    std::vector<float> formant_semi;     // Per-frame formant shift in semitones
};

// Resolve the exact continuous pitch target curve from Melodyne blobs + Auto-Tune scale lock in O(N + B).
PitchEditCurve evaluate_pitch_edit_curve(
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony,
    int                     harmony_diatonic_offset = 0);

// Non-destructively synthesize pitch-corrected / Melodyne-edited stereo audio for a stem!
// Uses multi-threaded parallel span synthesis with per-span minimal buffer slicing and optional cooperative cancellation.
StereoBuffer synthesize_pitch_edited_stem(
    const StereoBuffer&      src_stem,
    const StemPitchTrack&    track,
    const HarmonicAnalysis&  harmony,
    const std::atomic<bool>* cancel_flag = nullptr);

// Ultra-fast (< 5 ms) incremental dirty-region patch for local single-note or group blob edits.
// Re-synthesizes ONLY `[dirty_t0 - pad, dirty_t1 + pad]` into `io_edited_stem` in-place (preserving the rest
// of the already-rendered stem untouched). Falls back cleanly to full synthesis if `io_edited_stem` is empty/mismatched.
bool patch_pitch_edited_stem(
    const StereoBuffer&      src_stem,
    StereoBuffer&            io_edited_stem,
    const StemPitchTrack&    track,
    const HarmonicAnalysis&  harmony,
    double                   dirty_t0_sec,
    double                   dirty_t1_sec,
    const std::atomic<bool>* cancel_flag = nullptr);

} // namespace stem
