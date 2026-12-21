#pragma once

#include "core/types.hpp"

#include <vector>

namespace stem {

// Per-frame resolved pitch-edit evaluation (used both by TD-PSOLA synthesizer and the Melodyne UI curve overlay!)
struct PitchEditCurve {
    std::vector<float> target_midi;      // Desired continuous MIDI pitch per frame (when frames[t].voiced)
    std::vector<float> shift_semitones;  // target_midi[t] - frames[t].midi_semi
    std::vector<float> gain_linear;      // Per-frame amplitude scale from blob gain_db
    std::vector<float> formant_semi;     // Per-frame formant shift in semitones
};

// Resolve the exact continuous pitch target curve from Melodyne blobs + Auto-Tune scale lock.
PitchEditCurve evaluate_pitch_edit_curve(
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony,
    int                     harmony_diatonic_offset = 0);

// Non-destructively synthesize pitch-corrected / Melodyne-edited stereo audio for a stem!
// - Monophonic edits (Auto-Tune / Pitch Blobs / Harmonies): Formant-preserving TD-PSOLA with untouched consonants!
// - Polyphonic whole-stem pitch/fine-tune only: Signalsmith Stretch formant-compensated stereo shift!
StereoBuffer synthesize_pitch_edited_stem(
    const StereoBuffer&     src_stem,
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony);

} // namespace stem
