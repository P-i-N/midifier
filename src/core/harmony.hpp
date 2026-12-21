#pragma once

#include "core/types.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace stem {

// Analyze Chords, Global Key, Scale/Mode (7 modes) & Tuning directly from separated Harmonic + Bass stems
// synchronized to the verified BeatGrid (excluding Drums & Vocals to prevent bleed/vibrato errors).
HarmonicAnalysis analyze_harmony_from_stems(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const BeatGrid&                            beat_grid);

// Lookup active chord at time `t_sec` (returns nullptr if none).
const ChordEvent* find_chord_at(const std::vector<ChordEvent>& chords, double t_sec);

// Return 12-bit pitch class mask of tones belonging to a ChordEvent (for Piano/Guitar voicing & Auto-Tune chord lock).
uint16_t chord_pitch_mask(const ChordEvent& chord, int transpose_semi = 0);

// Return standard guitar fretboard voicing (6 strings low-E..high-E; -1 = muted, 0 = open, 1..15 = fret).
std::array<int, 6> guitar_voicing_for_chord(const ChordEvent& chord, int transpose_semi = 0);

// Export readable Chord Chart (Markdown or ChordPro format) aligned by bars & song sections.
void export_chord_chart(
    const std::filesystem::path& path,
    const HarmonicAnalysis&      harmony,
    const BeatGrid&              beat_grid,
    const std::string&           song_title     = "Untitled",
    int                          transpose_semi = 0,
    bool                         chordpro_fmt   = false);

} // namespace stem
