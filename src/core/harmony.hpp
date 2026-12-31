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

// Fast (<10 ms) single-block chord re-detection strictly inside [start_sec, end_sec] using the
// separated harmonic + bass stems (or fallback_mix) and the song's key / vocabulary context.
ChordEvent redetect_chord_in_range(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const HarmonicAnalysis&                    existing_harmony,
    double                                     start_sec,
    double                                     end_sec,
    int                                        prev_root_pc = -1,
    int                                        next_root_pc = -1);

// Interactive chord block boundary editing & structure helpers.
enum class ChordEdgeKind : int {
    None = 0,
    SharedBoundary, // Shared boundary between chords[idx] (end) and chords[idx + 1] (start)
    FirstStart,     // Outer left edge of chords[0]
    LastEnd,        // Outer right edge of chords.back()
};

// Move a chord block edge (adjusting the contiguous neighbor together for SharedBoundary).
// Returns true if the boundary moved.
bool resize_chord_edge(
    std::vector<ChordEvent>& chords,
    ChordEdgeKind            edge_kind,
    int                      idx,
    double                   new_time_sec,
    double                   max_dur_sec,
    double                   min_dur_sec = 0.10);

// Split chords[idx] into two contiguous blocks at its midpoint (optionally snapping to a beat
// within 12% of the midpoint when beat_grid is provided). Returns true on success.
bool split_chord_in_half(
    std::vector<ChordEvent>& chords,
    int                      idx,
    const BeatGrid*          beat_grid   = nullptr,
    double                   min_dur_sec = 0.10);

// Clear chords[idx] to No Chord ("N") while keeping its [start_sec, end_sec] block span intact.
// Returns true if the block was modified.
bool clear_chord_to_no_chord(std::vector<ChordEvent>& chords, int idx);

// Lookup active chord index / pointer at time `t_sec` (returns -1 / nullptr if none).
// Uses boundary-safe half-open lookup biased slightly forward so exact border seeks always select the clicked chord.
int find_chord_index_at(const std::vector<ChordEvent>& chords, double t_sec);
const ChordEvent* find_chord_at(const std::vector<ChordEvent>& chords, double t_sec);

// Return 12-bit pitch class mask of tones belonging to a ChordEvent (for Piano/Guitar voicing & Auto-Tune chord lock).
uint16_t chord_pitch_mask(const ChordEvent& chord, int transpose_semi = 0);

// Built-in 6-string guitar tuning presets (low string 6 -> high string 1).
enum class GuitarTuning : int {
    Standard     = 0,  // E  A  D  G  B  e
    HalfStepDown = 1,  // Eb Ab Db Gb Bb eb
    FullStepDown = 2,  // D  G  C  F  A  d
    DropD        = 3,  // D  A  D  G  B  e
    DropC        = 4,  // C  G  C  F  A  d
    DADGAD       = 5,  // D  A  D  G  A  d
    OpenD        = 6,  // D  A  D  F# A  d
    OpenG        = 7,  // D  G  D  G  B  d
    OpenE        = 8,  // E  B  E  G# B  e
    OpenA        = 9,  // E  A  E  A  C# e
    OpenC        = 10, // C  G  C  G  C  e
};
inline constexpr int kNumGuitarTunings = 11;

struct GuitarTuningSpec {
    GuitarTuning               id;
    const char*                short_name;   // Compact label for tight combo boxes (e.g. "Open D")
    const char*                display_name; // Full name with notes (e.g. "Open D (D A D F# A d)")
    const char*                notes_label;  // Open string notes (e.g. "D A D F# A d")
    std::array<int, 6>         open_midi;    // MIDI note numbers for open strings 6..1
    std::array<const char*, 6> string_names; // Per-string labels printed under fretboard
    int                        shape_offset; // Semitone offset to map concert chord -> played standard shape (e.g. +1 for Eb Std)
};

const GuitarTuningSpec& guitar_tuning_spec(GuitarTuning tuning);

// Return guitar fretboard voicing for the given tuning (6 strings low..high; -1 = muted, 0 = open, 1..15 = fret).
// When a guitar capo is placed on `capo_fret`, pass `transpose_semi - capo_fret` to get the played shape relative to the capo.
std::array<int, 6> guitar_voicing_for_chord(
    const ChordEvent& chord,
    int               transpose_semi = 0,
    GuitarTuning      tuning         = GuitarTuning::Standard);

// Whole-song guitar capo recommendation maximizing open/ergonomic chord shapes weighted by chord duration.
struct GuitarCapoSuggestion {
    int         capo_fret           = 0;     // 0 = no capo needed, 1..max_capo_fret = suggested fret
    int         open_pct_at_0       = 0;     // duration-weighted % (0..100) open/easy chords with no capo
    int         open_pct_at_capo    = 0;     // duration-weighted % (0..100) open/easy chords with suggested capo
    std::string played_key_label;            // e.g. "G Major" when concert key is Bb Major + Capo 3
    bool        recommended         = false; // true when capo_fret > 0 meaningfully improves playability
};

GuitarCapoSuggestion suggest_guitar_capo(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi = 0,
    int                     max_capo_fret  = 7,
    GuitarTuning            tuning         = GuitarTuning::Standard);

// Whole-song guitar setup recommendation across Standard + Capo (0..max_capo_fret) and
// practical alternate tunings (Eb Standard, D Standard, Drop D).
struct GuitarSetupSuggestion {
    GuitarTuning tuning              = GuitarTuning::Standard;
    int          capo_fret           = 0;
    int          open_pct_at_default = 0;     // % open/easy chords in Standard Capo 0
    int          open_pct_at_setup   = 0;     // % open/easy chords in suggested tuning + capo
    std::string  played_key_label;            // Played chord shapes key (e.g. "G Major")
    bool         recommended         = false; // true when switching capo or tuning meaningfully improves playability
};

GuitarSetupSuggestion suggest_guitar_setup(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi = 0,
    int                     max_capo_fret  = 7);

// Evaluate physical guitar fingering difficulty for a 6-string voicing (0.0 = all open, higher = harder).
double guitar_voicing_difficulty(const std::array<int, 6>& frets);

// Find a musically fitting, easier-to-play guitar chord variation for `chord` under the active transpose,
// capo, and tuning. Returns the simplified ChordEvent (unchanged if already simple or no easier fit exists)
// and optionally sets `*changed_out`.
ChordEvent simplify_chord_for_guitar(
    const ChordEvent&     chord,
    int                   transpose_semi = 0,
    int                   capo_fret      = 0,
    GuitarTuning          tuning         = GuitarTuning::Standard,
    const KeyScaleResult* key_hint       = nullptr,
    bool*                 changed_out    = nullptr);

// Simplify all hard/complex chords across a HarmonicAnalysis in place. Returns count of modified chords.
int simplify_all_chords_for_guitar(
    HarmonicAnalysis& harmony,
    int               transpose_semi = 0,
    int               capo_fret      = 0,
    GuitarTuning      tuning         = GuitarTuning::Standard);

// Synthesize the Chords track into a beat-synced stereo Sine / Triangle audio waveform
// (voice-led close-position chords + root/slash bass + gentle beat articulation).
// Used both for live Chords track playback (muted by default) and as a clean harmonic audio guide for AI covers!
struct ChordSynthOptions {
    ChordSynthWave waveform      = ChordSynthWave::SineTriangle;
    int            transpose_semi = 0;
    bool           beat_pulse    = true;   // Subtle rhythmic re-articulation on beats & downbeats
    float          target_rms_db = -16.0f; // Consistent studio level for playback & AI conditioning
};

std::vector<int> chord_synth_voicing_midi(
    const ChordEvent& chord,
    int               transpose_semi = 0,
    float             prev_centroid  = 62.0f);

StereoBuffer synthesize_chords_track(
    const HarmonicAnalysis&  harmony,
    const BeatGrid&          beat_grid,
    double                   duration_sec,
    int                      sample_rate = 44100,
    const ChordSynthOptions& opts        = {});

// Export readable Chord Chart (Markdown or ChordPro format) aligned by bars & song sections.
void export_chord_chart(
    const std::filesystem::path& path,
    const HarmonicAnalysis&      harmony,
    const BeatGrid&              beat_grid,
    const std::string&           song_title     = "Untitled",
    int                          transpose_semi = 0,
    bool                         chordpro_fmt   = false,
    int                          capo_fret      = 0,
    GuitarTuning                 tuning         = GuitarTuning::Standard,
    bool                         roman_numerals = false);

} // namespace stem
