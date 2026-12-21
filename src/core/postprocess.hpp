#pragma once

#include "core/types.hpp"

#include <array>
#include <utility>
#include <vector>

namespace midifier {

// DBN-free beat & downbeat peak picking matching CPJKU/beat_this (ISMIR 2024).
std::pair<std::vector<double>, std::vector<double>> pick_beats_and_downbeats(
    const std::vector<float>& beat_logits,
    const std::vector<float>& downbeat_logits,
    double                    fps                 = 50.0,
    double                    beat_threshold      = 0.5,
    double                    downbeat_threshold  = 0.5,
    int                       neighborhood_frames = 7,
    bool                      from_probabilities  = false);

BeatGrid build_tempo_grid(
    const std::vector<double>& beats_sec,
    const std::vector<double>& downbeats_sec,
    double                     duration_sec,
    bool                       dynamic_tempo = true,
    double                     fallback_bpm  = 120.0);

// Interactive BeatGrid editing utilities (Stage 1 Beat & Trim Pivot + Shadow model)
BeatGrid rebuild_grid_metadata(
    BeatGrid grid,
    double   duration_sec,
    bool     dynamic_tempo = true);

// Regenerate shadow bar markers (`downbeats_sec`), evenly subdivided `beats_sec`, and clean `tempo_segments`
// strictly from `grid.bar_pivots` (each pivot owns its own BPM & metrum up until the next pivot).
void rebuild_grid_from_pivots(
    BeatGrid& grid,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Test whether `bar_time_sec` coincides with a user Pivot bar (vs. a generated Shadow bar).
bool is_bar_pivot(
    const BeatGrid& grid,
    double          bar_time_sec,
    size_t*         out_pivot_idx = nullptr,
    double          tol_sec       = 0.025);

// Resolve which pivot owns a given shadow bar timestamp and its non-zero bar offset `k` from that pivot
// (`k >= 1` for forward shadows, `k <= -1` for lead-in shadows before Pivot 0).
bool find_shadow_owner_pivot(
    const BeatGrid& grid,
    double          shadow_time_sec,
    size_t&         out_pivot_idx,
    int&            out_bar_offset);

// Add a new Pivot bar (or promote an existing Shadow bar to a Pivot), inheriting the owning pivot's BPM & metrum.
// Returns the index of the pivot inside `grid.bar_pivots`.
size_t add_or_promote_bar_pivot(
    BeatGrid& grid,
    double    time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Remove a Pivot bar (refuses if it is the sole remaining pivot) so the previous pivot's shadows take over.
bool remove_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Move `bar_pivots[pivot_index].time_sec` to `new_time_sec`, offsetting all of its generated shadows up to the next pivot.
void move_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    new_time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Adjust the BPM of `bar_pivots[pivot_index]` so its `bar_offset`-th shadow bar lands at `target_shadow_time_sec`.
void adjust_pivot_bpm_from_shadow(
    BeatGrid& grid,
    size_t    pivot_index,
    int       bar_offset,
    double    target_shadow_time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Update a specific pivot's BPM and/or metrum and regenerate its shadow bars.
void set_pivot_tempo_and_meter(
    BeatGrid& grid,
    size_t    pivot_index,
    double    bpm,
    int       beats_per_bar,
    int       beat_unit,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Legacy beat-level ripple move (kept for compatibility; updates pivots when bar_pivots_sec is populated).
void ripple_move_beat_marker(
    BeatGrid& grid,
    size_t    beat_index,
    double    new_time_sec,
    double    duration_sec,
    bool      stretch_tempo = false,
    bool      dynamic_tempo = true);

// Build a regular beat & downbeat grid from explicit BPM, time signature, and bar-1 anchor.
BeatGrid make_regular_beat_grid(
    double bpm,
    int    beats_per_bar,
    int    beat_unit,
    double first_downbeat_sec,
    double duration_sec);

// Update meter (beats_per_bar / beat_unit) and/or shift which beat is Bar 1 by `phase_delta` beats.
void set_grid_meter(
    BeatGrid& grid,
    int       beats_per_bar,
    int       beat_unit,
    int       phase_delta   = 0,
    double    duration_sec  = 0.0,
    bool      dynamic_tempo = true);

// Double (2.0) or halve (0.5) detected tempo while preserving downbeat anchor.
void scale_grid_tempo(
    BeatGrid& grid,
    double    multiplier,
    double    duration_sec,
    bool      dynamic_tempo = true);

// Slice and shift a BeatGrid from source timeline [start_sec, end_sec] into trimmed [0, end-start].
BeatGrid slice_beat_grid(
    const BeatGrid& source_grid,
    double          start_sec,
    double          end_sec,
    bool            dynamic_tempo = true);

// Silence-region normalization & smooth zeroing helpers (Stage 2 Stem editing)
void normalize_silence_regions(std::vector<TimeRange>& regions, double max_duration_sec);

StereoBuffer apply_silence_regions(
    const StereoBuffer&           src,
    const std::vector<TimeRange>& regions,
    double                        fade_ms = 3.0);

StereoBuffer slice_stereo_buffer(
    const StereoBuffer& src,
    double              start_sec,
    double              end_sec);

// Decode Basic Pitch [T, 88] onset/frame and [T, 264] contour posteriors into notes + pitch bends.
std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> decode_basic_pitch_posteriors(
    const std::vector<float>& onset_post,
    const std::vector<float>& frame_post,
    const std::vector<float>& contour_post,
    int                       n_frames,
    double                    frame_rate_hz,
    float                     onset_threshold            = 0.50f,
    float                     frame_threshold            = 0.30f,
    float                     min_duration_ms            = 40.0f,
    bool                      extract_pitch_bends        = true,
    int                       pitch_bend_range_semitones = 2);

// Decode OpenVPI SOME [T, 128] pitch probs & [T] note boundary posteriors into vocal/monophonic notes + pitch bends.
std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> decode_some_posteriors(
    const std::vector<float>& probs_t_128,
    const std::vector<float>& bounds_t,
    int                       n_frames,
    double                    frame_rate_hz,
    float                     onset_threshold            = 0.50f,
    float                     frame_threshold            = 0.30f,
    float                     min_duration_ms            = 40.0f,
    bool                      extract_pitch_bends        = true,
    int                       pitch_bend_range_semitones = 2,
    const StereoBuffer*       stem_audio                 = nullptr);

// Decode ADTOF [T, 5] drum probabilities into GM Channel 10 notes with stem-RMS velocity
// and spectral Crash/Ride (49/51), Open/Closed HH (46/42), & High/Mid/Low Tom (48/45/41) splitting.
std::vector<NoteEvent> decode_adtof_activations(
    const std::vector<float>&        class_probs,
    int                              n_frames,
    const StereoBuffer&              drum_audio,
    double                           fps        = 100.0,
    const std::array<float, 5>&      thresholds = {0.22f, 0.24f, 0.32f, 0.22f, 0.30f});

std::vector<NoteEvent> heal_and_filter_notes(
    const std::vector<NoteEvent>& notes,
    float                         min_duration_ms = 40.0f,
    int                           min_velocity    = 18,
    float                         gap_heal_ms     = 25.0f,
    bool                          mono_priority   = false,
    bool                          is_drums        = false);

std::array<std::vector<NoteEvent>, kNumStems> suppress_cross_stem_bleed(
    const std::array<std::vector<NoteEvent>, kNumStems>& tracks_notes,
    const std::array<StereoBuffer, kNumStems>&           stems_audio,
    float                                                margin_db           = 12.0f,
    double                                               onset_tolerance_sec = 0.030);

std::vector<NoteEvent> soft_quantize_notes(
    const std::vector<NoteEvent>& notes,
    const BeatGrid&               beat_grid,
    const std::string&            subdivision = "1/16",
    float                         strength    = 0.65f,
    bool                          is_drums    = false);

std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> resolve_track_notes(
    const RawTrackTranscription& raw_tx,
    const TrackCleanupParams&    params,
    const BeatGrid&              beat_grid,
    const UserEditOverlay*       overlay    = nullptr,
    const StereoBuffer*          stem_audio = nullptr);

} // namespace midifier
