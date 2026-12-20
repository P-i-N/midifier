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
