#pragma once

#include "core/types.hpp"

#include <utility>
#include <vector>

namespace stem {

// DBN-free beat & downbeat peak picking matching CPJKU/beat_this (ISMIR 2024).
struct PickedBeats {
    std::vector<double> beats_sec;
    std::vector<float>  beat_probs;
    std::vector<double> downbeats_sec;
    std::vector<float>  downbeat_probs;
};

PickedBeats pick_beats_and_downbeats_scored(
    const std::vector<float>& beat_logits,
    const std::vector<float>& downbeat_logits,
    double                    fps                 = 50.0,
    double                    beat_threshold      = 0.5,
    double                    downbeat_threshold  = 0.5,
    int                       neighborhood_frames = 7,
    bool                      from_probabilities  = false);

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

// Confidence- and silence-aware tempo grid builder (handles initial silence,
// half-bar echoes, live-band tempo drift, partial transition bars, and half-time bridges).
BeatGrid build_tempo_grid(
    const std::vector<double>& beats_sec,
    const std::vector<float>&  beat_probs,
    const std::vector<double>& downbeats_sec,
    const std::vector<float>&  downbeat_probs,
    double                     duration_sec,
    bool                       dynamic_tempo  = true,
    double                     fallback_bpm   = 120.0,
    const std::vector<float>*  rms_db_50fps   = nullptr,
    double                     rms_fps        = 50.0);

BeatGrid rebuild_grid_metadata(
    BeatGrid grid,
    double   duration_sec,
    bool     dynamic_tempo = true);

void rebuild_grid_from_pivots(
    BeatGrid& grid,
    double    duration_sec,
    bool      dynamic_tempo = true);

bool is_bar_pivot(
    const BeatGrid& grid,
    double          bar_time_sec,
    size_t*         out_pivot_idx = nullptr,
    double          tol_sec       = 0.025);

bool find_shadow_owner_pivot(
    const BeatGrid& grid,
    double          shadow_time_sec,
    size_t&         out_pivot_idx,
    int&            out_bar_offset);

size_t add_or_promote_bar_pivot(
    BeatGrid& grid,
    double    time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

bool remove_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    duration_sec,
    bool      dynamic_tempo = true);

void move_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    new_time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

void adjust_pivot_bpm_from_shadow(
    BeatGrid& grid,
    size_t    pivot_index,
    int       bar_offset,
    double    target_shadow_time_sec,
    double    duration_sec,
    bool      dynamic_tempo = true);

void set_pivot_tempo_and_meter(
    BeatGrid& grid,
    size_t    pivot_index,
    double    bpm,
    int       beats_per_bar,
    int       beat_unit,
    double    duration_sec,
    bool      dynamic_tempo = true);

BeatGrid make_regular_beat_grid(
    double bpm,
    int    beats_per_bar,
    int    beat_unit,
    double first_downbeat_sec,
    double duration_sec);

void set_grid_meter(
    BeatGrid& grid,
    int       beats_per_bar,
    int       beat_unit,
    int       phase_delta   = 0,
    double    duration_sec  = 0.0,
    bool      dynamic_tempo = true);

void scale_grid_tempo(
    BeatGrid& grid,
    double    multiplier,
    double    duration_sec,
    bool      dynamic_tempo = true);

BeatGrid slice_beat_grid(
    const BeatGrid& source_grid,
    double          start_sec,
    double          end_sec,
    bool            dynamic_tempo = true);

// Non-destructive Duck / Fade / Mute region helpers
void normalize_duck_regions(std::vector<DuckRegion>& regions, double max_duration_sec);

// Evaluate smooth raised-cosine ducking gain (0.0 .. 1.0+) at sample time `t_sec`.
float evaluate_duck_gain_at(const std::vector<DuckRegion>& regions, double t_sec);

StereoBuffer apply_duck_regions(
    const StereoBuffer&            src,
    const std::vector<DuckRegion>& regions);

StereoBuffer slice_stereo_buffer(
    const StereoBuffer& src,
    double              start_sec,
    double              end_sec);

} // namespace stem
