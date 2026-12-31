#pragma once

#include "core/types.hpp"

#include <array>
#include <atomic>
#include <functional>
#include <vector>

namespace stem {

// Piecewise-linear monotonic map between original recording time `t_in` and
// constant-BPM straightened time `t_out`, anchored at every verified beat marker.
struct TimeWarpMap {
    struct Anchor {
        double in_sec  = 0.0;
        double out_sec = 0.0;
    };

    double              target_bpm       = 120.0;
    double              in_duration_sec  = 0.0;
    double              out_duration_sec = 0.0;
    std::vector<Anchor> anchors; // Sorted strictly ascending in both in_sec and out_sec

    bool empty() const { return anchors.size() < 2; }

    // Map straightened timeline position -> original source audio position
    double out_to_in(double out_sec) const;
    // Map original source audio position -> straightened timeline position
    double in_to_out(double in_sec) const;
};

// Build a Beat-Grid Tempo Straightening warp map that places every beat in `grid.beats_sec`
// onto an exact constant-BPM grid (`target_bpm`), preserving any pre-roll before Beat 0.
TimeWarpMap build_tempo_warp_map(
    const BeatGrid& grid,
    double          target_bpm,
    double          in_duration_sec);

// Compute integrated stereo RMS in dBFS (-120 dB for silence).
float compute_stereo_rms_db(const StereoBuffer& buf);

// Build the exact constant-BPM BeatGrid corresponding to the warped audio timeline.
BeatGrid build_straightened_beat_grid(
    const BeatGrid&    original_grid,
    const TimeWarpMap& map);

// Map a list of DuckRegions through a TimeWarpMap (in -> out or out -> in).
std::vector<DuckRegion> warp_duck_regions(
    const std::vector<DuckRegion>& regions,
    const TimeWarpMap&             map,
    bool                           forward_in_to_out = true);

// Time-warp a single stereo buffer using Signalsmith Stretch with exact latency compensation.
StereoBuffer warp_stereo_buffer(
    const StereoBuffer&             src,
    const TimeWarpMap&              map,
    const std::atomic<bool>*        cancel_flag = nullptr,
    std::function<void(float)>      progress_cb = {});

// Phase-locked multi-stem time-warping: processes ALL active stereo stems through a SINGLE
// `2 * N_active` channel SignalsmithStretch instance so inter-stem phase coherence is 100% preserved
// when re-summed in the studio mixer!
std::array<StereoBuffer, kNumStems> warp_stems_phase_locked(
    const std::array<StereoBuffer, kNumStems>& stems,
    const TimeWarpMap&                         map,
    const std::atomic<bool>*                   cancel_flag = nullptr,
    std::function<void(float)>                 progress_cb = {});

// Stem-aware pitch/time-stretch quality profile:
// - Harmonic: high-resolution 5x-overlap phase-locked shift for Bass/Guitars/Keys/Strings (no vocal formant warp)
// - Vocal: 5x-overlap vocal-tuned shift with steady formant base + natural 65% formant preservation
// - Drums: NEVER pitch-shifted! Lossless bypass at 1.0x speed; crisp 60ms/15ms transient stretch when speed != 1.0x
// - FullMix: unseparated polyphonic mix (5x-overlap, 8kHz tonality limit, no vocal formant warp)
enum class PitchTimeProfile : int {
    Harmonic = 0,
    Vocal    = 1,
    Drums    = 2,
    FullMix  = 3,
};

// Offline high-quality speed + pitch + formant processing for stereo audio (export & whole-stem shift).
StereoBuffer pitch_time_process_stereo(
    const StereoBuffer& src,
    float               speed               = 1.0f,
    float               transpose_semitones = 0.0f,
    bool                preserve_formants   = true,
    float               formant_shift_semi  = 0.0f,
    float               formant_base_hz     = 0.0f,
    PitchTimeProfile    profile             = PitchTimeProfile::Harmonic);

} // namespace stem
