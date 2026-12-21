#pragma once

#include "core/types.hpp"

#include <array>
#include <vector>

namespace stem {

// Segment song into musical sections (Intro / Verse / Chorus / Solo / Bridge / Outro)
// using a bar-synchronous Self-Similarity Matrix (chroma + per-stem RMS activity) & checkerboard novelty.
std::vector<SongSection> detect_song_sections(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const BeatGrid&                            beat_grid);

} // namespace stem
