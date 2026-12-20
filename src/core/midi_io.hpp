#pragma once

#include "core/types.hpp"

#include <filesystem>
#include <vector>

namespace midifier {

inline constexpr int kDefaultTpqn = 480;

// Write a multi-track Standard MIDI File (Type 1) with Track 0 Tempo/TimeSignature map,
// RPN 0,0 pitch-bend sensitivity setup, Channel 10 drums, and overlap-safe note scheduling.
void write_smf_type1(
    const std::filesystem::path&      output_path,
    const BeatGrid&                   beat_grid,
    const std::vector<MidiTrackData>& tracks,
    int                               tpqn                 = kDefaultTpqn,
    bool                              include_empty_tracks = false);

} // namespace midifier
