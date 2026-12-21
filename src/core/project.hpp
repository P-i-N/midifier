#pragma once

#include "core/pipeline.hpp"

#include <filesystem>

namespace stem {

enum class StudioBottomTab : int {
    PitchEditor = 0,
    ChordsScale = 1,
    Spectrogram = 2,
    Export      = 3,
};

struct ProjectUiState {
    StemKind        selected_stem         = StemKind::Vocals;
    float           metronome_volume      = 1.20f;
    bool            loop_enabled          = false;
    double          loop_start_sec        = 0.0;
    double          loop_end_sec          = 4.0;
    float           timeline_px_per_sec   = 90.0f;
    float           bottom_rack_height    = 280.0f;
    bool            show_bottom_rack      = true;
    StudioBottomTab bottom_tab            = StudioBottomTab::ChordsScale;
    bool            show_silent_stems     = false;
    bool            snap_to_grid          = true;
};

struct StemProject {
    StemSession    session;
    ProjectUiState ui;
};

// Saves either a single-file `.stem` binary bundle (`STEMPJ02`, packing JSON metadata + float32 stems)
// or a lightweight `.json` + sidecar `<name>.stems/` WAV folder when `embed_stems == false`.
void save_project(
    const std::filesystem::path& path,
    const StemProject&           project,
    bool                         embed_stems = true);

// Auto-detects `STEMPJ02` `.stem` binary bundles vs JSON workspace sessions.
StemProject load_project(const std::filesystem::path& path);

} // namespace stem
