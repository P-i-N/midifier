#pragma once

#include "core/pipeline.hpp"

#include <filesystem>

namespace midifier {

struct ProjectUiState {
    StemKind selected_stem           = StemKind::Piano;
    float    ab_crossfade            = 0.50f; // 0.0 = 100% Audio Stems, 1.0 = 100% SoundFont MIDI
    bool     loop_enabled            = false;
    double   loop_start_sec          = 0.0;
    double   loop_end_sec            = 4.0;
    float    timeline_px_per_sec     = 90.0f;
    float    piano_roll_px_per_sec   = 160.0f;
    float    piano_roll_row_height   = 14.0f;
    bool     show_ghost_notes        = true;
    bool     show_spectrogram        = true;
    bool     show_gated_stems_drawer = false;
    bool     snap_to_grid            = true;
};

struct MidifierProject {
    PipelineSession session;
    ProjectUiState  ui;
};

// Saves a project either as a self-contained single-file `.midifier` binary bundle (`embed_stems = true`,
// packing JSON metadata, cached neural posteriors, user overlays, and float32 stem audio into one file)
// or as a fast workspace JSON + sidecar `<stem>.stems/` WAV directory (`embed_stems = false` or `.json` path).
void save_project(
    const std::filesystem::path& path,
    const MidifierProject&       project,
    bool                         embed_stems = true);

// Auto-detects single-file `MIDFPJ01` `.midifier` bundles vs. JSON + sidecar `.stems/` workspace sessions.
MidifierProject load_project(const std::filesystem::path& path);

} // namespace midifier
