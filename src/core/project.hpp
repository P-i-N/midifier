#pragma once

#include "core/pipeline.hpp"

#include <filesystem>

namespace midifier {

struct ProjectUiState {
    StemKind selected_stem           = StemKind::Piano;
    float    ab_crossfade            = 0.50f; // Legacy field kept for backward project compatibility
    float    audio_volume            = 0.85f; // Independent Original Audio bus volume (0.0 .. 1.5)
    float    midi_volume             = 0.85f; // Independent SoundFont MIDI bus volume (0.0 .. 1.5)
    float    metronome_volume        = 1.20f; // Independent Metronome Click volume (0.0 .. 2.5)
    bool     audio_muted             = false;
    bool     midi_muted              = false;
    bool     loop_enabled            = false;
    double   loop_start_sec          = 0.0;
    double   loop_end_sec            = 4.0;
    float    timeline_px_per_sec     = 90.0f;
    float    piano_roll_px_per_sec   = 160.0f;
    float    piano_roll_row_height   = 14.0f;
    float    piano_roll_height       = 300.0f; // User-resizable bottom Piano Roll height (px)
    bool     show_ghost_notes        = true;
    bool     show_spectrogram        = true;
    bool     show_gated_stems_drawer = false;
    bool     snap_to_grid            = true;
    bool     show_piano_roll         = false; // Hidden by default; Track List is primary
    bool     show_inspector          = false; // Hidden by default; toggled via Sliders icon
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
