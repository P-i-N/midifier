#pragma once

#include "core/pipeline.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace stem {

enum class StudioBottomTab : int {
    PitchEditor = 0,
    ChordsScale = 1,
    Spectrogram = 2,
    Export      = 3,
};

struct ProjectUiState {
    WorkflowStage   view_stage            = WorkflowStage::Empty;
    StemKind        selected_stem         = StemKind::Vocals;
    double          playhead_sec          = 0.0;
    bool            metronome_enabled     = false;
    float           metronome_volume      = 1.20f;
    bool            loop_enabled          = false;
    double          loop_start_sec        = 0.0;
    double          loop_end_sec          = 4.0;
    bool            follow_playhead       = true;
    int             snap_grid_div         = 2; // 0=Off, 1=Bar, 2=Beat, 3=HalfBeat, 4=QuarterBeat
    float           beat_view_px_per_sec  = 90.0f;
    float           beat_view_scroll_s    = 0.0f;
    float           timeline_px_per_sec   = 90.0f;
    float           timeline_scroll_s     = 0.0f;
    int             selected_pivot_index  = 0;
    int             timeline_tool         = 0; // 0=Seek, 1=Duck
    float           duck_paint_gain_db    = -96.0f;
    float           duck_paint_fade_ms    = 35.0f;
    float           bottom_rack_height    = 280.0f;
    bool            show_bottom_rack      = true;
    StudioBottomTab bottom_tab            = StudioBottomTab::ChordsScale;
    bool            show_silent_stems     = false;
    bool            snap_to_grid          = true;
    int             pitch_tool            = 0; // 0=Select, 1=Split
    float           pitch_view_center_midi = 64.0f;
    float           pitch_row_height_px   = 14.0f;
    int             separator_model_mode  = 0;
    int             separation_speed_mode = 1;
    bool            auto_prune_silent     = true;
    uint16_t        stem_decode_mask      = kStemMaskDefault10;
    int             export_preset         = static_cast<int>(ExportPreset::Karaoke);
    int             export_format         = static_cast<int>(ExportFormat::Wav24);
    bool            export_include_silent    = false;
    bool            export_bake_fx           = true;
    bool            save_embed_stems         = true;
    int             guitar_capo_fret         = 0;    // 0 = no capo, 1..11 = capo fret
    int             guitar_tuning            = 0;    // GuitarTuning enum index (0 = Standard, 6 = Open D, etc.)
    bool            show_guitar_chords_track = true; // Show guitar diagrams directly below CHORDS track
};

struct StemProject {
    StemSession    session;
    ProjectUiState ui;
};

struct AppWindowState {
    int  x         = 0;
    int  y         = 0;
    int  width     = 1540;
    int  height    = 920;
    bool has_pos   = false;
    bool maximized = false;
};

struct LastSessionState {
    bool                  has_session = false;
    std::filesystem::path current_project_path;
    std::string           audio_cache_id;
    AppWindowState        window;
    StemProject           project;
};

// Saves either a single-file `.stem` binary bundle (`STEMPJ02`, packing JSON metadata + float32 stems + pitch frames)
// or a lightweight `.json` + sidecar `<name>.stems/` WAV folder when `embed_stems == false`.
void save_project(
    const std::filesystem::path& path,
    const StemProject&           project,
    bool                         embed_stems = true);

// Auto-detects `STEMPJ02` `.stem` binary bundles (v2 & v3) vs JSON workspace sessions.
StemProject load_project(const std::filesystem::path& path);

// Returns platform-appropriate persistent state directory (`$STEM_STATE_DIR`, `$XDG_CONFIG_HOME/stem`,
// `$HOME/.config/stem`, or `%APPDATA%/stem`).
std::filesystem::path default_app_state_dir();

// Fast, split-cache crash-resilient persistence for remembering the app's last state across launches:
// - Immutable audio stems & pitch frames live under `<state_dir>/audio_cache/` keyed by `audio_cache_id`.
// - Lightweight JSON state (`<state_dir>/last_state.json`) is written atomically (< 1 ms) on edits & exit.
void save_audio_cache(
    const std::filesystem::path& state_dir,
    const std::string&           audio_cache_id,
    const StemSession&           session);

void save_pitch_frames_cache(
    const std::filesystem::path& state_dir,
    const std::string&           audio_cache_id,
    StemKind                     stem,
    const StemPitchTrack&        pitch_track);

// Serializes the lightweight last-state JSON string (useful for dirty-checking before writing).
std::string serialize_last_state_json_string(const LastSessionState& state);

// Atomically writes `<state_dir>/last_state.json` via temporary file + rename.
void write_last_state_json_atomic(
    const std::filesystem::path& state_dir,
    const std::string&           json_payload);

// Fast pre-window read of saved window geometry only (avoids loading audio before SDL window creation).
std::optional<AppWindowState> load_last_window_state(const std::filesystem::path& state_dir);

// Loads saved UI preferences and (when `load_audio_session == true` and available) full audio + stems + edits.
// Returns std::nullopt if no state file exists or if the file is unreadable/corrupt.
std::optional<LastSessionState> load_last_state(
    const std::filesystem::path& state_dir,
    bool                         load_audio_session = true,
    std::string*                 out_warning        = nullptr);

} // namespace stem
