#pragma once

#include "core/pipeline.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace stem {

struct ProjectUiState {
    WorkflowStage   view_stage               = WorkflowStage::Empty;
    StemKind        selected_stem            = StemKind::Vocals;
    double          playhead_sec             = 0.0;
    bool            metronome_enabled        = false;
    float           metronome_volume         = 1.20f;
    int             metronome_count_in_bars  = 0;
    bool            loop_enabled             = false;
    double          loop_start_sec           = 0.0;
    double          loop_end_sec             = 4.0;
    bool            follow_playhead          = true;
    int             snap_grid_div            = 2; // 0=Off, 1=Bar, 2=Beat, 3=HalfBeat, 4=QuarterBeat
    float           beat_view_px_per_sec     = 90.0f;
    float           beat_view_scroll_s       = 0.0f;
    float           timeline_px_per_sec      = 90.0f;
    float           timeline_scroll_s        = 0.0f;
    int             selected_pivot_index     = 0;
    int             timeline_tool            = 0; // 0=Seek, 1=Duck
    float           duck_paint_gain_db       = -96.0f;
    float           duck_paint_fade_ms       = 35.0f;
    bool            show_silent_stems        = false;
    bool            snap_to_grid             = true;
    int             separator_model_mode     = 0;
    int             separation_speed_mode    = 1;
    bool            auto_prune_silent        = true;
    uint16_t        stem_decode_mask         = kStemMaskDefault10;
    int             export_preset            = static_cast<int>(ExportPreset::CustomMix);
    int             export_format            = static_cast<int>(ExportFormat::Wav24);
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

// Saves either a single-file `.stem` binary bundle (`STEMPJ02`, packing JSON metadata + float32 stems)
// or a lightweight `.json` + sidecar `<name>.stems/` WAV folder when `embed_stems == false`.
void save_project(
    const std::filesystem::path& path,
    const StemProject&           project,
    bool                         embed_stems = true);

// Optional progress callback for asynchronous project / backup / last-state loading.
// `progress` is in [0.0, 1.0].
using ProjectLoadProgressCallback =
    std::function<void(float progress, const std::string& stage, const std::string& detail)>;

// Auto-detects `STEMPJ02` `.stem` binary bundles (v2 & legacy v3) vs JSON workspace sessions.
StemProject load_project(
    const std::filesystem::path&       path,
    const ProjectLoadProgressCallback& progress_cb = {},
    const std::atomic<bool>*           cancel_flag = nullptr);

// Returns platform-appropriate persistent state directory (`$STEM_STATE_DIR`, `$XDG_CONFIG_HOME/stem`,
// `$HOME/.config/stem`, or `%APPDATA%/stem`).
std::filesystem::path default_app_state_dir();

// Fast, split-cache crash-resilient persistence for remembering the app's last state across launches:
// - Immutable audio stems live under `<state_dir>/audio_cache/` keyed by `audio_cache_id`.
// - Lightweight JSON state (`<state_dir>/last_state.json`) is written atomically (< 1 ms) on edits & exit.
void save_audio_cache(
    const std::filesystem::path& state_dir,
    const std::string&           audio_cache_id,
    const StemSession&           session);

// Serializes the lightweight last-state JSON string (useful for dirty-checking before writing).
std::string serialize_last_state_json_string(const LastSessionState& state);
// Zero-copy overload taking `StemProject` by const reference (avoids copying multi-GB PCM stems).
std::string serialize_last_state_json_string(
    const StemProject&           project,
    bool                         has_session,
    const std::filesystem::path& current_project_path,
    const std::string&           audio_cache_id,
    const AppWindowState&        window);

// Atomically writes `<state_dir>/last_state.json` via temporary file + rename.
void write_last_state_json_atomic(
    const std::filesystem::path& state_dir,
    const std::string&           json_payload);

// Fast pre-window read of saved window geometry only (avoids loading audio before SDL window creation).
std::optional<AppWindowState> load_last_window_state(const std::filesystem::path& state_dir);

// Loads saved UI preferences and (when `load_audio_session == true` and available) full audio + stems + edits.
// Returns std::nullopt if no state file exists or if the file is unreadable/corrupt.
std::optional<LastSessionState> load_last_state(
    const std::filesystem::path&       state_dir,
    bool                               load_audio_session = true,
    std::string*                       out_warning        = nullptr,
    const ProjectLoadProgressCallback& progress_cb        = {},
    const std::atomic<bool>*           cancel_flag        = nullptr);

// ============================================================================
// Automatic Per-Song Backup Library (`~/.stem/<song_name>/`)
// ============================================================================
struct SongBackupSummary {
    std::filesystem::path dir_path;
    std::string           folder_name;
    std::string           song_name;
    std::filesystem::path original_source_path;
    WorkflowStage         stage            = WorkflowStage::BeatSetup;
    double                duration_sec     = 0.0;
    double                bpm              = 0.0;
    int                   beats_per_bar    = 4;
    int                   beat_unit        = 4;
    std::string           key_label;
    int                   stem_count       = 0;
    int64_t               updated_at_epoch = 0;
};

struct SongBackupWriteOptions {
    bool write_source_copy = true; // Copy original source audio (or write WAV fallback)
    bool write_stems       = true; // Write trimmed source_mix.wav + extracted stems WAVs
    int  single_stem_only  = -1;   // If 0..kNumStems-1, only write that single stem WAV
    bool write_chord_chart = true; // Write human-readable chords.md when harmony is analyzed
};

// Returns default song backup directory (`$STEM_BACKUP_DIR` or `$HOME/.stem`).
std::filesystem::path default_song_backup_dir();

// Sanitizes a song name into a clean, cross-platform folder/file stem (no path separators or control chars).
std::string sanitize_song_backup_name(const std::string& raw_name);

// Resolves `~/.stem/<song_name>/` for `source_path`, reusing an existing folder for the same song
// and disambiguating distinct songs that share a filename (`_2`, `_3`, ...).
std::filesystem::path resolve_song_backup_dir(
    const std::filesystem::path& backup_root,
    const std::filesystem::path& source_path);

// Saves or incrementally updates a song backup folder under `~/.stem/<song_name>/` atomically.
void save_song_backup(
    const std::filesystem::path&  song_dir,
    const StemProject&            project,
    const SongBackupWriteOptions& opts = {});

// Fast metadata-only update (`session.json` + optional `chords.md`, < 1 ms) for an existing song backup folder.
void save_song_backup_metadata(
    const std::filesystem::path& song_dir,
    const StemProject&           project);

// Scans `backup_root` (`~/.stem`) for backed-up songs, sorted newest-first by last update time.
std::vector<SongBackupSummary> list_recent_song_backups(const std::filesystem::path& backup_root);

// Loads a complete StemProject (source audio, stems, beats, harmony, edits & UI state) from `song_dir`.
StemProject load_song_backup(
    const std::filesystem::path&       song_dir,
    const ProjectLoadProgressCallback& progress_cb = {},
    const std::atomic<bool>*           cancel_flag = nullptr);

} // namespace stem
