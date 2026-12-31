#pragma once

#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/theme.hpp"
#include "core/beat_grid.hpp"
#include "core/harmony.hpp"
#include "core/model_setup.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"
#include "core/youtube_dl.hpp"

#include "imgui.h"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace stem {

enum class TimelineTool : int {
    Seek = 0,
    Duck = 1, // Paint smooth crossfaded Duck / Mute regions on any stem waveform
};

enum class SnapGridDiv : int {
    Off         = 0,
    Bar         = 1,
    Beat        = 2,
    HalfBeat    = 3,
    QuarterBeat = 4,
};

enum class SettingsTab : int {
    Models     = 0, // Setup & AI Models (prerequisites, required/optional models, quantize, download/delete)
    Appearance = 1, // Studio Color Themes (18 dark & light themes with live hover preview)
    Separation = 2, // Stem Separator Engine, overlap quality, auto-prune & DeFormer 12-stem mask
    Studio     = 3, // Playback, timeline, guitar, export defaults & paths/diagnostics
};

struct WaveformEnvelope {
    int                samples_per_bucket = 256;
    int                sample_rate        = 44100;
    std::vector<float> min_val;
    std::vector<float> max_val;
    // Coarser min/max mipmaps (8x = 2048, 64x = 16384) keep zoomed-out rendering strictly O(canvas_width)!
    std::vector<float> min_mip1;
    std::vector<float> max_mip1;
    std::vector<float> min_mip2;
    std::vector<float> max_mip2;

    bool empty() const { return max_val.empty(); }
};

struct NativeDialogHooks {
    std::function<void()> open_audio_dialog;
    std::function<void()> open_project_dialog;
    std::function<void()> save_project_dialog;
    std::function<void()> export_mix_dialog;
    std::function<void()> export_stems_dialog;
    std::function<void()> export_chords_dialog;
};

class WorkstationUI {
public:
    WorkstationUI(
        AudioEngine&                 audio_engine,
        const std::filesystem::path& models_dir    = {},
        int                          vulkan_device = 0,
        bool                         force_cpu     = false);
    ~WorkstationUI();

    WorkstationUI(const WorkstationUI&)            = delete;
    WorkstationUI& operator=(const WorkstationUI&) = delete;

    static void apply_stem_theme(DawThemeId id = DawThemeId::MidnightStudio, bool persist = false);
    void        set_theme(DawThemeId id, bool persist = true);
    void        open_settings(SettingsTab tab = SettingsTab::Models);
    void        close_settings();
    bool        is_settings_open() const { return settings_open_ || (model_setup_checked_ && !model_setup_.models_ready); }
    SettingsTab active_settings_tab() const { return settings_tab_; }
    void        set_settings_tab(SettingsTab tab);

    // Compatibility aliases routed straight to the unified Settings page
    void        open_theme_picker() { open_settings(SettingsTab::Appearance); }
    bool        is_theme_picker_open() const { return is_settings_open() && settings_tab_ == SettingsTab::Appearance; }

    void set_dialog_hooks(NativeDialogHooks hooks) { dialog_hooks_ = std::move(hooks); }
    void set_window_state_provider(std::function<AppWindowState()> provider) {
        window_state_provider_ = std::move(provider);
    }

    // Persistent last-state & crash-resilient autosave (opt-in so headless tests stay isolated)
    void enable_state_persistence(const std::filesystem::path& state_dir = {});
    bool restore_last_state(bool restore_session = true);
    bool start_restore_last_state_async(bool restore_session = true);
    void save_last_state(const AppWindowState* window_override = nullptr, bool wait_for_cache = true);

    // Automatic per-song backup library (`~/.stem/<song_name>/`) & "Open recent..." submenu
    void enable_song_backup(const std::filesystem::path& backup_dir = {});
    const std::filesystem::path& song_backup_dir() const { return backup_root_dir_; }
    const std::filesystem::path& active_song_backup_dir() const { return active_backup_dir_; }
    void refresh_recent_song_backups();
    const std::vector<SongBackupSummary>& recent_song_backups() const { return recent_backups_; }
    void start_open_recent_backup_async(const std::filesystem::path& song_dir);
    void wait_for_song_backup_writer();

    // First-run prerequisite check & Setup / AI Model Manager screen
    bool check_and_bootstrap_models_on_startup(
        const std::filesystem::path& explicit_python     = {},
        const std::filesystem::path& explicit_catalog    = {},
        bool                         allow_system_python = true);
    void refresh_model_setup_status();
    void open_setup_screen() { open_settings(SettingsTab::Models); }
    void close_setup_screen() { close_settings(); }
    bool is_setup_screen_open() const { return is_settings_open(); }
    void start_install_models_async(const std::vector<ModelInstallRequest>& requests = {});
    bool delete_installed_model(const std::string& model_id);
    const ModelSetupStatus& model_setup_status() const { return model_setup_; }
    const std::string&      model_setup_error() const { return model_setup_error_; }

    void set_project(
        StemProject                  project,
        const std::filesystem::path& project_path      = {},
        bool                         preserve_viewport = false);

    // Auto-apply suggested guitar capo or tuning once >= 8 chords or >= 50% of the song is analyzed.
    bool maybe_auto_apply_guitar_setup(bool is_final_analysis, double processed_frac, std::string* note_out = nullptr);

    // Asynchronous GPU & DSP pipeline actions
    void start_open_audio_async(const std::filesystem::path& audio_path);
    void start_youtube_download_async(const std::string& raw_url);
    void start_separate_stems_async();
    void start_extract_single_stem_async(StemKind target_stem);
    void start_dereverb_vocals_async();
    void toggle_vocals_dereverb_ab();
    void start_download_models_subset_async(const std::string& models_subset);
    void start_tempo_warp_async(bool enable, double target_bpm);
    void start_reanalyze_chords_async();
    void refresh_yt_dlp_status(const std::filesystem::path& explicit_path = {});
    const YtDlpStatus& yt_dlp_status() const { return yt_dlp_status_; }

    void cancel_active_job();
    void shutdown_gracefully();
    bool is_busy() const { return worker_busy_.load(std::memory_order_acquire); }
    bool is_cancelling() const { return worker_cancel_requested_.load(std::memory_order_acquire); }
    void wait_for_worker();

    bool load_project_file(const std::filesystem::path& project_path);
    void start_load_project_file_async(const std::filesystem::path& project_path);
    bool save_project_file(const std::filesystem::path& project_path, bool embed_stems = true);
    bool export_mixdown_file(const std::filesystem::path& out_path, ExportPreset preset, ExportFormat fmt);
    bool export_mixdown_file(const std::filesystem::path& out_path, ExportPreset preset, ExportFormat fmt, ExportRange range);
    bool export_stems_folder(const std::filesystem::path& folder_path, ExportFormat fmt, bool include_silent = false);
    bool export_chord_chart_file(const std::filesystem::path& out_path, bool roman_numerals = false);
    void open_export_modal() { open_export_modal_next_ = true; }
    bool is_export_modal_open() const { return export_modal_open_ || open_export_modal_next_; }
    void set_export_range(ExportRange range) { export_range_ = range; }
    ExportRange export_range() const { return export_range_; }
    void set_export_preset(ExportPreset preset) { export_preset_ = preset; }
    ExportPreset export_preset() const { return export_preset_; }
    void set_export_format(ExportFormat fmt) { export_format_ = fmt; }
    ExportFormat export_format() const { return export_format_; }
    void set_export_bake_fx(bool bake) { export_bake_fx_ = bake; }
    std::string suggested_export_filename() const;

    void enqueue_external_path(const std::filesystem::path& path, const std::string& action);

    void render_frame();
    bool needs_continuous_redraw() const;
    bool should_quit() const { return quit_requested_; }

    const StemProject&  project() const { return project_; }
    StemProject&        project() { return project_; }
    CommandHistory&     history() { return history_; }
    const std::string&  status_message() const { return status_msg_; }
    std::string         current_song_title() const;
    std::string         window_title() const;

    void            select_stem(StemKind stem);
    void            set_timeline_tool(TimelineTool t) { timeline_tool_ = t; }
    void            set_timeline_scroll(float sec) { timeline_scroll_s_ = sec; }
    WorkflowStage   active_view_stage() const { return view_stage_; }
    void            set_view_stage(WorkflowStage stage);

private:
    void           poll_worker_and_queued_actions();
    PipelineConfig make_pipeline_config_snapshot() const;
    void           ensure_pipeline_initialized_on_worker(const PipelineConfig& cfg);
    void           reset_completed_worker_outputs_locked();
    void           record_worker_progress(const PipelineProgressUpdate& upd);
    void rebuild_waveform_envelopes();
    void rebuild_stem_waveform_envelope(StemKind stem, double dirty_t0_sec = -1.0, double dirty_t1_sec = -1.0);
    void ensure_chords_synth_synced();

    void format_musical_time(double time_sec, char* out_buf, size_t out_cap) const;

    void render_top_toolbar();
    void render_live_progress_strip();
    void render_status_bar();
    void render_settings_page();
    void render_settings_sidebar(float side_w, float body_h);
    void render_settings_models_tab(
        bool                               models_downloading,
        const std::string&                 active_mid,
        const std::string&                 active_phase,
        std::string&                       pending_delete_id,
        std::vector<ModelInstallRequest>&  pending_install_reqs);
    void render_settings_appearance_tab(std::optional<std::pair<DawThemeId, bool>>& deferred_theme_change);
    void render_settings_separation_tab();
    void render_settings_studio_tab();
    void render_settings_footer(
        float                              in_w,
        float                              pad_x,
        bool                               models_downloading,
        bool                               other_busy,
        const std::string&                 active_phase,
        const std::string&                 dl_stage,
        const std::string&                 dl_detail,
        double                             dl_eta,
        const std::vector<std::string>&    log_copy);
    void render_empty_landing();
    void render_beat_setup_stage();
    void render_studio_stage();
    void render_export_modal();
    void render_path_modal_popups();
    void render_chord_edit_popup(const char* popup_id);
    void render_chords_options_popup(const char* popup_id);
    void render_youtube_download_modal();
    void render_open_recent_popup(const char* popup_id);
    void handle_global_shortcuts();

    void              sync_audio_to_view_stage();
    void              sync_ui_state_to_project(bool include_live_playhead = true);
    void              apply_ui_state_from_project(const ProjectUiState& ui_state);
    void              schedule_audio_cache_sync();
    void              wait_for_audio_cache_writer();
    void              schedule_song_backup_sync(const SongBackupWriteOptions& opts);
    void              save_active_song_backup_metadata(bool wait_for_writer = false, bool write_chord_chart = true, bool mark_recents_dirty = true);
    void              maybe_autosave_last_state();
    std::string       serialize_current_last_state_json(const AppWindowState* window_override) const;
    BeatSetupSnapshot capture_beat_snapshot() const;
    void              record_beat_edit(const std::string& label, const BeatSetupSnapshot& before);
    void              apply_undo_redo_sync();
    bool              is_any_timeline_drag_active() const;
    double            snap_time_to_grid(double t_sec, const BeatGrid& bg, double max_dur, bool bypass = false) const;
    void              zoom_active_timeline(float factor);
    void              fit_active_timeline();

    AudioEngine&          audio_;
    std::filesystem::path models_dir_;
    int                   vulkan_device_ = 0;
    bool                  force_cpu_     = false;

    StemProject           project_;
    bool                  has_session_ = false;
    WorkflowStage         view_stage_  = WorkflowStage::Empty;
    std::filesystem::path current_project_path_;
    std::string           loading_song_title_;
    CommandHistory        history_;

    // Visualization caches
    WaveformEnvelope                        source_waveform_;
    WaveformEnvelope                        chords_waveform_;
    uint64_t                                chords_synth_sig_ = 0;
    std::array<WaveformEnvelope, kNumStems> waveforms_;
    NativeDialogHooks                       dialog_hooks_;

    // Stage 1: Beat Pivots/Shadows & Trim drag state
    enum class BeatDragTarget {
        None,
        StartMarker,
        EndMarker,
        PivotMarker,
        ShadowMarker,
    };
    BeatDragTarget    beat_drag_target_       = BeatDragTarget::None;
    size_t            beat_drag_index_        = 0;
    size_t            beat_drag_live_piv_idx_ = 0;
    int               beat_drag_orig_sel_piv_ = 0;
    PivotDragSnapKind beat_drag_snap_kind_    = PivotDragSnapKind::None;
    int               beat_drag_merged_orig_  = -1;
    int               shadow_drag_bar_offset_ = 0;
    float             beat_drag_start_mx_     = 0.0f;
    double            beat_drag_orig_time_    = 0.0;
    bool              beat_drag_moved_        = false;
    BeatSetupSnapshot beat_drag_before_;
    BeatSetupSnapshot bpm_drag_before_;
    bool              bpm_drag_active_        = false;
    int               selected_pivot_index_   = 0;
    double            beat_ctx_time_s_        = 0.0;
    int               beat_ctx_pivot_idx_     = -1;
    double            beat_ctx_shadow_time_s_ = -1.0;
    int               beat_ctx_bar_num_       = 0;
    float             beat_view_px_per_sec_   = 90.0f;
    float             beat_view_scroll_s_     = 0.0f;
    bool              snap_scroll_to_playhead_= false;

    // Stage 2: Loop markers, Beat-Grid Snap & Duck/Fade painting
    enum class LoopDragTarget { None, LoopStart, LoopEnd, LoopMove };
    LoopDragTarget loop_drag_target_   = LoopDragTarget::None;
    float          loop_drag_start_mx_ = 0.0f;
    double         loop_drag_orig_t0_  = 0.0;
    double         loop_drag_orig_t1_  = 0.0;
    bool           loop_drag_moved_    = false;
    double         loop_ctx_time_s_    = 0.0;
    TimelineTool   timeline_tool_      = TimelineTool::Seek;
    SnapGridDiv    snap_grid_div_      = SnapGridDiv::Beat;
    float          duck_paint_gain_db_ = -96.0f; // Default: full mute (can dial to -18 dB for vocal guide)
    float          duck_paint_fade_ms_ = 35.0f;
    bool           duck_dragging_      = false;
    int            duck_drag_stem_     = -1;
    double         duck_drag_t0_       = 0.0;
    double         duck_drag_t1_       = 0.0;

    bool           follow_playhead_    = true;
    float          timeline_scroll_s_  = 0.0f;
    bool           need_zoom_to_fit_        = true;
    bool           quit_requested_          = false;

    // Unified Settings page & live theme hover-preview state
    void           cancel_theme_preview(bool suppress_until_mouse_moves = false);
    bool           settings_open_              = false;
    SettingsTab    settings_tab_               = SettingsTab::Models;
    bool           theme_preview_active_       = false;
    bool           theme_preview_suppressed_   = false;
    ImVec2         theme_preview_suppress_mp_{};
    DawThemeId     theme_preview_saved_id_     = DawThemeId::MidnightStudio;

    static constexpr float kStudioHeaderW = 264.0f;
    float                last_timeline_w_ = 900.0f; // Last visible timeline width for center/playhead-anchored zoom
    float                warp_bpm_draft_  = 120.0f;
    bool                 warp_bpm_editing_= false;
    bool                 path_focus_next_ = false;
    int                  chord_edit_idx_        = -1; // Shared chord index for right-click chord editor popup
    // Chord block edge resize drag state (shared boundary with neighbor, or first/last outer edge)
    ChordEdgeKind        chord_edge_drag_kind_  = ChordEdgeKind::None;
    int                  chord_edge_drag_idx_   = -1;
    bool                 chord_edge_drag_moved_ = false;
    float                chord_edge_start_mx_   = 0.0f;
    double               chord_edge_orig_t_     = 0.0;
    HarmonicAnalysis     chord_edge_before_ha_;
    // Cached Simplify submenu preview (avoids re-running 6-loop fretboard solver at 60 Hz while hovering!)
    uint64_t             simp_cache_sig_        = 0;
    ChordEvent           simp_cache_one_;
    bool                 simp_cache_one_changed_= false;
    int                  simp_cache_all_count_  = 0;
    GuitarCapoSuggestion  cached_capo_sugg_;
    GuitarSetupSuggestion cached_setup_sugg_;
    int                   cached_capo_tr_        = 999;
    size_t                cached_capo_chords_n_  = 0;
    int                   cached_capo_key_pc_    = -1;
    int                   cached_capo_key_mode_  = -1;
    int                   cached_capo_tuning_    = -1;
    bool                  capo_sugg_dirty_       = true;
    bool                  auto_guitar_setup_applied_live_ = false;
    bool                  auto_guitar_setup_user_locked_  = false;

    // Separation & Export UI settings
    int            separator_model_mode_       = 0; // 0=HTDemucs 6s, 1=Hybrid, 2=DeFormer 12s, 3=RoFormer, 4=RoFormer+HTDemucs, 5=Fission Small, 6=Fission Large, 7=Fission+HTDemucs
    int            separation_speed_mode_      = 1; // 0=Balanced (50%), 1=Fast (25%), 2=Turbo (12.5%)
    bool           fission_avail_probed_       = false;
    bool           htdemucs_installed_         = true;
    bool           deformer_installed_         = false;
    bool           roformer_installed_         = false;
    bool           fission_small_installed_    = false;
    bool           fission_large_installed_    = false;
    bool           fission_dereverb_installed_ = false;
    bool           downloading_optional_models_= false;
    void           refresh_fission_model_availability();
    bool           auto_prune_silent_          = true;
    uint16_t       stem_decode_mask_           = kStemMaskDefault10;

    ExportPreset   export_preset_          = ExportPreset::CustomMix; // Respects Mute/Solo/Gain/Pan/EQ/Duck by default!
    ExportFormat   export_format_          = ExportFormat::Wav24;
    ExportRange    export_range_           = ExportRange::WholeSong;
    bool           export_include_silent_  = false;
    bool           export_bake_fx_         = true;
    bool           export_chords_roman_    = false;
    bool           open_export_modal_next_ = false;
    bool           export_modal_open_      = false;
    bool           save_embed_stems_       = true;

    // Modal path popups (fallback when native OS portal dialogs unavailable)
    enum class PathPopupMode { None, OpenAudio, OpenProject, SaveProject, ExportMix, ExportStems, ExportChords };
    PathPopupMode          popup_mode_      = PathPopupMode::None;
    bool                   open_popup_next_ = false;
    std::array<char, 1024> path_input_buf_{};

    // YouTube Download (yt-dlp) availability & modal dialog state
    YtDlpStatus                           yt_dlp_status_;
    std::chrono::steady_clock::time_point last_yt_dlp_probe_tp_{};
    bool                                  open_youtube_modal_next_ = false;
    bool                                  yt_focus_input_next_     = false;
    std::array<char, 1024>                yt_url_buf_{};
    std::string                           yt_modal_error_;

    // Background GPU / DSP worker thread, live progressive preview state & telemetry
    enum class ActiveJobKind : int {
        None = 0,
        BeatAnalysis,
        SeparateStems,
        ExtractSingleStem,
        DereverbVocals,
        TempoWarp,
        ReanalyzeChords,
        YouTubeDownload,
        LoadBackup,
        DownloadModels,
    };
    struct PendingLiveAudio {
        StereoBuffer          audio;
        std::filesystem::path source_path;
    };
    struct PendingLiveStemUpdate {
        double                              t_start_sec      = 0.0;
        double                              t_end_sec        = 0.0;
        double                              active_start_sec = -1.0;
        double                              active_end_sec   = -1.0;
        int                                 sample_rate      = 44100;
        size_t                              start_frame      = 0;
        size_t                              total_frames     = 0;
        uint16_t                            stem_mask        = 0;
        std::array<WaveformEnvelope, kNumStems> bucket_slices;
        std::array<float, kNumStems>        slice_rms_db{};
    };

    void clear_live_job_visuals();
    void drain_live_preview_updates();

    std::unique_ptr<StemPipeline>         pipeline_;
    std::thread                           worker_thread_;
    std::atomic<bool>                     worker_busy_{false};
    std::atomic<bool>                     worker_cancel_requested_{false};
    std::atomic<float>                    worker_progress_{0.0f};
    std::chrono::steady_clock::time_point worker_start_tp_{};
    ActiveJobKind                         active_job_kind_          = ActiveJobKind::None;
    StemKind                              live_single_target_stem_  = StemKind::Vocals;
    uint16_t                              live_sep_target_mask_     = 0;
    std::pair<double, double>             live_active_window_{-1.0, -1.0};
    std::vector<std::pair<double, double>> live_beat_processed_ranges_;
    std::array<std::vector<std::pair<double, double>>, kNumStems> live_stem_processed_ranges_;
    WaveformEnvelope                      live_trimmed_mix_wf_;
    bool                                  live_had_session_before_  = false;
    WorkflowStage                         live_prev_view_stage_     = WorkflowStage::Empty;
    std::optional<StemProject>            live_rollback_project_;
    std::filesystem::path                 live_rollback_path_;

    std::mutex                            live_mutex_;
    std::optional<PendingLiveAudio>       pending_live_audio_;
    std::vector<LiveBeatChunkEvent>       pending_live_beats_;
    std::vector<PendingLiveStemUpdate>    pending_live_stems_;
    std::optional<HarmonicAnalysis>       pending_live_harmony_;

    std::mutex                            worker_mutex_;
    std::string                           worker_job_title_;
    std::string                           worker_stage_msg_;
    std::string                           worker_detail_msg_;
    bool                                  worker_cancelled_notice_ = false;
    struct CompletedSingleStem {
        StemKind      stem        = StemKind::Vocals;
        StereoBuffer  raw_audio;
        StereoBuffer  warped_audio;
        float         rms_db      = -120.0f;
        double        elapsed_sec = 0.0;
        SeparatorKind backend     = SeparatorKind::HTDemucs6;
    };
    struct CompletedDereverbVocals {
        StereoBuffer pre_dereverb_audio;
        StereoBuffer dry_audio;
        StereoBuffer reverb_audio;
        StereoBuffer warped_dry_audio;
        float        dry_rms_db    = -120.0f;
        float        reverb_rms_db = -120.0f;
        double       elapsed_sec   = 0.0;
    };
    std::optional<StemSession>             completed_session_;
    std::optional<CompletedSingleStem>     completed_single_stem_;
    std::optional<CompletedDereverbVocals> completed_dereverb_vocals_;
    struct CompletedReanalyzeChords {
        HarmonicAnalysis before;
        HarmonicAnalysis after;
    };
    std::optional<CompletedReanalyzeChords> completed_reanalyze_chords_;
    enum class LoadedProjectOrigin : int {
        SongBackup = 0,
        ProjectFile,
        StartupRestore,
    };
    struct CompletedLoadedProject {
        LoadedProjectOrigin                     origin = LoadedProjectOrigin::SongBackup;
        StemProject                             project;
        std::filesystem::path                   project_path;
        std::filesystem::path                   backup_dir;
        std::string                             audio_cache_id;
        std::string                             warning_msg;
        bool                                    has_session      = true;
        WaveformEnvelope                        source_waveform;
        std::array<WaveformEnvelope, kNumStems> stem_waveforms;
        WaveformEnvelope                        chords_waveform;
        uint64_t                                chords_synth_sig = 0;
    };
    std::optional<CompletedLoadedProject>  completed_loaded_project_;
    bool                                   startup_restore_in_flight_ = false;
    std::filesystem::path                  completed_downloaded_models_dir_;
    std::vector<std::string>               model_dl_log_;
    std::string                            active_model_dl_id_;
    std::string                            active_model_dl_phase_;
    double                                 active_model_dl_eta_ = -1.0;
    std::string                            worker_error_;

    // First-run prerequisites & AI Model Manager state
    ModelSetupStatus                             model_setup_;
    bool                                         model_setup_checked_        = false;
    bool                                         setup_log_expanded_         = false;
    std::unordered_map<std::string, std::string> model_selected_quant_;
    std::filesystem::path                        setup_explicit_python_;
    std::filesystem::path                        setup_explicit_catalog_;
    bool                                         setup_allow_system_python_  = true;
    std::string                                  model_setup_error_;

    struct QueuedExternalAction {
        std::filesystem::path path;
        std::string           action;
    };
    std::mutex                        ext_queue_mutex_;
    std::vector<QueuedExternalAction> ext_queue_;

    // Persistent last-state & async audio cache writer
    bool                                  state_persistence_enabled_ = false;
    std::filesystem::path                 state_dir_;
    std::function<AppWindowState()>       window_state_provider_;
    std::string                           audio_cache_id_;
    std::string                           audio_cache_written_id_;
    uint64_t                              audio_cache_seq_           = 0;
    mutable std::mutex                    cache_mutex_;
    std::thread                           cache_writer_thread_;
    std::string                           last_saved_state_json_;
    std::chrono::steady_clock::time_point last_autosave_tp_{};
    std::chrono::steady_clock::time_point last_audio_gc_tp_{};

    // Automatic per-song backup library (`~/.stem/<song_name>/`)
    bool                           song_backup_enabled_ = false;
    std::filesystem::path          backup_root_dir_;
    std::filesystem::path          active_backup_dir_;
    std::thread                    backup_writer_thread_;
    std::atomic<bool>              backup_writer_busy_{false};
    std::atomic<bool>              backup_dirty_recents_{false};
    std::vector<SongBackupSummary> recent_backups_;

    std::string status_msg_ = "Open or drop an audio file to separate stems, detect BPM & analyze chords.";
};

ImVec4      stem_color_vec4(StemKind stem, float alpha = 1.0f);

} // namespace stem
