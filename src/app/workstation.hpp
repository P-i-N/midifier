#pragma once

#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/theme.hpp"
#include "core/harmony.hpp"
#include "core/pipeline.hpp"
#include "core/pitch_synth.hpp"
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
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace stem {

enum class TimelineTool : int {
    Seek = 0,
    Duck = 1, // Paint smooth crossfaded Duck / Mute regions on any stem waveform
};

enum class PitchEditorTool : int {
    Select = 0,
    Split  = 1,
};

enum class SnapGridDiv : int {
    Off         = 0,
    Bar         = 1,
    Beat        = 2,
    HalfBeat    = 3,
    QuarterBeat = 4,
};

struct WaveformEnvelope {
    int                samples_per_bucket = 256;
    int                sample_rate        = 44100;
    std::vector<float> min_val;
    std::vector<float> max_val;

    bool empty() const { return max_val.empty(); }
};

struct SpectrogramImage {
    int                  width        = 0;
    int                  height       = 252; // CQT bins (or 128 pitch rows)
    double               duration_sec = 0.0;
    float                min_midi     = 24.0f; // C1
    float                max_midi     = 108.0f; // C8
    std::vector<uint8_t> rgba;
};

struct SpectrogramTextureHooks {
    std::function<ImTextureID(int width, int height, const uint8_t* rgba_data)> upload_rgba;
    std::function<void(ImTextureID tex_id)>                                     destroy_texture;
};

struct NativeDialogHooks {
    std::function<void()> open_audio_dialog;
    std::function<void()> open_project_dialog;
    std::function<void()> save_project_dialog;
    std::function<void()> export_mix_dialog;
    std::function<void()> export_stems_dialog;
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
    void        set_theme(DawThemeId id, bool persist = true) { apply_stem_theme(id, persist); }

    void set_spectrogram_hooks(SpectrogramTextureHooks hooks);
    void set_dialog_hooks(NativeDialogHooks hooks) { dialog_hooks_ = std::move(hooks); }
    void set_window_state_provider(std::function<AppWindowState()> provider) {
        window_state_provider_ = std::move(provider);
    }

    // Persistent last-state & crash-resilient autosave (opt-in so headless tests stay isolated)
    void enable_state_persistence(const std::filesystem::path& state_dir = {});
    bool restore_last_state(bool restore_session = true);
    void save_last_state(const AppWindowState* window_override = nullptr, bool wait_for_cache = true);

    void set_project(
        StemProject                  project,
        const std::filesystem::path& project_path      = {},
        bool                         preserve_viewport = false);

    // Asynchronous GPU & DSP pipeline actions
    void start_open_audio_async(const std::filesystem::path& audio_path);
    void start_youtube_download_async(const std::string& raw_url);
    void start_separate_stems_async();
    void start_tempo_warp_async(bool enable, double target_bpm);
    void refresh_yt_dlp_status(const std::filesystem::path& explicit_path = {});
    const YtDlpStatus& yt_dlp_status() const { return yt_dlp_status_; }
    void cancel_active_job();
    void shutdown_gracefully();
    bool is_busy() const { return worker_busy_.load(std::memory_order_acquire); }
    bool is_cancelling() const { return worker_cancel_requested_.load(std::memory_order_acquire); }
    void wait_for_worker();

    bool load_project_file(const std::filesystem::path& project_path);
    bool save_project_file(const std::filesystem::path& project_path, bool embed_stems = true);
    bool export_mixdown_file(const std::filesystem::path& out_path, ExportPreset preset, ExportFormat fmt);
    bool export_stems_folder(const std::filesystem::path& folder_path, ExportFormat fmt, bool include_silent = false);

    void enqueue_external_path(const std::filesystem::path& path, const std::string& action);

    void render_frame();

    bool should_quit() const { return quit_requested_; }

    const StemProject&  project() const { return project_; }
    StemProject&        project() { return project_; }
    CommandHistory&     history() { return history_; }
    const std::string&  status_message() const { return status_msg_; }

    void            select_stem(StemKind stem);
    void            set_timeline_tool(TimelineTool t) { timeline_tool_ = t; }
    void            set_bottom_tab(StudioBottomTab tab);
    void            set_show_bottom_rack(bool show) { project_.ui.show_bottom_rack = show; }
    void            set_timeline_scroll(float sec) { timeline_scroll_s_ = sec; }
    WorkflowStage   active_view_stage() const { return view_stage_; }
    void            set_view_stage(WorkflowStage stage);

private:
    void poll_worker_and_queued_actions();
    void ensure_pipeline_initialized_on_worker();
    void record_worker_progress(const PipelineProgressUpdate& upd);
    void rebuild_waveform_envelopes();
    void rebuild_stem_waveform_envelope(StemKind stem, double dirty_t0_sec = -1.0, double dirty_t1_sec = -1.0);
    void rebuild_selected_spectrogram();
    void release_spectrogram_texture();

    // Fast incremental dirty-region patch (< 5 ms) & non-blocking background multi-threaded global pitch synthesis
    void apply_pitch_dirty_region(StemKind stem, double dirty_t0_sec, double dirty_t1_sec);
    void schedule_async_pitch_render(StemKind stem, bool immediate = false);
    void poll_async_pitch_render();
    void cancel_and_join_pitch_render();
    void flush_pending_pitch_render();

    void format_musical_time(double time_sec, char* out_buf, size_t out_cap) const;

    void render_top_toolbar();
    void render_status_bar();
    void render_empty_landing();
    void render_beat_setup_stage();
    void render_studio_stage();
    void render_bottom_studio_rack(float height);
    void render_tab_pitch_editor(float height);
    void render_tab_chords_scale(float height);
    void render_tab_spectrogram(float height);
    void render_tab_export(float height);
    void render_path_modal_popups();
    void render_youtube_download_modal();
    void render_gpu_progress_overlay();
    void handle_global_shortcuts();

    void              sync_audio_to_view_stage();
    void              sync_ui_state_to_project();
    void              apply_ui_state_from_project(const ProjectUiState& ui_state);
    void              schedule_audio_cache_sync();
    void              wait_for_audio_cache_writer();
    void              maybe_autosave_last_state();
    LastSessionState  build_last_session_state(const AppWindowState* window_override) const;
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
    CommandHistory        history_;

    // Visualization caches
    WaveformEnvelope                        source_waveform_;
    std::array<WaveformEnvelope, kNumStems> waveforms_;
    SpectrogramImage                        spectrogram_cpu_;
    ImTextureID                             spectrogram_tex_  = ImTextureID_Invalid;
    int                                     spectrogram_stem_ = -1;
    SpectrogramTextureHooks                 spec_hooks_;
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
    bool           need_zoom_to_fit_   = true;
    bool           quit_requested_     = false;

    // Shared Stage 2 exact horizontal alignment geometry (Top Tracks <-> Bottom Pitch Editor / Spectrogram)
    static constexpr float kStudioHeaderW = 264.0f;
    float          studio_timeline_x0_    = 0.0f;
    float          studio_timeline_w_     = 600.0f;
    std::string    spec_hover_readout_    = "Hover spectrogram for pitch & Hz";
    int                  chord_voicing_mode_    = 0;  // 0=Auto (Piano+Guitar), 1=Piano, 2=Guitar, 3=Compact Text
    int                  chord_edit_idx_        = -1; // Shared chord index for right-click chord editor popup
    GuitarCapoSuggestion cached_capo_sugg_;
    int                  cached_capo_tr_        = 999;
    size_t               cached_capo_chords_n_  = 0;
    int                  cached_capo_key_pc_    = -1;
    int                  cached_capo_key_mode_  = -1;
    int                  cached_capo_tuning_    = -1;
    bool                 capo_sugg_dirty_       = true;

    // M3: Melodyne Visual Pitch Editor interactive state (single + box multiselect + group pitch/stretch)
    PitchEditorTool pitch_tool_              = PitchEditorTool::Select;
    int             selected_blob_id_        = -1;
    std::set<int>   selected_blob_ids_;
    float           pitch_view_center_midi_  = 64.0f;
    float           pitch_row_height_px_     = 14.0f;
    int             pitch_last_fitted_stem_  = -1;
    enum class BlobDragMode { None, MovePitch, ResizeLeft, ResizeRight };
    BlobDragMode    blob_drag_mode_          = BlobDragMode::None;
    int             blob_drag_id_            = -1;
    float           blob_drag_start_x_       = 0.0f;
    float           blob_drag_start_y_       = 0.0f;
    bool            blob_drag_moved_         = false;
    float           blob_drag_orig_semi_     = 60.0f;
    float           blob_drag_anchor_det_    = 60.0f;
    float           blob_drag_anchor_fmt_    = 0.0f;
    float           blob_drag_anchor_gain_db_= 0.0f;
    double          blob_drag_orig_edge_     = 0.0;
    double          blob_drag_grp_t0_        = 0.0;
    double          blob_drag_grp_t1_        = 0.0;
    double          blob_drag_orig_src_t0_   = 0.0;
    double          blob_drag_orig_src_t1_   = 0.0;
    bool            blob_audition_started_     = false;
    bool            blob_audition_uses_edited_ = false;
    StemPitchTrack  blob_drag_before_track_;
    bool            blob_box_selecting_      = false;
    bool            blob_box_moved_          = false;
    ImVec2          blob_box_start_{0.0f, 0.0f};
    ImVec2          blob_box_end_{0.0f, 0.0f};

    // Cached O(N+B) pitch edit curve & background multi-threaded pitch re-synthesis state
    PitchEditCurve                        cached_pitch_curve_;
    int                                   cached_pitch_curve_stem_ = -1;
    bool                                  pitch_curve_dirty_       = true;
    std::thread                           pitch_render_thread_;
    std::atomic<bool>                     pitch_render_busy_{false};
    std::atomic<bool>                     pitch_render_cancel_{false};
    uint64_t                              pitch_render_gen_        = 0;
    bool                                  pitch_render_pending_    = false;
    StemKind                              pitch_render_pending_stem_ = StemKind::Vocals;
    std::chrono::steady_clock::time_point pitch_render_due_tp_{};
    std::mutex                            pitch_render_mutex_;
    struct CompletedPitchRender {
        StemKind     stem = StemKind::Vocals;
        uint64_t     gen  = 0;
        StereoBuffer audio;
    };
    std::optional<CompletedPitchRender>   pitch_render_completed_;

    // Separation & Export UI settings
    int            separator_model_mode_  = 0; // 0=HTDemucs 6s, 1=Hybrid, 2=DeFormer 12s, 3=RoFormer Karaoke, 4=RoFormer+HTDemucs
    int            separation_speed_mode_ = 1; // 0=Balanced (50%), 1=Fast (25%), 2=Turbo (12.5%)
    bool           auto_prune_silent_     = true;
    uint16_t       stem_decode_mask_      = kStemMaskDefault10;

    ExportPreset   export_preset_         = ExportPreset::Karaoke;
    ExportFormat   export_format_         = ExportFormat::Wav24;
    bool           export_include_silent_ = false;
    bool           export_bake_fx_        = true;
    bool           save_embed_stems_      = true;

    // Modal path popups (fallback when native OS portal dialogs unavailable)
    enum class PathPopupMode { None, OpenAudio, OpenProject, SaveProject, ExportMix, ExportStems };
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

    // Background GPU / DSP worker thread & telemetry
    std::unique_ptr<StemPipeline>         pipeline_;
    std::thread                           worker_thread_;
    std::atomic<bool>                     worker_busy_{false};
    std::atomic<bool>                     worker_cancel_requested_{false};
    std::atomic<float>                    worker_progress_{0.0f};
    std::atomic<float>                    worker_stage_progress_{0.0f};
    std::atomic<int>                      worker_stage_index_{0};
    std::chrono::steady_clock::time_point worker_start_tp_{};
    bool                                  progress_overlay_minimized_ = false;
    bool                                  activity_log_autoscroll_    = false;
    std::mutex                            worker_mutex_;
    std::string                           worker_job_title_;
    std::string                           worker_stage_msg_;
    std::string                           worker_detail_msg_;
    std::vector<std::string>              worker_activity_log_;
    bool                                  worker_cancelled_notice_ = false;
    std::optional<StemSession>            completed_session_;
    std::string                           worker_error_;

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

    std::string status_msg_ = "Open or drop an audio file to measure BPM, separate stems & edit pitch.";
};

ImU32       stem_color_u32(StemKind stem, float alpha = 1.0f);
ImVec4      stem_color_vec4(StemKind stem, float alpha = 1.0f);
std::string midi_pitch_display_name(int pitch);

} // namespace stem
