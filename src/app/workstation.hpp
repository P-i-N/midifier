#pragma once

#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/theme.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"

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

namespace midifier {

enum class PianoRollTool : int {
    Select = 0,
    Draw   = 1,
    Erase  = 2,
};

enum class TimelineTool : int {
    Seek    = 0,
    Silence = 1, // Drag on any stem waveform to silence a section
};

struct WaveformEnvelope {
    int                samples_per_bucket = 256;
    int                sample_rate        = 44100;
    std::vector<float> min_val;
    std::vector<float> max_val;

    bool empty() const { return max_val.empty(); }
};

struct SpectrogramImage {
    int                  width  = 0;
    int                  height = 128; // row 0 = MIDI pitch 127 (top), row 127 = MIDI pitch 0 (bottom)
    double               duration_sec = 0.0;
    std::vector<uint8_t> rgba;
};

// Optional GPU texture uploader callback injected by the Vulkan renderer host (`main_gui.cpp`).
// Remains empty in headless unit tests so UI frames render offscreen without a swapchain.
struct SpectrogramTextureHooks {
    std::function<ImTextureID(int width, int height, const uint8_t* rgba_data)> upload_rgba;
    std::function<void(ImTextureID tex_id)>                                     destroy_texture;
};

// Optional native OS file dialog hooks injected by `main_gui.cpp` (`SDL_ShowOpenFileDialog` / `Save`).
struct NativeDialogHooks {
    std::function<void()> open_audio_dialog;
    std::function<void()> open_project_dialog;
    std::function<void()> save_project_dialog;
    std::function<void()> export_midi_dialog;
    std::function<void()> export_stems_dialog;
};

class WorkstationUI {
public:
    WorkstationUI(
        AudioEngine&                  audio_engine,
        const std::filesystem::path&  models_dir = {},
        int                           vulkan_device = 0,
        bool                          force_cpu     = false);
    ~WorkstationUI();

    WorkstationUI(const WorkstationUI&)            = delete;
    WorkstationUI& operator=(const WorkstationUI&) = delete;

    static void apply_midifier_theme(DawThemeId id = DawThemeId::MidnightStudio, bool persist = false);
    void        set_theme(DawThemeId id, bool persist = true) { apply_midifier_theme(id, persist); }

    void set_spectrogram_hooks(SpectrogramTextureHooks hooks);
    void set_dialog_hooks(NativeDialogHooks hooks) { dialog_hooks_ = std::move(hooks); }

    // Load an existing session directly (used by unit tests & project loader)
    void set_project(MidifierProject project, const std::filesystem::path& project_path = {});

    // Asynchronous 3-stage workflow actions, cooperative cancellation & project/export actions
    // Stage 1: Open audio -> fast decode & BPM/metrum measurement (BeatSetup stage)
    void start_open_audio_async(const std::filesystem::path& audio_path);
    // Stage 2: Separate stems strictly within [song_start_sec, song_end_sec] (StemsReady stage)
    void start_separate_stems_async();
    // Stage 3: Transcribe active stems (respecting silenced regions) with auto-quantize (Transcribed stage)
    void start_transcribe_midi_async();
    void start_retranscribe_stem_async(StemKind stem);
    void cancel_active_job();
    void shutdown_gracefully();
    bool is_busy() const { return worker_busy_.load(std::memory_order_acquire); }
    bool is_cancelling() const { return worker_cancel_requested_.load(std::memory_order_acquire); }
    void wait_for_worker();

    bool load_project_file(const std::filesystem::path& project_path);
    bool save_project_file(const std::filesystem::path& project_path, bool embed_stems = true);
    bool export_midi_file(const std::filesystem::path& midi_path);
    bool export_stems_folder(const std::filesystem::path& folder_path, bool include_gated = false);

    // Queue a file dropped on the SDL window or selected in an async native SDL3 file dialog
    void enqueue_external_path(const std::filesystem::path& path, const std::string& action);

    // Render full 4-zone dockable DAW frame
    void render_frame();

    bool should_quit() const { return quit_requested_; }

    const MidifierProject& project() const { return project_; }
    MidifierProject&       project() { return project_; }
    CommandHistory&        history() { return history_; }
    const std::string&     status_message() const { return status_msg_; }

    // Programmatic selection & view accessors (useful for UI tests & screenshot capture)
    const std::set<int>& selected_note_ids() const { return selected_note_ids_; }
    void                 set_selected_notes(std::set<int> ids) { selected_note_ids_ = std::move(ids); }
    void                 set_tool(PianoRollTool t) { tool_ = t; }
    void                 set_timeline_tool(TimelineTool t) { timeline_tool_ = t; }
    void                 set_show_piano_roll(bool show) {
        project_.ui.show_piano_roll = show;
        if (show) need_pr_pitch_fit_ = true;
    }
    void                 set_show_inspector(bool show) { project_.ui.show_inspector = show; }
    void                 set_pianoroll_scroll(float sec) { pianoroll_scroll_s_ = sec; }
    void                 set_timeline_scroll(float sec) { timeline_scroll_s_ = sec; }
    void                 select_stem(StemKind stem);
    WorkflowStage        active_view_stage() const { return view_stage_; }
    void                 set_view_stage(WorkflowStage stage);

private:
    void poll_worker_and_queued_actions();
    void ensure_pipeline_initialized_on_worker();
    void record_worker_progress(const PipelineProgressUpdate& upd);
    void rebuild_waveform_envelopes();
    void rebuild_selected_spectrogram();
    void release_spectrogram_texture();
    void on_tracks_or_edits_changed(bool rebuild_tempo = false);

    double snap_time(double time_sec, bool bypass_snap) const;
    double current_grid_step_sec(double ref_time_sec) const;
    void   format_musical_time(double time_sec, char* out_buf, size_t out_cap) const;

    void render_top_toolbar();
    void render_status_bar();
    void render_empty_landing();
    void render_beat_setup_stage();
    void render_tracks_stage();
    void render_piano_roll_embedded(float height);
    void render_track_inspector_drawer(float width);
    void render_path_modal_popups();
    void render_gpu_progress_overlay();
    void handle_global_shortcuts();

    void sync_audio_to_view_stage();
    BeatSetupSnapshot capture_beat_snapshot() const;
    void record_beat_edit(const std::string& label, const BeatSetupSnapshot& before);
    void apply_undo_redo_sync();

    AudioEngine&          audio_;
    std::filesystem::path models_dir_;
    int                   vulkan_device_ = 0;
    bool                  force_cpu_     = false;

    MidifierProject       project_;
    bool                  has_session_ = false;
    WorkflowStage         view_stage_  = WorkflowStage::Empty;
    std::filesystem::path current_project_path_;
    CommandHistory        history_;

    // Precomputed visualization caches
    WaveformEnvelope                        source_waveform_;
    std::array<WaveformEnvelope, kNumStems> waveforms_;
    SpectrogramImage                        spectrogram_cpu_;
    ImTextureID                             spectrogram_tex_  = ImTextureID_Invalid;
    int                                     spectrogram_stem_ = -1;
    float                                   spectrogram_opacity_ = 0.42f;
    SpectrogramTextureHooks                 spec_hooks_;
    NativeDialogHooks                       dialog_hooks_;

    // Interactive Stage 1 (Beat & Trim) Pivot/Shadow drag & context-menu state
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

    // Interactive Stage 2/3 & Piano Roll Loop Start / Loop End drag state
    enum class LoopDragTarget {
        None,
        LoopStart,
        LoopEnd,
    };
    LoopDragTarget loop_drag_target_     = LoopDragTarget::None;
    double         loop_ctx_time_s_      = 0.0;

    // Interactive Stage 2/3 (Track Silence Regions) drag state
    TimelineTool   timeline_tool_        = TimelineTool::Seek;
    bool           silence_dragging_     = false;
    int            silence_drag_stem_    = -1;
    double         silence_drag_t0_      = 0.0;
    double         silence_drag_t1_      = 0.0;
    bool           stems_dirty_since_amt_ = false;

    // Piano Roll interactive state (hidden by default)
    PianoRollTool  tool_               = PianoRollTool::Select;
    std::set<int>  selected_note_ids_;
    bool           follow_playhead_    = true;
    bool           show_velocity_lane_ = true;
    bool           show_pitchbend_lane_= true;
    float          timeline_scroll_s_  = 0.0f;
    float          pianoroll_scroll_s_ = 0.0f;
    float          pianoroll_center_pitch_ = 60.0f;
    bool           need_zoom_to_fit_   = true;
    bool           need_pr_pitch_fit_  = true;
    bool           quit_requested_     = false;

    // Active mouse drag state in Piano Roll
    enum class DragMode {
        None,
        BoxSelect,
        MoveNotes,
        ResizeLeft,
        ResizeRight,
        DrawNewNote,
        BrushVelocity,
        BrushPitchBend,
    };
    DragMode                   drag_mode_          = DragMode::None;
    ImVec2                     drag_start_mouse_{0.0f, 0.0f};
    double                     drag_anchor_time_s_ = 0.0;
    int                        drag_anchor_pitch_  = 60;
    int                        drag_primary_id_    = -1;
    int                        active_audition_pitch_ = -1;
    StemKind                   active_audition_stem_  = StemKind::Piano;
    UserEditOverlay            drag_before_overlay_;
    std::vector<NoteEvent>     drag_initial_notes_;

    // Modal path input buffers (always available even without desktop portal)
    enum class PathPopupMode {
        None,
        OpenAudio,
        OpenProject,
        SaveProject,
        ExportMidi,
        ExportStems,
    };
    PathPopupMode              popup_mode_        = PathPopupMode::None;
    bool                       open_popup_next_   = false;
    std::array<char, 1024>     path_input_buf_{};
    bool                       save_embed_stems_      = true;
    bool                       export_gated_stems_    = false;
    int                        separator_model_mode_  = 0; // 0=HTDemucs 6s (Fast), 1=Hybrid (HTDemucs->DeFormer), 2=DeFormer 12s (Full)
    int                        separation_speed_mode_ = 1; // 0=Balanced (50%), 1=Fast (25%), 2=Turbo (12.5%)
    bool                       auto_prune_silent_     = true;
    uint16_t                   stem_decode_mask_      = kStemMaskDefault10;
    std::string                auto_quantize_grid_    = "1/16";
    int                        worker_job_kind_       = 0; // 0=None, 1=Analyze, 2=Separate, 3=Transcribe, 4=SingleStem

    // Background Vulkan pipeline worker & granular telemetry
    std::unique_ptr<MidifierPipeline>       pipeline_;
    std::thread                             worker_thread_;
    std::atomic<bool>                       worker_busy_{false};
    std::atomic<bool>                       worker_cancel_requested_{false};
    std::atomic<float>                      worker_progress_{0.0f};
    std::atomic<float>                      worker_stage_progress_{0.0f};
    std::atomic<int>                        worker_stage_index_{0};
    std::chrono::steady_clock::time_point   worker_start_tp_{};
    bool                                    progress_overlay_minimized_ = false;
    bool                                    activity_log_autoscroll_    = false;
    std::mutex                              worker_mutex_;
    std::string                             worker_job_title_;
    std::string                             worker_stage_msg_;
    std::string                             worker_detail_msg_;
    std::vector<std::string>                worker_activity_log_;
    bool                                    worker_cancelled_notice_ = false;
    std::optional<PipelineSession>          completed_session_;
    std::optional<std::pair<StemKind, RawTrackTranscription>> completed_single_stem_;
    std::string                             worker_error_;

    struct QueuedExternalAction {
        std::filesystem::path path;
        std::string           action;
    };
    std::mutex                        ext_queue_mutex_;
    std::vector<QueuedExternalAction> ext_queue_;

    std::string status_msg_ = "Open or drop an audio file to measure BPM & bars.";
};

ImU32 stem_color_u32(StemKind stem, float alpha = 1.0f);
ImVec4 stem_color_vec4(StemKind stem, float alpha = 1.0f);
std::string midi_pitch_display_name(int pitch, bool is_drums);

} // namespace midifier
