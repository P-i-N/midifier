#pragma once

#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"

#include "imgui.h"

#include <array>
#include <atomic>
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

    static void apply_midifier_theme();

    void set_spectrogram_hooks(SpectrogramTextureHooks hooks);
    void set_dialog_hooks(NativeDialogHooks hooks) { dialog_hooks_ = std::move(hooks); }

    // Load an existing session directly (used by unit tests & project loader)
    void set_project(MidifierProject project, const std::filesystem::path& project_path = {});

    // Asynchronous audio transcription & synchronous project/export actions
    void start_open_audio_async(const std::filesystem::path& audio_path);
    void start_retranscribe_stem_async(StemKind stem);
    bool is_busy() const { return worker_busy_.load(std::memory_order_acquire); }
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

    // Programmatic selection & tool accessors (useful for UI tests & screenshot capture)
    const std::set<int>& selected_note_ids() const { return selected_note_ids_; }
    void                 set_selected_notes(std::set<int> ids) { selected_note_ids_ = std::move(ids); }
    void                 set_tool(PianoRollTool t) { tool_ = t; }
    void                 set_pianoroll_scroll(float sec) { pianoroll_scroll_s_ = sec; }
    void                 set_timeline_scroll(float sec) { timeline_scroll_s_ = sec; }
    void                 select_stem(StemKind stem);

private:
    void poll_worker_and_queued_actions();
    void ensure_pipeline_initialized_on_worker();
    void rebuild_waveform_envelopes();
    void rebuild_selected_spectrogram();
    void release_spectrogram_texture();
    void on_tracks_or_edits_changed(bool rebuild_tempo = false);

    double snap_time(double time_sec, bool bypass_snap) const;
    double current_grid_step_sec(double ref_time_sec) const;
    void   format_musical_time(double time_sec, char* out_buf, size_t out_cap) const;

    void build_default_dock_layout(ImGuiID dockspace_id);
    void render_main_menu_bar();
    void render_transport_bar();
    void render_arrangement_timeline();
    void render_piano_roll();
    void render_track_inspector();
    void render_path_modal_popups();
    void handle_global_shortcuts();

    AudioEngine&          audio_;
    std::filesystem::path models_dir_;
    int                   vulkan_device_ = 0;
    bool                  force_cpu_     = false;

    MidifierProject       project_;
    bool                  has_session_ = false;
    std::filesystem::path current_project_path_;
    CommandHistory        history_;

    // Precomputed visualization caches
    std::array<WaveformEnvelope, kNumStems> waveforms_;
    SpectrogramImage                        spectrogram_cpu_;
    ImTextureID                             spectrogram_tex_  = ImTextureID_Invalid;
    int                                     spectrogram_stem_ = -1;
    float                                   spectrogram_opacity_ = 0.42f;
    SpectrogramTextureHooks                 spec_hooks_;
    NativeDialogHooks                       dialog_hooks_;

    // Piano Roll interactive state
    PianoRollTool  tool_               = PianoRollTool::Select;
    std::set<int>  selected_note_ids_;
    bool           follow_playhead_    = true;
    bool           show_velocity_lane_ = true;
    bool           show_pitchbend_lane_= true;
    float          timeline_scroll_s_  = 0.0f;
    float          pianoroll_scroll_s_ = 0.0f;
    int            pianoroll_center_pitch_ = 60;
    bool           need_zoom_to_fit_   = true;
    bool           dock_layout_built_  = false;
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
    bool                       save_embed_stems_  = true;
    bool                       export_gated_stems_= false;

    // Background Vulkan pipeline worker
    std::unique_ptr<MidifierPipeline> pipeline_;
    std::thread                       worker_thread_;
    std::atomic<bool>                 worker_busy_{false};
    std::atomic<float>                worker_progress_{0.0f};
    std::mutex                        worker_mutex_;
    std::string                       worker_stage_msg_;
    std::optional<PipelineSession>    completed_session_;
    std::optional<std::pair<StemKind, RawTrackTranscription>> completed_single_stem_;
    std::string                       worker_error_;

    struct QueuedExternalAction {
        std::filesystem::path path;
        std::string           action;
    };
    std::mutex                        ext_queue_mutex_;
    std::vector<QueuedExternalAction> ext_queue_;

    std::string status_msg_ = "Ready. Open or drop an audio file (.wav, .mp3, .flac) or .midifier project.";
};

ImU32 stem_color_u32(StemKind stem, float alpha = 1.0f);
ImVec4 stem_color_vec4(StemKind stem, float alpha = 1.0f);
std::string midi_pitch_display_name(int pitch, bool is_drums);

} // namespace midifier
