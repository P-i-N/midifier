#pragma once

#include "core/models.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace midifier {

using PipelineProgressCallback = std::function<void(float progress_0_to_1, const std::string& stage_message)>;

struct PipelineProgressUpdate {
    float       overall_progress = 0.0f; // 0.0 .. 1.0
    float       stage_progress   = 0.0f; // 0.0 .. 1.0 within current stage/window
    int         stage_index      = 0;    // 0=Init, 1=Decode, 2=Separate, 3=BeatTrack, 4=AMT, 5=PostProcess, 6=Done
    std::string headline;
    std::string detail;
    bool        is_log_event     = false;
};

using PipelineDetailedProgressCallback = std::function<void(const PipelineProgressUpdate& update)>;

enum class SeparatorKind : int {
    DeFormer12 = 0, // Detailed 12-stem latent De-Mix Transformer (DeFormer-S)
    HTDemucs6  = 1, // Fast 6-stem Hybrid Transformer Demucs (~50x faster: Drums, Bass, Vocals, Piano, Guitar, Keys/Other)
    Hybrid     = 2, // HTDemucs 6s pre-pass (Drums/Bass/Vocals/Piano + activity scan) -> selective DeFormer-S on guitar/other windows
};

struct PipelineConfig {
    std::filesystem::path models_dir;
    int                   vulkan_device           = 0;
    bool                  force_cpu               = false;
    bool                  dynamic_tempo           = true;
    SeparatorKind         separator_kind          = SeparatorKind::DeFormer12;
    float                 separation_overlap      = 0.50f; // 0.50=Balanced, 0.25=Fast (1.5x fewer windows), 0.125=Turbo
    uint16_t              stem_decode_mask        = kStemMaskDefault10; // Bitmask of stems decoded in Stage B (Sitar unchecked by default)
    bool                  auto_prune_silent_stems = true;  // Probe 4 windows on long songs to skip silent stems in Stage B
    std::array<AmtModelKind, kNumStems> track_amt_model{}; // Per-stem AMT model selection (default: Auto)
    TrackCleanupParams    cleanup;
};

struct PipelineSession {
    WorkflowStage                                 workflow_stage = WorkflowStage::Empty;
    std::filesystem::path                         source_path;
    std::string                                   gpu_device_name;
    bool                                          used_vulkan   = true;
    bool                                          dynamic_tempo = true;
    int                                           sample_rate   = 44100;
    double                                        duration_sec  = 0.0;
    double                                        song_start_sec = 0.0;
    double                                        song_end_sec   = 0.0;
    StereoBuffer                                  source_audio;
    BeatGrid                                      initial_beat_grid; // Original beat_this detection for Reset
    BeatGrid                                      source_beat_grid;  // Full-song edited grid (Stage 1 coords)
    BeatGrid                                      beat_grid;         // Active trimmed grid (Stage 2/3 & MIDI)
    std::array<StereoBuffer, kNumStems>           stems_audio;
    std::array<std::vector<TimeRange>, kNumStems> stem_silence_regions;
    std::array<float, kNumStems>                  stem_rms_db{};
    std::array<std::optional<RawTrackTranscription>, kNumStems> raw_transcriptions;
    std::array<UserEditOverlay, kNumStems>        overlays;
    std::array<TrackCleanupParams, kNumStems>     track_cleanup{};
    std::array<AmtModelKind, kNumStems>           track_amt_model{};
    std::array<int, kNumStems>                    track_gm_programs{};
    std::array<bool, kNumStems>                   track_force_active{};
    std::array<TrackMixerState, kNumStems>        track_mixer{};
    std::vector<MidiTrackData>                    tracks;
    std::map<std::string, double>                 timings_sec;

    PipelineSession();
    void init_track_defaults(const TrackCleanupParams& base_cleanup = {});

    // Non-destructively recompute MIDI tracks from per-track cleanup params, cached posteriors & user edit overlays (< 2 ms).
    const std::vector<MidiTrackData>& recompute_tracks();
    const std::vector<MidiTrackData>& recompute_tracks(const TrackCleanupParams& uniform_params);

    void export_midi(const std::filesystem::path& output_path) const;
    std::vector<std::filesystem::path> export_stems(const std::filesystem::path& out_dir, bool include_gated = false) const;
    void save_summary_json(const std::filesystem::path& json_path) const;
};

std::filesystem::path discover_models_dir(const std::filesystem::path& override_dir = {});
std::filesystem::path discover_default_soundfont(const std::filesystem::path& models_dir_override = {});

class MidifierPipeline {
public:
    explicit MidifierPipeline(
        const PipelineConfig&             cfg,
        const std::atomic<bool>*          cancel_flag = nullptr,
        PipelineDetailedProgressCallback  init_cb     = {});

    const VulkanEngine&          engine() const { return *engine_; }
    const std::filesystem::path& models_dir() const { return models_dir_; }
    bool                         has_fast_separator() const { return !fast_sep_model_path_.empty(); }
    bool                         has_muscriptor() const { return !muscriptor_model_path_.empty(); }
    bool                         has_some_vocal() const { return !some_model_path_.empty(); }
    AmtModelKind                 resolve_amt_model(StemKind stem, AmtModelKind requested) const;
    void                         set_separator_kind(SeparatorKind kind) { cfg_.separator_kind = kind; }
    void                         set_separation_overlap(float overlap) { cfg_.separation_overlap = overlap; }
    void                         set_stem_decode_mask(uint16_t mask) { cfg_.stem_decode_mask = mask; }
    void                         set_auto_prune_silent_stems(bool enabled) { cfg_.auto_prune_silent_stems = enabled; }

    RawTrackTranscription transcribe_single_stem(
        const StereoBuffer&              stem_audio,
        StemKind                         stem,
        const TrackCleanupParams&        params,
        const std::atomic<bool>*         cancel_flag    = nullptr,
        int                              gpu_yield_ms   = 0,
        PipelineDetailedProgressCallback detailed_cb    = {},
        AmtModelKind                     model_override = AmtModelKind::Auto);

    // Guided 3-Stage Interactive Workflow:
    // Stage 1: Fast decode + BPM/Metrum beat tracking (< 0.5s, lazy-loads only beat_this).
    PipelineSession analyze_audio_file(
        const std::filesystem::path&     input_audio_path,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

    // Stage 2: Separate stems strictly within [session.song_start_sec, session.song_end_sec].
    void separate_stems(
        PipelineSession&                 session,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

    // Stage 3: Transcribe active stems (respecting stem_silence_regions) with automatic quantization.
    void transcribe_stems(
        PipelineSession&                 session,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

    PipelineSession run_buffer(
        const StereoBuffer&              audio,
        const std::filesystem::path&     source_label = {},
        PipelineProgressCallback         progress_cb  = {},
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});
    PipelineSession run_file(
        const std::filesystem::path&     input_audio_path,
        PipelineProgressCallback         progress_cb = {},
        const std::atomic<bool>*         cancel_flag = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

private:
    void ensure_beat_tracker(const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);
    void ensure_separator_kind(SeparatorKind kind, const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);
    void ensure_separator(const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);
    void ensure_amt_backends(const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);
    IAmtBackend* ensure_amt_backend_for(
        StemKind                         stem,
        AmtModelKind                     requested,
        const std::atomic<bool>*         cancel_flag,
        PipelineDetailedProgressCallback cb,
        AmtModelKind*                    out_resolved = nullptr);
    std::array<StereoBuffer, kNumStems> separate_with_configured_backend(
        const StereoBuffer&              audio,
        const std::atomic<bool>*         cancel_flag,
        int                              gpu_yield_ms,
        float                            prog_lo,
        float                            prog_hi,
        PipelineDetailedProgressCallback detailed_cb);

    PipelineConfig                     cfg_;
    std::filesystem::path              models_dir_;
    std::filesystem::path              sep_model_path_;
    std::filesystem::path              fast_sep_model_path_;
    std::filesystem::path              beat_model_path_;
    std::filesystem::path              bp_model_path_;
    std::filesystem::path              ad_model_path_;
    std::filesystem::path              muscriptor_model_path_;
    std::filesystem::path              some_model_path_;
    std::unique_ptr<VulkanEngine>      engine_;
    std::unique_ptr<ISeparatorBackend> separator_;
    SeparatorKind                      loaded_sep_kind_ = SeparatorKind::DeFormer12;
    std::unique_ptr<IBeatBackend>      beat_tracker_;
    std::unique_ptr<IAmtBackend>       muscriptor_amt_;
    std::unique_ptr<IAmtBackend>       some_amt_;
    std::unique_ptr<IAmtBackend>       pitched_amt_;
    std::unique_ptr<IAmtBackend>       drum_amt_;
};

} // namespace midifier
