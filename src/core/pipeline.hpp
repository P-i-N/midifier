#pragma once

#include "core/models.hpp"
#include "core/time_stretch.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace stem {

using PipelineProgressCallback = std::function<void(float progress_0_to_1, const std::string& stage_message)>;

struct PipelineProgressUpdate {
    float       overall_progress = 0.0f; // 0.0 .. 1.0
    float       stage_progress   = 0.0f; // 0.0 .. 1.0 within current stage/window
    int         stage_index      = 0;    // 0=Init, 1=Decode, 2=Separate, 3=BeatTrack, 4=Warp/Analyze, 5=Done
    std::string headline;
    std::string detail;
    bool        is_log_event     = false;
};

using PipelineDetailedProgressCallback = std::function<void(const PipelineProgressUpdate& update)>;

struct PipelineConfig {
    std::filesystem::path models_dir;
    int                   vulkan_device           = 0;
    bool                  force_cpu               = false;
    bool                  dynamic_tempo           = true;
    SeparatorKind         separator_kind          = SeparatorKind::HTDemucs6;
    float                 separation_overlap      = 0.25f; // 0.50=Balanced, 0.25=Fast, 0.125=Turbo
    uint16_t              stem_decode_mask        = kStemMaskDefault10;
    bool                  auto_prune_silent_stems = true;
};

struct StemSession {
    WorkflowStage                                  workflow_stage = WorkflowStage::Empty;
    std::filesystem::path                          source_path;
    std::string                                    gpu_device_name;
    bool                                           used_vulkan         = true;
    bool                                           dynamic_tempo       = true;
    SeparatorKind                                  used_separator_kind = SeparatorKind::HTDemucs6;
    uint16_t                                       extracted_stem_mask = 0; // bit s = 1 if stem s was extracted (0 = skipped)
    int                                            sample_rate         = 44100;
    double                                         duration_sec   = 0.0;
    double                                         song_start_sec = 0.0;
    double                                         song_end_sec   = 0.0;

    StereoBuffer                                   source_audio;
    StereoBuffer                                   trimmed_source_audio; // Original mix sliced to [song_start_sec, song_end_sec] (for A/B ref)
    BeatGrid                                       initial_beat_grid;    // Original beat_this detection for Reset
    BeatGrid                                       source_beat_grid;     // Full-song edited grid (Stage 1 coords)
    BeatGrid                                       beat_grid;            // Trimmed original-timing grid

    // Beat-grid tempo straightening (non-destructive warp layer)
    TempoWarpConfig                                tempo_warp;
    TimeWarpMap                                    warp_map;
    BeatGrid                                       warped_beat_grid;
    StereoBuffer                                   warped_trimmed_source;
    std::array<StereoBuffer, kNumStems>            warped_stems_audio;

    // Separated stems & non-destructive edits
    std::array<StereoBuffer, kNumStems>            stems_audio;
    std::array<std::vector<DuckRegion>, kNumStems> stem_duck_regions;
    std::array<float, kNumStems>                   stem_rms_db{};
    std::array<StemMixerState, kNumStems>          track_mixer{};
    MasterPlaybackState                            master;

    // Harmonic analysis (chords, key/mode, sections) + synthesized Chords audio track (muted by default)
    HarmonicAnalysis                               harmony;
    ChordTrackMixerState                           chords_mixer;
    StereoBuffer                                   chords_synth_audio;

    // Non-destructive Stem Fission De-Reverb Vocal backup (instant Dry / Original Wet A/B toggle!)
    StereoBuffer                                   vocals_pre_dereverb_audio;
    StereoBuffer                                   vocals_dereverb_audio;
    StereoBuffer                                   vocals_reverb_audio;
    bool                                           vocals_dereverbed = false;

    std::map<std::string, double>                  timings_sec;

    StemSession();
    void init_defaults();

    bool has_warped_stems() const;
    bool has_dereverb_vocals() const { return !vocals_dereverb_audio.empty() && !vocals_pre_dereverb_audio.empty(); }
    void set_vocals_dereverb_active(bool dry_active);
    const std::array<StereoBuffer, kNumStems>& active_stems() const;
    const StereoBuffer&                        active_trimmed_source() const;
    const BeatGrid&                            active_beat_grid() const;
    double                                     active_duration_sec() const;

    // Recompute phase-locked tempo-warped stems & straightened beat grid for `tempo_warp.target_bpm`.
    void rebuild_tempo_warp(
        const std::atomic<bool>*   cancel_flag = nullptr,
        std::function<void(float)> progress_cb = {});

    // Run stem-aware Chord, Key, Scale/Mode & Song Section analysis on active stems & beat grid.
    void analyze_harmony_and_sections();
    // Synthesize / refresh the stereo Sine/Triangle Chords audio track from current `harmony` & `active_beat_grid()`.
    void rebuild_chords_synth_audio();

    // Export mixdown (Custom, Karaoke, Acapella, Minus-One presets) in WAV 16/24/32F, FLAC 16/24, or MP3 192/320.
    void export_mixdown(
        const std::filesystem::path& output_path,
        ExportPreset                 preset          = ExportPreset::CustomMix,
        ExportFormat                 fmt             = ExportFormat::Wav24,
        double                       range_start_sec = 0.0,
        double                       range_end_sec   = -1.0,
        bool                         bake_fx_and_key = true) const;

    // Batch-export individual active stems (with duck regions, EQ, pitch edits, warp & transpose optionally applied).
    std::vector<std::filesystem::path> export_stems(
        const std::filesystem::path& out_dir,
        ExportFormat                 fmt              = ExportFormat::Wav24,
        bool                         include_silent   = false,
        bool                         bake_fx_and_key  = true,
        double                       range_start_sec  = 0.0,
        double                       range_end_sec    = -1.0) const;

    void save_summary_json(const std::filesystem::path& json_path) const;
};

std::filesystem::path discover_models_dir(const std::filesystem::path& override_dir = {});

struct PipelineLiveCallbacks {
    // Stage 1: fired immediately after audio decodes so the waveform timeline appears at once
    std::function<void(const StereoBuffer& source_audio, const std::filesystem::path& source_path)> on_audio_decoded = {};
    // Stage 1: fired as each BeatThis! chunk starts & completes with incremental BeatGrid markers
    std::function<void(const LiveBeatChunkEvent& ev)> on_beat_chunk = {};
    // Stage 2 / Single-stem: fired as each separation window starts & fills stem waveforms
    std::function<void(const LiveStemWindowEvent& ev)> on_stem_window = {};
    // Stage 2: fired with incremental chords recognized from newly separated windows
    std::function<void(const HarmonicAnalysis& live_harmony)> on_live_harmony = {};
};

class StemPipeline {
public:
    explicit StemPipeline(
        const PipelineConfig&            cfg,
        const std::atomic<bool>*         cancel_flag = nullptr,
        PipelineDetailedProgressCallback init_cb     = {});

    const VulkanEngine&          engine() const { return *engine_; }
    const std::filesystem::path& models_dir() const { return models_dir_; }
    bool                         has_htdemucs() const { return !fast_sep_model_path_.empty(); }
    bool                         has_deformer() const { return !sep_model_path_.empty(); }
    bool                         has_roformer() const { return !roformer_model_path_.empty(); }
    bool                         has_fission_small() const { return !fission_small_model_path_.empty(); }
    bool                         has_fission_large() const { return !fission_large_model_path_.empty(); }
    bool                         has_fission_dereverb() const { return !fission_dereverb_model_path_.empty(); }

    void set_separator_kind(SeparatorKind kind) { cfg_.separator_kind = kind; }
    void set_separation_overlap(float overlap) { cfg_.separation_overlap = overlap; }
    void set_stem_decode_mask(uint16_t mask) { cfg_.stem_decode_mask = mask; }
    void set_auto_prune_silent_stems(bool enabled) { cfg_.auto_prune_silent_stems = enabled; }

    // Stage 1: Fast decode + BeatThis! BPM/metrum detection (< 0.5s, lazy-loads only beat_this).
    StemSession analyze_audio_file(
        const std::filesystem::path&     input_audio_path,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {},
        const PipelineLiveCallbacks*     live_cb      = nullptr);

    // Stage 2: Separate stems strictly within [session.song_start_sec, session.song_end_sec]
    // and apply optional Tempo Warp straightening if `session.tempo_warp.enabled`.
    void separate_stems(
        StemSession&                     session,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {},
        const PipelineLiveCallbacks*     live_cb      = nullptr);

    // On-demand single-stem extraction: runs the previously selected AI separator algorithm
    // (or DeFormer-S for 12-stem-only instruments) exclusively for `target_stem`, drops all other
    // outputs, updates only `target_stem` (including tempo warp if active), and marks it extracted.
    void extract_single_stem(
        StemSession&                     session,
        StemKind                         target_stem,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {},
        const PipelineLiveCallbacks*     live_cb      = nullptr);

    // Non-destructive Vocal De-Reverb using Meta Stem Fission `dereverb-v1-Large` (quantized Q8_0/Q4_0).
    // Preserves `session.vocals_pre_dereverb_audio` and `session.vocals_reverb_audio` for instant Dry/Wet A/B!
    void dereverb_session_vocals(
        StemSession&                     session,
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {},
        const PipelineLiveCallbacks*     live_cb      = nullptr);

    // Returns which backend will be executed when extracting `target_stem` under `preferred_kind`.
    SeparatorKind resolve_single_stem_backend(SeparatorKind preferred_kind, StemKind target_stem) const;

    // Release loaded Vulkan separator & beat-tracker model weights from VRAM (e.g. before running
    // large dereverb models on 8 GB GPUs). Models reload lazily on next use.
    void unload_models();

    // Headless one-shot run (used by stem-cli and automated tests)
    StemSession run_file(
        const std::filesystem::path&     input_audio_path,
        PipelineProgressCallback         progress_cb  = {},
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

    StemSession run_buffer(
        const StereoBuffer&              audio,
        const std::filesystem::path&     source_label = {},
        PipelineProgressCallback         progress_cb  = {},
        const std::atomic<bool>*         cancel_flag  = nullptr,
        int                              gpu_yield_ms = 0,
        PipelineDetailedProgressCallback detailed_cb  = {});

private:
    void ensure_beat_tracker(const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);
    void ensure_separator_kind(SeparatorKind kind, const std::atomic<bool>* cancel_flag, PipelineDetailedProgressCallback cb);

    std::array<StereoBuffer, kNumStems> separate_with_configured_backend(
        const StereoBuffer&              audio,
        const std::atomic<bool>*         cancel_flag,
        int                              gpu_yield_ms,
        float                            prog_lo,
        float                            prog_hi,
        PipelineDetailedProgressCallback detailed_cb,
        const std::function<void(const LiveStemWindowEvent&)>& on_stem_window = {});

    PipelineConfig                     cfg_;
    std::filesystem::path              models_dir_;
    std::filesystem::path              sep_model_path_;              // deformer-s-f16.gguf
    std::filesystem::path              fast_sep_model_path_;         // htdemucs-6s-f16.gguf
    std::filesystem::path              roformer_model_path_;         // mel-band-roformer-vocal-f16.gguf (M4)
    std::filesystem::path              fission_small_model_path_;    // stem-fission-v1-small-{q8_0,q4_0}.gguf
    std::filesystem::path              fission_large_model_path_;    // stem-fission-v1-large-{q8_0,q4_0}.gguf
    std::filesystem::path              fission_dereverb_model_path_; // stem-fission-dereverb-v1-large-{q8_0,q4_0}.gguf
    std::filesystem::path              beat_model_path_;             // beat-this-final0-f16.gguf
    std::unique_ptr<VulkanEngine>      engine_;
    std::unique_ptr<ISeparatorBackend> separator_;
    SeparatorKind                      loaded_sep_kind_ = SeparatorKind::HTDemucs6;
    std::unique_ptr<IBeatBackend>      beat_tracker_;
};

} // namespace stem
