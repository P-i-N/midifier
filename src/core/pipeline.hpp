#pragma once

#include "core/models.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace midifier {

struct PipelineConfig {
    std::filesystem::path models_dir;
    int                   vulkan_device = 0;
    bool                  force_cpu     = false;
    bool                  dynamic_tempo = true;
    TrackCleanupParams    cleanup;
};

struct PipelineSession {
    std::filesystem::path                         source_path;
    std::string                                   gpu_device_name;
    bool                                          used_vulkan  = true;
    int                                           sample_rate  = 44100;
    double                                        duration_sec = 0.0;
    BeatGrid                                      beat_grid;
    std::array<StereoBuffer, kNumStems>           stems_audio;
    std::array<float, kNumStems>                  stem_rms_db{};
    std::array<std::optional<RawTrackTranscription>, kNumStems> raw_transcriptions;
    std::array<UserEditOverlay, kNumStems>        overlays;
    std::vector<MidiTrackData>                    tracks;
    std::map<std::string, double>                 timings_sec;

    // Non-destructively recompute MIDI tracks from cached posteriors & user edit overlays (< 2 ms).
    const std::vector<MidiTrackData>& recompute_tracks(const TrackCleanupParams& params);

    void export_midi(const std::filesystem::path& output_path) const;
    std::vector<std::filesystem::path> export_stems(const std::filesystem::path& out_dir, bool include_gated = false) const;
    void save_summary_json(const std::filesystem::path& json_path) const;
};

std::filesystem::path discover_models_dir(const std::filesystem::path& override_dir = {});

class MidifierPipeline {
public:
    explicit MidifierPipeline(const PipelineConfig& cfg);

    const VulkanEngine&          engine() const { return *engine_; }
    const std::filesystem::path& models_dir() const { return models_dir_; }

    PipelineSession run_buffer(const StereoBuffer& audio, const std::filesystem::path& source_label = {});
    PipelineSession run_file(const std::filesystem::path& input_audio_path);

private:
    PipelineConfig                     cfg_;
    std::filesystem::path              models_dir_;
    std::unique_ptr<VulkanEngine>      engine_;
    std::unique_ptr<ISeparatorBackend> separator_;
    std::unique_ptr<IBeatBackend>      beat_tracker_;
    std::unique_ptr<IAmtBackend>       pitched_amt_;
    std::unique_ptr<IAmtBackend>       drum_amt_;
};

} // namespace midifier
