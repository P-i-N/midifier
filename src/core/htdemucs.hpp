#pragma once

#include "core/models.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace midifier {

// Native C++20 ggml-vulkan implementation of Meta Research's MIT-licensed
// Hybrid Transformer Demucs 6-stem model (`htdemucs_6s`: drums, bass, other, vocals, guitar, piano).
// Runs ~30-50x faster than DeFormer-S 12-stem on RDNA3 GPUs while mapping the 6 separated stems
// cleanly into Midifier's 12-stem track architecture (Drums, Bass, Keys/Other, Vocals, E.Guitar, Piano).
class HTDemucsSeparator final : public ISeparatorBackend {
public:
    HTDemucsSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~HTDemucsSeparator() override;

    std::string id() const override { return "htdemucs_6s_vulkan"; }

    std::array<StereoBuffer, kNumStems> separate(
        const StereoBuffer& mix,
        const JobControl&   ctl = {}) override;

    // Evaluate a single stereo clip (<= segment_samples) -> 6 raw HTDemucs stems [s][L/R][n_samples]
    // Order: [0]=drums, [1]=bass, [2]=other, [3]=vocals, [4]=guitar, [5]=piano
    std::array<StereoBuffer, 6> separate_raw_window(
        const float* in_left,
        const float* in_right,
        int          n_samples) const;

private:
    const VulkanEngine&    engine_;
    GgufWeightStore        weights_;
    mutable ggml_gallocr_t work_allocr_ = nullptr;

    int sample_rate_     = 44100;
    int n_fft_           = 4096;
    int hop_length_      = 1024;
    int segment_samples_ = 343980;
    int depth_           = 4;
    int channels_        = 48;
    int t_layers_        = 5;
    int t_heads_         = 8;
    int n_sources_       = 6;

    std::vector<float> hann_window_;
};

} // namespace midifier
