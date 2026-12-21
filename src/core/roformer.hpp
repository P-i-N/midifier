#pragma once

#include "core/models.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace stem {

// Pure ggml-vulkan KimberleyJSN Mel-Band RoFormer Vocal / Karaoke Separator (MIT).
// Separates ultra-clean Vocals (StemKind::Vocals) + exact lossless Instrumental residual
// (mix - Vocals -> StemKind::Keys). Can also be paired with HTDemucs 6s in RoFormerHybrid
// mode for crisp vocals + 5 clean instrumental stems.
class MelBandRoFormerSeparator final : public ISeparatorBackend {
public:
    MelBandRoFormerSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~MelBandRoFormerSeparator() override;

    std::string id() const override { return "mel_band_roformer_vulkan"; }

    std::array<StereoBuffer, kNumStems> separate(
        const StereoBuffer& mix,
        const JobControl&   ctl = {}) override;

    // Single-window direct vocal extraction (used for both overlap-add chunks and PyTorch parity verification).
    StereoBuffer separate_vocals_window(
        const float* in_left,
        const float* in_right,
        int          n_samples) const;

    int sample_rate() const { return sample_rate_; }
    int chunk_samples() const { return chunk_samples_; }

private:
    const VulkanEngine& engine_;
    GgufWeightStore     weights_;
    ggml_gallocr_t      work_allocr_ = nullptr;

    int sample_rate_   = 44100;
    int n_fft_         = 2048;
    int hop_length_    = 441;
    int chunk_samples_ = 352800; // 8.0 seconds
    int dim_           = 384;
    int depth_         = 6;
    int num_bands_     = 60;
    int heads_         = 8;
    int dim_head_      = 64;
    bool zero_dc_      = true;

    std::vector<float> hann_window_;
    std::vector<int>   band_widths_;    // [60] mono STFT bin count per mel band
    std::vector<int>   band_dim_in_;    // [60] = 4 * band_widths[b] (stereo real+imag)
    std::vector<int>   band_freq_off_;  // [60] offset into freq_indices_
    std::vector<int>   band_dim_off_;   // [60] offset in floats into packed frame
    int                total_dim_in_ = 0;
    std::vector<int>   freq_indices_;   // [1979] mono STFT bin indices concatenated across bands
    std::vector<float> inv_num_bands_;  // [1025] 1.0 / overlap_count per bin
};

} // namespace stem
