#pragma once

#include "core/models.hpp"

#include <filesystem>
#include <utility>
#include <vector>

namespace midifier {

// Native ggml-vulkan OpenVPI SOME (Singing-Oriented MIDI Extractor, Gmidi_conform)
// Specialized for singing voice & monophonic expressive melodies (vibrato, slides, consonants).
class SomeVocalBackend final : public IAmtBackend {
public:
    SomeVocalBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~SomeVocalBackend() override;

    std::string id() const override { return "some_vocal_vulkan"; }
    bool        supports_stem(StemKind stem) const override {
        return stem != StemKind::Drums && stem != StemKind::Sfx;
    }

    RawTrackTranscription transcribe(
        const StereoBuffer& stem_audio,
        StemKind            stem,
        float               onset_threshold = 0.50f,
        float               frame_threshold = 0.30f,
        const JobControl&   ctl             = {}) override;

    // Parity & unit-test entry points matching modules/rmvpe/spec.py + Gmidi_conform
    std::vector<float> compute_log_mel(const std::vector<float>& mono_44k) const;
    std::pair<std::vector<float>, std::vector<float>> eval_mel(
        const std::vector<float>& mel_t_80,
        int                       n_frames) const;

private:
    const VulkanEngine&    engine_;
    GgufWeightStore        weights_;
    mutable ggml_gallocr_t work_allocr_ = nullptr;

    int   sample_rate_   = 44100;
    int   win_size_      = 2048;
    int   hop_size_      = 512;
    int   n_mels_        = 80;
    int   dim_           = 512;
    int   n_layers_      = 8;
    int   n_heads_       = 8;
    int   head_dim_      = 64;
    int   kernel_size_   = 31;
    int   midi_num_bins_ = 128;
    float midi_min_      = 0.0f;
    float midi_max_      = 127.0f;
    float midi_dev_      = 1.0f;
    float rest_thresh_   = 0.10f;

    std::vector<float> hann_window_;
    std::vector<float> mel_basis_; // [n_mels_, win_size_/2 + 1]
};

} // namespace midifier
