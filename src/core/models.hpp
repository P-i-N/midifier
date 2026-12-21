#pragma once

#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace midifier {

class PipelineCancelledException final : public std::runtime_error {
public:
    PipelineCancelledException() : std::runtime_error("Pipeline operation cancelled.") {}
};

constexpr uint16_t kStemMaskAll12     = 0x0FFFu;
constexpr uint16_t kStemMaskMusical11 = 0x0BFFu; // All 11 musical stems (skips non-MIDI SFX slot 10)
constexpr uint16_t kStemMaskDefault10 = 0x09FFu; // Musical stems without Sitar (bit 9) or SFX (bit 10)
constexpr uint16_t kStemMaskBand7     = 0x013Fu; // Drums, Bass, Vocals, Piano, AcGtr, EGtr, Keys
constexpr uint16_t kStemMaskCore4     = 0x0107u; // Drums, Bass, Vocals, Keys

struct JobControl {
    const std::atomic<bool>*                             cancel_flag        = nullptr;
    // (local_progress_0_to_1, headline, detail, is_milestone_log)
    std::function<void(float, const std::string&, const std::string&, bool)> on_update = {};
    int                                                  gpu_yield_ms       = 0;
    float                                                separation_overlap      = 0.50f; // 0.50=Balanced, 0.25=Fast, 0.125=Turbo
    uint16_t                                             stem_decode_mask        = kStemMaskDefault10;
    bool                                                 auto_prune_silent_stems = true;  // Probe 4 windows on long tracks to skip silent Stage B stems

    // Optional per-window dynamic stem mask hook (used by Hybrid HTDemucs -> DeFormer mode).
    // Returns bitmask of stems to decode for [t_start_sec, t_end_sec]; returning 0 bypasses DeFormer completely on that window!
    std::function<uint16_t(double t_start_sec, double t_end_sec, uint16_t base_mask)> window_stem_mask_fn = {};

    bool is_cancelled() const {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire);
    }

    void check_cancelled() const {
        if (is_cancelled()) {
            throw PipelineCancelledException();
        }
    }
};

// ============================================================================
// Abstract Pluggable Interfaces
// ============================================================================

class ISeparatorBackend {
public:
    virtual ~ISeparatorBackend() = default;
    virtual std::string                         id() const = 0;
    virtual std::array<StereoBuffer, kNumStems> separate(
        const StereoBuffer& mix,
        const JobControl&   ctl = {}) = 0;
};

class IBeatBackend {
public:
    virtual ~IBeatBackend() = default;
    virtual std::string id() const = 0;
    virtual BeatGrid    track(
        const StereoBuffer& mix,
        bool                dynamic_tempo = true,
        const JobControl&   ctl           = {}) = 0;
};

class IAmtBackend {
public:
    virtual ~IAmtBackend() = default;
    virtual std::string           id() const = 0;
    virtual bool                  supports_stem(StemKind stem) const = 0;
    virtual RawTrackTranscription transcribe(
        const StereoBuffer& stem_audio,
        StemKind            stem,
        float               onset_threshold = 0.50f,
        float               frame_threshold = 0.30f,
        const JobControl&   ctl             = {}) = 0;
};

// ============================================================================
// Production ggml-vulkan Backends
// ============================================================================

class BasicPitchBackend final : public IAmtBackend {
public:
    BasicPitchBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~BasicPitchBackend() override;

    std::string id() const override { return "basic_pitch_vulkan"; }
    bool        supports_stem(StemKind stem) const override {
        return stem != StemKind::Drums && stem != StemKind::Sfx;
    }

    RawTrackTranscription transcribe(
        const StereoBuffer& stem_audio,
        StemKind            stem,
        float               onset_threshold = 0.50f,
        float               frame_threshold = 0.30f,
        const JobControl&   ctl             = {}) override;

    // Golden parity entry point for tiny-ci Conv2D test fixture [T, 264] -> (onset, frame, contour)
    std::tuple<std::vector<float>, std::vector<float>, std::vector<float>> eval_tiny_graph(
        const std::vector<float>& input_t_264,
        int                       n_frames) const;

private:
    std::vector<float> compute_hcqt_window(const float* audio_43844) const;
    void               eval_production_window(
                      const std::vector<float>& hcqt_8_172_264,
                      std::vector<float>&       out_onset,
                      std::vector<float>&       out_frame,
                      std::vector<float>&       out_contour) const;

    const VulkanEngine&    engine_;
    GgufWeightStore        weights_;
    mutable ggml_gallocr_t work_allocr_ = nullptr;
    bool                   is_tiny_ci_  = false;

    // Host-cached CQT2010v2 filterbank taps (9 octaves, 36 filters x 256 taps)
    std::vector<float> cqt_cos_;
    std::vector<float> cqt_sin_;
    std::vector<float> cqt_bias_;
    std::vector<float> cqt_lowpass_;
    std::vector<float> cqt_sqrt_len_;
    float              bn0_scale_ = 1.0f;
    float              bn0_bias_  = 0.0f;
};

class AdtofBackend final : public IAmtBackend {
public:
    AdtofBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path);

    std::string id() const override { return "adtof_vulkan"; }
    bool        supports_stem(StemKind stem) const override { return stem == StemKind::Drums; }

    RawTrackTranscription transcribe(
        const StereoBuffer& stem_audio,
        StemKind            stem,
        float               onset_threshold = 0.50f,
        float               frame_threshold = 0.30f,
        const JobControl&   ctl             = {}) override;

    // Evaluate [T, n_bands] spectrogram -> [T, 5] probabilities (handles both tiny-ci & production Frame_RNN)
    std::vector<float> eval_frames(const std::vector<float>& log_spec, int n_frames) const;

private:
    struct GruWeightsHost {
        int                in_size     = 0;
        int                hidden_size = 0;
        std::vector<float> w_hh_fw, b_ih_fw, b_hh_fw;
        std::vector<float> w_hh_bw, b_ih_bw, b_hh_bw;
        ggml_tensor*       w_ih_fw_vk = nullptr;
        ggml_tensor*       w_ih_bw_vk = nullptr;
    };

    const VulkanEngine&         engine_;
    GgufWeightStore             weights_;
    bool                        is_tiny_ci_ = false;
    int                         n_bands_    = 84;
    std::vector<float>          log_fb_;
    std::array<float, 5>        thresholds_{0.22f, 0.24f, 0.32f, 0.22f, 0.30f};
    std::vector<GruWeightsHost> gru_layers_;
};

class BeatThisTracker final : public IBeatBackend {
public:
    BeatThisTracker(const VulkanEngine& engine, const std::filesystem::path& gguf_path);

    std::string id() const override { return "beat_this_vulkan"; }
    BeatGrid    track(
        const StereoBuffer& mix,
        bool                dynamic_tempo = true,
        const JobControl&   ctl           = {}) override;

    // Evaluate [T, 128] log-mel chunk -> (beat_logits[T], downbeat_logits[T])
    std::pair<std::vector<float>, std::vector<float>> eval_chunk(
        const std::vector<float>& log_mel_t_128,
        int                       n_frames) const;

private:
    const VulkanEngine& engine_;
    GgufWeightStore     weights_;
    bool                is_tiny_ci_     = false;
    int                 transformer_dim_ = 512;
    int                 n_heads_         = 16;
    int                 head_dim_        = 32;
    int                 n_layers_        = 6;
    int                 stem_dim_        = 32;
    std::vector<float>  slaney_mel_fb_;
};

class DeFormerSeparator final : public ISeparatorBackend {
public:
    DeFormerSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~DeFormerSeparator() override;

    std::string                         id() const override { return "deformer_vulkan"; }
    std::array<StereoBuffer, kNumStems> separate(
        const StereoBuffer& mix,
        const JobControl&   ctl = {}) override;

    // Golden parity entry point for tiny-ci 12-stem De-Mix + FIS-RoPE graph [4, 64, T] -> [12, 4, 64, T]
    std::vector<float> eval_tiny_graph(const std::vector<float>& spec_ri_4_f_t, int f_bins, int t_frames) const;

private:
    struct RuntimeCache;

    struct BandCfg {
        float ratio  = 0.0f;
        int   stride = 1;
        int   kernel = 3;
    };

    void ensure_runtime_cache(int T, const std::vector<int>& skip_f, const std::vector<int>& skip_c) const;

    void separate_single_window_production(
        const float*                               in_left,
        const float*                               in_right,
        std::array<std::vector<float>, kNumStems>& out_left,
        std::array<std::vector<float>, kNumStems>& out_right,
        int                                        window_idx   = 0,
        int                                        window_count = 1,
        double                                     win_start_s  = 0.0,
        double                                     win_end_s    = 4.0,
        const JobControl&                          ctl          = {}) const;

    const VulkanEngine&           engine_;
    GgufWeightStore               weights_;
    mutable std::unique_ptr<RuntimeCache> cache_;
    bool                is_tiny_ci_      = false;
    int                 sample_rate_     = 44100;
    int                 n_fft_           = 4096;
    int                 hop_size_        = 1024;
    int                 segment_samples_ = 176400;
    int                 stft_padding_    = 752;
    int                 latent_freq_     = 186;
    int                 latent_time_     = 174;
    int                 slot_width_      = 512;
    int                 n_demix_layers_  = 6;
    float               mlp_ratio_       = 4.0f;
    int                 conv_kernel_     = 3;
    std::vector<int>    dims_{4, 256, 512};
    std::vector<BandCfg> bands_;
    std::vector<int>    band_depths_{3, 2, 1};
    std::vector<float>  band_compress_{4.0f, 4.0f, 4.0f};
    std::vector<float>  ola_window_;
};

} // namespace midifier
