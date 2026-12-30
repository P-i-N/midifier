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
#include <utility>
#include <vector>

namespace stem {

class PipelineCancelledException final : public std::runtime_error {
public:
    PipelineCancelledException() : std::runtime_error("Pipeline operation cancelled.") {}
};

constexpr uint16_t kStemMaskAll12     = 0x0FFFu;
constexpr uint16_t kStemMaskMusical11 = 0x0BFFu; // All 11 musical stems (skips SFX slot 10)
constexpr uint16_t kStemMaskDefault10 = 0x09FFu; // Musical stems without Sitar (bit 9) or SFX (bit 10)
constexpr uint16_t kStemMaskBand7     = 0x013Fu; // Drums, Bass, Vocals, Piano, AcGtr, EGtr, Keys
constexpr uint16_t kStemMaskCore4     = 0x0107u; // Drums, Bass, Vocals, Keys

struct LiveBeatChunkEvent {
    double   t_start_sec      = 0.0;  // Completed chunk start (valid when has_completed_range)
    double   t_end_sec        = 0.0;  // Completed chunk end
    double   active_start_sec = -1.0; // Currently scanning chunk start (>= 0 while scanning)
    double   active_end_sec   = -1.0;
    bool     has_completed_range = false;
    bool     has_grid         = false;
    BeatGrid partial_grid;            // Incremental detected beats / bar pivots / shadows
};

struct LiveStemWindowEvent {
    double                              t_start_sec      = 0.0;  // Completed window start
    double                              t_end_sec        = 0.0;  // Completed window end
    double                              active_start_sec = -1.0; // Currently computing window start (>= 0 while active)
    double                              active_end_sec   = -1.0;
    int                                 sample_rate      = 44100;
    size_t                              start_frame      = 0;
    size_t                              total_frames     = 0;
    uint16_t                            stem_mask        = 0;    // Stems populated in `window_stems`
    bool                                is_final_pass    = true; // False during Hybrid HTDemucs pre-pass or RoFormer Pass 1
    std::array<StereoBuffer, kNumStems> window_stems;            // Normalized stereo slice for [start_frame, start_frame + len)
};

struct JobControl {
    const std::atomic<bool>*                             cancel_flag        = nullptr;
    // (local_progress_0_to_1, headline, detail, is_milestone_log)
    std::function<void(float, const std::string&, const std::string&, bool)> on_update = {};
    int                                                  gpu_yield_ms            = 0;
    float                                                separation_overlap      = 0.50f;
    uint16_t                                             stem_decode_mask        = kStemMaskDefault10;
    bool                                                 auto_prune_silent_stems = true;

    // Optional per-window dynamic stem mask hook (used by Hybrid HTDemucs -> DeFormer mode).
    std::function<uint16_t(double t_start_sec, double t_end_sec, uint16_t base_mask)> window_stem_mask_fn = {};

    // Optional live streaming hooks so the Studio UI can show waveform scans, BPM markers, stems & chords live!
    std::function<void(const LiveBeatChunkEvent&)>       on_beat_chunk  = {};
    std::function<void(const LiveStemWindowEvent&)>      on_stem_window = {};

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

// ============================================================================
// Production ggml-vulkan Backends
// ============================================================================

class BeatThisTracker final : public IBeatBackend {
public:
    BeatThisTracker(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~BeatThisTracker() override;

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
    bool                is_tiny_ci_      = false;
    int                 transformer_dim_ = 512;
    int                 n_heads_         = 16;
    int                 head_dim_        = 32;
    int                 n_layers_        = 6;
    int                 stem_dim_        = 32;
    std::vector<float>  slaney_mel_fb_;
    ggml_gallocr_t      work_allocr_     = nullptr;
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

} // namespace stem
