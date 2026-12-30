#pragma once

#include "core/models.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace stem {

// Unified pure ggml-vulkan Meta FAIR Stem Fission engine (MIT license).
// Runs all three quantized GGUF variants natively on Vulkan/CPU:
//   1. `v1-small`          (444M, Q8_0 ~490 MiB): joint 4-stem (Vocals, Drums, Bass, Other)
//   2. `v1-large`          (1.03B, Q8_0 ~1.1 GiB): iterative 3-submodel 4-stem + lossless Other residual
//   3. `dereverb-v1-large` (909M, Q8_0 ~980 MiB): isolated Vocals -> Dry Vocals + lossless Reverb residual
class StemFissionSeparator final : public ISeparatorBackend {
public:
    StemFissionSeparator(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~StemFissionSeparator() override;

    std::string id() const override { return "stem_fission_" + variant_ + "_vulkan"; }
    const std::string& variant() const { return variant_; }
    bool is_dereverb() const { return variant_ == "dereverb-v1-large"; }
    bool is_large() const { return variant_ == "v1-large"; }

    // Full song separation implementing ISeparatorBackend (Vocals, Drums, Bass, Keys=Other).
    // For v1-large, skips submodels not requested in `ctl.stem_decode_mask` when Other is not needed (up to 3x faster!).
    std::array<StereoBuffer, kNumStems> separate(
        const StereoBuffer& mix,
        const JobControl&   ctl = {}) override;

    // Dedicated vocal de-reverb pass (for `dereverb-v1-large` GGUF):
    // Returns `{dry_vocals, reverb}` where `reverb = input - dry_vocals` (exact lossless residual).
    std::pair<StereoBuffer, StereoBuffer> dereverb_vocals(
        const StereoBuffer& vocals,
        const JobControl&   ctl = {});

    // Single-chunk direct inference helpers (used by overlap-add AND PyTorch numerical parity tests):
    // 1. Run PupuM2D AudioEncoder on a stereo chunk -> layer-normalized features [1024, depth+1, ceil(n/441)].
    std::vector<float> encode_chunk_features(
        const float* in_left,
        const float* in_right,
        int          n_samples,
        int&         out_frames) const;

    // 2. Run a single Separator submodel (0..num_submodels-1) on an 8s padded stereo chunk using precomputed features.
    //    Returns `sep_stems_` stereo buffers (4 for v1-small: drums/bass/other/vocals; 1 for v1-large & dereverb).
    std::vector<StereoBuffer> run_separator_submodel(
        const float*              in_left,
        const float*              in_right,
        int                       n_samples,
        const std::vector<float>& features,
        int                       feat_frames,
        int                       submodel_idx,
        int                       passes) const;

    int sample_rate() const { return sample_rate_; }
    int chunk_samples() const { return chunk_samples_; }
    int num_submodels() const { return num_submodels_; }
    int refinement_passes() const { return refinement_passes_; }

private:
    const VulkanEngine& engine_;
    GgufWeightStore     weights_;
    ggml_gallocr_t      work_allocr_ = nullptr;

    std::string variant_       = "v1-small";
    int         sample_rate_   = 44100;
    int         n_fft_         = 2048;
    int         hop_length_    = 441;
    int         chunk_samples_ = 352800; // 8.0 s

    // AudioEncoder (PupuM2D) config
    int  enc_sr_              = 24000;
    int  enc_n_fft_           = 1024;
    int  enc_hop_             = 240;
    int  enc_n_mels_          = 128;
    int  enc_dim_             = 1024;
    int  enc_depth_           = 24;
    int  enc_heads_           = 16;
    bool enc_loudest_channel_ = false;

    // Separator (SFC Axial RoFormer / U-Net) config
    int              sep_stems_          = 4;
    int              sep_dim_            = 384;
    int              sep_heads_          = 6;
    int              sep_bands_          = 128;
    int              sep_spectral_dim_   = 128;
    int              sep_spectral_heads_ = 4;
    int              sep_feature_layers_ = 25;
    int              refinement_passes_  = 0;
    int              conv_kernel_        = 9;
    bool             value_gain_         = true;
    bool             band_bias_          = false;
    bool             extend_edges_       = true;
    std::vector<int> strides_;
    int              num_submodels_      = 1;
    std::vector<std::string> submodel_stems_;
    std::string      residual_name_;

    // Embedded DSP tables & preloaded lightweight adapter layer-mix weights (allows freeing 0.45-1.1 GB GGUF host bytes!)
    std::vector<float> hann_1024_;
    std::vector<float> hann_2048_;
    std::vector<float> mel_fb_; // [128, 513] row-major
    std::vector<int>   mel_fb_lo_;
    std::vector<int>   mel_fb_hi_;
    struct AdapterMixHostWeights {
        std::vector<float> lw; // [n_layers, 1024]
        std::vector<float> lb; // [1024]
    };
    std::vector<std::vector<AdapterMixHostWeights>> adapter_host_weights_; // [submodel][adapter]

    // Pre-uploaded constant R_swap matrix [head_dim, head_dim] for 2D encoder rotary embedding
    ggml_tensor* enc_rope_swap_ = nullptr;

    // Persistent GPU-resident workspace buffers (reused across chunks/submodels -> zero per-chunk vkAllocateMemory!)
    struct GpuWorkCache;
    mutable std::unique_ptr<GpuWorkCache> gpu_cache_;
    void ensure_gpu_work_cache(int n_frames_expected, const std::vector<int>& layer_T) const;

    // Internal GPU stages (100% GPU-resident ping-pong trunk -> zero per-layer PCIe transfers, < 3 GB peak VRAM!)
    std::vector<std::vector<float>> compute_adapters(
        const std::vector<float>& features,
        int                       feat_frames,
        int                       submodel_idx,
        std::vector<int>&         out_adapter_frames) const;

    void run_spectral_encoder_gpu(
        const std::vector<float>& spec_c_f_t,
        int                       in_channels,
        int                       n_frames,
        int                       submodel_idx,
        int                       pass_step,
        ggml_tensor*              ad0_gpu,
        ggml_tensor*              dst_raw_1d) const;

    void run_axial_trunk_gpu(
        ggml_tensor*&                    buf_a_1d,
        ggml_tensor*&                    buf_b_1d,
        int                              n_frames,
        const std::vector<ggml_tensor*>& adapter_gpu,
        ggml_tensor*                     pos_gpu,
        int                              submodel_idx) const;

    std::vector<float> run_spectral_decoder_gpu(
        ggml_tensor* src_raw_1d,
        int          n_frames,
        int          out_channels,
        int          submodel_idx) const;
};

} // namespace stem
