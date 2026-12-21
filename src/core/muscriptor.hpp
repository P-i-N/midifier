#pragma once

#include "core/models.hpp"
#include "core/types.hpp"
#include "core/vk_engine.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace midifier {

// Native C++20 ggml-vulkan implementation of MuScriptor (Kyutai + MireloAI, 2026)
// Causal Decoder-Only Transformer with persistent GPU-resident F16 KV-cache,
// exact 512-bin HTK Log-Mel conditioner, MT3_FULL_PLUS instrument conditioning,
// chunk-boundary prelude forcing, and stem-RMS velocity extraction.
//
// Compatible directly with DamRsn/muscriptor-gguf v1 checkpoints (small / medium / large,
// F16 or Q8_0) as well as tiny-ci parity fixtures.
class MuScriptorBackend final : public IAmtBackend {
public:
    MuScriptorBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path);
    ~MuScriptorBackend() override;

    std::string id() const override { return "muscriptor_vulkan"; }
    bool        supports_stem(StemKind stem) const override { return stem != StemKind::Sfx; }

    // Per-stem transcription with hard + soft MT3_FULL_PLUS instrument conditioning
    // and stem-RMS dynamic velocity estimation.
    RawTrackTranscription transcribe(
        const StereoBuffer& stem_audio,
        StemKind            stem,
        float               onset_threshold = 0.50f,
        float               frame_threshold = 0.30f,
        const JobControl&   ctl             = {}) override;

    // Multi-instrument full-mix transcription (routed into midifier's 12 StemKind slots).
    std::array<RawTrackTranscription, kNumStems> transcribe_mix(
        const StereoBuffer& mix_audio,
        const JobControl&   ctl = {});

    // Golden parity entry points for CTest numerical verification against PyTorch LMModel:
    // 1. Compute exact [T_mel, n_mels] log-mel spectrogram from 16 kHz mono chunk
    std::vector<float> compute_log_mel_chunk(const std::vector<float>& mono_16k) const;

    // 2. Run prefill + K autoregressive greedy steps from an explicit mono 16 kHz chunk,
    //    returning (prefill_logits[vocab_size], step_logits[K * vocab_size], sampled_tokens[K]).
    struct ParityTrace {
        std::vector<float> prefill_logits;
        std::vector<float> decode_logits; // flattened [K, vocab_size]
        std::vector<int>   tokens;        // length K
    };
    ParityTrace eval_chunk_parity(
        const std::vector<float>& mono_16k,
        const std::vector<int>&   instrument_group_ids,
        const std::vector<int>&   prompt_tokens,
        int                       num_decode_steps) const;

    int dim() const { return dim_; }
    int num_layers() const { return num_layers_; }
    int num_heads() const { return num_heads_; }
    int vocab_size() const { return vocab_size_; }

private:
    struct RuntimeCache;

    void ensure_runtime_cache(int max_seq) const;
    void build_sin_pos_table(int max_seq) const;

    // Run one forward step (prefill T > 1 at pos=0, or decode T == 1 at pos >= 1)
    // and return [vocab_size_] F32 logits for the last position.
    std::vector<float> eval_transformer_step(
        const std::vector<float>& hidden_t_d,
        int                       n_tokens,
        int                       pos_offset) const;

    // Build [T_prefill, dim_] input embeddings (wav_mel + dataset_name + instrument_group + BOS + tie prompt)
    std::vector<float> build_prefill_embeddings(
        const std::vector<float>& mono_chunk_16k,
        const std::vector<int>&   instrument_group_ids,
        const std::vector<int>&   tie_prompt_tokens) const;

    const VulkanEngine&                   engine_;
    GgufWeightStore                       weights_;
    mutable std::unique_ptr<RuntimeCache> cache_;

    // Architecture hyperparameters loaded from GGUF metadata
    int   dim_              = 1536;
    int   num_layers_       = 48;
    int   num_heads_        = 24;
    int   head_dim_         = 64;
    int   dim_ff_           = 6144;
    int   vocab_size_       = 1395;
    int   initial_token_id_ = 1395;
    int   logit_mask_start_ = 1393;
    float ln_eps_           = 1e-5f;
    float max_period_       = 10000.0f;

    // Audio frontend parameters
    int   sample_rate_      = 16000;
    int   n_fft_            = 2048;
    int   hop_length_       = 160;
    int   frame_rate_       = 100;
    int   n_mels_           = 512;
    float log_eps_          = 1e-6f;
    int   segment_samples_  = 80000;

    // Host-cached F32 conditioner tables & token embeddings for fast zero-sync pre/post work
    std::vector<float> stft_window_;     // [n_fft_]
    std::vector<float> mel_fb_;          // [n_mels_, n_fft_/2 + 1]
    std::vector<float> cond_proj_w_;     // [dim_, n_mels_]
    std::vector<float> cond_proj_b_;     // [dim_]
    std::vector<float> cond_inst_w_;     // [n_inst_rows, dim_]
    int                cond_inst_rows_ = 0;
    std::vector<float> cond_ds_w_;       // [n_ds_rows, dim_]
    int                cond_ds_rows_   = 0;
    std::vector<float> tok_embd_host_;   // [vocab_size_ + 1, dim_]
    int                tok_embd_rows_  = 0;

    mutable std::vector<float> sin_pos_table_; // [max_pos, dim_]
    mutable int                sin_pos_len_ = 0;
};

} // namespace midifier
