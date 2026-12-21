#include "core/muscriptor.hpp"

#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/postprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace midifier {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Exact port of muscriptor/utils/resample.py::ResampleFrac (Hann-windowed sinc, zeros=24, rolloff=0.945)
std::vector<float> resample_sinc_mono(const std::vector<float>& src, int old_sr, int new_sr) {
    if (src.empty() || old_sr <= 0 || new_sr <= 0 || old_sr == new_sr) {
        return src;
    }
    const int    g      = std::gcd(old_sr, new_sr);
    const int    o_sr   = old_sr / g;
    const int    n_sr   = new_sr / g;
    const int    zeros  = 24;
    const double roll   = 0.945;
    const double sr_eff = static_cast<double>(std::min(n_sr, o_sr)) * roll;
    const int    width  = static_cast<int>(std::ceil(static_cast<double>(zeros * o_sr) / sr_eff));
    const double ratio  = static_cast<double>(old_sr) / static_cast<double>(new_sr);
    const size_t out_n  = static_cast<size_t>(std::floor(static_cast<double>(src.size()) * n_sr / o_sr));
    const int64_t in_n  = static_cast<int64_t>(src.size());

    std::vector<float> out(out_n, 0.0f);
    const double scale_t = sr_eff / static_cast<double>(o_sr);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t j = 0; j < static_cast<int64_t>(out_n); ++j) {
        const double center = static_cast<double>(j) * ratio;
        const int64_t c_idx = static_cast<int64_t>(std::floor(center));
        const int64_t k0    = c_idx - width;
        const int64_t k1    = c_idx + width + 1;
        double acc          = 0.0;
        double wsum         = 0.0;
        for (int64_t k = k0; k <= k1; ++k) {
            const double t_raw = (static_cast<double>(k) - center) * scale_t;
            if (std::abs(t_raw) >= static_cast<double>(zeros)) continue;
            const double tp   = t_raw * kPi;
            const double sinc = (std::abs(tp) < 1e-12) ? 1.0 : (std::sin(tp) / tp);
            const double c_w  = std::cos(tp / (2.0 * static_cast<double>(zeros)));
            const double w    = sinc * c_w * c_w;
            const int64_t cl  = std::clamp<int64_t>(k, 0, in_n - 1);
            acc += static_cast<double>(src[static_cast<size_t>(cl)]) * w;
            wsum += w;
        }
        out[static_cast<size_t>(j)] = (std::abs(wsum) > 1e-12) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

// ----------------------------------------------------------------------------
// Exact MT3_FULL_PLUS Vocabulary & Event Decoder (muscriptor/tokenizer/mt3.py)
// ----------------------------------------------------------------------------

enum class EvType : uint8_t {
    Pad = 0,
    Eos = 1,
    Unk = 2,
    Shift = 3,
    Pitch = 4,
    Velocity = 5,
    Tie = 6,
    Program = 7,
    Drum = 8,
};

struct VocabEvent {
    EvType type  = EvType::Pad;
    int    value = 0;
};

constexpr int kTokPad          = 0;
constexpr int kTokEos          = 1;
constexpr int kTokUnk          = 2;
constexpr int kTokShiftBase    = 3;    // 3 .. 1003  (shift 0 .. 1000)
constexpr int kTokPitchBase    = 1004; // 1004 .. 1131 (pitch 0 .. 127)
constexpr int kTokVelBase      = 1132; // 1132 .. 1133 (velocity 0, 1)
constexpr int kTokTie          = 1134; // tie(0)
constexpr int kTokProgramBase  = 1135; // 1135 .. 1264 (program 0 .. 129)
constexpr int kTokDrumBase     = 1265; // 1265 .. 1392 (drum 0 .. 127)
constexpr int kMt3VocabSize    = 1393;
constexpr int kDrumProgram     = 128;

VocabEvent decode_token_id(int tok) {
    if (tok == kTokPad) return {EvType::Pad, 0};
    if (tok == kTokEos) return {EvType::Eos, 0};
    if (tok == kTokUnk) return {EvType::Unk, 0};
    if (tok >= kTokShiftBase && tok < kTokPitchBase) return {EvType::Shift, tok - kTokShiftBase};
    if (tok >= kTokPitchBase && tok < kTokVelBase) return {EvType::Pitch, tok - kTokPitchBase};
    if (tok >= kTokVelBase && tok < kTokTie) return {EvType::Velocity, tok - kTokVelBase};
    if (tok == kTokTie) return {EvType::Tie, 0};
    if (tok >= kTokProgramBase && tok < kTokDrumBase) return {EvType::Program, tok - kTokProgramBase};
    if (tok >= kTokDrumBase && tok < kMt3VocabSize) return {EvType::Drum, tok - kTokDrumBase};
    return {EvType::Unk, 0};
}

// MT3_FULL_PLUS group_id -> representative first GM program (exact match to mt3.py)
int group_id_to_rep_program(int gid) {
    static constexpr std::array<int, 36> kRepProg = {{
        0,   // 0  acoustic_piano
        2,   // 1  electric_piano
        8,   // 2  chromatic_percussion
        16,  // 3  organ
        24,  // 4  acoustic_guitar
        26,  // 5  clean_electric_guitar
        29,  // 6  distorted_electric_guitar
        32,  // 7  acoustic_bass
        33,  // 8  electric_bass
        40,  // 9  violin
        41,  // 10 viola
        42,  // 11 cello
        43,  // 12 contrabass
        46,  // 13 orchestral_harp
        47,  // 14 timpani
        48,  // 15 string_ensemble
        50,  // 16 synth_strings
        52,  // 17 voice
        55,  // 18 orchestra_hit
        56,  // 19 trumpet
        57,  // 20 trombone
        58,  // 21 tuba
        60,  // 22 french_horn
        61,  // 23 brass_section
        64,  // 24 soprano_and_alto_sax
        66,  // 25 tenor_sax
        67,  // 26 baritone_sax
        68,  // 27 oboe
        69,  // 28 english_horn
        70,  // 29 bassoon
        71,  // 30 clarinet
        72,  // 31 flutes
        80,  // 32 synth_lead
        88,  // 33 synth_pad
        100, // 34 fx100
        101, // 35 fx101
    }};
    if (gid >= 0 && gid < static_cast<int>(kRepProg.size())) return kRepProg[static_cast<size_t>(gid)];
    return -1;
}

// Map midifier StemKind -> MT3_FULL_PLUS instrument_group IDs for per-stem conditioning
std::vector<int> stem_to_mt3_group_ids(StemKind stem) {
    switch (stem) {
        case StemKind::Drums:       return {36};
        case StemKind::Bass:        return {8, 7};
        case StemKind::Vocals:      return {17};
        case StemKind::Piano:       return {0, 1};
        case StemKind::AcGuitar:    return {4};
        case StemKind::EGuitar:     return {5, 6};
        case StemKind::Wind:        return {19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
        case StemKind::PitchedPerc: return {2, 14};
        case StemKind::Keys:        return {32, 33, 3, 1, 0};
        case StemKind::Sitar:       return {4, 5};
        case StemKind::Strings:     return {15, 16, 9, 10, 11, 12, 13};
        case StemKind::Sfx:         return {};
    }
    return {};
}

// Route an unconstrained full-mix decoded GM program back to a midifier StemKind
StemKind program_to_stem_kind(int program, bool is_drum) {
    if (is_drum || program == kDrumProgram) return StemKind::Drums;
    if (program >= 32 && program <= 39) return StemKind::Bass;
    if (program >= 52 && program <= 54) return StemKind::Vocals;
    if (program >= 0 && program <= 7) return StemKind::Piano;
    if (program == 24 || program == 25) return StemKind::AcGuitar;
    if (program >= 26 && program <= 31) return StemKind::EGuitar;
    if (program >= 56 && program <= 79) return StemKind::Wind;
    if ((program >= 8 && program <= 15) || program == 47 || (program >= 112 && program <= 119)) return StemKind::PitchedPerc;
    if ((program >= 16 && program <= 23) || (program >= 80 && program <= 95)) return StemKind::Keys;
    if (program >= 104 && program <= 111) return StemKind::Sitar;
    if ((program >= 40 && program <= 51) || program == 55) return StemKind::Strings;
    return StemKind::Keys;
}

// Build boolean forbidden mask [vocab_size] matching MT3Tokenizer::forbidden_token_ids
std::vector<uint8_t> build_forbidden_mask(const std::vector<int>& allowed_gids, int vocab_size, int logit_mask_start) {
    std::vector<uint8_t> forb(static_cast<size_t>(vocab_size), 0);
    for (int t = logit_mask_start; t < vocab_size; ++t) {
        forb[static_cast<size_t>(t)] = 1;
    }
    if (allowed_gids.empty()) return forb;

    bool allow_drums = false;
    std::set<int> allowed_progs;
    for (int gid : allowed_gids) {
        if (gid == 36) {
            allow_drums = true;
        } else {
            const int rep = group_id_to_rep_program(gid);
            if (rep >= 0) allowed_progs.insert(rep);
        }
    }

    for (int t = 0; t < std::min(vocab_size, kMt3VocabSize); ++t) {
        const VocabEvent ev = decode_token_id(t);
        if (ev.type == EvType::Program && !allowed_progs.contains(ev.value)) {
            forb[static_cast<size_t>(t)] = 1;
        } else if (ev.type == EvType::Drum && !allow_drums) {
            forb[static_cast<size_t>(t)] = 1;
        }
    }
    return forb;
}

// Exact port of muscriptor/events.py::OpenNoteTracker
struct DecodedNote {
    bool   is_drum = false;
    int    program = 0;
    int    pitch   = 60;
    double onset   = 0.0;
    double offset  = 0.01;
};

class OpenNoteTracker {
public:
    explicit OpenNoteTracker(int frame_rate = 100) : frame_rate_(frame_rate) {}

    void start_chunk(double seek_time, double next_seek_time, bool has_next, std::vector<DecodedNote>& out) {
        if (chunk_started_ && in_prologue_) {
            close_all_open(seek_time_, out);
        }
        seek_time_      = seek_time;
        next_seek_time_ = next_seek_time;
        has_next_       = has_next;
        start_tick_     = static_cast<int>(std::llround(seek_time * frame_rate_));
        tick_state_     = start_tick_;
        has_program_    = false;
        has_velocity_   = false;
        in_prologue_    = true;
        skip_rest_      = false;
        tie_set_.clear();
        chunk_started_  = true;
    }

    void feed_token(int tok, std::vector<DecodedNote>& out) {
        const VocabEvent ev = decode_token_id(tok);

        if (in_prologue_) {
            if (ev.type == EvType::Tie) {
                in_prologue_  = false;
                has_velocity_ = false;
                std::vector<std::pair<int, int>> ended;
                for (const auto& [k, _] : open_) {
                    if (!tie_set_.contains(k)) ended.push_back(k);
                }
                for (const auto& k : ended) {
                    const double ons = open_[k];
                    open_.erase(k);
                    out.push_back({false, k.first, k.second, ons, seek_time_});
                }
                return;
            }
            if (ev.type == EvType::Shift) {
                in_prologue_ = false;
                skip_rest_   = true;
                close_all_open(seek_time_, out);
                return;
            }
            if (ev.type == EvType::Program) {
                program_     = ev.value;
                has_program_ = true;
            } else if (ev.type == EvType::Pitch && has_program_) {
                tie_set_.insert({program_, ev.value});
            }
            return;
        }

        if (skip_rest_) return;

        if (ev.type == EvType::Shift) {
            if (ev.value > 0) tick_state_ = start_tick_ + ev.value;
        } else if (ev.type == EvType::Program) {
            program_     = ev.value;
            has_program_ = true;
        } else if (ev.type == EvType::Velocity) {
            velocity_     = ev.value;
            has_velocity_ = true;
        } else if (ev.type == EvType::Drum) {
            const double t = static_cast<double>(tick_state_) / static_cast<double>(frame_rate_);
            if (!has_next_ || t < next_seek_time_) {
                out.push_back({true, kDrumProgram, ev.value, t, t + 0.10});
            }
        } else if (ev.type == EvType::Pitch) {
            if (!has_program_ || !has_velocity_) return;
            const double t = static_cast<double>(tick_state_) / static_cast<double>(frame_rate_);
            if (has_next_ && t >= next_seek_time_) return;
            const auto key = std::make_pair(program_, ev.value);
            auto it        = open_.find(key);
            if (it != open_.end()) {
                out.push_back({false, key.first, key.second, it->second, t});
                open_.erase(it);
            }
            if (velocity_ > 0) {
                open_[key] = t;
            }
        }
    }

    void finish(std::vector<DecodedNote>& out) {
        if (chunk_started_ && in_prologue_) {
            close_all_open(seek_time_, out);
            return;
        }
        for (const auto& [k, ons] : open_) {
            out.push_back({false, k.first, k.second, ons, ons + 0.05});
        }
        open_.clear();
    }

    // Build exact tie prologue token sequence for prelude forcing on next chunk
    std::vector<int> tie_section_tokens() const {
        std::vector<int> toks;
        int cur_prog     = -1;
        for (const auto& [k, _] : open_) {
            if (k.first != cur_prog) {
                toks.push_back(kTokProgramBase + k.first);
                cur_prog = k.first;
            }
            toks.push_back(kTokPitchBase + k.second);
        }
        toks.push_back(kTokTie);
        return toks;
    }

private:
    void close_all_open(double t, std::vector<DecodedNote>& out) {
        for (const auto& [k, ons] : open_) {
            out.push_back({false, k.first, k.second, ons, t});
        }
        open_.clear();
    }

    int                             frame_rate_ = 100;
    std::map<std::pair<int, int>, double> open_;
    double                          seek_time_      = 0.0;
    double                          next_seek_time_ = 0.0;
    bool                            has_next_       = false;
    int                             start_tick_     = 0;
    int                             tick_state_     = 0;
    int                             program_        = 0;
    bool                            has_program_    = false;
    int                             velocity_       = 0;
    bool                            has_velocity_   = false;
    bool                            in_prologue_    = true;
    bool                            skip_rest_      = false;
    std::set<std::pair<int, int>>   tie_set_;
    bool                            chunk_started_  = false;
};

// Estimate expressive MIDI velocity (34..122) from local stem audio RMS at each note onset
void assign_audio_rms_velocities(const StereoBuffer& audio, std::vector<NoteEvent>& notes) {
    if (notes.empty() || audio.empty() || audio.sample_rate <= 0) return;

    const auto mono      = stereo_to_mono(audio);
    const int sr         = audio.sample_rate;
    const size_t n_samp  = mono.size();
    const size_t win_len = static_cast<size_t>(std::max(1, sr / 20)); // 50 ms onset window

    std::vector<double> rms_vals(notes.size(), 0.0);
    for (size_t i = 0; i < notes.size(); ++i) {
        const size_t f0 = static_cast<size_t>(std::clamp<int64_t>(
            std::llround(notes[i].onset_sec * sr), 0, static_cast<int64_t>(n_samp - 1)));
        const size_t f1 = std::min(n_samp, f0 + win_len);
        double sq = 0.0;
        for (size_t f = f0; f < f1; ++f) {
            sq += static_cast<double>(mono[f]) * static_cast<double>(mono[f]);
        }
        rms_vals[i] = std::sqrt(sq / static_cast<double>(std::max<size_t>(1, f1 - f0)) + 1e-12);
    }

    std::vector<double> sorted_r = rms_vals;
    std::sort(sorted_r.begin(), sorted_r.end());
    const double ref_r = std::max(1e-5, sorted_r[static_cast<size_t>(0.96 * static_cast<double>(sorted_r.size() - 1))]);

    for (size_t i = 0; i < notes.size(); ++i) {
        const double norm = std::clamp(rms_vals[i] / ref_r, 0.04, 1.25);
        notes[i].velocity = std::clamp(static_cast<int>(std::llround(32.0 + 90.0 * std::pow(norm, 0.55))), 28, 124);
    }
}

ggml_tensor* layer_norm_1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

} // namespace

// ============================================================================
// Persistent GPU KV-Cache & Graph Allocator
// ============================================================================

struct MuScriptorBackend::RuntimeCache {
    int                         max_seq        = 0;
    ggml_context*               kv_ctx         = nullptr;
    ggml_backend_buffer_t       kv_buf         = nullptr;
    std::vector<ggml_tensor*>   k_cache; // [num_layers] each [head_dim, max_seq, num_heads, 1] F16
    std::vector<ggml_tensor*>   v_cache; // [num_layers] each [head_dim, max_seq, num_heads, 1] F16
    ggml_gallocr_t              prefill_allocr = nullptr;
    ggml_gallocr_t              decode_allocr  = nullptr;

    ~RuntimeCache() {
        if (prefill_allocr) ggml_gallocr_free(prefill_allocr);
        if (decode_allocr) ggml_gallocr_free(decode_allocr);
        if (kv_buf) ggml_backend_buffer_free(kv_buf);
        if (kv_ctx) ggml_free(kv_ctx);
    }
};

MuScriptorBackend::MuScriptorBackend(const VulkanEngine& engine, const std::filesystem::path& gguf_path)
    : engine_(engine) {
    weights_.load(gguf_path, &engine_);

    dim_              = static_cast<int>(weights_.get_u32("muscriptor.embedding_length", 1536));
    num_layers_       = static_cast<int>(weights_.get_u32("muscriptor.block_count", 48));
    num_heads_        = static_cast<int>(weights_.get_u32("muscriptor.attention.head_count", 24));
    head_dim_         = static_cast<int>(weights_.get_u32("muscriptor.attention.head_dim", dim_ / std::max(1, num_heads_)));
    dim_ff_           = static_cast<int>(weights_.get_u32("muscriptor.feed_forward_length", dim_ * 4));
    vocab_size_       = static_cast<int>(weights_.get_u32("muscriptor.vocab_size", 1395));
    initial_token_id_ = static_cast<int>(weights_.get_u32("muscriptor.initial_token_id", vocab_size_));
    logit_mask_start_ = static_cast<int>(weights_.get_u32("muscriptor.logit_mask_start", std::min(vocab_size_, 1393)));
    ln_eps_           = weights_.get_f32("muscriptor.attention.layer_norm_epsilon", 1e-5f);
    max_period_       = weights_.get_f32("muscriptor.position_embedding.max_period", 10000.0f);

    sample_rate_      = static_cast<int>(weights_.get_u32("muscriptor.audio.sample_rate", 16000));
    n_fft_            = static_cast<int>(weights_.get_u32("muscriptor.audio.n_fft", 2048));
    hop_length_       = static_cast<int>(weights_.get_u32("muscriptor.audio.hop_length", 160));
    frame_rate_       = static_cast<int>(weights_.get_u32("muscriptor.audio.frame_rate", 100));
    n_mels_           = static_cast<int>(weights_.get_u32("muscriptor.audio.n_mels", 512));
    log_eps_          = weights_.get_f32("muscriptor.audio.log_eps", 1e-6f);
    segment_samples_  = sample_rate_ * 5; // 5.0-second training window

    // Read small conditioner tables onto host F32 once for ultra-fast chunk setup
    stft_window_ = weights_.read_tensor_f32("cond.stft_window");
    mel_fb_      = weights_.read_tensor_f32("cond.mel_fb.weight");
    cond_proj_w_ = weights_.read_tensor_f32("cond.proj.weight");
    cond_proj_b_ = weights_.read_tensor_f32("cond.proj.bias");
    cond_inst_w_ = weights_.read_tensor_f32("cond.instrument_group.weight");
    cond_ds_w_   = weights_.read_tensor_f32("cond.dataset_name.weight");
    tok_embd_host_ = weights_.read_tensor_f32("token_embd.weight");

    cond_inst_rows_ = static_cast<int>(cond_inst_w_.size() / static_cast<size_t>(dim_));
    cond_ds_rows_   = static_cast<int>(cond_ds_w_.size() / static_cast<size_t>(dim_));
    tok_embd_rows_  = static_cast<int>(tok_embd_host_.size() / static_cast<size_t>(dim_));
}

MuScriptorBackend::~MuScriptorBackend() = default;

void MuScriptorBackend::build_sin_pos_table(int max_seq) const {
    if (sin_pos_len_ >= max_seq) return;
    sin_pos_len_ = max_seq;
    sin_pos_table_.resize(static_cast<size_t>(max_seq) * static_cast<size_t>(dim_), 0.0f);

    const int half = dim_ / 2;
    std::vector<double> inv_scale(static_cast<size_t>(half), 1.0);
    for (int i = 0; i < half; ++i) {
        const double exp = (half > 1) ? (static_cast<double>(i) / static_cast<double>(half - 1)) : 0.0;
        inv_scale[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(max_period_), exp);
    }

    for (int pos = 0; pos < max_seq; ++pos) {
        float* row = sin_pos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
        for (int i = 0; i < half; ++i) {
            const double phase = static_cast<double>(pos) * inv_scale[static_cast<size_t>(i)];
            row[i]        = static_cast<float>(std::cos(phase));
            row[half + i] = static_cast<float>(std::sin(phase));
        }
    }
}

void MuScriptorBackend::ensure_runtime_cache(int max_seq) const {
    build_sin_pos_table(max_seq);
    if (cache_ && cache_->max_seq >= max_seq) return;

    auto next     = std::make_unique<RuntimeCache>();
    next->max_seq = max_seq;

    const size_t n_tensors = static_cast<size_t>(num_layers_) * 2 + 8;
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * n_tensors + 4096;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    next->kv_ctx  = ggml_init(ip);
    if (!next->kv_ctx) {
        throw std::runtime_error("Failed creating ggml context for MuScriptor KV-cache");
    }

    // Store KV-cache in F16 on Vulkan (saves 50% VRAM & matches KHR_coopmat FlashAttention directly!)
    const ggml_type kv_type = engine_.is_vulkan() ? GGML_TYPE_F16 : GGML_TYPE_F32;
    next->k_cache.resize(static_cast<size_t>(num_layers_), nullptr);
    next->v_cache.resize(static_cast<size_t>(num_layers_), nullptr);
    for (int l = 0; l < num_layers_; ++l) {
        next->k_cache[static_cast<size_t>(l)] = ggml_new_tensor_4d(next->kv_ctx, kv_type, head_dim_, max_seq, num_heads_, 1);
        next->v_cache[static_cast<size_t>(l)] = ggml_new_tensor_4d(next->kv_ctx, kv_type, head_dim_, max_seq, num_heads_, 1);
    }

    next->kv_buf = ggml_backend_alloc_ctx_tensors(next->kv_ctx, engine_.backend());
    if (!next->kv_buf) {
        throw std::runtime_error("Failed allocating MuScriptor GPU KV-cache buffer");
    }
    next->prefill_allocr = ggml_gallocr_new(engine_.buffer_type());
    next->decode_allocr  = ggml_gallocr_new(engine_.buffer_type());
    cache_               = std::move(next);
}

std::vector<float> MuScriptorBackend::compute_log_mel_chunk(const std::vector<float>& mono_16k) const {
    const auto spec    = stft_1d(mono_16k, n_fft_, hop_length_, stft_window_, /*normalized=*/false, /*center=*/true);
    const auto mag     = spec.magnitude(); // [n_bins, T_mel], power=1.0
    const int n_bins   = spec.n_bins;
    const int n_frames = spec.n_frames;

    std::vector<float> log_mel(static_cast<size_t>(n_frames) * static_cast<size_t>(n_mels_), 0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < n_frames; ++t) {
        float* dst = log_mel.data() + static_cast<size_t>(t) * static_cast<size_t>(n_mels_);
        for (int m = 0; m < n_mels_; ++m) {
            const float* fb_row = mel_fb_.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
            float acc = 0.0f;
            for (int f = 0; f < n_bins; ++f) {
                acc += mag[static_cast<size_t>(f) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] * fb_row[f];
            }
            dst[m] = std::log(acc + log_eps_);
        }
    }
    return log_mel;
}

std::vector<float> MuScriptorBackend::build_prefill_embeddings(
    const std::vector<float>& mono_chunk_16k,
    const std::vector<int>&   instrument_group_ids,
    const std::vector<int>&   tie_prompt_tokens) const {
    // 1. Audio mel spectrogram [T_mel, n_mels_] -> linear projection -> [T_mel, dim_]
    const std::vector<float> log_mel = compute_log_mel_chunk(mono_chunk_16k);
    const int t_mel        = static_cast<int>(log_mel.size() / static_cast<size_t>(n_mels_));
    const int valid_frames = static_cast<int>(mono_chunk_16k.size()) / std::max(1, hop_length_);

    std::vector<float> wav_emb(static_cast<size_t>(t_mel) * static_cast<size_t>(dim_), 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < t_mel; ++t) {
        if (t >= valid_frames) continue; // Exact match to length_to_mask(lengths, max_len=t_mel)
        const float* mel_row = log_mel.data() + static_cast<size_t>(t) * static_cast<size_t>(n_mels_);
        float*       out_row = wav_emb.data() + static_cast<size_t>(t) * static_cast<size_t>(dim_);
        for (int d = 0; d < dim_; ++d) {
            const float* w_row = cond_proj_w_.data() + static_cast<size_t>(d) * static_cast<size_t>(n_mels_);
            float acc = cond_proj_b_[static_cast<size_t>(d)];
            for (int m = 0; m < n_mels_; ++m) {
                acc += mel_row[m] * w_row[m];
            }
            out_row[d] = acc;
        }
    }

    // 2. Exact reverse-prepend order matching lm.py::LMModel.forward:
    //    [self_wav (t_mel), dataset_name (1), instrument_group (L_ig), BOS (initial_token_id_), tie_prompt_tokens...]
    const int n_inst = instrument_group_ids.empty() ? 1 : static_cast<int>(instrument_group_ids.size());
    const int n_toks = 1 + static_cast<int>(tie_prompt_tokens.size());
    const int total  = t_mel + 1 + n_inst + n_toks;

    build_sin_pos_table(total + 64);
    std::vector<float> seq(static_cast<size_t>(total) * static_cast<size_t>(dim_), 0.0f);

    // Copy self_wav embeddings [0 .. t_mel - 1]
    std::memcpy(seq.data(), wav_emb.data(), wav_emb.size() * sizeof(float));
    int cursor = t_mel;

    // dataset_name = None -> ClassConditioner: tokenize(-1) -> 0 -> embed(0 + 1 = 1)
    {
        const int ds_idx = std::clamp(1, 0, std::max(0, cond_ds_rows_ - 1));
        std::memcpy(
            seq.data() + static_cast<size_t>(cursor) * static_cast<size_t>(dim_),
            cond_ds_w_.data() + static_cast<size_t>(ds_idx) * static_cast<size_t>(dim_),
            static_cast<size_t>(dim_) * sizeof(float));
        ++cursor;
    }

    // instrument_group -> ClassConditioner: None -> embed[1]; gid -> embed[gid + 2]
    if (instrument_group_ids.empty()) {
        const int ig_idx = std::clamp(1, 0, std::max(0, cond_inst_rows_ - 1));
        std::memcpy(
            seq.data() + static_cast<size_t>(cursor) * static_cast<size_t>(dim_),
            cond_inst_w_.data() + static_cast<size_t>(ig_idx) * static_cast<size_t>(dim_),
            static_cast<size_t>(dim_) * sizeof(float));
        ++cursor;
    } else {
        for (int gid : instrument_group_ids) {
            const int ig_idx = std::clamp(gid + 2, 0, std::max(0, cond_inst_rows_ - 1));
            std::memcpy(
                seq.data() + static_cast<size_t>(cursor) * static_cast<size_t>(dim_),
                cond_inst_w_.data() + static_cast<size_t>(ig_idx) * static_cast<size_t>(dim_),
                static_cast<size_t>(dim_) * sizeof(float));
            ++cursor;
        }
    }

    // Initial BOS token + optional forced tie prologue tokens
    auto append_tok = [&](int tok_id) {
        const int idx = std::clamp(tok_id, 0, std::max(0, tok_embd_rows_ - 1));
        std::memcpy(
            seq.data() + static_cast<size_t>(cursor) * static_cast<size_t>(dim_),
            tok_embd_host_.data() + static_cast<size_t>(idx) * static_cast<size_t>(dim_),
            static_cast<size_t>(dim_) * sizeof(float));
        ++cursor;
    };
    append_tok(initial_token_id_);
    for (int pt : tie_prompt_tokens) {
        append_tok(pt);
    }

    // Add FP32 sinusoidal positional embeddings for positions [0 .. total - 1]
    for (int pos = 0; pos < total; ++pos) {
        float*       dst = seq.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
        const float* pe  = sin_pos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
        for (int d = 0; d < dim_; ++d) {
            dst[d] += pe[d];
        }
    }
    return seq;
}

std::vector<float> MuScriptorBackend::eval_transformer_step(
    const std::vector<float>& hidden_t_d,
    int                       n_tokens,
    int                       pos_offset) const {
    const int n_kv = pos_offset + n_tokens;
    ensure_runtime_cache(std::max(n_kv + 32, 2600));

    const size_t max_nodes = static_cast<size_t>(num_layers_) * 36 + 64;
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 65536;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) throw std::runtime_error("Failed creating ggml context for MuScriptor step");

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, max_nodes, false);

    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_, n_tokens);
    ggml_set_input(x);

    ggml_tensor* causal_mask = nullptr;
    if (n_tokens > 1) {
        causal_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_set_input(causal_mask);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const size_t qkv_row_b = static_cast<size_t>(3 * dim_) * sizeof(float);
    const size_t hd_b      = static_cast<size_t>(head_dim_) * sizeof(float);
    const size_t d_b       = static_cast<size_t>(dim_) * sizeof(float);

    for (int l = 0; l < num_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        // 1. Pre-Norm Self-Attention (fused NORM_MUL_ADD -> QKV matmul -> KV-cache -> FlashAttn -> OutProj)
        ggml_tensor* h_norm = layer_norm_1d(
            ctx, x, weights_.tensor(p + "attn_norm.weight"), weights_.tensor(p + "attn_norm.bias"), ln_eps_);
        ggml_tensor* qkv = ggml_mul_mat(ctx, weights_.tensor(p + "attn_qkv.weight"), h_norm); // [3*D, T]

        ggml_tensor* q_raw = ggml_view_3d(ctx, qkv, head_dim_, num_heads_, n_tokens, hd_b, qkv_row_b, 0);
        ggml_tensor* k_raw = ggml_view_3d(ctx, qkv, head_dim_, num_heads_, n_tokens, hd_b, qkv_row_b, d_b);
        ggml_tensor* v_raw = ggml_view_3d(ctx, qkv, head_dim_, num_heads_, n_tokens, hd_b, qkv_row_b, 2 * d_b);

        ggml_tensor* q_t = ggml_cont(ctx, ggml_permute(ctx, q_raw, 0, 2, 1, 3)); // [HD, T, H]
        ggml_tensor* k_t = ggml_permute(ctx, k_raw, 0, 2, 1, 3);                 // [HD, T, H]
        ggml_tensor* v_t = ggml_permute(ctx, v_raw, 0, 2, 1, 3);                 // [HD, T, H]

        ggml_tensor* kc = cache_->k_cache[static_cast<size_t>(l)];
        ggml_tensor* vc = cache_->v_cache[static_cast<size_t>(l)];

        ggml_tensor* k_dst = ggml_view_3d(
            ctx, kc, head_dim_, n_tokens, num_heads_, kc->nb[1], kc->nb[2], static_cast<size_t>(pos_offset) * kc->nb[1]);
        ggml_tensor* v_dst = ggml_view_3d(
            ctx, vc, head_dim_, n_tokens, num_heads_, vc->nb[1], vc->nb[2], static_cast<size_t>(pos_offset) * vc->nb[1]);

        ggml_build_forward_expand(gf, ggml_cpy(ctx, k_t, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, v_t, v_dst));

        ggml_tensor* k_all = ggml_view_3d(ctx, kc, head_dim_, n_kv, num_heads_, kc->nb[1], kc->nb[2], 0);
        ggml_tensor* v_all = ggml_view_3d(ctx, vc, head_dim_, n_kv, num_heads_, vc->nb[1], vc->nb[2], 0);

        ggml_tensor* att = ggml_flash_attn_ext(ctx, q_t, k_all, v_all, causal_mask, attn_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(att, GGML_PREC_F32);
        ggml_tensor* att_2d   = ggml_reshape_2d(ctx, att, dim_, n_tokens);
        ggml_tensor* attn_out = ggml_mul_mat(ctx, weights_.tensor(p + "attn_out.weight"), att_2d);
        x                     = ggml_add(ctx, x, attn_out);

        // 2. Pre-Norm GELU_ERF FFN
        ggml_tensor* f_norm = layer_norm_1d(
            ctx, x, weights_.tensor(p + "ffn_norm.weight"), weights_.tensor(p + "ffn_norm.bias"), ln_eps_);
        ggml_tensor* up   = ggml_gelu_erf(ctx, ggml_mul_mat(ctx, weights_.tensor(p + "ffn_up.weight"), f_norm));
        ggml_tensor* down = ggml_mul_mat(ctx, weights_.tensor(p + "ffn_down.weight"), up);
        x                 = ggml_add(ctx, x, down);
    }

    // Project ONLY the last token to vocabulary logits
    ggml_tensor* x_last = (n_tokens > 1)
                              ? ggml_view_2d(ctx, x, dim_, 1, x->nb[1], static_cast<size_t>(n_tokens - 1) * x->nb[1])
                              : x;
    ggml_tensor* normed = layer_norm_1d(
        ctx, x_last, weights_.tensor("output_norm.weight"), weights_.tensor("output_norm.bias"), ln_eps_);
    ggml_tensor* logits = ggml_mul_mat(ctx, weights_.tensor("output.weight"), normed); // [vocab_size_, 1]
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    ggml_gallocr_t allocr = (n_tokens > 1) ? cache_->prefill_allocr : cache_->decode_allocr;
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_gallocr_alloc_graph failed for MuScriptor step");
    }

    ggml_backend_tensor_set(x, hidden_t_d.data(), 0, ggml_nbytes(x));
    if (causal_mask) {
        std::vector<ggml_fp16_t> mask_f16(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_kv));
        const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_h = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (int i = 0; i < n_tokens; ++i) {
            const int allow_up_to = pos_offset + i;
            for (int j = 0; j < n_kv; ++j) {
                mask_f16[static_cast<size_t>(i) * static_cast<size_t>(n_kv) + static_cast<size_t>(j)] =
                    (j <= allow_up_to) ? zero_h : ninf_h;
            }
        }
        ggml_backend_tensor_set(causal_mask, mask_f16.data(), 0, ggml_nbytes(causal_mask));
    }

    ggml_backend_graph_compute(engine_.backend(), gf);

    std::vector<float> out_logits(static_cast<size_t>(vocab_size_), 0.0f);
    ggml_backend_tensor_get(logits, out_logits.data(), 0, ggml_nbytes(logits));
    ggml_free(ctx);
    return out_logits;
}

MuScriptorBackend::ParityTrace MuScriptorBackend::eval_chunk_parity(
    const std::vector<float>& mono_16k,
    const std::vector<int>&   instrument_group_ids,
    const std::vector<int>&   prompt_tokens,
    int                       num_decode_steps) const {
    ParityTrace tr;
    const std::vector<float> pre_emb = build_prefill_embeddings(mono_16k, instrument_group_ids, prompt_tokens);
    const int n_pre = static_cast<int>(pre_emb.size() / static_cast<size_t>(dim_));

    std::vector<float> logits = eval_transformer_step(pre_emb, n_pre, 0);
    for (int t = logit_mask_start_; t < vocab_size_; ++t) {
        logits[static_cast<size_t>(t)] = -std::numeric_limits<float>::infinity();
    }
    tr.prefill_logits = logits;

    auto argmax_tok = [&](const std::vector<float>& lg) -> int {
        int best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size_; ++i) {
            if (lg[static_cast<size_t>(i)] > best_v) {
                best_v = lg[static_cast<size_t>(i)];
                best_i = i;
            }
        }
        return best_i;
    };

    int cur_tok = argmax_tok(logits);
    tr.tokens.push_back(cur_tok);
    int pos = n_pre;

    std::vector<float> step_emb(static_cast<size_t>(dim_), 0.0f);
    for (int s = 1; s < num_decode_steps; ++s) {
        const int idx   = std::clamp(cur_tok, 0, std::max(0, tok_embd_rows_ - 1));
        const float* te = tok_embd_host_.data() + static_cast<size_t>(idx) * static_cast<size_t>(dim_);
        const float* pe = sin_pos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
        for (int d = 0; d < dim_; ++d) step_emb[static_cast<size_t>(d)] = te[d] + pe[d];

        logits = eval_transformer_step(step_emb, 1, pos);
        for (int t = logit_mask_start_; t < vocab_size_; ++t) {
            logits[static_cast<size_t>(t)] = -std::numeric_limits<float>::infinity();
        }
        tr.decode_logits.insert(tr.decode_logits.end(), logits.begin(), logits.end());
        cur_tok = argmax_tok(logits);
        tr.tokens.push_back(cur_tok);
        ++pos;
    }
    return tr;
}

RawTrackTranscription MuScriptorBackend::transcribe(
    const StereoBuffer& stem_audio,
    StemKind            stem,
    float               /*onset_threshold*/,
    float               /*frame_threshold*/,
    const JobControl&   ctl) {
    ctl.check_cancelled();

    RawTrackTranscription tx;
    tx.stem       = stem;
    tx.backend_id = "muscriptor";
    if (stem_audio.empty() || stem == StemKind::Sfx) return tx;

    const auto mono_src = stereo_to_mono(stem_audio);
    auto mono_16k       = resample_sinc_mono(mono_src, stem_audio.sample_rate, sample_rate_);
    if (mono_16k.empty()) return tx;

    // Auto-normalize quiet stems (e.g., quiet strings/pads at -35 dBFS) so MuScriptor's
    // unnormalized log(mel + eps) spectrogram does not treat them as silence.
    // Velocities are still computed afterward from the original un-normalized stem_audio.
    {
        float  peak        = 0.0f;
        double active_sq   = 0.0;
        size_t active_cnt  = 0;
        for (float v : mono_16k) {
            const float av = std::abs(v);
            if (av > peak) peak = av;
            if (av > 1e-4f) {
                active_sq += static_cast<double>(v) * static_cast<double>(v);
                ++active_cnt;
            }
        }
        if (peak >= 1e-4f && active_cnt > 0) {
            const float active_rms = static_cast<float>(std::sqrt(active_sq / static_cast<double>(active_cnt)));
            const float gain_rms   = (active_rms > 1e-5f) ? (0.16f / active_rms) : 1.0f;
            const float gain_peak  = 0.85f / peak;
            const float gain       = std::clamp(std::min(gain_rms, gain_peak), 1.0f, 30.0f);
            if (gain > 1.05f) {
                for (float& v : mono_16k) {
                    v = std::clamp(v * gain, -1.0f, 1.0f);
                }
            }
        }
    }

    const std::vector<int> inst_gids = stem_to_mt3_group_ids(stem);
    const auto forbidden = build_forbidden_mask(inst_gids, vocab_size_, logit_mask_start_);

    const int n_chunks = static_cast<int>((mono_16k.size() + static_cast<size_t>(segment_samples_) - 1) /
                                          static_cast<size_t>(segment_samples_));
    constexpr int kMaxGenLen = 1400;

    OpenNoteTracker tracker(frame_rate_);
    std::vector<DecodedNote> decoded;
    std::vector<float> step_emb(static_cast<size_t>(dim_), 0.0f);

    const std::string stem_name = stem_spec(stem).display_name;

    for (int ci = 0; ci < n_chunks; ++ci) {
        ctl.check_cancelled();
        const double seek_s      = static_cast<double>(ci * segment_samples_) / static_cast<double>(sample_rate_);
        const double next_seek_s = static_cast<double>((ci + 1) * segment_samples_) / static_cast<double>(sample_rate_);
        const bool   has_next    = (ci + 1 < n_chunks);

        // Slice 5.0-second chunk (zero-padded to segment_samples_)
        std::vector<float> chunk(static_cast<size_t>(segment_samples_), 0.0f);
        const size_t s0 = static_cast<size_t>(ci) * static_cast<size_t>(segment_samples_);
        const size_t cp = std::min<size_t>(static_cast<size_t>(segment_samples_), mono_16k.size() - s0);
        std::memcpy(chunk.data(), mono_16k.data() + s0, cp * sizeof(float));

        // Skip completely silent chunks instantly (0 GPU time!)
        float chunk_peak = 0.0f;
        for (size_t i = 0; i < cp; ++i) chunk_peak = std::max(chunk_peak, std::abs(chunk[i]));

        tracker.start_chunk(seek_s, next_seek_s, has_next, decoded);
        if (chunk_peak < 1e-4f) {
            // Feed empty tie token so any open notes from previous chunk close cleanly at seek_s
            tracker.feed_token(kTokTie, decoded);
            if (ctl.on_update) {
                const float frac = static_cast<float>(ci + 1) / static_cast<float>(std::max(1, n_chunks));
                ctl.on_update(frac, "Transcribing " + stem_name + " (MuScriptor-Large)", "Silent chunk skipped", false);
            }
            continue;
        }

        // Prelude forcing: teacher-force open sustained notes from previous chunk
        std::vector<int> prompt_toks;
        if (ci > 0) {
            prompt_toks = tracker.tie_section_tokens();
            for (int pt : prompt_toks) tracker.feed_token(pt, decoded);
        }

        if (ctl.on_update) {
            char det[128];
            std::snprintf(det, sizeof(det), "Chunk %d/%d (%.1f-%.1fs) — MuScriptor-Large GPU prefill...",
                          ci + 1, n_chunks, seek_s, std::min(stem_audio.duration_sec(), next_seek_s));
            ctl.on_update(static_cast<float>(ci) / static_cast<float>(std::max(1, n_chunks)),
                          "Transcribing " + stem_name + " (MuScriptor-Large)", det, false);
        }

        const std::vector<float> pre_emb = build_prefill_embeddings(chunk, inst_gids, prompt_toks);
        const int n_pre = static_cast<int>(pre_emb.size() / static_cast<size_t>(dim_));

        std::vector<float> logits = eval_transformer_step(pre_emb, n_pre, 0);
        auto pick_best = [&](const std::vector<float>& lg) -> int {
            int best_i   = kTokEos;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab_size_; ++i) {
                if (forbidden[static_cast<size_t>(i)]) continue;
                if (lg[static_cast<size_t>(i)] > best_v) {
                    best_v = lg[static_cast<size_t>(i)];
                    best_i = i;
                }
            }
            return best_i;
        };

        int tok = pick_best(logits);
        int pos = n_pre;
        int gen_count = 0;

        while (tok != kTokEos && gen_count < kMaxGenLen) {
            tracker.feed_token(tok, decoded);
            ++gen_count;

            if ((gen_count & 7) == 0) {
                ctl.check_cancelled();
                if (ctl.gpu_yield_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(ctl.gpu_yield_ms));
                }
            }

            if (pos >= 2560) break;
            const int idx   = std::clamp(tok, 0, std::max(0, tok_embd_rows_ - 1));
            const float* te = tok_embd_host_.data() + static_cast<size_t>(idx) * static_cast<size_t>(dim_);
            const float* pe = sin_pos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
            for (int d = 0; d < dim_; ++d) step_emb[static_cast<size_t>(d)] = te[d] + pe[d];

            logits = eval_transformer_step(step_emb, 1, pos);
            tok    = pick_best(logits);
            ++pos;
        }

        if (ctl.on_update) {
            char det[128];
            std::snprintf(det, sizeof(det), "Chunk %d/%d done (%d tokens, %zu notes so far)",
                          ci + 1, n_chunks, gen_count, decoded.size());
            ctl.on_update(static_cast<float>(ci + 1) / static_cast<float>(std::max(1, n_chunks)),
                          "Transcribing " + stem_name + " (MuScriptor-Large)", det, false);
        }
    }

    tracker.finish(decoded);

    // Convert DecodedNotes -> midifier NoteEvents (compensate subtle causal STFT rise latency + assign stem-RMS velocities)
    const double max_dur = stem_audio.duration_sec();
    tx.notes.reserve(decoded.size());
    int seq_id = 0;
    for (const auto& dn : decoded) {
        const double onset_comp = dn.is_drum ? 0.004 : 0.012;
        const double ons = std::clamp(dn.onset - onset_comp, 0.0, max_dur);
        const double off = dn.is_drum ? (ons + 0.10) : std::max(ons + 0.02, std::min(max_dur, dn.offset - onset_comp));
        const int pitch  = std::clamp(dn.pitch, 0, 127);
        const int stable = static_cast<int>(std::llround(ons * 100.0)) * 128 + pitch + (seq_id++ == -1 ? 0 : 0);
        tx.notes.push_back(NoteEvent{pitch, ons, off, 96, 1.0f, stable, false});
    }

    std::sort(tx.notes.begin(), tx.notes.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        return a.pitch < b.pitch;
    });
    // Ensure unique stable raw_note_id if two notes share identical 10ms tick & pitch
    std::set<int> used_ids;
    for (auto& n : tx.notes) {
        while (used_ids.contains(n.raw_note_id)) ++n.raw_note_id;
        used_ids.insert(n.raw_note_id);
    }

    assign_audio_rms_velocities(stem_audio, tx.notes);
    return tx;
}

std::array<RawTrackTranscription, kNumStems> MuScriptorBackend::transcribe_mix(
    const StereoBuffer& mix_audio,
    const JobControl&   ctl) {
    ctl.check_cancelled();
    std::array<RawTrackTranscription, kNumStems> out;
    for (int s = 0; s < kNumStems; ++s) {
        out[static_cast<size_t>(s)].stem       = static_cast<StemKind>(s);
        out[static_cast<size_t>(s)].backend_id = "muscriptor";
    }
    if (mix_audio.empty()) return out;

    const auto mono_src = stereo_to_mono(mix_audio);
    const auto mono_16k = resample_sinc_mono(mono_src, mix_audio.sample_rate, sample_rate_);
    const auto forbidden = build_forbidden_mask({}, vocab_size_, logit_mask_start_);

    const int n_chunks = static_cast<int>((mono_16k.size() + static_cast<size_t>(segment_samples_) - 1) /
                                          static_cast<size_t>(segment_samples_));
    constexpr int kMaxGenLen = 1900;

    OpenNoteTracker tracker(frame_rate_);
    std::vector<DecodedNote> decoded;
    std::vector<float> step_emb(static_cast<size_t>(dim_), 0.0f);

    for (int ci = 0; ci < n_chunks; ++ci) {
        ctl.check_cancelled();
        const double seek_s      = static_cast<double>(ci * segment_samples_) / static_cast<double>(sample_rate_);
        const double next_seek_s = static_cast<double>((ci + 1) * segment_samples_) / static_cast<double>(sample_rate_);
        const bool   has_next    = (ci + 1 < n_chunks);

        std::vector<float> chunk(static_cast<size_t>(segment_samples_), 0.0f);
        const size_t s0 = static_cast<size_t>(ci) * static_cast<size_t>(segment_samples_);
        const size_t cp = std::min<size_t>(static_cast<size_t>(segment_samples_), mono_16k.size() - s0);
        std::memcpy(chunk.data(), mono_16k.data() + s0, cp * sizeof(float));

        tracker.start_chunk(seek_s, next_seek_s, has_next, decoded);
        std::vector<int> prompt_toks;
        if (ci > 0) {
            prompt_toks = tracker.tie_section_tokens();
            for (int pt : prompt_toks) tracker.feed_token(pt, decoded);
        }

        const std::vector<float> pre_emb = build_prefill_embeddings(chunk, {}, prompt_toks);
        const int n_pre = static_cast<int>(pre_emb.size() / static_cast<size_t>(dim_));
        std::vector<float> logits = eval_transformer_step(pre_emb, n_pre, 0);

        auto pick_best = [&](const std::vector<float>& lg) -> int {
            int best_i   = kTokEos;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab_size_; ++i) {
                if (forbidden[static_cast<size_t>(i)]) continue;
                if (lg[static_cast<size_t>(i)] > best_v) {
                    best_v = lg[static_cast<size_t>(i)];
                    best_i = i;
                }
            }
            return best_i;
        };

        int tok = pick_best(logits);
        int pos = n_pre;
        int gen_count = 0;
        while (tok != kTokEos && gen_count < kMaxGenLen) {
            tracker.feed_token(tok, decoded);
            ++gen_count;
            if ((gen_count & 7) == 0) ctl.check_cancelled();
            if (pos >= 2560) break;
            const int idx   = std::clamp(tok, 0, std::max(0, tok_embd_rows_ - 1));
            const float* te = tok_embd_host_.data() + static_cast<size_t>(idx) * static_cast<size_t>(dim_);
            const float* pe = sin_pos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(dim_);
            for (int d = 0; d < dim_; ++d) step_emb[static_cast<size_t>(d)] = te[d] + pe[d];
            logits = eval_transformer_step(step_emb, 1, pos);
            tok    = pick_best(logits);
            ++pos;
        }
    }
    tracker.finish(decoded);

    const double max_dur = mix_audio.duration_sec();
    for (const auto& dn : decoded) {
        const StemKind sk = program_to_stem_kind(dn.program, dn.is_drum);
        const double ons  = std::clamp(dn.onset, 0.0, max_dur);
        const double off  = dn.is_drum ? (ons + 0.10) : std::max(ons + 0.02, std::min(max_dur, dn.offset));
        const int pitch   = std::clamp(dn.pitch, 0, 127);
        const int sid     = static_cast<int>(std::llround(ons * 100.0)) * 128 + pitch;
        out[static_cast<size_t>(sk)].notes.push_back(NoteEvent{pitch, ons, off, 96, 1.0f, sid, false});
    }
    for (int s = 0; s < kNumStems; ++s) {
        auto& notes = out[static_cast<size_t>(s)].notes;
        std::sort(notes.begin(), notes.end(), [](const NoteEvent& a, const NoteEvent& b) {
            if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
            return a.pitch < b.pitch;
        });
        assign_audio_rms_velocities(mix_audio, notes);
    }
    return out;
}

} // namespace midifier
