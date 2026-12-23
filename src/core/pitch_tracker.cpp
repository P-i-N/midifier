#include "core/pitch_tracker.hpp"
#include "core/audio_io.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>

namespace stem {

namespace {

constexpr double kLn2 = 0.69314718055994530942;

inline float hz_to_midi(float hz) {
    return (hz > 1.0f) ? (69.0f + 12.0f * static_cast<float>(std::log(hz / 440.0) / kLn2)) : 0.0f;
}

inline float midi_to_hz(float midi) {
    return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
}

struct PitchCandidate {
    float midi_semi = 0.0f;
    float f0_hz     = 0.0f;
    float cmndf     = 1.0f;
    float score     = 0.0f;
};

float median_of(std::vector<float> vals) {
    if (vals.empty()) return 60.0f;
    std::sort(vals.begin(), vals.end());
    const size_t m = vals.size() / 2;
    return (vals.size() % 2 == 1) ? vals[m] : 0.5f * (vals[m - 1] + vals[m]);
}

float percentile_of(std::vector<float> vals, float p) {
    if (vals.empty()) return 0.0f;
    std::sort(vals.begin(), vals.end());
    const float idx = std::clamp(p, 0.0f, 1.0f) * static_cast<float>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const float frac = idx - static_cast<float>(lo);
    return vals[lo] * (1.0f - frac) + vals[hi] * frac;
}

float huber_weighted_pitch(
    const std::vector<float>& pitches,
    const std::vector<float>& weights) {
    if (pitches.empty()) return 60.0f;
    if (pitches.size() == 1) return pitches[0];

    // Weighted median initialization (immune to outliers and attack/release scoops)
    std::vector<size_t> order(pitches.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pitches[a] < pitches[b]; });
    double total_w = 0.0;
    for (float w : weights) total_w += std::max(1e-4f, w);
    double acc = 0.0;
    float mu   = pitches[order[order.size() / 2]];
    for (size_t idx : order) {
        acc += std::max(1e-4f, weights[idx]);
        if (acc >= 0.5 * total_w) {
            mu = pitches[idx];
            break;
        }
    }

    // 3 iterations of Huber IRLS (delta = 0.35 semitones) for sub-3-cent center accuracy
    constexpr float kDelta = 0.35f;
    for (int iter = 0; iter < 3; ++iter) {
        double num = 0.0;
        double den = 0.0;
        for (size_t i = 0; i < pitches.size(); ++i) {
            const float d  = std::abs(pitches[i] - mu);
            const float hw = (d <= kDelta) ? 1.0f : (kDelta / d);
            const double w = static_cast<double>(std::max(1e-4f, weights[i])) * static_cast<double>(hw);
            num += w * static_cast<double>(pitches[i]);
            den += w;
        }
        if (den > 1e-9) mu = static_cast<float>(num / den);
    }
    return mu;
}

// Estimate global track tuning deviation in [-0.5, +0.5] semitones via circular mean of voiced pitch classes.
float estimate_track_tuning_semi(const std::vector<PitchFrame>& frames) {
    double sum_cos = 0.0;
    double sum_sin = 0.0;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (const auto& f : frames) {
        if (!f.voiced || f.confidence < 0.55f) continue;
        const double dev = static_cast<double>(f.midi_semi - std::round(f.midi_semi));
        const double ang = dev * kTwoPi;
        const double w   = static_cast<double>(f.confidence);
        sum_cos += w * std::cos(ang);
        sum_sin += w * std::sin(ang);
    }
    if (sum_cos * sum_cos + sum_sin * sum_sin < 1e-4) return 0.0f;
    return static_cast<float>(std::atan2(sum_sin, sum_cos) / kTwoPi);
}

} // namespace

float snap_midi_to_scale_mask(float midi_semi, uint16_t scale_mask) {
    if ((scale_mask & 0x0FFFu) == 0) scale_mask = 0x0FFFu;
    const int base_i = static_cast<int>(std::floor(midi_semi));
    float best_m     = std::round(midi_semi);
    float best_d     = 1e9f;
    for (int cand = base_i - 6; cand <= base_i + 7; ++cand) {
        const int pc = ((cand % 12) + 12) % 12;
        if ((scale_mask & (1u << pc)) == 0) continue;
        const float d = std::abs(static_cast<float>(cand) - midi_semi);
        if (d < best_d) {
            best_d = d;
            best_m = static_cast<float>(cand);
        }
    }
    return best_m;
}

float shift_midi_diatonic(float midi_semi, int diatonic_steps, uint16_t scale_mask) {
    if (diatonic_steps == 0) return midi_semi;
    if ((scale_mask & 0x0FFFu) == 0 || (scale_mask & 0x0FFFu) == 0x0FFFu) {
        return midi_semi + static_cast<float>(diatonic_steps);
    }

    // Collect ordered scale pitch classes
    std::vector<int> scale_notes;
    for (int m = 12; m <= 116; ++m) {
        if (scale_mask & (1u << (m % 12))) scale_notes.push_back(m);
    }
    if (scale_notes.empty()) return midi_semi;

    // Find closest scale degree index to `midi_semi` and preserve microtonal/vibrato residual
    int best_idx = 0;
    float best_d = 1e9f;
    for (size_t i = 0; i < scale_notes.size(); ++i) {
        const float d = std::abs(static_cast<float>(scale_notes[i]) - midi_semi);
        if (d < best_d) { best_d = d; best_idx = static_cast<int>(i); }
    }
    const float residual = midi_semi - static_cast<float>(scale_notes[static_cast<size_t>(best_idx)]);
    const int target_idx = std::clamp(best_idx + diatonic_steps, 0, static_cast<int>(scale_notes.size()) - 1);
    return static_cast<float>(scale_notes[static_cast<size_t>(target_idx)]) + residual;
}

std::vector<PitchBlob> segment_pitch_blobs(
    const std::vector<PitchFrame>&         frames,
    double                                 hop_sec,
    int&                                   next_blob_id,
    const std::vector<PitchFrameFeatures>* features) {
    std::vector<PitchBlob> blobs;
    const size_t n = frames.size();
    if (n == 0) return blobs;

    const double safe_hop = (hop_sec > 0.001) ? hop_sec : 0.010;
    const bool has_feat   = (features != nullptr && features->size() == n);

    // Collect voiced pitch range so HMM state count stays compact and fast
    float min_m = 120.0f;
    float max_m = 0.0f;
    size_t voiced_cnt = 0;
    float max_rms_db  = -120.0f;
    for (size_t t = 0; t < n; ++t) {
        if (has_feat) max_rms_db = std::max(max_rms_db, (*features)[t].rms_db);
        if (frames[t].voiced && frames[t].midi_semi > 12.0f && frames[t].midi_semi < 115.0f) {
            min_m = std::min(min_m, frames[t].midi_semi);
            max_m = std::max(max_m, frames[t].midi_semi);
            ++voiced_cnt;
        }
    }
    if (voiced_cnt < 3 || max_m <= min_m - 1.0f) return blobs;

    // ------------------------------------------------------------------------
    // Stage 1: Vibrato-Aware Dual-Signal Decomposition
    // Extracts discontinuity-aware vibrato-period center pitch `smooth_midi[t]`
    // and periodic vibrato depth `vib_depth[t]` (strictly 3.8..9.0 Hz symmetric
    // oscillation), so expressive vibrato never shatters a held note while fast
    // semitone melodies and portamento stay razor-sharp.
    // ------------------------------------------------------------------------
    const int half_cyc = std::max(4, static_cast<int>(std::llround(0.085 / safe_hop))); // ±85ms (~1 full 6Hz cycle)
    std::vector<float> smooth_midi(n, 0.0f);
    std::vector<float> vib_depth(n, 0.0f);

    auto is_step_break = [&](size_t a, size_t b) -> bool {
        if (!frames[a].voiced || !frames[b].voiced) return true;
        if (std::abs(frames[b].midi_semi - frames[a].midi_semi) > 0.78f) return true;
        if (has_feat && (*features)[std::max(a, b)].onset_strength >= 0.55f) return true;
        return false;
    };

    for (size_t t = 0; t < n; ++t) {
        if (!frames[t].voiced) continue;
        const float center_val = frames[t].midi_semi;
        double sum_w = 1.0;
        double sum_m = center_val;

        // Walk left stopping at unvoiced gaps, sharp melodic steps, or strong onsets
        for (int d = 1; d <= half_cyc && t >= static_cast<size_t>(d); ++d) {
            const size_t k    = t - static_cast<size_t>(d);
            const size_t prev = k + 1;
            if (is_step_break(k, prev)) break;
            if (std::abs(frames[k].midi_semi - center_val) > 2.6f) break;
            const double w = 0.5 * (1.0 + std::cos(3.14159265358979323846 * static_cast<double>(d) / (half_cyc + 1)));
            sum_m += w * frames[k].midi_semi;
            sum_w += w;
        }
        // Walk right
        for (int d = 1; d <= half_cyc && t + static_cast<size_t>(d) < n; ++d) {
            const size_t k    = t + static_cast<size_t>(d);
            const size_t prev = k - 1;
            if (is_step_break(prev, k)) break;
            if (std::abs(frames[k].midi_semi - center_val) > 2.6f) break;
            const double w = 0.5 * (1.0 + std::cos(3.14159265358979323846 * static_cast<double>(d) / (half_cyc + 1)));
            sum_m += w * frames[k].midi_semi;
            sum_w += w;
        }
        smooth_midi[t] = static_cast<float>(sum_m / sum_w);
    }

    const int full_vwin = std::max(16, static_cast<int>(std::llround(0.29 / safe_hop))); // 290ms window (~1.7 vibrato cycles)
    const int half_vwin = full_vwin / 2;
    for (size_t t = 0; t < n; ++t) {
        if (!frames[t].voiced) continue;

        // Find contiguous voiced bounds around `t` (stopping at step breaks) up to full_vwin each side,
        // then slide the 290ms window inside those bounds so note edges still detect full vibrato cleanly!
        size_t min_lo = t;
        for (int d = 1; d <= full_vwin && t >= static_cast<size_t>(d); ++d) {
            const size_t k = t - static_cast<size_t>(d);
            if (is_step_break(k, k + 1)) break;
            min_lo = k;
        }
        size_t max_hi = t;
        for (int d = 1; d <= full_vwin && t + static_cast<size_t>(d) < n; ++d) {
            const size_t k = t + static_cast<size_t>(d);
            if (is_step_break(k - 1, k)) break;
            max_hi = k;
        }

        size_t lo = (t > static_cast<size_t>(half_vwin)) ? std::max(min_lo, t - static_cast<size_t>(half_vwin)) : min_lo;
        size_t hi = std::min(max_hi, lo + static_cast<size_t>(full_vwin));
        if (hi - lo < static_cast<size_t>(full_vwin)) {
            lo = (hi > static_cast<size_t>(full_vwin)) ? std::max(min_lo, hi - static_cast<size_t>(full_vwin)) : min_lo;
        }

        const size_t span = hi - lo + 1;
        if (span < 14) continue; // Need >= 140ms continuous voiced span to confirm periodic vibrato

        double sq_sum = 0.0;
        float max_pos = 0.0f;
        float max_neg = 0.0f;
        int zc        = 0;
        int last_sign = 0;
        constexpr float kHyst = 0.06f;

        for (size_t k = lo; k <= hi; ++k) {
            const float r = frames[k].midi_semi - smooth_midi[k];
            sq_sum += static_cast<double>(r) * r;
            if (r > max_pos) max_pos = r;
            if (-r > max_neg) max_neg = -r;
            const int sgn = (r > kHyst) ? 1 : ((r < -kHyst) ? -1 : 0);
            if (sgn != 0) {
                if (last_sign != 0 && sgn != last_sign) ++zc;
                last_sign = sgn;
            }
        }

        const double win_sec   = static_cast<double>(span - 1) * safe_hop;
        const double rate_hz   = (win_sec > 0.05) ? (0.5 * static_cast<double>(zc) / win_sec) : 0.0;
        const float  amp_peak  = static_cast<float>(std::sqrt(2.0 * sq_sum / static_cast<double>(span)));
        const float  sym_ratio = (std::max(max_pos, max_neg) > 1e-4f)
                                     ? (std::min(max_pos, max_neg) / std::max(max_pos, max_neg))
                                     : 0.0f;
        const float  net_drift = std::abs(frames[hi].midi_semi - frames[lo].midi_semi);

        // True vibrato oscillates >= 1.5 cycles (zc >= 3) at 4.2..9.0 Hz around a stationary pitch center
        // (rejecting monotonic portamento glides whose smoothed residual only has 1-2 corner lobes!)
        if (rate_hz >= 4.2 && rate_hz <= 9.2 && amp_peak >= 0.18f && sym_ratio >= 0.42f && zc >= 3 && net_drift <= 2.2f) {
            vib_depth[t] = std::clamp(amp_peak, 0.0f, 1.5f);
        }
    }

    // Detect monotonic pitch glides / portamento (fast continuous pitch motion with no vibrato oscillation).
    // IMPORTANT: Computed purely from continuous F0 (NEVER broken by spectral flux, because a continuous
    // pitch sweep naturally pushes harmonics into higher FFT bands and generates false FM-sweep flux!).
    std::vector<float> glide_slope(n, 0.0f);
    for (size_t t = 0; t < n; ++t) {
        if (!frames[t].voiced || vib_depth[t] >= 0.18f) continue;
        size_t lo = t;
        for (int d = 1; d <= 3 && t >= static_cast<size_t>(d); ++d) {
            const size_t k = t - static_cast<size_t>(d);
            if (!frames[k].voiced || !frames[k + 1].voiced) break;
            if (std::abs(frames[k + 1].midi_semi - frames[k].midi_semi) > 0.72f) break;
            lo = k;
        }
        size_t hi = t;
        for (int d = 1; d <= 3 && t + static_cast<size_t>(d) < n; ++d) {
            const size_t k = t + static_cast<size_t>(d);
            if (!frames[k - 1].voiced || !frames[k].voiced) break;
            if (std::abs(frames[k].midi_semi - frames[k - 1].midi_semi) > 0.72f) break;
            hi = k;
        }
        if (hi >= lo + 2) {
            const float net = frames[hi].midi_semi - frames[lo].midi_semi;
            float path_len  = 0.0f;
            for (size_t k = lo; k < hi; ++k) {
                path_len += std::abs(frames[k + 1].midi_semi - frames[k].midi_semi);
            }
            if (path_len > 1e-4f && std::abs(net) / path_len >= 0.78f) {
                glide_slope[t] = std::abs(net) / static_cast<float>(hi - lo); // semitones per 10ms frame
            }
        }
    }

    // Compute local sliding energy ceiling (for reverb-tail attenuation)
    std::vector<float> local_peak_db(n, max_rms_db);
    if (has_feat) {
        const int half_ew = std::max(10, static_cast<int>(std::llround(0.25 / safe_hop)));
        for (size_t t = 0; t < n; ++t) {
            const size_t lo = (t > static_cast<size_t>(half_ew)) ? (t - static_cast<size_t>(half_ew)) : 0;
            const size_t hi = std::min(n - 1, t + static_cast<size_t>(half_ew));
            float pk = -120.0f;
            for (size_t k = lo; k <= hi; ++k) pk = std::max(pk, (*features)[k].rms_db);
            local_peak_db[t] = pk;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Enhanced Mauch/Tony (2015) 3-State HMM Note Decoder
    // Pitch grid: 3 bins/semitone (33.3 cents) over active pitch range.
    // States per frame:
    //   [0 .. P-1]    : Attack(b)  — broad pitch tolerance (absorbs scoops & portamento), boosted on SuperFlux onsets
    //   [P .. 2P-1]   : Stable(b)  — tight vibrato-adaptive pitch core with strong continuity
    //   [2P]          : Rest       — unvoiced / silent gap
    // Exact O(P) Viterbi decoding via two-pass distance transform for melodic transitions.
    // ------------------------------------------------------------------------
    constexpr int kBinsPerSemi = 3;
    const int midi_lo          = std::max(18, static_cast<int>(std::floor(min_m)) - 3);
    const int midi_hi          = std::min(112, static_cast<int>(std::ceil(max_m)) + 3);
    const int P                = (midi_hi - midi_lo) * kBinsPerSemi + 1;
    const int kRest            = 2 * P;
    const int n_states         = 2 * P + 1;

    const float track_tuning = estimate_track_tuning_semi(frames);
    std::vector<float> bin_midi(static_cast<size_t>(P));
    std::vector<float> bin_grid_prior(static_cast<size_t>(P), 0.0f);
    for (int b = 0; b < P; ++b) {
        bin_midi[static_cast<size_t>(b)] = static_cast<float>(midi_lo) + static_cast<float>(b) / static_cast<float>(kBinsPerSemi);
        const float rel = bin_midi[static_cast<size_t>(b)] - track_tuning;
        const float frac = std::abs(rel - std::round(rel));
        bin_grid_prior[static_cast<size_t>(b)] = (frac <= 0.17f) ? 0.10f : 0.0f;
    }

    constexpr float kLogSqrt2Pi = 0.9189385332f;
    constexpr float kSigmaAtk   = 5.00f; // Matches Mauch/Tony (2015) Attack state std dev = 5 semitones
    constexpr float kInv2SigA2  = 0.5f / (kSigmaAtk * kSigmaAtk);
    const float     kNormAtk    = std::log(kSigmaAtk) + kLogSqrt2Pi;

    // Transition log-probabilities (calibrated to 10 ms hop)
    constexpr float kLogRtoR      = -0.015f;
    constexpr float kLogRtoA      = -3.60f;
    constexpr float kLogAtoA      = -0.25f;
    constexpr float kLogAtoS      = -1.61f;
    constexpr float kLogAtoR      = -3.80f;
    constexpr float kLogStoS      = -0.020f;
    constexpr float kLogStoR      = -4.40f;
    constexpr float kLogStoADiff  = -4.20f;
    constexpr float kBinStepCost  = 0.05f / static_cast<float>(kBinsPerSemi);

    std::vector<float> prev_dp(static_cast<size_t>(n_states), -1e9f);
    std::vector<float> cur_dp(static_cast<size_t>(n_states), -1e9f);
    std::vector<int16_t> backptr(n * static_cast<size_t>(n_states), static_cast<int16_t>(kRest));

    std::vector<float> l_env(static_cast<size_t>(P), -1e9f);
    std::vector<int>   l_arg(static_cast<size_t>(P), 0);
    std::vector<float> r_env(static_cast<size_t>(P), -1e9f);
    std::vector<int>   r_arg(static_cast<size_t>(P), 0);

    auto compute_frame_params = [&](size_t t, float& emit_rest_val, float& voiced_bonus,
                                    float& obs_raw, float& obs_stab, float& sigma_s, float& ons) {
        const auto& f = frames[t];
        ons = has_feat ? std::clamp((*features)[t].onset_strength, 0.0f, 1.0f) : 0.0f;
        // Suppress FM-sweep spectral flux artifacts during steady-amplitude monotonic pitch glides
        if (has_feat && glide_slope[t] > 0.14f && t >= 2 && t + 1 < n) {
            const float d_rms = std::abs((*features)[t + 1].rms_db - (*features)[t - 2].rms_db);
            if (d_rms < 3.0f) {
                ons *= 0.15f;
            }
        }
        if (!f.voiced) {
            emit_rest_val = -0.02f;
            voiced_bonus  = 0.0f;
            obs_raw       = 60.0f;
            obs_stab      = 60.0f;
            sigma_s       = 0.42f;
            return;
        }
        // Frames already decoded as voiced by pYIN strongly disfavor Rest (so Attack always beats Rest
        // on real vocal syllables & plucked bass notes, even at moderate periodicity confidence 0.55..0.80!),
        // with smooth attenuation only in deep (>24 dB) low-confidence reverb tails.
        float r_pen = 4.6f + 2.4f * std::clamp(f.confidence, 0.0f, 1.0f);
        if (has_feat) {
            const float drop_db = local_peak_db[t] - (*features)[t].rms_db;
            if (drop_db > 24.0f && f.confidence < 0.72f) {
                const float fade = std::clamp((drop_db - 24.0f) / 12.0f, 0.0f, 1.0f);
                r_pen *= (1.0f - 0.70f * fade);
            }
        }
        emit_rest_val = -r_pen;
        voiced_bonus  = -0.05f;
        obs_raw       = f.midi_semi;
        const float vd = vib_depth[t];
        const float blend = (vd > 0.18f) ? std::clamp((vd - 0.18f) / 0.32f, 0.0f, 0.88f) : 0.0f;
        obs_stab = obs_raw * (1.0f - blend) + smooth_midi[t] * blend;
        sigma_s  = 0.42f + 0.34f * vd;
    };

    // Frame 0 initialization
    {
        float em_r = -0.02f, v_bon = 0.0f, obs_r = 60.0f, obs_s = 60.0f, sig_s = 0.42f, ons = 0.0f;
        compute_frame_params(0, em_r, v_bon, obs_r, obs_s, sig_s, ons);
        const bool voiced0 = frames[0].voiced;
        prev_dp[static_cast<size_t>(kRest)] = em_r;
        for (int b = 0; b < P; ++b) {
            if (voiced0) {
                const float da = obs_r - bin_midi[static_cast<size_t>(b)];
                const float em = v_bon - da * da * kInv2SigA2 - kNormAtk + 2.0f * ons;
                prev_dp[static_cast<size_t>(b)] = em - 1.5f;
            } else {
                prev_dp[static_cast<size_t>(b)] = -5.5f;
            }
            prev_dp[static_cast<size_t>(P + b)] = -1e9f; // Notes enter via Attack
        }
    }

    for (size_t t = 1; t < n; ++t) {
        float em_r = -0.02f, v_bon = 0.0f, obs_r = 60.0f, obs_s = 60.0f, sig_s = 0.42f, ons = 0.0f;
        compute_frame_params(t, em_r, v_bon, obs_r, obs_s, sig_s, ons);
        const bool  voiced_t   = frames[t].voiced;
        const float inv2_sig2  = 0.5f / (sig_s * sig_s);
        const float norm_s     = std::log(sig_s) + kLogSqrt2Pi;
        const float onset_pen  = 2.0f * ons;
        const float onset_bon  = 2.0f * ons;
        const float glide_pen  = (glide_slope[t] > 0.12f) ? std::min(16.0f, 3.0f + 45.0f * (glide_slope[t] - 0.12f)) : 0.0f;
        const float trans_same = (ons >= 0.45f) ? std::min(4.2f, -0.8f + 19.0f * (ons - 0.45f)) : -12.0f;

        // Precompute O(P) left & right distance-transform envelopes over previous Stable states
        float best_prev_a = -1e9f;
        int   best_prev_a_idx = 0;
        float best_prev_s = -1e9f;
        int   best_prev_s_idx = P;

        for (int b = 0; b < P; ++b) {
            const float va = prev_dp[static_cast<size_t>(b)];
            if (va > best_prev_a) { best_prev_a = va; best_prev_a_idx = b; }
            const float vs = prev_dp[static_cast<size_t>(P + b)];
            if (vs > best_prev_s) { best_prev_s = vs; best_prev_s_idx = P + b; }

            if (b == 0) {
                l_env[0] = vs;
                l_arg[0] = P;
            } else {
                const float dec = l_env[static_cast<size_t>(b - 1)] - kBinStepCost;
                if (vs >= dec) {
                    l_env[static_cast<size_t>(b)] = vs;
                    l_arg[static_cast<size_t>(b)] = P + b;
                } else {
                    l_env[static_cast<size_t>(b)] = dec;
                    l_arg[static_cast<size_t>(b)] = l_arg[static_cast<size_t>(b - 1)];
                }
            }
        }
        for (int b = P - 1; b >= 0; --b) {
            const float vs = prev_dp[static_cast<size_t>(P + b)];
            if (b == P - 1) {
                r_env[static_cast<size_t>(b)] = vs;
                r_arg[static_cast<size_t>(b)] = P + b;
            } else {
                const float dec = r_env[static_cast<size_t>(b + 1)] - kBinStepCost;
                if (vs >= dec) {
                    r_env[static_cast<size_t>(b)] = vs;
                    r_arg[static_cast<size_t>(b)] = P + b;
                } else {
                    r_env[static_cast<size_t>(b)] = dec;
                    r_arg[static_cast<size_t>(b)] = r_arg[static_cast<size_t>(b + 1)];
                }
            }
        }

        int16_t* bp_row = backptr.data() + t * static_cast<size_t>(n_states);

        // 1. Update Rest state
        {
            float bv = prev_dp[static_cast<size_t>(kRest)] + kLogRtoR;
            int   bp = kRest;
            if (best_prev_s + kLogStoR > bv) { bv = best_prev_s + kLogStoR; bp = best_prev_s_idx; }
            if (best_prev_a + kLogAtoR > bv) { bv = best_prev_a + kLogAtoR; bp = best_prev_a_idx; }
            cur_dp[static_cast<size_t>(kRest)] = bv + em_r;
            bp_row[kRest] = static_cast<int16_t>(bp);
        }

        // 2. Update Attack(b) & Stable(b) for every pitch bin b
        const float from_rest_to_a = prev_dp[static_cast<size_t>(kRest)] + kLogRtoA;
        for (int b = 0; b < P; ++b) {
            const float bm = bin_midi[static_cast<size_t>(b)];

            // Attack(b) emission
            float emit_a = -5.50f;
            if (voiced_t) {
                const float da = obs_r - bm;
                emit_a = v_bon - da * da * kInv2SigA2 - kNormAtk + onset_bon;
            }

            // Predecessors for Attack(b): Attack(b), Rest, Stable(b) [onset-gated], Stable(q) [|q-b|>=2]
            float ba  = prev_dp[static_cast<size_t>(b)] + kLogAtoA;
            int   bpa = b;
            if (from_rest_to_a > ba) {
                ba  = from_rest_to_a;
                bpa = kRest;
            }
            const float from_same_s = prev_dp[static_cast<size_t>(P + b)] + trans_same;
            if (from_same_s > ba) {
                ba  = from_same_s;
                bpa = P + b;
            }
            if (b >= 2) {
                const float vl = l_env[static_cast<size_t>(b - 2)] - 2.0f * kBinStepCost + kLogStoADiff;
                if (vl > ba) { ba = vl; bpa = l_arg[static_cast<size_t>(b - 2)]; }
            }
            if (b + 2 < P) {
                const float vr = r_env[static_cast<size_t>(b + 2)] - 2.0f * kBinStepCost + kLogStoADiff;
                if (vr > ba) { ba = vr; bpa = r_arg[static_cast<size_t>(b + 2)]; }
            }
            cur_dp[static_cast<size_t>(b)] = ba + emit_a;
            bp_row[b] = static_cast<int16_t>(bpa);

            // Stable(b) emission
            float emit_s = -3.20f; // Bridges 10..25ms glottal dropouts cleanly, breaks on >=35ms silences
            if (voiced_t) {
                const float ds = obs_s - bm;
                emit_s = v_bon - ds * ds * inv2_sig2 - norm_s + bin_grid_prior[static_cast<size_t>(b)] - onset_pen - glide_pen;
            }

            // Predecessors for Stable(b): Stable(b) or Attack(b)
            const float from_s = prev_dp[static_cast<size_t>(P + b)] + kLogStoS;
            const float from_a = prev_dp[static_cast<size_t>(b)] + kLogAtoS;
            if (from_s >= from_a) {
                cur_dp[static_cast<size_t>(P + b)] = from_s + emit_s;
                bp_row[P + b] = static_cast<int16_t>(P + b);
            } else {
                cur_dp[static_cast<size_t>(P + b)] = from_a + emit_s;
                bp_row[P + b] = static_cast<int16_t>(b);
            }
        }

        prev_dp.swap(cur_dp);
    }

    // Backtrack globally optimal HMM state sequence
    std::vector<int> path(n, kRest);
    path[n - 1] = static_cast<int>(std::max_element(prev_dp.begin(), prev_dp.end()) - prev_dp.begin());
    for (size_t t = n - 1; t > 0; --t) {
        path[t - 1] = static_cast<int>(backptr[t * static_cast<size_t>(n_states) + static_cast<size_t>(path[t])]);
    }

    // ------------------------------------------------------------------------
    // Stage 3: Extract Note Segments, Stable-Core Weighted Pitch & Refinement
    // ------------------------------------------------------------------------
    struct RawNoteSeg {
        size_t start_f  = 0;
        size_t stable_f = 0;
        size_t end_f    = 0;
        bool   has_stab = false;
        int    bin      = 0;
    };
    std::vector<RawNoteSeg> raw_segs;
    size_t t = 0;
    while (t < n) {
        if (path[t] == kRest) { ++t; continue; }

        const int cur_bin = (path[t] < P) ? path[t] : (path[t] - P);
        RawNoteSeg seg;
        seg.start_f  = t;
        seg.stable_f = t;
        seg.bin      = cur_bin;
        seg.has_stab = (path[t] >= P);

        ++t;
        while (t < n && path[t] != kRest) {
            const bool is_atk = (path[t] < P);
            const int  b      = is_atk ? path[t] : (path[t] - P);
            // A new note starts whenever we enter Attack after already reaching Stable (including same-pitch re-onset!)
            // or whenever the pitch bin changes.
            if (b != cur_bin || (is_atk && seg.has_stab)) {
                break;
            }
            if (!is_atk && !seg.has_stab) {
                seg.has_stab = true;
                seg.stable_f = t;
            }
            ++t;
        }
        seg.end_f = t;
        raw_segs.push_back(seg);
    }

    auto compute_core_pitch = [&](size_t s0, size_t stab0, size_t s1, bool has_stab) -> float {
        size_t c0 = has_stab ? std::clamp(stab0, s0, s1) : s0;
        size_t c1 = s1;
        // Trim first/last frame of long stable core to eliminate residual scoop & release droop
        if (c1 > c0 + 7) {
            ++c0;
            --c1;
        }

        float seg_pk_db = -120.0f;
        if (has_feat) {
            for (size_t k = s0; k < s1; ++k) seg_pk_db = std::max(seg_pk_db, (*features)[k].rms_db);
        }

        std::vector<float> vals;
        std::vector<float> wts;
        auto gather = [&](size_t a, size_t b) {
            vals.clear();
            wts.clear();
            vals.reserve(b - a);
            wts.reserve(b - a);
            for (size_t k = a; k < b; ++k) {
                if (!frames[k].voiced) continue;
                float w = std::max(0.05f, frames[k].confidence);
                if (has_feat) {
                    const float rel_db = (*features)[k].rms_db - seg_pk_db;
                    const float lin_w  = std::clamp(std::pow(10.0f, rel_db / 40.0f), 0.12f, 1.0f);
                    w *= lin_w;
                }
                vals.push_back(frames[k].midi_semi);
                wts.push_back(w);
            }
        };

        gather(c0, c1);
        if (vals.size() < 2) gather(s0, s1);
        return huber_weighted_pitch(vals, wts);
    };

    struct BuiltBlob {
        PitchBlob blob;
        size_t    start_f  = 0;
        size_t    stable_f = 0;
        size_t    end_f    = 0;
        bool      has_stab = false;
    };
    std::vector<BuiltBlob> built;
    built.reserve(raw_segs.size());

    for (auto seg : raw_segs) {
        // Trim leading and trailing unvoiced frames cleanly
        while (seg.start_f < seg.end_f && !frames[seg.start_f].voiced) ++seg.start_f;
        while (seg.end_f > seg.start_f && !frames[seg.end_f - 1].voiced) --seg.end_f;
        if (seg.end_f <= seg.start_f) continue;

        size_t voiced_in_seg = 0;
        for (size_t k = seg.start_f; k < seg.end_f; ++k) {
            if (frames[k].voiced) ++voiced_in_seg;
        }
        const double dur_sec = static_cast<double>(seg.end_f - seg.start_f) * safe_hop;
        if (voiced_in_seg < 4 || dur_sec < 0.042) continue;
        if (!seg.has_stab && dur_sec < 0.060) continue;
        // Never emit a pure gliding transition (Attack-only with high continuous pitch slope) as a standalone note
        if (!seg.has_stab) {
            double mean_gs = 0.0;
            for (size_t k = seg.start_f; k < seg.end_f; ++k) mean_gs += glide_slope[k];
            mean_gs /= std::max<size_t>(1, seg.end_f - seg.start_f);
            if (mean_gs > 0.12) continue;
        }

        const float pitch = compute_core_pitch(seg.start_f, seg.stable_f, seg.end_f, seg.has_stab);

        // If this note began with a long legato portamento glide right after the previous note,
        // place the split cleanly at the midpoint of the glide (Melodyne-style pitch transition split)
        if (!built.empty() && seg.has_stab && seg.stable_f > seg.start_f + 3) {
            auto& prev = built.back();
            if (seg.start_f <= prev.end_f + 1 && std::abs(pitch - prev.blob.detected_semi) >= 1.5f) {
                const size_t mid_f = (seg.start_f + seg.stable_f) / 2;
                prev.end_f         = mid_f;
                prev.blob.end_sec  = frames[mid_f - 1].time_sec + safe_hop;
                seg.start_f        = mid_f;
            }
        }

        // Merge with previous blob if immediately adjacent (< 25ms gap), same pitch (< 0.46st),
        // and NO physical SuperFlux/RMS onset peak separates them!
        if (!built.empty()) {
            auto& prev = built.back();
            const double gap_s = (seg.start_f >= prev.end_f)
                                     ? (static_cast<double>(seg.start_f - prev.end_f) * safe_hop)
                                     : 0.0;
            float boundary_ons = 0.0f;
            if (has_feat) {
                const size_t b_lo = (seg.start_f > 2) ? (seg.start_f - 2) : 0;
                const size_t b_hi = std::min(n - 1, seg.start_f + 2);
                for (size_t k = b_lo; k <= b_hi; ++k) boundary_ons = std::max(boundary_ons, (*features)[k].onset_strength);
            }
            if (gap_s <= 0.025 && std::abs(pitch - prev.blob.detected_semi) < 0.46f && boundary_ons < 0.45f) {
                prev.end_f        = seg.end_f;
                prev.has_stab     = prev.has_stab || seg.has_stab;
                prev.blob.end_sec = frames[prev.end_f - 1].time_sec + safe_hop;
                const float mp    = compute_core_pitch(prev.start_f, prev.stable_f, prev.end_f, prev.has_stab);
                prev.blob.detected_semi = mp;
                prev.blob.target_semi   = mp;
                continue;
            }
        }

        PitchBlob b;
        b.id            = next_blob_id++;
        b.start_sec     = frames[seg.start_f].time_sec;
        b.end_sec       = frames[seg.end_f - 1].time_sec + safe_hop;
        b.detected_semi = pitch;
        b.target_semi   = pitch;
        built.push_back({b, seg.start_f, seg.stable_f, seg.end_f, seg.has_stab});
    }

    blobs.reserve(built.size());
    for (auto& bb : built) blobs.push_back(bb.blob);
    return blobs;
}

StemPitchTrack analyze_stem_pitch(
    const StereoBuffer& stem_audio,
    float               fmin_hz,
    float               fmax_hz) {
    StemPitchTrack track;
    if (stem_audio.empty() || stem_audio.sample_rate <= 0) return track;

    const int sr       = stem_audio.sample_rate;
    const auto mono    = stereo_to_mono(stem_audio);
    const size_t n_smp = mono.size();

    constexpr int kWin = 2048; // 46.4 ms @ 44.1 kHz
    constexpr int kFft = 4096; // Zero-padded 2x for exact linear autocorrelation via PocketFFT
    const int hop      = std::max(128, static_cast<int>(std::llround(sr * 0.010))); // exact 10 ms hop (100 Hz)
    track.hop_sec      = static_cast<double>(hop) / static_cast<double>(sr);

    const int tau_min = std::max(4, static_cast<int>(std::floor(static_cast<float>(sr) / std::clamp(fmax_hz, 200.0f, 2500.0f))));
    const int tau_max = std::min(kWin / 2 - 2, static_cast<int>(std::ceil(static_cast<float>(sr) / std::clamp(fmin_hz, 30.0f, 300.0f))));
    if (tau_max <= tau_min + 2) return track;

    const int n_frames = std::max(1, static_cast<int>((n_smp + static_cast<size_t>(hop) - 1) / static_cast<size_t>(hop)));
    track.frames.resize(static_cast<size_t>(n_frames));

    // Precompute global RMS to set an adaptive noise gate floor
    double global_sq = 0.0;
    for (float v : mono) global_sq += static_cast<double>(v) * v;
    const float global_rms = static_cast<float>(std::sqrt(global_sq / std::max<size_t>(1, n_smp)));
    const float rms_gate   = std::max(0.0025f, global_rms * 0.045f);

    const pocketfft::shape_t  shape_r{static_cast<size_t>(kFft)};
    const pocketfft::stride_t stride_f{sizeof(float)};
    const pocketfft::stride_t stride_c{sizeof(std::complex<float>)};
    const pocketfft::shape_t  axes{0};

    std::vector<float> buf_a(kFft, 0.0f);
    std::vector<float> buf_b(kFft, 0.0f);
    std::vector<std::complex<float>> spec_a(kFft / 2 + 1);
    std::vector<std::complex<float>> spec_b(kFft / 2 + 1);
    std::vector<float> acf(kFft, 0.0f);
    std::vector<double> prefix_sq(kWin + 1, 0.0);
    std::vector<float> cmndf(static_cast<size_t>(tau_max + 2), 1.0f);

    // 1. Collect per-frame pYIN pitch candidates (up to 6 strongest CMNDF dips + unvoiced)
    //    AND extract 48-band log-filterbank SuperFlux (Böck & Widmer ISMIR 2013) + sharp 16ms RMS!
    constexpr int kMaxCand    = 6;
    constexpr int kFluxBands  = 48;
    std::vector<std::vector<PitchCandidate>> frame_cands(static_cast<size_t>(n_frames));
    std::vector<float> frame_unvoiced_score(static_cast<size_t>(n_frames), 1.0f);
    std::vector<PitchFrameFeatures> frame_feats(static_cast<size_t>(n_frames));
    std::vector<float> raw_superflux(static_cast<size_t>(n_frames), 0.0f);

    // Precompute 48 log-spaced frequency band edges (80 Hz .. 6000 Hz) for vibrato-suppressed SuperFlux
    std::array<int, kFluxBands + 1> band_bins{};
    const double f_lo = 80.0;
    const double f_hi = std::min(6000.0, 0.45 * static_cast<double>(sr));
    for (int b = 0; b <= kFluxBands; ++b) {
        const double frac = static_cast<double>(b) / static_cast<double>(kFluxBands);
        const double hz   = f_lo * std::pow(f_hi / f_lo, frac);
        band_bins[static_cast<size_t>(b)] =
            std::clamp(static_cast<int>(std::llround(hz * kFft / static_cast<double>(sr))), 2, kFft / 2 - 1);
    }
    std::array<std::array<float, kFluxBands>, 3> log_band_ring{};
    for (auto& row : log_band_ring) row.fill(0.0f);

    const int half_w   = kWin / 2; // Integration length W/2 = 1024 samples
    const int short_h  = std::clamp(static_cast<int>(std::llround(sr * 0.008)), 64, half_w - 1); // 16 ms sharp RMS window
    const float inv_fft = 1.0f / static_cast<float>(kFft);
    const float mag_norm = 20.0f / (static_cast<float>(kWin) * 0.5f);

    for (int t = 0; t < n_frames; ++t) {
        const ptrdiff_t center = static_cast<ptrdiff_t>(t) * hop;
        const ptrdiff_t start  = center - half_w;

        double frame_sq = 0.0;
        prefix_sq[0]    = 0.0;
        for (int i = 0; i < kWin; ++i) {
            const ptrdiff_t idx = start + i;
            const float s = (idx >= 0 && static_cast<size_t>(idx) < n_smp) ? mono[static_cast<size_t>(idx)] : 0.0f;
            buf_a[static_cast<size_t>(i)] = (i < half_w) ? s : 0.0f;
            buf_b[static_cast<size_t>(i)] = s;
            prefix_sq[static_cast<size_t>(i + 1)] = prefix_sq[static_cast<size_t>(i)] + static_cast<double>(s) * s;
            frame_sq += static_cast<double>(s) * s;
        }
        std::fill(buf_a.begin() + kWin, buf_a.end(), 0.0f);
        std::fill(buf_b.begin() + kWin, buf_b.end(), 0.0f);

        track.frames[static_cast<size_t>(t)].time_sec = static_cast<double>(t) * track.hop_sec;
        const float frm_rms = static_cast<float>(std::sqrt(frame_sq / static_cast<double>(kWin)));
        const double short_sq = std::max(0.0, prefix_sq[static_cast<size_t>(half_w + short_h)] -
                                              prefix_sq[static_cast<size_t>(half_w - short_h)]);
        const float short_rms = static_cast<float>(std::sqrt(short_sq / static_cast<double>(2 * short_h)));
        frame_feats[static_cast<size_t>(t)].rms_db = 20.0f * std::log10(std::max(1e-7f, short_rms));

        auto& cur_lb = log_band_ring[static_cast<size_t>(t % 3)];
        if (frm_rms < rms_gate) {
            cur_lb.fill(0.0f);
            frame_unvoiced_score[static_cast<size_t>(t)] = 5.0f;
            continue;
        }

        // Cross-correlation of x[0..half_w-1] with x[0..kWin-1] via FFT -> exact YIN difference function d(tau)!
        pocketfft::r2c(shape_r, stride_f, stride_c, axes, pocketfft::FORWARD, buf_a.data(), spec_a.data(), 1.0f);
        pocketfft::r2c(shape_r, stride_f, stride_c, axes, pocketfft::FORWARD, buf_b.data(), spec_b.data(), 1.0f);

        // Extract 48-band Log-Filterbank SuperFlux (Böck & Widmer ISMIR 2013):
        // Each band spans ~1.5 semitones, and max-filtering ±1 band (3 semitones) on frame t-2
        // strongly suppresses even wide vocal vibrato while capturing crisp attacks!
        for (int b = 0; b < kFluxBands; ++b) {
            const int k0 = band_bins[static_cast<size_t>(b)];
            const int k1 = std::max(k0, band_bins[static_cast<size_t>(b + 1)]);
            float pk_mag = 0.0f;
            for (int k = k0; k <= k1; ++k) {
                pk_mag = std::max(pk_mag, std::abs(spec_b[static_cast<size_t>(k)]));
            }
            cur_lb[static_cast<size_t>(b)] = std::log1p(pk_mag * mag_norm);
        }
        if (t >= 2) {
            const auto& prev_lb = log_band_ring[static_cast<size_t>((t - 2) % 3)];
            double flux_sum = 0.0;
            for (int b = 0; b < kFluxBands; ++b) {
                float ref_max = prev_lb[static_cast<size_t>(b)];
                if (b > 0) ref_max = std::max(ref_max, prev_lb[static_cast<size_t>(b - 1)]);
                if (b + 1 < kFluxBands) ref_max = std::max(ref_max, prev_lb[static_cast<size_t>(b + 1)]);
                const float diff = cur_lb[static_cast<size_t>(b)] - ref_max;
                if (diff > 0.0f) flux_sum += static_cast<double>(diff);
            }
            raw_superflux[static_cast<size_t>(t)] = static_cast<float>(flux_sum / static_cast<double>(kFluxBands));
        }

        for (size_t k = 0; k < spec_a.size(); ++k) {
            spec_a[k] = std::conj(spec_a[k]) * spec_b[k];
        }
        pocketfft::c2r(shape_r, stride_c, stride_f, axes, pocketfft::BACKWARD, spec_a.data(), acf.data(), inv_fft);

        const double e0 = prefix_sq[static_cast<size_t>(half_w)];
        double running_sum = 0.0;
        cmndf[0] = 1.0f;
        for (int tau = 1; tau <= tau_max + 1; ++tau) {
            const double e_tau = prefix_sq[static_cast<size_t>(tau + half_w)] - prefix_sq[static_cast<size_t>(tau)];
            const double d_val = std::max(0.0, e0 + e_tau - 2.0 * static_cast<double>(acf[static_cast<size_t>(tau)]));
            running_sum += d_val;
            cmndf[static_cast<size_t>(tau)] = (running_sum > 1e-12)
                                                  ? static_cast<float>(d_val * static_cast<double>(tau) / running_sum)
                                                  : 1.0f;
        }

        // Find local minima of CMNDF in [tau_min, tau_max]
        std::vector<PitchCandidate> cands;
        float best_d = 1.0f;
        for (int tau = tau_min + 1; tau < tau_max; ++tau) {
            const float y0 = cmndf[static_cast<size_t>(tau - 1)];
            const float y1 = cmndf[static_cast<size_t>(tau)];
            const float y2 = cmndf[static_cast<size_t>(tau + 1)];
            if (y1 < y0 && y1 <= y2 && y1 < 0.42f) {
                const float denom = y0 - 2.0f * y1 + y2;
                const float delta = (std::abs(denom) > 1e-9f) ? std::clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f) : 0.0f;
                const float lag   = static_cast<float>(tau) + delta;
                const float hz    = static_cast<float>(sr) / std::max(1.0f, lag);
                const float midi  = hz_to_midi(hz);
                // Slight preference for shorter lags (higher fundamental over subharmonics 2*T0 when CMNDF is tied)
                const float score = (1.0f - y1) * 3.8f - 0.00018f * lag;
                cands.push_back({midi, hz, y1, score});
                best_d = std::min(best_d, y1);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const PitchCandidate& a, const PitchCandidate& b) {
            return a.score > b.score;
        });
        if (cands.size() > kMaxCand) cands.resize(kMaxCand);

        // Unvoiced score rises steeply when best CMNDF dip is weak (aperiodic noise / sibilants)
        frame_unvoiced_score[static_cast<size_t>(t)] = 2.65f + (best_d - 0.22f) * 4.5f;
        frame_cands[static_cast<size_t>(t)]          = std::move(cands);
    }

    // 2. Viterbi HMM decoding across [kMaxCand candidates + 1 unvoiced state] per frame
    // Eliminates octave jumps and breathy flicker!
    constexpr int kStates = kMaxCand + 1; // State kMaxCand = Unvoiced
    std::vector<float> prev_dp(kStates, -1e9f);
    std::vector<float> cur_dp(kStates, -1e9f);
    std::vector<int>   backptr(static_cast<size_t>(n_frames * kStates), kMaxCand);

    auto init_scores = [&](int t, std::vector<float>& dst) {
        const auto& c = frame_cands[static_cast<size_t>(t)];
        for (int s = 0; s < kMaxCand; ++s) {
            dst[static_cast<size_t>(s)] = (s < static_cast<int>(c.size())) ? c[static_cast<size_t>(s)].score : -1e9f;
        }
        dst[kMaxCand] = frame_unvoiced_score[static_cast<size_t>(t)];
    };

    init_scores(0, prev_dp);
    for (int t = 1; t < n_frames; ++t) {
        const auto& pc = frame_cands[static_cast<size_t>(t - 1)];
        const auto& cc = frame_cands[static_cast<size_t>(t)];

        for (int s = 0; s < kStates; ++s) {
            const bool cur_v = (s < static_cast<int>(cc.size()));
            if (s < kMaxCand && !cur_v) {
                cur_dp[static_cast<size_t>(s)] = -1e9f;
                continue;
            }
            const float emit = cur_v ? cc[static_cast<size_t>(s)].score : frame_unvoiced_score[static_cast<size_t>(t)];

            float best_val = -1e9f;
            int   best_ps  = kMaxCand;
            for (int ps = 0; ps < kStates; ++ps) {
                if (prev_dp[static_cast<size_t>(ps)] < -1e8f) continue;
                const bool prev_v = (ps < static_cast<int>(pc.size()));
                float trans = 0.0f;
                if (prev_v && cur_v) {
                    const float dm = std::abs(cc[static_cast<size_t>(s)].midi_semi - pc[static_cast<size_t>(ps)].midi_semi);
                    if (dm <= 0.6f) trans = 0.55f;       // Smooth continuous pitch trajectory
                    else if (dm <= 2.0f) trans = 0.15f;  // Natural portamento / vibrato
                    else if (std::abs(dm - 12.0f) < 0.8f) trans = -2.4f; // Strongly discourage spurious octave flips!
                    else trans = -0.55f - 0.09f * std::min(24.0f, dm);
                } else if (!prev_v && !cur_v) {
                    trans = 0.35f; // Stay unvoiced
                } else {
                    trans = -0.30f; // Voiced <-> Unvoiced switch cost
                }
                const float cand_val = prev_dp[static_cast<size_t>(ps)] + trans;
                if (cand_val > best_val) { best_val = cand_val; best_ps = ps; }
            }
            cur_dp[static_cast<size_t>(s)] = best_val + emit;
            backptr[static_cast<size_t>(t * kStates + s)] = best_ps;
        }
        prev_dp.swap(cur_dp);
    }

    std::vector<int> best_path(static_cast<size_t>(n_frames), kMaxCand);
    best_path[static_cast<size_t>(n_frames - 1)] = static_cast<int>(std::max_element(prev_dp.begin(), prev_dp.end()) - prev_dp.begin());
    for (int t = n_frames - 1; t > 0; --t) {
        best_path[static_cast<size_t>(t - 1)] = backptr[static_cast<size_t>(t * kStates + best_path[static_cast<size_t>(t)])];
    }

    for (int t = 0; t < n_frames; ++t) {
        const int st = best_path[static_cast<size_t>(t)];
        auto& f      = track.frames[static_cast<size_t>(t)];
        if (st < static_cast<int>(frame_cands[static_cast<size_t>(t)].size())) {
            const auto& c = frame_cands[static_cast<size_t>(t)][static_cast<size_t>(st)];
            f.voiced      = true;
            f.f0_hz       = c.f0_hz;
            f.midi_semi   = c.midi_semi;
            f.confidence  = std::clamp(1.0f - c.cmndf, 0.0f, 1.0f);
        } else {
            f.voiced     = false;
            f.f0_hz      = 0.0f;
            f.midi_semi  = 0.0f;
            f.confidence = 0.0f;
        }
    }

    // 3. Light 3-point median despike on isolated single-frame glitches inside voiced spans
    for (int t = 1; t + 1 < n_frames; ++t) {
        auto& f0 = track.frames[static_cast<size_t>(t - 1)];
        auto& f1 = track.frames[static_cast<size_t>(t)];
        auto& f2 = track.frames[static_cast<size_t>(t + 1)];
        if (f0.voiced && f1.voiced && f2.voiced) {
            const float mid = median_of({f0.midi_semi, f1.midi_semi, f2.midi_semi});
            if (std::abs(f1.midi_semi - mid) > 1.5f) {
                f1.midi_semi = mid;
                f1.f0_hz     = midi_to_hz(mid);
            }
        }
    }

    // 3b. Combine adaptive SuperFlux + 3-frame smoothed RMS valley-to-rise articulation cues
    //     and peak-pick into crisp single-frame onset impulses for the Tony 3-state HMM!
    {
        std::vector<float> smooth_db(static_cast<size_t>(n_frames), -120.0f);
        for (int t = 0; t < n_frames; ++t) {
            const int lo = std::max(0, t - 1);
            const int hi = std::min(n_frames - 1, t + 1);
            float sum = 0.0f;
            for (int k = lo; k <= hi; ++k) sum += frame_feats[static_cast<size_t>(k)].rms_db;
            smooth_db[static_cast<size_t>(t)] = sum / static_cast<float>(hi - lo + 1);
        }

        std::vector<float> excess_flux(static_cast<size_t>(n_frames), 0.0f);
        std::vector<float> pos_flux;
        pos_flux.reserve(static_cast<size_t>(n_frames));
        for (int t = 0; t < n_frames; ++t) {
            const int lo = std::max(0, t - 15);
            const int hi = std::min(n_frames - 1, t + 15);
            std::vector<float> win;
            win.reserve(static_cast<size_t>(hi - lo + 1));
            for (int k = lo; k <= hi; ++k) win.push_back(raw_superflux[static_cast<size_t>(k)]);
            const float med = median_of(std::move(win));
            const float ef  = std::max(0.0f, raw_superflux[static_cast<size_t>(t)] - 1.35f * med - 0.012f);
            excess_flux[static_cast<size_t>(t)] = ef;
            if (ef > 1e-4f) pos_flux.push_back(ef);
        }
        const float flux_scale = std::max(0.10f, percentile_of(std::move(pos_flux), 0.92f));

        std::vector<float> raw_onset(static_cast<size_t>(n_frames), 0.0f);
        for (int t = 2; t < n_frames; ++t) {
            const float nf = std::clamp(excess_flux[static_cast<size_t>(t)] / flux_scale, 0.0f, 1.0f);

            // Sharp 16ms RMS valley-to-rise articulation cue (catches repeated legato syllables/plucks on same pitch!)
            float prev_pk = -120.0f;
            for (int k = std::max(0, t - 16); k <= std::max(0, t - 4); ++k) {
                prev_pk = std::max(prev_pk, smooth_db[static_cast<size_t>(k)]);
            }
            float valley = 100.0f;
            for (int k = std::max(0, t - 5); k <= std::max(0, t - 1); ++k) {
                valley = std::min(valley, smooth_db[static_cast<size_t>(k)]);
            }
            float next_pk = -120.0f;
            for (int k = t; k <= std::min(n_frames - 1, t + 5); ++k) {
                next_pk = std::max(next_pk, smooth_db[static_cast<size_t>(k)]);
            }
            const float dip_db  = prev_pk - valley;
            const float rise_db = next_pk - valley;
            float rms_art = 0.0f;
            if (dip_db >= 4.0f && rise_db >= 3.5f) {
                const float local_slope = smooth_db[static_cast<size_t>(t)] - smooth_db[static_cast<size_t>(t - 1)];
                if (local_slope > 0.45f) {
                    rms_art = std::clamp((std::min(dip_db, rise_db) - 3.2f) / 4.5f, 0.0f, 1.0f);
                }
            }

            raw_onset[static_cast<size_t>(t)] = std::clamp(std::max(0.85f * nf, 0.85f * rms_art) + 0.35f * std::min(nf, rms_art), 0.0f, 1.0f);
        }

        // Non-maximum suppression (±30ms window) so each physical attack yields one crisp impulse
        for (int t = 1; t + 1 < n_frames; ++t) {
            const float v = raw_onset[static_cast<size_t>(t)];
            if (v < 0.22f) continue;
            bool is_peak = true;
            const int lo = std::max(0, t - 3);
            const int hi = std::min(n_frames - 1, t + 3);
            for (int k = lo; k <= hi; ++k) {
                if (k == t) continue;
                if (raw_onset[static_cast<size_t>(k)] > v || (k < t && raw_onset[static_cast<size_t>(k)] == v)) {
                    is_peak = false;
                    break;
                }
            }
            if (is_peak) {
                frame_feats[static_cast<size_t>(t)].onset_strength = v;
            }
        }
    }

    track.next_blob_id = 1;
    track.blobs        = segment_pitch_blobs(track.frames, track.hop_sec, track.next_blob_id, &frame_feats);
    track.analyzed     = true;
    return track;
}

int split_pitch_blob(StemPitchTrack& track, int blob_id, double split_time_sec) {
    for (size_t i = 0; i < track.blobs.size(); ++i) {
        if (track.blobs[i].id != blob_id) continue;
        auto orig = track.blobs[i];
        if (split_time_sec <= orig.start_sec + 0.035 || split_time_sec >= orig.end_sec - 0.035) return -1;

        auto median_in = [&](double t0, double t1, float fallback) -> float {
            std::vector<float> vals;
            for (const auto& f : track.frames) {
                if (f.voiced && f.time_sec >= t0 && f.time_sec < t1) vals.push_back(f.midi_semi);
            }
            return vals.empty() ? fallback : median_of(vals);
        };

        const float shift_old = orig.target_semi - orig.detected_semi;
        PitchBlob left_b  = orig;
        left_b.end_sec    = split_time_sec;
        left_b.detected_semi = median_in(left_b.start_sec, left_b.end_sec, orig.detected_semi);
        left_b.target_semi   = left_b.detected_semi + shift_old;
        left_b.user_edited   = true;

        PitchBlob right_b    = orig;
        right_b.id           = track.next_blob_id++;
        right_b.start_sec    = split_time_sec;
        right_b.detected_semi = median_in(right_b.start_sec, right_b.end_sec, orig.detected_semi);
        right_b.target_semi   = right_b.detected_semi + shift_old;
        right_b.user_edited   = true;

        track.blobs[i] = left_b;
        track.blobs.insert(track.blobs.begin() + static_cast<ptrdiff_t>(i + 1), right_b);
        return right_b.id;
    }
    return -1;
}

int glue_pitch_blobs(StemPitchTrack& track, int id_a, int id_b) {
    if (id_a == id_b) return -1;
    int ia = -1, ib = -1;
    for (size_t i = 0; i < track.blobs.size(); ++i) {
        if (track.blobs[i].id == id_a) ia = static_cast<int>(i);
        if (track.blobs[i].id == id_b) ib = static_cast<int>(i);
    }
    if (ia < 0 || ib < 0) return -1;
    if (ia > ib) std::swap(ia, ib);

    auto& a       = track.blobs[static_cast<size_t>(ia)];
    const auto& b = track.blobs[static_cast<size_t>(ib)];
    const double da = std::max(0.01, a.duration());
    const double db = std::max(0.01, b.duration());
    a.start_sec     = std::min(a.start_sec, b.start_sec);
    a.end_sec       = std::max(a.end_sec, b.end_sec);
    std::vector<float> vals;
    std::vector<float> wts;
    for (const auto& f : track.frames) {
        if (f.voiced && f.time_sec >= a.start_sec && f.time_sec < a.end_sec) {
            vals.push_back(f.midi_semi);
            wts.push_back(std::max(0.05f, f.confidence));
        }
    }
    const float shift_a = a.target_semi - a.detected_semi;
    a.detected_semi     = vals.empty()
                              ? static_cast<float>((a.detected_semi * da + b.detected_semi * db) / (da + db))
                              : huber_weighted_pitch(vals, wts);
    a.target_semi       = a.detected_semi + shift_a;
    a.user_edited       = true;
    track.blobs.erase(track.blobs.begin() + ib);
    return a.id;
}

} // namespace stem
