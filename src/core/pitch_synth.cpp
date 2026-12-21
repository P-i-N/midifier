#include "core/pitch_synth.hpp"
#include "core/audio_io.hpp"
#include "core/harmony.hpp"
#include "core/pitch_tracker.hpp"
#include "core/time_stretch.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace stem {

namespace {

constexpr double kTwoPi = 6.28318530717958647692;
constexpr float  kHalfPi = 1.5707963267948966f;

uint16_t resolve_scale_mask_at(
    const AutoTuneConfig&   at,
    const HarmonicAnalysis& harmony,
    double                  t_sec) {
    if (at.scale_lock_mode == ScaleLockMode::Chromatic) return 0x0FFFu;
    if (at.scale_lock_mode == ScaleLockMode::Custom) return at.custom_pitch_mask ? at.custom_pitch_mask : 0x0FFFu;
    if (at.scale_lock_mode == ScaleLockMode::ActiveChord && harmony.analyzed) {
        if (const auto* ch = find_chord_at(harmony.chords, t_sec); ch && ch->root_pc >= 0) {
            const uint16_t m = chord_pitch_mask(*ch, 0);
            if (m != 0) return m;
        }
    }
    if (harmony.analyzed) {
        return scale_mode_pitch_mask(harmony.key.tonic_pc, harmony.key.mode);
    }
    return 0x0FFFu;
}

// Extract waveform-synchronized glottal pitch marks across voiced segments using pYIN f0 periods.
std::vector<double> extract_pitch_marks(
    const std::vector<float>&      mono,
    int                            sr,
    const std::vector<PitchFrame>& frames,
    double                         hop_sec) {
    std::vector<double> marks;
    const size_t n_smp = mono.size();
    if (n_smp == 0 || frames.empty()) return marks;

    auto period_at_sample = [&](double smp) -> double {
        const size_t fi = std::min(frames.size() - 1,
            static_cast<size_t>(std::max(0.0, std::floor((smp / static_cast<double>(sr)) / hop_sec))));
        if (!frames[fi].voiced || frames[fi].f0_hz < 35.0f) return 0.0;
        return static_cast<double>(sr) / static_cast<double>(frames[fi].f0_hz);
    };

    double cur = 0.0;
    while (cur < static_cast<double>(n_smp)) {
        const double T0 = period_at_sample(cur);
        if (T0 <= 1.0) {
            cur += static_cast<double>(sr) * hop_sec * 0.5;
            continue;
        }

        // Anchor first peak in a voiced run
        if (marks.empty() || (cur - marks.back()) > T0 * 1.8) {
            const size_t lo = static_cast<size_t>(std::clamp(cur, 0.0, static_cast<double>(n_smp - 1)));
            const size_t hi = std::min(n_smp, static_cast<size_t>(cur + T0));
            size_t best = lo;
            float best_v = -1e9f;
            for (size_t i = lo; i < hi; ++i) {
                if (mono[i] > best_v) { best_v = mono[i]; best = i; }
            }
            marks.push_back(static_cast<double>(best));
            cur = static_cast<double>(best) + T0;
        } else {
            // Track next glottal peak within +/- 25% of expected period T0
            const double expected = marks.back() + T0;
            const size_t lo = static_cast<size_t>(std::clamp(expected - 0.25 * T0, 0.0, static_cast<double>(n_smp - 1)));
            const size_t hi = std::min(n_smp, static_cast<size_t>(expected + 0.25 * T0) + 1);
            size_t best = static_cast<size_t>(std::clamp(expected, 0.0, static_cast<double>(n_smp - 1)));
            float best_v = -1e9f;
            for (size_t i = lo; i < hi; ++i) {
                if (mono[i] > best_v) { best_v = mono[i]; best = i; }
            }
            marks.push_back(static_cast<double>(best));
            cur = static_cast<double>(best) + T0;
        }
    }
    return marks;
}

// Formant-preserving stereo TD-PSOLA pass given an evaluated `PitchEditCurve`.
// Unvoiced spans (consonants, sibilants, breaths) are copied verbatim so lyrics stay crystal clear!
StereoBuffer run_td_psola_stereo(
    const StereoBuffer&    src,
    const StemPitchTrack&  track,
    const PitchEditCurve&  curve,
    bool                   allow_unvoiced_passthrough = true) {
    const size_t n = src.num_frames();
    if (n == 0 || track.frames.empty()) return src;

    const int sr       = src.sample_rate;
    const double inv_sr = 1.0 / static_cast<double>(sr);
    const bool has_r   = (src.right.size() == n);
    const auto mono    = stereo_to_mono(src);
    const auto marks   = extract_pitch_marks(mono, sr, track.frames, track.hop_sec);

    StereoBuffer out;
    out.sample_rate = sr;
    out.left.assign(n, 0.0f);
    out.right.assign(n, 0.0f);

    if (marks.size() < 2) {
        return allow_unvoiced_passthrough ? src : out;
    }

    auto frame_idx_at = [&](double t_sec) -> size_t {
        if (track.hop_sec <= 1e-6) return 0;
        const int idx = static_cast<int>(std::llround(t_sec / track.hop_sec));
        return static_cast<size_t>(std::clamp(idx, 0, static_cast<int>(track.frames.size()) - 1));
    };

    // Build smooth voiced mask (with 12ms fade at voiced/unvoiced edges to guarantee click-free blends)
    std::vector<float> voiced_mask(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const size_t fi = frame_idx_at(static_cast<double>(i) * inv_sr);
        if (track.frames[fi].voiced) voiced_mask[i] = 1.0f;
    }
    const int fade_smp = std::max(16, static_cast<int>(sr * 0.010));
    std::vector<float> smooth_v(n, 0.0f);
    double run_s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        run_s += voiced_mask[i];
        if (i >= static_cast<size_t>(fade_smp)) run_s -= voiced_mask[i - static_cast<size_t>(fade_smp)];
        const size_t w = std::min(i + 1, static_cast<size_t>(fade_smp));
        smooth_v[i] = static_cast<float>(run_s / static_cast<double>(w));
    }

    // Build blob timing warp map (handles per-blob timing edge nudges cleanly)
    auto map_out_to_src_sec = [&](double out_t) -> double {
        for (const auto& b : track.blobs) {
            const double os = b.start_sec + b.time_offset_start;
            const double oe = b.end_sec + b.time_offset_end;
            if (oe > os + 0.02 && out_t >= os && out_t <= oe) {
                const double u = (out_t - os) / (oe - os);
                return b.start_sec + u * (b.end_sec - b.start_sec);
            }
        }
        return out_t;
    };

    std::vector<float> ola_l(n, 0.0f);
    std::vector<float> ola_r(n, 0.0f);
    std::vector<float> ola_w(n, 0.0f);

    // Helper: cubic/linear sample interpolation for formant shifting inside a single grain
    auto sample_interp = [&](const std::vector<float>& ch, double idx) -> float {
        if (idx < 0.0 || idx >= static_cast<double>(n - 1)) return 0.0f;
        const size_t i0 = static_cast<size_t>(idx);
        const float f   = static_cast<float>(idx - static_cast<double>(i0));
        return ch[i0] * (1.0f - f) + ch[i0 + 1] * f;
    };

    // Walk synthesis marks across the timeline
    double q = 0.0;
    size_t m_cursor = 0;
    while (q < static_cast<double>(n)) {
        const double out_t = q * inv_sr;
        const double src_t = std::clamp(map_out_to_src_sec(out_t), 0.0, static_cast<double>(n - 1) * inv_sr);
        const size_t fi    = frame_idx_at(src_t);

        if (!track.frames[fi].voiced || track.frames[fi].f0_hz < 35.0f) {
            q += static_cast<double>(sr) * 0.005;
            continue;
        }

        const double T0    = static_cast<double>(sr) / static_cast<double>(track.frames[fi].f0_hz);
        const float shift  = std::clamp(curve.shift_semitones[fi], -14.0f, 14.0f);
        const float gain   = curve.gain_linear[fi];
        const float f_semi = std::clamp(curve.formant_semi[fi], -6.0f, 6.0f);
        const double pitch_ratio   = std::pow(2.0, static_cast<double>(shift) / 12.0);
        const double formant_ratio = std::pow(2.0, static_cast<double>(f_semi) / 12.0);
        const double T_syn = std::clamp(T0 / pitch_ratio, 16.0, 2205.0);

        // Locate closest analysis pitch mark `p_k` to `src_t * sr`
        const double src_smp = src_t * static_cast<double>(sr);
        while (m_cursor + 1 < marks.size() && marks[m_cursor + 1] < src_smp) ++m_cursor;
        while (m_cursor > 0 && marks[m_cursor] > src_smp) --m_cursor;
        size_t best_m = m_cursor;
        if (m_cursor + 1 < marks.size() && std::abs(marks[m_cursor + 1] - src_smp) < std::abs(marks[m_cursor] - src_smp)) {
            best_m = m_cursor + 1;
        }
        const double p_center = marks[best_m];

        // Extract 2-period Hann-windowed grain around `p_center` and overlap-add at `q`!
        // Because grain width is tied to original T0, vocal tract formants stay naturally preserved!
        const int half_len = std::clamp(static_cast<int>(std::llround(T0)), 16, 1500);
        const int q_int    = static_cast<int>(std::llround(q));
        const double inv_2h = 1.0 / static_cast<double>(2 * half_len);

        for (int k = -half_len; k <= half_len; ++k) {
            const int dst_i = q_int + k;
            if (dst_i < 0 || static_cast<size_t>(dst_i) >= n) continue;

            const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(k + half_len) * inv_2h));
            const double read_pos = p_center + static_cast<double>(k) * formant_ratio;
            const float sl = sample_interp(src.left, read_pos) * gain;
            const float sr_v = has_r ? (sample_interp(src.right, read_pos) * gain) : sl;

            const float wf = static_cast<float>(w);
            ola_l[static_cast<size_t>(dst_i)] += sl * wf;
            ola_r[static_cast<size_t>(dst_i)] += sr_v * wf;
            ola_w[static_cast<size_t>(dst_i)] += wf;
        }

        q += T_syn;
    }

    // Blend PSOLA voiced regions seamlessly with untouched unvoiced consonants/breaths
    for (size_t i = 0; i < n; ++i) {
        const float orig_l = src.left[i];
        const float orig_r = has_r ? src.right[i] : orig_l;
        const float vm     = smooth_v[i];

        float psola_l = 0.0f, psola_r = 0.0f;
        if (ola_w[i] > 1e-4f) {
            const float inv_w = 1.0f / ola_w[i];
            psola_l = ola_l[i] * inv_w;
            psola_r = ola_r[i] * inv_w;
        } else if (allow_unvoiced_passthrough) {
            psola_l = orig_l;
            psola_r = orig_r;
        }

        if (allow_unvoiced_passthrough) {
            out.left[i]  = vm * psola_l + (1.0f - vm) * orig_l;
            out.right[i] = vm * psola_r + (1.0f - vm) * orig_r;
        } else {
            // Harmony layers only synthesize pitched voiced audio (don't double sibilants/breaths!)
            out.left[i]  = vm * psola_l;
            out.right[i] = vm * psola_r;
        }
    }

    return out;
}

} // namespace

PitchEditCurve evaluate_pitch_edit_curve(
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony,
    int                     harmony_diatonic_offset) {
    PitchEditCurve curve;
    const size_t nf = track.frames.size();
    curve.target_midi.assign(nf, 0.0f);
    curve.shift_semitones.assign(nf, 0.0f);
    curve.gain_linear.assign(nf, 1.0f);
    curve.formant_semi.assign(nf, track.autotune.formant_shift_semi);
    if (nf == 0) return curve;

    // 1. Compute slow pitch baseline (~150 ms moving average across voiced frames) to separate drift vs 5-7 Hz vibrato
    const int half_vib = std::max(1, static_cast<int>(std::llround(0.075 / std::max(0.002, track.hop_sec))));
    std::vector<float> slow_midi(nf, 0.0f);
    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        double sum = 0.0;
        int cnt    = 0;
        const size_t lo = (t > static_cast<size_t>(half_vib)) ? (t - static_cast<size_t>(half_vib)) : 0;
        const size_t hi = std::min(nf - 1, t + static_cast<size_t>(half_vib));
        for (size_t k = lo; k <= hi; ++k) {
            if (track.frames[k].voiced && std::abs(track.frames[k].midi_semi - track.frames[t].midi_semi) < 1.2f) {
                sum += track.frames[k].midi_semi;
                ++cnt;
            }
        }
        slow_midi[t] = (cnt > 0) ? static_cast<float>(sum / static_cast<double>(cnt)) : track.frames[t].midi_semi;
    }

    // 2. Apply Melodyne PitchBlob overrides
    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        curve.target_midi[t] = track.frames[t].midi_semi;
    }

    for (const auto& b : track.blobs) {
        const float center_pull = std::clamp(b.pitch_center_pct * 0.01f, 0.0f, 1.0f);
        const float vib_scale   = std::clamp(b.vibrato_scale, 0.0f, 2.0f);
        const float gain_lin    = std::pow(10.0f, std::clamp(b.gain_db, -18.0f, 12.0f) / 20.0f);

        for (size_t t = 0; t < nf; ++t) {
            const double ts = track.frames[t].time_sec;
            if (ts < b.start_sec - 1e-4 || ts >= b.end_sec + 1e-4) continue;
            if (!track.frames[t].voiced) continue;

            const float orig = track.frames[t].midi_semi;
            const float slow = slow_midi[t];
            const float vib  = orig - slow;
            const float drift = slow - b.detected_semi;

            curve.target_midi[t]  = b.target_semi + drift * (1.0f - center_pull) + vib * vib_scale;
            curve.gain_linear[t]  = gain_lin;
            curve.formant_semi[t] = track.autotune.formant_shift_semi + b.formant_semi;
        }
    }

    // 3. Apply Scale-Locked Auto-Tune (with exponential Retune Speed & Vibrato Preservation!)
    const auto& at = track.autotune;
    if (at.enabled && at.amount > 1e-3f) {
        const float tau_s = std::max(0.0f, at.retune_speed_ms) * 0.001f;
        const float alpha = (tau_s <= 0.001f) ? 1.0f : (1.0f - std::exp(-static_cast<float>(track.hop_sec) / tau_s));
        float smoothed_corr = 0.0f;

        for (size_t t = 0; t < nf; ++t) {
            if (!track.frames[t].voiced) {
                smoothed_corr = 0.0f;
                continue;
            }
            const uint16_t mask = resolve_scale_mask_at(at, harmony, track.frames[t].time_sec);
            const float base_p  = curve.target_midi[t];
            const float vib     = track.frames[t].midi_semi - slow_midi[t];
            // Snap the de-vibrato center when vibrato_preserve > 0 so singers retain natural vibrato!
            const float ref_p   = base_p - vib * std::clamp(at.vibrato_preserve, 0.0f, 1.0f);
            const float snapped = snap_midi_to_scale_mask(ref_p, mask);
            const float desired_corr = (snapped - ref_p) * std::clamp(at.amount, 0.0f, 1.0f);

            smoothed_corr += alpha * (desired_corr - smoothed_corr);
            curve.target_midi[t] = base_p + smoothed_corr;
        }
    }

    // 4. Optional Diatonic Harmony Layer shift (e.g. +2 = diatonic 3rd above in detected Key/Mode)
    const uint16_t key_mask = harmony.analyzed ? scale_mode_pitch_mask(harmony.key.tonic_pc, harmony.key.mode) : 0x0FFFu;
    const float whole_shift = at.whole_stem_shift_semi + at.whole_stem_fine_cents * 0.01f;

    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        float tgt = curve.target_midi[t];
        if (harmony_diatonic_offset != 0) {
            tgt = shift_midi_diatonic(tgt, harmony_diatonic_offset, key_mask);
        }
        tgt += whole_shift;
        curve.target_midi[t]     = tgt;
        curve.shift_semitones[t] = tgt - track.frames[t].midi_semi;
    }

    return curve;
}

StereoBuffer synthesize_pitch_edited_stem(
    const StereoBuffer&     src_stem,
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony) {
    if (src_stem.empty()) return {};
    if (!track.has_active_edits()) return {};

    // Check if only whole-stem shift / formant shift is active (no blob edits, no Auto-Tune, no harmonies):
    // In that case, polyphonic Signalsmith Stretch handles both chords & vocals cleanly!
    bool has_mono_edits = track.autotune.enabled;
    for (const auto& b : track.blobs) {
        if (b.user_edited || std::abs(b.target_semi - b.detected_semi) > 0.01f ||
            b.pitch_center_pct > 0.5f || std::abs(b.vibrato_scale - 1.0f) > 0.01f ||
            std::abs(b.gain_db) > 0.05f || std::abs(b.formant_semi) > 0.01f ||
            std::abs(b.time_offset_start) > 0.001 || std::abs(b.time_offset_end) > 0.001) {
            has_mono_edits = true;
            break;
        }
    }
    for (const auto& h : track.harmonies) {
        if (h.enabled) { has_mono_edits = true; break; }
    }

    if (!has_mono_edits || !track.analyzed || track.frames.empty()) {
        const float total_st = track.autotune.whole_stem_shift_semi + track.autotune.whole_stem_fine_cents * 0.01f;
        return pitch_time_process_stereo(src_stem, 1.0f, total_st,
                                         track.autotune.preserve_formants, track.autotune.formant_shift_semi);
    }

    // Monophonic Melodyne + Auto-Tune synthesis via Formant-Preserving TD-PSOLA!
    auto main_curve = evaluate_pitch_edit_curve(track, harmony, 0);
    if (!track.autotune.preserve_formants) {
        // When user disables formant preservation, let formants shift naturally with pitch
        for (size_t i = 0; i < main_curve.formant_semi.size(); ++i) {
            main_curve.formant_semi[i] += main_curve.shift_semitones[i];
        }
    }
    StereoBuffer out = run_td_psola_stereo(src_stem, track, main_curve, /*allow_unvoiced_passthrough=*/true);

    // Mix any enabled Diatonic Harmony Layers (+3rd, -3rd, +5th) with stereo panning!
    for (const auto& hl : track.harmonies) {
        if (!hl.enabled || hl.interval_diatonic == 0) continue;
        auto h_curve = evaluate_pitch_edit_curve(track, harmony, hl.interval_diatonic);
        // Subtle natural vocal tract offset so harmony layer sounds like a distinct backing singer
        const float f_off = (hl.interval_diatonic > 0 ? 0.45f : -0.65f) + hl.formant_shift;
        for (float& fs : h_curve.formant_semi) fs += f_off;

        const StereoBuffer h_buf = run_td_psola_stereo(src_stem, track, h_curve, /*allow_unvoiced_passthrough=*/false);
        const float p     = std::clamp(hl.pan, -1.0f, 1.0f);
        const float pan_l = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
        const float pan_r = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
        const float g     = std::clamp(hl.gain, 0.0f, 1.5f);

        const size_t n = std::min(out.num_frames(), h_buf.num_frames());
        for (size_t i = 0; i < n; ++i) {
            out.left[i]  += h_buf.left[i] * g * pan_l;
            out.right[i] += h_buf.right[i] * g * pan_r;
        }
    }

    return out;
}

} // namespace stem
