#include "core/harmony.hpp"
#include "core/audio_io.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace stem {

namespace {

struct ChordQualityTemplate {
    const char*        quality;
    std::vector<int>   intervals; // Semitones above root
    float              prior;     // Gentle complexity prior (triads slightly favored over dense extensions)
};

const std::vector<ChordQualityTemplate>& chord_quality_templates() {
    static const std::vector<ChordQualityTemplate> kQuals = {
        {"",     {0, 4, 7},      0.040f},
        {"m",    {0, 3, 7},      0.040f},
        {"7",    {0, 4, 7, 10},  0.015f},
        {"maj7", {0, 4, 7, 11},  0.012f},
        {"m7",   {0, 3, 7, 10},  0.015f},
        {"sus4", {0, 5, 7},      0.010f},
        {"sus2", {0, 2, 7},      0.008f},
        {"dim",  {0, 3, 6},      0.012f},
        {"dim7", {0, 3, 6, 9},   0.004f},
        {"m7b5", {0, 3, 6, 10},  0.006f},
        {"aug",  {0, 4, 8},      0.006f},
        {"6",    {0, 4, 7, 9},   0.002f},
        {"m6",   {0, 3, 7, 9},   0.002f},
        {"5",    {0, 7},        -0.015f},
    };
    return kQuals;
}

struct ChordState {
    int                    root_pc = -1; // -1 = N
    std::string            quality;
    std::array<float, 12>  tmpl{};
    uint16_t               mask    = 0;
    float                  prior   = 0.0f;
};

std::vector<ChordState> build_chord_dictionary() {
    std::vector<ChordState> states;
    // State 0: N (No Chord)
    states.push_back({-1, "", {}, 0, 0.0f});

    for (int root = 0; root < 12; ++root) {
        for (const auto& q : chord_quality_templates()) {
            ChordState st;
            st.root_pc = root;
            st.quality = q.quality;
            st.prior   = q.prior;
            double sq  = 0.0;
            for (size_t idx = 0; idx < q.intervals.size(); ++idx) {
                const int pc = (root + q.intervals[idx]) % 12;
                // Root gets slightly stronger weight than upper extensions
                const float w = (idx == 0) ? 1.15f : 1.0f;
                st.tmpl[static_cast<size_t>(pc)] = w;
                st.mask |= static_cast<uint16_t>(1u << pc);
                sq += static_cast<double>(w) * static_cast<double>(w);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-9, sq)));
            for (float& v : st.tmpl) v *= inv;
            states.push_back(std::move(st));
        }
    }
    return states;
}

// Per-mode pitch-class weight profiles (empirically balanced Krumhansl / Temperley + modal degree contrast)
struct ModeProfile {
    ScaleMode             mode;
    std::array<float, 12> weights;
    bool                  tonic_is_minor;
};

const std::array<ModeProfile, 7>& modal_profiles() {
    static const std::array<ModeProfile, 7> kProfs = {{
        // Ionian (Major): 0, 2, 4, 5, 7, 9, 11
        {ScaleMode::Ionian,        {6.35f, 1.50f, 3.48f, 1.50f, 4.38f, 4.09f, 1.50f, 5.19f, 1.50f, 3.66f, 1.50f, 2.88f}, false},
        // Aeolian (Natural Minor): 0, 2, 3, 5, 7, 8, 10
        {ScaleMode::Aeolian,       {6.33f, 1.50f, 3.52f, 5.38f, 1.50f, 3.53f, 1.50f, 4.75f, 3.98f, 1.50f, 3.34f, 1.50f}, true },
        // Dorian: 0, 2, 3, 5, 7, 9, 10 (minor 3rd + raised major 6th!)
        {ScaleMode::Dorian,        {6.30f, 1.40f, 3.60f, 5.30f, 1.40f, 3.60f, 1.40f, 4.80f, 1.40f, 4.25f, 3.45f, 1.40f}, true },
        // Mixolydian: 0, 2, 4, 5, 7, 9, 10 (major 3rd + flat 7th!)
        {ScaleMode::Mixolydian,    {6.30f, 1.40f, 3.50f, 1.40f, 4.40f, 3.90f, 1.40f, 5.10f, 1.40f, 3.60f, 4.10f, 1.40f}, false},
        // Phrygian: 0, 1, 3, 5, 7, 8, 10 (flat 2nd + minor 3rd!)
        {ScaleMode::Phrygian,      {6.30f, 4.15f, 1.40f, 5.20f, 1.40f, 3.60f, 1.40f, 4.80f, 3.85f, 1.40f, 3.35f, 1.40f}, true },
        // Lydian: 0, 2, 4, 6, 7, 9, 11 (major 3rd + raised #4!)
        {ScaleMode::Lydian,        {6.30f, 1.40f, 3.50f, 1.40f, 4.40f, 1.40f, 4.20f, 5.10f, 1.40f, 3.60f, 1.40f, 3.10f}, false},
        // Harmonic Minor: 0, 2, 3, 5, 7, 8, 11 (minor 3rd + raised major 7th!)
        {ScaleMode::HarmonicMinor, {6.33f, 1.40f, 3.50f, 5.35f, 1.40f, 3.55f, 1.40f, 4.85f, 3.95f, 1.40f, 1.40f, 4.10f}, true },
    }};
    return kProfs;
}

std::vector<float> mix_mono_add(const std::vector<float>& a, const StereoBuffer& b, float weight = 1.0f) {
    if (b.empty()) return a;
    const auto bm = stereo_to_mono(b);
    std::vector<float> out = a;
    if (out.size() < bm.size()) out.resize(bm.size(), 0.0f);
    for (size_t i = 0; i < bm.size(); ++i) out[i] += bm[i] * weight;
    return out;
}

// Simple 1-pole 220 Hz lowpass for bass fallback when no dedicated Bass stem is available
std::vector<float> lowpass_bass(const std::vector<float>& x, int sr) {
    if (x.empty()) return {};
    const float alpha = 1.0f - std::exp(-2.0f * 3.14159265f * 220.0f / static_cast<float>(sr));
    std::vector<float> y(x.size(), 0.0f);
    float s1 = 0.0f, s2 = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        s1 += alpha * (x[i] - s1);
        s2 += alpha * (s1 - s2);
        y[i] = s2;
    }
    return y;
}

} // namespace

HarmonicAnalysis analyze_harmony_from_stems(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const BeatGrid&                            beat_grid) {
    HarmonicAnalysis res;

    // 1. Fuse harmonic accompaniment stems (excluding Drums & Vocals!) + separate Bass stem
    std::vector<float> harm_mono;
    std::vector<float> bass_mono;
    int sr = 44100;

    for (int s = 0; s < kNumStems; ++s) {
        const auto sk  = static_cast<StemKind>(s);
        const auto& sb = stems[static_cast<size_t>(s)];
        if (sb.empty()) continue;
        sr = sb.sample_rate;
        if (sk == StemKind::Bass) {
            if (compute_rms_db(sb) > -52.0f) bass_mono = stereo_to_mono(sb);
        } else if (stem_spec(sk).is_harmonic && compute_rms_db(sb) > -55.0f) {
            harm_mono = mix_mono_add(harm_mono, sb, 1.0f);
        }
    }

    // Fallback to full mix if song only has Vocals/Drums or unseparated audio
    if (harm_mono.empty() && !fallback_mix.empty()) {
        sr        = fallback_mix.sample_rate;
        harm_mono = stereo_to_mono(fallback_mix);
    }
    if (harm_mono.empty()) return res;

    if (bass_mono.empty()) {
        bass_mono = lowpass_bass(harm_mono, sr);
    }
    // Include bass gently in harmonic mix as well (helps bass-heavy synth/rock riffs)
    const size_t n_common = std::min(harm_mono.size(), bass_mono.size());
    std::vector<float> harm_plus_bass = harm_mono;
    for (size_t i = 0; i < n_common; ++i) harm_plus_bass[i] += 0.45f * bass_mono[i];

    // 2. Compute true multi-octave CQT & 12-bin Chroma
    constexpr int kHop = 1024; // ~23 ms frames (ultra-fast for chord analysis)
    const CqtResult cqt_harm = compute_cqt(harm_plus_bass, sr, kHop, 36, 7, 24);
    const CqtResult cqt_bass = compute_cqt(bass_mono, sr, kHop, 36, 4, 24); // C1..B4
    if (cqt_harm.n_frames <= 0) return res;

    const auto harm_chroma = compute_cqt_chroma(cqt_harm, 1, 5, false);
    const auto bass_chroma = compute_cqt_chroma(cqt_bass, 0, 2, true); // C1..B3 with 2nd-harm suppression
    const double dur_sec   = static_cast<double>(harm_mono.size()) / static_cast<double>(sr);

    // 3. Build beat-synchronous intervals from BeatGrid
    std::vector<double> beat_edges;
    if (beat_grid.beats_sec.size() >= 2) {
        if (beat_grid.beats_sec.front() > 0.15) beat_edges.push_back(0.0);
        for (double b : beat_grid.beats_sec) {
            if (b >= 0.0 && b < dur_sec - 0.05) {
                if (beat_edges.empty() || b > beat_edges.back() + 0.08) beat_edges.push_back(b);
            }
        }
    } else {
        for (double t = 0.0; t < dur_sec - 0.05; t += 0.5) beat_edges.push_back(t);
    }
    if (beat_edges.empty()) beat_edges.push_back(0.0);
    beat_edges.push_back(dur_sec);

    const size_t n_beats = beat_edges.size() - 1;
    std::vector<std::array<float, 12>> beat_hc(n_beats);
    std::vector<std::array<float, 12>> beat_bc(n_beats);
    std::vector<float>                 beat_rms(n_beats, 0.0f);
    std::vector<bool>                  beat_is_db(n_beats, false);

    std::array<double, 12> global_chroma{};
    std::array<double, 12> global_bass{};

    for (size_t b = 0; b < n_beats; ++b) {
        const double t0 = beat_edges[b];
        const double t1 = beat_edges[b + 1];
        for (double db : beat_grid.downbeats_sec) {
            if (std::abs(db - t0) <= 0.06) { beat_is_db[b] = true; break; }
        }
        const int f0 = std::clamp(static_cast<int>(std::floor(t0 * cqt_harm.frame_rate_hz)), 0, cqt_harm.n_frames - 1);
        const int f1 = std::clamp(static_cast<int>(std::ceil(t1 * cqt_harm.frame_rate_hz)), f0 + 1, cqt_harm.n_frames);

        // Compute beat RMS energy
        const size_t s0 = std::min(harm_plus_bass.size(), static_cast<size_t>(t0 * sr));
        const size_t s1 = std::min(harm_plus_bass.size(), static_cast<size_t>(t1 * sr));
        double sq = 0.0;
        for (size_t i = s0; i < s1; ++i) sq += static_cast<double>(harm_plus_bass[i]) * harm_plus_bass[i];
        beat_rms[b] = (s1 > s0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(s1 - s0))) : 0.0f;

        std::array<double, 12> h_acc{}, b_acc{};
        for (int f = f0; f < f1; ++f) {
            const float* hr = harm_chroma.data() + static_cast<size_t>(f * 12);
            const float* br = (f < cqt_bass.n_frames) ? (bass_chroma.data() + static_cast<size_t>(f * 12)) : nullptr;
            for (int pc = 0; pc < 12; ++pc) {
                h_acc[static_cast<size_t>(pc)] += hr[pc];
                if (br) b_acc[static_cast<size_t>(pc)] += br[pc];
            }
        }
        double h_n = 0.0, b_n = 0.0;
        for (int pc = 0; pc < 12; ++pc) {
            h_n += h_acc[static_cast<size_t>(pc)] * h_acc[static_cast<size_t>(pc)];
            b_n += b_acc[static_cast<size_t>(pc)] * b_acc[static_cast<size_t>(pc)];
        }
        const double inv_h = (h_n > 1e-12) ? (1.0 / std::sqrt(h_n)) : 0.0;
        const double inv_b = (b_n > 1e-12) ? (1.0 / std::sqrt(b_n)) : 0.0;
        for (int pc = 0; pc < 12; ++pc) {
            beat_hc[b][static_cast<size_t>(pc)] = static_cast<float>(h_acc[static_cast<size_t>(pc)] * inv_h);
            beat_bc[b][static_cast<size_t>(pc)] = static_cast<float>(b_acc[static_cast<size_t>(pc)] * inv_b);
            if (beat_rms[b] > 0.008f) {
                global_chroma[static_cast<size_t>(pc)] += beat_hc[b][static_cast<size_t>(pc)] * (t1 - t0);
                global_bass[static_cast<size_t>(pc)]   += beat_bc[b][static_cast<size_t>(pc)] * (t1 - t0);
            }
        }
    }

    // 4. Viterbi HMM Decoding over 169 chord states
    const auto dict   = build_chord_dictionary();
    const size_t n_st = dict.size();

    std::vector<float> prev_dp(n_st, -1e9f);
    std::vector<float> cur_dp(n_st, -1e9f);
    std::vector<int>   backptr(n_beats * n_st, 0);

    auto emission_score = [&](size_t b, size_t s_idx) -> float {
        if (s_idx == 0) {
            // No Chord wins cleanly when beat is silent/nearly silent
            return (beat_rms[b] < 0.006f) ? 1.25f : 0.35f;
        }
        if (beat_rms[b] < 0.004f) return 0.0f;

        const auto& st = dict[s_idx];
        float dot = 0.0f;
        for (int pc = 0; pc < 12; ++pc) {
            dot += beat_hc[b][static_cast<size_t>(pc)] * st.tmpl[static_cast<size_t>(pc)];
        }
        // Strong root confirmation from Bass stem!
        const float bass_root = beat_bc[b][static_cast<size_t>(st.root_pc)];
        // Penalize strong non-chord tones present in harmonic chroma
        float non_chord = 0.0f;
        for (int pc = 0; pc < 12; ++pc) {
            if ((st.mask & (1u << pc)) == 0) non_chord += beat_hc[b][static_cast<size_t>(pc)];
        }
        return dot + 0.24f * bass_root - 0.10f * non_chord + st.prior;
    };

    for (size_t s = 0; s < n_st; ++s) prev_dp[s] = emission_score(0, s);

    for (size_t b = 1; b < n_beats; ++b) {
        // Switching chord is much cheaper on a bar Downbeat than mid-bar!
        const float switch_pen = beat_is_db[b] ? 0.09f : 0.28f;

        // Track best & second-best previous state in O(S) instead of O(S^2)
        size_t best1 = 0, best2 = 1;
        if (prev_dp[1] > prev_dp[0]) std::swap(best1, best2);
        for (size_t s = 2; s < n_st; ++s) {
            if (prev_dp[s] > prev_dp[best1]) { best2 = best1; best1 = s; }
            else if (prev_dp[s] > prev_dp[best2]) { best2 = s; }
        }

        for (size_t s = 0; s < n_st; ++s) {
            const float stay_v = prev_dp[s];
            const size_t alt   = (best1 == s) ? best2 : best1;
            const float sw_v   = prev_dp[alt] - switch_pen;
            if (stay_v >= sw_v) {
                cur_dp[s]                    = stay_v + emission_score(b, s);
                backptr[b * n_st + s]        = static_cast<int>(s);
            } else {
                cur_dp[s]                    = sw_v + emission_score(b, s);
                backptr[b * n_st + s]        = static_cast<int>(alt);
            }
        }
        prev_dp.swap(cur_dp);
    }

    std::vector<int> path(n_beats, 0);
    path[n_beats - 1] = static_cast<int>(std::max_element(prev_dp.begin(), prev_dp.end()) - prev_dp.begin());
    for (int b = static_cast<int>(n_beats) - 1; b > 0; --b) {
        path[static_cast<size_t>(b - 1)] = backptr[static_cast<size_t>(b) * n_st + static_cast<size_t>(path[static_cast<size_t>(b)])];
    }

    // 5. Merge consecutive identical chords & annotate slash inversions from Bass stem
    for (size_t b = 0; b < n_beats; ++b) {
        const auto& st = dict[static_cast<size_t>(path[b])];
        int bass_pc = st.root_pc;
        if (st.root_pc >= 0) {
            int best_b = st.root_pc;
            float best_bv = beat_bc[b][static_cast<size_t>(st.root_pc)];
            for (int pc = 0; pc < 12; ++pc) {
                if ((st.mask & (1u << pc)) && beat_bc[b][static_cast<size_t>(pc)] > best_bv) {
                    best_bv = beat_bc[b][static_cast<size_t>(pc)];
                    best_b  = pc;
                }
            }
            if (best_b != st.root_pc && best_bv > 0.65f &&
                best_bv > 1.75f * std::max(0.05f, beat_bc[b][static_cast<size_t>(st.root_pc)])) {
                bass_pc = best_b;
            }
        }

        const float conf = std::clamp(emission_score(b, static_cast<size_t>(path[b])), 0.0f, 1.0f);
        if (!res.chords.empty() && res.chords.back().root_pc == st.root_pc &&
            res.chords.back().quality == st.quality && res.chords.back().bass_pc == bass_pc) {
            res.chords.back().end_sec    = beat_edges[b + 1];
            res.chords.back().confidence = std::max(res.chords.back().confidence, conf);
        } else {
            res.chords.push_back({beat_edges[b], beat_edges[b + 1], st.root_pc, st.quality, bass_pc, conf, false});
        }
    }

    // 6. Key & 7-Mode Estimation combining Global Chroma + Diatonic Chord Fit + Bass/Cadence Tonic Anchors
    double gc_norm = 0.0, gb_norm = 0.0;
    for (int pc = 0; pc < 12; ++pc) {
        gc_norm += global_chroma[static_cast<size_t>(pc)] * global_chroma[static_cast<size_t>(pc)];
        gb_norm += global_bass[static_cast<size_t>(pc)] * global_bass[static_cast<size_t>(pc)];
    }
    gc_norm = std::sqrt(std::max(1e-12, gc_norm));
    gb_norm = std::sqrt(std::max(1e-12, gb_norm));

    std::array<double, 12> chord_root_dur{};
    std::array<bool, 12>   root_is_minor_weighted{};
    std::array<double, 12> root_min_dur{}, root_maj_dur{};
    double total_chord_dur = 0.0;
    int first_chord_root = -1, last_chord_root = -1;
    bool first_chord_minor = false, last_chord_minor = false;

    for (const auto& c : res.chords) {
        if (c.root_pc < 0) continue;
        const double d = c.end_sec - c.start_sec;
        const bool is_min = (!c.quality.empty() && c.quality[0] == 'm' && c.quality != "maj7");
        if (first_chord_root < 0) { first_chord_root = c.root_pc; first_chord_minor = is_min; }
        last_chord_root  = c.root_pc;
        last_chord_minor = is_min;
        chord_root_dur[static_cast<size_t>(c.root_pc)] += d;
        if (is_min) root_min_dur[static_cast<size_t>(c.root_pc)] += d;
        else        root_maj_dur[static_cast<size_t>(c.root_pc)] += d;
        total_chord_dur += d;
    }
    for (int pc = 0; pc < 12; ++pc) {
        root_is_minor_weighted[static_cast<size_t>(pc)] = root_min_dur[static_cast<size_t>(pc)] > root_maj_dur[static_cast<size_t>(pc)];
    }

    double best_score = -1e9, second_score = -1e9;
    KeyScaleResult best_key;
    best_key.tuning_cents = cqt_harm.tuning_cents;

    for (int tonic = 0; tonic < 12; ++tonic) {
        for (const auto& mp : modal_profiles()) {
            // (a) Pearson correlation with modal pitch-class profile
            double mx = 0.0, my = 0.0;
            for (int i = 0; i < 12; ++i) {
                mx += global_chroma[static_cast<size_t>((tonic + i) % 12)] / gc_norm;
                my += mp.weights[static_cast<size_t>(i)];
            }
            mx /= 12.0; my /= 12.0;
            double cov = 0.0, vx = 0.0, vy = 0.0;
            for (int i = 0; i < 12; ++i) {
                const double dx = global_chroma[static_cast<size_t>((tonic + i) % 12)] / gc_norm - mx;
                const double dy = mp.weights[static_cast<size_t>(i)] - my;
                cov += dx * dy; vx += dx * dx; vy += dy * dy;
            }
            const double corr = cov / std::sqrt(std::max(1e-12, vx * vy));

            // (b) Diatonic chord tone fit
            const uint16_t smask = scale_mode_pitch_mask(tonic, mp.mode);
            double fit_dur = 0.0;
            for (const auto& c : res.chords) {
                if (c.root_pc < 0) continue;
                const uint16_t cm = chord_pitch_mask(c, 0);
                int in_s = 0, tot = 0;
                for (int pc = 0; pc < 12; ++pc) {
                    if (cm & (1u << pc)) {
                        ++tot;
                        if (smask & (1u << pc)) ++in_s;
                    }
                }
                if (tot > 0) fit_dur += (c.end_sec - c.start_sec) * (static_cast<double>(in_s) / static_cast<double>(tot));
            }
            const double diatonic_fit = (total_chord_dur > 1e-6) ? (fit_dur / total_chord_dur) : 0.0;

            // (c) Tonic anchor: Bass prominence + Tonic chord duration + First/Last cadence + Quality match
            const double bass_tonic  = global_bass[static_cast<size_t>(tonic)] / gb_norm;
            const double root_share  = (total_chord_dur > 1e-6) ? (chord_root_dur[static_cast<size_t>(tonic)] / total_chord_dur) : 0.0;
            double cadence_bonus     = 0.0;
            if (first_chord_root == tonic) cadence_bonus += (first_chord_minor == mp.tonic_is_minor) ? 0.18 : -0.05;
            if (last_chord_root == tonic)  cadence_bonus += (last_chord_minor == mp.tonic_is_minor) ? 0.22 : -0.05;
            if (chord_root_dur[static_cast<size_t>(tonic)] > 0.0 && root_is_minor_weighted[static_cast<size_t>(tonic)] != mp.tonic_is_minor) {
                cadence_bonus -= 0.28; // Strong penalty if tonic chord is minor when testing a major mode (or vice versa)
            }

            // Slight musical prior favoring Ionian/Aeolian only when ties occur
            const double mode_prior = (mp.mode == ScaleMode::Ionian || mp.mode == ScaleMode::Aeolian) ? 0.045 : 0.0;

            const double score = 0.85 * corr + 0.70 * diatonic_fit + 0.35 * bass_tonic + 0.45 * root_share + cadence_bonus + mode_prior;
            if (score > best_score) {
                second_score      = best_score;
                best_score        = score;
                best_key.tonic_pc = tonic;
                best_key.mode     = mp.mode;
            } else if (score > second_score) {
                second_score = score;
            }
        }
    }

    best_key.confidence = static_cast<float>(std::clamp(0.5 + (best_score - second_score) * 2.5, 0.0, 1.0));
    res.key             = best_key;
    res.analyzed        = true;
    return res;
}

const ChordEvent* find_chord_at(const std::vector<ChordEvent>& chords, double t_sec) {
    for (const auto& c : chords) {
        if (t_sec >= c.start_sec - 1e-4 && t_sec < c.end_sec + 1e-4) return &c;
    }
    return nullptr;
}

uint16_t chord_pitch_mask(const ChordEvent& chord, int transpose_semi) {
    if (chord.root_pc < 0) return 0;
    const int r = ((chord.root_pc + transpose_semi) % 12 + 12) % 12;
    uint16_t mask = 0;
    for (const auto& q : chord_quality_templates()) {
        if (chord.quality == q.quality) {
            for (int iv : q.intervals) mask |= static_cast<uint16_t>(1u << ((r + iv) % 12));
            break;
        }
    }
    if (mask == 0) {
        mask |= static_cast<uint16_t>(1u << r);
        mask |= static_cast<uint16_t>(1u << ((r + 4) % 12));
        mask |= static_cast<uint16_t>(1u << ((r + 7) % 12));
    }
    if (chord.bass_pc >= 0) {
        const int b = ((chord.bass_pc + transpose_semi) % 12 + 12) % 12;
        mask |= static_cast<uint16_t>(1u << b);
    }
    return mask;
}

const GuitarTuningSpec& guitar_tuning_spec(GuitarTuning tuning) {
    static const std::array<GuitarTuningSpec, kNumGuitarTunings> kSpecs = {{
        {GuitarTuning::Standard,     "Standard", "Standard  (E A D G B e)",         "E A D G B e",       {40, 45, 50, 55, 59, 64}, {"E","A","D","G","B","e"},       0},
        {GuitarTuning::HalfStepDown, "Eb Std",   "Eb Standard  (Eb Ab Db Gb Bb eb)", "Eb Ab Db Gb Bb eb", {39, 44, 49, 54, 58, 63}, {"Eb","Ab","Db","Gb","Bb","eb"}, +1},
        {GuitarTuning::FullStepDown, "D Std",    "D Standard  (D G C F A d)",       "D G C F A d",       {38, 43, 48, 53, 57, 62}, {"D","G","C","F","A","d"},       +2},
        {GuitarTuning::DropD,        "Drop D",   "Drop D  (D A D G B e)",           "D A D G B e",       {38, 45, 50, 55, 59, 64}, {"D","A","D","G","B","e"},       0},
        {GuitarTuning::DropC,        "Drop C",   "Drop C  (C G C F A d)",           "C G C F A d",       {36, 43, 48, 53, 57, 62}, {"C","G","C","F","A","d"},       0},
        {GuitarTuning::DADGAD,       "DADGAD",   "DADGAD  (D A D G A d)",           "D A D G A d",       {38, 45, 50, 55, 57, 62}, {"D","A","D","G","A","d"},       0},
        {GuitarTuning::OpenD,        "Open D",   "Open D  (D A D F# A d)",          "D A D F# A d",      {38, 45, 50, 54, 57, 62}, {"D","A","D","F#","A","d"},      0},
        {GuitarTuning::OpenG,        "Open G",   "Open G  (D G D G B d)",           "D G D G B d",       {38, 43, 50, 55, 59, 62}, {"D","G","D","G","B","d"},       0},
        {GuitarTuning::OpenE,        "Open E",   "Open E  (E B E G# B e)",          "E B E G# B e",      {40, 47, 52, 56, 59, 64}, {"E","B","E","G#","B","e"},      0},
        {GuitarTuning::OpenA,        "Open A",   "Open A  (E A E A C# e)",          "E A E A C# e",      {40, 45, 52, 57, 61, 64}, {"E","A","E","A","C#","e"},      0},
        {GuitarTuning::OpenC,        "Open C",   "Open C  (C G C G C e)",           "C G C G C e",       {36, 43, 48, 55, 60, 64}, {"C","G","C","G","C","e"},       0},
    }};
    const int idx = std::clamp(static_cast<int>(tuning), 0, kNumGuitarTunings - 1);
    return kSpecs[static_cast<size_t>(idx)];
}

namespace {

std::optional<std::array<int, 6>> standard_tuning_voicing(int r, int b, const std::string& q) {
    // Common open-chord lookup table (including classic open slash chords) for instant ergonomic shapes
    if (b != r) {
        if (q == ""  && r == 7 && b == 11) return std::array<int, 6>{-1, 2, 0, 0, 0, 3}; // G/B
        if (q == ""  && r == 2 && b == 6)  return std::array<int, 6>{2, 0, 0, 2, 3, 2};  // D/F#
        if (q == ""  && r == 0 && b == 7)  return std::array<int, 6>{3, 3, 2, 0, 1, 0};  // C/G
        if (q == ""  && r == 0 && b == 4)  return std::array<int, 6>{0, 3, 2, 0, 1, 0};  // C/E
        if (q == "m" && r == 9 && b == 7)  return std::array<int, 6>{3, 0, 2, 2, 1, 0};  // Am/G
        return std::nullopt;
    }
    if (q == "") {
        if (r == 0) return std::array<int, 6>{-1, 3, 2, 0, 1, 0}; // C
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 2}; // D
        if (r == 4) return std::array<int, 6>{0, 2, 2, 1, 0, 0}; // E
        if (r == 5) return std::array<int, 6>{1, 3, 3, 2, 1, 1}; // F
        if (r == 7) return std::array<int, 6>{3, 2, 0, 0, 0, 3}; // G
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 2, 0}; // A
    } else if (q == "m") {
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 1}; // Dm
        if (r == 4) return std::array<int, 6>{0, 2, 2, 0, 0, 0}; // Em
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 1, 0}; // Am
        if (r == 11) return std::array<int, 6>{-1, 2, 4, 4, 3, 2}; // Bm
    } else if (q == "7") {
        if (r == 0) return std::array<int, 6>{-1, 3, 2, 3, 1, 0}; // C7
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 1, 2}; // D7
        if (r == 4) return std::array<int, 6>{0, 2, 0, 1, 0, 0}; // E7
        if (r == 7) return std::array<int, 6>{3, 2, 0, 0, 0, 1}; // G7
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 0, 2, 0}; // A7
        if (r == 11) return std::array<int, 6>{-1, 2, 1, 2, 0, 2}; // B7
    } else if (q == "m7") {
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 1, 1}; // Dm7
        if (r == 4) return std::array<int, 6>{0, 2, 0, 0, 0, 0}; // Em7
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 0, 1, 0}; // Am7
        if (r == 11) return std::array<int, 6>{-1, 2, 0, 2, 0, 2}; // Bm7
    } else if (q == "maj7") {
        if (r == 0) return std::array<int, 6>{-1, 3, 2, 0, 0, 0}; // Cmaj7
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 2, 2}; // Dmaj7
        if (r == 4) return std::array<int, 6>{0, 2, 1, 1, 0, 0}; // Emaj7
        if (r == 5) return std::array<int, 6>{-1, -1, 3, 2, 1, 0}; // Fmaj7
        if (r == 7) return std::array<int, 6>{3, 2, 0, 0, 0, 2}; // Gmaj7
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 1, 2, 0}; // Amaj7
    } else if (q == "sus2") {
        if (r == 0) return std::array<int, 6>{-1, 3, 0, 0, 1, 3}; // Csus2
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 0}; // Dsus2
        if (r == 7) return std::array<int, 6>{3, 0, 0, 0, 3, 3}; // Gsus2
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 0, 0}; // Asus2
    } else if (q == "sus4") {
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 3}; // Dsus4
        if (r == 4) return std::array<int, 6>{0, 2, 2, 2, 0, 0}; // Esus4
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 3, 0}; // Asus4
    } else if (q == "5") {
        if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, -1}; // D5
        if (r == 4) return std::array<int, 6>{0, 2, 2, -1, -1, -1}; // E5
        if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, -1, -1}; // A5
    }

    // Standard movable E-shape (6th-string root) & A-shape (5th-string root) barre shapes (always fret 1..6)
    int ef = (r - 4 + 12) % 12;
    if (ef == 0) ef = 12;
    int af = (r - 9 + 12) % 12;
    if (af == 0) af = 12;
    const bool prefer_e = (ef <= af);
    if (q == "") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef + 2, ef + 1, ef, ef}
                        : std::array<int, 6>{-1, af, af + 2, af + 2, af + 2, af};
    }
    if (q == "m") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef + 2, ef, ef, ef}
                        : std::array<int, 6>{-1, af, af + 2, af + 2, af + 1, af};
    }
    if (q == "7") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef, ef + 1, ef, ef}
                        : std::array<int, 6>{-1, af, af + 2, af, af + 2, af};
    }
    if (q == "m7") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef, ef, ef, ef}
                        : std::array<int, 6>{-1, af, af + 2, af, af + 1, af};
    }
    if (q == "maj7") {
        return prefer_e ? std::array<int, 6>{ef, -1, ef + 1, ef + 1, ef, -1}
                        : std::array<int, 6>{-1, af, af + 2, af + 1, af + 2, af};
    }
    if (q == "sus4") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef + 2, ef + 2, ef, ef}
                        : std::array<int, 6>{-1, af, af + 2, af + 2, af + 3, af};
    }
    if (q == "sus2") {
        return std::array<int, 6>{-1, af, af + 2, af + 2, af, af};
    }
    if (q == "5") {
        return prefer_e ? std::array<int, 6>{ef, ef + 2, ef + 2, -1, -1, -1}
                        : std::array<int, 6>{-1, af, af + 2, af + 2, -1, -1};
    }
    if (q == "dim") {
        return std::array<int, 6>{-1, af, af + 1, af + 2, af + 1, -1};
    }
    if (q == "aug") {
        return prefer_e ? std::array<int, 6>{ef, -1, ef + 2, ef + 1, ef + 1, -1}
                        : std::array<int, 6>{-1, af, af + 3, af + 2, af + 2, -1};
    }
    return std::nullopt;
}

std::optional<std::array<int, 6>> drop_d_voicing(int r, int b, const std::string& q) {
    if (b != r) return std::nullopt;
    // Open Drop-D signature shapes (D A D G B e)
    if (r == 2) {
        if (q == "")     return std::array<int, 6>{0, 0, 0, 2, 3, 2};
        if (q == "m")    return std::array<int, 6>{0, 0, 0, 2, 3, 1};
        if (q == "7")    return std::array<int, 6>{0, 0, 0, 2, 1, 2};
        if (q == "m7")   return std::array<int, 6>{0, 0, 0, 2, 1, 1};
        if (q == "maj7") return std::array<int, 6>{0, 0, 0, 2, 2, 2};
        if (q == "sus2") return std::array<int, 6>{0, 0, 0, 2, 3, 0};
        if (q == "sus4") return std::array<int, 6>{0, 0, 0, 2, 3, 3};
        if (q == "5")    return std::array<int, 6>{0, 0, 0, 2, 3, -1};
    }
    if (r == 4) {
        if (q == "")     return std::array<int, 6>{2, 2, 2, 1, 0, 0};
        if (q == "m")    return std::array<int, 6>{2, 2, 2, 0, 0, 0};
        if (q == "7")    return std::array<int, 6>{2, 2, 0, 1, 0, 0};
        if (q == "m7")   return std::array<int, 6>{2, 2, 0, 0, 0, 0};
        if (q == "5")    return std::array<int, 6>{2, 2, 2, -1, -1, -1};
    }
    if (r == 7 && q == "") return std::array<int, 6>{5, 5, 0, 0, 0, 3}; // Classic Drop-D G
    if (r == 5 && q == "") return std::array<int, 6>{3, 3, 3, 2, 1, 1}; // Classic Drop-D F

    // Signature 1-finger Drop-D power chords on strings 6-5-4
    if (q == "5") {
        const int pf = (r - 2 + 12) % 12;
        if (pf <= 9) return std::array<int, 6>{pf, pf, pf, -1, -1, -1};
    }
    // Strings 5..1 are identical to Standard tuning: reuse any Standard shape that mutes string 6!
    if (auto std_v = standard_tuning_voicing(r, b, q); std_v.has_value() && (*std_v)[0] < 0) {
        return std_v;
    }
    // Movable Drop-D 6th-string barres (F..G#) vs A-shape (Bb..C#)
    const int df = (r - 2 + 12) % 12;
    int af = (r - 9 + 12) % 12;
    if (af == 0) af = 12;
    if (q == "") {
        if (df >= 3 && df <= 6) return std::array<int, 6>{df, df, df, df - 1, df - 2, df - 2};
        return std::array<int, 6>{-1, af, af + 2, af + 2, af + 2, af};
    }
    if (q == "m") {
        if (df >= 3 && df <= 6) return std::array<int, 6>{df, df, df, df - 2, df - 2, df - 2};
        return std::array<int, 6>{-1, af, af + 2, af + 2, af + 1, af};
    }
    return std::nullopt;
}

std::optional<std::array<int, 6>> open_d_voicing(int r, int b, const std::string& q) {
    if (b != r) return std::nullopt;
    // Open D: D(2) A(9) D(2) F#(6) A(9) D(2)
    if (r == 2) {
        if (q == "")     return std::array<int, 6>{0, 0, 0, 0, 0, 0};  // All open D!
        if (q == "m")    return std::array<int, 6>{0, 0, 0, -1, 0, 3}; // Open Dm
        if (q == "7")    return std::array<int, 6>{0, 0, 0, 0, 3, 0};  // Open D7
        if (q == "maj7") return std::array<int, 6>{0, 0, 0, 0, 4, 0};  // Open Dmaj7
        if (q == "sus4") return std::array<int, 6>{0, 0, 0, 1, 0, 0};  // Open Dsus4
        if (q == "5")    return std::array<int, 6>{0, 0, 0, 3, 0, 0};  // Open D5
    }
    if (r == 11 && q == "m")  return std::array<int, 6>{-1, 2, 0, 0, 2, 0}; // Open Bm (2 fingers)
    if (r == 11 && q == "m7") return std::array<int, 6>{-1, 2, 0, 0, 0, 0}; // Open Bm7 (1 finger)
    if (r == 4  && q == "m")  return std::array<int, 6>{2, 2, 2, 1, 2, 2};  // Em
    if (r == 4  && q == "m7") return std::array<int, 6>{2, 2, 0, 1, 2, 0};  // Open Em7
    if (r == 6  && q == "m")  return std::array<int, 6>{4, 0, 4, 0, 4, 4};  // Open F#m
    if (r == 9  && q == "")   return std::array<int, 6>{-1, 0, 2, 3, 4, 2}; // Open A
    if (r == 9  && q == "7")  return std::array<int, 6>{-1, 0, 2, 1, 4, 2}; // Open A7

    const int rf = (r - 2 + 12) % 12;
    if (q == "") {
        return std::array<int, 6>{rf, rf, rf, rf, rf, rf}; // Iconic 1-finger full barre!
    }
    if (q == "m" && rf >= 1) {
        return std::array<int, 6>{rf, rf, rf, rf - 1, rf, rf};
    }
    if (q == "7" && rf >= 1 && rf <= 8) {
        return std::array<int, 6>{rf, rf, rf, rf, rf + 3, rf};
    }
    if (q == "sus4" && rf >= 1) {
        return std::array<int, 6>{rf, rf, rf, rf + 1, rf, rf};
    }
    if (q == "5") {
        return std::array<int, 6>{rf, rf, rf, -1, rf, rf};
    }
    return std::nullopt;
}

std::optional<std::array<int, 6>> open_g_voicing(int r, int b, const std::string& q) {
    if (b != r) return std::nullopt;
    // Open G: D(2) G(7) D(2) G(7) B(11) D(2)
    if (r == 7) {
        if (q == "")     return std::array<int, 6>{0, 0, 0, 0, 0, 0}; // All open G!
        if (q == "m")    return std::array<int, 6>{0, 0, 0, 3, 3, 0}; // Open Gm
        if (q == "7")    return std::array<int, 6>{0, 0, 0, 0, 0, 3}; // 1-finger Open G7
        if (q == "maj7") return std::array<int, 6>{0, 0, 0, 0, 0, 4}; // 1-finger Open Gmaj7
        if (q == "sus4") return std::array<int, 6>{0, 0, 0, 0, 1, 0}; // 1-finger Open Gsus4
        if (q == "5")    return std::array<int, 6>{0, 0, 0, 0, 3, 0}; // Open G5
    }
    if (r == 4 && q == "m")  return std::array<int, 6>{2, 0, 2, 0, 0, 2};  // Open Em
    if (r == 4 && q == "m7") return std::array<int, 6>{2, 0, 0, 0, 0, 2};  // Open Em7
    if (r == 9 && q == "m")  return std::array<int, 6>{-1, 2, 2, 2, 1, 2}; // Am
    if (r == 9 && q == "m7") return std::array<int, 6>{-1, 2, 2, 0, 1, 2}; // Open Am7
    if (r == 2 && q == "")   return std::array<int, 6>{0, 2, 4, 2, 3, 0};  // Open D
    if (r == 2 && q == "m")  return std::array<int, 6>{0, 2, 3, 2, 3, 0};  // Open Dm

    const int rf = (r - 7 + 12) % 12;
    if (q == "") {
        return std::array<int, 6>{-1, rf, rf, rf, rf, rf}; // Iconic 1-finger 5-string Open G barre!
    }
    if (q == "m" && rf >= 1) {
        return std::array<int, 6>{-1, rf, rf, rf, rf - 1, rf};
    }
    if (q == "7" && rf >= 1 && rf <= 8) {
        return std::array<int, 6>{-1, rf, rf, rf, rf, rf + 3};
    }
    if (q == "sus4" && rf >= 1) {
        return std::array<int, 6>{-1, rf, rf, rf, rf + 1, rf};
    }
    if (q == "5") {
        return std::array<int, 6>{-1, rf, rf, rf, -1, rf};
    }
    return std::nullopt;
}

std::optional<std::array<int, 6>> dadgad_voicing(int r, int b, const std::string& q) {
    if (b != r) return std::nullopt;
    // DADGAD: D(2) A(9) D(2) G(7) A(9) D(2)
    if (r == 2) {
        if (q == "sus4") return std::array<int, 6>{0, 0, 0, 0, 0, 0}; // All open Dsus4!
        if (q == "")     return std::array<int, 6>{0, 0, 4, 2, 0, 0}; // Open D
        if (q == "m")    return std::array<int, 6>{0, 0, 3, 2, 0, 0}; // Open Dm
        if (q == "5")    return std::array<int, 6>{0, 0, 0, 2, 0, 0}; // 1-finger D5
        if (q == "7")    return std::array<int, 6>{0, 0, 4, 2, 3, 0}; // Open D7
        if (q == "m7")   return std::array<int, 6>{0, 0, 3, 2, 3, 0}; // Open Dm7
    }
    if (r == 4  && q == "m")  return std::array<int, 6>{2, 2, 2, 0, 2, 2};  // Open Em
    if (r == 4  && q == "m7") return std::array<int, 6>{2, 2, 0, 0, 2, 0};  // Open Em7
    if (r == 7  && q == "")   return std::array<int, 6>{5, 5, 0, 0, 2, 0};  // Open G
    if (r == 9  && q == "")   return std::array<int, 6>{-1, 0, 2, 2, 4, 2}; // Open A
    if (r == 9  && q == "7")  return std::array<int, 6>{-1, 0, 2, 0, 4, 2}; // Open A7
    if (r == 9  && q == "m")  return std::array<int, 6>{-1, 0, 2, 2, 3, 2}; // Open Am
    if (r == 9  && q == "m7") return std::array<int, 6>{-1, 0, 2, 0, 3, 2}; // Open Am7
    if (r == 11 && q == "m")  return std::array<int, 6>{-1, 2, 4, 4, 2, 0}; // Open Bm
    if (r == 11 && q == "m7") return std::array<int, 6>{-1, 2, 4, 2, 2, 0}; // Open Bm7
    if (r == 0  && q == "")   return std::array<int, 6>{-1, 3, 2, 0, 3, 2}; // Open C
    if (q == "5") {
        const int pf = (r - 2 + 12) % 12;
        if (pf <= 9) return std::array<int, 6>{pf, pf, pf, -1, pf, pf};
    }
    return std::nullopt;
}

std::optional<std::array<int, 6>> open_c_voicing(int r, int b, const std::string& q) {
    if (b != r) return std::nullopt;
    // Open C: C(0) G(7) C(0) G(7) C(0) E(4)
    if (r == 0) {
        if (q == "")     return std::array<int, 6>{0, 0, 0, 0, 0, 0};  // All open C!
        if (q == "m")    return std::array<int, 6>{0, 0, 0, 0, 3, -1}; // Open Cm (1 finger)
        if (q == "7")    return std::array<int, 6>{0, 0, 0, 3, 0, 0};  // 1-finger Open C7
        if (q == "maj7") return std::array<int, 6>{0, 0, 0, 4, 0, 0};  // 1-finger Open Cmaj7
        if (q == "sus4") return std::array<int, 6>{0, 0, 0, 0, 0, 1};  // 1-finger Open Csus4
        if (q == "5")    return std::array<int, 6>{0, 0, 0, 0, 0, -1}; // Open C5
    }
    if (r == 9 && q == "m")  return std::array<int, 6>{-1, 2, 4, 2, 0, 0};  // Open Am
    if (r == 9 && q == "m7") return std::array<int, 6>{-1, 2, 4, 0, 0, 0};  // Open Am7
    if (r == 4 && q == "m")  return std::array<int, 6>{4, 4, 4, 0, 4, 0};   // Open Em
    if (r == 7 && q == "")   return std::array<int, 6>{-1, 0, 2, 4, 2, -1}; // Open G

    const int rf = ((r % 12) + 12) % 12;
    if (q == "") {
        return std::array<int, 6>{rf, rf, rf, rf, rf, rf}; // Iconic 1-finger Open C barre!
    }
    if (q == "m" && rf >= 1) {
        return std::array<int, 6>{rf, rf, rf, rf, rf, rf - 1};
    }
    if (q == "7" && rf >= 1 && rf <= 8) {
        return std::array<int, 6>{rf, rf, rf, rf + 3, rf, rf};
    }
    if (q == "sus4" && rf >= 1) {
        return std::array<int, 6>{rf, rf, rf, rf, rf, rf + 1};
    }
    if (q == "5") {
        return std::array<int, 6>{rf, rf, rf, rf, rf, -1};
    }
    return std::nullopt;
}

bool is_open_chord_tuning(GuitarTuning t) {
    return t == GuitarTuning::OpenD || t == GuitarTuning::OpenG ||
           t == GuitarTuning::OpenE || t == GuitarTuning::OpenA ||
           t == GuitarTuning::OpenC;
}

} // namespace

std::array<int, 6> guitar_voicing_for_chord(
    const ChordEvent& chord,
    int               transpose_semi,
    GuitarTuning      tuning) {
    std::array<int, 6> frets = {-1, -1, -1, -1, -1, -1};
    if (chord.root_pc < 0) return frets;

    const auto& spec    = guitar_tuning_spec(tuning);
    const int root      = ((chord.root_pc + transpose_semi) % 12 + 12) % 12;
    const int bass      = (chord.bass_pc >= 0) ? (((chord.bass_pc + transpose_semi) % 12 + 12) % 12) : root;
    const uint16_t mask = chord_pitch_mask(chord, transpose_semi);

    // 1. Curated authentic voicings per tuning family
    std::optional<std::array<int, 6>> curated;
    switch (tuning) {
        case GuitarTuning::Standard:
            curated = standard_tuning_voicing(root, bass, chord.quality);
            break;
        case GuitarTuning::HalfStepDown:
            curated = standard_tuning_voicing((root + 1) % 12, (bass + 1) % 12, chord.quality);
            break;
        case GuitarTuning::FullStepDown:
            curated = standard_tuning_voicing((root + 2) % 12, (bass + 2) % 12, chord.quality);
            break;
        case GuitarTuning::DropD:
            curated = drop_d_voicing(root, bass, chord.quality);
            break;
        case GuitarTuning::DropC:
            curated = drop_d_voicing((root + 2) % 12, (bass + 2) % 12, chord.quality);
            break;
        case GuitarTuning::DADGAD:
            curated = dadgad_voicing(root, bass, chord.quality);
            break;
        case GuitarTuning::OpenD:
            curated = open_d_voicing(root, bass, chord.quality);
            break;
        case GuitarTuning::OpenE:
            curated = open_d_voicing((root + 10) % 12, (bass + 10) % 12, chord.quality);
            break;
        case GuitarTuning::OpenG:
            curated = open_g_voicing(root, bass, chord.quality);
            break;
        case GuitarTuning::OpenA:
            curated = open_g_voicing((root + 10) % 12, (bass + 10) % 12, chord.quality);
            break;
        case GuitarTuning::OpenC:
            curated = open_c_voicing(root, bass, chord.quality);
            break;
    }
    if (curated.has_value()) return *curated;

    // 2. Exact ergonomic 6-string voicing solver (handles any slash chord, 7th, dim, aug in ANY tuning!)
    int best_score = -100000;
    for (int base_fret = 0; base_fret <= 9; ++base_fret) {
        const int f_lo = (base_fret == 0) ? 0 : base_fret;
        const int f_hi = (base_fret == 0) ? 3 : (base_fret + 3);

        std::array<std::array<int, 3>, 6> opts{};
        std::array<int, 6> n_opts{};
        for (int s = 0; s < 6; ++s) {
            int cnt = 0;
            for (int f = f_lo; f <= f_hi && cnt < 2; ++f) {
                const int pc = (spec.open_midi[static_cast<size_t>(s)] + f) % 12;
                if (mask & (1u << pc)) {
                    opts[static_cast<size_t>(s)][static_cast<size_t>(cnt++)] = f;
                }
            }
            opts[static_cast<size_t>(s)][static_cast<size_t>(cnt++)] = -1;
            n_opts[static_cast<size_t>(s)] = cnt;
        }

        std::array<int, 6> cand{};
        auto eval_cand = [&]() {
            int first_s = -1, last_s = -1;
            int n_played = 0, n_open = 0, n_inner_mute = 0;
            int min_pos = 99, max_pos = 0;
            uint16_t covered = 0;
            for (int s = 0; s < 6; ++s) {
                const int f = cand[static_cast<size_t>(s)];
                if (f >= 0) {
                    if (first_s < 0) first_s = s;
                    last_s = s;
                    ++n_played;
                    if (f == 0) ++n_open;
                    else { min_pos = std::min(min_pos, f); max_pos = std::max(max_pos, f); }
                    covered |= static_cast<uint16_t>(1u << ((spec.open_midi[static_cast<size_t>(s)] + f) % 12));
                }
            }
            if (n_played < 3 || first_s < 0 || first_s > 2) return;
            const int low_pc = (spec.open_midi[static_cast<size_t>(first_s)] + cand[static_cast<size_t>(first_s)]) % 12;
            if (low_pc != bass) return;
            if (!(covered & (1u << root))) return;

            for (int s = first_s; s <= last_s; ++s) {
                if (cand[static_cast<size_t>(s)] < 0) ++n_inner_mute;
            }
            int n_fretted = 0, n_at_min = 0;
            for (int s = 0; s < 6; ++s) {
                if (cand[static_cast<size_t>(s)] > 0) {
                    ++n_fretted;
                    if (cand[static_cast<size_t>(s)] == min_pos) ++n_at_min;
                }
            }
            const int fingers = (n_open == 0 && n_at_min >= 2) ? (1 + (n_fretted - n_at_min)) : n_fretted;
            if (fingers > 4) return;

            int distinct = 0;
            for (int pc = 0; pc < 12; ++pc) {
                if ((mask & (1u << pc)) && (covered & (1u << pc))) ++distinct;
            }
            int score = distinct * 32 + n_played * 4 + n_open * 5 - n_inner_mute * 14 - base_fret * 2;
            if ((covered & mask) == mask) score += 16;
            if (min_pos < 99 && max_pos == min_pos && n_open == 0) score += 6;
            if (score > best_score) {
                best_score = score;
                frets      = cand;
            }
        };

        for (int i0 = 0; i0 < n_opts[0]; ++i0) {
            cand[0] = opts[0][static_cast<size_t>(i0)];
            for (int i1 = 0; i1 < n_opts[1]; ++i1) {
                cand[1] = opts[1][static_cast<size_t>(i1)];
                for (int i2 = 0; i2 < n_opts[2]; ++i2) {
                    cand[2] = opts[2][static_cast<size_t>(i2)];
                    for (int i3 = 0; i3 < n_opts[3]; ++i3) {
                        cand[3] = opts[3][static_cast<size_t>(i3)];
                        for (int i4 = 0; i4 < n_opts[4]; ++i4) {
                            cand[4] = opts[4][static_cast<size_t>(i4)];
                            for (int i5 = 0; i5 < n_opts[5]; ++i5) {
                                cand[5] = opts[5][static_cast<size_t>(i5)];
                                eval_cand();
                            }
                        }
                    }
                }
            }
        }
    }
    return frets;
}

GuitarCapoSuggestion suggest_guitar_capo(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi,
    int                     max_capo_fret,
    GuitarTuning            tuning) {
    GuitarCapoSuggestion res;
    if (!harmony.analyzed || harmony.chords.empty()) return res;

    const auto& spec  = guitar_tuning_spec(tuning);
    const int max_c   = std::clamp(max_capo_fret, 0, 11);
    const bool open_t = is_open_chord_tuning(tuning);

    // Evaluate playability of a single voicing (0..1) and whether it counts as an easy open chord
    auto eval_voicing = [&](const std::array<int, 6>& frets, int played_root, const std::string& q, bool& is_open_easy) -> double {
        int n_open = 0, n_played = 0, min_pos = 99, max_pos = 0;
        for (int f : frets) {
            if (f < 0) continue;
            ++n_played;
            if (f == 0) {
                ++n_open;
            } else {
                min_pos = std::min(min_pos, f);
                max_pos = std::max(max_pos, f);
            }
        }
        if (n_played == 0) {
            is_open_easy = false;
            return 0.0;
        }
        if (n_open == n_played) {
            is_open_easy = true;
            return 1.00;
        }

        if (tuning == GuitarTuning::Standard || tuning == GuitarTuning::HalfStepDown || tuning == GuitarTuning::FullStepDown) {
            const int sr = ((played_root + spec.shape_offset) % 12 + 12) % 12;
            const bool is_classic_open =
                (n_open >= 1 && max_pos <= 3) &&
                ((q == ""     && (sr == 0 || sr == 2 || sr == 4 || sr == 7 || sr == 9)) ||
                 (q == "m"    && (sr == 2 || sr == 4 || sr == 9)) ||
                 (q == "7"    && (sr == 0 || sr == 2 || sr == 4 || sr == 7 || sr == 9 || sr == 11)) ||
                 (q == "m7"   && (sr == 2 || sr == 4 || sr == 9 || sr == 11)) ||
                 (q == "maj7" && (sr == 0 || sr == 2 || sr == 4 || sr == 5 || sr == 7 || sr == 9)) ||
                 ((q == "sus2" || q == "sus4" || q == "5") && n_open >= 1 && max_pos <= 3));
            if (is_classic_open) {
                is_open_easy = true;
                return 1.00;
            }
        }

        if (n_open >= 1 && max_pos <= (open_t || tuning == GuitarTuning::DADGAD ? 4 : 3)) {
            is_open_easy = true;
            return (n_open >= 2 && max_pos <= 3) ? 0.96 : 0.84;
        }
        is_open_easy = false;
        if (open_t && min_pos < 99 && max_pos == min_pos && min_pos <= 7) {
            return 0.68 - 0.015 * static_cast<double>(min_pos);
        }
        if (min_pos <= 2 && max_pos <= 4) {
            return 0.45;
        }
        return std::max(0.05, 0.22 - 0.02 * static_cast<double>(std::min(min_pos, 10)));
    };

    // Check if played key tonic/mode matches the selected tuning's home open guitar keys
    auto is_open_guitar_key = [&](int tonic_pc, ScaleMode mode) -> bool {
        const int t = ((tonic_pc + spec.shape_offset) % 12 + 12) % 12;
        const bool minor_like = (mode == ScaleMode::Aeolian || mode == ScaleMode::Dorian ||
                                 mode == ScaleMode::Phrygian || mode == ScaleMode::HarmonicMinor);
        switch (tuning) {
            case GuitarTuning::Standard:
            case GuitarTuning::HalfStepDown:
            case GuitarTuning::FullStepDown:
                return minor_like ? (t == 4 || t == 9 || t == 2 || t == 11 || t == 6)
                                  : (t == 7 || t == 0 || t == 2 || t == 9 || t == 4);
            case GuitarTuning::DropD:
            case GuitarTuning::DADGAD:
                return minor_like ? (t == 2 || t == 4 || t == 11 || t == 9) : (t == 2 || t == 7 || t == 9);
            case GuitarTuning::DropC:
                return minor_like ? (t == 0 || t == 2 || t == 9 || t == 7) : (t == 0 || t == 5 || t == 7);
            case GuitarTuning::OpenD:
                return minor_like ? (t == 11 || t == 4) : (t == 2);
            case GuitarTuning::OpenE:
                return minor_like ? (t == 1 || t == 6) : (t == 4);
            case GuitarTuning::OpenG:
                return minor_like ? (t == 4 || t == 9) : (t == 7);
            case GuitarTuning::OpenA:
                return minor_like ? (t == 6 || t == 11) : (t == 9);
            case GuitarTuning::OpenC:
                return minor_like ? (t == 9 || t == 4) : (t == 0);
        }
        return false;
    };

    struct CandEval {
        int    capo     = 0;
        double score    = 0.0;
        int    open_pct = 0;
    };

    std::vector<CandEval> evals;
    evals.reserve(static_cast<size_t>(max_c + 1));

    for (int capo = 0; capo <= max_c; ++capo) {
        const int eff_tr = transpose_semi - capo;
        double sum_w     = 0.0;
        double sum_score = 0.0;
        double sum_open  = 0.0;

        for (const auto& ch : harmony.chords) {
            if (ch.root_pc < 0) continue;
            const double w     = std::max(0.15, ch.end_sec - ch.start_sec);
            const int pr       = ((ch.root_pc + eff_tr) % 12 + 12) % 12;
            const auto frets   = guitar_voicing_for_chord(ch, eff_tr, tuning);
            bool open_easy     = false;
            const double sc    = eval_voicing(frets, pr, ch.quality, open_easy);
            sum_w     += w;
            sum_score += w * sc;
            if (open_easy) sum_open += w;
        }
        if (sum_w <= 1e-6) return res;

        double avg_sc = sum_score / sum_w;
        if (is_open_guitar_key(harmony.key.tonic_pc + eff_tr, harmony.key.mode)) {
            avg_sc += 0.07;
        }
        // Practical neck ergonomics: slight preference for lower frets (capo 1..5), stronger penalty above 5
        const double capo_pen = (capo <= 5)
                                    ? (0.018 * static_cast<double>(capo))
                                    : (0.090 + 0.045 * static_cast<double>(capo - 5));
        avg_sc -= capo_pen;

        const int pct = static_cast<int>(std::lround(100.0 * sum_open / sum_w));
        evals.push_back({capo, avg_sc, pct});
    }

    const auto& eval0 = evals[0];
    res.open_pct_at_0 = eval0.open_pct;

    const CandEval* best_c = &eval0;
    for (size_t i = 1; i < evals.size(); ++i) {
        if (evals[i].score > best_c->score) {
            best_c = &evals[i];
        }
    }

    // Recommend capo only when it meaningfully improves playability over open tuning (Capo 0)
    if (best_c->capo > 0 && best_c->score > eval0.score + 0.12 && best_c->open_pct >= eval0.open_pct + 15) {
        res.capo_fret        = best_c->capo;
        res.open_pct_at_capo = best_c->open_pct;
        res.played_key_label = harmony.key.label(transpose_semi - best_c->capo + spec.shape_offset);
        res.recommended      = true;
    } else {
        res.capo_fret        = 0;
        res.open_pct_at_capo = eval0.open_pct;
        res.played_key_label = harmony.key.label(transpose_semi + spec.shape_offset);
        res.recommended      = false;
    }
    return res;
}

void export_chord_chart(
    const std::filesystem::path& path,
    const HarmonicAnalysis&      harmony,
    const BeatGrid&              beat_grid,
    const std::string&           song_title,
    int                          transpose_semi,
    bool                         chordpro_fmt,
    int                          capo_fret,
    GuitarTuning                 tuning) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path);
    if (!ofs) return;

    const auto& spec = guitar_tuning_spec(tuning);
    const int capo   = std::clamp(capo_fret, 0, 11);
    const int eff_tr = transpose_semi - capo + spec.shape_offset;

    if (chordpro_fmt) {
        ofs << "{title: " << song_title << "}\n";
        ofs << "{key: " << harmony.key.label(transpose_semi) << "}\n";
        if (tuning != GuitarTuning::Standard) {
            ofs << "{comment: Guitar Tuning: " << spec.short_name << " (" << spec.notes_label << ")}\n";
        }
        if (capo > 0) ofs << "{capo: " << capo << "}\n";
        ofs << "{tempo: " << std::fixed << std::setprecision(1) << beat_grid.median_bpm << "}\n";
        ofs << "{time: " << beat_grid.beats_per_bar << "/" << beat_grid.beat_unit << "}\n\n";
    } else {
        ofs << "# " << song_title << "\n\n";
        ofs << "- **Key & Mode:** " << harmony.key.label(transpose_semi)
            << " (tuning " << std::showpos << std::fixed << std::setprecision(1) << harmony.key.tuning_cents << std::noshowpos << " cents)\n";
        if (tuning != GuitarTuning::Standard) {
            ofs << "- **Guitar Tuning:** " << spec.short_name << " (" << spec.notes_label << ")\n";
        }
        if (capo > 0) {
            ofs << "- **Guitar Capo:** Fret " << capo << " (played shapes in **"
                << harmony.key.label(eff_tr) << "**)\n";
        }
        ofs << "- **Tempo:** " << std::fixed << std::setprecision(1) << beat_grid.median_bpm
            << " BPM (" << beat_grid.beats_per_bar << "/" << beat_grid.beat_unit << ")\n\n";
    }

    // Group bars by SongSection (or emit flat 4-bar lines if no sections)
    auto emit_bars = [&](double t_start, double t_end) {
        int col = 0;
        for (size_t bi = 0; bi < beat_grid.downbeats_sec.size(); ++bi) {
            const double bt = beat_grid.downbeats_sec[bi];
            if (bt < t_start - 0.05 || bt >= t_end - 0.05) continue;
            const double bt_next = (bi + 1 < beat_grid.downbeats_sec.size()) ? beat_grid.downbeats_sec[bi + 1] : t_end;
            const auto* c1 = find_chord_at(harmony.chords, bt + 0.05);
            const auto* c2 = find_chord_at(harmony.chords, 0.5 * (bt + bt_next) + 0.05);
            const std::string l1 = c1 ? c1->label(eff_tr) : "N";
            const std::string l2 = (c2 && c2 != c1) ? c2->label(eff_tr) : "";

            if (chordpro_fmt) {
                ofs << "| [" << l1 << "]";
                if (!l2.empty()) ofs << " [" << l2 << "]";
                ofs << " ";
            } else {
                std::string cell = l2.empty() ? l1 : (l1 + " " + l2);
                ofs << "| " << std::left << std::setw(11) << cell << " ";
            }
            if (++col % 4 == 0) ofs << "|\n";
        }
        if (col % 4 != 0) ofs << "|\n";
        ofs << "\n";
    };

    if (harmony.sections.empty()) {
        emit_bars(0.0, 1e9);
    } else {
        for (const auto& sec : harmony.sections) {
            if (chordpro_fmt) ofs << "{comment: " << sec.label << "}\n";
            else              ofs << "## " << sec.label << "\n\n";
            emit_bars(sec.start_sec, sec.end_sec);
        }
    }
}

} // namespace stem
