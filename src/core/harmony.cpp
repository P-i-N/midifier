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

std::array<int, 6> guitar_voicing_for_chord(const ChordEvent& chord, int transpose_semi) {
    // Standard tuning open string MIDI pitches: E2(40), A2(45), D3(50), G3(55), B3(59), E4(64)
    static constexpr std::array<int, 6> kOpenMidi = {40, 45, 50, 55, 59, 64};
    std::array<int, 6> frets = {-1, -1, -1, -1, -1, -1};
    if (chord.root_pc < 0) return frets;

    const int root = ((chord.root_pc + transpose_semi) % 12 + 12) % 12;
    const int bass = (chord.bass_pc >= 0) ? (((chord.bass_pc + transpose_semi) % 12 + 12) % 12) : root;
    const uint16_t mask = chord_pitch_mask(chord, transpose_semi);

    // Common open-chord lookup table for instant ergonomic shapes (frets 0..4)
    auto try_open = [&](int r, const std::string& q) -> std::optional<std::array<int, 6>> {
        if (bass != root) return std::nullopt;
        if (q == "") {
            if (r == 0) return std::array<int, 6>{-1, 3, 2, 0, 1, 0}; // C
            if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 2}; // D
            if (r == 4) return std::array<int, 6>{0, 2, 2, 1, 0, 0}; // E
            if (r == 7) return std::array<int, 6>{3, 2, 0, 0, 0, 3}; // G
            if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 2, 0}; // A
        } else if (q == "m") {
            if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 3, 1}; // Dm
            if (r == 4) return std::array<int, 6>{0, 2, 2, 0, 0, 0}; // Em
            if (r == 9) return std::array<int, 6>{-1, 0, 2, 2, 1, 0}; // Am
        } else if (q == "7") {
            if (r == 0) return std::array<int, 6>{-1, 3, 2, 3, 1, 0}; // C7
            if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 1, 2}; // D7
            if (r == 4) return std::array<int, 6>{0, 2, 0, 1, 0, 0}; // E7
            if (r == 7) return std::array<int, 6>{3, 2, 0, 0, 0, 1}; // G7
            if (r == 9) return std::array<int, 6>{-1, 0, 2, 0, 2, 0}; // A7
        } else if (q == "m7") {
            if (r == 2) return std::array<int, 6>{-1, -1, 0, 2, 1, 1}; // Dm7
            if (r == 4) return std::array<int, 6>{0, 2, 0, 0, 0, 0}; // Em7
            if (r == 9) return std::array<int, 6>{-1, 0, 2, 0, 1, 0}; // Am7
        }
        return std::nullopt;
    };
    if (auto open = try_open(root, chord.quality)) return *open;

    // General ergonomic 4-fret window voicing search anchored on bass note on string 6, 5, or 4
    int best_score = -1000;
    for (int base_fret = 0; base_fret <= 9; ++base_fret) {
        std::array<int, 6> cand = {-1, -1, -1, -1, -1, -1};
        bool found_bass = false;
        uint16_t covered = 0;
        for (int s = 0; s < 6; ++s) {
            int chosen = -1;
            const int f_lo = (base_fret == 0) ? 0 : base_fret;
            const int f_hi = f_lo + 3;
            for (int f = f_lo; f <= f_hi; ++f) {
                const int pc = (kOpenMidi[static_cast<size_t>(s)] + f) % 12;
                if (!found_bass) {
                    if (pc == bass && s <= 2) { chosen = f; found_bass = true; break; }
                } else if (mask & (1u << pc)) {
                    chosen = f;
                    break;
                }
            }
            if (chosen >= 0) {
                cand[static_cast<size_t>(s)] = chosen;
                covered |= static_cast<uint16_t>(1u << ((kOpenMidi[static_cast<size_t>(s)] + chosen) % 12));
            }
        }
        if (!found_bass) continue;
        int score = 0;
        for (int pc = 0; pc < 12; ++pc) {
            if ((mask & (1u << pc)) && (covered & (1u << pc))) score += 20;
        }
        for (int f : cand) if (f >= 0) score += 3;
        score -= base_fret; // Prefer lower neck positions
        if (score > best_score) {
            best_score = score;
            frets      = cand;
        }
    }
    return frets;
}

void export_chord_chart(
    const std::filesystem::path& path,
    const HarmonicAnalysis&      harmony,
    const BeatGrid&              beat_grid,
    const std::string&           song_title,
    int                          transpose_semi,
    bool                         chordpro_fmt) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path);
    if (!ofs) return;

    if (chordpro_fmt) {
        ofs << "{title: " << song_title << "}\n";
        ofs << "{key: " << harmony.key.label(transpose_semi) << "}\n";
        ofs << "{tempo: " << std::fixed << std::setprecision(1) << beat_grid.median_bpm << "}\n";
        ofs << "{time: " << beat_grid.beats_per_bar << "/" << beat_grid.beat_unit << "}\n\n";
    } else {
        ofs << "# " << song_title << "\n\n";
        ofs << "- **Key & Mode:** " << harmony.key.label(transpose_semi)
            << " (tuning " << std::showpos << std::fixed << std::setprecision(1) << harmony.key.tuning_cents << std::noshowpos << " cents)\n";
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
            const std::string l1 = c1 ? c1->label(transpose_semi) : "N";
            const std::string l2 = (c2 && c2 != c1) ? c2->label(transpose_semi) : "";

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
