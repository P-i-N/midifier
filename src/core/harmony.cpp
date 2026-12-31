#include "core/harmony.hpp"
#include "core/audio_io.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace stem {

namespace {

struct ChordQualityTemplate {
    const char*        quality;
    std::vector<int>   intervals; // Semitones above root
    float              prior;     // Gentle complexity prior (triads slightly favored over dense extensions)
};

const std::vector<ChordQualityTemplate>& chord_quality_templates() {
    static const std::vector<ChordQualityTemplate> kQuals = {
        {"",     {0, 4, 7},      0.088f},
        {"m",    {0, 3, 7},      0.088f},
        {"7",    {0, 4, 7, 10},  0.054f},
        {"maj7", {0, 4, 7, 11},  0.032f},
        {"m7",   {0, 3, 7, 10},  0.046f},
        {"sus4", {0, 5, 7},      0.008f},
        {"sus2", {0, 2, 7},      0.004f},
        {"dim",  {0, 3, 6},      0.016f},
        {"dim7", {0, 3, 6, 9},   0.002f},
        {"m7b5", {0, 3, 6, 10},  0.006f},
        {"aug",  {0, 4, 8},      0.000f},
        {"6",    {0, 4, 7, 9},  -0.010f},
        {"m6",   {0, 3, 7, 9},  -0.010f},
        {"5",    {0, 7},        -0.048f},
    };
    return kQuals;
}

struct ChordState {
    int                    root_pc  = -1; // -1 = N
    std::string            quality;
    std::array<float, 12>  tmpl{};
    uint16_t               mask     = 0;
    float                  prior    = 0.0f;
    int                    n_tones  = 0;
    int                    third_pc = -1; // Major/minor 3rd pc (for 1st-inversion bass & triad confirmation)
    int                    ext_pc   = -1; // 7th/6th/sus extension pc requiring genuine acoustic support
    bool                   is_triad = false;
    bool                   is_minor = false;
    bool                   is_sus   = false;
};

std::vector<ChordState> build_chord_dictionary() {
    std::vector<ChordState> states;
    // State 0: N (No Chord)
    states.push_back({-1, "", {}, 0, 0.0f, 0, -1, -1, false, false, false});

    for (int root = 0; root < 12; ++root) {
        for (const auto& q : chord_quality_templates()) {
            ChordState st;
            st.root_pc  = root;
            st.quality  = q.quality;
            st.prior    = q.prior;
            st.n_tones  = static_cast<int>(q.intervals.size());
            st.is_triad = (st.quality.empty() || st.quality == "m");
            st.is_minor = (!st.quality.empty() && st.quality[0] == 'm' && st.quality != "maj7");
            st.is_sus   = (st.quality == "sus2" || st.quality == "sus4");

            double sq = 0.0;
            for (size_t idx = 0; idx < q.intervals.size(); ++idx) {
                const int iv = q.intervals[idx];
                const int pc = (root + iv) % 12;
                if (iv == 3 || iv == 4) st.third_pc = pc;
                if (idx >= 3 || st.is_sus) {
                    if (iv != 0 && iv != 7) st.ext_pc = pc;
                }
                // Root & 3rd define chord identity; 5th/extensions slightly lighter so missing 3rd is penalized!
                float w = 1.0f;
                if (idx == 0) w = 1.18f;
                else if (iv == 3 || iv == 4) w = 1.04f;
                else if (idx >= 3) w = 0.90f;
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

void mix_mono_add_inplace(std::vector<float>& dst, const StereoBuffer& b, float weight = 1.0f) {
    if (b.empty()) return;
    const size_t n = b.num_frames();
    if (dst.size() < n) dst.resize(n, 0.0f);
    const float* l = b.left.data();
    const bool has_r = (b.right.size() == n);
    if (has_r) {
        const float* r = b.right.data();
        const float hw = 0.5f * weight;
        for (size_t i = 0; i < n; ++i) dst[i] += (l[i] + r[i]) * hw;
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] += l[i] * weight;
    }
}

// Simple 2-pole 220 Hz lowpass for bass fallback when Bass stem is absent or quiet (e.g. acoustic intros!)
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

// Estimate Key & Scale/Mode from global chroma, bass, chords, and tonal cadence gravity.
KeyScaleResult estimate_key_and_mode(
    const std::array<double, 12>&  global_chroma,
    const std::array<double, 12>&  global_bass,
    const std::vector<ChordEvent>& chords,
    float                          tuning_cents) {
    double gc_norm = 0.0, gb_norm = 0.0;
    for (int pc = 0; pc < 12; ++pc) {
        gc_norm += global_chroma[static_cast<size_t>(pc)] * global_chroma[static_cast<size_t>(pc)];
        gb_norm += global_bass[static_cast<size_t>(pc)] * global_bass[static_cast<size_t>(pc)];
    }
    gc_norm = std::sqrt(std::max(1e-12, gc_norm));
    gb_norm = std::sqrt(std::max(1e-12, gb_norm));

    std::array<double, 12> chord_root_dur{};
    std::array<double, 12> root_min_dur{}, root_maj_dur{};
    std::array<bool, 12>   root_is_minor_weighted{};
    double total_chord_dur = 0.0;
    int first_chord_root = -1, last_chord_root = -1;
    bool first_chord_minor = false, last_chord_minor = false;

    // Count tonal cadential progressions: V->I (+7->0), IV->I (+5->0), and V major chord presence
    std::array<int, 12> v_to_i_count{};
    std::array<int, 12> iv_to_i_count{};
    std::array<int, 12> ii_to_iv_or_v_count{};

    int prev_root = -1;
    bool prev_minor = false;
    for (const auto& c : chords) {
        if (c.root_pc < 0) continue;
        const double d    = std::max(0.0, c.end_sec - c.start_sec);
        const bool is_min = (!c.quality.empty() && c.quality[0] == 'm' && c.quality != "maj7");
        if (first_chord_root < 0) {
            first_chord_root  = c.root_pc;
            first_chord_minor = is_min;
        }
        last_chord_root  = c.root_pc;
        last_chord_minor = is_min;
        chord_root_dur[static_cast<size_t>(c.root_pc)] += d;
        if (is_min) root_min_dur[static_cast<size_t>(c.root_pc)] += d;
        else        root_maj_dur[static_cast<size_t>(c.root_pc)] += d;
        total_chord_dur += d;

        if (prev_root >= 0 && prev_root != c.root_pc) {
            const int diff = (c.root_pc - prev_root + 12) % 12;
            if (diff == 5 && !prev_minor) v_to_i_count[static_cast<size_t>(c.root_pc)]++;   // V -> I (up 5 = down 5th)
            if (diff == 7 && !prev_minor) iv_to_i_count[static_cast<size_t>(c.root_pc)]++;  // IV -> I (up 7 = down 4th)
            if (diff == 3 && prev_minor)  ii_to_iv_or_v_count[static_cast<size_t>((prev_root + 10) % 12)]++; // ii -> IV in tonic = prev-2
            if (diff == 5 && prev_minor)  ii_to_iv_or_v_count[static_cast<size_t>((prev_root + 10) % 12)]++; // ii -> V in tonic = prev-2
        }
        prev_root  = c.root_pc;
        prev_minor = is_min;
    }
    for (int pc = 0; pc < 12; ++pc) {
        root_is_minor_weighted[static_cast<size_t>(pc)] =
            root_min_dur[static_cast<size_t>(pc)] > root_maj_dur[static_cast<size_t>(pc)];
    }

    double best_score = -1e9, second_score = -1e9;
    KeyScaleResult best_key;
    best_key.tuning_cents = tuning_cents;

    // Precompute chord pitch masks once instead of 84x inside the (12 tonics x 7 modes) loop!
    struct ChordMaskDur {
        uint16_t mask = 0;
        double   dur  = 0.0;
        int      tot  = 0;
    };
    std::vector<ChordMaskDur> chord_masks;
    chord_masks.reserve(chords.size());
    for (const auto& c : chords) {
        if (c.root_pc < 0) continue;
        const uint16_t cm = chord_pitch_mask(c, 0);
        int tot = 0;
        for (int pc = 0; pc < 12; ++pc) {
            if (cm & (1u << pc)) ++tot;
        }
        if (tot > 0) chord_masks.push_back({cm, c.end_sec - c.start_sec, tot});
    }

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

            // (a2) Direct scale pitch-class energy coverage (distinguishes keys differing by 1 accidental, e.g. A Maj G# vs D Maj G!)
            const uint16_t smask = scale_mode_pitch_mask(tonic, mp.mode);
            double sc_in = 0.0, sc_tot = 0.0;
            for (int pc = 0; pc < 12; ++pc) {
                const double e = global_chroma[static_cast<size_t>(pc)];
                sc_tot += e;
                if (smask & (1u << pc)) sc_in += e;
            }
            const double scale_chroma_fit = (sc_tot > 1e-9) ? (sc_in / sc_tot) : 0.0;

            // (b) Exact diatonic chord fit across song (penalizes keys that leave whole chords out-of-scale, e.g. E major in D Major!)
            double fit_dur = 0.0;
            for (const auto& cm : chord_masks) {
                const uint16_t both = static_cast<uint16_t>(cm.mask & smask);
                int in_s = 0;
                for (uint16_t m = both; m; m &= static_cast<uint16_t>(m - 1)) ++in_s;
                const double frac = static_cast<double>(in_s) / static_cast<double>(cm.tot);
                fit_dur += cm.dur * (frac * frac);
            }
            const double diatonic_fit = (total_chord_dur > 1e-6) ? (fit_dur / total_chord_dur) : 0.0;

            // (c) Tonic anchor + tonal harmonic function (V->I, IV->I, ii->IV/V, V major presence!)
            const double bass_tonic = global_bass[static_cast<size_t>(tonic)] / gb_norm;
            const double root_share = (total_chord_dur > 1e-6) ? (chord_root_dur[static_cast<size_t>(tonic)] / total_chord_dur) : 0.0;
            double cadence_bonus    = 0.0;
            if (first_chord_root == tonic) cadence_bonus += (first_chord_minor == mp.tonic_is_minor) ? 0.11 : -0.05;
            if (last_chord_root == tonic)  cadence_bonus += (last_chord_minor == mp.tonic_is_minor) ? 0.13 : -0.05;
            if (chord_root_dur[static_cast<size_t>(tonic)] > 0.0 &&
                root_is_minor_weighted[static_cast<size_t>(tonic)] != mp.tonic_is_minor) {
                cadence_bonus -= 0.30; // Strong penalty if tonic chord is minor when testing a major mode (or vice versa)
            }

            // Functional cadence gravity distinguishes A Major (E->A, D->A, Bm->D) from relative D Lydian / D Major!
            if (mp.mode == ScaleMode::Ionian) {
                const int v_pc  = (tonic + 7) % 12;
                const int iv_pc = (tonic + 5) % 12;
                const int vi_pc = (tonic + 9) % 12;
                cadence_bonus += 0.055 * std::min(3, v_to_i_count[static_cast<size_t>(tonic)]);
                cadence_bonus += 0.045 * std::min(3, iv_to_i_count[static_cast<size_t>(tonic)]);
                cadence_bonus += 0.035 * std::min(3, ii_to_iv_or_v_count[static_cast<size_t>(tonic)]);
                // Classic pop I-IV-V-vi quartet presence in Major
                const double maj_v_share = (total_chord_dur > 1e-6) ? (root_maj_dur[static_cast<size_t>(v_pc)] / total_chord_dur) : 0.0;
                const double maj_iv_share = (total_chord_dur > 1e-6) ? (root_maj_dur[static_cast<size_t>(iv_pc)] / total_chord_dur) : 0.0;
                const double min_vi_share = (total_chord_dur > 1e-6) ? (root_min_dur[static_cast<size_t>(vi_pc)] / total_chord_dur) : 0.0;
                if (maj_v_share > 0.025 && root_share > 0.05) cadence_bonus += 0.09;
                if (maj_iv_share > 0.08 && min_vi_share > 0.08 && root_share > 0.05) cadence_bonus += 0.09;
            } else if (mp.mode == ScaleMode::Aeolian) {
                cadence_bonus += 0.045 * std::min(3, v_to_i_count[static_cast<size_t>(tonic)]);
                const int b6_pc = (tonic + 8) % 12;
                const int b7_pc = (tonic + 10) % 12;
                if (total_chord_dur > 1e-6 &&
                    root_maj_dur[static_cast<size_t>(b6_pc)] / total_chord_dur > 0.05 &&
                    root_maj_dur[static_cast<size_t>(b7_pc)] / total_chord_dur > 0.05 &&
                    root_share > 0.08) {
                    cadence_bonus += 0.08;
                }
            }

            // Realistic musical mode prior: Ionian/Aeolian are overwhelmingly most common in Western songs;
            // Dorian/Mixolydian are common in rock/folk; Lydian/Phrygian require overwhelming tonic proof!
            double mode_prior = 0.0;
            if (mp.mode == ScaleMode::Ionian || mp.mode == ScaleMode::Aeolian) mode_prior = 0.135;
            else if (mp.mode == ScaleMode::Dorian || mp.mode == ScaleMode::Mixolydian) mode_prior = 0.045;

            const double score = 0.78 * corr + 1.25 * scale_chroma_fit + 1.35 * diatonic_fit + 0.22 * bass_tonic +
                                 0.22 * root_share + cadence_bonus + mode_prior;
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
    return best_key;
}

} // namespace

HarmonicAnalysis analyze_harmony_from_stems(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const BeatGrid&                            beat_grid) {
    HarmonicAnalysis res;

    // 1. Fuse harmonic accompaniment stems (excluding Drums & Vocals!) + separate Bass stem
    std::vector<float> harm_mono;
    std::vector<float> bass_stem_mono;
    int sr = 44100;

    for (int s = 0; s < kNumStems; ++s) {
        const auto sk  = static_cast<StemKind>(s);
        const auto& sb = stems[static_cast<size_t>(s)];
        if (sb.empty()) continue;
        sr = sb.sample_rate;
        if (sk == StemKind::Bass) {
            if (compute_rms_db(sb) > -52.0f) bass_stem_mono = stereo_to_mono(sb);
        } else if (stem_spec(sk).is_harmonic && compute_rms_db(sb) > -55.0f) {
            mix_mono_add_inplace(harm_mono, sb, 1.0f);
        }
    }

    // Fallback to full mix if song only has Vocals/Drums or unseparated audio
    if (harm_mono.empty() && !fallback_mix.empty()) {
        sr        = fallback_mix.sample_rate;
        harm_mono = stereo_to_mono(fallback_mix);
    }
    if (harm_mono.empty()) return res;

    // Always build lowpass bass fallback from harmonic stems so bass-less intros (e.g. solo acoustic guitar)
    // get the guitar's true lowest string root instead of silent-stem 58 Hz noise!
    const std::vector<float> harm_lp_bass = lowpass_bass(harm_mono, sr);
    const bool has_dedicated_bass         = !bass_stem_mono.empty();

    std::vector<float> harm_plus_bass = harm_mono;
    if (has_dedicated_bass) {
        const size_t n_common = std::min(harm_mono.size(), bass_stem_mono.size());
        for (size_t i = 0; i < n_common; ++i) harm_plus_bass[i] += 0.42f * bass_stem_mono[i];
    }

    // 2. Compute true multi-octave CQT & de-leaked 12-bin Chroma
    constexpr int kHop = 1024; // ~23 ms frames (ultra-fast for chord analysis)
    const CqtResult cqt_harm    = compute_cqt(harm_plus_bass, sr, kHop, 36, 7, 24);
    const CqtResult cqt_bass    = compute_cqt(has_dedicated_bass ? bass_stem_mono : harm_lp_bass, sr, kHop, 36, 4, 24);
    const CqtResult cqt_lp_bass = has_dedicated_bass ? compute_cqt(harm_lp_bass, sr, kHop, 36, 4, 24) : CqtResult{};
    if (cqt_harm.n_frames <= 0) return res;

    const auto harm_chroma    = compute_cqt_chroma(cqt_harm, 1, 5, false);
    const auto bass_chroma    = compute_cqt_chroma(cqt_bass, 0, 2, true);
    const auto lp_bass_chroma = has_dedicated_bass ? compute_cqt_chroma(cqt_lp_bass, 0, 2, true) : std::vector<float>{};
    const double dur_sec      = static_cast<double>(harm_mono.size()) / static_cast<double>(sr);

    // 3. Build beat-synchronous intervals from BeatGrid with per-beat Bass RMS gating!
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
    std::vector<float>                 beat_bass_conf(n_beats, 0.0f);
    std::vector<bool>                  beat_is_db(n_beats, false);
    std::vector<int>                   beat_in_bar(n_beats, 0);
    std::vector<int>                   beat_bar_idx(n_beats, 0);

    std::array<double, 12> global_chroma{};
    std::array<double, 12> global_bass{};

    int cur_bar = -1;
    int cur_bib = 0;
    size_t db_ptr = 0;
    for (size_t b = 0; b < n_beats; ++b) {
        const double t0 = beat_edges[b];
        const double t1 = beat_edges[b + 1];
        while (db_ptr < beat_grid.downbeats_sec.size() && beat_grid.downbeats_sec[db_ptr] < t0 - 0.06) {
            ++db_ptr;
        }
        if (db_ptr < beat_grid.downbeats_sec.size() && std::abs(beat_grid.downbeats_sec[db_ptr] - t0) <= 0.06) {
            beat_is_db[b] = true;
        }
        if (beat_is_db[b] || cur_bar < 0) {
            ++cur_bar;
            cur_bib = 0;
        } else {
            ++cur_bib;
        }
        beat_bar_idx[b] = cur_bar;
        beat_in_bar[b]  = cur_bib;

        const int f0 = std::clamp(static_cast<int>(std::floor(t0 * cqt_harm.frame_rate_hz)), 0, cqt_harm.n_frames - 1);
        const int f1 = std::clamp(static_cast<int>(std::ceil(t1 * cqt_harm.frame_rate_hz)), f0 + 1, cqt_harm.n_frames);

        // Compute beat harmonic RMS AND per-beat Bass stem RMS (prevents silent-bass hum amplification!)
        const size_t s0 = std::min(harm_plus_bass.size(), static_cast<size_t>(t0 * sr));
        const size_t s1 = std::min(harm_plus_bass.size(), static_cast<size_t>(t1 * sr));
        double sq = 0.0;
        for (size_t i = s0; i < s1; ++i) sq += static_cast<double>(harm_plus_bass[i]) * harm_plus_bass[i];
        beat_rms[b] = (s1 > s0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(s1 - s0))) : 0.0f;

        float b_stem_rms = 0.0f;
        if (has_dedicated_bass) {
            const size_t bs0 = std::min(bass_stem_mono.size(), static_cast<size_t>(t0 * sr));
            const size_t bs1 = std::min(bass_stem_mono.size(), static_cast<size_t>(t1 * sr));
            double bsq = 0.0;
            for (size_t i = bs0; i < bs1; ++i) bsq += static_cast<double>(bass_stem_mono[i]) * bass_stem_mono[i];
            b_stem_rms = (bs1 > bs0) ? static_cast<float>(std::sqrt(bsq / static_cast<double>(bs1 - bs0))) : 0.0f;
        }
        const float b_db       = 20.0f * std::log10(b_stem_rms + 1e-7f);
        const float stem_b_w   = has_dedicated_bass ? std::clamp((b_db - (-42.0f)) / 14.0f, 0.0f, 1.0f) : 0.0f;
        // Effective bass confidence: high when real Bass stem is active, moderate when falling back to guitar/piano lowpass
        beat_bass_conf[b]      = has_dedicated_bass ? std::max(stem_b_w, 0.35f) : 0.55f;

        std::array<double, 12> h_acc{}, b_acc{}, lp_acc{};
        for (int f = f0; f < f1; ++f) {
            const float* hr  = harm_chroma.data() + static_cast<size_t>(f * 12);
            const float* br  = (f < cqt_bass.n_frames) ? (bass_chroma.data() + static_cast<size_t>(f * 12)) : nullptr;
            const float* lpr = (has_dedicated_bass && f < cqt_lp_bass.n_frames)
                                   ? (lp_bass_chroma.data() + static_cast<size_t>(f * 12))
                                   : nullptr;
            for (int pc = 0; pc < 12; ++pc) {
                h_acc[static_cast<size_t>(pc)] += hr[pc];
                if (br)  b_acc[static_cast<size_t>(pc)]  += br[pc];
                if (lpr) lp_acc[static_cast<size_t>(pc)] += lpr[pc];
            }
        }
        double h_n = 0.0, b_n = 0.0, lp_n = 0.0;
        for (int pc = 0; pc < 12; ++pc) {
            h_n  += h_acc[static_cast<size_t>(pc)] * h_acc[static_cast<size_t>(pc)];
            b_n  += b_acc[static_cast<size_t>(pc)] * b_acc[static_cast<size_t>(pc)];
            lp_n += lp_acc[static_cast<size_t>(pc)] * lp_acc[static_cast<size_t>(pc)];
        }
        const double inv_h  = (h_n > 1e-12) ? (1.0 / std::sqrt(h_n)) : 0.0;
        const double inv_b  = (b_n > 1e-12) ? (1.0 / std::sqrt(b_n)) : 0.0;
        const double inv_lp = (lp_n > 1e-12) ? (1.0 / std::sqrt(lp_n)) : 0.0;

        // Blend dedicated Bass stem (when actually audible!) with harmonic lowpass bass during quiet intros!
        std::array<double, 12> b_blend{};
        double bb_n = 0.0;
        for (int pc = 0; pc < 12; ++pc) {
            const double bs = b_acc[static_cast<size_t>(pc)] * inv_b;
            const double bl = lp_acc[static_cast<size_t>(pc)] * inv_lp;
            const double bv = has_dedicated_bass ? (stem_b_w * bs + (1.0 - stem_b_w) * bl) : bs;
            b_blend[static_cast<size_t>(pc)] = bv;
            bb_n += bv * bv;
        }
        const double inv_bb = (bb_n > 1e-12) ? (1.0 / std::sqrt(bb_n)) : 0.0;

        for (int pc = 0; pc < 12; ++pc) {
            beat_hc[b][static_cast<size_t>(pc)] = static_cast<float>(h_acc[static_cast<size_t>(pc)] * inv_h);
            beat_bc[b][static_cast<size_t>(pc)] = static_cast<float>(b_blend[static_cast<size_t>(pc)] * inv_bb);
            if (beat_rms[b] > 0.008f) {
                const double w_dur = (t1 - t0) * std::min(1.5, 0.4 + 8.0 * static_cast<double>(beat_rms[b]));
                global_chroma[static_cast<size_t>(pc)] += beat_hc[b][static_cast<size_t>(pc)] * w_dur;
                global_bass[static_cast<size_t>(pc)]   += beat_bc[b][static_cast<size_t>(pc)] * w_dur * beat_bass_conf[b];
            }
        }
    }

    // 4. Multi-Pass Key-Aware + Functional-Transition + Song-Vocabulary EM Viterbi Decoding!
    const auto dict   = build_chord_dictionary();
    const size_t n_st = dict.size();
    const int bpb     = std::clamp(beat_grid.beats_per_bar > 0 ? beat_grid.beats_per_bar : 4, 2, 12);
    const int half_b  = (bpb >= 4 && (bpb % 2 == 0)) ? (bpb / 2) : -1; // Half-bar boundary (beat 3 in 4/4, beat 4 in 6/8!)

    auto decode_viterbi = [&](const std::vector<std::array<float, 12>>& hc_in,
                              const std::vector<std::array<float, 12>>& bc_in,
                              const std::vector<float>&                 bconf_in,
                              const std::vector<float>&                 state_bonus,
                              const std::vector<bool>&                  state_diatonic,
                              bool                                      use_functional_trans) -> std::vector<int> {
        std::vector<float> prev_dp(n_st, -1e9f);
        std::vector<float> cur_dp(n_st, -1e9f);
        std::vector<int>   backptr(n_beats * n_st, 0);

        auto emit = [&](size_t b, size_t s_idx) -> float {
            if (s_idx == 0) {
                return (beat_rms[b] < 0.006f) ? 1.25f : 0.30f;
            }
            if (beat_rms[b] < 0.004f) return 0.0f;

            const auto& st = dict[s_idx];
            const auto& hc = hc_in[b];
            const auto& bc = bc_in[b];

            float dot = 0.0f;
            float non_chord = 0.0f;
            for (int pc = 0; pc < 12; ++pc) {
                const float v = hc[static_cast<size_t>(pc)];
                dot += v * st.tmpl[static_cast<size_t>(pc)];
                if ((st.mask & (1u << pc)) == 0) non_chord += v;
            }
            // Normalize non-chord penalty by number of non-chord pitch classes so 4-note chords don't get an unfair free bonus!
            const float nc_avg = non_chord / static_cast<float>(std::max(1, 12 - st.n_tones));

            // Weighted bass root confirmation (+ partial credit for 1st-inversion bass like E/G#!)
            const float bconf     = bconf_in[b];
            const float bass_root = bc[static_cast<size_t>(st.root_pc)];
            const float bass_3rd  = (st.third_pc >= 0) ? bc[static_cast<size_t>(st.third_pc)] : 0.0f;
            const float bass_term = bconf * (0.28f * bass_root + 0.09f * std::max(0.0f, bass_3rd - bass_root));

            // Require genuine acoustic support for 7th/6th extensions & sus2/sus4!
            float ext_pen = 0.0f;
            if (st.ext_pc >= 0) {
                const float ext_v = hc[static_cast<size_t>(st.ext_pc)];
                if (st.is_sus) {
                    const float m3 = hc[static_cast<size_t>((st.root_pc + 3) % 12)];
                    const float M3 = hc[static_cast<size_t>((st.root_pc + 4) % 12)];
                    const float best3 = std::max(m3, M3);
                    // Only prefer sus2/sus4 if suspended note clearly dominates both 3rds!
                    if (ext_v < 0.28f || ext_v < best3 + 0.08f) ext_pen -= 0.085f;
                } else {
                    // 7th/6th chords need an unmistakably audible extension tone, not noise/leakage!
                    if (ext_v < 0.24f) ext_pen -= (0.24f - ext_v) * 0.45f;
                }
            }

            return dot + bass_term - 0.55f * nc_avg + st.prior + ext_pen + state_bonus[s_idx];
        };

        for (size_t s = 0; s < n_st; ++s) prev_dp[s] = emit(0, s);

        for (size_t b = 1; b < n_beats; ++b) {
            // Musical harmonic rhythm: cheapest on bar downbeat, moderate on half-bar (beat 3/4 or 4/6), expensive off-beat!
            const float switch_pen = beat_is_db[b]
                                         ? 0.09f
                                         : ((half_b > 0 && beat_in_bar[b] == half_b) ? 0.16f : 0.38f);

            if (!use_functional_trans) {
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
                        cur_dp[s]             = stay_v + emit(b, s);
                        backptr[b * n_st + s] = static_cast<int>(s);
                    } else {
                        cur_dp[s]             = sw_v + emit(b, s);
                        backptr[b * n_st + s] = static_cast<int>(alt);
                    }
                }
            } else {
                // Bit-exact O(13 * S) functional transition (13x faster than O(S^2)!):
                // transition cost depends only on (src_root, dst_root), so track top-2 prev states per root class!
                std::array<float, 13>  r_best1_v{}, r_best2_v{};
                std::array<int, 13>    r_best1_p{}, r_best2_p{};
                r_best1_v.fill(-1e30f);
                r_best2_v.fill(-1e30f);
                r_best1_p.fill(-1);
                r_best2_p.fill(-1);
                for (size_t p = 0; p < n_st; ++p) {
                    const int rc = (dict[p].root_pc >= 0) ? dict[p].root_pc : 12;
                    const float v = prev_dp[p];
                    if (v > r_best1_v[static_cast<size_t>(rc)]) {
                        r_best2_v[static_cast<size_t>(rc)] = r_best1_v[static_cast<size_t>(rc)];
                        r_best2_p[static_cast<size_t>(rc)] = r_best1_p[static_cast<size_t>(rc)];
                        r_best1_v[static_cast<size_t>(rc)] = v;
                        r_best1_p[static_cast<size_t>(rc)] = static_cast<int>(p);
                    } else if (v > r_best2_v[static_cast<size_t>(rc)]) {
                        r_best2_v[static_cast<size_t>(rc)] = v;
                        r_best2_p[static_cast<size_t>(rc)] = static_cast<int>(p);
                    }
                }

                const float same_root_pen = beat_is_db[b] ? 0.04f : 0.10f;
                for (size_t s = 0; s < n_st; ++s) {
                    const float em          = emit(b, s);
                    const int   dst_r       = dict[s].root_pc;
                    const bool  dst_dia     = state_diatonic[s];
                    const float off_dia_pen = (!beat_is_db[b] && !dst_dia && s > 0) ? 0.08f : 0.0f;
                    const float base_trans  = -switch_pen - off_dia_pen;

                    float best_v  = prev_dp[s];
                    int   best_pr = static_cast<int>(s);
                    for (int rc = 0; rc < 13; ++rc) {
                        int cand_p   = r_best1_p[static_cast<size_t>(rc)];
                        float cand_v = r_best1_v[static_cast<size_t>(rc)];
                        if (cand_p == static_cast<int>(s)) {
                            cand_p = r_best2_p[static_cast<size_t>(rc)];
                            cand_v = r_best2_v[static_cast<size_t>(rc)];
                        }
                        if (cand_p < 0) continue;

                        float trans = base_trans;
                        if (rc < 12 && dst_r >= 0) {
                            const int d = (dst_r - rc + 12) % 12;
                            if (d == 0) {
                                trans -= same_root_pen;
                            } else if (d == 5 || d == 7) {
                                trans += 0.032f;
                            } else if (d == 2 || d == 10) {
                                trans += 0.022f;
                            } else if (d == 3 || d == 4 || d == 8 || d == 9) {
                                trans += 0.020f;
                            }
                        }
                        const float tot = cand_v + trans;
                        if (tot > best_v) {
                            best_v  = tot;
                            best_pr = cand_p;
                        }
                    }
                    cur_dp[s]             = best_v + em;
                    backptr[b * n_st + s] = best_pr;
                }
            }
            prev_dp.swap(cur_dp);
        }

        std::vector<int> path(n_beats, 0);
        path[n_beats - 1] = static_cast<int>(std::max_element(prev_dp.begin(), prev_dp.end()) - prev_dp.begin());
        for (int b = static_cast<int>(n_beats) - 1; b > 0; --b) {
            path[static_cast<size_t>(b - 1)] = backptr[static_cast<size_t>(b) * n_st + static_cast<size_t>(path[static_cast<size_t>(b)])];
        }
        return path;
    };

    auto path_to_chords = [&](const std::vector<int>& path, bool annotate_slashes) -> std::vector<ChordEvent> {
        // Compute per-beat slash bass candidates first, then smooth out 1-beat slash blips!
        std::vector<int> beat_slash(n_beats, -1);
        for (size_t b = 0; b < n_beats; ++b) {
            const auto& st = dict[static_cast<size_t>(path[b])];
            int bass_pc = st.root_pc;
            if (annotate_slashes && st.root_pc >= 0 && beat_bass_conf[b] >= 0.48f) {
                int best_b    = st.root_pc;
                float best_bv = beat_bc[b][static_cast<size_t>(st.root_pc)];
                for (int pc = 0; pc < 12; ++pc) {
                    if ((st.mask & (1u << pc)) && beat_bc[b][static_cast<size_t>(pc)] > best_bv) {
                        best_bv = beat_bc[b][static_cast<size_t>(pc)];
                        best_b  = pc;
                    }
                }
                if (best_b != st.root_pc && best_bv > 0.68f &&
                    best_bv > 1.85f * std::max(0.05f, beat_bc[b][static_cast<size_t>(st.root_pc)])) {
                    bass_pc = best_b;
                }
            }
            beat_slash[b] = bass_pc;
        }
        // Require a slash inversion to hold for >= 2 consecutive beats on a multi-beat chord (prevents 1-beat edge blips!)
        if (annotate_slashes && n_beats >= 2) {
            for (size_t b = 0; b < n_beats; ++b) {
                const int root = dict[static_cast<size_t>(path[b])].root_pc;
                if (beat_slash[b] == root || root < 0) continue;
                const bool same_prev = (b > 0 && path[b - 1] == path[b]);
                const bool same_next = (b + 1 < n_beats && path[b + 1] == path[b]);
                if (!same_prev && !same_next) continue; // 1-beat chord itself
                const bool slash_prev = (same_prev && beat_slash[b - 1] == beat_slash[b]);
                const bool slash_next = (same_next && beat_slash[b + 1] == beat_slash[b]);
                if (!slash_prev && !slash_next) {
                    beat_slash[b] = root;
                }
            }
        }

        std::vector<ChordEvent> out;
        for (size_t b = 0; b < n_beats; ++b) {
            const auto& st   = dict[static_cast<size_t>(path[b])];
            const int bass_pc = beat_slash[b];
            // Clean confidence from cosine match + bass root
            float conf = 0.0f;
            if (st.root_pc >= 0) {
                for (int pc = 0; pc < 12; ++pc) conf += beat_hc[b][static_cast<size_t>(pc)] * st.tmpl[static_cast<size_t>(pc)];
                conf = std::clamp(conf + 0.18f * beat_bass_conf[b] * beat_bc[b][static_cast<size_t>(st.root_pc)], 0.0f, 1.0f);
            } else {
                conf = (beat_rms[b] < 0.006f) ? 0.95f : 0.40f;
            }
            if (!out.empty() && out.back().root_pc == st.root_pc &&
                out.back().quality == st.quality && out.back().bass_pc == bass_pc) {
                out.back().end_sec    = beat_edges[b + 1];
                out.back().confidence = std::max(out.back().confidence, conf);
            } else {
                out.push_back({beat_edges[b], beat_edges[b + 1], st.root_pc, st.quality, bass_pc, conf, false});
            }
        }
        return out;
    };

    // Pass 1: Initial key-blind Viterbi to seed global key estimation
    std::vector<float> zero_bonus(n_st, 0.0f);
    std::vector<bool>  all_true(n_st, true);
    const std::vector<int> path1 = decode_viterbi(beat_hc, beat_bc, beat_bass_conf, zero_bonus, all_true, false);
    const auto chords1           = path_to_chords(path1, false);
    const KeyScaleResult key1    = estimate_key_and_mode(global_chroma, global_bass, chords1, cqt_harm.tuning_cents);

    // Build Key-Conditioned Diatonic & Borrowed-Chord Priors (Pass 2)
    const uint16_t smask = scale_mode_pitch_mask(key1.tonic_pc, key1.mode);
    const float    key_w = std::clamp(key1.confidence, 0.45f, 1.0f);
    std::vector<float> key_bonus(n_st, 0.0f);
    std::vector<bool>  is_diatonic_st(n_st, false);
    is_diatonic_st[0] = true;

    for (size_t s = 1; s < n_st; ++s) {
        const auto& st = dict[s];
        const bool root_in = (smask & (1u << st.root_pc)) != 0;
        int out_tones = 0;
        for (int pc = 0; pc < 12; ++pc) {
            if ((st.mask & (1u << pc)) && ((smask & (1u << pc)) == 0)) ++out_tones;
        }
        if (root_in && out_tones == 0) {
            is_diatonic_st[s] = true;
            // Core diatonic triads & 7ths get strong natural harmonic anchor (triad-vs-7th balance handled cleanly by st.prior!)
            if (st.is_triad) key_bonus[s] = +0.110f * key_w;
            else if (st.quality == "7" || st.quality == "m7" || st.quality == "maj7" || st.quality == "dim")
                key_bonus[s] = +0.090f * key_w;
            else
                key_bonus[s] = +0.025f * key_w;
        } else if (out_tones == 1) {
            // Common borrowed chords / secondary dominants (e.g. V in minor, bVII, iv, V/V) — light penalty so real ones pass!
            const int rel = (st.root_pc - key1.tonic_pc + 12) % 12;
            const bool common_borrowed =
                (rel == 7 && !st.is_minor) || // Major V / V7 in minor
                (rel == 10 && !st.is_minor) || // bVII in major
                (rel == 5 && st.is_minor) ||   // iv in major
                (rel == 2 && !st.is_minor) ||  // V/V (II)
                (rel == 4 && !st.is_minor) ||  // V/vi (III)
                (rel == 8 && !st.is_minor);    // bVI
            key_bonus[s] = (common_borrowed ? -0.025f : -0.085f) * key_w;
        } else {
            // Alien chromatic chord (2+ out-of-scale tones, e.g. A#maj7 in A Major!) — raises a big red flag!
            key_bonus[s] = -0.185f * key_w;
        }
    }

    // Pass 2: Key-Conditioned Functional-Transition Viterbi
    const std::vector<int> path2 = decode_viterbi(beat_hc, beat_bc, beat_bass_conf, key_bonus, is_diatonic_st, true);

    // Pass 3: Cross-Section Structural Consensus (Half-Bar + Multi-Bar Phrase Alignment & Bass Transfer)
    //       + Empirical Bayes Song-Vocabulary EM Pass!
    // (a) Pool beat harmonic chroma (and bass chroma on bass-dropout beats!) across structurally matching
    //     bars & phrases (e.g. quiet breakdown chorus <-> full-band chorus, bass-less intro <-> verse/chorus).
    std::vector<std::array<float, 12>> beat_hc_cons    = beat_hc;
    std::vector<std::array<float, 12>> beat_bc_cons    = beat_bc;
    std::vector<float>                 beat_bconf_cons = beat_bass_conf;
    const int n_bars = cur_bar + 1;
    if (n_bars >= 4 && n_bars <= 512) {
        std::vector<std::vector<size_t>> bar_beats(static_cast<size_t>(n_bars));
        for (size_t b = 0; b < n_beats; ++b) bar_beats[static_cast<size_t>(beat_bar_idx[b])].push_back(b);

        // Build 24-dim half-bar chroma descriptors so within-bar chord changes (e.g. A->Bm vs Bm->A) stay aligned!
        std::vector<std::array<float, 24>> bar_h2(static_cast<size_t>(n_bars));
        std::vector<float>                 bar_rms(static_cast<size_t>(n_bars), 0.0f);
        constexpr float kInvSqrt2 = 0.70710678f;

        for (int i = 0; i < n_bars; ++i) {
            const size_t bi = static_cast<size_t>(i);
            const auto& bts = bar_beats[bi];
            if (bts.empty()) continue;

            double rms_sum = 0.0;
            for (size_t b : bts) rms_sum += beat_rms[b];
            bar_rms[bi] = static_cast<float>(rms_sum / static_cast<double>(bts.size()));

            const size_t k_cnt = bts.size();
            const size_t split = (k_cnt >= 2) ? (k_cnt / 2) : 1;
            std::array<double, 12> h0{}, h1{};
            for (size_t k = 0; k < split; ++k) {
                for (int pc = 0; pc < 12; ++pc) h0[static_cast<size_t>(pc)] += beat_hc[bts[k]][static_cast<size_t>(pc)];
            }
            if (k_cnt >= 2) {
                for (size_t k = split; k < k_cnt; ++k) {
                    for (int pc = 0; pc < 12; ++pc) h1[static_cast<size_t>(pc)] += beat_hc[bts[k]][static_cast<size_t>(pc)];
                }
            } else {
                h1 = h0;
            }
            double sq0 = 0.0, sq1 = 0.0;
            for (int pc = 0; pc < 12; ++pc) {
                sq0 += h0[static_cast<size_t>(pc)] * h0[static_cast<size_t>(pc)];
                sq1 += h1[static_cast<size_t>(pc)] * h1[static_cast<size_t>(pc)];
            }
            const float inv0 = (sq0 > 1e-9) ? static_cast<float>(kInvSqrt2 / std::sqrt(sq0)) : 0.0f;
            const float inv1 = (sq1 > 1e-9) ? static_cast<float>(kInvSqrt2 / std::sqrt(sq1)) : 0.0f;
            for (int pc = 0; pc < 12; ++pc) {
                bar_h2[bi][static_cast<size_t>(pc)]      = static_cast<float>(h0[static_cast<size_t>(pc)]) * inv0;
                bar_h2[bi][static_cast<size_t>(12 + pc)] = static_cast<float>(h1[static_cast<size_t>(pc)]) * inv1;
            }
        }

        // Pairwise 24-dim half-bar cosine similarity matrix (O(n_bars^2 * 24) ~ <0.05 ms for 100 bars)
        std::vector<float> sim24(static_cast<size_t>(n_bars * n_bars), 0.0f);
        auto sim_at = [&](int a, int b) -> float {
            return sim24[static_cast<size_t>(a * n_bars + b)];
        };
        for (int i = 0; i < n_bars; ++i) {
            const size_t bi = static_cast<size_t>(i);
            if (bar_beats[bi].empty() || bar_rms[bi] <= 0.006f) continue;
            for (int j = i + 1; j < n_bars; ++j) {
                const size_t bj = static_cast<size_t>(j);
                if (bar_beats[bj].size() != bar_beats[bi].size() || bar_rms[bj] <= 0.006f) continue;
                float s = 0.0f;
                for (int d = 0; d < 24; ++d) s += bar_h2[bi][static_cast<size_t>(d)] * bar_h2[bj][static_cast<size_t>(d)];
                sim24[static_cast<size_t>(i * n_bars + j)] = s;
                sim24[static_cast<size_t>(j * n_bars + i)] = s;
            }
        }

        struct BarMatch {
            int   j               = 0;
            float score           = 0.0f;
            bool  phrase_verified = false;
        };

        for (int i = 0; i < n_bars; ++i) {
            const size_t bi = static_cast<size_t>(i);
            if (bar_beats[bi].empty() || bar_rms[bi] <= 0.006f) continue;

            std::vector<BarMatch> matches;
            for (int j = 0; j < n_bars; ++j) {
                if (j == i) continue;
                const float s1 = sim_at(i, j);
                if (s1 < 0.76f) continue;

                // Check 2-bar and 4-bar aligned phrase windows containing (i, j) so quiet/reverberant bars
                // inside a repeating chorus or verse align accurately with their full-band counterparts!
                float best_p2 = 0.0f;
                if (std::abs(i - j) >= 2) {
                    for (int off = 0; off <= 1; ++off) {
                        const int i0 = i - off;
                        const int j0 = j - off;
                        if (i0 < 0 || j0 < 0 || i0 + 1 >= n_bars || j0 + 1 >= n_bars) continue;
                        const float a = sim_at(i0, j0);
                        const float b = sim_at(i0 + 1, j0 + 1);
                        if (a >= 0.72f && b >= 0.72f) best_p2 = std::max(best_p2, 0.5f * (a + b));
                    }
                }
                float best_p4 = 0.0f;
                if (std::abs(i - j) >= 4) {
                    for (int off = 0; off <= 3; ++off) {
                        const int i0 = i - off;
                        const int j0 = j - off;
                        if (i0 < 0 || j0 < 0 || i0 + 3 >= n_bars || j0 + 3 >= n_bars) continue;
                        float sum = 0.0f;
                        float mn  = 1.0f;
                        for (int k = 0; k < 4; ++k) {
                            const float sk = sim_at(i0 + k, j0 + k);
                            sum += sk;
                            mn   = std::min(mn, sk);
                        }
                        if (mn >= 0.70f) best_p4 = std::max(best_p4, 0.25f * sum);
                    }
                }

                if (best_p4 >= 0.83f && s1 >= 0.76f) {
                    matches.push_back({j, 0.55f * best_p4 + 0.45f * s1, true});
                } else if (best_p2 >= 0.86f && s1 >= 0.80f) {
                    matches.push_back({j, 0.50f * best_p2 + 0.50f * s1, true});
                } else if (s1 >= 0.90f) {
                    matches.push_back({j, s1, false});
                }
            }
            if (matches.empty()) continue;

            for (size_t k = 0; k < bar_beats[bi].size(); ++k) {
                const size_t b_dst = bar_beats[bi][k];
                if (beat_rms[b_dst] < 0.006f) continue;
                std::array<double, 12> hc_avg{};
                std::array<double, 12> bc_avg{};
                double hc_wsum     = 0.0;
                double bc_wsum     = 0.0;
                double src_rms_acc = 0.0;
                bool   has_pv_hc   = false;
                float  best_hc_pv  = 0.0f;
                float  best_bc_sc  = 0.0f;

                for (const auto& m : matches) {
                    const size_t b_src = bar_beats[static_cast<size_t>(m.j)][k];
                    const double sharp = std::pow(std::max(0.01, static_cast<double>(m.score) - 0.70), 1.5);
                    const double pv_w  = m.phrase_verified ? 1.6 : 0.75;
                    const double rms_w = std::clamp(static_cast<double>(beat_rms[b_src]) /
                                                        std::max(0.01, static_cast<double>(beat_rms[b_dst])),
                                                    0.6, 2.0);
                    const double w     = sharp * pv_w * (0.35 + 0.65 * beat_bass_conf[b_src]) * rms_w;
                    for (int pc = 0; pc < 12; ++pc) hc_avg[static_cast<size_t>(pc)] += beat_hc[b_src][static_cast<size_t>(pc)] * w;
                    src_rms_acc += static_cast<double>(beat_rms[b_src]) * w;
                    hc_wsum     += w;
                    if (m.phrase_verified) {
                        has_pv_hc  = true;
                        best_hc_pv = std::max(best_hc_pv, m.score);
                    }
                    // Only transfer bass from phrase-verified bars where a real bass stem is actively playing!
                    if (m.phrase_verified && beat_bass_conf[b_src] >= 0.65f) {
                        const double wb = sharp * static_cast<double>(beat_bass_conf[b_src]);
                        for (int pc = 0; pc < 12; ++pc) bc_avg[static_cast<size_t>(pc)] += beat_bc[b_src][static_cast<size_t>(pc)] * wb;
                        bc_wsum    += wb;
                        best_bc_sc  = std::max(best_bc_sc, m.score);
                    }
                }

                const bool is_bass_dropout = has_dedicated_bass && (beat_bass_conf[b_dst] < 0.50f);
                if (hc_wsum > 1e-9) {
                    const double avg_src_rms        = src_rms_acc / hc_wsum;
                    const bool   is_quiet_vs_match  = (avg_src_rms > 1.35 * static_cast<double>(beat_rms[b_dst]));
                    double       pool_w             = 0.16;
                    if ((is_bass_dropout || is_quiet_vs_match) && has_pv_hc) {
                        const double pv_conf = std::clamp((static_cast<double>(best_hc_pv) - 0.80) / 0.10, 0.35, 1.0);
                        const double base_w  = (is_bass_dropout && is_quiet_vs_match) ? 0.46 : 0.36;
                        pool_w               = std::clamp(base_w * pv_conf, 0.24, 0.46);
                    } else if (is_bass_dropout || beat_bass_conf[b_dst] < 0.45f) {
                        pool_w = 0.28;
                    }
                    double nsq = 0.0;
                    for (int pc = 0; pc < 12; ++pc) {
                        const double v = (1.0 - pool_w) * beat_hc[b_dst][static_cast<size_t>(pc)] +
                                         pool_w * (hc_avg[static_cast<size_t>(pc)] / hc_wsum);
                        beat_hc_cons[b_dst][static_cast<size_t>(pc)] = static_cast<float>(v);
                        nsq += v * v;
                    }
                    const float inv = (nsq > 1e-12) ? static_cast<float>(1.0 / std::sqrt(nsq)) : 0.0f;
                    for (float& v : beat_hc_cons[b_dst]) v *= inv;
                }

                // On bass-dropout beats inside a phrase-verified repeated section, borrow the missing bass root
                // consensus so open-string guitar drones / reverb tails don't pull the root off the true chord!
                if (is_bass_dropout && bc_wsum > 1e-9) {
                    const float  dropout_frac = std::clamp((0.55f - beat_bass_conf[b_dst]) / 0.20f, 0.0f, 1.0f);
                    const float  match_conf   = std::clamp((best_bc_sc - 0.80f) / 0.10f, 0.35f, 1.0f);
                    const double pool_w_bc    = 0.72 * static_cast<double>(dropout_frac * match_conf);
                    double bsq = 0.0;
                    for (int pc = 0; pc < 12; ++pc) {
                        const double v = (1.0 - pool_w_bc) * beat_bc[b_dst][static_cast<size_t>(pc)] +
                                         pool_w_bc * (bc_avg[static_cast<size_t>(pc)] / bc_wsum);
                        beat_bc_cons[b_dst][static_cast<size_t>(pc)] = static_cast<float>(v);
                        bsq += v * v;
                    }
                    const float inv = (bsq > 1e-12) ? static_cast<float>(1.0 / std::sqrt(bsq)) : 0.0f;
                    for (float& v : beat_bc_cons[b_dst]) v *= inv;
                    beat_bconf_cons[b_dst] = std::min(0.75f, beat_bass_conf[b_dst] + 0.35f * dropout_frac * match_conf);
                }
            }
        }
    }

    // (b) Song-Global Vocabulary Consolidation Prior (EM):
    // Pop/rock/folk songs repeat a compact harmonic palette (~4-8 chords). Rare one-off outlier chords or
    // quality-jitter variants (e.g. a lone F#sus2/F#5 when F#m appears 8 times!) are gently pulled toward
    // the song's recurring vocabulary unless the acoustic evidence overwhelmingly overrides them!
    std::vector<float> em_bonus = key_bonus;
    if (n_beats >= 12) {
        std::vector<double> state_dur(n_st, 0.0);
        std::vector<int>    state_occ(n_st, 0);
        std::array<double, 12> root_tot_dur{};
        std::array<int, 12>    root_dom_state{};
        root_dom_state.fill(-1);
        double tot_song_dur = 0.0;

        for (size_t b = 0; b < n_beats; ++b) {
            const int s = path2[b];
            const double d = beat_edges[b + 1] - beat_edges[b];
            if (s > 0) {
                state_dur[static_cast<size_t>(s)] += d;
                root_tot_dur[static_cast<size_t>(dict[static_cast<size_t>(s)].root_pc)] += d;
                tot_song_dur += d;
                if (b == 0 || path2[b - 1] != s) state_occ[static_cast<size_t>(s)]++;
            }
        }
        // Identify each root's dominant chord state across the song (if that root is meaningfully used!)
        for (int r = 0; r < 12; ++r) {
            double best_d = 0.0;
            int    best_s = -1;
            for (size_t s = 1; s < n_st; ++s) {
                if (dict[s].root_pc == r && state_dur[s] > best_d) {
                    best_d = state_dur[s];
                    best_s = static_cast<int>(s);
                }
            }
            if (best_s > 0 && tot_song_dur > 1e-6 && best_d / tot_song_dur >= 0.045) {
                root_dom_state[static_cast<size_t>(r)] = best_s;
            }
        }

        if (tot_song_dur > 1e-6) {
            for (size_t s = 1; s < n_st; ++s) {
                const double share = state_dur[s] / tot_song_dur;
                const int    occ   = state_occ[s];
                const int    r     = dict[s].root_pc;
                if (share >= 0.05 || occ >= 3) {
                    // Recurring core vocabulary chord in this song!
                    const float boost = static_cast<float>(std::min(0.085, 0.025 + 0.14 * share + 0.008 * std::min(occ, 6)));
                    em_bonus[s] += boost;
                } else if (!is_diatonic_st[s] && share < 0.03) {
                    // One-off rare non-diatonic outlier -> raise strong flag!
                    em_bonus[s] -= 0.095f;
                } else if (root_dom_state[static_cast<size_t>(r)] > 0 &&
                           root_dom_state[static_cast<size_t>(r)] != static_cast<int>(s) &&
                           share < 0.035) {
                    // Rare quality jitter on a root that already has a clear dominant chord (e.g. F#sus2 vs F#m, D5 vs D!)
                    em_bonus[s] -= 0.065f;
                }
            }
        }
    }

    // Pass 3: Final Song-Consistent Viterbi Decoding!
    std::vector<int> path3 = decode_viterbi(beat_hc_cons, beat_bc_cons, beat_bconf_cons, em_bonus, is_diatonic_st, true);

    // Post-Viterbi 1-beat isolated glitch cleanup (removes stray 0.39s blips like F#m | D6 | D!)
    if (n_beats >= 3) {
        for (size_t b = 1; b + 1 < n_beats; ++b) {
            if (path3[b] != path3[b - 1] && path3[b] != path3[b + 1] && !beat_is_db[b] &&
                (half_b <= 0 || beat_in_bar[b] != half_b)) {
                const double b_dur = beat_edges[b + 1] - beat_edges[b];
                if (b_dur < 0.65) {
                    // Absorb isolated sub-beat/single-beat blip into the better-matching neighbor!
                    auto dot_s = [&](int st_i) -> float {
                        if (st_i <= 0) return 0.0f;
                        float d = 0.0f;
                        for (int pc = 0; pc < 12; ++pc) d += beat_hc_cons[b][static_cast<size_t>(pc)] * dict[static_cast<size_t>(st_i)].tmpl[static_cast<size_t>(pc)];
                        return d + 0.2f * beat_bconf_cons[b] * beat_bc_cons[b][static_cast<size_t>(dict[static_cast<size_t>(st_i)].root_pc)];
                    };
                    const float cur_d  = dot_s(path3[b]);
                    const float prev_d = dot_s(path3[b - 1]);
                    const float next_d = dot_s(path3[b + 1]);
                    const float best_n = std::max(prev_d, next_d);
                    if (cur_d < best_n + 0.28f) {
                        path3[b] = (prev_d >= next_d) ? path3[b - 1] : path3[b + 1];
                    }
                }
            }
        }
    }

    // 5. Merge consecutive identical chords & annotate sustained slash inversions from Bass stem
    res.chords = path_to_chords(path3, true);

    // 6. Final Key & 7-Mode Estimation aligned to the cleaned chord progression
    res.key      = estimate_key_and_mode(global_chroma, global_bass, res.chords, cqt_harm.tuning_cents);
    res.analyzed = true;
    return res;
}

ChordEvent redetect_chord_in_range(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const HarmonicAnalysis&                    existing_harmony,
    double                                     start_sec,
    double                                     end_sec,
    int                                        prev_root_pc,
    int                                        next_root_pc) {
    ChordEvent out;
    out.start_sec   = start_sec;
    out.end_sec     = end_sec;
    out.root_pc     = -1;
    out.bass_pc     = -1;
    out.confidence  = 0.95f;
    out.user_edited = true;
    if (end_sec <= start_sec + 1e-3) return out;

    // Fast strided RMS check (sub-millisecond on 4-minute buffers) to mirror whole-song stem gating
    auto fast_rms_db = [](const StereoBuffer& sb) -> float {
        if (sb.empty()) return -120.0f;
        const size_t n      = sb.num_frames();
        const size_t stride = std::max<size_t>(1, n / 4096);
        const bool   has_r  = (sb.right.size() == n);
        double sq = 0.0;
        size_t cnt = 0;
        for (size_t i = 0; i < n; i += stride) {
            const float m = has_r ? 0.5f * (sb.left[i] + sb.right[i]) : sb.left[i];
            sq += static_cast<double>(m) * static_cast<double>(m);
            ++cnt;
        }
        const double rms = (cnt > 0) ? std::sqrt(sq / static_cast<double>(cnt)) : 0.0;
        return static_cast<float>(20.0 * std::log10(rms + 1e-7));
    };

    int    sr         = 44100;
    size_t max_frames = 0;
    bool   any_harm   = false;
    bool   has_bass   = false;
    std::array<bool, kNumStems> use_harm{};

    for (int s = 0; s < kNumStems; ++s) {
        const auto  sk = static_cast<StemKind>(s);
        const auto& sb = stems[static_cast<size_t>(s)];
        if (sb.empty()) continue;
        sr         = sb.sample_rate;
        max_frames = std::max(max_frames, sb.num_frames());
        if (sk == StemKind::Bass) {
            if (fast_rms_db(sb) > -52.0f) has_bass = true;
        } else if (stem_spec(sk).is_harmonic && fast_rms_db(sb) > -55.0f) {
            use_harm[static_cast<size_t>(s)] = true;
            any_harm                         = true;
        }
    }
    if (!any_harm && !fallback_mix.empty()) {
        sr         = fallback_mix.sample_rate;
        max_frames = std::max(max_frames, fallback_mix.num_frames());
    }
    if (max_frames == 0 || sr <= 0) return out;

    const double max_dur = static_cast<double>(max_frames) / static_cast<double>(sr);
    const double t0_cl   = std::clamp(start_sec, 0.0, max_dur);
    const double t1_cl   = std::clamp(end_sec, t0_cl, max_dur);
    if (t1_cl <= t0_cl + 1e-3) return out;

    // Pad ±0.35s around the target block so low-octave CQT kernels don't suffer boundary truncation
    constexpr double kPadSec = 0.35;
    const double win_t0 = std::max(0.0, t0_cl - kPadSec);
    const double win_t1 = std::min(max_dur, t1_cl + kPadSec);
    const size_t s_w0   = static_cast<size_t>(std::floor(win_t0 * sr));
    const size_t s_w1   = std::min(max_frames, static_cast<size_t>(std::ceil(win_t1 * sr)));
    if (s_w1 <= s_w0 + 64) return out;
    const size_t win_n = s_w1 - s_w0;

    auto mix_slice = [&](std::vector<float>& dst, const StereoBuffer& sb) {
        if (sb.empty()) return;
        const size_t n     = sb.num_frames();
        const size_t hi    = std::min(s_w1, n);
        const bool   has_r = (sb.right.size() == n);
        if (hi <= s_w0) return;
        const size_t cnt = hi - s_w0;
        if (has_r) {
            for (size_t i = 0; i < cnt; ++i) dst[i] += 0.5f * (sb.left[s_w0 + i] + sb.right[s_w0 + i]);
        } else {
            for (size_t i = 0; i < cnt; ++i) dst[i] += sb.left[s_w0 + i];
        }
    };

    std::vector<float> harm_mono(win_n, 0.0f);
    std::vector<float> bass_mono;
    if (any_harm) {
        for (int s = 0; s < kNumStems; ++s) {
            if (use_harm[static_cast<size_t>(s)]) mix_slice(harm_mono, stems[static_cast<size_t>(s)]);
        }
    } else if (!fallback_mix.empty()) {
        mix_slice(harm_mono, fallback_mix);
    } else {
        return out;
    }

    if (has_bass) {
        bass_mono.assign(win_n, 0.0f);
        mix_slice(bass_mono, stems[static_cast<size_t>(StemKind::Bass)]);
    }

    const std::vector<float> harm_lp_bass   = lowpass_bass(harm_mono, sr);
    std::vector<float>       harm_plus_bass = harm_mono;
    if (has_bass) {
        for (size_t i = 0; i < win_n; ++i) harm_plus_bass[i] += 0.42f * bass_mono[i];
    }

    // Measure exact RMS strictly inside [t0_cl, t1_cl]
    const size_t loc_s0 = std::min(win_n, static_cast<size_t>(std::floor((t0_cl - win_t0) * sr)));
    const size_t loc_s1 = std::min(win_n, static_cast<size_t>(std::ceil((t1_cl - win_t0) * sr)));
    double h_sq = 0.0, b_sq = 0.0;
    for (size_t i = loc_s0; i < loc_s1; ++i) {
        h_sq += static_cast<double>(harm_plus_bass[i]) * harm_plus_bass[i];
        if (has_bass) b_sq += static_cast<double>(bass_mono[i]) * bass_mono[i];
    }
    const size_t loc_cnt  = std::max<size_t>(1, loc_s1 - loc_s0);
    const float  blk_rms  = static_cast<float>(std::sqrt(h_sq / static_cast<double>(loc_cnt)));
    if (blk_rms < 0.006f) return out; // Silence -> No Chord ("N")

    const float b_rms    = has_bass ? static_cast<float>(std::sqrt(b_sq / static_cast<double>(loc_cnt))) : 0.0f;
    const float b_db     = 20.0f * std::log10(b_rms + 1e-7f);
    const float stem_b_w = has_bass ? std::clamp((b_db - (-42.0f)) / 14.0f, 0.0f, 1.0f) : 0.0f;
    const float bconf    = has_bass ? std::max(stem_b_w, 0.35f) : 0.55f;

    // CQT strictly on the small padded window (reuses cached sparse kernels -> ~2-5 ms!)
    constexpr int kHop = 1024;
    CqtResult cqt_harm    = compute_cqt(harm_plus_bass, sr, kHop, 36, 7, 24);
    CqtResult cqt_bass    = compute_cqt(has_bass ? bass_mono : harm_lp_bass, sr, kHop, 36, 4, 24);
    CqtResult cqt_lp_bass = has_bass ? compute_cqt(harm_lp_bass, sr, kHop, 36, 4, 24) : CqtResult{};
    if (cqt_harm.n_frames <= 0) return out;

    // Lock A4 tuning to whole-song estimate when available (much cleaner than 1-chord tuning)
    if (existing_harmony.analyzed) {
        cqt_harm.tuning_cents = existing_harmony.key.tuning_cents;
        cqt_bass.tuning_cents = existing_harmony.key.tuning_cents;
        if (has_bass) cqt_lp_bass.tuning_cents = existing_harmony.key.tuning_cents;
    }

    const auto harm_chroma    = compute_cqt_chroma(cqt_harm, 1, 5, false);
    const auto bass_chroma    = compute_cqt_chroma(cqt_bass, 0, 2, true);
    const auto lp_bass_chroma = has_bass ? compute_cqt_chroma(cqt_lp_bass, 0, 2, true) : std::vector<float>{};

    const int f0 = std::clamp(static_cast<int>(std::floor((t0_cl - win_t0) * cqt_harm.frame_rate_hz)),
                              0, cqt_harm.n_frames - 1);
    const int f1 = std::clamp(static_cast<int>(std::ceil((t1_cl - win_t0) * cqt_harm.frame_rate_hz)),
                              f0 + 1, cqt_harm.n_frames);

    // Energy-weight frames inside the block so chord attacks outweigh decaying reverb tails
    std::vector<double> frame_e(static_cast<size_t>(f1 - f0), 0.0);
    double max_fe = 1e-9;
    const int b_lo = cqt_harm.bins_per_octave;
    const int b_hi = std::min(cqt_harm.n_bins, 6 * cqt_harm.bins_per_octave);
    for (int f = f0; f < f1; ++f) {
        const float* row = cqt_harm.mag.data() + static_cast<size_t>(f * cqt_harm.n_bins);
        double e = 0.0;
        for (int k = b_lo; k < b_hi; ++k) e += static_cast<double>(row[k]);
        frame_e[static_cast<size_t>(f - f0)] = e;
        max_fe = std::max(max_fe, e);
    }

    std::array<double, 12> h_acc{}, b_acc{}, lp_acc{};
    for (int f = f0; f < f1; ++f) {
        const double wf = 0.25 + 0.75 * std::sqrt(frame_e[static_cast<size_t>(f - f0)] / max_fe);
        const float* hr  = harm_chroma.data() + static_cast<size_t>(f * 12);
        const float* br  = (f < cqt_bass.n_frames) ? (bass_chroma.data() + static_cast<size_t>(f * 12)) : nullptr;
        const float* lpr = (has_bass && f < cqt_lp_bass.n_frames)
                               ? (lp_bass_chroma.data() + static_cast<size_t>(f * 12))
                               : nullptr;
        for (int pc = 0; pc < 12; ++pc) {
            h_acc[static_cast<size_t>(pc)] += hr[pc] * wf;
            if (br)  b_acc[static_cast<size_t>(pc)]  += br[pc] * wf;
            if (lpr) lp_acc[static_cast<size_t>(pc)] += lpr[pc] * wf;
        }
    }

    double h_n = 0.0, b_n = 0.0, lp_n = 0.0;
    for (int pc = 0; pc < 12; ++pc) {
        h_n  += h_acc[static_cast<size_t>(pc)] * h_acc[static_cast<size_t>(pc)];
        b_n  += b_acc[static_cast<size_t>(pc)] * b_acc[static_cast<size_t>(pc)];
        lp_n += lp_acc[static_cast<size_t>(pc)] * lp_acc[static_cast<size_t>(pc)];
    }
    const double inv_h  = (h_n > 1e-12) ? (1.0 / std::sqrt(h_n)) : 0.0;
    const double inv_b  = (b_n > 1e-12) ? (1.0 / std::sqrt(b_n)) : 0.0;
    const double inv_lp = (lp_n > 1e-12) ? (1.0 / std::sqrt(lp_n)) : 0.0;

    std::array<float, 12> hc{}, bc{};
    std::array<double, 12> b_blend{};
    double bb_n = 0.0;
    for (int pc = 0; pc < 12; ++pc) {
        hc[static_cast<size_t>(pc)] = static_cast<float>(h_acc[static_cast<size_t>(pc)] * inv_h);
        const double bs = b_acc[static_cast<size_t>(pc)] * inv_b;
        const double bl = lp_acc[static_cast<size_t>(pc)] * inv_lp;
        const double bv = has_bass ? (stem_b_w * bs + (1.0 - stem_b_w) * bl) : bs;
        b_blend[static_cast<size_t>(pc)] = bv;
        bb_n += bv * bv;
    }
    const double inv_bb = (bb_n > 1e-12) ? (1.0 / std::sqrt(bb_n)) : 0.0;
    for (int pc = 0; pc < 12; ++pc) bc[static_cast<size_t>(pc)] = static_cast<float>(b_blend[static_cast<size_t>(pc)] * inv_bb);

    // Score all dictionary chord templates with key context + gentle vocabulary/neighbor tie-breakers
    const auto   dict = build_chord_dictionary();
    const size_t n_st = dict.size();
    const bool   has_key = existing_harmony.analyzed && existing_harmony.key.tonic_pc >= 0;
    const uint16_t smask = has_key ? scale_mode_pitch_mask(existing_harmony.key.tonic_pc, existing_harmony.key.mode) : 0;
    const float    key_w = has_key ? (0.85f * std::clamp(existing_harmony.key.confidence, 0.45f, 1.0f)) : 0.0f;

    // Gentle positive-only bonus for chords already in the song's recurring palette (never suppresses unique chords!)
    std::vector<bool> in_song_vocab(n_st, false);
    if (existing_harmony.chords.size() >= 4) {
        for (const auto& c : existing_harmony.chords) {
            if (c.root_pc < 0) continue;
            for (size_t s = 1; s < n_st; ++s) {
                if (dict[s].root_pc == c.root_pc && dict[s].quality == c.quality) {
                    in_song_vocab[s] = true;
                    break;
                }
            }
        }
    }

    size_t best_s     = 1;
    float  best_score = -1e30f;
    for (size_t s = 1; s < n_st; ++s) {
        const auto& st = dict[s];
        float dot = 0.0f, non_chord = 0.0f;
        for (int pc = 0; pc < 12; ++pc) {
            const float v = hc[static_cast<size_t>(pc)];
            dot += v * st.tmpl[static_cast<size_t>(pc)];
            if ((st.mask & (1u << pc)) == 0) non_chord += v;
        }
        const float nc_avg    = non_chord / static_cast<float>(std::max(1, 12 - st.n_tones));
        const float bass_root = bc[static_cast<size_t>(st.root_pc)];
        const float bass_3rd  = (st.third_pc >= 0) ? bc[static_cast<size_t>(st.third_pc)] : 0.0f;
        const float bass_term = bconf * (0.28f * bass_root + 0.09f * std::max(0.0f, bass_3rd - bass_root));

        float ext_pen = 0.0f;
        if (st.ext_pc >= 0) {
            const float ext_v = hc[static_cast<size_t>(st.ext_pc)];
            if (st.is_sus) {
                const float best3 = std::max(hc[static_cast<size_t>((st.root_pc + 3) % 12)],
                                             hc[static_cast<size_t>((st.root_pc + 4) % 12)]);
                if (ext_v < 0.28f || ext_v < best3 + 0.08f) ext_pen -= 0.085f;
            } else if (ext_v < 0.24f) {
                ext_pen -= (0.24f - ext_v) * 0.45f;
            }
        }

        float k_bonus = 0.0f;
        if (has_key) {
            const bool root_in = (smask & (1u << st.root_pc)) != 0;
            int out_tones = 0;
            for (int pc = 0; pc < 12; ++pc) {
                if ((st.mask & (1u << pc)) && ((smask & (1u << pc)) == 0)) ++out_tones;
            }
            if (root_in && out_tones == 0) {
                if (st.is_triad) k_bonus = +0.110f * key_w;
                else if (st.quality == "7" || st.quality == "m7" || st.quality == "maj7" || st.quality == "dim")
                    k_bonus = +0.090f * key_w;
                else
                    k_bonus = +0.025f * key_w;
            } else if (out_tones == 1) {
                const int rel = (st.root_pc - existing_harmony.key.tonic_pc + 12) % 12;
                const bool common_borrowed =
                    (rel == 7 && !st.is_minor) || (rel == 10 && !st.is_minor) ||
                    (rel == 5 && st.is_minor)  || (rel == 2 && !st.is_minor)  ||
                    (rel == 4 && !st.is_minor) || (rel == 8 && !st.is_minor);
                k_bonus = (common_borrowed ? -0.025f : -0.085f) * key_w;
            } else {
                k_bonus = -0.185f * key_w;
            }
        }

        float nbr_bonus = in_song_vocab[s] ? 0.025f : 0.0f;
        auto add_motion = [&](int other_r) {
            if (other_r < 0) return;
            const int d = (st.root_pc - other_r + 12) % 12;
            if (d == 5 || d == 7) nbr_bonus += 0.015f;
            else if (d == 2 || d == 10 || d == 3 || d == 4 || d == 8 || d == 9) nbr_bonus += 0.010f;
        };
        add_motion(prev_root_pc);
        add_motion(next_root_pc);

        const float score = dot + bass_term - 0.55f * nc_avg + st.prior + ext_pen + k_bonus + nbr_bonus;
        if (score > best_score) {
            best_score = score;
            best_s     = s;
        }
    }

    const auto& st = dict[best_s];
    int bass_pc = st.root_pc;
    if (bconf >= 0.48f) {
        int   best_b  = st.root_pc;
        float best_bv = bc[static_cast<size_t>(st.root_pc)];
        for (int pc = 0; pc < 12; ++pc) {
            if ((st.mask & (1u << pc)) && bc[static_cast<size_t>(pc)] > best_bv) {
                best_bv = bc[static_cast<size_t>(pc)];
                best_b  = pc;
            }
        }
        if (best_b != st.root_pc && best_bv > 0.68f &&
            best_bv > 1.85f * std::max(0.05f, bc[static_cast<size_t>(st.root_pc)])) {
            bass_pc = best_b;
        }
    }

    float conf = 0.0f;
    for (int pc = 0; pc < 12; ++pc) conf += hc[static_cast<size_t>(pc)] * st.tmpl[static_cast<size_t>(pc)];
    conf = std::clamp(conf + 0.18f * bconf * bc[static_cast<size_t>(st.root_pc)], 0.0f, 1.0f);

    out.root_pc    = st.root_pc;
    out.quality    = st.quality;
    out.bass_pc    = bass_pc;
    out.confidence = conf;
    return out;
}

bool resize_chord_edge(
    std::vector<ChordEvent>& chords,
    ChordEdgeKind            edge_kind,
    int                      idx,
    double                   new_time_sec,
    double                   max_dur_sec,
    double                   min_dur_sec) {
    if (chords.empty() || edge_kind == ChordEdgeKind::None) return false;
    const double min_d = std::max(0.05, min_dur_sec);

    if (edge_kind == ChordEdgeKind::SharedBoundary) {
        if (idx < 0 || idx + 1 >= static_cast<int>(chords.size())) return false;
        auto& left  = chords[static_cast<size_t>(idx)];
        auto& right = chords[static_cast<size_t>(idx + 1)];
        const double lo = left.start_sec + min_d;
        const double hi = right.end_sec - min_d;
        if (hi < lo) return false;
        const double t = std::clamp(new_time_sec, lo, hi);
        if (std::abs(left.end_sec - t) < 1e-6 && std::abs(right.start_sec - t) < 1e-6) return false;
        left.end_sec      = t;
        right.start_sec   = t;
        left.user_edited  = true;
        right.user_edited = true;
        return true;
    }
    if (edge_kind == ChordEdgeKind::FirstStart) {
        auto& first = chords.front();
        const double hi = first.end_sec - min_d;
        if (hi < 0.0) return false;
        const double t = std::clamp(new_time_sec, 0.0, hi);
        if (std::abs(first.start_sec - t) < 1e-6) return false;
        first.start_sec   = t;
        first.user_edited = true;
        return true;
    }
    if (edge_kind == ChordEdgeKind::LastEnd) {
        auto& last = chords.back();
        const double lo = last.start_sec + min_d;
        const double hi = std::max(lo, max_dur_sec);
        const double t  = std::clamp(new_time_sec, lo, hi);
        if (std::abs(last.end_sec - t) < 1e-6) return false;
        last.end_sec     = t;
        last.user_edited = true;
        return true;
    }
    return false;
}

bool split_chord_in_half(
    std::vector<ChordEvent>& chords,
    int                      idx,
    const BeatGrid*          beat_grid,
    double                   min_dur_sec) {
    if (idx < 0 || idx >= static_cast<int>(chords.size())) return false;
    const double min_d = std::max(0.05, min_dur_sec);
    const ChordEvent orig = chords[static_cast<size_t>(idx)];
    const double span = orig.end_sec - orig.start_sec;
    if (span < 2.0 * min_d) return false;

    double mid = 0.5 * (orig.start_sec + orig.end_sec);
    if (beat_grid != nullptr && !beat_grid->beats_sec.empty()) {
        // Snap split point to a beat if one sits right near the midpoint (handles live tempo drift in 4/4 & 6/8 bars)
        const double tol = 0.12 * span;
        double best_b = mid;
        double best_d = tol + 1.0;
        auto it = std::lower_bound(beat_grid->beats_sec.begin(), beat_grid->beats_sec.end(), mid - tol);
        for (; it != beat_grid->beats_sec.end() && *it <= mid + tol; ++it) {
            const double bt = *it;
            if (bt >= orig.start_sec + min_d && bt <= orig.end_sec - min_d) {
                const double d = std::abs(bt - mid);
                if (d < best_d) { best_d = d; best_b = bt; }
            }
        }
        if (best_d <= tol) mid = best_b;
    }

    ChordEvent left  = orig;
    ChordEvent right = orig;
    left.end_sec      = mid;
    right.start_sec   = mid;
    left.user_edited  = true;
    right.user_edited = true;

    chords[static_cast<size_t>(idx)] = std::move(left);
    chords.insert(chords.begin() + idx + 1, std::move(right));
    return true;
}

bool clear_chord_to_no_chord(std::vector<ChordEvent>& chords, int idx) {
    if (idx < 0 || idx >= static_cast<int>(chords.size())) return false;
    auto& ch = chords[static_cast<size_t>(idx)];
    if (ch.root_pc < 0 && ch.quality.empty() && ch.bass_pc < 0) return false;
    ch.root_pc     = -1;
    ch.quality.clear();
    ch.bass_pc     = -1;
    ch.confidence  = 1.0f;
    ch.user_edited = true;
    return true;
}

int find_chord_index_at(const std::vector<ChordEvent>& chords, double t_sec) {
    if (chords.empty()) return -1;
    // Slight forward bias (+50 us ~ 2 samples) guarantees that seeking to an exact chord boundary
    // always resolves to the chord starting at that border rather than the preceding block.
    const double q = t_sec + 5e-5;
    auto it = std::upper_bound(chords.begin(), chords.end(), q,
                               [](double val, const ChordEvent& c) { return val < c.start_sec; });
    if (it != chords.begin()) {
        const size_t idx = static_cast<size_t>((it - chords.begin()) - 1);
        if (q >= chords[idx].start_sec && q < chords[idx].end_sec) {
            return static_cast<int>(idx);
        }
    }
    // Handle exact end-of-song boundary cleanly
    const auto& last = chords.back();
    if (t_sec >= last.start_sec - 5e-5 && t_sec <= last.end_sec + 5e-5) {
        return static_cast<int>(chords.size()) - 1;
    }
    return -1;
}

const ChordEvent* find_chord_at(const std::vector<ChordEvent>& chords, double t_sec) {
    const int idx = find_chord_index_at(chords, t_sec);
    return (idx >= 0) ? &chords[static_cast<size_t>(idx)] : nullptr;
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

    const auto& spec = guitar_tuning_spec(tuning);
    const int root   = ((chord.root_pc + transpose_semi) % 12 + 12) % 12;
    const int bass   = (chord.bass_pc >= 0) ? (((chord.bass_pc + transpose_semi) % 12 + 12) % 12) : root;

    // Thread-safe O(1) memoization cache keyed by (root, bass, tuning, quality) -> eliminates 7,290-iter 6-loop solver on UI frames!
    uint64_t cache_key = 14695981039346656037ULL;
    auto mix_k = [&](uint64_t v) { cache_key ^= v; cache_key *= 1099511628211ULL; };
    mix_k(static_cast<uint64_t>(root));
    mix_k(static_cast<uint64_t>(bass));
    mix_k(static_cast<uint64_t>(tuning));
    for (char qc : chord.quality) mix_k(static_cast<unsigned char>(qc));
    static std::mutex                                       voicing_mu;
    static std::unordered_map<uint64_t, std::array<int, 6>> voicing_cache;
    {
        std::lock_guard<std::mutex> lk(voicing_mu);
        auto it = voicing_cache.find(cache_key);
        if (it != voicing_cache.end()) return it->second;
    }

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
    if (curated.has_value()) {
        std::lock_guard<std::mutex> lk(voicing_mu);
        voicing_cache[cache_key] = *curated;
        return *curated;
    }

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
    {
        std::lock_guard<std::mutex> lk(voicing_mu);
        voicing_cache[cache_key] = frets;
    }
    return frets;
}

namespace {

bool eval_guitar_setup_candidate(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi,
    int                     capo,
    GuitarTuning            tuning,
    double&                 out_raw_score,
    int&                    out_open_pct) {
    out_raw_score = 0.0;
    out_open_pct  = 0;
    if (!harmony.analyzed || harmony.chords.empty()) return false;

    const auto& spec  = guitar_tuning_spec(tuning);
    const bool open_t = is_open_chord_tuning(tuning);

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

    const int eff_tr = transpose_semi - capo;
    double sum_w     = 0.0;
    double sum_score = 0.0;
    double sum_open  = 0.0;

    for (const auto& ch : harmony.chords) {
        if (ch.root_pc < 0) continue;
        const double w   = std::max(0.15, ch.end_sec - ch.start_sec);
        const int pr     = ((ch.root_pc + eff_tr) % 12 + 12) % 12;
        const auto frets = guitar_voicing_for_chord(ch, eff_tr, tuning);
        bool open_easy   = false;
        const double sc  = eval_voicing(frets, pr, ch.quality, open_easy);
        sum_w     += w;
        sum_score += w * sc;
        if (open_easy) sum_open += w;
    }
    if (sum_w <= 1e-6) return false;

    double avg_sc = sum_score / sum_w;
    if (is_open_guitar_key(harmony.key.tonic_pc + eff_tr, harmony.key.mode)) {
        avg_sc += 0.07;
    }
    out_raw_score = avg_sc;
    out_open_pct  = static_cast<int>(std::lround(100.0 * sum_open / sum_w));
    return true;
}

double capo_ergonomic_penalty(int capo) {
    return (capo <= 5)
               ? (0.018 * static_cast<double>(capo))
               : (0.090 + 0.045 * static_cast<double>(capo - 5));
}

} // namespace

GuitarCapoSuggestion suggest_guitar_capo(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi,
    int                     max_capo_fret,
    GuitarTuning            tuning) {
    GuitarCapoSuggestion res;
    if (!harmony.analyzed || harmony.chords.empty()) return res;

    const auto& spec = guitar_tuning_spec(tuning);
    const int max_c  = std::clamp(max_capo_fret, 0, 11);

    struct CandEval {
        int    capo     = 0;
        double score    = 0.0;
        int    open_pct = 0;
    };

    std::vector<CandEval> evals;
    evals.reserve(static_cast<size_t>(max_c + 1));

    for (int capo = 0; capo <= max_c; ++capo) {
        double raw_sc = 0.0;
        int pct       = 0;
        if (!eval_guitar_setup_candidate(harmony, transpose_semi, capo, tuning, raw_sc, pct)) return res;
        evals.push_back({capo, raw_sc - capo_ergonomic_penalty(capo), pct});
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

GuitarSetupSuggestion suggest_guitar_setup(
    const HarmonicAnalysis& harmony,
    int                     transpose_semi,
    int                     max_capo_fret) {
    GuitarSetupSuggestion res;
    if (!harmony.analyzed || harmony.chords.empty()) return res;

    double std0_sc = 0.0;
    int std0_open  = 0;
    if (!eval_guitar_setup_candidate(harmony, transpose_semi, 0, GuitarTuning::Standard, std0_sc, std0_open)) {
        return res;
    }

    res.tuning              = GuitarTuning::Standard;
    res.capo_fret           = 0;
    res.open_pct_at_default = std0_open;
    res.open_pct_at_setup   = std0_open;
    res.played_key_label    = harmony.key.label(transpose_semi);
    res.recommended         = false;

    // 1. Best Standard + Capo (1..max_capo_fret)
    const int max_c      = std::clamp(max_capo_fret, 0, 11);
    bool has_capo_cand   = false;
    int best_capo        = 0;
    double best_capo_sc  = std0_sc;
    int best_capo_open   = std0_open;
    for (int capo = 1; capo <= max_c; ++capo) {
        double raw_sc = 0.0;
        int pct       = 0;
        if (!eval_guitar_setup_candidate(harmony, transpose_semi, capo, GuitarTuning::Standard, raw_sc, pct)) continue;
        const double sc = raw_sc - capo_ergonomic_penalty(capo);
        if (sc > best_capo_sc) {
            best_capo_sc   = sc;
            best_capo      = capo;
            best_capo_open = pct;
        }
    }
    if (best_capo > 0 && best_capo_sc > std0_sc + 0.12 && best_capo_open >= std0_open + 15) {
        has_capo_cand = true;
    }

    // 2. Practical alternate guitar tunings at Capo 0 (preferred only when they beat Standard+Capo cleanly)
    struct AltTuningCand {
        GuitarTuning tuning;
        double       retune_penalty;
    };
    static constexpr AltTuningCand kAltTunings[] = {
        {GuitarTuning::HalfStepDown, 0.085}, // Eb Standard (classic for Gb/F#/Ebm/Db/Bbm songs!)
        {GuitarTuning::FullStepDown, 0.105}, // D Standard
        {GuitarTuning::DropD,        0.075}, // Drop D (quick single-string drop for heavy D-centered songs)
    };

    bool has_alt_cand      = false;
    GuitarTuning best_alt  = GuitarTuning::Standard;
    double best_alt_sc     = std0_sc;
    int best_alt_open      = std0_open;
    for (const auto& cand : kAltTunings) {
        double raw_sc = 0.0;
        int pct       = 0;
        if (!eval_guitar_setup_candidate(harmony, transpose_semi, 0, cand.tuning, raw_sc, pct)) continue;
        const double sc = raw_sc - cand.retune_penalty;
        if (sc > std0_sc + 0.14 && pct >= std0_open + 18 && sc > best_alt_sc) {
            has_alt_cand  = true;
            best_alt      = cand.tuning;
            best_alt_sc   = sc;
            best_alt_open = pct;
        }
    }

    // Choose between Standard+Capo and Alternate Tuning (favor Capo on close ties so player doesn't need to retune)
    if (has_alt_cand && (!has_capo_cand || best_alt_sc > best_capo_sc + 0.02)) {
        const auto& spec     = guitar_tuning_spec(best_alt);
        res.tuning           = best_alt;
        res.capo_fret        = 0;
        res.open_pct_at_setup = best_alt_open;
        res.played_key_label = harmony.key.label(transpose_semi + spec.shape_offset);
        res.recommended      = true;
    } else if (has_capo_cand) {
        res.tuning           = GuitarTuning::Standard;
        res.capo_fret        = best_capo;
        res.open_pct_at_setup = best_capo_open;
        res.played_key_label = harmony.key.label(transpose_semi - best_capo);
        res.recommended      = true;
    }

    return res;
}

double guitar_voicing_difficulty(const std::array<int, 6>& frets) {
    int first_s = -1, last_s = -1;
    int n_played = 0, n_open = 0, n_fretted = 0;
    int min_pos = 99, max_pos = 0;
    for (int s = 0; s < 6; ++s) {
        const int f = frets[static_cast<size_t>(s)];
        if (f < 0) continue;
        if (first_s < 0) first_s = s;
        last_s = s;
        ++n_played;
        if (f == 0) {
            ++n_open;
        } else {
            ++n_fretted;
            min_pos = std::min(min_pos, f);
            max_pos = std::max(max_pos, f);
        }
    }
    if (n_played == 0) return 10.0;
    if (n_fretted == 0) return 0.0; // All open strings!

    int n_inner_mute = 0;
    for (int s = first_s; s <= last_s; ++s) {
        if (frets[static_cast<size_t>(s)] < 0) ++n_inner_mute;
    }

    int barre_lo = 6, barre_hi = -1, n_at_min = 0;
    for (int s = 0; s < 6; ++s) {
        const int f = frets[static_cast<size_t>(s)];
        if (f > 0 && f == min_pos) {
            barre_lo = std::min(barre_lo, s);
            barre_hi = std::max(barre_hi, s);
            ++n_at_min;
        }
    }
    bool is_barre = false;
    if (n_open == 0 && barre_hi > barre_lo) {
        is_barre = true;
        for (int s = barre_lo; s <= barre_hi; ++s) {
            if (frets[static_cast<size_t>(s)] < min_pos) {
                is_barre = false;
                break;
            }
        }
    }
    const bool is_flat_barre = is_barre && (min_pos == max_pos);
    const int fingers        = is_barre ? (1 + (n_fretted - n_at_min)) : n_fretted;
    const int span           = std::max(0, max_pos - min_pos);

    double diff = static_cast<double>(fingers) * 0.55;
    if (is_flat_barre) diff += 0.65;
    else if (is_barre) diff += 2.40;
    if (min_pos > 1) diff += static_cast<double>(min_pos - 1) * 0.30;
    if (max_pos > 4) diff += static_cast<double>(max_pos - 4) * 0.35;
    if (span >= 3)   diff += static_cast<double>(span - 2) * 0.70;
    diff += static_cast<double>(n_inner_mute) * 1.40;
    diff -= static_cast<double>(std::min(n_open, 3)) * 0.35;
    return std::max(0.0, diff);
}

ChordEvent simplify_chord_for_guitar(
    const ChordEvent&     chord,
    int                   transpose_semi,
    int                   capo_fret,
    GuitarTuning          tuning,
    const KeyScaleResult* key_hint,
    bool*                 changed_out) {
    if (changed_out) *changed_out = false;
    if (chord.root_pc < 0) return chord;

    const int capo     = std::clamp(capo_fret, 0, 11);
    const int eff_tr   = transpose_semi - capo;
    const auto cur_fr  = guitar_voicing_for_chord(chord, eff_tr, tuning);
    const double cur_d = guitar_voicing_difficulty(cur_fr);
    const bool has_slash = (chord.bass_pc >= 0 && chord.bass_pc != chord.root_pc);

    // Quality complexity penalty (encourages clean pop/folk triads over dense 6/m6/dim7/m7b5/sus extensions)
    auto qual_complexity = [](const std::string& q) -> double {
        if (q == "" || q == "m") return 0.0;
        if (q == "7" || q == "m7" || q == "maj7") return 0.25;
        if (q == "sus2" || q == "sus4") return 0.40;
        if (q == "5") return 0.50;
        if (q == "6" || q == "m6") return 0.75;
        return 0.90; // dim, dim7, m7b5, aug
    };

    const uint16_t scale_mask = key_hint
                                    ? scale_mode_pitch_mask(key_hint->tonic_pc, key_hint->mode)
                                    : static_cast<uint16_t>(0x0FFFu);

    struct Cand {
        int         root_pc;
        std::string quality;
        int         bass_pc;
        double      faithfulness; // 0..1 musical fidelity to original chord
    };

    std::vector<Cand> cands;
    auto add_cand = [&](int rpc, const std::string& q, int bpc, double faith) {
        rpc = ((rpc % 12) + 12) % 12;
        bpc = ((bpc % 12) + 12) % 12;
        if (rpc == chord.root_pc && q == chord.quality && bpc == (chord.bass_pc >= 0 ? chord.bass_pc : chord.root_pc)) {
            return;
        }
        for (const auto& ex : cands) {
            if (ex.root_pc == rpc && ex.quality == q && ex.bass_pc == bpc) return;
        }
        cands.push_back({rpc, q, bpc, faith});
    };

    const int r = chord.root_pc;
    const std::string& q = chord.quality;

    // 1. Drop slash bass first (keeps exact chord quality with root in bass)
    if (has_slash) {
        add_cand(r, q, r, 0.96);
    }

    // 2. Musically fitting harmonic simplifications & enharmonic equivalents
    if (q == "6") {
        // C6 = {C, E, G, A} -> C major triad, or Am7 (exact same 4 notes!), or Am
        add_cand(r, "", r, 0.96);
        add_cand(r + 9, "m7", r + 9, 0.93);
        add_cand(r + 9, "m", r + 9, 0.86);
        add_cand(r, "maj7", r, 0.85);
        add_cand(r, "5", r, 0.72);
    } else if (q == "m6") {
        // Am6 = {A, C, E, F#} -> Am triad or Am7
        add_cand(r, "m", r, 0.96);
        add_cand(r, "m7", r, 0.88);
        add_cand(r, "5", r, 0.72);
    } else if (q == "7") {
        add_cand(r, "", r, 0.94);
        add_cand(r, "5", r, 0.72);
    } else if (q == "maj7") {
        add_cand(r, "", r, 0.95);
        add_cand(r + 4, "m", r + 4, 0.83); // Upper triad (e.g. Bbmaj7 -> Dm)
        add_cand(r, "5", r, 0.70);
    } else if (q == "m7") {
        add_cand(r, "m", r, 0.95);
        add_cand(r + 3, "", r + 3, 0.84); // Relative major upper triad (e.g. F#m7 -> A, Bm7 -> D)
        add_cand(r, "5", r, 0.70);
    } else if (q == "sus4" || q == "sus2") {
        add_cand(r, "", r, 0.94);
        add_cand(r, "5", r, 0.86);
        // If minor 3rd is in the song's scale and major 3rd isn't, minor triad fits better than major!
        const bool min3_in = (scale_mask & (1u << ((r + 3) % 12))) != 0;
        const bool maj3_in = (scale_mask & (1u << ((r + 4) % 12))) != 0;
        if (min3_in && !maj3_in) {
            add_cand(r, "m", r, 0.95);
        }
    } else if (q == "m7b5") {
        // Bm7b5 = {B, D, F, A} -> Dm exact upper triad!
        add_cand(r + 3, "m", r + 3, 0.93);
        add_cand(r, "m", r, 0.86);
        add_cand(r, "dim", r, 0.84);
    } else if (q == "dim" || q == "dim7") {
        // G#dim = {G#, B, D} is the upper triad of E7 (V7)
        add_cand(r + 8, "7", r + 8, 0.91);
        add_cand(r, "m", r, 0.87);
        if (q == "dim7") add_cand(r + 3, "m", r + 3, 0.85);
        add_cand(r, "5", r, 0.70);
    } else if (q == "aug") {
        add_cand(r, "", r, 0.93);
        add_cand(r, "5", r, 0.72);
    } else if (q == "") {
        // Hard barre Major triads (e.g. F -> open Fmaj7, B -> open B7, or power chord fallback)
        if (cur_d >= 2.8) {
            add_cand(r, "maj7", r, 0.92);
            add_cand(r, "7", r, 0.88);
            add_cand(r, "sus2", r, 0.87);
            add_cand(r, "5", r, 0.78);
        }
    } else if (q == "m") {
        // Hard barre Minor triads (e.g. Bm -> open Bm7, F#m -> open A or F#5)
        if (cur_d >= 2.8) {
            add_cand(r, "m7", r, 0.93);
            add_cand(r + 3, "", r + 3, 0.82); // Relative major (only if much easier & diatonic)
            add_cand(r, "5", r, 0.78);
        }
    }

    // Current baseline cost combines physical difficulty + extension/slash clutter
    const double cur_cost = cur_d + qual_complexity(q) + (has_slash ? 0.55 : 0.0);

    const Cand* best      = nullptr;
    double      best_cost = cur_cost - 0.35; // Must yield a meaningful simplification!

    for (const auto& c : cands) {
        ChordEvent tmp = chord;
        tmp.root_pc    = c.root_pc;
        tmp.quality    = c.quality;
        tmp.bass_pc    = c.bass_pc;
        const auto fr  = guitar_voicing_for_chord(tmp, eff_tr, tuning);
        const double d = guitar_voicing_difficulty(fr);

        // Never downgrade to a chord that is physically harder than the original (unless both are easy open chords <= 1.35
        // and we are cleaning up slash/sus/extension clutter)
        if (d > cur_d + 0.15 && d > 1.35) continue;
        // Never downgrade a simple open chord to a power chord
        if (c.quality == "5" && cur_d < 2.6 && !has_slash) continue;

        // Gentle bonus when all tones of candidate stay diatonic to song's detected key,
        // and strong preference to keep the original root when a comfortable same-root voicing exists!
        const uint16_t cm       = chord_pitch_mask(tmp, 0);
        const bool diatonic     = ((cm & scale_mask) == cm);
        const double faith_pen  = (1.0 - c.faithfulness) * 4.2;
        const double root_pen   = (c.root_pc != chord.root_pc) ? 1.15 : 0.0;
        const double cost       = d + qual_complexity(c.quality) + faith_pen + root_pen - (diatonic ? 0.12 : 0.0);

        if (cost < best_cost) {
            best_cost = cost;
            best      = &c;
        }
    }

    if (!best) return chord;

    ChordEvent out  = chord;
    out.root_pc     = best->root_pc;
    out.quality     = best->quality;
    out.bass_pc     = best->bass_pc;
    out.user_edited = true;
    if (changed_out) *changed_out = true;
    return out;
}

int simplify_all_chords_for_guitar(
    HarmonicAnalysis& harmony,
    int               transpose_semi,
    int               capo_fret,
    GuitarTuning      tuning) {
    if (!harmony.analyzed || harmony.chords.empty()) return 0;
    int changed_count = 0;
    for (auto& ch : harmony.chords) {
        if (ch.root_pc < 0) continue;
        // Skip chords that are already easy open triads / open 7ths without slash bass
        const int eff_tr = transpose_semi - std::clamp(capo_fret, 0, 11);
        const double d   = guitar_voicing_difficulty(guitar_voicing_for_chord(ch, eff_tr, tuning));
        const bool is_simple_q = (ch.quality == "" || ch.quality == "m" ||
                                  ch.quality == "7" || ch.quality == "m7" || ch.quality == "maj7");
        const bool has_slash   = (ch.bass_pc >= 0 && ch.bass_pc != ch.root_pc);
        if (is_simple_q && !has_slash && d <= 1.35) continue;

        bool changed = false;
        ChordEvent simp = simplify_chord_for_guitar(ch, transpose_semi, capo_fret, tuning, &harmony.key, &changed);
        if (changed) {
            ch = std::move(simp);
            ++changed_count;
        }
    }
    return changed_count;
}

void export_chord_chart(
    const std::filesystem::path& path,
    const HarmonicAnalysis&      harmony,
    const BeatGrid&              beat_grid,
    const std::string&           song_title,
    int                          transpose_semi,
    bool                         chordpro_fmt,
    int                          capo_fret,
    GuitarTuning                 tuning,
    bool                         roman_numerals) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path);
    if (!ofs) return;

    const auto& spec = guitar_tuning_spec(tuning);
    const int capo   = std::clamp(capo_fret, 0, 11);
    const int eff_tr = transpose_semi - capo + spec.shape_offset;

    auto format_chord_tok = [&](const ChordEvent* c) -> std::string {
        if (!c || c->root_pc < 0) return "N";
        if (!roman_numerals) return c->label(eff_tr);
        static const char* kMajDeg[12] = {"I","bII","II","bIII","III","IV","#IV","V","bVI","VI","bVII","VII"};
        static const char* kMinDeg[12] = {"i","bii","ii","biii","iii","iv","#iv","v","bvi","vi","bvii","vii"};
        const int rel = ((c->root_pc - harmony.key.tonic_pc) % 12 + 12) % 12;
        const bool is_min = (!c->quality.empty() && c->quality[0] == 'm' && c->quality.rfind("maj", 0) != 0) ||
                            c->quality == "dim" || c->quality == "dim7";
        std::string rn = is_min ? kMinDeg[rel] : kMajDeg[rel];
        if (c->quality == "dim")        rn += "o";
        else if (c->quality == "dim7")  rn += "o7";
        else if (c->quality == "m7b5")  rn += "ø7";
        else if (c->quality == "m7")    rn += "7";
        else if (c->quality == "m6")    rn += "6";
        else if (!c->quality.empty() && c->quality != "m") rn += c->quality;
        return rn;
    };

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
        if (roman_numerals) {
            ofs << "- **Notation:** Roman Numerals (relative to " << harmony.key.label(transpose_semi) << ")\n";
        }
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
            const std::string l1 = format_chord_tok(c1);
            const std::string l2 = (c2 && c2 != c1) ? format_chord_tok(c2) : "";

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

std::vector<int> chord_synth_voicing_midi(
    const ChordEvent& chord,
    int               transpose_semi,
    float             prev_centroid) {
    std::vector<int> notes;
    if (chord.root_pc < 0) return notes;

    const int root = ((chord.root_pc + transpose_semi) % 12 + 12) % 12;
    const int bass = (chord.bass_pc >= 0) ? (((chord.bass_pc + transpose_semi) % 12 + 12) % 12) : root;
    const uint16_t mask = chord_pitch_mask(chord, transpose_semi);

    // 1. Deep, clear bass root/inversion note in E2..D#3 (MIDI 40..51)
    int bass_midi = 36 + bass;
    if (bass_midi < 40) bass_midi += 12;
    notes.push_back(bass_midi);

    // 2. Collect distinct chord pitch classes and voice smoothly around prev_centroid (MIDI ~60..66)
    std::vector<int> pcs;
    pcs.push_back(root);
    for (int offset = 1; offset < 12; ++offset) {
        const int pc = (root + offset) % 12;
        if (mask & (1u << pc)) pcs.push_back(pc);
    }

    // Evaluate 3 inversions/octaves for upper voicing and pick the one closest to prev_centroid
    std::vector<int> best_upper;
    float best_cost = 1e9f;
    for (int base_oct : {48, 52, 56, 60}) {
        std::vector<int> cand;
        cand.reserve(pcs.size());
        float sum = 0.0f;
        for (int pc : pcs) {
            int m = base_oct + ((pc - (base_oct % 12) + 12) % 12);
            while (m < 53) m += 12;
            while (m > 74) m -= 12;
            cand.push_back(m);
            sum += static_cast<float>(m);
        }
        std::sort(cand.begin(), cand.end());
        const float cen  = cand.empty() ? prev_centroid : (sum / static_cast<float>(cand.size()));
        const float cost = std::abs(cen - prev_centroid) + 0.15f * std::abs(cen - 62.5f);
        if (cost < best_cost) {
            best_cost  = cost;
            best_upper = std::move(cand);
        }
    }
    for (int m : best_upper) notes.push_back(m);
    // Add gentle upper-octave root reinforcement (MIDI 67..79) when voicing has <= 4 notes
    // so chords have crisp mid-range harmonic definition for both auditioning and ACE-Step FSQ conditioning.
    if (notes.size() <= 4) {
        int hi_root = 67 + ((root - (67 % 12) + 12) % 12);
        if (hi_root > 79) hi_root -= 12;
        if (std::find(notes.begin(), notes.end(), hi_root) == notes.end()) {
            notes.push_back(hi_root);
        }
    }
    return notes;
}

StereoBuffer synthesize_chords_track(
    const HarmonicAnalysis&  harmony,
    const BeatGrid&          beat_grid,
    double                   duration_sec,
    int                      sample_rate,
    const ChordSynthOptions& opts) {
    StereoBuffer out;
    const int sr = (sample_rate > 0) ? sample_rate : 44100;
    out.sample_rate = sr;
    const size_t total_frames = static_cast<size_t>(std::max<int64_t>(0, std::llround(std::max(0.0, duration_sec) * sr)));
    out.left.assign(total_frames, 0.0f);
    out.right.assign(total_frames, 0.0f);
    if (total_frames == 0 || harmony.chords.empty()) return out;

    // Pre-build beat pulse envelope (subtle musical re-articulation on beats & stronger accent on downbeats)
    std::vector<float> beat_env(total_frames, 1.0f);
    if (opts.beat_pulse && !beat_grid.beats_sec.empty()) {
        std::vector<std::pair<size_t, bool>> beats;
        beats.reserve(beat_grid.beats_sec.size());
        for (double bt : beat_grid.beats_sec) {
            if (bt < -0.02 || bt >= duration_sec) continue;
            bool is_db = false;
            for (double db : beat_grid.downbeats_sec) {
                if (std::abs(db - bt) <= 0.045) { is_db = true; break; }
            }
            const size_t f = static_cast<size_t>(std::max<int64_t>(0, std::llround(bt * sr)));
            if (f < total_frames) beats.push_back({f, is_db});
        }
        std::sort(beats.begin(), beats.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const float atk_s   = 0.008f; // 8 ms smooth attack
        const float atk_inv = 1.0f / std::max(1.0f, atk_s * static_cast<float>(sr));
        const float inv_sr  = 1.0f / static_cast<float>(sr);
        for (size_t bi = 0; bi < beats.size(); ++bi) {
            const size_t f0 = beats[bi].first;
            const size_t f1 = std::min(total_frames, (bi + 1 < beats.size()) ? beats[bi + 1].first : total_frames);
            const bool is_db = beats[bi].second;
            const float peak_mul = is_db ? 1.24f : 1.00f;
            const float sus_mul  = is_db ? 0.42f : 0.38f;
            const float dec_rate = is_db ? 4.6f : 5.2f;
            const float dec_step = std::exp(-dec_rate * inv_sr);
            const float span_mul = peak_mul - sus_mul;
            float decay = 1.0f;
            for (size_t f = f0; f < f1; ++f) {
                const float atk   = std::min(1.0f, static_cast<float>(f - f0) * atk_inv);
                const float pulse = sus_mul + span_mul * decay;
                beat_env[f]       = sus_mul + (pulse - sus_mul) * atk;
                decay *= dec_step;
            }
        }
    }

    // Exact algebraic odd harmonics from s1 = sin(p) (zero trig calls per sample via coupled phasor!)
    auto eval_wave_from_sin = [&](double s1) -> float {
        if (opts.waveform == ChordSynthWave::Sine) {
            return static_cast<float>(s1);
        }
        const double s2  = s1 * s1;
        const double s3  = s1 * (3.0 - 4.0 * s2);
        const double s5  = s1 * (5.0 + s2 * (-20.0 + 16.0 * s2));
        const double s7  = s1 * (7.0 + s2 * (-56.0 + s2 * (112.0 - 64.0 * s2)));
        const double tri = 0.81056947 * (s1 - (1.0 / 9.0) * s3 + (1.0 / 25.0) * s5 - (1.0 / 49.0) * s7);
        if (opts.waveform == ChordSynthWave::Triangle) {
            return static_cast<float>(tri);
        }
        return static_cast<float>(0.35 * s1 + 0.65 * tri);
    };

    // Precompute sequential voice-led MIDI voicings once (< 0.1 ms), then render chord spans in parallel!
    struct ChordSynthSpan {
        size_t           f0 = 0;
        size_t           f1 = 0;
        std::vector<int> notes;
    };
    std::vector<ChordSynthSpan> spans;
    spans.reserve(harmony.chords.size());
    float prev_centroid = 62.5f;
    for (const auto& ch : harmony.chords) {
        if (ch.root_pc < 0 || ch.end_sec <= ch.start_sec + 0.02) continue;
        const size_t f0 = static_cast<size_t>(std::clamp<int64_t>(std::llround(ch.start_sec * sr), 0, static_cast<int64_t>(total_frames)));
        const size_t f1 = static_cast<size_t>(std::clamp<int64_t>(std::llround(ch.end_sec * sr), 0, static_cast<int64_t>(total_frames)));
        if (f1 <= f0 + 4) continue;
        std::vector<int> notes = chord_synth_voicing_midi(ch, opts.transpose_semi, prev_centroid);
        if (notes.empty()) continue;
        if (notes.size() > 1) {
            float csum = 0.0f;
            for (size_t k = 1; k < notes.size(); ++k) csum += static_cast<float>(notes[k]);
            prev_centroid = csum / static_cast<float>(notes.size() - 1);
        }
        spans.push_back({f0, f1, std::move(notes)});
    }

    const double inv_sr     = 1.0 / static_cast<double>(sr);
    const size_t atk_f      = std::max<size_t>(1, static_cast<size_t>(std::llround(0.010 * sr))); // 10 ms chord attack
    const size_t rel_f      = std::max<size_t>(1, static_cast<size_t>(std::llround(0.022 * sr))); // 22 ms smooth release
    constexpr double kTwoPi = 6.28318530717958647692;

    bool non_overlapping = true;
    for (size_t s = 1; s < spans.size(); ++s) {
        if (spans[s].f0 < spans[s - 1].f1) { non_overlapping = false; break; }
    }

    auto render_span = [&](size_t s_idx) {
        const auto& sp       = spans[s_idx];
        const size_t f0      = sp.f0;
        const size_t f1      = sp.f1;
        const size_t n_notes = sp.notes.size();
        const float  norm    = 1.0f / std::sqrt(static_cast<float>(n_notes) + 0.6f);

        std::array<double, 12> osc_c{}, osc_s{}, osc_dc{}, osc_ds{};
        std::array<float, 12>  amp_l{}, amp_r{};
        const size_t cap_notes = std::min<size_t>(n_notes, 12);

        for (size_t k = 0; k < cap_notes; ++k) {
            const double hz   = 440.0 * std::pow(2.0, (static_cast<double>(sp.notes[k]) - 69.0) / 12.0);
            const double dphi = kTwoPi * hz * inv_sr;
            osc_c[k]  = 1.0;
            osc_s[k]  = 0.0;
            osc_dc[k] = std::cos(dphi);
            osc_ds[k] = std::sin(dphi);

            const float w = (k == 0) ? (1.12f * norm) : (0.88f * norm);
            float pan = 0.0f;
            if (k > 0 && cap_notes > 2) {
                const float u = static_cast<float>(k - 1) / static_cast<float>(cap_notes - 2);
                pan = (u - 0.5f) * 0.36f;
            }
            amp_l[k] = w * (1.0f - std::max(0.0f, pan));
            amp_r[k] = w * (1.0f + std::min(0.0f, pan));
        }

        const size_t span    = f1 - f0;
        const size_t eff_atk = std::min(atk_f, span / 3);
        const size_t eff_rel = std::min(rel_f, span / 3);
        const float  atk_den = (eff_atk > 0) ? (1.0f / static_cast<float>(eff_atk)) : 1.0f;
        const float  rel_den = (eff_rel > 0) ? (1.0f / static_cast<float>(eff_rel)) : 1.0f;

        for (size_t i = 0; i < span; ++i) {
            float env = beat_env[f0 + i];
            if (i < eff_atk) env *= static_cast<float>(i) * atk_den;
            if (i + eff_rel > span) env *= static_cast<float>(span - i) * rel_den;

            float sl = 0.0f, sr_v = 0.0f;
            for (size_t k = 0; k < cap_notes; ++k) {
                const float v = eval_wave_from_sin(osc_s[k]);
                const double nc = osc_c[k] * osc_dc[k] - osc_s[k] * osc_ds[k];
                const double ns = osc_s[k] * osc_dc[k] + osc_c[k] * osc_ds[k];
                osc_c[k] = nc;
                osc_s[k] = ns;
                sl   += v * amp_l[k];
                sr_v += v * amp_r[k];
            }
            if ((i & 4095u) == 4095u) {
                for (size_t k = 0; k < cap_notes; ++k) {
                    const double r2 = osc_c[k] * osc_c[k] + osc_s[k] * osc_s[k];
                    if (r2 > 0.0) {
                        const double inv_r = 1.5 - 0.5 * r2;
                        osc_c[k] *= inv_r;
                        osc_s[k] *= inv_r;
                    }
                }
            }
            out.left[f0 + i]  += sl * env;
            out.right[f0 + i] += sr_v * env;
        }
    };

    if (non_overlapping && spans.size() >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
        for (int64_t s = 0; s < static_cast<int64_t>(spans.size()); ++s) {
            render_span(static_cast<size_t>(s));
        }
    } else {
        for (size_t s = 0; s < spans.size(); ++s) {
            render_span(s);
        }
    }

    // Normalize cleanly to target RMS (default -16 dBFS) with soft headroom cap at 0.78 peak
    double sum_sq = 0.0;
    float  peak   = 0.0f;
    for (size_t i = 0; i < total_frames; ++i) {
        const float l = out.left[i];
        const float r = out.right[i];
        sum_sq += 0.5 * (static_cast<double>(l) * l + static_cast<double>(r) * r);
        peak    = std::max(peak, std::max(std::abs(l), std::abs(r)));
    }
    const double cur_rms = std::sqrt(sum_sq / static_cast<double>(total_frames));
    if (cur_rms > 1e-6 && peak > 1e-6f) {
        const double target_rms = std::pow(10.0, static_cast<double>(opts.target_rms_db) / 20.0);
        float scale = static_cast<float>(target_rms / cur_rms);
        if (peak * scale > 0.78f) scale = 0.78f / peak;
        for (size_t i = 0; i < total_frames; ++i) {
            out.left[i]  *= scale;
            out.right[i] *= scale;
        }
    }

    return out;
}

} // namespace stem
