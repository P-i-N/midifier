#include "core/sections.hpp"
#include "core/audio_io.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace stem {

namespace {

constexpr int kFeatDim = 24; // 12-bin chroma + 12 normalized per-stem RMS features

float cosine_sim(const std::array<float, kFeatDim>& a, const std::array<float, kFeatDim>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < kFeatDim; ++i) {
        dot += static_cast<double>(a[static_cast<size_t>(i)]) * b[static_cast<size_t>(i)];
        na  += static_cast<double>(a[static_cast<size_t>(i)]) * a[static_cast<size_t>(i)];
        nb  += static_cast<double>(b[static_cast<size_t>(i)]) * b[static_cast<size_t>(i)];
    }
    const double den = std::sqrt(na * nb);
    return (den > 1e-9) ? static_cast<float>(dot / den) : 0.0f;
}

} // namespace

std::vector<SongSection> detect_song_sections(
    const std::array<StereoBuffer, kNumStems>& stems,
    const StereoBuffer&                        fallback_mix,
    const BeatGrid&                            beat_grid) {
    // Build mono reference for chroma
    std::vector<float> ref_mono;
    int sr = 44100;
    if (!fallback_mix.empty()) {
        sr       = fallback_mix.sample_rate;
        ref_mono = stereo_to_mono(fallback_mix);
    } else {
        for (const auto& sb : stems) {
            if (!sb.empty()) {
                sr = sb.sample_rate;
                const auto m = stereo_to_mono(sb);
                if (ref_mono.size() < m.size()) ref_mono.resize(m.size(), 0.0f);
                for (size_t i = 0; i < m.size(); ++i) ref_mono[i] += m[i];
            }
        }
    }
    if (ref_mono.empty()) return {};

    const double dur_sec = static_cast<double>(ref_mono.size()) / static_cast<double>(sr);
    std::vector<double> bar_edges;
    if (beat_grid.downbeats_sec.size() >= 2) {
        if (beat_grid.downbeats_sec.front() > 0.25) bar_edges.push_back(0.0);
        for (double db : beat_grid.downbeats_sec) {
            if (db >= 0.0 && db < dur_sec - 0.15) {
                if (bar_edges.empty() || db > bar_edges.back() + 0.3) bar_edges.push_back(db);
            }
        }
    } else {
        for (double t = 0.0; t < dur_sec - 0.2; t += 2.0) bar_edges.push_back(t);
    }
    if (bar_edges.empty()) bar_edges.push_back(0.0);
    bar_edges.push_back(dur_sec);

    const int n_bars = static_cast<int>(bar_edges.size()) - 1;
    if (n_bars <= 2) {
        return {{0.0, dur_sec, "Section A", 0, false}};
    }

    // Compute CQT chroma + bar-pooled feature vectors
    const auto cqt    = compute_cqt(ref_mono, sr, 2048, 24, 6, 24);
    const auto chroma = compute_cqt_chroma(cqt, 1, 5, false);

    std::vector<std::array<float, kFeatDim>> feats(static_cast<size_t>(n_bars));
    std::vector<float> bar_energy(static_cast<size_t>(n_bars), 0.0f);
    std::vector<float> bar_vocal(static_cast<size_t>(n_bars), 0.0f);

    for (int b = 0; b < n_bars; ++b) {
        const double t0 = bar_edges[static_cast<size_t>(b)];
        const double t1 = bar_edges[static_cast<size_t>(b + 1)];
        const int f0 = std::clamp(static_cast<int>(std::floor(t0 * cqt.frame_rate_hz)), 0, std::max(0, cqt.n_frames - 1));
        const int f1 = std::clamp(static_cast<int>(std::ceil(t1 * cqt.frame_rate_hz)), f0 + 1, cqt.n_frames);

        std::array<double, 12> c_acc{};
        for (int f = f0; f < f1; ++f) {
            const float* cr = chroma.data() + static_cast<size_t>(f * 12);
            for (int pc = 0; pc < 12; ++pc) c_acc[static_cast<size_t>(pc)] += cr[pc];
        }
        double cn = 0.0;
        for (double v : c_acc) cn += v * v;
        cn = std::sqrt(std::max(1e-12, cn));
        for (int pc = 0; pc < 12; ++pc) feats[static_cast<size_t>(b)][static_cast<size_t>(pc)] = static_cast<float>(c_acc[static_cast<size_t>(pc)] / cn);

        // Per-stem bar RMS energy (gives huge structural signal: e.g. Chorus when Vocals+Drums+Guitars enter!)
        double tot_e = 0.0;
        for (int s = 0; s < kNumStems; ++s) {
            const auto& sb = stems[static_cast<size_t>(s)];
            if (sb.empty()) continue;
            const size_t i0 = std::min(sb.num_frames(), static_cast<size_t>(t0 * sb.sample_rate));
            const size_t i1 = std::min(sb.num_frames(), static_cast<size_t>(t1 * sb.sample_rate));
            double sq = 0.0;
            for (size_t i = i0; i < i1; ++i) sq += static_cast<double>(sb.left[i]) * sb.left[i];
            const float rms = (i1 > i0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(i1 - i0))) : 0.0f;
            feats[static_cast<size_t>(b)][static_cast<size_t>(12 + s)] = std::min(1.0f, rms * 3.5f);
            tot_e += rms;
            if (s == static_cast<int>(StemKind::Vocals)) bar_vocal[static_cast<size_t>(b)] = rms;
        }
        if (tot_e <= 1e-6) {
            const size_t i0 = std::min(ref_mono.size(), static_cast<size_t>(t0 * sr));
            const size_t i1 = std::min(ref_mono.size(), static_cast<size_t>(t1 * sr));
            double sq = 0.0;
            for (size_t i = i0; i < i1; ++i) sq += static_cast<double>(ref_mono[i]) * ref_mono[i];
            tot_e = (i1 > i0) ? std::sqrt(sq / static_cast<double>(i1 - i0)) : 0.0;
        }
        bar_energy[static_cast<size_t>(b)] = static_cast<float>(tot_e);
    }

    // Compute Bar-level Self-Similarity Matrix S[i, j]
    std::vector<float> ssm(static_cast<size_t>(n_bars * n_bars), 0.0f);
    for (int i = 0; i < n_bars; ++i) {
        for (int j = 0; j < n_bars; ++j) {
            ssm[static_cast<size_t>(i * n_bars + j)] = cosine_sim(feats[static_cast<size_t>(i)], feats[static_cast<size_t>(j)]);
        }
    }

    // Checkerboard Gaussian Novelty curve along diagonal
    const int L = std::clamp(n_bars / 8, 2, 6);
    std::vector<float> novelty(static_cast<size_t>(n_bars), 0.0f);
    for (int idx = L; idx <= n_bars - L; ++idx) {
        double score = 0.0, wsum = 0.0;
        for (int u = -L; u < L; ++u) {
            for (int v = -L; v < L; ++v) {
                const double dist2 = static_cast<double>(u * u + v * v) / static_cast<double>(L * L);
                const double g     = std::exp(-1.5 * dist2);
                const double sign  = ((u < 0) == (v < 0)) ? 1.0 : -1.0;
                score += sign * g * static_cast<double>(ssm[static_cast<size_t>((idx + u) * n_bars + (idx + v))]);
                wsum  += g;
            }
        }
        novelty[static_cast<size_t>(idx)] = static_cast<float>(std::max(0.0, score / std::max(1e-9, wsum)));
    }

    const float max_nov = *std::max_element(novelty.begin(), novelty.end());
    const float thresh  = std::max(0.035f, max_nov * 0.42f);
    const int   min_gap = (n_bars >= 16) ? 4 : 2;

    std::vector<int> bounds = {0};
    for (int i = min_gap; i <= n_bars - min_gap; ++i) {
        const float nv = novelty[static_cast<size_t>(i)];
        if (nv < thresh) continue;
        bool is_peak = true;
        for (int d = -min_gap + 1; d <= min_gap - 1; ++d) {
            if (i + d >= 0 && i + d < n_bars && novelty[static_cast<size_t>(i + d)] > nv) {
                is_peak = false;
                break;
            }
        }
        if (is_peak && (i - bounds.back()) >= min_gap) {
            bounds.push_back(i);
        }
    }
    bounds.push_back(n_bars);

    // Build section descriptors & cluster similar sections by mean feature cosine similarity
    struct SegInfo {
        int                        b0 = 0, b1 = 0;
        std::array<float, kFeatDim> mean_feat{};
        float                      mean_energy = 0.0f;
        float                      mean_vocal  = 0.0f;
        int                        cluster     = -1;
    };
    const int n_sec = static_cast<int>(bounds.size()) - 1;
    std::vector<SegInfo> segs(static_cast<size_t>(n_sec));
    for (int k = 0; k < n_sec; ++k) {
        auto& sg = segs[static_cast<size_t>(k)];
        sg.b0    = bounds[static_cast<size_t>(k)];
        sg.b1    = bounds[static_cast<size_t>(k + 1)];
        const int len = std::max(1, sg.b1 - sg.b0);
        for (int b = sg.b0; b < sg.b1; ++b) {
            for (int d = 0; d < kFeatDim; ++d) sg.mean_feat[static_cast<size_t>(d)] += feats[static_cast<size_t>(b)][static_cast<size_t>(d)];
            sg.mean_energy += bar_energy[static_cast<size_t>(b)];
            sg.mean_vocal  += bar_vocal[static_cast<size_t>(b)];
        }
        for (float& v : sg.mean_feat) v /= static_cast<float>(len);
        sg.mean_energy /= static_cast<float>(len);
        sg.mean_vocal  /= static_cast<float>(len);
    }

    int next_cluster = 0;
    std::vector<int> cluster_counts;
    std::vector<float> cluster_energy;
    for (int k = 0; k < n_sec; ++k) {
        int best_c = -1;
        float best_sim = 0.88f;
        for (int j = 0; j < k; ++j) {
            const float sim = cosine_sim(segs[static_cast<size_t>(k)].mean_feat, segs[static_cast<size_t>(j)].mean_feat);
            if (sim > best_sim) { best_sim = sim; best_c = segs[static_cast<size_t>(j)].cluster; }
        }
        if (best_c < 0) {
            best_c = next_cluster++;
            cluster_counts.push_back(0);
            cluster_energy.push_back(0.0f);
        }
        segs[static_cast<size_t>(k)].cluster = best_c;
        cluster_counts[static_cast<size_t>(best_c)]++;
        cluster_energy[static_cast<size_t>(best_c)] += segs[static_cast<size_t>(k)].mean_energy;
    }

    // Identify Chorus cluster (highest average energy among recurring clusters) and Verse cluster
    int chorus_c = -1, verse_c = -1;
    float best_ce = -1.0f;
    for (int c = 0; c < next_cluster; ++c) {
        if (cluster_counts[static_cast<size_t>(c)] >= 2) {
            const float avg_e = cluster_energy[static_cast<size_t>(c)] / static_cast<float>(cluster_counts[static_cast<size_t>(c)]);
            if (avg_e > best_ce) { best_ce = avg_e; chorus_c = c; }
        }
    }
    for (int c = 0; c < next_cluster; ++c) {
        if (c != chorus_c && cluster_counts[static_cast<size_t>(c)] >= 2) {
            verse_c = c;
            break;
        }
    }

    float max_e = 1e-6f, max_v = 1e-6f;
    for (const auto& sg : segs) { max_e = std::max(max_e, sg.mean_energy); max_v = std::max(max_v, sg.mean_vocal); }

    std::vector<SongSection> out;
    out.reserve(static_cast<size_t>(n_sec));
    int chorus_num = 0, verse_num = 0, bridge_num = 0, part_letter = 0;

    for (int k = 0; k < n_sec; ++k) {
        const auto& sg = segs[static_cast<size_t>(k)];
        std::string lbl;
        int col_idx = sg.cluster % 6;

        if (n_sec >= 3 && k == 0 && sg.mean_energy < 0.72f * max_e && sg.cluster != chorus_c) {
            lbl = "Intro"; col_idx = 0;
        } else if (n_sec >= 3 && k == n_sec - 1 && sg.mean_energy < 0.72f * max_e && sg.cluster != chorus_c) {
            lbl = "Outro"; col_idx = 5;
        } else if (sg.cluster == chorus_c && chorus_c >= 0) {
            lbl = "Chorus " + std::to_string(++chorus_num); col_idx = 2;
        } else if (sg.cluster == verse_c && verse_c >= 0) {
            lbl = "Verse " + std::to_string(++verse_num); col_idx = 1;
        } else if (max_v > 0.03f && sg.mean_vocal < 0.25f * max_v && sg.mean_energy > 0.55f * max_e) {
            lbl = "Solo / Inst"; col_idx = 3;
        } else if (k > 0 && k < n_sec - 1 && cluster_counts[static_cast<size_t>(sg.cluster)] == 1 && n_sec >= 4) {
            lbl = (bridge_num++ == 0) ? "Bridge" : ("Bridge " + std::to_string(bridge_num));
            col_idx = 4;
        } else {
            lbl = std::string("Part ") + static_cast<char>('A' + (part_letter++ % 26));
        }

        out.push_back({
            bar_edges[static_cast<size_t>(sg.b0)],
            bar_edges[static_cast<size_t>(sg.b1)],
            lbl,
            col_idx,
            false,
        });
    }
    return out;
}

} // namespace stem
