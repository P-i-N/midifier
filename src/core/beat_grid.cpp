#include "core/beat_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace stem {

namespace {

constexpr double kPi = 3.14159265358979323846;

double sigmoid64(double x) {
    const double c = std::clamp(x, -60.0, 60.0);
    return 1.0 / (1.0 + std::exp(-c));
}

double vector_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t mid = vals.size() / 2;
    if (vals.size() % 2 == 1) return vals[mid];
    return 0.5 * (vals[mid - 1] + vals[mid]);
}

double weighted_median(const std::vector<double>& vals, const std::vector<double>& weights) {
    if (vals.empty()) return 0.0;
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(vals.size());
    double total_w = 0.0;
    for (size_t i = 0; i < vals.size(); ++i) {
        const double w = (i < weights.size()) ? std::max(0.0, weights[i]) : 1.0;
        pairs.push_back({vals[i], w});
        total_w += w;
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (total_w <= 1e-12) {
        return pairs[pairs.size() / 2].first;
    }
    double acc = 0.0;
    for (const auto& [v, w] : pairs) {
        acc += w;
        if (acc >= 0.5 * total_w) return v;
    }
    return pairs.back().first;
}

// Weighted Huber-IRLS linear fit: t(k) = t0 + k * slope (delta = 25 ms).
std::pair<double, double> huber_fit_line(
    const std::vector<int>&    ks,
    const std::vector<double>& ts,
    const std::vector<double>& ws) {
    const size_t n = ks.size();
    if (n == 0) return {0.0, 1.0};
    if (n == 1) return {ts[0], 1.0};

    std::vector<double> w(n, 1.0);
    for (size_t i = 0; i < n; ++i) {
        w[i] = (i < ws.size()) ? std::max(1e-6, ws[i]) : 1.0;
    }

    const int dk0 = std::max(1, ks.back() - ks.front());
    double slope  = (ts.back() - ts.front()) / static_cast<double>(dk0);
    double t0     = ts.front() - slope * static_cast<double>(ks.front());

    for (int iter = 0; iter < 8; ++iter) {
        double sw = 0.0, sk = 0.0, st = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sw += w[i];
            sk += w[i] * static_cast<double>(ks[i]);
            st += w[i] * ts[i];
        }
        if (sw < 1e-12) break;
        const double mk = sk / sw;
        const double mt = st / sw;

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dk = static_cast<double>(ks[i]) - mk;
            num += w[i] * dk * (ts[i] - mt);
            den += w[i] * dk * dk;
        }
        if (den > 1e-12) slope = num / den;
        t0 = mt - slope * mk;

        constexpr double kDelta = 0.025;
        for (size_t i = 0; i < n; ++i) {
            const double base_w = (i < ws.size()) ? std::max(1e-6, ws[i]) : 1.0;
            const double r      = std::abs(ts[i] - (t0 + slope * static_cast<double>(ks[i])));
            w[i]                = base_w * (r <= kDelta ? 1.0 : (kDelta / r));
        }
    }
    return {t0, slope};
}

// Joint Huber-IRLS optimal knot times y[0..P] for continuous piecewise-linear bar spline
// via symmetric positive-definite tridiagonal Thomas solver (O(P) per iteration).
std::vector<double> solve_tridiag_bar_spline(
    const std::vector<int>&    ks,
    const std::vector<double>& ts,
    const std::vector<double>& ws,
    const std::vector<size_t>& bps) {
    const size_t K = bps.size();
    const size_t P = (K > 0) ? (K - 1) : 0;
    std::vector<double> y(K, 0.0);
    for (size_t i = 0; i < K; ++i) y[i] = ts[bps[i]];
    if (P == 0) return y;

    std::vector<double> w_eff(ts.size(), 1.0);
    for (size_t i = 0; i < ts.size(); ++i) {
        w_eff[i] = (i < ws.size()) ? std::max(1e-6, ws[i]) : 1.0;
    }

    std::vector<double> diag(K), off(P), rhs(K), cp(K), dp(K);
    for (int iter = 0; iter < 6; ++iter) {
        std::fill(diag.begin(), diag.end(), 1e-9);
        std::fill(off.begin(), off.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);

        for (size_t s = 0; s < P; ++s) {
            const size_t a     = bps[s];
            const size_t b     = bps[s + 1];
            const double dk    = std::max(1e-9, static_cast<double>(ks[b] - ks[a]));
            const size_t end_m = (s + 1 == P) ? (b + 1) : b;
            for (size_t m = a; m < end_m; ++m) {
                const double alpha = static_cast<double>(ks[m] - ks[a]) / dk;
                const double c0    = 1.0 - alpha;
                const double c1    = alpha;
                const double wm    = w_eff[m];
                diag[s]     += wm * c0 * c0;
                diag[s + 1] += wm * c1 * c1;
                off[s]      += wm * c0 * c1;
                rhs[s]      += wm * c0 * ts[m];
                rhs[s + 1]  += wm * c1 * ts[m];
            }
        }

        cp[0] = (K > 1) ? (off[0] / diag[0]) : 0.0;
        dp[0] = rhs[0] / diag[0];
        for (size_t i = 1; i < K; ++i) {
            double denom = diag[i] - off[i - 1] * cp[i - 1];
            if (std::abs(denom) < 1e-12) denom = (denom >= 0.0 ? 1e-12 : -1e-12);
            if (i + 1 < K) cp[i] = off[i] / denom;
            dp[i] = (rhs[i] - off[i - 1] * dp[i - 1]) / denom;
        }
        y[K - 1] = dp[K - 1];
        for (size_t i = K - 1; i-- > 0;) {
            y[i] = dp[i] - cp[i] * y[i + 1];
        }

        constexpr double kDelta = 0.025;
        for (size_t s = 0; s < P; ++s) {
            const size_t a     = bps[s];
            const size_t b     = bps[s + 1];
            const double dk    = std::max(1e-9, static_cast<double>(ks[b] - ks[a]));
            const size_t end_m = (s + 1 == P) ? (b + 1) : b;
            for (size_t m = a; m < end_m; ++m) {
                const double alpha  = static_cast<double>(ks[m] - ks[a]) / dk;
                const double pred   = (1.0 - alpha) * y[s] + alpha * y[s + 1];
                const double r      = std::abs(ts[m] - pred);
                const double base_w = (m < ws.size()) ? std::max(1e-6, ws[m]) : 1.0;
                w_eff[m]            = base_w * (r <= kDelta ? 1.0 : (kDelta / r));
            }
        }
    }

    // Verify monotonicity; fall back to raw knot observations if degenerate
    for (size_t s = 0; s < P; ++s) {
        if (!std::isfinite(y[s]) || !std::isfinite(y[s + 1]) || y[s + 1] <= y[s] + 0.05) {
            for (size_t i = 0; i < K; ++i) y[i] = ts[bps[i]];
            break;
        }
    }
    return y;
}

struct ScoredPeak {
    double time_sec = 0.0;
    float  prob     = 1.0f;
};

std::vector<ScoredPeak> pick_1d_peaks_scored(const std::vector<double>& prob, double thresh, int neighborhood, double fps) {
    const int n = static_cast<int>(prob.size());
    if (n == 0) return {};
    const int half = neighborhood / 2;

    std::vector<int> peak_idx;
    for (int i = 0; i < n; ++i) {
        if (prob[static_cast<size_t>(i)] < thresh) continue;
        double local_max = 0.0;
        for (int j = std::max(0, i - half); j <= std::min(n - 1, i + half); ++j) {
            local_max = std::max(local_max, prob[static_cast<size_t>(j)]);
        }
        if (prob[static_cast<size_t>(i)] == local_max) {
            peak_idx.push_back(i);
        }
    }
    if (peak_idx.empty()) return {};

    std::vector<ScoredPeak> peaks;
    size_t i = 0;
    while (i < peak_idx.size()) {
        size_t j = i;
        while (j + 1 < peak_idx.size() && peak_idx[j + 1] == peak_idx[j] + 1) ++j;
        const int center = (peak_idx[i] + peak_idx[j]) / 2;
        double offset    = 0.0;
        if (i == j && center > 0 && center < n - 1) {
            const double y0    = prob[static_cast<size_t>(center - 1)];
            const double y1    = prob[static_cast<size_t>(center)];
            const double y2    = prob[static_cast<size_t>(center + 1)];
            const double denom = y0 - 2.0 * y1 + y2;
            if (std::abs(denom) > 1e-9) {
                offset = std::clamp(0.5 * (y0 - y2) / denom, -0.45, 0.45);
            }
        }
        const float pk_p = static_cast<float>(std::clamp(prob[static_cast<size_t>(center)], 0.0, 1.0));
        peaks.push_back({(static_cast<double>(center) + offset) / fps, pk_p});
        i = j + 1;
    }

    const double min_dt = static_cast<double>(half) / fps;
    std::vector<ScoredPeak> filtered;
    for (const auto& pk : peaks) {
        if (filtered.empty() || (pk.time_sec - filtered.back().time_sec) >= min_dt) {
            filtered.push_back(pk);
        } else if (pk.prob > filtered.back().prob) {
            filtered.back() = pk;
        }
    }
    return filtered;
}

} // namespace

PickedBeats pick_beats_and_downbeats_scored(
    const std::vector<float>& beat_logits,
    const std::vector<float>& downbeat_logits,
    double                    fps,
    double                    beat_threshold,
    double                    downbeat_threshold,
    int                       neighborhood_frames,
    bool                      from_probabilities) {
    std::vector<double> b_prob(beat_logits.size());
    std::vector<double> d_prob(downbeat_logits.size());
    for (size_t i = 0; i < beat_logits.size(); ++i) {
        b_prob[i] = from_probabilities ? beat_logits[i] : sigmoid64(beat_logits[i]);
    }
    for (size_t i = 0; i < downbeat_logits.size(); ++i) {
        d_prob[i] = from_probabilities ? downbeat_logits[i] : sigmoid64(downbeat_logits[i]);
    }

    const auto beats_pk = pick_1d_peaks_scored(b_prob, beat_threshold, neighborhood_frames, fps);
    const auto downs_pk = pick_1d_peaks_scored(d_prob, downbeat_threshold, neighborhood_frames, fps);

    PickedBeats out;
    out.beats_sec.reserve(beats_pk.size());
    out.beat_probs.reserve(beats_pk.size());
    for (const auto& pk : beats_pk) {
        out.beats_sec.push_back(pk.time_sec);
        out.beat_probs.push_back(pk.prob);
    }

    if (beats_pk.empty() || downs_pk.empty()) {
        out.downbeats_sec.reserve(downs_pk.size());
        out.downbeat_probs.reserve(downs_pk.size());
        for (const auto& pk : downs_pk) {
            out.downbeats_sec.push_back(pk.time_sec);
            out.downbeat_probs.push_back(pk.prob);
        }
        return out;
    }

    for (const auto& dp : downs_pk) {
        auto it = std::min_element(beats_pk.begin(), beats_pk.end(), [&](const ScoredPeak& a, const ScoredPeak& b) {
            return std::abs(a.time_sec - dp.time_sec) < std::abs(b.time_sec - dp.time_sec);
        });
        const double cand = (std::abs(it->time_sec - dp.time_sec) <= 0.08) ? it->time_sec : dp.time_sec;
        if (out.downbeats_sec.empty() || std::abs(cand - out.downbeats_sec.back()) > 0.15) {
            out.downbeats_sec.push_back(cand);
            out.downbeat_probs.push_back(dp.prob);
        } else if (dp.prob > out.downbeat_probs.back()) {
            out.downbeats_sec.back()  = cand;
            out.downbeat_probs.back() = dp.prob;
        }
    }
    return out;
}

std::pair<std::vector<double>, std::vector<double>> pick_beats_and_downbeats(
    const std::vector<float>& beat_logits,
    const std::vector<float>& downbeat_logits,
    double                    fps,
    double                    beat_threshold,
    double                    downbeat_threshold,
    int                       neighborhood_frames,
    bool                      from_probabilities) {
    auto res = pick_beats_and_downbeats_scored(
        beat_logits, downbeat_logits, fps, beat_threshold, downbeat_threshold, neighborhood_frames, from_probabilities);
    return {std::move(res.beats_sec), std::move(res.downbeats_sec)};
}

BeatGrid build_tempo_grid(
    const std::vector<double>& beats_sec,
    const std::vector<double>& downbeats_sec,
    double                     duration_sec,
    bool                       dynamic_tempo,
    double                     fallback_bpm) {
    const std::vector<float> unit_bp(beats_sec.size(), 1.0f);
    const std::vector<float> unit_dp(downbeats_sec.size(), 1.0f);
    return build_tempo_grid(beats_sec, unit_bp, downbeats_sec, unit_dp, duration_sec, dynamic_tempo, fallback_bpm, nullptr, 50.0);
}

BeatGrid build_tempo_grid(
    const std::vector<double>& beats_sec,
    const std::vector<float>&  beat_probs_in,
    const std::vector<double>& downbeats_sec,
    const std::vector<float>&  downbeat_probs_in,
    double                     duration_sec,
    bool                       dynamic_tempo,
    double                     fallback_bpm,
    const std::vector<float>*  rms_db_50fps,
    double                     rms_fps) {
    auto zip_sort = [](const std::vector<double>& ts, const std::vector<float>& ps) {
        std::vector<ScoredPeak> v;
        v.reserve(ts.size());
        for (size_t i = 0; i < ts.size(); ++i) {
            const float p = (i < ps.size()) ? std::clamp(ps[i], 0.05f, 1.0f) : 1.0f;
            if (std::isfinite(ts[i]) && ts[i] >= 0.0) {
                v.push_back({ts[i], p});
            }
        }
        std::sort(v.begin(), v.end(), [](const ScoredPeak& a, const ScoredPeak& b) { return a.time_sec < b.time_sec; });
        return v;
    };

    auto beats_all = zip_sort(beats_sec, beat_probs_in);
    auto downs_all = zip_sort(downbeats_sec, downbeat_probs_in);

    // Optional dead-silence rejection using 50-fps audio RMS envelope (eliminates border-pad
    // phantom beats inside silent intros/outros without touching quiet musical passages).
    std::vector<ScoredPeak> beats_pk = beats_all;
    std::vector<ScoredPeak> downs_pk = downs_all;
    if (rms_db_50fps != nullptr && !rms_db_50fps->empty() && rms_fps > 1.0) {
        std::vector<float> sorted_rms = *rms_db_50fps;
        std::sort(sorted_rms.begin(), sorted_rms.end());
        const float peak_db    = sorted_rms[static_cast<size_t>(0.95 * static_cast<double>(sorted_rms.size() - 1))];
        const float sil_thresh = std::max(-62.0f, peak_db - 45.0f);

        auto local_rms_db = [&](double t) -> float {
            const int n = static_cast<int>(rms_db_50fps->size());
            const int c = std::clamp(static_cast<int>(std::llround(t * rms_fps)), 0, n - 1);
            float mx = -120.0f;
            for (int f = std::max(0, c - 4); f <= std::min(n - 1, c + 4); ++f) {
                mx = std::max(mx, (*rms_db_50fps)[static_cast<size_t>(f)]);
            }
            return mx;
        };

        std::vector<ScoredPeak> fb, fd;
        fb.reserve(beats_all.size());
        fd.reserve(downs_all.size());
        for (const auto& pk : beats_all) {
            if (local_rms_db(pk.time_sec) >= sil_thresh) fb.push_back(pk);
        }
        for (const auto& pk : downs_all) {
            if (local_rms_db(pk.time_sec) >= sil_thresh) fd.push_back(pk);
        }
        if (fb.size() >= 2) beats_pk = std::move(fb);
        if (fd.size() >= 2 || beats_pk.size() < 2) downs_pk = std::move(fd);
    }

    if (beats_pk.size() < 2) {
        return make_regular_beat_grid(fallback_bpm, 4, 4, 0.0, duration_sec);
    }

    std::vector<double> beats(beats_pk.size());
    std::vector<double> bprobs(beats_pk.size());
    for (size_t i = 0; i < beats_pk.size(); ++i) {
        beats[i]  = beats_pk[i].time_sec;
        bprobs[i] = beats_pk[i].prob;
    }

    // 1. Confidence-weighted median beat IBI
    std::vector<double> ibis, ibi_ws;
    ibis.reserve(beats.size());
    ibi_ws.reserve(beats.size());
    for (size_t i = 0; i + 1 < beats.size(); ++i) {
        const double dt = beats[i + 1] - beats[i];
        if (dt >= 0.18 && dt <= 2.0) {
            ibis.push_back(dt);
            ibi_ws.push_back(std::max(0.1, bprobs[i] * bprobs[i + 1]));
        }
    }
    const double med_ibi = ibis.empty() ? (60.0 / std::clamp(fallback_bpm, 30.0, 300.0))
                                        : weighted_median(ibis, ibi_ws);

    // Fallback if fewer than 2 downbeats: Huber-fit beat timestamps directly
    if (downs_pk.size() < 2) {
        std::vector<int> ks(beats.size());
        std::vector<double> ws(beats.size());
        for (size_t i = 0; i < beats.size(); ++i) {
            ks[i] = static_cast<int>(std::llround((beats[i] - beats.front()) / std::max(0.05, med_ibi)));
            ws[i] = std::max(0.1, bprobs[i] * bprobs[i]);
        }
        auto [t0, sl] = huber_fit_line(ks, beats, ws);
        const double bpm = std::clamp(60.0 / std::max(0.15, sl), 30.0, 300.0);
        const double piv0 = downs_pk.empty() ? std::max(0.0, t0) : downs_pk.front().time_sec;
        return make_regular_beat_grid(bpm, 4, 4, piv0, duration_sec);
    }

    std::vector<double> dbs(downs_pk.size());
    std::vector<double> dprobs(downs_pk.size());
    for (size_t i = 0; i < downs_pk.size(); ++i) {
        dbs[i]    = downs_pk[i].time_sec;
        dprobs[i] = downs_pk[i].prob;
    }

    auto count_beats_in = [&](double t0, double t1) -> int {
        auto lo = std::lower_bound(beats.begin(), beats.end(), t0 - 0.035);
        auto hi = std::lower_bound(beats.begin(), beats.end(), t1 - 0.035);
        return static_cast<int>(std::max<ptrdiff_t>(0, hi - lo));
    };

    // 2. Confidence-weighted meter (beats_per_bar, beat_unit) & reference bar period T_bar
    std::vector<size_t> strong_idx;
    for (size_t i = 0; i < dprobs.size(); ++i) {
        if (dprobs[i] >= 0.85) strong_idx.push_back(i);
    }
    const bool use_strong = strong_idx.size() >= std::max<size_t>(6, dbs.size() / 3);
    std::vector<double> use_dbs, use_dp;
    if (use_strong) {
        use_dbs.reserve(strong_idx.size());
        use_dp.reserve(strong_idx.size());
        for (size_t idx : strong_idx) {
            use_dbs.push_back(dbs[idx]);
            use_dp.push_back(dprobs[idx]);
        }
    } else {
        use_dbs = dbs;
        use_dp  = dprobs;
    }

    std::map<int, double> bpb_votes;
    for (size_t k = 0; k + 1 < use_dbs.size(); ++k) {
        const double dt = use_dbs[k + 1] - use_dbs[k];
        const int    nb = count_beats_in(use_dbs[k], use_dbs[k + 1]);
        if (nb >= 2 && nb <= 12 && std::abs(static_cast<double>(nb) - dt / med_ibi) <= 0.45) {
            const double p = use_dp[k] * use_dp[k + 1];
            bpb_votes[nb] += p * p;
        }
    }
    if (bpb_votes.empty()) {
        for (size_t k = 0; k + 1 < dbs.size(); ++k) {
            const int nb = count_beats_in(dbs[k], dbs[k + 1]);
            if (nb >= 2 && nb <= 12) {
                bpb_votes[nb] += dprobs[k] * dprobs[k + 1];
            }
        }
    }
    int beats_per_bar = 4;
    double best_vote  = -1.0;
    for (const auto& [meter, score] : bpb_votes) {
        if (score > best_vote) {
            best_vote     = score;
            beats_per_bar = meter;
        }
    }
    const int beat_unit = (beats_per_bar == 6 || beats_per_bar == 9 || beats_per_bar == 12) ? 8 : 4;

    std::vector<double> bar_dts, bar_ws;
    const double approx_bar = med_ibi * static_cast<double>(beats_per_bar);
    for (size_t k = 0; k + 1 < use_dbs.size(); ++k) {
        const double dt = use_dbs[k + 1] - use_dbs[k];
        if (dt >= 0.78 * approx_bar && dt <= 1.25 * approx_bar) {
            bar_dts.push_back(dt);
            bar_ws.push_back(use_dp[k] * use_dp[k + 1]);
        }
    }
    const double T_bar = bar_dts.empty() ? approx_bar : weighted_median(bar_dts, bar_ws);

    // 3. Viterbi Bar-Chain DP over candidate downbeats `dbs`
    //    State (i, m): m=0 Normal (1x T_bar), m=1 Half-Time (2x T_bar).
    //    Rejects half-bar / syncopated echoes while preserving genuine partial bars,
    //    missed downbeats, rubato intros, and sustained half-time bridges.
    enum class StepKind : uint8_t { Start, Normal, Jump, Partial, Break };
    struct ParentLink {
        int      prev_i = -1;
        int      prev_m = 0;
        StepKind kind   = StepKind::Start;
        int      n_val  = 0;
    };

    const size_t M = dbs.size();
    constexpr double kInf = 1e18;
    std::vector<std::array<double, 2>>     dp_cost(M, {kInf, kInf});
    std::vector<std::array<ParentLink, 2>> parent(M);

    std::vector<double> pref_dp2(M + 1, 0.0), pref_dp3(M + 1, 0.0);
    for (size_t k = 0; k < M; ++k) {
        const double p2 = dprobs[k] * dprobs[k];
        pref_dp2[k + 1] = pref_dp2[k] + p2;
        pref_dp3[k + 1] = pref_dp3[k] + p2 * dprobs[k];
    }

    for (size_t i = 0; i < M; ++i) {
        const double skip_pen = 0.8 * pref_dp2[i];
        const double hit_i    = -1.2 * (dprobs[i] * dprobs[i]);
        dp_cost[i][0]         = skip_pen + hit_i;
        dp_cost[i][1]         = skip_pen + 3.0 + hit_i;
    }

    for (size_t i = 0; i < M; ++i) {
        for (int m_prev = 0; m_prev < 2; ++m_prev) {
            const double base = dp_cost[i][static_cast<size_t>(m_prev)];
            if (base >= kInf * 0.5) continue;
            const double T_prev = T_bar * (m_prev == 1 ? 2.0 : 1.0);
            const double max_dt = 4.5 * std::max(T_prev, T_bar);

            for (size_t j = i + 1; j < M; ++j) {
                const double dt = dbs[j] - dbs[i];
                if (dt > max_dt) break;
                if (dt < 0.22 * T_bar) continue;

                const double hit_reward   = -1.2 * (dprobs[j] * dprobs[j]);
                const double inter_strong = 0.08 * (pref_dp3[j] - pref_dp3[i + 1]);
                const double skip_mid_dp2 = pref_dp2[j] - pref_dp2[i + 1];
                const int    nb_ij        = count_beats_in(dbs[i], dbs[j]);

                for (int m_cur = 0; m_cur < 2; ++m_cur) {
                    const double T_cur   = T_bar * (m_cur == 1 ? 2.0 : 1.0);
                    const double mode_sw = (m_cur != m_prev) ? 2.4 : 0.0;
                    if (m_cur == 1) {
                        if (std::abs(dt - T_cur) < 0.25 * T_cur &&
                            (nb_ij > beats_per_bar + 1 || nb_ij < std::max(2, beats_per_bar - 2))) {
                            continue;
                        }
                    }

                    const double ratio = dt / T_cur;
                    double       best_trans = kInf;
                    StepKind     best_kind  = StepKind::Break;
                    int          best_n     = 0;

                    // Case 1: Normal 1-bar step
                    if (ratio >= 0.80 && ratio <= 1.22) {
                        const double dev = ratio - 1.0;
                        double c         = 14.0 * dev * dev + inter_strong;
                        if (m_cur == 1 && std::abs(nb_ij - beats_per_bar) <= 1) c -= 0.25;
                        if (c < best_trans) {
                            best_trans = c;
                            best_kind  = StepKind::Normal;
                            best_n     = 1;
                        }
                    }

                    // Case 2: Missed 1 or 2 downbeats (2-bar or 3-bar lattice jump)
                    for (int n_jump = 2; n_jump <= 3; ++n_jump) {
                        if (std::abs(ratio - static_cast<double>(n_jump)) <= 0.14 * static_cast<double>(n_jump)) {
                            const double ht_pen = (m_cur == 0 && n_jump == 2 &&
                                                   std::abs(nb_ij - beats_per_bar) <= 1 && dprobs[j] >= 0.85)
                                                      ? 1.2
                                                      : 0.0;
                            const double dev = (ratio - static_cast<double>(n_jump)) / static_cast<double>(n_jump);
                            const double c   = 1.6 * static_cast<double>(n_jump - 1) + ht_pen +
                                               18.0 * dev * dev + 0.9 * skip_mid_dp2;
                            if (c < best_trans) {
                                best_trans = c;
                                best_kind  = StepKind::Jump;
                                best_n     = n_jump;
                            }
                        }
                    }

                    // Case 3: Genuine partial / transition bar (k / beats_per_bar of a bar)
                    const int k_beats = static_cast<int>(std::llround(ratio * static_cast<double>(beats_per_bar)));
                    if (k_beats >= 1 && k_beats <= 2 * beats_per_bar &&
                        k_beats != beats_per_bar && k_beats != 2 * beats_per_bar) {
                        const double frac_err = std::abs(ratio - (static_cast<double>(k_beats) / static_cast<double>(beats_per_bar)));
                        if (frac_err <= 0.14) {
                            const double c = 1.75 + 16.0 * frac_err * frac_err + 0.8 * skip_mid_dp2;
                            if (c < best_trans) {
                                best_trans = c;
                                best_kind  = StepKind::Partial;
                                best_n     = k_beats;
                            }
                        }
                    }

                    // Case 4: Free-time / rubato break
                    if (dt >= 0.45 * T_bar) {
                        const double c = 3.2 + 0.5 * skip_mid_dp2;
                        if (c < best_trans) {
                            best_trans = c;
                            best_kind  = StepKind::Break;
                            best_n     = 0;
                        }
                    }

                    if (best_trans < kInf * 0.5) {
                        const double cand = base + mode_sw + best_trans + hit_reward;
                        if (cand < dp_cost[j][static_cast<size_t>(m_cur)]) {
                            dp_cost[j][static_cast<size_t>(m_cur)] = cand;
                            parent[j][static_cast<size_t>(m_cur)]  = {
                                static_cast<int>(i), m_prev, best_kind, best_n};
                        }
                    }
                }
            }
        }
    }

    size_t best_end_i = M - 1;
    int    best_end_m = 0;
    double best_val   = kInf;
    for (size_t i = 0; i < M; ++i) {
        const double tail_pen = 0.8 * (pref_dp2[M] - pref_dp2[i + 1]);
        for (int m = 0; m < 2; ++m) {
            const double val = dp_cost[i][static_cast<size_t>(m)] + tail_pen;
            if (val < best_val) {
                best_val   = val;
                best_end_i = i;
                best_end_m = m;
            }
        }
    }

    struct ChainNode {
        double   time_sec = 0.0;
        double   prob     = 1.0;
        int      mode     = 0;
        StepKind step     = StepKind::Start;
        int      n_val    = 0;
    };
    std::vector<ChainNode> chain;
    {
        int ci = static_cast<int>(best_end_i);
        int cm = best_end_m;
        while (ci >= 0) {
            const auto& pl = parent[static_cast<size_t>(ci)][static_cast<size_t>(cm)];
            chain.push_back({dbs[static_cast<size_t>(ci)], dprobs[static_cast<size_t>(ci)], cm, pl.kind, pl.n_val});
            if (pl.prev_i < 0) break;
            ci = pl.prev_i;
            cm = pl.prev_m;
        }
        std::reverse(chain.begin(), chain.end());
    }

    // 4. Split chain into phase-contiguous runs at partial bars, rubato breaks, or mode switches
    struct RunBar {
        int    k        = 0;
        double time_sec = 0.0;
        double prob     = 1.0;
    };
    struct BarRun {
        int                 mode = 0;
        std::vector<RunBar> bars;
    };

    std::vector<BarRun> runs;
    if (!chain.empty()) {
        BarRun cur;
        cur.mode = chain[0].mode;
        cur.bars.push_back({0, chain[0].time_sec, chain[0].prob});
        for (size_t idx = 1; idx < chain.size(); ++idx) {
            const auto& cn = chain[idx];
            if ((cn.step == StepKind::Normal || cn.step == StepKind::Jump) && cn.mode == cur.mode) {
                cur.bars.push_back({cur.bars.back().k + std::max(1, cn.n_val), cn.time_sec, cn.prob});
            } else {
                runs.push_back(std::move(cur));
                cur      = BarRun{};
                cur.mode = cn.mode;
                cur.bars.push_back({0, cn.time_sec, cn.prob});
            }
        }
        runs.push_back(std::move(cur));
    }

    // Merge any 1-bar boundary run into an immediately adjacent successor at matching 1-bar spacing
    std::vector<BarRun> merged_runs;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        if (runs[ri].bars.size() == 1 && ri + 1 < runs.size()) {
            const double T_next = T_bar * (runs[ri + 1].mode == 1 ? 2.0 : 1.0);
            const double dt_gap = runs[ri + 1].bars.front().time_sec - runs[ri].bars.front().time_sec;
            if (dt_gap >= 0.80 * T_next && dt_gap <= 1.22 * T_next) {
                std::vector<RunBar> shifted;
                shifted.reserve(runs[ri + 1].bars.size() + 1);
                shifted.push_back({0, runs[ri].bars.front().time_sec, runs[ri].bars.front().prob});
                for (const auto& rb : runs[ri + 1].bars) {
                    shifted.push_back({rb.k + 1, rb.time_sec, rb.prob});
                }
                runs[ri + 1].bars = std::move(shifted);
                continue;
            }
        }
        merged_runs.push_back(std::move(runs[ri]));
    }
    runs = std::move(merged_runs);

    std::vector<BarPivot> pivots;

    // Constant-tempo mode: fit one exact Huber-IRLS pivot on the longest contiguous run
    if (!dynamic_tempo && !runs.empty()) {
        const auto best_it = std::max_element(runs.begin(), runs.end(), [](const BarRun& a, const BarRun& b) {
            return a.bars.size() < b.bars.size();
        });
        const auto& run = *best_it;
        std::vector<int>    ks(run.bars.size());
        std::vector<double> ts(run.bars.size()), ws(run.bars.size());
        for (size_t i = 0; i < run.bars.size(); ++i) {
            ks[i] = run.bars[i].k;
            ts[i] = run.bars[i].time_sec;
            ws[i] = std::max(0.2, run.bars[i].prob * run.bars[i].prob);
        }
        const double T_nom = T_bar * (run.mode == 1 ? 2.0 : 1.0);
        double t0_f = ts.front(), sl_f = T_nom;
        if (run.bars.size() >= 2) {
            std::tie(t0_f, sl_f) = huber_fit_line(ks, ts, ws);
        }
        const double bpm_f = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, sl_f), 30.0, 300.0);
        pivots.push_back(BarPivot{std::max(0.0, t0_f), std::round(bpm_f * 1000.0) / 1000.0, beats_per_bar, beat_unit});
    } else {
        // 5. Optimal Sparse Piecewise-Linear Pivot DP + Joint Tridiagonal Spline Refit
        //    + Iterative Redundant Knot Pruning on each phase-contiguous run.
        for (size_t r_idx = 0; r_idx < runs.size(); ++r_idx) {
            const auto&  run     = runs[r_idx];
            const size_t L       = run.bars.size();
            const double T_nom   = T_bar * (run.mode == 1 ? 2.0 : 1.0);
            const double nom_bpm = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, T_nom), 30.0, 300.0);
            if (L == 0) continue;

            if (L == 1) {
                if (r_idx + 1 < runs.size()) {
                    const double gap = runs[r_idx + 1].bars.front().time_sec - run.bars.front().time_sec;
                    if (gap >= 0.45 * T_nom && gap <= 2.2 * T_nom) {
                        pivots.push_back(BarPivot{std::max(0.0, run.bars.front().time_sec),
                                                  std::round(nom_bpm * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                    }
                } else if (pivots.empty()) {
                    pivots.push_back(BarPivot{std::max(0.0, run.bars.front().time_sec),
                                              std::round(nom_bpm * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                }
                continue;
            }

            std::vector<int>    ks(L);
            std::vector<double> ts(L), ws(L);
            for (size_t i = 0; i < L; ++i) {
                ks[i] = run.bars[i].k;
                ts[i] = run.bars[i].time_sec;
                ws[i] = std::max(0.2, run.bars[i].prob * run.bars[i].prob);
            }

            // Fast path: 1 Huber-fitted pivot covers studio/steady runs with zero fragmentation
            auto [t0_fit, slope_fit] = huber_fit_line(ks, ts, ws);
            std::vector<double> errs(L);
            for (size_t i = 0; i < L; ++i) {
                errs[i] = std::abs(ts[i] - (t0_fit + static_cast<double>(ks[i]) * slope_fit));
            }
            std::sort(errs.begin(), errs.end());
            const double p95_e = errs[static_cast<size_t>(0.95 * static_cast<double>(L - 1))];
            const double max_e = errs.back();
            if (p95_e <= 0.038 && max_e <= 0.075 && slope_fit >= 0.5 * T_nom && slope_fit <= 2.0 * T_nom) {
                const double bpm_fit = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / slope_fit, 30.0, 300.0);
                pivots.push_back(BarPivot{std::max(0.0, t0_fit), std::round(bpm_fit * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                continue;
            }

            // Piecewise-linear DP for live-band drift / expressive tempo shifts
            constexpr double kCPivot  = 11.0;
            constexpr double kSigma   = 0.025;
            constexpr int    kMinBars = 5;

            std::vector<double> seg_dp(L, kInf);
            std::vector<int>    seg_par(L, -1);
            seg_dp[0] = 0.0;

            for (size_t a = 0; a + 1 < L; ++a) {
                if (seg_dp[a] >= kInf * 0.5) continue;
                for (size_t b = a + 1; b < L; ++b) {
                    const int span_k = ks[b] - ks[a];
                    if (span_k <= 0) continue;
                    if (b + 1 < L && span_k < kMinBars) continue;

                    double t_st = ts[a];
                    double sl   = (ts[b] - ts[a]) / static_cast<double>(span_k);
                    if (b + 1 == L && (b - a) >= 2) {
                        if (a == 0) {
                            std::tie(t_st, sl) = huber_fit_line(ks, ts, ws);
                        } else {
                            double num = 0.0, den = 0.0;
                            for (size_t m = a; m <= b; ++m) {
                                const double dkm = static_cast<double>(ks[m] - ks[a]);
                                num += ws[m] * dkm * (ts[m] - ts[a]);
                                den += ws[m] * dkm * dkm;
                            }
                            if (den > 1e-9) sl = num / den;
                        }
                    }

                    if (sl < 0.72 * T_nom || sl > 1.32 * T_nom) continue;

                    double err_sum   = 0.0;
                    double max_seg_e = 0.0;
                    for (size_t m = a; m <= b; ++m) {
                        const double pred = t_st + static_cast<double>(ks[m] - ks[a]) * sl;
                        const double r    = std::abs(ts[m] - pred);
                        max_seg_e         = std::max(max_seg_e, r);
                        const double u    = r / kSigma;
                        err_sum += ws[m] * (r <= 0.045 ? (u * u) : (u * u * 2.2));
                    }
                    if (max_seg_e > 0.085 && span_k > kMinBars) {
                        const double ex = (max_seg_e - 0.085) / 0.025;
                        err_sum += 10.0 * ex * ex;
                    }

                    const double cand = seg_dp[a] + (a > 0 ? kCPivot : 0.0) + err_sum;
                    if (cand < seg_dp[b]) {
                        seg_dp[b]  = cand;
                        seg_par[b] = static_cast<int>(a);
                    }
                }
            }

            std::vector<size_t> bps;
            if (seg_par[L - 1] < 0) {
                bps = {0, L - 1};
            } else {
                int cb = static_cast<int>(L - 1);
                while (cb >= 0) {
                    bps.push_back(static_cast<size_t>(cb));
                    if (cb == 0) break;
                    cb = seg_par[static_cast<size_t>(cb)];
                }
                std::reverse(bps.begin(), bps.end());
            }

            // Joint Tridiagonal Spline Refit + Iterative Redundant Knot Pruning
            while (bps.size() > 2) {
                const auto knots_y = solve_tridiag_bar_spline(ks, ts, ws, bps);
                bool merged_any    = false;
                for (size_t j = 1; j + 1 < bps.size(); ++j) {
                    const double dk_l  = std::max(1.0, static_cast<double>(ks[bps[j]] - ks[bps[j - 1]]));
                    const double dk_r  = std::max(1.0, static_cast<double>(ks[bps[j + 1]] - ks[bps[j]]));
                    const double sl_l  = (knots_y[j] - knots_y[j - 1]) / dk_l;
                    const double sl_r  = (knots_y[j + 1] - knots_y[j]) / dk_r;
                    const double bpm_l = (60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, sl_l);
                    const double bpm_r = (60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, sl_r);
                    if (std::abs(bpm_r - bpm_l) < 0.75) {
                        std::vector<size_t> cand_bps = bps;
                        cand_bps.erase(cand_bps.begin() + static_cast<ptrdiff_t>(j));
                        const auto   cand_y = solve_tridiag_bar_spline(ks, ts, ws, cand_bps);
                        const size_t am     = bps[j - 1];
                        const size_t bm     = bps[j + 1];
                        const double dkm    = std::max(1.0, static_cast<double>(ks[bm] - ks[am]));
                        const double slm    = (cand_y[j] - cand_y[j - 1]) / dkm;
                        std::vector<double> m_errs;
                        m_errs.reserve(bm - am + 1);
                        for (size_t m = am; m <= bm; ++m) {
                            const double pred = cand_y[j - 1] + static_cast<double>(ks[m] - ks[am]) * slm;
                            m_errs.push_back(std::abs(ts[m] - pred));
                        }
                        std::sort(m_errs.begin(), m_errs.end());
                        const double mp95 = m_errs[static_cast<size_t>(0.95 * static_cast<double>(m_errs.size() - 1))];
                        if (mp95 <= 0.042) {
                            bps        = std::move(cand_bps);
                            merged_any = true;
                            break;
                        }
                    }
                }
                if (!merged_any) break;
            }

            const auto knots_y = solve_tridiag_bar_spline(ks, ts, ws, bps);
            for (size_t s = 0; s + 1 < bps.size(); ++s) {
                const double dk    = std::max(1.0, static_cast<double>(ks[bps[s + 1]] - ks[bps[s]]));
                const double sl    = (knots_y[s + 1] - knots_y[s]) / dk;
                const double bpm_s = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, sl), 30.0, 300.0);
                pivots.push_back(BarPivot{std::max(0.0, knots_y[s]), std::round(bpm_s * 1000.0) / 1000.0, beats_per_bar, beat_unit});
            }
        }
    }

    if (pivots.empty()) {
        const double bpm = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, T_bar), 30.0, 300.0);
        pivots.push_back(BarPivot{std::max(0.0, dbs.front()), std::round(bpm * 1000.0) / 1000.0, beats_per_bar, beat_unit});
    }

    BeatGrid grid;
    grid.median_bpm    = pivots.front().bpm;
    grid.beats_per_bar = beats_per_bar;
    grid.beat_unit     = beat_unit;
    grid.bar_pivots    = std::move(pivots);
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);
    return grid;
}

void rebuild_grid_from_pivots(
    BeatGrid& grid,
    double    duration_sec,
    bool      dynamic_tempo) {
    const double fallback_bpm = std::clamp(grid.median_bpm > 1.0 ? grid.median_bpm : 120.0, 30.0, 300.0);
    const int    fallback_bpb = std::clamp(grid.beats_per_bar, 1, 16);
    const int    fallback_bu  = (grid.beat_unit == 2 || grid.beat_unit == 4 || grid.beat_unit == 8 || grid.beat_unit == 16)
                                    ? grid.beat_unit
                                    : 4;

    if (grid.bar_pivots.empty()) {
        double seed = 0.0;
        if (!grid.downbeats_sec.empty()) seed = std::max(0.0, grid.downbeats_sec.front());
        else if (!grid.beats_sec.empty()) seed = std::max(0.0, grid.beats_sec.front());
        grid.bar_pivots.push_back(BarPivot{seed, fallback_bpm, fallback_bpb, fallback_bu});
    }

    for (auto& pv : grid.bar_pivots) {
        pv.time_sec      = std::max(0.0, pv.time_sec);
        pv.bpm           = std::round(std::clamp(pv.bpm > 1.0 ? pv.bpm : fallback_bpm, 30.0, 300.0) * 1000.0) / 1000.0;
        pv.beats_per_bar = std::clamp(pv.beats_per_bar, 1, 16);
        pv.beat_unit     = (pv.beat_unit == 2 || pv.beat_unit == 4 || pv.beat_unit == 8 || pv.beat_unit == 16)
                               ? pv.beat_unit
                               : 4;
    }

    std::sort(grid.bar_pivots.begin(), grid.bar_pivots.end(),
              [](const BarPivot& a, const BarPivot& b) { return a.time_sec < b.time_sec; });

    std::vector<BarPivot> clean_pivots;
    clean_pivots.reserve(grid.bar_pivots.size());
    for (const auto& pv : grid.bar_pivots) {
        if (clean_pivots.empty() || (pv.time_sec - clean_pivots.back().time_sec) >= 0.15) {
            clean_pivots.push_back(pv);
        }
    }
    if (clean_pivots.empty()) {
        clean_pivots.push_back(BarPivot{0.0, fallback_bpm, fallback_bpb, fallback_bu});
    }
    grid.bar_pivots = std::move(clean_pivots);

    auto pivot_beat_sec = [](const BarPivot& pv) -> double { return 60.0 / pv.bpm; };
    auto pivot_bar_sec  = [](const BarPivot& pv) -> double { return (60.0 / pv.bpm) * static_cast<double>(pv.beats_per_bar); };

    const double dur = std::max(duration_sec, pivot_bar_sec(grid.bar_pivots.front()));

    // Duration-weighted dominant BPM & meter (so a brief rubato intro pivot doesn't skew median_bpm)
    if (grid.bar_pivots.size() == 1) {
        grid.median_bpm    = grid.bar_pivots.front().bpm;
        grid.beats_per_bar = grid.bar_pivots.front().beats_per_bar;
        grid.beat_unit     = grid.bar_pivots.front().beat_unit;
    } else {
        std::vector<double> pv_bpms, pv_ws;
        pv_bpms.reserve(grid.bar_pivots.size());
        pv_ws.reserve(grid.bar_pivots.size());
        double best_span = -1.0;
        size_t dom_pi    = 0;
        for (size_t pi = 0; pi < grid.bar_pivots.size(); ++pi) {
            const double t0 = grid.bar_pivots[pi].time_sec;
            const double t1 = (pi + 1 < grid.bar_pivots.size())
                                  ? grid.bar_pivots[pi + 1].time_sec
                                  : std::max(dur, t0 + pivot_bar_sec(grid.bar_pivots[pi]));
            const double sp = std::max(0.1, t1 - t0);
            pv_bpms.push_back(grid.bar_pivots[pi].bpm);
            pv_ws.push_back(sp);
            if (sp > best_span) {
                best_span = sp;
                dom_pi    = pi;
            }
        }
        grid.median_bpm    = std::round(weighted_median(pv_bpms, pv_ws) * 1000.0) / 1000.0;
        grid.beats_per_bar = grid.bar_pivots[dom_pi].beats_per_bar;
        grid.beat_unit     = grid.bar_pivots[dom_pi].beat_unit;
    }

    struct OwnedBar {
        double time_sec = 0.0;
        size_t owner_pi = 0;
    };
    std::vector<OwnedBar> owned_bars;

    const double bar0_sec = pivot_bar_sec(grid.bar_pivots.front());
    if (grid.bar_pivots.front().time_sec >= bar0_sec * 0.95) {
        std::vector<OwnedBar> pre;
        for (double t = grid.bar_pivots.front().time_sec - bar0_sec; t >= -1e-4; t -= bar0_sec) {
            pre.push_back({std::max(0.0, t), 0});
        }
        std::reverse(pre.begin(), pre.end());
        owned_bars.insert(owned_bars.end(), pre.begin(), pre.end());
    }

    for (size_t pi = 0; pi < grid.bar_pivots.size(); ++pi) {
        const auto&  pv         = grid.bar_pivots[pi];
        const double beat_sec_i = pivot_beat_sec(pv);
        const double bar_sec_i  = pivot_bar_sec(pv);
        if (owned_bars.empty() || pv.time_sec > owned_bars.back().time_sec + 0.05) {
            owned_bars.push_back({pv.time_sec, pi});
        }
        const bool   has_next  = (pi + 1 < grid.bar_pivots.size());
        const double guard_s   = std::min(0.25 * bar_sec_i, 0.72 * beat_sec_i);
        const double seg_limit = has_next
                                     ? (grid.bar_pivots[pi + 1].time_sec - guard_s)
                                     : (std::max(dur, pv.time_sec) + 0.50 * bar_sec_i);
        for (int k = 1;; ++k) {
            const double st = pv.time_sec + static_cast<double>(k) * bar_sec_i;
            if (st > seg_limit) break;
            if (st > owned_bars.back().time_sec + 0.05) {
                owned_bars.push_back({st, pi});
            }
            if (k > 20000) break;
        }
    }

    std::vector<double> bars;
    bars.reserve(owned_bars.size());
    for (const auto& ob : owned_bars) bars.push_back(ob.time_sec);

    std::vector<double> beats;
    if (!owned_bars.empty()) {
        const double beat0_sec = pivot_beat_sec(grid.bar_pivots.front());
        if (owned_bars.front().time_sec > beat0_sec * 0.45) {
            std::vector<double> pre_b;
            for (double t = owned_bars.front().time_sec - beat0_sec; t >= -1e-4; t -= beat0_sec) {
                pre_b.push_back(std::max(0.0, t));
            }
            std::reverse(pre_b.begin(), pre_b.end());
            beats.insert(beats.end(), pre_b.begin(), pre_b.end());
        }

        for (size_t m = 0; m < owned_bars.size(); ++m) {
            const double b0       = owned_bars[m].time_sec;
            const auto&  owner_pv = grid.bar_pivots[owned_bars[m].owner_pi];
            const double b_sec    = pivot_beat_sec(owner_pv);
            const double br_sec   = pivot_bar_sec(owner_pv);
            if (beats.empty() || b0 > beats.back() + 0.02) {
                beats.push_back(b0);
            }
            if (m + 1 < owned_bars.size()) {
                const double b1   = owned_bars[m + 1].time_sec;
                const double span = b1 - b0;
                int n_sub = owner_pv.beats_per_bar;
                // Subdivide partial / irregular transition bars (1/4, 2/4, 3/4, 5/4, 5/8, etc.) accurately
                if (std::abs(span - br_sec) > 0.50 * b_sec) {
                    n_sub = std::max(1, static_cast<int>(std::llround(span / b_sec)));
                }
                for (int k = 1; k < n_sub; ++k) {
                    const double bt = b0 + (static_cast<double>(k) / static_cast<double>(n_sub)) * span;
                    if (bt > beats.back() + 0.02) {
                        beats.push_back(bt);
                    }
                }
            }
        }

        const auto&  last_pv   = grid.bar_pivots.back();
        const double last_beat = pivot_beat_sec(last_pv);
        for (int k = 1; k <= last_pv.beats_per_bar + 2; ++k) {
            const double bt = owned_bars.back().time_sec + static_cast<double>(k) * last_beat;
            if (bt > dur + last_beat * 1.25) break;
            if (bt > beats.back() + 0.02) {
                beats.push_back(bt);
            }
        }
    }

    std::vector<TempoSegment> segs;
    if (!dynamic_tempo || grid.bar_pivots.size() <= 1) {
        segs.push_back({0.0, grid.bar_pivots.front().bpm});
    } else {
        segs.push_back({0.0, grid.bar_pivots.front().bpm});
        for (size_t pi = 1; pi < grid.bar_pivots.size(); ++pi) {
            const double pbpm = grid.bar_pivots[pi].bpm;
            if (std::abs(pbpm - segs.back().bpm) >= 0.01) {
                segs.push_back({grid.bar_pivots[pi].time_sec, pbpm});
            }
        }
    }

    grid.downbeats_sec  = std::move(bars);
    grid.beats_sec      = std::move(beats);
    grid.tempo_segments = std::move(segs);
}

bool is_bar_pivot(
    const BeatGrid& grid,
    double          bar_time_sec,
    size_t*         out_pivot_idx,
    double          tol_sec) {
    for (size_t i = 0; i < grid.bar_pivots.size(); ++i) {
        if (std::abs(grid.bar_pivots[i].time_sec - bar_time_sec) <= tol_sec) {
            if (out_pivot_idx) *out_pivot_idx = i;
            return true;
        }
    }
    return false;
}

bool find_shadow_owner_pivot(
    const BeatGrid& grid,
    double          shadow_time_sec,
    size_t&         out_pivot_idx,
    int&            out_bar_offset) {
    if (grid.bar_pivots.empty()) return false;
    size_t owner = 0;
    for (size_t i = 0; i < grid.bar_pivots.size(); ++i) {
        if (grid.bar_pivots[i].time_sec < shadow_time_sec - 0.025) {
            owner = i;
        } else {
            break;
        }
    }
    const auto&  pv      = grid.bar_pivots[owner];
    const double bar_sec = (60.0 / std::clamp(pv.bpm, 30.0, 300.0)) * static_cast<double>(std::clamp(pv.beats_per_bar, 1, 16));
    const int    k       = static_cast<int>(std::llround((shadow_time_sec - pv.time_sec) / std::max(0.05, bar_sec)));
    if (k == 0) return false;
    out_pivot_idx  = owner;
    out_bar_offset = k;
    return true;
}

size_t add_or_promote_bar_pivot(
    BeatGrid& grid,
    double    time_sec,
    double    duration_sec,
    bool      dynamic_tempo) {
    const double t = std::clamp(time_sec, 0.0, std::max(0.0, duration_sec));
    size_t existing = 0;
    if (is_bar_pivot(grid, t, &existing, 0.04)) {
        return existing;
    }
    BarPivot next_pv{t, grid.median_bpm, grid.beats_per_bar, grid.beat_unit};
    if (!grid.bar_pivots.empty()) {
        size_t owner = 0;
        for (size_t i = 0; i < grid.bar_pivots.size(); ++i) {
            if (grid.bar_pivots[i].time_sec <= t) owner = i;
            else break;
        }
        next_pv.bpm           = grid.bar_pivots[owner].bpm;
        next_pv.beats_per_bar = grid.bar_pivots[owner].beats_per_bar;
        next_pv.beat_unit     = grid.bar_pivots[owner].beat_unit;
    }
    grid.bar_pivots.push_back(next_pv);
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);

    size_t best_i  = 0;
    double best_dt = 1e9;
    for (size_t i = 0; i < grid.bar_pivots.size(); ++i) {
        const double d = std::abs(grid.bar_pivots[i].time_sec - t);
        if (d < best_dt) {
            best_dt = d;
            best_i  = i;
        }
    }
    return best_i;
}

bool remove_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    duration_sec,
    bool      dynamic_tempo) {
    if (grid.bar_pivots.size() <= 1 || pivot_index >= grid.bar_pivots.size()) {
        return false;
    }
    grid.bar_pivots.erase(grid.bar_pivots.begin() + static_cast<ptrdiff_t>(pivot_index));
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);
    return true;
}

void move_bar_pivot(
    BeatGrid& grid,
    size_t    pivot_index,
    double    new_time_sec,
    double    duration_sec,
    bool      dynamic_tempo) {
    if (pivot_index >= grid.bar_pivots.size()) return;
    const auto&  pv       = grid.bar_pivots[pivot_index];
    const double beat_sec = 60.0 / std::clamp(pv.bpm > 1.0 ? pv.bpm : 120.0, 30.0, 300.0);
    const double min_gap  = std::max(0.15, beat_sec * 0.50);
    const double lo       = (pivot_index > 0) ? (grid.bar_pivots[pivot_index - 1].time_sec + min_gap) : 0.0;
    const double hi       = (pivot_index + 1 < grid.bar_pivots.size())
                                ? (grid.bar_pivots[pivot_index + 1].time_sec - min_gap)
                                : std::max(lo + 0.1, duration_sec);
    grid.bar_pivots[pivot_index].time_sec = std::clamp(new_time_sec, lo, std::max(lo, hi));
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);
}

void adjust_pivot_bpm_from_shadow(
    BeatGrid& grid,
    size_t    pivot_index,
    int       bar_offset,
    double    target_shadow_time_sec,
    double    duration_sec,
    bool      dynamic_tempo) {
    if (pivot_index >= grid.bar_pivots.size() || bar_offset == 0) return;
    auto& pv = grid.bar_pivots[pivot_index];
    const int    abs_k  = std::abs(bar_offset);
    const double raw_dt = (bar_offset > 0) ? (target_shadow_time_sec - pv.time_sec)
                                           : (pv.time_sec - target_shadow_time_sec);
    const double min_dt = (60.0 / 300.0) * static_cast<double>(pv.beats_per_bar) * static_cast<double>(abs_k);
    const double max_dt = (60.0 / 30.0) * static_cast<double>(pv.beats_per_bar) * static_cast<double>(abs_k);
    const double dt     = std::clamp(raw_dt, min_dt, max_dt);
    const double bar_s  = dt / static_cast<double>(abs_k);
    const double bpm    = std::clamp((60.0 * static_cast<double>(pv.beats_per_bar)) / bar_s, 30.0, 300.0);
    pv.bpm              = std::round(bpm * 1000.0) / 1000.0;
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);
}

void set_pivot_tempo_and_meter(
    BeatGrid& grid,
    size_t    pivot_index,
    double    bpm,
    int       beats_per_bar,
    int       beat_unit,
    double    duration_sec,
    bool      dynamic_tempo) {
    if (pivot_index >= grid.bar_pivots.size()) return;
    auto& pv         = grid.bar_pivots[pivot_index];
    pv.bpm           = std::round(std::clamp(bpm, 30.0, 300.0) * 1000.0) / 1000.0;
    pv.beats_per_bar = std::clamp(beats_per_bar, 1, 16);
    pv.beat_unit     = (beat_unit == 2 || beat_unit == 4 || beat_unit == 8 || beat_unit == 16) ? beat_unit : 4;
    rebuild_grid_from_pivots(grid, duration_sec, dynamic_tempo);
}

BeatGrid rebuild_grid_metadata(
    BeatGrid grid,
    double   duration_sec,
    bool     dynamic_tempo) {
    grid.beats_per_bar = std::clamp(grid.beats_per_bar, 1, 16);
    grid.beat_unit     = (grid.beat_unit == 2 || grid.beat_unit == 4 || grid.beat_unit == 8 || grid.beat_unit == 16)
                             ? grid.beat_unit
                             : 4;

    std::sort(grid.beats_sec.begin(), grid.beats_sec.end());
    std::sort(grid.downbeats_sec.begin(), grid.downbeats_sec.end());

    std::vector<double> dedup_beats;
    dedup_beats.reserve(grid.beats_sec.size());
    for (double b : grid.beats_sec) {
        if (b < -1e-4) continue;
        const double bc = std::max(0.0, b);
        if (dedup_beats.empty() || (bc - dedup_beats.back()) > 0.04) {
            dedup_beats.push_back(bc);
        }
    }
    grid.beats_sec = std::move(dedup_beats);

    if (grid.beats_sec.size() < 2) {
        const double bpm = std::clamp(grid.median_bpm > 1.0 ? grid.median_bpm : 120.0, 30.0, 300.0);
        grid.median_bpm  = std::round(bpm * 1000.0) / 1000.0;
        grid.tempo_segments = {{0.0, grid.median_bpm}};
        return grid;
    }

    std::vector<double> valid_ibis;
    valid_ibis.reserve(grid.beats_sec.size());
    for (size_t i = 0; i + 1 < grid.beats_sec.size(); ++i) {
        const double dt = grid.beats_sec[i + 1] - grid.beats_sec[i];
        if (dt >= 0.12 && dt <= 2.5) valid_ibis.push_back(dt);
    }
    const double med_ibi = valid_ibis.empty() ? (60.0 / std::clamp(grid.median_bpm, 30.0, 300.0))
                                              : vector_median(valid_ibis);
    const double med_bpm = std::clamp(60.0 / std::max(1e-3, med_ibi), 30.0, 300.0);
    grid.median_bpm      = std::round(med_bpm * 1000.0) / 1000.0;

    std::vector<TempoSegment> segments;
    if (!dynamic_tempo || grid.beats_sec.size() < 3) {
        segments.push_back({0.0, grid.median_bpm});
    } else {
        std::vector<double> raw_bpms;
        raw_bpms.reserve(grid.beats_sec.size());
        for (size_t i = 0; i + 1 < grid.beats_sec.size(); ++i) {
            const double dt = std::max(1e-3, grid.beats_sec[i + 1] - grid.beats_sec[i]);
            raw_bpms.push_back(std::clamp(60.0 / dt, 30.0, 300.0));
        }
        std::vector<double> smoothed = raw_bpms;
        for (size_t i = 1; i + 1 < raw_bpms.size(); ++i) {
            smoothed[i] = vector_median({raw_bpms[i - 1], raw_bpms[i], raw_bpms[i + 1]});
        }
        for (size_t i = 0; i < smoothed.size(); ++i) {
            const double t_seg   = (i == 0) ? 0.0 : grid.beats_sec[i];
            const double rounded = std::round(smoothed[i] * 100.0) / 100.0;
            if (segments.empty() || std::abs(rounded - segments.back().bpm) >= 0.25) {
                segments.push_back({std::max(0.0, t_seg), rounded});
            }
        }
    }
    if (segments.empty()) segments.push_back({0.0, grid.median_bpm});
    grid.tempo_segments = std::move(segments);
    (void)duration_sec;
    return grid;
}

BeatGrid make_regular_beat_grid(
    double bpm,
    int    beats_per_bar,
    int    beat_unit,
    double first_downbeat_sec,
    double duration_sec) {
    BeatGrid grid;
    grid.median_bpm    = std::round(std::clamp(bpm, 30.0, 300.0) * 1000.0) / 1000.0;
    grid.beats_per_bar = std::clamp(beats_per_bar, 1, 16);
    grid.beat_unit     = beat_unit;
    grid.bar_pivots    = {BarPivot{std::max(0.0, first_downbeat_sec), grid.median_bpm, grid.beats_per_bar, grid.beat_unit}};
    rebuild_grid_from_pivots(grid, duration_sec, false);
    return grid;
}

void set_grid_meter(
    BeatGrid& grid,
    int       beats_per_bar,
    int       beat_unit,
    int       phase_delta,
    double    duration_sec,
    bool      dynamic_tempo) {
    const int bpb      = std::clamp(beats_per_bar, 1, 16);
    grid.beats_per_bar = bpb;
    grid.beat_unit     = beat_unit;

    if (!grid.bar_pivots.empty()) {
        for (auto& pv : grid.bar_pivots) {
            pv.beats_per_bar = bpb;
            pv.beat_unit     = beat_unit;
            if (phase_delta != 0) {
                const double beat_sec = 60.0 / std::clamp(pv.bpm > 1.0 ? pv.bpm : 120.0, 30.0, 300.0);
                pv.time_sec           = std::max(0.0, pv.time_sec + static_cast<double>(phase_delta) * beat_sec);
            }
        }
        const double dur = duration_sec > 0.1 ? duration_sec : (grid.beats_sec.empty() ? 10.0 : grid.beats_sec.back());
        rebuild_grid_from_pivots(grid, dur, dynamic_tempo);
        return;
    }
    if (grid.beats_sec.empty()) return;
    grid = rebuild_grid_metadata(std::move(grid), duration_sec, dynamic_tempo);
}

void scale_grid_tempo(
    BeatGrid& grid,
    double    multiplier,
    double    duration_sec,
    bool      dynamic_tempo) {
    if (multiplier <= 0.1) return;
    if (!grid.bar_pivots.empty()) {
        for (auto& pv : grid.bar_pivots) {
            pv.bpm = std::clamp((pv.bpm > 1.0 ? pv.bpm : 120.0) * multiplier, 30.0, 300.0);
        }
        const double dur = duration_sec > 0.1 ? duration_sec : (grid.beats_sec.empty() ? 10.0 : grid.beats_sec.back());
        rebuild_grid_from_pivots(grid, dur, dynamic_tempo);
        return;
    }
    if (grid.beats_sec.size() < 2) return;
    const int bpb = std::clamp(grid.beats_per_bar, 1, 16);
    double first_db = grid.downbeats_sec.empty() ? grid.beats_sec.front() : grid.downbeats_sec.front();
    grid = make_regular_beat_grid(grid.median_bpm * multiplier, bpb, grid.beat_unit, first_db, duration_sec);
}

BeatGrid slice_beat_grid(
    const BeatGrid& source_grid,
    double          start_sec,
    double          end_sec,
    bool            dynamic_tempo) {
    const double s0  = std::max(0.0, start_sec);
    const double dur = std::max(0.1, end_sec - s0);

    BeatGrid out;
    out.beats_per_bar = std::clamp(source_grid.beats_per_bar, 1, 16);
    out.beat_unit     = source_grid.beat_unit > 0 ? source_grid.beat_unit : 4;
    out.median_bpm    = source_grid.median_bpm > 1.0 ? source_grid.median_bpm : 120.0;

    for (double b : source_grid.beats_sec) {
        const double sb = b - s0;
        if (sb >= -0.005 && sb <= dur + 0.75) {
            const double clamped = std::max(0.0, sb);
            if (out.beats_sec.empty() || clamped > out.beats_sec.back() + 0.02) {
                out.beats_sec.push_back(clamped);
            }
        }
    }
    for (double db : source_grid.downbeats_sec) {
        const double sdb = db - s0;
        if (sdb >= -0.005 && sdb <= dur + 0.75) {
            const double clamped = std::max(0.0, sdb);
            if (out.downbeats_sec.empty() || clamped > out.downbeats_sec.back() + 0.02) {
                out.downbeats_sec.push_back(clamped);
            }
        }
    }
    for (const auto& pv : source_grid.bar_pivots) {
        const double spv = pv.time_sec - s0;
        if (spv >= -0.005 && spv <= dur + 0.75) {
            const double clamped = std::max(0.0, spv);
            if (out.bar_pivots.empty() || clamped > out.bar_pivots.back().time_sec + 0.05) {
                BarPivot cp = pv;
                cp.time_sec = clamped;
                out.bar_pivots.push_back(cp);
            }
        }
    }
    if (out.bar_pivots.empty() && !out.downbeats_sec.empty()) {
        BarPivot active{out.downbeats_sec.front(), out.median_bpm, out.beats_per_bar, out.beat_unit};
        for (const auto& pv : source_grid.bar_pivots) {
            if (pv.time_sec <= s0 + 0.01) {
                active.bpm           = pv.bpm;
                active.beats_per_bar = pv.beats_per_bar;
                active.beat_unit     = pv.beat_unit;
            }
        }
        out.bar_pivots.push_back(active);
        out.median_bpm    = active.bpm;
        out.beats_per_bar = active.beats_per_bar;
        out.beat_unit     = active.beat_unit;
    }

    if (out.beats_sec.size() < 2) {
        return make_regular_beat_grid(out.median_bpm, out.beats_per_bar, out.beat_unit, 0.0, dur);
    }
    if (out.downbeats_sec.empty()) {
        for (size_t i = 0; i < out.beats_sec.size(); i += static_cast<size_t>(out.beats_per_bar)) {
            out.downbeats_sec.push_back(out.beats_sec[i]);
        }
    }
    if (out.bar_pivots.size() <= 1 && source_grid.bar_pivots.size() <= 1) {
        out.tempo_segments = {{0.0, out.bar_pivots.empty() ? out.median_bpm : out.bar_pivots.front().bpm}};
        return out;
    }
    return rebuild_grid_metadata(std::move(out), dur, dynamic_tempo);
}

void normalize_duck_regions(std::vector<DuckRegion>& regions, double max_duration_sec) {
    std::vector<DuckRegion> cleaned;
    cleaned.reserve(regions.size());
    for (auto r : regions) {
        if (r.start_sec > r.end_sec) std::swap(r.start_sec, r.end_sec);
        r.start_sec = std::clamp(r.start_sec, 0.0, std::max(0.0, max_duration_sec));
        r.end_sec   = std::clamp(r.end_sec, 0.0, std::max(0.0, max_duration_sec));
        r.gain_db   = std::clamp(r.gain_db, -96.0f, 12.0f);
        r.fade_ms   = std::clamp(r.fade_ms, 2.0f, 500.0f);
        if (r.duration() >= 0.015) {
            cleaned.push_back(r);
        }
    }
    std::sort(cleaned.begin(), cleaned.end(), [](const DuckRegion& a, const DuckRegion& b) {
        return a.start_sec < b.start_sec;
    });
    regions.clear();
    for (const auto& r : cleaned) {
        // Merge overlapping regions only if their target gain is nearly identical
        if (!regions.empty() && r.start_sec <= regions.back().end_sec + 0.01 &&
            std::abs(r.gain_db - regions.back().gain_db) < 0.5f) {
            regions.back().end_sec = std::max(regions.back().end_sec, r.end_sec);
            regions.back().fade_ms = std::max(regions.back().fade_ms, r.fade_ms);
        } else {
            regions.push_back(r);
        }
    }
}

float evaluate_duck_gain_at(const std::vector<DuckRegion>& regions, double t_sec) {
    float g = 1.0f;
    for (const auto& r : regions) {
        if (t_sec < r.start_sec) break; // Regions are sorted by start_sec
        if (t_sec > r.end_sec) continue;
        const double dur = r.end_sec - r.start_sec;
        if (dur <= 1e-6) continue;
        const double fade_s = std::min(static_cast<double>(r.fade_ms) * 0.001, 0.5 * dur);
        const float target  = r.linear_gain();
        float local_g = target;
        if (fade_s > 1e-6) {
            if (t_sec - r.start_sec < fade_s) {
                const double u = (t_sec - r.start_sec) / fade_s; // 0 -> 1
                const float  w = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
                local_g        = 1.0f + w * (target - 1.0f);
            } else if (r.end_sec - t_sec < fade_s) {
                const double u = (r.end_sec - t_sec) / fade_s; // 0 -> 1 from right edge inward
                const float  w = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
                local_g        = 1.0f + w * (target - 1.0f);
            }
        }
        g = std::min(g, local_g);
    }
    return g;
}

StereoBuffer apply_duck_regions(
    const StereoBuffer&            src,
    const std::vector<DuckRegion>& regions) {
    StereoBuffer out = src;
    if (out.empty() || regions.empty() || out.sample_rate <= 0) return out;
    const size_t n     = out.num_frames();
    const bool   has_r = (out.right.size() == n);
    const double inv_sr = 1.0 / static_cast<double>(out.sample_rate);
    for (size_t i = 0; i < n; ++i) {
        const float g = evaluate_duck_gain_at(regions, static_cast<double>(i) * inv_sr);
        if (g != 1.0f) {
            out.left[i] *= g;
            if (has_r) out.right[i] *= g;
        }
    }
    return out;
}

StereoBuffer slice_stereo_buffer(
    const StereoBuffer& src,
    double              start_sec,
    double              end_sec) {
    if (src.empty() || src.sample_rate <= 0) return src;
    const size_t n  = src.num_frames();
    const size_t f0 = static_cast<size_t>(std::clamp<int64_t>(
        std::llround(std::max(0.0, start_sec) * src.sample_rate), 0, static_cast<int64_t>(n)));
    const double eff_end = (end_sec > start_sec + 0.05) ? end_sec : src.duration_sec();
    const size_t f1 = static_cast<size_t>(std::clamp<int64_t>(
        std::llround(eff_end * src.sample_rate), static_cast<int64_t>(f0), static_cast<int64_t>(n)));
    if (f1 <= f0) return src;

    StereoBuffer out;
    out.sample_rate = src.sample_rate;
    out.left.assign(src.left.begin() + static_cast<ptrdiff_t>(f0), src.left.begin() + static_cast<ptrdiff_t>(f1));
    if (src.right.size() == n) {
        out.right.assign(src.right.begin() + static_cast<ptrdiff_t>(f0), src.right.begin() + static_cast<ptrdiff_t>(f1));
    } else {
        out.right = out.left;
    }
    return out;
}

} // namespace stem
