#include "core/beat_grid.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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
    const bool has_rms    = (rms_db_50fps != nullptr && !rms_db_50fps->empty() && rms_fps > 1.0);
    float      sil_thresh = -62.0f;
    std::vector<ScoredPeak> beats_pk = beats_all;
    std::vector<ScoredPeak> downs_pk = downs_all;
    if (has_rms) {
        std::vector<float> sorted_rms = *rms_db_50fps;
        std::sort(sorted_rms.begin(), sorted_rms.end());
        const float peak_db = sorted_rms[static_cast<size_t>(0.95 * static_cast<double>(sorted_rms.size() - 1))];
        sil_thresh          = std::max(-62.0f, peak_db - 45.0f);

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

    // 3. Single-Octave Beat-Augmented Bar-Chain Viterbi DP over merged beat + downbeat candidates.
    //    - Including all detected beats lets the chain hold its established bar phase smoothly when
    //      the neural downbeat head momentarily flips (e.g. beat 1 <-> beat 3 in a quiet verse or
    //      syncopated breakdown), preventing mid-bar / off-beat pivots.
    //    - Enforcing a single consistent tempo octave eliminates confusing sudden 2x / 0.5x BPM flips
    //      between pivots while still tracking genuine ritardandos/accelerandos (0.68x .. 1.48x).
    //    - Waveform RMS transition salience guides realignment pivots onto visible musical transitions
    //      and genuine pause/break re-entries.
    struct BarCandidate {
        double time_sec  = 0.0;
        double beat_prob = 0.0;
        double down_prob = 0.0;
        double trans     = 0.0; // [0..1] waveform transition salience from RMS envelope
    };

    std::vector<BarCandidate> cands;
    cands.reserve(beats_pk.size() + downs_pk.size());
    for (const auto& pk : beats_pk) {
        if (!cands.empty() && (pk.time_sec - cands.back().time_sec) < 0.06) {
            if (static_cast<double>(pk.prob) > cands.back().beat_prob) {
                cands.back().time_sec  = pk.time_sec;
                cands.back().beat_prob = pk.prob;
            }
        } else {
            cands.push_back({pk.time_sec, pk.prob, 0.0, 0.0});
        }
    }
    for (const auto& dp_pk : downs_pk) {
        int    best_i = -1;
        double best_d = 0.08;
        for (size_t i = 0; i < cands.size(); ++i) {
            const double dd = std::abs(cands[i].time_sec - dp_pk.time_sec);
            if (dd < best_d) {
                best_d = dd;
                best_i = static_cast<int>(i);
            }
        }
        if (best_i >= 0) {
            cands[static_cast<size_t>(best_i)].down_prob =
                std::max(cands[static_cast<size_t>(best_i)].down_prob, static_cast<double>(dp_pk.prob));
        } else {
            cands.push_back({dp_pk.time_sec, dp_pk.prob, dp_pk.prob, 0.0});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const BarCandidate& a, const BarCandidate& b) {
        return a.time_sec < b.time_sec;
    });

    auto rms_quantile = [&](double t0, double t1, double q) -> double {
        if (!has_rms) return -20.0;
        const int n  = static_cast<int>(rms_db_50fps->size());
        const int i0 = std::clamp(static_cast<int>(std::llround(t0 * rms_fps)), 0, n);
        const int i1 = std::clamp(static_cast<int>(std::llround(t1 * rms_fps)), 0, n);
        if (i1 <= i0) return -120.0;
        std::vector<float> win(rms_db_50fps->begin() + i0, rms_db_50fps->begin() + i1);
        const size_t k = static_cast<size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(win.size() - 1));
        std::nth_element(win.begin(), win.begin() + static_cast<ptrdiff_t>(k), win.end());
        return static_cast<double>(win[k]);
    };

    if (has_rms) {
        const double w_sec   = std::clamp(1.5 * T_bar, 1.2, 3.0);
        const double gap_win = std::min(0.8, 0.55 * T_bar);
        for (auto& c : cands) {
            const double t          = c.time_sec;
            const double r_pre      = rms_quantile(t - w_sec, t - 0.10, 0.50);
            const double r_post     = rms_quantile(t + 0.08, t + w_sec, 0.50);
            const double r_gap      = rms_quantile(t - gap_win, t - 0.06, 0.35);
            const double delta_db   = std::abs(r_post - r_pre);
            const double reentry_db = std::max(0.0, std::min(r_pre, r_post) - r_gap);
            double       tr         = std::max((delta_db - 2.5) / 7.5, (reentry_db - 7.0) / 10.0);
            if (r_pre <= static_cast<double>(sil_thresh) + 5.0 &&
                r_post >= static_cast<double>(sil_thresh) + 15.0) {
                tr = 1.0;
            }
            c.trans = std::clamp(tr, 0.0, 1.0);
        }
    }

    enum class StepKind : uint8_t { Start, Normal, Jump, Partial, Break };
    struct ParentLink {
        int      prev_i = -1;
        StepKind kind   = StepKind::Start;
        int      n_val  = 0;
    };

    const size_t N = cands.size();
    constexpr double kInf = 1e18;
    std::vector<double>     dp_cost(N, kInf);
    std::vector<ParentLink> parent(N);

    std::vector<double> pref_dp2(N + 1, 0.0), pref_dp3(N + 1, 0.0);
    for (size_t k = 0; k < N; ++k) {
        const double p2 = cands[k].down_prob * cands[k].down_prob;
        pref_dp2[k + 1] = pref_dp2[k] + p2;
        pref_dp3[k + 1] = pref_dp3[k] + p2 * cands[k].down_prob;
    }

    // Balanced beat + downbeat hit reward: a real beat preserving the established bar phase
    // earns -0.58 while a confirmed downbeat earns -1.16 (delta 0.58/bar), locking onto the
    // global downbeat phase without breaking mid-bar on brief beat-1 <-> beat-3 flips.
    auto hit_reward = [&](size_t idx) -> double {
        const double bp  = cands[idx].beat_prob;
        const double dpr = cands[idx].down_prob;
        return -0.58 * (bp * bp) - 0.58 * (dpr * dpr);
    };

    for (size_t i = 0; i < N; ++i) {
        const double non_db_pen = (cands[i].down_prob < 0.5) ? 2.0 : 0.0;
        dp_cost[i] = 0.45 * pref_dp2[i] + non_db_pen + hit_reward(i);
    }

    for (size_t i = 0; i < N; ++i) {
        const double base = dp_cost[i];
        if (base >= kInf * 0.5) continue;
        const double ti  = cands[i].time_sec;
        const double dpi = cands[i].down_prob;
        int long_gap_db_seen = 0;

        for (size_t j = i + 1; j < N; ++j) {
            const double tj = cands[j].time_sec;
            const double dt = tj - ti;
            if (dt < 0.22 * T_bar) continue;

            const double dpj          = cands[j].down_prob;
            const double trj          = cands[j].trans;
            const double hr           = hit_reward(j);
            const double inter_strong = 0.04 * (pref_dp3[j] - pref_dp3[i + 1]);
            const double skip_mid_dp2 = pref_dp2[j] - pref_dp2[i + 1];

            // Bridge across genuine multi-bar pauses / silence breakdowns (> 4.5 bars)
            // directly to the first confirmed re-entry downbeats.
            if (dt > 4.5 * T_bar) {
                if (dpj >= 0.70) {
                    ++long_gap_db_seen;
                    if (skip_mid_dp2 <= 1.2) {
                        const double cand = base + 3.0 + 0.4 * skip_mid_dp2 + hr;
                        if (cand < dp_cost[j]) {
                            dp_cost[j] = cand;
                            parent[j]  = {static_cast<int>(i), StepKind::Break, 0};
                        }
                    }
                    if (long_gap_db_seen >= 3 || skip_mid_dp2 > 1.2) break;
                }
                continue;
            }

            const int    nb_ij      = count_beats_in(ti, tj);
            const double ratio      = dt / T_bar;
            double       best_trans = kInf;
            StepKind     best_kind  = StepKind::Break;
            int          best_n     = 0;

            // Case 1: Normal 1-bar step — strict beat-count & single-octave protection.
            // - Confirmed downbeat landing with exact beat count: allows real tempo shifts [0.68..1.48]
            // - Non-downbeat phase-keeping beat: tight steady tempo [0.90..1.12] so extra-beat glitches
            //   never sneak off-beat by faking a tempo jump
            // - Strong downbeat pair with +/-1 beat jitter: [0.84..1.18]
            const bool exact_beats   = (nb_ij == beats_per_bar);
            const bool db_exact_bar  = exact_beats && (dpj >= 0.65) && (ratio >= 0.68 && ratio <= 1.48);
            const bool phase_keep    = (ratio >= 0.90 && ratio <= 1.12) && (nb_ij >= 1 && nb_ij <= beats_per_bar + 2);
            const bool strong_db_bar = (ratio >= 0.84 && ratio <= 1.18) && (dpi >= 0.85 && dpj >= 0.85) &&
                                       (std::abs(nb_ij - beats_per_bar) <= 1);
            if (db_exact_bar || phase_keep || strong_db_bar) {
                const double dev     = ratio - 1.0;
                const bool   in_core = (ratio >= 0.82 && ratio <= 1.20);
                double       c       = (in_core ? (14.0 * dev * dev) : (0.40 + 4.5 * dev * dev)) + inter_strong;
                if (!exact_beats) c += 0.12;
                if (c < best_trans) {
                    best_trans = c;
                    best_kind  = StepKind::Normal;
                    best_n     = 1;
                }
            }

            // Case 2: Missed 1..3 bars (2..4 bar jump at the SAME tempo octave).
            // Tight tolerance (< 0.22 bars) prevents (nj*bpb +/- 1) beats from masquerading as nj bars.
            for (int n_jump = 2; n_jump <= 4; ++n_jump) {
                const double tol = std::min(0.08 * static_cast<double>(n_jump), 0.22);
                if (std::abs(ratio - static_cast<double>(n_jump)) <= tol) {
                    if (nb_ij >= n_jump * beats_per_bar - 2 && nb_ij != n_jump * beats_per_bar &&
                        std::abs(ratio - static_cast<double>(nb_ij) / static_cast<double>(beats_per_bar)) + 0.05 <
                            std::abs(ratio - static_cast<double>(n_jump))) {
                        continue;
                    }
                    const double dev = (ratio - static_cast<double>(n_jump)) / static_cast<double>(n_jump);
                    const double c   = 1.15 * static_cast<double>(n_jump - 1) +
                                       22.0 * dev * dev + 0.35 * skip_mid_dp2;
                    if (c < best_trans) {
                        best_trans = c;
                        best_kind  = StepKind::Jump;
                        best_n     = n_jump;
                    }
                }
            }

            // Case 3: Genuine partial / transition bar (conservative to protect established bar phase!)
            const int k_beats = static_cast<int>(std::llround(ratio * static_cast<double>(beats_per_bar)));
            if (k_beats >= 1 && k_beats <= 2 * beats_per_bar &&
                (k_beats % beats_per_bar != 0) && dpi >= 0.65 && dpj >= 0.72) {
                const double frac_err =
                    std::abs(ratio - (static_cast<double>(k_beats) / static_cast<double>(beats_per_bar)));
                if (frac_err <= 0.12 && std::abs(nb_ij - k_beats) <= 1) {
                    const double c_base = (!has_rms || trj >= 0.55) ? 5.5 : 11.5;
                    const double c      = c_base + 18.0 * frac_err * frac_err + 0.45 * skip_mid_dp2;
                    if (c < best_trans) {
                        best_trans = c;
                        best_kind  = StepKind::Partial;
                        best_n     = k_beats;
                    }
                }
            }

            // Case 4: Pause / dramatic silence dip realignment break (never fires on unbroken grooves!)
            if (has_rms && dt >= 1.5 * T_bar && dpj >= 0.70) {
                const double gap_low  = rms_quantile(ti + 0.15, tj - 0.15, 0.15);
                const double pre_lvl  = rms_quantile(ti - 1.5, ti - 0.08, 0.50);
                const double post_lvl = rms_quantile(tj + 0.08, tj + 1.5, 0.50);
                const double ref_lvl  = std::min(pre_lvl, post_lvl);
                if ((ref_lvl - gap_low >= 10.0) && (post_lvl - gap_low >= 12.0)) {
                    const double c = 3.0 + 0.4 * skip_mid_dp2;
                    if (c < best_trans) {
                        best_trans = c;
                        best_kind  = StepKind::Break;
                        best_n     = 0;
                    }
                }
            }

            if (best_trans < kInf * 0.5) {
                const double cand = base + best_trans + hr;
                if (cand < dp_cost[j]) {
                    dp_cost[j] = cand;
                    parent[j]  = {static_cast<int>(i), best_kind, best_n};
                }
            }
        }
    }

    size_t best_end_i = (N > 0) ? (N - 1) : 0;
    double best_val   = kInf;
    for (size_t i = 0; i < N; ++i) {
        const double tail_pen = 0.45 * (pref_dp2[N] - pref_dp2[i + 1]);
        const double val      = dp_cost[i] + tail_pen;
        if (val < best_val) {
            best_val   = val;
            best_end_i = i;
        }
    }

    struct ChainNode {
        double   time_sec  = 0.0;
        double   beat_prob = 1.0;
        double   down_prob = 1.0;
        double   trans     = 0.0;
        StepKind step      = StepKind::Start;
        int      n_val     = 0;
    };
    std::vector<ChainNode> chain;
    if (N > 0) {
        int ci = static_cast<int>(best_end_i);
        while (ci >= 0) {
            const auto& pl = parent[static_cast<size_t>(ci)];
            const auto& c  = cands[static_cast<size_t>(ci)];
            chain.push_back({c.time_sec, c.beat_prob, c.down_prob, c.trans, pl.kind, pl.n_val});
            if (pl.prev_i < 0) break;
            ci = pl.prev_i;
        }
        std::reverse(chain.begin(), chain.end());
    }

    // 4. Split chain into phase-contiguous runs ONLY at genuine partial bars or pause/rubato breaks
    struct RunBar {
        int    k        = 0;
        double time_sec = 0.0;
        double prob     = 1.0;
        double trans    = 0.0;
    };
    struct BarRun {
        std::vector<RunBar> bars;
    };

    std::vector<BarRun> runs;
    if (!chain.empty()) {
        BarRun cur;
        const double w0 = std::max(chain[0].beat_prob, chain[0].down_prob);
        cur.bars.push_back({0, chain[0].time_sec, w0, chain[0].trans});
        for (size_t idx = 1; idx < chain.size(); ++idx) {
            const auto&  cn = chain[idx];
            const double wp = 0.40 * cn.beat_prob + 0.60 * std::max(cn.beat_prob * 0.75, cn.down_prob);
            if (cn.step == StepKind::Normal || cn.step == StepKind::Jump) {
                cur.bars.push_back({cur.bars.back().k + std::max(1, cn.n_val), cn.time_sec, wp, cn.trans});
            } else {
                runs.push_back(std::move(cur));
                cur = BarRun{};
                cur.bars.push_back({0, cn.time_sec, wp, cn.trans});
            }
        }
        runs.push_back(std::move(cur));
    }

    // Merge any 1-bar boundary run into an immediately adjacent successor at matching 1-bar spacing
    std::vector<BarRun> merged_runs;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        if (runs[ri].bars.size() == 1 && ri + 1 < runs.size()) {
            const double dt_gap = runs[ri + 1].bars.front().time_sec - runs[ri].bars.front().time_sec;
            if (dt_gap >= 0.80 * T_bar && dt_gap <= 1.22 * T_bar) {
                std::vector<RunBar> shifted;
                shifted.reserve(runs[ri + 1].bars.size() + 1);
                shifted.push_back({0, runs[ri].bars.front().time_sec, runs[ri].bars.front().prob, runs[ri].bars.front().trans});
                for (const auto& rb : runs[ri + 1].bars) {
                    shifted.push_back({rb.k + 1, rb.time_sec, rb.prob, rb.trans});
                }
                runs[ri + 1].bars = std::move(shifted);
                continue;
            }
        }
        merged_runs.push_back(std::move(runs[ri]));
    }
    runs = std::move(merged_runs);

    std::vector<BarPivot> pivots;
    const double nom_bpm_global = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, T_bar), 30.0, 300.0);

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
        double t0_f = ts.front(), sl_f = T_bar;
        if (run.bars.size() >= 2) {
            std::tie(t0_f, sl_f) = huber_fit_line(ks, ts, ws);
        }
        const double bpm_f = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / std::max(0.1, sl_f), 30.0, 300.0);
        pivots.push_back(BarPivot{std::max(0.0, t0_f), std::round(bpm_f * 1000.0) / 1000.0, beats_per_bar, beat_unit});
    } else {
        // 5. Optimal Sparse Transition-Aware Piecewise-Linear Pivot DP + Joint Tridiagonal Spline Refit
        //    + Iterative Redundant Knot Pruning on each phase-contiguous run.
        //    Every knot inside a run lies on an EXACT integer bar index `ks[bps[s]]` (multiples of
        //    `beats_per_bar` beats!), and big visible waveform transitions are preferred when placing knots.
        for (size_t r_idx = 0; r_idx < runs.size(); ++r_idx) {
            const auto&  run = runs[r_idx];
            const size_t L   = run.bars.size();
            if (L == 0) continue;

            if (L == 1) {
                if (r_idx + 1 < runs.size()) {
                    const double gap = runs[r_idx + 1].bars.front().time_sec - run.bars.front().time_sec;
                    if (gap >= 0.80 * T_bar && gap <= 2.2 * T_bar) {
                        pivots.push_back(BarPivot{std::max(0.0, run.bars.front().time_sec),
                                                  std::round(nom_bpm_global * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                    }
                } else if (pivots.empty()) {
                    pivots.push_back(BarPivot{std::max(0.0, run.bars.front().time_sec),
                                              std::round(nom_bpm_global * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                }
                continue;
            }

            std::vector<int>    ks(L);
            std::vector<double> ts(L), ws(L), trs(L);
            for (size_t i = 0; i < L; ++i) {
                ks[i]  = run.bars[i].k;
                ts[i]  = run.bars[i].time_sec;
                ws[i]  = std::max(0.2, run.bars[i].prob * run.bars[i].prob);
                trs[i] = run.bars[i].trans;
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
            if (p95_e <= 0.038 && max_e <= 0.075 && slope_fit >= 0.64 * T_bar && slope_fit <= 1.56 * T_bar) {
                const double bpm_fit = std::clamp((60.0 * static_cast<double>(beats_per_bar)) / slope_fit, 30.0, 300.0);
                pivots.push_back(BarPivot{std::max(0.0, t0_fit), std::round(bpm_fit * 1000.0) / 1000.0, beats_per_bar, beat_unit});
                continue;
            }

            // Transition-aware piecewise-linear DP for live-band drift / expressive tempo shifts
            constexpr double kCPivot  = 11.5;
            constexpr double kSigma   = 0.025;
            constexpr int    kMinBars = 4;

            std::vector<double> seg_dp(L, kInf);
            std::vector<int>    seg_par(L, -1);
            seg_dp[0] = 0.0;

            for (size_t a = 0; a + 1 < L; ++a) {
                if (seg_dp[a] >= kInf * 0.5) continue;
                for (size_t b = a + 1; b < L; ++b) {
                    const int span_k = ks[b] - ks[a];
                    if (span_k <= 0) continue;
                    if (b + 1 < L && span_k < kMinBars) continue;
                    // Avoid spawning tiny 1-2 bar fade-out tail pivots at the end of a run
                    if (a > 0 && b + 1 == L && span_k < 3) continue;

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

                    // Single-octave slope bounds [0.64..1.56] allow genuine ritardandos/accelerandos
                    // while preventing 2x / 0.5x octave jumps.
                    if (sl < 0.64 * T_bar || sl > 1.56 * T_bar) continue;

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

                    double piv_pen = 0.0;
                    if (a > 0) {
                        const double phrase_bonus = (span_k % 4 == 0) ? 0.8 : 0.0;
                        piv_pen = std::max(5.5, kCPivot - 3.5 * trs[a] - phrase_bonus);
                    }
                    const double cand = seg_dp[a] + piv_pen + err_sum;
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
                    if (std::abs(bpm_r - bpm_l) < 0.85) {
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
        pivots.push_back(BarPivot{std::max(0.0, dbs.front()), std::round(nom_bpm_global * 1000.0) / 1000.0, beats_per_bar, beat_unit});
    }

    // Single-octave BPM consistency guard: fold any outlier pivot back into the song's dominant tempo octave
    // so auto-generated pivots never surprise the user with sudden 2x / 0.5x BPM jumps.
    if (pivots.size() > 1) {
        std::vector<double> p_bpms, p_ws;
        p_bpms.reserve(pivots.size());
        p_ws.reserve(pivots.size());
        for (size_t i = 0; i < pivots.size(); ++i) {
            const double t0 = pivots[i].time_sec;
            const double t1 = (i + 1 < pivots.size()) ? pivots[i + 1].time_sec : std::max(duration_sec, t0 + T_bar);
            p_bpms.push_back(pivots[i].bpm);
            p_ws.push_back(std::max(0.1, t1 - t0));
        }
        const double dom_bpm = weighted_median(p_bpms, p_ws);
        for (auto& pv : pivots) {
            while (pv.bpm > dom_bpm * 1.65 && pv.bpm * 0.5 >= 30.0) pv.bpm *= 0.5;
            while (pv.bpm < dom_bpm * 0.60 && pv.bpm * 2.0 <= 300.0) pv.bpm *= 2.0;
            pv.bpm = std::round(std::clamp(pv.bpm, 30.0, 300.0) * 1000.0) / 1000.0;
        }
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

PivotDragResult preview_drag_bar_pivot(
    const BeatGrid& orig_grid,
    size_t          orig_pivot_index,
    double          raw_time_sec,
    double          duration_sec,
    double          song_start_sec,
    double          song_end_sec,
    double          pivot_snap_tol_sec,
    double          marker_snap_tol_sec,
    bool            ctrl_bpm_grid_snap,
    double          bpm_grid_step_beats,
    BeatGrid&       out_grid,
    bool            dynamic_tempo) {
    PivotDragResult res;
    out_grid = orig_grid;
    if (orig_pivot_index >= orig_grid.bar_pivots.size()) return res;

    constexpr double kMinPivotGap = 0.15;
    const auto&      orig_pivots  = orig_grid.bar_pivots;
    const BarPivot   dragged_orig = orig_pivots[orig_pivot_index];
    const double     max_dur      = std::max(0.0, duration_sec);
    const double     clamped_raw  = std::clamp(raw_time_sec, 0.0, max_dur);
    const double     beat_sec     = 60.0 / std::clamp(dragged_orig.bpm > 1.0 ? dragged_orig.bpm : 120.0, 30.0, 300.0);

    auto collides_with_other = [&](double t, int skip_other = -1) -> bool {
        for (size_t j = 0; j < orig_pivots.size(); ++j) {
            if (j == orig_pivot_index || static_cast<int>(j) == skip_other) continue;
            if (std::abs(t - orig_pivots[j].time_sec) < kMinPivotGap + 1e-4) return true;
        }
        return false;
    };

    auto find_pivot_near = [](const BeatGrid& g, double t) -> size_t {
        size_t best_i = 0;
        double best_d = 1e9;
        for (size_t i = 0; i < g.bar_pivots.size(); ++i) {
            const double d = std::abs(g.bar_pivots[i].time_sec - t);
            if (d < best_d) { best_d = d; best_i = i; }
        }
        return best_i;
    };

    if (ctrl_bpm_grid_snap) {
        // Hold Ctrl: snap strictly to the dragged pivot's own BPM grid, ignoring other pivots for merging!
        const double step_beats = std::max(0.25, bpm_grid_step_beats);
        const double step_sec   = beat_sec * step_beats;
        const long long base_k  = static_cast<long long>(std::llround((clamped_raw - dragged_orig.time_sec) / step_sec));

        double best_t   = dragged_orig.time_sec;
        double best_err = 1e9;
        bool   found    = false;
        for (long long dk : {0LL, -1LL, 1LL, -2LL, 2LL}) {
            const double cand = dragged_orig.time_sec + static_cast<double>(base_k + dk) * step_sec;
            if (cand < -1e-4 || cand > max_dur + 1e-4) continue;
            const double ct = std::clamp(cand, 0.0, max_dur);
            if (collides_with_other(ct)) continue;
            const double err = std::abs(ct - clamped_raw);
            if (!found || err < best_err) {
                found    = true;
                best_err = err;
                best_t   = ct;
            }
            if (dk == 0) break; // Exact closest grid tick is free -> take immediately
        }

        out_grid.bar_pivots[orig_pivot_index].time_sec = best_t;
        rebuild_grid_from_pivots(out_grid, duration_sec, dynamic_tempo);
        res.new_pivot_index  = find_pivot_near(out_grid, best_t);
        res.applied_time_sec = (res.new_pivot_index < out_grid.bar_pivots.size())
                                   ? out_grid.bar_pivots[res.new_pivot_index].time_sec
                                   : best_t;
        res.snap_kind        = PivotDragSnapKind::BpmGrid;
        res.grid_step_offset = (res.applied_time_sec - dragged_orig.time_sec) / step_sec;
        return res;
    }

    // 1. Check snapping / merging into another pivot marker (deletes the non-dragged pivot!)
    if (pivot_snap_tol_sec > 0.0 && orig_pivots.size() > 1) {
        int    best_j = -1;
        double best_d = pivot_snap_tol_sec;
        for (size_t j = 0; j < orig_pivots.size(); ++j) {
            if (j == orig_pivot_index) continue;
            const double d = std::abs(clamped_raw - orig_pivots[j].time_sec);
            if (d <= best_d) {
                best_d = d;
                best_j = static_cast<int>(j);
            }
        }
        if (best_j >= 0) {
            const double target_t = std::clamp(orig_pivots[static_cast<size_t>(best_j)].time_sec, 0.0, max_dur);
            std::vector<BarPivot> next_pivots;
            next_pivots.reserve(orig_pivots.size());
            for (size_t m = 0; m < orig_pivots.size(); ++m) {
                if (m == orig_pivot_index || static_cast<int>(m) == best_j) continue;
                if (std::abs(orig_pivots[m].time_sec - target_t) < kMinPivotGap + 1e-4) continue;
                next_pivots.push_back(orig_pivots[m]);
            }
            BarPivot moved = dragged_orig;
            moved.time_sec = target_t;
            next_pivots.push_back(moved);

            out_grid.bar_pivots = std::move(next_pivots);
            rebuild_grid_from_pivots(out_grid, duration_sec, dynamic_tempo);
            res.new_pivot_index   = find_pivot_near(out_grid, target_t);
            res.applied_time_sec  = (res.new_pivot_index < out_grid.bar_pivots.size())
                                        ? out_grid.bar_pivots[res.new_pivot_index].time_sec
                                        : target_t;
            res.snap_kind         = PivotDragSnapKind::OtherPivotMerge;
            res.merged_orig_index = best_j;
            return res;
        }
    }

    // 2. Check snapping to other non-pivot markers (START, END, shadow bar markers) when close enough
    double            target_t  = clamped_raw;
    PivotDragSnapKind snap_kind = PivotDragSnapKind::None;
    int               snap_bar  = 0;

    if (marker_snap_tol_sec > 0.0) {
        double best_d = marker_snap_tol_sec;
        auto consider = [&](double cand_t, PivotDragSnapKind kind, int bar_num) {
            if (cand_t < 0.0 || cand_t > max_dur) return;
            if (collides_with_other(cand_t)) return;
            const double d = std::abs(clamped_raw - cand_t);
            if (d <= best_d) {
                best_d    = d;
                target_t  = cand_t;
                snap_kind = kind;
                snap_bar  = bar_num;
            }
        };

        if (song_start_sec >= 0.0 && song_start_sec <= max_dur) {
            consider(song_start_sec, PivotDragSnapKind::StartMarker, 0);
        }
        if (song_end_sec >= 0.0 && song_end_sec <= max_dur) {
            consider(song_end_sec, PivotDragSnapKind::EndMarker, 0);
        }
        for (size_t bi = 0; bi < orig_grid.downbeats_sec.size(); ++bi) {
            const double bt = orig_grid.downbeats_sec[bi];
            if (std::abs(bt - dragged_orig.time_sec) <= 0.025) continue;
            if (is_bar_pivot(orig_grid, bt, nullptr, 0.025)) continue;
            consider(bt, PivotDragSnapKind::ShadowBar, static_cast<int>(bi + 1));
        }
    }

    // 3. Zoomed-in collision guard: if not within merge snap tolerance yet still within rebuild_grid's
    //    0.15s deduplication radius of another pivot, stay cleanly outside so neither pivot is silently dropped.
    if (collides_with_other(target_t)) {
        double nearest_other = -1.0;
        double best_d        = 1e9;
        for (size_t j = 0; j < orig_pivots.size(); ++j) {
            if (j == orig_pivot_index) continue;
            const double d = std::abs(target_t - orig_pivots[j].time_sec);
            if (d < best_d) { best_d = d; nearest_other = orig_pivots[j].time_sec; }
        }
        if (nearest_other >= 0.0) {
            const double margin = kMinPivotGap + 0.002;
            const double side_t = (target_t < nearest_other) ? (nearest_other - margin) : (nearest_other + margin);
            const double clamped_side = std::clamp(side_t, 0.0, max_dur);
            target_t  = collides_with_other(clamped_side) ? dragged_orig.time_sec : clamped_side;
            snap_kind = PivotDragSnapKind::None;
            snap_bar  = 0;
        }
    }

    out_grid.bar_pivots[orig_pivot_index].time_sec = target_t;
    rebuild_grid_from_pivots(out_grid, duration_sec, dynamic_tempo);
    res.new_pivot_index  = find_pivot_near(out_grid, target_t);
    res.applied_time_sec = (res.new_pivot_index < out_grid.bar_pivots.size())
                               ? out_grid.bar_pivots[res.new_pivot_index].time_sec
                               : target_t;
    res.snap_kind        = snap_kind;
    res.snapped_bar_num  = snap_bar;
    return res;
}

PivotAutoAlignResult auto_align_pivot_to_transients(
    BeatGrid&           grid,
    size_t              pivot_index,
    const StereoBuffer& source_audio,
    double              song_start_sec,
    double              song_end_sec,
    bool                dynamic_tempo) {
    PivotAutoAlignResult res;
    if (pivot_index >= grid.bar_pivots.size() || source_audio.empty() || source_audio.sample_rate <= 0) {
        return res;
    }

    const int    sr       = source_audio.sample_rate;
    const size_t n_samp   = source_audio.num_frames();
    const double dur      = static_cast<double>(n_samp) / static_cast<double>(sr);
    const auto   pv       = grid.bar_pivots[pivot_index];
    const double t_init   = std::clamp(pv.time_sec, 0.0, dur);
    const double bpm_init = std::clamp(pv.bpm > 1.0 ? pv.bpm : 120.0, 30.0, 300.0);
    const int    bpb      = std::clamp(pv.beats_per_bar, 1, 16);
    const double beat_s0  = 60.0 / bpm_init;
    const double bar_s0   = beat_s0 * static_cast<double>(bpb);

    res.old_time_sec = t_init;
    res.new_time_sec = t_init;
    res.old_bpm      = bpm_init;
    res.new_bpm      = bpm_init;

    // Respect neighboring pivot clearance so auto-align never collides or reorders pivots
    const double min_gap = std::max(0.15, 0.50 * beat_s0);
    const double lo_piv  = (pivot_index > 0) ? (grid.bar_pivots[pivot_index - 1].time_sec + min_gap) : 0.0;
    const double hi_piv  = (pivot_index + 1 < grid.bar_pivots.size())
                               ? (grid.bar_pivots[pivot_index + 1].time_sec - min_gap)
                               : std::max(lo_piv, dur);
    if (hi_piv < lo_piv - 1e-6) return res;

    // Owned audio span for this pivot (respecting trim end if this is the last pivot)
    double span_t1 = dur;
    if (pivot_index + 1 < grid.bar_pivots.size()) {
        span_t1 = std::min(dur, grid.bar_pivots[pivot_index + 1].time_sec);
    } else if (song_end_sec > t_init + 0.5 * bar_s0 && song_end_sec <= dur) {
        span_t1 = song_end_sec;
    }
    double span_t0 = t_init;
    if (pivot_index == 0) {
        span_t0 = (song_start_sec >= 0.0 && song_start_sec < t_init) ? song_start_sec : 0.0;
    }
    if (span_t1 <= span_t0 + 0.25 * beat_s0) {
        span_t1 = std::min(dur, span_t0 + std::max(bar_s0, 1.0));
    }

    // 1. Slice mono audio around [span_t0 - 0.4s, span_t1 + 0.4s] and compute 200 Hz 5-band onset edges
    constexpr double kPadSec = 0.40;
    const double win_t0 = std::max(0.0, span_t0 - kPadSec);
    const double win_t1 = std::min(dur, span_t1 + kPadSec);
    const size_t s0     = std::min(n_samp, static_cast<size_t>(std::floor(win_t0 * sr)));
    const size_t s1     = std::min(n_samp, static_cast<size_t>(std::ceil(win_t1 * sr)));
    if (s1 <= s0 + 512) return res;
    const size_t win_n  = s1 - s0;

    std::vector<float> mono(win_n, 0.0f);
    const bool has_r = (source_audio.right.size() == n_samp);
    if (has_r) {
        for (size_t i = 0; i < win_n; ++i) {
            mono[i] = 0.5f * (source_audio.left[s0 + i] + source_audio.right[s0 + i]);
        }
    } else {
        std::copy_n(source_audio.left.data() + s0, win_n, mono.data());
    }

    constexpr int kNfft  = 512; // ~11.6 ms Hann window at 44.1 kHz -> crisp transient localization
    constexpr int kSpec  = kNfft / 2 + 1;
    const int     kHop   = std::max(64, sr / 200); // ~5 ms frame step (~200 fps)
    const double  fps    = static_cast<double>(sr) / static_cast<double>(kHop);
    const int     n_frm  = static_cast<int>((win_n + static_cast<size_t>(kHop) - 1) / static_cast<size_t>(kHop));
    if (n_frm < 10) return res;

    // 5 musically weighted frequency bands (kick/sub, bass/snare body, mid/chord, strum/crack, pick/hat)
    constexpr int kBands = 5;
    static constexpr double kBandHz[kBands + 1] = {40.0, 150.0, 450.0, 1500.0, 4500.0, 10000.0};
    static constexpr double kBandW[kBands]      = {1.35, 1.15, 1.20, 1.00, 0.70};
    std::array<int, kBands> b_lo{}, b_hi{};
    for (int k = 0; k < kBands; ++k) {
        b_lo[static_cast<size_t>(k)] = std::clamp(
            static_cast<int>(std::floor(kBandHz[k] * static_cast<double>(kNfft) / static_cast<double>(sr))),
            1, kSpec - 1);
        b_hi[static_cast<size_t>(k)] = std::clamp(
            static_cast<int>(std::ceil(kBandHz[k + 1] * static_cast<double>(kNfft) / static_cast<double>(sr))),
            b_lo[static_cast<size_t>(k)] + 1, kSpec);
    }

    std::array<float, kNfft> hann{};
    for (int n = 0; n < kNfft; ++n) {
        hann[static_cast<size_t>(n)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kNfft)));
    }

    std::vector<std::array<float, kBands>> band_log(static_cast<size_t>(n_frm));
    {
        const pocketfft::shape_t  shape{static_cast<size_t>(kNfft)};
        const pocketfft::stride_t str_in{sizeof(float)};
        const pocketfft::stride_t str_out{sizeof(std::complex<float>)};
        const pocketfft::shape_t  axes{0};
        const float               inv_nfft = 1.0f / static_cast<float>(kNfft);

#ifdef _OPENMP
#pragma omp parallel if (n_frm >= 1024)
#endif
        {
            std::vector<float>               td(kNfft, 0.0f);
            std::vector<std::complex<float>> fd(kSpec);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int f = 0; f < n_frm; ++f) {
                const ptrdiff_t center = static_cast<ptrdiff_t>(f) * static_cast<ptrdiff_t>(kHop);
                const ptrdiff_t start  = center - (kNfft / 2);
                if (start >= 0 && static_cast<size_t>(start + kNfft) <= win_n) {
                    for (int n = 0; n < kNfft; ++n) td[static_cast<size_t>(n)] = mono[static_cast<size_t>(start + n)] * hann[static_cast<size_t>(n)];
                } else {
                    for (int n = 0; n < kNfft; ++n) {
                        const ptrdiff_t idx = start + n;
                        td[static_cast<size_t>(n)] = (idx >= 0 && static_cast<size_t>(idx) < win_n)
                                                         ? (mono[static_cast<size_t>(idx)] * hann[static_cast<size_t>(n)])
                                                         : 0.0f;
                    }
                }
                pocketfft::r2c(shape, str_in, str_out, axes, pocketfft::FORWARD, td.data(), fd.data(), inv_nfft);
                for (int k = 0; k < kBands; ++k) {
                    const int lo = b_lo[static_cast<size_t>(k)];
                    const int hi = b_hi[static_cast<size_t>(k)];
                    double sq = 0.0;
                    for (int b = lo; b < hi; ++b) {
                        const float re = fd[static_cast<size_t>(b)].real();
                        const float im = fd[static_cast<size_t>(b)].imag();
                        sq += static_cast<double>(re) * re + static_cast<double>(im) * im;
                    }
                    const double rms = std::sqrt(sq / static_cast<double>(std::max(1, hi - lo)));
                    band_log[static_cast<size_t>(f)][static_cast<size_t>(k)] = static_cast<float>(std::log1p(25.0 * rms));
                }
            }
        }
    }

    // Left-vs-right beat-edge contrast: strictly pre-edge [-15..-5 ms] vs attack [0..+10 ms]
    std::vector<double> onset_raw(static_cast<size_t>(n_frm), 0.0);
    for (int f = 3; f + 2 < n_frm; ++f) {
        double acc = 0.0;
        for (int k = 0; k < kBands; ++k) {
            const size_t kk = static_cast<size_t>(k);
            const double left_e  = 0.45 * band_log[static_cast<size_t>(f - 1)][kk] +
                                   0.35 * band_log[static_cast<size_t>(f - 2)][kk] +
                                   0.20 * band_log[static_cast<size_t>(f - 3)][kk];
            const double right_e = 0.35 * band_log[static_cast<size_t>(f)][kk] +
                                   0.40 * band_log[static_cast<size_t>(f + 1)][kk] +
                                   0.25 * band_log[static_cast<size_t>(f + 2)][kk];
            if (right_e > left_e) acc += kBandW[kk] * (right_e - left_e);
        }
        onset_raw[static_cast<size_t>(f)] = acc;
    }

    // Prefix sum for O(N) fast baseline subtraction & local soft-saturation normalization
    std::vector<double> pref(static_cast<size_t>(n_frm + 1), 0.0);
    for (int f = 0; f < n_frm; ++f) pref[static_cast<size_t>(f + 1)] = pref[static_cast<size_t>(f)] + onset_raw[static_cast<size_t>(f)];
    auto box_mean = [&](int f, int rad) -> double {
        const int a = std::max(0, f - rad);
        const int b = std::min(n_frm, f + rad + 1);
        return (b > a) ? ((pref[static_cast<size_t>(b)] - pref[static_cast<size_t>(a)]) / static_cast<double>(b - a)) : 0.0;
    };

    const int base_rad = std::max(4, static_cast<int>(std::lround(0.15 * fps)));
    std::vector<double> onset_clean(static_cast<size_t>(n_frm), 0.0);
    std::vector<double> nz_vals;
    nz_vals.reserve(static_cast<size_t>(n_frm));
    for (int f = 0; f < n_frm; ++f) {
        const double v = std::max(0.0, onset_raw[static_cast<size_t>(f)] - 0.35 * box_mean(f, base_rad));
        onset_clean[static_cast<size_t>(f)] = v;
        if (v > 1e-6) nz_vals.push_back(v);
    }
    if (nz_vals.size() < 8) return res;

    std::sort(nz_vals.begin(), nz_vals.end());
    const double p75 = nz_vals[static_cast<size_t>(0.75 * static_cast<double>(nz_vals.size() - 1))];
    if (p75 < 1e-6) return res;

    // Local soft saturation so quiet acoustic bars and loud drum bars vote with equal weight!
    std::vector<double> pref_c(static_cast<size_t>(n_frm + 1), 0.0);
    for (int f = 0; f < n_frm; ++f) pref_c[static_cast<size_t>(f + 1)] = pref_c[static_cast<size_t>(f)] + onset_clean[static_cast<size_t>(f)];
    const int loc_rad = std::max(10, static_cast<int>(std::lround(0.75 * fps)));
    std::vector<float> env_sat(static_cast<size_t>(n_frm), 0.0f);
    for (int f = 0; f < n_frm; ++f) {
        const int a = std::max(0, f - loc_rad);
        const int b = std::min(n_frm, f + loc_rad + 1);
        const double loc_m = (b > a) ? ((pref_c[static_cast<size_t>(b)] - pref_c[static_cast<size_t>(a)]) / static_cast<double>(b - a)) : 0.0;
        const double v     = onset_clean[static_cast<size_t>(f)];
        const double denom = v + std::max(1.25 * loc_m, 0.25 * p75);
        env_sat[static_cast<size_t>(f)] = (denom > 1e-9) ? static_cast<float>(v / denom) : 0.0f;
    }

    auto gaussian_smooth = [&](const std::vector<float>& src, double sigma_frames) -> std::vector<float> {
        const int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma_frames)));
        std::vector<float> kern(static_cast<size_t>(2 * rad + 1), 0.0f);
        double ks = 0.0;
        for (int d = -rad; d <= rad; ++d) {
            const double w = std::exp(-0.5 * (static_cast<double>(d) * d) / (sigma_frames * sigma_frames));
            kern[static_cast<size_t>(d + rad)] = static_cast<float>(w);
            ks += w;
        }
        for (float& w : kern) w = static_cast<float>(w / std::max(1e-9, ks));

        std::vector<float> dst(src.size(), 0.0f);
        const int n = static_cast<int>(src.size());
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            const int d0 = std::max(-rad, -i);
            const int d1 = std::min(rad, n - 1 - i);
            for (int d = d0; d <= d1; ++d) {
                acc += static_cast<double>(src[static_cast<size_t>(i + d)]) * kern[static_cast<size_t>(d + rad)];
            }
            dst[static_cast<size_t>(i)] = static_cast<float>(acc);
        }
        return dst;
    };

    // Coarse envelope (~13 ms sigma -> wide capture basin) & fine envelope (~4.5 ms sigma -> ~1 ms lock)
    const std::vector<float> env_coarse = gaussian_smooth(env_sat, std::max(1.2, 0.013 * fps));
    const std::vector<float> env_fine   = gaussian_smooth(env_sat, std::max(0.6, 0.0045 * fps));

    auto sample_env = [&](const std::vector<float>& env, double t_sec) -> double {
        const double xf = (t_sec - win_t0) * fps;
        if (xf <= 0.0) return static_cast<double>(env.front());
        const int i0 = static_cast<int>(std::floor(xf));
        if (i0 >= n_frm - 1) return static_cast<double>(env.back());
        const double frac = xf - static_cast<double>(i0);
        return static_cast<double>(env[static_cast<size_t>(i0)]) * (1.0 - frac) +
               static_cast<double>(env[static_cast<size_t>(i0 + 1)]) * frac;
    };

    auto eval_grid_score_window = [&](const std::vector<float>& env, double t0, double bpm,
                                      double w_lo, double w_hi) -> double {
        const double beat_s = 60.0 / bpm;
        const double bar_s  = beat_s * static_cast<double>(bpb);
        const double t_end  = std::min(w_hi, span_t1 - 0.15 * beat_s);
        double sum_w = 0.0;
        double sum_v = 0.0;

        auto score_bar = [&](double bar_t) {
            if (bar_t >= w_lo - 0.05 && bar_t <= t_end) {
                sum_v += 1.50 * sample_env(env, bar_t);
                sum_w += 1.50;
            }
            for (int b = 1; b < bpb; ++b) {
                const double bt = bar_t + static_cast<double>(b) * beat_s;
                if (bt >= w_lo - 0.05 && bt <= t_end) {
                    sum_v += 0.65 * sample_env(env, bt);
                    sum_w += 0.65;
                }
            }
        };

        if (pivot_index == 0 && t0 >= bar_s * 0.95) {
            for (double tb = t0 - bar_s; tb >= w_lo - 0.05; tb -= bar_s) {
                score_bar(tb);
            }
        }
        for (int k = 0; k < 2000; ++k) {
            const double tb = t0 + static_cast<double>(k) * bar_s;
            if (tb > t_end) break;
            if (tb + bar_s < w_lo - 0.05) continue;
            score_bar(tb);
        }
        return (sum_w > 1e-6) ? (sum_v / sum_w) : 0.0;
    };
    auto eval_grid_score = [&](const std::vector<float>& env, double t0, double bpm) -> double {
        return eval_grid_score_window(env, t0, bpm, span_t0, span_t1);
    };

    auto count_aligned_bars = [&](double t0, double bpm, int& out_checked) -> int {
        const double beat_s = 60.0 / bpm;
        const double bar_s  = beat_s * static_cast<double>(bpb);
        const double t_end  = span_t1 - 0.15 * beat_s;
        const int    rad_f  = std::max(1, static_cast<int>(std::lround(0.025 * fps)));
        int checked = 0;
        int aligned = 0;
        auto check_bar = [&](double bar_t) {
            if (bar_t < span_t0 - 0.05 || bar_t > t_end) return;
            ++checked;
            const int cf = std::clamp(static_cast<int>(std::lround((bar_t - win_t0) * fps)), 0, n_frm - 1);
            float pk = 0.0f;
            for (int f = std::max(0, cf - rad_f); f <= std::min(n_frm - 1, cf + rad_f); ++f) {
                pk = std::max(pk, env_sat[static_cast<size_t>(f)]);
            }
            if (pk >= 0.35f) ++aligned;
        };
        if (pivot_index == 0 && t0 >= bar_s * 0.95) {
            for (double tb = t0 - bar_s; tb >= span_t0 - 0.05; tb -= bar_s) check_bar(tb);
        }
        for (int k = 0; k < 2000; ++k) {
            const double tb = t0 + static_cast<double>(k) * bar_s;
            if (tb > t_end) break;
            check_bar(tb);
        }
        out_checked = checked;
        return aligned;
    };

    // 2. Progressive Multi-Scale 2D Optimization over (delta_t, delta_bpm):
    //    On long spans (e.g. a 4-minute single-pivot song), first lock BPM & offset on an active
    //    ~35s sub-window (where +/-3.5% BPM has <20 ms step density so the true ridge can never be
    //    skipped!), then progressively expand to the full span and polish to <0.5 ms / 0.002 BPM!
    const double fwd_span    = std::max(0.0, span_t1 - t_init);
    const double approx_bars = fwd_span / std::max(0.2, bar_s0);
    const double max_dt      = std::min(0.38 * beat_s0, 0.22);
    const bool   tune_bpm    = (approx_bars >= 1.5);
    const double max_dbpm    = tune_bpm ? std::max(0.10, bpm_init * 0.035) : 0.0; // +/-3.5% BPM (never jumps to half/double time)

    auto prior_pen = [&](double t0, double bpm) -> double {
        const double nt = (max_dt > 1e-6) ? ((t0 - t_init) / max_dt) : 0.0;
        const double nb = (max_dbpm > 1e-6) ? ((bpm - bpm_init) / max_dbpm) : 0.0;
        return 0.010 * (nt * nt + nb * nb);
    };

    struct Cand { double t0; double bpm; double sc; };
    std::vector<Cand> seeds;
    seeds.push_back({t_init, bpm_init, eval_grid_score(env_coarse, t_init, bpm_init)});

    // Stage 1: Coarse global search on a manageable initial span (~32-45s, or full span if shorter).
    //          Find the first audible onset inside the span so silent intros don't starve the sub-window.
    double first_active_t = t_init;
    {
        const int f_start = std::clamp(static_cast<int>(std::floor((t_init - win_t0) * fps)), 0, n_frm - 1);
        for (int f = f_start; f < n_frm; ++f) {
            if (env_sat[static_cast<size_t>(f)] >= 0.35f) {
                first_active_t = std::max(t_init, win_t0 + static_cast<double>(f) / fps);
                break;
            }
        }
    }
    const double sub_len    = std::max(14.0 * bar_s0, 32.0);
    const bool   use_subwin = tune_bpm && (fwd_span > sub_len * 1.35);
    const double s1_lo      = use_subwin ? std::max(span_t0, std::min(first_active_t, span_t1 - sub_len)) : span_t0;
    const double s1_hi      = use_subwin ? std::min(span_t1, s1_lo + sub_len) : span_t1;
    const double s1_span    = std::max(bar_s0, s1_hi - t_init);

    const int n_dt_s1  = 37;
    const int n_bpm_s1 = tune_bpm
                             ? std::clamp(static_cast<int>(std::ceil(2.0 * (s1_span * (max_dbpm / bpm_init)) / 0.018)) + 1, 25, 111)
                             : 1;
    const double s1_dt_step   = (n_dt_s1 > 1) ? (2.0 * max_dt / static_cast<double>(n_dt_s1 - 1)) : 0.0;
    const double s1_dbpm_step = (n_bpm_s1 > 1) ? (2.0 * max_dbpm / static_cast<double>(n_bpm_s1 - 1)) : 0.0;

    {
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(n_dt_s1 * n_bpm_s1));
        for (int ib = 0; ib < n_bpm_s1; ++ib) {
            const double fb  = (n_bpm_s1 > 1) ? (-1.0 + 2.0 * static_cast<double>(ib) / static_cast<double>(n_bpm_s1 - 1)) : 0.0;
            const double bpm = std::clamp(bpm_init + fb * max_dbpm, 30.0, 300.0);
            for (int it = 0; it < n_dt_s1; ++it) {
                const double ft = -1.0 + 2.0 * static_cast<double>(it) / static_cast<double>(n_dt_s1 - 1);
                const double t0 = std::clamp(t_init + ft * max_dt, lo_piv, hi_piv);
                const double sc = eval_grid_score_window(env_coarse, t0, bpm, s1_lo, s1_hi) - prior_pen(t0, bpm);
                cands.push_back({t0, bpm, sc});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });
        for (const auto& c : cands) {
            bool too_close = false;
            for (const auto& s : seeds) {
                const bool close_t = std::abs(c.t0 - s.t0) < std::max(0.015, 1.5 * s1_dt_step);
                const bool close_b = !tune_bpm || std::abs(c.bpm - s.bpm) < std::max(0.06, 1.5 * s1_dbpm_step);
                if (close_t && close_b) { too_close = true; break; }
            }
            if (!too_close) {
                seeds.push_back(c);
                if (seeds.size() >= 6) break;
            }
        }
    }

    // Stage 1b (long spans only): expand from sub-window to FULL span with dense BPM refinement around Stage 1 seeds!
    double fine_dt_half   = std::max(0.018, 1.5 * s1_dt_step);
    double fine_dbpm_half = tune_bpm ? std::max(0.08, 1.5 * s1_dbpm_step) : 0.0;
    if (use_subwin) {
        const double exp_dt_half   = std::max(0.024, 1.8 * s1_dt_step);
        const double exp_dbpm_half = std::max(0.25, std::min(max_dbpm, 2.5 * s1_dbpm_step + bpm_init * (0.045 / std::max(10.0, s1_span))));
        const int    exp_n_bpm     = std::clamp(static_cast<int>(std::ceil(2.0 * (fwd_span * (exp_dbpm_half / bpm_init)) / 0.018)) + 1, 21, 91);
        const int    exp_n_dt      = 15;

        std::vector<Cand> full_cands;
        full_cands.reserve(seeds.size() * static_cast<size_t>(exp_n_bpm * exp_n_dt));
        for (const auto& sd : seeds) {
            for (int ib = 0; ib < exp_n_bpm; ++ib) {
                const double fb  = -1.0 + 2.0 * static_cast<double>(ib) / static_cast<double>(exp_n_bpm - 1);
                const double bpm = std::clamp(sd.bpm + fb * exp_dbpm_half,
                                              std::max(30.0, bpm_init - max_dbpm),
                                              std::min(300.0, bpm_init + max_dbpm));
                for (int it = 0; it < exp_n_dt; ++it) {
                    const double ft = -1.0 + 2.0 * static_cast<double>(it) / static_cast<double>(exp_n_dt - 1);
                    const double t0 = std::clamp(sd.t0 + ft * exp_dt_half,
                                                 std::max(lo_piv, t_init - max_dt),
                                                 std::min(hi_piv, t_init + max_dt));
                    const double sc = eval_grid_score(env_coarse, t0, bpm) - prior_pen(t0, bpm);
                    full_cands.push_back({t0, bpm, sc});
                }
            }
        }
        std::sort(full_cands.begin(), full_cands.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });
        const double exp_dt_step   = (2.0 * exp_dt_half) / static_cast<double>(exp_n_dt - 1);
        const double exp_dbpm_step = (2.0 * exp_dbpm_half) / static_cast<double>(exp_n_bpm - 1);
        std::vector<Cand> next_seeds;
        next_seeds.push_back({t_init, bpm_init, eval_grid_score(env_coarse, t_init, bpm_init)});
        for (const auto& c : full_cands) {
            bool too_close = false;
            for (const auto& s : next_seeds) {
                if (std::abs(c.t0 - s.t0) < std::max(0.010, 1.5 * exp_dt_step) &&
                    std::abs(c.bpm - s.bpm) < std::max(0.02, 1.5 * exp_dbpm_step)) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) {
                next_seeds.push_back(c);
                if (next_seeds.size() >= 6) break;
            }
        }
        seeds          = std::move(next_seeds);
        fine_dt_half   = std::max(0.012, 1.6 * exp_dt_step);
        fine_dbpm_half = std::max(0.03, 1.6 * exp_dbpm_step);
    }

    // Stage 2: Fine 2D search around each top full-span seed on env_fine (~1.5 ms precision)
    double best_t   = t_init;
    double best_bpm = bpm_init;
    double best_obj = eval_grid_score(env_fine, t_init, bpm_init);

    constexpr int kFineN  = 15;
    const int     kFineNb = tune_bpm ? kFineN : 1;

    for (const auto& sd : seeds) {
        for (int ib = 0; ib < kFineNb; ++ib) {
            const double fb  = (kFineNb > 1) ? (-1.0 + 2.0 * static_cast<double>(ib) / static_cast<double>(kFineNb - 1)) : 0.0;
            const double bpm = std::clamp(sd.bpm + fb * fine_dbpm_half,
                                          std::max(30.0, bpm_init - max_dbpm),
                                          std::min(300.0, bpm_init + max_dbpm));
            for (int it = 0; it < kFineN; ++it) {
                const double ft = -1.0 + 2.0 * static_cast<double>(it) / static_cast<double>(kFineN - 1);
                const double t0 = std::clamp(sd.t0 + ft * fine_dt_half,
                                             std::max(lo_piv, t_init - max_dt),
                                             std::min(hi_piv, t_init + max_dt));
                const double obj = eval_grid_score(env_fine, t0, bpm) - prior_pen(t0, bpm);
                if (obj > best_obj) {
                    best_obj = obj;
                    best_t   = t0;
                    best_bpm = bpm;
                }
            }
        }
    }

    // Stage 3: Ultra-fine polish around Stage 2 winner (~0.5 ms offset, ~0.004 BPM precision)
    const double ultra_dt_half   = (2.0 * fine_dt_half) / static_cast<double>(kFineN - 1);
    const double ultra_dbpm_half = tune_bpm ? ((2.0 * fine_dbpm_half) / static_cast<double>(kFineNb - 1)) : 0.0;
    constexpr int kUltraN        = 11;
    const int     kUltraNb       = tune_bpm ? kUltraN : 1;
    const double  s2_t           = best_t;
    const double  s2_bpm         = best_bpm;

    for (int ib = 0; ib < kUltraNb; ++ib) {
        const double fb  = (kUltraNb > 1) ? (-1.0 + 2.0 * static_cast<double>(ib) / static_cast<double>(kUltraNb - 1)) : 0.0;
        const double bpm = std::clamp(s2_bpm + fb * ultra_dbpm_half,
                                      std::max(30.0, bpm_init - max_dbpm),
                                      std::min(300.0, bpm_init + max_dbpm));
        for (int it = 0; it < kUltraN; ++it) {
            const double ft = -1.0 + 2.0 * static_cast<double>(it) / static_cast<double>(kUltraN - 1);
            const double t0 = std::clamp(s2_t + ft * ultra_dt_half,
                                         std::max(lo_piv, t_init - max_dt),
                                         std::min(hi_piv, t_init + max_dt));
            const double obj = eval_grid_score(env_fine, t0, bpm) - prior_pen(t0, bpm);
            if (obj > best_obj) {
                best_obj = obj;
                best_t   = t0;
                best_bpm = bpm;
            }
        }
    }

    const double rounded_bpm = std::round(best_bpm * 1000.0) / 1000.0;
    const double clamped_t   = std::clamp(best_t, lo_piv, hi_piv);
    res.score_before = eval_grid_score(env_fine, t_init, bpm_init);
    res.score_after  = eval_grid_score(env_fine, clamped_t, rounded_bpm);

    const bool meaningfully_moved = (std::abs(clamped_t - t_init) >= 0.001 || std::abs(rounded_bpm - bpm_init) >= 0.005);
    if (meaningfully_moved && res.score_after > res.score_before + 1e-4) {
        grid.bar_pivots[pivot_index].time_sec = clamped_t;
        grid.bar_pivots[pivot_index].bpm      = rounded_bpm;
        rebuild_grid_from_pivots(grid, dur, dynamic_tempo);
        res.applied      = true;
        res.new_time_sec = clamped_t;
        res.new_bpm      = rounded_bpm;
        res.bars_aligned = count_aligned_bars(clamped_t, rounded_bpm, res.bars_checked);
    } else {
        res.bars_aligned = count_aligned_bars(t_init, bpm_init, res.bars_checked);
    }
    return res;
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
