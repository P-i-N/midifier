#include "core/beat_grid.hpp"

#include <algorithm>
#include <cmath>
#include <map>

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

std::vector<double> pick_1d_peaks(const std::vector<double>& prob, double thresh, int neighborhood, double fps) {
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

    std::vector<double> times;
    size_t i = 0;
    while (i < peak_idx.size()) {
        size_t j = i;
        while (j + 1 < peak_idx.size() && peak_idx[j + 1] == peak_idx[j] + 1) ++j;
        const int center = (peak_idx[i] + peak_idx[j]) / 2;
        double offset = 0.0;
        if (i == j && center > 0 && center < n - 1) {
            const double y0 = prob[static_cast<size_t>(center - 1)];
            const double y1 = prob[static_cast<size_t>(center)];
            const double y2 = prob[static_cast<size_t>(center + 1)];
            const double denom = y0 - 2.0 * y1 + y2;
            if (std::abs(denom) > 1e-9) {
                offset = std::clamp(0.5 * (y0 - y2) / denom, -0.45, 0.45);
            }
        }
        times.push_back((static_cast<double>(center) + offset) / fps);
        i = j + 1;
    }

    const double min_dt = static_cast<double>(half) / fps;
    std::vector<double> filtered;
    for (double t : times) {
        if (filtered.empty() || (t - filtered.back()) >= min_dt) {
            filtered.push_back(t);
        }
    }
    return filtered;
}

} // namespace

std::pair<std::vector<double>, std::vector<double>> pick_beats_and_downbeats(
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

    auto beats         = pick_1d_peaks(b_prob, beat_threshold, neighborhood_frames, fps);
    auto raw_downbeats = pick_1d_peaks(d_prob, downbeat_threshold, neighborhood_frames, fps);
    if (beats.empty() || raw_downbeats.empty()) {
        return {beats, raw_downbeats};
    }

    std::vector<double> snapped;
    for (double db : raw_downbeats) {
        auto it = std::min_element(beats.begin(), beats.end(), [db](double a, double b) {
            return std::abs(a - db) < std::abs(b - db);
        });
        const double cand = (std::abs(*it - db) <= 0.08) ? *it : db;
        if (snapped.empty() || std::abs(cand - snapped.back()) > 0.15) {
            snapped.push_back(cand);
        }
    }
    return {beats, snapped};
}

BeatGrid build_tempo_grid(
    const std::vector<double>& beats_sec,
    const std::vector<double>& downbeats_sec,
    double                     duration_sec,
    bool                       dynamic_tempo,
    double                     fallback_bpm) {
    std::vector<double> beats     = beats_sec;
    std::vector<double> downbeats = downbeats_sec;
    std::sort(beats.begin(), beats.end());
    std::sort(downbeats.begin(), downbeats.end());

    BeatGrid grid;
    if (beats.size() < 2) {
        return make_regular_beat_grid(fallback_bpm, 4, 4, 0.0, duration_sec);
    }

    std::vector<double> valid_ibis;
    for (size_t i = 0; i + 1 < beats.size(); ++i) {
        const double dt = beats[i + 1] - beats[i];
        if (dt >= 0.18 && dt <= 2.0) valid_ibis.push_back(dt);
    }

    const double median_ibi = valid_ibis.empty() ? (60.0 / fallback_bpm) : vector_median(valid_ibis);
    const double median_bpm = std::clamp(60.0 / median_ibi, 30.0, 300.0);

    int beats_per_bar = 4;
    if (downbeats.size() >= 2) {
        std::map<int, int> counts_hist;
        for (size_t k = 0; k + 1 < downbeats.size(); ++k) {
            const double t0 = downbeats[k];
            const double t1 = downbeats[k + 1];
            int in_bar = 0;
            for (double b : beats) {
                if (b >= t0 - 0.04 && b < t1 - 0.04) ++in_bar;
            }
            if (in_bar >= 2 && in_bar <= 12) counts_hist[in_bar]++;
        }
        int best_cnt = 0;
        for (const auto& [meter, freq] : counts_hist) {
            if (freq > best_cnt) {
                best_cnt      = freq;
                beats_per_bar = meter;
            }
        }
    }

    const double beat_sec = 60.0 / median_bpm;
    const double bar_sec  = beat_sec * static_cast<double>(beats_per_bar);

    double first_pivot = 0.0;
    const auto& anchors = !downbeats.empty() ? downbeats : beats;
    if (!anchors.empty() && bar_sec > 0.1) {
        constexpr double kTwoPi = 6.28318530717958647692;
        double sum_c = 0.0, sum_s = 0.0;
        for (double t : anchors) {
            const double ang = kTwoPi * std::fmod(std::max(0.0, t), bar_sec) / bar_sec;
            sum_c += std::cos(ang);
            sum_s += std::sin(ang);
        }
        if (std::hypot(sum_c, sum_s) > 1e-4) {
            double phase_ang = std::atan2(sum_s, sum_c);
            if (phase_ang < 0.0) phase_ang += kTwoPi;
            const double phase_t = (phase_ang / kTwoPi) * bar_sec;
            const double ref_t   = anchors.front();
            const double k_est   = std::round((ref_t - phase_t) / bar_sec);
            first_pivot          = std::max(0.0, phase_t + k_est * bar_sec);
            while (first_pivot >= bar_sec * 0.99 && first_pivot - bar_sec >= ref_t - 0.25 * bar_sec) {
                first_pivot -= bar_sec;
            }
        } else {
            first_pivot = std::max(0.0, anchors.front());
        }
    }

    grid.median_bpm    = std::round(median_bpm * 1000.0) / 1000.0;
    grid.beats_per_bar = beats_per_bar;
    grid.beat_unit     = 4;
    grid.bar_pivots    = {BarPivot{first_pivot, grid.median_bpm, beats_per_bar, 4}};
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
    grid.bar_pivots    = std::move(clean_pivots);
    grid.median_bpm    = grid.bar_pivots.front().bpm;
    grid.beats_per_bar = grid.bar_pivots.front().beats_per_bar;
    grid.beat_unit     = grid.bar_pivots.front().beat_unit;

    auto pivot_beat_sec = [](const BarPivot& pv) -> double { return 60.0 / pv.bpm; };
    auto pivot_bar_sec  = [](const BarPivot& pv) -> double { return (60.0 / pv.bpm) * static_cast<double>(pv.beats_per_bar); };

    const double dur = std::max(duration_sec, pivot_bar_sec(grid.bar_pivots.front()));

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
        const auto&  pv        = grid.bar_pivots[pi];
        const double bar_sec_i = pivot_bar_sec(pv);
        if (owned_bars.empty() || pv.time_sec > owned_bars.back().time_sec + 0.05) {
            owned_bars.push_back({pv.time_sec, pi});
        }
        const bool   has_next  = (pi + 1 < grid.bar_pivots.size());
        const double seg_limit = has_next
                                     ? (grid.bar_pivots[pi + 1].time_sec - 0.25 * bar_sec_i)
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
                if (std::abs(span - br_sec) > 0.28 * br_sec) {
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
