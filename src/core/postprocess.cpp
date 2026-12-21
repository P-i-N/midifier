#include "core/postprocess.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace midifier {

namespace {

constexpr int kPianoMidiMin = 21; // A0
constexpr int kPianoNumKeys = 88; // A0..C8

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

    // Estimate consensus downbeat phase modulo bar_sec across all detected downbeats
    // so the initial Bar-1 Pivot aligns tightly across the whole song (no single-beat jitter!).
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
            // Choose the bar-phase candidate closest to the first detected downbeat
            const double ref_t = anchors.front();
            const double k_est = std::round((ref_t - phase_t) / bar_sec);
            first_pivot        = std::max(0.0, phase_t + k_est * bar_sec);
            // If that's more than 1 bar into the song, keep it near the start (first bar >= 0)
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

    // 1. Generate bar markers (`downbeats_sec`) owned by each pivot using that pivot's own BPM & metrum
    struct OwnedBar {
        double time_sec = 0.0;
        size_t owner_pi = 0;
    };
    std::vector<OwnedBar> owned_bars;

    // Lead-in shadows before Pivot 0 (using Pivot 0's BPM & metrum)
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

    // 2. Subdivide each bar cleanly using its owning pivot's beats_per_bar & beat_sec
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

    // 3. Emit exact per-pivot tempo_segments (single constant BPM when 1 pivot!)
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
    // Inherit BPM & metrum from the owning pivot preceding `t` (or Pivot 0)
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

    // Remove near-duplicate beats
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
        if (dt >= 0.12 && dt <= 2.5) {
            valid_ibis.push_back(dt);
        }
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
    if (segments.empty()) {
        segments.push_back({0.0, grid.median_bpm});
    }
    grid.tempo_segments = std::move(segments);
    (void)duration_sec;
    return grid;
}

void ripple_move_beat_marker(
    BeatGrid& grid,
    size_t    beat_index,
    double    new_time_sec,
    double    duration_sec,
    bool      stretch_tempo,
    bool      dynamic_tempo) {
    if (grid.beats_sec.empty() || beat_index >= grid.beats_sec.size()) return;

    const int bpb = std::clamp(grid.beats_per_bar, 1, 16);

    // Map existing downbeats onto exact beat indices so bar markers stay locked to beats
    std::vector<size_t> db_indices;
    db_indices.reserve(grid.downbeats_sec.size());
    for (double dbt : grid.downbeats_sec) {
        size_t best_i  = 0;
        double best_dt = 1e9;
        for (size_t i = 0; i < grid.beats_sec.size(); ++i) {
            const double d = std::abs(grid.beats_sec[i] - dbt);
            if (d < best_dt) {
                best_dt = d;
                best_i  = i;
            }
        }
        if (best_dt <= 0.06 && (db_indices.empty() || db_indices.back() != best_i)) {
            db_indices.push_back(best_i);
        }
    }
    if (db_indices.empty()) {
        for (size_t i = 0; i < grid.beats_sec.size(); i += static_cast<size_t>(bpb)) {
            db_indices.push_back(i);
        }
    }

    const double min_t = (beat_index > 0) ? (grid.beats_sec[beat_index - 1] + 0.08) : 0.0;
    const double max_t = std::max(min_t + 0.05, duration_sec > 0.1 ? (duration_sec + 2.0) : 3600.0);
    const double clamped_t = std::clamp(new_time_sec, min_t, max_t);

    const std::vector<double> orig = grid.beats_sec;

    if (stretch_tempo && beat_index > 0) {
        // Find previous downbeat anchor strictly before beat_index (or beat 0)
        size_t anchor_idx = 0;
        for (size_t di : db_indices) {
            if (di < beat_index) anchor_idx = di;
            else break;
        }
        const double anchor_t = orig[anchor_idx];
        const double old_span = std::max(0.05, orig[beat_index] - anchor_t);
        const double min_span = 0.08 * static_cast<double>(beat_index - anchor_idx);
        const double new_span = std::max(min_span, clamped_t - anchor_t);
        const double ratio    = std::clamp(new_span / old_span, 0.25, 4.0);

        for (size_t j = anchor_idx + 1; j <= beat_index; ++j) {
            grid.beats_sec[j] = anchor_t + (orig[j] - anchor_t) * ratio;
        }
        const double end_anchor_t = grid.beats_sec[beat_index];
        for (size_t j = beat_index + 1; j < orig.size(); ++j) {
            grid.beats_sec[j] = end_anchor_t + (orig[j] - orig[beat_index]) * ratio;
        }
    } else {
        // Ripple-shift beat_index and ALL following beats by identical delta
        const double delta = clamped_t - orig[beat_index];
        for (size_t j = beat_index; j < grid.beats_sec.size(); ++j) {
            grid.beats_sec[j] = std::max(0.0, orig[j] + delta);
        }
    }

    // Estimate tail beat spacing to top-up or prune markers beyond duration_sec
    double tail_ibi = 0.5;
    if (grid.beats_sec.size() >= 2) {
        std::vector<double> tail_ibis;
        const size_t start_k = (grid.beats_sec.size() > 8) ? (grid.beats_sec.size() - 8) : 0;
        for (size_t i = start_k; i + 1 < grid.beats_sec.size(); ++i) {
            const double dt = grid.beats_sec[i + 1] - grid.beats_sec[i];
            if (dt >= 0.12 && dt <= 2.5) tail_ibis.push_back(dt);
        }
        if (!tail_ibis.empty()) tail_ibi = vector_median(tail_ibis);
    }

    if (duration_sec > 0.1) {
        while (grid.beats_sec.size() > beat_index + 2 && grid.beats_sec.back() > duration_sec + tail_ibi * 1.5) {
            grid.beats_sec.pop_back();
        }
        while (!grid.beats_sec.empty() && grid.beats_sec.back() + tail_ibi <= duration_sec + tail_ibi * 0.5) {
            grid.beats_sec.push_back(grid.beats_sec.back() + tail_ibi);
        }
    }

    // Reconstruct downbeats from locked beat indices + continue stride to tail
    grid.downbeats_sec.clear();
    size_t last_db_idx = 0;
    for (size_t di : db_indices) {
        if (di < grid.beats_sec.size()) {
            grid.downbeats_sec.push_back(grid.beats_sec[di]);
            last_db_idx = di;
        }
    }
    if (!grid.downbeats_sec.empty()) {
        for (size_t di = last_db_idx + static_cast<size_t>(bpb); di < grid.beats_sec.size(); di += static_cast<size_t>(bpb)) {
            grid.downbeats_sec.push_back(grid.beats_sec[di]);
        }
    }

    grid = rebuild_grid_metadata(std::move(grid), duration_sec, dynamic_tempo);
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
        const double dur = duration_sec > 0.1
                               ? duration_sec
                               : (grid.beats_sec.empty() ? 10.0 : grid.beats_sec.back());
        rebuild_grid_from_pivots(grid, dur, dynamic_tempo);
        return;
    }

    if (grid.beats_sec.empty()) return;

    // Legacy fallback when bar_pivots is empty
    int cur_first = 0;
    if (!grid.downbeats_sec.empty()) {
        double best_d = 1e9;
        for (size_t i = 0; i < grid.beats_sec.size(); ++i) {
            const double d = std::abs(grid.beats_sec[i] - grid.downbeats_sec.front());
            if (d < best_d) {
                best_d    = d;
                cur_first = static_cast<int>(i);
            }
        }
    }
    int phase = ((cur_first + phase_delta) % bpb + bpb) % bpb;

    grid.downbeats_sec.clear();
    for (size_t i = static_cast<size_t>(phase); i < grid.beats_sec.size(); i += static_cast<size_t>(bpb)) {
        grid.downbeats_sec.push_back(grid.beats_sec[i]);
    }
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
        const double dur = duration_sec > 0.1
                               ? duration_sec
                               : (grid.beats_sec.empty() ? 10.0 : grid.beats_sec.back());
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
        // Carry the active pivot's BPM & metrum at `s0` into the sliced clip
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

void normalize_silence_regions(std::vector<TimeRange>& regions, double max_duration_sec) {
    std::vector<TimeRange> cleaned;
    cleaned.reserve(regions.size());
    for (auto r : regions) {
        if (r.start_sec > r.end_sec) std::swap(r.start_sec, r.end_sec);
        r.start_sec = std::clamp(r.start_sec, 0.0, std::max(0.0, max_duration_sec));
        r.end_sec   = std::clamp(r.end_sec, 0.0, std::max(0.0, max_duration_sec));
        if (r.duration() >= 0.015) {
            cleaned.push_back(r);
        }
    }
    std::sort(cleaned.begin(), cleaned.end(), [](const TimeRange& a, const TimeRange& b) {
        return a.start_sec < b.start_sec;
    });
    regions.clear();
    for (const auto& r : cleaned) {
        if (!regions.empty() && r.start_sec <= regions.back().end_sec + 0.01) {
            regions.back().end_sec = std::max(regions.back().end_sec, r.end_sec);
        } else {
            regions.push_back(r);
        }
    }
}

StereoBuffer apply_silence_regions(
    const StereoBuffer&           src,
    const std::vector<TimeRange>& regions,
    double                        fade_ms) {
    StereoBuffer out = src;
    if (out.empty() || regions.empty() || out.sample_rate <= 0) return out;

    const size_t n     = out.num_frames();
    const bool   has_r = (out.right.size() == n);
    const size_t fade  = static_cast<size_t>(std::max<int64_t>(0, std::llround((fade_ms / 1000.0) * out.sample_rate)));

    for (const auto& r : regions) {
        if (r.end_sec <= r.start_sec) continue;
        const size_t f0 = static_cast<size_t>(std::clamp<int64_t>(
            std::llround(r.start_sec * out.sample_rate), 0, static_cast<int64_t>(n)));
        const size_t f1 = static_cast<size_t>(std::clamp<int64_t>(
            std::llround(r.end_sec * out.sample_rate), static_cast<int64_t>(f0), static_cast<int64_t>(n)));
        if (f1 <= f0) continue;

        const size_t f_eff = std::min(fade, (f1 - f0) / 2);
        // Smooth fade-out at start edge
        for (size_t i = 0; i < f_eff; ++i) {
            const float g = 1.0f - static_cast<float>(i + 1) / static_cast<float>(f_eff + 1);
            out.left[f0 + i] *= g;
            if (has_r) out.right[f0 + i] *= g;
        }
        // Pure zero across interior
        for (size_t i = f0 + f_eff; i + f_eff < f1; ++i) {
            out.left[i] = 0.0f;
            if (has_r) out.right[i] = 0.0f;
        }
        // Smooth fade-in at end edge
        for (size_t i = 0; i < f_eff; ++i) {
            const float g = static_cast<float>(i + 1) / static_cast<float>(f_eff + 1);
            const size_t idx = f1 - f_eff + i;
            out.left[idx] *= g;
            if (has_r) out.right[idx] *= g;
        }
    }
    return out;
}

StereoBuffer slice_stereo_buffer(
    const StereoBuffer& src,
    double              start_sec,
    double              end_sec) {
    if (src.empty() || src.sample_rate <= 0) return src;
    const size_t n = src.num_frames();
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

std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> decode_basic_pitch_posteriors(
    const std::vector<float>& onset_post,
    const std::vector<float>& frame_post,
    const std::vector<float>& contour_post,
    int                       n_frames,
    double                    frame_rate_hz,
    float                     onset_threshold,
    float                     frame_threshold,
    float                     min_duration_ms,
    bool                      extract_pitch_bends,
    int                       pitch_bend_range_semitones) {
    if (n_frames <= 0 || frame_rate_hz <= 0.0) return {};

    const int min_frames = std::max(1, static_cast<int>(std::llround((min_duration_ms / 1000.0) * frame_rate_hz)));
    struct Candidate {
        int   t;
        int   k;
        float val;
    };
    std::vector<Candidate> cands;
    for (int t = 0; t < n_frames; ++t) {
        for (int k = 0; k < kPianoNumKeys; ++k) {
            const float v = onset_post[static_cast<size_t>(t * kPianoNumKeys + k)];
            if (v < onset_threshold) continue;
            const float prev_v = (t > 0) ? onset_post[static_cast<size_t>((t - 1) * kPianoNumKeys + k)] : 0.0f;
            const float next_v = (t + 1 < n_frames) ? onset_post[static_cast<size_t>((t + 1) * kPianoNumKeys + k)] : 0.0f;
            if (v >= prev_v && v >= next_v) {
                cands.push_back({t, k, v});
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.val > b.val; });

    std::vector<uint8_t> used(static_cast<size_t>(n_frames * kPianoNumKeys), 0);
    std::vector<NoteEvent> notes;
    struct NoteWindow { int t0; int t1; int k; };
    std::vector<NoteWindow> windows;

    for (const auto& c : cands) {
        if (used[static_cast<size_t>(c.t * kPianoNumKeys + c.k)]) continue;
        int t1 = c.t + 1;
        int dips = 0;
        while (t1 < n_frames && !used[static_cast<size_t>(t1 * kPianoNumKeys + c.k)]) {
            const float fv = frame_post[static_cast<size_t>(t1 * kPianoNumKeys + c.k)];
            if (fv >= frame_threshold) {
                dips = 0;
                ++t1;
            } else if (dips < 2 && t1 + 1 < n_frames &&
                       frame_post[static_cast<size_t>((t1 + 1) * kPianoNumKeys + c.k)] >= frame_threshold) {
                ++dips;
                ++t1;
            } else {
                break;
            }
        }
        if ((t1 - c.t) < min_frames) continue;

        float peak_act = c.val;
        for (int t = c.t; t < t1; ++t) {
            used[static_cast<size_t>(t * kPianoNumKeys + c.k)] = 1;
            peak_act = std::max(peak_act, frame_post[static_cast<size_t>(t * kPianoNumKeys + c.k)]);
        }
        const int vel = std::clamp(
            static_cast<int>(std::llround(24.0 + 103.0 * std::sqrt(std::clamp<double>(peak_act, 0.0, 1.0)))), 1, 127);
        const int pitch     = kPianoMidiMin + c.k;
        const int stable_id = c.t * 128 + pitch;
        notes.push_back(NoteEvent{
            pitch,
            static_cast<double>(c.t) / frame_rate_hz,
            static_cast<double>(t1) / frame_rate_hz,
            vel,
            peak_act,
            stable_id,
            false,
        });
        windows.push_back({c.t, t1, c.k});
    }

    std::sort(notes.begin(), notes.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        return a.pitch < b.pitch;
    });

    std::vector<PitchBendPoint> bends;
    constexpr int kContourBins = 264;
    if (extract_pitch_bends && static_cast<int>(contour_post.size()) >= n_frames * kContourBins) {
        std::vector<double> bend_sum(static_cast<size_t>(n_frames), 0.0);
        std::vector<double> bend_w(static_cast<size_t>(n_frames), 0.0);
        const int max_bins = pitch_bend_range_semitones * 3;

        for (const auto& w : windows) {
            const int cbin = w.k * 3 + 1;
            const int lo   = std::max(0, cbin - max_bins);
            const int hi   = std::min(kContourBins, cbin + max_bins + 1);
            for (int t = w.t0; t < w.t1; ++t) {
                double ws = 0.0;
                double w_off = 0.0;
                for (int b = lo; b < hi; ++b) {
                    const double act = contour_post[static_cast<size_t>(t * kContourBins + b)];
                    ws += act;
                    w_off += act * (static_cast<double>(b - cbin) / 3.0);
                }
                if (ws > 0.15) {
                    bend_sum[static_cast<size_t>(t)] += w_off;
                    bend_w[static_cast<size_t>(t)] += ws;
                }
            }
        }

        double last_val = 0.0;
        for (int t = 0; t < n_frames; ++t) {
            if (bend_w[static_cast<size_t>(t)] <= 0.0) continue;
            const double st = std::clamp(
                bend_sum[static_cast<size_t>(t)] / bend_w[static_cast<size_t>(t)],
                -static_cast<double>(pitch_bend_range_semitones),
                static_cast<double>(pitch_bend_range_semitones));
            if (std::abs(st - last_val) >= 0.03) {
                bends.push_back({static_cast<double>(t) / frame_rate_hz, static_cast<float>(st)});
                last_val = st;
            }
            if (t + 1 < n_frames && bend_w[static_cast<size_t>(t + 1)] == 0.0 && std::abs(last_val) > 1e-4) {
                bends.push_back({static_cast<double>(t + 1) / frame_rate_hz, 0.0f});
                last_val = 0.0;
            }
        }
    }

    return {notes, bends};
}

std::vector<NoteEvent> decode_adtof_activations(
    const std::vector<float>&   class_probs,
    int                         n_frames,
    const StereoBuffer&         drum_audio,
    double                      fps,
    const std::array<float, 5>& thresholds) {
    if (n_frames <= 0 || class_probs.empty()) return {};

    const int sr = drum_audio.sample_rate > 0 ? drum_audio.sample_rate : 44100;
    const auto mono = stereo_to_mono(drum_audio);
    const auto win  = periodic_hann_window(2048);
    const auto spec = stft_1d(mono, 2048, 441, win, false, true);
    const auto mag  = spec.magnitude();
    const int n_bins = spec.n_bins;
    const int n_spec_t = std::max(1, spec.n_frames);

    std::vector<double> frame_rms(static_cast<size_t>(n_spec_t), 0.0);
    for (int t = 0; t < n_spec_t; ++t) {
        double sq = 0.0;
        for (int b = 0; b < n_bins; ++b) {
            const double v = mag[static_cast<size_t>(b * n_spec_t + t)];
            sq += v * v;
        }
        frame_rms[static_cast<size_t>(t)] = std::sqrt(sq / static_cast<double>(n_bins) + 1e-12);
    }
    std::vector<double> sorted_rms = frame_rms;
    std::sort(sorted_rms.begin(), sorted_rms.end());
    const double ref_rms = std::max(1e-6, sorted_rms[static_cast<size_t>(0.98 * static_cast<double>(sorted_rms.size() - 1))]);

    auto band_mean = [&](double f_lo, double f_hi, int t_start, int t_end) {
        const int b_lo = std::clamp(static_cast<int>(std::floor(f_lo * 2048.0 / sr)), 0, n_bins - 1);
        const int b_hi = std::clamp(static_cast<int>(std::ceil(f_hi * 2048.0 / sr)), b_lo + 1, n_bins);
        const int ts   = std::clamp(t_start, 0, n_spec_t - 1);
        const int te   = std::clamp(t_end, ts + 1, n_spec_t);
        double acc = 0.0;
        int cnt = 0;
        for (int b = b_lo; b < b_hi; ++b) {
            for (int t = ts; t < te; ++t) {
                acc += mag[static_cast<size_t>(b * n_spec_t + t)];
                ++cnt;
            }
        }
        return cnt > 0 ? (acc / static_cast<double>(cnt)) : 0.0;
    };

    std::vector<NoteEvent> notes;
    for (int cls = 0; cls < 5; ++cls) {
        const float thresh = thresholds[static_cast<size_t>(cls)];
        double last_t = -1.0;
        for (int f = 0; f < n_frames; ++f) {
            const float p = class_probs[static_cast<size_t>(f * 5 + cls)];
            if (p < thresh) continue;
            float lmax = 0.0f;
            for (int j = std::max(0, f - 2); j <= std::min(n_frames - 1, f + 2); ++j) {
                lmax = std::max(lmax, class_probs[static_cast<size_t>(j * 5 + cls)]);
            }
            if (p < lmax) continue;

            const double onset_sec = static_cast<double>(f) / fps;
            if (onset_sec - last_t < 0.035) continue;
            last_t = onset_sec;

            const int sf = std::clamp(static_cast<int>(std::llround(onset_sec * sr / 441.0)), 0, n_spec_t - 1);
            double local_max_rms = 0.1;
            for (int t = sf; t < std::min(n_spec_t, sf + 5); ++t) {
                local_max_rms = std::max(local_max_rms, frame_rms[static_cast<size_t>(t)]);
            }
            const double norm_e = std::clamp(local_max_rms / ref_rms, 0.05, 1.25);
            const int vel = std::clamp(static_cast<int>(std::llround(28.0 + 95.0 * std::pow(norm_e, 0.55))), 20, 127);

            int pitch = 36;
            if (cls == 0) {
                pitch = 36; // Bass Drum 1
            } else if (cls == 1) {
                pitch = 38; // Acoustic Snare
            } else if (cls == 2) {
                const double atk  = band_mean(6000.0, 14000.0, sf, sf + 5) + 1e-9;
                const double tail = (sf + 8 < n_spec_t) ? band_mean(6000.0, 14000.0, sf + 8, sf + 18) : 0.0;
                pitch = ((tail / atk) > 0.52) ? 46 : 42;
            } else if (cls == 3) {
                const int b_lo = std::clamp(static_cast<int>(70.0 * 2048.0 / sr), 0, n_bins - 1);
                const int b_hi = std::clamp(static_cast<int>(450.0 * 2048.0 / sr), b_lo + 1, n_bins);
                double num = 0.0, den = 1e-12;
                for (int b = b_lo; b < b_hi; ++b) {
                    const double freq = static_cast<double>(b) * sr / 2048.0;
                    double m = 0.0;
                    for (int t = sf; t < std::min(n_spec_t, sf + 5); ++t) {
                        m += mag[static_cast<size_t>(b * n_spec_t + t)];
                    }
                    num += freq * m;
                    den += m;
                }
                const double centroid = num / den;
                pitch = (centroid >= 210.0) ? 48 : ((centroid >= 135.0) ? 45 : 41);
            } else {
                const double splash = band_mean(1500.0, 5000.0, sf, sf + 12) + 1e-9;
                const double ping   = band_mean(5000.0, 12000.0, sf, sf + 12) + 1e-9;
                pitch = ((splash / ping) > 1.35) ? 49 : 51;
            }

            const int stable_id = f * 128 + pitch;
            notes.push_back(NoteEvent{pitch, onset_sec, onset_sec + 0.10, vel, p, stable_id, false});
        }
    }

    std::sort(notes.begin(), notes.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        return a.pitch < b.pitch;
    });
    return notes;
}

std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> decode_some_posteriors(
    const std::vector<float>& probs_t_128,
    const std::vector<float>& bounds_t,
    int                       n_frames,
    double                    frame_rate_hz,
    float                     onset_threshold,
    float                     frame_threshold,
    float                     min_duration_ms,
    bool                      extract_pitch_bends,
    int                       pitch_bend_range_semitones,
    const StereoBuffer*       stem_audio) {
    if (n_frames <= 0 || frame_rate_hz <= 0.0 ||
        probs_t_128.size() < static_cast<size_t>(n_frames) * 128u ||
        bounds_t.size() < static_cast<size_t>(n_frames)) {
        return {};
    }

    // Exact port of openvpi/SOME utils/infer_utils.py:
    // 1. decode_gaussian_blurred_probs (vmin=0, vmax=127, deviation=1.0 -> width=3)
    // Map UI frame_threshold (default 0.30) smoothly to SOME rest_threshold (default 0.10)
    const float rest_thresh = std::clamp(0.10f * (frame_threshold / 0.30f), 0.02f, 0.85f);
    // Map UI onset_threshold (default 0.50) to boundary accumulation scale (lower onset -> finer splits)
    const float bound_scale = std::clamp(0.50f / std::max(0.05f, onset_threshold), 0.35f, 2.50f);

    std::vector<float>   frame_val(static_cast<size_t>(n_frames), 0.0f);
    std::vector<uint8_t> frame_active(static_cast<size_t>(n_frames), 0);
    std::vector<float>   frame_conf(static_cast<size_t>(n_frames), 0.0f);

    constexpr int kWidth = 3;
    for (int t = 0; t < n_frames; ++t) {
        const float* row = probs_t_128.data() + static_cast<size_t>(t) * 128u;
        int   best_bin = 0;
        float best_p   = row[0];
        for (int b = 1; b < 128; ++b) {
            if (row[b] > best_p) {
                best_p   = row[b];
                best_bin = b;
            }
        }
        const int b0 = std::max(0, best_bin - kWidth);
        const int b1 = std::min(128, best_bin + kWidth + 1);
        float psum = 0.0f, wsum = 0.0f;
        for (int b = b0; b < b1; ++b) {
            psum += row[b] * static_cast<float>(b);
            wsum += row[b];
        }
        frame_val[static_cast<size_t>(t)]    = (wsum > 1e-8f) ? (psum / wsum) : static_cast<float>(best_bin);
        frame_conf[static_cast<size_t>(t)]   = best_p;
        frame_active[static_cast<size_t>(t)] = (best_p >= rest_thresh) ? 1u : 0u;
    }

    // 2. decode_bounds_to_alignment: bounds.cumsum().round() -> increments define note segments
    std::vector<int> seg_starts;
    std::vector<int> seg_ends;
    double cum = 0.0;
    long long prev_step = -1;
    int cur_start = 0;
    for (int t = 0; t < n_frames; ++t) {
        cum += static_cast<double>(bounds_t[static_cast<size_t>(t)]) * static_cast<double>(bound_scale);
        const long long step = static_cast<long long>(std::llround(cum));
        if (t == 0) {
            cur_start = 0;
            prev_step = step;
        } else if (step > prev_step) {
            seg_starts.push_back(cur_start);
            seg_ends.push_back(t);
            cur_start = t;
            prev_step = step;
        }
    }
    seg_starts.push_back(cur_start);
    seg_ends.push_back(n_frames);

    // 3. decode_note_sequence: per-segment majority pitch histogram + voiced ratio >= 0.5
    std::vector<NoteEvent>      notes;
    std::vector<PitchBendPoint> bends;
    const double min_dur_s = std::max(0.015, static_cast<double>(min_duration_ms) / 1000.0);
    const double dt        = 1.0 / frame_rate_hz;
    const float  pb_lim    = static_cast<float>(std::max(1, pitch_bend_range_semitones));

    int next_id = 0;
    for (size_t si = 0; si < seg_starts.size(); ++si) {
        const int f0  = seg_starts[si];
        const int f1  = seg_ends[si];
        const int dur = f1 - f0;
        if (dur <= 0) continue;

        int active_cnt = 0;
        std::array<int, 128> hist{};
        float max_conf = 0.0f;
        for (int t = f0; t < f1; ++t) {
            if (!frame_active[static_cast<size_t>(t)]) continue;
            ++active_cnt;
            const int q = std::clamp(static_cast<int>(std::lround(frame_val[static_cast<size_t>(t)])), 0, 127);
            hist[static_cast<size_t>(q)]++;
            max_conf = std::max(max_conf, frame_conf[static_cast<size_t>(t)]);
        }
        if (static_cast<float>(active_cnt) / static_cast<float>(dur) < 0.5f) continue;

        int center_pitch = 0;
        int best_h       = -1;
        for (int p = 0; p < 128; ++p) {
            if (hist[static_cast<size_t>(p)] > best_h) {
                best_h       = hist[static_cast<size_t>(p)];
                center_pitch = p;
            }
        }
        if (center_pitch <= 0 || best_h <= 0) continue;

        // Refine mean continuous pitch within +/-0.5 semitones of histogram mode
        double near_sum = 0.0;
        int    near_cnt = 0;
        for (int t = f0; t < f1; ++t) {
            if (!frame_active[static_cast<size_t>(t)]) continue;
            const float v = frame_val[static_cast<size_t>(t)];
            if (v >= static_cast<float>(center_pitch) - 0.5f && v <= static_cast<float>(center_pitch) + 0.5f) {
                near_sum += static_cast<double>(v);
                ++near_cnt;
            }
        }
        const int final_pitch = std::clamp(
            near_cnt > 0 ? static_cast<int>(std::lround(near_sum / static_cast<double>(near_cnt))) : center_pitch,
            12, 115);

        const double ons = static_cast<double>(f0) * dt;
        const double off = static_cast<double>(f1) * dt;
        if (off - ons < min_dur_s) continue;

        const int vel = std::clamp(static_cast<int>(std::lround(55.0f + 65.0f * max_conf)), 24, 124);
        notes.push_back(NoteEvent{final_pitch, ons, off, vel, max_conf, next_id++, false});

        if (extract_pitch_bends) {
            // Subsample pitch-bend curve (~25 Hz) while voiced inside note
            for (int t = f0; t < f1; t += 3) {
                if (!frame_active[static_cast<size_t>(t)]) continue;
                const float dev = std::clamp(frame_val[static_cast<size_t>(t)] - static_cast<float>(final_pitch), -pb_lim, pb_lim);
                bends.push_back(PitchBendPoint{static_cast<double>(t) * dt, dev});
            }
            bends.push_back(PitchBendPoint{off, 0.0f});
        }
    }

    if (stem_audio && !stem_audio->empty() && !notes.empty()) {
        // Assign realistic velocities from original un-normalized stem RMS
        const auto mono = stereo_to_mono(*stem_audio);
        const int  sr   = stem_audio->sample_rate;
        std::vector<float> note_rms(notes.size(), 0.0f);
        float max_rms = 1e-6f;
        for (size_t i = 0; i < notes.size(); ++i) {
            const size_t s0 = std::min(mono.size(), static_cast<size_t>(std::max(0.0, notes[i].onset_sec * sr)));
            const size_t s1 = std::min(mono.size(), static_cast<size_t>(std::max(static_cast<double>(s0 + 1), notes[i].offset_sec * sr)));
            if (s1 <= s0) continue;
            double acc = 0.0;
            for (size_t k = s0; k < s1; ++k) acc += static_cast<double>(mono[k]) * static_cast<double>(mono[k]);
            note_rms[i] = static_cast<float>(std::sqrt(acc / static_cast<double>(s1 - s0)));
            max_rms     = std::max(max_rms, note_rms[i]);
        }
        for (size_t i = 0; i < notes.size(); ++i) {
            const float rel = std::clamp(note_rms[i] / max_rms, 0.0f, 1.0f);
            notes[i].velocity = std::clamp(static_cast<int>(std::lround(42.0f + 78.0f * std::pow(rel, 0.55f))), 24, 124);
        }
    }

    return {std::move(notes), std::move(bends)};
}

std::vector<NoteEvent> heal_and_filter_notes(
    const std::vector<NoteEvent>& notes,
    float                         min_duration_ms,
    int                           min_velocity,
    float                         gap_heal_ms,
    bool                          mono_priority,
    bool                          is_drums) {
    if (notes.empty()) return {};

    std::vector<NoteEvent> sorted = notes;
    std::sort(sorted.begin(), sorted.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.pitch != b.pitch) return a.pitch < b.pitch;
        return a.onset_sec < b.onset_sec;
    });

    std::vector<NoteEvent> healed;
    if (is_drums) {
        for (const auto& n : sorted) {
            if (n.user_locked || n.velocity >= min_velocity) healed.push_back(n);
        }
    } else {
        const double max_gap = gap_heal_ms / 1000.0;
        for (const auto& n : sorted) {
            if (!healed.empty() && healed.back().pitch == n.pitch && !healed.back().user_locked && !n.user_locked &&
                (n.onset_sec - healed.back().offset_sec) <= max_gap) {
                healed.back().offset_sec = std::max(healed.back().offset_sec, n.offset_sec);
                healed.back().velocity   = std::max(healed.back().velocity, n.velocity);
                healed.back().confidence = std::max(healed.back().confidence, n.confidence);
            } else {
                healed.push_back(n);
            }
        }
        const double min_dur = min_duration_ms / 1000.0;
        std::erase_if(healed, [&](const NoteEvent& n) {
            return !n.user_locked && (n.duration_sec() < min_dur || n.velocity < min_velocity);
        });
    }

    std::sort(healed.begin(), healed.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        if (a.velocity != b.velocity) return a.velocity > b.velocity;
        return a.pitch < b.pitch;
    });

    if (mono_priority && !is_drums && healed.size() > 1) {
        std::vector<NoteEvent> mono;
        for (const auto& n : healed) {
            if (mono.empty()) {
                mono.push_back(n);
                continue;
            }
            auto& prev = mono.back();
            if (n.onset_sec < prev.offset_sec - 1e-4) {
                if (n.user_locked || n.velocity >= prev.velocity - 10 || (n.onset_sec - prev.onset_sec) >= 0.05) {
                    prev.offset_sec = std::max(prev.onset_sec + 0.02, n.onset_sec);
                    mono.push_back(n);
                }
            } else {
                mono.push_back(n);
            }
        }
        std::erase_if(mono, [](const NoteEvent& n) { return n.duration_sec() < 0.015; });
        healed = std::move(mono);
    }
    return healed;
}

std::array<std::vector<NoteEvent>, kNumStems> suppress_cross_stem_bleed(
    const std::array<std::vector<NoteEvent>, kNumStems>& tracks_notes,
    const std::array<StereoBuffer, kNumStems>&           stems_audio,
    float                                                margin_db,
    double                                               onset_tolerance_sec) {
    std::map<std::string, std::vector<int>> groups;
    for (int s = 0; s < kNumStems; ++s) {
        const char* grp = kStemRouting[static_cast<size_t>(s)].bleed_group;
        if (grp && grp[0] != '\0' && !tracks_notes[static_cast<size_t>(s)].empty() &&
            !stems_audio[static_cast<size_t>(s)].empty()) {
            groups[grp].push_back(s);
        }
    }

    auto out = tracks_notes;
    constexpr int kNfft = 2048;
    constexpr int kHop  = 512;
    const auto win = periodic_hann_window(kNfft);

    struct CachedSpec {
        int                n_bins   = 0;
        int                n_frames = 0;
        int                sr       = 44100;
        std::vector<float> mag;
    };
    std::map<int, CachedSpec> specs;

    for (const auto& [grp, stems] : groups) {
        if (stems.size() < 2) continue;
        for (int s : stems) {
            if (!specs.contains(s)) {
                const auto mono = stereo_to_mono(stems_audio[static_cast<size_t>(s)]);
                const auto sp   = stft_1d(mono, kNfft, kHop, win, false, true);
                specs[s] = {sp.n_bins, sp.n_frames, stems_audio[static_cast<size_t>(s)].sample_rate, sp.magnitude()};
            }
        }

        for (int sa : stems) {
            std::vector<NoteEvent> kept;
            for (const auto& na : out[static_cast<size_t>(sa)]) {
                if (na.user_locked) {
                    kept.push_back(na);
                    continue;
                }
                bool suppressed = false;
                std::optional<float> ea;
                for (int sb : stems) {
                    if (sb == sa) continue;
                    for (const auto& nb : out[static_cast<size_t>(sb)]) {
                        const int pdiff = std::abs(na.pitch - nb.pitch);
                        if ((pdiff == 0 || pdiff == 12) && std::abs(na.onset_sec - nb.onset_sec) <= onset_tolerance_sec) {
                            if (!ea.has_value()) {
                                const auto& ca = specs[sa];
                                ea = narrowband_pitch_energy_db(ca.mag, ca.n_bins, ca.n_frames, ca.sr, kNfft, kHop, na.pitch, na.onset_sec);
                            }
                            const auto& cb = specs[sb];
                            const float eb = narrowband_pitch_energy_db(cb.mag, cb.n_bins, cb.n_frames, cb.sr, kNfft, kHop, na.pitch, na.onset_sec);
                            if ((eb - *ea) >= margin_db) {
                                suppressed = true;
                                break;
                            }
                        }
                    }
                    if (suppressed) break;
                }
                if (!suppressed) kept.push_back(na);
            }
            out[static_cast<size_t>(sa)] = std::move(kept);
        }
    }
    return out;
}

std::vector<NoteEvent> soft_quantize_notes(
    const std::vector<NoteEvent>& notes,
    const BeatGrid&               beat_grid,
    const std::string&            subdivision,
    float                         strength,
    bool                          is_drums) {
    if (notes.empty() || subdivision == "off" || strength <= 0.0f || beat_grid.beats_sec.size() < 2) {
        return notes;
    }

    const double alpha = std::clamp<double>(strength, 0.0, 1.0);
    const auto& beats  = beat_grid.beats_sec;
    int div = 4;
    if (subdivision == "1/4") div = 1;
    else if (subdivision == "1/8") div = 2;
    else if (subdivision == "1/16") div = 4;
    else if (subdivision == "1/8T") div = 3;
    else if (subdivision == "1/16T") div = 6;

    auto snap_time_to_grid = [&](double t, double* out_step) -> double {
        auto it = std::upper_bound(beats.begin(), beats.end(), t);
        int b_idx = static_cast<int>(std::distance(beats.begin(), it)) - 1;
        b_idx = std::clamp(b_idx, 0, static_cast<int>(beats.size()) - 2);
        const double b0       = beats[static_cast<size_t>(b_idx)];
        const double b1       = beats[static_cast<size_t>(b_idx + 1)];
        const double beat_len = std::max(1e-4, b1 - b0);
        const double phase    = (t - b0) / beat_len;

        double target_phase = 0.0;
        double eff_div      = static_cast<double>(div);
        if (subdivision == "auto") {
            const double snap4 = std::round(phase * 4.0) / 4.0;
            const double snap3 = std::round(phase * 3.0) / 3.0;
            if (std::abs(phase - snap3) + 0.025 < std::abs(phase - snap4)) {
                target_phase = snap3;
                eff_div      = 3.0;
            } else {
                target_phase = snap4;
                eff_div      = 4.0;
            }
        } else {
            target_phase = std::round(phase * eff_div) / eff_div;
        }
        if (out_step) *out_step = beat_len / eff_div;
        return std::max(0.0, b0 + target_phase * beat_len);
    };

    std::vector<NoteEvent> snapped_all;
    snapped_all.reserve(notes.size());
    for (auto n : notes) {
        if (n.user_locked) {
            snapped_all.push_back(n);
            continue;
        }
        const double raw_dur = std::max(0.015, n.duration_sec());
        double grid_step = 0.125;
        const double target_on = snap_time_to_grid(n.onset_sec, &grid_step);
        const double new_onset = std::max(0.0, n.onset_sec + alpha * (target_on - n.onset_sec));

        if (is_drums) {
            n.onset_sec  = new_onset;
            n.offset_sec = new_onset + 0.10;
        } else {
            // Quantize BOTH onset AND duration/release cleanly to the grid
            const double target_off = snap_time_to_grid(n.offset_sec, nullptr);
            double new_offset = n.offset_sec + alpha * (target_off - n.offset_sec);
            const double min_q_dur = std::max(0.025, std::min(raw_dur, grid_step * 0.90));
            if (new_offset < new_onset + min_q_dur) {
                // Keep at least one quantized subdivision (or original duration if shorter than half a step)
                const double fallback_dur = (alpha >= 0.75 && raw_dur >= grid_step * 0.45) ? grid_step : std::max(0.03, raw_dur);
                new_offset = new_onset + fallback_dur;
            }
            n.onset_sec  = new_onset;
            n.offset_sec = new_offset;
        }
        snapped_all.push_back(n);
    }

    // Deduplicate same-pitch notes that snapped onto the exact same grid onset,
    // and trim same-pitch overlaps so adjacent quantized notes articulate cleanly.
    std::sort(snapped_all.begin(), snapped_all.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.pitch != b.pitch) return a.pitch < b.pitch;
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        return a.velocity > b.velocity;
    });

    std::vector<NoteEvent> out;
    out.reserve(snapped_all.size());
    for (const auto& n : snapped_all) {
        if (!out.empty() && out.back().pitch == n.pitch && !out.back().user_locked && !n.user_locked) {
            if (std::abs(n.onset_sec - out.back().onset_sec) <= 0.012) {
                out.back().offset_sec = std::max(out.back().offset_sec, n.offset_sec);
                out.back().velocity   = std::max(out.back().velocity, n.velocity);
                out.back().confidence = std::max(out.back().confidence, n.confidence);
                continue;
            }
            if (!is_drums && out.back().offset_sec > n.onset_sec - 0.002) {
                out.back().offset_sec = std::max(out.back().onset_sec + 0.02, n.onset_sec - 0.002);
            }
        }
        out.push_back(n);
    }

    std::sort(out.begin(), out.end(), [](const NoteEvent& a, const NoteEvent& b) {
        if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
        return a.pitch < b.pitch;
    });
    return out;
}

std::pair<std::vector<NoteEvent>, std::vector<PitchBendPoint>> resolve_track_notes(
    const RawTrackTranscription& raw_tx,
    const TrackCleanupParams&    params,
    const BeatGrid&              beat_grid,
    const UserEditOverlay*       overlay,
    const StereoBuffer*          stem_audio) {
    const auto& spec    = stem_spec(raw_tx.stem);
    const bool is_drums = (raw_tx.stem == StemKind::Drums);
    const bool pb_en    = params.pitch_bend_enabled.value_or(spec.pitch_bend_default);
    const bool mono_en  = params.mono_priority.value_or(spec.mono_priority_default);

    std::vector<NoteEvent> base_notes;
    std::vector<PitchBendPoint> bends;

    if (!is_drums && raw_tx.backend_id == "some_vocal_vulkan" &&
        raw_tx.onset_cols == 1 && raw_tx.frame_cols == 128 &&
        !raw_tx.onset_posterior.empty() && !raw_tx.frame_posterior.empty() &&
        raw_tx.frame_rate_hz > 0.0 && raw_tx.n_frames > 0) {
        std::tie(base_notes, bends) = decode_some_posteriors(
            raw_tx.frame_posterior,
            raw_tx.onset_posterior,
            raw_tx.n_frames,
            raw_tx.frame_rate_hz,
            params.onset_threshold,
            params.frame_threshold,
            params.min_duration_ms,
            pb_en,
            spec.pitch_bend_range_semitones,
            stem_audio);
    } else if (!is_drums && raw_tx.onset_cols == 88 && raw_tx.frame_cols == 88 &&
               !raw_tx.onset_posterior.empty() && !raw_tx.frame_posterior.empty() &&
               raw_tx.frame_rate_hz > 0.0 && raw_tx.n_frames > 0) {
        std::tie(base_notes, bends) = decode_basic_pitch_posteriors(
            raw_tx.onset_posterior,
            raw_tx.frame_posterior,
            raw_tx.contour_posterior,
            raw_tx.n_frames,
            raw_tx.frame_rate_hz,
            params.onset_threshold,
            params.frame_threshold,
            params.min_duration_ms,
            pb_en,
            spec.pitch_bend_range_semitones);
    } else if (is_drums && stem_audio && !stem_audio->empty() && !raw_tx.onset_posterior.empty() &&
               raw_tx.n_frames > 0 && std::abs(params.onset_threshold - 0.50f) > 1e-3f) {
        const float scale = std::clamp(params.onset_threshold / 0.50f, 0.25f, 2.50f);
        constexpr std::array<float, 5> kBase = {0.22f, 0.24f, 0.32f, 0.22f, 0.30f};
        std::array<float, 5> scaled{};
        for (size_t i = 0; i < 5; ++i) {
            scaled[i] = std::clamp(kBase[i] * scale, 0.05f, 0.95f);
        }
        base_notes = decode_adtof_activations(
            raw_tx.onset_posterior,
            raw_tx.n_frames,
            *stem_audio,
            raw_tx.frame_rate_hz > 0.0 ? raw_tx.frame_rate_hz : 100.0,
            scaled);
    } else {
        base_notes = raw_tx.notes;
        if (pb_en) bends = raw_tx.pitch_bends;
    }

    if (overlay && overlay->pitch_bends_override.has_value()) {
        bends = pb_en ? *overlay->pitch_bends_override : std::vector<PitchBendPoint>{};
    }

    if (overlay) {
        std::erase_if(base_notes, [&](const NoteEvent& n) {
            return overlay->deleted_raw_ids.contains(n.raw_note_id) ||
                   overlay->locked_notes.contains(n.raw_note_id);
        });
    }

    const bool is_muscriptor = (raw_tx.backend_id == "muscriptor");
    const float eff_min_dur  = is_muscriptor ? std::min(params.min_duration_ms, 20.0f) : params.min_duration_ms;
    const float eff_gap_heal = is_muscriptor ? 0.0f : params.gap_heal_ms;
    auto cleaned   = heal_and_filter_notes(base_notes, eff_min_dur, params.min_velocity, eff_gap_heal, mono_en, is_drums);
    auto quantized = soft_quantize_notes(cleaned, beat_grid, params.quantize_subdivision, params.quantize_strength, is_drums);

    if (overlay && !overlay->locked_notes.empty()) {
        for (const auto& [uid, locked_n] : overlay->locked_notes) {
            quantized.push_back(locked_n);
        }
        std::sort(quantized.begin(), quantized.end(), [](const NoteEvent& a, const NoteEvent& b) {
            if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
            return a.pitch < b.pitch;
        });
    }
    return {quantized, bends};
}

} // namespace midifier
