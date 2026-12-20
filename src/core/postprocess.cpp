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
        const double period = 60.0 / fallback_bpm;
        for (double t = 0.0; t <= std::max(duration_sec, period) + period; t += period) {
            grid.beats_sec.push_back(t);
        }
        for (size_t i = 0; i < grid.beats_sec.size(); i += 4) {
            grid.downbeats_sec.push_back(grid.beats_sec[i]);
        }
        grid.median_bpm     = fallback_bpm;
        grid.tempo_segments = {{0.0, fallback_bpm}};
        return grid;
    }

    std::vector<double> ibis;
    std::vector<double> valid_ibis;
    for (size_t i = 0; i + 1 < beats.size(); ++i) {
        const double dt = beats[i + 1] - beats[i];
        ibis.push_back(dt);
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

    const double head_ibi = (ibis.front() >= 0.18 && ibis.front() <= 2.0) ? ibis.front() : median_ibi;
    std::vector<double> full_beats;
    for (double t = beats.front() - head_ibi; t >= -1e-4; t -= head_ibi) {
        full_beats.push_back(std::max(0.0, t));
    }
    std::reverse(full_beats.begin(), full_beats.end());
    for (double b : beats) {
        if (full_beats.empty() || b > full_beats.back() + 1e-4) full_beats.push_back(b);
    }
    const double tail_ibi = (ibis.back() >= 0.18 && ibis.back() <= 2.0) ? ibis.back() : median_ibi;
    for (double t = beats.back() + tail_ibi; t <= duration_sec + tail_ibi; t += tail_ibi) {
        if (t > full_beats.back() + 1e-4) full_beats.push_back(t);
    }

    if (downbeats.empty()) {
        for (size_t i = 0; i < full_beats.size(); i += static_cast<size_t>(beats_per_bar)) {
            downbeats.push_back(full_beats[i]);
        }
    }

    std::vector<TempoSegment> segments;
    if (!dynamic_tempo || full_beats.size() < 3) {
        segments.push_back({0.0, std::round(median_bpm * 1000.0) / 1000.0});
    } else {
        std::vector<double> raw_bpms;
        for (size_t i = 0; i + 1 < full_beats.size(); ++i) {
            const double dt = std::max(1e-3, full_beats[i + 1] - full_beats[i]);
            raw_bpms.push_back(std::clamp(60.0 / dt, 30.0, 300.0));
        }
        std::vector<double> smoothed = raw_bpms;
        for (size_t i = 1; i + 1 < raw_bpms.size(); ++i) {
            smoothed[i] = vector_median({raw_bpms[i - 1], raw_bpms[i], raw_bpms[i + 1]});
        }
        for (size_t i = 0; i < smoothed.size(); ++i) {
            const double t_seg   = (i == 0) ? 0.0 : full_beats[i];
            const double rounded = std::round(smoothed[i] * 100.0) / 100.0;
            if (segments.empty() || std::abs(rounded - segments.back().bpm) >= 0.35) {
                segments.push_back({std::max(0.0, t_seg), rounded});
            }
        }
    }

    grid.beats_sec      = std::move(full_beats);
    grid.downbeats_sec  = std::move(downbeats);
    grid.beats_per_bar  = beats_per_bar;
    grid.beat_unit      = 4;
    grid.median_bpm     = std::round(median_bpm * 1000.0) / 1000.0;
    grid.tempo_segments = std::move(segments);
    return grid;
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

    std::vector<NoteEvent> out;
    out.reserve(notes.size());
    for (auto n : notes) {
        if (n.user_locked) {
            out.push_back(n);
            continue;
        }
        const double dur = std::max(0.015, n.duration_sec());
        auto it = std::upper_bound(beats.begin(), beats.end(), n.onset_sec);
        int b_idx = static_cast<int>(std::distance(beats.begin(), it)) - 1;
        b_idx = std::clamp(b_idx, 0, static_cast<int>(beats.size()) - 2);
        const double b0 = beats[static_cast<size_t>(b_idx)];
        const double b1 = beats[static_cast<size_t>(b_idx + 1)];
        const double beat_len = std::max(1e-4, b1 - b0);
        const double phase    = (n.onset_sec - b0) / beat_len;

        double target_phase = 0.0;
        if (subdivision == "auto") {
            const double snap4 = std::round(phase * 4.0) / 4.0;
            const double snap3 = std::round(phase * 3.0) / 3.0;
            target_phase = (std::abs(phase - snap3) + 0.025 < std::abs(phase - snap4)) ? snap3 : snap4;
        } else {
            target_phase = std::round(phase * div) / static_cast<double>(div);
        }

        const double snapped   = b0 + target_phase * beat_len;
        const double new_onset = std::max(0.0, n.onset_sec + alpha * (snapped - n.onset_sec));
        n.onset_sec  = new_onset;
        n.offset_sec = new_onset + (is_drums ? 0.10 : dur);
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

    if (!is_drums && !raw_tx.onset_posterior.empty() && !raw_tx.frame_posterior.empty() &&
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

    auto cleaned   = heal_and_filter_notes(base_notes, params.min_duration_ms, params.min_velocity, params.gap_heal_ms, mono_en, is_drums);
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
