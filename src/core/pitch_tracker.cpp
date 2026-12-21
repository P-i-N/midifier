#include "core/pitch_tracker.hpp"
#include "core/audio_io.hpp"

#include "pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>

namespace stem {

namespace {

constexpr double kLn2 = 0.69314718055994530942;

inline float hz_to_midi(float hz) {
    return (hz > 1.0f) ? (69.0f + 12.0f * static_cast<float>(std::log(hz / 440.0) / kLn2)) : 0.0f;
}

inline float midi_to_hz(float midi) {
    return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
}

struct PitchCandidate {
    float midi_semi = 0.0f;
    float f0_hz     = 0.0f;
    float cmndf     = 1.0f;
    float score     = 0.0f;
};

float median_of(std::vector<float> vals) {
    if (vals.empty()) return 60.0f;
    std::sort(vals.begin(), vals.end());
    const size_t m = vals.size() / 2;
    return (vals.size() % 2 == 1) ? vals[m] : 0.5f * (vals[m - 1] + vals[m]);
}

} // namespace

float snap_midi_to_scale_mask(float midi_semi, uint16_t scale_mask) {
    if ((scale_mask & 0x0FFFu) == 0) scale_mask = 0x0FFFu;
    const int base_i = static_cast<int>(std::floor(midi_semi));
    float best_m     = std::round(midi_semi);
    float best_d     = 1e9f;
    for (int cand = base_i - 6; cand <= base_i + 7; ++cand) {
        const int pc = ((cand % 12) + 12) % 12;
        if ((scale_mask & (1u << pc)) == 0) continue;
        const float d = std::abs(static_cast<float>(cand) - midi_semi);
        if (d < best_d) {
            best_d = d;
            best_m = static_cast<float>(cand);
        }
    }
    return best_m;
}

float shift_midi_diatonic(float midi_semi, int diatonic_steps, uint16_t scale_mask) {
    if (diatonic_steps == 0) return midi_semi;
    if ((scale_mask & 0x0FFFu) == 0 || (scale_mask & 0x0FFFu) == 0x0FFFu) {
        return midi_semi + static_cast<float>(diatonic_steps);
    }

    // Collect ordered scale pitch classes
    std::vector<int> scale_notes;
    for (int m = 12; m <= 116; ++m) {
        if (scale_mask & (1u << (m % 12))) scale_notes.push_back(m);
    }
    if (scale_notes.empty()) return midi_semi;

    // Find closest scale degree index to `midi_semi` and preserve microtonal/vibrato residual
    int best_idx = 0;
    float best_d = 1e9f;
    for (size_t i = 0; i < scale_notes.size(); ++i) {
        const float d = std::abs(static_cast<float>(scale_notes[i]) - midi_semi);
        if (d < best_d) { best_d = d; best_idx = static_cast<int>(i); }
    }
    const float residual = midi_semi - static_cast<float>(scale_notes[static_cast<size_t>(best_idx)]);
    const int target_idx = std::clamp(best_idx + diatonic_steps, 0, static_cast<int>(scale_notes.size()) - 1);
    return static_cast<float>(scale_notes[static_cast<size_t>(target_idx)]) + residual;
}

std::vector<PitchBlob> segment_pitch_blobs(
    const std::vector<PitchFrame>& frames,
    double                         hop_sec,
    int&                           next_blob_id) {
    std::vector<PitchBlob> blobs;
    if (frames.empty()) return blobs;

    const size_t n = frames.size();
    size_t i       = 0;

    while (i < n) {
        if (!frames[i].voiced) { ++i; continue; }

        const size_t seg_start = i;
        std::vector<float> cur_pitches = {frames[i].midi_semi};
        float run_med = frames[i].midi_semi;
        int jump_run  = 0;
        size_t jump_start = i;
        int unvoiced_gap  = 0;

        size_t j = i + 1;
        while (j < n) {
            if (!frames[j].voiced) {
                ++unvoiced_gap;
                if (unvoiced_gap >= 3) { // >= 30ms unvoiced consonant / silence ends blob
                    break;
                }
                ++j;
                continue;
            }
            unvoiced_gap = 0;

            const float diff = std::abs(frames[j].midi_semi - run_med);
            if (diff >= 0.72f) {
                if (jump_run == 0) jump_start = j;
                ++jump_run;
                if (jump_run >= 3) { // Sustained pitch jump >= 30ms splits into a new note blob!
                    j = jump_start;
                    break;
                }
            } else {
                jump_run = 0;
                cur_pitches.push_back(frames[j].midi_semi);
                if (cur_pitches.size() % 4 == 0) run_med = median_of(cur_pitches);
            }
            ++j;
        }

        // Trim trailing unvoiced frames from blob end
        size_t seg_end = j;
        while (seg_end > seg_start && !frames[seg_end - 1].voiced) --seg_end;

        const double t0 = frames[seg_start].time_sec;
        const double t1 = (seg_end > seg_start) ? (frames[seg_end - 1].time_sec + hop_sec) : t0;

        if (t1 - t0 >= 0.045 && !cur_pitches.empty()) {
            std::vector<float> final_p;
            final_p.reserve(seg_end - seg_start);
            for (size_t k = seg_start; k < seg_end; ++k) {
                if (frames[k].voiced) final_p.push_back(frames[k].midi_semi);
            }
            const float med = median_of(final_p);
            PitchBlob b;
            b.id            = next_blob_id++;
            b.start_sec     = t0;
            b.end_sec       = t1;
            b.detected_semi = med;
            b.target_semi   = med;
            blobs.push_back(b);
        }

        i = std::max(i + 1, j);
    }

    return blobs;
}

StemPitchTrack analyze_stem_pitch(
    const StereoBuffer& stem_audio,
    float               fmin_hz,
    float               fmax_hz) {
    StemPitchTrack track;
    if (stem_audio.empty() || stem_audio.sample_rate <= 0) return track;

    const int sr       = stem_audio.sample_rate;
    const auto mono    = stereo_to_mono(stem_audio);
    const size_t n_smp = mono.size();

    constexpr int kWin = 2048; // 46.4 ms @ 44.1 kHz
    constexpr int kFft = 4096; // Zero-padded 2x for exact linear autocorrelation via PocketFFT
    const int hop      = std::max(128, static_cast<int>(std::llround(sr * 0.010))); // exact 10 ms hop (100 Hz)
    track.hop_sec      = static_cast<double>(hop) / static_cast<double>(sr);

    const int tau_min = std::max(4, static_cast<int>(std::floor(static_cast<float>(sr) / std::clamp(fmax_hz, 200.0f, 2500.0f))));
    const int tau_max = std::min(kWin / 2 - 2, static_cast<int>(std::ceil(static_cast<float>(sr) / std::clamp(fmin_hz, 30.0f, 300.0f))));
    if (tau_max <= tau_min + 2) return track;

    const int n_frames = std::max(1, static_cast<int>((n_smp + static_cast<size_t>(hop) - 1) / static_cast<size_t>(hop)));
    track.frames.resize(static_cast<size_t>(n_frames));

    // Precompute global RMS to set an adaptive noise gate floor
    double global_sq = 0.0;
    for (float v : mono) global_sq += static_cast<double>(v) * v;
    const float global_rms = static_cast<float>(std::sqrt(global_sq / std::max<size_t>(1, n_smp)));
    const float rms_gate   = std::max(0.0025f, global_rms * 0.045f);

    const pocketfft::shape_t  shape_r{static_cast<size_t>(kFft)};
    const pocketfft::stride_t stride_f{sizeof(float)};
    const pocketfft::stride_t stride_c{sizeof(std::complex<float>)};
    const pocketfft::shape_t  axes{0};

    std::vector<float> buf_a(kFft, 0.0f);
    std::vector<float> buf_b(kFft, 0.0f);
    std::vector<std::complex<float>> spec_a(kFft / 2 + 1);
    std::vector<std::complex<float>> spec_b(kFft / 2 + 1);
    std::vector<float> acf(kFft, 0.0f);
    std::vector<double> prefix_sq(kWin + 1, 0.0);
    std::vector<float> cmndf(static_cast<size_t>(tau_max + 2), 1.0f);

    // 1. Collect per-frame pYIN pitch candidates (up to 6 strongest CMNDF dips + unvoiced)
    constexpr int kMaxCand = 6;
    std::vector<std::vector<PitchCandidate>> frame_cands(static_cast<size_t>(n_frames));
    std::vector<float> frame_unvoiced_score(static_cast<size_t>(n_frames), 1.0f);

    const int half_w = kWin / 2; // Integration length W/2 = 1024 samples
    const float inv_fft = 1.0f / static_cast<float>(kFft);

    for (int t = 0; t < n_frames; ++t) {
        const ptrdiff_t center = static_cast<ptrdiff_t>(t) * hop;
        const ptrdiff_t start  = center - half_w;

        double frame_sq = 0.0;
        prefix_sq[0]    = 0.0;
        for (int i = 0; i < kWin; ++i) {
            const ptrdiff_t idx = start + i;
            const float s = (idx >= 0 && static_cast<size_t>(idx) < n_smp) ? mono[static_cast<size_t>(idx)] : 0.0f;
            buf_a[static_cast<size_t>(i)] = (i < half_w) ? s : 0.0f;
            buf_b[static_cast<size_t>(i)] = s;
            prefix_sq[static_cast<size_t>(i + 1)] = prefix_sq[static_cast<size_t>(i)] + static_cast<double>(s) * s;
            frame_sq += static_cast<double>(s) * s;
        }
        std::fill(buf_a.begin() + kWin, buf_a.end(), 0.0f);
        std::fill(buf_b.begin() + kWin, buf_b.end(), 0.0f);

        track.frames[static_cast<size_t>(t)].time_sec = static_cast<double>(t) * track.hop_sec;
        const float frm_rms = static_cast<float>(std::sqrt(frame_sq / static_cast<double>(kWin)));
        if (frm_rms < rms_gate) {
            frame_unvoiced_score[static_cast<size_t>(t)] = 5.0f;
            continue;
        }

        // Cross-correlation of x[0..half_w-1] with x[0..kWin-1] via FFT -> exact YIN difference function d(tau)!
        pocketfft::r2c(shape_r, stride_f, stride_c, axes, pocketfft::FORWARD, buf_a.data(), spec_a.data(), 1.0f);
        pocketfft::r2c(shape_r, stride_f, stride_c, axes, pocketfft::FORWARD, buf_b.data(), spec_b.data(), 1.0f);
        for (size_t k = 0; k < spec_a.size(); ++k) {
            spec_a[k] = std::conj(spec_a[k]) * spec_b[k];
        }
        pocketfft::c2r(shape_r, stride_c, stride_f, axes, pocketfft::BACKWARD, spec_a.data(), acf.data(), inv_fft);

        const double e0 = prefix_sq[static_cast<size_t>(half_w)];
        double running_sum = 0.0;
        cmndf[0] = 1.0f;
        for (int tau = 1; tau <= tau_max + 1; ++tau) {
            const double e_tau = prefix_sq[static_cast<size_t>(tau + half_w)] - prefix_sq[static_cast<size_t>(tau)];
            const double d_val = std::max(0.0, e0 + e_tau - 2.0 * static_cast<double>(acf[static_cast<size_t>(tau)]));
            running_sum += d_val;
            cmndf[static_cast<size_t>(tau)] = (running_sum > 1e-12)
                                                  ? static_cast<float>(d_val * static_cast<double>(tau) / running_sum)
                                                  : 1.0f;
        }

        // Find local minima of CMNDF in [tau_min, tau_max]
        std::vector<PitchCandidate> cands;
        float best_d = 1.0f;
        for (int tau = tau_min + 1; tau < tau_max; ++tau) {
            const float y0 = cmndf[static_cast<size_t>(tau - 1)];
            const float y1 = cmndf[static_cast<size_t>(tau)];
            const float y2 = cmndf[static_cast<size_t>(tau + 1)];
            if (y1 < y0 && y1 <= y2 && y1 < 0.42f) {
                const float denom = y0 - 2.0f * y1 + y2;
                const float delta = (std::abs(denom) > 1e-9f) ? std::clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f) : 0.0f;
                const float lag   = static_cast<float>(tau) + delta;
                const float hz    = static_cast<float>(sr) / std::max(1.0f, lag);
                const float midi  = hz_to_midi(hz);
                // Slight preference for shorter lags (higher fundamental over subharmonics 2*T0 when CMNDF is tied)
                const float score = (1.0f - y1) * 3.8f - 0.00018f * lag;
                cands.push_back({midi, hz, y1, score});
                best_d = std::min(best_d, y1);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const PitchCandidate& a, const PitchCandidate& b) {
            return a.score > b.score;
        });
        if (cands.size() > kMaxCand) cands.resize(kMaxCand);

        // Unvoiced score rises steeply when best CMNDF dip is weak (aperiodic noise / sibilants)
        frame_unvoiced_score[static_cast<size_t>(t)] = 2.65f + (best_d - 0.22f) * 4.5f;
        frame_cands[static_cast<size_t>(t)]          = std::move(cands);
    }

    // 2. Viterbi HMM decoding across [kMaxCand candidates + 1 unvoiced state] per frame
    // Eliminates octave jumps and breathy flicker!
    constexpr int kStates = kMaxCand + 1; // State kMaxCand = Unvoiced
    std::vector<float> prev_dp(kStates, -1e9f);
    std::vector<float> cur_dp(kStates, -1e9f);
    std::vector<int>   backptr(static_cast<size_t>(n_frames * kStates), kMaxCand);

    auto init_scores = [&](int t, std::vector<float>& dst) {
        const auto& c = frame_cands[static_cast<size_t>(t)];
        for (int s = 0; s < kMaxCand; ++s) {
            dst[static_cast<size_t>(s)] = (s < static_cast<int>(c.size())) ? c[static_cast<size_t>(s)].score : -1e9f;
        }
        dst[kMaxCand] = frame_unvoiced_score[static_cast<size_t>(t)];
    };

    init_scores(0, prev_dp);
    for (int t = 1; t < n_frames; ++t) {
        const auto& pc = frame_cands[static_cast<size_t>(t - 1)];
        const auto& cc = frame_cands[static_cast<size_t>(t)];

        for (int s = 0; s < kStates; ++s) {
            const bool cur_v = (s < static_cast<int>(cc.size()));
            if (s < kMaxCand && !cur_v) {
                cur_dp[static_cast<size_t>(s)] = -1e9f;
                continue;
            }
            const float emit = cur_v ? cc[static_cast<size_t>(s)].score : frame_unvoiced_score[static_cast<size_t>(t)];

            float best_val = -1e9f;
            int   best_ps  = kMaxCand;
            for (int ps = 0; ps < kStates; ++ps) {
                if (prev_dp[static_cast<size_t>(ps)] < -1e8f) continue;
                const bool prev_v = (ps < static_cast<int>(pc.size()));
                float trans = 0.0f;
                if (prev_v && cur_v) {
                    const float dm = std::abs(cc[static_cast<size_t>(s)].midi_semi - pc[static_cast<size_t>(ps)].midi_semi);
                    if (dm <= 0.6f) trans = 0.55f;       // Smooth continuous pitch trajectory
                    else if (dm <= 2.0f) trans = 0.15f;  // Natural portamento / vibrato
                    else if (std::abs(dm - 12.0f) < 0.8f) trans = -2.4f; // Strongly discourage spurious octave flips!
                    else trans = -0.55f - 0.09f * std::min(24.0f, dm);
                } else if (!prev_v && !cur_v) {
                    trans = 0.35f; // Stay unvoiced
                } else {
                    trans = -0.30f; // Voiced <-> Unvoiced switch cost
                }
                const float cand_val = prev_dp[static_cast<size_t>(ps)] + trans;
                if (cand_val > best_val) { best_val = cand_val; best_ps = ps; }
            }
            cur_dp[static_cast<size_t>(s)] = best_val + emit;
            backptr[static_cast<size_t>(t * kStates + s)] = best_ps;
        }
        prev_dp.swap(cur_dp);
    }

    std::vector<int> best_path(static_cast<size_t>(n_frames), kMaxCand);
    best_path[static_cast<size_t>(n_frames - 1)] = static_cast<int>(std::max_element(prev_dp.begin(), prev_dp.end()) - prev_dp.begin());
    for (int t = n_frames - 1; t > 0; --t) {
        best_path[static_cast<size_t>(t - 1)] = backptr[static_cast<size_t>(t * kStates + best_path[static_cast<size_t>(t)])];
    }

    for (int t = 0; t < n_frames; ++t) {
        const int st = best_path[static_cast<size_t>(t)];
        auto& f      = track.frames[static_cast<size_t>(t)];
        if (st < static_cast<int>(frame_cands[static_cast<size_t>(t)].size())) {
            const auto& c = frame_cands[static_cast<size_t>(t)][static_cast<size_t>(st)];
            f.voiced      = true;
            f.f0_hz       = c.f0_hz;
            f.midi_semi   = c.midi_semi;
            f.confidence  = std::clamp(1.0f - c.cmndf, 0.0f, 1.0f);
        } else {
            f.voiced     = false;
            f.f0_hz      = 0.0f;
            f.midi_semi  = 0.0f;
            f.confidence = 0.0f;
        }
    }

    // 3. Light 3-point median despike on isolated single-frame glitches inside voiced spans
    for (int t = 1; t + 1 < n_frames; ++t) {
        auto& f0 = track.frames[static_cast<size_t>(t - 1)];
        auto& f1 = track.frames[static_cast<size_t>(t)];
        auto& f2 = track.frames[static_cast<size_t>(t + 1)];
        if (f0.voiced && f1.voiced && f2.voiced) {
            const float mid = median_of({f0.midi_semi, f1.midi_semi, f2.midi_semi});
            if (std::abs(f1.midi_semi - mid) > 1.5f) {
                f1.midi_semi = mid;
                f1.f0_hz     = midi_to_hz(mid);
            }
        }
    }

    track.next_blob_id = 1;
    track.blobs        = segment_pitch_blobs(track.frames, track.hop_sec, track.next_blob_id);
    track.analyzed     = true;
    return track;
}

int split_pitch_blob(StemPitchTrack& track, int blob_id, double split_time_sec) {
    for (size_t i = 0; i < track.blobs.size(); ++i) {
        if (track.blobs[i].id != blob_id) continue;
        auto orig = track.blobs[i];
        if (split_time_sec <= orig.start_sec + 0.035 || split_time_sec >= orig.end_sec - 0.035) return -1;

        auto median_in = [&](double t0, double t1, float fallback) -> float {
            std::vector<float> vals;
            for (const auto& f : track.frames) {
                if (f.voiced && f.time_sec >= t0 && f.time_sec < t1) vals.push_back(f.midi_semi);
            }
            return vals.empty() ? fallback : median_of(vals);
        };

        const float shift_old = orig.target_semi - orig.detected_semi;
        PitchBlob left_b  = orig;
        left_b.end_sec    = split_time_sec;
        left_b.detected_semi = median_in(left_b.start_sec, left_b.end_sec, orig.detected_semi);
        left_b.target_semi   = left_b.detected_semi + shift_old;
        left_b.user_edited   = true;

        PitchBlob right_b    = orig;
        right_b.id           = track.next_blob_id++;
        right_b.start_sec    = split_time_sec;
        right_b.detected_semi = median_in(right_b.start_sec, right_b.end_sec, orig.detected_semi);
        right_b.target_semi   = right_b.detected_semi + shift_old;
        right_b.user_edited   = true;

        track.blobs[i] = left_b;
        track.blobs.insert(track.blobs.begin() + static_cast<ptrdiff_t>(i + 1), right_b);
        return right_b.id;
    }
    return -1;
}

int glue_pitch_blobs(StemPitchTrack& track, int id_a, int id_b) {
    if (id_a == id_b) return -1;
    int ia = -1, ib = -1;
    for (size_t i = 0; i < track.blobs.size(); ++i) {
        if (track.blobs[i].id == id_a) ia = static_cast<int>(i);
        if (track.blobs[i].id == id_b) ib = static_cast<int>(i);
    }
    if (ia < 0 || ib < 0) return -1;
    if (ia > ib) std::swap(ia, ib);

    auto& a       = track.blobs[static_cast<size_t>(ia)];
    const auto& b = track.blobs[static_cast<size_t>(ib)];
    a.start_sec   = std::min(a.start_sec, b.start_sec);
    a.end_sec     = std::max(a.end_sec, b.end_sec);
    a.target_semi = 0.5f * (a.target_semi + b.target_semi);
    a.user_edited = true;
    track.blobs.erase(track.blobs.begin() + ib);
    return a.id;
}

} // namespace stem
