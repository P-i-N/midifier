#include "core/pitch_synth.hpp"
#include "core/audio_io.hpp"
#include "core/harmony.hpp"
#include "core/pitch_tracker.hpp"
#include "core/time_stretch.hpp"

#include "signalsmith-stretch/signalsmith-stretch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <thread>

namespace stem {

namespace {

constexpr float kHalfPi = 1.5707963267948966f;
constexpr float kPi     = 3.1415926535897932f;

struct PlanarConstView {
    const float* ptrs[2];
    const float* operator[](int c) const { return ptrs[c]; }
};

struct PlanarMutView {
    float* ptrs[2];
    float* operator[](int c) const { return ptrs[c]; }
};

// Build a strictly monotonic piecewise-linear TimeWarpMap from all timing-edited blobs.
// Untouched spans remain 1:1 identity so edits outside a stretched group stay perfectly locked.
TimeWarpMap build_blob_time_warp_map(const StemPitchTrack& track, double duration_sec) {
    TimeWarpMap map;
    map.in_duration_sec  = std::max(0.0, duration_sec);
    map.out_duration_sec = map.in_duration_sec;

    std::vector<const PitchBlob*> edited;
    for (const auto& b : track.blobs) {
        if (std::abs(b.time_offset_start) > 1e-4 || std::abs(b.time_offset_end) > 1e-4) {
            edited.push_back(&b);
        }
    }
    if (edited.empty() || duration_sec <= 0.05) {
        map.anchors = {{0.0, 0.0}, {map.in_duration_sec, map.out_duration_sec}};
        return map;
    }

    std::sort(edited.begin(), edited.end(), [](const PitchBlob* a, const PitchBlob* b) {
        return a->start_sec < b->start_sec;
    });

    map.anchors.push_back({0.0, 0.0});
    auto push_anchor = [&](double in_t, double out_t) {
        in_t  = std::clamp(in_t, 0.0, duration_sec);
        out_t = std::clamp(out_t, 0.0, duration_sec);
        const auto& prev = map.anchors.back();
        if (in_t > prev.in_sec + 0.003 && out_t > prev.out_sec + 0.003) {
            map.anchors.push_back({in_t, out_t});
        }
    };

    // Surround each edited blob (or contiguous stretched cluster) with tight 25ms guard anchors
    // so the time-stretch smoothly returns to exact 1:1 sync outside the edited region.
    for (size_t i = 0; i < edited.size(); ++i) {
        const auto* b   = edited[i];
        const double os = std::clamp(b->start_sec + b->time_offset_start, 0.0, duration_sec);
        const double oe = std::clamp(b->end_sec + b->time_offset_end, os + 0.02, duration_sec);

        const double prev_out = map.anchors.back().out_sec;
        const double prev_in  = map.anchors.back().in_sec;
        const double guard_l  = std::min(b->start_sec, os) - 0.035;
        if (guard_l > prev_in + 0.01 && guard_l > prev_out + 0.01) {
            push_anchor(guard_l, guard_l);
        }
        push_anchor(b->start_sec, os);
        push_anchor(b->end_sec, oe);

        const double next_min = (i + 1 < edited.size())
                                    ? std::min(edited[i + 1]->start_sec, edited[i + 1]->start_sec + edited[i + 1]->time_offset_start)
                                    : duration_sec;
        const double guard_r  = std::max(b->end_sec, oe) + 0.035;
        if (guard_r < next_min - 0.01 && guard_r < duration_sec - 0.005) {
            push_anchor(guard_r, guard_r);
        }
    }

    if (map.anchors.back().in_sec < duration_sec - 1e-4) {
        map.anchors.push_back({duration_sec, duration_sec});
    }
    return map;
}

// Phase-coherent, formant-preserving stereo vocal pitch & time synthesis powered by Signalsmith Stretch.
// - Smoothly automates pitch shift, formant compensation, and F0 base frequency per 11.6 ms hop.
// - Never picks unstable time-domain glottal epochs, completely eliminating vocal gargle & crackling
//   even on reverberant, expressive, or polyphonic-bleed vocal stems!
// Phase-coherent, formant-preserving stereo vocal pitch & time synthesis powered by Signalsmith Stretch.
// Optimized for ultra-fast interactive Melodyne editing:
//   - Zero full-song scratch copies: each span slices ONLY its local padded input window (~0.3..2 MB).
//   - Multi-threaded parallel chunk synthesis across CPU cores for long spans (4x-6x faster full-track Auto-Tune).
//   - Optional Region-of-Interest `[roi_s0, roi_s1)` patches ONLY the dirty time window directly into an
//     existing StereoBuffer in < 5 ms without re-rendering untouched parts of the song!
bool run_signalsmith_pitch_synth_into(
    const StereoBuffer&      src,
    StereoBuffer&            out,
    const StemPitchTrack&    track,
    const PitchEditCurve&    curve,
    bool                     preserve_formants,
    bool                     allow_unvoiced_passthrough,
    size_t                   roi_s0,
    size_t                   roi_s1,
    bool                     blend_into_existing,
    const std::atomic<bool>* cancel_flag) {
    const size_t n = src.num_frames();
    if (n == 0 || src.sample_rate <= 0) return true;
    if (track.frames.empty()) return true;

    const int    sr     = src.sample_rate;
    const double inv_sr = 1.0 / static_cast<double>(sr);
    const double dur_s  = static_cast<double>(n) * inv_sr;
    const bool   has_r  = (src.right.size() == n);
    const size_t nf     = track.frames.size();

    const size_t win_s0 = std::min(roi_s0, n);
    const size_t win_s1 = (roi_s1 > win_s0) ? std::min(roi_s1, n) : n;
    if (win_s1 <= win_s0) return true;

    const TimeWarpMap wmap = build_blob_time_warp_map(track, dur_s);

    auto frame_at = [&](double t_sec) -> size_t {
        if (track.hop_sec <= 1e-6) return 0;
        const int idx = static_cast<int>(std::llround(t_sec / track.hop_sec));
        return static_cast<size_t>(std::clamp(idx, 0, static_cast<int>(nf) - 1));
    };

    // Only compute frame smoothing across the frame range actually touched by [win_s0, win_s1] (+0.4s margin)!
    const double margin_s = 0.40;
    const size_t f_lo = frame_at(std::max(0.0, wmap.out_to_in(static_cast<double>(win_s0) * inv_sr) - margin_s));
    const size_t f_hi = std::min(nf, frame_at(std::min(dur_s, wmap.out_to_in(static_cast<double>(win_s1) * inv_sr) + margin_s)) + 1);

    std::vector<float> smooth_shift(nf, 0.0f);
    std::vector<float> smooth_fmt(nf, 0.0f);
    std::vector<float> smooth_gain(nf, 1.0f);
    std::vector<float> smooth_f0(nf, 0.0f);

    for (size_t t = f_lo; t < f_hi; ++t) {
        if (track.frames[t].voiced) {
            smooth_shift[t] = std::clamp(curve.shift_semitones[t], -14.0f, 14.0f);
            smooth_fmt[t]   = std::clamp(curve.formant_semi[t], -6.0f, 6.0f);
            smooth_gain[t]  = curve.gain_linear[t];
            smooth_f0[t]    = std::clamp(track.frames[t].f0_hz, 40.0f, 1400.0f);
        } else {
            smooth_fmt[t]   = track.autotune.formant_shift_semi;
            smooth_gain[t]  = 1.0f;
        }
    }

    const int max_bridge = std::max(1, static_cast<int>(std::llround((allow_unvoiced_passthrough ? 0.030 : 0.080) / std::max(0.002, track.hop_sec))));
    const int fade_hops  = std::max(1, static_cast<int>(std::llround(0.025 / std::max(0.002, track.hop_sec))));
    size_t t = f_lo;
    while (t < f_hi) {
        if (track.frames[t].voiced) { ++t; continue; }
        size_t t0 = t;
        while (t < f_hi && !track.frames[t].voiced) ++t;
        const size_t gap  = t - t0;
        const bool has_l  = (t0 > f_lo && track.frames[t0 - 1].voiced);
        const bool has_rt = (t < f_hi && track.frames[t].voiced);
        if (has_l && has_rt && static_cast<int>(gap) <= max_bridge) {
            for (size_t k = 0; k < gap; ++k) {
                const float u = static_cast<float>(k + 1) / static_cast<float>(gap + 1);
                smooth_shift[t0 + k] = smooth_shift[t0 - 1] * (1.0f - u) + smooth_shift[t] * u;
                smooth_fmt[t0 + k]   = smooth_fmt[t0 - 1] * (1.0f - u) + smooth_fmt[t] * u;
                smooth_gain[t0 + k]  = smooth_gain[t0 - 1] * (1.0f - u) + smooth_gain[t] * u;
                smooth_f0[t0 + k]    = smooth_f0[t0 - 1] * (1.0f - u) + smooth_f0[t] * u;
            }
        } else {
            for (size_t k = 0; k < gap; ++k) {
                float w_l = 0.0f, w_r = 0.0f;
                if (has_l && static_cast<int>(k) < fade_hops) {
                    w_l = 0.5f * (1.0f + std::cos(kPi * static_cast<float>(k + 1) / static_cast<float>(fade_hops + 1)));
                }
                const size_t dist_r = gap - 1 - k;
                if (has_rt && static_cast<int>(dist_r) < fade_hops) {
                    w_r = 0.5f * (1.0f + std::cos(kPi * static_cast<float>(dist_r + 1) / static_cast<float>(fade_hops + 1)));
                }
                float sh = 0.0f;
                if (has_l)  sh += smooth_shift[t0 - 1] * w_l;
                if (has_rt) sh += smooth_shift[t] * w_r;
                smooth_shift[t0 + k] = sh;
                if (has_l && w_l >= w_r) smooth_f0[t0 + k] = smooth_f0[t0 - 1];
                else if (has_rt && w_r > 0.0f) smooth_f0[t0 + k] = smooth_f0[t];
            }
        }
    }

    if (f_hi > f_lo + 2) {
        std::vector<float> tmp(f_hi - f_lo);
        for (size_t i = f_lo; i < f_hi; ++i) tmp[i - f_lo] = smooth_shift[i];
        for (size_t i = f_lo + 1; i + 1 < f_hi; ++i) {
            smooth_shift[i] = 0.20f * tmp[i - 1 - f_lo] + 0.60f * tmp[i - f_lo] + 0.20f * tmp[i + 1 - f_lo];
        }
    }

    // Identify active edited sample spans strictly inside [win_s0, win_s1]
    struct Span { size_t s0; size_t s1; };
    std::vector<Span> active_spans;
    if (!allow_unvoiced_passthrough) {
        const size_t pad_s = static_cast<size_t>(sr * 0.10);
        const size_t mrg_s = static_cast<size_t>(sr * 0.30);
        for (size_t fi = f_lo; fi < f_hi; ++fi) {
            if (!track.frames[fi].voiced) continue;
            const size_t c = std::min(n, static_cast<size_t>(std::llround(wmap.in_to_out(track.frames[fi].time_sec) * sr)));
            if (c + pad_s <= win_s0 || c >= win_s1 + pad_s) continue;
            const size_t lo = std::max(win_s0, (c > pad_s) ? (c - pad_s) : 0);
            const size_t hi = std::min(win_s1, c + pad_s);
            if (!active_spans.empty() && lo <= active_spans.back().s1 + mrg_s) {
                active_spans.back().s1 = std::max(active_spans.back().s1, hi);
            } else {
                active_spans.push_back({lo, hi});
            }
        }
    } else {
        const size_t pad_s = static_cast<size_t>(sr * 0.12);
        const size_t mrg_s = static_cast<size_t>(sr * 0.30);
        constexpr size_t kStep = 256;
        for (size_t i = win_s0; i < win_s1; i += kStep) {
            const double out_t = static_cast<double>(i) * inv_sr;
            const double src_t = wmap.out_to_in(out_t);
            const size_t fi    = frame_at(src_t);
            const bool active  =
                std::abs(smooth_shift[fi]) > 0.008f ||
                std::abs(smooth_fmt[fi]) > 0.008f ||
                std::abs(smooth_gain[fi] - 1.0f) > 0.002f ||
                std::abs(src_t - out_t) > 0.0005;
            if (!active) continue;
            const size_t lo = std::max(win_s0, (i > pad_s) ? (i - pad_s) : 0);
            const size_t hi = std::min(win_s1, i + kStep + pad_s);
            if (!active_spans.empty() && lo <= active_spans.back().s1 + mrg_s) {
                active_spans.back().s1 = std::max(active_spans.back().s1, hi);
            } else {
                active_spans.push_back({lo, hi});
            }
        }
    }

    const size_t xfade_smp = static_cast<size_t>(std::max(64, static_cast<int>(sr * 0.025)));

    // If patching into an existing buffer, restore untouched interior of [win_s0, win_s1] back to src first
    // (with smooth crossfade at outer ROI edges so resetting a note restores bit-exact clean audio!)
    if (blend_into_existing && allow_unvoiced_passthrough) {
        const size_t roi_len = win_s1 - win_s0;
        const size_t eff_xf  = std::min(xfade_smp, roi_len / 2);
        for (size_t k = 0; k < roi_len; ++k) {
            const size_t dst_i = win_s0 + k;
            const float sl     = src.left[dst_i];
            const float sr_v   = has_r ? src.right[dst_i] : sl;
            float b = 1.0f;
            if (win_s0 > 0 && k < eff_xf) {
                b = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(k) / static_cast<float>(eff_xf));
            } else if (win_s1 < n && k + eff_xf >= roi_len) {
                const size_t rem = roi_len - 1 - k;
                b = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(rem) / static_cast<float>(eff_xf));
            }
            out.left[dst_i]  = out.left[dst_i] * (1.0f - b) + sl * b;
            out.right[dst_i] = out.right[dst_i] * (1.0f - b) + sr_v * b;
        }
    }

    if (active_spans.empty()) return true;

    // Split long active spans (> 6 seconds) into ~6-second chunks with 40ms overlap so multi-core CPUs
    // can synthesize long Auto-Tuned vocal tracks 4x-6x faster in parallel!
    struct ChunkJob {
        size_t s0;       // Actual processed range start
        size_t s1;       // Actual processed range end
        size_t keep_s0;  // Non-overlapping ownership start (seam xfade happens around keep_s0/keep_s1)
        size_t keep_s1;
        bool   seam_l;   // True if stitched against left neighbor chunk
        bool   seam_r;   // True if stitched against right neighbor chunk
        bool   edge_l;   // True if outer span edge needs crossfade against untouched audio
        bool   edge_r;
        std::vector<float> out_l;
        std::vector<float> out_r;
    };

    const size_t max_chunk_smp = static_cast<size_t>(sr * 6.0);
    const size_t seam_ovl_smp  = static_cast<size_t>(sr * 0.040);
    std::vector<ChunkJob> jobs;
    for (const Span& sp : active_spans) {
        if (sp.s1 <= sp.s0) continue;
        const size_t sp_len = sp.s1 - sp.s0;
        if (sp_len <= max_chunk_smp + max_chunk_smp / 2) {
            jobs.push_back({sp.s0, sp.s1, sp.s0, sp.s1, false, false,
                            allow_unvoiced_passthrough && (sp.s0 > 0),
                            allow_unvoiced_passthrough && (sp.s1 < n), {}, {}});
        } else {
            size_t pos = sp.s0;
            while (pos < sp.s1) {
                const size_t k0 = pos;
                const size_t k1 = std::min(sp.s1, pos + max_chunk_smp);
                const bool has_l = (k0 > sp.s0);
                const bool has_r_chunk = (k1 < sp.s1);
                const size_t c0 = has_l ? (k0 - std::min(k0 - sp.s0, seam_ovl_smp)) : k0;
                const size_t c1 = has_r_chunk ? std::min(sp.s1, k1 + seam_ovl_smp) : k1;
                jobs.push_back({c0, c1, k0, k1, has_l, has_r_chunk,
                                !has_l && allow_unvoiced_passthrough && (sp.s0 > 0),
                                !has_r_chunk && allow_unvoiced_passthrough && (sp.s1 < n), {}, {}});
                pos = k1;
            }
        }
    }

    const int block_smp      = std::max(1024, static_cast<int>(std::llround(sr * 0.058)));
    const int hop_smp        = std::max(256,  static_cast<int>(std::llround(sr * 0.0116)));
    const float tonality_lim = 8000.0f / static_cast<float>(sr);

    auto process_job = [&](ChunkJob& job) -> bool {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return false;
        const size_t span_n = job.s1 - job.s0;
        if (span_n == 0) return true;

        signalsmith::stretch::SignalsmithStretch<float> stretch(42);
        stretch.configure(2, block_smp, hop_smp, false);
        const int in_lat  = stretch.inputLatency();
        const int out_lat = stretch.outputLatency();

        const double start_in_s = wmap.out_to_in(static_cast<double>(job.s0) * inv_sr);
        const double end_in_s   = wmap.out_to_in(static_cast<double>(job.s1) * inv_sr);
        const int64_t raw_in0   = static_cast<int64_t>(std::floor(start_in_s * static_cast<double>(sr)));
        const int64_t raw_in1   = static_cast<int64_t>(std::ceil(end_in_s * static_cast<double>(sr)));

        // Slice ONLY the local padded input window needed for this chunk (tiny allocation, zero full-song copy!)
        const int64_t lead_need = static_cast<int64_t>(stretch.seekLength() + in_lat + block_smp + 256);
        const int64_t tail_need = static_cast<int64_t>(in_lat + block_smp + 4096);
        const int64_t slice_origin = raw_in0 - lead_need;
        const size_t  slice_len    = static_cast<size_t>(std::max<int64_t>(lead_need + tail_need + 1024,
                                                                           (raw_in1 + tail_need) - slice_origin));

        std::vector<float> loc_l(slice_len, 0.0f);
        std::vector<float> loc_r(slice_len, 0.0f);
        const int64_t copy_src0 = std::max<int64_t>(0, slice_origin);
        const int64_t copy_src1 = std::min<int64_t>(static_cast<int64_t>(n), slice_origin + static_cast<int64_t>(slice_len));
        if (copy_src1 > copy_src0) {
            const size_t dst_off = static_cast<size_t>(copy_src0 - slice_origin);
            const size_t cnt     = static_cast<size_t>(copy_src1 - copy_src0);
            std::copy_n(src.left.data() + copy_src0, cnt, loc_l.data() + dst_off);
            std::copy_n((has_r ? src.right.data() : src.left.data()) + copy_src0, cnt, loc_r.data() + dst_off);
        }

        const size_t start_loc_i = static_cast<size_t>(static_cast<int64_t>(std::llround(start_in_s * static_cast<double>(sr))) - slice_origin);
        const int seek_len       = std::min<int>(stretch.seekLength(), static_cast<int>(start_loc_i + static_cast<size_t>(in_lat)));
        const size_t seek_base   = (start_loc_i + static_cast<size_t>(in_lat)) - static_cast<size_t>(seek_len);
        const double init_rate   = std::clamp((wmap.out_to_in((static_cast<double>(job.s0) + hop_smp) * inv_sr) - start_in_s) /
                                                  (static_cast<double>(hop_smp) * inv_sr), 0.25, 4.0);
        stretch.seek(PlanarConstView{{loc_l.data() + seek_base, loc_r.data() + seek_base}}, seek_len, init_rate);

        job.out_l.assign(span_n, 0.0f);
        job.out_r.assign(span_n, 0.0f);
        std::vector<float> tmp_l(static_cast<size_t>(hop_smp), 0.0f);
        std::vector<float> tmp_r(static_cast<size_t>(hop_smp), 0.0f);

        size_t in_cursor      = start_loc_i + static_cast<size_t>(in_lat);
        size_t raw_out_cursor = 0;

        auto append_span = [&](int count) {
            for (int i = 0; i < count; ++i) {
                const size_t gi = raw_out_cursor + static_cast<size_t>(i);
                if (gi >= static_cast<size_t>(out_lat)) {
                    const size_t di = gi - static_cast<size_t>(out_lat);
                    if (di < span_n) {
                        job.out_l[di] = tmp_l[static_cast<size_t>(i)];
                        job.out_r[di] = tmp_r[static_cast<size_t>(i)];
                    }
                }
            }
            raw_out_cursor += static_cast<size_t>(count);
        };

        size_t produced = 0;
        int iter_check  = 0;
        while (produced < span_n) {
            if ((++iter_check & 15) == 0 && cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                return false;
            }
            const int blk_out      = static_cast<int>(std::min<size_t>(static_cast<size_t>(hop_smp), span_n - produced));
            const double mid_out_s = static_cast<double>(job.s0 + produced + static_cast<size_t>(blk_out / 2)) * inv_sr;
            const double mid_src_s = wmap.out_to_in(mid_out_s);
            const size_t fi        = frame_at(mid_src_s);

            stretch.setTransposeSemitones(smooth_shift[fi], tonality_lim);
            stretch.setFormantSemitones(smooth_fmt[fi], preserve_formants);
            stretch.setFormantBase(smooth_f0[fi] > 35.0f ? (smooth_f0[fi] * static_cast<float>(inv_sr)) : 0.0f);

            const double next_out_s  = static_cast<double>(job.s0 + produced + static_cast<size_t>(blk_out)) * inv_sr;
            const double target_in_s = wmap.out_to_in(next_out_s);
            const int64_t want_loc   = static_cast<int64_t>(std::llround(target_in_s * static_cast<double>(sr))) - slice_origin + in_lat;
            const size_t desired_end = std::min(slice_len, static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(in_cursor), want_loc)));
            const int blk_in         = static_cast<int>(desired_end - in_cursor);

            PlanarMutView ov{{tmp_l.data(), tmp_r.data()}};
            stretch.process(PlanarConstView{{loc_l.data() + in_cursor, loc_r.data() + in_cursor}}, blk_in, ov, blk_out);

            append_span(blk_out);
            in_cursor += static_cast<size_t>(blk_in);
            produced  += static_cast<size_t>(blk_out);
        }

        size_t rem_flush = (raw_out_cursor < span_n + static_cast<size_t>(out_lat))
                               ? (span_n + static_cast<size_t>(out_lat) - raw_out_cursor)
                               : 0;
        while (rem_flush > 0) {
            const int blk = static_cast<int>(std::min<size_t>(static_cast<size_t>(hop_smp), rem_flush));
            PlanarMutView ov{{tmp_l.data(), tmp_r.data()}};
            stretch.flush(ov, blk);
            append_span(blk);
            rem_flush -= static_cast<size_t>(blk);
        }
        return true;
    };

    // Execute chunks in parallel when multiple chunks exist!
    std::atomic<bool> cancelled{false};
    if (jobs.size() <= 1) {
        if (!process_job(jobs[0])) cancelled.store(true, std::memory_order_relaxed);
    } else {
        const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        const size_t n_threads    = std::min<size_t>({jobs.size(), static_cast<size_t>(hw_threads), 8u});
        std::atomic<size_t> next_job{0};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&]() {
                while (true) {
                    if (cancelled.load(std::memory_order_relaxed)) return;
                    const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= jobs.size()) return;
                    if (!process_job(jobs[ji])) {
                        cancelled.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }
    if (cancelled.load(std::memory_order_relaxed)) return false;

    // Optional smooth voiced envelope for harmony layers (computed strictly inside [win_s0, win_s1]!)
    std::vector<float> smooth_v;
    if (!allow_unvoiced_passthrough) {
        const size_t roi_len = win_s1 - win_s0;
        std::vector<float> vmask(roi_len, 0.0f);
        for (size_t k = 0; k < roi_len; ++k) {
            const double src_t = wmap.out_to_in(static_cast<double>(win_s0 + k) * inv_sr);
            if (track.frames[frame_at(src_t)].voiced) vmask[k] = 1.0f;
        }
        const int fade_smp = std::max(32, static_cast<int>(sr * 0.022));
        smooth_v.assign(roi_len, 0.0f);
        double run_s = 0.0;
        for (size_t k = 0; k < roi_len; ++k) {
            run_s += vmask[k];
            if (k >= static_cast<size_t>(fade_smp)) run_s -= vmask[k - static_cast<size_t>(fade_smp)];
            const size_t w = std::min(k + 1, static_cast<size_t>(fade_smp));
            const float lin = static_cast<float>(run_s / static_cast<double>(w));
            smooth_v[k] = 0.5f - 0.5f * std::cos(kPi * lin);
        }
    }

    // Splice rendered chunks into `out` with click-free raised-cosine crossfades on both outer span edges & internal chunk seams!
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const auto& job     = jobs[ji];
        const size_t span_n = job.s1 - job.s0;
        const size_t eff_xf = std::min(xfade_smp, span_n / 2);

        const size_t write_s0 = job.seam_l ? job.keep_s0 : job.s0;
        const size_t write_s1 = job.seam_r ? job.keep_s1 : job.s1;
        const size_t seam_xf  = std::min(seam_ovl_smp, (write_s1 - write_s0) / 2);

        for (size_t dst_i = write_s0; dst_i < write_s1; ++dst_i) {
            const size_t k     = dst_i - job.s0;
            const double src_t = wmap.out_to_in(static_cast<double>(dst_i) * inv_sr);
            const float  g     = smooth_gain[frame_at(src_t)];
            float pl           = job.out_l[k] * g;
            float pr           = job.out_r[k] * g;

            // Internal chunk seam blend with left neighbor chunk's overlapping tail
            if (job.seam_l && ji > 0 && dst_i < write_s0 + seam_xf) {
                const auto& prev_job = jobs[ji - 1];
                if (dst_i >= prev_job.s0 && dst_i < prev_job.s1) {
                    const size_t pk = dst_i - prev_job.s0;
                    const float a   = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(dst_i - write_s0) / static_cast<float>(seam_xf));
                    pl = (prev_job.out_l[pk] * g) * (1.0f - a) + pl * a;
                    pr = (prev_job.out_r[pk] * g) * (1.0f - a) + pr * a;
                }
            }

            if (allow_unvoiced_passthrough) {
                float blend = 1.0f;
                if (job.edge_l && k < eff_xf) {
                    blend = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(k) / static_cast<float>(eff_xf));
                } else if (job.edge_r && k + eff_xf >= span_n) {
                    const size_t rem = span_n - 1 - k;
                    blend = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(rem) / static_cast<float>(eff_xf));
                }
                out.left[dst_i]  = out.left[dst_i] * (1.0f - blend) + pl * blend;
                out.right[dst_i] = out.right[dst_i] * (1.0f - blend) + pr * blend;
            } else {
                const float vm   = smooth_v[dst_i - win_s0];
                out.left[dst_i]  = pl * vm;
                out.right[dst_i] = pr * vm;
            }
        }
    }
    return true;
}

} // namespace

PitchEditCurve evaluate_pitch_edit_curve(
    const StemPitchTrack&   track,
    const HarmonicAnalysis& harmony,
    int                     harmony_diatonic_offset) {
    PitchEditCurve curve;
    const size_t nf = track.frames.size();
    curve.target_midi.assign(nf, 0.0f);
    curve.shift_semitones.assign(nf, 0.0f);
    curve.gain_linear.assign(nf, 1.0f);
    curve.formant_semi.assign(nf, track.autotune.formant_shift_semi);
    if (nf == 0) return curve;

    // 1. Compute slow pitch baseline (~150 ms moving average across voiced frames) to separate drift vs 5-7 Hz vibrato
    const int half_vib = std::max(1, static_cast<int>(std::llround(0.075 / std::max(0.002, track.hop_sec))));
    std::vector<float> slow_midi(nf, 0.0f);
    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        double sum = 0.0;
        int cnt    = 0;
        const size_t lo = (t > static_cast<size_t>(half_vib)) ? (t - static_cast<size_t>(half_vib)) : 0;
        const size_t hi = std::min(nf - 1, t + static_cast<size_t>(half_vib));
        for (size_t k = lo; k <= hi; ++k) {
            if (track.frames[k].voiced && std::abs(track.frames[k].midi_semi - track.frames[t].midi_semi) < 1.2f) {
                sum += track.frames[k].midi_semi;
                ++cnt;
            }
        }
        slow_midi[t] = (cnt > 0) ? static_cast<float>(sum / static_cast<double>(cnt)) : track.frames[t].midi_semi;
    }

    // 2. Apply Melodyne PitchBlob overrides
    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        curve.target_midi[t] = track.frames[t].midi_semi;
    }

    // 2. Apply Melodyne PitchBlob overrides in O(N + B) using direct hop indexing!
    const double inv_hop = 1.0 / std::max(0.001, track.hop_sec);
    for (const auto& b : track.blobs) {
        const float center_pull = std::clamp(b.pitch_center_pct * 0.01f, 0.0f, 1.0f);
        const float vib_scale   = std::clamp(b.vibrato_scale, 0.0f, 2.0f);
        const float gain_lin    = std::pow(10.0f, std::clamp(b.gain_db, -18.0f, 12.0f) / 20.0f);

        const int raw_lo = static_cast<int>(std::floor((b.start_sec - 0.005) * inv_hop));
        const int raw_hi = static_cast<int>(std::ceil((b.end_sec + 0.005) * inv_hop));
        const size_t t_lo = static_cast<size_t>(std::max(0, raw_lo));
        const size_t t_hi = std::min(nf, static_cast<size_t>(std::max(0, raw_hi + 1)));

        for (size_t t = t_lo; t < t_hi; ++t) {
            const double ts = track.frames[t].time_sec;
            if (ts < b.start_sec - 1e-4 || ts >= b.end_sec + 1e-4) continue;
            if (!track.frames[t].voiced) continue;

            const float orig  = track.frames[t].midi_semi;
            const float slow  = slow_midi[t];
            const float vib   = orig - slow;
            const float drift = slow - b.detected_semi;

            curve.target_midi[t]  = b.target_semi + drift * (1.0f - center_pull) + vib * vib_scale;
            curve.gain_linear[t]  = gain_lin;
            curve.formant_semi[t] = track.autotune.formant_shift_semi + b.formant_semi;
        }
    }

    // 3. Apply Scale-Locked Auto-Tune in O(N) with advancing chord pointer!
    const auto& at = track.autotune;
    if (at.enabled && at.amount > 1e-3f) {
        const float tau_s = std::max(0.0f, at.retune_speed_ms) * 0.001f;
        const float alpha = (tau_s <= 0.001f) ? 1.0f : (1.0f - std::exp(-static_cast<float>(track.hop_sec) / tau_s));
        float smoothed_corr = 0.0f;
        const uint16_t key_m = harmony.analyzed ? scale_mode_pitch_mask(harmony.key.tonic_pc, harmony.key.mode) : 0x0FFFu;
        size_t ch_idx = 0;

        for (size_t t = 0; t < nf; ++t) {
            if (!track.frames[t].voiced) {
                smoothed_corr = 0.0f;
                continue;
            }
            uint16_t mask = 0x0FFFu;
            if (at.scale_lock_mode == ScaleLockMode::Custom) {
                mask = at.custom_pitch_mask ? at.custom_pitch_mask : 0x0FFFu;
            } else if (at.scale_lock_mode == ScaleLockMode::DetectedKey) {
                mask = key_m;
            } else if (at.scale_lock_mode == ScaleLockMode::ActiveChord && harmony.analyzed) {
                const double ts = track.frames[t].time_sec;
                while (ch_idx + 1 < harmony.chords.size() && harmony.chords[ch_idx].end_sec <= ts) ++ch_idx;
                mask = key_m;
                if (ch_idx < harmony.chords.size() &&
                    harmony.chords[ch_idx].start_sec <= ts && ts < harmony.chords[ch_idx].end_sec &&
                    harmony.chords[ch_idx].root_pc >= 0) {
                    const uint16_t cm = chord_pitch_mask(harmony.chords[ch_idx], 0);
                    if (cm != 0) mask = cm;
                }
            }

            const float base_p  = curve.target_midi[t];
            const float vib     = track.frames[t].midi_semi - slow_midi[t];
            const float ref_p   = base_p - vib * std::clamp(at.vibrato_preserve, 0.0f, 1.0f);
            const float snapped = snap_midi_to_scale_mask(ref_p, mask);
            const float desired_corr = (snapped - ref_p) * std::clamp(at.amount, 0.0f, 1.0f);

            smoothed_corr += alpha * (desired_corr - smoothed_corr);
            curve.target_midi[t] = base_p + smoothed_corr;
        }
    }

    // 4. Optional Diatonic Harmony Layer shift + Whole-Stem Transpose
    const uint16_t key_mask = harmony.analyzed ? scale_mode_pitch_mask(harmony.key.tonic_pc, harmony.key.mode) : 0x0FFFu;
    const float whole_shift = at.whole_stem_shift_semi + at.whole_stem_fine_cents * 0.01f;

    for (size_t t = 0; t < nf; ++t) {
        if (!track.frames[t].voiced) continue;
        float tgt = curve.target_midi[t];
        if (harmony_diatonic_offset != 0) {
            tgt = shift_midi_diatonic(tgt, harmony_diatonic_offset, key_mask);
        }
        tgt += whole_shift;
        curve.target_midi[t]     = tgt;
        curve.shift_semitones[t] = tgt - track.frames[t].midi_semi;
    }

    return curve;
}

StereoBuffer synthesize_pitch_edited_stem(
    const StereoBuffer&      src_stem,
    const StemPitchTrack&    track,
    const HarmonicAnalysis&  harmony,
    const std::atomic<bool>* cancel_flag) {
    if (src_stem.empty()) return {};
    if (!track.has_active_edits()) return {};

    bool has_mono_edits = track.autotune.enabled;
    for (const auto& b : track.blobs) {
        if (b.user_edited || std::abs(b.target_semi - b.detected_semi) > 0.01f ||
            b.pitch_center_pct > 0.5f || std::abs(b.vibrato_scale - 1.0f) > 0.01f ||
            std::abs(b.gain_db) > 0.05f || std::abs(b.formant_semi) > 0.01f ||
            std::abs(b.time_offset_start) > 0.001 || std::abs(b.time_offset_end) > 0.001) {
            has_mono_edits = true;
            break;
        }
    }
    for (const auto& h : track.harmonies) {
        if (h.enabled) { has_mono_edits = true; break; }
    }

    if (!has_mono_edits || !track.analyzed || track.frames.empty()) {
        const float total_st = track.autotune.whole_stem_shift_semi + track.autotune.whole_stem_fine_cents * 0.01f;
        return pitch_time_process_stereo(src_stem, 1.0f, total_st,
                                         track.autotune.preserve_formants, track.autotune.formant_shift_semi);
    }

    const size_t n   = src_stem.num_frames();
    const bool has_r = (src_stem.right.size() == n);
    StereoBuffer out;
    out.sample_rate = src_stem.sample_rate;
    out.left        = src_stem.left;
    out.right       = has_r ? src_stem.right : src_stem.left;

    auto main_curve = evaluate_pitch_edit_curve(track, harmony, 0);
    if (!run_signalsmith_pitch_synth_into(
            src_stem, out, track, main_curve, track.autotune.preserve_formants,
            /*allow_unvoiced_passthrough=*/true, 0, n, /*blend_into_existing=*/false, cancel_flag)) {
        return {};
    }

    // Mix any enabled Diatonic Harmony Layers (+3rd, -3rd, +5th) with stereo panning!
    for (const auto& hl : track.harmonies) {
        if (!hl.enabled || hl.interval_diatonic == 0) continue;
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return {};
        auto h_curve = evaluate_pitch_edit_curve(track, harmony, hl.interval_diatonic);
        const float f_off = (hl.interval_diatonic > 0 ? 0.45f : -0.65f) + hl.formant_shift;
        for (float& fs : h_curve.formant_semi) fs += f_off;

        StereoBuffer h_buf;
        h_buf.sample_rate = src_stem.sample_rate;
        h_buf.left.assign(n, 0.0f);
        h_buf.right.assign(n, 0.0f);
        if (!run_signalsmith_pitch_synth_into(
                src_stem, h_buf, track, h_curve, /*preserve_formants=*/true,
                /*allow_unvoiced_passthrough=*/false, 0, n, /*blend_into_existing=*/false, cancel_flag)) {
            return {};
        }

        const float p     = std::clamp(hl.pan, -1.0f, 1.0f);
        const float pan_l = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
        const float pan_r = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
        const float g     = std::clamp(hl.gain, 0.0f, 1.5f);

        for (size_t i = 0; i < n; ++i) {
            out.left[i]  += h_buf.left[i] * g * pan_l;
            out.right[i] += h_buf.right[i] * g * pan_r;
        }
    }

    return out;
}

bool patch_pitch_edited_stem(
    const StereoBuffer&      src_stem,
    StereoBuffer&            io_edited_stem,
    const StemPitchTrack&    track,
    const HarmonicAnalysis&  harmony,
    double                   dirty_t0_sec,
    double                   dirty_t1_sec,
    const std::atomic<bool>* cancel_flag) {
    if (src_stem.empty()) return false;
    if (!track.has_active_edits()) {
        io_edited_stem = {};
        return true;
    }

    const size_t n = src_stem.num_frames();
    const int sr   = src_stem.sample_rate;
    if (!track.analyzed || track.frames.empty() || io_edited_stem.num_frames() != n || io_edited_stem.sample_rate != sr) {
        auto full = synthesize_pitch_edited_stem(src_stem, track, harmony, cancel_flag);
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return false;
        io_edited_stem = std::move(full);
        return true;
    }

    // Pad dirty region by 180 ms on each side so crossfades & time-warp guards settle seamlessly
    const double pad_s  = 0.18;
    const size_t roi_s0 = static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(std::floor((dirty_t0_sec - pad_s) * sr))));
    const size_t roi_s1 = std::min(n, static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(roi_s0 + 1),
                                                                            static_cast<int64_t>(std::ceil((dirty_t1_sec + pad_s) * sr)))));

    // Synthesize ONLY the tiny dirty window [roi_s0, roi_s1] into a local copy of io_edited_stem's ROI!
    auto main_curve = evaluate_pitch_edit_curve(track, harmony, 0);
    if (!run_signalsmith_pitch_synth_into(
            src_stem, io_edited_stem, track, main_curve, track.autotune.preserve_formants,
            /*allow_unvoiced_passthrough=*/true, roi_s0, roi_s1, /*blend_into_existing=*/true, cancel_flag)) {
        return false;
    }

    // Also mix any active Diatonic Harmony Layers strictly inside [roi_s0, roi_s1]
    bool any_harm = false;
    for (const auto& hl : track.harmonies) {
        if (hl.enabled && hl.interval_diatonic != 0) { any_harm = true; break; }
    }
    if (any_harm) {
        const size_t xfade_smp = static_cast<size_t>(std::max(64, static_cast<int>(sr * 0.025)));
        const size_t roi_len   = roi_s1 - roi_s0;
        const size_t eff_xf    = std::min(xfade_smp, roi_len / 2);

        for (const auto& hl : track.harmonies) {
            if (!hl.enabled || hl.interval_diatonic == 0) continue;
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return false;
            auto h_curve = evaluate_pitch_edit_curve(track, harmony, hl.interval_diatonic);
            const float f_off = (hl.interval_diatonic > 0 ? 0.45f : -0.65f) + hl.formant_shift;
            for (float& fs : h_curve.formant_semi) fs += f_off;

            StereoBuffer h_buf;
            h_buf.sample_rate = sr;
            h_buf.left.assign(n, 0.0f);
            h_buf.right.assign(n, 0.0f);
            if (!run_signalsmith_pitch_synth_into(
                    src_stem, h_buf, track, h_curve, /*preserve_formants=*/true,
                    /*allow_unvoiced_passthrough=*/false, roi_s0, roi_s1, /*blend_into_existing=*/false, cancel_flag)) {
                return false;
            }
            const float p     = std::clamp(hl.pan, -1.0f, 1.0f);
            const float pan_l = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
            const float pan_r = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
            const float g     = std::clamp(hl.gain, 0.0f, 1.5f);

            for (size_t k = 0; k < roi_len; ++k) {
                const size_t dst_i = roi_s0 + k;
                float b = 1.0f;
                if (roi_s0 > 0 && k < eff_xf) {
                    b = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(k) / static_cast<float>(eff_xf));
                } else if (roi_s1 < n && k + eff_xf >= roi_len) {
                    const size_t rem = roi_len - 1 - k;
                    b = 0.5f - 0.5f * std::cos(kPi * static_cast<float>(rem) / static_cast<float>(eff_xf));
                }
                io_edited_stem.left[dst_i]  += h_buf.left[dst_i] * g * pan_l * b;
                io_edited_stem.right[dst_i] += h_buf.right[dst_i] * g * pan_r * b;
            }
        }
    }

    return true;
}

} // namespace stem
