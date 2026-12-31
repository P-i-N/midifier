#include "core/time_stretch.hpp"
#include "core/beat_grid.hpp"

#include "signalsmith-stretch/signalsmith-stretch.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace stem {

namespace {

// Helper adapter exposing planar channel pointers to SignalsmithStretch
struct PlanarView {
    const std::vector<const float*>& ptrs;
    const float* operator[](int c) const { return ptrs[static_cast<size_t>(c)]; }
};

struct MutablePlanarView {
    std::vector<float*>& ptrs;
    float* operator[](int c) const { return ptrs[static_cast<size_t>(c)]; }
};

// Core multi-channel phase-locked piecewise warp engine.
// All channels in `in_channels` must share the same frame length `n_in`.
std::vector<std::vector<float>> warp_multichannel_internal(
    const std::vector<const float*>& in_channels,
    size_t                           n_in,
    int                              sample_rate,
    const TimeWarpMap&               map,
    const std::atomic<bool>*         cancel_flag,
    std::function<void(float)>       progress_cb) {
    const int n_ch = static_cast<int>(in_channels.size());
    if (n_ch == 0 || n_in == 0 || sample_rate <= 0) return {};

    const size_t n_out = std::max<size_t>(1, static_cast<size_t>(std::llround(map.out_duration_sec * sample_rate)));
    std::vector<std::vector<float>> out_channels(static_cast<size_t>(n_ch), std::vector<float>(n_out, 0.0f));

    // Fast path: identity map (ratio ~ 1.0 everywhere)
    bool is_identity = true;
    for (const auto& a : map.anchors) {
        if (std::abs(a.in_sec - a.out_sec) > 0.0005) {
            is_identity = false;
            break;
        }
    }
    if (is_identity && std::abs(static_cast<double>(n_out) - static_cast<double>(n_in)) <= 2.0) {
        const size_t copy_n = std::min(n_in, n_out);
        for (int c = 0; c < n_ch; ++c) {
            std::copy_n(in_channels[static_cast<size_t>(c)], copy_n, out_channels[static_cast<size_t>(c)].data());
        }
        if (progress_cb) progress_cb(1.0f);
        return out_channels;
    }

    signalsmith::stretch::SignalsmithStretch<float> stretch(42);
    stretch.presetDefault(n_ch, static_cast<float>(sample_rate), false);

    const int in_lat  = stretch.inputLatency();
    const int out_lat = stretch.outputLatency();

    // Stream directly from `in_channels` without allocating a 500 MB - 1 GB padded copy of the entire song!
    // Only allocate a tiny scratch tail buffer when a block extends past `n_in`.
    const size_t padded_total = n_in + static_cast<size_t>(in_lat + 4096);
    std::vector<std::vector<float>> tail_scratch(static_cast<size_t>(n_ch));
    auto bind_in_slice = [&](size_t start, int len, std::vector<const float*>& ptrs) {
        if (start + static_cast<size_t>(len) <= n_in) {
            for (int c = 0; c < n_ch; ++c) ptrs[static_cast<size_t>(c)] = in_channels[static_cast<size_t>(c)] + start;
        } else {
            const size_t ulen  = static_cast<size_t>(std::max(1, len));
            const size_t avail = (start < n_in) ? std::min(ulen, n_in - start) : 0;
            for (int c = 0; c < n_ch; ++c) {
                auto& buf = tail_scratch[static_cast<size_t>(c)];
                if (buf.size() < ulen) buf.resize(ulen);
                if (avail > 0) std::memcpy(buf.data(), in_channels[static_cast<size_t>(c)] + start, avail * sizeof(float));
                if (ulen > avail) std::memset(buf.data() + avail, 0, (ulen - avail) * sizeof(float));
                ptrs[static_cast<size_t>(c)] = buf.data();
            }
        }
    };

    const double init_in_dt = map.out_to_in(0.1) - map.out_to_in(0.0);
    const double init_rate  = std::clamp(init_in_dt / 0.1, 0.25, 4.0);

    std::vector<const float*> blk_in_ptrs(static_cast<size_t>(n_ch));
    if (in_lat > 0) {
        bind_in_slice(0, in_lat, blk_in_ptrs);
        stretch.seek(PlanarView{blk_in_ptrs}, in_lat, init_rate);
    }

    constexpr int kOutBlock = 512;
    std::vector<std::vector<float>> tmp_out(static_cast<size_t>(n_ch), std::vector<float>(kOutBlock, 0.0f));
    std::vector<float*> tmp_out_ptrs(static_cast<size_t>(n_ch));
    for (int c = 0; c < n_ch; ++c) tmp_out_ptrs[static_cast<size_t>(c)] = tmp_out[static_cast<size_t>(c)].data();

    size_t in_cursor               = static_cast<size_t>(in_lat);
    size_t raw_out_cursor          = 0;
    const size_t total_process_out = n_out;
    const double inv_sr            = 1.0 / static_cast<double>(sample_rate);

    // Channel-major memcpy output (replaces sample-major scatter across 24 channels!)
    auto append_output = [&](int count) {
        const size_t ucount = static_cast<size_t>(count);
        const size_t g0     = raw_out_cursor;
        const size_t g1     = g0 + ucount;
        const size_t lat    = static_cast<size_t>(out_lat);
        if (g1 > lat) {
            const size_t src_off = (g0 < lat) ? (lat - g0) : 0;
            const size_t dst_off = (g0 < lat) ? 0 : (g0 - lat);
            if (dst_off < n_out) {
                const size_t copy_n = std::min(ucount - src_off, n_out - dst_off);
                for (int c = 0; c < n_ch; ++c) {
                    std::memcpy(out_channels[static_cast<size_t>(c)].data() + dst_off,
                                tmp_out[static_cast<size_t>(c)].data() + src_off,
                                copy_n * sizeof(float));
                }
            }
        }
        raw_out_cursor = g1;
    };

    size_t out_produced = 0;
    while (out_produced < total_process_out) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return {};
        }
        const int blk_out = static_cast<int>(std::min<size_t>(kOutBlock, total_process_out - out_produced));
        const double next_out_sec = static_cast<double>(out_produced + static_cast<size_t>(blk_out)) * inv_sr;
        const double target_in_sample = map.out_to_in(next_out_sec) * static_cast<double>(sample_rate) + static_cast<double>(in_lat);

        const size_t desired_in_end = std::min(padded_total,
            static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(in_cursor), std::llround(target_in_sample))));
        const int blk_in = static_cast<int>(desired_in_end - in_cursor);

        bind_in_slice(in_cursor, blk_in, blk_in_ptrs);
        MutablePlanarView out_view{tmp_out_ptrs};
        stretch.process(PlanarView{blk_in_ptrs}, blk_in, out_view, blk_out);

        append_output(blk_out);
        in_cursor    += static_cast<size_t>(blk_in);
        out_produced += static_cast<size_t>(blk_out);

        if (progress_cb && (out_produced % (kOutBlock * 16) == 0 || out_produced >= total_process_out)) {
            progress_cb(static_cast<float>(out_produced) / static_cast<float>(total_process_out) * 0.95f);
        }
    }

    // Flush the remaining `out_lat` samples at the end so the final `out_lat` frames of the song are recovered.
    size_t remaining_flush = (raw_out_cursor < n_out + static_cast<size_t>(out_lat))
                                 ? (n_out + static_cast<size_t>(out_lat) - raw_out_cursor)
                                 : 0;
    while (remaining_flush > 0) {
        const int blk = static_cast<int>(std::min<size_t>(kOutBlock, remaining_flush));
        MutablePlanarView out_view{tmp_out_ptrs};
        stretch.flush(out_view, blk);
        append_output(blk);
        remaining_flush -= static_cast<size_t>(blk);
    }

    if (progress_cb) progress_cb(1.0f);
    return out_channels;
}

} // namespace

double TimeWarpMap::out_to_in(double out_sec) const {
    if (anchors.size() < 2) return std::clamp(out_sec, 0.0, in_duration_sec);
    if (out_sec <= anchors.front().out_sec) {
        return std::max(0.0, anchors.front().in_sec + (out_sec - anchors.front().out_sec));
    }
    if (out_sec >= anchors.back().out_sec) {
        const auto& a0 = anchors[anchors.size() - 2];
        const auto& a1 = anchors.back();
        const double slope = (a1.in_sec - a0.in_sec) / std::max(1e-9, a1.out_sec - a0.out_sec);
        return std::clamp(a1.in_sec + (out_sec - a1.out_sec) * slope, 0.0, in_duration_sec);
    }
    auto it = std::upper_bound(anchors.begin(), anchors.end(), out_sec,
                               [](double val, const Anchor& a) { return val < a.out_sec; });
    if (it == anchors.begin()) return anchors.front().in_sec;
    const auto& a1 = *it;
    const auto& a0 = *(it - 1);
    const double t = (out_sec - a0.out_sec) / std::max(1e-9, a1.out_sec - a0.out_sec);
    return a0.in_sec + t * (a1.in_sec - a0.in_sec);
}

double TimeWarpMap::in_to_out(double in_sec) const {
    if (anchors.size() < 2) return std::clamp(in_sec, 0.0, out_duration_sec);
    if (in_sec <= anchors.front().in_sec) {
        return std::max(0.0, anchors.front().out_sec + (in_sec - anchors.front().in_sec));
    }
    if (in_sec >= anchors.back().in_sec) {
        const auto& a0 = anchors[anchors.size() - 2];
        const auto& a1 = anchors.back();
        const double slope = (a1.out_sec - a0.out_sec) / std::max(1e-9, a1.in_sec - a0.in_sec);
        return std::clamp(a1.out_sec + (in_sec - a1.in_sec) * slope, 0.0, out_duration_sec);
    }
    auto it = std::upper_bound(anchors.begin(), anchors.end(), in_sec,
                               [](double val, const Anchor& a) { return val < a.in_sec; });
    if (it == anchors.begin()) return anchors.front().out_sec;
    const auto& a1 = *it;
    const auto& a0 = *(it - 1);
    const double t = (in_sec - a0.in_sec) / std::max(1e-9, a1.in_sec - a0.in_sec);
    return a0.out_sec + t * (a1.out_sec - a0.out_sec);
}

TimeWarpMap build_tempo_warp_map(
    const BeatGrid& grid,
    double          target_bpm,
    double          in_duration_sec) {
    TimeWarpMap map;
    map.target_bpm      = std::clamp(target_bpm, 30.0, 300.0);
    map.in_duration_sec = std::max(0.0, in_duration_sec);

    if (grid.beats_sec.size() < 2 || in_duration_sec <= 0.05) {
        map.out_duration_sec = map.in_duration_sec;
        map.anchors          = {{0.0, 0.0}, {map.in_duration_sec, map.out_duration_sec}};
        return map;
    }

    const double target_beat_sec = 60.0 / map.target_bpm;

    // Collect strictly valid in-range beats
    std::vector<double> beats;
    beats.reserve(grid.beats_sec.size());
    for (double b : grid.beats_sec) {
        if (b >= -1e-4 && b <= in_duration_sec + 1e-4) {
            const double bc = std::clamp(b, 0.0, in_duration_sec);
            if (beats.empty() || bc > beats.back() + 0.04) {
                beats.push_back(bc);
            }
        }
    }

    if (beats.size() < 2) {
        map.out_duration_sec = map.in_duration_sec;
        map.anchors          = {{0.0, 0.0}, {map.in_duration_sec, map.out_duration_sec}};
        return map;
    }

    // Preserve pre-roll before Beat 0 cleanly at the initial beat's tempo ratio (or 1:1 if tiny)
    const double first_ibi = std::clamp(beats[1] - beats[0], 0.12, 2.5);
    const double lead_ratio = std::clamp(target_beat_sec / first_ibi, 0.5, 2.0);
    double out_t0 = beats.front() * lead_ratio;

    if (beats.front() > 0.005) {
        map.anchors.push_back({0.0, 0.0});
    } else {
        out_t0 = 0.0;
    }

    for (size_t i = 0; i < beats.size(); ++i) {
        const double in_t  = beats[i];
        const double out_t = out_t0 + static_cast<double>(i) * target_beat_sec;
        if (map.anchors.empty() || (in_t > map.anchors.back().in_sec + 1e-4 && out_t > map.anchors.back().out_sec + 1e-4)) {
            map.anchors.push_back({in_t, out_t});
        }
    }

    // Extrapolate final tail after the last beat up to `in_duration_sec`
    const double last_in = map.anchors.back().in_sec;
    if (in_duration_sec > last_in + 0.002) {
        const double last_ibi   = std::clamp(beats.back() - beats[beats.size() - 2], 0.12, 2.5);
        const double tail_ratio = std::clamp(target_beat_sec / last_ibi, 0.5, 2.0);
        const double tail_out   = map.anchors.back().out_sec + (in_duration_sec - last_in) * tail_ratio;
        map.anchors.push_back({in_duration_sec, tail_out});
    }

    map.out_duration_sec = map.anchors.back().out_sec;
    return map;
}

float compute_stereo_rms_db(const StereoBuffer& buf) {
    if (buf.empty()) return -120.0f;
    const size_t n = buf.num_frames();
    double sum_sq  = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double l = buf.left[i];
        const double r = (i < buf.right.size()) ? buf.right[i] : l;
        sum_sq += l * l + r * r;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(std::max<size_t>(1, 2 * n)));
    return (rms > 1e-6) ? static_cast<float>(20.0 * std::log10(rms)) : -120.0f;
}

BeatGrid build_straightened_beat_grid(
    const BeatGrid&    original_grid,
    const TimeWarpMap& map) {
    const int bpb = std::clamp(original_grid.beats_per_bar, 1, 16);
    const int bu  = original_grid.beat_unit > 0 ? original_grid.beat_unit : 4;
    double first_db_out = 0.0;
    if (!original_grid.downbeats_sec.empty()) {
        first_db_out = map.in_to_out(original_grid.downbeats_sec.front());
    } else if (!original_grid.beats_sec.empty()) {
        first_db_out = map.in_to_out(original_grid.beats_sec.front());
    }
    return make_regular_beat_grid(map.target_bpm, bpb, bu, first_db_out, map.out_duration_sec);
}

std::vector<DuckRegion> warp_duck_regions(
    const std::vector<DuckRegion>& regions,
    const TimeWarpMap&             map,
    bool                           forward_in_to_out) {
    std::vector<DuckRegion> out;
    out.reserve(regions.size());
    for (auto r : regions) {
        if (forward_in_to_out) {
            r.start_sec = map.in_to_out(r.start_sec);
            r.end_sec   = map.in_to_out(r.end_sec);
        } else {
            r.start_sec = map.out_to_in(r.start_sec);
            r.end_sec   = map.out_to_in(r.end_sec);
        }
        if (r.duration() >= 0.015) out.push_back(r);
    }
    return out;
}

StereoBuffer warp_stereo_buffer(
    const StereoBuffer&        src,
    const TimeWarpMap&         map,
    const std::atomic<bool>*   cancel_flag,
    std::function<void(float)> progress_cb) {
    if (src.empty() || map.empty()) return src;
    const size_t n = src.num_frames();
    const float* r_ptr = (src.right.size() == n) ? src.right.data() : src.left.data();
    auto res = warp_multichannel_internal({src.left.data(), r_ptr}, n, src.sample_rate, map, cancel_flag, std::move(progress_cb));
    if (res.size() != 2) return {};
    StereoBuffer out;
    out.sample_rate = src.sample_rate;
    out.left        = std::move(res[0]);
    out.right       = std::move(res[1]);
    return out;
}

std::array<StereoBuffer, kNumStems> warp_stems_phase_locked(
    const std::array<StereoBuffer, kNumStems>& stems,
    const TimeWarpMap&                         map,
    const std::atomic<bool>*                   cancel_flag,
    std::function<void(float)>                 progress_cb) {
    std::array<StereoBuffer, kNumStems> out;
    if (map.empty()) return stems;

    // Collect all non-empty stems with matching frame count
    std::vector<int> active_indices;
    size_t common_n = 0;
    int    common_sr = 44100;
    for (int i = 0; i < kNumStems; ++i) {
        if (!stems[static_cast<size_t>(i)].empty()) {
            if (common_n == 0) {
                common_n  = stems[static_cast<size_t>(i)].num_frames();
                common_sr = stems[static_cast<size_t>(i)].sample_rate;
            }
            active_indices.push_back(i);
        }
    }
    if (active_indices.empty() || common_n == 0) return out;

    // Pad or trim any slightly mismatched stem so all channels share `common_n`
    std::vector<std::vector<float>> owned_storage;
    std::vector<const float*> ch_ptrs;
    ch_ptrs.reserve(active_indices.size() * 2);

    for (int idx : active_indices) {
        const auto& sb = stems[static_cast<size_t>(idx)];
        if (sb.num_frames() == common_n && sb.right.size() == common_n) {
            ch_ptrs.push_back(sb.left.data());
            ch_ptrs.push_back(sb.right.data());
        } else {
            owned_storage.emplace_back(common_n, 0.0f);
            std::copy_n(sb.left.data(), std::min(common_n, sb.left.size()), owned_storage.back().data());
            ch_ptrs.push_back(owned_storage.back().data());

            owned_storage.emplace_back(common_n, 0.0f);
            const auto& rvec = sb.right.empty() ? sb.left : sb.right;
            std::copy_n(rvec.data(), std::min(common_n, rvec.size()), owned_storage.back().data());
            ch_ptrs.push_back(owned_storage.back().data());
        }
    }

    // Run ONE phase-locked SignalsmithStretch across all `2 * N_active` channels!
    auto warped = warp_multichannel_internal(ch_ptrs, common_n, common_sr, map, cancel_flag, std::move(progress_cb));
    if (warped.size() != active_indices.size() * 2) return {};

    for (size_t k = 0; k < active_indices.size(); ++k) {
        auto& dst       = out[static_cast<size_t>(active_indices[k])];
        dst.sample_rate = common_sr;
        dst.left        = std::move(warped[k * 2]);
        dst.right       = std::move(warped[k * 2 + 1]);
    }
    return out;
}

StereoBuffer pitch_time_process_stereo(
    const StereoBuffer& src,
    float               speed,
    float               transpose_semitones,
    bool                preserve_formants,
    float               formant_shift_semi,
    float               formant_base_hz,
    PitchTimeProfile    profile) {
    if (src.empty() || src.sample_rate <= 0) return src;
    speed = std::clamp(speed, 0.25f, 4.0f);

    // Drums are unpitched percussion: NEVER pitch-shift or formant-warp drums!
    const float eff_transpose = (profile == PitchTimeProfile::Drums) ? 0.0f : transpose_semitones;
    const bool  eff_preserve_formants = (profile == PitchTimeProfile::Vocal) && preserve_formants;
    const float eff_formant_shift     = (profile == PitchTimeProfile::Drums) ? 0.0f : formant_shift_semi;

    const bool identity_speed   = std::abs(speed - 1.0f) < 1e-4f;
    const bool identity_pitch   = std::abs(eff_transpose) < 1e-4f;
    const bool identity_formant = std::abs(eff_formant_shift) < 1e-4f;
    if (identity_speed && identity_pitch && identity_formant) {
        return src;
    }

    const size_t n_in  = src.num_frames();
    const size_t n_out = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(n_in) / static_cast<double>(speed))));
    const float  sr_f  = static_cast<float>(src.sample_rate);

    signalsmith::stretch::SignalsmithStretch<float> stretch(42);
    float tonality_limit_hz = 8000.0f;
    switch (profile) {
        case PitchTimeProfile::Drums:
            // Crisp transient-preserving short window (60ms / 15ms, 4x overlap)
            stretch.configure(2, std::max(256, static_cast<int>(std::lround(sr_f * 0.060f))),
                              std::max(64, static_cast<int>(std::lround(sr_f * 0.015f))), false);
            tonality_limit_hz = 0.0f;
            break;
        case PitchTimeProfile::Vocal:
            // Smooth vocal window (100ms / 20ms, 5x overlap)
            stretch.configure(2, std::max(512, static_cast<int>(std::lround(sr_f * 0.100f))),
                              std::max(128, static_cast<int>(std::lround(sr_f * 0.020f))), false);
            tonality_limit_hz = 7200.0f;
            break;
        case PitchTimeProfile::FullMix:
            // Balanced unseparated full-band window (120ms / 24ms, 5x overlap)
            stretch.configure(2, std::max(512, static_cast<int>(std::lround(sr_f * 0.120f))),
                              std::max(128, static_cast<int>(std::lround(sr_f * 0.024f))), false);
            tonality_limit_hz = 8000.0f;
            break;
        case PitchTimeProfile::Harmonic:
        default:
            // High-resolution low-end/chord window (140ms / 28ms, 5x overlap)
            stretch.configure(2, std::max(512, static_cast<int>(std::lround(sr_f * 0.140f))),
                              std::max(128, static_cast<int>(std::lround(sr_f * 0.028f))), false);
            tonality_limit_hz = 8000.0f;
            break;
    }

    if (!identity_pitch) {
        const float tonality_norm = (tonality_limit_hz > 0.0f) ? (tonality_limit_hz / sr_f) : 0.0f;
        stretch.setTransposeSemitones(eff_transpose, tonality_norm);
    }
    if (eff_preserve_formants || !identity_formant) {
        // On Vocals: natural 65% formant preservation (formants drift 35% with pitch) + steady 300 Hz envelope base.
        // Avoids both "Darth Vader" lowering and hollow/tin-can over-compensation on downward shifts.
        const float formant_semi = eff_preserve_formants
                                       ? (eff_formant_shift + eff_transpose * 0.35f)
                                       : eff_formant_shift;
        stretch.setFormantSemitones(formant_semi, eff_preserve_formants);
        const float base_hz = (formant_base_hz > 20.0f) ? formant_base_hz : 300.0f;
        stretch.setFormantBase(base_hz / sr_f);
    } else {
        stretch.setFormantSemitones(0.0f, false);
    }

    const int in_lat  = stretch.inputLatency();
    const int out_lat = stretch.outputLatency();

    const size_t padded_total = n_in + static_cast<size_t>(in_lat + 4096);
    const float* src_l_ptr    = src.left.data();
    const float* src_r_ptr    = (src.right.size() == n_in) ? src.right.data() : src.left.data();
    std::vector<float> tail_l, tail_r;
    std::vector<const float*> in_ptrs(2);

    auto bind_stereo_slice = [&](size_t start, int len) {
        if (start + static_cast<size_t>(len) <= n_in) {
            in_ptrs[0] = src_l_ptr + start;
            in_ptrs[1] = src_r_ptr + start;
        } else {
            const size_t ulen  = static_cast<size_t>(std::max(1, len));
            const size_t avail = (start < n_in) ? std::min(ulen, n_in - start) : 0;
            if (tail_l.size() < ulen) { tail_l.resize(ulen); tail_r.resize(ulen); }
            if (avail > 0) {
                std::memcpy(tail_l.data(), src_l_ptr + start, avail * sizeof(float));
                std::memcpy(tail_r.data(), src_r_ptr + start, avail * sizeof(float));
            }
            if (ulen > avail) {
                std::memset(tail_l.data() + avail, 0, (ulen - avail) * sizeof(float));
                std::memset(tail_r.data() + avail, 0, (ulen - avail) * sizeof(float));
            }
            in_ptrs[0] = tail_l.data();
            in_ptrs[1] = tail_r.data();
        }
    };

    if (in_lat > 0) {
        bind_stereo_slice(0, in_lat);
        stretch.seek(PlanarView{in_ptrs}, in_lat, static_cast<double>(speed));
    }

    StereoBuffer out;
    out.sample_rate = src.sample_rate;
    out.left.assign(n_out, 0.0f);
    out.right.assign(n_out, 0.0f);

    constexpr int kOutBlock = 1024;
    std::vector<float> tmp_l(kOutBlock, 0.0f);
    std::vector<float> tmp_r(kOutBlock, 0.0f);
    std::vector<float*> out_ptrs = {tmp_l.data(), tmp_r.data()};

    size_t in_cursor      = static_cast<size_t>(in_lat);
    size_t raw_out_cursor = 0;

    auto append_out = [&](int count) {
        const size_t ucount = static_cast<size_t>(count);
        const size_t g0     = raw_out_cursor;
        const size_t g1     = g0 + ucount;
        const size_t lat    = static_cast<size_t>(out_lat);
        if (g1 > lat) {
            const size_t src_off = (g0 < lat) ? (lat - g0) : 0;
            const size_t dst_off = (g0 < lat) ? 0 : (g0 - lat);
            if (dst_off < n_out) {
                const size_t copy_n = std::min(ucount - src_off, n_out - dst_off);
                std::memcpy(out.left.data() + dst_off,  tmp_l.data() + src_off, copy_n * sizeof(float));
                std::memcpy(out.right.data() + dst_off, tmp_r.data() + src_off, copy_n * sizeof(float));
            }
        }
        raw_out_cursor = g1;
    };

    size_t produced = 0;
    while (produced < n_out) {
        const int blk_out = static_cast<int>(std::min<size_t>(kOutBlock, n_out - produced));
        const double target_in = static_cast<double>(produced + static_cast<size_t>(blk_out)) * static_cast<double>(speed) + static_cast<double>(in_lat);
        const size_t desired_in_end = std::min(padded_total,
            static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(in_cursor), std::llround(target_in))));
        const int blk_in = static_cast<int>(desired_in_end - in_cursor);

        bind_stereo_slice(in_cursor, blk_in);
        MutablePlanarView ov{out_ptrs};
        stretch.process(PlanarView{in_ptrs}, blk_in, ov, blk_out);

        append_out(blk_out);
        in_cursor += static_cast<size_t>(blk_in);
        produced  += static_cast<size_t>(blk_out);
    }

    size_t rem_flush = (raw_out_cursor < n_out + static_cast<size_t>(out_lat))
                           ? (n_out + static_cast<size_t>(out_lat) - raw_out_cursor)
                           : 0;
    while (rem_flush > 0) {
        const int blk = static_cast<int>(std::min<size_t>(kOutBlock, rem_flush));
        MutablePlanarView ov{out_ptrs};
        stretch.flush(ov, blk);
        append_out(blk);
        rem_flush -= static_cast<size_t>(blk);
    }

    return out;
}

} // namespace stem
