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

    // Build padded planar input buffers:
    //   [0 .. n_in - 1] = original audio
    //   [n_in .. n_in + in_lat + 2048] = silence tail so latency flush never reads out-of-bounds
    const size_t pad_tail = static_cast<size_t>(in_lat + 4096);
    std::vector<std::vector<float>> padded_in(static_cast<size_t>(n_ch), std::vector<float>(n_in + pad_tail, 0.0f));
    for (int c = 0; c < n_ch; ++c) {
        std::copy_n(in_channels[static_cast<size_t>(c)], n_in, padded_in[static_cast<size_t>(c)].data());
    }

    // Initial playback rate at t=0
    const double init_in_dt  = map.out_to_in(0.1) - map.out_to_in(0.0);
    const double init_rate   = std::clamp(init_in_dt / 0.1, 0.25, 4.0);

    // Per SignalsmithStretch docs: feed the first `in_lat` samples via seek() so processing time starts at sample 0.
    {
        std::vector<const float*> seek_ptrs(static_cast<size_t>(n_ch));
        for (int c = 0; c < n_ch; ++c) seek_ptrs[static_cast<size_t>(c)] = padded_in[static_cast<size_t>(c)].data();
        stretch.seek(PlanarView{seek_ptrs}, in_lat, init_rate);
    }

    // Total output samples we need to pull = out_lat (pre-roll to discard) + n_out
    // We feed remaining input from `in_cursor = in_lat` upward in chunks of `kOutBlock` output frames.
    constexpr int kOutBlock = 512;
    std::vector<std::vector<float>> tmp_out(static_cast<size_t>(n_ch), std::vector<float>(kOutBlock, 0.0f));
    std::vector<float*> tmp_out_ptrs(static_cast<size_t>(n_ch));
    std::vector<const float*> blk_in_ptrs(static_cast<size_t>(n_ch));
    for (int c = 0; c < n_ch; ++c) tmp_out_ptrs[static_cast<size_t>(c)] = tmp_out[static_cast<size_t>(c)].data();

    size_t in_cursor      = static_cast<size_t>(in_lat);
    size_t raw_out_cursor = 0;
    const size_t total_process_out = n_out;
    const double inv_sr   = 1.0 / static_cast<double>(sample_rate);

    auto append_output = [&](int count) {
        for (int i = 0; i < count; ++i) {
            const size_t global_idx = raw_out_cursor + static_cast<size_t>(i);
            if (global_idx >= static_cast<size_t>(out_lat)) {
                const size_t dst_idx = global_idx - static_cast<size_t>(out_lat);
                if (dst_idx < n_out) {
                    for (int c = 0; c < n_ch; ++c) {
                        out_channels[static_cast<size_t>(c)][dst_idx] = tmp_out[static_cast<size_t>(c)][static_cast<size_t>(i)];
                    }
                }
            }
        }
        raw_out_cursor += static_cast<size_t>(count);
    };

    // Stream through target timeline [0, n_out), feeding the exact warped input span for each 512-sample output block.
    size_t out_produced = 0;
    while (out_produced < total_process_out) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return {};
        }
        const int blk_out = static_cast<int>(std::min<size_t>(kOutBlock, total_process_out - out_produced));
        const double next_out_sec = static_cast<double>(out_produced + static_cast<size_t>(blk_out)) * inv_sr;
        const double target_in_sample = map.out_to_in(next_out_sec) * static_cast<double>(sample_rate) + static_cast<double>(in_lat);

        const size_t desired_in_end = std::min(padded_in[0].size(),
            static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(in_cursor), std::llround(target_in_sample))));
        const int blk_in = static_cast<int>(desired_in_end - in_cursor);

        for (int c = 0; c < n_ch; ++c) {
            blk_in_ptrs[static_cast<size_t>(c)] = padded_in[static_cast<size_t>(c)].data() + in_cursor;
        }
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
    float               formant_base_hz) {
    if (src.empty() || src.sample_rate <= 0) return src;
    speed = std::clamp(speed, 0.25f, 4.0f);
    const bool identity_speed   = std::abs(speed - 1.0f) < 1e-4f;
    const bool identity_pitch   = std::abs(transpose_semitones) < 1e-4f;
    const bool identity_formant = std::abs(formant_shift_semi) < 1e-4f;
    if (identity_speed && identity_pitch && identity_formant) {
        return src;
    }

    const size_t n_in  = src.num_frames();
    const size_t n_out = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(n_in) / static_cast<double>(speed))));

    signalsmith::stretch::SignalsmithStretch<float> stretch(42);
    stretch.presetDefault(2, static_cast<float>(src.sample_rate), false);
    if (!identity_pitch) {
        stretch.setTransposeSemitones(transpose_semitones);
    }
    if (preserve_formants || !identity_formant) {
        stretch.setFormantSemitones(formant_shift_semi, preserve_formants);
        if (formant_base_hz > 20.0f) {
            stretch.setFormantBase(formant_base_hz / static_cast<float>(src.sample_rate));
        }
    }

    const int in_lat  = stretch.inputLatency();
    const int out_lat = stretch.outputLatency();

    const size_t pad_tail = static_cast<size_t>(in_lat + 4096);
    std::vector<float> pad_l(n_in + pad_tail, 0.0f);
    std::vector<float> pad_r(n_in + pad_tail, 0.0f);
    std::copy_n(src.left.data(), n_in, pad_l.data());
    if (src.right.size() == n_in) std::copy_n(src.right.data(), n_in, pad_r.data());
    else std::copy_n(src.left.data(), n_in, pad_r.data());

    {
        std::vector<const float*> sp = {pad_l.data(), pad_r.data()};
        stretch.seek(PlanarView{sp}, in_lat, static_cast<double>(speed));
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
        for (int i = 0; i < count; ++i) {
            const size_t gi = raw_out_cursor + static_cast<size_t>(i);
            if (gi >= static_cast<size_t>(out_lat)) {
                const size_t di = gi - static_cast<size_t>(out_lat);
                if (di < n_out) {
                    out.left[di]  = tmp_l[static_cast<size_t>(i)];
                    out.right[di] = tmp_r[static_cast<size_t>(i)];
                }
            }
        }
        raw_out_cursor += static_cast<size_t>(count);
    };

    size_t produced = 0;
    while (produced < n_out) {
        const int blk_out = static_cast<int>(std::min<size_t>(kOutBlock, n_out - produced));
        const double target_in = static_cast<double>(produced + static_cast<size_t>(blk_out)) * static_cast<double>(speed) + static_cast<double>(in_lat);
        const size_t desired_in_end = std::min(pad_l.size(),
            static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(in_cursor), std::llround(target_in))));
        const int blk_in = static_cast<int>(desired_in_end - in_cursor);

        std::vector<const float*> in_ptrs = {pad_l.data() + in_cursor, pad_r.data() + in_cursor};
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
