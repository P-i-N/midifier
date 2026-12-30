#include "app/audio_engine.hpp"
#include "core/beat_grid.hpp"

#include "miniaudio/miniaudio.h"
#include "signalsmith-stretch/signalsmith-stretch.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stem {

struct AudioEngine::Impl {
    signalsmith::stretch::SignalsmithStretch<float> stretch{42};
};

namespace {

void ma_data_callback(ma_device* device, void* p_output, const void* /*p_input*/, ma_uint32 frame_count) {
    auto* engine = static_cast<AudioEngine*>(device->pUserData);
    auto* out    = static_cast<float*>(p_output);
    if (!engine) {
        std::memset(out, 0, static_cast<size_t>(frame_count) * 2 * sizeof(float));
        return;
    }
    engine->render_frames(out, frame_count);
}

constexpr double kTwoPi  = 6.28318530717958647692;
constexpr double kPi     = 3.14159265358979323846;
constexpr float  kHalfPi = 1.5707963267948966f;
constexpr size_t kPreallocRtFrames = 16384;

struct PrecompDuck {
    double start_sec = 0.0;
    double end_sec   = 0.0;
    double fade_s    = 0.0;
    float  target_g  = 0.0f;
};

} // namespace

AudioEngine::AudioEngine(int sample_rate)
    : sample_rate_(sample_rate > 0 ? sample_rate : 44100),
      impl_(std::make_unique<Impl>()),
      mix_buf_l_(kPreallocRtFrames, 0.0f),
      mix_buf_r_(kPreallocRtFrames, 0.0f),
      stretch_out_l_(kPreallocRtFrames, 0.0f),
      stretch_out_r_(kPreallocRtFrames, 0.0f) {
    impl_->stretch.presetDefault(2, static_cast<float>(sample_rate_), false);
    for (auto& m : stem_meter_) m.store(0.0f, std::memory_order_relaxed);
}

AudioEngine::~AudioEngine() {
    stop_device();
}

bool AudioEngine::start_device() {
    if (device_running_.load(std::memory_order_acquire)) return true;
    auto dev = std::make_unique<ma_device>();
    ma_device_config cfg   = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format    = ma_format_f32;
    cfg.playback.channels  = 2;
    cfg.sampleRate         = static_cast<ma_uint32>(sample_rate_);
    cfg.dataCallback       = ma_data_callback;
    cfg.pUserData          = this;

    if (ma_device_init(nullptr, &cfg, dev.get()) != MA_SUCCESS) {
        last_device_error_ = "No audio playback device available (running silent/headless).";
        return false;
    }
    if (ma_device_start(dev.get()) != MA_SUCCESS) {
        ma_device_uninit(dev.get());
        last_device_error_ = "Failed to start miniaudio playback device.";
        return false;
    }
    device_ = std::move(dev);
    device_running_.store(true, std::memory_order_release);
    last_device_error_.clear();
    return true;
}

void AudioEngine::stop_device() {
    if (device_) {
        ma_device_uninit(device_.get());
        device_.reset();
    }
    device_running_.store(false, std::memory_order_release);
}

void AudioEngine::garbage_collect_retired_on_ui_thread() {
    auto gc = [](auto& vec) {
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [](const auto& sp) { return !sp || sp.use_count() <= 1; }),
                  vec.end());
    };
    gc(retired_sources_);
    gc(retired_stems_);
    gc(retired_ducks_);
    gc(retired_clicks_);
}

void AudioEngine::load_session(const StemSession& session) {
    garbage_collect_retired_on_ui_thread();

    const auto& src_buf = session.active_trimmed_source();
    auto src_sp         = std::make_shared<StereoBuffer>(src_buf);
    auto chords_sp      = session.chords_synth_audio.empty()
                              ? std::shared_ptr<const StereoBuffer>{}
                              : std::make_shared<StereoBuffer>(session.chords_synth_audio);
    auto stems_sp       = std::make_shared<StemsAudioArray>(session.active_stems());

    auto ducks_sp = std::make_shared<DuckRegionsArray>(session.stem_duck_regions);
    if (session.tempo_warp.enabled && !session.warp_map.empty()) {
        for (int s = 0; s < kNumStems; ++s) {
            (*ducks_sp)[static_cast<size_t>(s)] = warp_duck_regions(
                session.stem_duck_regions[static_cast<size_t>(s)], session.warp_map, true);
        }
    }

    uint64_t total_f = static_cast<uint64_t>(src_buf.num_frames());
    for (const auto& sb : *stems_sp) {
        total_f = std::max<uint64_t>(total_f, static_cast<uint64_t>(sb.num_frames()));
    }

    auto make_click_marks = [&](const BeatGrid& bg) {
        auto marks = std::make_shared<ClickMarksVec>();
        marks->reserve(bg.beats_sec.size());
        size_t db_idx = 0;
        const auto& dbs = bg.downbeats_sec;
        for (double bt : bg.beats_sec) {
            while (db_idx < dbs.size() && dbs[db_idx] < bt - 0.045) ++db_idx;
            const bool is_db = (db_idx < dbs.size() && std::abs(dbs[db_idx] - bt) <= 0.045);
            marks->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
        }
        return marks;
    };

    const auto& bg = session.active_beat_grid();
    auto clicks_sp = make_click_marks(bg);

    beats_per_bar_.store(std::clamp(bg.beats_per_bar, 1, 16), std::memory_order_relaxed);
    local_bpm_.store(static_cast<float>(std::clamp(bg.median_bpm, 30.0, 300.0)), std::memory_order_relaxed);
    source_preview_mode_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_source_) retired_sources_.push_back(staged_source_);
        if (staged_chords_synth_) retired_sources_.push_back(staged_chords_synth_);
        if (staged_stems_)  retired_stems_.push_back(staged_stems_);
        if (staged_ducks_)  retired_ducks_.push_back(staged_ducks_);
        if (staged_clicks_) retired_clicks_.push_back(staged_clicks_);
        staged_source_       = std::move(src_sp);
        staged_chords_synth_ = std::move(chords_sp);
        staged_stems_        = std::move(stems_sp);
        staged_ducks_        = std::move(ducks_sp);
        staged_clicks_       = std::move(clicks_sp);
        staged_version_.fetch_add(1, std::memory_order_release);
    }

    total_frames_.store(total_f, std::memory_order_release);
    if (transport_frame_.load(std::memory_order_acquire) >= total_f) {
        transport_frame_.store(0, std::memory_order_release);
        seek_generation_.fetch_add(1, std::memory_order_release);
    }
    sync_track_mixers(session.track_mixer);
    sync_chords_mixer(session.chords_mixer);
    sync_master(session.master);
}

void AudioEngine::load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid) {
    garbage_collect_retired_on_ui_thread();
    auto src_sp    = std::make_shared<StereoBuffer>(source_audio);
    auto clicks_sp = std::make_shared<ClickMarksVec>();
    clicks_sp->reserve(beat_grid.beats_sec.size());
    {
        size_t db_idx = 0;
        const auto& dbs = beat_grid.downbeats_sec;
        for (double bt : beat_grid.beats_sec) {
            while (db_idx < dbs.size() && dbs[db_idx] < bt - 0.045) ++db_idx;
            const bool is_db = (db_idx < dbs.size() && std::abs(dbs[db_idx] - bt) <= 0.045);
            clicks_sp->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
        }
    }

    beats_per_bar_.store(std::clamp(beat_grid.beats_per_bar, 1, 16), std::memory_order_relaxed);
    local_bpm_.store(static_cast<float>(std::clamp(beat_grid.median_bpm, 30.0, 300.0)), std::memory_order_relaxed);
    source_preview_mode_.store(true, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_source_) retired_sources_.push_back(staged_source_);
        if (staged_clicks_) retired_clicks_.push_back(staged_clicks_);
        staged_source_ = std::move(src_sp);
        staged_clicks_ = std::move(clicks_sp);
        staged_version_.fetch_add(1, std::memory_order_release);
    }

    const uint64_t total_f = static_cast<uint64_t>(source_audio.num_frames());
    total_frames_.store(total_f, std::memory_order_release);
    if (transport_frame_.load(std::memory_order_acquire) >= total_f) {
        transport_frame_.store(0, std::memory_order_release);
        seek_generation_.fetch_add(1, std::memory_order_release);
    }
}

void AudioEngine::update_chords_synth_audio(const StereoBuffer& chords_buf) {
    garbage_collect_retired_on_ui_thread();
    auto sp = chords_buf.empty() ? std::shared_ptr<const StereoBuffer>{}
                                 : std::make_shared<StereoBuffer>(chords_buf);
    std::lock_guard<std::mutex> lk(handoff_mutex_);
    if (staged_chords_synth_) {
        retired_sources_.push_back(staged_chords_synth_);
    }
    staged_chords_synth_ = std::move(sp);
    staged_version_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::sync_chords_mixer(const ChordTrackMixerState& mx) {
    chords_mute_.store(mx.mute, std::memory_order_relaxed);
    chords_solo_.store(mx.solo, std::memory_order_relaxed);
    chords_gain_.store(std::clamp(mx.gain, 0.0f, 2.0f), std::memory_order_relaxed);
}

void AudioEngine::update_duck_regions(const std::array<std::vector<DuckRegion>, kNumStems>& regions) {
    garbage_collect_retired_on_ui_thread();
    auto ducks_sp = std::make_shared<DuckRegionsArray>(regions);
    std::lock_guard<std::mutex> lk(handoff_mutex_);
    if (staged_ducks_) retired_ducks_.push_back(staged_ducks_);
    staged_ducks_ = std::move(ducks_sp);
    staged_version_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::update_beat_grid(const BeatGrid& beat_grid) {
    garbage_collect_retired_on_ui_thread();
    auto clicks_sp = std::make_shared<ClickMarksVec>();
    clicks_sp->reserve(beat_grid.beats_sec.size());
    {
        size_t db_idx = 0;
        const auto& dbs = beat_grid.downbeats_sec;
        for (double bt : beat_grid.beats_sec) {
            while (db_idx < dbs.size() && dbs[db_idx] < bt - 0.045) ++db_idx;
            const bool is_db = (db_idx < dbs.size() && std::abs(dbs[db_idx] - bt) <= 0.045);
            clicks_sp->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
        }
    }
    beats_per_bar_.store(std::clamp(beat_grid.beats_per_bar, 1, 16), std::memory_order_relaxed);
    local_bpm_.store(static_cast<float>(std::clamp(beat_grid.median_bpm, 30.0, 300.0)), std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(handoff_mutex_);
    if (staged_clicks_) retired_clicks_.push_back(staged_clicks_);
    staged_clicks_ = std::move(clicks_sp);
    staged_version_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::sync_track_mixers(const std::array<StemMixerState, kNumStems>& mixers) {
    for (int i = 0; i < kNumStems; ++i) {
        const auto& src = mixers[static_cast<size_t>(i)];
        auto& dst       = mixers_[static_cast<size_t>(i)];
        dst.mute.store(src.mute, std::memory_order_relaxed);
        dst.solo.store(src.solo, std::memory_order_relaxed);
        dst.gain.store(std::clamp(src.gain, 0.0f, 2.5f), std::memory_order_relaxed);
        dst.pan.store(std::clamp(src.pan, -1.0f, 1.0f), std::memory_order_relaxed);
        dst.eq_enabled.store(src.eq.enabled, std::memory_order_relaxed);
        dst.eq_low_db.store(std::clamp(src.eq.low_db, -12.0f, 12.0f), std::memory_order_relaxed);
        dst.eq_mid_db.store(std::clamp(src.eq.mid_db, -12.0f, 12.0f), std::memory_order_relaxed);
        dst.eq_high_db.store(std::clamp(src.eq.high_db, -12.0f, 12.0f), std::memory_order_relaxed);
    }
}

void AudioEngine::sync_master(const MasterPlaybackState& master) {
    speed_.store(std::clamp(master.speed, 0.50f, 1.50f), std::memory_order_relaxed);
    transpose_semi_.store(std::clamp(master.transpose_semitones, -12.0f, 12.0f), std::memory_order_relaxed);
    fine_cents_.store(std::clamp(master.fine_cents, -50.0f, 50.0f), std::memory_order_relaxed);
    preserve_formants_.store(master.preserve_formants, std::memory_order_relaxed);
    ab_original_.store(master.ab_original_mix, std::memory_order_relaxed);
    count_in_bars_.store(std::clamp(master.count_in_bars, 0, 2), std::memory_order_relaxed);
    loop_trainer_enabled_.store(master.loop_trainer_enabled, std::memory_order_relaxed);
    loop_trainer_step_.store(std::clamp(master.loop_trainer_step, 0.01f, 0.25f), std::memory_order_relaxed);
    loop_trainer_repeats_.store(std::clamp(master.loop_trainer_repeats, 1, 16), std::memory_order_relaxed);
    master_gain_.store(std::clamp(master.master_gain, 0.0f, 2.0f), std::memory_order_relaxed);
    limiter_enabled_.store(master.limiter_enabled, std::memory_order_relaxed);
}

void AudioEngine::play() {
    const int ci_bars = count_in_bars_.load(std::memory_order_relaxed);
    if (ci_bars > 0 && !playing_.load(std::memory_order_acquire)) {
        const int bpb      = std::clamp(beats_per_bar_.load(std::memory_order_relaxed), 1, 16);
        const float bpm    = std::clamp(local_bpm_.load(std::memory_order_relaxed), 30.0f, 300.0f);
        const float spd    = std::clamp(speed_.load(std::memory_order_relaxed), 0.50f, 1.50f);
        const int beat_len = std::max(2048, static_cast<int>(std::llround((60.0 / (bpm * spd)) * sample_rate_)));
        count_in_req_beat_len_.store(beat_len, std::memory_order_relaxed);
        count_in_req_beats_.store(ci_bars * bpb, std::memory_order_relaxed);
        count_in_req_gen_.fetch_add(1, std::memory_order_release);
        count_in_display_beat_.store(1, std::memory_order_relaxed);
        count_in_active_.store(true, std::memory_order_release);
    } else {
        count_in_active_.store(false, std::memory_order_release);
    }
    playing_.store(true, std::memory_order_release);
}

void AudioEngine::pause() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
}

void AudioEngine::stop() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    transport_frame_.store(0, std::memory_order_release);
    seek_generation_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::toggle_play_pause() {
    if (playing_.load(std::memory_order_acquire)) pause();
    else play();
}

void AudioEngine::seek_seconds(double time_sec) {
    const uint64_t total = total_frames_.load(std::memory_order_acquire);
    const double clamped = std::max(0.0, time_sec);
    // Use ceil (with 1e-9 exact-frame guard) so seeking to an exact chord/section boundary
    // never rounds down by half a sample into the preceding chord or bar.
    uint64_t target = static_cast<uint64_t>(std::max(0.0, std::ceil(clamped * sample_rate_ - 1e-9)));
    if (total > 0 && target >= total) target = total - 1;
    transport_frame_.store(target, std::memory_order_release);
    seek_generation_.fetch_add(1, std::memory_order_release);
}

double AudioEngine::position_seconds() const {
    return static_cast<double>(transport_frame_.load(std::memory_order_acquire)) / static_cast<double>(sample_rate_);
}

double AudioEngine::duration_seconds() const {
    return static_cast<double>(total_frames_.load(std::memory_order_acquire)) / static_cast<double>(sample_rate_);
}

void AudioEngine::set_loop(bool enabled, double start_sec, double end_sec) {
    const uint64_t f0 = static_cast<uint64_t>(std::max<long long>(0LL, std::llround(start_sec * sample_rate_)));
    const uint64_t f1 = static_cast<uint64_t>(std::max<long long>(0LL, std::llround(end_sec * sample_rate_)));
    loop_start_frame_.store(f0, std::memory_order_relaxed);
    loop_end_frame_.store(std::max(f0 + 1, f1), std::memory_order_relaxed);
    loop_enabled_.store(enabled && f1 > f0 + 1024, std::memory_order_release);
}

void AudioEngine::mix_source_block_on_audio_thread(float* out_l, float* out_r, uint32_t count) {
    std::memset(out_l, 0, count * sizeof(float));
    std::memset(out_r, 0, count * sizeof(float));

    const uint64_t total_f = total_frames_.load(std::memory_order_acquire);
    if (total_f == 0 || count == 0) return;

    const bool src_mode  = source_preview_mode_.load(std::memory_order_acquire);
    const bool ab_orig   = ab_original_.load(std::memory_order_relaxed);
    const bool loop_on   = loop_enabled_.load(std::memory_order_acquire);
    const uint64_t l0    = loop_start_frame_.load(std::memory_order_relaxed);
    const uint64_t l1    = loop_end_frame_.load(std::memory_order_relaxed);
    const bool metro_on  = metronome_enabled_.load(std::memory_order_acquire);
    const float metro_v  = metronome_volume_.load(std::memory_order_relaxed);

    // Sync per-stem EQ filters if UI updated them
    bool any_solo = false;
    std::array<bool, kNumStems>  s_mute{};
    std::array<bool, kNumStems>  s_solo{};
    std::array<float, kNumStems> s_gain{};
    std::array<float, kNumStems> s_pan_l{};
    std::array<float, kNumStems> s_pan_r{};
    std::array<float, kNumStems> s_peak{};

    const bool  ch_mute = chords_mute_.load(std::memory_order_relaxed);
    const bool  ch_solo = chords_solo_.load(std::memory_order_relaxed);
    const float ch_gain = chords_gain_.load(std::memory_order_relaxed);
    float ch_peak       = 0.0f;

    if (!src_mode && !ab_orig) {
        for (int s = 0; s < kNumStems; ++s) {
            const auto& m = mixers_[static_cast<size_t>(s)];
            s_mute[static_cast<size_t>(s)] = m.mute.load(std::memory_order_relaxed);
            s_solo[static_cast<size_t>(s)] = m.solo.load(std::memory_order_relaxed);
            s_gain[static_cast<size_t>(s)] = m.gain.load(std::memory_order_relaxed);
            const float p = m.pan.load(std::memory_order_relaxed);
            s_pan_l[static_cast<size_t>(s)] = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
            s_pan_r[static_cast<size_t>(s)] = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
            if (s_solo[static_cast<size_t>(s)]) any_solo = true;

            StemEqState eq_st;
            eq_st.enabled = m.eq_enabled.load(std::memory_order_relaxed);
            eq_st.low_db  = m.eq_low_db.load(std::memory_order_relaxed);
            eq_st.mid_db  = m.eq_mid_db.load(std::memory_order_relaxed);
            eq_st.high_db = m.eq_high_db.load(std::memory_order_relaxed);
            auto& prev    = cached_eq_state_[static_cast<size_t>(s)];
            if (eq_st.enabled != prev.enabled || std::abs(eq_st.low_db - prev.low_db) > 0.02f ||
                std::abs(eq_st.mid_db - prev.mid_db) > 0.02f || std::abs(eq_st.high_db - prev.high_db) > 0.02f) {
                eq_filters_[static_cast<size_t>(s)].configure(static_cast<float>(sample_rate_), eq_st);
                prev = eq_st;
            }
        }
        if (ch_solo && active_chords_synth_ && !active_chords_synth_->empty()) {
            any_solo = true;
        }
    }

    const double inv_sr = 1.0 / static_cast<double>(sample_rate_);
    uint64_t pos        = transport_frame_.load(std::memory_order_acquire);

    auto seek_click_cursor = [&](uint64_t target_frame) {
        if (!active_clicks_ || active_clicks_->empty()) {
            click_cursor_ = 0;
            return;
        }
        const auto it = std::lower_bound(
            active_clicks_->begin(), active_clicks_->end(), target_frame,
            [](const ClickMark& cm, uint64_t f) { return cm.frame < f; });
        click_cursor_ = static_cast<size_t>(it - active_clicks_->begin());
    };

    auto trigger_click_osc = [&](double freq_hz, double dur_sec) {
        const double dphi = kTwoPi * freq_hz * inv_sr;
        click_len_ = std::max(1, static_cast<int>(sample_rate_ * dur_sec));
        click_rem_ = click_len_;
        click_cos_ = 1.0;
        click_sin_ = 0.0;
        click_dc_  = std::cos(dphi);
        click_ds_  = std::sin(dphi);
    };

    // Process in contiguous non-wrapping segments for cache-friendly stem-major SIMD mixing!
    uint32_t out_off = 0;
    while (out_off < count) {
        if (loop_on && l1 > l0 && pos >= l1) {
            pos = l0;
            seek_click_cursor(pos);
            if (loop_trainer_enabled_.load(std::memory_order_relaxed)) {
                ++loop_wrap_counter_;
                const int reps = std::max(1, loop_trainer_repeats_.load(std::memory_order_relaxed));
                if (loop_wrap_counter_ >= reps) {
                    loop_wrap_counter_ = 0;
                    const float cur  = speed_.load(std::memory_order_relaxed);
                    const float step = loop_trainer_step_.load(std::memory_order_relaxed);
                    if (cur < 0.999f) {
                        speed_.store(std::min(1.0f, cur + step), std::memory_order_relaxed);
                    }
                }
            }
        }
        if (pos >= total_f) {
            playing_.store(false, std::memory_order_release);
            break;
        }

        uint64_t seg_end = total_f;
        if (loop_on && l1 > l0 && pos < l1) {
            seg_end = std::min(seg_end, l1);
        }
        const uint32_t seg_len = static_cast<uint32_t>(std::min<uint64_t>(count - out_off, seg_end - pos));
        if (seg_len == 0) break;

        float* seg_l = out_l + out_off;
        float* seg_r = out_r + out_off;

        if (src_mode || ab_orig) {
            if (active_source_ && pos < active_source_->num_frames()) {
                const uint32_t avail = static_cast<uint32_t>(
                    std::min<uint64_t>(seg_len, active_source_->num_frames() - pos));
                const float* src_l = active_source_->left.data() + static_cast<size_t>(pos);
                const float* src_r = (pos + avail <= active_source_->right.size())
                                         ? (active_source_->right.data() + static_cast<size_t>(pos))
                                         : src_l;
                std::memcpy(seg_l, src_l, static_cast<size_t>(avail) * sizeof(float));
                std::memcpy(seg_r, src_r, static_cast<size_t>(avail) * sizeof(float));
            }
        } else if (active_stems_) {
            const double seg_t0 = static_cast<double>(pos) * inv_sr;
            const double seg_t1 = static_cast<double>(pos + seg_len) * inv_sr;

            for (int s = 0; s < kNumStems; ++s) {
                const size_t si = static_cast<size_t>(s);
                if (s_mute[si] || (any_solo && !s_solo[si])) continue;

                const StereoBuffer* sb = &(*active_stems_)[si];
                if (pos >= sb->num_frames()) continue;
                const uint32_t avail = static_cast<uint32_t>(
                    std::min<uint64_t>(seg_len, sb->num_frames() - pos));
                const float* in_l = sb->left.data() + static_cast<size_t>(pos);
                const float* in_r = (pos + avail <= sb->right.size())
                                        ? (sb->right.data() + static_cast<size_t>(pos))
                                        : in_l;

                const float gl      = s_gain[si] * s_pan_l[si];
                const float gr      = s_gain[si] * s_pan_r[si];
                const bool  has_eq  = eq_filters_[si].active;

                // Gather only duck regions overlapping [seg_t0, seg_t1] with precomputed linear gain!
                std::array<PrecompDuck, 16> ov_ducks{};
                size_t n_ov_ducks = 0;
                if (active_ducks_ && !(*active_ducks_)[si].empty()) {
                    for (const auto& dr : (*active_ducks_)[si]) {
                        if (dr.start_sec > seg_t1) break;
                        if (dr.end_sec < seg_t0) continue;
                        const double dur = dr.end_sec - dr.start_sec;
                        if (dur <= 1e-6) continue;
                        if (n_ov_ducks < ov_ducks.size()) {
                            ov_ducks[n_ov_ducks++] = {
                                dr.start_sec,
                                dr.end_sec,
                                std::min(static_cast<double>(dr.fade_ms) * 0.001, 0.5 * dur),
                                dr.linear_gain()};
                        }
                    }
                }

                float pk = s_peak[si];
                if (n_ov_ducks == 0 && !has_eq) {
                    // Tight branchless SIMD-friendly fast path (common case!)
                    for (uint32_t i = 0; i < avail; ++i) {
                        const float sl = in_l[i] * gl;
                        const float sr = in_r[i] * gr;
                        seg_l[i] += sl;
                        seg_r[i] += sr;
                        const float a = std::max(std::abs(sl), std::abs(sr));
                        if (a > pk) pk = a;
                    }
                } else {
                    auto& eq = eq_filters_[si];
                    for (uint32_t i = 0; i < avail; ++i) {
                        float sl = in_l[i];
                        float sr = in_r[i];
                        if (n_ov_ducks > 0) {
                            const double t_sec = seg_t0 + static_cast<double>(i) * inv_sr;
                            float dg = 1.0f;
                            for (size_t d = 0; d < n_ov_ducks; ++d) {
                                const auto& dr = ov_ducks[d];
                                if (t_sec < dr.start_sec) break;
                                if (t_sec > dr.end_sec) continue;
                                float lg = dr.target_g;
                                if (dr.fade_s > 1e-6) {
                                    if (t_sec - dr.start_sec < dr.fade_s) {
                                        const double u = (t_sec - dr.start_sec) / dr.fade_s;
                                        const float  w = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
                                        lg             = 1.0f + w * (dr.target_g - 1.0f);
                                    } else if (dr.end_sec - t_sec < dr.fade_s) {
                                        const double u = (dr.end_sec - t_sec) / dr.fade_s;
                                        const float  w = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
                                        lg             = 1.0f + w * (dr.target_g - 1.0f);
                                    }
                                }
                                if (lg < dg) dg = lg;
                            }
                            sl *= dg;
                            sr *= dg;
                        }
                        if (has_eq) {
                            eq.process_sample(sl, sr);
                        }
                        sl *= gl;
                        sr *= gr;
                        seg_l[i] += sl;
                        seg_r[i] += sr;
                        const float a = std::max(std::abs(sl), std::abs(sr));
                        if (a > pk) pk = a;
                    }
                }
                s_peak[si] = pk;
            }

            // Synthesized Chords audio track (muted by default; respects Mute, Solo & Gain!)
            if (active_chords_synth_ && !ch_mute && (!any_solo || ch_solo) && pos < active_chords_synth_->num_frames()) {
                const uint32_t avail = static_cast<uint32_t>(
                    std::min<uint64_t>(seg_len, active_chords_synth_->num_frames() - pos));
                const float* in_l = active_chords_synth_->left.data() + static_cast<size_t>(pos);
                const float* in_r = (pos + avail <= active_chords_synth_->right.size())
                                        ? (active_chords_synth_->right.data() + static_cast<size_t>(pos))
                                        : in_l;
                for (uint32_t i = 0; i < avail; ++i) {
                    const float cl = in_l[i] * ch_gain;
                    const float cr = in_r[i] * ch_gain;
                    seg_l[i] += cl;
                    seg_r[i] += cr;
                    const float a = std::max(std::abs(cl), std::abs(cr));
                    if (a > ch_peak) ch_peak = a;
                }
            }
        }

        // Metronome click synthesizer (phasor oscillator — zero std::sin per sample!)
        if (metro_on && active_clicks_) {
            const auto& clicks = *active_clicks_;
            while (click_cursor_ < clicks.size() && clicks[click_cursor_].frame < pos) {
                ++click_cursor_;
            }
            for (uint32_t i = 0; i < seg_len; ++i) {
                const uint64_t f = pos + i;
                if (click_cursor_ < clicks.size() && clicks[click_cursor_].frame == f) {
                    const bool db = clicks[click_cursor_].is_downbeat;
                    trigger_click_osc(db ? 1320.0 : 880.0, db ? 0.032 : 0.022);
                    ++click_cursor_;
                }
                if (click_rem_ > 0) {
                    const double env    = static_cast<double>(click_rem_) / static_cast<double>(click_len_);
                    const float click_s = static_cast<float>(click_sin_ * env * env * 0.42 * metro_v);
                    const double nc     = click_cos_ * click_dc_ - click_sin_ * click_ds_;
                    const double ns     = click_sin_ * click_dc_ + click_cos_ * click_ds_;
                    click_cos_ = nc;
                    click_sin_ = ns;
                    --click_rem_;
                    seg_l[i] += click_s;
                    seg_r[i] += click_s;
                }
            }
        }

        pos     += seg_len;
        out_off += seg_len;
    }

    transport_frame_.store(pos, std::memory_order_release);

    // Smoothly decay/update per-stem live meters
    for (int s = 0; s < kNumStems; ++s) {
        const size_t si = static_cast<size_t>(s);
        const float prev = stem_meter_[si].load(std::memory_order_relaxed);
        const float next = std::max(s_peak[si], prev * 0.82f);
        stem_meter_[si].store(next, std::memory_order_relaxed);
    }
    const float prev_ch = chords_meter_.load(std::memory_order_relaxed);
    chords_meter_.store(std::max(ch_peak, prev_ch * 0.82f), std::memory_order_relaxed);
}

void AudioEngine::render_frames(float* out_interleaved_lr, uint32_t frame_count) {
    if (frame_count == 0) return;

    // Non-blocking snapshot adoption from UI thread
    const uint64_t sv = staged_version_.load(std::memory_order_acquire);
    if (sv != active_version_) {
        if (handoff_mutex_.try_lock()) {
            active_source_       = staged_source_;
            active_chords_synth_ = staged_chords_synth_;
            active_stems_        = staged_stems_;
            active_ducks_        = staged_ducks_;
            active_clicks_       = staged_clicks_;
            active_version_      = sv;
            handoff_mutex_.unlock();
            // Reset EQ states on buffer swap
            for (auto& eq : eq_filters_) eq.reset();
        }
    }

    // Handle seek reset
    const uint64_t sg = seek_generation_.load(std::memory_order_acquire);
    if (sg != active_seek_gen_) {
        active_seek_gen_  = sg;
        const uint64_t pf = transport_frame_.load(std::memory_order_acquire);
        click_cursor_ = 0;
        if (active_clicks_ && !active_clicks_->empty()) {
            const auto it = std::lower_bound(
                active_clicks_->begin(), active_clicks_->end(), pf,
                [](const ClickMark& cm, uint64_t f) { return cm.frame < f; });
            click_cursor_ = static_cast<size_t>(it - active_clicks_->begin());
        }
        click_rem_        = 0;
        stretch_in_accum_ = 0.0;
        impl_->stretch.reset();
        for (auto& eq : eq_filters_) eq.reset();
    }

    if (!playing_.load(std::memory_order_acquire)) {
        std::memset(out_interleaved_lr, 0, static_cast<size_t>(frame_count) * 2 * sizeof(float));
        // Decay meters smoothly while paused (snap tiny tails to 0 so idle GPU sleep engages cleanly!)
        auto decay_zero = [](std::atomic<float>& a) {
            const float v = a.load(std::memory_order_relaxed) * 0.75f;
            a.store(v < 1e-4f ? 0.0f : v, std::memory_order_relaxed);
        };
        for (auto& m : stem_meter_) decay_zero(m);
        decay_zero(chords_meter_);
        decay_zero(master_meter_l_);
        decay_zero(master_meter_r_);
        return;
    }

    // Metronome Count-In pre-roll before releasing transport
    if (count_in_active_.load(std::memory_order_acquire)) {
        const uint64_t req_gen = count_in_req_gen_.load(std::memory_order_acquire);
        if (req_gen != active_count_in_gen_) {
            active_count_in_gen_  = req_gen;
            count_in_beat_len_    = count_in_req_beat_len_.load(std::memory_order_relaxed);
            count_in_beats_rem_   = count_in_req_beats_.load(std::memory_order_relaxed);
            count_in_samples_rem_ = 0;
            count_in_beat_idx_    = 0;
        }
        const float metro_v = std::max(0.5f, metronome_volume_.load(std::memory_order_relaxed));
        const int   bpb     = std::clamp(beats_per_bar_.load(std::memory_order_relaxed), 1, 16);
        const double inv_sr = 1.0 / static_cast<double>(sample_rate_);

        for (uint32_t i = 0; i < frame_count; ++i) {
            if (count_in_samples_rem_ <= 0) {
                if (count_in_beats_rem_ <= 0) {
                    count_in_active_.store(false, std::memory_order_release);
                    count_in_display_beat_.store(0, std::memory_order_relaxed);
                    render_frames(out_interleaved_lr + i * 2, frame_count - i);
                    return;
                }
                const bool is_db  = (count_in_beat_idx_ % bpb) == 0;
                const double freq = is_db ? 1568.0 : 1046.5;
                const double dphi = kTwoPi * freq * inv_sr;
                click_len_        = std::max(1, static_cast<int>(sample_rate_ * 0.035));
                click_rem_        = click_len_;
                click_cos_        = 1.0;
                click_sin_        = 0.0;
                click_dc_         = std::cos(dphi);
                click_ds_         = std::sin(dphi);
                count_in_samples_rem_ = count_in_beat_len_;
                count_in_display_beat_.store((count_in_beat_idx_ % bpb) + 1, std::memory_order_relaxed);
                ++count_in_beat_idx_;
                --count_in_beats_rem_;
            }
            float s = 0.0f;
            if (click_rem_ > 0) {
                const double env = static_cast<double>(click_rem_) / static_cast<double>(click_len_);
                s = static_cast<float>(click_sin_ * env * env * 0.45 * metro_v);
                const double nc = click_cos_ * click_dc_ - click_sin_ * click_ds_;
                const double ns = click_sin_ * click_dc_ + click_cos_ * click_ds_;
                click_cos_ = nc;
                click_sin_ = ns;
                --click_rem_;
            }
            --count_in_samples_rem_;
            out_interleaved_lr[i * 2 + 0] = s;
            out_interleaved_lr[i * 2 + 1] = s;
        }
        return;
    }

    const float spd       = std::clamp(speed_.load(std::memory_order_relaxed), 0.50f, 1.50f);
    const float total_st  = transpose_semi_.load(std::memory_order_relaxed) + fine_cents_.load(std::memory_order_relaxed) * 0.01f;
    const bool  formants  = preserve_formants_.load(std::memory_order_relaxed);
    const bool  need_dsp  = (std::abs(spd - 1.0f) > 1e-3f) || (std::abs(total_st) > 1e-3f);

    if (stretch_out_l_.size() < frame_count) {
        stretch_out_l_.resize(frame_count);
        stretch_out_r_.resize(frame_count);
    }

    if (!need_dsp) {
        if (stretch_was_active_) {
            impl_->stretch.reset();
            stretch_in_accum_   = 0.0;
            stretch_was_active_ = false;
        }
        mix_source_block_on_audio_thread(stretch_out_l_.data(), stretch_out_r_.data(), frame_count);
    } else {
        if (!stretch_was_active_) {
            impl_->stretch.reset();
            stretch_in_accum_   = 0.0;
            stretch_was_active_ = true;
            last_transpose_st_  = total_st + 99.0f; // Force update
        }
        if (std::abs(total_st - last_transpose_st_) > 1e-3f || formants != last_formant_flag_) {
            impl_->stretch.setTransposeSemitones(total_st);
            impl_->stretch.setFormantSemitones(0.0f, formants);
            last_transpose_st_ = total_st;
            last_formant_flag_ = formants;
        }

        stretch_in_accum_ += static_cast<double>(frame_count) * static_cast<double>(spd);
        const uint32_t in_frames = static_cast<uint32_t>(std::max(0.0, std::floor(stretch_in_accum_)));
        stretch_in_accum_ -= static_cast<double>(in_frames);

        if (mix_buf_l_.size() < std::max<uint32_t>(1, in_frames)) {
            mix_buf_l_.resize(std::max<uint32_t>(256, in_frames));
            mix_buf_r_.resize(std::max<uint32_t>(256, in_frames));
        }
        if (in_frames > 0) {
            mix_source_block_on_audio_thread(mix_buf_l_.data(), mix_buf_r_.data(), in_frames);
        }

        float* in_ptrs[2]  = {mix_buf_l_.data(), mix_buf_r_.data()};
        float* out_ptrs[2] = {stretch_out_l_.data(), stretch_out_r_.data()};
        impl_->stretch.process(in_ptrs, static_cast<int>(in_frames), out_ptrs, static_cast<int>(frame_count));
    }

    const float mg      = std::clamp(master_gain_.load(std::memory_order_relaxed), 0.0f, 2.0f);
    const bool  lim_on  = limiter_enabled_.load(std::memory_order_relaxed);
    float pk_l = 0.0f, pk_r = 0.0f;

    for (uint32_t i = 0; i < frame_count; ++i) {
        float l = stretch_out_l_[i] * mg;
        float r = stretch_out_r_[i] * mg;
        if (lim_on) {
            l = soft_limit_sample(l);
            r = soft_limit_sample(r);
        } else {
            l = std::clamp(l, -1.0f, 1.0f);
            r = std::clamp(r, -1.0f, 1.0f);
        }
        out_interleaved_lr[i * 2 + 0] = l;
        out_interleaved_lr[i * 2 + 1] = r;
        pk_l = std::max(pk_l, std::abs(l));
        pk_r = std::max(pk_r, std::abs(r));
    }

    master_meter_l_.store(std::max(pk_l, master_meter_l_.load(std::memory_order_relaxed) * 0.80f), std::memory_order_relaxed);
    master_meter_r_.store(std::max(pk_r, master_meter_r_.load(std::memory_order_relaxed) * 0.80f), std::memory_order_relaxed);
}

} // namespace stem
