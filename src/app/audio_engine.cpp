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
constexpr float  kHalfPi = 1.5707963267948966f;

} // namespace

AudioEngine::AudioEngine(int sample_rate)
    : sample_rate_(sample_rate > 0 ? sample_rate : 44100),
      impl_(std::make_unique<Impl>()) {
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
    auto stems_sp       = std::make_shared<StemsAudioArray>(session.active_stems());
    auto pitch_sp       = std::make_shared<StemsAudioArray>(session.pitch_edited_stems);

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

    const auto& bg = session.active_beat_grid();
    auto clicks_sp = std::make_shared<ClickMarksVec>();
    clicks_sp->reserve(bg.beats_sec.size());
    for (double bt : bg.beats_sec) {
        bool is_db = false;
        for (double dbt : bg.downbeats_sec) {
            if (std::abs(dbt - bt) <= 0.045) {
                is_db = true;
                break;
            }
        }
        clicks_sp->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
    }

    beats_per_bar_.store(std::clamp(bg.beats_per_bar, 1, 16), std::memory_order_relaxed);
    local_bpm_.store(static_cast<float>(std::clamp(bg.median_bpm, 30.0, 300.0)), std::memory_order_relaxed);
    source_preview_mode_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_source_)      retired_sources_.push_back(staged_source_);
        if (staged_stems_)       retired_stems_.push_back(staged_stems_);
        if (staged_pitch_stems_) retired_stems_.push_back(staged_pitch_stems_);
        if (staged_ducks_)       retired_ducks_.push_back(staged_ducks_);
        if (staged_clicks_)      retired_clicks_.push_back(staged_clicks_);
        staged_source_      = std::move(src_sp);
        staged_stems_       = std::move(stems_sp);
        staged_pitch_stems_ = std::move(pitch_sp);
        staged_ducks_       = std::move(ducks_sp);
        staged_clicks_      = std::move(clicks_sp);
        staged_version_.fetch_add(1, std::memory_order_release);
    }

    total_frames_.store(total_f, std::memory_order_release);
    if (transport_frame_.load(std::memory_order_acquire) >= total_f) {
        transport_frame_.store(0, std::memory_order_release);
        seek_generation_.fetch_add(1, std::memory_order_release);
    }
    sync_track_mixers(session.track_mixer);
    sync_master(session.master);
}

void AudioEngine::load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid) {
    garbage_collect_retired_on_ui_thread();
    auto src_sp    = std::make_shared<StereoBuffer>(source_audio);
    auto clicks_sp = std::make_shared<ClickMarksVec>();
    clicks_sp->reserve(beat_grid.beats_sec.size());
    for (double bt : beat_grid.beats_sec) {
        bool is_db = false;
        for (double dbt : beat_grid.downbeats_sec) {
            if (std::abs(dbt - bt) <= 0.045) {
                is_db = true;
                break;
            }
        }
        clicks_sp->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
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

void AudioEngine::update_pitch_edited_stems(const std::array<StereoBuffer, kNumStems>& edited) {
    garbage_collect_retired_on_ui_thread();
    auto pitch_sp = std::make_shared<StemsAudioArray>(edited);
    std::lock_guard<std::mutex> lk(handoff_mutex_);
    if (staged_pitch_stems_) retired_stems_.push_back(staged_pitch_stems_);
    staged_pitch_stems_ = std::move(pitch_sp);
    staged_version_.fetch_add(1, std::memory_order_release);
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
    for (double bt : beat_grid.beats_sec) {
        bool is_db = false;
        for (double dbt : beat_grid.downbeats_sec) {
            if (std::abs(dbt - bt) <= 0.045) {
                is_db = true;
                break;
            }
        }
        clicks_sp->push_back({static_cast<uint64_t>(std::max<long long>(0LL, std::llround(bt * sample_rate_))), is_db});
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
        const int bpb    = std::clamp(beats_per_bar_.load(std::memory_order_relaxed), 1, 16);
        const float bpm  = std::clamp(local_bpm_.load(std::memory_order_relaxed), 30.0f, 300.0f);
        const float spd  = std::clamp(speed_.load(std::memory_order_relaxed), 0.50f, 1.50f);
        count_in_beat_len_    = std::max(2048, static_cast<int>(std::llround((60.0 / (bpm * spd)) * sample_rate_)));
        count_in_beats_rem_   = ci_bars * bpb;
        count_in_samples_rem_ = 0;
        count_in_beat_idx_    = 0;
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
    uint64_t target = static_cast<uint64_t>(std::llround(clamped * sample_rate_));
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
    }

    const double inv_sr = 1.0 / static_cast<double>(sample_rate_);
    uint64_t pos = transport_frame_.load(std::memory_order_acquire);

    for (uint32_t i = 0; i < count; ++i) {
        if (loop_on && l1 > l0 && pos >= l1) {
            pos = l0;
            // Re-sync metronome click cursor on loop wrap
            if (active_clicks_) {
                click_cursor_ = 0;
                while (click_cursor_ < active_clicks_->size() && (*active_clicks_)[click_cursor_].frame < pos) {
                    ++click_cursor_;
                }
            }
            // Loop Speed Trainer auto-increment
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

        float acc_l = 0.0f;
        float acc_r = 0.0f;

        if ((src_mode || ab_orig) && active_source_ && pos < active_source_->num_frames()) {
            acc_l = active_source_->left[static_cast<size_t>(pos)];
            acc_r = (pos < active_source_->right.size()) ? active_source_->right[static_cast<size_t>(pos)] : acc_l;
        } else if (active_stems_) {
            const double t_sec = static_cast<double>(pos) * inv_sr;
            for (int s = 0; s < kNumStems; ++s) {
                const size_t si = static_cast<size_t>(s);
                if (s_mute[si] || (any_solo && !s_solo[si])) continue;

                const StereoBuffer* sb = &(*active_stems_)[si];
                if (active_pitch_stems_ && !(*active_pitch_stems_)[si].empty()) {
                    sb = &(*active_pitch_stems_)[si];
                }
                if (pos >= sb->num_frames()) continue;

                float sl = sb->left[static_cast<size_t>(pos)];
                float sr = (pos < sb->right.size()) ? sb->right[static_cast<size_t>(pos)] : sl;

                if (active_ducks_ && !(*active_ducks_)[si].empty()) {
                    const float dg = evaluate_duck_gain_at((*active_ducks_)[si], t_sec);
                    sl *= dg;
                    sr *= dg;
                }
                if (eq_filters_[si].active) {
                    eq_filters_[si].process_sample(sl, sr);
                }
                sl *= s_gain[si] * s_pan_l[si];
                sr *= s_gain[si] * s_pan_r[si];
                acc_l += sl;
                acc_r += sr;

                const float pk = std::max(std::abs(sl), std::abs(sr));
                if (pk > s_peak[si]) s_peak[si] = pk;
            }
        }

        // Metronome click synthesizer
        if (metro_on && active_clicks_) {
            while (click_cursor_ < active_clicks_->size() && (*active_clicks_)[click_cursor_].frame < pos) {
                ++click_cursor_;
            }
            if (click_cursor_ < active_clicks_->size() && (*active_clicks_)[click_cursor_].frame == pos) {
                const bool db = (*active_clicks_)[click_cursor_].is_downbeat;
                click_freq_   = db ? 1320.0 : 880.0;
                click_len_    = std::max(1, static_cast<int>(sample_rate_ * (db ? 0.032 : 0.022)));
                click_rem_    = click_len_;
                click_phase_  = 0.0;
                ++click_cursor_;
            }
            if (click_rem_ > 0) {
                const double env = static_cast<double>(click_rem_) / static_cast<double>(click_len_);
                const float click_s = static_cast<float>(std::sin(click_phase_) * env * env * 0.42 * metro_v);
                click_phase_ += kTwoPi * click_freq_ * inv_sr;
                --click_rem_;
                acc_l += click_s;
                acc_r += click_s;
            }
        }

        out_l[i] = acc_l;
        out_r[i] = acc_r;
        ++pos;
    }

    transport_frame_.store(pos, std::memory_order_release);

    // Smoothly decay/update per-stem live meters
    for (int s = 0; s < kNumStems; ++s) {
        const size_t si = static_cast<size_t>(s);
        const float prev = stem_meter_[si].load(std::memory_order_relaxed);
        const float next = std::max(s_peak[si], prev * 0.82f);
        stem_meter_[si].store(next, std::memory_order_relaxed);
    }
}

void AudioEngine::render_frames(float* out_interleaved_lr, uint32_t frame_count) {
    std::memset(out_interleaved_lr, 0, static_cast<size_t>(frame_count) * 2 * sizeof(float));
    if (frame_count == 0) return;

    // Non-blocking snapshot adoption from UI thread
    const uint64_t sv = staged_version_.load(std::memory_order_acquire);
    if (sv != active_version_) {
        if (handoff_mutex_.try_lock()) {
            active_source_      = staged_source_;
            active_stems_       = staged_stems_;
            active_pitch_stems_ = staged_pitch_stems_;
            active_ducks_       = staged_ducks_;
            active_clicks_      = staged_clicks_;
            active_version_     = sv;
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
        if (active_clicks_) {
            while (click_cursor_ < active_clicks_->size() && (*active_clicks_)[click_cursor_].frame < pf) {
                ++click_cursor_;
            }
        }
        click_rem_        = 0;
        stretch_in_accum_ = 0.0;
        impl_->stretch.reset();
        for (auto& eq : eq_filters_) eq.reset();
    }

    if (!playing_.load(std::memory_order_acquire)) {
        // Decay meters smoothly while paused
        for (auto& m : stem_meter_) m.store(m.load(std::memory_order_relaxed) * 0.75f, std::memory_order_relaxed);
        master_meter_l_.store(master_meter_l_.load(std::memory_order_relaxed) * 0.75f, std::memory_order_relaxed);
        master_meter_r_.store(master_meter_r_.load(std::memory_order_relaxed) * 0.75f, std::memory_order_relaxed);
        return;
    }

    // Metronome Count-In pre-roll before releasing transport
    if (count_in_active_.load(std::memory_order_acquire)) {
        const float metro_v = std::max(0.5f, metronome_volume_.load(std::memory_order_relaxed));
        const int   bpb     = std::clamp(beats_per_bar_.load(std::memory_order_relaxed), 1, 16);
        const double inv_sr = 1.0 / static_cast<double>(sample_rate_);

        for (uint32_t i = 0; i < frame_count; ++i) {
            if (count_in_samples_rem_ <= 0) {
                if (count_in_beats_rem_ <= 0) {
                    count_in_active_.store(false, std::memory_order_release);
                    count_in_display_beat_.store(0, std::memory_order_relaxed);
                    // Render remaining frames of this callback as normal audio
                    render_frames(out_interleaved_lr + i * 2, frame_count - i);
                    return;
                }
                const bool is_db = (count_in_beat_idx_ % bpb) == 0;
                click_freq_      = is_db ? 1568.0 : 1046.5;
                click_len_       = std::max(1, static_cast<int>(sample_rate_ * 0.035));
                click_rem_       = click_len_;
                click_phase_     = 0.0;
                count_in_samples_rem_ = count_in_beat_len_;
                count_in_display_beat_.store((count_in_beat_idx_ % bpb) + 1, std::memory_order_relaxed);
                ++count_in_beat_idx_;
                --count_in_beats_rem_;
            }
            float s = 0.0f;
            if (click_rem_ > 0) {
                const double env = static_cast<double>(click_rem_) / static_cast<double>(click_len_);
                s = static_cast<float>(std::sin(click_phase_) * env * env * 0.45 * metro_v);
                click_phase_ += kTwoPi * click_freq_ * inv_sr;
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
