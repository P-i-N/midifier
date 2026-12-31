#include "app/audio_engine.hpp"
#include "core/beat_grid.hpp"

#include "miniaudio/miniaudio.h"
#include "signalsmith-stretch/signalsmith-stretch.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stem {

namespace {

struct StereoDelayLine {
    std::vector<float> buf_l;
    std::vector<float> buf_r;
    size_t delay = 0;
    size_t pos   = 0;

    void configure(size_t delay_samples) {
        delay = delay_samples;
        pos   = 0;
        if (delay > 0) {
            buf_l.assign(delay, 0.0f);
            buf_r.assign(delay, 0.0f);
        } else {
            buf_l.clear();
            buf_r.clear();
        }
    }

    void reset() {
        pos = 0;
        if (!buf_l.empty()) {
            std::fill(buf_l.begin(), buf_l.end(), 0.0f);
            std::fill(buf_r.begin(), buf_r.end(), 0.0f);
        }
    }

    void process(const float* in_l, const float* in_r, float* out_l, float* out_r, uint32_t count) {
        if (count == 0) return;
        if (delay == 0) {
            if (in_l != out_l) std::memcpy(out_l, in_l, static_cast<size_t>(count) * sizeof(float));
            if (in_r != out_r) std::memcpy(out_r, in_r, static_cast<size_t>(count) * sizeof(float));
            return;
        }
        size_t p = pos;
        const size_t d = delay;
        float* dl = buf_l.data();
        float* dr = buf_r.data();
        for (uint32_t i = 0; i < count; ++i) {
            const float xl = in_l[i];
            const float xr = in_r[i];
            out_l[i] = dl[p];
            out_r[i] = dr[p];
            dl[p] = xl;
            dr[p] = xr;
            if (++p >= d) p = 0;
        }
        pos = p;
    }
};

void ma_data_callback(ma_device* device, void* p_output, const void* /*p_input*/, ma_uint32 frame_count) {
    auto* engine = static_cast<AudioEngine*>(device->pUserData);
    auto* out    = static_cast<float*>(p_output);
    if (!engine) {
        std::memset(out, 0, static_cast<size_t>(frame_count) * 2 * sizeof(float));
        return;
    }
    engine->render_frames(out, frame_count);
}

constexpr double   kTwoPi            = 6.28318530717958647692;
constexpr double   kPi               = 3.14159265358979323846;
constexpr float    kHalfPi           = 1.5707963267948966f;
constexpr size_t   kPreallocRtFrames = 16384;
constexpr uint32_t kMaxRtChunk       = 2048;

struct PrecompDuck {
    double start_sec = 0.0;
    double end_sec   = 0.0;
    double fade_s    = 0.0;
    float  target_g  = 0.0f;
};

} // namespace

struct AudioEngine::Impl {
    // Stem-aware real-time stretchers (all splitComputation = true for smooth low-jitter callbacks):
    // - harm_stretch: 140ms / 28ms (5x overlap), 8kHz tonality limit, NO vocal formant warping
    // - voc_stretch:  100ms / 20ms (5x overlap), 7.2kHz tonality limit, steady 300Hz 65% vocal formant preservation
    // - drum_stretch:  60ms / 15ms (4x overlap), NEVER pitch-shifted (bypassed via drum_dry_dly at 1.0x speed!)
    // - full_stretch: 120ms / 24ms (5x overlap), 8kHz tonality limit, NO vocal formant warping (Stage 1 / A-B)
    signalsmith::stretch::SignalsmithStretch<float> harm_stretch{42};
    signalsmith::stretch::SignalsmithStretch<float> voc_stretch{43};
    signalsmith::stretch::SignalsmithStretch<float> drum_stretch{44};
    signalsmith::stretch::SignalsmithStretch<float> full_stretch{45};

    int three_bus_in_lat  = 0;
    int three_bus_out_lat = 0;
    int full_in_lat       = 0;
    int full_out_lat      = 0;

    StereoDelayLine harm_in_dly;
    StereoDelayLine harm_out_dly;
    StereoDelayLine voc_in_dly;
    StereoDelayLine voc_out_dly;
    StereoDelayLine drum_in_dly;
    StereoDelayLine drum_out_dly;
    StereoDelayLine drum_dry_dly;

    void configure(int sample_rate) {
        const float sr = static_cast<float>(sample_rate > 0 ? sample_rate : 44100);
        harm_stretch.configure(2, std::max(512, static_cast<int>(std::lround(sr * 0.140f))),
                               std::max(128, static_cast<int>(std::lround(sr * 0.028f))), true);
        voc_stretch.configure(2,  std::max(512, static_cast<int>(std::lround(sr * 0.100f))),
                               std::max(128, static_cast<int>(std::lround(sr * 0.020f))), true);
        drum_stretch.configure(2, std::max(256, static_cast<int>(std::lround(sr * 0.060f))),
                               std::max(64,  static_cast<int>(std::lround(sr * 0.015f))), true);
        full_stretch.configure(2, std::max(512, static_cast<int>(std::lround(sr * 0.120f))),
                               std::max(128, static_cast<int>(std::lround(sr * 0.024f))), true);

        three_bus_in_lat  = std::max({harm_stretch.inputLatency(), voc_stretch.inputLatency(), drum_stretch.inputLatency()});
        three_bus_out_lat = std::max({harm_stretch.outputLatency(), voc_stretch.outputLatency(), drum_stretch.outputLatency()});
        full_in_lat       = full_stretch.inputLatency();
        full_out_lat      = full_stretch.outputLatency();

        harm_in_dly.configure(static_cast<size_t>(three_bus_in_lat - harm_stretch.inputLatency()));
        harm_out_dly.configure(static_cast<size_t>(three_bus_out_lat - harm_stretch.outputLatency()));
        voc_in_dly.configure(static_cast<size_t>(three_bus_in_lat - voc_stretch.inputLatency()));
        voc_out_dly.configure(static_cast<size_t>(three_bus_out_lat - voc_stretch.outputLatency()));
        drum_in_dly.configure(static_cast<size_t>(three_bus_in_lat - drum_stretch.inputLatency()));
        drum_out_dly.configure(static_cast<size_t>(three_bus_out_lat - drum_stretch.outputLatency()));
        drum_dry_dly.configure(static_cast<size_t>(three_bus_in_lat + three_bus_out_lat));

        drum_stretch.setTransposeSemitones(0.0f);
        drum_stretch.setFormantSemitones(0.0f, false);
        harm_stretch.setFormantSemitones(0.0f, false);
        full_stretch.setFormantSemitones(0.0f, false);
        voc_stretch.setFormantBase(300.0f / sr);
    }

    void reset_drums() {
        drum_stretch.reset();
        drum_in_dly.reset();
        drum_out_dly.reset();
        drum_dry_dly.reset();
    }

    void reset_all() {
        harm_stretch.reset();
        voc_stretch.reset();
        drum_stretch.reset();
        full_stretch.reset();
        harm_in_dly.reset();
        harm_out_dly.reset();
        voc_in_dly.reset();
        voc_out_dly.reset();
        drum_in_dly.reset();
        drum_out_dly.reset();
        drum_dry_dly.reset();
    }
};

AudioEngine::AudioEngine(int sample_rate)
    : sample_rate_(sample_rate > 0 ? sample_rate : 44100),
      impl_(std::make_unique<Impl>()),
      mix_buf_l_(kPreallocRtFrames, 0.0f),
      mix_buf_r_(kPreallocRtFrames, 0.0f),
      voc_buf_l_(kPreallocRtFrames, 0.0f),
      voc_buf_r_(kPreallocRtFrames, 0.0f),
      drum_buf_l_(kPreallocRtFrames, 0.0f),
      drum_buf_r_(kPreallocRtFrames, 0.0f),
      bus_out_l_(kPreallocRtFrames, 0.0f),
      bus_out_r_(kPreallocRtFrames, 0.0f),
      stretch_out_l_(kPreallocRtFrames, 0.0f),
      stretch_out_r_(kPreallocRtFrames, 0.0f) {
    impl_->configure(sample_rate_);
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

void AudioEngine::mix_source_block_on_audio_thread(
    float*           harm_l,
    float*           harm_r,
    float*           voc_l,
    float*           voc_r,
    float*           drum_l,
    float*           drum_r,
    uint32_t         count,
    RawClickTrigger* click_triggers,
    size_t           max_triggers,
    size_t&          out_trigger_count) {
    out_trigger_count = 0;
    const bool split_buses = (voc_l != nullptr && voc_r != nullptr && drum_l != nullptr && drum_r != nullptr);
    if (count > 0) {
        std::memset(harm_l, 0, count * sizeof(float));
        std::memset(harm_r, 0, count * sizeof(float));
        if (split_buses) {
            std::memset(voc_l,  0, count * sizeof(float));
            std::memset(voc_r,  0, count * sizeof(float));
            std::memset(drum_l, 0, count * sizeof(float));
            std::memset(drum_r, 0, count * sizeof(float));
        }
    }

    const uint64_t total_f = total_frames_.load(std::memory_order_acquire);
    if (total_f == 0 || count == 0) return;

    const bool src_mode  = source_preview_mode_.load(std::memory_order_acquire);
    const bool ab_orig   = ab_original_.load(std::memory_order_relaxed);
    const bool loop_on   = loop_enabled_.load(std::memory_order_acquire);
    const uint64_t l0    = loop_start_frame_.load(std::memory_order_relaxed);
    const uint64_t l1    = loop_end_frame_.load(std::memory_order_relaxed);
    const bool metro_on  = metronome_enabled_.load(std::memory_order_acquire);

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

        float* seg_harm_l = harm_l + out_off;
        float* seg_harm_r = harm_r + out_off;
        float* seg_voc_l  = split_buses ? (voc_l + out_off) : seg_harm_l;
        float* seg_voc_r  = split_buses ? (voc_r + out_off) : seg_harm_r;
        float* seg_drum_l = split_buses ? (drum_l + out_off) : seg_harm_l;
        float* seg_drum_r = split_buses ? (drum_r + out_off) : seg_harm_r;

        if (src_mode || ab_orig) {
            if (active_source_ && pos < active_source_->num_frames()) {
                const uint32_t avail = static_cast<uint32_t>(
                    std::min<uint64_t>(seg_len, active_source_->num_frames() - pos));
                const float* src_l = active_source_->left.data() + static_cast<size_t>(pos);
                const float* src_r = (pos + avail <= active_source_->right.size())
                                         ? (active_source_->right.data() + static_cast<size_t>(pos))
                                         : src_l;
                std::memcpy(seg_harm_l, src_l, static_cast<size_t>(avail) * sizeof(float));
                std::memcpy(seg_harm_r, src_r, static_cast<size_t>(avail) * sizeof(float));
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

                float* seg_l = seg_harm_l;
                float* seg_r = seg_harm_r;
                if (split_buses) {
                    if (s == static_cast<int>(StemKind::Drums)) {
                        seg_l = seg_drum_l;
                        seg_r = seg_drum_r;
                    } else if (s == static_cast<int>(StemKind::Vocals)) {
                        seg_l = seg_voc_l;
                        seg_r = seg_voc_r;
                    }
                }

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

            // Synthesized Chords audio track routes into the Harmonic bus (respects Mute, Solo & Gain!)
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
                    seg_harm_l[i] += cl;
                    seg_harm_r[i] += cr;
                    const float a = std::max(std::abs(cl), std::abs(cr));
                    if (a > ch_peak) ch_peak = a;
                }
            }
        }

        // Capture metronome beat triggers (exact source offsets) WITHOUT mixing clicks into pitch-shifted buses!
        // Clicks are synthesized dry and latency-compensated LAST in render_frames_chunk().
        if (metro_on && active_clicks_ && click_triggers) {
            const auto& clicks = *active_clicks_;
            while (click_cursor_ < clicks.size() && clicks[click_cursor_].frame < pos) {
                ++click_cursor_;
            }
            const uint64_t seg_end_f = pos + seg_len;
            while (click_cursor_ < clicks.size() && clicks[click_cursor_].frame < seg_end_f) {
                if (out_trigger_count < max_triggers) {
                    const uint32_t rel = static_cast<uint32_t>(clicks[click_cursor_].frame - pos);
                    click_triggers[out_trigger_count++] = {out_off + rel, clicks[click_cursor_].is_downbeat};
                }
                ++click_cursor_;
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
    uint32_t done = 0;
    while (done < frame_count) {
        const uint32_t chunk = std::min<uint32_t>(frame_count - done, kMaxRtChunk);
        render_frames_chunk(out_interleaved_lr + static_cast<size_t>(done) * 2, chunk);
        done += chunk;
    }
}

void AudioEngine::render_frames_chunk(float* out_interleaved_lr, uint32_t frame_count) {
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
            // Reset EQ states and re-sync metronome cursor on buffer swap
            for (auto& eq : eq_filters_) eq.reset();
            const uint64_t pf = transport_frame_.load(std::memory_order_acquire);
            click_cursor_ = 0;
            if (active_clicks_ && !active_clicks_->empty()) {
                const auto it = std::lower_bound(
                    active_clicks_->begin(), active_clicks_->end(), pf,
                    [](const ClickMark& cm, uint64_t f) { return cm.frame < f; });
                click_cursor_ = static_cast<size_t>(it - active_clicks_->begin());
            }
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
        click_rem_            = 0;
        pending_clicks_count_ = 0;
        stretch_in_accum_     = 0.0;
        impl_->reset_all();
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

    const double inv_sr = 1.0 / static_cast<double>(sample_rate_);
    auto trigger_click_osc = [&](double freq_hz, double dur_sec) {
        const double dphi = kTwoPi * freq_hz * inv_sr;
        click_len_ = std::max(1, static_cast<int>(sample_rate_ * dur_sec));
        click_rem_ = click_len_;
        click_cos_ = 1.0;
        click_sin_ = 0.0;
        click_dc_  = std::cos(dphi);
        click_ds_  = std::sin(dphi);
    };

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

        for (uint32_t i = 0; i < frame_count; ++i) {
            if (count_in_samples_rem_ <= 0) {
                if (count_in_beats_rem_ <= 0) {
                    count_in_active_.store(false, std::memory_order_release);
                    count_in_display_beat_.store(0, std::memory_order_relaxed);
                    render_frames_chunk(out_interleaved_lr + i * 2, frame_count - i);
                    return;
                }
                const bool is_db  = (count_in_beat_idx_ % bpb) == 0;
                trigger_click_osc(is_db ? 1568.0 : 1046.5, 0.035);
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

    const float spd        = std::clamp(speed_.load(std::memory_order_relaxed), 0.50f, 1.50f);
    const float total_st   = transpose_semi_.load(std::memory_order_relaxed) + fine_cents_.load(std::memory_order_relaxed) * 0.01f;
    const bool  formants   = preserve_formants_.load(std::memory_order_relaxed);
    const bool  need_speed = std::abs(spd - 1.0f) > 1e-3f;
    const bool  need_pitch = std::abs(total_st) > 1e-3f;
    const bool  need_dsp   = need_speed || need_pitch;
    const float eff_spd    = need_speed ? spd : 1.0f;

    const bool src_mode     = source_preview_mode_.load(std::memory_order_acquire);
    const bool ab_orig      = ab_original_.load(std::memory_order_relaxed);
    const bool studio_stems = !src_mode && !ab_orig && static_cast<bool>(active_stems_);

    DspMode next_mode = DspMode::Bypass;
    if (need_dsp) {
        if (!studio_stems) {
            next_mode = DspMode::FullMix;
        } else if (!need_speed) {
            next_mode = DspMode::ThreeBusDryDrums;
        } else {
            next_mode = DspMode::ThreeBusAllStretch;
        }
    }

    // Handle DSP routing mode transitions cleanly
    if (next_mode != dsp_mode_) {
        const bool drums_only_switch =
            (dsp_mode_ == DspMode::ThreeBusDryDrums && next_mode == DspMode::ThreeBusAllStretch) ||
            (dsp_mode_ == DspMode::ThreeBusAllStretch && next_mode == DspMode::ThreeBusDryDrums);
        if (drums_only_switch) {
            // Three-bus latency stays identical; only reset the Drums bus so Harm/Vocals never glitch!
            impl_->reset_drums();
            stretch_in_accum_ = 0.0;
        } else {
            impl_->reset_all();
            stretch_in_accum_     = 0.0;
            pending_clicks_count_ = 0;
            last_transpose_st_    = total_st + 99.0f; // Force stretcher parameter sync
        }
        dsp_mode_ = next_mode;
    }

    std::array<RawClickTrigger, kMaxPendingClicks> raw_triggers{};
    size_t raw_trigger_count = 0;
    int eff_in_lat  = 0;
    int eff_out_lat = 0;

    if (dsp_mode_ == DspMode::Bypass) {
        mix_source_block_on_audio_thread(
            stretch_out_l_.data(), stretch_out_r_.data(),
            nullptr, nullptr, nullptr, nullptr,
            frame_count, raw_triggers.data(), raw_triggers.size(), raw_trigger_count);
    } else {
        // Sync transpose & vocal-only formant preservation parameters when changed
        if (std::abs(total_st - last_transpose_st_) > 1e-3f || formants != last_formant_flag_) {
            const float sr_f = static_cast<float>(sample_rate_);
            // Harmonic & FullMix: high-resolution pitch shift with 8kHz tonality limit, NO vocal formant warp!
            impl_->harm_stretch.setTransposeSemitones(total_st, 8000.0f / sr_f);
            impl_->harm_stretch.setFormantSemitones(0.0f, false);
            impl_->full_stretch.setTransposeSemitones(total_st, 8000.0f / sr_f);
            impl_->full_stretch.setFormantSemitones(0.0f, false);

            // Vocals: 7.2kHz tonality limit + natural 65% formant preservation with steady 300Hz envelope base
            impl_->voc_stretch.setTransposeSemitones(total_st, 7200.0f / sr_f);
            if (formants) {
                impl_->voc_stretch.setFormantSemitones(total_st * 0.35f, true);
                impl_->voc_stretch.setFormantBase(300.0f / sr_f);
            } else {
                impl_->voc_stretch.setFormantSemitones(0.0f, false);
            }

            // Drums: ALWAYS un-pitched (0 semitones, no formants)
            impl_->drum_stretch.setTransposeSemitones(0.0f);
            impl_->drum_stretch.setFormantSemitones(0.0f, false);

            last_transpose_st_ = total_st;
            last_formant_flag_ = formants;
        }

        uint32_t in_frames = frame_count;
        if (need_speed) {
            stretch_in_accum_ += static_cast<double>(frame_count) * static_cast<double>(eff_spd);
            in_frames = static_cast<uint32_t>(std::max(0.0, std::floor(stretch_in_accum_)));
            stretch_in_accum_ -= static_cast<double>(in_frames);
        } else {
            stretch_in_accum_ = 0.0;
        }

        if (dsp_mode_ == DspMode::FullMix) {
            if (in_frames > 0) {
                mix_source_block_on_audio_thread(
                    mix_buf_l_.data(), mix_buf_r_.data(),
                    nullptr, nullptr, nullptr, nullptr,
                    in_frames, raw_triggers.data(), raw_triggers.size(), raw_trigger_count);
            }
            float* in_ptrs[2]  = {mix_buf_l_.data(), mix_buf_r_.data()};
            float* out_ptrs[2] = {stretch_out_l_.data(), stretch_out_r_.data()};
            impl_->full_stretch.process(in_ptrs, static_cast<int>(in_frames), out_ptrs, static_cast<int>(frame_count));
            eff_in_lat  = impl_->full_in_lat;
            eff_out_lat = impl_->full_out_lat;
        } else {
            // Stem-aware 3-bus processing: Harmonic + Vocals + un-pitched Drums, all sample-aligned to (three_bus_in_lat, three_bus_out_lat)!
            if (in_frames > 0) {
                mix_source_block_on_audio_thread(
                    mix_buf_l_.data(), mix_buf_r_.data(),
                    voc_buf_l_.data(), voc_buf_r_.data(),
                    drum_buf_l_.data(), drum_buf_r_.data(),
                    in_frames, raw_triggers.data(), raw_triggers.size(), raw_trigger_count);
            }

            // Bus 1: Harmonic instruments (+ Chords synth) -> stretch_out_l/r
            if (in_frames > 0) {
                impl_->harm_in_dly.process(mix_buf_l_.data(), mix_buf_r_.data(), mix_buf_l_.data(), mix_buf_r_.data(), in_frames);
            }
            {
                float* in_ptrs[2]  = {mix_buf_l_.data(), mix_buf_r_.data()};
                float* out_ptrs[2] = {stretch_out_l_.data(), stretch_out_r_.data()};
                impl_->harm_stretch.process(in_ptrs, static_cast<int>(in_frames), out_ptrs, static_cast<int>(frame_count));
            }
            impl_->harm_out_dly.process(stretch_out_l_.data(), stretch_out_r_.data(), stretch_out_l_.data(), stretch_out_r_.data(), frame_count);

            // Bus 2: Vocals -> bus_out_l/r -> sum into stretch_out_l/r
            if (in_frames > 0) {
                impl_->voc_in_dly.process(voc_buf_l_.data(), voc_buf_r_.data(), voc_buf_l_.data(), voc_buf_r_.data(), in_frames);
            }
            {
                float* in_ptrs[2]  = {voc_buf_l_.data(), voc_buf_r_.data()};
                float* out_ptrs[2] = {bus_out_l_.data(), bus_out_r_.data()};
                impl_->voc_stretch.process(in_ptrs, static_cast<int>(in_frames), out_ptrs, static_cast<int>(frame_count));
            }
            impl_->voc_out_dly.process(bus_out_l_.data(), bus_out_r_.data(), bus_out_l_.data(), bus_out_r_.data(), frame_count);
            for (uint32_t i = 0; i < frame_count; ++i) {
                stretch_out_l_[i] += bus_out_l_[i];
                stretch_out_r_[i] += bus_out_r_[i];
            }

            // Bus 3: Drums (NEVER pitch-shifted!) -> bus_out_l/r -> sum into stretch_out_l/r
            if (dsp_mode_ == DspMode::ThreeBusDryDrums) {
                // Speed == 1.0: bit-exact dry studio drums delayed to match Harmonic/Vocals exact latency!
                impl_->drum_dry_dly.process(drum_buf_l_.data(), drum_buf_r_.data(), bus_out_l_.data(), bus_out_r_.data(), frame_count);
            } else {
                // Speed != 1.0: crisp transient-preserving time-stretch at 0 semitones
                if (in_frames > 0) {
                    impl_->drum_in_dly.process(drum_buf_l_.data(), drum_buf_r_.data(), drum_buf_l_.data(), drum_buf_r_.data(), in_frames);
                }
                float* in_ptrs[2]  = {drum_buf_l_.data(), drum_buf_r_.data()};
                float* out_ptrs[2] = {bus_out_l_.data(), bus_out_r_.data()};
                impl_->drum_stretch.process(in_ptrs, static_cast<int>(in_frames), out_ptrs, static_cast<int>(frame_count));
                impl_->drum_out_dly.process(bus_out_l_.data(), bus_out_r_.data(), bus_out_l_.data(), bus_out_r_.data(), frame_count);
            }
            for (uint32_t i = 0; i < frame_count; ++i) {
                stretch_out_l_[i] += bus_out_l_[i];
                stretch_out_r_[i] += bus_out_r_[i];
            }

            eff_in_lat  = impl_->three_bus_in_lat;
            eff_out_lat = impl_->three_bus_out_lat;
        }
    }

    // Schedule dry metronome clicks with exact DSP latency compensation so clicks land locked to stretched beats!
    const bool  metro_on = metronome_enabled_.load(std::memory_order_acquire);
    const float metro_v  = metronome_volume_.load(std::memory_order_relaxed);
    if (!metro_on) {
        pending_clicks_count_ = 0;
        click_rem_            = 0;
    } else {
        for (size_t t = 0; t < raw_trigger_count; ++t) {
            if (pending_clicks_count_ >= kMaxPendingClicks) break;
            const auto& tr = raw_triggers[t];
            const int64_t delay_out = (dsp_mode_ == DspMode::Bypass)
                                          ? static_cast<int64_t>(tr.in_offset)
                                          : std::llround((static_cast<double>(tr.in_offset) + static_cast<double>(eff_in_lat)) /
                                                             static_cast<double>(eff_spd) +
                                                         static_cast<double>(eff_out_lat));
            pending_clicks_[pending_clicks_count_++] = {std::max<int64_t>(0, delay_out), tr.is_downbeat};
        }
    }

    const float mg     = std::clamp(master_gain_.load(std::memory_order_relaxed), 0.0f, 2.0f);
    const bool  lim_on = limiter_enabled_.load(std::memory_order_relaxed);
    float pk_l = 0.0f, pk_r = 0.0f;

    // FINAL MIX STAGE: add dry, un-pitched metronome clicks LAST, then apply master gain + limiter!
    for (uint32_t i = 0; i < frame_count; ++i) {
        float click_s = 0.0f;
        if (metro_on) {
            for (size_t c = 0; c < pending_clicks_count_; ) {
                if (pending_clicks_[c].delay_out <= 0) {
                    const bool db = pending_clicks_[c].is_downbeat;
                    trigger_click_osc(db ? 1320.0 : 880.0, db ? 0.032 : 0.022);
                    pending_clicks_[c] = pending_clicks_[--pending_clicks_count_];
                } else {
                    --pending_clicks_[c].delay_out;
                    ++c;
                }
            }
            if (click_rem_ > 0) {
                const double env = static_cast<double>(click_rem_) / static_cast<double>(click_len_);
                click_s = static_cast<float>(click_sin_ * env * env * 0.42 * metro_v);
                const double nc = click_cos_ * click_dc_ - click_sin_ * click_ds_;
                const double ns = click_sin_ * click_dc_ + click_cos_ * click_ds_;
                click_cos_ = nc;
                click_sin_ = ns;
                --click_rem_;
            }
        }

        float l = (stretch_out_l_[i] + click_s) * mg;
        float r = (stretch_out_r_[i] + click_s) * mg;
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
