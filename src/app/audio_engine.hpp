#pragma once

#include "core/dsp.hpp"
#include "core/pipeline.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ma_device;

namespace stem {

class AudioEngine {
public:
    explicit AudioEngine(int sample_rate = 44100);
    ~AudioEngine();

    AudioEngine(const AudioEngine&)            = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // Start / stop real-time `miniaudio` hardware playback device (gracefully no-ops in headless tests).
    bool start_device();
    void stop_device();
    bool is_device_running() const { return device_running_.load(std::memory_order_acquire); }
    const std::string& device_error() const { return last_device_error_; }

    // Bind active stems (or warped stems), trimmed original mix (for A/B ref), duck regions, and beat grid.
    void load_session(const StemSession& session);
    // Load raw source audio mix for Stage 1 Beat & Warp preview.
    void load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid);
    // Fast (< 0.05 ms) live update of per-stem Duck/Fade regions.
    void update_duck_regions(const std::array<std::vector<DuckRegion>, kNumStems>& regions);
    // Fast (< 0.05 ms) update of beat/downbeat click marks for metronome & count-in.
    void update_beat_grid(const BeatGrid& beat_grid);
    // Instant atomic per-track Mute/Solo/Gain/Pan/3-Band EQ update.
    void sync_track_mixers(const std::array<StemMixerState, kNumStems>& mixers);
    // Fast lock-free hot-swap of synthesized Chords audio track + Mute/Solo/Gain controls (muted by default!).
    void update_chords_synth_audio(const StereoBuffer& chords_buf);
    void sync_chords_mixer(const ChordTrackMixerState& mx);
    float chords_meter_level() const { return chords_meter_.load(std::memory_order_relaxed); }
    // Instant atomic master playback controls (speed, transpose, formants, A/B, count-in, limiter).
    void sync_master(const MasterPlaybackState& master);

    void  set_metronome(bool enabled) { metronome_enabled_.store(enabled, std::memory_order_release); }
    bool  metronome_enabled() const { return metronome_enabled_.load(std::memory_order_acquire); }
    void  set_metronome_volume(float vol) { metronome_volume_.store(std::clamp(vol, 0.0f, 2.5f), std::memory_order_relaxed); }
    float metronome_volume() const { return metronome_volume_.load(std::memory_order_relaxed); }

    // Transport controls
    void   play();
    void   pause();
    void   stop();
    void   toggle_play_pause();
    bool   is_playing() const { return playing_.load(std::memory_order_acquire); }
    bool   is_counting_in() const { return count_in_active_.load(std::memory_order_acquire); }
    int    count_in_beat() const { return count_in_display_beat_.load(std::memory_order_relaxed); }
    void   seek_seconds(double time_sec);
    double position_seconds() const;
    double duration_seconds() const;

    void set_loop(bool enabled, double start_sec, double end_sec);
    bool loop_enabled() const { return loop_enabled_.load(std::memory_order_acquire); }

    // Live playback speed accessor (may advance automatically when Loop Speed Trainer is enabled)
    float current_speed() const { return speed_.load(std::memory_order_relaxed); }
    void  set_speed(float spd) { speed_.store(std::clamp(spd, 0.50f, 1.50f), std::memory_order_relaxed); }
    void  set_transpose(float semitones, float fine_cents = 0.0f) {
        transpose_semi_.store(std::clamp(semitones, -12.0f, 12.0f), std::memory_order_relaxed);
        fine_cents_.store(std::clamp(fine_cents, -50.0f, 50.0f), std::memory_order_relaxed);
    }
    void  set_preserve_formants(bool en) { preserve_formants_.store(en, std::memory_order_relaxed); }
    void  set_ab_original(bool orig) { ab_original_.store(orig, std::memory_order_relaxed); }
    bool  ab_original() const { return ab_original_.load(std::memory_order_relaxed); }
    void  set_master_gain(float gain) { master_gain_.store(std::clamp(gain, 0.0f, 2.0f), std::memory_order_relaxed); }
    float master_gain() const { return master_gain_.load(std::memory_order_relaxed); }

    // Real-time peak/RMS meters for UI LEDs (0.0 .. 1.0 linear amplitude)
    float stem_meter_level(int stem_idx) const {
        if (stem_idx < 0 || stem_idx >= kNumStems) return 0.0f;
        return stem_meter_[static_cast<size_t>(stem_idx)].load(std::memory_order_relaxed);
    }
    float master_meter_l() const { return master_meter_l_.load(std::memory_order_relaxed); }
    float master_meter_r() const { return master_meter_r_.load(std::memory_order_relaxed); }
    bool  has_active_meters() const {
        if (master_meter_l_.load(std::memory_order_relaxed) > 0.002f ||
            master_meter_r_.load(std::memory_order_relaxed) > 0.002f ||
            chords_meter_.load(std::memory_order_relaxed) > 0.002f) {
            return true;
        }
        for (const auto& m : stem_meter_) {
            if (m.load(std::memory_order_relaxed) > 0.002f) return true;
        }
        return false;
    }

    // Periodically called on the UI thread to release retired audio buffer snapshots promptly.
    void poll_gc_retired_on_ui_thread() { garbage_collect_retired_on_ui_thread(); }

    // Core sample-accurate stereo mixer (called by miniaudio thread OR directly in unit tests).
    void render_frames(float* out_interleaved_lr, uint32_t frame_count);

private:
    struct Impl;

    struct AtomicTrackMixer {
        std::atomic<bool>  mute{false};
        std::atomic<bool>  solo{false};
        std::atomic<float> gain{1.0f};
        std::atomic<float> pan{0.0f};
        std::atomic<bool>  eq_enabled{false};
        std::atomic<float> eq_low_db{0.0f};
        std::atomic<float> eq_mid_db{0.0f};
        std::atomic<float> eq_high_db{0.0f};
    };

    struct ClickMark {
        uint64_t frame       = 0;
        bool     is_downbeat = false;
    };

    struct RawClickTrigger {
        uint32_t in_offset   = 0;
        bool     is_downbeat = false;
    };

    struct ScheduledClick {
        int64_t delay_out   = 0;
        bool    is_downbeat = false;
    };

    enum class DspMode : int {
        Bypass             = 0,
        FullMix            = 1,
        ThreeBusDryDrums   = 2,
        ThreeBusAllStretch = 3,
    };

    static constexpr size_t kMaxPendingClicks = 64;

    using StemsAudioArray   = std::array<StereoBuffer, kNumStems>;
    using DuckRegionsArray  = std::array<std::vector<DuckRegion>, kNumStems>;
    using ClickMarksVec     = std::vector<ClickMark>;

    void garbage_collect_retired_on_ui_thread();
    void render_frames_chunk(float* out_interleaved_lr, uint32_t frame_count);
    void mix_source_block_on_audio_thread(
        float*           harm_l,
        float*           harm_r,
        float*           voc_l,
        float*           voc_r,
        float*           drum_l,
        float*           drum_r,
        uint32_t         count,
        RawClickTrigger* click_triggers,
        size_t           max_triggers,
        size_t&          out_trigger_count);

    int         sample_rate_ = 44100;
    std::string last_device_error_;

    std::unique_ptr<ma_device> device_;
    std::unique_ptr<Impl>      impl_; // Holds SignalsmithStretch instance privately
    std::atomic<bool>          device_running_{false};

    // Transport & Master DSP atomics
    std::atomic<bool>     playing_{false};
    std::atomic<uint64_t> transport_frame_{0};
    std::atomic<uint64_t> total_frames_{0};
    std::atomic<uint64_t> seek_generation_{1};
    std::atomic<bool>     loop_enabled_{false};
    std::atomic<uint64_t> loop_start_frame_{0};
    std::atomic<uint64_t> loop_end_frame_{0};

    std::atomic<float>    speed_{1.0f};
    std::atomic<float>    transpose_semi_{0.0f};
    std::atomic<float>    fine_cents_{0.0f};
    std::atomic<bool>     preserve_formants_{true};
    std::atomic<bool>     ab_original_{false};
    std::atomic<float>    master_gain_{0.90f};
    std::atomic<bool>     limiter_enabled_{true};
    std::atomic<bool>     metronome_enabled_{false};
    std::atomic<float>    metronome_volume_{1.20f};
    std::atomic<int>      count_in_bars_{0};
    std::atomic<int>      beats_per_bar_{4};
    std::atomic<float>    local_bpm_{120.0f};
    std::atomic<bool>     count_in_active_{false};
    std::atomic<int>      count_in_display_beat_{0};
    std::atomic<uint64_t> count_in_req_gen_{0};
    std::atomic<int>      count_in_req_beats_{0};
    std::atomic<int>      count_in_req_beat_len_{22050};
    std::atomic<bool>     loop_trainer_enabled_{false};
    std::atomic<float>    loop_trainer_step_{0.05f};
    std::atomic<int>      loop_trainer_repeats_{2};
    std::atomic<bool>     source_preview_mode_{false};

    std::array<AtomicTrackMixer, kNumStems> mixers_;
    std::array<std::atomic<float>, kNumStems> stem_meter_{};
    std::atomic<bool>  chords_mute_{true};  // Chords audio track muted by default!
    std::atomic<bool>  chords_solo_{false};
    std::atomic<float> chords_gain_{0.75f};
    std::atomic<float> chords_meter_{0.0f};
    std::atomic<float> master_meter_l_{0.0f};
    std::atomic<float> master_meter_r_{0.0f};

    // Lock-free try_lock handoff for audio buffers, duck regions & click marks
    std::mutex                                          handoff_mutex_;
    std::shared_ptr<const StereoBuffer>                 staged_source_;
    std::shared_ptr<const StereoBuffer>                 staged_chords_synth_;
    std::shared_ptr<const StemsAudioArray>              staged_stems_;
    std::shared_ptr<const DuckRegionsArray>             staged_ducks_;
    std::shared_ptr<const ClickMarksVec>                staged_clicks_;
    std::atomic<uint64_t>                               staged_version_{0};

    std::vector<std::shared_ptr<const StereoBuffer>>    retired_sources_;
    std::vector<std::shared_ptr<const StemsAudioArray>> retired_stems_;
    std::vector<std::shared_ptr<const DuckRegionsArray>> retired_ducks_;
    std::vector<std::shared_ptr<const ClickMarksVec>>   retired_clicks_;

    // Audio-thread local state
    std::shared_ptr<const StereoBuffer>     active_source_;
    std::shared_ptr<const StereoBuffer>     active_chords_synth_;
    std::shared_ptr<const StemsAudioArray>  active_stems_;
    std::shared_ptr<const DuckRegionsArray> active_ducks_;
    std::shared_ptr<const ClickMarksVec>    active_clicks_;
    uint64_t                                active_version_  = 0;
    uint64_t                                active_seek_gen_ = 0;

    std::array<StereoEq3Band, kNumStems> eq_filters_;
    std::array<StemEqState, kNumStems>   cached_eq_state_{};

    // Metronome & Count-In audio-thread state (owned exclusively by audio thread)
    size_t   click_cursor_         = 0;
    int      click_rem_            = 0;
    int      click_len_            = 1;
    double   click_cos_            = 1.0;
    double   click_sin_            = 0.0;
    double   click_dc_             = 1.0;
    double   click_ds_             = 0.0;
    uint64_t active_count_in_gen_  = 0;
    int      count_in_beats_rem_   = 0;
    int      count_in_samples_rem_ = 0;
    int      count_in_beat_len_    = 22050;
    int      count_in_beat_idx_    = 0;
    int      loop_wrap_counter_    = 0;

    // Fractional time-stretch accumulator & 3-bus DSP state (owned exclusively by audio thread)
    double  stretch_in_accum_  = 0.0;
    float   last_transpose_st_ = 0.0f;
    bool    last_formant_flag_ = true;
    DspMode dsp_mode_          = DspMode::Bypass;

    // Latency-compensated dry metronome click queue (added LAST, after pitch/time DSP!)
    std::array<ScheduledClick, kMaxPendingClicks> pending_clicks_{};
    size_t                                        pending_clicks_count_ = 0;

    // Pre-allocated audio-thread bus buffers (zero heap allocations during real-time playback)
    std::vector<float> mix_buf_l_;
    std::vector<float> mix_buf_r_;
    std::vector<float> voc_buf_l_;
    std::vector<float> voc_buf_r_;
    std::vector<float> drum_buf_l_;
    std::vector<float> drum_buf_r_;
    std::vector<float> bus_out_l_;
    std::vector<float> bus_out_r_;
    std::vector<float> stretch_out_l_;
    std::vector<float> stretch_out_r_;
};

} // namespace stem
