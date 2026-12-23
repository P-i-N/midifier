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

enum class NoteAuditionMode : int {
    Off           = 0,
    SustainMiddle = 1, // Pitch drag: phase-aligned crossfade loop in the middle of the note
    LoopWholeNote = 2, // Stretch drag: repeatedly play whole note/group at live stretch ratio
};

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

    // Bind active stems (or warped stems), trimmed original mix (for A/B ref), pitch-edited stems, duck regions, and beat grid.
    void load_session(const StemSession& session);
    // Load raw source audio mix for Stage 1 Beat & Warp preview.
    void load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid);
    // Fast (< 0.1 ms) hot-swap of pitch-edited stem buffers (all 12 or zero-copy single stem!).
    void update_pitch_edited_stems(const std::array<StereoBuffer, kNumStems>& edited);
    void update_pitch_edited_stem(StemKind stem, const StereoBuffer& edited_buf);
    void update_pitch_edited_stem_shared(StemKind stem, std::shared_ptr<const StereoBuffer> edited_sp);

    // Real-time Melodyne-style drag audition preview (runs lock-free on audio thread with zero glitches!):
    // - SustainMiddle: bakes a phase-aligned crossfade middle loop so dragging pitch up/down sounds like one
    //   continuous sustained vocal note shifting smoothly in real time.
    // - LoopWholeNote: repeatedly plays the whole note/group at live `stretch_ratio` with a crisp 150ms gap
    //   between repeats so shrinking/expanding duration is immediately audible.
    void start_note_audition(
        NoteAuditionMode    mode,
        const StereoBuffer& clip,
        float               f0_hz,
        float               pitch_shift_semi,
        float               formant_shift_semi,
        bool                preserve_formants,
        float               stretch_ratio = 1.0f,
        float               gain          = 1.0f);
    void update_note_audition(
        float pitch_shift_semi,
        float formant_shift_semi,
        float stretch_ratio,
        float gain);
    void stop_note_audition();
    bool is_note_audition_active() const { return audition_active_.load(std::memory_order_acquire); }
    // Fast (< 0.05 ms) live update of per-stem Duck/Fade regions.
    void update_duck_regions(const std::array<std::vector<DuckRegion>, kNumStems>& regions);
    // Fast (< 0.05 ms) update of beat/downbeat click marks for metronome & count-in.
    void update_beat_grid(const BeatGrid& beat_grid);
    // Instant atomic per-track Mute/Solo/Gain/Pan/3-Band EQ update.
    void sync_track_mixers(const std::array<StemMixerState, kNumStems>& mixers);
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

    using StemsAudioArray   = std::array<StereoBuffer, kNumStems>;
    using PitchStemPtrArray = std::array<std::shared_ptr<const StereoBuffer>, kNumStems>;
    using DuckRegionsArray  = std::array<std::vector<DuckRegion>, kNumStems>;
    using ClickMarksVec     = std::vector<ClickMark>;

    void garbage_collect_retired_on_ui_thread();
    void mix_source_block_on_audio_thread(float* out_l, float* out_r, uint32_t count);
    void render_note_audition_on_audio_thread(float* out_l, float* out_r, uint32_t count);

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
    std::atomic<bool>     loop_trainer_enabled_{false};
    std::atomic<float>    loop_trainer_step_{0.05f};
    std::atomic<int>      loop_trainer_repeats_{2};
    std::atomic<bool>     source_preview_mode_{false};

    std::array<AtomicTrackMixer, kNumStems> mixers_;
    std::array<std::atomic<float>, kNumStems> stem_meter_{};
    std::atomic<float> master_meter_l_{0.0f};
    std::atomic<float> master_meter_r_{0.0f};

    // Lock-free try_lock handoff for audio buffers, duck regions & click marks
    std::mutex                                          handoff_mutex_;
    std::shared_ptr<const StereoBuffer>                 staged_source_;
    std::shared_ptr<const StemsAudioArray>              staged_stems_;
    PitchStemPtrArray                                   staged_pitch_stems_{};
    std::shared_ptr<const DuckRegionsArray>             staged_ducks_;
    std::shared_ptr<const ClickMarksVec>                staged_clicks_;
    std::atomic<uint64_t>                               staged_version_{0};

    std::vector<std::shared_ptr<const StereoBuffer>>    retired_sources_;
    std::vector<std::shared_ptr<const StemsAudioArray>> retired_stems_;
    std::vector<std::shared_ptr<const DuckRegionsArray>> retired_ducks_;
    std::vector<std::shared_ptr<const ClickMarksVec>>   retired_clicks_;

    // Audio-thread local state
    std::shared_ptr<const StereoBuffer>     active_source_;
    std::shared_ptr<const StemsAudioArray>  active_stems_;
    PitchStemPtrArray                       active_pitch_stems_{};
    std::shared_ptr<const DuckRegionsArray> active_ducks_;
    std::shared_ptr<const ClickMarksVec>    active_clicks_;
    uint64_t                                active_version_  = 0;
    uint64_t                                active_seek_gen_ = 0;

    // Real-time Melodyne drag audition state (lock-free atomic params + try_lock clip handoff)
    std::mutex                          audition_mutex_;
    std::shared_ptr<const StereoBuffer> staged_audition_clip_;
    std::shared_ptr<const StereoBuffer> active_audition_clip_;
    std::atomic<uint64_t>               staged_audition_gen_{0};
    uint64_t                            active_audition_gen_     = 0;
    std::atomic<bool>                   audition_active_{false};
    std::atomic<int>                    audition_mode_{0};
    std::atomic<float>                  audition_shift_semi_{0.0f};
    std::atomic<float>                  audition_formant_semi_{0.0f};
    std::atomic<bool>                   audition_preserve_fmt_{true};
    std::atomic<float>                  audition_f0_hz_{220.0f};
    std::atomic<float>                  audition_stretch_ratio_{1.0f};
    std::atomic<float>                  audition_gain_{1.0f};

    // Audio-thread local audition playback state
    size_t             aud_loop_pos_       = 0;
    double             aud_in_accum_       = 0.0;
    int                aud_gap_rem_        = 0;
    float              aud_env_            = 0.0f;
    float              aud_last_shift_     = 999.0f;
    float              aud_last_fmt_       = 999.0f;
    float              aud_last_f0_        = -1.0f;
    bool               aud_last_pfmt_      = true;
    std::vector<float> aud_in_l_;
    std::vector<float> aud_in_r_;

    std::array<StereoEq3Band, kNumStems> eq_filters_;
    std::array<StemEqState, kNumStems>   cached_eq_state_{};

    // Metronome & Count-In audio-thread state
    size_t click_cursor_       = 0;
    int    click_rem_          = 0;
    int    click_len_          = 1;
    double click_phase_        = 0.0;
    double click_freq_         = 880.0;
    int    count_in_beats_rem_ = 0;
    int    count_in_samples_rem_ = 0;
    int    count_in_beat_len_  = 22050;
    int    count_in_beat_idx_  = 0;
    int    loop_wrap_counter_  = 0;

    // Fractional time-stretch accumulator
    double stretch_in_accum_   = 0.0;
    float  last_transpose_st_  = 0.0f;
    bool   last_formant_flag_  = true;
    bool   stretch_was_active_ = false;
    std::vector<float> mix_buf_l_;
    std::vector<float> mix_buf_r_;
    std::vector<float> stretch_out_l_;
    std::vector<float> stretch_out_r_;
};

} // namespace stem
