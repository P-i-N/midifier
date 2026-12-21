#pragma once

#include "core/pipeline.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct tsf;
struct ma_device;

namespace midifier {

struct ScheduledMidiEvent {
    enum class Kind : uint8_t {
        NoteOff    = 0,
        NoteOn     = 1,
        PitchWheel = 2,
        Sustain    = 3,
    };

    uint64_t frame       = 0;
    uint8_t  stem_index  = 0;
    uint8_t  channel     = 0;
    Kind     kind        = Kind::NoteOn;
    uint8_t  key         = 60;
    uint8_t  velocity    = 96;
    uint16_t pitch_wheel = 8192;
};

struct PlaybackSchedule {
    int                             sample_rate  = 44100;
    uint64_t                        total_frames = 0;
    std::array<int, kNumStems>      gm_programs{};
    std::array<int, kNumStems>      pb_ranges{};
    std::array<bool, kNumStems>     track_gated{};
    std::vector<ScheduledMidiEvent> events;
};

struct AuditionEvent {
    enum class Kind : uint8_t {
        NoteOn      = 0,
        NoteOff     = 1,
        AllNotesOff = 2,
    };

    Kind    kind       = Kind::NoteOn;
    uint8_t channel    = 0;
    uint8_t gm_program = 0;
    uint8_t pitch      = 60;
    uint8_t velocity   = 100;
};

class AudioEngine {
public:
    explicit AudioEngine(int sample_rate = 44100);
    ~AudioEngine();

    AudioEngine(const AudioEngine&)            = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // Load a General MIDI `.sf2` SoundFont for real-time MIDI preview synthesis.
    bool load_soundfont(const std::filesystem::path& sf2_path);
    bool has_soundfont() const { return soundfont_loaded_.load(std::memory_order_acquire); }
    const std::filesystem::path& soundfont_path() const { return sf2_path_; }

    // Start / stop real-time `miniaudio` hardware playback device (gracefully no-ops in headless tests).
    bool start_device();
    void stop_device();
    bool is_device_running() const { return device_running_.load(std::memory_order_acquire); }
    const std::string& device_error() const { return last_device_error_; }

    // Bind full stem audio (or source mix during Stage 1 BeatSetup) + MIDI schedule from a PipelineSession.
    void load_session(const PipelineSession& session);
    // Load raw source audio mix for Stage 1 Beat & Trim preview.
    void load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid);
    // Fast (< 0.5 ms) MIDI-only schedule hot-swap when notes, sliders, or GM programs change.
    void update_midi_schedule(const PipelineSession& session);
    // Fast (< 0.05 ms) live update of per-stem silenced time ranges during Stage 2/3 auditioning.
    void update_silence_regions(const std::array<std::vector<TimeRange>, kNumStems>& regions);
    // Fast (< 0.05 ms) update of beat/downbeat click marks for the built-in metronome.
    void update_beat_grid(const BeatGrid& beat_grid);
    // Instant atomic per-track Mute/Solo/Gain update.
    void sync_track_mixers(const std::array<TrackMixerState, kNumStems>& mixers);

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
    void   seek_seconds(double time_sec);
    double position_seconds() const;
    double duration_seconds() const;

    void set_loop(bool enabled, double start_sec, double end_sec);
    bool loop_enabled() const { return loop_enabled_.load(std::memory_order_acquire); }

    // Independent bus volume controls (Original Audio Stems vs. SoundFont MIDI)
    void  set_audio_volume(float vol);
    float audio_volume() const { return audio_volume_.load(std::memory_order_relaxed); }
    void  set_midi_volume(float vol);
    float midi_volume() const { return midi_volume_.load(std::memory_order_relaxed); }
    void  set_audio_muted(bool muted) { audio_muted_.store(muted, std::memory_order_relaxed); }
    bool  audio_muted() const { return audio_muted_.load(std::memory_order_relaxed); }
    void  set_midi_muted(bool muted) { midi_muted_.store(muted, std::memory_order_relaxed); }
    bool  midi_muted() const { return midi_muted_.load(std::memory_order_relaxed); }

    // Legacy compatibility helper: sets audio_volume = (1 - alpha), midi_volume = alpha
    void  set_ab_crossfade(float alpha);
    float ab_crossfade() const { return ab_crossfade_.load(std::memory_order_relaxed); }

    // Optional real-time SoundFont preview timing offset in ms (negative = trigger MIDI earlier)
    void  set_midi_sync_offset_ms(float ms) { midi_sync_offset_ms_.store(std::clamp(ms, -120.0f, 120.0f), std::memory_order_relaxed); }
    float midi_sync_offset_ms() const { return midi_sync_offset_ms_.load(std::memory_order_relaxed); }

    void  set_master_gain(float gain);
    float master_gain() const { return master_gain_.load(std::memory_order_relaxed); }

    // Lock-free SPSC Piano Roll interactive note auditioning
    void trigger_audition_note_on(StemKind stem, int gm_program, int pitch, int velocity = 100);
    void trigger_audition_note_off(StemKind stem, int pitch);
    void stop_all_audition_notes();

    // Core sample-accurate stereo mixer (called by miniaudio thread OR directly in unit tests).
    void render_frames(float* out_interleaved_lr, uint32_t frame_count);

private:
    struct AtomicTrackMixer {
        std::atomic<bool>  audio_mute{false};
        std::atomic<bool>  audio_solo{false};
        std::atomic<float> audio_gain{1.0f};
        std::atomic<bool>  midi_mute{false};
        std::atomic<bool>  midi_solo{false};
        std::atomic<float> midi_gain{1.0f};
    };

    struct FrameRange {
        uint64_t f0 = 0;
        uint64_t f1 = 0;
    };
    struct ClickMark {
        uint64_t frame       = 0;
        bool     is_downbeat = false;
    };

    using StemsAudioArray    = std::array<StereoBuffer, kNumStems>;
    using SilenceFramesArray = std::array<std::vector<FrameRange>, kNumStems>;
    using ClickMarksVec      = std::vector<ClickMark>;

    void garbage_collect_retired_on_ui_thread();
    void drain_audition_queue_on_audio_thread(tsf* synth);
    void apply_channel_programs_on_audio_thread(tsf* synth, const PlaybackSchedule& sched);
    void sync_channel_volumes_on_audio_thread(tsf* synth, const PlaybackSchedule& sched, bool any_midi_solo);

    int                   sample_rate_ = 44100;
    std::filesystem::path sf2_path_;
    std::string           last_device_error_;

    // TinySoundFont instance (accessed exclusively by render_frames when device is active,
    // or protected during cold SoundFont reload when device is stopped/swapped).
    tsf*              tsf_              = nullptr;
    std::atomic<tsf*> pending_tsf_swap_{nullptr};
    std::vector<tsf*> retired_tsf_;
    std::atomic<bool> soundfont_loaded_{false};

    std::unique_ptr<ma_device> device_;
    std::atomic<bool>          device_running_{false};

    // Transport atomics
    std::atomic<bool>     playing_{false};
    std::atomic<uint64_t> transport_frame_{0};
    std::atomic<uint64_t> total_frames_{0};
    std::atomic<uint64_t> seek_generation_{1};
    std::atomic<bool>     loop_enabled_{false};
    std::atomic<uint64_t> loop_start_frame_{0};
    std::atomic<uint64_t> loop_end_frame_{0};
    std::atomic<float>    audio_volume_{1.0f};
    std::atomic<float>    midi_volume_{1.0f};
    std::atomic<bool>     audio_muted_{false};
    std::atomic<bool>     midi_muted_{false};
    std::atomic<float>    ab_crossfade_{0.50f};
    std::atomic<float>    midi_sync_offset_ms_{0.0f};
    std::atomic<float>    master_gain_{0.90f};
    std::atomic<bool>     metronome_enabled_{false};
    std::atomic<float>    metronome_volume_{1.20f};
    std::atomic<bool>     source_preview_mode_{false};

    std::array<AtomicTrackMixer, kNumStems> mixers_;

    // Lock-free try_lock handoff for stems PCM, source mix, silence masks, click marks & MIDI schedule
    std::mutex                                           handoff_mutex_;
    std::shared_ptr<const StereoBuffer>                  staged_source_;
    std::shared_ptr<const StemsAudioArray>               staged_stems_;
    std::shared_ptr<const PlaybackSchedule>              staged_schedule_;
    std::shared_ptr<const SilenceFramesArray>            staged_silences_;
    std::shared_ptr<const ClickMarksVec>                 staged_clicks_;
    std::atomic<uint64_t>                                staged_version_{0};
    std::vector<std::shared_ptr<const StereoBuffer>>     retired_sources_;
    std::vector<std::shared_ptr<const StemsAudioArray>>  retired_stems_;
    std::vector<std::shared_ptr<const PlaybackSchedule>> retired_schedules_;
    std::vector<std::shared_ptr<const SilenceFramesArray>> retired_silences_;
    std::vector<std::shared_ptr<const ClickMarksVec>>    retired_clicks_;

    // Audio-thread local state
    std::shared_ptr<const StereoBuffer>       active_source_;
    std::shared_ptr<const StemsAudioArray>    active_stems_;
    std::shared_ptr<const PlaybackSchedule>   active_schedule_;
    std::shared_ptr<const SilenceFramesArray> active_silences_;
    std::shared_ptr<const ClickMarksVec>      active_clicks_;
    uint64_t                                  active_version_  = 0;
    uint64_t                                  active_seek_gen_ = 0;
    size_t                                    event_cursor_    = 0;
    size_t                                    click_cursor_    = 0;
    int                                       click_rem_       = 0;
    int                                       click_len_       = 1;
    double                                    click_phase_     = 0.0;
    double                                    click_freq_      = 880.0;
    std::array<int, kNumStems>                applied_programs_{};

    // Lock-free SPSC ring buffer for Piano Roll note auditioning
    static constexpr uint32_t                     kAuditionCapacity = 256;
    std::array<AuditionEvent, kAuditionCapacity>  audition_ring_{};
    std::atomic<uint32_t>                         audition_write_{0};
    std::atomic<uint32_t>                         audition_read_{0};
};

// Standard 128 General MIDI Program Names (1-indexed display friendly)
const std::array<const char*, 128>& gm_program_names();
// General MIDI Channel 10 Drum Key Names (for pitches 35..81, nullptr otherwise)
const char* gm_drum_key_name(int midi_pitch);

} // namespace midifier
