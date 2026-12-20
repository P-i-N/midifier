#pragma once

#include "core/pipeline.hpp"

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

    // Bind full stem audio + MIDI schedule from a PipelineSession.
    void load_session(const PipelineSession& session);
    // Fast (< 0.5 ms) MIDI-only schedule hot-swap when notes, sliders, or GM programs change.
    void update_midi_schedule(const PipelineSession& session);
    // Instant atomic per-track Mute/Solo/Gain update.
    void sync_track_mixers(const std::array<TrackMixerState, kNumStems>& mixers);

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

    // 0.0f = 100% Audio Stems, 0.5f = 50/50 Blend, 1.0f = 100% SoundFont MIDI
    void  set_ab_crossfade(float alpha);
    float ab_crossfade() const { return ab_crossfade_.load(std::memory_order_relaxed); }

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

    using StemsAudioArray = std::array<StereoBuffer, kNumStems>;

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
    std::atomic<float>    ab_crossfade_{0.50f};
    std::atomic<float>    master_gain_{0.90f};

    std::array<AtomicTrackMixer, kNumStems> mixers_;

    // Lock-free try_lock handoff for stems PCM & compiled MIDI schedule (zero audio-thread deallocations)
    std::mutex                                         handoff_mutex_;
    std::shared_ptr<const StemsAudioArray>             staged_stems_;
    std::shared_ptr<const PlaybackSchedule>            staged_schedule_;
    std::atomic<uint64_t>                              staged_version_{0};
    std::vector<std::shared_ptr<const StemsAudioArray>>  retired_stems_;
    std::vector<std::shared_ptr<const PlaybackSchedule>> retired_schedules_;

    // Audio-thread local state
    std::shared_ptr<const StemsAudioArray>  active_stems_;
    std::shared_ptr<const PlaybackSchedule> active_schedule_;
    uint64_t                                active_version_  = 0;
    uint64_t                                active_seek_gen_ = 0;
    size_t                                  event_cursor_    = 0;
    std::array<int, kNumStems>              applied_programs_{};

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
