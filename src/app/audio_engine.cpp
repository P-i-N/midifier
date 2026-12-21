#define TSF_IMPLEMENTATION
#include "tinysoundfont/tsf.h"

#include "miniaudio/miniaudio.h"

#include "app/audio_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace midifier {

namespace {

void ma_audio_callback(ma_device* pDevice, void* pOutput, const void* /*pInput*/, ma_uint32 frameCount) {
    auto* engine = static_cast<AudioEngine*>(pDevice->pUserData);
    if (!engine || !pOutput) return;
    engine->render_frames(static_cast<float*>(pOutput), static_cast<uint32_t>(frameCount));
}

// Acoustic attack-lead compensation (seconds) for TimGM6mb / General MIDI SoundFont preview
// so slow-attack synth patches (Strings, Choir, Pads) peak dead-on with the original audio stems.
double preset_attack_lead_sec(uint8_t ch, int gm_program) {
    if (ch == 9) return 0.0; // Percussion hits are immediate
    if (gm_program >= 48 && gm_program <= 51) return 0.055; // Strings ensembles
    if (gm_program >= 52 && gm_program <= 55) return 0.050; // Choir / Voice pads
    if (gm_program >= 88 && gm_program <= 95) return 0.045; // Synth pads
    if (gm_program >= 56 && gm_program <= 79) return 0.012; // Brass / Woodwinds
    return 0.008;                                           // Piano / Guitar / Bass / Keys ramp
}

std::shared_ptr<PlaybackSchedule> compile_schedule(
    const PipelineSession& session,
    int                    target_sr,
    double                 user_sync_offset_sec = 0.0) {
    auto sched          = std::make_shared<PlaybackSchedule>();
    sched->sample_rate  = target_sr;
    uint64_t max_frames = static_cast<uint64_t>(std::llround(std::max(0.0, session.duration_sec) * target_sr));
    for (const auto& st : session.stems_audio) {
        max_frames = std::max<uint64_t>(max_frames, st.num_frames());
    }

    for (int s = 0; s < kNumStems; ++s) {
        const auto idx            = static_cast<size_t>(s);
        sched->gm_programs[idx]   = std::clamp(session.track_gm_programs[idx], 0, 127);
        sched->pb_ranges[idx]     = kStemRouting[idx].pitch_bend_range_semitones;
        sched->track_gated[idx]   = (idx < session.tracks.size()) ? session.tracks[idx].gated : true;
    }

    for (const auto& trk : session.tracks) {
        const auto s_idx = static_cast<uint8_t>(trk.stem);
        sched->gm_programs[s_idx] = std::clamp(trk.gm_program, 0, 127);
        sched->pb_ranges[s_idx]   = std::max(1, trk.pitch_bend_range_semitones);
        sched->track_gated[s_idx] = trk.gated;
        if (trk.gated) continue;

        const uint8_t ch          = static_cast<uint8_t>(std::clamp(trk.midi_channel, 0, 15));
        const double  atk_lead    = preset_attack_lead_sec(ch, sched->gm_programs[s_idx]);
        const double  note_shift  = user_sync_offset_sec - atk_lead;
        for (const auto& n : trk.notes) {
            if (n.offset_sec <= n.onset_sec) continue;
            const double t_on  = std::max(0.0, n.onset_sec + note_shift);
            const double t_off = std::max(t_on + 0.01, n.offset_sec + user_sync_offset_sec);
            const uint64_t f_on = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(t_on * target_sr)));
            const uint64_t f_off =
                std::max<uint64_t>(f_on + 1, static_cast<uint64_t>(std::llround(t_off * target_sr)));
            max_frames = std::max<uint64_t>(max_frames, f_off + static_cast<uint64_t>(target_sr / 4));

            const uint8_t key = static_cast<uint8_t>(std::clamp(n.pitch, 0, 127));
            const uint8_t vel = static_cast<uint8_t>(std::clamp(n.velocity, 1, 127));
            sched->events.push_back({f_on, s_idx, ch, ScheduledMidiEvent::Kind::NoteOn, key, vel, 8192});
            sched->events.push_back({f_off, s_idx, ch, ScheduledMidiEvent::Kind::NoteOff, key, 0, 8192});
        }

        const double range_st = static_cast<double>(std::max(1, trk.pitch_bend_range_semitones));
        for (const auto& pb : trk.pitch_bends) {
            const uint64_t f_pb = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(pb.time_sec * target_sr)));
            const double norm   = std::clamp(static_cast<double>(pb.semitones) / range_st, -1.0, 1.0);
            const int wheel     = std::clamp(static_cast<int>(std::llround(8192.0 + norm * 8191.0)), 0, 16383);
            sched->events.push_back(
                {f_pb, s_idx, ch, ScheduledMidiEvent::Kind::PitchWheel, 0, 0, static_cast<uint16_t>(wheel)});
        }

        for (const auto& su : trk.sustains) {
            const uint64_t f_su = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(su.time_sec * target_sr)));
            const uint8_t val   = static_cast<uint8_t>(std::clamp(su.value, 0, 127));
            sched->events.push_back({f_su, s_idx, ch, ScheduledMidiEvent::Kind::Sustain, 0, val, 8192});
        }
    }

    std::sort(sched->events.begin(), sched->events.end(), [](const ScheduledMidiEvent& a, const ScheduledMidiEvent& b) {
        if (a.frame != b.frame) return a.frame < b.frame;
        return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind); // NoteOff before NoteOn on identical sample
    });

    sched->total_frames = max_frames;
    return sched;
}

size_t lower_bound_event_index(const std::vector<ScheduledMidiEvent>& events, uint64_t target_frame) {
    auto it = std::lower_bound(
        events.begin(),
        events.end(),
        target_frame,
        [](const ScheduledMidiEvent& ev, uint64_t f) { return ev.frame < f; });
    return static_cast<size_t>(std::distance(events.begin(), it));
}

template <typename ClickMarkT>
std::shared_ptr<std::vector<ClickMarkT>> compile_click_marks(const BeatGrid& grid, int sample_rate) {
    auto out = std::make_shared<std::vector<ClickMarkT>>();
    if (sample_rate <= 0 || grid.beats_sec.empty()) return out;
    out->reserve(grid.beats_sec.size());
    for (double bt : grid.beats_sec) {
        if (bt < -1e-4) continue;
        bool is_db = false;
        for (double dbt : grid.downbeats_sec) {
            if (std::abs(dbt - bt) <= 0.045) {
                is_db = true;
                break;
            }
        }
        const uint64_t fr = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(std::max(0.0, bt) * sample_rate)));
        out->push_back(ClickMarkT{fr, is_db});
    }
    std::sort(out->begin(), out->end(), [](const ClickMarkT& a, const ClickMarkT& b) {
        return a.frame < b.frame;
    });
    return out;
}

template <typename ClickMarkT>
size_t lower_bound_click_index(const std::vector<ClickMarkT>& marks, uint64_t target_frame) {
    auto it = std::lower_bound(
        marks.begin(),
        marks.end(),
        target_frame,
        [](const ClickMarkT& m, uint64_t f) { return m.frame < f; });
    return static_cast<size_t>(std::distance(marks.begin(), it));
}

template <typename FrameRangeT>
std::shared_ptr<std::array<std::vector<FrameRangeT>, kNumStems>> compile_silence_frames(
    const std::array<std::vector<TimeRange>, kNumStems>& regions,
    int                                                  sample_rate) {
    auto out = std::make_shared<std::array<std::vector<FrameRangeT>, kNumStems>>();
    if (sample_rate <= 0) return out;
    for (int s = 0; s < kNumStems; ++s) {
        auto& dst = (*out)[static_cast<size_t>(s)];
        for (const auto& r : regions[static_cast<size_t>(s)]) {
            if (r.end_sec <= r.start_sec) continue;
            const uint64_t f0 = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(r.start_sec * sample_rate)));
            const uint64_t f1 = static_cast<uint64_t>(std::max<int64_t>(
                static_cast<int64_t>(f0), std::llround(r.end_sec * sample_rate)));
            if (f1 > f0) dst.push_back(FrameRangeT{f0, f1});
        }
    }
    return out;
}

template <typename FrameRangeT>
float silence_envelope_at(uint64_t frame, const std::vector<FrameRangeT>& ranges, uint64_t fade_frames) {
    for (const auto& r : ranges) {
        if (frame < r.f0) return 1.0f;
        if (frame < r.f1) {
            const uint64_t len   = r.f1 - r.f0;
            const uint64_t f_eff = std::min(fade_frames, len / 2);
            if (f_eff > 0 && frame < r.f0 + f_eff) {
                return 1.0f - static_cast<float>(frame - r.f0 + 1) / static_cast<float>(f_eff + 1);
            }
            if (f_eff > 0 && frame + f_eff >= r.f1) {
                return static_cast<float>(frame - (r.f1 - f_eff) + 1) / static_cast<float>(f_eff + 1);
            }
            return 0.0f;
        }
    }
    return 1.0f;
}

} // namespace

AudioEngine::AudioEngine(int sample_rate) : sample_rate_(sample_rate) {
    applied_programs_.fill(-1);
}

AudioEngine::~AudioEngine() {
    stop_device();
    if (tsf* pending = pending_tsf_swap_.exchange(nullptr)) {
        tsf_close(pending);
    }
    if (tsf_) {
        tsf_close(tsf_);
        tsf_ = nullptr;
    }
    for (tsf* old : retired_tsf_) {
        if (old) tsf_close(old);
    }
    retired_tsf_.clear();
}

bool AudioEngine::load_soundfont(const std::filesystem::path& sf2_path) {
    if (sf2_path.empty() || !std::filesystem::is_regular_file(sf2_path)) {
        return false;
    }
    const std::string p_str = sf2_path.string();
    tsf* loaded             = tsf_load_filename(p_str.c_str());
    if (!loaded) {
        return false;
    }

    tsf_set_output(loaded, TSF_STEREO_INTERLEAVED, sample_rate_, 0.0f);
    tsf_set_max_voices(loaded, 256);
    for (int ch = 0; ch < 16; ++ch) {
        tsf_channel_set_presetnumber(loaded, ch, 0, ch == 9 ? 1 : 0);
        tsf_channel_set_pitchrange(loaded, ch, 2.0f);
        tsf_channel_set_volume(loaded, ch, 1.0f);
    }

    sf2_path_ = sf2_path;
    if (device_running_.load(std::memory_order_acquire)) {
        if (tsf* prev_unconsumed = pending_tsf_swap_.exchange(loaded, std::memory_order_acq_rel)) {
            tsf_close(prev_unconsumed);
        }
    } else {
        if (tsf_) tsf_close(tsf_);
        tsf_ = loaded;
        applied_programs_.fill(-1);
    }
    soundfont_loaded_.store(true, std::memory_order_release);
    return true;
}

bool AudioEngine::start_device() {
    if (device_running_.load(std::memory_order_acquire)) {
        return true;
    }

    auto dev          = std::make_unique<ma_device>();
    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format   = ma_format_f32;
    cfg.playback.channels = 2;
    cfg.sampleRate        = static_cast<ma_uint32>(sample_rate_);
    cfg.periodSizeInFrames = 512;
    cfg.dataCallback      = ma_audio_callback;
    cfg.pUserData         = this;

    if (ma_device_init(nullptr, &cfg, dev.get()) != MA_SUCCESS) {
        last_device_error_ = "Failed to initialize miniaudio playback device";
        return false;
    }
    if (ma_device_start(dev.get()) != MA_SUCCESS) {
        ma_device_uninit(dev.get());
        last_device_error_ = "Failed to start miniaudio playback device";
        return false;
    }

    device_ = std::move(dev);
    last_device_error_.clear();
    device_running_.store(true, std::memory_order_release);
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
    std::erase_if(retired_sources_, [](const auto& sp) { return sp.use_count() <= 1; });
    std::erase_if(retired_stems_, [](const auto& sp) { return sp.use_count() <= 1; });
    std::erase_if(retired_schedules_, [](const auto& sp) { return sp.use_count() <= 1; });
    std::erase_if(retired_silences_, [](const auto& sp) { return sp.use_count() <= 1; });
    std::erase_if(retired_clicks_, [](const auto& sp) { return sp.use_count() <= 1; });
}

void AudioEngine::load_source_audio(const StereoBuffer& source_audio, const BeatGrid& beat_grid) {
    auto src_copy = std::make_shared<StereoBuffer>(source_audio);
    auto clicks   = compile_click_marks<ClickMark>(beat_grid, sample_rate_);
    const uint64_t frames = static_cast<uint64_t>(source_audio.num_frames());

    source_preview_mode_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_source_) retired_sources_.push_back(std::move(staged_source_));
        if (staged_clicks_) retired_clicks_.push_back(std::move(staged_clicks_));
        staged_source_ = std::move(src_copy);
        staged_clicks_ = std::move(clicks);
        total_frames_.store(frames, std::memory_order_release);
        staged_version_.fetch_add(1, std::memory_order_acq_rel);
    }
    garbage_collect_retired_on_ui_thread();
    seek_seconds(0.0);
}

void AudioEngine::load_session(const PipelineSession& session) {
    bool any_stem_audio = false;
    for (const auto& st : session.stems_audio) {
        if (!st.empty()) {
            any_stem_audio = true;
            break;
        }
    }

    if (session.workflow_stage == WorkflowStage::BeatSetup || (!any_stem_audio && !session.source_audio.empty())) {
        const BeatGrid& g = session.source_beat_grid.beats_sec.empty() ? session.beat_grid : session.source_beat_grid;
        load_source_audio(session.source_audio, g);
        return;
    }

    auto stems_copy = std::make_shared<StemsAudioArray>(session.stems_audio);
    auto sched      = compile_schedule(session, sample_rate_, static_cast<double>(midi_sync_offset_ms_.load(std::memory_order_relaxed)) / 1000.0);
    auto silences   = compile_silence_frames<FrameRange>(session.stem_silence_regions, sample_rate_);
    auto clicks     = compile_click_marks<ClickMark>(session.beat_grid, sample_rate_);
    sync_track_mixers(session.track_mixer);

    source_preview_mode_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_stems_) retired_stems_.push_back(std::move(staged_stems_));
        if (staged_schedule_) retired_schedules_.push_back(std::move(staged_schedule_));
        if (staged_silences_) retired_silences_.push_back(std::move(staged_silences_));
        if (staged_clicks_) retired_clicks_.push_back(std::move(staged_clicks_));
        staged_stems_    = std::move(stems_copy);
        staged_silences_ = std::move(silences);
        staged_clicks_   = std::move(clicks);
        total_frames_.store(sched->total_frames, std::memory_order_release);
        staged_schedule_ = std::move(sched);
        staged_version_.fetch_add(1, std::memory_order_acq_rel);
    }
    garbage_collect_retired_on_ui_thread();
    seek_seconds(0.0);
}

void AudioEngine::update_silence_regions(const std::array<std::vector<TimeRange>, kNumStems>& regions) {
    auto silences = compile_silence_frames<FrameRange>(regions, sample_rate_);
    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_silences_) retired_silences_.push_back(std::move(staged_silences_));
        staged_silences_ = std::move(silences);
        staged_version_.fetch_add(1, std::memory_order_acq_rel);
    }
    garbage_collect_retired_on_ui_thread();
}

void AudioEngine::update_beat_grid(const BeatGrid& beat_grid) {
    auto clicks = compile_click_marks<ClickMark>(beat_grid, sample_rate_);
    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_clicks_) retired_clicks_.push_back(std::move(staged_clicks_));
        staged_clicks_ = std::move(clicks);
        staged_version_.fetch_add(1, std::memory_order_acq_rel);
    }
    garbage_collect_retired_on_ui_thread();
}

void AudioEngine::update_midi_schedule(const PipelineSession& session) {
    auto sched = compile_schedule(session, sample_rate_, static_cast<double>(midi_sync_offset_ms_.load(std::memory_order_relaxed)) / 1000.0);
    sync_track_mixers(session.track_mixer);

    {
        std::lock_guard<std::mutex> lk(handoff_mutex_);
        if (staged_schedule_) retired_schedules_.push_back(std::move(staged_schedule_));
        total_frames_.store(sched->total_frames, std::memory_order_release);
        staged_schedule_ = std::move(sched);
        staged_version_.fetch_add(1, std::memory_order_acq_rel);
    }
    garbage_collect_retired_on_ui_thread();
}

void AudioEngine::sync_track_mixers(const std::array<TrackMixerState, kNumStems>& mixers) {
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        mixers_[idx].audio_mute.store(mixers[idx].audio_mute, std::memory_order_relaxed);
        mixers_[idx].audio_solo.store(mixers[idx].audio_solo, std::memory_order_relaxed);
        mixers_[idx].audio_gain.store(mixers[idx].audio_gain, std::memory_order_relaxed);
        mixers_[idx].midi_mute.store(mixers[idx].midi_mute, std::memory_order_relaxed);
        mixers_[idx].midi_solo.store(mixers[idx].midi_solo, std::memory_order_relaxed);
        mixers_[idx].midi_gain.store(mixers[idx].midi_gain, std::memory_order_relaxed);
    }
}

void AudioEngine::play() {
    if (total_frames_.load(std::memory_order_acquire) > 0 &&
        transport_frame_.load(std::memory_order_acquire) >= total_frames_.load(std::memory_order_acquire)) {
        seek_seconds(0.0);
    }
    playing_.store(true, std::memory_order_release);
}

void AudioEngine::pause() {
    playing_.store(false, std::memory_order_release);
    seek_generation_.fetch_add(1, std::memory_order_acq_rel);
}

void AudioEngine::stop() {
    playing_.store(false, std::memory_order_release);
    transport_frame_.store(0, std::memory_order_release);
    seek_generation_.fetch_add(1, std::memory_order_acq_rel);
}

void AudioEngine::toggle_play_pause() {
    if (is_playing()) {
        pause();
    } else {
        play();
    }
}

void AudioEngine::seek_seconds(double time_sec) {
    const uint64_t tot = total_frames_.load(std::memory_order_acquire);
    uint64_t target    = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(time_sec * sample_rate_)));
    if (tot > 0 && target > tot) target = tot;
    transport_frame_.store(target, std::memory_order_release);
    seek_generation_.fetch_add(1, std::memory_order_acq_rel);
}

double AudioEngine::position_seconds() const {
    return static_cast<double>(transport_frame_.load(std::memory_order_acquire)) / static_cast<double>(sample_rate_);
}

double AudioEngine::duration_seconds() const {
    return static_cast<double>(total_frames_.load(std::memory_order_acquire)) / static_cast<double>(sample_rate_);
}

void AudioEngine::set_loop(bool enabled, double start_sec, double end_sec) {
    const uint64_t s = static_cast<uint64_t>(std::max<int64_t>(0, std::llround(start_sec * sample_rate_)));
    const uint64_t e = static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(s + sample_rate_ / 4),
                                                               std::llround(end_sec * sample_rate_)));
    loop_start_frame_.store(s, std::memory_order_relaxed);
    loop_end_frame_.store(e, std::memory_order_relaxed);
    loop_enabled_.store(enabled, std::memory_order_release);
}

void AudioEngine::set_audio_volume(float vol) {
    audio_volume_.store(std::clamp(vol, 0.0f, 1.5f), std::memory_order_relaxed);
}

void AudioEngine::set_midi_volume(float vol) {
    midi_volume_.store(std::clamp(vol, 0.0f, 1.5f), std::memory_order_relaxed);
}

void AudioEngine::set_ab_crossfade(float alpha) {
    const float a = std::clamp(alpha, 0.0f, 1.0f);
    ab_crossfade_.store(a, std::memory_order_relaxed);
    audio_volume_.store(1.0f - a, std::memory_order_relaxed);
    midi_volume_.store(a, std::memory_order_relaxed);
}

void AudioEngine::set_master_gain(float gain) {
    master_gain_.store(std::clamp(gain, 0.0f, 2.0f), std::memory_order_relaxed);
}

void AudioEngine::trigger_audition_note_on(StemKind stem, int gm_program, int pitch, int velocity) {
    const uint32_t w    = audition_write_.load(std::memory_order_relaxed);
    const uint32_t next = (w + 1) % kAuditionCapacity;
    if (next == audition_read_.load(std::memory_order_acquire)) return; // full

    const uint8_t ch = static_cast<uint8_t>(std::clamp(stem_spec(stem).midi_channel, 0, 15));
    audition_ring_[w] = AuditionEvent{
        AuditionEvent::Kind::NoteOn,
        ch,
        static_cast<uint8_t>(std::clamp(gm_program, 0, 127)),
        static_cast<uint8_t>(std::clamp(pitch, 0, 127)),
        static_cast<uint8_t>(std::clamp(velocity, 1, 127)),
    };
    audition_write_.store(next, std::memory_order_release);
}

void AudioEngine::trigger_audition_note_off(StemKind stem, int pitch) {
    const uint32_t w    = audition_write_.load(std::memory_order_relaxed);
    const uint32_t next = (w + 1) % kAuditionCapacity;
    if (next == audition_read_.load(std::memory_order_acquire)) return;

    const uint8_t ch = static_cast<uint8_t>(std::clamp(stem_spec(stem).midi_channel, 0, 15));
    audition_ring_[w] = AuditionEvent{
        AuditionEvent::Kind::NoteOff,
        ch,
        0,
        static_cast<uint8_t>(std::clamp(pitch, 0, 127)),
        0,
    };
    audition_write_.store(next, std::memory_order_release);
}

void AudioEngine::stop_all_audition_notes() {
    const uint32_t w    = audition_write_.load(std::memory_order_relaxed);
    const uint32_t next = (w + 1) % kAuditionCapacity;
    if (next == audition_read_.load(std::memory_order_acquire)) return;

    audition_ring_[w] = AuditionEvent{AuditionEvent::Kind::AllNotesOff, 0, 0, 0, 0};
    audition_write_.store(next, std::memory_order_release);
}

void AudioEngine::drain_audition_queue_on_audio_thread(tsf* synth) {
    uint32_t r          = audition_read_.load(std::memory_order_relaxed);
    const uint32_t w    = audition_write_.load(std::memory_order_acquire);
    while (r != w) {
        const AuditionEvent ev = audition_ring_[r];
        r                      = (r + 1) % kAuditionCapacity;
        if (!synth) continue;
        if (ev.kind == AuditionEvent::Kind::NoteOn) {
            tsf_channel_set_presetnumber(synth, ev.channel, ev.gm_program, ev.channel == 9 ? 1 : 0);
            tsf_channel_set_volume(synth, ev.channel, 1.0f);
            tsf_channel_note_on(synth, ev.channel, ev.pitch, static_cast<float>(ev.velocity) / 127.0f);
        } else if (ev.kind == AuditionEvent::Kind::NoteOff) {
            tsf_channel_note_off(synth, ev.channel, ev.pitch);
        } else if (ev.kind == AuditionEvent::Kind::AllNotesOff) {
            tsf_note_off_all(synth);
        }
    }
    audition_read_.store(r, std::memory_order_release);
}

void AudioEngine::apply_channel_programs_on_audio_thread(tsf* synth, const PlaybackSchedule& sched) {
    if (!synth) return;
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx   = static_cast<size_t>(s);
        const int prog   = sched.gm_programs[idx];
        const int ch     = kStemRouting[idx].midi_channel;
        if (applied_programs_[idx] != prog) {
            tsf_channel_set_presetnumber(synth, ch, prog, ch == 9 ? 1 : 0);
            tsf_channel_set_pitchrange(synth, ch, static_cast<float>(std::max(1, sched.pb_ranges[idx])));
            applied_programs_[idx] = prog;
        }
    }
}

void AudioEngine::sync_channel_volumes_on_audio_thread(tsf* synth, const PlaybackSchedule& sched, bool any_midi_solo) {
    if (!synth) return;
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx     = static_cast<size_t>(s);
        const int ch       = kStemRouting[idx].midi_channel;
        const bool m_mute  = mixers_[idx].midi_mute.load(std::memory_order_relaxed);
        const bool m_solo  = mixers_[idx].midi_solo.load(std::memory_order_relaxed);
        const float m_gain = mixers_[idx].midi_gain.load(std::memory_order_relaxed);
        const bool active  = !sched.track_gated[idx] && !m_mute && (!any_midi_solo || m_solo);
        tsf_channel_set_volume(synth, ch, active ? std::clamp(m_gain, 0.0f, 2.0f) : 0.0f);
    }
}

void AudioEngine::render_frames(float* out_interleaved_lr, uint32_t frame_count) {
    if (!out_interleaved_lr || frame_count == 0) return;
    std::memset(out_interleaved_lr, 0, static_cast<size_t>(frame_count) * 2 * sizeof(float));

    // Adopt hot-swapped SoundFont if queued
    if (tsf* swapped = pending_tsf_swap_.exchange(nullptr, std::memory_order_acq_rel)) {
        if (tsf_) retired_tsf_.push_back(tsf_);
        tsf_ = swapped;
        applied_programs_.fill(-1);
    }

    // Adopt updated stems / source mix / silence masks / click marks / MIDI schedule without blocking
    const uint64_t latest_ver = staged_version_.load(std::memory_order_acquire);
    if (latest_ver != active_version_ && handoff_mutex_.try_lock()) {
        const bool schedule_changed = (active_schedule_ != staged_schedule_);
        const bool clicks_changed   = (active_clicks_ != staged_clicks_);
        active_source_   = staged_source_;
        active_stems_    = staged_stems_;
        active_schedule_ = staged_schedule_;
        active_silences_ = staged_silences_;
        active_clicks_   = staged_clicks_;
        active_version_  = latest_ver;
        handoff_mutex_.unlock();

        const uint64_t cur_pos = transport_frame_.load(std::memory_order_acquire);
        if (schedule_changed && active_schedule_) {
            applied_programs_.fill(-1);
            if (tsf_) tsf_note_off_all(tsf_);
            event_cursor_ = lower_bound_event_index(active_schedule_->events, cur_pos);
        }
        if (clicks_changed && active_clicks_) {
            click_cursor_ = lower_bound_click_index(*active_clicks_, cur_pos);
            click_rem_    = 0;
        }
    }

    // Handle seek / pause / stop all-notes-off transitions (zero-alloc on real-time audio thread)
    const uint64_t cur_seek_gen = seek_generation_.load(std::memory_order_acquire);
    if (cur_seek_gen != active_seek_gen_) {
        active_seek_gen_ = cur_seek_gen;
        if (tsf_) {
            tsf_note_off_all(tsf_);
            for (int ch = 0; ch < 16; ++ch) {
                tsf_channel_set_pitchwheel(tsf_, ch, 8192);
                tsf_channel_set_sustain(tsf_, ch, 0);
            }
        }
        const uint64_t cur_pos = transport_frame_.load(std::memory_order_acquire);
        if (active_schedule_) {
            event_cursor_ = lower_bound_event_index(active_schedule_->events, cur_pos);
        }
        if (active_clicks_) {
            click_cursor_ = lower_bound_click_index(*active_clicks_, cur_pos);
        }
        click_rem_ = 0;
    }

    // Always process interactive Piano Roll audition notes (even when paused!)
    drain_audition_queue_on_audio_thread(tsf_);

    const bool  is_play  = playing_.load(std::memory_order_acquire);
    const float master_g = master_gain_.load(std::memory_order_relaxed);
    const float audio_v  = audio_muted_.load(std::memory_order_relaxed) ? 0.0f : audio_volume_.load(std::memory_order_relaxed);
    const float midi_v   = midi_muted_.load(std::memory_order_relaxed) ? 0.0f : midi_volume_.load(std::memory_order_relaxed);
    const float audio_w  = audio_v * master_g;
    const float midi_w   = midi_v * master_g;

    if (!is_play) {
        // Render active audition voices when transport is paused
        if (tsf_ && tsf_active_voice_count(tsf_) > 0) {
            tsf_render_float(tsf_, out_interleaved_lr, static_cast<int>(frame_count), 0);
            for (uint32_t i = 0; i < frame_count * 2; ++i) {
                out_interleaved_lr[i] *= master_g;
            }
        }
        return;
    }

    bool any_audio_solo = false;
    bool any_midi_solo  = false;
    for (int s = 0; s < kNumStems; ++s) {
        if (mixers_[static_cast<size_t>(s)].audio_solo.load(std::memory_order_relaxed)) any_audio_solo = true;
        if (mixers_[static_cast<size_t>(s)].midi_solo.load(std::memory_order_relaxed)) any_midi_solo = true;
    }

    if (active_schedule_ && tsf_) {
        apply_channel_programs_on_audio_thread(tsf_, *active_schedule_);
        sync_channel_volumes_on_audio_thread(tsf_, *active_schedule_, any_midi_solo);
    }

    constexpr uint32_t kSubBlock = 64;
    std::array<float, kSubBlock * 2> midi_tmp{};

    uint64_t cur_frame       = transport_frame_.load(std::memory_order_acquire);
    const uint64_t tot_frame = total_frames_.load(std::memory_order_acquire);
    const bool loop_on       = loop_enabled_.load(std::memory_order_acquire);
    const uint64_t loop_s    = loop_start_frame_.load(std::memory_order_relaxed);
    const uint64_t loop_e    = loop_end_frame_.load(std::memory_order_relaxed);

    const bool src_mode  = source_preview_mode_.load(std::memory_order_acquire);
    const bool click_on  = metronome_enabled_.load(std::memory_order_acquire);
    const uint64_t sil_fade_frames = static_cast<uint64_t>(std::max(1, (sample_rate_ * 3) / 1000));

    uint32_t rendered = 0;
    while (rendered < frame_count) {
        if (tot_frame > 0 && cur_frame >= tot_frame) {
            if (loop_on && loop_e > loop_s) {
                cur_frame = loop_s;
                if (tsf_) tsf_note_off_all(tsf_);
                if (active_schedule_) event_cursor_ = lower_bound_event_index(active_schedule_->events, cur_frame);
                if (active_clicks_) click_cursor_ = lower_bound_click_index(*active_clicks_, cur_frame);
                click_rem_ = 0;
            } else {
                playing_.store(false, std::memory_order_release);
                if (tsf_) tsf_note_off_all(tsf_);
                break;
            }
        }

        uint32_t chunk = std::min<uint32_t>(kSubBlock, frame_count - rendered);
        if (loop_on && loop_e > loop_s && cur_frame < loop_e && (cur_frame + chunk) >= loop_e) {
            chunk = static_cast<uint32_t>(loop_e - cur_frame);
            if (chunk == 0) chunk = 1;
        }
        if (tot_frame > 0 && (cur_frame + chunk) > tot_frame) {
            chunk = static_cast<uint32_t>(tot_frame - cur_frame);
        }

        float* dst = out_interleaved_lr + static_cast<size_t>(rendered) * 2;

        if (src_mode) {
            // Stage 1: Raw source mix playback
            if (active_source_ && !active_source_->empty() && cur_frame < active_source_->num_frames() && audio_w > 1e-5f) {
                const uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(chunk, active_source_->num_frames() - cur_frame));
                const float* src_l   = active_source_->left.data() + cur_frame;
                const float* src_r   = (active_source_->right.size() == active_source_->left.size())
                                           ? (active_source_->right.data() + cur_frame)
                                           : src_l;
                for (uint32_t i = 0; i < avail; ++i) {
                    dst[i * 2]     += src_l[i] * audio_w;
                    dst[i * 2 + 1] += src_r[i] * audio_w;
                }
            }
        } else {
            // Stage 2 / Stage 3: Sample-accurate MIDI dispatch + Multi-stem Audio PCM + SoundFont MIDI
            // 1. Dispatch all MIDI events due at or before cur_frame, then split chunk at next upcoming event frame!
            if (active_schedule_ && tsf_) {
                const auto& evs = active_schedule_->events;
                while (event_cursor_ < evs.size() && evs[event_cursor_].frame <= cur_frame) {
                    const auto& ev = evs[event_cursor_++];
                    if (ev.frame + sample_rate_ < cur_frame) continue;
                    switch (ev.kind) {
                        case ScheduledMidiEvent::Kind::NoteOn: {
                            const auto s_idx  = static_cast<size_t>(ev.stem_index);
                            const bool m_mute = mixers_[s_idx].midi_mute.load(std::memory_order_relaxed);
                            const bool m_solo = mixers_[s_idx].midi_solo.load(std::memory_order_relaxed);
                            if (!m_mute && (!any_midi_solo || m_solo)) {
                                tsf_channel_note_on(
                                    tsf_, ev.channel, ev.key, static_cast<float>(ev.velocity) / 127.0f);
                            }
                            break;
                        }
                        case ScheduledMidiEvent::Kind::NoteOff:
                            tsf_channel_note_off(tsf_, ev.channel, ev.key);
                            break;
                        case ScheduledMidiEvent::Kind::PitchWheel:
                            tsf_channel_set_pitchwheel(tsf_, ev.channel, ev.pitch_wheel);
                            break;
                        case ScheduledMidiEvent::Kind::Sustain:
                            tsf_channel_set_sustain(tsf_, ev.channel, ev.velocity >= 64 ? 1 : 0);
                            break;
                    }
                }
                // Split sub-block at the exact sample of the next MIDI event for 0.02 ms sample accuracy!
                if (event_cursor_ < evs.size() && evs[event_cursor_].frame > cur_frame &&
                    evs[event_cursor_].frame < cur_frame + chunk) {
                    chunk = static_cast<uint32_t>(evs[event_cursor_].frame - cur_frame);
                }
            }

            // 2. Mix multi-stem Audio PCM for [cur_frame, block_end) with live silence-region masking
            if (active_stems_ && audio_w > 1e-5f) {
                for (int s = 0; s < kNumStems; ++s) {
                    const auto idx    = static_cast<size_t>(s);
                    const bool a_mute = mixers_[idx].audio_mute.load(std::memory_order_relaxed);
                    const bool a_solo = mixers_[idx].audio_solo.load(std::memory_order_relaxed);
                    if (a_mute || (any_audio_solo && !a_solo)) continue;

                    const auto& buf = (*active_stems_)[idx];
                    if (buf.empty() || cur_frame >= buf.num_frames()) continue;

                    const float g        = audio_w * mixers_[idx].audio_gain.load(std::memory_order_relaxed);
                    const uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(chunk, buf.num_frames() - cur_frame));
                    const float* src_l   = buf.left.data() + cur_frame;
                    const float* src_r   = (buf.right.size() == buf.left.size()) ? (buf.right.data() + cur_frame) : src_l;
                    const bool has_sil   = active_silences_ && !(*active_silences_)[idx].empty();
                    if (!has_sil) {
                        for (uint32_t i = 0; i < avail; ++i) {
                            dst[i * 2]     += src_l[i] * g;
                            dst[i * 2 + 1] += src_r[i] * g;
                        }
                    } else {
                        const auto& sil_vec = (*active_silences_)[idx];
                        for (uint32_t i = 0; i < avail; ++i) {
                            const float sg = g * silence_envelope_at(cur_frame + i, sil_vec, sil_fade_frames);
                            if (sg > 1e-6f) {
                                dst[i * 2]     += src_l[i] * sg;
                                dst[i * 2 + 1] += src_r[i] * sg;
                            }
                        }
                    }
                }
            }

            // 3. Render TinySoundFont MIDI sub-block and blend with Audio PCM
            if (tsf_) {
                tsf_render_float(tsf_, midi_tmp.data(), static_cast<int>(chunk), 0);
                if (midi_w > 1e-5f) {
                    for (uint32_t i = 0; i < chunk * 2; ++i) {
                        dst[i] += midi_tmp[i] * midi_w;
                    }
                }
            }
        }

        // 4. Optional Metronome Click Track (punchy woodblock ping with independent volume up to 250%)
        if (click_on && active_clicks_ && !active_clicks_->empty()) {
            const float click_vol = metronome_volume_.load(std::memory_order_relaxed);
            const auto& marks     = *active_clicks_;
            for (uint32_t i = 0; i < chunk; ++i) {
                const uint64_t f = cur_frame + i;
                while (click_cursor_ < marks.size() && marks[click_cursor_].frame < f) {
                    ++click_cursor_;
                }
                if (click_cursor_ < marks.size() && marks[click_cursor_].frame == f) {
                    const bool is_db = marks[click_cursor_].is_downbeat;
                    click_freq_      = is_db ? 1280.0 : 840.0;
                    click_len_       = std::max(1, (sample_rate_ * (is_db ? 24 : 16)) / 1000);
                    click_rem_       = click_len_;
                    click_phase_     = 0.0;
                    ++click_cursor_;
                }
                if (click_rem_ > 0) {
                    const float env   = static_cast<float>(click_rem_) / static_cast<float>(click_len_);
                    const float amp   = (click_freq_ > 1000.0 ? 0.62f : 0.42f) * env * env * click_vol * master_g;
                    const float tone  = static_cast<float>(std::sin(click_phase_) + 0.35 * std::sin(click_phase_ * 2.4));
                    const float s     = tone * amp;
                    dst[i * 2]       += s;
                    dst[i * 2 + 1]   += s;
                    click_phase_     += 2.0 * 3.14159265358979323846 * click_freq_ / static_cast<double>(sample_rate_);
                    --click_rem_;
                }
            }
        }

        cur_frame += chunk;
        rendered  += chunk;

        if (loop_on && loop_e > loop_s && cur_frame >= loop_e) {
            cur_frame = loop_s;
            if (tsf_) tsf_note_off_all(tsf_);
            if (active_schedule_) event_cursor_ = lower_bound_event_index(active_schedule_->events, cur_frame);
            if (active_clicks_) click_cursor_ = lower_bound_click_index(*active_clicks_, cur_frame);
            click_rem_ = 0;
        }
    }

    // Soft clip safety limiter on master bus
    for (uint32_t i = 0; i < frame_count * 2; ++i) {
        out_interleaved_lr[i] = std::clamp(out_interleaved_lr[i], -1.0f, 1.0f);
    }

    transport_frame_.store(cur_frame, std::memory_order_release);
}

const std::array<const char*, 128>& gm_program_names() {
    static const std::array<const char*, 128> kNames = {{
        "001 Acoustic Grand Piano",   "002 Bright Acoustic Piano",  "003 Electric Grand Piano",   "004 Honky-tonk Piano",
        "005 Electric Piano 1",       "006 Electric Piano 2",       "007 Harpsichord",            "008 Clavinet",
        "009 Celesta",                "010 Glockenspiel",           "011 Music Box",              "012 Vibraphone",
        "013 Marimba",                "014 Xylophone",              "015 Tubular Bells",          "016 Dulcimer",
        "017 Drawbar Organ",          "018 Percussive Organ",       "019 Rock Organ",             "020 Church Organ",
        "021 Reed Organ",             "022 Accordion",              "023 Harmonica",              "024 Tango Accordion",
        "025 Acoustic Guitar (nylon)","026 Acoustic Guitar (steel)","027 Electric Guitar (jazz)", "028 Electric Guitar (clean)",
        "029 Electric Guitar (muted)","030 Overdriven Guitar",      "031 Distortion Guitar",      "032 Guitar Harmonics",
        "033 Acoustic Bass",          "034 Electric Bass (finger)", "035 Electric Bass (pick)",   "036 Fretless Bass",
        "037 Slap Bass 1",            "038 Slap Bass 2",            "039 Synth Bass 1",           "040 Synth Bass 2",
        "041 Violin",                 "042 Viola",                  "043 Cello",                  "044 Contrabass",
        "045 Tremolo Strings",        "046 Pizzicato Strings",      "047 Orchestral Harp",        "048 Timpani",
        "049 String Ensemble 1",      "050 String Ensemble 2",      "051 Synth Strings 1",        "052 Synth Strings 2",
        "053 Choir Aahs",             "054 Voice Oohs",             "055 Synth Voice",            "056 Orchestra Hit",
        "057 Trumpet",                "058 Trombone",               "059 Tuba",                   "060 Muted Trumpet",
        "061 French Horn",            "062 Brass Section",          "063 Synth Brass 1",          "064 Synth Brass 2",
        "065 Soprano Sax",            "066 Alto Sax",               "067 Tenor Sax",              "068 Baritone Sax",
        "069 Oboe",                   "070 English Horn",           "071 Bassoon",                "072 Clarinet",
        "073 Piccolo",                "074 Flute",                  "075 Recorder",               "076 Pan Flute",
        "077 Blown Bottle",           "078 Shakuhachi",             "079 Whistle",                "080 Ocarina",
        "081 Lead 1 (square)",        "082 Lead 2 (sawtooth)",      "083 Lead 3 (calliope)",      "084 Lead 4 (chiff)",
        "085 Lead 5 (charang)",       "086 Lead 6 (voice)",         "087 Lead 7 (fifths)",        "088 Lead 8 (bass + lead)",
        "089 Pad 1 (new age)",        "090 Pad 2 (warm)",           "091 Pad 3 (polysynth)",      "092 Pad 4 (choir)",
        "093 Pad 5 (bowed)",          "094 Pad 6 (metallic)",       "095 Pad 7 (halo)",           "096 Pad 8 (sweep)",
        "097 FX 1 (rain)",            "098 FX 2 (soundtrack)",      "099 FX 3 (crystal)",         "100 FX 4 (atmosphere)",
        "101 FX 5 (brightness)",      "102 FX 6 (goblins)",         "103 FX 7 (echoes)",          "104 FX 8 (sci-fi)",
        "105 Sitar",                  "106 Banjo",                  "107 Shamisen",               "108 Koto",
        "109 Kalimba",                "110 Bag pipe",               "111 Fiddle",                 "112 Shanai",
        "113 Tinkle Bell",            "114 Agogo",                  "115 Steel Drums",            "116 Woodblock",
        "117 Taiko Drum",             "118 Melodic Tom",            "119 Synth Drum",             "120 Reverse Cymbal",
        "121 Guitar Fret Noise",      "122 Breath Noise",           "123 Seashore",               "124 Bird Tweet",
        "125 Telephone Ring",         "126 Helicopter",             "127 Applause",               "128 Gunshot",
    }};
    return kNames;
}

const char* gm_drum_key_name(int midi_pitch) {
    switch (midi_pitch) {
        case 35: return "35 Acoustic Bass Drum";
        case 36: return "36 Bass Drum 1 (Kick)";
        case 37: return "37 Side Stick";
        case 38: return "38 Acoustic Snare";
        case 39: return "39 Hand Clap";
        case 40: return "40 Electric Snare";
        case 41: return "41 Low Floor Tom";
        case 42: return "42 Closed Hi-Hat";
        case 43: return "43 High Floor Tom";
        case 44: return "44 Pedal Hi-Hat";
        case 45: return "45 Low Tom";
        case 46: return "46 Open Hi-Hat";
        case 47: return "47 Low-Mid Tom";
        case 48: return "48 Hi-Mid Tom";
        case 49: return "49 Crash Cymbal 1";
        case 50: return "50 High Tom";
        case 51: return "51 Ride Cymbal 1";
        case 52: return "52 Chinese Cymbal";
        case 53: return "53 Ride Bell";
        case 54: return "54 Tambourine";
        case 55: return "55 Splash Cymbal";
        case 56: return "56 Cowbell";
        case 57: return "57 Crash Cymbal 2";
        case 59: return "59 Ride Cymbal 2";
        default: return nullptr;
    }
}

} // namespace midifier
