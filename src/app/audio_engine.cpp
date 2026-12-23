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
    signalsmith::stretch::SignalsmithStretch<float> audition_stretch{1337};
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
    // Low-latency vocal-tuned stretcher dedicated to real-time Melodyne drag audition:
    // ~46 ms block / ~10.6 ms hop resolves F0 down to ~50 Hz with crisp instant pitch response!
    const int aud_blk = std::max(1024, static_cast<int>(std::llround(sample_rate_ * 0.046)));
    const int aud_hop = std::max(256,  static_cast<int>(std::llround(sample_rate_ * 0.0106)));
    impl_->audition_stretch.configure(2, aud_blk, aud_hop, false);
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
    PitchStemPtrArray pitch_ptrs{};
    for (int s = 0; s < kNumStems; ++s) {
        const size_t si = static_cast<size_t>(s);
        if (!session.pitch_edited_stems[si].empty()) {
            pitch_ptrs[si] = std::make_shared<StereoBuffer>(session.pitch_edited_stems[si]);
        }
    }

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
        if (staged_source_) retired_sources_.push_back(staged_source_);
        if (staged_stems_)  retired_stems_.push_back(staged_stems_);
        for (int s = 0; s < kNumStems; ++s) {
            if (staged_pitch_stems_[static_cast<size_t>(s)]) {
                retired_sources_.push_back(staged_pitch_stems_[static_cast<size_t>(s)]);
            }
        }
        if (staged_ducks_)  retired_ducks_.push_back(staged_ducks_);
        if (staged_clicks_) retired_clicks_.push_back(staged_clicks_);
        staged_source_      = std::move(src_sp);
        staged_stems_       = std::move(stems_sp);
        staged_pitch_stems_ = std::move(pitch_ptrs);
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
    PitchStemPtrArray ptrs{};
    for (int s = 0; s < kNumStems; ++s) {
        const size_t si = static_cast<size_t>(s);
        if (!edited[si].empty()) {
            ptrs[si] = std::make_shared<StereoBuffer>(edited[si]);
        }
    }
    std::lock_guard<std::mutex> lk(handoff_mutex_);
    for (int s = 0; s < kNumStems; ++s) {
        if (staged_pitch_stems_[static_cast<size_t>(s)]) {
            retired_sources_.push_back(staged_pitch_stems_[static_cast<size_t>(s)]);
        }
    }
    staged_pitch_stems_ = std::move(ptrs);
    staged_version_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::update_pitch_edited_stem(StemKind stem, const StereoBuffer& edited_buf) {
    auto sp = edited_buf.empty() ? std::shared_ptr<const StereoBuffer>{}
                                 : std::make_shared<StereoBuffer>(edited_buf);
    update_pitch_edited_stem_shared(stem, std::move(sp));
}

void AudioEngine::update_pitch_edited_stem_shared(StemKind stem, std::shared_ptr<const StereoBuffer> edited_sp) {
    garbage_collect_retired_on_ui_thread();
    const size_t si = static_cast<size_t>(stem);
    if (si >= kNumStems) return;
    std::lock_guard<std::mutex> lk(handoff_mutex_);
    if (staged_pitch_stems_[si]) {
        retired_sources_.push_back(staged_pitch_stems_[si]);
    }
    staged_pitch_stems_[si] = std::move(edited_sp);
    staged_version_.fetch_add(1, std::memory_order_release);
}

void AudioEngine::start_note_audition(
    NoteAuditionMode    mode,
    const StereoBuffer& clip,
    float               f0_hz,
    float               pitch_shift_semi,
    float               formant_shift_semi,
    bool                preserve_formants,
    float               stretch_ratio,
    float               gain) {
    if (mode == NoteAuditionMode::Off || clip.empty()) {
        stop_note_audition();
        return;
    }

    const int sr     = (clip.sample_rate > 0) ? clip.sample_rate : sample_rate_;
    const size_t n   = clip.num_frames();
    const bool has_r = (clip.right.size() == n);
    auto prepared    = std::make_shared<StereoBuffer>();
    prepared->sample_rate = sr;

    if (mode == NoteAuditionMode::SustainMiddle) {
        // Extract the steady vocal core in the middle of the note and bake a phase-aligned
        // overlap-crossfaded circular loop so pitch dragging sounds like one continuous held note!
        size_t s0 = 0;
        size_t s1 = n;
        const size_t min_core = static_cast<size_t>(sr * 0.090);
        if (n > min_core + static_cast<size_t>(sr * 0.040)) {
            const size_t trim_l = std::clamp<size_t>(static_cast<size_t>(n * 0.18),
                                                     static_cast<size_t>(sr * 0.012),
                                                     static_cast<size_t>(sr * 0.075));
            const size_t trim_r = std::clamp<size_t>(static_cast<size_t>(n * 0.18),
                                                     static_cast<size_t>(sr * 0.012),
                                                     static_cast<size_t>(sr * 0.075));
            if (n > trim_l + trim_r + min_core) {
                s0 = trim_l;
                s1 = n - trim_r;
            } else {
                const size_t t = (n - min_core) / 2;
                s0 = t;
                s1 = n - t;
            }
        }
        // Cap core loop to ~0.45s so pitch stays tight and resonant inside the middle of long notes
        const size_t max_core = static_cast<size_t>(sr * 0.45);
        if (s1 - s0 > max_core) {
            const size_t mid = (s0 + s1) / 2;
            s0 = mid - max_core / 2;
            s1 = mid + max_core / 2;
        }

        const size_t core_n = s1 - s0;
        const size_t xf     = std::clamp<size_t>(core_n / 3, std::min<size_t>(core_n / 2, 128), static_cast<size_t>(sr * 0.055));

        if (core_n > xf + 64) {
            // Phase-align loop wrap point by searching +/- 1 pitch period for peak waveform correlation!
            const int t0_smp = std::clamp(static_cast<int>(std::llround(static_cast<double>(sr) / std::clamp(f0_hz, 55.0f, 1200.0f))), 32, 600);
            const size_t nom_L = core_n - xf;
            const int search_lo = -std::min<int>(t0_smp, static_cast<int>(nom_L > xf + 32 ? (nom_L - xf - 32) : 0));
            const int search_hi = std::min<int>(t0_smp, static_cast<int>(core_n > nom_L + xf ? (core_n - nom_L - xf) : 0));

            size_t best_L    = nom_L;
            double best_corr = -1e18;
            const size_t cmp_len = std::min<size_t>(xf, 512);
            for (int d = search_lo; d <= search_hi; ++d) {
                const size_t cand_L = static_cast<size_t>(static_cast<ptrdiff_t>(nom_L) + d);
                if (cand_L + cmp_len > core_n) continue;
                double dot = 0.0, e0 = 1e-9, e1 = 1e-9;
                for (size_t k = 0; k < cmp_len; k += 2) {
                    const double a = clip.left[s0 + k];
                    const double b = clip.left[s0 + cand_L + k];
                    dot += a * b;
                    e0  += a * a;
                    e1  += b * b;
                }
                const double corr = dot / std::sqrt(e0 * e1);
                if (corr > best_corr) {
                    best_corr = corr;
                    best_L    = cand_L;
                }
            }

            prepared->left.resize(best_L);
            prepared->right.resize(best_L);
            for (size_t i = 0; i < best_L; ++i) {
                float l = clip.left[s0 + i];
                float r = has_r ? clip.right[s0 + i] : l;
                if (i < xf && best_L + i < core_n) {
                    const float w  = 0.5f - 0.5f * std::cos(static_cast<float>(kTwoPi * 0.5 * static_cast<double>(i) / static_cast<double>(xf)));
                    const float tl = clip.left[s0 + best_L + i];
                    const float tr = has_r ? clip.right[s0 + best_L + i] : tl;
                    l = tl * (1.0f - w) + l * w;
                    r = tr * (1.0f - w) + r * w;
                }
                prepared->left[i]  = l;
                prepared->right[i] = r;
            }
        } else {
            prepared->left.assign(clip.left.begin() + static_cast<ptrdiff_t>(s0), clip.left.begin() + static_cast<ptrdiff_t>(s1));
            prepared->right.assign((has_r ? clip.right.begin() : clip.left.begin()) + static_cast<ptrdiff_t>(s0),
                                   (has_r ? clip.right.begin() : clip.left.begin()) + static_cast<ptrdiff_t>(s1));
        }
    } else {
        // LoopWholeNote: keep full note/group span with crisp 8ms attack / 12ms release de-click fades
        prepared->left  = clip.left;
        prepared->right = has_r ? clip.right : clip.left;
        const size_t fi = std::min<size_t>(n / 4, static_cast<size_t>(sr * 0.008));
        const size_t fo = std::min<size_t>(n / 4, static_cast<size_t>(sr * 0.012));
        for (size_t i = 0; i < fi; ++i) {
            const float w = 0.5f - 0.5f * std::cos(static_cast<float>(kTwoPi * 0.5 * static_cast<double>(i) / static_cast<double>(fi)));
            prepared->left[i]  *= w;
            prepared->right[i] *= w;
        }
        for (size_t i = 0; i < fo; ++i) {
            const float w = 0.5f - 0.5f * std::cos(static_cast<float>(kTwoPi * 0.5 * static_cast<double>(i) / static_cast<double>(fo)));
            prepared->left[n - 1 - i]  *= w;
            prepared->right[n - 1 - i] *= w;
        }
        // Append 55ms zero-pad so Signalsmith Stretch flushes the full note release cleanly before the gap
        const size_t flush_pad = static_cast<size_t>(sr * 0.055);
        prepared->left.resize(n + flush_pad, 0.0f);
        prepared->right.resize(n + flush_pad, 0.0f);
    }

    audition_shift_semi_.store(std::clamp(pitch_shift_semi, -18.0f, 18.0f), std::memory_order_relaxed);
    audition_formant_semi_.store(std::clamp(formant_shift_semi, -6.0f, 6.0f), std::memory_order_relaxed);
    audition_preserve_fmt_.store(preserve_formants, std::memory_order_relaxed);
    audition_f0_hz_.store(std::clamp(f0_hz, 40.0f, 1400.0f), std::memory_order_relaxed);
    audition_stretch_ratio_.store(std::clamp(stretch_ratio, 0.35f, 2.80f), std::memory_order_relaxed);
    audition_gain_.store(std::clamp(gain, 0.0f, 2.5f), std::memory_order_relaxed);
    audition_mode_.store(static_cast<int>(mode), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(audition_mutex_);
        if (staged_audition_clip_) retired_sources_.push_back(staged_audition_clip_);
        staged_audition_clip_ = std::move(prepared);
        staged_audition_gen_.fetch_add(1, std::memory_order_release);
    }
    audition_active_.store(true, std::memory_order_release);
}

void AudioEngine::update_note_audition(
    float pitch_shift_semi,
    float formant_shift_semi,
    float stretch_ratio,
    float gain) {
    audition_shift_semi_.store(std::clamp(pitch_shift_semi, -18.0f, 18.0f), std::memory_order_relaxed);
    audition_formant_semi_.store(std::clamp(formant_shift_semi, -6.0f, 6.0f), std::memory_order_relaxed);
    audition_stretch_ratio_.store(std::clamp(stretch_ratio, 0.35f, 2.80f), std::memory_order_relaxed);
    audition_gain_.store(std::clamp(gain, 0.0f, 2.5f), std::memory_order_relaxed);
}

void AudioEngine::stop_note_audition() {
    audition_active_.store(false, std::memory_order_release);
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
                if (active_pitch_stems_[si] && !active_pitch_stems_[si]->empty()) {
                    sb = active_pitch_stems_[si].get();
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

void AudioEngine::render_note_audition_on_audio_thread(float* out_l, float* out_r, uint32_t count) {
    std::memset(out_l, 0, count * sizeof(float));
    std::memset(out_r, 0, count * sizeof(float));

    const uint64_t ag = staged_audition_gen_.load(std::memory_order_acquire);
    if (ag != active_audition_gen_) {
        if (audition_mutex_.try_lock()) {
            active_audition_clip_ = staged_audition_clip_;
            active_audition_gen_  = ag;
            audition_mutex_.unlock();
            aud_loop_pos_   = 0;
            aud_in_accum_   = 0.0;
            aud_gap_rem_    = 0;
            aud_last_shift_ = 999.0f;
            aud_last_fmt_   = 999.0f;
            aud_last_f0_    = -1.0f;
            impl_->audition_stretch.reset();
            // Pre-fill stretcher analysis buffer on SustainMiddle so audio starts instantaneously!
            if (active_audition_clip_ && !active_audition_clip_->empty() &&
                static_cast<NoteAuditionMode>(audition_mode_.load(std::memory_order_relaxed)) == NoteAuditionMode::SustainMiddle) {
                const int sl = impl_->audition_stretch.seekLength();
                if (sl > 0) {
                    if (aud_in_l_.size() < static_cast<size_t>(sl)) {
                        aud_in_l_.resize(static_cast<size_t>(sl));
                        aud_in_r_.resize(static_cast<size_t>(sl));
                    }
                    const auto& c = *active_audition_clip_;
                    const size_t n_c = c.num_frames();
                    const bool hr = (c.right.size() == n_c);
                    for (int i = 0; i < sl; ++i) {
                        aud_in_l_[static_cast<size_t>(i)] = c.left[aud_loop_pos_ % n_c];
                        aud_in_r_[static_cast<size_t>(i)] = hr ? c.right[aud_loop_pos_ % n_c] : c.left[aud_loop_pos_ % n_c];
                        aud_loop_pos_ = (aud_loop_pos_ + 1) % n_c;
                    }
                    float* sp[2] = {aud_in_l_.data(), aud_in_r_.data()};
                    impl_->audition_stretch.seek(sp, sl, 1.0);
                }
            }
        }
    }

    if (!active_audition_clip_ || active_audition_clip_->empty()) {
        aud_env_ = 0.0f;
        return;
    }

    const auto& clip = *active_audition_clip_;
    const size_t cn  = clip.num_frames();
    const bool has_r = (clip.right.size() == cn);
    const auto mode  = static_cast<NoteAuditionMode>(audition_mode_.load(std::memory_order_relaxed));
    const float sh   = audition_shift_semi_.load(std::memory_order_relaxed);
    const float fm   = audition_formant_semi_.load(std::memory_order_relaxed);
    const bool pfmt  = audition_preserve_fmt_.load(std::memory_order_relaxed);
    const float f0   = audition_f0_hz_.load(std::memory_order_relaxed);
    const float gain = audition_gain_.load(std::memory_order_relaxed);
    const float tonality_lim = 8000.0f / static_cast<float>(sample_rate_);

    if (std::abs(sh - aud_last_shift_) > 1e-3f || std::abs(fm - aud_last_fmt_) > 1e-3f ||
        pfmt != aud_last_pfmt_ || std::abs(f0 - aud_last_f0_) > 1.0f) {
        impl_->audition_stretch.setTransposeSemitones(sh, tonality_lim);
        impl_->audition_stretch.setFormantSemitones(fm, pfmt);
        impl_->audition_stretch.setFormantBase(f0 > 35.0f ? (f0 / static_cast<float>(sample_rate_)) : 0.0f);
        aud_last_shift_ = sh;
        aud_last_fmt_   = fm;
        aud_last_pfmt_  = pfmt;
        aud_last_f0_    = f0;
    }

    if (mode == NoteAuditionMode::SustainMiddle) {
        // Continuous circular playback of the phase-locked middle loop through live formant-preserving stretcher!
        if (aud_in_l_.size() < count) {
            aud_in_l_.resize(count);
            aud_in_r_.resize(count);
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (aud_loop_pos_ >= cn) aud_loop_pos_ = 0;
            aud_in_l_[i] = clip.left[aud_loop_pos_];
            aud_in_r_[i] = has_r ? clip.right[aud_loop_pos_] : clip.left[aud_loop_pos_];
            ++aud_loop_pos_;
        }
        float* in_p[2]  = {aud_in_l_.data(), aud_in_r_.data()};
        float* out_p[2] = {out_l, out_r};
        impl_->audition_stretch.process(in_p, static_cast<int>(count), out_p, static_cast<int>(count));
    } else if (mode == NoteAuditionMode::LoopWholeNote) {
        // Loop whole note/group at live stretch_ratio (ratio > 1 = longer/slower, ratio < 1 = shorter/faster)
        // with a crisp 150ms silent breath between repeats so the length difference is immediately audible!
        const float ratio    = std::clamp(audition_stretch_ratio_.load(std::memory_order_relaxed), 0.35f, 2.80f);
        const double in_rate = 1.0 / static_cast<double>(ratio);
        const int gap_len    = std::max(512, static_cast<int>(sample_rate_ * 0.150));

        uint32_t written = 0;
        while (written < count) {
            if (aud_gap_rem_ > 0) {
                const uint32_t z = std::min<uint32_t>(count - written, static_cast<uint32_t>(aud_gap_rem_));
                aud_gap_rem_ -= static_cast<int>(z);
                written      += z;
                if (aud_gap_rem_ == 0) {
                    aud_loop_pos_ = 0;
                    aud_in_accum_ = 0.0;
                    impl_->audition_stretch.reset();
                }
                continue;
            }

            const uint32_t chunk_out = std::min<uint32_t>(count - written, 256u);
            aud_in_accum_ += static_cast<double>(chunk_out) * in_rate;
            uint32_t need_in = static_cast<uint32_t>(std::max(0.0, std::floor(aud_in_accum_)));
            aud_in_accum_ -= static_cast<double>(need_in);

            if (aud_in_l_.size() < std::max<uint32_t>(1, need_in)) {
                aud_in_l_.resize(std::max<uint32_t>(256, need_in));
                aud_in_r_.resize(std::max<uint32_t>(256, need_in));
            }
            bool hit_end = false;
            for (uint32_t k = 0; k < need_in; ++k) {
                if (aud_loop_pos_ < cn) {
                    aud_in_l_[k] = clip.left[aud_loop_pos_];
                    aud_in_r_[k] = has_r ? clip.right[aud_loop_pos_] : clip.left[aud_loop_pos_];
                    ++aud_loop_pos_;
                } else {
                    aud_in_l_[k] = 0.0f;
                    aud_in_r_[k] = 0.0f;
                    hit_end      = true;
                }
            }

            float* in_p[2]  = {aud_in_l_.data(), aud_in_r_.data()};
            float* out_p[2] = {out_l + written, out_r + written};
            impl_->audition_stretch.process(in_p, static_cast<int>(need_in), out_p, static_cast<int>(chunk_out));

            if (hit_end) {
                // Smooth quick tail fade at end of repeat before entering the 150ms gap
                for (uint32_t k = 0; k < chunk_out; ++k) {
                    const float w = 1.0f - static_cast<float>(k) / static_cast<float>(chunk_out);
                    out_l[written + k] *= w;
                    out_r[written + k] *= w;
                }
                aud_gap_rem_ = gap_len;
            }
            written += chunk_out;
        }
    }

    // Smooth click-free 12ms fade-in & 22ms fade-out envelope
    const bool want_on = audition_active_.load(std::memory_order_acquire);
    const float step_up = 1.0f / std::max(1.0f, static_cast<float>(sample_rate_) * 0.012f);
    const float step_dn = 1.0f / std::max(1.0f, static_cast<float>(sample_rate_) * 0.022f);
    for (uint32_t i = 0; i < count; ++i) {
        if (want_on) aud_env_ = std::min(1.0f, aud_env_ + step_up);
        else aud_env_ = std::max(0.0f, aud_env_ - step_dn);
        const float g = aud_env_ * gain;
        out_l[i] *= g;
        out_r[i] *= g;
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

    // Real-time Melodyne drag audition takes exclusive clean priority while dragging (works whether paused or playing!)
    if (audition_active_.load(std::memory_order_acquire) || aud_env_ > 1e-4f) {
        if (stretch_out_l_.size() < frame_count) {
            stretch_out_l_.resize(frame_count);
            stretch_out_r_.resize(frame_count);
        }
        render_note_audition_on_audio_thread(stretch_out_l_.data(), stretch_out_r_.data(), frame_count);

        const float mg     = std::clamp(master_gain_.load(std::memory_order_relaxed), 0.0f, 2.0f);
        const bool  lim_on = limiter_enabled_.load(std::memory_order_relaxed);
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
        return;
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
