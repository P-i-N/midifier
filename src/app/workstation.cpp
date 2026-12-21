#include "app/workstation.hpp"
#include "app/daw_widgets.hpp"
#include "app/icons.hpp"
#include "app/theme.hpp"

#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/postprocess.hpp"

#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace midifier {

namespace {

using ui_icons::Icon;

struct MeterOption {
    const char* label;
    int         beats_per_bar;
    int         beat_unit;
};

constexpr std::array<MeterOption, 6> kMeterOptions = {{
    {"4/4", 4, 4},
    {"3/4", 3, 4},
    {"2/4", 2, 4},
    {"6/8", 6, 8},
    {"5/4", 5, 4},
    {"7/8", 7, 8},
}};

bool is_black_piano_key(int midi_pitch) {
    const int pc = ((midi_pitch % 12) + 12) % 12;
    return pc == 1 || pc == 3 || pc == 6 || pc == 8 || pc == 10;
}

void format_short_clock(double sec, char* buf, size_t cap) {
    if (sec < 0.0) sec = 0.0;
    const int total_ds = static_cast<int>(std::llround(sec * 10.0));
    const int mins     = (total_ds / 10) / 60;
    const int secs     = (total_ds / 10) % 60;
    const int ds       = total_ds % 10;
    std::snprintf(buf, cap, "%02d:%02d.%d", mins, secs, ds);
}

WaveformEnvelope build_waveform_envelope(const StereoBuffer& buf, int bucket_size = 256) {
    WaveformEnvelope env;
    env.samples_per_bucket = std::max(16, bucket_size);
    env.sample_rate        = buf.sample_rate > 0 ? buf.sample_rate : 44100;
    const size_t n         = buf.num_frames();
    if (n == 0) return env;

    const size_t n_buckets = (n + static_cast<size_t>(env.samples_per_bucket) - 1) /
                             static_cast<size_t>(env.samples_per_bucket);
    env.min_val.resize(n_buckets, 0.0f);
    env.max_val.resize(n_buckets, 0.0f);

    const bool has_r = (buf.right.size() == buf.left.size());
    for (size_t b = 0; b < n_buckets; ++b) {
        const size_t i0 = b * static_cast<size_t>(env.samples_per_bucket);
        const size_t i1 = std::min(n, i0 + static_cast<size_t>(env.samples_per_bucket));
        float lo        = 1.0f;
        float hi        = -1.0f;
        for (size_t i = i0; i < i1; ++i) {
            const float v = has_r ? 0.5f * (buf.left[i] + buf.right[i]) : buf.left[i];
            lo            = std::min(lo, v);
            hi            = std::max(hi, v);
        }
        env.min_val[b] = std::clamp(lo, -1.0f, 1.0f);
        env.max_val[b] = std::clamp(hi, -1.0f, 1.0f);
    }
    return env;
}

void draw_waveform_envelope(
    ImDrawList*             dl,
    const WaveformEnvelope& wf,
    ImVec2                  c_min,
    ImVec2                  c_max,
    double                  view_t0,
    float                   px_per_s,
    ImU32                   col) {
    if (wf.empty() || c_max.x <= c_min.x || c_max.y <= c_min.y) return;
    const float canvas_w = c_max.x - c_min.x;
    const float mid_y    = 0.5f * (c_min.y + c_max.y);
    const float half_h   = 0.44f * (c_max.y - c_min.y);
    const double b_sec   = static_cast<double>(wf.samples_per_bucket) / static_cast<double>(wf.sample_rate);
    const int px_count   = static_cast<int>(canvas_w);

    // Subtle zero-crossing baseline
    const ImVec4 base_v   = ImGui::ColorConvertU32ToFloat4(col);
    const ImU32  axis_col = detail::to_u32(base_v, 0.22f);
    dl->AddLine(ImVec2(c_min.x, mid_y), ImVec2(c_max.x, mid_y), axis_col, 1.0f);

    // Dual-layer studio waveform: rich outer peak body + luminous inner core (1px dense, zero comb banding)
    const ImU32 body_col = detail::to_u32(base_v, 0.56f);
    const ImU32 core_col = detail::to_u32(detail::lift(base_v, current_daw_theme().is_light ? -0.05f : 0.14f), 0.92f);

    const int step_px = (px_count > 1200) ? 2 : 1;
    const float lw    = static_cast<float>(step_px) + 0.15f;
    for (int px_i = 0; px_i < px_count; px_i += step_px) {
        const double t_a = view_t0 + (static_cast<double>(px_i) / px_per_s);
        const double t_b = view_t0 + (static_cast<double>(px_i + step_px) / px_per_s);
        if (t_b < 0.0) continue;
        const int b0 = std::max(0, static_cast<int>(std::floor(t_a / b_sec)));
        const int b1 = std::min(static_cast<int>(wf.max_val.size()) - 1, static_cast<int>(std::ceil(t_b / b_sec)));
        if (b0 > b1 || b0 >= static_cast<int>(wf.max_val.size())) break;
        float lo = 0.0f, hi = 0.0f;
        for (int bi = b0; bi <= b1; ++bi) {
            lo = std::min(lo, wf.min_val[static_cast<size_t>(bi)]);
            hi = std::max(hi, wf.max_val[static_cast<size_t>(bi)]);
        }
        const float x  = c_min.x + static_cast<float>(px_i);
        const float y0 = mid_y - hi * half_h;
        const float y1 = mid_y - lo * half_h;
        if (y1 - y0 >= 0.8f) {
            dl->AddLine(ImVec2(x, y0), ImVec2(x, y1), body_col, lw);
            const float cy0 = mid_y - hi * half_h * 0.62f;
            const float cy1 = mid_y - lo * half_h * 0.62f;
            if (cy1 - cy0 >= 0.8f) {
                dl->AddLine(ImVec2(x, cy0), ImVec2(x, cy1), core_col, lw);
            }
        }
    }
}

void draw_diagonal_hatch(ImDrawList* dl, ImVec2 r_min, ImVec2 r_max, ImU32 line_col, float spacing = 10.0f) {
    if (r_max.x <= r_min.x || r_max.y <= r_min.y) return;
    dl->PushClipRect(r_min, r_max, true);
    const float h = r_max.y - r_min.y;
    for (float x = r_min.x - h; x < r_max.x + h; x += spacing) {
        dl->AddLine(ImVec2(x, r_max.y), ImVec2(x + h, r_min.y), line_col, 1.0f);
    }
    dl->PopClipRect();
}

SpectrogramImage compute_pitch_aligned_spectrogram(const StereoBuffer& buf, ImU32 tint_col) {
    SpectrogramImage img;
    if (buf.empty() || buf.sample_rate <= 0) return img;

    const auto mono   = stereo_to_mono(buf);
    constexpr int kNfft = 2048;
    constexpr int kHop  = 512;
    const auto win    = periodic_hann_window(kNfft);
    const auto stft   = stft_1d(mono, kNfft, kHop, win, true, true);
    if (stft.n_frames <= 0 || stft.n_bins <= 0) return img;

    const auto mag   = stft.magnitude();
    const int out_w  = std::clamp(stft.n_frames, 1, 1024);
    img.width        = out_w;
    img.height       = 128;
    img.duration_sec = buf.duration_sec();
    img.rgba.resize(static_cast<size_t>(out_w * 128 * 4), 0);

    std::vector<float> db_grid(static_cast<size_t>(out_w * 128), -80.0f);
    float max_db = -80.0f;

    const double bin_hz = static_cast<double>(buf.sample_rate) / static_cast<double>(kNfft);
    for (int pitch = 0; pitch < 128; ++pitch) {
        const double f_lo  = 440.0 * std::pow(2.0, (static_cast<double>(pitch) - 0.5 - 69.0) / 12.0);
        const double f_hi  = 440.0 * std::pow(2.0, (static_cast<double>(pitch) + 0.5 - 69.0) / 12.0);
        const int b0       = std::clamp(static_cast<int>(std::floor(f_lo / bin_hz)), 1, stft.n_bins - 1);
        const int b1       = std::clamp(static_cast<int>(std::ceil(f_hi / bin_hz)), b0, stft.n_bins - 1);
        const int row      = 127 - pitch;

        for (int x = 0; x < out_w; ++x) {
            const int t0 = (x * stft.n_frames) / out_w;
            const int t1 = std::max(t0 + 1, ((x + 1) * stft.n_frames) / out_w);
            float peak_m = 0.0f;
            for (int b = b0; b <= b1; ++b) {
                const size_t row_off = static_cast<size_t>(b * stft.n_frames);
                for (int t = t0; t < t1; ++t) {
                    peak_m = std::max(peak_m, mag[row_off + static_cast<size_t>(t)]);
                }
            }
            const float db = 20.0f * std::log10(peak_m + 1e-6f);
            db_grid[static_cast<size_t>(row * out_w + x)] = db;
            max_db = std::max(max_db, db);
        }
    }

    const ImVec4 base    = ImGui::ColorConvertU32ToFloat4(tint_col);
    const float floor_db = max_db - 52.0f;
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float db     = db_grid[static_cast<size_t>(y * out_w + x)];
            const float norm   = std::clamp((db - floor_db) / std::max(1.0f, max_db - floor_db), 0.0f, 1.0f);
            const float curved = norm * norm;
            const float r      = std::clamp(curved * (0.35f + 0.85f * base.x) + std::pow(norm, 4.0f) * 0.45f, 0.0f, 1.0f);
            const float g      = std::clamp(curved * (0.30f + 0.85f * base.y) + std::pow(norm, 4.0f) * 0.45f, 0.0f, 1.0f);
            const float b      = std::clamp(curved * (0.45f + 0.85f * base.z) + std::pow(norm, 3.0f) * 0.35f, 0.0f, 1.0f);
            const float a      = std::clamp(curved * 0.95f, 0.0f, 1.0f);

            const size_t p  = static_cast<size_t>((y * out_w + x) * 4);
            img.rgba[p + 0] = static_cast<uint8_t>(std::lround(r * 255.0f));
            img.rgba[p + 1] = static_cast<uint8_t>(std::lround(g * 255.0f));
            img.rgba[p + 2] = static_cast<uint8_t>(std::lround(b * 255.0f));
            img.rgba[p + 3] = static_cast<uint8_t>(std::lround(a * 255.0f));
        }
    }
    return img;
}

} // namespace

ImU32 stem_color_u32(StemKind stem, float alpha) {
    return ImGui::ColorConvertFloat4ToU32(themed_stem_color_vec4(stem, alpha));
}

ImVec4 stem_color_vec4(StemKind stem, float alpha) {
    return themed_stem_color_vec4(stem, alpha);
}

std::string midi_pitch_display_name(int pitch, bool is_drums) {
    if (is_drums) {
        if (const char* dname = gm_drum_key_name(pitch)) {
            return dname;
        }
    }
    static constexpr std::array<const char*, 12> kNoteNames = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    const int pc  = ((pitch % 12) + 12) % 12;
    const int oct = (pitch / 12) - 1;
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%s%d", kNoteNames[static_cast<size_t>(pc)], oct);
    return buf;
}

void WorkstationUI::apply_midifier_theme(DawThemeId id, bool persist) {
    apply_daw_theme(id, persist);
}

WorkstationUI::WorkstationUI(
    AudioEngine&                 audio_engine,
    const std::filesystem::path& models_dir,
    int                          vulkan_device,
    bool                         force_cpu)
    : audio_(audio_engine),
      models_dir_(models_dir),
      vulkan_device_(vulkan_device),
      force_cpu_(force_cpu) {}

WorkstationUI::~WorkstationUI() {
    shutdown_gracefully();
    release_spectrogram_texture();
}

void WorkstationUI::set_spectrogram_hooks(SpectrogramTextureHooks hooks) {
    release_spectrogram_texture();
    spec_hooks_       = std::move(hooks);
    spectrogram_stem_ = -1;
}

void WorkstationUI::release_spectrogram_texture() {
    if (spectrogram_tex_ != ImTextureID_Invalid && spec_hooks_.destroy_texture) {
        spec_hooks_.destroy_texture(spectrogram_tex_);
    }
    spectrogram_tex_ = ImTextureID_Invalid;
}

void WorkstationUI::cancel_active_job() {
    if (worker_busy_.load(std::memory_order_acquire)) {
        worker_cancel_requested_.store(true, std::memory_order_release);
    }
}

void WorkstationUI::shutdown_gracefully() {
    cancel_active_job();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void WorkstationUI::wait_for_worker() {
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    poll_worker_and_queued_actions();
}

void WorkstationUI::select_stem(StemKind stem) {
    if (project_.ui.selected_stem != stem) {
        project_.ui.selected_stem = stem;
        selected_note_ids_.clear();
        need_zoom_to_fit_  = true;
        need_pr_pitch_fit_ = true;
        if (project_.ui.show_piano_roll) {
            rebuild_selected_spectrogram();
        }
    }
}

BeatSetupSnapshot WorkstationUI::capture_beat_snapshot() const {
    return BeatSetupSnapshot{
        project_.session.source_beat_grid,
        project_.session.song_start_sec,
        project_.session.song_end_sec,
    };
}

void WorkstationUI::record_beat_edit(const std::string& label, const BeatSetupSnapshot& before) {
    BeatSetupSnapshot after = capture_beat_snapshot();
    history_.record_applied(std::make_unique<BeatGridTransitionCommand>(label, before, std::move(after)));
}

void WorkstationUI::apply_undo_redo_sync() {
    if (!has_session_) return;
    if (view_stage_ == WorkflowStage::BeatSetup) {
        audio_.update_beat_grid(project_.session.source_beat_grid);
    } else {
        audio_.update_beat_grid(project_.session.beat_grid);
    }
    audio_.update_midi_schedule(project_.session);
    if (selected_pivot_index_ >= static_cast<int>(project_.session.source_beat_grid.bar_pivots.size())) {
        selected_pivot_index_ = project_.session.source_beat_grid.bar_pivots.empty() ? -1 : 0;
    }
}

void WorkstationUI::sync_audio_to_view_stage() {
    if (!has_session_) return;
    audio_.stop();
    audio_.set_audio_volume(project_.ui.audio_volume);
    audio_.set_audio_muted(project_.ui.audio_muted);
    audio_.set_metronome_volume(project_.ui.metronome_volume);
    if (view_stage_ == WorkflowStage::BeatSetup && !project_.session.source_audio.empty()) {
        const BeatGrid& g = project_.session.source_beat_grid.beats_sec.empty()
                                ? project_.session.beat_grid
                                : project_.session.source_beat_grid;
        audio_.set_midi_volume(0.0f);
        audio_.load_source_audio(project_.session.source_audio, g);
        audio_.set_loop(project_.ui.loop_enabled, project_.session.song_start_sec, project_.session.song_end_sec);
        audio_.seek_seconds(project_.session.song_start_sec);
    } else {
        if (project_.session.workflow_stage == WorkflowStage::StemsReady || view_stage_ == WorkflowStage::StemsReady) {
            audio_.set_midi_volume(0.0f);
            audio_.set_midi_muted(false);
        } else {
            audio_.set_midi_volume(project_.ui.midi_volume);
            audio_.set_midi_muted(project_.ui.midi_muted);
        }
        audio_.load_session(project_.session);
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }
}

void WorkstationUI::set_view_stage(WorkflowStage stage) {
    if (!has_session_) return;
    if (stage == WorkflowStage::BeatSetup && project_.session.source_audio.empty()) return;
    if (stage == WorkflowStage::StemsReady && project_.session.workflow_stage < WorkflowStage::StemsReady) return;
    if (stage == WorkflowStage::Transcribed && project_.session.workflow_stage < WorkflowStage::Transcribed) return;
    if (view_stage_ != stage) {
        view_stage_ = stage;
        if (view_stage_ != WorkflowStage::Transcribed) {
            project_.ui.show_piano_roll = false;
        }
        sync_audio_to_view_stage();
    }
}

void WorkstationUI::set_project(MidifierProject project, const std::filesystem::path& project_path) {
    audio_.stop();
    project_              = std::move(project);
    current_project_path_ = project_path;
    has_session_          = true;
    history_.clear();
    selected_note_ids_.clear();
    timeline_scroll_s_     = 0.0f;
    beat_view_scroll_s_    = 0.0f;
    pianoroll_scroll_s_    = 0.0f;
    need_zoom_to_fit_      = true;
    stems_dirty_since_amt_ = false;
    beat_drag_target_      = BeatDragTarget::None;
    silence_dragging_      = false;

    // Infer workflow_stage for legacy/synthetic projects that didn't explicitly set it
    if (project_.session.workflow_stage == WorkflowStage::Empty) {
        bool any_tx    = false;
        bool any_stems = false;
        for (int s = 0; s < kNumStems; ++s) {
            if (project_.session.raw_transcriptions[static_cast<size_t>(s)].has_value()) any_tx = true;
            if (!project_.session.stems_audio[static_cast<size_t>(s)].empty()) any_stems = true;
        }
        if (any_tx || !project_.session.tracks.empty()) {
            project_.session.workflow_stage = WorkflowStage::Transcribed;
        } else if (any_stems) {
            project_.session.workflow_stage = WorkflowStage::StemsReady;
        } else if (!project_.session.source_audio.empty()) {
            project_.session.workflow_stage = WorkflowStage::BeatSetup;
        }
    }

    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.05) {
        const double src_d = !project_.session.source_audio.empty()
                                 ? project_.session.source_audio.duration_sec()
                                 : project_.session.duration_sec;
        project_.session.song_start_sec = 0.0;
        project_.session.song_end_sec   = src_d;
    }
    if (project_.session.source_beat_grid.beats_sec.empty()) {
        project_.session.source_beat_grid = project_.session.beat_grid;
    }
    if (project_.session.initial_beat_grid.beats_sec.empty()) {
        project_.session.initial_beat_grid = project_.session.source_beat_grid;
    }

    view_stage_ = project_.session.workflow_stage;

    if (project_.session.workflow_stage >= WorkflowStage::StemsReady && project_.session.tracks.empty()) {
        project_.session.recompute_tracks();
    }

    // Select first active track if default Piano is gated
    const auto cur_idx = static_cast<size_t>(project_.ui.selected_stem);
    if (cur_idx < project_.session.tracks.size() && project_.session.tracks[cur_idx].gated) {
        for (const auto& t : project_.session.tracks) {
            if (!t.gated) {
                project_.ui.selected_stem = t.stem;
                break;
            }
        }
    }

    if (project_.ui.loop_end_sec <= project_.ui.loop_start_sec + 0.1) {
        project_.ui.loop_start_sec = 0.0;
        project_.ui.loop_end_sec   = std::max(1.0, std::min(8.0, project_.session.duration_sec));
    }

    rebuild_waveform_envelopes();
    spectrogram_stem_ = -1;
    if (project_.ui.show_piano_roll) {
        rebuild_selected_spectrogram();
    }

    audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    sync_audio_to_view_stage();
}

void WorkstationUI::rebuild_waveform_envelopes() {
    source_waveform_ = build_waveform_envelope(project_.session.source_audio, 256);
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx  = static_cast<size_t>(s);
        waveforms_[idx] = build_waveform_envelope(project_.session.stems_audio[idx], 256);
    }
}

void WorkstationUI::rebuild_selected_spectrogram() {
    if (!has_session_ || !project_.ui.show_spectrogram) return;
    const int s_idx = static_cast<int>(project_.ui.selected_stem);
    if (s_idx == spectrogram_stem_ && !spectrogram_cpu_.rgba.empty()) {
        if (spectrogram_tex_ == ImTextureID_Invalid && spec_hooks_.upload_rgba) {
            spectrogram_tex_ = spec_hooks_.upload_rgba(
                spectrogram_cpu_.width, spectrogram_cpu_.height, spectrogram_cpu_.rgba.data());
        }
        return;
    }

    release_spectrogram_texture();
    spectrogram_stem_ = s_idx;
    spectrogram_cpu_  = compute_pitch_aligned_spectrogram(
        project_.session.stems_audio[static_cast<size_t>(s_idx)],
        stem_color_u32(project_.ui.selected_stem));
    if (!spectrogram_cpu_.rgba.empty() && spec_hooks_.upload_rgba) {
        spectrogram_tex_ = spec_hooks_.upload_rgba(
            spectrogram_cpu_.width, spectrogram_cpu_.height, spectrogram_cpu_.rgba.data());
    }
}

void WorkstationUI::on_tracks_or_edits_changed(bool rebuild_tempo) {
    if (!has_session_) return;
    if (rebuild_tempo && !project_.session.beat_grid.beats_sec.empty()) {
        project_.session.beat_grid = rebuild_grid_metadata(
            project_.session.beat_grid,
            project_.session.duration_sec,
            project_.session.dynamic_tempo);
        audio_.update_beat_grid(project_.session.beat_grid);
    }
    project_.session.recompute_tracks();
    audio_.update_midi_schedule(project_.session);
}

void WorkstationUI::record_worker_progress(const PipelineProgressUpdate& upd) {
    worker_progress_.store(std::clamp(upd.overall_progress, 0.0f, 1.0f), std::memory_order_relaxed);
    worker_stage_progress_.store(std::clamp(upd.stage_progress, 0.0f, 1.0f), std::memory_order_relaxed);
    worker_stage_index_.store(upd.stage_index, std::memory_order_relaxed);

    const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count();
    std::lock_guard<std::mutex> lk(worker_mutex_);
    worker_stage_msg_  = upd.headline;
    worker_detail_msg_ = upd.detail;
    if (upd.is_log_event && !upd.detail.empty()) {
        char ts[32];
        const int mins     = static_cast<int>(el_s) / 60;
        const double rem_s = el_s - static_cast<double>(mins * 60);
        std::snprintf(ts, sizeof(ts), "[%02d:%04.1f] ", mins, rem_s);
        worker_activity_log_.push_back(std::string(ts) + upd.detail);
        if (worker_activity_log_.size() > 64) {
            worker_activity_log_.erase(worker_activity_log_.begin());
        }
        activity_log_autoscroll_ = true;
    }
}

void WorkstationUI::ensure_pipeline_initialized_on_worker() {
    if (!pipeline_) {
        PipelineConfig cfg;
        cfg.models_dir    = models_dir_;
        cfg.vulkan_device = vulkan_device_;
        cfg.force_cpu     = force_cpu_;
        pipeline_         = std::make_unique<MidifierPipeline>(
            cfg,
            &worker_cancel_requested_,
            [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
    }
}

// Stage 1: Open audio -> Fast Decode + BPM/Metrum measurement ONLY (< 0.5s!)
void WorkstationUI::start_open_audio_async(const std::filesystem::path& audio_path) {
    if (worker_busy_.load(std::memory_order_acquire)) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    worker_job_kind_ = 1;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(1, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = audio_path.filename().string();
        worker_stage_msg_        = "Measuring BPM & Metrum";
        worker_detail_msg_       = "Decoding audio & detecting beats...";
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        worker_activity_log_.clear();
        worker_activity_log_.push_back("[00:00.0] Opening " + audio_path.filename().string());
        activity_log_autoscroll_ = true;
    }
    status_msg_ = "Analyzing BPM & bars: " + audio_path.filename().string();

    worker_thread_ = std::thread([this, audio_path]() {
        try {
            ensure_pipeline_initialized_on_worker();
            constexpr int kInteractiveGpuYieldMs = 4;
            auto sess = pipeline_->analyze_audio_file(
                audio_path,
                &worker_cancel_requested_,
                kInteractiveGpuYieldMs,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

// Stage 2: Separate Stems strictly within [song_start_sec, song_end_sec]
void WorkstationUI::start_separate_stems_async() {
    if (!has_session_ || worker_busy_.load(std::memory_order_acquire)) return;
    if (project_.session.source_audio.empty()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    worker_job_kind_ = 2;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(2, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = project_.session.source_path.filename().string();
        worker_stage_msg_        = (separator_model_mode_ == 0)
                                       ? "Decomposing Stems (HTDemucs 6s)"
                                       : ((separator_model_mode_ == 1) ? "Decomposing Stems (Hybrid HTDemucs -> DeFormer)"
                                                                       : "Decomposing Stems (DeFormer-S)");
        worker_detail_msg_       = "Preparing trimmed audio slice for Vulkan GPU...";
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        worker_activity_log_.clear();
        char tbuf[128];
        std::snprintf(tbuf, sizeof(tbuf), "[00:00.0] Separating range %.2fs -> %.2fs",
                      project_.session.song_start_sec, project_.session.song_end_sec);
        worker_activity_log_.push_back(tbuf);
        activity_log_autoscroll_ = true;
    }
    status_msg_ = "Decomposing stems on Vulkan GPU...";

    PipelineSession work_sess  = project_.session;
    const int      model_mode  = separator_model_mode_;
    const int      speed_mode  = separation_speed_mode_;
    const bool     auto_prune  = auto_prune_silent_;
    const uint16_t decode_mask = stem_decode_mask_;

    worker_thread_ = std::thread([this, work_sess = std::move(work_sess), model_mode, speed_mode, auto_prune, decode_mask]() mutable {
        try {
            ensure_pipeline_initialized_on_worker();
            const float overlap = (speed_mode == 0) ? 0.50f : ((speed_mode == 1) ? 0.25f : 0.125f);
            const SeparatorKind skind = (model_mode == 0)
                                            ? SeparatorKind::HTDemucs6
                                            : ((model_mode == 1) ? SeparatorKind::Hybrid : SeparatorKind::DeFormer12);
            pipeline_->set_separator_kind(skind);
            pipeline_->set_separation_overlap(overlap);
            pipeline_->set_stem_decode_mask(decode_mask);
            pipeline_->set_auto_prune_silent_stems(auto_prune);
            constexpr int kInteractiveGpuYieldMs = 1;
            pipeline_->separate_stems(
                work_sess,
                &worker_cancel_requested_,
                kInteractiveGpuYieldMs,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(work_sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

// Stage 3: Transcribe active stems (respecting silenced regions) & auto-quantize to edited beat grid
void WorkstationUI::start_transcribe_midi_async() {
    if (!has_session_ || worker_busy_.load(std::memory_order_acquire)) return;
    if (project_.session.workflow_stage < WorkflowStage::StemsReady) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    worker_job_kind_ = 3;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(4, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = project_.session.source_path.filename().string();
        worker_stage_msg_        = "Transcribing & Quantizing MIDI";
        worker_detail_msg_       = "Applying silence masks & running MuScriptor-Large (1.4B)...";
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        worker_activity_log_.clear();
        worker_activity_log_.push_back("[00:00.0] Transcribing active stems (auto-quantize " + auto_quantize_grid_ + ")");
        activity_log_autoscroll_ = true;
    }
    status_msg_ = "Transcribing tracks to quantized MIDI...";

    // Apply selected auto-quantize grid to all tracks before running
    for (int s = 0; s < kNumStems; ++s) {
        project_.session.track_cleanup[static_cast<size_t>(s)].quantize_subdivision = auto_quantize_grid_;
        project_.session.track_cleanup[static_cast<size_t>(s)].quantize_strength    = 1.0f;
    }

    PipelineSession work_sess = project_.session;
    worker_thread_ = std::thread([this, work_sess = std::move(work_sess)]() mutable {
        try {
            ensure_pipeline_initialized_on_worker();
            constexpr int kInteractiveGpuYieldMs = 4;
            pipeline_->transcribe_stems(
                work_sess,
                &worker_cancel_requested_,
                kInteractiveGpuYieldMs,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(work_sess);
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

void WorkstationUI::start_retranscribe_stem_async(StemKind stem) {
    if (!has_session_ || worker_busy_.load(std::memory_order_acquire)) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    const auto idx       = static_cast<size_t>(stem);
    const auto& sil      = project_.session.stem_silence_regions[idx];
    const StereoBuffer b = sil.empty()
                               ? project_.session.stems_audio[idx]
                               : apply_silence_regions(project_.session.stems_audio[idx], sil);
    const auto params    = project_.session.track_cleanup[idx];
    const auto amt_model = project_.session.track_amt_model[idx];
    if (b.empty()) {
        status_msg_ = "No separated audio available for " + std::string(stem_spec(stem).display_name);
        return;
    }

    worker_job_kind_ = 4;
    project_.session.track_force_active[idx] = true;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.10f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.10f, std::memory_order_relaxed);
    worker_stage_index_.store(4, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = std::string(stem_spec(stem).display_name) + " (" + amt_model_display_name(amt_model) + ")";
        worker_stage_msg_        = std::string("Transcribing ") + stem_spec(stem).display_name;
        worker_detail_msg_       = std::string("Running ") + amt_model_display_name(amt_model) + " on Vulkan...";
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        worker_activity_log_.clear();
        worker_activity_log_.push_back(std::string("[00:00.0] Transcribing stem: ") + stem_spec(stem).display_name +
                                       " [" + amt_model_display_name(amt_model) + "]");
        activity_log_autoscroll_ = true;
    }

    worker_thread_ = std::thread([this, stem, b, params, amt_model]() {
        try {
            ensure_pipeline_initialized_on_worker();
            constexpr int kInteractiveGpuYieldMs = 4;
            auto tx = pipeline_->transcribe_single_stem(
                b,
                stem,
                params,
                &worker_cancel_requested_,
                kInteractiveGpuYieldMs,
                [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); },
                amt_model);
            worker_progress_.store(1.0f, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_single_stem_ = std::make_pair(stem, std::move(tx));
        } catch (const PipelineCancelledException&) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_cancelled_notice_ = true;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            worker_error_ = e.what();
        }
        worker_busy_.store(false, std::memory_order_release);
    });
}

bool WorkstationUI::load_project_file(const std::filesystem::path& project_path) {
    try {
        auto proj = load_project(project_path);
        set_project(std::move(proj), project_path);
        status_msg_ = "Loaded " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Load failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::save_project_file(const std::filesystem::path& project_path, bool embed_stems) {
    if (!has_session_) return false;
    try {
        save_project(project_path, project_, embed_stems);
        current_project_path_ = project_path;
        status_msg_           = "Saved " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Save failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_midi_file(const std::filesystem::path& midi_path) {
    if (!has_session_) return false;
    try {
        project_.session.export_midi(midi_path);
        status_msg_ = "Exported " + midi_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("MIDI export error: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_stems_folder(const std::filesystem::path& folder_path, bool include_gated) {
    if (!has_session_) return false;
    try {
        const auto written = project_.session.export_stems(folder_path, include_gated);
        status_msg_ = "Exported " + std::to_string(written.size()) + " stems to " + folder_path.string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Stem export error: ") + e.what();
        return false;
    }
}

void WorkstationUI::enqueue_external_path(const std::filesystem::path& path, const std::string& action) {
    std::lock_guard<std::mutex> lk(ext_queue_mutex_);
    ext_queue_.push_back({path, action});
}

void WorkstationUI::poll_worker_and_queued_actions() {
    if (!worker_busy_.load(std::memory_order_acquire)) {
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        std::optional<PipelineSession> new_sess;
        std::optional<std::pair<StemKind, RawTrackTranscription>> new_single;
        std::string err;
        bool was_cancelled = false;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (completed_session_.has_value()) {
                new_sess = std::move(completed_session_);
                completed_session_.reset();
            }
            if (completed_single_stem_.has_value()) {
                new_single = std::move(completed_single_stem_);
                completed_single_stem_.reset();
            }
            if (!worker_error_.empty()) {
                err = std::move(worker_error_);
                worker_error_.clear();
            }
            if (worker_cancelled_notice_) {
                was_cancelled            = true;
                worker_cancelled_notice_ = false;
            }
        }

        if (was_cancelled) {
            status_msg_ = "Cancelled.";
        } else if (!err.empty()) {
            status_msg_ = "Error: " + err;
        } else if (new_sess.has_value()) {
            MidifierProject proj;
            proj.session = std::move(*new_sess);
            proj.ui      = project_.ui;
            // Default Piano Roll hidden on stage transitions so Track List stays primary
            if (proj.session.workflow_stage == WorkflowStage::BeatSetup) {
                proj.ui.show_piano_roll = false;
            } else if (proj.session.workflow_stage == WorkflowStage::StemsReady) {
                proj.ui.show_piano_roll = false;
            } else if (proj.session.workflow_stage == WorkflowStage::Transcribed) {
                if (proj.ui.midi_volume < 0.05f) proj.ui.midi_volume = 0.85f;
                if (proj.ui.audio_volume < 0.05f) proj.ui.audio_volume = 0.85f;
            }
            set_project(std::move(proj), current_project_path_);

            char buf[200];
            if (project_.session.workflow_stage == WorkflowStage::BeatSetup) {
                std::snprintf(buf, sizeof(buf), "%.1f BPM (%d/%d) — adjust bars & Start/End, then Decompose Stems",
                              project_.session.source_beat_grid.median_bpm,
                              project_.session.source_beat_grid.beats_per_bar,
                              project_.session.source_beat_grid.beat_unit);
            } else if (project_.session.workflow_stage == WorkflowStage::StemsReady) {
                size_t active_n = 0;
                for (const auto& t : project_.session.tracks) {
                    if (!t.gated) ++active_n;
                }
                std::snprintf(buf, sizeof(buf), "%zu stems ready — inspect / silence parts, then Transcribe MIDI", active_n);
            } else {
                size_t notes_n  = 0;
                size_t active_n = 0;
                for (const auto& t : project_.session.tracks) {
                    notes_n += t.notes.size();
                    if (!t.gated) ++active_n;
                }
                std::snprintf(buf, sizeof(buf), "MIDI ready — %zu tracks, %zu quantized notes", active_n, notes_n);
            }
            status_msg_ = buf;
        } else if (new_single.has_value()) {
            const auto sk  = new_single->first;
            const auto idx = static_cast<size_t>(sk);
            project_.session.raw_transcriptions[idx] = std::move(new_single->second);
            project_.session.track_force_active[idx] = true;
            if (project_.session.workflow_stage < WorkflowStage::Transcribed) {
                project_.session.workflow_stage = WorkflowStage::Transcribed;
                view_stage_                     = WorkflowStage::Transcribed;
            }
            on_tracks_or_edits_changed(false);
            select_stem(sk);
            status_msg_ = std::string(stem_spec(sk).display_name) + ": " +
                          std::to_string(project_.session.tracks[idx].notes.size()) + " notes";
        }
    }

    std::vector<QueuedExternalAction> actions;
    {
        std::lock_guard<std::mutex> lk(ext_queue_mutex_);
        actions.swap(ext_queue_);
    }
    for (const auto& act : actions) {
        if (act.path.empty()) continue;
        const auto ext = act.path.extension().string();
        if (act.action == "open_project" || ext == ".midifier" || ext == ".json") {
            load_project_file(act.path);
        } else if (act.action == "save_project") {
            save_project_file(act.path, true);
        } else if (act.action == "export_midi") {
            export_midi_file(act.path);
        } else if (act.action == "export_stems") {
            export_stems_folder(act.path, export_gated_stems_);
        } else if (ext == ".sf2" || ext == ".SF2") {
            if (audio_.load_soundfont(act.path)) {
                status_msg_ = "SoundFont: " + act.path.filename().string();
            }
        } else {
            start_open_audio_async(act.path);
        }
    }
}

double WorkstationUI::current_grid_step_sec(double ref_time_sec) const {
    const auto& grid = project_.session.beat_grid;
    double bpm       = grid.median_bpm > 1.0 ? grid.median_bpm : 120.0;
    for (const auto& seg : grid.tempo_segments) {
        if (seg.time_sec <= ref_time_sec + 1e-4) bpm = seg.bpm;
    }
    const double quarter_sec = 60.0 / std::clamp(bpm, 20.0, 300.0);
    const std::string& sub   = project_.session.track_cleanup[static_cast<size_t>(project_.ui.selected_stem)].quantize_subdivision;
    if (sub == "1/4") return quarter_sec;
    if (sub == "1/8") return quarter_sec * 0.5;
    if (sub == "1/8T") return quarter_sec / 3.0;
    if (sub == "1/16T") return quarter_sec / 6.0;
    return quarter_sec * 0.25;
}

double WorkstationUI::snap_time(double time_sec, bool bypass_snap) const {
    if (!project_.ui.snap_to_grid || bypass_snap || time_sec <= 0.0) {
        return std::max(0.0, time_sec);
    }
    const auto& beats = project_.session.beat_grid.beats_sec;
    const std::string& sub =
        project_.session.track_cleanup[static_cast<size_t>(project_.ui.selected_stem)].quantize_subdivision;
    int subdivs_per_beat = 4;
    if (sub == "1/4") subdivs_per_beat = 1;
    else if (sub == "1/8") subdivs_per_beat = 2;
    else if (sub == "1/8T") subdivs_per_beat = 3;
    else if (sub == "1/16T") subdivs_per_beat = 6;

    if (beats.size() >= 2) {
        auto it = std::upper_bound(beats.begin(), beats.end(), time_sec);
        if (it != beats.begin() && it != beats.end()) {
            const double b0   = *std::prev(it);
            const double b1   = *it;
            const double step = (b1 - b0) / static_cast<double>(subdivs_per_beat);
            if (step > 1e-4) {
                const double idx = std::round((time_sec - b0) / step);
                return std::max(0.0, b0 + idx * step);
            }
        }
    }

    const double step = current_grid_step_sec(time_sec);
    return std::max(0.0, std::round(time_sec / step) * step);
}

void WorkstationUI::format_musical_time(double time_sec, char* out_buf, size_t out_cap) const {
    const auto& grid = (view_stage_ == WorkflowStage::BeatSetup && !project_.session.source_beat_grid.beats_sec.empty())
                           ? project_.session.source_beat_grid
                           : project_.session.beat_grid;
    const int bpb    = std::max(1, grid.beats_per_bar);
    if (grid.beats_sec.size() >= 2) {
        auto it         = std::upper_bound(grid.beats_sec.begin(), grid.beats_sec.end(), time_sec);
        const int b_idx = std::max(0, static_cast<int>(std::distance(grid.beats_sec.begin(), it)) - 1);
        const int bar   = (b_idx / bpb) + 1;
        const int beat  = (b_idx % bpb) + 1;
        std::snprintf(out_buf, out_cap, "%03d:%d", bar, beat);
        return;
    }
    const double bpm        = grid.median_bpm > 1.0 ? grid.median_bpm : 120.0;
    const double total_beat = std::max(0.0, time_sec) * (bpm / 60.0);
    const int b_int         = static_cast<int>(total_beat);
    std::snprintf(out_buf, out_cap, "%03d:%d", (b_int / bpb) + 1, (b_int % bpb) + 1);
}

void WorkstationUI::handle_global_shortcuts() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) return;

    const bool ctrl  = io.KeyCtrl;
    const bool shift = io.KeyShift;

    if (is_busy() && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        cancel_active_job();
        return;
    }

    if (ctrl && !shift && ImGui::IsKeyPressed(ImGuiKey_Z)) {
        if (has_session_ && history_.undo(project_.session)) {
            apply_undo_redo_sync();
        }
    } else if ((ctrl && shift && ImGui::IsKeyPressed(ImGuiKey_Z)) || (ctrl && ImGui::IsKeyPressed(ImGuiKey_Y))) {
        if (has_session_ && history_.redo(project_.session)) {
            apply_undo_redo_sync();
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_S)) {
        if (has_session_) {
            if (!current_project_path_.empty()) save_project_file(current_project_path_, save_embed_stems_);
            else if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
            else {
                popup_mode_      = PathPopupMode::SaveProject;
                open_popup_next_ = true;
            }
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_O)) {
        if (!is_busy()) {
            if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
            else {
                popup_mode_      = PathPopupMode::OpenAudio;
                open_popup_next_ = true;
            }
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_E)) {
        if (has_session_ && project_.session.workflow_stage == WorkflowStage::Transcribed) {
            if (dialog_hooks_.export_midi_dialog) dialog_hooks_.export_midi_dialog();
            else {
                popup_mode_      = PathPopupMode::ExportMidi;
                open_popup_next_ = true;
            }
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_Space)) {
        if (has_session_) audio_.toggle_play_pause();
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_KeypadDivide)) {
        if (has_session_) {
            project_.ui.loop_enabled = !project_.ui.loop_enabled;
            if (view_stage_ == WorkflowStage::BeatSetup) {
                audio_.set_loop(project_.ui.loop_enabled, project_.session.song_start_sec, project_.session.song_end_sec);
            } else {
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_Keypad0)) {
        if (has_session_) {
            audio_.seek_seconds(0.0);
            snap_scroll_to_playhead_ = true;
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_Keypad1)) {
        if (has_session_) {
            const double start_t = (view_stage_ == WorkflowStage::BeatSetup)
                                       ? project_.session.song_start_sec
                                       : project_.ui.loop_start_sec;
            audio_.seek_seconds(std::max(0.0, start_t));
            snap_scroll_to_playhead_ = true;
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_Keypad3)) {
        if (has_session_) {
            const double end_t = (view_stage_ == WorkflowStage::BeatSetup)
                                     ? project_.session.song_end_sec
                                     : project_.ui.loop_end_sec;
            audio_.seek_seconds(std::max(0.0, end_t));
            snap_scroll_to_playhead_ = true;
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_C)) {
        if (has_session_) audio_.set_metronome(!audio_.metronome_enabled());
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_P)) {
        if (has_session_ && view_stage_ == WorkflowStage::Transcribed) {
            project_.ui.show_piano_roll = !project_.ui.show_piano_roll;
            if (project_.ui.show_piano_roll) rebuild_selected_spectrogram();
        }
    } else if (view_stage_ == WorkflowStage::BeatSetup && !ctrl &&
               (ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Backspace))) {
        auto& g = project_.session.source_beat_grid;
        if (has_session_ && selected_pivot_index_ >= 0 &&
            selected_pivot_index_ < static_cast<int>(g.bar_pivots.size()) &&
            g.bar_pivots.size() > 1) {
            const double src_dur = std::max(
                0.5, project_.session.source_audio.empty() ? project_.session.duration_sec
                                                           : project_.session.source_audio.duration_sec());
            const auto before = capture_beat_snapshot();
            if (remove_bar_pivot(g, static_cast<size_t>(selected_pivot_index_), src_dur, project_.session.dynamic_tempo)) {
                project_.session.beat_grid = slice_beat_grid(
                    g, project_.session.song_start_sec, project_.session.song_end_sec, project_.session.dynamic_tempo);
                audio_.update_beat_grid(g);
                record_beat_edit("Remove Bar Pivot", before);
                selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
            }
        }
    } else if (project_.ui.show_piano_roll && view_stage_ == WorkflowStage::Transcribed) {
        if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_1)) tool_ = PianoRollTool::Select;
        else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_2)) tool_ = PianoRollTool::Draw;
        else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_3)) tool_ = PianoRollTool::Erase;
        else if (!ctrl && (ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Backspace))) {
            if (!selected_note_ids_.empty()) {
                if (auto cmd = make_delete_notes_cmd(project_.session, project_.ui.selected_stem, selected_note_ids_)) {
                    history_.execute(std::move(cmd), project_.session);
                    selected_note_ids_.clear();
                    audio_.update_midi_schedule(project_.session);
                }
            }
        }
    } else if (view_stage_ == WorkflowStage::StemsReady || view_stage_ == WorkflowStage::Transcribed) {
        if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_1)) timeline_tool_ = TimelineTool::Seek;
        else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_2)) timeline_tool_ = TimelineTool::Silence;
    }
}

// ============================================================================
// Pro-DAW Single-Row Top Bar (Files | Stepper + CTA | Transport + LCD | Bus + Theme)
// ============================================================================
void WorkstationUI::render_top_toolbar() {
    const auto& th = current_daw_theme();
    auto open_modal = [&](PathPopupMode mode, const std::string& default_path) {
        popup_mode_      = mode;
        open_popup_next_ = true;
        std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "%s", default_path.c_str());
    };

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
    ImGui::BeginChild("##TopBar", ImVec2(0.0f, 46.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    const bool busy = is_busy();

    // 1. File Action Icons
    ImGui::BeginDisabled(busy);
    if (ui_icons::icon_button("##open_audio", Icon::FolderOpen, "Open Audio File (Ctrl+O)", false, th.accent, ImVec2(30.0f, 28.0f))) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else open_modal(PathPopupMode::OpenAudio, "");
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 4.0f);
    if (ui_icons::icon_button("##proj_menu", Icon::Save, "Project (Load / Save / Export Stems)", false, th.accent, ImVec2(30.0f, 28.0f))) {
        ImGui::OpenPopup("ProjectMenuPopup");
    }
    if (ImGui::BeginPopup("ProjectMenuPopup")) {
        if (ImGui::MenuItem("Open .midifier Project...", nullptr, false, !busy)) {
            if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
            else open_modal(PathPopupMode::OpenProject, "session.midifier");
        }
        if (ImGui::MenuItem("Save Project", "Ctrl+S", false, has_session_ && !busy)) {
            if (!current_project_path_.empty()) save_project_file(current_project_path_, save_embed_stems_);
            else if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
            else open_modal(PathPopupMode::SaveProject, "session.midifier");
        }
        if (ImGui::MenuItem("Save Project As...", nullptr, false, has_session_ && !busy)) {
            open_modal(PathPopupMode::SaveProject,
                       current_project_path_.empty() ? "session.midifier" : current_project_path_.string());
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Export Stems (WAV)...", nullptr, false,
                            has_session_ && !busy && project_.session.workflow_stage >= WorkflowStage::StemsReady)) {
            open_modal(PathPopupMode::ExportStems, "output/stems");
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Quit")) {
            quit_requested_ = true;
        }
        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 4.0f);
    const bool can_export_midi = has_session_ && !busy && project_.session.workflow_stage == WorkflowStage::Transcribed;
    ImGui::BeginDisabled(!can_export_midi);
    if (ui_icons::icon_button("##export_mid", Icon::ExportMidi, "Export Quantized MIDI (.mid) [Ctrl+E]", false, th.accent, ImVec2(30.0f, 28.0f))) {
        if (dialog_hooks_.export_midi_dialog) dialog_hooks_.export_midi_dialog();
        else open_modal(PathPopupMode::ExportMidi, "output/song.mid");
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 10.0f);
    ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
    ImGui::SameLine(0.0f, 10.0f);

    // 2. 3-Step Guided Workflow Stepper + Primary Next-Step CTA
    if (has_session_) {
        const WorkflowStage reached = project_.session.workflow_stage;
        auto step_pill = [&](const char* id, const char* num, const char* name, WorkflowStage st, bool enabled) {
            const bool is_cur  = (view_stage_ == st);
            const bool is_done = (reached > st);
            ImGui::BeginDisabled(!enabled || busy);
            ImVec4 bg  = is_cur ? th.accent
                                : (is_done ? detail::with_alpha(th.cta_green, th.is_light ? 0.22f : 0.28f) : th.bg_input);
            ImVec4 hov = detail::lift(bg, th.is_light ? -0.05f : 0.08f);
            ImVec4 txt = is_cur ? detail::contrast_ink(bg)
                                : (is_done ? th.text_primary : th.text_secondary);
            ImGui::PushStyleColor(ImGuiCol_Button, bg);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hov);
            ImGui::PushStyleColor(ImGuiCol_Text, txt);
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), " %s %s ##%s", num, name, id);
            if (ImGui::Button(lbl, ImVec2(0.0f, 28.0f))) {
                set_view_stage(st);
            }
            // Crisp completion dot on done steps
            if (is_done && !is_cur) {
                const ImVec2 b0 = ImGui::GetItemRectMin();
                const ImVec2 b1 = ImGui::GetItemRectMax();
                ImGui::GetWindowDrawList()->AddRect(b0, b1, detail::to_u32(th.cta_green, 0.55f), 5.0f, 0, 1.0f);
            }
            ImGui::PopStyleColor(3);
            ImGui::EndDisabled();
        };

        step_pill("s1", "1", "Beat & Trim", WorkflowStage::BeatSetup, !project_.session.source_audio.empty());
        ImGui::SameLine(0.0f, 3.0f);
        step_pill("s2", "2", "Stems", WorkflowStage::StemsReady, reached >= WorkflowStage::StemsReady);
        ImGui::SameLine(0.0f, 3.0f);
        step_pill("s3", "3", "MIDI", WorkflowStage::Transcribed, reached >= WorkflowStage::Transcribed);

        ImGui::SameLine(0.0f, 10.0f);

        // Context-Sensitive Primary Action Button
        ImGui::BeginDisabled(busy);
        if (view_stage_ == WorkflowStage::BeatSetup) {
            if (ui_icons::icon_text_button("##cta_sep", Icon::Layers, "Decompose Stems",
                                           "Separate stems strictly inside Start..End range",
                                           true, th.cta_green, 28.0f)) {
                start_separate_stems_async();
            }
            ImGui::SameLine(0.0f, 5.0f);
            static const char* kSepModels[] = {"HTDemucs 6s (Fast)", "Hybrid (Smart 12s)", "DeFormer 12s (Full)"};
            ImGui::SetNextItemWidth(152.0f);
            ImGui::Combo("##sep_model", &separator_model_mode_, kSepModels, IM_ARRAYSIZE(kSepModels));
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "HTDemucs 6s (Fast): ~35-50x faster (Drums, Bass, Vocals, Piano, Guitar, Keys/Other)\n"
                    "Hybrid (Smart 12s): HTDemucs pre-pass extracts Drums/Bass/Vocals/Piano & scans song;\n"
                    "  DeFormer runs ONLY on windows with Guitar or Keys/Strings/Brass (bypasses quiet sections!)\n"
                    "DeFormer 12s (Full): Full 12-stem DeFormer-S across entire song");
            }
            ImGui::SameLine(0.0f, 3.0f);
            if (ui_icons::icon_button("##sep_opts", Icon::Gear, "Separation speed & stem selection", false, th.accent, ImVec2(28.0f, 28.0f))) {
                ImGui::OpenPopup("SeparationOptionsPopup");
            }
            if (ImGui::BeginPopup("SeparationOptionsPopup")) {
                ImGui::TextDisabled("Separator Model");
                ImGui::SetNextItemWidth(205.0f);
                ImGui::Combo("##sep_model_pop", &separator_model_mode_, kSepModels, IM_ARRAYSIZE(kSepModels));
                ImGui::Separator();
                ImGui::TextDisabled("Window Overlap Preset");
                static const char* kSpeedModes[] = {"Balanced (50% overlap)", "Fast (25% overlap)", "Turbo (12.5% overlap)"};
                ImGui::SetNextItemWidth(205.0f);
                ImGui::Combo("##spd", &separation_speed_mode_, kSpeedModes, IM_ARRAYSIZE(kSpeedModes));
                if (separator_model_mode_ == 0) {
                    ImGui::Separator();
                    ImGui::TextDisabled("HTDemucs 6-Stem Output:");
                    ImGui::TextUnformatted("Drums, Bass, Vocals, Piano,");
                    ImGui::TextUnformatted("Electric Guitar, Keys & Synth (Other)");
                } else {
                    if (separator_model_mode_ == 1) {
                        ImGui::Separator();
                        ImGui::TextDisabled("Hybrid Pre-Pass: HTDemucs handles Drums/Bass/");
                        ImGui::TextDisabled("Vocals/Piano; DeFormer refines active Guitar/Other");
                    } else {
                        ImGui::Checkbox("Auto-prune silent stems (4 probes)", &auto_prune_silent_);
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Probes 4 spread-out windows first and skips decoding silent (< -54 dB) stems on remaining windows");
                        }
                    }
                    ImGui::Separator();
                    ImGui::TextDisabled(separator_model_mode_ == 1 ? "Enabled Stems (Hybrid)" : "Stems to Decode (DeFormer-S)");
                    if (ImGui::SmallButton("Default 10")) stem_decode_mask_ = kStemMaskDefault10;
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Band 7")) stem_decode_mask_ = kStemMaskBand7;
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Core 4")) stem_decode_mask_ = kStemMaskCore4;
                    ImGui::SameLine();
                    if (ImGui::SmallButton("All 12")) stem_decode_mask_ = kStemMaskAll12;
                    ImGui::Separator();
                    for (int k = 0; k < kNumStems; ++k) {
                        bool en = (stem_decode_mask_ & (1u << k)) != 0;
                        if (ImGui::Checkbox(kStemRouting[static_cast<size_t>(k)].display_name, &en)) {
                            const uint16_t next = en ? static_cast<uint16_t>(stem_decode_mask_ | (1u << k))
                                                     : static_cast<uint16_t>(stem_decode_mask_ & ~(1u << k));
                            if (next != 0) stem_decode_mask_ = next;
                        }
                    }
                }
                ImGui::EndPopup();
            }
        } else if (view_stage_ == WorkflowStage::StemsReady || stems_dirty_since_amt_) {
            const char* cta_lbl = (view_stage_ == WorkflowStage::StemsReady) ? "Transcribe MIDI" : "Re-Transcribe";
            if (ui_icons::icon_text_button("##cta_amt", Icon::MusicNote, cta_lbl,
                                           "Transcribe active stems (respecting silenced parts) & auto-quantize",
                                           true, th.accent, 28.0f)) {
                start_transcribe_midi_async();
            }
            ImGui::SameLine(0.0f, 5.0f);
            ImGui::SetNextItemWidth(64.0f);
            static constexpr std::array<const char*, 5> kQGrids = {"1/16", "1/8", "1/8T", "1/16T", "1/4"};
            if (ImGui::BeginCombo("##auto_q", auto_quantize_grid_.c_str())) {
                for (const char* q : kQGrids) {
                    if (ImGui::Selectable(q, auto_quantize_grid_ == q)) {
                        auto_quantize_grid_ = q;
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Auto-quantize grid applied on MIDI transcription");
            }
        }
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, 10.0f);
        ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
        ImGui::SameLine(0.0f, 10.0f);

        // 3. Compact Icon Transport
        if (ui_icons::icon_button("##skip0", Icon::SkipStart, "Jump to Start (Numpad 1 / Numpad 0 = 0:00)",
                                  false, th.accent, ImVec2(28.0f, 28.0f))) {
            audio_.seek_seconds(view_stage_ == WorkflowStage::BeatSetup ? project_.session.song_start_sec : 0.0);
            snap_scroll_to_playhead_ = true;
        }
        ImGui::SameLine(0.0f, 3.0f);
        const bool playing = audio_.is_playing();
        if (ui_icons::icon_button("##play", playing ? Icon::Pause : Icon::Play,
                                  playing ? "Pause (Space)" : "Play (Space)",
                                  playing, th.cta_green, ImVec2(36.0f, 28.0f))) {
            audio_.toggle_play_pause();
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##stop", Icon::Stop, "Stop", false, th.accent, ImVec2(28.0f, 28.0f))) {
            audio_.stop();
            if (view_stage_ == WorkflowStage::BeatSetup) {
                audio_.seek_seconds(project_.session.song_start_sec);
            }
            snap_scroll_to_playhead_ = true;
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##loop", Icon::Loop, "Toggle Loop Between Markers [Numpad /]",
                                  project_.ui.loop_enabled, th.accent, ImVec2(28.0f, 28.0f))) {
            project_.ui.loop_enabled = !project_.ui.loop_enabled;
            if (view_stage_ == WorkflowStage::BeatSetup) {
                audio_.set_loop(project_.ui.loop_enabled, project_.session.song_start_sec, project_.session.song_end_sec);
            } else {
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
        }
        ImGui::SameLine(0.0f, 3.0f);
        const bool click_on = audio_.metronome_enabled();
        if (ui_icons::icon_button("##click", Icon::Metronome, "Toggle Metronome Click [C]",
                                  click_on, th.warning_gold, ImVec2(28.0f, 28.0f))) {
            audio_.set_metronome(!click_on);
        }
        if (click_on) {
            ImGui::SameLine(0.0f, 4.0f);
            float clk_pct = project_.ui.metronome_volume * 100.0f;
            char clk_lbl[24];
            std::snprintf(clk_lbl, sizeof(clk_lbl), "Clk %.0f%%", clk_pct);
            if (daw_widgets::daw_fader("##click_vol", &clk_pct, 0.0f, 250.0f, 120.0f,
                                       ImVec2(72.0f, 28.0f), th.warning_gold, clk_lbl)) {
                project_.ui.metronome_volume = std::clamp(clk_pct / 100.0f, 0.0f, 2.5f);
                audio_.set_metronome_volume(project_.ui.metronome_volume);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Metronome Click Volume: %.0f%% (double-click to reset)", project_.ui.metronome_volume * 100.0f);
            }
        }

        // 4. Recessed Hardware OLED Transport LCD Readout (Bar:Beat | Time | BPM)
        ImGui::SameLine(0.0f, 8.0f);
        {
            const double pos_s = audio_.position_seconds();
            char mus_buf[24]{};
            char clk_buf[24]{};
            format_musical_time(pos_s, mus_buf, sizeof(mus_buf));
            format_short_clock(pos_s, clk_buf, sizeof(clk_buf));

            const float lcd_w = 136.0f;
            const float lcd_h = 28.0f;
            const ImVec2 lp0  = ImGui::GetCursorScreenPos();
            const ImVec2 lp1(lp0.x + lcd_w, lp0.y + lcd_h);
            ImGui::Dummy(ImVec2(lcd_w, lcd_h));

            ImDrawList* tdl = ImGui::GetWindowDrawList();
            tdl->AddRectFilled(lp0, lp1, detail::to_u32(th.bg_lcd), 5.0f);
            tdl->AddRect(lp0, lp1, detail::to_u32(playing ? th.cta_green : th.border, playing ? 0.72f : 0.70f), 5.0f, 0, 1.0f);

            // Playing LED dot
            const ImVec2 dot_c(lp0.x + 9.0f, lp0.y + lcd_h * 0.5f);
            tdl->AddCircleFilled(dot_c, 3.0f, detail::to_u32(playing ? th.cta_green : th.text_disabled, playing ? 1.0f : 0.45f), 10);

            ImFont* mono = ui_fonts().mono ? ui_fonts().mono : ImGui::GetFont();
            const float fsize = mono->LegacySize > 0.0f ? mono->LegacySize : ImGui::GetFontSize();
            const float ty    = lp0.y + (lcd_h - fsize) * 0.5f;
            const ImU32 mus_c = detail::to_u32(th.is_light ? ImVec4(0.42f, 0.86f, 1.0f, 1.0f) : th.accent);
            const ImU32 clk_c = detail::to_u32(th.is_light ? ImVec4(0.70f, 0.76f, 0.86f, 1.0f) : th.text_secondary);
            tdl->AddText(mono, fsize, ImVec2(lp0.x + 17.0f, ty), mus_c, mus_buf);
            tdl->AddText(mono, fsize * 0.90f, ImVec2(lp0.x + 73.0f, ty + 1.0f), clk_c, clk_buf);
        }

        // Right-aligned Independent Bus Faders + View Toggles + Theme Switcher
        const bool show_midi_vol  = (view_stage_ == WorkflowStage::Transcribed);
        const float right_group_w = (busy ? 56.0f : 0.0f) + (show_midi_vol ? 356.0f : 236.0f);
        const float target_x      = ImGui::GetWindowWidth() - right_group_w;
        if (target_x > ImGui::GetCursorPosX() + 10.0f) {
            ImGui::SameLine(target_x);
        } else {
            ImGui::SameLine(0.0f, 8.0f);
        }

        if (busy) {
            const float pct = worker_progress_.load(std::memory_order_relaxed) * 100.0f;
            char pbuf[32];
            std::snprintf(pbuf, sizeof(pbuf), "%.0f%%##gpupill", pct);
            ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
            ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
            if (ImGui::Button(pbuf, ImVec2(48.0f, 28.0f))) {
                progress_overlay_minimized_ = !progress_overlay_minimized_;
            }
            ImGui::PopStyleColor(2);
            ImGui::SameLine(0.0f, 4.0f);
        }

        // Independent Original Audio Bus Fader
        if (ui_icons::icon_button("##aud_mute",
                                  project_.ui.audio_muted ? Icon::SpeakerMute : Icon::Speaker,
                                  project_.ui.audio_muted ? "Unmute Original Audio" : "Mute Original Audio",
                                  project_.ui.audio_muted, th.danger, ImVec2(26.0f, 28.0f))) {
            project_.ui.audio_muted = !project_.ui.audio_muted;
            audio_.set_audio_muted(project_.ui.audio_muted);
        }
        ImGui::SameLine(0.0f, 3.0f);
        {
            float av_pct = project_.ui.audio_volume * 100.0f;
            char albl[24];
            std::snprintf(albl, sizeof(albl), "Aud %.0f%%", av_pct);
            if (daw_widgets::daw_fader("##aud_vol", &av_pct, 0.0f, 150.0f, 85.0f,
                                       ImVec2(86.0f, 28.0f), th.accent, albl, project_.ui.audio_muted)) {
                project_.ui.audio_volume = std::clamp(av_pct / 100.0f, 0.0f, 1.5f);
                project_.ui.audio_muted  = false;
                audio_.set_audio_muted(false);
                audio_.set_audio_volume(project_.ui.audio_volume);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Original Audio Volume: %.0f%% (wheel to nudge, double-click to reset)", project_.ui.audio_volume * 100.0f);
            }
        }

        // Independent SoundFont MIDI Bus Fader (Stage 3)
        if (show_midi_vol) {
            ImGui::SameLine(0.0f, 6.0f);
            if (ui_icons::icon_button("##mid_mute", Icon::MusicNote,
                                      project_.ui.midi_muted ? "Unmute MIDI Synth" : "Mute MIDI Synth",
                                      project_.ui.midi_muted, th.danger, ImVec2(26.0f, 28.0f))) {
                project_.ui.midi_muted = !project_.ui.midi_muted;
                audio_.set_midi_muted(project_.ui.midi_muted);
            }
            ImGui::SameLine(0.0f, 3.0f);
            float mv_pct = project_.ui.midi_volume * 100.0f;
            char mlbl[24];
            std::snprintf(mlbl, sizeof(mlbl), "MID %.0f%%", mv_pct);
            if (daw_widgets::daw_fader("##mid_vol", &mv_pct, 0.0f, 150.0f, 85.0f,
                                       ImVec2(86.0f, 28.0f), th.accent_secondary, mlbl, project_.ui.midi_muted)) {
                project_.ui.midi_volume = std::clamp(mv_pct / 100.0f, 0.0f, 1.5f);
                project_.ui.midi_muted  = false;
                audio_.set_midi_muted(false);
                audio_.set_midi_volume(project_.ui.midi_volume);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("MIDI Synth Volume: %.0f%% (wheel to nudge, double-click to reset)", project_.ui.midi_volume * 100.0f);
            }
        }

        ImGui::SameLine(0.0f, 6.0f);
        const bool can_pr = (view_stage_ == WorkflowStage::Transcribed);
        ImGui::BeginDisabled(!can_pr);
        if (ui_icons::icon_button("##toggle_pr", Icon::PianoKeys,
                                  "Show / Hide Piano Roll [P]",
                                  project_.ui.show_piano_roll && can_pr, th.accent, ImVec2(28.0f, 28.0f))) {
            project_.ui.show_piano_roll = !project_.ui.show_piano_roll;
            if (project_.ui.show_piano_roll) rebuild_selected_spectrogram();
        }
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, 3.0f);
        const bool can_insp = (view_stage_ >= WorkflowStage::StemsReady);
        ImGui::BeginDisabled(!can_insp);
        if (ui_icons::icon_button("##toggle_insp", Icon::Sliders,
                                  "Track Settings Drawer",
                                  project_.ui.show_inspector && can_insp, th.accent, ImVec2(28.0f, 28.0f))) {
            project_.ui.show_inspector = !project_.ui.show_inspector;
        }
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##theme_btn", Icon::Palette,
                                  "Color Theme (7 DAW Studio Palettes)",
                                  false, th.accent, ImVec2(28.0f, 28.0f))) {
            ImGui::OpenPopup("DawThemePickerPopup");
        }
    } else {
        // Brand emblem + title when empty
        const ImVec2 ep = ImGui::GetCursorScreenPos();
        daw_widgets::draw_midifier_emblem(ImGui::GetWindowDrawList(), ImVec2(ep.x + 14.0f, ep.y + 14.0f), 26.0f);
        ImGui::Dummy(ImVec2(30.0f, 28.0f));
        ImGui::SameLine(0.0f, 6.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.accent, "MIDIFIER");
        ImGui::SameLine(0.0f, 12.0f);
        ImGui::TextDisabled("%s", status_msg_.c_str());

        // Right-aligned Theme Switcher on Welcome Bar too
        const float tx = ImGui::GetWindowWidth() - 40.0f;
        if (tx > ImGui::GetCursorPosX() + 10.0f) {
            ImGui::SameLine(tx);
            if (ui_icons::icon_button("##theme_btn_empty", Icon::Palette,
                                      "Color Theme (7 DAW Studio Palettes)",
                                      false, th.accent, ImVec2(28.0f, 28.0f))) {
                ImGui::OpenPopup("DawThemePickerPopup");
            }
        }
    }

    // Shared DAW Theme Switcher Popup
    if (ImGui::BeginPopup("DawThemePickerPopup")) {
        ImGui::TextDisabled("STUDIO COLOR THEMES");
        ImGui::Separator();
        const DawThemeId cur_id = current_daw_theme_id();
        for (const auto& candidate : daw_theme_catalog()) {
            if (daw_widgets::draw_theme_picker_row(candidate, candidate.id == cur_id)) {
                set_theme(candidate.id, true);
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::EndPopup();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Subtle Bottom Studio Status Bar (GPU Status | Shortcuts | Clickable Theme Pill)
// ============================================================================
void WorkstationUI::render_status_bar() {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 3.0f));
    ImGui::BeginChild("##StatusBar", ImVec2(0.0f, 24.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 dp = ImGui::GetCursorScreenPos();
    const bool busy = is_busy();
    dl->AddCircleFilled(ImVec2(dp.x + 5.0f, dp.y + 8.5f), 3.6f,
                        detail::to_u32(busy ? th.warning_gold : th.cta_green, 0.95f), 12);
    ImGui::Dummy(ImVec2(14.0f, 16.0f));
    ImGui::SameLine(0.0f, 4.0f);

    if (has_session_ && !project_.session.gpu_device_name.empty()) {
        ImGui::TextColored(th.text_secondary, "%s", project_.session.gpu_device_name.c_str());
        ImGui::SameLine(0.0f, 8.0f);
        ImGui::TextDisabled("|");
        ImGui::SameLine(0.0f, 8.0f);
    }
    ImGui::TextDisabled("%s", status_msg_.c_str());

    // Right-aligned clickable Theme Pill
    char theme_pill[64];
    std::snprintf(theme_pill, sizeof(theme_pill), "Theme: %s", th.name);
    const float pill_w = ImGui::CalcTextSize(theme_pill).x + 28.0f;
    const float rx     = ImGui::GetWindowWidth() - pill_w - 8.0f;
    if (rx > ImGui::GetCursorPosX() + 16.0f) {
        ImGui::SameLine(rx);
        const ImVec2 tp = ImGui::GetCursorScreenPos();
        dl->AddCircleFilled(ImVec2(tp.x + 6.0f, tp.y + 8.5f), 4.0f, detail::to_u32(th.accent), 12);
        ImGui::Dummy(ImVec2(14.0f, 16.0f));
        ImGui::SameLine(0.0f, 2.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::with_alpha(th.accent, 0.18f));
        ImGui::PushStyleColor(ImGuiCol_Text, th.text_secondary);
        if (ImGui::SmallButton(theme_pill)) {
            ImGui::OpenPopup("StatusThemePopup");
        }
        ImGui::PopStyleColor(3);
    }

    if (ImGui::BeginPopup("StatusThemePopup")) {
        ImGui::TextDisabled("STUDIO COLOR THEMES");
        ImGui::Separator();
        const DawThemeId cur_id = current_daw_theme_id();
        for (const auto& candidate : daw_theme_catalog()) {
            if (daw_widgets::draw_theme_picker_row(candidate, candidate.id == cur_id)) {
                set_theme(candidate.id, true);
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::EndPopup();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Studio Welcome Hero Landing View (Drag & Drop + Quick Theme Switcher)
// ============================================================================
void WorkstationUI::render_empty_landing() {
    const auto& th     = current_daw_theme();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 card(std::min(600.0f, avail.x - 40.0f), 362.0f);
    ImGui::SetCursorPos(ImVec2(std::max(12.0f, (avail.x - card.x) * 0.5f),
                               std::max(12.0f, (avail.y - card.y) * 0.44f)));

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 12.0f);
    ImGui::BeginChild("##EmptyCard", card, ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const ImVec2 c0   = ImGui::GetWindowPos();
    const ImVec2 c1(c0.x + card.x, c0.y + card.y);

    // Subtle top accent gradient strip along card roof
    dl->AddRectFilledMultiColor(
        ImVec2(c0.x + 2.0f, c0.y + 1.0f),
        ImVec2(c1.x - 2.0f, c0.y + 4.0f),
        detail::to_u32(th.accent, 0.90f),
        detail::to_u32(th.cta_green, 0.90f),
        detail::to_u32(th.cta_green, 0.90f),
        detail::to_u32(th.accent, 0.90f));

    // Centered Vector Midifier Studio Emblem
    const ImVec2 emb_c(c0.x + card.x * 0.5f, c0.y + 56.0f);
    daw_widgets::draw_midifier_emblem(dl, emb_c, 64.0f);

    ImGui::SetCursorPosY(98.0f);
    ImFont* title_font = ui_fonts().title ? ui_fonts().title : ImGui::GetFont();
    ImGui::PushFont(title_font);
    const char* title = "Drop an Audio File to Begin";
    ImGui::SetCursorPosX((card.x - ImGui::CalcTextSize(title).x) * 0.5f);
    ImGui::TextColored(th.text_primary, "%s", title);
    ImGui::PopFont();

    ImGui::Spacing();
    const char* sub = "Native Vulkan AI stem separation, beat alignment & per-track MIDI transcription";
    ImGui::SetCursorPosX((card.x - ImGui::CalcTextSize(sub).x) * 0.5f);
    ImGui::TextColored(th.text_secondary, "%s", sub);

    // 3 visual workflow step badges
    ImGui::SetCursorPosY(164.0f);
    {
        const char* steps[3] = {"1  Beat & Trim", "2  Decompose Stems", "3  Quantized MIDI"};
        const ImVec4 scols[3] = {th.warning_gold, th.cta_green, th.accent};
        const float chip_w = 162.0f;
        const float chip_h = 26.0f;
        const float gap    = 10.0f;
        const float total_w = chip_w * 3.0f + gap * 2.0f;
        const float sx0     = c0.x + (card.x - total_w) * 0.5f;
        const float sy0     = c0.y + 166.0f;
        for (int i = 0; i < 3; ++i) {
            const ImVec2 p0(sx0 + static_cast<float>(i) * (chip_w + gap), sy0);
            const ImVec2 p1(p0.x + chip_w, p0.y + chip_h);
            dl->AddRectFilled(p0, p1, detail::to_u32(th.bg_input, 0.85f), 13.0f);
            dl->AddRect(p0, p1, detail::to_u32(scols[i], 0.55f), 13.0f, 0, 1.0f);
            dl->AddCircleFilled(ImVec2(p0.x + 12.0f, 0.5f * (p0.y + p1.y)), 3.5f, detail::to_u32(scols[i]), 10);
            const ImVec2 ts = ImGui::CalcTextSize(steps[i]);
            dl->AddText(ImVec2(p0.x + 22.0f, 0.5f * (p0.y + p1.y) - ts.y * 0.5f),
                        detail::to_u32(th.text_primary), steps[i]);
        }
    }

    // Primary Open Audio + Open Project buttons
    ImGui::SetCursorPosY(218.0f);
    const float btn_pair_w = 278.0f;
    ImGui::SetCursorPosX((card.x - btn_pair_w) * 0.5f);
    ImGui::BeginDisabled(is_busy());
    if (ui_icons::icon_text_button("##land_open", Icon::FolderOpen, "Open Audio",
                                   "Open .wav, .mp3, or .flac", true, th.accent, 36.0f)) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else {
            popup_mode_      = PathPopupMode::OpenAudio;
            open_popup_next_ = true;
        }
    }
    ImGui::SameLine(0.0f, 12.0f);
    if (ui_icons::icon_text_button("##land_proj", Icon::Save, "Open Project",
                                   "Load saved .midifier project", false, th.bg_button, 36.0f)) {
        if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
        else {
            popup_mode_      = PathPopupMode::OpenProject;
            open_popup_next_ = true;
        }
    }
    ImGui::EndDisabled();

    // Quick Theme Swatch Strip at bottom of Welcome Card
    ImGui::SetCursorPosY(282.0f);
    ImGui::Separator();
    ImGui::SetCursorPosY(294.0f);
    const char* t_hdr = "STUDIO THEME";
    ImGui::SetCursorPosX((card.x - ImGui::CalcTextSize(t_hdr).x) * 0.5f);
    ImGui::TextDisabled("%s", t_hdr);

    const float sw_w    = 26.0f;
    const float sw_gap  = 12.0f;
    const float sw_tot  = static_cast<float>(kNumDawThemes) * sw_w + static_cast<float>(kNumDawThemes - 1) * sw_gap;
    ImGui::SetCursorPos(ImVec2((card.x - sw_tot) * 0.5f, 316.0f));
    const DawThemeId cur_id = current_daw_theme_id();
    for (int i = 0; i < kNumDawThemes; ++i) {
        if (i > 0) ImGui::SameLine(0.0f, sw_gap);
        const auto& cand = daw_theme_catalog()[static_cast<size_t>(i)];
        const ImVec2 sp  = ImGui::GetCursorScreenPos();
        ImGui::PushID(500 + i);
        if (ImGui::InvisibleButton("##sw_pill", ImVec2(sw_w, sw_w))) {
            set_theme(cand.id, true);
        }
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        const ImVec2 sc(sp.x + sw_w * 0.5f, sp.y + sw_w * 0.5f);
        dl->AddCircleFilled(sc, 10.5f, detail::to_u32(cand.swatches[0]), 20);
        dl->AddCircleFilled(ImVec2(sc.x + 2.5f, sc.y + 2.0f), 5.2f, detail::to_u32(cand.swatches[1]), 16);
        dl->AddCircle(sc, (cand.id == cur_id || hov) ? 12.0f : 10.5f,
                      detail::to_u32(cand.id == cur_id ? th.accent : th.border), 20,
                      cand.id == cur_id ? 2.0f : 1.0f);
        if (hov) {
            ImGui::SetTooltip("%s — %s", cand.name, cand.subtitle);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Stage 1: Bar Pivots & Shadow Markers + Permanent Start / End Trim Canvas
// ============================================================================
void WorkstationUI::render_beat_setup_stage() {
    auto& sess      = project_.session;
    auto& grid      = sess.source_beat_grid;
    const double src_dur = std::max(0.5, sess.source_audio.empty() ? sess.duration_sec : sess.source_audio.duration_sec());
    if (sess.song_end_sec <= sess.song_start_sec + 0.1 || sess.song_end_sec > src_dur + 0.01) {
        sess.song_start_sec = std::clamp(sess.song_start_sec, 0.0, std::max(0.0, src_dur - 0.5));
        sess.song_end_sec   = src_dur;
    }

    // Ensure Pivot+Shadow model is initialized (handles legacy projects cleanly)
    if (grid.bar_pivots.empty()) {
        double seed = !grid.downbeats_sec.empty() ? grid.downbeats_sec.front()
                                                  : (!grid.beats_sec.empty() ? grid.beats_sec.front() : 0.0);
        grid.bar_pivots.push_back(BarPivot{std::max(0.0, seed),
                                           grid.median_bpm > 1.0 ? grid.median_bpm : 120.0,
                                           std::clamp(grid.beats_per_bar, 1, 16),
                                           grid.beat_unit > 0 ? grid.beat_unit : 4});
        rebuild_grid_from_pivots(grid, src_dur, sess.dynamic_tempo);
    }
    if (selected_pivot_index_ >= static_cast<int>(grid.bar_pivots.size())) {
        selected_pivot_index_ = static_cast<int>(grid.bar_pivots.size()) - 1;
    }

    auto notify_grid_edited = [&]() {
        sess.beat_grid = slice_beat_grid(grid, sess.song_start_sec, sess.song_end_sec, sess.dynamic_tempo);
        audio_.update_beat_grid(grid);
    };

    const auto& th = current_daw_theme();

    // 1. Compact Stage-1 Controls Strip (Undo/Redo, Selected Pivot BPM & Metrum Editor, +Pivot/-Pivot, Trim Readout, Zoom)
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##BeatControls", ImVec2(0.0f, 40.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    // Undo / Redo for all Stage 1 Pivot, BPM, Metrum & Trim operations
    ImGui::BeginDisabled(!history_.can_undo());
    if (ui_icons::icon_button("##b_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.undo(project_.session)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ui_icons::icon_button("##b_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.redo(project_.session)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();

    // Selected Pivot BPM & Metrum Editor (shown whenever a pivot is selected!)
    const bool has_sel_piv =
        (selected_pivot_index_ >= 0 && selected_pivot_index_ < static_cast<int>(grid.bar_pivots.size()));
    if (has_sel_piv) {
        const size_t spi = static_cast<size_t>(selected_pivot_index_);
        const auto&  pv  = grid.bar_pivots[spi];

        ImGui::SameLine(0.0f, 8.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.warning_gold, "P%zu", spi + 1);
        ImGui::SameLine(0.0f, 5.0f);
        ImGui::TextDisabled("BPM");
        ImGui::SameLine(0.0f, 4.0f);

        float bpm_f = static_cast<float>(pv.bpm > 1.0 ? pv.bpm : 120.0);
        ImGui::SetNextItemWidth(74.0f);
        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        if (ImGui::DragFloat("##bpm_drag", &bpm_f, 0.05f, 30.0f, 300.0f, "%.2f")) {
            if (!bpm_drag_active_) {
                bpm_drag_before_ = capture_beat_snapshot();
                bpm_drag_active_ = true;
            }
            set_pivot_tempo_and_meter(grid, spi, bpm_f, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        }
        if (ui_fonts().mono) ImGui::PopFont();
        if (bpm_drag_active_ && (ImGui::IsItemDeactivatedAfterEdit() || !ImGui::IsItemActive())) {
            record_beat_edit("Change Pivot BPM", bpm_drag_before_);
            bpm_drag_active_ = false;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("BPM of Pivot #%zu (drag any of its shadow bars to fine-tune live)", spi + 1);
        }

        ImGui::SameLine(0.0f, 3.0f);
        if (ImGui::Button("1/2x", ImVec2(36.0f, 24.0f))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 0.5, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Halve Pivot BPM", before);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Halve selected pivot BPM");
        ImGui::SameLine(0.0f, 2.0f);
        if (ImGui::Button("2x", ImVec2(26.0f, 24.0f))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 2.0, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Double Pivot BPM", before);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Double selected pivot BPM");

        ImGui::SameLine(0.0f, 6.0f);
        char cur_meter[16];
        std::snprintf(cur_meter, sizeof(cur_meter), "%d/%d", pv.beats_per_bar, pv.beat_unit);
        ImGui::SetNextItemWidth(56.0f);
        if (ImGui::BeginCombo("##meter_sel", cur_meter)) {
            for (const auto& opt : kMeterOptions) {
                const bool sel = (pv.beats_per_bar == opt.beats_per_bar && pv.beat_unit == opt.beat_unit);
                if (ImGui::Selectable(opt.label, sel)) {
                    const auto before = capture_beat_snapshot();
                    set_pivot_tempo_and_meter(grid, spi, pv.bpm, opt.beats_per_bar, opt.beat_unit, src_dur, sess.dynamic_tempo);
                    notify_grid_edited();
                    record_beat_edit("Change Pivot Metrum", before);
                }
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Time signature (metrum) for Pivot #%zu", spi + 1);

        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##db_prev", Icon::ChevronLeft, "Shift selected pivot left by 1 beat", false,
                                  ImVec4(0.2f, 0.5f, 0.8f, 1.0f), ImVec2(22.0f, 24.0f))) {
            const auto before  = capture_beat_snapshot();
            const double b_sec = 60.0 / std::clamp(pv.bpm, 30.0, 300.0);
            move_bar_pivot(grid, spi, pv.time_sec - b_sec, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Shift Pivot Left", before);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ui_icons::icon_button("##db_next", Icon::ChevronRight, "Shift selected pivot right by 1 beat", false,
                                  ImVec4(0.2f, 0.5f, 0.8f, 1.0f), ImVec2(22.0f, 24.0f))) {
            const auto before  = capture_beat_snapshot();
            const double b_sec = 60.0 / std::clamp(pv.bpm, 30.0, 300.0);
            move_bar_pivot(grid, spi, pv.time_sec + b_sec, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Shift Pivot Right", before);
        }
    } else {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("Click a Gold Pivot to edit its BPM & Metrum");
    }

    // Add / Remove Pivot Buttons
    ImGui::SameLine(0.0f, 8.0f);
    const ImVec4 piv_btn_bg = detail::with_alpha(th.warning_gold, th.is_light ? 0.28f : 0.34f);
    ImGui::PushStyleColor(ImGuiCol_Button, piv_btn_bg);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::with_alpha(th.warning_gold, th.is_light ? 0.42f : 0.48f));
    ImGui::PushStyleColor(ImGuiCol_Text, th.text_primary);
    if (ImGui::Button("+Pivot", ImVec2(56.0f, 24.0f))) {
        const auto before = capture_beat_snapshot();
        const double cur_t = std::clamp(audio_.position_seconds(), 0.0, src_dur);
        double target_t = cur_t;
        double best_d   = 0.18;
        for (double dbt : grid.downbeats_sec) {
            const double d = std::abs(dbt - cur_t);
            if (d < best_d) {
                best_d   = d;
                target_t = dbt;
            }
        }
        const size_t pi = add_or_promote_bar_pivot(grid, target_t, src_dur, sess.dynamic_tempo);
        selected_pivot_index_ = static_cast<int>(pi);
        notify_grid_edited();
        record_beat_edit("Add Bar Pivot", before);
    }
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Add a Pivot at the playhead (or promote nearest shadow bar)");
    }

    ImGui::SameLine(0.0f, 3.0f);
    const bool can_rm_piv = (grid.bar_pivots.size() > 1 && has_sel_piv);
    ImGui::BeginDisabled(!can_rm_piv);
    if (ImGui::Button("-Pivot", ImVec2(52.0f, 24.0f))) {
        const auto before = capture_beat_snapshot();
        if (remove_bar_pivot(grid, static_cast<size_t>(selected_pivot_index_), src_dur, sess.dynamic_tempo)) {
            selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
            notify_grid_edited();
            record_beat_edit("Remove Bar Pivot", before);
        }
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Remove selected Pivot (Delete) — previous pivot's shadows take over");
    }

    ImGui::SameLine(0.0f, 4.0f);
    if (ui_icons::icon_button("##reset_grid", Icon::Reset, "Reset pivots & Start/End to AI detection", false,
                              th.accent, ImVec2(24.0f, 24.0f))) {
        const auto before = capture_beat_snapshot();
        if (!sess.initial_beat_grid.beats_sec.empty()) {
            grid = sess.initial_beat_grid;
            if (grid.bar_pivots.empty()) {
                grid.bar_pivots.push_back(BarPivot{grid.downbeats_sec.empty() ? 0.0 : grid.downbeats_sec.front(),
                                                   grid.median_bpm > 1.0 ? grid.median_bpm : 120.0,
                                                   std::clamp(grid.beats_per_bar, 1, 16),
                                                   grid.beat_unit > 0 ? grid.beat_unit : 4});
                rebuild_grid_from_pivots(grid, src_dur, sess.dynamic_tempo);
            }
        }
        sess.song_start_sec   = 0.0;
        sess.song_end_sec     = src_dur;
        selected_pivot_index_ = 0;
        notify_grid_edited();
        record_beat_edit("Reset Beat Grid", before);
    }

    ImGui::SameLine(0.0f, 8.0f);
    char s_buf[24]{}, e_buf[24]{}, d_buf[24]{};
    format_short_clock(sess.song_start_sec, s_buf, sizeof(s_buf));
    format_short_clock(sess.song_end_sec, e_buf, sizeof(e_buf));
    format_short_clock(std::max(0.0, sess.song_end_sec - sess.song_start_sec), d_buf, sizeof(d_buf));
    if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
    ImGui::TextColored(th.cta_green, "START %s", s_buf);
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::TextColored(th.danger, "END %s", e_buf);
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::TextDisabled("(%s)", d_buf);
    if (ui_fonts().mono) ImGui::PopFont();

    // Right-aligned zoom & follow icons
    const float rz_x = ImGui::GetWindowWidth() - 102.0f;
    if (rz_x > ImGui::GetCursorPosX() + 10.0f) {
        ImGui::SameLine(rz_x);
    } else {
        ImGui::SameLine(0.0f, 10.0f);
    }
    if (ui_icons::icon_button("##b_zout", Icon::ZoomOut, "Zoom Out (Mouse Wheel)", false, th.accent, ImVec2(26.0f, 24.0f))) {
        beat_view_px_per_sec_ = std::clamp(beat_view_px_per_sec_ / 1.3f, 15.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 3.0f);
    if (ui_icons::icon_button("##b_zin", Icon::ZoomIn, "Zoom In (Mouse Wheel)", false, th.accent, ImVec2(26.0f, 24.0f))) {
        beat_view_px_per_sec_ = std::clamp(beat_view_px_per_sec_ * 1.3f, 15.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 3.0f);
    if (ui_icons::icon_button("##b_fol", Icon::Follow, "Follow Playhead", follow_playhead_,
                              th.accent, ImVec2(26.0f, 24.0f))) {
        follow_playhead_ = !follow_playhead_;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // 2. Full-Width Interactive Waveform + Bar Pivots / Shadows + Permanent START/END Handles
    ImGui::BeginChild("##BeatCanvasWrap", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const ImVec2 avail   = ImGui::GetContentRegionAvail();
    const float canvas_w = std::max(180.0f, avail.x - 4.0f);
    const float ruler_h  = 46.0f;
    const float scroll_h = 22.0f;
    const float hint_h   = 22.0f;
    const float wave_h   = std::max(140.0f, avail.y - ruler_h - scroll_h - hint_h - 14.0f);

    const float min_fit_px = std::clamp(canvas_w / static_cast<float>(src_dur), 15.0f, 220.0f);
    if (need_zoom_to_fit_) {
        beat_view_px_per_sec_ = std::max(min_fit_px, 65.0f);
        if (src_dur * beat_view_px_per_sec_ <= canvas_w * 1.15f) {
            beat_view_px_per_sec_ = min_fit_px;
        }
        beat_view_scroll_s_ = 0.0f;
        need_zoom_to_fit_   = false;
    }

    const float px_per_s = std::clamp(beat_view_px_per_sec_, 15.0f, 600.0f);
    const double play_s  = audio_.position_seconds();
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - beat_view_scroll_s_) * px_per_s;
        if (px < canvas_w * 0.05f || px > canvas_w * 0.92f) {
            beat_view_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing()) {
        const float px = static_cast<float>(play_s - beat_view_scroll_s_) * px_per_s;
        if (px > canvas_w * 0.78f || px < canvas_w * 0.04f) {
            beat_view_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.16f) / px_per_s));
        }
    }

    const float max_scroll = std::max(0.0f, static_cast<float>(src_dur) - (canvas_w / px_per_s) * 0.98f);
    beat_view_scroll_s_    = std::clamp(beat_view_scroll_s_, 0.0f, max_scroll);

    const double view_t0 = beat_view_scroll_s_;
    const double view_t1 = view_t0 + canvas_w / px_per_s;

    const ImVec2 origin   = ImGui::GetCursorScreenPos();
    const ImVec2 r_min    = origin;
    const ImVec2 r_max    = ImVec2(origin.x + canvas_w, origin.y + ruler_h);
    const ImVec2 w_min    = ImVec2(origin.x, r_max.y);
    const ImVec2 w_max    = ImVec2(origin.x + canvas_w, r_max.y + wave_h);
    const ImVec2 full_max = w_max;

    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Background fills (theme-aware + subtle studio top-to-bottom depth gradient)
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler), 4.0f, ImDrawFlags_RoundCornersTop);
    dl->AddRectFilledMultiColor(
        w_min, w_max,
        detail::to_u32(th.bg_canvas),
        detail::to_u32(th.bg_canvas),
        detail::to_u32(detail::lift(th.bg_canvas, th.is_light ? -0.025f : 0.015f)),
        detail::to_u32(detail::lift(th.bg_canvas, th.is_light ? -0.025f : 0.015f)));
    dl->AddLine(ImVec2(r_min.x, r_max.y), ImVec2(r_max.x, r_max.y), detail::to_u32(th.border), 1.0f);

    dl->PushClipRect(r_min, full_max, true);

    // Subtle alternating bar shading across active song region (Ableton / Logic arrangement feel!)
    for (size_t bar_i = 0; bar_i + 1 < grid.downbeats_sec.size(); bar_i += 2) {
        const float bx0 = time_to_x(grid.downbeats_sec[bar_i]);
        const float bx1 = time_to_x(grid.downbeats_sec[bar_i + 1]);
        if (bx1 < w_min.x || bx0 > w_max.x) continue;
        dl->AddRectFilled(ImVec2(std::max(w_min.x, bx0), w_min.y),
                          ImVec2(std::min(w_max.x, bx1), w_max.y),
                          detail::to_u32(th.bg_canvas_alt, th.is_light ? 0.35f : 0.28f));
    }

    // Dual-layer studio waveform across full song
    draw_waveform_envelope(dl, source_waveform_, w_min, w_max, view_t0, px_per_s, detail::to_u32(th.waveform_main, 0.92f));

    // Shaded trimmed intro & outro overlays
    const float sx = time_to_x(sess.song_start_sec);
    const float ex = time_to_x(sess.song_end_sec);
    if (sx > w_min.x) {
        const ImVec2 trim_max(std::min(sx, w_max.x), w_max.y);
        dl->AddRectFilled(w_min, trim_max, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, w_min, trim_max, detail::to_u32(th.trim_hatch), 12.0f);
    }
    if (ex < w_max.x) {
        const ImVec2 trim_min(std::max(ex, w_min.x), w_min.y);
        dl->AddRectFilled(trim_min, w_max, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, trim_min, w_max, detail::to_u32(th.trim_hatch), 12.0f);
    }

    // Subtle interior beat ticks ONLY inside the bottom 5px of the ruler (keeps waveform 100% uncluttered!)
    for (double bt : grid.beats_sec) {
        if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, r_max.y - 5.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.65f), 1.0f);
    }

    // Clean Bar Markers ONLY (1 marker per bar):
    //   Gold Solid Diamond   = Pivot (carries its own BPM & metrum; click to select, drag to move)
    //   Cyan Outlined Circle = Shadow bar (drag to live-adjust owning pivot's BPM; double-click to promote to Pivot)
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;

    for (size_t bar_i = 0; bar_i < grid.downbeats_sec.size(); ++bar_i) {
        const double bt = grid.downbeats_sec[bar_i];
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float x = time_to_x(bt);

        size_t piv_idx     = 0;
        const bool is_piv  = is_bar_pivot(grid, bt, &piv_idx, 0.025);
        const bool is_sel  = is_piv && (static_cast<int>(piv_idx) == selected_pivot_index_);
        const bool is_drag = is_piv && (beat_drag_target_ == BeatDragTarget::PivotMarker && beat_drag_index_ == piv_idx);

        const float cy = r_max.y - 11.0f;

        if (is_piv) {
            const auto& pv     = grid.bar_pivots[piv_idx];
            const ImVec4 pv_v  = (is_drag || is_sel) ? detail::lift(th.warning_gold, th.is_light ? -0.05f : 0.12f) : th.warning_gold;
            const ImU32 line_c = detail::to_u32(pv_v, 0.96f);
            dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y), line_c, (is_drag || is_sel) ? 2.4f : 1.8f);
            const float dx_c = std::max(r_min.x + 7.5f, x);
            dl->AddQuadFilled(
                ImVec2(dx_c, cy - 6.5f), ImVec2(dx_c + 6.0f, cy), ImVec2(dx_c, cy + 6.5f), ImVec2(dx_c - 6.0f, cy), line_c);
            if (is_sel || is_drag) {
                dl->AddQuad(ImVec2(dx_c, cy - 8.2f), ImVec2(dx_c + 7.7f, cy), ImVec2(dx_c, cy + 8.2f), ImVec2(dx_c - 7.7f, cy),
                            detail::to_u32(th.text_primary, 0.90f), 1.4f);
            }
            char p_lbl[48];
            std::snprintf(p_lbl, sizeof(p_lbl), "%zu (%.1f %d/%d)", bar_i + 1, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            dl->AddText(ImVec2(dx_c + 9.0f, r_max.y - 19.0f), detail::to_u32(pv_v, 1.0f), p_lbl);
        } else {
            // Generated Shadow Bar Marker (clean themed line + hollow circle handle)
            const ImU32 line_c = detail::to_u32(th.shadow_bar, 0.56f);
            dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), line_c, 1.2f);
            dl->AddCircleFilled(ImVec2(x, cy), 4.0f, detail::to_u32(th.bg_ruler));
            dl->AddCircle(ImVec2(x, cy), 4.0f, detail::to_u32(th.shadow_bar, 0.88f), 12, 1.4f);
            char b_lbl[24];
            std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
            dl->AddText(ImVec2(x + 6.0f, r_max.y - 18.0f), detail::to_u32(th.text_secondary, 0.88f), b_lbl);
        }
    }

    // Permanent START & END Markers (always on top in upper ruler + bold vertical line)
    auto draw_trim_flag = [&](float x, const char* lbl, ImVec4 col_v, bool align_left) {
        const ImU32 col = detail::to_u32(col_v, 1.0f);
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), col, 2.3f);
        const float fw  = 48.0f;
        const float fh  = 18.0f;
        const float fx0 = align_left ? x : (x - fw);
        const ImVec2 fmin(fx0, r_min.y + 1.0f);
        const ImVec2 fmax(fx0 + fw, r_min.y + 1.0f + fh);
        dl->AddRectFilled(fmin, fmax, col, 3.5f);
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        dl->AddText(ImVec2(fmin.x + (fw - ts.x) * 0.5f, fmin.y + (fh - ts.y) * 0.5f),
                    detail::to_u32(detail::contrast_ink(col_v)), lbl);
    };
    draw_trim_flag(sx, "START", th.cta_green, true);
    draw_trim_flag(ex, "END", th.danger, false);

    // Playhead
    const float play_x = time_to_x(play_s);
    dl->AddLine(ImVec2(play_x, r_min.y), ImVec2(play_x, w_max.y), detail::to_u32(th.playhead, 0.95f), 1.9f);
    dl->AddTriangleFilled(ImVec2(play_x - 5.5f, r_max.y - 8.5f),
                          ImVec2(play_x + 5.5f, r_max.y - 8.5f),
                          ImVec2(play_x, r_max.y + 1.0f),
                          detail::to_u32(th.playhead, 1.0f));

    dl->PopClipRect();
    dl->AddRect(r_min, full_max, detail::to_u32(th.border), 4.0f);

    // Interactive Hitbox covering Ruler + Waveform
    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##beat_canvas_hit", ImVec2(canvas_w, ruler_h + wave_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                               ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();

    // Mouse Wheel Zoom anchored at cursor + Horizontal Scroll Wheel pan!
    if (hovered) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px    = std::clamp(beat_view_px_per_sec_ * std::pow(1.18f, io.MouseWheel), 15.0f, 600.0f);
            beat_view_px_per_sec_ = new_px;
            const float new_max   = std::max(0.0f, static_cast<float>(src_dur) - (canvas_w / new_px) * 0.98f);
            beat_view_scroll_s_   = std::clamp(
                static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, new_max);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            beat_view_scroll_s_ = std::clamp(
                beat_view_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
    }

    // Hit-test START, END, Pivot Bar, or Shadow Bar
    struct BarHit {
        BeatDragTarget target    = BeatDragTarget::None;
        size_t         index     = 0; // pivot index for PivotMarker, downbeats_sec index for ShadowMarker
        double         time_sec  = 0.0;
        int            bar_num   = 0;
    };
    auto hit_test_markers = [&](ImVec2 p) -> BarHit {
        const bool in_upper_ruler = (p.y >= r_min.y && p.y <= r_min.y + 22.0f);
        const bool in_ruler       = (p.y >= r_min.y && p.y <= r_max.y + 6.0f);

        // 1. START & END handles
        if ((in_upper_ruler && p.x >= sx - 4.0f && p.x <= sx + 48.0f) || std::abs(p.x - sx) <= 7.0f) {
            return {BeatDragTarget::StartMarker, 0, sess.song_start_sec, 0};
        }
        if ((in_upper_ruler && p.x >= ex - 48.0f && p.x <= ex + 4.0f) || std::abs(p.x - ex) <= 7.0f) {
            return {BeatDragTarget::EndMarker, 0, sess.song_end_sec, 0};
        }

        // 2. Bar Pivots & Shadow Bars (higher hit priority for Pivots)
        BarHit best{};
        float  best_dx = 999.0f;
        for (size_t bi = 0; bi < grid.downbeats_sec.size(); ++bi) {
            const double bt = grid.downbeats_sec[bi];
            const float  x  = time_to_x(bt);
            const float  dx = std::abs(p.x - x);
            size_t piv_idx  = 0;
            const bool is_p = is_bar_pivot(grid, bt, &piv_idx, 0.025);
            const float tol = in_ruler ? (is_p ? 10.0f : 8.0f) : (is_p ? 7.0f : 5.5f);
            if (dx <= tol && (dx < best_dx || (is_p && best.target != BeatDragTarget::PivotMarker && dx <= tol))) {
                best_dx = dx;
                best    = {is_p ? BeatDragTarget::PivotMarker : BeatDragTarget::ShadowMarker,
                           is_p ? piv_idx : bi, bt, static_cast<int>(bi + 1)};
            }
        }
        return best;
    };

    if (hovered && beat_drag_target_ == BeatDragTarget::None) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }

        const BarHit hov = hit_test_markers(mp);
        if (hov.target != BeatDragTarget::None) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (hov.target == BeatDragTarget::StartMarker) {
                ImGui::SetTooltip("Drag START marker to trim intro (Alt = free)");
            } else if (hov.target == BeatDragTarget::EndMarker) {
                ImGui::SetTooltip("Drag END marker to trim outro (Alt = free)");
            } else if (hov.target == BeatDragTarget::PivotMarker) {
                const auto& pv = grid.bar_pivots[hov.index];
                ImGui::SetTooltip(
                    "Pivot #%zu (Bar %d) — %.2f BPM, %d/%d\nClick to select & edit BPM/Metrum | Drag to move | Right-click / Del to remove",
                    hov.index + 1, hov.bar_num, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            } else {
                size_t owner_pi = 0;
                int    bar_k    = 0;
                if (find_shadow_owner_pivot(grid, hov.time_sec, owner_pi, bar_k)) {
                    ImGui::SetTooltip(
                        "Bar %d [Shadow of Pivot #%zu]\nDrag to adjust Pivot #%zu BPM (currently %.2f)\nDouble-click or Right-click to convert to Pivot",
                        hov.bar_num, owner_pi + 1, owner_pi + 1, grid.bar_pivots[owner_pi].bpm);
                } else {
                    ImGui::SetTooltip("Bar %d [Shadow]\nDrag to adjust BPM | Double-click to convert to Pivot", hov.bar_num);
                }
            }
        }

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            beat_ctx_time_s_        = std::clamp(x_to_time(mp.x), 0.0, src_dur);
            beat_ctx_pivot_idx_     = (hov.target == BeatDragTarget::PivotMarker) ? static_cast<int>(hov.index) : -1;
            beat_ctx_shadow_time_s_ = (hov.target == BeatDragTarget::ShadowMarker) ? hov.time_sec : -1.0;
            beat_ctx_bar_num_       = hov.bar_num;
            if (beat_ctx_pivot_idx_ >= 0) selected_pivot_index_ = beat_ctx_pivot_idx_;
            ImGui::OpenPopup("##BeatMarkerCtx");
        } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hov.target == BeatDragTarget::ShadowMarker) {
            const auto before = capture_beat_snapshot();
            const size_t pi   = add_or_promote_bar_pivot(grid, hov.time_sec, src_dur, sess.dynamic_tempo);
            selected_pivot_index_ = static_cast<int>(pi);
            notify_grid_edited();
            record_beat_edit("Convert Shadow to Pivot", before);
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov.target == BeatDragTarget::StartMarker || hov.target == BeatDragTarget::EndMarker) {
                beat_drag_target_ = hov.target;
                beat_drag_before_ = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::PivotMarker) {
                beat_drag_target_     = BeatDragTarget::PivotMarker;
                beat_drag_index_      = hov.index;
                selected_pivot_index_ = static_cast<int>(hov.index);
                beat_drag_before_     = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::ShadowMarker) {
                // Dragging a shadow marker adjusts the BPM of its owning pivot live!
                size_t owner_pi = 0;
                int    bar_k    = 0;
                if (find_shadow_owner_pivot(grid, hov.time_sec, owner_pi, bar_k)) {
                    beat_drag_before_       = capture_beat_snapshot();
                    beat_drag_target_       = BeatDragTarget::ShadowMarker;
                    beat_drag_index_        = owner_pi;
                    shadow_drag_bar_offset_ = bar_k;
                    selected_pivot_index_   = static_cast<int>(owner_pi);
                }
            } else {
                selected_pivot_index_ = -1;
                const double click_t  = std::clamp(x_to_time(mp.x), 0.0, src_dur);
                audio_.seek_seconds(click_t);
            }
        }
    }

    // Context Menu for Add / Remove / Convert Pivot & Set START/END
    if (ImGui::BeginPopup("##BeatMarkerCtx")) {
        if (beat_ctx_pivot_idx_ >= 0 && beat_ctx_pivot_idx_ < static_cast<int>(grid.bar_pivots.size())) {
            char rm_lbl[64];
            std::snprintf(rm_lbl, sizeof(rm_lbl), "Remove Pivot #%d (Bar %d)", beat_ctx_pivot_idx_ + 1, beat_ctx_bar_num_);
            if (ImGui::MenuItem(rm_lbl, "Del", false, grid.bar_pivots.size() > 1)) {
                const auto before = capture_beat_snapshot();
                if (remove_bar_pivot(grid, static_cast<size_t>(beat_ctx_pivot_idx_), src_dur, sess.dynamic_tempo)) {
                    selected_pivot_index_ = std::max(0, beat_ctx_pivot_idx_ - 1);
                    notify_grid_edited();
                    record_beat_edit("Remove Bar Pivot", before);
                }
            }
        } else if (beat_ctx_shadow_time_s_ >= 0.0) {
            char cv_lbl[64];
            std::snprintf(cv_lbl, sizeof(cv_lbl), "Convert Bar %d Shadow to Pivot", beat_ctx_bar_num_);
            if (ImGui::MenuItem(cv_lbl)) {
                const auto before = capture_beat_snapshot();
                const size_t pi   = add_or_promote_bar_pivot(grid, beat_ctx_shadow_time_s_, src_dur, sess.dynamic_tempo);
                selected_pivot_index_ = static_cast<int>(pi);
                notify_grid_edited();
                record_beat_edit("Convert Shadow to Pivot", before);
            }
        } else {
            if (ImGui::MenuItem("Add Pivot Here")) {
                const auto before = capture_beat_snapshot();
                const size_t pi   = add_or_promote_bar_pivot(grid, beat_ctx_time_s_, src_dur, sess.dynamic_tempo);
                selected_pivot_index_ = static_cast<int>(pi);
                notify_grid_edited();
                record_beat_edit("Add Bar Pivot", before);
            }
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Set START Here")) {
            const auto before   = capture_beat_snapshot();
            sess.song_start_sec = std::clamp(beat_ctx_time_s_, 0.0, std::max(0.0, sess.song_end_sec - 0.5));
            notify_grid_edited();
            record_beat_edit("Set START Marker", before);
        }
        if (ImGui::MenuItem("Set END Here")) {
            const auto before = capture_beat_snapshot();
            sess.song_end_sec = std::clamp(beat_ctx_time_s_, std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
            notify_grid_edited();
            record_beat_edit("Set END Marker", before);
        }
        ImGui::EndPopup();
    }

    if (beat_drag_target_ != BeatDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        double target_t = std::clamp(x_to_time(mp.x), 0.0, src_dur);

        if (beat_drag_target_ == BeatDragTarget::StartMarker || beat_drag_target_ == BeatDragTarget::EndMarker) {
            if (!io.KeyAlt) {
                double best_snap = target_t;
                float  best_px   = 10.0f;
                for (double bt : grid.downbeats_sec) {
                    const float dx = std::abs(time_to_x(bt) - mp.x);
                    if (dx < best_px) {
                        best_px   = dx;
                        best_snap = bt;
                    }
                }
                target_t = std::clamp(best_snap, 0.0, src_dur);
            }
            if (beat_drag_target_ == BeatDragTarget::StartMarker) {
                sess.song_start_sec = std::clamp(target_t, 0.0, std::max(0.0, sess.song_end_sec - 0.5));
            } else {
                sess.song_end_sec = std::clamp(target_t, std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
            }
            sess.beat_grid = slice_beat_grid(grid, sess.song_start_sec, sess.song_end_sec, sess.dynamic_tempo);
        } else if (beat_drag_target_ == BeatDragTarget::PivotMarker) {
            move_bar_pivot(grid, beat_drag_index_, target_t, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        } else if (beat_drag_target_ == BeatDragTarget::ShadowMarker) {
            adjust_pivot_bpm_from_shadow(
                grid, beat_drag_index_, shadow_drag_bar_offset_, target_t, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            if (beat_drag_index_ < grid.bar_pivots.size()) {
                ImGui::SetTooltip("Pivot #%zu BPM: %.2f", beat_drag_index_ + 1, grid.bar_pivots[beat_drag_index_].bpm);
            }
        }
    } else if (beat_drag_target_ != BeatDragTarget::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (beat_drag_target_ == BeatDragTarget::StartMarker) {
            if (std::abs(sess.song_start_sec - beat_drag_before_.song_start_sec) > 1e-4) {
                record_beat_edit("Move START Marker", beat_drag_before_);
            }
        } else if (beat_drag_target_ == BeatDragTarget::EndMarker) {
            if (std::abs(sess.song_end_sec - beat_drag_before_.song_end_sec) > 1e-4) {
                record_beat_edit("Move END Marker", beat_drag_before_);
            }
        } else if (beat_drag_target_ == BeatDragTarget::PivotMarker) {
            if (beat_drag_index_ < grid.bar_pivots.size() &&
                beat_drag_index_ < beat_drag_before_.source_beat_grid.bar_pivots.size() &&
                std::abs(grid.bar_pivots[beat_drag_index_].time_sec -
                         beat_drag_before_.source_beat_grid.bar_pivots[beat_drag_index_].time_sec) > 1e-4) {
                record_beat_edit("Move Bar Pivot", beat_drag_before_);
            }
        } else if (beat_drag_target_ == BeatDragTarget::ShadowMarker) {
            if (beat_drag_index_ < grid.bar_pivots.size() &&
                beat_drag_index_ < beat_drag_before_.source_beat_grid.bar_pivots.size() &&
                std::abs(grid.bar_pivots[beat_drag_index_].bpm -
                         beat_drag_before_.source_beat_grid.bar_pivots[beat_drag_index_].bpm) > 1e-4) {
                record_beat_edit("Adjust Pivot BPM", beat_drag_before_);
            }
        }
        beat_drag_target_ = BeatDragTarget::None;
    }

    // Horizontal Scrollbar
    ImGui::SetCursorScreenPos(ImVec2(origin.x, w_max.y + 4.0f));
    if (max_scroll > 0.01f) {
        ImGui::SetNextItemWidth(canvas_w);
        ImGui::SliderFloat("##beat_scroll", &beat_view_scroll_s_, 0.0f, max_scroll, "");
    } else {
        ImGui::Dummy(ImVec2(canvas_w, 10.0f));
    }

    ImGui::TextDisabled(
        "Gold = Pivot (click to edit BPM & Metrum, drag to move)  |  Blue = Shadow (drag to tune Pivot BPM, double-click to promote to Pivot)  |  Num 0/1/3 = 0:00/Start/End");
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::EndChild();
}

// ============================================================================
// Stage 2 & 3 Primary View: Track List + Integrated Waveform & Silence Regions
// ============================================================================
void WorkstationUI::render_tracks_stage() {
    auto& sess        = project_.session;
    const auto& th      = current_daw_theme();
    const bool has_midi = (view_stage_ == WorkflowStage::Transcribed);

    // 1. Compact Icon Track Toolbar
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##TrackBar", ImVec2(0.0f, 36.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    if (ui_icons::icon_button("##tl_seek", Icon::Cursor, "Select / Seek Tool [1]",
                              timeline_tool_ == TimelineTool::Seek,
                              th.accent, ImVec2(28.0f, 22.0f))) {
        timeline_tool_ = TimelineTool::Seek;
    }
    ImGui::SameLine(0.0f, 3.0f);
    if (ui_icons::icon_button("##tl_sil", Icon::Scissors,
                              "Silence Region Tool [2]: Drag on any track waveform to silence parts\n(Right-click a red region to remove it)",
                              timeline_tool_ == TimelineTool::Silence,
                              th.danger, ImVec2(28.0f, 22.0f))) {
        timeline_tool_ = TimelineTool::Silence;
    }

    // Check if any solos or silence regions exist
    bool any_solo = false;
    int total_sil_regions = 0;
    for (int s = 0; s < kNumStems; ++s) {
        const auto& m = sess.track_mixer[static_cast<size_t>(s)];
        if (m.audio_solo || m.midi_solo) any_solo = true;
        total_sil_regions += static_cast<int>(sess.stem_silence_regions[static_cast<size_t>(s)].size());
    }

    if (any_solo) {
        ImGui::SameLine(0.0f, 8.0f);
        if (ui_icons::icon_button("##clr_solos", Icon::Headphones, "Clear All Solos", true,
                                  th.warning_gold, ImVec2(28.0f, 22.0f))) {
            for (auto& m : sess.track_mixer) {
                m.audio_solo = false;
                m.midi_solo  = false;
            }
            audio_.sync_track_mixers(sess.track_mixer);
        }
    }

    if (total_sil_regions > 0) {
        ImGui::SameLine(0.0f, 8.0f);
        if (ui_icons::icon_button("##clr_all_sil", Icon::Trash, "Clear All Silenced Regions on All Tracks", false,
                                  th.danger, ImVec2(28.0f, 22.0f))) {
            for (auto& vec : sess.stem_silence_regions) vec.clear();
            audio_.update_silence_regions(sess.stem_silence_regions);
            if (has_midi) stems_dirty_since_amt_ = true;
        }
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.danger, "%d silenced", total_sil_regions);
    } else {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled(timeline_tool_ == TimelineTool::Silence
                                ? "Drag across any track waveform to silence a section (right-click region to undo)"
                                : "Click tracks to audition  |  Use Scissors icon (or right-drag) to silence parts");
    }

    // Right-aligned zoom & follow icons
    const float rz_x = ImGui::GetWindowWidth() - 102.0f;
    if (rz_x > ImGui::GetCursorPosX() + 12.0f) {
        ImGui::SameLine(rz_x);
    } else {
        ImGui::SameLine(0.0f, 10.0f);
    }
    if (ui_icons::icon_button("##t_zout", Icon::ZoomOut, "Zoom Out", false, th.accent, ImVec2(26.0f, 22.0f))) {
        project_.ui.timeline_px_per_sec = std::clamp(project_.ui.timeline_px_per_sec / 1.3f, 20.0f, 420.0f);
    }
    ImGui::SameLine(0.0f, 3.0f);
    if (ui_icons::icon_button("##t_zin", Icon::ZoomIn, "Zoom In", false, th.accent, ImVec2(26.0f, 22.0f))) {
        project_.ui.timeline_px_per_sec = std::clamp(project_.ui.timeline_px_per_sec * 1.3f, 20.0f, 420.0f);
    }
    ImGui::SameLine(0.0f, 3.0f);
    if (ui_icons::icon_button("##t_fol", Icon::Follow, "Follow Playhead", follow_playhead_,
                              th.accent, ImVec2(26.0f, 22.0f))) {
        follow_playhead_ = !follow_playhead_;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // 2. Track List + Per-Track Waveforms
    const float header_w = 276.0f;
    const double dur_s   = std::max(0.5, sess.duration_sec);
    const double play_s  = audio_.position_seconds();
    const ImVec2 avail   = ImGui::GetContentRegionAvail();
    const float canvas_w = std::max(140.0f, avail.x - header_w - 14.0f);

    if (need_zoom_to_fit_) {
        const float fit_px              = std::clamp(canvas_w / static_cast<float>(dur_s), 24.0f, 240.0f);
        project_.ui.timeline_px_per_sec = std::max(fit_px, 60.0f);
        if (dur_s * project_.ui.timeline_px_per_sec <= canvas_w * 1.15f) {
            project_.ui.timeline_px_per_sec = fit_px;
        }
        timeline_scroll_s_ = 0.0f;
        need_zoom_to_fit_  = false;
    }

    const float px_per_s = std::clamp(project_.ui.timeline_px_per_sec, 20.0f, 520.0f);
    if (snap_scroll_to_playhead_) {
        const float play_x = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (play_x < canvas_w * 0.05f || play_x > canvas_w * 0.92f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing()) {
        const float play_x = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (play_x > canvas_w * 0.78f || play_x < canvas_w * 0.04f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.16f) / px_per_s));
        }
    }

    const float max_scroll_s = std::max(0.0f, static_cast<float>(dur_s) - (canvas_w / px_per_s) * 0.98f);
    timeline_scroll_s_       = std::clamp(timeline_scroll_s_, 0.0f, max_scroll_s);
    if (max_scroll_s > 0.01f) {
        ImGui::SetNextItemWidth(avail.x);
        ImGui::SliderFloat("##tl_hscroll", &timeline_scroll_s_, 0.0f, max_scroll_s, "");
    }

    const double view_t0 = timeline_scroll_s_;
    const double view_t1 = view_t0 + canvas_w / px_per_s;
    auto time_to_x       = [&](double t, float left_x) -> float {
        return left_x + static_cast<float>(t - view_t0) * px_per_s;
    };

    // Disable vertical child-window wheel scroll ONLY while cursor hovers the waveform timeline area
    // so vertical mouse wheel zooms cleanly at the mouse cursor, while left headers still scroll tracks!
    const ImVec2 list_top_pos = ImGui::GetCursorScreenPos();
    const float  tl_left_x    = list_top_pos.x + header_w + 4.0f;
    const ImGuiIO& pre_io     = ImGui::GetIO();
    const bool mouse_in_tl_col =
        (pre_io.MousePos.x >= tl_left_x && pre_io.MousePos.x <= tl_left_x + canvas_w &&
         pre_io.MousePos.y >= list_top_pos.y && pre_io.MousePos.y <= list_top_pos.y + avail.y);
    const ImGuiWindowFlags list_flags = mouse_in_tl_col ? ImGuiWindowFlags_NoScrollWithMouse : ImGuiWindowFlags_None;

    ImGui::BeginChild("##TracksListScroll", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None, list_flags);
    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const ImGuiIO& io = ImGui::GetIO();

    // Cursor-anchored mouse-wheel zoom & horizontal scroll wheel pan across the entire Stage 2/3 timeline!
    if (mouse_in_tl_col && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem)) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = view_t0 + static_cast<double>(io.MousePos.x - tl_left_x) / px_per_s;
            const float new_px    = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 20.0f, 520.0f);
            project_.ui.timeline_px_per_sec = new_px;
            const float new_max             = std::max(0.0f, static_cast<float>(dur_s) - (canvas_w / new_px) * 0.98f);
            timeline_scroll_s_              = std::clamp(
                static_cast<float>(anchor_t - static_cast<double>(io.MousePos.x - tl_left_x) / new_px), 0.0f, new_max);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll_s);
        }
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll_s);
        }
    }

    // Keep Loop Start / Loop End valid inside [0, dur_s]
    project_.ui.loop_start_sec = std::clamp(project_.ui.loop_start_sec, 0.0, std::max(0.0, dur_s - 0.25));
    if (project_.ui.loop_end_sec <= project_.ui.loop_start_sec + 0.1 || project_.ui.loop_end_sec > dur_s + 0.01) {
        project_.ui.loop_end_sec = std::clamp(std::max(project_.ui.loop_start_sec + 2.0, dur_s),
                                              std::min(dur_s, project_.ui.loop_start_sec + 0.25), dur_s);
    }

    // Ruler Row with Classic Loop Start (L) & Loop End (R) Markers
    {
        const float ruler_h  = 32.0f;
        const ImVec2 row_pos = ImGui::GetCursorScreenPos();
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + ruler_h), detail::to_u32(th.bg_ruler), 4.0f);
        dl->AddRect(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + ruler_h), detail::to_u32(th.border_subtle), 4.0f);
        char hdr_info[64];
        std::snprintf(hdr_info, sizeof(hdr_info), "%.1f BPM  •  %d/%d",
                      sess.beat_grid.median_bpm, sess.beat_grid.beats_per_bar, sess.beat_grid.beat_unit);
        ImFont* mono  = ui_fonts().mono ? ui_fonts().mono : ImGui::GetFont();
        const float fs = mono->LegacySize > 0.0f ? mono->LegacySize : ImGui::GetFontSize();
        dl->AddText(mono, fs * 0.92f, ImVec2(row_pos.x + 10.0f, row_pos.y + (ruler_h - fs * 0.92f) * 0.5f),
                    detail::to_u32(th.text_secondary), hdr_info);

        const ImVec2 r_min(row_pos.x + header_w + 4.0f, row_pos.y);
        const ImVec2 r_max(r_min.x + canvas_w, row_pos.y + ruler_h);
        dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler), 4.0f);
        dl->AddRect(r_min, r_max, detail::to_u32(th.border_subtle), 4.0f);
        dl->PushClipRect(r_min, r_max, true);

        const auto& grid = sess.beat_grid;
        for (double bt : grid.beats_sec) {
            if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
            const float x = time_to_x(bt, r_min.x);
            dl->AddLine(ImVec2(x, r_max.y - 6.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.55f), 1.0f);
        }
        for (size_t bar_i = 0; bar_i < grid.downbeats_sec.size(); ++bar_i) {
            const double dbt = grid.downbeats_sec[bar_i];
            if (dbt < view_t0 - 0.5 || dbt > view_t1 + 0.5) continue;
            const float x = time_to_x(dbt, r_min.x);
            dl->AddLine(ImVec2(x, r_min.y + 13.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.92f), 1.4f);
            char b_lbl[24];
            std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
            dl->AddText(ImVec2(x + 4.0f, r_min.y + 14.0f), detail::to_u32(th.text_primary, 0.90f), b_lbl);
        }

        // Classic DAW Loop Bracket Strip in upper 12px of ruler
        const float lx0     = time_to_x(project_.ui.loop_start_sec, r_min.x);
        const float lx1     = time_to_x(project_.ui.loop_end_sec, r_min.x);
        const bool  loop_on = project_.ui.loop_enabled;
        const ImU32 bar_col = detail::to_u32(loop_on ? th.loop_fill_on : th.loop_fill_off);
        const ImU32 l_col   = detail::to_u32(loop_on ? th.loop_l_on : th.text_disabled);
        const ImU32 r_col   = detail::to_u32(loop_on ? th.loop_r_on : th.text_disabled);

        dl->AddRectFilled(ImVec2(lx0, r_min.y + 1.5f), ImVec2(lx1, r_min.y + 11.5f), bar_col, 2.5f);
        // Loop Start flag (inward right-pointing triangle + stem)
        dl->AddTriangleFilled(ImVec2(lx0, r_min.y + 1.0f), ImVec2(lx0 + 10.0f, r_min.y + 1.0f), ImVec2(lx0, r_min.y + 12.5f), l_col);
        dl->AddLine(ImVec2(lx0, r_min.y + 1.0f), ImVec2(lx0, r_max.y), l_col, 1.8f);
        // Loop End flag (inward left-pointing triangle + stem)
        dl->AddTriangleFilled(ImVec2(lx1, r_min.y + 1.0f), ImVec2(lx1 - 10.0f, r_min.y + 1.0f), ImVec2(lx1, r_min.y + 12.5f), r_col);
        dl->AddLine(ImVec2(lx1, r_min.y + 1.0f), ImVec2(lx1, r_max.y), r_col, 1.8f);

        const float px = time_to_x(play_s, r_min.x);
        dl->AddTriangleFilled(ImVec2(px - 5.5f, r_min.y + 13.0f),
                              ImVec2(px + 5.5f, r_min.y + 13.0f),
                              ImVec2(px, r_max.y - 1.0f),
                              detail::to_u32(th.playhead));
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(r_min);
        ImGui::InvisibleButton("##tl_ruler_hit", ImVec2(canvas_w, ruler_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        const bool r_hov = ImGui::IsItemHovered();
        const bool in_loop_strip = (io.MousePos.y <= r_min.y + 15.0f);
        const bool near_l = (std::abs(io.MousePos.x - lx0) <= 9.0f) ||
                            (in_loop_strip && io.MousePos.x >= lx0 - 2.0f && io.MousePos.x <= lx0 + 12.0f);
        const bool near_r = (std::abs(io.MousePos.x - lx1) <= 9.0f) ||
                            (in_loop_strip && io.MousePos.x >= lx1 - 12.0f && io.MousePos.x <= lx1 + 2.0f);

        if (r_hov && loop_drag_target_ == LoopDragTarget::None) {
            if (near_l || near_r) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                ImGui::SetTooltip(near_l ? "Drag Loop Start (Numpad 1 to jump, Numpad / to toggle loop)"
                                         : "Drag Loop End (Numpad 3 to jump, Numpad / to toggle loop)");
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                loop_ctx_time_s_ = std::clamp(view_t0 + (io.MousePos.x - r_min.x) / px_per_s, 0.0, dur_s);
                ImGui::OpenPopup("##LoopRulerCtx");
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (near_l) {
                    loop_drag_target_ = LoopDragTarget::LoopStart;
                } else if (near_r) {
                    loop_drag_target_ = LoopDragTarget::LoopEnd;
                } else {
                    const double click_t = std::clamp(view_t0 + (io.MousePos.x - r_min.x) / px_per_s, 0.0, dur_s);
                    audio_.seek_seconds(click_t);
                }
            }
        }

        if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            double t_raw = std::clamp(view_t0 + (io.MousePos.x - r_min.x) / px_per_s, 0.0, dur_s);
            double t_eff = io.KeyAlt ? t_raw : snap_time(t_raw, false);
            if (loop_drag_target_ == LoopDragTarget::LoopStart) {
                project_.ui.loop_start_sec = std::clamp(t_eff, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.25));
            } else {
                project_.ui.loop_end_sec = std::clamp(t_eff, std::min(dur_s, project_.ui.loop_start_sec + 0.25), dur_s);
            }
            audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        } else if (loop_drag_target_ != LoopDragTarget::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            loop_drag_target_ = LoopDragTarget::None;
        } else if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const double click_t = std::clamp(view_t0 + (io.MousePos.x - r_min.x) / px_per_s, 0.0, dur_s);
            audio_.seek_seconds(click_t);
        }

        if (ImGui::BeginPopup("##LoopRulerCtx")) {
            if (ImGui::MenuItem("Set Loop Start Here", "Num 1")) {
                project_.ui.loop_start_sec = std::clamp(snap_time(loop_ctx_time_s_, false), 0.0,
                                                        std::max(0.0, project_.ui.loop_end_sec - 0.25));
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            if (ImGui::MenuItem("Set Loop End Here", "Num 3")) {
                project_.ui.loop_end_sec = std::clamp(snap_time(loop_ctx_time_s_, false),
                                                      std::min(dur_s, project_.ui.loop_start_sec + 0.25), dur_s);
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::Separator();
            if (ImGui::MenuItem(project_.ui.loop_enabled ? "Disable Loop" : "Enable Loop", "Num /")) {
                project_.ui.loop_enabled = !project_.ui.loop_enabled;
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::EndPopup();
        }
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x, row_pos.y + ruler_h + 3.0f));
    }

    // Partition Active vs. Quiet/Gated Stems
    std::vector<int> active_indices;
    std::vector<int> gated_indices;
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        const bool is_gated =
            (idx < sess.tracks.size()) ? sess.tracks[idx].gated : (sess.stems_audio[idx].empty());
        if (!is_gated) active_indices.push_back(s);
        else if (!sess.stems_audio[idx].empty()) gated_indices.push_back(s);
    }

    const float lane_h = project_.ui.show_piano_roll ? 58.0f : 72.0f;

    for (int s : active_indices) {
        const auto idx       = static_cast<size_t>(s);
        const auto sk        = static_cast<StemKind>(s);
        const auto& trk      = sess.tracks[idx];
        auto& mix            = sess.track_mixer[idx];
        auto& sil_regions    = sess.stem_silence_regions[idx];
        const bool selected  = (project_.ui.selected_stem == sk);
        const ImU32 col_main = stem_color_u32(sk, 1.0f);

        ImGui::PushID(s);
        const ImVec2 row_pos = ImGui::GetCursorScreenPos();

        // Pro-DAW Channel-Strip Track Header
        const ImVec4 stem_v = stem_color_vec4(sk, 1.0f);
        const ImU32  hdr_bg = detail::to_u32(selected ? th.bg_header_sel : th.bg_header);
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + lane_h), hdr_bg, 5.0f);
        // Subtle stem-colored top glow tint on selected track
        if (selected) {
            dl->AddRectFilled(ImVec2(row_pos.x + 5.0f, row_pos.y), ImVec2(row_pos.x + header_w, row_pos.y + lane_h),
                              detail::to_u32(stem_v, th.is_light ? 0.09f : 0.08f), 5.0f);
        }
        // Left color accent bar
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + 5.5f, row_pos.y + lane_h), col_main, 5.0f, ImDrawFlags_RoundCornersLeft);
        dl->AddRect(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + lane_h),
                    selected ? col_main : detail::to_u32(th.border_subtle), 5.0f, 0, selected ? 1.4f : 1.0f);

        // Row 1: Track Name + Compact Per-Track MIDI Model Pill + Note Badge / 8-LED RMS Meter
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 11.0f, row_pos.y + 6.0f));
        if (ImGui::Selectable(trk.name.c_str(), selected, 0, ImVec2(102.0f, 18.0f))) {
            select_stem(sk);
        }

        // Compact per-track MIDI transcription model combo (Stage 2 pre-selection & Stage 3 instant re-transcribe)
        if (sk != StemKind::Sfx) {
            ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 116.0f, row_pos.y + 4.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 2.0f));
            ImGui::SetNextItemWidth(74.0f);
            const AmtModelKind cur_model = sess.track_amt_model[idx];
            const AmtModelKind eff_auto  = pipeline_
                                               ? pipeline_->resolve_amt_model(sk, AmtModelKind::Auto)
                                               : (sk == StemKind::Vocals
                                                      ? AmtModelKind::SomeVocal
                                                      : (sk == StemKind::Strings ? AmtModelKind::BasicPitch : AmtModelKind::MuScriptor));
            const bool is_override = (cur_model != AmtModelKind::Auto);
            if (is_override) {
                ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::with_alpha(th.accent, th.is_light ? 0.22f : 0.30f));
            }
            ImGui::BeginDisabled(is_busy());
            if (ImGui::BeginCombo("##amt_m", amt_model_short_label(cur_model), ImGuiComboFlags_NoArrowButton)) {
                for (int mi = 0; mi < kNumAmtModels; ++mi) {
                    const auto mk = static_cast<AmtModelKind>(mi);
                    if (!amt_model_supports_stem(mk, sk)) continue;
                    if (mk == AmtModelKind::SomeVocal && pipeline_ && !pipeline_->has_some_vocal()) continue;
                    if (mk == AmtModelKind::MuScriptor && pipeline_ && !pipeline_->has_muscriptor()) continue;
                    char item_lbl[64];
                    if (mk == AmtModelKind::Auto) {
                        std::snprintf(item_lbl, sizeof(item_lbl), "Auto (%s)", amt_model_display_name(eff_auto));
                    } else {
                        std::snprintf(item_lbl, sizeof(item_lbl), "%s", amt_model_display_name(mk));
                    }
                    if (ImGui::Selectable(item_lbl, mk == cur_model)) {
                        if (mk != cur_model) {
                            sess.track_amt_model[idx] = mk;
                            select_stem(sk);
                            if (has_midi) {
                                start_retranscribe_stem_async(sk);
                            }
                        }
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            if (is_override) ImGui::PopStyleColor();
            ImGui::PopStyleVar();
            if (ImGui::IsItemHovered()) {
                const AmtModelKind resolved_m = (cur_model == AmtModelKind::Auto) ? eff_auto : cur_model;
                ImGui::SetTooltip("MIDI Model: %s%s\n"
                                  "- Auto: SOME Vocal for Voice, Basic Pitch for Strings, MuScriptor for others\n"
                                  "- SOME Vocal: Best for singing voice & solo expressive melodies\n"
                                  "- Basic Pitch: Best for quiet strings, pads & live threshold tweaks\n"
                                  "- MuScriptor-Large: Best for polyphonic piano, keys, guitars & drums\n"
                                  "%s",
                                  amt_model_display_name(resolved_m),
                                  cur_model == AmtModelKind::Auto ? " (Auto)" : "",
                                  has_midi ? "Changing model immediately re-transcribes this track." : "Used when Transcribe MIDI runs.");
            }
        }

        // Right badge: Note Count Pill (Stage 3) or 8-LED Segmented RMS Meter (Stage 2)
        if (has_midi) {
            char nbuf[24];
            std::snprintf(nbuf, sizeof(nbuf), "%zu n", trk.notes.size());
            const ImVec2 bp0(row_pos.x + 196.0f, row_pos.y + 5.0f);
            const ImVec2 bp1(row_pos.x + header_w - 8.0f, row_pos.y + 23.0f);
            dl->AddRectFilled(bp0, bp1, detail::to_u32(th.bg_input, 0.85f), 9.0f);
            const ImVec2 ts = ImGui::CalcTextSize(nbuf);
            dl->AddText(ImVec2(bp0.x + (bp1.x - bp0.x - ts.x) * 0.5f, bp0.y + (bp1.y - bp0.y - ts.y) * 0.5f),
                        detail::to_u32(th.text_secondary), nbuf);
        } else {
            const ImVec2 m0(row_pos.x + 196.0f, row_pos.y + 10.0f);
            const ImVec2 m1(row_pos.x + header_w - 8.0f, row_pos.y + 19.0f);
            daw_widgets::draw_segmented_rms_meter(dl, m0, m1, trk.rms_db, stem_v);
        }

        // Row 2: Crisp Icon Controls (Mute, Solo, Sleek Stem-Colored DAW Fader, Silence/Clear, MIDI Mute, Piano Roll)
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 11.0f, row_pos.y + lane_h - 29.0f));
        bool mix_dirty = false;
        if (ui_icons::icon_button("##am", mix.audio_mute ? Icon::SpeakerMute : Icon::Speaker,
                                  mix.audio_mute ? "Unmute Audio" : "Mute Audio",
                                  mix.audio_mute, th.danger, ImVec2(25.0f, 22.0f))) {
            mix.audio_mute = !mix.audio_mute;
            mix_dirty      = true;
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##as", Icon::Headphones,
                                  mix.audio_solo ? "Unsolo Track" : "Solo Track",
                                  mix.audio_solo, th.warning_gold, ImVec2(25.0f, 22.0f))) {
            mix.audio_solo = !mix.audio_solo;
            if (has_midi) mix.midi_solo = mix.audio_solo;
            mix_dirty = true;
        }
        ImGui::SameLine(0.0f, 5.0f);
        if (daw_widgets::daw_fader("##ag", &mix.audio_gain, 0.0f, 1.8f, 1.0f,
                                   ImVec2(76.0f, 22.0f), stem_v, nullptr, mix.audio_mute)) {
            mix_dirty = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Track Volume: %.0f%% (double-click to reset to 100%%)", mix.audio_gain * 100.0f);
        if (mix_dirty) {
            audio_.sync_track_mixers(sess.track_mixer);
        }

        ImGui::SameLine(0.0f, 6.0f);
        const bool has_sil = !sil_regions.empty();
        if (ui_icons::icon_button("##sil_trk", has_sil ? Icon::Trash : Icon::Scissors,
                                  has_sil ? "Clear silenced parts on this track" : "Silence entire track",
                                  has_sil, th.danger, ImVec2(25.0f, 22.0f))) {
            if (has_sil) {
                sil_regions.clear();
            } else {
                sil_regions.push_back({0.0, dur_s});
                normalize_silence_regions(sil_regions, dur_s);
            }
            audio_.update_silence_regions(sess.stem_silence_regions);
            if (has_midi) stems_dirty_since_amt_ = true;
        }

        if (has_midi) {
            ImGui::SameLine(0.0f, 5.0f);
            if (ui_icons::icon_button("##mm", Icon::MusicNote,
                                      mix.midi_mute ? "Unmute MIDI" : "Mute MIDI",
                                      mix.midi_mute, th.danger, ImVec2(25.0f, 22.0f))) {
                mix.midi_mute = !mix.midi_mute;
                audio_.sync_track_mixers(sess.track_mixer);
            }
            ImGui::SameLine(0.0f, 3.0f);
            if (ui_icons::icon_button("##open_pr", Icon::PianoKeys, "Inspect Notes in Piano Roll",
                                      selected && project_.ui.show_piano_roll,
                                      th.accent, ImVec2(25.0f, 22.0f))) {
                select_stem(sk);
                project_.ui.show_piano_roll = true;
                need_pr_pitch_fit_          = true;
                rebuild_selected_spectrogram();
            }
        }

        // Track Waveform + Silenced Regions + Mini-MIDI Canvas
        const ImVec2 c_min(row_pos.x + header_w + 4.0f, row_pos.y);
        const ImVec2 c_max(c_min.x + canvas_w, row_pos.y + lane_h);
        dl->AddRectFilled(c_min, c_max, detail::to_u32(selected ? detail::lift(th.bg_canvas, th.is_light ? -0.02f : 0.022f) : th.bg_canvas), 5.0f);
        dl->AddRect(c_min, c_max, selected ? stem_color_u32(sk, 0.72f) : detail::to_u32(th.border_subtle), 5.0f);

        dl->PushClipRect(c_min, c_max, true);

        // Beat & Downbeat vertical lines + subtle alternating bar tint
        const auto& grid = sess.beat_grid;
        for (size_t bi = 0; bi + 1 < grid.downbeats_sec.size(); bi += 2) {
            const float bx0 = time_to_x(grid.downbeats_sec[bi], c_min.x);
            const float bx1 = time_to_x(grid.downbeats_sec[bi + 1], c_min.x);
            if (bx1 < c_min.x || bx0 > c_max.x) continue;
            dl->AddRectFilled(ImVec2(std::max(c_min.x, bx0), c_min.y), ImVec2(std::min(c_max.x, bx1), c_max.y),
                              detail::to_u32(th.bg_canvas_alt, th.is_light ? 0.30f : 0.24f));
        }
        for (double bt : grid.beats_sec) {
            if (bt < view_t0 || bt > view_t1) continue;
            const float x = time_to_x(bt, c_min.x);
            dl->AddLine(ImVec2(x, c_min.y), ImVec2(x, c_max.y), detail::to_u32(th.grid_beat), 1.0f);
        }
        for (double dbt : grid.downbeats_sec) {
            if (dbt < view_t0 || dbt > view_t1) continue;
            const float x = time_to_x(dbt, c_min.x);
            dl->AddLine(ImVec2(x, c_min.y), ImVec2(x, c_max.y), detail::to_u32(th.grid_bar, 0.65f), 1.0f);
        }

        // Dual-layer studio waveform envelope
        draw_waveform_envelope(dl, waveforms_[idx], c_min, c_max, view_t0, px_per_s,
                               stem_color_u32(sk, mix.audio_mute ? 0.20f : 0.72f));

        // Mini-MIDI bars in Stage 3
        if (has_midi && !trk.notes.empty()) {
            int p_lo = 127, p_hi = 0;
            for (const auto& n : trk.notes) {
                p_lo = std::min(p_lo, n.pitch);
                p_hi = std::max(p_hi, n.pitch);
            }
            p_lo = std::max(0, p_lo - 2);
            p_hi = std::min(127, std::max(p_lo + 12, p_hi + 2));
            const ImU32 note_col = stem_color_u32(sk, mix.midi_mute ? 0.28f : 0.96f);
            const ImU32 note_bd  = detail::to_u32(th.note_border, mix.midi_mute ? 0.25f : 0.75f);
            for (const auto& n : trk.notes) {
                if (n.offset_sec < view_t0 || n.onset_sec > view_t1) continue;
                const float x0   = time_to_x(n.onset_sec, c_min.x);
                const float x1   = std::max(x0 + 3.0f, time_to_x(n.offset_sec, c_min.x));
                const float norm = static_cast<float>(n.pitch - p_lo) / static_cast<float>(std::max(1, p_hi - p_lo));
                const float y    = c_max.y - 6.0f - norm * (lane_h - 12.0f);
                dl->AddRectFilled(ImVec2(x0, y - 2.0f), ImVec2(x1, y + 2.0f), note_col, 1.5f);
                dl->AddRect(ImVec2(x0, y - 2.0f), ImVec2(x1, y + 2.0f), note_bd, 1.5f, 0, 0.7f);
            }
        }

        // Silenced Regions Overlays (red hatched blocks)
        for (const auto& r : sil_regions) {
            if (r.end_sec < view_t0 || r.start_sec > view_t1) continue;
            const float rx0 = std::max(c_min.x, time_to_x(r.start_sec, c_min.x));
            const float rx1 = std::min(c_max.x, time_to_x(r.end_sec, c_min.x));
            if (rx1 <= rx0 + 1.0f) continue;
            const ImVec2 smin(rx0, c_min.y + 1.0f);
            const ImVec2 smax(rx1, c_max.y - 1.0f);
            dl->AddRectFilled(smin, smax, detail::to_u32(th.trim_veil, 0.92f), 3.0f);
            draw_diagonal_hatch(dl, smin, smax, detail::to_u32(th.danger, 0.56f), 9.0f);
            dl->AddRect(smin, smax, detail::to_u32(th.danger, 0.88f), 3.0f, 0, 1.3f);
        }

        // Active Silence Drag Preview
        if (silence_dragging_ && silence_drag_stem_ == s) {
            const float rx0 = time_to_x(std::min(silence_drag_t0_, silence_drag_t1_), c_min.x);
            const float rx1 = time_to_x(std::max(silence_drag_t0_, silence_drag_t1_), c_min.x);
            dl->AddRectFilled(ImVec2(rx0, c_min.y + 1.0f), ImVec2(rx1, c_max.y - 1.0f), detail::to_u32(th.danger, 0.30f), 3.0f);
            dl->AddRect(ImVec2(rx0, c_min.y + 1.0f), ImVec2(rx1, c_max.y - 1.0f), detail::to_u32(th.danger, 0.95f), 3.0f, 0, 1.5f);
        }

        // Vertical Loop Boundary Guides
        {
            const float lx0 = time_to_x(project_.ui.loop_start_sec, c_min.x);
            const float lx1 = time_to_x(project_.ui.loop_end_sec, c_min.x);
            const ImU32 l_c = detail::to_u32(project_.ui.loop_enabled ? th.loop_l_on : th.text_disabled, project_.ui.loop_enabled ? 0.60f : 0.30f);
            const ImU32 r_c = detail::to_u32(project_.ui.loop_enabled ? th.loop_r_on : th.text_disabled, project_.ui.loop_enabled ? 0.60f : 0.30f);
            dl->AddLine(ImVec2(lx0, c_min.y), ImVec2(lx0, c_max.y), l_c, 1.4f);
            dl->AddLine(ImVec2(lx1, c_min.y), ImVec2(lx1, c_max.y), r_c, 1.4f);
        }

        // Playhead
        const float play_x = time_to_x(play_s, c_min.x);
        dl->AddLine(ImVec2(play_x, c_min.y), ImVec2(play_x, c_max.y), detail::to_u32(th.playhead, 0.95f), 1.7f);
        dl->PopClipRect();

        // Canvas Mouse Interaction: Seek OR Silence Region Paint/Erase
        ImGui::SetCursorScreenPos(c_min);
        ImGui::InvisibleButton("##lane_hit", ImVec2(canvas_w, lane_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        const bool lane_hov = ImGui::IsItemHovered();
        const double mouse_t = std::clamp(view_t0 + (io.MousePos.x - c_min.x) / px_per_s, 0.0, dur_s);

        // Right-click inside an existing silenced region deletes it!
        if (lane_hov && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            bool removed = false;
            for (size_t ri = 0; ri < sil_regions.size(); ++ri) {
                if (mouse_t >= sil_regions[ri].start_sec && mouse_t <= sil_regions[ri].end_sec) {
                    sil_regions.erase(sil_regions.begin() + static_cast<ptrdiff_t>(ri));
                    audio_.update_silence_regions(sess.stem_silence_regions);
                    if (has_midi) stems_dirty_since_amt_ = true;
                    removed = true;
                    break;
                }
            }
            if (!removed) {
                // Start right-drag quick silence region even while in Seek tool
                select_stem(sk);
                silence_dragging_  = true;
                silence_drag_stem_ = s;
                silence_drag_t0_   = mouse_t;
                silence_drag_t1_   = mouse_t;
            }
        } else if (lane_hov && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            select_stem(sk);
            if (timeline_tool_ == TimelineTool::Silence) {
                silence_dragging_  = true;
                silence_drag_stem_ = s;
                silence_drag_t0_   = mouse_t;
                silence_drag_t1_   = mouse_t;
            } else {
                audio_.seek_seconds(mouse_t);
            }
        }

        if (silence_dragging_ && silence_drag_stem_ == s) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
                silence_drag_t1_ = mouse_t;
            } else {
                const double a = std::min(silence_drag_t0_, silence_drag_t1_);
                const double b = std::max(silence_drag_t0_, silence_drag_t1_);
                if (b - a >= 0.05) {
                    sil_regions.push_back({a, b});
                    normalize_silence_regions(sil_regions, dur_s);
                    audio_.update_silence_regions(sess.stem_silence_regions);
                    if (has_midi) stems_dirty_since_amt_ = true;
                }
                silence_dragging_  = false;
                silence_drag_stem_ = -1;
            }
        }

        ImGui::SetCursorScreenPos(ImVec2(row_pos.x, row_pos.y + lane_h + 4.0f));
        ImGui::PopID();
    }

    // Minimal Collapsible Quiet / Gated Stems Drawer
    if (!gated_indices.empty()) {
        char drawer_lbl[64];
        std::snprintf(drawer_lbl, sizeof(drawer_lbl), "+ %zu quiet stems", gated_indices.size());
        if (ImGui::CollapsingHeader(drawer_lbl, project_.ui.show_gated_stems_drawer ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
            project_.ui.show_gated_stems_drawer = true;
            for (int s : gated_indices) {
                const auto idx   = static_cast<size_t>(s);
                const auto sk    = static_cast<StemKind>(s);
                const auto& spec = stem_spec(sk);
                ImGui::PushID(1000 + s);
                ImGui::ColorButton("##gc", stem_color_vec4(sk), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
                ImGui::SameLine();
                ImGui::Text("%-18s %+.0f dB", spec.display_name, sess.stem_rms_db[idx]);
                ImGui::SameLine(230.0f);
                if (ImGui::SmallButton("Enable")) {
                    sess.track_force_active[idx] = true;
                    on_tracks_or_edits_changed(false);
                    select_stem(sk);
                }
                if (has_midi) {
                    ImGui::SameLine();
                    ImGui::BeginDisabled(is_busy());
                    if (ImGui::SmallButton("Transcribe")) {
                        start_retranscribe_stem_async(sk);
                    }
                    ImGui::EndDisabled();
                }
                ImGui::PopID();
            }
        } else {
            project_.ui.show_gated_stems_drawer = false;
        }
    }

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::EndChild();
}

// ============================================================================
// Optional Piano Roll (Hidden by Default — Toggled via Piano Keys Icon)
// ============================================================================
void WorkstationUI::render_piano_roll_embedded(float height) {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##PianoRollPane", ImVec2(0.0f, height), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    const StemKind cur_stem  = project_.ui.selected_stem;
    const auto     s_idx     = static_cast<size_t>(cur_stem);
    const bool     is_drums  = (cur_stem == StemKind::Drums);
    auto&          cur_track = project_.session.tracks[s_idx];

    // Compact Piano Roll Header
    ImGui::ColorButton("##pr_dot", stem_color_vec4(cur_stem), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
    ImGui::SameLine(0.0f, 5.0f);
    ImGui::SetNextItemWidth(145.0f);
    if (ImGui::BeginCombo("##pr_stem", cur_track.name.c_str())) {
        for (int s = 0; s < kNumStems; ++s) {
            const auto& t = project_.session.tracks[static_cast<size_t>(s)];
            if (t.gated) continue;
            if (ImGui::Selectable(t.name.c_str(), s == static_cast<int>(cur_stem))) {
                select_stem(static_cast<StemKind>(s));
            }
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine(0.0f, 6.0f);
    auto pr_tool_btn = [&](const char* lbl, PianoRollTool t) {
        const bool act = (tool_ == t);
        if (act) {
            ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.accent, th.is_light ? -0.06f : 0.08f));
            ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
        }
        if (ImGui::SmallButton(lbl)) tool_ = t;
        if (act) ImGui::PopStyleColor(3);
    };
    pr_tool_btn("Select", PianoRollTool::Select);
    ImGui::SameLine(0.0f, 3.0f);
    pr_tool_btn("Draw", PianoRollTool::Draw);
    ImGui::SameLine(0.0f, 3.0f);
    pr_tool_btn("Erase", PianoRollTool::Erase);

    ImGui::SameLine(0.0f, 8.0f);
    ImGui::Checkbox("Snap", &project_.ui.snap_to_grid);
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::Checkbox("Ghost", &project_.ui.show_ghost_notes);
    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Checkbox("Spec", &project_.ui.show_spectrogram)) {
        rebuild_selected_spectrogram();
    }

    ImGui::SameLine(0.0f, 8.0f);
    ImGui::BeginDisabled(!history_.can_undo());
    if (ui_icons::icon_button("##pr_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(24.0f, 20.0f))) {
        history_.undo(project_.session);
        audio_.update_midi_schedule(project_.session);
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ui_icons::icon_button("##pr_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(24.0f, 20.0f))) {
        history_.redo(project_.session);
        audio_.update_midi_schedule(project_.session);
    }
    ImGui::EndDisabled();

    // Right-aligned close button
    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowWidth() - 32.0f));
    if (ui_icons::icon_button("##pr_close", Icon::Close, "Hide Piano Roll [P]", false, th.accent, ImVec2(22.0f, 20.0f))) {
        project_.ui.show_piano_roll = false;
    }

    // Auto-center pitch range on track's actual median note pitch
    if (need_pr_pitch_fit_) {
        need_pr_pitch_fit_ = false;
        if (!cur_track.notes.empty()) {
            std::vector<int> pitches;
            pitches.reserve(cur_track.notes.size());
            for (const auto& n : cur_track.notes) pitches.push_back(n.pitch);
            std::sort(pitches.begin(), pitches.end());
            pianoroll_center_pitch_ = static_cast<float>(std::clamp(pitches[pitches.size() / 2], 12, 115));
        } else {
            pianoroll_center_pitch_ = is_drums ? 42.0f : 60.0f;
        }
    }

    const ImVec2 avail    = ImGui::GetContentRegionAvail();
    const float key_w     = is_drums ? 138.0f : 58.0f;
    const float pr_rul_h  = 18.0f;
    const float scroll_h  = 16.0f;
    const float grid_h    = std::max(60.0f, avail.y - pr_rul_h - scroll_h - 8.0f);
    const float grid_w    = std::max(120.0f, avail.x - key_w - 6.0f);
    const float px_per_s  = std::clamp(project_.ui.piano_roll_px_per_sec, 40.0f, 700.0f);
    const float row_h     = std::clamp(project_.ui.piano_roll_row_height, 8.0f, 26.0f);
    const double dur_s    = std::max(0.5, project_.session.duration_sec);
    const double play_s   = audio_.position_seconds();

    if (snap_scroll_to_playhead_) {
        const float play_dx = static_cast<float>(play_s - pianoroll_scroll_s_) * px_per_s;
        if (play_dx < grid_w * 0.05f || play_dx > grid_w * 0.92f) {
            pianoroll_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (grid_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing()) {
        const float play_dx = static_cast<float>(play_s - pianoroll_scroll_s_) * px_per_s;
        if (play_dx > grid_w * 0.78f || play_dx < grid_w * 0.04f) {
            pianoroll_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (grid_w * 0.16f) / px_per_s));
        }
    }

    const float max_pr_scroll = std::max(0.0f, static_cast<float>(dur_s) - (grid_w / px_per_s) * 0.4f);
    pianoroll_scroll_s_       = std::clamp(pianoroll_scroll_s_, 0.0f, max_pr_scroll);

    const float total_pitch_h = 128.0f * row_h;
    const float center_y_off  = (127.0f - pianoroll_center_pitch_) * row_h;
    const float scroll_y_px   = std::clamp(center_y_off - grid_h * 0.5f, 0.0f, std::max(0.0f, total_pitch_h - grid_h));

    const ImVec2 top_origin = ImGui::GetCursorScreenPos();
    const ImVec2 pr_r_min   = ImVec2(top_origin.x + key_w + 4.0f, top_origin.y);
    const ImVec2 pr_r_max   = ImVec2(pr_r_min.x + grid_w, top_origin.y + pr_rul_h);
    const ImVec2 origin     = ImVec2(top_origin.x, pr_r_max.y + 1.0f);
    const ImVec2 keys_min   = origin;
    const ImVec2 keys_max   = ImVec2(origin.x + key_w, origin.y + grid_h);
    const ImVec2 grid_min   = ImVec2(origin.x + key_w + 4.0f, origin.y);
    const ImVec2 grid_max   = ImVec2(grid_min.x + grid_w, origin.y + grid_h);

    const double view_t0 = pianoroll_scroll_s_;
    const double view_t1 = view_t0 + grid_w / px_per_s;
    auto time_to_x       = [&](double t) -> float { return grid_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time       = [&](float x) -> double { return view_t0 + static_cast<double>(x - grid_min.x) / px_per_s; };
    auto pitch_to_y      = [&](int pitch) -> float { return grid_min.y + static_cast<float>(127 - pitch) * row_h - scroll_y_px; };
    auto y_to_pitch      = [&](float y) -> int {
        return std::clamp(127 - static_cast<int>(std::floor((y - grid_min.y + scroll_y_px) / row_h)), 0, 127);
    };

    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Piano Roll Loop Start (L) & Loop End (R) + Playhead Ruler Strip
    {
        dl->AddRectFilled(top_origin, ImVec2(top_origin.x + key_w, pr_r_max.y), detail::to_u32(th.bg_ruler), 3.0f);
        const char* loop_txt = is_drums
                                   ? (project_.ui.loop_enabled ? "LOOP ON [/]" : "LOOP [/]")
                                   : (project_.ui.loop_enabled ? "LOOP" : "LOOP");
        if (project_.ui.loop_enabled) {
            dl->AddCircleFilled(ImVec2(top_origin.x + 8.0f, top_origin.y + pr_rul_h * 0.5f), 3.2f,
                                detail::to_u32(th.loop_l_on), 10);
        }
        dl->AddText(ImVec2(top_origin.x + (project_.ui.loop_enabled ? 15.0f : 8.0f), top_origin.y + 1.5f),
                    detail::to_u32(project_.ui.loop_enabled ? th.loop_l_on : th.text_disabled),
                    loop_txt);
        dl->AddRectFilled(pr_r_min, pr_r_max, detail::to_u32(th.bg_ruler), 3.0f);
        dl->PushClipRect(pr_r_min, pr_r_max, true);

        const float lx0     = time_to_x(project_.ui.loop_start_sec);
        const float lx1     = time_to_x(project_.ui.loop_end_sec);
        const bool  loop_on = project_.ui.loop_enabled;
        const ImU32 bar_col = detail::to_u32(loop_on ? th.loop_fill_on : th.loop_fill_off);
        const ImU32 l_col   = detail::to_u32(loop_on ? th.loop_l_on : th.text_disabled);
        const ImU32 r_col   = detail::to_u32(loop_on ? th.loop_r_on : th.text_disabled);

        dl->AddRectFilled(ImVec2(lx0, pr_r_min.y + 2.0f), ImVec2(lx1, pr_r_max.y - 2.0f), bar_col, 2.5f);
        dl->AddTriangleFilled(ImVec2(lx0, pr_r_min.y), ImVec2(lx0 + 10.0f, pr_r_min.y), ImVec2(lx0, pr_r_max.y), l_col);
        dl->AddTriangleFilled(ImVec2(lx1, pr_r_min.y), ImVec2(lx1 - 10.0f, pr_r_min.y), ImVec2(lx1, pr_r_max.y), r_col);

        const float px = time_to_x(play_s);
        dl->AddLine(ImVec2(px, pr_r_min.y), ImVec2(px, pr_r_max.y), detail::to_u32(th.playhead), 1.7f);
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(pr_r_min);
        ImGui::InvisibleButton("##pr_loop_ruler", ImVec2(grid_w, pr_rul_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        const ImGuiIO& rio = ImGui::GetIO();
        const bool pr_rhov = ImGui::IsItemHovered();
        const bool near_l  = (std::abs(rio.MousePos.x - lx0) <= 9.0f) ||
                             (rio.MousePos.x >= lx0 - 2.0f && rio.MousePos.x <= lx0 + 12.0f);
        const bool near_r  = (std::abs(rio.MousePos.x - lx1) <= 9.0f) ||
                             (rio.MousePos.x >= lx1 - 12.0f && rio.MousePos.x <= lx1 + 2.0f);
        if (pr_rhov && loop_drag_target_ == LoopDragTarget::None) {
            if (near_l || near_r) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                ImGui::SetTooltip(near_l ? "Drag Loop Start (Num 1 = jump, Num / = toggle)"
                                         : "Drag Loop End (Num 3 = jump, Num / = toggle)");
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                loop_ctx_time_s_ = std::clamp(x_to_time(rio.MousePos.x), 0.0, dur_s);
                ImGui::OpenPopup("##PRLoopCtx");
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (near_l) loop_drag_target_ = LoopDragTarget::LoopStart;
                else if (near_r) loop_drag_target_ = LoopDragTarget::LoopEnd;
                else audio_.seek_seconds(std::clamp(x_to_time(rio.MousePos.x), 0.0, dur_s));
            }
        }
        if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
            ImGui::IsItemActive()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            double t_raw = std::clamp(x_to_time(rio.MousePos.x), 0.0, dur_s);
            double t_eff = rio.KeyAlt ? t_raw : snap_time(t_raw, false);
            if (loop_drag_target_ == LoopDragTarget::LoopStart) {
                project_.ui.loop_start_sec = std::clamp(t_eff, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.25));
            } else {
                project_.ui.loop_end_sec = std::clamp(t_eff, std::min(dur_s, project_.ui.loop_start_sec + 0.25), dur_s);
            }
            audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        } else if (loop_drag_target_ != LoopDragTarget::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            loop_drag_target_ = LoopDragTarget::None;
        } else if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            audio_.seek_seconds(std::clamp(x_to_time(rio.MousePos.x), 0.0, dur_s));
        }
        if (ImGui::BeginPopup("##PRLoopCtx")) {
            if (ImGui::MenuItem("Set Loop Start Here", "Num 1")) {
                project_.ui.loop_start_sec = std::clamp(snap_time(loop_ctx_time_s_, false), 0.0,
                                                        std::max(0.0, project_.ui.loop_end_sec - 0.25));
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            if (ImGui::MenuItem("Set Loop End Here", "Num 3")) {
                project_.ui.loop_end_sec = std::clamp(snap_time(loop_ctx_time_s_, false),
                                                      std::min(dur_s, project_.ui.loop_start_sec + 0.25), dur_s);
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::Separator();
            if (ImGui::MenuItem(project_.ui.loop_enabled ? "Disable Loop" : "Enable Loop", "Num /")) {
                project_.ui.loop_enabled = !project_.ui.loop_enabled;
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::EndPopup();
        }
    }
    const int p_top = std::clamp(y_to_pitch(grid_min.y) + 1, 0, 127);
    const int p_bot = std::clamp(y_to_pitch(grid_max.y) - 1, 0, 127);

    // Realistic Studio Piano Keys Gutter
    dl->AddRectFilled(keys_min, keys_max, detail::to_u32(th.bg_ruler), 3.0f);
    dl->PushClipRect(keys_min, keys_max, true);
    for (int p = p_bot; p <= p_top; ++p) {
        const float y0     = pitch_to_y(p);
        const bool black   = is_black_piano_key(p);
        const bool aud_now = (active_audition_pitch_ == p && active_audition_stem_ == cur_stem);
        if (is_drums) {
            const bool named = (gm_drum_key_name(p) != nullptr);
            ImU32 k_bg       = named ? detail::to_u32(th.bg_header_sel) : detail::to_u32(th.bg_header);
            if (aud_now) k_bg = stem_color_u32(cur_stem, 1.0f);
            dl->AddRectFilled(ImVec2(keys_min.x, y0), ImVec2(keys_max.x, y0 + row_h - 1.0f), k_bg, 2.0f);
            const std::string lbl = midi_pitch_display_name(p, true);
            const ImU32 tc        = aud_now ? detail::to_u32(detail::contrast_ink(stem_color_vec4(cur_stem)))
                                            : detail::to_u32(named ? th.text_primary : th.text_disabled);
            dl->AddText(ImVec2(keys_min.x + 5.0f, y0), tc, lbl.c_str());
        } else {
            // Base white key across full gutter
            const ImU32 w_bg = aud_now ? stem_color_u32(cur_stem, 1.0f) : detail::to_u32(th.key_white);
            dl->AddRectFilled(ImVec2(keys_min.x, y0), ImVec2(keys_max.x, y0 + row_h - 0.8f), w_bg, 1.5f);
            if (black) {
                // Raised recessed ebony black key (occupies left 66% of gutter like Logic/Ableton!)
                const float bk_x1 = keys_min.x + key_w * 0.68f;
                const ImU32 b_bg  = aud_now ? stem_color_u32(cur_stem, 1.0f) : detail::to_u32(th.key_black);
                dl->AddRectFilled(ImVec2(keys_min.x, y0), ImVec2(bk_x1, y0 + row_h - 0.8f), b_bg, 2.0f, ImDrawFlags_RoundCornersRight);
                dl->AddLine(ImVec2(bk_x1, y0 + 1.0f), ImVec2(bk_x1, y0 + row_h - 1.5f), detail::to_u32(th.border, 0.65f), 1.0f);
            }
            if (p % 12 == 0) {
                const std::string lbl = midi_pitch_display_name(p, false);
                const ImU32 tc        = aud_now ? detail::to_u32(detail::contrast_ink(stem_color_vec4(cur_stem)))
                                                : detail::to_u32(th.key_white_text);
                dl->AddText(ImVec2(keys_max.x - 24.0f, y0 - 0.5f), tc, lbl.c_str());
            }
        }
    }
    dl->PopClipRect();

    ImGui::SetCursorScreenPos(keys_min);
    ImGui::InvisibleButton("##pr_keys", ImVec2(key_w, grid_h));
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const int hp = y_to_pitch(ImGui::GetIO().MousePos.y);
        if (hp != active_audition_pitch_ || active_audition_stem_ != cur_stem) {
            if (active_audition_pitch_ >= 0) audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
            active_audition_pitch_ = hp;
            active_audition_stem_  = cur_stem;
            audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, hp, 104);
        }
    } else if (ImGui::IsItemDeactivated() && active_audition_pitch_ >= 0 && drag_mode_ == DragMode::None) {
        audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
        active_audition_pitch_ = -1;
    }

    // Note Grid (Theme-driven rows, octaves, beats, bars, beveled MIDI notes with pitch text)
    dl->AddRectFilled(grid_min, grid_max, detail::to_u32(th.bg_canvas), 3.0f);
    dl->PushClipRect(grid_min, grid_max, true);
    for (int p = p_bot; p <= p_top; ++p) {
        const float y0 = pitch_to_y(p);
        if (is_black_piano_key(p)) {
            dl->AddRectFilled(ImVec2(grid_min.x, y0), ImVec2(grid_max.x, y0 + row_h), detail::to_u32(th.bg_canvas_alt));
        }
        dl->AddLine(ImVec2(grid_min.x, y0 + row_h), ImVec2(grid_max.x, y0 + row_h),
                    detail::to_u32((p % 12 == 0) ? th.grid_octave : th.grid_row), (p % 12 == 0) ? 1.2f : 1.0f);
    }

    if (project_.ui.show_spectrogram && spectrogram_cpu_.duration_sec > 0.01 && spectrogram_tex_ != ImTextureID_Invalid) {
        if (spectrogram_stem_ != static_cast<int>(cur_stem)) rebuild_selected_spectrogram();
        const double sp_dur = spectrogram_cpu_.duration_sec;
        const double vt0    = std::max(0.0, view_t0);
        const double vt1    = std::min(sp_dur, view_t1);
        if (vt1 > vt0) {
            const uint8_t a_u8 = static_cast<uint8_t>(std::clamp(spectrogram_opacity_, 0.05f, 1.0f) * 255.0f);
            dl->AddImage(ImTextureRef(spectrogram_tex_),
                         ImVec2(time_to_x(vt0), grid_min.y),
                         ImVec2(time_to_x(vt1), grid_max.y),
                         ImVec2(static_cast<float>(vt0 / sp_dur), std::clamp(scroll_y_px / total_pitch_h, 0.0f, 1.0f)),
                         ImVec2(static_cast<float>(vt1 / sp_dur), std::clamp((scroll_y_px + grid_h) / total_pitch_h, 0.0f, 1.0f)),
                         IM_COL32(255, 255, 255, a_u8));
        }
    }

    const auto& grid = project_.session.beat_grid;
    for (double bt : grid.beats_sec) {
        if (bt < view_t0 || bt > view_t1) continue;
        dl->AddLine(ImVec2(time_to_x(bt), grid_min.y), ImVec2(time_to_x(bt), grid_max.y), detail::to_u32(th.grid_beat), 1.0f);
    }
    for (double dbt : grid.downbeats_sec) {
        if (dbt < view_t0 || dbt > view_t1) continue;
        dl->AddLine(ImVec2(time_to_x(dbt), grid_min.y), ImVec2(time_to_x(dbt), grid_max.y), detail::to_u32(th.grid_bar, 0.85f), 1.4f);
    }

    if (project_.ui.show_ghost_notes) {
        for (const auto& trk : project_.session.tracks) {
            if (trk.stem == cur_stem || trk.gated || trk.stem == StemKind::Drums) continue;
            const ImU32 gf = stem_color_u32(trk.stem, th.is_light ? 0.22f : 0.18f);
            for (const auto& n : trk.notes) {
                if (n.offset_sec < view_t0 || n.onset_sec > view_t1 || n.pitch < p_bot || n.pitch > p_top) continue;
                const float x0 = time_to_x(n.onset_sec);
                const float x1 = std::max(x0 + 3.0f, time_to_x(n.offset_sec));
                const float y0 = pitch_to_y(n.pitch) + 1.5f;
                dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y0 + row_h - 3.0f), gf, 2.5f);
            }
        }
    }

    const ImVec4 note_base_v = stem_color_vec4(cur_stem, 1.0f);
    const ImU32  note_ink    = detail::to_u32(detail::contrast_ink(note_base_v), 0.92f);
    for (const auto& n : cur_track.notes) {
        if (n.offset_sec < view_t0 || n.onset_sec > view_t1 || n.pitch < p_bot - 1 || n.pitch > p_top + 1) continue;
        const float x0     = time_to_x(n.onset_sec);
        const float x1     = std::max(x0 + (is_drums ? 8.0f : 5.0f), time_to_x(n.offset_sec));
        const float y0     = pitch_to_y(n.pitch) + 1.0f;
        const float y1     = y0 + row_h - 2.0f;
        const bool is_sel  = selected_note_ids_.contains(n.raw_note_id);
        const float v_norm = 0.50f + 0.50f * (static_cast<float>(n.velocity) / 127.0f);
        const ImVec4 fill_v = is_sel ? detail::lift(note_base_v, 0.14f) : note_base_v;
        dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), detail::to_u32(fill_v, is_sel ? 1.0f : 0.90f * v_norm), 3.0f);
        // Top highlight bevel hairline (Ableton / FL Studio polish)
        if (x1 - x0 > 6.0f && y1 - y0 >= 5.0f) {
            dl->AddLine(ImVec2(x0 + 2.0f, y0 + 1.0f), ImVec2(x1 - 2.0f, y0 + 1.0f),
                        IM_COL32(255, 255, 255, is_sel ? 140 : 65), 1.0f);
        }
        dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1),
                    is_sel ? detail::to_u32(th.text_primary) : detail::to_u32(th.note_border), 3.0f, 0, is_sel ? 1.8f : 1.0f);
        // Inline note pitch label inside spacious notes
        if (!is_drums && row_h >= 13.0f && (x1 - x0) >= 28.0f) {
            const std::string ptxt = midi_pitch_display_name(n.pitch, false);
            dl->AddText(ImVec2(x0 + 4.0f, y0 - 0.5f), note_ink, ptxt.c_str());
        }
    }

    if (drag_mode_ == DragMode::BoxSelect) {
        const ImVec2 cm = ImGui::GetIO().MousePos;
        const ImVec2 b0(std::min(drag_start_mouse_.x, cm.x), std::min(drag_start_mouse_.y, cm.y));
        const ImVec2 b1(std::max(drag_start_mouse_.x, cm.x), std::max(drag_start_mouse_.y, cm.y));
        dl->AddRectFilled(b0, b1, detail::to_u32(th.accent, 0.18f));
        dl->AddRect(b0, b1, detail::to_u32(th.accent, 0.85f));
    }

    // Loop Start / End vertical guide lines in Piano Roll
    {
        const float lx0 = time_to_x(project_.ui.loop_start_sec);
        const float lx1 = time_to_x(project_.ui.loop_end_sec);
        const ImU32 l_c = detail::to_u32(project_.ui.loop_enabled ? th.loop_l_on : th.text_disabled, project_.ui.loop_enabled ? 0.65f : 0.30f);
        const ImU32 r_c = detail::to_u32(project_.ui.loop_enabled ? th.loop_r_on : th.text_disabled, project_.ui.loop_enabled ? 0.65f : 0.30f);
        dl->AddLine(ImVec2(lx0, grid_min.y), ImVec2(lx0, grid_max.y), l_c, 1.4f);
        dl->AddLine(ImVec2(lx1, grid_min.y), ImVec2(lx1, grid_max.y), r_c, 1.4f);
    }

    const float play_x = time_to_x(play_s);
    dl->AddLine(ImVec2(play_x, grid_min.y), ImVec2(play_x, grid_max.y), detail::to_u32(th.playhead, 0.95f), 1.7f);
    dl->PopClipRect();

    // Interactive Mouse Editing (supports middle-mouse 2D horizontal + vertical pitch panning!)
    ImGui::SetCursorScreenPos(grid_min);
    ImGui::InvisibleButton("##pr_grid_hit", ImVec2(grid_w, grid_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                               ImGuiButtonFlags_MouseButtonMiddle);
    const ImGuiIO& io        = ImGui::GetIO();
    const bool grid_hovered  = ImGui::IsItemHovered();
    const bool grid_active   = ImGui::IsItemActive();
    const ImVec2 mouse_p     = io.MousePos;
    const double mouse_t_raw = std::max(0.0, x_to_time(mouse_p.x));
    const double mouse_t     = snap_time(mouse_t_raw, io.KeyAlt);
    const int    mouse_pitch = y_to_pitch(mouse_p.y);

    if (grid_hovered) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            if (io.KeyShift) {
                pianoroll_center_pitch_ = std::clamp(pianoroll_center_pitch_ + io.MouseWheel * 3.0f, 6.0f, 121.0f);
            } else {
                const double anchor_t = x_to_time(mouse_p.x);
                const float new_px    = std::clamp(project_.ui.piano_roll_px_per_sec * std::pow(1.18f, io.MouseWheel), 40.0f, 700.0f);
                project_.ui.piano_roll_px_per_sec = new_px;
                const float new_max               = std::max(0.0f, static_cast<float>(dur_s) - (grid_w / new_px) * 0.4f);
                pianoroll_scroll_s_               = std::clamp(
                    static_cast<float>(anchor_t - static_cast<double>(mouse_p.x - grid_min.x) / new_px), 0.0f, new_max);
            }
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            pianoroll_scroll_s_ = std::clamp(pianoroll_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_pr_scroll);
        }
    }
    if ((grid_hovered || grid_active) && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f)) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        pianoroll_scroll_s_     = std::clamp(pianoroll_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_pr_scroll);
        pianoroll_center_pitch_ = std::clamp(pianoroll_center_pitch_ + io.MouseDelta.y / row_h, 6.0f, 121.0f);
    }

    auto hit_test_note = [&](ImVec2 mp, int& out_edge) -> const NoteEvent* {
        out_edge = 0;
        for (auto it = cur_track.notes.rbegin(); it != cur_track.notes.rend(); ++it) {
            const float x0 = time_to_x(it->onset_sec);
            const float x1 = std::max(x0 + (is_drums ? 7.0f : 4.0f), time_to_x(it->offset_sec));
            const float y0 = pitch_to_y(it->pitch);
            if (mp.x >= x0 - 2.0f && mp.x <= x1 + 2.0f && mp.y >= y0 && mp.y <= y0 + row_h) {
                if (!is_drums && (x1 - x0) >= 14.0f) {
                    if (mp.x <= x0 + 6.0f) out_edge = -1;
                    else if (mp.x >= x1 - 6.0f) out_edge = +1;
                }
                return &(*it);
            }
        }
        return nullptr;
    };

    if (grid_hovered && drag_mode_ == DragMode::None) {
        int edge = 0;
        if (const NoteEvent* hov = hit_test_note(mouse_p, edge)) {
            if (edge != 0) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                (tool_ == PianoRollTool::Erase && ImGui::IsMouseDown(ImGuiMouseButton_Left))) {
                std::set<int> del_ids{hov->raw_note_id};
                if (auto cmd = make_delete_notes_cmd(project_.session, cur_stem, del_ids)) {
                    history_.execute(std::move(cmd), project_.session);
                    selected_note_ids_.erase(hov->raw_note_id);
                    audio_.update_midi_schedule(project_.session);
                }
            }
        }

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            int hit_edge         = 0;
            const NoteEvent* hit = hit_test_note(mouse_p, hit_edge);
            drag_start_mouse_    = mouse_p;

            if (tool_ == PianoRollTool::Draw || (tool_ == PianoRollTool::Select && !hit && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))) {
                drag_before_overlay_ = project_.session.overlays[s_idx];
                const double step    = current_grid_step_sec(mouse_t);
                const double t1      = is_drums ? (mouse_t + 0.10) : (mouse_t + std::max(0.08, step));
                const NoteEvent cr   = project_.session.overlays[s_idx].add_drawn_note(mouse_pitch, mouse_t, t1, 98);
                project_.session.track_force_active[s_idx] = true;
                project_.session.recompute_tracks();
                audio_.update_midi_schedule(project_.session);
                selected_note_ids_  = {cr.raw_note_id};
                drag_primary_id_    = cr.raw_note_id;
                drag_anchor_time_s_ = mouse_t;
                drag_mode_          = DragMode::DrawNewNote;
                active_audition_pitch_ = mouse_pitch;
                active_audition_stem_  = cur_stem;
                audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, mouse_pitch, 98);
            } else if (tool_ == PianoRollTool::Select && hit) {
                if (!selected_note_ids_.contains(hit->raw_note_id)) selected_note_ids_ = {hit->raw_note_id};
                drag_before_overlay_ = project_.session.overlays[s_idx];
                drag_initial_notes_.clear();
                for (const auto& n : cur_track.notes) {
                    if (selected_note_ids_.contains(n.raw_note_id)) drag_initial_notes_.push_back(n);
                }
                drag_primary_id_    = hit->raw_note_id;
                drag_anchor_time_s_ = mouse_t_raw;
                drag_anchor_pitch_  = mouse_pitch;
                drag_mode_          = (hit_edge < 0) ? DragMode::ResizeLeft : ((hit_edge > 0) ? DragMode::ResizeRight : DragMode::MoveNotes);
                active_audition_pitch_ = hit->pitch;
                active_audition_stem_  = cur_stem;
                audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, hit->pitch, hit->velocity);
            } else if (tool_ == PianoRollTool::Select && !hit) {
                if (!io.KeyShift) selected_note_ids_.clear();
                drag_mode_ = DragMode::BoxSelect;
            }
        }
    }

    if (drag_mode_ != DragMode::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (drag_mode_ == DragMode::BoxSelect) {
            const double ta = x_to_time(std::min(drag_start_mouse_.x, mouse_p.x));
            const double tb = x_to_time(std::max(drag_start_mouse_.x, mouse_p.x));
            const int phi   = y_to_pitch(std::min(drag_start_mouse_.y, mouse_p.y));
            const int plo   = y_to_pitch(std::max(drag_start_mouse_.y, mouse_p.y));
            selected_note_ids_.clear();
            for (const auto& n : cur_track.notes) {
                if (n.offset_sec >= ta && n.onset_sec <= tb && n.pitch >= plo && n.pitch <= phi) {
                    selected_note_ids_.insert(n.raw_note_id);
                }
            }
        } else if (drag_mode_ == DragMode::DrawNewNote) {
            auto it = project_.session.overlays[s_idx].locked_notes.find(drag_primary_id_);
            if (it != project_.session.overlays[s_idx].locked_notes.end()) {
                it->second.offset_sec = is_drums ? (drag_anchor_time_s_ + 0.10)
                                                 : std::max(drag_anchor_time_s_ + 0.03, snap_time(mouse_t_raw, io.KeyAlt));
                project_.session.recompute_tracks();
            }
        } else if (drag_mode_ == DragMode::MoveNotes || drag_mode_ == DragMode::ResizeLeft || drag_mode_ == DragMode::ResizeRight) {
            const double raw_dt = mouse_t_raw - drag_anchor_time_s_;
            const int    dp     = mouse_pitch - drag_anchor_pitch_;
            if (std::abs(raw_dt) > 1e-3 || dp != 0) {
                UserEditOverlay working = drag_before_overlay_;
                for (const auto& orig : drag_initial_notes_) {
                    NoteEvent mod = orig;
                    if (drag_mode_ == DragMode::MoveNotes) {
                        const double new_t0 = snap_time(std::max(0.0, orig.onset_sec + raw_dt), io.KeyAlt);
                        mod.onset_sec       = new_t0;
                        mod.offset_sec      = new_t0 + orig.duration_sec();
                        mod.pitch           = std::clamp(orig.pitch + dp, 0, 127);
                    } else if (drag_mode_ == DragMode::ResizeLeft) {
                        mod.onset_sec = std::min(orig.offset_sec - 0.025, snap_time(std::max(0.0, orig.onset_sec + raw_dt), io.KeyAlt));
                    } else {
                        mod.offset_sec = std::max(orig.onset_sec + 0.025, snap_time(std::max(0.03, orig.offset_sec + raw_dt), io.KeyAlt));
                    }
                    working.modify_note(mod);
                }
                project_.session.overlays[s_idx] = std::move(working);
                project_.session.recompute_tracks();
            }
        }
    } else if (drag_mode_ != DragMode::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (active_audition_pitch_ >= 0) {
            audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
            active_audition_pitch_ = -1;
        }
        if (drag_mode_ == DragMode::DrawNewNote || drag_mode_ == DragMode::MoveNotes ||
            drag_mode_ == DragMode::ResizeLeft || drag_mode_ == DragMode::ResizeRight) {
            history_.record_applied(std::make_unique<OverlayTransitionCommand>(
                cur_stem, "Edit Notes", drag_before_overlay_, project_.session.overlays[s_idx]));
            audio_.update_midi_schedule(project_.session);
        }
        drag_mode_ = DragMode::None;
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, grid_max.y + 3.0f));
    if (max_pr_scroll > 0.01f) {
        ImGui::SetNextItemWidth(avail.x);
        ImGui::SliderFloat("##pr_sc", &pianoroll_scroll_s_, 0.0f, max_pr_scroll, "");
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

// ============================================================================
// Optional Collapsible Track Settings Drawer (Hidden by Default)
// ============================================================================
void WorkstationUI::render_track_inspector_drawer(float width) {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##TrackInspectorDrawer", ImVec2(width, 0.0f), ImGuiChildFlags_Borders);

    const StemKind sk    = project_.ui.selected_stem;
    const auto     idx   = static_cast<size_t>(sk);
    const auto&    spec  = stem_spec(sk);
    const auto&    trk   = project_.session.tracks[idx];
    auto&          clean = project_.session.track_cleanup[idx];
    auto&          mix   = project_.session.track_mixer[idx];
    const ImVec4   st_c  = stem_color_vec4(sk, 1.0f);

    ImGui::ColorButton("##ic", st_c, ImGuiColorEditFlags_NoTooltip, ImVec2(14, 14));
    ImGui::SameLine();
    ImGui::TextColored(th.text_primary, "%s", trk.name.c_str());
    ImGui::SameLine(width - 36.0f);
    if (ui_icons::icon_button("##close_insp", Icon::Close, "Close Settings", false, th.accent, ImVec2(22.0f, 20.0f))) {
        project_.ui.show_inspector = false;
    }
    ImGui::Separator();

    ImGui::TextDisabled("MIXER");
    bool mix_dirty = false;
    {
        float ag = mix.audio_gain * 100.0f;
        char al[32];
        std::snprintf(al, sizeof(al), "Audio Gain  %.0f%%", ag);
        if (daw_widgets::daw_fader("##insp_ag", &ag, 0.0f, 200.0f, 100.0f, ImVec2(-1.0f, 24.0f), st_c, al, mix.audio_mute)) {
            mix.audio_gain = std::clamp(ag / 100.0f, 0.0f, 2.0f);
            mix_dirty      = true;
        }
    }
    if (view_stage_ == WorkflowStage::Transcribed) {
        float mg = mix.midi_gain * 100.0f;
        char ml[32];
        std::snprintf(ml, sizeof(ml), "MIDI Gain  %.0f%%", mg);
        if (daw_widgets::daw_fader("##insp_mg", &mg, 0.0f, 200.0f, 100.0f, ImVec2(-1.0f, 24.0f), th.accent_secondary, ml, mix.midi_mute)) {
            mix.midi_gain = std::clamp(mg / 100.0f, 0.0f, 2.0f);
            mix_dirty     = true;
        }
    }
    if (mix_dirty) audio_.sync_track_mixers(project_.session.track_mixer);

    if (sk != StemKind::Drums && view_stage_ == WorkflowStage::Transcribed) {
        ImGui::Spacing();
        const auto& gm_names = gm_program_names();
        int prog             = std::clamp(project_.session.track_gm_programs[idx], 0, 127);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##insp_gm", gm_names[static_cast<size_t>(prog)])) {
            for (int p = 0; p < 128; ++p) {
                if (ImGui::Selectable(gm_names[static_cast<size_t>(p)], p == prog)) {
                    project_.session.track_gm_programs[idx] = p;
                    on_tracks_or_edits_changed(false);
                }
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("General MIDI Playback Instrument");
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextDisabled("TRANSCRIPTION & CLEANUP");
    if (sk != StemKind::Sfx) {
        const AmtModelKind cur_model = project_.session.track_amt_model[idx];
        const AmtModelKind eff_auto  = pipeline_
                                           ? pipeline_->resolve_amt_model(sk, AmtModelKind::Auto)
                                           : (sk == StemKind::Vocals
                                                  ? AmtModelKind::SomeVocal
                                                  : (sk == StemKind::Strings ? AmtModelKind::BasicPitch : AmtModelKind::MuScriptor));
        char preview_buf[64];
        if (cur_model == AmtModelKind::Auto) {
            std::snprintf(preview_buf, sizeof(preview_buf), "Auto (%s)", amt_model_display_name(eff_auto));
        } else {
            std::snprintf(preview_buf, sizeof(preview_buf), "%s", amt_model_display_name(cur_model));
        }
        ImGui::BeginDisabled(is_busy());
        if (ImGui::BeginCombo("MIDI Model", preview_buf)) {
            for (int mi = 0; mi < kNumAmtModels; ++mi) {
                const auto mk = static_cast<AmtModelKind>(mi);
                if (!amt_model_supports_stem(mk, sk)) continue;
                if (mk == AmtModelKind::SomeVocal && pipeline_ && !pipeline_->has_some_vocal()) continue;
                if (mk == AmtModelKind::MuScriptor && pipeline_ && !pipeline_->has_muscriptor()) continue;
                char lbl[64];
                if (mk == AmtModelKind::Auto) {
                    std::snprintf(lbl, sizeof(lbl), "Auto (%s)", amt_model_display_name(eff_auto));
                } else {
                    std::snprintf(lbl, sizeof(lbl), "%s", amt_model_display_name(mk));
                }
                if (ImGui::Selectable(lbl, mk == cur_model)) {
                    if (mk != cur_model) {
                        project_.session.track_amt_model[idx] = mk;
                        if (view_stage_ == WorkflowStage::Transcribed) {
                            start_retranscribe_stem_async(sk);
                        }
                    }
                }
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
    }
    bool dirty = false;
    static constexpr std::array<const char*, 7> kSubdivs = {"1/16", "1/8", "1/8T", "1/16T", "1/4", "auto", "off"};
    if (ImGui::BeginCombo("Quantize", clean.quantize_subdivision.c_str())) {
        for (const char* sub : kSubdivs) {
            if (ImGui::Selectable(sub, clean.quantize_subdivision == sub)) {
                clean.quantize_subdivision = sub;
                dirty                      = true;
            }
        }
        ImGui::EndCombo();
    }
    if (clean.quantize_subdivision != "off") {
        dirty |= ImGui::SliderFloat("Q Strength", &clean.quantize_strength, 0.0f, 1.0f, "%.2f");
    }
    dirty |= ImGui::SliderFloat("Onset", &clean.onset_threshold, 0.05f, 0.95f, "%.2f");
    if (sk != StemKind::Drums) {
        dirty |= ImGui::SliderFloat("Frame", &clean.frame_threshold, 0.05f, 0.95f, "%.2f");
        dirty |= ImGui::SliderFloat("Min Len", &clean.min_duration_ms, 10.0f, 200.0f, "%.0f ms");
    }
    dirty |= ImGui::SliderInt("Min Vel", &clean.min_velocity, 1, 90);
    dirty |= ImGui::Checkbox("De-bleed", &clean.debleed_enabled);
    if (sk != StemKind::Drums) {
        bool pb_en = clean.pitch_bend_enabled.value_or(spec.pitch_bend_default);
        if (ImGui::Checkbox("Pitch Bend", &pb_en)) {
            clean.pitch_bend_enabled = pb_en;
            dirty                    = true;
        }
    }
    if (dirty) on_tracks_or_edits_changed(false);

    if (view_stage_ == WorkflowStage::Transcribed) {
        ImGui::Separator();
        ImGui::BeginDisabled(is_busy());
        ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.accent, th.is_light ? -0.06f : 0.08f));
        ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
        if (ImGui::Button("Re-Transcribe Track", ImVec2(-1.0f, 28.0f))) {
            start_retranscribe_stem_async(sk);
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void WorkstationUI::render_path_modal_popups() {
    if (open_popup_next_) {
        ImGui::OpenPopup("Midifier File Action");
        open_popup_next_ = false;
    }

    if (ImGui::BeginPopupModal("Midifier File Action", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const char* title = "Enter File Path";
        if (popup_mode_ == PathPopupMode::OpenAudio) title = "Open Audio File (.wav, .mp3, .flac)";
        else if (popup_mode_ == PathPopupMode::OpenProject) title = "Open .midifier Project";
        else if (popup_mode_ == PathPopupMode::SaveProject) title = "Save .midifier Project";
        else if (popup_mode_ == PathPopupMode::ExportMidi) title = "Export Quantized MIDI (.mid)";
        else if (popup_mode_ == PathPopupMode::ExportStems) title = "Export Separated WAV Stems Folder";

        ImGui::Text("%s", title);
        ImGui::SetNextItemWidth(420.0f);
        const bool enter = ImGui::InputText("##filepath", path_input_buf_.data(), path_input_buf_.size(),
                                            ImGuiInputTextFlags_EnterReturnsTrue);

        if (popup_mode_ == PathPopupMode::SaveProject) {
            ImGui::Checkbox("Portable single-file .midifier bundle", &save_embed_stems_);
        } else if (popup_mode_ == PathPopupMode::ExportStems) {
            ImGui::Checkbox("Include quiet stems", &export_gated_stems_);
        }

        if (ImGui::Button("Confirm", ImVec2(110.0f, 0.0f)) || enter) {
            const std::filesystem::path p(path_input_buf_.data());
            if (!p.empty()) {
                if (popup_mode_ == PathPopupMode::OpenAudio) start_open_audio_async(p);
                else if (popup_mode_ == PathPopupMode::OpenProject) load_project_file(p);
                else if (popup_mode_ == PathPopupMode::SaveProject) save_project_file(p, save_embed_stems_);
                else if (popup_mode_ == PathPopupMode::ExportMidi) export_midi_file(p);
                else if (popup_mode_ == PathPopupMode::ExportStems) export_stems_folder(p, export_gated_stems_);
            }
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f))) {
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void WorkstationUI::render_gpu_progress_overlay() {
    if (!is_busy() || progress_overlay_minimized_) return;

    const auto& th          = current_daw_theme();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::GetBackgroundDrawList(const_cast<ImGuiViewport*>(vp))->AddRectFilled(
        vp->WorkPos,
        ImVec2(vp->WorkPos.x + vp->WorkSize.x, vp->WorkPos.y + vp->WorkSize.y),
        detail::to_u32(th.overlay_backdrop));

    const ImVec2 card_size(std::min(550.0f, vp->WorkSize.x - 40.0f), std::min(300.0f, vp->WorkSize.y - 40.0f));
    ImGui::SetNextWindowPos(
        ImVec2(vp->WorkPos.x + (vp->WorkSize.x - card_size.x) * 0.5f,
               vp->WorkPos.y + (vp->WorkSize.y - card_size.y) * 0.5f),
        ImGuiCond_Always);
    ImGui::SetNextWindowSize(card_size, ImGuiCond_Always);

    ImGui::PushStyleColor(ImGuiCol_WindowBg, th.bg_popup);
    ImGui::PushStyleColor(ImGuiCol_Border, detail::with_alpha(th.accent, 0.85f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 16.0f));

    constexpr ImGuiWindowFlags kOverlayFlags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoTitleBar;

    if (ImGui::Begin("##GpuPipelineProgressHUD", nullptr, kOverlayFlags)) {
        const float overall_p  = worker_progress_.load(std::memory_order_relaxed);
        const bool  cancelling = is_cancelling();

        std::string job_title, headline, detail;
        std::vector<std::string> log_copy;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            job_title = worker_job_title_;
            headline  = worker_stage_msg_;
            detail    = worker_detail_msg_;
            log_copy  = worker_activity_log_;
        }

        const double elapsed_s = std::max(
            0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count());
        const bool has_eta = (!cancelling && overall_p >= 0.06f && elapsed_s >= 1.5);
        double eta_s = 0.0;
        if (has_eta) {
            const double rate = static_cast<double>(overall_p) / std::max(0.5, elapsed_s);
            eta_s             = (rate > 1e-5) ? std::max(0.0, (1.0 - static_cast<double>(overall_p)) / rate) : 0.0;
        }

        // Animated spinner + title + elapsed readout
        ImDrawList* dl     = ImGui::GetWindowDrawList();
        const ImVec2 cur_p = ImGui::GetCursorScreenPos();
        const float radius = 11.0f;
        const ImVec2 center(cur_p.x + radius + 2.0f, cur_p.y + radius + 4.0f);
        const float t_anim = static_cast<float>(ImGui::GetTime());
        dl->AddCircle(center, radius, detail::to_u32(th.border, 0.70f), 24, 2.5f);
        dl->PathClear();
        dl->PathArcTo(center, radius, t_anim * 4.4f, t_anim * 4.4f + 2.15f, 20);
        dl->PathStroke(detail::to_u32(cancelling ? th.danger : th.accent), 0, 3.0f);

        ImGui::Dummy(ImVec2(radius * 2.0f + 10.0f, radius * 2.0f + 6.0f));
        ImGui::SameLine();
        ImGui::BeginGroup();
        ImGui::TextColored(
            cancelling ? th.danger : th.accent,
            "%s", cancelling ? "Stopping GPU..." : headline.c_str());

        char time_line[140];
        const int el_m = static_cast<int>(elapsed_s) / 60;
        const int el_s = static_cast<int>(elapsed_s) % 60;
        std::snprintf(time_line, sizeof(time_line), "%s  |  %02d:%02d elapsed", job_title.c_str(), el_m, el_s);
        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        ImGui::TextDisabled("%s", time_line);
        if (ui_fonts().mono) ImGui::PopFont();
        ImGui::EndGroup();

        ImGui::Separator();
        char ov_lbl[96];
        if (has_eta) {
            std::snprintf(ov_lbl, sizeof(ov_lbl), "%.0f%%  -  ETA %02d:%02d",
                          overall_p * 100.0f, static_cast<int>(eta_s) / 60, static_cast<int>(eta_s) % 60);
        } else {
            std::snprintf(ov_lbl, sizeof(ov_lbl), "%.0f%%", overall_p * 100.0f);
        }
        ImGui::ProgressBar(overall_p, ImVec2(-1.0f, 22.0f), ov_lbl);
        ImGui::TextDisabled("%s", detail.c_str());

        ImGui::Spacing();
        const float footer_h = ImGui::GetFrameHeight() + 10.0f;
        const float log_h    = std::max(44.0f, ImGui::GetContentRegionAvail().y - footer_h);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_canvas);
        ImGui::BeginChild("##gpu_log", ImVec2(-1.0f, log_h), ImGuiChildFlags_Borders);
        for (const auto& line : log_copy) ImGui::TextUnformatted(line.c_str());
        if (activity_log_autoscroll_) {
            ImGui::SetScrollHereY(1.0f);
            activity_log_autoscroll_ = false;
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();

        // Bottom-aligned Minimize & Cancel buttons
        const float rem_y = ImGui::GetContentRegionAvail().y;
        const float btn_h = ImGui::GetFrameHeight();
        if (rem_y > btn_h) {
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (rem_y - btn_h));
        }
        if (ImGui::Button("Minimize", ImVec2(110.0f, 0.0f))) {
            progress_overlay_minimized_ = true;
        }
        ImGui::SameLine(card_size.x - 18.0f - 130.0f);
        ImGui::BeginDisabled(cancelling);
        ImGui::PushStyleColor(ImGuiCol_Button, th.danger);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.danger, 0.08f));
        ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.danger));
        if (ImGui::Button(cancelling ? "Stopping..." : "Cancel [Esc]", ImVec2(130.0f, 0.0f))) {
            cancel_active_job();
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
    }
    ImGui::End();

    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
}

void WorkstationUI::render_frame() {
    poll_worker_and_queued_actions();
    handle_global_shortcuts();

    const auto& th          = current_daw_theme();
    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    constexpr ImGuiWindowFlags kRootFlags =
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
    ImGui::Begin("##MidifierRoot", nullptr, kRootFlags);
    ImGui::PopStyleVar(3);

    render_top_toolbar();

    constexpr float kStatusH = 28.0f;
    const float body_h       = std::max(160.0f, ImGui::GetContentRegionAvail().y - kStatusH);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
    ImGui::BeginChild("##MidifierWorkspaceBody", ImVec2(0.0f, body_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);

    if (!has_session_) {
        render_empty_landing();
    } else if (view_stage_ == WorkflowStage::BeatSetup) {
        render_beat_setup_stage();
    } else {
        const bool show_insp = project_.ui.show_inspector;
        const bool show_pr   = project_.ui.show_piano_roll && (view_stage_ == WorkflowStage::Transcribed);
        const ImVec2 avail   = ImGui::GetContentRegionAvail();
        const float insp_w   = show_insp ? 268.0f : 0.0f;
        const float main_w   = std::max(240.0f, avail.x - (show_insp ? (insp_w + 6.0f) : 0.0f));

        ImGui::BeginChild("##MainStageColumn", ImVec2(main_w, 0.0f), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
        if (show_pr) {
            constexpr float kSplitH = 8.0f;
            const float min_tracks_h = 130.0f;
            const float min_pr_h     = 140.0f;
            const float max_pr_h     = std::max(min_pr_h, avail.y - min_tracks_h - kSplitH - 4.0f);
            project_.ui.piano_roll_height = std::clamp(project_.ui.piano_roll_height, min_pr_h, max_pr_h);
            const float pr_h     = project_.ui.piano_roll_height;
            const float tracks_h = std::max(min_tracks_h, avail.y - pr_h - kSplitH - 4.0f);

            ImGui::BeginChild("##TracksSplitTop", ImVec2(0.0f, tracks_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
            render_tracks_stage();
            ImGui::EndChild();

            // Draggable horizontal splitter to resize Piano Roll bottom panel vertically
            const ImVec2 sp_pos = ImGui::GetCursorScreenPos();
            ImGui::InvisibleButton("##pr_vsplitter", ImVec2(-1.0f, kSplitH));
            const bool sp_hov = ImGui::IsItemHovered();
            const bool sp_act = ImGui::IsItemActive();
            if (sp_hov || sp_act) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
            }
            if (sp_act) {
                project_.ui.piano_roll_height =
                    std::clamp(project_.ui.piano_roll_height - ImGui::GetIO().MouseDelta.y, min_pr_h, max_pr_h);
            }
            ImDrawList* sp_dl = ImGui::GetWindowDrawList();
            const float sp_w  = ImGui::GetContentRegionAvail().x;
            const float mid_y = sp_pos.y + kSplitH * 0.5f;
            const ImU32 sp_c  = detail::to_u32((sp_hov || sp_act) ? th.accent : th.splitter_idle);
            sp_dl->AddLine(ImVec2(sp_pos.x, mid_y), ImVec2(sp_pos.x + sp_w, mid_y), sp_c, 1.5f);
            const float grip_x0 = sp_pos.x + sp_w * 0.5f - 28.0f;
            sp_dl->AddRectFilled(ImVec2(grip_x0, mid_y - 2.0f), ImVec2(grip_x0 + 56.0f, mid_y + 2.0f), sp_c, 2.0f);

            render_piano_roll_embedded(pr_h);
        } else {
            render_tracks_stage();
        }
        ImGui::EndChild();

        if (show_insp) {
            ImGui::SameLine(0.0f, 6.0f);
            render_track_inspector_drawer(insp_w);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    render_status_bar();

    snap_scroll_to_playhead_ = false;
    ImGui::End();

    render_path_modal_popups();
    render_gpu_progress_overlay();
}

} // namespace midifier
