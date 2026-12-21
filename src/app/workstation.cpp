#include "app/workstation.hpp"
#include "app/daw_widgets.hpp"
#include "app/icons.hpp"
#include "app/theme.hpp"

#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/pitch_synth.hpp"
#include "core/pitch_tracker.hpp"
#include "core/time_stretch.hpp"

#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace stem {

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
        float lo = 1.0f, hi = -1.0f;
        for (size_t i = i0; i < i1; ++i) {
            const float v = has_r ? 0.5f * (buf.left[i] + buf.right[i]) : buf.left[i];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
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

    const ImVec4 base_v   = ImGui::ColorConvertU32ToFloat4(col);
    const ImU32  axis_col = detail::to_u32(base_v, 0.22f);
    dl->AddLine(ImVec2(c_min.x, mid_y), ImVec2(c_max.x, mid_y), axis_col, 1.0f);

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

} // namespace

ImU32 stem_color_u32(StemKind stem, float alpha) {
    return ImGui::ColorConvertFloat4ToU32(themed_stem_color_vec4(stem, alpha));
}

ImVec4 stem_color_vec4(StemKind stem, float alpha) {
    return themed_stem_color_vec4(stem, alpha);
}

std::string midi_pitch_display_name(int pitch) {
    static constexpr std::array<const char*, 12> kNoteNames = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    const int pc  = ((pitch % 12) + 12) % 12;
    const int oct = (pitch / 12) - 1;
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%s%d", kNoteNames[static_cast<size_t>(pc)], oct);
    return buf;
}

void WorkstationUI::apply_stem_theme(DawThemeId id, bool persist) {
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
    spec_hooks_ = std::move(hooks);
    if (has_session_ && view_stage_ == WorkflowStage::Studio) {
        rebuild_selected_spectrogram();
    }
}

void WorkstationUI::release_spectrogram_texture() {
    if (spectrogram_tex_ != ImTextureID_Invalid && spec_hooks_.destroy_texture) {
        spec_hooks_.destroy_texture(spectrogram_tex_);
    }
    spectrogram_tex_  = ImTextureID_Invalid;
    spectrogram_stem_ = -1;
}

void WorkstationUI::cancel_active_job() {
    if (is_busy()) {
        worker_cancel_requested_.store(true, std::memory_order_release);
    }
}

void WorkstationUI::shutdown_gracefully() {
    worker_cancel_requested_.store(true, std::memory_order_release);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    worker_busy_.store(false, std::memory_order_release);
}

void WorkstationUI::wait_for_worker() {
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    poll_worker_and_queued_actions();
}

void WorkstationUI::select_stem(StemKind stem) {
    const bool changed = (project_.ui.selected_stem != stem);
    if (!changed && spectrogram_stem_ == static_cast<int>(stem)) return;
    project_.ui.selected_stem = stem;
    if (changed) {
        const auto& blobs = project_.session.pitch_tracks[static_cast<size_t>(stem)].blobs;
        if (!blobs.empty()) {
            std::vector<float> pitches;
            pitches.reserve(blobs.size());
            for (const auto& b : blobs) pitches.push_back(b.target_semi);
            std::sort(pitches.begin(), pitches.end());
            pitch_view_center_midi_ = std::clamp(pitches[pitches.size() / 2], 32.0f, 88.0f);
        } else if (stem == StemKind::Bass) {
            pitch_view_center_midi_ = 45.0f;
        }
    }
    rebuild_selected_spectrogram();
}

void WorkstationUI::set_bottom_tab(StudioBottomTab tab) {
    project_.ui.bottom_tab       = tab;
    project_.ui.show_bottom_rack = true;
    if (tab == StudioBottomTab::Spectrogram) {
        rebuild_selected_spectrogram();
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
    history_.record_applied(
        std::make_unique<BeatGridTransitionCommand>(label, before, capture_beat_snapshot()));
}

void WorkstationUI::apply_undo_redo_sync() {
    auto& sess = project_.session;
    if (view_stage_ == WorkflowStage::BeatSetup) {
        const auto& grid = sess.source_beat_grid;
        if (selected_pivot_index_ >= static_cast<int>(grid.bar_pivots.size())) {
            selected_pivot_index_ = static_cast<int>(grid.bar_pivots.size()) - 1;
        }
        audio_.update_beat_grid(grid);
    } else {
        auto eff_ducks = sess.stem_duck_regions;
        if (sess.tempo_warp.enabled && !sess.warp_map.empty()) {
            for (int s = 0; s < kNumStems; ++s) {
                eff_ducks[static_cast<size_t>(s)] = warp_duck_regions(sess.stem_duck_regions[static_cast<size_t>(s)], sess.warp_map, true);
            }
        }
        audio_.update_duck_regions(eff_ducks);
        audio_.update_beat_grid(sess.active_beat_grid());
        // Refresh selected stem pitch synth on undo/redo
        sess.rerender_pitch_stem(project_.ui.selected_stem);
        audio_.update_pitch_edited_stems(sess.pitch_edited_stems);
        rebuild_waveform_envelopes();
    }
}

void WorkstationUI::sync_audio_to_view_stage() {
    if (!has_session_) return;
    auto& sess = project_.session;
    audio_.pause();
    if (view_stage_ == WorkflowStage::BeatSetup) {
        if (!sess.source_audio.empty()) {
            audio_.load_source_audio(sess.source_audio, sess.source_beat_grid);
        }
        audio_.set_loop(false, 0.0, 0.0);
    } else {
        audio_.load_session(sess);
        const double dur = std::max(0.5, sess.active_duration_sec());
        if (project_.ui.loop_end_sec <= project_.ui.loop_start_sec + 0.1 || project_.ui.loop_end_sec > dur + 0.05) {
            project_.ui.loop_start_sec = 0.0;
            project_.ui.loop_end_sec   = std::min(dur, 4.0);
        }
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }
    audio_.set_metronome_volume(project_.ui.metronome_volume);
}

void WorkstationUI::set_view_stage(WorkflowStage stage) {
    if (!has_session_) return;
    if (stage == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio) return;
    if (view_stage_ == stage) return;
    view_stage_       = stage;
    need_zoom_to_fit_ = true;
    sync_audio_to_view_stage();
    if (stage == WorkflowStage::Studio) {
        rebuild_selected_spectrogram();
    }
}

void WorkstationUI::set_project(StemProject project, const std::filesystem::path& project_path) {
    project_              = std::move(project);
    current_project_path_ = project_path;
    has_session_          = true;
    history_.clear();
    selected_pivot_index_ = 0;

    if (project_.session.workflow_stage == WorkflowStage::Empty) {
        bool has_stems = false;
        for (const auto& sb : project_.session.stems_audio) {
            if (!sb.empty()) { has_stems = true; break; }
        }
        project_.session.workflow_stage = has_stems ? WorkflowStage::Studio : WorkflowStage::BeatSetup;
    }

    if (project_.session.source_beat_grid.beats_sec.empty()) {
        project_.session.source_beat_grid = project_.session.beat_grid;
    }
    if (project_.session.initial_beat_grid.beats_sec.empty()) {
        project_.session.initial_beat_grid = project_.session.source_beat_grid;
    }
    if (project_.session.song_end_sec <= project_.session.song_start_sec + 0.1) {
        project_.session.song_start_sec = 0.0;
        project_.session.song_end_sec   = !project_.session.source_audio.empty()
                                              ? project_.session.source_audio.duration_sec()
                                              : project_.session.duration_sec;
    }

    view_stage_       = project_.session.workflow_stage;
    need_zoom_to_fit_ = true;

    // Pick Vocals if active, else first loudest active stem
    if (view_stage_ == WorkflowStage::Studio) {
        const auto& stems = project_.session.active_stems();
        if (stems[static_cast<size_t>(project_.ui.selected_stem)].empty() ||
            project_.session.stem_rms_db[static_cast<size_t>(project_.ui.selected_stem)] < -50.0f) {
            int best = static_cast<int>(StemKind::Vocals);
            float best_rms = -120.0f;
            for (int s = 0; s < kNumStems; ++s) {
                if (!stems[static_cast<size_t>(s)].empty() && project_.session.stem_rms_db[static_cast<size_t>(s)] > best_rms) {
                    best_rms = project_.session.stem_rms_db[static_cast<size_t>(s)];
                    best     = s;
                }
            }
            project_.ui.selected_stem = static_cast<StemKind>(best);
        }
    }

    rebuild_waveform_envelopes();
    sync_audio_to_view_stage();
    if (view_stage_ == WorkflowStage::Studio) {
        rebuild_selected_spectrogram();
    }
    status_msg_ = "Loaded " + (project_.session.source_path.empty() ? std::string("session")
                                                                    : project_.session.source_path.filename().string());
}

void WorkstationUI::rebuild_waveform_envelopes() {
    source_waveform_ = build_waveform_envelope(project_.session.source_audio, 256);
    const auto& stems = project_.session.active_stems();
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        const auto& buf = !project_.session.pitch_edited_stems[idx].empty() ? project_.session.pitch_edited_stems[idx] : stems[idx];
        waveforms_[idx] = build_waveform_envelope(buf, 256);
    }
}

void WorkstationUI::rebuild_selected_spectrogram() {
    release_spectrogram_texture();
    if (!has_session_ || view_stage_ != WorkflowStage::Studio) return;
    const int sidx = static_cast<int>(project_.ui.selected_stem);
    if (sidx < 0 || sidx >= kNumStems) return;

    const auto& stems = project_.session.active_stems();
    const auto& buf   = !project_.session.pitch_edited_stems[static_cast<size_t>(sidx)].empty()
                            ? project_.session.pitch_edited_stems[static_cast<size_t>(sidx)]
                            : stems[static_cast<size_t>(sidx)];
    if (buf.empty()) return;

    // True 36-bin/octave Constant-Q Transform spectrogram (C1..B7, crisp down to 32.7 Hz!)
    const auto mono  = stereo_to_mono(buf);
    const int hop    = (buf.duration_sec() > 90.0) ? 1024 : 512;
    const auto cqt   = compute_cqt(mono, buf.sample_rate, hop, 36, 7, 24);
    const ImVec4 col = stem_color_vec4(project_.ui.selected_stem, 1.0f);
    auto rgba_img    = render_cqt_spectrogram_rgba(cqt, col.x, col.y, col.z, 1600);

    SpectrogramImage img;
    img.width         = rgba_img.width;
    img.height        = rgba_img.height;
    img.duration_sec  = rgba_img.duration_sec;
    img.min_midi      = rgba_img.min_midi;
    img.max_midi      = rgba_img.max_midi;
    img.rgba          = std::move(rgba_img.rgba);
    spectrogram_cpu_  = std::move(img);
    spectrogram_stem_ = sidx;
    if (spec_hooks_.upload_rgba && spectrogram_cpu_.width > 0 && spectrogram_cpu_.height > 0) {
        spectrogram_tex_ = spec_hooks_.upload_rgba(spectrogram_cpu_.width, spectrogram_cpu_.height, spectrogram_cpu_.rgba.data());
    }
}

void WorkstationUI::record_worker_progress(const PipelineProgressUpdate& upd) {
    worker_progress_.store(std::clamp(upd.overall_progress, 0.0f, 1.0f), std::memory_order_relaxed);
    worker_stage_progress_.store(std::clamp(upd.stage_progress, 0.0f, 1.0f), std::memory_order_relaxed);
    worker_stage_index_.store(upd.stage_index, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(worker_mutex_);
    if (!upd.headline.empty()) worker_stage_msg_ = upd.headline;
    if (!upd.detail.empty()) worker_detail_msg_ = upd.detail;
    if (upd.is_log_event && !upd.detail.empty()) {
        const double el = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count());
        char ts[32];
        std::snprintf(ts, sizeof(ts), "[%02d:%02d] ", static_cast<int>(el) / 60, static_cast<int>(el) % 60);
        worker_activity_log_.push_back(std::string(ts) + upd.detail);
        if (worker_activity_log_.size() > 80) worker_activity_log_.erase(worker_activity_log_.begin());
        activity_log_autoscroll_ = true;
    }
}

void WorkstationUI::ensure_pipeline_initialized_on_worker() {
    static constexpr float kOverlaps[3] = {0.50f, 0.25f, 0.125f};
    const float overlap = kOverlaps[std::clamp(separation_speed_mode_, 0, 2)];
    const auto sep_kind = static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, 4));
    if (pipeline_) {
        pipeline_->set_separator_kind(sep_kind);
        pipeline_->set_separation_overlap(overlap);
        pipeline_->set_stem_decode_mask(stem_decode_mask_);
        pipeline_->set_auto_prune_silent_stems(auto_prune_silent_);
        return;
    }
    PipelineConfig cfg;
    cfg.models_dir              = models_dir_;
    cfg.vulkan_device           = vulkan_device_;
    cfg.force_cpu               = force_cpu_;
    cfg.dynamic_tempo           = true;
    cfg.separator_kind          = sep_kind;
    cfg.separation_overlap      = overlap;
    cfg.stem_decode_mask        = stem_decode_mask_;
    cfg.auto_prune_silent_stems = auto_prune_silent_;
    pipeline_ = std::make_unique<StemPipeline>(
        cfg, &worker_cancel_requested_,
        [this](const PipelineProgressUpdate& upd) { record_worker_progress(upd); });
}

void WorkstationUI::start_open_audio_async(const std::filesystem::path& audio_path) {
    if (is_busy()) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(0, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = "Stage 1: Beat Analysis — " + audio_path.filename().string();
        worker_stage_msg_        = "Opening Audio";
        worker_detail_msg_       = "Preparing BeatThis! on Vulkan...";
        worker_activity_log_.clear();
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        completed_session_.reset();
    }

    worker_thread_ = std::thread([this, audio_path]() {
        try {
            ensure_pipeline_initialized_on_worker();
            auto sess = pipeline_->analyze_audio_file(
                audio_path, &worker_cancel_requested_, 2,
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

void WorkstationUI::start_separate_stems_async() {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    StemSession session_copy = project_.session;
    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(2, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = std::string("Decomposing Stems — ") +
                                   separator_kind_display_name(static_cast<SeparatorKind>(std::clamp(separator_model_mode_, 0, 4)));
        worker_stage_msg_        = "Separating Stems";
        worker_detail_msg_       = "Running Vulkan neural stem separation...";
        worker_activity_log_.clear();
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        completed_session_.reset();
    }

    worker_thread_ = std::thread([this, sess = std::move(session_copy)]() mutable {
        try {
            ensure_pipeline_initialized_on_worker();
            pipeline_->separate_stems(
                sess, &worker_cancel_requested_, 2,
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

void WorkstationUI::start_tempo_warp_async(bool enable, double target_bpm) {
    if (is_busy() || !has_session_) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    StemSession session_copy         = project_.session;
    session_copy.tempo_warp.enabled  = enable;
    session_copy.tempo_warp.target_bpm = std::clamp(target_bpm, 30.0, 300.0);

    if (!enable) {
        project_.session.tempo_warp.enabled = false;
        project_.session.rebuild_tempo_warp();
        rebuild_waveform_envelopes();
        sync_audio_to_view_stage();
        rebuild_selected_spectrogram();
        status_msg_ = "Restored original recording timing.";
        return;
    }

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.05f, std::memory_order_relaxed);
    worker_stage_index_.store(4, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        char tbuf[96];
        std::snprintf(tbuf, sizeof(tbuf), "Tempo Straightening -> %.2f BPM", target_bpm);
        worker_job_title_  = tbuf;
        worker_stage_msg_  = "Phase-Locked Tempo Warp";
        worker_detail_msg_ = "Warping all stems simultaneously with Signalsmith Stretch...";
        worker_activity_log_.clear();
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        completed_session_.reset();
    }

    worker_thread_ = std::thread([this, sess = std::move(session_copy)]() mutable {
        try {
            sess.rebuild_tempo_warp(&worker_cancel_requested_, [this](float f) {
                record_worker_progress({f, f, 4, "Phase-Locked Tempo Warp", "Aligning beat grid across stems...", false});
            });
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

bool WorkstationUI::load_project_file(const std::filesystem::path& project_path) {
    try {
        set_project(load_project(project_path), project_path);
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Project load failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::save_project_file(const std::filesystem::path& project_path, bool embed_stems) {
    if (!has_session_) return false;
    try {
        save_project(project_path, project_, embed_stems);
        current_project_path_ = project_path;
        status_msg_           = "Saved project -> " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Save failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_mixdown_file(const std::filesystem::path& out_path, ExportPreset preset, ExportFormat fmt) {
    if (!has_session_) return false;
    try {
        project_.session.export_mixdown(out_path, preset, fmt);
        status_msg_ = std::string("Exported ") + export_preset_label(preset) + " -> " + out_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Export failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_stems_folder(const std::filesystem::path& folder_path, ExportFormat fmt, bool include_silent) {
    if (!has_session_) return false;
    try {
        auto files = project_.session.export_stems(folder_path, fmt, include_silent, export_bake_fx_);
        status_msg_ = "Exported " + std::to_string(files.size()) + " stems -> " + folder_path.string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Batch stem export failed: ") + e.what();
        return false;
    }
}

void WorkstationUI::enqueue_external_path(const std::filesystem::path& path, const std::string& action) {
    std::lock_guard<std::mutex> lk(ext_queue_mutex_);
    ext_queue_.push_back({path, action});
}

void WorkstationUI::poll_worker_and_queued_actions() {
    // 1. Complete finished background worker jobs
    if (!is_busy()) {
        std::optional<StemSession> done_sess;
        std::string err_msg;
        bool was_cancelled = false;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            if (completed_session_.has_value()) {
                done_sess = std::move(completed_session_);
                completed_session_.reset();
            }
            if (!worker_error_.empty()) {
                err_msg = std::move(worker_error_);
                worker_error_.clear();
            }
            was_cancelled            = worker_cancelled_notice_;
            worker_cancelled_notice_ = false;
        }

        if (done_sess.has_value()) {
            StemProject next_proj = project_;
            next_proj.session     = std::move(*done_sess);
            set_project(std::move(next_proj), current_project_path_);
            if (project_.session.workflow_stage == WorkflowStage::BeatSetup) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "Measured %.2f BPM (%d/%d) — adjust Bar Pivots, Trim & Warp, then Decompose.",
                              project_.session.beat_grid.median_bpm, project_.session.beat_grid.beats_per_bar,
                              project_.session.beat_grid.beat_unit);
                status_msg_ = msg;
            } else if (project_.session.tempo_warp.enabled) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "Studio Ready — Tempo Straightened to %.2f BPM (phase-locked).",
                              project_.session.tempo_warp.target_bpm);
                status_msg_ = msg;
            } else {
                status_msg_ = "Stems ready — mix, paint duck regions, inspect chords/pitch, or export.";
            }
        } else if (!err_msg.empty()) {
            status_msg_ = "Error: " + err_msg;
        } else if (was_cancelled) {
            status_msg_ = "Operation cancelled.";
        }
    }

    // 2. Drain external file drop / native dialog queue
    std::vector<QueuedExternalAction> pending;
    {
        std::lock_guard<std::mutex> lk(ext_queue_mutex_);
        pending.swap(ext_queue_);
    }
    for (const auto& act : pending) {
        if (act.path.empty()) continue;
        if (act.action == "save_project") {
            save_project_file(act.path, save_embed_stems_);
        } else if (act.action == "export_mix") {
            export_mixdown_file(act.path, export_preset_, export_format_);
        } else if (act.action == "export_stems") {
            export_stems_folder(act.path, export_format_, export_include_silent_);
        } else if (act.action == "open_project" || act.path.extension() == ".stem" || act.path.extension() == ".json") {
            load_project_file(act.path);
        } else {
            start_open_audio_async(act.path);
        }
    }

    // 3. Keep UI speed synced if Loop Speed Trainer stepped speed on audio thread
    if (has_session_ && project_.session.master.loop_trainer_enabled) {
        project_.session.master.speed = audio_.current_speed();
    }
}

void WorkstationUI::format_musical_time(double time_sec, char* out_buf, size_t out_cap) const {
    if (!has_session_) {
        std::snprintf(out_buf, out_cap, "001:1.0");
        return;
    }
    const auto& bg = (view_stage_ == WorkflowStage::BeatSetup) ? project_.session.source_beat_grid
                                                               : project_.session.active_beat_grid();
    if (bg.downbeats_sec.empty()) {
        const double beat_s = 60.0 / std::clamp(bg.median_bpm, 30.0, 300.0);
        const int total_b   = static_cast<int>(std::floor(std::max(0.0, time_sec) / beat_s));
        const int bpb       = std::clamp(bg.beats_per_bar, 1, 16);
        std::snprintf(out_buf, out_cap, "%03d:%d.0", (total_b / bpb) + 1, (total_b % bpb) + 1);
        return;
    }

    int bar_idx = 0;
    for (size_t i = 0; i < bg.downbeats_sec.size(); ++i) {
        if (bg.downbeats_sec[i] <= time_sec + 1e-4) bar_idx = static_cast<int>(i);
        else break;
    }
    const double bar_t0  = bg.downbeats_sec[static_cast<size_t>(bar_idx)];
    const double bar_t1  = (bar_idx + 1 < static_cast<int>(bg.downbeats_sec.size()))
                               ? bg.downbeats_sec[static_cast<size_t>(bar_idx + 1)]
                               : (bar_t0 + (60.0 / std::clamp(bg.median_bpm, 30.0, 300.0)) * bg.beats_per_bar);
    const double frac    = std::clamp((time_sec - bar_t0) / std::max(0.05, bar_t1 - bar_t0), 0.0, 0.999);
    const double beats_f = frac * static_cast<double>(std::clamp(bg.beats_per_bar, 1, 16));
    const int    beat_i  = static_cast<int>(std::floor(beats_f));
    const int    sub_i   = static_cast<int>(std::floor((beats_f - beat_i) * 10.0));
    std::snprintf(out_buf, out_cap, "%03d:%d.%d", bar_idx + 1, beat_i + 1, sub_i);
}

void WorkstationUI::handle_global_shortcuts() {
    snap_scroll_to_playhead_ = false;
    const ImGuiIO& io        = ImGui::GetIO();
    if (io.WantTextInput) return;

    if (ImGui::IsKeyPressed(ImGuiKey_Escape) && is_busy()) {
        cancel_active_job();
        return;
    }
    if (!has_session_) return;

    if (ImGui::IsKeyPressed(ImGuiKey_Space)) {
        audio_.toggle_play_pause();
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Z)) {
        if (io.KeyShift) {
            if (history_.redo(project_.session)) apply_undo_redo_sync();
        } else {
            if (history_.undo(project_.session)) apply_undo_redo_sync();
        }
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Y)) {
        if (history_.redo(project_.session)) apply_undo_redo_sync();
    }

    // Numpad 0 / 1 / 3 / Divide shortcuts
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad0)) {
        audio_.seek_seconds(0.0);
        snap_scroll_to_playhead_ = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad1)) {
        if (view_stage_ == WorkflowStage::BeatSetup) {
            audio_.seek_seconds(project_.session.song_start_sec);
        } else {
            audio_.seek_seconds(project_.ui.loop_start_sec);
        }
        snap_scroll_to_playhead_ = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Keypad3)) {
        if (view_stage_ == WorkflowStage::BeatSetup) {
            audio_.seek_seconds(project_.session.song_end_sec);
        } else {
            audio_.seek_seconds(project_.ui.loop_end_sec);
        }
        snap_scroll_to_playhead_ = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_KeypadDivide) && view_stage_ == WorkflowStage::Studio) {
        project_.ui.loop_enabled = !project_.ui.loop_enabled;
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }

    // Delete selected pivot in Stage 1
    if (view_stage_ == WorkflowStage::BeatSetup && ImGui::IsKeyPressed(ImGuiKey_Delete)) {
        auto& grid = project_.session.source_beat_grid;
        if (selected_pivot_index_ >= 0 && selected_pivot_index_ < static_cast<int>(grid.bar_pivots.size()) &&
            grid.bar_pivots.size() > 1) {
            const auto before   = capture_beat_snapshot();
            const double src_d  = std::max(0.5, project_.session.source_audio.duration_sec());
            if (remove_bar_pivot(grid, static_cast<size_t>(selected_pivot_index_), src_d, project_.session.dynamic_tempo)) {
                selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
                project_.session.beat_grid = slice_beat_grid(grid, project_.session.song_start_sec, project_.session.song_end_sec, project_.session.dynamic_tempo);
                audio_.update_beat_grid(grid);
                record_beat_edit("Remove Bar Pivot", before);
            }
        }
    }
}

// ============================================================================
// Top Studio Bar (File, 2-Stage Stepper, OLED LCD, Speed/Key, A/B, Metronome, Themes)
// ============================================================================
void WorkstationUI::render_top_toolbar() {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
    ImGui::BeginChild("##TopToolbar", ImVec2(0.0f, 48.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    // 1. File / Project icon group
    if (ui_icons::icon_button("##open_a", Icon::FolderOpen, "Open Audio File", false, th.accent, ImVec2(30.0f, 30.0f))) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; }
    }
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::BeginDisabled(!has_session_);
    if (ui_icons::icon_button("##save_p", Icon::Save, "Save .stem Project", false, th.accent, ImVec2(30.0f, 30.0f))) {
        if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
        else { popup_mode_ = PathPopupMode::SaveProject; open_popup_next_ = true; }
    }
    ImGui::EndDisabled();

    // 2. Stage Stepper (1 Beat & Warp -> 2 Stems & Lab)
    if (has_session_) {
        ImGui::SameLine(0.0f, 10.0f);
        auto stage_pill = [&](const char* lbl, WorkflowStage target, bool enabled) {
            const bool active = (view_stage_ == target);
            ImGui::BeginDisabled(!enabled);
            ImGui::PushStyleColor(ImGuiCol_Button, active ? th.accent : th.bg_button);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active ? detail::lift(th.accent, 0.08f) : th.bg_button_hover);
            ImGui::PushStyleColor(ImGuiCol_Text, active ? detail::contrast_ink(th.accent) : th.text_primary);
            if (ImGui::Button(lbl, ImVec2(0.0f, 30.0f))) {
                set_view_stage(target);
            }
            ImGui::PopStyleColor(3);
            ImGui::EndDisabled();
        };

        stage_pill("1 Beat & Warp", WorkflowStage::BeatSetup, true);
        ImGui::SameLine(0.0f, 4.0f);
        const bool has_studio = (project_.session.workflow_stage >= WorkflowStage::Studio);
        stage_pill("2 Studio", WorkflowStage::Studio, has_studio);

        // Primary CTA in Stage 1: Decompose button + Separator Gear
        if (view_stage_ == WorkflowStage::BeatSetup) {
            ImGui::SameLine(0.0f, 8.0f);
            ImGui::BeginDisabled(is_busy());
            ImGui::PushStyleColor(ImGuiCol_Button, th.cta_green);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.cta_green, 0.08f));
            ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.cta_green));
            if (ImGui::Button("Decompose Stems", ImVec2(0.0f, 30.0f))) {
                start_separate_stems_async();
            }
            ImGui::PopStyleColor(3);
            ImGui::EndDisabled();

            ImGui::SameLine(0.0f, 3.0f);
            if (ui_icons::icon_button("##sep_opts", Icon::Sliders, "Separation Model & Quality", false, th.accent, ImVec2(28.0f, 30.0f))) {
                ImGui::OpenPopup("##SepOptsPopup");
            }
            if (ImGui::BeginPopup("##SepOptsPopup")) {
                ImGui::TextColored(th.accent, "Stem Separator Model");
                ImGui::Separator();
                ImGui::RadioButton("HTDemucs 6s (Fast Band)", &separator_model_mode_, 0);
                ImGui::RadioButton("Hybrid (HTDemucs -> Selective DeFormer)", &separator_model_mode_, 1);
                ImGui::RadioButton("DeFormer-S (Full 12-Stem)", &separator_model_mode_, 2);
                const bool has_rof = pipeline_ && pipeline_->has_roformer();
                ImGui::BeginDisabled(!has_rof);
                ImGui::RadioButton("Mel-Band RoFormer (Ultra Karaoke 2-Stem)", &separator_model_mode_, 3);
                ImGui::RadioButton("RoFormer + HTDemucs (Ultra Clean Band)", &separator_model_mode_, 4);
                ImGui::EndDisabled();
                if (!has_rof) ImGui::TextDisabled("  (Run python/scripts/prepare_models.py to install Mel-Band RoFormer)");

                ImGui::Separator();
                ImGui::TextDisabled("Overlap Quality");
                ImGui::RadioButton("Balanced (50%)", &separation_speed_mode_, 0); ImGui::SameLine();
                ImGui::RadioButton("Fast (25%)", &separation_speed_mode_, 1);     ImGui::SameLine();
                ImGui::RadioButton("Turbo (12.5%)", &separation_speed_mode_, 2);

                if (separator_model_mode_ == 1 || separator_model_mode_ == 2) {
                    ImGui::Separator();
                    ImGui::TextDisabled("DeFormer Sub-Stems");
                    for (int s = 0; s < kNumStems; ++s) {
                        bool bit = (stem_decode_mask_ & (1u << s)) != 0;
                        if (ImGui::Checkbox(kStemRouting[static_cast<size_t>(s)].display_name, &bit)) {
                            if (bit) stem_decode_mask_ |= static_cast<uint16_t>(1u << s);
                            else stem_decode_mask_ &= static_cast<uint16_t>(~(1u << s));
                        }
                        if (s % 2 == 0 && s + 1 < kNumStems) ImGui::SameLine(160.0f);
                    }
                }
                ImGui::EndPopup();
            }
        }
    }

    // 3. Transport + Recessed OLED Studio LCD
    if (has_session_) {
        ImGui::SameLine(0.0f, 12.0f);
        const bool playing = audio_.is_playing();
        if (ui_icons::icon_button("##play", playing ? Icon::Pause : Icon::Play, playing ? "Pause (Space)" : "Play (Space)",
                                  playing, th.cta_green, ImVec2(32.0f, 30.0f))) {
            audio_.toggle_play_pause();
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (ui_icons::icon_button("##stop", Icon::Stop, "Stop (Num 0)", false, th.danger, ImVec2(28.0f, 30.0f))) {
            audio_.stop();
        }
        ImGui::SameLine(0.0f, 3.0f);
        if (view_stage_ == WorkflowStage::Studio) {
            if (ui_icons::icon_button("##loop", Icon::Loop, "Toggle Loop (Num /)", project_.ui.loop_enabled,
                                      th.accent, ImVec2(28.0f, 30.0f))) {
                project_.ui.loop_enabled = !project_.ui.loop_enabled;
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::SameLine(0.0f, 3.0f);
        }

        // Metronome toggle + volume fader when enabled
        const bool metro = audio_.metronome_enabled();
        if (ui_icons::icon_button("##metro", Icon::Metronome, "Toggle Metronome Click", metro,
                                  th.warning_gold, ImVec2(28.0f, 30.0f))) {
            audio_.set_metronome(!metro);
        }
        if (metro) {
            ImGui::SameLine(0.0f, 4.0f);
            char clk_v_lbl[24];
            std::snprintf(clk_v_lbl, sizeof(clk_v_lbl), "Clk %.0f%%", project_.ui.metronome_volume * 100.0f);
            if (daw_widgets::daw_fader("##metro_v", &project_.ui.metronome_volume, 0.0f, 2.5f, 1.2f,
                                       ImVec2(76.0f, 26.0f), th.warning_gold, clk_v_lbl)) {
                audio_.set_metronome_volume(project_.ui.metronome_volume);
            }
        }

        // Recessed OLED LCD (Clock | Bar:Beat | BPM | Key/Chord)
        ImGui::SameLine(0.0f, 8.0f);
        char clk_buf[24]{}, bar_buf[24]{}, lcd_line[128]{};
        format_short_clock(audio_.position_seconds(), clk_buf, sizeof(clk_buf));
        format_musical_time(audio_.position_seconds(), bar_buf, sizeof(bar_buf));
        const auto& active_bg = (view_stage_ == WorkflowStage::BeatSetup) ? project_.session.source_beat_grid
                                                                          : project_.session.active_beat_grid();
        if (audio_.is_counting_in()) {
            std::snprintf(lcd_line, sizeof(lcd_line), "COUNT-IN  BEAT %d  |  %.1f BPM",
                          audio_.count_in_beat(), active_bg.median_bpm);
        } else if (project_.session.harmony.analyzed) {
            const int tr = static_cast<int>(std::lround(project_.session.master.transpose_semitones));
            std::snprintf(lcd_line, sizeof(lcd_line), "%s  |  %s  |  %.1f BPM  |  %s",
                          clk_buf, bar_buf, active_bg.median_bpm, project_.session.harmony.key.label(tr).c_str());
        } else {
            std::snprintf(lcd_line, sizeof(lcd_line), "%s  |  %s  |  %.1f BPM  %d/%d",
                          clk_buf, bar_buf, active_bg.median_bpm, active_bg.beats_per_bar, active_bg.beat_unit);
        }

        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        const ImVec2 ts   = ImGui::CalcTextSize(lcd_line);
        const float lcd_w = std::max(276.0f, ts.x + 28.0f);
        const ImVec2 lp0  = ImGui::GetCursorScreenPos();
        const ImVec2 lp1(lp0.x + lcd_w, lp0.y + 30.0f);
        ImDrawList* dl    = ImGui::GetWindowDrawList();
        dl->AddRectFilled(lp0, lp1, detail::to_u32(th.bg_lcd), 4.0f);
        dl->AddRect(lp0, lp1, detail::to_u32(th.border, 0.90f), 4.0f);
        dl->PushClipRect(ImVec2(lp0.x + 4.0f, lp0.y), ImVec2(lp1.x - 4.0f, lp1.y), true);
        dl->AddText(ImVec2(lp0.x + (lcd_w - ts.x) * 0.5f, lp0.y + (30.0f - ts.y) * 0.5f),
                    detail::to_u32(audio_.is_counting_in() ? th.warning_gold : th.accent), lcd_line);
        dl->PopClipRect();
        if (ui_fonts().mono) ImGui::PopFont();
        ImGui::Dummy(ImVec2(lcd_w, 30.0f));

        // 4. Studio Real-Time Speed, Master Transpose & A/B Reference (Stage 2)
        if (view_stage_ == WorkflowStage::Studio) {
            auto& mst = project_.session.master;
            ImGui::SameLine(0.0f, 8.0f);
            char spd_lbl[24];
            std::snprintf(spd_lbl, sizeof(spd_lbl), "Spd %.0f%%", mst.speed * 100.0f);
            if (daw_widgets::daw_fader("##spd", &mst.speed, 0.50f, 1.50f, 1.0f, ImVec2(84.0f, 26.0f), th.accent, spd_lbl)) {
                audio_.set_speed(mst.speed);
            }
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                mst.speed = 1.0f;
                audio_.set_speed(1.0f);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Playback Speed 50%%..150%% (double-click to reset 100%%)");

            ImGui::SameLine(0.0f, 4.0f);
            int semi_i = static_cast<int>(std::lround(mst.transpose_semitones));
            char key_lbl[24];
            std::snprintf(key_lbl, sizeof(key_lbl), "Key %+dst", semi_i);
            ImGui::SetNextItemWidth(74.0f);
            if (ImGui::DragInt("##key_tr", &semi_i, 0.15f, -12, 12, key_lbl)) {
                mst.transpose_semitones = static_cast<float>(std::clamp(semi_i, -12, 12));
                audio_.set_transpose(mst.transpose_semitones, mst.fine_cents);
            }
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                mst.transpose_semitones = 0.0f;
                audio_.set_transpose(0.0f, mst.fine_cents);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Master Pitch Transpose -12..+12 semitones (double-click to reset)");

            // A/B Original Mix reference toggle
            ImGui::SameLine(0.0f, 4.0f);
            const bool ab = mst.ab_original_mix;
            ImGui::PushStyleColor(ImGuiCol_Button, ab ? th.warning_gold : th.bg_button);
            ImGui::PushStyleColor(ImGuiCol_Text, ab ? detail::contrast_ink(th.warning_gold) : th.text_primary);
            if (ImGui::Button(ab ? "ORIG" : "STEM", ImVec2(48.0f, 26.0f))) {
                mst.ab_original_mix = !mst.ab_original_mix;
                audio_.set_ab_original(mst.ab_original_mix);
            }
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("A/B Reference: toggle between your Stem Mix and Original Mix");

            // Count-In toggle (0 / 1 / 2 bars)
            ImGui::SameLine(0.0f, 3.0f);
            char ci_lbl[16];
            std::snprintf(ci_lbl, sizeof(ci_lbl), "CI:%d", mst.count_in_bars);
            ImGui::PushStyleColor(ImGuiCol_Button, mst.count_in_bars > 0 ? th.accent_secondary : th.bg_button);
            ImGui::PushStyleColor(ImGuiCol_Text, mst.count_in_bars > 0 ? detail::contrast_ink(th.accent_secondary) : th.text_primary);
            if (ImGui::Button(ci_lbl, ImVec2(40.0f, 26.0f))) {
                mst.count_in_bars = (mst.count_in_bars + 1) % 3;
                audio_.sync_master(mst);
            }
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Metronome Count-In before playback (0 / 1 / 2 bars)");
        }
    }

    // 5. Right-aligned Master Gain + Theme Switcher
    const float right_w = has_session_ ? 142.0f : 38.0f;
    const float rx      = ImGui::GetWindowWidth() - right_w - 8.0f;
    if (rx > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 8.0f);

    if (has_session_) {
        char mst_lbl[24];
        std::snprintf(mst_lbl, sizeof(mst_lbl), "Out %.0f%%", project_.session.master.master_gain * 100.0f);
        if (daw_widgets::daw_fader("##mst_g", &project_.session.master.master_gain, 0.0f, 1.5f, 0.90f,
                                   ImVec2(92.0f, 26.0f), th.cta_green, mst_lbl)) {
            audio_.set_master_gain(project_.session.master.master_gain);
        }
        ImGui::SameLine(0.0f, 6.0f);
    }

    if (ui_icons::icon_button("##theme_btn", Icon::Palette, "Switch Studio Theme", false, th.accent, ImVec2(30.0f, 30.0f))) {
        ImGui::OpenPopup("##ThemePickerPopup");
    }
    if (ImGui::BeginPopup("##ThemePickerPopup")) {
        ImGui::TextColored(th.accent, "Studio Color Themes");
        ImGui::Separator();
        for (int i = 0; i < kNumDawThemes; ++i) {
            const auto id   = static_cast<DawThemeId>(i);
            const auto& pal = daw_theme_catalog()[static_cast<size_t>(i)];
            if (daw_widgets::draw_theme_picker_row(pal, current_daw_theme().id == id)) {
                set_theme(id, true);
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
// Bottom Studio Status Bar
// ============================================================================
void WorkstationUI::render_status_bar() {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::BeginChild("##StatusBar", ImVec2(0.0f, 26.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    // Live indicator dot + status message
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const ImVec4 dot_col = is_busy() ? th.warning_gold : (has_session_ ? th.cta_green : th.text_disabled);
    dl->AddCircleFilled(ImVec2(p.x + 6.0f, p.y + 9.0f), 4.0f, detail::to_u32(dot_col));
    ImGui::Dummy(ImVec2(14.0f, 14.0f));
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextUnformatted(status_msg_.c_str());

    if (is_busy() && progress_overlay_minimized_) {
        ImGui::SameLine(0.0f, 12.0f);
        char pbuf[48];
        std::snprintf(pbuf, sizeof(pbuf), "Working %.0f%% (Click to expand)",
                      worker_progress_.load(std::memory_order_relaxed) * 100.0f);
        if (ImGui::SmallButton(pbuf)) progress_overlay_minimized_ = false;
    }

    // Right-aligned GPU & Theme badge
    std::string right_txt = has_session_ && !project_.session.gpu_device_name.empty()
                                ? (project_.session.gpu_device_name + "  |  " + th.name)
                                : (std::string("Vulkan Ready  |  ") + th.name);
    const float rw = ImGui::CalcTextSize(right_txt.c_str()).x + 14.0f;
    if (ImGui::GetWindowWidth() - rw > ImGui::GetCursorPosX() + 12.0f) {
        ImGui::SameLine(ImGui::GetWindowWidth() - rw);
        ImGui::TextDisabled("%s", right_txt.c_str());
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

// ============================================================================
// Welcome / Empty Landing Hero
// ============================================================================
void WorkstationUI::render_empty_landing() {
    const auto& th   = current_daw_theme();
    const ImVec2 av  = ImGui::GetContentRegionAvail();
    const float cw   = std::min(620.0f, av.x - 32.0f);
    const float ch   = std::min(410.0f, av.y - 32.0f);
    ImGui::SetCursorPos(ImVec2(std::max(12.0f, (av.x - cw) * 0.5f), std::max(12.0f, (av.y - ch) * 0.5f)));

    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28.0f, 24.0f));
    ImGui::BeginChild("##WelcomeHero", ImVec2(cw, ch), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    ImDrawList* dl   = ImGui::GetWindowDrawList();
    const ImVec2 top = ImGui::GetCursorScreenPos();
    daw_widgets::draw_stem_emblem(dl, ImVec2(top.x + 34.0f, top.y + 34.0f), 64.0f);
    ImGui::Dummy(ImVec2(78.0f, 66.0f));
    ImGui::SameLine();
    ImGui::BeginGroup();
    if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
    ImGui::TextColored(th.text_primary, "Stem");
    if (ui_fonts().title) ImGui::PopFont();
    ImGui::TextDisabled("Native Vulkan Stem Decomposer, Karaoke, Harmony & Pitch Studio");
    ImGui::EndGroup();

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // 3 Feature workflow chips
    const float chip_w = (cw - 56.0f - 16.0f) / 3.0f;
    auto draw_chip = [&](const char* num, const char* title, const char* sub, ImVec4 accent) {
        const ImVec2 cp0 = ImGui::GetCursorScreenPos();
        const ImVec2 cp1(cp0.x + chip_w, cp0.y + 66.0f);
        dl->AddRectFilled(cp0, cp1, detail::to_u32(th.bg_canvas), 6.0f);
        dl->AddRect(cp0, cp1, detail::to_u32(accent, 0.50f), 6.0f);
        dl->AddText(ImVec2(cp0.x + 10.0f, cp0.y + 8.0f), detail::to_u32(accent), num);
        dl->AddText(ImVec2(cp0.x + 26.0f, cp0.y + 8.0f), detail::to_u32(th.text_primary), title);
        dl->AddText(ImVec2(cp0.x + 10.0f, cp0.y + 30.0f), detail::to_u32(th.text_secondary), sub);
        ImGui::Dummy(ImVec2(chip_w, 66.0f));
    };
    draw_chip("1", "Beat & Warp", "Bar Pivots, Trim\n& Tempo Straighten", th.warning_gold);
    ImGui::SameLine(0.0f, 8.0f);
    draw_chip("2", "Decompose", "RoFormer, HTDemucs\n& Hybrid 12-Stem", th.accent);
    ImGui::SameLine(0.0f, 8.0f);
    draw_chip("3", "Mix & Lab", "Karaoke, Chords,\nMelodyne & Export", th.cta_green);

    ImGui::Spacing();
    ImGui::Spacing();

    // Primary Open Audio + Open Project buttons
    ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.accent, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
    if (ImGui::Button("Open Audio File  (WAV / FLAC / MP3)", ImVec2(280.0f, 38.0f))) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; }
    }
    ImGui::PopStyleColor(3);
    ImGui::SameLine(0.0f, 10.0f);
    if (ImGui::Button("Open .stem Project", ImVec2(180.0f, 38.0f))) {
        if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
        else { popup_mode_ = PathPopupMode::OpenProject; open_popup_next_ = true; }
    }

    ImGui::Spacing();
    ImGui::TextDisabled("Or drag & drop any song directly onto this window.");

    // Theme quick swatches row
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextDisabled("Theme:");
    for (int i = 0; i < kNumDawThemes; ++i) {
        const auto id   = static_cast<DawThemeId>(i);
        const auto& pal = daw_theme_catalog()[static_cast<size_t>(i)];
        ImGui::SameLine(0.0f, 6.0f);
        ImGui::PushID(100 + i);
        const bool sel = (th.id == id);
        ImGui::PushStyleColor(ImGuiCol_Button, pal.swatches[1]);
        ImGui::PushStyleColor(ImGuiCol_Border, sel ? th.text_primary : th.border);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, sel ? 2.0f : 1.0f);
        if (ImGui::Button("##sw", ImVec2(22.0f, 18.0f))) set_theme(id, true);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", pal.name);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
        ImGui::PopID();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// ============================================================================
// Stage 1: Beat Pivots/Shadows, Trim START/END & Tempo Straighten Warp
// ============================================================================
void WorkstationUI::render_beat_setup_stage() {
    auto& sess      = project_.session;
    auto& grid      = sess.source_beat_grid;
    const double src_dur = std::max(0.5, sess.source_audio.empty() ? sess.duration_sec : sess.source_audio.duration_sec());
    if (sess.song_end_sec <= sess.song_start_sec + 0.1 || sess.song_end_sec > src_dur + 0.01) {
        sess.song_start_sec = std::clamp(sess.song_start_sec, 0.0, std::max(0.0, src_dur - 0.5));
        sess.song_end_sec   = src_dur;
    }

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

    // 1. Controls Strip: Undo/Redo, Pivot BPM & Metrum, +Pivot/-Pivot, Tempo Straighten Warp, Trim Readout, Zoom
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##BeatControls", ImVec2(0.0f, 40.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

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

    const bool has_sel_piv =
        (selected_pivot_index_ >= 0 && selected_pivot_index_ < static_cast<int>(grid.bar_pivots.size()));
    if (has_sel_piv) {
        const size_t spi = static_cast<size_t>(selected_pivot_index_);
        const auto&  pv  = grid.bar_pivots[spi];

        ImGui::SameLine(0.0f, 8.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(th.warning_gold, "P%zu", spi + 1);
        ImGui::SameLine(0.0f, 4.0f);

        float bpm_f = static_cast<float>(pv.bpm > 1.0 ? pv.bpm : 120.0);
        ImGui::SetNextItemWidth(68.0f);
        if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
        if (ImGui::DragFloat("##bpm_drag", &bpm_f, 0.05f, 30.0f, 300.0f, "%.2f")) {
            if (!bpm_drag_active_) { bpm_drag_before_ = capture_beat_snapshot(); bpm_drag_active_ = true; }
            set_pivot_tempo_and_meter(grid, spi, bpm_f, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        }
        if (ui_fonts().mono) ImGui::PopFont();
        if (bpm_drag_active_ && (ImGui::IsItemDeactivatedAfterEdit() || !ImGui::IsItemActive())) {
            record_beat_edit("Change Pivot BPM", bpm_drag_before_);
            bpm_drag_active_ = false;
        }

        ImGui::SameLine(0.0f, 3.0f);
        if (ImGui::Button("1/2x", ImVec2(34.0f, 24.0f))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 0.5, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Halve Pivot BPM", before);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ImGui::Button("2x", ImVec2(24.0f, 24.0f))) {
            const auto before = capture_beat_snapshot();
            set_pivot_tempo_and_meter(grid, spi, pv.bpm * 2.0, pv.beats_per_bar, pv.beat_unit, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
            record_beat_edit("Double Pivot BPM", before);
        }

        ImGui::SameLine(0.0f, 5.0f);
        char cur_meter[16];
        std::snprintf(cur_meter, sizeof(cur_meter), "%d/%d", pv.beats_per_bar, pv.beat_unit);
        ImGui::SetNextItemWidth(52.0f);
        if (ImGui::BeginCombo("##meter_sel", cur_meter)) {
            for (const auto& opt : kMeterOptions) {
                if (ImGui::Selectable(opt.label, pv.beats_per_bar == opt.beats_per_bar && pv.beat_unit == opt.beat_unit)) {
                    const auto before = capture_beat_snapshot();
                    set_pivot_tempo_and_meter(grid, spi, pv.bpm, opt.beats_per_bar, opt.beat_unit, src_dur, sess.dynamic_tempo);
                    notify_grid_edited();
                    record_beat_edit("Change Pivot Metrum", before);
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Button("+Pivot", ImVec2(52.0f, 24.0f))) {
        const auto before  = capture_beat_snapshot();
        const double cur_t = std::clamp(audio_.position_seconds(), 0.0, src_dur);
        const size_t pi    = add_or_promote_bar_pivot(grid, cur_t, src_dur, sess.dynamic_tempo);
        selected_pivot_index_ = static_cast<int>(pi);
        notify_grid_edited();
        record_beat_edit("Add Bar Pivot", before);
    }
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(grid.bar_pivots.size() <= 1 || !has_sel_piv);
    if (ImGui::Button("-Pivot", ImVec2(50.0f, 24.0f))) {
        const auto before = capture_beat_snapshot();
        if (remove_bar_pivot(grid, static_cast<size_t>(selected_pivot_index_), src_dur, sess.dynamic_tempo)) {
            selected_pivot_index_ = std::max(0, selected_pivot_index_ - 1);
            notify_grid_edited();
            record_beat_edit("Remove Bar Pivot", before);
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 4.0f);
    if (ui_icons::icon_button("##reset_grid", Icon::Reset, "Reset pivots & Start/End to AI detection", false, th.accent, ImVec2(24.0f, 24.0f))) {
        const auto before = capture_beat_snapshot();
        if (!sess.initial_beat_grid.beats_sec.empty()) grid = sess.initial_beat_grid;
        sess.song_start_sec   = 0.0;
        sess.song_end_sec     = src_dur;
        selected_pivot_index_ = 0;
        notify_grid_edited();
        record_beat_edit("Reset Beat Grid", before);
    }

    // Beat-Grid Tempo Straightening (Warp) Toggle & Target BPM right in Stage 1!
    ImGui::SameLine(0.0f, 10.0f);
    ImGui::Checkbox("Straighten Tempo", &sess.tempo_warp.enabled);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Phase-locked time-stretch all stems so every bar lands on an exact constant BPM");
    }
    if (sess.tempo_warp.enabled) {
        ImGui::SameLine(0.0f, 4.0f);
        float target_f = static_cast<float>(sess.tempo_warp.target_bpm > 1.0 ? sess.tempo_warp.target_bpm : grid.median_bpm);
        ImGui::SetNextItemWidth(72.0f);
        if (ImGui::DragFloat("##warp_bpm", &target_f, 0.1f, 40.0f, 240.0f, "%.1f BPM")) {
            sess.tempo_warp.target_bpm = std::clamp(static_cast<double>(target_f), 40.0, 240.0);
        }
    }

    // Trim Start/End readout
    ImGui::SameLine(0.0f, 10.0f);
    char s_buf[24]{}, e_buf[24]{};
    format_short_clock(sess.song_start_sec, s_buf, sizeof(s_buf));
    format_short_clock(sess.song_end_sec, e_buf, sizeof(e_buf));
    if (ui_fonts().mono) ImGui::PushFont(ui_fonts().mono);
    ImGui::TextColored(th.cta_green, "S %s", s_buf);
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::TextColored(th.danger, "E %s", e_buf);
    if (ui_fonts().mono) ImGui::PopFont();

    // Right-aligned zoom & follow icons
    const float rz_x = ImGui::GetWindowWidth() - 96.0f;
    if (rz_x > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rz_x);
    else ImGui::SameLine(0.0f, 8.0f);
    if (ui_icons::icon_button("##b_zout", Icon::ZoomOut, "Zoom Out", false, th.accent, ImVec2(24.0f, 24.0f))) {
        beat_view_px_per_sec_ = std::clamp(beat_view_px_per_sec_ / 1.3f, 15.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##b_zin", Icon::ZoomIn, "Zoom In", false, th.accent, ImVec2(24.0f, 24.0f))) {
        beat_view_px_per_sec_ = std::clamp(beat_view_px_per_sec_ * 1.3f, 15.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##b_fol", Icon::Follow, "Follow Playhead", follow_playhead_, th.accent, ImVec2(24.0f, 24.0f))) {
        follow_playhead_ = !follow_playhead_;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // 2. Interactive Waveform + Bar Pivots / Shadows + START/END Handles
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
        if (src_dur * beat_view_px_per_sec_ <= canvas_w * 1.15f) beat_view_px_per_sec_ = min_fit_px;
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
    const ImVec2 r_max(origin.x + canvas_w, origin.y + ruler_h);
    const ImVec2 w_min(origin.x, r_max.y);
    const ImVec2 w_max(origin.x + canvas_w, r_max.y + wave_h);

    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler), 4.0f, ImDrawFlags_RoundCornersTop);
    dl->AddRectFilled(w_min, w_max, detail::to_u32(th.bg_canvas));
    dl->AddLine(ImVec2(r_min.x, r_max.y), ImVec2(r_max.x, r_max.y), detail::to_u32(th.border), 1.0f);

    dl->PushClipRect(r_min, w_max, true);

    for (size_t bar_i = 0; bar_i + 1 < grid.downbeats_sec.size(); bar_i += 2) {
        const float bx0 = time_to_x(grid.downbeats_sec[bar_i]);
        const float bx1 = time_to_x(grid.downbeats_sec[bar_i + 1]);
        if (bx1 < w_min.x || bx0 > w_max.x) continue;
        dl->AddRectFilled(ImVec2(std::max(w_min.x, bx0), w_min.y),
                          ImVec2(std::min(w_max.x, bx1), w_max.y),
                          detail::to_u32(th.bg_canvas_alt, th.is_light ? 0.35f : 0.28f));
    }

    draw_waveform_envelope(dl, source_waveform_, w_min, w_max, view_t0, px_per_s, detail::to_u32(th.waveform_main, 0.92f));

    const float sx = time_to_x(sess.song_start_sec);
    const float ex = time_to_x(sess.song_end_sec);
    if (sx > w_min.x) {
        const ImVec2 tm(std::min(sx, w_max.x), w_max.y);
        dl->AddRectFilled(w_min, tm, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, w_min, tm, detail::to_u32(th.trim_hatch), 12.0f);
    }
    if (ex < w_max.x) {
        const ImVec2 tm(std::max(ex, w_min.x), w_min.y);
        dl->AddRectFilled(tm, w_max, detail::to_u32(th.trim_veil));
        draw_diagonal_hatch(dl, tm, w_max, detail::to_u32(th.trim_hatch), 12.0f);
    }

    for (double bt : grid.beats_sec) {
        if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, r_max.y - 5.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.65f), 1.0f);
    }

    for (size_t bar_i = 0; bar_i < grid.downbeats_sec.size(); ++bar_i) {
        const double bt = grid.downbeats_sec[bar_i];
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float x = time_to_x(bt);
        size_t piv_idx = 0;
        const bool is_piv = is_bar_pivot(grid, bt, &piv_idx, 0.025);
        const bool is_sel = is_piv && (static_cast<int>(piv_idx) == selected_pivot_index_);
        const float cy    = r_max.y - 11.0f;

        if (is_piv) {
            const auto& pv     = grid.bar_pivots[piv_idx];
            const ImVec4 pv_v  = is_sel ? detail::lift(th.warning_gold, 0.12f) : th.warning_gold;
            const ImU32 line_c = detail::to_u32(pv_v, 0.96f);
            dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y), line_c, is_sel ? 2.4f : 1.8f);
            const float dx_c = std::max(r_min.x + 7.5f, x);
            dl->AddQuadFilled(ImVec2(dx_c, cy - 6.5f), ImVec2(dx_c + 6.0f, cy),
                              ImVec2(dx_c, cy + 6.5f), ImVec2(dx_c - 6.0f, cy), line_c);
            char p_lbl[48];
            std::snprintf(p_lbl, sizeof(p_lbl), "%zu (%.1f %d/%d)", bar_i + 1, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            dl->AddText(ImVec2(dx_c + 9.0f, r_max.y - 19.0f), line_c, p_lbl);
        } else {
            dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), detail::to_u32(th.shadow_bar, 0.56f), 1.2f);
            dl->AddCircleFilled(ImVec2(x, cy), 4.0f, detail::to_u32(th.bg_ruler));
            dl->AddCircle(ImVec2(x, cy), 4.0f, detail::to_u32(th.shadow_bar, 0.88f), 12, 1.4f);
            char b_lbl[24];
            std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
            dl->AddText(ImVec2(x + 6.0f, r_max.y - 18.0f), detail::to_u32(th.text_secondary, 0.88f), b_lbl);
        }
    }

    auto draw_trim_flag = [&](float x, const char* lbl, ImVec4 col_v, bool align_left) {
        const ImU32 col = detail::to_u32(col_v, 1.0f);
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), col, 2.3f);
        const float fw = 48.0f, fh = 18.0f;
        const float fx0 = align_left ? x : (x - fw);
        dl->AddRectFilled(ImVec2(fx0, r_min.y + 1.0f), ImVec2(fx0 + fw, r_min.y + 1.0f + fh), col, 3.5f);
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        dl->AddText(ImVec2(fx0 + (fw - ts.x) * 0.5f, r_min.y + 1.0f + (fh - ts.y) * 0.5f),
                    detail::to_u32(detail::contrast_ink(col_v)), lbl);
    };
    draw_trim_flag(sx, "START", th.cta_green, true);
    draw_trim_flag(ex, "END", th.danger, false);

    const float play_x = time_to_x(play_s);
    dl->AddLine(ImVec2(play_x, r_min.y), ImVec2(play_x, w_max.y), detail::to_u32(th.playhead, 0.95f), 1.9f);
    dl->AddTriangleFilled(ImVec2(play_x - 5.5f, r_max.y - 8.5f), ImVec2(play_x + 5.5f, r_max.y - 8.5f),
                          ImVec2(play_x, r_max.y + 1.0f), detail::to_u32(th.playhead, 1.0f));

    dl->PopClipRect();
    dl->AddRect(r_min, w_max, detail::to_u32(th.border), 4.0f);

    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##beat_canvas_hit", ImVec2(canvas_w, ruler_h + wave_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered  = ImGui::IsItemHovered();
    const ImGuiIO& io   = ImGui::GetIO();
    const ImVec2 mp     = io.MousePos;

    if (hovered) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px    = std::clamp(beat_view_px_per_sec_ * std::pow(1.18f, io.MouseWheel), 15.0f, 600.0f);
            beat_view_px_per_sec_ = new_px;
            const float new_max   = std::max(0.0f, static_cast<float>(src_dur) - (canvas_w / new_px) * 0.98f);
            beat_view_scroll_s_   = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, new_max);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
    }

    struct BarHit { BeatDragTarget target = BeatDragTarget::None; size_t index = 0; double time_sec = 0.0; int bar_num = 0; };
    auto hit_test = [&](ImVec2 p) -> BarHit {
        const bool in_upper = (p.y >= r_min.y && p.y <= r_min.y + 22.0f);
        const bool in_ruler = (p.y >= r_min.y && p.y <= r_max.y + 6.0f);
        if ((in_upper && p.x >= sx - 4.0f && p.x <= sx + 48.0f) || std::abs(p.x - sx) <= 7.0f)
            return {BeatDragTarget::StartMarker, 0, sess.song_start_sec, 0};
        if ((in_upper && p.x >= ex - 48.0f && p.x <= ex + 4.0f) || std::abs(p.x - ex) <= 7.0f)
            return {BeatDragTarget::EndMarker, 0, sess.song_end_sec, 0};
        BarHit best{};
        float best_dx = 999.0f;
        for (size_t bi = 0; bi < grid.downbeats_sec.size(); ++bi) {
            const double bt = grid.downbeats_sec[bi];
            const float dx  = std::abs(p.x - time_to_x(bt));
            size_t piv_idx  = 0;
            const bool is_p = is_bar_pivot(grid, bt, &piv_idx, 0.025);
            const float tol = in_ruler ? (is_p ? 10.0f : 8.0f) : (is_p ? 7.0f : 5.5f);
            if (dx <= tol && dx < best_dx) {
                best_dx = dx;
                best = {is_p ? BeatDragTarget::PivotMarker : BeatDragTarget::ShadowMarker, is_p ? piv_idx : bi, bt, static_cast<int>(bi + 1)};
            }
        }
        return best;
    };

    if (hovered && beat_drag_target_ == BeatDragTarget::None) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }
        const BarHit hov = hit_test(mp);
        if (hov.target != BeatDragTarget::None) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            beat_ctx_time_s_        = std::clamp(x_to_time(mp.x), 0.0, src_dur);
            beat_ctx_pivot_idx_     = (hov.target == BeatDragTarget::PivotMarker) ? static_cast<int>(hov.index) : -1;
            beat_ctx_shadow_time_s_ = (hov.target == BeatDragTarget::ShadowMarker) ? hov.time_sec : -1.0;
            beat_ctx_bar_num_       = hov.bar_num;
            if (beat_ctx_pivot_idx_ >= 0) selected_pivot_index_ = beat_ctx_pivot_idx_;
            ImGui::OpenPopup("##BeatMarkerCtx");
        } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hov.target == BeatDragTarget::ShadowMarker) {
            const auto before = capture_beat_snapshot();
            selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, hov.time_sec, src_dur, sess.dynamic_tempo));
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
                size_t owner_pi = 0; int bar_k = 0;
                if (find_shadow_owner_pivot(grid, hov.time_sec, owner_pi, bar_k)) {
                    beat_drag_before_       = capture_beat_snapshot();
                    beat_drag_target_       = BeatDragTarget::ShadowMarker;
                    beat_drag_index_        = owner_pi;
                    shadow_drag_bar_offset_ = bar_k;
                    selected_pivot_index_   = static_cast<int>(owner_pi);
                }
            } else {
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, src_dur));
            }
        }
    }

    if (ImGui::BeginPopup("##BeatMarkerCtx")) {
        if (beat_ctx_pivot_idx_ >= 0 && beat_ctx_pivot_idx_ < static_cast<int>(grid.bar_pivots.size())) {
            if (ImGui::MenuItem("Remove Pivot", "Del", false, grid.bar_pivots.size() > 1)) {
                const auto before = capture_beat_snapshot();
                if (remove_bar_pivot(grid, static_cast<size_t>(beat_ctx_pivot_idx_), src_dur, sess.dynamic_tempo)) {
                    selected_pivot_index_ = std::max(0, beat_ctx_pivot_idx_ - 1);
                    notify_grid_edited();
                    record_beat_edit("Remove Bar Pivot", before);
                }
            }
        } else if (beat_ctx_shadow_time_s_ >= 0.0) {
            if (ImGui::MenuItem("Convert Shadow to Pivot")) {
                const auto before = capture_beat_snapshot();
                selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, beat_ctx_shadow_time_s_, src_dur, sess.dynamic_tempo));
                notify_grid_edited();
                record_beat_edit("Convert Shadow to Pivot", before);
            }
        } else if (ImGui::MenuItem("Add Pivot Here")) {
            const auto before = capture_beat_snapshot();
            selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, beat_ctx_time_s_, src_dur, sess.dynamic_tempo));
            notify_grid_edited();
            record_beat_edit("Add Bar Pivot", before);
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
        const double target_t = std::clamp(x_to_time(mp.x), 0.0, src_dur);
        if (beat_drag_target_ == BeatDragTarget::StartMarker) {
            sess.song_start_sec = std::clamp(target_t, 0.0, std::max(0.0, sess.song_end_sec - 0.5));
            notify_grid_edited();
        } else if (beat_drag_target_ == BeatDragTarget::EndMarker) {
            sess.song_end_sec = std::clamp(target_t, std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
            notify_grid_edited();
        } else if (beat_drag_target_ == BeatDragTarget::PivotMarker) {
            move_bar_pivot(grid, beat_drag_index_, target_t, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        } else if (beat_drag_target_ == BeatDragTarget::ShadowMarker) {
            adjust_pivot_bpm_from_shadow(grid, beat_drag_index_, shadow_drag_bar_offset_, target_t, src_dur, sess.dynamic_tempo);
            notify_grid_edited();
        }
    } else if (beat_drag_target_ != BeatDragTarget::None) {
        record_beat_edit("Edit Beat Grid", beat_drag_before_);
        beat_drag_target_ = BeatDragTarget::None;
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, w_max.y + 4.0f));
    if (max_scroll > 0.01f) {
        ImGui::SetNextItemWidth(canvas_w);
        ImGui::SliderFloat("##beat_scroll", &beat_view_scroll_s_, 0.0f, max_scroll, "");
    } else {
        ImGui::Dummy(ImVec2(canvas_w, 10.0f));
    }
    ImGui::TextDisabled("Gold = Pivot (drag to move, click to edit BPM/Metrum) | Blue = Shadow (drag to tune BPM) | Straighten Tempo warps all stems to constant BPM");
    ImGui::EndChild();
}

// ============================================================================
// Stage 2: Stem Mixer + Dual-Layer Waveforms + Duck/Fade Painting + Resizable 4-Tab Lab
// ============================================================================
void WorkstationUI::render_studio_stage() {
    auto& sess      = project_.session;
    const auto& th  = current_daw_theme();
    const double dur = std::max(0.5, sess.active_duration_sec());

    // 1. Studio Action Strip (Seek vs Duck Paint, Duck dB/Fade, Tempo Warp live apply, Quick Karaoke, Rack toggle)
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##StudioTools", ImVec2(0.0f, 38.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    if (ui_icons::icon_button("##st_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.undo(sess)) apply_undo_redo_sync();
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##st_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.redo(sess)) apply_undo_redo_sync();
    }

    ImGui::SameLine(0.0f, 10.0f);
    const bool is_seek = (timeline_tool_ == TimelineTool::Seek);
    if (ui_icons::icon_button("##t_seek", Icon::Cursor, "Seek & Select Tool", is_seek, th.accent, ImVec2(26.0f, 24.0f))) {
        timeline_tool_ = TimelineTool::Seek;
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##t_duck", Icon::Scissors, "Paint Duck / Mute Regions on Waveforms", !is_seek, th.danger, ImVec2(26.0f, 24.0f))) {
        timeline_tool_ = TimelineTool::Duck;
    }
    if (!is_seek) {
        ImGui::SameLine(0.0f, 6.0f);
        ImGui::SetNextItemWidth(76.0f);
        ImGui::DragFloat("##duck_db", &duck_paint_gain_db_, 1.0f, -96.0f, 0.0f,
                         duck_paint_gain_db_ <= -90.0f ? "Mute" : "%.0f dB");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Target attenuation for painted Duck regions (-96 = full mute, -18 = vocal guide)");
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::SetNextItemWidth(62.0f);
        ImGui::DragFloat("##duck_fade", &duck_paint_fade_ms_, 1.0f, 5.0f, 250.0f, "%.0fms");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Crossfade ramp at Duck region edges");
    }

    // One-click Karaoke & Reset Mix pills
    ImGui::SameLine(0.0f, 10.0f);
    const bool vocals_muted = sess.track_mixer[static_cast<size_t>(StemKind::Vocals)].mute;
    ImGui::PushStyleColor(ImGuiCol_Button, vocals_muted ? th.accent : th.bg_button);
    ImGui::PushStyleColor(ImGuiCol_Text, vocals_muted ? detail::contrast_ink(th.accent) : th.text_primary);
    if (ImGui::Button("Karaoke", ImVec2(66.0f, 24.0f))) {
        sess.track_mixer[static_cast<size_t>(StemKind::Vocals)].mute = !vocals_muted;
        audio_.sync_track_mixers(sess.track_mixer);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Quick-toggle Vocal mute for instant Karaoke");

    // Live Tempo Straighten Warp toggle
    ImGui::SameLine(0.0f, 8.0f);
    bool warp_en = sess.tempo_warp.enabled;
    if (ImGui::Checkbox("Warp", &warp_en)) {
        start_tempo_warp_async(warp_en, sess.tempo_warp.target_bpm > 1.0 ? sess.tempo_warp.target_bpm : sess.beat_grid.median_bpm);
    }
    if (sess.tempo_warp.enabled) {
        ImGui::SameLine(0.0f, 4.0f);
        float w_bpm = static_cast<float>(sess.tempo_warp.target_bpm);
        ImGui::SetNextItemWidth(70.0f);
        ImGui::DragFloat("##st_wbpm", &w_bpm, 0.25f, 40.0f, 240.0f, "%.1f");
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            start_tempo_warp_async(true, static_cast<double>(w_bpm));
        }
    }

    // Right-aligned Zoom, Show Silent Stems, Bottom Rack toggle
    const float rx = ImGui::GetWindowWidth() - 210.0f;
    if (rx > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 8.0f);

    ImGui::Checkbox("All", &project_.ui.show_silent_stems);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show silent/inactive stems");
    ImGui::SameLine(0.0f, 6.0f);
    if (ui_icons::icon_button("##st_zout", Icon::ZoomOut, "Zoom Out", false, th.accent, ImVec2(24.0f, 24.0f))) {
        project_.ui.timeline_px_per_sec = std::clamp(project_.ui.timeline_px_per_sec / 1.3f, 18.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 2.0f);
    if (ui_icons::icon_button("##st_zin", Icon::ZoomIn, "Zoom In", false, th.accent, ImVec2(24.0f, 24.0f))) {
        project_.ui.timeline_px_per_sec = std::clamp(project_.ui.timeline_px_per_sec * 1.3f, 18.0f, 600.0f);
    }
    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Button(project_.ui.show_bottom_rack ? "Hide Lab" : "Show Lab", ImVec2(72.0f, 24.0f))) {
        project_.ui.show_bottom_rack = !project_.ui.show_bottom_rack;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // Compute vertical split between Stem Track List and Resizable Bottom Lab Rack
    const float total_h = ImGui::GetContentRegionAvail().y;
    float rack_h = 0.0f;
    if (project_.ui.show_bottom_rack) {
        project_.ui.bottom_rack_height = std::clamp(project_.ui.bottom_rack_height, 160.0f, std::max(180.0f, total_h - 140.0f));
        rack_h = project_.ui.bottom_rack_height;
    }
    const float tracks_h = std::max(120.0f, total_h - (project_.ui.show_bottom_rack ? (rack_h + 7.0f) : 0.0f));

    // 2. Stem Tracks Timeline & Mixer Strip
    ImGui::BeginChild("##StemTracksArea", ImVec2(0.0f, tracks_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    const float header_w   = 320.0f;
    const float avail_w    = ImGui::GetContentRegionAvail().x;
    const float wave_w     = std::max(160.0f, avail_w - header_w - 6.0f);
    const float min_fit_px = std::clamp(wave_w / static_cast<float>(dur), 18.0f, 200.0f);
    if (need_zoom_to_fit_) {
        project_.ui.timeline_px_per_sec = std::max(min_fit_px, 60.0f);
        if (dur * project_.ui.timeline_px_per_sec <= wave_w * 1.15f) project_.ui.timeline_px_per_sec = min_fit_px;
        timeline_scroll_s_ = 0.0f;
        need_zoom_to_fit_  = false;
    }

    const float px_per_s   = std::clamp(project_.ui.timeline_px_per_sec, 18.0f, 600.0f);
    const double play_s    = audio_.position_seconds();
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (px < wave_w * 0.05f || px > wave_w * 0.92f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (wave_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing()) {
        const float px = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (px > wave_w * 0.80f || px < wave_w * 0.04f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (wave_w * 0.16f) / px_per_s));
        }
    }

    const float max_scroll = std::max(0.0f, static_cast<float>(dur) - (wave_w / px_per_s) * 0.98f);
    timeline_scroll_s_     = std::clamp(timeline_scroll_s_, 0.0f, max_scroll);
    const double view_t0   = timeline_scroll_s_;
    const double view_t1   = view_t0 + wave_w / px_per_s;

    const ImVec2 area_p0   = ImGui::GetCursorScreenPos();
    const float ruler_h    = 28.0f;
    const ImVec2 r_min(area_p0.x + header_w, area_p0.y);
    const ImVec2 r_max(r_min.x + wave_w, r_min.y + ruler_h);
    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(area_p0, ImVec2(r_min.x, r_max.y), detail::to_u32(th.bg_ruler));
    dl->AddText(ImVec2(area_p0.x + 10.0f, area_p0.y + 6.0f), detail::to_u32(th.text_secondary), "STEM MIXER (M/S  Gain  Pan  EQ)");
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler));
    dl->PushClipRect(r_min, r_max, true);

    const auto& bg = sess.active_beat_grid();
    for (size_t bi = 0; bi < bg.downbeats_sec.size(); ++bi) {
        const double bt = bg.downbeats_sec[bi];
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.85f), 1.0f);
        char bl[24];
        std::snprintf(bl, sizeof(bl), "%zu", bi + 1);
        dl->AddText(ImVec2(x + 4.0f, r_min.y + 6.0f), detail::to_u32(th.text_secondary), bl);
    }

    // Loop bar highlight + Loop Start / End draggable handles
    const float lx0 = time_to_x(project_.ui.loop_start_sec);
    const float lx1 = time_to_x(project_.ui.loop_end_sec);
    if (project_.ui.loop_enabled) {
        dl->AddRectFilled(ImVec2(lx0, r_min.y), ImVec2(lx1, r_max.y), detail::to_u32(th.accent, 0.28f));
    }
    dl->AddTriangleFilled(ImVec2(lx0, r_min.y), ImVec2(lx0 + 8.0f, r_min.y), ImVec2(lx0, r_min.y + 10.0f),
                          detail::to_u32(project_.ui.loop_enabled ? th.accent : th.text_disabled));
    dl->AddTriangleFilled(ImVec2(lx1, r_min.y), ImVec2(lx1 - 8.0f, r_min.y), ImVec2(lx1, r_min.y + 10.0f),
                          detail::to_u32(project_.ui.loop_enabled ? th.accent : th.text_disabled));

    const float px_play = time_to_x(play_s);
    dl->AddTriangleFilled(ImVec2(px_play - 5.0f, r_max.y - 8.0f), ImVec2(px_play + 5.0f, r_max.y - 8.0f),
                          ImVec2(px_play, r_max.y), detail::to_u32(th.playhead));
    dl->PopClipRect();

    // Ruler interaction (seek + drag loop markers)
    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##studio_ruler_hit", ImVec2(wave_w, ruler_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    if (ImGui::IsItemHovered()) {
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (std::abs(mp.x - lx0) <= 9.0f) loop_drag_target_ = LoopDragTarget::LoopStart;
            else if (std::abs(mp.x - lx1) <= 9.0f) loop_drag_target_ = LoopDragTarget::LoopEnd;
            else audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            loop_ctx_time_s_ = std::clamp(x_to_time(mp.x), 0.0, dur);
            ImGui::OpenPopup("##LoopRulerCtx");
        }
    }
    if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const double t = std::clamp(x_to_time(mp.x), 0.0, dur);
        if (loop_drag_target_ == LoopDragTarget::LoopStart) {
            project_.ui.loop_start_sec = std::clamp(t, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.1));
        } else {
            project_.ui.loop_end_sec = std::clamp(t, std::min(dur, project_.ui.loop_start_sec + 0.1), dur);
        }
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    } else if (loop_drag_target_ != LoopDragTarget::None) {
        loop_drag_target_ = LoopDragTarget::None;
    }

    if (ImGui::BeginPopup("##LoopRulerCtx")) {
        if (ImGui::MenuItem("Set Loop Start Here")) {
            project_.ui.loop_start_sec = std::clamp(loop_ctx_time_s_, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.1));
            project_.ui.loop_enabled   = true;
            audio_.set_loop(true, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        }
        if (ImGui::MenuItem("Set Loop End Here")) {
            project_.ui.loop_end_sec = std::clamp(loop_ctx_time_s_, std::min(dur, project_.ui.loop_start_sec + 0.1), dur);
            project_.ui.loop_enabled = true;
            audio_.set_loop(true, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
        }
        ImGui::EndPopup();
    }

    // Section Banner + Timeline Chord Lane directly below bar ruler!
    float lanes_h = 0.0f;
    const int transpose_i = static_cast<int>(std::lround(sess.master.transpose_semitones));
    if (sess.harmony.analyzed && (!sess.harmony.sections.empty() || !sess.harmony.chords.empty())) {
        const float sec_h = sess.harmony.sections.empty() ? 0.0f : 20.0f;
        const float ch_h  = sess.harmony.chords.empty() ? 0.0f : 22.0f;
        lanes_h = sec_h + ch_h;

        const ImVec2 l0(r_min.x, r_max.y);
        const ImVec2 l1(r_max.x, r_max.y + lanes_h);

        // Left labels for Section & Chord lanes
        dl->AddRectFilled(ImVec2(area_p0.x, r_max.y), ImVec2(r_min.x, l1.y), detail::to_u32(th.bg_panel));
        if (sec_h > 0.0f) {
            dl->AddText(ImVec2(area_p0.x + 10.0f, r_max.y + 3.0f), detail::to_u32(th.text_disabled), "SECTIONS (dbl-click = loop)");
        }
        if (ch_h > 0.0f) {
            dl->AddText(ImVec2(area_p0.x + 10.0f, r_max.y + sec_h + 3.0f), detail::to_u32(th.accent),
                        ("CHORDS  (" + sess.harmony.key.label(transpose_i) + ")").c_str());
        }

        dl->AddRectFilled(l0, l1, detail::to_u32(th.bg_canvas));
        dl->PushClipRect(l0, l1, true);

        // Draw Song Sections
        static const ImVec4 kSecCols[6] = {
            detail::rgb(86, 148, 224), detail::rgb(78, 186, 142), detail::rgb(232, 134, 72),
            detail::rgb(176, 118, 232), detail::rgb(224, 178, 66), detail::rgb(122, 136, 158)
        };
        if (sec_h > 0.0f) {
            for (const auto& sec : sess.harmony.sections) {
                const float x0 = std::max(l0.x, time_to_x(sec.start_sec));
                const float x1 = std::min(l1.x, time_to_x(sec.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const ImVec4 c = kSecCols[static_cast<size_t>(std::abs(sec.color_idx) % 6)];
                dl->AddRectFilled(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f), detail::to_u32(c, 0.32f), 3.0f);
                dl->AddRect(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f), detail::to_u32(c, 0.78f), 3.0f);
                if (x1 - x0 > 32.0f) {
                    dl->AddText(ImVec2(x0 + 6.0f, l0.y + 3.0f), detail::to_u32(th.text_primary), sec.label.c_str());
                }
            }
        }

        // Draw Beat-Synced Chords
        if (ch_h > 0.0f) {
            const float cy0 = l0.y + sec_h;
            const float cy1 = cy0 + ch_h;
            for (const auto& ch : sess.harmony.chords) {
                const float x0 = std::max(l0.x, time_to_x(ch.start_sec));
                const float x1 = std::min(l1.x, time_to_x(ch.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const bool cur = (play_s >= ch.start_sec && play_s < ch.end_sec);
                const ImVec4 bgc = cur ? th.accent : (ch.root_pc < 0 ? th.bg_panel : th.bg_header);
                dl->AddRectFilled(ImVec2(x0 + 1.0f, cy0 + 1.0f), ImVec2(x1 - 1.0f, cy1 - 1.0f),
                                  detail::to_u32(bgc, cur ? 0.85f : 0.90f), 3.0f);
                dl->AddRect(ImVec2(x0 + 1.0f, cy0 + 1.0f), ImVec2(x1 - 1.0f, cy1 - 1.0f),
                            detail::to_u32(cur ? th.warning_gold : th.border, 0.85f), 3.0f);
                if (x1 - x0 > 20.0f) {
                    const std::string lbl = ch.label(transpose_i);
                    dl->AddText(ImVec2(x0 + 5.0f, cy0 + 3.0f),
                                detail::to_u32(cur ? detail::contrast_ink(th.accent) : th.text_primary), lbl.c_str());
                }
            }
        }
        dl->AddLine(ImVec2(px_play, l0.y), ImVec2(px_play, l1.y), detail::to_u32(th.playhead), 1.6f);
        dl->PopClipRect();

        // Click / double-click interaction on Section & Chord lanes
        static int s_edit_chord_idx = -1;
        ImGui::SetCursorScreenPos(l0);
        ImGui::InvisibleButton("##harmony_lanes_hit", ImVec2(wave_w, lanes_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        if (ImGui::IsItemHovered()) {
            const double ct = std::clamp(x_to_time(mp.x), 0.0, dur);
            const bool in_sec = (sec_h > 0.0f && mp.y < l0.y + sec_h);
            if (in_sec) {
                for (const auto& sec : sess.harmony.sections) {
                    if (ct >= sec.start_sec && ct < sec.end_sec) {
                        ImGui::SetTooltip("%s (click to jump, double-click to loop)", sec.label.c_str());
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            project_.ui.loop_start_sec = sec.start_sec;
                            project_.ui.loop_end_sec   = sec.end_sec;
                            project_.ui.loop_enabled   = true;
                            audio_.set_loop(true, sec.start_sec, sec.end_sec);
                            audio_.seek_seconds(sec.start_sec);
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                            audio_.seek_seconds(sec.start_sec);
                        }
                        break;
                    }
                }
            } else {
                for (size_t ci = 0; ci < sess.harmony.chords.size(); ++ci) {
                    const auto& ch = sess.harmony.chords[ci];
                    if (ct >= ch.start_sec && ct < ch.end_sec) {
                        ImGui::SetTooltip("Chord: %s (click to seek, right-click to edit)", ch.label(transpose_i).c_str());
                        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                            audio_.seek_seconds(ch.start_sec);
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                            s_edit_chord_idx = static_cast<int>(ci);
                            ImGui::OpenPopup("##ChordEditPop");
                        }
                        break;
                    }
                }
            }
        }
        if (ImGui::BeginPopup("##ChordEditPop")) {
            if (s_edit_chord_idx >= 0 && s_edit_chord_idx < static_cast<int>(sess.harmony.chords.size())) {
                auto& ch = sess.harmony.chords[static_cast<size_t>(s_edit_chord_idx)];
                ImGui::TextColored(th.accent, "Edit Chord (%s)", ch.label(0).c_str());
                ImGui::Separator();
                static const char* kRoots[13] = {"N","C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
                int r_idx = ch.root_pc + 1;
                if (ImGui::Combo("Root", &r_idx, kRoots, 13)) {
                    const auto before = sess.harmony;
                    ch.root_pc = r_idx - 1; ch.bass_pc = ch.root_pc; ch.user_edited = true;
                    history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Root", before, sess.harmony));
                }
                static const char* kQuals[10] = {"", "m", "7", "maj7", "m7", "sus4", "sus2", "dim", "aug", "5"};
                if (ImGui::BeginCombo("Quality", ch.quality.empty() ? "Major" : ch.quality.c_str())) {
                    for (const char* q : kQuals) {
                        if (ImGui::Selectable(q[0] ? q : "Major", ch.quality == q)) {
                            const auto before = sess.harmony;
                            ch.quality = q; ch.user_edited = true;
                            history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Quality", before, sess.harmony));
                        }
                    }
                    ImGui::EndCombo();
                }
            }
            ImGui::EndPopup();
        }
    }

    // Scrollable stem rows
    ImGui::SetCursorScreenPos(ImVec2(area_p0.x, r_max.y + lanes_h + 2.0f));
    const float rows_h = std::max(60.0f, tracks_h - ruler_h - lanes_h - 32.0f);
    ImGui::BeginChild("##StemRowsScroll", ImVec2(0.0f, rows_h), ImGuiChildFlags_None);

    const auto& active_stems = sess.active_stems();
    constexpr float kRowH    = 52.0f;

    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx  = static_cast<size_t>(s);
        const auto   sk   = static_cast<StemKind>(s);
        const bool empty  = active_stems[idx].empty() || sess.stem_rms_db[idx] < -58.0f;
        if (empty && !project_.ui.show_silent_stems) continue;

        const bool selected = (project_.ui.selected_stem == sk);
        auto& mx            = sess.track_mixer[idx];
        const ImVec4 scol   = stem_color_vec4(sk, 1.0f);

        ImGui::PushID(s);
        const ImVec2 row_p0 = ImGui::GetCursorScreenPos();
        const ImVec2 row_p1(row_p0.x + avail_w - 4.0f, row_p0.y + kRowH);
        ImDrawList* rdl     = ImGui::GetWindowDrawList();

        // Row header card
        const ImVec2 hdr_max(row_p0.x + header_w - 4.0f, row_p1.y - 2.0f);
        rdl->AddRectFilled(row_p0, hdr_max, detail::to_u32(selected ? th.bg_header_sel : th.bg_header), 4.0f);
        rdl->AddRectFilled(row_p0, ImVec2(row_p0.x + 4.5f, hdr_max.y), detail::to_u32(scol), 2.0f);
        if (selected) rdl->AddRect(row_p0, hdr_max, detail::to_u32(scol, 0.90f), 4.0f, 1.6f);

        // Top line inside header: Stem name (clickable to select) + live 8-LED meter
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 10.0f, row_p0.y + 4.0f));
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::with_alpha(scol, 0.18f));
        if (ImGui::Button(kStemRouting[idx].display_name, ImVec2(142.0f, 20.0f))) {
            select_stem(sk);
        }
        ImGui::PopStyleColor(2);

        // 8-LED segmented live meter (reflects real-time playback peak when playing, or stem RMS when paused)
        const float live_lvl = audio_.is_playing()
                                   ? std::clamp(audio_.stem_meter_level(s) * 1.4f, 0.0f, 1.0f)
                                   : std::clamp((sess.stem_rms_db[idx] + 54.0f) / 48.0f, 0.0f, 1.0f);
        const float led_x0 = row_p0.x + 162.0f;
        const float led_y0 = row_p0.y + 8.0f;
        for (int b = 0; b < 8; ++b) {
            const float thr = static_cast<float>(b + 1) / 8.5f;
            const bool lit  = !mx.mute && (live_lvl >= thr);
            const ImVec4 c  = (b >= 6) ? th.danger : (b >= 4 ? th.warning_gold : th.cta_green);
            rdl->AddRectFilled(ImVec2(led_x0 + b * 10.0f, led_y0), ImVec2(led_x0 + b * 10.0f + 7.5f, led_y0 + 10.0f),
                               detail::to_u32(lit ? c : th.bg_canvas, lit ? 0.95f : 0.70f), 1.5f);
        }

        // Bottom line inside header: M, S, Gain fader, Pan drag, EQ popover
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 10.0f, row_p0.y + 26.0f));
        ImGui::PushStyleColor(ImGuiCol_Button, mx.mute ? th.danger : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.mute ? detail::contrast_ink(th.danger) : th.text_primary);
        if (ImGui::Button("M", ImVec2(22.0f, 20.0f))) { mx.mute = !mx.mute; audio_.sync_track_mixers(sess.track_mixer); }
        ImGui::PopStyleColor(2);

        ImGui::SameLine(0.0f, 2.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, mx.solo ? th.warning_gold : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.solo ? detail::contrast_ink(th.warning_gold) : th.text_primary);
        if (ImGui::Button("S", ImVec2(22.0f, 20.0f))) { mx.solo = !mx.solo; audio_.sync_track_mixers(sess.track_mixer); }
        ImGui::PopStyleColor(2);

        ImGui::SameLine(0.0f, 5.0f);
        char g_lbl[16];
        std::snprintf(g_lbl, sizeof(g_lbl), "%.0f%%", mx.gain * 100.0f);
        if (daw_widgets::daw_fader("##g", &mx.gain, 0.0f, 2.0f, 1.0f, ImVec2(88.0f, 20.0f), scol, g_lbl, mx.mute)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            mx.gain = 1.0f; audio_.sync_track_mixers(sess.track_mixer);
        }

        ImGui::SameLine(0.0f, 4.0f);
        char pan_fmt[16];
        if (std::abs(mx.pan) < 0.03f) std::snprintf(pan_fmt, sizeof(pan_fmt), "C");
        else if (mx.pan < 0.0f) std::snprintf(pan_fmt, sizeof(pan_fmt), "L%.0f", -mx.pan * 100.0f);
        else std::snprintf(pan_fmt, sizeof(pan_fmt), "R%.0f", mx.pan * 100.0f);
        ImGui::SetNextItemWidth(42.0f);
        if (ImGui::DragFloat("##pan", &mx.pan, 0.02f, -1.0f, 1.0f, pan_fmt)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            mx.pan = 0.0f; audio_.sync_track_mixers(sess.track_mixer);
        }

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, mx.eq.enabled ? th.accent_secondary : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.eq.enabled ? detail::contrast_ink(th.accent_secondary) : th.text_primary);
        if (ImGui::Button("EQ", ImVec2(28.0f, 20.0f))) ImGui::OpenPopup("##EqPop");
        ImGui::PopStyleColor(2);
        if (ImGui::BeginPopup("##EqPop")) {
            ImGui::TextColored(scol, "%s — 3-Band EQ", kStemRouting[idx].display_name);
            bool chg = ImGui::Checkbox("Enable EQ", &mx.eq.enabled);
            chg |= ImGui::SliderFloat("Low  (120 Hz)", &mx.eq.low_db, -12.0f, 12.0f, "%+.1f dB");
            chg |= ImGui::SliderFloat("Mid  (1.2 kHz)", &mx.eq.mid_db, -12.0f, 12.0f, "%+.1f dB");
            chg |= ImGui::SliderFloat("High (6.5 kHz)", &mx.eq.high_db, -12.0f, 12.0f, "%+.1f dB");
            if (ImGui::SmallButton("Flat")) { mx.eq.low_db = mx.eq.mid_db = mx.eq.high_db = 0.0f; chg = true; }
            if (chg) audio_.sync_track_mixers(sess.track_mixer);
            ImGui::EndPopup();
        }

        // Waveform lane canvas
        const ImVec2 w0(row_p0.x + header_w, row_p0.y);
        const ImVec2 w1(w0.x + wave_w, row_p1.y - 2.0f);
        rdl->AddRectFilled(w0, w1, detail::to_u32(selected ? detail::lift(th.bg_canvas, 0.025f) : th.bg_canvas), 3.0f);
        rdl->PushClipRect(w0, w1, true);

        for (double bt : bg.downbeats_sec) {
            if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
            const float bx = time_to_x(bt);
            rdl->AddLine(ImVec2(bx, w0.y), ImVec2(bx, w1.y), detail::to_u32(th.grid_bar, 0.45f), 1.0f);
        }

        draw_waveform_envelope(rdl, waveforms_[idx], w0, w1, view_t0, px_per_s,
                               detail::to_u32(scol, mx.mute ? 0.28f : 0.90f));

        // Draw Duck/Fade regions
        auto draw_ducks = sess.stem_duck_regions[idx];
        if (sess.tempo_warp.enabled && !sess.warp_map.empty()) {
            draw_ducks = warp_duck_regions(draw_ducks, sess.warp_map, true);
        }
        for (const auto& dr : draw_ducks) {
            const float dx0 = std::max(w0.x, time_to_x(dr.start_sec));
            const float dx1 = std::min(w1.x, time_to_x(dr.end_sec));
            if (dx1 <= dx0) continue;
            const ImVec4 dcol = (dr.gain_db <= -90.0f) ? th.danger : th.warning_gold;
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, 0.30f));
            draw_diagonal_hatch(rdl, ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, 0.55f), 10.0f);
            rdl->AddRect(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, 0.85f));
        }

        // Active live Duck paint preview
        if (duck_dragging_ && duck_drag_stem_ == s) {
            const float dx0 = time_to_x(std::min(duck_drag_t0_, duck_drag_t1_));
            const float dx1 = time_to_x(std::max(duck_drag_t0_, duck_drag_t1_));
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(th.danger, 0.38f));
        }

        // Playhead line
        rdl->AddLine(ImVec2(px_play, w0.y), ImVec2(px_play, w1.y), detail::to_u32(th.playhead, 0.92f), 1.6f);
        rdl->PopClipRect();

        // Waveform hitbox (zoom at cursor, inverted horizontal scroll, seek, duck paint, right-click clear)
        ImGui::SetCursorScreenPos(w0);
        ImGui::InvisibleButton("##wf_hit", ImVec2(wave_w, kRowH - 2.0f),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        if (ImGui::IsItemHovered()) {
            if (std::abs(io.MouseWheel) > 0.0f && !io.KeyShift) {
                const double anchor_t = x_to_time(mp.x);
                const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
                project_.ui.timeline_px_per_sec = new_px;
                const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
                timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
            }
            if (std::abs(io.MouseWheelH) > 0.0f) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                select_stem(sk);
                const double ct = std::clamp(x_to_time(mp.x), 0.0, dur);
                if (timeline_tool_ == TimelineTool::Duck) {
                    duck_dragging_  = true;
                    duck_drag_stem_ = s;
                    duck_drag_t0_   = ct;
                    duck_drag_t1_   = ct;
                } else {
                    audio_.seek_seconds(ct);
                }
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !sess.stem_duck_regions[idx].empty()) {
                const auto before = sess.stem_duck_regions[idx];
                const double ct   = std::clamp(x_to_time(mp.x), 0.0, dur);
                const double src_t = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(ct) : ct;
                auto& vec = sess.stem_duck_regions[idx];
                vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const DuckRegion& r) {
                    return src_t >= r.start_sec - 0.05 && src_t <= r.end_sec + 0.05;
                }), vec.end());
                if (vec.size() != before.size()) {
                    history_.record_applied(std::make_unique<DuckRegionsCommand>(sk, "Remove Duck Region", before, vec));
                    apply_undo_redo_sync();
                }
            }
        }
        if (duck_dragging_ && duck_drag_stem_ == s) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                duck_drag_t1_ = std::clamp(x_to_time(mp.x), 0.0, dur);
            } else {
                const double a = std::min(duck_drag_t0_, duck_drag_t1_);
                const double b = std::max(duck_drag_t0_, duck_drag_t1_);
                if (b - a >= 0.04) {
                    const double sa = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(a) : a;
                    const double sb = (sess.tempo_warp.enabled && !sess.warp_map.empty()) ? sess.warp_map.out_to_in(b) : b;
                    const auto before = sess.stem_duck_regions[idx];
                    sess.stem_duck_regions[idx].push_back({sa, sb, duck_paint_gain_db_, duck_paint_fade_ms_});
                    normalize_duck_regions(sess.stem_duck_regions[idx], sess.duration_sec);
                    history_.record_applied(std::make_unique<DuckRegionsCommand>(
                        sk, "Paint Duck Region", before, sess.stem_duck_regions[idx]));
                    apply_undo_redo_sync();
                }
                duck_dragging_  = false;
                duck_drag_stem_ = -1;
            }
        }

        ImGui::SetCursorScreenPos(ImVec2(row_p0.x, row_p1.y));
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
        ImGui::PopID();
    }

    ImGui::EndChild();

    // Horizontal timeline scrollbar
    if (max_scroll > 0.01f) {
        ImGui::SetCursorPosX(header_w);
        ImGui::SetNextItemWidth(wave_w);
        ImGui::SliderFloat("##tl_scroll", &timeline_scroll_s_, 0.0f, max_scroll, "");
    }
    ImGui::EndChild();

    // 3. Resizable Splitter + 4-Tab Bottom Studio Lab Rack
    if (project_.ui.show_bottom_rack) {
        ImGui::InvisibleButton("##RackSplitter", ImVec2(-1.0f, 6.0f));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        if (ImGui::IsItemActive()) {
            project_.ui.bottom_rack_height = std::clamp(
                project_.ui.bottom_rack_height - ImGui::GetIO().MouseDelta.y, 160.0f, std::max(180.0f, total_h - 140.0f));
        }
        const ImVec2 sp0 = ImGui::GetItemRectMin();
        const ImVec2 sp1 = ImGui::GetItemRectMax();
        ImGui::GetWindowDrawList()->AddLine(ImVec2(sp0.x, 0.5f * (sp0.y + sp1.y)),
                                            ImVec2(sp1.x, 0.5f * (sp0.y + sp1.y)),
                                            detail::to_u32(ImGui::IsItemHovered() ? th.accent : th.border), 2.0f);
        render_bottom_studio_rack(rack_h);
    }
}

void WorkstationUI::render_bottom_studio_rack(float height) {
    const auto& th = current_daw_theme();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_panel);
    ImGui::BeginChild("##BottomStudioRack", ImVec2(0.0f, height), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    // Tab strip
    auto tab_btn = [&](const char* lbl, StudioBottomTab tab) {
        const bool sel = (project_.ui.bottom_tab == tab);
        ImGui::PushStyleColor(ImGuiCol_Button, sel ? th.accent : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, sel ? detail::contrast_ink(th.accent) : th.text_primary);
        if (ImGui::Button(lbl, ImVec2(0.0f, 24.0f))) set_bottom_tab(tab);
        ImGui::PopStyleColor(2);
    };

    tab_btn("Pitch Editor", StudioBottomTab::PitchEditor);
    ImGui::SameLine(0.0f, 4.0f);
    tab_btn("Chords & Scale", StudioBottomTab::ChordsScale);
    ImGui::SameLine(0.0f, 4.0f);
    tab_btn("Spectrogram", StudioBottomTab::Spectrogram);
    ImGui::SameLine(0.0f, 4.0f);
    tab_btn("Export", StudioBottomTab::Export);

    ImGui::SameLine(0.0f, 16.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(stem_color_vec4(project_.ui.selected_stem), "Active Stem: %s",
                       stem_spec(project_.ui.selected_stem).display_name);

    ImGui::Separator();
    const float body_h = std::max(80.0f, ImGui::GetContentRegionAvail().y);

    switch (project_.ui.bottom_tab) {
        case StudioBottomTab::PitchEditor: render_tab_pitch_editor(body_h); break;
        case StudioBottomTab::ChordsScale: render_tab_chords_scale(body_h); break;
        case StudioBottomTab::Spectrogram: render_tab_spectrogram(body_h); break;
        case StudioBottomTab::Export:      render_tab_export(body_h); break;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void WorkstationUI::render_tab_pitch_editor(float height) {
    auto& sess      = project_.session;
    const auto& th  = current_daw_theme();
    const auto sk   = project_.ui.selected_stem;
    const size_t si = static_cast<size_t>(sk);
    auto& pt        = sess.pitch_tracks[si];
    const double dur = std::max(0.5, sess.active_duration_sec());
    const int tr    = static_cast<int>(std::lround(sess.master.transpose_semitones));

    auto apply_pitch_change = [&]() {
        sess.rerender_pitch_stem(sk);
        audio_.update_pitch_edited_stems(sess.pitch_edited_stems);
        rebuild_waveform_envelopes();
    };

    // Lazy auto-analyze monophonic stems the first time user opens Pitch Editor on them
    if (!pt.analyzed && !sess.active_stems()[si].empty() && sess.stem_rms_db[si] > -55.0f && stem_spec(sk).is_monophonic_hint) {
        sess.analyze_pitch_for_stem(sk);
    }

    // 1. Compact Melodyne + Auto-Tune Control Bar
    bool at_changed = false;
    if (ImGui::Button(pt.analyzed ? "Re-Scan F0" : "Analyze Pitch", ImVec2(88.0f, 22.0f))) {
        sess.analyze_pitch_for_stem(sk);
        pitch_last_fitted_stem_ = -1;
        selected_blob_id_       = -1;
        status_msg_ = std::string("Tracked ") + std::to_string(pt.blobs.size()) + " pitch blobs on " + stem_spec(sk).display_name;
    }

    ImGui::SameLine(0.0f, 8.0f);
    auto& at = pt.autotune;
    if (ImGui::Checkbox("Auto-Tune", &at.enabled)) at_changed = true;

    if (at.enabled) {
        ImGui::SameLine(0.0f, 5.0f);
        static const char* kLockModes[4] = {"Key", "Chord", "Chrom", "Custom"};
        int lm = static_cast<int>(at.scale_lock_mode);
        ImGui::SetNextItemWidth(68.0f);
        if (ImGui::Combo("##at_lock", &lm, kLockModes, 4)) {
            at.scale_lock_mode = static_cast<ScaleLockMode>(lm);
            at_changed = true;
        }
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::SetNextItemWidth(76.0f);
        if (ImGui::SliderFloat("##at_spd", &at.retune_speed_ms, 0.0f, 150.0f, "%.0fms")) at_changed = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Retune Speed (0ms = hard T-Pain snap, 35-70ms = natural vocal polish)");
        ImGui::SameLine(0.0f, 4.0f);
        float amt_pct = at.amount * 100.0f;
        ImGui::SetNextItemWidth(74.0f);
        if (ImGui::SliderFloat("##at_amt", &amt_pct, 0.0f, 100.0f, "Amt %.0f%%")) {
            at.amount = std::clamp(amt_pct * 0.01f, 0.0f, 1.0f);
            at_changed = true;
        }
        ImGui::SameLine(0.0f, 4.0f);
        float vib_pct = at.vibrato_preserve * 100.0f;
        ImGui::SetNextItemWidth(74.0f);
        if (ImGui::SliderFloat("##at_vib", &vib_pct, 0.0f, 100.0f, "Vib %.0f%%")) {
            at.vibrato_preserve = std::clamp(vib_pct * 0.01f, 0.0f, 1.0f);
            at_changed = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Vibrato Preservation (keeps natural vocal vibrato around locked pitch)");
    }

    ImGui::SameLine(0.0f, 8.0f);
    if (ImGui::Checkbox("Formant", &at.preserve_formants)) at_changed = true;
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::SetNextItemWidth(68.0f);
    if (ImGui::DragFloat("##at_fsh", &at.formant_shift_semi, 0.05f, -4.0f, 4.0f, "Fmt%+.1f")) at_changed = true;
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { at.formant_shift_semi = 0.0f; at_changed = true; }

    ImGui::SameLine(0.0f, 6.0f);
    ImGui::SetNextItemWidth(66.0f);
    if (ImGui::DragFloat("##stem_sh", &at.whole_stem_shift_semi, 0.1f, -12.0f, 12.0f, "%+.1fst")) at_changed = true;
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { at.whole_stem_shift_semi = 0.0f; at_changed = true; }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Whole-stem pitch shift (works on polyphonic stems too!)");

    // Harmony Generator Popover (+3rd, -3rd, +5th diatonic backing vocals!)
    ImGui::SameLine(0.0f, 6.0f);
    bool any_harm = false;
    for (const auto& h : pt.harmonies) if (h.enabled) any_harm = true;
    ImGui::PushStyleColor(ImGuiCol_Button, any_harm ? th.accent_secondary : th.bg_button);
    ImGui::PushStyleColor(ImGuiCol_Text, any_harm ? detail::contrast_ink(th.accent_secondary) : th.text_primary);
    if (ImGui::Button("Harmonies", ImVec2(76.0f, 22.0f))) ImGui::OpenPopup("##HarmoniesPop");
    ImGui::PopStyleColor(2);
    if (ImGui::BeginPopup("##HarmoniesPop")) {
        ImGui::TextColored(th.accent, "Instant Diatonic Backing Harmonies (%s)",
                           sess.harmony.analyzed ? sess.harmony.key.label(tr).c_str() : "Chromatic");
        ImGui::Separator();
        if (pt.harmonies.empty()) {
            pt.harmonies = {{false, +2, 0.55f, 0.40f, 0.40f}, {false, -2, 0.50f, -0.40f, -0.60f}, {false, +4, 0.45f, 0.0f, 0.50f}};
        }
        static const char* kHNames[3] = {"+3rd Above (Diatonic)", "-3rd Below (Diatonic)", "+5th Above (Diatonic)"};
        for (size_t hi = 0; hi < pt.harmonies.size() && hi < 3; ++hi) {
            ImGui::PushID(static_cast<int>(hi));
            if (ImGui::Checkbox(kHNames[hi], &pt.harmonies[hi].enabled)) at_changed = true;
            if (pt.harmonies[hi].enabled) {
                ImGui::SameLine();
                float hg_pct = pt.harmonies[hi].gain * 100.0f;
                ImGui::SetNextItemWidth(74.0f);
                if (ImGui::SliderFloat("Lvl", &hg_pct, 0.0f, 120.0f, "%.0f%%")) {
                    pt.harmonies[hi].gain = std::clamp(hg_pct * 0.01f, 0.0f, 1.2f);
                    at_changed = true;
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(65.0f);
                if (ImGui::SliderFloat("Pan", &pt.harmonies[hi].pan, -1.0f, 1.0f, "%+.1f")) at_changed = true;
            }
            ImGui::PopID();
        }
        ImGui::EndPopup();
    }

    // Melodyne Tools: Select vs Split Blade, Snap All to Scale, Reset
    ImGui::SameLine(0.0f, 8.0f);
    if (ImGui::RadioButton("Move", pitch_tool_ == PitchEditorTool::Select)) pitch_tool_ = PitchEditorTool::Select;
    ImGui::SameLine(0.0f, 4.0f);
    if (ImGui::RadioButton("Split", pitch_tool_ == PitchEditorTool::Split)) pitch_tool_ = PitchEditorTool::Split;

    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::SmallButton("Snap All")) {
        const auto before = pt;
        const uint16_t mask = sess.harmony.analyzed ? scale_mode_pitch_mask(sess.harmony.key.tonic_pc, sess.harmony.key.mode) : 0x0FFFu;
        for (auto& b : pt.blobs) {
            b.target_semi      = snap_midi_to_scale_mask(b.detected_semi, mask);
            b.pitch_center_pct = 85.0f;
            b.user_edited      = true;
        }
        history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Snap All Pitch Blobs", before, pt));
        at_changed = true;
    }
    ImGui::SameLine(0.0f, 4.0f);
    if (ImGui::SmallButton("Reset")) {
        const auto before = pt;
        for (auto& b : pt.blobs) {
            b.target_semi = b.detected_semi; b.pitch_center_pct = 0.0f; b.vibrato_scale = 1.0f;
            b.gain_db = 0.0f; b.formant_semi = 0.0f; b.time_offset_start = b.time_offset_end = 0.0; b.user_edited = false;
        }
        at = AutoTuneConfig{};
        for (auto& h : pt.harmonies) h.enabled = false;
        history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Reset Pitch Edits", before, pt));
        at_changed = true;
    }

    // Selected Blob micro-controls (Center %, Vibrato %, Gain dB, Glue Next)
    PitchBlob* sel_blob = nullptr;
    size_t sel_blob_idx = 0;
    for (size_t bi = 0; bi < pt.blobs.size(); ++bi) {
        if (pt.blobs[bi].id == selected_blob_id_) { sel_blob = &pt.blobs[bi]; sel_blob_idx = bi; break; }
    }
    if (sel_blob) {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::TextColored(th.warning_gold, "%s", midi_pitch_display_name(static_cast<int>(std::lround(sel_blob->target_semi))).c_str());
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::SetNextItemWidth(64.0f);
        if (ImGui::SliderFloat("##b_ctr", &sel_blob->pitch_center_pct, 0.0f, 100.0f, "C%.0f%%")) {
            sel_blob->user_edited = true; at_changed = true;
        }
        ImGui::SameLine(0.0f, 3.0f);
        ImGui::SetNextItemWidth(62.0f);
        if (ImGui::SliderFloat("##b_vib", &sel_blob->vibrato_scale, 0.0f, 2.0f, "V%.1fx")) {
            sel_blob->user_edited = true; at_changed = true;
        }
        if (sel_blob_idx + 1 < pt.blobs.size()) {
            ImGui::SameLine(0.0f, 4.0f);
            if (ImGui::SmallButton("Glue+")) {
                const auto before = pt;
                glue_pitch_blobs(pt, sel_blob->id, pt.blobs[sel_blob_idx + 1].id);
                history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Glue Pitch Blobs", before, pt));
                at_changed = true;
            }
        }
    }

    if (at_changed) apply_pitch_change();

    if (!pt.analyzed) {
        ImGui::Spacing();
        ImGui::TextDisabled("Click 'Analyze Pitch' above to track monophonic pitch blobs for %s (or use Stem Shift above for polyphonic tuning).",
                            stem_spec(sk).display_name);
        return;
    }

    // Auto-center pitch grid vertically on this stem's median pitch on first display
    if (pitch_last_fitted_stem_ != static_cast<int>(si)) {
        if (!pt.blobs.empty()) {
            std::vector<float> mids;
            mids.reserve(pt.blobs.size());
            for (const auto& b : pt.blobs) mids.push_back(b.detected_semi);
            std::sort(mids.begin(), mids.end());
            pitch_view_center_midi_ = mids[mids.size() / 2];
        } else {
            pitch_view_center_midi_ = (sk == StemKind::Bass) ? 43.0f : 62.0f;
        }
        pitch_last_fitted_stem_ = static_cast<int>(si);
    }

    // 2. Interactive Melodyne Pitch-Blob Canvas
    const float key_w    = 46.0f;
    const float canvas_w = std::max(160.0f, ImGui::GetContentRegionAvail().x - key_w - 6.0f);
    const float canvas_h = std::max(90.0f, height - 38.0f);
    const ImVec2 p0      = ImGui::GetCursorScreenPos();
    const ImVec2 k_max(p0.x + key_w, p0.y + canvas_h);
    const ImVec2 g_min(k_max.x + 2.0f, p0.y);
    const ImVec2 g_max(g_min.x + canvas_w, p0.y + canvas_h);

    const float px_per_s  = std::clamp(project_.ui.timeline_px_per_sec, 18.0f, 600.0f);
    const double view_t0  = timeline_scroll_s_;
    const double view_t1  = view_t0 + canvas_w / px_per_s;
    const float row_h     = std::clamp(pitch_row_height_px_, 9.0f, 28.0f);
    const float half_rows = (canvas_h / row_h) * 0.5f;
    const float top_midi  = pitch_view_center_midi_ + half_rows;
    const float bot_midi  = pitch_view_center_midi_ - half_rows;

    auto time_to_x = [&](double t) -> float { return g_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - g_min.x) / px_per_s; };
    auto midi_to_y = [&](float m) -> float { return g_min.y + (top_midi - m) * row_h; };
    auto y_to_midi = [&](float y) -> float { return top_midi - (y - g_min.y) / row_h; };

    const uint16_t scale_mask = sess.harmony.analyzed
                                    ? scale_mode_pitch_mask(sess.harmony.key.tonic_pc, sess.harmony.key.mode)
                                    : 0x0FFFu;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(p0, g_max, true);
    dl->AddRectFilled(g_min, g_max, detail::to_u32(th.bg_canvas));

    // Horizontal Piano Lanes with Scale Highlighting!
    const int m_lo = std::max(21, static_cast<int>(std::floor(bot_midi)) - 1);
    const int m_hi = std::min(108, static_cast<int>(std::ceil(top_midi)) + 1);
    for (int m = m_lo; m <= m_hi; ++m) {
        const float y0 = midi_to_y(static_cast<float>(m) + 0.5f);
        const float y1 = midi_to_y(static_cast<float>(m) - 0.5f);
        const int pc   = ((m % 12) + 12) % 12;
        const bool is_blk = (pc == 1 || pc == 3 || pc == 6 || pc == 8 || pc == 10);
        const bool in_sc  = (scale_mask & (1u << pc)) != 0;

        // Left piano key
        dl->AddRectFilled(ImVec2(p0.x, y0), ImVec2(k_max.x, y1), detail::to_u32(is_blk ? th.key_black : th.key_white));
        dl->AddLine(ImVec2(p0.x, y1), ImVec2(k_max.x, y1), detail::to_u32(th.border_subtle));
        if ((pc == 0 || row_h >= 13.0f) && y0 >= p0.y - 1.0f && y0 + 12.0f <= g_max.y) {
            dl->AddText(ImVec2(p0.x + 5.0f, y0 + 1.0f), detail::to_u32(is_blk ? th.key_black_text : th.key_white_text),
                        midi_pitch_display_name(m).c_str());
        }

        // Pitch grid row tint (subtly highlights detected scale notes!)
        if (in_sc && sess.harmony.analyzed) {
            dl->AddRectFilled(ImVec2(g_min.x, y0), ImVec2(g_max.x, y1), detail::to_u32(th.accent, th.is_light ? 0.08f : 0.06f));
        } else if (is_blk) {
            dl->AddRectFilled(ImVec2(g_min.x, y0), ImVec2(g_max.x, y1), detail::to_u32(th.bg_canvas_alt, 0.40f));
        }
        dl->AddLine(ImVec2(g_min.x, y1), ImVec2(g_max.x, y1),
                    detail::to_u32(pc == 0 ? th.grid_octave : th.grid_row, pc == 0 ? 0.65f : 0.35f));
    }

    // Vertical Bar Grid lines
    for (double bt : sess.active_beat_grid().downbeats_sec) {
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float bx = time_to_x(bt);
        dl->AddLine(ImVec2(bx, g_min.y), ImVec2(bx, g_max.y), detail::to_u32(th.grid_bar, 0.50f));
    }

    // Evaluate live corrected pitch curve for visual feedback!
    const auto curve   = evaluate_pitch_edit_curve(pt, sess.harmony, 0);
    const ImVec4 scol  = stem_color_vec4(sk, 1.0f);

    // Draw Pitch Blobs
    for (const auto& b : pt.blobs) {
        const double bs = b.start_sec + b.time_offset_start;
        const double be = b.end_sec + b.time_offset_end;
        if (be < view_t0 - 0.2 || bs > view_t1 + 0.2) continue;
        const float x0 = std::max(g_min.x, time_to_x(bs));
        const float x1 = std::min(g_max.x, time_to_x(be));
        if (x1 <= x0 + 2.0f) continue;

        const float cy = midi_to_y(b.target_semi);
        const float bh = std::max(8.0f, row_h * 0.88f);
        const bool sel = (b.id == selected_blob_id_);

        // Faint ghost capsule at original detected pitch when moved
        if (std::abs(b.target_semi - b.detected_semi) > 0.08f) {
            const float gy = midi_to_y(b.detected_semi);
            dl->AddRect(ImVec2(x0, gy - bh * 0.42f), ImVec2(x1, gy + bh * 0.42f),
                        detail::to_u32(th.text_disabled, 0.45f), bh * 0.40f, 1.0f);
        }

        const ImVec4 fill = sel ? th.warning_gold : (b.user_edited ? th.accent : scol);
        dl->AddRectFilled(ImVec2(x0, cy - bh * 0.5f), ImVec2(x1, cy + bh * 0.5f),
                          detail::to_u32(fill, sel ? 0.58f : 0.42f), bh * 0.46f);
        dl->AddRect(ImVec2(x0, cy - bh * 0.5f), ImVec2(x1, cy + bh * 0.5f),
                    detail::to_u32(fill, 0.96f), bh * 0.46f, sel ? 2.0f : 1.3f);

        if (x1 - x0 > 26.0f) {
            dl->AddText(ImVec2(x0 + 6.0f, cy - 7.0f), detail::to_u32(th.text_primary),
                        midi_pitch_display_name(static_cast<int>(std::lround(b.target_semi))).c_str());
        }
    }

    // Draw continuous F0 pitch & vibrato curve (ghost original + bright corrected!)
    for (size_t t = 1; t < pt.frames.size(); ++t) {
        const auto& f0 = pt.frames[t - 1];
        const auto& f1 = pt.frames[t];
        if (!f0.voiced || !f1.voiced) continue;
        if (f1.time_sec < view_t0 - 0.1 || f0.time_sec > view_t1 + 0.1) continue;
        const float x0 = time_to_x(f0.time_sec);
        const float x1 = time_to_x(f1.time_sec);
        if (std::abs(f1.midi_semi - f0.midi_semi) > 3.0f) continue;

        // Ghost original F0 line
        dl->AddLine(ImVec2(x0, midi_to_y(f0.midi_semi)), ImVec2(x1, midi_to_y(f1.midi_semi)),
                    detail::to_u32(th.text_disabled, 0.35f), 1.0f);
        // Active edited/auto-tuned F0 pitch ribbon
        if (t < curve.target_midi.size()) {
            dl->AddLine(ImVec2(x0, midi_to_y(curve.target_midi[t - 1])),
                        ImVec2(x1, midi_to_y(curve.target_midi[t])),
                        detail::to_u32(th.warning_gold, 0.95f), 2.0f);
        }
    }

    // Playhead
    const float px = time_to_x(audio_.position_seconds());
    dl->AddLine(ImVec2(px, g_min.y), ImVec2(px, g_max.y), detail::to_u32(th.playhead), 1.8f);
    dl->PopClipRect();
    dl->AddRect(g_min, g_max, detail::to_u32(th.border));

    // Interactive Mouse Handling on Melodyne Canvas
    ImGui::SetCursorScreenPos(g_min);
    ImGui::InvisibleButton("##melodyne_canvas_hit", ImVec2(canvas_w, canvas_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle | ImGuiButtonFlags_MouseButtonRight);
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;

    if (ImGui::IsItemHovered()) {
        // Middle-mouse drag pans BOTH horizontally and vertically!
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            pitch_view_center_midi_ = std::clamp(pitch_view_center_midi_ + io.MouseDelta.y / row_h, 24.0f, 96.0f);
            const float max_s = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_s);
        }
        if (std::abs(io.MouseWheel) > 0.0f) {
            if (io.KeyCtrl) {
                pitch_row_height_px_ = std::clamp(pitch_row_height_px_ + io.MouseWheel * 1.5f, 9.0f, 28.0f);
            } else {
                pitch_view_center_midi_ = std::clamp(pitch_view_center_midi_ + io.MouseWheel * 1.5f, 24.0f, 96.0f);
            }
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            const float max_s = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_s);
        }

        // Hit-test PitchBlobs
        int hit_id = -1;
        BlobDragMode hit_edge = BlobDragMode::None;
        for (const auto& b : pt.blobs) {
            const float x0 = time_to_x(b.start_sec + b.time_offset_start);
            const float x1 = time_to_x(b.end_sec + b.time_offset_end);
            const float cy = midi_to_y(b.target_semi);
            const float bh = std::max(10.0f, row_h * 0.95f);
            if (mp.x >= x0 - 4.0f && mp.x <= x1 + 4.0f && std::abs(mp.y - cy) <= bh * 0.6f) {
                hit_id = b.id;
                if (pitch_tool_ == PitchEditorTool::Select && (x1 - x0) > 18.0f) {
                    if (std::abs(mp.x - x0) <= 6.0f) hit_edge = BlobDragMode::ResizeLeft;
                    else if (std::abs(mp.x - x1) <= 6.0f) hit_edge = BlobDragMode::ResizeRight;
                    else hit_edge = BlobDragMode::MovePitch;
                } else {
                    hit_edge = BlobDragMode::MovePitch;
                }
                break;
            }
        }

        if (hit_edge == BlobDragMode::ResizeLeft || hit_edge == BlobDragMode::ResizeRight) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        } else if (hit_id >= 0 && pitch_tool_ == PitchEditorTool::Select) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        }

        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hit_id >= 0) {
            // Double-click snaps blob cleanly to nearest scale note with 100% pitch center!
            const auto before = pt;
            for (auto& b : pt.blobs) {
                if (b.id == hit_id) {
                    b.target_semi      = snap_midi_to_scale_mask(b.detected_semi, scale_mask);
                    b.pitch_center_pct = 100.0f;
                    b.user_edited      = true;
                    break;
                }
            }
            history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Snap Pitch Blob", before, pt));
            apply_pitch_change();
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hit_id >= 0 && pitch_tool_ == PitchEditorTool::Split) {
                const auto before = pt;
                const int new_id  = split_pitch_blob(pt, hit_id, x_to_time(mp.x));
                if (new_id >= 0) {
                    selected_blob_id_ = new_id;
                    history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Split Pitch Blob", before, pt));
                    apply_pitch_change();
                }
            } else if (hit_id >= 0) {
                selected_blob_id_       = hit_id;
                blob_drag_mode_         = hit_edge;
                blob_drag_id_           = hit_id;
                blob_drag_start_y_      = mp.y;
                blob_drag_before_track_ = pt;
                for (const auto& b : pt.blobs) {
                    if (b.id == hit_id) {
                        blob_drag_orig_semi_ = b.target_semi;
                        blob_drag_orig_edge_ = (hit_edge == BlobDragMode::ResizeLeft) ? b.time_offset_start : b.time_offset_end;
                        break;
                    }
                }
            } else {
                selected_blob_id_ = -1;
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
            }
        }
    }

    if (blob_drag_mode_ != BlobDragMode::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        for (auto& b : pt.blobs) {
            if (b.id != blob_drag_id_) continue;
            if (blob_drag_mode_ == BlobDragMode::MovePitch) {
                const float raw_m = std::clamp(y_to_midi(mp.y), 24.0f, 104.0f);
                b.target_semi     = io.KeyShift ? raw_m : snap_midi_to_scale_mask(raw_m, io.KeyAlt ? 0x0FFFu : scale_mask);
                b.user_edited     = true;
                ImGui::SetTooltip("Target: %s (%+.2f st)",
                                  midi_pitch_display_name(static_cast<int>(std::lround(b.target_semi))).c_str(),
                                  b.target_semi - b.detected_semi);
            } else if (blob_drag_mode_ == BlobDragMode::ResizeLeft) {
                const double nt = std::clamp(x_to_time(mp.x), b.start_sec - 0.25, b.end_sec + b.time_offset_end - 0.04);
                b.time_offset_start = nt - b.start_sec;
                b.user_edited       = true;
            } else if (blob_drag_mode_ == BlobDragMode::ResizeRight) {
                const double nt = std::clamp(x_to_time(mp.x), b.start_sec + b.time_offset_start + 0.04, b.end_sec + 0.25);
                b.time_offset_end = nt - b.end_sec;
                b.user_edited     = true;
            }
            break;
        }
    } else if (blob_drag_mode_ != BlobDragMode::None) {
        history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Edit Pitch Blob", blob_drag_before_track_, pt));
        apply_pitch_change();
        blob_drag_mode_ = BlobDragMode::None;
        blob_drag_id_   = -1;
    }
}

void WorkstationUI::render_tab_chords_scale(float height) {
    auto& sess     = project_.session;
    const auto& th = current_daw_theme();
    const int tr   = static_cast<int>(std::lround(sess.master.transpose_semitones));

    if (!sess.harmony.analyzed) {
        ImGui::TextDisabled("Harmonic analysis not run yet.");
        if (ImGui::Button("Analyze Chords, Key & Sections Now")) {
            sess.analyze_harmony_and_sections();
        }
        return;
    }

    const double play_s = audio_.position_seconds();
    const ChordEvent* cur_ch  = find_chord_at(sess.harmony.chords, play_s);
    const ChordEvent* next_ch = nullptr;
    if (cur_ch) {
        for (size_t i = 0; i + 1 < sess.harmony.chords.size(); ++i) {
            if (&sess.harmony.chords[i] == cur_ch) { next_ch = &sess.harmony.chords[i + 1]; break; }
        }
    } else if (!sess.harmony.chords.empty()) {
        next_ch = &sess.harmony.chords.front();
    }

    // Left Column: Live Chord & Next Chord OLED Card + Key/Mode Override + Chord Chart Export
    const float left_w = 320.0f;
    ImGui::BeginChild("##ChordsLeft", ImVec2(left_w, height - 8.0f), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);

    // Big live chord OLED card
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 cp0 = ImGui::GetCursorScreenPos();
    const ImVec2 cp1(cp0.x + left_w - 8.0f, cp0.y + 72.0f);
    dl->AddRectFilled(cp0, cp1, detail::to_u32(th.bg_lcd), 6.0f);
    dl->AddRect(cp0, cp1, detail::to_u32(th.accent, 0.65f), 6.0f);
    dl->AddText(ImVec2(cp0.x + 12.0f, cp0.y + 7.0f), detail::to_u32(th.text_disabled), "CURRENT CHORD");
    dl->AddText(ImVec2(cp0.x + 185.0f, cp0.y + 7.0f), detail::to_u32(th.text_disabled), "NEXT");

    const std::string cur_lbl  = cur_ch ? cur_ch->label(tr) : "N";
    const std::string next_lbl = next_ch ? next_ch->label(tr) : "-";
    if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
    dl->AddText(ImVec2(cp0.x + 12.0f, cp0.y + 28.0f), detail::to_u32(th.accent), cur_lbl.c_str());
    dl->AddText(ImVec2(cp0.x + 185.0f, cp0.y + 28.0f), detail::to_u32(th.text_secondary), next_lbl.c_str());
    if (ui_fonts().title) ImGui::PopFont();
    ImGui::Dummy(ImVec2(left_w - 8.0f, 76.0f));

    // Key & Scale/Mode override controls
    static const char* kTonics[12] = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    int tonic_disp = ((sess.harmony.key.tonic_pc + tr) % 12 + 12) % 12;
    ImGui::TextDisabled("Key & Mode:");
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::SetNextItemWidth(58.0f);
    if (ImGui::Combo("##key_ton", &tonic_disp, kTonics, 12)) {
        const auto before = sess.harmony;
        sess.harmony.key.tonic_pc    = ((tonic_disp - tr) % 12 + 12) % 12;
        sess.harmony.key.user_edited = true;
        history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Key Tonic", before, sess.harmony));
    }
    ImGui::SameLine(0.0f, 4.0f);
    int mode_i = static_cast<int>(sess.harmony.key.mode);
    static const char* kModes[8] = {"Major","Minor","Dorian","Mixolydian","Phrygian","Lydian","Harmonic Minor","Chromatic"};
    ImGui::SetNextItemWidth(134.0f);
    if (ImGui::Combo("##key_mode", &mode_i, kModes, 8)) {
        const auto before = sess.harmony;
        sess.harmony.key.mode        = static_cast<ScaleMode>(mode_i);
        sess.harmony.key.user_edited = true;
        history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Scale Mode", before, sess.harmony));
    }

    const float ref_a4 = 440.0f * std::pow(2.0f, sess.harmony.key.tuning_cents / 1200.0f);
    ImGui::TextDisabled("Tuning: A4 = %.1f Hz (%+.1fc)  |  %zu chords",
                        ref_a4, sess.harmony.key.tuning_cents, sess.harmony.chords.size());

    if (ImGui::Button("Re-Analyze", ImVec2(92.0f, 24.0f))) {
        sess.analyze_harmony_and_sections();
        status_msg_ = "Re-analyzed chords, key & sections -> " + sess.harmony.key.label(tr);
    }
    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::Button("Export .md Chart", ImVec2(118.0f, 24.0f))) {
        const auto dst = sess.source_path.empty()
                             ? (std::filesystem::current_path() / "chords.md")
                             : sess.source_path.parent_path() / (sess.source_path.stem().string() + "_chords.md");
        export_chord_chart(dst, sess.harmony, sess.active_beat_grid(),
                           sess.source_path.stem().string(), tr, false);
        status_msg_ = "Exported chord chart -> " + dst.filename().string();
    }
    ImGui::EndChild();

    // Right Area: Interactive 2-Octave Piano Keyboard + 6-String Guitar Fretboard!
    ImGui::SameLine(0.0f, 10.0f);
    const float right_w = std::max(240.0f, ImGui::GetContentRegionAvail().x);
    ImGui::BeginChild("##ChordsRight", ImVec2(right_w, height - 8.0f), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);

    const uint16_t scale_mask = scale_mode_pitch_mask(sess.harmony.key.tonic_pc + tr, sess.harmony.key.mode);
    const uint16_t chord_mask = cur_ch ? chord_pitch_mask(*cur_ch, tr) : 0;
    const int chord_root_pc   = (cur_ch && cur_ch->root_pc >= 0) ? (((cur_ch->root_pc + tr) % 12 + 12) % 12) : -1;

    // 1. Two-Octave Piano Keyboard (C3..B4)
    ImGui::TextDisabled("Scale Notes (soft)  |  Active Chord Tones (bright)  |  Root (gold)");
    const float kb_w = std::min(440.0f, right_w - 190.0f);
    const float kb_h = std::min(115.0f, std::max(72.0f, height - 56.0f));
    ImDrawList* rdl  = ImGui::GetWindowDrawList();
    const ImVec2 k0  = ImGui::GetCursorScreenPos();

    auto lerp_c = [](const ImVec4& a, const ImVec4& b, float t) -> ImVec4 {
        return ImVec4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, 1.0f);
    };

    static constexpr int kWhitePcs[7] = {0, 2, 4, 5, 7, 9, 11};
    const float wk_w = kb_w / 14.0f;
    // White keys
    for (int oct = 0; oct < 2; ++oct) {
        for (int wi = 0; wi < 7; ++wi) {
            const int pc = kWhitePcs[wi];
            const int idx = oct * 7 + wi;
            const ImVec2 p0(k0.x + idx * wk_w, k0.y);
            const ImVec2 p1(p0.x + wk_w - 1.0f, k0.y + kb_h);
            const bool in_ch = (chord_mask & (1u << pc)) != 0;
            const bool in_sc = (scale_mask & (1u << pc)) != 0;
            const bool is_rt = (pc == chord_root_pc);
            const ImVec4 white_base = th.is_light ? ImVec4(0.97f, 0.98f, 0.99f, 1.0f) : ImVec4(0.84f, 0.86f, 0.90f, 1.0f);
            ImVec4 col = white_base;
            if (is_rt) col = th.warning_gold;
            else if (in_ch) col = th.accent;
            else if (in_sc) col = lerp_c(white_base, th.accent, 0.16f);
            rdl->AddRectFilled(p0, p1, detail::to_u32(col), 2.5f, ImDrawFlags_RoundCornersBottom);
            rdl->AddRect(p0, p1, detail::to_u32(th.border), 2.5f, 1.0f, ImDrawFlags_RoundCornersBottom);
            if (in_sc && !in_ch) {
                rdl->AddCircleFilled(ImVec2(0.5f * (p0.x + p1.x), p1.y - 9.0f), 3.2f, detail::to_u32(th.accent, 0.88f));
            }
            rdl->AddText(ImVec2(p0.x + 5.0f, p1.y - 26.0f), detail::to_u32(detail::contrast_ink(col)), pitch_class_name(pc));
        }
    }
    // Black keys
    static constexpr int kBlackAfter[5] = {0, 1, 3, 4, 5};
    static constexpr int kBlackPcs[5]   = {1, 3, 6, 8, 10};
    const float bk_w = wk_w * 0.62f;
    const float bk_h = kb_h * 0.60f;
    for (int oct = 0; oct < 2; ++oct) {
        for (int bi = 0; bi < 5; ++bi) {
            const int pc   = kBlackPcs[bi];
            const float cx = k0.x + (oct * 7 + kBlackAfter[bi] + 1) * wk_w;
            const ImVec2 p0(cx - bk_w * 0.5f, k0.y);
            const ImVec2 p1(cx + bk_w * 0.5f, k0.y + bk_h);
            const bool in_ch = (chord_mask & (1u << pc)) != 0;
            const bool in_sc = (scale_mask & (1u << pc)) != 0;
            const bool is_rt = (pc == chord_root_pc);
            const ImVec4 black_base = ImVec4(0.11f, 0.12f, 0.15f, 1.0f);
            ImVec4 col = black_base;
            if (is_rt) col = th.warning_gold;
            else if (in_ch) col = th.accent;
            else if (in_sc) col = lerp_c(black_base, th.accent, 0.22f);
            rdl->AddRectFilled(p0, p1, detail::to_u32(col), 2.0f, ImDrawFlags_RoundCornersBottom);
            rdl->AddRect(p0, p1, detail::to_u32(th.border), 2.0f, 1.0f, ImDrawFlags_RoundCornersBottom);
            if (in_sc && !in_ch) {
                rdl->AddCircleFilled(ImVec2(cx, p1.y - 8.0f), 3.0f, detail::to_u32(th.accent, 0.85f));
            }
        }
    }

    // 2. Guitar Chord Fretboard Diagram next to Piano Keyboard
    const ImVec2 f0(k0.x + kb_w + 24.0f, k0.y + 4.0f);
    const float fw = 128.0f;
    const float fh = kb_h - 8.0f;
    const auto frets = cur_ch ? guitar_voicing_for_chord(*cur_ch, tr) : std::array<int, 6>{-1, -1, -1, -1, -1, -1};
    int min_f = 99, max_f = 0;
    for (int f : frets) {
        if (f > 0) { min_f = std::min(min_f, f); max_f = std::max(max_f, f); }
    }
    const int base_f = (max_f <= 4 || min_f == 99) ? 1 : min_f;

    rdl->AddRectFilled(f0, ImVec2(f0.x + fw, f0.y + fh), detail::to_u32(th.bg_canvas), 4.0f);
    rdl->AddLine(f0, ImVec2(f0.x + fw, f0.y), detail::to_u32(th.text_primary), base_f == 1 ? 3.0f : 1.2f);
    for (int r = 1; r <= 4; ++r) {
        const float y = f0.y + fh * (static_cast<float>(r) / 4.0f);
        rdl->AddLine(ImVec2(f0.x, y), ImVec2(f0.x + fw, y), detail::to_u32(th.border), 1.0f);
    }
    static const char* kStrNames[6] = {"E","A","D","G","B","e"};
    for (int s = 0; s < 6; ++s) {
        const float x = f0.x + 12.0f + static_cast<float>(s) * ((fw - 24.0f) / 5.0f);
        rdl->AddLine(ImVec2(x, f0.y), ImVec2(x, f0.y + fh), detail::to_u32(th.text_secondary, 0.75f), 1.0f);
        const int f = frets[static_cast<size_t>(s)];
        if (f < 0) {
            rdl->AddText(ImVec2(x - 3.5f, f0.y - 14.0f), detail::to_u32(th.danger), "x");
        } else if (f == 0) {
            rdl->AddCircle(ImVec2(x, f0.y - 7.0f), 4.0f, detail::to_u32(th.cta_green), 12, 1.5f);
        } else {
            const float rel = static_cast<float>(f - base_f) + 0.5f;
            if (rel >= 0.0f && rel <= 4.0f) {
                const float y = f0.y + fh * (rel / 4.0f);
                rdl->AddCircleFilled(ImVec2(x, y), 6.0f, detail::to_u32(th.accent), 14);
            }
        }
        rdl->AddText(ImVec2(x - 3.5f, f0.y + fh + 2.0f), detail::to_u32(th.text_disabled), kStrNames[s]);
    }
    if (base_f > 1) {
        char bf[12];
        std::snprintf(bf, sizeof(bf), "%dfr", base_f);
        rdl->AddText(ImVec2(f0.x + fw + 5.0f, f0.y + 4.0f), detail::to_u32(th.warning_gold), bf);
    }

    ImGui::Dummy(ImVec2(kb_w + fw + 44.0f, kb_h + 18.0f));
    ImGui::EndChild();
}

void WorkstationUI::render_tab_spectrogram(float height) {
    const auto& th   = current_daw_theme();
    const double dur = std::max(0.5, project_.session.active_duration_sec());
    const float key_w    = 44.0f;
    const float canvas_w = std::max(160.0f, ImGui::GetContentRegionAvail().x - key_w - 6.0f);
    const float canvas_h = std::max(90.0f, height - 12.0f);
    const ImVec2 p0      = ImGui::GetCursorScreenPos();
    const ImVec2 key_max(p0.x + key_w, p0.y + canvas_h);
    const ImVec2 sp_min(key_max.x + 2.0f, p0.y);
    const ImVec2 sp_max(sp_min.x + canvas_w, p0.y + canvas_h);

    const float min_midi = spectrogram_cpu_.min_midi;
    const float max_midi = spectrogram_cpu_.max_midi;
    const float span_m   = std::max(12.0f, max_midi - min_midi);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, key_max, detail::to_u32(th.bg_ruler));
    dl->AddRectFilled(sp_min, sp_max, detail::to_u32(th.bg_canvas));

    // Sync horizontal window with main timeline scroll & zoom!
    const float px_per_s = std::clamp(project_.ui.timeline_px_per_sec, 18.0f, 600.0f);
    const double view_t0 = timeline_scroll_s_;
    const double view_t1 = view_t0 + canvas_w / px_per_s;

    if (spectrogram_tex_ != ImTextureID_Invalid && spectrogram_cpu_.duration_sec > 0.05) {
        const float u0 = std::clamp(static_cast<float>(view_t0 / spectrogram_cpu_.duration_sec), 0.0f, 1.0f);
        const float u1 = std::clamp(static_cast<float>(view_t1 / spectrogram_cpu_.duration_sec), 0.0f, 1.0f);
        const float draw_x1 = sp_min.x + std::min(canvas_w, static_cast<float>((spectrogram_cpu_.duration_sec - view_t0) * px_per_s));
        if (draw_x1 > sp_min.x) {
            dl->AddImage(spectrogram_tex_, sp_min, ImVec2(draw_x1, sp_max.y), ImVec2(u0, 0.0f), ImVec2(u1, 1.0f));
        }
    }

    // Octave horizontal grid lines & Piano octave labels (C1..C7)
    for (int midi = static_cast<int>(min_midi); midi <= static_cast<int>(max_midi); midi += 12) {
        const float norm = (static_cast<float>(midi) - min_midi) / span_m;
        const float y    = sp_max.y - norm * canvas_h;
        dl->AddLine(ImVec2(sp_min.x, y), ImVec2(sp_max.x, y), detail::to_u32(th.grid_octave, 0.45f), 1.0f);
        if (y > p0.y + 8.0f && y < sp_max.y - 4.0f) {
            char lbl[12];
            std::snprintf(lbl, sizeof(lbl), "C%d", (midi / 12) - 1);
            dl->AddText(ImVec2(p0.x + 8.0f, y - 12.0f), detail::to_u32(th.text_secondary), lbl);
        }
    }

    // Playhead & Loop bracket overlay
    dl->PushClipRect(sp_min, sp_max, true);
    const float px = sp_min.x + static_cast<float>(audio_.position_seconds() - view_t0) * px_per_s;
    dl->AddLine(ImVec2(px, sp_min.y), ImVec2(px, sp_max.y), detail::to_u32(th.playhead), 1.8f);
    if (project_.ui.loop_enabled) {
        const float lx0 = sp_min.x + static_cast<float>(project_.ui.loop_start_sec - view_t0) * px_per_s;
        const float lx1 = sp_min.x + static_cast<float>(project_.ui.loop_end_sec - view_t0) * px_per_s;
        dl->AddLine(ImVec2(lx0, sp_min.y), ImVec2(lx0, sp_max.y), detail::to_u32(th.accent, 0.8f), 1.4f);
        dl->AddLine(ImVec2(lx1, sp_min.y), ImVec2(lx1, sp_max.y), detail::to_u32(th.accent, 0.8f), 1.4f);
    }
    dl->PopClipRect();
    dl->AddRect(sp_min, sp_max, detail::to_u32(th.border));

    // Interactive pitch crosshair + click-to-seek
    ImGui::SetCursorScreenPos(sp_min);
    ImGui::InvisibleButton("##cqt_spec_hit", ImVec2(canvas_w, canvas_h));
    if (ImGui::IsItemHovered()) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        const double ht = std::clamp(view_t0 + static_cast<double>(mp.x - sp_min.x) / px_per_s, 0.0, dur);
        const float norm_y = std::clamp((sp_max.y - mp.y) / canvas_h, 0.0f, 1.0f);
        const float midi_f = min_midi + norm_y * span_m;
        const int   midi_i = static_cast<int>(std::lround(midi_f));
        const int   cents  = static_cast<int>(std::lround((midi_f - midi_i) * 100.0f));
        const double hz    = 440.0 * std::pow(2.0, (midi_f - 69.0) / 12.0);
        dl->AddLine(ImVec2(sp_min.x, mp.y), ImVec2(sp_max.x, mp.y), detail::to_u32(th.warning_gold, 0.55f), 1.0f);
        dl->AddLine(ImVec2(mp.x, sp_min.y), ImVec2(mp.x, sp_max.y), detail::to_u32(th.warning_gold, 0.55f), 1.0f);
        char clk[24];
        format_short_clock(ht, clk, sizeof(clk));
        ImGui::SetTooltip("%s (%+dc)  |  %.1f Hz  |  %s\nClick to seek playhead",
                          midi_pitch_display_name(midi_i).c_str(), cents, hz, clk);
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            audio_.seek_seconds(ht);
        }
    }
}

void WorkstationUI::render_tab_export(float /*height*/) {
    const auto& th = current_daw_theme();
    auto& sess     = project_.session;

    ImGui::Columns(2, "##ExportCols", false);
    ImGui::TextColored(th.accent, "1. Export Profile");
    ImGui::Spacing();
    if (ImGui::BeginTable("##ExportPresetGrid", 2, ImGuiTableFlags_SizingStretchSame)) {
        for (int i = 0; i <= static_cast<int>(ExportPreset::BatchStems); ++i) {
            if (i % 2 == 0) ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(i % 2);
            const auto p = static_cast<ExportPreset>(i);
            if (ImGui::RadioButton(export_preset_label(p), export_preset_ == p)) {
                export_preset_ = p;
            }
        }
        ImGui::EndTable();
    }

    ImGui::NextColumn();
    ImGui::TextColored(th.accent, "2. Audio Format & Options");
    ImGui::Spacing();
    ImGui::SetNextItemWidth(220.0f);
    if (ImGui::BeginCombo("Format", export_format_label(export_format_))) {
        for (int i = 0; i <= static_cast<int>(ExportFormat::Flac24); ++i) {
            const auto f = static_cast<ExportFormat>(i);
            if (ImGui::Selectable(export_format_label(f), export_format_ == f)) export_format_ = f;
        }
        ImGui::EndCombo();
    }
    ImGui::Checkbox("Bake Speed / Transpose / 3-Band EQ", &export_bake_fx_);
    if (export_preset_ == ExportPreset::BatchStems) {
        ImGui::Checkbox("Include silent stems", &export_include_silent_);
    }

    ImGui::Spacing();
    ImGui::TextDisabled("Active Timing: %s (%.1f BPM)  |  Speed: %.0f%%  |  Key: %+d st",
                        sess.tempo_warp.enabled ? "Straightened Grid" : "Original",
                        sess.active_beat_grid().median_bpm,
                        sess.master.speed * 100.0f,
                        static_cast<int>(std::lround(sess.master.transpose_semitones)));
    ImGui::Spacing();

    ImGui::PushStyleColor(ImGuiCol_Button, th.cta_green);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.cta_green, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.cta_green));
    if (export_preset_ == ExportPreset::BatchStems) {
        if (ImGui::Button("Export Individual Stems Folder...", ImVec2(260.0f, 34.0f))) {
            if (dialog_hooks_.export_stems_dialog) dialog_hooks_.export_stems_dialog();
            else { popup_mode_ = PathPopupMode::ExportStems; open_popup_next_ = true; }
        }
    } else {
        char btn_lbl[96];
        std::snprintf(btn_lbl, sizeof(btn_lbl), "Export %s (%s)...",
                      export_preset_label(export_preset_), export_format_extension(export_format_));
        if (ImGui::Button(btn_lbl, ImVec2(320.0f, 34.0f))) {
            if (dialog_hooks_.export_mix_dialog) dialog_hooks_.export_mix_dialog();
            else { popup_mode_ = PathPopupMode::ExportMix; open_popup_next_ = true; }
        }
    }
    ImGui::PopStyleColor(3);
    ImGui::Columns(1);
}

void WorkstationUI::render_path_modal_popups() {
    if (open_popup_next_) {
        ImGui::OpenPopup("##StemPathModal");
        open_popup_next_ = false;
    }
    if (ImGui::BeginPopupModal("##StemPathModal", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const char* title = "Select Path";
        if (popup_mode_ == PathPopupMode::OpenAudio)   title = "Open Audio File";
        if (popup_mode_ == PathPopupMode::OpenProject) title = "Open .stem Project";
        if (popup_mode_ == PathPopupMode::SaveProject) title = "Save .stem Project";
        if (popup_mode_ == PathPopupMode::ExportMix)   title = "Export Mixdown File";
        if (popup_mode_ == PathPopupMode::ExportStems) title = "Export Stems Directory";
        ImGui::TextUnformatted(title);
        ImGui::SetNextItemWidth(440.0f);
        ImGui::InputText("##path_in", path_input_buf_.data(), path_input_buf_.size());
        if (popup_mode_ == PathPopupMode::SaveProject) {
            ImGui::Checkbox("Embed stems into single .stem file", &save_embed_stems_);
        }
        if (ImGui::Button("OK", ImVec2(100.0f, 0.0f))) {
            const std::filesystem::path p(path_input_buf_.data());
            if (!p.empty()) {
                if (popup_mode_ == PathPopupMode::OpenAudio)   start_open_audio_async(p);
                if (popup_mode_ == PathPopupMode::OpenProject) load_project_file(p);
                if (popup_mode_ == PathPopupMode::SaveProject) save_project_file(p, save_embed_stems_);
                if (popup_mode_ == PathPopupMode::ExportMix)   export_mixdown_file(p, export_preset_, export_format_);
                if (popup_mode_ == PathPopupMode::ExportStems) export_stems_folder(p, export_format_, export_include_silent_);
            }
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(100.0f, 0.0f))) {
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
        vp->WorkPos, ImVec2(vp->WorkPos.x + vp->WorkSize.x, vp->WorkPos.y + vp->WorkSize.y),
        detail::to_u32(th.overlay_backdrop));

    const ImVec2 card_size(std::min(550.0f, vp->WorkSize.x - 40.0f), std::min(300.0f, vp->WorkSize.y - 40.0f));
    ImGui::SetNextWindowPos(
        ImVec2(vp->WorkPos.x + (vp->WorkSize.x - card_size.x) * 0.5f,
               vp->WorkPos.y + (vp->WorkSize.y - card_size.y) * 0.5f), ImGuiCond_Always);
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

        const double elapsed_s = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - worker_start_tp_).count());
        const bool has_eta     = (!cancelling && overall_p >= 0.06f && elapsed_s >= 1.5);
        double eta_s           = 0.0;
        if (has_eta) {
            const double rate = static_cast<double>(overall_p) / std::max(0.5, elapsed_s);
            eta_s             = (rate > 1e-5) ? std::max(0.0, (1.0 - static_cast<double>(overall_p)) / rate) : 0.0;
        }

        ImDrawList* dl     = ImGui::GetWindowDrawList();
        const ImVec2 cur_p = ImGui::GetCursorScreenPos();
        const float radius = 11.0f;
        const ImVec2 ctr(cur_p.x + radius + 2.0f, cur_p.y + radius + 4.0f);
        const float t_anim = static_cast<float>(ImGui::GetTime());
        dl->AddCircle(ctr, radius, detail::to_u32(th.border, 0.70f), 24, 2.5f);
        dl->PathClear();
        dl->PathArcTo(ctr, radius, t_anim * 4.4f, t_anim * 4.4f + 2.15f, 20);
        dl->PathStroke(detail::to_u32(cancelling ? th.danger : th.accent), 0, 3.0f);

        ImGui::Dummy(ImVec2(radius * 2.0f + 10.0f, radius * 2.0f + 6.0f));
        ImGui::SameLine();
        ImGui::BeginGroup();
        ImGui::TextColored(cancelling ? th.danger : th.accent, "%s", cancelling ? "Stopping GPU..." : headline.c_str());
        char time_line[140];
        std::snprintf(time_line, sizeof(time_line), "%s  |  %02d:%02d elapsed", job_title.c_str(),
                      static_cast<int>(elapsed_s) / 60, static_cast<int>(elapsed_s) % 60);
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
        if (activity_log_autoscroll_) { ImGui::SetScrollHereY(1.0f); activity_log_autoscroll_ = false; }
        ImGui::EndChild();
        ImGui::PopStyleColor();

        const float rem_y = ImGui::GetContentRegionAvail().y;
        const float btn_h = ImGui::GetFrameHeight();
        if (rem_y > btn_h) ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (rem_y - btn_h));

        if (ImGui::Button("Minimize", ImVec2(110.0f, 0.0f))) progress_overlay_minimized_ = true;
        ImGui::SameLine(card_size.x - 18.0f - 130.0f);
        ImGui::BeginDisabled(cancelling);
        ImGui::PushStyleColor(ImGuiCol_Button, th.danger);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.danger, 0.08f));
        ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.danger));
        if (ImGui::Button(cancelling ? "Stopping..." : "Cancel [Esc]", ImVec2(130.0f, 0.0f))) cancel_active_job();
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
    ImGui::Begin("##StemRoot", nullptr, kRootFlags);
    ImGui::PopStyleVar(3);

    render_top_toolbar();

    constexpr float kStatusH = 28.0f;
    const float body_h       = std::max(160.0f, ImGui::GetContentRegionAvail().y - kStatusH);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
    ImGui::BeginChild("##StemWorkspaceBody", ImVec2(0.0f, body_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);

    if (!has_session_) {
        render_empty_landing();
    } else if (view_stage_ == WorkflowStage::BeatSetup) {
        render_beat_setup_stage();
    } else {
        render_studio_stage();
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    render_status_bar();
    render_path_modal_popups();
    render_gpu_progress_overlay();

    ImGui::End();
}

} // namespace stem
