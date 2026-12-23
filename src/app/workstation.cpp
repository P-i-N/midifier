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

void draw_guitar_chord_diagram(
    ImDrawList*                       dl,
    ImVec2                            f0,
    float                             fw,
    float                             fh,
    const std::array<int, 6>&         frets,
    const DawThemePalette&            th,
    bool                              compact,
    bool                              has_capo = false,
    const std::array<const char*, 6>* str_names = nullptr) {
    if (fw < 26.0f || fh < 22.0f) return;
    int min_f = 99, max_f = 0;
    for (int f : frets) {
        if (f > 0) { min_f = std::min(min_f, f); max_f = std::max(max_f, f); }
    }
    const int base_f  = (max_f <= 4 || min_f == 99) ? 1 : min_f;
    const float pad_x = compact ? 5.0f : 12.0f;

    dl->AddRectFilled(f0, ImVec2(f0.x + fw, f0.y + fh), detail::to_u32(th.bg_canvas), compact ? 2.5f : 4.0f);
    // Nut / Capo top bar (highlighted in warning_gold when Capo is applied on open/1st-position shapes!)
    const ImVec4 nut_col = (base_f == 1 && has_capo) ? th.warning_gold : th.text_primary;
    dl->AddLine(f0, ImVec2(f0.x + fw, f0.y), detail::to_u32(nut_col), base_f == 1 ? (compact ? 2.4f : 3.2f) : 1.0f);
    for (int r = 1; r <= 4; ++r) {
        const float y = f0.y + fh * (static_cast<float>(r) / 4.0f);
        dl->AddLine(ImVec2(f0.x, y), ImVec2(f0.x + fw, y), detail::to_u32(th.border), 1.0f);
    }
    static constexpr std::array<const char*, 6> kDefaultStrNames = {"E","A","D","G","B","e"};
    const auto& s_names = str_names ? *str_names : kDefaultStrNames;
    const float dot_r = compact ? std::clamp(fw * 0.068f, 2.2f, 4.2f) : std::clamp(std::min(fw, fh) * 0.055f, 4.2f, 6.5f);
    // Draw authentic rounded barre capsule when all inner strings are held on or above min_f with no open strings
    bool has_open = false;
    int barre_lo = 6, barre_hi = -1;
    for (int s = 0; s < 6; ++s) {
        const int f = frets[static_cast<size_t>(s)];
        if (f == 0) has_open = true;
        if (f > 0 && f == min_f) {
            barre_lo = std::min(barre_lo, s);
            barre_hi = std::max(barre_hi, s);
        }
    }
    if (!has_open && min_f > 0 && min_f < 99 && barre_hi > barre_lo) {
        bool valid_barre = true;
        for (int s = barre_lo; s <= barre_hi; ++s) {
            if (frets[static_cast<size_t>(s)] < min_f) { valid_barre = false; break; }
        }
        if (valid_barre) {
            const float rel_b = static_cast<float>(min_f - base_f) + 0.5f;
            if (rel_b >= 0.0f && rel_b <= 4.0f) {
                const float x_lo = f0.x + pad_x + static_cast<float>(barre_lo) * ((fw - 2.0f * pad_x) / 5.0f);
                const float x_hi = f0.x + pad_x + static_cast<float>(barre_hi) * ((fw - 2.0f * pad_x) / 5.0f);
                const float yb   = f0.y + fh * (rel_b / 4.0f);
                dl->AddRectFilled(ImVec2(x_lo - dot_r, yb - dot_r * 0.85f),
                                  ImVec2(x_hi + dot_r, yb + dot_r * 0.85f),
                                  detail::to_u32(th.accent, 0.92f), dot_r);
            }
        }
    }
    for (int s = 0; s < 6; ++s) {
        const float x = f0.x + pad_x + static_cast<float>(s) * ((fw - 2.0f * pad_x) / 5.0f);
        dl->AddLine(ImVec2(x, f0.y), ImVec2(x, f0.y + fh), detail::to_u32(th.text_secondary, 0.72f), 1.0f);
        const int f = frets[static_cast<size_t>(s)];
        if (f < 0) {
            if (compact) {
                dl->AddLine(ImVec2(x - 2.2f, f0.y - 6.5f), ImVec2(x + 2.2f, f0.y - 2.2f), detail::to_u32(th.danger), 1.2f);
                dl->AddLine(ImVec2(x + 2.2f, f0.y - 6.5f), ImVec2(x - 2.2f, f0.y - 2.2f), detail::to_u32(th.danger), 1.2f);
            } else {
                dl->AddText(ImVec2(x - 3.5f, f0.y - 15.0f), detail::to_u32(th.danger), "x");
            }
        } else if (f == 0) {
            dl->AddCircle(ImVec2(x, f0.y - (compact ? 4.5f : 7.0f)), compact ? 2.3f : 3.8f, detail::to_u32(th.cta_green), 12, 1.3f);
        } else {
            const float rel = static_cast<float>(f - base_f) + 0.5f;
            if (rel >= 0.0f && rel <= 4.0f) {
                const float y = f0.y + fh * (rel / 4.0f);
                dl->AddCircleFilled(ImVec2(x, y), dot_r, detail::to_u32(th.accent), 14);
            }
        }
        if (!compact) {
            const char* sn = s_names[static_cast<size_t>(s)];
            const float sw = ImGui::CalcTextSize(sn).x;
            dl->AddText(ImVec2(x - sw * 0.5f, f0.y + fh + 2.0f), detail::to_u32(th.text_disabled), sn);
        }
    }
    if (base_f > 1) {
        char bf[12];
        std::snprintf(bf, sizeof(bf), compact ? "%d" : "%dfr", base_f);
        dl->AddText(ImVec2(f0.x + fw + (compact ? 2.0f : 5.0f), f0.y + 2.0f), detail::to_u32(th.warning_gold), bf);
    }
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
      force_cpu_(force_cpu) {
    refresh_yt_dlp_status();
}

void WorkstationUI::refresh_yt_dlp_status(const std::filesystem::path& explicit_path) {
    yt_dlp_status_        = detect_yt_dlp(explicit_path);
    last_yt_dlp_probe_tp_ = std::chrono::steady_clock::now();
}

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
    audio_.stop_note_audition();
    cancel_and_join_pitch_render();
    worker_cancel_requested_.store(true, std::memory_order_release);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    worker_busy_.store(false, std::memory_order_release);
    wait_for_audio_cache_writer();
}

void WorkstationUI::enable_state_persistence(const std::filesystem::path& state_dir) {
    state_dir_                 = state_dir.empty() ? default_app_state_dir() : state_dir;
    state_persistence_enabled_ = !state_dir_.empty();
    last_autosave_tp_          = std::chrono::steady_clock::now();
}

void WorkstationUI::sync_ui_state_to_project() {
    auto& u = project_.ui;
    u.view_stage             = has_session_ ? view_stage_ : WorkflowStage::Empty;
    u.playhead_sec           = has_session_ ? std::max(0.0, audio_.position_seconds()) : 0.0;
    u.metronome_enabled      = audio_.metronome_enabled();
    u.follow_playhead        = follow_playhead_;
    u.snap_grid_div          = static_cast<int>(snap_grid_div_);
    u.snap_to_grid           = (snap_grid_div_ != SnapGridDiv::Off);
    u.beat_view_px_per_sec   = beat_view_px_per_sec_;
    u.beat_view_scroll_s     = beat_view_scroll_s_;
    u.timeline_scroll_s      = timeline_scroll_s_;
    u.selected_pivot_index   = selected_pivot_index_;
    u.timeline_tool          = static_cast<int>(timeline_tool_);
    u.duck_paint_gain_db     = duck_paint_gain_db_;
    u.duck_paint_fade_ms     = duck_paint_fade_ms_;
    u.pitch_tool             = static_cast<int>(pitch_tool_);
    u.pitch_view_center_midi = pitch_view_center_midi_;
    u.pitch_row_height_px    = pitch_row_height_px_;
    u.separator_model_mode   = separator_model_mode_;
    u.separation_speed_mode  = separation_speed_mode_;
    u.auto_prune_silent      = auto_prune_silent_;
    u.stem_decode_mask       = stem_decode_mask_;
    u.export_preset          = static_cast<int>(export_preset_);
    u.export_format          = static_cast<int>(export_format_);
    u.export_include_silent  = export_include_silent_;
    u.export_bake_fx         = export_bake_fx_;
    u.save_embed_stems       = save_embed_stems_;
}

void WorkstationUI::apply_ui_state_from_project(const ProjectUiState& u) {
    follow_playhead_        = u.follow_playhead;
    snap_grid_div_          = static_cast<SnapGridDiv>(std::clamp(u.snap_grid_div, 0, 4));
    beat_view_px_per_sec_   = std::clamp(u.beat_view_px_per_sec, 15.0f, 600.0f);
    beat_view_scroll_s_     = std::max(0.0f, u.beat_view_scroll_s);
    timeline_scroll_s_      = std::max(0.0f, u.timeline_scroll_s);
    selected_pivot_index_   = std::max(0, u.selected_pivot_index);
    timeline_tool_          = static_cast<TimelineTool>(std::clamp(u.timeline_tool, 0, 1));
    duck_paint_gain_db_     = std::clamp(u.duck_paint_gain_db, -96.0f, 0.0f);
    duck_paint_fade_ms_     = std::clamp(u.duck_paint_fade_ms, 2.0f, 500.0f);
    pitch_tool_             = static_cast<PitchEditorTool>(std::clamp(u.pitch_tool, 0, 1));
    pitch_view_center_midi_ = std::clamp(u.pitch_view_center_midi, 24.0f, 96.0f);
    pitch_row_height_px_    = std::clamp(u.pitch_row_height_px, 9.0f, 28.0f);
    separator_model_mode_   = std::clamp(u.separator_model_mode, 0, 4);
    separation_speed_mode_  = std::clamp(u.separation_speed_mode, 0, 2);
    auto_prune_silent_      = u.auto_prune_silent;
    stem_decode_mask_       = u.stem_decode_mask ? u.stem_decode_mask : kStemMaskDefault10;
    export_preset_          = static_cast<ExportPreset>(std::clamp(u.export_preset, 0, 7));
    export_format_          = static_cast<ExportFormat>(std::clamp(u.export_format, 0, 4));
    export_include_silent_  = u.export_include_silent;
    export_bake_fx_         = u.export_bake_fx;
    save_embed_stems_       = u.save_embed_stems;
}

void WorkstationUI::wait_for_audio_cache_writer() {
    if (cache_writer_thread_.joinable()) {
        cache_writer_thread_.join();
    }
}

void WorkstationUI::schedule_audio_cache_sync() {
    if (!state_persistence_enabled_ || !has_session_ || state_dir_.empty()) return;
    wait_for_audio_cache_writer();

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    const std::string next_id =
        std::to_string(now_ns) + "_" + std::to_string(++audio_cache_seq_);
    audio_cache_id_ = next_id;

    // Copy only the immutable raw audio buffers + pitch frames needed for cache write
    StemSession snap;
    snap.source_path          = project_.session.source_path;
    snap.sample_rate          = project_.session.sample_rate;
    const bool need_src_copy  = !project_.session.source_audio.empty() &&
                                (snap.source_path.empty() || !std::filesystem::is_regular_file(snap.source_path));
    if (need_src_copy) {
        snap.source_audio = project_.session.source_audio;
    }
    snap.trimmed_source_audio = project_.session.trimmed_source_audio;
    snap.stems_audio          = project_.session.stems_audio;
    for (int i = 0; i < kNumStems; ++i) {
        const size_t idx            = static_cast<size_t>(i);
        snap.pitch_tracks[idx].analyzed = project_.session.pitch_tracks[idx].analyzed;
        snap.pitch_tracks[idx].frames   = project_.session.pitch_tracks[idx].frames;
    }

    const auto dir = state_dir_;
    cache_writer_thread_ = std::thread([this, dir, next_id, s = std::move(snap)]() {
        try {
            save_audio_cache(dir, next_id, s);
            std::lock_guard<std::mutex> lk(cache_mutex_);
            audio_cache_written_id_ = next_id;
        } catch (...) {
        }
    });
}

LastSessionState WorkstationUI::build_last_session_state(const AppWindowState* window_override) const {
    LastSessionState st;
    st.has_session          = has_session_;
    st.current_project_path = current_project_path_;
    {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        st.audio_cache_id = audio_cache_written_id_;
    }
    if (window_override) {
        st.window = *window_override;
    } else if (window_state_provider_) {
        st.window = window_state_provider_();
    }
    st.project = project_;
    return st;
}

void WorkstationUI::save_last_state(const AppWindowState* window_override, bool wait_for_cache) {
    if (!state_persistence_enabled_ || state_dir_.empty()) return;
    if (wait_for_cache) {
        wait_for_audio_cache_writer();
    }
    sync_ui_state_to_project();
    const LastSessionState st = build_last_session_state(window_override);
    try {
        const std::string payload = serialize_last_state_json_string(st);
        if (!wait_for_cache && payload == last_saved_state_json_) {
            return;
        }
        write_last_state_json_atomic(state_dir_, payload);
        last_saved_state_json_ = payload;
    } catch (...) {
    }
}

void WorkstationUI::maybe_autosave_last_state() {
    if (!state_persistence_enabled_ || state_dir_.empty()) return;
    if (is_busy() || is_any_timeline_drag_active()) return;
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_autosave_tp_).count() < 3000) {
        return;
    }
    last_autosave_tp_ = now;
    // Wait until initial async audio cache finishes before publishing a new session JSON referencing it
    if (has_session_ && !audio_cache_id_.empty()) {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        if (audio_cache_written_id_ != audio_cache_id_) return;
    }
    save_last_state(nullptr, false);
}

bool WorkstationUI::restore_last_state(bool restore_session) {
    if (!state_persistence_enabled_ || state_dir_.empty()) return false;
    std::string warn;
    auto loaded = load_last_state(state_dir_, restore_session, &warn);
    if (!loaded.has_value()) return false;

    // Always restore user preferences (snap grid, follow playhead, separator/export prefs)
    apply_ui_state_from_project(loaded->project.ui);
    project_.ui = loaded->project.ui;
    audio_.set_metronome(project_.ui.metronome_enabled);
    audio_.set_metronome_volume(project_.ui.metronome_volume);

    if (!restore_session || !loaded->has_session) {
        if (restore_session && !warn.empty()) {
            status_msg_ = warn;
        }
        return false;
    }

    project_              = std::move(loaded->project);
    current_project_path_ = std::move(loaded->current_project_path);
    has_session_          = true;
    history_.clear();
    audio_cache_id_ = loaded->audio_cache_id;
    {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        audio_cache_written_id_ = loaded->audio_cache_id;
    }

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

    // Restore exact stage view tab (respecting available data)
    view_stage_ = project_.ui.view_stage;
    if (view_stage_ == WorkflowStage::Empty ||
        (view_stage_ == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio)) {
        view_stage_ = project_.session.workflow_stage;
    }

    apply_ui_state_from_project(project_.ui);
    if (selected_pivot_index_ >= static_cast<int>(project_.session.source_beat_grid.bar_pivots.size())) {
        selected_pivot_index_ = std::max(0, static_cast<int>(project_.session.source_beat_grid.bar_pivots.size()) - 1);
    }

    need_zoom_to_fit_       = false;
    pitch_last_fitted_stem_ = static_cast<int>(project_.ui.selected_stem);
    selected_blob_id_       = -1;
    selected_blob_ids_.clear();
    pitch_curve_dirty_      = true;
    audio_.stop_note_audition();
    blob_audition_started_  = false;
    cancel_and_join_pitch_render();

    rebuild_waveform_envelopes();
    sync_audio_to_view_stage();
    audio_.set_metronome(project_.ui.metronome_enabled);
    audio_.set_metronome_volume(project_.ui.metronome_volume);
    const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                  ? std::max(0.0, project_.session.source_audio.duration_sec())
                                  : std::max(0.0, project_.session.active_duration_sec());
    audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));

    if (view_stage_ == WorkflowStage::Studio) {
        rebuild_selected_spectrogram();
    }

    // Record baseline serialized state so idle restore doesn't immediately rewrite disk
    sync_ui_state_to_project();
    last_saved_state_json_ = serialize_last_state_json_string(build_last_session_state(nullptr));
    last_autosave_tp_      = std::chrono::steady_clock::now();

    const std::string title = project_.session.source_path.empty()
                                  ? std::string("previous session")
                                  : project_.session.source_path.filename().string();
    status_msg_ = warn.empty() ? ("Restored last session: " + title)
                               : ("Restored " + title + " — " + warn);
    return true;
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
        audio_.stop_note_audition();
        blob_audition_started_ = false;
        selected_blob_id_      = -1;
        selected_blob_ids_.clear();
        blob_drag_mode_     = BlobDragMode::None;
        blob_box_selecting_ = false;
        pitch_curve_dirty_  = true;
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
    if (project_.ui.show_bottom_rack && project_.ui.bottom_tab == StudioBottomTab::Spectrogram) {
        rebuild_selected_spectrogram();
    }
}

void WorkstationUI::set_bottom_tab(StudioBottomTab tab) {
    project_.ui.bottom_tab       = tab;
    project_.ui.show_bottom_rack = true;
    if (tab == StudioBottomTab::Spectrogram && spectrogram_stem_ != static_cast<int>(project_.ui.selected_stem)) {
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
        // Refresh ONLY the selected stem's pitch synth asynchronously (never stalls UI or copies other 11 stems!)
        pitch_curve_dirty_ = true;
        capo_sugg_dirty_   = true;
        schedule_async_pitch_render(project_.ui.selected_stem, /*immediate=*/true);
    }
}

bool WorkstationUI::is_any_timeline_drag_active() const {
    return beat_drag_target_ != BeatDragTarget::None ||
           loop_drag_target_ != LoopDragTarget::None ||
           duck_dragging_ ||
           blob_drag_mode_ != BlobDragMode::None ||
           blob_box_selecting_ ||
           ImGui::IsMouseDragging(ImGuiMouseButton_Middle);
}

double WorkstationUI::snap_time_to_grid(double t_sec, const BeatGrid& bg, double max_dur, bool bypass) const {
    const double clamped = std::clamp(t_sec, 0.0, max_dur);
    if (bypass || snap_grid_div_ == SnapGridDiv::Off) return clamped;

    auto snap_to_list = [&](const std::vector<double>& pts) -> double {
        double best_t = clamped;
        double best_d = 1e9;
        auto consider = [&](double cand) {
            const double c = std::clamp(cand, 0.0, max_dur);
            const double d = std::abs(c - clamped);
            if (d < best_d) { best_d = d; best_t = c; }
        };
        consider(0.0);
        consider(max_dur);
        if (!pts.empty()) {
            auto it = std::lower_bound(pts.begin(), pts.end(), clamped);
            if (it != pts.end()) consider(*it);
            if (it != pts.begin()) consider(*(it - 1));
        }
        return best_t;
    };

    if (snap_grid_div_ == SnapGridDiv::Bar) {
        return snap_to_list(bg.downbeats_sec);
    }
    if (snap_grid_div_ == SnapGridDiv::Beat) {
        return snap_to_list(bg.beats_sec);
    }

    // HalfBeat (2) or QuarterBeat (4) subdivisions between adjacent beats
    const int sub_n = (snap_grid_div_ == SnapGridDiv::HalfBeat) ? 2 : 4;
    if (bg.beats_sec.size() < 2) {
        const double beat_s = 60.0 / std::clamp(bg.median_bpm, 30.0, 300.0);
        const double step   = beat_s / static_cast<double>(sub_n);
        return std::clamp(std::round(clamped / step) * step, 0.0, max_dur);
    }
    auto it = std::lower_bound(bg.beats_sec.begin(), bg.beats_sec.end(), clamped);
    double b0 = 0.0, b1 = 0.0;
    if (it == bg.beats_sec.begin()) {
        const double ibi = std::max(0.05, bg.beats_sec[1] - bg.beats_sec[0]);
        b1 = bg.beats_sec[0];
        b0 = b1 - ibi;
    } else if (it == bg.beats_sec.end()) {
        const double ibi = std::max(0.05, bg.beats_sec.back() - bg.beats_sec[bg.beats_sec.size() - 2]);
        b0 = bg.beats_sec.back();
        b1 = b0 + ibi;
    } else {
        b1 = *it;
        b0 = *(it - 1);
    }
    const double step = std::max(0.01, (b1 - b0) / static_cast<double>(sub_n));
    const double k    = std::round((clamped - b0) / step);
    return std::clamp(b0 + k * step, 0.0, max_dur);
}

void WorkstationUI::zoom_active_timeline(float factor) {
    if (!has_session_) return;
    if (view_stage_ == WorkflowStage::BeatSetup) {
        beat_view_px_per_sec_ = std::clamp(beat_view_px_per_sec_ * factor, 15.0f, 600.0f);
    } else {
        project_.ui.timeline_px_per_sec = std::clamp(project_.ui.timeline_px_per_sec * factor, 18.0f, 600.0f);
    }
}

void WorkstationUI::fit_active_timeline() {
    if (!has_session_) return;
    need_zoom_to_fit_ = true;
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
    audio_.stop_note_audition();
    blob_audition_started_ = false;
    view_stage_       = stage;
    need_zoom_to_fit_ = true;
    sync_audio_to_view_stage();
    if (stage == WorkflowStage::Studio && project_.ui.show_bottom_rack && project_.ui.bottom_tab == StudioBottomTab::Spectrogram) {
        rebuild_selected_spectrogram();
    }
}

void WorkstationUI::set_project(StemProject project, const std::filesystem::path& project_path, bool preserve_viewport) {
    audio_.stop_note_audition();
    blob_audition_started_ = false;
    cancel_and_join_pitch_render();
    pitch_curve_dirty_     = true;
    capo_sugg_dirty_       = true;
    project_               = std::move(project);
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

    if (preserve_viewport) {
        apply_ui_state_from_project(project_.ui);
        view_stage_ = (project_.ui.view_stage != WorkflowStage::Empty &&
                       !(project_.ui.view_stage == WorkflowStage::Studio && project_.session.workflow_stage < WorkflowStage::Studio))
                          ? project_.ui.view_stage
                          : project_.session.workflow_stage;
        need_zoom_to_fit_       = false;
        pitch_last_fitted_stem_ = static_cast<int>(project_.ui.selected_stem);
    } else {
        view_stage_             = project_.session.workflow_stage;
        need_zoom_to_fit_       = true;
        pitch_last_fitted_stem_ = -1;
    }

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
    if (preserve_viewport) {
        audio_.set_metronome(project_.ui.metronome_enabled);
        const double active_dur = (view_stage_ == WorkflowStage::BeatSetup)
                                      ? std::max(0.0, project_.session.source_audio.duration_sec())
                                      : std::max(0.0, project_.session.active_duration_sec());
        audio_.seek_seconds(std::clamp(project_.ui.playhead_sec, 0.0, active_dur));
    }
    if (view_stage_ == WorkflowStage::Studio) {
        rebuild_selected_spectrogram();
    }
    schedule_audio_cache_sync();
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

void WorkstationUI::rebuild_stem_waveform_envelope(StemKind stem, double dirty_t0_sec, double dirty_t1_sec) {
    const size_t idx = static_cast<size_t>(stem);
    if (idx >= kNumStems) return;
    const auto& stems = project_.session.active_stems();
    const auto& buf   = !project_.session.pitch_edited_stems[idx].empty()
                            ? project_.session.pitch_edited_stems[idx]
                            : stems[idx];
    if (buf.empty()) {
        waveforms_[idx] = {};
        return;
    }

    constexpr int kSpb = 256;
    const size_t n     = buf.num_frames();
    const size_t nb    = (n + kSpb - 1) / kSpb;
    auto& env          = waveforms_[idx];

    if (dirty_t0_sec >= 0.0 && dirty_t1_sec > dirty_t0_sec &&
        env.samples_per_bucket == kSpb && env.sample_rate == buf.sample_rate && env.max_val.size() == nb) {
        const double pad = 0.25;
        const size_t b0  = static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(std::floor((dirty_t0_sec - pad) * buf.sample_rate)) / kSpb));
        const size_t b1  = std::min(nb, static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(std::ceil((dirty_t1_sec + pad) * buf.sample_rate)) / kSpb + 1)));
        const bool has_r = (buf.right.size() == n);
        for (size_t b = b0; b < b1; ++b) {
            const size_t i0 = b * kSpb;
            const size_t i1 = std::min(n, i0 + kSpb);
            float lo = 0.0f, hi = 0.0f;
            for (size_t i = i0; i < i1; ++i) {
                const float v = has_r ? (0.5f * (buf.left[i] + buf.right[i])) : buf.left[i];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            env.min_val[b] = lo;
            env.max_val[b] = hi;
        }
        return;
    }
    env = build_waveform_envelope(buf, kSpb);
}

void WorkstationUI::cancel_and_join_pitch_render() {
    pitch_render_pending_ = false;
    pitch_render_cancel_.store(true, std::memory_order_release);
    if (pitch_render_thread_.joinable()) {
        pitch_render_thread_.join();
    }
    pitch_render_busy_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(pitch_render_mutex_);
    pitch_render_completed_.reset();
}

void WorkstationUI::flush_pending_pitch_render() {
    const bool had_pending = pitch_render_pending_;
    const StemKind p_stem  = pitch_render_pending_stem_;
    if (pitch_render_thread_.joinable()) {
        pitch_render_thread_.join();
    }
    pitch_render_busy_.store(false, std::memory_order_release);
    poll_async_pitch_render();
    if (had_pending && has_session_) {
        pitch_render_pending_ = false;
        project_.session.rerender_pitch_stem(p_stem);
        audio_.update_pitch_edited_stem(p_stem, project_.session.pitch_edited_stems[static_cast<size_t>(p_stem)]);
        rebuild_stem_waveform_envelope(p_stem);
    }
}

void WorkstationUI::apply_pitch_dirty_region(StemKind stem, double dirty_t0_sec, double dirty_t1_sec) {
    if (!has_session_) return;
    pitch_curve_dirty_ = true;
    const size_t si    = static_cast<size_t>(stem);
    if (si >= kNumStems) return;

    // If a global async pitch render is pending or in flight for this stem, cancel it and run a clean
    // full render if global params changed, otherwise apply the < 5 ms incremental dirty-region patch!
    if (pitch_render_pending_ || pitch_render_busy_.load(std::memory_order_acquire)) {
        cancel_and_join_pitch_render();
        schedule_async_pitch_render(stem, /*immediate=*/true);
        return;
    }

    auto& sess = project_.session;
    sess.patch_pitch_stem(stem, dirty_t0_sec, dirty_t1_sec);
    audio_.update_pitch_edited_stem(stem, sess.pitch_edited_stems[si]);
    rebuild_stem_waveform_envelope(stem, dirty_t0_sec, dirty_t1_sec);
    if (spectrogram_stem_ == static_cast<int>(si)) {
        spectrogram_stem_ = -1; // Lazily refresh if user switches to Spectrogram tab
    }
}

void WorkstationUI::schedule_async_pitch_render(StemKind stem, bool immediate) {
    if (!has_session_) return;
    pitch_curve_dirty_        = true;
    pitch_render_pending_     = true;
    pitch_render_pending_stem_ = stem;
    const auto now            = std::chrono::steady_clock::now();
    pitch_render_due_tp_      = immediate ? now : (now + std::chrono::milliseconds(65));
    if (pitch_render_busy_.load(std::memory_order_acquire)) {
        pitch_render_cancel_.store(true, std::memory_order_release);
    }
}

void WorkstationUI::poll_async_pitch_render() {
    // 1. Adopt finished background pitch render on the UI thread (zero-copy single-stem swap!)
    if (!pitch_render_busy_.load(std::memory_order_acquire)) {
        std::optional<CompletedPitchRender> done;
        {
            std::lock_guard<std::mutex> lk(pitch_render_mutex_);
            if (pitch_render_completed_.has_value()) {
                done = std::move(pitch_render_completed_);
                pitch_render_completed_.reset();
            }
        }
        if (done.has_value() && has_session_ && done->gen == pitch_render_gen_) {
            const size_t si = static_cast<size_t>(done->stem);
            if (si < kNumStems) {
                project_.session.pitch_edited_stems[si] = std::move(done->audio);
                audio_.update_pitch_edited_stem(done->stem, project_.session.pitch_edited_stems[si]);
                rebuild_stem_waveform_envelope(done->stem);
                if (spectrogram_stem_ == static_cast<int>(si)) {
                    spectrogram_stem_ = -1;
                }
            }
        }
    }

    // 2. Launch debounced multi-threaded pitch render when due and previous render has finished
    if (!pitch_render_pending_ || !has_session_) return;
    if (pitch_render_busy_.load(std::memory_order_acquire)) {
        pitch_render_cancel_.store(true, std::memory_order_release);
        return;
    }
    if (std::chrono::steady_clock::now() < pitch_render_due_tp_) return;

    if (pitch_render_thread_.joinable()) {
        pitch_render_thread_.join();
    }

    const StemKind sk = pitch_render_pending_stem_;
    const size_t si   = static_cast<size_t>(sk);
    pitch_render_pending_ = false;
    if (si >= kNumStems) return;

    const auto& src = project_.session.active_stems()[si];
    const auto& pt  = project_.session.pitch_tracks[si];
    if (src.empty() || !pt.has_active_edits()) {
        project_.session.pitch_edited_stems[si] = {};
        audio_.update_pitch_edited_stem(sk, project_.session.pitch_edited_stems[si]);
        rebuild_stem_waveform_envelope(sk);
        return;
    }

    const uint64_t gen = ++pitch_render_gen_;
    pitch_render_cancel_.store(false, std::memory_order_release);
    pitch_render_busy_.store(true, std::memory_order_release);

    StereoBuffer     src_copy  = src;
    StemPitchTrack   pt_copy   = pt;
    HarmonicAnalysis harm_copy = project_.session.harmony;

    pitch_render_thread_ = std::thread([this, sk, gen,
                                        s = std::move(src_copy),
                                        t = std::move(pt_copy),
                                        h = std::move(harm_copy)]() mutable {
        StereoBuffer rendered = synthesize_pitch_edited_stem(s, t, h, &pitch_render_cancel_);
        if (!pitch_render_cancel_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(pitch_render_mutex_);
            pitch_render_completed_ = CompletedPitchRender{sk, gen, std::move(rendered)};
        }
        pitch_render_busy_.store(false, std::memory_order_release);
    });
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

void WorkstationUI::start_youtube_download_async(const std::string& raw_url) {
    if (is_busy()) return;
    if (!yt_dlp_status_.available) {
        status_msg_ = "YouTube Download requires yt-dlp (not found on PATH).";
        return;
    }
    std::string url_err;
    const std::string norm_url = normalize_youtube_url(raw_url, &url_err);
    if (norm_url.empty()) {
        status_msg_ = url_err.empty() ? "Invalid YouTube URL." : url_err;
        return;
    }
    if (worker_thread_.joinable()) worker_thread_.join();

    std::filesystem::path dl_base = !state_dir_.empty() ? state_dir_ : default_app_state_dir();
    if (dl_base.empty()) dl_base = std::filesystem::temp_directory_path() / "stem";
    const std::filesystem::path download_dir = dl_base / "downloads";
    const YtDlpStatus tool_snap              = yt_dlp_status_;

    worker_cancel_requested_.store(false, std::memory_order_release);
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.02f, std::memory_order_relaxed);
    worker_stage_progress_.store(0.0f, std::memory_order_relaxed);
    worker_stage_index_.store(0, std::memory_order_relaxed);
    worker_start_tp_            = std::chrono::steady_clock::now();
    progress_overlay_minimized_ = false;
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_job_title_        = "YouTube Download & Beat Analysis";
        worker_stage_msg_        = "Downloading from YouTube";
        worker_detail_msg_       = norm_url;
        worker_activity_log_.clear();
        worker_error_.clear();
        worker_cancelled_notice_ = false;
        completed_session_.reset();
    }

    worker_thread_ = std::thread([this, norm_url, download_dir, tool_snap]() {
        try {
            const auto audio_path = download_youtube_audio(
                norm_url, download_dir, tool_snap, &worker_cancel_requested_,
                [this](const YouTubeDownloadProgress& yp) {
                    const float overall = std::clamp(yp.fraction * 0.55f, 0.02f, 0.55f);
                    record_worker_progress({overall, yp.fraction, 0, yp.stage, yp.detail, false});
                });

            {
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_job_title_ = "Stage 1: Beat Analysis — " + audio_path.filename().string();
            }
            ensure_pipeline_initialized_on_worker();
            auto sess = pipeline_->analyze_audio_file(
                audio_path, &worker_cancel_requested_, 2,
                [this](const PipelineProgressUpdate& upd) {
                    PipelineProgressUpdate mapped = upd;
                    mapped.overall_progress       = 0.55f + 0.45f * std::clamp(upd.overall_progress, 0.0f, 1.0f);
                    record_worker_progress(mapped);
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
        set_project(load_project(project_path), project_path, true);
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Project load failed: ") + e.what();
        return false;
    }
}

bool WorkstationUI::save_project_file(const std::filesystem::path& project_path, bool embed_stems) {
    if (!has_session_) return false;
    try {
        flush_pending_pitch_render();
        sync_ui_state_to_project();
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
        flush_pending_pitch_render();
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
        flush_pending_pitch_render();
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
    poll_async_pitch_render();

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
            const bool is_new_audio = (next_proj.session.workflow_stage == WorkflowStage::BeatSetup);
            if (is_new_audio) {
                next_proj.ui.guitar_capo_fret = 0;
            }
            const auto keep_path  = is_new_audio
                                        ? std::filesystem::path{}
                                        : current_project_path_;
            set_project(std::move(next_proj), keep_path);
            last_autosave_tp_ = {};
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
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) return;

    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        if (is_busy()) {
            cancel_active_job();
            return;
        }
        if (!selected_blob_ids_.empty() || selected_blob_id_ >= 0) {
            selected_blob_ids_.clear();
            selected_blob_id_ = -1;
        }
    }
    if (!has_session_) return;

    if (ImGui::IsKeyPressed(ImGuiKey_Space) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)) {
        audio_.toggle_play_pause();
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_A) &&
        view_stage_ == WorkflowStage::Studio &&
        project_.ui.show_bottom_rack &&
        project_.ui.bottom_tab == StudioBottomTab::PitchEditor) {
        const auto& blobs = project_.session.pitch_tracks[static_cast<size_t>(project_.ui.selected_stem)].blobs;
        selected_blob_ids_.clear();
        for (const auto& b : blobs) selected_blob_ids_.insert(b.id);
        if (!blobs.empty()) selected_blob_id_ = blobs.front().id;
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
    {
        const bool yt_disabled = !yt_dlp_status_.available || is_busy();
        const std::string yt_tip = yt_dlp_status_.available
                                       ? std::string("YouTube Download (via yt-dlp)")
                                       : yt_dlp_install_help_text();
        ImGui::BeginDisabled(yt_disabled);
        if (ui_icons::icon_button("##yt_dl_top", Icon::YouTube, yt_tip.c_str(), false, th.danger, ImVec2(30.0f, 30.0f))) {
            open_youtube_modal_next_ = true;
            yt_focus_input_next_     = true;
            yt_modal_error_.clear();
        }
        ImGui::EndDisabled();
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
                bool has_rof = pipeline_ && pipeline_->has_roformer();
                if (!has_rof && !models_dir_.empty()) {
                    has_rof = std::filesystem::is_regular_file(models_dir_ / "mel-band-roformer-vocal-f16.gguf");
                }
                if (!has_rof) {
                    try {
                        const auto md = discover_models_dir(models_dir_);
                        has_rof = std::filesystem::is_regular_file(md / "mel-band-roformer-vocal-f16.gguf");
                    } catch (...) {}
                }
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
        if (ui_icons::icon_button("##play", playing ? Icon::Pause : Icon::Play,
                                  playing ? "Pause (Space / Num Enter)" : "Play (Space / Num Enter)",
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

    // 5. Right-aligned Shared Navigation (Zoom, Fit, Follow Playhead, Beat-Grid Snap) + Master Gain + Theme
    const float right_w = has_session_ ? 346.0f : 38.0f;
    const float rx      = ImGui::GetWindowWidth() - right_w - 8.0f;
    if (rx > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 8.0f);

    if (has_session_) {
        if (ui_icons::icon_button("##tb_zout", Icon::ZoomOut, "Zoom Out (Mouse Wheel)", false, th.accent, ImVec2(26.0f, 28.0f))) {
            zoom_active_timeline(1.0f / 1.3f);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ui_icons::icon_button("##tb_zin", Icon::ZoomIn, "Zoom In (Mouse Wheel)", false, th.accent, ImVec2(26.0f, 28.0f))) {
            zoom_active_timeline(1.3f);
        }
        ImGui::SameLine(0.0f, 2.0f);
        if (ImGui::Button("Fit", ImVec2(30.0f, 28.0f))) {
            fit_active_timeline();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit entire song in timeline");

        ImGui::SameLine(0.0f, 4.0f);
        if (ui_icons::icon_button("##tb_fol", Icon::Follow,
                                  "Follow Playhead (automatically pauses while dragging markers)",
                                  follow_playhead_, th.accent, ImVec2(28.0f, 28.0f))) {
            follow_playhead_ = !follow_playhead_;
        }

        // Shared Beat-Grid Snap control (Off / Bar / Beat / 1/2 / 1/4)
        ImGui::SameLine(0.0f, 4.0f);
        static const char* kSnapShort[5] = {"Off", "Bar", "Beat", "1/2", "1/4"};
        const bool snap_on = (snap_grid_div_ != SnapGridDiv::Off);
        char snap_btn[24];
        std::snprintf(snap_btn, sizeof(snap_btn), "Snap:%s", kSnapShort[static_cast<int>(snap_grid_div_)]);
        ImGui::PushStyleColor(ImGuiCol_Button, snap_on ? th.accent : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, snap_on ? detail::lift(th.accent, 0.08f) : th.bg_button_hover);
        ImGui::PushStyleColor(ImGuiCol_Text, snap_on ? detail::contrast_ink(th.accent) : th.text_primary);
        if (ImGui::Button(snap_btn, ImVec2(72.0f, 28.0f))) {
            ImGui::OpenPopup("##SnapDivPop");
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Beat-Grid Snap for Loop, Trim, Duck & Pitch timing\n(Click to choose grid | Hold Alt while dragging to bypass)");
        }
        if (ImGui::BeginPopup("##SnapDivPop")) {
            ImGui::TextColored(th.accent, "Snap to Beat Grid");
            ImGui::Separator();
            static const char* kSnapFull[5] = {"Off (Free)", "Bar (Downbeats)", "Beat (1/1 Beat)", "Half Beat (1/2)", "Quarter Beat (1/4)"};
            for (int i = 0; i < 5; ++i) {
                if (ImGui::Selectable(kSnapFull[i], static_cast<int>(snap_grid_div_) == i)) {
                    snap_grid_div_ = static_cast<SnapGridDiv>(i);
                }
            }
            ImGui::EndPopup();
        }

        ImGui::SameLine(0.0f, 8.0f);
        char mst_lbl[24];
        std::snprintf(mst_lbl, sizeof(mst_lbl), "Out %.0f%%", project_.session.master.master_gain * 100.0f);
        if (daw_widgets::daw_fader("##mst_g", &project_.session.master.master_gain, 0.0f, 1.5f, 0.90f,
                                   ImVec2(88.0f, 28.0f), th.cta_green, mst_lbl)) {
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
    const float cw   = std::min(680.0f, av.x - 32.0f);
    const float ch   = std::min(416.0f, av.y - 32.0f);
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

    // Primary Open Audio + YouTube Download + Open Project buttons
    const float row_w = cw - 56.0f;
    const float btn_open_w = std::floor(row_w * 0.36f);
    const float btn_yt_w   = std::floor(row_w * 0.34f);
    const float btn_proj_w = std::max(120.0f, row_w - btn_open_w - btn_yt_w - 20.0f);

    ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.accent, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
    if (ImGui::Button("Open Audio File", ImVec2(btn_open_w, 38.0f))) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else { popup_mode_ = PathPopupMode::OpenAudio; open_popup_next_ = true; }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Open a local audio file (WAV / FLAC / MP3)");
    }
    ImGui::PopStyleColor(3);

    ImGui::SameLine(0.0f, 10.0f);
    {
        const bool yt_avail    = yt_dlp_status_.available;
        const bool yt_disabled = !yt_avail || is_busy();
        const ImVec4 yt_bg     = detail::mix_col(th.bg_button, th.danger, th.is_light ? 0.16f : 0.24f);
        const ImVec4 yt_hov    = detail::mix_col(th.bg_button_hover, th.danger, th.is_light ? 0.24f : 0.34f);
        ImGui::BeginDisabled(yt_disabled);
        ImGui::PushStyleColor(ImGuiCol_Button, yt_bg);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, yt_hov);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, detail::mix_col(th.bg_button_active, th.danger, 0.40f));
        if (ImGui::Button("##yt_download_hero", ImVec2(btn_yt_w, 38.0f))) {
            open_youtube_modal_next_ = true;
            yt_focus_input_next_     = true;
            yt_modal_error_.clear();
        }
        const ImVec2 bp0 = ImGui::GetItemRectMin();
        const ImVec2 bp1 = ImGui::GetItemRectMax();
        const char* yt_lbl = "YouTube Download";
        const ImVec2 ts    = ImGui::CalcTextSize(yt_lbl);
        constexpr float kIconSpan = 20.0f;
        const float content_w = kIconSpan + 6.0f + ts.x;
        const float start_x   = bp0.x + (bp1.x - bp0.x - content_w) * 0.5f;
        const float mid_y     = 0.5f * (bp0.y + bp1.y);
        const ImU32 icon_col  = ImGui::GetColorU32(yt_avail ? th.danger : th.text_disabled);
        const ImU32 text_col  = ImGui::GetColorU32(th.text_primary);
        ui_icons::draw_icon(dl, Icon::YouTube, ImVec2(start_x + 9.0f, mid_y), 8.2f, icon_col);
        dl->AddText(ImVec2(start_x + kIconSpan + 4.0f, mid_y - ts.y * 0.5f), text_col, yt_lbl);
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (yt_avail) {
                ImGui::SetTooltip("Download audio from a YouTube link using yt-dlp");
            } else {
                ImGui::SetTooltip("%s", yt_dlp_install_help_text().c_str());
            }
        }
    }

    ImGui::SameLine(0.0f, 10.0f);
    if (ImGui::Button("Open .stem Project", ImVec2(btn_proj_w, 38.0f))) {
        if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
        else { popup_mode_ = PathPopupMode::OpenProject; open_popup_next_ = true; }
    }

    ImGui::Spacing();
    ImGui::TextDisabled("Supports WAV / FLAC / MP3 — or drag & drop any song directly onto this window.");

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
    // Freeze auto-follow while dragging any marker or panning so the view NEVER jumps under the cursor!
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - beat_view_scroll_s_) * px_per_s;
        if (px < canvas_w * 0.05f || px > canvas_w * 0.92f) {
            beat_view_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing() && !is_any_timeline_drag_active()) {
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

    const float sx = time_to_x(sess.song_start_sec);
    const float ex = time_to_x(sess.song_end_sec);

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
            const float tol = in_ruler ? (is_p ? 11.0f : 9.0f) : (is_p ? 7.5f : 6.0f);
            if (dx <= tol && dx < best_dx) {
                best_dx = dx;
                best = {is_p ? BeatDragTarget::PivotMarker : BeatDragTarget::ShadowMarker, is_p ? piv_idx : bi, bt, static_cast<int>(bi + 1)};
            }
        }
        return best;
    };

    // Pre-register canvas hitbox? Wait: inspect mouse pos relative to canvas before drawing so hover highlights are immediate!
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool mouse_in_canvas =
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
        mp.x >= r_min.x && mp.x <= w_max.x && mp.y >= r_min.y && mp.y <= w_max.y;
    const BarHit hov_pre = (mouse_in_canvas && beat_drag_target_ == BeatDragTarget::None) ? hit_test(mp) : BarHit{};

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
        const bool is_hov =
            (is_piv && ((hov_pre.target == BeatDragTarget::PivotMarker && hov_pre.index == piv_idx) ||
                        (beat_drag_target_ == BeatDragTarget::PivotMarker && beat_drag_index_ == piv_idx))) ||
            (!is_piv && hov_pre.target == BeatDragTarget::ShadowMarker && hov_pre.index == bar_i);
        const float cy    = r_max.y - 11.0f;

        if (is_piv) {
            const auto& pv     = grid.bar_pivots[piv_idx];
            const ImVec4 pv_v  = (is_sel || is_hov) ? detail::lift(th.warning_gold, is_hov ? 0.22f : 0.12f) : th.warning_gold;
            const ImU32 line_c = detail::to_u32(pv_v, 1.0f);
            if (is_hov) {
                dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y), detail::to_u32(pv_v, 0.30f), 7.0f);
            }
            dl->AddLine(ImVec2(x, r_min.y + 18.0f), ImVec2(x, w_max.y), line_c, is_hov ? 3.0f : (is_sel ? 2.4f : 1.8f));
            const float dx_c = std::max(r_min.x + 7.5f, x);
            const float rad  = is_hov ? 8.0f : 6.5f;
            if (is_hov) {
                dl->AddCircle(ImVec2(dx_c, cy), rad + 3.0f, detail::to_u32(th.text_primary, 0.80f), 16, 1.6f);
            }
            dl->AddQuadFilled(ImVec2(dx_c, cy - rad), ImVec2(dx_c + rad - 0.5f, cy),
                              ImVec2(dx_c, cy + rad), ImVec2(dx_c - rad + 0.5f, cy), line_c);
            char p_lbl[48];
            std::snprintf(p_lbl, sizeof(p_lbl), "%zu (%.1f %d/%d)", bar_i + 1, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            dl->AddText(ImVec2(dx_c + rad + 4.0f, r_max.y - 19.0f), line_c, p_lbl);
        } else {
            const ImVec4 sh_v = is_hov ? detail::lift(th.shadow_bar, 0.25f) : th.shadow_bar;
            if (is_hov) {
                dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), detail::to_u32(sh_v, 0.25f), 6.0f);
            }
            dl->AddLine(ImVec2(x, r_min.y + 20.0f), ImVec2(x, w_max.y), detail::to_u32(sh_v, is_hov ? 0.96f : 0.56f), is_hov ? 2.2f : 1.2f);
            const float cr = is_hov ? 5.8f : 4.0f;
            dl->AddCircleFilled(ImVec2(x, cy), cr, detail::to_u32(is_hov ? sh_v : th.bg_ruler));
            dl->AddCircle(ImVec2(x, cy), cr, detail::to_u32(is_hov ? th.text_primary : sh_v, 0.95f), 14, is_hov ? 1.8f : 1.4f);
            char b_lbl[24];
            std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
            dl->AddText(ImVec2(x + cr + 3.0f, r_max.y - 18.0f), detail::to_u32(is_hov ? th.text_primary : th.text_secondary, 0.92f), b_lbl);
        }
    }

    auto draw_trim_flag = [&](float x, const char* lbl, ImVec4 col_v, bool align_left, bool is_hov) {
        const ImVec4 draw_v = is_hov ? detail::lift(col_v, 0.16f) : col_v;
        const ImU32 col     = detail::to_u32(draw_v, 1.0f);
        if (is_hov) {
            dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), detail::to_u32(draw_v, 0.30f), 7.5f);
        }
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, w_max.y), col, is_hov ? 3.2f : 2.3f);
        const float fw = 48.0f, fh = 18.0f;
        const float fx0 = align_left ? x : (x - fw);
        dl->AddRectFilled(ImVec2(fx0, r_min.y + 1.0f), ImVec2(fx0 + fw, r_min.y + 1.0f + fh), col, 3.5f);
        if (is_hov) {
            dl->AddRect(ImVec2(fx0, r_min.y + 1.0f), ImVec2(fx0 + fw, r_min.y + 1.0f + fh),
                        detail::to_u32(th.text_primary, 0.95f), 3.5f, 1.6f);
        }
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        dl->AddText(ImVec2(fx0 + (fw - ts.x) * 0.5f, r_min.y + 1.0f + (fh - ts.y) * 0.5f),
                    detail::to_u32(detail::contrast_ink(draw_v)), lbl);
    };
    const bool hov_start = (hov_pre.target == BeatDragTarget::StartMarker || beat_drag_target_ == BeatDragTarget::StartMarker);
    const bool hov_end   = (hov_pre.target == BeatDragTarget::EndMarker || beat_drag_target_ == BeatDragTarget::EndMarker);
    draw_trim_flag(sx, "START", th.cta_green, true, hov_start);
    draw_trim_flag(ex, "END", th.danger, false, hov_end);

    const float play_x = time_to_x(play_s);
    dl->AddLine(ImVec2(play_x, r_min.y), ImVec2(play_x, w_max.y), detail::to_u32(th.playhead, 0.95f), 1.9f);
    dl->AddTriangleFilled(ImVec2(play_x - 5.5f, r_max.y - 8.5f), ImVec2(play_x + 5.5f, r_max.y - 8.5f),
                          ImVec2(play_x, r_max.y + 1.0f), detail::to_u32(th.playhead, 1.0f));

    dl->PopClipRect();
    dl->AddRect(r_min, w_max, detail::to_u32(th.border), 4.0f);

    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##beat_canvas_hit", ImVec2(canvas_w, ruler_h + wave_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();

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

    if (hovered && beat_drag_target_ == BeatDragTarget::None) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            beat_view_scroll_s_ = std::clamp(beat_view_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }
        const BarHit hov = hit_test(mp);
        if (hov.target != BeatDragTarget::None) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (hov.target == BeatDragTarget::StartMarker) {
                ImGui::SetTooltip("START Trim Marker — drag to trim intro (Hold Alt to bypass Snap)");
            } else if (hov.target == BeatDragTarget::EndMarker) {
                ImGui::SetTooltip("END Trim Marker — drag to trim outro (Hold Alt to bypass Snap)");
            } else if (hov.target == BeatDragTarget::PivotMarker && hov.index < grid.bar_pivots.size()) {
                const auto& pv = grid.bar_pivots[hov.index];
                ImGui::SetTooltip("Bar %d Pivot (%.2f BPM, %d/%d)\nClick to select | Drag to shift | Right-click for menu",
                                  hov.bar_num, pv.bpm, pv.beats_per_bar, pv.beat_unit);
            } else if (hov.target == BeatDragTarget::ShadowMarker) {
                ImGui::SetTooltip("Shadow Bar %d — drag to fine-tune Pivot BPM | Double-click to promote to Pivot", hov.bar_num);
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
            selected_pivot_index_ = static_cast<int>(add_or_promote_bar_pivot(grid, hov.time_sec, src_dur, sess.dynamic_tempo));
            notify_grid_edited();
            record_beat_edit("Convert Shadow to Pivot", before);
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov.target == BeatDragTarget::StartMarker || hov.target == BeatDragTarget::EndMarker) {
                beat_drag_target_   = hov.target;
                beat_drag_start_mx_ = mp.x;
                beat_drag_orig_time_= hov.time_sec;
                beat_drag_moved_    = false;
                beat_drag_before_   = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::PivotMarker) {
                beat_drag_target_     = BeatDragTarget::PivotMarker;
                beat_drag_index_      = hov.index;
                beat_drag_start_mx_   = mp.x;
                beat_drag_orig_time_  = hov.time_sec;
                beat_drag_moved_      = false;
                selected_pivot_index_ = static_cast<int>(hov.index);
                beat_drag_before_     = capture_beat_snapshot();
            } else if (hov.target == BeatDragTarget::ShadowMarker) {
                size_t owner_pi = 0; int bar_k = 0;
                if (find_shadow_owner_pivot(grid, hov.time_sec, owner_pi, bar_k)) {
                    beat_drag_before_       = capture_beat_snapshot();
                    beat_drag_target_       = BeatDragTarget::ShadowMarker;
                    beat_drag_index_        = owner_pi;
                    shadow_drag_bar_offset_ = bar_k;
                    beat_drag_start_mx_     = mp.x;
                    beat_drag_orig_time_    = hov.time_sec;
                    beat_drag_moved_        = false;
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
            sess.song_start_sec = std::clamp(snap_time_to_grid(beat_ctx_time_s_, grid, src_dur, io.KeyAlt),
                                             0.0, std::max(0.0, sess.song_end_sec - 0.5));
            notify_grid_edited();
            record_beat_edit("Set START Marker", before);
        }
        if (ImGui::MenuItem("Set END Here")) {
            const auto before = capture_beat_snapshot();
            sess.song_end_sec = std::clamp(snap_time_to_grid(beat_ctx_time_s_, grid, src_dur, io.KeyAlt),
                                           std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
            notify_grid_edited();
            record_beat_edit("Set END Marker", before);
        }
        ImGui::EndPopup();
    }

    // Pure delta-based drag with 3px deadzone — single clicking NEVER moves a marker!
    if (beat_drag_target_ != BeatDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        const float dx_px = mp.x - beat_drag_start_mx_;
        if (!beat_drag_moved_ && std::abs(dx_px) >= 3.0f) {
            beat_drag_moved_ = true;
        }
        if (beat_drag_moved_) {
            const double raw_t = std::clamp(beat_drag_orig_time_ + static_cast<double>(dx_px) / px_per_s, 0.0, src_dur);
            if (beat_drag_target_ == BeatDragTarget::StartMarker) {
                const double st = snap_time_to_grid(raw_t, grid, src_dur, io.KeyAlt);
                sess.song_start_sec = std::clamp(st, 0.0, std::max(0.0, sess.song_end_sec - 0.5));
                notify_grid_edited();
                char cb[24]; format_short_clock(sess.song_start_sec, cb, sizeof(cb));
                ImGui::SetTooltip("START: %s", cb);
            } else if (beat_drag_target_ == BeatDragTarget::EndMarker) {
                const double et = snap_time_to_grid(raw_t, grid, src_dur, io.KeyAlt);
                sess.song_end_sec = std::clamp(et, std::min(src_dur, sess.song_start_sec + 0.5), src_dur);
                notify_grid_edited();
                char cb[24]; format_short_clock(sess.song_end_sec, cb, sizeof(cb));
                ImGui::SetTooltip("END: %s", cb);
            } else if (beat_drag_target_ == BeatDragTarget::PivotMarker) {
                move_bar_pivot(grid, beat_drag_index_, raw_t, src_dur, sess.dynamic_tempo);
                notify_grid_edited();
                char cb[24]; format_short_clock(raw_t, cb, sizeof(cb));
                ImGui::SetTooltip("Pivot P%zu: %s (%+.3fs)", beat_drag_index_ + 1, cb, raw_t - beat_drag_orig_time_);
            } else if (beat_drag_target_ == BeatDragTarget::ShadowMarker) {
                adjust_pivot_bpm_from_shadow(grid, beat_drag_index_, shadow_drag_bar_offset_, raw_t, src_dur, sess.dynamic_tempo);
                notify_grid_edited();
                if (beat_drag_index_ < grid.bar_pivots.size()) {
                    ImGui::SetTooltip("Pivot P%zu BPM: %.2f", beat_drag_index_ + 1, grid.bar_pivots[beat_drag_index_].bpm);
                }
            }
        }
    } else if (beat_drag_target_ != BeatDragTarget::None) {
        if (beat_drag_moved_) {
            record_beat_edit("Edit Beat Grid", beat_drag_before_);
        }
        beat_drag_target_ = BeatDragTarget::None;
        beat_drag_moved_  = false;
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

    ImGui::BeginDisabled(!history_.can_undo());
    if (ui_icons::icon_button("##st_undo", Icon::Undo, "Undo (Ctrl+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.undo(sess)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 2.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ui_icons::icon_button("##st_redo", Icon::Redo, "Redo (Ctrl+Shift+Z)", false, th.accent, ImVec2(24.0f, 24.0f))) {
        if (history_.redo(sess)) apply_undo_redo_sync();
    }
    ImGui::EndDisabled();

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

    // Right-aligned Show Silent Stems & Bottom Rack toggle (Zoom, Fit, Follow & Snap live in shared Top Bar)
    const float rx = ImGui::GetWindowWidth() - 148.0f;
    if (rx > ImGui::GetCursorPosX() + 6.0f) ImGui::SameLine(rx);
    else ImGui::SameLine(0.0f, 8.0f);

    ImGui::Checkbox("All", &project_.ui.show_silent_stems);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show silent/inactive stems");
    ImGui::SameLine(0.0f, 8.0f);
    if (ImGui::Button(project_.ui.show_bottom_rack ? "Hide Lab" : "Show Lab", ImVec2(76.0f, 24.0f))) {
        project_.ui.show_bottom_rack = !project_.ui.show_bottom_rack;
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // Compute vertical split between Stem Track List and Resizable Bottom Lab Rack
    const float total_h = ImGui::GetContentRegionAvail().y;
    float rack_h = 0.0f;
    if (project_.ui.show_bottom_rack) {
        project_.ui.bottom_rack_height = std::clamp(project_.ui.bottom_rack_height, 180.0f, std::max(200.0f, total_h - 140.0f));
        rack_h = project_.ui.bottom_rack_height;
    }
    const float tracks_h = std::max(120.0f, total_h - (project_.ui.show_bottom_rack ? (rack_h + 7.0f) : 0.0f));

    // 2. Stem Tracks Timeline & Mixer Strip
    ImGui::BeginChild("##StemTracksArea", ImVec2(0.0f, tracks_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);

    const float header_w   = kStudioHeaderW;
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
    // Freeze Follow Playhead while any interactive drag is active so timeline never jumps under mouse!
    if (snap_scroll_to_playhead_) {
        const float px = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (px < wave_w * 0.05f || px > wave_w * 0.92f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (wave_w * 0.20f) / px_per_s));
        }
    } else if (follow_playhead_ && audio_.is_playing() && !is_any_timeline_drag_active()) {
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
    // Record exact horizontal timeline bounds so bottom Pitch Editor & Spectrogram align pixel-for-pixel!
    studio_timeline_x0_    = r_min.x;
    studio_timeline_w_     = wave_w;

    auto time_to_x = [&](double t) -> float { return r_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - r_min.x) / px_per_s; };

    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool no_pop = !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);

    const float lx0 = time_to_x(project_.ui.loop_start_sec);
    const float lx1 = time_to_x(project_.ui.loop_end_sec);
    const bool in_ruler_pre = no_pop && mp.x >= r_min.x && mp.x <= r_max.x && mp.y >= r_min.y && mp.y <= r_max.y;
    const bool hov_l_start  = (loop_drag_target_ == LoopDragTarget::LoopStart) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && std::abs(mp.x - lx0) <= 9.0f);
    const bool hov_l_end    = (loop_drag_target_ == LoopDragTarget::LoopEnd) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && !hov_l_start && std::abs(mp.x - lx1) <= 9.0f);
    const bool hov_l_bar    = (loop_drag_target_ == LoopDragTarget::LoopMove) ||
                              (in_ruler_pre && loop_drag_target_ == LoopDragTarget::None && !hov_l_start && !hov_l_end &&
                               mp.y <= r_min.y + 12.0f && mp.x > lx0 + 9.0f && mp.x < lx1 - 9.0f);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(area_p0, ImVec2(r_min.x - 2.0f, r_max.y), detail::to_u32(th.bg_ruler));
    dl->AddText(ImVec2(area_p0.x + 8.0f, area_p0.y + 6.0f), detail::to_u32(th.text_secondary), "STEM MIXER (M/S  Gain  Pan  EQ)");
    dl->AddRectFilled(r_min, r_max, detail::to_u32(th.bg_ruler));
    dl->PushClipRect(r_min, r_max, true);

    const auto& bg = sess.active_beat_grid();
    for (double bt : bg.beats_sec) {
        if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, r_max.y - 5.0f), ImVec2(x, r_max.y), detail::to_u32(th.grid_beat, 0.70f), 1.0f);
    }
    for (size_t bi = 0; bi < bg.downbeats_sec.size(); ++bi) {
        const double bt = bg.downbeats_sec[bi];
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, r_max.y), detail::to_u32(th.grid_bar, 0.85f), 1.0f);
        char bl[24];
        std::snprintf(bl, sizeof(bl), "%zu", bi + 1);
        dl->AddText(ImVec2(x + 4.0f, r_min.y + 6.0f), detail::to_u32(th.text_secondary), bl);
    }

    // Loop bar highlight + Loop Start / End draggable handles with clear hover highlights
    if (project_.ui.loop_enabled || hov_l_bar || hov_l_start || hov_l_end) {
        const float alpha = hov_l_bar ? 0.42f : (project_.ui.loop_enabled ? 0.28f : 0.14f);
        dl->AddRectFilled(ImVec2(lx0, r_min.y), ImVec2(lx1, r_max.y), detail::to_u32(th.accent, alpha));
        dl->AddLine(ImVec2(lx0, r_min.y + 1.0f), ImVec2(lx1, r_min.y + 1.0f),
                    detail::to_u32(hov_l_bar ? th.text_primary : th.accent, 0.90f), hov_l_bar ? 2.5f : 1.5f);
    }
    {
        const ImVec4 c0 = hov_l_start ? detail::lift(th.accent, 0.20f) : (project_.ui.loop_enabled ? th.accent : th.text_disabled);
        const ImVec4 c1 = hov_l_end   ? detail::lift(th.accent, 0.20f) : (project_.ui.loop_enabled ? th.accent : th.text_disabled);
        const float sz0 = hov_l_start ? 11.0f : 8.5f;
        const float sz1 = hov_l_end   ? 11.0f : 8.5f;
        dl->AddLine(ImVec2(lx0, r_min.y), ImVec2(lx0, r_max.y), detail::to_u32(c0, hov_l_start ? 1.0f : 0.85f), hov_l_start ? 2.6f : 1.6f);
        dl->AddTriangleFilled(ImVec2(lx0, r_min.y), ImVec2(lx0 + sz0, r_min.y), ImVec2(lx0, r_min.y + sz0 + 1.5f), detail::to_u32(c0));
        dl->AddLine(ImVec2(lx1, r_min.y), ImVec2(lx1, r_max.y), detail::to_u32(c1, hov_l_end ? 1.0f : 0.85f), hov_l_end ? 2.6f : 1.6f);
        dl->AddTriangleFilled(ImVec2(lx1, r_min.y), ImVec2(lx1 - sz1, r_min.y), ImVec2(lx1, r_min.y + sz1 + 1.5f), detail::to_u32(c1));
    }

    const float px_play = time_to_x(play_s);
    dl->AddTriangleFilled(ImVec2(px_play - 5.0f, r_max.y - 8.0f), ImVec2(px_play + 5.0f, r_max.y - 8.0f),
                          ImVec2(px_play, r_max.y), detail::to_u32(th.playhead));
    dl->PopClipRect();

    // Ruler interaction (zoom, seek, delta-drag & beat-snap loop start/end/bar)
    ImGui::SetCursorScreenPos(r_min);
    ImGui::InvisibleButton("##studio_ruler_hit", ImVec2(wave_w, ruler_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    if (ImGui::IsItemHovered()) {
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
            project_.ui.timeline_px_per_sec = new_px;
            const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
            timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }

        if (hov_l_start) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::SetTooltip("Loop Start — drag to adjust (Alt bypasses Snap)");
        } else if (hov_l_end) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::SetTooltip("Loop End — drag to adjust (Alt bypasses Snap)");
        } else if (hov_l_bar) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("Loop Region — drag to slide whole loop (Alt bypasses Snap)");
        }

        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov_l_start || hov_l_end || hov_l_bar) {
                loop_drag_target_   = hov_l_start ? LoopDragTarget::LoopStart
                                                  : (hov_l_end ? LoopDragTarget::LoopEnd : LoopDragTarget::LoopMove);
                loop_drag_start_mx_ = mp.x;
                loop_drag_orig_t0_  = project_.ui.loop_start_sec;
                loop_drag_orig_t1_  = project_.ui.loop_end_sec;
                loop_drag_moved_    = false;
            } else {
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
            }
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            loop_ctx_time_s_ = snap_time_to_grid(std::clamp(x_to_time(mp.x), 0.0, dur), bg, dur, io.KeyAlt);
            ImGui::OpenPopup("##LoopRulerCtx");
        }
    }
    if (loop_drag_target_ != LoopDragTarget::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImGui::SetMouseCursor(loop_drag_target_ == LoopDragTarget::LoopMove ? ImGuiMouseCursor_Hand : ImGuiMouseCursor_ResizeEW);
        const float dx_px = mp.x - loop_drag_start_mx_;
        if (!loop_drag_moved_ && std::abs(dx_px) >= 3.0f) loop_drag_moved_ = true;
        if (loop_drag_moved_) {
            const double dt = static_cast<double>(dx_px) / px_per_s;
            if (loop_drag_target_ == LoopDragTarget::LoopStart) {
                const double t = snap_time_to_grid(loop_drag_orig_t0_ + dt, bg, dur, io.KeyAlt);
                project_.ui.loop_start_sec = std::clamp(t, 0.0, std::max(0.0, project_.ui.loop_end_sec - 0.1));
            } else if (loop_drag_target_ == LoopDragTarget::LoopEnd) {
                const double t = snap_time_to_grid(loop_drag_orig_t1_ + dt, bg, dur, io.KeyAlt);
                project_.ui.loop_end_sec = std::clamp(t, std::min(dur, project_.ui.loop_start_sec + 0.1), dur);
            } else {
                const double span = std::max(0.1, loop_drag_orig_t1_ - loop_drag_orig_t0_);
                double nt0 = snap_time_to_grid(loop_drag_orig_t0_ + dt, bg, std::max(0.0, dur - span), io.KeyAlt);
                nt0        = std::clamp(nt0, 0.0, std::max(0.0, dur - span));
                project_.ui.loop_start_sec = nt0;
                project_.ui.loop_end_sec   = std::min(dur, nt0 + span);
            }
            audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            char b0[24], b1[24];
            format_short_clock(project_.ui.loop_start_sec, b0, sizeof(b0));
            format_short_clock(project_.ui.loop_end_sec, b1, sizeof(b1));
            ImGui::SetTooltip("Loop: %s – %s", b0, b1);
        }
    } else if (loop_drag_target_ != LoopDragTarget::None) {
        loop_drag_target_ = LoopDragTarget::None;
        loop_drag_moved_  = false;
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

    // Section Banner + Timeline Chord Label Lane + Guitar Chords Diagram Lane directly below bar ruler!
    float lanes_h = 0.0f;
    const int transpose_i = static_cast<int>(std::lround(sess.master.transpose_semitones));
    project_.ui.guitar_capo_fret = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
    project_.ui.guitar_tuning    = std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1);
    const int capo_fret          = project_.ui.guitar_capo_fret;
    const auto gtr_tuning        = static_cast<GuitarTuning>(project_.ui.guitar_tuning);
    const auto& tuning_spec      = guitar_tuning_spec(gtr_tuning);
    const int guitar_tr          = transpose_i - capo_fret;
    const int shape_lbl_tr       = guitar_tr + tuning_spec.shape_offset;

    // Keep whole-song Capo Suggestion cached (recomputed only on harmony/transpose/tuning change)
    if (sess.harmony.analyzed && !sess.harmony.chords.empty()) {
        if (capo_sugg_dirty_ ||
            cached_capo_tr_ != transpose_i ||
            cached_capo_chords_n_ != sess.harmony.chords.size() ||
            cached_capo_key_pc_ != sess.harmony.key.tonic_pc ||
            cached_capo_key_mode_ != static_cast<int>(sess.harmony.key.mode) ||
            cached_capo_tuning_ != project_.ui.guitar_tuning) {
            cached_capo_sugg_     = suggest_guitar_capo(sess.harmony, transpose_i, 7, gtr_tuning);
            cached_capo_tr_       = transpose_i;
            cached_capo_chords_n_ = sess.harmony.chords.size();
            cached_capo_key_pc_   = sess.harmony.key.tonic_pc;
            cached_capo_key_mode_ = static_cast<int>(sess.harmony.key.mode);
            cached_capo_tuning_   = project_.ui.guitar_tuning;
            capo_sugg_dirty_      = false;
        }
    }

    if (sess.harmony.analyzed && (!sess.harmony.sections.empty() || !sess.harmony.chords.empty())) {
        const float sec_h = sess.harmony.sections.empty() ? 0.0f : 20.0f;
        const float ch_h  = sess.harmony.chords.empty() ? 0.0f : 22.0f;
        const float gtr_h = (!sess.harmony.chords.empty() && project_.ui.show_guitar_chords_track) ? 68.0f : 0.0f;
        lanes_h = sec_h + ch_h + gtr_h;

        const ImVec2 l0(r_min.x, r_max.y);
        const ImVec2 l1(r_max.x, r_max.y + lanes_h);

        // Left lane header panel (Sections + Chords + Guitar Capo controls)
        dl->AddRectFilled(ImVec2(area_p0.x, r_max.y), ImVec2(r_min.x - 2.0f, l1.y), detail::to_u32(th.bg_panel));
        if (sec_h > 0.0f) {
            dl->AddText(ImVec2(area_p0.x + 10.0f, r_max.y + 3.0f), detail::to_u32(th.text_disabled), "SECTIONS (dbl-click = loop)");
        }
        if (ch_h > 0.0f) {
            const float ch_hdr_y = r_max.y + sec_h;
            dl->AddText(ImVec2(area_p0.x + 10.0f, ch_hdr_y + 3.0f), detail::to_u32(th.accent),
                        ("CHORDS  (" + sess.harmony.key.label(transpose_i) + ")").c_str());
            // Compact Guitar Track show/hide toggle on right edge of CHORDS header
            ImGui::SetCursorScreenPos(ImVec2(r_min.x - 42.0f, ch_hdr_y + 2.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, project_.ui.show_guitar_chords_track ? th.cta_green : th.bg_button);
            ImGui::PushStyleColor(ImGuiCol_Text, project_.ui.show_guitar_chords_track ? detail::contrast_ink(th.cta_green) : th.text_secondary);
            if (ImGui::Button("Gtr##tog_gtr_lane", ImVec2(34.0f, 18.0f))) {
                project_.ui.show_guitar_chords_track = !project_.ui.show_guitar_chords_track;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show / hide Guitar Chords & Capo track below Chords lane");
            ImGui::PopStyleColor(2);
            ImGui::PopStyleVar();
        }
        if (gtr_h > 0.0f) {
            const float g_hdr_y = r_max.y + sec_h + ch_h;
            dl->AddLine(ImVec2(area_p0.x + 4.0f, g_hdr_y), ImVec2(r_min.x - 6.0f, g_hdr_y), detail::to_u32(th.border_subtle, 0.8f), 1.0f);
            dl->AddText(ImVec2(area_p0.x + 10.0f, g_hdr_y + 6.0f), detail::to_u32(th.cta_green), "GUITAR");

            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 2.0f));

            // Row 1: Tuning selector + Capo selector side by side
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 60.0f, g_hdr_y + 3.0f));
            ImGui::SetNextItemWidth(104.0f);
            const bool alt_tuning = (gtr_tuning != GuitarTuning::Standard);
            if (alt_tuning) ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::mix_col(th.bg_input, th.cta_green, 0.24f));
            if (ImGui::BeginCombo("##gtr_tuning_top", tuning_spec.short_name)) {
                for (int ti = 0; ti < kNumGuitarTunings; ++ti) {
                    const auto& ts  = guitar_tuning_spec(static_cast<GuitarTuning>(ti));
                    const bool is_s = (project_.ui.guitar_tuning == ti);
                    if (ImGui::Selectable(ts.display_name, is_s)) {
                        project_.ui.guitar_tuning = ti;
                        capo_sugg_dirty_          = true;
                    }
                    if (is_s) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            if (alt_tuning) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Guitar Tuning: %s\nAdjusts chord diagrams, string labels & capo suggestions",
                                  tuning_spec.display_name);
            }

            static const char* kCapoLabels[12] = {
                "Capo Off", "Capo 1", "Capo 2", "Capo 3", "Capo 4", "Capo 5",
                "Capo 6", "Capo 7", "Capo 8", "Capo 9", "Capo 10", "Capo 11"};
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 168.0f, g_hdr_y + 3.0f));
            ImGui::SetNextItemWidth(86.0f);
            if (capo_fret > 0) ImGui::PushStyleColor(ImGuiCol_FrameBg, detail::mix_col(th.bg_input, th.warning_gold, 0.25f));
            if (ImGui::Combo("##gtr_capo_top", &project_.ui.guitar_capo_fret, kCapoLabels, 12)) {
                project_.ui.guitar_capo_fret = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
            }
            if (capo_fret > 0) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Guitar Capo fret (0..11) — adjusts all guitar chord shapes & diagrams below");
            }

            auto compact_key_str = [&](int shift_semi) -> std::string {
                const int pc = ((sess.harmony.key.tonic_pc + shift_semi) % 12 + 12) % 12;
                const char* m = "Maj";
                switch (sess.harmony.key.mode) {
                    case ScaleMode::Ionian:        m = " Maj";   break;
                    case ScaleMode::Aeolian:       m = "m";      break;
                    case ScaleMode::Dorian:        m = " Dor";   break;
                    case ScaleMode::Mixolydian:    m = " Mix";   break;
                    case ScaleMode::Phrygian:      m = " Phr";   break;
                    case ScaleMode::Lydian:        m = " Lyd";   break;
                    case ScaleMode::HarmonicMinor: m = " H.Min"; break;
                    case ScaleMode::Chromatic:     m = " Chr";   break;
                }
                return std::string(pitch_class_name(pc)) + m;
            };

            // Row 2: Played key readout + quick Off button OR one-click Capo Suggestion pill!
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 10.0f, g_hdr_y + 27.0f));
            if (capo_fret > 0) {
                ImGui::TextColored(th.warning_gold, "Plays in %s (-%dst)",
                                   compact_key_str(shape_lbl_tr).c_str(), capo_fret);
                ImGui::SetCursorScreenPos(ImVec2(r_min.x - 42.0f, g_hdr_y + 26.0f));
                if (ImGui::Button("Off##clr_capo_top", ImVec2(34.0f, 18.0f))) {
                    project_.ui.guitar_capo_fret = 0;
                }
            } else if (cached_capo_sugg_.recommended) {
                char sbtn[96];
                const std::string skey = compact_key_str(transpose_i - cached_capo_sugg_.capo_fret + tuning_spec.shape_offset);
                std::snprintf(sbtn, sizeof(sbtn), "Try Capo %d (%s, %d%% open)##apply_capo_sugg",
                              cached_capo_sugg_.capo_fret, skey.c_str(),
                              cached_capo_sugg_.open_pct_at_capo);
                const ImVec4 pill_bg  = detail::mix_col(th.bg_button, th.warning_gold, th.is_light ? 0.36f : 0.28f);
                const ImVec4 pill_hov = detail::mix_col(th.bg_button_hover, th.warning_gold, th.is_light ? 0.50f : 0.44f);
                const ImVec4 pill_fg  = th.is_light ? detail::contrast_ink(pill_bg) : th.warning_gold;
                ImGui::PushStyleColor(ImGuiCol_Button, pill_bg);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pill_hov);
                ImGui::PushStyleColor(ImGuiCol_Text, pill_fg);
                if (ImGui::Button(sbtn, ImVec2(header_w - 22.0f, 19.0f))) {
                    project_.ui.guitar_capo_fret = cached_capo_sugg_.capo_fret;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Suggested for %s: plays in %s, raising open/easy chords from %d%% to %d%%!\nClick to apply Capo %d.",
                                      tuning_spec.short_name,
                                      cached_capo_sugg_.played_key_label.c_str(),
                                      cached_capo_sugg_.open_pct_at_0, cached_capo_sugg_.open_pct_at_capo,
                                      cached_capo_sugg_.capo_fret);
                }
                ImGui::PopStyleColor(3);
            } else {
                ImGui::TextDisabled("No capo needed (%d%% open)", cached_capo_sugg_.open_pct_at_0);
            }

            // Row 3: Secondary suggestion shortcut OR active tuning open-string readout
            ImGui::SetCursorScreenPos(ImVec2(area_p0.x + 10.0f, g_hdr_y + 48.0f));
            if (capo_fret > 0 && cached_capo_sugg_.recommended && capo_fret != cached_capo_sugg_.capo_fret) {
                char alt_btn[64];
                const std::string skey = compact_key_str(transpose_i - cached_capo_sugg_.capo_fret + tuning_spec.shape_offset);
                std::snprintf(alt_btn, sizeof(alt_btn), "Suggested: Capo %d (%s)##apply_capo_alt",
                              cached_capo_sugg_.capo_fret, skey.c_str());
                if (ImGui::SmallButton(alt_btn)) {
                    project_.ui.guitar_capo_fret = cached_capo_sugg_.capo_fret;
                }
            } else if (alt_tuning) {
                ImGui::TextColored(th.cta_green, "%s", tuning_spec.notes_label);
                if (capo_fret > 0) {
                    ImGui::SameLine(0.0f, 8.0f);
                    ImGui::TextDisabled("| Capo %d", capo_fret);
                }
            } else if (capo_fret > 0) {
                ImGui::TextDisabled("%s  |  Capo %d", tuning_spec.notes_label, capo_fret);
            } else {
                ImGui::TextDisabled("%s  |  Dbl-click=loop", tuning_spec.notes_label);
            }
            ImGui::PopStyleVar();
        }

        dl->AddRectFilled(l0, l1, detail::to_u32(th.bg_canvas));
        dl->PushClipRect(l0, l1, true);

        // Draw Song Sections with hover highlights
        const bool in_lanes_pre = no_pop && mp.x >= l0.x && mp.x <= l1.x && mp.y >= l0.y && mp.y <= l1.y;
        const double hov_lane_t = in_lanes_pre ? std::clamp(x_to_time(mp.x), 0.0, dur) : -1.0;
        static const ImVec4 kSecCols[6] = {
            detail::rgb(86, 148, 224), detail::rgb(78, 186, 142), detail::rgb(232, 134, 72),
            detail::rgb(176, 118, 232), detail::rgb(224, 178, 66), detail::rgb(122, 136, 158)
        };
        if (sec_h > 0.0f) {
            const bool in_sec_row = in_lanes_pre && mp.y < l0.y + sec_h;
            for (const auto& sec : sess.harmony.sections) {
                const float x0 = std::max(l0.x, time_to_x(sec.start_sec));
                const float x1 = std::min(l1.x, time_to_x(sec.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const bool hov = in_sec_row && hov_lane_t >= sec.start_sec && hov_lane_t < sec.end_sec;
                const ImVec4 c = kSecCols[static_cast<size_t>(std::abs(sec.color_idx) % 6)];
                dl->AddRectFilled(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f),
                                  detail::to_u32(hov ? detail::lift(c, 0.12f) : c, hov ? 0.56f : 0.32f), 3.0f);
                dl->AddRect(ImVec2(x0 + 1.0f, l0.y + 1.0f), ImVec2(x1 - 1.0f, l0.y + sec_h - 1.0f),
                            detail::to_u32(hov ? th.text_primary : c, hov ? 0.95f : 0.78f), 3.0f, hov ? 1.6f : 1.0f);
                if (x1 - x0 > 32.0f) {
                    dl->AddText(ImVec2(x0 + 6.0f, l0.y + 3.0f), detail::to_u32(th.text_primary), sec.label.c_str());
                }
            }
        }

        // Draw Beat-Synced Chords label lane + Guitar Chord Diagrams lane directly below!
        if (ch_h > 0.0f) {
            const float cy0 = l0.y + sec_h;
            const float cy1 = cy0 + ch_h;
            const float gy0 = cy1;
            const float gy1 = gy0 + gtr_h;
            const bool in_ch_or_gtr = in_lanes_pre && mp.y >= cy0 && mp.y <= gy1;
            const int key_t         = sess.harmony.key.tonic_pc;
            auto top_roman = [&](const ChordEvent& ch) -> std::string {
                if (ch.root_pc < 0) return "";
                static const char* kMajDeg[12] = {"I","bII","II","bIII","III","IV","#IV","V","bVI","VI","bVII","VII"};
                static const char* kMinDeg[12] = {"i","bii","ii","biii","iii","iv","#iv","v","bvi","vi","bvii","vii"};
                const int rel = ((ch.root_pc - key_t) % 12 + 12) % 12;
                const bool is_min = (!ch.quality.empty() && (ch.quality[0] == 'm' && ch.quality.rfind("maj", 0) != 0)) ||
                                    ch.quality == "dim";
                return std::string(is_min ? kMinDeg[rel] : kMajDeg[rel]) + (ch.quality == "dim" ? "o" : "");
            };
            auto top_tint = [&](const ChordEvent& ch) -> ImVec4 {
                if (ch.root_pc < 0) return th.bg_panel;
                const int rel = ((ch.root_pc - key_t) % 12 + 12) % 12;
                if (rel == 0) return detail::mix_col(th.bg_header, th.accent, 0.24f);
                if (rel == 5 || rel == 2) return detail::mix_col(th.bg_header, th.cta_green, 0.20f);
                if (rel == 7 || rel == 11) return detail::mix_col(th.bg_header, th.warning_gold, 0.20f);
                if (rel == 9 || rel == 4) return detail::mix_col(th.bg_header, detail::rgb(168, 124, 224), 0.18f);
                return detail::mix_col(th.bg_header, detail::rgb(220, 126, 98), 0.16f);
            };

            // Subtle bar grid separators inside Guitar track
            if (gtr_h > 0.0f) {
                for (double bt : bg.downbeats_sec) {
                    if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
                    const float bx = time_to_x(bt);
                    dl->AddLine(ImVec2(bx, gy0), ImVec2(bx, gy1), detail::to_u32(th.grid_bar, 0.35f), 1.0f);
                }
            }

            for (const auto& ch : sess.harmony.chords) {
                const float x0 = std::max(l0.x, time_to_x(ch.start_sec));
                const float x1 = std::min(l1.x, time_to_x(ch.end_sec));
                if (x1 <= x0 + 2.0f) continue;
                const float cw  = x1 - x0;
                const bool cur  = (play_s >= ch.start_sec && play_s < ch.end_sec);
                const bool hov  = in_ch_or_gtr && hov_lane_t >= ch.start_sec && hov_lane_t < ch.end_sec;
                const ImVec4 base_c = cur ? th.accent : top_tint(ch);
                const ImVec4 bgc    = hov ? detail::lift(base_c, 0.12f) : base_c;
                const ImVec2 p0(x0 + 1.0f, cy0 + 1.0f);
                const ImVec2 p1(x1 - 1.0f, cy1 - 1.0f);
                dl->AddRectFilled(p0, p1, detail::to_u32(bgc, (cur || hov) ? 0.96f : 0.92f), 3.0f);
                dl->AddRect(p0, p1,
                            detail::to_u32(hov ? th.text_primary : (cur ? th.warning_gold : th.border), 0.92f),
                            3.0f, (cur || hov) ? 1.6f : 1.0f);
                if (cw >= 14.0f) {
                    const std::string lbl = ch.label(transpose_i);
                    const ImU32 txt_col   = detail::to_u32(cur ? detail::contrast_ink(th.accent) : th.text_primary);
                    dl->PushClipRect(ImVec2(p0.x + 2.0f, p0.y), ImVec2(p1.x - 2.0f, p1.y), true);
                    dl->AddText(ImVec2(x0 + 5.0f, cy0 + 3.0f), txt_col, lbl.c_str());
                    if (cw >= 68.0f && ch.root_pc >= 0) {
                        const std::string rn = top_roman(ch);
                        const float rw = ImGui::CalcTextSize(rn.c_str()).x;
                        if (ImGui::CalcTextSize(lbl.c_str()).x + rw + 14.0f < cw) {
                            dl->AddText(ImVec2(p1.x - rw - 5.0f, cy0 + 3.0f),
                                        detail::to_u32(cur ? detail::contrast_ink(th.accent) : th.text_secondary, 0.85f),
                                        rn.c_str());
                        }
                    }
                    dl->PopClipRect();
                }

                // Guitar Chord Diagram directly beneath this chord label!
                if (gtr_h > 0.0f) {
                    const ImVec2 gp0(x0 + 1.0f, gy0 + 1.5f);
                    const ImVec2 gp1(x1 - 1.0f, gy1 - 1.5f);
                    const ImVec4 gbg = cur ? detail::mix_col(th.bg_header, th.accent, 0.24f)
                                           : (hov ? detail::lift(th.bg_header, 0.08f) : th.bg_header);
                    dl->AddRectFilled(gp0, gp1, detail::to_u32(gbg, 0.94f), 3.0f);
                    dl->AddRect(gp0, gp1,
                                detail::to_u32(hov ? th.text_primary : (cur ? th.warning_gold : th.border_subtle), (cur || hov) ? 0.96f : 0.78f),
                                3.0f, (cur || hov) ? 1.5f : 1.0f);

                    dl->PushClipRect(ImVec2(gp0.x + 1.5f, gp0.y + 1.0f), ImVec2(gp1.x - 1.5f, gp1.y - 1.0f), true);
                    const float in_w = gp1.x - gp0.x;
                    if (ch.root_pc < 0) {
                        if (in_w >= 18.0f) {
                            dl->AddText(ImVec2(gp0.x + (in_w - 8.0f) * 0.5f, gy0 + 25.0f), detail::to_u32(th.text_disabled), "N");
                        }
                    } else {
                        const auto frets = guitar_voicing_for_chord(ch, guitar_tr, gtr_tuning);
                        const std::string played_lbl = ch.label(shape_lbl_tr);
                        const bool show_shape_lbl    = (capo_fret > 0 || tuning_spec.shape_offset != 0);
                        if (in_w >= 44.0f) {
                            if (show_shape_lbl && in_w >= 88.0f) {
                                // Show capo/detuned played shape name on left + crisp diagram right beside it
                                const float lw = std::min(in_w * 0.42f, ImGui::CalcTextSize(played_lbl.c_str()).x + 8.0f);
                                dl->AddText(ImVec2(gp0.x + 5.0f, gy0 + 24.0f), detail::to_u32(th.warning_gold), played_lbl.c_str());
                                const float avail_dw = in_w - lw - 14.0f;
                                const float fw       = std::clamp(avail_dw, 32.0f, 56.0f);
                                const float fh       = 44.0f;
                                const float fx       = gp0.x + lw + std::max(2.0f, (avail_dw - fw) * 0.5f);
                                draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 13.0f), fw, fh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
                            } else if (show_shape_lbl) {
                                // Compact stacked shape label + fretboard
                                dl->AddText(ImVec2(gp0.x + 4.0f, gy0 + 2.0f), detail::to_u32(th.warning_gold), played_lbl.c_str());
                                const float fw = std::clamp(in_w - 14.0f, 30.0f, 48.0f);
                                const float fh = 34.0f;
                                const float fx = gp0.x + (in_w - fw) * 0.5f - 2.0f;
                                draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 26.0f), fw, fh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
                            } else {
                                // Concert/native tuning (capo 0): center roomy guitar diagram directly under chord label
                                const float fw = std::clamp(in_w - 16.0f, 34.0f, 62.0f);
                                const float fh = 46.0f;
                                const float fx = gp0.x + (in_w - fw) * 0.5f - 2.0f;
                                draw_guitar_chord_diagram(dl, ImVec2(fx, gy0 + 12.0f), fw, fh, frets, th, true, false, &tuning_spec.string_names);
                            }
                        } else if (in_w >= 14.0f) {
                            dl->AddText(ImVec2(gp0.x + 3.0f, gy0 + 25.0f),
                                        detail::to_u32(show_shape_lbl ? th.warning_gold : th.text_secondary),
                                        played_lbl.c_str());
                        }
                    }
                    dl->PopClipRect();
                }
            }
        }
        dl->AddLine(ImVec2(px_play, l0.y), ImVec2(px_play, l1.y), detail::to_u32(th.playhead), 1.6f);
        dl->PopClipRect();

        // Click / double-click / zoom interaction on Section, Chord & Guitar lanes
        ImGui::SetCursorScreenPos(l0);
        ImGui::InvisibleButton("##harmony_lanes_hit", ImVec2(wave_w, lanes_h),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
        if (ImGui::IsItemHovered()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (std::abs(io.MouseWheel) > 0.0f) {
                const double anchor_t = x_to_time(mp.x);
                const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
                project_.ui.timeline_px_per_sec = new_px;
                const float nm = std::max(0.0f, static_cast<float>(dur) - (wave_w / new_px) * 0.98f);
                timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - r_min.x) / new_px), 0.0f, nm);
            }
            if (std::abs(io.MouseWheelH) > 0.0f) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
            }
            const double ct = std::clamp(x_to_time(mp.x), 0.0, dur);
            const bool in_sec = (sec_h > 0.0f && mp.y < l0.y + sec_h);
            const bool in_gtr = (gtr_h > 0.0f && mp.y >= l0.y + sec_h + ch_h);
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
                        if (in_gtr && (capo_fret > 0 || tuning_spec.shape_offset != 0)) {
                            ImGui::SetTooltip("Guitar [%s]: %s shape (Capo %d -> sounds %s)\nClick = seek | Double-click = loop | Right-click = edit",
                                              tuning_spec.short_name, ch.label(shape_lbl_tr).c_str(), capo_fret, ch.label(transpose_i).c_str());
                        } else if (in_gtr && gtr_tuning != GuitarTuning::Standard) {
                            ImGui::SetTooltip("Guitar [%s (%s)]: %s\nClick = seek | Double-click = loop | Right-click = edit",
                                              tuning_spec.short_name, tuning_spec.notes_label, ch.label(transpose_i).c_str());
                        } else {
                            ImGui::SetTooltip("Chord: %s (click = seek, dbl-click = loop, right-click = edit)", ch.label(transpose_i).c_str());
                        }
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            project_.ui.loop_start_sec = ch.start_sec;
                            project_.ui.loop_end_sec   = ch.end_sec;
                            project_.ui.loop_enabled   = true;
                            audio_.set_loop(true, ch.start_sec, ch.end_sec);
                            audio_.seek_seconds(ch.start_sec);
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                            audio_.seek_seconds(ch.start_sec);
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                            chord_edit_idx_ = static_cast<int>(ci);
                            ImGui::OpenPopup("##ChordEditPop");
                        }
                        break;
                    }
                }
            }
        }
        if (ImGui::BeginPopup("##ChordEditPop")) {
            if (chord_edit_idx_ >= 0 && chord_edit_idx_ < static_cast<int>(sess.harmony.chords.size())) {
                auto& ch = sess.harmony.chords[static_cast<size_t>(chord_edit_idx_)];
                ImGui::TextColored(th.accent, "Edit Chord (%s)", ch.label(0).c_str());
                ImGui::Separator();
                static const char* kRoots[13] = {"N","C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
                int r_idx = ch.root_pc + 1;
                if (ImGui::Combo("Root", &r_idx, kRoots, 13)) {
                    const auto before = sess.harmony;
                    ch.root_pc = r_idx - 1; ch.bass_pc = ch.root_pc; ch.user_edited = true;
                    capo_sugg_dirty_ = true;
                    history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Root", before, sess.harmony));
                }
                static const char* kQuals[10] = {"", "m", "7", "maj7", "m7", "sus4", "sus2", "dim", "aug", "5"};
                if (ImGui::BeginCombo("Quality", ch.quality.empty() ? "Major" : ch.quality.c_str())) {
                    for (const char* q : kQuals) {
                        if (ImGui::Selectable(q[0] ? q : "Major", ch.quality == q)) {
                            const auto before = sess.harmony;
                            ch.quality = q; ch.user_edited = true;
                            capo_sugg_dirty_ = true;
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

        // Compact full-width Row Header Card (260px — zero wasted right space!)
        const ImVec2 hdr_max(row_p0.x + header_w - 4.0f, row_p1.y - 2.0f);
        const bool hdr_hov = no_pop && mp.x >= row_p0.x && mp.x <= hdr_max.x && mp.y >= row_p0.y && mp.y <= hdr_max.y;
        const ImVec4 hdr_bg = selected ? th.bg_header_sel : (hdr_hov ? detail::lift(th.bg_header, 0.05f) : th.bg_header);
        rdl->AddRectFilled(row_p0, hdr_max, detail::to_u32(hdr_bg), 4.0f);
        rdl->AddRectFilled(row_p0, ImVec2(row_p0.x + (hdr_hov ? 5.5f : 4.5f), hdr_max.y), detail::to_u32(scol), 2.0f);
        if (selected || hdr_hov) {
            rdl->AddRect(row_p0, hdr_max, detail::to_u32(scol, selected ? 0.92f : 0.45f), 4.0f, selected ? 1.6f : 1.0f);
        }

        // Top line inside header (spans full 260px cleanly): Stem name + expanded 10-LED VU meter + live dB readout
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 8.0f, row_p0.y + 4.0f));
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::with_alpha(scol, 0.20f));
        ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.0f, 0.5f));
        if (ImGui::Button(kStemRouting[idx].display_name, ImVec2(114.0f, 20.0f))) {
            select_stem(sk);
        }
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Select %s for Pitch Editor & Spectrogram", kStemRouting[idx].display_name);

        // 10-LED segmented live meter + dB numeric readout filling right side of row 1
        const float live_lvl = audio_.is_playing()
                                   ? std::clamp(audio_.stem_meter_level(s) * 1.4f, 0.0f, 1.0f)
                                   : std::clamp((sess.stem_rms_db[idx] + 54.0f) / 48.0f, 0.0f, 1.0f);
        const float led_x0 = row_p0.x + 126.0f;
        const float led_y0 = row_p0.y + 8.0f;
        for (int b = 0; b < 10; ++b) {
            const float thr = static_cast<float>(b + 1) / 10.5f;
            const bool lit  = !mx.mute && (live_lvl >= thr);
            const ImVec4 c  = (b >= 8) ? th.danger : (b >= 6 ? th.warning_gold : th.cta_green);
            rdl->AddRectFilled(ImVec2(led_x0 + b * 9.0f, led_y0), ImVec2(led_x0 + b * 9.0f + 6.8f, led_y0 + 10.0f),
                               detail::to_u32(lit ? c : th.bg_canvas, lit ? 0.95f : 0.72f), 1.5f);
        }
        char db_lbl[16];
        if (mx.mute) std::snprintf(db_lbl, sizeof(db_lbl), "MUTE");
        else if (sess.stem_rms_db[idx] < -60.0f) std::snprintf(db_lbl, sizeof(db_lbl), "-inf");
        else std::snprintf(db_lbl, sizeof(db_lbl), "%.0fdB", sess.stem_rms_db[idx]);
        rdl->AddText(ImVec2(row_p0.x + 220.0f, row_p0.y + 6.0f),
                     detail::to_u32(mx.mute ? th.danger : th.text_disabled), db_lbl);

        // Bottom line inside header (spans full 260px cleanly): M, S, Gain fader, Bipolar Pan slider, EQ button
        ImGui::SetCursorScreenPos(ImVec2(row_p0.x + 8.0f, row_p0.y + 26.0f));
        ImGui::PushStyleColor(ImGuiCol_Button, mx.mute ? th.danger : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.mute ? detail::contrast_ink(th.danger) : th.text_primary);
        if (ImGui::Button("M", ImVec2(20.0f, 20.0f))) { mx.mute = !mx.mute; audio_.sync_track_mixers(sess.track_mixer); }
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mute %s", kStemRouting[idx].display_name);

        ImGui::SameLine(0.0f, 2.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, mx.solo ? th.warning_gold : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.solo ? detail::contrast_ink(th.warning_gold) : th.text_primary);
        if (ImGui::Button("S", ImVec2(20.0f, 20.0f))) { mx.solo = !mx.solo; audio_.sync_track_mixers(sess.track_mixer); }
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Solo %s", kStemRouting[idx].display_name);

        ImGui::SameLine(0.0f, 4.0f);
        char g_lbl[16];
        std::snprintf(g_lbl, sizeof(g_lbl), "%.0f%%", mx.gain * 100.0f);
        if (daw_widgets::daw_fader("##g", &mx.gain, 0.0f, 2.0f, 1.0f, ImVec2(84.0f, 20.0f), scol, g_lbl, mx.mute)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gain 0..200%% (double-click to reset 100%%)");

        ImGui::SameLine(0.0f, 4.0f);
        if (daw_widgets::daw_pan_slider("##pan", &mx.pan, ImVec2(80.0f, 20.0f), th.accent, mx.mute)) {
            audio_.sync_track_mixers(sess.track_mixer);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stereo Pan L..C..R (double-click to center)");

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, mx.eq.enabled ? th.accent_secondary : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, mx.eq.enabled ? detail::contrast_ink(th.accent_secondary) : th.text_primary);
        if (ImGui::Button("EQ", ImVec2(28.0f, 20.0f))) ImGui::OpenPopup("##EqPop");
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("3-Band Studio EQ");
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
        const bool wf_hov_pre = no_pop && mp.x >= w0.x && mp.x <= w1.x && mp.y >= w0.y && mp.y <= w1.y;
        rdl->AddRectFilled(w0, w1, detail::to_u32(selected ? detail::lift(th.bg_canvas, 0.025f)
                                                           : (wf_hov_pre ? detail::lift(th.bg_canvas, 0.014f) : th.bg_canvas)), 3.0f);
        rdl->PushClipRect(w0, w1, true);

        for (double bt : bg.beats_sec) {
            if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
            const float bx = time_to_x(bt);
            rdl->AddLine(ImVec2(bx, w0.y), ImVec2(bx, w1.y), detail::to_u32(th.grid_beat, 0.22f), 1.0f);
        }
        for (double bt : bg.downbeats_sec) {
            if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
            const float bx = time_to_x(bt);
            rdl->AddLine(ImVec2(bx, w0.y), ImVec2(bx, w1.y), detail::to_u32(th.grid_bar, 0.50f), 1.0f);
        }

        draw_waveform_envelope(rdl, waveforms_[idx], w0, w1, view_t0, px_per_s,
                               detail::to_u32(scol, mx.mute ? 0.28f : 0.90f));

        // Draw Duck/Fade regions with crisp hover highlight
        auto draw_ducks = sess.stem_duck_regions[idx];
        if (sess.tempo_warp.enabled && !sess.warp_map.empty()) {
            draw_ducks = warp_duck_regions(draw_ducks, sess.warp_map, true);
        }
        const DuckRegion* hov_duck = nullptr;
        for (const auto& dr : draw_ducks) {
            const float dx0 = std::max(w0.x, time_to_x(dr.start_sec));
            const float dx1 = std::min(w1.x, time_to_x(dr.end_sec));
            if (dx1 <= dx0) continue;
            const bool dhov = wf_hov_pre && mp.x >= dx0 && mp.x <= dx1;
            if (dhov) hov_duck = &dr;
            const ImVec4 dcol = (dr.gain_db <= -90.0f) ? th.danger : th.warning_gold;
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, dhov ? 0.45f : 0.30f));
            draw_diagonal_hatch(rdl, ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(dcol, dhov ? 0.78f : 0.55f), 10.0f);
            rdl->AddRect(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y),
                         detail::to_u32(dhov ? th.text_primary : dcol, 0.92f), 0.0f, dhov ? 1.8f : 1.0f);
        }

        // Active live Duck paint preview + snapped guide cursor when Duck tool active
        if (duck_dragging_ && duck_drag_stem_ == s) {
            const float dx0 = time_to_x(std::min(duck_drag_t0_, duck_drag_t1_));
            const float dx1 = time_to_x(std::max(duck_drag_t0_, duck_drag_t1_));
            rdl->AddRectFilled(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(th.danger, 0.40f));
            rdl->AddRect(ImVec2(dx0, w0.y), ImVec2(dx1, w1.y), detail::to_u32(th.text_primary, 0.90f), 0.0f, 1.5f);
        } else if (wf_hov_pre && timeline_tool_ == TimelineTool::Duck) {
            const double st = snap_time_to_grid(x_to_time(mp.x), bg, dur, io.KeyAlt);
            const float gx  = time_to_x(st);
            rdl->AddLine(ImVec2(gx, w0.y), ImVec2(gx, w1.y), detail::to_u32(th.danger, 0.75f), 1.4f);
        }

        // Playhead line
        rdl->AddLine(ImVec2(px_play, w0.y), ImVec2(px_play, w1.y), detail::to_u32(th.playhead, 0.92f), 1.6f);
        rdl->PopClipRect();

        // Waveform hitbox (zoom at cursor, horizontal scroll, middle-drag pan, seek, beat-snapped duck paint, right-click clear)
        ImGui::SetCursorScreenPos(w0);
        ImGui::InvisibleButton("##wf_hit", ImVec2(wave_w, kRowH - 2.0f),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
        if (ImGui::IsItemHovered()) {
            if (hov_duck && !duck_dragging_) {
                ImGui::SetTooltip("Duck Region (%s, %.0fms fade) — Right-click to remove",
                                  hov_duck->gain_db <= -90.0f ? "Muted" : "Ducked", hov_duck->fade_ms);
            } else if (timeline_tool_ == TimelineTool::Duck) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
            }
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
                const double raw_t = std::clamp(x_to_time(mp.x), 0.0, dur);
                if (timeline_tool_ == TimelineTool::Duck) {
                    const double st = snap_time_to_grid(raw_t, bg, dur, io.KeyAlt);
                    duck_dragging_  = true;
                    duck_drag_stem_ = s;
                    duck_drag_t0_   = st;
                    duck_drag_t1_   = st;
                } else {
                    audio_.seek_seconds(raw_t);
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
                duck_drag_t1_ = snap_time_to_grid(std::clamp(x_to_time(mp.x), 0.0, dur), bg, dur, io.KeyAlt);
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
    const auto& bg  = sess.active_beat_grid();
    const double dur = std::max(0.5, sess.active_duration_sec());
    const int tr    = static_cast<int>(std::lround(sess.master.transpose_semitones));

    bool global_changed = false;
    bool global_immed   = false;
    bool local_changed  = false;
    double local_d0     = 1e9;
    double local_d1     = -1e9;
    auto mark_local_span = [&](double t0, double t1) {
        local_changed = true;
        local_d0      = std::min(local_d0, std::max(0.0, t0));
        local_d1      = std::max(local_d1, std::min(dur, t1));
    };

    // Lazy auto-analyze monophonic stems the first time user opens Pitch Editor on them
    if (!pt.analyzed && !sess.active_stems()[si].empty() && sess.stem_rms_db[si] > -55.0f && stem_spec(sk).is_monophonic_hint) {
        sess.analyze_pitch_for_stem(sk);
        pitch_curve_dirty_ = true;
    }

    // Compute exact horizontal alignment matching the top track list's timeline X0 and Width!
    const ImVec2 tab_p0    = ImGui::GetCursorScreenPos();
    const float canvas_h   = std::max(100.0f, height - 6.0f);
    const float aligned_x0 = (studio_timeline_x0_ > tab_p0.x + 80.0f) ? studio_timeline_x0_ : (tab_p0.x + kStudioHeaderW);
    const float key_w      = 46.0f;
    const float sidebar_w  = std::max(80.0f, aligned_x0 - tab_p0.x - key_w - 4.0f);
    const float canvas_w   = (studio_timeline_w_ > 120.0f)
                                 ? studio_timeline_w_
                                 : std::max(160.0f, ImGui::GetContentRegionAvail().x - (aligned_x0 - tab_p0.x) - 4.0f);

    // 1. Left Pitch Inspector Sidebar (aligned cleanly beneath the Stem Mixer column!)
    auto& at = pt.autotune;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::BeginChild("##PitchSidebar", ImVec2(sidebar_w, canvas_h), ImGuiChildFlags_Borders);

    // Row 1: Re-Scan + Harmonies popover
    if (ImGui::Button(pt.analyzed ? "Re-Scan" : "Analyze", ImVec2(64.0f, 22.0f))) {
        sess.analyze_pitch_for_stem(sk);
        pitch_curve_dirty_ = true;
        if (state_persistence_enabled_ && !audio_cache_id_.empty()) {
            wait_for_audio_cache_writer();
            try {
                save_pitch_frames_cache(state_dir_, audio_cache_id_, sk, pt);
            } catch (...) {
            }
        }
        pitch_last_fitted_stem_ = -1;
        selected_blob_id_       = -1;
        selected_blob_ids_.clear();
        status_msg_ = std::string("Tracked ") + std::to_string(pt.blobs.size()) + " pitch blobs on " + stem_spec(sk).display_name;
    }
    ImGui::SameLine(0.0f, 4.0f);
    bool any_harm = false;
    for (const auto& h : pt.harmonies) if (h.enabled) any_harm = true;
    ImGui::PushStyleColor(ImGuiCol_Button, any_harm ? th.accent_secondary : th.bg_button);
    ImGui::PushStyleColor(ImGuiCol_Text, any_harm ? detail::contrast_ink(th.accent_secondary) : th.text_primary);
    if (ImGui::Button("Harmonies", ImVec2(sidebar_w - 86.0f, 22.0f))) ImGui::OpenPopup("##HarmoniesPop");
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
            if (ImGui::Checkbox(kHNames[hi], &pt.harmonies[hi].enabled)) { global_changed = true; global_immed = true; }
            if (pt.harmonies[hi].enabled) {
                ImGui::SameLine();
                float hg_pct = pt.harmonies[hi].gain * 100.0f;
                ImGui::SetNextItemWidth(74.0f);
                if (ImGui::SliderFloat("Lvl", &hg_pct, 0.0f, 120.0f, "%.0f%%")) {
                    pt.harmonies[hi].gain = std::clamp(hg_pct * 0.01f, 0.0f, 1.2f);
                    global_changed = true;
                }
                if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(65.0f);
                if (ImGui::SliderFloat("Pan", &pt.harmonies[hi].pan, -1.0f, 1.0f, "%+.1f")) global_changed = true;
                if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
            }
            ImGui::PopID();
        }
        ImGui::EndPopup();
    }

    // Row 2: Compact Tools (Move / Split / Snap / Reset — proportional fit with zero edge clipping)
    const float row2_w = ImGui::GetContentRegionAvail().x;
    const float btn_sp = 3.0f;
    const float bw4    = std::max(34.0f, (row2_w - 3.0f * btn_sp) * 0.25f);
    auto mode_btn = [&](const char* lbl, bool act, ImVec4 col) -> bool {
        ImGui::PushStyleColor(ImGuiCol_Button, act ? col : th.bg_button);
        ImGui::PushStyleColor(ImGuiCol_Text, act ? detail::contrast_ink(col) : th.text_primary);
        const bool c = ImGui::Button(lbl, ImVec2(bw4, 21.0f));
        ImGui::PopStyleColor(2);
        return c;
    };
    if (mode_btn("Move", pitch_tool_ == PitchEditorTool::Select, th.accent)) pitch_tool_ = PitchEditorTool::Select;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Select, pitch-shift & time-stretch notes");
    ImGui::SameLine(0.0f, btn_sp);
    if (mode_btn("Split", pitch_tool_ == PitchEditorTool::Split, th.accent)) pitch_tool_ = PitchEditorTool::Split;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Click a note blob to split it into two");
    ImGui::SameLine(0.0f, btn_sp);
    if (ImGui::Button("Snap", ImVec2(bw4, 21.0f))) {
        const auto before = pt;
        const uint16_t mask = sess.harmony.analyzed ? scale_mode_pitch_mask(sess.harmony.key.tonic_pc, sess.harmony.key.mode) : 0x0FFFu;
        const bool only_sel = !selected_blob_ids_.empty();
        for (auto& b : pt.blobs) {
            if (only_sel && !selected_blob_ids_.count(b.id)) continue;
            b.target_semi      = snap_midi_to_scale_mask(b.detected_semi, mask);
            b.pitch_center_pct = 85.0f;
            b.user_edited      = true;
            if (only_sel) mark_local_span(b.start_sec + b.time_offset_start, b.end_sec + b.time_offset_end);
        }
        history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, only_sel ? "Snap Selected Blobs" : "Snap All Pitch Blobs", before, pt));
        if (!only_sel) { global_changed = true; global_immed = true; }
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Snap selected notes (or all notes) to scale");
    ImGui::SameLine(0.0f, btn_sp);
    if (ImGui::Button("Rst", ImVec2(std::max(30.0f, ImGui::GetContentRegionAvail().x), 21.0f))) {
        const auto before = pt;
        const bool only_sel = !selected_blob_ids_.empty();
        for (auto& b : pt.blobs) {
            if (only_sel && !selected_blob_ids_.count(b.id)) continue;
            if (only_sel) {
                mark_local_span(std::min(b.start_sec, b.start_sec + b.time_offset_start),
                                std::max(b.end_sec, b.end_sec + b.time_offset_end));
            }
            b.target_semi = b.detected_semi; b.pitch_center_pct = 0.0f; b.vibrato_scale = 1.0f;
            b.gain_db = 0.0f; b.formant_semi = 0.0f; b.time_offset_start = b.time_offset_end = 0.0; b.user_edited = false;
        }
        if (!only_sel) {
            at = AutoTuneConfig{};
            for (auto& h : pt.harmonies) h.enabled = false;
            global_changed = true; global_immed = true;
        }
        history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Reset Pitch Edits", before, pt));
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Reset selected notes (or all edits)");

    ImGui::Separator();

    // Row 3: Auto-Tune toggle + Mode + Sliders (debounced non-blocking background multi-threaded render!)
    if (ImGui::Checkbox("Auto-Tune", &at.enabled)) { global_changed = true; global_immed = true; }
    if (at.enabled) {
        ImGui::SameLine(0.0f, 6.0f);
        static const char* kLockModes[4] = {"Key", "Chord", "Chrom", "Custom"};
        int lm = static_cast<int>(at.scale_lock_mode);
        ImGui::SetNextItemWidth(std::max(54.0f, sidebar_w - 114.0f));
        if (ImGui::Combo("##at_lock", &lm, kLockModes, 4)) {
            at.scale_lock_mode = static_cast<ScaleLockMode>(lm);
            global_changed = true; global_immed = true;
        }
        const float sw = std::max(46.0f, (sidebar_w - 26.0f) / 3.0f);
        ImGui::SetNextItemWidth(sw);
        if (ImGui::SliderFloat("##at_spd", &at.retune_speed_ms, 0.0f, 150.0f, "%.0fms")) global_changed = true;
        if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Retune Speed (0ms = hard snap, 35-70ms = natural)");
        ImGui::SameLine(0.0f, 3.0f);
        float amt_pct = at.amount * 100.0f;
        ImGui::SetNextItemWidth(sw);
        if (ImGui::SliderFloat("##at_amt", &amt_pct, 0.0f, 100.0f, "A%.0f%%")) {
            at.amount = std::clamp(amt_pct * 0.01f, 0.0f, 1.0f);
            global_changed = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Auto-Tune Amount (%%)");
        ImGui::SameLine(0.0f, 3.0f);
        float vib_pct = at.vibrato_preserve * 100.0f;
        ImGui::SetNextItemWidth(sw);
        if (ImGui::SliderFloat("##at_vib", &vib_pct, 0.0f, 100.0f, "V%.0f%%")) {
            at.vibrato_preserve = std::clamp(vib_pct * 0.01f, 0.0f, 1.0f);
            global_changed = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Vibrato Preservation (%%)");
    }

    // Row 4: Formant & Whole-Stem Shift
    if (ImGui::Checkbox("Fmt", &at.preserve_formants)) { global_changed = true; global_immed = true; }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Preserve natural vocal formants");
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::SetNextItemWidth(64.0f);
    if (ImGui::DragFloat("##at_fsh", &at.formant_shift_semi, 0.05f, -4.0f, 4.0f, "F%+.1f")) global_changed = true;
    if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { at.formant_shift_semi = 0.0f; global_changed = true; global_immed = true; }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Formant Shift semitones (dbl-click reset)");
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::SetNextItemWidth(std::max(54.0f, sidebar_w - 138.0f));
    if (ImGui::DragFloat("##stem_sh", &at.whole_stem_shift_semi, 0.1f, -12.0f, 12.0f, "%+.1fst")) global_changed = true;
    if (ImGui::IsItemDeactivatedAfterEdit()) { global_changed = true; global_immed = true; }
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { at.whole_stem_shift_semi = 0.0f; global_changed = true; global_immed = true; }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Whole-stem transpose semitones (dbl-click reset)");

    // Row 5: Selected Single / Multi-Select Group Inspector (instant <5ms incremental patch on release!)
    std::vector<PitchBlob*> sel_blobs;
    for (auto& b : pt.blobs) {
        if (selected_blob_ids_.count(b.id) || (selected_blob_ids_.empty() && b.id == selected_blob_id_)) {
            sel_blobs.push_back(&b);
        }
    }
    if (!sel_blobs.empty()) {
        ImGui::Separator();
        PitchBlob* primary = sel_blobs.front();
        if (sel_blobs.size() == 1) {
            ImGui::TextColored(th.warning_gold, "Note %s (%+.0fc)",
                               midi_pitch_display_name(static_cast<int>(std::lround(primary->target_semi))).c_str(),
                               (primary->target_semi - std::round(primary->target_semi)) * 100.0f);
        } else {
            ImGui::TextColored(th.warning_gold, "%zu Notes Selected", sel_blobs.size());
        }
        auto mark_sel_dirty = [&]() {
            pitch_curve_dirty_ = true;
            for (const auto* bp : sel_blobs) {
                mark_local_span(bp->start_sec + bp->time_offset_start, bp->end_sec + bp->time_offset_end);
            }
        };
        const float half_sw = std::max(56.0f, (sidebar_w - 22.0f) * 0.5f);
        float ctr_v = primary->pitch_center_pct;
        ImGui::SetNextItemWidth(half_sw);
        if (ImGui::SliderFloat("##b_ctr", &ctr_v, 0.0f, 100.0f, "Ctr %.0f%%")) {
            for (auto* bp : sel_blobs) { bp->pitch_center_pct = ctr_v; bp->sync_edited_state(); }
            pitch_curve_dirty_ = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) mark_sel_dirty();
        ImGui::SameLine(0.0f, 4.0f);
        float vib_v = primary->vibrato_scale;
        ImGui::SetNextItemWidth(half_sw);
        if (ImGui::SliderFloat("##b_vib", &vib_v, 0.0f, 2.0f, "Vib %.1fx")) {
            for (auto* bp : sel_blobs) { bp->vibrato_scale = vib_v; bp->sync_edited_state(); }
            pitch_curve_dirty_ = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) mark_sel_dirty();
        float gn_v = primary->gain_db;
        ImGui::SetNextItemWidth(half_sw);
        if (ImGui::SliderFloat("##b_gn", &gn_v, -12.0f, 12.0f, "%+.1fdB")) {
            for (auto* bp : sel_blobs) { bp->gain_db = gn_v; bp->sync_edited_state(); }
            pitch_curve_dirty_ = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) mark_sel_dirty();
        ImGui::SameLine(0.0f, 4.0f);
        if (ImGui::Button("Glue", ImVec2(half_sw, 20.0f))) {
            const auto before = pt;
            bool glued = false;
            double gt0 = 1e9, gt1 = -1e9;
            if (sel_blobs.size() >= 2) {
                for (const auto* bp : sel_blobs) {
                    gt0 = std::min(gt0, bp->start_sec + bp->time_offset_start);
                    gt1 = std::max(gt1, bp->end_sec + bp->time_offset_end);
                }
                int keep_id = sel_blobs.front()->id;
                for (size_t k = 1; k < sel_blobs.size(); ++k) {
                    const int res = glue_pitch_blobs(pt, keep_id, sel_blobs[k]->id);
                    if (res >= 0) { keep_id = res; glued = true; }
                }
                if (glued) {
                    selected_blob_ids_.clear();
                    selected_blob_ids_.insert(keep_id);
                    selected_blob_id_ = keep_id;
                }
            } else {
                for (size_t bi = 0; bi + 1 < pt.blobs.size(); ++bi) {
                    if (pt.blobs[bi].id == primary->id) {
                        gt0 = std::min(pt.blobs[bi].start_sec, pt.blobs[bi + 1].start_sec);
                        gt1 = std::max(pt.blobs[bi].end_sec, pt.blobs[bi + 1].end_sec);
                        const int res = glue_pitch_blobs(pt, primary->id, pt.blobs[bi + 1].id);
                        if (res >= 0) {
                            selected_blob_ids_.clear();
                            selected_blob_ids_.insert(res);
                            selected_blob_id_ = res;
                            glued = true;
                        }
                        break;
                    }
                }
            }
            if (glued) {
                history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Glue Pitch Blobs", before, pt));
                mark_local_span(gt0, gt1);
            }
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Glue selected notes (or glue with next note)");
    } else {
        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text, th.text_disabled);
        ImGui::TextWrapped("Drag box to multiselect.\nDrag body = pitch (live preview), edges = stretch.\nShift+Wheel = scroll pitch.");
        ImGui::PopStyleColor();
    }

    if (pitch_render_busy_.load(std::memory_order_acquire)) {
        ImGui::TextColored(th.accent, "Rendering pitch...");
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    if (global_changed) {
        schedule_async_pitch_render(sk, global_immed);
    } else if (local_changed && local_d1 > local_d0) {
        apply_pitch_dirty_region(sk, local_d0, local_d1);
    }

    // Right Aligned Piano Key Strip + Interactive Melodyne Pitch-Blob Canvas (EXACT X0 & Width match!)
    const ImVec2 k_min(aligned_x0 - key_w - 2.0f, tab_p0.y);
    const ImVec2 k_max(aligned_x0 - 2.0f, tab_p0.y + canvas_h);
    const ImVec2 g_min(aligned_x0, tab_p0.y);
    const ImVec2 g_max(aligned_x0 + canvas_w, tab_p0.y + canvas_h);

    if (!pt.analyzed) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(g_min, g_max, detail::to_u32(th.bg_canvas), 3.0f);
        dl->AddRect(g_min, g_max, detail::to_u32(th.border), 3.0f);
        dl->AddText(ImVec2(g_min.x + 16.0f, g_min.y + 18.0f), detail::to_u32(th.text_disabled),
                    "Click 'Analyze' on the left to track pitch blobs for this stem (or use whole-stem transpose).");
        return;
    }

    // Auto-center pitch grid vertically on this stem's median pitch on first display & clear stale selection
    if (pitch_last_fitted_stem_ != static_cast<int>(si)) {
        selected_blob_ids_.clear();
        selected_blob_id_ = -1;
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

    const uint16_t scale_mask = sess.harmony.analyzed
                                    ? scale_mode_pitch_mask(sess.harmony.key.tonic_pc, sess.harmony.key.mode)
                                    : 0x0FFFu;

    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool no_pop = !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
    const bool in_canvas_pre = no_pop && mp.x >= g_min.x && mp.x <= g_max.x && mp.y >= g_min.y && mp.y <= g_max.y;

    // Pre-compute hover hit-test so blob bodies AND edge resize handles glow crisply on hover!
    int          hov_id   = -1;
    BlobDragMode hov_edge = BlobDragMode::None;
    if (in_canvas_pre && blob_drag_mode_ == BlobDragMode::None && !blob_box_selecting_) {
        for (const auto& b : pt.blobs) {
            const float x0 = time_to_x(b.start_sec + b.time_offset_start);
            const float x1 = time_to_x(b.end_sec + b.time_offset_end);
            const float cy = midi_to_y(b.target_semi);
            const float bh = std::max(10.0f, row_h * 0.95f);
            if (mp.x >= x0 - 4.0f && mp.x <= x1 + 4.0f && std::abs(mp.y - cy) <= bh * 0.62f) {
                hov_id = b.id;
                if (pitch_tool_ == PitchEditorTool::Select && (x1 - x0) > 16.0f) {
                    if (std::abs(mp.x - x0) <= 6.5f) hov_edge = BlobDragMode::ResizeLeft;
                    else if (std::abs(mp.x - x1) <= 6.5f) hov_edge = BlobDragMode::ResizeRight;
                    else hov_edge = BlobDragMode::MovePitch;
                } else {
                    hov_edge = BlobDragMode::MovePitch;
                }
                break;
            }
        }
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(k_min, g_max, true);
    dl->AddRectFilled(g_min, g_max, detail::to_u32(th.bg_canvas));

    // Horizontal Piano Lanes with Scale Highlighting
    const int m_lo = std::max(21, static_cast<int>(std::floor(bot_midi)) - 1);
    const int m_hi = std::min(108, static_cast<int>(std::ceil(top_midi)) + 1);
    for (int m = m_lo; m <= m_hi; ++m) {
        const float y0 = midi_to_y(static_cast<float>(m) + 0.5f);
        const float y1 = midi_to_y(static_cast<float>(m) - 0.5f);
        const int pc   = ((m % 12) + 12) % 12;
        const bool is_blk = (pc == 1 || pc == 3 || pc == 6 || pc == 8 || pc == 10);
        const bool in_sc  = (scale_mask & (1u << pc)) != 0;

        dl->AddRectFilled(ImVec2(k_min.x, y0), ImVec2(k_max.x, y1), detail::to_u32(is_blk ? th.key_black : th.key_white));
        dl->AddLine(ImVec2(k_min.x, y1), ImVec2(k_max.x, y1), detail::to_u32(th.border_subtle));
        if ((pc == 0 || row_h >= 13.0f) && y0 >= k_min.y - 1.0f && y0 + 12.0f <= g_max.y) {
            dl->AddText(ImVec2(k_min.x + 5.0f, y0 + 1.0f), detail::to_u32(is_blk ? th.key_black_text : th.key_white_text),
                        midi_pitch_display_name(m).c_str());
        }

        if (in_sc && sess.harmony.analyzed) {
            dl->AddRectFilled(ImVec2(g_min.x, y0), ImVec2(g_max.x, y1), detail::to_u32(th.accent, th.is_light ? 0.08f : 0.06f));
        } else if (is_blk) {
            dl->AddRectFilled(ImVec2(g_min.x, y0), ImVec2(g_max.x, y1), detail::to_u32(th.bg_canvas_alt, 0.40f));
        }
        dl->AddLine(ImVec2(g_min.x, y1), ImVec2(g_max.x, y1),
                    detail::to_u32(pc == 0 ? th.grid_octave : th.grid_row, pc == 0 ? 0.65f : 0.35f));
    }

    // Vertical Beat & Bar Grid lines (aligned 1:1 with top timeline!)
    for (double bt : bg.beats_sec) {
        if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
        const float bx = time_to_x(bt);
        dl->AddLine(ImVec2(bx, g_min.y), ImVec2(bx, g_max.y), detail::to_u32(th.grid_beat, 0.22f), 1.0f);
    }
    for (double bt : bg.downbeats_sec) {
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float bx = time_to_x(bt);
        dl->AddLine(ImVec2(bx, g_min.y), ImVec2(bx, g_max.y), detail::to_u32(th.grid_bar, 0.52f), 1.0f);
    }

    // Loop vertical bounds synced with top ruler
    if (project_.ui.loop_enabled) {
        const float lx0 = time_to_x(project_.ui.loop_start_sec);
        const float lx1 = time_to_x(project_.ui.loop_end_sec);
        dl->AddLine(ImVec2(lx0, g_min.y), ImVec2(lx0, g_max.y), detail::to_u32(th.accent, 0.55f), 1.2f);
        dl->AddLine(ImVec2(lx1, g_min.y), ImVec2(lx1, g_max.y), detail::to_u32(th.accent, 0.55f), 1.2f);
    }

    // Cached O(N+B) pitch edit curve (re-evaluated ONLY when pitch track or selected stem changes!)
    if (pitch_curve_dirty_ || cached_pitch_curve_stem_ != static_cast<int>(si) ||
        cached_pitch_curve_.target_midi.size() != pt.frames.size()) {
        cached_pitch_curve_      = evaluate_pitch_edit_curve(pt, sess.harmony, 0);
        cached_pitch_curve_stem_ = static_cast<int>(si);
        pitch_curve_dirty_       = false;
    }
    const auto& curve = cached_pitch_curve_;
    const ImVec4 scol = stem_color_vec4(sk, 1.0f);

    // Marquee preview bounds (if box selecting)
    const float bx_lo = std::min(blob_box_start_.x, blob_box_end_.x);
    const float bx_hi = std::max(blob_box_start_.x, blob_box_end_.x);
    const float by_lo = std::min(blob_box_start_.y, blob_box_end_.y);
    const float by_hi = std::max(blob_box_start_.y, blob_box_end_.y);

    // Draw Pitch Blobs with crisp selection, marquee preview, hover glow, and edge resize grips!
    for (const auto& b : pt.blobs) {
        const double bs = b.start_sec + b.time_offset_start;
        const double be = b.end_sec + b.time_offset_end;
        if (be < view_t0 - 0.2 || bs > view_t1 + 0.2) continue;
        const float raw_x0 = time_to_x(bs);
        const float raw_x1 = time_to_x(be);
        const float x0 = std::max(g_min.x, raw_x0);
        const float x1 = std::min(g_max.x, raw_x1);
        if (x1 <= x0 + 2.0f) continue;

        const float cy = midi_to_y(b.target_semi);
        const float bh = std::max(8.5f, row_h * 0.88f);
        const bool in_box = blob_box_selecting_ && blob_box_moved_ &&
                            raw_x1 >= bx_lo && raw_x0 <= bx_hi &&
                            (cy + bh * 0.5f) >= by_lo && (cy - bh * 0.5f) <= by_hi;
        const bool sel = (selected_blob_ids_.count(b.id) > 0) || (b.id == selected_blob_id_) || in_box;
        const bool hov = (b.id == hov_id) || (blob_drag_mode_ != BlobDragMode::None && b.id == blob_drag_id_);

        if (std::abs(b.target_semi - b.detected_semi) > 0.08f) {
            const float gy = midi_to_y(b.detected_semi);
            dl->AddRect(ImVec2(x0, gy - bh * 0.42f), ImVec2(x1, gy + bh * 0.42f),
                        detail::to_u32(th.text_disabled, 0.45f), bh * 0.40f, 1.0f);
        }

        const ImVec4 base_fill = sel ? th.warning_gold : (b.user_edited ? th.accent : scol);
        const ImVec4 fill      = hov ? detail::lift(base_fill, 0.16f) : base_fill;
        dl->AddRectFilled(ImVec2(x0, cy - bh * 0.5f), ImVec2(x1, cy + bh * 0.5f),
                          detail::to_u32(fill, sel ? 0.62f : (hov ? 0.58f : 0.42f)), bh * 0.46f);
        dl->AddRect(ImVec2(x0, cy - bh * 0.5f), ImVec2(x1, cy + bh * 0.5f),
                    detail::to_u32(hov ? th.text_primary : fill, 0.98f), bh * 0.46f,
                    (sel || hov) ? 2.0f : 1.3f);

        // Bright edge grip pill when hovering ResizeLeft or ResizeRight!
        if (hov && hov_edge == BlobDragMode::ResizeLeft && raw_x0 >= g_min.x) {
            dl->AddRectFilled(ImVec2(raw_x0 - 1.5f, cy - bh * 0.5f), ImVec2(raw_x0 + 2.5f, cy + bh * 0.5f),
                              detail::to_u32(th.text_primary, 0.95f), 1.5f);
        } else if (hov && hov_edge == BlobDragMode::ResizeRight && raw_x1 <= g_max.x) {
            dl->AddRectFilled(ImVec2(raw_x1 - 2.5f, cy - bh * 0.5f), ImVec2(raw_x1 + 1.5f, cy + bh * 0.5f),
                              detail::to_u32(th.text_primary, 0.95f), 1.5f);
        }

        if (x1 - x0 > 26.0f) {
            dl->AddText(ImVec2(x0 + 6.0f, cy - 7.0f), detail::to_u32(th.text_primary),
                        midi_pitch_display_name(static_cast<int>(std::lround(b.target_semi))).c_str());
        }
    }

    // Draw continuous F0 pitch & vibrato curve ONLY across visible [view_t0, view_t1] in O(visible) with advancing blob sweep!
    if (!pt.frames.empty()) {
        const double safe_hop = std::max(0.002, pt.hop_sec);
        const size_t nf       = pt.frames.size();
        const size_t t_lo     = static_cast<size_t>(std::max<int64_t>(1, static_cast<int64_t>(std::floor((view_t0 - 0.65) / safe_hop))));
        const size_t t_hi     = std::min(nf, static_cast<size_t>(std::max<int64_t>(1, static_cast<int64_t>(std::ceil((view_t1 + 0.65) / safe_hop)) + 1)));

        size_t b_sweep = 0;
        auto warp_fast = [&](double ft) -> double {
            while (b_sweep < pt.blobs.size() && pt.blobs[b_sweep].end_sec < ft) ++b_sweep;
            if (b_sweep < pt.blobs.size()) {
                const auto& b = pt.blobs[b_sweep];
                if (ft >= b.start_sec && ft <= b.end_sec && b.end_sec > b.start_sec + 1e-4) {
                    const double u  = (ft - b.start_sec) / (b.end_sec - b.start_sec);
                    const double os = b.start_sec + b.time_offset_start;
                    const double oe = b.end_sec + b.time_offset_end;
                    return os + u * (oe - os);
                }
            }
            return ft;
        };

        for (size_t t = t_lo; t < t_hi; ++t) {
            const auto& f0 = pt.frames[t - 1];
            const auto& f1 = pt.frames[t];
            if (!f0.voiced || !f1.voiced) continue;
            const double wt0 = warp_fast(f0.time_sec);
            const double wt1 = warp_fast(f1.time_sec);
            if (wt1 < view_t0 - 0.1 || wt0 > view_t1 + 0.1) continue;
            if (std::abs(f1.midi_semi - f0.midi_semi) > 3.0f || std::abs(wt1 - wt0) > 0.15) continue;
            const float x0 = time_to_x(wt0);
            const float x1 = time_to_x(wt1);

            dl->AddLine(ImVec2(x0, midi_to_y(f0.midi_semi)), ImVec2(x1, midi_to_y(f1.midi_semi)),
                        detail::to_u32(th.text_disabled, 0.35f), 1.0f);
            if (t < curve.target_midi.size()) {
                dl->AddLine(ImVec2(x0, midi_to_y(curve.target_midi[t - 1])),
                            ImVec2(x1, midi_to_y(curve.target_midi[t])),
                            detail::to_u32(th.warning_gold, 0.95f), 2.0f);
            }
        }
    }

    // Marquee selection box overlay
    if (blob_box_selecting_ && blob_box_moved_) {
        dl->AddRectFilled(ImVec2(bx_lo, by_lo), ImVec2(bx_hi, by_hi), detail::to_u32(th.accent, 0.18f), 2.0f);
        dl->AddRect(ImVec2(bx_lo, by_lo), ImVec2(bx_hi, by_hi), detail::to_u32(th.accent, 0.92f), 2.0f, 1.5f);
    } else if (selected_blob_ids_.size() > 1) {
        // Subtle bounding bracket around multiselected pitch group showing outer stretch bounds
        float gx0 = 1e9f, gx1 = -1e9f, gy0 = 1e9f, gy1 = -1e9f;
        const float bh = std::max(8.5f, row_h * 0.88f);
        for (const auto& b : pt.blobs) {
            if (!selected_blob_ids_.count(b.id)) continue;
            gx0 = std::min(gx0, time_to_x(b.start_sec + b.time_offset_start));
            gx1 = std::max(gx1, time_to_x(b.end_sec + b.time_offset_end));
            const float cy = midi_to_y(b.target_semi);
            gy0 = std::min(gy0, cy - bh * 0.65f);
            gy1 = std::max(gy1, cy + bh * 0.65f);
        }
        if (gx1 > gx0 && gx1 >= g_min.x && gx0 <= g_max.x) {
            const float cx0 = std::max(g_min.x, gx0 - 3.0f);
            const float cx1 = std::min(g_max.x, gx1 + 3.0f);
            const float cy0 = std::max(g_min.y + 1.0f, gy0 - 3.0f);
            const float cy1 = std::min(g_max.y - 1.0f, gy1 + 3.0f);
            dl->AddRectFilled(ImVec2(cx0, cy0), ImVec2(cx1, cy1), detail::to_u32(th.warning_gold, 0.06f), 4.0f);
            dl->AddRect(ImVec2(cx0, cy0), ImVec2(cx1, cy1), detail::to_u32(th.warning_gold, 0.65f), 4.0f, 1.2f);
            dl->AddRectFilled(ImVec2(cx0 - 1.0f, 0.5f * (cy0 + cy1) - 8.0f), ImVec2(cx0 + 2.5f, 0.5f * (cy0 + cy1) + 8.0f),
                              detail::to_u32(th.warning_gold, 0.90f), 1.5f);
            dl->AddRectFilled(ImVec2(cx1 - 2.5f, 0.5f * (cy0 + cy1) - 8.0f), ImVec2(cx1 + 1.0f, 0.5f * (cy0 + cy1) + 8.0f),
                              detail::to_u32(th.warning_gold, 0.90f), 1.5f);
        }
    }

    // Playhead (aligned pixel-for-pixel with top track list!)
    const float px = time_to_x(audio_.position_seconds());
    dl->AddLine(ImVec2(px, g_min.y), ImVec2(px, g_max.y), detail::to_u32(th.playhead), 1.8f);
    dl->PopClipRect();
    dl->AddRect(g_min, g_max, detail::to_u32(th.border));

    // Interactive Mouse Handling on Melodyne Canvas
    ImGui::SetCursorScreenPos(g_min);
    ImGui::InvisibleButton("##melodyne_canvas_hit", ImVec2(canvas_w, canvas_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle | ImGuiButtonFlags_MouseButtonRight);

    if (ImGui::IsItemHovered()) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            pitch_view_center_midi_ = std::clamp(pitch_view_center_midi_ + io.MouseDelta.y / row_h, 24.0f, 96.0f);
            const float max_s = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_s);
        }
        if (std::abs(io.MouseWheel) > 0.0f) {
            if (io.KeyCtrl) {
                pitch_row_height_px_ = std::clamp(pitch_row_height_px_ + io.MouseWheel * 1.5f, 9.0f, 28.0f);
            } else if (io.KeyShift) {
                pitch_view_center_midi_ = std::clamp(pitch_view_center_midi_ + io.MouseWheel * 1.5f, 24.0f, 96.0f);
            } else {
                // Consistent MouseWheel horizontal zoom at cursor, synced with top timeline!
                const double anchor_t = x_to_time(mp.x);
                const float new_px    = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
                project_.ui.timeline_px_per_sec = new_px;
                const float nm = std::max(0.0f, static_cast<float>(dur) - (canvas_w / new_px) * 0.98f);
                timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - g_min.x) / new_px), 0.0f, nm);
            }
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            const float max_s = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_s);
        }

        if (blob_drag_mode_ == BlobDragMode::None && !blob_box_selecting_) {
            if (hov_edge == BlobDragMode::ResizeLeft || hov_edge == BlobDragMode::ResizeRight) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            } else if (hov_id >= 0 && pitch_tool_ == PitchEditorTool::Select) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
            }
            if (hov_id >= 0) {
                for (const auto& b : pt.blobs) {
                    if (b.id == hov_id) {
                        const char* hint = (hov_edge == BlobDragMode::ResizeLeft || hov_edge == BlobDragMode::ResizeRight)
                                               ? "Drag edge to stretch timing (Group stretch if multiselected)"
                                               : "Drag up/down to shift pitch | Double-click to snap | Shift+Click multiselect";
                        ImGui::SetTooltip("%s (%+.0fc, shift %+.2fst, %.2fs)\n%s",
                                          midi_pitch_display_name(static_cast<int>(std::lround(b.target_semi))).c_str(),
                                          (b.target_semi - std::round(b.target_semi)) * 100.0f,
                                          b.target_semi - b.detected_semi,
                                          (b.end_sec + b.time_offset_end) - (b.start_sec + b.time_offset_start),
                                          hint);
                        break;
                    }
                }
            }
        }

        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hov_id >= 0) {
            audio_.stop_note_audition();
            blob_audition_started_     = false;
            blob_audition_uses_edited_ = false;
            const auto before = pt;
            double d0 = 1e9, d1 = -1e9;
            for (auto& b : pt.blobs) {
                if (b.id == hov_id || selected_blob_ids_.count(b.id)) {
                    b.target_semi      = snap_midi_to_scale_mask(b.detected_semi, scale_mask);
                    b.pitch_center_pct = 100.0f;
                    b.sync_edited_state();
                    d0 = std::min(d0, b.start_sec + b.time_offset_start);
                    d1 = std::max(d1, b.end_sec + b.time_offset_end);
                }
            }
            history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Snap Pitch Blob", before, pt));
            if (d1 > d0) apply_pitch_dirty_region(sk, d0, d1);
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (hov_id >= 0 && pitch_tool_ == PitchEditorTool::Split) {
                const auto before = pt;
                double d0 = 1e9, d1 = -1e9;
                for (const auto& b : pt.blobs) {
                    if (b.id == hov_id) { d0 = b.start_sec + b.time_offset_start; d1 = b.end_sec + b.time_offset_end; break; }
                }
                const int new_id  = split_pitch_blob(pt, hov_id, x_to_time(mp.x));
                if (new_id >= 0) {
                    selected_blob_ids_.clear();
                    selected_blob_ids_.insert(new_id);
                    selected_blob_id_ = new_id;
                    history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(sk, "Split Pitch Blob", before, pt));
                    if (d1 > d0) apply_pitch_dirty_region(sk, d0, d1);
                }
            } else if (hov_id >= 0) {
                if (io.KeyShift) {
                    if (selected_blob_ids_.count(hov_id)) {
                        selected_blob_ids_.erase(hov_id);
                        selected_blob_id_ = selected_blob_ids_.empty() ? -1 : *selected_blob_ids_.begin();
                    } else {
                        selected_blob_ids_.insert(hov_id);
                        selected_blob_id_ = hov_id;
                    }
                } else {
                    if (!selected_blob_ids_.count(hov_id)) {
                        selected_blob_ids_.clear();
                        selected_blob_ids_.insert(hov_id);
                    }
                    selected_blob_id_          = hov_id;
                    blob_drag_mode_            = hov_edge;
                    blob_drag_id_              = hov_id;
                    blob_drag_start_x_         = mp.x;
                    blob_drag_start_y_         = mp.y;
                    blob_drag_moved_           = false;
                    blob_audition_started_     = false;
                    blob_audition_uses_edited_ = false;
                    blob_drag_before_track_    = pt;

                    // Compute anchor blob values AND group bounding time span [grp_t0, grp_t1] & raw source span!
                    double gt0 = 1e9, gt1 = -1e9;
                    double st0 = 1e9, st1 = -1e9;
                    for (const auto& b : pt.blobs) {
                        if (selected_blob_ids_.count(b.id)) {
                            gt0 = std::min(gt0, b.start_sec + b.time_offset_start);
                            gt1 = std::max(gt1, b.end_sec + b.time_offset_end);
                            st0 = std::min(st0, b.start_sec);
                            st1 = std::max(st1, b.end_sec);
                        }
                        if (b.id == hov_id) {
                            blob_drag_orig_semi_      = b.target_semi;
                            blob_drag_anchor_det_     = b.detected_semi;
                            blob_drag_anchor_fmt_     = b.formant_semi;
                            blob_drag_anchor_gain_db_ = b.gain_db;
                            blob_drag_orig_edge_      = (hov_edge == BlobDragMode::ResizeLeft)
                                                            ? (b.start_sec + b.time_offset_start)
                                                            : (b.end_sec + b.time_offset_end);
                            if (selected_blob_ids_.size() <= 1) {
                                st0 = b.start_sec;
                                st1 = b.end_sec;
                            }
                        }
                    }
                    blob_drag_grp_t0_      = gt0;
                    blob_drag_grp_t1_      = gt1;
                    blob_drag_orig_src_t0_ = st0;
                    blob_drag_orig_src_t1_ = st1;

                    // Immediately start click-and-hold preview!
                    // - Multiselected notes: ALWAYS loop the entire selected phrase (`LoopWholeNote`).
                    // - Single note body: sustain seamlessly in the middle (`SustainMiddle`).
                    // - Single note edge: loop the whole note (`LoopWholeNote`).
                    const bool is_group    = (selected_blob_ids_.size() > 1);
                    const float master_tr  = sess.master.transpose_semitones + sess.master.fine_cents * 0.01f;
                    const float global_tr  = at.whole_stem_shift_semi + at.whole_stem_fine_cents * 0.01f + master_tr;
                    const float aud_f0     = 440.0f * std::pow(2.0f, (blob_drag_anchor_det_ - 69.0f) / 12.0f);
                    const float base_gain  = std::max(0.75f, sess.track_mixer[si].gain);
                    const auto& src_stem   = sess.active_stems()[si];

                    if (is_group) {
                        const bool use_baked = !sess.pitch_edited_stems[si].empty() &&
                                               !pitch_render_busy_.load(std::memory_order_acquire) &&
                                               gt1 > gt0 + 0.02;
                        if (use_baked) {
                            const auto clip = slice_stereo_buffer(sess.pitch_edited_stems[si], gt0, gt1);
                            audio_.start_note_audition(NoteAuditionMode::LoopWholeNote, clip, aud_f0,
                                                       master_tr, 0.0f, at.preserve_formants, 1.0f, base_gain);
                            blob_audition_started_     = true;
                            blob_audition_uses_edited_ = true;
                        } else if (!src_stem.empty() && st1 > st0 + 0.02) {
                            const auto clip = slice_stereo_buffer(src_stem, st0, st1);
                            const float init_sh  = (blob_drag_orig_semi_ - blob_drag_anchor_det_) + global_tr;
                            const float init_fmt = at.formant_shift_semi + blob_drag_anchor_fmt_;
                            const float init_str = static_cast<float>(std::clamp((gt1 - gt0) / std::max(0.03, st1 - st0), 0.35, 2.80));
                            audio_.start_note_audition(NoteAuditionMode::LoopWholeNote, clip, aud_f0,
                                                       init_sh, init_fmt, at.preserve_formants, init_str, base_gain);
                            blob_audition_started_     = true;
                            blob_audition_uses_edited_ = false;
                        }
                    } else if (!src_stem.empty() && st1 > st0 + 0.02) {
                        const auto clip = slice_stereo_buffer(src_stem, st0, st1);
                        const float init_sh  = (blob_drag_orig_semi_ - blob_drag_anchor_det_) + global_tr;
                        const float init_fmt = at.formant_shift_semi + blob_drag_anchor_fmt_;
                        const float aud_gain = base_gain * std::pow(10.0f, std::clamp(blob_drag_anchor_gain_db_, -18.0f, 12.0f) / 20.0f);
                        const float init_str = static_cast<float>(std::clamp((gt1 - gt0) / std::max(0.03, st1 - st0), 0.35, 2.80));
                        const auto mode      = (hov_edge == BlobDragMode::MovePitch)
                                                   ? NoteAuditionMode::SustainMiddle
                                                   : NoteAuditionMode::LoopWholeNote;
                        audio_.start_note_audition(mode, clip, aud_f0, init_sh, init_fmt, at.preserve_formants,
                                                   (mode == NoteAuditionMode::LoopWholeNote) ? init_str : 1.0f, aud_gain);
                        blob_audition_started_     = true;
                        blob_audition_uses_edited_ = false;
                    }
                }
            } else {
                // Start marquee box multiselect (if released without dragging >= 4px, acts as click-to-seek!)
                blob_box_selecting_ = true;
                blob_box_moved_     = false;
                blob_box_start_     = mp;
                blob_box_end_       = mp;
            }
        }
    }

    // Marquee Box Selection Update & Commit
    if (blob_box_selecting_) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            blob_box_end_ = mp;
            if (!blob_box_moved_ &&
                (std::abs(mp.x - blob_box_start_.x) >= 4.0f || std::abs(mp.y - blob_box_start_.y) >= 4.0f)) {
                blob_box_moved_ = true;
            }
        } else {
            if (blob_box_moved_) {
                if (!io.KeyShift) selected_blob_ids_.clear();
                const float xlo = std::min(blob_box_start_.x, blob_box_end_.x);
                const float xhi = std::max(blob_box_start_.x, blob_box_end_.x);
                const float ylo = std::min(blob_box_start_.y, blob_box_end_.y);
                const float yhi = std::max(blob_box_start_.y, blob_box_end_.y);
                for (const auto& b : pt.blobs) {
                    const float x0 = time_to_x(b.start_sec + b.time_offset_start);
                    const float x1 = time_to_x(b.end_sec + b.time_offset_end);
                    const float cy = midi_to_y(b.target_semi);
                    const float bh = std::max(8.5f, row_h * 0.88f);
                    if (x1 >= xlo && x0 <= xhi && (cy + bh * 0.5f) >= ylo && (cy - bh * 0.5f) <= yhi) {
                        selected_blob_ids_.insert(b.id);
                    }
                }
                selected_blob_id_ = selected_blob_ids_.empty() ? -1 : *selected_blob_ids_.begin();
            } else {
                if (!io.KeyShift) {
                    selected_blob_ids_.clear();
                    selected_blob_id_ = -1;
                }
                audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
            }
            blob_box_selecting_ = false;
            blob_box_moved_     = false;
        }
    }

    // Pure Delta-Based Single & Group Pitch Shift + Group Proportional Time-Stretch (3px deadzone)
    // WITH Immediate Click-Hold Preview:
    //   - Single note body -> continuous middle sustain loop (`SustainMiddle`)
    //   - Single note edge OR any multiselected group -> whole-note / whole-phrase loop (`LoopWholeNote`)
    //   - Magnetic snap back to exact original pitch/timing restores untouched state (`user_edited = false`)!
    if (blob_drag_mode_ != BlobDragMode::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const float dx_px = mp.x - blob_drag_start_x_;
        const float dy_px = mp.y - blob_drag_start_y_;
        if (!blob_drag_moved_ && (std::abs(dx_px) >= 3.0f || std::abs(dy_px) >= 3.0f)) {
            blob_drag_moved_ = true;
        }
        if (blob_drag_moved_) {
            const bool  is_group  = (selected_blob_ids_.size() > 1);
            const float master_tr = sess.master.transpose_semitones + sess.master.fine_cents * 0.01f;
            const float global_tr = at.whole_stem_shift_semi + at.whole_stem_fine_cents * 0.01f + master_tr;
            const float base_gain = std::max(0.75f, sess.track_mixer[si].gain);
            const float aud_fmt   = at.formant_shift_semi + blob_drag_anchor_fmt_;
            const float aud_gain  = is_group
                                        ? base_gain
                                        : (base_gain * std::pow(10.0f, std::clamp(blob_drag_anchor_gain_db_, -18.0f, 12.0f) / 20.0f));
            const bool  free_tune = (io.KeyAlt || io.KeyShift);

            if (blob_drag_mode_ == BlobDragMode::MovePitch) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
                const float raw_delta  = -(dy_px / row_h); // up = positive semitones
                const float anchor_raw = std::clamp(blob_drag_orig_semi_ + raw_delta, 24.0f, 104.0f);
                const float orig_det   = blob_drag_anchor_det_;
                float anchor_tgt = 0.0f;
                if (free_tune) {
                    anchor_tgt = (std::abs(anchor_raw - orig_det) <= 0.14f) ? orig_det : anchor_raw;
                } else {
                    // Magnetically snap back onto original detected pitch when returning to the original row
                    anchor_tgt = (std::abs(anchor_raw - orig_det) <= 0.45f)
                                     ? orig_det
                                     : snap_midi_to_scale_mask(anchor_raw, scale_mask);
                }
                const float eff_delta = anchor_tgt - blob_drag_orig_semi_;

                bool anchor_unchanged = false;
                for (size_t bi = 0; bi < pt.blobs.size() && bi < blob_drag_before_track_.blobs.size(); ++bi) {
                    auto& b = pt.blobs[bi];
                    const auto& orig_b = blob_drag_before_track_.blobs[bi];
                    if (selected_blob_ids_.count(b.id) || b.id == blob_drag_id_) {
                        float nt = std::clamp(orig_b.target_semi + eff_delta, 24.0f, 104.0f);
                        if ((!free_tune && std::abs(nt - b.detected_semi) <= 0.08f) ||
                            std::abs(nt - b.detected_semi) <= 0.015f) {
                            nt = b.detected_semi;
                        }
                        if (std::abs(nt - b.target_semi) > 1e-4f) pitch_curve_dirty_ = true;
                        b.target_semi = nt;
                        b.sync_edited_state();
                        if (b.id == blob_drag_id_) anchor_unchanged = !b.user_edited;
                    }
                }

                // Live Pitch Preview update (SustainMiddle for single note, LoopWholeNote for multiselect group!)
                if (blob_audition_started_) {
                    if (is_group && blob_audition_uses_edited_) {
                        audio_.update_note_audition(eff_delta + master_tr, 0.0f, 1.0f, base_gain);
                    } else if (is_group) {
                        const float init_str = static_cast<float>(std::clamp(
                            (blob_drag_grp_t1_ - blob_drag_grp_t0_) / std::max(0.03, blob_drag_orig_src_t1_ - blob_drag_orig_src_t0_),
                            0.35, 2.80));
                        const float live_shift = (anchor_tgt - orig_det) + global_tr;
                        audio_.update_note_audition(live_shift, aud_fmt, init_str, aud_gain);
                    } else {
                        const float live_shift = (anchor_tgt - orig_det) + global_tr;
                        audio_.update_note_audition(live_shift, aud_fmt, 1.0f, aud_gain);
                    }
                }

                if (is_group) {
                    const float anchor_rel = anchor_tgt - orig_det;
                    if (std::abs(anchor_rel) <= 0.015f) {
                        ImGui::SetTooltip("Group (%zu notes): Original Pitch (Looping)", selected_blob_ids_.size());
                    } else {
                        ImGui::SetTooltip("Group (%zu notes): %+.2f st (Alt = free micro-tune)",
                                          selected_blob_ids_.size(), anchor_rel);
                    }
                } else {
                    const std::string nname = midi_pitch_display_name(static_cast<int>(std::lround(anchor_tgt)));
                    if (anchor_unchanged || std::abs(anchor_tgt - orig_det) <= 0.015f) {
                        ImGui::SetTooltip("Original: %s (unchanged)", nname.c_str());
                    } else {
                        ImGui::SetTooltip("Target: %s (%+.2f st)", nname.c_str(), anchor_tgt - orig_det);
                    }
                }
            } else {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                const double dx_s     = static_cast<double>(dx_px) / px_per_s;
                const double orig_tol = std::max(0.025, 8.0 / static_cast<double>(px_per_s));
                double live_stretch_ratio = 1.0;
                double live_group_scale   = 1.0;

                if (is_group && blob_drag_grp_t1_ > blob_drag_grp_t0_ + 0.05) {
                    const double orig_span = blob_drag_grp_t1_ - blob_drag_grp_t0_;
                    const double raw_t0    = std::clamp(blob_drag_grp_t0_ + dx_s, 0.0, dur);
                    const double raw_t1    = std::clamp(blob_drag_grp_t1_ + dx_s, 0.0, dur);

                    double new_t0 = blob_drag_grp_t0_;
                    double new_t1 = blob_drag_grp_t1_;
                    if (blob_drag_mode_ == BlobDragMode::ResizeLeft) {
                        const double cand = (std::abs(raw_t0 - blob_drag_orig_src_t0_) <= orig_tol)
                                                ? blob_drag_orig_src_t0_
                                                : snap_time_to_grid(raw_t0, bg, dur, io.KeyAlt);
                        new_t0 = std::clamp(cand, std::max(0.0, blob_drag_grp_t0_ - orig_span), blob_drag_grp_t1_ - 0.12);
                    } else {
                        const double cand = (std::abs(raw_t1 - blob_drag_orig_src_t1_) <= orig_tol)
                                                ? blob_drag_orig_src_t1_
                                                : snap_time_to_grid(raw_t1, bg, dur, io.KeyAlt);
                        new_t1 = std::clamp(cand, blob_drag_grp_t0_ + 0.12, std::min(dur, blob_drag_grp_t1_ + orig_span));
                    }

                    const double new_span = std::max(0.10, new_t1 - new_t0);
                    const double scale    = std::clamp(new_span / orig_span, 0.40, 2.50);
                    const double src_span = std::max(0.05, blob_drag_orig_src_t1_ - blob_drag_orig_src_t0_);
                    live_group_scale      = std::clamp(scale, 0.35, 2.80);
                    live_stretch_ratio    = std::clamp(new_span / src_span, 0.35, 2.80);

                    const bool back_to_orig_span =
                        std::abs(new_t0 - blob_drag_orig_src_t0_) <= 0.004 &&
                        std::abs(new_t1 - blob_drag_orig_src_t1_) <= 0.004;

                    for (size_t bi = 0; bi < pt.blobs.size() && bi < blob_drag_before_track_.blobs.size(); ++bi) {
                        auto& b = pt.blobs[bi];
                        const auto& orig_b = blob_drag_before_track_.blobs[bi];
                        if (!selected_blob_ids_.count(b.id)) continue;
                        if (back_to_orig_span) {
                            b.time_offset_start = 0.0;
                            b.time_offset_end   = 0.0;
                        } else {
                            const double ob_s = orig_b.start_sec + orig_b.time_offset_start;
                            const double ob_e = orig_b.end_sec + orig_b.time_offset_end;
                            const double nb_s = new_t0 + (ob_s - blob_drag_grp_t0_) * scale;
                            const double nb_e = std::max(nb_s + 0.03, new_t0 + (ob_e - blob_drag_grp_t0_) * scale);
                            b.time_offset_start = (std::abs(nb_s - b.start_sec) <= 0.004) ? 0.0 : (nb_s - b.start_sec);
                            b.time_offset_end   = (std::abs(nb_e - b.end_sec) <= 0.004) ? 0.0 : (nb_e - b.end_sec);
                        }
                        b.sync_edited_state();
                    }
                    if (back_to_orig_span) {
                        ImGui::SetTooltip("Group (%zu notes): Original Timing (%.2fs)", selected_blob_ids_.size(), new_span);
                    } else {
                        ImGui::SetTooltip("Stretch Group (%zu notes): %.2fx (%.2fs -> %.2fs)",
                                          selected_blob_ids_.size(), live_stretch_ratio, src_span, new_span);
                    }
                } else {
                    const double raw_edge = std::clamp(blob_drag_orig_edge_ + dx_s, 0.0, dur);
                    for (size_t bi = 0; bi < pt.blobs.size() && bi < blob_drag_before_track_.blobs.size(); ++bi) {
                        auto& b = pt.blobs[bi];
                        if (b.id != blob_drag_id_) continue;
                        const double nat_edge = (blob_drag_mode_ == BlobDragMode::ResizeLeft) ? b.start_sec : b.end_sec;
                        const bool hit_orig   = (std::abs(raw_edge - nat_edge) <= orig_tol);
                        const double snp_edge = hit_orig ? nat_edge : snap_time_to_grid(raw_edge, bg, dur, io.KeyAlt);
                        if (blob_drag_mode_ == BlobDragMode::ResizeLeft) {
                            const double nt = std::clamp(snp_edge, std::max(0.0, b.start_sec - 0.50), b.end_sec + b.time_offset_end - 0.04);
                            b.time_offset_start = (std::abs(nt - b.start_sec) <= 0.004) ? 0.0 : (nt - b.start_sec);
                        } else {
                            const double nt = std::clamp(snp_edge, b.start_sec + b.time_offset_start + 0.04, std::min(dur, b.end_sec + 0.50));
                            b.time_offset_end = (std::abs(nt - b.end_sec) <= 0.004) ? 0.0 : (nt - b.end_sec);
                        }
                        b.sync_edited_state();
                        const double cur_dur = std::max(0.03, (b.end_sec + b.time_offset_end) - (b.start_sec + b.time_offset_start));
                        const double src_dur = std::max(0.03, b.end_sec - b.start_sec);
                        live_stretch_ratio   = std::clamp(cur_dur / src_dur, 0.35, 2.80);
                        if (std::abs(b.time_offset_start) <= 0.002 && std::abs(b.time_offset_end) <= 0.002) {
                            ImGui::SetTooltip("Length: %.2fs (Original)", cur_dur);
                        } else {
                            ImGui::SetTooltip("Length: %.2fs (%.2fx)", cur_dur, live_stretch_ratio);
                        }
                        break;
                    }
                }

                // Live Whole-Note / Whole-Group Looping Stretch Preview update!
                if (blob_audition_started_) {
                    if (is_group && blob_audition_uses_edited_) {
                        audio_.update_note_audition(master_tr, 0.0f, static_cast<float>(live_group_scale), base_gain);
                    } else {
                        const float keep_shift = (blob_drag_orig_semi_ - blob_drag_anchor_det_) + global_tr;
                        audio_.update_note_audition(keep_shift, aud_fmt, static_cast<float>(live_stretch_ratio), aud_gain);
                    }
                }
            }
        }
    } else if (blob_drag_mode_ != BlobDragMode::None) {
        audio_.stop_note_audition();
        blob_audition_started_     = false;
        blob_audition_uses_edited_ = false;
        if (blob_drag_moved_) {
            bool any_changed = false;
            double d0 = 1e9, d1 = -1e9;
            for (size_t bi = 0; bi < pt.blobs.size() && bi < blob_drag_before_track_.blobs.size(); ++bi) {
                const auto& b  = pt.blobs[bi];
                const auto& ob = blob_drag_before_track_.blobs[bi];
                if (selected_blob_ids_.count(b.id) || b.id == blob_drag_id_) {
                    if (std::abs(b.target_semi - ob.target_semi) > 1e-4f ||
                        std::abs(b.time_offset_start - ob.time_offset_start) > 1e-4 ||
                        std::abs(b.time_offset_end - ob.time_offset_end) > 1e-4 ||
                        b.user_edited != ob.user_edited) {
                        any_changed = true;
                    }
                    d0 = std::min({d0, b.start_sec, ob.start_sec + ob.time_offset_start, b.start_sec + b.time_offset_start});
                    d1 = std::max({d1, b.end_sec, ob.end_sec + ob.time_offset_end, b.end_sec + b.time_offset_end});
                }
            }
            if (any_changed) {
                history_.record_applied(std::make_unique<PitchTrackTransitionCommand>(
                    sk, selected_blob_ids_.size() > 1 ? "Edit Pitch Group" : "Edit Pitch Blob",
                    blob_drag_before_track_, pt));
                if (d1 > d0) apply_pitch_dirty_region(sk, d0, d1);
            }
        }
        blob_drag_mode_  = BlobDragMode::None;
        blob_drag_id_    = -1;
        blob_drag_moved_ = false;
    }
}

void WorkstationUI::render_tab_chords_scale(float height) {
    auto& sess       = project_.session;
    const auto& th   = current_daw_theme();
    const auto& bg   = sess.active_beat_grid();
    const double dur = std::max(0.5, sess.active_duration_sec());
    const int tr     = static_cast<int>(std::lround(sess.master.transpose_semitones));

    if (!sess.harmony.analyzed) {
        ImGui::TextDisabled("Harmonic analysis not run yet.");
        if (ImGui::Button("Analyze Chords, Key & Sections Now")) {
            sess.analyze_harmony_and_sections();
        }
        return;
    }

    // Helpers for Roman numerals, chord notes/intervals, harmonic tinting, and reusable piano/guitar diagrams
    const int key_tonic = sess.harmony.key.tonic_pc;
    auto roman_for = [&](const ChordEvent& ch) -> std::string {
        if (ch.root_pc < 0) return "";
        static const char* kMajDeg[12] = {"I","bII","II","bIII","III","IV","#IV","V","bVI","VI","bVII","VII"};
        static const char* kMinDeg[12] = {"i","bii","ii","biii","iii","iv","#iv","v","bvi","vi","bvii","vii"};
        const int rel = ((ch.root_pc - key_tonic) % 12 + 12) % 12;
        const bool is_min = (!ch.quality.empty() && ch.quality[0] == 'm' && ch.quality.rfind("maj", 0) != 0) ||
                            ch.quality == "dim";
        std::string r = is_min ? kMinDeg[rel] : kMajDeg[rel];
        if (ch.quality == "dim") r += "o";
        else if (ch.quality == "aug") r += "+";
        else if (ch.quality == "7" || ch.quality == "m7") r += "7";
        else if (ch.quality == "maj7") r += "maj7";
        return r;
    };

    auto notes_for = [&](const ChordEvent& ch, bool with_iv) -> std::string {
        if (ch.root_pc < 0) return "No Chord";
        static const char* kIv[12] = {"R","b2","2","m3","3","4","b5","5","#5","6","b7","7"};
        const int root = ((ch.root_pc + tr) % 12 + 12) % 12;
        const uint16_t cm = chord_pitch_mask(ch, tr);
        std::string out;
        for (int off = 0; off < 12; ++off) {
            const int pc = (root + off) % 12;
            if ((cm & (1u << pc)) == 0) continue;
            if (!out.empty()) out += with_iv ? "  " : " ";
            out += pitch_class_name(pc);
            if (with_iv) {
                out += "(";
                out += kIv[off];
                out += ")";
            }
        }
        return out;
    };

    auto chord_tint = [&](const ChordEvent& ch) -> ImVec4 {
        if (ch.root_pc < 0) return th.bg_panel;
        const int rel = ((ch.root_pc - key_tonic) % 12 + 12) % 12;
        if (rel == 0) return detail::mix_col(th.bg_header, th.accent, 0.22f);
        if (rel == 5 || rel == 2) return detail::mix_col(th.bg_header, th.cta_green, 0.19f);
        if (rel == 7 || rel == 11) return detail::mix_col(th.bg_header, th.warning_gold, 0.19f);
        if (rel == 9 || rel == 4) return detail::mix_col(th.bg_header, detail::rgb(168, 124, 224), 0.18f);
        return detail::mix_col(th.bg_header, detail::rgb(220, 126, 98), 0.16f);
    };

    auto draw_piano_kb = [&](ImDrawList* dl, ImVec2 k0, float kb_w, float kb_h, int n_oct,
                             uint16_t s_mask, uint16_t c_mask, int root_pc, bool show_lbls, bool show_scale_dots) {
        if (kb_w < 24.0f || kb_h < 16.0f) return;
        static constexpr int kWhitePcs[7]   = {0, 2, 4, 5, 7, 9, 11};
        static constexpr int kBlackAfter[5] = {0, 1, 3, 4, 5};
        static constexpr int kBlackPcs[5]   = {1, 3, 6, 8, 10};
        const float wk_w = kb_w / static_cast<float>(n_oct * 7);
        const ImVec4 white_base = th.is_light ? ImVec4(0.97f, 0.98f, 0.99f, 1.0f) : ImVec4(0.84f, 0.86f, 0.90f, 1.0f);
        const ImVec4 black_base = ImVec4(0.11f, 0.12f, 0.15f, 1.0f);
        const float rnd = (wk_w >= 14.0f) ? 2.5f : 1.0f;

        for (int oct = 0; oct < n_oct; ++oct) {
            for (int wi = 0; wi < 7; ++wi) {
                const int pc  = kWhitePcs[wi];
                const int idx = oct * 7 + wi;
                const ImVec2 p0(k0.x + idx * wk_w, k0.y);
                const ImVec2 p1(p0.x + std::max(1.5f, wk_w - (wk_w >= 8.0f ? 1.0f : 0.5f)), k0.y + kb_h);
                const bool in_ch = (c_mask & (1u << pc)) != 0;
                const bool in_sc = (s_mask & (1u << pc)) != 0;
                const bool is_rt = (pc == root_pc);
                ImVec4 col = white_base;
                if (is_rt) col = th.warning_gold;
                else if (in_ch) col = th.accent;
                else if (in_sc && show_scale_dots) col = detail::mix_col(white_base, th.accent, 0.15f);
                dl->AddRectFilled(p0, p1, detail::to_u32(col), rnd, ImDrawFlags_RoundCornersBottom);
                dl->AddRect(p0, p1, detail::to_u32(th.border, 0.78f), rnd, 1.0f, ImDrawFlags_RoundCornersBottom);
                if (show_scale_dots && in_sc && !in_ch && wk_w >= 10.0f) {
                    const float dot_y = (show_lbls && kb_h >= 46.0f) ? (p1.y - 22.0f) : (p1.y - 7.5f);
                    dl->AddCircleFilled(ImVec2(0.5f * (p0.x + p1.x), dot_y), std::min(3.0f, wk_w * 0.14f),
                                        detail::to_u32(th.accent, 0.90f));
                }
                if (show_lbls && wk_w >= 14.0f && kb_h >= 42.0f) {
                    const char* nn = pitch_class_name(pc);
                    const float tw = ImGui::CalcTextSize(nn).x;
                    dl->AddText(ImVec2(0.5f * (p0.x + p1.x) - tw * 0.5f, p1.y - 16.0f),
                                detail::to_u32(detail::contrast_ink(col)), nn);
                }
            }
        }
        const float bk_w = wk_w * 0.62f;
        const float bk_h = kb_h * 0.60f;
        for (int oct = 0; oct < n_oct; ++oct) {
            for (int bi = 0; bi < 5; ++bi) {
                const int pc   = kBlackPcs[bi];
                const float cx = k0.x + (oct * 7 + kBlackAfter[bi] + 1) * wk_w;
                const ImVec2 p0(cx - bk_w * 0.5f, k0.y);
                const ImVec2 p1(cx + bk_w * 0.5f, k0.y + bk_h);
                const bool in_ch = (c_mask & (1u << pc)) != 0;
                const bool in_sc = (s_mask & (1u << pc)) != 0;
                const bool is_rt = (pc == root_pc);
                ImVec4 col = black_base;
                if (is_rt) col = th.warning_gold;
                else if (in_ch) col = th.accent;
                else if (in_sc && show_scale_dots) col = detail::mix_col(black_base, th.accent, 0.22f);
                dl->AddRectFilled(p0, p1, detail::to_u32(col), rnd * 0.8f, ImDrawFlags_RoundCornersBottom);
                dl->AddRect(p0, p1, detail::to_u32(th.border, 0.85f), rnd * 0.8f, 1.0f, ImDrawFlags_RoundCornersBottom);
                if (show_scale_dots && in_sc && !in_ch && bk_w >= 9.0f) {
                    dl->AddCircleFilled(ImVec2(cx, p1.y - 6.5f), std::min(2.8f, bk_w * 0.20f),
                                        detail::to_u32(th.accent, 0.85f));
                }
            }
        }
    };

    const int capo_fret     = std::clamp(project_.ui.guitar_capo_fret, 0, 11);
    const auto gtr_tuning   = static_cast<GuitarTuning>(std::clamp(project_.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
    const auto& tuning_spec = guitar_tuning_spec(gtr_tuning);
    const int gtr_tr        = tr - capo_fret;
    const int shape_lbl_tr  = gtr_tr + tuning_spec.shape_offset;

    // Pixel-exact horizontal alignment with top Track List, Pitch Editor & Spectrogram!
    const ImVec2 tab_p0    = ImGui::GetCursorScreenPos();
    const float panel_h    = std::max(115.0f, height - 6.0f);
    const float aligned_x0 = (studio_timeline_x0_ > tab_p0.x + 120.0f) ? studio_timeline_x0_ : (tab_p0.x + kStudioHeaderW);
    const float sidebar_w  = std::max(180.0f, aligned_x0 - tab_p0.x - 4.0f);
    const float canvas_w   = (studio_timeline_w_ > 180.0f)
                                 ? studio_timeline_w_
                                 : std::max(240.0f, ImGui::GetContentRegionAvail().x - (aligned_x0 - tab_p0.x) - 4.0f);

    const double play_s    = audio_.position_seconds();
    const float px_per_s   = std::clamp(project_.ui.timeline_px_per_sec, 18.0f, 600.0f);
    const float max_scroll = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
    timeline_scroll_s_     = std::clamp(timeline_scroll_s_, 0.0f, max_scroll);
    const double view_t0   = timeline_scroll_s_;
    const double view_t1   = view_t0 + canvas_w / px_per_s;
    auto time_to_x = [&](double t) -> float { return aligned_x0 + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time = [&](float x) -> double { return view_t0 + static_cast<double>(x - aligned_x0) / px_per_s; };

    const uint16_t scale_mask = scale_mode_pitch_mask(sess.harmony.key.tonic_pc + tr, sess.harmony.key.mode);

    // Determine live playhead chord + next chord + hovered chord on the Chords Track
    int cur_idx = -1, next_idx = -1;
    for (size_t i = 0; i < sess.harmony.chords.size(); ++i) {
        const auto& c = sess.harmony.chords[i];
        if (play_s >= c.start_sec && play_s < c.end_sec) { cur_idx = static_cast<int>(i); break; }
    }
    if (cur_idx >= 0 && cur_idx + 1 < static_cast<int>(sess.harmony.chords.size())) next_idx = cur_idx + 1;
    else if (cur_idx < 0 && !sess.harmony.chords.empty()) next_idx = 0;

    // Pre-compute track vertical split so hover detection works before drawing sidebar/detail panels
    const float track_h  = std::clamp(panel_h * 0.50f, 60.0f, 162.0f);
    const float detail_h = std::max(50.0f, panel_h - track_h - 6.0f);
    const ImVec2 tr_min(aligned_x0, tab_p0.y);
    const ImVec2 tr_max(aligned_x0 + canvas_w, tab_p0.y + track_h);

    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mp   = io.MousePos;
    const bool no_pop = !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
    int hov_idx = -1;
    if (no_pop && mp.x >= tr_min.x && mp.x <= tr_max.x && mp.y >= tr_min.y && mp.y <= tr_max.y) {
        const double ht = std::clamp(x_to_time(mp.x), 0.0, dur);
        for (size_t i = 0; i < sess.harmony.chords.size(); ++i) {
            if (ht >= sess.harmony.chords[i].start_sec && ht < sess.harmony.chords[i].end_sec) {
                hov_idx = static_cast<int>(i);
                break;
            }
        }
    }

    const int insp_idx          = (hov_idx >= 0) ? hov_idx : cur_idx;
    const ChordEvent* cur_ch    = (cur_idx >= 0) ? &sess.harmony.chords[static_cast<size_t>(cur_idx)] : nullptr;
    const ChordEvent* next_ch   = (next_idx >= 0) ? &sess.harmony.chords[static_cast<size_t>(next_idx)] : nullptr;
    const ChordEvent* insp_ch   = (insp_idx >= 0) ? &sess.harmony.chords[static_cast<size_t>(insp_idx)] : nullptr;
    const uint16_t chord_mask   = insp_ch ? chord_pitch_mask(*insp_ch, tr) : 0;
    const int chord_root_pc     = (insp_ch && insp_ch->root_pc >= 0) ? (((insp_ch->root_pc + tr) % 12 + 12) % 12) : -1;

    // ------------------------------------------------------------------------
    // 1. Left Sidebar (260px — aligned cleanly under Stem Mixer column!)
    // ------------------------------------------------------------------------
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::BeginChild("##ChordsSidebar", ImVec2(sidebar_w, panel_h), ImGuiChildFlags_Borders);
    {
        ImDrawList* sdl  = ImGui::GetWindowDrawList();
        const float cw   = std::max(80.0f, ImGui::GetContentRegionAvail().x);
        const ImVec2 cp0 = ImGui::GetCursorScreenPos();
        const ImVec2 cp1(cp0.x + cw, cp0.y + 46.0f);
        sdl->AddRectFilled(cp0, cp1, detail::to_u32(th.bg_lcd), 5.0f);
        sdl->AddRect(cp0, cp1, detail::to_u32(th.accent, 0.60f), 5.0f);
        const float split_x = cp0.x + cw * 0.56f;
        sdl->AddLine(ImVec2(split_x, cp0.y + 6.0f), ImVec2(split_x, cp1.y - 6.0f), detail::to_u32(th.border, 0.65f), 1.0f);
        sdl->AddText(ImVec2(cp0.x + 8.0f, cp0.y + 4.0f), detail::to_u32(th.text_disabled), "CURRENT");
        sdl->AddText(ImVec2(split_x + 8.0f, cp0.y + 4.0f), detail::to_u32(th.text_disabled), "NEXT");

        const std::string cur_lbl  = cur_ch ? cur_ch->label(tr) : "N";
        const std::string cur_rn   = cur_ch ? roman_for(*cur_ch) : "";
        const std::string next_lbl = next_ch ? next_ch->label(tr) : "-";
        sdl->PushClipRect(cp0, ImVec2(split_x - 2.0f, cp1.y), true);
        if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
        sdl->AddText(ImVec2(cp0.x + 8.0f, cp0.y + 19.0f), detail::to_u32(th.accent), cur_lbl.c_str());
        if (ui_fonts().title) ImGui::PopFont();
        if (!cur_rn.empty()) {
            const float rw = ImGui::CalcTextSize(cur_rn.c_str()).x;
            sdl->AddText(ImVec2(split_x - rw - 6.0f, cp0.y + 5.0f), detail::to_u32(th.warning_gold), cur_rn.c_str());
        }
        sdl->PopClipRect();

        sdl->PushClipRect(ImVec2(split_x + 2.0f, cp0.y), cp1, true);
        if (ui_fonts().title) ImGui::PushFont(ui_fonts().title);
        sdl->AddText(ImVec2(split_x + 8.0f, cp0.y + 19.0f), detail::to_u32(th.text_secondary), next_lbl.c_str());
        if (ui_fonts().title) ImGui::PopFont();
        sdl->PopClipRect();
        ImGui::Dummy(ImVec2(cw, 48.0f));

        // Key & Mode override controls
        static const char* kTonics[12] = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        int tonic_disp = ((sess.harmony.key.tonic_pc + tr) % 12 + 12) % 12;
        ImGui::SetNextItemWidth(52.0f);
        if (ImGui::Combo("##key_ton", &tonic_disp, kTonics, 12)) {
            const auto before = sess.harmony;
            sess.harmony.key.tonic_pc    = ((tonic_disp - tr) % 12 + 12) % 12;
            sess.harmony.key.user_edited = true;
            history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Key Tonic", before, sess.harmony));
            pitch_curve_dirty_ = true;
            capo_sugg_dirty_   = true;
            if (sess.pitch_tracks[static_cast<size_t>(project_.ui.selected_stem)].autotune.enabled) {
                schedule_async_pitch_render(project_.ui.selected_stem, /*immediate=*/true);
            }
        }
        ImGui::SameLine(0.0f, 4.0f);
        int mode_i = static_cast<int>(sess.harmony.key.mode);
        static const char* kModes[8] = {"Major","Minor","Dorian","Mixolydian","Phrygian","Lydian","Harmonic Minor","Chromatic"};
        ImGui::SetNextItemWidth(std::max(72.0f, cw - 56.0f));
        if (ImGui::Combo("##key_mode", &mode_i, kModes, 8)) {
            const auto before = sess.harmony;
            sess.harmony.key.mode        = static_cast<ScaleMode>(mode_i);
            sess.harmony.key.user_edited = true;
            history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Override Scale Mode", before, sess.harmony));
            pitch_curve_dirty_ = true;
            capo_sugg_dirty_   = true;
            if (sess.pitch_tracks[static_cast<size_t>(project_.ui.selected_stem)].autotune.enabled) {
                schedule_async_pitch_render(project_.ui.selected_stem, /*immediate=*/true);
            }
        }

        // Active Scale Notes strip (compact color-coded pills across full sidebar width)
        {
            std::vector<int> sc_pcs;
            const int base_t = ((sess.harmony.key.tonic_pc + tr) % 12 + 12) % 12;
            for (int off = 0; off < 12; ++off) {
                const int pc = (base_t + off) % 12;
                if (scale_mask & (1u << pc)) sc_pcs.push_back(pc);
            }
            if (!sc_pcs.empty()) {
                const ImVec2 sp0 = ImGui::GetCursorScreenPos();
                const float pw   = cw / static_cast<float>(sc_pcs.size());
                for (size_t i = 0; i < sc_pcs.size(); ++i) {
                    const int pc     = sc_pcs[i];
                    const bool is_rt = (pc == chord_root_pc);
                    const bool in_ch = (chord_mask & (1u << pc)) != 0;
                    const ImVec4 bgp = is_rt ? th.warning_gold : (in_ch ? th.accent : th.bg_canvas);
                    const ImVec2 a(sp0.x + i * pw + 1.0f, sp0.y);
                    const ImVec2 b(sp0.x + (i + 1) * pw - 1.0f, sp0.y + 18.0f);
                    sdl->AddRectFilled(a, b, detail::to_u32(bgp, (is_rt || in_ch) ? 0.92f : 0.85f), 3.0f);
                    const char* nn = pitch_class_name(pc);
                    const float tw = ImGui::CalcTextSize(nn).x;
                    sdl->AddText(ImVec2(0.5f * (a.x + b.x) - tw * 0.5f, a.y + 2.0f),
                                 detail::to_u32((is_rt || in_ch) ? detail::contrast_ink(bgp) : th.text_secondary), nn);
                }
                ImGui::Dummy(ImVec2(cw, 20.0f));
            }
        }

        // Chord Track inline voicing display toggle (Auto / Piano / Guitar / Text)
        {
            static const char* kModesLbl[4] = {"Auto", "Piano", "Guitar", "Text"};
            const float bw = (cw - 9.0f) * 0.25f;
            for (int m = 0; m < 4; ++m) {
                if (m > 0) ImGui::SameLine(0.0f, 3.0f);
                const bool on = (chord_voicing_mode_ == m);
                ImGui::PushStyleColor(ImGuiCol_Button, on ? th.accent : th.bg_button);
                ImGui::PushStyleColor(ImGuiCol_Text, on ? detail::contrast_ink(th.accent) : th.text_primary);
                if (ImGui::Button(kModesLbl[m], ImVec2(bw, 20.0f))) chord_voicing_mode_ = m;
                ImGui::PopStyleColor(2);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Choose voicing diagram shown inside each chord on the track");
        }

        // Tuning & Re-Analyze / Export buttons (export respects active guitar capo!)
        const float ref_a4 = 440.0f * std::pow(2.0f, sess.harmony.key.tuning_cents / 1200.0f);
        ImGui::TextDisabled("A4=%.1fHz (%+.1fc) | %zu ch", ref_a4, sess.harmony.key.tuning_cents, sess.harmony.chords.size());
        const float half_b = (cw - 4.0f) * 0.5f;
        if (ImGui::Button("Re-Analyze", ImVec2(half_b, 22.0f))) {
            sess.analyze_harmony_and_sections();
            pitch_curve_dirty_ = true;
            capo_sugg_dirty_   = true;
            if (sess.pitch_tracks[static_cast<size_t>(project_.ui.selected_stem)].autotune.enabled) {
                schedule_async_pitch_render(project_.ui.selected_stem, /*immediate=*/true);
            }
            status_msg_ = "Re-analyzed chords, key & sections -> " + sess.harmony.key.label(tr);
        }
        ImGui::SameLine(0.0f, 4.0f);
        if (ImGui::Button("Export .md", ImVec2(half_b, 22.0f))) {
            const auto dst = sess.source_path.empty()
                                 ? (std::filesystem::current_path() / "chords.md")
                                 : sess.source_path.parent_path() / (sess.source_path.stem().string() + "_chords.md");
            export_chord_chart(dst, sess.harmony, sess.active_beat_grid(),
                               sess.source_path.stem().string(), tr, false, capo_fret, gtr_tuning);
            status_msg_ = "Exported chord chart -> " + dst.filename().string();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();

    // ------------------------------------------------------------------------
    // 2. Right Upper Band: Timeline-Synced Interactive Chords Track (aligned 1:1 with top waveforms!)
    // ------------------------------------------------------------------------
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(tr_min, tr_max, detail::to_u32(th.bg_canvas), 4.0f);
    dl->PushClipRect(tr_min, tr_max, true);

    // Vertical beat & bar grid lines synced with top timeline
    for (double bt : bg.beats_sec) {
        if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
        const float bx = time_to_x(bt);
        dl->AddLine(ImVec2(bx, tr_min.y), ImVec2(bx, tr_max.y), detail::to_u32(th.grid_beat, 0.20f), 1.0f);
    }
    for (double bt : bg.downbeats_sec) {
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float bx = time_to_x(bt);
        dl->AddLine(ImVec2(bx, tr_min.y), ImVec2(bx, tr_max.y), detail::to_u32(th.grid_bar, 0.48f), 1.0f);
    }
    if (project_.ui.loop_enabled) {
        const float lx0 = time_to_x(project_.ui.loop_start_sec);
        const float lx1 = time_to_x(project_.ui.loop_end_sec);
        dl->AddRectFilled(ImVec2(std::max(tr_min.x, lx0), tr_min.y), ImVec2(std::min(tr_max.x, lx1), tr_max.y),
                          detail::to_u32(th.accent, 0.08f));
        dl->AddLine(ImVec2(lx0, tr_min.y), ImVec2(lx0, tr_max.y), detail::to_u32(th.accent, 0.72f), 1.4f);
        dl->AddLine(ImVec2(lx1, tr_min.y), ImVec2(lx1, tr_max.y), detail::to_u32(th.accent, 0.72f), 1.4f);
    }

    // Draw rich per-chord cards with inline voicing diagrams right on the Chords Track!
    for (size_t ci = 0; ci < sess.harmony.chords.size(); ++ci) {
        const auto& ch = sess.harmony.chords[ci];
        const float raw_x0 = time_to_x(ch.start_sec);
        const float raw_x1 = time_to_x(ch.end_sec);
        if (raw_x1 < tr_min.x || raw_x0 > tr_max.x) continue;

        const float x0 = std::max(tr_min.x, raw_x0);
        const float x1 = std::min(tr_max.x, raw_x1);
        const float cw = x1 - x0;
        if (cw <= 3.0f) continue;

        const bool is_cur = (static_cast<int>(ci) == cur_idx);
        const bool is_hov = (static_cast<int>(ci) == hov_idx);
        const ImVec2 c0(x0 + 1.5f, tr_min.y + 3.0f);
        const ImVec2 c1(x1 - 1.5f, tr_max.y - 3.0f);
        const float ch_in_w = c1.x - c0.x;
        const float ch_in_h = c1.y - c0.y;

        const ImVec4 tint = chord_tint(ch);
        const ImVec4 fill = is_cur ? detail::mix_col(tint, th.accent, 0.42f)
                                   : (is_hov ? detail::lift(tint, 0.08f) : tint);
        dl->AddRectFilled(c0, c1, detail::to_u32(fill, is_cur ? 0.96f : 0.88f), 4.0f);

        // Top chord header bar inside card
        const float hdr_h = std::min(22.0f, ch_in_h);
        const ImVec4 hdr_bg = is_cur ? th.accent : detail::lift(fill, 0.06f);
        dl->AddRectFilled(c0, ImVec2(c1.x, c0.y + hdr_h), detail::to_u32(hdr_bg, 0.95f), 4.0f, ImDrawFlags_RoundCornersTop);
        dl->AddRect(c0, c1,
                    detail::to_u32(is_hov ? th.text_primary : (is_cur ? th.warning_gold : th.border), (is_cur || is_hov) ? 0.98f : 0.78f),
                    4.0f, (is_cur || is_hov) ? 1.8f : 1.0f);

        dl->PushClipRect(ImVec2(c0.x + 2.0f, c0.y + 1.0f), ImVec2(c1.x - 2.0f, c1.y - 1.0f), true);
        const std::string lbl = ch.label(tr);
        const std::string rn  = roman_for(ch);
        const ImU32 hdr_txt   = detail::to_u32(is_cur ? detail::contrast_ink(th.accent) : th.text_primary);
        if (ch_in_w >= 14.0f) {
            dl->AddText(ImVec2(c0.x + 5.0f, c0.y + 3.0f), hdr_txt, lbl.c_str());
            if (ch_in_w >= 64.0f && !rn.empty()) {
                const float rw = ImGui::CalcTextSize(rn.c_str()).x;
                if (ImGui::CalcTextSize(lbl.c_str()).x + rw + 14.0f < ch_in_w) {
                    dl->AddText(ImVec2(c1.x - rw - 5.0f, c0.y + 3.0f),
                                detail::to_u32(is_cur ? detail::contrast_ink(th.accent) : th.warning_gold, 0.92f),
                                rn.c_str());
                }
            }
        }

        // Body of chord card: chord notes + inline mini Piano / Guitar voicing diagrams!
        const float body_y = c0.y + hdr_h + 3.0f;
        const float body_h = c1.y - body_y - 3.0f;
        if (ch.root_pc >= 0 && body_h >= 16.0f && ch_in_w >= 34.0f) {
            const uint16_t cm = chord_pitch_mask(ch, tr);
            const int rpc     = ((ch.root_pc + tr) % 12 + 12) % 12;
            const std::string nt_str = notes_for(ch, false);

            float diag_y = body_y;
            if (body_h >= 46.0f && ch_in_w >= 54.0f) {
                dl->AddText(ImVec2(c0.x + 5.0f, body_y), detail::to_u32(th.text_secondary, 0.92f), nt_str.c_str());
                diag_y = body_y + 15.0f;
            }
            const float diag_h = c1.y - diag_y - 3.0f;
            const float diag_w = ch_in_w - 10.0f;

            if (chord_voicing_mode_ == 3 || diag_h < 26.0f || diag_w < 38.0f) {
                // Compact text-only mode or narrow card: show chord tones cleanly
                if (diag_y == body_y && ch_in_w >= 34.0f) {
                    dl->AddText(ImVec2(c0.x + 5.0f, body_y), detail::to_u32(th.text_secondary, 0.92f), nt_str.c_str());
                }
                if (body_h >= 34.0f && !rn.empty() && ch_in_w >= 48.0f) {
                    dl->AddText(ImVec2(c0.x + 5.0f, body_y + 16.0f), detail::to_u32(th.text_disabled), notes_for(ch, true).c_str());
                }
            } else if (chord_voicing_mode_ == 1) {
                // Piano inside every chord block
                const float pw = std::min(diag_w, diag_h * 2.6f);
                draw_piano_kb(dl, ImVec2(c0.x + 5.0f, diag_y), pw, diag_h, 1, scale_mask, cm, rpc, false, false);
            } else if (chord_voicing_mode_ == 2) {
                // Guitar fretboard inside every chord block (tuning + capo-adjusted!)
                const auto frets = guitar_voicing_for_chord(ch, gtr_tr, gtr_tuning);
                const float top_pad = 7.0f;
                const float gh = std::max(20.0f, diag_h - top_pad);
                const float gw = std::min(diag_w - 12.0f, gh * 1.15f);
                draw_guitar_chord_diagram(dl, ImVec2(c0.x + 5.0f, diag_y + top_pad), gw, gh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
            } else {
                // Auto mode: BOTH mini Piano + mini Guitar (tuning + capo-adjusted!) when wide, else mini Piano!
                if (diag_w >= 132.0f && diag_h >= 32.0f) {
                    const float top_pad = 7.0f;
                    const float gh = std::max(22.0f, diag_h - top_pad);
                    const float gw = std::clamp(gh * 1.05f, 34.0f, std::min(72.0f, diag_w * 0.36f));
                    const float pw = std::min(diag_w - gw - 16.0f, diag_h * 2.5f);
                    draw_piano_kb(dl, ImVec2(c0.x + 5.0f, diag_y), pw, diag_h, 1, scale_mask, cm, rpc, false, false);
                    const auto frets = guitar_voicing_for_chord(ch, gtr_tr, gtr_tuning);
                    draw_guitar_chord_diagram(dl, ImVec2(c0.x + 5.0f + pw + 8.0f, diag_y + top_pad), gw, gh, frets, th, true, capo_fret > 0, &tuning_spec.string_names);
                } else {
                    const float pw = std::min(diag_w, diag_h * 2.4f);
                    draw_piano_kb(dl, ImVec2(c0.x + 5.0f, diag_y), pw, diag_h, 1, scale_mask, cm, rpc, false, false);
                }
            }
        }
        dl->PopClipRect();
    }

    // Playhead synced pixel-for-pixel with top tracks!
    const float px_tr = time_to_x(play_s);
    dl->AddLine(ImVec2(px_tr, tr_min.y), ImVec2(px_tr, tr_max.y), detail::to_u32(th.playhead), 1.8f);
    dl->PopClipRect();
    dl->AddRect(tr_min, tr_max, detail::to_u32(th.border), 4.0f);

    // Chords Track interaction (zoom/pan synced with top tracks, hover to inspect, click=seek, dbl-click=loop, right-click=edit!)
    ImGui::SetCursorScreenPos(tr_min);
    ImGui::InvisibleButton("##chord_track_hit", ImVec2(canvas_w, track_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    if (ImGui::IsItemHovered()) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_scroll);
        }
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = x_to_time(mp.x);
            const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
            project_.ui.timeline_px_per_sec = new_px;
            const float nm = std::max(0.0f, static_cast<float>(dur) - (canvas_w / new_px) * 0.98f);
            timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - aligned_x0) / new_px), 0.0f, nm);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_scroll);
        }
        if (hov_idx >= 0) {
            const auto& hc = sess.harmony.chords[static_cast<size_t>(hov_idx)];
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (capo_fret > 0 || tuning_spec.shape_offset != 0) {
                ImGui::SetTooltip("%s (%s)  |  %s\nGuitar [%s]: %s shape (Capo %d)\nClick = seek | Double-click = loop chord | Right-click = edit",
                                  hc.label(tr).c_str(), roman_for(hc).c_str(), notes_for(hc, true).c_str(),
                                  tuning_spec.short_name, hc.label(shape_lbl_tr).c_str(), capo_fret);
            } else if (gtr_tuning != GuitarTuning::Standard) {
                ImGui::SetTooltip("%s (%s)  |  %s\nGuitar Tuning: %s (%s)\nClick = seek | Double-click = loop chord | Right-click = edit",
                                  hc.label(tr).c_str(), roman_for(hc).c_str(), notes_for(hc, true).c_str(),
                                  tuning_spec.short_name, tuning_spec.notes_label);
            } else {
                ImGui::SetTooltip("%s (%s)  |  %s\nClick = seek | Double-click = loop chord | Right-click = edit",
                                  hc.label(tr).c_str(), roman_for(hc).c_str(), notes_for(hc, true).c_str());
            }
            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                project_.ui.loop_start_sec = hc.start_sec;
                project_.ui.loop_end_sec   = hc.end_sec;
                project_.ui.loop_enabled   = true;
                audio_.set_loop(true, hc.start_sec, hc.end_sec);
                audio_.seek_seconds(hc.start_sec);
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                audio_.seek_seconds(hc.start_sec);
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                chord_edit_idx_ = hov_idx;
                ImGui::OpenPopup("##ChordTrackEditPop");
            }
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            audio_.seek_seconds(std::clamp(x_to_time(mp.x), 0.0, dur));
        }
    }
    if (ImGui::BeginPopup("##ChordTrackEditPop")) {
        if (chord_edit_idx_ >= 0 && chord_edit_idx_ < static_cast<int>(sess.harmony.chords.size())) {
            auto& ch = sess.harmony.chords[static_cast<size_t>(chord_edit_idx_)];
            ImGui::TextColored(th.accent, "Edit Chord (%s)", ch.label(0).c_str());
            ImGui::Separator();
            static const char* kRoots[13] = {"N","C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
            int r_idx = ch.root_pc + 1;
            if (ImGui::Combo("Root", &r_idx, kRoots, 13)) {
                const auto before = sess.harmony;
                ch.root_pc = r_idx - 1; ch.bass_pc = ch.root_pc; ch.user_edited = true;
                capo_sugg_dirty_ = true;
                history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Root", before, sess.harmony));
            }
            static const char* kQuals[10] = {"", "m", "7", "maj7", "m7", "sus4", "sus2", "dim", "aug", "5"};
            if (ImGui::BeginCombo("Quality", ch.quality.empty() ? "Major" : ch.quality.c_str())) {
                for (const char* q : kQuals) {
                    if (ImGui::Selectable(q[0] ? q : "Major", ch.quality == q)) {
                        const auto before = sess.harmony;
                        ch.quality = q; ch.user_edited = true;
                        capo_sugg_dirty_ = true;
                        history_.record_applied(std::make_unique<HarmonyTransitionCommand>("Edit Chord Quality", before, sess.harmony));
                    }
                }
                ImGui::EndCombo();
            }
        }
        ImGui::EndPopup();
    }

    // ------------------------------------------------------------------------
    // 3. Right Lower Band: Full-Width Responsive Piano + Guitar + Chord Voicing Details (ZERO wasted space!)
    // ------------------------------------------------------------------------
    const ImVec2 dt_p0(aligned_x0, tr_max.y + 6.0f);
    const float gap_x    = 8.0f;
    const float guitar_w = std::clamp(detail_h * 1.45f, 138.0f, std::min(210.0f, canvas_w * 0.24f));
    const float info_w   = std::clamp(canvas_w * 0.24f, 175.0f, 300.0f);
    const float piano_w  = std::max(180.0f, canvas_w - guitar_w - info_w - 2.0f * gap_x);

    // 3a. Full-Width Responsive Piano Voicing Card
    {
        const ImVec2 p0 = dt_p0;
        const ImVec2 p1(p0.x + piano_w, p0.y + detail_h);
        dl->AddRectFilled(p0, p1, detail::to_u32(th.bg_header), 4.0f);
        dl->AddRect(p0, p1, detail::to_u32(th.border), 4.0f);
        dl->AddText(ImVec2(p0.x + 8.0f, p0.y + 3.0f), detail::to_u32(th.text_secondary),
                    (hov_idx >= 0 && insp_ch) ? ("Piano Voicing  —  " + insp_ch->label(tr) + " (preview)").c_str()
                                              : "Piano Voicing");
        const char* leg = "Scale (dot)  |  Chord (accent)  |  Root (gold)";
        const float lw  = ImGui::CalcTextSize(leg).x;
        if (piano_w > lw + 185.0f) {
            dl->AddText(ImVec2(p1.x - lw - 8.0f, p0.y + 3.0f), detail::to_u32(th.text_disabled), leg);
        }
        const float kb_w = piano_w - 12.0f;
        const float kb_h = std::max(28.0f, detail_h - 24.0f);
        const int n_oct  = (kb_w >= 540.0f) ? 3 : 2;
        draw_piano_kb(dl, ImVec2(p0.x + 6.0f, p0.y + 20.0f), kb_w, kb_h, n_oct,
                      scale_mask, chord_mask, chord_root_pc, true, true);
    }

    // 3b. Responsive Guitar Chord Fretboard Card (tuning + capo-adjusted!)
    {
        const ImVec2 g0(dt_p0.x + piano_w + gap_x, dt_p0.y);
        const ImVec2 g1(g0.x + guitar_w, g0.y + detail_h);
        dl->AddRectFilled(g0, g1, detail::to_u32(th.bg_header), 4.0f);
        dl->AddRect(g0, g1, detail::to_u32(th.border), 4.0f);
        char ghdr[72];
        ImVec4 ghdr_col = th.text_secondary;
        if (capo_fret > 0 && gtr_tuning != GuitarTuning::Standard) {
            std::snprintf(ghdr, sizeof(ghdr), "%s C%d: %s", tuning_spec.short_name, capo_fret,
                          insp_ch ? insp_ch->label(shape_lbl_tr).c_str() : "-");
            ghdr_col = th.warning_gold;
        } else if (capo_fret > 0) {
            std::snprintf(ghdr, sizeof(ghdr), "Guitar (C%d: %s)", capo_fret,
                          insp_ch ? insp_ch->label(shape_lbl_tr).c_str() : "-");
            ghdr_col = th.warning_gold;
        } else if (gtr_tuning != GuitarTuning::Standard) {
            std::snprintf(ghdr, sizeof(ghdr), "Guitar (%s)", tuning_spec.short_name);
            ghdr_col = th.cta_green;
        } else {
            std::snprintf(ghdr, sizeof(ghdr), "Guitar Chord");
        }
        dl->PushClipRect(ImVec2(g0.x + 4.0f, g0.y + 1.0f), ImVec2(g1.x - 4.0f, g0.y + 20.0f), true);
        dl->AddText(ImVec2(g0.x + 8.0f, g0.y + 3.0f), detail::to_u32(ghdr_col), ghdr);
        dl->PopClipRect();
        const auto frets = insp_ch ? guitar_voicing_for_chord(*insp_ch, gtr_tr, gtr_tuning)
                                   : std::array<int, 6>{-1, -1, -1, -1, -1, -1};
        const float fh = std::max(28.0f, detail_h - 48.0f);
        const float fw = std::clamp(guitar_w - 32.0f, 84.0f, 132.0f);
        const float fx = g0.x + (guitar_w - fw) * 0.5f - 4.0f;
        draw_guitar_chord_diagram(dl, ImVec2(fx, g0.y + 32.0f), fw, fh, frets, th, false, capo_fret > 0, &tuning_spec.string_names);
    }

    // 3c. Active / Hovered Chord Notes & Progression Lookahead Card
    {
        const ImVec2 i0(dt_p0.x + piano_w + gap_x + guitar_w + gap_x, dt_p0.y);
        ImGui::SetCursorScreenPos(i0);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
        ImGui::BeginChild("##ChordInfoCard", ImVec2(info_w, detail_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
        if (insp_ch) {
            const std::string rn = roman_for(*insp_ch);
            ImGui::TextColored(hov_idx >= 0 ? th.warning_gold : th.accent, "%s", insp_ch->label(tr).c_str());
            if (!rn.empty()) {
                ImGui::SameLine(0.0f, 8.0f);
                ImGui::TextColored(th.warning_gold, "%s", rn.c_str());
            }
            if (hov_idx >= 0) {
                ImGui::SameLine(0.0f, 6.0f);
                ImGui::TextDisabled("(hover)");
            }
            ImGui::TextUnformatted(notes_for(*insp_ch, true).c_str());

            // Compute bar/beat span readout + quick Loop button
            const double span_s  = std::max(0.0, insp_ch->end_sec - insp_ch->start_sec);
            const double beat_s  = 60.0 / std::max(30.0, bg.median_bpm);
            const double n_beats = span_s / beat_s;
            ImGui::TextDisabled("%.1f beats (%.2fs)", n_beats, span_s);
            ImGui::SameLine(0.0f, 8.0f);
            if (ImGui::SmallButton("Loop##ch_loop")) {
                project_.ui.loop_start_sec = insp_ch->start_sec;
                project_.ui.loop_end_sec   = insp_ch->end_sec;
                project_.ui.loop_enabled   = true;
                audio_.set_loop(true, insp_ch->start_sec, insp_ch->end_sec);
                audio_.seek_seconds(insp_ch->start_sec);
            }

            // Upcoming chord progression lookahead pills
            if (insp_idx >= 0 && detail_h >= 78.0f) {
                ImGui::Separator();
                std::string prog;
                for (int k = 1; k <= 4 && insp_idx + k < static_cast<int>(sess.harmony.chords.size()); ++k) {
                    if (!prog.empty()) prog += " -> ";
                    prog += sess.harmony.chords[static_cast<size_t>(insp_idx + k)].label(tr);
                }
                if (!prog.empty()) {
                    ImGui::TextDisabled("Next: %s", prog.c_str());
                }
            }
        } else {
            ImGui::TextDisabled("No active chord at playhead.");
            ImGui::TextDisabled("Click any chord on the track.");
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();
    }
}

void WorkstationUI::render_tab_spectrogram(float height) {
    const auto& th   = current_daw_theme();
    const auto& sess = project_.session;
    const auto& bg   = sess.active_beat_grid();
    const double dur = std::max(0.5, sess.active_duration_sec());
    if (spectrogram_stem_ != static_cast<int>(project_.ui.selected_stem)) {
        rebuild_selected_spectrogram();
    }

    // Exact pixel alignment with top track list timeline!
    const ImVec2 tab_p0    = ImGui::GetCursorScreenPos();
    const float canvas_h   = std::max(90.0f, height - 6.0f);
    const float aligned_x0 = (studio_timeline_x0_ > tab_p0.x + 80.0f) ? studio_timeline_x0_ : (tab_p0.x + kStudioHeaderW);
    const float key_w      = 46.0f;
    const float sidebar_w  = std::max(80.0f, aligned_x0 - tab_p0.x - key_w - 4.0f);
    const float canvas_w   = (studio_timeline_w_ > 120.0f)
                                 ? studio_timeline_w_
                                 : std::max(160.0f, ImGui::GetContentRegionAvail().x - (aligned_x0 - tab_p0.x) - 4.0f);

    // Left Spectrogram Inspector Sidebar (aligned beneath Stem Mixer column)
    ImGui::PushStyleColor(ImGuiCol_ChildBg, th.bg_header);
    ImGui::BeginChild("##SpecSidebar", ImVec2(sidebar_w, canvas_h), ImGuiChildFlags_Borders);
    ImGui::TextColored(stem_color_vec4(project_.ui.selected_stem), "CQT Spectrogram");
    ImGui::TextDisabled("Stem: %s", stem_spec(project_.ui.selected_stem).display_name);
    ImGui::TextDisabled("Range: C1..C8 (36 bins/oct)");
    if (sess.harmony.analyzed) {
        const float ref_a4 = 440.0f * std::pow(2.0f, sess.harmony.key.tuning_cents / 1200.0f);
        ImGui::TextDisabled("A4 = %.1f Hz (%+.1fc)", ref_a4, sess.harmony.key.tuning_cents);
    }
    ImGui::Separator();
    ImGui::TextColored(th.warning_gold, "%s", spec_hover_readout_.c_str());
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, th.text_disabled);
    ImGui::TextWrapped("Wheel: Zoom\nH-Wheel / Mid-Drag: Pan\nClick: Seek");
    ImGui::PopStyleColor();
    ImGui::EndChild();
    ImGui::PopStyleColor();

    const ImVec2 key_min(aligned_x0 - key_w - 2.0f, tab_p0.y);
    const ImVec2 key_max(aligned_x0 - 2.0f, tab_p0.y + canvas_h);
    const ImVec2 sp_min(aligned_x0, tab_p0.y);
    const ImVec2 sp_max(aligned_x0 + canvas_w, tab_p0.y + canvas_h);

    const float min_midi = spectrogram_cpu_.min_midi;
    const float max_midi = spectrogram_cpu_.max_midi;
    const float span_m   = std::max(12.0f, max_midi - min_midi);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(key_min, key_max, detail::to_u32(th.bg_ruler));
    dl->AddRectFilled(sp_min, sp_max, detail::to_u32(th.bg_canvas));

    // Sync horizontal window 1:1 with main timeline scroll & zoom!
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
        if (y > key_min.y + 8.0f && y < sp_max.y - 4.0f) {
            char lbl[12];
            std::snprintf(lbl, sizeof(lbl), "C%d", (midi / 12) - 1);
            dl->AddText(ImVec2(key_min.x + 10.0f, y - 12.0f), detail::to_u32(th.text_secondary), lbl);
        }
    }

    // Vertical bar grid, Playhead & Loop bracket overlay (1:1 pixel aligned with top!)
    dl->PushClipRect(sp_min, sp_max, true);
    for (double bt : bg.downbeats_sec) {
        if (bt < view_t0 - 0.5 || bt > view_t1 + 0.5) continue;
        const float bx = sp_min.x + static_cast<float>(bt - view_t0) * px_per_s;
        dl->AddLine(ImVec2(bx, sp_min.y), ImVec2(bx, sp_max.y), detail::to_u32(th.grid_bar, 0.35f), 1.0f);
    }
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

    // Interactive pitch crosshair + synced zoom/pan + click-to-seek
    ImGui::SetCursorScreenPos(sp_min);
    ImGui::InvisibleButton("##cqt_spec_hit", ImVec2(canvas_w, canvas_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
    if (ImGui::IsItemHovered()) {
        const ImGuiIO& io = ImGui::GetIO();
        const ImVec2 mp   = io.MousePos;
        const float max_s = std::max(0.0f, static_cast<float>(dur) - (canvas_w / px_per_s) * 0.98f);
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ - io.MouseDelta.x / px_per_s, 0.0f, max_s);
        }
        if (std::abs(io.MouseWheel) > 0.0f) {
            const double anchor_t = view_t0 + static_cast<double>(mp.x - sp_min.x) / px_per_s;
            const float new_px = std::clamp(project_.ui.timeline_px_per_sec * std::pow(1.18f, io.MouseWheel), 18.0f, 600.0f);
            project_.ui.timeline_px_per_sec = new_px;
            const float nm = std::max(0.0f, static_cast<float>(dur) - (canvas_w / new_px) * 0.98f);
            timeline_scroll_s_ = std::clamp(static_cast<float>(anchor_t - static_cast<double>(mp.x - sp_min.x) / new_px), 0.0f, nm);
        }
        if (std::abs(io.MouseWheelH) > 0.0f) {
            timeline_scroll_s_ = std::clamp(timeline_scroll_s_ + io.MouseWheelH * (95.0f / px_per_s), 0.0f, max_s);
        }

        const double ht    = std::clamp(view_t0 + static_cast<double>(mp.x - sp_min.x) / px_per_s, 0.0, dur);
        const float norm_y = std::clamp((sp_max.y - mp.y) / canvas_h, 0.0f, 1.0f);
        const float midi_f = min_midi + norm_y * span_m;
        const int   midi_i = static_cast<int>(std::lround(midi_f));
        const int   cents  = static_cast<int>(std::lround((midi_f - midi_i) * 100.0f));
        const double hz    = 440.0 * std::pow(2.0, (midi_f - 69.0) / 12.0);
        dl->AddLine(ImVec2(sp_min.x, mp.y), ImVec2(sp_max.x, mp.y), detail::to_u32(th.warning_gold, 0.55f), 1.0f);
        dl->AddLine(ImVec2(mp.x, sp_min.y), ImVec2(mp.x, sp_max.y), detail::to_u32(th.warning_gold, 0.55f), 1.0f);
        char clk[24], readout[96];
        format_short_clock(ht, clk, sizeof(clk));
        std::snprintf(readout, sizeof(readout), "%s (%+dc) | %.1f Hz",
                      midi_pitch_display_name(midi_i).c_str(), cents, hz);
        spec_hover_readout_ = readout;
        ImGui::SetTooltip("%s  |  %s\nClick to seek playhead", readout, clk);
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

void WorkstationUI::render_youtube_download_modal() {
    const auto& th = current_daw_theme();
    if (open_youtube_modal_next_) {
        ImGui::OpenPopup("YouTube Download##StemYouTubeModal");
        open_youtube_modal_next_ = false;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(
        ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
        ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 16.0f));
    if (ImGui::BeginPopupModal("YouTube Download##StemYouTubeModal", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        ImDrawList* dl    = ImGui::GetWindowDrawList();
        const ImVec2 hdr0 = ImGui::GetCursorScreenPos();
        ui_icons::draw_icon(dl, Icon::YouTube, ImVec2(hdr0.x + 11.0f, hdr0.y + 10.0f), 9.5f, detail::to_u32(th.danger));
        ImGui::Dummy(ImVec2(26.0f, 20.0f));
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::TextColored(th.text_primary, "Download Audio from YouTube");
        ImGui::TextDisabled("Paste or enter a YouTube link — audio is downloaded via yt-dlp and analyzed automatically.");

        if (!yt_dlp_status_.has_ffmpeg) {
            ImGui::Spacing();
            ImGui::TextColored(th.warning_gold, "Note: ffmpeg was not detected — install ffmpeg to convert audio to lossless FLAC.");
        }

        ImGui::Spacing();
        ImGui::TextUnformatted("YouTube Link:");

        if (yt_focus_input_next_) {
            ImGui::SetKeyboardFocusHere();
            yt_focus_input_next_ = false;
        }
        ImGui::SetNextItemWidth(410.0f);
        bool submit = ImGui::InputTextWithHint(
            "##yt_url_input",
            "https://www.youtube.com/watch?v=... or https://youtu.be/...",
            yt_url_buf_.data(), yt_url_buf_.size(),
            ImGuiInputTextFlags_EnterReturnsTrue);

        ImGui::SameLine(0.0f, 6.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, th.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.accent, 0.08f));
        ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.accent));
        if (ImGui::Button("Paste", ImVec2(76.0f, 0.0f))) {
            const char* clip = ImGui::GetClipboardText();
            if (clip && clip[0] != '\0') {
                std::string clip_str(clip);
                std::string extracted = normalize_youtube_url(clip_str);
                if (extracted.empty()) {
                    // Fallback: copy trimmed single-line clipboard content so user can inspect/edit it
                    for (char& c : clip_str) {
                        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
                    }
                    while (!clip_str.empty() && clip_str.front() == ' ') clip_str.erase(clip_str.begin());
                    while (!clip_str.empty() && clip_str.back() == ' ') clip_str.pop_back();
                    extracted = std::move(clip_str);
                }
                const size_t n = std::min(extracted.size(), yt_url_buf_.size() - 1);
                std::memcpy(yt_url_buf_.data(), extracted.data(), n);
                yt_url_buf_[n] = '\0';
                yt_modal_error_.clear();
            } else {
                yt_modal_error_ = "Clipboard is empty — copy a YouTube link first.";
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Paste link directly from clipboard without using a keyboard");
        }
        ImGui::PopStyleColor(3);

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::BeginDisabled(yt_url_buf_[0] == '\0');
        if (ImGui::Button("Clear", ImVec2(54.0f, 0.0f))) {
            yt_url_buf_[0] = '\0';
            yt_modal_error_.clear();
        }
        ImGui::EndDisabled();

        if (!yt_modal_error_.empty()) {
            ImGui::Spacing();
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 545.0f);
            ImGui::TextColored(th.danger, "%s", yt_modal_error_.c_str());
            ImGui::PopTextWrapPos();
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        const bool can_submit = (yt_url_buf_[0] != '\0') && yt_dlp_status_.available && !is_busy();
        ImGui::BeginDisabled(!can_submit);
        ImGui::PushStyleColor(ImGuiCol_Button, th.cta_green);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, detail::lift(th.cta_green, 0.08f));
        ImGui::PushStyleColor(ImGuiCol_Text, detail::contrast_ink(th.cta_green));
        if (ImGui::Button("Download & Open", ImVec2(158.0f, 30.0f)) || (submit && can_submit)) {
            std::string err;
            const std::string norm = normalize_youtube_url(yt_url_buf_.data(), &err);
            if (!norm.empty()) {
                yt_modal_error_.clear();
                ImGui::CloseCurrentPopup();
                start_youtube_download_async(norm);
            } else {
                yt_modal_error_ = err.empty() ? "Please enter a valid YouTube link." : err;
            }
        }
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, 8.0f);
        if (ImGui::Button("Cancel", ImVec2(96.0f, 30.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            yt_modal_error_.clear();
            ImGui::CloseCurrentPopup();
        }

        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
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
        ImGui::TextColored(cancelling ? th.danger : th.accent, "%s", cancelling ? "Stopping..." : headline.c_str());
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
    maybe_autosave_last_state();
    handle_global_shortcuts();

    // If yt-dlp wasn't present at launch, gently re-check every 3s so installing it enables the button live
    if (!yt_dlp_status_.available) {
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last_yt_dlp_probe_tp_).count() >= 3.0) {
            refresh_yt_dlp_status();
        }
    }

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
    render_youtube_download_modal();
    render_gpu_progress_overlay();

    ImGui::End();
}

} // namespace stem
