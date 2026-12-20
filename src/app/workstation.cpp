#include "app/workstation.hpp"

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

constexpr std::array<ImU32, kNumStems> kStemPalette = {{
    IM_COL32(244, 114,  68, 255), // 0 Drums       - Coral Orange
    IM_COL32(234, 168,  54, 255), // 1 Bass        - Warm Amber
    IM_COL32(236,  92, 155, 255), // 2 Vocals      - Rose Magenta
    IM_COL32( 72, 188, 242, 255), // 3 Piano       - Sky Cyan
    IM_COL32(216, 192,  88, 255), // 4 AcGuitar    - Honey Gold
    IM_COL32(235,  78,  88, 255), // 5 EGuitar     - Crimson
    IM_COL32( 76, 209, 145, 255), // 6 Wind        - Emerald
    IM_COL32(174, 122, 242, 255), // 7 PitchedPerc - Violet
    IM_COL32( 92, 138, 248, 255), // 8 Keys        - Electric Blue
    IM_COL32(240, 148,  72, 255), // 9 Sitar       - Saffron
    IM_COL32(142, 156, 174, 255), // 10 Sfx        - Cool Slate
    IM_COL32( 66, 208, 196, 255), // 11 Strings    - Mint Teal
}};

bool is_black_piano_key(int midi_pitch) {
    const int pc = ((midi_pitch % 12) + 12) % 12;
    return pc == 1 || pc == 3 || pc == 6 || pc == 8 || pc == 10;
}

void format_wall_clock(double sec, char* buf, size_t cap) {
    if (sec < 0.0) sec = 0.0;
    const int total_ms = static_cast<int>(std::llround(sec * 1000.0));
    const int mins     = (total_ms / 1000) / 60;
    const int secs     = (total_ms / 1000) % 60;
    const int ms       = total_ms % 1000;
    std::snprintf(buf, cap, "%02d:%02d.%03d", mins, secs, ms);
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

// Builds a pitch-aligned RGBA spectrogram [width <= 1024, height = 128 MIDI pitches]
// where row 0 is MIDI pitch 127 and row 127 is MIDI pitch 0.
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

    const ImVec4 base = ImGui::ColorConvertU32ToFloat4(tint_col);
    const float floor_db = max_db - 52.0f;
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float db   = db_grid[static_cast<size_t>(y * out_w + x)];
            const float norm = std::clamp((db - floor_db) / std::max(1.0f, max_db - floor_db), 0.0f, 1.0f);
            const float curved = norm * norm;
            const float r    = std::clamp(curved * (0.35f + 0.85f * base.x) + std::pow(norm, 4.0f) * 0.45f, 0.0f, 1.0f);
            const float g    = std::clamp(curved * (0.30f + 0.85f * base.y) + std::pow(norm, 4.0f) * 0.45f, 0.0f, 1.0f);
            const float b    = std::clamp(curved * (0.45f + 0.85f * base.z) + std::pow(norm, 3.0f) * 0.35f, 0.0f, 1.0f);
            const float a    = std::clamp(curved * 0.95f, 0.0f, 1.0f);

            const size_t p = static_cast<size_t>((y * out_w + x) * 4);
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
    ImVec4 c = ImGui::ColorConvertU32ToFloat4(kStemPalette[static_cast<size_t>(stem)]);
    c.w      = std::clamp(alpha, 0.0f, 1.0f);
    return ImGui::ColorConvertFloat4ToU32(c);
}

ImVec4 stem_color_vec4(StemKind stem, float alpha) {
    ImVec4 c = ImGui::ColorConvertU32ToFloat4(kStemPalette[static_cast<size_t>(stem)]);
    c.w      = std::clamp(alpha, 0.0f, 1.0f);
    return c;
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

void WorkstationUI::apply_midifier_theme() {
    ImGuiStyle& style      = ImGui::GetStyle();
    ImGui::StyleColorsDark(&style);
    style.WindowRounding    = 5.0f;
    style.ChildRounding     = 4.0f;
    style.FrameRounding     = 4.0f;
    style.PopupRounding     = 5.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding      = 3.0f;
    style.TabRounding       = 4.0f;
    style.FramePadding      = ImVec2(7.0f, 4.0f);
    style.ItemSpacing       = ImVec2(7.0f, 5.0f);
    style.WindowBorderSize  = 1.0f;
    style.FrameBorderSize   = 1.0f;

    ImVec4* colors                         = style.Colors;
    colors[ImGuiCol_WindowBg]              = ImVec4(0.095f, 0.102f, 0.122f, 1.00f);
    colors[ImGuiCol_ChildBg]               = ImVec4(0.075f, 0.082f, 0.098f, 1.00f);
    colors[ImGuiCol_PopupBg]               = ImVec4(0.115f, 0.125f, 0.150f, 0.98f);
    colors[ImGuiCol_Border]                = ImVec4(0.210f, 0.230f, 0.275f, 0.75f);
    colors[ImGuiCol_FrameBg]               = ImVec4(0.145f, 0.158f, 0.190f, 1.00f);
    colors[ImGuiCol_FrameBgHovered]        = ImVec4(0.195f, 0.215f, 0.260f, 1.00f);
    colors[ImGuiCol_FrameBgActive]         = ImVec4(0.235f, 0.265f, 0.320f, 1.00f);
    colors[ImGuiCol_TitleBg]               = ImVec4(0.070f, 0.076f, 0.092f, 1.00f);
    colors[ImGuiCol_TitleBgActive]         = ImVec4(0.110f, 0.122f, 0.152f, 1.00f);
    colors[ImGuiCol_MenuBarBg]             = ImVec4(0.080f, 0.088f, 0.108f, 1.00f);
    colors[ImGuiCol_Header]                = ImVec4(0.180f, 0.220f, 0.295f, 0.85f);
    colors[ImGuiCol_HeaderHovered]         = ImVec4(0.240f, 0.305f, 0.410f, 0.90f);
    colors[ImGuiCol_HeaderActive]          = ImVec4(0.280f, 0.365f, 0.495f, 1.00f);
    colors[ImGuiCol_Button]                = ImVec4(0.165f, 0.185f, 0.230f, 1.00f);
    colors[ImGuiCol_ButtonHovered]         = ImVec4(0.235f, 0.285f, 0.375f, 1.00f);
    colors[ImGuiCol_ButtonActive]          = ImVec4(0.280f, 0.480f, 0.720f, 1.00f);
    colors[ImGuiCol_SliderGrab]            = ImVec4(0.280f, 0.680f, 0.920f, 1.00f);
    colors[ImGuiCol_SliderGrabActive]      = ImVec4(0.420f, 0.800f, 0.980f, 1.00f);
    colors[ImGuiCol_CheckMark]             = ImVec4(0.320f, 0.760f, 0.960f, 1.00f);
    colors[ImGuiCol_Tab]                   = ImVec4(0.120f, 0.132f, 0.162f, 1.00f);
    colors[ImGuiCol_TabHovered]            = ImVec4(0.220f, 0.280f, 0.380f, 1.00f);
    colors[ImGuiCol_TabSelected]           = ImVec4(0.185f, 0.245f, 0.345f, 1.00f);
    colors[ImGuiCol_PlotHistogram]         = ImVec4(0.280f, 0.720f, 0.940f, 1.00f);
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
    wait_for_worker();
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
        need_zoom_to_fit_ = true;
        rebuild_selected_spectrogram();
    }
}

void WorkstationUI::set_project(MidifierProject project, const std::filesystem::path& project_path) {
    audio_.stop();
    project_              = std::move(project);
    current_project_path_ = project_path;
    has_session_          = true;
    history_.clear();
    selected_note_ids_.clear();
    timeline_scroll_s_  = 0.0f;
    pianoroll_scroll_s_ = 0.0f;
    need_zoom_to_fit_   = true;

    if (project_.session.tracks.empty()) {
        project_.session.recompute_tracks();
    }

    // Pick first active track with notes if default Piano is gated
    const auto cur_idx = static_cast<size_t>(project_.ui.selected_stem);
    if (cur_idx < project_.session.tracks.size() && project_.session.tracks[cur_idx].gated) {
        for (const auto& t : project_.session.tracks) {
            if (!t.gated && !t.notes.empty()) {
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
    rebuild_selected_spectrogram();

    audio_.set_ab_crossfade(project_.ui.ab_crossfade);
    audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    audio_.load_session(project_.session);
}

void WorkstationUI::rebuild_waveform_envelopes() {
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
        project_.session.beat_grid = build_tempo_grid(
            project_.session.beat_grid.beats_sec,
            project_.session.beat_grid.downbeats_sec,
            project_.session.duration_sec,
            project_.session.dynamic_tempo,
            project_.session.beat_grid.median_bpm);
    }
    project_.session.recompute_tracks();
    audio_.update_midi_schedule(project_.session);
}

void WorkstationUI::ensure_pipeline_initialized_on_worker() {
    if (!pipeline_) {
        PipelineConfig cfg;
        cfg.models_dir    = models_dir_;
        cfg.vulkan_device = vulkan_device_;
        cfg.force_cpu     = force_cpu_;
        pipeline_         = std::make_unique<MidifierPipeline>(cfg);
    }
}

void WorkstationUI::start_open_audio_async(const std::filesystem::path& audio_path) {
    if (worker_busy_.load(std::memory_order_acquire)) return;
    if (worker_thread_.joinable()) worker_thread_.join();

    audio_.stop();
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.01f, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_stage_msg_ = "Initializing Vulkan pipeline...";
        worker_error_.clear();
    }
    status_msg_ = "Transcribing " + audio_path.filename().string() + " on GPU...";

    worker_thread_ = std::thread([this, audio_path]() {
        try {
            ensure_pipeline_initialized_on_worker();
            auto sess = pipeline_->run_file(audio_path, [this](float p, const std::string& msg) {
                worker_progress_.store(p, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(worker_mutex_);
                worker_stage_msg_ = msg;
            });
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_session_ = std::move(sess);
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
    const StereoBuffer b = project_.session.stems_audio[idx];
    const auto params    = project_.session.track_cleanup[idx];
    if (b.empty()) {
        status_msg_ = "No separated audio available for " + std::string(stem_spec(stem).display_name);
        return;
    }

    project_.session.track_force_active[idx] = true;
    worker_busy_.store(true, std::memory_order_release);
    worker_progress_.store(0.25f, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(worker_mutex_);
        worker_stage_msg_ = std::string("Transcribing ") + stem_spec(stem).display_name + "...";
        worker_error_.clear();
    }

    worker_thread_ = std::thread([this, stem, b, params]() {
        try {
            ensure_pipeline_initialized_on_worker();
            auto tx = pipeline_->transcribe_single_stem(b, stem, params);
            worker_progress_.store(1.0f, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(worker_mutex_);
            completed_single_stem_ = std::make_pair(stem, std::move(tx));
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
        status_msg_ = "Loaded project: " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Failed to load project: ") + e.what();
        return false;
    }
}

bool WorkstationUI::save_project_file(const std::filesystem::path& project_path, bool embed_stems) {
    if (!has_session_) return false;
    try {
        save_project(project_path, project_, embed_stems);
        current_project_path_ = project_path;
        status_msg_           = "Saved project: " + project_path.filename().string();
        return true;
    } catch (const std::exception& e) {
        status_msg_ = std::string("Failed to save project: ") + e.what();
        return false;
    }
}

bool WorkstationUI::export_midi_file(const std::filesystem::path& midi_path) {
    if (!has_session_) return false;
    try {
        project_.session.export_midi(midi_path);
        status_msg_ = "Exported SMF Type 1 MIDI: " + midi_path.string();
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
        status_msg_ = "Exported " + std::to_string(written.size()) + " WAV stems to " + folder_path.string();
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
        }

        if (!err.empty()) {
            status_msg_ = "Pipeline error: " + err;
        } else if (new_sess.has_value()) {
            MidifierProject proj;
            proj.session = std::move(*new_sess);
            proj.ui.ab_crossfade = project_.ui.ab_crossfade;
            const double total_t = proj.session.timings_sec.contains("total") ? proj.session.timings_sec.at("total") : 0.0;
            size_t total_notes   = 0;
            size_t active_trks   = 0;
            for (const auto& t : proj.session.tracks) {
                total_notes += t.notes.size();
                if (!t.gated) ++active_trks;
            }
            set_project(std::move(proj));
            char buf[256];
            std::snprintf(
                buf,
                sizeof(buf),
                "Ready (%s) — %zu active stems, %zu MIDI notes, %.1f BPM in %.2fs",
                project_.session.gpu_device_name.c_str(),
                active_trks,
                total_notes,
                project_.session.beat_grid.median_bpm,
                total_t);
            status_msg_ = buf;
        } else if (new_single.has_value()) {
            const auto sk  = new_single->first;
            const auto idx = static_cast<size_t>(sk);
            project_.session.raw_transcriptions[idx] = std::move(new_single->second);
            project_.session.track_force_active[idx] = true;
            on_tracks_or_edits_changed(false);
            select_stem(sk);
            status_msg_ = std::string("Transcribed ") + stem_spec(sk).display_name + " (" +
                          std::to_string(project_.session.tracks[idx].notes.size()) + " notes).";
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
                status_msg_ = "Loaded SoundFont: " + act.path.filename().string();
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
    return quarter_sec * 0.25; // default 1/16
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
    const auto& grid = project_.session.beat_grid;
    const int bpb    = std::max(1, grid.beats_per_bar);
    if (grid.beats_sec.size() >= 2) {
        auto it          = std::upper_bound(grid.beats_sec.begin(), grid.beats_sec.end(), time_sec);
        const int b_idx  = std::max(0, static_cast<int>(std::distance(grid.beats_sec.begin(), it)) - 1);
        const int bar    = (b_idx / bpb) + 1;
        const int beat   = (b_idx % bpb) + 1;
        const double b0  = grid.beats_sec[static_cast<size_t>(b_idx)];
        const double b1  = (static_cast<size_t>(b_idx + 1) < grid.beats_sec.size())
            ? grid.beats_sec[static_cast<size_t>(b_idx + 1)]
            : (b0 + 60.0 / std::max(20.0, grid.median_bpm));
        const double frac = std::clamp((time_sec - b0) / std::max(1e-4, b1 - b0), 0.0, 0.999);
        const int tick    = static_cast<int>(frac * 480.0);
        std::snprintf(out_buf, out_cap, "%03d : %d : %03d", bar, beat, tick);
        return;
    }
    const double bpm        = grid.median_bpm > 1.0 ? grid.median_bpm : 120.0;
    const double total_beat = std::max(0.0, time_sec) * (bpm / 60.0);
    const int b_int         = static_cast<int>(total_beat);
    const int bar           = (b_int / bpb) + 1;
    const int beat          = (b_int % bpb) + 1;
    const int tick          = static_cast<int>((total_beat - static_cast<double>(b_int)) * 480.0);
    std::snprintf(out_buf, out_cap, "%03d : %d : %03d", bar, beat, tick);
}

void WorkstationUI::build_default_dock_layout(ImGuiID dockspace_id) {
    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace_id, viewport->WorkSize);

    ImGuiID dock_main      = dockspace_id;
    ImGuiID dock_top       = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Up, 0.095f, nullptr, &dock_main);
    ImGuiID dock_inspector = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Right, 0.24f, nullptr, &dock_main);
    ImGuiID dock_timeline  = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Up, 0.42f, nullptr, &dock_main);
    ImGuiID dock_pianoroll = dock_main;

    ImGui::DockBuilderDockWindow("Transport & Pipeline", dock_top);
    ImGui::DockBuilderDockWindow("12-Stem Arrangement Timeline", dock_timeline);
    ImGui::DockBuilderDockWindow("Interactive Piano Roll", dock_pianoroll);
    ImGui::DockBuilderDockWindow("Track Inspector", dock_inspector);
    ImGui::DockBuilderFinish(dockspace_id);
}

void WorkstationUI::handle_global_shortcuts() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) return;

    const bool ctrl  = io.KeyCtrl;
    const bool shift = io.KeyShift;

    if (ctrl && !shift && ImGui::IsKeyPressed(ImGuiKey_Z)) {
        if (has_session_ && history_.undo(project_.session)) {
            audio_.update_midi_schedule(project_.session);
            status_msg_ = "Undid edit.";
        }
    } else if ((ctrl && shift && ImGui::IsKeyPressed(ImGuiKey_Z)) || (ctrl && ImGui::IsKeyPressed(ImGuiKey_Y))) {
        if (has_session_ && history_.redo(project_.session)) {
            audio_.update_midi_schedule(project_.session);
            status_msg_ = "Redid edit.";
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_S)) {
        if (has_session_) {
            if (!current_project_path_.empty()) {
                save_project_file(current_project_path_, save_embed_stems_);
            } else if (dialog_hooks_.save_project_dialog) {
                dialog_hooks_.save_project_dialog();
            } else {
                popup_mode_      = PathPopupMode::SaveProject;
                open_popup_next_ = true;
            }
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_O)) {
        if (dialog_hooks_.open_audio_dialog) {
            dialog_hooks_.open_audio_dialog();
        } else {
            popup_mode_      = PathPopupMode::OpenAudio;
            open_popup_next_ = true;
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_E)) {
        if (has_session_) {
            if (dialog_hooks_.export_midi_dialog) {
                dialog_hooks_.export_midi_dialog();
            } else {
                popup_mode_      = PathPopupMode::ExportMidi;
                open_popup_next_ = true;
            }
        }
    } else if (ctrl && ImGui::IsKeyPressed(ImGuiKey_A)) {
        if (has_session_) {
            selected_note_ids_.clear();
            const auto idx = static_cast<size_t>(project_.ui.selected_stem);
            if (idx < project_.session.tracks.size()) {
                for (const auto& n : project_.session.tracks[idx].notes) {
                    selected_note_ids_.insert(n.raw_note_id);
                }
            }
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_Space)) {
        if (has_session_) audio_.toggle_play_pause();
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_1)) {
        tool_ = PianoRollTool::Select;
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_2)) {
        tool_ = PianoRollTool::Draw;
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_3)) {
        tool_ = PianoRollTool::Erase;
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_A)) {
        project_.ui.ab_crossfade = 0.0f;
        audio_.set_ab_crossfade(0.0f);
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_B)) {
        project_.ui.ab_crossfade = 0.5f;
        audio_.set_ab_crossfade(0.5f);
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_M)) {
        project_.ui.ab_crossfade = 1.0f;
        audio_.set_ab_crossfade(1.0f);
    } else if (!ctrl && (ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Backspace))) {
        if (has_session_ && !selected_note_ids_.empty()) {
            if (auto cmd = make_delete_notes_cmd(project_.session, project_.ui.selected_stem, selected_note_ids_)) {
                history_.execute(std::move(cmd), project_.session);
                selected_note_ids_.clear();
                audio_.update_midi_schedule(project_.session);
            }
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_G)) {
        if (has_session_ && selected_note_ids_.size() >= 2) {
            int glued_id = -1;
            if (auto cmd = make_glue_notes_cmd(project_.session, project_.ui.selected_stem, selected_note_ids_, &glued_id)) {
                history_.execute(std::move(cmd), project_.session);
                selected_note_ids_.clear();
                if (glued_id != -1) selected_note_ids_.insert(glued_id);
                audio_.update_midi_schedule(project_.session);
                status_msg_ = "Glued selected notes.";
            }
        }
    } else if (!ctrl && ImGui::IsKeyPressed(ImGuiKey_S)) {
        if (has_session_ && !selected_note_ids_.empty()) {
            const double split_t = audio_.position_seconds();
            std::set<int> new_sel;
            bool any_split = false;
            for (int nid : selected_note_ids_) {
                std::pair<int, int> out_ids{-1, -1};
                if (auto cmd = make_split_note_cmd(project_.session, project_.ui.selected_stem, nid, split_t, &out_ids)) {
                    history_.execute(std::move(cmd), project_.session);
                    new_sel.insert(out_ids.first);
                    new_sel.insert(out_ids.second);
                    any_split = true;
                }
            }
            if (any_split) {
                selected_note_ids_ = std::move(new_sel);
                audio_.update_midi_schedule(project_.session);
                status_msg_ = "Split note(s) at playhead.";
            }
        }
    }
}

void WorkstationUI::render_main_menu_bar() {
    auto open_modal = [&](PathPopupMode mode, const std::string& default_path) {
        popup_mode_      = mode;
        open_popup_next_ = true;
        std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "%s", default_path.c_str());
    };

    if (ImGui::BeginMainMenuBar()) {
        ImGui::TextColored(ImVec4(0.32f, 0.78f, 0.98f, 1.0f), "MIDIFIER");
        ImGui::Separator();

        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Open Audio File...", "Ctrl+O", false, !is_busy())) {
                if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
                else open_modal(PathPopupMode::OpenAudio, "");
            }
            if (ImGui::MenuItem("Open Audio by Path...", nullptr, false, !is_busy())) {
                open_modal(PathPopupMode::OpenAudio, "");
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Open .midifier Project...", nullptr, false, !is_busy())) {
                if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
                else open_modal(PathPopupMode::OpenProject, "session.midifier");
            }
            if (ImGui::MenuItem("Save Project", "Ctrl+S", false, has_session_)) {
                if (!current_project_path_.empty()) save_project_file(current_project_path_, save_embed_stems_);
                else if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
                else open_modal(PathPopupMode::SaveProject, "session.midifier");
            }
            if (ImGui::MenuItem("Save Project As...", nullptr, false, has_session_)) {
                open_modal(PathPopupMode::SaveProject,
                           current_project_path_.empty() ? "session.midifier" : current_project_path_.string());
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Export Multi-Track MIDI (.mid)...", "Ctrl+E", false, has_session_)) {
                if (dialog_hooks_.export_midi_dialog) dialog_hooks_.export_midi_dialog();
                else open_modal(PathPopupMode::ExportMidi, "output/song.mid");
            }
            if (ImGui::MenuItem("Export 12 Separated Stems (WAV)...", nullptr, false, has_session_)) {
                open_modal(PathPopupMode::ExportStems, "output/stems");
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Quit")) {
                quit_requested_ = true;
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            const std::string u_lbl = history_.can_undo() ? ("Undo " + history_.undo_label()) : "Undo";
            const std::string r_lbl = history_.can_redo() ? ("Redo " + history_.redo_label()) : "Redo";
            if (ImGui::MenuItem(u_lbl.c_str(), "Ctrl+Z", false, has_session_ && history_.can_undo())) {
                history_.undo(project_.session);
                audio_.update_midi_schedule(project_.session);
            }
            if (ImGui::MenuItem(r_lbl.c_str(), "Ctrl+Shift+Z", false, has_session_ && history_.can_redo())) {
                history_.redo(project_.session);
                audio_.update_midi_schedule(project_.session);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Reset Manual Edits on Active Track", nullptr, false, has_session_)) {
                if (auto cmd = make_reset_track_edits_cmd(project_.session, project_.ui.selected_stem)) {
                    history_.execute(std::move(cmd), project_.session);
                    selected_note_ids_.clear();
                    audio_.update_midi_schedule(project_.session);
                }
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Transport")) {
            if (ImGui::MenuItem(audio_.is_playing() ? "Pause" : "Play", "Space", false, has_session_)) {
                audio_.toggle_play_pause();
            }
            if (ImGui::MenuItem("Stop & Return to Zero", nullptr, false, has_session_)) {
                audio_.stop();
            }
            if (ImGui::MenuItem("Loop Region", nullptr, &project_.ui.loop_enabled, has_session_)) {
                audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
            }
            ImGui::MenuItem("Follow Playhead", nullptr, &follow_playhead_);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("View")) {
            ImGui::MenuItem("Ghost Notes (Other Tracks)", nullptr, &project_.ui.show_ghost_notes);
            if (ImGui::MenuItem("Stem Spectrogram Backdrop", nullptr, &project_.ui.show_spectrogram)) {
                rebuild_selected_spectrogram();
            }
            ImGui::MenuItem("Velocity Stalks Lane", nullptr, &show_velocity_lane_);
            ImGui::MenuItem("Pitch-Bend Curve Lane", nullptr, &show_pitchbend_lane_);
            ImGui::MenuItem("Inactive / Gated Stems Drawer", nullptr, &project_.ui.show_gated_stems_drawer);
            ImGui::Separator();
            if (ImGui::MenuItem("Reset 4-Zone DAW Dock Layout")) {
                dock_layout_built_ = false;
            }
            ImGui::EndMenu();
        }

        // Right-aligned status summary in menu bar
        const float text_w = ImGui::CalcTextSize(status_msg_.c_str()).x + 24.0f;
        if (ImGui::GetWindowWidth() > text_w + 300.0f) {
            ImGui::SameLine(ImGui::GetWindowWidth() - text_w);
            ImGui::TextDisabled("%s", status_msg_.c_str());
        }
        ImGui::EndMainMenuBar();
    }
}

void WorkstationUI::render_transport_bar() {
    ImGui::Begin("Transport & Pipeline", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar);

    const bool busy = is_busy();
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Open Audio")) {
        if (dialog_hooks_.open_audio_dialog) dialog_hooks_.open_audio_dialog();
        else {
            popup_mode_      = PathPopupMode::OpenAudio;
            open_popup_next_ = true;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Load .midifier")) {
        if (dialog_hooks_.open_project_dialog) dialog_hooks_.open_project_dialog();
        else {
            popup_mode_      = PathPopupMode::OpenProject;
            open_popup_next_ = true;
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!has_session_ || busy);
    if (ImGui::Button("Save")) {
        if (!current_project_path_.empty()) save_project_file(current_project_path_, save_embed_stems_);
        else if (dialog_hooks_.save_project_dialog) dialog_hooks_.save_project_dialog();
        else {
            std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "session.midifier");
            popup_mode_      = PathPopupMode::SaveProject;
            open_popup_next_ = true;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Export .mid")) {
        if (dialog_hooks_.export_midi_dialog) dialog_hooks_.export_midi_dialog();
        else {
            std::snprintf(path_input_buf_.data(), path_input_buf_.size(), "output/song.mid");
            popup_mode_      = PathPopupMode::ExportMidi;
            open_popup_next_ = true;
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
    ImGui::SameLine();

    // Transport Controls
    ImGui::BeginDisabled(!has_session_);
    if (ImGui::Button("|<")) {
        audio_.seek_seconds(0.0);
    }
    ImGui::SameLine();
    const bool playing = audio_.is_playing();
    if (playing) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.56f, 0.36f, 1.0f));
    }
    if (ImGui::Button(playing ? "Pause [Space]" : "Play  [Space]", ImVec2(110.0f, 0.0f))) {
        audio_.toggle_play_pause();
    }
    if (playing) {
        ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    if (ImGui::Button("Stop")) {
        audio_.stop();
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("Loop", &project_.ui.loop_enabled)) {
        audio_.set_loop(project_.ui.loop_enabled, project_.ui.loop_start_sec, project_.ui.loop_end_sec);
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
    ImGui::SameLine();

    // Musical & Wall-Clock Readouts + BeatGrid Badge
    const double pos_s = audio_.position_seconds();
    const double dur_s = has_session_ ? std::max(project_.session.duration_sec, audio_.duration_seconds()) : 0.0;
    char mus_buf[32]{};
    char pos_buf[24]{};
    char dur_buf[24]{};
    format_musical_time(pos_s, mus_buf, sizeof(mus_buf));
    format_wall_clock(pos_s, pos_buf, sizeof(pos_buf));
    format_wall_clock(dur_s, dur_buf, sizeof(dur_buf));

    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.0f, 1.0f), "%s", mus_buf);
    ImGui::SameLine();
    ImGui::TextDisabled("(%s / %s)", pos_buf, dur_buf);
    ImGui::SameLine();
    ImGui::Text(
        "[%.1f BPM | %d/%d]",
        has_session_ ? project_.session.beat_grid.median_bpm : 120.0,
        has_session_ ? project_.session.beat_grid.beats_per_bar : 4,
        has_session_ ? project_.session.beat_grid.beat_unit : 4);

    ImGui::SameLine();
    ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
    ImGui::SameLine();

    // Audio <-> MIDI Real-Time A/B Crossfader
    if (ImGui::SmallButton("A:Audio")) {
        project_.ui.ab_crossfade = 0.0f;
        audio_.set_ab_crossfade(0.0f);
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(135.0f);
    float ab_pct = project_.ui.ab_crossfade * 100.0f;
    if (ImGui::SliderFloat("##ab_xfade", &ab_pct, 0.0f, 100.0f, "A/B %.0f%% MIDI")) {
        project_.ui.ab_crossfade = std::clamp(ab_pct / 100.0f, 0.0f, 1.0f);
        audio_.set_ab_crossfade(project_.ui.ab_crossfade);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Sample-synced Audio Stems <-> SoundFont MIDI Crossfader\nHotkeys: [A] 100%% Audio | [B] 50/50 Blend | [M] 100%% MIDI");
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("B:50/50")) {
        project_.ui.ab_crossfade = 0.5f;
        audio_.set_ab_crossfade(0.5f);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("M:MIDI")) {
        project_.ui.ab_crossfade = 1.0f;
        audio_.set_ab_crossfade(1.0f);
    }

    ImGui::SameLine();
    float mg = audio_.master_gain();
    ImGui::SetNextItemWidth(78.0f);
    if (ImGui::SliderFloat("##master_vol", &mg, 0.0f, 1.5f, "Vol %.2f")) {
        audio_.set_master_gain(mg);
    }

    // Live Background Vulkan Pipeline Progress Bar
    if (busy) {
        std::string stage;
        {
            std::lock_guard<std::mutex> lk(worker_mutex_);
            stage = worker_stage_msg_;
        }
        ImGui::SameLine();
        ImGui::ProgressBar(worker_progress_.load(std::memory_order_relaxed), ImVec2(240.0f, 0.0f), stage.c_str());
    }

    ImGui::End();
}

void WorkstationUI::render_arrangement_timeline() {
    ImGui::Begin("12-Stem Arrangement Timeline");

    if (!has_session_) {
        ImGui::Spacing();
        ImGui::TextDisabled("No audio session loaded. Click 'Open Audio' or drag & drop an audio file onto the window.");
        ImGui::End();
        return;
    }

    // Timeline Toolbar
    ImGui::SetNextItemWidth(130.0f);
    ImGui::SliderFloat("Zoom (px/s)", &project_.ui.timeline_px_per_sec, 20.0f, 360.0f, "%.0f");
    ImGui::SameLine();
    ImGui::Checkbox("Follow", &follow_playhead_);
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear All Solos")) {
        for (auto& m : project_.session.track_mixer) {
            m.audio_solo = false;
            m.midi_solo  = false;
        }
        audio_.sync_track_mixers(project_.session.track_mixer);
    }
    ImGui::SameLine();
    ImGui::TextDisabled("| Source: %s", project_.session.source_path.filename().string().c_str());

    const float header_w = 272.0f;
    const float px_per_s = std::max(15.0f, project_.ui.timeline_px_per_sec);
    const double dur_s   = std::max(1.0, project_.session.duration_sec);
    const double play_s  = audio_.position_seconds();

    const ImVec2 avail      = ImGui::GetContentRegionAvail();
    const float canvas_w    = std::max(120.0f, avail.x - header_w - 14.0f);

    if (follow_playhead_ && audio_.is_playing()) {
        const float play_x = static_cast<float>(play_s - timeline_scroll_s_) * px_per_s;
        if (play_x > canvas_w * 0.82f || play_x < 0.0f) {
            timeline_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (canvas_w * 0.15f) / px_per_s));
        }
    }

    // Horizontal Scrollbar across full song duration
    const float max_scroll_s = std::max(0.0f, static_cast<float>(dur_s) - (canvas_w / px_per_s) * 0.5f);
    if (max_scroll_s > 0.01f) {
        ImGui::SetNextItemWidth(avail.x);
        ImGui::SliderFloat("##tl_scroll", &timeline_scroll_s_, 0.0f, max_scroll_s, "Timeline Pos: %.2fs");
    } else {
        timeline_scroll_s_ = 0.0f;
    }

    const double view_t0 = timeline_scroll_s_;
    const double view_t1 = view_t0 + canvas_w / px_per_s;
    auto time_to_x       = [&](double t, float left_x) -> float {
        return left_x + static_cast<float>(t - view_t0) * px_per_s;
    };

    ImGui::BeginChild("##tl_lanes_scroll", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // 1. Beat / Bar Ruler Row (`beat_this` downbeats & beats + click-to-seek + right-drag loop)
    {
        const float ruler_h  = 24.0f;
        const ImVec2 row_pos = ImGui::GetCursorScreenPos();
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + ruler_h), IM_COL32(24, 27, 34, 255));
        dl->AddText(ImVec2(row_pos.x + 8.0f, row_pos.y + 4.0f), IM_COL32(170, 185, 205, 255), "TRACK / ROUTING");

        const ImVec2 r_min(row_pos.x + header_w + 4.0f, row_pos.y);
        const ImVec2 r_max(r_min.x + canvas_w, row_pos.y + ruler_h);
        dl->AddRectFilled(r_min, r_max, IM_COL32(20, 23, 30, 255));
        dl->PushClipRect(r_min, r_max, true);

        if (project_.ui.loop_enabled) {
            const float lx0 = time_to_x(project_.ui.loop_start_sec, r_min.x);
            const float lx1 = time_to_x(project_.ui.loop_end_sec, r_min.x);
            dl->AddRectFilled(ImVec2(lx0, r_min.y), ImVec2(lx1, r_max.y), IM_COL32(72, 188, 242, 55));
            dl->AddLine(ImVec2(lx0, r_min.y), ImVec2(lx0, r_max.y), IM_COL32(72, 188, 242, 220), 2.0f);
            dl->AddLine(ImVec2(lx1, r_min.y), ImVec2(lx1, r_max.y), IM_COL32(72, 188, 242, 220), 2.0f);
        }

        const auto& grid = project_.session.beat_grid;
        for (size_t i = 0; i < grid.beats_sec.size(); ++i) {
            const double bt = grid.beats_sec[i];
            if (bt < view_t0 - 0.1 || bt > view_t1 + 0.1) continue;
            const float x = time_to_x(bt, r_min.x);
            dl->AddLine(ImVec2(x, r_max.y - 7.0f), ImVec2(x, r_max.y), IM_COL32(95, 105, 125, 190), 1.0f);
        }
        for (size_t bar_i = 0; bar_i < grid.downbeats_sec.size(); ++bar_i) {
            const double dbt = grid.downbeats_sec[bar_i];
            if (dbt < view_t0 - 0.5 || dbt > view_t1 + 0.5) continue;
            const float x = time_to_x(dbt, r_min.x);
            dl->AddLine(ImVec2(x, r_min.y), ImVec2(x, r_max.y), IM_COL32(175, 195, 225, 230), 1.5f);
            char b_lbl[32];
            std::snprintf(b_lbl, sizeof(b_lbl), "%zu", bar_i + 1);
            dl->AddText(ImVec2(x + 4.0f, r_min.y + 3.0f), IM_COL32(210, 225, 245, 255), b_lbl);
        }

        const float px = time_to_x(play_s, r_min.x);
        dl->AddTriangleFilled(
            ImVec2(px - 5.0f, r_min.y + 1.0f),
            ImVec2(px + 5.0f, r_min.y + 1.0f),
            ImVec2(px, r_max.y - 2.0f),
            IM_COL32(255, 214, 74, 255));
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(r_min);
        ImGui::InvisibleButton("##tl_ruler_hit", ImVec2(canvas_w, ruler_h));
        if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const double click_t =
                std::clamp(view_t0 + (ImGui::GetIO().MousePos.x - r_min.x) / px_per_s, 0.0, dur_s);
            audio_.seek_seconds(click_t);
        }
        if (ImGui::IsItemHovered() && ImGui::GetIO().KeyCtrl && std::abs(ImGui::GetIO().MouseWheel) > 0.0f) {
            project_.ui.timeline_px_per_sec =
                std::clamp(project_.ui.timeline_px_per_sec * (1.0f + 0.12f * ImGui::GetIO().MouseWheel), 20.0f, 360.0f);
        }
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x, row_pos.y + ruler_h + 2.0f));
    }

    // Partition stems into Active vs. Gated
    std::vector<int> active_indices;
    std::vector<int> gated_indices;
    for (int s = 0; s < kNumStems; ++s) {
        const bool is_gated =
            (static_cast<size_t>(s) < project_.session.tracks.size()) ? project_.session.tracks[static_cast<size_t>(s)].gated : true;
        if (!is_gated) active_indices.push_back(s);
        else gated_indices.push_back(s);
    }

    const auto& gm_names = gm_program_names();
    const float lane_h   = 56.0f;

    for (int s : active_indices) {
        const auto idx       = static_cast<size_t>(s);
        const auto sk        = static_cast<StemKind>(s);
        const auto& trk      = project_.session.tracks[idx];
        auto& mix            = project_.session.track_mixer[idx];
        const bool selected  = (project_.ui.selected_stem == sk);
        const ImU32 col_main = stem_color_u32(sk, 1.0f);

        ImGui::PushID(s);
        const ImVec2 row_pos = ImGui::GetCursorScreenPos();

        // Track Header Box
        const ImU32 hdr_bg = selected ? IM_COL32(38, 48, 66, 255) : IM_COL32(25, 28, 36, 255);
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + lane_h), hdr_bg, 3.0f);
        dl->AddRectFilled(row_pos, ImVec2(row_pos.x + 5.0f, row_pos.y + lane_h), col_main, 2.0f);
        if (selected) {
            dl->AddRect(row_pos, ImVec2(row_pos.x + header_w, row_pos.y + lane_h), col_main, 3.0f, 0, 1.5f);
        }

        ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 10.0f, row_pos.y + 4.0f));
        if (ImGui::Selectable(trk.name.c_str(), selected, 0, ImVec2(142.0f, 18.0f))) {
            select_stem(sk);
        }
        ImGui::SameLine(row_pos.x + 158.0f - ImGui::GetWindowPos().x + ImGui::GetScrollX());
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 154.0f, row_pos.y + 4.0f));
        ImGui::TextDisabled("%+.0fdB | %zu", trk.rms_db, trk.notes.size());

        // Second row of Track Header: A:M / A:S, M:M / M:S, GM Program dropdown
        ImGui::SetCursorScreenPos(ImVec2(row_pos.x + 10.0f, row_pos.y + 27.0f));
        bool mix_dirty = false;
        auto toggle_btn = [&](const char* lbl, bool& flag, ImVec4 active_col) {
            if (flag) ImGui::PushStyleColor(ImGuiCol_Button, active_col);
            if (ImGui::SmallButton(lbl)) {
                flag      = !flag;
                mix_dirty = true;
            }
            if (flag) ImGui::PopStyleColor();
        };
        toggle_btn("A:M", mix.audio_mute, ImVec4(0.68f, 0.24f, 0.24f, 1.0f));
        ImGui::SameLine(0.0f, 3.0f);
        toggle_btn("A:S", mix.audio_solo, ImVec4(0.75f, 0.60f, 0.14f, 1.0f));
        ImGui::SameLine(0.0f, 6.0f);
        toggle_btn("M:M", mix.midi_mute, ImVec4(0.68f, 0.24f, 0.24f, 1.0f));
        ImGui::SameLine(0.0f, 3.0f);
        toggle_btn("M:S", mix.midi_solo, ImVec4(0.20f, 0.62f, 0.85f, 1.0f));
        if (mix_dirty) {
            audio_.sync_track_mixers(project_.session.track_mixer);
        }

        ImGui::SameLine(0.0f, 6.0f);
        if (sk == StemKind::Drums) {
            ImGui::TextDisabled("Ch10 Drum Kit");
        } else {
            ImGui::SetNextItemWidth(124.0f);
            int cur_prog = std::clamp(project_.session.track_gm_programs[idx], 0, 127);
            if (ImGui::BeginCombo("##gm", gm_names[static_cast<size_t>(cur_prog)])) {
                for (int p = 0; p < 128; ++p) {
                    const bool is_sel = (p == cur_prog);
                    if (ImGui::Selectable(gm_names[static_cast<size_t>(p)], is_sel)) {
                        project_.session.track_gm_programs[idx] = p;
                        on_tracks_or_edits_changed(false);
                    }
                    if (is_sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
        }

        // Waveform + Mini-MIDI Overlay Canvas
        const ImVec2 c_min(row_pos.x + header_w + 4.0f, row_pos.y);
        const ImVec2 c_max(c_min.x + canvas_w, row_pos.y + lane_h);
        dl->AddRectFilled(c_min, c_max, selected ? IM_COL32(22, 27, 37, 255) : IM_COL32(16, 19, 25, 255), 3.0f);
        dl->AddRect(c_min, c_max, selected ? stem_color_u32(sk, 0.70f) : IM_COL32(42, 48, 60, 200), 3.0f);

        dl->PushClipRect(c_min, c_max, true);

        // Beat & Downbeat vertical lines
        const auto& grid = project_.session.beat_grid;
        for (double bt : grid.beats_sec) {
            if (bt < view_t0 || bt > view_t1) continue;
            const float x = time_to_x(bt, c_min.x);
            dl->AddLine(ImVec2(x, c_min.y), ImVec2(x, c_max.y), IM_COL32(55, 62, 78, 70), 1.0f);
        }
        for (double dbt : grid.downbeats_sec) {
            if (dbt < view_t0 || dbt > view_t1) continue;
            const float x = time_to_x(dbt, c_min.x);
            dl->AddLine(ImVec2(x, c_min.y), ImVec2(x, c_max.y), IM_COL32(105, 118, 145, 130), 1.0f);
        }

        // Waveform envelope
        const auto& wf = waveforms_[idx];
        if (!wf.empty()) {
            const float mid_y   = 0.5f * (c_min.y + c_max.y);
            const float half_h  = 0.44f * lane_h;
            const double b_sec  = static_cast<double>(wf.samples_per_bucket) / static_cast<double>(wf.sample_rate);
            const ImU32 wf_col  = stem_color_u32(sk, mix.audio_mute ? 0.16f : 0.42f);
            const int px_count  = static_cast<int>(canvas_w);
            for (int px_i = 0; px_i < px_count; px_i += 2) {
                const double t_a = view_t0 + (static_cast<double>(px_i) / px_per_s);
                const double t_b = view_t0 + (static_cast<double>(px_i + 2) / px_per_s);
                if (t_b < 0.0) continue;
                const int b0 = std::max(0, static_cast<int>(std::floor(t_a / b_sec)));
                const int b1 = std::min(static_cast<int>(wf.max_val.size()) - 1, static_cast<int>(std::ceil(t_b / b_sec)));
                if (b0 > b1 || b0 >= static_cast<int>(wf.max_val.size())) break;
                float lo = 0.0f, hi = 0.0f;
                for (int bi = b0; bi <= b1; ++bi) {
                    lo = std::min(lo, wf.min_val[static_cast<size_t>(bi)]);
                    hi = std::max(hi, wf.max_val[static_cast<size_t>(bi)]);
                }
                const float x = c_min.x + static_cast<float>(px_i);
                dl->AddLine(ImVec2(x, mid_y - hi * half_h), ImVec2(x, mid_y - lo * half_h), wf_col, 1.5f);
            }
        }

        // Overlaid translucent mini-MIDI bars
        if (!trk.notes.empty()) {
            int p_lo = 127, p_hi = 0;
            for (const auto& n : trk.notes) {
                p_lo = std::min(p_lo, n.pitch);
                p_hi = std::max(p_hi, n.pitch);
            }
            p_lo = std::max(0, p_lo - 2);
            p_hi = std::min(127, std::max(p_lo + 12, p_hi + 2));
            const ImU32 note_col = stem_color_u32(sk, mix.midi_mute ? 0.25f : 0.92f);

            for (const auto& n : trk.notes) {
                if (n.offset_sec < view_t0 || n.onset_sec > view_t1) continue;
                const float x0   = time_to_x(n.onset_sec, c_min.x);
                const float x1   = std::max(x0 + 2.5f, time_to_x(n.offset_sec, c_min.x));
                const float norm = static_cast<float>(n.pitch - p_lo) / static_cast<float>(std::max(1, p_hi - p_lo));
                const float y    = c_max.y - 6.0f - norm * (lane_h - 12.0f);
                dl->AddRectFilled(ImVec2(x0, y - 1.8f), ImVec2(x1, y + 1.8f), note_col, 1.0f);
            }
        }

        // Live Playhead line
        const float play_x = time_to_x(play_s, c_min.x);
        dl->AddLine(ImVec2(play_x, c_min.y), ImVec2(play_x, c_max.y), IM_COL32(255, 214, 74, 225), 1.5f);
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(c_min);
        ImGui::InvisibleButton("##lane_canvas_hit", ImVec2(canvas_w, lane_h));
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            select_stem(sk);
            const double click_t =
                std::clamp(view_t0 + (ImGui::GetIO().MousePos.x - c_min.x) / px_per_s, 0.0, dur_s);
            audio_.seek_seconds(click_t);
        }

        ImGui::SetCursorScreenPos(ImVec2(row_pos.x, row_pos.y + lane_h + 3.0f));
        ImGui::PopID();
    }

    // Collapsible Inactive / Gated Stems Drawer
    if (!gated_indices.empty()) {
        char drawer_lbl[96];
        std::snprintf(drawer_lbl, sizeof(drawer_lbl), "Inactive / Gated Stems (%zu below threshold)", gated_indices.size());
        if (ImGui::CollapsingHeader(drawer_lbl, project_.ui.show_gated_stems_drawer ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
            project_.ui.show_gated_stems_drawer = true;
            for (int s : gated_indices) {
                const auto idx   = static_cast<size_t>(s);
                const auto sk    = static_cast<StemKind>(s);
                const auto& spec = stem_spec(sk);
                ImGui::PushID(1000 + s);
                ImGui::ColorButton("##c", stem_color_vec4(sk), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
                ImGui::SameLine();
                ImGui::Text("%-20s  (%+.1f dB RMS)", spec.display_name, project_.session.stem_rms_db[idx]);
                ImGui::SameLine(280.0f);
                ImGui::BeginDisabled(is_busy());
                if (ImGui::SmallButton("Enable & Transcribe on GPU")) {
                    start_retranscribe_stem_async(sk);
                }
                ImGui::EndDisabled();
                ImGui::SameLine();
                if (ImGui::SmallButton("Open Empty MIDI Track")) {
                    project_.session.track_force_active[idx] = true;
                    on_tracks_or_edits_changed(false);
                    select_stem(sk);
                }
                ImGui::PopID();
            }
        } else {
            project_.ui.show_gated_stems_drawer = false;
        }
    }

    ImGui::EndChild();
    ImGui::End();
}

void WorkstationUI::render_piano_roll() {
    ImGui::Begin("Interactive Piano Roll");

    if (!has_session_) {
        ImGui::TextDisabled("Load or transcribe an audio song to edit MIDI notes in the Piano Roll.");
        ImGui::End();
        return;
    }

    const StemKind cur_stem  = project_.ui.selected_stem;
    const auto     s_idx     = static_cast<size_t>(cur_stem);
    const bool     is_drums  = (cur_stem == StemKind::Drums);
    auto&          cur_track = project_.session.tracks[s_idx];

    // Piano Roll Top Toolbar
    ImGui::ColorButton("##stem_dot", stem_color_vec4(cur_stem), ImGuiColorEditFlags_NoTooltip, ImVec2(14, 14));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(165.0f);
    if (ImGui::BeginCombo("##pr_stem_sel", cur_track.name.c_str())) {
        for (int s = 0; s < kNumStems; ++s) {
            const auto& t  = project_.session.tracks[static_cast<size_t>(s)];
            char item_buf[96];
            std::snprintf(item_buf, sizeof(item_buf), "%s (%zu notes)%s",
                          t.name.c_str(), t.notes.size(), t.gated ? " [Gated]" : "");
            if (ImGui::Selectable(item_buf, s == static_cast<int>(cur_stem))) {
                select_stem(static_cast<StemKind>(s));
            }
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine();
    auto tool_radio = [&](const char* label, PianoRollTool t) {
        const bool active = (tool_ == t);
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.52f, 0.78f, 1.0f));
        if (ImGui::SmallButton(label)) tool_ = t;
        if (active) ImGui::PopStyleColor();
    };
    tool_radio("[1] Select", PianoRollTool::Select);
    ImGui::SameLine(0.0f, 3.0f);
    tool_radio("[2] Draw", PianoRollTool::Draw);
    ImGui::SameLine(0.0f, 3.0f);
    tool_radio("[3] Erase", PianoRollTool::Erase);

    ImGui::SameLine();
    ImGui::BeginDisabled(selected_note_ids_.empty());
    if (ImGui::SmallButton("[S] Split")) {
        const double split_t = audio_.position_seconds();
        std::set<int> new_sel;
        for (int nid : selected_note_ids_) {
            std::pair<int, int> out_ids{-1, -1};
            if (auto cmd = make_split_note_cmd(project_.session, cur_stem, nid, split_t, &out_ids)) {
                history_.execute(std::move(cmd), project_.session);
                new_sel.insert(out_ids.first);
                new_sel.insert(out_ids.second);
            }
        }
        if (!new_sel.empty()) {
            selected_note_ids_ = std::move(new_sel);
            audio_.update_midi_schedule(project_.session);
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine(0.0f, 3.0f);
    ImGui::BeginDisabled(selected_note_ids_.size() < 2);
    if (ImGui::SmallButton("[G] Glue")) {
        int glued_id = -1;
        if (auto cmd = make_glue_notes_cmd(project_.session, cur_stem, selected_note_ids_, &glued_id)) {
            history_.execute(std::move(cmd), project_.session);
            selected_note_ids_.clear();
            if (glued_id != -1) selected_note_ids_.insert(glued_id);
            audio_.update_midi_schedule(project_.session);
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::Checkbox("Snap", &project_.ui.snap_to_grid);
    ImGui::SameLine();
    ImGui::Checkbox("Ghost", &project_.ui.show_ghost_notes);
    ImGui::SameLine();
    if (ImGui::Checkbox("Spectrogram", &project_.ui.show_spectrogram)) {
        rebuild_selected_spectrogram();
    }
    if (project_.ui.show_spectrogram) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(72.0f);
        float spec_pct = spectrogram_opacity_ * 100.0f;
        if (ImGui::SliderFloat("##spec_op", &spec_pct, 10.0f, 90.0f, "Op %.0f%%")) {
            spectrogram_opacity_ = std::clamp(spec_pct / 100.0f, 0.10f, 0.90f);
        }
    }
    ImGui::SameLine();
    ImGui::Checkbox("Vel", &show_velocity_lane_);
    if (!is_drums) {
        ImGui::SameLine();
        ImGui::Checkbox("Bend", &show_pitchbend_lane_);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Fit Pitch")) {
        need_zoom_to_fit_ = true;
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(!history_.can_undo());
    if (ImGui::SmallButton("Undo")) {
        history_.undo(project_.session);
        audio_.update_midi_schedule(project_.session);
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 3.0f);
    ImGui::BeginDisabled(!history_.can_redo());
    if (ImGui::SmallButton("Redo")) {
        history_.redo(project_.session);
        audio_.update_midi_schedule(project_.session);
    }
    ImGui::EndDisabled();

    // Auto-center pitch range onto median pitch of active track's notes when requested
    if (need_zoom_to_fit_) {
        need_zoom_to_fit_ = false;
        if (!cur_track.notes.empty()) {
            std::vector<int> pitches;
            pitches.reserve(cur_track.notes.size());
            for (const auto& n : cur_track.notes) pitches.push_back(n.pitch);
            std::sort(pitches.begin(), pitches.end());
            pianoroll_center_pitch_ = std::clamp(pitches[pitches.size() / 2], 12, 115);
        } else {
            pianoroll_center_pitch_ = is_drums ? 42 : 60;
        }
    }

    const ImVec2 avail      = ImGui::GetContentRegionAvail();
    const float key_w       = is_drums ? 156.0f : 68.0f;
    const float vel_h       = show_velocity_lane_ ? 64.0f : 0.0f;
    const float pb_h        = (!is_drums && show_pitchbend_lane_) ? 58.0f : 0.0f;
    const float scroll_h    = 18.0f;
    const float grid_h      = std::max(90.0f, avail.y - vel_h - pb_h - scroll_h - 8.0f);
    const float grid_w      = std::max(120.0f, avail.x - key_w - 6.0f);
    const float px_per_s    = std::clamp(project_.ui.piano_roll_px_per_sec, 40.0f, 700.0f);
    const float row_h       = std::clamp(project_.ui.piano_roll_row_height, 8.0f, 28.0f);
    const double dur_s      = std::max(1.0, project_.session.duration_sec);
    const double play_s     = audio_.position_seconds();

    if (follow_playhead_ && audio_.is_playing()) {
        const float play_dx = static_cast<float>(play_s - pianoroll_scroll_s_) * px_per_s;
        if (play_dx > grid_w * 0.82f || play_dx < 0.0f) {
            pianoroll_scroll_s_ = static_cast<float>(std::max(0.0, play_s - (grid_w * 0.15f) / px_per_s));
        }
    }

    // Horizontal Scrollbar
    const float max_pr_scroll = std::max(0.0f, static_cast<float>(dur_s) - (grid_w / px_per_s) * 0.4f);
    ImGui::SetNextItemWidth(avail.x * 0.55f);
    ImGui::SliderFloat("##pr_hscroll", &pianoroll_scroll_s_, 0.0f, std::max(0.01f, max_pr_scroll), "Scroll %.2fs");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(avail.x * 0.22f);
    ImGui::SliderFloat("##pr_hzoom", &project_.ui.piano_roll_px_per_sec, 40.0f, 700.0f, "H-Zoom %.0f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(avail.x * 0.20f);
    ImGui::SliderInt("##pr_vcenter", &pianoroll_center_pitch_, 10, 118, "Center Key %d");

    const float total_pitch_h = 128.0f * row_h;
    const float center_y_off  = (127.0f - static_cast<float>(pianoroll_center_pitch_)) * row_h;
    const float scroll_y_px   = std::clamp(center_y_off - grid_h * 0.5f, 0.0f, std::max(0.0f, total_pitch_h - grid_h));

    const ImVec2 origin    = ImGui::GetCursorScreenPos();
    const ImVec2 keys_min  = origin;
    const ImVec2 keys_max  = ImVec2(origin.x + key_w, origin.y + grid_h);
    const ImVec2 grid_min  = ImVec2(origin.x + key_w + 4.0f, origin.y);
    const ImVec2 grid_max  = ImVec2(grid_min.x + grid_w, origin.y + grid_h);

    const double view_t0 = pianoroll_scroll_s_;
    const double view_t1 = view_t0 + grid_w / px_per_s;

    auto time_to_x  = [&](double t) -> float { return grid_min.x + static_cast<float>(t - view_t0) * px_per_s; };
    auto x_to_time  = [&](float x) -> double { return view_t0 + static_cast<double>(x - grid_min.x) / px_per_s; };
    auto pitch_to_y = [&](int pitch) -> float {
        return grid_min.y + static_cast<float>(127 - pitch) * row_h - scroll_y_px;
    };
    auto y_to_pitch = [&](float y) -> int {
        const int row = static_cast<int>(std::floor((y - grid_min.y + scroll_y_px) / row_h));
        return std::clamp(127 - row, 0, 127);
    };

    ImDrawList* dl = ImGui::GetWindowDrawList();

    // ------------------------------------------------------------------------
    // A. Left Piano Keyboard / GM Drum Map Gutter (with Click-to-Audition)
    // ------------------------------------------------------------------------
    dl->AddRectFilled(keys_min, keys_max, IM_COL32(22, 24, 30, 255));
    dl->PushClipRect(keys_min, keys_max, true);
    const int p_top = std::clamp(y_to_pitch(grid_min.y) + 1, 0, 127);
    const int p_bot = std::clamp(y_to_pitch(grid_max.y) - 1, 0, 127);

    for (int p = p_bot; p <= p_top; ++p) {
        const float y0     = pitch_to_y(p);
        const float y1     = y0 + row_h;
        const bool black   = is_black_piano_key(p);
        const bool aud_now = (active_audition_pitch_ == p && active_audition_stem_ == cur_stem);

        ImU32 k_bg = black ? IM_COL32(34, 37, 46, 255) : IM_COL32(205, 212, 224, 255);
        if (is_drums) {
            k_bg = (gm_drum_key_name(p) != nullptr) ? IM_COL32(42, 48, 62, 255) : IM_COL32(26, 29, 36, 255);
        }
        if (aud_now) {
            k_bg = stem_color_u32(cur_stem, 1.0f);
        }
        dl->AddRectFilled(ImVec2(keys_min.x, y0), ImVec2(keys_max.x, y1 - 1.0f), k_bg);

        if (is_drums) {
            const std::string lbl = midi_pitch_display_name(p, true);
            const ImU32 t_col     = (gm_drum_key_name(p) != nullptr) ? IM_COL32(225, 232, 245, 255) : IM_COL32(115, 125, 145, 200);
            if (row_h >= 10.0f) {
                dl->AddText(ImVec2(keys_min.x + 5.0f, y0 + 1.0f), t_col, lbl.c_str());
            }
        } else if (p % 12 == 0 || row_h >= 16.0f) {
            const std::string lbl = midi_pitch_display_name(p, false);
            const ImU32 t_col     = black ? IM_COL32(215, 220, 230, 255) : IM_COL32(25, 28, 35, 255);
            dl->AddText(ImVec2(keys_min.x + 5.0f, y0 + 1.0f), t_col, lbl.c_str());
        }
    }
    dl->PopClipRect();

    ImGui::SetCursorScreenPos(keys_min);
    ImGui::InvisibleButton("##piano_keys_hit", ImVec2(key_w, grid_h));
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const int hp = y_to_pitch(ImGui::GetIO().MousePos.y);
        if (hp != active_audition_pitch_ || active_audition_stem_ != cur_stem) {
            if (active_audition_pitch_ >= 0) {
                audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
            }
            active_audition_pitch_ = hp;
            active_audition_stem_  = cur_stem;
            audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, hp, 104);
        }
    } else if (ImGui::IsItemDeactivated() && active_audition_pitch_ >= 0 && drag_mode_ == DragMode::None) {
        audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
        active_audition_pitch_ = -1;
    }

    // ------------------------------------------------------------------------
    // B. Main Note Grid Canvas (Pitch Rows + Spectrogram + Ghost Notes + Editable Notes)
    // ------------------------------------------------------------------------
    dl->AddRectFilled(grid_min, grid_max, IM_COL32(15, 17, 23, 255));
    dl->PushClipRect(grid_min, grid_max, true);

    // 1. Alternating pitch row bands
    for (int p = p_bot; p <= p_top; ++p) {
        const float y0   = pitch_to_y(p);
        const bool black = is_black_piano_key(p);
        if (black) {
            dl->AddRectFilled(ImVec2(grid_min.x, y0), ImVec2(grid_max.x, y0 + row_h), IM_COL32(11, 13, 18, 190));
        }
        const ImU32 line_c = (p % 12 == 0) ? IM_COL32(62, 72, 92, 160) : IM_COL32(34, 39, 50, 110);
        dl->AddLine(ImVec2(grid_min.x, y0 + row_h), ImVec2(grid_max.x, y0 + row_h), line_c, 1.0f);
    }

    // 2. Translucent Pitch-Aligned Stem Spectrogram Backdrop (Vulkan ImTextureID or software fallback)
    if (project_.ui.show_spectrogram && spectrogram_cpu_.duration_sec > 0.01 && !spectrogram_cpu_.rgba.empty()) {
        if (spectrogram_stem_ != static_cast<int>(cur_stem)) {
            rebuild_selected_spectrogram();
        }
        const double sp_dur = spectrogram_cpu_.duration_sec;
        const double vis_t0 = std::max(0.0, view_t0);
        const double vis_t1 = std::min(sp_dur, view_t1);
        if (vis_t1 > vis_t0) {
            const float x0 = time_to_x(vis_t0);
            const float x1 = time_to_x(vis_t1);
            const float u0 = static_cast<float>(vis_t0 / sp_dur);
            const float u1 = static_cast<float>(vis_t1 / sp_dur);
            const float v0 = std::clamp(scroll_y_px / total_pitch_h, 0.0f, 1.0f);
            const float v1 = std::clamp((scroll_y_px + grid_h) / total_pitch_h, 0.0f, 1.0f);
            const uint8_t a_u8 = static_cast<uint8_t>(std::clamp(spectrogram_opacity_, 0.05f, 1.0f) * 255.0f);

            if (spectrogram_tex_ != ImTextureID_Invalid) {
                dl->AddImage(
                    ImTextureRef(spectrogram_tex_),
                    ImVec2(x0, grid_min.y),
                    ImVec2(x1, grid_max.y),
                    ImVec2(u0, v0),
                    ImVec2(u1, v1),
                    IM_COL32(255, 255, 255, a_u8));
            } else {
                // Lightweight software cell fallback when running offscreen without Vulkan swapchain
                for (int p = p_bot; p <= p_top; ++p) {
                    const int s_row = 127 - p;
                    const float y0  = pitch_to_y(p);
                    for (int cx = 0; cx < 96; ++cx) {
                        const double ct0 = vis_t0 + (vis_t1 - vis_t0) * (static_cast<double>(cx) / 96.0);
                        const double ct1 = vis_t0 + (vis_t1 - vis_t0) * (static_cast<double>(cx + 1) / 96.0);
                        const int sx     = std::clamp(
                            static_cast<int>((ct0 / sp_dur) * spectrogram_cpu_.width), 0, spectrogram_cpu_.width - 1);
                        const size_t pi  = static_cast<size_t>((s_row * spectrogram_cpu_.width + sx) * 4);
                        const uint8_t ca = static_cast<uint8_t>((spectrogram_cpu_.rgba[pi + 3] * a_u8) / 255);
                        if (ca < 10) continue;
                        dl->AddRectFilled(
                            ImVec2(time_to_x(ct0), y0),
                            ImVec2(time_to_x(ct1), y0 + row_h),
                            IM_COL32(spectrogram_cpu_.rgba[pi], spectrogram_cpu_.rgba[pi + 1], spectrogram_cpu_.rgba[pi + 2], ca));
                    }
                }
            }
        }
    }

    // 3. Vertical Beat / Bar / Subdivision Grid Lines
    const auto& grid = project_.session.beat_grid;
    for (double bt : grid.beats_sec) {
        if (bt < view_t0 || bt > view_t1) continue;
        const float x = time_to_x(bt);
        dl->AddLine(ImVec2(x, grid_min.y), ImVec2(x, grid_max.y), IM_COL32(65, 74, 94, 105), 1.0f);
    }
    for (size_t bi = 0; bi < grid.downbeats_sec.size(); ++bi) {
        const double dbt = grid.downbeats_sec[bi];
        if (dbt < view_t0 || dbt > view_t1) continue;
        const float x = time_to_x(dbt);
        dl->AddLine(ImVec2(x, grid_min.y), ImVec2(x, grid_max.y), IM_COL32(130, 148, 182, 185), 1.5f);
        char b_lbl[32];
        std::snprintf(b_lbl, sizeof(b_lbl), "Bar %zu", bi + 1);
        dl->AddText(ImVec2(x + 4.0f, grid_min.y + 3.0f), IM_COL32(175, 195, 225, 175), b_lbl);
    }

    // 4. Ghost Notes from Other Active Tracks
    if (project_.ui.show_ghost_notes) {
        for (const auto& trk : project_.session.tracks) {
            if (trk.stem == cur_stem || trk.gated || trk.stem == StemKind::Drums) continue;
            const ImU32 g_fill = stem_color_u32(trk.stem, 0.16f);
            const ImU32 g_line = stem_color_u32(trk.stem, 0.34f);
            for (const auto& n : trk.notes) {
                if (n.offset_sec < view_t0 || n.onset_sec > view_t1 || n.pitch < p_bot || n.pitch > p_top) continue;
                const float x0 = time_to_x(n.onset_sec);
                const float x1 = std::max(x0 + 3.0f, time_to_x(n.offset_sec));
                const float y0 = pitch_to_y(n.pitch) + 1.5f;
                const float y1 = y0 + row_h - 3.0f;
                dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), g_fill, 2.0f);
                dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), g_line, 2.0f);
            }
        }
    }

    // 5. Active Track Editable Notes
    for (const auto& n : cur_track.notes) {
        if (n.offset_sec < view_t0 || n.onset_sec > view_t1 || n.pitch < p_bot - 1 || n.pitch > p_top + 1) continue;
        const float x0     = time_to_x(n.onset_sec);
        const float x1     = std::max(x0 + (is_drums ? 7.0f : 4.0f), time_to_x(n.offset_sec));
        const float y0     = pitch_to_y(n.pitch) + 1.0f;
        const float y1     = y0 + row_h - 2.0f;
        const bool is_sel  = selected_note_ids_.contains(n.raw_note_id);
        const float v_norm = 0.40f + 0.60f * (static_cast<float>(n.velocity) / 127.0f);

        const ImU32 fill_c   = stem_color_u32(cur_stem, is_sel ? 1.0f : (0.88f * v_norm));
        const ImU32 border_c = is_sel
            ? IM_COL32(255, 255, 255, 255)
            : (n.user_locked ? IM_COL32(255, 232, 130, 235) : IM_COL32(15, 18, 24, 210));

        dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), fill_c, 2.5f);
        dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), border_c, 2.5f, 0, is_sel ? 2.0f : 1.0f);

        // User-locked Layer-1 badge corner tick
        if (n.user_locked) {
            dl->AddTriangleFilled(
                ImVec2(x0, y0), ImVec2(x0 + 5.0f, y0), ImVec2(x0, y0 + 5.0f), IM_COL32(255, 238, 120, 255));
        }
        if (!is_drums && (x1 - x0) > 26.0f && row_h >= 12.0f) {
            const std::string nl = midi_pitch_display_name(n.pitch, false);
            dl->AddText(ImVec2(x0 + 4.0f, y0), IM_COL32(14, 16, 22, 235), nl.c_str());
        }
    }

    // 6. Rubber-Band Box Selection Overlay
    if (drag_mode_ == DragMode::BoxSelect) {
        const ImVec2 cur_m = ImGui::GetIO().MousePos;
        const ImVec2 b_min(std::min(drag_start_mouse_.x, cur_m.x), std::min(drag_start_mouse_.y, cur_m.y));
        const ImVec2 b_max(std::max(drag_start_mouse_.x, cur_m.x), std::max(drag_start_mouse_.y, cur_m.y));
        dl->AddRectFilled(b_min, b_max, IM_COL32(72, 188, 242, 42));
        dl->AddRect(b_min, b_max, IM_COL32(110, 210, 255, 215), 0.0f, 0, 1.2f);
    }

    // 7. Playhead Line
    const float play_x = time_to_x(play_s);
    dl->AddLine(ImVec2(play_x, grid_min.y), ImVec2(play_x, grid_max.y), IM_COL32(255, 214, 74, 240), 1.8f);
    dl->PopClipRect();

    // ------------------------------------------------------------------------
    // C. Interactive Mouse Editing on Note Grid Canvas
    // ------------------------------------------------------------------------
    ImGui::SetCursorScreenPos(grid_min);
    ImGui::InvisibleButton(
        "##pr_grid_hit",
        ImVec2(grid_w, grid_h),
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);

    const ImGuiIO& io        = ImGui::GetIO();
    const bool grid_hovered  = ImGui::IsItemHovered();
    const ImVec2 mouse_p     = io.MousePos;
    const double mouse_t_raw = std::max(0.0, x_to_time(mouse_p.x));
    const double mouse_t     = snap_time(mouse_t_raw, io.KeyAlt);
    const int    mouse_pitch = y_to_pitch(mouse_p.y);

    // Wheel Zoom & Scroll on Note Grid
    if (grid_hovered && std::abs(io.MouseWheel) > 0.0f) {
        if (io.KeyCtrl && io.KeyShift) {
            project_.ui.piano_roll_row_height =
                std::clamp(project_.ui.piano_roll_row_height + io.MouseWheel * 1.5f, 8.0f, 28.0f);
        } else if (io.KeyCtrl) {
            const double anchor_t = mouse_t_raw;
            project_.ui.piano_roll_px_per_sec =
                std::clamp(project_.ui.piano_roll_px_per_sec * (1.0f + 0.14f * io.MouseWheel), 40.0f, 700.0f);
            pianoroll_scroll_s_ = static_cast<float>(std::max(
                0.0, anchor_t - static_cast<double>(mouse_p.x - grid_min.x) / project_.ui.piano_roll_px_per_sec));
        } else if (io.KeyShift) {
            pianoroll_scroll_s_ =
                std::clamp(pianoroll_scroll_s_ - io.MouseWheel * (80.0f / px_per_s), 0.0f, std::max(0.01f, max_pr_scroll));
        } else {
            pianoroll_center_pitch_ = std::clamp(pianoroll_center_pitch_ + static_cast<int>(io.MouseWheel * 3.0f), 10, 118);
        }
    }

    // Hit-test note under mouse cursor (`edge_zone`: -1 = left edge, 0 = body, +1 = right edge)
    auto hit_test_note = [&](ImVec2 mp, int& out_edge) -> const NoteEvent* {
        out_edge = 0;
        for (auto it = cur_track.notes.rbegin(); it != cur_track.notes.rend(); ++it) {
            const float x0 = time_to_x(it->onset_sec);
            const float x1 = std::max(x0 + (is_drums ? 7.0f : 4.0f), time_to_x(it->offset_sec));
            const float y0 = pitch_to_y(it->pitch);
            const float y1 = y0 + row_h;
            if (mp.x >= x0 - 2.0f && mp.x <= x1 + 2.0f && mp.y >= y0 && mp.y <= y1) {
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

        // Start Left-Button Interaction
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            int hit_edge         = 0;
            const NoteEvent* hit = hit_test_note(mouse_p, hit_edge);
            drag_start_mouse_    = mouse_p;

            if (tool_ == PianoRollTool::Draw || (tool_ == PianoRollTool::Select && !hit && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))) {
                // Draw a brand-new note in Layer 1 UserEditOverlay
                drag_before_overlay_ = project_.session.overlays[s_idx];
                const double step    = current_grid_step_sec(mouse_t);
                const double t0      = mouse_t;
                const double t1      = is_drums ? (t0 + 0.10) : (t0 + std::max(0.08, step));
                const NoteEvent created =
                    project_.session.overlays[s_idx].add_drawn_note(mouse_pitch, t0, t1, 98);
                project_.session.track_force_active[s_idx] = true;
                project_.session.recompute_tracks();
                audio_.update_midi_schedule(project_.session);

                selected_note_ids_  = {created.raw_note_id};
                drag_primary_id_    = created.raw_note_id;
                drag_anchor_time_s_ = t0;
                drag_mode_          = DragMode::DrawNewNote;

                active_audition_pitch_ = mouse_pitch;
                active_audition_stem_  = cur_stem;
                audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, mouse_pitch, 98);
            } else if (tool_ == PianoRollTool::Select && hit) {
                if (io.KeyShift) {
                    if (selected_note_ids_.contains(hit->raw_note_id)) selected_note_ids_.erase(hit->raw_note_id);
                    else selected_note_ids_.insert(hit->raw_note_id);
                } else if (!selected_note_ids_.contains(hit->raw_note_id)) {
                    selected_note_ids_ = {hit->raw_note_id};
                }

                drag_before_overlay_ = project_.session.overlays[s_idx];
                drag_initial_notes_.clear();
                for (const auto& n : cur_track.notes) {
                    if (selected_note_ids_.contains(n.raw_note_id)) {
                        drag_initial_notes_.push_back(n);
                    }
                }
                drag_primary_id_    = hit->raw_note_id;
                drag_anchor_time_s_ = mouse_t_raw;
                drag_anchor_pitch_  = mouse_pitch;
                drag_mode_          = (hit_edge < 0) ? DragMode::ResizeLeft
                                                     : ((hit_edge > 0) ? DragMode::ResizeRight : DragMode::MoveNotes);

                active_audition_pitch_ = hit->pitch;
                active_audition_stem_  = cur_stem;
                audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, hit->pitch, hit->velocity);
            } else if (tool_ == PianoRollTool::Select && !hit) {
                if (!io.KeyShift) selected_note_ids_.clear();
                drag_mode_ = DragMode::BoxSelect;
            }
        }
    }

    // Continue Active Drag
    if (drag_mode_ != DragMode::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (drag_mode_ == DragMode::BoxSelect) {
            const double t_a = x_to_time(std::min(drag_start_mouse_.x, mouse_p.x));
            const double t_b = x_to_time(std::max(drag_start_mouse_.x, mouse_p.x));
            const int p_hi   = y_to_pitch(std::min(drag_start_mouse_.y, mouse_p.y));
            const int p_lo   = y_to_pitch(std::max(drag_start_mouse_.y, mouse_p.y));
            if (!io.KeyShift) selected_note_ids_.clear();
            for (const auto& n : cur_track.notes) {
                if (n.offset_sec >= t_a && n.onset_sec <= t_b && n.pitch >= p_lo && n.pitch <= p_hi) {
                    selected_note_ids_.insert(n.raw_note_id);
                }
            }
        } else if (drag_mode_ == DragMode::DrawNewNote) {
            auto it = project_.session.overlays[s_idx].locked_notes.find(drag_primary_id_);
            if (it != project_.session.overlays[s_idx].locked_notes.end()) {
                const double end_t = is_drums
                    ? (drag_anchor_time_s_ + 0.10)
                    : std::max(drag_anchor_time_s_ + 0.03, snap_time(mouse_t_raw, io.KeyAlt));
                it->second.offset_sec = end_t;
                project_.session.recompute_tracks();
            }
        } else if (drag_mode_ == DragMode::MoveNotes || drag_mode_ == DragMode::ResizeLeft ||
                   drag_mode_ == DragMode::ResizeRight) {
            const double raw_dt = mouse_t_raw - drag_anchor_time_s_;
            const int    dp     = mouse_pitch - drag_anchor_pitch_;
            if (std::abs(raw_dt) > 1e-3 || dp != 0) {
                UserEditOverlay working = drag_before_overlay_;
                for (const auto& orig : drag_initial_notes_) {
                    NoteEvent mod = orig;
                    if (drag_mode_ == DragMode::MoveNotes) {
                        const double dur    = orig.duration_sec();
                        const double new_t0 = snap_time(std::max(0.0, orig.onset_sec + raw_dt), io.KeyAlt);
                        mod.onset_sec       = new_t0;
                        mod.offset_sec      = new_t0 + dur;
                        mod.pitch           = std::clamp(orig.pitch + dp, 0, 127);
                        if (orig.raw_note_id == drag_primary_id_ && mod.pitch != active_audition_pitch_) {
                            if (active_audition_pitch_ >= 0) {
                                audio_.trigger_audition_note_off(cur_stem, active_audition_pitch_);
                            }
                            active_audition_pitch_ = mod.pitch;
                            active_audition_stem_  = cur_stem;
                            audio_.trigger_audition_note_on(cur_stem, cur_track.gm_program, mod.pitch, mod.velocity);
                        }
                    } else if (drag_mode_ == DragMode::ResizeLeft) {
                        const double new_t0 = snap_time(std::max(0.0, orig.onset_sec + raw_dt), io.KeyAlt);
                        mod.onset_sec       = std::min(orig.offset_sec - 0.025, new_t0);
                    } else if (drag_mode_ == DragMode::ResizeRight) {
                        const double new_t1 = snap_time(std::max(0.03, orig.offset_sec + raw_dt), io.KeyAlt);
                        mod.offset_sec      = std::max(orig.onset_sec + 0.025, new_t1);
                    }
                    working.modify_note(mod);
                }
                project_.session.overlays[s_idx] = std::move(working);
                project_.session.recompute_tracks();
            }
        }
    } else if (drag_mode_ != DragMode::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        // Finalize Drag -> Commit Command onto Undo/Redo History & Hot-Swap Audio Schedule
        if (active_audition_pitch_ >= 0) {
            audio_.trigger_audition_note_off(active_audition_stem_, active_audition_pitch_);
            active_audition_pitch_ = -1;
        }

        if (drag_mode_ == DragMode::DrawNewNote || drag_mode_ == DragMode::MoveNotes ||
            drag_mode_ == DragMode::ResizeLeft || drag_mode_ == DragMode::ResizeRight) {
            const auto& after_ov = project_.session.overlays[s_idx];
            const bool modified  = (after_ov.locked_notes.size() != drag_before_overlay_.locked_notes.size()) ||
                (after_ov.next_user_id != drag_before_overlay_.next_user_id) ||
                !std::equal(
                    after_ov.locked_notes.begin(),
                    after_ov.locked_notes.end(),
                    drag_before_overlay_.locked_notes.begin(),
                    drag_before_overlay_.locked_notes.end(),
                    [](const auto& a, const auto& b) {
                        return a.first == b.first && a.second.pitch == b.second.pitch &&
                               std::abs(a.second.onset_sec - b.second.onset_sec) < 1e-6 &&
                               std::abs(a.second.offset_sec - b.second.offset_sec) < 1e-6 &&
                               a.second.velocity == b.second.velocity;
                    });

            if (modified) {
                const char* lbl = (drag_mode_ == DragMode::DrawNewNote)
                    ? "Draw Note"
                    : ((drag_mode_ == DragMode::MoveNotes) ? "Move Notes" : "Resize Notes");
                history_.record_applied(std::make_unique<OverlayTransitionCommand>(
                    cur_stem, lbl, drag_before_overlay_, after_ov));
                audio_.update_midi_schedule(project_.session);
            }
        }
        if (drag_mode_ != DragMode::BrushVelocity && drag_mode_ != DragMode::BrushPitchBend) {
            drag_mode_ = DragMode::None;
        }
    }

    // ------------------------------------------------------------------------
    // D. Velocity Stalks Sub-Lane (`1..127` brush editing)
    // ------------------------------------------------------------------------
    float next_y = grid_max.y + 4.0f;
    if (show_velocity_lane_) {
        const ImVec2 vl_lbl_min(origin.x, next_y);
        const ImVec2 vl_lbl_max(origin.x + key_w, next_y + vel_h - 4.0f);
        const ImVec2 vl_min(grid_min.x, next_y);
        const ImVec2 vl_max(grid_max.x, next_y + vel_h - 4.0f);

        dl->AddRectFilled(vl_lbl_min, vl_lbl_max, IM_COL32(22, 24, 30, 255));
        dl->AddText(ImVec2(vl_lbl_min.x + 6.0f, vl_lbl_min.y + 6.0f), IM_COL32(165, 178, 198, 255), "VELOCITY");

        dl->AddRectFilled(vl_min, vl_max, IM_COL32(16, 18, 24, 255));
        dl->AddRect(vl_min, vl_max, IM_COL32(42, 48, 62, 200));
        dl->PushClipRect(vl_min, vl_max, true);

        const float inner_h = (vl_max.y - vl_min.y) - 6.0f;
        for (const auto& n : cur_track.notes) {
            if (n.onset_sec < view_t0 - 0.1 || n.onset_sec > view_t1 + 0.1) continue;
            const float x      = time_to_x(n.onset_sec);
            const float h_frac = std::clamp(static_cast<float>(n.velocity) / 127.0f, 0.02f, 1.0f);
            const float y_top  = vl_max.y - 3.0f - h_frac * inner_h;
            const bool is_sel  = selected_note_ids_.contains(n.raw_note_id);
            const ImU32 col    = is_sel ? IM_COL32(255, 255, 255, 255) : stem_color_u32(cur_stem, 0.90f);
            dl->AddLine(ImVec2(x, vl_max.y - 2.0f), ImVec2(x, y_top), col, 2.5f);
            dl->AddCircleFilled(ImVec2(x, y_top), 3.2f, col);
        }
        dl->AddLine(ImVec2(play_x, vl_min.y), ImVec2(play_x, vl_max.y), IM_COL32(255, 214, 74, 200), 1.2f);
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(vl_min);
        ImGui::InvisibleButton("##vel_lane_hit", ImVec2(grid_w, vel_h - 4.0f));
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            drag_before_overlay_ = project_.session.overlays[s_idx];
            drag_mode_           = DragMode::BrushVelocity;
        }
        if (drag_mode_ == DragMode::BrushVelocity && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const float norm_y = std::clamp((vl_max.y - 3.0f - mouse_p.y) / std::max(1.0f, inner_h), 0.01f, 1.0f);
            const int target_v = std::clamp(static_cast<int>(std::lround(norm_y * 127.0f)), 1, 127);
            bool touched       = false;
            for (const auto& n : cur_track.notes) {
                const float nx = time_to_x(n.onset_sec);
                if (std::abs(nx - mouse_p.x) <= 9.0f &&
                    (selected_note_ids_.empty() || selected_note_ids_.contains(n.raw_note_id))) {
                    NoteEvent mod = n;
                    mod.velocity  = target_v;
                    project_.session.overlays[s_idx].modify_note(mod);
                    touched = true;
                }
            }
            if (touched) project_.session.recompute_tracks();
        } else if (drag_mode_ == DragMode::BrushVelocity && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            history_.record_applied(std::make_unique<OverlayTransitionCommand>(
                cur_stem, "Edit Velocity", drag_before_overlay_, project_.session.overlays[s_idx]));
            audio_.update_midi_schedule(project_.session);
            drag_mode_ = DragMode::None;
        }

        next_y += vel_h;
    }

    // ------------------------------------------------------------------------
    // E. Continuous Pitch-Bend Sub-Lane (`-range .. +range` semitones)
    // ------------------------------------------------------------------------
    if (!is_drums && show_pitchbend_lane_) {
        const ImVec2 pb_lbl_min(origin.x, next_y);
        const ImVec2 pb_lbl_max(origin.x + key_w, next_y + pb_h - 2.0f);
        const ImVec2 pb_min(grid_min.x, next_y);
        const ImVec2 pb_max(grid_max.x, next_y + pb_h - 2.0f);

        dl->AddRectFilled(pb_lbl_min, pb_lbl_max, IM_COL32(22, 24, 30, 255));
        dl->AddText(ImVec2(pb_lbl_min.x + 6.0f, pb_lbl_min.y + 4.0f), IM_COL32(165, 178, 198, 255), "BEND");
        ImGui::SetCursorScreenPos(ImVec2(pb_lbl_min.x + 6.0f, pb_lbl_min.y + 24.0f));
        if (ImGui::SmallButton("Zero")) {
            if (!cur_track.pitch_bends.empty()) {
                if (auto cmd = make_edit_pitch_bends_cmd(project_.session, cur_stem, {}, "Clear Pitch Bends")) {
                    history_.execute(std::move(cmd), project_.session);
                    audio_.update_midi_schedule(project_.session);
                }
            }
        }

        dl->AddRectFilled(pb_min, pb_max, IM_COL32(16, 18, 24, 255));
        dl->AddRect(pb_min, pb_max, IM_COL32(42, 48, 62, 200));
        dl->PushClipRect(pb_min, pb_max, true);

        const float mid_y   = 0.5f * (pb_min.y + pb_max.y);
        const float half_h  = 0.44f * (pb_max.y - pb_min.y);
        const float range_s = static_cast<float>(std::max(1, cur_track.pitch_bend_range_semitones));
        dl->AddLine(ImVec2(pb_min.x, mid_y), ImVec2(pb_max.x, mid_y), IM_COL32(80, 92, 115, 160), 1.0f);

        const auto& bends = cur_track.pitch_bends;
        for (size_t i = 0; i < bends.size(); ++i) {
            const auto& bp = bends[i];
            if (bp.time_sec < view_t0 - 0.5 || bp.time_sec > view_t1 + 0.5) continue;
            const float x = time_to_x(bp.time_sec);
            const float y = mid_y - std::clamp(bp.semitones / range_s, -1.0f, 1.0f) * half_h;
            if (i + 1 < bends.size()) {
                const float nx = time_to_x(bends[i + 1].time_sec);
                const float ny = mid_y - std::clamp(bends[i + 1].semitones / range_s, -1.0f, 1.0f) * half_h;
                dl->AddLine(ImVec2(x, y), ImVec2(nx, ny), stem_color_u32(cur_stem, 0.90f), 1.6f);
            }
            dl->AddCircleFilled(ImVec2(x, y), 2.0f, stem_color_u32(cur_stem, 1.0f));
        }
        dl->AddLine(ImVec2(play_x, pb_min.y), ImVec2(play_x, pb_max.y), IM_COL32(255, 214, 74, 200), 1.2f);
        dl->PopClipRect();

        ImGui::SetCursorScreenPos(pb_min);
        ImGui::InvisibleButton("##pb_lane_hit", ImVec2(grid_w, pb_h - 2.0f));
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            drag_before_overlay_ = project_.session.overlays[s_idx];
            if (!project_.session.overlays[s_idx].pitch_bends_override.has_value()) {
                project_.session.overlays[s_idx].pitch_bends_override = cur_track.pitch_bends;
            }
            drag_mode_ = DragMode::BrushPitchBend;
        }
        if (drag_mode_ == DragMode::BrushPitchBend && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const float norm_st = std::clamp((mid_y - mouse_p.y) / std::max(1.0f, half_h), -1.0f, 1.0f) * range_s;
            const double pt_t   = std::clamp(x_to_time(mouse_p.x), 0.0, dur_s);
            auto& vec           = *project_.session.overlays[s_idx].pitch_bends_override;
            std::erase_if(vec, [&](const PitchBendPoint& p) { return std::abs(p.time_sec - pt_t) < 0.025; });
            vec.push_back({pt_t, norm_st});
            std::sort(vec.begin(), vec.end(), [](const PitchBendPoint& a, const PitchBendPoint& b) {
                return a.time_sec < b.time_sec;
            });
            project_.session.recompute_tracks();
        } else if (drag_mode_ == DragMode::BrushPitchBend && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            history_.record_applied(std::make_unique<OverlayTransitionCommand>(
                cur_stem, "Draw Pitch Bend", drag_before_overlay_, project_.session.overlays[s_idx]));
            audio_.update_midi_schedule(project_.session);
            drag_mode_ = DragMode::None;
        }
    }

    ImGui::End();
}

void WorkstationUI::render_track_inspector() {
    ImGui::Begin("Track Inspector");

    if (!has_session_) {
        ImGui::TextDisabled("No active session.");
        ImGui::End();
        return;
    }

    const StemKind sk    = project_.ui.selected_stem;
    const auto     idx   = static_cast<size_t>(sk);
    const auto&    spec  = stem_spec(sk);
    const auto&    trk   = project_.session.tracks[idx];
    auto&          clean = project_.session.track_cleanup[idx];
    auto&          mix   = project_.session.track_mixer[idx];
    const auto&    ov    = project_.session.overlays[idx];

    ImGui::ColorButton("##insp_c", stem_color_vec4(sk), ImGuiColorEditFlags_NoTooltip, ImVec2(18, 18));
    ImGui::SameLine();
    ImGui::Text("%s  (Ch %d)", trk.name.c_str(), trk.midi_channel + 1);
    ImGui::TextDisabled("Stem Energy: %+.2f dB RMS | %s", trk.rms_db, trk.gated ? "GATED" : "ACTIVE");
    ImGui::TextDisabled("Notes: %zu (%zu locked, %zu deleted)",
                        trk.notes.size(), ov.locked_notes.size(), ov.deleted_raw_ids.size());

    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.98f, 1.0f), "Mixer & Instrument");
    bool mix_changed = false;
    mix_changed |= ImGui::SliderFloat("Audio Stem Gain", &mix.audio_gain, 0.0f, 2.0f, "%.2f");
    mix_changed |= ImGui::SliderFloat("MIDI Synth Gain", &mix.midi_gain, 0.0f, 2.0f, "%.2f");
    if (mix_changed) {
        audio_.sync_track_mixers(project_.session.track_mixer);
    }

    if (sk != StemKind::Drums) {
        const auto& gm_names = gm_program_names();
        int prog             = std::clamp(project_.session.track_gm_programs[idx], 0, 127);
        if (ImGui::BeginCombo("GM Program", gm_names[static_cast<size_t>(prog)])) {
            for (int p = 0; p < 128; ++p) {
                if (ImGui::Selectable(gm_names[static_cast<size_t>(p)], p == prog)) {
                    project_.session.track_gm_programs[idx] = p;
                    on_tracks_or_edits_changed(false);
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.98f, 1.0f), "Non-Destructive Post-Processing");
    ImGui::TextDisabled("Updates unlocked Layer-0 notes in < 2 ms");

    bool dirty       = false;
    bool tempo_dirty = false;

    dirty |= ImGui::SliderFloat("Energy Gate (dB)", &clean.energy_gate_db, -80.0f, -10.0f, "%.1f dB");
    dirty |= ImGui::Checkbox("Force Stem Active", &project_.session.track_force_active[idx]);
    dirty |= ImGui::SliderFloat("Onset Threshold", &clean.onset_threshold, 0.05f, 0.95f, "%.2f");
    if (sk != StemKind::Drums) {
        dirty |= ImGui::SliderFloat("Frame Threshold", &clean.frame_threshold, 0.05f, 0.95f, "%.2f");
        dirty |= ImGui::SliderFloat("Min Note Length", &clean.min_duration_ms, 10.0f, 250.0f, "%.0f ms");
        dirty |= ImGui::SliderFloat("Gap Healing", &clean.gap_heal_ms, 0.0f, 120.0f, "%.0f ms");
    }
    dirty |= ImGui::SliderInt("Min Velocity", &clean.min_velocity, 1, 100);

    ImGui::Separator();
    dirty |= ImGui::Checkbox("Cross-Stem Bleed Suppression", &clean.debleed_enabled);
    if (clean.debleed_enabled) {
        dirty |= ImGui::SliderFloat("Bleed Margin", &clean.debleed_margin_db, 3.0f, 24.0f, "%.1f dB");
    }

    static constexpr std::array<const char*, 7> kSubdivs = {"off", "1/4", "1/8", "1/16", "1/8T", "1/16T", "auto"};
    if (ImGui::BeginCombo("Quantize Grid", clean.quantize_subdivision.c_str())) {
        for (const char* sub : kSubdivs) {
            if (ImGui::Selectable(sub, clean.quantize_subdivision == sub)) {
                clean.quantize_subdivision = sub;
                dirty                      = true;
            }
        }
        ImGui::EndCombo();
    }
    if (clean.quantize_subdivision != "off") {
        dirty |= ImGui::SliderFloat("Quantize Strength", &clean.quantize_strength, 0.0f, 1.0f, "%.2f");
    }

    if (sk != StemKind::Drums) {
        bool pb_en   = clean.pitch_bend_enabled.value_or(spec.pitch_bend_default);
        bool mono_en = clean.mono_priority.value_or(spec.mono_priority_default);
        if (ImGui::Checkbox("Continuous Pitch Bend", &pb_en)) {
            clean.pitch_bend_enabled = pb_en;
            dirty                    = true;
        }
        if (ImGui::Checkbox("Monophonic Lead/Bass Priority", &mono_en)) {
            clean.mono_priority = mono_en;
            dirty               = true;
        }
    }

    if (ImGui::Checkbox("Dynamic beat_this Tempo Map", &project_.session.dynamic_tempo)) {
        dirty       = true;
        tempo_dirty = true;
    }

    if (dirty) {
        on_tracks_or_edits_changed(tempo_dirty);
    }

    ImGui::Separator();
    if (ImGui::Button("Apply Thresholds to All 12 Tracks", ImVec2(-1.0f, 0.0f))) {
        for (int s = 0; s < kNumStems; ++s) {
            project_.session.track_cleanup[static_cast<size_t>(s)] = clean;
        }
        on_tracks_or_edits_changed(false);
        status_msg_ = "Applied cleanup settings across all 12 tracks.";
    }

    ImGui::BeginDisabled(is_busy());
    if (ImGui::Button("Re-transcribe Track on GPU", ImVec2(-1.0f, 0.0f))) {
        start_retranscribe_stem_async(sk);
    }
    ImGui::EndDisabled();

    ImGui::BeginDisabled(ov.empty());
    if (ImGui::Button("Reset Manual Edits (Undoable)", ImVec2(-1.0f, 0.0f))) {
        if (auto cmd = make_reset_track_edits_cmd(project_.session, sk)) {
            history_.execute(std::move(cmd), project_.session);
            selected_note_ids_.clear();
            audio_.update_midi_schedule(project_.session);
            status_msg_ = "Cleared manual edits on " + trk.name + ".";
        }
    }
    ImGui::EndDisabled();

    ImGui::End();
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
        else if (popup_mode_ == PathPopupMode::ExportMidi) title = "Export Multi-Track SMF Type 1 (.mid)";
        else if (popup_mode_ == PathPopupMode::ExportStems) title = "Export Separated WAV Stems Folder";

        ImGui::Text("%s", title);
        ImGui::SetNextItemWidth(440.0f);
        const bool enter = ImGui::InputText("##filepath", path_input_buf_.data(), path_input_buf_.size(),
                                            ImGuiInputTextFlags_EnterReturnsTrue);

        if (popup_mode_ == PathPopupMode::SaveProject) {
            ImGui::Checkbox("Single-file portable .midifier bundle (embed stem audio)", &save_embed_stems_);
        } else if (popup_mode_ == PathPopupMode::ExportStems) {
            ImGui::Checkbox("Include silent / gated stems", &export_gated_stems_);
        }

        if (ImGui::Button("Confirm", ImVec2(120.0f, 0.0f)) || enter) {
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
        if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f))) {
            popup_mode_ = PathPopupMode::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void WorkstationUI::render_frame() {
    poll_worker_and_queued_actions();
    handle_global_shortcuts();
    render_main_menu_bar();

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    constexpr ImGuiWindowFlags kHostFlags =
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
        ImGuiWindowFlags_NoDocking;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##MidifierDockHost", nullptr, kHostFlags);
    ImGui::PopStyleVar(3);

    const ImGuiID dockspace_id = ImGui::GetID("MidifierMainDockSpace");
    if (!dock_layout_built_) {
        dock_layout_built_ = true;
        build_default_dock_layout(dockspace_id);
    }
    ImGui::DockSpace(dockspace_id, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_None);
    ImGui::End();

    render_transport_bar();
    render_arrangement_timeline();
    render_piano_roll();
    render_track_inspector();
    render_path_modal_popups();
}

} // namespace midifier
