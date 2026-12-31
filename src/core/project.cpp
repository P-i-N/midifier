#include "core/project.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace stem {

namespace {

constexpr char     kBundleMagic[8] = {'S', 'T', 'E', 'M', 'P', 'J', '0', '2'};
constexpr uint32_t kFormatVersion  = 2;

void write_u32(std::ostream& os, uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_u64(std::ostream& os, uint64_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
uint32_t read_u32(std::istream& is) {
    uint32_t v = 0;
    if (!is.read(reinterpret_cast<char*>(&v), sizeof(v))) throw std::runtime_error("Unexpected EOF in .stem project");
    return v;
}
uint64_t read_u64(std::istream& is) {
    uint64_t v = 0;
    if (!is.read(reinterpret_cast<char*>(&v), sizeof(v))) throw std::runtime_error("Unexpected EOF in .stem project");
    return v;
}

nlohmann::json beat_grid_to_json(const BeatGrid& g) {
    nlohmann::json pivots = nlohmann::json::array();
    for (const auto& pv : g.bar_pivots) {
        pivots.push_back({{"t", pv.time_sec}, {"bpm", pv.bpm}, {"bpb", pv.beats_per_bar}, {"bu", pv.beat_unit}});
    }
    nlohmann::json segs = nlohmann::json::array();
    for (const auto& s : g.tempo_segments) {
        segs.push_back({{"t", s.time_sec}, {"bpm", s.bpm}});
    }
    return {
        {"beats_sec", g.beats_sec},
        {"downbeats_sec", g.downbeats_sec},
        {"bar_pivots", pivots},
        {"beats_per_bar", g.beats_per_bar},
        {"beat_unit", g.beat_unit},
        {"median_bpm", g.median_bpm},
        {"tempo_segments", segs},
    };
}

BeatGrid beat_grid_from_json(const nlohmann::json& j) {
    BeatGrid g;
    if (!j.is_object()) return g;
    g.beats_sec     = j.value("beats_sec", std::vector<double>{});
    g.downbeats_sec = j.value("downbeats_sec", std::vector<double>{});
    g.beats_per_bar = j.value("beats_per_bar", 4);
    g.beat_unit     = j.value("beat_unit", 4);
    g.median_bpm    = j.value("median_bpm", 120.0);
    if (j.contains("bar_pivots") && j["bar_pivots"].is_array()) {
        for (const auto& pv : j["bar_pivots"]) {
            g.bar_pivots.push_back({pv.value("t", 0.0), pv.value("bpm", g.median_bpm),
                                    pv.value("bpb", g.beats_per_bar), pv.value("bu", g.beat_unit)});
        }
    }
    if (j.contains("tempo_segments") && j["tempo_segments"].is_array()) {
        for (const auto& s : j["tempo_segments"]) {
            g.tempo_segments.push_back({s.value("t", 0.0), s.value("bpm", g.median_bpm)});
        }
    }
    return g;
}

std::string absolutize_path_string(const std::filesystem::path& p) {
    if (p.empty()) return {};
    std::error_code ec;
    if (p.is_relative()) {
        auto abs_p = std::filesystem::weakly_canonical(p, ec);
        if (!ec && !abs_p.empty()) return abs_p.string();
        abs_p = std::filesystem::absolute(p, ec);
        if (!ec && !abs_p.empty()) return abs_p.string();
    }
    return p.string();
}

nlohmann::json serialize_project_json(const StemProject& proj, bool embed_stems, const std::string& stems_dir_rel) {
    const auto& s = proj.session;
    nlohmann::json j;
    j["format"]         = "stem_project";
    j["version"]        = kFormatVersion;
    j["embed_stems"]    = embed_stems;
    j["stems_dir"]      = stems_dir_rel;
    j["workflow_stage"] = static_cast<int>(s.workflow_stage);
    j["source_path"]    = absolutize_path_string(s.source_path);
    j["gpu_device"]     = s.gpu_device_name;
    j["used_vulkan"]         = s.used_vulkan;
    j["dynamic_tempo"]       = s.dynamic_tempo;
    j["used_separator_kind"] = static_cast<int>(s.used_separator_kind);
    j["extracted_stem_mask"] = static_cast<int>(s.extracted_stem_mask);
    j["sample_rate"]         = s.sample_rate;
    j["duration_sec"]   = s.duration_sec;
    j["song_start_sec"] = s.song_start_sec;
    j["song_end_sec"]   = s.song_end_sec;

    j["initial_beat_grid"] = beat_grid_to_json(s.initial_beat_grid);
    j["source_beat_grid"]  = beat_grid_to_json(s.source_beat_grid);
    j["beat_grid"]         = beat_grid_to_json(s.beat_grid);

    j["tempo_warp"] = {
        {"enabled", s.tempo_warp.enabled},
        {"target_bpm", s.tempo_warp.target_bpm},
    };

    j["master"] = {
        {"speed", s.master.speed},
        {"transpose_semitones", s.master.transpose_semitones},
        {"fine_cents", s.master.fine_cents},
        {"preserve_formants", s.master.preserve_formants},
        {"ab_original_mix", s.master.ab_original_mix},
        {"count_in_bars", s.master.count_in_bars},
        {"loop_trainer_enabled", s.master.loop_trainer_enabled},
        {"loop_trainer_start_speed", s.master.loop_trainer_start_speed},
        {"loop_trainer_step", s.master.loop_trainer_step},
        {"loop_trainer_repeats", s.master.loop_trainer_repeats},
        {"master_gain", s.master.master_gain},
        {"limiter_enabled", s.master.limiter_enabled},
    };

    j["ui"] = {
        {"view_stage", static_cast<int>(proj.ui.view_stage)},
        {"selected_stem", static_cast<int>(proj.ui.selected_stem)},
        {"playhead_sec", proj.ui.playhead_sec},
        {"metronome_enabled", proj.ui.metronome_enabled},
        {"metronome_volume", proj.ui.metronome_volume},
        {"loop_enabled", proj.ui.loop_enabled},
        {"loop_start_sec", proj.ui.loop_start_sec},
        {"loop_end_sec", proj.ui.loop_end_sec},
        {"follow_playhead", proj.ui.follow_playhead},
        {"snap_grid_div", proj.ui.snap_grid_div},
        {"beat_view_px_per_sec", proj.ui.beat_view_px_per_sec},
        {"beat_view_scroll_s", proj.ui.beat_view_scroll_s},
        {"timeline_px_per_sec", proj.ui.timeline_px_per_sec},
        {"timeline_scroll_s", proj.ui.timeline_scroll_s},
        {"selected_pivot_index", proj.ui.selected_pivot_index},
        {"timeline_tool", proj.ui.timeline_tool},
        {"duck_paint_gain_db", proj.ui.duck_paint_gain_db},
        {"duck_paint_fade_ms", proj.ui.duck_paint_fade_ms},
        {"show_silent_stems", proj.ui.show_silent_stems},
        {"snap_to_grid", proj.ui.snap_to_grid},
        {"separator_model_mode", proj.ui.separator_model_mode},
        {"separation_speed_mode", proj.ui.separation_speed_mode},
        {"auto_prune_silent", proj.ui.auto_prune_silent},
        {"stem_decode_mask", proj.ui.stem_decode_mask},
        {"export_preset", proj.ui.export_preset},
        {"export_format", proj.ui.export_format},
        {"export_include_silent", proj.ui.export_include_silent},
        {"export_bake_fx", proj.ui.export_bake_fx},
        {"save_embed_stems", proj.ui.save_embed_stems},
        {"guitar_capo_fret", proj.ui.guitar_capo_fret},
        {"guitar_tuning", proj.ui.guitar_tuning},
        {"show_guitar_chords_track", proj.ui.show_guitar_chords_track},
        {"metronome_count_in_bars", proj.ui.metronome_count_in_bars},
    };

    // Harmony (M2)
    nlohmann::json chords_j = nlohmann::json::array();
    for (const auto& c : s.harmony.chords) {
        chords_j.push_back({{"t0", c.start_sec}, {"t1", c.end_sec}, {"root", c.root_pc},
                            {"qual", c.quality}, {"bass", c.bass_pc}, {"conf", c.confidence}, {"ed", c.user_edited}});
    }
    nlohmann::json secs_j = nlohmann::json::array();
    for (const auto& sc : s.harmony.sections) {
        secs_j.push_back({{"t0", sc.start_sec}, {"t1", sc.end_sec}, {"lbl", sc.label},
                          {"col", sc.color_idx}, {"ed", sc.user_edited}});
    }
    j["harmony"] = {
        {"analyzed", s.harmony.analyzed},
        {"key", {{"tonic", s.harmony.key.tonic_pc}, {"mode", static_cast<int>(s.harmony.key.mode)},
                 {"conf", s.harmony.key.confidence}, {"tuning", s.harmony.key.tuning_cents},
                 {"ed", s.harmony.key.user_edited}}},
        {"chords", chords_j},
        {"sections", secs_j},
    };

    // Per-stem metadata (mixer, EQ, duck regions)
    nlohmann::json stems_j = nlohmann::json::array();
    for (int i = 0; i < kNumStems; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const auto& mx = s.track_mixer[idx];
        nlohmann::json ducks = nlohmann::json::array();
        for (const auto& d : s.stem_duck_regions[idx]) {
            ducks.push_back({{"t0", d.start_sec}, {"t1", d.end_sec}, {"db", d.gain_db}, {"fade", d.fade_ms}});
        }

        stems_j.push_back({
            {"stem", i},
            {"rms_db", s.stem_rms_db[idx]},
            {"mixer", {
                {"mute", mx.mute}, {"solo", mx.solo}, {"gain", mx.gain}, {"pan", mx.pan},
                {"eq", {{"en", mx.eq.enabled}, {"lo", mx.eq.low_db}, {"mid", mx.eq.mid_db}, {"hi", mx.eq.high_db}}},
            }},
            {"ducks", ducks},
        });
    }
    j["stems"] = stems_j;
    return j;
}

StemProject deserialize_project_json(const nlohmann::json& j) {
    StemProject proj;
    auto& s = proj.session;
    s.workflow_stage = static_cast<WorkflowStage>(std::clamp(j.value("workflow_stage", 0), 0, 2));
    s.source_path    = j.value("source_path", std::string{});
    s.gpu_device_name = j.value("gpu_device", std::string{});
    s.used_vulkan         = j.value("used_vulkan", true);
    s.dynamic_tempo       = j.value("dynamic_tempo", true);
    s.used_separator_kind = static_cast<SeparatorKind>(std::clamp(j.value("used_separator_kind", 0), 0, kNumSeparatorKinds - 1));
    s.extracted_stem_mask = static_cast<uint16_t>(j.value("extracted_stem_mask", 0) & kStemMaskAll12);
    s.sample_rate         = j.value("sample_rate", 44100);
    s.duration_sec   = j.value("duration_sec", 0.0);
    s.song_start_sec = j.value("song_start_sec", 0.0);
    s.song_end_sec   = j.value("song_end_sec", s.duration_sec);

    if (j.contains("initial_beat_grid")) s.initial_beat_grid = beat_grid_from_json(j["initial_beat_grid"]);
    if (j.contains("source_beat_grid"))  s.source_beat_grid  = beat_grid_from_json(j["source_beat_grid"]);
    if (j.contains("beat_grid"))         s.beat_grid         = beat_grid_from_json(j["beat_grid"]);

    if (j.contains("tempo_warp")) {
        s.tempo_warp.enabled    = j["tempo_warp"].value("enabled", false);
        s.tempo_warp.target_bpm = j["tempo_warp"].value("target_bpm", s.beat_grid.median_bpm);
    }
    if (j.contains("master")) {
        const auto& m = j["master"];
        s.master.speed                    = m.value("speed", 1.0f);
        s.master.transpose_semitones      = m.value("transpose_semitones", 0.0f);
        s.master.fine_cents               = m.value("fine_cents", 0.0f);
        s.master.preserve_formants        = m.value("preserve_formants", true);
        s.master.ab_original_mix          = m.value("ab_original_mix", false);
        s.master.count_in_bars            = m.value("count_in_bars", 0);
        s.master.loop_trainer_enabled     = m.value("loop_trainer_enabled", false);
        s.master.loop_trainer_start_speed = m.value("loop_trainer_start_speed", 0.70f);
        s.master.loop_trainer_step        = m.value("loop_trainer_step", 0.05f);
        s.master.loop_trainer_repeats     = m.value("loop_trainer_repeats", 2);
        s.master.master_gain              = m.value("master_gain", 0.90f);
        s.master.limiter_enabled          = m.value("limiter_enabled", true);
    }
    if (j.contains("ui")) {
        const auto& u = j["ui"];
        proj.ui.view_stage             = static_cast<WorkflowStage>(std::clamp(u.value("view_stage", static_cast<int>(s.workflow_stage)), 0, 2));
        proj.ui.selected_stem          = static_cast<StemKind>(std::clamp(u.value("selected_stem", 2), 0, kNumStems - 1));
        proj.ui.playhead_sec           = std::max(0.0, u.value("playhead_sec", 0.0));
        proj.ui.metronome_enabled        = u.value("metronome_enabled", false);
        proj.ui.metronome_volume         = std::clamp(u.value("metronome_volume", 1.20f), 0.0f, 2.5f);
        proj.ui.metronome_count_in_bars  = std::clamp(u.value("metronome_count_in_bars", s.master.count_in_bars), 0, 2);
        proj.ui.loop_enabled           = u.value("loop_enabled", false);
        proj.ui.loop_start_sec         = std::max(0.0, u.value("loop_start_sec", 0.0));
        proj.ui.loop_end_sec           = std::max(0.0, u.value("loop_end_sec", 4.0));
        proj.ui.follow_playhead        = u.value("follow_playhead", true);
        proj.ui.snap_grid_div          = std::clamp(u.value("snap_grid_div", 2), 0, 4);
        proj.ui.beat_view_px_per_sec   = std::clamp(u.value("beat_view_px_per_sec", 90.0f), 15.0f, 600.0f);
        proj.ui.beat_view_scroll_s     = std::max(0.0f, u.value("beat_view_scroll_s", 0.0f));
        proj.ui.timeline_px_per_sec    = std::clamp(u.value("timeline_px_per_sec", 90.0f), 18.0f, 600.0f);
        proj.ui.timeline_scroll_s      = std::max(0.0f, u.value("timeline_scroll_s", 0.0f));
        proj.ui.selected_pivot_index   = std::max(0, u.value("selected_pivot_index", 0));
        proj.ui.timeline_tool          = std::clamp(u.value("timeline_tool", 0), 0, 1);
        proj.ui.duck_paint_gain_db     = std::clamp(u.value("duck_paint_gain_db", -96.0f), -96.0f, 0.0f);
        proj.ui.duck_paint_fade_ms     = std::clamp(u.value("duck_paint_fade_ms", 35.0f), 2.0f, 500.0f);
        proj.ui.show_silent_stems      = u.value("show_silent_stems", false);
        proj.ui.snap_to_grid           = u.value("snap_to_grid", true);
        proj.ui.separator_model_mode   = std::clamp(u.value("separator_model_mode", 0), 0, kNumSeparatorKinds - 1);
        proj.ui.separation_speed_mode  = std::clamp(u.value("separation_speed_mode", 1), 0, 2);
        proj.ui.auto_prune_silent      = u.value("auto_prune_silent", true);
        proj.ui.stem_decode_mask       = static_cast<uint16_t>(u.value("stem_decode_mask", static_cast<int>(kStemMaskDefault10)));
        proj.ui.export_preset          = std::clamp(u.value("export_preset", static_cast<int>(ExportPreset::CustomMix)), 0, 7);
        proj.ui.export_format          = std::clamp(u.value("export_format", static_cast<int>(ExportFormat::Wav24)), 0, 6);
        proj.ui.export_include_silent  = u.value("export_include_silent", false);
        proj.ui.export_bake_fx         = u.value("export_bake_fx", true);
        proj.ui.save_embed_stems         = u.value("save_embed_stems", true);
        proj.ui.guitar_capo_fret         = std::clamp(u.value("guitar_capo_fret", 0), 0, 11);
        proj.ui.guitar_tuning            = std::clamp(u.value("guitar_tuning", 0), 0, 10);
        proj.ui.show_guitar_chords_track = u.value("show_guitar_chords_track", true);
    } else {
        proj.ui.view_stage = s.workflow_stage;
    }

    if (j.contains("harmony") && j["harmony"].is_object()) {
        const auto& h = j["harmony"];
        s.harmony.analyzed = h.value("analyzed", false);
        if (h.contains("key")) {
            const auto& k = h["key"];
            s.harmony.key.tonic_pc     = k.value("tonic", 0);
            s.harmony.key.mode         = static_cast<ScaleMode>(std::clamp(k.value("mode", 0), 0, kNumScaleModes - 1));
            s.harmony.key.confidence   = k.value("conf", 0.0f);
            s.harmony.key.tuning_cents = k.value("tuning", 0.0f);
            s.harmony.key.user_edited  = k.value("ed", false);
        }
        if (h.contains("chords") && h["chords"].is_array()) {
            for (const auto& c : h["chords"]) {
                s.harmony.chords.push_back({c.value("t0", 0.0), c.value("t1", 0.0), c.value("root", -1),
                                            c.value("qual", std::string{}), c.value("bass", -1),
                                            c.value("conf", 1.0f), c.value("ed", false)});
            }
        }
        if (h.contains("sections") && h["sections"].is_array()) {
            for (const auto& sc : h["sections"]) {
                s.harmony.sections.push_back({sc.value("t0", 0.0), sc.value("t1", 0.0),
                                              sc.value("lbl", std::string{"Section"}), sc.value("col", 0),
                                              sc.value("ed", false)});
            }
        }
    }

    if (j.contains("stems") && j["stems"].is_array()) {
        for (const auto& st : j["stems"]) {
            const int i = st.value("stem", -1);
            if (i < 0 || i >= kNumStems) continue;
            const size_t idx = static_cast<size_t>(i);
            s.stem_rms_db[idx] = st.value("rms_db", -120.0f);
            if (st.contains("mixer")) {
                const auto& m = st["mixer"];
                s.track_mixer[idx].mute = m.value("mute", false);
                s.track_mixer[idx].solo = m.value("solo", false);
                s.track_mixer[idx].gain = m.value("gain", 1.0f);
                s.track_mixer[idx].pan  = m.value("pan", 0.0f);
                if (m.contains("eq")) {
                    s.track_mixer[idx].eq.enabled = m["eq"].value("en", false);
                    s.track_mixer[idx].eq.low_db  = m["eq"].value("lo", 0.0f);
                    s.track_mixer[idx].eq.mid_db  = m["eq"].value("mid", 0.0f);
                    s.track_mixer[idx].eq.high_db = m["eq"].value("hi", 0.0f);
                }
            }
            if (st.contains("ducks") && st["ducks"].is_array()) {
                for (const auto& d : st["ducks"]) {
                    s.stem_duck_regions[idx].push_back({d.value("t0", 0.0), d.value("t1", 0.0),
                                                        d.value("db", -96.0f), d.value("fade", 35.0f)});
                }
            }
        }
    }
    return proj;
}

void write_stereo_chunk(std::ostream& os, const StereoBuffer& sb) {
    write_u32(os, static_cast<uint32_t>(sb.sample_rate));
    write_u64(os, static_cast<uint64_t>(sb.num_frames()));
    if (!sb.empty()) {
        os.write(reinterpret_cast<const char*>(sb.left.data()), static_cast<std::streamsize>(sb.left.size() * sizeof(float)));
        if (sb.right.size() == sb.left.size()) {
            os.write(reinterpret_cast<const char*>(sb.right.data()), static_cast<std::streamsize>(sb.right.size() * sizeof(float)));
        } else {
            os.write(reinterpret_cast<const char*>(sb.left.data()), static_cast<std::streamsize>(sb.left.size() * sizeof(float)));
        }
    }
}

StereoBuffer read_stereo_chunk(std::istream& is) {
    StereoBuffer sb;
    sb.sample_rate = static_cast<int>(read_u32(is));
    const uint64_t n = read_u64(is);
    if (n > 0) {
        sb.left.resize(static_cast<size_t>(n));
        sb.right.resize(static_cast<size_t>(n));
        if (!is.read(reinterpret_cast<char*>(sb.left.data()), static_cast<std::streamsize>(n * sizeof(float))) ||
            !is.read(reinterpret_cast<char*>(sb.right.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
            throw std::runtime_error("Truncated audio payload in .stem project");
        }
    }
    return sb;
}

void check_load_cancelled(const std::atomic<bool>* cancel_flag) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        throw std::runtime_error("Cancelled by user.");
    }
}

void report_load_progress(
    const ProjectLoadProgressCallback& cb,
    float                              p,
    const std::string&                 stage,
    const std::string&                 detail) {
    if (cb) cb(std::clamp(p, 0.0f, 1.0f), stage, detail);
}

void finalize_loaded_session(
    StemSession&                       sess,
    const ProjectLoadProgressCallback& progress_cb = {},
    const std::atomic<bool>*           cancel_flag = nullptr,
    float                              p_start     = 0.72f,
    float                              p_end       = 0.80f) {
    check_load_cancelled(cancel_flag);
    if (sess.source_audio.empty() && !sess.source_path.empty() && std::filesystem::is_regular_file(sess.source_path)) {
        report_load_progress(progress_cb, p_start, "Loading Source Audio",
                             "Decoding " + sess.source_path.filename().string() + "...");
        try {
            sess.source_audio = load_audio_file(sess.source_path, sess.sample_rate > 0 ? sess.sample_rate : 44100);
        } catch (...) {
        }
    }
    check_load_cancelled(cancel_flag);
    if (sess.source_audio.empty() && !sess.trimmed_source_audio.empty()) {
        sess.source_audio = sess.trimmed_source_audio;
    }
    if (sess.tempo_warp.enabled && sess.workflow_stage == WorkflowStage::Studio) {
        bool has_any_stem = false;
        for (const auto& st : sess.stems_audio) {
            if (!st.empty()) { has_any_stem = true; break; }
        }
        if (has_any_stem) {
            report_load_progress(progress_cb, 0.5f * (p_start + p_end), "Applying Tempo Warp",
                                 "Rebuilding phase-locked tempo warp...");
            sess.rebuild_tempo_warp();
        }
    }
    check_load_cancelled(cancel_flag);
    report_load_progress(progress_cb, p_end, "Finalizing Session", "Preparing playback buffers...");
}

void write_stereo_file_atomic(const std::filesystem::path& target, const StereoBuffer& sb) {
    if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path());
    auto tmp = target;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open cache file for writing: " + tmp.string());
        write_stereo_chunk(ofs, sb);
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed while writing cache file: " + tmp.string());
    }
    std::filesystem::rename(tmp, target);
}

void remove_if_exists_quiet(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

std::string stem_cache_filename(int idx) {
    std::ostringstream oss;
    oss << "stem_" << std::setw(2) << std::setfill('0') << idx << ".bin";
    return oss.str();
}

} // namespace

void save_project(const std::filesystem::path& path, const StemProject& project, bool embed_stems) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());

    const bool write_binary = embed_stems && (path.extension() != ".json");
    if (write_binary) {
        const std::string json_bytes = serialize_project_json(project, true, "").dump();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open .stem project for writing: " + path.string());
        ofs.write(kBundleMagic, 8);
        write_u32(ofs, kFormatVersion);
        write_u64(ofs, static_cast<uint64_t>(json_bytes.size()));
        ofs.write(json_bytes.data(), static_cast<std::streamsize>(json_bytes.size()));

        // Pack trimmed source mix + all 12 separated stems
        write_stereo_chunk(ofs, project.session.trimmed_source_audio);
        write_u32(ofs, static_cast<uint32_t>(kNumStems));
        for (int i = 0; i < kNumStems; ++i) {
            write_stereo_chunk(ofs, project.session.stems_audio[static_cast<size_t>(i)]);
        }
        return;
    }

    const std::string stems_rel = path.stem().string() + ".stems";
    const auto stems_dir        = path.parent_path() / stems_rel;
    std::filesystem::create_directories(stems_dir);
    if (!project.session.trimmed_source_audio.empty()) {
        save_wav_file(stems_dir / "source_mix.wav", project.session.trimmed_source_audio);
    }
    for (int i = 0; i < kNumStems; ++i) {
        const auto& sb = project.session.stems_audio[static_cast<size_t>(i)];
        if (!sb.empty()) {
            std::ostringstream fn;
            fn << std::setw(2) << std::setfill('0') << i << "_" << kStemRouting[static_cast<size_t>(i)].slug << ".wav";
            save_wav_file(stems_dir / fn.str(), sb);
        }
    }

    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Failed to open project JSON: " + path.string());
    ofs << serialize_project_json(project, false, stems_rel).dump(2) << "\n";
}

StemProject load_project(
    const std::filesystem::path&       path,
    const ProjectLoadProgressCallback& progress_cb,
    const std::atomic<bool>*           cancel_flag) {
    check_load_cancelled(cancel_flag);
    report_load_progress(progress_cb, 0.04f, "Opening Project", "Reading " + path.filename().string() + "...");
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open Stem project: " + path.string());

    char magic[8]{};
    ifs.read(magic, 8);
    if (ifs.gcount() == 8 && std::memcmp(magic, kBundleMagic, 8) == 0) {
        const uint32_t ver = read_u32(ifs);
        if (ver != 2 && ver != 3) {
            throw std::runtime_error("Unsupported .stem project version: " + std::to_string(ver));
        }
        const uint64_t jlen = read_u64(ifs);
        std::string jstr(static_cast<size_t>(jlen), '\0');
        if (!ifs.read(jstr.data(), static_cast<std::streamsize>(jlen))) {
            throw std::runtime_error("Truncated JSON header in .stem project");
        }
        check_load_cancelled(cancel_flag);
        StemProject proj = deserialize_project_json(nlohmann::json::parse(jstr));
        report_load_progress(progress_cb, 0.14f, "Loading Project Audio", "Reading source mix...");
        proj.session.trimmed_source_audio = read_stereo_chunk(ifs);
        const uint32_t n_stems = read_u32(ifs);
        const uint32_t count   = std::min<uint32_t>(n_stems, static_cast<uint32_t>(kNumStems));
        for (uint32_t i = 0; i < count; ++i) {
            check_load_cancelled(cancel_flag);
            const float frac = static_cast<float>(i) / static_cast<float>(std::max<uint32_t>(1, count));
            report_load_progress(progress_cb, 0.20f + 0.50f * frac, "Loading Project Stems",
                                 std::string("Reading ") + kStemRouting[i].display_name + "...");
            proj.session.stems_audio[i] = read_stereo_chunk(ifs);
            if (!proj.session.stems_audio[i].empty()) {
                proj.session.stem_rms_db[i] = compute_rms_db(proj.session.stems_audio[i]);
            }
        }
        // Any legacy v3 trailing pitch frame chunks are safely ignored.
        finalize_loaded_session(proj.session, progress_cb, cancel_flag, 0.72f, 0.80f);
        return proj;
    }

    // JSON workspace session
    ifs.clear();
    ifs.seekg(0);
    const auto j = nlohmann::json::parse(ifs);
    StemProject proj = deserialize_project_json(j);
    const std::string stems_rel = j.value("stems_dir", std::string{});
    if (!stems_rel.empty()) {
        const auto stems_dir = path.parent_path() / stems_rel;
        check_load_cancelled(cancel_flag);
        if (std::filesystem::is_regular_file(stems_dir / "source_mix.wav")) {
            report_load_progress(progress_cb, 0.15f, "Loading Project Audio", "Loading source_mix.wav...");
            proj.session.trimmed_source_audio = load_audio_file(stems_dir / "source_mix.wav", proj.session.sample_rate);
        }
        std::vector<int> present;
        for (int i = 0; i < kNumStems; ++i) {
            std::ostringstream fn;
            fn << std::setw(2) << std::setfill('0') << i << "_" << kStemRouting[static_cast<size_t>(i)].slug << ".wav";
            if (std::filesystem::is_regular_file(stems_dir / fn.str())) present.push_back(i);
        }
        for (size_t k = 0; k < present.size(); ++k) {
            check_load_cancelled(cancel_flag);
            const int i = present[k];
            const float frac = static_cast<float>(k) / static_cast<float>(std::max<size_t>(1, present.size()));
            report_load_progress(progress_cb, 0.22f + 0.48f * frac, "Loading Project Stems",
                                 std::string("Loading ") + kStemRouting[static_cast<size_t>(i)].display_name + "...");
            std::ostringstream fn;
            fn << std::setw(2) << std::setfill('0') << i << "_" << kStemRouting[static_cast<size_t>(i)].slug << ".wav";
            proj.session.stems_audio[static_cast<size_t>(i)] = load_audio_file(stems_dir / fn.str(), proj.session.sample_rate);
            proj.session.stem_rms_db[static_cast<size_t>(i)] = compute_rms_db(proj.session.stems_audio[static_cast<size_t>(i)]);
        }
    }
    finalize_loaded_session(proj.session, progress_cb, cancel_flag, 0.72f, 0.80f);
    return proj;
}

std::filesystem::path default_app_state_dir() {
    if (const char* override_dir = std::getenv("STEM_STATE_DIR")) {
        if (override_dir[0] != '\0') return std::filesystem::path(override_dir);
    }
#ifdef _WIN32
    if (const char* appdata = std::getenv("APPDATA")) {
        return std::filesystem::path(appdata) / "stem";
    }
#else
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME")) {
        if (xdg[0] != '\0') return std::filesystem::path(xdg) / "stem";
    }
    if (const char* home = std::getenv("HOME")) {
        if (home[0] != '\0') return std::filesystem::path(home) / ".config" / "stem";
    }
#endif
    return {};
}

void save_audio_cache(
    const std::filesystem::path& state_dir,
    const std::string&           audio_cache_id,
    const StemSession&           session) {
    if (state_dir.empty() || audio_cache_id.empty()) return;
    const auto cache_dir = state_dir / "audio_cache";
    std::filesystem::create_directories(cache_dir);

    // Only cache raw full source_audio if original source_path isn't a readable file on disk
    const bool need_source_blob =
        !session.source_audio.empty() &&
        (session.source_path.empty() || !std::filesystem::is_regular_file(session.source_path));
    if (need_source_blob) {
        write_stereo_file_atomic(cache_dir / "source.bin", session.source_audio);
    } else {
        remove_if_exists_quiet(cache_dir / "source.bin");
    }

    if (!session.trimmed_source_audio.empty()) {
        write_stereo_file_atomic(cache_dir / "trimmed_source.bin", session.trimmed_source_audio);
    } else {
        remove_if_exists_quiet(cache_dir / "trimmed_source.bin");
    }

    for (int i = 0; i < kNumStems; ++i) {
        const auto stem_path = cache_dir / stem_cache_filename(i);
        if (!session.stems_audio[static_cast<size_t>(i)].empty()) {
            write_stereo_file_atomic(stem_path, session.stems_audio[static_cast<size_t>(i)]);
        } else {
            remove_if_exists_quiet(stem_path);
        }
    }

    // Write cache manifest LAST atomically so partially-written caches are never mistaken as valid
    const nlohmann::json meta = {
        {"format", "stem_audio_cache"},
        {"version", 1},
        {"audio_cache_id", audio_cache_id},
    };
    const auto meta_path = cache_dir / "cache_meta.json";
    auto meta_tmp = meta_path;
    meta_tmp += ".tmp";
    {
        std::ofstream ofs(meta_tmp, std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open cache_meta.json.tmp");
        ofs << meta.dump() << "\n";
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed to write cache_meta.json.tmp");
    }
    std::filesystem::rename(meta_tmp, meta_path);
}

std::string serialize_last_state_json_string(
    const StemProject&           project,
    bool                         has_session,
    const std::filesystem::path& current_project_path,
    const std::string&           audio_cache_id,
    const AppWindowState&        window) {
    nlohmann::json root;
    root["format"]               = "stem_last_state";
    root["version"]              = 1;
    root["has_session"]          = has_session;
    root["current_project_path"] = absolutize_path_string(current_project_path);
    root["audio_cache_id"]       = audio_cache_id;
    root["window"] = {
        {"x", window.x},
        {"y", window.y},
        {"width", window.width},
        {"height", window.height},
        {"has_pos", window.has_pos},
        {"maximized", window.maximized},
    };
    root["project"] = serialize_project_json(project, false, "");
    return root.dump();
}

std::string serialize_last_state_json_string(const LastSessionState& state) {
    return serialize_last_state_json_string(
        state.project, state.has_session, state.current_project_path, state.audio_cache_id, state.window);
}

void write_last_state_json_atomic(const std::filesystem::path& state_dir, const std::string& json_payload) {
    if (state_dir.empty()) return;
    std::filesystem::create_directories(state_dir);
    const auto target = state_dir / "last_state.json";
    auto tmp = target;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open last_state.json.tmp");
        ofs.write(json_payload.data(), static_cast<std::streamsize>(json_payload.size()));
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed writing last_state.json.tmp");
    }
    std::filesystem::rename(tmp, target);
}

std::optional<AppWindowState> load_last_window_state(const std::filesystem::path& state_dir) {
    if (state_dir.empty()) return std::nullopt;
    const auto path = state_dir / "last_state.json";
    if (!std::filesystem::is_regular_file(path)) return std::nullopt;
    try {
        std::ifstream ifs(path);
        if (!ifs) return std::nullopt;
        const auto root = nlohmann::json::parse(ifs);
        if (!root.contains("window") || !root["window"].is_object()) return std::nullopt;
        const auto& w = root["window"];
        AppWindowState out;
        out.x         = w.value("x", 0);
        out.y         = w.value("y", 0);
        out.width     = std::clamp(w.value("width", 1540), 960, 7680);
        out.height    = std::clamp(w.value("height", 920), 600, 4320);
        out.has_pos   = w.value("has_pos", false);
        out.maximized = w.value("maximized", false);
        return out;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<LastSessionState> load_last_state(
    const std::filesystem::path&       state_dir,
    bool                               load_audio_session,
    std::string*                       out_warning,
    const ProjectLoadProgressCallback& progress_cb,
    const std::atomic<bool>*           cancel_flag) {
    if (state_dir.empty()) return std::nullopt;
    const auto path = state_dir / "last_state.json";
    if (!std::filesystem::is_regular_file(path)) return std::nullopt;

    try {
        check_load_cancelled(cancel_flag);
        report_load_progress(progress_cb, 0.04f, "Restoring Previous Session", "Reading saved session metadata...");
        std::ifstream ifs(path);
        if (!ifs) return std::nullopt;
        const auto root = nlohmann::json::parse(ifs);
        if (root.value("format", std::string{}) != "stem_last_state") return std::nullopt;

        LastSessionState out;
        out.has_session          = root.value("has_session", false);
        out.current_project_path = root.value("current_project_path", std::string{});
        out.audio_cache_id       = root.value("audio_cache_id", std::string{});
        if (root.contains("window") && root["window"].is_object()) {
            const auto& w    = root["window"];
            out.window.x         = w.value("x", 0);
            out.window.y         = w.value("y", 0);
            out.window.width     = std::clamp(w.value("width", 1540), 960, 7680);
            out.window.height    = std::clamp(w.value("height", 920), 600, 4320);
            out.window.has_pos   = w.value("has_pos", false);
            out.window.maximized = w.value("maximized", false);
        }
        if (root.contains("project") && root["project"].is_object()) {
            out.project = deserialize_project_json(root["project"]);
        }

        if (!load_audio_session || !out.has_session) {
            return out;
        }

        auto& sess = out.project.session;
        const auto cache_dir = state_dir / "audio_cache";
        bool cache_matches   = false;
        if (!out.audio_cache_id.empty() && std::filesystem::is_regular_file(cache_dir / "cache_meta.json")) {
            try {
                std::ifstream mfs(cache_dir / "cache_meta.json");
                const auto meta = nlohmann::json::parse(mfs);
                cache_matches   = (meta.value("audio_cache_id", std::string{}) == out.audio_cache_id);
            } catch (...) {
                cache_matches = false;
            }
        }

        if (cache_matches) {
            const auto src_bin  = cache_dir / "source.bin";
            const auto trim_bin = cache_dir / "trimmed_source.bin";
            const bool has_src  = std::filesystem::is_regular_file(src_bin);
            const bool has_trim = std::filesystem::is_regular_file(trim_bin);
            std::vector<int> cached_stems;
            for (int i = 0; i < kNumStems; ++i) {
                if (std::filesystem::is_regular_file(cache_dir / stem_cache_filename(i))) {
                    cached_stems.push_back(i);
                }
            }
            const int total_items = (has_src ? 1 : 0) + (has_trim ? 1 : 0) + static_cast<int>(cached_stems.size());
            int done_items        = 0;
            auto step_p = [&]() -> float {
                return 0.08f + 0.62f * (static_cast<float>(done_items) / static_cast<float>(std::max(1, total_items)));
            };

            if (has_src) {
                check_load_cancelled(cancel_flag);
                report_load_progress(progress_cb, step_p(), "Restoring Previous Session", "Loading cached source audio...");
                std::ifstream bfs(src_bin, std::ios::binary);
                sess.source_audio = read_stereo_chunk(bfs);
                ++done_items;
            }
            if (has_trim) {
                check_load_cancelled(cancel_flag);
                report_load_progress(progress_cb, step_p(), "Restoring Previous Session", "Loading cached mix audio...");
                std::ifstream bfs(trim_bin, std::ios::binary);
                sess.trimmed_source_audio = read_stereo_chunk(bfs);
                ++done_items;
            }
            for (size_t k = 0; k < cached_stems.size(); ++k) {
                check_load_cancelled(cancel_flag);
                const int i = cached_stems[k];
                report_load_progress(progress_cb, step_p(), "Restoring Stems",
                                     std::string("Loading ") + kStemRouting[static_cast<size_t>(i)].display_name +
                                         " (" + std::to_string(k + 1) + "/" + std::to_string(cached_stems.size()) + ")...");
                const auto st_bin = cache_dir / stem_cache_filename(i);
                std::ifstream bfs(st_bin, std::ios::binary);
                sess.stems_audio[static_cast<size_t>(i)] = read_stereo_chunk(bfs);
                if (!sess.stems_audio[static_cast<size_t>(i)].empty()) {
                    sess.stem_rms_db[static_cast<size_t>(i)] = compute_rms_db(sess.stems_audio[static_cast<size_t>(i)]);
                }
                ++done_items;
            }
        } else if (sess.workflow_stage == WorkflowStage::Studio &&
                   !out.current_project_path.empty() &&
                   std::filesystem::is_regular_file(out.current_project_path)) {
            // Fallback: if audio cache was pruned externally, recover audio payloads from saved .stem project
            try {
                StemProject disk_proj = load_project(out.current_project_path, progress_cb, cancel_flag);
                sess.trimmed_source_audio = std::move(disk_proj.session.trimmed_source_audio);
                sess.stems_audio          = std::move(disk_proj.session.stems_audio);
                sess.source_audio         = std::move(disk_proj.session.source_audio);
            } catch (const std::exception& e) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw;
                (void)e;
            }
        }

        finalize_loaded_session(sess, progress_cb, cancel_flag, 0.72f, 0.80f);

        bool has_any_stem = false;
        for (const auto& sb : sess.stems_audio) {
            if (!sb.empty()) { has_any_stem = true; break; }
        }

        if (sess.workflow_stage == WorkflowStage::Studio && !has_any_stem) {
            if (!sess.source_audio.empty()) {
                sess.workflow_stage     = WorkflowStage::BeatSetup;
                out.project.ui.view_stage = WorkflowStage::BeatSetup;
                if (out_warning) *out_warning = "Stem audio cache missing; restored Beat & Warp setup.";
            } else {
                out.has_session = false;
                if (out_warning) {
                    *out_warning = "Previous audio files were moved or deleted (" +
                                   sess.source_path.filename().string() + ").";
                }
            }
        } else if (sess.workflow_stage == WorkflowStage::BeatSetup && sess.source_audio.empty()) {
            out.has_session = false;
            if (out_warning) {
                *out_warning = "Previous audio file not found: " + sess.source_path.filename().string();
            }
        }
        return out;
    } catch (...) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw;
        return std::nullopt;
    }
}

namespace {

int64_t current_unix_epoch_seconds() {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

std::string backup_stem_wav_filename(int idx) {
    std::ostringstream fn;
    fn << std::setw(2) << std::setfill('0') << idx << "_" << kStemRouting[static_cast<size_t>(idx)].slug << ".wav";
    return fn.str();
}

void write_wav_file_atomic(const std::filesystem::path& target, const StereoBuffer& buf, ExportFormat fmt = ExportFormat::Wav24) {
    if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path());
    auto tmp = target;
    tmp += ".tmp.wav";
    save_audio_file(tmp, buf, fmt);
    std::filesystem::rename(tmp, target);
}

void write_json_file_atomic(const std::filesystem::path& target, const std::string& payload) {
    if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path());
    auto tmp = target;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open temp JSON file: " + tmp.string());
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed writing temp JSON file: " + tmp.string());
    }
    std::filesystem::rename(tmp, target);
}

bool path_is_inside_dir(const std::filesystem::path& p, const std::filesystem::path& dir) {
    if (p.empty() || dir.empty()) return false;
    std::error_code ec1, ec2;
    auto cp = std::filesystem::weakly_canonical(p, ec1);
    auto cd = std::filesystem::weakly_canonical(dir, ec2);
    if (ec1 || ec2) {
        cp = std::filesystem::absolute(p, ec1);
        cd = std::filesystem::absolute(dir, ec2);
    }
    auto it_d = cd.begin();
    auto it_p = cp.begin();
    for (; it_d != cd.end(); ++it_d, ++it_p) {
        if (it_p == cp.end() || *it_p != *it_d) return false;
    }
    return true;
}

int count_active_stems_in_session(const StemSession& s) {
    int count = 0;
    for (int i = 0; i < kNumStems; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const bool extracted = (s.extracted_stem_mask & (1u << i)) != 0;
        if ((!s.stems_audio[idx].empty() && s.stem_rms_db[idx] > -58.0f) ||
            (extracted && s.stem_rms_db[idx] > -58.0f)) {
            ++count;
        }
    }
    if (count == 0 && s.workflow_stage >= WorkflowStage::Studio) {
        for (int i = 0; i < kNumStems; ++i) {
            if (!s.stems_audio[static_cast<size_t>(i)].empty() || (s.extracted_stem_mask & (1u << i)) != 0) {
                ++count;
            }
        }
    }
    return count;
}

struct ExistingBackupMeta {
    std::string song_name;
    std::string original_source_path;
    std::string source_backup_file;
    int         stem_count = 0;
};

ExistingBackupMeta read_existing_backup_meta(const std::filesystem::path& song_dir) {
    ExistingBackupMeta out;
    const auto meta_path = song_dir / "session.json";
    if (!std::filesystem::is_regular_file(meta_path)) return out;
    try {
        std::ifstream ifs(meta_path);
        if (!ifs) return out;
        const auto j = nlohmann::json::parse(ifs);
        if (j.contains("backup") && j["backup"].is_object()) {
            const auto& b = j["backup"];
            out.song_name            = b.value("song_name", std::string{});
            out.original_source_path = b.value("original_source_path", std::string{});
            out.source_backup_file   = b.value("source_backup_file", std::string{});
            out.stem_count           = b.value("stem_count", 0);
        }
        if (out.original_source_path.empty()) {
            out.original_source_path = j.value("source_path", std::string{});
        }
    } catch (...) {
    }
    return out;
}

std::filesystem::path find_backup_source_audio(
    const std::filesystem::path& song_dir,
    const std::string&           hint_filename) {
    if (!hint_filename.empty()) {
        const auto p = song_dir / hint_filename;
        if (std::filesystem::is_regular_file(p)) return p;
    }
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(song_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".ogg" ||
            ext == ".m4a" || ext == ".opus" || ext == ".aac") {
            return entry.path();
        }
    }
    return {};
}

} // namespace

std::filesystem::path default_song_backup_dir() {
    if (const char* override_dir = std::getenv("STEM_BACKUP_DIR")) {
        if (override_dir[0] != '\0') return std::filesystem::path(override_dir);
    }
#ifdef _WIN32
    if (const char* userprof = std::getenv("USERPROFILE")) {
        if (userprof[0] != '\0') return std::filesystem::path(userprof) / ".stem";
    }
#endif
    if (const char* home = std::getenv("HOME")) {
        if (home[0] != '\0') return std::filesystem::path(home) / ".stem";
    }
    return {};
}

std::string sanitize_song_backup_name(const std::string& raw_name) {
    std::string cleaned;
    cleaned.reserve(std::min<size_t>(raw_name.size(), 100));
    bool prev_space = false;
    for (unsigned char ch : raw_name) {
        if (ch < 0x20 || ch == 0x7f) continue;
        if (ch == '/' || ch == '\\' || ch == ':' || ch == '*' || ch == '?' ||
            ch == '"' || ch == '<' || ch == '>' || ch == '|') {
            if (!cleaned.empty() && cleaned.back() != '_') cleaned.push_back('_');
            prev_space = false;
            continue;
        }
        if (std::isspace(ch)) {
            if (!cleaned.empty() && !prev_space) {
                cleaned.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        cleaned.push_back(static_cast<char>(ch));
        prev_space = false;
        if (cleaned.size() >= 100) break;
    }
    while (!cleaned.empty() && (cleaned.front() == ' ' || cleaned.front() == '.')) {
        cleaned.erase(cleaned.begin());
    }
    while (!cleaned.empty() && (cleaned.back() == ' ' || cleaned.back() == '.')) {
        cleaned.pop_back();
    }
    if (cleaned.empty() || cleaned == "." || cleaned == "..") {
        return "untitled_song";
    }
    return cleaned;
}

std::filesystem::path resolve_song_backup_dir(
    const std::filesystem::path& backup_root,
    const std::filesystem::path& source_path) {
    if (backup_root.empty()) return {};

    // If source_path already lives inside a backed-up song folder in backup_root, reuse that folder directly!
    if (!source_path.empty() && path_is_inside_dir(source_path, backup_root)) {
        std::error_code ec1, ec2;
        auto rel = std::filesystem::relative(
            std::filesystem::weakly_canonical(source_path, ec1),
            std::filesystem::weakly_canonical(backup_root, ec2), ec1);
        if (!ec1 && !rel.empty()) {
            const auto first_comp = *rel.begin();
            if (!first_comp.empty() && first_comp != "." && first_comp != "..") {
                return backup_root / first_comp;
            }
        }
    }

    const std::string raw_stem  = source_path.empty() ? std::string("untitled_song") : source_path.stem().string();
    const std::string base_name = sanitize_song_backup_name(raw_stem);
    const std::string abs_src   = absolutize_path_string(source_path);

    for (int suffix = 1; suffix <= 999; ++suffix) {
        const std::string folder = (suffix == 1) ? base_name : (base_name + "_" + std::to_string(suffix));
        const auto cand          = backup_root / folder;
        const auto meta_path     = cand / "session.json";
        if (!std::filesystem::exists(cand) || !std::filesystem::is_regular_file(meta_path)) {
            return cand;
        }
        const auto existing = read_existing_backup_meta(cand);
        if (abs_src.empty() || existing.original_source_path.empty() || existing.original_source_path == abs_src) {
            return cand;
        }
    }
    return backup_root / (base_name + "_" + std::to_string(current_unix_epoch_seconds()));
}

void save_song_backup(
    const std::filesystem::path&  song_dir,
    const StemProject&            project,
    const SongBackupWriteOptions& opts) {
    if (song_dir.empty()) return;
    std::filesystem::create_directories(song_dir);

    const auto& sess   = project.session;
    const auto prev    = read_existing_backup_meta(song_dir);
    std::string song_name = prev.song_name;
    if (song_name.empty()) {
        song_name = !sess.source_path.empty() ? sess.source_path.stem().string() : song_dir.filename().string();
        if (song_name.empty()) song_name = "Untitled";
    }

    std::string orig_src = prev.original_source_path;
    if (!sess.source_path.empty() && !path_is_inside_dir(sess.source_path, song_dir)) {
        orig_src = absolutize_path_string(sess.source_path);
    } else if (orig_src.empty() && !sess.source_path.empty()) {
        orig_src = absolutize_path_string(sess.source_path);
    }

    // 1. Copy original source audio into ~/.stem/<song_name>/ (preserving real filename & format!)
    std::string source_backup_file = prev.source_backup_file;
    if (opts.write_source_copy) {
        const bool have_existing_copy =
            !source_backup_file.empty() && std::filesystem::is_regular_file(song_dir / source_backup_file);
        if (!sess.source_path.empty() && std::filesystem::is_regular_file(sess.source_path)) {
            if (path_is_inside_dir(sess.source_path, song_dir)) {
                source_backup_file = sess.source_path.filename().string();
            } else {
                std::string ext = sess.source_path.extension().string();
                if (ext.empty() || ext.size() > 8) ext = ".wav";
                const std::string target_name = sanitize_song_backup_name(sess.source_path.stem().string()) + ext;
                const auto target_path        = song_dir / target_name;
                std::error_code ec1, ec2;
                const bool same_size = std::filesystem::is_regular_file(target_path, ec1) &&
                                       std::filesystem::file_size(target_path, ec1) ==
                                           std::filesystem::file_size(sess.source_path, ec2) &&
                                       !ec1 && !ec2;
                if (!same_size || prev.original_source_path != orig_src) {
                    auto tmp_copy = target_path;
                    tmp_copy += ".tmp";
                    std::filesystem::copy_file(sess.source_path, tmp_copy,
                                               std::filesystem::copy_options::overwrite_existing);
                    std::filesystem::rename(tmp_copy, target_path);
                }
                source_backup_file = target_name;
            }
        } else if (!have_existing_copy) {
            const auto& fallback_buf = !sess.source_audio.empty() ? sess.source_audio : sess.trimmed_source_audio;
            if (!fallback_buf.empty()) {
                const std::string target_name = sanitize_song_backup_name(song_name) + ".wav";
                write_wav_file_atomic(song_dir / target_name, fallback_buf, ExportFormat::Wav24);
                source_backup_file = target_name;
            }
        }
    }

    // 2. Write trimmed mix + separated stems under ~/.stem/<song_name>/stems/
    const auto stems_dir = song_dir / "stems";
    if (opts.write_stems) {
        std::filesystem::create_directories(stems_dir);
        if (opts.single_stem_only >= 0 && opts.single_stem_only < kNumStems) {
            const size_t si = static_cast<size_t>(opts.single_stem_only);
            if (!sess.stems_audio[si].empty()) {
                write_wav_file_atomic(stems_dir / backup_stem_wav_filename(opts.single_stem_only),
                                      sess.stems_audio[si], ExportFormat::Wav24);
            }
        } else {
            if (!sess.trimmed_source_audio.empty()) {
                write_wav_file_atomic(stems_dir / "source_mix.wav", sess.trimmed_source_audio, ExportFormat::Wav24);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(4)
#endif
            for (int i = 0; i < kNumStems; ++i) {
                const auto stem_path = stems_dir / backup_stem_wav_filename(i);
                const auto& sb       = sess.stems_audio[static_cast<size_t>(i)];
                if (!sb.empty()) {
                    write_wav_file_atomic(stem_path, sb, ExportFormat::Wav24);
                } else if (sess.workflow_stage >= WorkflowStage::Studio) {
                    remove_if_exists_quiet(stem_path);
                }
            }
        }
    }

    // 3. Write readable Markdown chord chart when harmony is analyzed
    if (opts.write_chord_chart && sess.harmony.analyzed && !sess.harmony.chords.empty()) {
        try {
            const auto tmp_md = song_dir / "chords.md.tmp";
            const int tr      = static_cast<int>(std::lround(sess.master.transpose_semitones));
            const auto tuning = static_cast<GuitarTuning>(std::clamp(project.ui.guitar_tuning, 0, kNumGuitarTunings - 1));
            export_chord_chart(tmp_md, sess.harmony, sess.active_beat_grid(), song_name, tr, false,
                               std::clamp(project.ui.guitar_capo_fret, 0, 11), tuning);
            std::filesystem::rename(tmp_md, song_dir / "chords.md");
        } catch (...) {
        }
    }

    // 4. Write full session.json atomically LAST so incomplete backups are never listed as corrupt
    const bool has_stems_dir = std::filesystem::is_directory(stems_dir);
    nlohmann::json j = serialize_project_json(project, false, has_stems_dir ? "stems" : "");
    const int stem_cnt = count_active_stems_in_session(sess);
    const std::string key_lbl =
        sess.harmony.analyzed ? sess.harmony.key.label(static_cast<int>(std::lround(sess.master.transpose_semitones))) : std::string{};
    j["backup"] = {
        {"format", "stem_song_backup"},
        {"version", 1},
        {"song_name", song_name},
        {"original_source_path", orig_src},
        {"source_backup_file", source_backup_file},
        {"stem_count", stem_cnt > 0 ? stem_cnt : prev.stem_count},
        {"key_label", key_lbl},
        {"updated_at_epoch", current_unix_epoch_seconds()},
    };
    write_json_file_atomic(song_dir / "session.json", j.dump(2) + "\n");
}

void save_song_backup_metadata(const std::filesystem::path& song_dir, const StemProject& project) {
    SongBackupWriteOptions opts;
    opts.write_source_copy = false;
    opts.write_stems       = false;
    opts.write_chord_chart = true;
    save_song_backup(song_dir, project, opts);
}

std::vector<SongBackupSummary> list_recent_song_backups(const std::filesystem::path& backup_root) {
    std::vector<SongBackupSummary> out;
    if (backup_root.empty() || !std::filesystem::is_directory(backup_root)) return out;

    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(backup_root, ec)) {
        if (!entry.is_directory()) continue;
        const auto dir       = entry.path();
        const auto meta_path = dir / "session.json";
        if (!std::filesystem::is_regular_file(meta_path)) continue;

        try {
            std::ifstream ifs(meta_path);
            if (!ifs) continue;
            const auto j = nlohmann::json::parse(ifs);
            if (j.value("format", std::string{}) != "stem_project") continue;

            SongBackupSummary sum;
            sum.dir_path     = dir;
            sum.folder_name  = dir.filename().string();
            sum.stage        = static_cast<WorkflowStage>(std::clamp(j.value("workflow_stage", 1), 0, 2));
            sum.duration_sec = j.value("duration_sec", 0.0);

            // Read BPM & meter from active beat grid (fallback source_beat_grid)
            const auto& bg_j = (j.contains("beat_grid") && j["beat_grid"].is_object() &&
                                j["beat_grid"].value("median_bpm", 0.0) > 1.0)
                                   ? j["beat_grid"]
                                   : (j.contains("source_beat_grid") && j["source_beat_grid"].is_object()
                                          ? j["source_beat_grid"]
                                          : nlohmann::json::object());
            sum.bpm           = bg_j.value("median_bpm", 0.0);
            sum.beats_per_bar = bg_j.value("beats_per_bar", 4);
            sum.beat_unit     = bg_j.value("beat_unit", 4);

            if (j.contains("backup") && j["backup"].is_object()) {
                const auto& b = j["backup"];
                sum.song_name            = b.value("song_name", std::string{});
                sum.original_source_path = b.value("original_source_path", std::string{});
                sum.stem_count           = b.value("stem_count", 0);
                sum.key_label            = b.value("key_label", std::string{});
                sum.updated_at_epoch     = b.value("updated_at_epoch", int64_t(0));
            }
            if (sum.song_name.empty()) {
                const std::filesystem::path sp(j.value("source_path", std::string{}));
                sum.song_name = !sp.empty() ? sp.stem().string() : sum.folder_name;
            }
            if (sum.original_source_path.empty()) {
                sum.original_source_path = j.value("source_path", std::string{});
            }
            if (sum.updated_at_epoch <= 0) {
                std::error_code tec;
                const auto ftime = std::filesystem::last_write_time(meta_path, tec);
                if (!tec) {
                    const auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                        ftime - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
                    sum.updated_at_epoch = static_cast<int64_t>(
                        std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count());
                }
            }
            out.push_back(std::move(sum));
        } catch (...) {
        }
    }

    std::sort(out.begin(), out.end(), [](const SongBackupSummary& a, const SongBackupSummary& b) {
        if (a.updated_at_epoch != b.updated_at_epoch) return a.updated_at_epoch > b.updated_at_epoch;
        return a.song_name < b.song_name;
    });
    return out;
}

StemProject load_song_backup(
    const std::filesystem::path&       song_dir,
    const ProjectLoadProgressCallback& progress_cb,
    const std::atomic<bool>*           cancel_flag) {
    check_load_cancelled(cancel_flag);
    report_load_progress(progress_cb, 0.04f, "Opening Recent Backup", "Reading session.json...");
    const auto meta_path = song_dir / "session.json";
    if (!std::filesystem::is_regular_file(meta_path)) {
        throw std::runtime_error("Song backup missing session.json: " + song_dir.string());
    }

    std::ifstream ifs(meta_path);
    if (!ifs) throw std::runtime_error("Failed to open song backup: " + meta_path.string());
    const auto j = nlohmann::json::parse(ifs);

    StemProject proj = deserialize_project_json(j);
    auto& sess       = proj.session;
    const int sr     = sess.sample_rate > 0 ? sess.sample_rate : 44100;

    std::string source_hint;
    if (j.contains("backup") && j["backup"].is_object()) {
        source_hint = j["backup"].value("source_backup_file", std::string{});
    }

    // Load source audio from the backed-up copy first (works even if original file was moved/deleted!)
    check_load_cancelled(cancel_flag);
    const auto backup_src = find_backup_source_audio(song_dir, source_hint);
    if (!backup_src.empty() && std::filesystem::is_regular_file(backup_src)) {
        report_load_progress(progress_cb, 0.12f, "Loading Source Audio",
                             "Decoding " + backup_src.filename().string() + "...");
        sess.source_audio = load_audio_file(backup_src, sr);
        if (sess.source_path.empty() || !std::filesystem::is_regular_file(sess.source_path)) {
            sess.source_path = backup_src;
        }
    }

    // Load trimmed mix + separated stems from stems/
    check_load_cancelled(cancel_flag);
    const std::string stems_rel = j.value("stems_dir", std::string{"stems"});
    const auto stems_dir        = stems_rel.empty() ? (song_dir / "stems") : (song_dir / stems_rel);
    if (std::filesystem::is_directory(stems_dir)) {
        if (std::filesystem::is_regular_file(stems_dir / "source_mix.wav")) {
            report_load_progress(progress_cb, 0.24f, "Loading Mix Audio", "Loading source_mix.wav...");
            sess.trimmed_source_audio = load_audio_file(stems_dir / "source_mix.wav", sr);
        }
        std::vector<int> present;
        for (int i = 0; i < kNumStems; ++i) {
            if (std::filesystem::is_regular_file(stems_dir / backup_stem_wav_filename(i))) present.push_back(i);
        }
        std::atomic<int> done_stems{0};
        std::mutex       cb_mu;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(4)
#endif
        for (int k = 0; k < static_cast<int>(present.size()); ++k) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) continue;
            const int i = present[static_cast<size_t>(k)];
            const auto st_path = stems_dir / backup_stem_wav_filename(i);
            sess.stems_audio[static_cast<size_t>(i)] = load_audio_file(st_path, sr);
            if (sess.stem_rms_db[static_cast<size_t>(i)] <= -119.0f) {
                sess.stem_rms_db[static_cast<size_t>(i)] = compute_rms_db(sess.stems_audio[static_cast<size_t>(i)]);
            }
            const int fin = ++done_stems;
            if (progress_cb) {
                std::lock_guard<std::mutex> lk(cb_mu);
                const float frac = static_cast<float>(fin) / static_cast<float>(std::max<size_t>(1, present.size()));
                report_load_progress(progress_cb, 0.28f + 0.44f * frac, "Loading Stems",
                                     std::string("Loaded ") + kStemRouting[static_cast<size_t>(i)].display_name +
                                         " (" + std::to_string(fin) + "/" + std::to_string(present.size()) + ")");
            }
        }
        check_load_cancelled(cancel_flag);
    }

    finalize_loaded_session(sess, progress_cb, cancel_flag, 0.72f, 0.80f);
    return proj;
}

} // namespace stem
