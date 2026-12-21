#include "core/project.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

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

nlohmann::json serialize_project_json(const StemProject& proj, bool embed_stems, const std::string& stems_dir_rel) {
    const auto& s = proj.session;
    nlohmann::json j;
    j["format"]         = "stem_project";
    j["version"]        = kFormatVersion;
    j["embed_stems"]    = embed_stems;
    j["stems_dir"]      = stems_dir_rel;
    j["workflow_stage"] = static_cast<int>(s.workflow_stage);
    j["source_path"]    = s.source_path.string();
    j["gpu_device"]     = s.gpu_device_name;
    j["used_vulkan"]    = s.used_vulkan;
    j["dynamic_tempo"]  = s.dynamic_tempo;
    j["sample_rate"]    = s.sample_rate;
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
        {"selected_stem", static_cast<int>(proj.ui.selected_stem)},
        {"metronome_volume", proj.ui.metronome_volume},
        {"loop_enabled", proj.ui.loop_enabled},
        {"loop_start_sec", proj.ui.loop_start_sec},
        {"loop_end_sec", proj.ui.loop_end_sec},
        {"timeline_px_per_sec", proj.ui.timeline_px_per_sec},
        {"bottom_rack_height", proj.ui.bottom_rack_height},
        {"show_bottom_rack", proj.ui.show_bottom_rack},
        {"bottom_tab", static_cast<int>(proj.ui.bottom_tab)},
        {"show_silent_stems", proj.ui.show_silent_stems},
        {"snap_to_grid", proj.ui.snap_to_grid},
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

    // Per-stem metadata (mixer, EQ, duck regions, pitch blobs & autotune)
    nlohmann::json stems_j = nlohmann::json::array();
    for (int i = 0; i < kNumStems; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const auto& mx = s.track_mixer[idx];
        nlohmann::json ducks = nlohmann::json::array();
        for (const auto& d : s.stem_duck_regions[idx]) {
            ducks.push_back({{"t0", d.start_sec}, {"t1", d.end_sec}, {"db", d.gain_db}, {"fade", d.fade_ms}});
        }

        const auto& pt = s.pitch_tracks[idx];
        nlohmann::json blobs = nlohmann::json::array();
        for (const auto& b : pt.blobs) {
            blobs.push_back({
                {"id", b.id}, {"t0", b.start_sec}, {"t1", b.end_sec},
                {"det", b.detected_semi}, {"tgt", b.target_semi},
                {"ctr", b.pitch_center_pct}, {"vib", b.vibrato_scale},
                {"db", b.gain_db}, {"fmt", b.formant_semi},
                {"dt0", b.time_offset_start}, {"dt1", b.time_offset_end}, {"ed", b.user_edited},
            });
        }
        nlohmann::json harms = nlohmann::json::array();
        for (const auto& h : pt.harmonies) {
            harms.push_back({{"en", h.enabled}, {"int", h.interval_diatonic},
                             {"g", h.gain}, {"pan", h.pan}, {"fmt", h.formant_shift}});
        }

        stems_j.push_back({
            {"stem", i},
            {"rms_db", s.stem_rms_db[idx]},
            {"mixer", {
                {"mute", mx.mute}, {"solo", mx.solo}, {"gain", mx.gain}, {"pan", mx.pan},
                {"eq", {{"en", mx.eq.enabled}, {"lo", mx.eq.low_db}, {"mid", mx.eq.mid_db}, {"hi", mx.eq.high_db}}},
            }},
            {"ducks", ducks},
            {"pitch", {
                {"analyzed", pt.analyzed},
                {"hop_sec", pt.hop_sec},
                {"next_blob_id", pt.next_blob_id},
                {"blobs", blobs},
                {"autotune", {
                    {"en", pt.autotune.enabled}, {"mode", static_cast<int>(pt.autotune.scale_lock_mode)},
                    {"mask", pt.autotune.custom_pitch_mask}, {"spd", pt.autotune.retune_speed_ms},
                    {"amt", pt.autotune.amount}, {"vib", pt.autotune.vibrato_preserve},
                    {"pfmt", pt.autotune.preserve_formants}, {"fsh", pt.autotune.formant_shift_semi},
                    {"wsh", pt.autotune.whole_stem_shift_semi}, {"wf", pt.autotune.whole_stem_fine_cents},
                }},
                {"harmonies", harms},
            }},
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
    s.used_vulkan    = j.value("used_vulkan", true);
    s.dynamic_tempo  = j.value("dynamic_tempo", true);
    s.sample_rate    = j.value("sample_rate", 44100);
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
        proj.ui.selected_stem       = static_cast<StemKind>(std::clamp(u.value("selected_stem", 2), 0, kNumStems - 1));
        proj.ui.metronome_volume    = u.value("metronome_volume", 1.20f);
        proj.ui.loop_enabled        = u.value("loop_enabled", false);
        proj.ui.loop_start_sec      = u.value("loop_start_sec", 0.0);
        proj.ui.loop_end_sec        = u.value("loop_end_sec", 4.0);
        proj.ui.timeline_px_per_sec = u.value("timeline_px_per_sec", 90.0f);
        proj.ui.bottom_rack_height  = u.value("bottom_rack_height", 280.0f);
        proj.ui.show_bottom_rack    = u.value("show_bottom_rack", true);
        proj.ui.bottom_tab          = static_cast<StudioBottomTab>(std::clamp(u.value("bottom_tab", 1), 0, 3));
        proj.ui.show_silent_stems   = u.value("show_silent_stems", false);
        proj.ui.snap_to_grid        = u.value("snap_to_grid", true);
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
            if (st.contains("pitch") && st["pitch"].is_object()) {
                const auto& p = st["pitch"];
                auto& pt = s.pitch_tracks[idx];
                pt.analyzed     = p.value("analyzed", false);
                pt.hop_sec      = p.value("hop_sec", 0.01);
                pt.next_blob_id = p.value("next_blob_id", 1);
                if (p.contains("blobs") && p["blobs"].is_array()) {
                    for (const auto& b : p["blobs"]) {
                        pt.blobs.push_back({
                            b.value("id", 0), b.value("t0", 0.0), b.value("t1", 0.0),
                            b.value("det", 60.0f), b.value("tgt", 60.0f),
                            b.value("ctr", 0.0f), b.value("vib", 1.0f),
                            b.value("db", 0.0f), b.value("fmt", 0.0f),
                            b.value("dt0", 0.0), b.value("dt1", 0.0), b.value("ed", false),
                        });
                    }
                }
                if (p.contains("autotune")) {
                    const auto& a = p["autotune"];
                    pt.autotune.enabled               = a.value("en", false);
                    pt.autotune.scale_lock_mode       = static_cast<ScaleLockMode>(std::clamp(a.value("mode", 0), 0, 3));
                    pt.autotune.custom_pitch_mask     = static_cast<uint16_t>(a.value("mask", 0x0FFFu));
                    pt.autotune.retune_speed_ms       = a.value("spd", 35.0f);
                    pt.autotune.amount                = a.value("amt", 0.85f);
                    pt.autotune.vibrato_preserve      = a.value("vib", 0.65f);
                    pt.autotune.preserve_formants     = a.value("pfmt", true);
                    pt.autotune.formant_shift_semi    = a.value("fsh", 0.0f);
                    pt.autotune.whole_stem_shift_semi = a.value("wsh", 0.0f);
                    pt.autotune.whole_stem_fine_cents = a.value("wf", 0.0f);
                }
                if (p.contains("harmonies") && p["harmonies"].is_array()) {
                    for (const auto& h : p["harmonies"]) {
                        pt.harmonies.push_back({h.value("en", false), h.value("int", 2),
                                                h.value("g", 0.55f), h.value("pan", 0.35f), h.value("fmt", 0.0f)});
                    }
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

StemProject load_project(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open Stem project: " + path.string());

    char magic[8]{};
    ifs.read(magic, 8);
    if (ifs.gcount() == 8 && std::memcmp(magic, kBundleMagic, 8) == 0) {
        const uint32_t ver = read_u32(ifs);
        if (ver != kFormatVersion) {
            throw std::runtime_error("Unsupported .stem project version: " + std::to_string(ver));
        }
        const uint64_t jlen = read_u64(ifs);
        std::string jstr(static_cast<size_t>(jlen), '\0');
        if (!ifs.read(jstr.data(), static_cast<std::streamsize>(jlen))) {
            throw std::runtime_error("Truncated JSON header in .stem project");
        }
        StemProject proj = deserialize_project_json(nlohmann::json::parse(jstr));
        proj.session.trimmed_source_audio = read_stereo_chunk(ifs);
        const uint32_t n_stems = read_u32(ifs);
        for (uint32_t i = 0; i < n_stems && i < static_cast<uint32_t>(kNumStems); ++i) {
            proj.session.stems_audio[i] = read_stereo_chunk(ifs);
            if (!proj.session.stems_audio[i].empty()) {
                proj.session.stem_rms_db[i] = compute_rms_db(proj.session.stems_audio[i]);
            }
        }
        if (proj.session.source_audio.empty() && !proj.session.trimmed_source_audio.empty()) {
            proj.session.source_audio = proj.session.trimmed_source_audio;
        }
        if (proj.session.tempo_warp.enabled) {
            proj.session.rebuild_tempo_warp();
        }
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
        if (std::filesystem::is_regular_file(stems_dir / "source_mix.wav")) {
            proj.session.trimmed_source_audio = load_audio_file(stems_dir / "source_mix.wav", proj.session.sample_rate);
        }
        for (int i = 0; i < kNumStems; ++i) {
            std::ostringstream fn;
            fn << std::setw(2) << std::setfill('0') << i << "_" << kStemRouting[static_cast<size_t>(i)].slug << ".wav";
            if (std::filesystem::is_regular_file(stems_dir / fn.str())) {
                proj.session.stems_audio[static_cast<size_t>(i)] = load_audio_file(stems_dir / fn.str(), proj.session.sample_rate);
                proj.session.stem_rms_db[static_cast<size_t>(i)] = compute_rms_db(proj.session.stems_audio[static_cast<size_t>(i)]);
            }
        }
    }
    if (proj.session.source_audio.empty() && !proj.session.trimmed_source_audio.empty()) {
        proj.session.source_audio = proj.session.trimmed_source_audio;
    }
    if (proj.session.tempo_warp.enabled) {
        proj.session.rebuild_tempo_warp();
    }
    return proj;
}

} // namespace stem
