#include "core/project.hpp"
#include "core/audio_io.hpp"

#include "nlohmann/json.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace midifier {

namespace {

constexpr char kBundleMagic[8] = {'M', 'I', 'D', 'F', 'P', 'J', '0', '1'};

struct BlobSlice {
    uint64_t offset_floats = 0;
    uint64_t count_floats  = 0;
};

nlohmann::json serialize_note(const NoteEvent& n) {
    return {
        {"pitch", n.pitch},
        {"onset_sec", n.onset_sec},
        {"offset_sec", n.offset_sec},
        {"velocity", n.velocity},
        {"confidence", n.confidence},
        {"raw_note_id", n.raw_note_id},
        {"user_locked", n.user_locked},
    };
}

NoteEvent deserialize_note(const nlohmann::json& j) {
    NoteEvent n;
    n.pitch       = j.value("pitch", 60);
    n.onset_sec   = j.value("onset_sec", 0.0);
    n.offset_sec  = j.value("offset_sec", 0.1);
    n.velocity    = j.value("velocity", 96);
    n.confidence  = j.value("confidence", 1.0f);
    n.raw_note_id = j.value("raw_note_id", -1);
    n.user_locked = j.value("user_locked", false);
    return n;
}

nlohmann::json serialize_cleanup(const TrackCleanupParams& p) {
    nlohmann::json j = {
        {"energy_gate_db", p.energy_gate_db},
        {"onset_threshold", p.onset_threshold},
        {"frame_threshold", p.frame_threshold},
        {"min_duration_ms", p.min_duration_ms},
        {"min_velocity", p.min_velocity},
        {"gap_heal_ms", p.gap_heal_ms},
        {"debleed_enabled", p.debleed_enabled},
        {"debleed_margin_db", p.debleed_margin_db},
        {"quantize_subdivision", p.quantize_subdivision},
        {"quantize_strength", p.quantize_strength},
    };
    j["pitch_bend_enabled"] = p.pitch_bend_enabled.has_value() ? nlohmann::json(*p.pitch_bend_enabled) : nullptr;
    j["mono_priority"]      = p.mono_priority.has_value() ? nlohmann::json(*p.mono_priority) : nullptr;
    return j;
}

TrackCleanupParams deserialize_cleanup(const nlohmann::json& j) {
    TrackCleanupParams p;
    p.energy_gate_db       = j.value("energy_gate_db", -45.0f);
    p.onset_threshold      = j.value("onset_threshold", 0.50f);
    p.frame_threshold      = j.value("frame_threshold", 0.30f);
    p.min_duration_ms      = j.value("min_duration_ms", 40.0f);
    p.min_velocity         = j.value("min_velocity", 18);
    p.gap_heal_ms          = j.value("gap_heal_ms", 25.0f);
    p.debleed_enabled      = j.value("debleed_enabled", true);
    p.debleed_margin_db    = j.value("debleed_margin_db", 12.0f);
    p.quantize_subdivision = j.value("quantize_subdivision", std::string("1/16"));
    p.quantize_strength    = j.value("quantize_strength", 0.65f);
    if (j.contains("pitch_bend_enabled") && !j["pitch_bend_enabled"].is_null()) {
        p.pitch_bend_enabled = j["pitch_bend_enabled"].get<bool>();
    }
    if (j.contains("mono_priority") && !j["mono_priority"].is_null()) {
        p.mono_priority = j["mono_priority"].get<bool>();
    }
    return p;
}

} // namespace

void save_project(
    const std::filesystem::path& path,
    const MidifierProject&       project,
    bool                         embed_stems) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    const bool as_json_sidecar = !embed_stems || (path.extension() == ".json");
    const auto& sess = project.session;
    const auto& ui   = project.ui;

    std::vector<float> float_arena;
    auto append_floats = [&](const std::vector<float>& vec) -> BlobSlice {
        BlobSlice s{static_cast<uint64_t>(float_arena.size()), static_cast<uint64_t>(vec.size())};
        float_arena.insert(float_arena.end(), vec.begin(), vec.end());
        return s;
    };

    const std::filesystem::path sidecar_dir = path.parent_path() / (path.stem().string() + ".stems");
    if (as_json_sidecar) {
        std::filesystem::create_directories(sidecar_dir);
    }

    nlohmann::json root;
    root["format_version"] = 2;
    root["workflow_stage"] = static_cast<int>(sess.workflow_stage);
    root["source_path"]    = sess.source_path.string();
    root["gpu_device"]     = sess.gpu_device_name;
    root["used_vulkan"]    = sess.used_vulkan;
    root["dynamic_tempo"]  = sess.dynamic_tempo;
    root["sample_rate"]    = sess.sample_rate;
    root["duration_sec"]   = sess.duration_sec;
    root["song_start_sec"] = sess.song_start_sec;
    root["song_end_sec"]   = sess.song_end_sec;

    auto serialize_grid = [](const BeatGrid& g) {
        nlohmann::json jg;
        jg["beats_sec"]     = g.beats_sec;
        jg["downbeats_sec"] = g.downbeats_sec;
        nlohmann::json jpiv = nlohmann::json::array();
        for (const auto& pv : g.bar_pivots) {
            jpiv.push_back({
                {"time_sec", pv.time_sec},
                {"bpm", pv.bpm},
                {"beats_per_bar", pv.beats_per_bar},
                {"beat_unit", pv.beat_unit},
            });
        }
        jg["bar_pivots"]    = std::move(jpiv);
        jg["beats_per_bar"] = g.beats_per_bar;
        jg["beat_unit"]      = g.beat_unit;
        jg["median_bpm"]     = g.median_bpm;
        nlohmann::json segs = nlohmann::json::array();
        for (const auto& seg : g.tempo_segments) {
            segs.push_back({{"time_sec", seg.time_sec}, {"bpm", seg.bpm}});
        }
        jg["tempo_segments"] = segs;
        return jg;
    };
    root["beat_grid"]        = serialize_grid(sess.beat_grid);
    root["source_beat_grid"] = serialize_grid(sess.source_beat_grid);

    if (!sess.source_audio.empty() && sess.workflow_stage == WorkflowStage::BeatSetup) {
        root["source_sample_rate"] = sess.source_audio.sample_rate;
        if (as_json_sidecar) {
            const auto rel_wav = sidecar_dir.filename() / "source_mix.wav";
            save_wav_file(path.parent_path() / rel_wav, sess.source_audio);
            root["source_wav_rel"] = rel_wav.generic_string();
        } else {
            const auto sl = append_floats(sess.source_audio.left);
            const auto sr = append_floats(sess.source_audio.right);
            root["source_left_blob"]  = {sl.offset_floats, sl.count_floats};
            root["source_right_blob"] = {sr.offset_floats, sr.count_floats};
        }
    }

    root["ui"] = {
        {"selected_stem", static_cast<int>(ui.selected_stem)},
        {"ab_crossfade", ui.ab_crossfade},
        {"audio_volume", ui.audio_volume},
        {"midi_volume", ui.midi_volume},
        {"metronome_volume", ui.metronome_volume},
        {"audio_muted", ui.audio_muted},
        {"midi_muted", ui.midi_muted},
        {"loop_enabled", ui.loop_enabled},
        {"loop_start_sec", ui.loop_start_sec},
        {"loop_end_sec", ui.loop_end_sec},
        {"timeline_px_per_sec", ui.timeline_px_per_sec},
        {"piano_roll_px_per_sec", ui.piano_roll_px_per_sec},
        {"piano_roll_row_height", ui.piano_roll_row_height},
        {"piano_roll_height", ui.piano_roll_height},
        {"show_ghost_notes", ui.show_ghost_notes},
        {"show_spectrogram", ui.show_spectrogram},
        {"show_gated_stems_drawer", ui.show_gated_stems_drawer},
        {"snap_to_grid", ui.snap_to_grid},
        {"show_piano_roll", ui.show_piano_roll},
        {"show_inspector", ui.show_inspector},
    };

    nlohmann::json j_stems = nlohmann::json::array();
    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        nlohmann::json js;
        js["stem_index"]   = s;
        js["slug"]         = kStemRouting[idx].slug;
        js["rms_db"]       = sess.stem_rms_db[idx];
        js["gm_program"]   = sess.track_gm_programs[idx];
        js["amt_model"]    = amt_model_slug(sess.track_amt_model[idx]);
        js["force_active"] = sess.track_force_active[idx];
        js["cleanup"]      = serialize_cleanup(sess.track_cleanup[idx]);

        nlohmann::json jsil = nlohmann::json::array();
        for (const auto& r : sess.stem_silence_regions[idx]) {
            jsil.push_back({{"start_sec", r.start_sec}, {"end_sec", r.end_sec}});
        }
        js["silence_regions"] = std::move(jsil);

        const auto& mix = sess.track_mixer[idx];
        js["mixer"] = {
            {"audio_mute", mix.audio_mute},
            {"audio_solo", mix.audio_solo},
            {"audio_gain", mix.audio_gain},
            {"midi_mute", mix.midi_mute},
            {"midi_solo", mix.midi_solo},
            {"midi_gain", mix.midi_gain},
        };

        // Stem audio storage
        const auto& abuf = sess.stems_audio[idx];
        js["audio_sample_rate"] = abuf.sample_rate;
        if (!abuf.empty()) {
            if (as_json_sidecar) {
                std::ostringstream fn;
                fn << std::setw(2) << std::setfill('0') << s << "_" << kStemRouting[idx].slug << ".wav";
                const auto rel_wav = sidecar_dir.filename() / fn.str();
                save_wav_file(path.parent_path() / rel_wav, abuf);
                js["audio_wav_rel"] = rel_wav.generic_string();
            } else {
                const auto sl = append_floats(abuf.left);
                const auto sr = append_floats(abuf.right);
                js["audio_left_blob"]  = {sl.offset_floats, sl.count_floats};
                js["audio_right_blob"] = {sr.offset_floats, sr.count_floats};
            }
        }

        // Cached RawTrackTranscription + neural posteriors
        if (sess.raw_transcriptions[idx].has_value()) {
            const auto& rtx = *sess.raw_transcriptions[idx];
            nlohmann::json jr;
            jr["backend_id"]    = rtx.backend_id;
            jr["frame_rate_hz"] = rtx.frame_rate_hz;
            jr["n_frames"]      = rtx.n_frames;
            jr["onset_cols"]    = rtx.onset_cols;
            jr["frame_cols"]    = rtx.frame_cols;
            jr["contour_cols"]  = rtx.contour_cols;

            nlohmann::json jn = nlohmann::json::array();
            for (const auto& n : rtx.notes) jn.push_back(serialize_note(n));
            jr["notes"] = jn;

            nlohmann::json jpb = nlohmann::json::array();
            for (const auto& pb : rtx.pitch_bends) {
                jpb.push_back({{"time_sec", pb.time_sec}, {"semitones", pb.semitones}});
            }
            jr["pitch_bends"] = jpb;

            nlohmann::json jsus = nlohmann::json::array();
            for (const auto& su : rtx.sustains) {
                jsus.push_back({{"time_sec", su.time_sec}, {"value", su.value}});
            }
            jr["sustains"] = jsus;

            const auto s_on = append_floats(rtx.onset_posterior);
            const auto s_fr = append_floats(rtx.frame_posterior);
            const auto s_co = append_floats(rtx.contour_posterior);
            jr["onset_blob"]   = {s_on.offset_floats, s_on.count_floats};
            jr["frame_blob"]   = {s_fr.offset_floats, s_fr.count_floats};
            jr["contour_blob"] = {s_co.offset_floats, s_co.count_floats};
            js["raw_transcription"] = jr;
        } else {
            js["raw_transcription"] = nullptr;
        }

        // UserEditOverlay (Layer 1 non-destructive manual edits)
        const auto& ov = sess.overlays[idx];
        nlohmann::json jov;
        jov["next_user_id"]    = ov.next_user_id;
        jov["deleted_raw_ids"] = ov.deleted_raw_ids;
        nlohmann::json jlocked = nlohmann::json::array();
        for (const auto& [uid, n] : ov.locked_notes) {
            jlocked.push_back(serialize_note(n));
        }
        jov["locked_notes"] = jlocked;
        if (ov.pitch_bends_override.has_value()) {
            nlohmann::json jpb = nlohmann::json::array();
            for (const auto& pb : *ov.pitch_bends_override) {
                jpb.push_back({{"time_sec", pb.time_sec}, {"semitones", pb.semitones}});
            }
            jov["pitch_bends_override"] = jpb;
        } else {
            jov["pitch_bends_override"] = nullptr;
        }
        js["overlay"] = jov;
        j_stems.push_back(std::move(js));
    }
    root["stems"] = std::move(j_stems);

    if (as_json_sidecar) {
        if (!float_arena.empty()) {
            const auto bin_rel  = sidecar_dir.filename() / "posteriors.f32";
            const auto bin_path = path.parent_path() / bin_rel;
            std::ofstream bofs(bin_path, std::ios::binary);
            if (!bofs) throw std::runtime_error("Failed to open posterior sidecar: " + bin_path.string());
            bofs.write(reinterpret_cast<const char*>(float_arena.data()),
                       static_cast<std::streamsize>(float_arena.size() * sizeof(float)));
            root["posterior_blob_rel"] = bin_rel.generic_string();
        }
        std::ofstream ofs(path);
        if (!ofs) throw std::runtime_error("Failed to write project JSON: " + path.string());
        ofs << root.dump(2) << "\n";
    } else {
        const std::string json_bytes = root.dump();
        const uint64_t json_len      = static_cast<uint64_t>(json_bytes.size());
        const uint64_t float_count   = static_cast<uint64_t>(float_arena.size());

        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Failed to open project file for writing: " + path.string());
        ofs.write(kBundleMagic, 8);
        ofs.write(reinterpret_cast<const char*>(&json_len), sizeof(uint64_t));
        ofs.write(reinterpret_cast<const char*>(&float_count), sizeof(uint64_t));
        ofs.write(json_bytes.data(), static_cast<std::streamsize>(json_bytes.size()));
        if (!float_arena.empty()) {
            ofs.write(reinterpret_cast<const char*>(float_arena.data()),
                      static_cast<std::streamsize>(float_arena.size() * sizeof(float)));
        }
    }
}

MidifierProject load_project(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open project file: " + path.string());
    }

    char magic[8]{};
    ifs.read(magic, 8);
    const bool is_bundle = (ifs.gcount() == 8 && std::memcmp(magic, kBundleMagic, 8) == 0);

    nlohmann::json root;
    std::vector<float> float_arena;

    if (is_bundle) {
        uint64_t json_len    = 0;
        uint64_t float_count = 0;
        ifs.read(reinterpret_cast<char*>(&json_len), sizeof(uint64_t));
        ifs.read(reinterpret_cast<char*>(&float_count), sizeof(uint64_t));
        std::string json_bytes(static_cast<size_t>(json_len), '\0');
        ifs.read(json_bytes.data(), static_cast<std::streamsize>(json_len));
        root = nlohmann::json::parse(json_bytes);
        if (float_count > 0) {
            float_arena.resize(static_cast<size_t>(float_count));
            ifs.read(reinterpret_cast<char*>(float_arena.data()),
                     static_cast<std::streamsize>(float_count * sizeof(float)));
        }
    } else {
        ifs.seekg(0);
        root = nlohmann::json::parse(ifs);
        if (root.contains("posterior_blob_rel") && root["posterior_blob_rel"].is_string()) {
            const auto bin_path = path.parent_path() / root["posterior_blob_rel"].get<std::string>();
            std::ifstream bifs(bin_path, std::ios::binary | std::ios::ate);
            if (bifs) {
                const auto nbytes = static_cast<size_t>(bifs.tellg());
                bifs.seekg(0);
                float_arena.resize(nbytes / sizeof(float));
                bifs.read(reinterpret_cast<char*>(float_arena.data()), static_cast<std::streamsize>(nbytes));
            }
        }
    }

    auto read_blob = [&](const nlohmann::json& j, const char* key) -> std::vector<float> {
        if (!j.contains(key) || !j[key].is_array() || j[key].size() != 2) return {};
        const uint64_t off = j[key][0].get<uint64_t>();
        const uint64_t cnt = j[key][1].get<uint64_t>();
        if (cnt == 0 || off + cnt > float_arena.size()) return {};
        return std::vector<float>(
            float_arena.begin() + static_cast<ptrdiff_t>(off),
            float_arena.begin() + static_cast<ptrdiff_t>(off + cnt));
    };

    MidifierProject proj;
    auto& sess = proj.session;
    auto& ui   = proj.ui;

    sess.workflow_stage  = static_cast<WorkflowStage>(std::clamp(root.value("workflow_stage", 0), 0, 3));
    sess.source_path     = root.value("source_path", std::string{});
    sess.gpu_device_name = root.value("gpu_device", std::string{});
    sess.used_vulkan     = root.value("used_vulkan", true);
    sess.dynamic_tempo   = root.value("dynamic_tempo", true);
    sess.sample_rate     = root.value("sample_rate", 44100);
    sess.duration_sec    = root.value("duration_sec", 0.0);
    sess.song_start_sec  = root.value("song_start_sec", 0.0);
    sess.song_end_sec    = root.value("song_end_sec", sess.duration_sec);

    auto deserialize_grid = [](const nlohmann::json& jg) {
        BeatGrid g;
        g.beats_sec     = jg.value("beats_sec", std::vector<double>{});
        g.downbeats_sec = jg.value("downbeats_sec", std::vector<double>{});
        g.beats_per_bar = jg.value("beats_per_bar", 4);
        g.beat_unit     = jg.value("beat_unit", 4);
        g.median_bpm    = jg.value("median_bpm", 120.0);
        if (jg.contains("bar_pivots") && jg["bar_pivots"].is_array()) {
            for (const auto& jpv : jg["bar_pivots"]) {
                BarPivot pv;
                pv.time_sec      = jpv.value("time_sec", 0.0);
                pv.bpm           = jpv.value("bpm", g.median_bpm);
                pv.beats_per_bar = jpv.value("beats_per_bar", g.beats_per_bar);
                pv.beat_unit     = jpv.value("beat_unit", g.beat_unit);
                g.bar_pivots.push_back(pv);
            }
        } else if (jg.contains("bar_pivots_sec") && jg["bar_pivots_sec"].is_array()) {
            for (double t : jg["bar_pivots_sec"].get<std::vector<double>>()) {
                g.bar_pivots.push_back({t, g.median_bpm, g.beats_per_bar, g.beat_unit});
            }
        }
        if (jg.contains("tempo_segments")) {
            for (const auto& seg : jg["tempo_segments"]) {
                g.tempo_segments.push_back({seg.value("time_sec", 0.0), seg.value("bpm", 120.0)});
            }
        }
        return g;
    };

    if (root.contains("beat_grid")) {
        sess.beat_grid = deserialize_grid(root["beat_grid"]);
    }
    if (root.contains("source_beat_grid")) {
        sess.source_beat_grid = deserialize_grid(root["source_beat_grid"]);
    } else {
        sess.source_beat_grid = sess.beat_grid;
    }
    sess.initial_beat_grid = sess.source_beat_grid;

    if (root.contains("source_wav_rel") && root["source_wav_rel"].is_string()) {
        const auto wav_p = path.parent_path() / root["source_wav_rel"].get<std::string>();
        if (std::filesystem::is_regular_file(wav_p)) {
            sess.source_audio = load_audio_file(wav_p, root.value("source_sample_rate", sess.sample_rate));
        }
    } else if (root.contains("source_left_blob")) {
        StereoBuffer sbuf;
        sbuf.sample_rate  = root.value("source_sample_rate", sess.sample_rate);
        sbuf.left         = read_blob(root, "source_left_blob");
        sbuf.right        = read_blob(root, "source_right_blob");
        sess.source_audio = std::move(sbuf);
    }

    if (root.contains("ui")) {
        const auto& ju             = root["ui"];
        const int   s_idx          = std::clamp(ju.value("selected_stem", 3), 0, kNumStems - 1);
        ui.selected_stem           = static_cast<StemKind>(s_idx);
        ui.ab_crossfade            = ju.value("ab_crossfade", 0.50f);
        ui.audio_volume            = ju.value("audio_volume", 1.0f - ui.ab_crossfade);
        ui.midi_volume             = ju.value("midi_volume", ui.ab_crossfade);
        ui.metronome_volume        = ju.value("metronome_volume", 1.20f);
        ui.audio_muted             = ju.value("audio_muted", false);
        ui.midi_muted              = ju.value("midi_muted", false);
        ui.loop_enabled            = ju.value("loop_enabled", false);
        ui.loop_start_sec          = ju.value("loop_start_sec", 0.0);
        ui.loop_end_sec            = ju.value("loop_end_sec", 4.0);
        ui.timeline_px_per_sec     = ju.value("timeline_px_per_sec", 90.0f);
        ui.piano_roll_px_per_sec   = ju.value("piano_roll_px_per_sec", 160.0f);
        ui.piano_roll_row_height   = ju.value("piano_roll_row_height", 14.0f);
        ui.piano_roll_height       = ju.value("piano_roll_height", 300.0f);
        ui.show_ghost_notes        = ju.value("show_ghost_notes", true);
        ui.show_spectrogram        = ju.value("show_spectrogram", true);
        ui.show_gated_stems_drawer = ju.value("show_gated_stems_drawer", false);
        ui.snap_to_grid            = ju.value("snap_to_grid", true);
        ui.show_piano_roll         = ju.value("show_piano_roll", false);
        ui.show_inspector          = ju.value("show_inspector", false);
    }

    if (root.contains("stems") && root["stems"].is_array()) {
        for (const auto& js : root["stems"]) {
            const int s = js.value("stem_index", -1);
            if (s < 0 || s >= kNumStems) continue;
            const auto idx = static_cast<size_t>(s);

            sess.stem_rms_db[idx]        = js.value("rms_db", -120.0f);
            sess.track_gm_programs[idx]  = js.value("gm_program", kStemRouting[idx].gm_program);
            sess.track_amt_model[idx]    = amt_model_from_slug(js.value("amt_model", std::string("auto")));
            sess.track_force_active[idx] = js.value("force_active", false);
            if (js.contains("cleanup")) {
                sess.track_cleanup[idx] = deserialize_cleanup(js["cleanup"]);
            }
            if (js.contains("silence_regions") && js["silence_regions"].is_array()) {
                for (const auto& jr : js["silence_regions"]) {
                    sess.stem_silence_regions[idx].push_back({jr.value("start_sec", 0.0), jr.value("end_sec", 0.0)});
                }
            }
            if (js.contains("mixer")) {
                const auto& jm              = js["mixer"];
                sess.track_mixer[idx].audio_mute = jm.value("audio_mute", false);
                sess.track_mixer[idx].audio_solo = jm.value("audio_solo", false);
                sess.track_mixer[idx].audio_gain = jm.value("audio_gain", 1.0f);
                sess.track_mixer[idx].midi_mute  = jm.value("midi_mute", false);
                sess.track_mixer[idx].midi_solo  = jm.value("midi_solo", false);
                sess.track_mixer[idx].midi_gain  = jm.value("midi_gain", 1.0f);
            }

            if (js.contains("audio_wav_rel") && js["audio_wav_rel"].is_string()) {
                const auto wav_p = path.parent_path() / js["audio_wav_rel"].get<std::string>();
                if (std::filesystem::is_regular_file(wav_p)) {
                    sess.stems_audio[idx] = load_audio_file(wav_p, js.value("audio_sample_rate", sess.sample_rate));
                }
            } else if (js.contains("audio_left_blob")) {
                StereoBuffer abuf;
                abuf.sample_rate   = js.value("audio_sample_rate", sess.sample_rate);
                abuf.left          = read_blob(js, "audio_left_blob");
                abuf.right         = read_blob(js, "audio_right_blob");
                sess.stems_audio[idx] = std::move(abuf);
            }

            if (js.contains("raw_transcription") && !js["raw_transcription"].is_null()) {
                const auto& jr = js["raw_transcription"];
                RawTrackTranscription rtx;
                rtx.stem          = static_cast<StemKind>(s);
                rtx.backend_id    = jr.value("backend_id", std::string{});
                rtx.frame_rate_hz = jr.value("frame_rate_hz", 0.0);
                rtx.n_frames      = jr.value("n_frames", 0);
                rtx.onset_cols    = jr.value("onset_cols", 0);
                rtx.frame_cols    = jr.value("frame_cols", 0);
                rtx.contour_cols  = jr.value("contour_cols", 0);
                if (jr.contains("notes")) {
                    for (const auto& jn : jr["notes"]) rtx.notes.push_back(deserialize_note(jn));
                }
                if (jr.contains("pitch_bends")) {
                    for (const auto& jpb : jr["pitch_bends"]) {
                        rtx.pitch_bends.push_back({jpb.value("time_sec", 0.0), jpb.value("semitones", 0.0f)});
                    }
                }
                if (jr.contains("sustains")) {
                    for (const auto& jsu : jr["sustains"]) {
                        rtx.sustains.push_back({jsu.value("time_sec", 0.0), jsu.value("value", 0)});
                    }
                }
                rtx.onset_posterior   = read_blob(jr, "onset_blob");
                rtx.frame_posterior   = read_blob(jr, "frame_blob");
                rtx.contour_posterior = read_blob(jr, "contour_blob");
                sess.raw_transcriptions[idx] = std::move(rtx);
            }

            if (js.contains("overlay") && !js["overlay"].is_null()) {
                const auto& jov = js["overlay"];
                UserEditOverlay ov;
                ov.next_user_id = jov.value("next_user_id", -1000);
                if (jov.contains("deleted_raw_ids")) {
                    ov.deleted_raw_ids = jov["deleted_raw_ids"].get<std::set<int>>();
                }
                if (jov.contains("locked_notes")) {
                    for (const auto& jn : jov["locked_notes"]) {
                        NoteEvent n = deserialize_note(jn);
                        n.user_locked = true;
                        ov.locked_notes[n.raw_note_id] = n;
                    }
                }
                if (jov.contains("pitch_bends_override") && !jov["pitch_bends_override"].is_null()) {
                    std::vector<PitchBendPoint> pbs;
                    for (const auto& jpb : jov["pitch_bends_override"]) {
                        pbs.push_back({jpb.value("time_sec", 0.0), jpb.value("semitones", 0.0f)});
                    }
                    ov.pitch_bends_override = std::move(pbs);
                }
                sess.overlays[idx] = std::move(ov);
            }
        }
    }

    sess.recompute_tracks();
    return proj;
}

} // namespace midifier
