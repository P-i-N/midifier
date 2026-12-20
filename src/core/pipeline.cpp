#include "core/pipeline.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/midi_io.hpp"
#include "core/postprocess.hpp"

#include "nlohmann/json.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace midifier {

namespace {
double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

std::filesystem::path discover_models_dir(const std::filesystem::path& override_dir) {
    std::vector<std::filesystem::path> candidates;
    if (!override_dir.empty()) {
        candidates.push_back(override_dir);
    }
    candidates.push_back(std::filesystem::current_path() / "models");
    candidates.push_back(std::filesystem::current_path().parent_path() / "models");

#ifdef _WIN32
    if (const char* appdata = std::getenv("APPDATA")) {
        candidates.push_back(std::filesystem::path(appdata) / "midifier" / "models");
    }
#else
    if (const char* xdg = std::getenv("XDG_DATA_HOME")) {
        candidates.push_back(std::filesystem::path(xdg) / "midifier" / "models");
    } else if (const char* home = std::getenv("HOME")) {
        candidates.push_back(std::filesystem::path(home) / ".local" / "share" / "midifier" / "models");
    }
#endif

    for (const auto& c : candidates) {
        if (std::filesystem::is_regular_file(c / "manifest.json")) {
            return std::filesystem::canonical(c);
        }
    }
    throw std::runtime_error(
        "Could not locate models/manifest.json. Run `uv run python/scripts/prepare_models.py --output ./models` "
        "or pass `--models-dir <path>`.");
}

std::filesystem::path discover_default_soundfont(const std::filesystem::path& models_dir_override) {
    try {
        const auto mdir = discover_models_dir(models_dir_override);
        const auto manifest_path = mdir / "manifest.json";
        if (std::filesystem::is_regular_file(manifest_path)) {
            std::ifstream ifs(manifest_path);
            const auto j = nlohmann::json::parse(ifs);
            if (j.contains("files") && j["files"].contains("soundfont")) {
                const auto sf = mdir / j["files"]["soundfont"].at("path").get<std::string>();
                if (std::filesystem::is_regular_file(sf)) return sf;
            }
        }
        const auto fallback = mdir / "soundfonts" / "default_gm.sf2";
        if (std::filesystem::is_regular_file(fallback)) return fallback;
    } catch (...) {
    }
    return {};
}

PipelineSession::PipelineSession() {
    stem_rms_db.fill(-120.0f);
    init_track_defaults();
}

void PipelineSession::init_track_defaults(const TrackCleanupParams& base_cleanup) {
    for (int s = 0; s < kNumStems; ++s) {
        track_cleanup[static_cast<size_t>(s)]      = base_cleanup;
        track_gm_programs[static_cast<size_t>(s)]  = kStemRouting[static_cast<size_t>(s)].gm_program;
        track_force_active[static_cast<size_t>(s)] = false;
    }
}

const std::vector<MidiTrackData>& PipelineSession::recompute_tracks(const TrackCleanupParams& uniform_params) {
    for (int s = 0; s < kNumStems; ++s) {
        track_cleanup[static_cast<size_t>(s)] = uniform_params;
    }
    return recompute_tracks();
}

const std::vector<MidiTrackData>& PipelineSession::recompute_tracks() {
    std::array<std::vector<NoteEvent>, kNumStems>      prelim_notes;
    std::array<std::vector<PitchBendPoint>, kNumStems> bends_by_stem;

    bool any_debleed = false;
    float debleed_margin_sum = 0.0f;
    int debleed_count = 0;

    for (int s = 0; s < kNumStems; ++s) {
        const auto& tparams = track_cleanup[static_cast<size_t>(s)];
        const float rms     = stem_rms_db[static_cast<size_t>(s)];
        const auto& rtx     = raw_transcriptions[static_cast<size_t>(s)];
        const auto& ov      = overlays[static_cast<size_t>(s)];
        const bool  forced  = track_force_active[static_cast<size_t>(s)] || !ov.locked_notes.empty();

        if (tparams.debleed_enabled) {
            any_debleed = true;
            debleed_margin_sum += tparams.debleed_margin_db;
            ++debleed_count;
        }

        if (rtx.has_value() && (forced || rms >= tparams.energy_gate_db)) {
            std::tie(prelim_notes[static_cast<size_t>(s)], bends_by_stem[static_cast<size_t>(s)]) =
                resolve_track_notes(*rtx, tparams, beat_grid, &ov, &stems_audio[static_cast<size_t>(s)]);
        } else if (!ov.locked_notes.empty()) {
            for (const auto& [uid, n] : ov.locked_notes) {
                prelim_notes[static_cast<size_t>(s)].push_back(n);
            }
            std::sort(
                prelim_notes[static_cast<size_t>(s)].begin(),
                prelim_notes[static_cast<size_t>(s)].end(),
                [](const NoteEvent& a, const NoteEvent& b) {
                    if (a.onset_sec != b.onset_sec) return a.onset_sec < b.onset_sec;
                    return a.pitch < b.pitch;
                });
            if (ov.pitch_bends_override.has_value()) {
                bends_by_stem[static_cast<size_t>(s)] = *ov.pitch_bends_override;
            }
        }
    }

    std::array<std::vector<NoteEvent>, kNumStems> resolved_notes = prelim_notes;
    if (any_debleed) {
        const float avg_margin = debleed_count > 0 ? (debleed_margin_sum / static_cast<float>(debleed_count)) : 12.0f;
        const auto debleeded   = suppress_cross_stem_bleed(prelim_notes, stems_audio, avg_margin);
        for (int s = 0; s < kNumStems; ++s) {
            if (track_cleanup[static_cast<size_t>(s)].debleed_enabled) {
                resolved_notes[static_cast<size_t>(s)] = debleeded[static_cast<size_t>(s)];
            }
        }
    }

    tracks.clear();
    tracks.reserve(kNumStems);
    for (int s = 0; s < kNumStems; ++s) {
        const auto  sk      = static_cast<StemKind>(s);
        const auto& spec    = stem_spec(sk);
        const auto& tparams = track_cleanup[static_cast<size_t>(s)];
        const float rms     = stem_rms_db[static_cast<size_t>(s)];
        const bool  forced  = track_force_active[static_cast<size_t>(s)] || !overlays[static_cast<size_t>(s)].locked_notes.empty();
        const bool  gated   = !forced && ((rms < tparams.energy_gate_db) || (std::string(spec.default_backend) == "none"));

        MidiTrackData td;
        td.stem                       = sk;
        td.name                       = spec.display_name;
        td.midi_channel               = spec.midi_channel;
        td.gm_program                 = std::clamp(track_gm_programs[static_cast<size_t>(s)], 0, 127);
        td.notes                      = resolved_notes[static_cast<size_t>(s)];
        td.pitch_bends                = bends_by_stem[static_cast<size_t>(s)];
        if (raw_transcriptions[static_cast<size_t>(s)].has_value()) {
            td.sustains = raw_transcriptions[static_cast<size_t>(s)]->sustains;
        }
        td.pitch_bend_range_semitones = spec.pitch_bend_range_semitones;
        td.rms_db                     = std::round(rms * 100.0f) / 100.0f;
        td.gated                      = gated;
        tracks.push_back(std::move(td));
    }
    return tracks;
}

void PipelineSession::export_midi(const std::filesystem::path& output_path) const {
    write_smf_type1(output_path, beat_grid, tracks);
}

std::vector<std::filesystem::path> PipelineSession::export_stems(
    const std::filesystem::path& out_dir,
    bool                         include_gated) const {
    std::filesystem::create_directories(out_dir);
    std::vector<std::filesystem::path> written;
    for (int s = 0; s < kNumStems; ++s) {
        if (!include_gated && s < static_cast<int>(tracks.size()) && tracks[static_cast<size_t>(s)].gated) {
            continue;
        }
        const auto& buf = stems_audio[static_cast<size_t>(s)];
        if (buf.empty()) continue;
        std::ostringstream fn;
        fn << std::setw(2) << std::setfill('0') << s << "_" << kStemRouting[static_cast<size_t>(s)].slug << ".wav";
        const auto dst = out_dir / fn.str();
        save_wav_file(dst, buf);
        written.push_back(dst);
    }
    return written;
}

void PipelineSession::save_summary_json(const std::filesystem::path& json_path) const {
    if (json_path.has_parent_path()) {
        std::filesystem::create_directories(json_path.parent_path());
    }
    nlohmann::json j;
    j["source"]         = source_path.empty() ? nullptr : nlohmann::json(source_path.string());
    j["gpu_device"]     = gpu_device_name;
    j["vulkan_enabled"] = used_vulkan;
    j["sample_rate"]    = sample_rate;
    j["duration_sec"]   = std::round(duration_sec * 1000.0) / 1000.0;
    j["median_bpm"]     = beat_grid.median_bpm;
    j["time_signature"] = std::to_string(beat_grid.beats_per_bar) + "/" + std::to_string(beat_grid.beat_unit);
    j["num_beats"]      = beat_grid.beats_sec.size();
    j["num_downbeats"]  = beat_grid.downbeats_sec.size();

    nlohmann::json t_map = nlohmann::json::object();
    for (const auto& [k, v] : timings_sec) {
        t_map[k] = std::round(v * 10000.0) / 10000.0;
    }
    j["timings_sec"] = t_map;

    nlohmann::json trks = nlohmann::json::array();
    for (const auto& t : tracks) {
        trks.push_back({
            {"stem", kStemRouting[static_cast<size_t>(t.stem)].slug},
            {"name", t.name},
            {"midi_channel_1idx", t.midi_channel + 1},
            {"gm_program_1idx", t.gm_program + 1},
            {"rms_db", t.rms_db},
            {"gated", t.gated},
            {"note_count", t.notes.size()},
            {"pitch_bend_points", t.pitch_bends.size()},
        });
    }
    j["tracks"] = trks;

    std::ofstream ofs(json_path);
    ofs << j.dump(2) << "\n";
}

MidifierPipeline::MidifierPipeline(const PipelineConfig& cfg) : cfg_(cfg) {
    models_dir_ = discover_models_dir(cfg_.models_dir);
    std::ifstream ifs(models_dir_ / "manifest.json");
    if (!ifs) {
        throw std::runtime_error("Failed to open " + (models_dir_ / "manifest.json").string());
    }
    const auto manifest = nlohmann::json::parse(ifs);
    const auto& files   = manifest.at("files");

    engine_ = std::make_unique<VulkanEngine>(cfg_.vulkan_device, cfg_.force_cpu);

    const auto sep_path  = models_dir_ / files.at("separator").at("path").get<std::string>();
    const auto beat_path = models_dir_ / files.at("beat_tracker").at("path").get<std::string>();
    const auto bp_path   = models_dir_ / files.at("pitched_amt").at("path").get<std::string>();
    const auto ad_path   = models_dir_ / files.at("drum_amt").at("path").get<std::string>();

    separator_    = std::make_unique<DeFormerSeparator>(*engine_, sep_path);
    beat_tracker_ = std::make_unique<BeatThisTracker>(*engine_, beat_path);
    pitched_amt_  = std::make_unique<BasicPitchBackend>(*engine_, bp_path);
    drum_amt_     = std::make_unique<AdtofBackend>(*engine_, ad_path);
}

RawTrackTranscription MidifierPipeline::transcribe_single_stem(
    const StereoBuffer&       stem_audio,
    StemKind                  stem,
    const TrackCleanupParams& params) {
    IAmtBackend* backend = (stem == StemKind::Drums) ? drum_amt_.get() : pitched_amt_.get();
    return backend->transcribe(stem_audio, stem, params.onset_threshold, params.frame_threshold);
}

PipelineSession MidifierPipeline::run_buffer(
    const StereoBuffer&          audio,
    const std::filesystem::path& source_label,
    PipelineProgressCallback     progress_cb) {
    const auto t_total = std::chrono::steady_clock::now();

    auto report = [&](float p, const std::string& msg) {
        if (progress_cb) progress_cb(p, msg);
    };

    PipelineSession sess;
    sess.source_path     = source_label;
    sess.gpu_device_name = engine_->device_name();
    sess.used_vulkan     = engine_->is_vulkan();
    sess.dynamic_tempo   = cfg_.dynamic_tempo;
    sess.sample_rate     = audio.sample_rate;
    sess.duration_sec    = audio.duration_sec();
    sess.init_track_defaults(cfg_.cleanup);

    report(0.05f, "Separating 12 stems on Vulkan (DeFormer-S)...");
    auto t0           = std::chrono::steady_clock::now();
    sess.stems_audio  = separator_->separate(audio);
    sess.timings_sec["separation"] = elapsed_sec(t0);

    report(0.45f, "Tracking beats & downbeats (beat_this)...");
    t0             = std::chrono::steady_clock::now();
    sess.beat_grid = beat_tracker_->track(audio, cfg_.dynamic_tempo);
    sess.timings_sec["beat_tracking"] = elapsed_sec(t0);

    for (int s = 0; s < kNumStems; ++s) {
        sess.stem_rms_db[static_cast<size_t>(s)] = compute_rms_db(sess.stems_audio[static_cast<size_t>(s)]);
    }

    t0 = std::chrono::steady_clock::now();
    std::vector<int> active_stems;
    for (int s = 0; s < kNumStems; ++s) {
        const auto& spec = stem_spec(static_cast<StemKind>(s));
        if (std::string(spec.default_backend) == "none") continue;
        if (sess.stem_rms_db[static_cast<size_t>(s)] < cfg_.cleanup.energy_gate_db) continue;
        active_stems.push_back(s);
    }

    for (size_t idx = 0; idx < active_stems.size(); ++idx) {
        const int  s    = active_stems[idx];
        const auto sk   = static_cast<StemKind>(s);
        const auto& spec = stem_spec(sk);
        const float p = 0.58f + 0.36f * (static_cast<float>(idx) / static_cast<float>(std::max<size_t>(1, active_stems.size())));
        report(p, std::string("Transcribing ") + spec.display_name + "...");
        sess.raw_transcriptions[static_cast<size_t>(s)] =
            transcribe_single_stem(sess.stems_audio[static_cast<size_t>(s)], sk, cfg_.cleanup);
    }
    sess.timings_sec["amt_transcription"] = elapsed_sec(t0);

    report(0.96f, "Post-processing, de-bleeding & soft quantizing...");
    t0 = std::chrono::steady_clock::now();
    sess.recompute_tracks(cfg_.cleanup);
    sess.timings_sec["postprocess"] = elapsed_sec(t0);
    sess.timings_sec["total"]       = elapsed_sec(t_total);
    report(1.00f, "Transcription complete.");
    return sess;
}

PipelineSession MidifierPipeline::run_file(
    const std::filesystem::path& input_audio_path,
    PipelineProgressCallback     progress_cb) {
    if (progress_cb) progress_cb(0.01f, "Decoding audio file...");
    const auto t0    = std::chrono::steady_clock::now();
    StereoBuffer wav = load_audio_file(input_audio_path, 44100);
    const double dec = elapsed_sec(t0);
    auto sess        = run_buffer(wav, input_audio_path, std::move(progress_cb));
    sess.timings_sec["audio_decode"] = dec;
    sess.timings_sec["total"] += dec;
    return sess;
}

} // namespace midifier
