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

const std::vector<MidiTrackData>& PipelineSession::recompute_tracks(const TrackCleanupParams& params) {
    std::array<std::vector<NoteEvent>, kNumStems>      prelim_notes;
    std::array<std::vector<PitchBendPoint>, kNumStems> bends_by_stem;

    for (int s = 0; s < kNumStems; ++s) {
        const float rms  = stem_rms_db[static_cast<size_t>(s)];
        const auto& rtx  = raw_transcriptions[static_cast<size_t>(s)];
        if (!rtx.has_value() || rms < params.energy_gate_db) {
            continue;
        }
        std::tie(prelim_notes[static_cast<size_t>(s)], bends_by_stem[static_cast<size_t>(s)]) =
            resolve_track_notes(*rtx, params, beat_grid, &overlays[static_cast<size_t>(s)]);
    }

    const auto resolved_notes = params.debleed_enabled
        ? suppress_cross_stem_bleed(prelim_notes, stems_audio, params.debleed_margin_db)
        : prelim_notes;

    tracks.clear();
    tracks.reserve(kNumStems);
    for (int s = 0; s < kNumStems; ++s) {
        const auto  sk   = static_cast<StemKind>(s);
        const auto& spec = stem_spec(sk);
        const float rms  = stem_rms_db[static_cast<size_t>(s)];
        const bool gated = (rms < params.energy_gate_db) || (std::string(spec.default_backend) == "none");

        MidiTrackData td;
        td.stem                       = sk;
        td.name                       = spec.display_name;
        td.midi_channel               = spec.midi_channel;
        td.gm_program                 = spec.gm_program;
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

PipelineSession MidifierPipeline::run_buffer(const StereoBuffer& audio, const std::filesystem::path& source_label) {
    const auto t_total = std::chrono::steady_clock::now();

    PipelineSession sess;
    sess.source_path     = source_label;
    sess.gpu_device_name = engine_->device_name();
    sess.used_vulkan     = engine_->is_vulkan();
    sess.sample_rate     = audio.sample_rate;
    sess.duration_sec    = audio.duration_sec();

    auto t0           = std::chrono::steady_clock::now();
    sess.stems_audio  = separator_->separate(audio);
    sess.timings_sec["separation"] = elapsed_sec(t0);

    t0             = std::chrono::steady_clock::now();
    sess.beat_grid = beat_tracker_->track(audio, cfg_.dynamic_tempo);
    sess.timings_sec["beat_tracking"] = elapsed_sec(t0);

    for (int s = 0; s < kNumStems; ++s) {
        sess.stem_rms_db[static_cast<size_t>(s)] = compute_rms_db(sess.stems_audio[static_cast<size_t>(s)]);
    }

    t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < kNumStems; ++s) {
        const auto  sk   = static_cast<StemKind>(s);
        const auto& spec = stem_spec(sk);
        if (std::string(spec.default_backend) == "none") continue;
        if (sess.stem_rms_db[static_cast<size_t>(s)] < cfg_.cleanup.energy_gate_db) continue;

        IAmtBackend* backend = (sk == StemKind::Drums) ? drum_amt_.get() : pitched_amt_.get();
        sess.raw_transcriptions[static_cast<size_t>(s)] = backend->transcribe(
            sess.stems_audio[static_cast<size_t>(s)],
            sk,
            cfg_.cleanup.onset_threshold,
            cfg_.cleanup.frame_threshold);
    }
    sess.timings_sec["amt_transcription"] = elapsed_sec(t0);

    t0 = std::chrono::steady_clock::now();
    sess.recompute_tracks(cfg_.cleanup);
    sess.timings_sec["postprocess"] = elapsed_sec(t0);
    sess.timings_sec["total"]       = elapsed_sec(t_total);
    return sess;
}

PipelineSession MidifierPipeline::run_file(const std::filesystem::path& input_audio_path) {
    const auto t0    = std::chrono::steady_clock::now();
    StereoBuffer wav = load_audio_file(input_audio_path, 44100);
    const double dec = elapsed_sec(t0);
    auto sess        = run_buffer(wav, input_audio_path);
    sess.timings_sec["audio_decode"] = dec;
    sess.timings_sec["total"] += dec;
    return sess;
}

} // namespace midifier
