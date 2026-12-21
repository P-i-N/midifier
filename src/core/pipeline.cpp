#include "core/pipeline.hpp"
#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/htdemucs.hpp"
#include "core/midi_io.hpp"
#include "core/muscriptor.hpp"
#include "core/postprocess.hpp"
#include "core/some_amt.hpp"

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
        track_amt_model[static_cast<size_t>(s)]    = AmtModelKind::Auto;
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
        const auto& sil = stem_silence_regions[static_cast<size_t>(s)];
        if (sil.empty()) {
            save_wav_file(dst, buf);
        } else {
            save_wav_file(dst, apply_silence_regions(buf, sil));
        }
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
        const auto sidx = static_cast<size_t>(t.stem);
        const std::string backend_used = raw_transcriptions[sidx].has_value()
                                             ? raw_transcriptions[sidx]->backend_id
                                             : std::string{};
        trks.push_back({
            {"stem", kStemRouting[sidx].slug},
            {"name", t.name},
            {"amt_model", amt_model_slug(track_amt_model[sidx])},
            {"amt_backend", backend_used},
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

MidifierPipeline::MidifierPipeline(
    const PipelineConfig&            cfg,
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback init_cb)
    : cfg_(cfg) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    };
    auto emit_init = [&](float frac, const std::string& det, bool log_ev = false) {
        if (init_cb) {
            init_cb(PipelineProgressUpdate{frac * 0.04f, frac, 0, "Initializing Vulkan GPU Models", det, log_ev});
        }
    };

    check_cancel();
    emit_init(0.10f, "Locating offline GGUF model manifest...");
    models_dir_ = discover_models_dir(cfg_.models_dir);
    std::ifstream ifs(models_dir_ / "manifest.json");
    if (!ifs) {
        throw std::runtime_error("Failed to open " + (models_dir_ / "manifest.json").string());
    }
    const auto manifest = nlohmann::json::parse(ifs);
    const auto& files   = manifest.at("files");

    emit_init(0.20f, "Creating ggml-vulkan compute device...");
    engine_ = std::make_unique<VulkanEngine>(cfg_.vulkan_device, cfg_.force_cpu);
    emit_init(0.25f, "Compute device ready: " + engine_->device_name(), true);

    sep_model_path_  = models_dir_ / files.at("separator").at("path").get<std::string>();
    if (files.contains("fast_separator") && files["fast_separator"].contains("path")) {
        const auto fp = models_dir_ / files["fast_separator"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(fp)) {
            fast_sep_model_path_ = fp;
        }
    }
    if (fast_sep_model_path_.empty() && std::filesystem::is_regular_file(models_dir_ / "htdemucs-6s-f16.gguf")) {
        fast_sep_model_path_ = models_dir_ / "htdemucs-6s-f16.gguf";
    }
    beat_model_path_ = models_dir_ / files.at("beat_tracker").at("path").get<std::string>();
    bp_model_path_   = models_dir_ / files.at("pitched_amt").at("path").get<std::string>();
    ad_model_path_   = models_dir_ / files.at("drum_amt").at("path").get<std::string>();
    if (files.contains("muscriptor_amt") && files["muscriptor_amt"].contains("path")) {
        const auto mp = models_dir_ / files["muscriptor_amt"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(mp)) {
            muscriptor_model_path_ = mp;
        }
    }
    if (muscriptor_model_path_.empty()) {
        for (const char* cand : {"muscriptor-large-q8_0.gguf", "muscriptor-large-f16.gguf",
                                 "muscriptor-medium-q8_0.gguf", "muscriptor-medium-f16.gguf",
                                 "muscriptor-small-q8_0.gguf", "muscriptor-small-f16.gguf"}) {
            if (std::filesystem::is_regular_file(models_dir_ / cand)) {
                muscriptor_model_path_ = models_dir_ / cand;
                break;
            }
        }
    }
    if (files.contains("vocal_amt") && files["vocal_amt"].contains("path")) {
        const auto vp = models_dir_ / files["vocal_amt"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(vp)) {
            some_model_path_ = vp;
        }
    }
    if (some_model_path_.empty() && std::filesystem::is_regular_file(models_dir_ / "some-vocal-f16.gguf")) {
        some_model_path_ = models_dir_ / "some-vocal-f16.gguf";
    }

    emit_init(1.00f, "Vulkan compute device ready: " + engine_->device_name(), true);
}

void MidifierPipeline::ensure_beat_tracker(
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb) {
    if (beat_tracker_) return;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
    if (cb) {
        cb(PipelineProgressUpdate{0.05f, 0.3f, 0, "Loading Beat Tracker", "Uploading beat_this weights to GPU VRAM...", false});
    }
    beat_tracker_ = std::make_unique<BeatThisTracker>(*engine_, beat_model_path_);
    if (cb) {
        cb(PipelineProgressUpdate{0.10f, 1.0f, 0, "Beat Tracker Ready", "Loaded beat_this on " + engine_->device_name(), true});
    }
}

void MidifierPipeline::ensure_separator_kind(
    SeparatorKind                    kind,
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb) {
    const SeparatorKind want = (kind == SeparatorKind::HTDemucs6 && !fast_sep_model_path_.empty())
                                   ? SeparatorKind::HTDemucs6
                                   : SeparatorKind::DeFormer12;
    if (separator_ && loaded_sep_kind_ == want) return;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
    // Free heavy AMT & any previous separator VRAM before loading new separator
    muscriptor_amt_.reset();
    some_amt_.reset();
    separator_.reset();
    if (want == SeparatorKind::HTDemucs6) {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading Fast Separator (HTDemucs 6s)",
                                      "Uploading HTDemucs 6-stem weights to GPU VRAM...", false});
        }
        separator_       = std::make_unique<HTDemucsSeparator>(*engine_, fast_sep_model_path_);
        loaded_sep_kind_ = SeparatorKind::HTDemucs6;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "HTDemucs 6s Ready",
                                      "Loaded HTDemucs 6-stem on " + engine_->device_name(), true});
        }
    } else {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading Stem Separator",
                                      "Uploading DeFormer-S 12-stem weights to GPU VRAM...", false});
        }
        separator_       = std::make_unique<DeFormerSeparator>(*engine_, sep_model_path_);
        loaded_sep_kind_ = SeparatorKind::DeFormer12;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "Separator Ready",
                                      "Loaded DeFormer-S on " + engine_->device_name(), true});
        }
    }
}

void MidifierPipeline::ensure_separator(
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb) {
    ensure_separator_kind(cfg_.separator_kind, cancel_flag, cb);
}

std::array<StereoBuffer, kNumStems> MidifierPipeline::separate_with_configured_backend(
    const StereoBuffer&              audio,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    float                            prog_lo,
    float                            prog_hi,
    PipelineDetailedProgressCallback detailed_cb) {
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };
    const float span = std::max(0.01f, prog_hi - prog_lo);

    if (cfg_.separator_kind == SeparatorKind::Hybrid && !fast_sep_model_path_.empty()) {
        // Phase A: Fast HTDemucs 6-stem pre-pass (~10s for a 3-min song)
        // Extracts clean Drums/Bass/Vocals/Piano continuously across the song + gives exact per-window
        // guitar & other activity envelopes to dynamically gate/bypass DeFormer-S!
        ensure_separator_kind(SeparatorKind::HTDemucs6, cancel_flag, detailed_cb);
        const auto t_ht0 = std::chrono::steady_clock::now();
        JobControl ht_ctl;
        ht_ctl.cancel_flag        = cancel_flag;
        ht_ctl.gpu_yield_ms       = gpu_yield_ms;
        ht_ctl.separation_overlap = std::min(cfg_.separation_overlap, 0.25f);
        ht_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            (void)hdr;
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.16f * c), c, 2, "Hybrid Pre-Pass (HTDemucs 6s Scan)", det, log_ev);
        };
        auto ht_stems = separator_->separate(audio, ht_ctl);
        const double ht_s = elapsed_sec(t_ht0);

        // Build per-window dynamic stem mask for DeFormer-S based on HTDemucs guitar & other RMS
        constexpr uint16_t kHtDirectMask  = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3); // Drums, Bass, Vocals, Piano
        constexpr uint16_t kGuitarSubMask = (1u << 4) | (1u << 5);                         // AcGuitar, EGuitar
        constexpr uint16_t kOtherSubMask  = (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);
        constexpr float    kActiveThreshDb = -50.0f;

        const uint16_t user_mask = (cfg_.stem_decode_mask & kStemMaskAll12)
                                       ? static_cast<uint16_t>(cfg_.stem_decode_mask & kStemMaskAll12)
                                       : kStemMaskDefault10;

        auto range_rms_db = [](const StereoBuffer& buf, double t0, double t1) -> float {
            if (buf.empty() || buf.sample_rate <= 0) return -120.0f;
            const size_t n  = buf.num_frames();
            const size_t i0 = std::min(n, static_cast<size_t>(std::max(0.0, std::floor(t0 * buf.sample_rate))));
            const size_t i1 = std::min(n, static_cast<size_t>(std::ceil(t1 * buf.sample_rate)));
            if (i1 <= i0) return -120.0f;
            double sum_sq = 0.0;
            for (size_t i = i0; i < i1; ++i) {
                const double l = buf.left[i];
                const double r = (i < buf.right.size()) ? buf.right[i] : l;
                sum_sq += l * l + r * r;
            }
            const double rms = std::sqrt(sum_sq / static_cast<double>(2 * (i1 - i0)));
            return (rms > 1e-6) ? static_cast<float>(20.0 * std::log10(rms)) : -120.0f;
        };

        auto win_mask_fn = [&](double t_start, double t_end, uint16_t base_mask) -> uint16_t {
            uint16_t m = 0;
            if ((base_mask & kGuitarSubMask) != 0 &&
                range_rms_db(ht_stems[static_cast<size_t>(StemKind::EGuitar)], t_start, t_end) >= kActiveThreshDb) {
                m |= static_cast<uint16_t>(base_mask & kGuitarSubMask);
            }
            if ((base_mask & kOtherSubMask) != 0 &&
                range_rms_db(ht_stems[static_cast<size_t>(StemKind::Keys)], t_start, t_end) >= kActiveThreshDb) {
                m |= static_cast<uint16_t>(base_mask & kOtherSubMask);
            }
            return m;
        };

        // Pre-count active vs bypassed 4.0s DeFormer windows so user sees exact savings immediately
        const int    seg_s     = 176400;
        const int    n_in      = std::max(seg_s, static_cast<int>(audio.num_frames()));
        const float  olap      = std::clamp(cfg_.separation_overlap, 0.10f, 0.50f);
        const int    olap_samp = std::clamp(static_cast<int>(std::lround(olap * static_cast<float>(seg_s))), 1, seg_s / 2);
        const int    hop       = std::max(1, seg_s - olap_samp);
        std::vector<int> starts;
        for (int s = 0; s <= n_in - seg_s; s += hop) starts.push_back(s);
        if (starts.empty() || starts.back() + seg_s < n_in) starts.push_back(n_in - seg_s);

        int active_wins = 0, bypassed_wins = 0, total_sub_stems = 0;
        for (int s : starts) {
            const double ts = static_cast<double>(s) / 44100.0;
            const double te = std::min(audio.duration_sec(), static_cast<double>(s + seg_s) / 44100.0);
            const uint16_t m = win_mask_fn(ts, te, user_mask);
            if (m == 0) {
                ++bypassed_wins;
            } else {
                ++active_wins;
                for (int k = 0; k < kNumStems; ++k) {
                    if (m & (1u << k)) ++total_sub_stems;
                }
            }
        }

        if (active_wins == 0) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "HTDemucs pre-pass (%.2fs): all %d windows handled by HTDemucs — DeFormer bypassed!",
                          ht_s, bypassed_wins);
            report(prog_hi, 1.0f, 2, "Hybrid Separation Complete", msg, true);
            for (int k = 0; k < kNumStems; ++k) {
                if ((user_mask & (1u << k)) == 0 || ((kHtDirectMask & (1u << k)) == 0)) {
                    ht_stems[static_cast<size_t>(k)].left.assign(audio.num_frames(), 0.0f);
                    ht_stems[static_cast<size_t>(k)].right.assign(audio.num_frames(), 0.0f);
                    ht_stems[static_cast<size_t>(k)].sample_rate = audio.sample_rate;
                }
            }
            return ht_stems;
        }

        {
            char msg[180];
            const float avg_s = static_cast<float>(total_sub_stems) / static_cast<float>(std::max(1, active_wins));
            std::snprintf(msg, sizeof(msg),
                          "HTDemucs pre-pass (%.2fs): %d/%zu windows need DeFormer (%d bypassed, avg %.1f sub-stems/win)",
                          ht_s, active_wins, starts.size(), bypassed_wins, avg_s);
            report(prog_lo + span * 0.17f, 0.0f, 2, "Hybrid Selective DeFormer-S", msg, true);
        }

        // Phase B: Selective DeFormer-S refinement ONLY on active windows & active sub-stems
        ensure_separator_kind(SeparatorKind::DeFormer12, cancel_flag, detailed_cb);
        JobControl df_ctl;
        df_ctl.cancel_flag             = cancel_flag;
        df_ctl.gpu_yield_ms            = gpu_yield_ms;
        df_ctl.separation_overlap      = cfg_.separation_overlap;
        df_ctl.stem_decode_mask        = user_mask;
        df_ctl.auto_prune_silent_stems = false;
        df_ctl.window_stem_mask_fn     = win_mask_fn;
        df_ctl.on_update               = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.18f + 0.82f * c), c, 2, hdr, det, log_ev);
        };
        auto df_stems = separator_->separate(audio, df_ctl);

        // Merge: HTDemucs continuous stems for Drums/Bass/Vocals/Piano + DeFormer sub-split stems for Guitar/Other
        for (int k = 0; k < 4; ++k) {
            const size_t idx = static_cast<size_t>(k);
            if (user_mask & (1u << k)) {
                df_stems[idx] = std::move(ht_stems[idx]);
            } else {
                df_stems[idx].sample_rate = audio.sample_rate;
                df_stems[idx].left.assign(audio.num_frames(), 0.0f);
                df_stems[idx].right.assign(audio.num_frames(), 0.0f);
            }
        }
        return df_stems;
    }

    ensure_separator(cancel_flag, detailed_cb);
    JobControl sep_ctl;
    sep_ctl.cancel_flag             = cancel_flag;
    sep_ctl.gpu_yield_ms            = gpu_yield_ms;
    sep_ctl.separation_overlap      = cfg_.separation_overlap;
    sep_ctl.stem_decode_mask        = cfg_.stem_decode_mask;
    sep_ctl.auto_prune_silent_stems = cfg_.auto_prune_silent_stems;
    sep_ctl.on_update               = [&](float sep_frac, const std::string& hdr, const std::string& det, bool log_ev) {
        const float c = std::clamp(sep_frac, 0.0f, 1.0f);
        report(prog_lo + span * c, c, 2, hdr, det, log_ev);
    };
    return separator_->separate(audio, sep_ctl);
}

AmtModelKind MidifierPipeline::resolve_amt_model(StemKind stem, AmtModelKind requested) const {
    if (stem == StemKind::Drums) {
        if (requested == AmtModelKind::Adtof) return AmtModelKind::Adtof;
        if (requested == AmtModelKind::MuScriptor && !muscriptor_model_path_.empty()) return AmtModelKind::MuScriptor;
        return !muscriptor_model_path_.empty() ? AmtModelKind::MuScriptor : AmtModelKind::Adtof;
    }

    // Pitched stems
    if (requested == AmtModelKind::BasicPitch) return AmtModelKind::BasicPitch;
    if (requested == AmtModelKind::SomeVocal && !some_model_path_.empty()) return AmtModelKind::SomeVocal;
    if (requested == AmtModelKind::MuScriptor && !muscriptor_model_path_.empty()) return AmtModelKind::MuScriptor;

    // Smart Auto routing:
    // - Vocals  -> OpenVPI SOME Vocal Conformer (vibrato/singing-oriented) if available, else Basic Pitch
    // - Strings -> Basic Pitch HCQT (excels on slow-attack / quiet sustained strings & expressive pitch bends)
    // - Other pitched stems -> MuScriptor-Large (with quiet-stem auto-normalization) if available, else Basic Pitch
    if (stem == StemKind::Vocals) {
        return !some_model_path_.empty() ? AmtModelKind::SomeVocal : AmtModelKind::BasicPitch;
    }
    if (stem == StemKind::Strings) {
        return AmtModelKind::BasicPitch;
    }
    return !muscriptor_model_path_.empty() ? AmtModelKind::MuScriptor : AmtModelKind::BasicPitch;
}

IAmtBackend* MidifierPipeline::ensure_amt_backend_for(
    StemKind                         stem,
    AmtModelKind                     requested,
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb,
    AmtModelKind*                    out_resolved) {
    const AmtModelKind resolved = resolve_amt_model(stem, requested);
    if (out_resolved) *out_resolved = resolved;

    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();

    switch (resolved) {
        case AmtModelKind::MuScriptor:
            if (!muscriptor_amt_) {
                // Free separator VRAM before loading MuScriptor-Large (1.4B) to guarantee zero GTT spill
                separator_.reset();
                if (cb) {
                    cb(PipelineProgressUpdate{0.04f, 0.35f, 0, "Loading MuScriptor-Large (1.4B)",
                                              "Uploading " + muscriptor_model_path_.filename().string() + " to Vulkan VRAM...", false});
                }
                muscriptor_amt_ = std::make_unique<MuScriptorBackend>(*engine_, muscriptor_model_path_);
                if (cb) {
                    cb(PipelineProgressUpdate{0.09f, 1.0f, 0, "MuScriptor-Large Ready",
                                              "Loaded " + muscriptor_model_path_.filename().string() + " on " + engine_->device_name(), true});
                }
            }
            return muscriptor_amt_.get();

        case AmtModelKind::SomeVocal:
            if (!some_amt_) {
                if (cb) {
                    cb(PipelineProgressUpdate{0.04f, 0.40f, 0, "Loading OpenVPI SOME (Vocal)",
                                              "Uploading " + some_model_path_.filename().string() + " to Vulkan VRAM...", false});
                }
                some_amt_ = std::make_unique<SomeVocalBackend>(*engine_, some_model_path_);
                if (cb) {
                    cb(PipelineProgressUpdate{0.09f, 1.0f, 0, "SOME Vocal Ready",
                                              "Loaded OpenVPI SOME on " + engine_->device_name(), true});
                }
            }
            return some_amt_.get();

        case AmtModelKind::Adtof:
            if (!drum_amt_) {
                if (cb) {
                    cb(PipelineProgressUpdate{0.04f, 0.40f, 0, "Loading ADTOF (Drums)",
                                              "Uploading ADTOF drum transcription weights...", false});
                }
                drum_amt_ = std::make_unique<AdtofBackend>(*engine_, ad_model_path_);
                if (cb) {
                    cb(PipelineProgressUpdate{0.08f, 1.0f, 0, "ADTOF Ready",
                                              "Loaded ADTOF on " + engine_->device_name(), true});
                }
            }
            return drum_amt_.get();

        case AmtModelKind::BasicPitch:
        case AmtModelKind::Auto:
        default:
            if (!pitched_amt_) {
                if (cb) {
                    cb(PipelineProgressUpdate{0.04f, 0.40f, 0, "Loading Basic Pitch",
                                              "Uploading Basic Pitch HCQT weights...", false});
                }
                pitched_amt_ = std::make_unique<BasicPitchBackend>(*engine_, bp_model_path_);
                if (cb) {
                    cb(PipelineProgressUpdate{0.08f, 1.0f, 0, "Basic Pitch Ready",
                                              "Loaded Basic Pitch on " + engine_->device_name(), true});
                }
            }
            return pitched_amt_.get();
    }
}

void MidifierPipeline::ensure_amt_backends(
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb) {
    // Keep compatibility helper for warm-loading default backend
    ensure_amt_backend_for(StemKind::Piano, AmtModelKind::Auto, cancel_flag, std::move(cb));
}

RawTrackTranscription MidifierPipeline::transcribe_single_stem(
    const StereoBuffer&              stem_audio,
    StemKind                         stem,
    const TrackCleanupParams&        params,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb,
    AmtModelKind                     model_override) {
    IAmtBackend* backend = ensure_amt_backend_for(stem, model_override, cancel_flag, detailed_cb);
    JobControl ctl;
    ctl.cancel_flag  = cancel_flag;
    ctl.gpu_yield_ms = gpu_yield_ms;
    if (detailed_cb) {
        ctl.on_update = [&](float sub_p, const std::string& hdr, const std::string& det, bool log_ev) {
            detailed_cb(PipelineProgressUpdate{sub_p, sub_p, 4, hdr, det, log_ev});
        };
    }
    return backend->transcribe(stem_audio, stem, params.onset_threshold, params.frame_threshold, ctl);
}

PipelineSession MidifierPipeline::analyze_audio_file(
    const std::filesystem::path&     input_audio_path,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    const auto t_total = std::chrono::steady_clock::now();
    const std::string fname = input_audio_path.filename().string();

    report(0.08f, 0.25f, 1, "Decoding Audio", "Decoding & resampling " + fname + " to 44.1 kHz stereo...");
    const auto t_dec = std::chrono::steady_clock::now();
    StereoBuffer wav = load_audio_file(input_audio_path, 44100);
    const double dec_s = elapsed_sec(t_dec);
    {
        char dmsg[144];
        std::snprintf(dmsg, sizeof(dmsg), "Decoded %s (%.1fs @ %d Hz)", fname.c_str(), wav.duration_sec(), wav.sample_rate);
        report(0.25f, 1.0f, 1, "Audio Decoded", dmsg, true);
    }

    ensure_beat_tracker(cancel_flag, detailed_cb);
    check_cancel();

    report(0.35f, 0.0f, 3, "Measuring BPM & Metrum", "Analyzing beats and downbeats with beat_this...");
    const auto t_bt = std::chrono::steady_clock::now();
    JobControl beat_ctl;
    beat_ctl.cancel_flag  = cancel_flag;
    beat_ctl.gpu_yield_ms = gpu_yield_ms;
    beat_ctl.on_update    = [&](float b_frac, const std::string& hdr, const std::string& det, bool log_ev) {
        report(0.35f + 0.60f * std::clamp(b_frac, 0.0f, 1.0f), b_frac, 3, hdr, det, log_ev);
    };
    BeatGrid grid = beat_tracker_->track(wav, cfg_.dynamic_tempo, beat_ctl);
    const double bt_s = elapsed_sec(t_bt);

    PipelineSession sess;
    sess.workflow_stage    = WorkflowStage::BeatSetup;
    sess.source_path       = input_audio_path;
    sess.gpu_device_name   = engine_->device_name();
    sess.used_vulkan       = engine_->is_vulkan();
    sess.dynamic_tempo     = cfg_.dynamic_tempo;
    sess.sample_rate       = wav.sample_rate;
    sess.duration_sec      = wav.duration_sec();
    sess.song_start_sec    = 0.0;
    sess.song_end_sec      = wav.duration_sec();
    sess.source_audio      = std::move(wav);
    sess.initial_beat_grid = grid;
    sess.source_beat_grid  = grid;
    sess.beat_grid         = std::move(grid);
    sess.init_track_defaults(cfg_.cleanup);
    sess.track_amt_model = cfg_.track_amt_model;
    sess.timings_sec["audio_decode"]  = dec_s;
    sess.timings_sec["beat_tracking"] = bt_s;
    sess.timings_sec["stage1_total"]  = elapsed_sec(t_total);

    {
        char bmsg[160];
        std::snprintf(bmsg, sizeof(bmsg), "Detected %.1f BPM (%d/%d, %zu bars) in %.2fs",
                      sess.beat_grid.median_bpm, sess.beat_grid.beats_per_bar, sess.beat_grid.beat_unit,
                      sess.beat_grid.downbeats_sec.size(), bt_s);
        report(1.0f, 1.0f, 6, "Beat Grid Ready", bmsg, true);
    }
    return sess;
}

void MidifierPipeline::separate_stems(
    PipelineSession&                 session,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    if (session.source_audio.empty()) {
        throw std::runtime_error("Cannot separate stems: source audio buffer is empty.");
    }

    const double src_dur = session.source_audio.duration_sec();
    const double s0      = std::clamp(session.song_start_sec, 0.0, std::max(0.0, src_dur - 0.1));
    const double s1      = (session.song_end_sec > s0 + 0.1) ? std::min(session.song_end_sec, src_dur) : src_dur;
    session.song_start_sec = s0;
    session.song_end_sec   = s1;

    StereoBuffer trimmed = slice_stereo_buffer(session.source_audio, s0, s1);
    const char* sep_title = (cfg_.separator_kind == SeparatorKind::HTDemucs6 && !fast_sep_model_path_.empty())
                                ? "Decomposing Stems (HTDemucs 6s)"
                                : ((cfg_.separator_kind == SeparatorKind::Hybrid && !fast_sep_model_path_.empty())
                                       ? "Decomposing Stems (Hybrid HTDemucs -> DeFormer)"
                                       : "Decomposing Stems (DeFormer-S)");
    {
        char tmsg[128];
        std::snprintf(tmsg, sizeof(tmsg), "Trimmed range %.2fs -> %.2fs (%.1fs audio)", s0, s1, trimmed.duration_sec());
        report(0.06f, 0.0f, 2, sep_title, tmsg, true);
    }

    const auto t0 = std::chrono::steady_clock::now();
    session.stems_audio = separate_with_configured_backend(trimmed, cancel_flag, gpu_yield_ms, 0.06f, 0.96f, detailed_cb);
    const double sep_s  = elapsed_sec(t0);

    session.sample_rate  = trimmed.sample_rate;
    session.duration_sec = trimmed.duration_sec();
    session.beat_grid    = slice_beat_grid(session.source_beat_grid, s0, s1, session.dynamic_tempo);

    for (int s = 0; s < kNumStems; ++s) {
        const auto idx = static_cast<size_t>(s);
        session.stem_rms_db[idx] = compute_rms_db(session.stems_audio[idx]);
        session.raw_transcriptions[idx].reset();
        session.overlays[idx].clear();
        session.stem_silence_regions[idx].clear();
    }
    session.recompute_tracks();
    session.workflow_stage = WorkflowStage::StemsReady;
    session.timings_sec["separation"] = sep_s;

    int active_cnt = 0;
    for (const auto& t : session.tracks) {
        if (!t.gated) ++active_cnt;
    }
    char done_msg[128];
    std::snprintf(done_msg, sizeof(done_msg), "Separated %d active stems in %.2fs", active_cnt, sep_s);
    report(1.0f, 1.0f, 6, "Stems Ready", done_msg, true);
}

void MidifierPipeline::transcribe_stems(
    PipelineSession&                 session,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> active_stems;
    for (int s = 0; s < kNumStems; ++s) {
        const auto  idx  = static_cast<size_t>(s);
        const auto& spec = stem_spec(static_cast<StemKind>(s));
        if (std::string(spec.default_backend) == "none") continue;
        if (session.stems_audio[idx].empty()) continue;
        const bool forced = session.track_force_active[idx];
        if (!forced && session.stem_rms_db[idx] < session.track_cleanup[idx].energy_gate_db) continue;
        // Skip stems muted by the user during Stage 2 track review? Keep mute as monitor,
        // silence regions handle selective muting!
        active_stems.push_back(s);
    }

    {
        char gmsg[128];
        std::snprintf(gmsg, sizeof(gmsg), "Transcribing %zu active stems (with auto-quantization)", active_stems.size());
        report(0.10f, 0.0f, 4, "Transcribing to MIDI", gmsg, true);
    }

    for (size_t i = 0; i < active_stems.size(); ++i) {
        check_cancel();
        const int   s      = active_stems[i];
        const auto  idx    = static_cast<size_t>(s);
        const auto  sk     = static_cast<StemKind>(s);
        const auto& spec   = stem_spec(sk);
        const float base_s = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, active_stems.size()));
        const float span_s = 1.0f / static_cast<float>(std::max<size_t>(1, active_stems.size()));

        // Apply user's per-track silence regions before feeding audio into Basic Pitch / ADTOF
        const auto& sil = session.stem_silence_regions[idx];
        StereoBuffer eff_audio = sil.empty() ? session.stems_audio[idx]
                                             : apply_silence_regions(session.stems_audio[idx], sil);
        const float eff_rms = compute_rms_db(eff_audio);
        if (eff_rms < -90.0f) {
            session.raw_transcriptions[idx].reset();
            report(0.10f + 0.85f * (base_s + span_s), base_s + span_s, 4,
                   std::string("Skipped ") + spec.display_name,
                   std::string(spec.display_name) + " fully silenced — skipped.", true);
            continue;
        }

        JobControl amt_ctl;
        amt_ctl.cancel_flag  = cancel_flag;
        amt_ctl.gpu_yield_ms = gpu_yield_ms;
        amt_ctl.on_update    = [&](float sub_f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float st_p = base_s + span_s * std::clamp(sub_f, 0.0f, 1.0f);
            report(0.10f + 0.85f * st_p, st_p, 4, hdr, det, log_ev);
        };

        AmtModelKind resolved_kind = AmtModelKind::Auto;
        IAmtBackend* backend       = ensure_amt_backend_for(sk, session.track_amt_model[idx], cancel_flag, detailed_cb, &resolved_kind);

        char hdr_buf[96];
        std::snprintf(hdr_buf, sizeof(hdr_buf), "Transcribing %zu / %zu: %s",
                      i + 1, active_stems.size(), spec.display_name);
        report(0.10f + 0.85f * base_s, base_s, 4, hdr_buf,
               std::string("Running ") + amt_model_display_name(resolved_kind) + " on Vulkan...");

        auto tx = backend->transcribe(
            eff_audio,
            sk,
            session.track_cleanup[idx].onset_threshold,
            session.track_cleanup[idx].frame_threshold,
            amt_ctl);

        char done_buf[144];
        std::snprintf(done_buf, sizeof(done_buf), "%s [%s]: %zu notes extracted",
                      spec.display_name, amt_model_display_name(resolved_kind), tx.notes.size());
        session.raw_transcriptions[idx] = std::move(tx);
        report(0.10f + 0.85f * (base_s + span_s), base_s + span_s, 4, hdr_buf, done_buf, true);
    }

    // Automatic quantization to the user's edited beat grid
    check_cancel();
    report(0.96f, 0.5f, 5, "Auto-Quantizing MIDI", "Snapping transcribed notes to edited beat & bar grid...");
    const auto t_pp = std::chrono::steady_clock::now();
    for (int s = 0; s < kNumStems; ++s) {
        auto& clean = session.track_cleanup[static_cast<size_t>(s)];
        if (clean.quantize_subdivision == "off") {
            clean.quantize_subdivision = "1/16";
        }
        if (clean.quantize_strength <= 0.01f) {
            clean.quantize_strength = 1.0f;
        }
    }
    session.recompute_tracks();
    session.workflow_stage = WorkflowStage::Transcribed;
    session.timings_sec["amt_transcription"] = elapsed_sec(t0);
    session.timings_sec["postprocess"]       = elapsed_sec(t_pp);

    size_t total_notes = 0;
    for (const auto& t : session.tracks) total_notes += t.notes.size();
    char fin_buf[128];
    std::snprintf(fin_buf, sizeof(fin_buf), "Transcribed & quantized %zu MIDI notes in %.2fs",
                  total_notes, elapsed_sec(t0));
    report(1.0f, 1.0f, 6, "MIDI Ready", fin_buf, true);
}

PipelineSession MidifierPipeline::run_buffer(
    const StereoBuffer&              audio,
    const std::filesystem::path&     source_label,
    PipelineProgressCallback         progress_cb,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    const auto t_total = std::chrono::steady_clock::now();

    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    };

    auto report = [&](float overall_p, float stage_p, int stage_idx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (progress_cb) {
            progress_cb(overall_p, det.empty() ? hdr : (hdr + " — " + det));
        }
        if (detailed_cb) {
            detailed_cb(PipelineProgressUpdate{overall_p, stage_p, stage_idx, hdr, det, log_ev});
        }
    };

    check_cancel();
    ensure_beat_tracker(cancel_flag, detailed_cb);

    PipelineSession sess;
    sess.workflow_stage  = WorkflowStage::Transcribed;
    sess.source_path     = source_label;
    sess.gpu_device_name = engine_->device_name();
    sess.used_vulkan     = engine_->is_vulkan();
    sess.dynamic_tempo   = cfg_.dynamic_tempo;
    sess.sample_rate     = audio.sample_rate;
    sess.duration_sec    = audio.duration_sec();
    sess.song_start_sec  = 0.0;
    sess.song_end_sec    = audio.duration_sec();
    sess.source_audio    = audio;
    sess.init_track_defaults(cfg_.cleanup);
    sess.track_amt_model = cfg_.track_amt_model;

    // Stage 2: Stem Separation (occupies ~85% of wall-clock compute -> map overall 0.04 .. 0.86)
    auto t0 = std::chrono::steady_clock::now();
    sess.stems_audio = separate_with_configured_backend(audio, cancel_flag, gpu_yield_ms, 0.04f, 0.86f, detailed_cb);
    sess.timings_sec["separation"] = elapsed_sec(t0);

    // Stage 3: Beat, Downbeat & Dynamic Tempo Tracking (0.86 .. 0.90)
    check_cancel();
    report(0.86f, 0.0f, 3, "Tracking Beats & Tempo Map (beat_this)", "Computing 128-bin Slaney Log-Mel spectrogram...");
    t0 = std::chrono::steady_clock::now();
    {
        JobControl beat_ctl;
        beat_ctl.cancel_flag  = cancel_flag;
        beat_ctl.gpu_yield_ms = gpu_yield_ms;
        beat_ctl.on_update    = [&](float b_frac, const std::string& hdr, const std::string& det, bool log_ev) {
            report(0.86f + 0.04f * std::clamp(b_frac, 0.0f, 1.0f), b_frac, 3, hdr, det, log_ev);
        };
        sess.beat_grid = beat_tracker_->track(audio, cfg_.dynamic_tempo, beat_ctl);
        sess.initial_beat_grid = sess.beat_grid;
        sess.source_beat_grid  = sess.beat_grid;
    }
    sess.timings_sec["beat_tracking"] = elapsed_sec(t0);
    {
        char bmsg[128];
        std::snprintf(bmsg, sizeof(bmsg), "Detected %.1f BPM (%d/%d, %zu beats, %zu downbeats)",
                      sess.beat_grid.median_bpm, sess.beat_grid.beats_per_bar, sess.beat_grid.beat_unit,
                      sess.beat_grid.beats_sec.size(), sess.beat_grid.downbeats_sec.size());
        report(0.90f, 1.0f, 3, "Beat & Tempo Grid Ready", bmsg, true);
    }

    for (int s = 0; s < kNumStems; ++s) {
        sess.stem_rms_db[static_cast<size_t>(s)] = compute_rms_db(sess.stems_audio[static_cast<size_t>(s)]);
    }

    // Stage 4: Per-Track Polyphonic, Vocal & Drum Transcription on Active Stems (0.90 .. 0.98)
    t0 = std::chrono::steady_clock::now();
    std::vector<int> active_stems;
    for (int s = 0; s < kNumStems; ++s) {
        const auto& spec = stem_spec(static_cast<StemKind>(s));
        if (std::string(spec.default_backend) == "none") continue;
        if (sess.stem_rms_db[static_cast<size_t>(s)] < cfg_.cleanup.energy_gate_db) continue;
        active_stems.push_back(s);
    }

    {
        char gmsg[128];
        std::snprintf(gmsg, sizeof(gmsg), "Energy gate (%.0f dBFS): %zu of 12 stems active for MIDI transcription",
                      cfg_.cleanup.energy_gate_db, active_stems.size());
        report(0.905f, 0.0f, 4, "Transcribing Active Stems to MIDI", gmsg, true);
    }

    for (size_t idx = 0; idx < active_stems.size(); ++idx) {
        check_cancel();
        const int   s    = active_stems[idx];
        const auto  sk   = static_cast<StemKind>(s);
        const auto& spec = stem_spec(sk);
        const float base_s = static_cast<float>(idx) / static_cast<float>(std::max<size_t>(1, active_stems.size()));
        const float span_s = 1.0f / static_cast<float>(std::max<size_t>(1, active_stems.size()));

        JobControl amt_ctl;
        amt_ctl.cancel_flag  = cancel_flag;
        amt_ctl.gpu_yield_ms = gpu_yield_ms;
        amt_ctl.on_update    = [&](float sub_f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float st_p = base_s + span_s * std::clamp(sub_f, 0.0f, 1.0f);
            report(0.905f + 0.075f * st_p, st_p, 4, hdr, det, log_ev);
        };

        AmtModelKind resolved_kind = AmtModelKind::Auto;
        IAmtBackend* backend = ensure_amt_backend_for(
            sk, sess.track_amt_model[static_cast<size_t>(s)], cancel_flag, detailed_cb, &resolved_kind);

        char hdr_buf[96];
        std::snprintf(hdr_buf, sizeof(hdr_buf), "Transcribing Stem %zu / %zu: %s",
                      idx + 1, active_stems.size(), spec.display_name);
        report(0.905f + 0.075f * base_s, base_s, 4, hdr_buf,
               std::string("Running ") + amt_model_display_name(resolved_kind) + " on Vulkan...");

        auto tx = backend->transcribe(
            sess.stems_audio[static_cast<size_t>(s)],
            sk,
            cfg_.cleanup.onset_threshold,
            cfg_.cleanup.frame_threshold,
            amt_ctl);

        char done_buf[160];
        std::snprintf(done_buf, sizeof(done_buf), "%s [%s] (%+.1f dB): %zu raw notes%s",
                      spec.display_name, amt_model_display_name(resolved_kind),
                      sess.stem_rms_db[static_cast<size_t>(s)], tx.notes.size(),
                      tx.pitch_bends.empty() ? "" : ", continuous pitch-bend extracted");
        sess.raw_transcriptions[static_cast<size_t>(s)] = std::move(tx);
        report(0.905f + 0.075f * (base_s + span_s), base_s + span_s, 4, hdr_buf, done_buf, true);
    }
    sess.timings_sec["amt_transcription"] = elapsed_sec(t0);

    // Stage 5: Cross-Stem De-Bleed & Soft Quantize (0.98 .. 1.00)
    check_cancel();
    report(0.985f, 0.5f, 5, "Post-Processing & Soft Quantizing", "Suppressing sibling harmonic bleed & snapping to beat_this grid...");
    t0 = std::chrono::steady_clock::now();
    sess.recompute_tracks(cfg_.cleanup);
    sess.timings_sec["postprocess"] = elapsed_sec(t0);
    sess.timings_sec["total"]       = elapsed_sec(t_total);
    report(1.00f, 1.0f, 6, "Transcription Complete", "Ready for playback and interactive Piano Roll editing.", true);
    return sess;
}

PipelineSession MidifierPipeline::run_file(
    const std::filesystem::path&     input_audio_path,
    PipelineProgressCallback         progress_cb,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        throw PipelineCancelledException();
    }
    const std::string fname = input_audio_path.filename().string();
    if (progress_cb) progress_cb(0.02f, "Decoding audio file " + fname + "...");
    if (detailed_cb) {
        detailed_cb(PipelineProgressUpdate{
            0.02f, 0.25f, 1, "Decoding Audio File", "Decoding & resampling " + fname + " to 44.1 kHz stereo...", false});
    }
    const auto t0    = std::chrono::steady_clock::now();
    StereoBuffer wav = load_audio_file(input_audio_path, 44100);
    const double dec = elapsed_sec(t0);
    if (detailed_cb) {
        char dmsg[144];
        std::snprintf(dmsg, sizeof(dmsg), "Decoded %s (%.1fs, %zu stereo frames @ %d Hz)",
                      fname.c_str(), wav.duration_sec(), wav.num_frames(), wav.sample_rate);
        detailed_cb(PipelineProgressUpdate{0.038f, 1.0f, 1, "Audio Decoded", dmsg, true});
    }
    auto sess = run_buffer(wav, input_audio_path, std::move(progress_cb), cancel_flag, gpu_yield_ms, std::move(detailed_cb));
    sess.timings_sec["audio_decode"] = dec;
    sess.timings_sec["total"] += dec;
    return sess;
}

} // namespace midifier
