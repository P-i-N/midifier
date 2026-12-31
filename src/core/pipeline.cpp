#include "core/pipeline.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/htdemucs.hpp"
#include "core/model_setup.hpp"
#include "core/roformer.hpp"
#include "core/sections.hpp"
#include "core/stem_fission.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace stem {

namespace {

double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool has_manifest(const std::filesystem::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    if (std::filesystem::is_regular_file(dir / "manifest.json", ec) && !ec) {
        try {
            std::ifstream ifs(dir / "manifest.json", std::ios::binary);
            if (ifs) {
                const auto mj = nlohmann::json::parse(ifs);
                if (mj.is_object() && mj.contains("files") && mj["files"].is_object() && !mj["files"].empty()) {
                    return true;
                }
            }
        } catch (...) {
        }
    }
    return std::filesystem::is_regular_file(dir / "beat-this-final0-f16.gguf", ec) &&
           std::filesystem::is_regular_file(dir / "htdemucs-6s-f16.gguf", ec);
}

} // namespace

std::filesystem::path discover_models_dir(const std::filesystem::path& override_dir) {
    if (has_manifest(override_dir)) {
        return std::filesystem::weakly_canonical(override_dir);
    }
    if (const char* env_dir = std::getenv("STEM_MODELS_DIR"); env_dir && *env_dir) {
        std::filesystem::path p(env_dir);
        if (has_manifest(p)) return std::filesystem::weakly_canonical(p);
    }
    if (const char* env_dir = std::getenv("MIDIFIER_MODELS_DIR"); env_dir && *env_dir) {
        std::filesystem::path p(env_dir);
        if (has_manifest(p)) return std::filesystem::weakly_canonical(p);
    }

    // Check right next to the running executable first (`<exe_dir>/models`, then `<exe_dir>/../models`)
    const auto exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
        if (has_manifest(exe_dir / "models")) return std::filesystem::weakly_canonical(exe_dir / "models");
        if (exe_dir.has_parent_path() && has_manifest(exe_dir.parent_path() / "models")) {
            return std::filesystem::weakly_canonical(exe_dir.parent_path() / "models");
        }
    }

    std::filesystem::path cur = std::filesystem::current_path();
    for (int depth = 0; depth < 6; ++depth) {
        if (has_manifest(cur / "models")) return std::filesystem::weakly_canonical(cur / "models");
        if (!cur.has_parent_path() || cur.parent_path() == cur) break;
        cur = cur.parent_path();
    }

#ifdef _WIN32
    if (const char* home = std::getenv("USERPROFILE"); home && *home) {
        std::filesystem::path h(home);
        for (const auto& cand : {h / ".stem" / "models", h / "AppData" / "Local" / "stem" / "models"}) {
            if (has_manifest(cand)) return std::filesystem::weakly_canonical(cand);
        }
    }
#endif
    if (const char* home = std::getenv("HOME"); home && *home) {
        std::filesystem::path h(home);
        for (const auto& cand : {h / ".stem/models", h / ".local/share/stem/models",
                                 h / ".cache/stem/models", h / ".local/share/midifier/models"}) {
            if (has_manifest(cand)) return std::filesystem::weakly_canonical(cand);
        }
    }

    throw std::runtime_error(
        "Unable to locate offline AI models. Open Settings -> Models & Setup in Stem or pass --models-dir <dir>.");
}

StemSession::StemSession() {
    init_defaults();
}

void StemSession::init_defaults() {
    for (int s = 0; s < kNumStems; ++s) {
        stem_rms_db[static_cast<size_t>(s)] = -120.0f;
        track_mixer[static_cast<size_t>(s)] = StemMixerState{};
    }
}

void StemSession::set_vocals_dereverb_active(bool dry_active) {
    if (!has_dereverb_vocals()) return;
    const size_t vi = static_cast<size_t>(StemKind::Vocals);
    vocals_dereverbed = dry_active;
    stems_audio[vi]   = dry_active ? vocals_dereverb_audio : vocals_pre_dereverb_audio;
    stem_rms_db[vi]   = compute_rms_db(stems_audio[vi]);
    if (tempo_warp.enabled && !warp_map.empty()) {
        warped_stems_audio[vi] = warp_stereo_buffer(stems_audio[vi], warp_map);
    } else if (!warped_stems_audio[vi].empty()) {
        warped_stems_audio[vi] = {};
    }
}

bool StemSession::has_warped_stems() const {
    for (const auto& sb : warped_stems_audio) {
        if (!sb.empty()) return true;
    }
    return false;
}

const std::array<StereoBuffer, kNumStems>& StemSession::active_stems() const {
    return (tempo_warp.enabled && has_warped_stems()) ? warped_stems_audio : stems_audio;
}

const StereoBuffer& StemSession::active_trimmed_source() const {
    if (tempo_warp.enabled && !warped_trimmed_source.empty()) {
        return warped_trimmed_source;
    }
    return !trimmed_source_audio.empty() ? trimmed_source_audio : source_audio;
}

const BeatGrid& StemSession::active_beat_grid() const {
    if (tempo_warp.enabled && !warped_beat_grid.beats_sec.empty()) {
        return warped_beat_grid;
    }
    return beat_grid;
}

double StemSession::active_duration_sec() const {
    const auto& stems = active_stems();
    for (const auto& sb : stems) {
        if (!sb.empty()) return sb.duration_sec();
    }
    if (tempo_warp.enabled && !warped_trimmed_source.empty()) {
        return warped_trimmed_source.duration_sec();
    }
    if (!trimmed_source_audio.empty()) return trimmed_source_audio.duration_sec();
    return duration_sec;
}

void StemSession::rebuild_tempo_warp(
    const std::atomic<bool>*   cancel_flag,
    std::function<void(float)> progress_cb) {
    if (!tempo_warp.enabled) {
        warped_stems_audio    = {};
        warped_trimmed_source = {};
        warped_beat_grid      = {};
        warp_map              = {};
        if (progress_cb) progress_cb(1.0f);
        return;
    }

    double base_dur = duration_sec;
    for (const auto& sb : stems_audio) {
        if (!sb.empty()) {
            base_dur = sb.duration_sec();
            break;
        }
    }
    if (base_dur <= 0.05 && !trimmed_source_audio.empty()) {
        base_dur = trimmed_source_audio.duration_sec();
    }

    const double tgt = std::clamp(tempo_warp.target_bpm > 1.0 ? tempo_warp.target_bpm : beat_grid.median_bpm, 30.0, 300.0);
    tempo_warp.target_bpm = tgt;
    warp_map              = build_tempo_warp_map(beat_grid, tgt, base_dur);
    warped_beat_grid      = build_straightened_beat_grid(beat_grid, warp_map);

    bool any_stem = false;
    for (const auto& sb : stems_audio) {
        if (!sb.empty()) {
            any_stem = true;
            break;
        }
    }

    if (any_stem) {
        warped_stems_audio = warp_stems_phase_locked(stems_audio, warp_map, cancel_flag, [&](float f) {
            if (progress_cb) progress_cb(f * 0.85f);
        });
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            throw PipelineCancelledException();
        }
    }
    if (!trimmed_source_audio.empty()) {
        warped_trimmed_source = warp_stereo_buffer(trimmed_source_audio, warp_map, cancel_flag, [&](float f) {
            if (progress_cb) progress_cb(0.85f + 0.15f * f);
        });
    }
    if (progress_cb) progress_cb(1.0f);
}

void StemSession::analyze_harmony_and_sections() {
    const auto t0 = std::chrono::steady_clock::now();
    const auto& stems = active_stems();
    const auto& mix   = active_trimmed_source();
    const auto& bg    = active_beat_grid();

    HarmonicAnalysis ha = analyze_harmony_from_stems(stems, mix, bg);
    ha.sections         = detect_song_sections(stems, mix, bg);
    harmony             = std::move(ha);
    rebuild_chords_synth_audio();
    timings_sec["harmony_analysis"] = elapsed_sec(t0);
}

void StemSession::rebuild_chords_synth_audio() {
    if (!harmony.analyzed || harmony.chords.empty()) {
        chords_synth_audio = {};
        return;
    }
    const double dur = active_duration_sec();
    const int sr     = (sample_rate > 0) ? sample_rate : 44100;
    ChordSynthOptions opts;
    opts.waveform      = chords_mixer.waveform;
    opts.transpose_semi = 0; // Concert pitch matches active stems; master transpose shifts all tracks together!
    opts.beat_pulse    = true;
    opts.target_rms_db = -16.0f;
    chords_synth_audio = synthesize_chords_track(harmony, active_beat_grid(), dur, sr, opts);
}

void StemSession::export_mixdown(
    const std::filesystem::path& output_path,
    ExportPreset                 preset,
    ExportFormat                 fmt,
    double                       range_start_sec,
    double                       range_end_sec,
    bool                         bake_fx_and_key) const {
    const auto& stems = active_stems();
    // Map duck regions to warped timeline if tempo warp is active
    std::array<std::vector<DuckRegion>, kNumStems> eff_ducks = stem_duck_regions;
    if (tempo_warp.enabled && !warp_map.empty()) {
        for (int s = 0; s < kNumStems; ++s) {
            eff_ducks[static_cast<size_t>(s)] = warp_duck_regions(stem_duck_regions[static_cast<size_t>(s)], warp_map, true);
        }
    }
    StereoBuffer chords_tmp;
    const StereoBuffer* ch_ptr = nullptr;
    if (preset == ExportPreset::CustomMix && !chords_mixer.mute && harmony.analyzed && !harmony.chords.empty()) {
        if (!chords_synth_audio.empty()) {
            ch_ptr = &chords_synth_audio;
        } else {
            ChordSynthOptions copts;
            copts.waveform = chords_mixer.waveform;
            chords_tmp = synthesize_chords_track(harmony, active_beat_grid(), active_duration_sec(),
                                                 sample_rate > 0 ? sample_rate : 44100, copts);
            ch_ptr = &chords_tmp;
        }
    }
    StereoBuffer mix = render_studio_mixdown(
        stems, eff_ducks, track_mixer, master, preset,
        range_start_sec, range_end_sec, bake_fx_and_key, ch_ptr, &chords_mixer);
    if (mix.empty()) {
        throw std::runtime_error("Cannot export mixdown: no separated stem audio present.");
    }
    save_audio_file(output_path, mix, fmt);
}

std::vector<std::filesystem::path> StemSession::export_stems(
    const std::filesystem::path& out_dir,
    ExportFormat                 fmt,
    bool                         include_silent,
    bool                         bake_fx_and_key,
    double                       range_start_sec,
    double                       range_end_sec) const {
    std::filesystem::create_directories(out_dir);
    std::vector<std::filesystem::path> written;

    const auto& stems = active_stems();
    const char* ext   = export_format_extension(fmt);
    const float total_semi = master.transpose_semitones + master.fine_cents * 0.01f;
    const bool slice_range = (range_end_sec > range_start_sec + 0.05);

    bool any_solo = false;
    for (int s = 0; s < kNumStems; ++s) {
        if (track_mixer[static_cast<size_t>(s)].solo) {
            any_solo = true;
            break;
        }
    }

    std::vector<int> active_stems;
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        const auto& mx   = track_mixer[idx];
        if (mx.mute || (any_solo && !mx.solo)) continue;
        const auto& base = stems[idx];
        if (base.empty()) continue;
        if (!include_silent && stem_rms_db[idx] < -55.0f) continue;
        active_stems.push_back(s);
    }

    written.resize(active_stems.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(4) if (active_stems.size() > 1)
#endif
    for (int ai = 0; ai < static_cast<int>(active_stems.size()); ++ai) {
        const int    s   = active_stems[static_cast<size_t>(ai)];
        const size_t idx = static_cast<size_t>(s);
        const auto& mx   = track_mixer[idx];
        const auto& base = stems[idx];

        StereoBuffer out_buf = base;
        auto ducks = stem_duck_regions[idx];
        if (tempo_warp.enabled && !warp_map.empty()) {
            ducks = warp_duck_regions(ducks, warp_map, true);
        }
        if (!ducks.empty()) {
            out_buf = apply_duck_regions(out_buf, ducks);
        }

        if (bake_fx_and_key && mx.eq.enabled) {
            StereoEq3Band eq;
            eq.configure(static_cast<float>(out_buf.sample_rate), mx.eq);
            for (size_t i = 0; i < out_buf.num_frames(); ++i) {
                float l = out_buf.left[i];
                float r = (i < out_buf.right.size()) ? out_buf.right[i] : l;
                eq.process_sample(l, r);
                out_buf.left[i] = l;
                if (i < out_buf.right.size()) out_buf.right[i] = r;
            }
        }

        if (slice_range) {
            const double dur = out_buf.duration_sec();
            const double s0  = std::clamp(range_start_sec, 0.0, std::max(0.0, dur - 0.05));
            const double s1  = std::clamp(range_end_sec, s0 + 0.05, dur);
            out_buf = slice_stereo_buffer(out_buf, s0, s1);
        }

        if (bake_fx_and_key) {
            constexpr float kHalfPi = 1.5707963267948966f;
            const float p     = std::clamp(mx.pan, -1.0f, 1.0f);
            const float pan_l = (p <= 0.0f) ? 1.0f : std::cos(p * kHalfPi);
            const float pan_r = (p >= 0.0f) ? 1.0f : std::cos((-p) * kHalfPi);
            const float gain  = std::clamp(mx.gain, 0.0f, 2.5f);
            if (std::abs(gain - 1.0f) > 1e-4f || std::abs(p) > 1e-4f) {
                for (size_t i = 0; i < out_buf.num_frames(); ++i) {
                    out_buf.left[i] *= gain * pan_l;
                    if (i < out_buf.right.size()) out_buf.right[i] *= gain * pan_r;
                }
            }
            if (std::abs(master.speed - 1.0f) > 1e-4f || std::abs(total_semi) > 1e-4f) {
                const PitchTimeProfile prof =
                    (s == static_cast<int>(StemKind::Drums))
                        ? PitchTimeProfile::Drums
                        : (s == static_cast<int>(StemKind::Vocals)
                               ? PitchTimeProfile::Vocal
                               : PitchTimeProfile::Harmonic);
                out_buf = pitch_time_process_stereo(out_buf, master.speed, total_semi, master.preserve_formants, 0.0f, 0.0f, prof);
            }
        }

        std::ostringstream fn;
        fn << std::setw(2) << std::setfill('0') << s << "_" << kStemRouting[idx].slug << ext;
        const auto dst = out_dir / fn.str();
        save_audio_file(dst, out_buf, fmt);
        written[static_cast<size_t>(ai)] = dst;
    }
    return written;
}

void StemSession::save_summary_json(const std::filesystem::path& json_path) const {
    if (json_path.has_parent_path()) {
        std::filesystem::create_directories(json_path.parent_path());
    }
    const auto& bg = active_beat_grid();
    nlohmann::json j;
    j["app"]            = "Stem";
    j["source"]         = source_path.empty() ? nullptr : nlohmann::json(source_path.string());
    j["gpu_device"]     = gpu_device_name;
    j["vulkan_enabled"] = used_vulkan;
    j["sample_rate"]    = sample_rate;
    j["duration_sec"]   = std::round(active_duration_sec() * 1000.0) / 1000.0;
    j["median_bpm"]     = bg.median_bpm;
    j["time_signature"] = std::to_string(bg.beats_per_bar) + "/" + std::to_string(bg.beat_unit);
    j["tempo_warped"]   = tempo_warp.enabled;
    if (tempo_warp.enabled) {
        j["warp_target_bpm"] = tempo_warp.target_bpm;
    }
    if (harmony.analyzed) {
        j["key"]          = harmony.key.label();
        j["tuning_cents"] = std::round(harmony.key.tuning_cents * 10.0f) / 10.0f;
        j["num_chords"]   = harmony.chords.size();
        j["num_sections"] = harmony.sections.size();
    }

    nlohmann::json t_map = nlohmann::json::object();
    for (const auto& [k, v] : timings_sec) {
        t_map[k] = std::round(v * 10000.0) / 10000.0;
    }
    j["timings_sec"] = t_map;

    nlohmann::json stems_j = nlohmann::json::array();
    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        stems_j.push_back({
            {"stem", kStemRouting[idx].slug},
            {"name", kStemRouting[idx].display_name},
            {"rms_db", std::round(stem_rms_db[idx] * 100.0f) / 100.0f},
            {"duck_regions", stem_duck_regions[idx].size()},
        });
    }
    j["stems"] = stems_j;

    std::ofstream ofs(json_path);
    ofs << j.dump(2) << "\n";
}

// ============================================================================
// StemPipeline Implementation
// ============================================================================

StemPipeline::StemPipeline(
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
            init_cb(PipelineProgressUpdate{frac * 0.04f, frac, 0, "Initializing Stem Vulkan Engine", det, log_ev});
        }
    };

    check_cancel();
    emit_init(0.10f, "Locating offline GGUF model manifest...");
    models_dir_ = discover_models_dir(cfg_.models_dir);
    nlohmann::json files = nlohmann::json::object();
    if (std::filesystem::is_regular_file(models_dir_ / "manifest.json")) {
        try {
            std::ifstream ifs(models_dir_ / "manifest.json");
            if (ifs) {
                const auto manifest = nlohmann::json::parse(ifs);
                if (manifest.is_object() && manifest.contains("files") && manifest["files"].is_object()) {
                    files = manifest["files"];
                }
            }
        } catch (...) {
        }
    }

    emit_init(0.25f, "Creating ggml-vulkan compute device...");
    engine_ = std::make_unique<VulkanEngine>(cfg_.vulkan_device, cfg_.force_cpu);

    auto find_manifest_or_fallback = [&](const char* key, const std::vector<const char*>& fallbacks) {
        if (files.contains(key) && files[key].is_object() && files[key].contains("path")) {
            const auto p = models_dir_ / files[key].at("path").get<std::string>();
            if (std::filesystem::is_regular_file(p)) return p;
        }
        for (const char* fb : fallbacks) {
            const auto p = models_dir_ / fb;
            if (std::filesystem::is_regular_file(p)) return p;
        }
        return std::filesystem::path{};
    };
    sep_model_path_              = find_manifest_or_fallback("separator", {"deformer-s-f16.gguf", "deformer-m-f16.gguf"});
    fast_sep_model_path_         = find_manifest_or_fallback("fast_separator", {"htdemucs-6s-f16.gguf"});
    roformer_model_path_         = find_manifest_or_fallback("karaoke_separator", {"mel-band-roformer-vocal-f16.gguf", "mel-band-roformer-vocal-q8_0.gguf"});
    fission_small_model_path_    = find_manifest_or_fallback("fission_small", {"stem-fission-v1-small-q8_0.gguf", "stem-fission-v1-small-q4_0.gguf"});
    fission_large_model_path_    = find_manifest_or_fallback("fission_large", {"stem-fission-v1-large-q8_0.gguf", "stem-fission-v1-large-q4_0.gguf"});
    fission_dereverb_model_path_ = find_manifest_or_fallback("fission_dereverb", {"stem-fission-dereverb-v1-large-q8_0.gguf", "stem-fission-dereverb-v1-large-q4_0.gguf"});
    beat_model_path_             = find_manifest_or_fallback("beat_tracker", {"beat-this-final0-f16.gguf", "beat-this-small0-f16.gguf"});
    if (beat_model_path_.empty()) {
        throw std::runtime_error("Missing required BeatThis! model in " + models_dir_.string() +
                                 ". Open Settings -> Models & Setup in Stem to install required models.");
    }
    if (fast_sep_model_path_.empty() && sep_model_path_.empty() &&
        fission_small_model_path_.empty() && fission_large_model_path_.empty() && roformer_model_path_.empty()) {
        throw std::runtime_error("No stem separator model found in " + models_dir_.string() +
                                 ". Open Settings -> Models & Setup in Stem to install required models.");
    }

    emit_init(1.00f, "Vulkan compute device ready: " + engine_->device_name(), true);
}

void StemPipeline::ensure_beat_tracker(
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

void StemPipeline::ensure_separator_kind(
    SeparatorKind                    kind,
    const std::atomic<bool>*         cancel_flag,
    PipelineDetailedProgressCallback cb) {
    auto path_for = [&](SeparatorKind k) -> const std::filesystem::path& {
        switch (k) {
            case SeparatorKind::StemFissionSmall: return fission_small_model_path_;
            case SeparatorKind::StemFissionLarge: return fission_large_model_path_;
            case SeparatorKind::RoFormerKaraoke:  return roformer_model_path_;
            case SeparatorKind::DeFormer12:       return sep_model_path_;
            default:                              return fast_sep_model_path_;
        }
    };

    SeparatorKind want = kind;
    if (want == SeparatorKind::StemFissionSmall && fission_small_model_path_.empty() && !fission_large_model_path_.empty()) {
        want = SeparatorKind::StemFissionLarge;
    } else if (want == SeparatorKind::StemFissionLarge && fission_large_model_path_.empty() && !fission_small_model_path_.empty()) {
        want = SeparatorKind::StemFissionSmall;
    }
    if (path_for(want).empty()) {
        for (SeparatorKind fb : {SeparatorKind::HTDemucs6, SeparatorKind::StemFissionSmall,
                                 SeparatorKind::DeFormer12, SeparatorKind::RoFormerKaraoke,
                                 SeparatorKind::StemFissionLarge}) {
            if (!path_for(fb).empty()) {
                want = fb;
                break;
            }
        }
    }
    if (path_for(want).empty()) {
        throw std::runtime_error("No separator model installed. Open Settings -> Models & Setup to install models.");
    }
    if (separator_ && loaded_sep_kind_ == want) return;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();

    separator_.reset();
    if (want == SeparatorKind::StemFissionSmall) {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading Stem Fission v1-Small",
                                      "Uploading quantized PupuM2D + SFC RoFormer weights to VRAM...", false});
        }
        separator_       = std::make_unique<StemFissionSeparator>(*engine_, fission_small_model_path_);
        loaded_sep_kind_ = SeparatorKind::StemFissionSmall;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "Stem Fission v1-Small Ready",
                                      "Loaded quantized Stem Fission v1-Small on " + engine_->device_name(), true});
        }
    } else if (want == SeparatorKind::StemFissionLarge) {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading Stem Fission v1-Large",
                                      "Uploading quantized 1B PupuM2D + 3-submodel RoFormer to VRAM...", false});
        }
        separator_       = std::make_unique<StemFissionSeparator>(*engine_, fission_large_model_path_);
        loaded_sep_kind_ = SeparatorKind::StemFissionLarge;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "Stem Fission v1-Large Ready",
                                      "Loaded quantized Stem Fission v1-Large on " + engine_->device_name(), true});
        }
    } else if (want == SeparatorKind::RoFormerKaraoke) {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading Mel-Band RoFormer", "Uploading 60-band RoFormer weights to VRAM...", false});
        }
        separator_       = std::make_unique<MelBandRoFormerSeparator>(*engine_, roformer_model_path_);
        loaded_sep_kind_ = SeparatorKind::RoFormerKaraoke;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "Mel-Band RoFormer Ready", "Loaded Mel-Band RoFormer on " + engine_->device_name(), true});
        }
    } else if (want == SeparatorKind::HTDemucs6) {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading HTDemucs 6s", "Uploading HTDemucs 6-stem weights to VRAM...", false});
        }
        separator_       = std::make_unique<HTDemucsSeparator>(*engine_, fast_sep_model_path_);
        loaded_sep_kind_ = SeparatorKind::HTDemucs6;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "HTDemucs 6s Ready", "Loaded HTDemucs 6s on " + engine_->device_name(), true});
        }
    } else {
        if (cb) {
            cb(PipelineProgressUpdate{0.03f, 0.3f, 0, "Loading DeFormer-S (12-Stem)", "Uploading DeFormer-S weights to VRAM...", false});
        }
        separator_       = std::make_unique<DeFormerSeparator>(*engine_, sep_model_path_);
        loaded_sep_kind_ = SeparatorKind::DeFormer12;
        if (cb) {
            cb(PipelineProgressUpdate{0.05f, 1.0f, 0, "DeFormer-S Ready", "Loaded DeFormer-S on " + engine_->device_name(), true});
        }
    }
}

std::array<StereoBuffer, kNumStems> StemPipeline::separate_with_configured_backend(
    const StereoBuffer&                                    audio,
    const std::atomic<bool>*                               cancel_flag,
    int                                                    gpu_yield_ms,
    float                                                  prog_lo,
    float                                                  prog_hi,
    PipelineDetailedProgressCallback                       detailed_cb,
    const std::function<void(const LiveStemWindowEvent&)>& on_stem_window) {
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };
    const float span = std::max(0.01f, prog_hi - prog_lo);

    if (cfg_.separator_kind == SeparatorKind::Hybrid && !fast_sep_model_path_.empty() && !sep_model_path_.empty()) {
        auto ht_pre_cb = [&](const PipelineProgressUpdate& u) {
            report(prog_lo + span * (0.02f * std::clamp(u.stage_progress, 0.0f, 1.0f)),
                   u.stage_progress, 2, u.headline, u.detail, u.is_log_event);
        };
        ensure_separator_kind(SeparatorKind::HTDemucs6, cancel_flag, ht_pre_cb);
        const auto t_ht0 = std::chrono::steady_clock::now();
        JobControl ht_ctl;
        ht_ctl.cancel_flag        = cancel_flag;
        ht_ctl.gpu_yield_ms       = gpu_yield_ms;
        ht_ctl.separation_overlap = std::min(cfg_.separation_overlap, 0.25f);
        ht_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            (void)hdr;
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.18f * c), c, 2, "Hybrid Pre-Pass (HTDemucs 6s Scan)", det, log_ev);
        };
        const uint16_t user_mask_pre = (cfg_.stem_decode_mask & kStemMaskAll12)
                                           ? static_cast<uint16_t>(cfg_.stem_decode_mask & kStemMaskAll12)
                                           : kStemMaskDefault10;
        if (on_stem_window) {
            ht_ctl.on_stem_window = [&, user_mask_pre](const LiveStemWindowEvent& ev) {
                LiveStemWindowEvent copy = ev;
                copy.is_final_pass       = false;
                if (copy.stem_mask != 0) {
                    copy.stem_mask &= user_mask_pre;
                    for (int k = 0; k < kNumStems; ++k) {
                        if ((copy.stem_mask & (1u << k)) == 0) copy.window_stems[static_cast<size_t>(k)] = {};
                    }
                }
                on_stem_window(copy);
            };
        }
        auto ht_stems = separator_->separate(audio, ht_ctl);
        const double ht_s = elapsed_sec(t_ht0);

        constexpr uint16_t kHtDirectMask  = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
        constexpr uint16_t kGuitarSubMask = (1u << 4) | (1u << 5);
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

        const int   seg_s     = 176400;
        const int   n_in      = std::max(seg_s, static_cast<int>(audio.num_frames()));
        const float olap      = std::clamp(cfg_.separation_overlap, 0.10f, 0.50f);
        const int   olap_samp = std::clamp(static_cast<int>(std::lround(olap * static_cast<float>(seg_s))), 1, seg_s / 2);
        const int   hop       = std::max(1, seg_s - olap_samp);
        std::vector<int> starts;
        for (int s = 0; s <= n_in - seg_s; s += hop) starts.push_back(s);
        if (starts.empty() || starts.back() + seg_s < n_in) starts.push_back(n_in - seg_s);

        int active_wins = 0, bypassed_wins = 0;
        for (int s : starts) {
            const double ts = static_cast<double>(s) / 44100.0;
            const double te = std::min(audio.duration_sec(), static_cast<double>(s + seg_s) / 44100.0);
            if (win_mask_fn(ts, te, user_mask) == 0) ++bypassed_wins;
            else ++active_wins;
        }

        if (active_wins == 0) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "HTDemucs pre-pass (%.2fs): all %d windows handled — DeFormer bypassed!", ht_s, bypassed_wins);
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

        auto df_load_cb = [&](const PipelineProgressUpdate& u) {
            report(prog_lo + span * (0.18f + 0.02f * std::clamp(u.stage_progress, 0.0f, 1.0f)),
                   u.stage_progress, 2, u.headline, u.detail, u.is_log_event);
        };
        ensure_separator_kind(SeparatorKind::DeFormer12, cancel_flag, df_load_cb);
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
        if (on_stem_window) {
            df_ctl.on_stem_window = on_stem_window;
        }
        auto df_stems = separator_->separate(audio, df_ctl);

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

    // RoFormer Hybrid: Pass 1 extracts studio-grade Vocals via Mel-Band RoFormer;
    // Pass 2 runs HTDemucs 6s on the clean Instrumental residual (mix - vocals) for Drums/Bass/Piano/Guitar/Keys!
    if (cfg_.separator_kind == SeparatorKind::RoFormerHybrid && !roformer_model_path_.empty() && !fast_sep_model_path_.empty()) {
        ensure_separator_kind(SeparatorKind::RoFormerKaraoke, cancel_flag, detailed_cb);
        JobControl rf_ctl;
        rf_ctl.cancel_flag        = cancel_flag;
        rf_ctl.gpu_yield_ms       = gpu_yield_ms;
        rf_ctl.separation_overlap = cfg_.separation_overlap;
        rf_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.55f * c), c, 2, hdr, det, log_ev);
        };
        if (on_stem_window) {
            rf_ctl.on_stem_window = [&](const LiveStemWindowEvent& ev) {
                LiveStemWindowEvent copy = ev;
                copy.is_final_pass       = false;
                on_stem_window(copy);
            };
        }
        auto rf_stems = separator_->separate(audio, rf_ctl);
        const StereoBuffer& clean_inst = rf_stems[static_cast<size_t>(StemKind::Keys)];

        auto ht_load_cb = [&](const PipelineProgressUpdate& u) {
            report(prog_lo + span * (0.55f + 0.02f * std::clamp(u.stage_progress, 0.0f, 1.0f)),
                   u.stage_progress, 2, u.headline, u.detail, u.is_log_event);
        };
        ensure_separator_kind(SeparatorKind::HTDemucs6, cancel_flag, ht_load_cb);
        JobControl ht_ctl;
        ht_ctl.cancel_flag        = cancel_flag;
        ht_ctl.gpu_yield_ms       = gpu_yield_ms;
        ht_ctl.separation_overlap = cfg_.separation_overlap;
        ht_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            (void)hdr;
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.55f + 0.45f * c), c, 2, "RoFormer Hybrid Pass 2 (HTDemucs on Instrumental)", det, log_ev);
        };
        if (on_stem_window) {
            ht_ctl.on_stem_window = [&](const LiveStemWindowEvent& ev) {
                LiveStemWindowEvent copy = ev;
                // Keep RoFormer's already-streamed Vocals intact during Pass 2 instrumental separation
                copy.stem_mask &= static_cast<uint16_t>(~(1u << static_cast<int>(StemKind::Vocals)));
                copy.window_stems[static_cast<size_t>(StemKind::Vocals)] = {};
                on_stem_window(copy);
            };
        }
        auto ht_stems = separator_->separate(clean_inst, ht_ctl);

        // Merge any residual vocal bleed HTDemucs saw in the instrumental back into Keys/Other,
        // and place Mel-Band RoFormer's ultra-clean Vocals in the Vocals slot!
        auto& keys_s = ht_stems[static_cast<size_t>(StemKind::Keys)];
        const auto& vox_res = ht_stems[static_cast<size_t>(StemKind::Vocals)];
        if (!keys_s.empty() && vox_res.num_frames() == keys_s.num_frames()) {
            for (size_t i = 0; i < keys_s.num_frames(); ++i) {
                keys_s.left[i]  += vox_res.left[i];
                keys_s.right[i] += vox_res.right[i];
            }
        }
        ht_stems[static_cast<size_t>(StemKind::Vocals)] = std::move(rf_stems[static_cast<size_t>(StemKind::Vocals)]);
        return ht_stems;
    }

    // Stem Fission Hybrid (6-stem SOTA):
    // Pass 1 runs Stem Fission v1-Small (or v1-Large fallback) for SOTA Vocals, Drums, Bass & Other.
    // Pass 2 runs HTDemucs 6s on Other ONLY to split out Piano, Electric Guitar & Keys/Synth losslessly!
    if (cfg_.separator_kind == SeparatorKind::StemFissionHybrid &&
        (!fission_small_model_path_.empty() || !fission_large_model_path_.empty()) &&
        !fast_sep_model_path_.empty()) {
        const SeparatorKind sf_kind = !fission_small_model_path_.empty()
                                          ? SeparatorKind::StemFissionSmall
                                          : SeparatorKind::StemFissionLarge;
        ensure_separator_kind(sf_kind, cancel_flag, detailed_cb);
        JobControl sf_ctl;
        sf_ctl.cancel_flag        = cancel_flag;
        sf_ctl.gpu_yield_ms       = gpu_yield_ms;
        sf_ctl.separation_overlap = cfg_.separation_overlap;
        sf_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.65f * c), c, 2, hdr, det, log_ev);
        };
        if (on_stem_window) {
            sf_ctl.on_stem_window = [&](const LiveStemWindowEvent& ev) {
                LiveStemWindowEvent copy = ev;
                copy.is_final_pass       = false;
                on_stem_window(copy);
            };
        }
        auto sf_stems = separator_->separate(audio, sf_ctl);
        const StereoBuffer& clean_other = sf_stems[static_cast<size_t>(StemKind::Keys)];

        auto ht_load_cb = [&](const PipelineProgressUpdate& u) {
            report(prog_lo + span * (0.65f + 0.02f * std::clamp(u.stage_progress, 0.0f, 1.0f)),
                   u.stage_progress, 2, u.headline, u.detail, u.is_log_event);
        };
        ensure_separator_kind(SeparatorKind::HTDemucs6, cancel_flag, ht_load_cb);
        JobControl ht_ctl;
        ht_ctl.cancel_flag        = cancel_flag;
        ht_ctl.gpu_yield_ms       = gpu_yield_ms;
        ht_ctl.separation_overlap = cfg_.separation_overlap;
        ht_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            (void)hdr;
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * (0.65f + 0.35f * c), c, 2,
                   "Stem Fission Hybrid Pass 2 (HTDemucs on Other -> Piano/Guitar/Keys)", det, log_ev);
        };
        if (on_stem_window) {
            constexpr uint16_t kKeepFromHt =
                (1u << static_cast<int>(StemKind::Piano))   |
                (1u << static_cast<int>(StemKind::EGuitar)) |
                (1u << static_cast<int>(StemKind::Keys));
            ht_ctl.on_stem_window = [&, kKeepFromHt](const LiveStemWindowEvent& ev) {
                LiveStemWindowEvent copy = ev;
                copy.stem_mask &= kKeepFromHt;
                for (int k = 0; k < kNumStems; ++k) {
                    if ((copy.stem_mask & (1u << k)) == 0) copy.window_stems[static_cast<size_t>(k)] = {};
                }
                on_stem_window(copy);
            };
        }
        auto ht_stems = separator_->separate(clean_other, ht_ctl);

        // Losslessly fold any residual energy HTDemucs placed into Drums/Bass/Vocals back into Keys/Other,
        // and replace Drums/Bass/Vocals with Stem Fission's SOTA outputs!
        auto& keys_s = ht_stems[static_cast<size_t>(StemKind::Keys)];
        if (!keys_s.empty()) {
            for (StemKind res_k : {StemKind::Drums, StemKind::Bass, StemKind::Vocals}) {
                const auto& res_b = ht_stems[static_cast<size_t>(res_k)];
                if (res_b.num_frames() == keys_s.num_frames()) {
                    for (size_t i = 0; i < keys_s.num_frames(); ++i) {
                        keys_s.left[i]  += res_b.left[i];
                        keys_s.right[i] += res_b.right[i];
                    }
                }
            }
        }
        ht_stems[static_cast<size_t>(StemKind::Drums)]  = std::move(sf_stems[static_cast<size_t>(StemKind::Drums)]);
        ht_stems[static_cast<size_t>(StemKind::Bass)]   = std::move(sf_stems[static_cast<size_t>(StemKind::Bass)]);
        ht_stems[static_cast<size_t>(StemKind::Vocals)] = std::move(sf_stems[static_cast<size_t>(StemKind::Vocals)]);
        return ht_stems;
    }

    if ((cfg_.separator_kind == SeparatorKind::StemFissionSmall && !fission_small_model_path_.empty()) ||
        (cfg_.separator_kind == SeparatorKind::StemFissionLarge && !fission_large_model_path_.empty())) {
        ensure_separator_kind(cfg_.separator_kind, cancel_flag, detailed_cb);
        JobControl sf_ctl;
        sf_ctl.cancel_flag        = cancel_flag;
        sf_ctl.gpu_yield_ms       = gpu_yield_ms;
        sf_ctl.separation_overlap = cfg_.separation_overlap;
        sf_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * c, c, 2, hdr, det, log_ev);
        };
        if (on_stem_window) sf_ctl.on_stem_window = on_stem_window;
        return separator_->separate(audio, sf_ctl);
    }

    if (cfg_.separator_kind == SeparatorKind::RoFormerKaraoke && !roformer_model_path_.empty()) {
        ensure_separator_kind(SeparatorKind::RoFormerKaraoke, cancel_flag, detailed_cb);
        JobControl rf_ctl;
        rf_ctl.cancel_flag        = cancel_flag;
        rf_ctl.gpu_yield_ms       = gpu_yield_ms;
        rf_ctl.separation_overlap = cfg_.separation_overlap;
        rf_ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
            const float c = std::clamp(f, 0.0f, 1.0f);
            report(prog_lo + span * c, c, 2, hdr, det, log_ev);
        };
        if (on_stem_window) rf_ctl.on_stem_window = on_stem_window;
        return separator_->separate(audio, rf_ctl);
    }

    const SeparatorKind target_kind = (cfg_.separator_kind == SeparatorKind::DeFormer12)
                                          ? SeparatorKind::DeFormer12
                                          : SeparatorKind::HTDemucs6;
    ensure_separator_kind(target_kind, cancel_flag, detailed_cb);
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
    if (on_stem_window) sep_ctl.on_stem_window = on_stem_window;
    return separator_->separate(audio, sep_ctl);
}

StemSession StemPipeline::analyze_audio_file(
    const std::filesystem::path&     input_audio_path,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb,
    const PipelineLiveCallbacks*     live_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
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
    check_cancel();

    // Stream decoded audio immediately to UI so the full timeline & waveform appear before GPU beat scan starts!
    if (live_cb && live_cb->on_audio_decoded) {
        live_cb->on_audio_decoded(wav, input_audio_path);
    }

    ensure_beat_tracker(cancel_flag, detailed_cb);
    check_cancel();

    report(0.35f, 0.0f, 3, "Measuring BPM & Bar Grid", "Running BeatThis! on " + engine_->device_name() + "...");
    const auto t_beat = std::chrono::steady_clock::now();
    JobControl beat_ctl;
    beat_ctl.cancel_flag  = cancel_flag;
    beat_ctl.gpu_yield_ms = gpu_yield_ms;
    beat_ctl.on_update    = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
        report(0.35f + 0.60f * std::clamp(f, 0.0f, 1.0f), std::clamp(f, 0.0f, 1.0f), 3, hdr, det, log_ev);
    };
    if (live_cb && live_cb->on_beat_chunk) {
        beat_ctl.on_beat_chunk = live_cb->on_beat_chunk;
    }
    BeatGrid bg = beat_tracker_->track(wav, cfg_.dynamic_tempo, beat_ctl);
    const double beat_s = elapsed_sec(t_beat);
    check_cancel();

    StemSession session;
    session.workflow_stage    = WorkflowStage::BeatSetup;
    session.source_path       = input_audio_path;
    session.gpu_device_name   = engine_->device_name();
    session.used_vulkan       = engine_->is_vulkan();
    session.dynamic_tempo     = cfg_.dynamic_tempo;
    session.sample_rate       = wav.sample_rate;
    session.duration_sec      = wav.duration_sec();
    session.song_start_sec    = 0.0;
    session.song_end_sec      = wav.duration_sec();
    session.source_audio      = std::move(wav);
    session.initial_beat_grid = bg;
    session.source_beat_grid  = bg;
    session.beat_grid         = std::move(bg);
    session.tempo_warp.target_bpm = std::round(session.beat_grid.median_bpm * 2.0) / 2.0; // Clean nearest 0.5 BPM default

    session.timings_sec["decode"]        = dec_s;
    session.timings_sec["beat_tracking"] = beat_s;
    session.timings_sec["analyze_total"] = elapsed_sec(t_total);

    char done_msg[192];
    std::snprintf(done_msg, sizeof(done_msg), "Detected %.2f BPM (%d/%d) — %zu bars (%zu %s) in %.2fs",
                  session.beat_grid.median_bpm, session.beat_grid.beats_per_bar, session.beat_grid.beat_unit,
                  session.beat_grid.downbeats_sec.size(),
                  session.beat_grid.bar_pivots.size(),
                  session.beat_grid.bar_pivots.size() == 1 ? "pivot" : "pivots",
                  beat_s);
    report(1.0f, 1.0f, 5, "Beat Grid Ready", done_msg, true);
    return session;
}

void StemPipeline::separate_stems(
    StemSession&                     session,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb,
    const PipelineLiveCallbacks*     live_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    if (session.source_audio.empty()) {
        throw std::runtime_error("Cannot separate stems: no source audio loaded.");
    }

    const double src_dur = session.source_audio.duration_sec();
    const double s0      = std::clamp(session.song_start_sec, 0.0, std::max(0.0, src_dur - 0.1));
    const double s1      = std::clamp(session.song_end_sec > s0 + 0.1 ? session.song_end_sec : src_dur, s0 + 0.1, src_dur);
    session.song_start_sec = s0;
    session.song_end_sec   = s1;

    StereoBuffer trimmed = slice_stereo_buffer(session.source_audio, s0, s1);
    session.trimmed_source_audio = trimmed;
    session.beat_grid            = slice_beat_grid(session.source_beat_grid, s0, s1, session.dynamic_tempo);
    session.duration_sec         = trimmed.duration_sec();

    // Build optional live streaming hook that forwards stem windows immediately AND runs live chord
    // recognition on a decoupled background thread so the Vulkan GPU NEVER stalls between chunks!
    struct AsyncLiveHarmonyWorker {
        std::mutex                         mu;
        std::condition_variable            cv;
        std::optional<LiveStemWindowEvent> pending;
        bool                               stop = false;
        std::thread                        thr;
        HarmonicAnalysis                   live_harm;

        void start(
            const BeatGrid&                   bg,
            bool                              dynamic_tempo,
            double                            duration_sec,
            const std::atomic<bool>*          cancel_flag,
            std::function<void(const HarmonicAnalysis&)> on_harmony) {
            thr = std::thread([this, bg, dynamic_tempo, duration_sec, cancel_flag, on_harmony = std::move(on_harmony)]() {
                while (true) {
                    LiveStemWindowEvent ev;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return pending.has_value() || stop; });
                        if (!pending.has_value()) break;
                        ev = std::move(*pending);
                        pending.reset();
                    }
                    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
                    try {
                        const BeatGrid win_bg = slice_beat_grid(bg, ev.t_start_sec, ev.t_end_sec, dynamic_tempo);
                        HarmonicAnalysis wh   = analyze_harmony_from_stems(ev.window_stems, {}, win_bg);
                        if (wh.analyzed && !wh.chords.empty()) {
                            auto& dst = live_harm.chords;
                            dst.erase(std::remove_if(dst.begin(), dst.end(), [&](const ChordEvent& c) {
                                const double mid = 0.5 * (c.start_sec + c.end_sec);
                                return mid >= ev.t_start_sec && mid <= ev.t_end_sec;
                            }), dst.end());
                            for (auto c : wh.chords) {
                                c.start_sec = std::clamp(c.start_sec + ev.t_start_sec, 0.0, duration_sec);
                                c.end_sec   = std::clamp(c.end_sec + ev.t_start_sec, c.start_sec, duration_sec);
                                if (c.end_sec > c.start_sec + 0.04) dst.push_back(std::move(c));
                            }
                            std::sort(dst.begin(), dst.end(), [](const ChordEvent& a, const ChordEvent& b) {
                                return a.start_sec < b.start_sec;
                            });
                            std::vector<ChordEvent> merged;
                            merged.reserve(dst.size());
                            for (auto& c : dst) {
                                if (!merged.empty()) {
                                    auto& prev = merged.back();
                                    if (c.start_sec < prev.end_sec) {
                                        const double cut = 0.5 * (prev.end_sec + c.start_sec);
                                        prev.end_sec     = std::max(prev.start_sec, cut);
                                        c.start_sec      = prev.end_sec;
                                    }
                                    if (prev.root_pc == c.root_pc && prev.quality == c.quality &&
                                        prev.bass_pc == c.bass_pc && std::abs(prev.end_sec - c.start_sec) < 0.08) {
                                        prev.end_sec    = std::max(prev.end_sec, c.end_sec);
                                        prev.confidence = std::max(prev.confidence, c.confidence);
                                        continue;
                                    }
                                }
                                if (c.end_sec > c.start_sec + 0.04) merged.push_back(std::move(c));
                            }
                            dst = std::move(merged);
                            if (!live_harm.analyzed || wh.key.confidence > live_harm.key.confidence) {
                                live_harm.key = wh.key;
                            }
                            live_harm.analyzed = true;
                            on_harmony(live_harm);
                        }
                    } catch (...) {
                    }
                }
            });
        }

        void enqueue(const LiveStemWindowEvent& ev) {
            {
                std::lock_guard<std::mutex> lk(mu);
                pending = ev;
            }
            cv.notify_one();
        }

        void finish() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_one();
            if (thr.joinable()) thr.join();
        }

        ~AsyncLiveHarmonyWorker() { finish(); }
    };

    AsyncLiveHarmonyWorker async_live_harm;
    std::function<void(const LiveStemWindowEvent&)> live_win_cb;
    if (live_cb && (live_cb->on_stem_window || live_cb->on_live_harmony)) {
        constexpr uint16_t kHarmonicMask =
            (1u << static_cast<int>(StemKind::Bass))     |
            (1u << static_cast<int>(StemKind::Piano))    |
            (1u << static_cast<int>(StemKind::AcGuitar)) |
            (1u << static_cast<int>(StemKind::EGuitar))  |
            (1u << static_cast<int>(StemKind::Wind))     |
            (1u << static_cast<int>(StemKind::Keys))     |
            (1u << static_cast<int>(StemKind::Sitar))    |
            (1u << static_cast<int>(StemKind::Strings));
        if (live_cb->on_live_harmony) {
            async_live_harm.start(session.beat_grid, session.dynamic_tempo, session.duration_sec,
                                  cancel_flag, live_cb->on_live_harmony);
        }
        live_win_cb = [&](const LiveStemWindowEvent& ev) {
            if (live_cb->on_stem_window) {
                live_cb->on_stem_window(ev);
            }
            if (live_cb->on_live_harmony && (ev.stem_mask & kHarmonicMask) != 0 && ev.t_end_sec > ev.t_start_sec + 0.25) {
                async_live_harm.enqueue(ev);
            }
        };
    }

    const auto t_sep = std::chrono::steady_clock::now();
    const float sep_hi = session.tempo_warp.enabled ? 0.85f : 0.98f;
    session.used_separator_kind = cfg_.separator_kind;
    session.stems_audio = separate_with_configured_backend(trimmed, cancel_flag, gpu_yield_ms, 0.06f, sep_hi, detailed_cb, live_win_cb);
    async_live_harm.finish();
    check_cancel();

    for (int s = 0; s < kNumStems; ++s) {
        session.stem_rms_db[static_cast<size_t>(s)] = compute_rms_db(session.stems_audio[static_cast<size_t>(s)]);
        session.stem_duck_regions[static_cast<size_t>(s)].clear();
    }

    // Record exact bitmask of extracted vs skipped stems so UI can show an "Extract" button on skipped tracks!
    constexpr uint16_t kHtDemucs6Mask =
        (1u << static_cast<int>(StemKind::Drums))   |
        (1u << static_cast<int>(StemKind::Bass))    |
        (1u << static_cast<int>(StemKind::Vocals))  |
        (1u << static_cast<int>(StemKind::Piano))   |
        (1u << static_cast<int>(StemKind::EGuitar)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kRoFormer2Mask =
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kStemFission4Mask =
        (1u << static_cast<int>(StemKind::Drums))  |
        (1u << static_cast<int>(StemKind::Bass))   |
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    const uint16_t user_mask = (cfg_.stem_decode_mask & kStemMaskAll12)
                                   ? static_cast<uint16_t>(cfg_.stem_decode_mask & kStemMaskAll12)
                                   : kStemMaskDefault10;
    uint16_t extracted_mask = 0;
    if ((cfg_.separator_kind == SeparatorKind::StemFissionSmall && !fission_small_model_path_.empty()) ||
        (cfg_.separator_kind == SeparatorKind::StemFissionLarge && !fission_large_model_path_.empty())) {
        extracted_mask = kStemFission4Mask;
    } else if (cfg_.separator_kind == SeparatorKind::StemFissionHybrid && !fast_sep_model_path_.empty()) {
        extracted_mask = kHtDemucs6Mask;
    } else if (cfg_.separator_kind == SeparatorKind::RoFormerKaraoke && !roformer_model_path_.empty()) {
        extracted_mask = kRoFormer2Mask;
    } else if (cfg_.separator_kind == SeparatorKind::HTDemucs6 ||
               (cfg_.separator_kind == SeparatorKind::RoFormerHybrid && !fast_sep_model_path_.empty())) {
        extracted_mask = kHtDemucs6Mask;
    } else if (cfg_.separator_kind == SeparatorKind::Hybrid && !fast_sep_model_path_.empty() && !sep_model_path_.empty()) {
        for (int s = 0; s < kNumStems; ++s) {
            if ((user_mask & (1u << s)) == 0) continue;
            if (s < 4 || session.stem_rms_db[static_cast<size_t>(s)] >= -58.0f) {
                extracted_mask |= static_cast<uint16_t>(1u << s);
            }
        }
    } else {
        // DeFormer12: stems unchecked in mask or auto-pruned as silent remain extractable on demand
        for (int s = 0; s < kNumStems; ++s) {
            if ((user_mask & (1u << s)) == 0) continue;
            if (!cfg_.auto_prune_silent_stems || session.stem_rms_db[static_cast<size_t>(s)] >= -58.0f) {
                extracted_mask |= static_cast<uint16_t>(1u << s);
            }
        }
    }
    session.extracted_stem_mask       = extracted_mask;
    session.vocals_pre_dereverb_audio = {};
    session.vocals_dereverb_audio     = {};
    session.vocals_reverb_audio       = {};
    session.vocals_dereverbed         = false;
    session.harmony = {};

    const double sep_s = elapsed_sec(t_sep);
    session.timings_sec["separation"] = sep_s;

    if (session.tempo_warp.enabled) {
        report(0.86f, 0.0f, 4, "Straightening Tempo Grid",
               "Phase-locked warping stems to constant " + std::to_string(static_cast<int>(std::round(session.tempo_warp.target_bpm))) + " BPM...", true);
        const auto t_warp = std::chrono::steady_clock::now();
        session.rebuild_tempo_warp(cancel_flag, [&](float f) {
            report(0.86f + 0.09f * f, f, 4, "Straightening Tempo Grid", "Warping stems phase-locked...");
        });
        session.timings_sec["tempo_warp"] = elapsed_sec(t_warp);
    } else {
        session.warped_stems_audio    = {};
        session.warped_trimmed_source = {};
        session.warped_beat_grid      = {};
        session.warp_map              = {};
    }

    report(0.96f, 0.5f, 4, "Analyzing Chords, Key & Sections", "Running beat-synced CQT harmony & structure analysis...", false);
    session.analyze_harmony_and_sections();

    session.workflow_stage = WorkflowStage::Studio;
    char done_msg[192];
    std::snprintf(done_msg, sizeof(done_msg), "Decomposed %.1fs in %.2fs — Key: %s (%zu chords, %zu sections)",
                  session.duration_sec, sep_s,
                  session.harmony.analyzed ? session.harmony.key.label().c_str() : "N/A",
                  session.harmony.chords.size(), session.harmony.sections.size());
    report(1.0f, 1.0f, 5, "Studio Ready", done_msg, true);
}

SeparatorKind StemPipeline::resolve_single_stem_backend(SeparatorKind preferred_kind, StemKind target_stem) const {
    const uint16_t target_bit = static_cast<uint16_t>(1u << static_cast<int>(target_stem));
    constexpr uint16_t kHtDemucs6Mask =
        (1u << static_cast<int>(StemKind::Drums))   |
        (1u << static_cast<int>(StemKind::Bass))    |
        (1u << static_cast<int>(StemKind::Vocals))  |
        (1u << static_cast<int>(StemKind::Piano))   |
        (1u << static_cast<int>(StemKind::EGuitar)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kHtDirect4Mask =
        (1u << static_cast<int>(StemKind::Drums))  |
        (1u << static_cast<int>(StemKind::Bass))   |
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Piano));
    constexpr uint16_t kRoFormer2Mask =
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kStemFission4Mask =
        (1u << static_cast<int>(StemKind::Drums))  |
        (1u << static_cast<int>(StemKind::Bass))   |
        (1u << static_cast<int>(StemKind::Vocals)) |
        (1u << static_cast<int>(StemKind::Keys));
    constexpr uint16_t kStemFissionCore3Mask =
        (1u << static_cast<int>(StemKind::Drums))  |
        (1u << static_cast<int>(StemKind::Bass))   |
        (1u << static_cast<int>(StemKind::Vocals));

    if (preferred_kind == SeparatorKind::StemFissionSmall) {
        if ((target_bit & kStemFission4Mask) && !fission_small_model_path_.empty()) return SeparatorKind::StemFissionSmall;
        if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return !fission_small_model_path_.empty() ? SeparatorKind::StemFissionSmall : SeparatorKind::HTDemucs6;
    }
    if (preferred_kind == SeparatorKind::StemFissionLarge) {
        if ((target_bit & kStemFission4Mask) && !fission_large_model_path_.empty()) return SeparatorKind::StemFissionLarge;
        if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return !fission_large_model_path_.empty() ? SeparatorKind::StemFissionLarge : SeparatorKind::HTDemucs6;
    }
    if (preferred_kind == SeparatorKind::StemFissionHybrid) {
        if (target_bit & kStemFissionCore3Mask) {
            if (!fission_small_model_path_.empty()) return SeparatorKind::StemFissionSmall;
            if (!fission_large_model_path_.empty()) return SeparatorKind::StemFissionLarge;
        }
        if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return SeparatorKind::HTDemucs6;
    }
    if (preferred_kind == SeparatorKind::DeFormer12) {
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return !fast_sep_model_path_.empty() ? SeparatorKind::HTDemucs6 : SeparatorKind::RoFormerKaraoke;
    }
    if (preferred_kind == SeparatorKind::Hybrid) {
        if ((target_bit & kHtDirect4Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return SeparatorKind::HTDemucs6;
    }
    if (preferred_kind == SeparatorKind::RoFormerKaraoke) {
        if ((target_bit & kRoFormer2Mask) && !roformer_model_path_.empty()) return SeparatorKind::RoFormerKaraoke;
        if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return SeparatorKind::RoFormerKaraoke;
    }
    if (preferred_kind == SeparatorKind::RoFormerHybrid) {
        if (target_stem == StemKind::Vocals && !roformer_model_path_.empty()) return SeparatorKind::RoFormerKaraoke;
        if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
        if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
        return SeparatorKind::HTDemucs6;
    }
    // HTDemucs6
    if ((target_bit & kHtDemucs6Mask) && !fast_sep_model_path_.empty()) return SeparatorKind::HTDemucs6;
    if (!sep_model_path_.empty()) return SeparatorKind::DeFormer12;
    return SeparatorKind::HTDemucs6;
}

void StemPipeline::extract_single_stem(
    StemSession&                     session,
    StemKind                         target_stem,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb,
    const PipelineLiveCallbacks*     live_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    StereoBuffer trimmed = session.trimmed_source_audio;
    if (trimmed.empty()) {
        if (session.source_audio.empty()) {
            throw std::runtime_error("Cannot extract stem: no source audio loaded.");
        }
        const double src_dur = session.source_audio.duration_sec();
        const double s0      = std::clamp(session.song_start_sec, 0.0, std::max(0.0, src_dur - 0.1));
        const double s1      = std::clamp(session.song_end_sec > s0 + 0.1 ? session.song_end_sec : src_dur, s0 + 0.1, src_dur);
        trimmed = slice_stereo_buffer(session.source_audio, s0, s1);
    }

    const size_t idx          = static_cast<size_t>(target_stem);
    const char*  stem_name    = kStemRouting[idx].display_name;
    const auto   backend_kind = resolve_single_stem_backend(session.used_separator_kind, target_stem);
    const auto   t0           = std::chrono::steady_clock::now();

    if (backend_kind == SeparatorKind::DeFormer12 && sep_model_path_.empty()) {
        throw std::runtime_error(std::string("DeFormer-S model (deformer-s-f16.gguf) is required to extract ") + stem_name + ".");
    }

    auto load_cb = [&](const PipelineProgressUpdate& u) {
        report(0.02f + 0.06f * std::clamp(u.stage_progress, 0.0f, 1.0f),
               u.stage_progress, 2, u.headline, u.detail, u.is_log_event);
    };
    ensure_separator_kind(backend_kind, cancel_flag, load_cb);
    check_cancel();

    const float sep_lo = 0.08f;
    const float sep_hi = session.tempo_warp.enabled ? 0.86f : 0.98f;
    const float span   = sep_hi - sep_lo;

    JobControl ctl;
    ctl.cancel_flag             = cancel_flag;
    ctl.gpu_yield_ms            = gpu_yield_ms;
    ctl.separation_overlap      = cfg_.separation_overlap;
    ctl.stem_decode_mask        = static_cast<uint16_t>(1u << static_cast<int>(target_stem));
    ctl.auto_prune_silent_stems = false; // User explicitly requested this exact stem!
    ctl.on_update               = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
        (void)hdr;
        const float c = std::clamp(f, 0.0f, 1.0f);
        report(sep_lo + span * c, c, 2,
               std::string("Extracting ") + stem_name + " (" + separator_kind_display_name(backend_kind) + ")",
               det, log_ev);
    };
    if (live_cb && live_cb->on_stem_window) {
        const uint16_t tbit = static_cast<uint16_t>(1u << static_cast<int>(target_stem));
        ctl.on_stem_window = [&, tbit, idx](const LiveStemWindowEvent& ev) {
            LiveStemWindowEvent filtered;
            filtered.t_start_sec      = ev.t_start_sec;
            filtered.t_end_sec        = ev.t_end_sec;
            filtered.active_start_sec = ev.active_start_sec;
            filtered.active_end_sec   = ev.active_end_sec;
            filtered.sample_rate      = ev.sample_rate;
            filtered.start_frame      = ev.start_frame;
            filtered.total_frames     = ev.total_frames;
            filtered.stem_mask        = static_cast<uint16_t>(ev.stem_mask & tbit);
            filtered.is_final_pass    = true;
            if (filtered.stem_mask != 0) {
                filtered.window_stems[idx] = ev.window_stems[idx];
            }
            live_cb->on_stem_window(filtered);
        };
    }

    // Run separation and keep ONLY `target_stem`, dropping all other stems immediately!
    auto all_out          = separator_->separate(trimmed, ctl);
    check_cancel();
    StereoBuffer extracted = std::move(all_out[idx]);
    all_out                = {}; // Drop all other stems immediately

    if (extracted.empty()) {
        extracted.sample_rate = trimmed.sample_rate;
        extracted.left.assign(trimmed.num_frames(), 0.0f);
        extracted.right.assign(trimmed.num_frames(), 0.0f);
    }

    session.stems_audio[idx]        = std::move(extracted);
    session.stem_rms_db[idx]        = compute_rms_db(session.stems_audio[idx]);
    session.extracted_stem_mask    |= static_cast<uint16_t>(1u << static_cast<int>(target_stem));

    if (session.tempo_warp.enabled && !session.warp_map.empty()) {
        report(0.88f, 0.2f, 4, std::string("Warping ") + stem_name, "Aligning extracted stem to tempo warp grid...", false);
        session.warped_stems_audio[idx] = warp_stereo_buffer(session.stems_audio[idx], session.warp_map, cancel_flag);
    } else if (!session.warped_stems_audio[idx].empty()) {
        session.warped_stems_audio[idx] = {};
    }

    const double dt = elapsed_sec(t0);
    char done_msg[192];
    if (session.stem_rms_db[idx] < -60.0f) {
        std::snprintf(done_msg, sizeof(done_msg), "Extracted %s in %.2fs (%s) — silent (-inf dB)",
                      stem_name, dt, separator_kind_display_name(backend_kind));
    } else {
        std::snprintf(done_msg, sizeof(done_msg), "Extracted %s in %.2fs (%s, %.1f dB)",
                      stem_name, dt, separator_kind_display_name(backend_kind), session.stem_rms_db[idx]);
    }
    report(1.0f, 1.0f, 5, std::string(stem_name) + " Ready", done_msg, true);
}

void StemPipeline::dereverb_session_vocals(
    StemSession&                     session,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb,
    const PipelineLiveCallbacks*     live_cb) {
    auto check_cancel = [&]() {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();
    };
    auto report = [&](float ov, float st, int sidx, const std::string& hdr, const std::string& det, bool log_ev = false) {
        if (detailed_cb) detailed_cb(PipelineProgressUpdate{ov, st, sidx, hdr, det, log_ev});
    };

    check_cancel();
    if (fission_dereverb_model_path_.empty() || !std::filesystem::is_regular_file(fission_dereverb_model_path_)) {
        throw std::runtime_error(
            "Stem Fission De-Reverb model is not installed. "
            "Open Settings -> Models & Setup in Stem to install Meta Stem Fission De-Reverb.");
    }

    constexpr size_t kVocIdx = static_cast<size_t>(StemKind::Vocals);
    const StereoBuffer wet_vocals = !session.vocals_pre_dereverb_audio.empty()
                                        ? session.vocals_pre_dereverb_audio
                                        : session.stems_audio[kVocIdx];
    if (wet_vocals.empty()) {
        throw std::runtime_error("Cannot de-reverb vocals: no separated Vocals stem present.");
    }

    const auto t0 = std::chrono::steady_clock::now();
    report(0.03f, 0.2f, 0, "Loading Stem Fission De-Reverb",
           "Releasing cached models and uploading dereverb-v1-Large (Q8_0) to VRAM...", false);
    unload_models();
    check_cancel();

    StemFissionSeparator derev(*engine_, fission_dereverb_model_path_);
    check_cancel();
    report(0.08f, 1.0f, 0, "Stem Fission De-Reverb Ready",
           "Loaded quantized dereverb-v1-Large on " + engine_->device_name(), true);

    const float run_hi = session.tempo_warp.enabled ? 0.88f : 0.96f;
    JobControl ctl;
    ctl.cancel_flag        = cancel_flag;
    ctl.gpu_yield_ms       = gpu_yield_ms;
    ctl.separation_overlap = cfg_.separation_overlap;
    ctl.on_update          = [&](float f, const std::string& hdr, const std::string& det, bool log_ev) {
        const float c = std::clamp(f, 0.0f, 1.0f);
        report(0.08f + (run_hi - 0.08f) * c, c, 2, hdr, det, log_ev);
    };
    if (live_cb && live_cb->on_stem_window) {
        constexpr uint16_t kVocBit = static_cast<uint16_t>(1u << static_cast<int>(StemKind::Vocals));
        ctl.on_stem_window = [&, kVocBit](const LiveStemWindowEvent& ev) {
            LiveStemWindowEvent filtered;
            filtered.t_start_sec      = ev.t_start_sec;
            filtered.t_end_sec        = ev.t_end_sec;
            filtered.active_start_sec = ev.active_start_sec;
            filtered.active_end_sec   = ev.active_end_sec;
            filtered.sample_rate      = ev.sample_rate;
            filtered.start_frame      = ev.start_frame;
            filtered.total_frames     = ev.total_frames;
            filtered.stem_mask        = static_cast<uint16_t>(ev.stem_mask & kVocBit);
            filtered.is_final_pass    = true;
            if (filtered.stem_mask != 0) {
                filtered.window_stems[kVocIdx] = ev.window_stems[kVocIdx];
            }
            live_cb->on_stem_window(filtered);
        };
    }

    auto [dry_vocals, reverb_tail] = derev.dereverb_vocals(wet_vocals, ctl);
    check_cancel();

    session.vocals_pre_dereverb_audio = wet_vocals;
    session.vocals_dereverb_audio     = std::move(dry_vocals);
    session.vocals_reverb_audio       = std::move(reverb_tail);
    session.vocals_dereverbed         = true;
    session.stems_audio[kVocIdx]      = session.vocals_dereverb_audio;
    session.stem_rms_db[kVocIdx]      = compute_rms_db(session.stems_audio[kVocIdx]);

    if (session.tempo_warp.enabled && !session.warp_map.empty()) {
        report(0.90f, 0.3f, 4, "Warping Dry Vocals", "Aligning de-reverbed vocals to tempo warp grid...", false);
        session.warped_stems_audio[kVocIdx] = warp_stereo_buffer(session.stems_audio[kVocIdx], session.warp_map, cancel_flag);
    } else if (!session.warped_stems_audio[kVocIdx].empty()) {
        session.warped_stems_audio[kVocIdx] = {};
    }

    const double dt = elapsed_sec(t0);
    session.timings_sec["dereverb_vocals"] = dt;
    char done_msg[192];
    std::snprintf(done_msg, sizeof(done_msg),
                  "De-reverbed vocals in %.2fs (Dry %.1f dB | Reverb %.1f dB — toggle Dry/Orig anytime)",
                  dt, session.stem_rms_db[kVocIdx], compute_rms_db(session.vocals_reverb_audio));
    report(1.0f, 1.0f, 5, "Dry Vocals Ready", done_msg, true);
}

void StemPipeline::unload_models() {
    separator_.reset();
    beat_tracker_.reset();
}

StemSession StemPipeline::run_buffer(
    const StereoBuffer&              audio,
    const std::filesystem::path&     source_label,
    PipelineProgressCallback         progress_cb,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    auto combined_cb = [&](const PipelineProgressUpdate& upd) {
        if (detailed_cb) detailed_cb(upd);
        if (progress_cb) progress_cb(upd.overall_progress, upd.headline + ": " + upd.detail);
    };

    ensure_beat_tracker(cancel_flag, combined_cb);
    JobControl bctl;
    bctl.cancel_flag  = cancel_flag;
    bctl.gpu_yield_ms = gpu_yield_ms;
    BeatGrid bg = beat_tracker_->track(audio, cfg_.dynamic_tempo, bctl);

    StemSession session;
    session.workflow_stage        = WorkflowStage::BeatSetup;
    session.source_path           = source_label;
    session.gpu_device_name       = engine_->device_name();
    session.used_vulkan           = engine_->is_vulkan();
    session.dynamic_tempo         = cfg_.dynamic_tempo;
    session.sample_rate           = audio.sample_rate;
    session.duration_sec          = audio.duration_sec();
    session.song_start_sec        = 0.0;
    session.song_end_sec          = audio.duration_sec();
    session.source_audio          = audio;
    session.initial_beat_grid     = bg;
    session.source_beat_grid      = bg;
    session.beat_grid             = bg;
    session.tempo_warp.target_bpm = std::round(bg.median_bpm * 2.0) / 2.0;

    separate_stems(session, cancel_flag, gpu_yield_ms, combined_cb);
    return session;
}

StemSession StemPipeline::run_file(
    const std::filesystem::path&     input_audio_path,
    PipelineProgressCallback         progress_cb,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
    auto combined_cb = [&](const PipelineProgressUpdate& upd) {
        if (detailed_cb) detailed_cb(upd);
        if (progress_cb) progress_cb(upd.overall_progress, upd.headline + ": " + upd.detail);
    };
    StemSession session = analyze_audio_file(input_audio_path, cancel_flag, gpu_yield_ms, combined_cb);
    separate_stems(session, cancel_flag, gpu_yield_ms, combined_cb);
    return session;
}

} // namespace stem
