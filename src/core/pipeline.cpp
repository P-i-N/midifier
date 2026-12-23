#include "core/pipeline.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/htdemucs.hpp"
#include "core/pitch_synth.hpp"
#include "core/pitch_tracker.hpp"
#include "core/roformer.hpp"
#include "core/sections.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace stem {

namespace {

double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool has_manifest(const std::filesystem::path& dir) {
    return !dir.empty() && std::filesystem::is_regular_file(dir / "manifest.json");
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

    std::filesystem::path cur = std::filesystem::current_path();
    for (int depth = 0; depth < 6; ++depth) {
        if (has_manifest(cur / "models")) return std::filesystem::weakly_canonical(cur / "models");
        if (!cur.has_parent_path() || cur.parent_path() == cur) break;
        cur = cur.parent_path();
    }

    if (const char* home = std::getenv("HOME"); home && *home) {
        std::filesystem::path h(home);
        for (const auto& cand : {h / ".local/share/stem/models", h / ".cache/stem/models",
                                 h / ".local/share/midifier/models"}) {
            if (has_manifest(cand)) return std::filesystem::weakly_canonical(cand);
        }
    }

    throw std::runtime_error(
        "Unable to locate models/manifest.json. Run python/scripts/prepare_models.py or pass --models-dir <dir>.");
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
    timings_sec["harmony_analysis"] = elapsed_sec(t0);
}

void StemSession::analyze_pitch_for_stem(StemKind stem) {
    const size_t idx = static_cast<size_t>(stem);
    const auto& sb   = active_stems()[idx];
    if (sb.empty()) return;

    const float fmin = (stem == StemKind::Bass) ? 36.0f : 65.0f;
    const float fmax = (stem == StemKind::Bass) ? 450.0f : 1350.0f;
    auto prev_at     = pitch_tracks[idx].autotune;
    auto prev_harms  = pitch_tracks[idx].harmonies;

    pitch_tracks[idx]          = analyze_stem_pitch(sb, fmin, fmax);
    pitch_tracks[idx].autotune = prev_at;
    if (prev_harms.empty()) {
        pitch_tracks[idx].harmonies = {
            {false, +2, 0.55f,  0.40f,  0.40f}, // +3rd Above (Right)
            {false, -2, 0.50f, -0.40f, -0.60f}, // -3rd Below (Left)
            {false, +4, 0.45f,  0.00f,  0.50f}, // +5th Above (Center)
        };
    } else {
        pitch_tracks[idx].harmonies = std::move(prev_harms);
    }
}

void StemSession::rerender_pitch_stem(StemKind stem) {
    const size_t idx = static_cast<size_t>(stem);
    const auto& src  = active_stems()[idx];
    if (src.empty() || !pitch_tracks[idx].has_active_edits()) {
        pitch_edited_stems[idx] = {};
        return;
    }
    pitch_edited_stems[idx] = synthesize_pitch_edited_stem(src, pitch_tracks[idx], harmony);
}

void StemSession::patch_pitch_stem(StemKind stem, double dirty_t0_sec, double dirty_t1_sec) {
    const size_t idx = static_cast<size_t>(stem);
    const auto& src  = active_stems()[idx];
    if (src.empty() || !pitch_tracks[idx].has_active_edits()) {
        pitch_edited_stems[idx] = {};
        return;
    }
    patch_pitch_edited_stem(src, pitch_edited_stems[idx], pitch_tracks[idx], harmony, dirty_t0_sec, dirty_t1_sec);
}

void StemSession::export_mixdown(
    const std::filesystem::path& output_path,
    ExportPreset                 preset,
    ExportFormat                 fmt) const {
    const auto& stems = active_stems();
    // Map duck regions to warped timeline if tempo warp is active
    std::array<std::vector<DuckRegion>, kNumStems> eff_ducks = stem_duck_regions;
    if (tempo_warp.enabled && !warp_map.empty()) {
        for (int s = 0; s < kNumStems; ++s) {
            eff_ducks[static_cast<size_t>(s)] = warp_duck_regions(stem_duck_regions[static_cast<size_t>(s)], warp_map, true);
        }
    }
    StereoBuffer mix = render_studio_mixdown(stems, eff_ducks, track_mixer, master, preset, &pitch_edited_stems);
    if (mix.empty()) {
        throw std::runtime_error("Cannot export mixdown: no separated stem audio present.");
    }
    save_audio_file(output_path, mix, fmt);
}

std::vector<std::filesystem::path> StemSession::export_stems(
    const std::filesystem::path& out_dir,
    ExportFormat                 fmt,
    bool                         include_silent,
    bool                         bake_fx_and_key) const {
    std::filesystem::create_directories(out_dir);
    std::vector<std::filesystem::path> written;

    const auto& stems = active_stems();
    const char* ext   = export_format_extension(fmt);
    const float total_semi = master.transpose_semitones + master.fine_cents * 0.01f;

    for (int s = 0; s < kNumStems; ++s) {
        const size_t idx = static_cast<size_t>(s);
        const auto& base = (!pitch_edited_stems[idx].empty()) ? pitch_edited_stems[idx] : stems[idx];
        if (base.empty()) continue;
        if (!include_silent && stem_rms_db[idx] < -55.0f) continue;

        StereoBuffer out_buf = base;
        auto ducks = stem_duck_regions[idx];
        if (tempo_warp.enabled && !warp_map.empty()) {
            ducks = warp_duck_regions(ducks, warp_map, true);
        }
        if (!ducks.empty()) {
            out_buf = apply_duck_regions(out_buf, ducks);
        }

        if (bake_fx_and_key) {
            const auto& mx = track_mixer[idx];
            if (mx.eq.enabled) {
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
            if (std::abs(master.speed - 1.0f) > 1e-4f || std::abs(total_semi) > 1e-4f) {
                out_buf = pitch_time_process_stereo(out_buf, master.speed, total_semi, master.preserve_formants);
            }
        }

        std::ostringstream fn;
        fn << std::setw(2) << std::setfill('0') << s << "_" << kStemRouting[idx].slug << ext;
        const auto dst = out_dir / fn.str();
        save_audio_file(dst, out_buf, fmt);
        written.push_back(dst);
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
            {"pitch_blobs", pitch_tracks[idx].blobs.size()},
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
    std::ifstream ifs(models_dir_ / "manifest.json");
    if (!ifs) {
        throw std::runtime_error("Failed to open " + (models_dir_ / "manifest.json").string());
    }
    const auto manifest = nlohmann::json::parse(ifs);
    const auto& files   = manifest.at("files");

    emit_init(0.25f, "Creating ggml-vulkan compute device...");
    engine_ = std::make_unique<VulkanEngine>(cfg_.vulkan_device, cfg_.force_cpu);

    if (files.contains("separator") && files["separator"].contains("path")) {
        const auto p = models_dir_ / files["separator"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(p)) sep_model_path_ = p;
    }
    if (sep_model_path_.empty() && std::filesystem::is_regular_file(models_dir_ / "deformer-s-f16.gguf")) {
        sep_model_path_ = models_dir_ / "deformer-s-f16.gguf";
    }

    if (files.contains("fast_separator") && files["fast_separator"].contains("path")) {
        const auto p = models_dir_ / files["fast_separator"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(p)) fast_sep_model_path_ = p;
    }
    if (fast_sep_model_path_.empty() && std::filesystem::is_regular_file(models_dir_ / "htdemucs-6s-f16.gguf")) {
        fast_sep_model_path_ = models_dir_ / "htdemucs-6s-f16.gguf";
    }

    if (files.contains("karaoke_separator") && files["karaoke_separator"].contains("path")) {
        const auto p = models_dir_ / files["karaoke_separator"].at("path").get<std::string>();
        if (std::filesystem::is_regular_file(p)) roformer_model_path_ = p;
    }
    if (roformer_model_path_.empty() && std::filesystem::is_regular_file(models_dir_ / "mel-band-roformer-vocal-f16.gguf")) {
        roformer_model_path_ = models_dir_ / "mel-band-roformer-vocal-f16.gguf";
    }

    beat_model_path_ = models_dir_ / files.at("beat_tracker").at("path").get<std::string>();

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
    SeparatorKind want = kind;
    if (want == SeparatorKind::RoFormerKaraoke && roformer_model_path_.empty()) {
        want = !fast_sep_model_path_.empty() ? SeparatorKind::HTDemucs6 : SeparatorKind::DeFormer12;
    }
    if (want == SeparatorKind::HTDemucs6 && fast_sep_model_path_.empty() && !sep_model_path_.empty()) {
        want = SeparatorKind::DeFormer12;
    }
    if (want == SeparatorKind::DeFormer12 && sep_model_path_.empty() && !fast_sep_model_path_.empty()) {
        want = SeparatorKind::HTDemucs6;
    }
    if (separator_ && loaded_sep_kind_ == want) return;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) throw PipelineCancelledException();

    separator_.reset();
    if (want == SeparatorKind::RoFormerKaraoke) {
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
    return separator_->separate(audio, sep_ctl);
}

StemSession StemPipeline::analyze_audio_file(
    const std::filesystem::path&     input_audio_path,
    const std::atomic<bool>*         cancel_flag,
    int                              gpu_yield_ms,
    PipelineDetailedProgressCallback detailed_cb) {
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
    PipelineDetailedProgressCallback detailed_cb) {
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

    const auto t_sep = std::chrono::steady_clock::now();
    const float sep_hi = session.tempo_warp.enabled ? 0.85f : 0.98f;
    session.stems_audio = separate_with_configured_backend(trimmed, cancel_flag, gpu_yield_ms, 0.06f, sep_hi, detailed_cb);
    check_cancel();

    for (int s = 0; s < kNumStems; ++s) {
        session.stem_rms_db[static_cast<size_t>(s)] = compute_rms_db(session.stems_audio[static_cast<size_t>(s)]);
        session.stem_duck_regions[static_cast<size_t>(s)].clear();
        session.pitch_edited_stems[static_cast<size_t>(s)] = {};
        session.pitch_tracks[static_cast<size_t>(s)]       = {};
    }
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
    if (session.stem_rms_db[static_cast<size_t>(StemKind::Vocals)] > -48.0f) {
        session.analyze_pitch_for_stem(StemKind::Vocals);
    }

    session.workflow_stage = WorkflowStage::Studio;
    char done_msg[192];
    std::snprintf(done_msg, sizeof(done_msg), "Decomposed %.1fs in %.2fs — Key: %s (%zu chords, %zu sections)",
                  session.duration_sec, sep_s,
                  session.harmony.analyzed ? session.harmony.key.label().c_str() : "N/A",
                  session.harmony.chords.size(), session.harmony.sections.size());
    report(1.0f, 1.0f, 5, "Studio Ready", done_msg, true);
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
