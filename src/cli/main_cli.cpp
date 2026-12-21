#include "core/audio_io.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::cout
        << "Stem — Native Vulkan Stem Decomposer, Karaoke, Tempo-Warp & Pitch Studio CLI\n"
        << "Usage:\n"
        << "  " << argv0 << " <input_audio> [options]\n\n"
        << "Options:\n"
        << "  -o, --out <file>          Export studio/karaoke mixdown (.wav or .flac)\n"
        << "  --preset <name>           Mixdown preset: karaoke|acapella|no-guitar|no-drums|no-bass|no-piano|mix (default: karaoke)\n"
        << "  --format <fmt>            Audio format: wav16|wav24|wav32f|flac16|flac24 (default: wav24)\n"
        << "  --stems-dir <dir>         Export individual separated stems to directory\n"
        << "  --save-project <file>     Save self-contained .stem project bundle\n"
        << "  --summary <file.json>     Save JSON timing, tempo & stem summary\n"
        << "  --separator <kind>        htdemucs (default) | hybrid | deformer | roformer | roformer-hybrid\n"
        << "  --overlap <float>         Window overlap 0.125..0.50 (default: 0.25)\n"
        << "  --warp-bpm <bpm>          Phase-locked straighten all stems to constant target BPM\n"
        << "  --speed <float>           Playback/export speed 0.50..1.50 (default: 1.0)\n"
        << "  --transpose <semi>        Master transpose in semitones -12..+12 (default: 0)\n"
        << "  --models-dir <dir>        Override offline GGUF models directory\n"
        << "  --vulkan-device <idx>     Vulkan GPU device index (default: 0)\n"
        << "  --cpu                     Force ggml CPU fallback\n"
        << "  -h, --help                Show this help\n";
}

stem::SeparatorKind parse_separator(const std::string& s) {
    if (s == "deformer" || s == "deformer12") return stem::SeparatorKind::DeFormer12;
    if (s == "hybrid") return stem::SeparatorKind::Hybrid;
    if (s == "roformer" || s == "karaoke") return stem::SeparatorKind::RoFormerKaraoke;
    if (s == "roformer-hybrid" || s == "roformer_hybrid") return stem::SeparatorKind::RoFormerHybrid;
    return stem::SeparatorKind::HTDemucs6;
}

stem::ExportPreset parse_preset(const std::string& s) {
    if (s == "acapella" || s == "vocals") return stem::ExportPreset::Acapella;
    if (s == "no-guitar" || s == "guitar") return stem::ExportPreset::NoGuitar;
    if (s == "no-drums" || s == "drums") return stem::ExportPreset::NoDrums;
    if (s == "no-bass" || s == "bass") return stem::ExportPreset::NoBass;
    if (s == "no-piano" || s == "piano") return stem::ExportPreset::NoPiano;
    if (s == "mix" || s == "custom") return stem::ExportPreset::CustomMix;
    return stem::ExportPreset::Karaoke;
}

stem::ExportFormat parse_format(const std::string& s) {
    if (s == "wav16") return stem::ExportFormat::Wav16;
    if (s == "wav32f" || s == "wav32") return stem::ExportFormat::Wav32F;
    if (s == "flac16") return stem::ExportFormat::Flac16;
    if (s == "flac24" || s == "flac") return stem::ExportFormat::Flac24;
    return stem::ExportFormat::Wav24;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::filesystem::path input_path;
    std::filesystem::path out_mix_path;
    std::filesystem::path stems_dir;
    std::filesystem::path save_proj_path;
    std::filesystem::path summary_path;
    stem::PipelineConfig  cfg;
    stem::ExportPreset    preset = stem::ExportPreset::Karaoke;
    stem::ExportFormat    fmt    = stem::ExportFormat::Wav24;
    bool                  warp_enabled = false;
    double                warp_bpm     = 0.0;
    float                 speed        = 1.0f;
    float                 transpose    = 0.0f;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((arg == "-o" || arg == "--out") && i + 1 < argc) {
            out_mix_path = argv[++i];
        } else if (arg == "--preset" && i + 1 < argc) {
            preset = parse_preset(argv[++i]);
        } else if (arg == "--format" && i + 1 < argc) {
            fmt = parse_format(argv[++i]);
        } else if (arg == "--stems-dir" && i + 1 < argc) {
            stems_dir = argv[++i];
        } else if (arg == "--save-project" && i + 1 < argc) {
            save_proj_path = argv[++i];
        } else if (arg == "--summary" && i + 1 < argc) {
            summary_path = argv[++i];
        } else if (arg == "--separator" && i + 1 < argc) {
            cfg.separator_kind = parse_separator(argv[++i]);
        } else if (arg == "--overlap" && i + 1 < argc) {
            cfg.separation_overlap = std::clamp(std::stof(argv[++i]), 0.10f, 0.50f);
        } else if (arg == "--warp-bpm" && i + 1 < argc) {
            warp_enabled = true;
            warp_bpm     = std::stod(argv[++i]);
        } else if (arg == "--speed" && i + 1 < argc) {
            speed = std::clamp(std::stof(argv[++i]), 0.50f, 1.50f);
        } else if (arg == "--transpose" && i + 1 < argc) {
            transpose = std::clamp(std::stof(argv[++i]), -12.0f, 12.0f);
        } else if (arg == "--models-dir" && i + 1 < argc) {
            cfg.models_dir = argv[++i];
        } else if (arg == "--vulkan-device" && i + 1 < argc) {
            cfg.vulkan_device = std::stoi(argv[++i]);
        } else if (arg == "--cpu") {
            cfg.force_cpu = true;
        } else if (!arg.empty() && arg[0] != '-') {
            input_path = arg;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 2;
        }
    }

    if (input_path.empty()) {
        std::cerr << "Error: missing input audio path.\n";
        print_usage(argv[0]);
        return 2;
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        stem::StemPipeline pipeline(cfg);
        std::cout << "[stem-cli] Compute device: " << pipeline.engine().device_name() << "\n";
        std::cout << "[stem-cli] Separator: " << stem::separator_kind_display_name(cfg.separator_kind) << "\n";

        auto session = pipeline.analyze_audio_file(input_path);
        std::cout << "[stem-cli] Detected " << std::fixed << std::setprecision(2)
                  << session.beat_grid.median_bpm << " BPM ("
                  << session.beat_grid.beats_per_bar << "/" << session.beat_grid.beat_unit << ")\n";

        if (warp_enabled) {
            session.tempo_warp.enabled    = true;
            session.tempo_warp.target_bpm = (warp_bpm > 1.0) ? warp_bpm : std::round(session.beat_grid.median_bpm);
            std::cout << "[stem-cli] Tempo straighten target: " << session.tempo_warp.target_bpm << " BPM\n";
        }
        session.master.speed               = speed;
        session.master.transpose_semitones = transpose;

        pipeline.separate_stems(session, nullptr, 0, [](const stem::PipelineProgressUpdate& u) {
            if (u.is_log_event) {
                std::cout << "[stem-cli] [" << std::setw(3) << static_cast<int>(u.overall_progress * 100.0f)
                          << "%] " << u.headline << " — " << u.detail << "\n";
            }
        });

        if (!out_mix_path.empty()) {
            session.export_mixdown(out_mix_path, preset, fmt);
            std::cout << "[stem-cli] Exported " << stem::export_preset_label(preset)
                      << " (" << stem::export_format_label(fmt) << ") -> " << out_mix_path.string() << "\n";
        }
        if (!stems_dir.empty()) {
            auto files = session.export_stems(stems_dir, fmt, false, true);
            std::cout << "[stem-cli] Exported " << files.size() << " stems -> " << stems_dir.string() << "\n";
        }
        if (!save_proj_path.empty()) {
            stem::StemProject proj;
            proj.session = session;
            stem::save_project(save_proj_path, proj, true);
            std::cout << "[stem-cli] Saved project -> " << save_proj_path.string() << "\n";
        }
        if (!summary_path.empty()) {
            session.save_summary_json(summary_path);
        }

        const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[stem-cli] Done in " << std::fixed << std::setprecision(2) << total_s << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem-cli] Error: " << e.what() << "\n";
        return 1;
    }
}
