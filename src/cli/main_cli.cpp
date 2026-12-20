#include "core/pipeline.hpp"

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " <input-audio> -o <output.mid> [options]\n\n"
        << "Options:\n"
        << "  -o, --output <file.mid>       Output Standard MIDI File (Type 1)\n"
        << "  --models-dir <dir>            Path to offline models/ directory (default: auto-discover)\n"
        << "  --export-stems <dir>          Export active separated stereo WAV stems\n"
        << "  --summary-json <file.json>    Write JSON benchmark & track report\n"
        << "  --energy-gate-db <dB>         RMS gate in dBFS for silent stems (default: -45.0)\n"
        << "  --onset-threshold <0..1>      Note onset threshold (default: 0.50)\n"
        << "  --frame-threshold <0..1>      Note sustain frame threshold (default: 0.30)\n"
        << "  --quantize <grid>             off | 1/4 | 1/8 | 1/16 | 1/8T | 1/16T | auto (default: 1/16)\n"
        << "  --quantize-strength <0..1>    Soft quantize pull (default: 0.65)\n"
        << "  --fixed-tempo                 Export constant median BPM instead of dynamic tempo map\n"
        << "  --no-debleed                  Disable sibling cross-stem harmonic bleed suppression\n"
        << "  --vk-device <idx>             Vulkan compute device index (default: 0)\n"
        << "  --cpu-only                    Force CPU backend instead of Vulkan GPU\n"
        << "  -h, --help                    Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::filesystem::path input_path;
    std::filesystem::path output_mid;
    std::filesystem::path export_stems_dir;
    std::filesystem::path summary_json;
    midifier::PipelineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value after " + arg);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-o" || arg == "--output") {
            output_mid = next_arg();
        } else if (arg == "--models-dir") {
            cfg.models_dir = next_arg();
        } else if (arg == "--export-stems") {
            export_stems_dir = next_arg();
        } else if (arg == "--summary-json") {
            summary_json = next_arg();
        } else if (arg == "--energy-gate-db") {
            cfg.cleanup.energy_gate_db = std::stof(next_arg());
        } else if (arg == "--onset-threshold") {
            cfg.cleanup.onset_threshold = std::stof(next_arg());
        } else if (arg == "--frame-threshold") {
            cfg.cleanup.frame_threshold = std::stof(next_arg());
        } else if (arg == "--quantize") {
            cfg.cleanup.quantize_subdivision = next_arg();
        } else if (arg == "--quantize-strength") {
            cfg.cleanup.quantize_strength = std::stof(next_arg());
        } else if (arg == "--fixed-tempo") {
            cfg.dynamic_tempo = false;
        } else if (arg == "--no-debleed") {
            cfg.cleanup.debleed_enabled = false;
        } else if (arg == "--vk-device") {
            cfg.vulkan_device = std::stoi(next_arg());
        } else if (arg == "--cpu-only") {
            cfg.force_cpu = true;
        } else if (!arg.empty() && arg[0] != '-' && input_path.empty()) {
            input_path = arg;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || output_mid.empty()) {
        std::cerr << "Error: both <input-audio> and -o <output.mid> are required.\n";
        print_usage(argv[0]);
        return 1;
    }

    try {
        midifier::MidifierPipeline pipeline(cfg);
        std::cout << "[midifier-cli] Compute Backend : "
                  << (pipeline.engine().is_vulkan() ? "Vulkan (" : "CPU (")
                  << pipeline.engine().device_name() << ")\n"
                  << "[midifier-cli] Models Directory: " << pipeline.models_dir().string() << "\n";

        const auto session = pipeline.run_file(input_path);
        session.export_midi(output_mid);

        size_t active_tracks = 0;
        size_t total_notes   = 0;
        for (const auto& t : session.tracks) {
            if (!t.gated && !t.notes.empty()) {
                ++active_tracks;
                total_notes += t.notes.size();
            }
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "[midifier-cli] Wrote " << output_mid.string()
                  << " | " << session.beat_grid.median_bpm << " BPM ("
                  << session.beat_grid.beats_per_bar << "/" << session.beat_grid.beat_unit << ") | "
                  << active_tracks << " active tracks, " << total_notes << " MIDI notes\n"
                  << "[midifier-cli] Timings: separation=" << session.timings_sec.at("separation") << "s"
                  << ", beat=" << session.timings_sec.at("beat_tracking") << "s"
                  << ", amt=" << session.timings_sec.at("amt_transcription") << "s"
                  << ", post=" << std::setprecision(4) << session.timings_sec.at("postprocess") << "s"
                  << " (total=" << std::setprecision(2) << session.timings_sec.at("total") << "s)\n";

        if (!export_stems_dir.empty()) {
            const auto stems = session.export_stems(export_stems_dir);
            std::cout << "[midifier-cli] Exported " << stems.size() << " active stems to "
                      << export_stems_dir.string() << "\n";
        }
        if (!summary_json.empty()) {
            session.save_summary_json(summary_json);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[midifier-cli] Error: " << ex.what() << "\n";
        return 1;
    }
}
