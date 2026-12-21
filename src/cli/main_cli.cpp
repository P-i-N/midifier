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
        << "  --separator <model>           Stem separator: deformer (12-stem, default), hybrid (HTDemucs->DeFormer), or htdemucs (6-stem, ~50x faster)\n"
        << "  --amt-model <model>           Default MIDI model for compatible stems: auto, muscriptor, basic_pitch, some_vocal, adtof\n"
        << "  --track-model <stem>:<model>  Per-track MIDI model override (repeatable, e.g. vocals:some_vocal strings:basic_pitch)\n"
        << "  --no-auto-prune               Disable 4-probe silent-stem auto-pruning in DeFormer Stage B\n"
        << "  --fast                        Fast mode: 25% window overlap (~1.5x faster separation)\n"
        << "  --turbo                       Turbo mode: 12.5% window overlap (~1.7x faster separation)\n"
        << "  --overlap <0.10..0.50>        Custom DeFormer overlap ratio (default: 0.50)\n"
        << "  --stems <preset|csv>          Stems to decode: default (10, no Sitar), musical (11), band (7), core4 (4), all (12), or csv slugs\n"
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
        } else if (arg == "--separator") {
            const std::string val = next_arg();
            if (val == "htdemucs" || val == "htdemucs_6s" || val == "fast") {
                cfg.separator_kind = midifier::SeparatorKind::HTDemucs6;
            } else if (val == "hybrid" || val == "smart") {
                cfg.separator_kind = midifier::SeparatorKind::Hybrid;
            } else if (val == "deformer" || val == "deformer_s" || val == "detailed") {
                cfg.separator_kind = midifier::SeparatorKind::DeFormer12;
            } else {
                std::cerr << "Unknown --separator model: " << val << " (use 'htdemucs', 'hybrid', or 'deformer')\n";
                return 1;
            }
        } else if (arg == "--amt-model") {
            const std::string val = next_arg();
            const auto mk = midifier::amt_model_from_slug(val);
            if (mk == midifier::AmtModelKind::Auto && val != "auto") {
                std::cerr << "Unknown --amt-model: " << val << " (use auto, muscriptor, basic_pitch, some_vocal, or adtof)\n";
                return 1;
            }
            for (int k = 0; k < midifier::kNumStems; ++k) {
                const auto sk = static_cast<midifier::StemKind>(k);
                if (midifier::amt_model_supports_stem(mk, sk)) {
                    cfg.track_amt_model[static_cast<size_t>(k)] = mk;
                }
            }
        } else if (arg == "--track-model") {
            const std::string val = next_arg();
            const size_t colon    = val.find(':');
            if (colon == std::string::npos) {
                std::cerr << "Invalid --track-model syntax (expected <stem>:<model>): " << val << "\n";
                return 1;
            }
            const std::string stem_tok  = val.substr(0, colon);
            const std::string model_tok = val.substr(colon + 1);
            int stem_idx = -1;
            for (int k = 0; k < midifier::kNumStems; ++k) {
                if (stem_tok == midifier::kStemRouting[static_cast<size_t>(k)].slug) {
                    stem_idx = k;
                    break;
                }
            }
            if (stem_idx < 0) {
                std::cerr << "Unknown stem slug in --track-model: " << stem_tok << "\n";
                return 1;
            }
            const auto mk = midifier::amt_model_from_slug(model_tok);
            if (mk == midifier::AmtModelKind::Auto && model_tok != "auto") {
                std::cerr << "Unknown model in --track-model: " << model_tok << "\n";
                return 1;
            }
            if (!midifier::amt_model_supports_stem(mk, static_cast<midifier::StemKind>(stem_idx))) {
                std::cerr << "Model '" << model_tok << "' does not support stem '" << stem_tok << "'\n";
                return 1;
            }
            cfg.track_amt_model[static_cast<size_t>(stem_idx)] = mk;
        } else if (arg == "--no-auto-prune") {
            cfg.auto_prune_silent_stems = false;
        } else if (arg == "--fast") {
            cfg.separation_overlap = 0.25f;
        } else if (arg == "--turbo") {
            cfg.separation_overlap = 0.125f;
        } else if (arg == "--overlap") {
            cfg.separation_overlap = std::stof(next_arg());
        } else if (arg == "--stems") {
            const std::string val = next_arg();
            if (val == "all") {
                cfg.stem_decode_mask = midifier::kStemMaskAll12;
            } else if (val == "default") {
                cfg.stem_decode_mask = midifier::kStemMaskDefault10;
            } else if (val == "musical") {
                cfg.stem_decode_mask = midifier::kStemMaskMusical11;
            } else if (val == "band") {
                cfg.stem_decode_mask = midifier::kStemMaskBand7;
            } else if (val == "core4") {
                cfg.stem_decode_mask = midifier::kStemMaskCore4;
            } else {
                uint16_t mask = 0;
                size_t start  = 0;
                while (start <= val.size()) {
                    const size_t comma = val.find(',', start);
                    const std::string tok = (comma == std::string::npos) ? val.substr(start) : val.substr(start, comma - start);
                    bool matched = false;
                    for (int k = 0; k < midifier::kNumStems; ++k) {
                        if (tok == midifier::kStemRouting[static_cast<size_t>(k)].slug) {
                            mask |= static_cast<uint16_t>(1u << k);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !tok.empty()) {
                        std::cerr << "Unknown stem slug in --stems: " << tok << "\n";
                        return 1;
                    }
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (mask == 0) {
                    std::cerr << "Error: --stems selected zero stems.\n";
                    return 1;
                }
                cfg.stem_decode_mask = mask;
            }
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
