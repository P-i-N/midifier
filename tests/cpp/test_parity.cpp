#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/midi_io.hpp"
#include "core/models.hpp"
#include "core/postprocess.hpp"
#include "core/vk_engine.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct ParityStats {
    double max_abs_err = 0.0;
    double cosine_sim  = 1.0;
};

ParityStats compare_vectors(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(
            "Size mismatch: actual=" + std::to_string(actual.size()) +
            " vs expected=" + std::to_string(expected.size()));
    }
    double max_err = 0.0;
    double dot     = 0.0;
    double na      = 0.0;
    double nb      = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double b = expected[i];
        max_err        = std::max(max_err, std::abs(a - b));
        dot += a * b;
        na  += a * a;
        nb  += b * b;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    const double cos_s = (denom > 1e-15) ? (dot / denom) : 1.0;
    return {max_err, cos_s};
}

void require_parity(
    const std::string& label,
    const ParityStats& st,
    double             min_cos,
    double             max_err_limit) {
    std::cout << std::fixed << std::setprecision(6)
              << "  [PARITY] " << std::setw(28) << std::left << label
              << " cosine_sim=" << st.cosine_sim
              << "  max_abs_err=" << st.max_abs_err << "\n";
    if (st.cosine_sim < min_cos || st.max_abs_err > max_err_limit) {
        throw std::runtime_error(
            "Parity check FAILED for " + label + " (cos=" + std::to_string(st.cosine_sim) +
            ", max_err=" + std::to_string(st.max_abs_err) + ")");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::filesystem::path golden_dir = (argc >= 2)
            ? std::filesystem::path(argv[1])
            : (std::filesystem::current_path() / "tests" / "golden");

        if (!std::filesystem::is_regular_file(golden_dir / "golden_tensors.gguf")) {
            std::cerr << "Missing golden fixtures at " << golden_dir
                      << ". Run python/scripts/dump_golden.py first.\n";
            return 1;
        }

        // 1. Initialize pure Vulkan compute engine (must run on GPU!)
        midifier::VulkanEngine vk_engine(/*vk_device_index=*/0, /*force_cpu=*/false);
        std::cout << "[test_parity] Vulkan Device: " << vk_engine.device_name()
                  << " (VRAM total=" << (vk_engine.vram_total_bytes() / (1024 * 1024)) << " MiB)\n";
        if (!vk_engine.is_vulkan()) {
            throw std::runtime_error("Expected pure Vulkan backend!");
        }

        midifier::GgufWeightStore golden;
        golden.load(golden_dir / "golden_tensors.gguf", nullptr);

        // 2. PocketFFT STFT & iSTFT parity against Python/PyTorch
        {
            const auto clip = golden.read_tensor_f32("dsp.clip_1s_stereo"); // [2, 44100]
            std::vector<float> ch0(clip.begin(), clip.begin() + 44100);
            std::vector<float> ch1(clip.begin() + 44100, clip.end());
            const auto win  = midifier::periodic_hann_window(4096);
            const auto sp0  = midifier::stft_1d(ch0, 4096, 1024, win, /*normalized=*/true, /*center=*/true);
            const auto sp1  = midifier::stft_1d(ch1, 4096, 1024, win, /*normalized=*/true, /*center=*/true);

            std::vector<float> stft_re = sp0.real;
            stft_re.insert(stft_re.end(), sp1.real.begin(), sp1.real.end());
            std::vector<float> stft_im = sp0.imag;
            stft_im.insert(stft_im.end(), sp1.imag.begin(), sp1.imag.end());

            require_parity("DSP PocketFFT STFT (real)", compare_vectors(stft_re, golden.read_tensor_f32("dsp.stft_1s_real")), 0.99999, 2e-4);
            require_parity("DSP PocketFFT STFT (imag)", compare_vectors(stft_im, golden.read_tensor_f32("dsp.stft_1s_imag")), 0.99999, 2e-4);

            auto rec0 = midifier::istft_1d(sp0, 4096, 1024, win, 44100, /*normalized=*/true, /*center=*/true);
            auto rec1 = midifier::istft_1d(sp1, 4096, 1024, win, 44100, /*normalized=*/true, /*center=*/true);
            rec0.insert(rec0.end(), rec1.begin(), rec1.end());
            require_parity("DSP PocketFFT iSTFT", compare_vectors(rec0, golden.read_tensor_f32("dsp.istft_1s_recon")), 0.99999, 2e-4);
        }

        // 3. ggml-vulkan Neural Graph Parity against PyTorch golden fixtures
        const auto models_dir = golden_dir / "models";

        {
            midifier::BasicPitchBackend bp(vk_engine, models_dir / "basic-pitch-f32.gguf");
            const auto bp_in = golden.read_tensor_f32("nn.basic_pitch.input"); // [1, 1, 64, 264]
            auto [onset, frame, contour] = bp.eval_tiny_graph(bp_in, 64);
            require_parity("Vulkan BasicPitch Onset", compare_vectors(onset, golden.read_tensor_f32("nn.basic_pitch.onset")), 0.9999, 5e-4);
            require_parity("Vulkan BasicPitch Frame", compare_vectors(frame, golden.read_tensor_f32("nn.basic_pitch.frame")), 0.9999, 5e-4);
            require_parity("Vulkan BasicPitch Contour", compare_vectors(contour, golden.read_tensor_f32("nn.basic_pitch.contour")), 0.9999, 5e-4);
        }

        {
            midifier::AdtofBackend adtof(vk_engine, models_dir / "adtof-f16.gguf");
            const auto ad_in     = golden.read_tensor_f32("nn.adtof.input");
            const auto exp_probs = golden.read_tensor_f32("nn.adtof.probs");
            const int n_frames   = static_cast<int>(exp_probs.size() / 5);
            const auto probs     = adtof.eval_frames(ad_in, n_frames);
            require_parity("Vulkan ADTOF Conv+BiGRU", compare_vectors(probs, exp_probs), 0.9995, 2e-2);
        }

        {
            midifier::BeatThisTracker bt(vk_engine, models_dir / "beat-this-final0-f16.gguf");
            const auto bt_in    = golden.read_tensor_f32("nn.beat_this.input");
            const auto exp_beat = golden.read_tensor_f32("nn.beat_this.beat_logits");
            const auto exp_down = golden.read_tensor_f32("nn.beat_this.downbeat_logits");
            const int n_frames  = static_cast<int>(exp_beat.size());
            auto [b_log, d_log] = bt.eval_chunk(bt_in, n_frames);
            require_parity("Vulkan beat_this Beat", compare_vectors(b_log, exp_beat), 0.9995, 2e-2);
            require_parity("Vulkan beat_this Downbeat", compare_vectors(d_log, exp_down), 0.9995, 2e-2);
        }

        {
            midifier::DeFormerSeparator def(vk_engine, models_dir / "deformer-s-f16.gguf");
            const auto sp_in     = golden.read_tensor_f32("nn.deformer.spec_ri"); // [4, 64, 44]
            const auto exp_masks = golden.read_tensor_f32("nn.deformer.stem_masks");
            const int t_frames   = static_cast<int>(sp_in.size() / (4 * 64));
            const auto masks     = def.eval_tiny_graph(sp_in, 64, t_frames);
            require_parity("Vulkan DeFormer FIS-RoPE", compare_vectors(masks, exp_masks), 0.9995, 2e-2);
        }

        // 4. SMF Type 1 MIDI writer & Two-Layer Overlay smoke check
        {
            const auto grid = midifier::build_tempo_grid({0.0, 0.5, 1.0, 1.5, 2.0}, {0.0, 2.0}, 2.5, true);
            midifier::MidiTrackData trk;
            trk.stem         = midifier::StemKind::Piano;
            trk.name         = "Piano";
            trk.midi_channel = 0;
            trk.gm_program   = 0;
            trk.notes.push_back({60, 0.0, 0.45, 100, 1.0f, 0, false});
            trk.notes.push_back({64, 0.5, 0.95, 100, 1.0f, 1, false});

            const auto tmp_mid = std::filesystem::temp_directory_path() / "midifier_ctest_check.mid";
            midifier::write_smf_type1(tmp_mid, grid, {trk});
            std::ifstream ifs(tmp_mid, std::ios::binary);
            char magic[4]{};
            ifs.read(magic, 4);
            if (std::string(magic, 4) != "MThd") {
                throw std::runtime_error("Invalid SMF MThd header");
            }
            std::filesystem::remove(tmp_mid);
        }

        std::cout << "[test_parity] ALL VULKAN & DSP GOLDEN PARITY CHECKS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[test_parity] FAILURE: " << ex.what() << "\n";
        return 1;
    }
}
