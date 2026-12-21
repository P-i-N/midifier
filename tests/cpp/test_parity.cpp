#include "core/audio_io.hpp"
#include "core/dsp.hpp"
#include "core/htdemucs.hpp"
#include "core/midi_io.hpp"
#include "core/models.hpp"
#include "core/muscriptor.hpp"
#include "core/postprocess.hpp"
#include "core/some_amt.hpp"
#include "core/vk_engine.hpp"

#include <algorithm>
#include <chrono>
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

        // 3b. MuScriptor Causal Transformer + KV-Cache + Log-Mel Parity against PyTorch
        if (std::filesystem::is_regular_file(golden_dir / "golden_muscriptor.gguf") &&
            std::filesystem::is_regular_file(models_dir / "muscriptor-tiny-f16.gguf")) {
            midifier::GgufWeightStore mgold;
            mgold.load(golden_dir / "golden_muscriptor.gguf", nullptr);

            midifier::MuScriptorBackend mus(vk_engine, models_dir / "muscriptor-tiny-f16.gguf");
            const auto wav_16k       = mgold.read_tensor_f32("muscriptor.wav_16k");
            const auto exp_mel       = mgold.read_tensor_f32("muscriptor.log_mel");
            const auto exp_pre       = mgold.read_tensor_f32("muscriptor.prefill_logits");
            const auto exp_dec       = mgold.read_tensor_f32("muscriptor.decode_logits");

            const auto act_mel = mus.compute_log_mel_chunk(wav_16k);
            require_parity("MuScriptor HTK Log-Mel 512", compare_vectors(act_mel, exp_mel), 0.99999, 0.25);

            const std::vector<int> inst_ids    = {8, 7};
            const std::vector<int> prompt_toks = {1135 + 33, 1004 + 45, 1134};
            const auto tr = mus.eval_chunk_parity(wav_16k, inst_ids, prompt_toks, 4);

            std::vector<float> act_pre(tr.prefill_logits.begin(), tr.prefill_logits.begin() + 1393);
            require_parity("Vulkan MuScriptor Prefill", compare_vectors(act_pre, exp_pre), 0.9995, 2e-2);

            std::vector<float> act_dec;
            act_dec.reserve(3 * 1393);
            for (int s = 0; s < 3; ++s) {
                const auto base = tr.decode_logits.begin() + static_cast<ptrdiff_t>(s * mus.vocab_size());
                act_dec.insert(act_dec.end(), base, base + 1393);
            }
            require_parity("Vulkan MuScriptor KV-Decode", compare_vectors(act_dec, exp_dec), 0.9995, 2e-2);
        }

        // 3f. Production HTDemucs 6-Stem Vulkan parity (when models/htdemucs-6s-f16.gguf + golden_htdemucs.gguf exist)
        const auto ht_gguf     = golden_dir.parent_path().parent_path() / "models" / "htdemucs-6s-f16.gguf";
        const auto ht_gold_path = golden_dir / "golden_htdemucs.gguf";
        if (std::filesystem::is_regular_file(ht_gguf) && std::filesystem::is_regular_file(ht_gold_path)) {
            midifier::GgufWeightStore ht_gold;
            ht_gold.load(ht_gold_path, nullptr);
            const auto in_audio  = ht_gold.read_tensor_f32("htdemucs.in_audio");  // [2, N]
            const auto exp_stems = ht_gold.read_tensor_f32("htdemucs.out_stems"); // [6, 2, N]
            const int  n_samp    = static_cast<int>(in_audio.size() / 2);

            midifier::HTDemucsSeparator ht(vk_engine, ht_gguf);
            const auto t0  = std::chrono::steady_clock::now();
            const auto out = ht.separate_raw_window(in_audio.data(), in_audio.data() + n_samp, n_samp);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            std::vector<float> act_flat;
            act_flat.reserve(exp_stems.size());
            for (int s = 0; s < 6; ++s) {
                act_flat.insert(act_flat.end(), out[static_cast<size_t>(s)].left.begin(), out[static_cast<size_t>(s)].left.end());
                act_flat.insert(act_flat.end(), out[static_cast<size_t>(s)].right.begin(), out[static_cast<size_t>(s)].right.end());
            }
            std::cout << "  [BENCH]  Vulkan HTDemucs 6-Stem 7.8s window: " << std::fixed << std::setprecision(3) << dt << "s\n";
            require_parity("Vulkan HTDemucs 6-Stem", compare_vectors(act_flat, exp_stems), 0.999, 2e-2);
        }

        // 3g. Production OpenVPI SOME Vocal Conformer Vulkan parity
        const auto some_gguf      = golden_dir.parent_path().parent_path() / "models" / "some-vocal-f16.gguf";
        const auto some_gold_path = golden_dir / "golden_some.gguf";
        if (std::filesystem::is_regular_file(some_gguf) && std::filesystem::is_regular_file(some_gold_path)) {
            midifier::GgufWeightStore sg;
            sg.load(some_gold_path, nullptr);
            const auto wav_in     = sg.read_tensor_f32("input_audio");
            const auto exp_mel    = sg.read_tensor_f32("expected_mel");
            const auto exp_probs  = sg.read_tensor_f32("expected_probs");
            const auto exp_bounds = sg.read_tensor_f32("expected_bounds");
            const int  n_frames   = static_cast<int>(exp_bounds.size());

            midifier::SomeVocalBackend some(vk_engine, some_gguf);
            const auto act_mel = some.compute_log_mel(wav_in);
            require_parity("SOME HTK Log-Mel 80", compare_vectors(act_mel, exp_mel), 0.99999, 1e-2);

            const auto t0 = std::chrono::steady_clock::now();
            const auto [act_probs, act_bounds] = some.eval_mel(act_mel, n_frames);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  [BENCH]  Vulkan OpenVPI SOME 2.5s vocal: " << std::fixed << std::setprecision(3) << dt << "s\n";
            require_parity("Vulkan SOME Probs", compare_vectors(act_probs, exp_probs), 0.9995, 2e-2);
            require_parity("Vulkan SOME Bounds", compare_vectors(act_bounds, exp_bounds), 0.9990, 2e-2);

            auto [notes, bends] = midifier::decode_some_posteriors(act_probs, act_bounds, n_frames, 44100.0 / 512.0);
            if (notes.size() < 2 || notes[0].pitch != 69 || notes[1].pitch != 72) {
                throw std::runtime_error("SOME decoded unexpected pitches on golden vocal clip");
            }
            std::cout << "  [PASS]   SOME Decoded Notes: " << notes.size() << " notes (pitches "
                      << notes[0].pitch << ", " << notes[1].pitch << "), " << bends.size() << " pitch bends\n";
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
