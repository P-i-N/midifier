#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/htdemucs.hpp"
#include "core/model_converter.hpp"
#include "core/model_setup.hpp"
#include "core/models.hpp"
#include "core/roformer.hpp"
#include "core/sections.hpp"
#include "core/stem_fission.hpp"
#include "core/time_stretch.hpp"
#include "core/vk_engine.hpp"
#include "core/youtube_dl.hpp"
#include "core/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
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
    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double b = expected[i];
        max_err        = std::max(max_err, std::abs(a - b));
        dot += a * b;
        na  += a * a;
        nb  += b * b;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return {max_err, (denom > 1e-15) ? (dot / denom) : 1.0};
}

void require_parity(const std::string& label, const ParityStats& st, double min_cos, double max_err_limit) {
    std::cout << std::fixed << std::setprecision(6)
              << "  [PARITY] " << std::setw(28) << std::left << label
              << " cosine_sim=" << st.cosine_sim
              << "  max_abs_err=" << st.max_abs_err << "\n";
    if (st.cosine_sim < min_cos || st.max_abs_err > max_err_limit) {
        throw std::runtime_error("Parity check FAILED for " + label);
    }
}

void require_cond(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("Assertion FAILED: " + msg);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::filesystem::path golden_dir = (argc >= 2)
            ? std::filesystem::path(argv[1])
            : (std::filesystem::current_path() / "tests" / "golden");

        // 1. Initialize pure Vulkan compute engine
        stem::VulkanEngine vk_engine(/*vk_device_index=*/0, /*force_cpu=*/false);
        std::cout << "[stem_test_core] Vulkan Device: " << vk_engine.device_name()
                  << " (VRAM=" << (vk_engine.vram_total_bytes() / (1024 * 1024)) << " MiB)\n";
        require_cond(vk_engine.is_vulkan(), "Expected pure Vulkan backend!");

        if (std::filesystem::is_regular_file(golden_dir / "golden_tensors.gguf")) {
            stem::GgufWeightStore golden;
            golden.load(golden_dir / "golden_tensors.gguf", nullptr);

            // 2. PocketFFT STFT & iSTFT parity
            {
                const auto clip = golden.read_tensor_f32("dsp.clip_1s_stereo");
                std::vector<float> ch0(clip.begin(), clip.begin() + 44100);
                std::vector<float> ch1(clip.begin() + 44100, clip.end());
                const auto win = stem::periodic_hann_window(4096);
                const auto sp0 = stem::stft_1d(ch0, 4096, 1024, win, true, true);
                const auto sp1 = stem::stft_1d(ch1, 4096, 1024, win, true, true);

                std::vector<float> stft_re = sp0.real;
                stft_re.insert(stft_re.end(), sp1.real.begin(), sp1.real.end());
                std::vector<float> stft_im = sp0.imag;
                stft_im.insert(stft_im.end(), sp1.imag.begin(), sp1.imag.end());
                require_parity("DSP PocketFFT STFT (real)", compare_vectors(stft_re, golden.read_tensor_f32("dsp.stft_1s_real")), 0.99999, 2e-4);
                require_parity("DSP PocketFFT STFT (imag)", compare_vectors(stft_im, golden.read_tensor_f32("dsp.stft_1s_imag")), 0.99999, 2e-4);

                auto rec0 = stem::istft_1d(sp0, 4096, 1024, win, 44100, true, true);
                auto rec1 = stem::istft_1d(sp1, 4096, 1024, win, 44100, true, true);
                rec0.insert(rec0.end(), rec1.begin(), rec1.end());
                require_parity("DSP PocketFFT iSTFT", compare_vectors(rec0, golden.read_tensor_f32("dsp.istft_1s_recon")), 0.99999, 2e-4);
            }

            // 3. BeatThis! & DeFormer-S ggml-vulkan Golden Parity
            const auto models_dir = golden_dir / "models";
            if (std::filesystem::is_regular_file(models_dir / "beat-this-final0-f16.gguf")) {
                stem::BeatThisTracker bt(vk_engine, models_dir / "beat-this-final0-f16.gguf");
                const auto bt_in    = golden.read_tensor_f32("nn.beat_this.input");
                const auto exp_beat = golden.read_tensor_f32("nn.beat_this.beat_logits");
                const auto exp_down = golden.read_tensor_f32("nn.beat_this.downbeat_logits");
                auto [b_log, d_log] = bt.eval_chunk(bt_in, static_cast<int>(exp_beat.size()));
                require_parity("Vulkan beat_this Beat", compare_vectors(b_log, exp_beat), 0.9995, 2e-2);
                require_parity("Vulkan beat_this Downbeat", compare_vectors(d_log, exp_down), 0.9995, 2e-2);
            }

            if (std::filesystem::is_regular_file(models_dir / "deformer-s-f16.gguf")) {
                stem::DeFormerSeparator def(vk_engine, models_dir / "deformer-s-f16.gguf");
                const auto sp_in     = golden.read_tensor_f32("nn.deformer.spec_ri");
                const auto exp_masks = golden.read_tensor_f32("nn.deformer.stem_masks");
                const auto masks     = def.eval_tiny_graph(sp_in, 64, static_cast<int>(sp_in.size() / (4 * 64)));
                require_parity("Vulkan DeFormer FIS-RoPE", compare_vectors(masks, exp_masks), 0.9995, 2e-2);
            }
        }

        // 4. Production HTDemucs 6-Stem Vulkan parity
        const auto ht_gguf      = golden_dir.parent_path().parent_path() / "models" / "htdemucs-6s-f16.gguf";
        const auto ht_gold_path = golden_dir / "golden_htdemucs.gguf";
        if (std::filesystem::is_regular_file(ht_gguf) && std::filesystem::is_regular_file(ht_gold_path)) {
            stem::GgufWeightStore ht_gold;
            ht_gold.load(ht_gold_path, nullptr);
            const auto in_audio  = ht_gold.read_tensor_f32("htdemucs.in_audio");
            const auto exp_stems = ht_gold.read_tensor_f32("htdemucs.out_stems");
            const int  n_samp    = static_cast<int>(in_audio.size() / 2);

            stem::HTDemucsSeparator ht(vk_engine, ht_gguf);
            const auto t0   = std::chrono::steady_clock::now();
            const auto out  = ht.separate_raw_window(in_audio.data(), in_audio.data() + n_samp, n_samp);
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

        // 4b. Production Mel-Band RoFormer (KimberleyJSN MIT) Vulkan parity
        const auto rf_gguf      = golden_dir.parent_path().parent_path() / "models" / "mel-band-roformer-vocal-f16.gguf";
        const auto rf_gold_path = golden_dir / "golden_roformer.gguf";
        if (std::filesystem::is_regular_file(rf_gguf) && std::filesystem::is_regular_file(rf_gold_path)) {
            stem::GgufWeightStore rf_gold;
            rf_gold.load(rf_gold_path, nullptr);
            const auto in_audio   = rf_gold.read_tensor_f32("roformer.in_audio");
            const auto exp_vocals = rf_gold.read_tensor_f32("roformer.out_vocals");
            const int  n_samp     = static_cast<int>(in_audio.size() / 2);

            stem::MelBandRoFormerSeparator rf(vk_engine, rf_gguf);
            const auto t0   = std::chrono::steady_clock::now();
            const auto vox  = rf.separate_vocals_window(in_audio.data(), in_audio.data() + n_samp, n_samp);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            std::vector<float> act_flat = vox.left;
            act_flat.insert(act_flat.end(), vox.right.begin(), vox.right.end());
            std::cout << "  [BENCH]  Vulkan Mel-Band RoFormer 1.0s window: " << std::fixed << std::setprecision(3) << dt << "s\n";
            require_parity("Vulkan Mel-Band RoFormer", compare_vectors(act_flat, exp_vocals), 0.999, 2e-2);

            // Also verify lossless mix - vocals = instrumental reconstruction via full separate()
            stem::StereoBuffer mix;
            mix.sample_rate = 44100;
            mix.left.assign(in_audio.begin(), in_audio.begin() + n_samp);
            mix.right.assign(in_audio.begin() + n_samp, in_audio.end());
            const auto sep2 = rf.separate(mix);
            const auto& v2  = sep2[static_cast<size_t>(stem::StemKind::Vocals)];
            const auto& i2  = sep2[static_cast<size_t>(stem::StemKind::Keys)];
            require_cond(v2.num_frames() == mix.num_frames() && i2.num_frames() == mix.num_frames(),
                         "RoFormer separate() must return Vocals and Instrumental of exact mix length");
            double max_recon_err = 0.0;
            for (size_t k = 0; k < mix.num_frames(); ++k) {
                max_recon_err = std::max(max_recon_err, std::abs(static_cast<double>(v2.left[k] + i2.left[k]) - mix.left[k]));
                max_recon_err = std::max(max_recon_err, std::abs(static_cast<double>(v2.right[k] + i2.right[k]) - mix.right[k]));
            }
            require_cond(max_recon_err < 1e-5, "RoFormer Vocals + Instrumental must reconstruct exact mix");
        }

        // 5. M1 DSP Test: Phase-Locked Beat-Grid Tempo Straightening (110 BPM -> 132 BPM straightened to exact 120.0 BPM)
        {
            constexpr int kSr = 44100;
            // Construct drifting beat times: 4 beats at 110 BPM (0.54545s) + 4 beats at 132 BPM (0.45454s)
            std::vector<double> beat_t = {0.0};
            for (int i = 0; i < 4; ++i) beat_t.push_back(beat_t.back() + 60.0 / 110.0);
            for (int i = 0; i < 4; ++i) beat_t.push_back(beat_t.back() + 60.0 / 132.0);
            const double in_dur = beat_t.back() + 0.5;
            const size_t n_in   = static_cast<size_t>(std::llround(in_dur * kSr));

            // Two distinct stems: Drums (sharp 10ms bursts on each beat) + Bass (continuous 110 Hz sine)
            std::array<stem::StereoBuffer, stem::kNumStems> stems;
            auto& drums = stems[static_cast<size_t>(stem::StemKind::Drums)];
            auto& bass  = stems[static_cast<size_t>(stem::StemKind::Bass)];
            drums.sample_rate = bass.sample_rate = kSr;
            drums.left.assign(n_in, 0.0f);  drums.right.assign(n_in, 0.0f);
            bass.left.assign(n_in, 0.0f);   bass.right.assign(n_in, 0.0f);

            for (double bt : beat_t) {
                const size_t c = static_cast<size_t>(std::llround(bt * kSr));
                for (size_t k = 0; k < 441 && c + k < n_in; ++k) {
                    const float env = std::exp(-static_cast<float>(k) / 110.0f);
                    const float val = 0.7f * env * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(k) / kSr);
                    drums.left[c + k] += val;
                    drums.right[c + k] += val;
                }
            }
            for (size_t i = 0; i < n_in; ++i) {
                const float v = 0.25f * std::sin(2.0f * 3.14159265f * 110.0f * static_cast<float>(i) / kSr);
                bass.left[i]  = v;
                bass.right[i] = v;
            }

            stem::BeatGrid bg;
            bg.beats_sec     = beat_t;
            bg.downbeats_sec = {beat_t[0], beat_t[4], beat_t[8]};
            bg.median_bpm    = 120.0;

            const auto wmap   = stem::build_tempo_warp_map(bg, 120.0, in_dur);
            const auto warped = stem::warp_stems_phase_locked(stems, wmap);
            const auto& w_dr  = warped[static_cast<size_t>(stem::StemKind::Drums)];
            const auto& w_bs  = warped[static_cast<size_t>(stem::StemKind::Bass)];
            require_cond(!w_dr.empty() && !w_bs.empty(), "Warped stems should be non-empty");

            // Check that beat bursts 1..7 now land within 15ms of exact 0.500s multiples (120.0 BPM!)
            double max_timing_err_ms = 0.0;
            for (int b = 1; b <= 7; ++b) {
                const double expected_s = b * 0.500;
                const size_t lo = static_cast<size_t>(std::max(0.0, (expected_s - 0.08) * kSr));
                const size_t hi = std::min(w_dr.num_frames(), static_cast<size_t>((expected_s + 0.08) * kSr));
                size_t best_i = lo;
                float best_a  = -1.0f;
                for (size_t i = lo; i < hi; ++i) {
                    if (std::abs(w_dr.left[i]) > best_a) { best_a = std::abs(w_dr.left[i]); best_i = i; }
                }
                const double actual_s = static_cast<double>(best_i) / kSr;
                max_timing_err_ms = std::max(max_timing_err_ms, std::abs(actual_s - expected_s) * 1000.0);
            }
            std::cout << "  [M1 DSP] Tempo Warp (110/132 -> 120.0 BPM) max beat err = "
                      << std::fixed << std::setprecision(2) << max_timing_err_ms << " ms\n";
            require_cond(max_timing_err_ms < 18.0, "Warped clicks must align to constant 120 BPM within 18ms");
        }

        // 6. M1 DSP Test: Duck/Fade Region continuity + 3-Band EQ + Soft-Limiter
        {
            stem::StereoBuffer flat;
            flat.sample_rate = 44100;
            flat.left.assign(44100, 0.8f);
            flat.right.assign(44100, 0.8f);
            std::vector<stem::DuckRegion> ducks = {{0.25, 0.75, -18.0f, 35.0f}};
            auto ducked = stem::apply_duck_regions(flat, ducks);
            const float mid_v = ducked.left[22050];
            const float exp_v = 0.8f * std::pow(10.0f, -18.0f / 20.0f);
            require_cond(std::abs(mid_v - exp_v) < 1e-3f, "Duck interior gain must match -18 dB");
            float max_step = 0.0f;
            for (size_t i = 1; i < ducked.left.size(); ++i) {
                max_step = std::max(max_step, std::abs(ducked.left[i] - ducked.left[i - 1]));
            }
            require_cond(max_step < 0.005f, "Duck crossfade must have zero clicks");

            // Soft-limiter safety
            require_cond(std::abs(stem::soft_limit_sample(0.5f) - 0.5f) < 1e-6f, "Limiter linear below threshold");
            require_cond(stem::soft_limit_sample(4.0f) < 0.99f && stem::soft_limit_sample(4.0f) > 0.95f, "Limiter caps peaks smoothly");
            std::cout << "  [M1 DSP] Duck/Fade & Soft-Limiter verified [OK]\n";
        }

        // 7. M1 Audio Export Round-Trip: WAV 16/24/32F + Pure-C++ RFC-9639 FLAC 16/24!
        {
            const auto tmp_dir = std::filesystem::temp_directory_path() / "stem_m1_export_test";
            std::filesystem::create_directories(tmp_dir);
            stem::StereoBuffer tone;
            tone.sample_rate = 44100;
            tone.left.resize(12345);
            tone.right.resize(12345);
            for (size_t i = 0; i < tone.left.size(); ++i) {
                const double t = static_cast<double>(i) / 44100.0;
                tone.left[i]   = static_cast<float>(0.65 * std::sin(2.0 * 3.14159265 * 440.0 * t) + 0.15 * std::cos(2.0 * 3.14159265 * 880.0 * t));
                tone.right[i]  = static_cast<float>(0.55 * std::sin(2.0 * 3.14159265 * 554.37 * t));
            }

            const std::array<std::pair<stem::ExportFormat, double>, 5> cases = {{
                {stem::ExportFormat::Wav16,  5e-4},
                {stem::ExportFormat::Wav24,  5e-6},
                {stem::ExportFormat::Wav32F, 1e-6},
                {stem::ExportFormat::Flac16, 5e-4},
                {stem::ExportFormat::Flac24, 5e-6},
            }};
            for (const auto& [fmt, tol] : cases) {
                const auto p = tmp_dir / (std::string("test_") + std::to_string(static_cast<int>(fmt)) + stem::export_format_extension(fmt));
                stem::save_audio_file(p, tone, fmt);
                const auto reloaded = stem::load_audio_file(p, 44100);
                require_cond(reloaded.num_frames() == tone.num_frames(),
                             std::string("Frame count mismatch for ") + stem::export_format_label(fmt));
                const auto st_l = compare_vectors(reloaded.left, tone.left);
                const auto st_r = compare_vectors(reloaded.right, tone.right);
                require_parity(std::string("Export ") + stem::export_format_label(fmt),
                               {std::max(st_l.max_abs_err, st_r.max_abs_err), std::min(st_l.cosine_sim, st_r.cosine_sim)},
                               0.99999, tol);
            }
            std::filesystem::remove_all(tmp_dir);
        }

        // 8. M2 DSP Tests: CQT Tuning, Stem-Aware Chord/Key/Mode Detection & Song Sections
        {
            constexpr int kSr = 44100;
            // (a) CQT tuning accuracy on A4 = 432 Hz (-31.77 cents)
            std::vector<float> a432(kSr, 0.0f);
            for (int i = 0; i < kSr; ++i) {
                a432[static_cast<size_t>(i)] = 0.5f * std::sin(2.0f * 3.14159265f * 432.0f * static_cast<float>(i) / kSr)
                                             + 0.3f * std::sin(2.0f * 3.14159265f * 216.0f * static_cast<float>(i) / kSr);
            }
            const auto cqt432 = stem::compute_cqt(a432, kSr, 1024, 36, 7, 24);
            std::cout << "  [M2 CQT] A=432Hz tuning estimate = " << std::fixed << std::setprecision(2)
                      << cqt432.tuning_cents << " cents (expected -31.77)\n";
            require_cond(std::abs(cqt432.tuning_cents - (-31.77f)) < 6.0f, "CQT tuning detector must recover A=432Hz within 6 cents");

            // (b) Synthetic 4-bar C Major progression: C -> Am -> F -> G7 (separate Piano + Bass stems!)
            auto synth_chord_prog = [&](const std::vector<std::pair<int, std::vector<int>>>& bars) {
                const int bar_samp = kSr * 2; // 2.0s per bar = 120 BPM 4/4
                const size_t total = bars.size() * static_cast<size_t>(bar_samp);
                std::array<stem::StereoBuffer, stem::kNumStems> st;
                auto& piano = st[static_cast<size_t>(stem::StemKind::Piano)];
                auto& bass  = st[static_cast<size_t>(stem::StemKind::Bass)];
                piano.sample_rate = bass.sample_rate = kSr;
                piano.left.assign(total, 0.0f); piano.right.assign(total, 0.0f);
                bass.left.assign(total, 0.0f);  bass.right.assign(total, 0.0f);

                for (size_t bi = 0; bi < bars.size(); ++bi) {
                    const int bass_midi = bars[bi].first;
                    const double fb     = 440.0 * std::pow(2.0, (bass_midi - 69) / 12.0);
                    for (int n = 0; n < bar_samp; ++n) {
                        const double t = static_cast<double>(n) / kSr;
                        const float bv = static_cast<float>(0.45 * std::sin(2.0 * 3.14159265 * fb * t) +
                                                            0.12 * std::sin(4.0 * 3.14159265 * fb * t));
                        float pv = 0.0f;
                        for (int m : bars[bi].second) {
                            const double fm = 440.0 * std::pow(2.0, (m - 69) / 12.0);
                            pv += static_cast<float>(0.22 * std::sin(2.0 * 3.14159265 * fm * t) +
                                                     0.06 * std::sin(4.0 * 3.14159265 * fm * t));
                        }
                        const size_t pos = bi * static_cast<size_t>(bar_samp) + static_cast<size_t>(n);
                        bass.left[pos]  = bass.right[pos]  = bv;
                        piano.left[pos] = piano.right[pos] = pv;
                    }
                }
                const auto bg = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, static_cast<double>(total) / kSr);
                return stem::analyze_harmony_from_stems(st, {}, bg);
            };

            const auto ha_cmaj = synth_chord_prog({
                {36, {60, 64, 67}},     // C
                {45, {57, 60, 64}},     // Am
                {41, {65, 69, 72}},     // F
                {43, {67, 71, 74, 77}}, // G7
                {36, {60, 64, 67}},     // C
            });
            std::cout << "  [M2 HARM] C-Am-F-G7-C -> Key=" << ha_cmaj.key.label() << " Chords:";
            for (const auto& c : ha_cmaj.chords) std::cout << " " << c.label();
            std::cout << "\n";
            require_cond(ha_cmaj.key.tonic_pc == 0 && ha_cmaj.key.mode == stem::ScaleMode::Ionian, "Must detect C Major");
            require_cond(ha_cmaj.chords.size() >= 5, "Must detect all 5 chord bars");
            require_cond(ha_cmaj.chords[0].label() == "C" && ha_cmaj.chords[1].label() == "Am" &&
                         ha_cmaj.chords[2].label() == "F" && ha_cmaj.chords[3].label() == "G7",
                         "Must decode exact C -> Am -> F -> G7 progression");

            // (c) Modal test: D Dorian vamp (Dm -> G -> Dm -> G -> Dm)
            const auto ha_dor = synth_chord_prog({
                {38, {62, 65, 69}}, // Dm
                {43, {67, 71, 74}}, // G (characteristic raised B natural = major 6th!)
                {38, {62, 65, 69}}, // Dm
                {43, {67, 71, 74}}, // G
                {38, {62, 65, 69}}, // Dm
            });
            std::cout << "  [M2 MODE] Dm-G-Dm-G-Dm -> Key=" << ha_dor.key.label() << "\n";
            require_cond(ha_dor.key.tonic_pc == 2 && ha_dor.key.mode == stem::ScaleMode::Dorian,
                         "Must distinguish D Dorian from C Major / A Minor!");

            // (c2) Real-world chord robustness: silent-bass intro (-48 dB 58Hz A#1 separator hum)
            // + electric-guitar 5th-harmonic D# bleed on Bm + adjacent G# bleed on F#m.
            {
                struct BarSpec {
                    bool has_bass;
                    int bass_midi;
                    std::vector<int> notes;
                    int bleed_midi;     // -1 if none
                    float bleed_amp;
                };
                // 8-bar A Major pop song: quiet bass-less intro (bars 0..3) + full band (bars 4..7)
                // Pattern: A -> F#m -> D -> E | A -> Bm -> D -> E
                const std::vector<BarSpec> song = {
                    {false, 45, {57, 61, 64}, -1, 0.0f},     // A   (intro, -48 dB A#1 bass hum!)
                    {false, 42, {54, 57, 61}, 68, 0.07f},    // F#m (intro + G# adjacent bleed + bass hum)
                    {false, 38, {50, 54, 57}, -1, 0.0f},     // D   (intro + bass hum)
                    {false, 40, {52, 56, 59}, -1, 0.0f},     // E   (intro + bass hum)
                    {true,  45, {57, 61, 64}, -1, 0.0f},     // A   (chorus)
                    {true,  47, {59, 62, 66}, 63, 0.08f},    // Bm  (chorus + D# 5th-harmonic bleed -> must NOT become B7!)
                    {true,  38, {50, 54, 57}, -1, 0.0f},     // D   (chorus)
                    {true,  40, {52, 56, 59}, -1, 0.0f},     // E   (chorus)
                };
                const int bar_samp = kSr * 2;
                const size_t total = song.size() * static_cast<size_t>(bar_samp);
                std::array<stem::StereoBuffer, stem::kNumStems> st;
                auto& gtr  = st[static_cast<size_t>(stem::StemKind::EGuitar)];
                auto& bass = st[static_cast<size_t>(stem::StemKind::Bass)];
                gtr.sample_rate = bass.sample_rate = kSr;
                gtr.left.assign(total, 0.0f);  gtr.right.assign(total, 0.0f);
                bass.left.assign(total, 0.0f); bass.right.assign(total, 0.0f);

                for (size_t bi = 0; bi < song.size(); ++bi) {
                    const auto& b = song[bi];
                    const double fb = 440.0 * std::pow(2.0, (b.bass_midi - 69) / 12.0);
                    for (int n = 0; n < bar_samp; ++n) {
                        const double t = static_cast<double>(n) / kSr;
                        // In silent-bass intro bars, inject -48 dB 58.27 Hz (A#1) separator hum!
                        const float bv = b.has_bass
                            ? static_cast<float>(0.42 * std::sin(2.0 * 3.14159265 * fb * t) +
                                                 0.10 * std::sin(4.0 * 3.14159265 * fb * t))
                            : static_cast<float>(0.004 * std::sin(2.0 * 3.14159265 * 58.27 * t));
                        float gv = 0.0f;
                        for (int m : b.notes) {
                            const double fm = 440.0 * std::pow(2.0, (m - 69) / 12.0);
                            // Rich guitar timbre with 2nd + 3rd harmonics
                            gv += static_cast<float>(0.20 * std::sin(2.0 * 3.14159265 * fm * t) +
                                                     0.09 * std::sin(4.0 * 3.14159265 * fm * t) +
                                                     0.05 * std::sin(6.0 * 3.14159265 * fm * t));
                        }
                        if (b.bleed_midi >= 0) {
                            const double fbl = 440.0 * std::pow(2.0, (b.bleed_midi - 69) / 12.0);
                            gv += b.bleed_amp * static_cast<float>(std::sin(2.0 * 3.14159265 * fbl * t));
                        }
                        const size_t pos = bi * static_cast<size_t>(bar_samp) + static_cast<size_t>(n);
                        bass.left[pos] = bass.right[pos] = bv;
                        gtr.left[pos]  = gtr.right[pos]  = gv;
                    }
                }
                const auto bg = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, static_cast<double>(total) / kSr);
                const auto ha_pop = stem::analyze_harmony_from_stems(st, {}, bg);
                std::cout << "  [M2 POP]  Silent-bass+overtones -> Key=" << ha_pop.key.label() << " Chords:";
                for (const auto& c : ha_pop.chords) std::cout << " " << c.label();
                std::cout << "\n";
                require_cond(ha_pop.key.tonic_pc == 9 && ha_pop.key.mode == stem::ScaleMode::Ionian,
                             "Pop song must detect A Major despite silent-bass A#1 hum");
                require_cond(ha_pop.chords.size() == 8, "Must detect clean 8 bar chords without glitch blips");
                for (const auto& c : ha_pop.chords) {
                    require_cond(c.root_pc != 10, "Must never hallucinate A# chord from -48 dB bass hum");
                    require_cond(!(c.root_pc == 11 && c.quality == "7"),
                                 "Must not misclassify Bm + D# harmonic bleed as non-diatonic B7");
                    require_cond(!(c.root_pc == 6 && c.quality == "sus2"),
                                 "Must not misclassify F#m + G# bleed as F#sus2");
                }
                require_cond(ha_pop.chords[0].root_pc == 9  && ha_pop.chords[0].quality == "",  "Bar 0 -> A");
                require_cond(ha_pop.chords[1].root_pc == 6  && ha_pop.chords[1].quality == "m", "Bar 1 -> F#m");
                require_cond(ha_pop.chords[2].root_pc == 2  && ha_pop.chords[2].quality == "",  "Bar 2 -> D");
                require_cond(ha_pop.chords[3].root_pc == 4  && ha_pop.chords[3].quality == "",  "Bar 3 -> E");
                require_cond(ha_pop.chords[4].root_pc == 9  && ha_pop.chords[4].quality == "",  "Bar 4 -> A");
                require_cond(ha_pop.chords[5].root_pc == 11 && ha_pop.chords[5].quality == "m", "Bar 5 -> Bm");
                require_cond(ha_pop.chords[6].root_pc == 2  && ha_pop.chords[6].quality == "",  "Bar 6 -> D");
                require_cond(ha_pop.chords[7].root_pc == 4  && ha_pop.chords[7].quality == "",  "Bar 7 -> E");
            }

            // (c3) Quiet bass-dropout breakdown consensus: Bass drops out mid-bar in a repeated chorus
            //      while quiet keys carry an open-A pedal + ringing E reverb tail from the preceding bridge.
            {
                struct HalfBar {
                    bool             has_bass;
                    int              bass_midi;
                    float            keys_gain;
                    std::vector<int> notes;
                    int              bleed_midi; // -1 if none
                    float            bleed_amp;
                };
                // 12 bars (24 half-bars) @ 120 BPM 4/4 (1.0s per half-bar):
                //   Bars 0..3:  Full-band Chorus 1 (A Bm | D | A Bm | D)
                //   Bars 4..7:  Unique Bridge      (E | D | C#m | E)  -- must remain untouched!
                //   Bars 8..11: Quiet breakdown Chorus 2 where Bass stops after bar 8 beat 2
                //               and quiet Keys carry an A pedal + decaying E tail on bars 8.2 & 9.1.
                const std::vector<HalfBar> hbars = {
                    // Bars 0..3 (Full-band Chorus 1)
                    {true, 45, 1.0f, {57, 61, 64}, -1, 0.0f},  {true, 47, 1.0f, {59, 62, 66}, -1, 0.0f}, // Bar 0: A | Bm
                    {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f},  {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f}, // Bar 1: D
                    {true, 45, 1.0f, {57, 61, 64}, -1, 0.0f},  {true, 47, 1.0f, {59, 62, 66}, -1, 0.0f}, // Bar 2: A | Bm
                    {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f},  {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f}, // Bar 3: D
                    // Bars 4..7 (Unique Bridge: E | D | C#m | E)
                    {true, 40, 1.0f, {52, 56, 59}, -1, 0.0f},  {true, 40, 1.0f, {52, 56, 59}, -1, 0.0f}, // Bar 4: E
                    {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f},  {true, 38, 1.0f, {50, 54, 57}, -1, 0.0f}, // Bar 5: D
                    {true, 37, 1.0f, {49, 52, 56}, -1, 0.0f},  {true, 37, 1.0f, {49, 52, 56}, -1, 0.0f}, // Bar 6: C#m
                    {true, 40, 1.0f, {52, 56, 59}, -1, 0.0f},  {true, 40, 1.0f, {52, 56, 59}, -1, 0.0f}, // Bar 7: E
                    // Bars 8..11 (Quiet breakdown Chorus 2: bass cuts out at bar 8.2!)
                    {true,  45, 0.45f, {57, 61, 64}, -1, 0.0f}, {false, 47, 0.40f, {59, 62, 66, 69}, 64, 0.085f}, // Bar 8: A | Bm7 (+ringing E tail!)
                    {false, 38, 0.38f, {57, 62, 66}, 64, 0.070f}, {false, 38, 0.38f, {57, 62, 66}, -1, 0.0f},     // Bar 9: D (+low A pedal & E tail!)
                    {false, 45, 0.40f, {57, 61, 64}, -1, 0.0f}, {false, 47, 0.40f, {59, 62, 66, 69}, -1, 0.0f},   // Bar 10: A | Bm7
                    {false, 38, 0.38f, {57, 62, 66}, -1, 0.0f}, {false, 38, 0.38f, {57, 62, 66}, -1, 0.0f},       // Bar 11: D
                };
                const int hb_samp  = kSr; // 1.0s per half-bar
                const size_t total = hbars.size() * static_cast<size_t>(hb_samp);
                std::array<stem::StereoBuffer, stem::kNumStems> st;
                auto& keys = st[static_cast<size_t>(stem::StemKind::Keys)];
                auto& bass = st[static_cast<size_t>(stem::StemKind::Bass)];
                keys.sample_rate = bass.sample_rate = kSr;
                keys.left.assign(total, 0.0f); keys.right.assign(total, 0.0f);
                bass.left.assign(total, 0.0f); bass.right.assign(total, 0.0f);

                for (size_t hi = 0; hi < hbars.size(); ++hi) {
                    const auto& h = hbars[hi];
                    const double fb = 440.0 * std::pow(2.0, (h.bass_midi - 69) / 12.0);
                    for (int n = 0; n < hb_samp; ++n) {
                        const double t = static_cast<double>(n) / kSr;
                        const float bv = h.has_bass
                            ? static_cast<float>(0.42 * std::sin(2.0 * 3.14159265 * fb * t) +
                                                 0.10 * std::sin(4.0 * 3.14159265 * fb * t))
                            : 0.0f;
                        float kv = 0.0f;
                        for (int m : h.notes) {
                            const double fm = 440.0 * std::pow(2.0, (m - 69) / 12.0);
                            kv += h.keys_gain * static_cast<float>(
                                0.20 * std::sin(2.0 * 3.14159265 * fm * t) +
                                0.07 * std::sin(4.0 * 3.14159265 * fm * t));
                        }
                        if (h.bleed_midi >= 0) {
                            const double fbl = 440.0 * std::pow(2.0, (h.bleed_midi - 69) / 12.0);
                            kv += h.bleed_amp * static_cast<float>(std::sin(2.0 * 3.14159265 * fbl * t));
                        }
                        const size_t pos = hi * static_cast<size_t>(hb_samp) + static_cast<size_t>(n);
                        bass.left[pos] = bass.right[pos] = bv;
                        keys.left[pos] = keys.right[pos] = kv;
                    }
                }
                const auto bg = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, static_cast<double>(total) / kSr);
                const auto ha_brk = stem::analyze_harmony_from_stems(st, {}, bg);
                std::cout << "  [M2 BRK]  Quiet bass-dropout breakdown -> Key=" << ha_brk.key.label() << " Chords:";
                for (const auto& c : ha_brk.chords) std::cout << " " << c.label();
                std::cout << "\n";
                auto check_at = [&](double t_sec, int exp_root, const std::string& desc) {
                    const auto* ch = stem::find_chord_at(ha_brk.chords, t_sec);
                    require_cond(ch != nullptr && ch->root_pc == exp_root, desc);
                };
                // Bridge (bars 4..7 = 8s..16s) must NOT be corrupted by chorus consensus
                check_at(9.0,  4, "Bridge bar 4 must remain E");
                check_at(11.0, 2, "Bridge bar 5 must remain D");
                check_at(13.0, 1, "Bridge bar 6 must remain C#m");
                check_at(15.0, 4, "Bridge bar 7 must remain E");
                // Quiet breakdown chorus (bars 8..11 = 16s..24s) must recover A Bm(7) | D | A Bm(7) | D
                check_at(16.5, 9,  "Breakdown bar 8.1 must be A");
                check_at(17.5, 11, "Breakdown bar 8.2 must recover Bm/Bm7 (not E tail)");
                check_at(18.5, 2,  "Breakdown bar 9.1 must recover D (not open-A pedal)");
                check_at(19.5, 2,  "Breakdown bar 9.2 must be D");
                check_at(20.5, 9,  "Breakdown bar 10.1 must be A");
                check_at(21.5, 11, "Breakdown bar 10.2 must be Bm/Bm7");
                check_at(23.0, 2,  "Breakdown bar 11 must be D");
            }

            // (c4) Interactive chord block editing: edge resize with neighbor, split in half,
            //      delete to "N", and single-block range redetection.
            {
                std::vector<stem::ChordEvent> chs = {
                    {0.0, 2.0, 9,  "",  9,  0.95f, false}, // A
                    {2.0, 4.0, 2,  "",  2,  0.95f, false}, // D
                    {4.0, 5.0, 4,  "",  4,  0.95f, false}, // E
                };

                // 1. Shared boundary resize moves both adjacent chords together and clamps min duration
                require_cond(stem::resize_chord_edge(chs, stem::ChordEdgeKind::SharedBoundary, 0, 2.5, 5.0, 0.10),
                             "Shared boundary resize should succeed");
                require_cond(std::abs(chs[0].end_sec - 2.5) < 1e-6 && std::abs(chs[1].start_sec - 2.5) < 1e-6,
                             "Shared boundary must move both left end and right start together");
                require_cond(chs[0].user_edited && chs[1].user_edited, "Resized neighbors must be marked user_edited");

                // Clamping past neighbor's far edge must respect min_dur_sec (0.10s)
                require_cond(stem::resize_chord_edge(chs, stem::ChordEdgeKind::SharedBoundary, 0, 4.9, 5.0, 0.10),
                             "Clamped boundary resize should succeed");
                require_cond(std::abs(chs[0].end_sec - 3.9) < 1e-6 && std::abs(chs[1].start_sec - 3.9) < 1e-6,
                             "Shared boundary must clamp to right.end - min_dur");

                // Outer edge resize
                require_cond(stem::resize_chord_edge(chs, stem::ChordEdgeKind::FirstStart, 0, 0.25, 5.0, 0.10),
                             "FirstStart resize should succeed");
                require_cond(std::abs(chs[0].start_sec - 0.25) < 1e-6, "FirstStart must update chords[0].start_sec");
                require_cond(stem::resize_chord_edge(chs, stem::ChordEdgeKind::LastEnd, 2, 4.75, 5.0, 0.10),
                             "LastEnd resize should succeed");
                require_cond(std::abs(chs[2].end_sec - 4.75) < 1e-6, "LastEnd must update chords.back().end_sec");

                // 2. Split in half (with live beat snap near midpoint + exact midpoint without beat grid)
                std::vector<stem::ChordEvent> sp = {{0.0, 2.0, 9, "", 9, 0.9f, false}};
                stem::BeatGrid live_bg;
                live_bg.beats_sec = {0.0, 0.51, 1.05, 1.52, 2.0};
                require_cond(stem::split_chord_in_half(sp, 0, &live_bg, 0.10), "Split in half should succeed");
                require_cond(sp.size() == 2 && std::abs(sp[0].end_sec - 1.05) < 1e-6 &&
                                 std::abs(sp[1].start_sec - 1.05) < 1e-6 && std::abs(sp[1].end_sec - 2.0) < 1e-6,
                             "Split should snap to beat within 12% of midpoint");
                // Tiny block (< 2 * min_dur) cannot be split
                std::vector<stem::ChordEvent> tiny = {{0.0, 0.15, 9, "", 9, 0.9f, false}};
                require_cond(!stem::split_chord_in_half(tiny, 0, nullptr, 0.10), "Tiny block must refuse split");

                // 3. Delete chord sets block to "N" while keeping time span
                require_cond(stem::clear_chord_to_no_chord(sp, 1), "Delete should clear chord to N");
                require_cond(sp[1].root_pc == -1 && sp[1].quality.empty() && sp[1].label() == "N" &&
                                 std::abs(sp[1].start_sec - 1.05) < 1e-6 && std::abs(sp[1].end_sec - 2.0) < 1e-6,
                             "Deleted chord must become N while preserving boundaries");
                require_cond(!stem::clear_chord_to_no_chord(sp, 1), "Clearing an already-N block returns false");

                // 4. Single-block range redetection on [0..1s A] [1..2s Bm] [2..4s D] [4..5s silence]
                const size_t n5 = static_cast<size_t>(kSr * 5);
                std::array<stem::StereoBuffer, stem::kNumStems> rst;
                auto& rkeys = rst[static_cast<size_t>(stem::StemKind::Keys)];
                auto& rbass = rst[static_cast<size_t>(stem::StemKind::Bass)];
                rkeys.sample_rate = rbass.sample_rate = kSr;
                rkeys.left.assign(n5, 0.0f); rkeys.right.assign(n5, 0.0f);
                rbass.left.assign(n5, 0.0f); rbass.right.assign(n5, 0.0f);
                auto paint_seg = [&](double a, double b, int b_midi, const std::vector<int>& notes) {
                    const size_t s0 = static_cast<size_t>(a * kSr);
                    const size_t s1 = std::min(n5, static_cast<size_t>(b * kSr));
                    const double fb = 440.0 * std::pow(2.0, (b_midi - 69) / 12.0);
                    for (size_t i = s0; i < s1; ++i) {
                        const double t = static_cast<double>(i - s0) / kSr;
                        const float bv = static_cast<float>(0.42 * std::sin(2.0 * 3.14159265 * fb * t));
                        float kv = 0.0f;
                        for (int m : notes) {
                            const double fm = 440.0 * std::pow(2.0, (m - 69) / 12.0);
                            kv += static_cast<float>(0.22 * std::sin(2.0 * 3.14159265 * fm * t));
                        }
                        rbass.left[i] = rbass.right[i] = bv;
                        rkeys.left[i] = rkeys.right[i] = kv;
                    }
                };
                paint_seg(0.0, 1.0, 45, {57, 61, 64}); // A
                paint_seg(1.0, 2.0, 47, {59, 62, 66}); // Bm
                paint_seg(2.0, 4.0, 38, {50, 54, 57}); // D
                // [4.0, 5.0] left silent -> must detect "N"!

                stem::HarmonicAnalysis ctx;
                ctx.analyzed       = true;
                ctx.key.tonic_pc   = 9; // A Major
                ctx.key.mode       = stem::ScaleMode::Ionian;
                ctx.key.confidence = 0.95f;

                const auto rd0 = stem::redetect_chord_in_range(rst, {}, ctx, 0.0, 1.0, -1, 11);
                const auto rd1 = stem::redetect_chord_in_range(rst, {}, ctx, 1.0, 2.0, 9, 2);
                const auto rd2 = stem::redetect_chord_in_range(rst, {}, ctx, 2.0, 4.0, 11, -1);
                const auto rd3 = stem::redetect_chord_in_range(rst, {}, ctx, 4.0, 5.0, 2, -1);
                std::cout << "  [M2 EDIT] Redetect ranges -> "
                          << rd0.label() << " | " << rd1.label() << " | " << rd2.label() << " | " << rd3.label() << "\n";
                require_cond(rd0.root_pc == 9  && rd0.quality == "",  "Range [0..1s] must redetect A");
                require_cond(rd1.root_pc == 11 && rd1.quality == "m", "Range [1..2s] must redetect Bm");
                require_cond(rd2.root_pc == 2  && rd2.quality == "",  "Range [2..4s] must redetect D");
                require_cond(rd3.root_pc == -1 && rd3.label() == "N", "Silent range [4..5s] must redetect N");
            }

            // (d) Song Section SSM test on 16-bar A-B-A-B contrasting form
            std::array<stem::StereoBuffer, stem::kNumStems> sec_stems;
            const size_t n16 = 16ULL * kSr * 2ULL; // 32s = 16 bars @ 120 BPM
            auto& sp = sec_stems[static_cast<size_t>(stem::StemKind::Piano)];
            auto& sv = sec_stems[static_cast<size_t>(stem::StemKind::Vocals)];
            sp.sample_rate = sv.sample_rate = kSr;
            sp.left.assign(n16, 0.0f); sp.right.assign(n16, 0.0f);
            sv.left.assign(n16, 0.0f); sv.right.assign(n16, 0.0f);
            for (int b = 0; b < 16; ++b) {
                const bool is_b = ((b / 4) % 2 == 1);
                const double f1 = is_b ? 349.23 : 261.63; // F4 vs C4
                const double f2 = is_b ? 440.00 : 329.63; // A4 vs E4
                for (int n = 0; n < kSr * 2; ++n) {
                    const size_t pos = static_cast<size_t>(b) * kSr * 2 + static_cast<size_t>(n);
                    const double t   = static_cast<double>(n) / kSr;
                    sp.left[pos] = sp.right[pos] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265 * f1 * t) +
                                                                      0.2 * std::sin(2.0 * 3.14159265 * f2 * t));
                    if (is_b) sv.left[pos] = sv.right[pos] = static_cast<float>(0.35 * std::sin(2.0 * 3.14159265 * 523.25 * t));
                }
            }
            const auto bg16 = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, 32.0);
            const auto secs = stem::detect_song_sections(sec_stems, {}, bg16);
            std::cout << "  [M2 SECT] 16-bar A-B-A-B -> " << secs.size() << " sections:";
            for (const auto& sc : secs) std::cout << " [" << sc.label << " " << sc.start_sec << "-" << sc.end_sec << "s]";
            std::cout << "\n";
            require_cond(secs.size() >= 3, "Must detect A-B-A-B structural boundaries");

            // (e) Guitar Open Voicings, Whole-Song Capo Suggestion & Capo-Adjusted Chord Chart Export
            {
                auto make_ha = [](int key_pc, stem::ScaleMode mode,
                                  const std::vector<std::tuple<int, std::string, double, double>>& specs) {
                    stem::HarmonicAnalysis ha;
                    ha.analyzed     = true;
                    ha.key.tonic_pc = key_pc;
                    ha.key.mode     = mode;
                    ha.key.confidence = 0.95f;
                    for (const auto& [rpc, qual, t0, t1] : specs) {
                        stem::ChordEvent c;
                        c.start_sec  = t0;
                        c.end_sec    = t1;
                        c.root_pc    = rpc;
                        c.bass_pc    = rpc;
                        c.quality    = qual;
                        c.confidence = 0.95f;
                        ha.chords.push_back(std::move(c));
                    }
                    return ha;
                };

                // 1) Bb Major (Bb - F - Gm - Eb): Capo 3 -> G - D - Em - C (100% open CAGED!)
                const auto ha_bb = make_ha(10, stem::ScaleMode::Ionian, {
                    {10, "",  0.0,  4.0}, // Bb
                    {5,  "",  4.0,  8.0}, // F
                    {7,  "m", 8.0, 12.0}, // Gm
                    {3,  "", 12.0, 16.0}, // Eb
                });
                const auto sug_bb = stem::suggest_guitar_capo(ha_bb, 0);
                std::cout << "  [M2 CAPO] Bb-F-Gm-Eb -> rec=" << (sug_bb.recommended ? "yes" : "no")
                          << " capo=" << sug_bb.capo_fret << " (" << sug_bb.played_key_label << ") open "
                          << sug_bb.open_pct_at_0 << "% -> " << sug_bb.open_pct_at_capo << "%\n";
                require_cond(sug_bb.recommended && sug_bb.capo_fret == 3, "Bb-F-Gm-Eb must recommend Capo 3");
                require_cond(sug_bb.played_key_label == "G Major", "Bb Major with Capo 3 plays in G Major");
                require_cond(sug_bb.open_pct_at_capo >= 95 && sug_bb.open_pct_at_0 <= 25,
                             "Capo 3 turns Bb-F-Gm-Eb into open CAGED shapes");

                // Verify authentic movable barre shapes at Capo 0 (Bb = A-shape, Gm = E-shape)
                const std::array<int, 6> kBarreBb = {-1, 1, 3, 3, 3, 1};
                const std::array<int, 6> kBarreGm = {3, 5, 5, 3, 3, 3};
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[0], 0) == kBarreBb, "Bb @ Capo 0 -> A-shape barre");
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[2], 0) == kBarreGm, "Gm @ Capo 0 -> E-shape barre");

                // Verify exact capo-adjusted guitar chord voicings (transpose_semi - capo_fret = -3)
                const std::array<int, 6> kOpenG  = {3, 2, 0, 0, 0, 3};
                const std::array<int, 6> kOpenD  = {-1, -1, 0, 2, 3, 2};
                const std::array<int, 6> kOpenEm = {0, 2, 2, 0, 0, 0};
                const std::array<int, 6> kOpenC  = {-1, 3, 2, 0, 1, 0};
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[0], -3) == kOpenG,  "Bb @ Capo 3 -> open G shape");
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[1], -3) == kOpenD,  "F @ Capo 3 -> open D shape");
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[2], -3) == kOpenEm, "Gm @ Capo 3 -> open Em shape");
                require_cond(stem::guitar_voicing_for_chord(ha_bb.chords[3], -3) == kOpenC,  "Eb @ Capo 3 -> open C shape");

                // Verify expanded open shapes (B7, Fmaj7, Asus2, Dsus4)
                stem::ChordEvent ch_b7;
                ch_b7.root_pc = 11; ch_b7.bass_pc = 11; ch_b7.quality = "7";
                stem::ChordEvent ch_fmaj7;
                ch_fmaj7.root_pc = 5; ch_fmaj7.bass_pc = 5; ch_fmaj7.quality = "maj7";
                const std::array<int, 6> kOpenB7    = {-1, 2, 1, 2, 0, 2};
                const std::array<int, 6> kOpenFmaj7 = {-1, -1, 3, 2, 1, 0};
                require_cond(stem::guitar_voicing_for_chord(ch_b7, 0) == kOpenB7, "B7 must resolve to open B7 voicing");
                require_cond(stem::guitar_voicing_for_chord(ch_fmaj7, 0) == kOpenFmaj7, "Fmaj7 must resolve to open Fmaj7 voicing");

                // 2) F# Major (F# - C# - D#m - B): heavy barre key -> must suggest Capo 2, 4, or 6
                const auto ha_fs = make_ha(6, stem::ScaleMode::Ionian, {
                    {6,  "",  0.0,  4.0}, // F#
                    {1,  "",  4.0,  8.0}, // C#
                    {3,  "m", 8.0, 12.0}, // D#m
                    {11, "", 12.0, 16.0}, // B
                });
                const auto sug_fs = stem::suggest_guitar_capo(ha_fs, 0);
                std::cout << "  [M2 CAPO] F#-C#-D#m-B -> rec=" << (sug_fs.recommended ? "yes" : "no")
                          << " capo=" << sug_fs.capo_fret << " (" << sug_fs.played_key_label << ") open "
                          << sug_fs.open_pct_at_0 << "% -> " << sug_fs.open_pct_at_capo << "%\n";
                require_cond(sug_fs.recommended && (sug_fs.capo_fret == 2 || sug_fs.capo_fret == 4 || sug_fs.capo_fret == 6),
                             "F# Major must suggest ergonomic capo (2, 4, or 6)");
                require_cond(sug_fs.open_pct_at_capo >= 75, "Capo for F# Major must make >=75% chords open");

                // 3) G Major (G - D - Em - C): already 100% open -> must NOT suggest a capo!
                const auto ha_g = make_ha(7, stem::ScaleMode::Ionian, {
                    {7, "",  0.0,  4.0}, // G
                    {2, "",  4.0,  8.0}, // D
                    {4, "m", 8.0, 12.0}, // Em
                    {0, "", 12.0, 16.0}, // C
                });
                const auto sug_g = stem::suggest_guitar_capo(ha_g, 0);
                std::cout << "  [M2 CAPO] G-D-Em-C -> rec=" << (sug_g.recommended ? "yes" : "no")
                          << " capo=" << sug_g.capo_fret << " open=" << sug_g.open_pct_at_0 << "%\n";
                require_cond(!sug_g.recommended && sug_g.capo_fret == 0 && sug_g.open_pct_at_0 == 100,
                             "G-D-Em-C is already 100% open so no capo should be recommended");

                // 4) Song transposition (-2st on C Major -> Bb Major) should also recommend Capo 3!
                const auto ha_c_tr = make_ha(0, stem::ScaleMode::Ionian, {
                    {0, "",  0.0,  4.0}, // C -> Bb
                    {7, "",  4.0,  8.0}, // G -> F
                    {9, "m", 8.0, 12.0}, // Am -> Gm
                    {5, "", 12.0, 16.0}, // F -> Eb
                });
                const auto sug_tr = stem::suggest_guitar_capo(ha_c_tr, -2);
                require_cond(sug_tr.recommended && sug_tr.capo_fret == 3 && sug_tr.played_key_label == "G Major",
                             "C Major transposed -2st (=Bb) must recommend Capo 3 (G Major)");

                // 5) Export Chord Chart with Capo 3 (Markdown + ChordPro)
                const auto tmp_dir = std::filesystem::temp_directory_path() / "stem_capo_chart_test";
                std::filesystem::create_directories(tmp_dir);
                const auto md_path  = tmp_dir / "bb_capo3.md";
                const auto cho_path = tmp_dir / "bb_capo3.cho";
                const auto bg_bb    = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, 16.0);
                stem::export_chord_chart(md_path,  ha_bb, bg_bb, "Capo Test", 0, false, 3);
                stem::export_chord_chart(cho_path, ha_bb, bg_bb, "Capo Test", 0, true,  3);
                auto read_all = [](const std::filesystem::path& p) {
                    std::ifstream ifs(p);
                    std::ostringstream oss;
                    oss << ifs.rdbuf();
                    return oss.str();
                };
                const std::string md_txt  = read_all(md_path);
                const std::string cho_txt = read_all(cho_path);
                require_cond(md_txt.find("Fret 3") != std::string::npos && md_txt.find("G Major") != std::string::npos,
                             "Markdown chord chart must include Guitar Capo fret & played key");
                require_cond(md_txt.find("Em") != std::string::npos && md_txt.find("| G") != std::string::npos,
                             "Markdown chord chart must emit capo-adjusted chord labels (G, D, Em, C)");
                require_cond(cho_txt.find("{capo: 3}") != std::string::npos && cho_txt.find("[G]") != std::string::npos &&
                             cho_txt.find("[Em]") != std::string::npos,
                             "ChordPro chord chart must emit {capo: 3} and capo-adjusted [G]/[Em] tags");

                // 6) Multi-Tuning Guitar Voicing & Tuning-Aware Capo Tests across ALL 11 tunings!
                const std::array<int, 6> kAllOpen = {0, 0, 0, 0, 0, 0};
                auto make_ch = [](int rpc, const char* q, int bpc = -1) {
                    stem::ChordEvent c;
                    c.root_pc = rpc;
                    c.bass_pc = (bpc >= 0) ? bpc : rpc;
                    c.quality = q;
                    return c;
                };
                require_cond(stem::guitar_voicing_for_chord(make_ch(2, ""), 0, stem::GuitarTuning::OpenD) == kAllOpen,
                             "Open D: D major must be all 6 open strings");
                require_cond(stem::guitar_voicing_for_chord(make_ch(11, "m"), 0, stem::GuitarTuning::OpenD) == (std::array<int, 6>{-1, 2, 0, 0, 2, 0}),
                             "Open D: Bm must be open {-1,2,0,0,2,0}");
                require_cond(stem::guitar_voicing_for_chord(make_ch(7, ""), 0, stem::GuitarTuning::OpenD) == (std::array<int, 6>{5, 5, 5, 5, 5, 5}),
                             "Open D: G major must be 5th-fret 1-finger barre");
                require_cond(stem::guitar_voicing_for_chord(make_ch(7, ""), 0, stem::GuitarTuning::OpenG) == kAllOpen,
                             "Open G: G major must be all 6 open strings");
                require_cond(stem::guitar_voicing_for_chord(make_ch(4, ""), 0, stem::GuitarTuning::OpenE) == kAllOpen,
                             "Open E: E major must be all 6 open strings");
                require_cond(stem::guitar_voicing_for_chord(make_ch(0, ""), 0, stem::GuitarTuning::OpenC) == kAllOpen,
                             "Open C: C major must be all 6 open strings");
                require_cond(stem::guitar_voicing_for_chord(make_ch(2, "sus4"), 0, stem::GuitarTuning::DADGAD) == kAllOpen,
                             "DADGAD: Dsus4 must be all 6 open strings");
                require_cond(stem::guitar_voicing_for_chord(make_ch(2, ""), 0, stem::GuitarTuning::DropD) == (std::array<int, 6>{0, 0, 0, 2, 3, 2}),
                             "Drop D: D major must use open low-D {0,0,0,2,3,2}");
                require_cond(stem::guitar_voicing_for_chord(make_ch(0, ""), 0, stem::GuitarTuning::DropC) == (std::array<int, 6>{0, 0, 0, 2, 3, 2}),
                             "Drop C: C major must use open low-C {0,0,0,2,3,2}");
                require_cond(stem::guitar_voicing_for_chord(make_ch(3, ""), 0, stem::GuitarTuning::HalfStepDown) == (std::array<int, 6>{0, 2, 2, 1, 0, 0}),
                             "Eb Standard: Eb major must use open E shape");
                require_cond(stem::guitar_voicing_for_chord(make_ch(2, ""), 0, stem::GuitarTuning::FullStepDown) == (std::array<int, 6>{0, 2, 2, 1, 0, 0}),
                             "D Standard: D major must use open E shape");

                // Universal pitch-accuracy sweep: EVERY sounded string in EVERY tuning must strictly belong to chord_pitch_mask!
                const std::vector<stem::ChordEvent> test_chords = {
                    make_ch(0, ""), make_ch(2, ""), make_ch(4, ""), make_ch(5, ""), make_ch(7, ""), make_ch(9, ""),
                    make_ch(10, ""), make_ch(3, ""), make_ch(6, ""), make_ch(9, "m"), make_ch(4, "m"), make_ch(2, "m"),
                    make_ch(11, "m"), make_ch(7, "m"), make_ch(1, "m"), make_ch(7, "7"), make_ch(2, "7"),
                    make_ch(9, "m7"), make_ch(0, "maj7"), make_ch(2, "sus4"), make_ch(4, "5"), make_ch(7, "", 11)
                };
                for (int ti = 0; ti < stem::kNumGuitarTunings; ++ti) {
                    const auto tun = static_cast<stem::GuitarTuning>(ti);
                    const auto& sp = stem::guitar_tuning_spec(tun);
                    for (const auto& ch : test_chords) {
                        const auto fr      = stem::guitar_voicing_for_chord(ch, 0, tun);
                        const uint16_t msk = stem::chord_pitch_mask(ch, 0);
                        uint16_t cov       = 0;
                        int n_snd          = 0;
                        for (int s = 0; s < 6; ++s) {
                            if (fr[static_cast<size_t>(s)] < 0) continue;
                            ++n_snd;
                            const int pc = (sp.open_midi[static_cast<size_t>(s)] + fr[static_cast<size_t>(s)]) % 12;
                            require_cond((msk & (1u << pc)) != 0,
                                         std::string("Out-of-chord tone in ") + sp.short_name + " for " + ch.label(0));
                            cov |= static_cast<uint16_t>(1u << pc);
                        }
                        require_cond(n_snd >= 3 && (cov & (1u << ch.root_pc)) != 0,
                                     std::string("Missing root/strings in ") + sp.short_name + " for " + ch.label(0));
                    }
                }

                // Tuning-aware Capo suggestions:
                // (a) E Major (E-B-C#m-A) in Open D -> recommends Capo 2 (plays in Open D's native D Major!)
                const auto ha_emaj_od = make_ha(4, stem::ScaleMode::Ionian, {
                    {4,  "",  0.0,  4.0}, // E
                    {11, "",  4.0,  8.0}, // B
                    {1,  "m", 8.0, 12.0}, // C#m
                    {9,  "", 12.0, 16.0}, // A
                });
                const auto sug_od = stem::suggest_guitar_capo(ha_emaj_od, 0, 7, stem::GuitarTuning::OpenD);
                std::cout << "  [M2 TUNE] Open D on E-B-C#m-A -> rec=" << (sug_od.recommended ? "yes" : "no")
                          << " capo=" << sug_od.capo_fret << " (" << sug_od.played_key_label << ") open "
                          << sug_od.open_pct_at_0 << "% -> " << sug_od.open_pct_at_capo << "%\n";
                require_cond(sug_od.recommended && sug_od.capo_fret == 2 && sug_od.played_key_label == "D Major",
                             "Open D on E Major progression must recommend Capo 2 (D Major)");

                // (b) Gb Major (Gb-Db-Ebm-B) in Eb Standard -> plays in G-D-Em-C (100% open at Capo 0!)
                const auto ha_gb_eb = make_ha(6, stem::ScaleMode::Ionian, {
                    {6,  "",  0.0,  4.0}, // F#/Gb -> G shape
                    {1,  "",  4.0,  8.0}, // C#/Db -> D shape
                    {3,  "m", 8.0, 12.0}, // D#m/Ebm -> Em shape
                    {11, "", 12.0, 16.0}, // B -> C shape
                });
                const auto sug_eb = stem::suggest_guitar_capo(ha_gb_eb, 0, 7, stem::GuitarTuning::HalfStepDown);
                std::cout << "  [M2 TUNE] Eb Std on F#-C#-D#m-B -> rec=" << (sug_eb.recommended ? "yes" : "no")
                          << " capo=" << sug_eb.capo_fret << " open=" << sug_eb.open_pct_at_0 << "%\n";
                require_cond(!sug_eb.recommended && sug_eb.capo_fret == 0 && sug_eb.open_pct_at_0 == 100,
                             "Eb Standard plays F#-C#-D#m-B as 100% open G-D-Em-C shapes with no capo needed");

                // (b2) Whole-song guitar setup recommendation across Standard+Capo and alternate tunings
                {
                    const auto setup_gb = stem::suggest_guitar_setup(ha_gb_eb, 0, 7);
                    std::cout << "  [M2 SETUP] F#-C#-D#m-B -> tuning="
                              << stem::guitar_tuning_spec(setup_gb.tuning).short_name
                              << " capo=" << setup_gb.capo_fret
                              << " open=" << setup_gb.open_pct_at_setup << "%\n";
                    require_cond(setup_gb.recommended &&
                                     setup_gb.tuning == stem::GuitarTuning::HalfStepDown &&
                                     setup_gb.capo_fret == 0 &&
                                     setup_gb.open_pct_at_setup == 100,
                                 "suggest_guitar_setup() should recommend Eb Standard (Capo 0) for F#-C#-D#m-B");

                    const auto setup_bb = stem::suggest_guitar_setup(ha_bb, 0, 7);
                    std::cout << "  [M2 SETUP] Bb-F-Gm-Eb -> tuning="
                              << stem::guitar_tuning_spec(setup_bb.tuning).short_name
                              << " capo=" << setup_bb.capo_fret
                              << " open=" << setup_bb.open_pct_at_setup << "%\n";
                    require_cond(setup_bb.recommended &&
                                     setup_bb.tuning == stem::GuitarTuning::Standard &&
                                     setup_bb.capo_fret == 3,
                                 "suggest_guitar_setup() should recommend Standard + Capo 3 for Bb-F-Gm-Eb");

                    const auto setup_g = stem::suggest_guitar_setup(ha_g, 0, 7);
                    require_cond(!setup_g.recommended &&
                                     setup_g.tuning == stem::GuitarTuning::Standard &&
                                     setup_g.capo_fret == 0,
                                 "suggest_guitar_setup() should keep Standard + Capo 0 for open G Major");
                }

                // (c) Chord chart export with Open D + Capo 2
                const auto od_md  = tmp_dir / "opend_capo2.md";
                const auto od_cho = tmp_dir / "opend_capo2.cho";
                stem::export_chord_chart(od_md,  ha_emaj_od, bg_bb, "Open D Test", 0, false, 2, stem::GuitarTuning::OpenD);
                stem::export_chord_chart(od_cho, ha_emaj_od, bg_bb, "Open D Test", 0, true,  2, stem::GuitarTuning::OpenD);
                const std::string od_md_txt  = read_all(od_md);
                const std::string od_cho_txt = read_all(od_cho);
                require_cond(od_md_txt.find("Open D (D A D F# A d)") != std::string::npos &&
                             od_md_txt.find("Fret 2") != std::string::npos,
                             "Markdown chord chart includes Open D tuning metadata and Capo 2");
                require_cond(od_cho_txt.find("Guitar Tuning: Open D (D A D F# A d)") != std::string::npos &&
                             od_cho_txt.find("{capo: 2}") != std::string::npos,
                             "ChordPro chord chart includes Open D tuning comment and {capo: 2}");

                // 7) Guitar Chord Simplification (This One & All) across Standard, Capo, and Open D!
                {
                    stem::KeyScaleResult c_key;
                    c_key.tonic_pc = 0; c_key.mode = stem::ScaleMode::Ionian; c_key.confidence = 0.95f;
                    bool chg = false;

                    // C6 -> C (classic open C instead of awkward 4-finger/barre C6!)
                    const auto c6_in   = make_ch(0, "6");
                    const auto c6_simp = stem::simplify_chord_for_guitar(c6_in, 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    std::cout << "  [M2 SIMP] C6 -> " << c6_simp.label(0)
                              << " (diff " << std::fixed << std::setprecision(2)
                              << stem::guitar_voicing_difficulty(stem::guitar_voicing_for_chord(c6_in, 0)) << " -> "
                              << stem::guitar_voicing_difficulty(stem::guitar_voicing_for_chord(c6_simp, 0)) << ")\n";
                    require_cond(chg && c6_simp.label(0) == "C", "C6 must simplify to open C");
                    require_cond(stem::guitar_voicing_difficulty(stem::guitar_voicing_for_chord(c6_simp, 0)) <
                                     stem::guitar_voicing_difficulty(stem::guitar_voicing_for_chord(c6_in, 0)),
                                 "Simplified C6 must be strictly easier to finger");

                    // F barre -> open Fmaj7, Bm barre -> open Bm7, C#m7b5 -> open Em, G#dim -> open E7
                    const auto f_simp = stem::simplify_chord_for_guitar(make_ch(5, ""), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && f_simp.label(0) == "Fmaj7", "F barre simplifies to open Fmaj7");
                    const auto bm_simp = stem::simplify_chord_for_guitar(make_ch(11, "m"), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && bm_simp.label(0) == "Bm7", "Bm barre simplifies to open Bm7");
                    const auto csm7b5_simp = stem::simplify_chord_for_guitar(make_ch(1, "m7b5"), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && csm7b5_simp.label(0) == "Em", "C#m7b5 simplifies to open Em");
                    const auto gsdim_simp = stem::simplify_chord_for_guitar(make_ch(8, "dim"), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && gsdim_simp.label(0) == "E7", "G#dim simplifies to open E7");

                    // Slash chords (Am7/G -> Am7, Gsus2/A -> G)
                    const auto am7g_simp = stem::simplify_chord_for_guitar(make_ch(9, "m7", 7), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && am7g_simp.label(0) == "Am7", "Am7/G simplifies to open Am7");
                    const auto gsus_simp = stem::simplify_chord_for_guitar(make_ch(7, "sus2", 9), 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                    require_cond(chg && gsus_simp.label(0) == "G", "Gsus2/A simplifies to open G");

                    // Already easy open chords stay unchanged!
                    for (const auto& easy : {make_ch(4, "m"), make_ch(0, ""), make_ch(7, ""), make_ch(9, "m")}) {
                        const auto stay = stem::simplify_chord_for_guitar(easy, 0, 0, stem::GuitarTuning::Standard, &c_key, &chg);
                        require_cond(!chg && stay.label(0) == easy.label(0),
                                     "Already-easy open chord " + easy.label(0) + " stays unchanged");
                    }

                    // Capo & Open D aware simplification: Eb6 @ Capo 3 (=C6 shape) -> Eb (open C shape);
                    // Bb6 @ Capo 3 (=2-finger open G6 {3,2,0,0,0,0}) is already effortless; D6 in Open D -> all-open D!
                    const auto eb6_simp = stem::simplify_chord_for_guitar(make_ch(3, "6"), 0, 3, stem::GuitarTuning::Standard, nullptr, &chg);
                    require_cond(chg && eb6_simp.label(0) == "D#", "Eb6 @ Capo 3 (=C6 shape) simplifies to Eb (open C shape)");
                    const auto bb6_g6_d = stem::guitar_voicing_difficulty(stem::guitar_voicing_for_chord(make_ch(10, "6"), -3));
                    require_cond(bb6_g6_d < 0.6, "Bb6 @ Capo 3 (2-finger open G6) is already effortless");
                    const auto d6_od = stem::simplify_chord_for_guitar(make_ch(2, "6"), 0, 0, stem::GuitarTuning::OpenD, nullptr, &chg);
                    require_cond(chg && d6_od.label(0) == "D", "D6 in Open D simplifies to all-open D");

                    // Batch Simplify All leaves easy chords intact and simplifies complex ones
                    auto ha_batch = make_ha(0, stem::ScaleMode::Ionian, {
                        {0, "6",  0.0,  2.0}, // C6 -> C
                        {4, "m",  2.0,  4.0}, // Em -> unchanged
                        {5, "",   4.0,  6.0}, // F  -> Fmaj7
                        {7, "",   6.0,  8.0}, // G  -> unchanged
                    });
                    const int n_simp = stem::simplify_all_chords_for_guitar(ha_batch, 0, 0, stem::GuitarTuning::Standard);
                    std::cout << "  [M2 SIMP] Batch Simplify All (C6-Em-F-G) -> " << n_simp << " changed:";
                    for (const auto& c : ha_batch.chords) std::cout << " " << c.label(0);
                    std::cout << "\n";
                    require_cond(n_simp == 2 && ha_batch.chords[0].label(0) == "C" && ha_batch.chords[1].label(0) == "Em" &&
                                 ha_batch.chords[2].label(0) == "Fmaj7" && ha_batch.chords[3].label(0) == "G",
                                 "Simplify All simplifies only C6 and F while preserving Em and G");
                }

                // 8) Boundary-safe find_chord_index_at (exact boundary + sub-sample rounding tolerance)
                {
                    const auto ha_bnd = make_ha(0, stem::ScaleMode::Ionian, {
                        {0, "", 0.000000, 0.5002918369},
                        {9, "m", 0.5002918369, 1.0005836738},
                        {5, "", 1.0005836738, 1.5008755107},
                        {7, "", 1.5008755107, 2.0011673476},
                    });
                    for (size_t i = 0; i < ha_bnd.chords.size(); ++i) {
                        const double t0 = ha_bnd.chords[i].start_sec;
                        require_cond(stem::find_chord_index_at(ha_bnd.chords, t0) == static_cast<int>(i),
                                     "Exact chord start selects chord i (never i-1)");
                        if (i > 0) {
                            require_cond(stem::find_chord_index_at(ha_bnd.chords, t0 - 1.5e-5) == static_cast<int>(i),
                                         "Sub-sample -15us boundary jitter still selects chord i");
                        }
                    }
                }
                std::filesystem::remove_all(tmp_dir);
            }
        }

        // 9. Sparse Bar-Pivot Alignment Tests (Initial Silence, 6/8 Echoes, Live-Band Drift, Partial Bars, Half-Time)
        {
            auto eval_bar_err = [](const stem::BeatGrid& g, const std::vector<double>& ref_dbs) {
                double sum = 0.0, mx = 0.0;
                for (double t : ref_dbs) {
                    double best = 1e9;
                    for (double d : g.downbeats_sec) best = std::min(best, std::abs(d - t));
                    sum += best;
                    mx = std::max(mx, best);
                }
                return std::pair<double, double>{ref_dbs.empty() ? 0.0 : (sum / static_cast<double>(ref_dbs.size())), mx};
            };

            // 9a. Initial Silence (3.70s silence + phantom border beat at 0.02s, 120.00 BPM 4/4)
            {
                std::vector<double> bs = {0.02};
                std::vector<float>  bp = {0.75f};
                std::vector<double> ds;
                std::vector<float>  dp;
                for (int k = 0; k < 120; ++k) {
                    bs.push_back(3.70 + 0.5 * k);
                    bp.push_back(0.98f);
                    if (k % 4 == 0) {
                        ds.push_back(3.70 + 0.5 * k);
                        dp.push_back(0.99f);
                    }
                }
                std::vector<float> rms(65 * 50, -12.0f);
                for (int f = 0; f < static_cast<int>(3.60 * 50); ++f) rms[static_cast<size_t>(f)] = -120.0f;

                const auto g = stem::build_tempo_grid(bs, bp, ds, dp, 65.0, true, 120.0, &rms, 50.0);
                const auto [mean_e, max_e] = eval_bar_err(g, ds);
                std::cout << "  [M1 GRID1] Initial silence (3.70s, 120 BPM): pivs=" << g.bar_pivots.size()
                          << " p0=" << std::fixed << std::setprecision(3) << g.bar_pivots[0].time_sec
                          << "s bpm=" << g.bar_pivots[0].bpm << " max=" << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() == 1, "Constant track with initial silence uses 1 pivot");
                require_cond(std::abs(g.bar_pivots[0].time_sec - 3.70) < 0.015, "Pivot 0 locks onto exact 3.70s first bar");
                require_cond(std::abs(g.bar_pivots[0].bpm - 120.0) < 0.05, "Exact 120.00 BPM recovered");
                require_cond(max_e < 0.015, "All bars align within 15ms");
            }

            // 9b. 6/8 Compound Meter (152.00 BPM, 0.14s initial silence, strong beat-4 half-bar echoes)
            {
                std::vector<double> bs, ds, true_ds;
                std::vector<float>  bp, dp;
                const double beat_s = 60.0 / 152.0;
                const double bar_s  = 6.0 * beat_s;
                for (int bar = 0; bar < 60; ++bar) {
                    const double t0 = 0.14 + bar * bar_s;
                    true_ds.push_back(t0);
                    ds.push_back(t0);
                    dp.push_back(0.99f);
                    if (bar % 2 == 0) {
                        ds.push_back(t0 + 3.0 * beat_s); // beat-4 echo
                        dp.push_back(0.66f);
                    }
                    for (int b = 0; b < 6; ++b) {
                        bs.push_back(t0 + b * beat_s);
                        bp.push_back(0.99f);
                    }
                }
                const auto g = stem::build_tempo_grid(bs, bp, ds, dp, 150.0, true, 120.0);
                const auto [mean_e, max_e] = eval_bar_err(g, true_ds);
                std::cout << "  [M1 GRID2] 6/8 Ballad (0.14s sil, 152 BPM + beat-4 echoes): pivs=" << g.bar_pivots.size()
                          << " p0=" << std::fixed << std::setprecision(3) << g.bar_pivots[0].time_sec
                          << "s bpm=" << g.bar_pivots[0].bpm << " meter=" << g.beats_per_bar << "/" << g.beat_unit
                          << " max=" << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() == 1, "Steady 6/8 ballad with beat-4 echoes collapses to 1 pivot");
                require_cond(g.beats_per_bar == 6 && g.beat_unit == 8, "Detected 6/8 compound meter");
                require_cond(std::abs(g.bar_pivots[0].time_sec - 0.14) < 0.015, "Pivot 0 locks onto 0.14s (not 0.00s)");
                require_cond(std::abs(g.bar_pivots[0].bpm - 152.0) < 0.05, "Exact 152.00 BPM recovered");
                require_cond(max_e < 0.015, "All 60 6/8 bars aligned within 15ms");
            }

            // 9c. Live-Band Continuous Tempo Drift (118 -> 125 -> 115 BPM over 60 bars)
            {
                std::vector<double> bs, ds;
                double t = 0.62;
                for (int bar = 0; bar < 60; ++bar) {
                    const double bpm = (bar < 25) ? (118.0 + 7.0 * (bar / 25.0))
                                                  : (125.0 - 10.0 * ((bar - 25) / 35.0));
                    ds.push_back(t);
                    for (int b = 0; b < 4; ++b) bs.push_back(t + b * (60.0 / bpm));
                    t += 4.0 * (60.0 / bpm);
                }
                const auto g = stem::build_tempo_grid(bs, ds, t + 2.0, true, 120.0);
                const auto [mean_e, max_e] = eval_bar_err(g, ds);
                std::cout << "  [M1 GRID3] Live-Band Drift (118->125->115, 60 bars): pivs=" << g.bar_pivots.size()
                          << " mean=" << std::fixed << std::setprecision(1) << (mean_e * 1000.0)
                          << "ms max=" << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() >= 3 && g.bar_pivots.size() <= 12, "Sparse compact pivots for live drift");
                require_cond(mean_e < 0.015 && max_e < 0.035, "Live-band bars tracked tightly (<15ms mean, <35ms max)");
            }

            // 9d. Partial Transition Bars (125 BPM 4/4 with 2/4 bar @16 & 3/4 bar @32)
            {
                std::vector<double> bs, ds;
                double t = 0.40;
                const double bt = 60.0 / 125.0;
                double t_bar16 = 0.0, t_bar17 = 0.0, t_bar32 = 0.0, t_bar33 = 0.0;
                for (int bar = 0; bar < 48; ++bar) {
                    const int n = (bar == 16) ? 2 : ((bar == 32) ? 3 : 4);
                    if (bar == 16) t_bar16 = t;
                    if (bar == 17) t_bar17 = t;
                    if (bar == 32) t_bar32 = t;
                    if (bar == 33) t_bar33 = t;
                    ds.push_back(t);
                    for (int b = 0; b < n; ++b) bs.push_back(t + b * bt);
                    t += n * bt;
                }
                const auto g = stem::build_tempo_grid(bs, ds, t + 2.0, true, 120.0);
                const auto [mean_e, max_e] = eval_bar_err(g, ds);
                auto beats_in = [&](double a, double b) {
                    int cnt = 0;
                    for (double x : g.beats_sec) if (x >= a - 0.03 && x < b - 0.03) ++cnt;
                    return cnt;
                };
                const int b16 = beats_in(t_bar16, t_bar17);
                const int b32 = beats_in(t_bar32, t_bar33);
                std::cout << "  [M1 GRID4] Partial Bars (2/4 @16 & 3/4 @32): pivs=" << g.bar_pivots.size()
                          << " max=" << std::fixed << std::setprecision(1) << (max_e * 1000.0)
                          << "ms beats(bar16)=" << b16 << " beats(bar32)=" << b32 << "\n";
                require_cond(g.bar_pivots.size() == 3, "2 partial transition bars produce 3 exact pivots");
                require_cond(max_e < 0.015, "All bars before and after partial transitions align within 15ms");
                require_cond(b16 == 2 && b32 == 3, "Partial 2/4 and 3/4 bars subdivided into exact 2 and 3 beats");
            }

            // 9e. Half-Time Feel Bridge (200 BPM -> 8-bar half-time feel -> 200 BPM):
            //     Must stay in ONE consistent tempo octave (NO confusing 2x / 0.5x BPM jump!).
            {
                std::vector<double> bs, ds;
                double t = 0.30;
                for (int bar = 0; bar < 40; ++bar) {
                    const double bpm = (bar >= 16 && bar < 24) ? 100.0 : 200.0;
                    ds.push_back(t);
                    for (int b = 0; b < 4; ++b) bs.push_back(t + b * (60.0 / bpm));
                    t += 4.0 * (60.0 / bpm);
                }
                const auto g = stem::build_tempo_grid(bs, ds, t + 2.0, true, 120.0);
                const auto [mean_e, max_e] = eval_bar_err(g, ds);
                std::cout << "  [M1 GRID5] Half-Time Feel Bridge (single octave 200 BPM): pivs=" << g.bar_pivots.size()
                          << " p0_bpm=" << g.bar_pivots[0].bpm
                          << " max=" << std::fixed << std::setprecision(1) << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() <= 2, "Half-time feel bridge stays compact without octave fragmentation");
                for (const auto& pv : g.bar_pivots) {
                    require_cond(std::abs(pv.bpm - 200.0) < 1.5,
                                 "All pivots stay in consistent 200 BPM octave (no sudden 0.5x/2x BPM jumps)");
                }
                require_cond(max_e < 0.015, "All bars across half-time feel bridge aligned within 15ms");
            }

            // 9f. Live-Band Bar-Structure Protection (Dada Patrasova regression):
            //     Temporary Beat-1 <-> Beat-3 downbeat label flips + sparse half-rate bridge must NEVER
            //     place mid-bar/off-beat pivots or flip BPM by 0.5x/2x!
            {
                std::vector<double> bs, ds, true_ds;
                std::vector<float>  bp, dp;
                double t = 0.54;
                for (int bar = 0; bar < 80; ++bar) {
                    const double bpm = (bar >= 18 && bar < 24) ? 235.0
                                     : (bar >= 44 && bar < 50) ? 236.0
                                                               : 241.0;
                    const double bt = 60.0 / bpm;
                    true_ds.push_back(t);
                    const bool beat3_flip   = (bar >= 24 && bar < 38);
                    const bool sparse_bridge = (bar >= 52 && bar < 68);
                    if (sparse_bridge) {
                        // Sparse half-rate beats (every 2 beats) + flipped downbeat every 2 bars on beat 3
                        bs.push_back(t);            bp.push_back(0.99f);
                        bs.push_back(t + 2.0 * bt); bp.push_back(0.99f);
                        if (bar % 2 == 0) {
                            ds.push_back(t + 2.0 * bt);
                            dp.push_back(0.95f);
                        }
                    } else {
                        for (int b = 0; b < 4; ++b) {
                            bs.push_back(t + b * bt);
                            bp.push_back(0.99f);
                        }
                        if (beat3_flip) {
                            ds.push_back(t + 2.0 * bt); // neural net flipped onto beat 3!
                            dp.push_back(0.98f);
                        } else {
                            ds.push_back(t);
                            dp.push_back(0.99f);
                        }
                    }
                    t += 4.0 * bt;
                }
                const double dur = t + 1.5;
                std::vector<float> flat_rms(static_cast<size_t>(std::ceil(dur * 50.0)), -18.0f);
                const auto g = stem::build_tempo_grid(bs, bp, ds, dp, dur, true, 120.0, &flat_rms, 50.0);
                const auto [mean_e, max_e] = eval_bar_err(g, true_ds);
                std::cout << "  [M1 GRID6] Live-Band Beat-3 Flip + Sparse Bridge: pivs=" << g.bar_pivots.size()
                          << " mean=" << std::fixed << std::setprecision(1) << (mean_e * 1000.0)
                          << "ms max=" << (max_e * 1000.0) << "ms\n";
                require_cond(g.beats_per_bar == 4 && g.beat_unit == 4, "Detected 4/4 meter cleanly");
                for (size_t i = 0; i < g.bar_pivots.size(); ++i) {
                    const auto& pv = g.bar_pivots[i];
                    require_cond(pv.bpm >= 225.0 && pv.bpm <= 255.0,
                                 "Zero 0.5x/2x BPM octave flips across live-band + sparse bridge");
                    if (i > 0) {
                        const double dt_p   = pv.time_sec - g.bar_pivots[i - 1].time_sec;
                        const double beats_d = dt_p * g.bar_pivots[i - 1].bpm / 60.0;
                        const double rem4    = std::fmod(beats_d, 4.0);
                        const double dist4   = std::min(rem4, 4.0 - rem4);
                        require_cond(dist4 < 0.20,
                                     "Every pivot respects 4/4 bar structure (multiple of 4 beats, never mid-bar)");
                    }
                }
                require_cond(mean_e < 0.015 && max_e < 0.035,
                             "True bar phase preserved across beat-3 flip & sparse bridge");
            }

            // 9g. Waveform Transition-Guided Pivots + Pause Re-entry + Ritardando (HAPPY & Waltz regression)
            {
                // Subtest A: 160 BPM 4/4 with 8s silence breakdown + phase shift + sparse 2-bar re-entry
                std::vector<double> bs, ds, true_ds;
                std::vector<float>  bp, dp;
                const double bt = 60.0 / 160.0;
                double t = 2.00;
                for (int bar = 0; bar < 40; ++bar) {
                    true_ds.push_back(t);
                    ds.push_back(t); dp.push_back(0.99f);
                    for (int b = 0; b < 4; ++b) { bs.push_back(t + b * bt); bp.push_back(0.99f); }
                    t += 4.0 * bt;
                }
                const double break_start = t;
                t += 8.20; // 8.2s free-time pause (not an integer multiple of bars!)
                const double break_end = t;
                for (int bar = 0; bar < 20; ++bar) {
                    true_ds.push_back(t);
                    if (bar == 0 || bar % 2 == 0) {
                        ds.push_back(t); dp.push_back(0.96f);
                    }
                    bs.push_back(t);            bp.push_back(0.95f);
                    bs.push_back(t + 2.0 * bt); bp.push_back(0.85f);
                    t += 4.0 * bt;
                }
                const double dur = t + 2.0;
                std::vector<float> rms(static_cast<size_t>(std::ceil(dur * 50.0)), -12.0f);
                for (size_t f = 0; f < rms.size(); ++f) {
                    const double ft = static_cast<double>(f) / 50.0;
                    if (ft < 1.90 || (ft > break_start + 0.2 && ft < break_end - 0.1)) rms[f] = -46.0f;
                }
                const auto g = stem::build_tempo_grid(bs, bp, ds, dp, dur, true, 120.0, &rms, 50.0);
                const auto [mean_e, max_e] = eval_bar_err(g, true_ds);
                std::cout << "  [M1 GRID7a] 8s Breakdown Re-entry (160 BPM): pivs=" << g.bar_pivots.size()
                          << " p0=" << std::fixed << std::setprecision(2) << g.bar_pivots[0].time_sec
                          << "s@" << g.bar_pivots[0].bpm << " p1=" << (g.bar_pivots.size() > 1 ? g.bar_pivots[1].time_sec : -1.0)
                          << "s@" << (g.bar_pivots.size() > 1 ? g.bar_pivots[1].bpm : 0.0)
                          << " max=" << std::setprecision(1) << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() == 2, "Breakdown pause yields exactly 2 pivots (start + re-entry)");
                require_cond(std::abs(g.bar_pivots[1].time_sec - break_end) < 0.03, "Realignment pivot lands at waveform re-entry");
                require_cond(std::abs(g.bar_pivots[0].bpm - 160.0) < 0.5 && std::abs(g.bar_pivots[1].bpm - 160.0) < 0.5,
                             "Re-entry pivot stays at 160 BPM (never drops to 80 BPM)");
                require_cond(max_e < 0.020, "All bars before and after 8s breakdown align within 20ms");
            }
            {
                // Subtest B: 3/4 Waltz (168 BPM) -> dramatic 2.5s pause -> slow 128 BPM outro (no 84 BPM half-time!)
                std::vector<double> bs, ds, true_ds;
                std::vector<float>  bp, dp;
                double t = 0.60;
                for (int bar = 0; bar < 40; ++bar) {
                    const double bt = 60.0 / 168.0;
                    true_ds.push_back(t);
                    ds.push_back(t); dp.push_back(0.99f);
                    for (int b = 0; b < 3; ++b) { bs.push_back(t + b * bt); bp.push_back(0.99f); }
                    t += 3.0 * bt;
                }
                const double pause_start = t;
                t += 2.50;
                const double pause_end = t;
                for (int bar = 0; bar < 8; ++bar) {
                    const double bt = 60.0 / 128.0;
                    true_ds.push_back(t);
                    ds.push_back(t); dp.push_back(0.98f);
                    for (int b = 0; b < 3; ++b) { bs.push_back(t + b * bt); bp.push_back(0.98f); }
                    t += 3.0 * bt;
                }
                const double dur = t + 2.0;
                std::vector<float> rms(static_cast<size_t>(std::ceil(dur * 50.0)), -14.0f);
                for (size_t f = 0; f < rms.size(); ++f) {
                    const double ft = static_cast<double>(f) / 50.0;
                    if (ft < 0.50 || (ft > pause_start + 0.15 && ft < pause_end - 0.10)) rms[f] = -36.0f;
                }
                const auto g = stem::build_tempo_grid(bs, bp, ds, dp, dur, true, 120.0, &rms, 50.0);
                const auto [mean_e, max_e] = eval_bar_err(g, true_ds);
                std::cout << "  [M1 GRID7b] 3/4 Waltz Ritardando Outro (168->128 BPM): pivs=" << g.bar_pivots.size()
                          << " p0=" << std::fixed << std::setprecision(1) << g.bar_pivots[0].bpm
                          << " p_last=" << g.bar_pivots.back().bpm
                          << " max=" << (max_e * 1000.0) << "ms\n";
                require_cond(g.beats_per_bar == 3 && g.beat_unit == 4, "Detected 3/4 waltz meter");
                require_cond(g.bar_pivots.size() == 2, "Waltz pause + slow outro collapses to 2 clean pivots");
                require_cond(std::abs(g.bar_pivots[0].bpm - 168.0) < 0.5 &&
                             std::abs(g.bar_pivots[1].bpm - 128.0) < 0.8,
                             "Tracks genuine 168 -> 128 BPM slowdown without 84 BPM half-time glitch");
                require_cond(max_e < 0.020, "All waltz bars aligned within 20ms");
            }
        }

        // 10. YouTube Download (yt-dlp) URL Sanitization, Detection, Subprocess Progress, Errors & Cancellation
        {
            std::string err;
            require_cond(stem::normalize_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=RD1", &err) ==
                             "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=RD1",
                         "Standard YouTube URL passes cleanly");
            require_cond(stem::normalize_youtube_url("youtu.be/dQw4w9WgXcQ", &err) == "https://youtu.be/dQw4w9WgXcQ",
                         "Bare youtu.be link gets https:// prefix");
            require_cond(stem::normalize_youtube_url("Check this song:\n  <https://music.youtube.com/watch?v=abc123XYZ>  \n", &err) ==
                             "https://music.youtube.com/watch?v=abc123XYZ",
                         "Multi-line clipboard share snippet extracts YouTube URL cleanly");
            require_cond(stem::normalize_youtube_url("", &err).empty() && !err.empty(), "Empty URL rejected");
            require_cond(stem::normalize_youtube_url("--exec=evil", &err).empty(), "Flag injection rejected");
            require_cond(stem::normalize_youtube_url("file:///etc/passwd", &err).empty(), "Non-HTTP file:// scheme rejected");
            require_cond(stem::normalize_youtube_url("not a link", &err).empty(), "Plain non-URL text rejected");

            const std::string help = stem::yt_dlp_install_help_text();
            require_cond(help.find("yt-dlp") != std::string::npos && help.find("~/.local/bin/yt-dlp") != std::string::npos,
                         "Install help text includes yt-dlp instructions");

            const auto missing_st = stem::detect_yt_dlp("/nonexistent/path/to/yt-dlp");
            require_cond(!missing_st.available, "Missing explicit yt-dlp path reports unavailable");

#ifndef _WIN32
            const auto yt_tmp = std::filesystem::temp_directory_path() / "stem_yt_dl_unit_test";
            std::filesystem::remove_all(yt_tmp);
            std::filesystem::create_directories(yt_tmp);
            const auto out_dir = yt_tmp / "downloads";

            auto write_exec_script = [](const std::filesystem::path& p, const std::string& body) {
                std::ofstream ofs(p, std::ios::trunc);
                ofs << "#!/usr/bin/env bash\n" << body << "\n";
                ofs.close();
                std::filesystem::permissions(
                    p,
                    std::filesystem::perms::owner_exec | std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                    std::filesystem::perm_options::replace);
            };

            // (a) Mock yt-dlp happy path: checks progress callbacks, --no-playlist, and STEM_FILE output capture
            const auto mock_ok = yt_tmp / "mock_yt_dlp_ok.sh";
            const auto fake_wav = out_dir / "Mock Song [abc123].wav";
            write_exec_script(mock_ok,
                "set -euo pipefail\n"
                "echo '[youtube] abc123: Downloading webpage'\n"
                "echo '[download]  45.0% of   3.00MiB at  2.00MiB/s ETA 00:01'\n"
                "echo '[ExtractAudio] Destination: " + fake_wav.string() + "'\n"
                "printf 'RIFFmock' > '" + fake_wav.string() + "'\n"
                "echo 'STEM_FILE:" + fake_wav.string() + "'\n");

            const auto ok_st = stem::detect_yt_dlp(mock_ok);
            require_cond(ok_st.available && ok_st.yt_dlp_path == mock_ok && !ok_st.yt_dlp_in_container,
                         "detect_yt_dlp finds executable script");

            // Verify distrobox-exported wrapper detection sets yt_dlp_in_container & has_ffmpeg
            const auto mock_dbox = yt_tmp / "mock_dbox_yt_dlp.sh";
            {
                std::ofstream ofs(mock_dbox, std::ios::trunc);
                ofs << "#!/bin/sh\n# distrobox_binary\n# name: develop\necho ok\n";
                ofs.close();
                std::filesystem::permissions(
                    mock_dbox,
                    std::filesystem::perms::owner_exec | std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                    std::filesystem::perm_options::replace);
            }
            const auto dbox_st = stem::detect_yt_dlp(mock_dbox);
            require_cond(dbox_st.available && dbox_st.yt_dlp_in_container && dbox_st.has_ffmpeg,
                         "detect_yt_dlp recognizes distrobox wrapper and relies on container ffmpeg");

            int progress_events = 0;
            float max_frac      = 0.0f;
            const auto dl_path  = stem::download_youtube_audio(
                "https://youtu.be/abc123XYZ", out_dir, ok_st, nullptr,
                [&](const stem::YouTubeDownloadProgress& p) {
                    ++progress_events;
                    max_frac = std::max(max_frac, p.fraction);
                });
            std::cout << "  [YT-DLP]  Mock download OK -> " << dl_path.filename().string()
                      << " (progress_events=" << progress_events << ", max_frac=" << max_frac << ")\n";
            require_cond(dl_path == fake_wav && std::filesystem::is_regular_file(dl_path), "Returned downloaded audio path");
            require_cond(progress_events >= 3 && max_frac >= 0.99f, "Streamed yt-dlp progress callbacks");

            // (b) Mock yt-dlp error propagation
            const auto mock_err = yt_tmp / "mock_yt_dlp_err.sh";
            write_exec_script(mock_err,
                "echo 'ERROR: [youtube] badid: Video unavailable' >&2\n"
                "exit 1\n");
            bool got_err = false;
            try {
                (void)stem::download_youtube_audio("https://youtu.be/badid", out_dir, stem::detect_yt_dlp(mock_err));
            } catch (const std::runtime_error& e) {
                got_err = (std::string(e.what()).find("Video unavailable") != std::string::npos);
            }
            require_cond(got_err, "yt-dlp error message propagated clearly");

            // (c) Mock yt-dlp mid-download cancellation terminates child cleanly
            const auto mock_slow = yt_tmp / "mock_yt_dlp_slow.sh";
            write_exec_script(mock_slow,
                "echo '[download]  10.0% of 100.00MiB'\n"
                "sleep 10\n");
            std::atomic<bool> cancel_yt{false};
            std::thread canceller([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(120));
                cancel_yt.store(true, std::memory_order_release);
            });
            const auto t_c0 = std::chrono::steady_clock::now();
            bool got_cancel = false;
            try {
                (void)stem::download_youtube_audio("https://youtu.be/slow123", out_dir, stem::detect_yt_dlp(mock_slow), &cancel_yt);
            } catch (const stem::PipelineCancelledException&) {
                got_cancel = true;
            }
            canceller.join();
            const double cancel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
            std::cout << "  [YT-DLP]  Mid-download cancellation completed in " << std::fixed << std::setprecision(1) << cancel_ms << " ms\n";
            require_cond(got_cancel && cancel_ms < 1500.0, "Cancellation aborts yt-dlp subprocess cleanly and quickly");

            std::filesystem::remove_all(yt_tmp);
#endif
        }

        // =====================================================================
        // Export Loop / Whole Song to MP3 (320/192 kbps) & WAV Respecting Per-Track Mixer Settings
        // =====================================================================
        {
            const auto exp_tmp = std::filesystem::temp_directory_path() / "stem_export_mp3_loop_test";
            std::filesystem::remove_all(exp_tmp);
            std::filesystem::create_directories(exp_tmp);

            const int sr = 44100;
            const size_t n4s = static_cast<size_t>(sr * 4);
            std::array<stem::StereoBuffer, stem::kNumStems> stems;
            std::array<std::vector<stem::DuckRegion>, stem::kNumStems> ducks;
            std::array<stem::StemMixerState, stem::kNumStems> mixers;
            stem::MasterPlaybackState master;
            master.master_gain     = 1.0f;
            master.limiter_enabled = true;

            auto fill_tone = [&](stem::StemKind k, float hz, float amp) {
                auto& sb = stems[static_cast<size_t>(k)];
                sb.sample_rate = sr;
                sb.left.resize(n4s);
                sb.right.resize(n4s);
                for (size_t i = 0; i < n4s; ++i) {
                    const float v = amp * std::sin(2.0f * 3.14159265f * hz * static_cast<float>(i) / static_cast<float>(sr));
                    sb.left[i]  = v;
                    sb.right[i] = v;
                }
            };
            fill_tone(stem::StemKind::Drums,  220.0f, 0.35f);
            fill_tone(stem::StemKind::Bass,   330.0f, 0.25f);
            fill_tone(stem::StemKind::Vocals, 880.0f, 0.30f);

            // Per-track mixer state: Drums Muted, Bass Soloed + Hard Left (-1.0) + Gain 1.4 + Duck in [2.0..3.0s], Vocals un-soloed!
            mixers[static_cast<size_t>(stem::StemKind::Drums)].mute = true;
            auto& bmx = mixers[static_cast<size_t>(stem::StemKind::Bass)];
            bmx.solo  = true;
            bmx.pan   = -1.0f; // Hard Left -> Right channel must be silent!
            bmx.gain  = 1.4f;
            ducks[static_cast<size_t>(stem::StemKind::Bass)].push_back(stem::DuckRegion{2.0, 3.0, -60.0f, 20.0f});

            // 1. Export Loop [1.0s .. 2.5s] (1.5s duration) -> respects Solo, Mute, Pan, Gain, and Duck timing!
            const auto loop_mix = stem::render_studio_mixdown(
                stems, ducks, mixers, master, stem::ExportPreset::CustomMix, 1.0, 2.5, true);
            require_cond(std::abs(static_cast<int>(loop_mix.num_frames()) - static_cast<int>(sr * 1.5)) <= 4,
                         "Loop mixdown slices exact [1.0..2.5s] duration (1.50s)");

            auto rms_range = [](const std::vector<float>& ch, size_t a, size_t b) {
                double s = 0.0;
                for (size_t i = a; i < b && i < ch.size(); ++i) s += static_cast<double>(ch[i]) * ch[i];
                return 20.0 * std::log10(std::sqrt(s / std::max<size_t>(1, b - a)) + 1e-12);
            };
            const double l_active_db = rms_range(loop_mix.left,  static_cast<size_t>(0.1 * sr), static_cast<size_t>(0.8 * sr));
            const double r_active_db = rms_range(loop_mix.right, static_cast<size_t>(0.1 * sr), static_cast<size_t>(0.8 * sr));
            const double l_ducked_db = rms_range(loop_mix.left,  static_cast<size_t>(1.1 * sr), static_cast<size_t>(1.4 * sr));
            require_cond(l_active_db > -15.0 && r_active_db < -90.0,
                         "CustomMix Loop respects Solo, Mute, Gain, and Hard-Left Pan (L loud, R silent)");
            require_cond(l_ducked_db < l_active_db - 30.0,
                         "CustomMix Loop evaluates Duck regions at exact timeline timestamps ([2.0..3.0s] -> [1.0..1.5s] in loop)");

            // 2. Save Loop to WAV 24-bit and reload -> exact match
            const auto loop_wav = exp_tmp / "loop_mix.wav";
            stem::save_audio_file(loop_wav, loop_mix, stem::ExportFormat::Wav24);
            const auto reloaded_wav = stem::load_audio_file(loop_wav, sr);
            require_cond(reloaded_wav.num_frames() == loop_mix.num_frames(),
                         "WAV 24-bit loop export round-trips exact sample count");

            // 3. Save Whole Song & Loop to MP3 320 kbps & MP3 192 kbps and verify real audio decode via miniaudio!
            require_cond(stem::mp3_encoder_available(), "Native MP3 encoder (libmp3lame / CLI) available on Linux/SteamOS");

            // Stereo L=440Hz, R=660Hz test buffer for MP3 stereo separation & duration verification
            stem::StereoBuffer mp3_ref;
            mp3_ref.sample_rate = sr;
            mp3_ref.left.resize(sr * 2);
            mp3_ref.right.resize(sr * 2);
            for (size_t i = 0; i < mp3_ref.left.size(); ++i) {
                mp3_ref.left[i]  = 0.40f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / sr);
                mp3_ref.right[i] = 0.05f * std::sin(2.0f * 3.14159265f * 660.0f * static_cast<float>(i) / sr);
            }
            for (auto mfmt : {stem::ExportFormat::Mp3_320, stem::ExportFormat::Mp3_192}) {
                const auto mp3_p = exp_tmp / (mfmt == stem::ExportFormat::Mp3_320 ? "out_320.mp3" : "out_192.mp3");
                stem::save_audio_file(mp3_p, mp3_ref, mfmt);
                require_cond(std::filesystem::is_regular_file(mp3_p) && std::filesystem::file_size(mp3_p) > 8000,
                             "MP3 file written with non-trivial valid size");
                const auto dec = stem::load_audio_file(mp3_p, sr);
                require_cond(std::abs(dec.duration_sec() - 2.0) < 0.09,
                             "Decoded MP3 preserves expected duration");
                const double dl = rms_range(dec.left,  static_cast<size_t>(0.2 * sr), static_cast<size_t>(1.8 * sr));
                const double dr = rms_range(dec.right, static_cast<size_t>(0.2 * sr), static_cast<size_t>(1.8 * sr));
                require_cond(dl > -14.0 && dl > dr + 12.0,
                             "Decoded MP3 preserves stereo L/R balance cleanly");
            }

            // 4. Save Loop Mixdown to MP3 320 kbps
            const auto loop_mp3 = exp_tmp / "loop_mix.mp3";
            stem::save_audio_file(loop_mp3, loop_mix, stem::ExportFormat::Mp3_320);
            const auto dec_loop = stem::load_audio_file(loop_mp3, sr);
            require_cond(std::abs(dec_loop.duration_sec() - 1.5) < 0.09,
                         "Loop MP3 export preserves 1.50s loop duration");

            std::cout << "  [EXPORT]  MP3 (320/192 kbps) + WAV + Loop [1.0..2.5s] + Solo/Mute/Pan/Duck verified!\n";
            std::filesystem::remove_all(exp_tmp);
        }

        // =====================================================================
        // Synthesized Chords Audio Track (Sine / Triangle) & Mixer/Solo Respect
        // =====================================================================
        {
            const stem::BeatGrid cbg = stem::make_regular_beat_grid(120.0, 4, 4, 0.0, 8.0);
            stem::HarmonicAnalysis cha;
            cha.analyzed       = true;
            cha.key.tonic_pc   = 0;
            cha.key.mode       = stem::ScaleMode::Ionian;
            cha.key.confidence = 0.95f;
            cha.chords = {
                {0.0, 2.0, 0, "",  0, 0.95f, false}, // C
                {2.0, 4.0, 9, "m", 9, 0.95f, false}, // Am
                {4.0, 6.0, 5, "",  5, 0.95f, false}, // F
                {6.0, 8.0, 7, "",  7, 0.95f, false}, // G
            };

            stem::StereoBuffer ch_st;
            for (auto wf : {stem::ChordSynthWave::SineTriangle, stem::ChordSynthWave::Sine, stem::ChordSynthWave::Triangle}) {
                stem::ChordSynthOptions copts;
                copts.waveform      = wf;
                copts.beat_pulse    = true;
                copts.target_rms_db = -16.0f;
                const auto buf = stem::synthesize_chords_track(cha, cbg, 8.0, 44100, copts);
                require_cond(buf.num_frames() == static_cast<size_t>(44100 * 8), "Chords synth matches exact duration");
                const float db = stem::compute_stereo_rms_db(buf);
                require_cond(db > -20.0f && db < -12.0f, "Chords synth normalized cleanly near -16 dBFS");
                if (wf == stem::ChordSynthWave::SineTriangle) ch_st = buf;
            }

            // Round-trip chord recognition on synthesized sine/triangle waveform -> must recover C Major & C-Am-F-G!
            std::array<stem::StereoBuffer, stem::kNumStems> empty_stems{};
            const auto rec = stem::analyze_harmony_from_stems(empty_stems, ch_st, cbg);
            require_cond(rec.analyzed && rec.key.tonic_pc == 0 && rec.key.mode == stem::ScaleMode::Ionian,
                         "Synthesized Chords waveform round-trips cleanly back to C Major");
            require_cond(rec.chords.size() >= 4, "Synthesized Chords waveform yields >=4 clear chord regions");

            // Verify default ChordTrackMixerState is MUTED, and Solo/Unmute works in render_studio_mixdown!
            stem::ChordTrackMixerState cmx;
            require_cond(cmx.mute && !cmx.solo, "Chords audio track is muted by default");
            std::array<std::vector<stem::DuckRegion>, stem::kNumStems> no_ducks{};
            std::array<stem::StemMixerState, stem::kNumStems> stem_mx{};
            stem::MasterPlaybackState mst;
            mst.master_gain = 1.0f;
            const auto muted_mix = stem::render_studio_mixdown(
                empty_stems, no_ducks, stem_mx, mst, stem::ExportPreset::CustomMix, 0.0, -1.0, true, &ch_st, &cmx);
            require_cond(stem::compute_stereo_rms_db(muted_mix) < -100.0f, "Muted Chords track stays completely silent in mixdown");

            cmx.mute = false;
            cmx.solo = true;
            const auto solo_mix = stem::render_studio_mixdown(
                empty_stems, no_ducks, stem_mx, mst, stem::ExportPreset::CustomMix, 0.0, -1.0, true, &ch_st, &cmx);
            require_cond(stem::compute_stereo_rms_db(solo_mix) > -24.0f, "Unmuted/Soloed Chords track sounds clearly in mixdown");

            std::cout << "  [CHORDS]  Sine/Triangle Chords audio track synth + C-Am-F-G round-trip + default-muted mixer PASSED!\n";
        }

        // =====================================================================
        // Meta FAIR Stem Fission (Quantized Q8_0 Vulkan Engine: Small, Large, De-Reverb)
        // =====================================================================
        {
            require_cond(std::string(stem::separator_kind_slug(stem::SeparatorKind::StemFissionSmall)) == "fission_small",
                         "StemFissionSmall slug matches");
            require_cond(std::string(stem::separator_kind_slug(stem::SeparatorKind::StemFissionLarge)) == "fission_large",
                         "StemFissionLarge slug matches");
            require_cond(std::string(stem::separator_kind_slug(stem::SeparatorKind::StemFissionHybrid)) == "fission_hybrid",
                         "StemFissionHybrid slug matches");

            // Build a 2.5s musical harmonic + percussive test clip at 44.1 kHz
            stem::StereoBuffer sf_mix;
            sf_mix.sample_rate = 44100;
            const size_t n_sf  = static_cast<size_t>(44100 * 2.5);
            sf_mix.left.resize(n_sf, 0.0f);
            sf_mix.right.resize(n_sf, 0.0f);
            for (size_t i = 0; i < n_sf; ++i) {
                const double t   = static_cast<double>(i) / 44100.0;
                const double vox = 0.25 * std::sin(2.0 * M_PI * 440.0 * t) + 0.12 * std::sin(2.0 * M_PI * 880.0 * t);
                const double bas = 0.22 * std::sin(2.0 * M_PI * 110.0 * t);
                const double bph = std::fmod(t, 0.5);
                const double drm = (bph < 0.06) ? 0.30 * std::exp(-bph * 60.0) * std::sin(2.0 * M_PI * 75.0 * bph) : 0.0;
                const float  val = static_cast<float>(vox + bas + drm);
                sf_mix.left[i]   = val;
                sf_mix.right[i]  = val * 0.95f;
            }

            const auto prod_models = golden_dir.parent_path().parent_path() / "models";
            const auto sf_small_p  = prod_models / "stem-fission-v1-small-q8_0.gguf";
            const auto sf_large_p  = prod_models / "stem-fission-v1-large-q8_0.gguf";
            const auto sf_derev_p  = prod_models / "stem-fission-dereverb-v1-large-q8_0.gguf";

            if (std::filesystem::is_regular_file(sf_small_p)) {
                const auto t0 = std::chrono::steady_clock::now();
                stem::StemFissionSeparator sf_s(vk_engine, sf_small_p);
                require_cond(sf_s.variant() == "v1-small" && !sf_s.is_large() && !sf_s.is_dereverb(),
                             "v1-Small metadata parsed cleanly");
                stem::JobControl ctl;
                ctl.separation_overlap = 0.25f;
                const auto out = sf_s.separate(sf_mix, ctl);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                for (stem::StemKind sk : {stem::StemKind::Drums, stem::StemKind::Bass, stem::StemKind::Vocals, stem::StemKind::Keys}) {
                    const auto& b = out[static_cast<size_t>(sk)];
                    require_cond(b.num_frames() == n_sf, "v1-Small preserves exact frame length");
                    for (size_t i = 0; i < n_sf; i += 64) {
                        require_cond(std::isfinite(b.left[i]) && std::isfinite(b.right[i]), "v1-Small outputs finite");
                    }
                }
                const float v_db = stem::compute_rms_db(out[static_cast<size_t>(stem::StemKind::Vocals)]);
                const float b_db = stem::compute_rms_db(out[static_cast<size_t>(stem::StemKind::Bass)]);
                const float d_db = stem::compute_rms_db(out[static_cast<size_t>(stem::StemKind::Drums)]);
                require_cond(std::max({v_db, b_db, d_db}) > -40.0f, "v1-Small produces active separated stems");
                std::cout << "  [FISSION] v1-Small Q8_0 (2.5s): " << std::fixed << std::setprecision(2) << dt
                          << "s | V=" << v_db << "dB B=" << b_db << "dB D=" << d_db << "dB\n";
            }

            if (std::filesystem::is_regular_file(sf_large_p)) {
                const auto t0 = std::chrono::steady_clock::now();
                stem::StemFissionSeparator sf_l(vk_engine, sf_large_p);
                require_cond(sf_l.variant() == "v1-large" && sf_l.is_large() && sf_l.num_submodels() == 3,
                             "v1-Large metadata parsed cleanly (3 specialist submodels)");
                // Test fast single-stem extraction (Vocals only -> skips Drums & Bass submodels = 3x faster!)
                stem::JobControl ctl;
                ctl.separation_overlap = 0.25f; // 1-pass medium
                ctl.stem_decode_mask   = static_cast<uint16_t>(1u << static_cast<int>(stem::StemKind::Vocals));
                const auto out_v = sf_l.separate(sf_mix, ctl);
                const double dt  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const auto& vb   = out_v[static_cast<size_t>(stem::StemKind::Vocals)];
                require_cond(vb.num_frames() == n_sf, "v1-Large single-stem preserves exact frame length");
                for (size_t i = 0; i < n_sf; i += 64) {
                    require_cond(std::isfinite(vb.left[i]) && std::isfinite(vb.right[i]), "v1-Large outputs finite");
                }
                std::cout << "  [FISSION] v1-Large Q8_0 single-stem Vocals (2.5s, 1-pass): " << std::fixed << std::setprecision(2)
                          << dt << "s | V=" << stem::compute_rms_db(vb) << "dB\n";
            }

            if (std::filesystem::is_regular_file(sf_derev_p)) {
                const auto t0 = std::chrono::steady_clock::now();
                stem::StemFissionSeparator sf_d(vk_engine, sf_derev_p);
                require_cond(sf_d.variant() == "dereverb-v1-large" && sf_d.is_dereverb(),
                             "dereverb-v1-Large metadata parsed cleanly");
                stem::JobControl ctl;
                ctl.separation_overlap = 0.25f;
                const auto [dry, rev] = sf_d.dereverb_vocals(sf_mix, ctl);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                require_cond(dry.num_frames() == n_sf && rev.num_frames() == n_sf,
                             "dereverb-v1-Large preserves exact frame length");
                double max_res_err = 0.0;
                for (size_t i = 0; i < n_sf; ++i) {
                    require_cond(std::isfinite(dry.left[i]) && std::isfinite(rev.left[i]), "dereverb outputs finite");
                    max_res_err = std::max(max_res_err, std::abs(static_cast<double>(sf_mix.left[i] - (dry.left[i] + rev.left[i]))));
                }
                require_cond(max_res_err < 1e-4, "dereverb-v1-Large lossless residual (input == dry + reverb)");
                std::cout << "  [FISSION] dereverb-v1-Large Q8_0 (2.5s): " << std::fixed << std::setprecision(2) << dt
                          << "s | Dry=" << stem::compute_rms_db(dry) << "dB Rev=" << stem::compute_rms_db(rev)
                          << "dB max_res_err=" << std::scientific << max_res_err << std::fixed << "\n";
            }
        }

        // =====================================================================
        // Native C++ GGUF v3 Writer/Quantizer + Zero-NumPy Python Unpacker + Model Catalog Manager
        // =====================================================================
        {
            const auto conv_tmp = std::filesystem::temp_directory_path() / "stem_cpp_gguf_converter_test";
            std::error_code ec;
            std::filesystem::remove_all(conv_tmp, ec);
            std::filesystem::create_directories(conv_tmp, ec);

            // (a) GgufFileWriter multi-threaded F32 / F16 / Q8_0 / Q4_0 round-trip parity via GgufWeightStore
            {
                std::vector<float> ref_mat(64 * 96);
                for (size_t i = 0; i < ref_mat.size(); ++i) {
                    ref_mat[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.13) * 1.4 +
                                                    std::cos(static_cast<double>(i) * 0.037) * 0.6);
                }
                std::vector<float> ref_vec(48);
                for (size_t i = 0; i < ref_vec.size(); ++i) ref_vec[i] = static_cast<float>(i) * 0.05f - 1.2f;

                const auto gguf_p = conv_tmp / "quant_roundtrip.gguf";
                stem::GgufFileWriter w("stem.test_arch");
                w.add_string("general.name", "quant-roundtrip");
                w.add_uint32("test.u32", 42u);
                w.add_float32("test.f32", 0.25f);
                w.add_string_array("test.arr", {"drums", "bass", "vocals"});
                w.add_tensor_f32("t.vec_f32", {48}, ref_vec.data(), GGML_TYPE_F32);
                w.add_tensor_f32("t.mat_f16", {64, 96}, ref_mat.data(), GGML_TYPE_F16);
                w.add_tensor_f32("t.mat_q8", {64, 96}, ref_mat.data(), GGML_TYPE_Q8_0);
                w.add_tensor_f32("t.mat_q4", {64, 96}, ref_mat.data(), GGML_TYPE_Q4_0);
                w.write_file(gguf_p);

                require_cond(stem::inspect_gguf_quant_label(gguf_p) == "q4_0",
                             "inspect_gguf_quant_label detects dominant Q4_0 header without loading payload");
                const std::string sha = stem::sha256_file_hex(gguf_p);
                require_cond(sha.size() == 64, "Pure C++ SHA-256 outputs 64-char lowercase hex digest");

                stem::GgufWeightStore ws;
                ws.load(gguf_p, nullptr);
                require_cond(ws.get_str("general.architecture") == "stem.test_arch", "GGUF architecture string preserved");
                require_cond(ws.get_u32("test.u32") == 42u, "GGUF uint32 preserved");
                require_cond(std::abs(ws.get_f32("test.f32") - 0.25f) < 1e-6f, "GGUF float32 preserved");
                require_cond(ws.tensor("t.mat_q8")->ne[0] == 96 && ws.tensor("t.mat_q8")->ne[1] == 64,
                             "GGUF stores dims reversed relative to row-major [64, 96]");
                require_cond(ws.tensor("t.mat_f16")->type == GGML_TYPE_F16, "F16 tensor type matches");
                require_cond(ws.tensor("t.mat_q8")->type == GGML_TYPE_Q8_0, "Q8_0 tensor type matches");
                require_cond(ws.tensor("t.mat_q4")->type == GGML_TYPE_Q4_0, "Q4_0 tensor type matches");

                const auto s_f32 = compare_vectors(ws.read_tensor_f32("t.vec_f32"), ref_vec);
                const auto s_f16 = compare_vectors(ws.read_tensor_f32("t.mat_f16"), ref_mat);
                const auto s_q8  = compare_vectors(ws.read_tensor_f32("t.mat_q8"), ref_mat);
                const auto s_q4  = compare_vectors(ws.read_tensor_f32("t.mat_q4"), ref_mat);
                require_cond(s_f32.max_abs_err == 0.0, "F32 round-trip must be bit-exact");
                require_cond(s_f16.cosine_sim > 0.999999 && s_f16.max_abs_err < 2e-3, "F16 round-trip parity");
                require_cond(s_q8.cosine_sim > 0.9999 && s_q8.max_abs_err < 2e-2, "Q8_0 round-trip parity");
                require_cond(s_q4.cosine_sim > 0.994 && s_q4.max_abs_err < 0.30, "Q4_0 round-trip parity");
                std::cout << "  [GGUF-C++] Round-trip cos: F16=" << std::fixed << std::setprecision(6) << s_f16.cosine_sim
                          << " Q8_0=" << s_q8.cosine_sim << " Q4_0=" << s_q4.cosine_sim << "\n";
            }

            // (b) Default embedded models_catalog.json verifies BeatThis! + HTDemucs are the ONLY required models
            {
                const auto cat = stem::parse_model_catalog_json(stem::default_models_catalog_json());
                require_cond(cat.size() == 7, "Default catalog defines all 7 models");
                int req_cnt = 0;
                for (const auto& e : cat) {
                    if (e.required) {
                        ++req_cnt;
                        require_cond(e.id == "beat_this" || e.id == "htdemucs",
                                     "Only BeatThis! and HTDemucs 6-Stem are required on first run");
                    }
                }
                require_cond(req_cnt == 2, "Exactly 2 models are required on first run");
            }

            // (c) End-to-End Zero-NumPy Python Unpack + Native C++ Converters + Local Catalog Install/Re-Quant/Delete
            const auto py = stem::detect_python_for_models();
            require_cond(py.ready(), "Stock Python 3.8+ (stdlib only) detected for model helper tests");

            const auto ckpt_dir = conv_tmp / "synthetic_ckpts";
            std::filesystem::create_directories(ckpt_dir, ec);
            const auto gen_py = conv_tmp / "make_synth_ckpts.py";
            {
                std::ofstream ofs(gen_py);
                ofs << R"PY(
import collections, fractions, io, math, pickle, struct, sys, types, zipfile
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

# Fake torch module hierarchy solely to emit genuine PyTorch ZIP/pickle reducers with zero PyTorch/NumPy!
torch_mod = types.ModuleType("torch")
torch_utils = types.ModuleType("torch._utils")
class FloatStorage: pass
FloatStorage.__module__ = "torch"
class HalfStorage: pass
HalfStorage.__module__ = "torch"
def _rebuild_tensor_v2(st, off, shape, stride, rg, hooks):
    return (st, off, shape, stride)
_rebuild_tensor_v2.__module__ = "torch._utils"
torch_mod.FloatStorage = FloatStorage
torch_mod.HalfStorage = HalfStorage
torch_utils._rebuild_tensor_v2 = _rebuild_tensor_v2
sys.modules["torch"] = torch_mod
sys.modules["torch._utils"] = torch_utils

class _St:
    def __init__(self, key, vals, half=False):
        self.key = key
        self.vals = vals
        self.half = half

class _FakeTensor:
    def __init__(self, st, shape, stride=None, offset=0):
        self.st = st
        self.shape = tuple(shape)
        if stride is None:
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= max(1, d)
            stride = tuple(reversed(s))
        self.stride = tuple(stride)
        self.offset = offset
    def __reduce_ex__(self, proto):
        return (_rebuild_tensor_v2, (self.st, self.offset, self.shape, self.stride, False, collections.OrderedDict()))

def write_pt_zip(path, obj, storages):
    buf = io.BytesIO()
    class _P(pickle.Pickler):
        def persistent_id(self, o):
            if isinstance(o, _St):
                cls = HalfStorage if o.half else FloatStorage
                return ("storage", cls, o.key, "cpu", len(o.vals))
            return None
    _P(buf, protocol=2).dump(obj)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        for st in storages:
            fmt = "<" + ("e" if st.half else "f") * len(st.vals)
            zf.writestr(f"archive/data/{st.key}", struct.pack(fmt, *st.vals))

def mk_tensor(storages, shape, seed=0.1, half=False):
    n = 1
    for d in shape:
        n *= d
    vals = [math.sin((i + 1) * 0.17 + seed) * 0.5 for i in range(n)]
    st = _St(str(len(storages)), vals, half=half)
    storages.append(st)
    return _FakeTensor(st, shape)

# 1. BeatThis! synthetic checkpoint (includes `model.` prefix + HalfStorage)
st = []
bt_obj = {
    "hyper_parameters": {"transformer_dim": 64, "n_heads": 4},
    "model": {
        "model.encoder.weight": mk_tensor(st, [32, 64], 0.3, half=True),
        "model.encoder.norm.weight": mk_tensor(st, [32], 0.5),
    },
}
write_pt_zip(out_dir / "beat_this.ckpt", bt_obj, st)

# 2. HTDemucs synthetic checkpoint (includes Fraction(39, 5), freq_emb, cross_attn, conv_tr)
st = []
d_model = 16
ht_obj = {
    "kwargs": {
        "samplerate": 44100, "nfft": 256, "segment": fractions.Fraction(39, 5),
        "depth": 2, "channels": 8, "t_layers": 1, "t_heads": 4,
        "t_max_period": 10000.0, "sources": ["drums", "bass", "other", "vocals", "guitar", "piano"],
        "freq_emb": 0.2, "emb_scale": 10.0,
    },
    "state": {
        "freq_emb.embedding.weight": mk_tensor(st, [8, d_model], 0.2),
        "crosstransformer.layers.0.cross_attn.in_proj_weight": mk_tensor(st, [3 * d_model, d_model], 0.4),
        "crosstransformer.layers.0.cross_attn.in_proj_bias": mk_tensor(st, [3 * d_model], 0.6),
        "decoder.0.conv_tr.weight": mk_tensor(st, [8, 4, 8, 1], 0.8),
        "crosstransformer.layers.0.linear1.weight": mk_tensor(st, [32, d_model], 1.1),
    },
}
write_pt_zip(out_dir / "htdemucs.th", ht_obj, st)

# 3. DeFormer synthetic checkpoint
st = []
df_obj = {
    "config": {"sample_rate": 44100, "segment_samples": 16384, "nfft": 1024, "hop_size": 256,
               "dims": [4, 32, 64], "slot_width": 64},
    "model_weights": {
        "module.demix.0.proj.weight": mk_tensor(st, [64, 64], 0.9),
        "module.demix.0.norm.weight": mk_tensor(st, [64], 1.2),
    },
}
write_pt_zip(out_dir / "deformer.pt", df_obj, st)

# 4. Stem Fission synthetic mini encoder + mini separator (tests Q8_0 + Q4_0!)
st_enc = []
D = 64
enc_sd = {
    "patch_embedding.weight": mk_tensor(st_enc, [D, 1, 4, 16], 0.1),
    "patch_embedding.bias": mk_tensor(st_enc, [D], 0.2),
    "patch_norm.weight": mk_tensor(st_enc, [D], 0.3),
    "patch_norm.bias": mk_tensor(st_enc, [D], 0.4),
    "blocks.0.attention_norm.weight": mk_tensor(st_enc, [D], 0.5),
    "blocks.0.attention_norm.bias": mk_tensor(st_enc, [D], 0.6),
    "blocks.0.qkv.weight": mk_tensor(st_enc, [3 * D, D], 0.7),
    "blocks.0.qkv.bias": mk_tensor(st_enc, [3 * D], 0.8),
    "blocks.0.attention_out.weight": mk_tensor(st_enc, [D, D], 0.9),
    "blocks.0.attention_out.bias": mk_tensor(st_enc, [D], 1.0),
    "blocks.0.feed_forward_norm.weight": mk_tensor(st_enc, [D], 1.1),
    "blocks.0.feed_forward_norm.bias": mk_tensor(st_enc, [D], 1.2),
    "blocks.0.feed_forward_in.weight": mk_tensor(st_enc, [2 * D, D], 1.3),
    "blocks.0.feed_forward_in.bias": mk_tensor(st_enc, [2 * D], 1.4),
    "blocks.0.feed_forward_out.weight": mk_tensor(st_enc, [D, 2 * D], 1.5),
    "blocks.0.feed_forward_out.bias": mk_tensor(st_enc, [D], 1.6),
    "norm.weight": mk_tensor(st_enc, [D], 1.7),
    "norm.bias": mk_tensor(st_enc, [D], 1.8),
}
write_pt_zip(out_dir / "fission_enc.pt", {"model": enc_sd}, st_enc)

st_sep = []
SD = 64
sep_sd = {}
def add_sa(p, q_len, k_len):
    sep_sd[f"{p}.queries"] = mk_tensor(st_sep, [2, q_len, 16], 0.2)
    sep_sd[f"{p}.bias"] = mk_tensor(st_sep, [2, q_len, k_len], 0.3)
    sep_sd[f"{p}.norm.weight"] = mk_tensor(st_sep, [32], 0.4)
    sep_sd[f"{p}.key_value.weight"] = mk_tensor(st_sep, [64, 32], 0.5)
    sep_sd[f"{p}.out.weight"] = mk_tensor(st_sep, [32, 32], 0.6)
    sep_sd[f"{p}.feed_forward_norm.weight"] = mk_tensor(st_sep, [32], 0.7)
    sep_sd[f"{p}.feed_forward_in.weight"] = mk_tensor(st_sep, [64, 32], 0.8)
    sep_sd[f"{p}.feed_forward_in.bias"] = mk_tensor(st_sep, [64], 0.9)
    sep_sd[f"{p}.feed_forward_out.weight"] = mk_tensor(st_sep, [32, 64], 1.0)
    sep_sd[f"{p}.feed_forward_out.bias"] = mk_tensor(st_sep, [32], 1.1)

sep_sd["encoder.conv_in.weight"] = mk_tensor(st_sep, [32, 4, 3, 3], 0.1)
sep_sd["encoder.conv_in.bias"] = mk_tensor(st_sep, [32], 0.1)
sep_sd["encoder.norm_in.weight"] = mk_tensor(st_sep, [32], 0.1)
add_sa("encoder.attention", 8, 16)
sep_sd["encoder.conv_out.weight"] = mk_tensor(st_sep, [SD, 32, 3, 3], 0.1)
sep_sd["encoder.conv_out.bias"] = mk_tensor(st_sep, [SD], 0.1)
sep_sd["encoder.norm_out.weight"] = mk_tensor(st_sep, [SD], 0.1)
sep_sd["decoder.conv_in.weight"] = mk_tensor(st_sep, [32, SD, 3, 3], 0.1)
sep_sd["decoder.conv_in.bias"] = mk_tensor(st_sep, [32], 0.1)
add_sa("decoder.attention", 16, 8)
sep_sd["decoder.conv_out.weight"] = mk_tensor(st_sep, [16, 32, 3, 3], 0.1)
sep_sd["decoder.conv_out.bias"] = mk_tensor(st_sep, [16], 0.1)

for a in range(3):
    sep_sd[f"adapters.{a}.layer_weight"] = mk_tensor(st_sep, [2], 0.1)
    sep_sd[f"adapters.{a}.layer_bias"] = mk_tensor(st_sep, [D], 0.1)
    sep_sd[f"adapters.{a}.proj_in.weight"] = mk_tensor(st_sep, [SD, D], 0.2)
    sep_sd[f"adapters.{a}.proj_in.bias"] = mk_tensor(st_sep, [SD], 0.2)
    sep_sd[f"adapters.{a}.proj_out.weight"] = mk_tensor(st_sep, [SD, SD], 0.3)
    sep_sd[f"adapters.{a}.proj_out.bias"] = mk_tensor(st_sep, [SD], 0.3)
    sep_sd[f"adapters.{a}.conv.weight"] = mk_tensor(st_sep, [SD, 1, 3], 0.4)
    sep_sd[f"adapters.{a}.conv.bias"] = mk_tensor(st_sep, [SD], 0.4)

for l in range(2):
    for ax in ("time", "band"):
        p = f"layers.{l}.{ax}"
        sep_sd[f"{p}.attention.norm.weight"] = mk_tensor(st_sep, [SD], 0.1)
        sep_sd[f"{p}.attention.qkv.weight"] = mk_tensor(st_sep, [3 * SD, SD], 0.2)
        sep_sd[f"{p}.attention.gate.weight"] = mk_tensor(st_sep, [4, SD], 0.3)
        sep_sd[f"{p}.attention.gate.bias"] = mk_tensor(st_sep, [4], 0.3)
        sep_sd[f"{p}.attention.out.weight"] = mk_tensor(st_sep, [SD, SD], 0.4)
        sep_sd[f"{p}.attention.value_gain"] = mk_tensor(st_sep, [4], 0.5)
        if ax == "time":
            sep_sd[f"{p}.conv.norm_in.weight"] = mk_tensor(st_sep, [SD], 0.1)
            sep_sd[f"{p}.conv.proj_in.weight"] = mk_tensor(st_sep, [2 * SD, SD], 0.2)
            sep_sd[f"{p}.conv.proj_in.bias"] = mk_tensor(st_sep, [2 * SD], 0.2)
            sep_sd[f"{p}.conv.conv.weight"] = mk_tensor(st_sep, [SD, 1, 5], 0.3)
            sep_sd[f"{p}.conv.conv.bias"] = mk_tensor(st_sep, [SD], 0.3)
            sep_sd[f"{p}.conv.norm_out.weight"] = mk_tensor(st_sep, [SD], 0.4)
            sep_sd[f"{p}.conv.proj_out.weight"] = mk_tensor(st_sep, [SD, SD], 0.5)
            sep_sd[f"{p}.conv.proj_out.bias"] = mk_tensor(st_sep, [SD], 0.5)
        sep_sd[f"{p}.feed_forward.0.weight"] = mk_tensor(st_sep, [SD], 0.1)
        sep_sd[f"{p}.feed_forward.1.weight"] = mk_tensor(st_sep, [2 * SD, SD], 0.2)
        sep_sd[f"{p}.feed_forward.1.bias"] = mk_tensor(st_sep, [2 * SD], 0.2)
        sep_sd[f"{p}.feed_forward.3.weight"] = mk_tensor(st_sep, [SD, 2 * SD], 0.3)
        sep_sd[f"{p}.feed_forward.3.bias"] = mk_tensor(st_sep, [SD], 0.3)
        sep_sd[f"{p}.norm.weight"] = mk_tensor(st_sep, [SD], 0.4)

sep_sd["downsample.0.conv.weight"] = mk_tensor(st_sep, [SD, 1, 5], 0.1)
sep_sd["downsample.0.conv.bias"] = mk_tensor(st_sep, [SD], 0.1)
sep_sd["downsample.0.proj.weight"] = mk_tensor(st_sep, [SD, SD], 0.2)
sep_sd["downsample.0.proj.bias"] = mk_tensor(st_sep, [SD], 0.2)
sep_sd["downsample.0.norm.weight"] = mk_tensor(st_sep, [SD], 0.3)
sep_sd["upsample.0.proj.weight"] = mk_tensor(st_sep, [SD, SD], 0.4)
sep_sd["upsample.0.proj.bias"] = mk_tensor(st_sep, [SD], 0.4)
write_pt_zip(out_dir / "fission_sep.pt", {"model": sep_sd}, st_sep)
)PY";
            }

            const std::string gen_cmd = "\"" + py.executable_path.string() + "\" \"" + gen_py.string() + "\" \"" + ckpt_dir.string() + "\"";
            require_cond(std::system(gen_cmd.c_str()) == 0, "Generated synthetic PyTorch ZIP checkpoints via pure stdlib Python");

            // Test DeFormer direct unpack + C++ conversion
            {
                const auto df_unpack = conv_tmp / "df_unpacked";
                const auto df_gguf   = conv_tmp / "deformer-s-f16.gguf";
                stem::unpack_pytorch_checkpoint_with_python(py, ckpt_dir / "deformer.pt", df_unpack);
                stem::convert_deformer_unpacked(df_unpack, df_gguf, GGML_TYPE_F16);
                stem::GgufWeightStore ws;
                ws.load(df_gguf, nullptr);
                require_cond(ws.get_str("general.architecture") == "stem.deformer", "DeFormer GGUF architecture matches");
                require_cond(ws.has_tensor("dsp.ola_hann_window") && ws.has_tensor("rope.demix_time_cos") &&
                                 ws.has_tensor("demix.0.proj.weight"),
                             "DeFormer converter stripped module. prefix & generated DSP/FIS-RoPE tensors");
                require_cond(ws.tensor("demix.0.proj.weight")->type == GGML_TYPE_F16 &&
                                 ws.tensor("demix.0.norm.weight")->type == GGML_TYPE_F32,
                             "DeFormer keeps norms in F32 and weights in F16");
            }

            // Build local file:// models_catalog.json and verify complete Install -> Switch Quant -> Delete lifecycle!
            auto to_file_url = [](const std::filesystem::path& p) {
                std::string s = p.generic_string();
                if (!s.empty() && s[0] != '/') s = "/" + s;
                return "file://" + s;
            };
            const auto cat_path = conv_tmp / "test_catalog.json";
            {
                nlohmann::json cj = {
                    {"schema_version", 1},
                    {"models", {
                        {
                            {"id", "beat_this"}, {"manifest_role", "beat_tracker"}, {"name", "BeatThis! Test"},
                            {"license", "MIT"}, {"converter", "beat_this"}, {"required", true},
                            {"default_quant", "f16"}, {"supported_quants", {"f16"}},
                            {"gguf_template", "beat-this-final0-{quant}.gguf"},
                            {"files", {{{"role", "checkpoint"}, {"filename", "beat_this.ckpt"}, {"url", to_file_url(ckpt_dir / "beat_this.ckpt")}}}}
                        },
                        {
                            {"id", "htdemucs"}, {"manifest_role", "fast_separator"}, {"name", "HTDemucs Test"},
                            {"license", "MIT"}, {"converter", "htdemucs"}, {"required", true},
                            {"default_quant", "f16"}, {"supported_quants", {"f16"}},
                            {"gguf_template", "htdemucs-6s-{quant}.gguf"},
                            {"files", {{{"role", "checkpoint"}, {"filename", "htdemucs.th"}, {"url", to_file_url(ckpt_dir / "htdemucs.th")}}}}
                        },
                        {
                            {"id", "fission_small"}, {"manifest_role", "fission_small"}, {"name", "Stem Fission Mini"},
                            {"license", "MIT"}, {"converter", "stem_fission"}, {"required", false},
                            {"default_quant", "q8_0"}, {"supported_quants", {"q8_0", "q4_0"}},
                            {"gguf_template", "stem-fission-v1-small-{quant}.gguf"},
                            {"files", {
                                {{"role", "encoder"}, {"filename", "fission_enc.pt"}, {"url", to_file_url(ckpt_dir / "fission_enc.pt")}},
                                {{"role", "separator"}, {"stems", "drums,bass,other,vocals"}, {"filename", "fission_sep.pt"}, {"url", to_file_url(ckpt_dir / "fission_sep.pt")}}
                            }},
                            {"fission", {
                                {"variant", "v1-small"}, {"residual", ""}, {"extend_edges", 1},
                                {"enc", {{"dim", 64}, {"depth", 1}, {"heads", 4}, {"loudest_channel", 0}}},
                                {"sep", {{"stems", 4}, {"dim", 64}, {"heads", 4}, {"bands", 8}, {"spectral_dim", 32},
                                         {"spectral_heads", 2}, {"feature_layers", 2}, {"refinement_passes", 0},
                                         {"strides", "1,2"}, {"conv_kernel", 5}, {"value_gain", 1}, {"band_bias", 0}}}
                            }}
                        }
                    }}
                };
                std::ofstream ofs(cat_path);
                ofs << cj.dump(2);
            }

            const auto test_models_dir = conv_tmp / "installed_models";
            auto st0 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            require_cond(!st0.models_ready && st0.required_installed_count == 0 && st0.required_total_count == 2,
                         "Empty models dir reports 0/2 required models installed");

            // Install required models (empty requests -> installs ONLY BeatThis! + HTDemucs)
            stem::install_catalog_models(st0, {}, nullptr, nullptr, true);
            auto st1 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            require_cond(st1.models_ready && st1.required_installed_count == 2 && st1.optional_installed_count == 0,
                         "Installing required models marks models_ready without installing optional models");

            // Verify converted BeatThis! & HTDemucs GGUFs load cleanly with exact metadata & derived tensors
            {
                stem::GgufWeightStore wbt;
                wbt.load(test_models_dir / "beat-this-final0-f16.gguf", nullptr);
                require_cond(wbt.get_str("general.architecture") == "stem.beat_this" &&
                                 wbt.has_tensor("dsp.slaney_mel_fb") && wbt.has_tensor("rope.time_cos") &&
                                 wbt.has_tensor("encoder.weight") && wbt.tensor("encoder.weight")->type == GGML_TYPE_F16,
                             "BeatThis! native C++ GGUF conversion matches schema");

                stem::GgufWeightStore wht;
                wht.load(test_models_dir / "htdemucs-6s-f16.gguf", nullptr);
                require_cond(wht.get_u32("htdemucs.segment_samples") == 343980u,
                             "HTDemucs Fraction(39, 5) * 44100 converts accurately to 343980");
                require_cond(wht.has_tensor("pos_emb_2d") && wht.has_tensor("pos_emb_1d") &&
                                 wht.has_tensor("freq_emb.scaled") &&
                                 wht.has_tensor("crosstransformer.layers.0.cross_attn.q_weight") &&
                                 wht.has_tensor("crosstransformer.layers.0.cross_attn.kv_weight") &&
                                 wht.has_tensor("decoder.0.conv_tr.weight.patch_mat"),
                             "HTDemucs native C++ converter creates all split/transposed tensors");
            }

            // Install optional Stem Fission as Q8_0, then switch to Q4_0, then delete!
            stem::install_catalog_models(st1, {{"fission_small", "q8_0"}}, nullptr, nullptr, true);
            auto st2 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            const auto* fs_q8 = st2.find_model("fission_small");
            require_cond(fs_q8 && fs_q8->installed && fs_q8->installed_quant == "q8_0",
                         "Stem Fission installed and detected as Q8_0");

            stem::install_catalog_models(st2, {{"fission_small", "q4_0"}}, nullptr, nullptr, true);
            auto st3 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            const auto* fs_q4 = st3.find_model("fission_small");
            require_cond(fs_q4 && fs_q4->installed && fs_q4->installed_quant == "q4_0",
                         "Re-quantizing Stem Fission to Q4_0 succeeds and updates manifest");
            require_cond(!std::filesystem::exists(test_models_dir / "stem-fission-v1-small-q8_0.gguf"),
                         "Switching quant automatically removes stale Q8_0 file");

            const uint64_t freed = stem::delete_catalog_model(test_models_dir, "fission_small", cat_path);
            require_cond(freed > 0 && !std::filesystem::exists(test_models_dir / "stem-fission-v1-small-q4_0.gguf"),
                         "delete_catalog_model removes GGUF file and reports freed bytes");
            auto st4 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            require_cond(st4.models_ready && st4.optional_installed_count == 0,
                         "Deleting optional model keeps models_ready=true");

            stem::delete_catalog_model(test_models_dir, "htdemucs", cat_path);
            auto st5 = stem::inspect_model_setup(test_models_dir, py.executable_path, cat_path, false);
            require_cond(!st5.models_ready && st5.required_installed_count == 1,
                         "Deleting required model marks models_ready=false");

            std::filesystem::remove_all(conv_tmp, ec);
            std::cout << "  [CATALOG] Zero-NumPy Python unpack + C++ GGUF converters (BeatThis/HTDemucs/DeFormer/Fission Q8_0/Q4_0) + Delete lifecycle PASSED!\n";
        }

        std::cout << "[stem_test_core] ALL CORE VULKAN, STEM FISSION, BPM & HARMONY TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_core] FAILED: " << e.what() << "\n";
        return 1;
    }
}
