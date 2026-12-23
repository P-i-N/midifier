#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/cqt.hpp"
#include "core/dsp.hpp"
#include "core/harmony.hpp"
#include "core/htdemucs.hpp"
#include "core/models.hpp"
#include "core/pitch_synth.hpp"
#include "core/pitch_tracker.hpp"
#include "core/roformer.hpp"
#include "core/sections.hpp"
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
                std::filesystem::remove_all(tmp_dir);
            }
        }

        // 9. M3 DSP Tests: pYIN + Viterbi Pitch Tracker, Auto-Tune Scale Lock, Formant-Preserving TD-PSOLA & Harmonies
        {
            constexpr int kSr = 44100;
            // Synthesize 2.0s monophonic vocal-like phrase:
            //   [0.00..0.85s]: A4 (440 Hz, MIDI 69.0) with natural +-20 cent 6 Hz vibrato
            //   [0.85..1.05s]: Unvoiced consonant 's' (high-frequency noise)
            //   [1.05..1.90s]: Flat C#5 (MIDI 72.65 = 35 cents flat of C#5=73.0)
            stem::StereoBuffer vox;
            vox.sample_rate = kSr;
            vox.left.assign(kSr * 2, 0.0f);
            vox.right.assign(kSr * 2, 0.0f);
            double phase = 0.0;
            uint32_t lcg = 1234567u;
            for (int i = 0; i < kSr * 2; ++i) {
                const double t = static_cast<double>(i) / kSr;
                float s = 0.0f;
                if (t >= 0.05 && t < 0.85) {
                    const double semi = 69.0 + 0.20 * std::sin(2.0 * 3.14159265 * 6.0 * t);
                    const double f0   = 440.0 * std::pow(2.0, (semi - 69.0) / 12.0);
                    phase += 2.0 * 3.14159265 * f0 / kSr;
                    const float env = static_cast<float>(std::min(1.0, std::min((t - 0.05) / 0.01, (0.85 - t) / 0.01)));
                    s = env * static_cast<float>(0.45 * std::sin(phase) + 0.22 * std::sin(2.0 * phase) + 0.10 * std::sin(3.0 * phase));
                } else if (t >= 0.88 && t < 1.02) {
                    lcg = lcg * 1664525u + 1013904223u;
                    const float n = (static_cast<float>(lcg & 0xFFFFu) / 32768.0f) - 1.0f;
                    s = 0.06f * n;
                } else if (t >= 1.05 && t < 1.90) {
                    const double f0 = 440.0 * std::pow(2.0, (72.65 - 69.0) / 12.0);
                    phase += 2.0 * 3.14159265 * f0 / kSr;
                    const float env = static_cast<float>(std::min(1.0, std::min((t - 1.05) / 0.01, (1.90 - t) / 0.01)));
                    s = env * static_cast<float>(0.45 * std::sin(phase) + 0.20 * std::sin(2.0 * phase));
                }
                vox.left[static_cast<size_t>(i)]  = s;
                vox.right[static_cast<size_t>(i)] = s;
            }

            auto pt = stem::analyze_stem_pitch(vox, 65.0f, 1350.0f);
            std::cout << "  [M3 pYIN] Detected " << pt.blobs.size() << " pitch blobs:";
            for (const auto& b : pt.blobs) {
                std::cout << " [" << std::fixed << std::setprecision(2) << b.detected_semi
                          << " (" << b.start_sec << "-" << b.end_sec << "s)]";
            }
            std::cout << "\n";
            require_cond(pt.blobs.size() == 2, "pYIN must segment into exactly 2 voiced blobs separated by unvoiced consonant");
            require_cond(std::abs(pt.blobs[0].detected_semi - 69.0f) < 0.08f, "Blob 0 pitch must match A4 (69.0) within 8 cents");
            require_cond(std::abs(pt.blobs[1].detected_semi - 72.65f) < 0.08f, "Blob 1 pitch must match 72.65 within 8 cents");

            // Test Auto-Tune snapping flat 72.65 -> exact C#5 (73.00) in A Major, plus TD-PSOLA +3 st pitch shift verification!
            stem::HarmonicAnalysis ha_amaj;
            ha_amaj.analyzed     = true;
            ha_amaj.key.tonic_pc = 9; // A
            ha_amaj.key.mode     = stem::ScaleMode::Ionian;

            pt.autotune.enabled         = true;
            pt.autotune.scale_lock_mode = stem::ScaleLockMode::DetectedKey;
            pt.autotune.retune_speed_ms = 0.0f;
            pt.autotune.amount          = 1.0f;
            pt.autotune.vibrato_preserve = 0.0f;

            // Also shift Blob 0 up +3 semitones (A4 69 -> C5 72) via Melodyne target_semi override? Let's test pure Auto-Tune first!
            const auto tuned_wav = stem::synthesize_pitch_edited_stem(vox, pt, ha_amaj);
            require_cond(tuned_wav.num_frames() == vox.num_frames(), "TD-PSOLA preserves exact frame count");
            for (float v : tuned_wav.left) require_cond(std::isfinite(v), "TD-PSOLA output must be finite");

            const auto retracked = stem::analyze_stem_pitch(tuned_wav, 65.0f, 1350.0f);
            require_cond(retracked.blobs.size() >= 2, "Re-tracked Auto-Tuned audio keeps 2 blobs");
            std::cout << "  [M3 PSOLA] Auto-Tuned Blob 1: " << std::fixed << std::setprecision(2)
                      << pt.blobs[1].detected_semi << " -> " << retracked.blobs[1].detected_semi << " (target 73.00)\n";
            require_cond(std::abs(retracked.blobs[1].detected_semi - 73.0f) < 0.15f, "Auto-Tuned TD-PSOLA must land on C#5 (73.00) within 15 cents");

            // Test explicit Melodyne +3 st shift on Blob 0 (A4 69 -> C5 72) with Auto-Tune off
            // AND verify Blob 1 (untouched) stays bit-exact & zero-click!
            pt.autotune.enabled    = false;
            pt.blobs[0].target_semi = 72.0f;
            pt.blobs[0].user_edited = true;
            const auto shifted_wav  = stem::synthesize_pitch_edited_stem(vox, pt, ha_amaj);
            const auto retracked_sh = stem::analyze_stem_pitch(shifted_wav, 65.0f, 1350.0f);
            std::cout << "  [M3 BLOB] Melodyne +3st Blob 0: 69.00 -> " << std::fixed << std::setprecision(2)
                      << retracked_sh.blobs[0].detected_semi << " (target 72.00)\n";
            require_cond(std::abs(retracked_sh.blobs[0].detected_semi - 72.0f) < 0.18f, "Melodyne +3st blob shift must land on C5 (72.00) within 18 cents");

            // Check untouched region around 1.50s..1.85s is 100% bit-exact untouched original vocal!
            double untouched_err = 0.0;
            for (int i = static_cast<int>(1.50 * kSr); i < static_cast<int>(1.85 * kSr); ++i) {
                untouched_err = std::max(untouched_err, std::abs(static_cast<double>(shifted_wav.left[i] - vox.left[i])));
            }
            require_cond(untouched_err < 1e-6, "Untouched vocal spans must bypass pitch processing bit-for-bit");

            // Test pitch DOWN -5 semitones (A4 69 -> E4 64) with zero clicks/cracks (max sample step check!)
            pt.blobs[0].target_semi = 64.0f;
            const auto down_wav = stem::synthesize_pitch_edited_stem(vox, pt, ha_amaj);
            const auto retracked_dn = stem::analyze_stem_pitch(down_wav, 65.0f, 1350.0f);
            float max_step_in = 0.0f, max_step_dn = 0.0f;
            size_t max_step_i = 0;
            for (size_t i = 1; i < down_wav.left.size(); ++i) {
                max_step_in = std::max(max_step_in, std::abs(vox.left[i] - vox.left[i - 1]));
                const float st = std::abs(down_wav.left[i] - down_wav.left[i - 1]);
                if (st > max_step_dn) { max_step_dn = st; max_step_i = i; }
            }
            std::cout << "  [M3 DOWN] Melodyne -5st Blob 0: 69.00 -> " << std::fixed << std::setprecision(2)
                      << retracked_dn.blobs[0].detected_semi << " (target 64.00, max_step=" << max_step_dn
                      << " @ " << (static_cast<double>(max_step_i) / kSr) << "s vs in=" << max_step_in << ")\n";
            require_cond(std::abs(retracked_dn.blobs[0].detected_semi - 64.0f) < 0.22f, "Melodyne -5st blob shift must land on E4 (64.00) within 22 cents");
            require_cond(max_step_dn <= max_step_in * 1.6f + 0.04f, "Pitch-down vocal synthesis must have zero cracks or discontinuities");

            // Test Group Pitch Shift (-2st on both blobs) + Group Proportional Time-Stretch (0.85x)
            auto pt_grp = pt;
            pt_grp.blobs[0].target_semi = pt_grp.blobs[0].detected_semi - 2.0f;
            pt_grp.blobs[1].target_semi = pt_grp.blobs[1].detected_semi - 2.0f;
            const double g_t0 = pt_grp.blobs[0].start_sec;
            for (auto& b : pt_grp.blobs) {
                const double ns = g_t0 + (b.start_sec - g_t0) * 0.85;
                const double ne = g_t0 + (b.end_sec - g_t0) * 0.85;
                b.time_offset_start = ns - b.start_sec;
                b.time_offset_end   = ne - b.end_sec;
                b.user_edited       = true;
            }
            const auto grp_wav = stem::synthesize_pitch_edited_stem(vox, pt_grp, ha_amaj);
            require_cond(grp_wav.num_frames() == vox.num_frames(), "Group stretch preserves frame count");
            float max_step_grp = 0.0f;
            for (size_t i = 1; i < grp_wav.left.size(); ++i) {
                require_cond(std::isfinite(grp_wav.left[i]), "Group stretch output must be finite");
                max_step_grp = std::max(max_step_grp, std::abs(grp_wav.left[i] - grp_wav.left[i - 1]));
            }
            const auto retracked_grp = stem::analyze_stem_pitch(grp_wav, 65.0f, 1350.0f);
            require_cond(retracked_grp.blobs.size() >= 2, "Group pitch+stretch keeps 2 clean blobs");
            std::cout << "  [M3 GRP]  Group -2st & 0.85x stretch: Blob0=" << std::fixed << std::setprecision(2)
                      << retracked_grp.blobs[0].detected_semi << " Blob1=" << retracked_grp.blobs[1].detected_semi
                      << " end1=" << retracked_grp.blobs[1].end_sec << "s (orig " << pt.blobs[1].end_sec << "s)\n";
            require_cond(std::abs(retracked_grp.blobs[0].detected_semi - (pt.blobs[0].detected_semi - 2.0f)) < 0.25f, "Group Blob 0 shifted -2st");
            require_cond(std::abs(retracked_grp.blobs[1].detected_semi - (pt.blobs[1].detected_semi - 2.0f)) < 0.25f, "Group Blob 1 shifted -2st");
            require_cond(retracked_grp.blobs[1].end_sec < pt.blobs[1].end_sec - 0.15, "Group 0.85x stretch compressed Blob 1 end time");
            require_cond(max_step_grp <= max_step_in * 1.8f + 0.05f, "Group pitch+stretch must have zero clicks/cracks");

            // Test Diatonic Harmony interval helper in C Major: C(60)+2 -> E(64), D(62)+2 -> F(65)
            const uint16_t cmaj_mask = stem::scale_mode_pitch_mask(0, stem::ScaleMode::Ionian);
            require_cond(std::abs(stem::shift_midi_diatonic(60.0f, 2, cmaj_mask) - 64.0f) < 1e-4f, "C + diatonic 3rd = E");
            require_cond(std::abs(stem::shift_midi_diatonic(62.0f, 2, cmaj_mask) - 65.0f) < 1e-4f, "D + diatonic 3rd = F");

            // Test Blob Split & Glue
            const int split_id = stem::split_pitch_blob(pt, pt.blobs[0].id, 0.45);
            require_cond(split_id >= 0 && pt.blobs.size() == 3, "Split blob creates 3rd blob");
            const int glued_id = stem::glue_pitch_blobs(pt, pt.blobs[0].id, split_id);
            require_cond(glued_id >= 0 && pt.blobs.size() == 2, "Glue blob restores 2 blobs");

            // 8b. State-of-the-Art Tony 3-State HMM + SuperFlux Note Segmentation Stress Tests
            auto synth_vocal = [&](double dur_s, auto f0_and_amp_fn) -> stem::StereoBuffer {
                stem::StereoBuffer sb;
                sb.sample_rate = kSr;
                const size_t nf = static_cast<size_t>(std::llround(dur_s * kSr));
                sb.left.assign(nf, 0.0f);
                sb.right.assign(nf, 0.0f);
                double ph = 0.0;
                for (size_t i = 0; i < nf; ++i) {
                    const double t = static_cast<double>(i) / kSr;
                    double midi = 69.0, amp = 0.0;
                    f0_and_amp_fn(t, midi, amp);
                    const double hz = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
                    ph += 2.0 * M_PI * hz / kSr;
                    // Harmonic-rich vocal-like timbre (fundamental + 2nd + 3rd + 4th harmonic)
                    const float v = static_cast<float>(amp * (0.48 * std::sin(ph) + 0.28 * std::sin(2.0 * ph) +
                                                              0.15 * std::sin(3.0 * ph) + 0.09 * std::sin(4.0 * ph)));
                    sb.left[i]  = v;
                    sb.right[i] = v;
                }
                return sb;
            };

            // (1) Expressive Wide Vibrato (A4 +/- 0.85 st @ 5.8 Hz) -> MUST remain 1 single clean note blob!
            {
                const auto vib_wav = synth_vocal(1.2, [](double t, double& m, double& a) {
                    if (t >= 0.10 && t < 1.10) {
                        const double env = std::min(1.0, (t - 0.10) / 0.015) * std::min(1.0, (1.10 - t) / 0.015);
                        m = 69.0 + 0.85 * std::sin(2.0 * M_PI * 5.8 * (t - 0.10));
                        a = 0.55 * env;
                    }
                });
                const auto vt = stem::analyze_stem_pitch(vib_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG1] Wide Vibrato (+/-0.85st @ 5.8Hz): " << vt.blobs.size()
                          << " blob(s), pitch=" << std::fixed << std::setprecision(2)
                          << (vt.blobs.empty() ? 0.0f : vt.blobs[0].detected_semi) << "\n";
                require_cond(vt.blobs.size() == 1, "Wide vibrato must stay 1 single note blob");
                require_cond(std::abs(vt.blobs[0].detected_semi - 69.0f) < 0.15f, "Wide vibrato center pitch must land on A4 (69.00)");
            }

            // (2) Repeated Same-Pitch Legato Syllables (A4 - A4 - A4 with soft amplitude dip + re-attack, zero silence!)
            {
                const auto rep_wav = synth_vocal(1.6, [](double t, double& m, double& a) {
                    m = 69.0;
                    if (t >= 0.10 && t < 1.45) {
                        double env = std::min(1.0, (t - 0.10) / 0.015) * std::min(1.0, (1.45 - t) / 0.015);
                        // Two soft legato syllable dips at t=0.55s and t=1.00s (-12 dB dip + consonant brightness)
                        for (double dip_t : {0.55, 1.00}) {
                            const double dt = (t - dip_t) / 0.025;
                            env *= (1.0 - 0.78 * std::exp(-dt * dt));
                        }
                        a = 0.55 * env;
                    }
                });
                const auto rt = stem::analyze_stem_pitch(rep_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG2] Repeated Same-Pitch Legato (3x A4): " << rt.blobs.size() << " blob(s)\n";
                require_cond(rt.blobs.size() == 3, "Repeated same-pitch legato syllables must split into 3 blobs");
                for (const auto& b : rt.blobs) {
                    require_cond(std::abs(b.detected_semi - 69.0f) < 0.15f, "Repeated A4 syllables must all pitch at 69.00");
                }
            }

            // (3) Vocal Attack Scoop (-2.5 st upward scoop over 75 ms into sustained C5 = 72.0) -> 1 clean blob at 72.00!
            {
                const auto scoop_wav = synth_vocal(1.1, [](double t, double& m, double& a) {
                    if (t >= 0.10 && t < 0.95) {
                        const double env = std::min(1.0, (t - 0.10) / 0.015) * std::min(1.0, (0.95 - t) / 0.015);
                        const double u   = std::clamp((t - 0.10) / 0.075, 0.0, 1.0);
                        m = 69.5 + 2.5 * (1.0 - (1.0 - u) * (1.0 - u));
                        a = 0.55 * env;
                    }
                });
                const auto st = stem::analyze_stem_pitch(scoop_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG3] Vocal Attack Scoop (+2.5st -> C5): " << st.blobs.size()
                          << " blob(s), pitch=" << std::fixed << std::setprecision(2)
                          << (st.blobs.empty() ? 0.0f : st.blobs[0].detected_semi) << "\n";
                require_cond(st.blobs.size() == 1, "Vocal attack scoop must absorb into 1 single note blob");
                require_cond(std::abs(st.blobs[0].detected_semi - 72.0f) < 0.15f, "Attack scoop note pitch must reflect stable core C5 (72.00)");
            }

            // (4) Slow Portamento Glide (C4 60 -> 160ms glide -> G4 67) -> exactly 2 blobs, zero staircase garbage!
            {
                const auto port_wav = synth_vocal(1.4, [](double t, double& m, double& a) {
                    if (t >= 0.10 && t < 1.30) {
                        const double env = std::min(1.0, (t - 0.10) / 0.015) * std::min(1.0, (1.30 - t) / 0.015);
                        if (t < 0.60) m = 60.0;
                        else if (t < 0.76) m = 60.0 + 7.0 * ((t - 0.60) / 0.16);
                        else m = 67.0;
                        a = 0.55 * env;
                    }
                });
                const auto gt = stem::analyze_stem_pitch(port_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG4] Portamento Glide (C4 -> G4, 160ms): " << gt.blobs.size() << " blob(s)";
                for (const auto& b : gt.blobs) std::cout << " [" << b.detected_semi << " (" << b.start_sec << "-" << b.end_sec << ")]";
                std::cout << "\n";
                require_cond(gt.blobs.size() == 2, "Portamento C4->G4 must decode into exactly 2 notes (no staircase blobs)");
                require_cond(std::abs(gt.blobs[0].detected_semi - 60.0f) < 0.18f, "Portamento note 0 = C4 (60)");
                require_cond(std::abs(gt.blobs[1].detected_semi - 67.0f) < 0.18f, "Portamento note 1 = G4 (67)");
            }

            // (5) Fast Semitone Legato Melody (C4 -> C#4 -> D4 -> C#4, 170ms each, zero silence) -> 4 discrete blobs!
            {
                const auto leg_wav = synth_vocal(0.95, [](double t, double& m, double& a) {
                    if (t >= 0.08 && t < 0.76) {
                        const double env = std::min(1.0, (t - 0.08) / 0.012) * std::min(1.0, (0.76 - t) / 0.012);
                        const int step   = std::clamp(static_cast<int>((t - 0.08) / 0.17), 0, 3);
                        static constexpr double kNotes[4] = {60.0, 61.0, 62.0, 61.0};
                        m = kNotes[step];
                        a = 0.55 * env;
                    }
                });
                const auto lt = stem::analyze_stem_pitch(leg_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG5] Fast Semitone Legato (C4-C#4-D4-C#4): " << lt.blobs.size() << " blob(s)";
                for (const auto& b : lt.blobs) std::cout << " [" << b.detected_semi << "]";
                std::cout << "\n";
                require_cond(lt.blobs.size() == 4, "Fast semitone legato must cleanly separate all 4 notes");
                require_cond(std::abs(lt.blobs[0].detected_semi - 60.0f) < 0.18f &&
                             std::abs(lt.blobs[1].detected_semi - 61.0f) < 0.18f &&
                             std::abs(lt.blobs[2].detected_semi - 62.0f) < 0.18f &&
                             std::abs(lt.blobs[3].detected_semi - 61.0f) < 0.18f,
                             "Semitone legato blob pitches must match 60, 61, 62, 61");
            }

            // (6) Brief 20ms Breathy/Unvoiced Flicker inside Held Note -> MUST stay 1 single bridged blob!
            {
                auto drop_wav = synth_vocal(1.0, [](double t, double& m, double& a) {
                    m = 64.0;
                    if (t >= 0.10 && t < 0.90) {
                        const double env = std::min(1.0, (t - 0.10) / 0.012) * std::min(1.0, (0.90 - t) / 0.012);
                        a = (t >= 0.48 && t < 0.50) ? 0.0 : (0.55 * env);
                    }
                });
                // Fill the 20ms breathy flicker with soft aperiodic breath noise (realistic vocal flutter, not a hard zero cut)
                uint32_t rng = 0x13579BDFu;
                for (size_t i = static_cast<size_t>(0.48 * kSr); i < static_cast<size_t>(0.50 * kSr); ++i) {
                    rng = rng * 1664525u + 1013904223u;
                    const float nval = (static_cast<float>((rng >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.22f;
                    drop_wav.left[i] = drop_wav.right[i] = nval;
                }
                const auto dt = stem::analyze_stem_pitch(drop_wav, 65.0f, 1350.0f);
                std::cout << "  [M3 SEG6] 20ms Breathy Unvoiced Bridge (E4): " << dt.blobs.size() << " blob(s)\n";
                require_cond(dt.blobs.size() == 1, "20ms breathy flicker inside held note must stay bridged as 1 blob");
                require_cond(std::abs(dt.blobs[0].detected_semi - 64.0f) < 0.15f, "Bridged E4 pitch accurate");
            }

            // 8c. Incremental Dirty-Region Patching & Multi-Threaded Pitch Synthesis Speed Benchmark (20s vocal track)
            {
                const auto long_vox = synth_vocal(20.0, [](double t, double& m, double& a) {
                    const double sec_in_bar = std::fmod(t, 1.0);
                    const int note_idx      = static_cast<int>(std::floor(t));
                    if (sec_in_bar >= 0.08 && sec_in_bar < 0.86) {
                        const double env = std::min(1.0, (sec_in_bar - 0.08) / 0.015) * std::min(1.0, (0.86 - sec_in_bar) / 0.015);
                        static constexpr double kScale[5] = {60.0, 62.0, 64.0, 67.0, 69.0};
                        m = kScale[note_idx % 5] - 0.25; // Slightly flat so Auto-Tune actively processes whole 20s track!
                        a = 0.50 * env;
                    }
                });
                auto long_pt = stem::analyze_stem_pitch(long_vox, 65.0f, 1350.0f);
                require_cond(long_pt.blobs.size() >= 18, "20s vocal track detected >= 18 notes");
                long_pt.autotune.enabled         = true;
                long_pt.autotune.retune_speed_ms = 20.0f;
                long_pt.autotune.amount          = 1.0f;

                stem::HarmonicAnalysis ha_cmaj;
                ha_cmaj.analyzed     = true;
                ha_cmaj.key.tonic_pc = 0;
                ha_cmaj.key.mode     = stem::ScaleMode::Ionian;

                const auto t_full0 = std::chrono::steady_clock::now();
                stem::StereoBuffer edited = stem::synthesize_pitch_edited_stem(long_vox, long_pt, ha_cmaj);
                const double full_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_full0).count();

                // Save snapshot of untouched region (t = 1.0..3.0s), then edit ONE blob near t = 10s by +3st!
                std::vector<float> untouched_snap(edited.left.begin() + kSr, edited.left.begin() + 3 * kSr);
                auto& b_mid = long_pt.blobs[10];
                const double dirty_t0 = b_mid.start_sec;
                const double dirty_t1 = b_mid.end_sec;
                const float orig_semi = b_mid.detected_semi;
                b_mid.target_semi     = orig_semi + 3.0f;
                b_mid.user_edited     = true;

                const auto t_patch0 = std::chrono::steady_clock::now();
                const bool ok_patch = stem::patch_pitch_edited_stem(long_vox, edited, long_pt, ha_cmaj, dirty_t0, dirty_t1);
                const double patch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_patch0).count();
                require_cond(ok_patch, "Incremental dirty-region pitch patch succeeded");

                std::cout << "  [M3 FAST] 20s Auto-Tuned track: full MT=" << std::fixed << std::setprecision(1) << full_ms
                          << " ms | single-note dirty patch=" << patch_ms << " ms ("
                          << std::setprecision(1) << (full_ms / std::max(0.1, patch_ms)) << "x faster)\n";

                // Verify bit-exact untouched region outside patch window
                double outside_err = 0.0;
                for (size_t i = 0; i < untouched_snap.size(); ++i) {
                    outside_err = std::max(outside_err, std::abs(static_cast<double>(edited.left[kSr + i] - untouched_snap[i])));
                }
                require_cond(outside_err == 0.0, "Incremental patch must leave distant track audio bit-exact");

                // Verify the patched note itself shifted accurately!
                const auto patched_slice = stem::slice_stereo_buffer(edited, std::max(0.0, dirty_t0 - 0.05), std::min(20.0, dirty_t1 + 0.05));
                const auto check_pt      = stem::analyze_stem_pitch(patched_slice, 65.0f, 1350.0f);
                require_cond(!check_pt.blobs.empty(), "Patched slice tracks cleanly");
                const float expected_tgt = std::round(orig_semi + 3.0f); // Auto-Tune snaps patched +3st to nearest scale note
                require_cond(std::abs(check_pt.blobs[0].detected_semi - expected_tgt) < 1.25f &&
                             check_pt.blobs[0].detected_semi > orig_semi + 2.0f,
                             "Incrementally patched note landed at shifted pitch");
                require_cond(patch_ms < 80.0, "Incremental single-note patch must complete well under 80 ms");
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

            // 9e. Half-Time Bridge (200 BPM -> 8-bar 100 BPM bridge -> 200 BPM)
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
                std::cout << "  [M1 GRID5] Half-Time Bridge (200->100->200): pivs=" << g.bar_pivots.size()
                          << " bpms=[" << g.bar_pivots[0].bpm << "," << g.bar_pivots[1].bpm << "," << g.bar_pivots[2].bpm
                          << "] max=" << std::fixed << std::setprecision(1) << (max_e * 1000.0) << "ms\n";
                require_cond(g.bar_pivots.size() == 3, "Half-time bridge yields 3 exact pivots");
                require_cond(std::abs(g.bar_pivots[0].bpm - 200.0) < 0.2 &&
                             std::abs(g.bar_pivots[1].bpm - 100.0) < 0.2 &&
                             std::abs(g.bar_pivots[2].bpm - 200.0) < 0.2,
                             "Bridge pivot drops to 100 BPM and returns to 200 BPM");
                require_cond(max_e < 0.015, "All bars across half-time bridge aligned within 15ms");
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

        std::cout << "[stem_test_core] ALL CORE VULKAN & M1/M2/M3 DSP TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_core] FAILED: " << e.what() << "\n";
        return 1;
    }
}
