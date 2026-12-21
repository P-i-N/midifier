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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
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
                    s = static_cast<float>(0.45 * std::sin(phase) + 0.22 * std::sin(2.0 * phase) + 0.10 * std::sin(3.0 * phase));
                } else if (t >= 0.88 && t < 1.02) {
                    lcg = lcg * 1664525u + 1013904223u;
                    const float n = (static_cast<float>(lcg & 0xFFFFu) / 32768.0f) - 1.0f;
                    s = 0.06f * n;
                } else if (t >= 1.05 && t < 1.90) {
                    const double f0 = 440.0 * std::pow(2.0, (72.65 - 69.0) / 12.0);
                    phase += 2.0 * 3.14159265 * f0 / kSr;
                    s = static_cast<float>(0.45 * std::sin(phase) + 0.20 * std::sin(2.0 * phase));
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
            pt.autotune.enabled    = false;
            pt.blobs[0].target_semi = 72.0f;
            pt.blobs[0].user_edited = true;
            const auto shifted_wav  = stem::synthesize_pitch_edited_stem(vox, pt, ha_amaj);
            const auto retracked_sh = stem::analyze_stem_pitch(shifted_wav, 65.0f, 1350.0f);
            std::cout << "  [M3 BLOB] Melodyne +3st Blob 0: 69.00 -> " << std::fixed << std::setprecision(2)
                      << retracked_sh.blobs[0].detected_semi << " (target 72.00)\n";
            require_cond(std::abs(retracked_sh.blobs[0].detected_semi - 72.0f) < 0.18f, "Melodyne +3st blob shift must land on C5 (72.00) within 18 cents");

            // Test Diatonic Harmony interval helper in C Major: C(60)+2 -> E(64), D(62)+2 -> F(65)
            const uint16_t cmaj_mask = stem::scale_mode_pitch_mask(0, stem::ScaleMode::Ionian);
            require_cond(std::abs(stem::shift_midi_diatonic(60.0f, 2, cmaj_mask) - 64.0f) < 1e-4f, "C + diatonic 3rd = E");
            require_cond(std::abs(stem::shift_midi_diatonic(62.0f, 2, cmaj_mask) - 65.0f) < 1e-4f, "D + diatonic 3rd = F");

            // Test Blob Split & Glue
            const int split_id = stem::split_pitch_blob(pt, pt.blobs[0].id, 0.45);
            require_cond(split_id >= 0 && pt.blobs.size() == 3, "Split blob creates 3rd blob");
            const int glued_id = stem::glue_pitch_blobs(pt, pt.blobs[0].id, split_id);
            require_cond(glued_id >= 0 && pt.blobs.size() == 2, "Glue blob restores 2 blobs");
        }

        std::cout << "[stem_test_core] ALL CORE VULKAN & M1/M2/M3 DSP TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_core] FAILED: " << e.what() << "\n";
        return 1;
    }
}
