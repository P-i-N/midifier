#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/workstation.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/model_setup.hpp"
#include "core/pipeline.hpp"
#include "core/project.hpp"

#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::filesystem::path golden_dir = (argc >= 2) ? std::filesystem::path(argv[1]) : "tests/golden";
        const std::filesystem::path models_dir = (argc >= 3) ? std::filesystem::path(argv[2]) : "models";
        const auto clip_path                   = golden_dir / "golden_clip.wav";
        const auto tmp_dir                     = std::filesystem::temp_directory_path() / "stem_studio_suite";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);

        // 1. Run StemPipeline Stage 1 + Stage 2 (HTDemucs 6s) on golden_clip.wav
        stem::PipelineConfig cfg;
        cfg.models_dir          = models_dir;
        cfg.separator_kind      = stem::SeparatorKind::HTDemucs6;
        cfg.separation_overlap  = 0.25f;
        stem::StemPipeline pipeline(cfg);

        int live_audio_decoded_calls = 0;
        int live_beat_active_calls   = 0;
        int live_beat_done_calls     = 0;
        int live_beat_grid_calls     = 0;
        stem::PipelineLiveCallbacks beat_live_cb;
        beat_live_cb.on_audio_decoded = [&](const stem::StereoBuffer& wav, const std::filesystem::path&) {
            if (!wav.empty()) ++live_audio_decoded_calls;
        };
        beat_live_cb.on_beat_chunk = [&](const stem::LiveBeatChunkEvent& ev) {
            if (ev.active_end_sec > ev.active_start_sec) ++live_beat_active_calls;
            if (ev.has_completed_range && ev.t_end_sec > ev.t_start_sec) ++live_beat_done_calls;
            if (ev.has_grid && !ev.partial_grid.bar_pivots.empty()) ++live_beat_grid_calls;
        };

        auto session = pipeline.analyze_audio_file(clip_path, nullptr, 2, {}, &beat_live_cb);
        require(session.workflow_stage == stem::WorkflowStage::BeatSetup, "Stage 1 should be BeatSetup");
        require(session.beat_grid.median_bpm > 40.0 && session.beat_grid.median_bpm < 240.0, "Valid detected BPM");
        require(live_audio_decoded_calls == 1, "Live on_audio_decoded fired once before beat tracking");
        require(live_beat_active_calls >= 1 && live_beat_done_calls >= 1 && live_beat_grid_calls >= 1,
                "Live on_beat_chunk streamed active window, completed range, and partial tempo grid");

        int live_stem_active_calls = 0;
        int live_stem_done_calls   = 0;
        uint16_t live_stem_seen_mask = 0;
        int live_harmony_calls     = 0;
        stem::PipelineLiveCallbacks sep_live_cb;
        sep_live_cb.on_stem_window = [&](const stem::LiveStemWindowEvent& ev) {
            if (ev.active_end_sec > ev.active_start_sec) ++live_stem_active_calls;
            if (ev.stem_mask != 0 && ev.t_end_sec > ev.t_start_sec) {
                ++live_stem_done_calls;
                live_stem_seen_mask |= ev.stem_mask;
            }
        };
        sep_live_cb.on_live_harmony = [&](const stem::HarmonicAnalysis& ha) {
            if (ha.analyzed && !ha.chords.empty()) ++live_harmony_calls;
        };

        pipeline.separate_stems(session, nullptr, 2, {}, &sep_live_cb);
        require(session.workflow_stage == stem::WorkflowStage::Studio, "Stage 2 should reach Studio");
        require(!session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(), "Drums stem populated");
        require(session.used_separator_kind == stem::SeparatorKind::HTDemucs6, "Records used_separator_kind");
        constexpr uint16_t kExpectedHt6Mask =
            (1u << static_cast<int>(stem::StemKind::Drums))   |
            (1u << static_cast<int>(stem::StemKind::Bass))    |
            (1u << static_cast<int>(stem::StemKind::Vocals))  |
            (1u << static_cast<int>(stem::StemKind::Piano))   |
            (1u << static_cast<int>(stem::StemKind::EGuitar)) |
            (1u << static_cast<int>(stem::StemKind::Keys));
        require(session.extracted_stem_mask == kExpectedHt6Mask, "HTDemucs6 sets exact 6-stem extracted_stem_mask");
        require(live_stem_active_calls >= 1 && live_stem_done_calls >= 1 && live_stem_seen_mask == kExpectedHt6Mask,
                "Live on_stem_window streamed active window and all 6 HTDemucs stems");
        require(live_harmony_calls >= 1, "Live on_live_harmony streamed detected chords during stem extraction");

        // 1b. Verify single-stem backend resolution across all separator algorithms
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::DeFormer12, stem::StemKind::Sitar) ==
                    stem::SeparatorKind::DeFormer12,
                "DeFormer12 single-stem keeps DeFormer12");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::Hybrid, stem::StemKind::Drums) ==
                    stem::SeparatorKind::HTDemucs6,
                "Hybrid single-stem routes direct-4 to HTDemucs6");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::Hybrid, stem::StemKind::Strings) ==
                    stem::SeparatorKind::DeFormer12,
                "Hybrid single-stem routes 12-stem instruments to DeFormer12");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::HTDemucs6, stem::StemKind::Strings) ==
                    stem::SeparatorKind::DeFormer12,
                "HTDemucs6 falls back to DeFormer12 for 12-stem-only skipped tracks");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::HTDemucs6, stem::StemKind::Bass) ==
                    stem::SeparatorKind::HTDemucs6,
                "HTDemucs6 handles its 6 native tracks directly");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::RoFormerKaraoke, stem::StemKind::Vocals) ==
                    stem::SeparatorKind::RoFormerKaraoke,
                "RoFormerKaraoke keeps RoFormer for Vocals");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::RoFormerKaraoke, stem::StemKind::Drums) ==
                    stem::SeparatorKind::HTDemucs6,
                "RoFormerKaraoke routes Drums to HTDemucs6");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::RoFormerHybrid, stem::StemKind::Vocals) ==
                    stem::SeparatorKind::RoFormerKaraoke,
                "RoFormerHybrid routes Vocals to RoFormer");
        require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::RoFormerHybrid, stem::StemKind::AcGuitar) ==
                    stem::SeparatorKind::DeFormer12,
                "RoFormerHybrid routes AcGuitar to DeFormer12");
        if (pipeline.has_fission_small()) {
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionSmall, stem::StemKind::Vocals) ==
                        stem::SeparatorKind::StemFissionSmall,
                    "StemFissionSmall keeps StemFissionSmall for Vocals");
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionSmall, stem::StemKind::Piano) ==
                        stem::SeparatorKind::HTDemucs6,
                    "StemFissionSmall routes Piano to HTDemucs6");
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionSmall, stem::StemKind::Strings) ==
                        stem::SeparatorKind::DeFormer12,
                    "StemFissionSmall routes Strings to DeFormer12");
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionHybrid, stem::StemKind::Drums) ==
                        stem::SeparatorKind::StemFissionSmall,
                    "StemFissionHybrid routes Drums to StemFissionSmall");
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionHybrid, stem::StemKind::EGuitar) ==
                        stem::SeparatorKind::HTDemucs6,
                    "StemFissionHybrid routes EGuitar to HTDemucs6");
        }
        if (pipeline.has_fission_large()) {
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionLarge, stem::StemKind::Bass) ==
                        stem::SeparatorKind::StemFissionLarge,
                    "StemFissionLarge keeps StemFissionLarge for Bass");
            require(pipeline.resolve_single_stem_backend(stem::SeparatorKind::StemFissionLarge, stem::StemKind::Piano) ==
                        stem::SeparatorKind::HTDemucs6,
                    "StemFissionLarge routes Piano to HTDemucs6");
        }

        // 1c. Verify non-destructive Vocal De-Reverb Dry / Original Wet A/B toggle on StemSession
        {
            stem::StemSession dv_sess = session;
            const size_t vi = static_cast<size_t>(stem::StemKind::Vocals);
            const auto orig_vox = dv_sess.stems_audio[vi];
            stem::StereoBuffer fake_dry = orig_vox;
            for (float& s : fake_dry.left) s *= 0.5f;
            for (float& s : fake_dry.right) s *= 0.5f;
            dv_sess.vocals_pre_dereverb_audio = orig_vox;
            dv_sess.vocals_dereverb_audio     = fake_dry;
            dv_sess.vocals_reverb_audio       = fake_dry;
            dv_sess.set_vocals_dereverb_active(true);
            require(dv_sess.has_dereverb_vocals() && dv_sess.vocals_dereverbed,
                    "Dry vocal toggle activates de-reverbed vocals");
            require(std::abs(dv_sess.stems_audio[vi].left[100] - fake_dry.left[100]) < 1e-6f,
                    "Dry vocal buffer swapped into Vocals slot");
            dv_sess.set_vocals_dereverb_active(false);
            require(!dv_sess.vocals_dereverbed &&
                        std::abs(dv_sess.stems_audio[vi].left[100] - orig_vox.left[100]) < 1e-6f,
                    "Wet vocal toggle restores exact original Vocals buffer");
        }

        // 2. Test DuckRegion + BeatGrid Undo/Redo via CommandHistory
        stem::CommandHistory hist;
        {
            const auto idx = static_cast<size_t>(stem::StemKind::Vocals);
            std::vector<stem::DuckRegion> after = {{0.5, 1.5, -18.0f, 35.0f}};
            hist.execute(std::make_unique<stem::DuckRegionsCommand>(
                stem::StemKind::Vocals, "Duck Vocal", std::vector<stem::DuckRegion>{}, after), session);
            require(session.stem_duck_regions[idx].size() == 1, "Duck region applied");
            require(hist.undo(session), "Undo duck region");
            require(session.stem_duck_regions[idx].empty(), "Duck region undone");
            require(hist.redo(session), "Redo duck region");
            require(session.stem_duck_regions[idx].size() == 1, "Duck region redone");
        }

        // 2b. Beat Pivot drag: snap to other markers, merge deletes non-dragged pivot, Ctrl snaps to BPM grid without merging
        {
            stem::BeatGrid bg;
            bg.beats_per_bar = 4;
            bg.beat_unit     = 4;
            bg.median_bpm    = 120.0;
            bg.bar_pivots    = {
                {2.0,  120.0, 4, 4}, // P0: beat = 0.50s, bar = 2.00s (shadows at 4.0, 6.0, 8.0)
                {10.0, 150.0, 3, 4}, // P1: beat = 0.40s, bar = 1.20s (shadows at 11.2, 12.4, ...)
                {16.0, 100.0, 4, 4}, // P2: beat = 0.60s, bar = 2.40s
            };
            stem::rebuild_grid_from_pivots(bg, 24.0, true);
            require(bg.bar_pivots.size() == 3, "Initial 3-pivot grid built");

            stem::BeatGrid out;
            // (a) Drag P1 close to START marker (1.0s) -> snaps to START without deleting any pivot
            auto r_start = stem::preview_drag_bar_pivot(bg, 1, 1.06, 24.0, 1.0, 22.0, 0.14, 0.11, false, 1.0, out);
            require(r_start.snap_kind == stem::PivotDragSnapKind::StartMarker &&
                        std::abs(r_start.applied_time_sec - 1.0) < 1e-6 && out.bar_pivots.size() == 3,
                    "Dragging pivot close to START snaps cleanly to START");

            // (b) Drag P1 close to P0's shadow bar at 6.0s -> snaps cleanly to shadow bar 6.0s
            auto r_sh = stem::preview_drag_bar_pivot(bg, 1, 6.07, 24.0, 1.0, 22.0, 0.14, 0.11, false, 1.0, out);
            require(r_sh.snap_kind == stem::PivotDragSnapKind::ShadowBar &&
                        std::abs(r_sh.applied_time_sec - 6.0) < 1e-6 && out.bar_pivots.size() == 3,
                    "Dragging pivot close to shadow bar marker snaps cleanly to shadow bar");

            // (c) Drag P0 (120 BPM, 4/4) into P1 (150 BPM, 3/4 at 10.0s) -> deletes P1 (non-dragged!), keeps P0's 120 BPM 4/4 at 10.0s
            auto r_m01 = stem::preview_drag_bar_pivot(bg, 0, 9.92, 24.0, 1.0, 22.0, 0.14, 0.11, false, 1.0, out);
            require(r_m01.snap_kind == stem::PivotDragSnapKind::OtherPivotMerge &&
                        r_m01.merged_orig_index == 1 && out.bar_pivots.size() == 2 &&
                        std::abs(out.bar_pivots[r_m01.new_pivot_index].time_sec - 10.0) < 1e-6 &&
                        std::abs(out.bar_pivots[r_m01.new_pivot_index].bpm - 120.0) < 1e-3 &&
                        out.bar_pivots[r_m01.new_pivot_index].beats_per_bar == 4,
                    "Dragging P0 into P1 must delete P1 and preserve P0's BPM & meter at P1's position");

            // (d) Reverse direction: drag P1 (150 BPM, 3/4) into P0 (120 BPM, 4/4 at 2.0s) -> deletes P0, keeps P1's 150 BPM 3/4 at 2.0s!
            auto r_m10 = stem::preview_drag_bar_pivot(bg, 1, 2.08, 24.0, 1.0, 22.0, 0.14, 0.11, false, 1.0, out);
            require(r_m10.snap_kind == stem::PivotDragSnapKind::OtherPivotMerge &&
                        r_m10.merged_orig_index == 0 && out.bar_pivots.size() == 2 &&
                        std::abs(out.bar_pivots[r_m10.new_pivot_index].time_sec - 2.0) < 1e-6 &&
                        std::abs(out.bar_pivots[r_m10.new_pivot_index].bpm - 150.0) < 1e-3 &&
                        out.bar_pivots[r_m10.new_pivot_index].beats_per_bar == 3,
                    "Dragging P1 into P0 must delete P0 and preserve P1's BPM & meter at P0's position");

            // (e) Ctrl+Drag P0 (120 BPM -> 0.50s/beat) to 3.42s -> snaps to 3.50s (+3 beats on P0's BPM grid)
            auto r_ctrl = stem::preview_drag_bar_pivot(bg, 0, 3.42, 24.0, 1.0, 22.0, 0.14, 0.11, true, 1.0, out);
            require(r_ctrl.snap_kind == stem::PivotDragSnapKind::BpmGrid &&
                        std::abs(r_ctrl.applied_time_sec - 3.5) < 1e-6 && out.bar_pivots.size() == 3,
                    "Ctrl+Drag must snap to dragged pivot's own BPM grid");

            // (f) Ctrl+Drag P0 directly onto P1 (10.0s) -> MUST IGNORE P1 for merging (all 3 pivots preserved!)
            auto r_ctrl_nomerge = stem::preview_drag_bar_pivot(bg, 0, 10.0, 24.0, 1.0, 22.0, 0.14, 0.11, true, 1.0, out);
            require(r_ctrl_nomerge.snap_kind == stem::PivotDragSnapKind::BpmGrid &&
                        out.bar_pivots.size() == 3 &&
                        std::abs(r_ctrl_nomerge.applied_time_sec - 10.0) >= 0.15,
                    "Ctrl+Drag onto another pivot must NOT merge/delete that pivot");
        }

        // 2c. Auto-Align Pivot to Transients (recovers exact offset & BPM from misaligned pivot + ignores silence)
        {
            constexpr int kSr = 44100;
            const double true_t0  = 0.735;
            const double true_bpm = 123.45;
            const double beat_s   = 60.0 / true_bpm;
            const int    n_bars   = 12;
            const double dur_s    = true_t0 + static_cast<double>(n_bars * 4 + 2) * beat_s;
            const size_t total_n  = static_cast<size_t>(std::ceil(dur_s * kSr));

            stem::StereoBuffer mix;
            mix.sample_rate = kSr;
            mix.left.assign(total_n, 0.0f);
            mix.right.assign(total_n, 0.0f);

            // Sustained soft pad underneath + crisp drum/strum transients on every beat edge
            for (size_t i = 0; i < total_n; ++i) {
                const double t = static_cast<double>(i) / kSr;
                const float pad = 0.05f * static_cast<float>(std::sin(2.0 * 3.14159265 * 220.0 * t));
                mix.left[i] = mix.right[i] = pad;
            }
            for (int b = 0; b < n_bars * 4; ++b) {
                const double bt    = true_t0 + static_cast<double>(b) * beat_s;
                const size_t start = static_cast<size_t>(std::llround(bt * kSr));
                const bool   is_db = (b % 4 == 0);
                const bool   is_sn = (b % 4 == 1 || b % 4 == 3);
                const size_t len   = std::min<size_t>(static_cast<size_t>(0.08 * kSr), total_n - start);
                for (size_t k = 0; k < len; ++k) {
                    const double lt  = static_cast<double>(k) / kSr;
                    const float  env = static_cast<float>(std::exp(-lt / (is_db ? 0.025 : 0.015)));
                    float v = 0.0f;
                    if (is_db) {
                        v = 0.70f * env * static_cast<float>(std::sin(2.0 * 3.14159265 * 85.0 * lt) +
                                                             0.45 * std::sin(2.0 * 3.14159265 * 950.0 * lt));
                    } else if (is_sn) {
                        v = 0.50f * env * static_cast<float>(std::sin(2.0 * 3.14159265 * 240.0 * lt) +
                                                             0.55 * std::sin(2.0 * 3.14159265 * 2600.0 * lt));
                    } else {
                        v = 0.35f * env * static_cast<float>(std::sin(2.0 * 3.14159265 * 1400.0 * lt));
                    }
                    mix.left[start + k]  += v;
                    mix.right[start + k] += v;
                }
            }

            // Deliberately misalign pivot by +75 ms offset and -1.85 BPM!
            stem::BeatGrid bg;
            bg.beats_per_bar = 4;
            bg.beat_unit     = 4;
            bg.bar_pivots    = {{true_t0 + 0.075, true_bpm - 1.85, 4, 4}};
            stem::rebuild_grid_from_pivots(bg, dur_s, true);

            const auto ares = stem::auto_align_pivot_to_transients(bg, 0, mix, 0.0, dur_s, true);
            std::cout << "  [BEAT ALIGN] " << (ares.old_time_sec * 1000.0) << "ms -> " << (ares.new_time_sec * 1000.0)
                      << "ms (true " << (true_t0 * 1000.0) << "ms), "
                      << ares.old_bpm << " -> " << ares.new_bpm << " BPM (true " << true_bpm << "), "
                      << ares.bars_aligned << "/" << ares.bars_checked << " bars\n";
            require(ares.applied, "Auto-align must apply when pivot is misaligned");
            require(std::abs(ares.new_time_sec - true_t0) < 0.009,
                    "Auto-align must recover beat-edge offset within 9 ms");
            require(std::abs(ares.new_bpm - true_bpm) < 0.15,
                    "Auto-align must recover true BPM within 0.15 BPM");
            require(ares.bars_aligned >= n_bars - 1,
                    "Auto-align must lock almost all shadow bars onto beat edges");

            // Silent buffer must NOT apply noisy random drift
            stem::StereoBuffer silent;
            silent.sample_rate = kSr;
            silent.left.assign(kSr * 8, 0.0f);
            silent.right.assign(kSr * 8, 0.0f);
            stem::BeatGrid sbg;
            sbg.bar_pivots = {{0.5, 120.0, 4, 4}};
            stem::rebuild_grid_from_pivots(sbg, 8.0, true);
            const auto sres = stem::auto_align_pivot_to_transients(sbg, 0, silent, 0.0, 8.0, true);
            require(!sres.applied, "Auto-align on pure silence must be a clean no-op");
        }

        // 3. Test .stem binary bundle (STEMPJ02) & JSON project round-trip
        stem::StemProject proj;
        proj.session = session;
        proj.session.track_mixer[static_cast<size_t>(stem::StemKind::Vocals)].mute = true;
        proj.session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].eq = {true, 4.0f, -1.5f, 2.0f};
        proj.session.master.transpose_semitones = -2.0f;
        proj.ui.guitar_capo_fret                = 3;
        proj.ui.guitar_tuning                   = 6; // Open D
        proj.ui.show_guitar_chords_track        = false;

        const auto bin_path  = tmp_dir / "session.stem";
        const auto json_path = tmp_dir / "session.json";
        stem::save_project(bin_path, proj, true);
        stem::save_project(json_path, proj, false);

        auto loaded_bin  = stem::load_project(bin_path);
        auto loaded_json = stem::load_project(json_path);
        require(loaded_bin.session.track_mixer[static_cast<size_t>(stem::StemKind::Vocals)].mute, ".stem preserves mute");
        require(std::abs(loaded_bin.session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].eq.low_db - 4.0f) < 1e-4f, ".stem preserves EQ");
        require(std::abs(loaded_bin.session.master.transpose_semitones - (-2.0f)) < 1e-4f, ".stem preserves transpose");
        require(loaded_bin.ui.guitar_capo_fret == 3 && loaded_bin.ui.guitar_tuning == 6 && !loaded_bin.ui.show_guitar_chords_track,
                ".stem preserves guitar capo, tuning & track toggle");
        require(loaded_json.ui.guitar_capo_fret == 3 && loaded_json.ui.guitar_tuning == 6 && !loaded_json.ui.show_guitar_chords_track,
                ".json preserves guitar capo, tuning & track toggle");
        require(loaded_json.session.stem_duck_regions[static_cast<size_t>(stem::StemKind::Vocals)].size() == 1, ".json preserves ducks");
        require(loaded_bin.session.used_separator_kind == stem::SeparatorKind::HTDemucs6 &&
                    loaded_bin.session.extracted_stem_mask == kExpectedHt6Mask,
                ".stem preserves used_separator_kind & extracted_stem_mask");
        require(loaded_json.session.used_separator_kind == stem::SeparatorKind::HTDemucs6 &&
                    loaded_json.session.extracted_stem_mask == kExpectedHt6Mask,
                ".json preserves used_separator_kind & extracted_stem_mask");

        // 3b. Test On-Demand Single-Stem Extraction (runs AI algo for 1 skipped track & drops the rest!)
        {
            auto single_sess = loaded_bin.session;
            const auto orig_drums = single_sess.stems_audio[static_cast<size_t>(stem::StemKind::Drums)];
            const auto orig_bass  = single_sess.stems_audio[static_cast<size_t>(stem::StemKind::Bass)];
            const uint16_t orig_mask = single_sess.extracted_stem_mask;
            constexpr int kStrIdx = static_cast<int>(stem::StemKind::Strings);
            require((orig_mask & (1u << kStrIdx)) == 0, "Strings initially skipped under HTDemucs6");

            int single_live_wins = 0;
            uint16_t single_live_mask = 0;
            stem::PipelineLiveCallbacks single_cb;
            single_cb.on_stem_window = [&](const stem::LiveStemWindowEvent& ev) {
                if (ev.stem_mask != 0) {
                    ++single_live_wins;
                    single_live_mask |= ev.stem_mask;
                }
            };
            pipeline.extract_single_stem(single_sess, stem::StemKind::Strings, nullptr, 2, {}, &single_cb);
            require(single_live_wins >= 1 && single_live_mask == static_cast<uint16_t>(1u << kStrIdx),
                    "Single-stem live callback streams ONLY the target stem");
            require(single_sess.extracted_stem_mask == static_cast<uint16_t>(orig_mask | (1u << kStrIdx)),
                    "Single-stem extraction sets ONLY target stem bit in extracted_stem_mask");
            require(!single_sess.stems_audio[static_cast<size_t>(kStrIdx)].empty() &&
                        single_sess.stems_audio[static_cast<size_t>(kStrIdx)].num_frames() == single_sess.trimmed_source_audio.num_frames(),
                    "Extracted Strings stem matches trimmed audio length");
            require(single_sess.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].left == orig_drums.left &&
                        single_sess.stems_audio[static_cast<size_t>(stem::StemKind::Bass)].left == orig_bass.left,
                    "Single-stem extraction drops all other outputs and preserves existing stems bit-for-bit");
            require(single_sess.stem_duck_regions[static_cast<size_t>(stem::StemKind::Vocals)].size() == 1,
                    "Single-stem extraction preserves existing duck regions");
            require((single_sess.extracted_stem_mask & (1u << static_cast<int>(stem::StemKind::Sitar))) == 0,
                    "Other skipped stems remain un-extracted");

            // Also verify re-extracting a skipped native HTDemucs6 slot keeps all other stems bit-for-bit identical!
            constexpr int kPianoIdx = static_cast<int>(stem::StemKind::Piano);
            single_sess.extracted_stem_mask &= static_cast<uint16_t>(~(1u << kPianoIdx));
            single_sess.stems_audio[static_cast<size_t>(kPianoIdx)] = {};
            pipeline.extract_single_stem(single_sess, stem::StemKind::Piano);
            require((single_sess.extracted_stem_mask & (1u << kPianoIdx)) != 0,
                    "Single-stem HTDemucs6 extraction sets Piano bit");
            require(!single_sess.stems_audio[static_cast<size_t>(kPianoIdx)].empty(),
                    "Single-stem HTDemucs6 extraction populates Piano audio");
            require(single_sess.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].left == orig_drums.left,
                    "Single-stem HTDemucs6 extraction drops other 5 stems and leaves Drums untouched");
        }

        // 4. Test Karaoke & Acapella Mixdown Export (WAV 24 + FLAC 16)
        const auto karaoke_flac = tmp_dir / "karaoke.flac";
        loaded_bin.session.export_mixdown(karaoke_flac, stem::ExportPreset::Karaoke, stem::ExportFormat::Flac16);
        const auto karaoke_back = stem::load_audio_file(karaoke_flac, 44100);
        require(karaoke_back.num_frames() > 44100, "Karaoke FLAC export round-trips cleanly");

        // 5. Test AudioEngine real-time playback (normal, speed 0.8x + transpose +3st, A/B Original, Count-In)
        stem::AudioEngine engine(44100);
        engine.load_session(loaded_bin.session);

        // 5a. Regression test: seeking to exact fractional chord boundaries must NEVER land in the previous chord!
        {
            std::vector<stem::ChordEvent> bnd_chords;
            const double step = 60.0 / 119.93; // Non-integer sample count per beat (~22062.87 frames)
            for (int i = 0; i < 8; ++i) {
                stem::ChordEvent c;
                c.start_sec = i * step;
                c.end_sec   = (i + 1) * step;
                c.root_pc   = (i * 2) % 12;
                c.bass_pc   = c.root_pc;
                bnd_chords.push_back(c);
            }
            for (int i = 0; i < static_cast<int>(bnd_chords.size()); ++i) {
                engine.seek_seconds(bnd_chords[static_cast<size_t>(i)].start_sec);
                const double pos = engine.position_seconds();
                require(pos >= bnd_chords[static_cast<size_t>(i)].start_sec,
                        "AudioEngine::seek_seconds must not round down before chord start_sec");
                require(stem::find_chord_index_at(bnd_chords, pos) == i,
                        "Clicking chord i must always highlight chord i (never chord i-1)");
            }
            engine.seek_seconds(0.0);
        }

        engine.set_speed(0.80f);
        engine.set_transpose(3.0f, 0.0f);
        engine.play();
        std::vector<float> buf(4096 * 2, 0.0f);
        engine.render_frames(buf.data(), 4096);
        float peak = 0.0f;
        for (float v : buf) {
            require(std::isfinite(v), "AudioEngine produced non-finite sample");
            peak = std::max(peak, std::abs(v));
        }
        require(peak > 1e-4f && peak <= 1.0f, "AudioEngine speed+transpose renders clean finite audio");

        // 6. Test ImGui WorkstationUI headless frames across full-height Studio + Export Modal + all 18 Dark & Light themes
        //    AND assert ZERO unwanted vertical scroll overflow (ScrollMax.y == 0) + NoScrollWithMouse on every fixed chrome panel!
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(1600.0f, 960.0f);
        unsigned char* px = nullptr;
        int fw = 0, fh = 0;
        io.Fonts->GetTexDataAsRGBA32(&px, &fw, &fh);
        io.Fonts->SetTexID((ImTextureID)(uintptr_t)1);

        // Verify balanced catalog of both Dark and Light themes (>= 10 dark, >= 8 light)
        {
            int n_dark = 0, n_light = 0;
            for (const auto& pal : stem::daw_theme_catalog()) {
                require(pal.slug && pal.slug[0] != '\0' && pal.name && pal.name[0] != '\0', "Every theme has slug & name");
                require(stem::daw_theme_from_slug(pal.slug) == pal.id, "Theme slug round-trips cleanly");
                if (pal.is_light) ++n_light;
                else ++n_dark;
            }
            require(n_dark >= 10 && n_light >= 8, "Theme catalog provides rich Dark (>=10) and Light (>=8) themes");
        }

        // Helper: verify fixed chrome panels NEVER overflow vertically or accept mouse-wheel scroll!
        auto assert_fixed_panels_clean = [&](const char* ctx_label) {
            ImGuiContext* g = ImGui::GetCurrentContext();
            static const char* kFixedTokens[] = {
                "##StemRoot", "##StemWorkspaceBody", "##TopToolbar", "##LiveProgressBar", "##StatusBar",
                "##WelcomeHero", "##SettingsPagePanel", "##SettingsSidebar",
                "##BeatControls", "##BeatCanvasWrap",
                "##StudioTools", "##StemTracksArea",
            };
            for (int wi = 0; wi < g->Windows.Size; ++wi) {
                ImGuiWindow* w = g->Windows[wi];
                if (!w || !w->WasActive) continue;
                const std::string wn(w->Name);
                const size_t slash     = wn.rfind('/');
                const std::string leaf = (slash == std::string::npos) ? wn : wn.substr(slash + 1);
                if (leaf.rfind("##GpuPipelineProgressHUD", 0) == 0) {
                    throw std::runtime_error("Legacy blocking modal HUD should no longer appear!");
                }
                if (leaf.rfind("##BottomStudioRack", 0) == 0) {
                    throw std::runtime_error("Removed BottomStudioRack should no longer appear!");
                }
                for (const char* tok : kFixedTokens) {
                    if (leaf.rfind(tok, 0) == 0) {
                        if ((w->Flags & ImGuiWindowFlags_NoScrollWithMouse) == 0) {
                            throw std::runtime_error(std::string("Fixed panel missing NoScrollWithMouse [") + ctx_label + "]: " + wn);
                        }
                        if (w->ScrollMax.y > 0.5f || w->ScrollMax.x > 0.5f) {
                            throw std::runtime_error(std::string("Fixed panel overflows [") + ctx_label + "]: " + wn +
                                                     " ScrollMax=(" + std::to_string(w->ScrollMax.x) + ", " +
                                                     std::to_string(w->ScrollMax.y) + ")");
                        }
                    }
                }
                if (leaf.rfind("##StemRowsScroll", 0) == 0 && w->ScrollMax.x > 0.5f) {
                    throw std::runtime_error(std::string("Scrollable panel overflows horizontally [") + ctx_label +
                                             "]: " + wn + " ScrollMax.x=" + std::to_string(w->ScrollMax.x));
                }
            }
        };

        stem::WorkstationUI ui(engine, models_dir, 0, false);

        // 6a. Welcome Landing zero-overflow check at both 1280x720 (Steam Deck) and 1600x960
        for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
            io.DisplaySize = sz;
            for (int f = 0; f < 3; ++f) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                ui.render_frame();
                ImGui::Render();
            }
            assert_fixed_panels_clean("Welcome");
        }

        // 6b. Stage 1 Beat & Warp zero-overflow check (zoomed out & zoomed in with horizontal scrollbar!)
        {
            stem::StemProject beat_proj = loaded_bin;
            beat_proj.session.workflow_stage = stem::WorkflowStage::BeatSetup;
            ui.set_project(beat_proj);
            for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
                io.DisplaySize = sz;
                for (int f = 0; f < 3; ++f) {
                    io.DeltaTime = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    ui.render_frame();
                    ImGui::Render();
                }
                assert_fixed_panels_clean("Stage1_BeatSetup");
            }
        }

        // 6c. Full-Height Stage 2 Studio across ALL 18 themes, "All" on/off, zoomed in/out, and 1280x720 + 1600x960
        ui.set_project(loaded_bin, bin_path);
        for (int t = 0; t < stem::kNumDawThemes; ++t) {
            io.DisplaySize = (t % 3 == 0) ? ImVec2(1280.0f, 720.0f) : ImVec2(1600.0f, 960.0f);
            ui.set_theme(static_cast<stem::DawThemeId>(t), false);
            ui.project().ui.show_silent_stems   = (t % 2 == 1);
            ui.project().ui.timeline_px_per_sec = (t % 2 == 0) ? 140.0f : 380.0f; // Exercise both no-hscroll & active hscroll!
            for (int f = 0; f < 2; ++f) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                ui.render_frame();
                ImGui::Render();
            }
            require(ImGui::GetDrawData()->TotalVtxCount > 200, "Non-trivial ImGui geometry on every theme");
            assert_fixed_panels_clean(stem::daw_theme_catalog()[static_cast<size_t>(t)].slug);
        }
        // 6d. Live Non-Blocking Processing UI check: top progress strip + live Stage 1 & Stage 2 + Cancel rollback
        {
            stem::AudioEngine live_eng(44100);
            stem::WorkstationUI live_ui(live_eng, models_dir, 0, false);

            // Live Beat Analysis (Stage 1) with zero-overflow ##LiveProgressBar at 1280x720
            io.DisplaySize = ImVec2(1280.0f, 720.0f);
            // Warm up 1 frame at the new DisplaySize so ImGui updates cached ContentSize after 1600x960 -> 1280x720 resize
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            live_ui.render_frame();
            ImGui::Render();

            live_ui.start_open_audio_async(clip_path);
            bool saw_busy_beat_frame  = false;
            bool saw_live_beat_stage1 = false;
            int  busy_beat_frames     = 0;
            while (live_ui.is_busy()) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                live_ui.render_frame();
                ImGui::Render();
                if (live_ui.is_busy()) {
                    saw_busy_beat_frame = true;
                    ++busy_beat_frames;
                    if (busy_beat_frames >= 2) {
                        assert_fixed_panels_clean("LiveBeatScan_1280x720");
                    }
                    if (live_ui.active_view_stage() == stem::WorkflowStage::BeatSetup) {
                        saw_live_beat_stage1 = true;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            // Drain frames to adopt completed_session_ and settle layout
            for (int f = 0; f < 2; ++f) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                live_ui.render_frame();
                ImGui::Render();
            }
            assert_fixed_panels_clean("PostLiveBeatScan");
            require(saw_busy_beat_frame, "Rendered at least one live beat-analysis progress frame");
            require(saw_live_beat_stage1 || live_ui.active_view_stage() == stem::WorkflowStage::BeatSetup,
                    "Live beat analysis displays Stage 1 waveform directly without modal");
            require(live_ui.active_view_stage() == stem::WorkflowStage::BeatSetup, "Completed beat analysis stays in BeatSetup");

            // Live Stem Extraction (Stage 2) immediately shows Studio track list + zero-overflow top strip, and Cancel rolls back cleanly!
            const double saved_bpm = live_ui.project().session.source_beat_grid.median_bpm;
            io.DisplaySize = ImVec2(1600.0f, 960.0f);
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            live_ui.render_frame();
            ImGui::Render();

            live_ui.start_separate_stems_async();
            require(live_ui.active_view_stage() == stem::WorkflowStage::Studio,
                    "Clicking Decompose immediately switches to Stage 2 Studio track list (no modal!)");
            bool saw_busy_sep_frame = false;
            for (int f = 0; f < 6 && live_ui.is_busy(); ++f) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                live_ui.render_frame();
                ImGui::Render();
                if (live_ui.is_busy()) {
                    saw_busy_sep_frame = true;
                    if (f >= 1) {
                        assert_fixed_panels_clean("LiveStemExtract_1600x960");
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            require(saw_busy_sep_frame, "Rendered live Studio extraction frames with docked ##LiveProgressBar");
            live_ui.cancel_active_job();
            live_ui.wait_for_worker();
            for (int f = 0; f < 2; ++f) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                live_ui.render_frame();
                ImGui::Render();
            }
            assert_fixed_panels_clean("PostCancelSeparateRollback");
            require(live_ui.active_view_stage() == stem::WorkflowStage::BeatSetup,
                    "Cancelling live stem extraction cleanly rolls back to Stage 1 BeatSetup");
            require(std::abs(live_ui.project().session.source_beat_grid.median_bpm - saved_bpm) < 1e-3,
                    "Cancel rollback preserves original Stage 1 beat grid");
        }
        io.DisplaySize = ImVec2(1600.0f, 960.0f);

        // 7. Test Last-State Persistence & Restore across simulated app restarts (Stage 1 + Stage 2 + deleted source)
        const auto state_dir = tmp_dir / "app_state";
        {
            // 7a. Stage 1 (BeatSetup) accidental close -> reopen restores pivots, trim, playhead, metronome, zoom, scroll, window
            auto s1_session = pipeline.analyze_audio_file(clip_path);
            s1_session.song_start_sec = 0.25;
            s1_session.song_end_sec   = std::max(1.25, s1_session.duration_sec - 0.25);
            if (!s1_session.source_beat_grid.bar_pivots.empty()) {
                s1_session.source_beat_grid.bar_pivots[0].bpm = 123.45;
            }
            stem::StemProject s1_proj;
            s1_proj.session = s1_session;

            stem::AudioEngine eng_a(44100);
            stem::WorkstationUI ui_a(eng_a, models_dir, 0, false);
            ui_a.enable_state_persistence(state_dir);
            ui_a.set_project(s1_proj);
            eng_a.set_metronome(true);
            eng_a.seek_seconds(0.85);
            ui_a.project().ui.metronome_volume = 1.65f;
            stem::AppWindowState win_a{120, 80, 1440, 860, true, false};
            ui_a.save_last_state(&win_a, true);

            // Reopen in fresh instance
            auto win_restored = stem::load_last_window_state(state_dir);
            require(win_restored.has_value() && win_restored->width == 1440 && win_restored->height == 860 &&
                        win_restored->x == 120 && win_restored->y == 80 && win_restored->has_pos,
                    "Window geometry restored cleanly");

            stem::AudioEngine eng_b(44100);
            stem::WorkstationUI ui_b(eng_b, models_dir, 0, false);
            ui_b.enable_state_persistence(state_dir);
            require(ui_b.restore_last_state(true), "Stage 1 last state restored");
            require(ui_b.active_view_stage() == stem::WorkflowStage::BeatSetup, "Restored Stage 1 view");
            require(std::abs(ui_b.project().session.song_start_sec - 0.25) < 1e-4, "Restored START trim marker");
            if (!ui_b.project().session.source_beat_grid.bar_pivots.empty()) {
                require(std::abs(ui_b.project().session.source_beat_grid.bar_pivots[0].bpm - 123.45) < 1e-3,
                        "Restored Stage 1 edited pivot BPM");
            }
            require(eng_b.metronome_enabled(), "Restored metronome enabled state");
            require(std::abs(eng_b.position_seconds() - 0.85) < 0.02, "Restored Stage 1 playhead");
            require(!ui_b.project().session.source_audio.empty(), "Restored Stage 1 source audio from disk");
        }
        {
            // 7b. Stage 2 (Studio) full session + Pan/EQ/Duck/Loop/Capo/Tuning + missing original file resilience
            auto s2_proj = loaded_bin;
            s2_proj.session.source_path = tmp_dir / "deleted_original_file_that_no_longer_exists.mp3";
            s2_proj.session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].pan = -0.45f;
            s2_proj.ui.loop_enabled        = true;
            s2_proj.ui.loop_start_sec      = 0.5;
            s2_proj.ui.loop_end_sec        = 2.0;
            s2_proj.ui.timeline_px_per_sec = 175.0f;
            s2_proj.ui.selected_stem       = stem::StemKind::Bass;

            stem::AudioEngine eng_a(44100);
            stem::WorkstationUI ui_a(eng_a, models_dir, 0, false);
            ui_a.enable_state_persistence(state_dir);
            ui_a.set_project(s2_proj, bin_path, true);
            ui_a.set_timeline_scroll(0.45f);
            eng_a.seek_seconds(1.25);
            stem::AppWindowState win_max{0, 0, 1600, 960, false, true};
            ui_a.save_last_state(&win_max, true);

            // Reopen in brand new AudioEngine + WorkstationUI
            stem::AudioEngine eng_b(44100);
            stem::WorkstationUI ui_b(eng_b, models_dir, 0, false);
            ui_b.enable_state_persistence(state_dir);
            require(ui_b.restore_last_state(true), "Stage 2 last state restored even with missing source_path");
            require(ui_b.active_view_stage() == stem::WorkflowStage::Studio, "Restored Stage 2 Studio view");
            require(ui_b.project().ui.selected_stem == stem::StemKind::Bass, "Restored selected stem");
            require(std::abs(ui_b.project().ui.timeline_px_per_sec - 175.0f) < 1e-3f, "Restored exact zoom");
            require(std::abs(ui_b.project().ui.timeline_scroll_s - 0.45f) < 1e-3f, "Restored exact scroll");
            require(ui_b.project().ui.loop_enabled && eng_b.loop_enabled(), "Restored loop state");
            require(std::abs(eng_b.position_seconds() - 1.25) < 0.02, "Restored Stage 2 playhead");
            require(std::abs(ui_b.project().session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].pan - (-0.45f)) < 1e-4f,
                    "Restored stem pan");
            require(!ui_b.project().session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(),
                    "Restored separated Drums stem from audio cache");
            require(ui_b.project().session.used_separator_kind == stem::SeparatorKind::HTDemucs6 &&
                        ui_b.project().session.extracted_stem_mask == kExpectedHt6Mask,
                    "Restored used_separator_kind and extracted_stem_mask from last_state.json");

            // Render a frame on restored UI to ensure zero ImGui/cache glitches
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui_b.render_frame();
            ImGui::Render();
            require(ImGui::GetDrawData()->TotalVtxCount > 200, "Restored Studio UI renders cleanly");

            // 7b2. Async startup restore: returns immediately, renders loading UI on Frame 1, and finishes cleanly
            stem::AudioEngine eng_async(44100);
            stem::WorkstationUI ui_async(eng_async, models_dir, 0, false);
            ui_async.enable_state_persistence(state_dir);
            require(ui_async.start_restore_last_state_async(true), "Async startup restore must launch in background");
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui_async.render_frame();
            ImGui::Render();
            require(ImGui::GetDrawData()->TotalVtxCount > 100, "Startup loading frame renders visible progress UI");
            ui_async.wait_for_worker();
            require(ui_async.active_view_stage() == stem::WorkflowStage::Studio, "Async restore lands in Studio view");
            require(ui_async.project().ui.selected_stem == stem::StemKind::Bass, "Async restore preserves selected stem");
            require(std::abs(ui_async.project().ui.timeline_px_per_sec - 175.0f) < 1e-3f, "Async restore preserves zoom");
            require(std::abs(eng_async.position_seconds() - 1.25) < 0.02, "Async restore preserves playhead");
            require(!ui_async.project().session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(),
                    "Async restore loads separated Drums stem");

            // 7b3. Closing the app while startup restore is still running must NOT wipe saved session on disk!
            stem::AudioEngine eng_abort(44100);
            stem::WorkstationUI ui_abort(eng_abort, models_dir, 0, false);
            ui_abort.enable_state_persistence(state_dir);
            require(ui_abort.start_restore_last_state_async(true), "Async restore starts before simulated immediate close");
            ui_abort.cancel_active_job();
            ui_abort.shutdown_gracefully();
            ui_abort.save_last_state(&win_max, true);
            const auto after_abort = stem::load_last_state(state_dir, false);
            require(after_abort.has_value() && after_abort->has_session,
                    "Closing mid-restore must preserve existing saved session in last_state.json");
        }
        {
            // 7c. Stage 1 graceful fallback when original audio file was deleted and no source.bin cache exists
            const auto missing_dir = tmp_dir / "missing_src_state";
            stem::LastSessionState bad_state;
            bad_state.has_session                     = true;
            bad_state.project.session.workflow_stage  = stem::WorkflowStage::BeatSetup;
            bad_state.project.session.source_path     = tmp_dir / "does_not_exist.wav";
            bad_state.project.ui.view_stage           = stem::WorkflowStage::BeatSetup;
            stem::write_last_state_json_atomic(missing_dir, stem::serialize_last_state_json_string(bad_state));

            stem::AudioEngine eng_c(44100);
            stem::WorkstationUI ui_c(eng_c, models_dir, 0, false);
            ui_c.enable_state_persistence(missing_dir);
            require(!ui_c.restore_last_state(true), "Deleted Stage 1 source falls back gracefully to Empty");
            require(ui_c.active_view_stage() == stem::WorkflowStage::Empty, "Fallback view stage is Empty");

            // Render Empty Landing UI with yt-dlp disabled & enabled to verify both YouTube Download button states
            ui_c.refresh_yt_dlp_status("/nonexistent/path/yt-dlp");
            require(!ui_c.yt_dlp_status().available, "Unavailable yt-dlp disables YouTube Download button");
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui_c.render_frame();
            ImGui::Render();
            require(ImGui::GetDrawData()->TotalVtxCount > 150, "Empty Landing with disabled YouTube Download renders cleanly");
        }

        // 8. Test Automatic Per-Song Backups (`~/.stem/<song_name>`) & "Open recent..." Library
        {
            const auto backup_root = tmp_dir / "dot_stem_backups";
            const auto src_dir_a   = tmp_dir / "ext_album_a";
            const auto src_dir_b   = tmp_dir / "ext_album_b";
            std::filesystem::create_directories(src_dir_a);
            std::filesystem::create_directories(src_dir_b);

            // 8a. Filename sanitization & collision resolution
            require(stem::sanitize_song_backup_name("  Artist / Track: *Live* ?  ") == "Artist _ Track_ _Live_ _",
                    "Sanitizes unsafe filesystem characters cleanly");
            require(stem::sanitize_song_backup_name("...") == "untitled_song", "Empty/dot-only name falls back safely");

            const auto song_a_path = src_dir_a / "Neon Synth Jam.wav";
            const auto song_b_path = src_dir_b / "Neon Synth Jam.wav"; // Same basename, different folder!
            std::filesystem::copy_file(clip_path, song_a_path, std::filesystem::copy_options::overwrite_existing);
            std::filesystem::copy_file(clip_path, song_b_path, std::filesystem::copy_options::overwrite_existing);

            stem::AudioEngine bk_eng(44100);
            stem::WorkstationUI bk_ui(bk_eng, models_dir, 0, false);
            bk_ui.enable_song_backup(backup_root);

            // Open Song A -> Stage 1 Beat Analysis should auto-backup source copy + session.json
            bk_ui.start_open_audio_async(song_a_path);
            bk_ui.wait_for_worker();
            bk_ui.wait_for_song_backup_writer();
            const auto song_a_bk_dir = backup_root / "Neon Synth Jam";
            require(bk_ui.active_song_backup_dir() == song_a_bk_dir, "Active backup dir matches ~/.stem/<song_name>");
            require(std::filesystem::is_regular_file(song_a_bk_dir / "Neon Synth Jam.wav"),
                    "Source audio automatically copied into ~/.stem/<song_name>");
            require(std::filesystem::is_regular_file(song_a_bk_dir / "session.json"),
                    "Session metadata automatically saved into ~/.stem/<song_name>/session.json");

            // Separate Stems on Song A -> should auto-backup extracted stem WAVs + source_mix.wav + chords.md!
            bk_ui.start_separate_stems_async();
            bk_ui.wait_for_worker();
            bk_ui.wait_for_song_backup_writer();
            require(std::filesystem::is_regular_file(song_a_bk_dir / "stems" / "source_mix.wav"),
                    "Trimmed source_mix.wav backed up under stems/");
            require(std::filesystem::is_regular_file(song_a_bk_dir / "stems" / "00_drums.wav") &&
                        std::filesystem::is_regular_file(song_a_bk_dir / "stems" / "01_bass.wav"),
                    "Extracted stem WAVs backed up under stems/");
            require(std::filesystem::is_regular_file(song_a_bk_dir / "chords.md"),
                    "Chord sheet chords.md backed up alongside stems");

            // Make studio edits (mixer gain, capo, tuning, duck) and flush metadata
            bk_ui.project().session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].gain = 1.42f;
            bk_ui.project().ui.guitar_capo_fret                                                 = 2;
            bk_ui.project().ui.guitar_tuning                                                    = 3; // Drop D
            bk_ui.project().session.stem_duck_regions[static_cast<size_t>(stem::StemKind::Vocals)].push_back(
                stem::DuckRegion{0.4, 1.2, -24.0f, 30.0f});
            bk_ui.save_last_state(nullptr, true);

            // Same-basename distinct file from Album B must get disambiguated folder `Neon Synth Jam_2`!
            const auto resolved_b = stem::resolve_song_backup_dir(backup_root, song_b_path);
            require(resolved_b == backup_root / "Neon Synth Jam_2",
                    "Distinct song with duplicate filename gets disambiguated folder");
            // Re-resolving original Song A reuses `Neon Synth Jam`!
            require(stem::resolve_song_backup_dir(backup_root, song_a_path) == song_a_bk_dir,
                    "Same source file reuses its existing backup folder");

            // Open Song B (Stage 1 only) so we have 2 entries in Open Recent
            bk_ui.start_open_audio_async(song_b_path);
            bk_ui.wait_for_worker();
            bk_ui.wait_for_song_backup_writer();
            bk_ui.refresh_recent_song_backups();
            const auto& recs = bk_ui.recent_song_backups();
            require(recs.size() == 2, "Recent backups lists both processed songs from ~/.stem");

            // Delete original external Song A file completely — backup MUST still restore full audio + stems + edits!
            std::filesystem::remove(song_a_path);
            require(!std::filesystem::exists(song_a_path), "Original external Song A file deleted");

            bk_ui.start_open_recent_backup_async(song_a_bk_dir);
            bk_ui.wait_for_worker();
            require(bk_ui.active_view_stage() == stem::WorkflowStage::Studio,
                    "Opening recent backup restores Studio stage directly without re-separating");
            require(!bk_ui.project().session.source_audio.empty(),
                    "Opening recent backup restores full source audio from backup copy even after original deleted");
            require(!bk_ui.project().session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(),
                    "Opening recent backup restores separated stems");
            require(std::abs(bk_ui.project().session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].gain - 1.42f) < 1e-3f,
                    "Opening recent backup restores mixer gain");
            require(bk_ui.project().ui.guitar_capo_fret == 2 && bk_ui.project().ui.guitar_tuning == 3,
                    "Opening recent backup restores capo & guitar tuning");
            require(bk_ui.project().session.stem_duck_regions[static_cast<size_t>(stem::StemKind::Vocals)].size() == 1,
                    "Opening recent backup restores duck regions");

            // Render frames at both 1280x720 and 1600x960 to verify TopToolbar with Open Recent button has ZERO overflow!
            for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
                io.DisplaySize = sz;
                for (int f = 0; f < 3; ++f) {
                    io.DeltaTime = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    bk_ui.render_frame();
                    ImGui::Render();
                }
                assert_fixed_panels_clean("WithOpenRecentToolbar");
            }
        }

        // 8b. Auto-apply suggested guitar capo or tuning once >= 8 chords OR >= 50% of song is processed
        {
            auto make_chord_ev = [](int root_pc, const char* qual, double t0, double t1) {
                stem::ChordEvent c;
                c.root_pc   = root_pc;
                c.bass_pc   = root_pc;
                c.quality   = qual;
                c.start_sec = t0;
                c.end_sec   = t1;
                return c;
            };

            // (a) Bb Major progression (suggests Standard + Capo 3):
            //     4 chords at 25% progress -> must NOT trigger yet; 8 chords at 30% -> MUST trigger Capo 3!
            {
                stem::AudioEngine ag_eng(44100);
                stem::WorkstationUI ag_ui(ag_eng, models_dir, 0, false);
                stem::StemProject p;
                p.session.workflow_stage = stem::WorkflowStage::Studio;
                p.session.duration_sec   = 60.0;
                p.session.harmony.analyzed     = true;
                p.session.harmony.key.tonic_pc = 10; // Bb
                p.session.harmony.key.mode     = stem::ScaleMode::Ionian;
                for (int i = 0; i < 4; ++i) {
                    static constexpr int kRoots[4] = {10, 5, 7, 3};
                    static const char*   kQuals[4] = {"", "", "m", ""};
                    p.session.harmony.chords.push_back(make_chord_ev(kRoots[i], kQuals[i], i * 2.0, (i + 1) * 2.0));
                }
                ag_ui.set_project(p, {}, false);
                require(!ag_ui.maybe_auto_apply_guitar_setup(false, 0.25),
                        "Auto guitar setup must wait when < 8 chords and < 50% of song processed");
                require(ag_ui.project().ui.guitar_capo_fret == 0 && ag_ui.project().ui.guitar_tuning == 0,
                        "Capo & tuning stay at default before threshold is met");

                // Add 4 more chords (total 8 chords at 27% processed) -> triggers immediately!
                for (int i = 4; i < 8; ++i) {
                    static constexpr int kRoots[4] = {10, 5, 7, 3};
                    static const char*   kQuals[4] = {"", "", "m", ""};
                    p.session.harmony.chords.push_back(make_chord_ev(kRoots[i % 4], kQuals[i % 4], i * 2.0, (i + 1) * 2.0));
                }
                ag_ui.set_project(p, {}, false);
                std::string note;
                require(ag_ui.maybe_auto_apply_guitar_setup(false, 0.27, &note),
                        "Auto guitar setup triggers immediately once >= 8 chords are analyzed");
                require(ag_ui.project().ui.guitar_capo_fret == 3 &&
                            ag_ui.project().ui.guitar_tuning == static_cast<int>(stem::GuitarTuning::Standard),
                        "Bb Major auto-switches to Standard + Capo 3");
            }

            // (b) F# Major / Eb Minor progression (4 chords < 8, but >= 50% processed -> auto-switches to Eb Standard!)
            {
                stem::AudioEngine ag_eng(44100);
                stem::WorkstationUI ag_ui(ag_eng, models_dir, 0, false);
                stem::StemProject p;
                p.session.workflow_stage = stem::WorkflowStage::Studio;
                p.session.duration_sec   = 32.0;
                p.session.harmony.analyzed     = true;
                p.session.harmony.key.tonic_pc = 6; // F#
                p.session.harmony.key.mode     = stem::ScaleMode::Ionian;
                p.session.harmony.chords = {
                    make_chord_ev(6,  "",  0.0,  4.0),
                    make_chord_ev(1,  "",  4.0,  8.0),
                    make_chord_ev(3,  "m", 8.0, 12.0),
                    make_chord_ev(11, "", 12.0, 16.0),
                };
                ag_ui.set_project(p, {}, false);
                require(ag_ui.maybe_auto_apply_guitar_setup(false, 0.50),
                        "Auto guitar setup triggers at >= 50% processed even when chord count < 8");
                require(ag_ui.project().ui.guitar_tuning == static_cast<int>(stem::GuitarTuning::HalfStepDown) &&
                            ag_ui.project().ui.guitar_capo_fret == 0,
                        "F#-C#-D#m-B auto-switches to Eb Standard (Capo 0)");
            }
        }

        // 9. Test First-Run Setup & AI Model Manager: colocated models_catalog.json, prerequisites, install & delete
        {
            // 9a. Verify models_catalog.json is copied right next to the compiled binary (no external .py required!)
            const auto colocated_catalog = stem::current_executable_dir() / "models_catalog.json";
            require(std::filesystem::is_regular_file(colocated_catalog),
                    "models_catalog.json must be copied next to the final binary");
            require(stem::find_models_catalog_file({}, {}) == std::filesystem::weakly_canonical(colocated_catalog),
                    "find_models_catalog_file() prefers models_catalog.json right next to the binary");

            // 9b. Missing models + Python NOT available -> Setup screen auto-opens with clear Python prerequisite error (0 overflow!)
            const auto empty_models_dir = tmp_dir / "empty_models_first_run";
            std::filesystem::create_directories(empty_models_dir);
            {
                stem::AudioEngine no_py_eng(44100);
                stem::WorkstationUI no_py_ui(no_py_eng, empty_models_dir, 0, false);
                const bool ready = no_py_ui.check_and_bootstrap_models_on_startup(
                    "/nonexistent/python3", colocated_catalog, /*allow_system_python=*/false);
                require(!ready, "First-run check returns false when required models are missing");
                require(no_py_ui.is_setup_screen_open(), "First-run Setup screen opens automatically when models are missing");
                require(!no_py_ui.is_busy(), "Must not start download when Python is unavailable");
                require(!no_py_ui.model_setup_status().python.available, "Python correctly reported unavailable");
                require(no_py_ui.model_setup_error().find("Python") != std::string::npos,
                        "Missing-Python error message clearly tells the user Python is unavailable");

                for (auto theme_id : {stem::DawThemeId::MidnightStudio, stem::DawThemeId::NordicFrost}) {
                    no_py_ui.set_theme(theme_id, false);
                    for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
                        io.DisplaySize = sz;
                        for (int f = 0; f < 3; ++f) {
                            io.DeltaTime = 1.0f / 60.0f;
                            ImGui::NewFrame();
                            no_py_ui.render_frame();
                            ImGui::Render();
                        }
                        require(ImGui::GetDrawData()->TotalVtxCount > 200, "Setup screen renders cleanly with missing Python");
                        assert_fixed_panels_clean("FirstRunSetupMissingPython");
                    }
                }
                no_py_ui.set_theme(stem::DawThemeId::MidnightStudio, false);
            }

            // 9c. Missing models + Python available + local file:// catalog -> Setup screen -> Install Required -> Delete!
            const auto py = stem::detect_python_for_models();
            require(py.ready(), "System Python 3.8+ detected for Setup UI installation test");

            const auto mock_ckpt_dir = tmp_dir / "setup_ui_mock_ckpts";
            std::filesystem::create_directories(mock_ckpt_dir);
            const auto gen_mock_py = tmp_dir / "gen_setup_ui_mock.py";
            {
                std::ofstream ofs(gen_mock_py);
                ofs << "import collections, fractions, io, pickle, struct, sys, types, zipfile\n"
                    << "from pathlib import Path\n"
                    << "out = Path(sys.argv[1])\n"
                    << "tm = types.ModuleType('torch'); tu = types.ModuleType('torch._utils')\n"
                    << "class FloatStorage: pass\n"
                    << "FloatStorage.__module__ = 'torch'\n"
                    << "def _rebuild_tensor_v2(st, o, s, sr, rg, h): return (st, o, s, sr)\n"
                    << "_rebuild_tensor_v2.__module__ = 'torch._utils'\n"
                    << "tm.FloatStorage = FloatStorage; tu._rebuild_tensor_v2 = _rebuild_tensor_v2\n"
                    << "sys.modules['torch'] = tm; sys.modules['torch._utils'] = tu\n"
                    << "class S:\n"
                    << "  def __init__(self, k, v): self.k=k; self.v=v\n"
                    << "class T:\n"
                    << "  def __init__(self, st, sh):\n"
                    << "    self.st=st; self.sh=tuple(sh); s=[]; a=1\n"
                    << "    for d in reversed(sh): s.append(a); a*=d\n"
                    << "    self.sr=tuple(reversed(s))\n"
                    << "  def __reduce_ex__(self, p): return (_rebuild_tensor_v2, (self.st, 0, self.sh, self.sr, False, collections.OrderedDict()))\n"
                    << "def save(p, obj, sts):\n"
                    << "  b = io.BytesIO()\n"
                    << "  class P(pickle.Pickler):\n"
                    << "    def persistent_id(self, o): return ('storage', FloatStorage, o.k, 'cpu', len(o.v)) if isinstance(o, S) else None\n"
                    << "  P(b, protocol=2).dump(obj)\n"
                    << "  with zipfile.ZipFile(p, 'w') as z:\n"
                    << "    z.writestr('a/data.pkl', b.getvalue())\n"
                    << "    for st in sts: z.writestr(f'a/data/{st.k}', struct.pack(f'<{len(st.v)}f', *st.v))\n"
                    << "s0 = S('0', [0.1]*256); save(out/'bt.ckpt', {'hyper_parameters':{'transformer_dim':32,'n_heads':4}, 'model':{'w': T(s0, [8,32])}}, [s0])\n"
                    << "s1 = S('0', [0.2]*256); save(out/'ht.th', {'kwargs':{'samplerate':44100,'nfft':256,'segment':fractions.Fraction(39,5),'depth':2,'channels':8,'t_layers':1,'t_heads':4,'sources':['drums','bass','other','vocals','guitar','piano']}, 'state':{'w': T(s1, [8,32])}}, [s1])\n";
            }
            const std::string mk_cmd = "\"" + py.executable_path.string() + "\" \"" + gen_mock_py.string() + "\" \"" + mock_ckpt_dir.string() + "\"";
            require(std::system(mk_cmd.c_str()) == 0, "Created synthetic checkpoints for Setup UI test");

            auto file_url = [](const std::filesystem::path& p) {
                std::string s = p.generic_string();
                if (!s.empty() && s[0] != '/') s = "/" + s;
                return "file://" + s;
            };
            const auto test_cat = tmp_dir / "setup_ui_catalog.json";
            {
                std::ofstream ofs(test_cat);
                ofs << "{\n"
                    << "  \"schema_version\": 1,\n"
                    << "  \"models\": [\n"
                    << "    {\"id\":\"beat_this\",\"manifest_role\":\"beat_tracker\",\"name\":\"CPJKU BeatThis!\",\"description\":\"Beat tracker\",\"license\":\"MIT\",\"converter\":\"beat_this\",\"required\":true,\"default_quant\":\"f16\",\"supported_quants\":[\"f16\"],\"gguf_template\":\"beat-this-final0-{quant}.gguf\",\"approx_download_mib\":77,\"approx_gguf_mib\":{\"f16\":39},\"files\":[{\"role\":\"checkpoint\",\"filename\":\"bt.ckpt\",\"url\":\"" << file_url(mock_ckpt_dir / "bt.ckpt") << "\"}]},\n"
                    << "    {\"id\":\"htdemucs\",\"manifest_role\":\"fast_separator\",\"name\":\"Meta HTDemucs 6-Stem\",\"description\":\"6-stem separator\",\"license\":\"MIT\",\"converter\":\"htdemucs\",\"required\":true,\"default_quant\":\"f16\",\"supported_quants\":[\"f16\"],\"gguf_template\":\"htdemucs-6s-{quant}.gguf\",\"approx_download_mib\":52,\"approx_gguf_mib\":{\"f16\":59},\"files\":[{\"role\":\"checkpoint\",\"filename\":\"ht.th\",\"url\":\"" << file_url(mock_ckpt_dir / "ht.th") << "\"}]}\n"
                    << "  ]\n"
                    << "}\n";
            }

            {
                const auto boot_models_dir = tmp_dir / "bootstrapped_models";
                stem::AudioEngine boot_eng(44100);
                stem::WorkstationUI boot_ui(boot_eng, boot_models_dir, 0, false);

                const bool ready = boot_ui.check_and_bootstrap_models_on_startup({}, test_cat, true);
                require(!ready, "First-run check opens Setup screen when target models dir is empty");
                require(boot_ui.is_setup_screen_open(), "Setup screen stays open when required models are missing");
                require(boot_ui.model_setup_status().python.ready(), "Detects stock Python 3 runtime cleanly");

                io.DisplaySize = ImVec2(1280.0f, 720.0f);
                for (int f = 0; f < 3; ++f) {
                    io.DeltaTime = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    boot_ui.render_frame();
                    ImGui::Render();
                }
                assert_fixed_panels_clean("FirstRunSetupIdle");

                // Trigger 1-click Install Required Models in background
                boot_ui.start_install_models_async();
                require(boot_ui.is_busy(), "Starts background download + C++ GGUF conversion");

                while (boot_ui.is_busy()) {
                    io.DeltaTime = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    boot_ui.render_frame();
                    ImGui::Render();
                    assert_fixed_panels_clean("FirstRunSetupDownloading");
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                boot_ui.wait_for_worker();
                for (int f = 0; f < 3; ++f) {
                    io.DeltaTime = 1.0f / 60.0f;
                    ImGui::NewFrame();
                    boot_ui.render_frame();
                    ImGui::Render();
                }
                assert_fixed_panels_clean("PostFirstRunInstallReady");
                require(boot_ui.model_setup_status().models_ready, "Marks models_ready once required models are installed");
                require(std::filesystem::is_regular_file(boot_models_dir / "manifest.json"),
                        "Native model manager wrote manifest.json");
                require(std::filesystem::is_regular_file(boot_models_dir / "beat-this-final0-f16.gguf"),
                        "Native C++ converter wrote beat-this-final0-f16.gguf");
                require(std::filesystem::is_regular_file(boot_models_dir / "htdemucs-6s-f16.gguf"),
                        "Native C++ converter wrote htdemucs-6s-f16.gguf");
                require(boot_ui.model_setup_error().empty(), "No error after successful installation");

                // Close Setup screen now that required models are installed, then re-open and delete one model
                boot_ui.close_setup_screen();
                require(!boot_ui.is_setup_screen_open(), "Setup screen closes cleanly once required models are ready");
                boot_ui.open_setup_screen();
                require(boot_ui.delete_installed_model("htdemucs"), "Deleting installed model from Setup UI succeeds");
                require(!boot_ui.model_setup_status().models_ready && boot_ui.is_setup_screen_open(),
                        "Deleting a required model updates models_ready=false and keeps Setup open");
            }
        }

        // 10. Test Synthesized Chords Audio Track Live Playback (Muted by Default, Unmute Audition)
        {
            const int sr = 44100;
            stem::StemProject ch_proj = loaded_bin;
            ch_proj.session.harmony.analyzed = true;
            ch_proj.session.harmony.key      = {0, stem::ScaleMode::Ionian, 0.95f, 0.0f, false};
            ch_proj.session.harmony.chords   = {
                {0.0, 2.0, 0, "", 0, 0.95f, false},
                {2.0, 4.0, 7, "", 7, 0.95f, false},
            };
            ch_proj.session.chords_synth_audio = {};
            ch_proj.session.chords_mixer       = stem::ChordTrackMixerState{};
            ch_proj.session.master.speed               = 1.0f;
            ch_proj.session.master.transpose_semitones = 0.0f;
            ch_proj.session.master.ab_original_mix     = false;

            stem::AudioEngine ch_eng(sr);
            stem::WorkstationUI ch_ui(ch_eng, models_dir, 0, true);
            ch_ui.set_project(ch_proj, bin_path);
            require(ch_ui.project().session.chords_mixer.mute, "Chords track starts muted by default in Studio session");

            for (auto& mx : ch_ui.project().session.track_mixer) mx.mute = true;
            ch_eng.sync_track_mixers(ch_ui.project().session.track_mixer);
            ch_eng.sync_chords_mixer(ch_ui.project().session.chords_mixer);
            ch_eng.seek_seconds(0.2);
            ch_eng.play();

            std::vector<float> lr_buf(2048 * 2, 0.0f);
            ch_eng.render_frames(lr_buf.data(), 2048);
            float pk_muted = 0.0f;
            for (float v : lr_buf) pk_muted = std::max(pk_muted, std::abs(v));
            require(pk_muted < 1e-5f, "Default-muted Chords track outputs silence when all stems are muted");

            ch_ui.project().session.chords_mixer.mute = false;
            ch_eng.sync_chords_mixer(ch_ui.project().session.chords_mixer);
            ch_eng.render_frames(lr_buf.data(), 2048);
            float pk_unmuted = 0.0f;
            for (float v : lr_buf) pk_unmuted = std::max(pk_unmuted, std::abs(v));
            require(pk_unmuted > 0.01f && ch_eng.chords_meter_level() > 0.01f,
                    "Unmuted Chords track plays audible sine/triangle chord waveform through AudioEngine");
            ch_eng.pause();
        }

        // 11. Test Relocated Export Modal Dialog: Whole Song & Loop Export to MP3/WAV + Chord Chart .md + Zero UI Overflow
        {
            const auto exp_ui_dir = tmp_dir / "studio_export_ui";
            std::filesystem::create_directories(exp_ui_dir);

            stem::AudioEngine exp_eng(44100);
            stem::WorkstationUI exp_ui(exp_eng, models_dir, 0, true);
            exp_ui.set_project(loaded_bin, bin_path);
            require(exp_ui.export_preset() == stem::ExportPreset::CustomMix,
                    "Export modal defaults to Custom Studio Mix (respects per-track Mute/Solo/Pan/EQ/Duck)");

            // Configure Loop [0.5s .. 2.0s] + Solo Bass + Hard Right Pan (+1.0)
            exp_ui.project().ui.loop_enabled   = true;
            exp_ui.project().ui.loop_start_sec = 0.5;
            exp_ui.project().ui.loop_end_sec   = 2.0;
            const size_t i_bass = static_cast<size_t>(stem::StemKind::Bass);
            exp_ui.project().session.track_mixer[i_bass].solo = true;
            exp_ui.project().session.track_mixer[i_bass].pan  = 1.0f; // Hard Right!

            // Open Export Modal and render across WholeSong/Loop & MP3/WAV at both 1280x720 and 1600x960!
            exp_ui.open_export_modal();
            for (auto range : {stem::ExportRange::WholeSong, stem::ExportRange::Loop}) {
                exp_ui.set_export_range(range);
                for (auto fmt : {stem::ExportFormat::Mp3_320, stem::ExportFormat::Wav24}) {
                    exp_ui.set_export_format(fmt);
                    for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
                        io.DisplaySize = sz;
                        for (int f = 0; f < 3; ++f) {
                            io.DeltaTime = 1.0f / 60.0f;
                            ImGui::NewFrame();
                            exp_ui.render_frame();
                            ImGui::Render();
                        }
                        require(exp_ui.is_export_modal_open(), "Export modal popup stays open and renders cleanly");
                        assert_fixed_panels_clean(range == stem::ExportRange::Loop ? "ExportModalLoop" : "ExportModalWhole");
                    }
                }
            }

            // Suggested filename reflects Loop + Format extension
            exp_ui.set_export_range(stem::ExportRange::Loop);
            exp_ui.set_export_format(stem::ExportFormat::Mp3_320);
            require(exp_ui.suggested_export_filename().find("_loop.mp3") != std::string::npos,
                    "Suggested export filename uses _loop.mp3 for Loop MP3 export");

            // Export Loop to MP3 (no extension -> auto-appends .mp3!) and Whole Song to WAV!
            const auto loop_mp3_noext = exp_ui_dir / "chorus_loop";
            require(exp_ui.export_mixdown_file(loop_mp3_noext, stem::ExportPreset::CustomMix, stem::ExportFormat::Mp3_320, stem::ExportRange::Loop),
                    "Studio UI exports Loop to MP3 320 kbps");
            const auto loop_mp3_path = exp_ui_dir / "chorus_loop.mp3";
            require(std::filesystem::is_regular_file(loop_mp3_path), "Auto-appended .mp3 extension on Loop MP3 export");
            const auto dec_loop_mp3 = stem::load_audio_file(loop_mp3_path, 44100);
            require(std::abs(dec_loop_mp3.duration_sec() - 1.5) < 0.09, "Exported Loop MP3 duration matches [0.5..2.0s]");

            const auto whole_wav_path = exp_ui_dir / "full_mix.wav";
            require(exp_ui.export_mixdown_file(whole_wav_path, stem::ExportPreset::CustomMix, stem::ExportFormat::Wav24, stem::ExportRange::WholeSong),
                    "Studio UI exports Whole Song to WAV 24-bit");
            const auto dec_whole_wav = stem::load_audio_file(whole_wav_path, 44100);
            require(std::abs(dec_whole_wav.duration_sec() - exp_ui.project().session.active_duration_sec()) < 0.05,
                    "Exported Whole Song WAV matches full song duration");

            // Verify Hard-Right Pan (+1.0) on Solo Bass made Left silent and Right loud in the exported WAV!
            double sum_l = 0.0, sum_r = 0.0;
            for (size_t i = 0; i < dec_whole_wav.num_frames(); ++i) {
                sum_l += static_cast<double>(dec_whole_wav.left[i]) * dec_whole_wav.left[i];
                sum_r += static_cast<double>(dec_whole_wav.right[i]) * dec_whole_wav.right[i];
            }
            require(sum_r > 1e-3 && sum_l < sum_r * 1e-6,
                    "Whole Song CustomMix WAV respects Solo and Hard-Right Pan");

            // Export Chord Chart (.md) directly from WorkstationUI
            const auto chord_md_path = exp_ui_dir / "song_chords.md";
            require(exp_ui.export_chord_chart_file(chord_md_path, false) &&
                        std::filesystem::is_regular_file(chord_md_path) &&
                        std::filesystem::file_size(chord_md_path) > 40,
                    "Studio UI exports Markdown Chord Chart (.md)");
            // Close Export modal cleanly before starting next UI test on the shared ImGui context
            io.AddKeyEvent(ImGuiKey_Escape, true);
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            exp_ui.render_frame();
            ImGui::Render();
            io.AddKeyEvent(ImGuiKey_Escape, false);
        }

        // 12. Test Color Theme Selector Live Hover Preview, Click-to-Confirm & Cancel-on-Dismiss (Esc / Click Outside)
        {
#ifndef _WIN32
            const char* old_xdg_raw = std::getenv("XDG_CONFIG_HOME");
            const std::string old_xdg = old_xdg_raw ? std::string(old_xdg_raw) : std::string{};
            const auto test_xdg = tmp_dir / "theme_xdg";
            setenv("XDG_CONFIG_HOME", test_xdg.c_str(), 1);
#endif
            const ImGuiConfigFlags saved_cfg_flags = io.ConfigFlags;
            io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
            stem::AudioEngine th_eng(44100);
            stem::WorkstationUI th_ui(th_eng, models_dir, 0, true);
            require(th_ui.current_song_title().empty() &&
                        th_ui.window_title() == "Stem — Vulkan Audio Stem Splitter, Tempo Warp & Chord Studio",
                    "Empty landing uses default Stem window title");
            th_ui.set_project(loaded_bin, bin_path);
            require(!th_ui.current_song_title().empty() &&
                        th_ui.window_title() == th_ui.current_song_title() + " — Stem",
                    "Loaded song displays '<Song Title> — Stem' in window title");
            th_ui.project().session.source_path = "/tmp/Dáda Patrasová - Rudla Šmudla.mp3";
            require(th_ui.window_title() == "Dáda Patrasová - Rudla Šmudla — Stem",
                    "Window title updates cleanly with UTF-8 song title");
            th_ui.set_project(loaded_bin, bin_path);
            th_ui.set_theme(stem::DawThemeId::MidnightStudio, true);
            io.DisplaySize = ImVec2(1600.0f, 960.0f);

            auto pump_frame = [&]() {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                th_ui.render_frame();
                ImGui::Render();
            };

            auto find_settings_pane = [&]() -> ImGuiWindow* {
                ImGuiContext* g = ImGui::GetCurrentContext();
                for (int i = g->Windows.Size - 1; i >= 0; --i) {
                    ImGuiWindow* w = g->Windows[i];
                    if (!w || (!w->Active && !w->WasActive)) continue;
                    const std::string wn(w->Name);
                    if (wn.find("##SettingsContentPane") != std::string::npos) {
                        return w;
                    }
                }
                return nullptr;
            };

            // Warm up with mouse parked safely away from toolbar
            io.AddMousePosEvent(100.0f, 400.0f);
            pump_frame();

            // 12a. Sweep all 4 consolidated Settings tabs (Models, Appearance, Separation, Studio) at 1280x720 & 1600x960
            for (auto tab : {stem::SettingsTab::Models, stem::SettingsTab::Appearance,
                             stem::SettingsTab::Separation, stem::SettingsTab::Studio}) {
                th_ui.open_settings(tab);
                require(th_ui.is_settings_open() && th_ui.active_settings_tab() == tab,
                        "Consolidated Settings opens directly to requested tab");
                for (ImVec2 sz : {ImVec2(1280.0f, 720.0f), ImVec2(1600.0f, 960.0f)}) {
                    io.DisplaySize = sz;
                    pump_frame();
                    pump_frame();
                    assert_fixed_panels_clean("ConsolidatedSettingsTabs");
                }
            }

            // 12b. Settings -> Appearance: hover a Light theme row (right column, row 0) -> immediately previews!
            io.DisplaySize = ImVec2(1600.0f, 960.0f);
            th_ui.open_theme_picker();
            require(th_ui.is_theme_picker_open() && th_ui.active_settings_tab() == stem::SettingsTab::Appearance,
                    "open_theme_picker routes directly to Settings -> Appearance");
            pump_frame();
            pump_frame();
            ImGuiWindow* pane = find_settings_pane();
            require(pane != nullptr, "Settings Appearance content pane rendered");

            // Point inside Light column (right half of content pane), row 0
            const ImVec2 light_row0_pt(pane->Pos.x + pane->Size.x * 0.72f, pane->Pos.y + 100.0f);
            io.AddMousePosEvent(light_row0_pt.x, light_row0_pt.y);
            pump_frame();
            pump_frame();
            const stem::DawThemeId previewed_light = stem::current_daw_theme().id;
            require(previewed_light != stem::DawThemeId::MidnightStudio &&
                        stem::current_daw_theme().is_light,
                    "Hovering a Light theme row in Settings -> Appearance immediately previews it");
            require(stem::load_ui_theme_preference() == stem::DawThemeId::MidnightStudio,
                    "Hover preview must NOT overwrite persisted theme preference on disk");

            // 12c. Press Escape while mouse STAYS hovering the Light theme card -> cancels preview & stays cancelled
            //      (no flicker-back on subsequent frames!), and 2nd Escape closes Settings!
            io.AddKeyEvent(ImGuiKey_Escape, true);
            pump_frame();
            io.AddKeyEvent(ImGuiKey_Escape, false);
            pump_frame();
            pump_frame();
            require(stem::current_daw_theme().id == stem::DawThemeId::MidnightStudio,
                    "Escaping theme preview while still hovering card cancels preview without flickering back");
            require(th_ui.is_settings_open(), "First Escape cancels theme preview while keeping Settings open");
            io.AddKeyEvent(ImGuiKey_Escape, true);
            pump_frame();
            io.AddKeyEvent(ImGuiKey_Escape, false);
            pump_frame();
            require(!th_ui.is_settings_open(), "Second Escape closes Settings cleanly once preview is cleared");

            // 12c2. Verify shortcuts (Space / Delete) never leak through to an underlying session while Settings is open,
            //       and verify MP3 320 export_format + metronome_count_in_bars survive last-state persistence!
            {
                const auto persist_dir = tmp_dir / "settings_persist_check";
                std::filesystem::create_directories(persist_dir);
                th_ui.enable_state_persistence(persist_dir);
                th_ui.set_project(proj);
                th_ui.set_export_format(stem::ExportFormat::Mp3_320);
                th_ui.project().session.master.count_in_bars = 2;
                th_ui.save_last_state(nullptr, true);

                th_ui.open_settings(stem::SettingsTab::Studio);
                pump_frame();
                require(!engine.is_playing(), "Audio starts paused before Space-leak test");
                io.AddKeyEvent(ImGuiKey_Space, true);
                pump_frame();
                io.AddKeyEvent(ImGuiKey_Space, false);
                pump_frame();
                require(!engine.is_playing(), "Pressing Space while Settings is open must NOT toggle playback behind Settings");
                th_ui.close_settings();

                stem::AudioEngine eng2(44100);
                stem::WorkstationUI th_ui2(eng2, models_dir, 0, false);
                th_ui2.enable_state_persistence(persist_dir);
                require(th_ui2.restore_last_state(true), "Restored last_state for export_format & count_in_bars check");
                require(th_ui2.export_format() == stem::ExportFormat::Mp3_320,
                        "MP3 320 export_format persists across last_state save/reload (clamp 0..6)");
                require(th_ui2.project().session.master.count_in_bars == 2,
                        "Metronome count_in_bars persists across last_state save/reload");
            }

            // 12d. Re-open Settings -> Appearance -> hover Light row -> switch tab to Separation -> cancels preview!
            th_ui.open_settings(stem::SettingsTab::Appearance);
            pump_frame();
            pane = find_settings_pane();
            require(pane != nullptr, "Settings Appearance pane reopened");
            io.AddMousePosEvent(pane->Pos.x + pane->Size.x * 0.72f, pane->Pos.y + 100.0f);
            pump_frame();
            pump_frame();
            require(stem::current_daw_theme().id == previewed_light, "Re-hovering Light row applies preview again");
            th_ui.set_settings_tab(stem::SettingsTab::Separation);
            pump_frame();
            require(stem::current_daw_theme().id == stem::DawThemeId::MidnightStudio,
                    "Switching Settings tab cancels unconfirmed theme preview");

            // 12e. Back to Appearance -> hover Light row -> OS window focus lost -> cancels & restores MidnightStudio!
            io.AddMousePosEvent(100.0f, 400.0f);
            th_ui.set_settings_tab(stem::SettingsTab::Appearance);
            pump_frame();
            pane = find_settings_pane();
            io.AddMousePosEvent(pane->Pos.x + pane->Size.x * 0.72f, pane->Pos.y + 100.0f);
            pump_frame();
            pump_frame();
            require(stem::current_daw_theme().id == previewed_light, "Re-hovering Light row applies preview before focus loss");
            io.AddFocusEvent(false);
            pump_frame();
            io.AddFocusEvent(true);
            pump_frame();
            require(stem::current_daw_theme().id == stem::DawThemeId::MidnightStudio,
                    "Window focus loss cancels theme preview and restores previous theme");

            // 12f. Hover Light row -> CLICK row -> confirms & persists selection!
            const ImVec2 confirm_pt(pane->Pos.x + pane->Size.x * 0.72f, pane->Pos.y + 100.0f);
            io.AddMousePosEvent(confirm_pt.x, confirm_pt.y);
            pump_frame();
            io.AddMouseButtonEvent(0, true);
            pump_frame();
            io.AddMouseButtonEvent(0, false);
            pump_frame();
            pump_frame();
            require(stem::current_daw_theme().id == previewed_light,
                    "Clicking theme row in Settings -> Appearance confirms and keeps selected theme");
            require(stem::load_ui_theme_preference() == previewed_light,
                    "Clicking theme row persists confirmed theme to disk");
            th_ui.close_settings();
            pump_frame();
            require(!th_ui.is_settings_open() && stem::current_daw_theme().id == previewed_light,
                    "Confirmed theme remains active after closing Settings");

            io.ConfigFlags = saved_cfg_flags;
#ifndef _WIN32
            if (old_xdg_raw) setenv("XDG_CONFIG_HOME", old_xdg.c_str(), 1);
            else unsetenv("XDG_CONFIG_HOME");
#endif
        }

        ImGui::DestroyContext();

        // 13. Post-DSP Dry Metronome + Stem-Aware 3-Bus Pitch/Time Quality & Exact Alignment Tests
        {
            const int sr = 44100;
            constexpr double kTwoPiT = 6.28318530717958647692;

            // Single-frequency DFT magnitude (Goertzel-equivalent) on interleaved or planar floats
            auto dft_mag = [&](const float* data, size_t n_frames, size_t stride, double freq_hz) -> double {
                double re = 0.0, im = 0.0;
                const double w = kTwoPiT * freq_hz / static_cast<double>(sr);
                for (size_t i = 0; i < n_frames; ++i) {
                    // Hann window to suppress spectral leakage
                    const double win = 0.5 * (1.0 - std::cos(kTwoPiT * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, n_frames - 1))));
                    const double x   = static_cast<double>(data[i * stride]) * win;
                    const double ph  = w * static_cast<double>(i);
                    re += x * std::cos(ph);
                    im -= x * std::sin(ph);
                }
                return std::hypot(re, im) / static_cast<double>(std::max<size_t>(1, n_frames));
            };

            // 13a. Dry Metronome: unaffected by -5 st transpose AND 0.75x / 1.25x speed!
            for (const float test_spd : {1.0f, 0.75f, 1.25f}) {
                const float test_st = -5.0f;
                stem::StemSession ms;
                ms.sample_rate = sr;
                const size_t n_f = static_cast<size_t>(sr * 4);
                ms.trimmed_source_audio.sample_rate = sr;
                ms.trimmed_source_audio.left.assign(n_f, 0.0f);
                ms.trimmed_source_audio.right.assign(n_f, 0.0f);
                for (auto& sb : ms.stems_audio) {
                    sb.sample_rate = sr;
                    sb.left.assign(n_f, 0.0f);
                    sb.right.assign(n_f, 0.0f);
                }
                ms.beat_grid.median_bpm    = 120.0;
                ms.beat_grid.beats_per_bar = 4;
                ms.beat_grid.beats_sec     = {0.50, 1.00, 1.50, 2.00, 2.50, 3.00};
                ms.beat_grid.downbeats_sec = {0.50, 2.50};

                stem::AudioEngine eng(sr);
                eng.load_session(ms);
                eng.set_metronome(true);
                eng.set_metronome_volume(1.5f);
                eng.set_master_gain(1.0f);
                eng.set_speed(test_spd);
                eng.set_transpose(test_st);
                eng.play();

                const size_t render_n = static_cast<size_t>(sr * 2.5);
                std::vector<float> out(render_n * 2, 0.0f);
                for (size_t off = 0; off < render_n; off += 512) {
                    const uint32_t blk = static_cast<uint32_t>(std::min<size_t>(512, render_n - off));
                    eng.render_frames(out.data() + off * 2, blk);
                }

                // Locate first two distinct click onsets (downbeat at 0.50s, offbeat at 1.00s)
                std::vector<size_t> click_onsets;
                for (size_t i = 0; i < render_n; ++i) {
                    if (std::abs(out[i * 2]) > 0.08f) {
                        if (click_onsets.empty() || i > click_onsets.back() + static_cast<size_t>(sr * 0.20)) {
                            click_onsets.push_back(i);
                        }
                    }
                }
                require(click_onsets.size() >= 2, "Dry metronome rendered at least 2 clicks under speed+transpose");

                const double shift_ratio = std::pow(2.0, static_cast<double>(test_st) / 12.0);
                const size_t win_n       = 882; // 20 ms analysis window
                const size_t db_pos      = click_onsets[0];
                const size_t ob_pos      = click_onsets[1];
                require(ob_pos + win_n <= render_n, "Click analysis window inside rendered buffer");

                const double db_dry     = dft_mag(out.data() + db_pos * 2, win_n, 2, 1320.0);
                const double db_shifted = dft_mag(out.data() + db_pos * 2, win_n, 2, 1320.0 * shift_ratio);
                const double ob_dry     = dft_mag(out.data() + ob_pos * 2, win_n, 2, 880.0);
                const double ob_shifted = dft_mag(out.data() + ob_pos * 2, win_n, 2, 880.0 * shift_ratio);
                require(db_dry > db_shifted * 10.0, "Downbeat metronome click stays at dry 1320 Hz (NOT pitch-shifted!)");
                require(ob_dry > ob_shifted * 10.0, "Offbeat metronome click stays at dry 880 Hz (NOT pitch-shifted!)");

                const double measured_dt_sec = static_cast<double>(ob_pos - db_pos) / static_cast<double>(sr);
                const double expected_dt_sec = 0.50 / static_cast<double>(test_spd);
                require(std::abs(measured_dt_sec - expected_dt_sec) < 0.0025,
                        "Dry metronome inter-beat spacing accurately tracks playback speed");
            }

            // 13b. Exact latency alignment across Drums, Keys, Vocals, and Dry Metronome (< 3 ms!)
            //      Tested in BOTH ThreeBusDryDrums (speed=1.0, -4st) and ThreeBusAllStretch (speed=0.80, -4st)!
            for (const float test_spd : {1.0f, 0.80f}) {
                const float test_st = -4.0f;
                stem::StemSession as;
                as.sample_rate = sr;
                const size_t n_f = static_cast<size_t>(sr * 3);
                const size_t burst_center = static_cast<size_t>(sr * 0.80);
                const int    burst_half   = static_cast<int>(sr * 0.006); // 12 ms symmetric Hann burst

                as.trimmed_source_audio.sample_rate = sr;
                as.trimmed_source_audio.left.assign(n_f, 0.0f);
                as.trimmed_source_audio.right.assign(n_f, 0.0f);
                for (auto& sb : as.stems_audio) {
                    sb.sample_rate = sr;
                    sb.left.assign(n_f, 0.0f);
                    sb.right.assign(n_f, 0.0f);
                }

                auto write_burst = [&](stem::StemKind k, double freq_hz) {
                    auto& sb = as.stems_audio[static_cast<size_t>(k)];
                    for (int d = -burst_half; d <= burst_half; ++d) {
                        const double u   = static_cast<double>(d + burst_half) / static_cast<double>(2 * burst_half);
                        const double win = 0.5 * (1.0 - std::cos(kTwoPiT * u));
                        const float  v   = static_cast<float>(0.65 * win * std::sin(kTwoPiT * freq_hz * static_cast<double>(d) / sr));
                        sb.left[burst_center + static_cast<size_t>(d)]  = v;
                        sb.right[burst_center + static_cast<size_t>(d)] = v;
                    }
                };
                write_burst(stem::StemKind::Drums,  1000.0);
                write_burst(stem::StemKind::Keys,   440.0);
                write_burst(stem::StemKind::Vocals, 660.0);

                as.beat_grid.median_bpm    = 120.0;
                as.beat_grid.beats_per_bar = 4;
                as.beat_grid.beats_sec     = {0.80};
                as.beat_grid.downbeats_sec = {0.80};

                auto measure_bus_arrival_sec = [&](int solo_stem, bool with_metro) -> double {
                    stem::StemSession tmp = as;
                    for (int s = 0; s < stem::kNumStems; ++s) {
                        tmp.track_mixer[static_cast<size_t>(s)].mute = (s != solo_stem);
                    }
                    stem::AudioEngine eng(sr);
                    eng.load_session(tmp);
                    eng.set_metronome(with_metro);
                    eng.set_metronome_volume(1.5f);
                    eng.set_master_gain(1.0f);
                    eng.set_speed(test_spd);
                    eng.set_transpose(test_st);
                    eng.play();

                    const size_t render_n = static_cast<size_t>(sr * 1.8);
                    std::vector<float> out(render_n * 2, 0.0f);
                    for (size_t off = 0; off < render_n; off += 512) {
                        const uint32_t blk = static_cast<uint32_t>(std::min<size_t>(512, render_n - off));
                        eng.render_frames(out.data() + off * 2, blk);
                    }

                    if (with_metro) {
                        // First sample crossing 15% of max click amplitude = exact click onset
                        float mx = 0.0f;
                        for (size_t i = 0; i < render_n; ++i) mx = std::max(mx, std::abs(out[i * 2]));
                        require(mx > 0.1f, "Alignment test metronome rendered audible click");
                        for (size_t i = 0; i < render_n; ++i) {
                            if (std::abs(out[i * 2]) > mx * 0.15f) {
                                return static_cast<double>(i) / static_cast<double>(sr);
                            }
                        }
                        return -1.0;
                    }
                    // Energy centroid of the rendered symmetric burst
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < render_n; ++i) {
                        const double e = static_cast<double>(out[i * 2]) * static_cast<double>(out[i * 2]);
                        num += static_cast<double>(i) * e;
                        den += e;
                    }
                    require(den > 1e-3, "Alignment test bus produced audible burst");
                    return (num / den) / static_cast<double>(sr);
                };

                const double t_drum  = measure_bus_arrival_sec(static_cast<int>(stem::StemKind::Drums),  false);
                const double t_keys  = measure_bus_arrival_sec(static_cast<int>(stem::StemKind::Keys),   false);
                const double t_voc   = measure_bus_arrival_sec(static_cast<int>(stem::StemKind::Vocals), false);
                const double t_metro = measure_bus_arrival_sec(-1, true);

                std::cout << "[stem_test_studio] Alignment (spd=" << test_spd << ", st=" << test_st << "): "
                          << "drum=" << t_drum << "s keys=" << t_keys << "s voc=" << t_voc
                          << "s metro=" << t_metro << "s\n";
                require(std::abs(t_metro - t_drum) < 0.003, "Dry metronome aligns within 3 ms of Drums");
                require(std::abs(t_keys - t_drum)  < 0.005, "Harmonic bus aligns within 5 ms of Drums");
                require(std::abs(t_voc - t_drum)   < 0.005, "Vocal bus aligns within 5 ms of Drums");
            }

            // 13c. Stem-Aware Pitch Separation: Drums NEVER pitch-shifted, Keys & Vocals cleanly shifted down -4 st!
            //      Verified for BOTH real-time AudioEngine (1.0x and 0.80x) AND offline render_studio_mixdown()!
            {
                const float test_st    = -4.0f;
                const double shift_rat = std::pow(2.0, static_cast<double>(test_st) / 12.0);
                const size_t n_f       = static_cast<size_t>(sr * 2);

                stem::StemSession ps;
                ps.sample_rate = sr;
                ps.trimmed_source_audio.sample_rate = sr;
                ps.trimmed_source_audio.left.assign(n_f, 0.0f);
                ps.trimmed_source_audio.right.assign(n_f, 0.0f);
                for (auto& sb : ps.stems_audio) {
                    sb.sample_rate = sr;
                    sb.left.assign(n_f, 0.0f);
                    sb.right.assign(n_f, 0.0f);
                }
                for (size_t i = 0; i < n_f; ++i) {
                    const double t = static_cast<double>(i) / static_cast<double>(sr);
                    const float vd = static_cast<float>(0.30 * std::sin(kTwoPiT * 1000.0 * t));
                    const float vk = static_cast<float>(0.30 * std::sin(kTwoPiT * 440.0 * t));
                    const float vv = static_cast<float>(0.30 * std::sin(kTwoPiT * 660.0 * t));
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].left[i]  = vd;
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].right[i] = vd;
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Keys)].left[i]   = vk;
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Keys)].right[i]  = vk;
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Vocals)].left[i] = vv;
                    ps.stems_audio[static_cast<size_t>(stem::StemKind::Vocals)].right[i]= vv;
                }

                // Real-time AudioEngine check at speed=1.0 (dry Drums bypass) AND speed=0.80 (stretched un-pitched Drums)
                for (const float test_spd : {1.0f, 0.80f}) {
                    stem::AudioEngine eng(sr);
                    eng.load_session(ps);
                    eng.set_metronome(false);
                    eng.set_master_gain(1.0f);
                    eng.set_speed(test_spd);
                    eng.set_transpose(test_st);
                    eng.play();

                    const size_t render_n = static_cast<size_t>(sr * 1.4);
                    std::vector<float> out(render_n * 2, 0.0f);
                    for (size_t off = 0; off < render_n; off += 512) {
                        const uint32_t blk = static_cast<uint32_t>(std::min<size_t>(512, render_n - off));
                        eng.render_frames(out.data() + off * 2, blk);
                    }

                    // Analyze steady-state middle segment [0.5s .. 1.1s]
                    const size_t a0 = static_cast<size_t>(sr * 0.5);
                    const size_t an = static_cast<size_t>(sr * 0.6);
                    const double drum_orig  = dft_mag(out.data() + a0 * 2, an, 2, 1000.0);
                    const double drum_shift = dft_mag(out.data() + a0 * 2, an, 2, 1000.0 * shift_rat);
                    const double keys_orig  = dft_mag(out.data() + a0 * 2, an, 2, 440.0);
                    const double keys_shift = dft_mag(out.data() + a0 * 2, an, 2, 440.0 * shift_rat);
                    const double voc_orig   = dft_mag(out.data() + a0 * 2, an, 2, 660.0);
                    const double voc_shift  = dft_mag(out.data() + a0 * 2, an, 2, 660.0 * shift_rat);

                    require(drum_orig  > drum_shift * 10.0, "Real-time 3-bus Drums stay un-pitched (1000 Hz)");
                    require(keys_shift > keys_orig  * 10.0, "Real-time 3-bus Harmonic Keys shift cleanly down -4 st");
                    require(voc_shift  > voc_orig   * 10.0, "Real-time 3-bus Vocals shift cleanly down -4 st");
                }

                // Offline render_studio_mixdown() check (speed=1.0 and speed=0.85)
                for (const float test_spd : {1.0f, 0.85f}) {
                    stem::MasterPlaybackState mst = ps.master;
                    mst.speed               = test_spd;
                    mst.transpose_semitones = test_st;
                    mst.preserve_formants   = true;
                    mst.master_gain         = 1.0f;
                    const auto mix = stem::render_studio_mixdown(
                        ps.stems_audio, ps.stem_duck_regions, ps.track_mixer, mst,
                        stem::ExportPreset::CustomMix, 0.0, 0.0, true);
                    require(mix.num_frames() > static_cast<size_t>(sr * 1.4), "Offline 3-bus mixdown has expected length");
                    const size_t a0 = static_cast<size_t>(sr * 0.4);
                    const size_t an = static_cast<size_t>(sr * 0.6);
                    const double drum_orig  = dft_mag(mix.left.data() + a0, an, 1, 1000.0);
                    const double drum_shift = dft_mag(mix.left.data() + a0, an, 1, 1000.0 * shift_rat);
                    const double keys_orig  = dft_mag(mix.left.data() + a0, an, 1, 440.0);
                    const double keys_shift = dft_mag(mix.left.data() + a0, an, 1, 440.0 * shift_rat);
                    const double voc_orig   = dft_mag(mix.left.data() + a0, an, 1, 660.0);
                    const double voc_shift  = dft_mag(mix.left.data() + a0, an, 1, 660.0 * shift_rat);

                    require(drum_orig  > drum_shift * 10.0, "Offline 3-bus mixdown keeps Drums un-pitched (1000 Hz)");
                    require(keys_shift > keys_orig  * 10.0, "Offline 3-bus mixdown shifts Keys cleanly down -4 st");
                    require(voc_shift  > voc_orig   * 10.0, "Offline 3-bus mixdown shifts Vocals cleanly down -4 st");
                }
            }
        }

        std::filesystem::remove_all(tmp_dir);
        std::cout << "[stem_test_studio] ALL M1 STUDIO WORKSTATION TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_studio] FAILED: " << e.what() << "\n";
        return 1;
    }
}
