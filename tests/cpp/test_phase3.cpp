#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/workstation.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/dsp.hpp"
#include "core/pipeline.hpp"
#include "core/pitch_synth.hpp"
#include "core/pitch_tracker.hpp"
#include "core/project.hpp"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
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
        std::filesystem::create_directories(tmp_dir);

        // 1. Run StemPipeline Stage 1 + Stage 2 (HTDemucs 6s) on golden_clip.wav
        stem::PipelineConfig cfg;
        cfg.models_dir          = models_dir;
        cfg.separator_kind      = stem::SeparatorKind::HTDemucs6;
        cfg.separation_overlap  = 0.25f;
        stem::StemPipeline pipeline(cfg);

        auto session = pipeline.analyze_audio_file(clip_path);
        require(session.workflow_stage == stem::WorkflowStage::BeatSetup, "Stage 1 should be BeatSetup");
        require(session.beat_grid.median_bpm > 40.0 && session.beat_grid.median_bpm < 240.0, "Valid detected BPM");

        pipeline.separate_stems(session);
        require(session.workflow_stage == stem::WorkflowStage::Studio, "Stage 2 should reach Studio");
        require(!session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(), "Drums stem populated");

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

        // 4. Test Karaoke & Acapella Mixdown Export (WAV 24 + FLAC 16)
        const auto karaoke_flac = tmp_dir / "karaoke.flac";
        loaded_bin.session.export_mixdown(karaoke_flac, stem::ExportPreset::Karaoke, stem::ExportFormat::Flac16);
        const auto karaoke_back = stem::load_audio_file(karaoke_flac, 44100);
        require(karaoke_back.num_frames() > 44100, "Karaoke FLAC export round-trips cleanly");

        // 5. Test AudioEngine real-time playback (normal, speed 0.8x + transpose +3st, A/B Original, Count-In)
        stem::AudioEngine engine(44100);
        engine.load_session(loaded_bin.session);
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

        // 5b. Test Real-Time Melodyne Drag Audition (Mode A: SustainMiddle Pitch Loop & Mode B: LoopWholeNote Stretch)
        {
            stem::StereoBuffer note_clip;
            note_clip.sample_rate = 44100;
            const size_t cn = static_cast<size_t>(0.35 * 44100); // 350 ms A4 (440 Hz) vocal note
            note_clip.left.resize(cn);
            note_clip.right.resize(cn);
            double ph = 0.0;
            for (size_t i = 0; i < cn; ++i) {
                const double t   = static_cast<double>(i) / 44100.0;
                const double env = std::min(1.0, t / 0.015) * std::min(1.0, (0.35 - t) / 0.015);
                ph += 2.0 * M_PI * 440.0 / 44100.0;
                const float s = static_cast<float>(0.50 * env * (0.55 * std::sin(ph) + 0.30 * std::sin(2.0 * ph) + 0.15 * std::sin(3.0 * ph)));
                note_clip.left[i] = note_clip.right[i] = s;
            }

            stem::AudioEngine aud_eng(44100);
            // Mode A: SustainMiddle pitch drag (+3st A4->C5 for 0.8s, then live shift to +7st E5 for 0.8s!)
            aud_eng.start_note_audition(stem::NoteAuditionMode::SustainMiddle, note_clip, 440.0f, +3.0f, 0.0f, true, 1.0f, 1.0f);
            stem::StereoBuffer out_mid;
            out_mid.sample_rate = 44100;
            const size_t half_n = 70 * 512; // ~0.813 s exact block boundary
            std::vector<float> blk(512 * 2, 0.0f);
            bool shifted = false;
            for (size_t done = 0; done < half_n * 2; done += 512) {
                if (!shifted && done >= half_n) {
                    shifted = true;
                    aud_eng.update_note_audition(+7.0f, 0.0f, 1.0f, 1.0f); // Live mid-drag shift to E5!
                }
                aud_eng.render_frames(blk.data(), 512);
                for (size_t i = 0; i < 512; ++i) {
                    require(std::isfinite(blk[i * 2]) && std::isfinite(blk[i * 2 + 1]), "SustainMiddle audition finite");
                    out_mid.left.push_back(blk[i * 2]);
                    out_mid.right.push_back(blk[i * 2 + 1]);
                }
            }
            // Verify continuous sustained energy in middle of both halves (4x longer than 350ms source clip!)
            float rms1 = 0.0f, rms2 = 0.0f;
            for (size_t i = 4410; i < half_n - 2205; ++i) rms1 += out_mid.left[i] * out_mid.left[i];
            for (size_t i = half_n + 6615; i < half_n * 2 - 2205; ++i) rms2 += out_mid.left[i] * out_mid.left[i];
            require(rms1 > 50.0f && rms2 > 50.0f, "SustainMiddle loops continuously far beyond original note length");

            const auto s1 = stem::slice_stereo_buffer(out_mid, 0.15, 0.72);
            const auto s2 = stem::slice_stereo_buffer(out_mid, 0.95, 1.52);
            const auto pt1 = stem::analyze_stem_pitch(s1, 65.0f, 1350.0f);
            const auto pt2 = stem::analyze_stem_pitch(s2, 65.0f, 1350.0f);
            require(!pt1.blobs.empty() && std::abs(pt1.blobs[0].detected_semi - 72.0f) < 0.30f,
                    "SustainMiddle live +3st pitch preview lands on C5 (72)");
            require(!pt2.blobs.empty() && std::abs(pt2.blobs[0].detected_semi - 76.0f) < 0.30f,
                    "SustainMiddle live update to +7st immediately lands on E5 (76)");

            // Mode B: LoopWholeNote stretch drag (2.0x stretch -> ~0.70s note + 0.15s gap repeated!)
            aud_eng.start_note_audition(stem::NoteAuditionMode::LoopWholeNote, note_clip, 440.0f, 0.0f, 0.0f, true, 2.0f, 1.0f);
            stem::StereoBuffer out_str;
            out_str.sample_rate = 44100;
            const size_t str_n  = static_cast<size_t>(1.85 * 44100);
            for (size_t done = 0; done < str_n; done += 512) {
                aud_eng.render_frames(blk.data(), 512);
                for (size_t i = 0; i < 512; ++i) {
                    require(std::isfinite(blk[i * 2]), "LoopWholeNote audition finite");
                    out_str.left.push_back(blk[i * 2]);
                    out_str.right.push_back(blk[i * 2 + 1]);
                }
            }
            const auto pt_str = stem::analyze_stem_pitch(out_str, 65.0f, 1350.0f);
            require(pt_str.blobs.size() >= 2, "LoopWholeNote repeats stretched note with clear gap between repeats");
            require(pt_str.blobs[0].duration() > 0.50, "LoopWholeNote 2.0x stretch visibly lengthens auditioned note (> 0.50s vs 0.35s orig)");

            // Smooth stop fade-out to silence
            aud_eng.stop_note_audition();
            for (int k = 0; k < 6; ++k) aud_eng.render_frames(blk.data(), 512);
            float tail_pk = 0.0f;
            for (float v : blk) tail_pk = std::max(tail_pk, std::abs(v));
            require(tail_pk < 1e-4f, "stop_note_audition fades smoothly to complete silence");

            // Mode C: Multi-note whole-phrase loop with live +3st pitch shift (A4 -> C5 and C5 -> D#5)
            stem::StereoBuffer phrase_clip;
            phrase_clip.sample_rate = 44100;
            const size_t pn = static_cast<size_t>(0.75 * 44100);
            phrase_clip.left.assign(pn, 0.0f);
            phrase_clip.right.assign(pn, 0.0f);
            double ph2 = 0.0;
            for (size_t i = 0; i < pn; ++i) {
                const double t = static_cast<double>(i) / 44100.0;
                double hz = 0.0, env = 0.0;
                if (t >= 0.02 && t < 0.32) {
                    hz  = 440.0; // A4 (69)
                    env = std::min(1.0, (t - 0.02) / 0.015) * std::min(1.0, (0.32 - t) / 0.015);
                } else if (t >= 0.42 && t < 0.72) {
                    hz  = 523.251; // C5 (72)
                    env = std::min(1.0, (t - 0.42) / 0.015) * std::min(1.0, (0.72 - t) / 0.015);
                }
                if (hz > 0.0) {
                    ph2 += 2.0 * M_PI * hz / 44100.0;
                    const float s = static_cast<float>(0.50 * env * (0.55 * std::sin(ph2) + 0.30 * std::sin(2.0 * ph2) + 0.15 * std::sin(3.0 * ph2)));
                    phrase_clip.left[i] = phrase_clip.right[i] = s;
                }
            }
            aud_eng.start_note_audition(stem::NoteAuditionMode::LoopWholeNote, phrase_clip, 440.0f, +3.0f, 0.0f, true, 1.0f, 1.0f);
            stem::StereoBuffer out_grp;
            out_grp.sample_rate = 44100;
            const size_t grp_n  = static_cast<size_t>(1.80 * 44100);
            for (size_t done = 0; done < grp_n; done += 512) {
                aud_eng.render_frames(blk.data(), 512);
                for (size_t i = 0; i < 512; ++i) {
                    out_grp.left.push_back(blk[i * 2]);
                    out_grp.right.push_back(blk[i * 2 + 1]);
                }
            }
            aud_eng.stop_note_audition();
            const auto pt_grp = stem::analyze_stem_pitch(out_grp, 65.0f, 1350.0f);
            require(pt_grp.blobs.size() >= 3, "Multiselect LoopWholeNote repeats whole multi-note phrase");
            require(std::abs(pt_grp.blobs[0].detected_semi - 72.0f) < 0.35f &&
                    std::abs(pt_grp.blobs[1].detected_semi - 75.0f) < 0.35f,
                    "Multiselect LoopWholeNote shifts both notes in phrase live by +3st (A4->C5, C5->D#5)");

            // Verify moving a pitch blob back to original position cleanly restores untouched state & dry audio!
            auto pt_ret = stem::analyze_stem_pitch(phrase_clip, 65.0f, 1350.0f);
            require(pt_ret.blobs.size() == 2 && !pt_ret.has_active_edits(), "Fresh phrase track has no active edits");
            pt_ret.blobs[0].target_semi += 3.0f;
            pt_ret.blobs[0].sync_edited_state();
            require(pt_ret.blobs[0].user_edited && pt_ret.has_active_edits(), "Edited blob marked active");
            stem::HarmonicAnalysis empty_ha;
            stem::StereoBuffer edited_ret = stem::synthesize_pitch_edited_stem(phrase_clip, pt_ret, empty_ha);
            require(!edited_ret.empty(), "Synthesized edited stem");
            // Move blob 0 back to its original detected pitch
            pt_ret.blobs[0].target_semi = pt_ret.blobs[0].detected_semi + 0.005f;
            pt_ret.blobs[0].time_offset_start = 0.001;
            pt_ret.blobs[0].sync_edited_state();
            require(!pt_ret.blobs[0].user_edited && !pt_ret.has_active_edits(),
                    "Moving note back to original clears user_edited and has_active_edits");
            require(stem::patch_pitch_edited_stem(phrase_clip, edited_ret, pt_ret, empty_ha,
                                                  pt_ret.blobs[0].start_sec, pt_ret.blobs[0].end_sec) &&
                    edited_ret.empty(),
                    "Patching returned-to-original sole note clears pitch_edited_stem back to dry untouched audio");
        }

        // 6. Test ImGui WorkstationUI headless frames across all 4 studio tabs + all 7 themes
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(1600.0f, 960.0f);
        unsigned char* px = nullptr;
        int fw = 0, fh = 0;
        io.Fonts->GetTexDataAsRGBA32(&px, &fw, &fh);
        io.Fonts->SetTexID((ImTextureID)(uintptr_t)1);

        stem::WorkstationUI ui(engine, models_dir, 0, false);
        ui.set_project(loaded_bin, bin_path);
        for (int t = 0; t < stem::kNumDawThemes; ++t) {
            ui.set_theme(static_cast<stem::DawThemeId>(t), false);
            ui.set_bottom_tab(static_cast<stem::StudioBottomTab>(t % 4));
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui.render_frame();
            ImGui::Render();
            require(ImGui::GetDrawData()->TotalVtxCount > 200, "Non-trivial ImGui geometry on every theme/tab");
        }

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
            // 7b. Stage 2 (Studio) full session + Pitch blob edits + Pan/EQ/Duck/Loop/Tab + missing original file resilience
            auto s2_proj = loaded_bin;
            s2_proj.session.source_path = tmp_dir / "deleted_original_file_that_no_longer_exists.mp3";
            s2_proj.session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].pan = -0.45f;
            s2_proj.session.analyze_pitch_for_stem(stem::StemKind::Bass);
            auto& b_pt = s2_proj.session.pitch_tracks[static_cast<size_t>(stem::StemKind::Bass)];
            b_pt.autotune.enabled               = true;
            b_pt.autotune.whole_stem_shift_semi = 2.0f;
            if (!b_pt.blobs.empty()) {
                b_pt.blobs[0].target_semi = b_pt.blobs[0].detected_semi + 2.0f;
                b_pt.blobs[0].user_edited = true;
            }
            s2_proj.session.rerender_pitch_stem(stem::StemKind::Bass);
            s2_proj.ui.loop_enabled        = true;
            s2_proj.ui.loop_start_sec      = 0.5;
            s2_proj.ui.loop_end_sec        = 2.0;
            s2_proj.ui.timeline_px_per_sec = 175.0f;
            s2_proj.ui.bottom_tab          = stem::StudioBottomTab::PitchEditor;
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
            require(ui_b.project().ui.bottom_tab == stem::StudioBottomTab::PitchEditor, "Restored Pitch Editor tab");
            require(ui_b.project().ui.selected_stem == stem::StemKind::Bass, "Restored selected stem");
            require(std::abs(ui_b.project().ui.timeline_px_per_sec - 175.0f) < 1e-3f, "Restored exact zoom");
            require(std::abs(ui_b.project().ui.timeline_scroll_s - 0.45f) < 1e-3f, "Restored exact scroll");
            require(ui_b.project().ui.loop_enabled && eng_b.loop_enabled(), "Restored loop state");
            require(std::abs(eng_b.position_seconds() - 1.25) < 0.02, "Restored Stage 2 playhead");
            require(std::abs(ui_b.project().session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].pan - (-0.45f)) < 1e-4f,
                    "Restored stem pan");
            require(!ui_b.project().session.stems_audio[static_cast<size_t>(stem::StemKind::Drums)].empty(),
                    "Restored separated Drums stem from audio cache");
            const auto& r_pt = ui_b.project().session.pitch_tracks[static_cast<size_t>(stem::StemKind::Bass)];
            require(r_pt.analyzed && !r_pt.frames.empty() && r_pt.autotune.enabled,
                    "Restored pitch frames & Auto-Tune state");
            require(!ui_b.project().session.pitch_edited_stems[static_cast<size_t>(stem::StemKind::Bass)].empty(),
                    "Automatically re-synthesized pitch-edited Bass stem on restore");

            // Render a frame on restored UI to ensure zero ImGui/cache glitches
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ui_b.render_frame();
            ImGui::Render();
            require(ImGui::GetDrawData()->TotalVtxCount > 200, "Restored Studio UI renders cleanly");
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

        ImGui::DestroyContext();

        std::filesystem::remove_all(tmp_dir);
        std::cout << "[stem_test_studio] ALL M1 STUDIO WORKSTATION TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_studio] FAILED: " << e.what() << "\n";
        return 1;
    }
}
