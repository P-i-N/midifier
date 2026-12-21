#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/workstation.hpp"
#include "core/pipeline.hpp"
#include "core/postprocess.hpp"
#include "core/project.hpp"

#include "imgui.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

#define REQUIRE(cond, msg)                                                                           \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n";         \
            return false;                                                                            \
        }                                                                                            \
    } while (0)

double compute_rms(const std::vector<float>& buf) {
    if (buf.empty()) return 0.0;
    double sq = 0.0;
    for (float v : buf) sq += static_cast<double>(v) * static_cast<double>(v);
    return std::sqrt(sq / static_cast<double>(buf.size()));
}

midifier::MidifierProject make_synthetic_workstation_project() {
    using namespace midifier;
    MidifierProject proj;
    auto& sess          = proj.session;
    sess.source_path    = "synthetic_song.wav";
    sess.gpu_device_name = "Test Vulkan Device";
    sess.sample_rate    = 44100;
    sess.duration_sec   = 2.0;

    // 120 BPM 4/4 grid (beat every 0.50s)
    sess.beat_grid = build_tempo_grid({0.0, 0.5, 1.0, 1.5, 2.0}, {0.0, 2.0}, 2.0, true, 120.0);

    // Populate Piano (C4 = 60 -> key idx 39; E4 = 64 -> key idx 43) & Drums audio + neural posteriors
    const size_t n_samples = 44100 * 2;
    for (int s : {static_cast<int>(StemKind::Piano), static_cast<int>(StemKind::Drums)}) {
        auto& abuf       = sess.stems_audio[static_cast<size_t>(s)];
        abuf.sample_rate = 44100;
        abuf.left.resize(n_samples, 0.0f);
        abuf.right.resize(n_samples, 0.0f);
        const double freq = (s == static_cast<int>(StemKind::Piano)) ? 261.63 : 95.0;
        for (size_t i = 0; i < n_samples; ++i) {
            const float sample = 0.25f * std::sin(2.0 * 3.14159265358979 * freq * static_cast<double>(i) / 44100.0);
            abuf.left[i]       = sample;
            abuf.right[i]      = sample;
        }
        sess.stem_rms_db[static_cast<size_t>(s)] = -15.0f;
    }

    // Synthetic Basic Pitch posteriors for Piano:
    //   Note A (strong onset 0.85 at t=0.50s, pitch 60 [k=39])
    //   Note B (moderate onset 0.35 at t=0.10s, pitch 64 [k=43] — hidden at threshold 0.50, revealed at 0.25!)
    //   Note C (strong onset 0.82 at t=1.00s, pitch 67 [k=46])
    RawTrackTranscription piano_tx;
    piano_tx.stem          = StemKind::Piano;
    piano_tx.backend_id    = "basic_pitch";
    piano_tx.frame_rate_hz = 86.1328125;
    piano_tx.n_frames      = 172;
    piano_tx.onset_cols    = 88;
    piano_tx.frame_cols    = 88;
    piano_tx.contour_cols  = 264;
    piano_tx.onset_posterior.assign(172 * 88, 0.01f);
    piano_tx.frame_posterior.assign(172 * 88, 0.01f);
    piano_tx.contour_posterior.assign(172 * 264, 0.01f);

    auto paint_bp_note = [&](int t0, int t1, int midi_pitch, float onset_peak, float bend_bins_offset) {
        const int k = midi_pitch - 21;
        piano_tx.onset_posterior[static_cast<size_t>(t0 * 88 + k)] = onset_peak;
        for (int t = t0; t < t1; ++t) {
            piano_tx.frame_posterior[static_cast<size_t>(t * 88 + k)] = 0.78f;
            const int cbin = std::clamp(static_cast<int>(std::lround(k * 3 + 1 + bend_bins_offset)), 0, 263);
            piano_tx.contour_posterior[static_cast<size_t>(t * 264 + cbin)] = 0.90f;
        }
    };
    paint_bp_note(9, 25, 64, 0.35f, 0.0f);   // Early sub-threshold note (0.10s)
    paint_bp_note(43, 75, 60, 0.88f, 1.5f);  // Main C4 note (0.50s) with +0.5 st bend
    paint_bp_note(86, 120, 67, 0.84f, 0.0f); // Main G4 note (1.00s)

    sess.raw_transcriptions[static_cast<size_t>(StemKind::Piano)] = std::move(piano_tx);
    sess.track_cleanup[static_cast<size_t>(StemKind::Piano)].pitch_bend_enabled = true;

    // Synthetic Drums transcription (Kick + Snare)
    RawTrackTranscription drum_tx;
    drum_tx.stem       = StemKind::Drums;
    drum_tx.backend_id = "adtof";
    drum_tx.notes.push_back(NoteEvent{36, 0.00, 0.10, 110, 0.95f, 0 * 128 + 36, false});
    drum_tx.notes.push_back(NoteEvent{38, 0.50, 0.60, 104, 0.92f, 50 * 128 + 38, false});
    sess.raw_transcriptions[static_cast<size_t>(StemKind::Drums)] = std::move(drum_tx);

    sess.recompute_tracks();
    proj.ui.selected_stem = StemKind::Piano;
    return proj;
}

bool test_command_history_and_threshold_invariance() {
    using namespace midifier;
    auto proj  = make_synthetic_workstation_project();
    auto& sess = proj.session;
    const auto p_idx = static_cast<size_t>(StemKind::Piano);

    // At default onset_threshold = 0.50, Piano has 2 notes (C4 at ~0.50s and G4 at ~1.00s)
    REQUIRE(sess.tracks[p_idx].notes.size() == 2, "Expected 2 initial Piano notes at onset_threshold=0.50");
    const NoteEvent orig_c4 = sess.tracks[p_idx].notes[0];
    const NoteEvent orig_g4 = sess.tracks[p_idx].notes[1];
    REQUIRE(orig_c4.pitch == 60 && orig_g4.pitch == 67, "Expected initial pitches 60 and 67");

    CommandHistory hist;

    // 1. Draw a user note (A4 = 69 at 1.50..1.85s)
    int drawn_id = 0;
    hist.execute(make_draw_note_cmd(sess, StemKind::Piano, 69, 1.50, 1.85, 112, &drawn_id), sess);
    REQUIRE(drawn_id <= -1000, "User drawn note should have negative ID <= -1000");
    REQUIRE(sess.tracks[p_idx].notes.size() == 3, "Expected 3 notes after Draw Note");

    // 2. Edit velocity of C4 to 123 (locks C4 into Layer 1 UserEditOverlay)
    hist.execute(make_edit_velocity_cmd(sess, StemKind::Piano, {{orig_c4.raw_note_id, 123}}), sess);

    // 3. Delete G4 (adds orig_g4.raw_note_id into deleted_raw_ids)
    hist.execute(make_delete_notes_cmd(sess, StemKind::Piano, {orig_g4.raw_note_id}), sess);
    REQUIRE(sess.tracks[p_idx].notes.size() == 2, "Expected 2 notes after deleting G4");

    // 4. CRITICAL INVARIANT CHECK: Drag onset_threshold down to 0.25f so the earlier E4 (t=0.10s) appears!
    //    - Locked C4 MUST keep velocity == 123
    //    - Deleted G4 MUST stay deleted (not reappear due to index shift!)
    //    - Drawn A4 MUST remain intact!
    sess.track_cleanup[p_idx].onset_threshold = 0.25f;
    sess.recompute_tracks();
    REQUIRE(sess.tracks[p_idx].notes.size() == 3, "Expected E4 (revealed) + C4 (locked) + A4 (drawn) == 3 notes");
    bool saw_e4 = false, saw_c4_vel123 = false, saw_a4 = false, saw_deleted_g4 = false;
    for (const auto& n : sess.tracks[p_idx].notes) {
        if (n.pitch == 64) saw_e4 = true;
        if (n.pitch == 60 && n.velocity == 123 && n.user_locked) saw_c4_vel123 = true;
        if (n.pitch == 69 && n.raw_note_id == drawn_id && n.user_locked) saw_a4 = true;
        if (n.pitch == 67) saw_deleted_g4 = true;
    }
    REQUIRE(saw_e4 && saw_c4_vel123 && saw_a4 && !saw_deleted_g4,
            "Threshold-invariant Layer 0 + Layer 1 merge failed!");

    // 5. Split drawn A4 at t=1.65s, then Glue the two halves back together
    std::pair<int, int> split_ids{-1, -1};
    hist.execute(make_split_note_cmd(sess, StemKind::Piano, drawn_id, 1.65, &split_ids), sess);
    REQUIRE(sess.tracks[p_idx].notes.size() == 4, "Expected 4 notes after Split Note");

    int glued_id = -1;
    hist.execute(make_glue_notes_cmd(sess, StemKind::Piano, {split_ids.first, split_ids.second}, &glued_id), sess);
    REQUIRE(sess.tracks[p_idx].notes.size() == 3, "Expected 3 notes after Glue Notes");

    // 6. Full Undo & Redo traversal
    REQUIRE(hist.undo(sess), "Undo Glue");
    REQUIRE(sess.tracks[p_idx].notes.size() == 4, "Undo Glue should restore 4 notes");
    REQUIRE(hist.undo(sess), "Undo Split");
    REQUIRE(sess.tracks[p_idx].notes.size() == 3, "Undo Split should restore 3 notes");
    REQUIRE(hist.undo(sess), "Undo Delete G4");
    REQUIRE(sess.tracks[p_idx].notes.size() == 4, "Undo Delete G4 should restore G4 (4 notes)");
    REQUIRE(hist.redo(sess), "Redo Delete G4");
    REQUIRE(sess.tracks[p_idx].notes.size() == 3, "Redo Delete G4 should delete G4 again");

    std::cout << "  [PASS] CommandHistory undo/redo & threshold-invariant UserEditOverlay\n";
    return true;
}

bool test_project_persistence_roundtrip() {
    using namespace midifier;
    auto proj  = make_synthetic_workstation_project();
    const auto p_idx = static_cast<size_t>(StemKind::Piano);

    proj.ui.ab_crossfade                          = 0.73f;
    proj.ui.loop_enabled                          = true;
    proj.ui.loop_start_sec                        = 0.50;
    proj.ui.loop_end_sec                          = 1.50;
    proj.session.track_gm_programs[p_idx]         = 4; // Electric Piano 1
    proj.session.track_mixer[p_idx].midi_solo     = true;
    proj.session.track_mixer[p_idx].audio_gain    = 0.65f;
    proj.session.stem_silence_regions[p_idx].push_back({0.25, 0.75});
    proj.session.overlays[p_idx].add_drawn_note(72, 1.25, 1.75, 108);
    proj.session.recompute_tracks();

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "midifier_phase3_ctest";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // 1. Single-file portable binary bundle (.midifier)
    const auto bundle_path = tmp_dir / "portable_test.midifier";
    save_project(bundle_path, proj, true);
    REQUIRE(std::filesystem::is_regular_file(bundle_path), "Single-file .midifier bundle not created");

    auto loaded_bundle = load_project(bundle_path);
    REQUIRE(std::abs(loaded_bundle.ui.ab_crossfade - 0.73f) < 1e-4f, "Bundle UI crossfade mismatch");
    REQUIRE(loaded_bundle.ui.loop_enabled, "Bundle loop_enabled mismatch");
    REQUIRE(loaded_bundle.session.track_gm_programs[p_idx] == 4, "Bundle GM program mismatch");
    REQUIRE(loaded_bundle.session.track_mixer[p_idx].midi_solo, "Bundle mixer midi_solo mismatch");
    REQUIRE(loaded_bundle.session.tracks[p_idx].notes.size() == 3, "Bundle Piano note count mismatch");
    REQUIRE(loaded_bundle.session.stems_audio[p_idx].num_frames() == 44100 * 2, "Bundle stem PCM frames mismatch");
    REQUIRE(loaded_bundle.session.stem_silence_regions[p_idx].size() == 1, "Bundle silence regions mismatch");
    REQUIRE(!loaded_bundle.ui.show_piano_roll, "Piano roll should remain hidden by default");

    // Verify cached neural posteriors survived round-trip by lowering onset_threshold on reloaded project!
    loaded_bundle.session.track_cleanup[p_idx].onset_threshold = 0.25f;
    loaded_bundle.session.recompute_tracks();
    REQUIRE(loaded_bundle.session.tracks[p_idx].notes.size() == 4,
            "Reloaded .midifier bundle should re-decode cached Basic Pitch posteriors when threshold changes!");

    // 2. Workspace JSON + sidecar .stems/ directory mode
    const auto ws_path = tmp_dir / "workspace_test.json";
    save_project(ws_path, proj, false);
    auto loaded_ws = load_project(ws_path);
    REQUIRE(loaded_ws.session.tracks[p_idx].notes.size() == 3, "Workspace JSON note count mismatch");
    REQUIRE(loaded_ws.session.stems_audio[p_idx].num_frames() == 44100 * 2, "Workspace sidecar WAV load mismatch");

    std::filesystem::remove_all(tmp_dir);
    std::cout << "  [PASS] .midifier single-file bundle & JSON sidecar project round-trip\n";
    return true;
}

bool test_audio_engine_sample_synced_mixer(const std::filesystem::path& models_dir) {
    using namespace midifier;
    auto proj = make_synthetic_workstation_project();

    AudioEngine engine(44100);
    const auto sf2 = discover_default_soundfont(models_dir);
    REQUIRE(!sf2.empty() && engine.load_soundfont(sf2), "Failed to load default_gm.sf2 into AudioEngine");

    engine.load_session(proj.session);
    engine.set_master_gain(0.70f); // Keep headroom below 1.0 limiter for exact linear superposition check

    constexpr uint32_t kTestFrames = 44100; // 1.0 second (covers Drum Kick@0.0s, Snare@0.5s, Piano C4@0.5s)
    std::vector<float> audio_only(kTestFrames * 2, 0.0f);
    std::vector<float> midi_only(kTestFrames * 2, 0.0f);
    std::vector<float> blend_50(kTestFrames * 2, 0.0f);

    // A. 100% Audio Stems (crossfade = 0.0)
    engine.seek_seconds(0.0);
    engine.set_ab_crossfade(0.0f);
    engine.play();
    engine.render_frames(audio_only.data(), kTestFrames);
    const double rms_audio = compute_rms(audio_only);
    REQUIRE(rms_audio > 0.05, "100% Audio Stem render produced silence!");

    // B. 100% TinySoundFont MIDI Synthesis (crossfade = 1.0)
    engine.seek_seconds(0.0);
    engine.set_ab_crossfade(1.0f);
    engine.play();
    engine.render_frames(midi_only.data(), kTestFrames);
    const double rms_midi = compute_rms(midi_only);
    REQUIRE(rms_midi > 0.002, "100% SoundFont MIDI synthesis produced silence!");

    // C. 50/50 Sample-Synced Blend (crossfade = 0.5)
    engine.seek_seconds(0.0);
    engine.set_ab_crossfade(0.5f);
    engine.play();
    engine.render_frames(blend_50.data(), kTestFrames);
    double max_superposition_err = 0.0;
    for (size_t i = 0; i < blend_50.size(); ++i) {
        const float expected = std::clamp(0.5f * audio_only[i] + 0.5f * midi_only[i], -1.0f, 1.0f);
        max_superposition_err = std::max<double>(max_superposition_err, std::abs(blend_50[i] - expected));
    }
    REQUIRE(max_superposition_err < 1e-4,
            "Sample-synced 50/50 Audio+MIDI blend deviated from exact sample superposition!");

    // D. Independent Audio & MIDI Volume Controls (non-coupled!)
    std::vector<float> indep_buf(kTestFrames * 2, 0.0f);
    engine.seek_seconds(0.0);
    engine.set_audio_volume(1.0f);
    engine.set_midi_volume(1.0f);
    engine.play();
    engine.render_frames(indep_buf.data(), kTestFrames);
    double max_indep_err = 0.0;
    for (size_t i = 0; i < indep_buf.size(); ++i) {
        const float expected = std::clamp(audio_only[i] + midi_only[i], -1.0f, 1.0f);
        max_indep_err        = std::max<double>(max_indep_err, std::abs(indep_buf[i] - expected));
    }
    REQUIRE(max_indep_err < 1e-4, "Independent 100% Audio + 100% MIDI volume mix deviated from exact superposition!");

    // E. Lock-free SPSC Piano Roll Note Audition while Paused
    engine.stop();
    std::vector<float> audition_buf(4096 * 2, 0.0f);
    engine.trigger_audition_note_on(StemKind::Piano, 0, 60, 115);
    engine.render_frames(audition_buf.data(), 4096);
    const double rms_aud = compute_rms(audition_buf);
    REQUIRE(rms_aud > 0.002, "Paused Piano Roll note audition produced silence!");
    engine.trigger_audition_note_off(StemKind::Piano, 60);

    std::cout << "  [PASS] AudioEngine sample-synced Audio/SoundFont mixer (audio_rms=" << rms_audio
              << ", midi_rms=" << rms_midi << ", blend_err=" << max_superposition_err << ")\n";
    return true;
}

bool test_workstation_imgui_offscreen_frames(const std::filesystem::path& models_dir) {
    using namespace midifier;
    AudioEngine audio(44100);
    const auto sf2 = discover_default_soundfont(models_dir);
    if (!sf2.empty()) audio.load_soundfont(sf2);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io    = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.DisplaySize = ImVec2(1600.0f, 960.0f);
    unsigned char* pixels = nullptr;
    int fw = 0, fh = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &fw, &fh);
    io.Fonts->SetTexID((ImTextureID)(uintptr_t)1);

    WorkstationUI::apply_midifier_theme();
    WorkstationUI ui(audio, models_dir, 0, false);
    ui.set_project(make_synthetic_workstation_project());

    int max_vtx = 0;
    int max_cmd_lists = 0;
    for (int f = 0; f < 5; ++f) {
        io.DeltaTime = 1.0f / 60.0f;
        if (f == 2) ui.select_stem(StemKind::Drums);
        if (f == 3) ui.select_stem(StemKind::Piano);
        ImGui::NewFrame();
        ui.render_frame();
        ImGui::Render();
        ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr, "ImGui::GetDrawData() returned nullptr");
        max_vtx       = std::max(max_vtx, dd->TotalVtxCount);
        max_cmd_lists = std::max(max_cmd_lists, dd->CmdListsCount);
    }

    ImGui::DestroyContext();
    REQUIRE(max_cmd_lists >= 1 && max_vtx > 500,
            "Expected simplified unified workstation UI to emit rich ImGui draw vertices");
    std::cout << "  [PASS] WorkstationUI simplified icon-first ImGui frame render (cmd_lists=" << max_cmd_lists
              << ", vertices=" << max_vtx << ")\n";
    return true;
}

bool test_beat_ripple_trim_and_silence_workflow() {
    using namespace midifier;

    // 1. Beat marker ripple shift: moving marker 4 by +0.15s shifts markers 4..N by +0.15s, leaves 0..3 untouched
    auto grid = make_regular_beat_grid(120.0, 4, 4, 0.0, 8.0);
    REQUIRE(grid.beats_sec.size() >= 16, "Expected >= 16 beats for 8s @ 120 BPM");
    const double b3_before = grid.beats_sec[3];
    const double b4_before = grid.beats_sec[4];
    const double b8_before = grid.beats_sec[8];

    ripple_move_beat_marker(grid, 4, b4_before + 0.15, 8.0, /*stretch_tempo=*/false, true);
    REQUIRE(std::abs(grid.beats_sec[3] - b3_before) < 1e-6, "Earlier beat 3 must not move");
    REQUIRE(std::abs(grid.beats_sec[4] - (b4_before + 0.15)) < 1e-6, "Dragged beat 4 must land at +0.15s");
    REQUIRE(std::abs(grid.beats_sec[8] - (b8_before + 0.15)) < 1e-6, "Following beat 8 must ripple by +0.15s");

    // 2. Slice beat grid & stereo audio for [Start=2.0s, End=6.0s]
    auto trimmed_grid = slice_beat_grid(grid, 2.0, 6.0, true);
    REQUIRE(!trimmed_grid.beats_sec.empty() && trimmed_grid.beats_sec.front() >= 0.0, "Trimmed grid should start >= 0");
    REQUIRE(trimmed_grid.beats_per_bar == 4 && trimmed_grid.beat_unit == 4, "Trimmed grid must preserve meter");

    StereoBuffer src;
    src.sample_rate = 44100;
    src.left.assign(44100 * 4, 0.5f);
    src.right.assign(44100 * 4, 0.5f);
    auto sliced = slice_stereo_buffer(src, 1.0, 3.0);
    REQUIRE(sliced.num_frames() == 44100 * 2, "Sliced stereo buffer should be exactly 2.0s");

    // 3. Silence region masking (both offline DSP for AMT and real-time AudioEngine playback)
    std::vector<TimeRange> sil = {{0.5, 1.5}};
    normalize_silence_regions(sil, 2.0);
    auto masked = apply_silence_regions(sliced, sil, 3.0);
    REQUIRE(std::abs(masked.left[44100]) < 1e-6f, "Interior of silenced region must be zeroed");
    REQUIRE(std::abs(masked.left[4410] - 0.5f) < 1e-5f, "Audio outside silenced region must remain intact");

    // Verify real-time AudioEngine silence masking
    auto proj = make_synthetic_workstation_project();
    proj.session.stem_silence_regions[static_cast<size_t>(StemKind::Piano)] = {{0.0, 1.0}};
    proj.session.stem_silence_regions[static_cast<size_t>(StemKind::Drums)] = {{0.0, 1.0}};
    AudioEngine eng(44100);
    eng.load_session(proj.session);
    eng.set_ab_crossfade(0.0f);
    eng.seek_seconds(0.1);
    eng.play();
    std::vector<float> buf(4096 * 2, 0.0f);
    eng.render_frames(buf.data(), 4096);
    REQUIRE(compute_rms(buf) < 1e-4, "Live AudioEngine must mute silenced stem regions");

    std::cout << "  [PASS] Beat-marker ripple, Start/End trim slicing, & live stem silence masking\n";
    return true;
}

bool test_pivots_shadows_quantization_and_defaults() {
    using namespace midifier;

    // 1. Sitar must be unchecked by default in kStemMaskDefault10
    REQUIRE((kStemMaskDefault10 & (1u << static_cast<int>(StemKind::Sitar))) == 0,
            "Sitar must be unchecked in kStemMaskDefault10");
    REQUIRE((kStemMaskDefault10 & (1u << static_cast<int>(StemKind::Drums))) != 0,
            "Drums must be enabled in kStemMaskDefault10");

    // 2. Bar Pivot + Shadow generation with per-pivot BPM & Metrum: 120 BPM, 4/4 -> 2.0s per bar
    BeatGrid g = make_regular_beat_grid(120.0, 4, 4, 0.5, 16.0);
    REQUIRE(g.bar_pivots.size() == 1 && std::abs(g.bar_pivots[0].time_sec - 0.5) < 1e-6,
            "Initial grid should have 1 Pivot at 0.5s");
    REQUIRE(g.downbeats_sec.size() >= 7, "Expected >= 7 bar markers (1 Pivot + Shadows)");
    REQUIRE(is_bar_pivot(g, 0.5), "Bar 1 (0.5s) must be a Pivot");
    REQUIRE(!is_bar_pivot(g, 2.5), "Bar 2 (2.5s) must be a Shadow");
    REQUIRE(std::abs(g.downbeats_sec[1] - 2.5) < 1e-6, "Shadow Bar 2 must be at 2.5s");
    REQUIRE(std::abs(g.downbeats_sec[2] - 4.5) < 1e-6, "Shadow Bar 3 must be at 4.5s");

    // Dragging Shadow Bar 3 (k=2) from 4.5s to 4.1s (2 bars in 3.6s -> 1.8s/bar -> 133.333 BPM) adjusts Pivot 0 BPM!
    size_t owner_pi = 0;
    int    bar_k    = 0;
    REQUIRE(find_shadow_owner_pivot(g, 4.5, owner_pi, bar_k) && owner_pi == 0 && bar_k == 2,
            "Shadow Bar 3 must resolve to Pivot 0 with offset k=2");
    adjust_pivot_bpm_from_shadow(g, owner_pi, bar_k, 4.1, 16.0, true);
    REQUIRE(std::abs(g.bar_pivots[0].bpm - 133.333) < 0.01, "Dragging Bar 3 to 4.1s must adjust Pivot 0 to 133.333 BPM");
    REQUIRE(std::abs(g.downbeats_sec[1] - 2.3) < 1e-3, "Shadow Bar 2 must smoothly update to 2.3s");
    REQUIRE(std::abs(g.downbeats_sec[2] - 4.1) < 1e-3, "Dragged Shadow Bar 3 must land right on 4.1s");

    // Promote Bar 3 (4.1s) to Pivot #2 and set its OWN metrum (3/4) & BPM (90.0 -> 2.0s/bar)!
    const size_t p1 = add_or_promote_bar_pivot(g, 4.1, 16.0, true);
    REQUIRE(p1 == 1 && g.bar_pivots.size() == 2, "Expected 2 Pivots after promoting Bar 3");
    set_pivot_tempo_and_meter(g, p1, 90.0, 3, 4, 16.0, true);
    REQUIRE(std::abs(g.bar_pivots[0].bpm - 133.333) < 0.01 && g.bar_pivots[0].beats_per_bar == 4,
            "Pivot 0 BPM & 4/4 metrum must stay independent of Pivot 1");
    REQUIRE(std::abs(g.bar_pivots[1].bpm - 90.0) < 1e-4 && g.bar_pivots[1].beats_per_bar == 3,
            "Pivot 1 must carry its own 90 BPM & 3/4 metrum");
    // Pivot 1's first shadow (Bar 4) must be at 4.1 + (60/90)*3 = 6.1s!
    REQUIRE(std::abs(g.downbeats_sec[3] - 6.1) < 1e-3, "Pivot 1's Shadow Bar 4 (3/4 @ 90 BPM) must be at 6.1s");

    // Undo / Redo via BeatGridTransitionCommand
    PipelineSession sess;
    sess.duration_sec     = 16.0;
    sess.song_start_sec   = 0.0;
    sess.song_end_sec     = 16.0;
    sess.source_beat_grid = g;
    BeatSetupSnapshot before{g, 0.0, 16.0};
    REQUIRE(remove_bar_pivot(g, 1, 16.0, true), "Removing second pivot should succeed");
    REQUIRE(g.bar_pivots.size() == 1, "Expected 1 Pivot after removal");
    BeatSetupSnapshot after{g, 0.0, 16.0};

    CommandHistory hist;
    hist.execute(std::make_unique<BeatGridTransitionCommand>("Remove Pivot", before, after), sess);
    REQUIRE(sess.source_beat_grid.bar_pivots.size() == 1, "Apply should have 1 pivot");
    REQUIRE(hist.undo(sess), "Undo Remove Pivot");
    REQUIRE(sess.source_beat_grid.bar_pivots.size() == 2 && sess.source_beat_grid.bar_pivots[1].beats_per_bar == 3,
            "Undo should restore Pivot 1 with its 3/4 metrum & 90 BPM");
    REQUIRE(hist.redo(sess), "Redo Remove Pivot");
    REQUIRE(sess.source_beat_grid.bar_pivots.size() == 1, "Redo should have 1 pivot");

    // 3. Full onset + duration grid quantization with zero same-pitch overlap
    BeatGrid qgrid = make_regular_beat_grid(120.0, 4, 4, 0.0, 4.0); // 1/16 step = 0.125s
    std::vector<NoteEvent> raw = {
        {60, 0.02, 0.27, 100, 1.0f, 1, false}, // should snap to 0.00 -> 0.25 (or trimmed before next)
        {60, 0.24, 0.52, 95,  1.0f, 2, false}, // should snap to 0.25 -> 0.50
    };
    auto q = soft_quantize_notes(raw, qgrid, "1/16", 1.0f, false);
    REQUIRE(q.size() == 2, "Expected 2 quantized notes");
    REQUIRE(std::abs(q[0].onset_sec - 0.0) < 1e-5, "First note onset must snap cleanly to 0.00s");
    REQUIRE(std::abs(q[1].onset_sec - 0.25) < 1e-5, "Second note onset must snap cleanly to 0.25s");
    REQUIRE(q[0].offset_sec <= q[1].onset_sec, "Adjacent same-pitch quantized notes must not overlap");
    REQUIRE(std::abs(q[1].offset_sec - 0.50) < 1e-5, "Second note offset must snap cleanly to 0.50s");

    std::cout << "  [PASS] Bar Pivots/Shadows, BeatGrid Undo/Redo, full onset+duration quantization, & Sitar default\n";
    return true;
}

bool test_progress_hud_and_graceful_gpu_cancellation(
    const std::filesystem::path& golden_dir,
    const std::filesystem::path& models_dir) {
    using namespace midifier;
    const auto clip_path = golden_dir / "golden_clip.wav";
    if (!std::filesystem::is_regular_file(clip_path) || !std::filesystem::is_regular_file(models_dir / "manifest.json")) {
        std::cout << "  [SKIP] Graceful GPU cancellation test (missing golden_clip.wav or models/manifest.json)\n";
        return true;
    }

    AudioEngine audio(44100);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io    = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.DisplaySize = ImVec2(1600.0f, 960.0f);
    unsigned char* pixels = nullptr;
    int fw = 0, fh = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &fw, &fh);
    io.Fonts->SetTexID((ImTextureID)(uintptr_t)1);

    WorkstationUI::apply_midifier_theme();
    WorkstationUI ui(audio, models_dir, 0, false);

    // Step 1: Fast Beat & Metrum detection completes quickly
    ui.start_open_audio_async(clip_path);
    ui.wait_for_worker();
    REQUIRE(ui.project().session.workflow_stage == WorkflowStage::BeatSetup,
            "Expected Stage 1 BeatSetup after opening audio");

    // Step 2: Launch real Vulkan DeFormer-S stem separation, render Progress HUD while busy,
    // then trigger graceful mid-calculation shutdown and verify it exits cleanly in < 5.0s!
    ui.start_separate_stems_async();
    REQUIRE(ui.is_busy(), "Expected worker to be busy immediately after start_separate_stems_async");

    int hud_vtx = 0;
    for (int f = 0; f < 4; ++f) {
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ui.render_frame();
        ImGui::Render();
        if (ImDrawData* dd = ImGui::GetDrawData()) {
            hud_vtx = std::max(hud_vtx, dd->TotalVtxCount);
        }
    }
    REQUIRE(hud_vtx > 500, "Expected GPU Progress HUD overlay to render non-empty ImGui geometry");

    const auto t_cancel = std::chrono::steady_clock::now();
    ui.shutdown_gracefully();
    const double cancel_elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cancel).count();

    // Pump one post-cancellation frame to ensure status settles cleanly
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ui.render_frame();
    ImGui::Render();

    ImGui::DestroyContext();
    REQUIRE(!ui.is_busy(), "Expected worker_busy_ == false after shutdown_gracefully()");
    REQUIRE(cancel_elapsed_s < 5.0, "Graceful GPU cancellation took longer than 5.0s!");
    std::cout << "  [PASS] Live GPU Progress HUD & graceful mid-calculation cancellation (stopped in "
              << cancel_elapsed_s << "s, hud_vertices=" << hud_vtx << ")\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path golden_dir = (argc >= 2) ? std::filesystem::path(argv[1]) : std::filesystem::path("tests/golden");
    const std::filesystem::path models_dir = (argc >= 3) ? std::filesystem::path(argv[2]) : std::filesystem::path("models");
    std::cout << "[midifier_test_phase3] Running Phase 3 Workstation Test Suite...\n";

    bool ok = true;
    ok      = test_command_history_and_threshold_invariance() && ok;
    ok      = test_project_persistence_roundtrip() && ok;
    ok      = test_audio_engine_sample_synced_mixer(models_dir) && ok;
    ok      = test_workstation_imgui_offscreen_frames(models_dir) && ok;
    ok      = test_beat_ripple_trim_and_silence_workflow() && ok;
    ok      = test_pivots_shadows_quantization_and_defaults() && ok;
    ok      = test_progress_hud_and_graceful_gpu_cancellation(golden_dir, models_dir) && ok;

    if (!ok) {
        std::cerr << "[midifier_test_phase3] FAILED.\n";
        return 1;
    }
    std::cout << "[midifier_test_phase3] ALL PHASE 3 TESTS PASSED!\n";
    return 0;
}
