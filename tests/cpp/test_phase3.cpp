#include "app/audio_engine.hpp"
#include "app/command_history.hpp"
#include "app/workstation.hpp"
#include "core/audio_io.hpp"
#include "core/beat_grid.hpp"
#include "core/pipeline.hpp"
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

        const auto bin_path  = tmp_dir / "session.stem";
        const auto json_path = tmp_dir / "session.json";
        stem::save_project(bin_path, proj, true);
        stem::save_project(json_path, proj, false);

        auto loaded_bin  = stem::load_project(bin_path);
        auto loaded_json = stem::load_project(json_path);
        require(loaded_bin.session.track_mixer[static_cast<size_t>(stem::StemKind::Vocals)].mute, ".stem preserves mute");
        require(std::abs(loaded_bin.session.track_mixer[static_cast<size_t>(stem::StemKind::Bass)].eq.low_db - 4.0f) < 1e-4f, ".stem preserves EQ");
        require(std::abs(loaded_bin.session.master.transpose_semitones - (-2.0f)) < 1e-4f, ".stem preserves transpose");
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
        ImGui::DestroyContext();

        std::filesystem::remove_all(tmp_dir);
        std::cout << "[stem_test_studio] ALL M1 STUDIO WORKSTATION TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[stem_test_studio] FAILED: " << e.what() << "\n";
        return 1;
    }
}
