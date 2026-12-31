# Stem

**Native Vulkan audio stem separator, karaoke studio, tempo warper, and chord & guitar analyzer.**

Built in pure C++20 (`ggml-vulkan`, SDL3, Dear ImGui, Signalsmith Stretch) — fast, offline, cross-platform (Linux & Windows x64), with built-in first-run model setup & native C++ GGUF quantization.

![Stem Studio — Stems, Chords, Guitar Track & Mixer](docs/screenshots/02_studio_stems_chords.png)

---

## Features

- **Vulkan Neural Stem Separation & Vocal De-Reverb** — Meta FAIR **Stem Fission** (`Small` Q8_0 fast 4-stem SOTA, `Hybrid` + HTDemucs 6s, optional `Large` Q8_0/Q4_0, and 1-click **De-Reverb** vocal booth toggle), **Mel-Band RoFormer** (ultra-clean vocals + lossless residual), **RoFormer + HTDemucs**, **HTDemucs 6-Stem**, and **DeFormer-S 12-Stem** — with live non-blocking waveform/track streaming and on-demand single-stem extraction.
- **Seamless First-Run Setup & Built-In Model Manager** — Declarative `models_catalog.json` shipped beside the binary: on first launch, Stem checks Vulkan GPU, Python 3 (stdlib only — **no pip, no NumPy, no PyTorch**), and `yt-dlp`, downloads weights via an auto-generated zero-dependency helper, and converts & quantizes (`F16` / `Q8_0` / `Q4_0`) directly in multi-threaded **C++**. Install, re-quantize, or delete optional models anytime from **Settings → Models & Setup**.
- **Unified Settings & 18 Studio Themes** — Single 4-tab **Settings** page (`Ctrl+,`) consolidating **Models & Setup**, **Appearance** (18 dark & light DAW themes with mini-DAW preview cards and live hover preview — click saves, `Esc` or leaving cancels), **Separation** (engine cards, 3-step overlap quality, auto-prune, and 12-stem DeFormer mask), and **Studio & System** (playback, guitar defaults, export defaults, and runtime diagnostics).
- **Beat Grid, Pivot Editing & Phase-Locked Tempo Warp** — Neural **BeatThis!** detection with single-octave, bar-aligned sparse **Bar Pivots** (preserves bar structure across beat-1/beat-3 flips and live-band drift, avoids sudden 2×/0.5× BPM jumps, and aligns pivots to waveform transitions & pause re-entries). Includes right-click **Auto-Align to Transients**, pivot snap & drag-to-merge, `Ctrl+Drag` BPM-grid snap, right-click drag cancel, Start/End trim, and phase-locked tempo straightening across all stems.
- **Chords, Scales & Guitar Chords Track** — Beat-synced chord/key/7-mode recognition (with phrase-consensus smoothing through bass/keys dropouts), song sections, interactive **Chord Block editing** (edge drag-resize with neighbors, right-click **Split in Half**, **Redetect Chord**, **Simplify This One / All**, **Delete → N**, or root/quality override), synthesized **Chords Audio Track** (sine/triangle, muted by default), timeline-aligned **Guitar Chords** diagrams across **11 tunings** with automatic **Capo & Tuning suggestion**, and Markdown/ChordPro export.
- **Studio Mixer, Stem-Aware 3-Bus Pitch/Time DSP & Export** — Per-stem Mute/Solo/Gain/Pan/3-band EQ, duck/silence region brush, real-time speed (`50–150%`) & transpose (`±12 st`) via **stem-aware 3-bus DSP** (un-pitched Drums, formant-preserved Vocals, 5×-overlap Harmonic bus) with a **dry latency-compensated metronome added last**, A/B original mix, loop speed trainer, and `Ctrl+E` Export modal for whole song or loop to **MP3 (192/320 kbps)**, **WAV (16/24/32F)**, and lossless **FLAC (16/24-bit)**.
- **YouTube Download, Auto-Backup & Dynamic Window Title** — Optional one-click **YouTube Download** (with clipboard `Paste` when `yt-dlp` is installed), automatic `~/.stem/<song>` project backups & **Open Recent**, non-blocking startup session restore, and `<Song Title> — Stem` window title.

---

## Screenshots

| Welcome Landing | Stage 1 — Beat Pivots & Tempo Warp |
| :---: | :---: |
| ![Welcome](docs/screenshots/00_welcome_landing.png) | ![Beat & Warp](docs/screenshots/01_stage1_beat_warp.png) |

| Live Stem & Chord Streaming | Export Modal (MP3 / WAV / FLAC & Chords) |
| :---: | :---: |
| ![Live Extraction](docs/screenshots/04_live_stem_extract.png) | ![Export](docs/screenshots/03_studio_export_modal.png) |

| Settings — First-Run Setup & Model Manager | Settings — 18 Themes (Mini-DAW Live Preview) |
| :---: | :---: |
| ![Settings Models](docs/screenshots/08_settings_models.png) | ![Settings Themes](docs/screenshots/09_settings_appearance.png) |

| Settings — Separator Engine & Quality | Settings — Studio, Guitar & Diagnostics |
| :---: | :---: |
| ![Settings Separation](docs/screenshots/10_settings_separation.png) | ![Settings Studio](docs/screenshots/11_settings_studio.png) |

| On-Demand Single-Stem Extraction | Impulse Tracker Theme |
| :---: | :---: |
| ![All Stems](docs/screenshots/05_studio_all_extract.png) | ![Impulse Tracker](docs/screenshots/06_theme_impulse_tracker.png) |

| Paper Studio (Light Theme) | Studio Mixer, Chords & Guitar Track |
| :---: | :---: |
| ![Paper Studio](docs/screenshots/07_theme_paper_studio.png) | ![Studio](docs/screenshots/02_studio_stems_chords.png) |

---

## Quick Start

### Requirements
- C++20 compiler, CMake 3.22+, and Vulkan drivers (AMD RADV, NVIDIA, Intel, or MoltenVK)
- Standard Python 3.8+ (built-in standard library only — **no pip, no NumPy, no PyTorch**) for automatic first-run model download/unpack; GGUF conversion & quantization run natively in C++
- Optional: `yt-dlp` + `ffmpeg` on `PATH` (or `~/.local/bin`) to enable **YouTube Download**

### Build & Run (Linux)
```bash
# 1. Vendor C++ dependencies (ggml, SDL3, Dear ImGui, Signalsmith, miniaudio, pocketfft)
./scripts/setup_third_party.sh

# 2. Build & test (automatically copies models_catalog.json next to binaries)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 3. Launch GUI (first run opens Settings -> Models & Setup to install required ~98 MiB models)
./build/stem [song.mp3 | session.stem]
```

### Cross-Compile Standalone Windows x64 (`build-win64/`)
```bash
cmake -B build-win64 -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64-x86_64.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-win64 -j
# Outputs standalone build-win64/stem.exe, build-win64/stem-cli.exe, and models_catalog.json
```

### Headless CLI (`stem-cli`)
```bash
# Karaoke track (24-bit FLAC) with Meta Stem Fission Small
./build/stem-cli song.mp3 --separator fission-small --preset karaoke --format flac24 -o karaoke.flac

# Export all stems warped to 120 BPM & transposed -2 semitones (with vocal de-reverb)
./build/stem-cli song.wav --separator fission-hybrid --dereverb-vocals --warp-bpm 120 --transpose -2 --stems-dir ./stems --format wav24

# Export loop segment to 320 kbps MP3
./build/stem-cli song.mp3 --separator roformer --preset mix --range 18.0:42.5 --format mp3-320 -o loop.mp3
```

---

## Shortcuts

| Input | Action |
| :--- | :--- |
| `Space` / `Numpad Enter` | Play / Pause |
| `Numpad 0` / `1` / `3` | Jump to `0:00` / Start (or Loop Start) / End (or Loop End) |
| `Numpad /` / `L` | Toggle loop playback |
| `Mouse Wheel` / `Middle-Drag` | Zoom at cursor / Pan timeline |
| `F` | Fit entire timeline to view |
| `Ctrl+O` / `Ctrl+S` | Open Audio / Save `.stem` project |
| `Ctrl+,` | Open / Close Settings (Models, Themes, Separation, Studio) |
| `Ctrl+E` | Open Export modal (MP3 / WAV / FLAC & Chord Chart) |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo |
| `Drag Pivot` / `Ctrl+Drag Pivot` | Snap to markers (or merge into another pivot) / Snap to BPM grid |
| `Right-click while Dragging Pivot` | Cancel drag and restore original pivot |
| `Right-click Pivot` | Auto-Align to Transients / Delete pivot |
| `Drag Chord Edge` / `Right-click Chord` | Resize with neighbor / Split, Redetect, Simplify, Override, or Delete (`N`) |
| `Double-click Section or Chord` | Loop that section or chord |
| `Alt + Drag` | Temporarily bypass beat-grid snap |

---

## Attribution

Powered by open-weight models and open-source libraries: **Meta FAIR Stem Fission** (CC-BY-NC 4.0), **Mel-Band RoFormer** (MIT), **HTDemucs 6-Stem** (MIT), **BeatThis!** (MIT), **DeFormer** (CC-BY-NC 4.0), **Signalsmith Stretch & Linear** (MIT), **ggml / ggml-vulkan** (MIT), **SDL3**, **Dear ImGui**, **miniaudio**, **PocketFFT**, **Shine MP3**, and **nlohmann/json**.
