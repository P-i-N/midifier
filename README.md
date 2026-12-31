# Stem

**Native Vulkan audio stem separator, karaoke studio, tempo warper, and chord & guitar analyzer.**

Built in pure C++20 (`ggml-vulkan`, SDL3, Dear ImGui, Signalsmith Stretch) — fast, offline, cross-platform (Linux & Windows x64), and zero Python required at runtime.

![Stem Studio — Stems, Chords, Guitar Track & Mixer](docs/screenshots/02_studio_stems_chords.png)

---

## Features

- **Vulkan Neural Stem Separation & Vocal De-Reverb** — Meta FAIR **Stem Fission** (`Small` Q8_0 fast 4-stem SOTA, `Hybrid` + HTDemucs 6s, optional `Large` Q8_0, and 1-click **De-Reverb** vocal booth toggle), **Mel-Band RoFormer** (ultra-clean vocals + lossless residual), **RoFormer + HTDemucs**, **HTDemucs 6-Stem**, and **DeFormer-S 12-Stem** — with live non-blocking waveform/track streaming and on-demand single-stem extraction.
- **Beat Grid, Pivot Editing & Phase-Locked Tempo Warp** — Neural **BeatThis!** detection with single-octave, bar-aligned sparse **Bar Pivots** (preserves bar structure across beat-1/beat-3 flips and live-band drift, avoids sudden 2×/0.5× BPM jumps, and aligns pivots to waveform transitions & pause re-entries). Includes right-click **Auto-Align to Transients**, pivot snap & drag-to-merge, `Ctrl+Drag` BPM-grid snap, right-click drag cancel, Start/End trim, and phase-locked tempo straightening across all stems.
- **Chords, Scales & Guitar Chords Track** — Beat-synced chord/key/7-mode recognition (with phrase-consensus smoothing through bass/keys dropouts), song sections, interactive **Chord Block editing** (edge drag-resize with neighbors, right-click **Split in Half**, **Redetect Chord**, **Simplify This One / All**, **Delete → N**, or root/quality override), synthesized **Chords Audio Track** (sine/triangle, muted by default), timeline-aligned **Guitar Chords** diagrams across **11 tunings** with automatic **Capo & Tuning suggestion**, and Markdown/ChordPro export.
- **Studio Mixer, Stem-Aware 3-Bus Pitch/Time DSP & Export** — Per-stem Mute/Solo/Gain/Pan/3-band EQ, duck/silence region brush, real-time speed (`50–150%`) & transpose (`±12 st`) via **stem-aware 3-bus DSP** (un-pitched lossless/transient Drums, steady formant-preserved Vocals, high-resolution 5×-overlap Harmonic bus) with a **dry latency-compensated metronome added last**, A/B original mix, loop speed trainer, and `Ctrl+E` Export modal for whole song or loop to **MP3 (192/320 kbps)**, **WAV (16/24/32F)**, and lossless **FLAC (16/24-bit)**.
- **YouTube Download, Auto-Backup & Themes** — Optional one-click **YouTube Download** (with clipboard `Paste` when `yt-dlp` is installed), automatic `~/.stem/<song>` project backups & **Open Recent**, non-blocking startup session restore, automatic first-run model setup, and **18 dark & light DAW themes** with live hover preview (click confirms, leaving cancels).

---

## Screenshots

| Welcome, YouTube Download & 18 Themes | Stage 1 — Beat Pivots & Tempo Warp |
| :---: | :---: |
| ![Welcome](docs/screenshots/00_welcome_landing.png) | ![Beat & Warp](docs/screenshots/01_stage1_beat_warp.png) |

| Live Stem & Chord Streaming | Export Modal (MP3 / WAV / FLAC & Chords) |
| :---: | :---: |
| ![Live Extraction](docs/screenshots/04_live_stem_extract.png) | ![Export](docs/screenshots/03_studio_export_modal.png) |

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
- Python 3.10+ with `numpy` (one-time offline step to download & convert `.gguf` weights — no PyTorch needed)
- Optional: `yt-dlp` + `ffmpeg` on `PATH` (or `~/.local/bin`) to enable **YouTube Download**

### Build & Run (Linux)
```bash
# 1. Vendor C++ dependencies (ggml, SDL3, Dear ImGui, Signalsmith, miniaudio, pocketfft)
./scripts/setup_third_party.sh

# 2. Download & convert open-weight GGUF models into models/ (NumPy only — no PyTorch required!)
python3 scripts/download_models.py --models all fission --clean-cache
# Optional slow studio model: add `fission_large` to `--models`
# (or run via uv: uv run scripts/download_models.py --models all fission --clean-cache)

# 3. Build & test
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 4. Launch GUI
./build/stem [song.mp3 | session.stem]
```

### Cross-Compile Standalone Windows x64 (`build-win64/`)
```bash
cmake -B build-win64 -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64-x86_64.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-win64 -j
# Outputs standalone build-win64/stem.exe and build-win64/stem-cli.exe (+ download_models.py)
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
| `Numpad /` | Toggle loop playback |
| `Mouse Wheel` / `Middle-Drag` | Zoom at cursor / Pan timeline |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo |
| `Ctrl+E` | Open Export modal (MP3 / WAV / FLAC & Chord Chart) |
| `Drag Pivot` / `Ctrl+Drag Pivot` | Snap to markers (or merge into another pivot) / Snap to BPM grid |
| `Right-click while Dragging Pivot` | Cancel drag and restore original pivot |
| `Right-click Pivot` | Auto-Align to Transients / Delete pivot |
| `Drag Chord Edge` / `Right-click Chord` | Resize with neighbor / Split, Redetect, Simplify, Override, or Delete (`N`) |
| `Double-click Section or Chord` | Loop that section or chord |
| `Alt + Drag` | Temporarily bypass beat-grid snap |

---

## Attribution

Powered by open-weight models and open-source libraries: **Meta FAIR Stem Fission** (CC-BY-NC 4.0), **Mel-Band RoFormer** (MIT), **HTDemucs 6-Stem** (MIT), **BeatThis!** (MIT), **DeFormer** (CC-BY-NC 4.0), **Signalsmith Stretch & Linear** (MIT), **ggml / ggml-vulkan** (MIT), **SDL3**, **Dear ImGui**, **miniaudio**, **PocketFFT**, **Shine MP3**, and **nlohmann/json**.
