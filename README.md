# Stem

**Native Vulkan audio stem separator, karaoke studio, tempo warper, chord & guitar analyzer, and Melodyne-style pitch editor.**

Built in pure C++20 (`ggml-vulkan`, SDL3, Dear ImGui, Signalsmith Stretch) — fast, offline, and zero Python required at runtime.

![Stem Studio — Chords, Guitar Track & Mixer](docs/screenshots/02_studio_chords_scale.png)

---

## Features

- **Vulkan Neural Stem Separation** — Mel-Band RoFormer (ultra-clean vocals + lossless residual), RoFormer + HTDemucs Hybrid, HTDemucs 6-Stem, and 12-Stem Hybrid/DeFormer-S.
- **Beat Grid & Phase-Locked Tempo Warp** — Neural BeatThis! detection with sparse Bar Pivots (handles initial silence, live tempo drift, partial bars, and half-time bridges), Start/End trim, and phase-locked tempo straightening across all stems.
- **Chords, Scales & Guitar Chords Track** — Beat-synced chord/key/7-mode recognition, song sections, timeline-aligned **Guitar Chords** diagrams with **11 tunings** (Standard, Eb/D Standard, Drop D/C, DADGAD, Open D/G/E/A/C), **whole-song Capo suggestion** & live capo adjustment, interactive Piano/Guitar cards, CQT spectrogram, and Markdown/ChordPro export.
- **Melodyne-Style Pitch Lab & Auto-Tune** — HMM note-blob segmentation, single or box-multiselect pitch shifting & time-stretching, instant click-and-hold audio preview, scale/chord-locked Auto-Tune with formant preservation, and diatonic backing harmonies.
- **Studio Mixer, Karaoke & Export** — Per-stem Mute/Solo/Gain/Pan/3-band EQ, duck/silence region brush, real-time speed (`50–150%`) & transpose (`±12 st`), A/B original mix, loop trainer, and 1-click Karaoke / Acapella / Minus-One / Stems export to WAV (16/24/32F) and lossless FLAC (16/24-bit).
- **YouTube Download & Session Persistence** — Optional one-click **YouTube Download** (with clipboard `Paste` button when `yt-dlp` is installed), portable `.stem` project bundles, automatic last-session restore, and **7 DAW themes** (including Impulse Tracker and Nordic Frost light mode).

---

## Screenshots

| Welcome & YouTube Download | Stage 1 — Beat Pivots & Tempo Warp |
| :---: | :---: |
| ![Welcome](docs/screenshots/00_welcome_landing.png) | ![Beat & Warp](docs/screenshots/01_stage1_beat_warp.png) |

| Melodyne Pitch Editor & Auto-Tune | *Transcribe!*-Style CQT Spectrogram |
| :---: | :---: |
| ![Pitch Editor](docs/screenshots/03_studio_pitch_editor.png) | ![Spectrogram](docs/screenshots/04_studio_spectrogram.png) |

| Impulse Tracker Theme | Nordic Frost (Light Theme) |
| :---: | :---: |
| ![Impulse Tracker](docs/screenshots/06_theme_impulse_tracker.png) | ![Nordic Frost](docs/screenshots/07_theme_nordic_frost.png) |

---

## Quick Start

### Requirements
- C++20 compiler, CMake 3.22+, and Vulkan drivers (AMD RADV, NVIDIA, Intel, or MoltenVK)
- Python 3.10+ with `numpy` (one-time offline step to download & convert `.gguf` weights — no PyTorch needed)
- Optional: `yt-dlp` + `ffmpeg` on `PATH` (or `~/.local/bin`) to enable **YouTube Download**

### Build & Run
```bash
# 1. Vendor C++ dependencies (ggml, SDL3, Dear ImGui, Signalsmith, miniaudio, pocketfft)
./scripts/setup_third_party.sh

# 2. Download & convert open-weight GGUF models into models/ (NumPy only — no PyTorch required!)
python3 scripts/download_models.py --clean-cache
# (or: uv run scripts/download_models.py --clean-cache)

# 3. Build & test
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure

# 4. Launch GUI
./build/stem [song.mp3 | session.stem]
```

### Headless CLI (`stem-cli`)
```bash
# Karaoke track (24-bit FLAC) with Mel-Band RoFormer
./build/stem-cli song.mp3 --separator roformer --preset karaoke --format flac24 -o karaoke.flac

# Export all stems warped to 120 BPM & transposed -2 semitones
./build/stem-cli song.wav --separator roformer-hybrid --warp-bpm 120 --transpose -2 --stems-dir ./stems --format wav24
```

---

## Shortcuts

| Input | Action |
| :--- | :--- |
| `Space` / `Numpad Enter` | Play / Pause |
| `Numpad 0` / `1` / `3` | Jump to `0:00` / Start (or Loop Start) / End (or Loop End) |
| `Numpad /` | Toggle loop playback |
| `Mouse Wheel` / `Middle-Drag` | Zoom at cursor / Pan timeline (`Shift+Wheel` scrolls pitch) |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo |
| `Drag Box` / `Hold Note` (Pitch Editor) | Multiselect notes / Instant loop audition while editing |
| `Double-click Section or Chord` | Loop that section or chord |
| `Right-click Chord` | Override chord root or quality |
| `Alt + Drag` | Temporarily bypass beat-grid or semitone snap |

---

## Attribution

Powered by open-weight models and open-source libraries: **Mel-Band RoFormer** (MIT), **HTDemucs 6-Stem** (MIT), **BeatThis!** (MIT), **DeFormer** (CC-BY-NC 4.0), **Signalsmith Stretch & Linear** (MIT), **ggml / ggml-vulkan** (MIT), **SDL3**, **Dear ImGui**, **miniaudio**, **PocketFFT**, and **nlohmann/json**.
