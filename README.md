# Stem

**Native Vulkan Audio Stem Decomposer, Karaoke Studio, Tempo Warper, Chord & Scale Analyzer, and Melodyne-Style Pitch Lab.**

`Stem` is a 100% offline, zero-Python-at-runtime **C++20 + `ggml-vulkan` + SDL3 + Dear ImGui** workstation for decomposing any audio recording into studio-grade stems, creating artifact-free karaoke & minus-one backing tracks, straightening live tempo drift to a rock-solid beat grid, decoding chords/scales/modes & song structure, and editing vocal or instrument pitch with formant-preserving TD-PSOLA synthesis and scale-locked Auto-Tune.

![Stem Studio — Chords, Scale & Guitar Fretboard](docs/screenshots/02_studio_chords_scale.png)

---

## Highlights

- **4 Native Vulkan Neural Stem Separation Modes (`ggml-vulkan`):**
  - **Mel-Band RoFormer (KimberleyJSN, MIT)** — 60-band axial RoPE transformer with batched MaskEstimator matmuls for ultra-clean vocals + exact lossless instrumental residual (`mix - vocals`).
  - **RoFormer + HTDemucs Hybrid** — Pass 1 extracts studio-grade vocals via Mel-Band RoFormer; Pass 2 separates the clean instrumental residual into Drums, Bass, Piano, Guitar, and Keys/Synth via HTDemucs 6s.
  - **HTDemucs 6-Stem (Meta Research, MIT)** — Fast hybrid time+frequency transformer separating Drums, Bass, Vocals, Piano, Guitar, and Keys/Other.
  - **Hybrid & DeFormer-S (12-Stem)** — Selective HTDemucs pre-pass gating DeFormer-S into up to 12 stems (Drums, Bass, Vocals, Piano, Acoustic Guitar, Electric Guitar, Wind/Brass, Pitched Percussion, Keys/Synth, Sitar, SFX, Strings).
- **Stage 1 — Neural Beat Grid, Bar Pivots & Tempo Straightening:**
  - **BeatThis! (CPJKU, MIT)** neural beat & downbeat tracking on Vulkan.
  - Interactive **Bar Pivots** (each carrying its own BPM and metrum) with proportional **Shadow Bars**, **Start / End** trim flags, and full Undo/Redo history.
  - **Phase-Locked Beat-Grid Tempo Straightening (`Signalsmith Stretch`):** warps all separated stems together to a constant target BPM with zero phase drift between drums, bass, and vocals.
- **Stage 2 — Studio Mixer, Karaoke & Practice Lab:**
  - Per-stem **Mute / Solo**, **Gain**, **Stereo Pan**, **3-Band Biquad EQ** (Low Shelf, Mid Peak, High Shelf), **Duck / Silence Region Painter** with click-free raised-cosine crossfades, **A/B Original Reference** toggle, **Metronome**, **Count-In** (0 / 1 / 2 bars), **Loop Trainer**, and **Real-Time Speed (50–150%) & Pitch Transpose (±12 st)** with formant preservation.
  - **1-Click Export Presets:** Custom Studio Mix, Karaoke (No Vocals), Acapella (Vocals Only), Guitar / Drums / Bass / Piano Minus-One, or Batch Individual Stems in **WAV 16 / 24 / 32-bit Float** and pure-C++ **RFC-9639 Lossless FLAC 16 / 24-bit** (zero external encoder dependencies).
- **Stem-Aware Chords, Key/Mode, Sections & CQT Spectrogram:**
  - Octave-downsampled Constant-Q Transform (`36 bins/octave`, `C1..B7`) with automatic **A4 tuning offset estimator** (detects 432 Hz / non-standard tuning).
  - Beat-synced Viterbi chord recognition (**Maj, Min, 7, Maj7, Min7, Sus2, Sus4, Dim, Aug, Slash Bass**), **Key & 7-Mode detection** (Major, Minor, Dorian, Mixolydian, Phrygian, Lydian, Harmonic Minor), and bar-level **Song Section** segmentation (Intro / Verse / Chorus / Bridge / Outro) — double-click any section to loop it.
  - Interactive **2-Octave Piano Keyboard**, **6-String Guitar Chord Fretboard**, Markdown/ChordPro chart exporter, and *Transcribe!*-style **CQT Spectrogram** synced to the timeline with live pitch/Hz crosshair.
- **Melodyne-Style Pitch Blob Editor, Scale-Locked Auto-Tune & Diatonic Harmonies:**
  - FFT-accelerated **pYIN + Viterbi** monophonic F0 tracker and note blob segmenter (leaves unvoiced consonants & sibilants untouched).
  - Drag pitch blobs vertically (snap to semitone/scale, hold `Alt` for free micro-tuning), drag edges to adjust timing, split/glue blobs, tweak per-blob pitch centering and vibrato scaling.
  - **Scale-Locked Auto-Tune** (Detected Key, Active Chord, Chromatic, Custom) with Retune Speed (`0–150 ms`), Amount, Vibrato Preservation, and **Formant Preservation / Shift**.
  - **Instant Diatonic Backing Harmonies:** generate studio-panned `+3rd`, `-3rd`, and `+5th` backing voices locked to the song's scale.
- **7 Built-In DAW Color Themes** (including **Impulse Tracker** and **Nordic Frost** light mode), persisted across sessions, plus self-contained `.stem` project bundles.

---

## Screenshots

### Welcome & Stage 1: Beat Pivots, Trim & Tempo Straightening

| Welcome Launcher | Stage 1 — Beat Grid, Pivots & Tempo Warp |
| :---: | :---: |
| ![Welcome](docs/screenshots/00_welcome_landing.png) | ![Stage 1 Beat & Warp](docs/screenshots/01_stage1_beat_warp.png) |

### Stage 2: Melodyne Pitch Editor, CQT Spectrogram & Export

| Melodyne Pitch Blobs & Scale-Locked Auto-Tune | *Transcribe!*-Style CQT Spectrogram |
| :---: | :---: |
| ![Pitch Editor](docs/screenshots/03_studio_pitch_editor.png) | ![CQT Spectrogram](docs/screenshots/04_studio_spectrogram.png) |

| Studio & Karaoke Export (WAV 16/24/32F & FLAC 16/24) |
| :---: |
| ![Export](docs/screenshots/05_studio_export.png) |

### Color Themes (7 Built-In Palettes)

| Impulse Tracker 2.14 | Nordic Frost (Light) |
| :---: | :---: |
| ![Impulse Tracker Theme](docs/screenshots/06_theme_impulse_tracker.png) | ![Nordic Frost Theme](docs/screenshots/07_theme_nordic_frost.png) |

*(Additional themes: Midnight Studio, Bitwig Carbon, Ableton Dark, Synthwave Neon, Tape Warmth.)*

---

## Architecture

```
Audio File (WAV / MP3 / FLAC / OGG)
   │
   ▼  miniaudio Decode + 44.1 kHz Resample
┌────────────────────────────────────────────────────────────────────────────┐
│ Stage 1 — Beat & Tempo Setup                                               │
│   BeatThis! (ggml-vulkan) ──► Bar Pivots, Shadow Grid, Start/End Trim      │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Stage 2 — Neural Stem Separation (ggml-vulkan)                             │
│   • Mel-Band RoFormer (60-band axial RoPE, MIT)  ──► Vocals + Instrumental │
│   • RoFormer + HTDemucs Hybrid                   ──► Clean Vocals + 5 Band │
│   • HTDemucs 6-Stem (MIT)                        ──► 6 Band Stems          │
│   • Hybrid / DeFormer-S                          ──► Up to 12 Stems        │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
┌─────────────────┐  ┌──────────────────────┐  ┌─────────────────────────────┐
│ Tempo Straighten│  │ Harmony & Structure  │  │ Pitch Lab (Melodyne/AT)     │
│ Signalsmith     │  │ Octave CQT (36/oct)  │  │ pYIN + Viterbi F0 Tracker   │
│ Phase-Locked    │  │ Viterbi Chords/Modes │  │ Formant-Preserving TD-PSOLA │
│ Beat-Grid Warp  │  │ Bar-Level SSM Blocks │  │ Scale-Locked AT & Harmonies │
└────────┬────────┘  └──────────┬───────────┘  └──────────────┬──────────────┘
         └──────────────────────┼─────────────────────────────┘
                                ▼
        Real-Time Studio Audio Engine (Mixer, 3-Band EQ, Duck Regions,
        Speed/Transpose, A/B Mix, Soft-Limiter) & WAV/FLAC/Project Export
```

---

## Building from Source

### 1. Prerequisites
- **C++20 compiler** (GCC 11+, Clang 15+, or MSVC 2022) & **CMake 3.22+**
- **Vulkan Loader & Drivers** (RADV / Mesa, NVIDIA, Intel, or MoltenVK)
- **Python 3.10+** (only needed once offline to download and convert upstream weights to `.gguf`; the C++ binaries have zero Python dependency at runtime)

### 2. Fetch Vendored Third-Party C++ Libraries
```bash
./scripts/setup_third_party.sh
```
Vendors `ggml`, `SDL3`, `Dear ImGui` (docking), `miniaudio`, `pocketfft`, `nlohmann/json`, `signalsmith-stretch`, and `signalsmith-linear` under `third_party/`.

### 3. Prepare Offline GGUF Models
```bash
python3 -m venv python/.venv
python/.venv/bin/pip install torch numpy huggingface_hub
python/.venv/bin/python python/scripts/prepare_models.py --output models
```
This downloads and converts the open-weight models into `models/` (`htdemucs-6s-f16.gguf`, `mel-band-roformer-vocal-f16.gguf`, `deformer-s-f16.gguf`, `beat-this-final0-f16.gguf`) and writes `models/manifest.json`.

### 4. Configure, Build & Verify
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure -V
```

---

## Usage

### Interactive Studio GUI (`stem`)
```bash
./build/stem
./build/stem path/to/song.mp3
./build/stem --theme impulse_tracker path/to/song.flac
./build/stem session.stem
```

### Headless CLI (`stem-cli`)
```bash
# Ultra-clean Karaoke track (24-bit lossless FLAC) using Mel-Band RoFormer
./build/stem-cli song.mp3 --separator roformer --preset karaoke --format flac24 -o song_karaoke.flac

# RoFormer + HTDemucs Hybrid: export all individual stems straightened to 120 BPM & transposed -2 semitones
./build/stem-cli song.wav --separator roformer-hybrid --warp-bpm 120 --transpose -2 --stems-dir ./out_stems --format wav24

# Drumless practice track at 85% speed + save portable .stem project bundle
./build/stem-cli song.mp3 --preset no-drums --speed 0.85 -o song_nodrums.wav --save-project song.stem
```

---

## Keyboard & Mouse Shortcuts

| Input | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `Numpad 0` | Jump playhead to true `0:00` beginning |
| `Numpad 1` / `Numpad 3` | Jump to Start/End (Stage 1) or Loop Start/End (Stage 2) |
| `Numpad /` | Toggle Loop Playback |
| `Ctrl+Z` / `Ctrl+Shift+Z` (or `Ctrl+Y`) | Undo / Redo (Bar Pivots, Duck Regions, Chord Overrides, Pitch Blobs) |
| `Ctrl+O` / `Ctrl+S` | Open Audio / Save `.stem` Project |
| `Mouse Wheel` (over timeline) | Zoom in/out anchored at mouse cursor |
| `Horizontal Wheel` / `Middle-Drag` | Scroll timeline (and pan pitch editor vertically) |
| `Double-click Section` | Loop that song section |
| `Right-click Chord` | Override detected chord root/quality |
| `Alt + Drag` Pitch Blob | Free micro-pitch adjustment (bypasses semitone snap) |

---

## Verification & Parity Benchmarks

Measured on **AMD RDNA3 (`RADV NAVI33`, `KHR_coopmat_m1`)** via `ctest --test-dir build --output-on-failure -V`:

| Component / Verification Suite | Metric / Result |
| :--- | :--- |
| **Vulkan Mel-Band RoFormer** vs PyTorch reference | `cosine_sim = 1.000000`, `max_abs_err = 0.000397` (`0.36s` / 1s window) |
| **Vulkan HTDemucs 6-Stem** vs PyTorch reference | `cosine_sim = 0.999997`, `max_abs_err = 0.003696` (`0.46s` / 7.8s window) |
| **Vulkan DeFormer FIS-RoPE** vs PyTorch reference | `cosine_sim = 0.999998`, `max_abs_err = 0.005378` |
| **Vulkan BeatThis!** vs PyTorch reference | `cosine_sim = 1.000000` (beats), `0.999999` (downbeats) |
| **RoFormer + HTDemucs Hybrid** (16.0s real stereo song) | `3.83s` total (`4.2×` faster than real-time, both models stacked) |
| **Phase-Locked Tempo Straightening** (`110/132 -> 120 BPM`) | `1.09 ms` max beat alignment error |
| **Pure-C++ FLAC 16/24 & WAV 16/24/32F** round-trip | `cosine_sim = 1.000000` (`max_abs_err = 0.000000` @ 24-bit) |
| **CQT Tuning / Chords / Modes / Sections** | `A=432 Hz` → `-31.97c` (`0.20c` err); exact `C Major`, `D Dorian`, 4-section SSM |
| **pYIN + Auto-Tune + Melodyne TD-PSOLA** | `72.65 -> 73.00` Auto-Tune snap; `+3st` blob shift `69.00 -> 71.97` |

---

## Open-Source & Open-Weight Attribution

- **Mel-Band RoFormer** (KimberleyJSN / lucidrains / ZFTurbo) — MIT License
- **HTDemucs 6-Stem** (Meta Research) — MIT License
- **BeatThis!** (CPJKU, Johannes Kepler University Linz) — MIT License
- **DeFormer** (Meta / Sony Research) — CC-BY-NC 4.0 weights
- **Signalsmith Stretch & Linear** (Geraint Luff) — MIT License
- **ggml & ggml-vulkan** — MIT License
- **SDL3, Dear ImGui, miniaudio, PocketFFT, nlohmann/json** — Permissive open-source licenses
