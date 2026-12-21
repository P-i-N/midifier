# midifier

**Turn full songs into human-feeling, multi-track General MIDI — 100% locally on pure Vulkan.**

`midifier` is a native C++20 single-executable Audio-to-MIDI workstation and CLI for Linux (SteamOS / Desktop Linux, `<= GLIBC 2.38` portable) and Windows. Drop in any stereo mix (`.wav`, `.mp3`, `.flac`) and step through a guided 3-stage DAW workflow: **1. Beat & Trim** → **2. Stem Decomposition** → **3. Per-Track MIDI Transcription & Editing**, backed by sample-synced Audio + `TinySoundFont` MIDI playback and **7 DAW-inspired color themes**.

![Midifier Workstation — Track List, Per-Track MIDI Models & Interactive Piano Roll](docs/screenshots/03_stage3_tracks_pianoroll.png)

---

## Highlights

- **Pure Vulkan GPU Compute (`ggml-vulkan`)** — Runs on AMD RDNA (including Steam Deck / Steam Machine `RADV NAVI33`), NVIDIA, and Intel GPUs with **zero CUDA, Python, or PyTorch runtime dependencies**. Includes custom fused Vulkan `coopmat1` epilogues (`MUL_MAT_BIAS`, `MUL_MAT_BIAS_GELU_F16`, `MUL_MAT_BIAS_RES`, `NORM_MUL_ADD_F16`) and vectorized copy shaders.
- **Strictly Offline Native Binary** — Zero telemetry and zero network libraries linked into the C++ executables. All neural weights live in portable `.gguf` files alongside a bundled General MIDI SoundFont (`default_gm.sf2`).
- **3 Stem Separation Modes (Speed vs. 12-Stem Granularity)**:
  - **HTDemucs 6-Stem (Fast)** — ~35–50× faster (`~0.38s` per 7.8s window; `~1.6s` for 25s audio), separating *Drums, Bass, Vocals, Piano, Electric Guitar,* and *Keys & Synth (Other)*.
  - **Hybrid (Smart 12-Stem)** — Uses HTDemucs 6s as a fast full-song pre-pass to continuously extract *Drums, Bass, Vocals,* and *Piano* with zero timbre seams while scanning per-window *Guitar* and *Other* energy—running **DeFormer-S** selectively *only* on active windows & sub-stems and bypassing silent sections completely.
  - **DeFormer-S (Full 12-Stem)** — Full 12-stem latent De-Mix Transformer with 4-probe silent-stem auto-pruning (`< -54 dBFS`) and sibling cross-stem harmonic bleed suppression.
- **Per-Track MIDI Transcription Models** — Choose the optimal neural transcriber independently for each track (with automatic quiet-stem gain normalization so soft strings and pads aren't dropped):
  - **`Auto`** — Smart routing: **OpenVPI SOME** for *Vocals*, **Basic Pitch** for *Strings*, and **MuScriptor-Large** for polyphonic instruments & drums.
  - **`MuScriptor-Large (1.4B Q8_0)`** — Multi-instrument autoregressive Transformer for dense polyphonic piano, keys, guitars, bass, and drums.
  - **`OpenVPI SOME`** — Dedicated singing-voice & monophonic expressive melody Conformer (`~66×` real-time on Vulkan) with vibrato-tolerant pitch tracking, continuous pitch bends, and `< 1 ms` live threshold re-decoding.
  - **`Basic Pitch`** — Fast HCQT polyphonic transcriber excelling on quiet sustained strings, pads, expressive pitch bends, and live Onset/Frame threshold tuning.
  - **`ADTOF Drums`** — Dedicated 5-class drum RNN + STFT spectral kit splitting (Kick, Snare, Closed/Open Hi-Hat, Crash/Ride, High/Mid/Low Toms).
- **Guided 3-Stage DAW Workflow & Interactive Controls**:
  - **Stage 1 (Beat & Trim)**: `beat_this` tempo & meter detection with unified **Bar Pivots** (each owning its own BPM & time signature) and **Shadow Bars** (drag any shadow bar to live-tune its pivot's BPM; double-click to promote to a pivot), plus permanent `START` / `END` trim flags and full Undo/Redo.
  - **Stage 2 (Stems & Silence Painting)**: Audition stems with 8-LED segmented RMS meters, silence unwanted sections with the **Scissors** tool (or right-drag) before transcribing, and pre-select each track's MIDI model.
  - **Stage 3 (Quantized MIDI & Optional Piano Roll)**: Automatic quantization to your edited beat grid, resizable Piano Roll (hidden by default, toggle with `P`) with pitch-aligned Vulkan spectrogram, 3D piano keys, inline pitch labels, Layer-1 non-destructive manual note locks, classic Loop Start/End markers (`Numpad /`), and independent **Audio**, **MIDI**, and **Metronome** bus faders.
- **7 Built-in DAW Color Themes** — Switch live from the Palette icon, status bar pill, welcome screen, or `--theme <slug>` (persisted automatically in `~/.config/midifier/ui_prefs.cfg`).

---

## Visual Tour

### Welcome & Quick Theme Switcher

![Midifier Welcome Hero & Studio Theme Swatches](docs/screenshots/00_welcome_landing.png)

### Stage 1: Beat Pivots, Shadow Bars & Start/End Trim

Measure BPM and meter in `< 0.3s` with `beat_this`, drag gold **Pivot** diamonds to anchor downbeats, drag cyan **Shadow** bars to fine-tune the owning pivot's BPM live, and set permanent `START` / `END` trim flags so separation ignores intros and outros:

![Stage 1 — Beat Pivots, Shadow Bars & Trim Markers](docs/screenshots/01_stage1_beat_trim.png)

### Stage 2: Stem Inspection, Silence Painting & Per-Track Model Selection

Inspect separated waveforms with 8-LED RMS meters, paint red-hatched silence regions over bleed or unwanted sections (right-click a region to remove it), and pick the best MIDI model per track (`Auto`, `SOME`, `BasicP`, `MuScr`, `ADTOF`):

![Stage 2 — Separated Stems, Silence Painting & Per-Track Model Selector](docs/screenshots/02_stage2_stems_silence.png)

### Stage 3: Multi-Track MIDI, Piano Roll & Channel 10 Drum Map

Toggle the vertically resizable Piano Roll (`P`) to inspect auto-centered notes with inline pitch labels, ghost notes, pitch-aligned Vulkan spectrogram, and named General MIDI Channel 10 drum rows (shown here in **Tape Warmth** with the quiet-stems drawer expanded):

![Channel 10 General MIDI Drum Map & Quiet Stems Drawer — Tape Warmth Theme](docs/screenshots/04_drum_map_tape_warmth.png)

### 7 Studio Color Themes

Choose between **Midnight Studio**, **Bitwig Carbon**, **Ableton Graphite**, **Nordic Frost (Light)**, **Synthwave Neon**, **Tape Warmth**, and **Impulse Tracker**:

| Impulse Tracker (IT 2.14) | Nordic Frost (Light) |
|---|---|
| ![Impulse Tracker Theme](docs/screenshots/05_theme_impulse_tracker.png) | ![Nordic Frost Light Theme](docs/screenshots/06_theme_nordic_frost.png) |

| Bitwig Carbon | Tape Warmth |
|---|---|
| ![Bitwig Carbon Theme](docs/screenshots/07_theme_bitwig_carbon.png) | ![Tape Warmth Theme](docs/screenshots/04_drum_map_tape_warmth.png) |

---

## Pipeline & Per-Track Routing

```mermaid
flowchart LR
    A["Stereo Song (.wav / .mp3 / .flac)"] --> C["Stage 1: beat_this (Vulkan)\nBar Pivots, Shadow Bars & Trim"]
    C --> B["Stage 2: Stem Separator (Vulkan)\nHTDemucs 6s | Hybrid Smart 12s | DeFormer-S 12s"]
    B --> D["Track Review & Silence Masking\nRMS Gate (-45 dBFS) + Per-Track Model Picker"]
    D -->|"Vocals (Auto) / Mono"| S["OpenVPI SOME (Vulkan)\nSinging Conformer + Bends"]
    D -->|"Strings (Auto) / Quiet Pads"| F["Basic Pitch (Vulkan)\nHCQT Notes + Pitch Bend"]
    D -->|"Polyphonic & Drums (Auto)"| M["MuScriptor-Large (1.4B Q8_0)\nAuto-Normalized Multi-Instrument"]
    D -->|"Drums (Optional)"| E["ADTOF + Spectral Split\nGM Ch 10 Drum Kit"]
    S --> G["Post-Processor (< 2 ms)\nDe-Bleed + Quantize + Layer-1 Overlay"]
    F --> G
    M --> G
    E --> G
    G --> H["SMF Type 1 (.mid)\n.midifier Bundle / Real-Time SoundFont Mixer"]
```

| # | Stem Slug | Track Name | `Auto` AMT Model | Supported Models | MIDI Ch (1-idx) | Default GM Program (1-idx) | Pitch Bend |
|---:|---|---|---|---|---:|---|:---:|
| 0 | `drums` | Drums | `muscriptor` *(fallback: `adtof`)* | `muscriptor`, `adtof` | **10** | Standard Drum Kit | — |
| 1 | `bass` | Bass | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **2** | `034` Electric Bass (finger) | ±2 st |
| 2 | `vocals` | Vocals | **`some_vocal`** | `some_vocal`, `basic_pitch`, `muscriptor` | **3** | `053` Choir Aahs | ±2 st |
| 3 | `piano` | Piano | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **1** | `001` Acoustic Grand Piano | — |
| 4 | `ac_guitar` | Acoustic Guitar | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **4** | `026` Acoustic Guitar (steel) | ±2 st |
| 5 | `e_guitar` | Electric Guitar | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **5** | `030` Overdriven Guitar | ±2 st |
| 6 | `wind` | Wind & Brass | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **6** | `066` Alto Sax | ±2 st |
| 7 | `pitched_perc` | Pitched Percussion | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **7** | `012` Vibraphone | — |
| 8 | `keys` | Keys & Synth | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **8** | `005` Electric Piano 1 | — |
| 9 | `sitar` | Sitar *(unchecked by default)* | `muscriptor` | `muscriptor`, `basic_pitch`, `some_vocal` | **9** | `105` Sitar | ±2 st |
| 10 | `sfx` | SFX | *(audio only)* | — | **12** | `123` Seashore | — |
| 11 | `strings` | Strings | **`basic_pitch`** | `basic_pitch`, `muscriptor`, `some_vocal` | **11** | `049` String Ensemble 1 | ±2 st |

---

## Building from Source

### Prerequisites

- **C++20 compiler** (`GCC 12+`, `Clang 15+`, or `MSVC 2022+`) and **CMake 3.22+**
- **Vulkan 1.2+ driver** (`libvulkan.so.1` / `vulkan-1.dll`, e.g., Mesa RADV on SteamOS/Linux or AMD/NVIDIA/Intel Windows drivers)
- **SDL3** (uses system `SDL3` if installed, or pass `--with-sdl3` to `./scripts/setup_third_party.sh` to build statically from source)
- **[uv](https://docs.astral.sh/uv/)** (used once at offline-prep time to fetch upstream open-weight checkpoints and export `.gguf` models)

### 1. Prepare Offline `.gguf` Model Weights & General MIDI SoundFont

```bash
cd python
uv sync
uv run python scripts/prepare_models.py --output ../models
cd ..
```

Additional optional models can be exported directly with `python/scripts/export_gguf.py` (`--arch htdemucs`, `--arch some`, `--arch muscriptor_q8`, `--arch deformer`, `--arch beat_this`, `--arch basic_pitch`, `--arch adtof`) and registered in `models/manifest.json`.

### 2. Fetch Vendored C/C++ Sources & Compile Native Binaries

```bash
# Vendor ggml (+ Vulkan fusion patch), Vulkan-Headers, Shaderc, Dear ImGui (docking), TinySoundFont, miniaudio, PocketFFT, nlohmann/json
./scripts/setup_third_party.sh

# Configure & compile Release binaries (100% offline build)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This produces two standalone executables in `build/`:
- `build/midifier` — Interactive Vulkan Dear ImGui DAW Workstation & Piano Roll
- `build/midifier-cli` — Headless Vulkan batch converter & JSON benchmark tool

---

## Usage & Examples

### Interactive Workstation (`midifier`)

```bash
# Launch empty and drag-and-drop any .wav, .mp3, .flac, or .midifier file
./build/midifier

# Open a song directly with a specific DAW theme
./build/midifier --theme impulse_tracker ~/Music/full_song.mp3

# Re-open a saved portable .midifier session (instant load, cached posteriors intact)
./build/midifier ~/Projects/full_song.midifier

# Audition with a custom SoundFont (.sf2)
./build/midifier --soundfont ~/SoundFonts/FluidR3_GM.sf2 ~/Music/full_song.flac
```

Available `--theme` values: `midnight_studio`, `bitwig_carbon`, `ableton_dark`, `nordic_frost`, `synthwave_neon`, `tape_warmth`, `impulse_tracker`.

### Headless CLI Conversion (`midifier-cli`)

**Fast 6-Stem Separation (HTDemucs, ~35–50× faster):**

```bash
./build/midifier-cli song.mp3 -o song.mid \
  --separator htdemucs \
  --export-stems output/stems \
  --summary-json output/report.json
```

**Smart Hybrid 12-Stem Separation (HTDemucs Pre-Pass → Selective DeFormer-S):**

```bash
./build/midifier-cli song.flac -o song.mid \
  --separator hybrid --fast \
  --track-model vocals:some_vocal \
  --track-model strings:basic_pitch \
  --track-model drums:adtof
```

**Full DeFormer-S 12-Stem with Custom Stems & Quantization:**

```bash
./build/midifier-cli jazz_quartet.flac -o jazz_quartet.mid \
  --separator deformer --stems band \
  --quantize off --onset-threshold 0.38 --energy-gate-db -50.0
```

### Running the Test & Golden Parity Suites

`midifier` includes numerical golden-tensor parity checks verifying C++ `PocketFFT` and `ggml-vulkan` GPU kernels (Basic Pitch, ADTOF, beat_this, DeFormer-S, MuScriptor, HTDemucs 6s, and OpenVPI SOME) against PyTorch references (`cosine_sim >= 0.9999`), plus unit tests for `CommandHistory` undo/redo, Bar Pivots/Shadows, `.midifier` persistence, sample-synced SoundFont mixing, and offscreen Vulkan UI rendering:

```bash
# Run C++ Vulkan parity, workstation suite & GUI headless smoke test
ctest --test-dir build --output-on-failure -V

# Render offscreen 1600x960 Vulkan screenshots headlessly (no X11/Wayland needed)
./build/midifier --capture-screenshots ./screenshots_out --theme bitwig_carbon --open-audio path/to/song.wav
```

---

## Workstation Keyboard & Mouse Shortcuts

| Shortcut / Gesture | Action |
|---|---|
| `Space` | Play / Pause sample-synced Audio Stems + SoundFont MIDI transport |
| `C` | Toggle Metronome click (reveals independent Metronome volume fader) |
| `Numpad /` | Toggle looping between Loop Start / Loop End (or Start / End in Stage 1) |
| `Numpad 0` / `1` / `3` | Jump playhead to `0:00` / Song Start (or Loop Start) / Song End (or Loop End) |
| `Mouse Wheel` (in timeline) | Zoom horizontally anchored at mouse cursor (`Shift + Wheel` scrolls pitch in Piano Roll) |
| `Horizontal Wheel` / `Middle-Drag` | Pan timeline horizontally (2D horizontal + vertical pitch pan in Piano Roll) |
| `Double-Click` Shadow Bar (Stage 1) | Promote Shadow bar to a Bar Pivot with independent BPM & metrum |
| `Drag` Shadow Bar (Stage 1) | Live-tune the owning Pivot's BPM so bars lock precisely to audio |
| `1` / `2` (Stage 2/3 Tracks) | Switch timeline tool: **Seek** / **Silence Region Scissors** (or right-drag) |
| `P` | Show / Hide resizable bottom **Piano Roll** |
| `1` / `2` / `3` (Piano Roll) | Switch Piano Roll tool: **Select**, **Draw**, **Erase** |
| `Alt` (hold while dragging) | Temporarily bypass grid / bar snapping |
| `Double-Click` / `Right-Click` / `Del` | Draw note / Delete note or silence region / Remove selected Pivot or notes |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo Beat Pivot, Trim, and Piano Roll edits |
| `Ctrl+O` / `Ctrl+S` / `Ctrl+E` | Open Audio / Save `.midifier` Project / Export SMF Type 1 `.mid` |

---

## Repository Structure

- [docs/DESIGN.md](docs/DESIGN.md) — System architecture, GGUF tensor conventions, Vulkan memory budget, and non-destructive editing specification
- [scripts/setup_third_party.sh](scripts/setup_third_party.sh) — Fetches pinned C/C++ dependencies into `third_party/` and applies [scripts/patches/ggml_vulkan_fusions.patch](scripts/patches/ggml_vulkan_fusions.patch)
- [python/](python/) — Reference Python pipeline (`midifier_ref`), `.gguf` exporters (`scripts/export_gguf.py`, `scripts/prepare_models.py`), and golden parity generator
- [src/core/](src/core/) — C++20 audio I/O, `PocketFFT` DSP, `ggml-vulkan` models (`models.cpp`, `htdemucs.cpp`, `muscriptor.cpp`, `some_amt.cpp`), post-processing, SMF Type 1 writer, and `.midifier` project persistence
- [src/cli/](src/cli/) — Headless `midifier-cli` executable
- [src/app/](src/app/) — Real-time `AudioEngine` (`miniaudio` + `TinySoundFont`), `CommandHistory` undo/redo, 7-palette DAW theme engine (`theme.hpp`), custom DAW widgets (`daw_widgets.hpp`, `icons.hpp`), `WorkstationUI`, and `SDL3` + Vulkan entrypoint
- [tests/cpp/](tests/cpp/) — CTest numerical parity (`test_parity.cpp`) and workstation test suite (`test_phase3.cpp`)

---

## Upstream Models & Attribution

`midifier` builds upon the open-weights music information retrieval research community (`models/manifest.json` records exact checksums and licenses):

| Component | Upstream Project | Role in `midifier` | Upstream License |
|---|---|---|---|
| **HTDemucs 6-Stem** | [facebookresearch/demucs](https://github.com/facebookresearch/demucs) | Fast 6-stem separation & Hybrid pre-pass (`htdemucs-6s-f16.gguf`) | MIT |
| **DeFormer-S** | [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) | 12-stem latent De-Mix separation (`deformer-s-f16.gguf`) | MIT (code) / CC-BY-NC 4.0 (weights) |
| **beat_this** | [CPJKU/beat_this](https://github.com/CPJKU/beat_this) | DBN-free beat, downbeat & dynamic tempo tracking (`beat-this-final0-f16.gguf`) | MIT |
| **MuScriptor-Large** | [MuScriptor](https://huggingface.co/) | 1.4B Q8_0 multi-instrument polyphonic transcription (`muscriptor-large-q8_0.gguf`) | Open Weights |
| **OpenVPI SOME** | [openvpi/SOME](https://github.com/openvpi/SOME) | Singing-voice & monophonic expressive MIDI Conformer (`some-vocal-f16.gguf`) | MIT (code) / CC BY-NC-SA 4.0 (weights) |
| **Basic Pitch** | [spotify/basic-pitch](https://github.com/spotify/basic-pitch) | Polyphonic note & continuous pitch-bend transcription (`basic-pitch-f32.gguf`) | Apache-2.0 |
| **ADTOF** | [xavriley/ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) | 5-class drum onset activation (`adtof-f16.gguf`) + spectral kit splitting | BSD-3-Clause / MIT |
| **TimGM6mb** | Tim Brechbill / MuseScore (`TimGM6mb.sf2`) | Compact General MIDI preview SoundFont (`default_gm.sf2`) | GPLv2 |

## License

`midifier` source code is dedicated to the public domain under [The Unlicense](LICENSE). External model weights and SoundFonts downloaded into `models/` remain governed by their respective upstream licenses above.
