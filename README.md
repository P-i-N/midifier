# midifier

**Turn full songs into human-feeling, multi-track General MIDI — 100% locally on pure Vulkan.**

`midifier` is a native C++20 single-executable Audio-to-MIDI workstation and CLI for Linux (SteamOS / Desktop Linux) and Windows. Drop in any stereo mix (`.wav`, `.mp3`, `.flac`) and `midifier` separates it into **12 instrument-family stems**, tracks **beats, downbeats, and dynamic tempo changes**, transcribes **polyphonic pitched instruments with continuous pitch-bend** alongside **spectral-split Channel 10 drums**, and opens an interactive **Dear ImGui DAW & Piano Roll** with sample-synced Audio ↔ SoundFont MIDI A/B crossfading.

![Midifier 4-Zone Vulkan Workstation Overview](docs/screenshots/01_workstation_overview.png)

---

## Highlights

- **Pure Vulkan GPU Inference (`ggml-vulkan`)** — Runs on AMD RDNA (including Steam Deck / Steam Machine RADV), NVIDIA, and Intel GPUs with **zero CUDA, Python, or PyTorch runtime dependencies** and `< 750 MB` VRAM footprint.
- **Strictly Offline Native Binary** — Zero telemetry, zero HTTP/TLS/network libraries linked into the C++ executables. All neural weights live in portable `.gguf` files alongside a bundled General MIDI SoundFont (`default_gm.sf2`).
- **12-Stem Instrument Separation + Bleed Suppression** — Powered by Meta **DeFormer-S**, isolating *Drums, Bass, Vocals, Piano, Acoustic Guitar, Electric Guitar, Wind & Brass, Pitched Percussion, Keys & Synth, Sitar, SFX,* and *Strings*, with cross-stem harmonic bleed suppression.
- **Human-Feeling Tempo & Expressive MIDI** — **beat_this** extracts DBN-free beats, downbeats, time signature, and dynamic tempo maps so soft quantization (`0–100%`) tightens timing without destroying swing or rubato. **Basic Pitch** extracts 1/3-semitone continuous pitch-bend curves (slides, scoops, vibrato), while **ADTOF** + STFT spectral splitting distinguishes Kick, Snare, Closed/Open Hi-Hat, Crash/Ride Cymbals, and High/Mid/Low Toms with stem-RMS dynamics.
- **Non-Destructive 2-Layer Piano Roll Editing** — Dragging Track Inspector cleanup sliders (`Layer 0`) recomputes unlocked auto-detected notes from cached neural posteriors in **`< 2 ms`** without clobbering any notes you manually drew, moved, resized, velocity-sculpted, or deleted (`Layer 1`), backed by a full `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo stack.
- **Sample-Synced Audio ↔ MIDI A/B Crossfader** — Audition separated audio stems against `TinySoundFont` General MIDI synthesis off a single atomic `44.1 kHz` sample clock (`A` = 100% Audio, `B` = 50/50 Blend, `M` = 100% MIDI).

---

## Visual Tour

### 1. 4-Zone Dockable Workstation & Pitch-Aligned Vulkan Spectrogram

The default workspace docks the **Transport & Pipeline Bar**, **12-Stem Arrangement Timeline** (with `beat_this` bar/beat ruler, stereo peak waveforms, and overlaid mini-MIDI note bars), **Interactive Piano Roll**, and **Track Inspector**. Enabling **Spectrogram** projects the active stem's STFT magnitudes directly onto the 128 MIDI pitch rows as a hardware Vulkan texture so fundamental ridges and vibrato sit pixel-for-pixel behind their transcribed notes:

![Workstation Overview — Alto Sax Melody, Pitch-Aligned Spectrogram & Continuous Pitch Bend](docs/screenshots/01_workstation_overview.png)

### 2. Channel 10 General MIDI Drum Map & Transient Alignment

Selecting the **Drums** stem automatically switches the Piano Roll keyboard gutter to named **General MIDI Channel 10 Drum Map** rows (`36 Bass Drum 1`, `38 Acoustic Snare`, `42 Closed Hi-Hat`, `46 Open Hi-Hat`, `48 Hi-Mid Tom`, `49 Crash Cymbal 1`, `51 Ride Cymbal 1`) with per-hit RMS velocity stalks:

![Channel 10 General MIDI Drum Map Editor](docs/screenshots/02_drum_map_editor.png)

### 3. Interactive Piano Roll Editing & Non-Destructive Layer-1 Locks

Draw new notes (`[2] Draw` or double-click), box-select, drag to move/resize with beat-subdivision snapping (`Alt` to free-drag), split (`S`), glue (`G`), or brush velocities and pitch bends. Manually edited notes display a gold top-left **Layer-1 lock indicator** and remain untouched when you adjust `Onset Threshold`, `Energy Gate`, or `Quantize Strength` in the Track Inspector:

![Interactive Piano Roll Editing, Ghost Notes & Layer-1 Note Locking](docs/screenshots/03_piano_roll_editing.png)

---

## Pipeline & 12-Stem MIDI Routing

```mermaid
flowchart LR
    A["Stereo Song (.wav / .mp3 / .flac)"] --> B["DeFormer-S (Vulkan)\n12-Stem Separation"]
    A --> C["beat_this (Vulkan)\nBeats, Downbeats & Tempo Map"]
    B --> D["RMS Energy Gate\n(-45 dBFS default)"]
    D -->|"Drums Stem"| E["ADTOF + Spectral Split\nGM Ch 10 Drum Kit"]
    D -->|"10 Pitched Stems"| F["Basic Pitch (Vulkan)\nNotes + Continuous Pitch Bend"]
    C --> G["Post-Processor (< 2 ms)\nDe-Bleed + Soft Quantize + Layer-1 Overlay"]
    E --> G
    F --> G
    G --> H["SMF Type 1 (.mid)\n.midifier Bundle / Real-Time SoundFont Mixer"]
```

| # | Stem Slug | Track Name | Default Backend | MIDI Ch (1-idx) | Default GM Program (1-idx) | Pitch Bend | Mono Priority | Sibling De-Bleed Group |
|---:|---|---|---|---:|---|:---:|:---:|---|
| 0 | `drums` | Drums | `adtof` | **10** | Standard Drum Kit | — | — | — |
| 1 | `bass` | Bass | `basic_pitch` | **2** | `034` Electric Bass (finger) | ±2 st | Yes | — |
| 2 | `vocals` | Vocals | `basic_pitch` | **3** | `053` Choir Aahs | ±2 st | Yes | `sustained_melody` |
| 3 | `piano` | Piano | `basic_pitch` | **1** | `001` Acoustic Grand Piano | — | — | `piano_keys` |
| 4 | `ac_guitar` | Acoustic Guitar | `basic_pitch` | **4** | `026` Acoustic Guitar (steel) | ±2 st | — | `guitars` |
| 5 | `e_guitar` | Electric Guitar | `basic_pitch` | **5** | `030` Overdriven Guitar | ±2 st | — | `guitars` |
| 6 | `wind` | Wind & Brass | `basic_pitch` | **6** | `066` Alto Sax | ±2 st | — | `sustained_melody` |
| 7 | `pitched_perc` | Pitched Percussion | `basic_pitch` | **7** | `012` Vibraphone | — | — | — |
| 8 | `keys` | Keys & Synth | `basic_pitch` | **8** | `005` Electric Piano 1 | — | — | `piano_keys` |
| 9 | `sitar` | Sitar | `basic_pitch` | **9** | `105` Sitar | ±2 st | — | — |
| 10 | `sfx` | SFX | *(gated audio)* | **12** | `123` Seashore | — | — | — |
| 11 | `strings` | Strings | `basic_pitch` | **11** | `049` String Ensemble 1 | ±2 st | — | `sustained_melody` |

---

## Building from Source

### Prerequisites

- **C++20 compiler** (`GCC 12+`, `Clang 15+`, or `MSVC 2022+`) and **CMake 3.22+**
- **Vulkan 1.2+ driver** (`libvulkan.so.1` / `vulkan-1.dll`, e.g., Mesa RADV on SteamOS/Linux or AMD/NVIDIA/Intel Windows drivers)
- **SDL3** (uses system `SDL3` if installed, or pass `--with-sdl3` to `./scripts/setup_third_party.sh` to build statically from source)
- **[uv](https://docs.astral.sh/uv/)** (used once offline-prep time to fetch upstream open-weight checkpoints and export `.gguf` models)

### 1. Prepare Offline `.gguf` Model Weights & General MIDI SoundFont

```bash
cd python
uv sync
uv run python scripts/prepare_models.py --output ../models
cd ..
```

This populates `models/` (`~140 MB` total) with `manifest.json`, `deformer-s-f16.gguf`, `beat-this-final0-f16.gguf`, `basic-pitch-f32.gguf`, `adtof-f16.gguf`, and `soundfonts/default_gm.sf2`.

### 2. Fetch Vendored C/C++ Sources & Compile Native Binaries

```bash
# Vendor ggml, Vulkan-Headers, Shaderc, Dear ImGui (docking), TinySoundFont, miniaudio, PocketFFT, nlohmann/json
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

### Example 1: Interactive Workstation Workflow (`midifier`)

Launch the workstation empty (and drag-and-drop any `.mp3`, `.wav`, `.flac`, `.midifier`, or `.sf2` file onto the window), or pass a song directly on the command line:

```bash
# Transcribe an audio song on GPU and open it in the interactive Piano Roll
./build/midifier ~/Music/full_song.mp3

# Re-open a saved portable .midifier session (instant load, cached neural posteriors intact)
./build/midifier ~/Projects/full_song.midifier

# Audition with a custom SoundFont (.sf2)
./build/midifier --soundfont ~/SoundFonts/FluidR3_GM.sf2 ~/Music/full_song.flac
```

**Typical 30-second cleanup workflow inside the workstation:**
1. Press **`Space`** to start playback, then tap **`A`** (100% separated audio stems), **`B`** (50/50 sample-synced blend), and **`M`** (100% SoundFont MIDI) to spot any stem needing cleanup.
2. Click a lane in the **12-Stem Arrangement Timeline** (e.g., *Wind & Brass* or *Piano*) and drag **Onset Threshold** or **Quantize Strength** in the **Track Inspector** — unlocked notes update in `< 2 ms`.
3. Switch to **`[2] Draw`** (or double-click empty grid space) in the **Interactive Piano Roll** to add missing notes, drag note edges to resize, brush the **Velocity** lane, or reshape the **Bend** curve.
4. Press **`Ctrl+S`** to save a self-contained `.midifier` project bundle (preserving separated stems, neural posteriors, and manual edits), and **`Ctrl+E`** to export a multi-track **SMF Type 1 `.mid`** file for Ableton Live, Reaper, Logic, FL Studio, or hardware synths.

---

### Example 2: Headless Full-Song Conversion & Stem Export (`midifier-cli`)

Convert a stereo recording into a multi-track Standard MIDI File (Type 1), export all active separated stereo WAV stems, and write a timing/track report JSON:

```bash
./build/midifier-cli "kings_of_swing_clip.mp3" \
  -o output/kings_of_swing.mid \
  --export-stems output/kings_of_swing_stems \
  --summary-json output/kings_of_swing_report.json
```

Example output on an **AMD Steam Machine (`RADV NAVI33` RDNA 3 GPU)**:

```text
[midifier-cli] Compute Backend : Vulkan (AMD Steam Machine (RADV NAVI33))
[midifier-cli] Models Directory: /home/deck/GitHub/midifier/models
[midifier-cli] Wrote output/kings_of_swing.mid | 141.48 BPM (2/4) | 2 active tracks, 70 MIDI notes
[midifier-cli] Timings: separation=77.26s, beat=0.10s, amt=0.27s, post=0.0001s (total=77.64s)
```

Excerpt from the generated `kings_of_swing_report.json`:

```json
{
  "gpu_device": "AMD Steam Machine (RADV NAVI33)",
  "vulkan_enabled": true,
  "sample_rate": 44100,
  "duration_sec": 8.0,
  "median_bpm": 141.479,
  "time_signature": "2/4",
  "num_beats": 20,
  "num_downbeats": 9,
  "tracks": [
    {
      "stem": "drums",
      "name": "Drums",
      "midi_channel_1idx": 10,
      "gm_program_1idx": 1,
      "rms_db": -22.33,
      "gated": false,
      "note_count": 49,
      "pitch_bend_points": 0
    },
    {
      "stem": "wind",
      "name": "Wind & Brass",
      "midi_channel_1idx": 6,
      "gm_program_1idx": 66,
      "rms_db": -17.87,
      "gated": false,
      "note_count": 21,
      "pitch_bend_points": 135
    }
  ]
}
```

---

### Example 3: Genre-Specific CLI Recipes

**Expressive Jazz / Acoustic Soloists** — preserve micro-timing rubato (`--quantize off`), capture subtle ghost notes (`--onset-threshold 0.38`), and keep dynamic `beat_this` tempo changes:

```bash
./build/midifier-cli jazz_quartet.flac -o jazz_quartet.mid \
  --quantize off \
  --onset-threshold 0.38 \
  --frame-threshold 0.25 \
  --energy-gate-db -50.0
```

**Tight Pop / Electronic / Rock Production** — snap strongly to a `1/16` grid (`--quantize-strength 0.85`) and export a single constant median BPM (`--fixed-tempo`) for easy DAW loop slicing:

```bash
./build/midifier-cli synthpop_track.wav -o synthpop_track.mid \
  --quantize 1/16 \
  --quantize-strength 0.85 \
  --fixed-tempo
```

**Quiet Background Parts (Pads / Fingerpicked Guitar)** — lower the stem RMS gate so low-level accompaniment stems are transcribed rather than gated:

```bash
./build/midifier-cli ballad.mp3 -o ballad.mid --energy-gate-db -58.0
```

---

### Example 4: Running the Test & Golden Parity Suites

`midifier` includes numerical golden-tensor parity checks verifying C++ `PocketFFT` and `ggml-vulkan` GPU kernels against the Python reference pipeline (`cosine_sim >= 0.99999`), plus unit tests for `CommandHistory` undo/redo, `.midifier` persistence, sample-synced SoundFont mixing, and offscreen Vulkan UI rendering:

```bash
# 1. Run Python reference pipeline & GGUF exporter tests
uv run --offline --directory python pytest -q

# 2. (Optional) Regenerate golden parity fixture tensors
uv run --offline --directory python python scripts/dump_golden.py --output ../tests/golden

# 3. Run C++ Vulkan parity, Audio/SoundFont mixer, Undo/Redo & GUI headless smoke tests
ctest --test-dir build --output-on-failure -V
```

You can also render offscreen `1600x960` Vulkan screenshots of any audio file or `.midifier` project headlessly (no X11/Wayland display server required):

```bash
./build/midifier --capture-screenshots ./screenshots_out --open-audio path/to/song.wav
```

---

## Workstation Keyboard & Mouse Shortcuts

| Shortcut / Gesture | Action |
|---|---|
| `Space` | Play / Pause sample-synced Audio Stems + SoundFont MIDI transport |
| `A` / `B` / `M` | Snap A/B Crossfader to **100% Audio**, **50/50 Blend**, or **100% MIDI** |
| `1` / `2` / `3` | Switch Piano Roll tool: **Select**, **Draw (Pencil)**, **Erase** |
| `Double-Click` (empty grid) | Draw and audition a new locked MIDI note |
| `Drag` note body / edges | Move selected notes in time & pitch / resize note start or end |
| `Alt` (hold while dragging) | Temporarily bypass beat-subdivision grid snapping |
| `Shift + Click` / Box-Drag | Multi-select MIDI notes |
| `Right-Click` / `Delete` | Delete hovered or selected note(s) |
| `S` / `G` | **Split** selected note(s) at playhead / **Glue** selected notes |
| `Ctrl+A` | Select all notes in the focused track |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo Piano Roll edits (`Ctrl+Y` also supported) |
| `Ctrl + MouseWheel` | Zoom timeline or Piano Roll horizontally around cursor |
| `Ctrl + Shift + MouseWheel` | Zoom Piano Roll pitch row height vertically |
| `Ctrl+O` / `Ctrl+S` / `Ctrl+E` | Open Audio / Save `.midifier` Project / Export SMF Type 1 `.mid` |

---

## Repository Structure

- [docs/DESIGN.md](docs/DESIGN.md) — Complete system architecture, GGUF tensor conventions, Vulkan memory budget, and non-destructive editing specification
- [scripts/setup_third_party.sh](scripts/setup_third_party.sh) — Fetches pinned C/C++ dependencies into `third_party/` for offline builds
- [python/](python/) — Reference Python pipeline (`midifier_ref`), `.gguf` model converter (`scripts/export_gguf.py`, `scripts/prepare_models.py`), and golden parity generator (`scripts/dump_golden.py`)
- [src/core/](src/core/) — C++20 audio I/O, `PocketFFT` STFT/CQT/Mel DSP, `ggml-vulkan` inference models, post-processing, SMF Type 1 writer, and `.midifier` project persistence
- [src/cli/](src/cli/) — Headless `midifier-cli` executable
- [src/app/](src/app/) — Real-time sample-synced `AudioEngine` (`miniaudio` + `TinySoundFont`), `CommandHistory` undo/redo, 4-zone `WorkstationUI`, and `SDL3` + Vulkan entrypoint
- [tests/cpp/](tests/cpp/) — CTest numerical parity (`test_parity.cpp`) and workstation test suite (`test_phase3.cpp`)

---

## Upstream Models & Attribution

`midifier` builds upon the open-weights music information retrieval research community (`models/manifest.json` records exact sources and licenses):

| Component | Upstream Project | Role in `midifier` | Upstream License |
|---|---|---|---|
| **DeFormer-S** | [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) | 12-stem music source separation (`deformer-s-f16.gguf`) | MIT (code) / CC-BY-NC 4.0 (weights) |
| **beat_this** | [CPJKU/beat_this](https://github.com/CPJKU/beat_this) | DBN-free beat, downbeat & dynamic tempo tracking (`beat-this-final0-f16.gguf`) | MIT |
| **Basic Pitch** | [spotify/basic-pitch](https://github.com/spotify/basic-pitch) | Polyphonic note & continuous pitch-bend transcription (`basic-pitch-f32.gguf`) | Apache-2.0 |
| **ADTOF** | [xavriley/ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) | 5-class drum onset activation (`adtof-f16.gguf`) + spectral kit splitting | BSD-3-Clause / MIT |
| **TimGM6mb** | Tim Brechbill / MuseScore (`TimGM6mb.sf2`) | Compact General MIDI preview SoundFont (`default_gm.sf2`) | GPLv2 |

## License

`midifier` source code is dedicated to the public domain under [The Unlicense](LICENSE). External model weights and SoundFonts downloaded into `models/` remain governed by their respective upstream licenses above.
