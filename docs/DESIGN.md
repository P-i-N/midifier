# `midifier` — System Architecture & Engineering Specification

**Goal:** Convert full stereo songs into clean, human-feeling, multi-track General MIDI songs locally via **pure Vulkan GPU inference**, packaged as a **strictly offline single executable** for Linux (SteamOS / AMD RDNA 3) and Windows with an interactive **Dear ImGui DAW & Piano Roll UI**.

---

## 1. Architectural Pillars

1. **12-Stem First Separation (`DeFormer`):** Separate stereo mixes (`44.1 kHz`) into 12 instrument-family stems (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`) before transcription. This solves polyphonic crowding and General MIDI track assignment upfront while keeping isolated audio stems available for sample-synced A/B auditioning.
2. **DBN-Free Beat & Tempo Tracking (`beat_this`):** Extract beat and downbeat timestamps directly from neural logits to construct an accurate musical bar/beat grid, time signature estimate, and dynamic MIDI tempo map (`SetTempo`).
3. **Pluggable AMT Interface (`IAmtBackend`):** Ship fast, lightweight specialist models on `ggml-vulkan` first—**Basic Pitch** (polyphonic pitched stems + continuous MPE/pitch-bend contours) + **ADTOF** (Channel 10 drums with stem-RMS velocity & spectral cymbal/tom splitting)—behind an interface ready for per-track or global **MuScriptor** GGUF high-accuracy transcription in Phase 4.
4. **Pure Vulkan Compute (`ggml-vulkan`), Zero Network Code:** All neural inference runs via statically linked `ggml` (`GGML_VULKAN=ON`) loading external `.gguf` files from a local `models/` folder prepared offline via a `uv`-managed Python script. No CUDA, no Python at runtime, and zero HTTP/TLS dependencies in C++.
5. **Interactive Piano Roll & Non-Destructive Cleanup:** Cache raw neural activations in memory so threshold, de-bleed, and soft-quantize adjustments re-compute in `< 2 ms`, paired with a full mouse-editable Piano Roll (move, resize, draw, delete, split/glue, velocity/pitch-bend lanes, spectrogram backdrop, and Command undo/redo) synced sample-accurately via `miniaudio` + `TinySoundFont`.

### Vulkan Context Isolation & WDDM Watchdog Safety
* `ggml-vulkan` runs on its own compute `VkInstance`/`VkDevice` on a background worker thread, separate from `SDL3` + `Dear ImGui`'s graphics `VkDevice`. On AMD RADV (SteamOS / Navi 33), hardware Asynchronous Compute Engines multiplex both without UI frame drops.
* Inference executes in bounded time chunks (`4.0 s` windows for `DeFormer`, `< 150 ms` per submit) so individual command buffers never trip Windows WDDM's `2.0 s` TDR GPU reset timeout.

---

## 2. End-to-End Processing Pipeline

```mermaid
flowchart LR
    In["Input Audio (WAV / MP3 / FLAC)"] --> Decode["miniaudio Decode (44.1 kHz Stereo)"]
    Decode --> DeFormer["DeFormer-S (ggml-vulkan, 4.0s Overlap-Add)"]
    Decode --> BeatThis["beat_this (ggml-vulkan, 50 fps Mel)"]

    BeatThis --> TempoMap["Tempo Map & Bar/Beat Grid"]
    DeFormer --> Stems["12 Stereo Audio Stems"]
    Stems --> Gate["RMS Energy Gate (Skip Silent Stems)"]

    Gate -->|"Pitched Stems"| BasicPitch["BasicPitchBackend (HCQT + CNN + Pitch Bend)"]
    Gate -->|"Drums Stem"| Adtof["AdtofBackend (Log-Mel + BiGRU + Stem Velocity)"]
    Gate -.->|"Phase 4 Optional"| MuScriptor["MuScriptorBackend (Conditioned Transformer)"]

    BasicPitch --> RawNotes["Raw Note & Contour Cache"]
    Adtof --> RawNotes
    MuScriptor -.-> RawNotes

    RawNotes --> Post["Live Post-Processor (De-Bleed, Thresholds, Soft Quantize)"]
    TempoMap --> Post
    Post --> Editor["Interactive Piano Roll & Undo Stack"]
    Stems --> Mixer["Sample-Synced Audio + TinySoundFont Mixer"]
    Editor --> Mixer
    Editor --> Export["SMF Type 1 (.mid) & Stem WAV Export"]
```

### Stem-to-General-MIDI Routing Table

| DeFormer Slot | Stem ID | Default AMT Backend | MIDI Ch. (1-idx / 0-idx) | Default GM Program (0-idx / 1-idx) | Pitch Bend | Default Policy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `drums` | `AdtofBackend` | `10` / `9` | GM Standard Drum Kit (`0`) | Off | Active if RMS > gate |
| `1` | `bass` | `BasicPitchBackend` | `2` / `1` | `33` / `34` Electric Bass (finger) | On (`±2 st`) | Optional mono-priority |
| `2` | `vocals` | `BasicPitchBackend` | `3` / `2` | `52` / `53` Choir Aahs (or `80` Lead 1) | On (`±2 st`) | Optional mono-priority |
| `3` | `piano` | `BasicPitchBackend` | `1` / `0` | `0` / `1` Acoustic Grand Piano | Off | Polyphonic |
| `4` | `ac_guitar` | `BasicPitchBackend` | `4` / `3` | `25` / `26` Acoustic Guitar (steel) | On (`±2 st`) | Polyphonic |
| `5` | `e_guitar` | `BasicPitchBackend` | `5` / `4` | `29` / `30` Overdriven Guitar | On (`±2 st`) | Polyphonic |
| `6` | `wind` | `BasicPitchBackend` | `6` / `5` | `65` / `66` Alto Sax (or `73` Flute) | On (`±2 st`) | Polyphonic |
| `7` | `pitched_perc` | `BasicPitchBackend` | `7` / `6` | `11` / `12` Vibraphone | Off | Polyphonic |
| `8` | `keys` | `BasicPitchBackend` | `8` / `7` | `4` / `5` Electric Piano 1 | Off | De-bleed vs. `piano` |
| `9` | `sitar` | `BasicPitchBackend` | `9` / `8` | `104` / `105` Sitar | On (`±2 st`) | Active if RMS > gate |
| `10` | `sfx` | *None (Skipped)* | — | — | — | Audio-only lane by default |
| `11` | `strings` | `BasicPitchBackend` | `11` / `10` | `48` / `49` String Ensemble 1 | On (`±2 st`) | Polyphonic |

---

## 3. DSP & `ggml-vulkan` Execution Design

1. **CPU `PocketFFT` for STFT / iSTFT Front-Ends:**
   * Computing a `4096`-point STFT and iSTFT across a `4-minute` `44.1 kHz` stereo song on CPU via single-header `PocketFFT` takes `< 10 ms` and guarantees IEEE-754 `float32` parity with `torch.stft` / `torch.istft`.
   * GPU bandwidth and RDNA 3 WMMA (`VK_KHR_cooperative_matrix`) compute are reserved strictly for encoder, transformer attention, and decoder tensor graphs.
2. **Precomputed Filterbanks & Fixed-Window Rotary Tables in `.gguf`:**
   * **`DeFormer-S` (`46.0M` params, `FP16` ~95 MB; optional `DeFormer-M` `152.5M`):** Fixed `4.0 s` windows (`176,400` samples at `44.1 kHz`, `50%` overlap with Hann window crossfade; `n_fft = 4096`, `hop = 1024`). Precomputed **FIS-RoPE** `cos`/`sin` tables are stored directly as constant tensors in `deformer-s-f16.gguf`, executing on `ggml-vulkan` via standard elementwise `MUL` + `ADD` without custom SPIR-V shaders.
   * **`beat_this` (`final0` `20.3M` params default, optional `small0`):** Mono `22.05 kHz` audio → `1024`-pt STFT (`hop = 441`, `50 fps`) → `128`-bin Slaney Mel matrix stored in `.gguf` → `log(1 + 1000 * x)` → SpecTNT frequency/time alternating rotary blocks + 6-layer rotary transformer (`dim = 512`) in `30 s` overlapping chunks → DBN-free max-pool peak picking (`±70 ms`, threshold `0.5`).
   * **`BasicPitchBackend` (`basic-pitch-f32.gguf`, `< 1 MB`):** Harmonic CQT (`22.05 kHz`, 3 bins/semitone, harmonics `[0.5, 1, 2, 3, 4, 5]`) + Conv2D stack outputting `onset[T, 88]`, `frame[T, 88]`, and `contour[T, 264]`, extracting notes plus fine pitch-bend curves.
   * **`AdtofBackend` (`adtof-f16.gguf`, `~4 MB`):** `84`-bin `madmom`-style Log-Mel (`44.1 kHz`, `hop = 441`, `100 fps`) + Conv2D + BiGRU outputting 5 drum classes (`Kick 36`, `Snare 38`, `Closed HH 42`, `Tom 47/45`, `Cymbal 49/51`), augmented with isolated-stem onset RMS velocity estimation and spectral Crash/Ride & Tom pitch splitting.

---

## 4. Two-Layer Non-Destructive Post-Processing & Editing

Each track maintains:
* **Layer 0 (`RawTrackTranscription`):** Immutable posteriorgrams / raw detected notes + pitch contours.
* **Auto-Derived Notes (`TrackCleanupParams`):** Recomputed in `< 2 ms` whenever sliders move:
  1. RMS stem energy gate (`-60 dB` to `-20 dB`).
  2. Cross-stem harmonic bleed suppression across sibling groups (`piano` ↔ `keys`, `ac_guitar` ↔ `e_guitar`, `vocals` ↔ `wind` ↔ `strings`; default `12 dB` dominance threshold within `±25 ms`).
  3. Minimum note length (`ms`), velocity threshold/curve, gap healing, and optional monophonic priority (`bass`, `vocals`).
  4. Beat-grid soft quantization (`0–100%` strength toward `beat_this` subdivisions: `1/4`, `1/8`, `1/16`, `1/8T`, `1/16T`, or `Auto`).
* **Layer 1 (`UserEditOverlay` & `CommandHistory`):** Any note manually moved, resized, drawn, split/glued, or deleted in the Piano Roll is marked `user_locked` (or tombstoned by `raw_note_id`). Adjusting Layer 0 sliders updates all unlocked notes live without clobbering manual edits until **"Reset Track Edits"** is invoked.

### Project Session Storage
* **Fast Workspace Save (`project.midifier.json` + cached `stems/` directory):** Instant `Ctrl+S` without rewriting hundreds of megabytes of separated WAVs.
* **Portable Bundle Export (`.midifier` archive):** Single-file ZIP bundle packing `project.midifier.json`, `RawTrackTranscription` binary blobs, and FLAC/WAV stems for moving sessions across machines.

---

## 5. Offline `models/` Specification & Licensing

Prepared via `uv run python/scripts/prepare_models.py --output ./models` and discovered at `./models`, `--models-dir`, `$XDG_DATA_HOME/midifier/models`, or `%APPDATA%\midifier\models`:

* `manifest.json` — schema versions, SHA-256 checksums, default thresholds
* `deformer-s-f16.gguf` (optional `deformer-m-f16.gguf` via `--deformer-variant m`)
* `beat-this-final0-f16.gguf` (optional `beat-this-small0-f16.gguf` via `--fast`)
* `basic-pitch-f32.gguf`
* `adtof-f16.gguf`
* `muscriptor-small-q8_0.gguf` (Phase 4 optional `--with-muscriptor`)
* `soundfonts/default_gm.sf2`

All `midifier` code is dedicated to the public domain ([The Unlicense](../LICENSE)), and all C/C++ libraries (`ggml`, `SDL3`, `Dear ImGui`, `miniaudio`, `TinySoundFont`, `PocketFFT`) use permissive licenses (`MIT`, `MIT-0`, `zlib`, `BSD-3`). External model checkpoints stay strictly outside the repository and binary.

---

## 6. Phased Roadmap

1. **Phase 1:** Python Reference Pipeline (`uv`), GGUF Exporter (`export_gguf.py`, `prepare_models.py`), and Golden Parity Test Generator (`dump_golden.py`).
2. **Phase 2:** `midifier_core` C++20 Engine & `midifier-cli` on Pure Vulkan (`ggml-vulkan`), verified layer-by-layer against Phase 1 golden fixtures.
3. **Phase 3:** `midifier` Interactive ImGui DAW Workstation (`SDL3` + Vulkan + `miniaudio` + `TinySoundFont` + Interactive Piano Roll & Undo Stack).
4. **Phase 4:** `MuScriptorBackend` High-Accuracy GGUF integration & Linux/Windows single-binary release packaging.
