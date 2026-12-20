# midifier

Turn full songs into human-feeling, multi-track General MIDI—locally on pure Vulkan.

`midifier` separates stereo audio into **12 instrument-family stems** ([DeFormer](https://github.com/facebookresearch/DeFormer)), extracts an accurate **beat, downbeat, and dynamic tempo map** ([beat_this](https://github.com/CPJKU/beat_this)), transcribes pitched stems and Channel 10 drums into expressive MIDI ([Basic Pitch](https://github.com/spotify/basic-pitch) + [ADTOF](https://github.com/xavriley/ADTOF-pytorch), with optional [MuScriptor](https://huggingface.co/DamRsn/muscriptor-gguf) support), and provides a single-executable **Dear ImGui DAW & Interactive Piano Roll** for Linux (SteamOS / AMD RDNA) and Windows.

See [docs/DESIGN.md](docs/DESIGN.md) for the full system architecture, GGUF model layout, and phased roadmap.

## Project Layout

* `docs/DESIGN.md` — System architecture, Vulkan execution model, and non-destructive editing spec
* `python/` — Phase 1 reference pipeline, offline `.gguf` model converter (`prepare_models.py`), and C++ golden parity fixture generator (`uv`-managed)
* `src/core/` — Pure C++20 DSP, `ggml-vulkan` inference backends, post-processing, and SMF Type 1 MIDI engine *(Phase 2)*
* `src/cli/` — Headless `midifier-cli` batch converter & benchmark tool *(Phase 2)*
* `src/app/` — `SDL3` + `Dear ImGui` (Vulkan) workstation UI, Piano Roll editor, and `miniaudio` + `TinySoundFont` synced mixer *(Phase 3)*

## Quick Start (Phase 1 Reference & Model Prep)

```bash
cd python
uv sync

# Download & convert checkpoints + General MIDI SoundFont into ../models/
uv run scripts/prepare_models.py --output ../models

# Run reference Audio-to-MIDI pipeline on an audio file
uv run midifier-ref path/to/song.mp3 -o output.mid --export-stems ./stems_out
```

## License

`midifier` source code is released into the public domain under [The Unlicense](LICENSE). External model weights fetched into `models/` remain governed by their respective upstream licenses.
