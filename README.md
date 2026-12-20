# midifier

Turn full songs into human-feeling, multi-track General MIDI—locally on pure Vulkan.

`midifier` separates stereo audio into **12 instrument-family stems** ([DeFormer](https://github.com/facebookresearch/DeFormer)), extracts an accurate **beat, downbeat, and dynamic tempo map** ([beat_this](https://github.com/CPJKU/beat_this)), transcribes pitched stems and Channel 10 drums into expressive MIDI ([Basic Pitch](https://github.com/spotify/basic-pitch) + [ADTOF](https://github.com/xavriley/ADTOF-pytorch), with optional [MuScriptor](https://huggingface.co/DamRsn/muscriptor-gguf) support), and provides a single-executable **Dear ImGui DAW & Interactive Piano Roll** for Linux (SteamOS / AMD RDNA) and Windows.

See [docs/DESIGN.md](docs/DESIGN.md) for the full system architecture, GGUF model layout, and phased roadmap.

## Project Layout

* `docs/DESIGN.md` — System architecture, Vulkan execution model, and non-destructive editing spec
* `scripts/setup_third_party.sh` — Fetches vendored C/C++ build dependencies (`ggml`, `Vulkan-Headers`, `Shaderc`, `miniaudio`, `PocketFFT`, `nlohmann/json`) for 100% offline builds
* `python/` — Phase 1 reference pipeline, offline `.gguf` model converter (`prepare_models.py`), and C++ golden parity fixture generator (`uv`-managed)
* `src/core/` — Pure C++20 DSP, `ggml-vulkan` inference backends (`DeFormer`, `beat_this`, `Basic Pitch`, `ADTOF`), post-processing, and SMF Type 1 MIDI engine
* `src/cli/` — Headless `midifier-cli` pure-Vulkan converter & benchmark tool
* `tests/cpp/` — CTest numerical parity suite verifying `PocketFFT` and `ggml-vulkan` operators against Python/PyTorch golden tensors
* `src/app/` — `SDL3` + `Dear ImGui` (Vulkan) workstation UI, Piano Roll editor, and `miniaudio` + `TinySoundFont` synced mixer *(Phase 3)*

## Quick Start

### 1. Prepare Offline Models (`models/*.gguf` + SoundFont)

```bash
cd python
uv sync
uv run python scripts/prepare_models.py --output ../models
```

### 2. Build Native C++20 Pure-Vulkan CLI (`midifier-cli`)

```bash
./scripts/setup_third_party.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run pure-Vulkan Audio-to-MIDI conversion
./build/bin/midifier-cli path/to/song.mp3 -o output.mid --export-stems ./stems_out
```

### 3. Run Golden Parity & Unit Tests

```bash
uv run --directory python pytest
uv run --directory python python scripts/dump_golden.py --output ./tests/golden
ctest --test-dir build --output-on-failure
```

## License

`midifier` source code is released into the public domain under [The Unlicense](LICENSE). External model weights fetched into `models/` remain governed by their respective upstream licenses.
