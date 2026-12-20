#!/usr/bin/env python3
"""Generate deterministic golden parity fixtures for Phase 2 C++20 & ggml-vulkan CTest suite.

Outputs into `--output` (default `../tests/golden`):
  - `models/`              : Miniature deterministic `.gguf` models + `manifest.json`
  - `golden_clip.wav`      : 5.0 s 120 BPM stereo 44.1 kHz multi-instrument reference clip
  - `golden_tensors.gguf`  : GGUF v3 F32 bundle of exact DSP & neural layer input/output tensors
                             (readable natively by C++ `gguf_init_from_file` with zero .npy parser!)
  - `golden_expected.mid`  : Reference SMF Type 1 MIDI file
  - `golden_manifest.json` : Tolerances (`cosine_sim >= 0.9995`, `max_abs_err`), expected BPM, and notes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = SCRIPT_DIR.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_models import prepare_tiny_ci  # noqa: E402
from midifier_ref.backends import (  # noqa: E402
    HarmonicPeakAmtBackend,
    OnsetAutocorrBeatBackend,
    ReferenceAdtofTinyNet,
    ReferenceBasicPitchTinyNet,
    ReferenceBeatTinyNet,
    ReferenceDeFormerTinyNet,
    SpectralBandSeparator,
)
from midifier_ref.dsp import (  # noqa: E402
    adtof_log_spec,
    beat_this_log_mel,
    istft_complex,
    stft_complex,
)
from midifier_ref.gguf_writer import GGMLType, GGUFReader, GGUFWriter  # noqa: E402
from midifier_ref.pipeline import MidifierPipeline, PipelineConfig  # noqa: E402
from midifier_ref.synth_fixture import synthesize_test_song  # noqa: E402


def generate_golden_suite(output_dir: Path, seed: int = 2026) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    prepare_tiny_ci(models_dir, seed=seed)

    # 1. Deterministic 5.0 s stereo test song
    stems = synthesize_test_song(duration_sec=5.0, sr=44100, bpm=120.0, seed=42)
    mix = stems["mix"]  # [2, 220500]
    wav_path = output_dir / "golden_clip.wav"
    sf.write(str(wav_path), mix.T, 44100)

    # 2. DSP Golden Tensors (1.0 s slice = 44,100 samples to keep fixture compact & fast)
    clip_1s = np.ascontiguousarray(mix[:, :44100], dtype=np.float32)  # [2, 44100]
    stft_1s = stft_complex(clip_1s, n_fft=4096, hop_length=1024, normalized=True, center=True)  # [2, 2049, 44]
    istft_1s = istft_complex(stft_1s, n_fft=4096, hop_length=1024, length=44100, normalized=True, center=True)
    mel_bt = beat_this_log_mel(clip_1s, sr=44100)  # [51, 128]
    log_adtof = adtof_log_spec(stems["drums"][:, :44100], sr=44100)  # [101, 84]

    # 3. Neural Graph Golden Input/Output Tensors (matching models/ deterministic weights)
    torch.manual_seed(seed)
    deformer_net = ReferenceDeFormerTinyNet().eval()
    beat_net = ReferenceBeatTinyNet().eval()
    bp_net = ReferenceBasicPitchTinyNet().eval()
    adtof_net = ReferenceAdtofTinyNet().eval()

    deformer_gguf = GGUFReader(models_dir / "deformer-s-f16.gguf")
    beat_gguf = GGUFReader(models_dir / "beat-this-final0-f16.gguf")

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        # BasicPitch Conv2D graph: [1, 1, 64, 264] -> onset[64, 88], frame[64, 88], contour[64, 264]
        bp_in_np = rng.uniform(0.0, 1.0, size=(1, 1, 64, 264)).astype(np.float32)
        bp_onset, bp_frame, bp_contour = bp_net(torch.from_numpy(bp_in_np))

        # ADTOF Conv2D + BiGRU graph: [1, T, 84] -> probs[T, 5]
        adtof_in_np = log_adtof[np.newaxis, :, : adtof_net.n_bands].astype(np.float32)
        if adtof_in_np.shape[2] < adtof_net.n_bands:
            adtof_in_np = np.pad(adtof_in_np, ((0, 0), (0, 0), (0, adtof_net.n_bands - adtof_in_np.shape[2])))
        adtof_probs = adtof_net(torch.from_numpy(adtof_in_np))

        # beat_this Rotary Transformer graph: [1, T, 128] + precomputed RoPE -> beat/downbeat logits
        bt_in_np = mel_bt[np.newaxis, :, :].astype(np.float32)
        bt_cos = torch.from_numpy(beat_gguf.load_tensor("rope.time_cos"))
        bt_sin = torch.from_numpy(beat_gguf.load_tensor("rope.time_sin"))
        bt_beat_logits, bt_downbeat_logits = beat_net(torch.from_numpy(bt_in_np), bt_cos, bt_sin)

        # DeFormer 12-stem De-Mix + FIS-RoPE graph: [1, 4, 64, 44] -> [12, 4, 64, 44]
        sub_spec = stft_1s[:, :64, :]  # [2, 64, 44]
        spec_ri_np = np.stack(
            [sub_spec[0].real, sub_spec[0].imag, sub_spec[1].real, sub_spec[1].imag],
            axis=0,
        )[np.newaxis, ...].astype(np.float32)  # [1, 4, 64, 44]
        fis_cos = torch.from_numpy(deformer_gguf.load_tensor("rope.fis_cos"))
        fis_sin = torch.from_numpy(deformer_gguf.load_tensor("rope.fis_sin"))
        deformer_masks = deformer_net(torch.from_numpy(spec_ri_np), fis_cos, fis_sin)

    # 4. Pack all golden tensors into a single F32 GGUF v3 file for C++ CTest
    gw = GGUFWriter("midifier.golden_fixtures")
    gw.add_string("general.name", "midifier-phase2-golden-parity")
    gw.add_float32("parity.fp16_min_cosine_sim", 0.9995)
    gw.add_float32("parity.fp32_max_abs_err", 1e-4)

    gw.add_tensor("dsp.clip_1s_stereo", clip_1s, GGMLType.F32)
    gw.add_tensor("dsp.stft_1s_real", np.ascontiguousarray(stft_1s.real, dtype=np.float32), GGMLType.F32)
    gw.add_tensor("dsp.stft_1s_imag", np.ascontiguousarray(stft_1s.imag, dtype=np.float32), GGMLType.F32)
    gw.add_tensor("dsp.istft_1s_recon", istft_1s, GGMLType.F32)
    gw.add_tensor("dsp.beat_this_log_mel", mel_bt, GGMLType.F32)
    gw.add_tensor("dsp.adtof_log_spec", log_adtof, GGMLType.F32)

    gw.add_tensor("nn.basic_pitch.input", bp_in_np, GGMLType.F32)
    gw.add_tensor("nn.basic_pitch.onset", bp_onset.squeeze(0).numpy(), GGMLType.F32)
    gw.add_tensor("nn.basic_pitch.frame", bp_frame.squeeze(0).numpy(), GGMLType.F32)
    gw.add_tensor("nn.basic_pitch.contour", bp_contour.squeeze(0).numpy(), GGMLType.F32)

    gw.add_tensor("nn.adtof.input", adtof_in_np.squeeze(0), GGMLType.F32)
    gw.add_tensor("nn.adtof.probs", adtof_probs.squeeze(0).numpy(), GGMLType.F32)

    gw.add_tensor("nn.beat_this.input", bt_in_np.squeeze(0), GGMLType.F32)
    gw.add_tensor("nn.beat_this.beat_logits", bt_beat_logits.squeeze(0).numpy(), GGMLType.F32)
    gw.add_tensor("nn.beat_this.downbeat_logits", bt_downbeat_logits.squeeze(0).numpy(), GGMLType.F32)

    gw.add_tensor("nn.deformer.spec_ri", spec_ri_np.squeeze(0), GGMLType.F32)
    gw.add_tensor("nn.deformer.stem_masks", deformer_masks.squeeze(0).numpy(), GGMLType.F32)

    tensors_path = gw.write(output_dir / "golden_tensors.gguf")

    # 5. Run end-to-end MIDI assembly on the synthetic clip to emit golden_expected.mid
    pipe = MidifierPipeline(
        separator=SpectralBandSeparator(),
        beat_tracker=OnsetAutocorrBeatBackend(),
        pitched_amt=HarmonicPeakAmtBackend(),
        drum_amt=HarmonicPeakAmtBackend(),
        config=PipelineConfig(allow_dsp_fallback=True),
    )
    session = pipe.run_array(mix, sr=44100, source_path=wav_path)
    mid_path = session.export_midi(output_dir / "golden_expected.mid")

    manifest = {
        "schema_version": 1,
        "seed": seed,
        "clip_wav": wav_path.name,
        "tensors_gguf": tensors_path.name,
        "expected_midi": mid_path.name,
        "tolerances": {
            "dsp_stft_max_abs_err": 1e-4,
            "dsp_istft_max_abs_err": 1e-4,
            "fp32_graph_min_cosine_sim": 0.9999,
            "fp16_graph_min_cosine_sim": 0.9995,
            "fp16_graph_max_abs_err": 2e-2,
        },
        "expected_song_metrics": {
            "ground_truth_bpm": 120.0,
            "detected_bpm": session.beat_grid.median_bpm,
            "beats_per_bar": session.beat_grid.beats_per_bar,
            "active_tracks": [
                {"stem": t.stem.slug, "channel_1idx": t.midi_channel + 1, "note_count": len(t.notes)}
                for t in session.tracks
                if not t.gated and t.notes
            ],
        },
    }
    manifest_path = output_dir / "golden_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export deterministic C++ golden parity fixtures")
    p.add_argument("--output", type=Path, default=Path("../tests/golden"), help="Target golden fixture directory")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    manifest_p = generate_golden_suite(args.output.resolve(), seed=args.seed)
    print(f"[dump_golden] Wrote C++ golden parity suite -> {manifest_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
