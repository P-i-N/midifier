#!/usr/bin/env python3
"""Convert PyTorch (.pt/.ckpt) and ONNX (.onnx) audio models into midifier GGUF v3 files.

Embeds:
  - Model weights (F32 for tiny Conv2D graphs, F16/Q8_0 for larger transformers;
    1D biases and LayerNorm/GroupNorm scales are always kept in F32 for numerical parity).
  - Architecture hyperparameters in GGUF metadata KVs.
  - Precomputed DSP windows/filterbanks (Hann window, Slaney Mel 128, madmom Log-Mel 84).
  - Precomputed fixed-window RoPE & FIS-RoPE cos/sin tables for pure ggml-vulkan MUL+ADD execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from midifier_ref.backends import ReferenceBeatTinyNet, ReferenceDeFormerTinyNet
from midifier_ref.dsp import madmom_log_filterbank, periodic_hann_window, slaney_mel_filterbank
from midifier_ref.gguf_writer import GGMLType, GGUFWriter
from midifier_ref.types import STEM_SLUGS, StemKind


def _choose_weight_type(name: str, arr: np.ndarray, default_type: GGMLType) -> GGMLType:
    """Keep 1D biases, norms, and tiny tensors in F32 to preserve Vulkan FP16 stability."""
    lower = name.lower()
    if arr.ndim <= 1 or arr.size < 256:
        return GGMLType.F32
    if any(tok in lower for tok in ("norm", "ln", "gn", "bn", "bias", "slot_scale", "slot_bias", "rope", "mel_fb", "log_fb", "window")):
        return GGMLType.F32
    if arr.ndim > 4:
        raise ValueError(f"Tensor '{name}' has {arr.ndim} dims ({arr.shape}); flatten/reshape to <=4D before GGUF export")
    return default_type


def _sanitize_state_dict(raw_obj: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract (state_dict_numpy, config_dict) from PyTorch checkpoint formats."""
    config: dict[str, Any] = {}
    if isinstance(raw_obj, torch.nn.Module):
        sd = raw_obj.state_dict()
    elif isinstance(raw_obj, dict):
        if "config" in raw_obj and isinstance(raw_obj["config"], dict):
            config = dict(raw_obj["config"])
        elif "hyper_parameters" in raw_obj and isinstance(raw_obj["hyper_parameters"], dict):
            config = dict(raw_obj["hyper_parameters"])

        if "model" in raw_obj and isinstance(raw_obj["model"], dict):
            sd = raw_obj["model"]
        elif "model_weights" in raw_obj and isinstance(raw_obj["model_weights"], dict):
            sd = raw_obj["model_weights"]
            if "model_info" in raw_obj and isinstance(raw_obj["model_info"], dict):
                config = dict(raw_obj["model_info"])
        elif "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
            sd = raw_obj["state_dict"]
        else:
            sd = {k: v for k, v in raw_obj.items() if torch.is_tensor(v) or isinstance(v, np.ndarray)}
    else:
        raise TypeError(f"Unsupported PyTorch checkpoint container: {type(raw_obj)}")

    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        clean_k = k.removeprefix("model.").removeprefix("module.")
        arr = v.detach().cpu().float().numpy() if torch.is_tensor(v) else np.asarray(v, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 4:
            # Collapse leading dims into dim 0 so ggml 4D tensor limit is respected
            lead = int(np.prod(arr.shape[:-3]))
            arr = arr.reshape(lead, *arr.shape[-3:])
        out[clean_k] = np.ascontiguousarray(arr, dtype=np.float32)
    return out, config


def _deformer_fis_rope_cos_sin(n_streams: int, n_tokens: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-axis FIS-RoPE cos/sin [n_streams * n_tokens, head_dim] matching deformer/model/layers.py."""
    axis_dim = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, axis_dim, 2, dtype=np.float32) / axis_dim))
    stream = np.repeat(np.arange(n_streams, dtype=np.float32)[:, None], n_tokens, axis=1)
    token = np.repeat(np.arange(n_tokens, dtype=np.float32)[None, :], n_streams, axis=0)
    flat = (stream * n_tokens + token).reshape(-1)
    tok_flat = token.reshape(-1)
    ids = np.stack([flat, tok_flat], axis=-1)  # [L, 2]
    angles = ids[..., None] * inv_freq[None, None, :]  # [L, 2, axis_dim/2]
    angles = np.repeat(angles, 2, axis=-1).reshape(ids.shape[0], head_dim)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _deformer_pick_head_dim(dim: int, target_head_dim: int = 64) -> int:
    legal = [h for h in range(1, dim + 1) if dim % h == 0 and (dim // h) % 4 == 0]
    best_h = min(legal, key=lambda h: (abs(dim // h - target_head_dim), -h))
    return dim // best_h


def export_deformer_gguf(
    checkpoint_or_module: str | Path | torch.nn.Module,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
    window_sec: float = 4.0,
    sr: int = 44100,
    n_fft: int = 4096,
    hop_length: int = 1024,
) -> Path:
    raw = torch.load(str(checkpoint_or_module), map_location="cpu", weights_only=False) if not isinstance(checkpoint_or_module, torch.nn.Module) else checkpoint_or_module
    tensors, config = _sanitize_state_dict(raw)

    seg_samples = int(config.get("segment_samples", round(window_sec * sr)))
    n_fft = int(config.get("nfft", n_fft))
    hop_length = int(config.get("hop_size", hop_length))

    writer = GGUFWriter("midifier.deformer")
    writer.add_string("general.name", "DeFormer-12Stem")
    writer.add_uint32("deformer.sample_rate", int(config.get("sample_rate", sr)))
    writer.add_uint32("deformer.n_fft", n_fft)
    writer.add_uint32("deformer.hop_length", hop_length)
    writer.add_uint32("deformer.window_samples", seg_samples)
    writer.add_uint32("deformer.num_stems", 12)
    writer.add_string_list("deformer.stems", [STEM_SLUGS[StemKind(i)] for i in range(12)])
    if config:
        writer.add_string("deformer.config_json", json.dumps(config, default=str))

    # DeFormer uses a rectangular STFT window + floored periodic Hann window for 4.0s chunk overlap-add
    writer.add_tensor("dsp.rect_window", np.ones(n_fft, dtype=np.float32), GGMLType.F32)
    ola_win = np.maximum(periodic_hann_window(seg_samples), np.float32(1e-2))
    writer.add_tensor("dsp.ola_hann_window", ola_win, GGMLType.F32)

    if isinstance(checkpoint_or_module, ReferenceDeFormerTinyNet):
        max_stft_frames = 1 + seg_samples // hop_length + 8
        fis_cos, fis_sin = ReferenceDeFormerTinyNet.build_fis_rope_tables(12, max_stft_frames, checkpoint_or_module.head_dim)
        writer.add_tensor("rope.fis_cos", fis_cos, GGMLType.F32)
        writer.add_tensor("rope.fis_sin", fis_sin, GGMLType.F32)
    else:
        # Compute exact (Fr, T) latent grid from DeFormerConfig & embed exact 2-axis FIS-RoPE tables
        import math

        stft_pad = hop_length - (seg_samples % hop_length)
        if ((seg_samples + stft_pad) // hop_length) % 2 == 0:
            stft_pad += hop_length
        n_time = (seg_samples + stft_pad) // hop_length + 1
        n_freq = n_fft // 2 + 1
        dims = list(config.get("dims", [4, 128, 256, 512]))
        ratios = list(config.get("band_ratios", [0.175, 0.392, 0.433]))
        strides = list(config.get("band_strides", [1, 4, 16]))
        kernels = list(config.get("band_kernels", [3, 4, 16]))
        for _ in range(len(dims) - 1):
            low_end = math.ceil(n_freq * ratios[0])
            mid_end = math.ceil(n_freq * (ratios[0] + ratios[1]))
            b_sizes = [low_end, mid_end - low_end, n_freq - mid_end]
            next_f = 0
            for nb, st, kr in zip(b_sizes, strides, kernels):
                tot = (kr - 1) if st == 1 else (-nb % st)
                next_f += (nb + tot - kr) // st + 1
            n_freq = next_f

        slot_width = int(config.get("slot_width", 512))
        demix_hd = _deformer_pick_head_dim(slot_width)
        t_cos, t_sin = _deformer_fis_rope_cos_sin(12, n_time, demix_hd)
        f_cos, f_sin = _deformer_fis_rope_cos_sin(12, n_freq, demix_hd)
        writer.add_uint32("deformer.latent_freq", n_freq)
        writer.add_uint32("deformer.latent_time", n_time)
        writer.add_uint32("deformer.stft_padding", stft_pad)
        writer.add_tensor("rope.demix_time_cos", t_cos, GGMLType.F32)
        writer.add_tensor("rope.demix_time_sin", t_sin, GGMLType.F32)
        writer.add_tensor("rope.demix_freq_cos", f_cos, GGMLType.F32)
        writer.add_tensor("rope.demix_freq_sin", f_sin, GGMLType.F32)

        for lvl_idx, c_dim in enumerate(reversed(dims[1:])):
            fus_hd = _deformer_pick_head_dim(int(c_dim))
            fc, fs = _deformer_fis_rope_cos_sin(2, n_time, fus_hd)
            writer.add_tensor(f"rope.fusion.{lvl_idx}.cos", fc, GGMLType.F32)
            writer.add_tensor(f"rope.fusion.{lvl_idx}.sin", fs, GGMLType.F32)

    for name, arr in sorted(tensors.items()):
        writer.add_tensor(name, arr, _choose_weight_type(name, arr, ggml_type))

    return writer.write(output_path)


def export_beat_this_gguf(
    checkpoint_or_module: str | Path | torch.nn.Module,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
    max_chunk_sec: float = 30.0,
) -> Path:
    raw = torch.load(str(checkpoint_or_module), map_location="cpu", weights_only=False) if not isinstance(checkpoint_or_module, torch.nn.Module) else checkpoint_or_module
    tensors, config = _sanitize_state_dict(raw)

    writer = GGUFWriter("midifier.beat_this")
    writer.add_string("general.name", "beat_this")
    writer.add_uint32("beat_this.sample_rate", 22050)
    writer.add_uint32("beat_this.n_fft", 1024)
    writer.add_uint32("beat_this.hop_length", 441)
    writer.add_uint32("beat_this.fps", 50)
    writer.add_uint32("beat_this.mel_bins", 128)

    transformer_dim = int(config.get("transformer_dim", 512))
    n_heads = int(config.get("n_heads", 16))
    if isinstance(checkpoint_or_module, ReferenceBeatTinyNet):
        transformer_dim = checkpoint_or_module.dim
        n_heads = checkpoint_or_module.n_heads
    head_dim = max(2, transformer_dim // max(1, n_heads))
    writer.add_uint32("beat_this.transformer_dim", transformer_dim)
    writer.add_uint32("beat_this.n_heads", n_heads)
    if config:
        writer.add_string("beat_this.config_json", json.dumps(config, default=str))

    writer.add_tensor("dsp.hann_window", periodic_hann_window(1024), GGMLType.F32)
    writer.add_tensor("dsp.slaney_mel_fb", slaney_mel_filterbank(), GGMLType.F32)

    max_frames = int(round(max_chunk_sec * 50.0)) + 16
    r_cos, r_sin = ReferenceBeatTinyNet.build_rope_tables(max_frames, head_dim)
    writer.add_tensor("rope.time_cos", r_cos, GGMLType.F32)
    writer.add_tensor("rope.time_sin", r_sin, GGMLType.F32)

    for name, arr in sorted(tensors.items()):
        writer.add_tensor(name, arr, _choose_weight_type(name, arr, ggml_type))

    return writer.write(output_path)


def export_basic_pitch_gguf(
    onnx_or_module: str | Path | torch.nn.Module,
    output_path: str | Path,
) -> Path:
    """Export Basic Pitch (~17k params) in full F32 precision."""
    writer = GGUFWriter("midifier.basic_pitch")
    writer.add_string("general.name", "BasicPitch-ICASSP2022")
    writer.add_uint32("basic_pitch.sample_rate", 22050)
    writer.add_uint32("basic_pitch.fft_hop", 256)
    writer.add_uint32("basic_pitch.window_samples", 43844)
    writer.add_uint32("basic_pitch.overlap_frames", 30)
    writer.add_float32("basic_pitch.annot_fps", 22050.0 / 256.0)

    if isinstance(onnx_or_module, torch.nn.Module):
        tensors, _ = _sanitize_state_dict(onnx_or_module)
    else:
        model = onnx.load(str(onnx_or_module))
        tensors = {}
        # Store topological ONNX op graph summary so C++ loader can inspect exact pad/stride attrs
        nodes_meta = [
            {"op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output)}
            for n in model.graph.node
        ]
        writer.add_string("basic_pitch.onnx_graph_json", json.dumps(nodes_meta))

        # Export clean canonical tensor names (<64 chars for GGML_MAX_NAME compliance)
        raw_inits = {init.name: np.ascontiguousarray(numpy_helper.to_array(init), dtype=np.float32) for init in model.graph.initializer}
        alias_map = {
            "bp.cqt.cos_kernel": "const_fold_opt__655",
            "bp.cqt.sin_kernel": "const_fold_opt__664",
            "bp.cqt.bias": "model_1/cq_t2010v2_1/conv1d_25;model_1/cq_t2010v2_1/conv1d_25",
            "bp.cqt.lowpass": "const_fold_opt__734",
            "bp.cqt.sqrt_len": "model_1/cq_t2010v2_1/Sqrt;model_1/cq_t2010v2_1/Sqrt",
            "bp.bn0.scale": "model_1/batch_normalization/FusedBatchNormV3;model_1/batch_normalization/FusedBatchNormV3",
            "bp.bn0.bias": "model_1/batch_normalization/FusedBatchNormV3;model_1/batch_normalization/FusedBatchNormV31",
            "bp.conv_onset1.w": "const_fold_opt__707",
            "bp.conv_onset1.b": "model_1/re_lu_3/Relu;model_1/re_lu_3/Relu;model_1/batch_normalization_3/FusedBatchNormV3;model_1/batch_normalization_3/FusedBatchNormV3;model_1/conv2d_4/BiasAdd/ReadVariableOp;model_1/conv2d_4/BiasAdd/ReadVariableOp;model_1/conv2d_4/BiasAdd;model_1/conv2d_4/BiasAdd;model_1/conv2d_2/Conv2D;model_1/conv2d_2/Conv2D;model_1/conv2d_4/Conv2D;model_1/conv2d_4/Conv2D",
            "bp.conv_contour1.w": "const_fold_opt__727",
            "bp.conv_contour1.b": "model_1/re_lu_1/Relu;model_1/re_lu_1/Relu;model_1/batch_normalization_2/FusedBatchNormV3;model_1/batch_normalization_2/FusedBatchNormV3;model_1/conv2d_1/BiasAdd/ReadVariableOp;model_1/conv2d_1/BiasAdd/ReadVariableOp;model_1/conv2d_1/BiasAdd;model_1/conv2d_1/BiasAdd;model_1/conv2d_1/Conv2D;model_1/conv2d_1/Conv2D",
            "bp.conv_contour2.w": "const_fold_opt__710",
            "bp.conv_contour2.b": "model_1/contours-reduced/BiasAdd/ReadVariableOp;model_1/contours-reduced/BiasAdd/ReadVariableOp",
            "bp.conv_note1.w": "const_fold_opt__738",
            "bp.conv_note1.b": "model_1/conv2d_2/BiasAdd/ReadVariableOp;model_1/conv2d_2/BiasAdd/ReadVariableOp",
            "bp.conv_note2.w": "const_fold_opt__702",
            "bp.conv_note2.b": "model_1/conv2d_3/BiasAdd/ReadVariableOp;model_1/conv2d_3/BiasAdd/ReadVariableOp",
            "bp.conv_onset2.w": "const_fold_opt__680",
            "bp.conv_onset2.b": "model_1/conv2d_5/BiasAdd/ReadVariableOp;model_1/conv2d_5/BiasAdd/ReadVariableOp",
        }
        for clean_name, orig_name in alias_map.items():
            if orig_name in raw_inits:
                arr = raw_inits[orig_name]
                if arr.ndim == 0:
                    arr = arr.reshape(1)
                elif clean_name == "bp.cqt.sqrt_len":
                    arr = arr.reshape(-1)
                tensors[clean_name] = arr

    for name, arr in sorted(tensors.items()):
        writer.add_tensor(name, arr, GGMLType.F32)

    return writer.write(output_path)


def export_adtof_gguf(
    checkpoint_or_module: str | Path | torch.nn.Module,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
) -> Path:
    raw = torch.load(str(checkpoint_or_module), map_location="cpu", weights_only=False) if not isinstance(checkpoint_or_module, torch.nn.Module) else checkpoint_or_module
    tensors, config = _sanitize_state_dict(raw)

    log_fb = madmom_log_filterbank()
    writer = GGUFWriter("midifier.adtof")
    writer.add_string("general.name", "ADTOF-FrameRNN")
    writer.add_uint32("adtof.sample_rate", 44100)
    writer.add_uint32("adtof.n_fft", 2048)
    writer.add_uint32("adtof.hop_length", 441)
    writer.add_uint32("adtof.fps", 100)
    writer.add_uint32("adtof.n_bands", int(log_fb.shape[0]))
    writer.add_float32_list("adtof.default_thresholds", [0.22, 0.24, 0.32, 0.22, 0.30])
    writer.add_int32_list("adtof.gm_base_pitches", [36, 38, 42, 45, 49])
    if config:
        writer.add_string("adtof.config_json", json.dumps(config, default=str))

    writer.add_tensor("dsp.hann_window", periodic_hann_window(2048), GGMLType.F32)
    writer.add_tensor("dsp.madmom_log_fb", log_fb, GGMLType.F32)

    for name, arr in sorted(tensors.items()):
        writer.add_tensor(name, arr, _choose_weight_type(name, arr, ggml_type))

    return writer.write(output_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Convert upstream checkpoint into midifier .gguf format")
    p.add_argument("--arch", choices=["deformer", "beat_this", "basic_pitch", "adtof"], required=True)
    p.add_argument("--input", type=Path, required=True, help="Input .pt / .ckpt / .onnx checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .gguf file")
    p.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    args = p.parse_args()

    dtype_map = {"f32": GGMLType.F32, "f16": GGMLType.F16, "q8_0": GGMLType.Q8_0}
    gtype = dtype_map[args.dtype]

    if args.arch == "deformer":
        out = export_deformer_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "beat_this":
        out = export_beat_this_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "basic_pitch":
        out = export_basic_pitch_gguf(args.input, args.output)
    else:
        out = export_adtof_gguf(args.input, args.output, ggml_type=gtype)

    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    print(f"[export_gguf] Exported {args.arch} -> {out} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
