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


def export_muscriptor_gguf(
    lm_model: torch.nn.Module,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
    name_label: str = "MuScriptor",
) -> Path:
    """Export a PyTorch MuScriptor LMModel into DamRsn/muscriptor-gguf v1 GGUF schema."""
    sd = lm_model.state_dict()
    mel_cond = lm_model.condition_provider.conditioners["self_wav"]
    dim = int(lm_model.dim)
    num_layers = int(len(lm_model.transformer.layers))
    num_heads = int(lm_model.transformer.layers[0].self_attn.num_heads)
    head_dim = dim // num_heads
    dim_ff = int(lm_model.transformer.layers[0].linear1.weight.shape[0])
    card = int(lm_model.card)

    writer = GGUFWriter("muscriptor")
    writer.add_string("general.name", name_label)
    writer.add_uint32("muscriptor.format_version", 1)
    writer.add_uint32("muscriptor.embedding_length", dim)
    writer.add_uint32("muscriptor.block_count", num_layers)
    writer.add_uint32("muscriptor.attention.head_count", num_heads)
    writer.add_uint32("muscriptor.attention.head_dim", head_dim)
    writer.add_uint32("muscriptor.feed_forward_length", dim_ff)
    writer.add_uint32("muscriptor.vocab_size", card)
    writer.add_uint32("muscriptor.initial_token_id", int(lm_model.initial_token_id))
    writer.add_uint32("muscriptor.logit_mask_start", min(card, 1393))
    writer.add_float32("muscriptor.attention.layer_norm_epsilon", 1e-5)
    writer.add_float32("muscriptor.position_embedding.max_period", float(lm_model.transformer.max_period))
    writer.add_uint32("muscriptor.audio.sample_rate", int(mel_cond.sample_rate))
    writer.add_uint32("muscriptor.audio.n_fft", int(mel_cond.mel_spec_transform.n_fft))
    writer.add_uint32("muscriptor.audio.hop_length", int(mel_cond.hop_length))
    writer.add_uint32("muscriptor.audio.frame_rate", int(mel_cond.frame_rate))
    writer.add_uint32("muscriptor.audio.n_mels", int(mel_cond.dim))
    writer.add_float32("muscriptor.audio.log_eps", float(mel_cond.eps))

    def np_f32(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].detach().cpu().float().numpy(), dtype=np.float32)

    # Conditioners (always F32 for exact log-mel & class embedding numerics)
    writer.add_tensor("cond.dataset_name.weight", np_f32("condition_provider.conditioners.dataset_name.embed.weight"), GGMLType.F32)
    writer.add_tensor("cond.instrument_group.weight", np_f32("condition_provider.conditioners.instrument_group.embed.weight"), GGMLType.F32)
    # PyTorch mel_scale.fb is [n_freqs, n_mels]; transpose to [n_mels, n_freqs] -> GGUF ne=(n_freqs, n_mels)
    writer.add_tensor("cond.mel_fb.weight", np.ascontiguousarray(np_f32("condition_provider.conditioners.self_wav.mel_spec_transform.mel_scale.fb").T), GGMLType.F32)
    writer.add_tensor("cond.stft_window", np_f32("condition_provider.conditioners.self_wav.mel_spec_transform.spectrogram.window"), GGMLType.F32)
    writer.add_tensor("cond.proj.bias", np_f32("condition_provider.conditioners.self_wav.output_proj.bias"), GGMLType.F32)
    writer.add_tensor("cond.proj.weight", np_f32("condition_provider.conditioners.self_wav.output_proj.weight"), GGMLType.F32)

    # Token embedding, final norm, LM head
    emb_type = GGMLType.F16 if ggml_type != GGMLType.F32 else GGMLType.F32
    writer.add_tensor("token_embd.weight", np_f32("emb.weight"), emb_type)
    writer.add_tensor("output.weight", np_f32("linear.weight"), ggml_type)
    writer.add_tensor("output_norm.bias", np_f32("out_norm.bias"), GGMLType.F32)
    writer.add_tensor("output_norm.weight", np_f32("out_norm.weight"), GGMLType.F32)

    # Transformer blocks
    for i in range(num_layers):
        p = f"transformer.layers.{i}"
        writer.add_tensor(f"blk.{i}.attn_norm.weight", np_f32(f"{p}.norm1.weight"), GGMLType.F32)
        writer.add_tensor(f"blk.{i}.attn_norm.bias", np_f32(f"{p}.norm1.bias"), GGMLType.F32)
        writer.add_tensor(f"blk.{i}.attn_qkv.weight", np_f32(f"{p}.self_attn.in_proj_weight"), ggml_type)
        writer.add_tensor(f"blk.{i}.attn_out.weight", np_f32(f"{p}.self_attn.out_proj.weight"), ggml_type)
        writer.add_tensor(f"blk.{i}.ffn_norm.weight", np_f32(f"{p}.norm2.weight"), GGMLType.F32)
        writer.add_tensor(f"blk.{i}.ffn_norm.bias", np_f32(f"{p}.norm2.bias"), GGMLType.F32)
        writer.add_tensor(f"blk.{i}.ffn_up.weight", np_f32(f"{p}.linear1.weight"), ggml_type)
        writer.add_tensor(f"blk.{i}.ffn_down.weight", np_f32(f"{p}.linear2.weight"), ggml_type)

    return writer.write(output_path)


def requantize_muscriptor_gguf_q8_0(src_gguf: str | Path, dst_gguf: str | Path) -> Path:
    """Re-quantize a DamRsn/muscriptor-gguf v1 F16 file to Q8_0 via mmap (halves VRAM & ~1.9x faster decode)."""
    import mmap
    import struct
    from midifier_ref.gguf_writer import GGUFValueType, quantize_q8_0

    src_p = Path(src_gguf)
    dst_p = Path(dst_gguf)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    with src_p.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if mm[:4] != b"GGUF":
                raise ValueError(f"Invalid GGUF magic in {src_p}")
            ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
            pos = 24

            def rstr(p: int) -> tuple[str, int]:
                (length,) = struct.unpack_from("<Q", mm, p)
                return mm[p + 8 : p + 8 + length].decode("utf-8"), p + 8 + length

            def rval(p: int, vt: int) -> tuple[Any, int]:
                if vt == GGUFValueType.UINT32:
                    return struct.unpack_from("<I", mm, p)[0], p + 4
                if vt == GGUFValueType.INT32:
                    return struct.unpack_from("<i", mm, p)[0], p + 4
                if vt == GGUFValueType.FLOAT32:
                    return struct.unpack_from("<f", mm, p)[0], p + 4
                if vt == GGUFValueType.BOOL:
                    return struct.unpack_from("<?", mm, p)[0], p + 1
                if vt == GGUFValueType.STRING:
                    return rstr(p)
                if vt == GGUFValueType.UINT64:
                    return struct.unpack_from("<Q", mm, p)[0], p + 8
                if vt == GGUFValueType.INT64:
                    return struct.unpack_from("<q", mm, p)[0], p + 8
                if vt == GGUFValueType.FLOAT64:
                    return struct.unpack_from("<d", mm, p)[0], p + 8
                if vt == GGUFValueType.ARRAY:
                    et, cnt = struct.unpack_from("<IQ", mm, p)
                    p += 12
                    items = []
                    for _ in range(cnt):
                        v, p = rval(p, et)
                        items.append(v)
                    return items, p
                raise ValueError(f"Unsupported GGUF value type {vt}")

            meta: dict[str, tuple[int, Any]] = {}
            for _ in range(n_kv):
                k, pos = rstr(pos)
                (vt,) = struct.unpack_from("<I", mm, pos)
                pos += 4
                val, pos = rval(pos, vt)
                meta[k] = (vt, val)

            alignment = int(meta["general.alignment"][1]) if "general.alignment" in meta else 32
            recs: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                name, pos = rstr(pos)
                (nd,) = struct.unpack_from("<I", mm, pos)
                pos += 4
                ne = struct.unpack_from(f"<{nd}Q", mm, pos)
                pos += 8 * nd
                gt, off = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                recs.append((name, tuple(int(d) for d in ne), int(gt), int(off)))
            data_start = (pos + alignment - 1) & ~(alignment - 1)

            writer = GGUFWriter(str(meta.get("general.architecture", (8, "muscriptor"))[1]))
            for k, (vt, v) in meta.items():
                if k == "general.architecture":
                    continue
                if vt == GGUFValueType.UINT32:
                    writer.add_uint32(k, int(v))
                elif vt == GGUFValueType.INT32:
                    writer.add_int32(k, int(v))
                elif vt == GGUFValueType.FLOAT32:
                    writer.add_float32(k, float(v))
                elif vt == GGUFValueType.BOOL:
                    writer.add_bool(k, bool(v))
                elif vt == GGUFValueType.STRING:
                    writer.add_string(k, str(v))
                elif vt == GGUFValueType.ARRAY and isinstance(v, list) and all(isinstance(x, str) for x in v):
                    writer.add_string_list(k, v)

            # Stream tensor-by-tensor: quantize large linear matrices to Q8_0, preserve small/norm/cond tensors verbatim
            for name, ne, gt, off in recs:
                shape_np = tuple(reversed(ne))
                n_elems = int(np.prod(shape_np))
                if gt == int(GGMLType.F32):
                    arr = np.frombuffer(mm, dtype=np.float32, count=n_elems, offset=data_start + off).reshape(shape_np)
                elif gt == int(GGMLType.F16):
                    arr = np.frombuffer(mm, dtype=np.float16, count=n_elems, offset=data_start + off).reshape(shape_np)
                else:
                    raise ValueError(f"Unexpected source tensor type {gt} for {name}")

                quantize_this = (
                    (name.startswith("blk.") and name.endswith(".weight") and ("norm" not in name))
                    or name == "output.weight"
                )
                if quantize_this and shape_np[-1] % 32 == 0:
                    writer.add_tensor(name, arr.astype(np.float32), GGMLType.Q8_0)
                else:
                    writer.add_tensor(name, arr.copy(), GGMLType(gt))
                del arr

            return writer.write(dst_p)
        finally:
            mm.close()


def export_htdemucs_gguf(
    checkpoint_path: str | Path,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
) -> Path:
    """Export official Meta HTDemucs 6-stem checkpoint (.th) to midifier GGUF v3."""
    import math
    import sys
    import types

    # Stub unused optional training dependencies so vendor demucs imports cleanly offline
    for mod_name in ("openunmix", "openunmix.filtering", "julius", "dora", "dora.log"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["openunmix.filtering"].wiener = None  # type: ignore[attr-defined]
    sys.modules["dora.log"].fatal = lambda *a, **k: None  # type: ignore[attr-defined]

    vendor_demucs = Path(__file__).resolve().parent.parent / ".vendor" / "demucs"
    if vendor_demucs.is_dir() and str(vendor_demucs) not in sys.path:
        sys.path.insert(0, str(vendor_demucs))

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    kw = dict(ckpt["kwargs"])
    sd = ckpt["state"]

    sr = int(kw.get("samplerate", 44100))
    n_fft = int(kw.get("nfft", 4096))
    hop = n_fft // 4
    seg_samples = int(kw.get("segment") * sr)
    depth = int(kw.get("depth", 4))
    channels = int(kw.get("channels", 48))
    t_layers = int(kw.get("t_layers", 5))
    t_heads = int(kw.get("t_heads", 8))
    t_max_period = float(kw.get("t_max_period", 10000.0))
    sources = list(kw.get("sources", ["drums", "bass", "other", "vocals", "guitar", "piano"]))
    freq_emb_scale = float(kw.get("freq_emb", 0.2))
    emb_scale = float(kw.get("emb_scale", 10.0))

    writer = GGUFWriter("midifier.htdemucs")
    writer.add_string("general.name", "HTDemucs-6Stem")
    writer.add_uint32("htdemucs.sample_rate", sr)
    writer.add_uint32("htdemucs.n_fft", n_fft)
    writer.add_uint32("htdemucs.hop_length", hop)
    writer.add_uint32("htdemucs.segment_samples", seg_samples)
    writer.add_uint32("htdemucs.depth", depth)
    writer.add_uint32("htdemucs.channels", channels)
    writer.add_uint32("htdemucs.t_layers", t_layers)
    writer.add_uint32("htdemucs.t_heads", t_heads)
    writer.add_uint32("htdemucs.n_sources", len(sources))
    writer.add_float32("htdemucs.freq_emb_scale", freq_emb_scale)
    writer.add_string("htdemucs.sources_json", json.dumps(sources))

    # Precomputed periodic Hann window for STFT/iSTFT
    hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32).numpy()
    writer.add_tensor("dsp.hann_window", hann, GGMLType.F32)

    # Precomputed 2D sinusoidal positional embedding for freq bottleneck [8*336, 384] -> PyTorch (t1*fr, C)
    le_spec = int(math.ceil(seg_samples / hop))  # 336
    fr_lat = (n_fft // 2) // (4**depth)          # 8
    d_model = channels * (2 ** (depth - 1))      # 384
    t_lat = seg_samples
    for _ in range(depth):
        t_lat = int(math.ceil(t_lat / 4))        # 1344

    # Exact match to demucs/transformer.py create_2d_sin_embedding(d_model, height=fr_lat, width=le_spec)
    pe_2d = np.zeros((d_model, fr_lat, le_spec), dtype=np.float32)
    half_d = d_model // 2
    div_term = np.exp(np.arange(0.0, half_d, 2, dtype=np.float64) * -(math.log(t_max_period) / half_d))
    pos_w = np.arange(0.0, le_spec, dtype=np.float64)[:, None]
    pos_h = np.arange(0.0, fr_lat, dtype=np.float64)[:, None]
    pe_2d[0:half_d:2, :, :] = np.sin(pos_w * div_term).T[:, None, :]
    pe_2d[1:half_d:2, :, :] = np.cos(pos_w * div_term).T[:, None, :]
    pe_2d[half_d::2, :, :] = np.sin(pos_h * div_term).T[:, :, None]
    pe_2d[half_d + 1::2, :, :] = np.cos(pos_h * div_term).T[:, :, None]
    # rearrange "c fr t1 -> (t1 fr) c"
    pos_2d_seq = np.ascontiguousarray(pe_2d.transpose(2, 1, 0).reshape(le_spec * fr_lat, d_model), dtype=np.float32)
    writer.add_tensor("pos_emb_2d", pos_2d_seq, GGMLType.F32)

    # Exact match to demucs/transformer.py create_sin_embedding(t_lat, d_model) -> [t_lat, d_model]
    pos_t = np.arange(t_lat, dtype=np.float64)[:, None]
    adim = np.arange(half_d, dtype=np.float64)[None, :]
    phase = pos_t / (t_max_period ** (adim / (half_d - 1)))
    pos_1d_seq = np.ascontiguousarray(np.concatenate([np.cos(phase), np.sin(phase)], axis=-1), dtype=np.float32)
    writer.add_tensor("pos_emb_1d", pos_1d_seq, GGMLType.F32)

    for k, v in sd.items():
        arr = v.detach().cpu().float().numpy()
        # Pre-scale freq_emb.embedding.weight by (emb_scale * freq_emb_scale) -> [512, 48] -> transpose [48, 512]
        if k == "freq_emb.embedding.weight":
            scaled = np.ascontiguousarray((arr * (emb_scale * freq_emb_scale)).T, dtype=np.float32)
            writer.add_tensor("freq_emb.scaled", scaled, GGMLType.F32)
            continue

        # Split cross-attention in_proj_weight / in_proj_bias into contiguous Q and KV projections
        if k.endswith(".cross_attn.in_proj_weight"):
            base = k[:-len("in_proj_weight")]
            wq = np.ascontiguousarray(arr[:d_model, :], dtype=np.float32)
            wkv = np.ascontiguousarray(arr[d_model:, :], dtype=np.float32)
            writer.add_tensor(base + "q_weight", wq, ggml_type)
            writer.add_tensor(base + "kv_weight", wkv, ggml_type)
            continue
        if k.endswith(".cross_attn.in_proj_bias"):
            base = k[:-len("in_proj_bias")]
            writer.add_tensor(base + "q_bias", np.ascontiguousarray(arr[:d_model], dtype=np.float32), GGMLType.F32)
            writer.add_tensor(base + "kv_bias", np.ascontiguousarray(arr[d_model:], dtype=np.float32), GGMLType.F32)
            continue

        # Pre-pack ConvTranspose2d(k=(8,1), s=(4,1)) and ConvTranspose1d(k=8, s=4) weights
        # PyTorch shape: [Cin, Cout, 8, 1] or [Cin, Cout, 8] -> patch matrix [8 * Cout, Cin] (two halves of 4*Cout)
        if k.endswith(".conv_tr.weight"):
            if arr.ndim == 4:
                arr = arr[:, :, :, 0]  # [Cin, Cout, 8]
            cin, cout, ks = arr.shape
            assert ks == 8
            # Order [2_halves, 4_stride, Cout, Cin] -> [8 * Cout, Cin]
            # Wait: for fast reshape in ggml (innermost = Cout, then k=0..3, then half=0..1):
            # PyTorch [8, Cout, Cin] -> reshape [2, 4, Cout, Cin] -> ggml ne=[Cin, Cout, 4, 2]
            # So matmul [Cin, 8*Cout] x [Cin, L] -> [Cout, 4, 2, L]!
            #Wait: in ggml, ne[0]=Cin, ne[1]=8*Cout -> memory row order is (h, r, co, ci) where co is innermost!
            w_patch = np.ascontiguousarray(arr.transpose(2, 1, 0).reshape(ks * cout, cin), dtype=np.float32)
            writer.add_tensor(k + ".patch_mat", w_patch, ggml_type)
            continue

        # Keep 2D transformer linear matrices in F16; keep 1D biases/norms/scales & convs in appropriate types
        if arr.ndim == 2 and ("self_attn" in k or "cross_attn" in k or "linear1" in k or "linear2" in k):
            dt = ggml_type
        elif arr.ndim >= 3:
            dt = ggml_type
        else:
            dt = GGMLType.F32
        writer.add_tensor(k, np.ascontiguousarray(arr, dtype=np.float32), dt)

    return writer.write(output_path)


def export_some_gguf(
    checkpoint_path: Path,
    output_path: Path,
    ggml_type: GGMLType = GGMLType.F16,
) -> Path:
    """Export OpenVPI SOME (Gmidi_conform) singing-voice MIDI extractor into native GGUF.

    Folds BatchNorm1d into depthwise Conv1d weights/biases and squeezes 1x1 pointwise convs
    to 2D linear matrices so inference runs at full Vulkan coopmat1 speed.
    """
    import torch
    try:
        import yaml
    except ImportError:
        yaml = None

    cfg_path = checkpoint_path.with_name("config.yaml")
    if yaml is not None and cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    margs = cfg.get("midi_extractor_args", {})
    sr = int(cfg.get("audio_sample_rate", 44100))
    win_size = int(cfg.get("win_size", 2048))
    hop_size = int(cfg.get("hop_size", 512))
    n_mels = int(cfg.get("units_dim", 80))
    fmin = float(cfg.get("fmin", 40.0))
    fmax = float(cfg.get("fmax", 8000.0))
    dim = int(margs.get("dim", 512))
    n_layers = int(margs.get("lay", 8))
    n_heads = int(margs.get("attention_heads", 8))
    head_dim = int(margs.get("attention_heads_dim", 64))
    kernel_size = int(margs.get("kernel_size", 31))
    midi_num_bins = int(cfg.get("midi_num_bins", 128))
    midi_min = float(cfg.get("midi_min", 0.0))
    midi_max = float(cfg.get("midi_max", 127.0))
    midi_dev = float(cfg.get("midi_prob_deviation", 1.0))
    rest_thresh = float(cfg.get("rest_threshold", 0.1))

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    sd: dict[str, np.ndarray] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.model."):
            nk = k[len("model.model."):]
        elif k.startswith("model."):
            nk = k[len("model."):]
        else:
            nk = k
        if nk.endswith(".num_batches_tracked"):
            continue
        sd[nk] = v.detach().cpu().float().numpy()

    writer = GGUFWriter("midifier.some")
    writer.add_string("general.name", "OpenVPI-SOME-v1")
    writer.add_uint32("some.sample_rate", sr)
    writer.add_uint32("some.win_size", win_size)
    writer.add_uint32("some.hop_size", hop_size)
    writer.add_uint32("some.n_mels", n_mels)
    writer.add_float32("some.fmin", fmin)
    writer.add_float32("some.fmax", fmax)
    writer.add_uint32("some.dim", dim)
    writer.add_uint32("some.n_layers", n_layers)
    writer.add_uint32("some.n_heads", n_heads)
    writer.add_uint32("some.head_dim", head_dim)
    writer.add_uint32("some.kernel_size", kernel_size)
    writer.add_uint32("some.midi_num_bins", midi_num_bins)
    writer.add_float32("some.midi_min", midi_min)
    writer.add_float32("some.midi_max", midi_max)
    writer.add_float32("some.midi_prob_deviation", midi_dev)
    writer.add_float32("some.rest_threshold", rest_thresh)

    # Exact MelSpectrogram buffers matching modules/rmvpe/spec.py (librosa.filters.mel(..., htk=True, norm='slaney'))
    hann = torch.hann_window(win_size, periodic=True, dtype=torch.float32).numpy()
    writer.add_tensor("dsp.hann_window", np.ascontiguousarray(hann, dtype=np.float32), GGMLType.F32)

    def _htk_slaney_mel_fb(sr_: int, n_fft_: int, n_mels_: int, fmin_: float, fmax_: float) -> np.ndarray:
        def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
            return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)
        def mel_to_hz(m: np.ndarray) -> np.ndarray:
            return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        fftfreqs = np.linspace(0.0, sr_ / 2.0, 1 + n_fft_ // 2, dtype=np.float64)
        mel_f = mel_to_hz(np.linspace(float(hz_to_mel(fmin_)), float(hz_to_mel(fmax_)), n_mels_ + 2, dtype=np.float64))
        fdiff = np.diff(mel_f)
        ramps = np.subtract.outer(mel_f, fftfreqs)
        weights = np.zeros((n_mels_, 1 + n_fft_ // 2), dtype=np.float64)
        for i in range(n_mels_):
            lower = -ramps[i] / fdiff[i]
            upper = ramps[i + 2] / fdiff[i + 1]
            weights[i] = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / (mel_f[2 : n_mels_ + 2] - mel_f[:n_mels_])
        weights *= enorm[:, None]
        return weights.astype(np.float32)

    mel_basis = _htk_slaney_mel_fb(sr, win_size, n_mels, fmin, fmax)
    writer.add_tensor("dsp.mel_basis", np.ascontiguousarray(mel_basis, dtype=np.float32), GGMLType.F32)

    # Fold BatchNorm1d into depthwise_conv and export clean tensors
    consumed: set[str] = set()
    for k in sorted(sd.keys()):
        if k in consumed:
            continue
        if k.endswith(".conv.depthwise_conv.weight"):
            prefix = k[:-len("depthwise_conv.weight")]
            dw_w = sd[prefix + "depthwise_conv.weight"]  # [C, 1, K]
            dw_b = sd[prefix + "depthwise_conv.bias"]    # [C]
            bn_w = sd[prefix + "norm.weight"]            # [C]
            bn_b = sd[prefix + "norm.bias"]              # [C]
            bn_m = sd[prefix + "norm.running_mean"]      # [C]
            bn_v = sd[prefix + "norm.running_var"]       # [C]
            scale = bn_w / np.sqrt(bn_v + 1e-5)
            w_fold = dw_w * scale[:, None, None]         # [C, 1, K]
            b_fold = (dw_b - bn_m) * scale + bn_b        # [C]
            # Reshape [C, 1, K] -> [C, 1, 1, K] so ggml ne = [K, 1, 1, C] for ggml_conv_2d_dw_direct
            writer.add_tensor(
                prefix + "dw.weight",
                np.ascontiguousarray(w_fold.reshape(w_fold.shape[0], 1, 1, w_fold.shape[2]), dtype=np.float32),
                GGMLType.F32,
            )
            writer.add_tensor(prefix + "dw.bias", np.ascontiguousarray(b_fold, dtype=np.float32), GGMLType.F32)
            consumed.update({
                prefix + "depthwise_conv.weight",
                prefix + "depthwise_conv.bias",
                prefix + "norm.weight",
                prefix + "norm.bias",
                prefix + "norm.running_mean",
                prefix + "norm.running_var",
            })
            continue

        arr = sd[k]
        # Squeeze 1x1 pointwise conv weights [Cout, Cin, 1] -> [Cout, Cin]
        if k.endswith(".conv.pointwise_conv1.weight") or k.endswith(".conv.pointwise_conv2.weight"):
            arr = arr[:, :, 0]

        if arr.ndim == 2 and arr.shape[0] >= 64 and arr.shape[1] >= 64:
            dt = ggml_type
        else:
            dt = GGMLType.F32
        writer.add_tensor(k, np.ascontiguousarray(arr, dtype=np.float32), dt)

    return writer.write(output_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Convert upstream checkpoint into midifier .gguf format")
    p.add_argument("--arch", choices=["deformer", "htdemucs", "beat_this", "basic_pitch", "adtof", "muscriptor_q8", "some"], required=True)
    p.add_argument("--input", type=Path, required=True, help="Input .pt / .ckpt / .onnx checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .gguf file")
    p.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    args = p.parse_args()

    dtype_map = {"f32": GGMLType.F32, "f16": GGMLType.F16, "q8_0": GGMLType.Q8_0}
    gtype = dtype_map[args.dtype]

    if args.arch == "deformer":
        out = export_deformer_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "htdemucs":
        out = export_htdemucs_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "beat_this":
        out = export_beat_this_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "basic_pitch":
        out = export_basic_pitch_gguf(args.input, args.output)
    elif args.arch == "muscriptor_q8":
        out = requantize_muscriptor_gguf_q8_0(args.input, args.output)
    elif args.arch == "some":
        out = export_some_gguf(args.input, args.output, ggml_type=gtype)
    else:
        out = export_adtof_gguf(args.input, args.output, ggml_type=gtype)

    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    print(f"[export_gguf] Exported {args.arch} -> {out} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
