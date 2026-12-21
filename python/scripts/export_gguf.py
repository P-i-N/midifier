#!/usr/bin/env python3
"""Convert PyTorch (.pt/.ckpt/.th) audio separation & beat models into Stem GGUF v3 files.

Supported architectures:
  - deformer  : Sony / Facebook Research DeFormer-S/M (12-stem separator)
  - htdemucs  : Meta Research HTDemucs 6-stem hybrid transformer separator
  - roformer  : KimberleyJSN Mel-Band RoFormer (ultra-clean Karaoke vocals/instrumental)
  - beat_this : CPJKU BeatThis! neural beat & downbeat tracker
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from midifier_ref.backends import ReferenceBeatTinyNet, ReferenceDeFormerTinyNet
from midifier_ref.dsp import periodic_hann_window, slaney_mel_filterbank
from midifier_ref.gguf_writer import GGMLType, GGUFWriter
from midifier_ref.types import STEM_SLUGS, StemKind


def _choose_weight_type(name: str, arr: np.ndarray, default_type: GGMLType) -> GGMLType:
    """Keep 1D biases, norms, and tiny tensors in F32 to preserve Vulkan FP16 stability."""
    lower = name.lower()
    if arr.ndim <= 1 or arr.size < 256:
        return GGMLType.F32
    if any(tok in lower for tok in ("norm", "ln", "gn", "bn", "bias", "slot_scale", "slot_bias", "rope", "mel_fb", "window")):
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
    ids = np.stack([flat, tok_flat], axis=-1)
    angles = ids[..., None] * inv_freq[None, None, :]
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
    raw = (
        torch.load(str(checkpoint_or_module), map_location="cpu", weights_only=False)
        if not isinstance(checkpoint_or_module, torch.nn.Module)
        else checkpoint_or_module
    )
    tensors, config = _sanitize_state_dict(raw)

    seg_samples = int(config.get("segment_samples", round(window_sec * sr)))
    n_fft = int(config.get("nfft", n_fft))
    hop_length = int(config.get("hop_size", hop_length))

    writer = GGUFWriter("stem.deformer")
    writer.add_string("general.name", "DeFormer-12Stem")
    writer.add_uint32("deformer.sample_rate", int(config.get("sample_rate", sr)))
    writer.add_uint32("deformer.n_fft", n_fft)
    writer.add_uint32("deformer.hop_length", hop_length)
    writer.add_uint32("deformer.window_samples", seg_samples)
    writer.add_uint32("deformer.num_stems", 12)
    writer.add_string_list("deformer.stems", [STEM_SLUGS[StemKind(i)] for i in range(12)])
    if config:
        writer.add_string("deformer.config_json", json.dumps(config, default=str))

    writer.add_tensor("dsp.rect_window", np.ones(n_fft, dtype=np.float32), GGMLType.F32)
    ola_win = np.maximum(periodic_hann_window(seg_samples), np.float32(1e-2))
    writer.add_tensor("dsp.ola_hann_window", ola_win, GGMLType.F32)

    if isinstance(checkpoint_or_module, ReferenceDeFormerTinyNet):
        max_stft_frames = 1 + seg_samples // hop_length + 8
        fis_cos, fis_sin = ReferenceDeFormerTinyNet.build_fis_rope_tables(12, max_stft_frames, checkpoint_or_module.head_dim)
        writer.add_tensor("rope.fis_cos", fis_cos, GGMLType.F32)
        writer.add_tensor("rope.fis_sin", fis_sin, GGMLType.F32)
    else:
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
    raw = (
        torch.load(str(checkpoint_or_module), map_location="cpu", weights_only=False)
        if not isinstance(checkpoint_or_module, torch.nn.Module)
        else checkpoint_or_module
    )
    tensors, config = _sanitize_state_dict(raw)

    writer = GGUFWriter("stem.beat_this")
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


def export_htdemucs_gguf(
    checkpoint_path: str | Path,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
) -> Path:
    """Export official Meta HTDemucs 6-stem checkpoint (.th) to Stem GGUF v3."""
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

    writer = GGUFWriter("stem.htdemucs")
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

    hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32).numpy()
    writer.add_tensor("dsp.hann_window", hann, GGMLType.F32)

    le_spec = int(math.ceil(seg_samples / hop))
    fr_lat = (n_fft // 2) // (4**depth)
    d_model = channels * (2 ** (depth - 1))
    t_lat = seg_samples
    for _ in range(depth):
        t_lat = int(math.ceil(t_lat / 4))

    pe_2d = np.zeros((d_model, fr_lat, le_spec), dtype=np.float32)
    half_d = d_model // 2
    div_term = np.exp(np.arange(0.0, half_d, 2, dtype=np.float64) * -(math.log(t_max_period) / half_d))
    pos_w = np.arange(0.0, le_spec, dtype=np.float64)[:, None]
    pos_h = np.arange(0.0, fr_lat, dtype=np.float64)[:, None]
    pe_2d[0:half_d:2, :, :] = np.sin(pos_w * div_term).T[:, None, :]
    pe_2d[1:half_d:2, :, :] = np.cos(pos_w * div_term).T[:, None, :]
    pe_2d[half_d::2, :, :] = np.sin(pos_h * div_term).T[:, :, None]
    pe_2d[half_d + 1 :: 2, :, :] = np.cos(pos_h * div_term).T[:, :, None]
    pos_2d_seq = np.ascontiguousarray(pe_2d.transpose(2, 1, 0).reshape(le_spec * fr_lat, d_model), dtype=np.float32)
    writer.add_tensor("pos_emb_2d", pos_2d_seq, GGMLType.F32)

    pos_t = np.arange(t_lat, dtype=np.float64)[:, None]
    adim = np.arange(half_d, dtype=np.float64)[None, :]
    phase = pos_t / (t_max_period ** (adim / (half_d - 1)))
    pos_1d_seq = np.ascontiguousarray(np.concatenate([np.cos(phase), np.sin(phase)], axis=-1), dtype=np.float32)
    writer.add_tensor("pos_emb_1d", pos_1d_seq, GGMLType.F32)

    for k, v in sd.items():
        arr = v.detach().cpu().float().numpy()
        if k == "freq_emb.embedding.weight":
            scaled = np.ascontiguousarray((arr * (emb_scale * freq_emb_scale)).T, dtype=np.float32)
            writer.add_tensor("freq_emb.scaled", scaled, GGMLType.F32)
            continue
        if k.endswith(".cross_attn.in_proj_weight"):
            base = k[: -len("in_proj_weight")]
            writer.add_tensor(base + "q_weight", np.ascontiguousarray(arr[:d_model, :], dtype=np.float32), ggml_type)
            writer.add_tensor(base + "kv_weight", np.ascontiguousarray(arr[d_model:, :], dtype=np.float32), ggml_type)
            continue
        if k.endswith(".cross_attn.in_proj_bias"):
            base = k[: -len("in_proj_bias")]
            writer.add_tensor(base + "q_bias", np.ascontiguousarray(arr[:d_model], dtype=np.float32), GGMLType.F32)
            writer.add_tensor(base + "kv_bias", np.ascontiguousarray(arr[d_model:], dtype=np.float32), GGMLType.F32)
            continue
        if k.endswith(".conv_tr.weight"):
            if arr.ndim == 4:
                arr = arr[:, :, :, 0]
            cin, cout, ks = arr.shape
            assert ks == 8
            w_patch = np.ascontiguousarray(arr.transpose(2, 1, 0).reshape(ks * cout, cin), dtype=np.float32)
            writer.add_tensor(k + ".patch_mat", w_patch, ggml_type)
            continue

        if arr.ndim == 2 and ("self_attn" in k or "cross_attn" in k or "linear1" in k or "linear2" in k):
            dt = ggml_type
        elif arr.ndim >= 3:
            dt = ggml_type
        else:
            dt = GGMLType.F32
        writer.add_tensor(k, np.ascontiguousarray(arr, dtype=np.float32), dt)

    return writer.write(output_path)


# ============================================================================
# KimberleyJSN Mel-Band RoFormer (MIT) — Exact Mel-Band Table, Reference & GGUF
# ============================================================================

def _roformer_mel_band_tables(sr: int = 44100, n_fft: int = 2048, n_bands: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact match to librosa.filters.mel(sr, n_fft, n_mels=60) + boundary clamping in MelBandRoformer."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freqs: Any) -> np.ndarray:
        freqs_arr = np.asanyarray(freqs, dtype=np.float64)
        mels = (freqs_arr - f_min) / f_sp
        log_t = freqs_arr >= min_log_hz
        return np.where(log_t, min_log_mel + np.log(np.maximum(freqs_arr, 1e-12) / min_log_hz) / logstep, mels)

    def mel_to_hz(mels: Any) -> np.ndarray:
        mels_arr = np.asanyarray(mels, dtype=np.float64)
        freqs = f_min + f_sp * mels_arr
        log_t = mels_arr >= min_log_mel
        return np.where(log_t, min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)), freqs)

    n_freqs = 1 + n_fft // 2
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(sr / 2.0)), n_bands + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_bands, n_freqs), dtype=np.float32)
    for i in range(n_bands):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_bands + 2] - mel_f[:n_bands])
    weights *= enorm[:, None]
    weights[0, 0] = 1.0
    weights[-1, -1] = 1.0

    freqs_per_band = weights > 0.0
    assert freqs_per_band.any(axis=0).all(), "Every FFT bin must belong to at least one mel band"
    band_widths = freqs_per_band.sum(axis=1).astype(np.int32)
    num_bands_per_freq = freqs_per_band.sum(axis=0).astype(np.float32)
    inv_num_bands = (1.0 / np.maximum(num_bands_per_freq, 1.0)).astype(np.float32)
    freq_indices = np.concatenate([np.nonzero(freqs_per_band[b])[0] for b in range(n_bands)]).astype(np.int32)
    return band_widths, freq_indices, inv_num_bands


@torch.no_grad()
def run_roformer_pytorch_reference(checkpoint_path: str | Path, audio_2_n: np.ndarray) -> np.ndarray:
    """Exact dependency-free PyTorch forward pass of KimberleyJSN MelBandRoformer for parity verification."""
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    sr = 44100
    n_fft = 2048
    hop = 441
    n_bands = 60
    heads = 8
    dim_head = 64
    depth = 6

    band_widths, freq_indices_mono, inv_num_bands = _roformer_mel_band_tables(sr, n_fft, n_bands)
    dim_inputs = [int(4 * w) for w in band_widths.tolist()]
    for b, d_in in enumerate(dim_inputs):
        got = int(sd[f"band_split.to_features.{b}.0.gamma"].shape[0])
        assert got == d_in, f"Band {b} dim mismatch: {got} != {d_in}"

    def rms_norm(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * (x.shape[-1] ** 0.5) * gamma

    def apply_rope(t: torch.Tensor, freqs_32: torch.Tensor) -> torch.Tensor:
        # t: [B, H, L, 64]
        seq = torch.arange(t.shape[-2], dtype=torch.float32)
        angles = torch.outer(seq, freqs_32.float()).repeat_interleave(2, dim=-1)  # [L, 64]
        c = angles.cos()[None, None, :, :]
        s = angles.sin()[None, None, :, :]
        t_pairs = t.reshape(*t.shape[:-1], -1, 2)
        t_rot = torch.stack((-t_pairs[..., 1], t_pairs[..., 0]), dim=-1).reshape_as(t)
        return t * c + t_rot * s

    def run_transformer(x: torch.Tensor, pfx: str) -> torch.Tensor:
        # x: [B, L, 384]
        B, L, D = x.shape
        # Attention
        nx = rms_norm(x, sd[f"{pfx}.layers.0.0.norm.gamma"].float())
        qkv = F.linear(nx, sd[f"{pfx}.layers.0.0.to_qkv.weight"].float())
        qkv = qkv.reshape(B, L, 3, heads, dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        freqs = sd[f"{pfx}.layers.0.0.rotary_embed.freqs"].float()
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)
        out = F.scaled_dot_product_attention(q, k, v)  # [B, H, L, D_h]
        gates = F.linear(
            nx,
            sd[f"{pfx}.layers.0.0.to_gates.weight"].float(),
            sd[f"{pfx}.layers.0.0.to_gates.bias"].float(),
        ).sigmoid()  # [B, L, H]
        out = out * gates.permute(0, 2, 1).unsqueeze(-1)
        out = out.permute(0, 2, 1, 3).reshape(B, L, heads * dim_head)
        x = x + F.linear(out, sd[f"{pfx}.layers.0.0.to_out.0.weight"].float())

        # FeedForward
        nx = rms_norm(x, sd[f"{pfx}.layers.0.1.net.0.gamma"].float())
        h = F.linear(nx, sd[f"{pfx}.layers.0.1.net.1.weight"].float(), sd[f"{pfx}.layers.0.1.net.1.bias"].float())
        h = F.gelu(h)
        h = F.linear(h, sd[f"{pfx}.layers.0.1.net.4.weight"].float(), sd[f"{pfx}.layers.0.1.net.4.bias"].float())
        x = x + h

        return rms_norm(x, sd[f"{pfx}.norm.gamma"].float())

    wav = torch.from_numpy(np.ascontiguousarray(audio_2_n, dtype=np.float32))  # [2, N]
    win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
    stft_c = torch.stft(wav, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, normalized=False, return_complex=True)
    # stft_c: [2, 1025, T]
    T = stft_c.shape[-1]
    stft_ri = torch.view_as_real(stft_c)  # [2, 1025, T, 2]
    # rearrange 's f t c -> (f s) t c'
    stft_fs = stft_ri.permute(1, 0, 2, 3).reshape(2050, T, 2)

    freq_idx_t = torch.from_numpy(freq_indices_mono.astype(np.int64))
    stereo_idx = torch.stack([freq_idx_t * 2, freq_idx_t * 2 + 1], dim=-1).reshape(-1)  # [3958]

    # Gather [3958, T, 2] -> [T, 7916]
    gathered = stft_fs[stereo_idx].permute(1, 0, 2).reshape(T, -1)

    # BandSplit
    splits = torch.split(gathered, dim_inputs, dim=-1)
    bs_outs = []
    for b, sp in enumerate(splits):
        nx = rms_norm(sp, sd[f"band_split.to_features.{b}.0.gamma"].float())
        bs_outs.append(
            F.linear(
                nx,
                sd[f"band_split.to_features.{b}.1.weight"].float(),
                sd[f"band_split.to_features.{b}.1.bias"].float(),
            )
        )
    x = torch.stack(bs_outs, dim=1)  # [T, 60, 384]

    # 6 Axial Time + Freq Transformer blocks
    for i in range(depth):
        # Time transformer: [60, T, 384]
        x = x.permute(1, 0, 2).contiguous()
        x = run_transformer(x, f"layers.{i}.0")
        # Freq transformer: [T, 60, 384]
        x = x.permute(1, 0, 2).contiguous()
        x = run_transformer(x, f"layers.{i}.1")

    # MaskEstimator
    mask_outs = []
    for b in range(n_bands):
        xb = x[:, b, :]  # [T, 384]
        h = torch.tanh(
            F.linear(
                xb,
                sd[f"mask_estimators.0.to_freqs.{b}.0.0.weight"].float(),
                sd[f"mask_estimators.0.to_freqs.{b}.0.0.bias"].float(),
            )
        )
        h = torch.tanh(
            F.linear(
                h,
                sd[f"mask_estimators.0.to_freqs.{b}.0.2.weight"].float(),
                sd[f"mask_estimators.0.to_freqs.{b}.0.2.bias"].float(),
            )
        )
        h = F.linear(
            h,
            sd[f"mask_estimators.0.to_freqs.{b}.0.4.weight"].float(),
            sd[f"mask_estimators.0.to_freqs.{b}.0.4.bias"].float(),
        )
        mask_outs.append(F.glu(h, dim=-1))  # [T, dim_in[b]]
    masks_cat = torch.cat(mask_outs, dim=-1)  # [T, 7916]
    masks_c = torch.view_as_complex(masks_cat.reshape(T, -1, 2).permute(1, 0, 2).contiguous())  # [3958, T]

    # Scatter-add & average
    masks_sum = torch.zeros((2050, T), dtype=torch.complex64)
    masks_sum.scatter_add_(0, stereo_idx[:, None].expand(-1, T), masks_c)
    inv_denom = torch.from_numpy(inv_num_bands).repeat_interleave(2)[:, None]  # [2050, 1]
    masks_avg = masks_sum * inv_denom

    # Modulate complex STFT
    stft_fs_c = torch.view_as_complex(stft_fs.contiguous())  # [2050, T]
    est_c = (stft_fs_c * masks_avg).reshape(1025, 2, T).permute(1, 0, 2).contiguous()  # [2, 1025, T]
    est_c[:, 0, :] = 0.0  # zero_dc=True

    recon = torch.istft(est_c, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, normalized=False, length=wav.shape[-1])
    return recon.cpu().numpy().astype(np.float32)


def export_roformer_gguf(
    checkpoint_path: str | Path,
    output_path: str | Path,
    ggml_type: GGMLType = GGMLType.F16,
) -> Path:
    """Export KimberleyJSN Mel-Band RoFormer checkpoint (.ckpt) to Stem GGUF v3 with batched MaskEstimator weights."""
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    sr = 44100
    n_fft = 2048
    hop = 441
    chunk_samples = 352800
    dim = 384
    depth = 6
    n_bands = 60
    heads = 8
    dim_head = 64

    band_widths, freq_indices_mono, inv_num_bands = _roformer_mel_band_tables(sr, n_fft, n_bands)
    for b, w in enumerate(band_widths.tolist()):
        got = int(sd[f"band_split.to_features.{b}.0.gamma"].shape[0])
        assert got == 4 * w, f"Band {b} width mismatch: checkpoint={got}, expected={4 * w}"

    writer = GGUFWriter("stem.roformer")
    writer.add_string("general.name", "MelBandRoFormer-Vocals-KJ")
    writer.add_uint32("roformer.sample_rate", sr)
    writer.add_uint32("roformer.n_fft", n_fft)
    writer.add_uint32("roformer.hop_length", hop)
    writer.add_uint32("roformer.win_length", n_fft)
    writer.add_uint32("roformer.chunk_samples", chunk_samples)
    writer.add_uint32("roformer.dim", dim)
    writer.add_uint32("roformer.depth", depth)
    writer.add_uint32("roformer.num_bands", n_bands)
    writer.add_uint32("roformer.heads", heads)
    writer.add_uint32("roformer.dim_head", dim_head)
    writer.add_uint32("roformer.zero_dc", 1)

    hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32).numpy()
    writer.add_tensor("dsp.hann_window", np.ascontiguousarray(hann, dtype=np.float32), GGMLType.F32)
    writer.add_tensor("roformer.band_widths", band_widths.astype(np.float32), GGMLType.F32)
    writer.add_tensor("roformer.freq_indices", freq_indices_mono.astype(np.float32), GGMLType.F32)
    writer.add_tensor("roformer.inv_num_bands", inv_num_bands.astype(np.float32), GGMLType.F32)

    def np_f32(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].detach().cpu().float().numpy(), dtype=np.float32)

    # 1. BandSplit (60 bands — keep weights F16 when F16 requested, else F32 since dim_in varies & total is only 3M params)
    bs_w_type = GGMLType.F16 if ggml_type == GGMLType.F16 else GGMLType.F32
    for b in range(n_bands):
        writer.add_tensor(f"bs.{b}.norm", np_f32(f"band_split.to_features.{b}.0.gamma"), GGMLType.F32)
        writer.add_tensor(f"bs.{b}.w", np_f32(f"band_split.to_features.{b}.1.weight"), bs_w_type)
        writer.add_tensor(f"bs.{b}.b", np_f32(f"band_split.to_features.{b}.1.bias"), GGMLType.F32)

    # 2. 6 Axial Time/Freq Transformer blocks
    for i in range(depth):
        for ax_idx, ax_tag in ((0, "t"), (1, "f")):
            sp = f"layers.{i}.{ax_idx}"
            dp = f"blk.{i}.{ax_tag}"
            writer.add_tensor(f"{dp}.attn_norm", np_f32(f"{sp}.layers.0.0.norm.gamma"), GGMLType.F32)
            writer.add_tensor(f"{dp}.qkv.w", np_f32(f"{sp}.layers.0.0.to_qkv.weight"), ggml_type)
            writer.add_tensor(f"{dp}.gates.w", np_f32(f"{sp}.layers.0.0.to_gates.weight"), GGMLType.F32)
            writer.add_tensor(f"{dp}.gates.b", np_f32(f"{sp}.layers.0.0.to_gates.bias"), GGMLType.F32)
            writer.add_tensor(f"{dp}.out.w", np_f32(f"{sp}.layers.0.0.to_out.0.weight"), ggml_type)
            writer.add_tensor(f"{dp}.ff_norm", np_f32(f"{sp}.layers.0.1.net.0.gamma"), GGMLType.F32)
            writer.add_tensor(f"{dp}.ff_up.w", np_f32(f"{sp}.layers.0.1.net.1.weight"), ggml_type)
            writer.add_tensor(f"{dp}.ff_up.b", np_f32(f"{sp}.layers.0.1.net.1.bias"), GGMLType.F32)
            writer.add_tensor(f"{dp}.ff_dn.w", np_f32(f"{sp}.layers.0.1.net.4.weight"), ggml_type)
            writer.add_tensor(f"{dp}.ff_dn.b", np_f32(f"{sp}.layers.0.1.net.4.bias"), GGMLType.F32)
            writer.add_tensor(f"{dp}.out_norm", np_f32(f"{sp}.norm.gamma"), GGMLType.F32)

    # 3. MaskEstimator: stack all 60 identical fc1 [60, 1536, 384] and fc2 [60, 1536, 1536] for single batched GPU matmuls!
    fc1_w = np.stack([np_f32(f"mask_estimators.0.to_freqs.{b}.0.0.weight") for b in range(n_bands)], axis=0)
    fc1_b = np.stack([np_f32(f"mask_estimators.0.to_freqs.{b}.0.0.bias") for b in range(n_bands)], axis=0)[:, None, :]
    fc2_w = np.stack([np_f32(f"mask_estimators.0.to_freqs.{b}.0.2.weight") for b in range(n_bands)], axis=0)
    fc2_b = np.stack([np_f32(f"mask_estimators.0.to_freqs.{b}.0.2.bias") for b in range(n_bands)], axis=0)[:, None, :]

    writer.add_tensor("mask.fc1.w", np.ascontiguousarray(fc1_w, dtype=np.float32), ggml_type)
    writer.add_tensor("mask.fc1.b", np.ascontiguousarray(fc1_b, dtype=np.float32), GGMLType.F32)
    writer.add_tensor("mask.fc2.w", np.ascontiguousarray(fc2_w, dtype=np.float32), ggml_type)
    writer.add_tensor("mask.fc2.b", np.ascontiguousarray(fc2_b, dtype=np.float32), GGMLType.F32)

    for b in range(n_bands):
        writer.add_tensor(f"mask.out.{b}.w", np_f32(f"mask_estimators.0.to_freqs.{b}.0.4.weight"), ggml_type)
        writer.add_tensor(f"mask.out.{b}.b", np_f32(f"mask_estimators.0.to_freqs.{b}.0.4.bias"), GGMLType.F32)

    return writer.write(output_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Convert upstream checkpoint into Stem .gguf format")
    p.add_argument("--arch", choices=["deformer", "htdemucs", "roformer", "beat_this"], required=True)
    p.add_argument("--input", type=Path, required=True, help="Input .pt / .ckpt / .th checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .gguf file")
    p.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    args = p.parse_args()

    dtype_map = {"f32": GGMLType.F32, "f16": GGMLType.F16, "q8_0": GGMLType.Q8_0}
    gtype = dtype_map[args.dtype]

    if args.arch == "deformer":
        out = export_deformer_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "htdemucs":
        out = export_htdemucs_gguf(args.input, args.output, ggml_type=gtype)
    elif args.arch == "roformer":
        out = export_roformer_gguf(args.input, args.output, ggml_type=gtype)
    else:
        out = export_beat_this_gguf(args.input, args.output, ggml_type=gtype)

    print(f"[export_gguf] Wrote {out} ({out.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
