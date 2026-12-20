"""Pluggable model backends for Source Separation, Beat Tracking, and AMT.

Supports:
  1. Upstream open-weights models (DeFormer, beat_this, Basic Pitch nmp.onnx, ADTOF-pytorch)
     discovered from local `models/.cache` or `python/.vendor/`.
  2. Deterministic compact reference backends for fast, offline CI verification and
     layer-level C++ ggml-vulkan golden parity testing.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from .dsp import (
    adtof_log_spec,
    beat_this_log_mel,
    istft_complex,
    resample_audio,
    stft_complex,
    to_mono,
)
from .postprocess import decode_adtof_activations, decode_basic_pitch_posteriors
from .tempo import build_tempo_grid, pick_beats_and_downbeats
from .types import (
    SLUG_TO_STEM,
    STEM_ROUTING,
    BeatGrid,
    PitchBendPoint,
    RawTrackTranscription,
    StemKind,
)

VENDOR_DIR = Path(__file__).resolve().parent.parent / ".vendor"

# Basic Pitch ICASSP 2022 exact constants
BP_SAMPLE_RATE = 22050
BP_FFT_HOP = 256
BP_ANNOT_FPS = BP_SAMPLE_RATE / BP_FFT_HOP  # 86.1328125 Hz
BP_WINDOW_SAMPLES = 43844  # 22050 * 2 - 256
BP_OVERLAP_FRAMES = 30
BP_HOP_SAMPLES = BP_WINDOW_SAMPLES - BP_OVERLAP_FRAMES * BP_FFT_HOP


def _ensure_vendor_on_path(repo_folder: str) -> Path | None:
    candidate = VENDOR_DIR / repo_folder
    if candidate.is_dir():
        s = str(candidate)
        if s not in sys.path:
            sys.path.insert(0, s)
        return candidate
    return None


# ============================================================================
# Abstract Backend Interfaces (1-to-1 mirror of C++20 midifier_core interfaces)
# ============================================================================


class ISeparatorBackend(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @abstractmethod
    def separate(self, audio_stereo_44k: np.ndarray, sr: int = 44100) -> dict[StemKind, np.ndarray]: ...


class IBeatBackend(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @abstractmethod
    def track(self, audio: np.ndarray, sr: int = 44100, dynamic_tempo: bool = True) -> BeatGrid: ...


class IAmtBackend(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @abstractmethod
    def supports_stem(self, stem: StemKind) -> bool: ...

    @abstractmethod
    def transcribe(
        self,
        stem_audio: np.ndarray,
        sr: int,
        stem: StemKind,
        onset_threshold: float = 0.50,
        frame_threshold: float = 0.30,
    ) -> RawTrackTranscription: ...


# ============================================================================
# Production Open-Weights Backends
# ============================================================================


class DeFormerSeparator(ISeparatorBackend):
    """Meta FAIR DeFormer 12-stem latent separator adapter."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        variant: str = "deformer_s.pt",
        device: str = "cpu",
    ) -> None:
        _ensure_vendor_on_path("DeFormer")
        try:
            from deformer import Separator, load_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "DeFormer source package not found. Run `uv run scripts/prepare_models.py` first."
            ) from exc

        if checkpoint_path is None:
            local_cached = (
                Path(__file__).resolve().parent.parent.parent
                / "models"
                / ".cache"
                / "deformer"
                / variant
            )
            if local_cached.is_file():
                checkpoint_path = local_cached
            else:
                from huggingface_hub import hf_hub_download

                checkpoint_path = hf_hub_download("facebook/DeFormer", variant)

        self._variant = Path(checkpoint_path).stem
        self._device = device
        model = load_model(str(checkpoint_path), device=device)
        self._model = model.eval()
        self._separator = Separator(model)

    @property
    def id(self) -> str:
        return f"deformer:{self._variant}"

    @torch.no_grad()
    def _decode_single_window_low_mem(self, chunk_bcl: torch.Tensor) -> torch.Tensor:
        """Bit-exact DeFormer forward pass decoding the 12 independent slots sequentially
        instead of folding all 12 onto the batch dimension at once (reduces peak RAM/VRAM 12x).
        """
        m = self._model
        b, _, length = chunk_bcl.shape
        pad = m.cfg.stft_padding()
        spec = m._stft(torch.nn.functional.pad(chunk_bcl, (0, pad)))
        latent, levels = m._encode(spec)
        slots = m.bottleneck(latent)  # [B, 12, Fr, T, C]

        rev_levels = list(reversed(levels))
        slot_wavs: list[torch.Tensor] = []
        for k in range(m.n_slots):
            xk = slots[:, k].permute(0, 3, 1, 2).contiguous()  # [B, C, Fr, T]
            for fusion, upsample, (skip, sizes, sizes_in) in zip(m.fusions, m.upsamplers, rev_levels):
                xk = fusion(xk, skip)
                if hasattr(upsample, "slots"):
                    xk = upsample.slots[k](xk, sizes, sizes_in)
                else:
                    xk = upsample(xk, sizes, sizes_in)
            wk = m._istft(xk, b)[:, 0, :, :length]  # [B, 2, L]
            slot_wavs.append(wk)
        return torch.stack(slot_wavs, dim=1)  # [B, 12, 2, L]

    def separate(self, audio_stereo_44k: np.ndarray, sr: int = 44100) -> dict[StemKind, np.ndarray]:
        wav = audio_stereo_44k
        if wav.ndim == 1:
            wav = np.stack([wav, wav], axis=0)
        if sr != self._model.cfg.sample_rate:
            wav = resample_audio(wav, sr, self._model.cfg.sample_rate)

        n_orig = wav.shape[1]
        seg = self._model.cfg.segment_samples
        wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        padded = torch.nn.functional.pad(wav_t, (0, max(0, seg - n_orig)))
        starts = self._separator._window_starts(padded.shape[-1])
        weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
        acc = torch.zeros(self._model.n_slots, 2, padded.shape[-1], dtype=torch.float32)
        norm = torch.zeros(padded.shape[-1], dtype=torch.float32)

        for s in starts:
            chunk = padded[:, s : s + seg].unsqueeze(0).to(self._device)
            stems_chunk = self._decode_single_window_low_mem(chunk).squeeze(0).cpu()
            acc[..., s : s + seg] += stems_chunk * weight
            norm[s : s + seg] += weight

        separated = (acc / norm.clamp_min(1e-8))[..., :n_orig]
        out: dict[StemKind, np.ndarray] = {}
        for idx, slug in enumerate(self._model.cfg.sources):
            if slug in SLUG_TO_STEM:
                arr = separated[idx].numpy().astype(np.float32)
                if sr != self._model.cfg.sample_rate:
                    arr = resample_audio(arr, self._model.cfg.sample_rate, sr)
                out[SLUG_TO_STEM[slug]] = np.ascontiguousarray(arr)
        return out


class BeatThisTracker(IBeatBackend):
    """CPJKU/beat_this DBN-free Rotary Transformer beat & downbeat tracker."""

    def __init__(self, checkpoint: str = "final0", device: str = "cpu") -> None:
        _ensure_vendor_on_path("beat_this")
        try:
            from beat_this.inference import Audio2Beats  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "beat_this package not found. Run `uv run scripts/prepare_models.py` first."
            ) from exc

        self._ckpt = checkpoint
        local_cached = (
            Path(__file__).resolve().parent.parent.parent
            / "models"
            / ".cache"
            / f"beat_this_{checkpoint}.ckpt"
        )
        resolved_ckpt = str(local_cached) if local_cached.is_file() else checkpoint
        self._tracker = Audio2Beats(checkpoint_path=resolved_ckpt, device=device, dbn=False)

    @property
    def id(self) -> str:
        return f"beat_this:{self._ckpt}"

    def track(self, audio: np.ndarray, sr: int = 44100, dynamic_tempo: bool = True) -> BeatGrid:
        mono = to_mono(audio)
        duration_sec = float(mono.shape[0] / sr)
        # beat_this expects [N] or [N, C] numpy waveform + sr
        beats, downbeats = self._tracker(mono, sr)
        return build_tempo_grid(
            np.asarray(beats, dtype=np.float64),
            np.asarray(downbeats, dtype=np.float64),
            duration_sec=duration_sec,
            dynamic_tempo=dynamic_tempo,
        )


class BasicPitchOnnxBackend(IAmtBackend):
    """Zero-TensorFlow Spotify Basic Pitch backend running nmp.onnx via ONNX Runtime."""

    def __init__(self, onnx_path: str | Path | None = None) -> None:
        if onnx_path is None:
            candidates = [
                VENDOR_DIR / "basic-pitch" / "basic_pitch" / "saved_models" / "icassp_2022" / "nmp.onnx",
                Path(__file__).resolve().parent.parent.parent / "models" / ".cache" / "basic_pitch_nmp.onnx",
            ]
            found = next((p for p in candidates if p.is_file()), None)
            if found is None:
                raise RuntimeError(
                    "Basic Pitch nmp.onnx not found. Run `uv run scripts/prepare_models.py` first."
                )
            onnx_path = found

        self.onnx_path = Path(onnx_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]

    @property
    def id(self) -> str:
        return "basic_pitch_onnx"

    def supports_stem(self, stem: StemKind) -> bool:
        return stem not in (StemKind.DRUMS, StemKind.SFX)

    def _infer_posteriors(self, mono_22k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        half_olap_samples = (BP_OVERLAP_FRAMES // 2) * BP_FFT_HOP
        padded = np.pad(mono_22k, (half_olap_samples, half_olap_samples), mode="constant")
        orig_frames = int(np.ceil(mono_22k.shape[0] / BP_FFT_HOP))

        onset_chunks: list[np.ndarray] = []
        frame_chunks: list[np.ndarray] = []
        contour_chunks: list[np.ndarray] = []

        pos = 0
        total = padded.shape[0]
        trim = BP_OVERLAP_FRAMES // 2

        while pos < total:
            chunk = padded[pos : pos + BP_WINDOW_SAMPLES]
            if chunk.shape[0] < BP_WINDOW_SAMPLES:
                chunk = np.pad(chunk, (0, BP_WINDOW_SAMPLES - chunk.shape[0]))
            inp = chunk[np.newaxis, :, np.newaxis].astype(np.float32)  # [1, 43844, 1]
            raw_outs = dict(zip(self._output_names, self._session.run(None, {self._input_name: inp}), strict=True))

            # Match Basic Pitch output tensor names across ONNX export versions:
            # Official nmp.onnx uses StatefulPartitionedCall:0 (contour [1,172,264]),
            # StatefulPartitionedCall:1 (note/frame [1,172,88]), StatefulPartitionedCall:2 (onset [1,172,88]).
            if "StatefulPartitionedCall:0" in raw_outs:
                contour = raw_outs["StatefulPartitionedCall:0"][0]
                note = raw_outs["StatefulPartitionedCall:1"][0]
                onset = raw_outs["StatefulPartitionedCall:2"][0]
            else:
                contour = next(v for k, v in raw_outs.items() if "contour" in k or v.shape[-1] == 264)[0]
                onset = next(v for k, v in raw_outs.items() if "onset" in k)[0]
                note = next(v for k, v in raw_outs.items() if ("note" in k or "frame" in k) and v.shape[-1] == 88)[0]

            end_idx = note.shape[0] - trim if trim > 0 else note.shape[0]
            onset_chunks.append(onset[trim:end_idx])
            frame_chunks.append(note[trim:end_idx])
            contour_chunks.append(contour[trim:end_idx])
            pos += BP_HOP_SAMPLES

        onset_full = np.concatenate(onset_chunks, axis=0)[:orig_frames]
        frame_full = np.concatenate(frame_chunks, axis=0)[:orig_frames]
        contour_full = np.concatenate(contour_chunks, axis=0)[:orig_frames]
        return onset_full, frame_full, contour_full

    def transcribe(
        self,
        stem_audio: np.ndarray,
        sr: int,
        stem: StemKind,
        onset_threshold: float = 0.50,
        frame_threshold: float = 0.30,
    ) -> RawTrackTranscription:
        mono = to_mono(stem_audio)
        if sr != BP_SAMPLE_RATE:
            mono = resample_audio(mono, sr, BP_SAMPLE_RATE)

        onset_post, frame_post, contour_post = self._infer_posteriors(mono)
        spec = STEM_ROUTING[stem]
        notes, bends = decode_basic_pitch_posteriors(
            onset_post,
            frame_post,
            contour_post,
            frame_rate_hz=BP_ANNOT_FPS,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            extract_pitch_bends=spec.pitch_bend_default,
            pitch_bend_range_semitones=spec.pitch_bend_range_semitones,
        )
        return RawTrackTranscription(
            stem=stem,
            backend_id=self.id,
            notes=notes,
            pitch_bends=bends,
            frame_rate_hz=BP_ANNOT_FPS,
            onset_posterior=onset_post,
            frame_posterior=frame_post,
            contour_posterior=contour_post,
        )


class _AdtofSamePadWidthMaxPool(nn.Module):
    def __init__(self, kernel_width: int = 3, stride_width: int = 3) -> None:
        super().__init__()
        self.kw = kernel_width
        self.sw = stride_width
        self.pool = nn.MaxPool2d(kernel_size=(1, kernel_width), stride=(1, stride_width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq = x.shape[-1]
        out_w = (freq + self.sw - 1) // self.sw
        pad_needed = max(0, (out_w - 1) * self.sw + self.kw - freq)
        pl = pad_needed // 2
        pr = pad_needed - pl
        if pl or pr:
            x = torch.nn.functional.pad(x, (pl, pr, 0, 0))
        return self.pool(x)


class _AdtofFrameRnnModule(nn.Module):
    """Pure-PyTorch ADTOF Frame_RNN (zero librosa/pretty_midi dependency)."""

    def __init__(self, n_bins: int = 84) -> None:
        super().__init__()
        self.cnn_blocks = nn.ModuleList()
        in_ch = 1
        for filters in (32, 64):
            self.cnn_blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, filters, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.BatchNorm2d(filters, eps=1e-3),
                    nn.Conv2d(filters, filters, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.BatchNorm2d(filters, eps=1e-3),
                    _AdtofSamePadWidthMaxPool(3, 3),
                    nn.Dropout2d(0.3),
                )
            )
            in_ch = filters
        f_out = ((n_bins + 2) // 3 + 2) // 3
        rnn_in = 64 * f_out
        self.gru_layers = nn.ModuleList([
            nn.GRU(rnn_in if i == 0 else 120, 60, batch_first=True, bidirectional=True)
            for i in range(3)
        ])
        self.output_layer = nn.Linear(120, 5)

    def forward(self, x_btf: torch.Tensor) -> torch.Tensor:
        b, t, _ = x_btf.shape
        h = x_btf.unsqueeze(1)  # [B, 1, T, F]
        for blk in self.cnn_blocks:
            h = blk(h)
        h = h.permute(0, 2, 3, 1).reshape(b, t, -1)  # TF channel-last flatten order!
        for gru in self.gru_layers:
            h, _ = gru(h)
        return torch.sigmoid(self.output_layer(h))


class AdtofPytorchBackend(IAmtBackend):
    """ADTOF Frame_RNN PyTorch drum transcription backend with stem-RMS velocity & cymbal/tom split."""

    def __init__(self, weights_path: str | Path | None = None, device: str = "cpu") -> None:
        self._device = device
        if weights_path is None:
            candidates = [
                VENDOR_DIR / "ADTOF-pytorch" / "src" / "adtof_pytorch" / "data" / "adtof_frame_rnn_pytorch_weights.pth",
                VENDOR_DIR / "ADTOF-pytorch" / "data" / "adtof_frame_rnn_pytorch_weights.pth",
            ]
            found = next((p for p in candidates if p.is_file()), None)
            if found is None:
                raise RuntimeError(
                    "ADTOF PyTorch weights not found. Run `uv run scripts/prepare_models.py` first."
                )
            weights_path = found

        self._weights_path = Path(weights_path)
        ckpt = torch.load(str(self._weights_path), map_location="cpu", weights_only=False)
        sd = ckpt["model_weights"] if isinstance(ckpt, dict) and "model_weights" in ckpt else ckpt
        self._model = _AdtofFrameRnnModule(n_bins=84)
        self._model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self._model.to(device).eval()

    @property
    def id(self) -> str:
        return "adtof_pytorch"

    def supports_stem(self, stem: StemKind) -> bool:
        return stem == StemKind.DRUMS

    def transcribe(
        self,
        stem_audio: np.ndarray,
        sr: int,
        stem: StemKind,
        onset_threshold: float = 0.50,
        frame_threshold: float = 0.30,
    ) -> RawTrackTranscription:
        _ = (onset_threshold, frame_threshold)
        mono = to_mono(stem_audio)
        if sr != 44100:
            mono = resample_audio(mono, sr, 44100)
            sr = 44100

        feats = adtof_log_spec(mono, sr=sr)  # [T, 84]
        with torch.no_grad():
            x = torch.from_numpy(feats).unsqueeze(0).to(self._device)
            probs = self._model(x).squeeze(0).cpu().numpy().astype(np.float32)

        notes = decode_adtof_activations(probs, mono, sr=sr, fps=100.0)
        return RawTrackTranscription(
            stem=stem,
            backend_id=self.id,
            notes=notes,
            frame_rate_hz=100.0,
            onset_posterior=probs,
        )


# ============================================================================
# Deterministic Reference PyTorch Modules & DSP Backends
# (Used for offline unit testing and C++ ggml-vulkan operator golden fixtures)
# ============================================================================


class ReferenceBasicPitchTinyNet(nn.Module):
    """Compact deterministic Conv2D network matching Basic Pitch's output heads
    (onset [T, 88], frame [T, 88], contour [T, 264]) for ggml-vulkan CONV_2D parity tests.
    """

    def __init__(self, in_bins: int = 264, hidden_ch: int = 16) -> None:
        super().__init__()
        self.in_bins = in_bins
        self.conv1 = nn.Conv2d(1, hidden_ch, kernel_size=(3, 3), padding=(1, 1))
        self.gn1 = nn.GroupNorm(4, hidden_ch)
        self.conv2 = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=(3, 3), padding=(1, 1))
        self.contour_head = nn.Conv2d(hidden_ch, 1, kernel_size=(1, 1))
        # Downsample 3 bins/semitone -> 1 bin/semitone (264 -> 88) via stride=(1,3)
        self.note_head = nn.Conv2d(hidden_ch, 1, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0))
        self.onset_head = nn.Conv2d(hidden_ch, 1, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0))

    def forward(self, cqt_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args: cqt_spec [B, 1, T, 264]. Returns (onset, frame, contour) probabilities."""
        h = torch.relu(self.gn1(self.conv1(cqt_spec)))
        h = torch.relu(self.conv2(h))
        contour = torch.sigmoid(self.contour_head(h)).squeeze(1)  # [B, T, 264]
        frame = torch.sigmoid(self.note_head(h)).squeeze(1)  # [B, T, 88]
        onset = torch.sigmoid(self.onset_head(h)).squeeze(1)  # [B, T, 88]
        return onset, frame, contour


class ReferenceAdtofTinyNet(nn.Module):
    """Compact deterministic Conv2D + BiGRU Frame_RNN matching ADTOF's operator structure."""

    def __init__(self, n_bands: int = 84, hidden: int = 32) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.conv = nn.Conv2d(1, 8, kernel_size=(3, 3), padding=(1, 1))
        self.proj = nn.Linear(8 * n_bands, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 5)

    def forward(self, log_spec: torch.Tensor) -> torch.Tensor:
        """Args: log_spec [B, T, n_bands]. Returns [B, T, 5] probabilities."""
        b, t, f = log_spec.shape
        h = torch.relu(self.conv(log_spec.unsqueeze(1)))  # [B, 8, T, F]
        h = h.permute(0, 2, 1, 3).reshape(b, t, 8 * f)
        h = torch.relu(self.proj(h))
        rnn_out, _ = self.gru(h)
        return torch.sigmoid(self.head(rnn_out))


class ReferenceBeatTinyNet(nn.Module):
    """Compact Rotary Transformer with precomputable cos/sin tables matching beat_this."""

    def __init__(self, mel_bins: int = 128, dim: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.mel_bins = mel_bins
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.in_proj = nn.Linear(mel_bins, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, dim * 4)
        self.ff2 = nn.Linear(dim * 4, dim)
        self.beat_head = nn.Linear(dim, 1)
        self.downbeat_head = nn.Linear(dim, 1)

    @staticmethod
    def build_rope_tables(max_frames: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        t = np.arange(max_frames, dtype=np.float32)
        freqs = np.outer(t, inv_freq)  # [T, head_dim // 2]
        return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)

    @staticmethod
    def apply_precomputed_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply RoPE using precomputed cos/sin via standard MUL + ADD (exact ggml-vulkan path)."""
        # x: [B, H, T, D]
        t = x.shape[2]
        c = cos[:t].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
        s = sin[:t].unsqueeze(0).unsqueeze(0)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return torch.stack([out_even, out_odd], dim=-1).flatten(-2)

    def forward(
        self,
        log_mel: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = log_mel.shape
        x = self.in_proj(log_mel)
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, D]
        q = self.apply_precomputed_rope(q, rope_cos, rope_sin)
        k = self.apply_precomputed_rope(k, rope_cos, rope_sin)
        scale = float(self.head_dim) ** -0.5
        attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(b, t, self.dim)
        x = x + self.out_proj(ctx)
        x = x + self.ff2(torch.nn.functional.gelu(self.ff1(self.ln2(x))))
        return self.beat_head(x).squeeze(-1), self.downbeat_head(x).squeeze(-1)


class ReferenceDeFormerTinyNet(nn.Module):
    """Compact 12-stem latent De-Mix block with precomputed FIS-RoPE tables for ggml-vulkan parity."""

    def __init__(self, freq_bins: int = 64, latent_dim: int = 32, n_stems: int = 12, n_heads: int = 4) -> None:
        super().__init__()
        self.freq_bins = freq_bins
        self.latent_dim = latent_dim
        self.n_stems = n_stems
        self.n_heads = n_heads
        self.head_dim = latent_dim // n_heads

        # Stereo complex STFT slice [B, 4, F_sub, T] -> shared encoder -> 12 latent streams
        self.enc_conv = nn.Conv2d(4, latent_dim, kernel_size=(3, 3), padding=(1, 1))
        self.enc_gn = nn.GroupNorm(4, latent_dim)
        self.stem_expand = nn.Linear(latent_dim, n_stems * latent_dim)

        # De-Mix cross-stream attention with precomputed FIS-RoPE
        self.demix_ln = nn.LayerNorm(latent_dim)
        self.demix_qkv = nn.Linear(latent_dim, latent_dim * 3, bias=False)
        self.demix_out = nn.Linear(latent_dim, latent_dim, bias=False)

        # Shared decoder trunk + per-slot affine mask head
        self.dec_conv = nn.Conv2d(latent_dim, latent_dim, kernel_size=(3, 3), padding=(1, 1))
        self.slot_scale = nn.Parameter(torch.ones(n_stems, latent_dim, 1, 1))
        self.slot_bias = nn.Parameter(torch.zeros(n_stems, latent_dim, 1, 1))
        self.mask_head = nn.Conv2d(latent_dim, 4, kernel_size=(1, 1))

    @staticmethod
    def build_fis_rope_tables(
        n_stems: int,
        max_frames: int,
        head_dim: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Precompute joint Stream-Time FIS-RoPE cos/sin tables [S * T, head_dim // 2]."""
        half = head_dim // 2
        t_dims = max(1, half // 2)
        s_dims = half - t_dims

        t_inv = 1.0 / (10000.0 ** (np.arange(t_dims, dtype=np.float32) / max(1, t_dims)))
        s_inv = 1.0 / (100.0 ** (np.arange(s_dims, dtype=np.float32) / max(1, s_dims)))

        angles = np.zeros((n_stems, max_frames, half), dtype=np.float32)
        for s in range(n_stems):
            for t in range(max_frames):
                angles[s, t, :t_dims] = t * t_inv
                angles[s, t, t_dims:] = s * s_inv
        flat = angles.reshape(n_stems * max_frames, half)
        return np.cos(flat).astype(np.float32), np.sin(flat).astype(np.float32)

    def forward(
        self,
        spec_ri: torch.Tensor,
        fis_cos: torch.Tensor,
        fis_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            spec_ri: [B, 4, F_sub, T] (L_real, L_imag, R_real, R_imag)
            fis_cos, fis_sin: [S * T_max, head_dim // 2]
        Returns:
            stem_masks: [B, 12, 4, F_sub, T]
        """
        b, _, f, t = spec_ri.shape
        enc = torch.nn.functional.gelu(self.enc_gn(self.enc_conv(spec_ri)))  # [B, D, F, T]

        # Pool frequency for cross-stem De-Mix interaction, expand into 12 streams
        pooled = enc.mean(dim=2).transpose(1, 2)  # [B, T, D]
        streams = self.stem_expand(pooled).reshape(b, t, self.n_stems, self.latent_dim)
        streams = streams.permute(0, 2, 1, 3).reshape(b, self.n_stems * t, self.latent_dim)  # [B, S*T, D]

        # Build exact token indices into [S, T_max] FIS-RoPE table for sequence length t
        t_max = fis_cos.shape[0] // self.n_stems
        cos_grid = fis_cos.reshape(self.n_stems, t_max, -1)[:, :t, :].reshape(self.n_stems * t, -1)
        sin_grid = fis_sin.reshape(self.n_stems, t_max, -1)[:, :t, :].reshape(self.n_stems * t, -1)

        normed = self.demix_ln(streams)
        st_len = self.n_stems * t
        qkv = self.demix_qkv(normed).reshape(b, st_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = ReferenceBeatTinyNet.apply_precomputed_rope(q, cos_grid, sin_grid)
        k = ReferenceBeatTinyNet.apply_precomputed_rope(k, cos_grid, sin_grid)

        attn = torch.softmax((q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        demixed = streams + self.demix_out((attn @ v).transpose(1, 2).reshape(b, st_len, self.latent_dim))

        # Broadcast stream conditioning back onto encoder spatial features -> shared decoder trunk
        cond = demixed.reshape(b, self.n_stems, t, self.latent_dim).permute(0, 1, 3, 2).unsqueeze(3)  # [B, S, D, 1, T]
        fused = (enc.unsqueeze(1) + cond).reshape(b * self.n_stems, self.latent_dim, f, t)
        dec = torch.nn.functional.gelu(self.dec_conv(fused)).reshape(b, self.n_stems, self.latent_dim, f, t)
        slotted = dec * self.slot_scale.unsqueeze(0) + self.slot_bias.unsqueeze(0)
        masks = torch.tanh(self.mask_head(slotted.reshape(b * self.n_stems, self.latent_dim, f, t)))
        return masks.reshape(b, self.n_stems, 4, f, t)


# ============================================================================
# Offline Spectral Fallback Backends (Zero-Weight Synthetic CI Validation)
# ============================================================================


class SpectralBandSeparator(ISeparatorBackend):
    """Deterministic offline DSP separator used by unit/pipeline tests when weights aren't downloaded."""

    @property
    def id(self) -> str:
        return "spectral_fallback"

    def separate(self, audio_stereo_44k: np.ndarray, sr: int = 44100) -> dict[StemKind, np.ndarray]:
        wav = audio_stereo_44k if audio_stereo_44k.ndim == 2 else np.stack([audio_stereo_44k, audio_stereo_44k])
        n_samples = wav.shape[1]
        spec = stft_complex(wav, n_fft=2048, hop_length=512)  # [2, 1025, T]
        freqs = np.linspace(0.0, sr / 2.0, spec.shape[1])

        # Percussive vs Harmonic median separation along time vs frequency
        from scipy.ndimage import median_filter

        mag = np.abs(spec)
        harm_m = median_filter(mag, size=(1, 1, 17))
        perc_m = median_filter(mag, size=(1, 17, 1))
        denom = harm_m + perc_m + 1e-8
        perc_mask = (perc_m / denom) ** 2
        harm_spec = spec * (1.0 - perc_mask)
        perc_spec = spec * perc_mask

        bass_mask = ((freqs >= 30.0) & (freqs < 220.0)).astype(np.float32)[np.newaxis, :, np.newaxis]
        piano_mask = ((freqs >= 220.0) & (freqs <= 4500.0)).astype(np.float32)[np.newaxis, :, np.newaxis]

        zeros = np.zeros_like(wav, dtype=np.float32)
        out: dict[StemKind, np.ndarray] = {st: zeros.copy() for st in StemKind}
        out[StemKind.DRUMS] = istft_complex(perc_spec, n_fft=2048, hop_length=512, length=n_samples)
        out[StemKind.BASS] = istft_complex(harm_spec * bass_mask, n_fft=2048, hop_length=512, length=n_samples)
        out[StemKind.PIANO] = istft_complex(harm_spec * piano_mask, n_fft=2048, hop_length=512, length=n_samples)
        return out


class OnsetAutocorrBeatBackend(IBeatBackend):
    """Deterministic onset-envelope beat tracker for zero-weight offline tests."""

    @property
    def id(self) -> str:
        return "dsp_onset_beats"

    def track(self, audio: np.ndarray, sr: int = 44100, dynamic_tempo: bool = True) -> BeatGrid:
        mel = beat_this_log_mel(audio, sr=sr)  # [T, 128] at 50 fps
        flux = np.maximum(0.0, np.diff(mel, axis=0, prepend=mel[:1])).mean(axis=1)
        if float(np.max(flux)) > 1e-6:
            flux = flux / float(np.max(flux))

        # Estimate dominant period via autocorrelation across 60..180 BPM (17..50 frames at 50 fps)
        best_lag = 25  # 120 BPM
        best_score = -1.0
        for lag in range(16, 51):
            if lag < flux.size:
                score = float(np.dot(flux[:-lag], flux[lag:]))
                if score > best_score:
                    best_score = score
                    best_lag = lag

        # Align phase offset
        best_phase = 0
        best_p_score = -1.0
        for p in range(best_lag):
            s = float(np.sum(flux[p::best_lag]))
            if s > best_p_score:
                best_p_score = s
                best_phase = p

        beat_frames = np.arange(best_phase, flux.size, best_lag, dtype=np.float64)
        beats_sec = beat_frames / 50.0
        downbeats_sec = beats_sec[::4]
        return build_tempo_grid(beats_sec, downbeats_sec, duration_sec=audio.shape[-1] / sr, dynamic_tempo=dynamic_tempo)


class HarmonicPeakAmtBackend(IAmtBackend):
    """Deterministic STFT harmonic peak AMT + drum transient detector for zero-weight offline tests."""

    @property
    def id(self) -> str:
        return "dsp_harmonic_amt"

    def supports_stem(self, stem: StemKind) -> bool:
        return stem != StemKind.SFX

    def transcribe(
        self,
        stem_audio: np.ndarray,
        sr: int,
        stem: StemKind,
        onset_threshold: float = 0.50,
        frame_threshold: float = 0.30,
    ) -> RawTrackTranscription:
        mono = to_mono(stem_audio)
        if stem == StemKind.DRUMS:
            log_s = adtof_log_spec(mono, sr=sr)  # [T, B] at 100 fps
            flux = np.maximum(0.0, np.diff(log_s, axis=0, prepend=log_s[:1]))
            n_b = flux.shape[1]
            low = np.mean(flux[:, : max(1, n_b // 5)], axis=1)
            mid = np.mean(flux[:, n_b // 5 : (3 * n_b) // 5], axis=1)
            high = np.mean(flux[:, (3 * n_b) // 5 :], axis=1)

            def norm(v: np.ndarray) -> np.ndarray:
                m = float(np.max(v))
                return (v / m) if m > 1e-5 else np.zeros_like(v)

            probs = np.stack(
                [norm(low), norm(mid), norm(high), np.zeros_like(low), np.zeros_like(low)],
                axis=1,
            ).astype(np.float32)
            notes = decode_adtof_activations(probs, mono, sr=sr, fps=100.0)
            return RawTrackTranscription(stem=stem, backend_id=self.id, notes=notes, frame_rate_hz=100.0, onset_posterior=probs)

        # Pitched stem: build [T, 88] frame & onset posteriors from STFT pitch bins
        hop = 512
        fps = sr / hop
        mag = np.abs(stft_complex(mono, n_fft=4096, hop_length=hop))  # [2049, T]
        n_frames = mag.shape[1]
        frame_post = np.zeros((n_frames, 88), dtype=np.float32)
        bin_hz = sr / 4096.0
        for k in range(88):
            midi_p = 21 + k
            f0 = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
            b_idx = int(round(f0 / bin_hz))
            if 1 <= b_idx < mag.shape[0] - 1:
                frame_post[:, k] = np.max(mag[b_idx - 1 : b_idx + 2, :], axis=0)

        p_max = float(np.max(frame_post))
        if p_max > 1e-6:
            frame_post /= p_max

        onset_post = np.maximum(0.0, np.diff(frame_post, axis=0, prepend=0.0))
        o_max = float(np.max(onset_post))
        if o_max > 1e-6:
            onset_post = np.clip(0.35 * frame_post + 0.65 * (onset_post / o_max), 0.0, 1.0)

        spec_cfg = STEM_ROUTING[stem]
        notes, bends = decode_basic_pitch_posteriors(
            onset_post,
            frame_post,
            None,
            frame_rate_hz=fps,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            extract_pitch_bends=False,
            pitch_bend_range_semitones=spec_cfg.pitch_bend_range_semitones,
        )
        _ = list[PitchBendPoint](bends)
        return RawTrackTranscription(
            stem=stem,
            backend_id=self.id,
            notes=notes,
            pitch_bends=bends,
            frame_rate_hz=fps,
            onset_posterior=onset_post,
            frame_posterior=frame_post,
        )
