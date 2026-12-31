#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24"]
# ///
"""Download and convert all required open-weight AI models for Stem into `models/`.

Self-contained — requires only Python 3.10+ and NumPy (NO PyTorch, NO HuggingFace Hub,
and NO Git clone required!). Works via:

    python3 scripts/download_models.py
    # or with uv (auto-installs numpy in an ephemeral env):
    uv run scripts/download_models.py

Models downloaded and converted to Stem GGUF v3 format:
  1. beat_this  — CPJKU BeatThis! (MIT)               ~77 MiB ckpt -> ~39 MiB GGUF
  2. htdemucs   — Meta Research HTDemucs 6-Stem (MIT) ~52 MiB ckpt -> ~59 MiB GGUF
  3. deformer   — Meta/Sony DeFormer-S 12-Stem        ~176 MiB ckpt -> ~91 MiB GGUF
  4. roformer   — Mel-Band RoFormer Vocals (MIT)      ~871 MiB ckpt -> ~436 MiB GGUF
"""

from __future__ import annotations

import argparse
import collections
import fractions
import hashlib
import io
import json
import math
import os
import pickle
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # Only required when converting PyTorch checkpoints to GGUF (not for prebuilt ACE-Music GGUFs)


def _require_numpy() -> Any:
    if np is None:
        sys.stderr.write(
            "Error: NumPy is required to convert model weights to GGUF.\n"
            "Install it with one of:\n"
            "  pip install numpy\n"
            "  uv run scripts/download_models.py\n"
        )
        raise SystemExit(1)
    return np


# ============================================================================
# Model Registry & Upstream URLs
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name == "scripts" and (SCRIPT_DIR.parent / "CMakeLists.txt").is_file():
    DEFAULT_MODELS_DIR = SCRIPT_DIR.parent / "models"
else:
    DEFAULT_MODELS_DIR = SCRIPT_DIR / "models"

BEAT_THIS_URLS = {
    "final0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=final0.ckpt",
    "small0": "https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp/download?path=%2F&files=small0.ckpt",
}

HTDEMUCS_6S_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"

DEFORMER_URLS = {
    "s": "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_s.pt",
    "m": "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_m.pt",
}

MEL_BAND_ROFORMER_URL = "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt"

DEFORMER_STEM_SLUGS = [
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
]

ALL_MODEL_KEYS = ("beat_this", "htdemucs", "deformer", "roformer")
FISSION_DEFAULT_KEYS = ("fission_small", "fission_dereverb")
FISSION_OPTIONAL_KEYS = ("fission_large",)
FISSION_MODEL_KEYS = ("fission_small", "fission_large", "fission_dereverb")

STEM_FISSION_BASE = "https://huggingface.co/facebook/stem-fission/resolve/main"
STEM_FISSION_LICENSE = "MIT (Meta FAIR Stem Fission + PupuM2D)"

STEM_FISSION_SPECS: dict[str, dict[str, Any]] = {
    "fission_small": {
        "variant": "v1-small",
        "display_name": "Meta Stem Fission v1-Small (4-Stem Fast SOTA)",
        "encoder_file": "stem-fission-v1-Small-encoder-da2aaa09.pt",
        "separator_files": [
            ("drums,bass,other,vocals", "stem-fission-v1-Small-separator-967e9642.pt"),
        ],
        "residual": "",
        "extend_edges": 1,
        "enc": {"dim": 1024, "depth": 24, "heads": 16, "loudest_channel": 0},
        "sep": {
            "stems": 4,
            "dim": 384,
            "heads": 6,
            "bands": 128,
            "spectral_dim": 128,
            "spectral_heads": 4,
            "feature_layers": 25,
            "refinement_passes": 0,
            "strides": "1,2,4,8,8,4,2,1",
            "conv_kernel": 9,
            "value_gain": 1,
            "band_bias": 0,
        },
        "approx_download_mib": 1750,
        "approx_gguf_mib": {"q8_0": 490, "q4_0": 290},
    },
    "fission_large": {
        "variant": "v1-large",
        "display_name": "Meta Stem Fission v1-Large (4-Stem Studio SOTA)",
        "encoder_file": "stem-fission-v1-Large-encoder-8045edcd.pt",
        "separator_files": [
            ("vocals", "stem-fission-v1-Large-vocals-9b7b98a7.pt"),
            ("drums", "stem-fission-v1-Large-drums-d6cba0a7.pt"),
            ("bass", "stem-fission-v1-Large-bass-ebeedc44.pt"),
        ],
        "residual": "other",
        "extend_edges": 1,
        "enc": {"dim": 1280, "depth": 32, "heads": 16, "loudest_channel": 0},
        "sep": {
            "stems": 1,
            "dim": 512,
            "heads": 8,
            "bands": 256,
            "spectral_dim": 192,
            "spectral_heads": 8,
            "feature_layers": 33,
            "refinement_passes": 3,
            "strides": "1,1,1,1,1,1,1,1",
            "conv_kernel": 0,
            "value_gain": 0,
            "band_bias": 0,
        },
        "approx_download_mib": 3950,
        "approx_gguf_mib": {"q8_0": 1120, "q4_0": 660},
    },
    "fission_dereverb": {
        "variant": "dereverb-v1-large",
        "display_name": "Meta Stem Fission De-Reverb v1-Large (Dry Vocals + Reverb)",
        "encoder_file": "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        "separator_files": [
            ("vocals", "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"),
        ],
        "residual": "reverb",
        "extend_edges": 0,
        "enc": {"dim": 1280, "depth": 32, "heads": 16, "loudest_channel": 1},
        "sep": {
            "stems": 1,
            "dim": 512,
            "heads": 8,
            "bands": 256,
            "spectral_dim": 192,
            "spectral_heads": 8,
            "feature_layers": 33,
            "refinement_passes": 0,
            "strides": "1,1,1,1,1,1,1,1",
            "conv_kernel": 0,
            "value_gain": 1,
            "band_bias": 1,
        },
        "approx_download_mib": 3480,
        "approx_gguf_mib": {"q8_0": 980, "q4_0": 570},
    },
}

@dataclass(frozen=True)
class ModelSpec:
    key: str
    manifest_role: str
    display_name: str
    license_str: str
    url: str
    cache_relpath: str
    gguf_filename: str
    approx_download_mib: int
    approx_gguf_mib: int
    required: bool


def build_model_specs(
    deformer_variant: str = "s",
    fast_beat: bool = False,
    roformer_dtype: str = "f16",
    fission_dtype: str = "q8_0",
) -> dict[str, ModelSpec]:
    beat_tier = "small0" if fast_beat else "final0"
    deformer_pt = f"deformer_{deformer_variant}.pt"
    specs = {
        "beat_this": ModelSpec(
            key="beat_this",
            manifest_role="beat_tracker",
            display_name=f"CPJKU BeatThis! ({beat_tier})",
            license_str="MIT (CPJKU BeatThis!)",
            url=BEAT_THIS_URLS[beat_tier],
            cache_relpath=f"beat_this_{beat_tier}.ckpt",
            gguf_filename=f"beat-this-{beat_tier}-f16.gguf",
            approx_download_mib=8 if fast_beat else 77,
            approx_gguf_mib=4 if fast_beat else 39,
            required=True,
        ),
        "htdemucs": ModelSpec(
            key="htdemucs",
            manifest_role="fast_separator",
            display_name="Meta HTDemucs 6-Stem",
            license_str="MIT (Meta Research HTDemucs 6-Stem)",
            url=HTDEMUCS_6S_URL,
            cache_relpath="htdemucs/htdemucs_6s.th",
            gguf_filename="htdemucs-6s-f16.gguf",
            approx_download_mib=52,
            approx_gguf_mib=59,
            required=True,
        ),
        "deformer": ModelSpec(
            key="deformer",
            manifest_role="separator",
            display_name=f"Meta/Sony DeFormer-{deformer_variant.upper()} 12-Stem",
            license_str="CC-BY-NC 4.0 (Meta/Sony DeFormer 12-Stem)",
            url=DEFORMER_URLS[deformer_variant],
            cache_relpath=f"deformer/{deformer_pt}",
            gguf_filename=f"deformer-{deformer_variant}-f16.gguf",
            approx_download_mib=580 if deformer_variant == "m" else 176,
            approx_gguf_mib=290 if deformer_variant == "m" else 91,
            required=False,
        ),
        "roformer": ModelSpec(
            key="roformer",
            manifest_role="karaoke_separator",
            display_name=f"Mel-Band RoFormer Vocals ({roformer_dtype.upper()})",
            license_str="MIT (KimberleyJSN Mel-Band RoFormer)",
            url=MEL_BAND_ROFORMER_URL,
            cache_relpath="mel_band_roformer/MelBandRoformer.ckpt",
            gguf_filename=f"mel-band-roformer-vocal-{roformer_dtype}.gguf",
            approx_download_mib=871,
            approx_gguf_mib=232 if roformer_dtype == "q8_0" else 436,
            required=False,
        ),
    }
    for fkey, fmeta in STEM_FISSION_SPECS.items():
        var = fmeta["variant"]
        specs[fkey] = ModelSpec(
            key=fkey,
            manifest_role=fkey,
            display_name=f"{fmeta['display_name']} [{fission_dtype.upper()}]",
            license_str=STEM_FISSION_LICENSE,
            url=f"{STEM_FISSION_BASE}/{fmeta['encoder_file']}",
            cache_relpath=f"stem_fission/{fmeta['encoder_file']}",
            gguf_filename=f"stem-fission-{var}-{fission_dtype}.gguf",
            approx_download_mib=int(fmeta["approx_download_mib"]),
            approx_gguf_mib=int(fmeta["approx_gguf_mib"][fission_dtype]),
            required=False,
        )
    return specs


# ============================================================================
# Self-Contained GGUF v3 Writer (F32, F16, Q8_0 — 32-byte aligned)
# ============================================================================

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
QK4_0 = 32
QK8_0 = 32


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q8_0 = 8


class GGUFValueType(IntEnum):
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _quantize_q4_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % QK4_0 != 0:
        raise ValueError(f"Q4_0 requires element count divisible by {QK4_0}, got {flat.size}")
    blocks = flat.reshape(-1, QK4_0)
    idx_max = np.argmax(np.abs(blocks), axis=1)
    signed_max = blocks[np.arange(blocks.shape[0]), idx_max]
    d = (signed_max / -8.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)[:, np.newaxis]
    q = np.clip(np.trunc(blocks * inv_d + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by {QK8_0}, got {flat.size}")
    blocks = flat.reshape(-1, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[:, np.newaxis]
    qs = np.clip(np.round(blocks * inv_d), -128, 127).astype(np.int8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


@dataclass
class _PendingTensor:
    name: str
    shape_np: tuple[int, ...]
    ggml_type: GGMLType
    payload: bytes


class GGUFWriter:
    """Minimal, deterministic GGUF v3 binary writer matching ggml-vulkan."""

    def __init__(self, architecture: str, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        self.alignment = alignment
        self.kv: list[tuple[str, GGUFValueType, Any]] = []
        self.tensors: list[_PendingTensor] = []
        self.add_string("general.architecture", architecture)
        if alignment != GGUF_DEFAULT_ALIGNMENT:
            self.add_uint32("general.alignment", alignment)

    def add_string(self, key: str, value: str) -> None:
        self.kv.append((key, GGUFValueType.STRING, value))

    def add_uint32(self, key: str, value: int) -> None:
        self.kv.append((key, GGUFValueType.UINT32, int(value)))

    def add_float32(self, key: str, value: float) -> None:
        self.kv.append((key, GGUFValueType.FLOAT32, float(value)))

    def add_string_list(self, key: str, values: list[str]) -> None:
        self.kv.append((key, GGUFValueType.ARRAY, (GGUFValueType.STRING, list(values))))

    def add_tensor(self, name: str, array: np.ndarray, ggml_type: GGMLType = GGMLType.F32) -> None:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"GGUF tensor name exceeds 63 bytes: '{name}'")
        arr = np.ascontiguousarray(array)
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"ggml supports 1D..4D tensors, got shape {arr.shape} for '{name}'")

        effective_type = ggml_type
        if effective_type in (GGMLType.Q8_0, GGMLType.Q4_0) and (arr.ndim < 2 or arr.shape[-1] % QK8_0 != 0):
            effective_type = GGMLType.F32 if arr.ndim == 1 else GGMLType.F16

        if effective_type == GGMLType.F32:
            payload = arr.astype(np.float32, copy=False).tobytes()
        elif effective_type == GGMLType.F16:
            payload = arr.astype(np.float16, copy=False).tobytes()
        elif effective_type == GGMLType.Q4_0:
            payload = _quantize_q4_0(arr)
        elif effective_type == GGMLType.Q8_0:
            payload = _quantize_q8_0(arr)
        else:
            raise ValueError(f"Unsupported GGMLType: {effective_type}")

        self.tensors.append(_PendingTensor(name=name, shape_np=tuple(arr.shape), ggml_type=effective_type, payload=payload))

    @staticmethod
    def _encode_scalar(vtype: GGUFValueType, val: Any) -> bytes:
        if vtype == GGUFValueType.UINT32:
            return struct.pack("<I", val)
        if vtype == GGUFValueType.INT32:
            return struct.pack("<i", val)
        if vtype == GGUFValueType.FLOAT32:
            return struct.pack("<f", val)
        if vtype == GGUFValueType.BOOL:
            return struct.pack("<?", val)
        if vtype == GGUFValueType.STRING:
            return _pack_string(val)
        raise ValueError(f"Unsupported GGUF scalar type: {vtype}")

    def _encode_kv(self, key: str, vtype: GGUFValueType, val: Any) -> bytes:
        out = bytearray(_pack_string(key))
        out += struct.pack("<I", int(vtype))
        if vtype == GGUFValueType.ARRAY:
            elem_type, items = val
            out += struct.pack("<IQ", int(elem_type), len(items))
            for item in items:
                out += self._encode_scalar(elem_type, item)
        else:
            out += self._encode_scalar(vtype, val)
        return bytes(out)

    def write(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")

        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        for k, vt, val in self.kv:
            header += self._encode_kv(k, vt, val)

        data_offset = 0
        tensor_offsets: list[int] = []
        for t in self.tensors:
            data_offset = _align_offset(data_offset, self.alignment)
            tensor_offsets.append(data_offset)
            data_offset += len(t.payload)

        for t, rel_offset in zip(self.tensors, tensor_offsets):
            header += _pack_string(t.name)
            header += struct.pack("<I", len(t.shape_np))
            for dim in reversed(t.shape_np):
                header += struct.pack("<Q", int(dim))
            header += struct.pack("<IQ", int(t.ggml_type), rel_offset)

        pad_header = _align_offset(len(header), self.alignment) - len(header)
        header += b"\x00" * pad_header

        try:
            with tmp.open("wb") as f:
                f.write(header)
                pos = 0
                for t, rel_offset in zip(self.tensors, tensor_offsets):
                    if rel_offset > pos:
                        f.write(b"\x00" * (rel_offset - pos))
                        pos = rel_offset
                    f.write(t.payload)
                    pos += len(t.payload)
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return target


# ============================================================================
# Pure-NumPy PyTorch ZIP Checkpoint Loader (Zero PyTorch Dependency!)
# ============================================================================

_TORCH_STORAGE_DTYPES: dict[str, Any] = (
    {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "HalfStorage": np.float16,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "ShortStorage": np.int16,
        "CharStorage": np.int8,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
        "BFloat16Storage": "bf16",
    }
    if np is not None
    else {}
)


class _StorageRef:
    __slots__ = ("key", "dtype", "numel")

    def __init__(self, key: str, dtype: Any, numel: int) -> None:
        self.key = key
        self.dtype = dtype
        self.numel = numel


class _StubObject:
    """Safe placeholder for pickled class instances (e.g. HTDemucs klass or OmegaConf metadata)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


def load_pytorch_checkpoint(path: Path) -> Any:
    """Load a PyTorch `.pt`/`.ckpt`/`.th` checkpoint using pure stdlib + NumPy.

    Falls back to `torch.load` only if a legacy non-ZIP pickle checkpoint is encountered.
    """
    if not zipfile.is_zipfile(path):
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"{path.name} uses legacy non-ZIP PyTorch pickle format; install `torch` to load it."
            ) from exc
        return torch.load(str(path), map_location="cpu", weights_only=False)

    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = next((n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            raise RuntimeError(f"Invalid PyTorch ZIP archive (missing data.pkl): {path}")
        prefix = pkl_name.rsplit("data.pkl", 1)[0]
        storage_cache: dict[str, np.ndarray] = {}

        def _load_storage(st: _StorageRef) -> np.ndarray:
            if st.key not in storage_cache:
                raw = zf.read(f"{prefix}data/{st.key}")
                if st.dtype == "bf16":
                    u16 = np.frombuffer(raw, dtype=np.uint16, count=st.numel)
                    storage_cache[st.key] = (u16.astype(np.uint32) << 16).view(np.float32).copy()
                else:
                    storage_cache[st.key] = np.frombuffer(raw, dtype=st.dtype, count=st.numel).copy()
            return storage_cache[st.key]

        def _rebuild_tensor(
            st: _StorageRef,
            offset: int,
            size: tuple[int, ...],
            stride: tuple[int, ...],
            requires_grad: bool = False,
            backward_hooks: Any = None,
            metadata: Any = None,
        ) -> np.ndarray:
            arr = _load_storage(st)
            if not size:
                return arr[offset : offset + 1].reshape(()).copy()
            if any(int(d) == 0 for d in size):
                return np.empty(tuple(int(d) for d in size), dtype=arr.dtype)
            itemsize = arr.strides[0]
            byte_strides = tuple(int(s) * itemsize for s in stride)
            view = np.lib.stride_tricks.as_strided(
                arr[offset:], shape=tuple(int(d) for d in size), strides=byte_strides
            )
            return np.ascontiguousarray(view)

        def _rebuild_parameter(data: Any, requires_grad: bool = False, backward_hooks: Any = None, *rest: Any) -> Any:
            return data

        class _SafeTorchUnpickler(pickle.Unpickler):
            def persistent_load(self, pid: Any) -> Any:
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    _, st_cls, key, _location, numel = pid[:5]
                    st_name = getattr(st_cls, "__name__", str(st_cls))
                    if st_name not in _TORCH_STORAGE_DTYPES:
                        raise RuntimeError(f"Unsupported PyTorch storage type: {st_name}")
                    return _StorageRef(str(key), _TORCH_STORAGE_DTYPES[st_name], int(numel))
                return pid

            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                    return _rebuild_tensor
                if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                    return _rebuild_parameter
                if module == "torch" and name in _TORCH_STORAGE_DTYPES:
                    return type(name, (), {})
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "fractions" and name == "Fraction":
                    return fractions.Fraction
                if module == "builtins" and name in ("set", "frozenset", "slice", "complex", "bytearray", "range", "dict", "list", "tuple"):
                    return getattr(__builtins__, name) if hasattr(__builtins__, name) else __builtins__[name]  # type: ignore[index]
                if module == "codecs" and name == "encode":
                    import codecs

                    return codecs.encode
                # Safe stub for any third-party/metadata classes (demucs, beat_this, omegaconf, etc.)
                return type(name, (_StubObject,), {})

        return _SafeTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()


def _to_f32_array(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val, dtype=np.float32)
    if hasattr(val, "detach"):
        return np.ascontiguousarray(val.detach().cpu().float().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(val, dtype=np.float32), dtype=np.float32)


def _is_tensor_like(val: Any) -> bool:
    return isinstance(val, np.ndarray) or hasattr(val, "detach")


# ============================================================================
# DSP Tables & Per-Architecture GGUF Converters
# ============================================================================

def _periodic_hann_window(length: int) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)).astype(np.float32)


def _slaney_mel_filterbank(
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 11000.0,
) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freq: np.ndarray | float) -> np.ndarray:
        f = np.atleast_1d(np.asarray(freq, dtype=np.float64))
        mels = f / f_sp
        log_region = f >= min_log_hz
        mels[log_region] = min_log_mel + np.log(f[log_region] / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        m = np.atleast_1d(np.asarray(mels, dtype=np.float64))
        freqs = f_sp * m
        log_region = m >= min_log_mel
        freqs[log_region] = min_log_hz * np.exp(logstep * (m[log_region] - min_log_mel))
        return freqs

    mel_pts = np.linspace(float(hz_to_mel(fmin)[0]), float(hz_to_mel(fmax)[0]), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = np.subtract.outer(hz_pts, fft_freqs)
    for i in range(n_mels):
        weights[i] = np.maximum(0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    weights *= (2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]))[:, np.newaxis]
    return weights.astype(np.float32)


def _choose_weight_type(name: str, arr: np.ndarray, default_type: GGMLType) -> GGMLType:
    lower = name.lower()
    if arr.ndim <= 1 or arr.size < 256:
        return GGMLType.F32
    if any(tok in lower for tok in ("norm", "ln", "gn", "bn", "bias", "slot_scale", "slot_bias", "rope", "mel_fb", "window")):
        return GGMLType.F32
    return default_type


def _sanitize_state_dict(raw_obj: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    config: dict[str, Any] = {}
    if not isinstance(raw_obj, dict):
        raise TypeError(f"Unsupported checkpoint container: {type(raw_obj)}")
    if isinstance(raw_obj.get("config"), dict):
        config = dict(raw_obj["config"])
    elif isinstance(raw_obj.get("hyper_parameters"), dict):
        config = dict(raw_obj["hyper_parameters"])

    if isinstance(raw_obj.get("model"), dict):
        sd = raw_obj["model"]
    elif isinstance(raw_obj.get("model_weights"), dict):
        sd = raw_obj["model_weights"]
        if isinstance(raw_obj.get("model_info"), dict):
            config = dict(raw_obj["model_info"])
    elif isinstance(raw_obj.get("state_dict"), dict):
        sd = raw_obj["state_dict"]
    else:
        sd = {k: v for k, v in raw_obj.items() if _is_tensor_like(v)}

    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if not _is_tensor_like(v):
            continue
        clean_k = k.removeprefix("model.").removeprefix("module.")
        arr = _to_f32_array(v)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 4:
            lead = int(np.prod(arr.shape[:-3]))
            arr = arr.reshape(lead, *arr.shape[-3:])
        out[clean_k] = np.ascontiguousarray(arr, dtype=np.float32)
    return out, config


def _deformer_fis_rope_cos_sin(n_streams: int, n_tokens: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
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


def convert_beat_this(checkpoint_path: Path, output_path: Path, ggml_type: GGMLType = GGMLType.F16) -> Path:
    raw = load_pytorch_checkpoint(checkpoint_path)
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
    head_dim = max(2, transformer_dim // max(1, n_heads))
    writer.add_uint32("beat_this.transformer_dim", transformer_dim)
    writer.add_uint32("beat_this.n_heads", n_heads)
    if config:
        writer.add_string("beat_this.config_json", json.dumps(config, default=str))

    writer.add_tensor("dsp.hann_window", _periodic_hann_window(1024), GGMLType.F32)
    writer.add_tensor("dsp.slaney_mel_fb", _slaney_mel_filterbank(), GGMLType.F32)

    max_frames = int(round(30.0 * 50.0)) + 16
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(np.arange(max_frames, dtype=np.float32), inv_freq)
    writer.add_tensor("rope.time_cos", np.cos(freqs).astype(np.float32), GGMLType.F32)
    writer.add_tensor("rope.time_sin", np.sin(freqs).astype(np.float32), GGMLType.F32)

    for name, arr in sorted(tensors.items()):
        writer.add_tensor(name, arr, _choose_weight_type(name, arr, ggml_type))
    return writer.write(output_path)


def convert_htdemucs(checkpoint_path: Path, output_path: Path, ggml_type: GGMLType = GGMLType.F16) -> Path:
    ckpt = load_pytorch_checkpoint(checkpoint_path)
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

    writer.add_tensor("dsp.hann_window", _periodic_hann_window(n_fft), GGMLType.F32)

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
        if not _is_tensor_like(v):
            continue
        arr = _to_f32_array(v)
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
            if ks != 8:
                raise RuntimeError(f"Unexpected HTDemucs conv_tr kernel size {ks} for {k}")
            w_patch = np.ascontiguousarray(arr.transpose(2, 1, 0).reshape(ks * cout, cin), dtype=np.float32)
            writer.add_tensor(k + ".patch_mat", w_patch, ggml_type)
            continue

        if arr.ndim == 2 and ("self_attn" in k or "cross_attn" in k or "linear1" in k or "linear2" in k):
            dt = ggml_type
        elif arr.ndim >= 3:
            dt = ggml_type
        else:
            dt = GGMLType.F32
        writer.add_tensor(k, arr, dt)

    return writer.write(output_path)


def convert_deformer(checkpoint_path: Path, output_path: Path, ggml_type: GGMLType = GGMLType.F16) -> Path:
    raw = load_pytorch_checkpoint(checkpoint_path)
    tensors, config = _sanitize_state_dict(raw)

    sr = int(config.get("sample_rate", 44100))
    seg_samples = int(config.get("segment_samples", round(4.0 * sr)))
    n_fft = int(config.get("nfft", 4096))
    hop_length = int(config.get("hop_size", 1024))

    writer = GGUFWriter("stem.deformer")
    writer.add_string("general.name", "DeFormer-12Stem")
    writer.add_uint32("deformer.sample_rate", sr)
    writer.add_uint32("deformer.n_fft", n_fft)
    writer.add_uint32("deformer.hop_length", hop_length)
    writer.add_uint32("deformer.window_samples", seg_samples)
    writer.add_uint32("deformer.num_stems", 12)
    writer.add_string_list("deformer.stems", DEFORMER_STEM_SLUGS)
    if config:
        writer.add_string("deformer.config_json", json.dumps(config, default=str))

    writer.add_tensor("dsp.rect_window", np.ones(n_fft, dtype=np.float32), GGMLType.F32)
    ola_win = np.maximum(_periodic_hann_window(seg_samples), np.float32(1e-2))
    writer.add_tensor("dsp.ola_hann_window", ola_win, GGMLType.F32)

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


def _roformer_mel_band_tables(sr: int = 44100, n_fft: int = 2048, n_bands: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freqs: Any) -> np.ndarray:
        arr = np.asanyarray(freqs, dtype=np.float64)
        mels = arr / f_sp
        return np.where(arr >= min_log_hz, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)

    def mel_to_hz(mels: Any) -> np.ndarray:
        arr = np.asanyarray(mels, dtype=np.float64)
        freqs = f_sp * arr
        return np.where(arr >= min_log_mel, min_log_hz * np.exp(logstep * (arr - min_log_mel)), freqs)

    n_freqs = 1 + n_fft // 2
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(sr / 2.0)), n_bands + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_bands, n_freqs), dtype=np.float32)
    for i in range(n_bands):
        weights[i] = np.maximum(0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    weights *= (2.0 / (mel_f[2 : n_bands + 2] - mel_f[:n_bands]))[:, None]
    weights[0, 0] = 1.0
    weights[-1, -1] = 1.0

    freqs_per_band = weights > 0.0
    band_widths = freqs_per_band.sum(axis=1).astype(np.int32)
    inv_num_bands = (1.0 / np.maximum(freqs_per_band.sum(axis=0).astype(np.float32), 1.0)).astype(np.float32)
    freq_indices = np.concatenate([np.nonzero(freqs_per_band[b])[0] for b in range(n_bands)]).astype(np.int32)
    return band_widths, freq_indices, inv_num_bands


def convert_roformer(checkpoint_path: Path, output_path: Path, ggml_type: GGMLType = GGMLType.F16) -> Path:
    ck = load_pytorch_checkpoint(checkpoint_path)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    sr, n_fft, hop, chunk_samples = 44100, 2048, 441, 352800
    dim, depth, n_bands, heads, dim_head = 384, 6, 60, 8, 64

    band_widths, freq_indices_mono, inv_num_bands = _roformer_mel_band_tables(sr, n_fft, n_bands)
    for b, w in enumerate(band_widths.tolist()):
        got = int(_to_f32_array(sd[f"band_split.to_features.{b}.0.gamma"]).shape[0])
        if got != 4 * w:
            raise RuntimeError(f"RoFormer band {b} dim mismatch: checkpoint={got}, expected={4 * w}")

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

    writer.add_tensor("dsp.hann_window", _periodic_hann_window(n_fft), GGMLType.F32)
    writer.add_tensor("roformer.band_widths", band_widths.astype(np.float32), GGMLType.F32)
    writer.add_tensor("roformer.freq_indices", freq_indices_mono.astype(np.float32), GGMLType.F32)
    writer.add_tensor("roformer.inv_num_bands", inv_num_bands.astype(np.float32), GGMLType.F32)

    def np_f32(key: str) -> np.ndarray:
        return _to_f32_array(sd[key])

    bs_w_type = GGMLType.F16 if ggml_type == GGMLType.F16 else GGMLType.F32
    for b in range(n_bands):
        writer.add_tensor(f"bs.{b}.norm", np_f32(f"band_split.to_features.{b}.0.gamma"), GGMLType.F32)
        writer.add_tensor(f"bs.{b}.w", np_f32(f"band_split.to_features.{b}.1.weight"), bs_w_type)
        writer.add_tensor(f"bs.{b}.b", np_f32(f"band_split.to_features.{b}.1.bias"), GGMLType.F32)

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


def convert_stem_fission(
    fkey: str,
    enc_ckpt_path: Path,
    sep_ckpt_paths: list[tuple[str, Path]],
    output_path: Path,
    quant_type: GGMLType = GGMLType.Q8_0,
) -> Path:
    """Convert Meta Stem Fission checkpoints (AudioEncoder + 1 or 3 Separators) into one quantized GGUF."""
    fmeta = STEM_FISSION_SPECS[fkey]
    enc_cfg = fmeta["enc"]
    sep_cfg = fmeta["sep"]
    depth = int(enc_cfg["depth"])
    strides = [int(s) for s in str(sep_cfg["strides"]).split(",")]
    n_layers = len(strides)
    n_levels = int(math.log2(max(strides))) if max(strides) > 1 else 0
    has_conv = int(sep_cfg["conv_kernel"]) > 0
    has_vgain = int(sep_cfg["value_gain"]) != 0
    has_bbias = int(sep_cfg["band_bias"]) != 0
    n_passes = int(sep_cfg["refinement_passes"])

    writer = GGUFWriter("stem_fission")
    writer.add_string("general.name", f"Meta Stem Fission {fmeta['variant']}")
    writer.add_string("general.license", "MIT")
    writer.add_string("fission.variant", str(fmeta["variant"]))
    writer.add_uint32("fission.sample_rate", 44100)
    writer.add_uint32("fission.n_fft", 2048)
    writer.add_uint32("fission.hop_length", 441)
    writer.add_uint32("fission.chunk_samples", 8 * 44100)

    writer.add_uint32("fission.enc.sample_rate", 24000)
    writer.add_uint32("fission.enc.n_fft", 1024)
    writer.add_uint32("fission.enc.hop_length", 240)
    writer.add_uint32("fission.enc.n_mels", 128)
    writer.add_uint32("fission.enc.dim", int(enc_cfg["dim"]))
    writer.add_uint32("fission.enc.depth", depth)
    writer.add_uint32("fission.enc.heads", int(enc_cfg["heads"]))
    writer.add_uint32("fission.enc.loudest_channel", int(enc_cfg["loudest_channel"]))

    writer.add_uint32("fission.sep.stems", int(sep_cfg["stems"]))
    writer.add_uint32("fission.sep.dim", int(sep_cfg["dim"]))
    writer.add_uint32("fission.sep.heads", int(sep_cfg["heads"]))
    writer.add_uint32("fission.sep.bands", int(sep_cfg["bands"]))
    writer.add_uint32("fission.sep.spectral_dim", int(sep_cfg["spectral_dim"]))
    writer.add_uint32("fission.sep.spectral_heads", int(sep_cfg["spectral_heads"]))
    writer.add_uint32("fission.sep.feature_layers", int(sep_cfg["feature_layers"]))
    writer.add_uint32("fission.sep.refinement_passes", n_passes)
    writer.add_uint32("fission.sep.conv_kernel", int(sep_cfg["conv_kernel"]))
    writer.add_uint32("fission.sep.value_gain", int(sep_cfg["value_gain"]))
    writer.add_uint32("fission.sep.band_bias", int(sep_cfg["band_bias"]))
    writer.add_uint32("fission.sep.extend_edges", int(fmeta["extend_edges"]))
    writer.add_string("fission.sep.strides", str(sep_cfg["strides"]))
    writer.add_uint32("fission.sep.num_submodels", len(sep_ckpt_paths))
    writer.add_string_list("fission.sep.submodel_stems", [s for s, _ in sep_ckpt_paths])
    writer.add_string("fission.sep.residual", str(fmeta["residual"]))

    # Embed exact periodic Hann windows and Slaney 128-mel filterbank (24 kHz, 1024 FFT)
    writer.add_tensor("dsp.hann_1024", _periodic_hann_window(1024), GGMLType.F32)
    writer.add_tensor("dsp.hann_2048", _periodic_hann_window(2048), GGMLType.F32)
    writer.add_tensor("dsp.mel_fb", _slaney_mel_filterbank(24000, 1024, 128, 0.0, 12000.0), GGMLType.F32)

    # 1. Convert shared AudioEncoder (quantize large 2D linear layers to Q8_0/Q4_0; free dict immediately!)
    print(f"    -> Quantizing AudioEncoder ({enc_ckpt_path.name}) ...", flush=True)
    enc_sd, _ = _sanitize_state_dict(load_pytorch_checkpoint(enc_ckpt_path))

    def _get(sd: dict[str, np.ndarray], key: str) -> np.ndarray:
        if key not in sd:
            raise KeyError(f"Missing expected Stem Fission tensor '{key}'")
        return sd[key]

    pw = _get(enc_sd, "patch_embedding.weight")  # [dim, 1, 4, 16] -> [dim, 64]
    writer.add_tensor("enc.patch.w", pw.reshape(pw.shape[0], -1), GGMLType.F16)
    writer.add_tensor("enc.patch.b", _get(enc_sd, "patch_embedding.bias"), GGMLType.F32)
    writer.add_tensor("enc.patch.nw", _get(enc_sd, "patch_norm.weight"), GGMLType.F32)
    writer.add_tensor("enc.patch.nb", _get(enc_sd, "patch_norm.bias"), GGMLType.F32)

    for i in range(depth):
        src_p = f"blocks.{i}"
        dst_p = f"enc.b.{i}"
        writer.add_tensor(f"{dst_p}.an.w", _get(enc_sd, f"{src_p}.attention_norm.weight"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.an.b", _get(enc_sd, f"{src_p}.attention_norm.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.qkv.w", _get(enc_sd, f"{src_p}.qkv.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.qkv.b", _get(enc_sd, f"{src_p}.qkv.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.ao.w", _get(enc_sd, f"{src_p}.attention_out.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.ao.b", _get(enc_sd, f"{src_p}.attention_out.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fn.w", _get(enc_sd, f"{src_p}.feed_forward_norm.weight"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fn.b", _get(enc_sd, f"{src_p}.feed_forward_norm.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fi.w", _get(enc_sd, f"{src_p}.feed_forward_in.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.fi.b", _get(enc_sd, f"{src_p}.feed_forward_in.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fo.w", _get(enc_sd, f"{src_p}.feed_forward_out.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.fo.b", _get(enc_sd, f"{src_p}.feed_forward_out.bias"), GGMLType.F32)

    writer.add_tensor("enc.norm.w", _get(enc_sd, "norm.weight"), GGMLType.F32)
    writer.add_tensor("enc.norm.b", _get(enc_sd, "norm.bias"), GGMLType.F32)
    del enc_sd

    # 2. Convert each Separator submodel (1 for Small/Dereverb, 3 for Large: vocals/drums/bass)
    def _add_spectral_attn(sd: dict[str, np.ndarray], src_p: str, dst_p: str) -> None:
        q = _get(sd, f"{src_p}.queries")  # [sheads, Q, shead_dim] -> [1, sheads, Q, shead_dim]
        b = _get(sd, f"{src_p}.bias")     # [sheads, Q, K] -> [1, sheads, Q, K] (F16 mask for Vulkan FA!)
        writer.add_tensor(f"{dst_p}.q", q[np.newaxis, ...], GGMLType.F32)
        writer.add_tensor(f"{dst_p}.bias", b[np.newaxis, ...], GGMLType.F16)
        writer.add_tensor(f"{dst_p}.n", _get(sd, f"{src_p}.norm.weight"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.kv.w", _get(sd, f"{src_p}.key_value.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.o.w", _get(sd, f"{src_p}.out.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.fn", _get(sd, f"{src_p}.feed_forward_norm.weight"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fi.w", _get(sd, f"{src_p}.feed_forward_in.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.fi.b", _get(sd, f"{src_p}.feed_forward_in.bias"), GGMLType.F32)
        writer.add_tensor(f"{dst_p}.fo.w", _get(sd, f"{src_p}.feed_forward_out.weight"), quant_type)
        writer.add_tensor(f"{dst_p}.fo.b", _get(sd, f"{src_p}.feed_forward_out.bias"), GGMLType.F32)

    for m_idx, (stems_csv, sep_path) in enumerate(sep_ckpt_paths):
        print(f"    -> Quantizing Separator [{stems_csv}] ({sep_path.name}) ...", flush=True)
        sd, _ = _sanitize_state_dict(load_pytorch_checkpoint(sep_path))
        sp = f"s{m_idx}"

        if n_passes > 0:
            writer.add_tensor(f"{sp}.pass_emb", _get(sd, "pass_embedding"), GGMLType.F32)

        # SpectralEncoder
        writer.add_tensor(f"{sp}.se.ci.w", _get(sd, "encoder.conv_in.weight"), GGMLType.F16)
        writer.add_tensor(f"{sp}.se.ci.b", _get(sd, "encoder.conv_in.bias"), GGMLType.F32)
        writer.add_tensor(f"{sp}.se.ni", _get(sd, "encoder.norm_in.weight"), GGMLType.F32)
        _add_spectral_attn(sd, "encoder.attention", f"{sp}.se.a")
        writer.add_tensor(f"{sp}.se.co.w", _get(sd, "encoder.conv_out.weight"), GGMLType.F16)
        writer.add_tensor(f"{sp}.se.co.b", _get(sd, "encoder.conv_out.bias"), GGMLType.F32)
        writer.add_tensor(f"{sp}.se.no", _get(sd, "encoder.norm_out.weight"), GGMLType.F32)

        # SpectralDecoder
        writer.add_tensor(f"{sp}.sd.ci.w", _get(sd, "decoder.conv_in.weight"), GGMLType.F16)
        writer.add_tensor(f"{sp}.sd.ci.b", _get(sd, "decoder.conv_in.bias"), GGMLType.F32)
        _add_spectral_attn(sd, "decoder.attention", f"{sp}.sd.a")
        writer.add_tensor(f"{sp}.sd.co.w", _get(sd, "decoder.conv_out.weight"), GGMLType.F16)
        writer.add_tensor(f"{sp}.sd.co.b", _get(sd, "decoder.conv_out.bias"), GGMLType.F32)

        # Adapters (0..n_layers)
        for a in range(n_layers + 1):
            ap = f"{sp}.ad.{a}"
            writer.add_tensor(f"{ap}.lw", _get(sd, f"adapters.{a}.layer_weight"), GGMLType.F32)
            writer.add_tensor(f"{ap}.lb", _get(sd, f"adapters.{a}.layer_bias"), GGMLType.F32)
            writer.add_tensor(f"{ap}.pi.w", _get(sd, f"adapters.{a}.proj_in.weight"), quant_type)
            writer.add_tensor(f"{ap}.pi.b", _get(sd, f"adapters.{a}.proj_in.bias"), GGMLType.F32)
            writer.add_tensor(f"{ap}.po.w", _get(sd, f"adapters.{a}.proj_out.weight"), quant_type)
            writer.add_tensor(f"{ap}.po.b", _get(sd, f"adapters.{a}.proj_out.bias"), GGMLType.F32)
            cw = _get(sd, f"adapters.{a}.conv.weight")  # [dim, 1, 3] -> [dim, 1, 1, 3] for conv_2d_dw
            writer.add_tensor(f"{ap}.cw", cw.reshape(cw.shape[0], 1, 1, cw.shape[2]), GGMLType.F16)
            writer.add_tensor(f"{ap}.cb", _get(sd, f"adapters.{a}.conv.bias"), GGMLType.F32)

        # Axial Layers (time + band blocks)
        for l in range(n_layers):
            for axis_src, axis_dst, is_time in (("time", "t", True), ("band", "b", False)):
                src_b = f"layers.{l}.{axis_src}"
                dst_b = f"{sp}.l.{l}.{axis_dst}"
                writer.add_tensor(f"{dst_b}.an", _get(sd, f"{src_b}.attention.norm.weight"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.qkv.w", _get(sd, f"{src_b}.attention.qkv.weight"), quant_type)
                writer.add_tensor(f"{dst_b}.g.w", _get(sd, f"{src_b}.attention.gate.weight"), GGMLType.F16)
                writer.add_tensor(f"{dst_b}.g.b", _get(sd, f"{src_b}.attention.gate.bias"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.ao.w", _get(sd, f"{src_b}.attention.out.weight"), quant_type)
                if has_vgain:
                    vg = _get(sd, f"{src_b}.attention.value_gain").reshape(1, -1, 1)  # GGML [1, heads, 1]
                    writer.add_tensor(f"{dst_b}.vg", vg, GGMLType.F32)
                if (not is_time) and has_bbias:
                    bb = _get(sd, f"{src_b}.attention.bias")  # [heads, bands, bands] -> [1, heads, bands, bands] F16
                    writer.add_tensor(f"{dst_b}.ab", bb[np.newaxis, ...], GGMLType.F16)
                if is_time and has_conv:
                    writer.add_tensor(f"{dst_b}.c.ni", _get(sd, f"{src_b}.conv.norm_in.weight"), GGMLType.F32)
                    writer.add_tensor(f"{dst_b}.c.pi.w", _get(sd, f"{src_b}.conv.proj_in.weight"), quant_type)
                    writer.add_tensor(f"{dst_b}.c.pi.b", _get(sd, f"{src_b}.conv.proj_in.bias"), GGMLType.F32)
                    gcw = _get(sd, f"{src_b}.conv.conv.weight")  # [dim, 1, K] -> [dim, 1, 1, K]
                    writer.add_tensor(f"{dst_b}.c.w", gcw.reshape(gcw.shape[0], 1, 1, gcw.shape[2]), GGMLType.F16)
                    writer.add_tensor(f"{dst_b}.c.b", _get(sd, f"{src_b}.conv.conv.bias"), GGMLType.F32)
                    writer.add_tensor(f"{dst_b}.c.no", _get(sd, f"{src_b}.conv.norm_out.weight"), GGMLType.F32)
                    writer.add_tensor(f"{dst_b}.c.po.w", _get(sd, f"{src_b}.conv.proj_out.weight"), quant_type)
                    writer.add_tensor(f"{dst_b}.c.po.b", _get(sd, f"{src_b}.conv.proj_out.bias"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.fn", _get(sd, f"{src_b}.feed_forward.0.weight"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.fi.w", _get(sd, f"{src_b}.feed_forward.1.weight"), quant_type)
                writer.add_tensor(f"{dst_b}.fi.b", _get(sd, f"{src_b}.feed_forward.1.bias"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.fo.w", _get(sd, f"{src_b}.feed_forward.3.weight"), quant_type)
                writer.add_tensor(f"{dst_b}.fo.b", _get(sd, f"{src_b}.feed_forward.3.bias"), GGMLType.F32)
                writer.add_tensor(f"{dst_b}.on", _get(sd, f"{src_b}.norm.weight"), GGMLType.F32)

        # U-Net Downsample / Upsample (v1-Small only)
        for d in range(n_levels):
            dcw = _get(sd, f"downsample.{d}.conv.weight")  # [dim, 1, 5] -> [dim, 1, 1, 5]
            writer.add_tensor(f"{sp}.dn.{d}.cw", dcw.reshape(dcw.shape[0], 1, 1, dcw.shape[2]), GGMLType.F16)
            writer.add_tensor(f"{sp}.dn.{d}.cb", _get(sd, f"downsample.{d}.conv.bias"), GGMLType.F32)
            writer.add_tensor(f"{sp}.dn.{d}.pw", _get(sd, f"downsample.{d}.proj.weight"), quant_type)
            writer.add_tensor(f"{sp}.dn.{d}.pb", _get(sd, f"downsample.{d}.proj.bias"), GGMLType.F32)
            writer.add_tensor(f"{sp}.dn.{d}.n", _get(sd, f"downsample.{d}.norm.weight"), GGMLType.F32)
            writer.add_tensor(f"{sp}.up.{d}.pw", _get(sd, f"upsample.{d}.proj.weight"), quant_type)
            writer.add_tensor(f"{sp}.up.{d}.pb", _get(sd, f"upsample.{d}.proj.bias"), GGMLType.F32)
        del sd

    return writer.write(output_path)


# ============================================================================
# Resumable Downloader with Progress Bar & Manifest Verification
# ============================================================================

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024**2:
        return f"{n / 1024:.1f} KiB"
    if n < 1024**3:
        return f"{n / (1024**2):.1f} MiB"
    return f"{n / (1024**3):.2f} GiB"


def _format_eta(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def download_file(url: str, dest: Path, force: bool = False, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file() and dest.stat().st_size > 0:
        print(f"  [cache]  Reusing {dest.name} ({_format_bytes(dest.stat().st_size)})")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    if force and part.exists():
        part.unlink()

    is_tty = sys.stdout.isatty()
    headers_base = {"User-Agent": "stem-model-downloader/2.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in url:
        headers_base["Authorization"] = f"Bearer {hf_token.strip()}"

    for attempt in range(1, retries + 1):
        existing = part.stat().st_size if part.is_file() else 0
        headers = dict(headers_base)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    # Server ignored Range header; restart cleanly from byte 0
                    existing = 0
                    mode = "wb"
                elif existing > 0 and status == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                clen = resp.headers.get("Content-Length")
                total = (existing + int(clen)) if (clen and clen.isdigit()) else 0
                downloaded = existing
                t0 = time.monotonic()
                t_last = t0
                last_pct_printed = -1

                with part.open(mode) as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if is_tty and (now - t_last >= 0.12 or (total and downloaded >= total)):
                            elapsed = max(1e-3, now - t0)
                            speed = (downloaded - existing) / elapsed
                            if total > 0:
                                frac = min(1.0, downloaded / total)
                                bar_w = 24
                                filled = int(bar_w * frac)
                                bar = "=" * filled + (">" if filled < bar_w else "") + " " * max(0, bar_w - filled - 1)
                                eta = (total - downloaded) / max(speed, 1.0)
                                line = (
                                    f"\r  [{bar}] {frac * 100:5.1f}%  "
                                    f"{_format_bytes(downloaded)} / {_format_bytes(total)}  "
                                    f"{_format_bytes(int(speed))}/s  ETA {_format_eta(eta)}   "
                                )
                            else:
                                line = f"\r  Downloading... {_format_bytes(downloaded)}  {_format_bytes(int(speed))}/s   "
                            sys.stdout.write(line)
                            sys.stdout.flush()
                            t_last = now
                        elif not is_tty and total > 0:
                            pct = int(downloaded * 100 // total)
                            if pct >= last_pct_printed + 20 or downloaded >= total:
                                print(f"  ... {pct:3d}% ({_format_bytes(downloaded)} / {_format_bytes(total)})", flush=True)
                                last_pct_printed = pct

                if is_tty:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                if total > 0 and downloaded < total:
                    raise urllib.error.ContentTooShortError(
                        f"Incomplete download: {downloaded} / {total} bytes", None
                    )
                part.replace(dest)
                return dest
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            if is_tty:
                sys.stdout.write("\n")
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416 and existing > 0:
                part.unlink(missing_ok=True)
            if attempt >= retries:
                raise RuntimeError(f"Failed to download {url} after {retries} attempts: {exc}") from exc
            wait_s = 2**attempt
            print(f"  [retry {attempt}/{retries}] Download interrupted ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to download {url}")


def verify_manifest(output_dir: Path) -> int:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"[check] Missing {manifest_path}. Run `python3 scripts/download_models.py` first.")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        print(f"[check] {manifest_path} lists no model files.")
        return 1

    ok_all = True
    for role, info in files.items():
        rel = info.get("path", "")
        target = output_dir / rel
        if not target.is_file():
            print(f"  [MISSING] {role:18s} {rel}")
            ok_all = False
            continue
        size = target.stat().st_size
        exp_size = info.get("size_bytes")
        sha = _sha256_file(target)
        exp_sha = info.get("sha256")
        if (exp_size is not None and size != exp_size) or (exp_sha and sha != exp_sha):
            print(f"  [CORRUPT] {role:18s} {rel} (sha256 mismatch)")
            ok_all = False
        else:
            print(f"  [OK]      {role:18s} {rel:36s} {_format_bytes(size):>10s}  {sha[:12]}")

    if ok_all:
        print(f"[check] All {len(files)} model file(s) in {output_dir} verified OK.")
        return 0
    print("[check] Verification failed! Re-run with `--force` to repair corrupted or missing models.")
    return 1


def print_model_table(specs: dict[str, ModelSpec], output_dir: Path) -> None:
    print(f"Models directory: {output_dir}\n")
    print(f"  {'KEY':10s} {'STATUS':10s} {'GGUF FILE':36s} {'DL':>8s} {'GGUF':>8s}  DESCRIPTION")
    print("  " + "-" * 106)
    tot_dl = 0
    tot_gg = 0
    for key in ALL_MODEL_KEYS:
        sp = specs[key]
        p = output_dir / sp.gguf_filename
        status = "installed" if p.is_file() else "missing"
        size_str = _format_bytes(p.stat().st_size) if p.is_file() else f"~{sp.approx_gguf_mib} MiB"
        tot_dl += sp.approx_download_mib
        tot_gg += sp.approx_gguf_mib
        print(
            f"  {sp.key:10s} {status:10s} {sp.gguf_filename:36s} "
            f"{f'~{sp.approx_download_mib} MiB':>8s} {size_str:>8s}  {sp.display_name} [{sp.license_str}]"
        )
    print("  " + "-" * 106)
    print(f"  Total (core 4 models): ~{tot_dl} MiB raw download -> ~{tot_gg} MiB offline GGUF (pass --clean-cache to delete raw checkpoints)")
    print("\nMeta Stem Fission SOTA separators (quantized GGUF, MIT — --models fission installs Small + De-Reverb):")
    for key in FISSION_MODEL_KEYS:
        sp = specs[key]
        p = output_dir / sp.gguf_filename
        if p.is_file():
            status = "installed"
        elif key in FISSION_OPTIONAL_KEYS:
            status = "opt/slow"
        else:
            status = "optional"
        size_str = _format_bytes(p.stat().st_size) if p.is_file() else f"~{sp.approx_gguf_mib} MiB"
        extra = " [opt-in: --models fission_large]" if key in FISSION_OPTIONAL_KEYS else ""
        print(
            f"  {sp.key:18s} {status:10s} {sp.gguf_filename:36s} "
            f"{size_str:>10s}  {sp.display_name}{extra}"
        )


def write_manifest_atomic(output_dir: Path, entries: dict[str, dict[str, Any]], profile: str) -> Path:
    manifest = {
        "schema_version": 2,
        "generator": "scripts/download_models.py",
        "profile": profile,
        "files": entries,
    }
    target = output_dir / "manifest.json"
    tmp = output_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and convert all required open-weight models for Stem into offline GGUF files (NumPy only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Target models/ directory (default: %(default)s)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for downloaded raw checkpoints (default: <output>/.cache)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["all", "fission", "fission_all", *ALL_MODEL_KEYS, *FISSION_MODEL_KEYS],
        default=["all"],
        help="Which models to install (default: all core 4; fission = Small + De-Reverb; fission_large = optional slow Large; fission_all = all 3)",
    )
    parser.add_argument(
        "--fission-dtype",
        choices=["q8_0", "q4_0"],
        default="q8_0",
        help="Quantization dtype for Stem Fission GGUFs (q8_0 = studio quality <1.8 GB VRAM; q4_0 = compact)",
    )
    parser.add_argument(
        "--deformer-variant",
        choices=["s", "m"],
        default="s",
        help="DeFormer checkpoint size: s (46M, ~91 MiB) or m (152M, ~290 MiB)",
    )
    parser.add_argument(
        "--fast-beat",
        action="store_true",
        help="Use smaller BeatThis! small0 checkpoint instead of final0",
    )
    parser.add_argument(
        "--roformer-dtype",
        choices=["f16", "q8_0"],
        default="f16",
        help="Weight dtype for Mel-Band RoFormer GGUF (f16 ~436 MiB, q8_0 ~232 MiB)",
    )
    parser.add_argument("--skip-roformer", action="store_true", help="Skip downloading Mel-Band RoFormer (~871 MiB)")
    parser.add_argument("--skip-deformer", action="store_true", help="Skip downloading DeFormer 12-stem (~176 MiB)")
    parser.add_argument("--force", action="store_true", help="Re-download and re-convert even if GGUF already exists")
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Remove raw .ckpt/.pt/.th checkpoint cache after conversion to save disk space",
    )
    parser.add_argument("--check", action="store_true", help="Verify SHA-256 checksums of existing models/manifest.json")
    parser.add_argument("--list", action="store_true", help="List available models, sizes, licenses, and install status")
    parser.add_argument("--dry-run", action="store_true", help="Show planned downloads/conversions without modifying files")
    args = parser.parse_args(argv)

    output_dir = args.output.resolve()
    cache_dir = args.cache_dir.resolve() if args.cache_dir else (output_dir / ".cache")
    specs = build_model_specs(
        deformer_variant=args.deformer_variant,
        fast_beat=args.fast_beat,
        roformer_dtype=args.roformer_dtype,
        fission_dtype=args.fission_dtype,
    )

    if args.list:
        print_model_table(specs, output_dir)
        return 0

    if args.check:
        return verify_manifest(output_dir)

    raw_selected: list[str] = []
    for item in args.models:
        if item == "all":
            raw_selected.extend(ALL_MODEL_KEYS)
        elif item == "fission":
            raw_selected.extend(FISSION_DEFAULT_KEYS)
        elif item == "fission_all":
            raw_selected.extend(FISSION_MODEL_KEYS)
        else:
            raw_selected.append(item)
    selected = list(dict.fromkeys(raw_selected))
    if args.skip_roformer and "roformer" in selected:
        selected.remove("roformer")
    if args.skip_deformer and "deformer" in selected:
        selected.remove("deformer")

    if not selected:
        print("No models selected.")
        return 0

    print(f"Stem Model Downloader -> {output_dir}")
    print(f"Selected models: {', '.join(selected)}\n")

    if args.dry_run:
        for key in selected:
            sp = specs[key]
            gguf_path = output_dir / sp.gguf_filename
            action = "re-download & convert" if args.force else ("skip (already present)" if gguf_path.is_file() else "download & convert")
            print(f"  - {sp.display_name}: {action}")
            print(f"      URL:  {sp.url}")
            print(f"      GGUF: {gguf_path}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    _require_numpy()

    # Preserve existing valid manifest entries if installing only a subset
    manifest_entries: dict[str, dict[str, Any]] = {}
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for role, info in old.get("files", {}).items():
                rel = info.get("path", "")
                if rel and (output_dir / rel).is_file():
                    manifest_entries[role] = info
        except Exception:
            pass

    rf_gtype = GGMLType.Q8_0 if args.roformer_dtype == "q8_0" else GGMLType.F16
    fission_gtype = GGMLType.Q4_0 if args.fission_dtype == "q4_0" else GGMLType.Q8_0
    converters = {
        "beat_this": lambda ckpt, out: convert_beat_this(ckpt, out, GGMLType.F16),
        "htdemucs": lambda ckpt, out: convert_htdemucs(ckpt, out, GGMLType.F16),
        "deformer": lambda ckpt, out: convert_deformer(ckpt, out, GGMLType.F16),
        "roformer": lambda ckpt, out: convert_roformer(ckpt, out, rf_gtype),
    }

    for idx, key in enumerate(selected, start=1):
        sp = specs[key]
        gguf_path = output_dir / sp.gguf_filename
        print(f"[{idx}/{len(selected)}] {sp.display_name}")

        if not args.force and gguf_path.is_file() and gguf_path.stat().st_size > 0:
            print(f"  [ok]     Already installed: {gguf_path.name} ({_format_bytes(gguf_path.stat().st_size)})")
        elif key in FISSION_MODEL_KEYS:
            fmeta = STEM_FISSION_SPECS[key]
            enc_file = str(fmeta["encoder_file"])
            enc_ckpt = cache_dir / "stem_fission" / enc_file
            print(f"  [fetch]  {STEM_FISSION_BASE}/{enc_file}")
            download_file(f"{STEM_FISSION_BASE}/{enc_file}", enc_ckpt, force=args.force)
            sep_ckpts: list[tuple[str, Path]] = []
            for stems_csv, sep_file in fmeta["separator_files"]:
                sep_ckpt = cache_dir / "stem_fission" / sep_file
                print(f"  [fetch]  {STEM_FISSION_BASE}/{sep_file}")
                download_file(f"{STEM_FISSION_BASE}/{sep_file}", sep_ckpt, force=args.force)
                sep_ckpts.append((stems_csv, sep_ckpt))
            t_conv = time.monotonic()
            print(f"  [gguf]   Converting Stem Fission ({fmeta['variant']}) -> {gguf_path.name} ({args.fission_dtype.upper()}) ...")
            convert_stem_fission(key, enc_ckpt, sep_ckpts, gguf_path, fission_gtype)
            dt = time.monotonic() - t_conv
            print(f"  [done]   Wrote {gguf_path.name} ({_format_bytes(gguf_path.stat().st_size)}) in {dt:.1f}s")
        else:
            ckpt_path = cache_dir / sp.cache_relpath
            print(f"  [fetch]  {sp.url}")
            download_file(sp.url, ckpt_path, force=args.force)
            t_conv = time.monotonic()
            print(f"  [gguf]   Converting {ckpt_path.name} -> {gguf_path.name} ...")
            converters[key](ckpt_path, gguf_path)
            dt = time.monotonic() - t_conv
            print(f"  [done]   Wrote {gguf_path.name} ({_format_bytes(gguf_path.stat().st_size)}) in {dt:.1f}s")

        if key in ALL_MODEL_KEYS or key in FISSION_MODEL_KEYS:
            manifest_entries[sp.manifest_role] = {
                "path": gguf_path.relative_to(output_dir).as_posix(),
                "size_bytes": gguf_path.stat().st_size,
                "sha256": _sha256_file(gguf_path),
                "license": sp.license_str,
            }

    # Build descriptive profile matching installed core models (preserve core manifest when only optional models installed)
    if manifest_entries:
        parts = ["stem"]
        if "fast_separator" in manifest_entries:
            parts.append("htdemucs6")
        if "separator" in manifest_entries:
            parts.append(f"deformer-{args.deformer_variant}")
        if "beat_tracker" in manifest_entries:
            parts.append(f"beat-{'small0' if args.fast_beat else 'final0'}")
        if "karaoke_separator" in manifest_entries:
            parts.append(f"roformer-{args.roformer_dtype}")

        written = write_manifest_atomic(output_dir, manifest_entries, profile="_".join(parts))
        print(f"\nAll done! Manifest written to {written}")
    else:
        print(f"\nAll done! Files saved in {output_dir}")

    if args.clean_cache and cache_dir.is_dir():
        print(f"\n[cleanup] Removing raw checkpoint cache {cache_dir} ...")
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"Launch Stem with: ./build/stem --models-dir {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted by user.\n")
        raise SystemExit(130)
