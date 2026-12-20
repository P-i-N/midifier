"""Self-contained GGUF v3 binary writer and reader (F32, F16, and Q8_0).

Byte-exact match for ggml's GGUF v3 specification:
  - Magic: b"GGUF"
  - Version: uint32 (3)
  - Tensor count: uint64
  - Metadata KV count: uint64
  - Metadata KVs
  - Tensor infos (with reversed NumPy shape -> ggml ne[0..N-1])
  - 32-byte aligned tensor data payload
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
QK8_0 = 32  # ggml block_q8_0 block size


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q8_0 = 8


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _unpack_string(buf: memoryview, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    s = bytes(buf[pos : pos + length]).decode("utf-8")
    return s, pos + length


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize a contiguous float32 array (last dim divisible by 32) into ggml block_q8_0.

    struct block_q8_0 {
        ggml_fp16_t d;       // 2 bytes
        int8_t  qs[QK8_0];   // 32 bytes
    }; // 34 bytes per 32 elements
    """
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by {QK8_0}, got {flat.size}")
    blocks = flat.reshape(-1, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[:, np.newaxis]
    qs = np.clip(np.round(blocks * inv_d), -128, 127).astype(np.int8)

    # Interleave 2-byte fp16 scale + 32-byte int8 quants -> 34 bytes/block
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ggml block_q8_0 bytes back to float32 NumPy array."""
    n_elems = int(np.prod(shape))
    n_blocks = n_elems // QK8_0
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)  # [n_blocks, 32]
    return (d * qs).reshape(shape)


@dataclass
class _PendingTensor:
    name: str
    shape_np: tuple[int, ...]
    ggml_type: GGMLType
    payload: bytes


class GGUFWriter:
    """Minimal, deterministic GGUF v3 file writer."""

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

    def add_int32(self, key: str, value: int) -> None:
        self.kv.append((key, GGUFValueType.INT32, int(value)))

    def add_float32(self, key: str, value: float) -> None:
        self.kv.append((key, GGUFValueType.FLOAT32, float(value)))

    def add_bool(self, key: str, value: bool) -> None:
        self.kv.append((key, GGUFValueType.BOOL, bool(value)))

    def add_string_list(self, key: str, values: list[str]) -> None:
        self.kv.append((key, GGUFValueType.ARRAY, (GGUFValueType.STRING, list(values))))

    def add_int32_list(self, key: str, values: list[int]) -> None:
        self.kv.append((key, GGUFValueType.ARRAY, (GGUFValueType.INT32, [int(v) for v in values])))

    def add_float32_list(self, key: str, values: list[float]) -> None:
        self.kv.append((key, GGUFValueType.ARRAY, (GGUFValueType.FLOAT32, [float(v) for v in values])))

    def add_tensor(
        self,
        name: str,
        array: np.ndarray,
        ggml_type: GGMLType = GGMLType.F32,
    ) -> None:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"GGUF tensor name exceeds GGML_MAX_NAME (64 bytes): '{name}'")
        arr = np.ascontiguousarray(array)
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"ggml supports 1D..4D tensors, got shape {arr.shape} for '{name}'")

        # Automatically fall back to F16 if Q8_0 block alignment isn't met on small bias/norm tensors
        effective_type = ggml_type
        if effective_type == GGMLType.Q8_0 and (arr.ndim < 2 or arr.shape[-1] % QK8_0 != 0):
            effective_type = GGMLType.F32 if arr.ndim == 1 else GGMLType.F16

        if effective_type == GGMLType.F32:
            payload = arr.astype(np.float32, copy=False).tobytes()
        elif effective_type == GGMLType.F16:
            payload = arr.astype(np.float16, copy=False).tobytes()
        elif effective_type == GGMLType.Q8_0:
            payload = quantize_q8_0(arr)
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
        raise ValueError(f"Unsupported scalar GGUFValueType: {vtype}")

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

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        for k, vt, val in self.kv:
            header += self._encode_kv(k, vt, val)

        # Compute aligned data offsets per tensor
        data_offset = 0
        tensor_offsets: list[int] = []
        for t in self.tensors:
            data_offset = _align_offset(data_offset, self.alignment)
            tensor_offsets.append(data_offset)
            data_offset += len(t.payload)

        for t, rel_offset in zip(self.tensors, tensor_offsets, strict=True):
            header += _pack_string(t.name)
            n_dims = len(t.shape_np)
            header += struct.pack("<I", n_dims)
            # NumPy row-major (d0, d1, ..., dn-1) -> ggml ne[0]=dn-1, ne[1]=dn-2, ...
            for dim in reversed(t.shape_np):
                header += struct.pack("<Q", int(dim))
            header += struct.pack("<IQ", int(t.ggml_type), rel_offset)

        pad_header = _align_offset(len(header), self.alignment) - len(header)
        header += b"\x00" * pad_header

        with target.open("wb") as f:
            f.write(header)
            pos = 0
            for t, rel_offset in zip(self.tensors, tensor_offsets, strict=True):
                if rel_offset > pos:
                    f.write(b"\x00" * (rel_offset - pos))
                    pos = rel_offset
                f.write(t.payload)
                pos += len(t.payload)

        return target


@dataclass
class GGUFTensorRecord:
    name: str
    shape_np: tuple[int, ...]
    ggml_type: GGMLType
    offset: int


class GGUFReader:
    """GGUF v3 reader for round-trip verification and inspection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._raw = self.path.read_bytes()
        buf = memoryview(self._raw)

        if bytes(buf[:4]) != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {self.path}")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version} (expected {GGUF_VERSION})")

        pos = 24
        self.metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = _unpack_string(buf, pos)
            (vtype_raw,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            val, pos = self._decode_value(buf, pos, GGUFValueType(vtype_raw))
            self.metadata[key] = val

        self.alignment = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        self.tensors: dict[str, GGUFTensorRecord] = {}
        for _ in range(n_tensors):
            name, pos = _unpack_string(buf, pos)
            (n_dims,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            ne = struct.unpack_from(f"<{n_dims}Q", buf, pos)
            pos += 8 * n_dims
            gtype_raw, rel_offset = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            shape_np = tuple(int(d) for d in reversed(ne))
            self.tensors[name] = GGUFTensorRecord(
                name=name,
                shape_np=shape_np,
                ggml_type=GGMLType(gtype_raw),
                offset=int(rel_offset),
            )

        self.data_start = _align_offset(pos, self.alignment)

    @classmethod
    def _decode_value(cls, buf: memoryview, pos: int, vtype: GGUFValueType) -> tuple[Any, int]:
        if vtype == GGUFValueType.UINT32:
            return struct.unpack_from("<I", buf, pos)[0], pos + 4
        if vtype == GGUFValueType.INT32:
            return struct.unpack_from("<i", buf, pos)[0], pos + 4
        if vtype == GGUFValueType.FLOAT32:
            return struct.unpack_from("<f", buf, pos)[0], pos + 4
        if vtype == GGUFValueType.BOOL:
            return struct.unpack_from("<?", buf, pos)[0], pos + 1
        if vtype == GGUFValueType.STRING:
            return _unpack_string(buf, pos)
        if vtype == GGUFValueType.UINT64:
            return struct.unpack_from("<Q", buf, pos)[0], pos + 8
        if vtype == GGUFValueType.INT64:
            return struct.unpack_from("<q", buf, pos)[0], pos + 8
        if vtype == GGUFValueType.FLOAT64:
            return struct.unpack_from("<d", buf, pos)[0], pos + 8
        if vtype == GGUFValueType.ARRAY:
            elem_raw, count = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            elem_type = GGUFValueType(elem_raw)
            items = []
            for _ in range(count):
                v, pos = cls._decode_value(buf, pos, elem_type)
                items.append(v)
            return items, pos
        raise ValueError(f"Unsupported GGUFValueType during read: {vtype}")

    def load_tensor(self, name: str) -> np.ndarray:
        rec = self.tensors[name]
        start = self.data_start + rec.offset
        n_elems = int(np.prod(rec.shape_np))
        if rec.ggml_type == GGMLType.F32:
            arr = np.frombuffer(self._raw, dtype=np.float32, count=n_elems, offset=start)
            return arr.reshape(rec.shape_np).copy()
        if rec.ggml_type == GGMLType.F16:
            arr = np.frombuffer(self._raw, dtype=np.float16, count=n_elems, offset=start)
            return arr.astype(np.float32).reshape(rec.shape_np)
        if rec.ggml_type == GGMLType.Q8_0:
            n_bytes = (n_elems // QK8_0) * 34
            return dequantize_q8_0(self._raw[start : start + n_bytes], rec.shape_np)
        raise ValueError(f"Unsupported GGMLType: {rec.ggml_type}")
