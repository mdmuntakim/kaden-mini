"""Pure-Python + NumPy GGUF v3 binary writer and reader.

Produces spec-compliant GGUF v3 files (magic='GGUF', version=3, 32-byte aligned
little-endian F32 tensors + typed metadata KV pairs) with zero external deps.
"""
from __future__ import annotations

from pathlib import Path
import struct
from typing import Any
import numpy as np


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# Tensor data types
GGML_TYPE_F32 = 0


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_value(val: Any) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return GGUF_TYPE_BOOL, struct.pack("<?", val)
    if isinstance(val, int):
        if val < 0:
            return GGUF_TYPE_INT32, struct.pack("<i", val)
        return GGUF_TYPE_UINT32, struct.pack("<I", val)
    if isinstance(val, float):
        return GGUF_TYPE_FLOAT32, struct.pack("<f", val)
    if isinstance(val, str):
        return GGUF_TYPE_STRING, _pack_string(val)
    if isinstance(val, list):
        if not val:
            return GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_STRING, 0)
        elem_type, _ = _pack_value(val[0])
        out = bytearray(struct.pack("<IQ", elem_type, len(val)))
        for item in val:
            t, raw = _pack_value(item)
            if t != elem_type:
                raise TypeError("GGUF array elements must have the same type")
            out.extend(raw)
        return GGUF_TYPE_ARRAY, bytes(out)
    raise TypeError(f"Unsupported GGUF metadata value type: {type(val)}")


def write_gguf(
    path: str | Path,
    metadata: dict[str, Any],
    tensors: dict[str, np.ndarray],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write metadata KV pairs and float32 tensors to a GGUF v3 binary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert tensors to contiguous little-endian float32
    prepared: list[tuple[str, np.ndarray]] = []
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        prepared.append((name, a))

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<I", GGUF_VERSION))
    buf.extend(struct.pack("<Q", len(prepared)))
    buf.extend(struct.pack("<Q", len(metadata)))

    for k, v in metadata.items():
        buf.extend(_pack_string(k))
        vtype, vbytes = _pack_value(v)
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)

    # Tensor info table
    offset = 0
    for name, arr in prepared:
        buf.extend(_pack_string(name))
        buf.extend(struct.pack("<I", arr.ndim))
        # GGML stores dimensions in reverse (innermost first)
        for dim in reversed(arr.shape):
            buf.extend(struct.pack("<Q", int(dim)))
        buf.extend(struct.pack("<I", GGML_TYPE_F32))
        buf.extend(struct.pack("<Q", offset))
        nbytes = arr.nbytes
        pad = (alignment - (nbytes % alignment)) % alignment
        offset += nbytes + pad

    # Align start of tensor data block
    header_pad = (alignment - (len(buf) % alignment)) % alignment
    buf.extend(b"\x00" * header_pad)

    for _, arr in prepared:
        raw = arr.tobytes()
        buf.extend(raw)
        pad = (alignment - (len(raw) % alignment)) % alignment
        if pad:
            buf.extend(b"\x00" * pad)

    path.write_bytes(bytes(buf))
    return path


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8")


def _read_value(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_read_value(f, elem_type) for _ in range(count)]
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def read_gguf(path: str | Path, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read metadata KV pairs and float32 tensors from a GGUF v3 binary file."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version: {version}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            k = _read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            metadata[k] = _read_value(f, vtype)

        infos = []
        for _ in range(tensor_count):
            name = _read_string(f)
            (ndim,) = struct.unpack("<I", f.read(4))
            dims_ggml = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndim)]
            shape = tuple(reversed(dims_ggml))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            if ttype != GGML_TYPE_F32:
                raise ValueError(f"Unsupported tensor dtype {ttype} for {name}")
            infos.append((name, shape, offset))

        pos = f.tell()
        header_pad = (alignment - (pos % alignment)) % alignment
        data_start = pos + header_pad

        tensors: dict[str, np.ndarray] = {}
        for name, shape, offset in infos:
            f.seek(data_start + offset)
            n_elems = int(np.prod(shape))
            raw = f.read(n_elems * 4)
            tensors[name] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

    return metadata, tensors
