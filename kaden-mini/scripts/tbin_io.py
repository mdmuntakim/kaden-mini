"""Pure-Python / NumPy TBIN v1.1 loader, lossless & block-quantized GGUF -> TBIN converter."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from scripts.export_gguf import read_gguf
from tbin.quant import (
    BLOCK_SIZE,
    dequantize_f16,
    dequantize_q4_0,
    dequantize_q8_0,
    quantize_f16,
    quantize_q4_0,
    quantize_q8_0,
)
from tbin.reader import TBinReader
from tbin.spec import Codec, DType
from tbin.writer import TBinWriter


def read_tbin(path: str | Path, verify_checksums: bool = False) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Read any TBIN v1.0 / v1.1 container (RAW, ZLIB, LZMA, F16, Q8_0, Q4_0) into float32 NumPy arrays."""
    with TBinReader(path, verify_header=True) as reader:
        if verify_checksums:
            v = reader.verify(check_data=True)
            if not v.get("ok", False):
                raise ValueError(f"TBIN verification failed for {path}: {v.get('errors')}")
        meta = dict(reader.metadata)
        is_gguf_src = str(meta.get("tbin.source_format", "")).startswith("gguf")
        tensors: Dict[str, np.ndarray] = {}
        for name in reader.tensor_names():
            entry = reader.get_entry(name)
            assert entry is not None
            shape = reader.get_shape(name, entry)
            raw = reader.read_tensor_bytes(name, verify_checksum=False)
            dt = entry.dtype
            if dt == DType.F16:
                arr = dequantize_f16(raw, shape)
            elif dt == DType.Q8_0:
                arr = dequantize_q8_0(raw, shape, block_size=BLOCK_SIZE)
            elif dt == DType.Q4_0:
                arr = dequantize_q4_0(raw, shape, block_size=BLOCK_SIZE)
            else:
                arr = reader.read_numpy(name, verify_checksum=False, zero_copy=False)
                if is_gguf_src and meta.get("tbin.source_order") != "c_order" and arr.ndim >= 2:
                    arr = arr.ravel().reshape(arr.shape[::-1])
                tensors[name] = arr
                continue
            if is_gguf_src and arr.ndim >= 2:
                # For TBIN v1.1 packed tensors, GGUF shapes are already normalized to C-order unless flagged
                if meta.get("tbin.source_order") != "c_order":
                    arr = arr.ravel().reshape(arr.shape[::-1])
            tensors[name] = arr
    return meta, tensors


def convert_gguf_to_tbin_v11(
    gguf_path: str | Path,
    tbin_path: str | Path,
    *,
    quant: str = "none",
    codec: Codec = Codec.RAW,
    alignment: int = 64,
    extra_metadata: dict | None = None,
) -> dict:
    """Convert GGUF -> TBIN v1.1 with optional lossless codec (ZLIB/LZMA) and/or F16/Q8_0/Q4_0 quantization.
    Tiny 1D norm/bias tensors always remain F32 to preserve full numerical stability.
    """
    t0 = time.perf_counter()
    meta_src, tensors = read_gguf(gguf_path)
    meta = dict(meta_src)
    meta["tbin.source_format"] = "gguf_v3"
    meta["tbin.source_file"] = Path(gguf_path).name
    meta["tbin.source_order"] = "c_order"
    meta["tbin.quant_mode"] = quant
    meta["tbin.codec"] = codec.name
    if extra_metadata:
        meta.update(extra_metadata)

    with TBinWriter(
        tbin_path,
        alignment=alignment,
        metadata=meta,
        compute_checksums=True,
        default_codec=codec,
    ) as writer:
        for name, arr in tensors.items():
            f32 = np.asarray(arr, dtype=np.float32)
            # Keep 1D norm/bias tensors in F32 (tiny footprint, highest sensitivity)
            if quant != "none" and f32.ndim >= 2 and f32.size >= 256:
                if quant == "f16":
                    writer.add_bytes(name, quantize_f16(f32), f32.shape, DType.F16, codec=codec)
                elif quant == "q8_0":
                    writer.add_bytes(name, quantize_q8_0(f32), f32.shape, DType.Q8_0, codec=codec, quant_meta=BLOCK_SIZE)
                elif quant == "q4_0":
                    writer.add_bytes(name, quantize_q4_0(f32), f32.shape, DType.Q4_0, codec=codec, quant_meta=BLOCK_SIZE)
                else:
                    raise ValueError(f"Unknown quant mode: {quant}")
            else:
                writer.add_bytes(name, f32.tobytes(), f32.shape, DType.F32, codec=codec)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tbin_p = Path(tbin_path)
    with TBinReader(tbin_p, verify_header=True) as r:
        v = r.verify(check_data=True)
        ok = bool(v.get("ok", False))
        errs = v.get("errors", [])
    return {
        "path": str(tbin_p),
        "bytes": tbin_p.stat().st_size,
        "quant": quant,
        "codec": codec.name,
        "crc32c_verified": ok,
        "errors": errs,
        "convert_ms": round(elapsed_ms, 1),
        "sha256": hashlib.sha256(tbin_p.read_bytes()).hexdigest()[:16],
    }


if __name__ == "__main__":
    src = Path("models/hwad-10m.gguf")
    g_bytes = src.stat().st_size
    modes = [
        ("models/hwad-10m-zlib.tbin", "none", Codec.ZLIB_BLOCK),
        ("models/hwad-10m-f16.tbin", "f16", Codec.ZLIB_BLOCK),
        ("models/hwad-10m-q8.tbin", "q8_0", Codec.ZLIB_BLOCK),
        ("models/hwad-10m-q4.tbin", "q4_0", Codec.ZLIB_BLOCK),
    ]
    rows = []
    for out_fp, q, c in modes:
        info = convert_gguf_to_tbin_v11(src, out_fp, quant=q, codec=c, alignment=64)
        info["vs_gguf_ratio"] = round(g_bytes / info["bytes"], 2)
        info["size_reduction_pct"] = round((1.0 - info["bytes"] / g_bytes) * 100.0, 2)
        rows.append(info)
        print(f"{out_fp}: {info['bytes']:,} B ({info['vs_gguf_ratio']:.2f}x smaller, -{info['size_reduction_pct']:.1f}%) | CRC={info['crc32c_verified']} | {info['convert_ms']:.0f}ms")
    Path("models/tbin_v11_compression_report.json").write_text(json.dumps({"gguf_bytes": g_bytes, "variants": rows}, indent=2), encoding="utf-8")
