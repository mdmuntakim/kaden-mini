#!/usr/bin/env python3
"""Export a trained PyTorch HwadLM checkpoint (.pt) directly to CRC32C-verified Q4_0 .tbin v1.1."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from tbin.quant import BLOCK_SIZE, quantize_f16, quantize_q4_0, quantize_q8_0
from tbin.reader import TBinReader
from tbin.spec import Codec, DType
from tbin.writer import TBinWriter


def export_state_dict_to_tbin(
    state_dict: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    out_path: str | Path,
    *,
    quant: str = "q4_0",
    codec: Codec = Codec.RAW,
    alignment: int = 64,
    tokenizer_path: str | Path | None = None,
    extra_metadata: Dict[str, Any] | None = None,
) -> dict:
    t0 = time.perf_counter()
    total_params = sum(int(np.asarray(v).size) for v in state_dict.values())
    meta: Dict[str, Any] = {
        "tbin.format_version": "1.1",
        "tbin.model_name": "Kaden Mini 10M",
        "tbin.architecture": "hwad_llama_qknorm_gqa_swiglu",
        "tbin.quant_mode": quant,
        "tbin.codec": codec.name,
        "tbin.param_count": total_params,
        "tbin.source_format": "pytorch_pt_direct",
        "tbin.source_order": "c_order",
        "model.config": dict(cfg),
    }
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        meta["tbin.has_embedded_tokenizer"] = True
        meta["tbin.tokenizer_tensor"] = "__tokenizer__.json"
    if extra_metadata:
        meta.update(extra_metadata)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with TBinWriter(out_p, alignment=alignment, metadata=meta, compute_checksums=True, default_codec=codec) as writer:
        for name, raw_arr in sorted(state_dict.items()):
            f32 = np.ascontiguousarray(raw_arr, dtype=np.float32)
            if quant != "none" and f32.ndim >= 2 and f32.size >= 256:
                if quant == "q4_0":
                    writer.add_bytes(name, quantize_q4_0(f32, block_size=BLOCK_SIZE), f32.shape, DType.Q4_0, codec=codec, quant_meta=BLOCK_SIZE)
                elif quant == "q8_0":
                    writer.add_bytes(name, quantize_q8_0(f32, block_size=BLOCK_SIZE), f32.shape, DType.Q8_0, codec=codec, quant_meta=BLOCK_SIZE)
                elif quant == "f16":
                    writer.add_bytes(name, quantize_f16(f32), f32.shape, DType.F16, codec=codec)
                else:
                    raise ValueError(f"Unsupported quant mode: {quant}")
            else:
                writer.add_bytes(name, f32.tobytes(), f32.shape, DType.F32, codec=codec)
        if tokenizer_path is not None and Path(tokenizer_path).exists():
            tok_bytes = Path(tokenizer_path).read_bytes()
            writer.add_bytes("__tokenizer__.json", tok_bytes, (len(tok_bytes),), DType.RAW_BYTES, codec=codec)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    with TBinReader(out_p, verify_header=True) as reader:
        ver = reader.verify(check_data=True)
        if not ver.get("ok", False):
            raise RuntimeError(f"TBIN verification failed: {ver.get('errors')}")

    size_bytes = out_p.stat().st_size
    return {
        "path": str(out_p),
        "bytes": size_bytes,
        "mb": round(size_bytes / (1024 * 1024), 3),
        "params": total_params,
        "quant": quant,
        "codec": codec.name,
        "vs_f32_ratio": round((total_params * 4) / max(1, size_bytes), 2),
        "crc32c_verified": True,
        "export_ms": round(elapsed_ms, 1),
        "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest()[:16],
    }


def export_checkpoint_file(ckpt_path: str | Path, out_path: str | Path, *, quant: str = "q4_0", codec_name: str = "RAW", alignment: int = 64, tokenizer_path: str | Path | None = None, metrics_path: str | Path | None = None) -> dict:
    import torch
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    sd = {k: v.detach().float().cpu().numpy() for k, v in ck["model"].items()}
    extra: Dict[str, Any] = {"training.step": int(ck.get("step", 0))}
    if metrics_path and Path(metrics_path).exists():
        lines = [ln.strip() for ln in Path(metrics_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            try:
                extra["training.last_metrics"] = json.loads(lines[-1])
            except json.JSONDecodeError:
                pass
    return export_state_dict_to_tbin(sd, cfg, out_path, quant=quant, codec=Codec[codec_name.upper()], alignment=alignment, tokenizer_path=tokenizer_path, extra_metadata=extra)


def main():
    ap = argparse.ArgumentParser(description="Export PyTorch HwadLM checkpoint directly to Q4_0 .tbin v1.1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q4_0", choices=["q4_0", "q8_0", "f16", "none"])
    ap.add_argument("--codec", default="RAW", choices=["RAW", "ZLIB_BLOCK"])
    ap.add_argument("--alignment", type=int, default=64)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--metrics", default=None)
    args = ap.parse_args()
    print(json.dumps(export_checkpoint_file(args.ckpt, args.out, quant=args.quant, codec_name=args.codec, alignment=args.alignment, tokenizer_path=args.tokenizer, metrics_path=args.metrics), indent=2))


if __name__ == "__main__":
    main()
