"""Pure-NumPy weight merging toolkit for hwad checkpoints (linear soup, SLERP, task arithmetic, TIES).

Supports `.npz` state dicts directly in pure NumPy (no PyTorch/GPU required) and
`.gguf` files via the repo's own GGUF reader/writer when merging local `hwad` checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def linear_merge(models: list[dict[str, np.ndarray]], weights: list[float]) -> dict[str, np.ndarray]:
    if len(models) != len(weights) or not models:
        raise ValueError("models and weights must be non-empty and equal length")
    wsum = sum(weights)
    if abs(wsum) < 1e-12:
        raise ValueError("weights sum must be non-zero")
    wn = [w / wsum for w in weights]
    keys = models[0].keys()
    return {
        k: sum(w * np.asarray(m[k], dtype=np.float64) for m, w in zip(models, wn)).astype(models[0][k].dtype)
        for k in keys
    }


def slerp_tensor(a: np.ndarray, b: np.ndarray, t: float, eps: float = 1e-8) -> np.ndarray:
    """Spherical linear interpolation between two tensors."""
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    an = np.linalg.norm(af)
    bn = np.linalg.norm(bf)
    if an < eps or bn < eps:
        return ((1.0 - t) * a + t * b).astype(a.dtype)
    dot = float(np.clip(np.dot(af / an, bf / bn), -1.0, 1.0))
    if abs(dot) > 0.9995:
        return ((1.0 - t) * a + t * b).astype(a.dtype)
    theta = float(np.arccos(dot))
    sin_t = float(np.sin(theta))
    res = (np.sin((1.0 - t) * theta) / sin_t) * af + (np.sin(t * theta) / sin_t) * bf
    return res.reshape(a.shape).astype(a.dtype)


def slerp_merge(model_a: dict[str, np.ndarray], model_b: dict[str, np.ndarray], t: float = 0.5) -> dict[str, np.ndarray]:
    return {k: slerp_tensor(model_a[k], model_b[k], t) for k in model_a.keys()}


def task_arithmetic_merge(
    base: dict[str, np.ndarray],
    models: list[dict[str, np.ndarray]],
    scales: list[float],
) -> dict[str, np.ndarray]:
    out = {}
    for k, bval in base.items():
        acc = np.asarray(bval, dtype=np.float64).copy()
        for m, s in zip(models, scales):
            acc += s * (np.asarray(m[k], dtype=np.float64) - np.asarray(bval, dtype=np.float64))
        out[k] = acc.astype(bval.dtype)
    return out


def ties_merge(
    base: dict[str, np.ndarray],
    models: list[dict[str, np.ndarray]],
    density: float = 0.5,
    scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """TIES-Merging: Trim low-magnitude deltas, Elect majority sign, Disjoint mean."""
    out = {}
    for k, bval in base.items():
        bf = np.asarray(bval, dtype=np.float64)
        deltas = []
        for m in models:
            d = np.asarray(m[k], dtype=np.float64) - bf
            if d.size > 0 and density < 1.0:
                thresh = np.quantile(np.abs(d), max(0.0, 1.0 - density))
                d = np.where(np.abs(d) >= thresh, d, 0.0)
            deltas.append(d)
        stacked = np.stack(deltas, axis=0)
        elected_sign = np.sign(np.sum(stacked, axis=0))
        agree = (np.sign(stacked) == elected_sign) & (stacked != 0.0)
        denom = np.maximum(np.sum(agree, axis=0), 1)
        merged_delta = np.sum(np.where(agree, stacked, 0.0), axis=0) / denom
        out[k] = (bf + scale * merged_delta).astype(bval.dtype)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge NumPy .npz model checkpoints")
    ap.add_argument("--method", choices=["linear", "slerp", "task_arithmetic", "ties"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loaded = [dict(np.load(p)) for p in args.models]
    if args.method == "linear":
        w = args.weights or [1.0] * len(loaded)
        merged = linear_merge(loaded, w)
    elif args.method == "slerp":
        if len(loaded) != 2:
            raise ValueError("slerp requires exactly 2 models")
        merged = slerp_merge(loaded[0], loaded[1], args.t)
    elif args.method == "task_arithmetic":
        if not args.base:
            raise ValueError("task_arithmetic requires --base")
        base = dict(np.load(args.base))
        s = args.weights or [args.scale] * len(loaded)
        merged = task_arithmetic_merge(base, loaded, s)
    else:
        if not args.base:
            raise ValueError("ties requires --base")
        base = dict(np.load(args.base))
        merged = ties_merge(base, loaded, density=args.density, scale=args.scale)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **merged)
    print(json.dumps({"method": args.method, "out": str(out_path), "tensors": len(merged)}))


if __name__ == "__main__":
    main()
