"""Compute-optimal scaling law estimator for the hwad1 family (100K -> 1T MoE).

Computes exact parameter counts, Chinchilla-optimal tokens (20 * N_active),
training FLOPs (6 * N_active * D), minimum bf16 memory footprint, and realistic
H100-80GB GPU-hours (assuming 40% MFU = ~395 TFLOP/s effective bf16 throughput).

Usage:
    python3 -m scripts.scaling_estimator
    python3 -m scripts.scaling_estimator --out models/hwad1_scaling_table.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml


H100_BF16_EFFECTIVE_FLOPS = 3.95e14  # ~40% MFU of 989 TFLOP/s dense bf16 peak


def estimate_transformer_params(cfg: dict) -> tuple[int, int]:
    """Return (total_params, active_params_per_token) for dense or sparse MoE Llama-style decoders."""
    V = int(cfg["vocab_size"])
    L = int(cfg["num_layers"])
    H = int(cfg["hidden_size"])
    nH = int(cfg["num_heads"])
    nKV = int(cfg.get("num_kv_heads", nH))
    I = int(cfg["intermediate_size"])
    tied = bool(cfg.get("tie_word_embeddings", True))
    head_dim = H // nH

    # Embeddings
    emb = V * H
    lm_head = 0 if tied else V * H

    # Per-layer Attention (GQA + QK-Norm)
    attn_per_layer = (
        H * (nH * head_dim)      # Wq
        + H * (nKV * head_dim)   # Wk
        + H * (nKV * head_dim)   # Wv
        + (nH * head_dim) * H    # Wo
        + H                      # attn RMSNorm
        + 2 * head_dim           # QK-Norm
    )

    # Per-layer FFN (dense SwiGLU or sparse MoE SwiGLU)
    moe = cfg.get("moe") or {}
    n_experts = int(moe.get("num_experts", 1))
    top_k = int(moe.get("top_k", 1))
    ffn_one_expert = 3 * H * I  # gate, up, down
    router = H * n_experts if n_experts > 1 else 0
    ffn_total = n_experts * ffn_one_expert + router + H  # + FFN RMSNorm
    ffn_active = top_k * ffn_one_expert + router + H

    final_norm = H
    total = emb + lm_head + L * (attn_per_layer + ffn_total) + final_norm
    active = emb + lm_head + L * (attn_per_layer + ffn_active) + final_norm
    return total, active


def build_tier_estimate(cfg: dict) -> dict:
    total, active = estimate_transformer_params(cfg)
    tokens_min = int(cfg.get("target_tokens") or (20 * active))
    flops = 6.0 * active * tokens_min
    gpu_hours_h100 = flops / (H100_BF16_EFFECTIVE_FLOPS * 3600.0)
    # Rough bf16 training memory (weights + grads + fp32 Adam states ~ 16 bytes/param)
    train_mem_gb = (total * 16.0) / 1e9
    return {
        "tier": cfg["name"],
        "is_moe": bool((cfg.get("moe") or {}).get("num_experts", 1) > 1),
        "total_params": total,
        "active_params": active,
        "vocab_size": int(cfg["vocab_size"]),
        "max_seq_len": int(cfg["max_seq_len"]),
        "arch": (
            f"{cfg['num_layers']}L/H={cfg['hidden_size']}/nH={cfg['num_heads']}"
            f"/nKV={cfg.get('num_kv_heads', cfg['num_heads'])}/I={cfg['intermediate_size']}"
        ),
        "chinchilla_min_tokens": 20 * active,
        "target_tokens": tokens_min,
        "estimated_flops": float(f"{flops:.3e}"),
        "bf16_train_mem_gb": round(train_mem_gb, 2),
        "h100_80gb_gpu_hours_est": round(gpu_hours_h100, 3),
        "status": cfg.get("status", "config_ready"),
    }


def main():
    ap = argparse.ArgumentParser(description="hwad1 100K -> 1T MoE scaling estimator")
    ap.add_argument("--tiers-dir", default="configs/tiers")
    ap.add_argument("--out", default="models/hwad1_scaling_table.json")
    args = ap.parse_args()

    tdir = Path(args.tiers_dir)
    tier_files = sorted(tdir.glob("*.yaml"))
    rows = []
    for tf in tier_files:
        cfg = yaml.safe_load(tf.read_text(encoding="utf-8"))
        rows.append(build_tier_estimate(cfg))
    rows.sort(key=lambda r: r["total_params"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"tiers": rows, "assumptions": "H100-80GB ~40% MFU (395 TFLOP/s bf16), 6*N_active*D FLOPs, 16 B/param Adam training state"}, indent=2), encoding="utf-8")

    print(f"{'Tier':16s} | {'Total Params':>15s} | {'Active Params':>14s} | {'Target Toks':>12s} | {'H100 GPU-hrs':>13s} | Status")
    print("-" * 100)
    for r in rows:
        print(
            f"{r['tier']:16s} | {r['total_params']:>15,} | {r['active_params']:>14,} | "
            f"{r['target_tokens']:>12,} | {r['h100_80gb_gpu_hours_est']:>13,.3f} | {r['status']}"
        )


if __name__ == "__main__":
    main()
