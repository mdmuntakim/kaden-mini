"""Reproducible SFT training & GGUF v3 export pipeline for hwad1 (~104K params).

Key ML improvements (100% pure Transformer weights, zero inference hacks):
1. Pure-Python byte-level BPE tokenizer (vocab=512: 256 bytes + 256 merges) stored in GGUF.
2. Clean, reproducible 1.5+ MB English corpus (159 core Q&A + diverse calibrated-uncertainty
   Q&A + declarative prose) with a strictly held-out validation split.
3. Assistant-only SFT loss masking: gradients flow ONLY on the assistant answer tokens and
   closing newline — zero capacity wasted on padding newlines or question memorization.
4. Best-validation-loss checkpoint selection + WSD LR schedule + decoupled weight decay + Z-loss.

Usage:
    python3 -m scripts.train_hwad1
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
import numpy as np

from benchmarks.tiny_benchmark_numpy import TinyTransformerNP
from corpus.generate_hwad1_corpus import (
    CORE_PAIRS,
    VAL_PAIRS,
    build_training_examples,
    write_corpus,
)
from scripts.export_gguf import write_gguf, read_gguf
from tokenizer.numpy_bpe import PureBPE


def compute_bpb(token_ce: float, n_tokens: int, n_bytes: int) -> float:
    total_bits = token_ce * n_tokens / math.log(2.0)
    return total_bits / max(1, n_bytes)


def build_sft_sequences(
    pairs: list[tuple[str, str]],
    bpe: PureBPE,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pair-aligned (x, y, loss_mask) with mask=1 ONLY on assistant answer + stop newline."""
    nl_id = ord("\n")
    xs, ys, ms = [], [], []
    for q, a in pairs:
        prompt_ids = bpe.encode(f"User: {q}\nAI: ")
        ans_ids = bpe.encode(f"{a}\n")
        ids = prompt_ids + ans_ids
        mask_full = [0.0] * len(prompt_ids) + [1.0] * len(ans_ids)

        if len(ids) < seq_len + 1:
            pad = seq_len + 1 - len(ids)
            ids = ids + [nl_id] * pad
            mask_full = mask_full + [0.0] * pad
        else:
            ids = ids[: seq_len + 1]
            mask_full = mask_full[: seq_len + 1]

        xs.append(ids[:-1])
        ys.append(ids[1:])
        ms.append(mask_full[1:])
    return (
        np.array(xs, dtype=np.int64),
        np.array(ys, dtype=np.int64),
        np.array(ms, dtype=np.float32),
    )


def main():
    repo_root = Path(".").resolve()
    train_path, val_path = write_corpus(repo_root / "data")
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    qa_all, _ = build_training_examples(seed=42)
    core_set = set(CORE_PAIRS)
    uncertainty_pairs = [p for p in qa_all if p not in core_set]
    rng_py = random.Random(42)
    rng_py.shuffle(uncertainty_pairs)

    bpe_sample = "\n".join(f"User: {q}\nAI: {a}" for q, a in (CORE_PAIRS * 6 + uncertainty_pairs[:400]))
    vocab_size = 512
    bpe = PureBPE.train(bpe_sample, vocab_size=vocab_size, min_freq=3)

    train_bytes = len(train_text.encode("utf-8"))
    val_bytes = len(val_text.encode("utf-8"))
    val_ids_flat = bpe.encode(val_text)
    core_text = "\n".join(f"User: {q}\nAI: {a}" for q, a in CORE_PAIRS)
    core_flat = bpe.encode(core_text)
    core_bytes = len(core_text.encode("utf-8"))

    print(f"Tokenizer: PureBPE vocab={bpe.vocab_size} ({len(bpe.merges)} merges)")
    print(f"Full corpus: {train_bytes:,} bytes train | {val_bytes:,} bytes held-out val")
    print(f"Compression: {core_bytes/max(1,len(core_flat)):.2f} B/tok (core) | {val_bytes/max(1,len(val_ids_flat)):.2f} B/tok (val)")

    seq_len = 64
    core_x, core_y, core_m = build_sft_sequences(CORE_PAIRS, bpe, seq_len=seq_len)
    unc_x, unc_y, unc_m = build_sft_sequences(uncertainty_pairs, bpe, seq_len=seq_len)
    val_x, val_y, val_m = build_sft_sequences(VAL_PAIRS, bpe, seq_len=seq_len)

    model = TinyTransformerNP(
        vocab_size=bpe.vocab_size,
        num_layers=3,
        hidden_size=48,
        num_heads=4,
        intermediate_size=120,
        max_seq_len=96,
        variant="upgraded",
        seed=42,
    )
    n_params = model.count_params()
    assert n_params <= 110_000, f"Parameter budget exceeded: {n_params}"
    print(f"Model: hwad1 | params={n_params:,} (budget <= 110,000)")

    # SFT optimization: assistant-only masked CE + WSD LR + decoupled WD + Z-loss
    steps = 1500
    batch_size = 16
    core_per_batch = 9
    peak_lr = 5e-3
    weight_decay = 0.02
    z_loss_w = 1e-4
    beta1, beta2, eps = 0.9, 0.95, 1e-8
    warmup = max(25, int(0.06 * steps))
    stable_end = int(0.70 * steps)

    rng = np.random.default_rng(123)
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}

    def eval_sft(x_arr: np.ndarray, y_arr: np.ndarray, m_arr: np.ndarray) -> tuple[float, float]:
        _, ce, _ = model.forward_backward(x_arr, y_arr, z_loss_w=0.0, compute_grads=False, loss_mask=m_arr)
        return float(ce), math.exp(min(20.0, float(ce)))

    best_val_ce = float("inf")
    best_step = 0
    best_params = None

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = peak_lr * step / warmup
        elif step < stable_end:
            lr = peak_lr
        else:
            prog = (step - stable_end) / max(1, steps - stable_end)
            lr = peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        ci = rng.integers(0, len(core_x), size=core_per_batch)
        ui = rng.integers(0, len(unc_x), size=batch_size - core_per_batch)
        x = np.concatenate([core_x[ci], unc_x[ui]], axis=0)
        y = np.concatenate([core_y[ci], unc_y[ui]], axis=0)
        lm = np.concatenate([core_m[ci], unc_m[ui]], axis=0)

        _, ce, grads = model.forward_backward(x, y, z_loss_w=z_loss_w, compute_grads=True, loss_mask=lm)

        sq = sum(float(np.sum(g * g)) for g in grads.values())
        clip = 1.0 / max(1.0, math.sqrt(sq))
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for k, param in model.params.items():
            g = grads[k] * clip
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            wd = weight_decay if param.ndim >= 2 else 0.0
            param -= lr * ((m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps) + wd * param)

        if step % 150 == 0 or step == 1 or step == steps:
            tr_ce, tr_ppl = eval_sft(core_x, core_y, core_m)
            va_ce, va_ppl = eval_sft(val_x, val_y, val_m)
            tr_bpb = compute_bpb(tr_ce, len(core_flat), core_bytes)
            va_bpb = compute_bpb(va_ce, len(val_ids_flat), val_bytes)
            marker = ""
            if tr_ce <= 0.03 and va_ce < best_val_ce:
                best_val_ce = va_ce
                best_step = step
                best_params = {k: val.copy() for k, val in model.params.items()}
                marker = " *BEST_VAL*"
            print(
                f"  step={step:4d}/{steps} lr={lr:.5f} | "
                f"core_ce={tr_ce:.4f} (ppl={tr_ppl:5.2f}, bpb={tr_bpb:.3f}) | "
                f"val_ce={va_ce:.4f} (ppl={va_ppl:6.2f}, bpb={va_bpb:.3f}){marker}"
            )

    if best_params is not None:
        model.params = best_params
        print(f"\nRestored best validation checkpoint from step {best_step} (val_ce={best_val_ce:.4f})")

    elapsed = time.perf_counter() - t0
    tr_ce, tr_ppl = eval_sft(core_x, core_y, core_m)
    va_ce, va_ppl = eval_sft(val_x, val_y, val_m)
    tr_bpb = compute_bpb(tr_ce, len(core_flat), core_bytes)
    va_bpb = compute_bpb(va_ce, len(val_ids_flat), val_bytes)

    tokens_list, merges_list = bpe.to_gguf_fields()
    metadata = {
        "general.architecture": "llama",
        "general.name": "hwad1",
        "general.file_type": 0,
        "llama.block_count": model.L,
        "llama.embedding_length": model.H,
        "llama.attention.head_count": model.nH,
        "llama.attention.head_count_kv": model.nH,
        "llama.feed_forward_length": model.I,
        "llama.context_length": model.max_T,
        "llama.rope.freq_base": 10000.0,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": tokens_list,
        "tokenizer.ggml.merges": merges_list,
        "ci.name": "hwad1",
        "ci.vocab_size": bpe.vocab_size,
        "ci.variant": model.variant,
        "ci.params": n_params,
        "ci.train_steps": steps,
        "ci.selected_step": best_step if best_params is not None else steps,
        "ci.corpus_bytes": train_bytes,
        "ci.loss_masking": "assistant_only_sft",
        "ci.train_ce": round(tr_ce, 4),
        "ci.train_ppl": round(tr_ppl, 2),
        "ci.train_bpb": round(tr_bpb, 3),
        "ci.val_ce": round(va_ce, 4),
        "ci.val_ppl": round(va_ppl, 2),
        "ci.val_bpb": round(va_bpb, 3),
    }

    gguf_path = repo_root / "models" / "hwad1_100k.gguf"
    write_gguf(gguf_path, metadata, model.params)
    r_meta, r_tensors = read_gguf(gguf_path)
    assert r_meta["general.name"] == "hwad1"
    assert len(r_tensors) == len(model.params)

    summary = {
        "model": "hwad1",
        "gguf_path": str(gguf_path),
        "gguf_bytes": gguf_path.stat().st_size,
        "params": n_params,
        "vocab_size": bpe.vocab_size,
        "corpus_bytes": train_bytes,
        "val_bytes": val_bytes,
        "loss_masking": "assistant_only_sft",
        "steps": steps,
        "selected_step": best_step if best_params is not None else steps,
        "elapsed_seconds": round(elapsed, 2),
        "train_ce": round(tr_ce, 4),
        "train_ppl": round(tr_ppl, 2),
        "train_bpb": round(tr_bpb, 3),
        "val_ce": round(va_ce, 4),
        "val_ppl": round(va_ppl, 2),
        "val_bpb": round(va_bpb, 3),
    }
    (repo_root / "models" / "hwad1_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== hwad1 TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
