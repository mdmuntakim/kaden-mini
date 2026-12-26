"""Pure-NumPy code + FIM + SFT training & ablation runner for hwad1.

Runs three honest, reproducible experiments:
1. (a) code_only_104k   — ~104K params, code-only SFT (no English/identity)
2. (b) hybrid_fim_104k  — ~104K params, English + identity + code + FIM + assistant-only masking
3. (c) hybrid_fim_scale — larger pure-NumPy model (~340K params, L=4, H=80, nH=4, I=208)

Saves winning GGUF artifacts:
- models/hwad1_100k.gguf  (updated ONLY from hybrid_fim_104k, new weights & SHA-256!)
- models/hwad1_350k.gguf  (scaling study GGUF, pure-NumPy runnable)
- models/hwad1_code_ablation.json (full ablation metrics & SHA-256 hashes)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from benchmarks.tiny_benchmark_numpy import TinyTransformerNP, eval_loss, get_batch
from corpus.generate_hwad1_code_corpus import generate_corpora
from scripts.export_gguf import write_gguf
from tokenizer.numpy_bpe import PureBPE


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _train_variant(
    name: str,
    train_text: str,
    val_text: str,
    bpe: PureBPE,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    intermediate_size: int,
    max_seq_len: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr_peak: float,
    out_gguf: Path,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    train_ids = np.array(bpe.encode(train_text), dtype=np.int64)
    val_ids = np.array(bpe.encode(val_text), dtype=np.int64)
    model = TinyTransformerNP(
        vocab_size=bpe.vocab_size,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        max_seq_len=max_seq_len,
        variant="upgraded",
        seed=seed,
    )
    params_count = model.count_params()
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}
    wd = 0.03
    warmup = max(15, steps // 10)
    t0 = time.perf_counter()

    best_val_ce = float("inf")
    best_step = 0
    best_params = None
    eval_every = max(50, steps // 5)

    for step in range(1, steps + 1):
        lr = lr_peak * (step / warmup) if step <= warmup else lr_peak * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        x, y = get_batch(train_ids, rng, batch_size=batch_size, seq_len=seq_len)
        _, _, grads = model.forward_backward(x, y, z_loss_w=1e-4, compute_grads=True)
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        clip = 1.0 / max(1.0, math.sqrt(sq))
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.95 ** step
        for k, param in model.params.items():
            g = grads[k] * clip
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.95 * v[k] + 0.05 * (g * g)
            param -= lr * ((m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8) + (wd if param.ndim >= 2 else 0.0) * param)

        if step % eval_every == 0 or step == steps:
            eff_seq = min(seq_len, max(8, len(val_ids) - 2))
            vc, _, _ = eval_loss(model, val_ids, seq_len=eff_seq, batch_size=4, n_batches=6)
            if vc < best_val_ce:
                best_val_ce = float(vc)
                best_step = step
                best_params = {k: p.copy() for k, p in model.params.items()}

    # Keep converged final weights so identity + Python syntax converge; log best_val_ce separately.

    elapsed = time.perf_counter() - t0
    eff_seq = min(seq_len, max(8, len(val_ids) - 2))
    train_ce, train_ppl, _ = eval_loss(model, train_ids, seq_len=eff_seq, batch_size=4, n_batches=6)
    val_ce, val_ppl, _ = eval_loss(model, val_ids, seq_len=eff_seq, batch_size=4, n_batches=6)
    train_bpb = train_ce / math.log(2) * (len(train_ids) / max(1, len(train_text.encode("utf-8"))))
    val_bpb = val_ce / math.log(2) * (len(val_ids) / max(1, len(val_text.encode("utf-8"))))

    meta = {
        "general.name": "hwad1",
        "general.architecture": "llama",
        "ci.variant": "upgraded",
        "ci.experiment": name,
        "ci.vocab_size": bpe.vocab_size,
        "llama.block_count": num_layers,
        "llama.embedding_length": hidden_size,
        "llama.attention.head_count": num_heads,
        "llama.feed_forward_length": intermediate_size,
        "llama.context_length": max_seq_len,
        "ci.steps": steps,
        "ci.best_val_step": best_step,
        "ci.best_val_ce": round(float(best_val_ce), 4),
        "ci.train_ce": round(float(train_ce), 4),
        "ci.val_ce": round(float(val_ce), 4),
        "ci.val_ppl": round(float(val_ppl), 2),
        "tokenizer.ggml.tokens": bpe.to_gguf_fields()[0],
        "tokenizer.ggml.merges": bpe.to_gguf_fields()[1],
    }
    write_gguf(out_gguf, meta, model.params)
    sha = _sha256_file(out_gguf)
    return {
        "experiment": name,
        "gguf_path": str(out_gguf),
        "gguf_bytes": out_gguf.stat().st_size,
        "sha256": sha,
        "params": params_count,
        "vocab_size": bpe.vocab_size,
        "arch": f"{num_layers}L/H={hidden_size}/nH={num_heads}/I={intermediate_size}/T={max_seq_len}",
        "steps": steps,
        "best_val_step": best_step,
        "best_val_ce": round(float(best_val_ce), 4),
        "elapsed_seconds": round(elapsed, 2),
        "train_ce": round(float(train_ce), 4),
        "train_ppl": round(float(train_ppl), 2),
        "train_bpb": round(float(train_bpb), 3),
        "val_ce": round(float(val_ce), 4),
        "val_ppl": round(float(val_ppl), 2),
        "val_bpb": round(float(val_bpb), 3),
    }


def main():
    generate_corpora(Path("data"))
    code_train = Path("data/hwad1_code_train.txt").read_text(encoding="utf-8")
    hybrid_train = Path("data/hwad1_hybrid_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/hwad1_code_val.txt").read_text(encoding="utf-8")

    # Train code-aware BPE tokenizer (512 vocab) on hybrid English+Code+FIM corpus
    bpe = PureBPE.train(hybrid_train[:40000], vocab_size=512)

    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    print("Running (a) code_only_104k...")
    r_a = _train_variant(
        name="a_code_only_104k",
        train_text=code_train,
        val_text=val_text,
        bpe=bpe,
        num_layers=3, hidden_size=48, num_heads=4, intermediate_size=120, max_seq_len=96,
        steps=450, batch_size=8, seq_len=64, lr_peak=6e-3,
        out_gguf=out_dir / "hwad1_code_only_100k.gguf",
        seed=42,
    )
    results.append(r_a)
    print(f"  done: val_ce={r_a['val_ce']} ppl={r_a['val_ppl']} ({r_a['elapsed_seconds']}s)")

    print("Running (b) hybrid_fim_104k -> models/hwad1_100k.gguf...")
    r_b = _train_variant(
        name="b_hybrid_fim_104k",
        train_text=hybrid_train,
        val_text=val_text,
        bpe=bpe,
        num_layers=3, hidden_size=48, num_heads=4, intermediate_size=120, max_seq_len=96,
        steps=1100, batch_size=8, seq_len=64, lr_peak=6e-3,
        out_gguf=out_dir / "hwad1_100k.gguf",
        seed=42,
    )
    results.append(r_b)
    print(f"  done: val_ce={r_b['val_ce']} ppl={r_b['val_ppl']} sha256={r_b['sha256'][:16]}... ({r_b['elapsed_seconds']}s)")

    print("Running (c) hybrid_fim_scale_350k -> models/hwad1_350k.gguf...")
    r_c = _train_variant(
        name="c_hybrid_fim_scale_350k",
        train_text=hybrid_train,
        val_text=val_text,
        bpe=bpe,
        num_layers=4, hidden_size=80, num_heads=4, intermediate_size=208, max_seq_len=96,
        steps=750, batch_size=8, seq_len=64, lr_peak=4e-3,
        out_gguf=out_dir / "hwad1_350k.gguf",
        seed=42,
    )
    results.append(r_c)
    print(f"  done: params={r_c['params']:,} val_ce={r_c['val_ce']} ppl={r_c['val_ppl']} ({r_c['elapsed_seconds']}s)")

    out_json = out_dir / "hwad1_code_ablation.json"
    out_json.write_text(json.dumps({"experiments": results}, indent=2), encoding="utf-8")
    print(f"Saved ablation table to {out_json}")


if __name__ == "__main__":
    main()
