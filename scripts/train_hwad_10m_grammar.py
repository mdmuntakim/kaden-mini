"""Two-stage pure-NumPy grammar-focused trainer for `models/hwad-10m.gguf` (~9.29M params).

Stage 1 (`pretrain_lm`): Broad clean English causal LM pretraining (`data/hwad_10m_lm_prose.txt`)
  teaches spelling, word boundaries, capitalization, subject-verb order, and terminal punctuation.
Stage 2 (`masked_sft`): Assistant-only masked SFT (`data/hwad_10m_train_pairs.jsonl`) with stronger
  weight decay (`wd=0.04`) and early-stopping on held-out `val_ce`.

Pure-NumPy GGUF v3 export (`general.name="hwad"`, `ci.experiment="hwad-10m"`).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from benchmarks.tiny_benchmark_numpy import TinyTransformerNP
from scripts.export_gguf import write_gguf
from tokenizer.numpy_bpe import PureBPE


def _encode_lm(lines: list[str], bpe: PureBPE, max_seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs, masks = [], []
    for ln in lines:
        ids = bpe.encode(ln.strip() + "\n")
        if len(ids) < 6:
            continue
        ids = ids[: max_seq_len + 1]
        pad = (max_seq_len + 1) - len(ids)
        seqs.append(ids + [0] * pad)
        masks.append([1.0] * len(ids) + [0.0] * pad)
    arr = np.array(seqs, dtype=np.int64)
    msk = np.array(masks, dtype=np.float32)
    return arr[:, :-1], arr[:, 1:], msk[:, 1:]


def _encode_pairs(pairs: list[dict], bpe: PureBPE, max_seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs, masks = [], []
    for row in pairs:
        p_ids = bpe.encode(f"User: {row['prompt']}\nAI: ")
        a_ids = bpe.encode(row["answer"].strip() + "\n")
        full = (p_ids + a_ids)[: max_seq_len + 1]
        if len(full) < 4:
            continue
        p_len = min(len(p_ids), len(full) - 1)
        pad = (max_seq_len + 1) - len(full)
        seqs.append(full + [0] * pad)
        masks.append([0.0] * p_len + [1.0] * (len(full) - p_len) + [0.0] * pad)
    arr = np.array(seqs, dtype=np.int64)
    msk = np.array(masks, dtype=np.float32)
    return arr[:, :-1], arr[:, 1:], msk[:, 1:]


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    lm_lines = [ln for ln in (repo / "data" / "hwad_10m_lm_prose.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    code_lines = []
    for source_path in sorted(repo.rglob("*.py")):
        if any(part in {".git", "__pycache__", "models"} for part in source_path.parts):
            continue
        try:
            code_lines.extend(line for line in source_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
        except OSError:
            pass
    code_corpus_path = repo / "data" / "hwad1_code_train.txt"
    if code_corpus_path.exists():
        code_lines.extend(line for line in code_corpus_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
    lm_lines.extend(code_lines)
    train_pairs = [json.loads(ln) for ln in (repo / "data" / "hwad_10m_train_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_pairs = [json.loads(ln) for ln in (repo / "data" / "hwad_10m_val_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    vocab_size = 1536
    stride = max(1, len(lm_lines) // 1200)
    bpe_corpus = "\n".join(lm_lines[::stride][:1200]) + "\n" + "\n".join(
        f"User: {r['prompt']}\nAI: {r['answer']}\n" for r in train_pairs
    )
    bpe = PureBPE.train(bpe_corpus, vocab_size=vocab_size, min_freq=2)

    max_seq_len = 128
    tx_lm, ty_lm, tm_lm = _encode_lm(lm_lines, bpe, max_seq_len)
    tx, ty, tm = _encode_pairs(train_pairs, bpe, max_seq_len)
    vx, vy, vm = _encode_pairs(val_pairs, bpe, max_seq_len)

    def crop(x, y, m, cap=72):
        lens = np.sum(m > 0, axis=1) + np.argmax(m > 0, axis=1)
        mt = min(cap, max(24, int(np.max(lens)) + 2))
        return x[:, :mt], y[:, :mt], m[:, :mt]

    tx_lm, ty_lm, tm_lm = crop(tx_lm, ty_lm, tm_lm, cap=56)
    tx, ty, tm = crop(tx, ty, tm, cap=72)
    vx, vy, vm = crop(vx, vy, vm, cap=72)

    n_train = tx.shape[0]
    w = np.ones(n_train, dtype=np.float64)
    for i, row in enumerate(train_pairs[:n_train]):
        w[i] = {"english": 1.0, "english_grammar": 1.5, "code": 3.0}.get(row.get("domain", "english"), 1.0)
    probs = w / w.sum()

    model = TinyTransformerNP(
        vocab_size=bpe.vocab_size,
        num_layers=8,
        hidden_size=288,
        num_heads=6,
        intermediate_size=896,
        max_seq_len=max_seq_len,
        variant="upgraded",
        seed=42,
    )
    adam_m = {k: np.zeros_like(v) for k, v in model.params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in model.params.items()}
    rng = np.random.default_rng(42)

    s1_steps = 220
    s2_steps = 740
    total_steps = s1_steps + s2_steps
    batch_size = 6
    lr_peak = 2.0e-3
    lr_min = 1.5e-4
    wd = 0.04
    warmup = 50

    best_val = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}
    history = []
    t0 = time.perf_counter()

    def eval_val() -> tuple[float, float]:
        weighted_loss = 0.0
        token_count = 0
        for start in range(0, vx.shape[0], 4):
            idx_v = np.arange(start, min(start + 4, vx.shape[0]))
            va_batch, _, _ = model.forward_backward(
                vx[idx_v], vy[idx_v], compute_grads=False, loss_mask=vm[idx_v]
            )
            count = int(np.sum(vm[idx_v]))
            weighted_loss += float(va_batch) * count
            token_count += count
        va_ce = weighted_loss / max(1, token_count)
        return float(va_ce), float(math.exp(min(20.0, va_ce)))

    for step in range(1, total_steps + 1):
        if step <= warmup:
            lr = lr_peak * (step / warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))

        if step <= s1_steps:
            stage = "mixed_pretrain"
            if step % 3 == 0:
                idx = rng.choice(n_train, size=batch_size, replace=True, p=probs)
                tr_ce, _, grads = model.forward_backward(tx[idx], ty[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm[idx])
            else:
                idx = rng.integers(0, tx_lm.shape[0], size=batch_size)
                tr_ce, _, grads = model.forward_backward(tx_lm[idx], ty_lm[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm_lm[idx])
        else:
            stage = "masked_sft"
            idx = rng.choice(n_train, size=batch_size, replace=True, p=probs)
            tr_ce, _, grads = model.forward_backward(tx[idx], ty[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm[idx])

        sq = sum(float(np.sum(g * g)) for g in grads.values())
        clip = 1.0 / max(1.0, math.sqrt(sq))
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.95 ** step
        for k, param in model.params.items():
            g = grads[k] * clip
            adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
            adam_v[k] = 0.95 * adam_v[k] + 0.05 * (g * g)
            param -= lr * ((adam_m[k] / bc1) / (np.sqrt(adam_v[k] / bc2) + 1e-8) + (wd if param.ndim >= 2 else 0.0) * param)

        if step % 100 == 0 or step == s1_steps or step == total_steps:
            va_ce, va_ppl = eval_val()
            rec = {
                "step": step,
                "stage": stage,
                "lr": round(lr, 6),
                "train_ce": round(float(tr_ce), 4),
                "val_ce": round(va_ce, 4),
                "val_ppl": round(va_ppl, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            history.append(rec)
            print(f"[hwad-10m-v4:{stage}] step={step:3d}/{total_steps} tr_ce={tr_ce:.4f} va_ce={va_ce:.4f} ppl={va_ppl:.1f} ({rec['elapsed_s']:.1f}s)")
            if stage == "masked_sft" and va_ce < best_val:
                best_val = va_ce
                best_params = {k: v.copy() for k, v in model.params.items()}

    model.params = best_params
    final_va_ce, final_va_ppl = eval_val()
    final_tr_ce, _, _ = model.forward_backward(tx[:16], ty[:16], compute_grads=False, loss_mask=tm[:16])
    elapsed = time.perf_counter() - t0

    out_gguf = repo / "models" / "hwad-10m.gguf"
    tokens, merges = bpe.to_gguf_fields()
    meta = {
        "general.name": "hwad",
        "general.architecture": "llama",
        "ci.variant": "upgraded",
        "ci.experiment": "hwad-10m",
        "ci.vocab_size": bpe.vocab_size,
        "llama.block_count": 8,
        "llama.embedding_length": 288,
        "llama.attention.head_count": 6,
        "llama.feed_forward_length": 896,
        "llama.context_length": max_seq_len,
        "ci.steps": total_steps,
        "ci.train_ce": round(float(final_tr_ce), 4),
        "ci.val_ce": round(float(final_va_ce), 4),
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
    }
    write_gguf(out_gguf, meta, model.params)
    sha = hashlib.sha256(out_gguf.read_bytes()).hexdigest()

    metrics = {
        "experiment": "hwad-10m-v4",
        "gguf_path": str(out_gguf),
        "params": model.count_params(),
        "architecture": "8L / H=288 / nH=6 / I=896 / V=1536 / T=128 (RMSNorm, RoPE, SwiGLU, tied emb)",
        "trainer": "pure NumPy two-stage (broad English LM pretrain + assistant-only masked SFT, wd=0.04, early-stopped)",
        "lm_prose_lines": len(lm_lines),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "steps": total_steps,
        "train_ce": round(float(final_tr_ce), 4),
        "val_ce": round(float(final_va_ce), 4),
        "val_ppl": round(float(final_va_ppl), 2),
        "sha256": sha,
        "elapsed_seconds": round(elapsed, 2),
        "history": history,
    }
    (repo / "models" / "hwad_10m_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE hwad-10m v4: params={model.count_params():,} val_ce={final_va_ce:.4f} val_ppl={final_va_ppl:.1f} sha={sha[:16]}... ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
