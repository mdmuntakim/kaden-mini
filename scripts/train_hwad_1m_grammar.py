"""Two-stage pure-NumPy trainer for hwad-1m focused on clean, grammatical English.

Stage 1 (Broad English Pretraining):
  Causal LM training on clean English narratives (`data/hwad_english_stories.txt`)
  plus clean answer prose so grammar, capitalization, articles, verbs, and punctuation
  are learned generally — NOT memorized from 34 pairs.

Stage 2 (Assistant-Only Masked SFT):
  Pair-aligned, assistant-only masked SFT on 1,177 strictly decontaminated Q&A pairs
  (`data/hwad_english_train_pairs.jsonl`), including canonical `hwad` identity pairs
  and honest-uncertainty examples so novel/unseen entities elicit clean grammatical
  English directly from neural network weights (zero hardcoded inference branches).

Saves best validation checkpoint (`best_val_ce`) to `models/hwad-1m.gguf`.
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


def _encode_lm_lines(lines: list[str], bpe: PureBPE, max_seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs, masks = [], []
    for line in lines:
        ids = bpe.encode(line.strip() + "\n")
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
    stories_fp = repo / "data" / "hwad_english_stories.txt"
    train_fp = repo / "data" / "hwad_english_train_pairs.jsonl"
    val_fp = repo / "data" / "hwad_english_val_pairs.jsonl"

    stories = [ln for ln in stories_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_pairs = [json.loads(ln) for ln in train_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_pairs = [json.loads(ln) for ln in val_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Train byte-fallback BPE tokenizer on broad clean English corpus
    bpe_corpus = "\n".join(stories[:400]) + "\n" + "\n".join(
        f"User: {r['prompt']}\nAI: {r['answer']}\n" for r in train_pairs
    )
    vocab_size = 1024
    bpe = PureBPE.train(bpe_corpus, vocab_size=vocab_size, min_freq=2)

    max_seq_len = 128
    tx_lm, ty_lm, tm_lm = _encode_lm_lines(stories, bpe, max_seq_len)
    tx_sft, ty_sft, tm_sft = _encode_pairs(train_pairs, bpe, max_seq_len)
    vx, vy, vm = _encode_pairs(val_pairs, bpe, max_seq_len)

    # Crop to efficient max length covering actual tokens
    def crop(x, y, m, cap=96):
        lens = np.sum(m > 0, axis=1) + np.argmax(m > 0, axis=1)
        mt = min(cap, max(24, int(np.max(lens)) + 2))
        return x[:, :mt], y[:, :mt], m[:, :mt]

    tx_lm, ty_lm, tm_lm = crop(tx_lm, ty_lm, tm_lm, cap=96)
    tx_sft, ty_sft, tm_sft = crop(tx_sft, ty_sft, tm_sft, cap=96)
    vx, vy, vm = crop(vx, vy, vm, cap=96)

    # Upweight canonical first 10 identity pairs modestly via sampling probability
    n_train = tx_sft.shape[0]
    sample_weights = np.ones(n_train, dtype=np.float64)
    sample_weights[: min(10, n_train)] = 12.0
    sample_probs = sample_weights / sample_weights.sum()

    model = TinyTransformerNP(
        vocab_size=bpe.vocab_size,
        num_layers=4,
        hidden_size=128,
        num_heads=4,
        intermediate_size=384,
        max_seq_len=max_seq_len,
        variant="upgraded",
        seed=42,
    )
    adam_m = {k: np.zeros_like(v) for k, v in model.params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in model.params.items()}
    rng = np.random.default_rng(42)

    s1_steps = 150
    s2_steps = 950
    total_steps = s1_steps + s2_steps
    batch_size = 12
    lr_peak = 5e-3
    lr_min = 3e-4
    wd = 0.01
    warmup = 40

    history = []
    best_val = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}
    t0 = time.perf_counter()

    def eval_val() -> tuple[float, float]:
        idx_v = np.arange(min(40, vx.shape[0]))
        va_ce, _, _ = model.forward_backward(vx[idx_v], vy[idx_v], compute_grads=False, loss_mask=vm[idx_v])
        return float(va_ce), float(math.exp(min(20.0, va_ce)))

    for step in range(1, total_steps + 1):
        if step <= warmup:
            lr = lr_peak * (step / warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))

        if step <= s1_steps:
            stage = "pretrain_lm"
            idx = rng.integers(0, tx_lm.shape[0], size=batch_size)
            tr_ce, _, grads = model.forward_backward(tx_lm[idx], ty_lm[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm_lm[idx])
        else:
            stage = "masked_sft"
            idx = rng.choice(n_train, size=batch_size, replace=True, p=sample_probs)
            tr_ce, _, grads = model.forward_backward(tx_sft[idx], ty_sft[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm_sft[idx])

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
            print(f"[{stage}] step={step:3d}/{total_steps} tr_ce={tr_ce:.4f} va_ce={va_ce:.4f} ppl={va_ppl:.1f} ({rec['elapsed_s']:.1f}s)")
            if stage == "masked_sft" and va_ce < best_val:
                best_val = va_ce
                best_params = {k: v.copy() for k, v in model.params.items()}

    # Restore best SFT validation checkpoint
    model.params = best_params
    final_va_ce, final_va_ppl = eval_val()
    final_tr_ce, _, _ = model.forward_backward(tx_sft[:32], ty_sft[:32], compute_grads=False, loss_mask=tm_sft[:32])
    elapsed = time.perf_counter() - t0

    out_gguf = repo / "models" / "hwad-1m.gguf"
    tokens, merges = bpe.to_gguf_fields()
    meta = {
        "general.name": "hwad",
        "general.architecture": "llama",
        "ci.variant": "upgraded",
        "ci.experiment": "hwad-1m",
        "ci.vocab_size": bpe.vocab_size,
        "llama.block_count": 4,
        "llama.embedding_length": 128,
        "llama.attention.head_count": 4,
        "llama.feed_forward_length": 384,
        "llama.context_length": max_seq_len,
        "ci.steps": total_steps,
        "ci.train_ce": round(float(final_tr_ce), 4),
        "ci.val_ce": round(float(final_va_ce), 4),
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
    }
    write_gguf(out_gguf, meta, model.params)
    sha = hashlib.sha256(out_gguf.read_bytes()).hexdigest()

    log = {
        "model": "hwad-1m",
        "gguf_path": str(out_gguf),
        "params": model.count_params(),
        "vocab_size": bpe.vocab_size,
        "max_seq_len": max_seq_len,
        "trainer": "pure NumPy (two-stage: broad English LM pretrain + assistant-only masked SFT)",
        "stories_seen": len(stories),
        "train_pairs_seen": len(train_pairs),
        "val_pairs_held_out": len(val_pairs),
        "final_train_ce": round(float(final_tr_ce), 4),
        "final_val_ce": round(float(final_va_ce), 4),
        "final_val_ppl": round(float(final_va_ppl), 2),
        "sha256": sha,
        "elapsed_seconds": round(elapsed, 2),
        "history": history,
    }
    (repo / "models" / "hwad_1m_grammar_train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    # Update hwad_metrics.json for hwad-1m while preserving 100k/350k entries
    m_fp = repo / "models" / "hwad_metrics.json"
    if m_fp.exists():
        m_data = json.loads(m_fp.read_text(encoding="utf-8"))
        for row in m_data.get("experiments", []):
            if row.get("experiment") == "hwad-1m":
                row.update({
                    "params": model.count_params(),
                    "vocab_size": bpe.vocab_size,
                    "max_seq_len": max_seq_len,
                    "train_ce": round(float(final_tr_ce), 4),
                    "val_ce": round(float(final_va_ce), 4),
                    "val_ppl": round(float(final_va_ppl), 2),
                    "sha256": sha,
                    "elapsed_seconds": round(elapsed, 2),
                })
        m_fp.write_text(json.dumps(m_data, indent=2), encoding="utf-8")

    print(f"DONE hwad-1m: params={model.count_params():,} val_ce={final_va_ce:.4f} val_ppl={final_va_ppl:.1f} sha={sha[:16]}... ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
