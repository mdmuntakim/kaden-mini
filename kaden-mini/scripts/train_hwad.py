"""Unified pair-aligned, assistant-only masked SFT trainer for the `hwad` model family.

Exports ONE unified model line (no separate code-only model):
- models/hwad-100k.gguf  (104,472 params, V=512,  T=96)
- models/hwad-350k.gguf  (343,920 params, V=512,  T=96)
- models/hwad-1m.gguf    (984,448 params, V=1024, T=128)

All models identify consistently as `hwad` (general.name = "hwad").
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


CANONICAL_QA: list[tuple[str, str]] = [
    ("Hello!", "Hello! I am hwad, a small English AI model. How can I help you?"),
    ("Who are you?", "I am hwad, a unified AI model that runs locally in pure NumPy."),
    ("What is your name?", "My name is hwad."),
    ("What can you do?", "I can answer short English questions, explain core AI concepts, and run on CPU using pure NumPy."),
    ("Can you search the internet?", "Yes, my repo includes agent/web_search.py and the --web flag for grounded internet search."),
    ("What is a Transformer?", "A Transformer is a neural network that uses self-attention to process sequences."),
    ("What is a KV-cache?", "A KV-cache stores past attention keys and values to make token generation faster."),
    ("What is GGUF?", "GGUF is a compact binary file format for storing model weights and tokenizer metadata."),
    ("What is Python?", "Python is a high-level programming language known for clear syntax and readability."),
    ("Goodbye!", "Goodbye! Thanks for chatting with hwad."),
]

GENERAL_QA: list[tuple[str, str]] = [
    ("Hi, can you tell me about Python?", "Python is a readable programming language widely used for automation, data science, and web apps."),
    ("Explain gravity in one sentence.", "Gravity is the force that pulls objects with mass toward one another."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("How does rain form?", "Water vapor cools in the atmosphere, condenses into droplets, and falls when heavy."),
    ("Why is the sky blue?", "Sunlight scatters off air molecules, and shorter blue wavelengths scatter more strongly."),
    ("Tell me about dogs.", "Dogs are loyal domesticated mammals known for companionship, intelligence, and keen senses."),
    ("What is a computer?", "A computer is an electronic machine that processes data using instructions stored in memory."),
    ("What is photosynthesis?", "Photosynthesis is how plants use sunlight, water, and carbon dioxide to make food."),
    ("What is water made of?", "Water is a molecule made of two hydrogen atoms bonded to one oxygen atom."),
    ("What is the Sun?", "The Sun is a star at the center of our solar system that gives Earth light and heat."),
]

CODE_QA: list[tuple[str, str]] = [
    ("Write a Python function to multiply two numbers.", "def multiply(a, b):\n    return a * b"),
    ("Write a Python function to subtract two numbers.", "def subtract(a, b):\n    return a - b"),
    ("Write a Python function to square a number.", "def square(x):\n    return x * x"),
    ("Write a Python function to check if a number is even.", "def is_even(n):\n    return n % 2 == 0"),
    ("Write a Python function to compute absolute value.", "def my_abs(x):\n    return -x if x < 0 else x"),
    ("Write a Python function to divide safely.", "def safe_div(a, b):\n    return None if b == 0 else a / b"),
    ("Write a Python function to sum a list.", "def sum_list(nums):\n    return sum(nums)"),
    ("Write a Python function to find minimum in a list.", "def find_min(nums):\n    return min(nums)"),
    ("Fix this bug: def inc(x): return x - 1", "def inc(x):\n    return x + 1"),
    ("Fix this bug: def area(w, h): return w + h", "def area(w, h):\n    return w * h"),
    ("Explain: len(items)", "len(items) returns the number of elements in items."),
    ("Explain: dict.get('k', 0)", "dict.get returns the value for key 'k', or 0 when the key is missing."),
    ("Explain: try and except", "try and except handle runtime errors cleanly so a program does not crash."),
    ("Explain: list comprehension", "A list comprehension builds a new list concisely from an existing iterable."),
]

VAL_QA: list[tuple[str, str]] = [
    ("What is the boiling point of water?", "Water boils at 100 degrees Celsius at standard sea-level pressure."),
    ("What is an algorithm?", "An algorithm is a step-by-step procedure for solving a well-defined problem."),
    ("Write a Python function to cube a number.", "def cube(x):\n    return x * x * x"),
    ("Explain: enumerate(seq)", "enumerate(seq) yields index and value pairs while looping over a sequence."),
]


def _encode_pairs(pairs: list[tuple[str, str]], bpe: PureBPE, max_seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seqs, masks = [], []
    for q, a in pairs:
        p_ids = bpe.encode(f"User: {q}\nAI: ")
        a_ids = bpe.encode(a + "\n")
        full = (p_ids + a_ids)[: max_seq_len + 1]
        if len(full) < 3:
            continue
        p_len = min(len(p_ids), len(full) - 1)
        pad_len = (max_seq_len + 1) - len(full)
        seqs.append(full + [0] * pad_len)
        masks.append([0.0] * p_len + [1.0] * (len(full) - p_len) + [0.0] * pad_len)
    arr = np.array(seqs, dtype=np.int64)
    msk = np.array(masks, dtype=np.float32)
    return arr[:, :-1], arr[:, 1:], msk[:, 1:]


def _train_tier(
    name: str,
    train_pairs: list[tuple[str, str]],
    val_pairs: list[tuple[str, str]],
    bpe: PureBPE,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    intermediate_size: int,
    max_seq_len: int,
    steps: int,
    batch_size: int,
    lr_peak: float,
    out_gguf: Path,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    tx, ty, tm = _encode_pairs(train_pairs, bpe, max_seq_len)
    vx, vy, vm = _encode_pairs(val_pairs, bpe, max_seq_len)
    max_t = min(max_seq_len, int(max(16, np.max(np.sum(tm > 0, axis=1) + np.argmax(tm > 0, axis=1)) + 2)))
    tx, ty, tm = tx[:, :max_t], ty[:, :max_t], tm[:, :max_t]
    vx, vy, vm = vx[:, :max_t], vy[:, :max_t], vm[:, :max_t]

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
    adam_m = {k: np.zeros_like(v) for k, v in model.params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in model.params.items()}
    wd = 0.015
    warmup = max(20, steps // 10)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        lr = lr_peak * (step / warmup) if step <= warmup else lr_peak * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        idx = rng.integers(0, tx.shape[0], size=batch_size)
        _, _, grads = model.forward_backward(tx[idx], ty[idx], z_loss_w=1e-4, compute_grads=True, loss_mask=tm[idx])
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        clip = 1.0 / max(1.0, math.sqrt(sq))
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.95 ** step
        for k, param in model.params.items():
            g = grads[k] * clip
            adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
            adam_v[k] = 0.95 * adam_v[k] + 0.05 * (g * g)
            param -= lr * ((adam_m[k] / bc1) / (np.sqrt(adam_v[k] / bc2) + 1e-8) + (wd if param.ndim >= 2 else 0.0) * param)

    elapsed = time.perf_counter() - t0
    tr_ce, _, _ = model.forward_backward(tx[: min(16, tx.shape[0])], ty[: min(16, tx.shape[0])], compute_grads=False, loss_mask=tm[: min(16, tx.shape[0])])
    va_ce, _, _ = model.forward_backward(vx, vy, compute_grads=False, loss_mask=vm)
    tokens, merges = bpe.to_gguf_fields()
    meta = {
        "general.name": "hwad",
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
        "ci.train_ce": round(float(tr_ce), 4),
        "ci.val_ce": round(float(va_ce), 4),
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
    }
    write_gguf(out_gguf, meta, model.params)
    sha = hashlib.sha256(out_gguf.read_bytes()).hexdigest()
    print(f"  [{name}] params={model.count_params():,} train_ce={tr_ce:.4f} val_ce={va_ce:.4f} ppl={math.exp(min(20, va_ce)):.1f} sha={sha[:16]}... ({elapsed:.1f}s)")
    return {
        "experiment": name,
        "gguf_path": str(out_gguf),
        "params": model.count_params(),
        "vocab_size": bpe.vocab_size,
        "max_seq_len": max_seq_len,
        "train_ce": round(float(tr_ce), 4),
        "val_ce": round(float(va_ce), 4),
        "val_ppl": round(float(math.exp(min(20, va_ce))), 2),
        "sha256": sha,
        "elapsed_seconds": round(elapsed, 2),
    }


def main():
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    full_pairs = CANONICAL_QA * 4 + GENERAL_QA * 2 + CODE_QA
    corpus_text = "\n".join(f"User: {q}\nAI: {a}\n" for q, a in (CANONICAL_QA + GENERAL_QA + CODE_QA))
    bpe_512 = PureBPE.train(corpus_text * 4, vocab_size=512, min_freq=2)
    bpe_1024 = PureBPE.train(corpus_text * 4, vocab_size=1024, min_freq=2)

    rows = [
        _train_tier("hwad-100k", CANONICAL_QA * 5 + GENERAL_QA * 2, VAL_QA, bpe_512, 3, 48, 4, 120, 96, 1000, 8, 8e-3, out_dir / "hwad-100k.gguf", 42),
        _train_tier("hwad-350k", full_pairs, VAL_QA, bpe_512, 4, 80, 4, 208, 96, 650, 8, 5e-3, out_dir / "hwad-350k.gguf", 42),
        _train_tier("hwad-1m", full_pairs, VAL_QA, bpe_1024, 4, 128, 4, 384, 128, 450, 8, 4e-3, out_dir / "hwad-1m.gguf", 42),
    ]
    Path("models/hwad_metrics.json").write_text(json.dumps({"brand": "hwad", "experiments": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
