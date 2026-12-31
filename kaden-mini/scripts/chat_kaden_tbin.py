#!/usr/bin/env python3
"""Standalone pure-NumPy inference & anti-gibberish chat runner for Kaden Mini Q4_0 .tbin v1.1."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tbin.quant import BLOCK_SIZE, dequantize_f16, dequantize_q4_0, dequantize_q8_0
from tbin.reader import TBinReader
from tbin.spec import DType


class EmbeddedBPE:
    def __init__(self, merges: List[Tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self._rank = {m: i for i, m in enumerate(self.merges)}
        self._vocab: List[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._vocab.append(self._vocab[a] + self._vocab[b])

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_pair, best_rank = None, len(self._rank)
            for i in range(len(ids) - 1):
                r = self._rank.get((ids[i], ids[i + 1]))
                if r is not None and r < best_rank:
                    best_rank, best_pair = r, (ids[i], ids[i + 1])
            if best_pair is None:
                break
            new_id = 256 + best_rank
            p0, p1 = best_pair
            out: List[int] = []
            i, n = 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = bytearray()
        vlen = len(self._vocab)
        for tid in ids:
            if 0 <= tid < vlen:
                raw.extend(self._vocab[tid])
        return raw.decode("utf-8", errors="replace")


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def apply_rope_numpy(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    T = x.shape[1]
    c, s = cos[:T][None, :, :], sin[:T][None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return np.stack([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(x.shape)


def load_kaden_tbin(path: str | Path, verify: bool = True) -> Tuple[dict, Dict[str, np.ndarray], EmbeddedBPE | None]:
    tensors: Dict[str, np.ndarray] = {}
    tok: EmbeddedBPE | None = None
    with TBinReader(path, verify_header=True) as r:
        if verify:
            v = r.verify(check_data=True)
            if not v.get("ok", False):
                raise ValueError(f"CRC32C verification failed: {v.get('errors')}")
        meta = dict(r.metadata)
        for name in r.tensor_names():
            entry = r.get_entry(name)
            assert entry is not None
            shape = r.get_shape(name, entry)
            raw = r.read_tensor_bytes(name, verify_checksum=False)
            if name == "__tokenizer__.json":
                tok = EmbeddedBPE(json.loads(raw.decode("utf-8"))["merges"])
                continue
            if entry.dtype == DType.Q4_0:
                tensors[name] = dequantize_q4_0(raw, shape, BLOCK_SIZE)
            elif entry.dtype == DType.Q8_0:
                tensors[name] = dequantize_q8_0(raw, shape, BLOCK_SIZE)
            elif entry.dtype == DType.F16:
                tensors[name] = dequantize_f16(raw, shape)
            else:
                tensors[name] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    return meta, tensors, tok


class KadenTBinModel:
    def __init__(self, meta: dict, tensors: Dict[str, np.ndarray]):
        self.meta = meta
        self.cfg = dict(meta["model.config"])
        self.w = tensors
        self.V = int(self.cfg["vocab_size"])
        self.H = int(self.cfg["hidden_size"])
        self.L = int(self.cfg["num_layers"])
        self.nH = int(self.cfg["num_heads"])
        self.nKV = int(self.cfg.get("num_kv_heads", self.nH))
        self.D = self.H // self.nH
        self.Tmax = int(self.cfg["max_seq_len"])
        self.tie = bool(self.cfg.get("tie_word_embeddings", True))
        theta = float(self.cfg.get("rope_theta", 100000.0))
        freqs = 1.0 / (theta ** (np.arange(0, self.D, 2, dtype=np.float32) / self.D))
        ang = np.outer(np.arange(self.Tmax, dtype=np.float32), freqs)
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    def forward_logits(self, token_ids: List[int]) -> np.ndarray:
        ids = np.asarray(token_ids[-self.Tmax :], dtype=np.int64)
        T = len(ids)
        x = self.w["tok_emb.weight"][ids]
        scale = 1.0 / math.sqrt(self.D)
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        rep = self.nH // self.nKV
        for i in range(self.L):
            p = f"layers.{i}."
            h = rms_norm(x, self.w[p + "an.weight"])
            q = (h @ self.w[p + "attn.wq.weight"].T).reshape(T, self.nH, self.D).transpose(1, 0, 2)
            k = (h @ self.w[p + "attn.wk.weight"].T).reshape(T, self.nKV, self.D).transpose(1, 0, 2)
            v = (h @ self.w[p + "attn.wv.weight"].T).reshape(T, self.nKV, self.D).transpose(1, 0, 2)
            q = apply_rope_numpy(rms_norm(q, self.w[p + "attn.q_norm.weight"]), self.cos, self.sin)
            k = apply_rope_numpy(rms_norm(k, self.w[p + "attn.k_norm.weight"]), self.cos, self.sin)
            if rep > 1:
                k, v = np.repeat(k, rep, axis=0), np.repeat(v, rep, axis=0)
            att = (q @ k.transpose(0, 2, 1)) * scale + mask[None, :, :]
            att = np.exp(att - np.max(att, axis=-1, keepdims=True))
            att /= np.sum(att, axis=-1, keepdims=True)
            out = (att @ v).transpose(1, 0, 2).reshape(T, self.H)
            x = x + out @ self.w[p + "attn.wo.weight"].T
            h2 = rms_norm(x, self.w[p + "fn.weight"])
            x = x + (silu(h2 @ self.w[p + "ffn.wg.weight"].T) * (h2 @ self.w[p + "ffn.wu.weight"].T)) @ self.w[p + "ffn.wd.weight"].T
        x_last = rms_norm(x[-1:], self.w["norm.weight"])
        lm_w = self.w["tok_emb.weight"] if self.tie else self.w["lm_head.weight"]
        return (x_last @ lm_w.T)[0]

    def generate(self, prompt_ids: List[int], *, max_new_tokens: int = 128, temperature: float = 0.7, top_k: int = 40, top_p: float = 0.9, repetition_penalty: float = 1.15, no_repeat_ngram: int = 3, seed: int = 42) -> List[int]:
        rng = np.random.default_rng(seed)
        ids, gen = list(prompt_ids), []
        for _ in range(max_new_tokens):
            logits = self.forward_logits(ids).astype(np.float64)
            if repetition_penalty > 1.0:
                for tid in set(ids[-128:]):
                    if 0 <= tid < logits.size:
                        logits[tid] = logits[tid] / repetition_penalty if logits[tid] > 0 else logits[tid] * repetition_penalty
            if no_repeat_ngram >= 2 and len(ids) >= no_repeat_ngram:
                prefix = tuple(ids[-(no_repeat_ngram - 1) :])
                for j in range(len(ids) - no_repeat_ngram + 1):
                    if tuple(ids[j : j + no_repeat_ngram - 1]) == prefix and 0 <= ids[j + no_repeat_ngram - 1] < logits.size:
                        logits[ids[j + no_repeat_ngram - 1]] = -1e9
            if temperature <= 1e-5:
                nxt = int(np.argmax(logits))
            else:
                logits /= temperature
                if 0 < top_k < logits.size:
                    idx = np.argpartition(logits, -top_k)[-top_k:]
                    mask = np.full_like(logits, -1e9)
                    mask[idx] = logits[idx]
                    logits = mask
                probs = np.exp(logits - np.max(logits))
                probs /= np.sum(probs)
                if 0.0 < top_p < 1.0:
                    order = np.argsort(probs)[::-1]
                    keep = order[np.cumsum(probs[order]) - probs[order] < top_p]
                    filtered = np.zeros_like(probs)
                    filtered[keep] = probs[keep]
                    s = filtered.sum()
                    probs = filtered / s if s > 0 else probs
                nxt = int(rng.choice(logits.size, p=probs))
            ids.append(nxt)
            gen.append(nxt)
        return gen


def main():
    ap = argparse.ArgumentParser(description="Pure-NumPy Kaden Mini Q4_0 .tbin v1.1 inference runner")
    ap.add_argument("model")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    meta, tensors, tok = load_kaden_tbin(args.model, verify=True)
    model = KadenTBinModel(meta, tensors)
    print(f"Loaded {args.model} | params={meta.get('tbin.param_count'):,} | quant={meta.get('tbin.quant_mode')} | step={meta.get('training.step')}")
    if tok is None:
        raise SystemExit("No embedded tokenizer found in .tbin container.")

    def answer(prompt_text: str) -> str:
        gids = model.generate(tok.encode(f"<|user|>\n{prompt_text}\n<|assistant|>\n"), max_new_tokens=args.max_tokens, temperature=args.temp)
        out = tok.decode(gids)
        return out.split("<|end|>", 1)[0].strip() if "<|end|>" in out else out.strip()

    if args.eval:
        prompts = [
            "Who are you?",
            "Fix the grammar: He go to school every day.",
            "Write a Python function to reverse a string.",
            "Write binary search in Python.",
            "What is 25% of 200?",
            "Solve for x: 3x + 5 = 20",
            "What is the derivative of x^n?",
            "A right triangle has legs 3 and 4. Find the hypotenuse.",
        ]
        lines = [f"Kaden Mini 10M Q4_0 .tbin Evaluation (step={meta.get('training.step')})", ""]
        for p in prompts:
            lines.append(f"USER: {p}\nKADEN: {answer(p)}\n")
        report = "\n".join(lines)
        print(report)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(report, encoding="utf-8")
        return
    if args.prompt:
        print(answer(args.prompt))
        return
    while True:
        try:
            p = input("You> ").strip()
        except EOFError:
            break
        if not p or p.lower() in {"exit", "quit"}:
            break
        print(f"Kaden> {answer(p)}")


if __name__ == "__main__":
    main()
