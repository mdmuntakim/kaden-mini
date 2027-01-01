#!/usr/bin/env python3
"""Fast masked-loss Instruction SFT trainer for Kaden Mini 10M (PyTorch).

Key upgrades over unmasked pretraining:
  1. Masked loss (`ignore_index=-100` on prompt tokens) — 100% of gradient goes to
     answering the user's question and stopping cleanly at `<|end|>`.
  2. Real PyTorch CPU speedups:
     - Fused `F.rms_norm` (PyTorch 2.4+)
     - Native `enable_gqa=True` in SDPA (zero `repeat_interleave` copies)
     - `foreach=True` vectorized AdamW on CPU (`fused=True` on CUDA)
     - No wasteful 128 MB `logsumexp` z-loss tensor on CPU (`--z-loss-w 0` default)
     - Pre-computed contiguous padded batches (zero per-step Python sampling)
  3. Starts from an existing trained checkpoint (`--init-ckpt`) — no training from scratch.
  4. Saves `best.pt` strictly at the lowest held-out `val_loss` (prevents overfitting!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FastRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _precompute_rope(seq_len: int, head_dim: int, theta: float = 100000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    ang = torch.outer(t, freqs)
    return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class _FastGQAttention(nn.Module):
    def __init__(self, H: int, nH: int, nKV: int):
        super().__init__()
        self.nH = nH
        self.nKV = nKV
        self.D = H // nH
        self.wq = nn.Linear(H, nH * self.D, bias=False)
        self.wk = nn.Linear(H, nKV * self.D, bias=False)
        self.wv = nn.Linear(H, nKV * self.D, bias=False)
        self.wo = nn.Linear(nH * self.D, H, bias=False)
        self.q_norm = _FastRMSNorm(self.D)
        self.k_norm = _FastRMSNorm(self.D)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.nH, self.D).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nKV, self.D).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nKV, self.D).transpose(1, 2)
        q = _apply_rope(self.q_norm(q), cos, sin)
        k = _apply_rope(self.k_norm(k), cos, sin)
        if self.nKV != self.nH:
            try:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            except TypeError:
                rep = self.nH // self.nKV
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, -1))


class _FastSwiGLU(nn.Module):
    def __init__(self, H: int, I: int):
        super().__init__()
        self.wg = nn.Linear(H, I, bias=False)
        self.wu = nn.Linear(H, I, bias=False)
        self.wd = nn.Linear(I, H, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wd(F.silu(self.wg(x)) * self.wu(x))


class _FastBlock(nn.Module):
    def __init__(self, H: int, nH: int, nKV: int, I: int):
        super().__init__()
        self.an = _FastRMSNorm(H)
        self.attn = _FastGQAttention(H, nH, nKV)
        self.fn = _FastRMSNorm(H)
        self.ffn = _FastSwiGLU(H, I)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.an(x), cos, sin)
        x = x + self.ffn(self.fn(x))
        return x


class FastHwadLM(nn.Module):
    """Exact state_dict-compatible fast PyTorch HwadLM."""

    def __init__(self, c: dict):
        super().__init__()
        V = int(c["vocab_size"])
        H = int(c["hidden_size"])
        L = int(c["num_layers"])
        nH = int(c["num_heads"])
        nKV = int(c.get("num_kv_heads", nH))
        I = int(c["intermediate_size"])
        T = int(c["max_seq_len"])
        self.tie = bool(c.get("tie_word_embeddings", True))
        self.tok_emb = nn.Embedding(V, H)
        self.layers = nn.ModuleList([_FastBlock(H, nH, nKV, I) for _ in range(L)])
        self.norm = _FastRMSNorm(H)
        self.lm_head = None if self.tie else nn.Linear(H, V, bias=False)
        cos, sin = _precompute_rope(T, H // nH, theta=float(c.get("rope_theta", 100000.0)))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        return F.linear(x, self.tok_emb.weight) if self.tie else self.lm_head(x)


class SimpleBPE:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.merges = [tuple(m) for m in data["merges"]]
        self._rank = {m: i for i, m in enumerate(self.merges)}

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        rank = self._rank
        max_rank = len(rank)
        while len(ids) >= 2:
            best_pair = None
            best_rank = max_rank
            prev = ids[0]
            for nxt in ids[1:]:
                r = rank.get((prev, nxt))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (prev, nxt)
                prev = nxt
            if best_pair is None:
                break
            new_id = 256 + best_rank
            p0, p1 = best_pair
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids


def _load_sft_tensors(jsonl_path: Path, tok: SimpleBPE, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    xs_list: List[List[int]] = []
    ys_list: List[List[int]] = []
    for r in rows:
        p_ids = tok.encode(f"User: {r['question']}\nAI: ")
        a_ids = tok.encode(f"{r['answer']}\n<|end|>")
        full = (p_ids + a_ids)[: max_len + 1]
        if len(full) < 4:
            continue
        x = full[:-1]
        y = full[1:]
        # Mask prompt tokens (predict starting right at first token of answer!)
        mask_n = max(0, len(p_ids) - 1)
        for i in range(min(mask_n, len(y))):
            y[i] = -100
        xs_list.append(x)
        ys_list.append(y)
    seq_len = min(max_len, max(len(x) for x in xs_list))
    N = len(xs_list)
    X = torch.zeros((N, seq_len), dtype=torch.long)
    Y = torch.full((N, seq_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs_list, ys_list)):
        L = min(len(x), seq_len)
        X[i, :L] = torch.tensor(x[:L], dtype=torch.long)
        Y[i, :L] = torch.tensor(y[:L], dtype=torch.long)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--out-dir", default="checkpoints/kaden-10m-sft")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = dict(ck["cfg"])
    model = FastHwadLM(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)

    tok = SimpleBPE(Path(args.tokenizer))
    X_tr, Y_tr = _load_sft_tensors(Path(args.train_jsonl), tok, args.seq_len)
    X_va, Y_va = _load_sft_tensors(Path(args.val_jsonl), tok, args.seq_len)
    print(f"Loaded SFT tensors: train={tuple(X_tr.shape)} val={tuple(X_va.shape)} device={device} threads={torch.get_num_threads()}", flush=True)

    # Save exact state_dict compatibility
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        foreach=(device.type == "cpu"),
        fused=(device.type == "cuda"),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_metrics.jsonl"
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    def eval_val() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, X_va.size(0), args.batch_size):
                vx = X_va[i : i + args.batch_size].to(device)
                vy = Y_va[i : i + args.batch_size].to(device)
                logits = model(vx)
                l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), vy.reshape(-1), ignore_index=-100)
                if torch.isfinite(l):
                    losses.append(float(l.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    init_val = eval_val()
    best_val = init_val
    best_step = 0
    print(json.dumps({"event": "sft_start", "init_step": int(ck.get("step", 0)), "init_val_loss": round(init_val, 4), "init_val_ppl": round(math.exp(min(20.0, init_val)), 2)}), flush=True)

    N_tr = X_tr.size(0)
    t0 = time.perf_counter()
    toks_processed = 0
    model.train()
    for step in range(1, args.max_steps + 1):
        # Cosine LR with warmup
        if step <= args.warmup:
            lr = args.lr * (step / max(1, args.warmup))
        else:
            prog = (step - args.warmup) / max(1, args.max_steps - args.warmup)
            lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_tr, (args.batch_size,))
        xb = X_tr[idx].to(device)
        yb = Y_tr[idx].to(device)
        toks_processed += int(xb.numel())

        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0 or step == args.max_steps:
            dt = max(1e-6, time.perf_counter() - t0)
            rec: Dict[str, object] = {
                "step": step,
                "loss": round(float(loss.item()), 4),
                "ppl": round(math.exp(min(20.0, float(loss.item()))), 2),
                "lr": round(lr, 8),
                "tok_per_s": round(toks_processed / dt, 1),
                "steps_per_s": round(step / dt, 2),
            }
            if step % args.eval_every == 0 or step == args.max_steps:
                vloss = eval_val()
                rec["val_loss"] = round(vloss, 4)
                rec["val_ppl"] = round(math.exp(min(20.0, vloss)), 2)
                if vloss < best_val:
                    best_val = vloss
                    best_step = step
                    torch.save({"step": step, "model": model.state_dict(), "cfg": cfg, "val_loss": vloss}, best_path)
                    rec["saved_best"] = True
            print(json.dumps(rec), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    torch.save({"step": args.max_steps, "model": model.state_dict(), "cfg": cfg, "best_step": best_step, "best_val_loss": best_val}, last_path)
    if not best_path.exists():
        torch.save({"step": args.max_steps, "model": model.state_dict(), "cfg": cfg, "val_loss": best_val}, best_path)
    dt_total = time.perf_counter() - t0
    summary = {
        "event": "sft_done",
        "elapsed_s": round(dt_total, 2),
        "avg_tok_per_s": round(toks_processed / max(dt_total, 1e-6), 1),
        "avg_steps_per_s": round(args.max_steps / max(dt_total, 1e-6), 2),
        "init_val_loss": round(init_val, 4),
        "best_step": best_step,
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(min(20.0, best_val)), 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
