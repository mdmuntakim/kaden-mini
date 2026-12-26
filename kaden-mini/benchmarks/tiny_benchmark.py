"""PyTorch benchmark for tiny ~100K and ~1M models + KV-cache speedup test.

Run on GPU or CPU when PyTorch is installed:
    python -m benchmarks.tiny_benchmark --size 100k --steps 300
    python -m benchmarks.tiny_benchmark --size 1m --steps 300
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import torch
from model import ModelConfig, CodeIntelligenceModel
from train import lr_schedule


def load_byte_corpus(root: Path) -> torch.Tensor:
    parts = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    raw = "\n\n".join(parts).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.long)


def sample_batch(data: torch.Tensor, batch_size: int, seq_len: int, device):
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[s : s + seq_len] for s in starts]).to(device)
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate(model, val_data, batch_size, seq_len, device, n_batches=10):
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = sample_batch(val_data, batch_size, seq_len, device)
        out = model(x, labels=y)
        total += float(out["loss"].item())
    model.train()
    avg = total / n_batches
    return avg, math.exp(min(20.0, avg))


def train_and_eval(name, cfg: ModelConfig, train_data, val_data, steps, batch_size, seq_len, lr, schedule, device):
    torch.manual_seed(1337)
    model = CodeIntelligenceModel(cfg).to(device)
    groups = model.get_optimizer_param_groups(0.05) if cfg.qk_norm else model.parameters()
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    t0 = time.perf_counter()
    for step in range(steps):
        cur_lr = lr_schedule(step, max(10, steps // 10), steps, lr, lr * 0.1, schedule=schedule)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = sample_batch(train_data, batch_size, seq_len, device)
        loss = model(x, labels=y)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    val_loss, val_ppl = evaluate(model, val_data, batch_size, seq_len, device)
    tok_s = (steps * batch_size * seq_len) / max(1e-6, dt)
    print(f"{name:16s} | params={model.count_parameters():9,d} | val_loss={val_loss:.4f} | ppl={val_ppl:6.2f} | tok/s={tok_s:,.0f}")
    return model, val_loss, val_ppl


def bench_kv_cache(model, device):
    prompt = torch.randint(0, model.config.vocab_size, (1, 32), device=device)
    t0 = time.perf_counter()
    model.generate(prompt, max_new_tokens=64, temperature=0.0, use_kv_cache=False)
    t_nocache = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.generate(prompt, max_new_tokens=64, temperature=0.0, use_kv_cache=True)
    t_cache = time.perf_counter() - t0
    print(f"\nKV-cache decode speedup: {t_nocache / max(1e-6, t_cache):.2f}x "
          f"(no-cache={t_nocache*1000:.1f}ms vs cache={t_cache*1000:.1f}ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["100k", "1m"], default="100k")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data = load_byte_corpus(Path(__file__).resolve().parent.parent)
    split = int(len(data) * 0.85)
    train_data, val_data = data[:split], data[split:]

    if args.size == "100k":
        cfg_base = ModelConfig.tiny_100k(upgraded=False, vocab_size=256)
        cfg_upg = ModelConfig.tiny_100k(upgraded=True, vocab_size=256)
        lr_base, lr_upg = 2e-3, 5e-3
    else:
        cfg_base = ModelConfig.tiny_1m(upgraded=False, vocab_size=256)
        cfg_upg = ModelConfig.tiny_1m(upgraded=True, vocab_size=256)
        lr_base, lr_upg = 1e-3, 3e-3

    print(f"=== PyTorch Tiny Benchmark ({args.size}) on {device} ===")
    _, _, ppl_base = train_and_eval("baseline", cfg_base, train_data, val_data, args.steps, args.batch_size, args.seq_len, lr_base, "cosine", device)
    model_upg, _, ppl_upg = train_and_eval("upgraded-v2", cfg_upg, train_data, val_data, args.steps, args.batch_size, args.seq_len, lr_upg, "wsd", device)
    print(f"Perplexity improvement: {ppl_base / max(1e-9, ppl_upg):.2f}x")
    bench_kv_cache(model_upg, device)


if __name__ == "__main__":
    main()
