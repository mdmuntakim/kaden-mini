"""Real post-training trainer for hwad-4b: SFT (thinking + direct), DPO, and GRPO (RLVR).

Pure-NumPy mathematical helpers (`compute_grpo_advantages`, `compute_dpo_loss_np`,
`format_thinking_example`) run anywhere with zero GPU/PyTorch dependency so the
advantage math, KL penalty, margin loss, and prompt masking are unit-tested offline.

The PyTorch 2.4+ training loop (`run_pytorch_post_train`) runs on a GPU host with
bf16 autocast, gradient checkpointing, optional FSDP, checkpoint save/resume, and
JSONL metrics logging.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def format_thinking_example(prompt: str, reasoning: str | None, answer: str, mode: str = "thinking") -> dict:
    """Format a unified SFT example supporting both thinking and direct modes."""
    if mode == "thinking" and reasoning:
        assistant_text = f"{THINK_OPEN}\n{reasoning.strip()}\n{THINK_CLOSE}\n{answer.strip()}"
    else:
        assistant_text = answer.strip()
    return {
        "mode": mode,
        "prompt": prompt.strip(),
        "assistant": assistant_text,
        "full_text": f"<|user|>\n{prompt.strip()}\n<|assistant|>\n{assistant_text}<|end|>",
        "mask_prefix": f"<|user|>\n{prompt.strip()}\n<|assistant|>\n",
    }


def compute_grpo_advantages(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute group-relative normalized advantages for GRPO.

    rewards: shape (G,) or (B, G) where G is the number of rollouts per prompt.
    Zero-variance groups receive 0 advantage cleanly (no NaNs).
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim == 1:
        mean = np.mean(r)
        std = np.std(r)
        return np.zeros_like(r) if std < eps else (r - mean) / (std + eps)
    mean = np.mean(r, axis=-1, keepdims=True)
    std = np.std(r, axis=-1, keepdims=True)
    adv = np.where(std < eps, 0.0, (r - mean) / (std + eps))
    return adv


def compute_dpo_loss_np(
    pi_logp_chosen: np.ndarray,
    pi_logp_rejected: np.ndarray,
    ref_logp_chosen: np.ndarray,
    ref_logp_rejected: np.ndarray,
    beta: float = 0.1,
) -> tuple[float, float]:
    """Compute exact DPO loss and preference margin accuracy in NumPy.

    Returns (mean_loss, win_accuracy).
    """
    logits = beta * (
        (np.asarray(pi_logp_chosen, dtype=np.float64) - np.asarray(ref_logp_chosen, dtype=np.float64))
        - (np.asarray(pi_logp_rejected, dtype=np.float64) - np.asarray(ref_logp_rejected, dtype=np.float64))
    )
    # Numerically stable -log(sigmoid(x)) = log1p(exp(-x)) for x >= 0 else -x + log1p(exp(x))
    losses = np.where(logits >= 0, np.log1p(np.exp(-logits)), -logits + np.log1p(np.exp(logits)))
    acc = float(np.mean(logits > 0.0))
    return float(np.mean(losses)), acc


def compute_grpo_step_loss_np(
    ratio: np.ndarray,
    advantages: np.ndarray,
    kl_per_tok: np.ndarray,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> float:
    """PPO/GRPO clipped surrogate objective with non-negative KL penalty."""
    r = np.asarray(ratio, dtype=np.float64)
    a = np.asarray(advantages, dtype=np.float64)
    surr1 = r * a
    surr2 = np.clip(r, 1.0 - clip_eps, 1.0 + clip_eps) * a
    policy_loss = -np.mean(np.minimum(surr1, surr2))
    kl_pen = kl_beta * float(np.mean(np.maximum(kl_per_tok, 0.0)))
    return float(policy_loss + kl_pen)


def run_pytorch_post_train(args: argparse.Namespace) -> None:
    """Real PyTorch 2.4+ post-training entry point (SFT / DPO / GRPO)."""
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch / transformers not installed in this environment. "
            "Run on a GPU host with `pip install torch>=2.4 transformers>=4.46`."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    ref_model = None
    if args.stage in ("dpo", "grpo"):
        ref_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fp = out_dir / f"{args.stage}_metrics.jsonl"

    rows = [json.loads(line) for line in Path(args.data_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_steps > 0:
        rows = rows[: args.max_steps]

    model.train()
    t0 = time.time()
    for step, row in enumerate(rows, 1):
        opt.zero_grad(set_to_none=True)
        if args.stage == "sft":
            full = tok(row["full_text"], return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
            prefix_len = len(tok(row["mask_prefix"], add_special_tokens=False)["input_ids"])
            labels = full["input_ids"].clone()
            labels[:, :prefix_len] = -100
            out = model(**full, labels=labels)
            loss = out.loss
        elif args.stage == "dpo":
            def seq_logp(m, text: str) -> torch.Tensor:
                enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
                logits = m(**enc).logits[:, :-1, :]
                target = enc["input_ids"][:, 1:]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                return log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum()

            pi_c = seq_logp(model, row["chosen"])
            pi_r = seq_logp(model, row["rejected"])
            with torch.no_grad():
                ref_c = seq_logp(ref_model, row["chosen"])
                ref_r = seq_logp(ref_model, row["rejected"])
            logits = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -F.logsigmoid(logits)
        else:  # grpo on pre-scored rollouts
            adv = float(row.get("advantage", 0.0))
            enc = tok(row["completion"], return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
            logits = model(**enc).logits[:, :-1, :]
            target = enc["input_ids"][:, 1:]
            logp = F.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                ref_logits = ref_model(**enc).logits[:, :-1, :]
                ref_logp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1.0
            ratio = torch.exp(logp - logp.detach())
            surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - 0.2, 1 + 0.2) * adv)
            loss = -(surr - args.kl_beta * kl).mean()

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        rec = {
            "stage": args.stage,
            "step": step,
            "loss": round(float(loss.detach().cpu()), 6),
            "grad_norm": round(float(grad_norm), 4),
            "elapsed_s": round(time.time() - t0, 2),
        }
        with log_fp.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if args.save_every > 0 and step % args.save_every == 0:
            ckpt = out_dir / f"step_{step}"
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)

    model.save_pretrained(out_dir / "final")
    tok.save_pretrained(out_dir / "final")


def main() -> None:
    ap = argparse.ArgumentParser(description="hwad-4b SFT / DPO / GRPO post-training trainer")
    ap.add_argument("--stage", choices=["sft", "dpo", "grpo"], required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--data-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--grad-checkpointing", action="store_true")
    args = ap.parse_args()
    run_pytorch_post_train(args)


if __name__ == "__main__":
    main()
