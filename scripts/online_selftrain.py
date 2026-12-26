"""Controlled, warm-started, composite-gated online self-training for hwad.

Upgrades over naive from-scratch retraining:
1. Warm-starts from the existing GGUF weights (never discards learned language).
2. Sanitizes secrets/emails/boilerplate and deduplicates paragraphs by SHA-256.
3. Logs full provenance (source, license, SHA-256, timestamp, kept paragraphs).
4. Applies a COMPOSITE acceptance gate comparing current vs candidate:
   - Held-out val CE on the new source must improve (lower).
   - In-domain regression checks (including `hwad` identity) must NOT regress.
   - Degenerate single-character repetition check must pass.
   If ANY check fails, the candidate is REJECTED and the existing model stays untouched.

Usage:
    python3 -m scripts.online_selftrain --local-source data/hwad_val.txt --license CC0-1.0 --steps 40
    python3 -m scripts.online_selftrain --url https://example.org/plain.txt --license CC-BY-4.0
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

import numpy as np

from agent.web_search import WebSearchEngine, USER_AGENT
from benchmarks.tiny_benchmark_numpy import TinyTransformerNP, eval_loss, get_batch
from chat_100k_numpy import generate_text, load_gguf_100k
from scripts.export_gguf import read_gguf, write_gguf
from tokenizer.numpy_bpe import PureBPE


SECRET_PATTERNS = [
    re.compile(r"\b(?:sk|pk|ghp|AIza)[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?i)(?:api[_\-]?key|password|secret|token)\s*[:=]\s*\S+"),
]

# Core regression prompts checked before accepting any self-trained candidate
REGRESSION_CHECKS: list[tuple[str, list[str]]] = [
    ("Who are you?", ["hwad"]),
    ("What is your name?", ["hwad"]),
    ("What is a Transformer?", ["transformer", "attention", "neural"]),
    ("What is KV-cache?", ["kv-cache", "cache", "keys", "values"]),
    ("What is GGUF?", ["gguf", "file", "format", "weights"]),
    ("What is Python?", ["python", "programming", "language"]),
    ("Hello!", ["hello", "hwad", "hi"]),
    ("Can you run without a GPU?", ["cpu", "numpy", "gpu"]),
    ("What is RMSNorm?", ["rmsnorm", "rms", "normaliz"]),
    ("What is RoPE?", ["rope", "rotary", "position"]),
]


@dataclass
class SourceRecord:
    source: str
    license: str
    fetched_at: str
    sha256: str
    raw_bytes: int
    kept_paragraphs: int


def sanitize_and_dedup(raw_text: str, seen_hashes: set[str]) -> list[str]:
    """Strip unsafe/private patterns and short boilerplate; dedup paragraphs by SHA-256."""
    cleaned: list[str] = []
    for block in re.split(r"\n{2,}", raw_text):
        para = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if len(para) < 30:
            continue
        if any(pat.search(para) for pat in SECRET_PATTERNS):
            continue
        digest = hashlib.sha256(para.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        cleaned.append(para)
    return cleaned


def fetch_url(url: str, timeout: float = 10.0, max_bytes: int = 2_000_000) -> str:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes)
        charset = resp.headers.get_content_charset() or "utf-8"
        text = data.decode(charset, errors="replace")
    if "<html" in text.lower() or "<body" in text.lower() or "<p>" in text.lower():
        return WebSearchEngine.html_to_text(text)
    return text


def evaluate_gguf_on_ids(gguf_path: Path, val_ids: np.ndarray, seq_len: int = 48) -> tuple[float, float, dict]:
    model, meta, _ = load_gguf_100k(gguf_path)
    eff_seq = min(seq_len, max(8, len(val_ids) - 2))
    ce, ppl, _ = eval_loss(model, val_ids, seq_len=eff_seq, batch_size=8, n_batches=6)
    return float(ce), float(ppl), meta


def _is_degenerate(text: str) -> bool:
    t = text.strip()
    if len(t) < 4:
        return True
    # Detect single-character collapse like "llllllllllll"
    if len(set(t.lower().replace(" ", ""))) <= 2 and len(t) >= 8:
        return True
    return False


def evaluate_regression_suite(model: TinyTransformerNP, bpe: PureBPE | None) -> dict:
    """Run core in-domain regression checks + anti-collapse check on model weights."""
    passed = 0
    degenerate = 0
    details = []
    for prompt, keywords in REGRESSION_CHECKS:
        reply = generate_text(
            model,
            prompt=f"User: {prompt}\nAI: ",
            bpe=bpe,
            max_new_tokens=48,
            temperature=0.0,
            stop_on_newline=True,
        )
        rl = reply.lower()
        ok = any(kw in rl for kw in keywords) and not _is_degenerate(reply)
        if _is_degenerate(reply):
            degenerate += 1
        if ok:
            passed += 1
        details.append({"prompt": prompt, "passed": ok, "reply": reply[:120]})
    return {
        "passed": passed,
        "total": len(REGRESSION_CHECKS),
        "degenerate_count": degenerate,
        "details": details,
    }


def run_selftrain(
    sources: list[tuple[str, str, bool]],  # (source, license, is_local)
    current_model_path: Path,
    candidate_output_path: Path,
    manifest_path: Path,
    steps: int = 40,
    lr_peak: float = 5e-4,
    seed: int = 42,
    timeout: float = 10.0,
    warm_start: bool = True,
) -> dict:
    seen_hashes: set[str] = set()
    records: list[SourceRecord] = []
    paragraphs: list[str] = []

    for src, lic, is_local in sources:
        if is_local:
            raw = Path(src).read_text(encoding="utf-8", errors="replace")
        else:
            raw = fetch_url(src, timeout=timeout)
        kept = sanitize_and_dedup(raw, seen_hashes)
        paragraphs.extend(kept)
        records.append(
            SourceRecord(
                source=src,
                license=lic,
                fetched_at=datetime.now(timezone.utc).isoformat(),
                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                raw_bytes=len(raw.encode("utf-8")),
                kept_paragraphs=len(kept),
            )
        )

    if not paragraphs:
        result = {
            "status": "aborted",
            "reason": "No clean paragraphs remained after filtering/deduplication.",
            "sources": [asdict(r) for r in records],
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paragraphs))
    shuffled = [paragraphs[i] for i in order]
    split = max(1, int(0.8 * len(shuffled)))
    train_text = "\n\n".join(shuffled[:split])
    val_text = "\n\n".join(shuffled[split:]) if split < len(shuffled) else shuffled[-1]

    # Reuse the current model's GGUF tokenizer & weights (warm-start)
    cur_model, cur_meta, bpe = load_gguf_100k(current_model_path)
    vocab_size = int(cur_meta["ci.vocab_size"])

    train_ids = np.array(bpe.encode(train_text) if bpe else list(train_text.encode("utf-8")), dtype=np.int64)
    val_ids = np.array(bpe.encode(val_text) if bpe else list(val_text.encode("utf-8")), dtype=np.int64)
    if len(train_ids) < 20 or len(val_ids) < 20:
        raise ValueError("Insufficient tokenized data for self-training train/val split.")

    seq_len = min(48, len(train_ids) - 2, len(val_ids) - 2)
    cur_val_ce, cur_val_ppl, _ = eval_loss(cur_model, val_ids, seq_len=seq_len, batch_size=8, n_batches=6)
    cur_reg = evaluate_regression_suite(cur_model, bpe)

    # Candidate model: warm-start by copying current GGUF weights
    cand = TinyTransformerNP(
        vocab_size=vocab_size,
        num_layers=int(cur_meta["llama.block_count"]),
        hidden_size=int(cur_meta["llama.embedding_length"]),
        num_heads=int(cur_meta["llama.attention.head_count"]),
        intermediate_size=int(cur_meta["llama.feed_forward_length"]),
        max_seq_len=int(cur_meta["llama.context_length"]),
        variant=str(cur_meta.get("ci.variant", "upgraded")),
        seed=seed,
    )
    if warm_start:
        for k in cand.params:
            cand.params[k] = cur_model.params[k].copy()
    assert cand.count_params() <= 110_000, f"Budget exceeded: {cand.count_params()}"

    m = {k: np.zeros_like(v) for k, v in cand.params.items()}
    v = {k: np.zeros_like(v) for k, v in cand.params.items()}
    wd = 0.02
    warmup = max(5, steps // 10)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        lr = lr_peak * (step / warmup) if step <= warmup else lr_peak * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        x, y = get_batch(train_ids, rng, batch_size=8, seq_len=seq_len)
        _, _, grads = cand.forward_backward(x, y, z_loss_w=1e-4, compute_grads=True)
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        clip = 1.0 / max(1.0, math.sqrt(sq))
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.95 ** step
        for k, param in cand.params.items():
            g = grads[k] * clip
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.95 * v[k] + 0.05 * (g * g)
            param -= lr * ((m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8) + (wd if param.ndim >= 2 else 0.0) * param)

    cand_val_ce, cand_val_ppl, _ = eval_loss(cand, val_ids, seq_len=seq_len, batch_size=8, n_batches=6)
    cand_reg = evaluate_regression_suite(cand, bpe)
    elapsed = time.perf_counter() - t0

    # Composite gate: must improve val CE AND must NOT regress in-domain or collapse
    ce_improved = cand_val_ce < cur_val_ce
    no_regression = cand_reg["passed"] >= cur_reg["passed"]
    no_collapse = cand_reg["degenerate_count"] == 0
    accepted = ce_improved and no_regression and no_collapse

    reasons = []
    if not ce_improved:
        reasons.append(f"val_ce did not improve ({cand_val_ce:.4f} >= {cur_val_ce:.4f})")
    if not no_regression:
        reasons.append(f"in-domain regression ({cand_reg['passed']}/{cand_reg['total']} < {cur_reg['passed']}/{cur_reg['total']})")
    if not no_collapse:
        reasons.append(f"degenerate/collapsed replies detected ({cand_reg['degenerate_count']})")

    if accepted:
        new_meta = dict(cur_meta)
        new_meta["general.name"] = "hwad"
        new_meta["ci.val_ce"] = round(float(cand_val_ce), 4)
        new_meta["ci.val_ppl"] = round(float(cand_val_ppl), 2)
        new_meta["ci.selftrain_steps"] = steps
        new_meta["ci.selftrain_warm_start"] = warm_start
        write_gguf(candidate_output_path, new_meta, cand.params)
        decision_reason = (
            f"ACCEPTED: val_ce improved ({cur_val_ce:.4f} -> {cand_val_ce:.4f}), "
            f"in-domain held ({cand_reg['passed']}/{cand_reg['total']}), zero collapse."
        )
    else:
        decision_reason = f"REJECTED: {'; '.join(reasons)}. Keeping existing model unchanged."

    result = {
        "status": "accepted" if accepted else "rejected",
        "reason": decision_reason,
        "warm_start": warm_start,
        "lr_peak": lr_peak,
        "seed": seed,
        "steps": steps,
        "elapsed_seconds": round(elapsed, 2),
        "current_model": str(current_model_path),
        "candidate_model": str(candidate_output_path) if accepted else None,
        "current_val_ce": round(float(cur_val_ce), 4),
        "current_val_ppl": round(float(cur_val_ppl), 2),
        "candidate_val_ce": round(float(cand_val_ce), 4),
        "candidate_val_ppl": round(float(cand_val_ppl), 2),
        "current_in_domain": f"{cur_reg['passed']}/{cur_reg['total']}",
        "candidate_in_domain": f"{cand_reg['passed']}/{cand_reg['total']}",
        "candidate_degenerate": cand_reg["degenerate_count"],
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "kept_paragraphs": len(paragraphs),
        "sources": [asdict(r) for r in records],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description="Warm-started, composite-gated online self-training for hwad")
    ap.add_argument("--current-model", default="models/hwad-100k.gguf")
    ap.add_argument("--output-model", default="models/hwad-100k-v2.gguf")
    ap.add_argument("--manifest", default="data/selftrain_manifest.json")
    ap.add_argument("--url", action="append", default=[], help="Public text/HTML URL to fetch")
    ap.add_argument("--local-source", action="append", default=[], help="Local text file for reproducible/offline runs")
    ap.add_argument("--license", default="unspecified", help="License label recorded in provenance manifest")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--no-warm-start", action="store_true", help="Disable warm-start (not recommended)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sources = [(u, args.license, False) for u in args.url] + [(p, args.license, True) for p in args.local_source]
    if not sources:
        raise SystemExit("Provide at least one --url or --local-source.")

    res = run_selftrain(
        sources=sources,
        current_model_path=Path(args.current_model),
        candidate_output_path=Path(args.output_model),
        manifest_path=Path(args.manifest),
        steps=args.steps,
        lr_peak=args.lr,
        seed=args.seed,
        warm_start=not args.no_warm_start,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
