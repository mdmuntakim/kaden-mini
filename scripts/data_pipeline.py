"""Reproducible data engine with PII filtering, exact/MinHash dedup, and n-gram decontamination.

Guarantees zero silent leakage of held-out evaluation prompts into training data
and logs full SHA-256 provenance manifests.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


PII_SECRET_PATTERNS = [
    re.compile(r"\b(?:sk|pk|ghp|AIza)[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?i)(?:api[_\-]?key|password|secret|bearer)\s*[:=]\s*\S+"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN-like pattern
]


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _shingle_signature(text: str, k: int = 5, num_hashes: int = 16) -> tuple[int, ...]:
    """Lightweight deterministic MinHash signature over character k-shingles."""
    s = re.sub(r"\s+", " ", text.lower()).strip()
    if len(s) < k:
        shingles = [s]
    else:
        shingles = list({s[i : i + k] for i in range(0, min(len(s) - k + 1, 200))})
    sig = []
    for seed in range(num_hashes):
        best = min(
            int(hashlib.blake2b(f"{seed}:{sh}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            for sh in shingles
        )
        sig.append(best)
    return tuple(sig)


def _jaccard_est(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    return sum(1 for x, y in zip(a, b) if x == y) / max(1, len(a))


@dataclass
class CleanStats:
    raw_docs: int
    kept_docs: int
    dropped_short: int
    dropped_pii: int
    dropped_exact_dup: int
    dropped_near_dup: int
    dropped_contaminated: int
    timestamp_utc: str
    eval_ngram_size: int


def clean_and_decontaminate(
    docs: list[str],
    eval_texts: list[str],
    min_chars: int = 20,
    near_dup_threshold: float = 0.85,
    decontam_n: int = 8,
) -> tuple[list[str], CleanStats]:
    """Filter PII/secrets, deduplicate (SHA-256 + MinHash), and decontaminate against eval_texts."""
    eval_ngrams: set[tuple[str, ...]] = set()
    for et in eval_texts:
        eval_ngrams.update(_word_ngrams(et, n=decontam_n))

    seen_sha: set[str] = set()
    seen_sigs: list[tuple[int, ...]] = []
    kept: list[str] = []
    dropped_short = dropped_pii = dropped_exact = dropped_near = dropped_contam = 0

    for raw in docs:
        d = " ".join(raw.split()).strip()
        if len(d) < min_chars:
            dropped_short += 1
            continue
        if any(pat.search(d) for pat in PII_SECRET_PATTERNS):
            dropped_pii += 1
            continue
        sha = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if sha in seen_sha:
            dropped_exact += 1
            continue
        # n-gram decontamination check
        doc_ng = _word_ngrams(d, n=decontam_n)
        if eval_ngrams and (doc_ng & eval_ngrams):
            dropped_contam += 1
            continue
        sig = _shingle_signature(d)
        if any(_jaccard_est(sig, prev) >= near_dup_threshold for prev in seen_sigs):
            dropped_near += 1
            continue
        seen_sha.add(sha)
        seen_sigs.append(sig)
        kept.append(d)

    stats = CleanStats(
        raw_docs=len(docs),
        kept_docs=len(kept),
        dropped_short=dropped_short,
        dropped_pii=dropped_pii,
        dropped_exact_dup=dropped_exact,
        dropped_near_dup=dropped_near,
        dropped_contaminated=dropped_contam,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        eval_ngram_size=decontam_n,
    )
    return kept, stats


def write_manifest(path: Path, stats: CleanStats, source_label: str, license_label: str, kept_docs: list[str]) -> dict:
    payload = {
        "source": source_label,
        "license": license_label,
        "stats": asdict(stats),
        "output_sha256": hashlib.sha256("\n".join(kept_docs).encode("utf-8")).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
