"""Test-time compute verifier: Best-of-N execution verifier & self-consistency voting.

HONESTY CONTRACT:
Always reports `raw_pass_at_1` (single model output, NO verifier) separately from
`system_verified_best_of_n` (labeled explicitly as "system (test-time verifier)").
Never disguise verifier-augmented gains as raw model improvements.
"""
from __future__ import annotations

from collections import Counter
import re

from scripts.rlvr_pipeline import verify_code_subprocess, verify_math_exact


def extract_numeric_answer(text: str) -> str | None:
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1] if m else None


def best_of_n_code(candidates: list[str], test_code: str, timeout: float = 5.0) -> dict:
    """Evaluate N code candidates sequentially, returning pass@1 vs best-of-N honestly."""
    if not candidates:
        return {"label": "system (test-time verifier)", "n": 0, "raw_pass_at_1": 0, "best_of_n_pass": 0, "selected_idx": None}
    results = []
    selected_idx = None
    for idx, code in enumerate(candidates):
        ok, info = verify_code_subprocess(code, test_code, timeout=timeout)
        results.append({"idx": idx, "ok": int(ok), "info": info})
        if ok and selected_idx is None:
            selected_idx = idx
    return {
        "label": "system (test-time verifier)",
        "n": len(candidates),
        "raw_pass_at_1": results[0]["ok"],
        "best_of_n_pass": int(selected_idx is not None),
        "selected_idx": selected_idx,
        "trace": results,
    }


def self_consistency_math(candidates: list[str], expected_answer: str) -> dict:
    """Majority-vote self-consistency for math, reporting pass@1 vs majority vote separately."""
    if not candidates:
        return {"label": "system (self-consistency)", "n": 0, "raw_pass_at_1": 0, "majority_pass": 0, "voted": None}
    extracted = [extract_numeric_answer(c) for c in candidates]
    valid = [e for e in extracted if e is not None]
    voted = Counter(valid).most_common(1)[0][0] if valid else None
    raw_ok = int(verify_math_exact(candidates[0], str(expected_answer)))
    maj_ok = int(voted is not None and abs(float(voted) - float(expected_answer)) < 1e-6)
    return {
        "label": "system (self-consistency)",
        "n": len(candidates),
        "raw_pass_at_1": raw_ok,
        "majority_pass": maj_ok,
        "voted": voted,
        "vote_counts": dict(Counter(valid)),
    }
