"""RLVR (RL with Verifiable Rewards) verifier & rejection-sampling (RFT) dataset builder.

Scores candidate code completions by executing visible + hidden unit tests in an
isolated subprocess (with timeout and PYTHONDONTWRITEBYTECODE=1) and verifies math
completions by exact numerical match. Writes passing/failing pairs to JSONL for
DPO/ORPO/GRPO post-training.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def verify_code_subprocess(code: str, test_code: str, timeout: float = 5.0) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\nprint('PASS_RLVR')\n"
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "verify.py"
        fp.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(fp)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            ok = proc.returncode == 0 and "PASS_RLVR" in proc.stdout
            return ok, (proc.stderr or proc.stdout).strip()[:300]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired"


def verify_math_exact(completion: str, expected_answer: str) -> bool:
    m = re.findall(r"-?\d+(?:\.\d+)?", completion)
    if not m:
        return False
    return abs(float(m[-1]) - float(expected_answer)) < 1e-6


def score_and_export_rft(candidates: list[dict], out_jsonl: Path) -> dict:
    """Score candidate dicts {id, type, prompt, completion, test_or_answer} and write JSONL."""
    accepted = rejected = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for c in candidates:
            if c["type"] == "code":
                ok, info = verify_code_subprocess(c["completion"], c["test_or_answer"])
            else:
                ok = verify_math_exact(c["completion"], str(c["test_or_answer"]))
                info = "exact_match" if ok else "mismatch"
            reward = 1.0 if ok else 0.0
            if ok:
                accepted += 1
            else:
                rejected += 1
            f.write(json.dumps({**c, "reward": reward, "verifier_info": info}) + "\n")
    return {"accepted": accepted, "rejected": rejected, "output": str(out_jsonl)}
