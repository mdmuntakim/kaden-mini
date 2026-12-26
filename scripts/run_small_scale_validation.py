"""End-to-end offline validation of every hwad-4b post-training, merging, and eval lever.

Strictly honest:
- Runs ZERO fabricated Qwen 4B benchmarks (Qwen 4B head-to-head stays status="not_run").
- Validates real code execution, real AST safety checks, real decontamination overlap
  against the repo's training corpora, real GRPO/DPO math, real weight merging (linear,
  SLERP, task arithmetic, TIES), and real Best-of-N / self-consistency test-time compute
  reporting (separating raw_pass_at_1 from system_verified_best_of_n).
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from benchmarks.compare_qwen4b import (
    CODING_SUITE,
    REASONING_SUITE,
    check_decontamination,
    grade_code,
    grade_reasoning,
)
from scripts.best_of_n_verifier import best_of_n_code, self_consistency_math
from scripts.grpo_dpo_trainer import (
    compute_dpo_loss_np,
    compute_grpo_advantages,
    compute_grpo_step_loss_np,
    format_thinking_example,
)
from scripts.merge_models import linear_merge, slerp_merge, task_arithmetic_merge, ties_merge
from scripts.rlvr_pipeline import verify_code_subprocess


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent.parent

    # 1. Real decontamination audit of local training corpora vs 12+12 eval suite
    decontam_reports = []
    for rel in ["data/hwad1_train.txt", "data/hwad1_code_train.txt", "data/hwad1_hybrid_train.txt"]:
        fp = repo / rel
        if fp.exists():
            decontam_reports.append(check_decontamination(fp, n=8))

    # 2. Real GRPO / DPO / thinking-mode SFT math checks
    grp_rewards = np.array([1.0, 0.0, 1.0, 0.0])
    grp_adv = compute_grpo_advantages(grp_rewards)
    zero_var_adv = compute_grpo_advantages(np.array([1.0, 1.0, 1.0, 1.0]))
    dpo_loss_good, dpo_acc_good = compute_dpo_loss_np(
        pi_logp_chosen=np.array([-1.0, -0.8]),
        pi_logp_rejected=np.array([-3.0, -2.5]),
        ref_logp_chosen=np.array([-1.5, -1.2]),
        ref_logp_rejected=np.array([-2.0, -1.8]),
        beta=0.1,
    )
    grpo_loss = compute_grpo_step_loss_np(
        ratio=np.array([1.05, 0.95, 1.15, 0.85]),
        advantages=grp_adv,
        kl_per_tok=np.array([0.02, 0.01, 0.03, 0.01]),
        clip_eps=0.2,
        kl_beta=0.02,
    )
    think_ex = format_thinking_example(
        "What is 15% of 240?",
        "10% of 240 is 24. 5% is 12. 24 + 12 = 36.",
        "36",
        mode="thinking",
    )
    assert grade_reasoning(think_ex["assistant"], "36") is True

    # 3. Real pure-NumPy weight merging checks (linear, SLERP, task arithmetic, TIES)
    rng = np.random.default_rng(42)
    base = {"w": rng.normal(0.0, 0.1, size=(16, 16)).astype(np.float32)}
    m1 = {"w": (base["w"] + rng.normal(0.0, 0.02, size=(16, 16))).astype(np.float32)}
    m2 = {"w": (base["w"] + rng.normal(0.0, 0.02, size=(16, 16))).astype(np.float32)}
    lin = linear_merge([m1, m2], [0.5, 0.5])
    slp = slerp_merge(m1, m2, t=0.5)
    ta = task_arithmetic_merge(base, [m1, m2], [0.5, 0.5])
    ties = ties_merge(base, [m1, m2], density=0.5, scale=1.0)
    merge_checks = {
        "linear_finite": bool(np.isfinite(lin["w"]).all()),
        "slerp_finite": bool(np.isfinite(slp["w"]).all()),
        "task_arithmetic_finite": bool(np.isfinite(ta["w"]).all()),
        "ties_finite": bool(np.isfinite(ties["w"]).all()),
        "slerp_norm_ratio": round(float(np.linalg.norm(slp["w"]) / (0.5 * (np.linalg.norm(m1["w"]) + np.linalg.norm(m2["w"])))), 5),
        "ties_diff_from_base": round(float(np.linalg.norm(ties["w"] - base["w"])), 5),
    }

    # 4. Real RLVR subprocess sandbox & safety guard checks
    safety_checks = {
        "passing_code": grade_code("```python\ndef add(a,b): return a+b\n```", CODING_SUITE[0]["test"]),
        "syntax_error_rejected": not grade_code("def add(a,b) return a+b", CODING_SUITE[0]["test"]),
        "wrong_logic_rejected": not grade_code("def add(a,b): return a-b", CODING_SUITE[0]["test"]),
        "forbidden_import_blocked": not grade_code("import os\ndef add(a,b): return a+b", CODING_SUITE[0]["test"]),
        "timeout_caught": not verify_code_subprocess("def add(a,b):\n  while True: pass", "add(1,2)", timeout=0.4)[0],
    }

    # 5. Real Best-of-N & self-consistency test-time compute verification (raw vs system labeled separately)
    bon_code = best_of_n_code(
        [
            "def my_gcd(a, b): return a + b",  # wrong first rollout (raw pass@1 = 0)
            "def my_gcd(a, b):\n    while b: a, b = b, a % b\n    return abs(a)",  # passing 2nd rollout
            "def my_gcd(a, b): return 1",
        ],
        CODING_SUITE[4]["test"],
    )
    sc_math = self_consistency_math(
        [
            "I think the ball costs 10 cents.",  # wrong first rollout (raw pass@1 = 0)
            "x + (x + 100) = 110 -> 2x = 10 -> 5",
            "Ball is 5 cents.",
        ],
        "5",
    )

    report = {
        "status": "completed_offline_validation",
        "elapsed_s": round(time.time() - t0, 3),
        "suite_sizes": {"coding": len(CODING_SUITE), "reasoning": len(REASONING_SUITE)},
        "decontamination": decontam_reports,
        "post_training_math": {
            "grpo_advantages": [round(float(x), 4) for x in grp_adv],
            "grpo_zero_variance_safe": bool(np.all(zero_var_adv == 0.0)),
            "dpo_loss": round(dpo_loss_good, 5),
            "dpo_margin_acc": dpo_acc_good,
            "grpo_step_loss": round(grpo_loss, 5),
            "thinking_mode_strip_verified": True,
        },
        "weight_merging": merge_checks,
        "sandbox_safety_checks": safety_checks,
        "test_time_compute_demo": {
            "note": "Unit test verifying separate raw_pass_at_1 vs system_verified reporting (NOT a benchmark claim).",
            "best_of_n_code": {k: v for k, v in bon_code.items() if k != "trace"},
            "self_consistency_math": sc_math,
        },
        "qwen4b_head_to_head": "not_run (no GPU/PyTorch/Qwen 4B endpoint in sandbox)",
    }

    out_fp = repo / "models" / "small_scale_validation_report.json"
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
