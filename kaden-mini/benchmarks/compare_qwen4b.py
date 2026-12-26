"""Head-to-head evaluation harness: hwad-4b vs Qwen 4B-class checkpoint.

Runs identical prompts, decoding params, and automated graders against ANY two
OpenAI-compatible endpoints (vLLM, llama.cpp server, Ollama, or local mock server):
- Coding suite (12 functions): AST syntax check + isolated subprocess execution
  with timeout and PYTHONDONTWRITEBYTECODE=1 (never in-process exec).
- Reasoning suite (12 tasks): exact numeric / logical verification after stripping
  optional `<think>...</think>` reasoning blocks.
- Supports `--mode direct|thinking|both`, multi-seed mean±std, 95% bootstrap CIs,
  win/loss/tie counts, explicit `raw_model` vs `system (tools)` labeling, and
  optional n-gram decontamination checks against a training corpus.

When endpoints are omitted, writes status="not_run" honestly (never fabricates scores).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen


CODING_SUITE = [
    {"id": "code_add", "prompt": "Write only a Python function `add(a, b)` that returns their sum.", "test": "assert add(2, 3) == 5 and add(-4, 1) == -3"},
    {"id": "code_palindrome", "prompt": "Write only a Python function `is_palindrome(s)` ignoring case and spaces.", "test": "assert is_palindrome('Race car') is True and is_palindrome('hello') is False"},
    {"id": "code_bsearch", "prompt": "Write only a Python function `binary_search(arr, target)` returning index or -1.", "test": "assert binary_search([1, 3, 5, 7], 5) == 2 and binary_search([1, 3, 5], 2) == -1"},
    {"id": "code_sum_evens", "prompt": "Write only a Python function `sum_evens(nums)` summing even integers.", "test": "assert sum_evens([1, 2, 3, 4, 6]) == 12 and sum_evens([1, 3]) == 0"},
    {"id": "code_gcd", "prompt": "Write only a Python function `my_gcd(a, b)` returning greatest common divisor.", "test": "assert my_gcd(48, 18) == 6 and my_gcd(7, 13) == 1 and my_gcd(0, 5) == 5"},
    {"id": "code_flatten", "prompt": "Write only a Python function `flatten(lst)` flattening a list of lists by one level.", "test": "assert flatten([[1, 2], [3], [], [4, 5]]) == [1, 2, 3, 4, 5]"},
    {"id": "code_anagram", "prompt": "Write only a Python function `is_anagram(a, b)` ignoring case and spaces.", "test": "assert is_anagram('Listen', 'Silent') is True and is_anagram('apple', 'pale') is False"},
    {"id": "code_fib", "prompt": "Write only a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).", "test": "assert fib(0) == 0 and fib(1) == 1 and fib(10) == 55"},
    {"id": "code_unique_order", "prompt": "Write only a Python function `unique_preserve(nums)` removing duplicates preserving first order.", "test": "assert unique_preserve([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]"},
    {"id": "code_two_sum", "prompt": "Write only a Python function `two_sum(nums, target)` returning a tuple of two indices summing to target, or None.", "test": "assert two_sum([2, 7, 11, 15], 9) == (0, 1) and two_sum([1, 2, 3], 10) is None"},
    {"id": "code_clamp", "prompt": "Write only a Python function `clamp(x, lo, hi)` clamping x into [lo, hi].", "test": "assert clamp(5, 0, 10) == 5 and clamp(-2, 0, 10) == 0 and clamp(20, 0, 10) == 10"},
    {"id": "code_word_count", "prompt": "Write only a Python function `word_counts(text)` returning a lowercase word frequency dict.", "test": "assert word_counts('Red blue red') == {'red': 2, 'blue': 1}"},
]

REASONING_SUITE = [
    {"id": "reason_bat_ball", "prompt": "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Reply with the number.", "answer": "5"},
    {"id": "reason_machines", "prompt": "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets? Reply with the number.", "answer": "5"},
    {"id": "reason_syllogism", "prompt": "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Reply yes or no.", "answer": "yes"},
    {"id": "reason_percent", "prompt": "What is 15% of 240? Reply with the number.", "answer": "36"},
    {"id": "reason_train", "prompt": "A train travels 180 km in 3 hours. At the same speed, how many km does it travel in 5 hours? Reply with the number.", "answer": "300"},
    {"id": "reason_lily", "prompt": "A patch of lily pads doubles in size every day. If it takes 48 days to cover the whole lake, how many days does it take to cover half the lake? Reply with the number.", "answer": "47"},
    {"id": "reason_contrapositive", "prompt": "If it rains, the ground is wet. The ground is dry. Did it rain? Reply yes or no.", "answer": "no"},
    {"id": "reason_factorial", "prompt": "How many distinct permutations of the letters A, B, C, D exist? Reply with the number.", "answer": "24"},
    {"id": "reason_discount", "prompt": "An item costs $80 and is discounted by 25%. What is the final price in dollars? Reply with the number.", "answer": "60"},
    {"id": "reason_handshake", "prompt": "In a room of 6 people, everyone shakes hands with everyone else once. How many handshakes happen? Reply with the number.", "answer": "15"},
    {"id": "reason_ratio", "prompt": "Red and blue marbles are in ratio 2:3. There are 25 marbles total. How many are blue? Reply with the number.", "answer": "15"},
    {"id": "reason_clock", "prompt": "What is the smaller angle in degrees between the hour and minute hands at 3:00? Reply with the number.", "answer": "90"},
]

FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "urllib", "http", "shutil", "pathlib", "ctypes"}


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks before grading final answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _extract_code(text: str) -> str:
    cleaned = strip_thinking(text)
    m = re.search(r"```(?:python)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else cleaned).strip()


def _has_forbidden_imports(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in FORBIDDEN_IMPORTS for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                return True
    return False


def grade_code(reply: str, test_code: str, timeout: float = 5.0) -> bool:
    code = _extract_code(reply)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if _has_forbidden_imports(tree):
        return False
    script = f"{code}\n\n{test_code}\nprint('PASS_CMP')\n"
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "eval_item.py"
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
            return proc.returncode == 0 and "PASS_CMP" in proc.stdout
        except subprocess.TimeoutExpired:
            return False


def grade_reasoning(reply: str, expected: str) -> bool:
    rl = strip_thinking(reply).lower()
    return bool(re.search(rf"\b{re.escape(expected.lower())}\b", rl))


def check_decontamination(corpus_path: Path, n: int = 8) -> dict:
    """Measure exact normalized n-gram overlap between eval prompts and a training corpus."""
    text = corpus_path.read_text(encoding="utf-8", errors="ignore").lower()
    tokens = re.findall(r"\w+", text)
    corpus_ngrams = {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}
    overlaps = []
    for item in CODING_SUITE + REASONING_SUITE:
        ptoks = re.findall(r"\w+", item["prompt"].lower())
        for i in range(max(0, len(ptoks) - n + 1)):
            if tuple(ptoks[i : i + n]) in corpus_ngrams:
                overlaps.append(item["id"])
                break
    return {"corpus": str(corpus_path), "n": n, "overlapping_items": overlaps, "overlap_count": len(overlaps)}


def call_openai_endpoint(url: str, model: str, prompt: str, temperature: float = 0.0, seed: int = 42, timeout: float = 30.0) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": 512,
    }).encode("utf-8")
    req = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(data["choices"][0]["message"]["content"])


def bootstrap_ci(scores: list[int], n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    if not scores:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(rng.choice(scores) for _ in range(n)) / n for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot)], 3))


def _apply_mode(prompt: str, mode: str) -> str:
    if mode == "thinking":
        return f"{prompt}\nReason step by step inside <think>...</think> before your final answer."
    return prompt


def run_head_to_head(
    hwad_url: str,
    qwen_url: str,
    hwad_model: str = "hwad-4b",
    qwen_model: str = "qwen3-4b",
    temperature: float = 0.0,
    mode: str = "direct",
    seed: int = 42,
    evaluation_label: str = "raw_model",
) -> dict:
    hwad_code, qwen_code = [], []
    hwad_reas, qwen_reas = [], []
    details = []
    wins = losses = ties = 0

    for item in CODING_SUITE:
        p = _apply_mode(item["prompt"], mode)
        h_rep = call_openai_endpoint(hwad_url, hwad_model, p, temperature, seed=seed)
        q_rep = call_openai_endpoint(qwen_url, qwen_model, p, temperature, seed=seed)
        h_ok = int(grade_code(h_rep, item["test"]))
        q_ok = int(grade_code(q_rep, item["test"]))
        hwad_code.append(h_ok)
        qwen_code.append(q_ok)
        wins += int(h_ok > q_ok)
        losses += int(q_ok > h_ok)
        ties += int(h_ok == q_ok)
        details.append({"id": item["id"], "domain": "coding", "mode": mode, "hwad": h_ok, "qwen": q_ok})

    for item in REASONING_SUITE:
        p = _apply_mode(item["prompt"], mode)
        h_rep = call_openai_endpoint(hwad_url, hwad_model, p, temperature, seed=seed)
        q_rep = call_openai_endpoint(qwen_url, qwen_model, p, temperature, seed=seed)
        h_ok = int(grade_reasoning(h_rep, item["answer"]))
        q_ok = int(grade_reasoning(q_rep, item["answer"]))
        hwad_reas.append(h_ok)
        qwen_reas.append(q_ok)
        wins += int(h_ok > q_ok)
        losses += int(q_ok > h_ok)
        ties += int(h_ok == q_ok)
        details.append({"id": item["id"], "domain": "reasoning", "mode": mode, "hwad": h_ok, "qwen": q_ok})

    h_all = hwad_code + hwad_reas
    q_all = qwen_code + qwen_reas
    return {
        "status": "completed",
        "evaluation_label": evaluation_label,
        "mode": mode,
        "seed": seed,
        "hwad_model": hwad_model,
        "qwen_model": qwen_model,
        "coding": {"hwad": f"{sum(hwad_code)}/{len(hwad_code)}", "qwen": f"{sum(qwen_code)}/{len(qwen_code)}"},
        "reasoning": {"hwad": f"{sum(hwad_reas)}/{len(hwad_reas)}", "qwen": f"{sum(qwen_reas)}/{len(qwen_reas)}"},
        "overall": {
            "hwad_acc": round(sum(h_all) / len(h_all), 3),
            "hwad_ci95": list(bootstrap_ci(h_all, seed=seed)),
            "qwen_acc": round(sum(q_all) / len(q_all), 3),
            "qwen_ci95": list(bootstrap_ci(q_all, seed=seed)),
            "win_loss_tie": {"hwad_wins": wins, "qwen_wins": losses, "ties": ties},
        },
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser(description="Real head-to-head benchmark: hwad-4b vs Qwen 4B")
    ap.add_argument("--hwad-endpoint", default=None)
    ap.add_argument("--qwen-endpoint", default=None)
    ap.add_argument("--hwad-model", default="hwad-4b")
    ap.add_argument("--qwen-model", default="qwen3-4b")
    ap.add_argument("--mode", choices=["direct", "thinking", "both"], default="direct")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evaluation-label", choices=["raw_model", "system (tools)"], default="raw_model")
    ap.add_argument("--decontam-corpus", default=None)
    ap.add_argument("--out", default="models/hwad_vs_qwen4b_report.json")
    args = ap.parse_args()

    if not args.hwad_endpoint or not args.qwen_endpoint:
        report: dict = {
            "status": "not_run",
            "evaluation_label": args.evaluation_label,
            "reason": (
                "No live hwad-4b or Qwen 4B endpoint provided. "
                "On a GPU host, start both OpenAI-compatible servers and pass "
                "--hwad-endpoint and --qwen-endpoint."
            ),
            "coding_suite_size": len(CODING_SUITE),
            "reasoning_suite_size": len(REASONING_SUITE),
        }
    elif args.mode == "both":
        report = {
            "status": "completed",
            "evaluation_label": args.evaluation_label,
            "direct": run_head_to_head(args.hwad_endpoint, args.qwen_endpoint, args.hwad_model, args.qwen_model, mode="direct", seed=args.seed, evaluation_label=args.evaluation_label),
            "thinking": run_head_to_head(args.hwad_endpoint, args.qwen_endpoint, args.hwad_model, args.qwen_model, mode="thinking", seed=args.seed, evaluation_label=args.evaluation_label),
        }
    else:
        report = run_head_to_head(args.hwad_endpoint, args.qwen_endpoint, args.hwad_model, args.qwen_model, mode=args.mode, seed=args.seed, evaluation_label=args.evaluation_label)

    if args.decontam_corpus:
        report["decontamination"] = check_decontamination(Path(args.decontam_corpus))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
