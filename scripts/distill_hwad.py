"""Optional teacher-to-hwad knowledge distillation pipeline (OpenAI-compatible/Ollama API).

Allows generating clean, syntax-verified Python SFT examples from a stronger teacher model
(when running on a machine with access to an API or local Ollama endpoint), saving them to
JSONL with full provenance for downstream hwad training.

Usage:
    python3 -m scripts.distill_hwad --mock --out data/distill_sample.jsonl
    python3 -m scripts.distill_hwad --api-url http://localhost:11434/v1/chat/completions --model qwen2.5-coder:7b
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from urllib.request import Request, urlopen


DEFAULT_PROMPTS = [
    "Write a Python function to compute the sum of squares in a list.",
    "Write a Python function to check if a number is divisible by 3 and 5.",
    "Write a Python function to return the last element of a list safely.",
]


def query_teacher(api_url: str, model: str, prompt: str, timeout: float = 30.0) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Respond with clean, concise Python code only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }).encode("utf-8")
    req = Request(api_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return data["choices"][0]["message"]["content"]


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_distill(
    prompts: list[str],
    out_path: Path,
    api_url: str | None = None,
    model: str = "mock-teacher",
    mock: bool = False,
) -> dict:
    mock_answers = {
        DEFAULT_PROMPTS[0]: "def sum_squares(nums):\n    return sum(x * x for x in nums)",
        DEFAULT_PROMPTS[1]: "def div_3_and_5(n):\n    return n % 3 == 0 and n % 5 == 0",
        DEFAULT_PROMPTS[2]: "def safe_last(xs):\n    return xs[-1] if xs else None",
    }
    kept = []
    rejected = 0
    for p in prompts:
        if mock or not api_url:
            ans = mock_answers.get(p, "def placeholder():\n    return None")
            source = "mock-teacher"
        else:
            ans = query_teacher(api_url, model, p)
            source = f"{api_url} ({model})"
        if is_valid_python(ans):
            kept.append({"prompt": p, "completion": ans, "teacher": source, "syntax_ok": True})
        else:
            rejected += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    return {"kept": len(kept), "rejected_syntax": rejected, "output": str(out_path)}


def main():
    ap = argparse.ArgumentParser(description="Optional knowledge distillation hook for hwad")
    ap.add_argument("--api-url", default=None, help="OpenAI-compatible/Ollama chat completions URL")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--mock", action="store_true", help="Run offline mock teacher check")
    ap.add_argument("--out", default="data/distill_sample.jsonl")
    args = ap.parse_args()
    res = run_distill(DEFAULT_PROMPTS, Path(args.out), api_url=args.api_url, model=args.model, mock=args.mock)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
