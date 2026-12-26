"""Held-out coding & bug-fix/explain/FIM benchmark for hwad1 (executes real unit tests).

All prompts here are strictly DISJOINT from corpus/generate_hwad1_code_corpus.py.
Every generated Python function is syntax-checked with ast.parse and executed
against real unit tests in an isolated namespace with zero hardcoded answers.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Callable

from chat_100k_numpy import generate_text, load_gguf_100k


def _extract_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    text = m.group(1) if m else raw
    # Keep lines starting from first def/class if model emitted preamble
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "class ")):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def _test_func(code: str, check: Callable[[dict], bool]) -> tuple[bool, bool, str]:
    """Return (syntax_ok, unit_test_passed, error_msg)."""
    if not code.strip():
        return False, False, "empty output"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc.msg}"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree)):
        return False, False, "no function/class definition"
    ns: dict = {}
    try:
        exec(code, {"__builtins__": __builtins__}, ns)
        ok = bool(check(ns))
        return True, ok, "" if ok else "assertion failed"
    except Exception as exc:
        return True, False, f"{type(exc).__name__}: {exc}"


def _pick_callable(ns: dict):
    for k, v in ns.items():
        if not k.startswith("_") and callable(v):
            return v
    return None


# 20 novel held-out Python function prompts (NOT in training corpus)
NOVEL_FUNCTION_TESTS: list[tuple[str, Callable[[dict], bool]]] = [
    ("Write a Python function to add two numbers.", lambda ns: (f := _pick_callable(ns)) and f(2, 3) == 5 and f(-1, 4) == 3),
    ("Write a Python function to reverse a string.", lambda ns: (f := _pick_callable(ns)) and f("abc") == "cba" and f("") == ""),
    ("Write a Python function to compute factorial of n.", lambda ns: (f := _pick_callable(ns)) and f(0) == 1 and f(5) == 120),
    ("Write a Python function to check if a string is a palindrome.", lambda ns: (f := _pick_callable(ns)) and f("racecar") is True and f("hello") is False),
    ("Write a Python function to find the maximum in a list.", lambda ns: (f := _pick_callable(ns)) and f([3, 9, 2, 7]) == 9),
    ("Write a Python function to count vowels in a string.", lambda ns: (f := _pick_callable(ns)) and f("hello") == 2 and f("sky") == 0),
    ("Write a Python function for FizzBuzz returning a string for n.", lambda ns: (f := _pick_callable(ns)) and f(15).lower() == "fizzbuzz" and f(3).lower() == "fizz"),
    ("Write a Python function for binary search in a sorted list.", lambda ns: (f := _pick_callable(ns)) and f([1, 3, 5, 7], 5) == 2 and f([1, 3, 5], 2) == -1),
    ("Write a Python function to sum only even numbers in a list.", lambda ns: (f := _pick_callable(ns)) and f([1, 2, 3, 4, 6]) == 12),
    ("Write a Python function to compute word frequency dict.", lambda ns: (f := _pick_callable(ns)) and f("a b a") == {"a": 2, "b": 1}),
    ("Write a Python function to convert Celsius to Fahrenheit.", lambda ns: (f := _pick_callable(ns)) and abs(f(0) - 32) < 1e-6 and abs(f(100) - 212) < 1e-6),
    ("Write a Python function to compute Fibonacci number n.", lambda ns: (f := _pick_callable(ns)) and f(0) == 0 and f(6) == 8),
    ("Write a Python function to check if n is prime.", lambda ns: (f := _pick_callable(ns)) and f(7) is True and f(9) is False and f(1) is False),
    ("Write a Python function to compute gcd of two numbers.", lambda ns: (f := _pick_callable(ns)) and f(12, 18) == 6),
    ("Write a Python function to check if two strings are anagrams.", lambda ns: (f := _pick_callable(ns)) and f("listen", "silent") is True and f("cat", "dog") is False),
    ("Write a Python function to compute dot product of two lists.", lambda ns: (f := _pick_callable(ns)) and f([1, 2, 3], [4, 5, 6]) == 32),
    ("Write a Python function to rotate a list right by k.", lambda ns: (f := _pick_callable(ns)) and f([1, 2, 3, 4], 1) == [4, 1, 2, 3]),
    ("Write a Python function to count words in a sentence.", lambda ns: (f := _pick_callable(ns)) and f("one two three") == 3),
    ("Write a Python function to convert Fahrenheit to Celsius.", lambda ns: (f := _pick_callable(ns)) and abs(f(32) - 0) < 1e-6 and abs(f(212) - 100) < 1e-6),
    ("Write a Python class Rectangle with area method.", lambda ns: any(hasattr(v(3, 4), "area") and v(3, 4).area() == 12 for v in ns.values() if isinstance(v, type))),
]

# 15 held-out bug-fix / explain / FIM tasks
BUGFIX_EXPLAIN_FIM_TESTS: list[tuple[str, list[str]]] = [
    ("Fix this bug: def add(a, b): return a - b", ["a + b", "a+b"]),
    ("Fix this bug: def double(x): return x + 2", ["x * 2", "2 * x", "x*2"]),
    ("Fix this bug: def is_even(n): return n % 2 == 1", ["== 0", "==0"]),
    ("Fix this bug: def max2(a, b): return a if a < b else b", [">", "max("]),
    ("Fix this bug: def empty(xs): return len(xs) != 0", ["== 0", "==0", "not xs"]),
    ("Explain: s[::-1]", ["revers"]),
    ("Explain: set(items)", ["unique", "distinct", "duplicate"]),
    ("Explain: zip(a, b)", ["pair", "tuple", "combin"]),
    ("Explain: any(flags)", ["true", "least one"]),
    ("Explain: all(flags)", ["true", "every"]),
    ("<|fim_prefix|>def add_one(x):\n    <|fim_suffix|><|fim_middle|>", ["return x + 1", "x+1"]),
    ("<|fim_prefix|>def is_negative(x):\n    <|fim_suffix|><|fim_middle|>", ["x < 0", "x<0"]),
    ("<|fim_prefix|>def get_first(xs):\n    <|fim_suffix|><|fim_middle|>", ["xs[0]"]),
    ("<|fim_prefix|>def cube_sum(a, b):\n    <|fim_suffix|><|fim_middle|>", ["** 3", "* a * a"]),
    ("<|fim_prefix|>for x in [1, 2, 3]:\n    <|fim_suffix|><|fim_middle|>", ["print(x)"]),
]


def evaluate_code_model(model_path: str | Path, max_new_tokens: int = 80) -> dict:
    model, meta, bpe = load_gguf_100k(model_path)

    syntax_ok_count = 0
    unit_pass_count = 0
    func_rows = []
    for prompt, checker in NOVEL_FUNCTION_TESTS:
        raw = generate_text(
            model,
            prompt=f"User: {prompt}\nAI: ",
            bpe=bpe,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_newline=False,
        )
        code = _extract_code(raw)
        syn_ok, pass_ok, err = _test_func(code, checker)
        syntax_ok_count += int(syn_ok)
        unit_pass_count += int(pass_ok)
        func_rows.append({"prompt": prompt, "syntax_ok": syn_ok, "unit_pass": pass_ok, "error": err, "output": raw[:140]})

    bef_pass = 0
    bef_rows = []
    for prompt, expected_kws in BUGFIX_EXPLAIN_FIM_TESTS:
        is_fim = prompt.startswith("<|fim_prefix|>")
        full_prompt = prompt if is_fim else f"User: {prompt}\nAI: "
        raw = generate_text(
            model,
            prompt=full_prompt,
            bpe=bpe,
            max_new_tokens=56,
            temperature=0.0,
            stop_on_newline=not is_fim,
        )
        rl = raw.lower()
        ok = any(kw.lower() in rl for kw in expected_kws)
        bef_pass += int(ok)
        bef_rows.append({"prompt": prompt, "passed": ok, "output": raw[:140]})

    return {
        "model_path": str(model_path),
        "model_name": meta.get("general.name", "hwad1"),
        "params": model.count_params(),
        "novel_functions": {
            "syntax_valid": syntax_ok_count,
            "unit_test_passed": unit_pass_count,
            "total": len(NOVEL_FUNCTION_TESTS),
            "pass_rate_pct": round(100.0 * unit_pass_count / len(NOVEL_FUNCTION_TESTS), 1),
            "rows": func_rows,
        },
        "bugfix_explain_fim": {
            "passed": bef_pass,
            "total": len(BUGFIX_EXPLAIN_FIM_TESTS),
            "pass_rate_pct": round(100.0 * bef_pass / len(BUGFIX_EXPLAIN_FIM_TESTS), 1),
            "rows": bef_rows,
        },
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Evaluate hwad1 GGUF model on held-out coding benchmarks")
    ap.add_argument("--model", default="models/hwad1_100k.gguf")
    ap.add_argument("--out", default="models/hwad1_code_eval.json")
    args = ap.parse_args()

    res = evaluate_code_model(args.model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    nf = res["novel_functions"]
    bf = res["bugfix_explain_fim"]
    print(f"=== Coding Benchmark: {res['model_path']} ({res['params']:,} params) ===")
    print(f"Novel Python functions (20): syntax_valid={nf['syntax_valid']}/{nf['total']}, unit_test_passed={nf['unit_test_passed']}/{nf['total']} ({nf['pass_rate_pct']}%)")
    print(f"Bug-fix / Explain / FIM (15): passed={bf['passed']}/{bf['total']} ({bf['pass_rate_pct']}%)")
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
