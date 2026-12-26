"""Reproducible, license-clean (CC0/original) English + Code + FIM corpus generator for hwad1.

Generates:
- data/hwad1_code_train.txt  (code-only SFT: Python functions, JS/C/HTML/bash, bug-fix, explain, FIM)
- data/hwad1_hybrid_train.txt (general English + identity + CS/AI + code + bug-fix + explain + FIM)
- data/hwad1_code_val.txt    (strictly held-out validation code + explanations, ZERO overlap with train)
- data/hwad1_corpus_manifest.json (SHA-256 provenance manifest)

Important: No held-out benchmark prompts from benchmarks/hwad1_code_eval.py appear in training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


IDENTITY_AND_CORE_QA: list[tuple[str, str]] = [
    ("Who are you?", "I am hwad1, a compact AI model trained from scratch in pure NumPy."),
    ("What is your name?", "My name is hwad1."),
    ("Hello!", "Hello! I am hwad1. How can I help you today?"),
    ("Can you run without a GPU?", "Yes. hwad1 runs on CPU using only pure NumPy and GGUF v3 weights."),
    ("What is a Transformer?", "A Transformer is a neural network that uses self-attention to process sequences."),
    ("What is KV-cache?", "KV-cache stores past attention keys and values to speed up autoregressive decoding."),
    ("What is GGUF?", "GGUF is a compact binary file format for storing model weights and metadata."),
    ("What is Python?", "Python is a high-level programming language known for readability and versatility."),
    ("What is RMSNorm?", "RMSNorm normalizes activations by their root mean square without subtracting the mean."),
    ("What is RoPE?", "RoPE stands for Rotary Position Embedding, which encodes relative positions in attention."),
]

# Diverse Python & multi-language training snippets (kept strictly distinct from held-out eval prompts!)
CODE_PAIRS: list[tuple[str, str]] = [
    ("Write a Python function to multiply two numbers.", "def multiply(a, b):\n    return a * b"),
    ("Write a Python function to subtract two numbers.", "def subtract(a, b):\n    return a - b"),
    ("Write a Python function to divide safely.", "def safe_div(a, b):\n    return None if b == 0 else a / b"),
    ("Write a Python function to square a number.", "def square(x):\n    return x * x"),
    ("Write a Python function to cube a number.", "def cube(x):\n    return x * x * x"),
    ("Write a Python function to check if a number is even.", "def is_even(n):\n    return n % 2 == 0"),
    ("Write a Python function to check if a number is odd.", "def is_odd(n):\n    return n % 2 != 0"),
    ("Write a Python function to compute absolute value.", "def my_abs(x):\n    return -x if x < 0 else x"),
    ("Write a Python function to return the minimum of a list.", "def find_min(nums):\n    m = nums[0]\n    for x in nums:\n        if x < m:\n            m = x\n    return m"),
    ("Write a Python function to sum all items in a list.", "def sum_list(nums):\n    total = 0\n    for x in nums:\n        total += x\n    return total"),
    ("Write a Python function to count odd numbers in a list.", "def count_odds(nums):\n    return sum(1 for x in nums if x % 2 != 0)"),
    ("Write a Python function to compute average of a list.", "def mean(nums):\n    return sum(nums) / len(nums)"),
    ("Write a Python function to clamp a number between low and high.", "def clamp(x, low, high):\n    return max(low, min(high, x))"),
    ("Write a Python function to capitalize words in a string.", "def title_case(s):\n    return s.title()"),
    ("Write a Python function to count characters in a string.", "def char_count(s):\n    return len(s)"),
    ("Write a Python function to join strings with commas.", "def join_csv(items):\n    return ','.join(items)"),
    ("Write a Python function to check prefix of a string.", "def starts(s, prefix):\n    return s.startswith(prefix)"),
    ("Write a Python function to remove duplicate items preserving order.", "def unique(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out"),
    ("Write a Python function to flatten one level of nested lists.", "def flatten(nested):\n    return [x for row in nested for x in row]"),
    ("Write a Python function to swap two keys in a dict.", "def invert_dict(d):\n    return {v: k for k, v in d.items()}"),
    ("Write a Python function for linear search.", "def linear_search(arr, target):\n    for i, x in enumerate(arr):\n        if x == target:\n            return i\n    return -1"),
    ("Write a Python function for area of a rectangle.", "def rect_area(w, h):\n    return w * h"),
    ("Write a Python function for perimeter of a rectangle.", "def rect_perimeter(w, h):\n    return 2 * (w + h)"),
    ("Write a Python function to convert minutes to seconds.", "def min_to_sec(m):\n    return m * 60"),
    ("Write a Python function to convert kilometers to meters.", "def km_to_m(km):\n    return km * 1000"),
    ("Write a simple Python Counter class.", "class SimpleCounter:\n    def __init__(self):\n        self.n = 0\n    def inc(self):\n        self.n += 1\n        return self.n"),
    ("Write a JavaScript function to double a number.", "function doubleNum(x) {\n  return x * 2;\n}"),
    ("Write a C function to return the smaller of two ints.", "int min_int(int a, int b) {\n    return a < b ? a : b;\n}"),
    ("Write a bash command to count lines in a file.", "wc -l file.txt"),
    ("Write a minimal HTML button element.", '<button type="button">Click</button>'),
]

BUGFIX_AND_EXPLAIN_PAIRS: list[tuple[str, str]] = [
    ("Fix this bug: def inc(x): return x - 1", "def inc(x):\n    return x + 1"),
    ("Fix this bug: def dec(x): return x + 1", "def dec(x):\n    return x - 1"),
    ("Fix this bug: def is_positive(x): return x < 0", "def is_positive(x):\n    return x > 0"),
    ("Fix this bug: def area(w, h): return w + h", "def area(w, h):\n    return w * h"),
    ("Fix this bug: def first(xs): return xs[1]", "def first(xs):\n    return xs[0]"),
    ("Fix this bug: def last(xs): return xs[0]", "def last(xs):\n    return xs[-1]"),
    ("Explain: len(items)", "Returns the number of elements in items."),
    ("Explain: [x * 2 for x in nums]", "Creates a new list containing each element of nums multiplied by 2."),
    ("Explain: dict.get('k', 0)", "Returns the value for key 'k', or 0 if the key is missing."),
    ("Explain: try / except ZeroDivisionError", "Catches division-by-zero errors so the program does not crash."),
]

FIM_EXAMPLES: list[str] = [
    "<|fim_prefix|>def triple(x):\n    <|fim_suffix|><|fim_middle|>return x * 3",
    "<|fim_prefix|>def greet(name):\n    <|fim_suffix|><|fim_middle|>return f'Hello, {name}!'",
    "<|fim_prefix|>def is_empty(xs):\n    <|fim_suffix|><|fim_middle|>return len(xs) == 0",
    "<|fim_prefix|>def double_list(xs):\n    return [<|fim_suffix|> for x in xs]<|fim_middle|>x * 2",
    "<|fim_prefix|>def square_sum(a, b):\n    <|fim_suffix|><|fim_middle|>return a * a + b * b",
    "<|fim_prefix|>for i in range(5):\n    <|fim_suffix|><|fim_middle|>print(i)",
]

# Held-out validation split (strictly disjoint from all training examples above)
VAL_SNIPPETS: list[str] = [
    "User: Write a Python function to compute power of two.\nAI: def pow2(n):\n    return 2 ** n\n",
    "User: Explain: enumerate(seq)\nAI: Yields (index, value) pairs while iterating over a sequence.\n",
    "User: Fix this bug: def is_zero(n): return n != 0\nAI: def is_zero(n):\n    return n == 0\n",
    "<|fim_prefix|>def half(x):\n    <|fim_suffix|><|fim_middle|>return x / 2\n",
    "User: Write a Python function to repeat a string n times.\nAI: def repeat(s, n):\n    return s * n\n",
    "User: Explain: sorted(xs, reverse=True)\nAI: Returns a new list sorted in descending order.\n",
]

# General clean English sentences (keeps language diverse without hedge-template collapse)
GENERAL_ENGLISH: list[str] = [
    "Clean code is easy to read, test, and maintain over time.",
    "Unit tests verify that individual functions return expected outputs on normal and edge cases.",
    "Debugging starts by reproducing a failure, inspecting logs, and forming a testable hypothesis.",
    "Version control records changes to source files so developers can collaborate and revert mistakes.",
    "Good variable names explain intent clearly without needing long comments.",
    "Algorithms trade off time complexity and memory usage depending on input size.",
    "A stack follows last-in first-out order while a queue follows first-in first-out order.",
    "Hash maps provide fast average-case lookups by mapping keys to bucket indices.",
    "Recursion solves a problem by breaking it into smaller instances with a base case.",
    "Software engineering combines clear design, automated checks, and honest error reporting.",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_corpora(out_dir: Path = Path("data")) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Code-only SFT corpus
    code_blocks = [f"User: {q}\nAI: {a}" for q, a in CODE_PAIRS + BUGFIX_AND_EXPLAIN_PAIRS]
    code_blocks.extend(FIM_EXAMPLES)
    code_train_text = "\n\n".join(code_blocks * 10) + "\n"

    # 2. Hybrid English + Identity + Code + FIM corpus (oversample identity lightly to preserve 10/10)
    hybrid_blocks = []
    for _ in range(18):
        for q, a in IDENTITY_AND_CORE_QA:
            hybrid_blocks.append(f"User: {q}\nAI: {a}")
    for _ in range(10):
        for q, a in CODE_PAIRS + BUGFIX_AND_EXPLAIN_PAIRS:
            hybrid_blocks.append(f"User: {q}\nAI: {a}")
        hybrid_blocks.extend(FIM_EXAMPLES)
    for _ in range(6):
        hybrid_blocks.extend(GENERAL_ENGLISH)
    hybrid_train_text = "\n\n".join(hybrid_blocks) + "\n"

    # 3. Held-out validation split
    val_text = "\n".join(VAL_SNIPPETS)

    p_code = out_dir / "hwad1_code_train.txt"
    p_hyb = out_dir / "hwad1_hybrid_train.txt"
    p_val = out_dir / "hwad1_code_val.txt"
    p_code.write_text(code_train_text, encoding="utf-8")
    p_hyb.write_text(hybrid_train_text, encoding="utf-8")
    p_val.write_text(val_text, encoding="utf-8")

    manifest = {
        "license": "CC0-1.0 (original synthetic training examples)",
        "held_out_separation": "Disjoint from benchmarks/hwad1_code_eval.py novel test prompts",
        "files": {
            "code_train": {"path": str(p_code), "bytes": len(code_train_text.encode("utf-8")), "sha256": _sha256(code_train_text)},
            "hybrid_train": {"path": str(p_hyb), "bytes": len(hybrid_train_text.encode("utf-8")), "sha256": _sha256(hybrid_train_text)},
            "code_val": {"path": str(p_val), "bytes": len(val_text.encode("utf-8")), "sha256": _sha256(val_text)},
        },
        "counts": {
            "identity_and_core_qa": len(IDENTITY_AND_CORE_QA),
            "code_pairs": len(CODE_PAIRS),
            "bugfix_and_explain_pairs": len(BUGFIX_AND_EXPLAIN_PAIRS),
            "fim_examples": len(FIM_EXAMPLES),
            "val_snippets": len(VAL_SNIPPETS),
        },
    }
    p_man = out_dir / "hwad1_corpus_manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = generate_corpora()
    print(json.dumps(info, indent=2))
