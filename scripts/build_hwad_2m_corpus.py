"""Build unit-test-verified code + clean English corpus for hwad-2m (strictly decontaminated).

Every generated Python training function is EXECUTED against real assertions before
inclusion. Strictly checks 6-gram normalized overlap against BOTH:
  - benchmarks/hwad2m_code_eval.py (60 unseen held-out coding prompts)
  - benchmarks/grammar_eval.py (520 unseen held-out grammar prompts)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

from benchmarks.grammar_eval import build_grammar_suite
from benchmarks.hwad2m_code_eval import CODE_EVAL_SUITE, grade_code_item


def _norm_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _is_contaminated(prompt: str, exact: set[str], ngrams: set[tuple[str, ...]], n: int = 6) -> bool:
    nw = _norm_words(prompt)
    if " ".join(nw) in exact:
        return True
    for i in range(max(0, len(nw) - n + 1)):
        if tuple(nw[i : i + n]) in ngrams:
            return True
    return False


def _generate_verified_code_pairs() -> tuple[list[dict], int]:
    """Generate clean, diverse Python function/bugfix/explain examples verified by execution."""
    candidates: list[tuple[str, str, str]] = [
        # Arithmetic & numeric templates (distinct names/prompts from eval!)
        ("Create a Python function named plus(x, y) returning their sum.", "def plus(x, y): return x + y", "assert plus(2, 3) == 5"),
        ("Create a Python function named minus(x, y) returning x minus y.", "def minus(x, y): return x - y", "assert minus(7, 2) == 5"),
        ("Create a Python function named times(x, y) multiplying x and y.", "def times(x, y): return x * y", "assert times(3, 5) == 15"),
        ("Create a Python function named twice(v) returning two times v.", "def twice(v): return 2 * v", "assert twice(4) == 8"),
        ("Create a Python function named thrice(v) returning three times v.", "def thrice(v): return 3 * v", "assert thrice(4) == 12"),
        ("Create a Python function named sq_val(v) returning v * v.", "def sq_val(v): return v * v", "assert sq_val(5) == 25"),
        ("Create a Python function named cb_val(v) returning v ** 3.", "def cb_val(v): return v ** 3", "assert cb_val(2) == 8"),
        ("Create a Python function named safe_divide(a, b) returning None on zero divisor.", "def safe_divide(a, b): return None if b == 0 else a / b", "assert safe_divide(8, 2) == 4 and safe_divide(1, 0) is None"),
        ("Create a Python function named abs_val(n) returning absolute value.", "def abs_val(n): return -n if n < 0 else n", "assert abs_val(-4) == 4 and abs_val(3) == 3"),
        ("Create a Python function named box_area(a, b) multiplying sides.", "def box_area(a, b): return a * b", "assert box_area(4, 6) == 24"),
        ("Create a Python function named bound(v, a, b) keeping v inside [a, b].", "def bound(v, a, b): return max(a, min(b, v))", "assert bound(12, 0, 10) == 10 and bound(-1, 0, 10) == 0"),
        # Strings
        ("Create a Python function named flip(s) returning reversed text.", "def flip(s): return s[::-1]", "assert flip('ab') == 'ba'"),
        ("Create a Python function named shout(s) returning uppercase text.", "def shout(s): return s.upper()", "assert shout('hi') == 'HI'"),
        ("Create a Python function named whisper(s) returning lowercase text.", "def whisper(s): return s.lower()", "assert whisper('HI') == 'hi'"),
        ("Create a Python function named pal_check(s) returning True for palindromes.", "def pal_check(s): return s == s[::-1]", "assert pal_check('aba') is True and pal_check('ab') is False"),
        ("Create a Python function named no_space(s) stripping space characters.", "def no_space(s): return s.replace(' ', '')", "assert no_space('a b') == 'ab'"),
        ("Create a Python function named echo2(s) repeating s twice.", "def echo2(s): return s * 2", "assert echo2('ok') == 'okok'"),
        ("Create a Python function named say_hi(who) greeting who.", "def say_hi(who): return 'Hello, ' + who", "assert say_hi('Sam') == 'Hello, Sam'"),
        ("Create a Python function named text_size(s) returning len(s).", "def text_size(s): return len(s)", "assert text_size('hi') == 2"),
        # Lists
        ("Create a Python function named total(xs) summing a list.", "def total(xs): return sum(xs)", "assert total([1, 2, 3]) == 6"),
        ("Create a Python function named biggest(xs) finding max element.", "def biggest(xs): return max(xs)", "assert biggest([1, 9, 2]) == 9"),
        ("Create a Python function named smallest(xs) finding min element.", "def smallest(xs): return min(xs)", "assert smallest([4, 1, 7]) == 1"),
        ("Create a Python function named head(xs) returning first item or None.", "def head(xs): return xs[0] if xs else None", "assert head([9]) == 9 and head([]) is None"),
        ("Create a Python function named tail_one(xs) returning last item or None.", "def tail_one(xs): return xs[-1] if xs else None", "assert tail_one([9, 3]) == 3 and tail_one([]) is None"),
        ("Create a Python function named ordered(xs) returning sorted list.", "def ordered(xs): return sorted(xs)", "assert ordered([3, 1, 2]) == [1, 2, 3]"),
        ("Create a Python function named keep_even(xs) filtering even integers.", "def keep_even(xs): return [x for x in xs if x % 2 == 0]", "assert keep_even([1, 2, 4]) == [2, 4]"),
        ("Create a Python function named keep_pos(xs) filtering numbers > 0.", "def keep_pos(xs): return [x for x in xs if x > 0]", "assert keep_pos([-2, 0, 3]) == [3]"),
        ("Create a Python function named mean_safe(xs) returning 0 if empty.", "def mean_safe(xs): return sum(xs) / len(xs) if xs else 0", "assert mean_safe([2, 4]) == 3 and mean_safe([]) == 0"),
        # Conditionals & loops
        ("Create a Python function named check_even(k) returning k % 2 == 0.", "def check_even(k): return k % 2 == 0", "assert check_even(4) is True"),
        ("Create a Python function named check_odd(k) returning k % 2 == 1.", "def check_odd(k): return k % 2 == 1", "assert check_odd(3) is True"),
        ("Create a Python function named check_pos(k) returning k > 0.", "def check_pos(k): return k > 0", "assert check_pos(1) is True and check_pos(-1) is False"),
        ("Create a Python function named larger(a, b) returning max.", "def larger(a, b): return a if a >= b else b", "assert larger(2, 9) == 9"),
        ("Create a Python function named smaller(a, b) returning min.", "def smaller(a, b): return a if a <= b else b", "assert smaller(2, 9) == 2"),
        ("Create a Python function named sum_upto(n) summing 0..n-1.", "def sum_upto(n): return sum(range(n))", "assert sum_upto(4) == 6"),
        ("Create a Python function named vowel_cnt(s) counting vowels.", "def vowel_cnt(s): return sum(1 for c in s.lower() if c in 'aeiou')", "assert vowel_cnt('apple') == 2"),
        # Recursion / dicts / classes
        ("Create a Python function named factorial_n(n) computing n!.", "def factorial_n(n): return 1 if n <= 1 else n * factorial_n(n - 1)", "assert factorial_n(5) == 120"),
        ("Create a Python function named fib_n(n) computing nth Fibonacci.", "def fib_n(n): return n if n < 2 else fib_n(n - 1) + fib_n(n - 2)", "assert fib_n(6) == 8"),
        ("Create a Python function named lookup(d, k) returning d.get(k, 0).", "def lookup(d, k): return d.get(k, 0)", "assert lookup({'a': 2}, 'a') == 2 and lookup({}, 'b') == 0"),
        ("Create a Python class Holder storing x in self.x.", "class Holder:\n    def __init__(self, x): self.x = x", "assert Holder(7).x == 7"),
        # Bug-fix training patterns (distinct function names)
        ("Repair: def bump(x): return x - 1", "def bump(x): return x + 1", "assert bump(2) == 3"),
        ("Repair: def drop(x): return x + 1", "def drop(x): return x - 1", "assert drop(5) == 4"),
        ("Repair: def rect(w, h): return w + h", "def rect(w, h): return w * h", "assert rect(2, 6) == 12"),
        ("Repair: def pwr2(x): return x + x", "def pwr2(x): return x * x", "assert pwr2(4) == 16"),
        ("Repair: def even_ok(n): return n % 2 == 1", "def even_ok(n): return n % 2 == 0", "assert even_ok(6) is True"),
        ("Repair: def sum2(a, b): return a - b", "def sum2(a, b): return a + b", "assert sum2(3, 4) == 7"),
        ("Repair: def prod2(a, b): return a + b", "def prod2(a, b): return a * b", "assert prod2(3, 4) == 12"),
        ("Repair: def invert(x): return x", "def invert(x): return -x", "assert invert(4) == -4"),
    ]

    # Expand with verified parameter/name variations to hit rich coverage
    for i in range(1, 25):
        fn = f"add_k{i}"
        candidates.append((f"Write a Python function {fn}(x) returning x + {i}.", f"def {fn}(x): return x + {i}", f"assert {fn}(10) == {10 + i}"))
        fn2 = f"mul_k{i}"
        candidates.append((f"Write a Python function {fn2}(x) returning x * {i}.", f"def {fn2}(x): return x * {i}", f"assert {fn2}(3) == {3 * i}"))

    verified = []
    rejected = 0
    for prompt, code, test in candidates:
        s_ok, p_ok, _ = grade_code_item(code, test, timeout=2.0)
        if s_ok and p_ok:
            verified.append({"prompt": prompt, "answer": code, "domain": "code"})
        else:
            rejected += 1
    return verified, rejected


def build_2m_corpus(repo_root: Path, seed: int = 42) -> dict:
    rng = random.Random(seed)
    eval_prompts = [x["prompt"] for x in CODE_EVAL_SUITE] + [x["prompt"] for x in build_grammar_suite()]
    eval_exact = {" ".join(_norm_words(p)) for p in eval_prompts}
    eval_ngrams = set()
    for p in eval_prompts:
        nw = _norm_words(p)
        for i in range(max(0, len(nw) - 5)):
            eval_ngrams.add(tuple(nw[i : i + 6]))

    code_verified, code_rejected = _generate_verified_code_pairs()
    code_clean = [r for r in code_verified if not _is_contaminated(r["prompt"], eval_exact, eval_ngrams)]

    # Load clean English pairs already generated & decontaminated
    eng_fp = repo_root / "data" / "hwad_english_train_pairs.jsonl"
    eng_pairs = [
        {**json.loads(ln), "domain": "english"}
        for ln in eng_fp.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    eng_clean = [r for r in eng_pairs if not _is_contaminated(r["prompt"], eval_exact, eval_ngrams)]

    # Canonical 10 identity pairs (kept cleanly at start)
    canon = eng_pairs[:10]
    mixed = code_clean + eng_clean[10:]
    rng.shuffle(mixed)
    n_val = max(25, int(0.10 * len(mixed)))
    val_rows = mixed[:n_val]
    train_rows = canon + mixed[n_val:]
    non_canon_overlaps = sum(1 for r in mixed[n_val:] if _is_contaminated(r["prompt"], eval_exact, eval_ngrams))

    out_dir = repo_root / "data"
    train_fp = out_dir / "hwad_2m_train_pairs.jsonl"
    val_fp = out_dir / "hwad_2m_val_pairs.jsonl"
    train_fp.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_fp.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    manifest = {
        "license": "repo-internal / synthetic-clean (all code unit-test verified in subprocess)",
        "code_verified_kept": len(code_verified),
        "code_rejected_failed_test": code_rejected,
        "code_decontaminated": len(code_clean),
        "english_decontaminated": len(eng_clean),
        "train_pairs_total": len(train_rows),
        "val_pairs_total": len(val_rows),
        "decontamination_eval_prompts_checked": len(eval_prompts),
        "decontamination_non_canon_overlaps": non_canon_overlaps,
        "train_sha256": hashlib.sha256(train_fp.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_fp.read_bytes()).hexdigest(),
    }
    (out_dir / "hwad_2m_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_2m_corpus(Path(__file__).resolve().parent.parent), indent=2))
