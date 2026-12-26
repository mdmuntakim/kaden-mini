"""60-prompt held-out coding evaluation suite for hwad-2m (isolated subprocess unit tests).

Covers 10 categories: arithmetic, strings, lists, conditionals, loops, recursion,
dicts, classes, edge_cases, and bug_fix. Reports exact syntax-valid rate and unit-test
pass rate honestly, saving raw generated code and failure reasons.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CODE_EVAL_SUITE = [
    # Arithmetic (8)
    {"id": "ar_1", "cat": "arithmetic", "prompt": "Write a Python function add_two(a, b) that returns a + b.", "test": "assert add_two(3, 5) == 8 and add_two(-2, 7) == 5"},
    {"id": "ar_2", "cat": "arithmetic", "prompt": "Write a Python function sub_two(a, b) that returns a - b.", "test": "assert sub_two(10, 4) == 6 and sub_two(2, 5) == -3"},
    {"id": "ar_3", "cat": "arithmetic", "prompt": "Write a Python function mul_two(a, b) that returns a * b.", "test": "assert mul_two(3, 4) == 12 and mul_two(-2, 5) == -10"},
    {"id": "ar_4", "cat": "arithmetic", "prompt": "Write a Python function double(x) that returns 2 * x.", "test": "assert double(5) == 10 and double(0) == 0"},
    {"id": "ar_5", "cat": "arithmetic", "prompt": "Write a Python function square(x) that returns x squared.", "test": "assert square(4) == 16 and square(-3) == 9"},
    {"id": "ar_6", "cat": "arithmetic", "prompt": "Write a Python function cube(x) that returns x cubed.", "test": "assert cube(3) == 27 and cube(-2) == -8"},
    {"id": "ar_7", "cat": "arithmetic", "prompt": "Write a Python function rect_area(w, h) returning width times height.", "test": "assert rect_area(4, 5) == 20"},
    {"id": "ar_8", "cat": "arithmetic", "prompt": "Write a Python function mins_to_secs(m) converting minutes to seconds.", "test": "assert mins_to_secs(3) == 180 and mins_to_secs(0) == 0"},
    # Strings (8)
    {"id": "st_1", "cat": "strings", "prompt": "Write a Python function rev_str(s) that reverses string s.", "test": "assert rev_str('abc') == 'cba' and rev_str('') == ''"},
    {"id": "st_2", "cat": "strings", "prompt": "Write a Python function to_upper(s) returning uppercase s.", "test": "assert to_upper('hi') == 'HI'"},
    {"id": "st_3", "cat": "strings", "prompt": "Write a Python function to_lower(s) returning lowercase s.", "test": "assert to_lower('HI') == 'hi'"},
    {"id": "st_4", "cat": "strings", "prompt": "Write a Python function is_pal(s) checking if s is a palindrome.", "test": "assert is_pal('racecar') is True and is_pal('dog') is False"},
    {"id": "st_5", "cat": "strings", "prompt": "Write a Python function strip_spaces(s) removing spaces from s.", "test": "assert strip_spaces('a b c') == 'abc'"},
    {"id": "st_6", "cat": "strings", "prompt": "Write a Python function repeat_twice(s) returning s repeated twice.", "test": "assert repeat_twice('ha') == 'haha'"},
    {"id": "st_7", "cat": "strings", "prompt": "Write a Python function greet_name(name) returning 'Hello, ' + name.", "test": "assert greet_name('Ada') == 'Hello, Ada'"},
    {"id": "st_8", "cat": "strings", "prompt": "Write a Python function str_len(s) returning the length of s.", "test": "assert str_len('hello') == 5 and str_len('') == 0"},
    # Lists (8)
    {"id": "li_1", "cat": "lists", "prompt": "Write a Python function sum_nums(nums) returning the sum of nums.", "test": "assert sum_nums([1, 2, 3]) == 6 and sum_nums([]) == 0"},
    {"id": "li_2", "cat": "lists", "prompt": "Write a Python function list_max(nums) returning the maximum.", "test": "assert list_max([3, 9, 2]) == 9"},
    {"id": "li_3", "cat": "lists", "prompt": "Write a Python function list_min(nums) returning the minimum.", "test": "assert list_min([3, 9, 2]) == 2"},
    {"id": "li_4", "cat": "lists", "prompt": "Write a Python function first_item(xs) returning xs[0] or None if empty.", "test": "assert first_item([4, 5]) == 4 and first_item([]) is None"},
    {"id": "li_5", "cat": "lists", "prompt": "Write a Python function last_item(xs) returning xs[-1] or None if empty.", "test": "assert last_item([4, 5]) == 5 and last_item([]) is None"},
    {"id": "li_6", "cat": "lists", "prompt": "Write a Python function sort_asc(nums) returning sorted nums.", "test": "assert sort_asc([3, 1, 2]) == [1, 2, 3]"},
    {"id": "li_7", "cat": "lists", "prompt": "Write a Python function evens_only(nums) returning even numbers.", "test": "assert evens_only([1, 2, 3, 4]) == [2, 4]"},
    {"id": "li_8", "cat": "lists", "prompt": "Write a Python function list_len(xs) returning length of xs.", "test": "assert list_len([1, 2, 3]) == 3 and list_len([]) == 0"},
    # Conditionals (6)
    {"id": "co_1", "cat": "conditionals", "prompt": "Write a Python function is_even(n) returning True if n is even.", "test": "assert is_even(4) is True and is_even(5) is False"},
    {"id": "co_2", "cat": "conditionals", "prompt": "Write a Python function is_odd(n) returning True if n is odd.", "test": "assert is_odd(3) is True and is_odd(4) is False"},
    {"id": "co_3", "cat": "conditionals", "prompt": "Write a Python function is_pos(n) returning True if n > 0.", "test": "assert is_pos(2) is True and is_pos(-1) is False and is_pos(0) is False"},
    {"id": "co_4", "cat": "conditionals", "prompt": "Write a Python function is_zero(n) returning True if n == 0.", "test": "assert is_zero(0) is True and is_zero(3) is False"},
    {"id": "co_5", "cat": "conditionals", "prompt": "Write a Python function max_two(a, b) returning the larger value.", "test": "assert max_two(3, 8) == 8 and max_two(9, 2) == 9"},
    {"id": "co_6", "cat": "conditionals", "prompt": "Write a Python function min_two(a, b) returning the smaller value.", "test": "assert min_two(3, 8) == 3 and min_two(9, 2) == 2"},
    # Loops (5)
    {"id": "lo_1", "cat": "loops", "prompt": "Write a Python function count_evens(nums) counting even integers.", "test": "assert count_evens([1, 2, 4, 5]) == 2"},
    {"id": "lo_2", "cat": "loops", "prompt": "Write a Python function sum_range(n) summing integers 0 to n-1.", "test": "assert sum_range(5) == 10 and sum_range(0) == 0"},
    {"id": "lo_3", "cat": "loops", "prompt": "Write a Python function square_all(nums) squaring every element.", "test": "assert square_all([1, 2, 3]) == [1, 4, 9]"},
    {"id": "lo_4", "cat": "loops", "prompt": "Write a Python function positives(nums) keeping numbers > 0.", "test": "assert positives([-1, 0, 2, 5]) == [2, 5]"},
    {"id": "lo_5", "cat": "loops", "prompt": "Write a Python function count_vowels(s) counting aeiou in s.", "test": "assert count_vowels('hello') == 2 and count_vowels('xyz') == 0"},
    # Recursion (4)
    {"id": "rc_1", "cat": "recursion", "prompt": "Write a Python function fact(n) returning n factorial.", "test": "assert fact(0) == 1 and fact(5) == 120"},
    {"id": "rc_2", "cat": "recursion", "prompt": "Write a Python function fib(n) returning the nth Fibonacci number.", "test": "assert fib(0) == 0 and fib(1) == 1 and fib(6) == 8"},
    {"id": "rc_3", "cat": "recursion", "prompt": "Write a Python function rec_sum(n) summing 1..n recursively.", "test": "assert rec_sum(4) == 10 and rec_sum(0) == 0"},
    {"id": "rc_4", "cat": "recursion", "prompt": "Write a Python function pow_two(n) returning 2**n.", "test": "assert pow_two(0) == 1 and pow_two(4) == 16"},
    # Dicts (4)
    {"id": "di_1", "cat": "dicts", "prompt": "Write a Python function get_or_zero(d, k) returning d.get(k, 0).", "test": "assert get_or_zero({'a': 3}, 'a') == 3 and get_or_zero({}, 'x') == 0"},
    {"id": "di_2", "cat": "dicts", "prompt": "Write a Python function has_key(d, k) returning k in d.", "test": "assert has_key({'a': 1}, 'a') is True and has_key({}, 'a') is False"},
    {"id": "di_3", "cat": "dicts", "prompt": "Write a Python function dict_size(d) returning len(d).", "test": "assert dict_size({'a': 1, 'b': 2}) == 2"},
    {"id": "di_4", "cat": "dicts", "prompt": "Write a Python function key_list(d) returning list(d.keys()).", "test": "assert set(key_list({'a': 1, 'b': 2})) == {'a', 'b'}"},
    # Classes (3)
    {"id": "cl_1", "cat": "classes", "prompt": "Write a Python class Box storing value in self.v.", "test": "assert Box(5).v == 5"},
    {"id": "cl_2", "cat": "classes", "prompt": "Write a Python class Counter starting at 0 with inc() adding 1.", "test": "c = Counter(); c.inc(); assert c.n == 1"},
    {"id": "cl_3", "cat": "classes", "prompt": "Write a Python class Point with attributes x and y.", "test": "p = Point(2, 3); assert p.x == 2 and p.y == 3"},
    # Edge cases (4)
    {"id": "ed_1", "cat": "edge_cases", "prompt": "Write a Python function safe_div(a, b) returning None if b == 0.", "test": "assert safe_div(10, 2) == 5 and safe_div(5, 0) is None"},
    {"id": "ed_2", "cat": "edge_cases", "prompt": "Write a Python function my_abs(x) returning absolute value of x.", "test": "assert my_abs(-7) == 7 and my_abs(4) == 4 and my_abs(0) == 0"},
    {"id": "ed_3", "cat": "edge_cases", "prompt": "Write a Python function clamp(x, lo, hi) clamping x to [lo, hi].", "test": "assert clamp(5, 0, 10) == 5 and clamp(-3, 0, 10) == 0 and clamp(15, 0, 10) == 10"},
    {"id": "ed_4", "cat": "edge_cases", "prompt": "Write a Python function avg(nums) returning 0 if empty else mean.", "test": "assert avg([2, 4]) == 3 and avg([]) == 0"},
    # Bug fixes (10)
    {"id": "bf_1", "cat": "bug_fix", "prompt": "Fix this bug: def inc(x): return x - 1", "test": "assert inc(4) == 5"},
    {"id": "bf_2", "cat": "bug_fix", "prompt": "Fix this bug: def dec(x): return x + 1", "test": "assert dec(4) == 3"},
    {"id": "bf_3", "cat": "bug_fix", "prompt": "Fix this bug: def area(w, h): return w + h", "test": "assert area(3, 5) == 15"},
    {"id": "bf_4", "cat": "bug_fix", "prompt": "Fix this bug: def sq(x): return x + x", "test": "assert sq(5) == 25"},
    {"id": "bf_5", "cat": "bug_fix", "prompt": "Fix this bug: def is_even(n): return n % 2 == 1", "test": "assert is_even(4) is True and is_even(3) is False"},
    {"id": "bf_6", "cat": "bug_fix", "prompt": "Fix this bug: def add(a, b): return a - b", "test": "assert add(2, 3) == 5"},
    {"id": "bf_7", "cat": "bug_fix", "prompt": "Fix this bug: def mul(a, b): return a + b", "test": "assert mul(3, 4) == 12"},
    {"id": "bf_8", "cat": "bug_fix", "prompt": "Fix this bug: def neg(x): return x", "test": "assert neg(5) == -5"},
    {"id": "bf_9", "cat": "bug_fix", "prompt": "Fix this bug: def dbl(x): return x + 2", "test": "assert dbl(5) == 10"},
    {"id": "bf_10", "cat": "bug_fix", "prompt": "Fix this bug: def empty(xs): return len(xs) > 0", "test": "assert empty([]) is True and empty([1]) is False"},
]

FORBIDDEN = {"os", "sys", "subprocess", "socket", "urllib", "http", "shutil", "pathlib"}


def extract_python(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()


def grade_code_item(reply: str, test_code: str, timeout: float = 3.0) -> tuple[bool, bool, str]:
    """Returns (syntax_valid, unit_test_passed, reason)."""
    code = extract_python(reply)
    if not code:
        return False, False, "empty"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in FORBIDDEN for a in node.names):
            return True, False, "forbidden_import"
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in FORBIDDEN:
            return True, False, "forbidden_import"
    script = f"{code}\n\n{test_code}\nprint('PASS_2M')\n"
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "t.py"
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
            if proc.returncode == 0 and "PASS_2M" in proc.stdout:
                return True, True, "ok"
            return True, False, (proc.stderr or "AssertionError").strip().splitlines()[-1][:120]
        except subprocess.TimeoutExpired:
            return True, False, "TimeoutExpired"


def run_code_eval(model_path: Path, out_json: Path, out_txt: Path | None = None, max_new_tokens: int = 64) -> dict:
    from chat_hwad_numpy import generate_text, load_gguf_100k

    model, meta, bpe = load_gguf_100k(model_path)
    syn_ok = pass_ok = 0
    by_cat: dict[str, dict[str, int]] = {}
    rows = []

    for item in CODE_EVAL_SUITE:
        out = generate_text(
            model,
            prompt=f"User: {item['prompt']}\nAI: ",
            bpe=bpe,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_newline=True,
        )
        s_ok, p_ok, reason = grade_code_item(out, item["test"])
        syn_ok += int(s_ok)
        pass_ok += int(p_ok)
        st = by_cat.setdefault(item["cat"], {"syntax": 0, "passed": 0, "total": 0})
        st["total"] += 1
        st["syntax"] += int(s_ok)
        st["passed"] += int(p_ok)
        rows.append({**item, "output": out, "syntax_valid": s_ok, "passed": p_ok, "reason": reason})

    total = len(CODE_EVAL_SUITE)
    rep = {
        "model": str(model_path),
        "params": model.count_params(),
        "total": total,
        "syntax_valid": syn_ok,
        "syntax_rate": round(syn_ok / total, 4),
        "passed": pass_ok,
        "pass_rate": round(pass_ok / total, 4),
        "by_category": by_cat,
        "rows": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if out_txt is not None:
        lines = [f"hwad-2m Coding Eval | model={model_path} | syntax={syn_ok}/{total} | pass={pass_ok}/{total}", "=" * 72]
        for r in rows:
            tag = "PASS" if r["passed"] else ("SYN_ONLY" if r["syntax_valid"] else "SYN_FAIL")
            lines.append(f"[{tag}] ({r['cat']}) {r['prompt']}\n  OUT: {r['output']}  ({r['reason']})")
        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hwad-2m.gguf")
    ap.add_argument("--out-json", default="models/hwad_2m_code_report.json")
    ap.add_argument("--out-txt", default="hwad_2m_code_transcript.txt")
    args = ap.parse_args()
    rep = run_code_eval(Path(args.model), Path(args.out_json), Path(args.out_txt))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
