#!/usr/bin/env python3
"""Build Kaden Mini 10M Super-Corpus: English Grammar + Verified Python + Verified Math."""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
from pathlib import Path
from typing import List


def _qa(user: str, assistant: str) -> str:
    return f"<|user|>\n{user.strip()}\n<|assistant|>\n{assistant.strip()}\n<|end|>"


def _verify_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def build_python_examples(rng: random.Random) -> List[str]:
    examples: List[str] = []
    snippets = [
        ("Write a Python function to reverse a string.", "def reverse_string(text: str) -> str:\n    return text[::-1]", "Slice stepping with -1 reverses a string in O(n) time."),
        ("Write a Python function to check if a string is a palindrome.", "def is_palindrome(text: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]", "This ignores case and non-alphanumeric characters."),
        ("Write binary search in Python.", "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1", "Binary search runs in O(log n) time on a sorted list."),
        ("Write merge sort in Python.", "def merge_sort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    out.extend(left[i:])\n    out.extend(right[j:])\n    return out", "Merge sort is stable and runs in O(n log n) time."),
        ("Write quicksort in Python.", "def quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)", "Three-way partitioning handles duplicate values cleanly."),
        ("Write a Python function to compute the n-th Fibonacci number iteratively.", "def fibonacci(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a", "Iterative Fibonacci uses O(n) time and O(1) space."),
        ("Write a Python function to compute factorial.", "def factorial(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result", "Multiplies integers from 2 up to n."),
        ("Write a Python function to check if a number is prime.", "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n in (2, 3):\n        return True\n    if n % 2 == 0 or n % 3 == 0:\n        return False\n    i = 5\n    while i * i <= n:\n        if n % i == 0 or n % (i + 2) == 0:\n            return False\n        i += 6\n    return True", "Trial division with 6k +/- 1 runs in O(sqrt(n)) time."),
        ("Write the Sieve of Eratosthenes in Python.", "def sieve(limit: int) -> list[int]:\n    if limit < 2:\n        return []\n    prime = [True] * (limit + 1)\n    prime[0] = prime[1] = False\n    p = 2\n    while p * p <= limit:\n        if prime[p]:\n            for m in range(p * p, limit + 1, p):\n                prime[m] = False\n        p += 1\n    return [i for i, ok in enumerate(prime) if ok]", "Generates all primes up to limit in O(n log log n) time."),
        ("Solve Two Sum in Python in O(n) time.", "def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n    seen: dict[int, int] = {}\n    for i, x in enumerate(nums):\n        need = target - x\n        if need in seen:\n            return seen[need], i\n        seen[x] = i\n    return None", "A hash map stores previously seen numbers and their indices."),
        ("Write a Python function to flatten nested lists.", "def flatten(items):\n    out = []\n    for item in items:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out", "Recursively unpacks nested list elements while preserving order."),
        ("Write a Python function to check balanced parentheses.", "def is_balanced(expr: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in expr:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack", "Uses a stack to match opening and closing brackets."),
        ("Implement an LRU cache class in Python.", "from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = OrderedDict()\n\n    def get(self, key):\n        if key not in self.cache:\n            return -1\n        self.cache.move_to_end(key)\n        return self.cache[key]\n\n    def put(self, key, value) -> None:\n        if key in self.cache:\n            self.cache.move_to_end(key)\n        self.cache[key] = value\n        if len(self.cache) > self.capacity:\n            self.cache.popitem(last=False)", "OrderedDict supports O(1) get and put with LRU eviction."),
        ("Write breadth-first search (BFS) in Python.", "from collections import deque\n\ndef bfs(graph: dict, start):\n    visited = {start}\n    order = []\n    q = deque([start])\n    while q:\n        node = q.popleft()\n        order.append(node)\n        for nxt in graph.get(node, []):\n            if nxt not in visited:\n                visited.add(nxt)\n                q.append(nxt)\n    return order", "BFS explores nodes level by level using a FIFO queue."),
        ("Write depth-first search (DFS) in Python.", "def dfs(graph: dict, start):\n    visited = set()\n    order = []\n    stack = [start]\n    while stack:\n        node = stack.pop()\n        if node in visited:\n            continue\n        visited.add(node)\n        order.append(node)\n        for nxt in reversed(graph.get(node, [])):\n            if nxt not in visited:\n                stack.append(nxt)\n    return order", "Iterative DFS avoids recursion depth limits on large graphs."),
        ("Implement Dijkstra shortest path in Python.", "import heapq\n\ndef dijkstra(graph: dict, start):\n    dist = {start: 0.0}\n    pq = [(0.0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist", "Uses a min-heap for O((V + E) log V) shortest paths with non-negative weights."),
        ("Write a Python decorator to time a function.", "import functools\nimport time\n\ndef timed(fn):\n    @functools.wraps(fn)\n    def wrapper(*args, **kwargs):\n        t0 = time.perf_counter()\n        try:\n            return fn(*args, **kwargs)\n        finally:\n            dt = (time.perf_counter() - t0) * 1000.0\n            print(f'{fn.__name__} took {dt:.2f} ms')\n    return wrapper", "functools.wraps preserves the wrapped function's name and docstring."),
        ("Write a Python function to compute matrix multiplication without NumPy.", "def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n    rows, inner, cols = len(a), len(b), len(b[0])\n    out = [[0.0] * cols for _ in range(rows)]\n    for i in range(rows):\n        for k in range(inner):\n            aik = a[i][k]\n            for j in range(cols):\n                out[i][j] += aik * b[k][j]\n    return out", "Loop order i-k-j is more cache-friendly than i-j-k."),
        ("Write a Python function to compute the Levenshtein edit distance.", "def edit_distance(a: str, b: str) -> int:\n    m, n = len(a), len(b)\n    dp = list(range(n + 1))\n    for i in range(1, m + 1):\n        prev = dp[0]\n        dp[0] = i\n        for j in range(1, n + 1):\n            cur = dp[j]\n            cost = 0 if a[i - 1] == b[j - 1] else 1\n            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)\n            prev = cur\n    return dp[n]", "Uses O(n) rolling space dynamic programming."),
        ("Write a Python function to group anagrams together.", "from collections import defaultdict\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)\n    for w in words:\n        groups[tuple(sorted(w))].append(w)\n    return list(groups.values())", "Words sharing the same sorted characters are anagrams."),
        ("Write a Python function to find the maximum subarray sum (Kadane's algorithm).", "def max_subarray(nums: list[int]) -> int:\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best", "Kadane's algorithm runs in O(n) time and O(1) space."),
        ("Write a Python function to read and write JSON safely.", "import json\nfrom pathlib import Path\n\ndef save_json(path: str | Path, data: dict) -> None:\n    p = Path(path)\n    p.write_text(json.dumps(data, indent=2), encoding='utf-8')\n\ndef load_json(path: str | Path) -> dict:\n    return json.loads(Path(path).read_text(encoding='utf-8'))", "Always specify UTF-8 encoding explicitly when reading or writing text files."),
        ("Write a Python function to compute GCD and LCM using Euclid's algorithm.", "def gcd(a: int, b: int) -> int:\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a\n\ndef lcm(a: int, b: int) -> int:\n    if a == 0 or b == 0:\n        return 0\n    return abs(a * b) // gcd(a, b)", "Euclid's algorithm computes the greatest common divisor in O(log min(a, b)) steps."),
        ("Write a Python function to count word frequencies in text.", "from collections import Counter\nimport re\n\ndef word_freq(text: str) -> dict[str, int]:\n    words = re.findall(r'[a-zA-Z0-9]+', text.lower())\n    return dict(Counter(words))", "Normalizing to lowercase avoids counting the same word twice."),
    ]
    for prompt, code, expl in snippets:
        assert _verify_python(code), f"Syntax error in snippet: {prompt}"
        examples.append(_qa(prompt, f"```python\n{code}\n```\n\n{expl}"))
    for _ in range(180):
        fn = rng.choice(["add_values", "multiply_values", "safe_divide", "clamp", "mean", "variance", "normalize"])
        if fn == "clamp":
            lo, hi = rng.randint(-100, 0), rng.randint(1, 100)
            code = f"def clamp(x: float, lo: float = {lo}, hi: float = {hi}) -> float:\n    return max(lo, min(hi, x))"
            prompt = f"Write a Python function clamp that bounds a value between {lo} and {hi}."
        elif fn == "safe_divide":
            default = rng.choice([0.0, None])
            code = f"def safe_divide(a: float, b: float, default={default!r}):\n    return default if b == 0 else a / b"
            prompt = f"Write a Python function safe_divide that returns {default} when dividing by zero."
        elif fn == "mean":
            code = "def mean(values: list[float]) -> float:\n    if not values:\n        raise ValueError('values must not be empty')\n    return sum(values) / len(values)"
            prompt = "Write a Python function to calculate the arithmetic mean of a list."
        elif fn == "variance":
            code = "def variance(values: list[float]) -> float:\n    if not values:\n        raise ValueError('values must not be empty')\n    m = sum(values) / len(values)\n    return sum((x - m) ** 2 for x in values) / len(values)"
            prompt = "Write a Python function to calculate the population variance of a list."
        elif fn == "normalize":
            code = "def normalize(values: list[float]) -> list[float]:\n    lo, hi = min(values), max(values)\n    if hi == lo:\n        return [0.0 for _ in values]\n    return [(x - lo) / (hi - lo) for x in values]"
            prompt = "Write a Python function for min-max normalization."
        else:
            k = rng.randint(2, 12)
            op = "+" if fn == "add_values" else "*"
            code = f"def transform(x: int) -> int:\n    return x {op} {k}"
            prompt = f"Write a Python function transform(x) that returns x {op} {k}."
        assert _verify_python(code)
        examples.append(_qa(prompt, f"```python\n{code}\n```"))
    return examples


def build_math_examples(rng: random.Random) -> List[str]:
    examples: List[str] = []
    for _ in range(320):
        a, b = rng.randint(2, 500), rng.randint(2, 99)
        op = rng.choice(["+", "-", "*", "//"])
        if op == "+":
            examples.append(_qa(f"What is {a} + {b}?", f"{a} + {b} = {a+b}."))
        elif op == "-":
            if b > a:
                a, b = b, a
            examples.append(_qa(f"What is {a} - {b}?", f"{a} - {b} = {a-b}."))
        elif op == "*":
            a, b = rng.randint(2, 60), rng.randint(2, 40)
            examples.append(_qa(f"Calculate {a} x {b}.", f"{a} x {b} = {a*b}."))
        else:
            q_val, b = rng.randint(2, 50), rng.randint(2, 25)
            a = q_val * b
            examples.append(_qa(f"What is {a} / {b}?", f"Since {b} x {q_val} = {a}, we have {a} / {b} = {q_val}."))
    for _ in range(120):
        pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75])
        base = rng.randint(2, 40) * 20
        ans = base * pct / 100
        ans_str = str(int(ans)) if ans == int(ans) else f"{ans:.2f}"
        examples.append(_qa(f"What is {pct}% of {base}?", f"Step 1: Convert {pct}% to decimal: {pct/100:.2f}.\nStep 2: Multiply: {pct/100:.2f} x {base} = {ans_str}.\nAnswer: {ans_str}."))
    for _ in range(160):
        a, x, b = rng.randint(2, 12), rng.randint(-15, 20), rng.randint(-30, 30)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        examples.append(_qa(f"Solve for x: {a}x {sign} {abs(b)} = {c}", f"Step 1: {a}x = {c} {'-' if b >= 0 else '+'} {abs(b)} = {a*x}.\nStep 2: x = {a*x} / {a} = {x}.\nAnswer: x = {x}."))
    for _ in range(100):
        r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
        b, c = -(r1 + r2), r1 * r2
        b_str = f"+ {b}x" if b > 0 else (f"- {abs(b)}x" if b < 0 else "")
        c_str = f"+ {c}" if c > 0 else (f"- {abs(c)}" if c < 0 else "")
        roots = sorted({r1, r2})
        root_str = f"x = {roots[0]}" if len(roots) == 1 else f"x = {roots[0]} or x = {roots[1]}"
        examples.append(_qa(f"Solve the quadratic equation: x^2 {b_str} {c_str} = 0", f"Factor as (x - ({r1}))(x - ({r2})) = 0.\nSetting each factor to zero gives {root_str}."))
    for _ in range(100):
        kind = rng.choice(["rect", "tri", "circle", "pyth"])
        if kind == "rect":
            w, h = rng.randint(2, 30), rng.randint(2, 30)
            examples.append(_qa(f"Find the area and perimeter of a rectangle with width {w} and height {h}.", f"Area = {w} x {h} = {w*h}.\nPerimeter = 2 x ({w} + {h}) = {2*(w+h)}."))
        elif kind == "tri":
            b, h = rng.randint(2, 20) * 2, rng.randint(2, 25)
            examples.append(_qa(f"Find the area of a triangle with base {b} and height {h}.", f"Area = (1/2) x {b} x {h} = {(b*h)//2}."))
        elif kind == "circle":
            r = rng.randint(1, 20)
            examples.append(_qa(f"Find the area and circumference of a circle with radius {r}.", f"Area = {r*r}pi ≈ {math.pi*r*r:.2f}.\nCircumference = {2*r}pi ≈ {2*math.pi*r:.2f}."))
        else:
            a, b, c = rng.choice([(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25), (9, 12, 15)])
            examples.append(_qa(f"A right triangle has legs {a} and {b}. Find the hypotenuse.", f"c^2 = {a}^2 + {b}^2 = {a*a} + {b*b} = {c*c}, so c = {c}."))
    for _ in range(100):
        kind = rng.choice(["gcd", "lcm", "comb", "pow"])
        if kind == "gcd":
            a, b = rng.randint(12, 120), rng.randint(12, 120)
            examples.append(_qa(f"What is gcd({a}, {b})?", f"gcd({a}, {b}) = {math.gcd(a, b)}."))
        elif kind == "lcm":
            a, b = rng.randint(3, 24), rng.randint(3, 24)
            examples.append(_qa(f"What is lcm({a}, {b})?", f"lcm({a}, {b}) = {math.lcm(a, b)}."))
        elif kind == "comb":
            n = rng.randint(4, 10)
            k = rng.randint(1, n - 1)
            examples.append(_qa(f"Compute C({n}, {k}).", f"C({n}, {k}) = {n}! / ({k}! x {n-k}!) = {math.comb(n, k)}."))
        else:
            base, exp = rng.randint(2, 12), rng.randint(2, 5)
            examples.append(_qa(f"Evaluate {base}^{exp}.", f"{base}^{exp} = {base**exp}."))
    calc_pairs = [
        ("What is the derivative of x^n?", "By the power rule, d/dx(x^n) = n * x^(n - 1)."),
        ("What is the derivative of sin(x)?", "d/dx(sin(x)) = cos(x)."),
        ("What is the derivative of cos(x)?", "d/dx(cos(x)) = -sin(x)."),
        ("What is the derivative of e^x?", "d/dx(e^x) = e^x."),
        ("What is the derivative of ln(x)?", "For x > 0, d/dx(ln(x)) = 1 / x."),
        ("What is the integral of x^n dx for n != -1?", "The integral of x^n dx is x^(n + 1) / (n + 1) + C."),
        ("What is the product rule in calculus?", "If y = f(x)g(x), then y' = f'(x)g(x) + f(x)g'(x)."),
        ("What is the chain rule in calculus?", "If y = f(g(x)), then dy/dx = f'(g(x)) * g'(x)."),
        ("State the quadratic formula.", "For ax^2 + bx + c = 0 with a != 0, x = (-b +/- sqrt(b^2 - 4ac)) / (2a)."),
        ("What is Bayes' theorem?", "P(A|B) = P(B|A) * P(A) / P(B), provided P(B) > 0."),
    ]
    for q, a in calc_pairs:
        examples.append(_qa(q, a))
    return examples


def build_grammar_examples() -> List[str]:
    pairs = [
        ("Who are you?", "I am Kaden Mini, a compact 10-million-parameter generative AI model trained on English grammar, Python programming, and mathematics."),
        ("Fix the grammar: He go to school every day.", "He goes to school every day."),
        ("Fix the grammar: She don't like rainy mornings.", "She doesn't like rainy mornings."),
        ("Fix the grammar: Their going to the library later.", "They're going to the library later."),
        ("Fix the grammar: The dogs runs fast in the park.", "The dogs run fast in the park."),
        ("Fix the grammar: I have went to the store yesterday.", "I went to the store yesterday."),
        ("Explain the difference between 'its' and 'it's'.", "'Its' is a possessive pronoun showing ownership, while 'it's' is a contraction meaning 'it is' or 'it has'."),
        ("Explain the difference between 'affect' and 'effect'.", "'Affect' is usually a verb meaning to influence something, while 'effect' is usually a noun meaning the result of a change."),
        ("What makes a complete English sentence?", "A complete sentence needs a subject, a verb, and a complete thought, starting with a capital letter and ending with punctuation."),
        ("Explain time complexity O(log n) in simple English.", "O(log n) means the work grows very slowly because each step cuts the remaining problem size in half, as in binary search."),
        ("What is recursion?", "Recursion is when a function calls itself on a smaller subproblem until it reaches a base case that stops the calls."),
        ("What is an API?", "An API (Application Programming Interface) is a defined set of rules that lets two software programs communicate with each other."),
        ("How do you write clean Python code?", "Use clear names, small focused functions, type hints, docstrings, consistent indentation, explicit error handling, and automated tests."),
    ]
    return [_qa(u, a) for u, a in pairs]


def build_supercorpus(data_dir: Path, out_path: Path, seed: int = 42, repeat_structured: int = 3) -> dict:
    rng = random.Random(seed)
    chunks: List[str] = []
    existing_files = ["hwad1_train.txt", "hwad1_code_train.txt", "hwad1_hybrid_train.txt", "hwad_10m_lm_prose.txt", "hwad_english_stories.txt"]
    loaded_files = []
    for name in existing_files:
        fp = data_dir / name
        if fp.exists():
            text = fp.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                chunks.append(text)
                loaded_files.append(f"{name} ({len(text):,} chars)")
    py_ex = build_python_examples(rng)
    math_ex = build_math_examples(rng)
    gram_ex = build_grammar_examples()
    structured = py_ex + math_ex + gram_ex
    for _ in range(repeat_structured):
        rng.shuffle(structured)
        chunks.append("\n\n".join(structured))
    full_text = "\n\n".join(chunks) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")
    return {"out_path": str(out_path), "total_chars": len(full_text), "total_bytes": out_path.stat().st_size, "loaded_repo_files": loaded_files, "python_qa_count": len(py_ex), "math_qa_count": len(math_ex), "grammar_qa_count": len(gram_ex), "repeat_structured": repeat_structured}


def main():
    ap = argparse.ArgumentParser(description="Build Kaden Mini 10M Super-Corpus")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="data/kaden_10m_supercorpus.txt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat-structured", type=int, default=3)
    args = ap.parse_args()
    print(json.dumps(build_supercorpus(Path(args.data_dir), Path(args.out), seed=args.seed, repeat_structured=args.repeat_structured), indent=2))


if __name__ == "__main__":
    main()
