#!/usr/bin/env python3
"""Premium Instruction SFT corpus generator for Kaden Mini 10M.

Produces strictly separated train.jsonl and val.jsonl with clean single-turn
(question, answer) pairs covering:
  - Identity & honest self-knowledge (Kaden Mini 10M, Q4_0 .tbin)
  - English grammar correction & clear writing
  - Logic & step-by-step reasoning
  - Math (arithmetic, percentages, algebra, geometry, calculus, rate problems)
  - Python coding, algorithms, & debugging
  - Core science & computer science

Zero duplicate leakage between train and val splits.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

QA = Tuple[str, str, str]  # (category, question, answer)


def _core_examples() -> List[QA]:
    ex: List[QA] = [
        # Identity
        ("identity", "Who are you?", "I am Kaden Mini, a 10M-parameter language model quantized to Q4_0 .tbin format for fast local inference."),
        ("identity", "What is your name?", "My name is Kaden Mini. I am a compact 10M-parameter assistant designed to run quickly on CPU."),
        ("identity", "What format are you saved in?", "I am saved in the Q4_0 .tbin v1.1 container format with CRC32C integrity verification and an embedded BPE tokenizer."),
        ("identity", "Can you beat huge frontier models?", "No. At 10 million parameters, I am much smaller than billion-parameter models. I aim to give concise, clear answers on core math, grammar, logic, and Python."),
        ("identity", "How are you running so fast?", "My Q4_0 weights run through a C++20 AVX2+FMA packed-nibble kernel with KV-caching, keeping memory small and token generation fast."),

        # Grammar & Writing
        ("grammar", "Fix the grammar: He go to school every day and don't like reading.", "He goes to school every day and doesn't like reading."),
        ("grammar", "Fix the grammar: She don't have no time for games.", "She doesn't have any time for games."),
        ("grammar", "Fix the grammar: Me and him went to the store yesterday.", "He and I went to the store yesterday."),
        ("grammar", "Fix the grammar: Their going to there house over they're.", "They're going to their house over there."),
        ("grammar", "Fix the grammar: The list of items are on the table.", "The list of items is on the table."),
        ("grammar", "Fix the grammar: Between you and I, this plan is good.", "Between you and me, this plan is good."),
        ("grammar", "Fix the grammar: I have went to Paris twice.", "I have gone to Paris twice."),
        ("grammar", "Fix the grammar: Each of the students have a book.", "Each of the students has a book."),
        ("grammar", "Fix the grammar: Its a nice day to walk it's dog.", "It's a nice day to walk its dog."),
        ("grammar", "Fix the grammar: Less people came to the event than expected.", "Fewer people came to the event than expected."),
        ("grammar", "Rewrite in active voice: The ball was kicked by the boy.", "The boy kicked the ball."),
        ("grammar", "Rewrite in active voice: The report was written by Sara.", "Sara wrote the report."),
        ("grammar", "Correct the punctuation: However I did not agree with him", "However, I did not agree with him."),
        ("grammar", "Fix the grammar: If I was you, I would study more.", "If I were you, I would study more."),
        ("grammar", "Fix the grammar: He is more smarter than his brother.", "He is smarter than his brother."),
        ("grammar", "Fix the grammar: Neither of the answers are correct.", "Neither of the answers is correct."),
        ("grammar", "Fix the grammar: She run faster than anyone in the team.", "She runs faster than anyone on the team."),
        ("grammar", "Fix the grammar: They was happy about the good news.", "They were happy about the good news."),

        # Logic & Step-by-Step Reasoning
        ("logic", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
         "Let ball = x. Then bat = x + 1.00. So x + (x + 1.00) = 1.10 -> 2x = 0.10 -> x = 0.05. The ball costs $0.05 (5 cents), and the bat costs $1.05."),
        ("logic", "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain briefly.",
         "No. The flowers that fade quickly might not include any roses, so it does not logically follow."),
        ("logic", "All A are B. All B are C. Does it follow that all A are C?",
         "Yes. By transitivity, since every A is inside B and every B is inside C, every A must be in C."),
        ("logic", "If it rains, the ground gets wet. The ground is wet. Does it mean it rained?",
         "No. That is affirming the consequent. The ground could be wet from a sprinkler or melted snow."),
        ("logic", "If it rains, the ground gets wet. The ground is dry. What can we conclude?",
         "It did not rain. By modus tollens, if the consequence is false, the premise must also be false."),
        ("logic", "You pass the person in second place in a race. What place are you in?",
         "You are in second place, because you took the position of the person you passed."),
        ("logic", "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets?",
         "5 minutes. Each machine makes 1 widget every 5 minutes, so 100 machines working in parallel make 100 widgets in 5 minutes."),
        ("logic", "A lily pad doubles in size every day. If it takes 48 days to cover a lake, when is it half full?",
         "Day 47. Since it doubles every day, it must have been half the size the day before it became full."),
        ("logic", "Which weighs more: a pound of feathers or a pound of steel?",
         "They weigh the same: both weigh exactly one pound."),
        ("logic", "Mary's father has 5 daughters: Nana, Nene, Nini, Nono. What is the fifth daughter's name?",
         "Mary. The question starts with 'Mary's father.'"),
        ("logic", "A rooster lays an egg on a sloped roof. Which way does it roll?",
         "Neither way. Roosters do not lay eggs."),
        ("logic", "Some cats are black. No black things fly. Does it follow that some cats do not fly?",
         "Yes. The cats that are black cannot fly, so at least some cats do not fly."),

        # Science & CS
        ("science", "Explain why the sky is blue in one simple sentence.",
         "Sunlight scatters off gases in Earth's atmosphere, and shorter blue wavelengths scatter much more than longer red wavelengths."),
        ("science", "What causes seasons on Earth?",
         "Seasons happen because Earth's axis is tilted about 23.5 degrees as it orbits the Sun, changing how directly sunlight hits each hemisphere."),
        ("science", "What is photosynthesis?",
         "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and release oxygen."),
        ("science", "What is the boiling point of water at sea level?",
         "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea level pressure."),
        ("science", "What is an atom made of?",
         "An atom has a nucleus of protons and neutrons surrounded by a cloud of negatively charged electrons."),
        ("science", "What is gravity?",
         "Gravity is the attractive force between objects with mass, pulling them toward each other."),
        ("cs", "What is a KV-cache in a transformer?",
         "A KV-cache stores previously computed key and value tensors so autoregressive decoding does not recompute past tokens."),
        ("cs", "What is the time complexity of binary search?",
         "Binary search runs in O(log n) time and O(1) extra space on a sorted array."),
        ("cs", "What is the difference between a list and a tuple in Python?",
         "A list is mutable (can be modified after creation), while a tuple is immutable (cannot be changed after creation)."),
        ("cs", "What is overfitting in machine learning?",
         "Overfitting happens when a model memorizes training data instead of learning general patterns, causing training loss to drop while validation loss rises."),
        ("cs", "How do you prevent overfitting?",
         "Use more diverse training data, regularization like weight decay or dropout, early stopping at the best validation loss, and a held-out test set."),
        ("cs", "What is Q4_0 quantization?",
         "Q4_0 stores weights as 4-bit integers in blocks of 32 with one shared FP16 scale per block, shrinking model size and speeding up CPU memory bandwidth."),

        # Core Math (key reasoning templates)
        ("math", "What is 25% of 200, plus 15?",
         "25% of 200 = 0.25 * 200 = 50. Then 50 + 15 = 65. Answer: 65."),
        ("math", "Solve for x: 3x + 5 = 20",
         "Subtract 5 from both sides: 3x = 15. Divide by 3: x = 5. Answer: x = 5."),
        ("math", "A right triangle has legs of length 3 and 4. What is the length of the hypotenuse?",
         "By the Pythagorean theorem: c^2 = 3^2 + 4^2 = 9 + 16 = 25. Taking the square root gives c = 5. Answer: 5."),
        ("math", "What is the derivative of f(x) = x^3 + 2x?",
         "Using the power rule: d/dx(x^3) = 3x^2 and d/dx(2x) = 2. Answer: f'(x) = 3x^2 + 2."),
        ("math", "If a train travels 60 mph for 2.5 hours, how far does it travel?",
         "Distance = speed * time = 60 * 2.5 = 150 miles. Answer: 150 miles."),
        ("math", "What is the derivative of x^n?",
         "By the power rule, d/dx(x^n) = n * x^(n - 1)."),
        ("math", "What is the area of a circle with radius r?",
         "The area of a circle is A = pi * r^2."),
        ("math", "What is the quadratic formula?",
         "For ax^2 + bx + c = 0, x = (-b +/- sqrt(b^2 - 4ac)) / (2a)."),

        # Core Python Coding
        ("python", "Write a Python function to reverse a string without using slicing [::-1].",
         "```python\ndef reverse_string(s):\n    out = []\n    for i in range(len(s) - 1, -1, -1):\n        out.append(s[i])\n    return ''.join(out)\n```"),
        ("python", "Write a Python function for binary search on a sorted list.",
         "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("python", "Write a Python function to check if a number is prime.",
         "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
        ("python", "Write a Python function to compute the factorial of n.",
         "```python\ndef factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n```"),
        ("python", "Write a Python function to check if a string is a palindrome.",
         "```python\ndef is_palindrome(s):\n    clean = ''.join(c.lower() for c in s if c.isalnum())\n    return clean == clean[::-1]\n```"),
        ("python", "Write a Python function to return the first n Fibonacci numbers.",
         "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n```"),
        ("python", "Write a Python function to find the maximum value in a list without max().",
         "```python\ndef find_max(nums):\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best\n```"),
        ("python", "Write a Python function to count vowels in a string.",
         "```python\ndef count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```"),
        ("python", "Write a Python function to sum all even numbers in a list.",
         "```python\ndef sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```"),
        ("python", "Write a Python function to remove duplicates from a list while preserving order.",
         "```python\ndef dedupe(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```"),
        ("python", "Write a Python function to flatten a 2D list.",
         "```python\ndef flatten(matrix):\n    return [x for row in matrix for x in row]\n```"),
        ("python", "Write a Python function to check if two strings are anagrams.",
         "```python\ndef is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())\n```"),
    ]
    return ex


def _generate_parametric_math(rng: random.Random) -> List[QA]:
    out: List[QA] = []
    # 1. Percentages + offset
    for _ in range(180):
        pct = rng.choice([10, 20, 25, 30, 40, 50, 75])
        base = rng.choice([40, 60, 80, 100, 120, 160, 200, 240, 300, 400])
        add = rng.randint(5, 50)
        part = (pct * base) // 100
        ans = part + add
        out.append((
            "math",
            f"What is {pct}% of {base}, plus {add}?",
            f"{pct}% of {base} = {part}. Then {part} + {add} = {ans}. Answer: {ans}."
        ))
    # 2. Linear equations ax + b = c
    for _ in range(220):
        a = rng.randint(2, 9)
        x = rng.randint(-12, 20)
        b = rng.randint(1, 25)
        c = a * x + b
        out.append((
            "math",
            f"Solve for x: {a}x + {b} = {c}",
            f"Subtract {b} from both sides: {a}x = {c - b}. Divide by {a}: x = {x}. Answer: x = {x}."
        ))
    # 3. Distance = speed * time
    for _ in range(120):
        spd = rng.choice([30, 40, 45, 50, 55, 60, 65, 70, 80])
        hrs = rng.choice([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
        dist = spd * hrs
        dist_s = str(int(dist)) if dist == int(dist) else f"{dist:.1f}"
        out.append((
            "math",
            f"If a train travels {spd} mph for {hrs} hours, how far does it travel?",
            f"Distance = speed * time = {spd} * {hrs} = {dist_s} miles. Answer: {dist_s} miles."
        ))
    # 4. Pythagorean triples
    triples = [(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25), (9, 12, 15), (12, 16, 20), (15, 20, 25)]
    for a, b, c in triples:
        out.append((
            "math",
            f"A right triangle has legs of length {a} and {b}. What is the length of the hypotenuse?",
            f"By the Pythagorean theorem: c^2 = {a}^2 + {b}^2 = {a*a} + {b*b} = {c*c}. So c = {c}. Answer: {c}."
        ))
    # 5. Power rule derivatives
    for _ in range(120):
        p = rng.randint(2, 6)
        k = rng.randint(1, 9)
        p_term = f"{p}x^{p-1}" if p - 1 > 1 else f"{p}x"
        out.append((
            "math",
            f"What is the derivative of f(x) = x^{p} + {k}x?",
            f"Using the power rule: d/dx(x^{p}) = {p_term} and d/dx({k}x) = {k}. Answer: f'(x) = {p_term} + {k}."
        ))
    # 6. Arithmetic (add/sub/mul)
    for _ in range(200):
        a = rng.randint(10, 150)
        b = rng.randint(5, 90)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            out.append(("math", f"What is {a} + {b}?", f"{a} + {b} = {a + b}. Answer: {a + b}."))
        elif op == "-":
            out.append(("math", f"What is {a} - {b}?", f"{a} - {b} = {a - b}. Answer: {a - b}."))
        else:
            b2 = rng.randint(2, 15)
            out.append(("math", f"What is {a} * {b2}?", f"{a} * {b2} = {a * b2}. Answer: {a * b2}."))
    return out


def _generate_parametric_python(rng: random.Random) -> List[QA]:
    out: List[QA] = []
    for k in range(1, 15):
        out.append((
            "python",
            f"Write a Python function to add {k} to a number x.",
            f"```python\ndef add_{k}(x):\n    return x + {k}\n```"
        ))
        out.append((
            "python",
            f"Write a Python function to multiply a number x by {k + 1}.",
            f"```python\ndef mul_{k + 1}(x):\n    return x * {k + 1}\n```"
        ))
    for _ in range(40):
        name = rng.choice(["square", "cube", "double", "triple", "negate", "is_even", "is_odd"])
        if name == "square":
            out.append(("python", "Write a Python function named square that returns x squared.", "```python\ndef square(x):\n    return x * x\n```"))
        elif name == "cube":
            out.append(("python", "Write a Python function named cube that returns x cubed.", "```python\ndef cube(x):\n    return x ** 3\n```"))
        elif name == "double":
            out.append(("python", "Write a Python function named double that doubles x.", "```python\ndef double(x):\n    return 2 * x\n```"))
        elif name == "triple":
            out.append(("python", "Write a Python function named triple that triples x.", "```python\ndef triple(x):\n    return 3 * x\n```"))
        elif name == "negate":
            out.append(("python", "Write a Python function named negate that negates x.", "```python\ndef negate(x):\n    return -x\n```"))
        elif name == "is_even":
            out.append(("python", "Write a Python function to check if n is even.", "```python\ndef is_even(n):\n    return n % 2 == 0\n```"))
        else:
            out.append(("python", "Write a Python function to check if n is odd.", "```python\ndef is_odd(n):\n    return n % 2 != 0\n```"))
    return out


def _dedupe(items: List[QA]) -> List[QA]:
    seen = set()
    out = []
    for cat, q, a in items:
        key = q.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((cat, q.strip(), a.strip()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/sft_premium")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    core = _core_examples()
    gen = _generate_parametric_math(rng) + _generate_parametric_python(rng)
    all_items = _dedupe(core + gen)

    # Split: keep 15% of parametric items strictly held out in val.jsonl
    # Core benchmark-style items go in train so we also test parametric generalization on unseen val!
    core_keys = {q.strip().lower() for _, q, _ in core}
    train_items: List[QA] = [x for x in all_items if x[1].strip().lower() in core_keys]
    param_items: List[QA] = [x for x in all_items if x[1].strip().lower() not in core_keys]
    rng.shuffle(param_items)
    n_val = max(40, int(len(param_items) * 0.15))
    val_items = param_items[:n_val]
    train_items.extend(param_items[n_val:])
    rng.shuffle(train_items)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_items), ("val.jsonl", val_items)):
        p = out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for cat, q, a in rows:
                f.write(json.dumps({"category": cat, "question": q, "answer": a}, ensure_ascii=False) + "\n")
    summary = {
        "train_count": len(train_items),
        "val_count": len(val_items),
        "total_unique": len(all_items),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
