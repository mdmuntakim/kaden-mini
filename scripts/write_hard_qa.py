"""Generate a fixed, challenging smoke-test set after training and save raw outputs."""
from __future__ import annotations

import pickle
from pathlib import Path

from ev import gen, m

QUESTIONS = [
    "Write a Python function that returns the longest substring without repeating characters. Explain its time and space complexity.",
    "Implement a binary search that returns the first index of a target in a sorted list with duplicates.",
    "Given a list of intervals, merge all overlapping intervals. Include edge cases.",
    "Write an LRU cache with O(1) get and put operations using a hash map and doubly linked list.",
    "Explain the difference between a process and a thread, including one practical use case for each.",
    "Prove that the sum of the first n odd positive integers is n squared.",
    "Solve 3x + 7 = 31 and verify the result.",
    "A fair coin is tossed four times. What is the probability of exactly two heads? Show the calculation.",
    "Find the time complexity of merge sort and explain why its recurrence is O(n log n).",
    "Write a Python function to detect a cycle in a singly linked list using O(1) extra space.",
    "Explain SQL indexes, including one benefit and one write-performance cost.",
    "What is the difference between a shallow copy and a deep copy in Python?",
    "Implement a function that checks whether two strings are anagrams, ignoring spaces and letter case.",
    "A rectangle has perimeter 30 and width 5. Find its length and area.",
    "Explain why softmax is unchanged when the same constant is added to every logit.",
    "Write a Python function that computes the greatest common divisor using Euclid's algorithm.",
    "Describe the bias-variance tradeoff and how regularization can affect it.",
    "Given a directed graph, describe how to detect whether it contains a cycle.",
    "Compute the derivative of f(x) = 3x^3 - 4x^2 + 2x - 9.",
    "Design a robust file-processing pipeline that handles malformed input, retries transient errors, and logs failures.",
]


def main() -> None:
    checkpoint = Path("ck2.pkl")
    if checkpoint.exists():
        step, params, _, _ = pickle.load(checkpoint.open("rb"))
        m.params = params
    else:
        step = 0
    lines = [f"Kaden Mini post-training question set (optimizer step: {step})", ""]
    for i, question in enumerate(QUESTIONS, 1):
        try:
            answer = gen(question, n=160).strip()
            if not answer:
                answer = "[No non-empty answer generated]"
        except Exception as exc:  # record failures rather than silently hiding them
            answer = f"[Generation error: {type(exc).__name__}: {exc}]"
        lines.extend([f"Q: {question}", f"A: {answer}", ""])
    out = Path("reports/hard_questions_answers.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\\n".join(lines), encoding="utf-8")
    print(f"Wrote {out} with {len(QUESTIONS)} questions.")


if __name__ == "__main__":
    main()
