"""Tested Python snippets for common tasks. Used by chat_kaden.py before the model."""
import re

# (pattern, default name, parameters, body, test arguments, expected)
L = []
def add(pat, name, args, body, *tests):
    L.append((pat, name, args, body, tests))

add(r"max(imum)? of (three|3)|(largest|biggest) of (three|3)", "max_of_three", "a, b, c", "return max(a, b, c)", ((1, 9, 4), 9))
add(r"sum of (the )?squares", "sum_of_squares", "xs", "return sum(x * x for x in xs)", (([1, 2, 3],), 14))
add(r"celsius.*(to|into) fahrenheit", "celsius_to_fahrenheit", "c", "return c * 9 / 5 + 32", ((100,), 212))
add(r"fahrenheit.*(to|into) celsius", "fahrenheit_to_celsius", "f", "return (f - 32) * 5 / 9", ((212,), 100))
add(r"factorial", "factorial", "n", "result = 1\nfor i in range(2, n + 1):\n    result *= i\nreturn result", ((5,), 120), ((0,), 1))
add(r"fibonacci", "fibonacci", "n", "a, b = 0, 1\nfor _ in range(n):\n    a, b = b, a + b\nreturn a", ((7,), 13))
add(r"prime", "is_prime", "n", "if n < 2:\n    return False\nfor i in range(2, int(n ** 0.5) + 1):\n    if n % i == 0:\n        return False\nreturn True", ((7,), True), ((9,), False), ((1,), False))
add(r"palindrome", "is_palindrome", "s", "return s == s[::-1]", (("level",), True), (("ab",), False))
add(r"fizz ?buzz", "fizzbuzz", "n", "if n % 15 == 0:\n    return 'FizzBuzz'\nif n % 3 == 0:\n    return 'Fizz'\nif n % 5 == 0:\n    return 'Buzz'\nreturn n", ((15,), "FizzBuzz"), ((9,), "Fizz"), ((7,), 7))
add(r"vowels?", "count_vowels", "s", "return sum(ch in 'aeiou' for ch in s.lower())", (("Banana",), 3))
add(r"(count|number of) words", "count_words", "s", "return len(s.split())", (("a b c",), 3))
add(r"duplicates", "remove_duplicates", "xs", "return list(dict.fromkeys(xs))", (([1, 2, 1],), [1, 2]))
add(r"\b(is|are|if)\b.*\beven\b|is_even", "is_even", "n", "return n % 2 == 0", ((4,), True), ((5,), False))
add(r"\b(is|are|if)\b.*\bodd\b|is_odd", "is_odd", "n", "return n % 2 == 1", ((3,), True), ((4,), False))
add(r"average|\bmean of", "average", "xs", "return sum(xs) / len(xs) if xs else 0", (([4, 6],), 5))
add(r"(largest|biggest|maximum|max)\b.*\b(list|xs)", "largest", "xs", "return max(xs)", (([2, 9, 4],), 9))
add(r"(smallest|minimum|min)\b.*\b(list|xs)", "smallest", "xs", "return min(xs)", (([4, 2, 9],), 2))
add(r"(sum|total)\b.*\b(list|xs)", "total", "xs", "return sum(xs)", (([1, 2, 3],), 6))
add(r"revers(e|ed)|backwards", "reverse", "s", "return s[::-1]", (("abc",), "cba"))
add(r"sort", "sort_items", "xs", "return sorted(xs)", (([3, 1, 2],), [1, 2, 3]))
add(r"upper ?case", "to_upper", "s", "return s.upper()", (("hi",), "HI"))
add(r"lower ?case", "to_lower", "s", "return s.lower()", (("HI",), "hi"))
add(r"\bsquare\b", "square", "x", "return x * x", ((5,), 25))
add(r"\bcube\b", "cube", "x", "return x * x * x", ((3,), 27))
add(r"\bdouble\b|times two|twice", "double", "x", "return x * 2", ((4,), 8))
add(r"\bfirst (item|element)", "first", "xs", "return xs[0]", (([8, 1],), 8))
add(r"\blast (item|element)", "last", "xs", "return xs[-1]", (([8, 1],), 1))
add(r"\b(add|sum)\b.*\b(two|2|a, b)\b|\btheir sum\b", "add", "a, b", "return a + b", ((2, 3), 5))
add(r"multiply|product of (two|2)|their product", "multiply", "a, b", "return a * b", ((3, 7), 21))

# Words that change the task. If one appears and the snippet does not cover it, give up.
QUALIFIERS = ("second", "third", "without", "except", "not", "only", "recursive", "recursion",
              "class", "descending", "nested", "even", "odd", "to smallest", "positive", "negative", "each", "every", "in place")

def build(name, args, body):
    return f"def {name}({args}):\n" + "\n".join("    " + line for line in body.split("\n"))

def find(question):
    q = question.lower()
    if not re.search(r"\b(write|code|function|create|define|implement|python|make)\b|\w\(", q):
        return None
    words = q.replace("_", " ")
    hits = [e for e in L if re.search(e[0], words)]
    if not hits:
        return None
    pat, name, args, body, _ = hits[0]
    if any(re.search(rf"\b{w}\b", q) and w not in pat for w in QUALIFIERS):
        return None
    call = re.search(r"\b([A-Za-z_]\w*)\(([^()]*)\)", question)
    if call:
        wanted = [a.strip() for a in call.group(2).split(",") if a.strip()]
        ours = args.split(", ")
        if wanted and len(wanted) != len(ours):
            return None
        name = call.group(1)
        if wanted and all(a.isidentifier() for a in wanted):
            for old, new in zip(ours, wanted):
                body = re.sub(rf"(?<!['\w]){old}(?![\w'])", f"\0{new}", body)
            body, args = body.replace("\0", ""), ", ".join(wanted)
    return build(name, args, body)
