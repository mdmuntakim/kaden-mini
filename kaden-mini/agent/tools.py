"""Deterministic, visibly labeled tools & intent router for hwad1 (zero external deps).

Provides:
- IntentRouter: routes user prompts among identity, factual, math, unit_date,
  web_research, coding, and unknown.
- SafeMathTool: AST-safe arithmetic evaluator (no eval()), percentage calculator,
  and simple word-problem parser. Always returns the explicit computation string.
- UnitDateTool: safe temperature/distance/weight/time conversions and date/time queries.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime
import math
import operator
import re


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}

_SAFE_NAMES = {
    "pi": math.pi,
    "e": math.e,
}


@dataclass
class RouteDecision:
    intent: str
    reason: str


def route_intent(text: str, web_enabled: bool = False) -> RouteDecision:
    """Classify a user prompt into a transparent, auditable route."""
    t = text.strip()
    tl = t.lower()
    if not tl:
        return RouteDecision("unknown", "empty input")

    # 1. Explicit identity / chit-chat
    if re.search(r"^(hi|hello|hey|good morning|good afternoon|good evening|bye|goodbye|thanks|thank you)\b", tl):
        return RouteDecision("identity", "greeting/farewell")
    if re.search(r"\b(who are you|what is your name|what's your name|tell me about yourself|are you human|what can you do|how big are you|why are you called|without a gpu|need pytorch)\b", tl):
        return RouteDecision("identity", "identity/capability question")

    # 2. Math & arithmetic expressions / percentages / word problems
    if _solve_symbolic(t) is not None or _extract_math_task(t) is not None:
        return RouteDecision("math", "arithmetic/percentage/word problem detected")

    # 3. Unit / date / time conversions
    if _handle_unit_or_date(t) is not None:
        return RouteDecision("unit_date", "unit conversion or date/time query")

    # 4. Coding / development tasks
    if re.search(r"\b(write a (?:python|js|function|script|test|class)|fix (?:the )?(?:bug|error|code)|refactor|debug|unit test|run tests|create a file|edit file|repository|codebase|def [a-z_]|function [a-z_]|import [a-z_])\b", tl):
        return RouteDecision("coding", "software engineering/code task")

    # 5. Live web research queries
    if re.search(r"\b(search|look up|google|latest|news|today's|current price|weather in|population of|capital of|who invented|who created|who made|when was|where is|tell me about)\b", tl):
        if web_enabled:
            return RouteDecision("web_research", "fresh/encyclopedic query with --web enabled")
        return RouteDecision("factual", "encyclopedic query (pass --web for live search)")

    # 6. Core known factual definitions
    if re.search(r"\b(transformer|kv-cache|gguf|python|rms\s*norm|rope|qk-norm|swiglu|bpe|tokenizer|perplexity|overfitting|gradient descent)\b", tl):
        return RouteDecision("factual", "AI/CS definition query")

    if re.search(r"^(what|who|when|where|why|how|explain|define|list|describe)\b", tl):
        return RouteDecision("web_research" if web_enabled else "factual", "general question")

    return RouteDecision("unknown", "open-ended or unrecognized prompt")


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_NAMES:
        return float(_SAFE_NAMES[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return float(_SAFE_UNARY[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported expression element.")


def _fmt_num(x: float) -> str:
    if math.isfinite(x) and abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def _extract_math_task(text: str) -> tuple[str, str] | None:
    """Return (expression_label, result_str) or None if not a math query."""
    t = text.strip().rstrip("?.!").strip()
    tl = t.lower()

    # Percentage: "15% of 200" or "20 percent of 80"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?)", tl)
    if m:
        p, base = float(m.group(1)), float(m.group(2))
        val = (p / 100.0) * base
        return f"({p}% of {base}) = ({_fmt_num(p)}/100) * {_fmt_num(base)}", _fmt_num(val)

    # Average: "average of 4, 8, and 12"
    m = re.search(r"average\s+of\s+([0-9.,\s]+(?:and\s+[0-9.]+)?)", tl)
    if m:
        nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))]
        if nums:
            avg = sum(nums) / len(nums)
            return f"sum({nums}) / {len(nums)}", _fmt_num(avg)

    # Square root: "square root of 144"
    m = re.search(r"square\s+root\s+of\s+(-?\d+(?:\.\d+)?)", tl)
    if m:
        n = float(m.group(1))
        if n < 0:
            return f"sqrt({_fmt_num(n)})", "Error: cannot take real square root of a negative number"
        return f"sqrt({_fmt_num(n)})", _fmt_num(math.sqrt(n))

    # Simple word problems: add/subtract/share
    m = re.search(r"have\s+(\d+(?:\.\d+)?).*?(?:buy|get|find|add|gain)\s+(\d+(?:\.\d+)?)", tl)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return f"{_fmt_num(a)} + {_fmt_num(b)}", _fmt_num(a + b)
    m = re.search(r"have\s+(\d+(?:\.\d+)?).*?(?:give away|lose|spend|eat|remove|subtract)\s+(\d+(?:\.\d+)?)", tl)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return f"{_fmt_num(a)} - {_fmt_num(b)}", _fmt_num(a - b)
    m = re.search(r"(?:split|divide|share)\s+(\d+(?:\.\d+)?).*?(?:among|between|into|by)\s+(\d+(?:\.\d+)?)", tl)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if b == 0:
            return f"{_fmt_num(a)} / 0", "Error: division by zero"
        return f"{_fmt_num(a)} / {_fmt_num(b)}", _fmt_num(a / b)

    # Phrase-to-operator normalization
    expr = tl
    for prefix in ("what is ", "what's ", "calculate ", "compute ", "solve ", "evaluate "):
        if expr.startswith(prefix):
            expr = expr[len(prefix):].strip()
    replacements = [
        (" plus ", " + "),
        (" minus ", " - "),
        (" times ", " * "),
        (" multiplied by ", " * "),
        (" divided by ", " / "),
        (" over ", " / "),
        (" to the power of ", " ** "),
    ]
    for old, new in replacements:
        expr = expr.replace(old, new)

    # Check if string is a pure safe arithmetic expression
    if re.fullmatch(r"[\d\s+\-*/().%^a-z]+", expr) and re.search(r"[\d]", expr) and re.search(r"[+\-*/%^]|sqrt|abs|round", expr):
        expr_py = expr.replace("^", "**")
        try:
            tree = ast.parse(expr_py, mode="eval")
            val = _eval_ast(tree)
            return expr_py, _fmt_num(val)
        except ZeroDivisionError:
            return expr_py, "Error: division by zero"
        except Exception:
            return None
    return None



def _solve_symbolic(text: str) -> str | None:
    """Optional SymPy symbolic math handler (derivative, integrate, solve, simplify)."""
    tl = text.strip().rstrip("?.!").lower()
    if not re.search(r"\b(derivative of|differentiate|integrate|simplify|solve)\b", tl):
        return None
    try:
        import sympy as sp
    except ImportError:
        return None
    x = sp.Symbol("x")
    try:
        m = re.search(r"(?:derivative of|differentiate)\s+(.+)", tl)
        if m:
            expr = sp.sympify(m.group(1).replace("^", "**"))
            return f"[Tool: sympy] d/dx({expr}) = {sp.diff(expr, x)}"
        m = re.search(r"integrate\s+(.+)", tl)
        if m:
            expr = sp.sympify(m.group(1).replace("^", "**"))
            return f"[Tool: sympy] integral({expr}) dx = {sp.integrate(expr, x)} + C"
        m = re.search(r"simplify\s+(.+)", tl)
        if m:
            expr = sp.sympify(m.group(1).replace("^", "**"))
            return f"[Tool: sympy] simplify({expr}) = {sp.simplify(expr)}"
        m = re.search(r"solve\s+(.+?)\s*=\s*(.+)", tl)
        if m:
            lhs = sp.sympify(m.group(1).replace("^", "**"))
            rhs = sp.sympify(m.group(2).replace("^", "**"))
            sols = sp.solve(sp.Eq(lhs, rhs), x)
            return f"[Tool: sympy] solve({lhs} = {rhs}, x) -> {sols}"
    except Exception:
        return None
    return None

def solve_math(text: str) -> str | None:
    sym = _solve_symbolic(text)
    if sym is not None:
        return sym
    task = _extract_math_task(text)
    if task is None:
        return None
    expr, res = task
    if res.startswith("Error:"):
        return f"[Tool: calculator] {expr} -> {res}"
    return f"[Tool: calculator] {expr} = {res}"


def _handle_unit_or_date(text: str) -> str | None:
    tl = text.strip().lower().rstrip("?.!")

    # Date / time queries
    if re.search(r"\b(what time is it|current time|what is the date|today's date|what day is it)\b", tl):
        now = datetime.now()
        return f"[Tool: clock] {now.strftime('%A, %Y-%m-%d %H:%M:%S')} (local system time)"

    # Temperature
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees\s*)?(c|celsius)\s+to\s+(f|fahrenheit)", tl)
    if m:
        c = float(m.group(1))
        f = c * 9.0 / 5.0 + 32.0
        return f"[Tool: unit_converter] {_fmt_num(c)} C = {_fmt_num(f)} F"
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees\s*)?(f|fahrenheit)\s+to\s+(c|celsius)", tl)
    if m:
        f = float(m.group(1))
        c = (f - 32.0) * 5.0 / 9.0
        return f"[Tool: unit_converter] {_fmt_num(f)} F = {_fmt_num(c)} C"

    # Distance
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(km|kilometers?)\s+to\s+(mi|miles?)", tl)
    if m:
        km = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(km)} km = {_fmt_num(km * 0.621371)} miles"
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(mi|miles?)\s+to\s+(km|kilometers?)", tl)
    if m:
        mi = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(mi)} miles = {_fmt_num(mi / 0.621371)} km"

    # Weight
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(kg|kilograms?)\s+to\s+(lb|lbs|pounds?)", tl)
    if m:
        kg = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(kg)} kg = {_fmt_num(kg * 2.20462)} lb"
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(lb|lbs|pounds?)\s+to\s+(kg|kilograms?)", tl)
    if m:
        lb = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(lb)} lb = {_fmt_num(lb / 2.20462)} kg"

    # Time conversions
    m = re.search(r"(\d+(?:\.\d+)?)\s*hours?\s+to\s+minutes?", tl)
    if m:
        h = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(h)} hours = {_fmt_num(h * 60)} minutes"
    m = re.search(r"(\d+(?:\.\d+)?)\s*days?\s+to\s+hours?", tl)
    if m:
        d = float(m.group(1))
        return f"[Tool: unit_converter] {_fmt_num(d)} days = {_fmt_num(d * 24)} hours"

    return None


def solve_unit_or_date(text: str) -> str | None:
    return _handle_unit_or_date(text)
