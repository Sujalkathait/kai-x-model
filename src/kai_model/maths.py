"""Exact maths engine — perfect calculation, with steps.

Why separate from the neural model? Language models predict probable
tokens; arithmetic needs exactness. GPT/Claude also use calculators/tools
for this. Kai Model = transformer (language) + maths engine (exact).
"""
from __future__ import annotations

import ast
import math
import operator
import re
from fractions import Fraction

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow,
       ast.USub: operator.neg, ast.UAdd: operator.pos,
       ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def _fmt(x) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return f"{x:g}" if isinstance(x, float) else str(x)


def solve_maths(question: str) -> str | None:
    """Return exact answer with steps, or None if not a maths question."""
    q = question.strip().lower().rstrip("?").strip()
    q = re.sub(r"^(calculate|compute|solve|what is|find|value of)\s+", "", q)

    # percentage: 20% of 500 / 15 percent of 200
    m = re.match(r"([\d.]+)\s*(?:%|percent)\s+of\s+([\d.]+)", q)
    if m:
        p, n = float(m.group(1)), float(m.group(2))
        return f"{_fmt(p)}% of {_fmt(n)} = {_fmt(p)}/100 x {_fmt(n)} = {_fmt(p * n / 100)}"
    # simple interest
    m = re.search(r"simple interest.*?(\d+(?:\.\d+)?).*?(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*year", q)
    if m:
        p, r, t = map(float, m.groups())
        si = p * r * t / 100
        return f"SI = P x R x T / 100 = {_fmt(p)} x {_fmt(r)} x {_fmt(t)} / 100 = {_fmt(si)}. Amount = {_fmt(p + si)}"
    # square / cube / sqrt
    m = re.match(r"square of\s+([\d.]+)", q)
    if m:
        n = float(m.group(1)); return f"{_fmt(n)}^2 = {_fmt(n)} x {_fmt(n)} = {_fmt(n * n)}"
    m = re.match(r"cube of\s+([\d.]+)", q)
    if m:
        n = float(m.group(1)); return f"{_fmt(n)}^3 = {_fmt(n ** 3)}"
    m = re.match(r"(?:square root of|sqrt)\s*\(?([\d.]+)\)?", q)
    if m:
        n = float(m.group(1)); return f"sqrt({_fmt(n)}) = {_fmt(math.sqrt(n))}"
    # average
    m = re.match(r"average of\s+([\d.,\s]+)", q)
    if m:
        nums = [float(x) for x in re.findall(r"[\d.]+", m.group(1))]
        return f"Average = ({' + '.join(_fmt(n) for n in nums)}) / {len(nums)} = {_fmt(sum(nums) / len(nums))}"
    # factorial
    m = re.match(r"factorial of\s+(\d+)|(\d+)!", q)
    if m:
        n = int(m.group(1) or m.group(2))
        return f"{n}! = {' x '.join(str(i) for i in range(1, n + 1))} = {math.factorial(n)}" if n <= 12 else f"{n}! = {math.factorial(n)}"
    # prime check
    m = re.match(r"is\s+(\d+)\s+(?:a\s+)?prime", q)
    if m:
        n = int(m.group(1))
        prime = n > 1 and all(n % i for i in range(2, int(n ** 0.5) + 1))
        return f"{n} is {'a prime number' if prime else 'not a prime number'}."
    # gcd / lcm
    m = re.match(r"(gcd|hcf|lcm) of\s+(\d+)\s+(?:and|,)\s+(\d+)", q)
    if m:
        a, b = int(m.group(2)), int(m.group(3))
        g = math.gcd(a, b)
        return f"GCD({a}, {b}) = {g}" if m.group(1) in ("gcd", "hcf") else f"LCM({a}, {b}) = {a * b // g}"
    # linear equation ax + b = c
    m = re.match(r"([\d.]*)\s*x\s*([+-]\s*[\d.]+)?\s*=\s*([+-]?[\d.]+)", q.replace(" ", " ").strip())
    if m and "x" in q:
        a = float(m.group(1)) if m.group(1) else 1.0
        b = float(m.group(2).replace(" ", "")) if m.group(2) else 0.0
        c = float(m.group(3))
        return f"{_fmt(a)}x {'+' if b >= 0 else '-'} {_fmt(abs(b))} = {_fmt(c)} -> {_fmt(a)}x = {_fmt(c - b)} -> x = {_fmt((c - b) / a)}"
    # sequence next term: 2, 4, 6, 8
    m = re.match(r"(?:next term|sequence)?\s*:?\s*(\d+(?:\s*,\s*\d+){2,})", q)
    if m:
        nums = [int(x) for x in m.group(1).split(",")]
        diffs = [b - a for a, b in zip(nums, nums[1:])]
        if len(set(diffs)) == 1:
            return f"Difference is {diffs[0]} each time. Next term = {nums[-1]} + {diffs[0]} = {nums[-1] + diffs[0]}"
        ratios = [Fraction(b, a) for a, b in zip(nums, nums[1:]) if a]
        if len(set(ratios)) == 1:
            return f"Each term x {ratios[0]}. Next term = {nums[-1] * ratios[0]}"
    # plain arithmetic expression
    expr = q.replace("x", "*").replace("×", "*").replace("÷", "/").replace("^", "**")
    if re.fullmatch(r"[\d\s.+\-*/()\%]+", expr) and re.search(r"\d\s*[-+*/%]\s*\d", expr):
        try:
            value = _eval(ast.parse(expr, mode="eval"))
            return f"{expr.strip()} = {_fmt(value)}"
        except (ValueError, SyntaxError, ZeroDivisionError):
            return None
    return None
