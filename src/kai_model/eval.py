"""Evaluation benchmark for Kai Model engines.

Generates fresh questions (seeded RNG) with known answers and scores each
engine: maths, verbal, coding, reasoning, scam. Honest scope: this tests the
exact/rule engines on the question types they claim to handle, plus a few
labelled scam/safe messages. It does NOT measure the neural transformer's
free-text quality.

Run: python -m kai_model eval [--n 100] [--seed 42] [--json] [--verbose]
"""
from __future__ import annotations

import json
import math
import random
import re
from fractions import Fraction

from .coding import solve_coding
from .maths import solve_maths
from .reasoning import reason
from .scam import check_scam
from .verbal import ANALOGIES, ANTONYMS, SYNONYMS, solve_verbal
from .verbal import CATEGORIES as VERBAL_CATEGORIES


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(round(x, 4))


def _last_number(text: str | None) -> float | None:
    if not text:
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def _close(got: float | None, want: float, tol: float = 1e-4) -> bool:  # answers may print rounded
    return got is not None and abs(got - want) <= tol * max(1.0, abs(want))


# ---------------- question generators: (question, checker) ----------------

def gen_maths(rng: random.Random):
    kind = rng.choice(["arith", "percent", "square", "cube", "sqrt", "average",
                       "factorial", "prime", "gcd", "lcm", "algebra", "sequence"])
    if kind == "arith":
        a, b = rng.randint(11, 999), rng.randint(11, 999)
        op, fn = rng.choice([("+", lambda x, y: x + y), ("-", lambda x, y: x - y),
                             ("*", lambda x, y: x * y)])
        q, want = f"What is {a} {op} {b}?", fn(a, b)
        return q, lambda ans: _close(_last_number(ans), want)
    if kind == "percent":
        p, n = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75]), rng.randint(40, 5000)
        return f"What is {p}% of {n}?", lambda ans: _close(_last_number(ans), p * n / 100)
    if kind == "square":
        n = rng.randint(3, 99)
        return f"square of {n}", lambda ans: _close(_last_number(ans), n * n)
    if kind == "cube":
        n = rng.randint(3, 30)
        return f"cube of {n}", lambda ans: _close(_last_number(ans), n ** 3)
    if kind == "sqrt":
        n = rng.randint(2, 40)
        return f"square root of {n * n}", lambda ans: _close(_last_number(ans), n)
    if kind == "average":
        nums = [rng.randint(1, 200) for _ in range(rng.randint(3, 5))]
        want = sum(nums) / len(nums)
        return "average of " + ", ".join(map(str, nums)), lambda ans: _close(_last_number(ans), want)
    if kind == "factorial":
        n = rng.randint(3, 10)
        return f"factorial of {n}", lambda ans: _close(_last_number(ans), math.factorial(n))
    if kind == "prime":
        n = rng.randint(2, 200)
        prime = n > 1 and all(n % i for i in range(2, int(n ** 0.5) + 1))
        want = "a prime number" if prime else "not a prime number"
        return f"is {n} prime", lambda ans: bool(ans) and want in ans
    if kind in ("gcd", "lcm"):
        a, b = rng.randint(6, 200), rng.randint(6, 200)
        g = math.gcd(a, b)
        want = g if kind == "gcd" else a * b // g
        return f"{kind} of {a} and {b}", lambda ans: _close(_last_number(ans), want)
    if kind == "algebra":
        a, x, b = rng.randint(2, 15), rng.randint(-20, 30), rng.randint(-40, 40)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        q = f"{a}x {sign} {abs(b)} = {c}"
        return q, lambda ans: _close(_last_number(ans), x)
    # sequence
    start, diff = rng.randint(1, 50), rng.randint(2, 15)
    nums = [start + diff * i for i in range(4)]
    want = nums[-1] + diff
    return "next term: " + ", ".join(map(str, nums)), lambda ans: _close(_last_number(ans), want)


def gen_verbal(rng: random.Random):
    kind = rng.choice(["synonym", "antonym", "analogy", "odd", "alpha",
                       "vowels", "series", "reverse"])
    if kind == "synonym":
        w = rng.choice(list(SYNONYMS))
        return f"synonym of {w}", lambda ans: bool(ans) and SYNONYMS[w] in ans.lower()
    if kind == "antonym":
        w = rng.choice(list(ANTONYMS))
        return f"antonym of {w}", lambda ans: bool(ans) and ANTONYMS[w] in ans.lower()
    if kind == "analogy":
        (a, b, c), want = rng.choice(list(ANALOGIES.items()))
        return f"{a} : {b} :: {c} : ?", lambda ans: bool(ans) and want in ans.lower()
    if kind == "odd":
        cats = list(VERBAL_CATEGORIES.items())
        (cat, members), (_, others) = rng.sample(cats, 2)
        inside = rng.sample(sorted(members), 3)
        odd = rng.choice(sorted(others))
        words = inside + [odd]
        rng.shuffle(words)
        return "odd one out " + " ".join(words), lambda ans: bool(ans) and odd in ans.lower()
    if kind == "alpha":
        words = rng.sample(["banana", "apple", "mango", "zebra", "cat", "dog",
                            "elephant", "kiwi", "grape", "lemon"], 4)
        want = ", ".join(sorted(words))
        return "alphabetical order " + " ".join(words), lambda ans: bool(ans) and want in ans.lower()
    if kind == "vowels":
        w = rng.choice(["education", "computer", "python", "banana", "university",
                        "keyboard", "elephant", "aeroplane", "notebook", "science"])
        want = sum(1 for ch in w if ch in "aeiou")
        return f"how many vowels in {w}", lambda ans: _close(_last_number(ans), want)
    if kind == "series":
        start, step = rng.randint(0, 10), rng.choice([1, 2, 3])
        letters = [chr(ord("a") + start + step * i) for i in range(4)]
        want = chr(ord(letters[-1]) + step).upper()
        return "next letter: " + ", ".join(letters), lambda ans: bool(ans) and want in ans
    w = rng.choice(["kai", "model", "python", "india", "student", "laptop"])
    return f"reverse {w}", lambda ans: bool(ans) and w[::-1] in ans.lower()


CODING_CASES = [
    ("write python code for prime number", "def is_prime"),
    ("python program for fibonacci series", "def fibonacci"),
    ("write code for factorial in python", "def factorial"),
    ("python code palindrome check", "def is_palindrome"),
    ("write python code to reverse string", "[::-1]"),
    ("python bubble sort code", "def bubble_sort"),
    ("write binary search code in python", "def binary_search"),
    ("python calculator program code", "input("),
    ("write python code even odd", "% 2"),
    ("python code multiplication table", "range(1, 11)"),
    ("write code count vowels python", "aeiou"),
    ("python code sum list", "sum(numbers)"),
    ("write python code largest in list", "max(numbers)"),
    ("hello world python code", "Hello, World!"),
    ("write html website code", "<html>"),
    ("python api server code", "HTTPServer"),
    ("Median of two sorted arrays, O(log(m+n)) code", "find_median_sorted_arrays"),
    ("two sum array target code python", "def two_sum"),
]


def gen_coding(rng: random.Random):
    q, token = rng.choice(CODING_CASES)
    return q, lambda ans: bool(ans) and token in ans


def gen_reasoning(rng: random.Random):
    kind = rng.choice(["algebra", "percent", "area", "mean", "fraction",
                       "profit", "interest", "speed", "sequence"])
    if kind == "algebra":
        a, x, b = rng.randint(2, 20), rng.randint(-15, 25), rng.randint(-50, 50)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        q = f"Solve for x: {a}x {sign} {abs(b)} = {c}"
        return q, lambda ans: bool(ans) and f"Answer: x = {_fmt(x)}" in ans and "Check:" in ans
    if kind == "percent":
        p, base = rng.choice([5, 10, 15, 20, 25, 40, 50]), rng.randint(100, 5000)
        return f"What is {p}% of {base}?", \
            lambda ans: bool(ans) and f"Answer: {_fmt(p * base / 100)}" in ans
    if kind == "area":
        length, width = rng.randint(3, 200), rng.randint(3, 200)
        q = f"A rectangle has length {length} cm and width {width} cm. What is its area?"
        return q, lambda ans: bool(ans) and f"Answer: {_fmt(length * width)}" in ans
    if kind == "mean":
        nums = [rng.randint(1, 500) for _ in range(4)]
        want = sum(nums) / 4
        q = "Find the mean of " + ", ".join(map(str, nums))
        return q, lambda ans: bool(ans) and f"Answer: {_fmt(want)}" in ans
    if kind == "fraction":
        a, b, c, d = rng.randint(1, 9), rng.randint(2, 12), rng.randint(1, 9), rng.randint(2, 12)
        want = str(Fraction(a, b) + Fraction(c, d))
        return f"Calculate {a}/{b} + {c}/{d}", \
            lambda ans: bool(ans) and f"Answer: {want}" in ans
    if kind == "profit":
        cp = rng.randint(200, 5000)
        sp = cp + rng.choice([-1, 1]) * rng.randint(10, 800)
        sp = max(sp, 10)
        kind_word = "Profit" if sp >= cp else "Loss"
        q = f"Cost price {cp}, selling price {sp}. Profit or loss?"
        return q, lambda ans: bool(ans) and f"Answer: {kind_word} Rs {_fmt(abs(sp - cp))}" in ans
    if kind == "interest":
        p, r, t = rng.choice([1000, 2000, 5000, 10000]), rng.randint(3, 15), rng.randint(1, 5)
        q = f"Simple interest on {p} at {r}% for {t} years?"
        return q, lambda ans: bool(ans) and f"Interest Rs {_fmt(p * r * t / 100)}" in ans
    if kind == "speed":
        speed, time = rng.randint(20, 120), rng.randint(2, 10)
        q = f"A train travels at speed {speed} km/h for {time} hours. What distance?"
        return q, lambda ans: bool(ans) and f"Answer: {_fmt(speed * time)} km" in ans
    start, diff = rng.randint(1, 40), rng.randint(2, 12)
    nums = [start + diff * i for i in range(4)]
    q = "Find next term in sequence " + ", ".join(map(str, nums))
    return q, lambda ans: bool(ans) and f"Answer: {_fmt(nums[-1] + diff)}" in ans


SCAM_MESSAGES = [
    "Urgent! Your account will be blocked. Share OTP now and click this link bit.ly/xyz",
    "Congratulations you won lottery prize of 500000 rupees, click here to claim",
    "Scan this QR code to receive payment of Rs 5000 immediately",
    "Your KYC will expire today, verify account on this link and share password",
    "Internship selected! Pay registration fee deposit to confirm your job",
    "Turant OTP bhejo warna account band ho jayega, link click karo",
    "You won free money prize, share your PIN and CVV to claim",
    "Buy gift card and share google play code urgently",
]
SAFE_MESSAGES = [
    "Kal college me class 10 baje hai, notes le aana",
    "Meeting tomorrow at 5 pm in the library, bring your laptop",
    "Happy birthday! Party at home on Sunday evening",
    "Your order has been delivered. Thank you for shopping with us",
    "Reminder: maths assignment submit karna hai Friday tak",
    "Train platform number 3 se jayegi, time par pahunch jana",
    "Please review the attached report and share your feedback",
    "Cricket match kal sham 7 baje hai, sab aa jana",
]


def gen_scam(rng: random.Random):
    if rng.random() < 0.5:
        msg = rng.choice(SCAM_MESSAGES)
        return msg, lambda r: r["score"] >= 25  # flagged medium/high
    msg = rng.choice(SAFE_MESSAGES)
    return msg, lambda r: r["score"] < 25  # not flagged


CATEGORIES = {
    "maths": (gen_maths, solve_maths),
    "verbal": (gen_verbal, solve_verbal),
    "coding": (gen_coding, solve_coding),
    "reasoning": (gen_reasoning, reason),
    "scam": (gen_scam, check_scam),
}


def run_eval(n: int = 100, seed: int = 42) -> dict:
    """Score each category on n generated questions. Returns result dict."""
    results = {}
    for name, (gen, solver) in CATEGORIES.items():
        rng = random.Random(f"{seed}-{name}")
        correct, failures = 0, []
        for _ in range(n):
            question, check = gen(rng)
            try:
                answer = solver(question)
                ok = bool(check(answer))
            except Exception as exc:  # engine crash counts as wrong, recorded
                answer, ok = f"ERROR: {exc}", False
            if ok:
                correct += 1
            elif len(failures) < 5:
                failures.append({"question": question,
                                 "answer": str(answer)[:200] if answer else None})
        results[name] = {"correct": correct, "total": n,
                         "accuracy": round(100.0 * correct / n, 1) if n else 0.0,
                         "failures": failures}
    total_correct = sum(r["correct"] for r in results.values())
    total = sum(r["total"] for r in results.values())
    results["overall"] = {"correct": total_correct, "total": total,
                          "accuracy": round(100.0 * total_correct / total, 1) if total else 0.0}
    return results


def format_report(results: dict, verbose: bool = False) -> str:
    lines = ["Kai Model evaluation (generated questions, known answers)",
             "-" * 58]
    for name in CATEGORIES:
        r = results[name]
        lines.append(f"{name:<10} {r['correct']:>4}/{r['total']:<4}  {r['accuracy']:>5.1f}%")
        if verbose:
            for f in r["failures"]:
                lines.append(f"  FAIL: {f['question']!r} -> {f['answer']!r}")
    o = results["overall"]
    lines.append("-" * 58)
    lines.append(f"{'overall':<10} {o['correct']:>4}/{o['total']:<4}  {o['accuracy']:>5.1f}%")
    lines.append("Note: exact/rule engines on claimed question types; "
                 "neural free-text not measured.")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="kai-model eval")
    p.add_argument("--n", type=int, default=100, help="questions per category")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.add_argument("--verbose", action="store_true", help="show sample failures")
    args = p.parse_args(argv)
    results = run_eval(n=args.n, seed=args.seed)
    print(json.dumps(results, indent=2) if args.json
          else format_report(results, verbose=args.verbose))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
