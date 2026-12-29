"""Generate 10,000 training examples: maths, verbal, general, cyber, Hinglish.

Synthetic but correct: every answer computed/verified by code, not guessed.
Varied phrasing so the model learns meaning, not one template.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .verbal import ANALOGIES, ANTONYMS, CATEGORIES, SYNONYMS

FACTS = [
    ("What is artificial intelligence?", "Artificial intelligence is technology that lets machines learn, reason and solve problems like humans."),
    ("What is machine learning?", "Machine learning is a part of AI where models learn patterns from data instead of fixed rules."),
    ("What is deep learning?", "Deep learning uses large neural networks with many layers to learn from huge data."),
    ("What is a neural network?", "A neural network is layers of connected units that transform inputs into outputs, learning weights from data."),
    ("What is cybersecurity?", "Cybersecurity protects systems, networks and data from attacks like phishing, malware and hacking."),
    ("What is phishing?", "Phishing is a fake message or website that tricks people into giving passwords or money."),
    ("What is malware?", "Malware is harmful software like virus, trojan and ransomware that damages or steals from a device."),
    ("What is Python?", "Python is a popular programming language known for simple syntax, used in AI, web and automation."),
    ("What is a database?", "A database stores organized data so it can be searched, updated and managed efficiently."),
    ("What is an algorithm?", "An algorithm is a step by step procedure to solve a problem."),
    ("What is the internet?", "The internet is a global network connecting computers so they can share information."),
    ("What is data science?", "Data science uses statistics and programming to find insights from data."),
    ("What is cryptography?", "Cryptography protects information by converting it into secret code using keys."),
    ("What is a password?", "A password is a secret word or phrase used to prove identity. Use long unique passwords."),
    ("How to stay safe online?", "Use strong unique passwords, enable two factor authentication, never share OTP, and verify links before clicking."),
]


def generate(count: int = 10000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    seen: set[str] = set()

    def add(q, a, cat):
        if q not in seen and len(out) < count:
            seen.add(q)
            out.append({"question": q, "answer": a, "category": cat})

    # --- maths: arithmetic (3000) ---
    templates = ["What is {a} {op} {b}?", "Calculate {a} {op} {b}", "{a} {op} {b} = ?",
                 "Find the value of {a} {op} {b}"]
    while len(out) < 3000:
        a, b = rng.randint(2, 999), rng.randint(2, 999)
        op = rng.choice(["+", "-", "*"])
        val = {"+" : a + b, "-": a - b, "*": a * b}[op]
        add(rng.choice(templates).format(a=a, op=op, b=b), f"{a} {op} {b} = {val}", "maths")
    # division + percentage + squares (1500)
    while len(out) < 4500:
        kind = rng.choice(["div", "pct", "sq", "cube", "sqrt"])
        if kind == "div":
            b, val = rng.randint(2, 99), rng.randint(2, 99)
            add(f"What is {b * val} / {b}?", f"{b * val} / {b} = {val}", "maths")
        elif kind == "pct":
            p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 80, 90])
            n = rng.choice([100, 200, 250, 400, 500, 800, 1000, 2000, 5000])
            add(f"What is {p}% of {n}?", f"{p}% of {n} = {p}/100 x {n} = {p * n / 100:g}", "maths")
        elif kind == "sq":
            n = rng.randint(2, 100)
            add(f"What is square of {n}?", f"{n}^2 = {n} x {n} = {n * n}", "maths")
        elif kind == "cube":
            n = rng.randint(2, 30)
            add(f"What is cube of {n}?", f"{n}^3 = {n ** 3}", "maths")
        else:
            n = rng.randint(2, 40)
            add(f"What is square root of {n * n}?", f"sqrt({n * n}) = {n}", "maths")
    # algebra, sequences, average, interest, gcd/lcm, prime (2000)
    while len(out) < 6500:
        kind = rng.choice(["alg", "seq", "avg", "si", "gcd", "prime", "fact"])
        if kind == "alg":
            a, x, b = rng.randint(2, 12), rng.randint(1, 20), rng.randint(1, 30)
            add(f"Solve {a}x + {b} = {a * x + b}", f"{a}x = {a * x} so x = {x}", "maths")
        elif kind == "seq":
            start, step = rng.randint(1, 50), rng.randint(2, 15)
            seq = [start + step * i for i in range(4)]
            add("Next term: " + ", ".join(map(str, seq)),
                f"Difference is {step}. Next term = {seq[-1] + step}", "maths")
        elif kind == "avg":
            nums = [rng.randint(5, 100) for _ in range(rng.choice([3, 4, 5]))]
            add("Average of " + ", ".join(map(str, nums)),
                f"Sum = {sum(nums)}, count = {len(nums)}, average = {sum(nums) / len(nums):g}", "maths")
        elif kind == "si":
            p = rng.choice([1000, 2000, 5000, 10000, 20000])
            r, t = rng.randint(2, 15), rng.randint(1, 5)
            add(f"Simple interest on {p} at {r}% for {t} years?",
                f"SI = {p} x {r} x {t} / 100 = {p * r * t / 100:g}", "maths")
        elif kind == "gcd":
            a, b = rng.randint(4, 200), rng.randint(4, 200)
            add(f"GCD of {a} and {b}?", f"GCD({a}, {b}) = {math.gcd(a, b)}", "maths")
        elif kind == "prime":
            n = rng.randint(2, 200)
            prime = all(n % i for i in range(2, int(n ** 0.5) + 1))
            add(f"Is {n} prime?", f"{n} is {'a prime number' if prime else 'not a prime number'}.", "maths")
        else:
            n = rng.randint(2, 10)
            add(f"Factorial of {n}?", f"{n}! = {math.factorial(n)}", "maths")
    # --- verbal (2000) ---
    words = list(SYNONYMS) + list(ANTONYMS)
    while len(out) < 8500:
        kind = rng.choice(["syn", "ant", "ana", "odd", "vowel", "alpha", "letter", "reverse"])
        if kind == "syn":
            w = rng.choice(list(SYNONYMS))
            add(f"Synonym of {w}?", f"Synonym of {w} is {SYNONYMS[w]}.", "verbal")
        elif kind == "ant":
            w = rng.choice(list(ANTONYMS))
            add(f"Antonym of {w}?", f"Antonym of {w} is {ANTONYMS[w]}.", "verbal")
        elif kind == "ana":
            (a, b, c), d = rng.choice(list(ANALOGIES.items()))
            add(f"{a} : {b} :: {c} : ?", f"{a} : {b} :: {c} : {d}", "verbal")
        elif kind == "odd":
            cats = list(CATEGORIES.items())
            cat, members = rng.choice(cats)
            other = rng.choice([m for name, ms in cats if name != cat for m in ms])
            picks = rng.sample(sorted(members), 3) + [other]
            rng.shuffle(picks)
            add("Odd one out: " + ", ".join(picks),
                f"Odd one out is {other}. Others are {cat}s.", "verbal")
        elif kind == "vowel":
            w = rng.choice(words + ["education", "computer", "security", "intelligence", "network"])
            vowels = [c for c in w if c in "aeiou"]
            add(f"How many vowels in {w}?", f"{w} has {len(vowels)} vowels.", "verbal")
        elif kind == "alpha":
            picks = rng.sample(words, 4)
            add("Alphabetical order: " + ", ".join(picks),
                "Alphabetical order: " + ", ".join(sorted(picks)), "verbal")
        elif kind == "letter":
            start, step = rng.randint(0, 10), rng.choice([1, 2, 3])
            letters = [chr(97 + start + step * i) for i in range(4)]
            add("Next letter: " + ", ".join(l.upper() for l in letters),
                f"Letters jump by {step}. Next letter is {chr(97 + start + step * 4).upper()}.", "verbal")
        else:
            w = rng.choice(words)
            add(f"Reverse of {w}?", f"Reverse of {w} is {w[::-1]}.", "verbal")
    # --- general + cyber + Hinglish (1500) ---
    hinglish = [
        ("Prompt injection kya hai?", "Prompt injection me attacker chhupi instructions se AI ko trick karta hai."),
        ("OTP scam se kaise bache?", "OTP kabhi share mat karo. Fraud ho to 1930 par call karo."),
        ("AI kya hota hai?", "AI matlab Artificial Intelligence, machine jo data se seekhti hai."),
        ("Transformer kya hai?", "Transformer attention based neural network hai, GPT aur Claude isi par bane hain."),
        ("Password strong kaise banaye?", "Lamba password rakho, har site ke liye alag, two factor on karo."),
    ]
    while len(out) < count:
        if rng.random() < 0.4:
            q, a = rng.choice(hinglish)
            add(q, a, "hinglish")
        else:
            q, a = rng.choice(FACTS)
            variant = rng.choice([q, "Explain: " + q, "Tell me, " + q[0].lower() + q[1:],
                                  q.replace("What is", "Define").replace("?", ".")])
            add(variant, a, "general")
        # guarantee progress even with duplicates in small pools
        if len(out) < count and rng.random() < 0.5:
            a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
            add(f"What is {a} + {b}?", f"{a} + {b} = {a + b}", "maths")
    rng.shuffle(out)
    return out[:count]


if __name__ == "__main__":
    data = generate(10000)
    Path("data").mkdir(exist_ok=True)
    Path("data/training_10000.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(data), Counter(d["category"] for d in data))
