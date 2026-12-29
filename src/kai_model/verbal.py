"""Verbal reasoning engine: synonyms, antonyms, analogies, odd-one-out,
letter series, alphabetical order, vowel counting. Exact where possible."""
from __future__ import annotations

import re

SYNONYMS = {
    "happy": "joyful", "big": "large", "small": "tiny", "fast": "quick",
    "smart": "intelligent", "brave": "courageous", "begin": "start",
    "end": "finish", "buy": "purchase", "ask": "inquire", "show": "display",
    "strong": "powerful", "weak": "feeble", "rich": "wealthy", "poor": "needy",
    "difficult": "hard", "easy": "simple", "beautiful": "lovely",
    "angry": "furious", "sad": "unhappy", "important": "significant",
}
ANTONYMS = {
    "happy": "sad", "big": "small", "fast": "slow", "hot": "cold",
    "day": "night", "good": "bad", "rich": "poor", "strong": "weak",
    "begin": "end", "buy": "sell", "love": "hate", "high": "low",
    "early": "late", "easy": "difficult", "light": "dark", "open": "close",
    "win": "lose", "true": "false", "brave": "cowardly", "ancient": "modern",
}
ANALOGIES = {
    ("cat", "kitten", "dog"): "puppy", ("bird", "nest", "bee"): "hive",
    ("book", "read", "pen"): "write", ("doctor", "hospital", "teacher"): "school",
    ("hot", "cold", "day"): "night", ("king", "queen", "man"): "woman",
    ("water", "thirst", "food"): "hunger", ("eye", "see", "ear"): "hear",
    ("car", "road", "train"): "track", ("fish", "water", "bird"): "sky",
}
CATEGORIES = {
    "fruit": {"apple", "banana", "mango", "grape", "orange", "pear"},
    "animal": {"dog", "cat", "lion", "tiger", "elephant", "horse"},
    "colour": {"red", "blue", "green", "yellow", "black", "white"},
    "vehicle": {"car", "bus", "train", "bike", "truck", "cycle"},
    "subject": {"maths", "science", "english", "history", "physics", "chemistry"},
}


def solve_verbal(question: str) -> str | None:
    q = question.strip().lower().rstrip("?").strip()
    m = re.match(r"synonym of\s+(\w+)", q)
    if m:
        w = m.group(1)
        return f"Synonym of {w} is {SYNONYMS[w]}." if w in SYNONYMS else None
    m = re.match(r"antonym of\s+(\w+)|opposite of\s+(\w+)", q)
    if m:
        w = m.group(1) or m.group(2)
        return f"Antonym of {w} is {ANTONYMS[w]}." if w in ANTONYMS else None
    # analogy: cat : kitten :: dog : ?
    m = re.match(r"(\w+)\s*:\s*(\w+)\s*::\s*(\w+)\s*:\s*\??", q)
    if m:
        key = (m.group(1), m.group(2), m.group(3))
        if key in ANALOGIES:
            return f"{key[0]} : {key[1]} :: {key[2]} : {ANALOGIES[key]}"
        return None
    # odd one out: odd one out apple banana mango car
    m = re.match(r"odd one out[:\s]+(.+)", q)
    if m:
        words = re.findall(r"[a-z]+", m.group(1))
        for cat, members in CATEGORIES.items():
            inside = [w for w in words if w in members]
            outside = [w for w in words if w not in members]
            if len(inside) >= 2 and len(outside) == 1:
                return f"Odd one out is {outside[0]}. Others are {cat}s."
        return None
    # alphabetical order
    m = re.match(r"alphabetical order[:\s]+(.+)", q)
    if m:
        words = re.findall(r"[a-z]+", m.group(1))
        return "Alphabetical order: " + ", ".join(sorted(words))
    # vowel count
    m = re.match(r"(?:how many )?vowels in\s+(\w+)", q)
    if m:
        w = m.group(1)
        vowels = [c for c in w if c in "aeiou"]
        return f"{w} has {len(vowels)} vowels: {', '.join(vowels)}"
    # letter series: A, C, E, G
    m = re.match(r"(?:next letter|letter series)?\s*:?\s*([a-z](?:\s*,\s*[a-z]){2,})", q)
    if m:
        letters = [c.strip() for c in m.group(1).split(",")]
        steps = [ord(b) - ord(a) for a, b in zip(letters, letters[1:])]
        if len(set(steps)) == 1:
            nxt = chr(ord(letters[-1]) + steps[0])
            return f"Letters jump by {steps[0]}. Next letter is {nxt.upper()}."
    # reverse word
    m = re.match(r"reverse(?: of)?\s+(\w+)", q)
    if m:
        return f"Reverse of {m.group(1)} is {m.group(1)[::-1]}."
    return None
