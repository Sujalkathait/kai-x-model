"""Collect training data from the internet, no API key.

Sources: Wikipedia article extracts (free API). Topics are Sujal's areas:
AI, transformers, cybersecurity, Python, networking. Each article becomes
training text with a title header. Respect source licences (Wikipedia CC BY-SA).
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

TOPICS = [
    "Artificial intelligence", "Transformer (deep learning architecture)",
    "Attention (machine learning)", "Machine learning", "Deep learning",
    "Neural network", "Natural language processing", "Large language model",
    "Computer security", "Phishing", "Malware", "Cryptography",
    "Python (programming language)", "Computer network", "Internet",
    "Data science", "Algorithm", "Database", "Operating system",
    "Prompt engineering",
]


def fetch_wikipedia(topic: str) -> str:
    title = urllib.parse.quote(topic.replace(" ", "_"))
    url = (f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
           f"&explaintext=1&titles={title}&format=json")
    req = urllib.request.Request(url, headers={"User-Agent": "KaiModel/1.0 (personal training data)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        extract = page.get("extract", "")
        if extract:
            return f"# {topic}\n{extract[:12000]}"
    return ""


def collect_internet(topics=None, log=print) -> str:
    texts = []
    for topic in topics or TOPICS:
        try:
            text = fetch_wikipedia(topic)
            if text:
                texts.append(text)
                log(f"collected {topic}: {len(text)} chars")
        except Exception as e:
            log(f"skipped {topic}: {e}")
    return "\n\n".join(texts)
