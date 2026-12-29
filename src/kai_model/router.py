"""Kai Tri-Brain router — the unique part of Kai Model.

Most tiny models only guess next tokens. Kai Model routes each question
to the right brain and labels confidence honestly:
  1. Exact Brain   (maths/verbal engines)      -> 100% exact
  2. Memory Brain  (vector DB retrieval, RAG)  -> score-based confidence
  3. Neural Brain  (transformer generation)   -> creative, may be wrong
Plus Learn: user correction -> saved to dataset + vector DB instantly,
used in next retrain. Model improves from its owner, not only internet.
"""
from __future__ import annotations

import json
from pathlib import Path

from .coding import solve_coding
from .maths import solve_maths
from .verbal import solve_verbal


def route(question: str, vectordb=None, neural_fn=None) -> dict:
    exact = solve_maths(question)
    if exact:
        return {"answer": exact, "brain": "exact-maths", "confidence": 1.0}
    code = solve_coding(question)
    if code:
        return {"answer": code, "brain": "exact-coding", "confidence": 1.0}
    verbal = solve_verbal(question)
    if verbal:
        return {"answer": verbal, "brain": "exact-verbal", "confidence": 1.0}
    if vectordb is not None:
        hits = vectordb.search(question, top_k=1)
        if hits and hits[0]["score"] > 0.45 and hits[0]["meta"].get("answer"):
            return {"answer": hits[0]["meta"]["answer"], "brain": "vector-memory",
                    "confidence": round(min(hits[0]["score"], 1.0), 3)}
    if neural_fn is not None:
        return {"answer": neural_fn(question), "brain": "neural-transformer",
                "confidence": 0.4}
    return {"answer": "I do not know yet. Teach me: teach <question> | <answer>",
            "brain": "none", "confidence": 0.0}


def teach(question: str, answer: str, data_file="data/taught.json", vectordb=None) -> str:
    path = Path(data_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    rows.append({"question": question, "answer": answer, "category": "taught"})
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    if vectordb is not None:
        vectordb.add([question + " " + answer],
                     [{"source": "taught", "answer": answer}])
        vectordb.save()
    return f"Learned. Saved to {data_file} ({len(rows)} taught) + vector DB. Retrain to bake into weights."
