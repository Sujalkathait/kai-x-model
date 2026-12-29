"""Vector database from scratch + model weights registry.

Two jobs:
1. Knowledge vectors: every Q&A/document chunk -> embedding vector.
   Search = cosine similarity (nearest meaning). Used by chat (RAG):
   model answers with retrieved knowledge, not only memory.
2. Weights registry: model weights + tokenizer stored/versioned in the
   same store, loadable by name/version. Open format: .npz + JSON.

Embedding here: TF-IDF hashed vectors (no external model). When the
transformer is trained, its token embeddings can replace TF-IDF.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

DIM = 1024


def embed_text(text: str, idf: dict | None = None) -> np.ndarray:
    words = re.findall(r"[a-z0-9]+", text.lower())
    vec = np.zeros(DIM)
    for w, c in Counter(words).items():
        idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM
        weight = (1 + math.log(c)) * (idf.get(w, 1.0) if idf else 1.0)
        vec[idx] += weight
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


class VectorDB:
    def __init__(self, path: str | Path = "vectordb"):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.vectors = np.zeros((0, DIM))
        self.idf: dict = {}

    def add(self, texts: list[str], metas: list[dict] | None = None):
        # rebuild idf over corpus for better weighting
        docs = self.texts + texts
        df = Counter()
        for t in docs:
            df.update(set(re.findall(r"[a-z0-9]+", t.lower())))
        self.idf = {w: math.log(1 + len(docs) / (1 + c)) for w, c in df.items()}
        self.texts = docs
        self.metas = self.metas + (metas or [{}] * len(texts))
        self.vectors = np.stack([embed_text(t, self.idf) for t in self.texts]) \
            if self.texts else np.zeros((0, DIM))

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not len(self.texts):
            return []
        q = embed_text(query, self.idf)
        scores = self.vectors @ q
        # rerank: word overlap + taught/personal data priority
        qwords = set(re.findall(r"[a-z0-9]+", query.lower()))
        for i, text in enumerate(self.texts):
            overlap = len(qwords & set(re.findall(r"[a-z0-9]+", text.lower())))
            scores[i] += 0.08 * overlap
            if self.metas[i].get("source") in ("taught", "qa.json"):
                scores[i] += 0.15
        order = np.argsort(-scores)[:top_k]
        return [{"text": self.texts[i], "score": float(scores[i]),
                 "meta": self.metas[i]} for i in order if scores[i] > 0.05]

    def save(self):
        np.savez(self.path / "vectors.npz", vectors=self.vectors)
        (self.path / "index.json").write_text(json.dumps(
            {"texts": self.texts, "metas": self.metas, "idf": self.idf},
            ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = "vectordb") -> "VectorDB":
        db = cls(path)
        index = db.path / "index.json"
        if index.exists():
            data = json.loads(index.read_text(encoding="utf-8"))
            db.texts, db.metas, db.idf = data["texts"], data["metas"], data["idf"]
            db.vectors = np.load(db.path / "vectors.npz")["vectors"]
        return db

    # --- weights registry: model weights live in the vector DB folder ---
    def save_weights(self, model, tokenizer, version: str = "v1", note: str = ""):
        folder = self.path / "weights" / version
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / "model.npz")
        tokenizer.save(folder / "tokenizer.json")
        (folder / "meta.json").write_text(json.dumps(
            {"version": version, "params": model.num_params(),
             "vocab": tokenizer.vocab_size, "note": note}, indent=2), encoding="utf-8")
        return folder

    def load_weights(self, version: str = "v1"):
        from .model import KaiModel
        from .tokenizer import BPETokenizer
        folder = self.path / "weights" / version
        return (KaiModel.load(folder / "model.npz"),
                BPETokenizer.load(folder / "tokenizer.json"))

    def list_weights(self) -> list[dict]:
        base = self.path / "weights"
        if not base.exists():
            return []
        out = []
        for folder in sorted(base.iterdir()):
            meta = folder / "meta.json"
            if meta.exists():
                out.append(json.loads(meta.read_text(encoding="utf-8")))
        return out
