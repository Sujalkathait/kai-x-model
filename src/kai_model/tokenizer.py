"""BPE tokenizer from scratch.

Idea: start with characters, repeatedly merge the most frequent adjacent
pair into a new token. Common words become single tokens, rare words split
into pieces. This is how GPT tokenizers work (theirs: 50k-200k merges,
ours: configurable, default vocab ~512).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<eos>", "<unk>"]


class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    # --- training ---
    def train(self, text: str, vocab_size: int = 512) -> None:
        words = Counter(re.findall(r"\S+|\n", text))
        # each word = tuple of symbols, end marked with </w>
        splits = {w: tuple(list(w) + ["</w>"]) for w in words}
        base = set()
        for syms in splits.values():
            base.update(syms)
        vocab = SPECIALS + sorted(base)
        self.merges = []
        while len(vocab) < vocab_size:
            pairs = Counter()
            for word, freq in words.items():
                syms = splits[word]
                for a, b in zip(syms, syms[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            self.merges.append(best)
            vocab.append(best[0] + best[1])
            for word in splits:
                syms, merged, i = splits[word], [], 0
                while i < len(syms):
                    if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best:
                        merged.append(best[0] + best[1])
                        i += 2
                    else:
                        merged.append(syms[i])
                        i += 1
                splits[word] = tuple(merged)
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}

    # --- encode / decode ---
    def _encode_word(self, word: str) -> list[str]:
        syms = list(word) + ["</w>"]
        for a, b in self.merges:
            i, merged = 0, []
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(syms[i])
                    i += 1
            syms = merged
        return syms

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in re.findall(r"\S+|\n", text):
            if word == "\n":
                ids.append(self.vocab.get("\n</w>", self.vocab["<unk>"]))
                continue
            for sym in self._encode_word(word):
                ids.append(self.vocab.get(sym, self.vocab["<unk>"]))
        return ids

    def decode(self, ids: list[int]) -> str:
        parts = []
        for i in ids:
            tok = self.id_to_token.get(i, "<unk>")
            if tok in ("<pad>", "<eos>"):
                continue
            parts.append(tok)
        text = "".join(parts).replace("</w>", " ")
        return re.sub(r" +", " ", text).strip()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(
            {"merges": self.merges, "vocab": self.vocab}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.vocab = data["vocab"]
        tok.id_to_token = {i: t for t, i in tok.vocab.items()}
        return tok
