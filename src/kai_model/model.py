"""Transformer language model from scratch (NumPy + our autograd).

Architecture (GPT-style, tiny):
  token embedding + position embedding
  x N blocks:  LayerNorm -> Multi-Head Self-Attention (causal mask)
               -> residual -> LayerNorm -> MLP (ReLU) -> residual
  final LayerNorm -> linear head -> logits over vocab

Attention idea: each token makes Query/Key/Value vectors. Score = Q.K
(how much token A cares about token B), softmax -> weights, output =
weighted sum of Values. Causal mask stops looking at future tokens.
No pretrained weights: everything starts random and learns from your data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .autograd import Tensor


@dataclass
class ModelConfig:
    vocab_size: int = 512
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    context: int = 64


def _param(rng, *shape, scale=None):
    scale = scale or (1.0 / np.sqrt(shape[0]))
    return Tensor(rng.standard_normal(shape) * scale)


class KaiModel:
    def __init__(self, config: ModelConfig, seed: int = 42):
        self.cfg = config
        rng = np.random.default_rng(seed)
        d, v, ctx = config.d_model, config.vocab_size, config.context
        self.params: dict[str, Tensor] = {
            "tok_emb": _param(rng, v, d),
            "pos_emb": _param(rng, ctx, d),
            "head": _param(rng, d, v),
            "lnf_g": Tensor(np.ones(d)),
            "lnf_b": Tensor(np.zeros(d)),
        }
        for i in range(config.n_layers):
            p = f"L{i}."
            self.params[p + "ln1_g"] = Tensor(np.ones(d))
            self.params[p + "ln1_b"] = Tensor(np.zeros(d))
            self.params[p + "wq"] = _param(rng, d, d)
            self.params[p + "wk"] = _param(rng, d, d)
            self.params[p + "wv"] = _param(rng, d, d)
            self.params[p + "wo"] = _param(rng, d, d)
            self.params[p + "ln2_g"] = Tensor(np.ones(d))
            self.params[p + "ln2_b"] = Tensor(np.zeros(d))
            self.params[p + "w1"] = _param(rng, d, 4 * d)
            self.params[p + "b1"] = Tensor(np.zeros(4 * d))
            self.params[p + "w2"] = _param(rng, 4 * d, d)
            self.params[p + "b2"] = Tensor(np.zeros(d))

    def num_params(self) -> int:
        return sum(p.data.size for p in self.params.values())

    def _layernorm(self, x: Tensor, g: Tensor, b: Tensor) -> Tensor:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2 if False else (x - mean).pow(2)).mean(axis=-1, keepdims=True)
        norm = (x - mean) / (var + 1e-5).pow(0.5)
        return norm * g + b

    def forward(self, ids: np.ndarray) -> Tensor:
        """ids: (seq,) int -> logits (seq, vocab)"""
        cfg = self.cfg
        seq = len(ids)
        d, h = cfg.d_model, cfg.n_heads
        dh = d // h
        one_hot = np.zeros((seq, cfg.vocab_size))
        one_hot[np.arange(seq), ids] = 1.0
        pos_one = np.zeros((seq, cfg.context))
        pos_one[np.arange(seq), np.arange(seq)] = 1.0
        x = Tensor(one_hot) @ self.params["tok_emb"] + Tensor(pos_one) @ self.params["pos_emb"]
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e9
        for i in range(cfg.n_layers):
            p = f"L{i}."
            # --- attention ---
            y = self._layernorm(x, self.params[p + "ln1_g"], self.params[p + "ln1_b"])
            q = (y @ self.params[p + "wq"]).reshape((seq, h, dh)).transpose((1, 0, 2))
            k = (y @ self.params[p + "wk"]).reshape((seq, h, dh)).transpose((1, 0, 2))
            v = (y @ self.params[p + "wv"]).reshape((seq, h, dh)).transpose((1, 0, 2))
            scores = (q @ k.transpose((0, 2, 1))) * (1.0 / np.sqrt(dh)) + Tensor(mask)
            attn = scores.softmax(axis=-1)
            ctx = (attn @ v).transpose((1, 0, 2)).reshape((seq, d))
            x = x + ctx @ self.params[p + "wo"]
            # --- MLP ---
            y = self._layernorm(x, self.params[p + "ln2_g"], self.params[p + "ln2_b"])
            hidden = (y @ self.params[p + "w1"] + self.params[p + "b1"]).relu()
            x = x + hidden @ self.params[p + "w2"] + self.params[p + "b2"]
        x = self._layernorm(x, self.params["lnf_g"], self.params["lnf_b"])
        return x @ self.params["head"]

    def generate(self, prompt_ids: list[int], max_new: int = 60,
                 temperature: float = 0.8, eos_id: int | None = None,
                 seed: int | None = None) -> list[int]:
        rng = np.random.default_rng(seed)
        ids = list(prompt_ids)
        for _ in range(max_new):
            window = np.array(ids[-self.cfg.context:])
            logits = self.forward(window).data[-1]
            logits = logits / max(temperature, 1e-6)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
        return ids[len(prompt_ids):]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{k: v.data for k, v in self.params.items()},
                 _config=json.dumps(self.cfg.__dict__))

    @classmethod
    def load(cls, path: str | Path) -> "KaiModel":
        data = np.load(path, allow_pickle=False)
        cfg = ModelConfig(**json.loads(str(data["_config"])))
        model = cls(cfg)
        for k in model.params:
            model.params[k].data = data[k].astype(np.float64)
        return model

    def forward_batch(self, ids_batch: np.ndarray) -> Tensor:
        """ids_batch: (batch, seq) -> logits (batch*seq, vocab). Vectorized."""
        cfg = self.cfg
        batch, seq = ids_batch.shape
        d, h = cfg.d_model, cfg.n_heads
        dh = d // h
        one_hot = np.zeros((batch, seq, cfg.vocab_size))
        bi, si = np.meshgrid(np.arange(batch), np.arange(seq), indexing="ij")
        one_hot[bi, si, ids_batch] = 1.0
        pos_one = np.zeros((seq, cfg.context))
        pos_one[np.arange(seq), np.arange(seq)] = 1.0
        x = Tensor(one_hot) @ self.params["tok_emb"] + Tensor(pos_one) @ self.params["pos_emb"]
        mask = np.triu(np.ones((seq, seq)), k=1) * -1e9
        for i in range(cfg.n_layers):
            p = f"L{i}."
            y = self._layernorm(x, self.params[p + "ln1_g"], self.params[p + "ln1_b"])
            q = (y @ self.params[p + "wq"]).reshape((batch, seq, h, dh)).transpose((0, 2, 1, 3))
            k = (y @ self.params[p + "wk"]).reshape((batch, seq, h, dh)).transpose((0, 2, 1, 3))
            v = (y @ self.params[p + "wv"]).reshape((batch, seq, h, dh)).transpose((0, 2, 1, 3))
            scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / np.sqrt(dh)) + Tensor(mask)
            attn = scores.softmax(axis=-1)
            ctx = (attn @ v).transpose((0, 2, 1, 3)).reshape((batch, seq, d))
            x = x + ctx @ self.params[p + "wo"]
            y = self._layernorm(x, self.params[p + "ln2_g"], self.params[p + "ln2_b"])
            hidden = (y @ self.params[p + "w1"] + self.params[p + "b1"]).relu()
            x = x + hidden @ self.params[p + "w2"] + self.params[p + "b2"]
        x = self._layernorm(x, self.params["lnf_g"], self.params["lnf_b"])
        return (x @ self.params["head"]).reshape((batch * seq, cfg.vocab_size))
