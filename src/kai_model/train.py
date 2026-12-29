"""Training loop from scratch: batches -> loss -> backprop -> Adam update.

Loss = cross-entropy: how surprised the model is by the real next token.
Lower loss = better predictions. Perplexity = exp(loss), easier to read.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .autograd import cross_entropy
from .model import KaiModel, ModelConfig
from .tokenizer import BPETokenizer


class Adam:
    """Adaptive optimizer: per-parameter learning rate from gradient history."""

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            g = np.clip(p.grad, -5, 5)  # gradient clipping, stops explosions
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            p.grad = np.zeros_like(p.data)


def make_batches(ids: list[int], context: int, batch_size: int, rng):
    starts = rng.integers(0, max(1, len(ids) - context - 1), size=batch_size)
    for s in starts:
        chunk = ids[s:s + context + 1]
        yield np.array(chunk[:-1]), np.array(chunk[1:])


def evaluate(model: KaiModel, ids: list[int], batches: int = 10) -> float:
    rng = np.random.default_rng(0)
    losses = []
    pairs = list(make_batches(ids, model.cfg.context, batches, rng))
    xs = np.stack([x for x, y in pairs]); ys = np.concatenate([y for x, y in pairs])
    losses.append(float(cross_entropy(model.forward_batch(xs), ys).data))
    return float(np.mean(losses))


def train(text: str, vocab_size=512, d_model=64, n_layers=2, n_heads=4,
          context=64, epochs=30, batch_size=16, lr=3e-3, log=print):
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=vocab_size)
    ids = tokenizer.encode(text)
    eos = tokenizer.vocab["<eos>"]
    ids = ids + [eos]
    split = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:split], ids[split:] or ids[-context - 2:]
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=d_model,
                      n_heads=n_heads, n_layers=n_layers, context=context)
    model = KaiModel(cfg)
    log(f"dataset: {len(text)} chars -> {len(ids)} tokens, vocab {tokenizer.vocab_size}")
    log(f"model: {model.num_params():,} parameters, {n_layers} layers, d={d_model}, heads={n_heads}")
    opt = Adam(model.params.values(), lr=lr)
    rng = np.random.default_rng(7)
    steps_per_epoch = max(1, len(train_ids) // (context * batch_size))
    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for _ in range(steps_per_epoch):
            pairs = list(make_batches(train_ids, context, batch_size, rng))
            xs = np.stack([x for x, y in pairs])
            ys = np.concatenate([y for x, y in pairs])
            loss = cross_entropy(model.forward_batch(xs), ys)
            epoch_losses.append(float(loss.data))
            loss.backward()
            opt.step()
        train_loss = float(np.mean(epoch_losses))
        val_loss = evaluate(model, val_ids)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(f"epoch {epoch:3d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
                f"perplexity {math.exp(min(val_loss, 20)):.1f}  ({time.time()-start:.0f}s)")
    return model, tokenizer, history
