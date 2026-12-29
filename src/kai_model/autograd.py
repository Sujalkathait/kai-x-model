"""Tiny reverse-mode autograd over NumPy arrays — backprop from scratch.

Every operation records how to send gradients backwards. Calling
loss.backward() walks the graph in reverse (chain rule) and fills .grad
for every parameter. This is what PyTorch does, mini version.
"""
from __future__ import annotations

import numpy as np


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, parents=(), backward_fn=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward = backward_fn or (lambda g: None)

    @property
    def shape(self):
        return self.data.shape

    def backward(self):
        topo, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                visit(p)
            topo.append(t)

        visit(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(topo):
            t._backward(t.grad)

    # --- ops ---
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))
        out._backward = lambda g: (setattr(self, "grad", self.grad + _unbroadcast(g, self.shape)),
                                   setattr(other, "grad", other.grad + _unbroadcast(g, other.shape)))
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))
        out._backward = lambda g: (
            setattr(self, "grad", self.grad + _unbroadcast(g * other.data, self.shape)),
            setattr(other, "grad", other.grad + _unbroadcast(g * self.data, other.shape)))
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (other * -1.0 if isinstance(other, Tensor) else -other)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return self * other.pow(-1.0)
        return self * (1.0 / other)

    def pow(self, p: float):
        out = Tensor(self.data ** p, (self,))
        out._backward = lambda g: setattr(
            self, "grad", self.grad + g * p * self.data ** (p - 1))
        return out

    def matmul(self, other: "Tensor") -> "Tensor":
        out = Tensor(self.data @ other.data, (self, other))

        def bw(g):
            gs = g @ np.swapaxes(other.data, -1, -2)
            go = np.swapaxes(self.data, -1, -2) @ g
            self.grad += _unbroadcast(gs, self.shape)
            other.grad += _unbroadcast(go, other.shape)

        out._backward = bw
        return out

    __matmul__ = matmul

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), (self,))
        inv = np.argsort(axes)
        out._backward = lambda g: setattr(self, "grad", self.grad + np.transpose(g, inv))
        return out

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,))
        out._backward = lambda g: setattr(self, "grad", self.grad + g.reshape(self.shape))
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def bw(g):
            gg = g
            if axis is not None and not keepdims:
                gg = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(gg, self.shape)

        out._backward = bw
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def relu(self):
        mask = self.data > 0
        out = Tensor(self.data * mask, (self,))
        out._backward = lambda g: setattr(self, "grad", self.grad + g * mask)
        return out

    def softmax(self, axis=-1):
        x = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(x)
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, (self,))

        def bw(g):
            dot = (g * s).sum(axis=axis, keepdims=True)
            self.grad += s * (g - dot)

        out._backward = bw
        return out


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """logits (N, V), targets (N,) int. Loss = -log p(correct token)."""
    n = logits.shape[0]
    x = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(x)
    p = e / e.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), targets] + 1e-12).mean()
    out = Tensor(loss, (logits,))

    def bw(g):
        grad = p.copy()
        grad[np.arange(n), targets] -= 1.0
        logits.grad += grad / n * g

    out._backward = bw
    return out
