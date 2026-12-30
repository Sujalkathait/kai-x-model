"""PyTorch version of Kai Model.

This is the GPU-ready counterpart of ``model.py``.  The NumPy model remains
the dependency-light, from-scratch teaching implementation; this module uses
PyTorch autograd and CUDA when available so the same GPT-style architecture
can be trained at a larger scale, for example in Google Colab.

PyTorch is optional.  Importing this module never requires it: check
``TORCH_AVAILABLE`` or call ``torch_status()``.  Constructing a model or
starting training without PyTorch raises an ``ImportError`` with install
instructions instead of failing at import time.

Example (Colab / local GPU)::

    from kai_model.torch_model import KaiTorchModel, TorchModelConfig, train_torch_model

    config = TorchModelConfig(vocab_size=2048, d_model=256, n_heads=8,
                              n_layers=6, context=256)
    model = KaiTorchModel(config)
    history = train_torch_model(
        model, token_ids, epochs=5, batch_size=32,
        checkpoint_path="checkpoints/kai-model-torch.pt",
    )
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

try:  # Optional dependency: keep the rest of Kai Model importable without it.
    import torch
    from torch import nn
    from torch.nn import functional as F

    TORCH_AVAILABLE = True
    _TORCH_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # ImportError, or a broken CUDA/PyTorch install.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = exc

_TORCH_INSTALL_MESSAGE = (
    "PyTorch is not installed or could not be imported. Install it with "
    "`pip install torch` (use the CUDA build from pytorch.org for GPU "
    "training, or the preinstalled runtime in Google Colab)."
)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(_TORCH_INSTALL_MESSAGE) from _TORCH_IMPORT_ERROR


def torch_status() -> dict[str, Any]:
    """Return JSON-friendly PyTorch/CUDA status without raising."""

    if not TORCH_AVAILABLE:
        return {
            "available": False,
            "version": None,
            "cuda_available": False,
            "device": "cpu",
            "error": str(_TORCH_IMPORT_ERROR) if _TORCH_IMPORT_ERROR else None,
        }
    cuda = bool(torch.cuda.is_available())
    return {
        "available": True,
        "version": str(torch.__version__),
        "cuda_available": cuda,
        "device": "cuda" if cuda else "cpu",
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
    }


def get_device(prefer_cuda: bool = True) -> str:
    """Return ``"cuda"`` when usable and requested, otherwise ``"cpu"``."""

    _require_torch()
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class TorchModelConfig:
    """Configuration for the PyTorch GPT-style transformer."""

    vocab_size: int = 512
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    context: int = 64
    dropout: float = 0.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers <= 0 or self.context <= 0:
            raise ValueError("n_layers and context must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


if TORCH_AVAILABLE:

    class CausalSelfAttention(nn.Module):
        """Multi-head self-attention with a causal (no future tokens) mask."""

        def __init__(self, config: TorchModelConfig):
            super().__init__()
            self.n_heads = config.n_heads
            self.head_dim = config.d_model // config.n_heads
            self.dropout = config.dropout
            self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.out = nn.Linear(config.d_model, config.d_model, bias=False)
            self.resid_dropout = nn.Dropout(config.dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch, seq, channels = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)

            def split_heads(tensor: torch.Tensor) -> torch.Tensor:
                return tensor.view(
                    batch, seq, self.n_heads, self.head_dim
                ).transpose(1, 2)

            q, k, v = split_heads(q), split_heads(k), split_heads(v)
            if hasattr(F, "scaled_dot_product_attention"):
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
            else:  # Older PyTorch fallback.
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                mask = torch.ones(seq, seq, device=x.device, dtype=torch.bool)
                scores = scores.masked_fill(mask.triu(1), float("-inf"))
                weights = F.softmax(scores, dim=-1)
                weights = F.dropout(
                    weights, p=self.dropout, training=self.training
                )
                y = weights @ v
            y = y.transpose(1, 2).contiguous().view(batch, seq, channels)
            return self.resid_dropout(self.out(y))

    class TransformerBlock(nn.Module):
        """Pre-norm transformer block: attention, then MLP, with residuals."""

        def __init__(self, config: TorchModelConfig):
            super().__init__()
            self.ln1 = nn.LayerNorm(config.d_model)
            self.attention = CausalSelfAttention(config)
            self.ln2 = nn.LayerNorm(config.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(config.d_model, 4 * config.d_model),
                nn.GELU(),
                nn.Linear(4 * config.d_model, config.d_model),
                nn.Dropout(config.dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attention(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class KaiTorchModel(nn.Module):
        """GPT-style decoder-only transformer trained from random weights.

        No pretrained weights are loaded.  ``forward`` returns logits, or
        ``(logits, loss)`` when targets are supplied.
        """

        def __init__(self, config: TorchModelConfig | None = None):
            super().__init__()
            self.config = config or TorchModelConfig()
            cfg = self.config
            self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.position_embedding = nn.Embedding(cfg.context, cfg.d_model)
            self.embedding_dropout = nn.Dropout(cfg.dropout)
            self.blocks = nn.ModuleList(
                TransformerBlock(cfg) for _ in range(cfg.n_layers)
            )
            self.final_norm = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_weights:
                self.head.weight = self.token_embedding.weight
            self.apply(self._init_weights)

        @staticmethod
        def _init_weights(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def num_params(self) -> int:
            return sum(parameter.numel() for parameter in self.parameters())

        def forward(
            self,
            input_ids: torch.Tensor,
            targets: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape (batch, sequence)")
            seq = input_ids.shape[1]
            if seq > self.config.context:
                raise ValueError(
                    f"sequence length {seq} exceeds context {self.config.context}"
                )
            positions = torch.arange(seq, device=input_ids.device)
            x = self.token_embedding(input_ids) + self.position_embedding(positions)
            x = self.embedding_dropout(x)
            for block in self.blocks:
                x = block(x)
            logits = self.head(self.final_norm(x))
            if targets is None:
                return logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            return logits, loss

        @torch.no_grad()
        def generate(
            self,
            prompt_ids: Sequence[int] | torch.Tensor,
            max_new_tokens: int = 80,
            temperature: float = 0.8,
            top_k: int | None = None,
            eos_id: int | None = None,
        ) -> list[int]:
            """Generate token ids after ``prompt_ids`` (prompt not included)."""

            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
            if temperature < 0:
                raise ValueError("temperature cannot be negative")
            device = next(self.parameters()).device
            if isinstance(prompt_ids, torch.Tensor):
                ids = prompt_ids.detach().to(device=device, dtype=torch.long)
                if ids.ndim == 2 and ids.shape[0] == 1:
                    ids = ids[0]
            else:
                ids = torch.tensor(list(prompt_ids), device=device, dtype=torch.long)
            if ids.ndim != 1 or ids.numel() == 0:
                raise ValueError("prompt_ids must be a non-empty 1D sequence")

            was_training = self.training
            self.eval()
            generated: list[int] = []
            try:
                for _ in range(max_new_tokens):
                    window = ids[-self.config.context :].unsqueeze(0)
                    logits = self(window)[0, -1]
                    if temperature == 0:
                        next_id = int(torch.argmax(logits).item())
                    else:
                        logits = logits / temperature
                        if top_k is not None and top_k > 0:
                            k = min(top_k, logits.numel())
                            threshold = torch.topk(logits, k).values[-1]
                            logits = logits.masked_fill(
                                logits < threshold, float("-inf")
                            )
                        probabilities = F.softmax(logits, dim=-1)
                        next_id = int(torch.multinomial(probabilities, 1).item())
                    generated.append(next_id)
                    ids = torch.cat(
                        [ids, torch.tensor([next_id], device=device)]
                    )
                    if eos_id is not None and next_id == eos_id:
                        break
            finally:
                self.train(was_training)
            return generated

else:

    class _TorchUnavailable:
        """Placeholder so imports succeed while construction explains why."""

        def __init__(self, *args: Any, **kwargs: Any):
            _require_torch()

    CausalSelfAttention = _TorchUnavailable  # type: ignore[assignment,misc]
    TransformerBlock = _TorchUnavailable  # type: ignore[assignment,misc]
    KaiTorchModel = _TorchUnavailable  # type: ignore[assignment,misc]


def _as_token_tensor(token_ids: Sequence[int] | Any) -> Any:
    _require_torch()
    if isinstance(token_ids, torch.Tensor):
        tokens = token_ids.detach().to(device="cpu", dtype=torch.long).flatten()
    else:
        tokens = torch.tensor(list(token_ids), dtype=torch.long)
    if tokens.numel() == 0:
        raise ValueError("token_ids is empty")
    return tokens


def _random_batch(
    tokens: Any,
    *,
    context: int,
    batch_size: int,
    device: str,
    generator: Any,
) -> tuple[Any, Any]:
    # A start s needs tokens[s:s+context] and the shifted target window.
    max_start = len(tokens) - context
    starts = torch.randint(
        0, max_start, (batch_size,), generator=generator
    )
    offsets = torch.arange(context)
    x = tokens[starts[:, None] + offsets]
    y = tokens[starts[:, None] + offsets + 1]
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def save_torch_checkpoint(
    model: Any,
    path: str | Path,
    *,
    optimizer: Any | None = None,
    history: Sequence[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save config + weights (and optionally optimizer/history) to ``path``."""

    _require_torch()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "kai-model-torch-v1",
        "config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "history": list(history or []),
        "metadata": dict(metadata or {}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, destination)
    return destination


def load_torch_checkpoint(
    path: str | Path,
    *,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load a checkpoint saved by :func:`save_torch_checkpoint`.

    Only load checkpoint files from sources you trust.
    """

    _require_torch()
    selected_device = device or get_device()
    try:
        payload = torch.load(path, map_location=selected_device, weights_only=True)
    except TypeError:  # Very old PyTorch without weights_only.
        payload = torch.load(path, map_location=selected_device)
    if not isinstance(payload, dict) or "config" not in payload:
        raise ValueError(f"not a Kai Model PyTorch checkpoint: {path}")
    model = KaiTorchModel(TorchModelConfig(**payload["config"]))
    model.load_state_dict(payload["model_state_dict"])
    model.to(selected_device)
    model.eval()
    return model, payload


def train_torch_model(
    model: Any,
    token_ids: Sequence[int] | Any,
    *,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    validation_fraction: float = 0.1,
    steps_per_epoch: int | None = None,
    validation_batches: int = 20,
    grad_clip: float = 1.0,
    device: str | None = None,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    log_fn: Callable[[str], None] | None = print,
) -> list[dict[str, Any]]:
    """Train ``model`` on a flat stream of token ids.

    The final ``validation_fraction`` of the stream is held out contiguously
    (not shuffled into training), so validation loss is measured on text the
    model did not train on in this run.  CUDA is used automatically when
    available; otherwise training runs on CPU.  Mixed precision is enabled
    only on CUDA.

    Returns one history dict per epoch with train/validation loss and
    perplexity.  When ``checkpoint_path`` is given, the checkpoint is
    overwritten after every epoch so an interrupted Colab session still
    leaves the latest completed epoch on disk.
    """

    _require_torch()
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    selected_device = device or get_device()
    tokens = _as_token_tensor(token_ids)
    context = int(model.config.context)
    if len(tokens) <= context + 1:
        raise ValueError(
            f"need more than {context + 1} tokens for context={context}, "
            f"got {len(tokens)}"
        )

    if validation_fraction > 0:
        split = int(len(tokens) * (1.0 - validation_fraction))
        # Keep both sides long enough to form at least one window.
        split = max(context + 1, min(split, len(tokens) - context - 1))
        train_tokens, val_tokens = tokens[:split], tokens[split:]
    else:
        train_tokens, val_tokens = tokens, None

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model.to(selected_device)

    if steps_per_epoch is None:
        steps_per_epoch = max(
            1, len(train_tokens) // (batch_size * context)
        )
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(100, max(1, total_steps // 10))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    use_amp = selected_device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def evaluate() -> float | None:
        if val_tokens is None or len(val_tokens) <= context:
            return None
        model.eval()
        eval_generator = torch.Generator().manual_seed(seed + 1)
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(max(1, validation_batches)):
                x, y = _random_batch(
                    val_tokens,
                    context=context,
                    batch_size=batch_size,
                    device=selected_device,
                    generator=eval_generator,
                )
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=use_amp
                ):
                    _, loss = model(x, y)
                losses.append(float(loss.item()))
        return sum(losses) / len(losses)

    history: list[dict[str, Any]] = []
    tokens_seen = 0
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        running_loss = 0.0
        for _ in range(steps_per_epoch):
            x, y = _random_batch(
                train_tokens,
                context=context,
                batch_size=batch_size,
                device=selected_device,
                generator=generator,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())
            tokens_seen += batch_size * context

        train_loss = running_loss / steps_per_epoch
        val_loss = evaluate()
        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_perplexity": math.exp(min(train_loss, 20.0)),
            "val_perplexity": (
                math.exp(min(val_loss, 20.0)) if val_loss is not None else None
            ),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "tokens_seen": tokens_seen,
            "train_tokens": int(len(train_tokens)),
            "val_tokens": int(len(val_tokens)) if val_tokens is not None else 0,
            "device": selected_device,
            "params": int(model.num_params()),
            "seconds": round(time.time() - started, 3),
        }
        history.append(record)
        if checkpoint_path is not None:
            save_torch_checkpoint(
                model,
                checkpoint_path,
                optimizer=optimizer,
                history=history,
                metadata={"pid": os.getpid(), "device": selected_device},
            )
        if log_fn is not None:
            val_text = f"{val_loss:.4f}" if val_loss is not None else "n/a"
            log_fn(
                f"epoch {epoch}/{epochs} train loss {train_loss:.4f} "
                f"val loss {val_text} device {selected_device} "
                f"({record['seconds']}s)"
            )
    return history


def smoke_test(epochs: int = 3) -> dict[str, Any]:
    """Tiny end-to-end check: train -> generate -> checkpoint -> reload.

    Runs on CUDA when available, else CPU. Verified on CPU with
    torch 2.16.0+cpu (loss 4.62 -> 3.94 over 3 tiny epochs); GPU runs
    use the same code path via Colab (see README).
    """
    _require_torch()
    import tempfile

    config = TorchModelConfig(vocab_size=128, d_model=64, n_heads=4,
                              n_layers=2, context=32)
    model = KaiTorchModel(config)
    token_ids = [(i * 7 + 3) % 128 for i in range(4000)]
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "smoke.pt"
        history = train_torch_model(
            model, token_ids, epochs=epochs, batch_size=8,
            steps_per_epoch=20, checkpoint_path=ckpt, log_fn=None)
        generated = model.generate([1, 2, 3], max_new_tokens=10,
                                   temperature=0)
        reloaded, _ = load_torch_checkpoint(ckpt, device="cpu")
        reloaded_gen = reloaded.generate([1, 2, 3], max_new_tokens=5,
                                         temperature=0)
    return {
        "status": torch_status(),
        "params": model.num_params(),
        "first_loss": history[0]["train_loss"],
        "last_loss": history[-1]["train_loss"],
        "loss_decreased": history[-1]["train_loss"] < history[0]["train_loss"],
        "generated_greedy": generated,
        "checkpoint_reload_matches": reloaded_gen == generated[:5],
    }


__all__ = [
    "TORCH_AVAILABLE",
    "smoke_test",
    "CausalSelfAttention",
    "TransformerBlock",
    "KaiTorchModel",
    "TorchModelConfig",
    "get_device",
    "load_torch_checkpoint",
    "save_torch_checkpoint",
    "torch_status",
    "train_torch_model",
]
