"""Exact scale / readiness math for the Kai transformer architecture.

Parameter shapes are taken from ``model.py`` (NumPy, untied head):

  tok_emb  (vocab, d)        pos_emb  (context, d)
  head     (d, vocab)        lnf_g/lnf_b  2d
  per layer:
    ln1_g/ln1_b + ln2_g/ln2_b          4d
    wq/wk/wv/wo  (each d x d)          4d^2
    w1 (d x 4d) + b1 (4d)              4d^2 + 4d
    w2 (4d x d) + b2 (d)               4d^2 + d
    ------------------------------------------
    per layer total                    12d^2 + 9d

``torch_model.py`` has the same per-layer count (qkv 3d^2 + out d^2,
MLP 8d^2 + 5d biases, two LayerNorms 4d) but ties the head to the
token embedding by default (``tie_weights=True``), which removes the
separate ``d * vocab`` head matrix.  Pass ``tied_head=True`` for that
variant.  Nothing in this module trains anything: a config being
arithmetically sized is not a trained model.
"""
from __future__ import annotations

GB = 10 ** 9          # decimal gigabyte, as used by configs/kai-2b.json
GIB = 1024 ** 3       # binary gibibyte, reported alongside for honesty

# Adam training state per parameter, fp32 master weights:
#   weights 4 B + gradient 4 B + first moment 4 B + second moment 4 B = 16 B
ADAM_BYTES_PER_PARAM = 16
# Mixed-precision variant that also keeps an fp16 copy of the weights: +2 B.
ADAM_FP16_COPY_BYTES_PER_PARAM = 18

CHINCHILLA_TOKENS_PER_PARAM = 20


def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")


def param_breakdown(vocab: int, d_model: int, n_layers: int, context: int,
                    tied_head: bool = False) -> dict:
    """Exact parameter count, broken down by component."""
    _check_positive(vocab=vocab, d_model=d_model,
                    n_layers=n_layers, context=context)
    d = d_model
    per_layer = 12 * d * d + 9 * d
    parts = {
        "tok_emb": vocab * d,
        "pos_emb": context * d,
        "head": 0 if tied_head else d * vocab,
        "lnf": 2 * d,
        "per_layer": per_layer,
        "all_layers": n_layers * per_layer,
    }
    parts["total"] = (parts["tok_emb"] + parts["pos_emb"] + parts["head"]
                      + parts["lnf"] + parts["all_layers"])
    parts["tied_head"] = bool(tied_head)
    return parts


def count_params(vocab: int, d_model: int, n_layers: int, context: int,
                 tied_head: bool = False) -> int:
    """Exact total parameters for the Kai architecture (see module doc)."""
    return param_breakdown(vocab, d_model, n_layers, context, tied_head)["total"]


def memory_estimates(params: int) -> dict:
    """Weight / optimizer memory for ``params`` parameters.

    GB is decimal (10^9 bytes); GiB is binary (1024^3).  Training figures
    cover weights + gradient + Adam moments only -- activations, CUDA
    context and fragmentation come on top, so treat them as a floor.
    """
    _check_positive(params=params)
    def both(nbytes: int) -> dict:
        return {"bytes": nbytes, "gb": nbytes / GB, "gib": nbytes / GIB}

    return {
        "params": params,
        "weights_fp16": both(params * 2),
        "weights_fp32": both(params * 4),
        "adam_training": {**both(params * ADAM_BYTES_PER_PARAM),
                          "bytes_per_param": ADAM_BYTES_PER_PARAM,
                          "note": "fp32 weights+grad+2 Adam moments; "
                                  "activations not included"},
        "adam_training_fp16_copy": {
            **both(params * ADAM_FP16_COPY_BYTES_PER_PARAM),
            "bytes_per_param": ADAM_FP16_COPY_BYTES_PER_PARAM,
            "note": "16 B/param Adam state + 2 B/param fp16 weight copy; "
                    "activations not included"},
    }


def chinchilla_tokens(params: int,
                      tokens_per_param: int = CHINCHILLA_TOKENS_PER_PARAM) -> int:
    """Compute-optimal training tokens at ~20 tokens/parameter."""
    _check_positive(params=params, tokens_per_param=tokens_per_param)
    return params * tokens_per_param


def _config_value(config: dict, *names: str):
    for name in names:
        if name in config and config[name] is not None:
            return config[name]
    raise ValueError(f"config is missing one of {names}")


def _parse_claim(value) -> float | None:
    """'2.03B' / '40B' / 4.1 -> float in billions (or plain GB for numbers)."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().upper().removesuffix("GB").strip()
        mult = 1.0
        if text.endswith("B"):
            text = text[:-1]
        elif text.endswith("M"):
            text, mult = text[:-1], 0.001
        try:
            return float(text) * mult
        except ValueError:
            return None
    return None


def readiness_report(config: dict, current_tokens: int = 0) -> dict:
    """Size a config exactly and state plainly that it is not trained.

    ``config`` accepts the configs/kai-2b.json key names (``vocab_size``,
    ``d_model``, ``n_layers``, ``context``, optional ``n_heads`` and
    ``tied_head``/``tie_weights``).  If the config carries approx claims
    (``approx_params``, ``weights_fp16_gb``,
    ``training_memory_gb_approx``, ``training_tokens_needed_approx``)
    they are checked against the exact numbers.
    """
    if current_tokens < 0:
        raise ValueError("current_tokens cannot be negative")
    vocab = int(_config_value(config, "vocab_size", "vocab"))
    d_model = int(_config_value(config, "d_model"))
    n_layers = int(_config_value(config, "n_layers"))
    context = int(_config_value(config, "context"))
    tied = bool(config.get("tied_head", config.get("tie_weights", False)))
    n_heads = config.get("n_heads")
    if n_heads is not None and d_model % int(n_heads) != 0:
        raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")

    breakdown = param_breakdown(vocab, d_model, n_layers, context, tied)
    params = breakdown["total"]
    tied_params = count_params(vocab, d_model, n_layers, context, tied_head=True)
    untied_params = count_params(vocab, d_model, n_layers, context, tied_head=False)
    mem = memory_estimates(params)
    needed = chinchilla_tokens(params)

    report = {
        "name": config.get("name", "Kai"),
        # Sizing arithmetic never makes a model trained.
        "status": "NOT TRAINED",
        "trained": False,
        "config": {"vocab_size": vocab, "d_model": d_model,
                   "n_layers": n_layers, "context": context,
                   "n_heads": n_heads, "tied_head": tied},
        "params": params,
        "params_billions": params / 1e9,
        "params_tied_head": tied_params,
        "params_untied_head": untied_params,
        "param_breakdown": breakdown,
        "weights_fp16_gb": mem["weights_fp16"]["gb"],
        "weights_fp16_gib": mem["weights_fp16"]["gib"],
        "weights_fp32_gb": mem["weights_fp32"]["gb"],
        "adam_training_gb": mem["adam_training"]["gb"],
        "adam_training_gib": mem["adam_training"]["gib"],
        "adam_training_fp16_copy_gb": mem["adam_training_fp16_copy"]["gb"],
        "chinchilla_tokens": needed,
        "chinchilla_tokens_billions": needed / 1e9,
        "current_tokens": int(current_tokens),
        "data_fraction_of_chinchilla": (current_tokens / needed) if needed else 0.0,
        "tokens_still_needed": max(0, needed - int(current_tokens)),
        "notes": [
            "status is NOT TRAINED: this report only sizes the architecture",
            "torch_model.py ties the head by default; model.py does not -- "
            "both exact counts are reported",
            "training GB excludes activations/CUDA overhead (a floor, "
            "not a full GPU budget)",
        ],
    }

    claims = {}
    checks = [
        ("approx_params", _parse_claim(config.get("approx_params")),
         params / 1e9, "B params"),
        ("weights_fp16_gb", _parse_claim(config.get("weights_fp16_gb")),
         report["weights_fp16_gb"], "GB"),
        ("training_memory_gb_approx",
         _parse_claim(config.get("training_memory_gb_approx")),
         report["adam_training_gb"], "GB"),
        ("training_tokens_needed_approx",
         _parse_claim(config.get("training_tokens_needed_approx")),
         needed / 1e9, "B tokens"),
    ]
    for key, claimed, exact, unit in checks:
        if claimed is not None:
            claims[key] = {
                "claimed": claimed, "exact": exact, "unit": unit,
                "abs_error": abs(claimed - exact),
                "rel_error_pct": (abs(claimed - exact) / exact * 100) if exact else None,
                # Within 2% counts as a fair rounded claim.
                "approx_correct": abs(claimed - exact) <= 0.02 * exact,
            }
    if claims:
        report["claim_checks"] = claims
    return report


__all__ = ["count_params", "param_breakdown", "memory_estimates",
           "chinchilla_tokens", "readiness_report",
           "ADAM_BYTES_PER_PARAM", "ADAM_FP16_COPY_BYTES_PER_PARAM",
           "CHINCHILLA_TOKENS_PER_PARAM"]
