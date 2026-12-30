"""Hugging Face bundle export for Kai Model, written from scratch.

Writes a Hub-ready folder (model card, config, tokenizer, generation
config, system prompt, safetensors weights, original .npz fallback).
The safetensors writer is our own: 8-byte little-endian header length,
JSON header, raw F32 bytes. No torch / safetensors / huggingface_hub
dependency for export.

Honest scope: ``model_type`` is ``"kai"`` with architecture ``KaiModel`` --
custom code is required. ``transformers`` AutoModel cannot load this
bundle as-is (no modeling code is bundled); the weights are the exact
Kai tensors and ``kai-model.npz`` + the kai-model source run them today.
Publishing needs the owner's HF token (env ``HF_TOKEN``); without one,
:func:`publish_hf_bundle` raises a setup-required error and uploads
nothing.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

from .gguf_export import load_checkpoint

SPECIALS = ("<pad>", "<eos>", "<unk>")

_DEFAULT_FRONTMATTER = """---
license: mit
language:
- en
- hi
tags:
- kai-model
- custom-architecture
- education
- maths
- reasoning
- hinglish
---

"""

_LOADING_NOTE = """

## Loading (honest note)

Custom `kai` architecture (`KaiModel`), built from scratch with NumPy --
no pretrained weights. `transformers` AutoModel cannot load this bundle
as-is; custom code is required. Run it with the kai-model source and the
bundled `kai-model.npz` checkpoint:

```bash
pip install numpy
PYTHONPATH=src python3 -m kai_model chat
```

`model.safetensors` holds the same tensors in F32 for tools that read
safetensors. The tokenizer is a custom BPE (word split + `</w>` end
marker); the original merges/vocab are preserved inside `tokenizer.json`
under `kai_original`.
"""


# ---------------------------------------------------------------- safetensors
def write_safetensors(params: dict, out_path, metadata: dict | None = None) -> dict:
    """Write {name: ndarray} as F32 safetensors, from scratch.

    Layout: u64 LE header length, JSON header (space-padded so the data
    section starts on an 8-byte boundary), then raw little-endian F32
    tensor bytes in header order; ``data_offsets`` are relative to the
    start of the data section.
    """
    tensors = [(name, np.ascontiguousarray(arr, dtype="<f4"))
               for name, arr in params.items()]
    header: dict = {}
    offset = 0
    for name, arr in tensors:
        header[name] = {
            "dtype": "F32",
            "shape": [int(s) for s in arr.shape],
            "data_offsets": [offset, offset + arr.nbytes],
        }
        offset += arr.nbytes
    header["__metadata__"] = {
        "format": "pt",
        "architecture": "kai",
        "note": "Custom KaiModel tensors; transformers AutoModel cannot "
                "load this without custom code.",
        **(metadata or {}),
    }
    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_json += b" " * ((-(8 + len(header_json))) % 8)  # 8-byte alignment

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for _name, arr in tensors:
            f.write(arr.tobytes(order="C"))
    return {
        "path": str(out_path),
        "file_size": out_path.stat().st_size,
        "tensor_count": len(tensors),
        "header_len": len(header_json),
        "data_start": 8 + len(header_json),
        "param_count": int(sum(a.size for _, a in tensors)),
    }


def read_safetensors_header(path) -> dict:
    """Parse a safetensors header (verifier; does not load tensor data)."""
    blob = Path(path).read_bytes()
    if len(blob) < 8:
        raise ValueError("file too small to be safetensors")
    (header_len,) = struct.unpack_from("<Q", blob, 0)
    header = json.loads(blob[8:8 + header_len].decode("utf-8"))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return {
        "header": header,
        "header_len": header_len,
        "data_start": 8 + header_len,
        "file_size": len(blob),
        "metadata": header.get("__metadata__", {}),
        "tensors": tensors,
    }


def load_safetensors(path) -> dict:
    """Load F32 safetensors tensors back into {name: float64 ndarray}."""
    info = read_safetensors_header(path)
    blob = Path(path).read_bytes()
    out = {}
    for name, spec in info["tensors"].items():
        if spec["dtype"] != "F32":
            raise ValueError(f"unsupported dtype {spec['dtype']} for {name!r}")
        start, end = spec["data_offsets"]
        arr = np.frombuffer(blob, dtype="<f4",
                            count=(end - start) // 4,
                            offset=info["data_start"] + start)
        out[name] = arr.reshape(spec["shape"]).astype(np.float64)
    return out


# ------------------------------------------------------------------- bundle
def _resolve_aux(path, checkpoint_path: Path) -> Path:
    """Find SYSTEM_PROMPT.md / MODEL_CARD.md given a possibly bare filename."""
    p = Path(path)
    candidates = [p, checkpoint_path.parent / p.name,
                  checkpoint_path.parent.parent / p.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"cannot find {path!r} (tried {[str(c) for c in candidates]})")


def _model_card(card_path: Path) -> str:
    text = card_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        text = _DEFAULT_FRONTMATTER + text
    if "custom code is required" not in text:
        text = text.rstrip() + "\n" + _LOADING_NOTE
    return text


def _tokenizer_json(tokenizer_path) -> tuple[dict, dict]:
    tok = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    vocab = {str(k): int(v) for k, v in tok["vocab"].items()}
    merges = [[str(a), str(b)] for a, b in tok.get("merges", [])]
    added = [{"id": vocab[s], "content": s, "single_word": False,
              "lstrip": False, "rstrip": False, "normalized": False,
              "special": True}
             for s in SPECIALS if s in vocab]
    converted = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>" if "<unk>" in vocab else None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "</w>",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [f"{a} {b}" for a, b in merges],
        },
        # Exact original format; Kai's encoder (word split + </w>) is not
        # reproduced by the HF tokenizers fields above alone.
        "kai_original": {"merges": merges, "vocab": vocab},
    }
    return converted, vocab


def export_hf_bundle(checkpoint, tokenizer, out_dir,
                     system_prompt_path="SYSTEM_PROMPT.md",
                     model_card_path="MODEL_CARD.md") -> dict:
    """Write a Hugging Face bundle folder. Returns a summary dict."""
    checkpoint = Path(checkpoint)
    config, params = load_checkpoint(checkpoint)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_json, vocab = _tokenizer_json(tokenizer)
    ids = {s: vocab[s] for s in SPECIALS if s in vocab}
    d = int(config["d_model"])

    (out_dir / "README.md").write_text(
        _model_card(_resolve_aux(model_card_path, checkpoint)),
        encoding="utf-8")

    hf_config = {
        "architectures": ["KaiModel"],
        "model_type": "kai",
        "vocab_size": int(config["vocab_size"]),
        "d_model": d,
        "n_embd": d,
        "hidden_size": d,
        "n_layer": int(config["n_layers"]),
        "n_head": int(config["n_heads"]),
        "n_positions": int(config["context"]),
        "context_length": int(config["context"]),
        "intermediate_size": 4 * d,
        "activation_function": "relu",
        "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "pad_token_id": ids.get("<pad>"),
        "eos_token_id": ids.get("<eos>"),
        "unk_token_id": ids.get("<unk>"),
        "custom_code_required": True,
        "_note": "Custom KaiModel architecture built from scratch (NumPy). "
                 "transformers AutoModel cannot load this config without "
                 "custom modeling code, which is not bundled; use the "
                 "kai-model source with kai-model.npz.",
    }
    (out_dir / "config.json").write_text(
        json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")

    (out_dir / "tokenizer.json").write_text(
        json.dumps(tok_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    generation_config = {
        "max_new_tokens": 60,
        "temperature": 0.8,
        "do_sample": True,
        "eos_token_id": ids.get("<eos>"),
        "pad_token_id": ids.get("<pad>"),
        "_note": "Defaults matching KaiModel.generate in the kai-model source.",
    }
    (out_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2) + "\n", encoding="utf-8")

    shutil.copyfile(_resolve_aux(system_prompt_path, checkpoint),
                    out_dir / "SYSTEM_PROMPT.md")
    st = write_safetensors(params, out_dir / "model.safetensors")
    shutil.copyfile(checkpoint, out_dir / "kai-model.npz")

    files = {p.name: p.stat().st_size
             for p in sorted(out_dir.iterdir()) if p.is_file()}
    return {
        "bundle_dir": str(out_dir),
        "files": files,
        "config": hf_config,
        "param_count": st["param_count"],
        "tensor_count": st["tensor_count"],
        "safetensors": st,
    }


def publish_hf_bundle(bundle_dir, repo_id, token=None, dry_run=False) -> dict:
    """Publish a bundle to the HF Hub. Needs the owner's token.

    ``dry_run=True`` returns the upload plan without any network access
    and without needing a token. Otherwise the token comes from the
    argument or env ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN``; with no
    token this raises RuntimeError (setup-required) and uploads nothing.
    """
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"bundle dir not found: {bundle_dir}")
    files = sorted(p.name for p in bundle_dir.iterdir() if p.is_file())
    if dry_run:
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "bundle_dir": str(bundle_dir),
            "files": files,
            "would_create_repo": True,
            "repo_type": "model",
            "network": False,
        }
    token = token or os.environ.get("HF_TOKEN") \
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError(
            "setup-required: no Hugging Face token. Create one at "
            "https://huggingface.co/settings/tokens (write access), set it "
            "as env HF_TOKEN (never paste it in chat), then retry "
            f"publish_hf_bundle({str(bundle_dir)!r}, {repo_id!r}). "
            "Nothing was uploaded.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "setup-required: huggingface_hub is not installed "
            "(pip install huggingface_hub). Nothing was uploaded.") from exc
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(bundle_dir), repo_id=repo_id,
                      repo_type="model")
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "files": files,
    }
