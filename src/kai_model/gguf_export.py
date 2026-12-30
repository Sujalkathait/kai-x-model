"""GGUF v3 export for Kai Model, written from scratch (NumPy + struct only).

Honest scope: this writes a spec-correct GGUF v3 *container* holding Kai's
weights, config metadata and tokenizer vocabulary. ``general.architecture``
is ``"kai"`` -- a custom architecture. llama.cpp / Ollama do NOT know this
architecture and cannot run the file as-is; that would need Kai support
added to the runtime (attention/MLP layout, custom BPE with ``</w>``).
No ``tokenizer.ggml.model`` is claimed, for the same reason.

Format notes (GGUF v3, little-endian):
  header   : magic ``GGUF``, version u32, tensor_count u64, metadata_kv_count u64
  metadata : key string (u64 len + utf-8 bytes), value_type u32, value
             (STRING=8 is u64 len + bytes; ARRAY=9 is elem_type u32 +
             count u64 + elements; UINT32=4, FLOAT32=6, BOOL=7, UINT64=10)
  tensors  : name string, n_dimensions u32, dims u64 each, type u32
             (F32=0), offset u64 relative to the tensor-data start.
             Dims are stored reversed vs NumPy shape: GGUF ``ne[0]`` is the
             fastest-varying dimension, i.e. the last NumPy dimension.
             Tensor bytes are the NumPy C-order F32 bytes, unchanged.
  padding  : header padded to ``general.alignment`` (32) before tensor
             data, and each tensor padded to the same alignment.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32

# GGUF metadata value types.
VT_UINT8, VT_INT8, VT_UINT16, VT_INT16 = 0, 1, 2, 3
VT_UINT32, VT_INT32, VT_FLOAT32, VT_BOOL = 4, 5, 6, 7
VT_STRING, VT_ARRAY, VT_UINT64, VT_INT64, VT_FLOAT64 = 8, 9, 10, 11, 12

# ggml tensor types we read/write (only F32 is written).
TENSOR_TYPES = {0: "F32", 1: "F16", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64"}
_NUMPY_DTYPES = {"F32": "<f4", "F16": "<f2", "F64": "<f8",
                 "I8": "<i1", "I16": "<i2", "I32": "<i4", "I64": "<i8"}


def load_checkpoint(checkpoint_path):
    """Return (config dict, {name: float64 ndarray}) from a Kai .npz."""
    data = np.load(checkpoint_path, allow_pickle=False)
    config = {}
    if "_config" in data.files:
        config = json.loads(str(data["_config"]))
    params = {k: np.asarray(data[k], dtype=np.float64)
              for k in data.files if k != "_config"}
    # Fill any missing config fields from tensor shapes.
    if "tok_emb" in params:
        config.setdefault("vocab_size", int(params["tok_emb"].shape[0]))
        config.setdefault("d_model", int(params["tok_emb"].shape[1]))
    if "pos_emb" in params:
        config.setdefault("context", int(params["pos_emb"].shape[0]))
    config.setdefault("n_layers",
                      1 + max((int(k[1:].split(".")[0]) for k in params
                               if k.startswith("L")), default=-1))
    config.setdefault("n_heads", 1)
    return config, params


def _pad_len(n: int, alignment: int = ALIGNMENT) -> int:
    return (-n) % alignment


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_value(vtype: int, value) -> bytes:
    if vtype == VT_UINT8:
        return struct.pack("<B", value)
    if vtype == VT_INT8:
        return struct.pack("<b", value)
    if vtype == VT_UINT16:
        return struct.pack("<H", value)
    if vtype == VT_INT16:
        return struct.pack("<h", value)
    if vtype == VT_UINT32:
        return struct.pack("<I", value)
    if vtype == VT_INT32:
        return struct.pack("<i", value)
    if vtype == VT_FLOAT32:
        return struct.pack("<f", value)
    if vtype == VT_BOOL:
        return struct.pack("<B", 1 if value else 0)
    if vtype == VT_STRING:
        return _pack_string(str(value))
    if vtype == VT_UINT64:
        return struct.pack("<Q", value)
    if vtype == VT_INT64:
        return struct.pack("<q", value)
    if vtype == VT_FLOAT64:
        return struct.pack("<d", value)
    if vtype == VT_ARRAY:
        items = list(value)
        if items and all(isinstance(x, str) for x in items):
            elem_type = VT_STRING
        elif items and all(isinstance(x, bool) for x in items):
            elem_type = VT_BOOL
        elif items and all(isinstance(x, float) for x in items):
            elem_type = VT_FLOAT32
        else:
            elem_type = VT_UINT32
        out = struct.pack("<IQ", elem_type, len(items))
        for item in items:
            out += _pack_value(elem_type, item)
        return out
    raise ValueError(f"unsupported GGUF value type {vtype}")


def _infer_vtype(value) -> int:
    if isinstance(value, bool):
        return VT_BOOL
    if isinstance(value, str):
        return VT_STRING
    if isinstance(value, float):
        return VT_FLOAT32
    if isinstance(value, (list, tuple)):
        return VT_ARRAY
    return VT_UINT32


def _metadata(config: dict, tokenizer_path) -> list[tuple[str, object]]:
    d = int(config["d_model"])
    meta: list[tuple[str, object]] = [
        ("general.architecture", "kai"),
        ("general.name", "Kai Model"),
        ("general.author", "Sujal Kathait"),
        ("general.description",
         "Kai Model: small transformer built from scratch (own BPE tokenizer, "
         "NumPy only, no pretrained weights). Custom 'kai' architecture: "
         "llama.cpp/Ollama cannot run this file without adding Kai support; "
         "this GGUF v3 container carries the weights, config and vocabulary."),
        ("general.license", "mit"),
        ("general.alignment", ALIGNMENT),
        ("general.file_type", 0),  # gguf-py LlamaFileType.ALL_F32
        ("kai.context_length", int(config["context"])),
        ("kai.embedding_length", d),
        ("kai.block_count", int(config["n_layers"])),
        ("kai.feed_forward_length", 4 * d),
        ("kai.attention.head_count", int(config["n_heads"])),
        ("kai.attention.head_count_kv", int(config["n_heads"])),
        ("kai.attention.layer_norm_epsilon", 1e-5),
        ("kai.vocab_size", int(config["vocab_size"])),
        ("kai.tokenizer", "bpe-custom-json"),
    ]
    if tokenizer_path is not None:
        tok = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
        vocab = tok["vocab"]
        tokens = [None] * len(vocab)
        for token, idx in vocab.items():
            tokens[int(idx)] = token
        if any(t is None for t in tokens):
            raise ValueError("tokenizer vocab ids are not contiguous from 0")
        meta.append(("tokenizer.ggml.tokens", tokens))
        merges = tok.get("merges") or []
        if merges:
            meta.append(("tokenizer.ggml.merges",
                         [f"{a} {b}" for a, b in merges]))
        for key, special in (("tokenizer.ggml.padding_token_id", "<pad>"),
                             ("tokenizer.ggml.eos_token_id", "<eos>"),
                             ("tokenizer.ggml.unknown_token_id", "<unk>")):
            if special in vocab:
                meta.append((key, int(vocab[special])))
    return meta


def export_gguf(checkpoint_path, out_path, tokenizer_path=None) -> dict:
    """Export a Kai .npz checkpoint to a GGUF v3 file. Returns a summary."""
    config, params = load_checkpoint(checkpoint_path)
    meta = _metadata(config, tokenizer_path)
    tensors = [(name, np.ascontiguousarray(arr, dtype="<f4"))
               for name, arr in params.items()]

    out = bytearray()
    out += GGUF_MAGIC
    out += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(meta))
    for key, value in meta:
        vtype = _infer_vtype(value)
        out += _pack_string(key)
        out += struct.pack("<I", vtype)
        out += _pack_value(vtype, value)

    offset = 0
    offsets = {}
    for name, arr in tensors:
        offsets[name] = offset
        out += _pack_string(name)
        out += struct.pack("<I", arr.ndim)
        for dim in reversed(arr.shape):  # GGUF ne[] is reverse of NumPy shape
            out += struct.pack("<Q", int(dim))
        out += struct.pack("<IQ", 0, offset)  # type F32, offset in data section
        offset += arr.nbytes + _pad_len(arr.nbytes)

    out += b"\x00" * _pad_len(len(out))
    data_start = len(out)
    for _name, arr in tensors:
        raw = arr.tobytes(order="C")
        out += raw
        out += b"\x00" * _pad_len(len(raw))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    return {
        "path": str(out_path),
        "version": GGUF_VERSION,
        "file_size": len(out),
        "tensor_count": len(tensors),
        "metadata_count": len(meta),
        "param_count": int(sum(a.size for _, a in tensors)),
        "alignment": ALIGNMENT,
        "data_start": data_start,
        "config": {k: config[k] for k in
                   ("vocab_size", "d_model", "n_heads", "n_layers", "context")},
        "architecture": "kai",
        "note": "Custom 'kai' architecture; llama.cpp/Ollama need Kai "
                "support added before they can run this file.",
    }


class _Reader:
    def __init__(self, blob: bytes):
        self.blob = blob
        self.pos = 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, self.blob, self.pos)
        self.pos += size
        return values[0] if len(values) == 1 else values

    def string(self) -> str:
        n = self.take("<Q")
        s = self.blob[self.pos:self.pos + n].decode("utf-8")
        self.pos += n
        return s

    def value(self, vtype: int):
        if vtype == VT_UINT8:
            return self.take("<B")
        if vtype == VT_INT8:
            return self.take("<b")
        if vtype == VT_UINT16:
            return self.take("<H")
        if vtype == VT_INT16:
            return self.take("<h")
        if vtype == VT_UINT32:
            return self.take("<I")
        if vtype == VT_INT32:
            return self.take("<i")
        if vtype == VT_FLOAT32:
            return self.take("<f")
        if vtype == VT_BOOL:
            return bool(self.take("<B"))
        if vtype == VT_STRING:
            return self.string()
        if vtype == VT_UINT64:
            return self.take("<Q")
        if vtype == VT_INT64:
            return self.take("<q")
        if vtype == VT_FLOAT64:
            return self.take("<d")
        if vtype == VT_ARRAY:
            elem_type = self.take("<I")
            count = self.take("<Q")
            return [self.value(elem_type) for _ in range(count)]
        raise ValueError(f"unsupported GGUF value type {vtype}")


def read_gguf(path, load_data: bool = False) -> dict:
    """Parse a GGUF file header/metadata/tensor infos (our own verifier).

    Returns {version, metadata, tensors: {name: (numpy_shape, dtype, offset)},
    data_start, alignment, file_size}; with load_data=True also
    ``data``: {name: ndarray} reconstructed in NumPy shape/order.
    """
    blob = Path(path).read_bytes()
    r = _Reader(blob)
    magic = blob[:4]
    if magic != GGUF_MAGIC:
        raise ValueError(f"not a GGUF file: magic {magic!r}")
    r.pos = 4
    version = r.take("<I")
    tensor_count = r.take("<Q")
    kv_count = r.take("<Q")

    metadata = {}
    for _ in range(kv_count):
        key = r.string()
        metadata[key] = r.value(r.take("<I"))

    tensors = {}
    for _ in range(tensor_count):
        name = r.string()
        n_dims = r.take("<I")
        ne = [r.take("<Q") for _ in range(n_dims)]
        type_code = r.take("<I")
        offset = r.take("<Q")
        shape = tuple(reversed(ne))  # back to NumPy shape
        tensors[name] = (shape, TENSOR_TYPES.get(type_code, f"type{type_code}"),
                         offset)

    alignment = int(metadata.get("general.alignment", ALIGNMENT))
    data_start = r.pos + _pad_len(r.pos, alignment)
    result = {
        "version": version,
        "metadata": metadata,
        "tensors": tensors,
        "data_start": data_start,
        "alignment": alignment,
        "file_size": len(blob),
    }
    if load_data:
        data = {}
        for name, (shape, dtype, offset) in tensors.items():
            if dtype not in _NUMPY_DTYPES:
                raise ValueError(f"cannot load tensor {name!r} of type {dtype}")
            count = int(np.prod(shape)) if shape else 1
            start = data_start + offset
            arr = np.frombuffer(blob, dtype=_NUMPY_DTYPES[dtype],
                                count=count, offset=start)
            data[name] = arr.reshape(shape).astype(np.float64)
        result["data"] = data
    return result


def verify_gguf(path, checkpoint) -> dict:
    """Compare every GGUF tensor against the checkpoint (path or params dict)."""
    if isinstance(checkpoint, dict):
        params = checkpoint
    else:
        _config, params = load_checkpoint(checkpoint)
    parsed = read_gguf(path, load_data=True)
    mismatches = []
    max_abs_diff = 0.0
    for name, expected in params.items():
        if name not in parsed["data"]:
            mismatches.append(f"{name}: missing in GGUF")
            continue
        got = parsed["data"][name]
        if got.shape != expected.shape:
            mismatches.append(f"{name}: shape {got.shape} != {expected.shape}")
            continue
        diff = float(np.max(np.abs(got - expected))) if expected.size else 0.0
        max_abs_diff = max(max_abs_diff, diff)
        if not np.allclose(got, expected, atol=1e-6, rtol=1e-5):
            mismatches.append(f"{name}: max abs diff {diff:g}")
    for name in parsed["data"]:
        if name not in params:
            mismatches.append(f"{name}: in GGUF but not in checkpoint")
    return {
        "ok": not mismatches,
        "checked": len(params),
        "max_abs_diff": max_abs_diff,
        "mismatches": mismatches,
        "version": parsed["version"],
        "tensor_count": len(parsed["tensors"]),
    }
