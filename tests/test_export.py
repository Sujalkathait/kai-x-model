import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from kai_model.model import KaiModel, ModelConfig
from kai_model.tokenizer import BPETokenizer
from kai_model.gguf_export import export_gguf, read_gguf, verify_gguf
from kai_model.hf_export import (export_hf_bundle, publish_hf_bundle,
                                 read_safetensors_header, load_safetensors)


def _tiny_checkpoint(d):
    tok = BPETokenizer()
    tok.train("hello world hello kai model hello world maths " * 20,
              vocab_size=80)
    model = KaiModel(ModelConfig(vocab_size=tok.vocab_size, d_model=16,
                                 n_heads=2, n_layers=1, context=16))
    ckpt = Path(d) / "kai-model.npz"
    tok_path = Path(d) / "tokenizer.json"
    model.save(ckpt)
    tok.save(tok_path)
    return model, tok, ckpt, tok_path


class TestGGUFExport(unittest.TestCase):
    def test_gguf_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            model, tok, ckpt, tok_path = _tiny_checkpoint(d)
            out = Path(d) / "kai.gguf"
            summary = export_gguf(ckpt, out, tokenizer_path=tok_path)
            self.assertEqual(out.read_bytes()[:4], b"GGUF")
            self.assertEqual(summary["version"], 3)
            self.assertEqual(summary["tensor_count"], len(model.params))

            parsed = read_gguf(out, load_data=True)
            self.assertEqual(parsed["version"], 3)
            meta = parsed["metadata"]
            self.assertEqual(meta["general.architecture"], "kai")
            self.assertEqual(meta["general.alignment"], 32)
            self.assertEqual(meta["kai.context_length"], 16)
            self.assertEqual(meta["kai.embedding_length"], 16)
            self.assertEqual(meta["kai.block_count"], 1)
            self.assertEqual(meta["kai.attention.head_count"], 2)
            self.assertEqual(meta["kai.vocab_size"], tok.vocab_size)
            self.assertEqual(meta["kai.tokenizer"], "bpe-custom-json")
            self.assertNotIn("tokenizer.ggml.model", meta)
            self.assertEqual(len(meta["tokenizer.ggml.tokens"]),
                             tok.vocab_size)
            self.assertEqual(meta["tokenizer.ggml.tokens"][tok.vocab["<eos>"]],
                             "<eos>")
            self.assertEqual(parsed["data_start"] % 32, 0)

            for name, tensor in model.params.items():
                shape, dtype, _offset = parsed["tensors"][name]
                self.assertEqual(shape, tensor.data.shape, name)
                self.assertEqual(dtype, "F32", name)
                self.assertTrue(
                    np.allclose(parsed["data"][name], tensor.data,
                                atol=1e-6), name)

            result = verify_gguf(out, ckpt)
            self.assertTrue(result["ok"], result["mismatches"])
            self.assertEqual(result["checked"], len(model.params))
            self.assertLess(result["max_abs_diff"], 1e-6)

    def test_gguf_without_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            _model, _tok, ckpt, _tok_path = _tiny_checkpoint(d)
            out = Path(d) / "kai.gguf"
            export_gguf(ckpt, out)
            parsed = read_gguf(out)
            self.assertNotIn("tokenizer.ggml.tokens", parsed["metadata"])
            self.assertTrue(verify_gguf(out, ckpt)["ok"])


class TestHFExport(unittest.TestCase):
    def _bundle(self, d):
        model, tok, ckpt, tok_path = _tiny_checkpoint(d)
        card = Path(d) / "MODEL_CARD.md"
        card.write_text("# Kai Model\n\nTiny test card.\n", encoding="utf-8")
        prompt = Path(d) / "SYSTEM_PROMPT.md"
        prompt.write_text("You are Kai Model.\n", encoding="utf-8")
        bundle = Path(d) / "bundle"
        summary = export_hf_bundle(ckpt, tok_path, bundle,
                                   system_prompt_path=prompt,
                                   model_card_path=card)
        return model, tok, bundle, summary

    def test_bundle_contents(self):
        with tempfile.TemporaryDirectory() as d:
            model, tok, bundle, summary = self._bundle(d)
            expected = {"README.md", "config.json", "tokenizer.json",
                        "generation_config.json", "SYSTEM_PROMPT.md",
                        "model.safetensors", "kai-model.npz"}
            self.assertEqual({p.name for p in bundle.iterdir()}, expected)
            self.assertEqual(set(summary["files"]), expected)

            readme = (bundle / "README.md").read_text(encoding="utf-8")
            self.assertTrue(readme.startswith("---\n"))  # YAML frontmatter
            self.assertIn("license: mit", readme)
            self.assertIn("custom code is required", readme)

            config = json.loads((bundle / "config.json").read_text())
            self.assertEqual(config["architectures"], ["KaiModel"])
            self.assertEqual(config["model_type"], "kai")
            self.assertEqual(config["vocab_size"], tok.vocab_size)
            self.assertEqual(config["d_model"], 16)
            self.assertEqual(config["n_embd"], 16)
            self.assertEqual(config["n_layer"], 1)
            self.assertEqual(config["n_head"], 2)
            self.assertEqual(config["n_positions"], 16)
            self.assertEqual(config["torch_dtype"], "float32")
            self.assertTrue(config["custom_code_required"])

            tok_json = json.loads((bundle / "tokenizer.json").read_text())
            self.assertEqual(tok_json["model"]["type"], "BPE")
            self.assertEqual(tok_json["model"]["vocab"], tok.vocab)
            self.assertEqual(len(tok_json["model"]["merges"]),
                             len(tok.merges))
            self.assertEqual(tok_json["kai_original"]["vocab"], tok.vocab)
            self.assertEqual(
                [list(m) for m in tok_json["kai_original"]["merges"]],
                [list(m) for m in tok.merges])

            gen = json.loads((bundle / "generation_config.json").read_text())
            self.assertEqual(gen["eos_token_id"], tok.vocab["<eos>"])
            self.assertEqual((bundle / "SYSTEM_PROMPT.md").read_text(),
                             "You are Kai Model.\n")

    def test_safetensors_header_and_values(self):
        with tempfile.TemporaryDirectory() as d:
            model, _tok, bundle, _summary = self._bundle(d)
            path = bundle / "model.safetensors"
            info = read_safetensors_header(path)
            self.assertEqual(info["data_start"] % 8, 0)
            self.assertEqual(set(info["tensors"]), set(model.params))
            offsets = sorted(spec["data_offsets"]
                             for spec in info["tensors"].values())
            self.assertEqual(offsets[0][0], 0)
            for (_s1, e1), (s2, _e2) in zip(offsets, offsets[1:]):
                self.assertEqual(e1, s2)  # contiguous, no gaps/overlaps
            self.assertEqual(info["data_start"] + offsets[-1][1],
                             info["file_size"])
            for name, spec in info["tensors"].items():
                self.assertEqual(spec["dtype"], "F32")
                self.assertEqual(tuple(spec["shape"]),
                                 model.params[name].data.shape)
            loaded = load_safetensors(path)
            for name, tensor in model.params.items():
                self.assertTrue(np.allclose(loaded[name], tensor.data,
                                            atol=1e-6), name)

    def test_publish_without_token_is_setup_required(self):
        with tempfile.TemporaryDirectory() as d:
            _model, _tok, bundle, _summary = self._bundle(d)
            env = {k: v for k, v in os.environ.items()
                   if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    publish_hf_bundle(bundle, "someone/kai-model")
            self.assertIn("setup-required", str(ctx.exception))
            self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_publish_dry_run_needs_no_token_or_network(self):
        with tempfile.TemporaryDirectory() as d:
            _model, _tok, bundle, _summary = self._bundle(d)
            env = {k: v for k, v in os.environ.items()
                   if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True):
                plan = publish_hf_bundle(bundle, "someone/kai-model",
                                         dry_run=True)
            self.assertTrue(plan["dry_run"])
            self.assertFalse(plan["network"])
            self.assertIn("model.safetensors", plan["files"])


if __name__ == "__main__":
    unittest.main()
