import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from kai_model.model import KaiModel, ModelConfig, sampling_probs


class TestDecoding(unittest.TestCase):
    def test_greedy_is_argmax_and_deterministic(self):
        m = KaiModel(ModelConfig(vocab_size=40, d_model=16, n_heads=2,
                                 n_layers=1, context=16))
        a = m.generate([1, 2, 3], max_new=8, temperature=0)
        b = m.generate([1, 2, 3], max_new=8, temperature=0, seed=99)
        self.assertEqual(a, b)

    def test_seeded_sampling_deterministic(self):
        m = KaiModel(ModelConfig(vocab_size=40, d_model=16, n_heads=2,
                                 n_layers=1, context=16))
        a = m.generate([1, 2], max_new=8, temperature=0.8, seed=7)
        b = m.generate([1, 2], max_new=8, temperature=0.8, seed=7)
        self.assertEqual(a, b)

    def test_top_k_one_equals_greedy(self):
        logits = np.array([0.1, 2.0, 0.5, -1.0])
        p = sampling_probs(logits, temperature=1.0, top_k=1, top_p=None,
                           repetition_penalty=1.0)
        self.assertEqual(int(np.argmax(p)), 1)
        self.assertAlmostEqual(p[1], 1.0)

    def test_top_p_keeps_only_nucleus(self):
        logits = np.log([0.7, 0.2, 0.1])
        p = sampling_probs(logits, temperature=1.0, top_k=None, top_p=0.75,
                           repetition_penalty=1.0)
        self.assertEqual(p[2], 0.0)
        self.assertAlmostEqual(p.sum(), 1.0)

    def test_repetition_penalty_lowers_seen_token(self):
        logits = np.array([2.0, 1.9, 0.0])
        plain = sampling_probs(logits, temperature=1.0, top_k=None,
                               top_p=None, repetition_penalty=1.0)
        penalised = sampling_probs(logits, temperature=1.0, top_k=None,
                                   top_p=None, repetition_penalty=2.0,
                                   previous_ids=[0])
        self.assertLess(penalised[0], plain[0])

    def test_invalid_params_raise(self):
        m = KaiModel(ModelConfig(vocab_size=20, d_model=8, n_heads=2,
                                 n_layers=1, context=8))
        for kw in ({"temperature": -1}, {"top_k": 0}, {"top_p": 0},
                   {"top_p": 1.5}, {"repetition_penalty": 0}):
            with self.assertRaises(ValueError, msg=str(kw)):
                m.generate([1], max_new=1, **kw)
        with self.assertRaises(ValueError):
            m.generate([], max_new=1)


class TestDbSchema(unittest.TestCase):
    def test_schema_tables_and_parse(self):
        from kai_model.db import validate_schema
        r = validate_schema()
        self.assertEqual(r["tables_present"], r["tables_expected"])
        self.assertTrue(r["valid"])
        if r["statements"] is not None:
            self.assertGreaterEqual(r["statements"], 30)

    def test_apply_without_url_is_setup_required(self):
        import os
        from kai_model.db import apply_schema
        old = os.environ.pop("DATABASE_URL", None)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                apply_schema()
            self.assertIn("setup-required", str(ctx.exception))
        finally:
            if old:
                os.environ["DATABASE_URL"] = old


try:
    import fastapi  # noqa: F401
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed (pip install 'kai-model[api]')")
class TestFastAPI(unittest.TestCase):
    def test_health_and_chat(self):
        from fastapi.testclient import TestClient
        from kai_model.api import create_app
        client = TestClient(create_app(
            answer_fn=lambda q, t: f"answer to {q}"))
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertIn("checkpoint_ready", h.json())
        c = client.post("/chat", json={"question": "calculate 6*7"})
        self.assertEqual(c.status_code, 200)
        self.assertIn("calculate 6*7", c.json()["answer"])
        self.assertEqual(client.post("/chat", json={}).status_code, 422)


try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install 'kai-model[torch]')")
class TestTorchSmoke(unittest.TestCase):
    def test_train_generate_checkpoint_roundtrip(self):
        from kai_model.torch_model import smoke_test
        r = smoke_test(epochs=2)
        self.assertTrue(r["loss_decreased"], r)
        self.assertTrue(r["checkpoint_reload_matches"], r)
        self.assertEqual(len(r["generated_greedy"]), 10)


if __name__ == "__main__":
    unittest.main()
