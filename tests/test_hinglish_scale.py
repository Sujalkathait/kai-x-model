import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kai_model.dataset import collect, read_file
from kai_model.hinglish_data import CORE, build_hinglish_rows, write_hinglish_dataset
from kai_model.model import KaiModel, ModelConfig
from kai_model.scale import (chinchilla_tokens, count_params, memory_estimates,
                             param_breakdown, readiness_report)


def _normalize(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.! ")


class TestHinglishData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = build_hinglish_rows()

    def test_at_least_1000_unique_rows(self):
        self.assertGreaterEqual(len(self.rows), 1000)
        keys = [_normalize(r["question"]) for r in self.rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_schema_and_no_empty(self):
        for row in self.rows:
            self.assertEqual(set(row), {"question", "answer", "category"})
            self.assertTrue(row["question"].strip())
            self.assertTrue(row["answer"].strip())
            self.assertTrue(row["category"].startswith("hinglish-"))

    def test_hand_written_core_present(self):
        self.assertGreaterEqual(len(CORE), 80)
        questions = {r["question"] for r in self.rows}
        for _cat, question, _ans in CORE:
            self.assertIn(question, questions)
        categories = {r["category"] for r in self.rows}
        for expected in ("hinglish-dsa", "hinglish-dbms", "hinglish-cn",
                         "hinglish-os", "hinglish-sql", "hinglish-python",
                         "hinglish-ai", "hinglish-cyber", "hinglish-scam",
                         "hinglish-study", "hinglish-career",
                         "hinglish-maths", "hinglish-verbal", "hinglish-coding"):
            self.assertIn(expected, categories)

    def test_deterministic_and_file_matches(self):
        self.assertEqual(build_hinglish_rows(), self.rows)
        on_disk = json.loads((ROOT / "data" / "hinglish.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, self.rows)

    def test_write_roundtrip_and_dataset_collect(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hinglish.json"
            self.assertEqual(write_hinglish_dataset(path), len(self.rows))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.rows)
            text = read_file(path)
            self.assertIn("Q: Array kya hota hai?", text)
            self.assertGreater(len(text), 50_000)
            combined, report = collect([path])
            self.assertIn("hinglish.json", report[0])
            self.assertEqual(len(combined), len(text))


class TestScaleMath(unittest.TestCase):
    def test_matches_actual_model_num_params(self):
        for vocab, d, layers, ctx in [(50, 16, 1, 16), (512, 64, 2, 64),
                                      (128, 32, 3, 48)]:
            model = KaiModel(ModelConfig(vocab_size=vocab, d_model=d,
                                         n_heads=2, n_layers=layers, context=ctx))
            self.assertEqual(count_params(vocab, d, layers, ctx),
                             model.num_params())

    def test_tied_head_removes_exactly_head_matrix(self):
        untied = count_params(32000, 2560, 24, 4096)
        tied = count_params(32000, 2560, 24, 4096, tied_head=True)
        self.assertEqual(untied - tied, 2560 * 32000)
        breakdown = param_breakdown(32000, 2560, 24, 4096)
        self.assertEqual(breakdown["per_layer"], 12 * 2560 ** 2 + 9 * 2560)
        self.assertEqual(breakdown["total"], untied)

    def test_kai_2b_exact_numbers(self):
        # configs/kai-2b.json: vocab 32000, d 2560, layers 24, ctx 4096
        self.assertEqual(count_params(32000, 2560, 24, 4096), 2_062_320_640)
        self.assertEqual(count_params(32000, 2560, 24, 4096, tied_head=True),
                         1_980_400_640)
        mem = memory_estimates(2_062_320_640)
        self.assertAlmostEqual(mem["weights_fp16"]["gb"], 4.12464128)
        self.assertAlmostEqual(mem["weights_fp32"]["gb"], 8.24928256)
        self.assertAlmostEqual(mem["adam_training"]["gb"], 32.99713024)
        self.assertEqual(mem["adam_training"]["bytes_per_param"], 16)
        self.assertAlmostEqual(mem["adam_training_fp16_copy"]["gb"], 37.12177152)
        self.assertEqual(mem["adam_training_fp16_copy"]["bytes_per_param"], 18)
        self.assertEqual(chinchilla_tokens(2_062_320_640), 41_246_412_800)
        self.assertEqual(chinchilla_tokens(1_980_400_640), 39_608_012_800)

    def test_readiness_report_on_real_config(self):
        config = json.loads((ROOT / "configs" / "kai-2b.json").read_text(encoding="utf-8"))
        report = readiness_report(config, current_tokens=6_150_000)
        self.assertEqual(report["status"], "NOT TRAINED")
        self.assertFalse(report["trained"])
        self.assertEqual(report["params"], 2_062_320_640)
        self.assertEqual(report["params_tied_head"], 1_980_400_640)
        self.assertAlmostEqual(report["data_fraction_of_chinchilla"],
                               6_150_000 / 41_246_412_800)
        self.assertEqual(report["tokens_still_needed"],
                         41_246_412_800 - 6_150_000)
        claims = report["claim_checks"]
        # config corrected to exact-derived 2.06B (was 2.03B, ~1.6% low)
        self.assertTrue(claims["approx_params"]["approx_correct"])
        self.assertAlmostEqual(claims["approx_params"]["exact"], 2.06232064)
        self.assertLess(claims["approx_params"]["abs_error"], 0.01)
        self.assertTrue(claims["weights_fp16_gb"]["approx_correct"])       # 4.1 vs 4.125
        self.assertTrue(claims["training_memory_gb_approx"]["approx_correct"])  # 33 vs 33.0
        self.assertTrue(claims["training_tokens_needed_approx"]["approx_correct"])  # corrected 41.2 vs 41.25

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            count_params(0, 64, 2, 64)
        with self.assertRaises(ValueError):
            readiness_report({"vocab_size": 100, "d_model": 63, "n_heads": 4,
                              "n_layers": 2, "context": 64})


if __name__ == "__main__":
    unittest.main()
