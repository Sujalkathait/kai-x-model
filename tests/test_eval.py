import unittest

from kai_model.eval import format_report, run_eval


class TestEval(unittest.TestCase):
    def test_eval_runs_and_scores(self):
        results = run_eval(n=20, seed=1)
        for name in ("maths", "verbal", "coding", "reasoning", "scam"):
            self.assertEqual(results[name]["total"], 20)
            self.assertGreaterEqual(results[name]["accuracy"], 80.0)
        self.assertEqual(results["overall"]["total"], 100)
        self.assertIn("overall", format_report(results))

    def test_eval_deterministic(self):
        self.assertEqual(run_eval(n=10, seed=7), run_eval(n=10, seed=7))


if __name__ == "__main__":
    unittest.main()
