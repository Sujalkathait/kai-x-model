import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kai_model.intelligence import (detect_language, detect_intent, keywords,
    check_ambiguity, verify_answer, plan_task, understand_prompt, scorecard)

class TestIntelligence(unittest.TestCase):
    def test_language(self):
        self.assertEqual(detect_language("What is normalization?"), "en")
        self.assertEqual(detect_language("DHCP kaise kaam karta hai, batao"), "hinglish")
        self.assertEqual(detect_language("नमस्ते, कैसे हो"), "hi")

    def test_intent_and_keywords(self):
        self.assertEqual(detect_intent("calculate 15% of 2000")["intent"], "maths")
        self.assertEqual(detect_intent("write python code for prime number")["intent"], "coding")
        self.assertEqual(detect_intent("TCP vs UDP difference")["intent"], "compare")
        self.assertIn("normalization", keywords("What is normalization in DBMS?"))

    def test_ambiguity(self):
        self.assertTrue(check_ambiguity("bank")["ambiguous"])
        self.assertTrue(check_ambiguity("explain it")["ambiguous"])
        self.assertFalse(check_ambiguity(
            "Explain normalization in DBMS with example")["ambiguous"])

    def test_verify_answer_guard(self):
        bad = verify_answer("Answer is always 9999 guaranteed.",
                            evidence="Normalization removes redundancy.", question="What is normalization?")
        self.assertFalse(bad["ok"])
        good = verify_answer("Normalization removes redundancy.",
                             evidence="Normalization removes redundancy in tables.")
        self.assertTrue(good["ok"]); self.assertGreater(good["supported_ratio"], 0)

    def test_plan_and_understand(self):
        self.assertTrue(any("Verify" in s for s in plan_task("solve 3x-5=16")))
        u = understand_prompt("SQL JOIN kya hai, samjhao")
        self.assertEqual(u["language"], "hinglish"); self.assertIn("sql", u["keywords"])

    def test_scorecard_honest(self):
        s = scorecard()
        self.assertEqual(s["total_layers"], 30)
        self.assertEqual(s["total_capabilities"], 300)
        self.assertEqual(s["built"] + s["partial"] + s["roadmap"], 30)
        multi = [l for l in s["layers"] if l["name"] == "Multimodal intelligence"][0]
        self.assertEqual(multi["status"], "roadmap")
        self.assertTrue(all(len(l["capabilities"]) == 10 for l in s["layers"]))

if __name__ == "__main__":
    unittest.main()
