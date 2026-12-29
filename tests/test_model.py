import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from kai_model.autograd import Tensor, cross_entropy
from kai_model.tokenizer import BPETokenizer
from kai_model.model import KaiModel, ModelConfig
from kai_model.dataset import collect, qa_rows_to_text
from kai_model.train import train

class TestScratch(unittest.TestCase):
    def test_autograd_gradient(self):
        x = Tensor(np.array([[2.0, 3.0]]))
        w = Tensor(np.array([[1.0], [2.0]]))
        loss = (x @ w).sum()
        loss.backward()
        self.assertTrue(np.allclose(w.grad, [[2.0], [3.0]]))

    def test_tokenizer_roundtrip(self):
        tok = BPETokenizer()
        tok.train("hello world hello kai agent hello world " * 20, vocab_size=80)
        ids = tok.encode("hello world")
        self.assertIn("hello", tok.decode(ids))

    def test_model_forward_shape(self):
        m = KaiModel(ModelConfig(vocab_size=50, d_model=16, n_heads=2, n_layers=1, context=16))
        out = m.forward(np.array([1, 2, 3]))
        self.assertEqual(out.data.shape, (3, 50))

    def test_training_loss_goes_down(self):
        text = "Q: What is AI?\nA: AI is artificial intelligence.\n\n" * 40
        model, tok, hist = train(text, vocab_size=80, d_model=32, n_layers=1,
                                 context=32, epochs=8, batch_size=8, log=lambda *a: None)
        self.assertLess(hist[-1]["train_loss"], hist[0]["train_loss"])

    def test_dataset_qa_and_collect(self):
        self.assertIn("Q: hi", qa_rows_to_text([{"question": "hi", "answer": "hello"}]))
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.txt").write_text("hello data", encoding="utf-8")
            text, report = collect([d])
            self.assertIn("hello data", text)

    def test_save_load_weights(self):
        m = KaiModel(ModelConfig(vocab_size=30, d_model=16, n_heads=2, n_layers=1, context=8))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.npz"; m.save(p)
            m2 = KaiModel.load(p)
            self.assertTrue(np.allclose(m.params["head"].data, m2.params["head"].data))

if __name__ == "__main__":
    unittest.main()

class TestMathsVerbal(unittest.TestCase):
    def test_maths_exact(self):
        from kai_model.maths import solve_maths
        self.assertIn("= 96", solve_maths("calculate 12*8"))
        self.assertIn("= 100", solve_maths("20% of 500"))
        self.assertIn("x = 4", solve_maths("2x + 6 = 14"))
        self.assertIn("8 + 2 = 10", solve_maths("2, 4, 6, 8"))
        self.assertIn("120", solve_maths("factorial of 5"))
        self.assertIn("prime", solve_maths("is 17 prime"))
        self.assertIsNone(solve_maths("what is prompt injection"))

    def test_verbal_exact(self):
        from kai_model.verbal import solve_verbal
        self.assertIn("joyful", solve_verbal("synonym of happy"))
        self.assertIn("sad", solve_verbal("antonym of happy"))
        self.assertIn("puppy", solve_verbal("cat : kitten :: dog : ?"))
        self.assertIn("car", solve_verbal("odd one out apple banana mango car"))
        self.assertIn("5 vowels", solve_verbal("vowels in education"))

class TestVectorDB(unittest.TestCase):
    def test_search_and_weights_registry(self):
        from kai_model.vectordb import VectorDB
        with tempfile.TemporaryDirectory() as d:
            db = VectorDB(d)
            db.add(["prompt injection tricks AI agents", "cats are small animals"],
                   [{"answer": "a"}, {"answer": "b"}])
            db.save()
            hits = VectorDB.load(d).search("prompt injection")
            self.assertIn("prompt injection", hits[0]["text"])
            m = KaiModel(ModelConfig(vocab_size=30, d_model=16, n_heads=2, n_layers=1, context=8))
            tok = BPETokenizer(); tok.train("hello world " * 10, vocab_size=40)
            db.save_weights(m, tok, version="v-test")
            self.assertEqual(db.list_weights()[0]["version"], "v-test")
            m2, _ = db.load_weights("v-test")
            self.assertEqual(m2.num_params(), m.num_params())

class TestTriBrain(unittest.TestCase):
    def test_router_brains(self):
        from kai_model.router import route, teach
        from kai_model.vectordb import VectorDB
        self.assertEqual(route("calculate 6*7")["brain"], "exact-maths")
        self.assertEqual(route("synonym of big")["brain"], "exact-verbal")
        with tempfile.TemporaryDirectory() as d:
            db = VectorDB(d)
            teach("Who is Kai?", "Kai is Sujal model.", data_file=f"{d}/t.json", vectordb=db)
            r = route("Who is Kai?", vectordb=db)
            self.assertEqual(r["brain"], "vector-memory")
            self.assertIn("Sujal", r["answer"])

class TestScamShield(unittest.TestCase):
    def test_scam_detection(self):
        from kai_model.scam import check_scam
        self.assertGreaterEqual(check_scam("Urgent share OTP click link")["score"], 50)
        self.assertEqual(check_scam("Kal class 10 baje hai")["score"], 0)

class TestCoding(unittest.TestCase):
    def test_coding(self):
        from kai_model.coding import solve_coding
        self.assertIn("is_prime", solve_coding("write python code for prime number"))
        self.assertIsNone(solve_coding("what is weather today"))

class TestReasoning(unittest.TestCase):
    def test_reasoning(self):
        from kai_model.reasoning import reason
        out = reason("Solve for x: 3x + 5 = 20")
        self.assertIn("x = 5", out)
        self.assertIn("Check", out)
        self.assertIn("Answer: 30", reason("What is 15% of 200?"))

class TestCodingReasoning(unittest.TestCase):
    def test_coding_reasoning(self):
        from kai_model.coding import solve_coding
        out = solve_coding("write python code for prime number")
        self.assertIn("Soch:", out)
        self.assertIn("Algorithm:", out)
        self.assertIn("Test:", out)

class TestUnseenCoding(unittest.TestCase):
    def test_median_reasoning(self):
        from kai_model.coding import solve_coding
        out = solve_coding("Median of two sorted arrays, O(log(m+n))")
        self.assertIn("binary partition", out)
        self.assertIn("Test:", out)

class TestUnseenPatterns2(unittest.TestCase):
    def test_patterns(self):
        from kai_model.coding import solve_coding
        for q, marker in [("Valid parentheses", "stack"),
                          ("Longest substring without repeating", "sliding window"),
                          ("Merge intervals", "sort"),
                          ("Reverse linked list", "prev"),
                          ("BFS or DFS graph", "queue"),
                          ("Climbing stairs DP", "ways(n)")]:
            out = solve_coding(q)
            self.assertIn(marker, out)
            self.assertIn("Complexity:", out)

class TestReasoningExpanded(unittest.TestCase):
    def test_expanded_types(self):
        from kai_model.reasoning import reason
        cases = [
            ("Solve quadratic x^2 - 5x + 6 = 0", "x = 3 or x = 2"),
            ("Solve x^2 + 2x + 5 = 0", "No real roots"),
            ("Find HCF of 24 and 36", "HCF = 12"),
            ("Find LCM of 4 and 6", "LCM = 12"),
            ("Divide Rs 700 in ratio 3:4", "300 and 400"),
            ("Simplify ratio 12:18", "Answer: 2:3"),
            ("A can do work in 10 days, B can do work in 15 days, together kitne din?", "Together 6 days"),
            ("10 men can complete work in 12 days, 15 men kitne din?", "Answer: 8 days"),
            ("Average speed going 40 km/h returning 60 km/h", "Average speed 48 km/h"),
            ("Compound interest on 10000 at 10% for 2 years", "Compound Interest Rs 2100"),
            ("Perimeter of rectangle length 10 width 5", "Perimeter = 30"),
            ("Perimeter of square side 7", "Perimeter = 28"),
            ("Right triangle legs 3 and 4, find hypotenuse", "Hypotenuse = 5"),
            ("Hypotenuse 13, one side 5, find other side of right triangle", "Other side = 12"),
        ]
        for q, expected in cases:
            out = reason(q)
            self.assertIsNotNone(out, q)
            self.assertIn("Soch:", out, q)
            self.assertIn("Algorithm:", out, q)
            self.assertIn("Check:", out, q)
            self.assertIn(expected, out, q)

class TestPptx(unittest.TestCase):
    def test_pptx_ingest(self):
        import tempfile, zipfile
        from pathlib import Path
        from kai_model.dataset import read_file
        xml = ('<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
               'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody>'
               '<a:p><a:r><a:t>Hello Kai</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "t.pptx"
            with zipfile.ZipFile(f, "w") as z:
                z.writestr("ppt/slides/slide1.xml", xml)
            self.assertEqual(read_file(f), "Hello Kai")
