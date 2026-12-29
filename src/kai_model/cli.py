"""CLI:
  python -m kai_model collect                 # internet data -> data/internet.txt
  python -m kai_model train --epochs 40       # train from scratch
  python -m kai_model chat                    # chat with your model
  python -m kai_model generate "Q: What is AI?"
  python -m kai_model serve                   # web UI + API on :8000
  python -m kai_model eval                    # accuracy benchmark per category
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .collect import collect_internet
from .dataset import collect
from .coding import solve_coding
from .maths import solve_maths
from .reasoning import reason
from .scam import check_scam
from .model import KaiModel
from .verbal import solve_verbal
from .tokenizer import BPETokenizer
from .train import train as train_model

CKPT = Path("checkpoints")


def _load():
    model = KaiModel.load(CKPT / "kai-model.npz")
    tok = BPETokenizer.load(CKPT / "tokenizer.json")
    return model, tok


def answer(model, tok, question: str, temperature=0.7) -> str:
    thought = reason(question)
    if thought:
        return thought
    exact = solve_maths(question)
    if exact:
        return exact + "  [exact calculation]"
    verbal = solve_verbal(question)
    if verbal:
        return verbal + "  [verbal engine]"
    code = solve_coding(question)
    if code:
        return code
    if any(w in question.lower() for w in ("otp", "scam", "lottery", "qr scan")):
        r = check_scam(question)
        if r["score"] >= 25:
            return f"Risk score: {r['score']}/100. {r['verdict']} {r['help']}"
    prompt = f"Q: {question}\nA:"
    ids = tok.encode(prompt)
    out = model.generate(ids, max_new=80, temperature=temperature,
                         eos_id=tok.vocab["<eos>"])
    text = tok.decode(out)
    return text.split("Q:")[0].strip()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kai-model")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--data", nargs="*", default=["data"])
    t.add_argument("--vocab", type=int, default=512)
    t.add_argument("--d-model", type=int, default=64)
    t.add_argument("--layers", type=int, default=2)
    g = sub.add_parser("generate")
    g.add_argument("prompt")
    sub.add_parser("chat")
    tc = sub.add_parser("teach")
    tc.add_argument("text", help="'question | answer'")
    sc = sub.add_parser("scam-check")
    sc.add_argument("message")
    v = sub.add_parser("vectordb")
    v.add_argument("action", choices=["build", "search", "stats", "weights"])
    v.add_argument("query", nargs="?", default="")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    e = sub.add_parser("eval", help="accuracy benchmark: maths/verbal/coding/reasoning/scam")
    e.add_argument("--n", type=int, default=100, help="questions per category")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--json", action="store_true")
    e.add_argument("--verbose", action="store_true", help="show sample failures")
    args = p.parse_args(argv)

    if args.cmd == "collect":
        text = collect_internet()
        Path("data").mkdir(exist_ok=True)
        Path("data/internet.txt").write_text(text, encoding="utf-8")
        print(f"saved data/internet.txt ({len(text)} chars)")
        return 0
    if args.cmd == "train":
        text, report = collect(args.data)
        print("\n".join(report))
        if len(text) < 500:
            print("Dataset too small. Add files to data/ or run: python -m kai_model collect")
            return 1
        # Repeat Q&A so the tiny model actually learns answer format
        model, tok, history = train_model(
            text, vocab_size=args.vocab, d_model=args.d_model,
            n_layers=args.layers, epochs=args.epochs)
        CKPT.mkdir(exist_ok=True)
        model.save(CKPT / "kai-model.npz")
        tok.save(CKPT / "tokenizer.json")
        (CKPT / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"saved checkpoints/kai-model.npz ({model.num_params():,} params)")
        from .vectordb import VectorDB
        VectorDB("vectordb").save_weights(model, tok, version="v1",
                                          note=f"epochs={args.epochs}")
        print("weights also saved in vectordb/weights/v1")
        print("sample:", answer(model, tok, "What is prompt injection?"))
        return 0
    if args.cmd == "teach":
        from .router import teach
        from .vectordb import VectorDB
        if "|" not in args.text:
            print("Use: teach 'question | answer'"); return 1
        q, a = [x.strip() for x in args.text.split("|", 1)]
        print(teach(q, a, vectordb=VectorDB.load("vectordb")))
        return 0
    if args.cmd == "scam-check":
        from .scam import check_scam
        r = check_scam(args.message)
        print(f"Risk score: {r['score']}/100")
        print(r["verdict"])
        for reason in r["reasons"]:
            print("-", reason)
        print(r["help"])
        return 0
    if args.cmd == "generate":
        model, tok = _load()
        ids = tok.encode(args.prompt)
        print(tok.decode(model.generate(ids, max_new=80, eos_id=tok.vocab["<eos>"])))
        return 0
    if args.cmd == "chat":
        model, tok = _load()
        print("Kai Model chat (your own model). 'exit' to quit.")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if q.lower() in ("exit", "quit"):
                return 0
            if q:
                print("kai>", answer(model, tok, q))
    if args.cmd == "vectordb":
        from .vectordb import VectorDB
        db = VectorDB.load("vectordb")
        if args.action == "build":
            import json as _json
            texts, metas = [], []
            for f in Path("data").glob("*.json"):
                try:
                    for row in _json.loads(f.read_text(encoding="utf-8")):
                        if isinstance(row, dict) and "question" in row:
                            texts.append(row["question"] + " " + row["answer"])
                            metas.append({"source": f.name, "answer": row["answer"]})
                except Exception:
                    pass
            db.add(texts, metas)
            db.save()
            print(f"vector DB built: {len(db.texts)} vectors, dim 1024, saved vectordb/")
        elif args.action == "search":
            for hit in db.search(args.query, top_k=3):
                print(f"{hit['score']:.3f}  {hit['text'][:120]}")
        elif args.action == "weights":
            print(db.list_weights() or "no weights saved yet (train first)")
        else:
            print(f"vectors: {len(db.texts)}, dim: 1024, weights: {db.list_weights()}")
        return 0
    if args.cmd == "eval":
        from .eval import format_report, run_eval
        results = run_eval(n=args.n, seed=args.seed)
        print(json.dumps(results, indent=2) if args.json
              else format_report(results, verbose=args.verbose))
        return 0
    if args.cmd == "serve":
        from .serve import serve
        serve(args.port, _load, answer)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
