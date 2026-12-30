"""CLI:
  python -m kai_model collect                 # internet data -> data/internet.txt
  python -m kai_model train --epochs 40       # train from scratch
  python -m kai_model chat                    # chat with your model
  python -m kai_model generate "Q: What is AI?"
  python -m kai_model serve                   # web UI + API on :8000
  python -m kai_model eval                    # accuracy benchmark per category
  python -m kai_model doctor                  # what is installed / setup-required
  python -m kai_model ocr FILE|--status       # OCR scanned PDF / image
  python -m kai_model media FILE              # image/audio/video metadata (+OCR)
  python -m kai_model export-gguf OUT.gguf    # GGUF v3 export (custom 'kai' arch)
  python -m kai_model export-hf DIR           # Hugging Face bundle (dry-run publish)
  python -m kai_model kai-2b-check            # exact 2B params/memory/data readiness
  python -m kai_model db-check                # validate docs/schema.sql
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
    g = sub.add_parser("generate", help="neural generation (temp 0 = greedy)")
    g.add_argument("prompt")
    g.add_argument("--max-new", type=int, default=80)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--top-k", type=int, default=40)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--repetition-penalty", type=float, default=1.15)
    g.add_argument("--seed", type=int, default=None)
    ch = sub.add_parser("chat")
    ch.add_argument("--temperature", type=float, default=0.7)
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
    oc = sub.add_parser("ocr", help="OCR a scanned PDF or image")
    oc.add_argument("file", nargs="?")
    oc.add_argument("--status", action="store_true")
    oc.add_argument("--lang", default="eng+hin")
    oc.add_argument("--out", default=None, help="write text to this .txt file")
    md = sub.add_parser("media", help="image/audio/video metadata (not understanding)")
    md.add_argument("file")
    md.add_argument("--transcribe", action="store_true",
                    help="speech-to-text (needs whisper installed)")
    gg = sub.add_parser("export-gguf", help="export checkpoint as GGUF v3")
    gg.add_argument("out", nargs="?", default="kai-model.gguf")
    gg.add_argument("--checkpoint", default="checkpoints/kai-model.npz")
    gg.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    vg = sub.add_parser("verify-gguf", help="parse a GGUF file back + compare")
    vg.add_argument("file")
    vg.add_argument("--checkpoint", default="checkpoints/kai-model.npz")
    hf = sub.add_parser("export-hf", help="build Hugging Face bundle directory")
    hf.add_argument("out", nargs="?", default="hf-bundle")
    hf.add_argument("--checkpoint", default="checkpoints/kai-model.npz")
    hf.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    pf = sub.add_parser("publish-hf", help="publish bundle (needs HF_TOKEN)")
    pf.add_argument("bundle", nargs="?", default="hf-bundle")
    pf.add_argument("--repo", required=True, help="e.g. Sujalkathait/kai-model")
    pf.add_argument("--dry-run", action="store_true")
    kb = sub.add_parser("kai-2b-check", help="exact Kai-2B readiness (NOT trained)")
    kb.add_argument("--config", default="configs/kai-2b.json")
    kb.add_argument("--current-tokens", type=int, default=6154721,
                    help="tokens in largest completed run")
    sub.add_parser("doctor", help="installed vs setup-required components")
    sub.add_parser("torch-smoke", help="tiny PyTorch train/generate/checkpoint check")
    sub.add_parser("db-check", help="validate docs/schema.sql (pglast if present)")
    sub.add_parser("db-apply", help="apply schema.sql (needs DATABASE_URL)")
    hd = sub.add_parser("hinglish-data", help="regenerate data/hinglish.json")
    hd.add_argument("--out", default="data/hinglish.json")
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
        try:
            out = model.generate(
                ids, max_new=args.max_new, temperature=args.temperature,
                top_k=args.top_k or None, top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed, eos_id=tok.vocab["<eos>"])
        except ValueError as e:
            print(f"error: {e}"); return 2
        print(tok.decode(out))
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
                print("kai>", answer(model, tok, q, temperature=args.temperature))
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

    if args.cmd == "ocr":
        from .ocr import OCRSetupRequired, ocr_image, ocr_pdf, ocr_status
        if args.status or not args.file:
            print(json.dumps(ocr_status(), indent=2)); return 0
        try:
            text = (ocr_pdf(args.file, lang=args.lang)
                    if args.file.lower().endswith(".pdf")
                    else ocr_image(args.file, lang=args.lang))
        except OCRSetupRequired as e:
            print(str(e)); return 1
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"saved {args.out} ({len(text)} chars)")
        else:
            print(text)
        return 0
    if args.cmd == "media":
        from .multimodal import SetupRequired, inspect_media, transcribe_audio
        try:
            result = ({"transcript": transcribe_audio(args.file)}
                      if args.transcribe else inspect_media(args.file))
        except SetupRequired as e:
            print(str(e)); return 1
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0
    if args.cmd == "export-gguf":
        from .gguf_export import export_gguf
        print(json.dumps(export_gguf(args.checkpoint, args.out,
                                     tokenizer_path=args.tokenizer),
                         indent=2, default=str))
        print("note: custom 'kai' architecture - llama.cpp/Ollama cannot run "
              "it until upstream arch support exists. See docs/OPEN_SOURCE_RELEASE.md")
        return 0
    if args.cmd == "verify-gguf":
        from .gguf_export import verify_gguf
        print(json.dumps(verify_gguf(args.file, args.checkpoint),
                         indent=2, default=str))
        return 0
    if args.cmd == "export-hf":
        from .hf_export import export_hf_bundle
        print(json.dumps(export_hf_bundle(args.checkpoint, args.tokenizer,
                                          args.out), indent=2, default=str))
        return 0
    if args.cmd == "publish-hf":
        from .hf_export import publish_hf_bundle
        try:
            print(json.dumps(publish_hf_bundle(args.bundle, args.repo,
                                               dry_run=args.dry_run),
                             indent=2, default=str))
        except (RuntimeError, FileNotFoundError) as e:
            print(str(e)); return 1
        return 0
    if args.cmd == "kai-2b-check":
        from .scale import readiness_report
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        print(json.dumps(readiness_report(config, args.current_tokens),
                         indent=2, default=str))
        return 0
    if args.cmd == "doctor":
        return _doctor()
    if args.cmd == "torch-smoke":
        from .torch_model import smoke_test, torch_status
        if not torch_status()["available"]:
            print("setup-required: pip install 'kai-model[torch]' "
                  "(Colab: runtime already has torch + T4 GPU)")
            return 1
        print(json.dumps(smoke_test(), indent=2, default=str))
        return 0
    if args.cmd == "db-check":
        from .db import validate_schema
        print(json.dumps(validate_schema(), indent=2, default=str))
        return 0
    if args.cmd == "db-apply":
        from .db import apply_schema
        try:
            print(json.dumps(apply_schema(), indent=2, default=str))
        except RuntimeError as e:
            print(str(e)); return 1
        return 0
    if args.cmd == "hinglish-data":
        from .hinglish_data import write_hinglish_dataset
        n = write_hinglish_dataset(args.out)
        print(f"saved {args.out} ({n} unique Hinglish Q&A rows)")
        return 0
    return 0


def _doctor() -> int:
    """Honest component check: installed vs setup-required, no fake ready."""
    import os
    import shutil
    from .ocr import ocr_status
    from .torch_model import torch_status
    try:
        import fastapi  # noqa: F401
        api = "installed"
    except ImportError:
        api = "setup-required: pip install 'kai-model[api]'"
    checks = {
        "checkpoint": (CKPT / "kai-model.npz").exists(),
        "tokenizer": (CKPT / "tokenizer.json").exists(),
        "torch": torch_status(),
        "fastapi": api,
        "ocr": ocr_status(),
        "ffprobe": shutil.which("ffprobe") or "setup-required (ffmpeg)",
        "whisper": shutil.which("whisper") or "setup-required (openai-whisper)",
        "HF_TOKEN_set": bool(os.environ.get("HF_TOKEN")),
        "DATABASE_URL_set": bool(os.environ.get("DATABASE_URL")),
        "kai_2b": "NOT TRAINED - run: python -m kai_model kai-2b-check",
    }
    print(json.dumps(checks, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
