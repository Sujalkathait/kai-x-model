# Kai Model — your own AI model from scratch

Not an agent. Not an API chatbot. A small **transformer language model**
trained from zero on your data + internet data. No pretrained weights,
no external AI API for answers.

**Positioning:** India's student-first tiny AI — maths, verbal, coding,
reasoning and scam safety, Hinglish-friendly, runs offline on a normal
laptop, open source, and learns its owner's own data.

## Tri-Brain architecture

A plain tiny language model only guesses the next token. Kai Model routes
each question to the brain that can actually answer it:

1. **Exact Brain** — maths, verbal, reasoning and coding engines.
   Calculation is computed, not guessed, with steps and a check.
2. **Memory Brain** — vector database (TF-IDF hashed embeddings,
   1024 dimensions, cosine search) over the Q&A dataset and the owner's
   own documents (RAG).
3. **Neural Brain** — from-scratch BPE tokenizer + GPT-style transformer
   (embeddings, multi-head causal attention, MLP, LayerNorm, residuals),
   trained with a from-scratch autograd engine and Adam.

The router (`router.py`) picks the brain. In the CLI it can show which
brain answered and its confidence; the **chat UI stays clean** — only the
user's message and the model's answer, no brain labels, confidence
scores, loss or parameter counts on the chat screen. Technical details
live in the Dataset / Train / Learn views.

## Reasoning brain — think, don't copy

`reasoning.py` does not copy memorised answers. It parses the numbers
from the question, classifies the problem, chooses the algorithm, solves
step by step, then verifies by plugging the answer back:

```
Solve for x: 7x - 4 = 45
Soch: algebra equation hai, x akela karna hai
Algorithm: inverse operations
Step 1: 7x = 45 - (-4) = 49
Step 2: x = 49 / 7 = 7
Check: 7 x 7 + (-4) = 45 ✓
Answer: x = 7
```

Covered: linear algebra, percentage, area (rectangle/triangle/circle),
mean, fractions, sequences (arithmetic/geometric), profit/loss, simple
interest, speed/distance/time, and algorithm choice (sort/search).

## Coding brain

`coding.py` answers coding questions in the same thinking style:
**Soch → Algorithm choice → Code → Test example → Complexity.**
Python programs (prime, Fibonacci, factorial, palindrome, bubble sort,
binary search, calculator, table, vowels, list programs), a simple HTML
page and a Python API server. It also reasons about unseen problem
patterns — e.g. *Median of Two Sorted Arrays* (sorted + O(log) requirement
→ binary partition, verified on the examples) and *Two Sum* (hash-map
pattern).

## Scam-Shield

`scam.py`: paste a suspicious message, get a 0–100 risk score with
Hinglish reasons (OTP requests, urgency pressure, suspicious links, QR
payment tricks, fake job fees, fake KYC, gift cards, deepfake/voice
clone) plus official help: **1930** and **cybercrime.gov.in**.
Works in chat and via CLI:

```bash
PYTHONPATH=src python3 -m kai_model scam-check "Urgent! Share OTP and click this link"
```

## Datasets (in `data/`)

| Dataset | Rows | Notes |
|---|---:|---|
| `math_100k.jsonl` | 100,000 | Owner-provided. Arithmetic 40,000; percentages, fractions, algebra, geometry, exponents, statistics 10,000 each; 83,126 unique questions. Same data was provided as CSV/JSON/JSONL — JSONL is the canonical copy kept here. |
| `training_50000.json` | 50,000 | Generated, answers code-computed/verified: maths 47,935, verbal 2,000, general 60, Hinglish 5 |
| `training_10000.json` | 10,000 | Earlier generated set: maths 7,935, verbal 2,000, general 60, Hinglish 5 |
| `reasoning.json` | 5,000 | Reasoning traces (Soch → Algorithm → Steps → Check → Answer) |
| `coding.json` | 476 | Coding Q&A variants + verified code-output questions |
| `maths.json` / `verbal.json` | 229 / 51 | Seed maths and verbal examples |
| `qa.json` / `taught.json` | 16 / 1 | Seed Q&A and owner-taught Q&A |
| `internet.txt` | 218,351 chars | Wikipedia extracts collected without an API key (CC BY-SA) |
| `notes.txt` | 878 chars | Owner seed notes |

Honest note: generated rows are synthetic but every answer is computed or
verified by code, not guessed. The 10K set overlaps in style with the 50K
set; counts above are file rows, not unique questions.

## Learn your own data

- Put your files in `data/` — txt, md, csv, json, jsonl, docx, pdf —
  and retrain; Q&A rows (`{"question": ..., "answer": ...}`) teach
  answering directly.
- In the workspace space, upload/paste your own documents/notes: they are
  chunked into the vector DB immediately so chat can answer from them,
  and they join the neural training corpus on the next Train run.
- Teach mode: `python -m kai_model teach "question | answer"` saves to
  `data/taught.json` and the vector DB instantly; retraining bakes it
  into the weights.

## Run

```bash
cd kai-model
PYTHONPATH=src python3 -m kai_model collect   # internet data (Wikipedia, no key)
PYTHONPATH=src python3 -m kai_model train --epochs 6 --vocab 640 --d-model 64 --layers 2
PYTHONPATH=src python3 -m kai_model chat
PYTHONPATH=src python3 -m kai_model serve     # web UI http://localhost:8000
PYTHONPATH=src python3 -m kai_model teach "question | answer"
PYTHONPATH=src python3 -m kai_model scam-check "message"
PYTHONPATH=src python3 -m unittest discover -s tests
```

Windows: `$env:PYTHONPATH="src"; python -m kai_model chat`
Only dependency: NumPy. (`pip install numpy` if missing)

First completed training run: 805,253 chars / 346,571 tokens, vocab 640,
185,600 parameters, 2 layers, d_model 64, 6 epochs, train loss
3.867 → 2.148, validation loss 1.459, perplexity 4.3. Weights saved in
`checkpoints/` and versioned in `vectordb/weights/v1/`. A larger run over
all datasets (Math 100K + 50K + coding + reasoning + internet) follows
the same pipeline.

## What is inside (every component yours)

| Part | File | Idea in one line |
|---|---|---|
| BPE tokenizer | `tokenizer.py` | merge frequent pairs, words -> tokens |
| Autograd | `autograd.py` | chain rule backprop, mini PyTorch |
| Transformer | `model.py` | embeddings + attention + MLP blocks, batched forward |
| Dataset | `dataset.py` | txt/md/csv/json/jsonl/docx/pdf -> clean text |
| Internet collect | `collect.py` | Wikipedia topics, no API key |
| Training | `train.py` | batches, cross-entropy loss, Adam |
| Router | `router.py` | Tri-Brain routing + teach |
| Reasoning | `reasoning.py` | classify, choose algorithm, solve, verify |
| Coding | `coding.py` | think, algorithm, code, test, complexity |
| Maths / Verbal | `maths.py`, `verbal.py` | exact calculation and verbal reasoning |
| Scam-Shield | `scam.py` | risk score + Hinglish reasons + 1930 help |
| Vector DB | `vectordb.py` | embeddings, cosine search, weights registry |
| Chat/API/UI | `cli.py`, `serve.py` | terminal chat + web UI + JSON API |

## Vector database + weights

```bash
PYTHONPATH=src python3 -m kai_model vectordb build
PYTHONPATH=src python3 -m kai_model vectordb search "prompt injection"
PYTHONPATH=src python3 -m kai_model vectordb stats
PYTHONPATH=src python3 -m kai_model vectordb weights
```

Knowledge Q&A -> 1024-dim vectors, cosine search (RAG). Model weights are
versioned inside `vectordb/weights/v1/` (model.npz + tokenizer.json +
meta.json); each training run adds a new version.

## Kai-2B architecture (config ready, not trained)

`configs/kai-2b.json` defines the 2-billion-parameter target:
vocab 32,000, d_model 2560, 24 layers, 20 heads, context 4096
≈ **2.03B parameters**, ~4.1 GB weights in fp16.

**Honest status: architecture only — not trained.** Training it needs
roughly 33 GB of GPU memory (weights + gradients + Adam states) and on
the order of 40B training tokens, i.e. an A100/H100-class GPU setup.
The same code scales by config; the path is small model first, then
100M–500M on a free/cheap GPU, then 2B. Do not claim Kai-2B is trained
until weights actually exist.

## Honest limits

The trained model is tiny (185,600 parameters in the first run) compared
with GPT/Claude-class models (billions of parameters, trillions of
tokens, GPU clusters). Exact maths/verbal/reasoning/coding answers are
correct because engines compute them; free neural text generation can be
rough or wrong, and unseen hard problems beyond the covered patterns are
not guaranteed. Architecture is the same family — size, data and compute
are the difference. Scale path: `docs/LEARN.md`.

## Open source

MIT License. GitHub-ready: README, LICENSE, CONTRIBUTING, tests,
pyproject. Install: `pip install -e .` then `kai-model chat`, or run with
PYTHONPATH as above. Wikipedia-derived text is CC BY-SA; keep attribution
when redistributing that data.
