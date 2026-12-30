# Kai Model

**Sujal Kathait's own small AI model — built from scratch, trained on his own data.**

Kai Model is not an agent and not a chatbot wrapper around someone else's API.
It has its own BPE tokenizer, its own transformer, its own autograd/backprop
engine and its own training loop. No pretrained weights. No external AI API
is used to produce answers. It runs offline on a normal laptop, speaks
English and Hinglish, and is open source under the MIT License.

> **Positioning:** an Indian student-first tiny AI — maths, verbal, coding,
> reasoning and scam safety, in Hinglish, offline, free, and able to learn
> its owner's own notes.

## Why it exists

Large models are powerful, but they need internet, cost money, send your data
to a server, and guess at arithmetic. Kai Model takes the opposite route for
a student's daily problems:

- **Calculation is computed, not guessed** — exact engines solve maths,
  verbal, reasoning and coding questions step by step and verify the answer.
- **Your notes are the knowledge base** — upload DSA, DBMS, CN, SQL or any
  subject notes and chat answers from them, with the source file named.
- **Short answers by default** — a system prompt in main memory keeps replies
  to what was asked: definition + 2–3 points. Ask `detail me batao` for more.
- **Scam safety built in** — paste a suspicious message, get a risk score
  with Hinglish reasons and the official help number **1930**.

## Tri-Brain architecture

A plain tiny language model only guesses the next token. Kai Model routes
each question to the brain that can actually answer it:

| Brain | What it does | Code |
|---|---|---|
| **Exact Brain** | Maths, verbal, reasoning and coding engines. Parses the numbers, chooses the algorithm, solves step by step, verifies by plugging the answer back. | `maths.py`, `verbal.py`, `reasoning.py`, `coding.py` |
| **Memory Brain** | Vector database (TF-IDF hashed embeddings, 1024 dimensions, cosine search) over Q&A data and the owner's own documents (RAG). | `vectordb.py`, `dataset.py` |
| **Neural Brain** | From-scratch BPE tokenizer + GPT-style transformer (embeddings, multi-head causal attention, MLP, LayerNorm, residuals), trained with a from-scratch autograd engine and Adam. | `tokenizer.py`, `model.py`, `autograd.py`, `train.py` |

The router (`router.py`) picks the brain. The **chat UI stays clean** — only
the user's message and the model's answer, no brain labels, confidence
scores, loss or parameter counts on the chat screen. Technical details live
in the Dataset / Train / Learn views.

### Reasoning: think, don't copy

```
Solve for x: 7x - 4 = 45
Soch: algebra equation hai, x akela karna hai
Algorithm: inverse operations
Step 1: 7x = 45 - (-4) = 49
Step 2: x = 49 / 7 = 7
Check: 7 x 7 + (-4) = 45 ✓
Answer: x = 7
```

Covered: linear and quadratic algebra, percentage, profit/loss, simple and
compound interest, area/perimeter, mean, fractions, ratio, sequences,
speed/distance/time, average speed, Pythagoras, HCF/LCM, time-and-work, and
sort/search algorithm choice.

### Coding: pattern first, then code

**Soch → Pattern/Algorithm → Code → Test → Complexity.** Common programs
(prime, Fibonacci, factorial, palindrome, sorts, binary search, …) plus
unseen-problem patterns: Median of Two Sorted Arrays (binary partition,
O(log(min(m, n)))), Two Sum (hash map), valid parentheses (stack), longest
substring (sliding window), merge intervals, reverse linked list, BFS/DFS
choice, and DP basics. Honest limit: these are known patterns, not general
Hard-problem solving.

### Scam-Shield

Paste a suspicious message and get a 0–100 risk score with Hinglish reasons
(OTP requests, urgency pressure, suspicious links, QR payment tricks, fake
job fees, fake KYC, gift cards, voice-clone/deepfake) plus official help:
**1930** and **cybercrime.gov.in**.

```bash
PYTHONPATH=src python3 -m kai_model scam-check "Urgent! Share OTP and click this link"
```

## Quick start

Only dependency for the core model: **NumPy**. Python 3.10+.

```bash
git clone https://github.com/Sujalkathait/kai-x-model.git
cd kai-x-model
pip install numpy
```

### CLI chat

```bash
PYTHONPATH=src python3 -m kai_model chat
```

Or install it as a command:

```bash
pip install -e .
kai-model chat
```

Windows PowerShell: `$env:PYTHONPATH="src"; python -m kai_model chat`

### Web UI

```bash
PYTHONPATH=src python3 -m kai_model serve          # http://localhost:8000
PYTHONPATH=src python3 -m kai_model serve --port 9000
```

### All commands

```bash
PYTHONPATH=src python3 -m kai_model collect        # Wikipedia data, no API key
PYTHONPATH=src python3 -m kai_model train --epochs 6 --vocab 640 --d-model 64 --layers 2
PYTHONPATH=src python3 -m kai_model generate "prompt text"
PYTHONPATH=src python3 -m kai_model chat
PYTHONPATH=src python3 -m kai_model serve          # web UI + JSON API
PYTHONPATH=src python3 -m kai_model teach "question | answer"
PYTHONPATH=src python3 -m kai_model scam-check "message"
PYTHONPATH=src python3 -m kai_model eval           # accuracy benchmark
PYTHONPATH=src python3 -m kai_model vectordb build # build vector DB
PYTHONPATH=src python3 -m kai_model vectordb search "prompt injection"
PYTHONPATH=src python3 -m kai_model vectordb stats
PYTHONPATH=src python3 -m kai_model vectordb weights
PYTHONPATH=src python3 -m kai_model doctor        # installed vs setup-required
PYTHONPATH=src python3 -m kai_model generate "Q: What is AI? A:" --temperature 0  # greedy
PYTHONPATH=src python3 -m kai_model ocr --status  # scanned-PDF OCR tools check
PYTHONPATH=src python3 -m kai_model media photo.png   # metadata + OCR (not vision)
PYTHONPATH=src python3 -m kai_model export-gguf kai-model.gguf
PYTHONPATH=src python3 -m kai_model export-hf hf-bundle
PYTHONPATH=src python3 -m kai_model kai-2b-check  # exact 2B readiness (NOT trained)
PYTHONPATH=src python3 -m kai_model db-check      # validate PostgreSQL schema
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Train on Google Colab (free GPU)

`Kai_Model_Colab.ipynb` is ready to upload:

1. Open [colab.research.google.com](https://colab.research.google.com) and sign in.
2. **File → Upload notebook** → select `Kai_Model_Colab.ipynb`.
3. **Runtime → Change runtime type → T4 GPU**.
4. Run the cells: GPU check → clone this repo → train a bigger model
   (d_model 256, 6 layers, 5 epochs) → test chat → download weights.

Or clone directly in any Colab cell:

```python
!git clone https://github.com/Sujalkathait/kai-x-model.git
%cd kai-x-model
!pip install -q numpy
!PYTHONPATH=src python3 -u -m kai_model train --epochs 5 --vocab 2048 --d-model 256 --layers 6
```

Note: free Colab sessions end after a few hours — download
`checkpoints/kai-model.npz` before the session closes.

## Learn your own data

- Put files in `data/` — txt, md, csv, json, jsonl, docx, pptx, pdf — and
  retrain. Q&A rows (`{"question": ..., "answer": ...}`) teach answering
  directly. Scanned/image PDFs fall back to OCR (`ocr` command / `ocr.py`) when
  tesseract/ocrmypdf is installed; without it they report setup-required
  instead of fake text. Check with `python -m kai_model ocr --status`.
- Teach mode is instant: `teach "question | answer"` saves to
  `data/taught.json` and the vector DB immediately; the next training run
  bakes it into the weights.
- The system prompt lives in `SYSTEM_PROMPT.md` (main memory): answer only
  what is asked, short points, Hinglish for Hinglish, never dump full text.

## Datasets

| Dataset | Rows | Notes |
|---|---:|---|
| `data/math_100k.jsonl` | 100,000 | Owner-provided. Arithmetic 40,000; percentages, fractions, algebra, geometry, exponents, statistics 10,000 each; 83,126 unique questions. |
| `data/training_50000.json` | 50,000 | Generated, answers code-computed/verified: maths 47,935, verbal 2,000, general 60, Hinglish 5. |
| `data/training_10000.json` | 10,000 | Earlier generated set (same style; overlaps the 50K set). |
| `data/finetune_instruction.json` | 5,593 | Instruction fine-tuning rows: question → short verified answer. |
| `data/reasoning.json` | 5,000 | Reasoning traces (Soch → Algorithm → Steps → Check → Answer). |
| `data/coding.json` | 476 | Coding Q&A variants + verified code-output questions. |
| `data/opensource_tools.json` | 100 | 50 verified GitHub open-source tools (real descriptions, stars, URLs). |
| `data/maths.json` / `data/verbal.json` | 229 / 51 | Seed maths and verbal examples. |
| `data/qa.json` / `data/taught.json` | 16 / 1 | Seed Q&A and owner-taught Q&A. |
| `data/hinglish.json` | 1,054 | Unique Hinglish Q&A: hand-written concepts (DSA/DBMS/CN/OS/SQL/Python/AI/cyber) + code-computed maths/verbal/coding/scam variants. Regenerate: `python -m kai_model hinglish-data`. |
| `data/internet.txt` | 218,351 chars | Wikipedia extracts collected without an API key (CC BY-SA). |
| Owner notes (`data/*.txt`) | 47 files, ~4.0M chars | Extracted from 45 of 48 uploaded PDF/DOCX/PPTX resources (DSA, DBMS, CN, SQL, Java, CCNA, MIT C++ lectures, cybersecurity…); 3 scanned PDFs need OCR. See `data/MANIFEST.md`. Personal study material — check licences before redistributing. |

Honest note: generated rows are synthetic, but every answer is computed or
verified by code, not guessed. Row counts are file rows, not unique questions.

## Training status

Largest completed run: **12,253,218 chars → 6,154,721 tokens** (all notes +
Math 100K + 50K + reasoning + coding + open-source tools + internet),
vocab 768, **201,984 parameters**, 2 layers, d_model 64, 1 epoch,
train loss 2.427, validation loss 1.536, perplexity 4.6.
Weights: `checkpoints/kai-model.npz`, versioned copy in
`vectordb/weights/v1/`.

## Evaluation

```bash
PYTHONPATH=src python3 -m kai_model eval --n 100 --seed 42
```

```
maths       100/100   100.0%
verbal      100/100   100.0%
coding      100/100   100.0%
reasoning   100/100   100.0%
scam        100/100   100.0%
overall     500/500   100.0%
```

Caveat, printed by the tool itself: these are the exact/rule engines on the
question types they claim to cover, with generated known-answer questions.
Neural free-text generation is **not** measured by this benchmark and can be
rough or wrong.

Test suite: **68 tests**, all passing (torch/FastAPI tests skip cleanly
when those optional deps are absent; with them installed, 68/68 run).

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## The 10 layers

| # | Layer | What was built | Status |
|---|---|---|---|
| 1 | Data Engine | Own dataset pipeline: TXT/MD/CSV/JSON/JSONL/DOCX/PPTX/PDF ingest, manifest with per-file counts | Done |
| 2 | Tokenizer | Own BPE vocabulary (`tokenizer.py`) | Done |
| 3 | Embedding Engine | Token + position embeddings; TF-IDF vector DB for retrieval | Done |
| 4 | Transformer | GPT-style architecture, NumPy from scratch + PyTorch version (`torch_model.py`) | Done |
| 5 | Attention Engine | Multi-head causal self-attention | Done |
| 6 | Training Engine | Adam, batched training, Colab GPU notebook | Done |
| 7 | Reasoning & Generation | Reasoning/coding/maths/verbal/scam engines + neural generation | Done |
| 8 | Evaluation Engine | Seeded benchmark, known answers (`eval.py`) | Done |
| 9 | Security Engine | Scam-Shield, injection/secret awareness, system prompt, no secrets in chat | Done |
| 10 | Deployment Engine | CLI, stdlib web UI, FastAPI (`api.py`), PostgreSQL schema (`docs/schema.sql`), Ollama `Modelfile`, HF `MODEL_CARD.md` | Ready to publish |

Stack: Python · NumPy (core) · PyTorch (optional, CUDA) · FastAPI (optional) ·
PostgreSQL (schema) · GPU/CUDA via Colab. Details: `docs/ROADMAP_10_LAYERS.md`.

## Intelligence: 30 layers × 10 = 300 capabilities

`src/kai_model/intelligence.py` implements prompt understanding, language
detection (English / Hindi / Hinglish), intent detection, keyword extraction,
ambiguity checks, an unsupported-claim answer guard, and task planning.
Full list with per-layer evidence: `docs/INTELLIGENCE_300.md`.

**Honest scorecard: 2 built, 27 partial, 1 roadmap** out of 30 layers.

- **Built:** Knowledge retrieval, Mathematical intelligence.
- **Partial:** the other 27 — some capabilities in each layer work; none is
  claimed complete.
- **Roadmap:** Multimodal intelligence — first slice built (`media`
  command: image/audio/video metadata + OCR + optional whisper
  transcription), but that is metadata, not vision/speech understanding.

## Project structure

```
kai-model/
├── README.md                  this file
├── LICENSE                    MIT
├── CONTRIBUTING.md
├── MODEL_CARD.md              Hugging Face model card (ready to publish)
├── Modelfile                  Ollama template (GGUF export exists; custom arch, not runnable yet)
├── SYSTEM_PROMPT.md           main-memory system prompt
├── Kai_Model_Colab.ipynb      free-GPU training notebook
├── pyproject.toml             package + `kai-model` console command
├── configs/
│   └── kai-2b.json            2B architecture config (not trained)
├── docs/
│   ├── LEARN.md               how each component works, scale path
│   ├── UNIQUE.md              positioning vs large models
│   ├── ROADMAP_10_LAYERS.md
│   ├── INTELLIGENCE_300.md    300-capability scorecard
│   ├── OPEN_SOURCE_RELEASE.md Ollama / Hugging Face release steps
│   └── schema.sql             PostgreSQL schema
├── data/                      datasets + owner notes (see table above)
├── checkpoints/               trained weights (kai-model.npz, tokenizer.json)
├── vectordb/                  vector index + versioned weights registry
├── src/kai_model/
│   ├── tokenizer.py           BPE tokenizer from scratch
│   ├── autograd.py            reverse-mode autograd (mini PyTorch)
│   ├── model.py               transformer (NumPy)
│   ├── torch_model.py         transformer (PyTorch, CUDA when available)
│   ├── dataset.py             file ingest: txt/md/csv/json/jsonl/docx/pptx/pdf
│   ├── collect.py             Wikipedia collection, no API key
│   ├── train.py               batched training, Adam, perplexity
│   ├── router.py              Tri-Brain routing + teach mode
│   ├── intelligence.py        language/intent/ambiguity/verify/plan
│   ├── reasoning.py           think → algorithm → steps → check
│   ├── coding.py              pattern → code → test → complexity
│   ├── maths.py  verbal.py    exact maths and verbal engines
│   ├── scam.py                Scam-Shield risk scoring
│   ├── vectordb.py            embeddings, cosine search, weights registry
│   ├── eval.py                seeded accuracy benchmark
│   ├── generate_data.py       verified synthetic data generation
│   ├── cli.py                 command-line interface
│   ├── serve.py               stdlib web UI + JSON API
│   └── api.py                 FastAPI service (optional dependency)
└── tests/                     26 unit tests
```

## Deployment options

- **CLI:** `kai-model chat` (after `pip install -e .`).
- **Web (no extra deps):** `python -m kai_model serve` → http://localhost:8000
- **FastAPI:** `pip install 'kai-model[api]'`, then
  `PYTHONPATH=src uvicorn kai_model.api:app --host 127.0.0.1 --port 8000`
  (`GET /health`, `POST /chat`). Live-verified with the real checkpoint.
- **PostgreSQL:** `python -m kai_model db-check` validates the schema;
  `DATABASE_URL=... python -m kai_model db-apply` or
  `psql "$DATABASE_URL" -f docs/schema.sql` applies it. Schema was
  live-executed on PostgreSQL 16.2 (idempotent, 6 tables).
- **GGUF / Ollama:** `export-gguf` writes a valid GGUF v3 file (verified
  with the official gguf reader), but architecture `"kai"` is custom, so
  llama.cpp/Ollama cannot run it until upstream support exists. The
  `Modelfile` is a template — do not claim `ollama run` works. See
  `docs/OPEN_SOURCE_RELEASE.md`.
- **Hugging Face:** `export-hf hf-bundle` builds the full bundle (model
  card, config, tokenizer, safetensors); `publish-hf --dry-run` verified.
  Actual publish is setup-required: owner's HF account + `HF_TOKEN` env.
  Not published yet.

## Kai-2B architecture (config ready, not trained)

`configs/kai-2b.json` defines the 2-billion-parameter target: vocab 32,000,
d_model 2560, 24 layers, 20 heads, context 4096 = **exactly 2,062,320,640
parameters** (untied head; 1,980,400,640 tied), 4.12 GB weights in fp16.
Run `python -m kai_model kai-2b-check` for the full exact report.

**Honest status: architecture only — NOT TRAINED.** Training it needs at
least ~33.0 GB of GPU memory (weights + gradients + Adam states, before
activations) and ~41.2B Chinchilla-optimal tokens, i.e. an A100/H100-class
setup. Current largest run used 6.15M tokens — 0.015% of that. The path is: small model
first → 100M–500M on a free/cheap GPU (Colab) → 2B. Do not claim Kai-2B is
trained until weights actually exist.

## Honest limits

- The trained model is tiny (201,984 parameters) next to GPT/Claude-class
  models (billions of parameters, trillions of tokens, GPU clusters).
  Architecture is the same family; size, data and compute are the difference.
- Exact maths/verbal/reasoning/coding answers are correct because engines
  compute them. Free neural text generation can be rough or wrong.
- Unseen hard problems beyond the covered patterns are not guaranteed.
- No image/audio/video *understanding* yet: `media` gives metadata + OCR
  text (+ whisper transcription if installed), not vision or hearing.
- 3 of the owner's 48 resource files are scanned PDFs; OCR pipeline is
  built but needs tesseract installed on the machine to extract them.
- PyTorch is CPU-verified end-to-end (train/generate/checkpoint,
  torch 2.16.0+cpu); GPU training itself still needs Colab/a real GPU.
  FastAPI is live-verified; PostgreSQL schema live-executed on PG 16.2.

## Open-issue status (honest)

| # | Issue | Status |
|---|---|---|
| 1 | Neural free-text weak | **Partial.** Decoding fixed: greedy (temp 0), top-k, top-p, repetition penalty, validated params, CLI flags. Text quality still needs bigger training (Colab) — not claimed done. |
| 2 | Scanned PDF OCR | **Built, setup-required to run.** `ocr.py` + `ocr` command + dataset fallback; needs tesseract/ocrmypdf installed (not on the dev machine, so the 3 scanned PDFs are not extracted yet). |
| 3 | Multimodal | **First slice.** `media` command: image dims/stats + OCR, WAV metadata/RMS, ffprobe audio/video, whisper transcription hook. Not vision/speech understanding. |
| 4 | GGUF export | **Export done, Ollama blocked.** Valid GGUF v3, official-reader verified; custom `kai` arch not runnable by llama.cpp/Ollama yet. |
| 5 | HF publish | **Bundle done, publish setup-required.** Dry-run verified; needs owner's `HF_TOKEN`. |
| 6 | PyTorch GPU untested | **CPU-verified** (torch 2.16.0+cpu, loss down, checkpoint round-trip; `torch-smoke` command). GPU run still Colab step. |
| 7 | FastAPI untested | **Fixed / live-verified.** uvicorn + curl `/health` + `/chat` on real checkpoint; TestClient tests added. |
| 8 | PostgreSQL unexecuted | **Fixed / live-executed** on PostgreSQL 16.2 (found+removed unneeded `pgcrypto`); applying to your DB needs `DATABASE_URL`. |
| 9 | Kai-2B not trained | **Still NOT TRAINED.** Exact params/memory/token readiness via `kai-2b-check`; needs A100/H100 + ~41B tokens. |
| 10 | More Hinglish data | **Fixed.** `data/hinglish.json`: 1,054 unique rows, reproducible generator, picked up by dataset collect. |

Optional extras: `pip install 'kai-model[api|torch|ocr|hf|db|all]'`.
Core stays NumPy-only. `python -m kai_model doctor` shows what is
installed vs setup-required on your machine.

## Contributing

See `CONTRIBUTING.md`. Short version: fork, branch `feat/your-change`, run
the tests, keep it from-scratch (no pretrained weights), and open a PR that
says what changed and shows the test result.

## License

MIT License — Copyright (c) 2026 Sujal Kathait. See `LICENSE`.

Wikipedia-derived text in `data/internet.txt` is CC BY-SA; keep attribution
when redistributing that data. Owner study notes in `data/*.txt` are personal
material; check the original licences before redistributing them.
