# Kai Model — unique idea

**Positioning:** India's student-first tiny AI: maths + verbal + coding +
reasoning + cybersecurity, Hinglish-friendly, runs offline on a normal
laptop, open source, owner-taught. GPT/Claude win on size; Kai Model
wins on the specific problems of an Indian student — exact calculation,
exam-style reasoning, scam safety, privacy/offline use, and learning the
owner's own notes. It is free, the data stays with the owner, and it
never pretends a guess is exact.

## Tri-Brain architecture (unique vs plain tiny GPT clones)

1. **Exact Brain** — maths, verbal, reasoning and coding engines.
   100% computed answers with steps and a verification check, not
   neural guessing.
2. **Memory Brain** — vector DB (1024-dim embeddings, cosine search)
   over the Q&A datasets and the owner's own documents (RAG).
3. **Neural Brain** — from-scratch BPE tokenizer + transformer trained
   with from-scratch backprop/Adam; language generation.

The router picks the brain. **Chat stays clean:** the chat screen shows
only the message and the answer — no brain labels, confidence scores or
technical stats. Those live in the Dataset / Train / Learn views and the
CLI, where they help the owner judge the model. No fake certainty.

## Reasoning brain — think, don't copy

The model is taught to solve, not to copy memorised answers:
classify the problem → choose the algorithm/formula → solve step by
step with the numbers from the question → check by substituting back →
answer. Covered: linear algebra, percentage, area, mean, fractions,
sequences, profit/loss, simple interest, speed/distance/time, and
algorithm choice. 5,000 reasoning traces (`data/reasoning.json`) train
the neural side in the same style.

Coding questions get the same treatment:
**Soch → Algorithm choice → Code → Test example → Complexity.**
Unseen patterns are reasoned about, e.g. *Median of Two Sorted Arrays*
(sorted + O(log(m+n)) requirement → binary partition; verified on both
examples and edge cases) and *Two Sum* (hash-map pattern). Honest limit:
this covers common patterns; arbitrary hard problems need a much larger
reasoning dataset and model.

## Scam-Shield

Paste any message → 0–100 risk score, Hinglish reasons (OTP, urgency,
suspicious links, QR tricks, fake job fees, fake KYC, gift cards,
deepfake/voice clone) and official help (1930, cybercrime.gov.in).
This is the Cyber Suraksha mission inside the model — a daily problem
for Indian students and families that general chatbots don't specialise
in, and it works offline/private.

## Data scale (current `data/`)

- **Math 100K** (`math_100k.jsonl`): 100,000 owner-provided questions —
  arithmetic 40,000; percentages/fractions/algebra/geometry/exponents/
  statistics 10,000 each; 83,126 unique.
- **50K generated** (`training_50000.json`): maths 47,935, verbal 2,000,
  general 60, Hinglish 5 — every answer code-computed/verified.
- Plus 10K generated set, 5,000 reasoning traces, 476 coding rows,
  seed maths/verbal/Q&A, taught Q&A, and 218,351 chars of Wikipedia
  text collected without an API key (CC BY-SA).

## Learn-from-owner loop

Own data is a first-class feature, not an afterthought:

- Upload/paste documents and notes (txt/md/csv/json/jsonl/docx/pdf) in
  the workspace space → chunked into the vector DB immediately, so chat
  answers from the owner's data, and included in the neural training
  corpus on the next Train run (weights saved as a new version).
- `teach "question | answer"` → dataset + vector DB instantly; retrain
  bakes it into weights.
- Personal model that grows with its owner: exam notes, cyber notes,
  project knowledge. GPT is everyone's; Kai Model is yours.

## Kai-2B target (honest)

`configs/kai-2b.json`: vocab 32,000, d_model 2560, 24 layers, 20 heads,
context 4096 ≈ 2.03B parameters, ~4.1 GB fp16 weights. **Architecture
ready, not trained** — training needs ~33 GB GPU memory and ~40B
tokens (A100/H100 class). The same from-scratch code scales by config:
tiny trained model now → 100M–500M on a free/cheap GPU → 2B when GPU
access exists. Never claim 2B is trained before weights exist.

## Roadmap unique features

- Exam mode: practice from own notes (e.g. TMA 201 / CCNA), score tracking
- Hinglish tokenizer merges (data-driven)
- Larger reasoning/coding pattern library with verified tests
- Model card + benchmark: maths/verbal/reasoning accuracy measured and
  published in the repo
- GPU training path (PyTorch version) toward Kai-2B
