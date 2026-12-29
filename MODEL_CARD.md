---
license: mit
language:
- en
- hi
tags:
- education
- maths
- reasoning
- coding
- cybersecurity
- hinglish
---

# Kai Model

Sujal Kathait's own small AI model, built from scratch (own BPE tokenizer,
own transformer, own autograd/backprop, NumPy only, no pretrained weights).

Tri-Brain: Exact Brain (maths/verbal/coding/reasoning with steps),
Memory Brain (vector DB over user's notes), Neural Brain (transformer).

Training data: Math 100K, 50K verified maths/verbal, 5K reasoning traces,
coding patterns, open-source tools, author's DSA/DBMS/CN/SQL/Java/CCNA notes.
Eval: maths/verbal/coding/reasoning/scam 500/500 on claimed question types.
Honest limit: tiny model (201,984 params), neural free text can be wrong.
Exact answers come from reasoning engines, not neural guessing.

Run:
```bash
pip install numpy
PYTHONPATH=src python3 -m kai_model chat
```
