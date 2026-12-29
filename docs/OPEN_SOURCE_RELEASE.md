# Kai Model Open Source Release (Ollama / DeepSeek style)

DeepSeek/Ollama way = weights + config + tokenizer public, anyone can run.

Steps:
1. Train model -> weights (checkpoints/kai-model.npz) DONE small model
2. Convert weights to GGUF format (llama.cpp convert script) - needs PyTorch/HF format first
3. Write Modelfile (system prompt + parameters) DONE in repo root
4. ollama create kai-model -f Modelfile
5. ollama run kai-model
6. Publish: GitHub repo (code, MIT) + Hugging Face (weights, model card)
7. Model card: data, params, eval scores, honest limits, license

Honest: current tiny NumPy model GGUF conversion needs HF-format export step (roadmap).
Architecture + training code already open-source ready (MIT).
