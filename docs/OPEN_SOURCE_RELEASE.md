# Kai Model Open Source Release

Weights + config + tokenizer public, anyone can run — that is the goal.
Below is exactly what works today and what is still blocked. No step is
claimed done unless it was run and verified.

## What works now (verified)

```bash
# 1. GGUF v3 export from the NumPy checkpoint (own writer, F32 tensors)
PYTHONPATH=src python3 -m kai_model export-gguf kai-model.gguf
PYTHONPATH=src python3 -m kai_model verify-gguf kai-model.gguf

# 2. Hugging Face bundle (model card, config.json, tokenizer.json,
#    model.safetensors written from scratch, SYSTEM_PROMPT.md, npz)
PYTHONPATH=src python3 -m kai_model export-hf hf-bundle
PYTHONPATH=src python3 -m kai_model publish-hf hf-bundle \
    --repo Sujalkathait/kai-model --dry-run
```

## Blocked / setup-required

| Step | Status | What unblocks it |
|---|---|---|
| `ollama create kai-model -f Modelfile` + `ollama run kai-model` | **Will be rejected today.** The GGUF file is valid GGUF v3, but architecture `"kai"` is custom; llama.cpp/Ollama only run architectures they implement. | Upstream llama.cpp support for the `kai` architecture, or re-expressing weights in a supported architecture. Until then the Modelfile is a template, not a runnable release. |
| Hugging Face publish | **Setup-required.** Bundle + dry-run verified locally; nothing is uploaded. | Owner's HF account + token: `HF_TOKEN=... python -m kai_model publish-hf hf-bundle --repo <user>/kai-model` (install `pip install 'kai-model[hf]'`). Token via environment only, never in chat/code. |
| Bigger trained weights | Not done. Current checkpoint: 201,984 params, val loss 1.536. | Colab GPU training run (see README), then re-export GGUF/HF from the new checkpoint. |
| Kai-2B | **NOT TRAINED.** Exact size: 2,062,320,640 params (untied head), 4.12 GB fp16, ~33.0 GB Adam training memory floor, ~41.2B Chinchilla tokens. Check: `python -m kai_model kai-2b-check`. | A100/H100-class GPU + ~41B tokens. Current data is 6.15M tokens (0.015% of that). |

## Release checklist

1. Train (Colab) → `checkpoints/kai-model.npz` + `tokenizer.json`.
2. `export-gguf` + `verify-gguf`; `export-hf` + publish dry-run.
3. Model card (`MODEL_CARD.md`): data, params, eval scores, honest
   limits, MIT license. Keep the "neural free text can be wrong" note.
4. GitHub: code + data manifest. Personal study notes in `data/*.txt` —
   check original licences before redistributing; Wikipedia text is
   CC BY-SA (keep attribution).
5. Only claim Ollama support after `ollama run` actually answers on a
   clean machine.
