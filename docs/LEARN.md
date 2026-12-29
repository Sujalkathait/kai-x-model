# Learn: how your model works, step by step

1. **Tokenizer (BPE)** — text -> tokens. Start characters, merge most
   frequent pair again and again. "prompt injection" becomes few tokens.
2. **Embedding** — each token id -> vector (64 numbers). Training moves
   vectors so similar meaning = similar direction.
3. **Position embedding** — adds word order information.
4. **Attention** — Query (what I look for), Key (what I contain),
   Value (what I give). Score Q.K, softmax, weighted sum of Values.
   Causal mask: token cannot see future tokens.
5. **MLP** — two linear layers + ReLU, per-token thinking.
6. **Residual + LayerNorm** — skip connections keep training stable.
7. **Head** — final vector -> score for every vocab token (logits).
8. **Loss** — cross-entropy: -log(probability of correct next token).
9. **Backpropagation** — chain rule backwards through every operation
   (our autograd.py), giving gradient for every weight.
10. **Adam optimizer** — updates weights opposite gradient, adaptive rate.
11. **Generation** — predict next token, sample with temperature, repeat.
12. **Perplexity** = exp(loss). Lower = less confused.

## Scale up (PyTorch path)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Same architecture in PyTorch: nn.Embedding, nn.MultiheadAttention,
nn.TransformerEncoderLayer, AdamW, CrossEntropyLoss. Bigger d_model
(512+), layers (6+), context (512+), data (100MB+), GPU training.
Then: instruction tuning (Q&A pairs), RLHF/DPO basics, quantization
(int8) for fast inference, FastAPI deployment with /chat endpoint.

## Deployment
Local: `python -m kai_model serve`. Checkpoints: checkpoints/kai-model.npz
+ tokenizer.json + history.json (loss per epoch). Version by copying folder.
