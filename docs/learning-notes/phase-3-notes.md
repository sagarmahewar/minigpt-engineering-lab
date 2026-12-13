# Phase 3 Notes — GPT Architecture from Scratch

## What was implemented

- Decoder-only GPT architecture in PyTorch
- Pre-LayerNorm transformer blocks
- Multi-head causal self-attention
- Feed-forward network with GELU (4x expansion)
- Weight tying between token embedding and LM head (configurable)

## Forward-pass demonstration result

Command:

```bash
python scripts/test_model_forward.py
```

Observed output:
- device: `mps`
- input shape: `[2, 32]`
- output shape: `[2, 32, 4000]`
- total params: `1,338,112`
- trainable params: `1,338,112`
- logits finite: `true`
- weights tied: `true`

## Practical design decisions

- Kept implementation explicit and readable over advanced optimization.
- Causal mask implemented as a precomputed lower-triangular buffer for clarity.
- Config validation rejects invalid setups (e.g., embedding dim not divisible by head count).
- No training loop, optimizer, or inference added (intentionally out of scope for Phase 3).
