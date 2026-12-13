# GPT Architecture (Phase 3)

## Overview

Phase 3 implements a small decoder-only GPT in pure PyTorch with random initialization.

Implemented modules:
- `TokenAndPositionEmbedding`
- `CausalSelfAttention` (multi-head, causal mask)
- `FeedForwardNetwork` (GELU, expansion x4)
- `TransformerBlock` (pre-LayerNorm + residuals)
- `GPTLanguageModel` (stacked blocks + LM head)

## Model configuration

From `configs/phase3_model_config.json`:

- vocab size: 4000
- max context length: 256
- embedding dim: 128
- attention heads: 4
- transformer layers: 4
- feed-forward expansion: 4
- dropout: 0.1
- activation: GELU
- weight tying: true

## Tensor flow

Input token IDs:
- shape: `[B, T]`

Embeddings:
- token embedding lookup: `[B, T, C]`
- positional embedding lookup: `[1, T, C]`
- summed embedding output: `[B, T, C]`

Attention internals (for one block):
- input: `[B, T, C]`
- Q/K/V projection: `[B, T, 3C]`
- split Q, K, V: each `[B, T, C]`
- reshape to heads: `[B, H, T, D]` where `C = H * D`
- attention scores: `[B, H, T, T]`
- apply causal mask (future positions blocked)
- weighted value sum: `[B, H, T, D]`
- merge heads back: `[B, T, C]`
- output projection: `[B, T, C]`

Model output:
- logits shape: `[B, T, vocab_size]`

## Causal masking behavior

Mask is lower-triangular (`T x T`), so token position `i` can only attend to positions `<= i`.
This prevents information leakage from future tokens.

## Weight tying

Weight tying means reusing token embedding weights for output vocabulary projection:
- embedding matrix shape: `[vocab_size, embedding_dim]`
- LM head uses the same parameter tensor (shared memory)

In this implementation, when `tie_weights=true`:
- `lm_head.weight` and `token_embedding.weight` point to the same storage.

## Architecture diagram

```mermaid
flowchart TD
    A[Input token IDs BxT] --> B[Token Embedding]
    A --> C[Position Embedding]
    B --> D[Add + Dropout]
    C --> D
    D --> E[Transformer Block x N]
    E --> F[Final LayerNorm]
    F --> G[LM Head to vocab]
    G --> H[Logits BxT x V]
```
