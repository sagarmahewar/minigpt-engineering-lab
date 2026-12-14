# Project Results and Engineering Impact

This document summarizes the measured outcomes of MiniGPT Engineering Lab using the recorded phase artifacts.

## 1) Measured project results

### Dataset preparation (Phase 1)

Source: `data/processed/tinystories_phase1/dataset_metadata.json`

- Dataset: `roneneldan/TinyStories`
- Processed train stories: **49,996**
- Processed validation stories: **5,000**
- Train mean characters/story: **887.8715**
- Validation mean characters/story: **871.8944**

What this means:
- We trained on a large enough local subset to learn basic story-language patterns while keeping training practical on a personal machine.

### Tokenizer training (Phase 2)

Source: `docs/experiments/phase-2-tokenizer-comparison.json`

- Baseline tokenizer: **BPE 4k**
- Vocabulary size: **4,000**
- Validation token count (4k): **1,081,353**
- Special token IDs: `[UNK]=0`, `[BOS]=1`, `[EOS]=2`, `[PAD]=3`

What this means:
- The tokenizer is compact and stable, and the tokenized validation set supports reproducible evaluation.

### Model architecture (Phase 3)

Source: `docs/phase-3-completion-report.md`

- Total parameters: **1,338,112**
- Context length: **256**
- Layers: **4**
- Attention heads: **4**
- Embedding dimension: **128**

What this means:
- The model is intentionally small for educational iteration and local experimentation.

### Training outcomes (Phase 4)

Source: `experiments/phase4/training_summary.json`

- Epochs completed: **3**
- Global steps: **11,418**
- Total training tokens: **32,964,369**
- Training duration: **292.41 seconds**
- Training throughput: **112,734.43 tokens/sec**
- Initial train loss: **82.3963**
- Final train loss: **3.8405**
- Best validation loss: **3.5836**

What this means:
- Loss reduction confirms successful learning from random initialization under the chosen small-model regime.

### Evaluation outcomes (Phase 6)

Source: `docs/experiments/phase-6-evaluation-results.json`

- Validation loss: **3.5835615431467693**
- Validation perplexity (`exp(loss)`): **36.00153380153707**
- Validation tokens evaluated: **1,076,353**
- Generation throughput median (sampling benchmark): **304.3091 tokens/sec**
- Aggregate Distinct-1: **0.4607**
- Aggregate Distinct-2: **0.6969**
- Aggregate repeated token ratio: **0.5393**

What this means:
- Validation metrics align with the saved best checkpoint.
- Generation is fast for local demo use, but repetition remains visible (especially in greedy mode).

### Test suite status

Most recent full run in this project:
- `pytest -q` -> **38 passed**

What this means:
- Core dataset, tokenizer, model, training, inference, and evaluation components are covered by automated checks.

## 2) Engineering impact

### What was implemented from scratch

1. Dataset preparation and corpus export pipeline
2. Byte-level BPE tokenizer training and tokenized dataset build
3. Decoder-only GPT architecture (attention/FFN/blocks/model assembly)
4. Next-token training loop with validation and checkpointing
5. Inference and autoregressive decoding (greedy + sampling)
6. Evaluation and throughput benchmarking utilities

### Concepts demonstrated in working code

- Tokenization and special-token handling
- Causal masked self-attention
- Sequence shifting for next-token prediction
- Cross-entropy and perplexity interpretation
- Checkpoint save/load and resume behavior
- Decoding strategy trade-offs (determinism vs diversity)
- Basic quality proxy metrics and benchmark methodology

### Technical challenges solved

- Preserving story boundaries during dataset windowing
- Avoiding accidental EOS insertion at generation start
- Strict checkpoint loading without random fallback
- Correcting perplexity consistency to exact `exp(loss)`
- Making evaluation reproducible with fixed-seed sampling

## 3) Honest capability summary

The model reliably demonstrates the core LLM engineering workflow and can generate short TinyStories-style continuations locally. It is not a production chatbot and does not provide robust long-range reasoning or instruction-following behavior.
