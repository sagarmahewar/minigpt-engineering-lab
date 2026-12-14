# MiniGPT Architecture Walkthrough

This document explains how the implementation works end-to-end without requiring a deep read of every source file.

## 1) Dataset preparation (Phase 1)

Files:
- `scripts/prepare_dataset.py`
- `src/data/dataset_prep.py`

What happens:
1. Load TinyStories from Hugging Face Datasets.
2. Select configured train/validation limits.
3. Normalize whitespace (configurable).
4. Save one story per line as plain text files.

Why this matters:
- A clean one-story-per-line corpus keeps downstream tokenization and training deterministic and easy to debug.

## 2) Tokenization (Phase 2)

Files:
- `scripts/train_tokenizer.py`
- `src/tokenizer/tokenizer_utils.py`
- `scripts/prepare_tokenized_dataset.py`

What happens:
1. Train Byte-level BPE tokenizer on train text only.
2. Persist tokenizer JSON and special token IDs.
3. Convert train/validation stories into token IDs.
4. Save tokenized data to NPZ with story boundaries.

Special tokens:
- `[UNK]=0`, `[BOS]=1`, `[EOS]=2`, `[PAD]=3`

Why this matters:
- Byte-level BPE handles punctuation and whitespace robustly.
- Story boundary metadata prevents training windows from crossing story ends.

## 3) Decoder-only GPT model (Phase 3)

Files:
- `src/model/gpt_model.py`
- `src/model/attention.py`
- `src/model/transformer_block.py`
- `src/model/embeddings.py`
- `src/model/feed_forward.py`
- `src/model/model_config.py`

Core components:
1. Token embeddings + positional embeddings
2. Stacked Transformer blocks
3. Causal self-attention mask
4. Feed-forward network (GELU)
5. Final layer norm + LM head
6. Optional weight tying between embedding table and output head

## 4) Causal self-attention concept

At position `t`, the model can only attend to tokens `<= t`.

This is enforced by a lower-triangular mask, which blocks future token positions in the attention score matrix.

## 5) Loss calculation and optimization (Phase 4)

Files:
- `src/training/trainer.py`
- `src/data/language_model_dataset.py`

Training objective:
- next-token prediction using cross-entropy loss

Window construction:
- `input_ids = tokens[:-1]`
- `target_ids = tokens[1:]`

Important tensor shapes:
- model input: `[batch_size, sequence_length]`
- logits output: `[batch_size, sequence_length, vocab_size]`
- flattened logits for loss: `[batch_size * sequence_length, vocab_size]`
- flattened targets: `[batch_size * sequence_length]`

Backpropagation flow:
1. Forward pass -> logits
2. Cross-entropy loss
3. `loss.backward()`
4. gradient clipping
5. `optimizer.step()`
6. periodic validation + checkpoint save

## 6) Autoregressive generation (Phase 5)

Files:
- `src/inference/model_loader.py`
- `src/inference/generator.py`
- `scripts/generate_text.py`

Generation loop:
1. Encode prompt to token IDs (manual BOS, no pre-attached EOS)
2. Run model on current token context
3. Read final-position logits only (`logits[:, -1, :]`)
4. Choose next token (greedy or sampling)
5. Append token and repeat
6. Stop on EOS or max token limit

Context handling:
- Model context length is 256
- If sequence grows beyond this, keep only the latest 256 tokens for the next forward pass

## 7) Decoding strategies

### Greedy decoding
- picks highest-probability token each step
- deterministic for same model/prompt conditions
- often more repetitive

### Sampling (temperature + top-k)
- temperature scales logits before softmax
- top-k restricts candidates to the `k` most probable tokens
- usually increases variety compared to greedy

## 8) Evaluation metrics (Phase 6)

Files:
- `scripts/evaluate_model.py`
- `src/evaluation/quality_metrics.py`

Validation:
- cross-entropy loss
- perplexity (`exp(loss)`)

Generation quality proxies:
- Distinct-1 / Distinct-2
- unique token ratio
- repeated token and bigram ratios
- max consecutive token run

Throughput:
- warm-up + repeated timed runs
- tokens/sec median reported

## 9) End-to-end flow diagram

```mermaid
flowchart TD
    A[TinyStories dataset] --> B[Phase 1: processed train/validation text]
    B --> C[Phase 2: BPE tokenizer training]
    C --> D[Phase 2: tokenized NPZ datasets]
    D --> E[Phase 3: GPT model implementation]
    E --> F[Phase 4: next-token training]
    F --> G[checkpoints/phase4/best.pt]
    G --> H[Phase 5: generation CLI]
    G --> I[Phase 6: evaluation + benchmarks]
```

## 10) Key takeaway

This project demonstrates a full small-language-model lifecycle from raw corpus to reproducible evaluation, using clear, local, from-scratch components.

