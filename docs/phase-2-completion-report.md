# MiniGPT Engineering Lab — Phase 2 Completion Report

## Scope completed

Phase 2 objective was to build and validate our own tokenizer pipeline from Phase 1 text data.

Completed:
- Trained ByteLevel BPE tokenizer from local TinyStories `train.txt` only
- Compared two vocab sizes: 4k and 8k
- Implemented encode/decode/save/load utilities
- Added tokenizer tests (special tokens, unicode, punctuation, unusual input, save/reload)
- Tokenized train/validation separately with boundary-preserving format
- Produced tokenization statistics and experiment reports

Out of scope (not implemented in Phase 2):
- GPT model architecture
- Model training/inference

---

## Inputs used

- Train corpus: `data/processed/tinystories_phase1/train.txt` (49,996 stories)
- Validation corpus: `data/processed/tinystories_phase1/validation.txt` (5,000 stories)

Tokenizer training used **train corpus only**.  
Validation corpus was used only for evaluation metrics.

---

## Tokenizer design

- Library: Hugging Face Tokenizers
- Model: BPE
- Pre-tokenizer: ByteLevel
- Decoder: ByteLevel
- Story template: `[BOS] $A [EOS]`
- Special tokens:
  - `[UNK]` unknown fallback
  - `[BOS]` beginning of story
  - `[EOS]` end of story
  - `[PAD]` future batching support

Special token IDs (both 4k and 8k):
- `[UNK]=0`, `[BOS]=1`, `[EOS]=2`, `[PAD]=3`

---

## 4k vs 8k experiment results (actual)

| Metric | BPE 4k | BPE 8k |
|---|---:|---:|
| Actual vocab size | 4000 | 8000 |
| Training time (sec) | 1.0075 | 1.0766 |
| Validation total tokens | 1,081,353 | 1,036,204 |
| Validation avg tokens/story | 216.2706 | 207.2408 |
| Validation char-to-token ratio | 4.0315 | 4.2072 |

Compression delta (8k vs 4k, validation):
- 45,149 fewer tokens
- 9.0298 fewer tokens/story
- +0.1757 char-to-token ratio

Baseline kept as: **bpe_4k** (per project rule).

---

## Tokenized dataset outputs (baseline bpe_4k)

Output directory:
- `data/tokenized/bpe_4k/`

Files:
- `train_tokens.npz`
- `validation_tokens.npz`
- `tokenized_dataset_report.json`

`npz` contents preserve story boundaries:
- `token_ids_flat`
- `story_start_indices`
- `story_lengths`

---

## Tokenized dataset stats (actual, bpe_4k)

Train:
- stories: 49,996
- total tokens: 11,038,119
- avg tokens/story: 220.7800
- min/max: 16 / 1115
- p95/p99: 444.0 / 632.05
- char-to-token ratio: 4.0215

Validation:
- stories: 5,000
- total tokens: 1,081,353
- avg tokens/story: 216.2706
- min/max: 64 / 1071
- p95/p99: 430.05 / 627.0
- char-to-token ratio: 4.0315

Integrity checks:
- train and validation stored separately
- story boundaries preserved
- Phase 1 source text files unchanged

---

## Validation status

- Full tests: `pytest -q`
- Result at completion: **10 passed**

---

## Key artifact paths

- Config: `configs/phase2_tokenizer_config.json`
- Training script: `scripts/train_tokenizer.py`
- Tokenized export script: `scripts/prepare_tokenized_dataset.py`
- Tokenizer utilities: `src/tokenizer/tokenizer_utils.py`
- Experiment JSON: `docs/experiments/phase-2-tokenizer-comparison.json`
- Tokenized dataset report JSON: `data/tokenized/bpe_4k/tokenized_dataset_report.json`
