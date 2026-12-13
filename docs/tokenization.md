# Tokenization (Phase 2)

## What we built

We train a **ByteLevel BPE tokenizer** using Hugging Face Tokenizers, trained only on:

- `data/processed/tinystories_phase1/train.txt`

Validation text is not used for training and is only used for tokenizer evaluation metrics.

## Special tokens

- `[UNK]`: unknown fallback token (safety fallback; expected to be rare with byte-level setup)
- `[BOS]`: beginning-of-story marker
- `[EOS]`: end-of-story marker
- `[PAD]`: padding token for future batching

Current IDs (both 4k and 8k runs):

- `[UNK]=0`, `[BOS]=1`, `[EOS]=2`, `[PAD]=3`

## Why ByteLevel BPE here

- Good default for GPT-style text handling.
- Handles punctuation/whitespace/newlines robustly.
- Handles unseen Unicode text without needing a fixed word list.

## Train command

```bash
source .venv/bin/activate
python scripts/train_tokenizer.py --config configs/phase2_tokenizer_config.json
```

## Artifacts

- 4k tokenizer: `artifacts/tokenizers/bpe_4k/tokenizer.json`
- 8k tokenizer: `artifacts/tokenizers/bpe_8k/tokenizer.json`
- comparison report: `docs/experiments/phase-2-tokenizer-comparison.json`

## Tokenized dataset export (baseline tokenizer)

Command:

```bash
python scripts/prepare_tokenized_dataset.py --config configs/phase2_tokenizer_config.json
```

Output directory:

- `data/tokenized/bpe_4k/`
  - `train_tokens.npz`
  - `validation_tokens.npz`
  - `tokenized_dataset_report.json`

`.npz` structure preserves story boundaries explicitly:

- `token_ids_flat`: concatenated token IDs for the split
- `story_start_indices`: start index of each story in `token_ids_flat`
- `story_lengths`: token length per story

This keeps train/validation separate and prevents accidental cross-story merging.
