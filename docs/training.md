# Training (Phase 4)

## What this phase adds

Phase 4 introduces end-to-end next-token training for the Phase 3 GPT model:

- Story-safe dataset windows from tokenized NPZ files
- Shifted input/target construction for next-token prediction
- PyTorch training + validation loops
- Perplexity and throughput metrics
- Checkpoint save/load + resume support

## Next-token objective (practical view)

For each token position, the model predicts the token that comes next.

Example:
- tokens: `[BOS, A, B, C, EOS]`
- input:  `[BOS, A, B, C]`
- target: `[A, B, C, EOS]`

This one-token shift is what teaches language modeling behavior.

## Dataset handling

Source files:
- `data/tokenized/bpe_4k/train_tokens.npz`
- `data/tokenized/bpe_4k/validation_tokens.npz`

NPZ fields:
- `token_ids_flat`
- `story_start_indices`
- `story_lengths`

Important behavior:
- Sequences are built **within each story only** (never cross boundaries).
- Long stories are chunked into multiple windows.
- Short windows are padded to context length.
- Padded target positions use `ignore_index=-100`, so they do not affect loss.

## Training config

Config file: `configs/phase4_training_config.json`

Key defaults:
- context length: 256
- batch size: 16
- optimizer: AdamW
- learning rate: 3e-4
- weight decay: 0.01
- gradient clip norm: 1.0
- epochs: 3
- validate every 200 steps

## Outputs

- Checkpoints: `checkpoints/phase4/`
  - `latest.pt`
  - `best.pt`
- Metrics:
  - `experiments/phase4/training_metrics.jsonl`
  - `experiments/phase4/training_summary.json`

## Run commands

Start training:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json
```

Resume from latest checkpoint:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json --resume-from-latest
```

Resume from explicit checkpoint:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json --resume-checkpoint checkpoints/phase4/latest.pt
```

Show compact summary:

```bash
python scripts/evaluate_training.py
```
