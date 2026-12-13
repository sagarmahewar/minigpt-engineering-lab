# MiniGPT Engineering Lab — Phase 4 Completion Report

## 1) Files created or modified

Created:
- `configs/phase4_training_config.json`
- `src/data/language_model_dataset.py`
- `src/training/__init__.py`
- `src/training/metrics.py`
- `src/training/checkpoint.py`
- `src/training/trainer.py`
- `scripts/train_model.py`
- `scripts/evaluate_training.py`
- `tests/test_language_model_dataset.py`
- `tests/test_training.py`
- `tests/test_checkpoint.py`
- `docs/training.md`
- `docs/learning-notes/phase-4-notes.md`
- `docs/experiments/phase-4-training-results.md`

Modified:
- `README.md`

## 2) Dataset and sequence construction approach

- Input NPZ files:
  - `data/tokenized/bpe_4k/train_tokens.npz`
  - `data/tokenized/bpe_4k/validation_tokens.npz`
- Built windows per story only, using `story_start_indices` + `story_lengths`.
- No window crosses story boundaries.
- One-token shift:
  - `input_ids = tokens[:-1]`
  - `target_ids = tokens[1:]`
- Padding:
  - `input_ids` padded with `[PAD]` token id (3)
  - `target_ids` padded with `ignore_index=-100` so padded positions do not affect loss.

## 3) Training configuration

From `configs/phase4_training_config.json`:
- context length: 256
- batch size: 16
- optimizer: AdamW
- learning rate: 3e-4
- weight decay: 0.01
- gradient clipping: 1.0
- epochs: 3
- random seed: 42
- validate every 200 steps

## 4) Device used

- `mps`

## 5) Number of training steps and epochs

- epochs completed: 3
- global steps: 11,418

## 6) Initial and final training loss

- initial train loss: 82.3963
- final train loss: 3.8405

## 7) Initial and final validation loss

- initial validation loss: 9.8002
- final validation loss: 3.5877
- best validation loss: 3.5836

## 8) Training and validation perplexity

- initial train perplexity: 485,165,195.4098
- final train perplexity: 46.5507
- initial validation perplexity: 18,038.0013
- final validation perplexity: 36.1498

## 9) Training duration and throughput

- total training duration: 292.41 seconds
- total training tokens: 32,964,369
- training throughput: 112,734.43 tokens/second
- peak memory (if available): 83.8557 MB

## 10) Checkpoint paths

- latest checkpoint: `checkpoints/phase4/latest.pt`
- best checkpoint: `checkpoints/phase4/best.pt`
- smoke-test checkpoint: `checkpoints/phase4/smoke_test.pt`

## 11) Test results

- full test suite: `25 passed`

## 12) Known limitations

- No text generation/inference yet (planned for later phase).
- No LR scheduler (kept intentionally simple for learning).
- Resume from a checkpoint that already met epoch target returns `already_complete` (no additional training steps).

## 13) Commands to reproduce training

```bash
cd /Users/sagarmahewar/Repos/minigpt-engineering-lab
source .venv/bin/activate
python scripts/train_model.py --config configs/phase4_training_config.json
```

## 14) Commands to resume from checkpoint

Resume from latest:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json --resume-from-latest
```

Resume from explicit path:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json --resume-checkpoint checkpoints/phase4/latest.pt
```

## 15) Commenting/docstring confirmation

All new Phase 4 code files were written with explanatory docstrings and practical inline comments covering:
- next-token shifting,
- tensor shapes,
- boundary-safe windowing,
- loss/perplexity computation,
- validation separation,
- checkpoint contents and resume behavior.
