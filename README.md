# MiniGPT Engineering Lab

Phase-by-phase implementation of a small decoder-only GPT-style language model trained from scratch for learning and experimentation.

## Phase 1 scope

Phase 1 sets up:

- project structure
- local environment checks
- TinyStories dataset preparation
- train/validation text corpus export
- basic tests for dataset pipeline helpers

Phase 1 explicitly excludes tokenizer training, Transformer architecture, and model training.

## Current local baseline (captured on this machine)

- OS: Darwin 27.2.x (arm64)
- CPU: Apple M5 Max
- Memory: 64 GiB
- Python: 3.11.18 in local `.venv`
- PyTorch: 2.15.0 (`torch.backends.mps.is_available() == True`)

## Project structure

```text
minigpt-engineering-lab/
├── checkpoints/
├── configs/
├── data/
│   ├── processed/
│   └── raw/
├── docs/
│   └── learning-notes/
├── experiments/
├── scripts/
├── src/
│   ├── data/
│   ├── inference/
│   ├── model/
│   ├── tokenizer/
│   └── training/
├── tests/
├── README.md
└── requirements.txt
```

## Setup

Run inside this project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Environment validation

```bash
python scripts/check_environment.py
```

## Dataset preparation

```bash
python scripts/prepare_dataset.py --config configs/phase1_data_config.json
```

Outputs:

- `data/processed/tinystories_phase1/train.txt`
- `data/processed/tinystories_phase1/validation.txt`
- `data/processed/tinystories_phase1/dataset_metadata.json`

Current Phase 1 dataset output (from latest run):

- source splits: train=2,119,719 / validation=21,990
- processed train rows: 49,996 (after empty-text filtering)
- processed validation rows: 5,000
- train mean chars: 887.87
- validation mean chars: 871.89

## Tests

```bash
pytest -q
```

## Phase 2 tokenizer training

```bash
python scripts/train_tokenizer.py --config configs/phase2_tokenizer_config.json
```

Outputs:

- `artifacts/tokenizers/bpe_4k/tokenizer.json`
- `artifacts/tokenizers/bpe_8k/tokenizer.json`
- `docs/experiments/phase-2-tokenizer-comparison.json`

Tokenize train/validation with selected baseline tokenizer:

```bash
python scripts/prepare_tokenized_dataset.py --config configs/phase2_tokenizer_config.json
```

Outputs:

- `data/tokenized/bpe_4k/train_tokens.npz`
- `data/tokenized/bpe_4k/validation_tokens.npz`
- `data/tokenized/bpe_4k/tokenized_dataset_report.json`

## Phase 3 GPT architecture

Forward-pass check:

```bash
python scripts/test_model_forward.py
```

Run all tests:

```bash
pytest -q
```

## Phase 4 model training

Start training:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json
```

Resume from latest checkpoint:

```bash
python scripts/train_model.py --config configs/phase4_training_config.json --resume-from-latest
```

Show compact training summary:

```bash
python scripts/evaluate_training.py
```

## Phase 5 inference and generation

Single prompt:

```bash
python scripts/generate_text.py \
  --prompt "Once upon a time, there was a little robot who wanted to" \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 40
```

Interactive:

```bash
python scripts/generate_text.py --interactive
```

## Phase 6 evaluation

Run checkpoint evaluation, generation quality analysis, and throughput benchmark:

```bash
python scripts/evaluate_model.py
```

Default artifacts:
- `docs/experiments/phase-6-evaluation-results.json`
- `docs/experiments/phase-6-evaluation-results.md`
