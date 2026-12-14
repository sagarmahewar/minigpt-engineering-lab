# MiniGPT Engineering Lab

MiniGPT Engineering Lab is a phase-by-phase implementation of a small decoder-only GPT model trained **from scratch** on TinyStories.

This project is built for learning and portfolio demonstration:
- no pretrained LLM weights
- no paid APIs
- no hosted inference
- fully local training, generation, and evaluation

## What this project builds

The project implements a complete mini language-model pipeline:
1. TinyStories dataset preparation
2. Byte-level BPE tokenizer training
3. Decoder-only GPT architecture in PyTorch
4. Next-token training with checkpointing
5. Text generation (greedy and sampling)
6. Evaluation and benchmarking

## What the model can and cannot do

**Can do:**
- continue short story prompts in TinyStories-like style
- run locally on Apple Silicon (MPS) or CPU
- expose training/evaluation metrics and reproducible experiments

**Cannot do:**
- act as a general-purpose chatbot
- perform instruction following or tool use
- provide reliable long-form reasoning or factual QA

## Current trained baseline

- Dataset: `roneneldan/TinyStories` (subset used in this lab)
- Tokenizer: Byte-level BPE, vocab size 4,000 (`bpe_4k`)
- Model size: **1,338,112 parameters**
- Context length: 256
- Layers/heads/hidden: 4 layers, 4 heads, 128 embedding dim
- Trained checkpoint: `checkpoints/phase4/best.pt`

## Architecture overview

```mermaid
flowchart LR
    A[TinyStories text] --> B[BPE tokenizer training]
    B --> C[Tokenized NPZ datasets]
    C --> D[GPT decoder-only model]
    D --> E[Next-token training]
    E --> F[Checkpoint: best.pt]
    F --> G[Autoregressive generation]
    F --> H[Validation + quality metrics]
```

More detail: `docs/architecture-walkthrough.md` and `docs/gpt-architecture.md`.

## End-to-end pipeline commands

### 1) Environment setup

```bash
git clone https://github.com/sagarmahewar/minigpt-engineering-lab.git
cd minigpt-engineering-lab
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Environment check

```bash
python scripts/check_environment.py
```

### 3) Dataset preparation (Phase 1)

```bash
python scripts/prepare_dataset.py --config configs/phase1_data_config.json
```

### 4) Tokenizer training + tokenized datasets (Phase 2)

```bash
python scripts/train_tokenizer.py --config configs/phase2_tokenizer_config.json
python scripts/prepare_tokenized_dataset.py --config configs/phase2_tokenizer_config.json
```

### 5) Model architecture validation (Phase 3)

```bash
python scripts/test_model_forward.py
```

### 6) Model training (Phase 4)

```bash
python scripts/train_model.py --config configs/phase4_training_config.json
```

### 7) Text generation (Phase 5)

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

### 8) Evaluation and benchmarking (Phase 6)

```bash
python scripts/evaluate_model.py
```

## One-command portfolio demo (Phase 7)

If you already have this repo with included tokenizer/checkpoint artifacts, run:

```bash
python scripts/demo_minigpt.py \
  --prompt "Once upon a time, there was a little cat"
```

This command:
- loads `checkpoints/phase4/best.pt`
- loads `artifacts/tokenizers/bpe_4k/tokenizer.json`
- generates continuation text
- prints decoding settings and performance (tokens/sec)

## Quick-start vs full-rebuild

### Quick-start (skip heavy steps)
Use this when you want to demo existing trained artifacts:
1. Install dependencies
2. Run `python scripts/demo_minigpt.py --prompt "..."`
3. Optionally run `python scripts/evaluate_model.py`

### Full-rebuild (reproduce all phases)
Run all pipeline steps from dataset prep through training and evaluation.  
This takes more time and compute, but reproduces the full engineering journey.

## Hardware and runtime behavior

- Target hardware: Apple Silicon with MPS support (tested on Apple M5 Max, 64 GiB RAM)
- Device selection:
  - defaults to MPS when available
  - falls back to CPU otherwise
- You can force device in generation/evaluation scripts with `--device cpu|mps`.

## Measured project results

From recorded experiments:
- Processed dataset size: 49,996 train stories, 5,000 validation stories
- Validation tokens (4k tokenizer): 1,081,353
- Phase 4 best validation loss: 3.5836
- Phase 6 validation perplexity (`exp(loss)`): 36.0015
- Phase 6 generation throughput median: 304.3091 tokens/sec (MPS benchmark settings)
- Full test suite status: 38 passed

See `docs/project-results.md` and `docs/experiments/`.

## Text generation examples (actual project outputs)

Prompt: `Once upon a time, there was a little cat`  
Sampling (temperature 0.8, top-k 40) excerpt:

` named Max. Max wanted to play in the garden. One day, Max found a toy car around the garden, so he saw a big car...`

Prompt: `The rabbit was afraid of the dark because`  
Greedy excerpt:

` it was very happy. It was a big, and it was a big, and it was a big...`

Full verbatim outputs: `docs/experiments/phase-6-evaluation-results.md`.

## Technology stack

- Python
- PyTorch
- Hugging Face Tokenizers
- Hugging Face Datasets
- NumPy
- Matplotlib
- Pytest

## Project structure

```text
minigpt-engineering-lab/
├── artifacts/                     # trained tokenizer artifacts
├── checkpoints/                   # model checkpoints
├── configs/                       # phase configs
├── data/                          # raw/processed/tokenized datasets
├── docs/                          # phase docs, architecture, results
├── experiments/                   # training experiment outputs
├── scripts/                       # runnable entrypoints
├── src/                           # implementation modules
│   ├── data/
│   ├── tokenizer/
│   ├── model/
│   ├── training/
│   ├── inference/
│   └── evaluation/
└── tests/                         # unit/integration tests
```

## Known limitations

- Small model size limits long-range coherence and consistency.
- Greedy decoding can repeat phrases frequently.
- Diversity/repetition metrics are useful but do not replace human quality review.
- This model is for educational and portfolio use, not production chatbot deployment.

## Future possibilities (out of current scope)

- larger model variants while preserving same code architecture
- longer-context training
- decoding improvements (for example, repetition penalties)
- richer evaluation metrics and human evaluation workflow

## Additional documentation

- `docs/project-results.md`
- `docs/architecture-walkthrough.md`
- `docs/evaluation.md`
- `docs/training.md`
- `docs/inference.md`
- `docs/phase-7-completion-report.md` (added in Phase 7)
