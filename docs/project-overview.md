# Project Overview

## Objective

Build a small, understandable decoder-only GPT-style language model from scratch, starting with practical implementation and local training readiness.

## Phase 1 goals

1. Validate local development environment (Python, PyTorch/MPS readiness, memory, disk, dependencies).
2. Establish project structure for data, source, tests, checkpoints, and documentation.
3. Prepare TinyStories as the initial corpus for next-token language modeling.
4. Create a simple editable configuration for dataset handling and early-run limits.
5. Add basic tests for Phase 1 data utilities.

## Non-goals in Phase 1

- Tokenizer training
- Transformer/model implementation
- Model training loops
- Inference/generation

## Data flow in Phase 1

1. `scripts/prepare_dataset.py` reads `configs/phase1_data_config.json`.
2. TinyStories is loaded through Hugging Face Datasets into local cache under `data/raw/hf_cache`.
3. Train/validation splits are selected (using existing split when available).
4. Optional text normalization is applied.
5. Processed corpora and metadata are written to `data/processed/tinystories_phase1/`.
