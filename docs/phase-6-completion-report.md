# MiniGPT Engineering Lab — Phase 6 Completion Report

## Status

Phase 6 is complete.

## 1) Files created and modified

Created:
- `src/evaluation/__init__.py`
- `src/evaluation/quality_metrics.py`
- `scripts/evaluate_model.py`
- `tests/test_evaluation.py`
- `docs/evaluation.md`
- `docs/learning-notes/phase-6-notes.md`
- `docs/experiments/phase-6-evaluation-results.json`
- `docs/experiments/phase-6-evaluation-results.md`

Modified:
- `README.md`

## 2) Validation performance (best checkpoint)

- Checkpoint: `checkpoints/phase4/best.pt`
- Tokenizer: `artifacts/tokenizers/bpe_4k/tokenizer.json`
- Device: `mps`
- Validation loss: `3.5835615431467693`
- Validation perplexity (`exp(loss)`): `36.00153380153707`
- Validation tokens evaluated: `1,076,353`

Note: this validation loss matches the checkpoint metadata value saved during Phase 4 (`best_validation_loss`), so no historical results were silently changed.

## 3) Generation examples and qualitative observations

All required fixed-prompt outputs (4 prompts × greedy/sampling) are recorded verbatim in:
- `docs/experiments/phase-6-evaluation-results.md`
- `docs/experiments/phase-6-evaluation-results.json`

Observed behavior:
- Greedy decoding is more repetitive.
- Sampling (`temperature=0.8`, `top-k=40`) improves local variety.
- Most runs stopped at token limit; one sampled run stopped on EOS.

## 4) Quantitative quality measurements

Implemented per-run metrics:
- generated token count
- unique token ratio
- Distinct-1
- Distinct-2
- repeated token ratio
- repeated bigram ratio
- max consecutive token run

Aggregate across all 8 runs:
- average generated token count: `87.6250`
- average unique token ratio: `0.4607`
- average Distinct-1: `0.4607`
- average Distinct-2: `0.6969`
- average repeated token ratio: `0.5393`
- average repeated bigram ratio: `0.3031`
- average max consecutive token run: `1.0000`

## 5) Throughput benchmark

- Warm-up performed before timed runs.
- Benchmark settings: sampling, `temperature=0.8`, `top-k=40`, `max_new_tokens=100`.
- Median throughput: `300.1776 tokens/sec`.
- Individual run measurements are in `docs/experiments/phase-6-evaluation-results.md`.

## 6) Test results

- Full suite: `38 passed` (`pytest -q`).

## 7) Known limitations

- Distinct/repetition metrics are surface-level proxies only.
- They do not directly measure narrative coherence, logic consistency, or human writing quality.
- The model can produce readable continuations but still shows repetition and occasional grammatical/logical drift.

## 8) Re-run command

```bash
cd /Users/sagarmahewar/Repos/minigpt-engineering-lab
source .venv/bin/activate
python scripts/evaluate_model.py
```

## 9) Honest assessment

The ~1.34M-parameter MiniGPT has learned useful TinyStories-style local language patterns (common story structure, short sentence continuation, child-story vocabulary). It can generate coherent short spans, but it is still limited in long-range consistency and repetition control, especially under greedy decoding.

