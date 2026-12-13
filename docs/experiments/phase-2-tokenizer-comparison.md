# Phase 2 Tokenizer Comparison (4k vs 8k)

Source report: `docs/experiments/phase-2-tokenizer-comparison.json`

## Training-only data used

- Train file: `data/processed/tinystories_phase1/train.txt` (49,996 stories)
- Validation file: `data/processed/tinystories_phase1/validation.txt` (eval only, 5,000 stories)

## Measured outcomes

| Metric | BPE 4k | BPE 8k |
|---|---:|---:|
| Actual vocab size | 4000 | 8000 |
| Training time (sec) | 1.0075 | 1.0766 |
| Validation total tokens | 1,081,353 | 1,036,204 |
| Validation avg tokens/story | 216.2706 | 207.2408 |
| Validation char-to-token ratio | 4.0315 | 4.2072 |

## Compression comparison

- Validation token reduction with 8k vs 4k: **45,149 fewer tokens**
- Avg token reduction per validation story: **9.0298 fewer tokens/story**
- Char-to-token ratio gain: **+0.1757** (higher is better compression)

## Baseline selection

Current baseline remains **4k**, aligned with phase objective.  
8k is demonstrably more token-efficient and remains available as an alternative artifact.
