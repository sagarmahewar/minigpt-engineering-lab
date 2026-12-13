# Phase 4 Training Results

Source: `experiments/phase4/training_summary.json`

## Run setup

- Model: Phase 3 GPT (1.34M params)
- Tokenizer baseline: `bpe_4k`
- Context length: 256
- Batch size: 16
- Epochs: 3
- Optimizer: AdamW (lr=3e-4, weight_decay=0.01)
- Gradient clipping: 1.0
- Device: MPS (Apple Silicon)

## Dataset windows used

- Train stories: 49,996
- Validation stories: 5,000
- Train windows: 60,888
- Validation windows: 5,959

## Core metrics

| Metric | Value |
|---|---:|
| Global steps | 11,418 |
| Total training tokens | 32,964,369 |
| Training duration (sec) | 292.41 |
| Throughput (tokens/sec) | 112,734.43 |
| Initial train loss | 82.3963 |
| Final train loss | 3.8405 |
| Initial validation loss | 9.8002 |
| Final validation loss | 3.5877 |
| Best validation loss | 3.5836 |
| Initial train perplexity | 485,165,195.41 |
| Final train perplexity | 46.5507 |
| Initial validation perplexity | 18,038.00 |
| Final validation perplexity | 36.1498 |

## Checkpoints

- Latest: `checkpoints/phase4/latest.pt`
- Best: `checkpoints/phase4/best.pt`
- Smoke test checkpoint: `checkpoints/phase4/smoke_test.pt`

## Notes

- Initial losses/perplexities are very high because training starts from random initialization.
- By epoch 3, both training and validation losses drop substantially, indicating successful learning.
