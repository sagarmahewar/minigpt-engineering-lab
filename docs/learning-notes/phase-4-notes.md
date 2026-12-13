# Phase 4 Notes — Training from Scratch

## What we implemented

- Language-model dataset class that preserves story boundaries
- One-token shifted input/target construction
- Training loop with:
  - cross-entropy loss
  - AdamW
  - gradient clipping
  - periodic validation
- Checkpointing (latest + best) and resume support
- Metrics logging (JSONL + summary JSON)

## Why input/target shifting works

The model sees current context in `input_ids` and learns to predict the next token in `target_ids`.
That is the standard GPT next-token prediction objective.

## Practical run outcomes (this machine)

- Device: `mps`
- Epochs: 3
- Global steps: 11,418
- Total training tokens: 32,964,369
- Training duration: ~292.41 seconds
- Throughput: ~112,734 tokens/sec

Loss/perplexity trend:
- Initial train loss: 82.3963
- Final train loss: 3.8405
- Initial validation loss: 9.8002
- Final validation loss: 3.5877
- Best validation loss: 3.5836

This confirms the model learned meaningful next-token structure from random initialization.
