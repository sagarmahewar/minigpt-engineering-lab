# Model Evaluation and Quality Analysis (Phase 6)

## What this phase adds

Phase 6 evaluates our trained MiniGPT checkpoint without changing architecture, tokenizer, or training data.

Main additions:
- `src/evaluation/quality_metrics.py`: simple diversity/repetition metrics
- `scripts/evaluate_model.py`: end-to-end evaluation runner
- `tests/test_evaluation.py`: automated checks for metric correctness and edge cases

## What is measured

The evaluation script measures three areas:

1. **Validation performance**
   - Reuses the Phase 4 validation dataset and evaluation loop.
   - Reports cross-entropy loss, perplexity (`exp(loss)`), token count, and throughput.

2. **Generation quality on fixed prompts**
   - Runs both greedy decoding and sampling (`temperature=0.8`, `top-k=40`) on four fixed prompts.
   - Records output text verbatim.
   - Records stop reason: `eos_token` vs `max_new_tokens`.

3. **Generation throughput benchmark**
   - Uses one warm-up run followed by repeated timed runs with identical settings.
   - Reports per-run tokens/sec and median tokens/sec.

## Quality metrics used

For each generation run, we compute:

- `generated_token_count`: how many tokens were generated
- `unique_token_ratio`: unique token IDs / total generated token IDs
- `distinct_1`: unique unigrams / total unigrams
- `distinct_2`: unique bigrams / total bigrams
- `repeated_token_ratio`: `1 - distinct_1`
- `repeated_bigram_ratio`: `1 - distinct_2`
- `max_consecutive_token_run`: longest streak of the same token repeated back-to-back

Important limitation: these are **surface-form** metrics. They do not directly measure story coherence, factual correctness, or human-level writing quality.

## How to run

From project root:

```bash
source .venv/bin/activate
python scripts/evaluate_model.py
```

Default outputs:
- JSON: `docs/experiments/phase-6-evaluation-results.json`
- Markdown: `docs/experiments/phase-6-evaluation-results.md`

## Reproducibility notes

- Sampling runs are seeded for reproducibility.
- Throughput can still vary slightly between runs because of runtime/device scheduling and background system activity.

