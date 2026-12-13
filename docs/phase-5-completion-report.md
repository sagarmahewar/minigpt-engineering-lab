# MiniGPT Engineering Lab — Phase 5 Completion Report

## 1) Files created or modified

Created:
- `src/inference/__init__.py`
- `src/inference/model_loader.py`
- `src/inference/generator.py`
- `scripts/generate_text.py`
- `tests/test_inference.py`
- `docs/inference.md`
- `docs/learning-notes/phase-5-notes.md`
- `docs/experiments/phase-5-generation-results.json`
- `docs/experiments/phase-5-generation-results.md`

Modified:
- `src/training/metrics.py` (perplexity formula consistency fix)

## 2) Model checkpoint used

- Default checkpoint: `checkpoints/phase4/best.pt`
- Alternate checkpoint path supported via CLI argument.

## 3) Tokenizer used

- `artifacts/tokenizers/bpe_4k/tokenizer.json`
- Special IDs validated at load:
  - `[UNK]=0`, `[BOS]=1`, `[EOS]=2`, `[PAD]=3`

## 4) Generation implementation details

- Prompt encoded with `add_special_tokens=False`.
- One BOS token is manually prepended.
- No unintended EOS is appended before generation starts.
- Autoregressive loop uses only final-position logits for next-token choice.
- Supports:
  - greedy decoding
  - sampling with temperature and top-k
- Stops on EOS or max token limit.
- Uses context truncation to last 256 tokens each step.

## 5) Greedy decoding results

See full outputs in `docs/experiments/phase-5-generation-results.md`.
All four prompts generated text successfully with greedy mode.

## 6) Sampling results

See full outputs in `docs/experiments/phase-5-generation-results.md`.
Sampling used temperature 0.8 and top-k 40.
One run reached EOS before max token limit.

## 7) Actual prompt and generated text examples

Stored verbatim in:
- `docs/experiments/phase-5-generation-results.json`
- `docs/experiments/phase-5-generation-results.md`

## 8) Generation throughput

Observed range across runs:
- ~64.34 to ~300.57 tokens/sec

Measured per run in the experiment files above.

## 9) Device used

- `mps`

## 10) Context-window handling

- Model context length is 256.
- Generation passes only the most recent 256 tokens to the model.
- No overlength sequence is sent to the model forward pass.

## 11) Test results

- Full test suite: `pytest -q`
- Result: `32 passed`

## 12) Known limitations

- No beam search (intentionally out of scope).
- Output quality reflects small model size and short training regime.
- Streaming mode is terminal-oriented and simple by design.

## 13) Command to run single-prompt generation

```bash
python scripts/generate_text.py \
  --prompt "Once upon a time, there was a little robot who wanted to" \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 40
```

Greedy:

```bash
python scripts/generate_text.py \
  --prompt "Once upon a time, there was a little robot who wanted to" \
  --greedy \
  --max-new-tokens 80
```

## 14) Command to run interactive mode

```bash
python scripts/generate_text.py --interactive
```

Optional streaming:

```bash
python scripts/generate_text.py --interactive --stream
```

## 15) Comment/docstring confirmation

All new inference and generation files include meaningful comments/docstrings on:
- prompt tokenization choices,
- autoregressive loop logic,
- final-position logits usage,
- greedy vs sampling behavior,
- temperature/top-k effects,
- EOS stopping and context truncation,
- inference-mode and eval-mode behavior.

## Phase 4 perplexity inconsistency follow-up

Resolved by updating `src/training/metrics.py`:
- Perplexity now uses exact formula `exp(loss)` with no clipping.

Documented correction:
- Previous initial train perplexity report (`485,165,195.4098`) came from clipped loss.
- Corrected `exp(82.3963)` is approximately `6.084930989832081e+35`.
