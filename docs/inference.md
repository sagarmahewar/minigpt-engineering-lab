# Inference and Text Generation (Phase 5)

## What this phase adds

Phase 5 uses the trained Phase 4 checkpoint to generate text locally.

Core pieces:
- `src/inference/model_loader.py`: load tokenizer + checkpointed model safely
- `src/inference/generator.py`: autoregressive next-token generation
- `scripts/generate_text.py`: single-prompt and interactive CLI

## Checkpoint and tokenizer used

- Checkpoint (default): `checkpoints/phase4/best.pt`
- Tokenizer: `artifacts/tokenizers/bpe_4k/tokenizer.json`

## Prompt tokenization behavior

- Prompt is encoded with `add_special_tokens=False`.
- A single `[BOS]` token is manually prepended.
- `[EOS]` is **not** pre-appended to the prompt.

This avoids accidentally ending generation before it starts.

## Autoregressive generation flow

1. Encode prompt into token IDs.
2. Run model on current token sequence.
3. Use logits at final position (`logits[:, -1, :]`) to predict the next token.
4. Choose token via:
   - greedy argmax, or
   - sampling with temperature and optional top-k.
5. Append selected token to sequence.
6. Repeat until max tokens or `[EOS]`.

## Context-window handling

Model context length is 256.  
If sequence grows beyond 256 tokens, inference keeps only the most recent 256 before each model call.

## Decoding strategies

- **Greedy**: deterministic token selection (`argmax`)
- **Sampling**: probabilistic token selection after:
  - temperature scaling
  - optional top-k filtering

Defaults:
- strategy: sampling
- temperature: 0.8
- top-k: 40
- max-new-tokens: 100

## CLI usage

Single prompt:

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

Interactive:

```bash
python scripts/generate_text.py --interactive
```

Streaming output:

```bash
python scripts/generate_text.py --interactive --stream
```
