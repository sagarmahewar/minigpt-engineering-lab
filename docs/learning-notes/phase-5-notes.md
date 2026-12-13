# Phase 5 Notes — Generation with Trained MiniGPT

## What we implemented

- Safe model loading from checkpoint (no random fallback)
- Tokenizer loading + special-token ID validation
- Autoregressive generation loop
- Greedy decoding
- Sampling with temperature and top-k
- EOS stopping
- Context-window truncation (last 256 tokens)
- CLI single-prompt and interactive modes
- Optional incremental streaming output

## Practical clarifications

- The model takes token IDs, not raw text.
- At each step we only use logits from the final position, because that position predicts the next token.
- Inference runs inside `torch.inference_mode()` and `model.eval()` so dropout and autograd are disabled.

## Phase 4 perplexity inconsistency (resolved)

Previous training report showed:
- initial train loss: 82.3963
- initial train perplexity: 485,165,195.4098

That perplexity value came from an earlier clipped implementation (`exp(min(loss, 20))`).

Now fixed in `src/training/metrics.py`:
- perplexity uses exact `exp(loss)` as requested.
- Corrected `exp(82.3963)` is approximately `6.084930989832081e+35`.

Historical Phase 4 output files were not retroactively rewritten except where explicitly rerun.
