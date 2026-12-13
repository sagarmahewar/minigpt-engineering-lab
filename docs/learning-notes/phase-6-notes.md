# Phase 6 Notes — Evaluation and Quality Analysis

## What I focused on

In this phase, the priority was measurement, not model changes:

- evaluate the saved best checkpoint on validation data
- evaluate generation behavior on fixed prompts
- add small quantitative diversity/repetition metrics
- benchmark generation throughput with repeatable settings

## Practical observations

1. **Validation and checkpoint consistency**
   - Re-running validation on `checkpoints/phase4/best.pt` produced the same best validation loss value stored in the checkpoint metadata.
   - This confirms the current evaluation path is aligned with Phase 4 artifacts.

2. **Greedy vs sampling behavior**
   - Greedy outputs are usually more repetitive.
   - Sampling with temperature/top-k generally improves local variety (higher Distinct-1/2), but grammar and logic can still drift.

3. **EOS behavior**
   - Most runs stop due to token limit.
   - At least one sampled run stopped naturally on EOS, which shows EOS is reachable.

4. **What the metrics help with**
   - Distinct-1/2 and repetition ratios quickly reveal repetition patterns.
   - They are useful for comparing decoding settings, but they are not enough to judge full story quality.

## Why speed varies even with fixed settings

Even with fixed prompt, seed, and generation parameters, tokens/sec can vary across runs due to:

- one-time runtime overhead (handled with a warm-up run)
- device/runtime scheduling
- other background workload on the machine

## Phase 4 perplexity note

Perplexity is now consistently treated as `exp(loss)` in current code.  
Phase 6 reports use that exact definition and do not rewrite historical artifacts unless explicitly regenerated.

