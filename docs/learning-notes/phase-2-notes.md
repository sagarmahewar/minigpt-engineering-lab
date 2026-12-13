# Phase 2 Notes — BPE Tokenizer

## Implementation choices

- Library: Hugging Face Tokenizers
- Model: `BPE`
- Pre-tokenizer: `ByteLevel`
- Decoder: `ByteLevel`
- Special-token wrapper per story: `[BOS] ... [EOS]`

## Practical result

- 4k and 8k vocab tokenizers both trained successfully from local TinyStories train corpus.
- Both tokenizers preserve round-trip decode on tested mixed text (punctuation, newline, numbers, emoji).
- Baseline (`bpe_4k`) tokenized dataset exported to `data/tokenized/bpe_4k` with explicit boundaries.
- Boundary check example (first train story): starts with BOS id `1`, ends with EOS id `2`.

## Baseline decision

Config keeps `bpe_4k` as baseline for now, per project rule.  
`bpe_8k` is more token-efficient, and we can switch baseline later if we prioritize compression over vocabulary size.
