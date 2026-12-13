from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any


def generated_token_ids_from_result(result: dict[str, Any]) -> list[int]:
    """Extract generated token IDs from a `generate_text` result payload.

    The inference pipeline returns:
    - `all_token_ids`: prompt + generated token IDs
    - `generated_token_count`: number of generated token IDs at the tail

    We recover the generated suffix so evaluation can compute diversity and
    repetition metrics directly on model tokens instead of whitespace words.
    """

    all_token_ids = result["all_token_ids"]
    generated_count = int(result["generated_token_count"])
    if generated_count <= 0:
        return []
    return list(all_token_ids[-generated_count:])


def distinct_n(token_ids: list[int], n: int) -> float:
    """Compute Distinct-n over token IDs.

    Distinct-n is a lexical diversity proxy:
    - Distinct-1 uses unique unigrams / total unigrams
    - Distinct-2 uses unique bigrams / total bigrams

    It does not measure story quality or correctness; it only measures how
    diverse generated token sequences are.
    """

    if n <= 0:
        raise ValueError("n must be > 0 for Distinct-n.")
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return float(len(set(ngrams)) / len(ngrams))


def _max_consecutive_run_length(token_ids: list[int]) -> int:
    """Return max length of identical-token streaks.

    Example:
      [5, 5, 5, 2, 2, 3] -> 3
    """

    if not token_ids:
        return 0
    max_run = 1
    current_run = 1
    for index in range(1, len(token_ids)):
        if token_ids[index] == token_ids[index - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


def compute_generation_quality_metrics(generated_token_ids: list[int]) -> dict[str, float | int]:
    """Compute simple quality proxies for one generated output.

    Returned metrics:
    - generated_token_count: length of output in tokens
    - unique_token_count: number of unique token IDs
    - unique_token_ratio: unique / total tokens
    - distinct_1: unigram diversity
    - distinct_2: bigram diversity
    - repeated_token_ratio: 1 - distinct_1
    - repeated_bigram_ratio: 1 - distinct_2
    - max_consecutive_token_run: longest repeated-token streak

    Limitations:
    - These metrics do not measure coherence, factuality, or grammar.
    - They should be interpreted as rough repetition/diversity signals only.
    """

    token_count = len(generated_token_ids)
    if token_count == 0:
        return {
            "generated_token_count": 0,
            "unique_token_count": 0,
            "unique_token_ratio": 0.0,
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "repeated_token_ratio": 0.0,
            "repeated_bigram_ratio": 0.0,
            "max_consecutive_token_run": 0,
            "top_repeated_tokens": [],
        }

    token_counter = Counter(generated_token_ids)
    distinct1 = distinct_n(generated_token_ids, n=1)
    distinct2 = distinct_n(generated_token_ids, n=2)
    top_repeated_tokens = [
        {"token_id": int(token_id), "count": int(count)}
        for token_id, count in token_counter.most_common(5)
        if count > 1
    ]

    return {
        "generated_token_count": token_count,
        "unique_token_count": int(len(token_counter)),
        "unique_token_ratio": float(len(token_counter) / token_count),
        "distinct_1": distinct1,
        "distinct_2": distinct2,
        "repeated_token_ratio": float(1.0 - distinct1),
        "repeated_bigram_ratio": float(1.0 - distinct2) if token_count >= 2 else 0.0,
        "max_consecutive_token_run": int(_max_consecutive_run_length(generated_token_ids)),
        "top_repeated_tokens": top_repeated_tokens,
    }


def aggregate_quality_metrics(per_run_metrics: list[dict[str, float | int]]) -> dict[str, float]:
    """Aggregate multiple per-run quality dictionaries by mean.

    This gives a compact summary over many prompts/strategies while preserving
    each per-run record for detailed inspection.
    """

    if not per_run_metrics:
        return {
            "average_generated_token_count": 0.0,
            "average_unique_token_ratio": 0.0,
            "average_distinct_1": 0.0,
            "average_distinct_2": 0.0,
            "average_repeated_token_ratio": 0.0,
            "average_repeated_bigram_ratio": 0.0,
            "average_max_consecutive_token_run": 0.0,
        }

    return {
        "average_generated_token_count": float(
            mean(float(item["generated_token_count"]) for item in per_run_metrics)
        ),
        "average_unique_token_ratio": float(
            mean(float(item["unique_token_ratio"]) for item in per_run_metrics)
        ),
        "average_distinct_1": float(mean(float(item["distinct_1"]) for item in per_run_metrics)),
        "average_distinct_2": float(mean(float(item["distinct_2"]) for item in per_run_metrics)),
        "average_repeated_token_ratio": float(
            mean(float(item["repeated_token_ratio"]) for item in per_run_metrics)
        ),
        "average_repeated_bigram_ratio": float(
            mean(float(item["repeated_bigram_ratio"]) for item in per_run_metrics)
        ),
        "average_max_consecutive_token_run": float(
            mean(float(item["max_consecutive_token_run"]) for item in per_run_metrics)
        ),
    }

