from __future__ import annotations

import torch

from src.evaluation.quality_metrics import (
    aggregate_quality_metrics,
    compute_generation_quality_metrics,
    distinct_n,
    generated_token_ids_from_result,
)
from src.inference.generator import _sample_next_token_id


def test_distinct_1_and_distinct_2_known_values() -> None:
    token_ids = [1, 2, 1, 2]
    # Unigrams: {1,2} out of 4 tokens -> 2/4 = 0.5
    assert distinct_n(token_ids, n=1) == 0.5
    # Bigrams: (1,2),(2,1),(1,2) -> unique=2 out of 3 -> 2/3
    assert distinct_n(token_ids, n=2) == (2.0 / 3.0)


def test_repetition_metrics_for_repeated_sequence() -> None:
    metrics = compute_generation_quality_metrics([5, 5, 5, 5])
    assert metrics["generated_token_count"] == 4
    assert metrics["unique_token_count"] == 1
    assert metrics["distinct_1"] == 0.25
    assert metrics["distinct_2"] == (1.0 / 3.0)
    assert metrics["max_consecutive_token_run"] == 4
    assert metrics["repeated_token_ratio"] == 0.75


def test_empty_and_short_sequences() -> None:
    empty_metrics = compute_generation_quality_metrics([])
    assert empty_metrics["generated_token_count"] == 0
    assert empty_metrics["distinct_1"] == 0.0
    assert empty_metrics["distinct_2"] == 0.0

    one_token_metrics = compute_generation_quality_metrics([42])
    assert one_token_metrics["generated_token_count"] == 1
    assert one_token_metrics["distinct_1"] == 1.0
    assert one_token_metrics["distinct_2"] == 0.0
    assert one_token_metrics["max_consecutive_token_run"] == 1


def test_generated_token_suffix_extraction() -> None:
    result = {
        "all_token_ids": [1, 50, 60, 70, 2],
        "generated_token_count": 2,
    }
    assert generated_token_ids_from_result(result) == [70, 2]


def test_aggregate_metrics_output_consistency() -> None:
    per_run = [
        compute_generation_quality_metrics([1, 2, 3, 4]),
        compute_generation_quality_metrics([1, 1, 2, 2]),
    ]
    first = aggregate_quality_metrics(per_run)
    second = aggregate_quality_metrics(per_run)
    assert first == second
    assert set(first.keys()) == {
        "average_generated_token_count",
        "average_unique_token_ratio",
        "average_distinct_1",
        "average_distinct_2",
        "average_repeated_token_ratio",
        "average_repeated_bigram_ratio",
        "average_max_consecutive_token_run",
    }


def test_sampling_is_reproducible_with_fixed_seed() -> None:
    # The logits produce a non-degenerate distribution so sampling randomness matters.
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.2]], dtype=torch.float32)
    torch.manual_seed(7)
    first = _sample_next_token_id(logits, strategy="sampling", temperature=1.0, top_k=None)
    torch.manual_seed(7)
    second = _sample_next_token_id(logits, strategy="sampling", temperature=1.0, top_k=None)
    assert first == second

