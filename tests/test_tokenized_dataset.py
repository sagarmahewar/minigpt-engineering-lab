from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tokenizer.prepare_tokenized_dataset import (
    compute_length_stats,
    tokenize_stories,
    verify_integrity,
)
from src.tokenizer.tokenizer_utils import train_bpe_tokenizer


def _write_corpus(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_tokenized_story_boundaries_preserved(tmp_path: Path) -> None:
    train_file = tmp_path / "train.txt"
    lines = ["A short line.", "Another line with 123.", "Third line 🙂."]
    _write_corpus(train_file, lines)

    tokenizer, _ = train_bpe_tokenizer(
        train_file=train_file,
        vocab_size=400,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        min_frequency=1,
    )
    token_ids_flat, story_start_indices, story_lengths = tokenize_stories(lines, tokenizer)
    verify_integrity(token_ids_flat, story_start_indices, story_lengths)

    assert len(story_start_indices) == len(lines)
    assert story_start_indices[0] == 0
    assert int(story_lengths.sum()) == len(token_ids_flat)


def test_compute_length_stats_non_empty() -> None:
    lengths = np.asarray([10, 20, 30], dtype=np.int32)
    stats = compute_length_stats(lengths)
    assert stats["stories_count"] == 3
    assert stats["total_tokens"] == 60
    assert stats["min_tokens_per_story"] == 10
    assert stats["max_tokens_per_story"] == 30
