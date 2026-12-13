from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.language_model_dataset import StoryLanguageModelingDataset


def _write_npz(path: Path, token_ids_flat: list[int], starts: list[int], lengths: list[int]) -> None:
    np.savez_compressed(
        path,
        token_ids_flat=np.asarray(token_ids_flat, dtype=np.int32),
        story_start_indices=np.asarray(starts, dtype=np.int64),
        story_lengths=np.asarray(lengths, dtype=np.int32),
    )


def test_shift_and_padding_and_boundary_preservation(tmp_path: Path) -> None:
    # Story 1: [1,10,11,2], Story 2: [1,20,2]
    npz_path = tmp_path / "toy.npz"
    token_ids = [1, 10, 11, 2, 1, 20, 2]
    starts = [0, 4]
    lengths = [4, 3]
    _write_npz(npz_path, token_ids, starts, lengths)

    dataset = StoryLanguageModelingDataset(
        npz_path=npz_path,
        context_length=5,
        pad_token_id=3,
        label_ignore_index=-100,
    )
    sample0 = dataset[0]
    # input from story 1: [1,10,11], target: [10,11,2]
    assert sample0["input_ids"][:3].tolist() == [1, 10, 11]
    assert sample0["target_ids"][:3].tolist() == [10, 11, 2]
    assert sample0["attention_mask"][:3].tolist() == [1, 1, 1]
    assert sample0["target_ids"][3:].tolist() == [-100, -100]

    sample1 = dataset[1]
    # input from story 2: [1,20], target: [20,2]
    assert sample1["input_ids"][:2].tolist() == [1, 20]
    assert sample1["target_ids"][:2].tolist() == [20, 2]


def test_long_story_is_chunked_without_crossing(tmp_path: Path) -> None:
    npz_path = tmp_path / "long.npz"
    # Single story with 10 tokens, context_length=4 => windows should be chunked.
    tokens = [1, 5, 6, 7, 8, 9, 10, 11, 12, 2]
    _write_npz(npz_path, tokens, [0], [len(tokens)])
    dataset = StoryLanguageModelingDataset(npz_path=npz_path, context_length=4, pad_token_id=3)
    assert len(dataset) >= 2
    desc = dataset.describe()
    assert desc["stories_count"] == 1
    assert desc["windows_count"] == len(dataset)
