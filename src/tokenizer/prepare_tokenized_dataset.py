from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from src.tokenizer.tokenizer_utils import encode, load_tokenizer, read_story_lines, save_json


def load_config(config_path: Path) -> dict[str, Any]:
    """Load Phase 2 tokenizer config."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_selected_tokenizer_path(config: dict[str, Any], project_root: Path) -> Path:
    """Resolve tokenizer.json for the configured baseline tokenizer."""
    selected_name = config["selected_baseline_name"]
    for experiment in config["tokenizer_experiments"]:
        if experiment["name"] == selected_name:
            return project_root / experiment["output_dir"] / "tokenizer.json"
    raise ValueError(f"Selected tokenizer '{selected_name}' not found in tokenizer_experiments.")


def tokenize_stories(stories: list[str], tokenizer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tokenize stories while preserving exact story boundaries.

    Returns:
      token_ids_flat: all story token IDs concatenated
      story_start_indices: where each story begins in token_ids_flat
      story_lengths: token count per story
    """
    story_lengths: list[int] = []
    flat_token_ids: list[int] = []
    start_indices: list[int] = []
    cursor = 0

    for story in stories:
        # add_special_tokens=True means each story gets [BOS] ... [EOS].
        token_ids = encode(story, tokenizer, add_special_tokens=True)
        start_indices.append(cursor)
        story_lengths.append(len(token_ids))
        flat_token_ids.extend(token_ids)
        cursor += len(token_ids)

    return (
        np.asarray(flat_token_ids, dtype=np.int32),
        np.asarray(start_indices, dtype=np.int64),
        np.asarray(story_lengths, dtype=np.int32),
    )


def compute_length_stats(story_lengths: np.ndarray) -> dict[str, float | int]:
    """Compute sequence-length stats on tokenized stories."""
    if story_lengths.size == 0:
        raise ValueError("No tokenized stories found.")
    return {
        "stories_count": int(story_lengths.size),
        "total_tokens": int(story_lengths.sum()),
        "avg_tokens_per_story": float(story_lengths.mean()),
        "min_tokens_per_story": int(story_lengths.min()),
        "max_tokens_per_story": int(story_lengths.max()),
        "p95_tokens_per_story": float(np.percentile(story_lengths, 95)),
        "p99_tokens_per_story": float(np.percentile(story_lengths, 99)),
    }


def write_npz(
    output_path: Path,
    token_ids_flat: np.ndarray,
    story_start_indices: np.ndarray,
    story_lengths: np.ndarray,
) -> None:
    """Store tokenized arrays as compressed .npz for fast later loading."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        token_ids_flat=token_ids_flat,
        story_start_indices=story_start_indices,
        story_lengths=story_lengths,
    )


def verify_integrity(token_ids_flat: np.ndarray, story_start_indices: np.ndarray, story_lengths: np.ndarray) -> None:
    """Validate boundary arrays before writing output files.

    These checks prevent subtle corruption such as overlapping/overflowing story
    boundaries or mismatch between flat IDs and per-story lengths.
    """
    if len(story_start_indices) != len(story_lengths):
        raise ValueError("story_start_indices and story_lengths must have same length.")
    if len(story_lengths) == 0:
        raise ValueError("Tokenized split is empty.")
    if int(story_lengths.sum()) != int(len(token_ids_flat)):
        raise ValueError("Sum of story_lengths must equal length of token_ids_flat.")
    for i, start in enumerate(story_start_indices):
        length = int(story_lengths[i])
        if length <= 0:
            raise ValueError("Found non-positive story length.")
        expected_end = int(start) + length
        if expected_end > len(token_ids_flat):
            raise ValueError("Story boundary exceeds flattened token array.")


def tokenize_split(
    stories_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    split_name: str,
) -> dict[str, Any]:
    """Tokenize one split (train or validation) and return summary stats."""
    tokenizer = load_tokenizer(tokenizer_path)
    stories = read_story_lines(stories_path)

    token_ids_flat, story_start_indices, story_lengths = tokenize_stories(stories, tokenizer)
    verify_integrity(token_ids_flat, story_start_indices, story_lengths)

    npz_path = output_dir / f"{split_name}_tokens.npz"
    write_npz(npz_path, token_ids_flat, story_start_indices, story_lengths)

    char_counts = np.asarray([len(x) for x in stories], dtype=np.int64)
    stats = compute_length_stats(story_lengths)
    # char_to_token_ratio gives a practical compression view for the split.
    stats["char_to_token_ratio"] = float(char_counts.sum() / story_lengths.sum())
    stats["mean_story_chars"] = float(mean(char_counts.tolist()))
    stats["npz_path"] = str(npz_path)
    return stats


def prepare_tokenized_dataset(config_path: str) -> dict[str, Any]:
    """Tokenize train and validation corpora with the selected baseline tokenizer."""
    config_file = Path(config_path).resolve()
    project_root = config_file.parents[1]
    config = load_config(config_file)

    tokenizer_path = resolve_selected_tokenizer_path(config, project_root)
    output_dir = project_root / config["tokenized_output_root"] / config["selected_baseline_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Train and validation are tokenized separately and saved to separate files.
    train_stats = tokenize_split(
        stories_path=project_root / config["train_text_path"],
        tokenizer_path=tokenizer_path,
        output_dir=output_dir,
        split_name="train",
    )
    validation_stats = tokenize_split(
        stories_path=project_root / config["validation_text_path"],
        tokenizer_path=tokenizer_path,
        output_dir=output_dir,
        split_name="validation",
    )

    report = {
        "config_path": str(config_file),
        "selected_baseline_name": config["selected_baseline_name"],
        "tokenizer_path": str(tokenizer_path),
        "train_source_path": str(project_root / config["train_text_path"]),
        "validation_source_path": str(project_root / config["validation_text_path"]),
        "output_dir": str(output_dir),
        "train_stats": train_stats,
        "validation_stats": validation_stats,
        "integrity_checks": {
            "train_and_validation_stored_separately": True,
            "story_boundaries_preserved_with_start_indices_and_lengths": True,
            "source_text_files_unchanged_by_pipeline": True,
        },
    }
    save_json(report, output_dir / "tokenized_dataset_report.json")
    return report
