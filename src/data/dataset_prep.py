from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset, load_dataset_builder


def load_config(config_path: str) -> dict[str, Any]:
    """Load a JSON config file into a Python dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text: str, normalize_whitespace: bool) -> str:
    """Apply minimal normalization while preserving story meaning.

    We only collapse repeated whitespace into single spaces when enabled.
    """
    if not normalize_whitespace:
        return text
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned


def build_train_validation_splits(
    ds_dict: DatasetDict, use_existing_validation_split: bool, validation_ratio: float, seed: int
) -> tuple[Dataset, Dataset]:
    """Return train/validation datasets.

    If the source dataset already has a validation split and config allows it,
    we reuse that split for reproducibility. Otherwise, we split the train set.
    """
    if use_existing_validation_split and "train" in ds_dict and "validation" in ds_dict:
        return ds_dict["train"], ds_dict["validation"]

    if "train" not in ds_dict:
        raise ValueError("Dataset must include a 'train' split.")

    split_result = ds_dict["train"].train_test_split(test_size=validation_ratio, seed=seed)
    return split_result["train"], split_result["test"]


def maybe_limit_split(split: Dataset, limit: int | None, seed: int) -> Dataset:
    """Optionally downsample a split for fast local experiments."""
    if limit is None:
        return split
    if limit <= 0:
        raise ValueError("Split limit must be a positive integer when provided.")
    if len(split) <= limit:
        return split
    return split.shuffle(seed=seed).select(range(limit))


def apply_text_normalization(split: Dataset, text_field: str, normalize_whitespace: bool) -> Dataset:
    """Normalize text field values row by row.

    Input:
      split: Hugging Face Dataset with a text column
      text_field: column name containing story text
    Output:
      New Dataset with normalized text values
    """
    if text_field not in split.column_names:
        raise ValueError(f"Text field '{text_field}' not found in columns: {split.column_names}")

    def _normalize(example: dict[str, Any]) -> dict[str, Any]:
        value = example[text_field]
        if not isinstance(value, str):
            raise TypeError(f"Expected string text in field '{text_field}', got {type(value)}")
        example[text_field] = normalize_text(value, normalize_whitespace=normalize_whitespace)
        return example

    return split.map(_normalize)


def save_text_corpus(split: Dataset, text_field: str, output_file: Path) -> None:
    """Write one story per line to a plain-text corpus file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for row in split:
            # Keep each story on a single line so later phases can treat each
            # line as one independent training sample.
            f.write(row[text_field].replace("\n", " ").strip())
            f.write("\n")


def filter_empty_text_rows(split: Dataset, text_field: str) -> Dataset:
    """Remove rows that became empty after normalization."""
    return split.filter(lambda example: bool(example[text_field].strip()))


def split_length_stats(split: Dataset, text_field: str) -> dict[str, int | float]:
    """Return character-length summary statistics for one split."""
    lengths = [len(row[text_field]) for row in split]
    if not lengths:
        raise ValueError("Split is empty after preprocessing; cannot compute stats.")
    return {
        "num_rows": len(lengths),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "mean_chars": float(mean(lengths)),
    }


def split_whitespace_token_stats(split: Dataset, text_field: str) -> dict[str, int | float]:
    """Return quick token stats using whitespace splitting (not BPE tokens)."""
    token_lengths = [len(row[text_field].split()) for row in split]
    if not token_lengths:
        raise ValueError("Split is empty after preprocessing; cannot compute token stats.")
    return {
        "min_tokens_ws": min(token_lengths),
        "max_tokens_ws": max(token_lengths),
        "mean_tokens_ws": float(mean(token_lengths)),
    }


def prepare_dataset(config_path: str) -> dict[str, Any]:
    """Prepare TinyStories text files and metadata for downstream phases.

    This function is the Phase 1 end-to-end entrypoint:
    1. Load dataset
    2. Build train/validation splits
    3. Normalize and clean text
    4. Export one-story-per-line corpus files
    5. Save metadata used for reproducibility and analysis
    """
    config = load_config(config_path)
    project_root = Path(config_path).resolve().parents[1]
    raw_cache_dir = project_root / config["raw_cache_dir"]
    output_dir = project_root / config["processed_output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = config["dataset_name"]
    builder = load_dataset_builder(dataset_name, cache_dir=str(raw_cache_dir))
    ds_dict = load_dataset(dataset_name, cache_dir=str(raw_cache_dir))

    train_split, validation_split = build_train_validation_splits(
        ds_dict=ds_dict,
        use_existing_validation_split=config["use_existing_validation_split"],
        validation_ratio=config["validation_split_ratio_if_missing"],
        seed=config["random_seed"],
    )

    # Limits let us iterate quickly on local hardware while preserving
    # exactly separated train/validation corpora.
    train_split = maybe_limit_split(train_split, config.get("train_limit"), config["random_seed"])
    validation_split = maybe_limit_split(
        validation_split, config.get("validation_limit"), config["random_seed"]
    )

    text_field = config["dataset_text_field"]
    train_split = apply_text_normalization(train_split, text_field, config["normalize_whitespace"])
    validation_split = apply_text_normalization(
        validation_split, text_field, config["normalize_whitespace"]
    )
    # Empty rows are removed so downstream tokenization doesn't see blank stories.
    train_split = filter_empty_text_rows(train_split, text_field)
    validation_split = filter_empty_text_rows(validation_split, text_field)

    train_file = output_dir / "train.txt"
    validation_file = output_dir / "validation.txt"
    save_text_corpus(train_split, text_field, train_file)
    save_text_corpus(validation_split, text_field, validation_file)

    train_stats = split_length_stats(train_split, text_field)
    validation_stats = split_length_stats(validation_split, text_field)
    train_token_stats = split_whitespace_token_stats(train_split, text_field)
    validation_token_stats = split_whitespace_token_stats(validation_split, text_field)

    samples = {
        "train_samples": [
            train_split[i][text_field]
            for i in range(min(config["sample_preview_count"], len(train_split)))
        ],
        "validation_samples": [
            validation_split[i][text_field]
            for i in range(min(config["sample_preview_count"], len(validation_split)))
        ],
    }

    metadata = {
        "dataset_name": dataset_name,
        "dataset_license": builder.info.license,
        "text_field": text_field,
        "columns": train_split.column_names,
        "train_stats": train_stats,
        "validation_stats": validation_stats,
        "train_token_stats_whitespace": train_token_stats,
        "validation_token_stats_whitespace": validation_token_stats,
        "config_used": config,
        "files": {"train_text": str(train_file), "validation_text": str(validation_file)},
        "samples": samples,
    }

    metadata_path = output_dir / "dataset_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata
