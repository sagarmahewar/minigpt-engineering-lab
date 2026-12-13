from datasets import Dataset, DatasetDict

from src.data.dataset_prep import (
    build_train_validation_splits,
    filter_empty_text_rows,
    maybe_limit_split,
    normalize_text,
)


def test_normalize_text_collapses_whitespace() -> None:
    value = "Hello   world\n\nfrom\tTinyStories"
    assert normalize_text(value, normalize_whitespace=True) == "Hello world from TinyStories"


def test_build_train_validation_from_train_only() -> None:
    train = Dataset.from_dict({"text": ["a", "b", "c", "d", "e"]})
    ds_dict = DatasetDict({"train": train})
    train_split, validation_split = build_train_validation_splits(
        ds_dict=ds_dict, use_existing_validation_split=False, validation_ratio=0.4, seed=42
    )
    assert len(train_split) + len(validation_split) == len(train)
    assert len(validation_split) == 2


def test_maybe_limit_split_keeps_limit() -> None:
    train = Dataset.from_dict({"text": ["a", "b", "c", "d", "e"]})
    limited = maybe_limit_split(train, limit=3, seed=42)
    assert len(limited) == 3


def test_filter_empty_rows_removes_blank_text() -> None:
    data = Dataset.from_dict({"text": ["story", " ", "\n", "another story"]})
    filtered = filter_empty_text_rows(data, text_field="text")
    assert len(filtered) == 2
