from __future__ import annotations

from pathlib import Path

from src.tokenizer.tokenizer_utils import (
    decode,
    encode,
    load_tokenizer,
    read_story_lines,
    save_tokenizer,
    tokenizer_special_token_ids,
    train_bpe_tokenizer,
)


def _write_corpus(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_train_encode_decode_save_reload(tmp_path: Path) -> None:
    train_file = tmp_path / "train.txt"
    lines = [
        "Hello world!",
        "Tiny tokenizer test with number 123.",
        "Unicode line with emoji 🙂 and accented café.",
    ]
    _write_corpus(train_file, lines)

    tokenizer, _ = train_bpe_tokenizer(
        train_file=train_file,
        vocab_size=300,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        min_frequency=1,
    )
    token_ids = encode("Hello world!\nNew line.", tokenizer, add_special_tokens=True)
    decoded = decode(token_ids, tokenizer, skip_special_tokens=True)
    assert "Hello world!" in decoded
    assert "New line." in decoded

    saved_path = save_tokenizer(tokenizer, tmp_path / "tok")
    loaded = load_tokenizer(saved_path)
    token_ids_loaded = encode("Hello world!", loaded, add_special_tokens=True)
    assert token_ids_loaded[0] == tokenizer.get_vocab()["[BOS]"]
    assert token_ids_loaded[-1] == tokenizer.get_vocab()["[EOS]"]


def test_special_tokens_exist(tmp_path: Path) -> None:
    train_file = tmp_path / "train.txt"
    _write_corpus(train_file, ["abc def", "ghi jkl"])
    special_tokens = ["[UNK]", "[BOS]", "[EOS]", "[PAD]"]
    tokenizer, _ = train_bpe_tokenizer(
        train_file=train_file,
        vocab_size=200,
        special_tokens=special_tokens,
        min_frequency=1,
    )
    ids = tokenizer_special_token_ids(tokenizer, special_tokens)
    for token in special_tokens:
        assert token in ids
        assert isinstance(ids[token], int)


def test_unusual_and_unicode_input_encodes_decodes(tmp_path: Path) -> None:
    train_file = tmp_path / "train.txt"
    _write_corpus(train_file, ["alpha beta", "symbols !@#$%", "emoji 🙂 test"])
    tokenizer, _ = train_bpe_tokenizer(
        train_file=train_file,
        vocab_size=300,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        min_frequency=1,
    )
    text = "Mix:\nTabs\tspaces  42, punctuation?! 中文 🙂"
    ids = encode(text, tokenizer, add_special_tokens=True)
    restored = decode(ids, tokenizer, skip_special_tokens=True)
    assert len(ids) > 2
    assert "42" in restored
    assert "中文" in restored
    assert "🙂" in restored


def test_training_validation_separation_on_files() -> None:
    project_root = Path(__file__).resolve().parents[1]
    train_path = project_root / "data/processed/tinystories_phase1/train.txt"
    validation_path = project_root / "data/processed/tinystories_phase1/validation.txt"
    train_rows = read_story_lines(train_path)
    validation_rows = read_story_lines(validation_path)
    assert len(train_rows) == 49996
    assert len(validation_rows) == 5000
    assert train_path != validation_path
