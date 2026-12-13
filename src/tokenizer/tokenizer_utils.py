from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer


def build_bytelevel_bpe_tokenizer(unk_token: str = "[UNK]") -> Tokenizer:
    """Create a ByteLevel BPE tokenizer skeleton.

    Why ByteLevel:
    - Robust to punctuation/whitespace/newlines
    - Can represent unseen text at byte level
    """
    tokenizer = Tokenizer(BPE(unk_token=unk_token))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def set_special_token_processing(tokenizer: Tokenizer, bos_token: str, eos_token: str) -> None:
    """Wrap each encoded story as: [BOS] tokens... [EOS]."""
    vocab = tokenizer.get_vocab()
    if bos_token not in vocab or eos_token not in vocab:
        raise ValueError(f"Missing BOS/EOS tokens in vocab: {bos_token}, {eos_token}")
    tokenizer.post_processor = TemplateProcessing(
        single=f"{bos_token} $A {eos_token}",
        special_tokens=[(bos_token, vocab[bos_token]), (eos_token, vocab[eos_token])],
    )


def train_bpe_tokenizer(
    train_file: Path,
    vocab_size: int,
    special_tokens: list[str],
    min_frequency: int,
) -> tuple[Tokenizer, float]:
    """Train a BPE tokenizer on the training corpus only.

    Returns:
      (trained_tokenizer, training_time_seconds)
    """
    tokenizer = build_bytelevel_bpe_tokenizer(unk_token=special_tokens[0])
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        # Ensure byte coverage even for rare characters/unicode combinations.
        initial_alphabet=ByteLevel.alphabet(),
    )
    start = time.perf_counter()
    tokenizer.train(files=[str(train_file)], trainer=trainer)
    training_time_seconds = time.perf_counter() - start
    set_special_token_processing(tokenizer, bos_token="[BOS]", eos_token="[EOS]")
    return tokenizer, training_time_seconds


def save_tokenizer(tokenizer: Tokenizer, output_dir: Path) -> Path:
    """Persist tokenizer to tokenizer.json and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    return tokenizer_path


def load_tokenizer(tokenizer_path: Path) -> Tokenizer:
    """Load tokenizer from tokenizer.json."""
    return Tokenizer.from_file(str(tokenizer_path))


def encode(text: str, tokenizer: Tokenizer, add_special_tokens: bool = True) -> list[int]:
    """Convert input text to token IDs."""
    return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def decode(token_ids: list[int], tokenizer: Tokenizer, skip_special_tokens: bool = True) -> str:
    """Convert token IDs back to text."""
    return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def read_story_lines(path: Path) -> list[str]:
    """Read one-story-per-line corpus file into memory."""
    return path.read_text(encoding="utf-8").splitlines()


def compute_tokenization_stats(
    stories: list[str], tokenizer: Tokenizer, add_special_tokens: bool = True
) -> dict[str, float | int]:
    """Compute practical compression metrics for a list of stories.

    char_to_token_ratio is a quick measure of tokenization compression:
      higher ratio => fewer tokens for same character count.
    """
    if not stories:
        raise ValueError("No stories provided for tokenization stats.")
    token_counts = [len(encode(story, tokenizer, add_special_tokens=add_special_tokens)) for story in stories]
    char_counts = [len(story) for story in stories]
    total_tokens = sum(token_counts)
    total_chars = sum(char_counts)
    return {
        "stories_count": len(stories),
        "total_tokens": total_tokens,
        "avg_tokens_per_story": float(mean(token_counts)),
        "min_tokens_per_story": min(token_counts),
        "max_tokens_per_story": max(token_counts),
        "char_to_token_ratio": float(total_chars / total_tokens) if total_tokens else 0.0,
    }


def tokenizer_special_token_ids(tokenizer: Tokenizer, special_tokens: list[str]) -> dict[str, int]:
    """Return IDs for required special tokens and fail fast if missing."""
    vocab = tokenizer.get_vocab()
    missing = [token for token in special_tokens if token not in vocab]
    if missing:
        raise ValueError(f"Tokenizer missing expected special tokens: {missing}")
    return {token: vocab[token] for token in special_tokens}


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write JSON with UTF-8 and indentation for easy inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
