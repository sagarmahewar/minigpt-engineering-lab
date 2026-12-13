from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPTModelConfig:
    vocab_size: int
    max_context_length: int
    embedding_dim: int
    num_heads: int
    num_layers: int
    ffw_expansion: int = 4
    dropout: float = 0.1
    activation: str = "gelu"
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if self.max_context_length <= 0:
            raise ValueError("max_context_length must be > 0")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be > 0")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if self.ffw_expansion <= 0:
            raise ValueError("ffw_expansion must be > 0")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0)")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.activation.lower() != "gelu":
            raise ValueError("Only GELU activation is supported in Phase 3.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GPTModelConfig":
        return cls(**data)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "GPTModelConfig":
        cfg_path = Path(path)
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "max_context_length": self.max_context_length,
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "ffw_expansion": self.ffw_expansion,
            "dropout": self.dropout,
            "activation": self.activation,
            "tie_weights": self.tie_weights,
        }
