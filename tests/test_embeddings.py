from __future__ import annotations

import torch

from src.model.embeddings import TokenAndPositionEmbedding
from src.model.model_config import GPTModelConfig


def _config() -> GPTModelConfig:
    return GPTModelConfig(
        vocab_size=4000,
        max_context_length=256,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        ffw_expansion=4,
        dropout=0.1,
        activation="gelu",
        tie_weights=True,
    )


def test_token_and_position_embedding_output_shape() -> None:
    cfg = _config()
    module = TokenAndPositionEmbedding(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (3, 32), dtype=torch.long)
    output = module(input_ids)
    assert output.shape == (3, 32, cfg.embedding_dim)


def test_position_embedding_respects_context_length() -> None:
    cfg = _config()
    module = TokenAndPositionEmbedding(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (1, cfg.max_context_length + 1), dtype=torch.long)
    try:
        module(input_ids)
        assert False, "Expected ValueError for sequence longer than max_context_length"
    except ValueError as exc:
        assert "max_context_length" in str(exc)
