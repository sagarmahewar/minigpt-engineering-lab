from __future__ import annotations

import torch

from src.model.model_config import GPTModelConfig
from src.model.transformer_block import TransformerBlock


def _config() -> GPTModelConfig:
    return GPTModelConfig(
        vocab_size=4000,
        max_context_length=128,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        ffw_expansion=4,
        dropout=0.1,
        activation="gelu",
        tie_weights=True,
    )


def test_transformer_block_output_shape() -> None:
    cfg = _config()
    block = TransformerBlock(cfg)
    x = torch.randn(4, 20, cfg.embedding_dim)
    y = block(x)
    assert y.shape == x.shape
