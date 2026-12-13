from __future__ import annotations

import torch

from src.model.attention import CausalSelfAttention
from src.model.model_config import GPTModelConfig


def _config(dropout: float = 0.1) -> GPTModelConfig:
    return GPTModelConfig(
        vocab_size=4000,
        max_context_length=64,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        ffw_expansion=4,
        dropout=dropout,
        activation="gelu",
        tie_weights=True,
    )


def test_attention_output_shape_and_heads() -> None:
    cfg = _config()
    module = CausalSelfAttention(cfg)
    x = torch.randn(2, 16, cfg.embedding_dim)
    y = module(x)
    assert y.shape == x.shape
    assert module.num_heads == cfg.num_heads
    assert module.head_dim == cfg.embedding_dim // cfg.num_heads


def test_causal_mask_blocks_future_information() -> None:
    cfg = _config(dropout=0.0)
    module = CausalSelfAttention(cfg)
    module.eval()

    x1 = torch.randn(1, 8, cfg.embedding_dim)
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn_like(x2[:, 6:, :]) * 5.0

    with torch.no_grad():
        y1 = module(x1)
        y2 = module(x2)

    # Positions [0..5] should not depend on positions [6..7] in causal attention.
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-6, rtol=1e-6)
