from __future__ import annotations

import torch
from torch import nn

from src.model.attention import CausalSelfAttention
from src.model.feed_forward import FeedForwardNetwork
from src.model.model_config import GPTModelConfig


class TransformerBlock(nn.Module):
    """Pre-LayerNorm GPT block: LN -> Attention -> Residual, LN -> MLP -> Residual."""

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForwardNetwork(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln_1(x))
        x = x + self.feed_forward(self.ln_2(x))
        return x
