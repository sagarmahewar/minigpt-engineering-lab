from __future__ import annotations

import torch
from torch import nn

from src.model.model_config import GPTModelConfig


class FeedForwardNetwork(nn.Module):
    """Two-layer MLP with GELU used inside each transformer block."""

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        hidden_dim = config.embedding_dim * config.ffw_expansion
        self.net = nn.Sequential(
            nn.Linear(config.embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, sequence_length, embedding_dim]
        return self.net(x)
