from __future__ import annotations

import torch
from torch import nn

from src.model.model_config import GPTModelConfig


class FeedForwardNetwork(nn.Module):
    """Position-wise MLP used after attention in each transformer block.

    Why this exists:
    - Attention mixes information across positions.
    - The feed-forward network adds non-linear feature transformation at each
      position independently.
    """

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        # Standard GPT pattern: expand to a larger hidden size, apply GELU,
        # then project back to embedding_dim.
        hidden_dim = config.embedding_dim * config.ffw_expansion
        self.net = nn.Sequential(
            nn.Linear(config.embedding_dim, hidden_dim),
            # GELU is a smooth activation commonly used in GPT variants.
            nn.GELU(),
            nn.Linear(hidden_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform features at each sequence position.

        Input/Output shape:
          [batch_size, sequence_length, embedding_dim]
        """
        return self.net(x)
