from __future__ import annotations

import torch
from torch import nn

from src.model.model_config import GPTModelConfig


class TokenAndPositionEmbedding(nn.Module):
    """Maps token IDs to embeddings and adds learned positional embeddings."""

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        self.max_context_length = config.max_context_length
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.max_context_length, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [batch_size, sequence_length]
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_context_length:
            raise ValueError(
                f"sequence_length={sequence_length} exceeds max_context_length={self.max_context_length}"
            )

        token_emb = self.token_embedding(input_ids)  # [batch_size, sequence_length, embedding_dim]
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)  # [1, sequence_length, embedding_dim]
        x = token_emb + pos_emb
        return self.dropout(x)
