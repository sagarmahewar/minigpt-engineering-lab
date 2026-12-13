from __future__ import annotations

import torch
from torch import nn

from src.model.model_config import GPTModelConfig


class TokenAndPositionEmbedding(nn.Module):
    """Build input representations for GPT.

    Steps:
    1. Convert token IDs to learned token vectors.
    2. Add learned positional vectors so order information is available.
    3. Apply dropout.
    """

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        self.max_context_length = config.max_context_length
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.max_context_length, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return combined token + position embeddings.

        Args:
            input_ids: Tensor[batch_size, sequence_length] with token IDs.
        Returns:
            Tensor[batch_size, sequence_length, embedding_dim].
        """
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_context_length:
            raise ValueError(
                f"sequence_length={sequence_length} exceeds max_context_length={self.max_context_length}"
            )

        # Convert each token ID into a learned vector.
        token_emb = self.token_embedding(input_ids)  # [batch_size, sequence_length, embedding_dim]
        # Build positional indices [0..T-1] and map them to learned vectors.
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)  # [1, sequence_length, embedding_dim]
        # Broadcasting adds the same position vectors across every batch item.
        x = token_emb + pos_emb
        return self.dropout(x)
