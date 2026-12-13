from __future__ import annotations

import math

import torch
from torch import nn

from src.model.model_config import GPTModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention for decoder-only GPT blocks.

    Input shape:
      [batch_size, sequence_length, embedding_dim]
    Output shape:
      [batch_size, sequence_length, embedding_dim]
    """

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        # One projection computes Q, K, and V together for efficiency and clarity.
        self.qkv_projection = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.output_projection = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

        # Mask shape: [1, 1, max_context_length, max_context_length]
        causal_mask = torch.tril(torch.ones(config.max_context_length, config.max_context_length))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, config.max_context_length, config.max_context_length).bool(),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run causal self-attention.

        Shape flow:
          x: [B, T, C]
          qkv: [B, T, 3C]
          q/k/v: [B, H, T, D]
          attention scores: [B, H, T, T]
          context: [B, H, T, D] -> [B, T, C]
        where C = H * D.
        """
        batch_size, sequence_length, embedding_dim = x.shape
        if embedding_dim != self.embedding_dim:
            raise ValueError(f"Expected embedding_dim={self.embedding_dim}, got {embedding_dim}")

        qkv = self.qkv_projection(x)  # [batch_size, sequence_length, 3 * embedding_dim]
        query, key, value = qkv.chunk(3, dim=-1)

        # [batch_size, sequence_length, num_heads, head_dim] -> [batch_size, num_heads, sequence_length, head_dim]
        query = query.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

        # Each token's query compares against all keys: similarity matrix [T x T].
        # Scaling by sqrt(head_dim) keeps softmax numerically stable.
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # attention_scores shape: [batch_size, num_heads, sequence_length, sequence_length]

        mask = self.causal_mask[:, :, :sequence_length, :sequence_length]
        # Causal masking blocks future positions so token i cannot see tokens > i.
        attention_scores = attention_scores.masked_fill(~mask, float("-inf"))

        # Softmax converts similarity scores into normalized attention weights.
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        # Weighted sum over values gives context vectors per head.
        context = attention_weights @ value  # [batch_size, num_heads, sequence_length, head_dim]
        # Merge heads back to embedding_dim for the next block layer.
        context = context.transpose(1, 2).contiguous().view(batch_size, sequence_length, self.embedding_dim)

        output = self.output_projection(context)
        return self.residual_dropout(output)
