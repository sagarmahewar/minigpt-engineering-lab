from __future__ import annotations

import torch
from torch import nn

from src.model.embeddings import TokenAndPositionEmbedding
from src.model.model_config import GPTModelConfig
from src.model.transformer_block import TransformerBlock


class GPTLanguageModel(nn.Module):
    """Small decoder-only GPT model for next-token language modeling.

    Input:
      token IDs with shape [batch_size, sequence_length]
    Output:
      logits with shape [batch_size, sequence_length, vocab_size]
    """

    def __init__(self, config: GPTModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = TokenAndPositionEmbedding(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_layer_norm = nn.LayerNorm(config.embedding_dim)
        # LM head maps hidden states to vocabulary logits for each position.
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

        if config.tie_weights:
            # Weight tying: output projection uses the same matrix as token embedding.
            # This reduces parameter count and often improves language-model quality.
            self.lm_head.weight = self.embeddings.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the GPT forward pass and return next-token logits."""
        # input_ids: [batch_size, sequence_length]
        x = self.embeddings(input_ids)  # [batch_size, sequence_length, embedding_dim]
        for block in self.blocks:
            x = block(x)
        # Final normalization stabilizes hidden-state distribution before logits.
        x = self.final_layer_norm(x)
        # Output logits are unnormalized scores over full vocabulary at each position.
        logits = self.lm_head(x)  # [batch_size, sequence_length, vocab_size]
        return logits


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_parameters, trainable_parameters) for reporting."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable
