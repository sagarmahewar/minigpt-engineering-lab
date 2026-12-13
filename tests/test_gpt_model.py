from __future__ import annotations

import torch

from src.model.gpt_model import GPTLanguageModel
from src.model.model_config import GPTModelConfig


def _config(tie_weights: bool = True) -> GPTModelConfig:
    return GPTModelConfig(
        vocab_size=4000,
        max_context_length=256,
        embedding_dim=128,
        num_heads=4,
        num_layers=4,
        ffw_expansion=4,
        dropout=0.1,
        activation="gelu",
        tie_weights=tie_weights,
    )


def test_gpt_model_output_shape_and_finite_logits() -> None:
    cfg = _config()
    model = GPTLanguageModel(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    logits = model(input_ids)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(logits).all().item()


def test_invalid_model_configuration_rejected() -> None:
    try:
        GPTModelConfig(
            vocab_size=4000,
            max_context_length=256,
            embedding_dim=130,
            num_heads=4,
            num_layers=2,
            ffw_expansion=4,
            dropout=0.1,
            activation="gelu",
            tie_weights=True,
        )
        assert False, "Expected ValueError for embedding_dim not divisible by num_heads"
    except ValueError as exc:
        assert "divisible" in str(exc)


def test_weight_tying_enabled() -> None:
    cfg = _config(tie_weights=True)
    model = GPTLanguageModel(cfg)
    assert model.lm_head.weight.data_ptr() == model.embeddings.token_embedding.weight.data_ptr()


def test_weight_tying_can_be_disabled() -> None:
    cfg = _config(tie_weights=False)
    model = GPTLanguageModel(cfg)
    assert model.lm_head.weight.data_ptr() != model.embeddings.token_embedding.weight.data_ptr()
