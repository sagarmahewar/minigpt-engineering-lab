from __future__ import annotations

from pathlib import Path

import torch

from src.model.gpt_model import GPTLanguageModel
from src.model.model_config import GPTModelConfig
from src.training.checkpoint import build_checkpoint_payload, load_checkpoint, save_checkpoint


def _config() -> GPTModelConfig:
    return GPTModelConfig(
        vocab_size=4000,
        max_context_length=256,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        ffw_expansion=4,
        dropout=0.1,
        activation="gelu",
        tie_weights=True,
    )


def test_checkpoint_save_and_load_round_trip(tmp_path: Path) -> None:
    model = GPTLanguageModel(_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    payload = build_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        epoch=2,
        global_step=123,
        best_validation_loss=1.5,
        training_config={"hello": "world"},
        random_seed=42,
    )
    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(payload, ckpt_path)
    restored = load_checkpoint(ckpt_path, model=model, optimizer=optimizer, map_location="cpu")
    assert restored["epoch"] == 2
    assert restored["global_step"] == 123
    assert restored["best_validation_loss"] == 1.5
