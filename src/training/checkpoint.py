from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


def build_checkpoint_payload(
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    training_config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Create a serializable checkpoint payload for saving training progress."""

    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_loss": best_validation_loss,
        "training_config": training_config,
        "random_seed": random_seed,
    }


def save_checkpoint(payload: dict[str, Any], checkpoint_path: str | Path) -> None:
    """Persist checkpoint payload to disk."""

    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load checkpoint and restore model/optimizer states.

    Returns the full payload for caller-controlled resume logic.
    """

    payload = torch.load(Path(checkpoint_path), map_location=map_location)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


def latest_checkpoint_path(checkpoint_dir: str | Path) -> Path:
    """Return conventional 'latest checkpoint' path."""

    return Path(checkpoint_dir) / "latest.pt"


def best_checkpoint_path(checkpoint_dir: str | Path) -> Path:
    """Return conventional 'best validation checkpoint' path."""

    return Path(checkpoint_dir) / "best.pt"
