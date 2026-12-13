from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.data.language_model_dataset import StoryLanguageModelingDataset
from src.model.gpt_model import GPTLanguageModel
from src.model.model_config import GPTModelConfig
from src.training.checkpoint import (
    best_checkpoint_path,
    build_checkpoint_payload,
    latest_checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from src.training.metrics import JsonlMetricLogger, now_seconds, perplexity_from_loss, save_json


@dataclass(frozen=True)
class TrainingConfig:
    """Container for Phase 4 training settings."""

    model_config_path: str
    train_npz_path: str
    validation_npz_path: str
    checkpoint_dir: str
    metrics_dir: str
    context_length: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    num_epochs: int
    random_seed: int
    validate_every_steps: int
    save_every_steps: int
    max_validation_batches: int | None
    max_train_steps_per_epoch: int | None
    num_workers: int
    label_ignore_index: int
    use_mps_if_available: bool
    run_smoke_test: bool

    @classmethod
    def from_json_file(cls, path: str | Path) -> "TrainingConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_config_path": self.model_config_path,
            "train_npz_path": self.train_npz_path,
            "validation_npz_path": self.validation_npz_path,
            "checkpoint_dir": self.checkpoint_dir,
            "metrics_dir": self.metrics_dir,
            "context_length": self.context_length,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "gradient_clip_norm": self.gradient_clip_norm,
            "num_epochs": self.num_epochs,
            "random_seed": self.random_seed,
            "validate_every_steps": self.validate_every_steps,
            "save_every_steps": self.save_every_steps,
            "max_validation_batches": self.max_validation_batches,
            "max_train_steps_per_epoch": self.max_train_steps_per_epoch,
            "num_workers": self.num_workers,
            "label_ignore_index": self.label_ignore_index,
            "use_mps_if_available": self.use_mps_if_available,
            "run_smoke_test": self.run_smoke_test,
        }


def set_random_seed(seed: int) -> None:
    """Set Python/NumPy/PyTorch seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(use_mps_if_available: bool) -> torch.device:
    """Choose MPS on Apple Silicon when requested and available."""

    if use_mps_if_available and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_datasets(config: TrainingConfig, pad_token_id: int) -> tuple[StoryLanguageModelingDataset, StoryLanguageModelingDataset]:
    """Instantiate train/validation datasets from NPZ files."""

    train_dataset = StoryLanguageModelingDataset(
        npz_path=config.train_npz_path,
        context_length=config.context_length,
        pad_token_id=pad_token_id,
        label_ignore_index=config.label_ignore_index,
    )
    validation_dataset = StoryLanguageModelingDataset(
        npz_path=config.validation_npz_path,
        context_length=config.context_length,
        pad_token_id=pad_token_id,
        label_ignore_index=config.label_ignore_index,
    )
    return train_dataset, validation_dataset


def create_dataloaders(
    train_dataset: StoryLanguageModelingDataset,
    validation_dataset: StoryLanguageModelingDataset,
    config: TrainingConfig,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders."""

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    return train_loader, validation_loader


def compute_next_token_loss(logits: torch.Tensor, target_ids: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Compute cross-entropy loss for next-token prediction.

    Args:
      logits: [batch_size, sequence_length, vocab_size]
      target_ids: [batch_size, sequence_length]
    """

    batch_size, sequence_length, vocab_size = logits.shape
    flat_logits = logits.view(batch_size * sequence_length, vocab_size)
    flat_targets = target_ids.view(batch_size * sequence_length)
    return F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index)


def evaluate(
    model: nn.Module,
    validation_loader: DataLoader,
    device: torch.device,
    ignore_index: int,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run validation pass without gradient updates."""

    model.eval()
    losses: list[float] = []
    total_tokens = 0
    start = now_seconds()
    with torch.no_grad():
        for batch_index, batch in enumerate(validation_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            logits = model(input_ids)
            loss = compute_next_token_loss(logits, target_ids, ignore_index=ignore_index)
            losses.append(float(loss.item()))
            total_tokens += int((target_ids != ignore_index).sum().item())

    duration = now_seconds() - start
    mean_loss = float(np.mean(losses))
    return {
        "validation_loss": mean_loss,
        "validation_perplexity": perplexity_from_loss(mean_loss),
        "validation_tokens": float(total_tokens),
        "validation_duration_seconds": float(duration),
        "validation_tokens_per_second": float(total_tokens / max(duration, 1e-8)),
    }


def run_smoke_test(
    model_config: GPTModelConfig,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, Any]:
    """Run quick correctness checks before full training.

    Checks:
      1. finite loss
      2. gradients exist
      3. weights change after optimizer step
      4. validation runs under no_grad
      5. checkpoint save/load works
    """

    model = GPTLanguageModel(model_config).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    model.train()
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"].to(device)
    target_ids = batch["target_ids"].to(device)
    logits = model(input_ids)
    loss = compute_next_token_loss(logits, target_ids, ignore_index=config.label_ignore_index)
    if not torch.isfinite(loss):
        raise RuntimeError("Smoke test failed: loss is not finite.")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_exists = any(parameter.grad is not None for parameter in model.parameters())
    if not grad_exists:
        raise RuntimeError("Smoke test failed: no gradients found after backward pass.")

    # Verify at least one parameter changes after an optimizer step.
    tracked_param = next(model.parameters())
    before = tracked_param.detach().clone()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.gradient_clip_norm)
    optimizer.step()
    changed = not torch.allclose(before, tracked_param.detach(), atol=0.0, rtol=0.0)
    if not changed:
        raise RuntimeError("Smoke test failed: model weights did not change after optimizer step.")

    validation_metrics = evaluate(
        model=model,
        validation_loader=validation_loader,
        device=device,
        ignore_index=config.label_ignore_index,
        max_batches=2,
    )

    tmp_checkpoint = Path(config.checkpoint_dir) / "smoke_test.pt"
    payload = build_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=1,
        best_validation_loss=validation_metrics["validation_loss"],
        training_config=config.to_dict(),
        random_seed=config.random_seed,
    )
    save_checkpoint(payload, tmp_checkpoint)
    _ = load_checkpoint(tmp_checkpoint, model=model, optimizer=optimizer, map_location=device)

    return {
        "smoke_loss": float(loss.item()),
        "weights_changed_after_step": changed,
        "validation_loss_sample": validation_metrics["validation_loss"],
        "checkpoint_path": str(tmp_checkpoint),
    }


def train(
    config: TrainingConfig,
    resume_checkpoint_path: str | None = None,
    resume_from_latest: bool = False,
) -> dict[str, Any]:
    """Run full next-token training for configured epochs."""

    project_root = Path(__file__).resolve().parents[2]
    model_config = GPTModelConfig.from_json_file(project_root / config.model_config_path)
    if model_config.max_context_length != config.context_length:
        raise ValueError(
            "phase4 context_length must match model max_context_length. "
            f"Got training={config.context_length}, model={model_config.max_context_length}"
        )

    set_random_seed(config.random_seed)
    device = select_device(config.use_mps_if_available)

    # Known tokenizer special token IDs from Phase 2 baseline.
    pad_token_id = 3
    train_dataset, validation_dataset = create_datasets(config, pad_token_id=pad_token_id)
    train_loader, validation_loader = create_dataloaders(train_dataset, validation_dataset, config)

    if config.run_smoke_test:
        smoke_report = run_smoke_test(
            model_config=model_config,
            train_loader=train_loader,
            validation_loader=validation_loader,
            device=device,
            config=config,
        )
    else:
        smoke_report = {"skipped": True}

    model = GPTLanguageModel(model_config).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    checkpoint_dir = project_root / config.checkpoint_dir
    metrics_dir = project_root / config.metrics_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_logger = JsonlMetricLogger(metrics_dir / "training_metrics.jsonl")

    start_epoch = 0
    global_step = 0
    best_validation_loss = float("inf")

    candidate_resume_path: Path | None = None
    if resume_checkpoint_path:
        candidate_resume_path = Path(resume_checkpoint_path)
        if not candidate_resume_path.is_absolute():
            candidate_resume_path = project_root / candidate_resume_path
    elif resume_from_latest:
        candidate_resume_path = latest_checkpoint_path(checkpoint_dir)

    if candidate_resume_path is not None and candidate_resume_path.exists():
        payload = load_checkpoint(candidate_resume_path, model=model, optimizer=optimizer, map_location=device)
        start_epoch = int(payload["epoch"])
        global_step = int(payload["global_step"])
        best_validation_loss = float(payload["best_validation_loss"])

    # If checkpoint already reached configured epoch target, do not overwrite
    # prior experiment summaries with empty "no-op" training results.
    if start_epoch >= config.num_epochs:
        return {
            "status": "already_complete",
            "message": (
                f"Checkpoint is already at epoch {start_epoch}, which meets/exceeds "
                f"configured num_epochs={config.num_epochs}."
            ),
            "device": str(device),
            "global_steps": global_step,
            "epochs_completed": start_epoch,
            "checkpoints": {
                "latest": str(latest_checkpoint_path(checkpoint_dir)),
                "best": str(best_checkpoint_path(checkpoint_dir)),
            },
        }

    total_training_tokens = 0
    train_losses: list[float] = []
    validation_events: list[dict[str, Any]] = []
    epoch_summaries: list[dict[str, Any]] = []
    training_start = now_seconds()
    peak_memory_mb: float | None = None

    for epoch_index in range(start_epoch, config.num_epochs):
        model.train()
        epoch_start = now_seconds()
        epoch_losses: list[float] = []
        epoch_tokens = 0

        for batch_index, batch in enumerate(train_loader):
            if config.max_train_steps_per_epoch is not None and batch_index >= config.max_train_steps_per_epoch:
                break

            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            logits = model(input_ids)
            loss = compute_next_token_loss(logits, target_ids, ignore_index=config.label_ignore_index)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Encountered non-finite loss at global_step={global_step}.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.gradient_clip_norm).item()
            )
            optimizer.step()

            step_tokens = int((target_ids != config.label_ignore_index).sum().item())
            total_training_tokens += step_tokens
            epoch_tokens += step_tokens
            global_step += 1
            loss_value = float(loss.item())
            epoch_losses.append(loss_value)
            train_losses.append(loss_value)

            if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
                current_memory_mb = float(torch.mps.current_allocated_memory() / (1024 * 1024))
                peak_memory_mb = (
                    current_memory_mb if peak_memory_mb is None else max(peak_memory_mb, current_memory_mb)
                )

            metrics_logger.log(
                {
                    "event": "train_step",
                    "epoch": epoch_index + 1,
                    "global_step": global_step,
                    "loss": loss_value,
                    "perplexity": perplexity_from_loss(loss_value),
                    "tokens": step_tokens,
                    "learning_rate": config.learning_rate,
                    "gradient_norm": grad_norm,
                }
            )

            should_validate = global_step % config.validate_every_steps == 0
            if should_validate:
                validation_metrics = evaluate(
                    model=model,
                    validation_loader=validation_loader,
                    device=device,
                    ignore_index=config.label_ignore_index,
                    max_batches=config.max_validation_batches,
                )
                validation_metrics["epoch"] = epoch_index + 1
                validation_metrics["global_step"] = global_step
                validation_events.append(validation_metrics)
                metrics_logger.log({"event": "validation", **validation_metrics})
                model.train()

                if validation_metrics["validation_loss"] < best_validation_loss:
                    best_validation_loss = validation_metrics["validation_loss"]
                    best_payload = build_checkpoint_payload(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch_index + 1,
                        global_step=global_step,
                        best_validation_loss=best_validation_loss,
                        training_config=config.to_dict(),
                        random_seed=config.random_seed,
                    )
                    save_checkpoint(best_payload, best_checkpoint_path(checkpoint_dir))

            if global_step % config.save_every_steps == 0:
                latest_payload = build_checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch_index + 1,
                    global_step=global_step,
                    best_validation_loss=best_validation_loss,
                    training_config=config.to_dict(),
                    random_seed=config.random_seed,
                )
                save_checkpoint(latest_payload, latest_checkpoint_path(checkpoint_dir))

        # End-of-epoch validation for stable epoch-level tracking.
        validation_metrics = evaluate(
            model=model,
            validation_loader=validation_loader,
            device=device,
            ignore_index=config.label_ignore_index,
            max_batches=config.max_validation_batches,
        )
        validation_metrics["epoch"] = epoch_index + 1
        validation_metrics["global_step"] = global_step
        validation_events.append(validation_metrics)
        metrics_logger.log({"event": "validation", **validation_metrics})

        if validation_metrics["validation_loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["validation_loss"]
            best_payload = build_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch_index + 1,
                global_step=global_step,
                best_validation_loss=best_validation_loss,
                training_config=config.to_dict(),
                random_seed=config.random_seed,
            )
            save_checkpoint(best_payload, best_checkpoint_path(checkpoint_dir))

        epoch_duration = now_seconds() - epoch_start
        epoch_summary = {
            "epoch": epoch_index + 1,
            "train_loss_mean": float(np.mean(epoch_losses)),
            "train_perplexity_mean": perplexity_from_loss(float(np.mean(epoch_losses))),
            "train_tokens": float(epoch_tokens),
            "epoch_duration_seconds": float(epoch_duration),
            "train_tokens_per_second": float(epoch_tokens / max(epoch_duration, 1e-8)),
            "validation_loss": validation_metrics["validation_loss"],
            "validation_perplexity": validation_metrics["validation_perplexity"],
        }
        epoch_summaries.append(epoch_summary)
        metrics_logger.log({"event": "epoch_summary", **epoch_summary})

        latest_payload = build_checkpoint_payload(
            model=model,
            optimizer=optimizer,
            epoch=epoch_index + 1,
            global_step=global_step,
            best_validation_loss=best_validation_loss,
            training_config=config.to_dict(),
            random_seed=config.random_seed,
        )
        save_checkpoint(latest_payload, latest_checkpoint_path(checkpoint_dir))

    training_duration = now_seconds() - training_start
    final_report = {
        "device": str(device),
        "random_seed": config.random_seed,
        "train_dataset": train_dataset.describe(),
        "validation_dataset": validation_dataset.describe(),
        "global_steps": global_step,
        "epochs_completed": config.num_epochs,
        "total_training_tokens": float(total_training_tokens),
        "training_duration_seconds": float(training_duration),
        "training_tokens_per_second": float(total_training_tokens / max(training_duration, 1e-8)),
        "initial_train_loss": float(train_losses[0]) if train_losses else None,
        "final_train_loss": float(train_losses[-1]) if train_losses else None,
        "initial_train_perplexity": perplexity_from_loss(float(train_losses[0])) if train_losses else None,
        "final_train_perplexity": perplexity_from_loss(float(train_losses[-1])) if train_losses else None,
        "initial_validation_loss": validation_events[0]["validation_loss"] if validation_events else None,
        "final_validation_loss": validation_events[-1]["validation_loss"] if validation_events else None,
        "initial_validation_perplexity": (
            validation_events[0]["validation_perplexity"] if validation_events else None
        ),
        "final_validation_perplexity": (
            validation_events[-1]["validation_perplexity"] if validation_events else None
        ),
        "best_validation_loss": float(best_validation_loss),
        "checkpoints": {
            "latest": str(latest_checkpoint_path(checkpoint_dir)),
            "best": str(best_checkpoint_path(checkpoint_dir)),
        },
        "peak_memory_mb_if_available": peak_memory_mb,
        "epoch_summaries": epoch_summaries,
        "validation_events": validation_events,
        "smoke_test_report": smoke_report,
    }
    save_json(final_report, metrics_dir / "training_summary.json")
    return final_report
