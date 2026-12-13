from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from src.model.gpt_model import GPTLanguageModel
from src.model.model_config import GPTModelConfig


def select_inference_device(
    requested_device: str | None = None,
    use_mps_if_available: bool = True,
) -> torch.device:
    """Pick a device for inference.

    Priority:
    1. Explicit user request (`cpu` or `mps`)
    2. MPS when allowed and available
    3. CPU fallback
    """

    if requested_device is not None:
        normalized = requested_device.lower().strip()
        if normalized not in {"cpu", "mps"}:
            raise ValueError(f"Unsupported device '{requested_device}'. Use 'cpu' or 'mps'.")
        if normalized == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Device 'mps' was requested but MPS is not available on this machine.")
        return torch.device(normalized)

    if use_mps_if_available and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer_with_metadata(tokenizer_path: str | Path) -> tuple[Tokenizer, dict[str, int]]:
    """Load tokenizer and resolve required special-token IDs."""

    path = Path(tokenizer_path)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    tokenizer = Tokenizer.from_file(str(path))
    vocab = tokenizer.get_vocab()
    required = ["[UNK]", "[BOS]", "[EOS]", "[PAD]"]
    missing = [token for token in required if token not in vocab]
    if missing:
        raise ValueError(f"Tokenizer is missing required special tokens: {missing}")
    special_ids = {token: vocab[token] for token in required}
    return tokenizer, special_ids


def load_trained_model(
    model_config_path: str | Path,
    checkpoint_path: str | Path,
    requested_device: str | None = None,
) -> tuple[GPTLanguageModel, torch.device, dict[str, Any]]:
    """Load model config + trained checkpoint and return eval-ready model.

    This function never falls back to random weights: checkpoint loading
    failures raise explicit errors.
    """

    cfg_path = Path(model_config_path)
    ckpt_path = Path(checkpoint_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Model config not found: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model_config = GPTModelConfig.from_json_file(cfg_path)
    device = select_inference_device(requested_device=requested_device, use_mps_if_available=True)
    model = GPTLanguageModel(model_config).to(device)

    payload = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint format invalid: missing 'model_state_dict' in {ckpt_path}")

    # strict=True ensures architecture/checkpoint compatibility.
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, device, payload
