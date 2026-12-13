from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.gpt_model import GPTLanguageModel, count_parameters
from src.model.model_config import GPTModelConfig


def select_device() -> torch.device:
    """Prefer Apple MPS when available, otherwise fall back to CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    """Run a no-training forward pass to validate architecture wiring."""
    config_path = PROJECT_ROOT / "configs/phase3_model_config.json"
    config = GPTModelConfig.from_json_file(config_path)
    device = select_device()

    model = GPTLanguageModel(config).to(device)
    model.eval()

    batch_size = 2
    sequence_length = 32
    # Synthetic token IDs are enough for architecture shape checks in Phase 3.
    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, sequence_length),
        device=device,
        dtype=torch.long,
    )

    with torch.no_grad():
        logits = model(input_ids)

    total_params, trainable_params = count_parameters(model)
    result = {
        "config": config.to_dict(),
        "device": str(device),
        "input_shape": list(input_ids.shape),
        "output_shape": list(logits.shape),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "logits_are_finite": bool(torch.isfinite(logits).all().item()),
        "weights_tied": bool(model.lm_head.weight.data_ptr() == model.embeddings.token_embedding.weight.data_ptr()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
