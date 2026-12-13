from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any


def perplexity_from_loss(loss_value: float) -> float:
    """Convert cross-entropy loss into perplexity.

    Perplexity is an uncertainty measure for next-token prediction.
    Lower values indicate more confident/correct predictions on the same
    dataset and tokenization.
    """

    # Perplexity is defined as exp(cross_entropy_loss).
    # We keep this exact to avoid reporting inconsistencies.
    return float(math.exp(loss_value))


def now_seconds() -> float:
    """High-resolution timer helper."""

    return time.perf_counter()


def save_json(data: dict[str, Any], output_path: str | Path) -> None:
    """Write JSON file with indentation for experiment reports."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


class JsonlMetricLogger:
    """Append training/validation metric events to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, payload: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
