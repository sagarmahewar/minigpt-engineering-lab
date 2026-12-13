from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    """Print the latest phase-4 training summary in a compact form."""

    summary_path = PROJECT_ROOT / "experiments/phase4/training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found: {summary_path}")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    compact = {
        "device": payload.get("device"),
        "epochs_completed": payload.get("epochs_completed"),
        "global_steps": payload.get("global_steps"),
        "initial_train_loss": payload.get("initial_train_loss"),
        "final_train_loss": payload.get("final_train_loss"),
        "initial_validation_loss": payload.get("initial_validation_loss"),
        "final_validation_loss": payload.get("final_validation_loss"),
        "best_validation_loss": payload.get("best_validation_loss"),
        "training_duration_seconds": payload.get("training_duration_seconds"),
        "training_tokens_per_second": payload.get("training_tokens_per_second"),
        "checkpoints": payload.get("checkpoints"),
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
