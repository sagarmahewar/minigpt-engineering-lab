from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import TrainingConfig, train


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 4 model training."""

    parser = argparse.ArgumentParser(description="Train MiniGPT from scratch with next-token prediction.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase4_training_config.json",
        help="Path to Phase 4 training config JSON.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    parser.add_argument(
        "--resume-from-latest",
        action="store_true",
        help="Resume from checkpoints/phase4/latest.pt if present.",
    )
    return parser.parse_args()


def main() -> None:
    """Launch training run and print machine-readable summary."""

    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    config = TrainingConfig.from_json_file(config_path)
    summary = train(
        config=config,
        resume_checkpoint_path=args.resume_checkpoint,
        resume_from_latest=args.resume_from_latest,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
