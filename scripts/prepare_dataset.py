from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_prep import prepare_dataset


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 1 dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare TinyStories train/validation text files.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase1_data_config.json",
        help="Path to Phase 1 dataset config JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Run end-to-end Phase 1 dataset preparation and print metadata JSON."""
    args = parse_args()
    metadata = prepare_dataset(args.config)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
