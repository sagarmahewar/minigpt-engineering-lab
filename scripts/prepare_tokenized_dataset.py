from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer.prepare_tokenized_dataset import prepare_tokenized_dataset


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for tokenized dataset export."""
    parser = argparse.ArgumentParser(
        description="Tokenize train/validation corpus using selected Phase 2 tokenizer."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase2_tokenizer_config.json",
        help="Path to Phase 2 tokenizer config.",
    )
    return parser.parse_args()


def main() -> None:
    """Tokenize train/validation files and print dataset report JSON."""
    args = parse_args()
    report = prepare_tokenized_dataset(args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
