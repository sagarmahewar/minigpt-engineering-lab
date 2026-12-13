from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer.train_tokenizer import run_tokenizer_experiments


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for tokenizer experiment run."""
    parser = argparse.ArgumentParser(description="Train and compare Phase 2 BPE tokenizers.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase2_tokenizer_config.json",
        help="Path to Phase 2 tokenizer config.",
    )
    return parser.parse_args()


def main() -> None:
    """Run tokenizer experiments and print full comparison report JSON."""
    args = parse_args()
    report = run_tokenizer_experiments(args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
