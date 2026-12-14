from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.generator import generate_text
from src.inference.model_loader import load_tokenizer_with_metadata, load_trained_model


def parse_args() -> argparse.Namespace:
    """Parse arguments for a simple one-command MiniGPT portfolio demo.

    This script intentionally exposes only a small, beginner-friendly subset of
    generation controls so a new developer can run an end-to-end demo quickly.
    """

    parser = argparse.ArgumentParser(description="MiniGPT portfolio demo: load checkpoint and generate text.")
    parser.add_argument("--prompt", required=True, help="Story prompt to continue.")
    parser.add_argument(
        "--mode",
        choices=["sampling", "greedy"],
        default="sampling",
        help="Decoding strategy for next-token selection.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (>0).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling filter.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for reproducible sampling.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override: cpu or mps.")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="checkpoints/phase4/best.pt",
        help="Path to trained checkpoint.",
    )
    parser.add_argument(
        "--model-config-path",
        type=str,
        default="configs/phase3_model_config.json",
        help="Path to model config JSON.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="artifacts/tokenizers/bpe_4k/tokenizer.json",
        help="Path to tokenizer JSON.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set deterministic seeds used by sampling mode."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    """Run a complete local demo: load checkpoint + tokenizer + generate text."""

    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be > 0")
    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0")

    set_seed(args.seed)

    checkpoint_path = PROJECT_ROOT / args.checkpoint_path
    tokenizer_path = PROJECT_ROOT / args.tokenizer_path
    model_config_path = PROJECT_ROOT / args.model_config_path

    model, device, _ = load_trained_model(
        model_config_path=model_config_path,
        checkpoint_path=checkpoint_path,
        requested_device=args.device,
    )
    tokenizer, special_ids = load_tokenizer_with_metadata(tokenizer_path)
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))

    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=(1.0 if args.mode == "greedy" else args.temperature),
        top_k=(None if args.mode == "greedy" else args.top_k),
        strategy=args.mode,
        device=device,
        context_length=int(model_config["max_context_length"]),
        eos_token_id=special_ids["[EOS]"],
        bos_token_id=special_ids["[BOS]"],
    )

    print("\n=== MiniGPT Portfolio Demo ===")
    print(f"Prompt: {result['prompt']}")
    print(f"Generated text: {result['generated_text_only']}")
    print(f"Strategy: {result['strategy']}")
    print(f"Temperature: {result['temperature']}")
    print(f"Top-k: {result['top_k']}")
    print(f"Generated tokens: {result['generated_token_count']}")
    print(f"Stopped on EOS: {result['stopped_on_eos']}")
    print(f"Duration (s): {result['duration_seconds']:.4f}")
    print(f"Tokens/sec: {result['tokens_per_second']:.4f}" if result["tokens_per_second"] else "Tokens/sec: n/a")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Tokenizer: {tokenizer_path}")


if __name__ == "__main__":
    main()

