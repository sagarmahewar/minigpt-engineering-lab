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
    """Parse CLI arguments for single-prompt and interactive generation."""

    parser = argparse.ArgumentParser(description="Generate text using trained MiniGPT checkpoint.")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt text for one-shot generation.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive prompt loop.")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="checkpoints/phase4/best.pt",
        help="Path to model checkpoint.",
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
        help="Path to tokenizer.json.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum number of generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (>0).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling limit. Use 0 to disable.")
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override: cpu or mps.")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print generated text incrementally as tokens are produced.",
    )
    return parser.parse_args()


def set_seed(seed: int | None) -> None:
    """Set random seeds for deterministic sampling behavior when requested."""

    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _print_result(result: dict[str, object], device: str, checkpoint_path: str, tokenizer_path: str) -> None:
    print("\n--- Generation Result ---")
    print(f"Prompt: {result['prompt']}")
    print(f"Generated text: {result['generated_text_only']}")
    print(f"Full text: {result['full_text']}")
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


def _run_generation_for_prompt(
    prompt: str,
    model: torch.nn.Module,
    tokenizer,
    special_ids: dict[str, int],
    device: torch.device,
    args: argparse.Namespace,
    model_config: dict[str, object],
) -> dict[str, object]:
    strategy = "greedy" if args.greedy else "sampling"
    top_k = None if args.top_k == 0 else args.top_k

    if args.stream:
        print("\n[Streaming output]")
    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        strategy=strategy,
        device=device,
        context_length=int(model_config["max_context_length"]),
        eos_token_id=special_ids["[EOS]"],
        bos_token_id=special_ids["[BOS]"],
        stream_callback=(lambda delta: print(delta, end="", flush=True)) if args.stream else None,
    )
    if args.stream:
        print()
    return result


def main() -> None:
    args = parse_args()
    if not args.interactive and not args.prompt:
        raise ValueError("Provide --prompt for single run, or use --interactive mode.")

    set_seed(args.seed)
    model, device, _ = load_trained_model(
        model_config_path=PROJECT_ROOT / args.model_config_path,
        checkpoint_path=PROJECT_ROOT / args.checkpoint_path,
        requested_device=args.device,
    )
    tokenizer, special_ids = load_tokenizer_with_metadata(PROJECT_ROOT / args.tokenizer_path)
    model_config = json.loads((PROJECT_ROOT / args.model_config_path).read_text(encoding="utf-8"))

    if args.interactive:
        print("MiniGPT interactive mode. Type 'exit' to quit.")
        while True:
            prompt = input("\nPrompt> ").strip()
            if prompt.lower() in {"exit", "quit"}:
                print("Exiting interactive mode.")
                break
            if not prompt:
                print("Please enter a non-empty prompt.")
                continue
            result = _run_generation_for_prompt(
                prompt=prompt,
                model=model,
                tokenizer=tokenizer,
                special_ids=special_ids,
                device=device,
                args=args,
                model_config=model_config,
            )
            _print_result(
                result=result,
                device=str(device),
                checkpoint_path=str(PROJECT_ROOT / args.checkpoint_path),
                tokenizer_path=str(PROJECT_ROOT / args.tokenizer_path),
            )
    else:
        result = _run_generation_for_prompt(
            prompt=args.prompt,
            model=model,
            tokenizer=tokenizer,
            special_ids=special_ids,
            device=device,
            args=args,
            model_config=model_config,
        )
        _print_result(
            result=result,
            device=str(device),
            checkpoint_path=str(PROJECT_ROOT / args.checkpoint_path),
            tokenizer_path=str(PROJECT_ROOT / args.tokenizer_path),
        )


if __name__ == "__main__":
    main()
