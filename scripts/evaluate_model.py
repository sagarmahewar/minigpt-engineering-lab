from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.quality_metrics import (
    aggregate_quality_metrics,
    compute_generation_quality_metrics,
    generated_token_ids_from_result,
)
from src.inference.generator import generate_text
from src.inference.model_loader import load_tokenizer_with_metadata, load_trained_model
from src.training.trainer import TrainingConfig, create_dataloaders, create_datasets, evaluate


FIXED_PROMPTS = [
    "Once upon a time, there was a little cat",
    "A young boy went into the forest",
    "One sunny morning, a little girl discovered",
    "The rabbit was afraid of the dark because",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Phase 6 evaluation script."""

    parser = argparse.ArgumentParser(description="Evaluate MiniGPT quality and generation behavior.")
    parser.add_argument(
        "--training-config-path",
        type=str,
        default="configs/phase4_training_config.json",
        help="Path to Phase 4 training config JSON.",
    )
    parser.add_argument(
        "--model-config-path",
        type=str,
        default="configs/phase3_model_config.json",
        help="Path to model config JSON.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="checkpoints/phase4/best.pt",
        help="Path to evaluation checkpoint.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="artifacts/tokenizers/bpe_4k/tokenizer.json",
        help="Path to tokenizer.json.",
    )
    parser.add_argument("--device", type=str, default=None, help="Optional device override: cpu or mps.")
    parser.add_argument("--max-new-tokens-greedy", type=int, default=80)
    parser.add_argument("--max-new-tokens-sampling", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed for reproducible sampling.")
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=5,
        help="Number of timed generation runs after warm-up.",
    )
    parser.add_argument(
        "--benchmark-prompt",
        type=str,
        default="Once upon a time, there was a little cat",
        help="Prompt used for throughput benchmark.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="docs/experiments/phase-6-evaluation-results.json",
        help="Output path for machine-readable evaluation results.",
    )
    parser.add_argument(
        "--output-markdown",
        type=str,
        default="docs/experiments/phase-6-evaluation-results.md",
        help="Output path for human-readable evaluation report.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set Python/NumPy/PyTorch seeds to make sampling reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_validation_evaluation(
    training_config_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    pad_token_id: int,
) -> dict[str, Any]:
    """Evaluate the checkpoint on the existing validation dataset.

    Data flow:
    1. Load Phase 4 training config.
    2. Rebuild validation dataset/dataloader with the same context length.
    3. Run validation using the shared `evaluate` helper from training code.
    """

    training_config = TrainingConfig.from_json_file(training_config_path)
    train_dataset, validation_dataset = create_datasets(training_config, pad_token_id=pad_token_id)
    _, validation_loader = create_dataloaders(train_dataset, validation_dataset, training_config)
    metrics = evaluate(
        model=model,
        validation_loader=validation_loader,
        device=device,
        ignore_index=training_config.label_ignore_index,
        max_batches=training_config.max_validation_batches,
    )
    metrics["validation_tokens"] = int(metrics["validation_tokens"])
    return {
        "metrics": metrics,
        "training_config_path": str(training_config_path),
        "validation_dataset_summary": validation_dataset.describe(),
    }


def _build_stop_reason(result: dict[str, Any]) -> str:
    """Describe why generation stopped for easier qualitative analysis."""

    if result["stopped_on_eos"]:
        return "eos_token"
    if int(result["generated_token_count"]) >= int(result.get("max_new_tokens", result["generated_token_count"])):
        return "max_new_tokens"
    return "unknown"


def run_fixed_prompt_generations(
    model: torch.nn.Module,
    tokenizer,
    special_ids: dict[str, int],
    device: torch.device,
    context_length: int,
    max_new_tokens_greedy: int,
    max_new_tokens_sampling: int,
    temperature: float,
    top_k: int,
    base_seed: int,
) -> dict[str, Any]:
    """Generate outputs for fixed prompts under greedy + sampling settings."""

    runs: list[dict[str, Any]] = []
    per_run_quality: list[dict[str, float | int]] = []

    for prompt_index, prompt in enumerate(FIXED_PROMPTS):
        greedy_result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens_greedy,
            temperature=1.0,
            top_k=None,
            strategy="greedy",
            device=device,
            context_length=context_length,
            eos_token_id=special_ids["[EOS]"],
            bos_token_id=special_ids["[BOS]"],
        )
        greedy_result["max_new_tokens"] = max_new_tokens_greedy
        greedy_quality = compute_generation_quality_metrics(generated_token_ids_from_result(greedy_result))
        greedy_run = {
            "prompt": prompt,
            "strategy": "greedy",
            "temperature": 1.0,
            "top_k": None,
            **greedy_result,
            "stop_reason": _build_stop_reason(greedy_result),
            "quality_metrics": greedy_quality,
        }
        runs.append(greedy_run)
        per_run_quality.append(greedy_quality)

        # Reseed before each sampling run for reproducibility.
        set_seed(base_seed + prompt_index)
        sampling_result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens_sampling,
            temperature=temperature,
            top_k=top_k,
            strategy="sampling",
            device=device,
            context_length=context_length,
            eos_token_id=special_ids["[EOS]"],
            bos_token_id=special_ids["[BOS]"],
        )
        sampling_result["max_new_tokens"] = max_new_tokens_sampling
        sampling_quality = compute_generation_quality_metrics(generated_token_ids_from_result(sampling_result))
        sampling_run = {
            "prompt": prompt,
            "strategy": "sampling",
            "temperature": temperature,
            "top_k": top_k,
            "seed": base_seed + prompt_index,
            **sampling_result,
            "stop_reason": _build_stop_reason(sampling_result),
            "quality_metrics": sampling_quality,
        }
        runs.append(sampling_run)
        per_run_quality.append(sampling_quality)

    return {
        "runs": runs,
        "aggregate_quality_metrics": aggregate_quality_metrics(per_run_quality),
    }


def run_throughput_benchmark(
    model: torch.nn.Module,
    tokenizer,
    special_ids: dict[str, int],
    device: torch.device,
    context_length: int,
    prompt: str,
    runs: int,
    temperature: float,
    top_k: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Benchmark generation throughput with one warm-up and repeated timed runs.

    Why warm-up:
    - First run can include one-time overhead (kernel setup/caching), so we
      warm up once and report the following repeated measurements separately.
    """

    if runs <= 0:
        raise ValueError("benchmark runs must be > 0")

    set_seed(seed)
    warmup = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        strategy="sampling",
        device=device,
        context_length=context_length,
        eos_token_id=special_ids["[EOS]"],
        bos_token_id=special_ids["[BOS]"],
    )

    measured_runs: list[dict[str, Any]] = []
    for run_index in range(runs):
        set_seed(seed)
        result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            strategy="sampling",
            device=device,
            context_length=context_length,
            eos_token_id=special_ids["[EOS]"],
            bos_token_id=special_ids["[BOS]"],
        )
        measured_runs.append(
            {
                "run_index": run_index + 1,
                "generated_token_count": int(result["generated_token_count"]),
                "duration_seconds": float(result["duration_seconds"]),
                "tokens_per_second": float(result["tokens_per_second"] or 0.0),
                "stopped_on_eos": bool(result["stopped_on_eos"]),
            }
        )

    throughput_values = [run["tokens_per_second"] for run in measured_runs]
    return {
        "prompt": prompt,
        "strategy": "sampling",
        "temperature": temperature,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "warmup": {
            "generated_token_count": int(warmup["generated_token_count"]),
            "duration_seconds": float(warmup["duration_seconds"]),
            "tokens_per_second": float(warmup["tokens_per_second"] or 0.0),
            "stopped_on_eos": bool(warmup["stopped_on_eos"]),
        },
        "runs": measured_runs,
        "median_tokens_per_second": float(statistics.median(throughput_values)),
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Create a readable markdown report from the JSON payload."""

    validation = payload["validation_evaluation"]["metrics"]
    lines: list[str] = [
        "# Phase 6 Evaluation Results",
        "",
        f"- Checkpoint: `{payload['checkpoint_path']}`",
        f"- Tokenizer: `{payload['tokenizer_path']}`",
        f"- Device: `{payload['device']}`",
        "",
        "## Validation metrics",
        "",
        f"- Validation loss: {validation['validation_loss']:.6f}",
        f"- Validation perplexity (`exp(loss)`): {validation['validation_perplexity']:.6f}",
        f"- Validation tokens: {validation['validation_tokens']}",
        f"- Validation duration (s): {validation['validation_duration_seconds']:.4f}",
        f"- Validation tokens/sec: {validation['validation_tokens_per_second']:.2f}",
        "",
        "## Fixed-prompt generations",
        "",
    ]

    for run in payload["generation_evaluation"]["runs"]:
        lines.extend(
            [
                f"### Prompt: `{run['prompt']}`",
                f"- Strategy: {run['strategy']}",
                f"- Temperature: {run['temperature']}",
                f"- Top-k: {run['top_k']}",
                f"- Generated tokens: {run['generated_token_count']}",
                f"- Stopped on EOS: {run['stopped_on_eos']}",
                f"- Stop reason: {run['stop_reason']}",
                f"- Distinct-1: {run['quality_metrics']['distinct_1']:.4f}",
                f"- Distinct-2: {run['quality_metrics']['distinct_2']:.4f}",
                f"- Repeated token ratio: {run['quality_metrics']['repeated_token_ratio']:.4f}",
                f"- Max consecutive token run: {run['quality_metrics']['max_consecutive_token_run']}",
                "- Output:",
                "",
                f"`{run['generated_text_only']}`",
                "",
            ]
        )

    aggregate = payload["generation_evaluation"]["aggregate_quality_metrics"]
    lines.extend(
        [
            "## Aggregate quality metrics",
            "",
            f"- Average generated token count: {aggregate['average_generated_token_count']:.4f}",
            f"- Average unique token ratio: {aggregate['average_unique_token_ratio']:.4f}",
            f"- Average Distinct-1: {aggregate['average_distinct_1']:.4f}",
            f"- Average Distinct-2: {aggregate['average_distinct_2']:.4f}",
            f"- Average repeated token ratio: {aggregate['average_repeated_token_ratio']:.4f}",
            f"- Average repeated bigram ratio: {aggregate['average_repeated_bigram_ratio']:.4f}",
            f"- Average max consecutive token run: {aggregate['average_max_consecutive_token_run']:.4f}",
            "",
            "## Throughput benchmark",
            "",
        ]
    )

    bench = payload["throughput_benchmark"]
    lines.extend(
        [
            f"- Prompt: `{bench['prompt']}`",
            f"- Strategy: {bench['strategy']}",
            f"- Temperature: {bench['temperature']}",
            f"- Top-k: {bench['top_k']}",
            f"- Max new tokens: {bench['max_new_tokens']}",
            f"- Warm-up tokens/sec: {bench['warmup']['tokens_per_second']:.4f}",
            f"- Median tokens/sec over measured runs: {bench['median_tokens_per_second']:.4f}",
            "",
            "Measured runs:",
        ]
    )
    for run in bench["runs"]:
        lines.append(
            f"- Run {run['run_index']}: tokens={run['generated_token_count']}, "
            f"duration={run['duration_seconds']:.4f}s, tokens/sec={run['tokens_per_second']:.4f}"
        )

    lines.extend(
        [
            "",
            "## Note on run-to-run speed variation",
            "",
            "- Throughput can vary across runs due to device scheduling, runtime caching effects, and other"
            " background workload on the machine.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    if args.top_k <= 0:
        raise ValueError("top-k must be > 0")

    checkpoint_path = PROJECT_ROOT / args.checkpoint_path
    tokenizer_path = PROJECT_ROOT / args.tokenizer_path
    model_config_path = PROJECT_ROOT / args.model_config_path
    training_config_path = PROJECT_ROOT / args.training_config_path
    output_json_path = PROJECT_ROOT / args.output_json
    output_markdown_path = PROJECT_ROOT / args.output_markdown

    model, device, checkpoint_payload = load_trained_model(
        model_config_path=model_config_path,
        checkpoint_path=checkpoint_path,
        requested_device=args.device,
    )
    tokenizer, special_ids = load_tokenizer_with_metadata(tokenizer_path)
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    context_length = int(model_config["max_context_length"])

    validation_eval = run_validation_evaluation(
        training_config_path=training_config_path,
        model=model,
        device=device,
        pad_token_id=special_ids["[PAD]"],
    )

    generation_eval = run_fixed_prompt_generations(
        model=model,
        tokenizer=tokenizer,
        special_ids=special_ids,
        device=device,
        context_length=context_length,
        max_new_tokens_greedy=args.max_new_tokens_greedy,
        max_new_tokens_sampling=args.max_new_tokens_sampling,
        temperature=args.temperature,
        top_k=args.top_k,
        base_seed=args.seed,
    )

    benchmark = run_throughput_benchmark(
        model=model,
        tokenizer=tokenizer,
        special_ids=special_ids,
        device=device,
        context_length=context_length,
        prompt=args.benchmark_prompt,
        runs=args.benchmark_runs,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens_sampling,
        seed=args.seed,
    )

    payload = {
        "checkpoint_path": str(checkpoint_path),
        "tokenizer_path": str(tokenizer_path),
        "model_config_path": str(model_config_path),
        "training_config_path": str(training_config_path),
        "device": str(device),
        "checkpoint_metadata": {
            "epoch": int(checkpoint_payload.get("epoch", -1)),
            "global_step": int(checkpoint_payload.get("global_step", -1)),
            "best_validation_loss_from_training": float(
                checkpoint_payload.get("best_validation_loss", float("nan"))
            ),
        },
        "validation_evaluation": validation_eval,
        "generation_evaluation": generation_eval,
        "throughput_benchmark": benchmark,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.write_text(render_markdown_report(payload), encoding="utf-8")

    print(f"Saved JSON: {output_json_path}")
    print(f"Saved markdown: {output_markdown_path}")
    print(
        "Validation loss/perplexity: "
        f"{validation_eval['metrics']['validation_loss']:.6f} / "
        f"{validation_eval['metrics']['validation_perplexity']:.6f}"
    )
    print(f"Benchmark median tokens/sec: {benchmark['median_tokens_per_second']:.4f}")


if __name__ == "__main__":
    main()

