from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.tokenizer.tokenizer_utils import (
    compute_tokenization_stats,
    decode,
    encode,
    load_tokenizer,
    read_story_lines,
    save_json,
    save_tokenizer,
    tokenizer_special_token_ids,
    train_bpe_tokenizer,
)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load tokenizer experiment configuration JSON."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def run_tokenizer_experiments(config_path: str) -> dict[str, Any]:
    """Train and compare multiple tokenizer vocab sizes.

    Important separation rule:
    - Training always uses train_text_path only.
    - validation_text_path is used only for evaluation metrics.
    """
    config_file = Path(config_path).resolve()
    project_root = config_file.parents[1]
    config = load_config(config_file)

    train_text_path = project_root / config["train_text_path"]
    validation_text_path = project_root / config["validation_text_path"]
    special_tokens = config["special_tokens"]
    min_frequency = int(config["min_frequency"])
    sample_count = int(config["sample_story_count_for_comparison"])

    train_stories = read_story_lines(train_text_path)
    validation_stories = read_story_lines(validation_text_path)
    comparison_stories = validation_stories[:sample_count]

    experiment_results: list[dict[str, Any]] = []
    for experiment in config["tokenizer_experiments"]:
        # Each experiment trains independently so 4k and 8k are compared fairly.
        tokenizer, training_time_seconds = train_bpe_tokenizer(
            train_file=train_text_path,
            vocab_size=int(experiment["vocab_size"]),
            special_tokens=special_tokens,
            min_frequency=min_frequency,
        )
        output_dir = project_root / experiment["output_dir"]
        tokenizer_path = save_tokenizer(tokenizer, output_dir)
        loaded_tokenizer = load_tokenizer(tokenizer_path)

        special_token_ids = tokenizer_special_token_ids(loaded_tokenizer, special_tokens)
        train_stats = compute_tokenization_stats(train_stories, loaded_tokenizer, add_special_tokens=True)
        validation_stats = compute_tokenization_stats(
            validation_stories, loaded_tokenizer, add_special_tokens=True
        )
        sample_stats = compute_tokenization_stats(
            comparison_stories, loaded_tokenizer, add_special_tokens=True
        )

        # Small demonstration text to verify practical encode/decode behavior.
        demo_text = "Hello, MiniGPT!\nLine 2 has number 123 and emoji 🙂."
        demo_ids = encode(demo_text, loaded_tokenizer, add_special_tokens=True)
        demo_decoded = decode(demo_ids, loaded_tokenizer, skip_special_tokens=True)

        result = {
            "name": experiment["name"],
            "requested_vocab_size": int(experiment["vocab_size"]),
            "actual_vocab_size": loaded_tokenizer.get_vocab_size(),
            "training_time_seconds": training_time_seconds,
            "tokenizer_path": str(tokenizer_path),
            "special_token_ids": special_token_ids,
            "train_tokenization_stats": train_stats,
            "validation_tokenization_stats": validation_stats,
            "sample_comparison_stats": sample_stats,
            "demo": {
                "text": demo_text,
                "token_ids": demo_ids,
                "decoded_text": demo_decoded,
            },
        }
        save_json(result, output_dir / "metrics.json")
        experiment_results.append(result)

    # Simple side-by-side compression summary between requested 4k and 8k settings.
    four_k = next(x for x in experiment_results if x["requested_vocab_size"] == 4000)
    eight_k = next(x for x in experiment_results if x["requested_vocab_size"] == 8000)
    comparison = {
        "token_reduction_on_validation_total_tokens": (
            four_k["validation_tokenization_stats"]["total_tokens"]
            - eight_k["validation_tokenization_stats"]["total_tokens"]
        ),
        "avg_tokens_per_story_delta_validation": (
            four_k["validation_tokenization_stats"]["avg_tokens_per_story"]
            - eight_k["validation_tokenization_stats"]["avg_tokens_per_story"]
        ),
        "char_to_token_ratio_delta_validation": (
            eight_k["validation_tokenization_stats"]["char_to_token_ratio"]
            - four_k["validation_tokenization_stats"]["char_to_token_ratio"]
        ),
    }

    report = {
        "config_path": str(config_file),
        "trained_only_on_train_text": str(train_text_path),
        "validation_text_for_eval_only": str(validation_text_path),
        "selected_baseline_name": config["selected_baseline_name"],
        "special_tokens": special_tokens,
        "experiments": experiment_results,
        "comparison_summary": comparison,
    }
    report_path = project_root / config["comparison_report_path"]
    save_json(report, report_path)
    return report
