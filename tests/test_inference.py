from __future__ import annotations

from pathlib import Path

import torch

from src.inference.generator import (
    _sample_next_token_id,
    encode_prompt_tokens,
    generate_text,
    validate_generation_parameters,
)
from src.inference.model_loader import load_tokenizer_with_metadata, load_trained_model


class _Encoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class SimpleTokenizer:
    """Tiny tokenizer for deterministic inference-unit tests."""

    def __init__(self) -> None:
        self.vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "[PAD]": 3, "a": 4, "b": 5, "c": 6}
        self.id_to_piece = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> _Encoding:
        pieces = text.strip().split()
        ids = [self.vocab.get(piece, 0) for piece in pieces]
        if add_special_tokens:
            ids = [1] + ids + [2]
        return _Encoding(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for token_id in ids:
            if skip_special_tokens and token_id in {0, 1, 2, 3}:
                continue
            out.append(self.id_to_piece.get(token_id, "[UNK]"))
        return " ".join(out).strip()


class PlannedModel(torch.nn.Module):
    """Returns logits that force a pre-planned next-token sequence."""

    def __init__(self, planned_ids: list[int], vocab_size: int = 20) -> None:
        super().__init__()
        self.planned_ids = planned_ids
        self.vocab_size = vocab_size
        self.calls = 0
        self.seen_input_lengths: list[int] = []
        self.grad_enabled_flags: list[bool] = []

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.seen_input_lengths.append(int(input_ids.shape[1]))
        self.grad_enabled_flags.append(bool(torch.is_grad_enabled()))
        batch, seq = input_ids.shape
        logits = torch.zeros((batch, seq, self.vocab_size), device=input_ids.device)
        next_id = self.planned_ids[min(self.calls, len(self.planned_ids) - 1)]
        logits[:, -1, next_id] = 100.0
        self.calls += 1
        return logits


def test_model_checkpoint_loading_and_eval_mode() -> None:
    project_root = Path(__file__).resolve().parents[1]
    model, device, payload = load_trained_model(
        model_config_path=project_root / "configs/phase3_model_config.json",
        checkpoint_path=project_root / "checkpoints/phase4/best.pt",
    )
    assert str(device) in {"cpu", "mps"}
    assert model.training is False
    assert "model_state_dict" in payload


def test_tokenizer_loading_and_special_ids() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tokenizer, special_ids = load_tokenizer_with_metadata(
        project_root / "artifacts/tokenizers/bpe_4k/tokenizer.json"
    )
    assert tokenizer is not None
    assert special_ids["[BOS]"] == 1
    assert special_ids["[EOS]"] == 2


def test_prompt_encoding_adds_bos_without_eos() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tokenizer, special_ids = load_tokenizer_with_metadata(
        project_root / "artifacts/tokenizers/bpe_4k/tokenizer.json"
    )
    ids = encode_prompt_tokens(tokenizer, "Once upon a time", bos_token_id=special_ids["[BOS]"])
    assert ids[0] == special_ids["[BOS]"]
    assert ids[-1] != special_ids["[EOS]"]


def test_invalid_generation_parameters_raise() -> None:
    try:
        validate_generation_parameters(max_new_tokens=0, temperature=1.0, top_k=10, strategy="sampling")
        assert False
    except ValueError:
        pass
    try:
        validate_generation_parameters(max_new_tokens=10, temperature=0.0, top_k=10, strategy="sampling")
        assert False
    except ValueError:
        pass
    try:
        validate_generation_parameters(max_new_tokens=10, temperature=1.0, top_k=0, strategy="sampling")
        assert False
    except ValueError:
        pass


def test_greedy_and_eos_stopping_behavior() -> None:
    model = PlannedModel(planned_ids=[4, 5, 2], vocab_size=10)
    model.train()
    tokenizer = SimpleTokenizer()
    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="a",
        max_new_tokens=10,
        temperature=0.8,
        top_k=5,
        strategy="greedy",
        device=torch.device("cpu"),
        context_length=8,
        eos_token_id=2,
        bos_token_id=1,
    )
    assert result["generated_token_count"] == 3
    assert result["stopped_on_eos"] is True
    # generate_text should force eval mode for inference.
    assert model.training is False
    # Inference should run with autograd disabled.
    assert all(flag is False for flag in model.grad_enabled_flags)


def test_sampling_with_top_k_restriction() -> None:
    logits = torch.tensor([[0.1, 0.2, 2.0, 3.0, 0.3]], dtype=torch.float32)
    # With top_k=1, only the highest-logit token (index 3) is allowed.
    sampled = _sample_next_token_id(logits, strategy="sampling", temperature=1.0, top_k=1)
    assert sampled == 3


def test_max_token_limit_and_context_truncation() -> None:
    # Model never emits EOS; generation should stop at max_new_tokens.
    model = PlannedModel(planned_ids=[4, 4, 4, 4, 4, 4], vocab_size=10)
    tokenizer = SimpleTokenizer()
    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="a b c a b c a b c",
        max_new_tokens=4,
        temperature=0.8,
        top_k=5,
        strategy="greedy",
        device=torch.device("cpu"),
        context_length=4,
        eos_token_id=2,
        bos_token_id=1,
    )
    assert result["generated_token_count"] == 4
    assert result["stopped_on_eos"] is False
    assert max(model.seen_input_lengths) <= 4
