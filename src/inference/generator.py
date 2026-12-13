from __future__ import annotations

import time
from typing import Any, Callable

import torch
from tokenizers import Tokenizer


def validate_generation_parameters(
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    strategy: str,
) -> None:
    """Validate generation parameters with clear user-facing errors."""

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be > 0")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be > 0 when provided")
    if strategy not in {"greedy", "sampling"}:
        raise ValueError("strategy must be either 'greedy' or 'sampling'")


def encode_prompt_tokens(
    tokenizer: Tokenizer,
    prompt: str,
    bos_token_id: int,
) -> list[int]:
    """Encode prompt without auto-EOS and prepend exactly one BOS token.

    Why:
    - Our tokenizer template can add [BOS] and [EOS] automatically.
    - For generation start, we do not want EOS pre-attached at prompt end.
    - So we encode with add_special_tokens=False, then manually prepend BOS.
    """

    prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    return [bos_token_id] + prompt_token_ids


def _sample_next_token_id(
    next_token_logits: torch.Tensor,
    strategy: str,
    temperature: float,
    top_k: int | None,
) -> int:
    """Select the next token ID from final-position logits.

    Input:
      next_token_logits shape: [1, vocab_size]
    """

    if strategy == "greedy":
        return int(torch.argmax(next_token_logits, dim=-1).item())

    scaled_logits = next_token_logits / temperature
    if top_k is not None:
        # Restrict sampling candidates to k highest-probability tokens.
        values, _ = torch.topk(scaled_logits, k=min(top_k, scaled_logits.shape[-1]), dim=-1)
        threshold = values[:, -1].unsqueeze(-1)
        scaled_logits = torch.where(
            scaled_logits < threshold,
            torch.full_like(scaled_logits, float("-inf")),
            scaled_logits,
        )

    probabilities = torch.softmax(scaled_logits, dim=-1)
    sampled = torch.multinomial(probabilities, num_samples=1)
    return int(sampled.item())


def generate_text(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    strategy: str,
    device: torch.device,
    context_length: int,
    eos_token_id: int,
    bos_token_id: int,
    stream_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate text autoregressively from a prompt.

    Generation loop:
    1. Encode prompt to token IDs.
    2. Run model on current context tokens.
    3. Use final-position logits to select next token.
    4. Append next token and repeat.
    5. Stop on EOS or max_new_tokens.
    """

    validate_generation_parameters(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        strategy=strategy,
    )

    model.eval()
    full_token_ids = encode_prompt_tokens(tokenizer=tokenizer, prompt=prompt, bos_token_id=bos_token_id)
    generated_token_ids: list[int] = []
    started = time.perf_counter()
    streamed_text_so_far = ""

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            # Respect model context window by keeping most recent tokens only.
            model_input_token_ids = full_token_ids[-context_length:]
            model_input = torch.tensor([model_input_token_ids], dtype=torch.long, device=device)

            # logits shape: [batch=1, sequence_length, vocab_size]
            logits = model(model_input)
            # Use final-position logits to predict the next token only.
            next_token_logits = logits[:, -1, :]  # [1, vocab_size]

            next_token_id = _sample_next_token_id(
                next_token_logits=next_token_logits,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
            )
            full_token_ids.append(next_token_id)
            generated_token_ids.append(next_token_id)

            if next_token_id == eos_token_id:
                break

            if stream_callback is not None:
                # Decode generated tokens (excluding BOS/prompt) and stream only
                # the new suffix since the previous callback.
                visible = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
                delta = visible[len(streamed_text_so_far) :]
                if delta:
                    stream_callback(delta)
                    streamed_text_so_far = visible

    duration_seconds = time.perf_counter() - started
    generated_text_only = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(full_token_ids, skip_special_tokens=True)

    return {
        "prompt": prompt,
        "generated_text_only": generated_text_only,
        "full_text": full_text,
        "prompt_token_count": len(full_token_ids) - len(generated_token_ids),
        "generated_token_count": len(generated_token_ids),
        "duration_seconds": duration_seconds,
        "tokens_per_second": (
            float(len(generated_token_ids) / duration_seconds) if duration_seconds > 0 else None
        ),
        "stopped_on_eos": bool(generated_token_ids and generated_token_ids[-1] == eos_token_id),
        "strategy": strategy,
        "temperature": temperature,
        "top_k": top_k,
        "all_token_ids": full_token_ids,
    }
