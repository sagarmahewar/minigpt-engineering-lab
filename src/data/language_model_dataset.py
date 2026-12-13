from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SequenceWindow:
    """Represents one story-local token window for next-token training.

    All indices are relative to the flattened token array loaded from NPZ.
    """

    story_index: int
    global_start: int
    global_end: int


class StoryLanguageModelingDataset(Dataset):
    """Build next-token training examples from story-preserving tokenized data.

    Why this dataset exists:
    - The tokenized NPZ stores all tokens in one flattened array.
    - We need fixed-length training inputs for GPT.
    - We must never cross story boundaries when slicing sequences.

    Each item returns:
      input_ids:  [context_length]
      target_ids: [context_length]
      attention_mask: [context_length] (1 for real tokens, 0 for padding)

    The next-token objective uses a one-token shift:
      input  = tokens[:-1]
      target = tokens[1:]
    """

    def __init__(
        self,
        npz_path: str | Path,
        context_length: int,
        pad_token_id: int,
        label_ignore_index: int = -100,
        stride: int | None = None,
    ) -> None:
        self.npz_path = Path(npz_path)
        self.context_length = context_length
        self.pad_token_id = pad_token_id
        self.label_ignore_index = label_ignore_index
        # Default stride equals context length, giving non-overlapping chunks.
        self.stride = stride or context_length

        payload = np.load(self.npz_path)
        self.token_ids_flat = payload["token_ids_flat"].astype(np.int32)
        self.story_start_indices = payload["story_start_indices"].astype(np.int64)
        self.story_lengths = payload["story_lengths"].astype(np.int32)

        self.windows = self._build_windows()
        if not self.windows:
            raise ValueError(f"No valid sequence windows built from {self.npz_path}")

    def _build_windows(self) -> list[SequenceWindow]:
        windows: list[SequenceWindow] = []
        for story_index, (story_start, story_length) in enumerate(
            zip(self.story_start_indices.tolist(), self.story_lengths.tolist())
        ):
            # At least 2 tokens are required to create (input, target) pairs.
            if story_length < 2:
                continue

            # Walk this story in local offsets only, so windows cannot cross
            # into the next story.
            for local_start in range(0, story_length - 1, self.stride):
                local_end = min(local_start + self.context_length + 1, story_length)
                if local_end - local_start < 2:
                    continue
                windows.append(
                    SequenceWindow(
                        story_index=story_index,
                        global_start=int(story_start + local_start),
                        global_end=int(story_start + local_end),
                    )
                )
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        window = self.windows[index]
        story_tokens = self.token_ids_flat[window.global_start : window.global_end]

        # One-token shift for next-token prediction.
        input_tokens = story_tokens[:-1]
        target_tokens = story_tokens[1:]
        effective_length = int(len(input_tokens))

        input_ids = np.full((self.context_length,), self.pad_token_id, dtype=np.int64)
        target_ids = np.full((self.context_length,), self.label_ignore_index, dtype=np.int64)
        attention_mask = np.zeros((self.context_length,), dtype=np.int64)

        input_ids[:effective_length] = input_tokens
        target_ids[:effective_length] = target_tokens
        attention_mask[:effective_length] = 1

        return {
            "input_ids": torch.from_numpy(input_ids),
            "target_ids": torch.from_numpy(target_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "effective_length": torch.tensor(effective_length, dtype=torch.long),
        }

    def describe(self) -> dict[str, Any]:
        """Return useful dataset statistics for logs/reports."""
        effective_lengths = [w.global_end - w.global_start - 1 for w in self.windows]
        total_effective_tokens = int(sum(effective_lengths))
        return {
            "npz_path": str(self.npz_path),
            "stories_count": int(len(self.story_lengths)),
            "windows_count": int(len(self.windows)),
            "context_length": int(self.context_length),
            "total_effective_tokens": total_effective_tokens,
            "min_effective_length": int(min(effective_lengths)),
            "max_effective_length": int(max(effective_lengths)),
            "mean_effective_length": float(total_effective_tokens / len(effective_lengths)),
        }
