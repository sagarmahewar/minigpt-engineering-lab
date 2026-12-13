from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainer import compute_next_token_loss, evaluate


class TinyModel(torch.nn.Module):
    """Small model returning logits with the expected training-loop shape."""

    def __init__(self, vocab_size: int, hidden_dim: int = 8) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


def test_compute_next_token_loss_is_finite() -> None:
    logits = torch.randn(2, 4, 10)
    targets = torch.tensor([[1, 2, 3, -100], [4, 5, 6, 7]], dtype=torch.long)
    loss = compute_next_token_loss(logits, targets, ignore_index=-100)
    assert torch.isfinite(loss).item()


def test_weights_change_after_optimizer_step() -> None:
    model = TinyModel(vocab_size=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    input_ids = torch.randint(0, 20, (2, 5))
    target_ids = torch.randint(0, 20, (2, 5))
    logits = model(input_ids)
    loss = compute_next_token_loss(logits, target_ids, ignore_index=-100)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = next(model.parameters()).detach().clone()
    optimizer.step()
    after = next(model.parameters()).detach()
    assert not torch.allclose(before, after)


def test_evaluate_runs_without_gradients() -> None:
    model = TinyModel(vocab_size=20)
    model.eval()
    input_ids = torch.randint(0, 20, (8, 5))
    target_ids = torch.randint(0, 20, (8, 5))
    dataset = TensorDataset(input_ids, target_ids)

    class WrappedDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(dataset)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            x, y = dataset[idx]
            return {"input_ids": x, "target_ids": y}

    loader = DataLoader(WrappedDataset(), batch_size=2, shuffle=False)
    metrics = evaluate(model, loader, device=torch.device("cpu"), ignore_index=-100, max_batches=2)
    assert "validation_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["validation_loss"])).item()
