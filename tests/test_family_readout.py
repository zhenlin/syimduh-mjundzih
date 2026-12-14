"""Deterministic offline coverage for small representation readouts."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from sdmd.eval.family_readout import fit_readout


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_cached_vector_readouts_are_deterministic_and_return_cpu_logits(kind):
    generator = torch.Generator().manual_seed(41)
    centres = torch.eye(3, 256)
    labels = torch.arange(3).repeat_interleave(8)
    train_x = centres[labels] + 0.03 * torch.randn(24, 256, generator=generator)
    query_x = centres + 0.01 * torch.randn(3, 256, generator=generator)
    weights = torch.ones(24)
    kwargs = dict(kind=kind, seed=7, epochs=8, batch_size=6)

    logits_a, stats_a = fit_readout(train_x, labels, weights, query_x, 3, **kwargs)
    logits_b, stats_b = fit_readout(train_x, labels, weights, query_x, 3, **kwargs)

    assert logits_a is not None and logits_a.device.type == "cpu"
    assert logits_a.shape == (3, 3)
    assert torch.equal(logits_a, logits_b)
    assert stats_a["steps"] == stats_b["steps"]
    assert stats_a["train_top1"] == stats_b["train_top1"]
    assert stats_a["mean_loss"] == stats_b["mean_loss"]
    assert stats_a["train_top1"] > 0.9
    assert stats_a["train_top1_online"] is not None
    assert stats_a["steps"] == 32


class ToyTail(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(192, 256)

    def forward(self, x):
        return self.projection(x.mean(dim=(-1, -2)))


def test_optional_tail_is_trained_with_linear_readout():
    generator = torch.Generator().manual_seed(8)
    labels = torch.arange(2).repeat_interleave(6)
    x = torch.randn(12, 192, 16, 16, generator=generator) * 0.01
    x[:, :2] += labels[:, None, None, None].float() * 1.5
    tail = ToyTail()
    before = tail.projection.weight.detach().clone()

    logits, stats = fit_readout(
        x, labels, torch.ones(12), x[:3], 2,
        kind="linear", seed=13, epochs=2, batch_size=4, tail=tail,
    )

    assert logits is not None and logits.shape == (3, 2)
    assert stats["tail"] is True
    assert stats["train_top1"] is not None
    assert not torch.equal(before, tail.projection.weight.detach())
    assert tail.projection.weight.grad is not None
    assert torch.isfinite(tail.projection.weight.grad).all()


def test_profile_runs_exact_batches_and_skips_query_evaluation():
    x = torch.randn(10, 256, generator=torch.Generator().manual_seed(3))
    y = torch.arange(10) % 2
    logits, stats = fit_readout(
        x, y, torch.ones(10), x[:2], 2, kind="linear", seed=2,
        epochs=1, batch_size=3, profile_steps=5,
    )

    assert logits is None
    assert stats["profiled"] is True
    assert stats["steps"] == 5
    assert stats["samples"] == 13
    assert stats["train_top1"] is None
    assert stats["train_top1_online"] is not None
    assert stats["samples_per_second"] > 0
    assert torch.isfinite(torch.tensor(stats["mean_loss"]))
