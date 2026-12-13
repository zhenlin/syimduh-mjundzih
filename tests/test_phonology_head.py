"""Tests for structured syllable embeddings and their losses."""

from __future__ import annotations

import math

import pytest
import torch

from sdmd.model.phonology_head import (
    StructuredSyllableHead, SyllableInventoryEmbedder, feature_marginals, normalised_entropy,
)
from sdmd.model.positional import FourierTimeEmbedding, sinusoidal_2d


@pytest.fixture
def embedder() -> SyllableInventoryEmbedder:
    table = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.int64)
    return SyllableInventoryEmbedder(
        4, (2, 2), dim=16, residual_dropout=0.0, feature_table=table
    )


def test_feature_and_residual_embeddings_receive_gradients(embedder: SyllableInventoryEmbedder) -> None:
    torch.manual_seed(7)
    output = embedder()
    loss = output.square().sum()
    loss.backward()
    assert all(layer.weight.grad is not None for layer in embedder.feature_embeddings)
    assert embedder.E_syll is not None and embedder.E_syll.weight.grad is not None


def test_arbitrary_features_have_zero_residual_unless_indexed(embedder: SyllableInventoryEmbedder) -> None:
    embedder.eval()
    feature_only = embedder.embed_from_features((1, 1))
    indexed = embedder.embed_from_features((1, 1), syllable_indices=torch.tensor([3]))
    assert feature_only.shape == (16,)
    assert indexed.shape == (16,)
    assert not torch.allclose(feature_only, indexed)

    held_out = embedder.embed_from_features(
        (1, 1), syllable_indices=torch.tensor([3]), known_mask=torch.tensor([False])
    )
    torch.testing.assert_close(feature_only, held_out)


def test_inventory_logits_match_candidate_scores_when_residual_is_zero(
    embedder: SyllableInventoryEmbedder,
) -> None:
    embedder.eval()
    assert embedder.E_syll is not None
    with torch.no_grad():
        embedder.E_syll.weight.zero_()
    head = StructuredSyllableHead(embedder)
    z = torch.randn(3, 16)
    inventory_logits = head(z)
    candidate_logits = head.score_candidates(z, embedder.feature_table)
    torch.testing.assert_close(inventory_logits, candidate_logits)


def test_marginal_nll_matches_manual_set_probability() -> None:
    logits = torch.tensor([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]])
    targets = torch.tensor([[0, 2], [1, -1]])
    mask = torch.tensor([True, True])
    loss = StructuredSyllableHead.marginal_nll(logits, targets, mask)
    probs = logits.softmax(-1)
    expected = torch.stack((-(probs[0, 0] + probs[0, 2]).log(), -probs[1, 1].log())).mean()
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("loss_mode", ["set", "membership"])
def test_all_missing_labels_have_finite_loss_and_gradients(loss_mode: str) -> None:
    logits = torch.randn(3, 4, requires_grad=True)
    targets = torch.full((3, 2), -1, dtype=torch.long)
    mask = torch.zeros(3, dtype=torch.bool)
    if loss_mode == "set":
        loss = StructuredSyllableHead.marginal_nll(logits, targets, mask)
    else:
        loss = StructuredSyllableHead.membership_loss(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad) == 0


def test_temperature_is_learnable_and_clamped(embedder: SyllableInventoryEmbedder) -> None:
    head = StructuredSyllableHead(embedder)
    assert math.isclose(float(head.temperature.detach()), 10.0, rel_tol=1e-5)
    with torch.no_grad():
        head.log_temperature.fill_(math.log(100.0))
    assert float(head.temperature.detach()) == 50.0


def test_membership_bias_is_initialised_and_applied_only_to_membership(embedder):
    head = StructuredSyllableHead(embedder)
    assert math.isclose(float(head.membership_bias.detach()), -math.log(4), rel_tol=1e-6)
    logits = torch.tensor([[0.5, -0.5, 0.25, 1.0]])
    torch.testing.assert_close(head.membership_logits(logits), logits - math.log(4))
    targets = torch.tensor([[1, -1]])
    labelled = torch.tensor([True])
    static = StructuredSyllableHead.membership_loss(logits, targets, labelled)
    biased = StructuredSyllableHead.membership_loss(head.membership_logits(logits), targets, labelled)
    actual = head.loss(logits, targets, labelled, mode="membership", residual_weight_decay=0.0)
    torch.testing.assert_close(actual, biased)
    assert not torch.allclose(actual, static)
    torch.testing.assert_close(head(logits.new_ones((1, 16))), head.score_embeddings(logits.new_ones((1, 16)), embedder()))
    torch.testing.assert_close(head.score_candidates(logits.new_ones((1, 16)), embedder.feature_table), head(logits.new_ones((1, 16))))


def test_membership_loss_sums_syllables_deduplicates_and_uses_float32_masks():
    logits = torch.tensor([[0.2, -0.4, 0.7], [2.0, 1.0, -1.0]], dtype=torch.float16, requires_grad=True)
    targets = torch.tensor([[1, 1, 2, -1], [0, -1, -1, -1]])
    has_label = torch.tensor([True, False])
    loss = StructuredSyllableHead.membership_loss(logits, targets, has_label)
    expected_labels = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), expected_labels, reduction="none"
    ).sum(dim=1)[0]
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_membership_bias_gets_masked_gradients_and_roundtrips_state_dict(embedder):
    head = StructuredSyllableHead(embedder)
    logits = torch.randn(3, 4, requires_grad=True)
    targets = torch.tensor([[0, 1], [-1, -1], [2, -1]])
    labelled = torch.tensor([True, False, False])
    loss = head.loss(logits, targets, labelled, mode="membership", residual_weight_decay=0.0)
    loss.backward()
    assert head.membership_bias.grad is not None
    assert torch.isfinite(head.membership_bias.grad)
    assert head.membership_bias.grad.abs() > 0

    empty = StructuredSyllableHead.membership_loss(
        logits.detach(), torch.full_like(targets, -1), torch.zeros(3, dtype=torch.bool)
    )
    assert empty.dtype == torch.float32 and empty.item() == 0.0

    restored = StructuredSyllableHead(SyllableInventoryEmbedder(
        4, (2, 2), dim=16, residual_dropout=0.0, feature_table=embedder.feature_table
    ))
    restored.load_state_dict(head.state_dict())
    torch.testing.assert_close(restored.membership_bias, head.membership_bias)


def test_large_inventory_positive_gradient_and_bias_float32_precision():
    embedder = SyllableInventoryEmbedder(100, (1,), dim=4, residual_dropout=0.0)
    head = StructuredSyllableHead(embedder)
    logits = torch.zeros((1, 100), requires_grad=True)
    targets = torch.tensor([[7]])
    labelled = torch.tensor([True])
    membership = head.loss(logits, targets, labelled, mode="membership", residual_weight_decay=0.0)
    membership.backward()
    assert logits.grad[0, 7] < -0.9  # Positive BCE gradient is not diluted by K.

    head.zero_grad(set_to_none=True)
    set_logits = torch.zeros((1, 100), requires_grad=True)
    before = head.loss(set_logits, targets, labelled, mode="set", residual_weight_decay=0.0)
    with torch.no_grad():
        head.membership_bias.fill_(3.0)
    after = head.loss(set_logits, targets, labelled, mode="set", residual_weight_decay=0.0)
    torch.testing.assert_close(before, after)
    after.backward()
    assert head.membership_bias.grad is None

    with torch.no_grad():
        head.membership_bias.fill_(1e-5)
    low_precision_logits = torch.zeros((1, 100), dtype=torch.bfloat16)
    corrected = head.membership_logits(low_precision_logits)
    assert corrected.dtype == torch.float32
    assert corrected[0, 0].item() == pytest.approx(1e-5, abs=1e-9)


def test_rime_marginals_and_entropy_for_zero_mass_bins():
    probabilities = torch.tensor([[0.25, 0.75, 0], [0.25, 0.25, 0.5]])
    mass = feature_marginals(probabilities, torch.tensor([1, 1, 0]), 2)
    torch.testing.assert_close(mass, torch.tensor([[0., 1.], [0.5, 0.5]]))
    torch.testing.assert_close(normalised_entropy(mass.half()), torch.tensor([0., 1.]))


def test_whole_residual_dropout_and_unknown_indices(embedder):
    table = embedder.feature_table[:2]
    feature_only = embedder.embed_from_features(table)
    embedder.residual_drop_prob = 1.0
    torch.testing.assert_close(embedder()[:2], feature_only)
    embedder.eval()
    mixed = embedder.embed_from_features(
        table, syllable_indices=torch.tensor([-1, 1]), known_mask=torch.tensor([False, True])
    )
    torch.testing.assert_close(mixed[0], feature_only[0])
    torch.testing.assert_close(mixed[1], embedder()[1])


def test_positions_are_row_major_and_time_embedding_varies():
    grid = sinusoidal_2d(2, 3, 16)
    assert grid.shape == (6, 16)
    torch.testing.assert_close(grid[0, :8], grid[1, :8])
    torch.testing.assert_close(grid[0, 8:], grid[3, 8:])
    assert not torch.equal(grid[0], grid[1])
    time = FourierTimeEmbedding(16)(torch.tensor([0., 1.]))
    assert time.shape == (2, 16)
    assert not torch.equal(time[0], time[1])
