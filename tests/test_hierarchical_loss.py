"""Focused tests for the hierarchical Mandarin reading objective."""

from __future__ import annotations

import torch

from sdmd.model.phonology_head import StructuredSyllableHead, SyllableInventoryEmbedder
from sdmd.types import SyllableInventorySpec


def mandarin_spec() -> SyllableInventorySpec:
    """A tiny hand-built inventory with overlapping, non-Cartesian readings."""
    names = (
        "initial_idx", "place_idx", "manner_idx", "medial_idx",
        "nucleus_idx", "coda_idx", "rime_idx", "tone_idx",
    )
    # Each of a and b has two tones. e shares a's place and rime,
    # and f combines a's onset with b's rime.
    rows = [
        (0, 0, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, 1),
        (1, 1, 1, 0, 1, 0, 1, 0),
        (1, 1, 1, 0, 1, 0, 1, 1),
        (0, 0, 0, 1, 1, 0, 2, 0),
        (1, 1, 1, 1, 0, 0, 3, 1),
        (2, 0, 2, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 1, 0, 1, 0),
    ]
    table = torch.tensor(rows, dtype=torch.int64)
    return SyllableInventorySpec(
        variety="mandarin",
        syllables=("a1", "a2", "b1", "b2", "c1", "d2", "e1", "f1"),
        feature_names=names,
        feature_cardinalities=tuple(int(table[:, i].max()) + 1 for i in range(table.shape[1])),
        feature_table=table,
    )


def head_and_table():
    spec = mandarin_spec()
    embedder = SyllableInventoryEmbedder.from_inventory(
        spec, dim=8, residual_dropout=0.0, residual_drop_prob=0.0,
    )
    return StructuredSyllableHead(embedder), spec.feature_table


def _group_nll(logits: torch.Tensor, table: torch.Tensor, target: list[int], cols: tuple[int, ...]) -> torch.Tensor:
    compatible = torch.zeros(table.shape[0], dtype=torch.bool)
    target_features = table[target]
    # Union over complete target readings, then match the projection. This
    # preserves the allowed pairs and never forms a Cartesian product.
    for reading in target_features:
        match = torch.ones(table.shape[0], dtype=torch.bool)
        for col in cols:
            match &= table[:, col] == reading[col]
        compatible |= match
    compatible[target] = True
    return torch.logsumexp(logits.float(), dim=-1) - torch.logsumexp(logits.float().masked_fill(~compatible, -torch.inf), dim=-1)


def _oracle(logits: torch.Tensor, table: torch.Tensor, targets: list[int]) -> torch.Tensor:
    exact = _group_nll(logits, table, targets, tuple(range(table.shape[1])))
    toneless = _group_nll(logits, table, targets, (0, 6))
    place_rime = _group_nll(logits, table, targets, (1, 6))
    rime = _group_nll(logits, table, targets, (6,))
    return exact + 0.5 * toneless + 0.25 * place_rime + 0.125 * rime


def test_hierarchical_loss_matches_hand_derived_union_nll_and_gradients() -> None:
    head, table = head_and_table()
    logits = torch.tensor([[0.0, 1.0, 2.0, -1.0, 0.5, -0.5, 0.25, -0.25]], requires_grad=True)
    targets = torch.tensor([[0, 1]])
    labelled = torch.tensor([True])

    expected = _oracle(logits, table, [0, 1]).mean()
    actual = head.loss(
        logits, targets, labelled, mode="hierarchical", residual_weight_decay=0.0,
    )
    torch.testing.assert_close(actual, expected)
    expected_grad, = torch.autograd.grad(expected, logits, retain_graph=True)
    actual.backward()
    torch.testing.assert_close(logits.grad, expected_grad)
    assert torch.isfinite(logits.grad).all()


def test_hierarchical_groups_union_complete_matches_without_cross_combinations() -> None:
    head, table = head_and_table()
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0]])
    # a1 and b2 are distinct complete readings. Their projection is a union;
    # it must not invent a1's onset paired with b2's rime (or vice versa).
    targets = torch.tensor([[0, 3]])
    loss = head.loss(logits, targets, torch.tensor([True]), mode="hierarchical", residual_weight_decay=0.0)
    torch.testing.assert_close(loss, _oracle(logits, table, [0, 3]).mean())
    # Toneless compatibility excludes both f1 (a crossed initial/rime
    # combination) and e1 (a distinct initial sharing a place with a1).
    selected = torch.tensor([0, 1, 2, 3])
    manual_toneless = logits.logsumexp(-1) - logits[:, selected].logsumexp(-1)
    torch.testing.assert_close(_group_nll(logits, table, [0, 3], (0, 6)), manual_toneless)
    # Place/rime compatibility includes e1 because it shares place and rime
    # with a1, while still excluding the crossed f1 combination.
    place_rime = logits.logsumexp(-1) - logits[:, [0, 1, 2, 3, 6]].logsumexp(-1)
    torch.testing.assert_close(_group_nll(logits, table, [0, 3], (1, 6)), place_rime)


def test_hierarchical_loss_masks_unlabelled_rows_and_handles_zero_width_targets() -> None:
    head, _ = head_and_table()
    logits = torch.randn(3, 8, requires_grad=True)
    targets = torch.tensor([[0], [-1], [-1]])
    labelled = torch.tensor([True, False, False])
    loss = head.loss(logits, targets, labelled, mode="hierarchical", residual_weight_decay=0.0)
    solo = head.loss(logits[:1], targets[:1], labelled[:1], mode="hierarchical", residual_weight_decay=0.0)
    torch.testing.assert_close(loss, solo)

    empty_logits = torch.randn(2, 8, requires_grad=True)
    empty = head.loss(
        empty_logits, torch.empty((2, 0), dtype=torch.long), torch.zeros(2, dtype=torch.bool),
        mode="hierarchical", residual_weight_decay=0.0,
    )
    assert empty.item() == 0.0 and torch.isfinite(empty)
    empty.backward()
    assert empty_logits.grad is not None
    assert torch.count_nonzero(empty_logits.grad) == 0


def test_hierarchical_loss_does_not_double_count_identical_targets_or_add_state() -> None:
    head, _ = head_and_table()
    logits = torch.randn(1, 8)
    before_state = set(head.state_dict())
    single = head.loss(logits, torch.tensor([[0]]), torch.tensor([True]), mode="hierarchical", residual_weight_decay=0.0)
    duplicate = head.loss(logits, torch.tensor([[0, 0, 0]]), torch.tensor([True]), mode="hierarchical", residual_weight_decay=0.0)
    torch.testing.assert_close(single, duplicate)
    assert set(head.state_dict()) == before_state


def test_hierarchical_loss_is_finite_for_extreme_bfloat16_logits() -> None:
    head, _ = head_and_table()
    logits = torch.tensor([[0.0, -30000.0, -20000.0, 30000.0, 10000.0, -10000.0, -5000.0, 20000.0]], dtype=torch.bfloat16, requires_grad=True)
    loss = head.loss(logits, torch.tensor([[0]]), torch.tensor([True]), mode="hierarchical", residual_weight_decay=0.0)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
