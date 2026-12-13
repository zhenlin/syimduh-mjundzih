"""Validation-only reader selection tests."""

from __future__ import annotations

import pytest

from sdmd.eval.selection import select_reader


def results(**scores: tuple[float | None, float | None]) -> dict[str, dict[str, float | None]]:
    return {
        "val_in": {name: values[0] for name, values in scores.items()},
        "val_ood": {name: values[1] for name, values in scores.items()},
    }


def test_rejects_test_split() -> None:
    values = results(marginal=(0.2, 0.2), family=(0.3, 0.3), neighbour=(0.2, 0.2), pooled=(0.4, 0.4))
    values["test_in"] = values["val_in"]
    with pytest.raises(ValueError, match="exactly val_in and val_ood"):
        select_reader(values)


def test_returns_none_when_primary_support_is_missing() -> None:
    assert select_reader(results(
        marginal=(None, None), family=(None, None), neighbour=(None, None), pooled=(None, None),
        slot=(None, None),
    )) is None


def test_returns_none_when_reader_fails_a_required_gate() -> None:
    assert select_reader(results(
        marginal=(0.4, 0.4), family=(0.55, 0.4), neighbour=(0.3, 0.3),
        pooled=(0.5, 0.5), slot=(0.54, 0.7),
    )) is None


def test_tie_on_val_in_prefers_higher_val_ood() -> None:
    assert select_reader(results(
        marginal=(0.2, 0.2), family=(0.3, 0.2), neighbour=(0.25, 0.2),
        pooled=(0.5, 0.5), beta=(0.7, 0.66), alpha=(0.7, 0.65),
    )) == "beta"


def test_exact_score_tie_breaks_lexically() -> None:
    assert select_reader(results(
        marginal=(0.2, 0.2), family=(0.3, 0.2), neighbour=(0.25, 0.2),
        pooled=(0.5, 0.5), zeta=(0.7, 0.65), beta=(0.7, 0.65),
    )) == "beta"


def test_pooled_can_be_eligible() -> None:
    assert select_reader(results(
        marginal=(0.2, 0.25), family=(0.4, 0.3), neighbour=(0.3, 0.3), pooled=(0.6, 0.55),
    )) == "pooled"


def test_pooled_wins_equal_val_in_even_when_slot_has_better_val_ood() -> None:
    assert select_reader(results(
        marginal=(0.2, 0.2), family=(0.4, 0.3), neighbour=(0.3, 0.3),
        pooled=(0.6, 0.55), slot=(0.6, 0.9),
    )) == "pooled"


def test_high_phonetic_copy_score_never_qualifies() -> None:
    assert select_reader(results(
        marginal=(0.2, 0.2), family=(0.4, 0.3), neighbour=(0.3, 0.3),
        pooled=(0.6, 0.55), phonetic_copy=(0.99, 0.99),
    )) == "pooled"


def test_rejects_nan_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        select_reader(results(
            marginal=(0.2, 0.2), family=(0.3, 0.3), neighbour=(0.2, 0.2), pooled=(float("nan"), 0.5),
        ))
