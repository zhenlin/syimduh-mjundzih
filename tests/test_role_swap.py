"""Synthetic tests for the numerical role-swap diagnostic."""

from __future__ import annotations

import json

import pytest
import torch

from sdmd.eval.role_swap import role_swap_metrics


def test_side_biased_fixture_reports_raw_and_balanced_fixed_side_baselines() -> None:
    # Nine right-side and one left-side phonetic swaps all move the output;
    # the always-right shortcut therefore scores 90% raw and 50% balanced.
    n = 10
    original = torch.zeros((n, 3))
    phonetic = torch.tensor([[4.0, 0.0, 0.0]]).expand(n, -1).clone()
    semantic = original.clone()
    side = torch.tensor([0] + [1] * 9)

    result = role_swap_metrics(original, phonetic, semantic, side)

    assert result["overall"]["n"] == 10
    assert result["overall"]["win_fraction"] == 1.0
    assert result["by_side"]["left"]["mean_d"] > 0
    assert result["by_side"]["right"]["mean_d"] > 0
    assert result["macro"]["win_fraction"] == 1.0
    assert result["fixed_side_baselines"]["always_right"]["observed_win_fraction"] == 0.9
    assert result["fixed_side_baselines"]["always_right"]["balanced_win_fraction"] == 0.5
    assert result["fixed_side_baselines"]["always_left"]["observed_win_fraction"] == 0.1
    assert result["fixed_side_baselines"]["always_left"]["balanced_win_fraction"] == 0.5
    json.dumps(result)


def test_ties_receive_half_credit_and_identical_swaps_have_zero_divergence() -> None:
    logits = torch.tensor([[0.0, 1.0], [2.0, -1.0]])
    result = role_swap_metrics(logits, logits.clone(), logits.clone(), torch.tensor([0, 1]))

    assert result["per_example"]["js_phon"] == [0.0, 0.0]
    assert result["per_example"]["js_sem"] == [0.0, 0.0]
    assert result["overall"]["mean_d"] == 0.0
    assert result["overall"]["win_fraction"] == 0.5
    assert result["macro"]["win_fraction"] == 0.5
    assert result["fixed_side_baselines"]["always_left"]["observed_win_fraction"] == 0.5


def test_identical_wide_logits_have_exactly_zero_js() -> None:
    logits = torch.randn((16, 1540), generator=torch.Generator().manual_seed(8))
    result = role_swap_metrics(logits, logits.clone(), logits.clone(), torch.arange(16) % 2)

    assert result["per_example"]["js_phon"] == [0.0] * 16
    assert result["per_example"]["js_sem"] == [0.0] * 16
    assert result["overall"]["mean_d"] == 0.0


def test_actual_side_biased_reader_has_ninety_percent_raw_and_half_balanced() -> None:
    # The stub reacts more to phonetic swaps on the right, but more to
    # semantic swaps on the left. The 9:1 sample mix makes the right shortcut
    # look strong in raw counts while the side-stratified diagnostic is even.
    original = torch.zeros((10, 2))
    phonetic = torch.cat((torch.zeros((1, 2)), torch.tensor([[4.0, 0.0]]).expand(9, -1)))
    semantic = torch.cat((torch.tensor([[4.0, 0.0]]), torch.zeros((9, 2))))
    side = torch.tensor([0] + [1] * 9)

    result = role_swap_metrics(original, phonetic, semantic, side)

    assert result["overall"]["win_fraction"] == 0.9
    assert result["by_side"]["left"]["mean_d"] < 0
    assert result["by_side"]["right"]["mean_d"] > 0
    assert result["macro"]["win_fraction"] == 0.5
    baseline = result["fixed_side_baselines"]["always_right"]
    assert baseline["observed_win_fraction"] == 0.9
    assert baseline["balanced_win_fraction"] == 0.5


def test_sparse_and_empty_side_summaries_are_json_friendly() -> None:
    original = torch.zeros((2, 2))
    changed = torch.tensor([[3.0, 0.0], [3.0, 0.0]])
    one_side = role_swap_metrics(original, changed, original, torch.tensor([0, 0]))
    assert one_side["by_side"]["right"] == {"n": 0, "mean_d": None, "win_fraction": None}
    assert one_side["macro"] is None
    assert one_side["fixed_side_baselines"]["always_left"]["balanced_win_fraction"] is None

    empty = role_swap_metrics(
        torch.empty((0, 2)), torch.empty((0, 2)), torch.empty((0, 2)), torch.empty((0,), dtype=torch.long)
    )
    assert empty["overall"] == {"n": 0, "mean_d": None, "win_fraction": None}
    assert empty["macro"] is None
    json.dumps(empty)


def test_extreme_finite_logits_and_bfloat16_stay_finite() -> None:
    original = torch.tensor([[10_000.0, -10_000.0, 0.0]], dtype=torch.bfloat16)
    phonetic = torch.tensor([[-10_000.0, 10_000.0, 0.0]], dtype=torch.bfloat16)
    semantic = torch.tensor([[10_000.0, -10_000.0, -10_000.0]], dtype=torch.bfloat16)
    result = role_swap_metrics(original, phonetic, semantic, torch.tensor([1]))
    assert result["overall"]["mean_d"] is not None
    assert result["overall"]["mean_d"] > 0


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda x: x[0], "shape"),
        (lambda x: x.to(torch.int64), "floating-point"),
        (lambda x: x.fill_(float("nan")), "finite"),
    ],
)
def test_invalid_logits_raise_informative_errors(edit, message: str) -> None:
    logits = torch.zeros((2, 2))
    with pytest.raises(ValueError, match=message):
        role_swap_metrics(edit(logits.clone()), logits, logits, torch.tensor([0, 1]))


def test_invalid_side_shape_dtype_and_value_raise() -> None:
    logits = torch.zeros((2, 2))
    with pytest.raises(ValueError, match="shape"):
        role_swap_metrics(logits, logits, logits, torch.tensor([[0, 1]]))
    with pytest.raises(ValueError, match="integer dtype"):
        role_swap_metrics(logits, logits, logits, torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="values must be 0"):
        role_swap_metrics(logits, logits, logits, torch.tensor([0, 2]))
