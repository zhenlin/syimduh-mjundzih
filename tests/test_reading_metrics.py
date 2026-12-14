"""Hand-computed reading evaluation metrics."""

from __future__ import annotations

import math

import torch

from sdmd.eval.reading import reading_metrics


FEATURES = torch.tensor(
    [
        [0, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ],
    dtype=torch.int64,
)
NAMES = ("initial_idx", "rime_idx", "tone_idx")


def test_partial_set_recall_and_missing_primary():
    # Top two predictions hit a secondary reading but miss one of two labels.
    result = reading_metrics(
        torch.tensor([[6., 4., 2., 0.], [6., 4., 2., 0.]]),
        torch.tensor([[0, 3], [2, -1]]), torch.tensor([3, -1]),
        torch.tensor([True, True]), FEATURES, NAMES, topk=2, ece_bins=1,
    )
    assert result["primary_n"] == 1
    assert result["primary_top1"] == result["primary_top2"] == 0
    assert result["any_attested_top1"] == result["any_attested_top2"] == 0.5
    assert result["set_recall_at_2"] == 0.25
    assert result["risk_coverage_top2_mass"]["coverage"] == [1.0]
    assert math.isclose(result["expected_calibration_error"], 0.364955, abs_tol=1e-5)


def test_reading_metrics_match_toy_predictions() -> None:
    logits = torch.tensor([[5.0, 4.0, 0.0, -1.0], [0.0, 5.0, 4.0, -1.0]])
    targets = torch.tensor([[0, 2], [1, -1]])
    primary = torch.tensor([0, 1])
    result = reading_metrics(
        logits,
        targets,
        primary,
        torch.tensor([True, True]),
        FEATURES,
        NAMES,
        ece_bins=5,
        radical_logits=torch.tensor([[0.0, 2.0], [3.0, 0.0]]),
        radical_targets=torch.tensor([1, 0]),
        radical_mask=torch.tensor([True, True]),
        semantic_logits=torch.tensor([[3.0, 0.0], [0.0, 2.0]]),
        semantic_targets=torch.tensor([0, 1]),
        semantic_mask=torch.tensor([True, True]),
    )
    assert result["n"] == 2
    assert result["primary_top1"] == 1.0
    assert result["primary_top5"] == 1.0
    assert result["any_attested_top1"] == 1.0
    assert result["any_attested_top5"] == 1.0
    assert result["set_recall_at_5"] == 1.0
    assert result["feature_top1"] == {"initial": 1.0, "rime": 1.0, "tone": 1.0}
    assert result["indexing_radical_accuracy"] == 1.0
    assert result["semantic_component_accuracy"] == 1.0
    curve = result["risk_coverage_top5_mass"]
    assert curve["coverage"][-1] == 1.0
    assert curve["accuracy"][-1] == 1.0


def test_normalised_rime_entropy_is_zero_and_one() -> None:
    target = torch.tensor([[0], [1]])
    mask = torch.tensor([True, True])
    primary = target[:, 0]
    # Every candidate uses the same rime, so entropy is exactly zero.
    same_rime = FEATURES.clone()
    same_rime[:, 1] = 0
    concentrated = torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 8.0, 0.0, 0.0]])
    zero = reading_metrics(concentrated, target, primary, mask, same_rime, NAMES)
    assert zero["normalised_rime_entropy"] == 0.0

    uniform = torch.zeros((2, 4))
    one = reading_metrics(uniform, target, primary, mask, FEATURES, NAMES)
    assert math.isclose(one["normalised_rime_entropy"], 1.0, abs_tol=1e-6)


def test_unlabelled_rows_return_finite_empty_metrics() -> None:
    logits = torch.randn(2, 4)
    targets = torch.full((2, 1), -1, dtype=torch.long)
    result = reading_metrics(
        logits,
        targets,
        torch.full((2,), -1),
        torch.zeros(2, dtype=torch.bool),
        FEATURES,
        NAMES,
    )
    assert result["n"] == 0
    assert result["primary_top1"] is None
    assert result["any_attested_top5"] is None
    assert result["expected_calibration_error"] is None
    assert result["risk_coverage_top5_mass"] == {"coverage": [], "accuracy": []}


def test_readability_uses_inclusive_top5_mass_threshold_and_handles_empty_support():
    logits = torch.tensor([[0., 0., 0., 0., 0., 0.], [2., 0., 0., 0., 0., 0.]])
    targets = torch.tensor([[0], [5]])
    primary = torch.tensor([0, 5])
    labelled = torch.tensor([True, True])
    feature_table = torch.tensor([[0], [0], [0], [0], [0], [0]])
    threshold = float(torch.softmax(logits[1], dim=-1).topk(5).values.sum())

    result = reading_metrics(
        logits, targets, primary, labelled, feature_table, ("rime_idx",),
        readability_threshold=threshold,
    )
    assert result["readability"] == {
        "threshold": threshold,
        "n": 1,
        "coverage": 0.5,
        "any_attested_top5": 0.0,
        "hits": 0,
    }

    empty = reading_metrics(
        logits[:1], targets[:1], primary[:1], torch.tensor([False]),
        feature_table, ("rime_idx",), readability_threshold=0.0,
    )
    assert empty["readability"] == {
        "threshold": 0.0,
        "n": 0,
        "coverage": None,
        "any_attested_top5": None,
        "hits": 0,
    }


def test_metrics_validate_shapes() -> None:
    try:
        reading_metrics(
            torch.zeros((2, 4)),
            torch.zeros((2, 1), dtype=torch.long),
            torch.zeros(2, dtype=torch.long),
            torch.ones(2, dtype=torch.bool),
            FEATURES,
            ("initial_idx",),
        )
    except ValueError as error:
        assert "feature_table" in str(error)
    else:
        raise AssertionError("inconsistent feature names should fail")


def test_stable_ties_and_zero_support_fillers_do_not_count_as_hits():
    logits = torch.tensor([[1.0, 1.0, -torch.inf, -torch.inf]])
    unsupported = reading_metrics(
        logits, torch.tensor([[3]]), torch.tensor([3]), torch.tensor([True]),
        FEATURES, NAMES, topk=4,
    )
    assert unsupported["primary_top1"] == 0.0
    assert unsupported["primary_top4"] == 0.0
    assert unsupported["any_attested_top1"] == 0.0
    assert unsupported["any_attested_top4"] == 0.0
    assert unsupported["set_recall_at_4"] == 0.0

    supported = reading_metrics(
        logits, torch.tensor([[0]]), torch.tensor([0]), torch.tensor([True]),
        FEATURES, NAMES, topk=1,
    )
    assert supported["primary_top1"] == 1.0
