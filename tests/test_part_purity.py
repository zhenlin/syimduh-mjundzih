"""Offline tests for slot-to-component matching, recall, purity and NMI on hand-built label maps."""

from __future__ import annotations

import numpy as np
import pytest

from sdmd.eval.part_purity import (
    best_component,
    component_counts,
    component_identity,
    match_slots,
    normalised_mutual_information,
    owning_slot_count,
    purity_report,
    shuffled_nmi_control,
    weighted_majority_purity,
)


def _labels_two_halves() -> np.ndarray:
    """Label 1 on the left ink block, label 2 on the right, background 0."""
    labels = np.zeros((16, 16), dtype=np.int64)
    labels[2:14, 1:7] = 1
    labels[2:14, 9:15] = 2
    return labels


def test_component_identity_format():
    assert component_identity("⿰", 0, "丨") == "⿰0:丨"
    assert component_identity("⿱", 2, "⿰口口") == "⿱2:⿰口口"


def test_best_component_picks_highest_iou_and_ties_go_low():
    labels = _labels_two_halves()
    slot = np.zeros((16, 16), dtype=bool)
    slot[2:14, 1:6] = True
    label, iou = best_component(slot, labels)
    assert label == 1
    assert iou == pytest.approx((12 * 5) / (12 * 6))
    assert best_component(np.zeros((16, 16), dtype=bool), labels) == (None, 0.0)
    # Both components overlap the slot equally (IoU 72 / 168), so the lower label wins.
    both = np.zeros((16, 16), dtype=bool)
    both[2:14, 1:15] = True
    assert best_component(both, labels) == (1, pytest.approx(72 / 168))


def test_match_slots_keeps_only_matches_at_the_threshold():
    labels = _labels_two_halves()
    good = np.zeros((16, 16), dtype=bool)
    good[2:14, 1:7] = True
    # Two thin strips, one on each component: IoU 24 / 96 = 0.25 with either.
    poor = np.zeros((16, 16), dtype=bool)
    poor[2:14, 1:3] = True
    poor[2:14, 9:11] = True
    empty = np.zeros((16, 16), dtype=bool)
    masks = np.stack([good, poor, empty])
    matches = match_slots(masks, labels, threshold=0.5)
    assert [m["slot"] for m in matches] == [0]
    assert matches[0]["component"] == 1 and matches[0]["iou"] == pytest.approx(1.0)
    assert owning_slot_count(masks) == 2
    assert [m["slot"] for m in match_slots(masks, labels, threshold=0.2)] == [0, 1]


def test_component_counts_match_present_labels_only():
    labels = _labels_two_halves()
    assert component_counts(labels, [1]) == (1, 2)
    assert component_counts(labels, [1, 2, 7]) == (2, 2)
    assert component_counts(np.zeros((4, 4), dtype=np.int64), []) == (0, 0)


def test_nmi_identical_partitions_is_one_and_independent_is_near_zero():
    labels = ["a", "a", "b", "b", "c", "c"] * 5
    proto = [0, 0, 1, 1, 2, 2] * 5
    assert normalised_mutual_information(proto, labels) == pytest.approx(1.0)
    assert normalised_mutual_information([0, 1, 0, 1], ["x", "x", "y", "y"]) == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    random_a = rng.integers(0, 4, 4000)
    random_b = rng.integers(0, 4, 4000)
    assert normalised_mutual_information(random_a, random_b) < 0.01


def test_nmi_edge_cases():
    assert normalised_mutual_information([], []) is None
    assert normalised_mutual_information([1, 1, 1], ["a", "a", "a"]) == 0.0
    with pytest.raises(ValueError):
        normalised_mutual_information([1], ["a", "b"])


def test_weighted_majority_purity_uses_top_prototypes_with_enough_instances():
    prototypes = [0] * 6 + [1] * 5 + [2] * 3
    identities = ["a"] * 4 + ["b"] * 2 + ["a"] * 3 + ["b"] * 2 + ["c", "c", "a"]
    result = weighted_majority_purity(prototypes, identities)
    # Prototype 2 has only 3 instances and is excluded. Prototype 0: 4 of 6; prototype 1: 3 of 5.
    assert result["eligible_prototypes"] == 2
    assert result["prototypes"] == 2
    assert result["instances"] == 11
    assert result["purity"] == pytest.approx((4 + 3) / 11)


def test_weighted_majority_purity_ranks_by_usage_and_caps_the_count():
    prototypes = [0] * 5 + [1] * 5 + [2] * 5
    identities = ["a"] * 5 + ["a"] * 5 + ["a", "b", "a", "a", "a"]
    usage = {0: 10, 1: 500, 2: 20}
    # Usage ranks prototype 1 (500) then 2 (20); prototype 0 (10) is cut by the cap.
    limited = weighted_majority_purity(prototypes, identities, usage=usage, top=2)
    assert limited["prototypes"] == 2
    assert limited["instances"] == 10
    assert limited["purity"] == pytest.approx((5 + 4) / 10)
    assert weighted_majority_purity([], [])["purity"] is None


def test_shuffled_control_is_seeded_and_below_the_matched_nmi():
    rng = np.random.default_rng(3)
    prototypes = list(np.repeat(np.arange(8), 12))
    identities = [f"id{p % 4}" for p in prototypes]
    first = shuffled_nmi_control(prototypes, identities, seed=11, repeats=6)
    again = shuffled_nmi_control(prototypes, identities, seed=11, repeats=6)
    assert first == again
    assert len(first["values"]) == 6
    assert first["mean"] < normalised_mutual_information(prototypes, identities)
    assert rng.integers(0, 1) == 0
    assert shuffled_nmi_control([], [], seed=1) == {"mean": None, "values": []}


def test_purity_report_bundles_all_measures():
    prototypes = [0] * 6 + [1] * 6
    identities = ["⿰0:丨"] * 5 + ["⿰1:口"] + ["⿰0:丨"] * 6
    report = purity_report(prototypes, identities, usage={0: 3, 1: 2}, seed=4, repeats=3)
    assert report["instances"] == 12
    assert report["identities"] == 2
    assert report["prototypes_with_instances"] == 2
    assert report["weighted_majority_purity"]["purity"] == pytest.approx(11 / 12)
    assert report["nmi"] is not None and report["nmi_shuffled"]["mean"] is not None
