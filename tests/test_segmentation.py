"""Hand-checked tests for the segmentation metrics and fixed partition baselines."""

import numpy as np
import pytest

from sdmd.eval.segmentation import (
    adjusted_rand_index,
    foreground_ari,
    fixed_partition_labels,
    hard_labels_from_masks,
    mean_best_overlap,
    spearman_rho,
)


def test_ari_hand_computed_values():
    # Contingency table [[2, 0], [1, 1]]: index 1, expected 1/3, max 3/2.
    assert adjusted_rand_index(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2])) == pytest.approx(4.0 / 7.0)
    # Checkerboard against halves is anti-correlated: ARI = -0.5.
    assert adjusted_rand_index(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])) == pytest.approx(-0.5)
    # One cluster against all singletons: index 0, so ARI = 0.
    assert adjusted_rand_index(np.array([0, 0, 0]), np.array([0, 1, 2])) == pytest.approx(0.0)


def test_ari_perfect_agreement_and_label_permutation_invariance():
    truth = np.array([0, 0, 1, 1, 2, 2, 2])
    assert adjusted_rand_index(truth, truth) == pytest.approx(1.0)
    assert adjusted_rand_index(truth, np.array([5, 5, 9, 9, 3, 3, 3])) == pytest.approx(1.0)
    assert adjusted_rand_index(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])) == pytest.approx(1.0)


def test_ari_trivial_cases_follow_scikit_learn_conventions():
    assert adjusted_rand_index(np.array([0, 0, 0]), np.array([1, 1, 1])) == 1.0
    assert adjusted_rand_index(np.array([0]), np.array([5])) == 1.0
    assert adjusted_rand_index(np.array([0, 1, 2]), np.array([0, 1, 2])) == 1.0
    with pytest.raises(ValueError):
        adjusted_rand_index(np.array([0, 1]), np.array([0, 1, 2]))


def test_ari_matches_scikit_learn_when_available():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 4, size=200)
    pred = rng.integers(0, 6, size=200)
    assert adjusted_rand_index(truth, pred) == pytest.approx(metrics.adjusted_rand_score(truth, pred))


def _quadrant_truth():
    truth = np.zeros((4, 4), dtype=np.int64)
    truth[:, :2] = 1
    truth[:, 2:] = 2
    return truth


def test_foreground_ari_perfect_and_ignores_invalid_pixels():
    truth = _quadrant_truth()
    pred = truth.copy()
    valid = np.ones((4, 4), dtype=bool)
    valid[0, :] = False
    pred[0, :] = 7  # wrong labels outside the valid region must not matter
    assert foreground_ari(pred, truth, valid) == pytest.approx(1.0)


def test_foreground_ari_is_none_with_fewer_than_two_true_labels():
    truth = _quadrant_truth()
    pred = truth.copy()
    valid = np.zeros((4, 4), dtype=bool)
    valid[:, :2] = True  # only true label 1 is valid
    assert foreground_ari(pred, truth, valid) is None
    assert foreground_ari(pred, truth, np.zeros((4, 4), dtype=bool)) is None


def test_mean_best_overlap_perfect_segmentation_is_one():
    truth = _quadrant_truth()
    pred = np.where(truth == 1, 1, 2)
    valid = np.ones((4, 4), dtype=bool)
    assert mean_best_overlap(pred, truth, valid) == pytest.approx(1.0)
    relabelled = np.where(truth == 1, 7, 9)
    assert mean_best_overlap(relabelled, truth, valid) == pytest.approx(1.0)


def test_mean_best_overlap_split_region_and_background_exclusion():
    truth = _quadrant_truth()
    valid = np.ones((4, 4), dtype=bool)
    # True region 1 is split into two predicted labels; region 2 is predicted as a single label.
    pred = np.zeros((4, 4), dtype=np.int64)
    pred[:, 0] = 1
    pred[:, 1] = 2
    pred[:, 2:] = 3
    # IoU of true 1 with pred 1 (or 2) is 4/8, and true 2 matches pred 3 exactly.
    assert mean_best_overlap(pred, truth, valid) == pytest.approx(0.75)

    # Predicting the right half as background (label 0) is excluded by default.
    background = np.where(truth == 1, 1, 0)
    assert mean_best_overlap(background, truth, valid) == pytest.approx(0.5)
    assert mean_best_overlap(background, truth, valid, exclude_pred=()) == pytest.approx(1.0)


def test_mean_best_overlap_is_none_without_valid_pixels():
    truth = _quadrant_truth()
    assert mean_best_overlap(truth, truth, np.zeros((4, 4), dtype=bool)) is None


def test_hard_labels_from_masks_upsamples_and_takes_argmax():
    masks = np.zeros((3, 4, 4), dtype=np.float32)
    masks[0, :, :2] = 1.0
    masks[1, :, 2:] = 1.0
    labels = hard_labels_from_masks(masks, out_size=8)
    assert labels.shape == (8, 8)
    assert labels.dtype == np.int64
    assert np.all(labels[:, :4] == 0)
    assert np.all(labels[:, 4:] == 1)
    assert hard_labels_from_masks(np.random.default_rng(0).random((2, 8, 8))).shape == (128, 128)
    with pytest.raises(ValueError):
        hard_labels_from_masks(np.zeros((4, 4)))


def test_spearman_rank_correlation():
    assert spearman_rho(np.array([1.0, 2, 3, 4]), np.array([10.0, 20, 30, 40])) == pytest.approx(1.0)
    assert spearman_rho(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])) == pytest.approx(-1.0)
    assert spearman_rho(np.array([1.0, 2, 2, 3]), np.array([1.0, 2, 2, 3])) == pytest.approx(1.0)
    # Ranks x = 1..5 and y = (1, 2, 3.5, 5, 3.5) give 8 / sqrt(95).
    rho = spearman_rho(np.array([1.0, 2, 3, 4, 5]), np.array([5.0, 6, 7, 8, 7]))
    assert rho == pytest.approx(8.0 / np.sqrt(95.0))


def test_spearman_is_nan_for_constant_or_tiny_inputs():
    assert np.isnan(spearman_rho(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])))
    assert np.isnan(spearman_rho(np.array([1.0]), np.array([2.0])))


def test_fixed_partitions_have_expected_regions():
    ink = np.zeros((128, 128))
    vertical = fixed_partition_labels("vertical-halves", ink)
    assert vertical.shape == (128, 128)
    assert np.all(vertical[:, :64] == 1)
    assert np.all(vertical[:, 64:] == 2)

    horizontal = fixed_partition_labels("horizontal-halves", ink)
    assert np.all(horizontal[:64] == 1)
    assert np.all(horizontal[64:] == 2)

    quadrants = fixed_partition_labels("quadrants", ink)
    assert quadrants[0, 0] == 1 and quadrants[0, 127] == 2
    assert quadrants[127, 0] == 3 and quadrants[127, 127] == 4
    assert all(np.count_nonzero(quadrants == label) == 4096 for label in (1, 2, 3, 4))
    assert quadrants.min() == 1


def test_fixed_partition_rejects_bad_kind_or_shape():
    with pytest.raises(ValueError):
        fixed_partition_labels("diagonal", np.zeros((128, 128)))
    with pytest.raises(ValueError):
        fixed_partition_labels("quadrants", np.zeros((64, 64)))
