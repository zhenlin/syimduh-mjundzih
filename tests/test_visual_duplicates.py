"""Scientific invariants for shift-robust visual duplicate search."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sdmd.eval.visual_duplicates import search_duplicates


def _blank(n: int) -> np.ndarray:
    return np.zeros((n, 128, 128), dtype=bool)


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    output = np.zeros_like(mask)
    h, w = mask.shape
    sy = slice(max(0, -dy), min(h, h - dy))
    sx = slice(max(0, -dx), min(w, w - dx))
    ty = slice(max(0, dy), min(h, h + dy))
    tx = slice(max(0, dx), min(w, w + dx))
    output[ty, tx] = mask[sy, sx]
    return output


def _brute_iou(
    query: np.ndarray, train: np.ndarray, radius: int
) -> tuple[float, int, int]:
    query_area = int(query.sum())
    train_area = int(train.sum())
    best_intersection = -1
    best_shift = (0, 0)
    for dy, dx in [(0, 0)] + [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if (dy, dx) != (0, 0)
    ]:
        intersection = int((_shift(query, dy, dx) & train).sum())
        if intersection > best_intersection:
            best_intersection = intersection
            best_shift = dy, dx
    union = query_area + train_area - best_intersection
    return best_intersection / union, best_shift[0], best_shift[1]


def test_returns_all_exact_matches_even_when_they_exceed_top_k() -> None:
    masks = _blank(6)
    masks[0, 10:20, 10:20] = True
    masks[1, 40:52, 60:73] = True
    masks[2] = masks[1]
    masks[3] = masks[1]
    masks[4] = masks[1]
    masks[5, 90:101, 20:34] = True

    pairs = search_duplicates(
        masks, [0, 1, 2, 3, 4], [5, 1], device=torch.device("cpu"), neighbours=1
    )
    for exact in (1, 2, 3, 4):
        row = next(pair for pair in pairs if pair[0] == 1 and pair[1] == exact)
        assert row[2:] == (1.0, 0, 0, True)


def test_screening_ties_follow_caller_training_order_and_indices_are_row_positions() -> None:
    masks = _blank(4)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True
    masks[2, 2, 2] = True
    masks[3, 3, 3] = True
    # All four pixels pool to the same 4x4 cell at 32² and have equal cosine.
    pairs = search_duplicates(
        masks,
        train_indices=[2, 0, 1, 2],
        query_indices=[3, 3],
        device=torch.device("cpu"),
        neighbours=1,
        shift=1,
    )
    assert [(query, train) for query, train, *_ in pairs] == [(3, 2)]
    assert pairs[0][5] is False
    assert pairs[0][2:5] == (1.0, -1, -1)


def test_zero_shift_tie_prefers_unshifted_offset() -> None:
    masks = _blank(2)
    masks[0, 8, 8] = True
    masks[0, 8, 9] = True
    masks[1, 8, 8] = True
    result = search_duplicates(
        masks, [1], [0], device=torch.device("cpu"), neighbours=1, shift=1
    )
    assert result == [(0, 1, 0.5, 0, 0, False)]


def test_border_shift_keeps_original_ink_in_union() -> None:
    masks = _blank(2)
    masks[0, 30, 0] = True
    masks[0, 30, 2] = True
    masks[1, 30, 1] = True
    result = search_duplicates(
        masks, [1], [0], device=torch.device("cpu"), neighbours=1, shift=1
    )
    iou, dy, dx = result[0][2:5]
    assert (iou, dy, dx) == (0.5, 0, -1)
    assert iou == _brute_iou(masks[0], masks[1], 1)[0]


def test_small_candidate_results_match_brute_force_shift_search() -> None:
    masks = _blank(5)
    masks[0, 15:22, 16:23] = True
    masks[1, 14:23, 17:21] = True
    masks[2, 13:20, 18:25] = True
    masks[3, 70:77, 80:86] = True
    masks[4, 12:21, 17:24] = True
    train = [3, 1, 0]
    query = [4, 2]
    result = search_duplicates(
        masks, train, query, device=torch.device("cpu"), neighbours=3, shift=2, batch_size=1
    )
    assert len(result) == len(train) * len(query)
    for query_index, train_index, iou, dy, dx, exact in result:
        expected_iou, expected_dy, expected_dx = _brute_iou(
            masks[query_index], masks[train_index], 2
        )
        assert iou == pytest.approx(expected_iou, abs=1e-7)
        assert (dy, dx) == (expected_dy, expected_dx)
        assert exact is np.array_equal(masks[query_index], masks[train_index])


def test_empty_indices_and_invalid_or_empty_masks_are_explicit() -> None:
    masks = _blank(1)
    assert search_duplicates(masks, [], [0], device=torch.device("cpu")) == []
    with pytest.raises(ValueError, match="empty mask"):
        search_duplicates(masks, [0], [0], device=torch.device("cpu"))
    with pytest.raises(ValueError, match="shape"):
        search_duplicates(np.zeros((2, 32, 32), dtype=bool), [0], [1], device=torch.device("cpu"))
    with pytest.raises(TypeError, match="boolean dtype"):
        search_duplicates(np.zeros((1, 128, 128), dtype=np.uint8), [0], [0], device=torch.device("cpu"))
    with pytest.raises(IndexError, match="out-of-range"):
        search_duplicates(np.ones((1, 128, 128), dtype=bool), [1], [0], device=torch.device("cpu"))
