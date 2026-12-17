"""Segmentation metrics and fixed-partition baselines for slot decompositions.

Everything here is numpy-only, apart from :func:`hard_labels_from_masks`, which
uses torch to resample soft masks. Label value 0 conventionally marks
background in predicted maps.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

_GLYPH_SIZE = 128


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Adjusted Rand index computed from the contingency table.

    Follows the scikit-learn conventions: the index is 1.0 when there are fewer
    than two points or when both labelings are trivial (a single cluster, or
    all singletons).
    """
    true = np.asarray(labels_true).ravel()
    pred = np.asarray(labels_pred).ravel()
    if true.shape != pred.shape:
        raise ValueError("labelings must have the same number of points")
    count = true.size
    if count < 2:
        return 1.0

    true_classes, true_inv = np.unique(true, return_inverse=True)
    pred_classes, pred_inv = np.unique(pred, return_inverse=True)
    n_true = true_classes.size
    n_pred = pred_classes.size
    table = np.bincount(
        true_inv.ravel() * n_pred + pred_inv.ravel(), minlength=n_true * n_pred
    ).reshape(n_true, n_pred).astype(np.float64)

    def comb2(values: np.ndarray) -> float:
        return float(np.sum(values * (values - 1.0) / 2.0))

    sum_cells = comb2(table)
    sum_rows = comb2(table.sum(axis=1))
    sum_cols = comb2(table.sum(axis=0))
    total = count * (count - 1.0) / 2.0
    expected = sum_rows * sum_cols / total
    max_index = 0.5 * (sum_rows + sum_cols)
    denominator = max_index - expected
    if denominator == 0.0:
        return 1.0
    return float((sum_cells - expected) / denominator)


def foreground_ari(pred_labels: np.ndarray, true_labels: np.ndarray, valid: np.ndarray) -> float | None:
    """ARI over the pixels where ``valid`` is true.

    Returns ``None`` when the valid pixels carry fewer than two distinct true
    labels, because the index is then undefined.
    """
    pred = np.asarray(pred_labels)
    true = np.asarray(true_labels)
    mask = np.asarray(valid, dtype=bool)
    if pred.shape != true.shape or mask.shape != true.shape:
        raise ValueError("pred_labels, true_labels and valid must share a shape")
    true_valid = true[mask]
    if np.unique(true_valid).size < 2:
        return None
    return adjusted_rand_index(true_valid, pred[mask])


def mean_best_overlap(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    valid: np.ndarray,
    *,
    exclude_pred: Iterable[int] = (0,),
) -> float | None:
    """Mean best IoU (mBO) between each true region and the predicted regions.

    Only valid pixels are considered. For every true label present, the best
    IoU against any predicted region whose label is not in ``exclude_pred`` is
    found, and these are averaged over true labels. Returns ``None`` when there
    are no valid true labels.
    """
    pred = np.asarray(pred_labels)
    true = np.asarray(true_labels)
    mask = np.asarray(valid, dtype=bool)
    if pred.shape != true.shape or mask.shape != true.shape:
        raise ValueError("pred_labels, true_labels and valid must share a shape")
    t = true[mask]
    p = pred[mask]
    if t.size == 0:
        return None
    excluded = np.asarray(tuple(exclude_pred))

    true_vals, t_inv = np.unique(t, return_inverse=True)
    pred_vals, p_inv = np.unique(p, return_inverse=True)
    n_true = true_vals.size
    n_pred = pred_vals.size
    overlap = np.bincount(
        t_inv.ravel() * n_pred + p_inv.ravel(), minlength=n_true * n_pred
    ).reshape(n_true, n_pred).astype(np.float64)
    area_true = overlap.sum(axis=1, keepdims=True)
    area_pred = overlap.sum(axis=0, keepdims=True)
    union = area_true + area_pred - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    allowed = ~np.isin(pred_vals, excluded)
    iou[:, ~allowed] = 0.0
    return float(iou.max(axis=1).mean())


def hard_labels_from_masks(masks: np.ndarray, out_size: int = _GLYPH_SIZE) -> np.ndarray:
    """Convert soft per-slot maps ``(K+1, h, w)`` into hard labels ``(out_size, out_size)``.

    The maps are bilinearly upsampled with ``align_corners=False`` and then
    argmaxed over slots. The result is an int64 array.
    """
    import torch
    import torch.nn.functional as F

    array = np.asarray(masks, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError("masks must have shape (K+1, h, w)")
    tensor = torch.from_numpy(array)[None]
    upsampled = F.interpolate(
        tensor, size=(out_size, out_size), mode="bilinear", align_corners=False
    )[0]
    return upsampled.argmax(dim=0).numpy().astype(np.int64)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    average = starts + (counts + 1) / 2.0
    return average[inverse.ravel()].astype(np.float64)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with average ranks for ties.

    Returns ``nan`` when the inputs differ in length, have fewer than two
    entries, or when either input is constant.
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("x and y must have the same length")
    if a.size < 2:
        return float("nan")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt(np.sum(ra * ra) * np.sum(rb * rb))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(ra * rb) / denom)


def fixed_partition_labels(kind: str, ink: np.ndarray) -> np.ndarray:
    """Geometric baseline partition on a 128x128 grid.

    ``kind`` is one of ``"vertical-halves"`` (split at x = 64),
    ``"horizontal-halves"`` (split at y = 64) or ``"quadrants"``. Regions are
    labelled from 1, and 0 is reserved for background. ``ink`` is only checked
    for shape ``(128, 128)``.
    """
    ink_array = np.asarray(ink)
    if ink_array.shape != (_GLYPH_SIZE, _GLYPH_SIZE):
        raise ValueError(f"ink must have shape ({_GLYPH_SIZE}, {_GLYPH_SIZE})")
    rows, cols = np.mgrid[0:_GLYPH_SIZE, 0:_GLYPH_SIZE]
    half = _GLYPH_SIZE // 2
    if kind == "vertical-halves":
        return np.where(cols < half, 1, 2).astype(np.int64)
    if kind == "horizontal-halves":
        return np.where(rows < half, 1, 2).astype(np.int64)
    if kind == "quadrants":
        return (1 + (cols >= half) + 2 * (rows >= half)).astype(np.int64)
    raise ValueError(
        f"unknown partition kind {kind!r}; use 'vertical-halves', 'horizontal-halves' or 'quadrants'"
    )
