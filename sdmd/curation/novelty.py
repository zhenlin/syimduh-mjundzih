"""Shift- and weight-robust visual novelty screening (specification §5.1)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def majority_pool_64(masks_128: Tensor) -> Tensor:
    """Majority-pool (N, 128, 128) or (N, 1, 128, 128) binary masks to (N, 64, 64) float."""
    if masks_128.ndim == 3:
        x = masks_128.unsqueeze(1)
    elif masks_128.ndim == 4 and masks_128.shape[1] == 1:
        x = masks_128
    else:
        raise ValueError("expected masks shaped (N, 128, 128) or (N, 1, 128, 128)")
    if x.shape[-2:] != (128, 128):
        raise ValueError("expected 128×128 input masks")
    pooled = F.avg_pool2d(x.float(), kernel_size=2, stride=2)
    return (pooled >= 0.5).float()[:, 0]


def morphological_variants(masks_64: Tensor) -> list[Tensor]:
    """Return [eroded_1px, identity, dilated_1px] binary masks of shape (N, H, W)."""
    if masks_64.ndim != 3:
        raise ValueError("expected masks shaped (N, H, W)")
    x = masks_64.float().unsqueeze(1)
    dilated = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)[:, 0]
    eroded = (1.0 - F.max_pool2d(1.0 - x, kernel_size=3, stride=1, padding=1))[:, 0]
    return [eroded, masks_64.float(), dilated]


def _shift_batch(masks: Tensor, dy: int, dx: int) -> Tensor:
    if dy == 0 and dx == 0:
        return masks
    out = torch.zeros_like(masks)
    _, h, w = masks.shape
    y0d, y1d = max(0, dy), min(h, h + dy)
    x0d, x1d = max(0, dx), min(w, w + dx)
    y0s, y1s = max(0, -dy), min(h, h - dy)
    x0s, x1s = max(0, -dx), min(w, w - dx)
    out[:, y0d:y1d, x0d:x1d] = masks[:, y0s:y1s, x0s:x1s]
    return out


@torch.no_grad()
def robust_iou_against_reference(
    queries_64: Tensor,
    refs_64: Tensor,
    *,
    max_shift: int = 2,
    chunk_size: int = 4096,
    query_batch_size: int = 32,
    exclude_clusters: tuple[Sequence[int], Sequence[int]] | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute max IoU over shifts in [-max_shift, max_shift]² and ±1 px weight change.

    When ``exclude_clusters`` is ``(query_clusters, ref_clusters)``, reference entries
    sharing the query's variant cluster are masked out (used for threshold calibration).
    """
    if queries_64.ndim != 3 or refs_64.ndim != 3 or queries_64.shape[1:] != refs_64.shape[1:]:
        raise ValueError("queries_64 and refs_64 must have matching (N, H, W) shapes")
    device = refs_64.device
    q_count = queries_64.shape[0]
    r_count = refs_64.shape[0]
    if q_count == 0 or r_count == 0:
        raise ValueError("queries_64 and refs_64 must be non-empty")
    if chunk_size < 1 or query_batch_size < 1:
        raise ValueError("chunk_size and query_batch_size must be positive")
    if exclude_clusters is not None:
        if len(exclude_clusters[0]) != q_count or len(exclude_clusters[1]) != r_count:
            raise ValueError("cluster ID lengths must match query and reference counts")
    # Bound the variant and intersection matrices along the query dimension too.
    if q_count > query_batch_size:
        results = []
        for start in range(0, q_count, query_batch_size):
            stop = min(q_count, start + query_batch_size)
            excluded = None if exclude_clusters is None else (
                exclude_clusters[0][start:stop], exclude_clusters[1],
            )
            results.append(robust_iou_against_reference(
                queries_64[start:stop], refs_64, max_shift=max_shift,
                chunk_size=chunk_size, query_batch_size=query_batch_size,
                exclude_clusters=excluded,
            ))
        return torch.cat([r[0] for r in results]), torch.cat([r[1] for r in results])

    # Build all (3 morph × (2*max_shift+1)^2) query variants once on device.
    q_dev = queries_64.to(device=device, dtype=torch.float32)
    variants: list[Tensor] = []
    for morph in morphological_variants(q_dev):
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                variants.append(_shift_batch(morph, dy, dx))
    num_variants = len(variants)
    # Shape: (Q * V, H * W)
    q_all = torch.stack(variants, dim=1).reshape(q_count * num_variants, -1)
    q_area = q_all.sum(dim=1)

    q_clusters_t = None
    r_clusters_t = None
    if exclude_clusters is not None:
        q_clusters_t = torch.as_tensor(exclude_clusters[0], dtype=torch.long, device=device)
        r_clusters_t = torch.as_tensor(exclude_clusters[1], dtype=torch.long, device=device)
        if len(q_clusters_t) != q_count or len(r_clusters_t) != r_count:
            raise ValueError("cluster ID lengths must match query and reference counts")

    best_iou = torch.full((q_count,), -1.0, dtype=torch.float32, device=device)
    best_idx = torch.zeros((q_count,), dtype=torch.long, device=device)

    for start in range(0, r_count, chunk_size):
        stop = min(r_count, start + chunk_size)
        r_chunk = refs_64[start:stop].to(device=device, dtype=torch.float32).reshape(stop - start, -1)
        r_area = r_chunk.sum(dim=1)
        inter = q_all @ r_chunk.T  # (Q * V, chunk)
        union = q_area[:, None] + r_area[None, :] - inter
        iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.zeros_like(inter))
        iou = iou.view(q_count, num_variants, stop - start).max(dim=1).values
        if q_clusters_t is not None and r_clusters_t is not None:
            same_cluster = q_clusters_t[:, None] == r_clusters_t[None, start:stop]
            iou = iou.masked_fill(same_cluster, -1.0)
        chunk_max, chunk_arg = iou.max(dim=1)
        improved = chunk_max > best_iou
        best_iou = torch.where(improved, chunk_max, best_iou)
        best_idx = torch.where(improved, chunk_arg + start, best_idx)

    return best_iou.clamp_min(0.0), best_idx


@torch.no_grad()
def calibrate_novelty_threshold(
    refs_64: Tensor,
    cluster_ids: Sequence[int],
    *,
    sample_size: int = 2000,
    seed: int = 20261212,
    max_shift: int = 2,
    percentile: float = 99.0,
    query_batch: int = 64,
) -> float:
    """Compute the cross-cluster robust nearest-neighbour IoU percentile (spec §5.1)."""
    n = refs_64.shape[0]
    if len(cluster_ids) != n:
        raise ValueError("cluster_ids length must match refs_64")
    if n < 2:
        raise ValueError("at least two reference glyphs are required")
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    if sample_size < n:
        indices = np.sort(rng.choice(n, size=sample_size, replace=False))
    nn_ious: list[Tensor] = []
    for start in range(0, len(indices), query_batch):
        batch_idx = indices[start:start + query_batch]
        q_clusters = [int(cluster_ids[i]) for i in batch_idx]
        max_iou, _ = robust_iou_against_reference(
            refs_64[batch_idx],
            refs_64,
            max_shift=max_shift,
            exclude_clusters=(q_clusters, cluster_ids),
        )
        nn_ious.append(max_iou.cpu())
    all_ious = torch.cat(nn_ious).numpy()
    return float(np.percentile(all_ious, percentile))


@torch.no_grad()
def deduplicate_batch(
    queries_64: Tensor,
    threshold: float,
    *,
    max_shift: int = 2,
) -> list[bool]:
    """Greedily retain the first draw from any pair with robust IoU above *threshold*."""
    n = queries_64.shape[0]
    if n == 0:
        return []
    kept_indices: list[int] = [0]
    keep_flags = [True]
    for i in range(1, n):
        refs = queries_64[kept_indices]
        max_iou, _ = robust_iou_against_reference(
            queries_64[i:i + 1], refs, max_shift=max_shift,
        )
        is_unique = float(max_iou[0].item()) <= threshold
        keep_flags.append(is_unique)
        if is_unique:
            kept_indices.append(i)
    return keep_flags
