"""Optional visual neighbour search for the flow gallery, independent of readings."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from sdmd.curation.novelty import _shift_batch
from sdmd.glyph.cache import SDFCacheReader


def _centred_unit(features: Tensor) -> Tensor:
    centred = features - features.mean((-2, -1), keepdim=True)
    return F.normalize(centred.flatten(1), dim=1)


def _descriptor(sdf: Tensor) -> Tensor:
    """Reproduce the v2.1 cross-check with two scales of unsigned gradients and ink."""
    ink = (sdf.float() * 8.0 + 0.5).clamp(0, 1)
    dx = F.pad(ink[:, :, 2:] - ink[:, :, :-2], (1, 1, 0, 0))
    dy = F.pad(ink[:, 2:] - ink[:, :-2], (0, 0, 1, 1))
    magnitude = (dx.square() + dy.square()).clamp_min(1e-7).sqrt()
    diagonal = math.sqrt(0.5)
    axes = torch.stack((dx, (dx + dy) * diagonal, dy, (dy - dx) * diagonal), dim=1)
    # Each edge votes for nearby orientations. Reversing contrast gives the same votes.
    votes = (axes / magnitude[:, None]).pow(8)
    votes = votes / votes.sum(1, keepdim=True).clamp_min(1e-7) * magnitude[:, None]
    cells = F.avg_pool2d(votes, 4, 4)
    # Square roots give the intended weights when we take the descriptor dot product.
    return torch.cat((
        _centred_unit(F.avg_pool2d(cells, 3, 1, 1)) * math.sqrt(0.45),
        _centred_unit(F.avg_pool2d(cells, 4, 2, 1)) * math.sqrt(0.25),
        _centred_unit(F.avg_pool2d(ink[:, None], 4, 4)) * math.sqrt(0.30),
    ), dim=1)


@torch.inference_mode()
def nearest_orientation(
    sdfs: Tensor, cache: SDFCacheReader, device: torch.device, *, chunk_size: int = 512,
) -> list[dict]:
    """Search a full font in chunks across nine alignments. Never used as a gate."""
    if sdfs.ndim != 4 or sdfs.shape[1:] != (1, 128, 128):
        raise ValueError("expected (N, 1, 128, 128) re-rendered SDFs")
    if not len(cache) or chunk_size < 1:
        raise ValueError("reference cache and chunk size must be non-empty")
    if not len(sdfs):
        return []
    descriptors = []
    for batch in sdfs[:, 0].split(32):
        # Shift the ink, padding with the clamped exterior (-1).
        base = batch.to(device=device, dtype=torch.float32) + 1
        shifted = torch.stack([
            _shift_batch(base, dy, dx) - 1 for dy in (-3, 0, 3) for dx in (-3, 0, 3)
        ], dim=1)
        descriptors.append(_descriptor(shifted.flatten(0, 1)))
    queries = torch.cat(descriptors)
    best = queries.new_full((len(sdfs),), -torch.inf)
    indices = torch.zeros(len(sdfs), dtype=torch.long, device=device)
    for start in range(0, len(cache), chunk_size):
        reference = torch.from_numpy(cache.array[start:start + chunk_size, 0].copy()).to(device)
        scores = queries @ _descriptor(reference).T
        scores = scores.reshape(len(sdfs), 9, -1).amax(1)
        values, ids = scores.max(1)
        indices = torch.where(values > best, ids + start, indices)
        best = torch.maximum(values, best)
    cps = cache.metadata["codepoints"]
    return [
        {"char": chr(cp), "codepoint": cp, "score": score}
        for cp, score in zip((int(cps[i]) for i in indices.tolist()), best.tolist(), strict=True)
    ]
