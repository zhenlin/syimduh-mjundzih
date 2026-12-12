"""Topology and boundary metrics for SDF round trips."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class MaskMetrics:
    ink_fraction: float
    ink_components_4: int
    ink_components_8: int
    enclosed_spaces_4: int
    enclosed_spaces_8: int


@dataclass(frozen=True)
class RoundTripMetrics:
    iou: float
    original: MaskMetrics
    reconstructed: MaskMetrics
    component_count_changed: bool
    enclosed_space_count_changed: bool
    boundary_displacement_mean_px: float
    boundary_displacement_p95_px: float

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        return result


def _component_count(mask: np.ndarray, connectivity: int) -> int:
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    return int(ndimage.label(mask, structure=structure)[1])


def _enclosed_spaces(mask: np.ndarray, connectivity: int) -> int:
    background = ~mask
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    labels, count = ndimage.label(background, structure=structure)
    if count == 0:
        return 0
    border_labels = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    return int(count - np.count_nonzero(np.isin(np.arange(1, count + 1), border_labels)))


def mask_metrics(mask: np.ndarray) -> MaskMetrics:
    """Measure ink occupancy, ink components and enclosed whitespace."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    return MaskMetrics(
        ink_fraction=float(binary.mean()),
        ink_components_4=_component_count(binary, 4),
        ink_components_8=_component_count(binary, 8),
        enclosed_spaces_4=_enclosed_spaces(binary, 4),
        enclosed_spaces_8=_enclosed_spaces(binary, 8),
    )


def roundtrip_metrics(
    original_mask: np.ndarray,
    reconstructed_mask: np.ndarray,
    *,
    supersample: int = 4,
) -> RoundTripMetrics:
    """Compare binary masks with IoU, topology and symmetric boundary error.

    Boundary distances are returned in 128px-grid units when ``supersample``
    is four, matching specification §3.4.
    """
    original = np.asarray(original_mask, dtype=bool)
    reconstructed = np.asarray(reconstructed_mask, dtype=bool)
    if original.ndim != 2 or original.shape != reconstructed.shape:
        raise ValueError("masks must be two-dimensional and have equal shape")
    if supersample < 1:
        raise ValueError("supersample must be positive")
    union = np.logical_or(original, reconstructed).sum()
    iou = float(np.logical_and(original, reconstructed).sum() / union) if union else 1.0
    a_metrics, b_metrics = mask_metrics(original), mask_metrics(reconstructed)

    structure = ndimage.generate_binary_structure(2, 1)
    a_edge = original & ~ndimage.binary_erosion(original, structure=structure, border_value=0)
    b_edge = reconstructed & ~ndimage.binary_erosion(
        reconstructed, structure=structure, border_value=0
    )
    if a_edge.any() and b_edge.any():
        to_a = ndimage.distance_transform_edt(~a_edge)[b_edge]
        to_b = ndimage.distance_transform_edt(~b_edge)[a_edge]
        distances = np.concatenate((to_a, to_b)) / supersample
        mean_distance = float(distances.mean())
        p95_distance = float(np.percentile(distances, 95))
    elif not a_edge.any() and not b_edge.any():
        mean_distance = p95_distance = 0.0
    else:
        mean_distance = p95_distance = float("inf")

    return RoundTripMetrics(
        iou=iou,
        original=a_metrics,
        reconstructed=b_metrics,
        component_count_changed=(
            a_metrics.ink_components_8 != b_metrics.ink_components_8
        ),
        enclosed_space_count_changed=(
            a_metrics.enclosed_spaces_4 != b_metrics.enclosed_spaces_4
        ),
        boundary_displacement_mean_px=mean_distance,
        boundary_displacement_p95_px=p95_distance,
    )
