"""Shape well-formedness metrics and SVG re-rendering for generated glyphs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from sdmd.glyph.cache import SDFCacheReader
from sdmd.glyph.metrics import mask_metrics
from sdmd.glyph.sdf import mask_to_sdf
from sdmd.glyph.vectorise import rasterise_svg
from sdmd.types import SDFConfig


@dataclass(frozen=True)
class ShapeBounds:
    """Empirical real-glyph bounds for well-formedness screening (specification §5.2)."""

    ink_lo: float
    ink_hi: float
    comp_lo: float
    comp_hi: float
    max_specks: int = 2

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_roundtrip_report(cls, path: str | Path, *, max_specks: int = 2) -> ShapeBounds:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        all_stats = report.get("strata_percentiles", {}).get("all")
        if not isinstance(all_stats, dict):
            raise ValueError(f"round-trip report {path} is missing strata_percentiles.all")
        ink = all_stats["ink_fraction"]
        comps = all_stats["ink_components_8"]
        return cls(
            ink_lo=float(ink["0.5"]),
            ink_hi=float(ink["99.5"]),
            comp_lo=float(comps["0.5"]),
            comp_hi=float(comps["99.5"]),
            max_specks=max_specks,
        )

    @classmethod
    def from_cache(cls, cache: SDFCacheReader, *, max_specks: int = 2) -> ShapeBounds:
        inks = []
        comps = []
        st8 = np.ones((3, 3), dtype=int)
        for i in range(len(cache)):
            mask = cache.array[i, 0] > 0
            inks.append(float(mask.mean()))
            _, count = ndimage.label(mask, structure=st8)
            comps.append(float(count))
        return cls(
            ink_lo=float(np.percentile(inks, 0.5)),
            ink_hi=float(np.percentile(inks, 99.5)),
            comp_lo=float(np.percentile(comps, 0.5)),
            comp_hi=float(np.percentile(comps, 99.5)),
            max_specks=max_specks,
        )


@dataclass(frozen=True)
class GlyphShapeResult:
    renderable: bool
    blank: bool
    ink_fraction: float
    components_ge_4px: int
    micro_specks_lt_4px: int
    enclosed_spaces_4: int
    well_formed: bool
    failure_reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class ContourCoherenceResult:
    """Diagnostic measures of whether an SDF commits to crisp contours."""

    edge_px: int
    complexity_band: str
    raw_contour_grad_mean: float | None
    raw_low_grad_frac: float | None
    rerender_low_grad_frac: float | None
    raw_band_p99: float | None
    rerender_band_p99: float | None
    is_coherent: bool | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _contour_gradient_stats(
    sdf: np.ndarray,
    *,
    band: float,
    low_gradient: float,
) -> tuple[float | None, float | None]:
    """Return mean gradient and shallow-gradient fraction near an SDF contour."""
    array = np.asarray(sdf, dtype=np.float32)
    if array.ndim != 2 or min(array.shape, default=0) < 3 or not np.isfinite(array).all():
        return None, None
    dy = (array[2:, 1:-1] - array[:-2, 1:-1]) * 0.5
    dx = (array[1:-1, 2:] - array[1:-1, :-2]) * 0.5
    grad = np.hypot(dy, dx)
    near = np.abs(array[1:-1, 1:-1]) < band
    if not near.any():
        return None, None
    values = grad[near]
    return float(values.mean()), float((values < low_gradient).mean())


def _complexity_band(edge_px: int, thresholds: tuple[int, int] = (1050, 1350)) -> str:
    if edge_px <= thresholds[0]:
        return "low"
    if edge_px <= thresholds[1]:
        return "medium"
    return "long_tail"


def evaluate_contour_coherence(
    rerendered_sdf: np.ndarray,
    raw_sdf: np.ndarray | None = None,
    band_thresholds: dict[str, Any] | None = None,
) -> ContourCoherenceResult:
    """Measure raw and visible contour coherence without imposing a complexity cap.

    ``band_thresholds`` may map each complexity band to ``raw_p99`` and
    ``rerender_p99`` calibrated on real glyphs. Missing values leave coherence
    unclassified while preserving all measured contour statistics.
    """
    array = np.asarray(rerendered_sdf, dtype=np.float32)
    if array.ndim == 2 and np.isfinite(array).all():
        mask = array > 0
        edge_px = int((mask[:, 1:] != mask[:, :-1]).sum() + (mask[1:, :] != mask[:-1, :]).sum())
        _, rerender_frac = _contour_gradient_stats(array, band=0.25, low_gradient=0.045)
    else:
        edge_px = 0
        rerender_frac = None
    band = _complexity_band(edge_px)
    raw_mean = raw_frac = None
    if raw_sdf is not None:
        raw_mean, raw_frac = _contour_gradient_stats(
            np.asarray(raw_sdf), band=0.20, low_gradient=0.035,
        )
    limits = (band_thresholds or {}).get(band, {})
    raw_p99 = limits.get("raw_p99")
    rerender_p99 = limits.get("rerender_p99")
    raw_p99 = float(raw_p99) if raw_p99 is not None and np.isfinite(raw_p99) else None
    rerender_p99 = float(rerender_p99) if rerender_p99 is not None and np.isfinite(rerender_p99) else None
    coherent = None
    if rerender_frac is not None and rerender_p99 is not None and raw_frac is not None and raw_p99 is not None:
        coherent = rerender_frac <= rerender_p99 and raw_frac <= raw_p99
    return ContourCoherenceResult(
        edge_px=edge_px,
        complexity_band=band,
        raw_contour_grad_mean=raw_mean,
        raw_low_grad_frac=raw_frac,
        rerender_low_grad_frac=rerender_frac,
        raw_band_p99=raw_p99,
        rerender_band_p99=rerender_p99,
        is_coherent=coherent,
    )


def calibrate_contour_coherence_thresholds(
    sdfs: np.ndarray,
    *,
    chunk_size: int = 256,
) -> dict[str, dict[str, float | None]]:
    """Calibrate per-band p99 shallow-gradient fractions from real SDFs.

    Inputs are consumed in chunks so the full cache never needs an additional
    float32 copy in memory. The cache itself is commonly a memory map.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    values: dict[str, dict[str, list[float]]] = {
        name: {"raw": [], "rerender": []} for name in ("low", "medium", "long_tail")
    }
    overall = {"raw": [], "rerender": []}
    count = int(sdfs.shape[0]) if getattr(sdfs, "ndim", 0) >= 3 else 0
    for start in range(0, count, chunk_size):
        chunk = np.asarray(sdfs[start:start + chunk_size], dtype=np.float32)
        if chunk.ndim == 4:
            chunk = chunk[:, 0]
        for sdf in chunk:
            array = np.asarray(sdf)
            if array.ndim != 2 or not np.isfinite(array).all():
                continue
            mask = array > 0
            edges = int((mask[:, 1:] != mask[:, :-1]).sum() + (mask[1:, :] != mask[:-1, :]).sum())
            band = _complexity_band(edges)
            _, raw_frac = _contour_gradient_stats(array, band=0.20, low_gradient=0.035)
            _, rerender_frac = _contour_gradient_stats(array, band=0.25, low_gradient=0.045)
            if raw_frac is not None:
                values[band]["raw"].append(raw_frac)
                overall["raw"].append(raw_frac)
            if rerender_frac is not None:
                values[band]["rerender"].append(rerender_frac)
                overall["rerender"].append(rerender_frac)
    calibrated = {
        band: {
            "raw_p99": float(np.percentile(stats["raw"], 99)) if stats["raw"] else None,
            "rerender_p99": float(np.percentile(stats["rerender"], 99)) if stats["rerender"] else None,
        }
        for band, stats in values.items()
    }
    calibrated["overall"] = {
        "raw_p99": float(np.percentile(overall["raw"], 99)) if overall["raw"] else None,
        "rerender_p99": float(np.percentile(overall["rerender"], 99)) if overall["rerender"] else None,
    }
    return calibrated


def rerender_svg_to_sdf(
    svg_text: str,
    config: SDFConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise an SVG path to a 512² mask and compute its 128² clamped SDF."""
    config = config or SDFConfig()
    canvas = config.size * config.supersample
    mask_hi = rasterise_svg(svg_text, size=canvas)
    sdf = mask_to_sdf(mask_hi, config)
    return mask_hi, sdf


def count_components_and_specks(mask_128: np.ndarray, *, min_area_px: int = 4) -> tuple[int, int]:
    """Return ``(components_ge_min_area, micro_specks_lt_min_area)`` under 8-connectivity."""
    binary = np.asarray(mask_128, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return 0, 0
    sizes = np.bincount(labels.ravel())[1:]
    specks = int((sizes < min_area_px).sum())
    components = int((sizes >= min_area_px).sum())
    return components, specks


def evaluate_shape(
    sdf_128: np.ndarray,
    bounds: ShapeBounds,
    *,
    renderable: bool = True,
    raw_sdf_for_specks: np.ndarray | None = None,
) -> GlyphShapeResult:
    """Measure shape statistics and screen against calibrated real-glyph bounds."""
    array = np.asarray(sdf_128, dtype=np.float32)
    if not renderable or array.ndim != 2 or not np.isfinite(array).all():
        return GlyphShapeResult(
            renderable=False,
            blank=True,
            ink_fraction=0.0,
            components_ge_4px=0,
            micro_specks_lt_4px=0,
            enclosed_spaces_4=0,
            well_formed=False,
            failure_reasons=("unrenderable",),
        )
    mask = array > 0
    metrics = mask_metrics(mask)
    comps, specks = count_components_and_specks(mask)
    if raw_sdf_for_specks is not None:
        raw_arr = np.asarray(raw_sdf_for_specks, dtype=np.float32)
        if raw_arr.shape == array.shape and np.isfinite(raw_arr).all():
            _, raw_specks = count_components_and_specks(raw_arr > 0)
            specks = max(specks, raw_specks)

    blank = not bool(mask.any())
    reasons: list[str] = []
    if blank:
        reasons.append("blank")
    if specks > bounds.max_specks:
        reasons.append("excess_specks")
    if metrics.ink_fraction < bounds.ink_lo:
        reasons.append("low_ink")
    elif metrics.ink_fraction > bounds.ink_hi:
        reasons.append("high_ink")
    if comps < bounds.comp_lo:
        reasons.append("too_few_components")
    elif comps > bounds.comp_hi:
        reasons.append("too_many_components")

    return GlyphShapeResult(
        renderable=True,
        blank=blank,
        ink_fraction=metrics.ink_fraction,
        components_ge_4px=comps,
        micro_specks_lt_4px=specks,
        enclosed_spaces_4=metrics.enclosed_spaces_4,
        well_formed=not reasons,
        failure_reasons=tuple(reasons),
    )
