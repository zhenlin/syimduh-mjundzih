"""Offline acceptance tests for glyph SDF rendering and round trips."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sdmd.glyph.cache import SDFCacheReader, build_sdf_cache, cache_paths
from sdmd.glyph.metrics import mask_metrics, roundtrip_metrics
from sdmd.glyph.sdf import DEFAULT_FONT, GlyphSDFRenderer, mask_to_sdf
from sdmd.glyph.vectorise import _simplify_closed, rasterise_svg, sdf_to_svg


@pytest.fixture(scope="module")
def renderer() -> GlyphSDFRenderer:
    if not Path(DEFAULT_FONT).is_file():
        pytest.skip("Source Han Sans font is not present")
    return GlyphSDFRenderer(DEFAULT_FONT)


@pytest.mark.parametrize("char", ["一", "口", "田", "女", "帝", "鬱"])
def test_renderer_shape_range_and_upright_orientation(
    renderer: GlyphSDFRenderer, char: str
) -> None:
    sdf = renderer.render(char)
    assert sdf.shape == (128, 128)
    assert sdf.dtype == np.float32
    assert float(sdf.min()) >= -1
    assert float(sdf.max()) <= 1
    assert (sdf > 0).any()
    if char == "一":
        ink_rows = np.flatnonzero((sdf > 0).any(axis=1))
        assert 56 <= int(ink_rows.mean()) <= 72


def test_mask_to_sdf_edge_cases_and_shape() -> None:
    assert np.all(mask_to_sdf(np.zeros((512, 512), dtype=bool)) == -1)
    assert np.all(mask_to_sdf(np.ones((512, 512), dtype=bool)) == 1)
    with pytest.raises(ValueError, match="shape"):
        mask_to_sdf(np.zeros((128, 128), dtype=bool))


def test_corner_preserving_simplification_reduces_collinear_square_edges() -> None:
    square = (
        [(x, 0.0) for x in range(10)]
        + [(10.0, y) for y in range(10)]
        + [(x, 10.0) for x in range(10, 0, -1)]
        + [(0.0, y) for y in range(10, 0, -1)]
    )
    assert len(_simplify_closed(square, epsilon=0.6)) == 4


@pytest.mark.parametrize(("char", "minimum_iou"), [("帝", 0.97), ("鬱", 0.94)])
def test_svg_roundtrip_iou(renderer: GlyphSDFRenderer, char: str, minimum_iou: float) -> None:
    original = renderer.render_mask(char)
    sdf = renderer.render(char)
    svg = sdf_to_svg(sdf)
    assert 'fill-rule="evenodd"' in svg
    reconstructed = rasterise_svg(svg)
    metrics = roundtrip_metrics(original, reconstructed)
    assert metrics.iou > minimum_iou


def test_original_glyph_enclosed_space_counts(renderer: GlyphSDFRenderer) -> None:
    assert mask_metrics(renderer.render_mask("口")).enclosed_spaces_4 == 1
    assert mask_metrics(renderer.render_mask("田")).enclosed_spaces_4 == 4


def test_mask_metrics_match_synthetic_shapes() -> None:
    ring = np.zeros((20, 20), dtype=bool)
    ring[3:17, 3:17] = True
    ring[6:14, 6:14] = False
    ring_stats = mask_metrics(ring)
    assert ring_stats.ink_components_4 == 1
    assert ring_stats.enclosed_spaces_4 == 1

    touching = np.zeros((20, 20), dtype=bool)
    touching[4:8, 4:8] = True
    touching[8:12, 4:8] = True
    assert mask_metrics(touching).ink_components_4 == 1
    assert mask_metrics(touching).ink_components_8 == 1


def test_cache_write_read_roundtrip(renderer: GlyphSDFRenderer, tmp_path: Path) -> None:
    codepoints = [ord("口"), ord("一")]
    prefix = tmp_path / "cache"
    data_path, metadata_path = build_sdf_cache(
        DEFAULT_FONT, prefix, codepoints=codepoints, workers=1
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["codepoints"] == sorted(codepoints)
    assert metadata["font_path"] == str(Path(DEFAULT_FONT))
    reader = SDFCacheReader(prefix)
    assert len(reader) == 2
    expected = np.stack([renderer.render_codepoint(cp) for cp in sorted(codepoints)])[:, None]
    np.testing.assert_allclose(reader.array.astype(np.float32), expected, atol=2e-3)
    tensor = reader.as_tensor()
    assert tuple(tensor.shape) == (2, 1, 128, 128)
    assert data_path.is_file()


def test_cache_order_and_values_are_stable_across_worker_counts(tmp_path: Path) -> None:
    if not Path(DEFAULT_FONT).is_file():
        pytest.skip("Source Han Sans font is not present")
    codepoints = [ord("女"), ord("一")]
    single = tmp_path / "single"
    parallel = tmp_path / "parallel"
    build_sdf_cache(DEFAULT_FONT, single, codepoints=codepoints, workers=1)
    build_sdf_cache(DEFAULT_FONT, parallel, codepoints=codepoints, workers=2)
    a, b = SDFCacheReader(single), SDFCacheReader(parallel)
    assert a.metadata["codepoints"] == b.metadata["codepoints"] == sorted(codepoints)
    np.testing.assert_array_equal(a.array, b.array)


def test_cache_paths_accept_either_sidecar_name() -> None:
    prefix = Path("data/cache/example")
    assert cache_paths(prefix) == cache_paths(Path("data/cache/example.fp16.mmap"))
    assert cache_paths(prefix) == cache_paths(Path("data/cache/example.meta.json"))


def test_failed_cache_preflight_preserves_existing_pair(tmp_path: Path) -> None:
    if not Path(DEFAULT_FONT).is_file():
        pytest.skip("Source Han Sans font is not present")
    prefix = tmp_path / "cache"
    data_path, meta_path = build_sdf_cache(
        DEFAULT_FONT, prefix, codepoints=[ord("一")], workers=1
    )
    data_before = data_path.read_bytes()
    metadata_before = meta_path.read_bytes()
    with pytest.raises((FileNotFoundError, OSError)):
        build_sdf_cache(tmp_path / "missing.otf", prefix, codepoints=[ord("一")], workers=2)
    assert data_path.read_bytes() == data_before
    assert meta_path.read_bytes() == metadata_before


def test_roundtrip_metrics_equal_masks_have_zero_displacement() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 12:25] = True
    metrics = roundtrip_metrics(mask, mask)
    assert metrics.iou == 1.0
    assert metrics.boundary_displacement_mean_px == 0.0
    assert metrics.boundary_displacement_p95_px == 0.0
