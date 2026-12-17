"""Fast offline tests for SVG shape filtering and visual novelty screening."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sdmd.curation.filter import (
    ShapeBounds,
    calibrate_contour_coherence_thresholds,
    count_components_and_specks,
    evaluate_contour_coherence,
    evaluate_shape,
    rerender_svg_to_sdf,
)
from sdmd.curation.novelty import (
    calibrate_novelty_threshold,
    deduplicate_batch,
    majority_pool_64,
    robust_iou_against_reference,
)
from sdmd.glyph.vectorise import sdf_to_svg


def _rect_sdf(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    sdf = np.full((128, 128), -1.0, dtype=np.float32)
    sdf[y0:y1, x0:x1] = 0.5
    return sdf


def test_shape_filter_rejects_blank_and_specks_and_accepts_clean_svg():
    bounds = ShapeBounds(ink_lo=0.05, ink_hi=0.50, comp_lo=1.0, comp_hi=8.0, max_specks=2)

    blank = np.full((128, 128), -1.0, dtype=np.float32)
    res_blank = evaluate_shape(blank, bounds)
    assert not res_blank.well_formed
    assert "blank" in res_blank.failure_reasons

    # Clean rectangle round-tripped through SVG
    clean = _rect_sdf(24, 104, 32, 96)
    svg = sdf_to_svg(clean)
    _, rerendered = rerender_svg_to_sdf(svg)
    res_clean = evaluate_shape(rerendered, bounds, raw_sdf_for_specks=clean)
    assert res_clean.well_formed
    assert res_clean.components_ge_4px == 1
    assert res_clean.micro_specks_lt_4px == 0

    # Add 3 isolated 1px specks to the raw SDF -> must fail excess_specks
    speckled = clean.copy()
    speckled[4, 4] = 0.5
    speckled[4, 10] = 0.5
    speckled[4, 16] = 0.5
    comps, specks = count_components_and_specks(speckled > 0)
    assert comps == 1 and specks == 3
    res_speck = evaluate_shape(rerendered, bounds, raw_sdf_for_specks=speckled)
    assert not res_speck.well_formed
    assert "excess_specks" in res_speck.failure_reasons


def test_robust_novelty_catches_shifted_duplicate_and_deduplicates():
    # Three distinct shapes + a shifted copy of shape 0
    s0 = _rect_sdf(20, 100, 20, 44) > 0
    s1 = _rect_sdf(20, 44, 20, 100) > 0
    s2 = _rect_sdf(80, 104, 20, 100) > 0
    s0_shifted = _rect_sdf(22, 102, 22, 46) > 0  # +2px shift at 128² = +1px at 64²

    refs_64 = majority_pool_64(torch.from_numpy(np.stack([s0, s1, s2])))
    queries_64 = majority_pool_64(torch.from_numpy(np.stack([s0, s0_shifted, s2])))

    max_iou, nn_idx = robust_iou_against_reference(queries_64, refs_64, max_shift=2)
    assert nn_idx.tolist() == [0, 0, 2]
    assert float(max_iou[0]) >= 0.99
    assert float(max_iou[1]) >= 0.99

    tau = calibrate_novelty_threshold(refs_64, cluster_ids=[10, 20, 30], sample_size=3, max_shift=2)
    assert 0.0 <= tau < 0.8

    # Deduplication keeps first s0, drops shifted copy of s0, keeps s2
    keep = deduplicate_batch(queries_64, threshold=0.85, max_shift=2)
    assert keep == [True, False, True]


def test_contour_coherence_reports_edge_complexity_and_calibrated_metrics():
    clean = np.tile(np.linspace(-0.5, 0.5, 128, dtype=np.float32), (128, 1))
    thresholds = {"low": {"raw_p99": 1.0, "rerender_p99": 1.0}}
    result = evaluate_contour_coherence(clean, clean, thresholds)
    assert result.edge_px == 128
    assert result.complexity_band == "low"
    assert result.raw_contour_grad_mean is not None
    assert result.raw_low_grad_frac == 1.0
    assert result.rerender_low_grad_frac == 1.0
    assert result.is_coherent is True


def test_contour_coherence_handles_missing_and_empty_contours():
    blank = np.full((128, 128), -1.0, dtype=np.float32)
    missing = evaluate_contour_coherence(blank)
    assert missing.edge_px == 0
    assert missing.complexity_band == "low"
    assert missing.raw_low_grad_frac is None
    assert missing.rerender_low_grad_frac is None
    assert missing.is_coherent is None

    thresholds = {"low": {"raw_p99": 0.2, "rerender_p99": 0.2}}
    with_limits = evaluate_contour_coherence(blank, blank, thresholds)
    assert with_limits.is_coherent is None


def test_contour_calibration_is_chunked_and_handles_empty_bands():
    low = np.tile(np.linspace(-0.5, 0.5, 128, dtype=np.float32), (128, 1))
    thresholds = calibrate_contour_coherence_thresholds(np.stack([low]), chunk_size=1)
    assert thresholds["low"]["raw_p99"] == 1.0
    assert thresholds["low"]["rerender_p99"] == 1.0
    assert thresholds["overall"]["raw_p99"] == 1.0
    assert thresholds["medium"]["raw_p99"] is None
    assert thresholds["long_tail"]["rerender_p99"] is None


@pytest.mark.parametrize("edges,band", [
    (1050, "low"), (1052, "medium"), (1350, "medium"), (1352, "long_tail"),
])
def test_coherence_uses_only_the_assigned_band(edges, band):
    # Stack disjoint horizontal rectangles, each with perimeter 2*(width+1).
    sdf = np.full((128, 128), -1., dtype=np.float32)
    pairs = edges // 2
    for i in range(6):
        width = pairs // 6 + (i < pairs % 6) - 1
        sdf[4 + 8*i, 3:3+width] = 0.1
    thresholds = {band: {"raw_p99": 0., "rerender_p99": 1.}}
    c = evaluate_contour_coherence(sdf, sdf, thresholds)
    assert (c.edge_px, c.complexity_band) == (edges, band)
    assert c.raw_low_grad_frac > 0 and not c.is_coherent
    assert evaluate_contour_coherence(sdf, None, thresholds).is_coherent is None


def test_flow_evaluation_keeps_diagnostics_separate(tmp_path, monkeypatch):
    from sdmd.model.flow_sampler import save_samples
    from tests.test_stroke_conditioning import _make_data
    from tools import eval_flow_samples as evaluation

    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    data, prefix, _, _ = _make_data(tmp_path)
    manifest = tmp_path / "g0.json"
    manifest.write_text(json.dumps({
        "split_sha256": evaluation.sha256_file(data / "characters_v2.parquet")
    }))
    source = tmp_path / "samples"
    raw = torch.from_numpy(_rect_sdf(20, 102, 31, 70)).clamp_max(0.1)
    samples = save_samples(raw[None, None], source)
    (source / "sampling.json").write_text(json.dumps({"samples": samples, "target_strokes": [23]}))
    args = evaluation._parser().parse_args([
        "--device", "cpu", "--samples-dir", str(source), "--data-dir", str(data),
        "--sdf-cache", str(prefix), "--g0-manifest", str(manifest),
        "--novelty-threshold", "0.86", "--orientation-match",
    ])
    monkeypatch.setattr(evaluation, "load_unihan", lambda _: {})
    monkeypatch.setattr(evaluation, "_load_frozen_reader", lambda *args: (None, None, "test", .75))
    monkeypatch.setattr(evaluation, "_score_reader", lambda reader, inv, x, device: {
        "top5_mass": [.75]*len(x), "s_max": [.6]*len(x), "normalised_rime_entropy": [.3]*len(x),
        "top5": [[{"syllable": "ā", "prob": .6}]]*len(x),
    })
    monkeypatch.setattr(evaluation, "calibrate_contour_coherence_thresholds", lambda cache: {
        band: {"raw_p99": 0., "rerender_p99": 0.} for band in ("low", "medium", "long_tail", "overall")
    })
    monkeypatch.setattr(evaluation.ShapeBounds, "from_cache", lambda _: ShapeBounds(0, 1, 0, 10))
    args.roundtrip_report = tmp_path / "absent.json"
    result = evaluation.run(args)
    assert result["samples"][0]["target_strokes"] == 23
    assert result["samples"][0]["orientation"]["codepoint"] > 0
    assert result["by_complexity_band"]["low"]["sample_count"] == 1
    assert result["by_target_strokes"]["17+"]["sample_count"] == 1
    assert result["by_target_strokes"]["17+"]["mean_edge_px"] == result["samples"][0]["coherence"]["edge_px"]
    assert result["by_complexity_band"]["long_tail"]["mean_top5_mass"] is None
    assert result["coherence"]["coherent"] == 0
    assert result["samples"][0]["coherence"]["is_coherent"] is False
    assert result["funnel"]["readable_inventive"] == 1
    (source / samples["raw_sdf"]).unlink()
    (source / "sampling.json").write_text(json.dumps({"samples": samples}))
    no_raw = evaluation.run(args)
    assert no_raw["by_target_strokes"] is None
    assert no_raw["coherence"]["coherent_measured"] == 0
    assert no_raw["metrics"]["raw_sdf_top5_mass_mean"] is None
    assert no_raw["funnel"] == result["funnel"]
