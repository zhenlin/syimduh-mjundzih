"""Tests for the self-contained matched-noise comparison page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.flow_comparison import write_comparison


V22_DIRS = (
    "24k-empirical",
    "40k-empirical-cfg1",
    "40k-empirical-cfg135",
    "40k-strokes-none",
)


def _make_samples(directory: Path, *, seed: int = 20261212, step: int = 40_000, count: int = 64):
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    eval_samples = []
    for index in range(count):
        name = f"sample_{index:04d}.svg"
        (directory / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><title>glyph {index}</title><path d="M0 0L8 8"/></svg>',
            encoding="utf-8",
        )
        entries.append({"index": index, "svg": name, "target_strokes": 17 + index % 3})
        eval_samples.append({
            "index": index,
            "target_strokes": 17 + index % 3,
            "coherence": {"edge_px": 1351 + index, "raw_low_grad_frac": 0.05 + index / 1000},
        })
    sampling = {
        "global_step": step,
        "seed": seed,
        "batch_size": 16,
        "samples": {"count": count, "samples": entries},
    }
    (directory / "sampling.json").write_text(json.dumps(sampling), encoding="utf-8")
    (directory / "eval_summary.json").write_text(json.dumps({"samples": eval_samples}), encoding="utf-8")


def test_write_comparison_embeds_svgs_and_writes_64_aligned_v22_rows(tmp_path):
    for i, name in enumerate(V22_DIRS):
        _make_samples(tmp_path / name, step=24_000 if i == 0 else 40_000)

    output = write_comparison(tmp_path)
    page = output.read_text(encoding="utf-8")
    assert output == tmp_path / "comparison.html"
    assert page.count('<tr id="sample-') == 64
    assert page.count("data:image/svg+xml;base64,") == 64 * 4
    assert "Shallow gradient 5.00%" in page
    assert "Target 17 strokes" in page
    assert "Boundary edges 1351" in page
    for sample_id in ("0035", "0036", "0037", "0045", "0046", "0057"):
        assert f'href="#sample-{sample_id}"' in page
        assert f'<tr id="sample-{sample_id}">' in page
    assert "position: sticky" in page
    assert "../" not in page


def test_write_comparison_adds_matched_baseline_column(tmp_path):
    for name in V22_DIRS:
        _make_samples(tmp_path / name)
    baseline = tmp_path / "baseline-v21"
    _make_samples(baseline, step=40_000)

    page = write_comparison(tmp_path, baseline=baseline).read_text(encoding="utf-8")
    assert "v2.1 baseline at step 40000" in page
    assert page.count("data:image/svg+xml;base64,") == 64 * 5


def test_write_comparison_rejects_misaligned_study_or_baseline(tmp_path):
    for name in V22_DIRS:
        _make_samples(tmp_path / name)
    meta_path = tmp_path / "40k-empirical-cfg135" / "sampling.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["seed"] = 7
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="not aligned"):
        write_comparison(tmp_path)


def test_write_comparison_rejects_nonsequential_sample_indices(tmp_path):
    for name in V22_DIRS:
        _make_samples(tmp_path / name)
    meta_path = tmp_path / V22_DIRS[0] / "sampling.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["samples"]["samples"][7]["index"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="indices"):
        write_comparison(tmp_path)
