"""Check the report, including the artefacts used for the topology decision."""

import json
import pickle

import pytest

from sdmd.glyph.cache import build_sdf_cache
from sdmd.glyph.metrics import mask_metrics
from sdmd.glyph.sdf import DEFAULT_FONT, GlyphSDFRenderer
from tools.sdf_roundtrip_report import _sample_indices, build_report


def test_sample_uses_all_stroke_bands():
    strokes = [1, 2, 3, 4, 5, 10, 14, 16, 24, None]
    indices = _sample_indices(strokes, 6)
    assert indices == _sample_indices(strokes, 6)
    assert len(indices) == 6
    assert indices[1:] == [5, 6, 7, 8, 9]
    with pytest.raises(ValueError):
        _sample_indices(strokes, 0)


@pytest.mark.skipif(not DEFAULT_FONT.is_file(), reason="requires the local font")
def test_report_calibrates_on_real_masks_and_writes_sheet(tmp_path):
    cp = ord("鬱")
    source = tmp_path / "unihan.p"
    source.write_bytes(pickle.dumps({cp: {"kTotalStrokes": ("29",)}}))
    prefix = tmp_path / "cache"
    build_sdf_cache(out=prefix, codepoints=[cp])
    report = build_report(prefix, output_dir=tmp_path, unihan_path=source)
    assert json.loads((tmp_path / "roundtrip_report.json").read_text(encoding="utf-8")) == report
    assert (tmp_path / "worst_cases.png").stat().st_size > 0
    stats = report["strata_percentiles"]["21+"]
    original = mask_metrics(GlyphSDFRenderer().render_mask(chr(cp)))
    assert stats["n"] == report["dense_n"] == 1
    assert stats["ink_fraction"]["0.5"] == original.ink_fraction
    assert stats["ink_components_8"]["99.5"] == original.ink_components_8
    assert stats["topology_changed_fraction"] == report["dense_topology_changed_fraction"]
    assert report["dense_topology_fallback_trigger"] == report["glyphs"][0]["topology_changed"]
