"""Offline CLI checks for the pre-freeze visual duplicate audit."""

from __future__ import annotations

import csv
import json
import sys
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sdmd.glyph.cache import cache_paths
from tools import audit_visual_duplicates as audit


def _write_inputs(tmp_path):
    prefix = tmp_path / "cache" / "tiny"
    data_path, metadata_path = cache_paths(prefix)
    data_path.parent.mkdir(parents=True)
    codepoints = [0x4E00 + index for index in range(6)]
    masks = np.memmap(data_path, dtype=np.float16, mode="w+", shape=(6, 1, 128, 128))
    masks[:] = -1
    for index in range(6):
        masks[index, 0, 12 + index:20 + index, 15:24] = 1
    masks.flush()
    del masks
    metadata_path.write_text(json.dumps({
        "shape": [6, 1, 128, 128], "dtype": "float16", "codepoints": codepoints,
    }), encoding="utf-8")
    rows = {
        "codepoint": codepoints,
        "glyph_cache_idx": list(range(6)),
        "split": ["train", "train", "val_in", "test_strict", "pilot_heldout", "quarantine"],
        "variant_cluster_id": [100, 101, 102, 103, 104, 105],
        "mandarin_label_should_not_be_read": ["private"] * 6,
    }
    table_path = tmp_path / "characters.parquet"
    pq.write_table(pa.table(rows), table_path)
    return prefix, table_path, codepoints


def test_cli_searches_all_evaluation_splits_and_writes_review_outputs(tmp_path, monkeypatch):
    prefix, table_path, codepoints = _write_inputs(tmp_path)
    output = tmp_path / "report"
    run_dir = tmp_path / "run"
    monkeypatch.setenv("SDMD_RUN_DIR", str(run_dir))
    calls = {}

    def fake_search(masks, train_indices, query_indices, **kwargs):
        calls["shape"] = masks.shape
        calls["train"] = train_indices
        calls["query"] = query_indices
        calls["kwargs"] = kwargs
        return [
            (2, 0, 0.95, 1, -1, False),
            (3, 1, 0.99, 0, 0, True),
            (4, 0, 0.80, 0, 0, False),
        ]

    fake_module = types.ModuleType("sdmd.eval.visual_duplicates")
    fake_module.search_duplicates = fake_search
    monkeypatch.setitem(sys.modules, "sdmd.eval.visual_duplicates", fake_module)
    assert audit.main([
        "--sdf-cache", str(prefix), "--split-table", str(table_path),
        "--neighbours", "1", "--shift", "4", "--batch-size", "2",
        "--review-iou", "0.9", "--device", "cpu", "--out-dir", str(output),
    ]) == 0

    assert calls["shape"] == (6, 128, 128)
    assert calls["train"] == [0, 1]
    assert calls["query"] == [2, 3, 4]  # Includes pilot; skips quarantine.
    assert calls["kwargs"]["device"].type == "cpu"
    assert calls["kwargs"]["neighbours"] == 1
    summary = json.loads((output / "visual_summary.json").read_text(encoding="utf-8"))
    assert summary["inputs"]["split_table_sha256"]
    assert summary["coverage"]["evaluation_rows_including_pilot"] == 3
    assert summary["coverage"]["per_split"]["pilot_heldout"]["searched_queries"] == 1
    assert summary["coverage"]["per_split"]["quarantine"]["searched_queries"] == 0
    assert summary["pairs"]["returned_before_threshold"] == 3
    assert summary["pairs"]["exact_unshifted_before_threshold"] == 1
    assert summary["pairs"]["at_or_above_review_iou"] == 2
    assert summary["pairs"]["best_iou"] == 0.99
    with (output / "visual_pairs.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 2
    assert {pair["query_codepoint"] for pair in pairs} == {f"U+{codepoints[2]:04X}", f"U+{codepoints[3]:04X}"}
    assert (output / "visual_review/duplicates_001.png").is_file()
    assert (run_dir / "visual_summary.json").read_bytes() == (output / "visual_summary.json").read_bytes()


def test_cli_fails_closed_on_split_integrity_or_incomplete_search(tmp_path):
    prefix, table_path, _ = _write_inputs(tmp_path)
    rows = pq.read_table(table_path).to_pydict()
    rows["split"][1] = "mystery"
    pq.write_table(pa.table(rows), table_path)
    try:
        audit.audit_visual_duplicates(prefix, table_path, device="cpu", search_fn=lambda *a, **kw: [])
    except ValueError as error:
        assert "unknown split" in str(error)
    else:
        raise AssertionError("unknown split should be rejected")

    rows["split"][1] = "train"
    pq.write_table(pa.table(rows), table_path)
    try:
        audit.audit_visual_duplicates(prefix, table_path, neighbours=1, device="cpu", search_fn=lambda *a, **kw: [])
    except ValueError as error:
        assert "incomplete per-query coverage" in str(error)
    else:
        raise AssertionError("missing neighbour results should be rejected")


def test_cli_smoke_with_real_cpu_search_exact_and_translated_masks(tmp_path):
    prefix = tmp_path / "cache" / "real-search"
    data_path, metadata_path = cache_paths(prefix)
    data_path.parent.mkdir(parents=True)
    codepoints = [0x4E10, 0x4E11, 0x4E12]
    masks = np.memmap(data_path, dtype=np.float16, mode="w+", shape=(3, 1, 128, 128))
    masks[:] = -1
    masks[0, 0, 32:40, 44:52] = 1
    masks[1] = masks[0]
    masks[2, 0, 34:42, 44:52] = 1
    masks.flush()
    del masks
    metadata_path.write_text(json.dumps({
        "shape": [3, 1, 128, 128], "dtype": "float16", "codepoints": codepoints,
    }), encoding="utf-8")
    table_path = tmp_path / "characters.parquet"
    pq.write_table(pa.table({
        "codepoint": codepoints,
        "glyph_cache_idx": [0, 1, 2],
        "split": ["train", "val_in", "test_in"],
        "variant_cluster_id": [201, 202, 203],
    }), table_path)
    output = tmp_path / "real-report"

    assert audit.main([
        "--sdf-cache", str(prefix), "--split-table", str(table_path),
        "--neighbours", "1", "--shift", "4", "--device", "cpu",
        "--review-iou", "0.9", "--out-dir", str(output),
    ]) == 0

    summary = json.loads((output / "visual_summary.json").read_text(encoding="utf-8"))
    assert summary["pairs"]["returned_before_threshold"] == 2
    assert summary["pairs"]["exact_unshifted_before_threshold"] == 1
    assert summary["pairs"]["at_or_above_review_iou"] == 2
    with (output / "visual_pairs.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    by_query = {pair["query_codepoint"]: pair for pair in pairs}
    assert by_query["U+4E11"]["exact_unshifted"] == "True"
    assert by_query["U+4E12"]["iou"] == "1.0"
    assert abs(int(by_query["U+4E12"]["dy"])) == 2
