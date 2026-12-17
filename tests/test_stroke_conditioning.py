"""Stroke bucket and FlowDataset conditioning tests."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.flow_data import FlowDataset
from sdmd.glyph.cache import cache_paths
from sdmd.phonology.inventory import _write_spec
from sdmd.phonology.strokes import (
    MAX_STROKE_COUNT,
    NUM_STROKE_TOKENS,
    STROKE_NULL,
    bucket_to_label,
    parse_stroke_spec,
    stroke_count_to_bucket,
)
from sdmd.types import SyllableInventorySpec


def _make_data(tmp_path):
    cps = [0x4E00, 0x4E01, 0x4E02]
    rows = [
        {"codepoint": cps[0], "glyph_cache_idx": 2, "split": "train", "total_strokes": 4,
         "variant_cluster_id": 1, "mmah_type": "pictophonetic",
         "mmah_semantic": chr(cps[2]), "mmah_phonetic": chr(cps[0])},
        {"codepoint": cps[1], "glyph_cache_idx": 0, "split": "train", "total_strokes": 17,
         "variant_cluster_id": 2, "mmah_type": "pictophonetic",
         "mmah_semantic": chr(cps[0]), "mmah_phonetic": chr(cps[2])},
        {"codepoint": cps[2], "glyph_cache_idx": 1, "split": "val_in", "total_strokes": None,
         "variant_cluster_id": 3, "mmah_type": "pictophonetic",
         "mmah_semantic": chr(cps[0]), "mmah_phonetic": chr(cps[1])},
    ]
    table = tmp_path / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table)
    data, meta = cache_paths(tmp_path / "cache")
    cache = np.stack([np.full((1, 128, 128), i / 8, dtype=np.float16) for i in range(3)])
    cache.tofile(data)
    meta.write_text(json.dumps({"dtype": "float16", "shape": cache.shape, "codepoints": cps[1:] + cps[:1]}))
    for key in ("mandarin", "middle_chinese"):
        _write_spec(SyllableInventorySpec(key, ("a",), ("f",), (1,), torch.zeros((1, 1), dtype=torch.long)),
                    tmp_path / f"inventory_{key}.parquet")
    (tmp_path / "heldout_syllables_mandarin.txt").write_text("a\n")
    ids = tmp_path / "ids.tsv"
    ids.write_text(f"U+{cps[0]:04X}\t{chr(cps[0])}\t⿰{chr(cps[2])}{chr(cps[0])}\n"
                   f"U+{cps[1]:04X}\t{chr(cps[1])}\t⿰{chr(cps[0])}{chr(cps[2])}\n")
    return tmp_path, tmp_path / "cache", ids, cps


def test_stroke_count_buckets_and_labels():
    assert (MAX_STROKE_COUNT, STROKE_NULL, NUM_STROKE_TOKENS) == (32, 32, 33)
    assert [stroke_count_to_bucket(n) for n in (1, 2, 31, 32, 33)] == [0, 1, 30, 31, 31]
    assert stroke_count_to_bucket(None) == STROKE_NULL
    assert stroke_count_to_bucket(0) == STROKE_NULL
    assert [bucket_to_label(n) for n in (0, 30, 31, 32)] == ["1", "31", "32+", "null"]
    with pytest.raises(ValueError):
        bucket_to_label(33)


@pytest.mark.parametrize(("spec", "expected"), [
    ("auto", {"mode": "auto"}), ("empirical", {"mode": "empirical"}),
    ("none", {"mode": "none"}), ("1", {"mode": "exact", "count": 1}),
    ("32", {"mode": "exact", "count": 32}),
    ("6:11", {"mode": "range", "lo": 6, "hi": 11}),
    ("uniform:17:32", {"mode": "uniform", "lo": 17, "hi": 32}),
])
def test_parse_stroke_spec(spec, expected):
    assert parse_stroke_spec(spec) == expected


@pytest.mark.parametrize("spec", ["", "0", "33", "1.5", "1:0", "5:4", "1:2:3", "uniform:2", "uniform:4:3"])
def test_parse_stroke_spec_rejects_invalid_values(spec):
    with pytest.raises(ValueError):
        parse_stroke_spec(spec)


def test_flow_dataset_stroke_conditions_keep_train_and_pair_order(tmp_path):
    data, cache, ids, cps = _make_data(tmp_path)
    plain = FlowDataset(data, cache, mode="unconditional")
    assert len(plain) == 2
    assert "stroke_mode" not in plain.population
    assert plain.batch([0], torch.device("cpu"))[1] == {}

    conditioned = FlowDataset(data, cache, mode="unconditional", stroke_mode="condition")
    assert conditioned.population["codepoints"] == cps[:2]
    assert conditioned.population["stroke_mode"] == "condition"
    assert conditioned.population["stroke_histogram_all"] == [0, 0, 0, 1] + [0] * 12 + [1] + [0] * 16
    assert conditioned.population["stroke_histogram_all"][31] == 0
    assert conditioned.population["stroke_histogram_all"][32] == 0
    assert conditioned.population["stroke_histogram_traditional"] == conditioned.population["stroke_histogram_all"][:32]
    _, labels = conditioned.batch([1, 0], torch.device("cpu"))
    assert labels["stroke_bucket"].tolist() == [16, 3]

    # Pair targets are intentionally in the reverse order from the train table.
    pairs = data / "pairs.npz"
    np.savez(pairs, split_sha256=conditioned.split_sha256, pair_ids=["first", "second"],
             layout_sdf=np.zeros((2, 1, 128, 128), dtype=np.float32), codepoints=[cps[1], cps[0]])
    paired = FlowDataset(data, cache, mode="layout_refiner", pairs=pairs, ids_path=ids,
                         stroke_mode="condition")
    assert paired.population["codepoints"] == [cps[1], cps[0]]
    _, pair_labels = paired.batch([0, 1], torch.device("cpu"))
    assert pair_labels["stroke_bucket"].tolist() == [16, 3]
    assert pair_labels["layout_sdf"].shape == (2, 1, 128, 128)


def test_flow_dataset_rejects_unknown_stroke_mode(tmp_path):
    data, cache, _, _ = _make_data(tmp_path)
    with pytest.raises(ValueError, match="unknown stroke_mode"):
        FlowDataset(data, cache, mode="unconditional", stroke_mode="bad")
