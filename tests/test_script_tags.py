"""Offline tests for Unihan script classification and FlowDataset script modes."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.flow_data import FlowDataset
from sdmd.phonology.script import (
    SCRIPT_SIMPLIFIED_ONLY,
    SCRIPT_TRADITIONAL_VALID,
    classify_codepoint_script,
    classify_codepoints,
    is_tw_standard_traditional,
    load_unihan,
)


def _synthetic_unihan() -> dict[str, dict]:
    return {
        # Standard Traditional with simplified variant
        "U+798D": {"kSimplifiedVariant": ("U+7978",), "kBigFive": "BAD7", "kIRG_TSource": "T1-697E", "kRSUnicode": ("113.9",)},
        # Simplified counterpart (no BigFive / T1 / T2)
        "U+7978": {"kTraditionalVariant": ("U+798D",), "kIRG_GSource": "G0-3B76", "kRSUnicode": ("113.7",)},
        # Simplified present in HKSCS and T3 (must still be simplified-only)
        "U+4F1A": {"kTraditionalVariant": ("U+6703",), "kHKSCS": "88A1", "kIRG_TSource": "T3-2275", "kIRG_GSource": "G0-3B61", "kRSUnicode": ("9.4",)},
        # Simplified radical apostrophe
        "U+8D1E": {"kTraditionalVariant": ("U+8C9E",), "kRSUnicode": ("154'.2",)},
        # Singapore simplified without T-source or variant link
        "U+35F7": {"kIRG_GSource": "GS-234F", "kRSUnicode": ("30.4",)},
        # Shared Traditional character that absorbed a merger (in BigFive/T1)
        "U+80E1": {"kTraditionalVariant": ("U+9B0D",), "kBigFive": "AD4A", "kIRG_TSource": "T1-532A", "kRSUnicode": ("130.5",)},
        # Shared character without variant links
        "U+6566": {"kBigFive": "B4B0", "kIRG_TSource": "T1-5F55", "kRSUnicode": ("66.8",)},
    }


def test_synthetic_script_classification_rules():
    unihan = _synthetic_unihan()
    assert is_tw_standard_traditional(unihan["U+798D"]) is True
    assert is_tw_standard_traditional(unihan["U+4F1A"]) is False
    assert classify_codepoint_script(unihan, 0x798D) == SCRIPT_TRADITIONAL_VALID
    assert classify_codepoint_script(unihan, 0x7978) == SCRIPT_SIMPLIFIED_ONLY
    assert classify_codepoint_script(unihan, 0x4F1A) == SCRIPT_SIMPLIFIED_ONLY
    assert classify_codepoint_script(unihan, 0x8D1E) == SCRIPT_SIMPLIFIED_ONLY
    assert classify_codepoint_script(unihan, 0x35F7) == SCRIPT_SIMPLIFIED_ONLY
    assert classify_codepoint_script(unihan, 0x80E1) == SCRIPT_TRADITIONAL_VALID
    assert classify_codepoint_script(unihan, 0x6566) == SCRIPT_TRADITIONAL_VALID
    # Standalone simplified positional allographs
    for ch in "饣钅纟讠丬":
        assert classify_codepoint_script({}, ord(ch)) == SCRIPT_SIMPLIFIED_ONLY


def test_real_unihan_script_tags():
    path = Path("data/unihan.p")
    if not path.exists():
        pytest.skip("local data/unihan.p is absent")
    unihan = load_unihan(path)
    traditional_valid = "楇禍裝娤會䲴奌貞純鐘蘆傾敦度胡咸栗系丰里后"
    simplified_only = "祸装会贞纯纨纽钟芦倾广呙壮丬卢"
    for ch in traditional_valid:
        assert classify_codepoint_script(unihan, ord(ch)) == SCRIPT_TRADITIONAL_VALID, f"expected traditional for {ch}"
    for ch in simplified_only:
        assert classify_codepoint_script(unihan, ord(ch)) == SCRIPT_SIMPLIFIED_ONLY, f"expected simplified for {ch}"
    assert len(classify_codepoints(unihan, (ord(ch) for ch in traditional_valid))) == len(traditional_valid)


def _write_mini_flow_data(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    cache_prefix = tmp_path / "cache" / "sdf"
    cache_prefix.parent.mkdir()
    cps = [0x4F1A, 0x6566, 0x7978, 0x798D]
    mmap = np.memmap(f"{cache_prefix}.fp16.mmap", dtype=np.float16, mode="w+", shape=(len(cps), 1, 128, 128))
    mmap[:] = -1.0
    mmap.flush()
    del mmap
    Path(f"{cache_prefix}.meta.json").write_text(
        json.dumps({"shape": [len(cps), 1, 128, 128], "dtype": "float16", "codepoints": cps}),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({
            "codepoint": cps,
            "glyph_cache_idx": list(range(len(cps))),
            "split": ["train"] * len(cps),
            "mandarin_primary_idx": [0, 0, 0, 0],
            "mc_syll_idxs": [[0], [0], [0], [0]],
            "radical_idx": [0, 0, 0, 0],
        }),
        data_dir / "characters_v2.parquet",
    )
    from sdmd.phonology.inventory import _write_spec
    from sdmd.types import SyllableInventorySpec

    _write_spec(
        SyllableInventorySpec("mandarin", ("a1",), ("initial_idx", "tone_idx"), (1, 1), torch.zeros((1, 2), dtype=torch.long)),
        data_dir / "inventory_mandarin.parquet",
    )
    _write_spec(
        SyllableInventorySpec("middle_chinese", ("A",), ("initial_idx", "tone_idx"), (1, 1), torch.zeros((1, 2), dtype=torch.long)),
        data_dir / "inventory_middle_chinese.parquet",
    )
    (data_dir / "heldout_syllables_mandarin.txt").write_text("", encoding="utf-8")
    unihan_path = tmp_path / "unihan.p"
    with unihan_path.open("wb") as stream:
        pickle.dump(_synthetic_unihan(), stream)
    return data_dir, cache_prefix, unihan_path


def test_flow_dataset_script_modes(tmp_path: Path):
    data_dir, cache_prefix, unihan_path = _write_mini_flow_data(tmp_path)

    ds_none = FlowDataset(data_dir, cache_prefix, mode="unconditional")
    assert len(ds_none) == 4
    _, cond_none = ds_none.batch([0, 1], torch.device("cpu"))
    assert "script_tag" not in cond_none
    assert "script_mode" not in ds_none.population

    ds_cond = FlowDataset(
        data_dir, cache_prefix, mode="unconditional",
        script_mode="condition", unihan_path=unihan_path,
    )
    assert len(ds_cond) == 4
    assert ds_cond.population["script_mode"] == "condition"
    assert ds_cond.population["script_counts"] == {"traditional_valid": 2, "simplified_only": 2}
    _, cond = ds_cond.batch([0, 1, 2, 3], torch.device("cpu"))
    assert cond["script_tag"].tolist() == [1, 0, 1, 0]

    ds_filt = FlowDataset(
        data_dir, cache_prefix, mode="unconditional",
        script_mode="filter-traditional", unihan_path=unihan_path,
    )
    assert len(ds_filt) == 2
    assert ds_filt.population["codepoints"] == [0x6566, 0x798D]
    _, cond_filt = ds_filt.batch([0, 1], torch.device("cpu"))
    assert "script_tag" not in cond_filt

    with pytest.raises(ValueError, match="unknown script_mode"):
        FlowDataset(data_dir, cache_prefix, mode="unconditional", script_mode="bad")
