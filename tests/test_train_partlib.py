"""Offline CPU tests for the part-library CLI, with a small invented corpus and invented ruler records."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from sdmd.phonology.inventory import _write_spec
from sdmd.types import SyllableInventorySpec
from tools import train_partlib

LEFT = "M 100 100 L 400 100 L 400 800 L 100 800 Z"
RIGHT = "M 600 100 L 900 100 L 900 800 L 600 800 Z"

TRAIN_CPS = [0x4F1A, 0x6566, 0x7978, 0x798D]
VAL_IN_CPS = [0x4E00, 0x4E01, 0x4E02, 0x4E03]
VAL_OOD_CPS = [0x4E04, 0x4E05, 0x4E06]


def _synthetic_unihan() -> dict[str, dict]:
    """Hand-written Unihan-style fields, sufficient for the Traditional filter."""
    return {
        "U+798D": {"kSimplifiedVariant": ("U+7978",), "kBigFive": "BAD7", "kIRG_TSource": "T1-697E", "kRSUnicode": ("113.9",)},
        "U+7978": {"kTraditionalVariant": ("U+798D",), "kIRG_GSource": "G0-3B76", "kRSUnicode": ("113.7",)},
        "U+4F1A": {"kTraditionalVariant": ("U+6703",), "kHKSCS": "88A1", "kIRG_TSource": "T3-2275", "kIRG_GSource": "G0-3B61", "kRSUnicode": ("9.4",)},
        "U+6566": {"kBigFive": "B4B0", "kIRG_TSource": "T1-5F55", "kRSUnicode": ("66.8",)},
    }


def _write_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write a processed directory, an SDF cache with validation rows, and a fake Unihan pickle."""
    data = tmp_path / "processed"
    data.mkdir()
    prefix = tmp_path / "cache" / "sdf"
    prefix.parent.mkdir()
    cps = TRAIN_CPS + VAL_IN_CPS + VAL_OOD_CPS
    splits = ["train"] * len(TRAIN_CPS) + ["val_in"] * len(VAL_IN_CPS) + ["val_ood"] * len(VAL_OOD_CPS)
    strokes = [4, 6, 9, 12] + [5, 6, 21, 4] + [7, 24, 12]
    mmap = np.memmap(f"{prefix}.fp16.mmap", dtype=np.float16, mode="w+", shape=(len(cps), 1, 128, 128))
    mmap[:] = -1.0
    for i in range(len(cps)):
        mmap[i, 0, 20:100, 20 + i:108] = 1.0
    mmap.flush()
    del mmap
    Path(f"{prefix}.meta.json").write_text(
        json.dumps({"shape": [len(cps), 1, 128, 128], "dtype": "float16", "codepoints": cps}),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({
            "codepoint": cps,
            "glyph_cache_idx": list(range(len(cps))),
            "split": splits,
            "total_strokes": strokes,
        }),
        data / "characters_v2.parquet",
    )
    _write_spec(
        SyllableInventorySpec("mandarin", ("a1",), ("initial_idx", "tone_idx"), (1, 1), torch.zeros((1, 2), dtype=torch.long)),
        data / "inventory_mandarin.parquet",
    )
    _write_spec(
        SyllableInventorySpec("middle_chinese", ("A",), ("initial_idx", "tone_idx"), (1, 1), torch.zeros((1, 2), dtype=torch.long)),
        data / "inventory_middle_chinese.parquet",
    )
    (data / "heldout_syllables_mandarin.txt").write_text("", encoding="utf-8")
    unihan = tmp_path / "unihan.p"
    with unihan.open("wb") as stream:
        pickle.dump(_synthetic_unihan(), stream)
    return data, prefix, unihan


def _args(tmp_path: Path, data: Path, prefix: Path, unihan: Path, out: Path, *extra: str):
    base = [
        "--data-dir", str(data), "--sdf-cache", str(prefix), "--unihan", str(unihan),
        "--out-dir", str(out), "--device", "cpu",
        "--mmah-dictionary", str(tmp_path / "absent_dictionary.jsonl"),
        "--mmah-graphics", str(tmp_path / "absent_graphics.jsonl"),
        "--steps", "4", "--batch-size", "2", "--num-prototypes", "8", "--prototype-size", "16",
        "--num-slots", "3", "--presence-warmup", "2", "--warmup-steps", "1",
        "--restart-interval", "1", "--restart-idle", "1", "--eval-every", "2", "--log-every", "1",
        "--eval-batch-size", "3", "--seed", "5",
    ]
    return train_partlib._parser().parse_args([*base, *extra])


def _ruler_records(tmp_path: Path) -> tuple[Path, Path]:
    """Invented Make Me a Hanzi-style records for the first validation glyph only."""
    dictionary = tmp_path / "dictionary.jsonl"
    graphics = tmp_path / "graphics.jsonl"
    dictionary.write_text(json.dumps({"character": chr(0x4E00), "decomposition": "⿰丨丨",
                                      "matches": [[0], [1]]}) + "\n", encoding="utf-8")
    graphics.write_text(json.dumps({"character": chr(0x4E00), "strokes": [LEFT, RIGHT]}) + "\n", encoding="utf-8")
    return dictionary, graphics


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_full_run_writes_every_output_and_measured_part_section(tmp_path):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "run"
    args = _args(tmp_path, data, prefix, unihan, out)
    args.mmah_dictionary, args.mmah_graphics = _ruler_records(tmp_path)
    result = train_partlib.run(args)
    assert result["global_step"] == 4
    for name in ("config.json", "population.json", "log.jsonl", "partlib.pt", "training_summary.json",
                 "segmentation_val.png", "library.png", "library_examples.png"):
        assert (out / name).exists(), name
    assert not (out / "profile.json").exists()

    population = _read_json(out / "population.json")
    assert population["codepoints"] == [0x6566, 0x798D]
    config = _read_json(out / "config.json")
    assert config["steps"] == 4 and config["corpus"] == "g0-train-traditional"
    assert config["num_prototypes"] == 8 and config["num_slots"] == 3

    log = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(1 for r in log if r.get("event") == "train") == 4
    assert any(r.get("event") == "restart" for r in log)
    assert any(r.get("event") == "validation" for r in log)
    assert all(math.isfinite(r["total"]) for r in log if r.get("event") == "train")

    checkpoint = torch.load(out / "partlib.pt", weights_only=False)
    assert {"model_state", "population_sha256", "num_prototypes", "num_slots"} <= checkpoint.keys()
    assert checkpoint["model_state"]["library.weight"].shape == (8, 1, 16, 16)

    summary = _read_json(out / "training_summary.json")
    assert summary["population_size"] == 2
    assert summary["validation_glyphs"] == {"val_in": 4, "val_ood": 3}
    assert summary["parameter_counts"]["library"] == 8 * 16 * 16
    assert summary["library"]["restart_events"] >= 1
    assert summary["library"]["prototypes"] == 8
    assert 0 < summary["library"]["perplexity"] <= 8
    assert math.isfinite(summary["final_losses"]["total"])
    for split in ("val_in", "val_ood"):
        evaluated = summary["evaluation"][split]
        assert evaluated["glyphs"] == summary["validation_glyphs"][split]
        assert evaluated["reconstruction"]["ink_iou"] is not None
        assert sum(int(v) for v in evaluated["present_parts"]["histogram"].values()) == evaluated["glyphs"]
        assert 0 <= evaluated["present_parts"]["mean"] <= 3

    part = summary["evaluation"]["val_in"]["part_discovery"]
    assert part["status"] == "measured" and part["reason"] is None
    assert part["scored_glyphs"] == 1
    assert set(part["methods"]) == set(train_partlib.METHODS)
    assert part["by_operator"]["⿰"]["glyphs"] == 1
    assert summary["evaluation"]["val_ood"]["part_discovery"]["scored_glyphs"] == 0

    purity = summary["evaluation"]["val_in"]["purity"]
    assert purity["status"] == "measured"
    assert "weighted_majority_purity" in purity and "nmi_shuffled" in purity
    assert purity["component_recall"]["total"] >= 0
    assert summary["evaluation"]["val_ood"]["purity"]["status"] == "measured"

    gate = summary["gate"]
    assert set(gate["per_split"]) == {"val_in", "val_ood"}
    assert gate["per_split"]["val_in"]["reconstruction_iou"]["threshold"] == 0.80
    assert gate["per_split"]["val_in"]["stroke_count_spearman"]["threshold"] == 0.35

    width, height = Image.open(out / "segmentation_val.png").size
    assert (width, height) == (3 * 128 + 4 * 6, summary["figures"]["segmentation"]["glyphs"] * (12 + 128 + 6) + 6)
    assert Image.open(out / "library.png").size[0] > 0
    assert Image.open(out / "library_examples.png").size[0] > 0


def test_unmeasured_ruler_reports_reason_and_skips_purity(tmp_path):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "unmeasured"
    train_partlib.run(_args(tmp_path, data, prefix, unihan, out))
    summary = _read_json(out / "training_summary.json")
    part = summary["evaluation"]["val_in"]["part_discovery"]
    assert part["status"] == "unmeasured" and part["scored_glyphs"] == 0
    assert "not found" in part["reason"]
    assert summary["evaluation"]["val_in"]["purity"]["status"] == "unmeasured"
    assert summary["gate"]["passed"] is None


def test_profile_mode_writes_profile_and_stops(tmp_path):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "profile"
    args = _args(tmp_path, data, prefix, unihan, out, "--corpus", "g0-train-all", "--profile-steps", "2")
    profile = train_partlib.run(args)
    written = _read_json(out / "profile.json")
    assert written["steps"] == profile["steps"] == 2
    assert written["samples"] == 4
    assert written["glyphs_per_second"] >= 0
    assert written["parameter_counts"]["library"] > 0
    assert not (out / "partlib.pt").exists()
    assert not (out / "training_summary.json").exists()
    assert not (out / "segmentation_val.png").exists()


def test_same_seed_runs_are_identical_on_cpu(tmp_path):
    data, prefix, unihan = _write_corpus(tmp_path)
    first_out = tmp_path / "first"
    second_out = tmp_path / "second"
    train_partlib.run(_args(tmp_path, data, prefix, unihan, first_out))
    train_partlib.run(_args(tmp_path, data, prefix, unihan, second_out))
    first = torch.load(first_out / "partlib.pt", weights_only=False)["model_state"]
    second = torch.load(second_out / "partlib.pt", weights_only=False)["model_state"]
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert _read_json(first_out / "training_summary.json")["evaluation"] == \
        _read_json(second_out / "training_summary.json")["evaluation"]



def test_invalid_arguments_are_rejected_before_any_output(tmp_path):
    data, prefix, unihan = _write_corpus(tmp_path)
    args = _args(tmp_path, data, prefix, unihan, tmp_path / "bad", "--num-slots", "0")
    with pytest.raises(ValueError, match="num-slots"):
        train_partlib.run(args)
    args = _args(tmp_path, data, prefix, unihan, tmp_path / "bad2", "--lr", "1e-3", "--min-lr", "1e-2")
    with pytest.raises(ValueError, match="min-lr"):
        train_partlib.run(args)
    assert not (tmp_path / "bad").exists() and not (tmp_path / "bad2").exists()
