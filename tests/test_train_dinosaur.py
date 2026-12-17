"""Offline CPU tests for the DINOSAUR stage 1 CLI, with a stub extractor and invented glyphs."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from sdmd.phonology.inventory import _write_spec
from sdmd.types import SyllableInventorySpec
from tools import train_dinosaur

LEFT = "M 100 100 L 400 100 L 400 800 L 100 800 Z"
RIGHT = "M 600 100 L 900 100 L 900 800 L 600 800 Z"

TRAIN_CPS = [0x4F1A, 0x6566, 0x7978, 0x798D]
VAL_IN_CPS = [0x4E00, 0x4E01, 0x4E02, 0x4E03]
VAL_OOD_CPS = [0x4E04, 0x4E05, 0x4E06]


class _StubExtractor(nn.Module):
    """Maps (B, 1, 128, 128) SDFs to (B, 4, 4, 16) features with fixed random channel maps."""

    grid = 4
    embed_dim = 16
    num_prefix_tokens = 0

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(7)
        self.register_buffer("scale", torch.randn(16, generator=generator))
        self.register_buffer("bias", 0.1 * torch.randn(16, generator=generator))

    def forward(self, sdf: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(sdf, self.grid)
        return pooled.permute(0, 2, 3, 1) * self.scale + self.bias


def _synthetic_unihan() -> dict[str, dict]:
    """Hand-written Unihan-style fields, sufficient for the Traditional filter."""
    return {
        "U+798D": {"kSimplifiedVariant": ("U+7978",), "kBigFive": "BAD7", "kIRG_TSource": "T1-697E", "kRSUnicode": ("113.9",)},
        "U+7978": {"kTraditionalVariant": ("U+798D",), "kIRG_GSource": "G0-3B76", "kRSUnicode": ("113.7",)},
        "U+4F1A": {"kTraditionalVariant": ("U+6703",), "kHKSCS": "88A1", "kIRG_TSource": "T3-2275", "kIRG_GSource": "G0-3B61", "kRSUnicode": ("9.4",)},
        "U+6566": {"kBigFive": "B4B0", "kIRG_TSource": "T1-5F55", "kRSUnicode": ("66.8",)},
    }


def _write_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write a processed directory, an SDF cache with val rows, and a fake Unihan pickle."""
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
        "--steps", "3", "--batch-size", "2", "--probe-sdf-steps", "2", "--cache-repeats", "2",
        "--num-fg-slots", "3", "--content-dim", "8", "--num-iters", "2", "--warmup-steps", "1",
        "--entropy-start", "1", "--log-every", "1", "--eval-batch-size", "3",
    ]
    return train_dinosaur._parser().parse_args([*base, *extra])


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    monkeypatch.setattr(train_dinosaur, "_build_extractor", lambda args: _StubExtractor())


def test_full_run_writes_every_output(tmp_path, stub):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "run"
    result = train_dinosaur.run(_args(tmp_path, data, prefix, unihan, out, "--export-slot-cache"))
    assert result["global_step"] == 3
    for name in ("config.json", "population.json", "log.jsonl", "dinosaur.pt", "training_summary.json",
                 "segmentation_val.png", "slots_cache.pt"):
        assert (out / name).exists(), name
    assert not (out / "profile.json").exists()

    population = json.loads((out / "population.json").read_text(encoding="utf-8"))
    assert population["codepoints"] == [0x6566, 0x798D]
    assert len((out / "log.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["steps"] == 3 and config["corpus"] == "g0-train-traditional"

    checkpoint = torch.load(out / "dinosaur.pt", weights_only=False)
    assert {"encoder_state", "decoder_state", "population_sha256", "grid", "feat_dim"} <= checkpoint.keys()
    assert checkpoint["grid"] == 4 and checkpoint["feat_dim"] == 16

    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["population_size"] == 2
    assert summary["validation_glyphs"] == {"val_in": 4, "val_ood": 3}
    assert summary["parameter_counts"]["encoder"] > 0 and summary["parameter_counts"]["probe"] > 0
    assert math.isfinite(summary["final_losses"]["total"])
    for split in ("val_in", "val_ood"):
        evaluated = summary["evaluation"][split]
        assert evaluated["glyphs"] == summary["validation_glyphs"][split]
        assert evaluated["feature_mse"] is not None
        assert sum(int(v) for v in evaluated["active_slots"]["histogram"].values()) == evaluated["glyphs"]
        owning = evaluated["owning_slots"]
        assert sum(int(v) for v in owning["histogram"].values()) == evaluated["glyphs"]
        assert 0 <= owning["mean"] <= 8
        assert evaluated["part_discovery"]["status"] == "unmeasured"
        assert evaluated["part_discovery"]["scored_glyphs"] == 0
        assert "not found" in evaluated["part_discovery"]["reason"]
    assert summary["probe"]["val_in"]["glyphs"] == 4 and summary["probe"]["val_ood"]["mask_iou"] is not None
    assert summary["probe"]["steps"] == 2

    width, height = Image.open(out / "segmentation_val.png").size
    assert (width, height) == (3 * 128 + 4 * 6, 7 * (12 + 128 + 6) + 6)

    cache = torch.load(out / "slots_cache.pt", weights_only=False)
    assert cache["packed"].dtype == torch.float16
    assert tuple(cache["packed"].shape) == (2, 2, 3, 5 + 8)
    assert cache["codepoints"] == [0x6566, 0x798D]
    assert cache["cache_indices"].tolist() == [1, 3]
    assert cache["dinosaur_sha256"] == hashlib.sha256((out / "dinosaur.pt").read_bytes()).hexdigest()
    assert torch.isfinite(cache["packed"].float()).all()


def test_profile_mode_writes_profile_and_stops(tmp_path, stub):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "profile"
    args = _args(tmp_path, data, prefix, unihan, out, "--corpus", "g0-train-all",
                 "--profile-steps", "2", "--probe-sdf-steps", "1")
    profile = train_dinosaur.run(args)
    written = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert written["steps"] == profile["steps"] == 2
    assert written["samples"] == 4
    assert written["samples_per_second"] >= 0
    assert written["parameter_counts"]["encoder"] > 0
    assert not (out / "dinosaur.pt").exists()
    assert not (out / "training_summary.json").exists()
    assert not (out / "segmentation_val.png").exists()


def test_profile_mode_rejects_export(tmp_path, stub):
    data, prefix, unihan = _write_corpus(tmp_path)
    args = _args(tmp_path, data, prefix, unihan, tmp_path / "bad", "--profile-steps", "1", "--export-slot-cache")
    with pytest.raises(ValueError, match="export"):
        train_dinosaur.run(args)


def test_ruler_reports_measured_part_discovery_with_synthetic_records(tmp_path, stub):
    data, prefix, unihan = _write_corpus(tmp_path)
    dictionary = tmp_path / "dictionary.jsonl"
    graphics = tmp_path / "graphics.jsonl"
    # Invented records for the first validation glyph only.
    dictionary.write_text(json.dumps({"character": chr(0x4E00), "decomposition": "⿰丨丨",
                                      "matches": [[0], [1]]}) + "\n", encoding="utf-8")
    graphics.write_text(json.dumps({"character": chr(0x4E00), "strokes": [LEFT, RIGHT]}) + "\n", encoding="utf-8")
    out = tmp_path / "ruler"
    args = _args(tmp_path, data, prefix, unihan, out, "--probe-sdf-steps", "0")
    args.mmah_dictionary, args.mmah_graphics = dictionary, graphics
    train_dinosaur.run(args)
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    part = summary["evaluation"]["val_in"]["part_discovery"]
    assert part["status"] == "measured" and part["reason"] is None
    assert part["scored_glyphs"] == 1
    assert set(part["methods"]) == set(train_dinosaur.METHODS)
    assert part["by_operator"]["⿰"]["glyphs"] == 1
    assert summary["evaluation"]["val_ood"]["part_discovery"]["scored_glyphs"] == 0
    assert summary["probe"] == {"skipped": True, "reason": "--probe-sdf-steps is 0"}


def test_all_training_glyphs_population_without_probe(tmp_path, stub):
    data, prefix, unihan = _write_corpus(tmp_path)
    out = tmp_path / "all"
    train_dinosaur.run(_args(tmp_path, data, prefix, unihan, out, "--corpus", "g0-train-all",
                             "--probe-sdf-steps", "0"))
    population = json.loads((out / "population.json").read_text(encoding="utf-8"))
    assert population["codepoints"] == TRAIN_CPS


def test_learning_rate_warms_up_then_decays_to_floor():
    kwargs = dict(base_lr=1.0, min_lr=0.1, warmup_steps=2, total_steps=10)
    assert train_dinosaur._learning_rate(1, **kwargs) == pytest.approx(0.5)
    assert train_dinosaur._learning_rate(2, **kwargs) == pytest.approx(1.0)
    assert train_dinosaur._learning_rate(10, **kwargs) == pytest.approx(0.1)
    decay = [train_dinosaur._learning_rate(s, **kwargs) for s in range(2, 11)]
    assert all(a >= b for a, b in zip(decay, decay[1:]))


def test_json_safe_converts_non_finite_and_paths(tmp_path):
    payload = {"nan": float("nan"), "inf": float("inf"), "path": tmp_path, "value": np.float32(0.5),
               "nested": [{"x": float("-inf")}]}
    converted = train_dinosaur._json_safe(payload)
    assert converted["nan"] is None and converted["inf"] is None
    assert converted["path"] == str(tmp_path) and converted["value"] == 0.5
    assert converted["nested"] == [{"x": None}]
    json.dumps(converted, allow_nan=False)


def test_figure_selection_fills_category_quotas():
    entries = []
    for i in range(10):
        entries.append({"split": "val_in", "codepoint": 0x5000 + i, "strokes": 5, "operator": None})
        entries.append({"split": "val_in", "codepoint": 0x5100 + i, "strokes": 10, "operator": "⿰"})
        entries.append({"split": "val_in", "codepoint": 0x5200 + i, "strokes": 10, "operator": "⿱"})
        entries.append({"split": "val_ood", "codepoint": 0x5300 + i, "strokes": 10, "operator": "⿴"})
        entries.append({"split": "val_ood", "codepoint": 0x5400 + i, "strokes": 22, "operator": "⿲"})
    chosen = train_dinosaur._choose_figure_glyphs(entries, seed=3)
    assert len(chosen) == 24
    assert sum(e["strokes"] == 5 for e in chosen) == 4
    assert sum(e["operator"] == "⿰" for e in chosen) == 5
    assert sum(e["operator"] == "⿱" for e in chosen) == 5
    assert sum(e["operator"] == "⿴" for e in chosen) == 5
    assert sum(e["strokes"] == 22 for e in chosen) == 5
    assert chosen == train_dinosaur._choose_figure_glyphs(entries, seed=3)
