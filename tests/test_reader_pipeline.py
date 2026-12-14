"""Offline reader training/evaluation protocol tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sdmd.eval.reader_protocol import evaluate_reader_batches, read_frozen_manifest
from sdmd.types import SyllableInventorySpec
from tools import eval_reader, train_reader


class _Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, 0.0]))

    def forward(self, sdf):
        batch_size = len(sdf)
        logits = self.weight.unsqueeze(0).expand(batch_size, -1)
        return SimpleNamespace(logits={"mandarin": logits})


def _batch(codepoint: int = 0x4E00):
    return SimpleNamespace(
        sdf=torch.zeros((1, 1, 128, 128)),
        codepoint=torch.tensor([codepoint]),
        mandarin_targets=torch.tensor([[0, -1]]),
        mandarin_mask=torch.tensor([True]),
        mandarin_primary=torch.tensor([0]),
    )


class _Iterator:
    def __init__(self, split_sha256: str, inventory):
        self.split_sha256 = split_sha256
        self.inventories = {"mandarin": inventory}
        self.semantic_vocab = {}
        self.num_semantics = 0

    def batches(self, epoch=0):
        yield _batch()

    def __len__(self):
        return 1


class _VariableWidthIterator(_Iterator):
    def batches(self, epoch=0):
        first = _batch(0x4E00)
        second = _batch(0x4E01)
        second.mandarin_targets = torch.tensor([[0, 1, -1]])
        yield first
        yield second


def _inventory():
    return SyllableInventorySpec(
        variety="mandarin", syllables=("a1", "a2"), feature_names=("rime_idx",),
        feature_cardinalities=(1,), feature_table=torch.tensor([[0], [0]], dtype=torch.int64),
    )


def _scores():
    return {
        "val_in": {
            "marginal": .2, "family": .3, "neighbour": .3, "pooled": .4,
            "slot-reading": .6, "phonetic_copy": .99,
        },
        "val_ood": {
            "marginal": .2, "family": .3, "neighbour": .3, "pooled": .35,
            "slot-reading": .55, "phonetic_copy": .99,
        },
    }


def test_shared_metrics_use_identical_legal_label_rows():
    inventory = _inventory()
    iterator = _Iterator("a" * 64, inventory)
    metrics, codepoints = evaluate_reader_batches(
        _Reader(), iterator, iterator.inventories, ("mandarin",),
        copy_supported_codepoints={0x4E00},
    )
    assert codepoints == [0x4E00]
    assert metrics["mandarin"]["n"] == 1
    assert metrics["mandarin"]["primary_top5"] == 1.0
    assert metrics["mandarin"]["phonetic_copy_supported"]["n"] == 1
    assert "indexing_radical_accuracy" not in metrics["mandarin"]


def test_evaluation_pads_variable_reading_target_widths():
    iterator = _VariableWidthIterator("a" * 64, _inventory())
    metrics, codepoints = evaluate_reader_batches(
        _Reader(), iterator, iterator.inventories, ("mandarin",),
    )
    assert codepoints == [0x4E00, 0x4E01]
    assert metrics["mandarin"]["n"] == 2


def test_validation_only_selection_reads_nested_baseline_metrics(tmp_path):
    document = {
        "split_sha256": "f" * 64,
        "splits": {
            split: {"mandarin": {name: {"metrics": {"primary_top5": score}}
                                  for name, score in rows.items()}}
            for split, rows in _scores().items()
        },
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    result = eval_reader.select_from_file(path)
    assert result["selected_model"] == "slot-reading"
    assert result["selection_results"] == _scores()


def test_selection_rejects_test_metrics(tmp_path):
    document = {"splits": {"val_in": {"mandarin": _scores()["val_in"]},
                            "val_ood": {"mandarin": _scores()["val_ood"]},
                            "test_in": {"mandarin": {"slot-reading": {"primary_top5": .9}}}}}
    path = tmp_path / "leaked.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="test results"):
        eval_reader.select_from_file(path)


def test_profile_writes_only_a_report_for_requested_steps(monkeypatch, tmp_path):
    iterator = _Iterator("a" * 64, _inventory())
    monkeypatch.setattr(train_reader, "_iterator", lambda args, split, device: iterator)
    monkeypatch.setattr(train_reader, "_model", lambda args, inventories, num_semantics: _Reader())

    def fake_loss(model, batch, args):
        logits = model(batch.sdf).logits["mandarin"]
        loss = logits.square().mean()
        return None, {"total": loss}

    monkeypatch.setattr(train_reader, "_loss", fake_loss)
    args = train_reader._parser().parse_args([
        "--device", "cpu", "--epochs", "1", "--profile-steps", "1",
        "--out-dir", str(tmp_path / "run"),
    ])
    result = train_reader.run(args)
    assert result["profile_steps"] == 1
    assert result["selection_changed"] is False
    assert list((tmp_path / "run").iterdir()) == [tmp_path / "run" / "profile.json"]
    assert json.loads((tmp_path / "run" / "profile.json").read_text())["profile_steps"] == 1


def test_final_eval_requires_manifest_and_validates_hashes_before_load(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    split_path = data_dir / "characters_v2.parquet"
    split_path.write_bytes(b"frozen split table")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    checkpoint = tmp_path / "slot.pt"
    model = _Reader()
    inventory = _inventory()
    torch.save({
        "model_state": model.state_dict(),
        "config": {"model": "slot", "languages": ("mandarin",), "supervision": "reading-only",
                   "localisation": False},
        "inventories": {"mandarin": {
            "syllables": inventory.syllables, "feature_names": inventory.feature_names,
            "feature_cardinalities": inventory.feature_cardinalities,
            "feature_table": inventory.feature_table,
        }},
        "semantic_vocab": {}, "split_sha256": split_hash,
    }, checkpoint)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = {
        "split_sha256": split_hash,
        "selection_results": _scores(),
        "selected_model": "slot-reading",
        "checkpoints": {
            "slot-reading": {"path": str(checkpoint), "sha256": checkpoint_hash},
            "pooled": {"path": str(checkpoint), "sha256": checkpoint_hash},
        },
        "baselines": {name: {} for name in ("marginal", "family", "neighbour", "phonetic_copy")},
        "locked_thresholds": {"top5_mass": .7},
        "inference_settings": {"device": "cpu", "batch_size": 1},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    iterator = _Iterator(split_hash, inventory)
    monkeypatch.setattr(eval_reader, "_iterator", lambda args, split, device: iterator)
    monkeypatch.setattr(eval_reader, "_model", lambda args, inventories, num_semantics: _Reader())

    with pytest.raises(ValueError, match="requires both --final"):
        eval_reader.evaluate_checkpoint(
            checkpoint, split="test_in", data_dir=data_dir, sdf_cache=tmp_path,
            device="cpu", batch_size=1, seed=1,
        )
    result = eval_reader.evaluate_checkpoint(
        checkpoint, split="test_in", data_dir=data_dir, sdf_cache=tmp_path,
        device="cpu", batch_size=1, seed=1, model_name="slot-reading",
        manifest_path=manifest_path, final=True, copy_supported_codepoints={0x4E00},
    )
    assert result["metrics"]["mandarin"]["phonetic_copy_supported"]["n"] == 1
    assert result["metrics"]["mandarin"]["readability"]["threshold"] == .7

    # A complete pass uses every locked checkpoint on every split, independent
    # of the validation winner. A changed file must fail before any scoring.
    from tools import eval_baselines

    def synthetic_baselines(*, splits, **kwargs):
        return {
            "split_sha256": split_hash,
            "splits": {s: {"mandarin": {}} for s in splits},
            "phonetic_copy_supported_codepoints": {s: {"mandarin": []} for s in splits},
        }

    monkeypatch.setattr(eval_baselines, "run_baselines", synthetic_baselines)
    args = eval_reader._parser().parse_args([
        "--final", "--manifest", str(manifest_path), "--data-dir", str(data_dir),
    ])
    final = eval_reader._comparison(args)
    assert final["selected_model"] == "slot-reading"
    assert "selection_results" not in final
    assert set(final["splits"]) == eval_reader.TEST_SPLITS
    assert all(set(rows["mandarin"]) == {"slot-reading", "pooled"} for rows in final["splits"].values())
    for split in eval_reader.TEST_SPLITS:
        assert "readability" in final["splits"][split]["mandarin"]["slot-reading"]["metrics"]
        assert "readability" not in final["splits"][split]["mandarin"]["pooled"]["metrics"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        eval_reader._comparison(args)

    manifest["locked_thresholds"] = {}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="locked_thresholds"):
        read_frozen_manifest(manifest_path)

    for invalid_threshold in (True, float("nan"), float("inf"), -0.01, 1.01, "0.7"):
        manifest["locked_thresholds"] = {"top5_mass": invalid_threshold}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="top5_mass"):
            read_frozen_manifest(manifest_path)
    manifest["locked_thresholds"] = {"top5_mass": None}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert read_frozen_manifest(manifest_path)["locked_thresholds"]["top5_mass"] is None


def test_unknown_split_is_rejected_before_checkpoint_access(tmp_path):
    with pytest.raises(ValueError, match="unknown split"):
        eval_reader.evaluate_checkpoint(
            tmp_path / "absent.pt", split="test-ish", data_dir=tmp_path,
            sdf_cache=tmp_path, device="cpu", batch_size=1, seed=1,
        )


def test_localisation_diagnostic_uses_each_roles_own_mask():
    class Spatial(_Reader):
        def forward(self, sdf):
            output = super().forward(sdf)
            output.attn_maps = torch.full((1, 3, 16, 16), 1 / 3)
            return output

    class RoleIterator(_Iterator):
        def batches(self, epoch=0):
            batch = _batch()
            batch.loc_targets = torch.ones(1, 2, 16, 16)
            batch.loc_mask = torch.tensor([[False, True]])
            yield batch

    iterator = RoleIterator("a" * 64, _inventory())
    metrics, _ = evaluate_reader_batches(
        Spatial(), iterator, iterator.inventories, ("mandarin",), structured=True,
    )
    roles = metrics["mandarin"]["localisation"]
    assert roles["semantic"] == {"n": 0, "bce": None}
    assert roles["phonetic"]["n"] == 1
    assert roles["phonetic"]["bce"] == pytest.approx(torch.log(torch.tensor(3.)).item())
