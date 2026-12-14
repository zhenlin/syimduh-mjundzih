"""Synthetic validation-only reader freeze tests."""

from __future__ import annotations

import hashlib
import json

import pytest

from tools.freeze_reader import freeze


MODEL = "exemplar-s2-latest"
BASELINES = ("marginal", "family", "neighbour", "phonetic_copy")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    table = data_dir / "characters_v2.parquet"
    table.write_bytes(b"synthetic split identity")
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    names = (*BASELINES, "pooled", MODEL)
    checkpoints = {}
    for name in set(names) - set(BASELINES):
        path = checkpoint_dir / f"{name}.bin"
        path.write_bytes(f"synthetic checkpoint {name}".encode())
        checkpoints[name] = {"path": str(path), "sha256": _sha(path)}

    scores = {
        "val_in": {"marginal": .2, "family": .3, "neighbour": .2,
                    "phonetic_copy": .1, "pooled": .7, MODEL: .78},
        "val_ood": {"marginal": .2, "family": .3, "neighbour": .2,
                    "phonetic_copy": .1, "pooled": .7, MODEL: .8},
    }
    splits = {}
    for split, values in scores.items():
        rows = {}
        for name, score in values.items():
            metrics = {"primary_top5": score}
            if split == "val_in" and name == MODEL:
                metrics.update({
                    "n": 900,
                    "any_attested_top5": .8,
                    "risk_coverage_top5_mass": {
                        # Float32 ratios for 414/450, 567/630 and 720/900.
                        "coverage": [.5, .699999988079071, 1.0],
                        "accuracy": [.9200000166893005, .8999999761581421, .800000011920929],
                        "threshold": [.9, .7, .4],
                    },
                })
            rows[name] = {"metrics": metrics}
        splits[split] = {"mandarin": rows}

    document = {
        "split_sha256": _sha(table),
        "splits": splits,
        "selection_results": scores,
        "selected_model": MODEL,
        "checkpoints": checkpoints,
        "baselines": {name: {} for name in BASELINES},
        "inference_settings": {"device": "cpu", "batch_size": 4},
        "provenance": {"keep": ["the original comparison", 17]},
    }
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps(document), encoding="utf-8")
    return validation, data_dir, document


def test_freeze_keeps_comparison_and_chooses_widest_qualifying_val_in_point(tmp_path):
    validation, data_dir, original = _fixture(tmp_path)
    out = tmp_path / "manifest.json"
    frozen = freeze(validation, target=.9, expected_model=MODEL, expected_sha256=_sha(validation),
                    data_dir=data_dir, out=out)

    assert frozen["splits"] == original["splits"]
    assert frozen["selection_results"] == original["selection_results"]
    assert frozen["checkpoints"] == original["checkpoints"]
    assert frozen["provenance"] == original["provenance"]
    assert frozen["validation_sha256"] == _sha(validation)
    assert frozen["locked_thresholds"] == {
        "calibration_split": "val_in",
        "criterion": "any_attested_top5 >= target_accuracy at the inclusive top5_mass cutoff",
        "direction": "maximise retained coverage",
        "status": "enabled",
        "top5_mass": .7,
        "target_accuracy": .9,
        "coverage": .7,
        "any_attested_top5": .9,
        "n": 630,
        "hits": 567,
    }
    assert json.loads(out.read_text(encoding="utf-8")) == frozen
    with pytest.raises(FileExistsError, match="overwrite"):
        freeze(validation, target=.9, expected_model=MODEL, expected_sha256=_sha(validation),
               data_dir=data_dir, out=out)


def test_freeze_disables_unreachable_target_and_checks_validation_hash(tmp_path):
    validation, data_dir, document = _fixture(tmp_path)
    out = tmp_path / "manifest.json"
    frozen = freeze(validation, target=.95, expected_model=MODEL, expected_sha256=_sha(validation),
                    data_dir=data_dir, out=out)
    locked = frozen["locked_thresholds"]
    assert locked["status"] == "disabled"
    assert all(locked[key] is None for key in ("top5_mass", "coverage", "any_attested_top5", "n", "hits"))

    other_out = tmp_path / "other.json"
    with pytest.raises(ValueError, match="SHA-256"):
        freeze(validation, target=.9, expected_model=MODEL, expected_sha256="0" * 64,
               data_dir=data_dir, out=other_out)


@pytest.mark.parametrize("change, message", [
    ("diagnostic", "diagnostic"),
    ("extra_split", "exactly val_in and val_ood"),
    ("bad_curve", "risk/coverage curve"),
    ("wrong_selection", "selected_model"),
    ("inconsistent_score", "selection_results are inconsistent"),
    ("missing_reader", "comparison checkpoints"),
    ("changed_parent", "checkpoint SHA-256"),
    ("changed_split", "split table SHA-256"),
])
def test_freeze_rejects_invalid_comparison_or_curve(tmp_path, change, message):
    validation, data_dir, document = _fixture(tmp_path)
    if change == "diagnostic":
        document["diagnostic_only"] = True
    elif change == "extra_split":
        document["splits"]["test_in"] = {}
    elif change == "bad_curve":
        document["splits"]["val_in"]["mandarin"][MODEL]["metrics"]["risk_coverage_top5_mass"]["threshold"] = [.9, .9, .4]
    elif change == "wrong_selection":
        document["selected_model"] = "pooled"
    elif change == "inconsistent_score":
        document["splits"]["val_ood"]["mandarin"][MODEL]["metrics"]["primary_top5"] = .75
    elif change == "missing_reader":
        del document["checkpoints"]["pooled"]
    elif change == "changed_parent":
        (tmp_path / "checkpoints" / "pooled.bin").write_bytes(b"changed")
    elif change == "changed_split":
        (data_dir / "characters_v2.parquet").write_bytes(b"changed")
    validation.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        freeze(validation, target=.9, expected_model=MODEL, expected_sha256=_sha(validation),
               data_dir=data_dir, out=tmp_path / "manifest.json")
    assert not (tmp_path / "manifest.json").exists()
