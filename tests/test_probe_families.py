import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.types import SyllableInventorySpec
from tools import probe_families as probe


def row(cp, split, family, sound=0):
    return dict(codepoint=cp, split=split, family_key=family, family_tags=[family],
                glyph_cache_idx=cp, variant_cluster_id=cp, mandarin_syll_idxs=[sound],
                mmah_type=None, mmah_phonetic=None, mmah_semantic=None)


def dataset(tmp_path, rows):
    table = tmp_path / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table)
    return table, {"split_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                   "splits": {"val_in": {}, "val_ood": {}}}


def test_filters_and_guards(tmp_path):
    rows = [row(0, "train", "x"), row(1, "val_in", "x"), row(2, "val_ood", "y"),
            row(3, "test_in", "y"), {**row(4, "train", "z"), "family_tags": []}]
    table, comparison = dataset(tmp_path, rows)
    assert probe.load_splits(table, comparison) == ([rows[0]], [rows[1]], [rows[2]])
    with pytest.raises(ValueError, match="validation-only"):
        probe.load_splits(table, {**comparison, "splits": {"test_in": {}}})
    with pytest.raises(ValueError, match="SHA-256"):
        probe.load_splits(table, {**comparison, "split_sha256": "bad"})
    rows[2]["family_tags"].append("x")
    with pytest.raises(ValueError, match="held-out family tag"):
        probe.load_splits(*dataset(tmp_path, rows))
    rows[1]["variant_cluster_id"] = 0
    with pytest.raises(ValueError, match="variant cluster"):
        probe.load_splits(*dataset(tmp_path, rows))


def test_homophone_swaps_and_glyph_order():
    rows = [row(0, "val_in", "x"), row(1, "val_in", "y"), row(2, "val_in", "z", 1)]
    scores = probe.homophone_scores(rows, [["x", "y"], ["y"], ["z"]])
    assert scores == dict(n=2, own_top1=1, swapped_top1=0, own_top5=1, swapped_top5=.5)
    cache = SimpleNamespace(metadata={"codepoints": [0, 2, 1]})
    with pytest.raises(ValueError, match="glyph cache"):
        probe.load_glyphs(cache, rows, torch.device("cpu"))


def test_cli_with_synthetic_readers(tmp_path, monkeypatch):
    rows = [row(0, "train", "a"), row(1, "train", "b", 1), row(2, "val_in", "a"),
            row(3, "val_ood", "c"), row(4, "val_ood", "c", 1)]
    _, report = dataset(tmp_path, rows)
    inv = SyllableInventorySpec(
        variety="mandarin", syllables=("a1", "ba1"),
        feature_names=("initial_idx", "place_idx", "rime_idx"),
        feature_cardinalities=(2, 2, 1), feature_table=torch.tensor([[0, 0, 0], [1, 1, 0]]),
    )
    x = probe.known_reading_features(rows, inv)
    assert (x[0] @ x[1]).item() == pytest.approx(.25)
    cache = SimpleNamespace(metadata={"codepoints": list(range(5))},
                            array=np.zeros((5, 1, 128, 128), dtype=np.float16))
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    monkeypatch.setattr(probe, "load_inventory", lambda path: inv)
    monkeypatch.setattr(probe, "SDFCacheReader", lambda path: cache)
    report["checkpoints"] = {}
    for name, loss in probe.READERS.items():
        path = tmp_path / f"{name}.pt"
        torch.save({
            "model_state": probe.build_reader(inv, 1).state_dict(),
            "split_sha256": report["split_sha256"],
            "config": dict(model="pooled", languages=["mandarin"], supervision="reading-only",
                           reading_loss=loss),
            "inventories": {"mandarin": {k: getattr(inv, k) for k in
                                         ("feature_names", "feature_cardinalities", "feature_table", "syllables")}},
        }, path)
        report["checkpoints"][name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    extra_path = tmp_path / "pooled-scale.pt"
    torch.save({
        "model_state": probe.build_reader(inv, 2).state_dict(),
        "split_sha256": report["split_sha256"],
        "config": dict(model="pooled", languages=["mandarin"], supervision="reading-only",
                       reading_loss="set"),
        "inventories": {"mandarin": {k: getattr(inv, k) for k in
                                      ("feature_names", "feature_cardinalities", "feature_table", "syllables")}},
    }, extra_path)
    report["checkpoints"]["pooled-scale"] = {
        "path": str(extra_path), "sha256": hashlib.sha256(extra_path.read_bytes()).hexdigest(),
    }
    comparison = tmp_path / "validation.json"
    comparison.write_text(json.dumps(report))
    previous = torch.get_num_threads()
    try:
        probe.main(["--comparison", str(comparison), "--data-dir", str(tmp_path),
                    "--out-dir", str(tmp_path), "--device", "cpu", "--epochs", "1", "--adapt",
                    "--extra-set-reader", "pooled-scale"])
    finally:
        torch.set_num_threads(previous)
    output = json.loads((tmp_path / "family_probe.json").read_text())
    assert output["fits"]["pooled/adapt"]["tail"]
    assert output["val_in"]["pooled/linear"]["n"] == 1
    assert output["val_ood"]["pooled/pooled"]["eligible"] == 2
    assert output["fits"]["pooled-scale/linear"]["steps"] == 1
    assert output["fits"]["pooled-scale/mlp"]["steps"] == 1
    assert "pooled-scale/adapt" not in output["fits"]
    assert output["checkpoints"]["pooled-scale"]["sha256"] == report["checkpoints"]["pooled-scale"]["sha256"]
    assert "pooled-scale/linear" in output["val_in"]
    assert "pooled-scale/pooled" in output["val_ood"]
    assert "pooled-scale/pooled" in output["contrast"]
    assert output["selection_changed"] is False
    assert json.loads((tmp_path / "predictions.json").read_text())["val_in_codepoints"] == [2]


@pytest.mark.parametrize("names,records,match", [
    ([""], {"": {"path": "x", "sha256": "y"}}, "invalid or reserved"),
    (["   "], {"   ": {"path": "x", "sha256": "y"}}, "invalid or reserved"),
    (["pooled"], {"pooled": {"path": "x", "sha256": "y"}}, "invalid or reserved"),
    (["random"], {"random": {"path": "x", "sha256": "y"}}, "invalid or reserved"),
    (["pooled/scale"], {"pooled/scale": {"path": "x", "sha256": "y"}}, "invalid or reserved"),
    (["pooled-scale", "pooled-scale"], {"pooled-scale": {"path": "x", "sha256": "y"}}, "unique"),
    (["pooled-scale"], {}, "checkpoint path and SHA-256"),
    (["pooled-scale"], {"pooled-scale": {"path": "x"}}, "checkpoint path and SHA-256"),
])
def test_extra_set_reader_argument_guards(names, records, match):
    with pytest.raises(ValueError, match=match):
        probe._validate_extra_set_readers(names, records)


def test_extra_set_reader_is_repeatable_cli_option():
    parsed = probe._parser().parse_args([
        "--comparison", "validation.json", "--extra-set-reader", "pooled-scale",
        "--extra-set-reader", "pooled-scale120",
    ])
    assert parsed.extra_set_reader == ["pooled-scale", "pooled-scale120"]
