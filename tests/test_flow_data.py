"""Small invented glyph rows, with deliberately different table and cache orders."""

import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.flow_data import FlowDataset, load_glyphs, load_layouts
from sdmd.glyph.cache import cache_paths
from sdmd.phonology.inventory import _write_spec
from sdmd.types import SyllableInventorySpec


@pytest.fixture
def corpus(tmp_path):
    splits = ["train", "train", "val_in", "val_ood", "val_untagged", "pilot_heldout", "test_in"]
    cps = [0x4E00 + i for i in range(len(splits))]
    # One validation row shares a cluster with train, two share one unseen cluster.
    rows = [{
        "codepoint": cp, "glyph_cache_idx": len(cps) - i - 1,
        "split": split, "variant_cluster_id": [1, 2, 1, 3, 3, 4, 5][i],
        "mandarin_primary_idx": 1 if i else -1, "radical_idx": 213 if i else -1,
        "mc_syll_idxs": [0, 1] if i else [], "mmah_type": "pictophonetic",
        "mmah_semantic": chr(cps[2]), "mmah_phonetic": chr(cps[3]),
    } for i, (cp, split) in enumerate(zip(cps, splits))]
    table = tmp_path / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table)
    data, meta = cache_paths(tmp_path / "cache")
    cache = np.stack([np.full((1, 128, 128), i / 8, dtype=np.float16)
                      for i in reversed(range(len(cps)))])
    cache.tofile(data)
    meta.write_text(json.dumps({"dtype": "float16", "shape": cache.shape, "codepoints": cps[::-1]}))
    for key in ("mandarin", "middle_chinese"):
        spec = SyllableInventorySpec(key, ("a", "b"), ("f",), (2,), torch.tensor([[0], [1]]))
        _write_spec(spec, tmp_path / f"inventory_{key}.parquet")
    (tmp_path / "heldout_syllables_mandarin.txt").write_text("b\n")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    sha = files[table.name]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"split_sha256": sha, "files_sha256": files}))
    return tmp_path, tmp_path / "cache", manifest, sha, cps


def test_training_population_labels_and_cache_alignment(corpus):
    data, cache, manifest, sha, cps = corpus
    ds = FlowDataset(data, cache, mode="conditional", split_manifest=manifest)
    assert ds.split_sha256 == sha
    assert ds.heldout_syllables == (1,)
    assert ds.population["codepoints"] == cps[:2]
    assert len(ds) == 2
    x, labels = ds.batch([1, 0, 1], torch.device("cpu"))
    assert x.shape == (3, 1, 128, 128) and x.dtype == torch.float32
    assert x[:, 0, 0, 0].tolist() == [0.125, 0.0, 0.125]
    assert labels["mandarin_primary"].tolist() == [1, -1, 1]
    assert labels["mc_targets"].tolist() == [[0, 1], [-1, -1], [0, 1]]
    assert labels["radical_idx"].tolist() == [213, -1, 213]
    plain = FlowDataset(data, cache, mode="unconditional")
    assert plain.batch([0], torch.device("cpu"))[1] == {}
    (data / "heldout_syllables_mandarin.txt").write_text("a\n")
    with pytest.raises(ValueError, match="frozen manifest"):
        FlowDataset(data, cache, mode="conditional", split_manifest=manifest)
    _, meta = cache_paths(cache)
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "codepoints": cps}))
    with pytest.raises(ValueError, match="alignment"):
        FlowDataset(data, cache, mode="unconditional")


def test_layout_training_requires_annotated_targets_from_train(corpus):
    data, cache, manifest, sha, cps = corpus
    path = data / "pairs.npz"
    ids = data / "ids.tsv"
    # An invented decomposition that disagrees with the first target's right child.
    ids.write_text("".join(f"U+{cp:04X}\t{chr(cp)}\t⿰{chr(cps[2])}{chr(cps[3 if i else 4])}\n"
                           for i, cp in enumerate(cps)))
    fields = dict(split_sha256=sha, pair_ids=["first"], layout_sdf=np.full((1, 1, 128, 128), -0.25))
    np.savez(path, **fields)
    assert load_layouts(path, sha)[0] == ["first"]
    with pytest.raises(ValueError, match="different split"):
        load_layouts(path, "wrong")
    with pytest.raises(ValueError, match="codepoints"):
        FlowDataset(data, cache, mode="layout_refiner", pairs=path)
    for cp in (cps[0], cps[-2], cps[-1], cps[2]):
        np.savez(path, **fields, codepoints=[cp])
        with pytest.raises(ValueError, match="annotated training"):
            FlowDataset(data, cache, mode="layout_refiner", pairs=path, ids_path=ids)
    np.savez(path, **fields, codepoints=[cps[1]])
    ds = FlowDataset(data, cache, mode="layout_refiner", pairs=path, split_manifest=manifest, ids_path=ids)
    assert ds.population["pair_ids"] == ["first"]
    assert ds.population["codepoints"] == [cps[1]]
    x, layout = ds.batch([0], torch.device("cpu"))
    assert (x == 0.125).all()
    assert (layout["layout_sdf"] == -0.25).all()
    assert (layout["layout_mask"] == 1).all()
    fields["layout_sdf"][0, 0, 0, 0] = np.nan
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="finite"):
        load_layouts(path, sha)


def test_inversion_uses_unseen_validation_clusters_and_morph_preserves_order(corpus):
    data, cache, _, sha, cps = corpus
    check = dict(split_sha256=sha, exclude=cps[:2], seed=7)
    ids, x = load_glyphs(data, cache, count=1, **check)
    assert ids[0] in cps[3:5] and ids == load_glyphs(data, cache, count=1, **check)[0]
    assert (x == cps.index(ids[0]) / 8).all()
    with pytest.raises(ValueError, match="only 1 unseen"):
        load_glyphs(data, cache, count=2, **check)
    endpoints = [cps[4], cps[0]]
    ids, x = load_glyphs(data, cache, split_sha256=sha, codepoints=endpoints)
    assert ids == endpoints and x[:, 0, 0, 0].tolist() == [0.5, 0.0]
    with pytest.raises(ValueError, match="training cache"):
        load_glyphs(data, cache, split_sha256=sha, codepoints=endpoints, files_sha256={})


def test_layout_cli_roundtrip_preserves_invention_ids(corpus, monkeypatch):
    """Exercise both CLIs and the real data/EMA/solver paths with a tiny velocity field."""
    from sdmd.model import flow_unet
    from sdmd.types import CHISE_IDS_PATH
    from tools import sample_flow, train_flow

    class PasteFlow(torch.nn.Module):
        def __init__(self, inventories, **kwargs):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, x, t, layout_sdf, layout_mask):
            assert (layout_mask == 1).all()
            return self.scale * (layout_sdf - x)

    data, cache, manifest, sha, cps = corpus
    monkeypatch.chdir(data)
    monkeypatch.setattr(flow_unet, "SDFRectifiedFlowUNet", PasteFlow)
    monkeypatch.setattr(sample_flow, "SDFRectifiedFlowUNet", PasteFlow)
    CHISE_IDS_PATH.parent.mkdir(parents=True)
    CHISE_IDS_PATH.write_text(f"U+{cps[1]:04X}\t{chr(cps[1])}\t⿰{chr(cps[2])}{chr(cps[3])}\n")
    layouts = np.full((2, 1, 128, 128), -1.0, dtype=np.float32)
    layouts[0, :, 20:32, 10:100] = 0.5
    layouts[1, :, 60:80, 20:110] = 0.5
    np.savez("train.npz", split_sha256=sha, pair_ids=["real"], layout_sdf=layouts[:1], codepoints=[cps[1]])
    np.savez("draw.npz", split_sha256=sha, pair_ids=["second", "first"], layout_sdf=layouts)
    monkeypatch.setenv("SDMD_RUN_DIR", str(data / "run"))
    args = train_flow._parser().parse_args([
        "--mode", "layout_refiner", "--pairs", "train.npz", "--data-dir", str(data),
        "--sdf-cache", str(cache), "--split-manifest", str(manifest), "--device", "cpu",
        "--batch-size", "1", "--steps", "1", "--grad-accum", "2", "--sample-every", "0",
    ])
    train_flow.run(args)
    summary = json.loads((data / "run/training_summary.json").read_text())
    assert summary["examples_seen"] == 2 and summary["global_step"] == 1
    monkeypatch.setenv("SDMD_RUN_DIR", str(data / "draw"))
    sample_flow.main(["--checkpoint", "run/latest.pt", "--refine", "draw.npz",
                      "--method", "euler", "--steps", "1", "--batch-size", "1", "--device", "cpu"])
    result = json.loads((data / "draw/sampling.json").read_text())
    assert result["mode"] == "refine" and result["provenance_ids"] == ["second", "first"]
    assert all(not row["error"] for row in result["samples"]["samples"])
    raw = torch.load(data / "draw/samples_sdf.pt", weights_only=True)
    torch.testing.assert_close(raw, torch.from_numpy(layouts))
