"""Offline tests for the frozen-encoder probe; no pretrained weights or real data."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.eval.reader_protocol import sha256_file
from sdmd.glyph.cache import SDFCacheReader
from sdmd.types import SyllableInventorySpec
from tools import probe_frozen_encoder as probe


TRAIN_A, TRAIN_B, TRAIN_EMPTY, VAL_IN, VAL_IN_UNLABELLED, VAL_OOD, TEST_IN, TEST_OOD = range(0x4E00, 0x4E08)


def _cache(tmp_path, codepoints):
    prefix = tmp_path / "sdf"
    np.zeros((len(codepoints), 1, 128, 128), dtype=np.float16).tofile(f"{prefix}.fp16.mmap")
    (tmp_path / "sdf.meta.json").write_text(json.dumps({
        "shape": [len(codepoints), 1, 128, 128], "dtype": "float16", "codepoints": codepoints,
    }))
    return SDFCacheReader(prefix)


def _table(tmp_path):
    data = tmp_path / "processed"
    data.mkdir()
    rows = [
        dict(codepoint=TRAIN_A, split="train", variant_cluster_id=1, mandarin_syll_idxs=[0], mandarin_primary_idx=0),
        dict(codepoint=TRAIN_B, split="train", variant_cluster_id=2, mandarin_syll_idxs=[1], mandarin_primary_idx=1),
        dict(codepoint=TRAIN_EMPTY, split="train", variant_cluster_id=3, mandarin_syll_idxs=[], mandarin_primary_idx=-1),
        dict(codepoint=VAL_IN, split="val_in", variant_cluster_id=4, mandarin_syll_idxs=[0], mandarin_primary_idx=0),
        dict(codepoint=VAL_IN_UNLABELLED, split="val_in", variant_cluster_id=5, mandarin_syll_idxs=[0], mandarin_primary_idx=-1),
        dict(codepoint=VAL_OOD, split="val_ood", variant_cluster_id=6, mandarin_syll_idxs=[1], mandarin_primary_idx=1),
        dict(codepoint=TEST_IN, split="test_in", variant_cluster_id=7, mandarin_syll_idxs=[0], mandarin_primary_idx=0),
        dict(codepoint=TEST_OOD, split="test_ood", variant_cluster_id=8, mandarin_syll_idxs=[1], mandarin_primary_idx=1),
    ]
    for index, row in enumerate(rows):
        row["glyph_cache_idx"] = index
    path = data / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return data, _cache(tmp_path, [row["codepoint"] for row in rows]), sha256_file(path)


def test_render_maps_full_ink_to_black_and_empty_space_to_white():
    mean = torch.tensor(probe.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(probe.IMAGENET_STD).view(1, 3, 1, 1)
    sdf = torch.stack([torch.ones(1, 128, 128), -torch.ones(1, 128, 128)])
    images = probe.render_for_encoder(sdf)
    assert images.shape == (2, 3, 224, 224)
    raw = images * std + mean
    assert raw[0].abs().max() < 1e-5
    assert (raw[1] - 1).abs().max() < 1e-5


def test_neighbour_vote_skips_repeated_clusters_and_takes_the_next_one():
    reference = torch.tensor([[1.0, 0.0], [0.99, 0.05], [0.9, 0.3], [0.0, 1.0]])
    query = torch.tensor([[1.0, 0.0]])
    kwargs = dict(codepoints=[1, 2, 3, 4], clusters=[7, 7, 8, 9],
                  syllables=[[0], [1], [2], [3]], num_syllables=4)
    two = probe.neighbour_scores(query, reference, neighbours=2, **kwargs)
    assert two[0].tolist() == [1.0, -math.inf, 1.0, -math.inf]
    three = probe.neighbour_scores(query, reference, neighbours=3, **kwargs)
    assert three[0].tolist() == [1.0, -math.inf, 1.0, 1.0]


def test_neighbour_vote_counts_each_reading_once_per_neighbour():
    reference = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    scores = probe.neighbour_scores(
        torch.tensor([[1.0, 0.0]]), reference, codepoints=[5, 6], clusters=[1, 2],
        syllables=[[2, 2, 0], [1]], num_syllables=4, neighbours=1,
    )
    assert scores[0].tolist() == [1.0, -math.inf, 1.0, -math.inf]


def test_neighbour_ties_break_by_codepoint_and_by_inventory_index():
    identical = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    scores = probe.neighbour_scores(
        torch.tensor([[1.0, 0.0]]), identical, codepoints=[20, 10], clusters=[1, 2],
        syllables=[[0], [1]], num_syllables=2, neighbours=1,
    )
    assert scores[0].tolist() == [-math.inf, 1.0]

    tied = torch.tensor([[1.0, 0.0]])
    scores = probe.neighbour_scores(
        torch.tensor([[1.0, 0.0]]), tied, codepoints=[1], clusters=[1],
        syllables=[[6, 2, 4, 0, 5, 1, 3]], num_syllables=7, neighbours=1,
    )
    kept_in_top5 = probe.top5_metrics(scores, torch.tensor([4]), probe.pad_targets([[4]]))
    dropped = probe.top5_metrics(scores, torch.tensor([5]), probe.pad_targets([[5]]))
    assert kept_in_top5["primary_hits"] == 1
    assert dropped["primary_hits"] == 0


def test_top5_counts_only_finite_predictions():
    scores = torch.tensor([[1.0, -math.inf, 1.0, -math.inf]])
    missed = probe.top5_metrics(scores, torch.tensor([1]), probe.pad_targets([[1, 3]]))
    assert missed["n"] == 1
    assert missed["primary_hits"] == 0 and missed["any_hits"] == 0
    hit = probe.top5_metrics(scores, torch.tensor([2]), probe.pad_targets([[3, 0]]))
    assert hit["primary_hits"] == 1 and hit["primary_top5"] == 1.0
    assert hit["any_hits"] == 1 and hit["any_top5"] == 1.0


def test_structured_head_trains_for_two_epochs_with_finite_metrics():
    inventory = SyllableInventorySpec(
        "mandarin", ("ma", "ba", "pa"), ("initial_idx", "tone_idx"), (3, 2),
        torch.tensor([[0, 0], [1, 0], [2, 1]], dtype=torch.int64),
    )
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(12, 8, generator=generator)
    targets = probe.pad_targets([[i % 3] for i in range(12)])
    evaluation = {
        split: (torch.randn(4, 8, generator=generator), torch.tensor([0, 1, 2, 0]),
                probe.pad_targets([[0], [1], [2], [0]]))
        for split in ("val_in", "val_ood")
    }
    history = probe.train_structured_head(
        features, targets, inventory, evaluation, epochs=2, seed=3, device=torch.device("cpu"),
    )
    assert [record["epoch"] for record in history] == [1, 2]
    for record in history:
        assert math.isfinite(record["loss"])
        for split in ("val_in", "val_ood"):
            assert record[split]["n"] == 4
            assert math.isfinite(record[split]["primary_top5"])
            assert math.isfinite(record[split]["any_top5"])
    json.dumps(history, allow_nan=False)


def test_loader_refuses_a_table_whose_hash_differs_from_the_manifest(tmp_path):
    data, cache, digest = _table(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"split_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="split table SHA-256"):
        probe.load_probe_table(data, cache, num_syllables=2, split_manifest=manifest)
    manifest.write_text(json.dumps({"split_sha256": digest}))
    table = probe.load_probe_table(data, cache, num_syllables=2, split_manifest=manifest)
    assert table.split_sha256 == digest


def test_loader_returns_only_training_and_validation_rows(tmp_path):
    data, cache, digest = _table(tmp_path)
    table = probe.load_probe_table(data, cache, num_syllables=2)
    assert table.split_sha256 == digest
    assert [row.codepoint for row in table.pool] == [TRAIN_A, TRAIN_B]
    assert [row.codepoint for row in table.val_in] == [VAL_IN]
    assert [row.codepoint for row in table.val_ood] == [VAL_OOD]
    loaded = {row.codepoint for row in (*table.pool, *table.val_in, *table.val_ood)}
    assert not loaded & {TEST_IN, TEST_OOD}


def test_random_small_is_unpretrained_and_patch_mean_skips_prefix_tokens():
    pytest.importorskip("timm")
    device = torch.device("cpu")
    model, metadata = probe.build_encoder("random-small", seed=0, device=device)
    assert metadata["pretrained"] is False
    assert metadata["num_prefix_tokens"] == model.num_prefix_tokens == 1
    sdf = torch.full((2, 1, 128, 128), -1.0)
    sdf[..., 40:60, 40:60] = 1.0
    features = probe.timm_features(model, iter([sdf]), device)
    width = model.num_features
    assert features["cls"].shape == (2, width)
    assert features["patch-mean"].shape == (2, width)
    with torch.no_grad():
        tokens = model.forward_features(probe.render_for_encoder(sdf))
    expected = tokens[:, model.num_prefix_tokens:].mean(dim=1)
    torch.testing.assert_close(features["patch-mean"], expected, atol=1e-5, rtol=1e-5)
