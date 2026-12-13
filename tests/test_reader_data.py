import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd.data_v2 import GlyphBatchIterator
from sdmd.eval.baselines import evaluate_baselines
from sdmd.phonology.inventory import write_inventories
from sdmd.types import SyllableInventorySpec


def _inventory():
    return SyllableInventorySpec("mandarin", ("ma", "ba"),
                                 ("initial_idx", "rime_idx", "tone_idx"), (2, 1, 1),
                                 torch.tensor([[0, 0, 0], [1, 0, 0]], dtype=torch.int64))


def _fixture(tmp_path):
    data = tmp_path / "processed"
    data.mkdir()
    write_inventories({"mandarin": _inventory()}, data)
    rows = [
        {"codepoint": 0x4E00 + i, "char": chr(0x4E00 + i), "glyph_cache_idx": i,
         "variant_cluster_id": i, "family_key": "fam" if i < 2 else "other", "family_tags": [],
         "split": "train" if i < 2 else "val_in", "radical_idx": i if i < 2 else -1,
         "total_strokes": i + 1 if i < 2 else None,
         "mandarin_syll_idxs": [i % 2] if i < 2 else [0], "mandarin_primary_idx": i % 2 if i < 2 else 0,
         "cantonese_syll_idxs": [], "mc_syll_idxs": [], "mmah_semantic": "water" if i < 2 else None,
         "mmah_phonetic": chr(0x4E00) if i in (1, 2) else None}
        for i in range(3)
    ]
    table_path = data / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path)
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    cache = tmp_path / "sdf"
    array = np.zeros((3, 1, 128, 128), dtype=np.float16)
    array[:, :, 40:60, 40:60] = 1
    array.tofile(f"{cache}.fp16.mmap")
    (tmp_path / "sdf.meta.json").write_text(json.dumps({"shape": [3, 1, 128, 128], "dtype": "float16",
                                                             "codepoints": [r["codepoint"] for r in rows]}))
    return data, cache, rows, digest


def test_iterator_masking_order_and_deterministic_augmentation(tmp_path):
    data, cache, rows, _ = _fixture(tmp_path)
    plain = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="train", batch_size=2,
                               supervision="reading-only", augment=False)
    batch = next(plain.batches())
    assert len(plain) == 1
    assert set(batch.codepoint.tolist()) == {r["codepoint"] for r in rows[:2]}
    assert batch.mandarin_targets.shape == (2, 1)
    assert batch.mandarin_mask.all() and not batch.radical_mask.any()
    augmented = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="train", batch_size=2, seed=17)
    first = next(augmented.batches(epoch=3)).sdf
    torch.rand(100)
    second = next(augmented.batches(epoch=3)).sdf
    assert torch.equal(first, second)
    assert not torch.equal(first, batch.sdf)


def test_localisation_is_loaded_only_for_structured_training_and_hash_checked(tmp_path):
    data, cache, rows, digest = _fixture(tmp_path)
    np.savez(data / "loc_targets.npz", codepoints=np.array([rows[0]["codepoint"]]),
             targets=np.ones((1, 2, 16, 16), dtype=np.float32), mask=np.array([[True, False]]),
             split_sha256=np.array(digest))
    reader_only = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="train", supervision="reading-only")
    assert next(reader_only.batches()).loc_targets is None
    structured = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="train", supervision="structured", augment=False)
    batch = next(structured.batches())
    assert batch.radical_mask.all()
    assert batch.loc_targets.shape == (2, 2, 16, 16)
    assert batch.loc_mask[:, 0].sum() == 1
    np.savez(data / "loc_targets.npz", codepoints=np.array([rows[0]["codepoint"]]),
             targets=np.ones((1, 2, 16, 16), dtype=np.float32), mask=np.array([[True, False]]),
             split_sha256=np.array("0" * 64))
    with pytest.raises(ValueError, match="split hash"):
        GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="train", supervision="structured")


def test_baseline_reports_phonetic_copy_subgroup_and_supported_scores(tmp_path):
    data, cache, rows, digest = _fixture(tmp_path)
    from sdmd.glyph.cache import SDFCacheReader
    inventory = _inventory()
    result = evaluate_baselines(records=rows, cache=SDFCacheReader(cache), inventories={"mandarin": inventory},
                                splits=["val_in"], split_sha256=digest)
    assert result["split_sha256"] == digest
    assert result["phonetic_copy_supported_codepoints"]["val_in"]["mandarin"] == [rows[2]["codepoint"]]
    metric = result["splits"]["val_in"]["mandarin"]["phonetic_copy"]["phonetic_copy_supported"]
    assert metric["n"] == 1
    assert metric["metrics"]["primary_n"] == 1
    from sdmd.eval.baselines import _scores
    copy_scores = _scores(rows[:2], rows[2:], "mandarin", 2, "phonetic_copy")
    assert torch.isfinite(copy_scores[0, 0])
    assert not torch.isfinite(copy_scores[0, 1])


def test_augmentation_preserves_exterior_padding_and_role_alignment(tmp_path, monkeypatch):
    data, cache, rows, digest = _fixture(tmp_path)
    target = np.zeros((1, 2, 16, 16), dtype=np.float32)
    target[:, :, 5:8, 5:8] = 1
    np.savez(data / "loc_targets.npz", codepoints=np.array([rows[0]["codepoint"]]),
             targets=target, mask=np.ones((1, 2), bool), split_sha256=digest)
    # Choose a six-pixel translation, unit scale and positive threshold jitter.
    draws = iter((1., (1 - .93) / .12, 1.))
    monkeypatch.setattr(torch, "rand", lambda shape, **kwargs: torch.full(shape, next(draws)))
    batch = next(GlyphBatchIterator(data_dir=data, sdf_cache=cache, supervision="structured").batches())
    assert batch.sdf[:, :, -5:, :].eq(-1).all()
    assert batch.sdf[:, :, :, -5:].eq(-1).all()
    assert batch.sdf[:, :, 34:54, 34:54].gt(.9).all()
    observed = batch.loc_targets[batch.loc_mask]
    assert observed[:, 4, 4].all() and observed[:, 7, 7].lt(.1).all()


def test_no_copy_source_and_empty_split_report_unmeasured(tmp_path):
    from sdmd.glyph.cache import SDFCacheReader

    _, cache, rows, digest = _fixture(tmp_path)
    rows[2]["mmah_phonetic"] = "x"
    report = evaluate_baselines(
        records=rows, cache=SDFCacheReader(cache), inventories={"mandarin": _inventory()},
        splits=["val_in", "val_ood"], split_sha256=digest,
    )
    json.dumps(report, allow_nan=False)
    split = report["splits"]["val_in"]["mandarin"]
    assert split["phonetic_copy"]["coverage"] == 0
    assert split["phonetic_copy"]["metrics"]["primary_top5"] is None
    assert split["family"]["metrics"] == split["marginal"]["metrics"]
    assert report["splits"]["val_ood"]["mandarin"]["neighbour"]["metrics"]["n"] == 0


def test_shifted_neighbour_beats_unshifted_decoy_and_ignores_missing_readings():
    from sdmd.eval.baselines import _scores

    masks = torch.zeros(4, 1, 128, 128, dtype=torch.bool)
    masks[0, :, 24:34, 30:42] = True
    masks[1, :, 24:34, 34:44] = True
    masks[2:, :, 24:34, 34:46] = True
    rows = [
        {"glyph_cache_idx": i, "codepoint": 100 + i, "mandarin_syll_idxs": [i] if i < 2 else []}
        for i in range(4)
    ]
    logits = _scores(rows[:3], rows[3:], "mandarin", 2, "neighbour", masks)
    assert torch.isfinite(logits).tolist() == [[True, False]]


def test_structured_validation_only_loads_matching_evaluation_masks(tmp_path):
    data, cache, rows, digest = _fixture(tmp_path)
    kwargs = dict(data_dir=data, sdf_cache=cache, split="val_in", supervision="structured")
    (data / "loc_targets.npz").write_bytes(b"training file must never be opened")
    assert next(GlyphBatchIterator(**kwargs).batches()).loc_targets is None
    for row in (rows[2], rows[0]):
        np.savez(data / "loc_targets_val_in.npz", codepoints=np.array([row["codepoint"]]),
                 targets=np.ones((1, 2, 16, 16), np.float32), mask=np.ones((1, 2), bool),
                 split_sha256=digest)
        if row["split"] == "val_in":
            assert next(GlyphBatchIterator(**kwargs).batches()).loc_mask.all()
        else:
            with pytest.raises(ValueError, match="outside val_in"):
                GlyphBatchIterator(**kwargs)
