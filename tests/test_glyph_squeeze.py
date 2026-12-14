import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from sdmd.data_v2 import GlyphBatchIterator, _inverse_squeeze_grid
from sdmd.phonology.inventory import write_inventories
from sdmd.types import SyllableInventorySpec


def _fixture(tmp_path, *, localisation=False):
    data = tmp_path / "processed"
    data.mkdir()
    inventory = SyllableInventorySpec("mandarin", ("ma", "ba"), ("initial_idx",), (2,),
                                      torch.tensor([[0], [1]], dtype=torch.long))
    write_inventories({"mandarin": inventory}, data)
    rows = [
        {"codepoint": 0x4E00 + i, "char": chr(0x4E00 + i), "glyph_cache_idx": i,
         "variant_cluster_id": i, "family_key": "f", "family_tags": [],
         "split": "train" if i < 2 else "val_in", "radical_idx": i,
         "total_strokes": i + 1, "mandarin_syll_idxs": [0], "mandarin_primary_idx": 0,
         "cantonese_syll_idxs": [], "mc_syll_idxs": [], "mmah_semantic": "water"}
        for i in range(3)
    ]
    table_path = data / "characters_v2.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path)
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    cache = tmp_path / "sdf"
    images = np.full((3, 1, 128, 128), -1, dtype=np.float16)
    images[:, :, 48:80, 42:62] = 1
    images.tofile(f"{cache}.fp16.mmap")
    (tmp_path / "sdf.meta.json").write_text(json.dumps({
        "shape": [3, 1, 128, 128], "dtype": "float16",
        "codepoints": [row["codepoint"] for row in rows],
    }))
    if localisation:
        targets = np.zeros((2, 2, 16, 16), dtype=np.float32)
        targets[:, :, 6:10, 5:8] = 1
        np.savez(data / "loc_targets.npz", codepoints=np.array([r["codepoint"] for r in rows[:2]]),
                 targets=targets, mask=np.ones((2, 2), dtype=bool), split_sha256=np.array(digest))
    return data, cache


def test_inverse_squeeze_geometry_keeps_anchor_and_height():
    x = torch.tensor([-0.5, 0.0, 2 * (116 / 128) - 1])
    y = torch.tensor([-0.4, 0.0, 0.4])
    grid = torch.stack((x, y), dim=-1).reshape(1, 1, 3, 2)
    right_anchor = torch.tensor([2 * (116 / 128) - 1])
    mapped = _inverse_squeeze_grid(grid, torch.tensor([0.6]), right_anchor, torch.tensor([True]))
    torch.testing.assert_close(mapped[0, 0, 2, 0], right_anchor[0])
    expected_source = right_anchor[0] + (x[0] - right_anchor[0]) / .6
    torch.testing.assert_close(mapped[0, 0, 0, 0], expected_source)
    assert torch.equal(mapped[..., 1], grid[..., 1])
    inactive = _inverse_squeeze_grid(grid, torch.tensor([.6]), right_anchor, torch.tensor([False]))
    assert torch.equal(inactive, grid)


@pytest.mark.parametrize("anchor_px,bar,expected_direction", [(116, (42, 62), 1), (12, (70, 90), -1)])
def test_squeeze_moves_and_narrows_glyph_towards_anchor(anchor_px, bar, expected_direction):
    sdf = torch.full((1, 1, 128, 128), -1.0)
    sdf[:, :, 45:83, bar[0]:bar[1]] = 1
    identity = F.affine_grid(torch.eye(2, 3).reshape(1, 2, 3), sdf.shape, align_corners=False)
    anchor = torch.tensor([2 * (anchor_px / 128) - 1])
    grid = _inverse_squeeze_grid(identity, torch.tensor([.6]), anchor, torch.tensor([True]))
    squeezed = F.grid_sample(sdf + 1, grid, padding_mode="zeros", align_corners=False) - 1
    ys, xs = torch.where(squeezed[0, 0] > 0)
    assert ys.min() >= 45 and ys.max() <= 82
    assert int(xs.max() - xs.min() + 1) < bar[1] - bar[0]
    original_centre = sum(bar) / 2
    squeezed_centre = float(xs.float().mean())
    assert (squeezed_centre - original_centre) * expected_direction > 0


def test_squeeze_is_deterministic_and_disabled_or_inactive_is_identical(tmp_path, monkeypatch):
    data, cache = _fixture(tmp_path)
    base = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=2)
    expected = next(base.batches(epoch=3)).sdf
    enabled = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=2, glyph_squeeze=True)
    calls = 0
    original_rand = torch.rand

    def inactive(shape, *args, **kwargs):
        nonlocal calls
        if shape == (2,) and kwargs.get("generator") is not None:
            calls += 1
            if calls == 1:
                return torch.ones(shape)
        return original_rand(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "rand", inactive)
    first = next(enabled.batches(epoch=3)).sdf
    assert calls == 3  # activation, width and anchor draws
    assert torch.equal(first, expected)

    monkeypatch.setattr(torch, "rand", original_rand)
    a = next(enabled.batches(epoch=3)).sdf
    torch.rand(100)
    b = next(enabled.batches(epoch=3)).sdf
    assert torch.equal(a, b)
    assert not torch.equal(a, expected)


def test_disabled_squeeze_and_validation_views_are_unchanged(tmp_path):
    data, cache = _fixture(tmp_path)
    no_squeeze = GlyphBatchIterator(data_dir=data, sdf_cache=cache, seed=18, glyph_squeeze=False, augment=False)
    disabled = GlyphBatchIterator(data_dir=data, sdf_cache=cache, seed=18, glyph_squeeze=True, augment=False)
    assert torch.equal(next(no_squeeze.batches(epoch=1)).sdf, next(disabled.batches(epoch=1)).sdf)
    plain_val = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="val_in", glyph_squeeze=False)
    squeeze_val = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="val_in", glyph_squeeze=True)
    assert torch.equal(next(plain_val.batches()).sdf, next(squeeze_val.batches()).sdf)


def test_same_squeeze_mapping_is_applied_to_localisation_grid(tmp_path, monkeypatch):
    import sdmd.data_v2 as data_v2

    data, cache = _fixture(tmp_path, localisation=True)
    grids, params = [], []
    original = data_v2._inverse_squeeze_grid

    def capture(grid, widths, anchors, active):
        grids.append(grid.clone())
        params.append((widths.clone(), anchors.clone(), active.clone()))
        return original(grid, widths, anchors, active)

    monkeypatch.setattr(data_v2, "_inverse_squeeze_grid", capture)
    iterator = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2,
                                  supervision="structured", glyph_squeeze=True, seed=12)
    batch = next(iterator.batches(epoch=0))
    assert batch.loc_targets is not None
    assert len(grids) == 2
    assert torch.equal(params[0][0], params[1][0])
    assert torch.equal(params[0][1], params[1][1])
    assert torch.equal(params[0][2], params[1][2])
    squeeze_grids = [original(grid, *param) for grid, param in zip(grids, params, strict=True)]
    fine = squeeze_grids[0].reshape(2, 16, 8, 16, 8, 2).mean((2, 4))
    torch.testing.assert_close(fine[:, 2:14, 2:14], squeeze_grids[1][:, 2:14, 2:14], atol=2e-6, rtol=0)
