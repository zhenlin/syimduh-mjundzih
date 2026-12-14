import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from sdmd.data_v2 import GlyphBatchIterator, _component_grid, normalise_component_scale
from sdmd.phonology.inventory import write_inventories
from sdmd.types import SyllableInventorySpec


def _inventory():
    return SyllableInventorySpec("mandarin", ("ma", "ba"), ("initial_idx",), (2,),
                                 torch.tensor([[0], [1]], dtype=torch.long))


def _fixture(tmp_path, *, with_localisation=False):
    data = tmp_path / "processed"
    data.mkdir()
    write_inventories({"mandarin": _inventory()}, data)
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
    images[:, :, 36:60, 42:66] = 1
    images.tofile(f"{cache}.fp16.mmap")
    (tmp_path / "sdf.meta.json").write_text(json.dumps({
        "shape": [3, 1, 128, 128], "dtype": "float16",
        "codepoints": [row["codepoint"] for row in rows],
    }))
    if with_localisation:
        targets = np.zeros((2, 2, 16, 16), dtype=np.float32)
        targets[:, :, 4:8, 5:9] = 1
        np.savez(data / "loc_targets.npz", codepoints=np.array([row["codepoint"] for row in rows[:2]]),
                 targets=targets, mask=np.ones((2, 2), dtype=bool), split_sha256=np.array(digest))
    return data, cache


def test_component_grid_piecewise_mapping_and_preserves_padding():
    values = torch.tensor([-1.2, -1.0, -0.4, 0.0, 0.6, 1.0, 1.2])
    grid = torch.stack((values, values), dim=-1).reshape(1, 1, -1, 2)
    offsets = torch.tensor([[0.25, -0.25]])
    warped = _component_grid(grid, offsets)
    x = warped[0, 0, :, 0]
    torch.testing.assert_close(x[0], values[0])
    torch.testing.assert_close(x[-1], values[-1])
    torch.testing.assert_close(x[2], (values[2] - .25) / 1.25)
    torch.testing.assert_close(x[4], (values[4] - .25) / .75)
    y = warped[0, 0, :, 1]
    torch.testing.assert_close(y[2], (values[2] + .25) / .75)
    torch.testing.assert_close(y[4], (values[4] + .25) / 1.25)


def test_default_component_scaling_is_noop_and_draws_are_deterministic(tmp_path):
    data, cache = _fixture(tmp_path)
    default = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=23)
    explicit_zero = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=23, component_scale_px=0)
    enabled = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=23, component_scale_px=8)
    a = next(default.batches(epoch=2)).sdf
    assert torch.equal(a, next(explicit_zero.batches(epoch=2)).sdf)
    first = next(enabled.batches(epoch=2)).sdf
    torch.rand(20)
    assert torch.equal(first, next(enabled.batches(epoch=2)).sdf)
    assert not torch.equal(a, first)


def test_validation_ignores_component_scaling(tmp_path):
    data, cache = _fixture(tmp_path)
    plain = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="val_in", component_scale_px=0)
    configured = GlyphBatchIterator(data_dir=data, sdf_cache=cache, split="val_in", component_scale_px=16)
    assert torch.equal(next(plain.batches()).sdf, next(configured.batches()).sdf)


def test_fresh_view_each_epoch_keeps_one_copy_per_glyph(tmp_path):
    data, cache = _fixture(tmp_path)
    reader = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=1, component_scale_px=8)
    original = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=1)
    views = []
    for epoch in range(2):
        batches = list(reader.batches(epoch))
        assert len(batches) == len(reader) == len(original) == 2
        ids = [b.codepoint.item() for b in batches]
        assert ids == [b.codepoint.item() for b in original.batches(epoch)]
        assert sorted(ids) == [0x4E00, 0x4E01]
        views.append(batches[ids.index(0x4E00)].sdf)
    assert not torch.equal(*views)


@pytest.mark.parametrize("value", [-0.01, 16.01, float("nan"), float("inf"), True, "2"])
def test_component_scale_px_validation(tmp_path, value):
    with pytest.raises(ValueError, match="component_scale_px"):
        GlyphBatchIterator(data_dir=tmp_path, component_scale_px=value)


@pytest.mark.parametrize("value", [(), (1,), (1, 2, 3), (0, float("nan")), (0, float("inf"))])
def test_component_scale_pair_validation(value):
    with pytest.raises(ValueError, match="component_scale_px"):
        normalise_component_scale(value)


def test_component_scale_normalisation_canonicalises_equal_pairs():
    assert normalise_component_scale(8) == 8.0
    assert normalise_component_scale((8, 8)) == 8.0
    assert normalise_component_scale([12, 8]) == (12.0, 8.0)


def _captured_offsets(monkeypatch, data, cache, component_scale_px):
    import sdmd.data_v2 as data_v2

    offsets_seen = []
    original = data_v2._component_grid

    def capture(grid, offsets):
        offsets_seen.append(offsets.clone())
        return original(grid, offsets)

    with monkeypatch.context() as patcher:
        patcher.setattr(data_v2, "_component_grid", capture)
        iterator = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2, seed=41,
                                      component_scale_px=component_scale_px)
        batch = next(iterator.batches(epoch=4))
    return offsets_seen[0], batch.sdf


def test_pair_offsets_scale_x_independently_and_keep_y_draws(monkeypatch, tmp_path):
    data, cache = _fixture(tmp_path)
    offsets_8, _ = _captured_offsets(monkeypatch, data, cache, 8)
    offsets_12_8, _ = _captured_offsets(monkeypatch, data, cache, (12, 8))
    assert torch.equal(offsets_12_8[:, 1], offsets_8[:, 1])
    torch.testing.assert_close(offsets_12_8[:, 0], offsets_8[:, 0] * 1.5, rtol=1e-6, atol=0)


def test_zero_axis_and_equal_pair_are_bitwise_scalar(monkeypatch, tmp_path):
    data, cache = _fixture(tmp_path)
    scalar_offsets, scalar_sdf = _captured_offsets(monkeypatch, data, cache, 8)
    equal_offsets, equal_sdf = _captured_offsets(monkeypatch, data, cache, (8, 8))
    assert torch.equal(scalar_offsets, equal_offsets)
    assert torch.equal(scalar_sdf, equal_sdf)
    zero_x_offsets, _ = _captured_offsets(monkeypatch, data, cache, (0, 8))
    assert torch.count_nonzero(zero_x_offsets[:, 0]) == 0
    assert torch.equal(zero_x_offsets[:, 1], scalar_offsets[:, 1])


def test_scalar_offsets_retain_legacy_draws_and_arithmetic(monkeypatch, tmp_path):
    data, cache = _fixture(tmp_path)
    actual, _ = _captured_offsets(monkeypatch, data, cache, 8)
    generator = torch.Generator(device="cpu").manual_seed(41 + 4 * 1_000_003)
    torch.rand((2, 2), generator=generator)  # translation
    torch.rand((2, 1), generator=generator)  # scale
    torch.rand((2, 1, 1, 1), generator=generator)  # SDF jitter
    unit = torch.rand((2, 2), generator=generator)
    enabled = torch.rand((2, 2), generator=generator) < .5
    expected = (unit * 2 - 1) * (8 / 64)
    expected = torch.where(enabled, expected, torch.zeros_like(expected))
    assert torch.equal(actual, expected)


def test_localisation_grid_uses_same_component_mapping(tmp_path, monkeypatch):
    grids = {}
    sample = F.grid_sample

    def record_grid(values, grid, *args, **kwargs):
        grids[grid.shape[1]] = grid
        return sample(values, grid, *args, **kwargs)

    monkeypatch.setattr(F, "grid_sample", record_grid)
    data, cache = _fixture(tmp_path, with_localisation=True)
    reader = GlyphBatchIterator(data_dir=data, sdf_cache=cache, batch_size=2,
                                supervision="structured", component_scale_px=10)
    batch = next(reader.batches(epoch=1))
    assert batch.loc_targets is not None
    assert batch.loc_targets.shape == (2, 2, 16, 16)
    # Away from the centre seam and padded edges, both sampled maps are
    # affine. Each 16² sample lies at the mean of its 8×8 fine-grid block.
    coarse = grids[128].reshape(2, 16, 8, 16, 8, 2).mean((2, 4))
    for region in (slice(2, 5), slice(11, 14)):
        torch.testing.assert_close(coarse[:, region, region], grids[16][:, region, region],
                                   atol=2e-6, rtol=0)
