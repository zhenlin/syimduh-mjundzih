"""The optional shape match must recover a shifted glyph independently of phonology."""

import json

import numpy as np
import pytest
import torch

from sdmd.curation.orientation import nearest_orientation
from sdmd.glyph.cache import SDFCacheReader


def test_orientation_uses_the_full_reference_and_tolerates_shifts(tmp_path):
    fields = np.full((3, 1, 128, 128), -1, dtype=np.float16)
    fields[0, :, 56:61, 12:116] = 1
    fields[1, :, 16:112, 56:61] = 1
    fields[2] = np.maximum(fields[0], fields[1])
    fields.tofile(tmp_path / "tiny.fp16.mmap")
    (tmp_path / "tiny.meta.json").write_text(json.dumps({
        "shape": fields.shape, "dtype": "float16", "codepoints": [1, 2, 3],
    }))
    cache = SDFCacheReader(tmp_path / "tiny")
    queries = torch.from_numpy(fields[[2, 0]]).roll((3, -3), dims=(-2, -1))
    result = nearest_orientation(queries, cache, torch.device("cpu"), chunk_size=2)
    assert [r["codepoint"] for r in result] == [3, 1]
    for row in result:
        assert ord(row["char"]) == row["codepoint"]
        assert row["score"] == pytest.approx(1, abs=1e-5)
    assert nearest_orientation(queries[:0], cache, torch.device("cpu")) == []
