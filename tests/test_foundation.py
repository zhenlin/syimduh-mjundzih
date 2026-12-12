from dataclasses import replace

import pytest
import torch

from sdmd.types import GlyphBatch, ReaderOutput, SDFConfig, SyllableInventorySpec, is_ideograph


def test_sdf_config_defaults_and_validation() -> None:
    assert SDFConfig() == SDFConfig(size=128, margin_px=8, supersample=4, clamp_px=8.0)
    with pytest.raises(ValueError, match="positive"):
        SDFConfig(size=0)
    with pytest.raises(ValueError, match="non-empty em square"):
        SDFConfig(size=16, margin_px=8)
    with pytest.raises(ValueError, match="finite and positive"):
        SDFConfig(clamp_px=float("inf"))


def test_inventory_spec_validates_feature_table() -> None:
    inventory = SyllableInventorySpec(
        variety="mandarin",
        syllables=("ma1", "ba1"),
        feature_names=("initial", "tone"),
        feature_cardinalities=(2, 5),
        feature_table=torch.tensor([[0, 1], [1, 1]], dtype=torch.int64),
    )
    assert inventory.feature_table.dtype == torch.int64
    assert inventory.feature_table.shape == (2, 2)

    with pytest.raises(TypeError, match="torch.int64"):
        SyllableInventorySpec("mandarin", ("ma1",), ("tone",), (5,), torch.zeros((1, 1)))
    with pytest.raises(ValueError, match="shape"):
        SyllableInventorySpec(
            "mandarin", ("ma1",), ("initial", "tone"), (2, 5),
            torch.zeros((1, 1), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="exceeds cardinality"):
        SyllableInventorySpec(
            "mandarin", ("ma1",), ("tone",), (5,),
            torch.tensor([[5]], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="at least one feature"):
        SyllableInventorySpec("middle_chinese", (), (), (), torch.empty((0, 0), dtype=torch.int64))


def test_batch_and_reader_output_validate_shapes() -> None:
    batch = GlyphBatch(
        sdf=torch.zeros((2, 1, 128, 128)),
        codepoint=torch.tensor([0x4E00, 0x4E01]),
        radical_idx=torch.tensor([1, 2]), radical_mask=torch.tensor([True, True]),
        total_strokes=torch.tensor([1, 2]), strokes_mask=torch.tensor([True, True]),
        mandarin_targets=torch.tensor([[3, -1], [4, 5]]), mandarin_mask=torch.tensor([True, True]),
        mandarin_primary=torch.tensor([3, 4]),
        cantonese_targets=torch.empty((2, 0), dtype=torch.int64), cantonese_mask=torch.tensor([False, False]),
        mc_targets=torch.empty((2, 0), dtype=torch.int64), mc_mask=torch.tensor([False, False]),
        semantic_idx=torch.tensor([-1, -1]), semantic_mask=torch.tensor([False, False]),
        loc_targets=None, loc_mask=torch.zeros((2, 2), dtype=torch.bool),
        layout_sdf=None, layout_mask=None,
    )
    assert batch.sdf.shape == (2, 1, 128, 128)
    with pytest.raises(ValueError, match="loc_mask"):
        replace(batch, loc_mask=torch.zeros(2, dtype=torch.bool))

    output = ReaderOutput(
        z_phon=torch.zeros((2, 256)), z_sem=None, pooled=torch.zeros((2, 256)),
        attn_maps=None, logits={"mandarin": torch.zeros((2, 10))}, strokes=torch.zeros(2),
    )
    assert output.logits["mandarin"].shape == (2, 10)
    with pytest.raises(ValueError, match="logits"):
        replace(output, logits={"bad": torch.tensor(1.0)})


@pytest.mark.parametrize(
    "codepoint",
    (0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0x20000, 0x2EBEF, 0x30000, 0x3134F),
)
def test_is_ideograph_inclusive_range_boundaries(codepoint: int) -> None:
    assert is_ideograph(codepoint)


@pytest.mark.parametrize("codepoint", (0x33FF, 0x4DC0, 0x4DFF, 0xA000, 0x2EBF0, 0x2F800, 0x2FFFF, 0x31350))
def test_is_ideograph_excludes_out_of_range_values(codepoint: int) -> None:
    assert not is_ideograph(codepoint)
