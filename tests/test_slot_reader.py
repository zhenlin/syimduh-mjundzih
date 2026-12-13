from dataclasses import replace

import numpy as np
import pytest
import torch

from sdmd.ids.parser import annotate_roles, parse_ids
from sdmd.ids.regions import localisation_targets
from sdmd.model.pooled_reader import PooledPhonologyReader
from sdmd.model.reader import SpatialPhonologyReader, loss_weights, reader_loss
from sdmd.types import GlyphBatch, SyllableInventorySpec
from tools.build_localisation_targets import build_targets


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 8))
    yield
    torch.set_num_threads(previous)


def inventory():
    return SyllableInventorySpec(
        variety="mandarin", syllables=("ma1", "ma2", "ba1", "ba2"),
        feature_names=("initial", "tone"), feature_cardinalities=(2, 2),
        feature_table=torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.int64),
    )


def batch(batch_size=4, *, labels=True):
    mask = torch.full((batch_size,), labels, dtype=torch.bool)
    return GlyphBatch(
        sdf=torch.randn(batch_size, 1, 128, 128), codepoint=torch.arange(batch_size),
        radical_idx=torch.zeros(batch_size, dtype=torch.long), radical_mask=mask.clone(),
        total_strokes=torch.ones(batch_size), strokes_mask=mask.clone(),
        mandarin_targets=torch.tensor([[0, -1], [1, -1], [2, -1], [3, -1]])[:batch_size],
        mandarin_mask=mask.clone(), mandarin_primary=torch.zeros(batch_size, dtype=torch.long),
        cantonese_targets=torch.full((batch_size, 1), -1), cantonese_mask=torch.zeros_like(mask),
        mc_targets=torch.full((batch_size, 1), -1), mc_mask=torch.zeros_like(mask),
        semantic_idx=torch.zeros(batch_size, dtype=torch.long), semantic_mask=mask.clone(),
        loc_targets=torch.zeros(batch_size, 2, 16, 16), loc_mask=torch.zeros(batch_size, 2, dtype=torch.bool),
        layout_sdf=None, layout_mask=None,
    )


def test_spatial_reader_full_size_maps_and_raw_logits():
    model = SpatialPhonologyReader({"mandarin": inventory()})
    model.eval()
    assert 4_000_000 <= sum(p.numel() for p in model.parameters()) <= 8_000_000
    output = model(torch.randn(4, 1, 128, 128))
    assert output.logits["mandarin"].shape == (4, 4)
    assert torch.allclose(output.attn_maps.sum(dim=1), torch.ones(4, 16, 16), atol=1e-5)
    assert torch.allclose(output.logits["mandarin"], model.heads["mandarin"].score_embeddings(
        output.z_phon, model.heads["mandarin"].embedder()))
    output.logits["mandarin"].sum().backward()


def test_reading_only_has_no_structural_heads_or_gradients():
    torch.manual_seed(9)
    reader_only = SpatialPhonologyReader({"mandarin": inventory()}, supervision="reading-only")
    torch.manual_seed(9)
    structured = SpatialPhonologyReader({"mandarin": inventory()}, supervision="structured")
    assert torch.equal(reader_only.backbone.stem[0].weight, structured.backbone.stem[0].weight)
    assert torch.equal(reader_only.transformer[0].qkv.weight, structured.transformer[0].qkv.weight)
    b = batch()
    output = reader_only(b.sdf)
    losses = reader_loss(reader_only, output, b, reading_loss="set")
    original = losses["total"].detach().clone()
    expected, = torch.autograd.grad(losses["total"], output.z_phon, retain_graph=True)
    b.radical_idx.fill_(42)
    b.semantic_idx.fill_(9)
    b.total_strokes.fill_(99)
    b.loc_targets.fill_(1)
    modified = reader_loss(reader_only, output, b)["total"]
    assert torch.equal(original, modified.detach())
    actual, = torch.autograd.grad(modified, output.z_phon)
    assert torch.equal(expected, actual)
    assert "semantic" not in output.logits and "radical" not in output.logits
    assert reader_only.semantic_head is None and reader_only.radical_head is None


def test_structured_all_missing_is_finite_and_localisation_optional():
    model = SpatialPhonologyReader({"mandarin": inventory()}, supervision="structured")
    b = batch(labels=False)
    output = model(b.sdf)
    values = reader_loss(model, output, b, localisation=True)
    assert all(torch.isfinite(value) for value in values.values())
    values["total"].backward()
    assert "localisation" in loss_weights(model)
    assert "localisation" not in loss_weights(model, localisation=False)


def test_pooled_reader_shares_backbone_shape_and_is_reading_only():
    torch.manual_seed(14)
    model = PooledPhonologyReader({"mandarin": inventory()})
    torch.manual_seed(14)
    slot = SpatialPhonologyReader({"mandarin": inventory()})
    assert torch.equal(model.heads["mandarin"].log_temperature, slot.heads["mandarin"].log_temperature)
    assert torch.equal(model.heads["mandarin"].embedder.E_syll.weight,
                       slot.heads["mandarin"].embedder.E_syll.weight)
    output = model(torch.randn(2, 1, 128, 128))
    assert output.attn_maps is None and output.z_sem is None
    assert output.logits["mandarin"].shape == (2, 4)
    assert model.semantic_head is None and model.radical_head is None


@pytest.mark.parametrize("model_class", [SpatialPhonologyReader, PooledPhonologyReader])
def test_four_glyph_overfit_for_fifteen_steps(model_class):
    torch.manual_seed(20261212)
    model = model_class({"mandarin": inventory()}).to(memory_format=torch.channels_last)
    model.eval()
    axis = torch.arange(128) - 64
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    forms = (10 - x.abs(), 10 - y.abs(), 7 - (x - y).abs(),
             7 - ((x.square() + y.square()).float().sqrt() - 30).abs())
    sdf = torch.stack(forms).float().unsqueeze(1).div(8).clamp(-1, 1)
    b = replace(batch(), sdf=sdf)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    initial = None
    for step in range(15):
        optimizer.zero_grad(set_to_none=True)
        loss = reader_loss(model, model(b.sdf), b)["total"]
        if initial is None:
            initial = loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert loss.item() < initial
    assert model(sdf).logits["mandarin"].argmax(dim=1).tolist() == [0, 1, 2, 3]


def test_localisation_region_targets_follow_direct_role_and_em_box():
    left = "M 80 200 L 360 200 L 360 700 L 80 700 Z"
    right = "M 650 200 L 930 200 L 930 700 L 650 700 Z"
    dictionary = {"matches": [[0], [1]], "decomposition": "⿰氵可",
                  "etymology": {"semantic": "氵", "phonetic": "可"}}
    graphics = {"strokes": [left, right]}
    target, mask = localisation_targets(dictionary, graphics, semantic_side=0, phonetic_side=1)
    assert mask.tolist() == [True, True]
    sem_x = np.where(target[0].sum(axis=0) > 0)[0].mean()
    phon_x = np.where(target[1].sum(axis=0) > 0)[0].mean()
    assert sem_x < 8 and phon_x > 8
    assert 0.1 < target.sum(axis=(1, 2)).min() / 256 < 0.9


def test_localisation_cache_keeps_input_row_order_and_role_sides():
    cp_sem_left, cp_sem_right = 0x6CB3, 0x6CB1
    left = "M 80 200 L 360 200 L 360 700 L 80 700 Z"
    right = "M 650 200 L 930 200 L 930 700 L 650 700 Z"
    ids = {cp_sem_left: [parse_ids("⿰氵可")], cp_sem_right: [parse_ids("⿰可氵")]}
    etymologies = {
        cp_sem_left: {"type": "pictophonetic", "semantic": "氵", "phonetic": "可"},
        cp_sem_right: {"type": "pictophonetic", "semantic": "氵", "phonetic": "可"},
    }
    annotations = annotate_roles(ids, etymologies)
    dictionary = {
        cp_sem_left: {"character": "河", "decomposition": "⿰氵可", "matches": [[0], [1]], "etymology": etymologies[cp_sem_left]},
        cp_sem_right: {"character": "汗", "decomposition": "⿰可氵", "matches": [[1], [0]], "etymology": etymologies[cp_sem_right]},
    }
    graphics = {
        cp_sem_left: {"character": "河", "strokes": [left, right]},
        cp_sem_right: {"character": "汗", "strokes": [left, right]},
    }
    rows = [{"codepoint": cp_sem_right, "split": "train"}, {"codepoint": cp_sem_left, "split": "train"}]
    codepoints, targets, mask, digest = build_targets(
        rows, dictionary, graphics, annotations, split_name="train", split_hash="f" * 64)
    assert codepoints.tolist() == [cp_sem_right, cp_sem_left]
    assert targets.shape == (2, 2, 16, 16)
    assert mask.tolist() == [[True, True], [True, True]]
    # Semantic and phonetic targets follow the etymology roles for both orders.
    assert targets[0, 0].sum(axis=0).argmax() < 8
    assert targets[1, 0].sum(axis=0).argmax() < 8
    assert digest == "f" * 64
