"""Compact Mandarin reader head integration tests."""

from __future__ import annotations

import pytest
import torch

from sdmd.model.compact_mandarin import CompactMandarinEmbedder
from sdmd.model.phonology_head import StructuredSyllableHead, SyllableInventoryEmbedder
from sdmd.model.pooled_reader import PooledPhonologyReader
from sdmd.model.reader import SpatialPhonologyReader
from sdmd.phonology.inventory import build_inventories


def mandarin_inventory():
    return build_inventories({1: {"kMandarin": ["mā", "má", "bā", "bá"]}})["mandarin"]


def cantonese_inventory():
    return build_inventories({1: {"kCantonese": ["maa1", "baa1"]}})["cantonese"]


def test_compact_embedder_is_fixed_and_direct_head_uses_32d_input():
    embedder = CompactMandarinEmbedder(mandarin_inventory())
    head = StructuredSyllableHead(embedder)
    first = embedder()
    second = embedder()

    assert embedder.dim == 32
    assert first.shape == (4, 32)
    assert torch.equal(first, second)
    assert not list(embedder.parameters())
    z = torch.randn(3, 32, requires_grad=True)
    logits = head(z)
    assert logits.shape == (3, 4)


def test_compact_head_projects_visual_features_and_shares_projection_for_candidates():
    embedder = CompactMandarinEmbedder(mandarin_inventory())
    head = StructuredSyllableHead(embedder, input_dim=256)
    z = torch.randn(2, 256)
    logits = head(z)
    candidates = head.score_candidates(z, embedder.feature_table[[0, 3]])
    torch.testing.assert_close(candidates, logits[:, [0, 3]])
    assert logits.shape == (2, 4)
    assert candidates.shape == (2, 2)
    assert torch.allclose(logits, head.score_embeddings(z, embedder()))
    candidates.sum().backward()
    assert head.input_projection is not None
    assert head.input_projection.weight.grad is not None
    assert torch.isfinite(head.input_projection.weight.grad).all()


@pytest.mark.parametrize("mode", ["set", "membership", "hierarchical"])
def test_compact_head_supports_existing_reading_losses_and_zero_residual(mode):
    head = StructuredSyllableHead(CompactMandarinEmbedder(mandarin_inventory()), input_dim=256)
    logits = head(torch.randn(2, 256))
    targets = torch.tensor([[0, 1], [3, -1]])
    mask = torch.tensor([True, True])
    loss = head.loss(logits, targets, mask, mode=mode)
    assert torch.isfinite(loss)
    assert head.embedder.residual_penalty.item() == 0.0
    loss.backward()
    assert head.input_projection.weight.grad is not None


def test_compact_reader_keeps_other_language_head_learned_and_legacy_default_shape():
    inventories = {"mandarin": mandarin_inventory(), "cantonese": cantonese_inventory()}
    compact = PooledPhonologyReader(inventories, mandarin_embedding="compact")
    assert isinstance(compact.heads["mandarin"].embedder, CompactMandarinEmbedder)
    assert isinstance(compact.heads["cantonese"].embedder, SyllableInventoryEmbedder)
    assert compact.heads["mandarin"].input_projection.in_features == 256
    assert compact.heads["mandarin"].input_projection.out_features == 32

    legacy = PooledPhonologyReader({"mandarin": mandarin_inventory()})
    assert isinstance(legacy.heads["mandarin"].embedder, SyllableInventoryEmbedder)
    assert legacy.heads["mandarin"].input_projection is None
    assert not any("input_projection" in key for key in legacy.state_dict())

    class StubBackbone(torch.nn.Module):
        def forward(self, sdf):
            return torch.randn(len(sdf), 5, 256, device=sdf.device)

    compact.backbone = StubBackbone()
    output = compact(torch.zeros(2, 1, 128, 128))
    assert output.z_phon.shape == (2, 256)
    assert output.logits["mandarin"].shape == (2, 4)
    assert output.logits["cantonese"].shape == (2, 2)


def test_spatial_reader_accepts_compact_mandarin_and_requires_inventory():
    reader = SpatialPhonologyReader({"mandarin": mandarin_inventory()}, mandarin_embedding="compact")
    assert isinstance(reader.heads["mandarin"].embedder, CompactMandarinEmbedder)
    with pytest.raises(ValueError, match="requires a Mandarin inventory"):
        PooledPhonologyReader({"cantonese": cantonese_inventory()}, mandarin_embedding="compact")
