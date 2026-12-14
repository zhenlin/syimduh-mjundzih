"""Training integration for the opt-in hierarchical Mandarin objective."""

from __future__ import annotations

import torch

from sdmd.model.phonology_head import HIERARCHICAL_WEIGHTS
from sdmd.model.pooled_reader import PooledPhonologyReader
from sdmd.model.reader import reader_loss
from sdmd.types import GlyphBatch, SyllableInventorySpec
from tools import train_reader


def _inventory(variety: str, syllables: tuple[str, ...]) -> SyllableInventorySpec:
    return SyllableInventorySpec(
        variety=variety, syllables=syllables,
        feature_names=("rime_idx", "initial_idx", "tone_idx", "place_idx"),
        feature_cardinalities=(1, 2, 2, 1),
        feature_table=torch.tensor([[0, i // 2, i % 2, 0] for i in range(len(syllables))]),
    )


def _batch(batch_size: int = 2) -> GlyphBatch:
    mask = torch.ones(batch_size, dtype=torch.bool)
    empty = torch.full((batch_size, 1), -1, dtype=torch.long)
    return GlyphBatch(
        sdf=torch.randn(batch_size, 1, 128, 128), codepoint=torch.arange(batch_size),
        radical_idx=torch.zeros(batch_size, dtype=torch.long), radical_mask=torch.zeros_like(mask),
        total_strokes=torch.zeros(batch_size), strokes_mask=torch.zeros_like(mask),
        mandarin_targets=torch.tensor([[0, 1], [2, -1]])[:batch_size], mandarin_mask=mask,
        mandarin_primary=torch.zeros(batch_size, dtype=torch.long),
        cantonese_targets=torch.tensor([[0, -1], [1, -1]])[:batch_size], cantonese_mask=mask,
        mc_targets=empty.clone(), mc_mask=torch.zeros_like(mask),
        semantic_idx=torch.zeros(batch_size, dtype=torch.long), semantic_mask=torch.zeros_like(mask),
        loc_targets=None, loc_mask=torch.zeros(batch_size, 2, dtype=torch.bool),
        layout_sdf=None, layout_mask=None,
    )


def test_cli_and_config_record_hierarchical_weights_only_for_hierarchical():
    parser = train_reader._parser()
    args = parser.parse_args(["--reading-loss", "hierarchical", "--languages", "mandarin", "cantonese"])
    config = train_reader._config(args)
    assert args.reading_loss == "hierarchical"
    assert config["hierarchical_weights"] == HIERARCHICAL_WEIGHTS

    old_mode = train_reader._config(parser.parse_args([]))
    assert "hierarchical_weights" not in old_mode
    assert old_mode["reading_loss"] == "set"


def test_pooled_reader_hierarchical_objective_forward_backward():
    inventories = {
        "mandarin": _inventory("mandarin", ("ma1", "ma2", "ba1", "ba2")),
        "cantonese": _inventory("cantonese", ("maa1", "maa2", "baa1", "baa2")),
    }
    model = PooledPhonologyReader(inventories)
    batch = _batch()
    output = model(batch.sdf)
    losses = reader_loss(model, output, batch, reading_loss="hierarchical")
    assert set(losses) == {"mandarin", "cantonese", "total"}
    torch.testing.assert_close(losses["mandarin"], model.heads["mandarin"].loss(
        output.logits["mandarin"], batch.mandarin_targets, batch.mandarin_mask, mode="hierarchical",
    ))
    torch.testing.assert_close(losses["cantonese"], model.heads["cantonese"].loss(
        output.logits["cantonese"], batch.cantonese_targets, batch.cantonese_mask, mode="set",
    ))
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert model.heads["mandarin"].embedder.E_syll.weight.grad is not None
    assert torch.isfinite(model.heads["mandarin"].embedder.E_syll.weight.grad).all()


def test_primary_set_anchors_only_known_mandarin_primaries():
    model = PooledPhonologyReader({
        variety: _inventory(variety, ("a", "b", "c", "d"))
        for variety in ("mandarin", "cantonese", "middle_chinese")
    })
    batch = _batch()
    batch.mandarin_primary[:] = torch.tensor([1, -1])
    batch.mandarin_targets[1, 1] = 3
    batch.cantonese_targets[0, 1] = 1
    output = model(batch.sdf)
    losses = reader_loss(model, output, batch, reading_loss="primary-set")
    logp = output.logits["mandarin"].log_softmax(1)
    first = -0.5 * (logp[0, 1] + logp[0, :2].logsumexp(0))
    second = -logp[1, 2:].logsumexp(0)
    expected = (first + second) / 2 + 0.01 * model.heads["mandarin"].embedder.residual_penalty
    torch.testing.assert_close(losses["mandarin"], expected)
    plain = reader_loss(model, output, batch, reading_loss="set")
    for variety in ("cantonese", "middle_chinese"):
        torch.testing.assert_close(losses[variety], plain[variety])
    losses["total"].backward()
    assert torch.isfinite(model.backbone.projection.weight.grad).all()


def test_primary_set_masks_unlabelled_rows_and_uses_full_precision():
    head = PooledPhonologyReader({"mandarin": _inventory("mandarin", ("a", "b", "c"))}).heads["mandarin"]
    scores = torch.tensor([[0., 1., 2.], [3., -2., 0.]], dtype=torch.bfloat16, requires_grad=True)
    masked = torch.zeros(2, dtype=torch.bool)
    loss = head.loss(scores, torch.full((2, 0), -1), masked, mode="primary-set",
                     primary_targets=torch.tensor([-1, -1]), residual_weight_decay=0)
    assert loss.dtype == torch.float32 and loss.item() == 0
    loss.backward()
    assert not scores.grad.count_nonzero()
