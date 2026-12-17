"""Fast offline checks for the rectified-flow model and objective."""

import pytest
import torch

from sdmd.model.flow_unet import SDFRectifiedFlowUNet, flow_loss
from sdmd.types import SyllableInventorySpec


def tiny_inventories():
    return {
        "mandarin": SyllableInventorySpec(
            "mandarin", ("ma1", "ba1", "da1"), ("initial_idx", "tone_idx"),
            (3, 2), torch.tensor([[0, 0], [1, 0], [2, 1]], dtype=torch.long),
        ),
        "middle_chinese": SyllableInventorySpec(
            "middle_chinese", ("A", "B"), ("initial_idx", "tone_idx"),
            (2, 2), torch.tensor([[0, 0], [1, 1]], dtype=torch.long),
        ),
    }


def test_flow_loss_plain_mse_and_normalised_boundary_ablation():
    pred = torch.tensor([[[[0.0, 2.0]]], [[[1.0, 1.0]]]])
    target = torch.zeros_like(pred)
    x1 = torch.tensor([[[[0.0, 1.0]]], [[[1.0, 1.0]]]])
    assert torch.equal(flow_loss(pred, target, x1), torch.tensor(1.5))
    weighted = flow_loss(pred, target, x1, loss="boundary_weighted")
    # Per-row normalisation makes the second row's uniform weight remain one.
    assert torch.allclose(weighted, torch.tensor(1.0))


def test_model_size_forward_and_initial_condition_independence():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = SDFRectifiedFlowUNet(tiny_inventories()).eval()
        params = sum(p.numel() for p in model.parameters())
        assert 10_000_000 <= params <= 14_000_000
        x = torch.randn(1, 1, 128, 128)
        t = torch.tensor([0.4])
        with torch.no_grad():
            plain = model(x, t)
            changed = model(x, t, layout_sdf=torch.randn_like(x), layout_mask=torch.ones_like(x),
                             mandarin_primary=torch.tensor([0]), mc_targets=torch.tensor([[0]]),
                             radical_idx=torch.tensor([7]))
        assert plain.shape == (1, 1, 128, 128)
        assert torch.equal(plain, changed)
    finally:
        torch.set_num_threads(old_threads)


def test_heldout_training_nulls_both_languages_and_eval_keeps_features_only():
    model = SDFRectifiedFlowUNet(tiny_inventories(), heldout_syllables=(1,))
    mandarin = model.mandarin_embedder
    assert mandarin is not None
    with torch.no_grad():
        mandarin.E_syll.weight.copy_(torch.arange(256, dtype=torch.float32)[None].expand_as(mandarin.E_syll.weight))
    ids = torch.tensor([1])
    mc = torch.tensor([[0, 1]])
    features = mandarin.feature_table[ids]

    model.train()
    train_phon, train_present = model._phonology(ids, mc, features, 1, torch.device("cpu"))
    assert not train_present.item()
    assert torch.equal(train_phon, model.null_phonology[None])

    model.eval()
    eval_phon, eval_present = model._phonology(ids, None, features, 1, torch.device("cpu"))
    expected = mandarin.embed_from_features(features)
    assert eval_present.item()
    assert torch.allclose(eval_phon, expected)
    # The feature-only held-out reading has no learned identity residual.
    assert not torch.allclose(eval_phon, mandarin.embed_from_features(
        features, syllable_indices=ids, known_mask=torch.ones_like(ids, dtype=torch.bool)))

    # No Mandarin label means an MC-only row remains at the null condition.
    no_mandarin, present = model._phonology(None, mc, None, 1, torch.device("cpu"))
    assert not present.item()
    assert torch.equal(no_mandarin, model.null_phonology[None])


def test_ten_step_single_batch_optimisation_lowers_loss():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(3)
        model = SDFRectifiedFlowUNet().train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        x0 = torch.randn(1, 1, 128, 128)
        x1 = -torch.ones_like(x0)
        x1[:, :, 30:40, 16:112] = 0.5
        x1[:, :, 20:100, 60:68] = 0.5
        t = torch.full((1,), 0.5)
        x = 0.5 * (x0 + x1)
        target = x1 - x0
        losses = []
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            loss = flow_loss(model(x, t), target, x1)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < losses[0]
    finally:
        torch.set_num_threads(old_threads)


def test_gradients_reach_both_conditioners_but_never_a_heldout_residual():
    torch.manual_seed(37)
    model = SDFRectifiedFlowUNet(tiny_inventories(), heldout_syllables=(1,), grad_checkpoint=True)
    # After a first update the projection and gates can carry conditioning gradients.
    with torch.no_grad():
        model.attention[0].cross_out.weight.normal_(std=0.02)
    model.train()
    ids = torch.tensor([0, 1, -1])
    mc = torch.tensor([[0, -1], [1, -1], [1, -1]])
    phon, present = model._phonology(ids, mc, None, 3, torch.device("cpu"))
    assert present.tolist() == [True, False, False]
    assert torch.equal(phon[1:], model.null_phonology.expand(2, -1))
    # Disable stochastic dropping only for this gradient check.
    model.mandarin_embedder.residual_drop_prob = model.mc_embedder.residual_drop_prob = 0
    model.mandarin_embedder.eval()
    model.mc_embedder.eval()
    phon, _ = model._phonology(ids, mc, None, 3, torch.device("cpu"))
    phon[:, 0].sum().backward()
    for embedder in (model.mandarin_embedder, model.mc_embedder):
        gradient = embedder.E_syll.weight.grad
        assert gradient[0].abs().sum() > 0
        assert gradient[1].count_nonzero() == 0
    model.zero_grad(set_to_none=True)
    x = torch.randn(1, 1, 128, 128)
    model(x, torch.rand(1), layout_sdf=x, layout_mask=torch.ones_like(x)).square().mean().backward()
    assert model.stem.weight.grad[:, 4:].abs().sum() > 0
    assert model.time_context.weight.grad.abs().sum() > 0


def test_v21_unconditional_size_invariance_gradients_and_checkpointing():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(11)
        model = SDFRectifiedFlowUNet(
            tiny_inventories(), arch="v2_1", mode="unconditional", use_script_condition=True,
        ).eval()
        params = sum(p.numel() for p in model.parameters())
        assert 18_000_000 <= params <= 21_500_000
        assert model.mandarin_embedder is None
        assert model.mc_embedder is None
        assert model.decoder_attention is not None

        x = torch.randn(2, 1, 128, 128)
        t = torch.tensor([0.3, 0.8])
        with torch.no_grad():
            plain = model(x, t)
            trad = model(x, t, script_tag=torch.tensor([0, 0]))
            simp = model(x, t, script_tag=torch.tensor([1, 1]))
            lay = model(x, t, layout_sdf=torch.randn_like(x), layout_mask=torch.ones_like(x), script_tag=torch.tensor([0, 1]))
        assert plain.shape == (2, 1, 128, 128)
        assert torch.equal(plain, trad)
        assert torch.equal(plain, simp)
        assert torch.equal(plain, lay)

        # Verify gradients reach script_embedding[0, 1] (and not [2]) after non-zero modulation.
        model.train()
        model.script_drop_prob = 0.0
        with torch.no_grad():
            model.encoder[0].first.modulation.weight.normal_(std=0.02)
        out_no_ckpt = model(x, t, script_tag=torch.tensor([0, 1]))
        out_no_ckpt.square().mean().backward()
        grad_script = model.script_embedding.weight.grad
        assert grad_script[0].abs().sum() > 0
        assert grad_script[1].abs().sum() > 0
        assert grad_script[2].count_nonzero() == 0

        # Grad checkpointing parity on forward output.
        model.zero_grad(set_to_none=True)
        model.grad_checkpoint = True
        out_ckpt = model(x, t, script_tag=torch.tensor([0, 1]))
        assert torch.allclose(out_no_ckpt.detach(), out_ckpt.detach(), atol=1e-5)
        out_ckpt.square().mean().backward()
        assert model.decoder_attention[0].ffn_out.weight.grad.abs().sum() > 0
    finally:
        torch.set_num_threads(old_threads)


def test_v21_ten_step_single_batch_optimisation_lowers_loss():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(5)
        model = SDFRectifiedFlowUNet(arch="v2_1", mode="unconditional", use_script_condition=True).train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        x0 = torch.randn(1, 1, 128, 128)
        x1 = -torch.ones_like(x0)
        x1[:, :, 30:40, 16:112] = 0.5
        x1[:, :, 20:100, 60:68] = 0.5
        t = torch.full((1,), 0.5)
        x = 0.5 * (x0 + x1)
        target = x1 - x0
        tag = torch.tensor([0])
        losses = []
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            loss = flow_loss(model(x, t, script_tag=tag), target, x1)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < losses[0]
    finally:
        torch.set_num_threads(old_threads)


def test_v22_attention_stroke_conditioning_and_initial_invariance():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = SDFRectifiedFlowUNet(
            arch="v2_2", mode="unconditional", use_script_condition=True,
            use_stroke_condition=True,
        ).eval()
        params = sum(p.numel() for p in model.parameters())
        # Two extra width-160 attention blocks and a 33 x 256 embedding.
        assert params == 19_928_452
        assert [a.head_dim for a in model.attention] == [32, 64, 64]
        assert [a.head_dim for a in model.decoder_attention] == [64, 64, 32]
        assert len(model.attention) == len(model.decoder_attention) == 3

        x = torch.randn(1, 1, 128, 128)
        t = torch.tensor([0.4])
        with torch.no_grad():
            baseline = model(x, t)
            changed = model(
                x, t, script_tag=torch.tensor([0]), stroke_bucket=torch.tensor([17]),
            )
        assert baseline.shape == (1, 1, 128, 128)
        assert torch.equal(baseline, changed)
        for invalid in (-1, 33):
            with pytest.raises(ValueError, match="stroke_bucket"):
                model(x, t, stroke_bucket=torch.tensor([invalid]))

        conditional = SDFRectifiedFlowUNet(
            tiny_inventories(), arch="v2_2", mode="conditional",
            use_script_condition=True, use_stroke_condition=True,
        ).eval()
        with torch.no_grad():
            conditional_out = conditional(
                x, t, mandarin_primary=torch.tensor([0]), radical_idx=torch.tensor([7]),
                script_tag=torch.tensor([0]), stroke_bucket=torch.tensor([8]),
            )
        assert conditional_out.shape == (1, 1, 128, 128)
    finally:
        torch.set_num_threads(old_threads)


def test_v22_checkpointing_parity_and_condition_gradients():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(22)
        model = SDFRectifiedFlowUNet(
            arch="v2_2", mode="unconditional", use_script_condition=True,
            use_stroke_condition=True,
        ).train()
        # Non-zero AdaLN gates allow condition gradients to reach embeddings.
        with torch.no_grad():
            model.encoder[0].first.modulation.weight.normal_(std=0.01)
            model.encoder[0].second.modulation.weight.normal_(std=0.01)
        x = torch.randn(1, 1, 128, 128)
        t = torch.tensor([0.35])
        kwargs = {"script_tag": torch.tensor([0]), "stroke_bucket": torch.tensor([8])}
        torch.manual_seed(900)
        reference = model(x, t, **kwargs)
        model.zero_grad(set_to_none=True)
        model.grad_checkpoint = True
        torch.manual_seed(900)
        actual = model(x, t, **kwargs)
        assert torch.allclose(reference.detach(), actual.detach(), atol=1e-5)
        actual.square().mean().backward()
        assert model.script_embedding.weight.grad[0].abs().sum() > 0
        assert model.stroke_embedding.weight.grad[8].abs().sum() > 0
        assert model.decoder_attention[2].ffn_out.weight.grad.abs().sum() > 0
    finally:
        torch.set_num_threads(old_threads)


def test_v22_positions_affect_routing_only():
    from sdmd.model.flow_unet import _SpatialAttentionV22
    from sdmd.model.positional import sinusoidal_2d

    block = _SpatialAttentionV22(160)
    x = torch.randn(2, 160, 3, 5)
    observed = {}

    def capture(name):
        def hook(_module, inputs):
            observed[name] = inputs[0]
        return hook

    block.qk.register_forward_pre_hook(capture("qk"))
    block.v.register_forward_pre_hook(capture("v"))
    assert torch.equal(block(x), x)
    tokens = block.norm(x).flatten(2).transpose(1, 2)
    assert torch.equal(observed["qk"], tokens + sinusoidal_2d(3, 5, 160))
    assert torch.equal(observed["v"], tokens)


def test_v22_shared_and_independent_condition_dropout(monkeypatch):
    from sdmd.phonology.script import SCRIPT_NULL
    from sdmd.phonology.strokes import STROKE_NULL

    model = SDFRectifiedFlowUNet(
        arch="v2_2", mode="unconditional", use_script_condition=True, use_stroke_condition=True,
    )
    # Force joint, script-only and stroke-only dropout, then retain both.
    draws = iter([[.09, .1, .9, .9], [.9, .09, .9, .1], [.9, .9, .14, .15]])
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: torch.tensor(next(draws)))
    seen = []
    for embedding in (model.script_embedding, model.stroke_embedding):
        embedding.register_forward_pre_hook(lambda _, args: seen.append(args[0].tolist()))
    x, t = torch.zeros(4, 1, 128, 128), torch.zeros(4)
    with torch.no_grad():
        model.train()(x, t, script_tag=torch.zeros(4, dtype=torch.long),
                      stroke_bucket=torch.tensor([1, 2, 3, 4]))
        model.eval()(x, t)
    assert seen == [
        [SCRIPT_NULL, SCRIPT_NULL, 0, 0], [STROKE_NULL, 2, STROKE_NULL, 4],
        [SCRIPT_NULL] * 4, [STROKE_NULL] * 4,
    ]
