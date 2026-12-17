"""Fast offline checks for invariant slot attention and the DINOSAUR and probe decoders."""

import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F

from sdmd.model.slot_attention import (
    DINOSAURFeatureDecoder,
    InvariantSlotAttention,
    SlotConvProbeDecoder,
    dinosaur_loss,
    fourier_2d,
    patch_coords,
    probe_loss,
)

IN_DIM = 12
SLOT_DIM = 16
CONTENT_DIM = 4


def tiny_encoder(**overrides):
    config = dict(
        in_dim=IN_DIM,
        num_fg_slots=3,
        slot_dim=SLOT_DIM,
        content_dim=CONTENT_DIM,
        num_iters=3,
        sigma_min=0.08,
        vib_noise=0.05,
        mlp_hidden=24,
    )
    config.update(overrides)
    torch.manual_seed(0)
    return InvariantSlotAttention(**config).eval()


def tokens(batch=2, side=4, channels=IN_DIM, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, side, side, channels, generator=generator)


def test_patch_coords_are_row_major_patch_centres():
    coords = patch_coords(2, 3)
    assert coords.shape == (6, 2)
    assert torch.allclose(coords[0], torch.tensor([-2.0 / 3.0, -0.5]))
    assert torch.allclose(coords[2], torch.tensor([2.0 / 3.0, -0.5]))
    assert torch.allclose(coords[3], torch.tensor([-2.0 / 3.0, 0.5]))
    assert float(coords.abs().max()) < 1.0


def test_fourier_features_layout_and_values():
    zero = fourier_2d(torch.zeros(5, 2), num_bands=3)
    assert zero.shape == (5, 12)
    expected_row = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0] * 2)
    assert torch.allclose(zero, expected_row.expand(5, 12))

    single = fourier_2d(torch.tensor([[0.25, 0.0]]), num_bands=1)
    angle = math.pi * 0.25
    expected = torch.tensor([[math.sin(angle), math.cos(angle), 0.0, 1.0]])
    assert torch.allclose(single, expected, atol=1e-6)
    with pytest.raises(ValueError):
        fourier_2d(torch.zeros(3, 3))


def test_encoding_shapes_and_ranges():
    model = tiny_encoder()
    enc = model(tokens())
    assert enc.gate.shape == (2, 3)
    assert enc.gate_logit.shape == (2, 3)
    assert enc.mu.shape == (2, 3, 2)
    assert enc.log_sigma.shape == (2, 3, 2)
    assert enc.content.shape == (2, 3, CONTENT_DIM)
    assert enc.slots.shape == (2, 4, SLOT_DIM)
    assert enc.attn.shape == (2, 4, 16)

    assert torch.allclose(enc.attn.sum(dim=1), torch.ones(2, 16), atol=1e-5)
    assert bool((enc.gate > 0).all() and (enc.gate < 1).all())
    assert bool((enc.mu.abs() <= 1.0 + 1e-6).all())
    assert bool((enc.log_sigma.exp() >= model.sigma_min - 1e-6).all())
    assert bool((enc.log_sigma.exp() <= 1.0 + 1e-6).all())
    assert float(enc.content.detach().abs().max()) <= 1.0


def test_packed_layout_matches_the_specification():
    enc = tiny_encoder()(tokens())
    packed = enc.packed()
    assert packed.shape == (2, 3, 5 + CONTENT_DIM)
    assert torch.equal(packed[..., 0], enc.gate)
    assert torch.equal(packed[..., 1:3], enc.mu)
    assert torch.equal(packed[..., 3:5], enc.log_sigma)
    assert torch.equal(packed[..., 5:], enc.content)


def test_grid_and_flat_token_layouts_agree_and_bad_inputs_are_rejected():
    model = tiny_encoder()
    grid = tokens()
    flat = grid.reshape(2, 16, IN_DIM)
    enc_grid = model(grid, generator=torch.Generator().manual_seed(4))
    enc_flat = model(flat, generator=torch.Generator().manual_seed(4))
    assert torch.allclose(enc_grid.mu, enc_flat.mu)
    assert torch.allclose(enc_grid.content, enc_flat.content)
    with pytest.raises(ValueError):
        model(torch.randn(2, 6, IN_DIM))  # non-square patch count
    with pytest.raises(ValueError):
        model(torch.randn(2, 4, 4, IN_DIM + 1))
    with pytest.raises(ValueError):
        model(torch.randn(4, IN_DIM))


def test_eval_output_is_deterministic_with_the_same_generator():
    model = tiny_encoder()
    first = model(tokens(), generator=torch.Generator().manual_seed(3))
    second = model(tokens(), generator=torch.Generator().manual_seed(3))
    other = model(tokens(), generator=torch.Generator().manual_seed(9))
    assert torch.equal(first.content, second.content)
    assert torch.equal(first.mu, second.mu)
    assert not torch.allclose(first.mu, other.mu)


def test_training_mode_adds_content_noise_only_in_training():
    model = tiny_encoder()
    features = tokens()
    model.eval()
    eval_a = model(features, generator=torch.Generator().manual_seed(2)).content
    eval_b = model(features, generator=torch.Generator().manual_seed(2)).content
    assert torch.equal(eval_a, eval_b)
    model.train()
    noisy_a = model(features, generator=torch.Generator().manual_seed(2)).content
    noisy_b = model(features, generator=torch.Generator().manual_seed(2)).content
    assert not torch.allclose(noisy_a, noisy_b)


def test_gradients_reach_encoder_parameters_and_final_mu():
    model = tiny_encoder()
    enc = model(tokens())
    loss = enc.mu.sum() + enc.content.sum() + enc.gate.sum()
    loss.backward()
    assert model.token_mlp[0].weight.grad is not None
    assert float(model.token_mlp[0].weight.grad.abs().sum()) > 0.0
    assert float(model.w_k.weight.grad.abs().sum()) > 0.0
    assert float(model.w_q.weight.grad.abs().sum()) > 0.0


def test_background_logits_are_invariant_to_patch_coordinates():
    model = tiny_encoder()
    torch.manual_seed(7)
    base_key = torch.randn(1, 16, SLOT_DIM).expand(2, 16, SLOT_DIM).contiguous()
    query = torch.randn(2, 4, SLOT_DIM)
    coords = patch_coords(4, 4)
    mu = torch.rand(2, 3, 2) * 1.2 - 0.6
    sigma = torch.full((2, 3, 2), 0.3)
    perm = torch.randperm(16)

    rel = model._relative(coords, mu, sigma)
    rel_permuted = model._relative(coords[perm], mu, sigma)
    logits = model._logits(query, base_key, rel)
    logits_permuted = model._logits(query, base_key, rel_permuted)
    # Identical features make the background logits invariant to coordinates.
    assert torch.equal(logits[:, 0], logits_permuted[:, 0])
    assert not torch.allclose(logits[:, 1:], logits_permuted[:, 1:])


def test_factorised_attention_matches_explicit_positional_projections():
    model = tiny_encoder()
    torch.manual_seed(11)
    base_key = torch.randn(2, 16, SLOT_DIM)
    base_value = torch.randn(2, 16, SLOT_DIM)
    query = torch.randn(2, 4, SLOT_DIM)
    coords = patch_coords(4, 4)
    rel = model._relative(coords, torch.rand(2, 3, 2) - 0.5, torch.full((2, 3, 2), 0.4))
    weights = torch.rand(2, 4, 16)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    pos_key = F.pad(model.w_k_pos(rel), (0, 0, 0, 0, 1, 0))
    pos_value = F.pad(model.w_v_pos(rel), (0, 0, 0, 0, 1, 0))
    keys = base_key[:, None] + pos_key
    values = base_value[:, None] + pos_value
    naive_logits = torch.einsum("bls,blns->bln", query, keys) * model.scale
    naive_readout = torch.einsum("bln,blns->bls", weights, values)

    assert torch.allclose(model._logits(query, base_key, rel), naive_logits, atol=1e-5)
    assert torch.allclose(model._readout(weights, base_value, rel), naive_readout, atol=1e-5)


def test_rejects_bad_configuration():
    with pytest.raises(ValueError):
        InvariantSlotAttention(in_dim=IN_DIM, num_iters=0)
    with pytest.raises(ValueError):
        InvariantSlotAttention(in_dim=IN_DIM, num_fg_slots=0)


def test_feature_decoder_shapes_and_masks_sum_to_one():
    model = tiny_encoder()
    enc = model(tokens())
    decoder = DINOSAURFeatureDecoder(
        feat_dim=12, content_dim=CONTENT_DIM, slot_dim=SLOT_DIM, hidden=20, num_bands=2
    )
    recon, masks = decoder(enc, (4, 4))
    assert recon.shape == (2, 16, 12)
    assert masks.shape == (2, 4, 16)
    assert torch.allclose(masks.sum(dim=1), torch.ones(2, 16), atol=1e-5)


def test_gate_suppresses_a_slot_mask_exactly():
    model = tiny_encoder()
    enc = model(tokens())
    decoder = DINOSAURFeatureDecoder(
        feat_dim=12, content_dim=CONTENT_DIM, slot_dim=SLOT_DIM, hidden=20, num_bands=2
    )
    # Zero the output layers so raw softmax probabilities are uniform 1/(K+1).
    for mlp in (decoder.fg_mlp, decoder.bg_mlp):
        torch.nn.init.zeros_(mlp[-1].weight)
        torch.nn.init.zeros_(mlp[-1].bias)
    gate = torch.tensor([[0.9, 1e-5, 0.5]]).expand(2, 3).contiguous()
    enc = dataclasses.replace(enc, gate=gate)
    recon, masks = decoder(enc, (4, 4))
    fg_expected = gate / 4.0
    bg_expected = 1.0 - fg_expected.sum(dim=1, keepdim=True)
    expected = torch.cat([bg_expected, fg_expected], dim=1)[:, :, None].expand(2, 4, 16)
    assert torch.allclose(masks, expected, atol=1e-6)
    assert float(masks[:, 2].detach().max()) < 1e-5
    assert torch.allclose(recon, torch.zeros_like(recon))


def test_gate_cannot_be_offset_by_alpha_bias():
    model = tiny_encoder()
    enc = model(tokens())
    decoder = DINOSAURFeatureDecoder(
        feat_dim=12, content_dim=CONTENT_DIM, slot_dim=SLOT_DIM, hidden=20, num_bands=2
    )
    with torch.no_grad():
        decoder.fg_mlp[-1].bias[-1].fill_(50.0)
        decoder.bg_mlp[-1].bias[-1].fill_(-50.0)
    gate = torch.tensor([[0.05, 0.25, 0.90]]).expand(2, 3).contiguous()
    enc = dataclasses.replace(enc, gate=gate)
    _, masks = decoder(enc, (4, 4))
    assert torch.allclose(masks.sum(dim=1), torch.ones(2, 16), atol=1e-6)
    # No alpha logit shift can push any foreground slot mask above its own gate.
    assert bool((masks[:, 1:] <= gate[:, :, None] + 1e-6).all())


def test_dinosaur_loss_terms_and_keys():
    torch.manual_seed(5)
    target = torch.randn(2, 16, 12)
    recon = torch.randn(2, 16, 12)
    masks = torch.rand(2, 4, 16)
    masks = masks / masks.sum(dim=1, keepdim=True)
    gate = torch.rand(2, 3)
    out = dinosaur_loss(target, recon, masks, gate)
    assert set(out) == {"total", "mse", "gate", "entropy"}

    normed = F.layer_norm(target, (12,))
    assert torch.allclose(out["mse"], F.mse_loss(recon, normed), atol=1e-6)
    assert torch.allclose(out["gate"], gate.mean())
    entropy = -(masks * masks.clamp_min(1e-8).log()).sum(dim=1).mean()
    assert torch.allclose(out["entropy"], entropy, atol=1e-6)
    total = out["mse"] + 1.5e-3 * out["gate"] + 1e-3 * out["entropy"]
    assert torch.allclose(out["total"], total, atol=1e-6)


def test_dinosaur_loss_limits():
    target = torch.randn(1, 5, 8)
    normed = F.layer_norm(target, (8,))
    uniform = torch.full((1, 4, 5), 0.25)
    out = dinosaur_loss(target, normed, uniform, torch.zeros(1, 3))
    assert float(out["mse"]) < 1e-10
    assert torch.allclose(out["entropy"], torch.tensor(math.log(4.0)), atol=1e-6)
    one_hot = torch.zeros(1, 4, 5)
    one_hot[:, 0] = 1.0
    assert float(dinosaur_loss(target, normed, one_hot, torch.zeros(1, 3))["entropy"]) < 1e-6


def test_probe_decoder_size_shape_range_and_gradients():
    probe = SlotConvProbeDecoder()
    params = sum(p.numel() for p in probe.parameters())
    assert 1_000_000 <= params <= 2_000_000

    model = tiny_encoder(content_dim=48)
    packed = model(tokens()).packed()
    assert packed.shape == (2, 3, 53)
    pred = probe(packed)
    assert pred.shape == (2, 1, 128, 128)
    assert float(pred.detach().abs().max()) <= 1.0
    loss = probe_loss(pred, torch.zeros_like(pred))
    loss.backward()
    assert probe.upsample[-1].weight.grad is not None


def test_probe_rejects_wrong_packed_width_and_gate_changes_output():
    probe = SlotConvProbeDecoder(content_dim=CONTENT_DIM).eval()
    with pytest.raises(ValueError):
        probe(torch.randn(2, 3, 8))
    packed = torch.randn(1, 3, 5 + CONTENT_DIM)
    packed[..., 0] = 0.9
    closed = packed.clone()
    closed[:, 1, 0] = 1e-5
    assert not torch.allclose(probe(packed), probe(closed))


def test_probe_loss_is_l1():
    pred = torch.zeros(1, 1, 4, 4)
    target = torch.ones(1, 1, 4, 4)
    assert float(probe_loss(pred, target)) == pytest.approx(1.0)
