"""Offline CPU tests for the part-library model: geometry, selection, presence, losses and restarts."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from sdmd.model.part_library import (
    PartLibraryAutoencoder,
    PrototypeLibrary,
    boxes_from_raw,
    crop_glyph,
    glyph_reconstruction_error,
    leave_one_out_values,
    part_library_loss,
    render_parts,
    restart_prototypes,
    select_prototypes,
)


def _pixel_centres(size: int) -> torch.Tensor:
    return (2.0 * torch.arange(size, dtype=torch.float32) + 1.0) / size - 1.0


def _linear_glyph() -> torch.Tensor:
    """A linear field 0.3 x - 0.2 y + 0.1 sampled at the 128 px pixel centres."""
    xs = _pixel_centres(128)
    grid_x, grid_y = torch.meshgrid(xs, xs, indexing="xy")
    return (0.3 * grid_x - 0.2 * grid_y + 0.1)[None, None]


def test_identity_box_render_reproduces_upsampled_prototype():
    torch.manual_seed(0)
    prototype = torch.rand(1, 1, 1, 64, 64) * 2 - 1
    box = torch.tensor([[[0.0, 0.0, 1.0, 1.0]]])
    rendered = render_parts(prototype, box)[0, 0, 0]
    reference = F.interpolate(prototype[0], size=128, mode="bilinear", align_corners=False)[0, 0]
    assert rendered.shape == (128, 128)
    assert torch.allclose(rendered[8:-8, 8:-8], reference[8:-8, 8:-8], atol=1e-4)


def test_left_half_box_puts_ink_only_in_left_half_and_is_exactly_minus_one_outside():
    full_ink = torch.ones(1, 1, 1, 64, 64)
    box = torch.tensor([[[-0.5, 0.0, 0.5, 1.0]]])
    rendered = render_parts(full_ink, box)[0, 0, 0]
    assert (rendered[:, 66:] == -1).all()
    assert (rendered[:, :60] > -1).all()
    assert rendered[:, :64].max() > 0.9


def test_crop_then_render_round_trips_inside_the_box():
    glyph = _linear_glyph()
    box = torch.tensor([[[0.2, -0.1, 0.5, 0.6]]])
    crop = crop_glyph(glyph, box, 64)
    assert crop.shape == (1, 1, 1, 64, 64)
    recovered = render_parts(crop, box)[0, 0, 0]
    target = glyph[0, 0]
    xs = _pixel_centres(128)
    inside_x = ((xs - 0.2) / 0.5).abs() < 0.9
    inside_y = ((xs + 0.1) / 0.6).abs() < 0.9
    error = (recovered - target)[inside_y][:, inside_x].abs().max()
    assert float(error) < 1e-4


def test_crop_outside_canvas_is_background():
    glyph = torch.ones(1, 1, 128, 128)
    box = torch.tensor([[[0.9, 0.0, 0.5, 0.5]]])
    crop = crop_glyph(glyph, box, 16)
    assert torch.allclose(crop[0, 0, 0, :, 0], torch.ones(16))
    assert (crop[0, 0, 0, :, -1] == -1).all()
    far = torch.tensor([[[1.9, 0.0, 0.2, 0.2]]])
    outside = crop_glyph(glyph, far, 8)
    assert float(outside.max()) == -1.0


def test_selection_matches_brute_force_and_finds_exact_prototype():
    torch.manual_seed(1)
    prototypes = torch.randn(16, 1, 8, 8)
    crops = torch.randn(3, 4, 1, 8, 8)
    crops[1, 2] = prototypes[11]
    choice, distance = select_prototypes(crops, prototypes)
    assert choice.dtype == torch.long and choice.shape == (3, 4)
    assert int(choice[1, 2]) == 11
    assert float(distance[1, 2]) == pytest.approx(0.0, abs=1e-5)
    flat_crops = crops.reshape(3, 4, -1)
    flat_protos = prototypes.reshape(16, -1)
    brute = ((flat_crops[:, :, None, :] - flat_protos[None, None]) ** 2).mean(dim=-1)
    assert torch.equal(brute.argmin(dim=-1), choice)
    assert torch.allclose(brute.min(dim=-1).values, distance, atol=1e-4)


def test_hard_presence_is_binary_and_has_no_gradient_through_the_union():
    torch.manual_seed(2)
    model = PartLibraryAutoencoder(8, 16, 3, seed=2)
    sdf = torch.rand(2, 1, 128, 128) * 2 - 1
    output = model(sdf, presence="hard")
    assert set(torch.unique(output.present).tolist()) <= {0.0, 1.0}
    assert torch.equal(output.z, output.present)
    assert not output.present.requires_grad
    gradient = torch.autograd.grad(output.recon.sum(), model.encoder.presence_head.weight, allow_unused=True)
    assert gradient[0] is None


def _fixed_output(model, monkeypatch, sdf, raw, logits, presence="hard"):
    monkeypatch.setattr(model.encoder, "forward", lambda x: (raw.clone(), logits.clone()))
    return model(sdf, presence=presence)


def test_leave_one_out_values_match_brute_force(monkeypatch):
    torch.manual_seed(11)
    model = PartLibraryAutoencoder(8, 16, 4, seed=11)
    sdf = torch.rand(3, 1, 128, 128) * 2 - 1
    raw = torch.randn(3, 4, 4)
    logits = torch.tensor([[4.0, -4.0, 4.0, 4.0], [4.0, 4.0, -4.0, -4.0], [-4.0, -4.0, -4.0, 4.0]])
    output = _fixed_output(model, monkeypatch, sdf, raw, logits)
    values = leave_one_out_values(output, sdf)
    rendered = output.rendered.detach()
    for b in range(3):
        for k in range(4):
            flipped = output.present[b].clone()
            flipped[k] = 1.0 - flipped[k]

            def union(mask):
                gated = mask[:, None, None] * (rendered[b] + 1.0) - 1.0
                return gated.max(dim=0).values[None, None]

            now = glyph_reconstruction_error(union(output.present[b]), sdf[b:b + 1])
            then = glyph_reconstruction_error(union(flipped), sdf[b:b + 1])
            expected = (then - now) if output.present[b, k] > 0 else (now - then)
            assert torch.allclose(values[b, k], expected[0], atol=1e-5)


def test_presence_target_keeps_a_useful_part_and_drops_a_redundant_one(monkeypatch):
    model = PartLibraryAutoencoder(2, 16, 2, seed=0)
    with torch.no_grad():
        model.library.weight.fill_(5.0)  # both prototypes are solid ink
    # Target: a solid left-half rectangle; both slots draw the same left-half box.
    target = torch.full((1, 1, 128, 128), -1.0)
    target[..., :, :64] = 0.9
    raw = torch.tensor([[[-0.5493, 0.0, 0.0, 9.0], [-0.5493, 0.0, 0.0, 9.0]]])
    with torch.no_grad():
        raw[..., 2] = math.log((0.5 - 0.12) / (1.0 - 0.5))
    output = _fixed_output(model, monkeypatch, target, raw, torch.tensor([[4.0, 4.0]]))
    values = leave_one_out_values(output, target)
    # Each duplicate adds nothing given the other.
    assert torch.allclose(values, torch.zeros_like(values), atol=1e-5)
    single = _fixed_output(model, monkeypatch, target, raw, torch.tensor([[4.0, -4.0]]))
    values = leave_one_out_values(single, target)
    assert float(values[0, 0]) > 0.3  # removing the only part loses the whole rectangle
    assert abs(float(values[0, 1])) < 1e-5  # adding the duplicate gains nothing
    losses = part_library_loss(single, target, presence_threshold=0.003)
    assert math.isclose(float(losses["presence_target"]), 0.5, abs_tol=1e-6)


def test_proposal_loss_trains_absent_slots_only(monkeypatch):
    torch.manual_seed(12)
    model = PartLibraryAutoencoder(8, 16, 3, seed=12)
    sdf = torch.rand(2, 1, 128, 128) * 2 - 1
    raw = torch.randn(2, 3, 4, requires_grad=True)
    logits = torch.tensor([[4.0, 4.0, -4.0], [4.0, 4.0, 4.0]])
    monkeypatch.setattr(model.encoder, "forward", lambda x: (raw, logits.clone()))
    output = model(sdf, presence="hard")
    losses = part_library_loss(output, sdf, codebook_weight=0.0, commit_weight=0.0, presence_loss_weight=0.0,
                               overlap_weight=0.0, proposal_weight=1.0)
    (grad,) = torch.autograd.grad(losses["proposal"], raw)
    assert float(grad[0, 2].abs().sum()) > 0.0
    assert float(grad[0, :2].abs().sum()) == 0.0 and float(grad[1].abs().sum()) == 0.0


def test_absent_slots_do_not_change_the_union(monkeypatch):
    torch.manual_seed(3)
    model = PartLibraryAutoencoder(8, 16, 3, seed=3)
    sdf = torch.rand(2, 1, 128, 128) * 2 - 1
    raw = torch.randn(2, 3, 4)
    logits = torch.tensor([[4.0, 4.0, -6.0], [4.0, -6.0, 4.0]]).expand(2, 3).clone()

    def run(raw_tensor):
        monkeypatch.setattr(model.encoder, "forward", lambda x: (raw_tensor.clone(), logits.clone()))
        return model(sdf, presence="hard")

    first = run(raw)
    # Slot 2 is absent in glyph 0 and slot 1 is absent in glyph 1; move only those boxes.
    altered = raw.clone()
    altered[0, 2] = torch.randn(4) * 3
    altered[1, 1] = torch.randn(4) * 3
    second = run(altered)
    assert torch.equal(first.recon, second.recon)
    assert torch.equal(first.z[0, 2], torch.zeros(()))
    assert torch.equal(first.z[1, 1], torch.zeros(()))
    assert (first.parts[0, 2] == -1).all() and (first.parts[1, 1] == -1).all()


def test_all_absent_union_is_background():
    model = PartLibraryAutoencoder(4, 8, 2, seed=4)
    sdf = torch.rand(1, 1, 128, 128) * 2 - 1
    model.encoder.forward = lambda x: (torch.zeros(1, 2, 4), torch.full((1, 2), -9.0))
    output = model(sdf, presence="hard")
    assert (output.recon == -1).all()


def test_reconstruction_gradients_reach_only_selected_library_rows():
    torch.manual_seed(5)
    model = PartLibraryAutoencoder(12, 16, 3, seed=5)
    sdf = torch.rand(4, 1, 128, 128) * 2 - 1
    output = model(sdf, presence="all")
    losses = part_library_loss(output, sdf)
    losses["reconstruction"].backward()
    gradient = model.library.weight.grad
    touched = set(torch.nonzero(gradient.flatten(1).abs().sum(dim=1) > 0).flatten().tolist())
    selected = set(output.choice.flatten().tolist())
    assert touched and touched <= selected


def test_restart_replaces_rows_and_zeroes_optimiser_rows():
    torch.manual_seed(6)
    library = PrototypeLibrary(6, 8)
    with torch.no_grad():
        library.weight.copy_(torch.randn(6, 1, 8, 8) * 0.5)
    optimizer = torch.optim.AdamW(library.parameters(), lr=1e-2)
    (library.prototypes() ** 2).sum().backward()
    optimizer.step()
    state = optimizer.state[library.weight]
    assert state["exp_avg"].abs().sum() > 0
    before = library.weight.detach().clone()
    other_exp = state["exp_avg"].clone()
    crops = torch.tensor([0.5, -0.99]).reshape(2, 1, 1, 1).expand(2, 1, 8, 8).clone()
    replaced = restart_prototypes(library, optimizer, torch.tensor([1, 4]), crops)
    assert replaced == 2
    assert torch.allclose(library.prototypes()[1].detach(), torch.full((1, 8, 8), 0.5), atol=1e-5)
    assert torch.allclose(library.prototypes()[4].detach(), torch.full((1, 8, 8), -0.97), atol=1e-5)
    untouched = [0, 2, 3, 5]
    assert torch.equal(library.weight.detach()[untouched], before[untouched])
    assert torch.equal(state["exp_avg"][[1, 4]], torch.zeros(2, 1, 8, 8))
    assert torch.equal(state["exp_avg"][untouched], other_exp[untouched])
    assert torch.equal(state["exp_avg_sq"][[1, 4]], torch.zeros(2, 1, 8, 8))


def test_library_initialisation_uses_clamped_crops_and_is_seeded():
    glyphs = torch.rand(5, 1, 128, 128) * 2 - 1
    library = PrototypeLibrary(7, 12)
    library.initialise(glyphs, torch.Generator().manual_seed(9))
    first = library.weight.detach().clone()
    assert torch.isfinite(first).all()
    assert float(torch.tanh(first).abs().max()) <= 0.97 + 1e-6
    again = PrototypeLibrary(7, 12)
    again.initialise(glyphs, torch.Generator().manual_seed(9))
    assert torch.equal(first, again.weight.detach())


def test_box_sizes_and_centres_stay_in_range():
    torch.manual_seed(7)
    raw = torch.randn(500, 4) * 20
    boxes = boxes_from_raw(raw)
    assert float(boxes[:, :2].abs().max()) <= 1.0
    assert float(boxes[:, 2:].min()) >= 0.12 - 1e-6
    assert float(boxes[:, 2:].max()) <= 1.0 + 1e-6
    model = PartLibraryAutoencoder(4, 8, 3, seed=0)
    output = model(torch.rand(2, 1, 128, 128) * 2 - 1, presence="hard")
    assert float(output.boxes.detach()[..., 2:].min()) >= 0.12 - 1e-6
    assert float(output.boxes.detach()[..., 2:].max()) <= 1.0 + 1e-6


def test_presence_all_mode_sets_every_slot_present_and_hard_mode_rejects_bad_names():
    model = PartLibraryAutoencoder(4, 8, 3, seed=1)
    sdf = torch.rand(2, 1, 128, 128) * 2 - 1
    output = model(sdf, presence="all")
    assert torch.equal(output.z, torch.ones(2, 3))
    assert torch.equal(output.present, torch.ones(2, 3))
    with pytest.raises(ValueError, match="presence"):
        model(sdf, presence="sometimes")


def test_loss_terms_are_named_float32_and_sum_to_total():
    torch.manual_seed(8)
    model = PartLibraryAutoencoder(8, 16, 3, seed=8)
    sdf = torch.rand(2, 1, 128, 128) * 2 - 1
    output = model(sdf, presence="hard")
    losses = part_library_loss(output, sdf)
    expected = {"reconstruction", "rec_l1", "rec_pool4", "rec_pool8", "codebook", "commit", "presence",
                "proposal", "overlap", "total", "presence_target"}
    assert set(losses) == expected
    assert all(value.dtype == torch.float32 and value.dim() == 0 for value in losses.values())
    parts = sum(float(losses[k].detach())
                for k in ("reconstruction", "codebook", "commit", "presence", "proposal", "overlap"))
    assert math.isclose(parts, float(losses["total"].detach()), rel_tol=1e-5, abs_tol=1e-6)
    (grad,) = torch.autograd.grad(losses["presence"], model.encoder.presence_head.weight)
    assert float(grad.abs().sum()) > 0.0
