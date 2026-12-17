from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from sdmd.model.flow_sampler import invert_flow, sample_flow, save_samples, slerp


class ConstantField(nn.Module):
    def __init__(self, velocity: float = 0.25):
        super().__init__()
        self.velocity = velocity

    def forward(self, x, t, **conditions):
        return torch.full_like(x, self.velocity)


class ConditionField(nn.Module):
    def forward(self, x, t, scale=None):
        return torch.full_like(x, 2.0 if scale is not None else 1.0)


class DropoutField(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(p=0.9)

    def forward(self, x, t):
        return self.dropout(torch.ones_like(x))


def test_euler_and_heun_integrate_constant_velocity_and_invert():
    model = ConstantField()
    noise = torch.zeros(2, 1, 128, 128)
    generated = sample_flow(model, noise, steps=4, method="heun")
    assert torch.allclose(generated, torch.full_like(noise, 0.25))
    restored = invert_flow(model, generated, steps=4, method="heun")
    assert torch.allclose(restored, noise)
    assert torch.allclose(sample_flow(model, noise, steps=2, method="euler"), generated)


def test_cfg_uses_empty_kwargs_for_unconditional_branch():
    x = torch.zeros(1, 1, 128, 128)
    condition = {"scale": torch.ones(1)}
    result = sample_flow(ConditionField(), x, conditions=condition, steps=1,
                         method="euler", cfg_scale=2.5)
    assert torch.allclose(result, torch.full_like(x, 3.5))


def test_sampling_disables_dropout_temporarily_and_restores_training_mode():
    model = DropoutField().train()
    noise = torch.zeros(1, 1, 128, 128)
    result = sample_flow(model, noise, steps=1, method="euler")
    assert torch.allclose(result, torch.ones_like(noise))
    assert model.training


def test_sampler_rejects_invalid_shapes_steps_and_nonfinite_values():
    model = ConstantField()
    with pytest.raises(ValueError, match="shape"):
        sample_flow(model, torch.zeros(1, 128, 128))
    with pytest.raises(ValueError, match="positive"):
        sample_flow(model, torch.zeros(1, 1, 128, 128), steps=0)
    bad = torch.zeros(1, 1, 128, 128)
    bad[..., 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sample_flow(model, bad)


def test_slerp_preserves_endpoints_and_handles_degenerate_vectors():
    a = torch.zeros(2, 4)
    b = torch.tensor([[1., 0, 0, 0], [-1., 0, 0, 0]])
    assert torch.equal(slerp(a, b, 0), a)
    assert torch.equal(slerp(a, b, 1), b)
    middle = slerp(a, b, torch.tensor([0.5, 0.5]))
    assert torch.isfinite(middle).all()
    assert torch.allclose(middle[0], torch.tensor([.5, 0, 0, 0]))
    near = slerp(torch.ones(2, 4), torch.ones(2, 4) * 1.000001, .4)
    assert torch.isfinite(near).all()
    assert torch.allclose(near, torch.ones_like(near) * 1.0000004, atol=1e-6)
    opposite = slerp(torch.tensor([[1., 0.]]), torch.tensor([[-1., 0.]]), .5)
    assert torch.allclose(opposite, torch.zeros_like(opposite))


def test_save_samples_writes_sheet_svgs_and_raw_sdf_even_for_blank_and_bad(tmp_path):
    fields = torch.full((3, 1, 128, 128), -1.0)
    fields[1, 0, 32:96, 32:96] = 1.0
    fields[2, 0, 0, 0] = float("nan")
    summary = save_samples(fields, tmp_path)
    assert (tmp_path / "samples.png").exists()
    assert (tmp_path / "samples_sdf.pt").exists()
    assert all((tmp_path / f"sample_{i:04d}.svg").exists() for i in range(3))
    assert summary["samples"][0]["blank"] is True
    assert summary["samples"][1]["valid"] is True
    assert summary["samples"][2]["valid"] is False
    assert json.loads(json.dumps(summary))["count"] == 3
