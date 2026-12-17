"""Synthetic offline tests for the flow trainer's CLI and resume contract."""

from __future__ import annotations

import hashlib
import json
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from tools import train_flow


def _install_fakes(monkeypatch, *, fail_after_first_update=False):
    data_module = ModuleType("sdmd.flow_data")

    class Dataset:
        fail = fail_after_first_update

        def __init__(self, data_dir, sdf_cache, *, mode, pairs=None, split_manifest=None):
            self.inventories = {}
            self.heldout_syllables = ()
            self.split_sha256 = "d" * 64
            self.population = {"codepoints": [0x4E00, 0x4E01]}
            self.calls = 0

        def __len__(self):
            return 2

        def batch(self, indices, device):
            self.calls += 1
            if self.fail and self.calls == 2:
                raise RuntimeError("simulated interruption")
            values = torch.tensor(indices, device=device, dtype=torch.float32).view(-1, 1, 1, 1)
            return values.expand(-1, 1, 128, 128).contiguous(), {}

    data_module.FlowDataset = Dataset
    monkeypatch.setitem(sys.modules, "sdmd.flow_data", data_module)

    model_module = ModuleType("sdmd.model.flow_unet")

    class TinyFlow(nn.Module):
        def __init__(self, inventories, *, heldout_syllables, grad_checkpoint):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.25))

        def forward(self, xt, t, **conditions):
            return xt * self.scale

    def loss(prediction, target, x1, *, loss):
        return (prediction - target).square().mean()

    model_module.SDFRectifiedFlowUNet = TinyFlow
    model_module.flow_loss = loss
    monkeypatch.setitem(sys.modules, "sdmd.model.flow_unet", model_module)
    return Dataset


def _args(tmp_path, *extra):
    return train_flow._parser().parse_args([
        "--device", "cpu", "--steps", "2", "--batch-size", "2",
        "--sample-every", "0", "--save-every", "1",
        "--out-dir", str(tmp_path), *extra,
    ])


def test_cli_requires_pairs_only_for_refiner():
    args = train_flow._parser().parse_args(["--mode", "layout_refiner"])
    with pytest.raises(ValueError, match="--pairs is required"):
        train_flow._validate_args(args)
    args = train_flow._parser().parse_args(["--mode", "unconditional"])
    train_flow._validate_args(args)


@pytest.mark.parametrize("flag,value", [("--save-every", "2001"), ("--sample-every", "-1"),
                                         ("--grad-accum", "0"), ("--steps", "0")])
def test_cli_rejects_invalid_training_limits(flag, value):
    args = train_flow._parser().parse_args([flag, value])
    with pytest.raises(ValueError):
        train_flow._validate_args(args)


def test_profile_runs_optimizer_updates_without_checkpoint_or_preview(monkeypatch, tmp_path):
    _install_fakes(monkeypatch)
    args = _args(tmp_path / "profile", "--steps", "10", "--profile-steps", "2")
    result = train_flow.run(args)
    assert result["profile_steps"] == 2
    assert result["global_step"] == 2
    assert result["optimizer_updates"] == 2
    assert result["examples_processed"] == 4
    assert result["parameter_count"] == 1
    assert result["population_size"] == 2
    assert "selection_changed" not in result
    assert (tmp_path / "profile" / "profile.json").is_file()
    assert not (tmp_path / "profile" / "latest.pt").exists()
    assert sorted(p.name for p in (tmp_path / "profile").iterdir()) == ["profile.json"]


def test_interrupted_training_resumes_to_same_weights(monkeypatch, tmp_path):
    Dataset = _install_fakes(monkeypatch, fail_after_first_update=True)
    # Compare an uninterrupted run with one interrupted after its first saved update.
    Dataset.fail = False
    reference = _args(tmp_path / "reference", "--steps", "3")
    train_flow.run(reference)
    reference_state = torch.load(tmp_path / "reference" / "latest.pt", weights_only=False)
    assert (tmp_path / "reference" / "population.json").is_file()
    with pytest.raises(ValueError, match="invalid step"):
        train_flow._validate_resume(reference_state, reference, Dataset("data", "cache", mode="unconditional"))

    Dataset.fail = True
    interrupted = _args(tmp_path / "interrupted")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_flow.run(interrupted)
    checkpoint = tmp_path / "interrupted" / "latest.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["global_step"] == 1
    assert set(("model_state", "online_model_state", "optimizer_state", "rng_state",
                "sampler_epoch", "sampler_cursor", "population", "split_sha256")) <= saved.keys()

    Dataset.fail = False
    resumed = _args(tmp_path / "interrupted", "--steps", "3", "--save-every", "2",
                     "--sample-every", "7", "--resume", str(checkpoint))
    train_flow.run(resumed)
    resumed_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed_state["global_step"] == 3
    assert torch.equal(reference_state["online_model_state"]["scale"],
                       resumed_state["online_model_state"]["scale"])
    assert torch.equal(reference_state["model_state"]["scale"],
                       resumed_state["model_state"]["scale"])


def test_full_batches_cross_epoch_deterministically():
    first = train_flow._next_indices(3, 2, 17, 0, 2)
    second = train_flow._next_indices(3, 2, 17, 0, 2)
    assert first == second
    indices, epoch, cursor = first
    assert len(indices) == 2
    assert epoch == 1 and cursor == 1


def test_previews_reuse_seeded_noise_and_write_metadata_without_rng_effects(monkeypatch, tmp_path):
    calls = []
    sampler_module = ModuleType("sdmd.model.flow_sampler")

    def sample_flow(model, noise, *, conditions, steps, method, cfg_scale):
        calls.append((noise.cpu().clone(), conditions, steps, method, cfg_scale))
        return noise

    def save_samples(sdfs, out_dir):
        out_dir.mkdir(parents=True)

    sampler_module.sample_flow = sample_flow
    sampler_module.save_samples = save_samples
    monkeypatch.setitem(sys.modules, "sdmd.model.flow_sampler", sampler_module)

    class Dataset:
        def __len__(self):
            return 3

        def batch(self, indices, device):
            return torch.zeros((len(indices), 1, 128, 128), device=device), {
                "radical_idx": torch.ones(len(indices), dtype=torch.long, device=device),
            }

    args = _args(tmp_path, "--batch-size", "2", "--script-mode", "condition")
    model = nn.Identity()
    rng_before = torch.random.get_rng_state().clone()
    train_flow._preview(model, Dataset(), args, torch.device("cpu"), 4_000, tmp_path / "first")
    train_flow._preview(model, Dataset(), args, torch.device("cpu"), 8_000, tmp_path / "restarted")
    assert torch.equal(rng_before, torch.random.get_rng_state())

    first_noise, first_conditions, steps, method, cfg_scale = calls[0]
    second_noise = calls[1][0]
    assert torch.equal(first_noise, second_noise)
    assert first_conditions["radical_idx"].tolist() == [1, 1]
    assert first_conditions["script_tag"].tolist() == [0, 0]
    assert (steps, method, cfg_scale) == (32, "heun", 1.0)

    metadata = json.loads((tmp_path / "first" / "samples-00004000" / "preview.json").read_text())
    assert metadata == {
        "seed": args.seed,
        "global_step": 4_000,
        "steps": 32,
        "method": "heun",
        "cfg_scale": 1.0,
        "script": "traditional",
        "noise_sha256": hashlib.sha256(first_noise.numpy().tobytes()).hexdigest(),
        "count": 2,
    }
    assert (tmp_path / "restarted" / "samples-00008000" / "preview.json").is_file()

    args.seed += 1
    train_flow._preview(model, Dataset(), args, torch.device("cpu"), 4_000, tmp_path / "other-seed")
    assert not torch.equal(first_noise, calls[2][0])

