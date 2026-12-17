"""Offline tests for flow training schedules, resume and conditioned sampling."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from tests.test_script_tags import _write_mini_flow_data
from tools import sample_flow, train_flow


def test_cosine_lr_schedule_and_late_t_mixture():
    assert math.isclose(
        train_flow._learning_rate(2000, base_lr=2e-4, min_lr=1e-5, schedule="cosine", total_steps=40000),
        2e-4, rel_tol=1e-6,
    )
    assert math.isclose(
        train_flow._learning_rate(21000, base_lr=2e-4, min_lr=1e-5, schedule="cosine", total_steps=40000),
        0.5 * (2e-4 + 1e-5), rel_tol=1e-6,
    )
    assert math.isclose(
        train_flow._learning_rate(40000, base_lr=2e-4, min_lr=1e-5, schedule="cosine", total_steps=40000),
        1e-5, rel_tol=1e-6,
    )
    torch.manual_seed(0)
    t_plain = train_flow._sample_timesteps(20000, torch.device("cpu"), late_frac=0.0)
    t_mix = train_flow._sample_timesteps(20000, torch.device("cpu"), late_frac=0.25, late_min=0.75)
    assert float((t_plain > 0.85).float().mean()) < 0.06
    assert 0.16 < float((t_mix > 0.85).float().mean()) < 0.21


def test_v21_cosine_resume_and_script_sampling_end_to_end(tmp_path: Path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data_dir, cache_prefix, unihan_path = _write_mini_flow_data(tmp_path)
        common = [
            "--arch", "v2_1", "--mode", "unconditional", "--script-mode", "condition",
            "--unihan", str(unihan_path),
            "--data-dir", str(data_dir), "--sdf-cache", str(cache_prefix),
            "--lr-schedule", "cosine", "--lr-steps", "4", "--min-lr", "1e-5",
            "--t-late-frac", "0.25", "--ema-warmup",
            "--batch-size", "2", "--device", "cpu", "--sample-every", "0", "--save-every", "2",
            "--keep-every", "2",
        ]

        # Full 4-step uninterrupted reference run
        ref_dir = tmp_path / "ref"
        train_flow.run(train_flow._parser().parse_args([*common, "--steps", "4", "--out-dir", str(ref_dir)]))
        ref_state = torch.load(ref_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert (ref_dir / "step_00000002.pt").is_file()
        assert (ref_dir / "step_00000004.pt").is_file()

        # 2-step pause + resume to 4 steps must match uninterrupted weights exactly
        split_dir = tmp_path / "split"
        train_flow.run(train_flow._parser().parse_args([*common, "--steps", "2", "--out-dir", str(split_dir)]))
        ckpt2 = split_dir / "latest.pt"
        train_flow.run(train_flow._parser().parse_args([
            *common, "--steps", "4", "--out-dir", str(split_dir), "--resume", str(ckpt2),
        ]))
        res_state = torch.load(split_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert res_state["global_step"] == 4
        assert torch.allclose(ref_state["model_state"]["stem.weight"], res_state["model_state"]["stem.weight"], atol=1e-6)
        assert torch.allclose(
            ref_state["online_model_state"]["script_embedding.weight"],
            res_state["online_model_state"]["script_embedding.weight"],
            atol=1e-6,
        )

        # Script-aware sampling with CFG and auto default
        samp_dir = tmp_path / "samples"
        rc = sample_flow.main([
            "--checkpoint", str(split_dir / "latest.pt"),
            "--device", "cpu", "--count", "2", "--batch-size", "2", "--steps", "2",
            "--method", "euler", "--script", "auto", "--cfg-scale", "1.5",
            "--out-dir", str(samp_dir),
        ])
        assert rc == 0
        meta = json.loads((samp_dir / "sampling.json").read_text(encoding="utf-8"))
        assert meta["arch"] == "v2_1"
        assert meta["script"] == "traditional"
        assert (samp_dir / "samples_sdf.pt").is_file()
    finally:
        torch.set_num_threads(old_threads)


def _stroke_checkpoint(path: Path) -> None:
    model = torch.nn.Linear(1, 1)
    checkpoint = {
        "config": {"mode": "unconditional", "arch": "v2_2", "script_mode": "condition",
                   "stroke_mode": "condition"},
        "inventories": {}, "heldout_syllables": (), "model_state": model.state_dict(),
        "population": {
            "codepoints": [], "files_sha256": {}, "stroke_histogram_all": [1, 0, 0, 0, 1] + [0] * 28,
            "stroke_histogram_traditional": [0, 0, 0, 0, 1] + [0] * 27,
        },
        "split_sha256": "frozen", "global_step": 1,
    }
    torch.save(checkpoint, path)


def test_legacy_and_exact_stroke_selection():
    args = sample_flow._parser().parse_args(["--checkpoint", "unused"])
    for mode in ("auto", "none"):
        args.strokes = mode
        assert sample_flow._stroke_targets(args, {"config": {}}, 2) == (None, None, None)
    args.strokes = "32"
    with pytest.raises(ValueError, match="stroke-mode"):
        sample_flow._stroke_targets(args, {"config": {}}, 2)
    _, buckets, targets = sample_flow._stroke_targets(args, {"config": {"stroke_mode": "condition"}}, 2)
    assert buckets.tolist() == [31, 31] and targets == [32, 32]


def test_stroke_target_selection_uses_empirical_script_histograms(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint.pt"
    _stroke_checkpoint(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    args = sample_flow._parser().parse_args(["--checkpoint", str(checkpoint_path), "--count", "8"])
    spec, buckets, targets = sample_flow._stroke_targets(args, checkpoint, 8)
    assert spec == {"mode": "empirical"}
    assert set(buckets.tolist()) == {4}
    assert targets == [5] * 8

    args = sample_flow._parser().parse_args([
        "--checkpoint", str(checkpoint_path), "--script", "none", "--strokes", "uniform:1:5",
    ])
    spec, buckets, targets = sample_flow._stroke_targets(args, checkpoint, 4096)
    assert spec == {"mode": "uniform", "lo": 1, "hi": 5}
    assert set(buckets.tolist()) == set(range(5))
    assert set(targets) == set(range(1, 6))

    args = sample_flow._parser().parse_args([
        "--checkpoint", str(checkpoint_path), "--script", "none", "--strokes", "1:5",
    ])
    _, buckets, _ = sample_flow._stroke_targets(args, checkpoint, 64)
    assert set(buckets.tolist()) == {0, 4}

    args = sample_flow._parser().parse_args([
        "--checkpoint", str(checkpoint_path), "--script", "simplified", "--strokes", "empirical",
    ])
    spec, buckets, targets = sample_flow._stroke_targets(args, checkpoint, 16)
    assert spec == {"mode": "empirical"} and set(buckets.tolist()) == {0}
    assert targets == [1] * 16
    args.strokes = "2:4"
    with pytest.raises(ValueError, match="no empirical mass"):
        sample_flow._stroke_targets(args, checkpoint, 16)


def test_stroke_sampling_slices_budgets_and_preserves_gaussian_rng(tmp_path: Path, monkeypatch):
    checkpoint_path = tmp_path / "checkpoint.pt"
    _stroke_checkpoint(checkpoint_path)

    class DummyFlow(torch.nn.Linear):
        def __init__(self, inventories, **kwargs):
            super().__init__(1, 1)

    calls = []

    def fake_sample(model, noise, *, conditions, **kwargs):
        calls.append((noise.detach().cpu().clone(), conditions["stroke_bucket"].detach().cpu().clone()))
        return torch.zeros_like(noise)

    def fake_save(sdfs, out_dir):
        return {"count": len(sdfs), "samples": [{"index": i} for i in range(len(sdfs))]}

    monkeypatch.setattr(sample_flow, "SDFRectifiedFlowUNet", DummyFlow)
    monkeypatch.setattr(sample_flow, "sample_flow", fake_sample)
    monkeypatch.setattr(sample_flow, "save_samples", fake_save)
    out = tmp_path / "draws"
    sample_flow.main([
        "--checkpoint", str(checkpoint_path), "--device", "cpu", "--count", "5", "--batch-size", "2",
        "--steps", "1", "--method", "euler", "--strokes", "uniform:1:5", "--script", "traditional",
        "--out-dir", str(out),
    ])
    meta = json.loads((out / "sampling.json").read_text())
    assert meta["strokes_spec"] == {"mode": "uniform", "lo": 1, "hi": 5}
    assert [row["target_strokes"] for row in meta["samples"]["samples"]] == meta["target_strokes"]
    assert torch.cat([row[1] for row in calls]).tolist() == [target - 1 for target in meta["target_strokes"]]

    generator = torch.Generator().manual_seed(20261212)
    expected_noise = torch.randn((5, 1, 128, 128), generator=generator)
    observed_noise = torch.cat([row[0] for row in calls])
    expected_hash = hashlib.sha256(expected_noise.numpy().tobytes()).hexdigest()
    assert torch.equal(observed_noise, expected_noise)
    assert meta["noise_sha256"] == expected_hash


def test_stroke_preview_uses_fixed_ladder_without_changing_noise_hash(tmp_path: Path, monkeypatch):
    captured = {}

    class Dataset:
        def __len__(self):
            return 8

        def batch(self, indices, device):
            return torch.zeros((len(indices), 1, 128, 128)), {
                "stroke_bucket": torch.zeros(len(indices), dtype=torch.long, device=device),
            }

    def fake_sample(model, noise, *, conditions, **kwargs):
        captured["noise"] = noise.cpu().clone()
        captured["stroke_bucket"] = conditions["stroke_bucket"].cpu().clone()
        return torch.zeros_like(noise)

    def fake_save(sdfs, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        return {}

    monkeypatch.setattr("sdmd.model.flow_sampler.sample_flow", fake_sample)
    monkeypatch.setattr("sdmd.model.flow_sampler.save_samples", fake_save)
    args = train_flow._parser().parse_args([
        "--stroke-mode", "condition", "--script-mode", "condition", "--batch-size", "8", "--seed", "91",
    ])
    train_flow._preview(torch.nn.Identity(), Dataset(), args, torch.device("cpu"), 4, tmp_path)
    preview = json.loads((tmp_path / "samples-00000004" / "preview.json").read_text())
    assert preview["strokes"] == [6, 9, 11, 13, 15, 18, 21, 25]
    assert captured["stroke_bucket"].tolist() == [5, 8, 10, 12, 14, 17, 20, 24]
    assert preview["noise_sha256"] == hashlib.sha256(captured["noise"].numpy().tobytes()).hexdigest()


def test_v22_stroke_training_and_sampling_cpu_smoke(tmp_path: Path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data_dir, cache_prefix, unihan_path = _write_mini_flow_data(tmp_path)
        table_path = data_dir / "characters_v2.parquet"
        table = pq.read_table(table_path).append_column("total_strokes", pa.array([None, 2, 4, 38], type=pa.int16()))
        pq.write_table(table, table_path)
        checkpoint_dir = tmp_path / "v22-run"
        train_flow.run(train_flow._parser().parse_args([
            "--arch", "v2_2", "--mode", "unconditional", "--stroke-mode", "condition",
            "--script-mode", "condition", "--unihan", str(unihan_path),
            "--data-dir", str(data_dir), "--sdf-cache", str(cache_prefix), "--device", "cpu",
            "--batch-size", "1", "--steps", "1", "--sample-every", "0", "--save-every", "1",
            "--out-dir", str(checkpoint_dir),
        ]))
        checkpoint = checkpoint_dir / "latest.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["global_step"] == 1
        assert state["population"]["stroke_histogram_all"] == [0, 1, 0, 1] + [0] * 27 + [1, 1]
        assert state["population"]["stroke_histogram_traditional"] == [0, 1] + [0] * 29 + [1]
        del state
        noise_hashes = set()
        for strokes in ("empirical", "none"):
            out = tmp_path / f"samples-{strokes}"
            sample_flow.main([
                "--checkpoint", str(checkpoint), "--device", "cpu", "--count", "4", "--batch-size", "2",
                "--steps", "1", "--method", "euler", "--strokes", strokes, "--out-dir", str(out),
            ])
            meta = json.loads((out / "sampling.json").read_text())
            if strokes == "empirical":
                assert set(meta["target_strokes"]) <= {2, 32}
                assert all(value is not None for value in meta["target_strokes"])
            else:
                assert meta["target_strokes"] == [None] * 4
            assert len(meta["noise_sha256"]) == 64
            noise_hashes.add(meta["noise_sha256"])
        assert len(noise_hashes) == 1
    finally:
        torch.set_num_threads(old_threads)
