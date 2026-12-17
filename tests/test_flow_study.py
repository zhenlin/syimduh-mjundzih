"""Offline tests for the v2.2 post-training study driver."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools import flow_study


def test_build_study_specs_uses_numbered_checkpoints_and_expected_conditions(tmp_path):
    run_dir = tmp_path / "training"
    run_dir.mkdir()
    (run_dir / "step_00024000.pt").touch()
    (run_dir / "step_00040000.pt").touch()

    specs = flow_study.build_study_specs(run_dir)
    assert len(specs) == 8
    assert [(item["step"], item["count"], item["strokes"], item["seed"]) for item in specs] == [
        (24_000, 64, "empirical", 20261212),
        (40_000, 64, "empirical", 20261212),
        (40_000, 64, "empirical", 20261212),
        (40_000, 64, "none", 20261212),
        (40_000, 24, "6:11", 20261212),
        (40_000, 24, "12:16", 20261212),
        (40_000, 24, "17:26", 20261212),
        (40_000, 256, "empirical", 20261213),
    ]
    assert specs[0]["checkpoint"] == run_dir / "step_00024000.pt"
    assert all(item["checkpoint"] == run_dir / "step_00040000.pt" for item in specs[1:])


def test_run_study_invokes_sampling_evaluation_and_galleries_and_writes_summary(tmp_path, monkeypatch):
    run_dir = tmp_path / "training"
    run_dir.mkdir()
    (run_dir / "step_00024000.pt").touch()
    (run_dir / "step_00040000.pt").touch()
    monkeypatch.setenv("SDMD_RUN_DIR", str(run_dir))
    commands = []

    def fake_run(command, *, check, env):
        assert check is True
        commands.append((command, env))
        module = command[2]
        if module == "tools.sample_flow":
            args = dict(zip(command[3::2], command[4::2]))
            out_dir = Path(args["--out-dir"])
            count = int(args["--count"])
            seed = int(args["--seed"])
            step = 24_000 if "00024000" in args["--checkpoint"] else 40_000
            strokes = args["--strokes"]
            if strokes == "none":
                targets = [None] * count
            elif ":" in strokes:
                lo, hi = (int(part) for part in strokes.split(":"))
                targets = [lo + (i % (hi - lo + 1)) for i in range(count)]
            else:
                targets = [5 + (i % 7) for i in range(count)]
            noise_hash = (flow_study._legacy_noise_hashes()["noise_sha256"] if count == 64
                          else hashlib.sha256(f"{seed}:{count}".encode()).hexdigest())
            meta = {
                "arch": "v2_2", "batch_size": 16, "target_strokes": targets,
                "seed": seed, "global_step": step, "steps": 32, "method": "heun",
                "script": "traditional", "cfg_scale": float(args["--cfg-scale"]),
                "training_mode": "unconditional", "strokes_spec": strokes,
                "noise_sha256": noise_hash, "checkpoint_sha256": f"sha-{step}",
                "samples": {"samples": [{"target_strokes": value} for value in targets]},
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "sampling.json").write_text(json.dumps(meta), encoding="utf-8")
        elif module == "tools.eval_flow_samples":
            out_dir = Path(command[command.index("--out-dir") + 1])
            attempted = len(json.loads((out_dir / "sampling.json").read_text())["target_strokes"])
            summary = {"funnel": {"attempted": attempted}, "by_complexity_band": {"low": {}}, "metrics": {}}
            (out_dir / "eval_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        elif module == "tools.flow_gallery":
            assert "--inputs" in command and "--out-dir" in command
        else:
            raise AssertionError(f"unexpected module command: {module}")

    monkeypatch.setattr(flow_study.subprocess, "run", fake_run)
    monkeypatch.setattr(flow_study, "write_comparison", lambda root, baseline: root / "comparison.html")
    summary = flow_study.run_study(run_dir, device="cpu")

    assert len(summary["sets"]) == 8
    assert summary["comparison"] == "comparison.html"
    assert summary["legacy_noise_replay"]["noise_sha256"] == summary["sets"]["24k-empirical"]["noise_sha256"]
    assert (run_dir / "study" / "study_summary.json").is_file()
    assert sum(command[0][2] == "tools.sample_flow" for command in commands) == 8
    assert sum(command[0][2] == "tools.eval_flow_samples" for command in commands) == 8
    gallery_calls = [command for command, _ in commands if command[2] == "tools.flow_gallery"]
    assert len(gallery_calls) == 2
    eval_call = next(command for command, _ in commands if command[2] == "tools.eval_flow_samples")
    assert "--orientation-match" in eval_call
    sample_call = next(command for command, _ in commands if command[2] == "tools.sample_flow")
    assert sample_call[sample_call.index("--device") + 1] == "cpu"


def test_strokes_metadata_accepts_parsed_forms():
    assert flow_study._strokes_match({"mode": "empirical"}, "empirical")
    assert flow_study._strokes_match({"mode": "none"}, "none")
    assert flow_study._strokes_match({"mode": "range", "lo": 17, "hi": 26}, "17:26")
