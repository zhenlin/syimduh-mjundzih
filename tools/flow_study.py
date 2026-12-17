"""Run the reproducible post-training v2.2 flow evaluation study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from sdmd.model.device import default_output_dir
from sdmd.phonology.strokes import MAX_STROKE_COUNT, parse_stroke_spec
from tools.flow_comparison import write_comparison


NOVELTY_THRESHOLD = "0.861825704574585"
MATCHED_SEED = 20261212
MATCHED_COUNT = 64
STRESS_SEED = MATCHED_SEED
STUDY_SEED = 20261213
V21_BASELINE = Path("runs/20261214-232621-hallucination-v21-40k-samples")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="earlier v2.1 40k samples for visual comparison")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path)
    return parser


def _checkpoint(training_run: Path, step: int) -> Path:
    path = training_run / f"step_{step:08d}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"required numbered checkpoint is missing: {path}")
    return path


def _legacy_noise_hashes() -> dict[str, str]:
    """Replay the pre-stroke CPU stream, which had no recorded 64-draw digest."""
    generator = torch.Generator(device="cpu").manual_seed(MATCHED_SEED)
    batches = [torch.randn((16, 1, 128, 128), generator=generator) for _ in range(MATCHED_COUNT // 16)]
    return {
        "noise_sha256": hashlib.sha256(torch.cat(batches).numpy().tobytes()).hexdigest(),
        "first_eight_sha256": hashlib.sha256(batches[0][:8].numpy().tobytes()).hexdigest(),
    }


def build_study_specs(training_run: Path) -> list[dict[str, Any]]:
    """Return the fixed, ordered set of checkpoints and sampling conditions."""
    checkpoint_24k = _checkpoint(training_run, 24_000)
    checkpoint_40k = _checkpoint(training_run, 40_000)
    specs = [
        {"name": "24k-empirical", "checkpoint": checkpoint_24k, "step": 24_000,
         "seed": MATCHED_SEED, "count": 64, "strokes": "empirical", "cfg_scale": 1.0},
        {"name": "40k-empirical-cfg1", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": MATCHED_SEED, "count": 64, "strokes": "empirical", "cfg_scale": 1.0},
        {"name": "40k-empirical-cfg135", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": MATCHED_SEED, "count": 64, "strokes": "empirical", "cfg_scale": 1.35},
        {"name": "40k-strokes-none", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": MATCHED_SEED, "count": 64, "strokes": "none", "cfg_scale": 1.0},
        {"name": "stress-6-11", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": STRESS_SEED, "count": 24, "strokes": "6:11", "cfg_scale": 1.0},
        {"name": "stress-12-16", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": STRESS_SEED, "count": 24, "strokes": "12:16", "cfg_scale": 1.0},
        {"name": "stress-17-26", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": STRESS_SEED, "count": 24, "strokes": "17:26", "cfg_scale": 1.0},
        {"name": "40k-empirical-256", "checkpoint": checkpoint_40k, "step": 40_000,
         "seed": STUDY_SEED, "count": 256, "strokes": "empirical", "cfg_scale": 1.0},
    ]
    return specs


def _sampling_meta(sample_dir: Path) -> dict[str, Any]:
    path = sample_dir / "sampling.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"sampling metadata must be a JSON object: {path}")
    return meta


def _strokes_match(actual: Any, requested: str) -> bool:
    """Accept the documented string form and the sampler's parsed mapping form."""
    return actual == requested or actual == parse_stroke_spec(requested)


def _validate_sample(meta: dict[str, Any], spec: dict[str, Any]) -> None:
    samples = (meta.get("samples") or {}).get("samples") or []
    if len(samples) != spec["count"]:
        raise ValueError(f"{spec['name']} produced {len(samples)} samples; expected {spec['count']}")
    expected_fields = {
        "seed": spec["seed"],
        "global_step": spec["step"],
        "arch": "v2_2",
        "batch_size": 16,
        "steps": 32,
        "method": "heun",
        "script": "traditional",
        "cfg_scale": spec["cfg_scale"],
    }
    for key, expected in expected_fields.items():
        if meta.get(key) != expected:
            raise ValueError(f"{spec['name']} metadata {key}={meta.get(key)!r}; expected {expected!r}")
    if meta.get("training_mode") != "unconditional":
        raise ValueError(f"{spec['name']} was not sampled from an unconditional checkpoint")
    if not _strokes_match(meta.get("strokes_spec"), spec["strokes"]):
        raise ValueError(f"{spec['name']} strokes_spec={meta.get('strokes_spec')!r}; expected {spec['strokes']!r}")
    if not isinstance(meta.get("noise_sha256"), str) or not meta["noise_sha256"]:
        raise ValueError(f"{spec['name']} sampling metadata is missing noise_sha256")
    if any("target_strokes" not in sample for sample in samples):
        raise ValueError(f"{spec['name']} is missing per-sample target_strokes metadata")
    targets = [sample["target_strokes"] for sample in samples]
    if meta.get("target_strokes") != targets:
        raise ValueError(f"{spec['name']} has inconsistent target_strokes metadata")
    if spec["strokes"] == "none":
        if any(target is not None for target in targets):
            raise ValueError(f"{spec['name']} should have null target_strokes")
    else:
        parsed = parse_stroke_spec(spec["strokes"])
        lo, hi = parsed.get("lo", 1), parsed.get("hi", MAX_STROKE_COUNT)
        if any(target is None or not lo <= target <= hi for target in targets):
            raise ValueError(f"{spec['name']} has a missing or out-of-range stroke target")


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, check=True, env=env)


def run_study(
    training_run: Path,
    *,
    device: str = "cuda",
    out_dir: Path | None = None,
    baseline: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run sampling, evaluation, galleries and write a compact study summary."""
    training_run = Path(training_run)
    if not training_run.is_dir():
        raise NotADirectoryError(training_run)
    root = default_output_dir(out_dir or training_run) / "study"
    root.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ if env is None else env)
    specs = build_study_specs(training_run)
    metadata: dict[str, dict[str, Any]] = {}
    eval_summaries: dict[str, dict[str, Any]] = {}

    for spec in specs:
        child = root / spec["name"]
        child.mkdir(parents=True, exist_ok=True)
        child_env = {**base_env, "SDMD_RUN_DIR": str(child)}
        sample_command = [
            sys.executable, "-m", "tools.sample_flow",
            "--checkpoint", str(spec["checkpoint"]),
            "--device", device,
            "--out-dir", str(child),
            "--seed", str(spec["seed"]),
            "--batch-size", "16",
            "--count", str(spec["count"]),
            "--steps", "32",
            "--method", "heun",
            "--cfg-scale", str(spec["cfg_scale"]),
            "--script", "traditional",
            "--strokes", spec["strokes"],
            "--unconditional",
        ]
        _run(sample_command, child_env)
        sample_meta = _sampling_meta(child)
        _validate_sample(sample_meta, spec)
        metadata[spec["name"]] = sample_meta

        eval_command = [
            sys.executable, "-m", "tools.eval_flow_samples",
            "--samples-dir", str(child),
            "--device", device,
            "--out-dir", str(child),
            "--novelty-threshold", NOVELTY_THRESHOLD,
            "--orientation-match",
        ]
        _run(eval_command, child_env)
        eval_summary = json.loads((child / "eval_summary.json").read_text(encoding="utf-8"))
        if eval_summary["funnel"]["attempted"] != spec["count"]:
            raise ValueError(f"{spec['name']} has an incomplete evaluation")
        eval_summaries[spec["name"]] = eval_summary

    # The three stress ranges share the same seed and draw count, hence exact
    # latent noise. The 64-draw matched model/CFG comparisons do as well.
    for group in (
        ["24k-empirical", "40k-empirical-cfg1", "40k-empirical-cfg135", "40k-strokes-none"],
        ["stress-6-11", "stress-12-16", "stress-17-26"],
    ):
        hashes = {metadata[name]["noise_sha256"] for name in group}
        if len(hashes) != 1:
            raise ValueError(f"matched study samples do not share noise_sha256: {group}")
    empirical_group = ["24k-empirical", "40k-empirical-cfg1", "40k-empirical-cfg135"]
    targets = [metadata[name]["target_strokes"] for name in empirical_group]
    if any(values != targets[0] for values in targets[1:]):
        raise ValueError("matched empirical samples do not share target_strokes")
    replay = _legacy_noise_hashes()
    if replay["noise_sha256"] != metadata["40k-empirical-cfg1"]["noise_sha256"]:
        raise ValueError("matched samples differ from the replayed pre-stroke latent stream")

    gallery_specs = [
        ("40k-empirical-256", ["40k-empirical-256"]),
        ("stress-ranges", ["stress-6-11", "stress-12-16", "stress-17-26"]),
    ]
    for gallery_name, input_names in gallery_specs:
        gallery_dir = root / "galleries" / gallery_name
        gallery_dir.mkdir(parents=True, exist_ok=True)
        gallery_env = {**base_env, "SDMD_RUN_DIR": str(gallery_dir)}
        command = [sys.executable, "-m", "tools.flow_gallery", "--inputs"]
        command.extend(str(root / name) for name in input_names)
        command.extend(["--out-dir", str(gallery_dir)])
        _run(command, gallery_env)

    comparison = write_comparison(root, baseline=baseline)
    summary = {
        "training_run": str(training_run),
        "study_dir": str(root),
        "comparison": comparison.name,
        "baseline": str(baseline) if baseline is not None else None,
        "legacy_noise_replay": replay,
        "novelty_threshold_tau99": float(NOVELTY_THRESHOLD),
        "sets": {},
    }
    for spec in specs:
        name = spec["name"]
        sample_meta = metadata[name]
        evaluated = eval_summaries[name]
        summary["sets"][name] = {
            "checkpoint": str(spec["checkpoint"]),
            "checkpoint_sha256": sample_meta.get("checkpoint_sha256"),
            "global_step": sample_meta.get("global_step"),
            "seed": sample_meta.get("seed"),
            "count": spec["count"],
            "strokes_spec": sample_meta.get("strokes_spec"),
            "noise_sha256": sample_meta.get("noise_sha256"),
            "target_strokes": sample_meta["target_strokes"],
            "funnel": evaluated.get("funnel", {}),
            "coherence": evaluated.get("coherence", {}),
            "by_complexity_band": evaluated.get("by_complexity_band", {}),
            "by_target_strokes": evaluated.get("by_target_strokes"),
            "metrics": evaluated.get("metrics", {}),
        }
    (root / "study_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    baseline = args.baseline
    if baseline is None and (V21_BASELINE / "sampling.json").is_file():
        baseline = V21_BASELINE
    summary = run_study(args.training_run, device=args.device, out_dir=args.out_dir, baseline=baseline)
    print(json.dumps({"study_dir": summary["study_dir"], "sets": list(summary["sets"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
