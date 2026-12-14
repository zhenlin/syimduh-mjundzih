"""Freeze a validation reader comparison and its val_in readability cutoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from sdmd.eval.baselines import BASELINE_NAMES
from sdmd.eval.reader_protocol import (
    validate_final_checkpoint,
    validate_frozen_manifest,
    validate_validation_selection,
)
from sdmd.model.device import default_output_dir
from tools.eval_reader import _result_splits, _selection_scores


def _metric(document: dict[str, Any], split: str, model: str) -> dict[str, Any]:
    try:
        row = _result_splits(document)[split]["mandarin"][model]
        metrics = row.get("metrics", row)
        if isinstance(metrics.get("mandarin"), dict):
            metrics = metrics["mandarin"]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"missing {split}.mandarin metrics for {model!r}") from error
    if not isinstance(metrics, dict):
        raise ValueError(f"metrics for {model!r} on {split} must be an object")
    return metrics


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-7)


def _fraction_count(value: float, denominator: int, description: str) -> int:
    # The stored ratios are float32. Check rounding in probability units so
    # the tolerance does not shrink as the sample gets larger.
    rounded = round(value * denominator)
    if not _close(value, rounded / denominator):
        raise ValueError(f"risk/coverage curve has a non-integral {description}")
    return int(rounded)


def _calibrate(document: dict[str, Any], model: str, target: float) -> dict[str, Any]:
    metrics = _metric(document, "val_in", model)
    n_total = metrics.get("n")
    if type(n_total) is not int or n_total < 0:
        raise ValueError("selected val_in Mandarin metrics need a non-negative integer n")
    curve = metrics.get("risk_coverage_top5_mass")
    if not isinstance(curve, dict):
        raise ValueError("selected val_in metrics are missing risk_coverage_top5_mass")
    coverage, accuracy = curve.get("coverage"), curve.get("accuracy")
    thresholds = curve.get("threshold", [] if n_total == 0 else None)
    if not all(isinstance(x, list) for x in (coverage, accuracy, thresholds)) or not (
        len(coverage) == len(accuracy) == len(thresholds)
    ):
        raise ValueError("risk/coverage curve must have matching coverage, accuracy and threshold arrays")
    if n_total == 0:
        if coverage or accuracy or thresholds:
            raise ValueError("empty val_in support must have an empty risk/coverage curve")
        return {"status": "disabled", "top5_mass": None, "target_accuracy": target,
                "coverage": None, "any_attested_top5": None, "n": None, "hits": None}
    if not coverage:
        raise ValueError("non-empty val_in support needs a risk/coverage curve")

    points = []
    previous_cov = 0.0
    previous_threshold = math.inf
    for cov, acc, threshold in zip(coverage, accuracy, thresholds):
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in (cov, acc, threshold)):
            raise ValueError("risk/coverage curve values must be finite numbers")
        if (not 0 < cov <= 1 or not 0 <= acc <= 1 or cov <= previous_cov
                or not 0 <= threshold <= 1 or threshold >= previous_threshold):
            raise ValueError("risk/coverage curve is malformed or not ordered")
        retained = _fraction_count(float(cov), n_total, "retained count")
        if not 1 <= retained <= n_total:
            raise ValueError("risk/coverage curve retained count is outside support")
        hits = _fraction_count(float(acc), retained, "hit count")
        if not 0 <= hits <= retained:
            raise ValueError("risk/coverage curve hit count is outside retained support")
        if points:
            prev_n, prev_hits, _ = points[-1]
            if retained <= prev_n or not 0 <= hits - prev_hits <= retained - prev_n:
                raise ValueError("risk/coverage curve has impossible cumulative hits")
        points.append((retained, hits, float(threshold)))
        previous_cov, previous_threshold = float(cov), float(threshold)
    if not _close(float(coverage[-1]), 1.0):
        raise ValueError("risk/coverage curve must include full coverage")

    any_attested = metrics.get("any_attested_top5")
    last_retained, last_hits, _ = points[-1]
    if last_retained != n_total or any_attested is None or not _close(float(any_attested), last_hits / n_total):
        raise ValueError("risk/coverage endpoint is inconsistent with any_attested_top5")

    eligible = [(n, hits, threshold) for n, hits, threshold in points if hits / n >= target]
    if not eligible:
        return {"status": "disabled", "top5_mass": None, "target_accuracy": target,
                "coverage": None, "any_attested_top5": None, "n": None, "hits": None}
    retained, hits, cutoff = max(eligible, key=lambda point: point[0])
    return {"status": "enabled", "top5_mass": cutoff, "target_accuracy": target,
            "coverage": retained / n_total, "any_attested_top5": hits / retained,
            "n": retained, "hits": hits}


def freeze(validation: Path, *, target: float, expected_model: str, expected_sha256: str,
           data_dir: Path, out: Path) -> dict[str, Any]:
    if isinstance(target, bool) or not 0 <= target <= 1:
        raise ValueError("target accuracy must be in [0, 1]")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    raw = validation.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha.lower() != expected_sha256.lower():
        raise ValueError("validation JSON SHA-256 does not match --validation-sha256")
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"cannot read validation JSON: {error}") from error
    if not isinstance(document, dict) or document.get("diagnostic_only"):
        raise ValueError("diagnostic comparisons cannot freeze a reader")
    splits = _result_splits(document)
    if set(splits) != {"val_in", "val_ood"}:
        raise ValueError("freeze input requires exactly val_in and val_ood")
    scores = _selection_scores(document)
    if document.get("selection_results") != scores:
        raise ValueError("saved selection_results are inconsistent with comparison scores")
    selected = validate_validation_selection(scores)
    if selected is None or document.get("selected_model") != selected or selected != expected_model:
        raise ValueError("selected_model does not match canonical selection and expected model")
    expected_names = set(scores["val_in"]) - set(BASELINE_NAMES)
    checkpoints = document.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != expected_names:
        raise ValueError("comparison checkpoints must exactly match all non-baseline readers")

    locked = {
        "calibration_split": "val_in",
        "criterion": "any_attested_top5 >= target_accuracy at the inclusive top5_mass cutoff",
        "direction": "maximise retained coverage",
        **_calibrate(document, selected, target),
    }
    manifest = dict(document)
    manifest["validation_sha256"] = actual_sha
    manifest["locked_thresholds"] = locked
    # Apply the same schema checks used by final evaluation, then hash-check every
    # locked checkpoint and the split table before writing a manifest.
    validate_frozen_manifest(manifest)
    table = data_dir / "characters_v2.parquet"
    for name, record in checkpoints.items():
        validate_final_checkpoint(manifest, model_name=name, checkpoint=Path(record["path"]), split_table=table)
    contents = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(contents)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--target-accuracy", type=float, required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--validation-sha256", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    out = args.out or default_output_dir("runs") / "manifest.json"
    manifest = freeze(args.validation, target=args.target_accuracy, expected_model=args.expected_model,
                      expected_sha256=args.validation_sha256, data_dir=args.data_dir, out=out)
    print(json.dumps({"output": str(out), "selected_model": manifest["selected_model"],
                      "locked_thresholds": manifest["locked_thresholds"]}, sort_keys=True))


if __name__ == "__main__":
    main()
