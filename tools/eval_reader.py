"""Evaluate a reader on validation data or one explicitly frozen test pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from sdmd.eval.reader_protocol import (
    TEST_SPLITS,
    evaluate_reader_batches,
    read_frozen_manifest,
    sha256_file,
    validate_final_checkpoint,
    validate_reader_data,
    validate_split_hash,
    validate_validation_selection,
)
from sdmd.model.device import configure_cuda_fast_paths, default_output_dir, resolve_device
from sdmd.types import SPLIT_NAMES
from tools.train_reader import _iterator, _model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--split", default="val_in")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compare", nargs="+", metavar="NAME=PATH")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="compare validation readers without Mandarin selection, including non-Mandarin models")
    parser.add_argument("--model-name")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline-results", type=Path)
    parser.add_argument("--select-only", type=Path, metavar="VALIDATION_JSON")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--final", action="store_true")
    return parser


def _result_splits(document: dict[str, Any]) -> dict[str, Any]:
    splits = document.get("splits", document)
    if not isinstance(splits, dict):
        raise ValueError("evaluation JSON must contain a splits mapping")
    return splits


def _selection_scores(document: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    splits = _result_splits(document)
    if set(splits) != {"val_in", "val_ood"}:
        raise ValueError("selection requires exactly val_in and val_ood")
    scores = {}
    for split in ("val_in", "val_ood"):
        split_data = splits.get(split)
        rows = split_data.get("mandarin") if isinstance(split_data, dict) else None
        if not isinstance(rows, dict):
            raise ValueError(f"validation results are missing {split}.mandarin")
        scores[split] = {}
        for name, row in rows.items():
            if not isinstance(row, dict):
                raise ValueError(f"metrics for {name!r} on {split} must be an object")
            metrics = row.get("metrics", row)
            if isinstance(metrics, dict) and isinstance(metrics.get("mandarin"), dict):
                metrics = metrics["mandarin"]
            score = metrics.get("primary_top5")
            if score is not None and (isinstance(score, bool) or not isinstance(score, (float, int))):
                raise ValueError(f"primary_top5 for {name!r} on {split} must be numeric or null")
            scores[split][name] = score
    return scores


def select_from_file(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("diagnostic_only"):
        raise ValueError("diagnostic comparisons cannot select a reader")
    splits = _result_splits(document)
    leaked = TEST_SPLITS & set(splits)
    if leaked:
        raise ValueError(f"selection input contains test results: {', '.join(sorted(leaked))}")
    selection_scores = _selection_scores(document)
    selected = validate_validation_selection(selection_scores)
    return {
        "split_sha256": document.get("split_sha256"),
        "selection_results": selection_scores,
        "selected_model": selected,
    }


def evaluate_checkpoint(
    checkpoint: Path,
    *,
    split: str,
    data_dir: Path,
    sdf_cache: Path,
    device: str,
    batch_size: int,
    seed: int,
    model_name: str | None = None,
    manifest_path: Path | None = None,
    final: bool = False,
    copy_supported_codepoints: dict[str, set[int]] | set[int] | None = None,
) -> dict[str, Any]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}")
    if split in TEST_SPLITS and not final:
        raise ValueError("test scoring requires both --final and a validated frozen --manifest")
    if final and manifest_path is None:
        raise ValueError("--final requires --manifest")
    manifest = read_frozen_manifest(manifest_path) if manifest_path else None
    if final and model_name is None:
        raise ValueError("--model-name is required for hash-checked final evaluation")
    if final:
        validate_final_checkpoint(
            manifest, model_name=model_name, checkpoint=checkpoint,
            split_table=data_dir / "characters_v2.parquet",
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state.get("config", {})
    model_name = model_name or config.get("model")
    if not model_name:
        raise ValueError("model name is missing from checkpoint; pass --model-name")
    device_obj = resolve_device(None if device == "auto" else device)
    configure_cuda_fast_paths(device_obj)
    iterator_args = argparse.Namespace(
        data_dir=data_dir, sdf_cache=sdf_cache, model=config["model"], languages=list(config.get("languages", ["mandarin"])),
        batch_size=batch_size, seed=seed, supervision=config.get("supervision", "reading-only"),
        no_localisation=not config.get("localisation", True),
    )
    iterator = _iterator(iterator_args, split, device_obj)
    validate_reader_data(state, iterator)
    if manifest is not None:
        if manifest["split_sha256"] != iterator.split_sha256:
            raise ValueError("iterator split hash does not match frozen manifest")
        if not final:
            validate_split_hash(manifest, data_dir / "characters_v2.parquet")
    model_args = argparse.Namespace(
        model=config.get("model", model_name), grad_checkpoint=config.get("grad_checkpoint", False),
        supervision=config.get("supervision", "reading-only"),
        mandarin_embedding=config.get("mandarin_embedding", "learned"),
        max_temperature=config.get("max_temperature", 50.0),
        post_pool_mlp=config.get("post_pool_mlp", False),
        exemplar=config.get("exemplar"),
    )
    model = _model(model_args, iterator.inventories, iterator.num_semantics).to(device_obj)
    if device_obj.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(state["model_state"], strict=True)
    readability_threshold = None
    if final and manifest is not None and model_name == manifest["selected_model"]:
        readability_threshold = manifest["locked_thresholds"].get("top5_mass")
    metrics, codepoints = evaluate_reader_batches(
        model, iterator, iterator.inventories, iterator_args.languages, epoch=0,
        copy_supported_codepoints=copy_supported_codepoints,
        structured=config.get("supervision") == "structured",
        readability_threshold=readability_threshold,
    )
    return {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "split": split,
        "split_sha256": iterator.split_sha256,
        "mandarin_embedding": config.get("mandarin_embedding", "learned"),
        "metrics": metrics,
        "codepoints": codepoints,
        "final": bool(final),
    }


def _support(document, split):
    groups = document["phonetic_copy_supported_codepoints"][split]
    return {language: set(codepoints) for language, codepoints in groups.items()}


def _comparison(args) -> dict[str, Any]:
    """Compare named readers on validation, or replay every frozen comparison."""
    from sdmd.eval.baselines import BASELINE_NAMES
    from tools.eval_baselines import run_baselines

    table = args.data_dir / "characters_v2.parquet"
    diagnostic = getattr(args, "diagnostic_only", False)
    if diagnostic and (args.final or not args.compare):
        raise ValueError("--diagnostic-only requires a validation --compare")
    if args.final:
        if args.manifest is None or args.compare or args.baseline_results or args.checkpoint:
            raise ValueError("--final requires --manifest alone to fix all comparisons")
        manifest = read_frozen_manifest(args.manifest)
        settings = manifest["inference_settings"]
        paths = {key: Path(record["path"]) for key, record in manifest["checkpoints"].items()}
        # Reject any drift before loading labels for even the first comparison.
        for name, path in paths.items():
            validate_final_checkpoint(manifest, model_name=name, checkpoint=path, split_table=table)
        if set(paths) != set(manifest["selection_results"]["val_in"]) - set(BASELINE_NAMES):
            raise ValueError("the final pass requires all validation comparison checkpoints")
        args.batch_size = int(settings["batch_size"])
        args.device = settings["device"]
        splits = sorted(TEST_SPLITS)
        result = run_baselines(
            data_dir=args.data_dir, table_path=table, sdf_cache=args.sdf_cache,
            splits=splits, languages=settings.get("languages", ["mandarin"]),
            device=args.device,
        )
        result["selected_model"] = manifest["selected_model"]
        result["manifest_sha256"] = sha256_file(args.manifest)
    else:
        if args.manifest or args.checkpoint or not args.baseline_results:
            raise ValueError("--compare needs validation --baseline-results and named checkpoints")
        paths = {}
        for value in args.compare:
            name, sep, path = value.partition("=")
            if not sep or not path or not name or name in paths or name in BASELINE_NAMES:
                raise ValueError("each comparison needs a unique reader name and path (NAME=PATH)")
            paths[name] = Path(path)
        result = json.loads(args.baseline_results.read_text(encoding="utf-8"))
        splits = ("val_in", "val_ood")
        if set(_result_splits(result)) != set(splits):
            raise ValueError("validation comparison requires exactly val_in and val_ood")
        validate_split_hash(result, table)

    if diagnostic:
        result["diagnostic_only"] = True
    elif not args.final:
        if any("mandarin" not in result["splits"][split] for split in splits):
            raise ValueError("selection requires Mandarin baselines, use --diagnostic-only for other varieties")
        result["baselines"] = {
            key: {split: result["splits"][split]["mandarin"][key]["metrics"] for split in splits}
            for key in BASELINE_NAMES
        }
        result["inference_settings"] = {
            "device": str(resolve_device(None if args.device == "auto" else args.device)),
            "batch_size": args.batch_size, "languages": list(result["splits"]["val_in"]),
        }
    result["checkpoints"] = {}
    for split in splits:
        by_language = result["splits"][split]
        for name, path in paths.items():
            evaluation = evaluate_checkpoint(
                path, split=split, data_dir=args.data_dir, sdf_cache=args.sdf_cache,
                device=args.device, batch_size=args.batch_size, seed=args.seed,
                model_name=name, manifest_path=args.manifest, final=args.final,
                copy_supported_codepoints=_support(result, split),
            )
            if not diagnostic and "mandarin" not in evaluation["metrics"]:
                raise ValueError("selection requires a Mandarin head, use --diagnostic-only for other varieties")
            record = {"path": str(path), "sha256": evaluation["checkpoint_sha256"]}
            if result["checkpoints"].setdefault(name, record) != record:
                raise ValueError(f"checkpoint changed between splits for {name}")
            for language, metrics in evaluation["metrics"].items():
                rows = by_language.setdefault(language, {})
                if name in rows:
                    raise ValueError(f"duplicate comparison for {name}")
                reference = rows.get("marginal", {}).get("metrics")
                if diagnostic and reference is None:
                    raise ValueError(f"missing validation baseline for {split}/{language}")
                if reference is not None and any(reference[key] != metrics[key] for key in ("n", "primary_n")):
                    raise ValueError(f"baseline and reader support differ for {split}/{language}")
                rows[name] = {"metrics": metrics}
    if not args.final and not diagnostic:
        scores = _selection_scores(result)
        result["selection_results"] = scores
        result["selected_model"] = validate_validation_selection(scores)
    return result


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.diagnostic_only and not args.compare:
        parser.error("--diagnostic-only requires --compare")
    if sum(map(bool, (args.final, args.compare, args.checkpoint, args.select_only))) != 1:
        parser.error("choose one of --checkpoint, --compare, --select-only or --final")
    if args.select_only:
        result = select_from_file(args.select_only)
    elif args.final or args.compare:
        result = _comparison(args)
    else:
        baseline = None
        if args.baseline_results:
            baseline = json.loads(args.baseline_results.read_text(encoding="utf-8"))
            validate_split_hash(baseline, args.data_dir / "characters_v2.parquet")
        result = evaluate_checkpoint(
            args.checkpoint, split=args.split, data_dir=args.data_dir, sdf_cache=args.sdf_cache,
            device=args.device, batch_size=args.batch_size, seed=args.seed,
            model_name=args.model_name, manifest_path=args.manifest,
            copy_supported_codepoints=_support(baseline, args.split) if baseline is not None else None,
        )
        if baseline is not None:
            result["comparisons"] = _result_splits(baseline)[args.split]
    out = args.out or default_output_dir("runs") / ("final.json" if args.final else "validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({"output": str(out), "selected_model": result.get("selected_model")}))


if __name__ == "__main__":
    main()
