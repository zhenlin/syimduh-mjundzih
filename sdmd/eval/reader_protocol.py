"""Frozen split and checkpoint guards for reader evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from sdmd.eval.selection import select_reader
from sdmd.eval.reading import reading_metrics

TEST_SPLITS = frozenset({"test_in", "test_ood", "test_untagged", "test_strict"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_frozen_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read frozen reader manifest {path}: {error}") from error
    return validate_frozen_manifest(manifest)


def validate_frozen_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Use the same selection and schema checks before freezing and before scoring."""
    if not isinstance(manifest, dict):
        raise ValueError("frozen reader manifest must be a JSON object")
    required = {
        "split_sha256", "selection_results", "selected_model", "checkpoints",
        "baselines", "locked_thresholds", "inference_settings",
    }
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"frozen reader manifest is missing: {', '.join(sorted(missing))}")
    if not isinstance(manifest["split_sha256"], str) or len(manifest["split_sha256"]) != 64:
        raise ValueError("manifest split_sha256 must be a SHA-256 hex digest")
    try:
        bytes.fromhex(manifest["split_sha256"])
    except ValueError as error:
        raise ValueError("manifest split_sha256 must be a SHA-256 hex digest") from error
    selected = select_reader(manifest["selection_results"])
    if selected is None or manifest["selected_model"] != selected:
        raise ValueError("manifest selected_model does not match validation-only selection")
    checkpoints = manifest["checkpoints"]
    if not isinstance(checkpoints, dict) or selected not in checkpoints:
        raise ValueError("manifest checkpoints must include the selected model")
    if not isinstance(manifest["baselines"], dict) or not {
        "marginal", "family", "neighbour", "phonetic_copy"
    } <= set(manifest["baselines"]):
        raise ValueError("manifest baselines must explicitly include marginal, family, neighbour and phonetic_copy")
    if not isinstance(manifest["locked_thresholds"], dict) or not manifest["locked_thresholds"]:
        raise ValueError("manifest must record non-empty locked_thresholds")
    top5_mass = manifest["locked_thresholds"].get("top5_mass")
    if top5_mass is not None and (
        isinstance(top5_mass, bool)
        or not isinstance(top5_mass, (int, float))
        or not 0 <= top5_mass <= 1
    ):
        raise ValueError("manifest locked_thresholds.top5_mass must be a finite number in [0, 1]")
    if not isinstance(manifest["inference_settings"], dict) or not {"device", "batch_size"} <= set(manifest["inference_settings"]):
        raise ValueError("manifest must record non-empty inference_settings")
    settings = manifest["inference_settings"]
    if not isinstance(settings["device"], str) or type(settings["batch_size"]) is not int or settings["batch_size"] < 1:
        raise ValueError("invalid inference device or batch size")
    validation_models = set(manifest["selection_results"]["val_in"])
    if set(checkpoints) - validation_models:
        raise ValueError("every locked checkpoint must be named in validation selection results")
    for name, record in checkpoints.items():
        if not isinstance(name, str) or not isinstance(record, dict):
            raise ValueError("manifest checkpoint entries must be named objects")
        if not isinstance(record.get("path"), str) or not isinstance(record.get("sha256"), str):
            raise ValueError(f"manifest checkpoint {name!r} needs path and sha256")
        try:
            if len(record["sha256"]) != 64:
                raise ValueError
            bytes.fromhex(record["sha256"])
        except ValueError as error:
            raise ValueError(f"manifest checkpoint {name!r} has an invalid SHA-256") from error
    return manifest


def validate_split_hash(manifest: dict[str, Any], split_table: Path) -> str:
    actual = sha256_file(split_table)
    if actual != manifest["split_sha256"]:
        raise ValueError("split table SHA-256 does not match the frozen manifest")
    return actual


def validate_final_checkpoint(
    manifest: dict[str, Any], *, model_name: str, checkpoint: Path, split_table: Path
) -> str:
    record = manifest["checkpoints"].get(model_name)
    if record is None:
        raise ValueError(f"manifest has no locked comparison checkpoint for {model_name!r}")
    actual_checkpoint = sha256_file(checkpoint)
    if checkpoint.resolve() != Path(record["path"]).resolve():
        raise ValueError("checkpoint path does not match the frozen manifest")
    if actual_checkpoint != record["sha256"]:
        raise ValueError("checkpoint SHA-256 does not match the frozen manifest")
    return validate_split_hash(manifest, split_table)


def validate_validation_selection(results: dict[str, Any]) -> str | None:
    """Reject test metrics and apply the canonical validation-only selector."""
    return select_reader(results)


def validate_reader_data(state, iterator):
    """Check the meaning of every classifier index before restoring weights."""
    if state.get("split_sha256") != iterator.split_sha256:
        raise ValueError("checkpoint split hash does not match current dataset")
    for language, current in iterator.inventories.items():
        saved = state.get("inventories", {}).get(language)
        if (saved is None or tuple(saved["syllables"]) != current.syllables
                or tuple(saved["feature_names"]) != current.feature_names
                or tuple(saved["feature_cardinalities"]) != current.feature_cardinalities
                or not torch.equal(saved["feature_table"].cpu(), current.feature_table.cpu())):
            raise ValueError(f"checkpoint inventory for {language} does not match current data")
    if state.get("semantic_vocab") != iterator.semantic_vocab:
        raise ValueError("checkpoint semantic vocabulary does not match current data")


@torch.inference_mode()
def evaluate_reader_batches(
    model: torch.nn.Module,
    iterator,
    inventories,
    languages,
    *,
    epoch: int = 0,
    copy_supported_codepoints: dict[str, set[int]] | set[int] | None = None,
    structured: bool = False,
    readability_threshold: float | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Use identical labelled-row metrics in training and standalone evaluation."""
    collected: dict[str, list[torch.Tensor]] = {}
    model.eval()
    device = next(model.parameters()).device
    for batch in iterator.batches(epoch=epoch):
        context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
        with context:
            output = model(batch.sdf.to(memory_format=torch.channels_last))
        collected.setdefault("codepoint", []).append(batch.codepoint.cpu())
        for language in languages:
            target_field = {"mandarin": "mandarin", "cantonese": "cantonese", "middle_chinese": "mc"}[language]
            for suffix, value in (
                ("logits", output.logits[language].float()),
                ("targets", getattr(batch, target_field + "_targets")),
                ("mask", getattr(batch, target_field + "_mask")),
            ):
                collected.setdefault(f"{language}.{suffix}", []).append(value.cpu())
            if language == "mandarin":
                collected.setdefault("primary", []).append(batch.mandarin_primary.cpu())
        if structured:
            if output.attn_maps is not None and batch.loc_targets is not None:
                predicted = output.attn_maps[:, :2].float().clamp(1e-6, 1 - 1e-6)
                error = torch.nn.functional.binary_cross_entropy(
                    predicted, batch.loc_targets.float(), reduction="none",
                ).mean(dim=(-1, -2))
                collected.setdefault("loc.error", []).append(error.cpu())
                collected.setdefault("loc.mask", []).append(batch.loc_mask.cpu())
            for task in ("radical", "semantic"):
                if task not in output.logits:
                    continue
                collected.setdefault(task + ".logits", []).append(output.logits[task].float().cpu())
                target_field = "radical_idx" if task == "radical" else "semantic_idx"
                mask_field = "radical_mask" if task == "radical" else "semantic_mask"
                collected.setdefault(task + ".targets", []).append(getattr(batch, target_field).cpu())
                collected.setdefault(task + ".mask", []).append(getattr(batch, mask_field).cpu())

    codepoints = torch.cat(collected["codepoint"]) if collected else torch.empty(0, dtype=torch.long)
    results: dict[str, Any] = {}
    for language in languages:
        inventory = inventories[language]
        if collected.get(language + ".logits"):
            logits = torch.cat(collected[language + ".logits"])
            targets_list = collected[language + ".targets"]
            max_width = max(target.shape[1] for target in targets_list)
            targets = torch.cat([
                torch.nn.functional.pad(target, (0, max_width - target.shape[1]), value=-1)
                for target in targets_list
            ])
            has_label = torch.cat(collected[language + ".mask"])
            primary = torch.cat(collected["primary"]) if language == "mandarin" else torch.full((len(logits),), -1)
        else:
            logits = torch.empty((0, len(inventory.syllables)))
            targets = torch.empty((0, 0), dtype=torch.long)
            has_label = torch.empty((0,), dtype=torch.bool)
            primary = torch.empty((0,), dtype=torch.long)
        extras = {}
        if language == "mandarin":
            for task in ("radical", "semantic"):
                if task + ".logits" in collected:
                    extras[f"{task}_logits"] = torch.cat(collected[task + ".logits"])
                    extras[f"{task}_targets"] = torch.cat(collected[task + ".targets"])
                    extras[f"{task}_mask"] = torch.cat(collected[task + ".mask"])
        metric = reading_metrics(
            logits, targets, primary, has_label, inventory.feature_table.cpu(),
            inventory.feature_names,
            readability_threshold=readability_threshold if language == "mandarin" else None,
            **extras,
        )
        if language == "mandarin" and "loc.error" in collected:
            errors = torch.cat(collected["loc.error"])
            masks = torch.cat(collected["loc.mask"])
            metric["localisation"] = {}
            for i, role in enumerate(("semantic", "phonetic")):
                values = errors[masks[:, i], i]
                metric["localisation"][role] = {
                    "n": len(values), "bce": float(values.mean()) if len(values) else None,
                }
        support = copy_supported_codepoints
        if isinstance(support, dict):
            support = support.get(language)
        if support is not None:
            supported = torch.isin(codepoints, torch.tensor(sorted(support), dtype=torch.long)) & has_label
            subgroup_extras = {key: value[supported] for key, value in extras.items()}
            metric["phonetic_copy_supported"] = reading_metrics(
                logits[supported], targets[supported], primary[supported], has_label[supported],
                inventory.feature_table.cpu(), inventory.feature_names, **subgroup_extras,
            )
        results[language] = metric
    return results, codepoints.tolist()
