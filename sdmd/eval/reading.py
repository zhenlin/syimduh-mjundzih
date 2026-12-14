"""Reading accuracy, calibration and risk–coverage metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from sdmd.model.phonology_head import feature_marginals, normalised_entropy


def _topk(logits: Tensor, k: int) -> Tensor:
    # Stable descending sort makes equal scores resolve to inventory order.
    return torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :min(k, logits.shape[-1])]


def _valid_targets(targets: Tensor, has_label: Tensor, n_classes: int) -> tuple[Tensor, Tensor]:
    valid = targets >= 0
    if bool((targets[valid] >= n_classes).any()):
        raise ValueError("target index is outside the syllable inventory")
    labelled = has_label.bool()
    if bool((labelled & ~valid.any(dim=1)).any()):
        raise ValueError("labelled rows must have at least one target")
    return valid, labelled


def _hits(
    predictions: Tensor,
    targets: Tensor,
    valid: Tensor,
    supported: Tensor | None = None,
) -> Tensor:
    """Whether a prediction row matches any valid target index."""
    hits = ((predictions.unsqueeze(-1) == targets.unsqueeze(1)) & valid.unsqueeze(1)).any(dim=-1)
    if supported is not None:
        hits &= supported
    return hits


def _unique_target_mask(targets: Tensor, valid: Tensor) -> Tensor:
    """Mask padding and repeated readings while preserving the first occurrence."""
    width = targets.shape[1]
    positions = torch.arange(width, device=targets.device)
    earlier = positions[None, :] < positions[:, None]
    repeated = (
        (targets[:, :, None] == targets[:, None, :])
        & earlier[None, :, :]
        & valid[:, None, :]
    ).any(dim=-1)
    return valid & ~repeated


def _ece(confidence: Tensor, correct: Tensor, bins: int) -> float:
    if confidence.numel() == 0:
        return 0.0
    index = (confidence * bins).long().clamp(0, bins - 1)
    # The bin size cancels when weighting absolute calibration gaps.
    differences = confidence.new_zeros(bins).scatter_add_(0, index, confidence - correct.float())
    return float(differences.abs().sum() / confidence.numel())


def _risk_coverage(confidence: Tensor, correct: Tensor) -> dict[str, list[float]]:
    if confidence.numel() == 0:
        return {"coverage": [], "accuracy": []}
    order = confidence.argsort(descending=True)
    sorted_correct = correct[order].float()
    accuracy = sorted_correct.cumsum(0) / torch.arange(
        1, len(sorted_correct) + 1, device=confidence.device
    )
    coverage = torch.arange(1, len(sorted_correct) + 1, device=confidence.device) / len(sorted_correct)
    # A threshold can only retain all or none of a group of tied scores.
    scores = confidence[order]
    ends = torch.cat((scores[1:] != scores[:-1], scores.new_ones(1, dtype=torch.bool)))
    indices = ends.nonzero().flatten()
    if len(indices) > 101:
        indices = indices[torch.linspace(0, len(indices) - 1, 101, device=indices.device).round().long()]
    return {
        "threshold": scores[indices].cpu().tolist(),
        "coverage": coverage[indices].cpu().tolist(),
        "accuracy": accuracy[indices].cpu().tolist(),
    }


def _categorical_accuracy(
    logits: Tensor,
    targets: Tensor | None,
    mask: Tensor | None,
) -> float | None:
    if targets is None:
        return None
    valid = targets >= 0
    if mask is not None:
        valid &= mask.bool()
    if not valid.any():
        return None
    return float((logits[valid].argmax(-1) == targets[valid]).float().mean())


@torch.no_grad()
def reading_metrics(
    logits: Tensor,
    targets: Tensor,
    primary_targets: Tensor,
    has_label: Tensor,
    feature_table: Tensor,
    feature_names: Sequence[str],
    *,
    topk: int = 5,
    ece_bins: int = 15,
    readability_threshold: float | None = None,
    radical_logits: Tensor | None = None,
    radical_targets: Tensor | None = None,
    radical_mask: Tensor | None = None,
    semantic_logits: Tensor | None = None,
    semantic_targets: Tensor | None = None,
    semantic_mask: Tensor | None = None,
) -> dict[str, object]:
    """Compute specification §4.4 metrics for one variety and one split.

    Multi-reading correctness treats any attested reading as valid; primary
    metrics use the separately supplied primary index. Feature metrics (onset,
    rime and tone) treat a feature value from any attested reading as correct.
    """
    if logits.ndim != 2 or targets.ndim != 2 or targets.shape[0] != logits.shape[0]:
        raise ValueError("logits and targets must have shapes (B,K) and (B,R)")
    if primary_targets.shape != (logits.shape[0],):
        raise ValueError("primary_targets must have shape (B,)")
    if has_label.shape != (logits.shape[0],):
        raise ValueError("has_label must have shape (B,)")
    if feature_table.ndim != 2 or feature_table.shape[1] != len(feature_names):
        raise ValueError("feature_table and feature_names have inconsistent shapes")
    if feature_table.shape[0] != logits.shape[1]:
        raise ValueError("feature_table must have one row per logit")
    if topk < 1 or ece_bins < 1:
        raise ValueError("topk and ece_bins must be positive")
    if readability_threshold is not None and (
        isinstance(readability_threshold, bool)
        or not isinstance(readability_threshold, (int, float))
        or not 0 <= readability_threshold <= 1
    ):
        raise ValueError("readability_threshold must be a finite number in [0, 1]")
    if readability_threshold is not None and topk != 5:
        raise ValueError("readability_threshold requires topk=5")

    device = logits.device
    targets = targets.to(device=device, dtype=torch.long)
    primary_targets = primary_targets.to(device=device, dtype=torch.long)
    labelled = has_label.to(device=device, dtype=torch.bool)
    valid, labelled = _valid_targets(targets, labelled, logits.shape[1])
    primary_valid = labelled & (primary_targets >= 0)
    top = _topk(logits, topk)
    finite_rows = torch.isfinite(logits).any(dim=1)
    safe_logits = logits.float().clone()
    safe_logits[~finite_rows] = 0.0
    probs = F.softmax(safe_logits, dim=-1)
    probs[~finite_rows] = 0.0
    top_supported = torch.isfinite(logits.gather(1, top))
    top1_hits = _hits(top[:, :1], targets, valid, top_supported[:, :1])[:, 0]
    topk_hits = _hits(top, targets, valid, top_supported).any(dim=1)
    topk_mass = probs.gather(1, top).sum(dim=1)
    primary_top1 = (top[:, 0] == primary_targets) & top_supported[:, 0]
    primary_topk = ((top == primary_targets[:, None]) & top_supported).any(dim=1)

    result: dict[str, object] = {
        "n": int(labelled.sum()),
        "primary_n": int(primary_valid.sum()),
        "primary_top1": float(primary_top1[primary_valid].float().mean()) if primary_valid.any() else None,
        f"primary_top{topk}": float(primary_topk[primary_valid].float().mean()) if primary_valid.any() else None,
        "any_attested_top1": float(top1_hits[labelled].float().mean()) if labelled.any() else None,
        f"any_attested_top{topk}": float(topk_hits[labelled].float().mean()) if labelled.any() else None,
        f"set_recall_at_{topk}": None,
    }
    if readability_threshold is not None:
        retained = labelled & (topk_mass >= readability_threshold)
        retained_n = int(retained.sum())
        labelled_n = int(labelled.sum())
        hits = int(topk_hits[retained].sum())
        result["readability"] = {
            "threshold": float(readability_threshold),
            "n": retained_n,
            "coverage": retained_n / labelled_n if labelled_n else None,
            "any_attested_top5": hits / retained_n if retained_n else None,
            "hits": hits,
        }
    if labelled.any():
        unique_valid = _unique_target_mask(targets, valid)
        intersect = _hits(top, targets, unique_valid, top_supported).sum(dim=1).float()
        target_count = unique_valid.sum(dim=1).clamp_min(1)
        result[f"set_recall_at_{topk}"] = float((intersect[labelled] / target_count[labelled]).mean())

    feature_table = feature_table.to(device=device, dtype=torch.long)
    rime_probs = None
    labelled_targets = targets[labelled]
    labelled_valid = valid[labelled]
    feature_metrics: dict[str, float | None] = {}
    for feature in ("initial_idx", "rime_idx", "rhyme_group_idx", "tone_idx"):
        if feature not in feature_names:
            continue
        column = feature_names.index(feature)
        values = feature_table[:, column]
        cardinality = int(values.max()) + 1 if values.numel() else 0
        if cardinality == 0:
            feature_metrics[feature.removesuffix("_idx")] = None
            continue
        mass = feature_marginals(probs, values, cardinality)
        if feature == "rime_idx" or (feature == "rhyme_group_idx" and rime_probs is None):
            rime_probs = mass
        predicted_feature = mass.argmax(dim=1)
        target_features = feature_table[labelled_targets.clamp_min(0), column]
        any_feature = (
            (predicted_feature[labelled, None] == target_features) & labelled_valid
        ).any(dim=1)
        feature_metrics[feature.removesuffix("_idx")] = (
            float(any_feature.float().mean()) if any_feature.numel() else None
        )
    result["feature_top1"] = feature_metrics

    if labelled.any():
        confidence = probs[labelled].max(dim=1).values
        correctness = top1_hits[labelled]
        result["expected_calibration_error"] = _ece(confidence, correctness, ece_bins)
        result[f"risk_coverage_top{topk}_mass"] = _risk_coverage(topk_mass[labelled], topk_hits[labelled])
        if rime_probs is not None:
            entropy = normalised_entropy(rime_probs)
            result["normalised_rime_entropy"] = float(entropy[labelled].mean())
            curve = _risk_coverage(-entropy[labelled], topk_hits[labelled])
            curve["threshold"] = [-value for value in curve["threshold"]]
            result["risk_coverage_rime_entropy"] = curve
        else:
            result["normalised_rime_entropy"] = None
            result["risk_coverage_rime_entropy"] = {"coverage": [], "accuracy": []}
    else:
        result["expected_calibration_error"] = None
        result[f"risk_coverage_top{topk}_mass"] = {"coverage": [], "accuracy": []}
        result["normalised_rime_entropy"] = None
        result["risk_coverage_rime_entropy"] = {"coverage": [], "accuracy": []}

    if radical_logits is not None:
        result["indexing_radical_accuracy"] = _categorical_accuracy(
            radical_logits, radical_targets, radical_mask
        )
    if semantic_logits is not None:
        result["semantic_component_accuracy"] = _categorical_accuracy(
            semantic_logits, semantic_targets, semantic_mask
        )
    return result


def evaluate_splits(
    split_batches: Mapping[str, Mapping[str, Tensor]],
    feature_table: Tensor,
    feature_names: Sequence[str],
    *,
    topk: int = 5,
) -> dict[str, dict[str, object]]:
    """Evaluate named splits from mappings containing the reading tensors."""
    results = {}
    for split, batch in split_batches.items():
        results[split] = reading_metrics(
            batch["logits"],
            batch["targets"],
            batch["primary_targets"],
            batch["has_label"],
            feature_table,
            feature_names,
            topk=topk,
            radical_logits=batch.get("radical_logits"),
            radical_targets=batch.get("radical_targets"),
            radical_mask=batch.get("radical_mask"),
            semantic_logits=batch.get("semantic_logits"),
            semantic_targets=batch.get("semantic_targets"),
            semantic_mask=batch.get("semantic_mask"),
        )
    return results
