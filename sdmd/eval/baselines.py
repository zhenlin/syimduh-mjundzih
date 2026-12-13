"""Reading baselines evaluated on the frozen character table."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from sdmd.eval.reading import reading_metrics

BASELINE_NAMES = ("marginal", "family", "neighbour", "phonetic_copy")


def _targets(row: Mapping[str, Any], language: str) -> list[int]:
    field = {"mandarin": "mandarin_syll_idxs", "cantonese": "cantonese_syll_idxs",
             "middle_chinese": "mc_syll_idxs"}[language]
    return [int(x) for x in (row.get(field) or [])]


def _frequency(rows: Sequence[Mapping[str, Any]], language: str, size: int) -> torch.Tensor:
    counts = torch.zeros(size, dtype=torch.float32)
    for row in rows:
        for idx in set(_targets(row, language)):
            counts[idx] += 1
    return counts


def _scores(train, rows, language, size, kind, masks=None, device="cpu"):
    marginal = _frequency(train, language, size)
    scores = marginal[None, :].expand(len(rows), -1).clone()
    if kind == "family":
        family_counts: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(size))
        seen = set()
        for row in train:
            family = row.get("family_key")
            if family:
                for idx in set(_targets(row, language)):
                    vote = (family, row["variant_cluster_id"], idx)
                    if vote not in seen:
                        family_counts[family][idx] += 1
                        seen.add(vote)
        for i, row in enumerate(rows):
            value = family_counts.get(str(row.get("family_key"))) if row.get("family_key") else None
            if value is not None and value.sum() > 0:
                scores[i] = value
    elif kind == "phonetic_copy":
        by_char = {chr(row["codepoint"]): row for row in train if _targets(row, language)}
        scores.zero_()
        for i, row in enumerate(rows):
            source = by_char.get(row.get("mmah_phonetic"))
            if source is not None:
                ids = _targets(source, language)
                scores[i, ids] = marginal[ids]
    elif kind == "neighbour" and rows:
        train = [row for row in train if _targets(row, language)]
        if not train:
            return torch.full_like(scores, float("-inf"))
        train = sorted(train, key=lambda row: int(row["codepoint"]))
        train_ids = torch.tensor([int(row["glyph_cache_idx"]) for row in train], device=device)
        query_ids = torch.tensor([int(row["glyph_cache_idx"]) for row in rows], device=device)
        masks = F.avg_pool2d(masks.float(), 2).gt(.5).to(device)
        flattened = masks[:, 0].reshape(len(masks), 4096).float()
        train_masks = flattened[train_ids]
        train_sums = train_masks.sum(1)
        query_masks = flattened[query_ids]
        for q0 in range(0, len(rows), 128):
            q = query_masks[q0:q0 + 128]
            padded = F.pad(q.reshape(-1, 64, 64), (2, 2, 2, 2))
            best = torch.zeros((len(q), len(train)), dtype=torch.float32, device=device)
            for y in range(5):
                for x in range(5):
                    moved = padded[:, y:y + 64, x:x + 64].flatten(1)
                    intersection = moved @ train_masks.T
                    union = moved.sum(1, keepdim=True) + train_sums[None] - intersection
                    best = torch.maximum(best, intersection / union.clamp_min(1))
            nearest = best.argmax(1).tolist()
            for offset, train_pos in enumerate(nearest):
                row_index = q0 + offset
                best_row = train[train_pos]
                ids = _targets(best_row, language)
                scores[row_index].zero_()
                scores[row_index, ids] = marginal[ids]
    # Log frequencies give the empirical distribution under softmax and
    # leave unattested readings at -inf even when fewer than five remain.
    return scores.log()


def evaluate_baselines(*, records, cache, inventories, splits: Sequence[str], split_sha256: str,
                       languages: Sequence[str] = ("mandarin",), device="cpu") -> dict[str, Any]:
    """Evaluate marginal, family, neighbour and phonetic-copy baselines."""
    device = torch.device(device)
    masks = cache > 0 if isinstance(cache, torch.Tensor) else torch.from_numpy(np.greater(cache.array, 0))
    result: dict[str, Any] = {"split_sha256": split_sha256, "splits": {}, "phonetic_copy_supported_codepoints": {}}
    train = [r for r in records if r.get("split") == "train"]
    for split in splits:
        rows = [r for r in records if r.get("split") == split]
        if set(r["variant_cluster_id"] for r in train).intersection(r["variant_cluster_id"] for r in rows):
            raise ValueError("training and evaluation clusters overlap")
        by_language = {}
        result["phonetic_copy_supported_codepoints"][split] = {}
        for language in languages:
            inventory = inventories[language]
            size = len(inventory.syllables)
            width = max((len(_targets(r, language)) for r in rows), default=0)
            targets = torch.full((len(rows), width), -1, dtype=torch.long)
            primary = torch.full((len(rows),), -1, dtype=torch.long)
            for i, row in enumerate(rows):
                ids = _targets(row, language)
                if ids:
                    targets[i, :len(ids)] = torch.tensor(ids)
                if language == "mandarin":
                    primary[i] = int(row.get("mandarin_primary_idx", -1))
            labelled = targets.ge(0).any(1)
            copy_scores = _scores(train, rows, language, size, "phonetic_copy")
            supported = torch.isfinite(copy_scores).any(1)
            result["phonetic_copy_supported_codepoints"][split][language] = [
                row["codepoint"] for row, keep in zip(rows, supported.tolist()) if keep
            ]
            subgroup = labelled & supported

            def measure(scores, mask):
                # Exclude abstentions before softmax. No predictions means
                # zero support and null accuracy, including empty splits.
                return reading_metrics(
                    scores[mask], targets[mask], primary[mask], labelled[mask],
                    inventory.feature_table, inventory.feature_names,
                )

            models = {}
            for kind in BASELINE_NAMES:
                scores = copy_scores if kind == "phonetic_copy" else _scores(
                    train, rows, language, size, kind, masks=masks, device=device,
                )
                available = torch.isfinite(scores).any(1)
                observed = labelled & available
                matched = subgroup & available
                models[kind] = {
                    "metrics": measure(scores, observed),
                    "coverage": float(observed.sum() / labelled.sum()) if labelled.any() else None,
                    "labelled_n": int(labelled.sum()),
                    "phonetic_copy_supported": {"n": int(matched.sum()), "metrics": measure(scores, matched)},
                }
            by_language[language] = models
        result["splits"][split] = by_language
    return result
