"""Held-out component-role contrast metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F


def component_contrast(features: torch.Tensor, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare same-phonetic and same-semantic neighbours within eligible families."""
    if features.ndim != 2 or features.shape[0] != len(rows):
        raise ValueError("features must have shape [len(rows), D]")
    if features.device.type != "cpu":
        raise ValueError("features must be CPU tensors")
    if not torch.isfinite(features).all():
        raise ValueError("features must be finite")

    # Keep a cluster only when its eligible rows agree on both component roles.
    grouped: dict[int, list[int]] = defaultdict(list)
    pairs: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for index, row in enumerate(rows):
        phonetic, semantic, family = row.get("mmah_phonetic"), row.get("mmah_semantic"), row.get("family_key")
        if row.get("mmah_type") == "pictophonetic" and phonetic and semantic and family == f"mmah:{phonetic}":
            cluster = int(row["variant_cluster_id"])
            grouped[cluster].append(index)
            pairs[cluster].add((str(phonetic), str(semantic)))

    representatives: dict[int, tuple[str, str, str, int]] = {}
    for cluster, indexes in grouped.items():
        if len(pairs[cluster]) != 1:
            continue
        index = min(indexes, key=lambda i: int(rows[i]["codepoint"]))
        phonetic, semantic = next(iter(pairs[cluster]))
        representatives[cluster] = (phonetic, semantic, str(rows[index]["family_key"]), index)

    vectors = F.normalize(features.float(), dim=1)
    family_rates: dict[str, list[float]] = defaultdict(list)
    predictions: list[dict[str, Any]] = []
    anchor_rates: list[float] = []
    wins_total = 0.0
    triplets = anchors = 0
    for cluster in sorted(representatives):
        phonetic, semantic, family, index = representatives[cluster]
        ps = [c for c, (p, s, _, _) in representatives.items() if c != cluster and p == phonetic and s != semantic]
        ns = [c for c, (p, s, _, _) in representatives.items() if c != cluster and s == semantic and p != phonetic]
        if not ps or not ns:
            continue
        outcomes = []
        for p_cluster in ps:
            p_index = representatives[p_cluster][3]
            q_p = float(vectors[index] @ vectors[p_index])
            for n_cluster in ns:
                n_index = representatives[n_cluster][3]
                q_n = float(vectors[index] @ vectors[n_index])
                outcomes.append(1.0 if q_p > q_n else 0.0 if q_p < q_n else 0.5)
        rate = sum(outcomes) / len(outcomes)
        anchors += 1
        triplets += len(outcomes)
        wins_total += sum(outcomes)
        anchor_rates.append(rate)
        family_rates[family].append(rate)
        predictions.append({"cluster": cluster, "family": family, "win_rate": rate})

    macro_rates = [sum(values) / len(values) for values in family_rates.values()]
    return {
        "eligible_clusters": len(representatives),
        "anchors": anchors,
        "families": len(family_rates),
        "triplets": triplets,
        "win_rate": sum(anchor_rates) / anchors if anchors else None,
        "triplet_win_rate": wins_total / triplets if triplets else None,
        "macro_win_rate": sum(macro_rates) / len(macro_rates) if macro_rates else None,
        "predictions": predictions,
    }
