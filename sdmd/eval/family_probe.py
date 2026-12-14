"""Family-level retrieval probes with no access to project data."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any

import torch
import torch.nn.functional as F


def _source(family: str) -> str:
    return family.split(":", 1)[0]


def family_scores(logits: torch.Tensor, rows: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> dict[str, Any]:
    """Score family logits, with row and cluster-macro summaries."""
    if logits.ndim != 2 or logits.shape != (len(rows), len(classes)):
        raise ValueError("logits must have shape [len(rows), len(classes)]")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite")
    if len(set(classes)) != len(classes):
        raise ValueError("classes must be distinct family keys")
    keys = set(classes)
    ranks = logits.argsort(dim=1, descending=True, stable=True)[:, :5].tolist()
    groups: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    predictions = []
    row_hits = []
    for i, row in enumerate(rows):
        family = row.get("family_key")
        if family not in keys:
            raise ValueError(f"unknown target family: {family!r}")
        ordered = [classes[j] for j in ranks[i]]
        predictions.append(ordered)
        one = float(ordered[0] == family) if ordered else 0.0
        five = float(family in ordered)
        row_hits.append((one, five))
        groups[str(family)][int(row["variant_cluster_id"])].append((one, five))

    def summary(selected: list[tuple[float, float]], keyed: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if not selected:
            return {"n": 0, "top1": None, "top5": None, "macro_top1": None, "macro_top5": None}
        fam_values = []
        for family, clusters in (keyed or {}).items():
            per_cluster = [(sum(x[0] for x in values) / len(values), sum(x[1] for x in values) / len(values))
                           for values in clusters.values()]
            fam_values.append((sum(x[0] for x in per_cluster) / len(per_cluster),
                               sum(x[1] for x in per_cluster) / len(per_cluster)))
        return {
            "n": len(selected),
            "top1": sum(x[0] for x in selected) / len(selected),
            "top5": sum(x[1] for x in selected) / len(selected),
            "macro_top1": sum(x[0] for x in fam_values) / len(fam_values) if fam_values else None,
            "macro_top5": sum(x[1] for x in fam_values) / len(fam_values) if fam_values else None,
        }

    result = summary(row_hits, groups)
    result["clusters"] = len({int(r["variant_cluster_id"]) for r in rows})
    result["families"] = len(groups)
    by_source: dict[str, Any] = {}
    for source in sorted({_source(f) for f in groups}):
        subgroups = {f: groups[f] for f in groups if _source(f) == source}
        selected = [hit for family in subgroups.values() for values in family.values() for hit in values]
        by_source[source] = summary(selected, subgroups)
    result["by_source"] = by_source
    result["predictions"] = predictions
    return result


def _cluster_vectors(features: torch.Tensor, rows: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[str], torch.Tensor]:
    if features.ndim != 2 or features.shape[0] != len(rows):
        raise ValueError("features must have shape [len(rows), D]")
    if not torch.isfinite(features).all():
        raise ValueError("features must be finite")
    unit = F.normalize(features.float(), dim=1)
    grouped: dict[int, list[int]] = defaultdict(list)
    families: dict[int, str] = {}
    for i, row in enumerate(rows):
        cluster = int(row["variant_cluster_id"])
        family = str(row["family_key"])
        if cluster in families and families[cluster] != family:
            raise ValueError("a variant cluster has inconsistent family keys")
        families[cluster] = family
        grouped[cluster].append(i)
    ids = sorted(grouped)
    vectors = [F.normalize(unit[grouped[c]].mean(0), dim=0) for c in ids]
    return ids, [families[c] for c in ids], torch.stack(vectors) if vectors else unit.new_empty((0, features.shape[1]))


def prototype_logits(train_features: torch.Tensor, train_rows: Sequence[Mapping[str, Any]],
                     query_features: torch.Tensor, classes: Sequence[str], *, nearest: bool = False) -> torch.Tensor:
    """Cosine scores from training variant-cluster vectors to family keys."""
    if train_features.ndim != 2 or query_features.ndim != 2 or train_features.shape[1] != query_features.shape[1]:
        raise ValueError("training and query features must be [N, D] with matching D")
    if len(train_features) != len(train_rows):
        raise ValueError("train_features and train_rows must have matching lengths")
    if not torch.isfinite(query_features).all():
        raise ValueError("query_features must be finite")
    if len(set(classes)) != len(classes):
        raise ValueError("classes must be distinct family keys")
    _, families, vectors = _cluster_vectors(train_features, train_rows)
    query = F.normalize(query_features.float(), dim=1)
    if set(families) != set(classes):
        raise ValueError("classes must match the training families")
    index = {key: i for i, key in enumerate(classes)}
    indices = torch.tensor([index[f] for f in families], device=query.device, dtype=torch.long)
    if nearest:
        scores = query @ vectors.T
        output = query.new_full((len(query), len(classes)), float("-inf"))
        output.scatter_reduce_(1, indices.expand_as(scores), scores, reduce="amax")
    else:
        sums = vectors.new_zeros((len(classes), vectors.shape[1]))
        sums.index_add_(0, indices, vectors)
        output = query @ F.normalize(sums, dim=1).T
    return output.cpu()


def unseen_retrieval(features: torch.Tensor, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Retrieve another held-out variant cluster from the same family."""
    ids, families, vectors = _cluster_vectors(features, rows)
    n = len(ids)
    counts: dict[str, int] = defaultdict(int)
    for family in families:
        counts[family] += 1
    family_hits: dict[str, list[tuple[float, float]]] = defaultdict(list)
    source_hits: dict[str, list[tuple[float, float]]] = defaultdict(list)
    predictions = []
    eligible = 0
    rr_values: list[float] = []
    chances: list[tuple[float, float]] = []
    similarities = (vectors @ vectors.T).fill_diagonal_(float("-inf"))
    orders = similarities.argsort(dim=1, descending=True, stable=True).tolist()
    for i, (cluster, family) in enumerate(zip(ids, families)):
        order = orders[i][:-1]
        match_ranks = [rank for rank, j in enumerate(order, 1) if families[j] == family]
        supported = bool(match_ranks)
        rank = match_ranks[0] if supported else None
        top1, top5 = float(rank == 1), float(rank is not None and rank <= 5)
        if supported:
            eligible += 1
            family_hits[family].append((top1, top5))
            source_hits[_source(family)].append((top1, top5))
            rr_values.append(1.0 / rank)
            m = n - 1
            s = counts[family] - 1
            chances.append((s / m, 1.0 - comb(m - s, min(5, m)) / comb(m, min(5, m))))
        predictions.append({"cluster": cluster, "family": family, "rank": rank,
                            "neighbours": [ids[j] for j in order[:5]]})
    macro_values = [(sum(v[0] for v in values) / len(values), sum(v[1] for v in values) / len(values))
                    for values in family_hits.values()]
    by_source = {}
    for source, values in sorted(source_hits.items()):
        source_fams = [v for f, v in family_hits.items() if _source(f) == source]
        by_source[source] = {
            "n_clusters": sum(len(v) for v in source_fams),
            "top1": sum(x[0] for x in values) / len(values), "top5": sum(x[1] for x in values) / len(values),
            "macro_top1": sum(sum(x[0] for x in v) / len(v) for v in source_fams) / len(source_fams),
            "macro_top5": sum(sum(x[1] for x in v) / len(v) for v in source_fams) / len(source_fams),
        }
    return {
        "n_clusters": n, "families": len(counts), "eligible": eligible,
        "top1": sum(x[0] for v in family_hits.values() for x in v) / eligible if eligible else None,
        "top5": sum(x[1] for v in family_hits.values() for x in v) / eligible if eligible else None,
        "macro_top1": sum(x[0] for x in macro_values) / len(macro_values) if macro_values else None,
        "macro_top5": sum(x[1] for x in macro_values) / len(macro_values) if macro_values else None,
        "mrr": sum(rr_values) / len(rr_values) if rr_values else None,
        "chance_top1": sum(x[0] for x in chances) / len(chances) if chances else None,
        "chance_top5": sum(x[1] for x in chances) / len(chances) if chances else None,
        "by_source": by_source, "predictions": predictions,
    }
