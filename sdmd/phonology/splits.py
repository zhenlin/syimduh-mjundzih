"""Variant clusters, phonetic-family tags and leakage-aware dataset splits."""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from sdmd.ids.parser import canonical_codepoints
from sdmd.model.device import DEFAULT_SEED

VARIANT_FIELDS = (
    "kSimplifiedVariant",
    "kTraditionalVariant",
    "kZVariant",
    "kSemanticVariant",
    "kSpecializedSemanticVariant",
)
FAMILY_SOURCE_ORDER = ("mmah", "kPhon", "kGSR", "kFenn")


def _values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(value.split())
    return tuple(str(item) for item in value)


def _parse_variant_codepoint(token: str) -> int | None:
    try:
        return int(token.split("<", 1)[0][2:], 16)
    except (ValueError, IndexError):
        return None


def variant_clusters(unihan: Mapping[int, Mapping[str, Any]], population: Iterable[int]) -> dict[int, int]:
    """Return codepoint → minimum-codepoint variant-cluster representative.

    Edges are undirected and include the five variant properties in §2.5.
    References outside ``population`` do not add graph vertices.
    """
    members = set(population)
    parent = {cp: cp for cp in members}

    def find(cp: int) -> int:
        while parent[cp] != cp:
            parent[cp] = parent[parent[cp]]
            cp = parent[cp]
        return cp

    def union(left: int, right: int) -> None:
        if left not in parent or right not in parent:
            return
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for cp in members:
        entry = unihan.get(cp, {})
        for field in VARIANT_FIELDS:
            for token in _values(entry.get(field)):
                target = _parse_variant_codepoint(token)
                if target is not None:
                    union(cp, target)
    return {cp: find(cp) for cp in members}


def _family_tags(entry: Mapping[str, Any], mm_phonetic: str | None = None) -> set[str]:
    tags: set[str] = set()
    if mm_phonetic:
        tags.add(f"mmah:{mm_phonetic}")
    for raw in _values(entry.get("kPhonetic")):
        match = re.match(r"^(\d+)", raw)
        if match:
            tags.add(f"kPhon:{match.group(1)}")
    for raw in _values(entry.get("kGSR")):
        if len(raw) >= 4:
            tags.add(f"kGSR:{raw[:4]}")
    for raw in _values(entry.get("kFenn")):
        match = re.match(r"^(\d+)", raw)
        if match and match.group(1) != "0":
            tags.add(f"kFenn:{match.group(1)}")
    return tags


def _tag_source(tag: str) -> str:
    return tag.split(":", 1)[0]


def _primary_key(
    cluster_members: list[int], tags_by_codepoint: Mapping[int, set[str]], cluster_id: int
) -> str:
    candidates = [
        (_tag_source(tag), cp, tag)
        for cp in cluster_members
        for tag in tags_by_codepoint[cp]
    ]
    for source in FAMILY_SOURCE_ORDER:
        choices = [candidate for candidate in candidates if candidate[0] == source]
        if choices:
            return min(choices, key=lambda item: (item[1], item[2]))[2]
    return f"none:{cluster_id}"


@dataclass(frozen=True)
class ClusterFamily:
    cluster_id: int
    codepoints: tuple[int, ...]
    family_key: str
    family_tags: frozenset[str]
    mm_phonetics: frozenset[str]
    ids_components: frozenset[int]
    quarantine_components: frozenset[int]


@dataclass(frozen=True)
class SplitResult:
    variant_cluster_ids: Mapping[int, int]
    clusters: Mapping[int, ClusterFamily]
    assignments: Mapping[int, str]
    residual_ids_overlap: tuple[int, ...]
    quarantine_summary: dict[str, Any]


def _read_pilot(path: Path | None) -> set[int]:
    if path is None or not path.exists():
        return set()
    result = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if not token or token.startswith("#"):
            continue
        result.add(int(token[2:], 16) if token.upper().startswith("U+") else int(token, 16))
    return result


def _read_audited(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _fraction_count(population_size: int, fraction: float, rng: random.Random) -> int:
    if population_size <= 0:
        return 0
    expected = population_size * fraction
    count = int(expected)
    if rng.random() < expected - count:
        count += 1
    return count


def _quarantine_components(
    members: Iterable[int],
    direct_by_cp: Mapping[int, set[int]],
    semantic_by_cp: Mapping[int, str],
    representatives: Mapping[int, int],
) -> frozenset[int]:
    """Union the direct components of a cluster's members, minus each member's semantic.

    A component that Make Me a Hanzi names as a member's own semantic never
    triggers the IDS rule for that member. Positional allographs are exempt
    together with their base, because the semantic is canonicalised in full.
    """
    result: set[int] = set()
    for cp in members:
        direct = set(direct_by_cp.get(cp, ()))
        semantic = semantic_by_cp.get(cp)
        if semantic is not None:
            direct -= canonical_codepoints(semantic, representatives)
        result |= direct
    return frozenset(result)


def _within_count(size: int, rng: random.Random) -> int:
    """Compute the §2.5 held-out count from the clusters left in a family key.

    ``size`` is the number of clusters that remain in the key after out-of-family
    selection and quarantine, as the specification's "within each remaining key"
    requires. It is not the original series size.
    """
    if size < 3:
        return 0
    if size < 10:
        return int(rng.random() < 0.10 * size)
    return int(0.10 * size)


def build_split_assignments(
    unihan: Mapping[int, Mapping[str, Any]],
    population: Iterable[int],
    *,
    mm_phonetic: Mapping[int, str] | None = None,
    ids_components: Mapping[int, set[int]] | None = None,
    ids_direct_components: Mapping[int, set[int]] | None = None,
    mm_semantic: Mapping[int, str] | None = None,
    visual_duplicates: Iterable[tuple[int, int]] = (),
    pilot_path: Path | None = Path("data/processed/pilot_heldout.txt"),
    audited_path: Path | None = Path("data/families_audited.csv"),
    seed: int = DEFAULT_SEED,
) -> SplitResult:
    """Assign population codepoints to leakage-aware splits.

    Two component inputs play different roles. Both map codepoints to canonical
    component codepoints, and both are in-memory so offline fixture tests stay simple.

    - ``ids_components`` covers every decomposition depth. It is stored on each
      cluster and reported through ``residual_ids_overlap``, but it never quarantines.
    - ``ids_direct_components`` holds only the components written in each
      codepoint's own IDS alternatives (``sdmd.ids.parser.direct_component_sets``).
      It drives the ``ids_component`` quarantine rule. ``mm_semantic`` maps each
      codepoint to its Make Me a Hanzi semantic component, and only single-character
      values count. Such a semantic is exempt for its own member, so a training
      cluster is not quarantined for its own semantic role, including a positional
      allograph and its base.

    Quarantine reasons, checked in order and joined with ``+``, are ``family_tag``,
    ``ids_component`` and ``phonetic_character``. The last one applies when a
    training cluster is itself the variant cluster of a held-out phonetic character.
    """
    population_set = set(population)
    variant_ids = variant_clusters(unihan, population_set)
    mm_data = {cp: value for cp, value in (mm_phonetic or {}).items() if len(value) == 1}
    semantic_by_cp = {cp: value for cp, value in (mm_semantic or {}).items() if len(value) == 1}
    tags_by_cp = {
        cp: _family_tags(unihan.get(cp, {}), mm_data.get(cp)) for cp in population_set
    }
    components_by_cp = ids_components or {}
    direct_by_cp = ids_direct_components or {}
    grouped: dict[int, list[int]] = defaultdict(list)
    for cp, cluster_id in variant_ids.items():
        grouped[cluster_id].append(cp)
    clusters: dict[int, ClusterFamily] = {}
    for cluster_id, cps in grouped.items():
        ordered = tuple(sorted(cps))
        clusters[cluster_id] = ClusterFamily(
            cluster_id=cluster_id,
            codepoints=ordered,
            family_key=_primary_key(list(ordered), tags_by_cp, cluster_id),
            family_tags=frozenset().union(*(tags_by_cp[cp] for cp in ordered)),
            mm_phonetics=frozenset(mm_data[cp] for cp in ordered if cp in mm_data),
            ids_components=frozenset().union(*(components_by_cp.get(cp, set()) for cp in ordered)),
            quarantine_components=_quarantine_components(
                ordered, direct_by_cp, semantic_by_cp, variant_ids
            ),
        )

    rng = random.Random(seed)
    assignments = {cluster_id: "train" for cluster_id in clusters}
    selected: set[int] = set()

    # Pilot clusters are resolved from codepoints or cluster representatives.
    for codepoint in _read_pilot(pilot_path):
        if codepoint in variant_ids:
            selected.add(variant_ids[codepoint])
    for cluster_id in selected:
        assignments[cluster_id] = "pilot_heldout"

    audited_rows = _read_audited(audited_path)
    strict_seeds: set[int] = set()
    audited_phonetic_chars: set[int] = set()
    for row in audited_rows:
        phonetic_char = row.get("phonetic_char", "")
        if len(phonetic_char) == 1:
            audited_phonetic_chars.add(ord(phonetic_char))
        values = row.get("member_codepoints", "").split()
        for token in values:
            try:
                cp = int(token[2:], 16) if token.upper().startswith("U+") else int(token, 16)
            except ValueError as error:
                raise ValueError(f"Invalid audited family member {token!r}") from error
            if cp in variant_ids:
                strict_seeds.add(variant_ids[cp])
    strict_ids = set(strict_seeds)
    strict_ids -= selected
    for cluster_id in strict_ids:
        assignments[cluster_id] = "test_strict"

    by_key: dict[str, set[int]] = defaultdict(set)
    for cluster_id, cluster in clusters.items():
        if cluster.family_tags and assignments[cluster_id] == "train":
            by_key[cluster.family_key].add(cluster_id)
    multi_keys = sorted(key for key, ids in by_key.items() if len(ids) >= 2)
    ood_key_count = _fraction_count(len(multi_keys), 0.05, rng)
    val_keys = rng.sample(multi_keys, min(ood_key_count, len(multi_keys)))
    remaining_keys = [key for key in multi_keys if key not in val_keys]
    test_keys = rng.sample(remaining_keys, min(ood_key_count, len(remaining_keys)))
    ood_val = {cid for key in val_keys for cid in by_key[key]}
    ood_test = {cid for key in test_keys for cid in by_key[key]}
    for cluster_id in ood_val:
        assignments[cluster_id] = "val_ood"
    for cluster_id in ood_test:
        assignments[cluster_id] = "test_ood"

    held_out = ood_val | ood_test | strict_ids
    held_out_tags = {tag for cid in held_out for tag in clusters[cid].family_tags}
    strict_phonetics = {variant_ids.get(cp, cp) for cp in audited_phonetic_chars}
    phonetics = strict_phonetics | {
        variant_ids.get(ord(ch), ord(ch))
        for cid in held_out for ch in clusters[cid].mm_phonetics
    }
    causes = Counter()
    component_counts = Counter()
    for cid, cluster in clusters.items():
        if assignments[cid] != "train":
            continue
        reasons = []
        if cluster.family_tags & held_out_tags:
            reasons.append("family_tag")
        common = cluster.quarantine_components & phonetics
        if common:
            reasons.append("ids_component")
            component_counts.update(common)
        if cid in phonetics:
            reasons.append("phonetic_character")
        if reasons:
            assignments[cid] = "quarantine"
            causes["+".join(reasons)] += 1
    quarantine_summary = {
        "clusters_by_cause": dict(causes),
        "clusters_by_ids_component": {
            f"U+{cp:04X}": count for cp, count in sorted(component_counts.items())
        },
    }

    # In-family holdouts are assigned within remaining primary-key groups.
    remaining_by_key: dict[str, list[int]] = defaultdict(list)
    for cluster_id, cluster in clusters.items():
        if assignments[cluster_id] == "train" and cluster.family_tags:
            remaining_by_key[cluster.family_key].append(cluster_id)
    for key in sorted(remaining_by_key):
        ids = sorted(remaining_by_key[key])
        if len(ids) < 3:
            continue
        val_count = _within_count(len(ids), rng)
        test_count = _within_count(len(ids), rng)
        val_ids = rng.sample(ids, min(val_count, len(ids)))
        left = [cid for cid in ids if cid not in val_ids]
        test_ids = rng.sample(left, min(test_count, max(0, len(left) - 1)))
        for cluster_id in val_ids:
            assignments[cluster_id] = "val_in"
        for cluster_id in test_ids:
            assignments[cluster_id] = "test_in"

    untagged = sorted(
        cid for cid, cluster in clusters.items()
        if not cluster.family_tags and assignments[cid] == "train"
    )
    rng.shuffle(untagged)
    count = _fraction_count(len(untagged), 0.10, rng)
    val_untagged, test_untagged = untagged[:count], untagged[count:2 * count]
    for cluster_id in val_untagged:
        assignments[cluster_id] = "val_untagged"
    for cluster_id in test_untagged:
        assignments[cluster_id] = "test_untagged"

    # Reviewed visual duplicates are a post-assignment quarantine. Validate
    # every ordered pair against the untouched seeded split before moving any
    # training cluster, so one pair cannot change how another pair is checked.
    visual_pairs_input = list(visual_duplicates)
    canonical_visual_pairs: set[tuple[int, int]] = set()
    visual_training_clusters: set[int] = set()
    evaluation_splits = {
        "val_in", "test_in", "val_ood", "test_ood", "val_untagged",
        "test_untagged", "test_strict", "pilot_heldout",
    }
    for training_cp, evaluation_cp in visual_pairs_input:
        if training_cp not in variant_ids or evaluation_cp not in variant_ids:
            raise ValueError(
                "visual duplicate pair contains a codepoint outside the population: "
                f"U+{training_cp:04X},U+{evaluation_cp:04X}"
            )
        training_cluster = variant_ids[training_cp]
        evaluation_cluster = variant_ids[evaluation_cp]
        training_split = assignments[training_cluster]
        evaluation_split = assignments[evaluation_cluster]
        pair_label = f"U+{training_cp:04X},U+{evaluation_cp:04X}"
        if training_split != "train":
            raise ValueError(
                f"visual duplicate pair {pair_label} is stale or reversed: "
                f"first codepoint is assigned to {training_split}, not train"
            )
        if evaluation_split not in evaluation_splits:
            raise ValueError(
                f"visual duplicate pair {pair_label} is stale or reversed: "
                f"second codepoint is assigned to {evaluation_split}, not an evaluation split"
            )
        canonical_visual_pairs.add((training_cp, evaluation_cp))
        visual_training_clusters.add(training_cluster)

    for cluster_id in visual_training_clusters:
        assignments[cluster_id] = "quarantine"
        causes["visual_duplicate"] += 1
    if visual_pairs_input:
        remaining_training_keys = {
            cluster.family_key
            for cluster_id, cluster in clusters.items()
            if assignments[cluster_id] == "train"
        }
        unsupported_in_series = sorted({
            cluster.family_key
            for cluster_id, cluster in clusters.items()
            if assignments[cluster_id] in {"val_in", "test_in"}
            and cluster.family_key not in remaining_training_keys
        })
        if unsupported_in_series:
            raise ValueError(
                "visual duplicate quarantine would leave val_in/test_in family keys "
                "without a training cluster: " + ", ".join(unsupported_in_series)
            )
        quarantine_summary["clusters_by_cause"] = dict(causes)
        quarantine_summary["visual_duplicate_pairs"] = [
            f"U+{training:04X},U+{evaluation:04X}"
            for training, evaluation in sorted(canonical_visual_pairs)
        ]

    # Residual exposure: held-out Make Me a Hanzi phonetics that still occur at
    # any depth in a final training cluster. The narrower rule allows these, so
    # they are reported rather than quarantined.
    training_component_counts: Counter[int] = Counter()
    for cid, cluster in clusters.items():
        if assignments[cid] == "train":
            training_component_counts.update(cluster.ids_components)
    residual_clusters: list[int] = []
    residual_phonetics: set[int] = set()
    for cid, cluster in clusters.items():
        if assignments[cid] not in {"val_ood", "test_ood", "test_strict"}:
            continue
        held_phonetics = {variant_ids.get(ord(ch), ord(ch)) for ch in cluster.mm_phonetics}
        overlap = held_phonetics & set(training_component_counts)
        if overlap:
            residual_clusters.append(cid)
            residual_phonetics |= overlap
    residual_ids_overlap = tuple(sorted(residual_clusters))
    quarantine_summary["residual_by_phonetic"] = {
        f"U+{cp:04X}": training_component_counts[cp] for cp in sorted(residual_phonetics)
    }
    return SplitResult(variant_ids, clusters, assignments, residual_ids_overlap, quarantine_summary)


__all__ = [
    "ClusterFamily", "SplitResult", "build_split_assignments", "variant_clusters",
]
