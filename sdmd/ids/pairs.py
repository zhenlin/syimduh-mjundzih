"""Regime-A pilot pairs, held-out variants and unseen combinations."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .parser import (
    IDSNode,
    POSITIONAL_ALLOGRAPHS,
    RoleAnnotation,
    _component_codepoint,
    component_sets,
)

DEFAULT_SEED = 20261212


@dataclass(frozen=True)
class PilotCandidate:
    codepoint: int
    variant_cluster_id: int
    semantic_component: int
    phonetic_component: int
    semantic_side: int
    phonetic_side: int

    @property
    def pair(self) -> tuple[int, int]:
        return self.semantic_component, self.phonetic_component


def _canonical_component(codepoint: int, representatives: Mapping[int, int]) -> int:
    if chr(codepoint) in POSITIONAL_ALLOGRAPHS:
        return codepoint
    return representatives.get(codepoint, codepoint)


def build_pilot_candidates(
    ids: Mapping[int, Iterable[IDSNode]],
    annotations: Mapping[int, RoleAnnotation],
    population: Iterable[int],
    representatives: Mapping[int, int],
) -> list[PilotCandidate]:
    """Find renderable, role-annotated binary-left-right compounds."""
    renderable = set(population)
    result: list[PilotCandidate] = []
    for cp in sorted(set(ids).intersection(renderable).intersection(annotations)):
        annotation = annotations[cp]
        if annotation.semantic_component not in renderable or annotation.phonetic_component not in renderable:
            continue
        for tree in ids[cp]:
            if tree.token != "⿰" or len(tree.children) != 2:
                continue
            left, right = tree.children
            left_cp = _component_codepoint(left.token)
            right_cp = _component_codepoint(right.token)
            if left_cp is None or right_cp is None:
                continue
            if (left_cp, right_cp) == (annotation.semantic_component, annotation.phonetic_component):
                semantic_side, phonetic_side = 0, 1
            elif (left_cp, right_cp) == (annotation.phonetic_component, annotation.semantic_component):
                semantic_side, phonetic_side = 1, 0
            else:
                continue
            result.append(PilotCandidate(
                codepoint=cp,
                variant_cluster_id=representatives.get(cp, cp),
                semantic_component=_canonical_component(annotation.semantic_component, representatives),
                phonetic_component=_canonical_component(annotation.phonetic_component, representatives),
                semantic_side=semantic_side,
                phonetic_side=phonetic_side,
            ))
            break
    return result


def select_heldout_clusters(
    candidates: Iterable[PilotCandidate], *, seed: int = DEFAULT_SEED, fraction: float = 0.10
) -> set[int]:
    """Select whole pair families, returning every candidate cluster for them."""
    pair_clusters: dict[tuple[int, int], set[int]] = defaultdict(set)
    for candidate in candidates:
        pair_clusters[candidate.pair].add(candidate.variant_cluster_id)
    pairs = sorted(pair_clusters)
    if len(pairs) < 2 or fraction <= 0:
        return set()
    rng = random.Random(seed)
    expected = len(pairs) * fraction
    count = int(expected)
    if rng.random() < expected - count:
        count += 1
    if len(pairs) >= 10 and count == 0:
        count = 1
    count = min(count, len(pairs) - 1)
    heldout_pairs = rng.sample(pairs, count)
    return set().union(*(pair_clusters[pair] for pair in heldout_pairs))


def heldout_codepoints(
    heldout_clusters: Iterable[int],
    variant_clusters: Mapping[int, int],
) -> set[int]:
    selected = set(heldout_clusters)
    return {cp for cp, cluster_id in variant_clusters.items() if cluster_id in selected}


def write_pilot_heldout(path: str | Path, codepoints: Iterable[int]) -> None:
    """Write the §6.3 one-U+XXXX-per-line exclusion list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"U+{cp:04X}\n" for cp in sorted(set(codepoints))), encoding="utf-8")


def novel_combinations(
    candidates: Iterable[PilotCandidate],
    ids: Mapping[int, Iterable[IDSNode]],
    representatives: Mapping[int, int],
    *,
    cluster_splits: Mapping[int, str],
    heldout_clusters: Iterable[int] = (),
    max_semantics: int = 20,
    per_semantic: int = 5,
) -> list[tuple[int, int, int, int]]:
    """Return balanced role pairs unseen together anywhere in reference IDS.

    A combination is eligible only when each component occurs in its role among
    training candidates. Any co-occurrence of the two components in any IDS
    alternative, at any tree depth, rules the pair out.
    """
    heldout = set(heldout_clusters)
    training = [
        c for c in candidates
        if c.variant_cluster_id not in heldout and cluster_splits.get(c.variant_cluster_id) == "train"
    ]
    semantic_counts = Counter((c.semantic_component, c.semantic_side) for c in training)
    phonetic_counts = Counter((c.phonetic_component, c.phonetic_side) for c in training)
    semantic_roles = sorted(semantic_counts, key=lambda role: (-semantic_counts[role], role))
    phonetic_roles = sorted(phonetic_counts, key=lambda role: (-phonetic_counts[role], role))

    component_map = component_sets(ids, representatives)
    # Retain neighbours only for the semantic components we might sample.
    semantics = {cp for cp, side in semantic_roles}
    cooccurring: dict[int, set[int]] = defaultdict(set)
    for components in component_map.values():
        for semantic in semantics & components:
            cooccurring[semantic].update(components)

    eligible: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for semantic, sem_side in semantic_roles:
        available = [
            (phonetic, phon_side)
            for phonetic, phon_side in phonetic_roles
            if sem_side != phon_side and semantic != phonetic and phonetic not in cooccurring[semantic]
        ]
        if available:
            eligible[(semantic, sem_side)] = available
    chosen_semantics = [role for role in semantic_roles if role in eligible][:max_semantics]
    if not chosen_semantics or per_semantic <= 0:
        return []
    balanced_count = min(per_semantic, min(len(eligible[semantic]) for semantic in chosen_semantics))
    result = []
    for semantic in chosen_semantics:
        result.extend(
            (semantic[0], phonetic[0], semantic[1], phonetic[1])
            for phonetic in eligible[semantic][:balanced_count]
        )
    return result


def pilot_split_audit(
    candidates: Iterable[PilotCandidate],
    cluster_splits: Mapping[int, str],
    novel: Iterable[tuple[int, int, int, int]],
) -> dict[str, object]:
    """Summarise split support and novelty for an existing pilot split."""
    side_names = {0: "left", 1: "right"}
    training_side_counts = Counter()
    semantic_support = set()
    phonetic_support = set()
    heldout = []
    for candidate in candidates:
        split = cluster_splits.get(candidate.variant_cluster_id)
        if split == "train":
            training_side_counts[side_names[candidate.phonetic_side]] += 1
            semantic_support.add((candidate.semantic_component, candidate.semantic_side))
            phonetic_support.add((candidate.phonetic_component, candidate.phonetic_side))
        elif split == "pilot_heldout":
            heldout.append(candidate)

    categories = ("both", "semantic_only", "phonetic_only", "neither")
    familiarity_side_counts = {category: Counter() for category in categories}
    distinct_phonetics = {category: {"left": set(), "right": set()} for category in categories}
    for candidate in heldout:
        semantic_familiar = (candidate.semantic_component, candidate.semantic_side) in semantic_support
        phonetic_familiar = (candidate.phonetic_component, candidate.phonetic_side) in phonetic_support
        if semantic_familiar and phonetic_familiar:
            category = "both"
        elif semantic_familiar:
            category = "semantic_only"
        elif phonetic_familiar:
            category = "phonetic_only"
        else:
            category = "neither"
        side = side_names[candidate.phonetic_side]
        familiarity_side_counts[category][side] += 1
        distinct_phonetics[category][side].add(candidate.phonetic_component)

    novel = list(novel)
    by_phonetic_side = {
        "left": [row for row in novel if row[3] == 0],
        "right": [row for row in novel if row[3] == 1],
    }
    return {
        "eligible_training_candidates_by_phonetic_side": {
            side: training_side_counts[side] for side in ("left", "right")
        },
        "heldout_annotated_compounds_by_phonetic_side": {
            side: sum(familiarity_side_counts[category][side] for category in categories)
            for side in ("left", "right")
        },
        "heldout_familiarity": {
            category: sum(familiarity_side_counts[category].values()) for category in categories
        },
        "heldout_familiarity_by_phonetic_side": {
            category: {side: counts[side] for side in ("left", "right")}
            for category, counts in familiarity_side_counts.items()
        },
        "distinct_heldout_phonetics_by_familiarity_and_side": {
            category: {side: len(phonetics) for side, phonetics in sides.items()}
            for category, sides in distinct_phonetics.items()
        },
        "novel_combinations_by_phonetic_side": {
            side: len(rows) for side, rows in by_phonetic_side.items()
        },
        "distinct_novel_phonetic_components_by_side": {
            side: len({row[1] for row in rows}) for side, rows in by_phonetic_side.items()
        },
        "distinct_novel_phonetic_components": len({row[1] for row in novel}),
    }


__all__ = [
    "PilotCandidate", "build_pilot_candidates", "heldout_codepoints", "novel_combinations",
    "pilot_split_audit", "select_heldout_clusters", "write_pilot_heldout",
]
