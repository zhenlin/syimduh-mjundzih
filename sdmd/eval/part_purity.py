"""Slot-to-component matching, recall, purity and NMI against the MMAH ruler (evaluation only).

A slot is matched to the ruler component with the highest IoU on ink, and the
match is kept when the IoU reaches the threshold. Component identity is
``"{operator}{child index}:{child}"``, built from the Make Me a Hanzi
decomposition. Everything here is numpy-only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

MATCH_IOU = 0.5
PURITY_TOP = 100
PURITY_MIN_INSTANCES = 5
SHUFFLE_REPEATS = 20


def component_identity(operator_char: str, child_index: int, child_token: str) -> str:
    """Return the identity string ``"{operator}{child index}:{child}"``."""
    return f"{operator_char}{child_index}:{child_token}"


def best_component(slot_mask: np.ndarray, component_labels: np.ndarray) -> tuple[int | None, float]:
    """Return the ruler label with the highest IoU against ``slot_mask``, and that IoU.

    Ruler labels are positive on ink and 0 elsewhere, so both masks lie on ink.
    Ties go to the lowest label. Returns ``(None, 0.0)`` when either side is empty.
    """
    mask = np.asarray(slot_mask, dtype=bool)
    labels = np.asarray(component_labels)
    if mask.shape != labels.shape:
        raise ValueError("slot_mask and component_labels must share a shape")
    if not mask.any():
        return None, 0.0
    best_label: int | None = None
    best_iou = 0.0
    for label in np.unique(labels[labels > 0]):
        component = labels == label
        union = np.logical_or(mask, component).sum()
        iou = np.logical_and(mask, component).sum() / union
        if iou > best_iou:
            best_label, best_iou = int(label), float(iou)
    return best_label, best_iou


def match_slots(slot_masks: np.ndarray, component_labels: np.ndarray, *,
                threshold: float = MATCH_IOU) -> list[dict[str, Any]]:
    """Match each non-empty slot mask ``(K, H, W)`` to its best component.

    Returns one record ``{"slot", "component", "iou"}`` for every slot whose best
    IoU reaches ``threshold``. Empty slots are skipped. Slot indices are the
    first axis of ``slot_masks``.
    """
    matches: list[dict[str, Any]] = []
    for slot, mask in enumerate(np.asarray(slot_masks, dtype=bool)):
        label, iou = best_component(mask, component_labels)
        if label is not None and iou >= threshold:
            matches.append({"slot": slot, "component": label, "iou": iou})
    return matches


def owning_slot_count(slot_masks: np.ndarray) -> int:
    """Number of slots whose mask is non-empty."""
    return int(np.asarray(slot_masks, dtype=bool).reshape(len(slot_masks), -1).any(axis=1).sum())


def component_counts(component_labels: np.ndarray, matched_labels: Iterable[int]) -> tuple[int, int]:
    """Return ``(matched, total)`` ruler components for one glyph."""
    present = set(int(v) for v in np.unique(np.asarray(component_labels)[np.asarray(component_labels) > 0]))
    matched = present & {int(v) for v in matched_labels}
    return len(matched), len(present)


def _class_codes(values: Sequence[Any]) -> np.ndarray:
    _, codes = np.unique(np.asarray(values), return_inverse=True)
    return codes.reshape(-1)


def normalised_mutual_information(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float | None:
    """NMI with arithmetic-mean normalisation, ``I / ((H_a + H_b) / 2)``.

    Returns ``None`` for empty input. When both labelings are single clusters
    (zero entropy) the score is 0.0, since no shared structure is measurable.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("label sequences must have the same length")
    count = len(labels_a)
    if count == 0:
        return None
    codes_a = _class_codes(labels_a)
    codes_b = _class_codes(labels_b)
    table = np.zeros((codes_a.max() + 1, codes_b.max() + 1), dtype=np.float64)
    np.add.at(table, (codes_a, codes_b), 1.0)
    joint = table / count
    marginal_a = joint.sum(axis=1)
    marginal_b = joint.sum(axis=0)

    def entropy(probs: np.ndarray) -> float:
        nonzero = probs[probs > 0]
        return float(-(nonzero * np.log(nonzero)).sum())

    rows, cols = np.nonzero(joint)
    mutual = float(
        (joint[rows, cols] * np.log(joint[rows, cols] / (marginal_a[rows] * marginal_b[cols]))).sum()
    )
    denominator = 0.5 * (entropy(marginal_a) + entropy(marginal_b))
    if denominator <= 0.0:
        return 0.0
    return mutual / denominator


def weighted_majority_purity(
    prototypes: Sequence[int],
    identities: Sequence[str],
    *,
    usage: Mapping[int, int] | None = None,
    top: int = PURITY_TOP,
    min_instances: int = PURITY_MIN_INSTANCES,
) -> dict[str, Any]:
    """Weighted majority purity over the most used prototypes with enough matched instances.

    Only prototypes with at least ``min_instances`` matched instances are eligible.
    They are ranked by ``usage`` (the library usage over the training pass, falling
    back to the matched count) and the top ``top`` are kept. Purity is the sum of
    each prototype's majority identity count divided by the number of instances.
    """
    if len(prototypes) != len(identities):
        raise ValueError("prototypes and identities must have the same length")
    per_prototype: dict[int, Counter] = {}
    for prototype, identity in zip(prototypes, identities):
        per_prototype.setdefault(int(prototype), Counter())[identity] += 1
    eligible = [p for p, counts in per_prototype.items() if sum(counts.values()) >= min_instances]

    def rank(prototype: int) -> tuple[int, int]:
        weight = usage.get(prototype, 0) if usage is not None else sum(per_prototype[prototype].values())
        return (-int(weight), prototype)

    chosen = sorted(eligible, key=rank)[:top]
    majority = sum(per_prototype[p].most_common(1)[0][1] for p in chosen)
    instances = sum(sum(per_prototype[p].values()) for p in chosen)
    return {
        "purity": float(majority / instances) if instances else None,
        "prototypes": len(chosen),
        "eligible_prototypes": len(eligible),
        "instances": instances,
    }


def shuffled_nmi_control(
    prototypes: Sequence[int],
    identities: Sequence[str],
    *,
    seed: int,
    repeats: int = SHUFFLE_REPEATS,
) -> dict[str, Any]:
    """Mean NMI between prototypes and identities after seeded permutations of the identities."""
    if len(identities) == 0:
        return {"mean": None, "values": []}
    rng = np.random.default_rng(seed)
    identity_array = np.asarray(identities)
    values: list[float] = []
    for _ in range(repeats):
        order = rng.permutation(len(identity_array))
        value = normalised_mutual_information(list(prototypes), list(identity_array[order]))
        if value is not None:
            values.append(float(value))
    return {"mean": float(np.mean(values)) if values else None, "values": values}


def purity_report(
    prototypes: Sequence[int],
    identities: Sequence[str],
    *,
    usage: Mapping[int, int] | None,
    seed: int,
    repeats: int = SHUFFLE_REPEATS,
) -> dict[str, Any]:
    """Purity, NMI and the shuffled control for matched (prototype, identity) instances."""
    nmi = normalised_mutual_information(list(prototypes), list(identities))
    control = shuffled_nmi_control(prototypes, identities, seed=seed, repeats=repeats)
    purity = weighted_majority_purity(prototypes, identities, usage=usage)
    return {
        "instances": len(identities),
        "identities": len(set(identities)),
        "prototypes_with_instances": len(set(int(p) for p in prototypes)),
        "weighted_majority_purity": purity,
        "nmi": nmi,
        "nmi_shuffled": control,
    }
