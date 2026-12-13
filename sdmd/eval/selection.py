"""Validation-only choice of a reading model for curation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real


_SPLITS = frozenset({"val_in", "val_ood"})
_BASELINES = frozenset({"marginal", "family", "neighbour", "pooled"})
_NON_READERS = frozenset({"marginal", "family", "neighbour", "phonetic_copy"})


def select_reader(results: Mapping[str, Mapping[str, float | None]]) -> str | None:
    """Choose a reader using validation primary-Mandarin top-five scores.

    The result mapping is split -> model name -> score. ``None`` denotes
    missing primary-reading support. Selection is based only on ``val_in``
    and ``val_ood``; test scores are rejected so they cannot leak into choice.
    """
    if not isinstance(results, Mapping):
        raise TypeError("results must be a mapping")
    if set(results) != _SPLITS:
        raise ValueError("results must contain exactly val_in and val_ood")

    model_names: set[str] | None = None
    for split in ("val_in", "val_ood"):
        split_results = results[split]
        if not isinstance(split_results, Mapping):
            raise TypeError(f"{split} results must be a mapping")
        names = set(split_results)
        if any(not isinstance(name, str) for name in names):
            raise TypeError("model names must be strings")
        if model_names is None:
            model_names = names
        elif names != model_names:
            raise ValueError("model keys must match across validation splits")
        for name, score in split_results.items():
            if score is None:
                continue
            if isinstance(score, bool) or not isinstance(score, Real):
                raise TypeError(f"score for {name!r} on {split} must be a number or None")
            if not math.isfinite(float(score)):
                raise ValueError("scores must be finite")
            if not 0.0 <= score <= 1.0:
                raise ValueError("scores must be in [0, 1]")

    assert model_names is not None
    missing = _BASELINES - model_names
    if missing:
        raise ValueError(f"missing mandatory baselines: {', '.join(sorted(missing))}")

    val_in, val_ood = results["val_in"], results["val_ood"]

    def supported(name: str) -> bool:
        return val_in[name] is not None and val_ood[name] is not None

    def beats(name: str, other: str, split: str) -> bool:
        score, baseline = results[split][name], results[split][other]
        return score is not None and baseline is not None and score > baseline

    contenders = model_names - _NON_READERS
    eligible = [
        name
        for name in contenders
        if supported(name)
        and beats(name, "marginal", "val_in")
        and beats(name, "marginal", "val_ood")
        and beats(name, "neighbour", "val_in")
        and beats(name, "neighbour", "val_ood")
        and beats(name, "family", "val_in")
        and (name == "pooled" or beats(name, "pooled", "val_in"))
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda name: (-val_in[name], -val_ood[name], name))
