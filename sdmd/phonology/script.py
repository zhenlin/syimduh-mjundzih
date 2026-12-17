"""Deterministic Traditional vs Simplified script tagging from Unihan."""

from __future__ import annotations

import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


SCRIPT_TRADITIONAL_VALID = 0
SCRIPT_SIMPLIFIED_ONLY = 1
SCRIPT_NULL = 2
NUM_SCRIPT_TOKENS = 3

SCRIPT_ID_TO_NAME: dict[int, str] = {
    SCRIPT_TRADITIONAL_VALID: "traditional",
    SCRIPT_SIMPLIFIED_ONLY: "simplified",
    SCRIPT_NULL: "none",
}
SCRIPT_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in SCRIPT_ID_TO_NAME.items()}

# Standalone simplified positional radical codepoints that lack kTraditionalVariant.
SIMPLIFIED_RADICAL_ALLOGRAPHS: frozenset[int] = frozenset(ord(ch) for ch in "饣钅纟讠丬")


def _field_tokens(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        return tuple(value.split())
    if isinstance(value, Iterable):
        out: list[str] = []
        for item in value:
            if item:
                out.extend(str(item).split())
        return tuple(out)
    return (str(value),)


def is_tw_standard_traditional(entry: Mapping[str, Any]) -> bool:
    """Return whether Unihan records a standard Taiwanese Traditional encoding.

    Uses BigFive and CNS 11643 Planes 1 and 2 (T1-/T2-) only. HKSCS and T3-/T4-
    are deliberately excluded because HKSCS includes Mainland simplified forms
    (such as 装, 会, 芦) and T3 encodes archaic forms colliding with simplified
    codepoints (such as 会).
    """
    if entry.get("kBigFive"):
        return True
    return any(
        token.startswith(("T1-", "T2-"))
        for token in _field_tokens(entry.get("kIRG_TSource"))
    )


def load_unihan(path: str | Path = Path("data/unihan.p")) -> Mapping[Any, Any]:
    """Load the local pickled Unihan mapping."""
    with Path(path).open("rb") as stream:
        data = pickle.load(stream)
    if not isinstance(data, Mapping):
        raise ValueError(f"expected a mapping in Unihan pickle: {path}")
    return data


def _lookup_entry(unihan: Mapping[Any, Any], codepoint: int) -> Mapping[str, Any]:
    entry = unihan.get(f"U+{codepoint:04X}")
    if entry is None:
        entry = unihan.get(codepoint)
    return entry if isinstance(entry, Mapping) else {}


def classify_codepoint_script(unihan: Mapping[Any, Any], codepoint: int) -> int:
    """Classify a unified ideograph as Traditional-valid (0) or Simplified-only (1)."""
    cp = int(codepoint)
    if cp in SIMPLIFIED_RADICAL_ALLOGRAPHS:
        return SCRIPT_SIMPLIFIED_ONLY
    entry = _lookup_entry(unihan, cp)
    if any("'" in token for token in _field_tokens(entry.get("kRSUnicode"))):
        return SCRIPT_SIMPLIFIED_ONLY
    has_tv = bool(_field_tokens(entry.get("kTraditionalVariant")))
    has_sv = bool(_field_tokens(entry.get("kSimplifiedVariant")))
    if has_tv and not has_sv and not is_tw_standard_traditional(entry):
        return SCRIPT_SIMPLIFIED_ONLY
    g_tokens = _field_tokens(entry.get("kIRG_GSource"))
    t_tokens = _field_tokens(entry.get("kIRG_TSource"))
    if any(token.startswith("GS-") for token in g_tokens) and not t_tokens:
        return SCRIPT_SIMPLIFIED_ONLY
    return SCRIPT_TRADITIONAL_VALID


def classify_codepoints(unihan: Mapping[Any, Any], codepoints: Iterable[int]) -> list[int]:
    """Classify an ordered iterable of integer codepoints."""
    return [classify_codepoint_script(unihan, int(cp)) for cp in codepoints]
