"""Stroke-count buckets used by the flow generator."""

from __future__ import annotations

from typing import Any

MAX_STROKE_COUNT = 32
STROKE_NULL = 32
NUM_STROKE_TOKENS = 33


def stroke_count_to_bucket(total_strokes: int | None) -> int:
    """Map a positive count to its zero-based bucket, reserving 32 for missing."""
    if total_strokes is None:
        return STROKE_NULL
    count = int(total_strokes)
    if count < 1:
        return STROKE_NULL
    return min(count, MAX_STROKE_COUNT) - 1


def bucket_to_label(bucket: int) -> str:
    """Return the human-readable label for a stroke bucket."""
    value = int(bucket)
    if value == STROKE_NULL:
        return "null"
    if not 0 <= value < MAX_STROKE_COUNT:
        raise ValueError(f"stroke bucket must be in [0, {STROKE_NULL}], got {bucket!r}")
    if value == MAX_STROKE_COUNT - 1:
        return "32+"
    return str(value + 1)


def _bounded_count(value: str, *, spec: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise ValueError(f"invalid stroke specification {spec!r}") from exc
    if not 1 <= count <= MAX_STROKE_COUNT:
        raise ValueError(f"stroke counts in {spec!r} must be between 1 and {MAX_STROKE_COUNT}")
    return count


def parse_stroke_spec(spec: str) -> dict[str, Any]:
    """Parse a sampling selector into a small, serialisable description."""
    if not isinstance(spec, str):
        raise ValueError("stroke specification must be a string")
    value = spec.strip()
    if value in {"auto", "empirical", "none"}:
        return {"mode": value}
    if value.startswith("uniform:"):
        parts = value.split(":")
        if len(parts) != 3:
            raise ValueError(f"invalid stroke specification {spec!r}")
        lo, hi = (_bounded_count(part, spec=spec) for part in parts[1:])
        if lo > hi:
            raise ValueError(f"stroke range in {spec!r} must be ascending")
        return {"mode": "uniform", "lo": lo, "hi": hi}
    if ":" in value:
        parts = value.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid stroke specification {spec!r}")
        lo, hi = (_bounded_count(part, spec=spec) for part in parts)
        if lo > hi:
            raise ValueError(f"stroke range in {spec!r} must be ascending")
        return {"mode": "range", "lo": lo, "hi": hi}
    return {"mode": "exact", "count": _bounded_count(value, spec=spec)}
