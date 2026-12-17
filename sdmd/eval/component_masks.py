"""Evaluation-only component ruler built from Make Me a Hanzi (MMAH) stroke groups.

MMAH outlines come from a Kaiti design and sit systematically smaller and
offset relative to Source Han Sans, by about 5 px per side in the 128 px em
box. Each glyph is therefore aligned before rasterising: the bounding box of all
matched stroke points is mapped, per axis, onto the bounding box of the ink.

This module is a measurement ruler only. Its outputs are never training
targets and never enter checked-in data.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from sdmd.ids.parser import IDSParseError, parse_ids, serialise_ids
from sdmd.ids.regions import _stroke_polygons

_GLYPH_SIZE = 128
_SUPERSAMPLE = 4
_OPERATOR_MIN = "⿰"
_OPERATOR_MAX = "⿻"


def load_mmah(
    dictionary_path: str | Path,
    graphics_path: str | Path,
    characters: Iterable[str] | None = None,
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Map each character to ``(dictionary_record, graphics_record)``.

    Only characters present in both files are returned, and when ``characters``
    is given the result is further restricted to that set. The first record for
    a character wins if a file repeats it.
    """
    wanted = None if characters is None else set(characters)
    dictionary = _read_jsonl(Path(dictionary_path), wanted)
    graphics = _read_jsonl(Path(graphics_path), wanted)
    return {char: (record, graphics[char]) for char, record in dictionary.items() if char in graphics}


def _read_jsonl(path: Path, wanted: set[str] | None) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            char = record.get("character")
            if not isinstance(char, str) or not char:
                raise ValueError(f"{path.name} contains a record without a character")
            if wanted is not None and char not in wanted:
                continue
            records.setdefault(char, record)
    return records


def _group_key(path: Any) -> int | None:
    """Return the top-level child index of a match path, or ``None`` if unmatched."""
    if not isinstance(path, list) or not path:
        return None
    first = path[0]
    if isinstance(first, bool) or not isinstance(first, int) or first < 0:
        return None
    return first


def top_level_children(dictionary_record: dict[str, Any]) -> int:
    """Count the distinct top-level children that at least one stroke matches."""
    matches = dictionary_record.get("matches") or []
    return len({key for key in (_group_key(path) for path in matches) if key is not None})


def operator(dictionary_record: dict[str, Any]) -> str | None:
    """Return the leading IDS operator (U+2FF0 to U+2FFB) of the decomposition, if any."""
    decomposition = dictionary_record.get("decomposition")
    if not isinstance(decomposition, str) or not decomposition:
        return None
    first = decomposition[0]
    return first if _OPERATOR_MIN <= first <= _OPERATOR_MAX else None


def top_level_child_tokens(dictionary_record: dict[str, Any]) -> list[str] | None:
    """Serialise each top-level child of the decomposition, in order.

    Returns ``None`` when the decomposition is missing, does not parse, or its
    root is not an IDS operator. Child ``i`` is the one matched by stroke paths
    whose first element is ``i``.
    """
    decomposition = dictionary_record.get("decomposition")
    if not isinstance(decomposition, str) or not decomposition:
        return None
    try:
        root = parse_ids(decomposition)
        if not root.is_operator:
            return None
        return [serialise_ids(child) for child in root.children]
    except IDSParseError:
        return None


def _to_em_box(polygon: list[tuple[float, float]]) -> np.ndarray:
    """Map MMAH 1024-unit graphics coordinates into the 128 px em box (as in ``regions.py``)."""
    points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    x = 8 + points[:, 0] * 112 / 1024
    y = 8 + (900 - points[:, 1]) * 112 / 1024
    return np.stack([x, y], axis=1)


def _axis_map(src_lo: float, src_hi: float, dst_lo: float, dst_hi: float) -> tuple[float, float]:
    """Return ``(scale, offset)`` sending ``[src_lo, src_hi]`` onto ``[dst_lo, dst_hi]``.

    A degenerate source span (a single line, for example) keeps unit scale and
    is centred on the destination span.
    """
    span = src_hi - src_lo
    if span > 1e-9:
        scale = (dst_hi - dst_lo) / span
        return scale, dst_lo - src_lo * scale
    return 1.0, (dst_lo + dst_hi) / 2.0 - (src_lo + src_hi) / 2.0


def _rasterise(polygons: list[np.ndarray], sx: float, ox: float, sy: float, oy: float) -> np.ndarray:
    """Fill aligned polygons at 4x and box-downsample to a boolean mask (coverage >= 0.5)."""
    size = _GLYPH_SIZE * _SUPERSAMPLE
    image = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        x = polygon[:, 0] * sx + ox
        y = polygon[:, 1] * sy + oy
        points = [(round(a * _SUPERSAMPLE), round(b * _SUPERSAMPLE)) for a, b in zip(x, y)]
        draw.polygon(points, fill=255)
    coverage = np.asarray(image, dtype=np.float32).reshape(
        _GLYPH_SIZE, _SUPERSAMPLE, _GLYPH_SIZE, _SUPERSAMPLE
    ).mean(axis=(1, 3)) / 255.0
    return coverage >= 0.5


def component_label_map(
    dictionary_record: dict[str, Any],
    graphics_record: dict[str, Any],
    ink: np.ndarray,
    *,
    return_keys: bool = False,
) -> Any:
    """Return the component label map, or ``(labels, keys)`` when ``return_keys`` is true.

    ``keys[rank]`` is the top-level child index of label ``1 + rank``. A missing
    map yields ``(None, [])``. See :func:`_label_map_and_keys` for the rules.
    """
    labels, keys = _label_map_and_keys(dictionary_record, graphics_record, ink)
    if return_keys:
        return labels, keys
    return labels


def _label_map_and_keys(
    dictionary_record: dict[str, Any],
    graphics_record: dict[str, Any],
    ink: np.ndarray,
) -> tuple[np.ndarray | None, list[int]]:
    """Label each ink pixel with the top-level component it most plausibly belongs to.

    ``ink`` is a boolean ``(128, 128)`` mask of the Source Han Sans glyph. Strokes
    are grouped by the top-level child index of their match path; unmatched
    strokes are dropped. Before rasterising, the bounding box of all matched
    stroke points is mapped per axis onto the bounding box of the ink.

    Returns ``(labels, keys)``: an int64 ``(128, 128)`` array with 0 for non-ink
    pixels and ``1 + rank`` for ink pixels, where ``rank`` is the group's position
    in sorted order, and the sorted top-level child indices ``keys``. Each ink
    pixel takes the group of its nearest group pixel. Returns ``(None, [])`` when
    there are fewer than two groups, the ink is empty, or no group
    pixel exists after rasterisation.
    """
    ink = np.asarray(ink, dtype=bool)
    if ink.shape != (_GLYPH_SIZE, _GLYPH_SIZE):
        raise ValueError(f"ink must have shape ({_GLYPH_SIZE}, {_GLYPH_SIZE})")
    if not ink.any():
        return None, []

    matches = dictionary_record.get("matches") or []
    strokes = graphics_record.get("strokes") or []
    groups: dict[int, list[np.ndarray]] = {}
    for index, path in enumerate(matches):
        key = _group_key(path)
        if key is None or index >= len(strokes):
            continue
        for polygon in _stroke_polygons(strokes[index]):
            if len(polygon) >= 3:
                groups.setdefault(key, []).append(_to_em_box(polygon))
    if len(groups) < 2:
        return None, []

    keys = sorted(groups)
    every_point = np.concatenate([p for key in keys for p in groups[key]], axis=0)
    src_lo = every_point.min(axis=0)
    src_hi = every_point.max(axis=0)
    rows, cols = np.nonzero(ink)
    dst_lo = np.array([cols.min(), rows.min()], dtype=np.float64)
    dst_hi = np.array([cols.max() + 1, rows.max() + 1], dtype=np.float64)
    sx, ox = _axis_map(src_lo[0], src_hi[0], dst_lo[0], dst_hi[0])
    sy, oy = _axis_map(src_lo[1], src_hi[1], dst_lo[1], dst_hi[1])

    masks = [_rasterise(groups[key], sx, ox, sy, oy) for key in keys]
    union = np.logical_or.reduce(masks)
    if not union.any():
        return None, []

    # Overlapping groups resolve to the lowest rank: later writes are lower ranks.
    group_image = np.zeros((_GLYPH_SIZE, _GLYPH_SIZE), dtype=np.int64)
    for rank in reversed(range(len(masks))):
        group_image[masks[rank]] = rank + 1
    _, (nearest_rows, nearest_cols) = distance_transform_edt(~union, return_indices=True)
    nearest = group_image[nearest_rows, nearest_cols]
    return np.where(ink, nearest, 0).astype(np.int64), [int(key) for key in keys]
