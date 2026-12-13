"""Rasterise matched Make Me a Hanzi outline strokes into role targets."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from PIL import Image, ImageDraw


class _PolygonPen:
    """Small SVG pen collecting flattened closed outlines."""

    def __init__(self):
        self.polygons: list[list[tuple[float, float]]] = []
        self.current: list[tuple[float, float]] = []
        self.position = (0.0, 0.0)

    def moveTo(self, point):
        if self.current:
            self.polygons.append(self.current)
        self.current = [tuple(point)]
        self.position = tuple(point)

    def lineTo(self, point):
        self.current.append(tuple(point))
        self.position = tuple(point)

    def curveTo(self, *points):
        start = self.position
        p1, p2, end = points
        for t in np.linspace(0, 1, 16)[1:]:
            u = 1 - t
            self.current.append((u**3 * start[0] + 3*u*u*t*p1[0] + 3*u*t*t*p2[0] + t**3*end[0],
                                 u**3 * start[1] + 3*u*u*t*p1[1] + 3*u*t*t*p2[1] + t**3*end[1]))
        self.position = tuple(end)

    def qCurveTo(self, *points):
        start = self.position
        control, end = points
        for t in np.linspace(0, 1, 16)[1:]:
            u = 1 - t
            self.current.append((u*u*start[0] + 2*u*t*control[0] + t*t*end[0],
                                 u*u*start[1] + 2*u*t*control[1] + t*t*end[1]))
        self.position = tuple(end)

    def closePath(self):
        if self.current:
            self.polygons.append(self.current)
            self.current = []

    def endPath(self):
        if self.current:
            self.polygons.append(self.current)
            self.current = []


def _stroke_polygons(path: str):
    from fontTools.svgLib.path import parse_path

    pen = _PolygonPen()
    parse_path(path, pen)
    pen.endPath()
    return pen.polygons


def _render(indices, strokes, *, size=16):
    scale = 4
    image = Image.new("L", (128 * scale, 128 * scale), 0)
    draw = ImageDraw.Draw(image)
    for index in indices:
        if not isinstance(index, int) or not 0 <= index < len(strokes):
            continue
        for polygon in _stroke_polygons(strokes[index]):
            # Graphics coordinates are mapped from the 1024 frame into the em box
            # [8, 120], with the source's 900-unit vertical baseline convention.
            points = [(round((8 + x * 112 / 1024) * scale),
                       round((8 + (900 - y) * 112 / 1024) * scale)) for x, y in polygon]
            if len(points) >= 3:
                draw.polygon(points, fill=255)
    return np.asarray(image.resize((size, size), Image.Resampling.BOX), dtype=np.float32) / 255.0


def localisation_targets(dictionary_record: Mapping, graphics_record: Mapping, *,
                         semantic_side: int, phonetic_side: int, size: int = 16):
    """Return soft role masks, selecting graphics matched to the direct IDS children."""
    matches = dictionary_record.get("matches") or []
    strokes = graphics_record.get("strokes") or []
    targets = np.zeros((2, size, size), dtype=np.float32)
    mask = np.zeros(2, dtype=np.bool_)
    for slot, side in enumerate((semantic_side, phonetic_side)):
        selected = [i for i, path in enumerate(matches)
                    if isinstance(path, list) and path and path[0] == side]
        if selected:
            targets[slot] = _render(selected, strokes, size=size)
            mask[slot] = bool(targets[slot].max() > 0)
    return targets, mask
