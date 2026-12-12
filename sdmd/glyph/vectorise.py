"""Marching-squares SDF contours and a small even-odd SVG rasteriser."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def upsample_sdf(sdf: np.ndarray, scale: int = 4, sigma: float = 0.75) -> np.ndarray:
    """Upsample an SDF using PyTorch bicubic semantics, then lightly smooth."""
    array = np.asarray(sdf, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("sdf must be a two-dimensional array")
    if scale < 1 or sigma < 0:
        raise ValueError("scale must be positive and sigma non-negative")
    tensor = torch.from_numpy(array)[None, None]
    enlarged = F.interpolate(
        tensor, scale_factor=scale, mode="bicubic", align_corners=False
    )[0, 0].numpy()
    if sigma:
        enlarged = ndimage.gaussian_filter(enlarged, sigma=sigma, mode="nearest")
    return enlarged


def _segments(field: np.ndarray, level: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    field = np.asarray(field, dtype=np.float32)
    tl, tr = field[:-1, :-1], field[:-1, 1:]
    br, bl = field[1:, 1:], field[1:, :-1]
    signs = (tl >= level, tr >= level, br >= level, bl >= level)
    codes = (
        signs[0].astype(np.uint8)
        | (signs[1].astype(np.uint8) << 1)
        | (signs[2].astype(np.uint8) << 2)
        | (signs[3].astype(np.uint8) << 3)
    )

    # Intersections for each edge are computed in array operations; only
    # contour cells are visited below, avoiding Python iteration over blank
    # background cells in the 512² field.
    yy, xx = np.indices(codes.shape, dtype=np.float32)
    edge_points = np.full((*codes.shape, 4, 2), np.nan, dtype=np.float32)

    def crossing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        denominator = b - a
        fraction = np.divide(level - a, denominator, out=np.full_like(a, 0.5), where=denominator != 0)
        return np.clip(fraction, 0.0, 1.0)

    top = signs[0] != signs[1]
    right = signs[1] != signs[2]
    bottom = signs[3] != signs[2]
    left = signs[0] != signs[3]
    edge_points[..., 0, 0] = xx + crossing(tl, tr)
    edge_points[..., 0, 1] = yy
    edge_points[..., 1, 0] = xx + 1
    edge_points[..., 1, 1] = yy + crossing(tr, br)
    edge_points[..., 2, 0] = xx + crossing(bl, br)
    edge_points[..., 2, 1] = yy + 1
    edge_points[..., 3, 0] = xx
    edge_points[..., 3, 1] = yy + crossing(tl, bl)
    edge_masks = (top, right, bottom, left)
    for index, mask in enumerate(edge_masks):
        edge_points[..., index, :][~mask] = np.nan

    regular_pairs = {
        1: (0, 3), 2: (0, 1), 3: (1, 3), 4: (1, 2),
        6: (0, 2), 7: (2, 3), 8: (2, 3), 9: (0, 2),
        11: (1, 2), 12: (1, 3), 13: (0, 1), 14: (0, 3),
    }
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def append_pair(mask: np.ndarray, first: int, second: int) -> None:
        rows, cols = np.nonzero(mask)
        if not len(rows):
            return
        p = edge_points[rows, cols, first]
        q = edge_points[rows, cols, second]
        segments.extend(zip(map(tuple, p.tolist()), map(tuple, q.tolist()), strict=True))

    for code, (first, second) in regular_pairs.items():
        append_pair(codes == code, first, second)

    # Resolve saddle cells using the bilinear centre value, as in the scalar
    # marching-squares ambiguity rule.
    centre_high = (tl + tr + br + bl) * 0.25 >= level
    saddle_5 = codes == 5
    append_pair(saddle_5 & centre_high, 0, 1)
    append_pair(saddle_5 & centre_high, 2, 3)
    append_pair(saddle_5 & ~centre_high, 0, 3)
    append_pair(saddle_5 & ~centre_high, 1, 2)
    saddle_10 = codes == 10
    append_pair(saddle_10 & centre_high, 0, 3)
    append_pair(saddle_10 & centre_high, 1, 2)
    append_pair(saddle_10 & ~centre_high, 0, 1)
    append_pair(saddle_10 & ~centre_high, 2, 3)
    return segments


def marching_squares(field: np.ndarray, level: float = 0.0) -> list[list[tuple[float, float]]]:
    """Extract stitched closed polylines from a scalar field."""
    segments = _segments(np.asarray(field, dtype=np.float32), level)
    key = lambda p: (round(p[0], 6), round(p[1], 6))
    graph: dict[tuple[float, float], list[int]] = defaultdict(list)
    for i, (a, b) in enumerate(segments):
        graph[key(a)].append(i)
        graph[key(b)].append(i)
    used: set[int] = set()
    loops = []
    for start_i, (a, b) in enumerate(segments):
        if start_i in used:
            continue
        used.add(start_i)
        points = [a, b]
        current = key(b)
        start = key(a)
        guard = 0
        while current != start and guard <= len(segments) + 1:
            guard += 1
            next_i = next((i for i in graph[current] if i not in used), None)
            if next_i is None:
                break
            used.add(next_i)
            p, q = segments[next_i]
            nxt = q if key(p) == current else p
            points.append(nxt)
            current = key(nxt)
        if current == start and len(points) >= 4:
            loops.append(points[:-1])
    return loops


def _rdp(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    """Recursively simplify an open polyline with Ramer–Douglas–Peucker."""
    if len(points) <= 2:
        return points
    a, b = np.asarray(points[0]), np.asarray(points[-1])
    line = b - a
    denom = float(np.dot(line, line))
    if denom == 0:
        distances = np.linalg.norm(np.asarray(points[1:-1]) - a, axis=1)
    else:
        middle = np.asarray(points[1:-1])
        t = np.clip(((middle - a) @ line) / denom, 0, 1)
        distances = np.linalg.norm(middle - (a + t[:, None] * line), axis=1)
    index = int(np.argmax(distances)) + 1
    if distances[index - 1] <= epsilon:
        return [points[0], points[-1]]
    left = _rdp(points[: index + 1], epsilon)
    right = _rdp(points[index:], epsilon)
    return left[:-1] + right


def _simplify_closed(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    if len(points) < 4:
        return points
    arr = np.asarray(points)
    previous = arr - np.roll(arr, 1, axis=0)
    following = np.roll(arr, -1, axis=0) - arr
    denom = np.linalg.norm(previous, axis=1) * np.linalg.norm(following, axis=1)
    cosine = np.divide(
        (previous * following).sum(axis=1), denom,
        out=np.ones_like(denom), where=denom > 0,
    )
    turn = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    corners = np.flatnonzero(turn > 35.0)
    if len(corners) < 2:
        # A farthest-point split avoids treating the closed seam as a chord.
        far = int(np.argmax(np.sum((arr - arr[0]) ** 2, axis=1)))
        first_line = _rdp(points[: far + 1], epsilon)
        second_line = _rdp(points[far:] + [points[0]], epsilon)
        return first_line[:-1] + second_line[:-1]
    simplified: list[tuple[float, float]] = []
    for index, start in enumerate(corners):
        end = int(corners[(index + 1) % len(corners)])
        if end <= start:
            arc = points[int(start):] + points[: end + 1]
        else:
            arc = points[int(start): end + 1]
        reduced = _rdp(arc, epsilon)
        simplified.extend(reduced[:-1])
    return simplified


def sdf_to_svg(
    sdf: np.ndarray,
    *,
    scale: int = 4,
    sigma: float = 0.75,
    epsilon: float = 0.6,
) -> str:
    """Vectorise the zero contour into an even-odd filled SVG path."""
    up = upsample_sdf(sdf, scale=scale, sigma=sigma)
    loops = marching_squares(up, level=0.0)
    commands = []
    for loop in loops:
        simplified = _simplify_closed(loop, epsilon)
        if len(simplified) < 3:
            continue
        # Source array samples are pixel-centred; map them to SVG pixel space.
        coords = [(x + 0.5, y + 0.5) for x, y in simplified]
        commands.append("M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in coords) + " Z")
    size = up.shape[0]
    d = " ".join(commands)
    return (
        f'<svg viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{d}" fill="#111111" fill-rule="evenodd"/></svg>'
    )


def prune_small_components(
    sdf: np.ndarray, *, min_area: int = 4, max_specks: int = 2
) -> tuple[np.ndarray, int]:
    """Remove tiny detached positive components before vectorisation."""
    field = np.asarray(sdf, dtype=np.float32).copy()
    if field.ndim != 2 or min_area < 1 or max_specks < 0:
        raise ValueError("invalid SDF or pruning limits")
    labels, count = ndimage.label(field > 0, structure=ndimage.generate_binary_structure(2, 2))
    sizes = np.bincount(labels.ravel())
    tiny = np.flatnonzero((sizes < min_area) & (np.arange(len(sizes)) > 0))
    if len(tiny) > max_specks:
        raise ValueError(f"found {len(tiny)} specks; maximum is {max_specks}")
    if len(tiny):
        field[np.isin(labels, tiny)] = -1.0
    return field, int(len(tiny))


_PATH_D = re.compile(r'<path\b[^>]*\bd="([^"]*)"[^>]*>', re.I)
_TOKEN = re.compile(r"[MLZ]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")


def _parse_path(svg: str) -> list[list[tuple[float, float]]]:
    match = _PATH_D.search(svg)
    if not match:
        raise ValueError("SVG must contain a path with a d attribute")
    tokens = _TOKEN.findall(match.group(1))
    loops: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    command = None
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"M", "L", "Z"}:
            command = token
            i += 1
            if token == "Z":
                if current:
                    loops.append(current)
                    current = []
            continue
        if command not in {"M", "L"} or i + 1 >= len(tokens):
            raise ValueError("unsupported or malformed path data")
        point = (float(tokens[i]), float(tokens[i + 1]))
        current.append(point)
        command = "L"
        i += 2
    if current:
        loops.append(current)
    return loops


def rasterise_svg(svg: str, *, size: int = 512) -> np.ndarray:
    """Rasterise polygonal path loops using even-odd scanlines at pixel centres."""
    if size < 1:
        raise ValueError("size must be positive")
    loops = _parse_path(svg)
    mask = np.zeros((size, size), dtype=bool)
    for row in range(size):
        y = row + 0.5
        crossings = []
        for loop in loops:
            for (x1, y1), (x2, y2) in zip(loop, loop[1:] + loop[:1]):
                if (y1 <= y < y2) or (y2 <= y < y1):
                    crossings.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        crossings.sort()
        for left, right in zip(crossings[::2], crossings[1::2]):
            start = max(0, int(np.ceil(left - 0.5)))
            stop = min(size, int(np.ceil(right - 0.5)))
            if stop > start:
                mask[row, start:stop] = ~mask[row, start:stop]
    return mask
