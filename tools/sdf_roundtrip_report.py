"""Measure SDF-to-SVG round trips, stratified by total stroke count."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import pickle
import random
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from sdmd.glyph.cache import DEFAULT_CACHE_PREFIX, SDFCacheReader
from sdmd.glyph.metrics import roundtrip_metrics
from sdmd.glyph.sdf import DEFAULT_FONT, GlyphSDFRenderer
from sdmd.glyph.vectorise import rasterise_svg, sdf_to_svg
from sdmd.model.device import DEFAULT_SEED, default_output_dir
from sdmd.types import SDFConfig


_REPORT_RENDERER: GlyphSDFRenderer | None = None


def _report_init(font_path: str, config: SDFConfig) -> None:
    global _REPORT_RENDERER
    _REPORT_RENDERER = GlyphSDFRenderer(font_path, config)


def _masks(renderer: GlyphSDFRenderer, codepoint: int, sdf: np.ndarray):
    original = renderer.render_mask(chr(codepoint))
    svg = sdf_to_svg(sdf, scale=renderer.config.supersample)
    return original, rasterise_svg(svg, size=renderer.canvas_size)


def _report_one(item: tuple[int, np.ndarray]) -> dict[str, Any]:
    codepoint, sdf = item
    if _REPORT_RENDERER is None:
        raise RuntimeError("round-trip worker was not initialised")
    original, reconstructed = _masks(_REPORT_RENDERER, codepoint, sdf)
    metrics = roundtrip_metrics(
        original, reconstructed, supersample=_REPORT_RENDERER.config.supersample,
    )
    return {
        "codepoint": codepoint,
        "char": chr(codepoint),
        "iou": metrics.iou,
        "ink_fraction": metrics.original.ink_fraction,
        "ink_components_8": metrics.original.ink_components_8,
        "enclosed_spaces_4": metrics.original.enclosed_spaces_4,
        "svg_ink_components_8": metrics.reconstructed.ink_components_8,
        "svg_enclosed_spaces_4": metrics.reconstructed.enclosed_spaces_4,
        "component_count_changed": metrics.component_count_changed,
        "enclosed_space_count_changed": metrics.enclosed_space_count_changed,
        "topology_changed": metrics.component_count_changed or metrics.enclosed_space_count_changed,
        "boundary_displacement_mean_px": metrics.boundary_displacement_mean_px,
        "boundary_displacement_p95_px": metrics.boundary_displacement_p95_px,
    }


def _stroke_count(unihan: dict[int, dict[str, Any]], codepoint: int) -> int | None:
    values = unihan.get(codepoint, {}).get("kTotalStrokes")
    if not values:
        return None
    value = values[0] if isinstance(values, (tuple, list)) else values
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _stratum(strokes: int | None) -> str:
    if strokes is None:
        return "unknown"
    if strokes <= 5:
        return "1-5"
    if strokes <= 10:
        return "6-10"
    if strokes <= 15:
        return "11-15"
    if strokes <= 20:
        return "16-20"
    return "21+"


def _sample_indices(strokes: list[int | None], n: int | None) -> list[int]:
    """Sample each stroke band in turn, preserving the cache index of each glyph."""
    if n is None or n >= len(strokes):
        return list(range(len(strokes)))
    if n < 1:
        raise ValueError("sample_size must be positive")
    groups = defaultdict(list)
    for index, count in enumerate(strokes):
        groups[_stratum(count)].append(index)
    rng = random.Random(DEFAULT_SEED)
    for indices in groups.values():
        rng.shuffle(indices)
    chosen = []
    while len(chosen) < n:
        for indices in groups.values():
            if indices and len(chosen) < n:
                chosen.append(indices.pop())
    return sorted(chosen)


def _percentile_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "iou",
        "ink_fraction",
        "ink_components_8",
        "boundary_displacement_mean_px",
        "boundary_displacement_p95_px",
    )
    table: dict[str, Any] = {}
    for label in ("1-5", "6-10", "11-15", "16-20", "21+", "unknown", "all"):
        subset = rows if label == "all" else [row for row in rows if row["stroke_stratum"] == label]
        stats = {"n": len(subset)}
        for key in ("component_count_changed", "enclosed_space_count_changed", "topology_changed"):
            stats[f"{key}_fraction"] = sum(row[key] for row in subset) / len(subset) if subset else None
        for field in fields:
            values = np.asarray([row[field] for row in subset], dtype=np.float64)
            stats[field] = (
                {str(q): float(np.percentile(values, q)) for q in (0.5, 5, 25, 50, 75, 95, 99.5)}
                if len(values)
                else {}
            )
        table[label] = stats
    return table


def _write_worst_sheet(
    records: list[dict[str, Any]], out_path: Path, cache: SDFCacheReader,
    renderer: GlyphSDFRenderer, limit: int = 24,
) -> None:
    worst = sorted(records, key=lambda row: (not row["topology_changed"], row["iou"]))[:limit]
    cell_w, cell_h = 3 * 150, 190
    columns = 3
    rows_n = max(1, (len(worst) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_w, rows_n * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    # Reconstruct just the examples we need. Retaining a pair of 512² masks
    # for every glyph would use over 14 GiB for the full population.
    for i, item in enumerate(worst):
        original, reconstructed = _masks(
            renderer, item["codepoint"], cache[item["glyph_cache_idx"]][0],
        )
        x, y = (i % columns) * cell_w, (i // columns) * cell_h
        orig = Image.fromarray(original.astype(np.uint8) * 255).resize((128, 128))
        recon = Image.fromarray(reconstructed.astype(np.uint8) * 255).resize((128, 128))
        # Max pooling makes single-pixel losses and gains visible at display size.
        diff = np.zeros((*original.shape, 3), dtype=np.uint8)
        diff[original & reconstructed] = (60, 60, 60)
        diff[original & ~reconstructed] = (255, 80, 80)
        diff[~original & reconstructed] = (60, 180, 255)
        k = renderer.config.supersample
        size = renderer.config.size
        diff = Image.fromarray(diff.reshape(size, k, size, k, 3).max(axis=(1, 3))).resize((128, 128))
        sheet.paste(orig.convert("RGB"), (x, y + 28))
        sheet.paste(recon.convert("RGB"), (x + 145, y + 28))
        sheet.paste(diff, (x + 290, y + 28))
        caption = (
            f"U+{item['codepoint']:04X}    IoU {item['iou']:.4f}    "
            f"Enclosed spaces {item['enclosed_spaces_4']} to {item['svg_enclosed_spaces_4']}    "
            f"Components {item['ink_components_8']} to {item['svg_ink_components_8']}"
        )
        draw.text((x + 2, y + 4), caption, fill="black")
        for j, title in enumerate(("Font", "SVG", "Red lost, blue gained")):
            draw.text((x + 145 * j, y + 160), title, fill="black")
    sheet.save(out_path)


def build_report(
    sdf_cache: str | Path = DEFAULT_CACHE_PREFIX,
    *,
    font_path: str | Path = DEFAULT_FONT,
    output_dir: str | Path = "outputs/sdf-roundtrip",
    sample_size: int | None = None,
    workers: int = 1,
    unihan_path: str | Path = "data/unihan.p",
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    cache = SDFCacheReader(sdf_cache)
    codepoints = cache.metadata["codepoints"]
    digest = hashlib.sha256(Path(font_path).read_bytes()).hexdigest()
    if digest != cache.metadata["font_sha256"]:
        raise ValueError("The specified font does not match the SDF cache")
    config = SDFConfig(
        size=cache.shape[-1], margin_px=cache.metadata["margin_px"],
        supersample=cache.metadata.get("supersample", 4), clamp_px=cache.metadata["clamp_px"],
    )
    with Path(unihan_path).open("rb") as stream:
        unihan = pickle.load(stream)
    strokes = [_stroke_count(unihan, cp) for cp in codepoints]
    indices = _sample_indices(strokes, sample_size)
    items = ((codepoints[i], cache[i][0]) for i in indices)
    initargs = (str(font_path), config)
    if workers == 1:
        _report_init(*initargs)
        context = nullcontext()
    else:
        context = mp.get_context("spawn").Pool(
            workers, initializer=_report_init, initargs=initargs,
        )
    records = []
    with context as pool:
        results = map(_report_one, items) if pool is None else pool.imap(_report_one, items)
        for i, result in zip(indices, results, strict=True):
            result.update(glyph_cache_idx=i, total_strokes=strokes[i], stroke_stratum=_stratum(strokes[i]))
            records.append(result)

    topology_changed = [row for row in records if row["topology_changed"]]
    dense = [row for row in records if (row["total_strokes"] or 0) >= 16]
    dense_changed = [row for row in dense if row["topology_changed"]]
    report = {
        "n": len(records),
        "topology_changed_n": len(topology_changed),
        "topology_changed_fraction": len(topology_changed) / len(records) if records else 0.0,
        "dense_n": len(dense),
        "dense_topology_changed_n": len(dense_changed),
        "dense_topology_changed_fraction": len(dense_changed) / len(dense) if dense else None,
        "dense_topology_fallback_trigger": bool(dense and len(dense_changed) / len(dense) > 0.02),
        "strata_percentiles": _percentile_table(records),
        "glyphs": records,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "roundtrip_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_worst_sheet(records, output_dir / "worst_cases.png", cache, GlyphSDFRenderer(*initargs))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf-cache", default=str(DEFAULT_CACHE_PREFIX))
    parser.add_argument("--font", default=str(DEFAULT_FONT))
    parser.add_argument("--out", default="outputs/sdf-roundtrip")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--unihan", default="data/unihan.p")
    args = parser.parse_args()
    report = build_report(
        args.sdf_cache,
        font_path=args.font,
        output_dir=default_output_dir(args.out),
        sample_size=args.sample_size,
        workers=args.workers,
        unihan_path=args.unihan,
    )
    print(f"Glyphs: {report['n']}")
    print(f"Topology changes: {report['topology_changed_n']} ({report['topology_changed_fraction']:.2%})")
    print(f"16+ stroke topology changes: {report['dense_topology_changed_n']} / {report['dense_n']}")
    print(f"Fallback trigger: {report['dense_topology_fallback_trigger']}")


if __name__ == "__main__":
    main()
