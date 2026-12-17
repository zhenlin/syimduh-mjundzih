"""Build a self-contained HTML gallery and PNG sheet from flow sample runs."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sdmd.glyph.sdf import DEFAULT_FONT
from sdmd.glyph.vectorise import rasterise_svg
from sdmd.phonology.inventory import mandarin_readings
from sdmd.phonology.script import load_unihan


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if DEFAULT_FONT.exists():
        try:
            return ImageFont.truetype(str(DEFAULT_FONT), size)
        except OSError:
            pass
    return ImageFont.load_default()


def _unihan_readings(codepoint: int | None, unihan: Any) -> list[str]:
    if codepoint is None or unihan is None:
        return []
    entry = unihan.get(f"U+{int(codepoint):04X}", unihan.get(int(codepoint), {}))
    return list(mandarin_readings(entry)) if isinstance(entry, dict) else []


def _samples_from_input(directory: Path, source_index: int, unihan: Any) -> list[dict[str, Any]]:
    sampling = _read_json(directory / "sampling.json")
    evaluation = _read_json(directory / "eval_summary.json")
    if not isinstance(sampling.get("samples"), dict):
        raise ValueError(f"sampling.json in {directory} has no samples object")
    sampled = sampling["samples"].get("samples", [])
    evaluated = evaluation.get("samples", [])
    eval_by_index = {int(row.get("index", i)): row for i, row in enumerate(evaluated)}
    results = []
    for i, row in enumerate(sampled):
        index = int(row.get("index", i))
        if index not in eval_by_index:
            raise ValueError(f"sample #{index:04d} in {directory} has no evaluation record")
        record = eval_by_index[index]
        svg_name = row.get("svg") or record.get("svg") or f"sample_{index:04d}.svg"
        svg_path = directory / str(svg_name)
        if not svg_path.is_file():
            raise FileNotFoundError(f"sample #{index:04d} SVG is missing: {svg_path}")
        svg = svg_path.read_text(encoding="utf-8")
        if 'viewBox="0 0 512 512"' not in svg and "viewBox='0 0 512 512'" not in svg:
            raise ValueError(f"{svg_path} is not an original 512 viewBox SVG")
        target = row.get("target_strokes", record.get("target_strokes"))
        reader = record.get("reader") or {}
        top5 = reader.get("top5") or []
        orientation = record.get("orientation") or {}
        novelty = record.get("novelty") or {}
        nearest = orientation.get("char") or novelty.get("nearest_char")
        nearest_score = orientation.get("score")
        neighbour_metric = "orientation score" if nearest_score is not None else "overlap IoU"
        if nearest_score is None:
            nearest_score = novelty.get("max_iou")
        nearest_codepoint = orientation.get("codepoint")
        if nearest_codepoint is None:
            nearest_codepoint = novelty.get("nearest_codepoint")
        shape = record.get("shape") or {}
        failures = list(shape.get("failure_reasons") or [])
        well_formed = bool(record.get("well_formed", shape.get("well_formed", row.get("valid", True))))
        if not well_formed and not failures:
            failures = ["shape check failed"]
        coherence = record.get("coherence") or {}
        top1 = top5[0] if top5 else {}
        cutoff = evaluation.get("readability_cutoff")
        top5_mass = reader.get("top5_mass")
        passes_cutoff = reader.get("passes_cutoff", cutoff is not None and top5_mass is not None and top5_mass >= cutoff)
        results.append({
            "source_index": source_index,
            "index": index,
            "svg": svg,
            "target_strokes": target,
            "top1": top1.get("syllable"),
            "top1_prob": top1.get("prob"),
            "top5": top5,
            "top5_mass": top5_mass,
            "nearest": nearest,
            "nearest_score": nearest_score,
            "neighbour_metric": neighbour_metric,
            "nearest_codepoint": nearest_codepoint,
            "nearest_readings": _unihan_readings(nearest_codepoint, unihan),
            "inventive": bool(record.get("inventive", False)),
            "readable": bool(record.get("readable", False)),
            "passes_cutoff": passes_cutoff,
            "well_formed": well_formed,
            "failures": failures,
            "coherent": coherence.get("is_coherent"),
            "complexity_band": coherence.get("complexity_band"),
        })
    if not results:
        raise ValueError(f"no sample records found in {directory}")
    return results


def _stroke_text(value: Any) -> str:
    if value is None:
        return "no stroke target"
    count = int(value)
    if count == 1:
        return "target 1 stroke"
    return "target 32+ strokes" if count >= 32 else f"target {count} strokes"


def _title(record: dict[str, Any]) -> str:
    return f"Run {record['source_index'] + 1} · #{record['index']:04d} · {_stroke_text(record['target_strokes'])}"


def _coherence_text(record: dict[str, Any]) -> str:
    coherence = record["coherent"]
    result = "unmeasured" if coherence is None else ("coherent" if coherence else "incoherent")
    if record["complexity_band"]:
        labels = {"long_tail": "long tail", "high_perimeter": "high perimeter"}
        band = labels.get(record["complexity_band"], str(record["complexity_band"]).replace("_", " "))
        result += f" · {band}"
    return result


def _png_lines(record: dict[str, Any]) -> list[str]:
    pinyin = record["top1"] or "unscored"
    if record["top1_prob"] is not None:
        pinyin += f" {float(record['top1_prob']):.3f}"
    nearest = record["nearest"] or "no nearest match"
    if record["nearest_score"] is not None:
        nearest += f" {float(record['nearest_score']):.3f}"
    band = _coherence_text(record)
    status = "high" if record["passes_cutoff"] else "low"
    mass = "unscored" if record["top5_mass"] is None else f"{float(record['top5_mass']):.3f}"
    return [_title(record), f"Prediction · {pinyin}", f"Top-five mass {mass} · {status}",
            f"Nearest · {nearest}", f"Contour · {band}"]


def _draw_centred(draw: ImageDraw.ImageDraw, text: str, centre_x: int, y: int,
                  max_width: int, font: ImageFont.ImageFont) -> int:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for line in lines:
        draw.text((centre_x - draw.textlength(line, font=font) / 2, y), line,
                  fill=(25, 25, 25), font=font)
        y += 20
    return y


def _write_sheet(records: list[dict[str, Any]], path: Path) -> None:
    cols = 16 if len(records) > 128 else 8
    cell_w, cell_h, image_size = 344, 340, 180
    rows = (len(records) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(15)
    for i, record in enumerate(records):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        mask = rasterise_svg(record["svg"], size=512)
        glyph = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).resize(
            (image_size, image_size), Image.Resampling.LANCZOS
        )
        sheet.paste((20, 20, 20), (x + (cell_w - image_size) // 2, y + 4), glyph)
        label_y = y + image_size + 12
        for line in _png_lines(record):
            label_y = _draw_centred(draw, line, x + cell_w // 2, label_y, cell_w - 28, font)
    sheet.save(path)


def _top5_markup(record: dict[str, Any]) -> str:
    if not record["top5"]:
        return "No reader prediction recorded"
    return " · ".join(
        f"{html.escape(str(item.get('syllable', '?')))} {float(item.get('prob', 0.0)):.3f}"
        for item in record["top5"]
    )


def _write_html(records: list[dict[str, Any]], path: Path) -> None:
    cards = []
    for record in records:
        title = _title(record)
        high_low = "high" if record["passes_cutoff"] else "low"
        classes = ["inventive" if record["inventive"] else "ordinary",
                   "readable" if record["readable"] else "unreadable",
                   "failure" if record["failures"] else "shape-pass",
                   "high-perimeter" if record["complexity_band"] in {"long_tail", "high_perimeter"} else "other-perimeter",
                   "strokes-17-plus" if record["target_strokes"] is not None and int(record["target_strokes"]) >= 17 else "strokes-under-17"]
        pinyin = html.escape(record["top1"] or "unscored")
        pinyin_prob = (f" {float(record['top1_prob']):.3f}"
                       if record["top1_prob"] is not None else "")
        nearest = html.escape(str(record["nearest"] or "none recorded"))
        if record["nearest_codepoint"] is not None:
            nearest += f" U+{int(record['nearest_codepoint']):04X}"
        if record["nearest_readings"]:
            nearest += " · Mandarin " + html.escape(", ".join(record["nearest_readings"]))
        if record["nearest_score"] is not None:
            nearest += f" · {html.escape(record['neighbour_metric'])} {float(record['nearest_score']):.3f}"
        data = base64.b64encode(record["svg"].encode("utf-8")).decode("ascii")
        failures = ", ".join(record["failures"]) or "none"
        top5_mass = "unscored" if record["top5_mass"] is None else f"{float(record['top5_mass']):.3f}"
        cards.append(
            f'<article class="card {" ".join(classes)}">'
            f'<img alt="Generated glyph {html.escape(title)}" src="data:image/svg+xml;base64,{data}">'
            f'<h2>{html.escape(title)} <span class="tag-{high_low}">{high_low} reader score</span></h2>'
            f'<div class="meta"><b>Top prediction</b> {pinyin}{pinyin_prob}<br>'
            f'<b>Reader top-five mass</b> {top5_mass}<br><b>Top five</b> {_top5_markup(record)}<br>'
            f'<b>Nearest</b> {nearest}<br><b>Contour</b> {html.escape(_coherence_text(record))}<br>'
            f'<b>Cutoff pass</b> {"yes" if record["passes_cutoff"] else "no"}<br>'
            f'<b>Readable</b> {"yes" if record["readable"] else "no"}<br>'
            f'<b>Shape</b> {"pass" if not record["failures"] else html.escape(failures)}</div></article>'
        )
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Flow sample gallery</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f2;color:#252525;font:14px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:14px 4vw;z-index:2}
h1{font-size:21px;margin:0 0 3px}.note{color:#666;margin:0 0 10px}.filters{display:flex;gap:8px;flex-wrap:wrap}
button{border:1px solid #bbb;background:#fafafa;border-radius:20px;padding:6px 12px;cursor:pointer}
button.active{background:#262626;color:#fff}.count{opacity:.75}.grid{padding:18px 4vw;display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.card{background:white;border:1px solid #e2e2df;border-radius:9px;padding:9px;min-width:0}.card img{display:block;width:100%;aspect-ratio:1;background:#fff;object-fit:contain}
h2{font-size:12px;margin:7px 0}.tag-high,.tag-low{font-size:10px;padding:2px 5px;border-radius:8px}.tag-high{background:#dff2e4;color:#145b28}.tag-low{background:#f5e9c9;color:#604400}
.meta{font-size:11px;color:#555;overflow-wrap:anywhere}.meta b{color:#333}.hidden{display:none}
</style><header><h1>Flow sample gallery</h1><p class="note">Predictions and diagnostics are tentative model outputs. No human readings were collected.
The stroke target is a prompt. High perimeter means more than 1,350 ink boundary edges.</p>
<div class="filters"><button class="active" data-filter="all">All <span class="count"></span></button>
<button data-filter="inventive">Inventive <span class="count"></span></button><button data-filter="readable">Reader-selected <span class="count"></span></button>
<button data-filter="failure">Shape failures <span class="count"></span></button>
<button data-filter="high-perimeter">High perimeter <span class="count"></span></button>
<button data-filter="strokes-17-plus">17+ target strokes <span class="count"></span></button></div></header>
<main class="grid">__CARDS__</main><script>
const buttons=[...document.querySelectorAll('button[data-filter]')], cards=[...document.querySelectorAll('.card')];
function updateCounts(){buttons.forEach(b=>{const f=b.dataset.filter;const n=f==='all'?cards.length:cards.filter(c=>c.classList.contains(f)).length;b.querySelector('.count').textContent='('+n+')';});}
buttons.forEach(b=>b.addEventListener('click',()=>{buttons.forEach(x=>x.classList.toggle('active',x===b));
const f=b.dataset.filter;cards.forEach(c=>c.classList.toggle('hidden',f!=='all'&&!c.classList.contains(f)));}));updateCounts();
</script></html>"""
    path.write_text(document.replace("__CARDS__", "\n".join(cards)), encoding="utf-8")


def build_gallery(inputs: list[Path], out_dir: Path) -> tuple[Path, Path]:
    if not inputs:
        raise ValueError("at least one input directory is required")
    try:
        unihan = load_unihan()
    except (OSError, ValueError):
        unihan = None
    records = []
    for index, directory in enumerate(inputs):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        records.extend(_samples_from_input(directory, index, unihan))
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path, png_path = out_dir / "gallery.html", out_dir / "sheet.png"
    _write_html(records, html_path)
    _write_sheet(records, png_path)
    return html_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    build_gallery(args.inputs, args.out_dir)


if __name__ == "__main__":
    main()
