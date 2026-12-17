"""Build an aligned, self-contained visual comparison for the v2.2 study."""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Any


_V22_COLUMNS = (
    ("24k-empirical", "v2.2 at 24k · empirical strokes · CFG 1.0"),
    ("40k-empirical-cfg1", "v2.2 at 40k · empirical strokes · CFG 1.0"),
    ("40k-empirical-cfg135", "v2.2 at 40k · empirical strokes · CFG 1.35"),
    ("40k-strokes-none", "v2.2 at 40k · no stroke conditioning · CFG 1.0"),
)
_FOCUS_IDS = (35, 36, 37, 45, 46, 57)


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _sample_entries(directory: Path, *, require_eval: bool) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    sampling = _read_json(directory / "sampling.json")
    samples_meta = sampling.get("samples")
    entries = samples_meta.get("samples") if isinstance(samples_meta, dict) else None
    count = samples_meta.get("count") if isinstance(samples_meta, dict) else None
    if not isinstance(entries, list) or count != len(entries):
        raise ValueError(f"invalid sample list/count in {directory / 'sampling.json'}")
    if len(entries) != 64:
        raise ValueError(f"expected 64 samples in {directory}, found {len(entries)}")
    if any(not isinstance(item, dict) or item.get("index") != i for i, item in enumerate(entries)):
        raise ValueError(f"sample indices in {directory} must be exactly 0..63 in order")

    eval_entries: list[dict[str, Any]] = []
    if require_eval:
        evaluation = _read_json(directory / "eval_summary.json")
        eval_entries = evaluation.get("samples")
        if not isinstance(eval_entries, list) or len(eval_entries) != len(entries):
            raise ValueError(f"evaluation summary in {directory} must contain 64 samples")
        if any(not isinstance(item, dict) or item.get("index") != i for i, item in enumerate(eval_entries)):
            raise ValueError(f"evaluation indices in {directory} must be exactly 0..63 in order")
    return sampling, entries, eval_entries


def _svg_data(directory: Path, entry: dict[str, Any]) -> str:
    svg_name = entry.get("svg")
    if not isinstance(svg_name, str) or not svg_name:
        raise ValueError(f"sample {entry.get('index')} in {directory} has no SVG path")
    path = (directory / svg_name).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as exc:
        raise ValueError(f"SVG path escapes sample directory: {svg_name!r}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{payload}"


def _metric(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        percent = 100.0 * float(value)
        return f"{percent:.2f}%" if math.isfinite(percent) else "n/a"
    except (TypeError, ValueError):
        return "n/a"


def _v22_cell(directory: Path, entry: dict[str, Any], evaluation: dict[str, Any], title: str) -> str:
    coherence = evaluation.get("coherence") or {}
    target = evaluation.get("target_strokes", entry.get("target_strokes"))
    if target is None:
        target_text = "No stroke target"
    else:
        try:
            stroke_count = int(target)
            label = "32+" if stroke_count >= 32 else str(stroke_count)
            target_text = "Target 1 stroke" if stroke_count == 1 else f"Target {label} strokes"
        except (TypeError, ValueError):
            target_text = "No stroke target"
    edge_px = coherence.get("edge_px")
    edge_text = "n/a" if edge_px is None else html.escape(str(edge_px))
    fraction = _metric(coherence.get("raw_low_grad_frac"))
    src = _svg_data(directory, entry)
    return (
        f'<td class="sample-cell"><figure title="{html.escape(title, quote=True)}">'
        f'<img loading="lazy" src="{src}" alt="{html.escape(title, quote=True)} sample {entry["index"]:04d}">'
        f'<figcaption>{html.escape(target_text)}<br>Boundary edges {edge_text}<br>Shallow gradient {fraction}</figcaption>'
        "</figure></td>"
    )


def _baseline_cell(directory: Path, entry: dict[str, Any], title: str) -> str:
    src = _svg_data(directory, entry)
    return (
        f'<td class="sample-cell"><figure title="{html.escape(title, quote=True)}">'
        f'<img loading="lazy" src="{src}" alt="{html.escape(title, quote=True)} sample {entry["index"]:04d}">'
        "<figcaption>v2.1 reference</figcaption></figure></td>"
    )


def write_comparison(root: Path, *, baseline: Path | None = None) -> Path:
    """Write an aligned 64-row visual comparison and return its HTML path.

    SVGs are embedded as data URIs, so the returned HTML can be moved or shared
    without relying on generated sample directories remaining beside it.
    """
    root = Path(root).resolve()
    directories = {name: root / name for name, _ in _V22_COLUMNS}
    loaded = {
        name: _sample_entries(directory, require_eval=True)
        for name, directory in directories.items()
    }

    reference_name = next(iter(directories))
    reference_sampling = loaded[reference_name][0]
    common = {
        "seed": reference_sampling.get("seed"),
        "batch_size": reference_sampling.get("batch_size"),
        "count": (reference_sampling.get("samples") or {}).get("count"),
    }
    for name, (sampling, _, _) in loaded.items():
        values = {
            "seed": sampling.get("seed"),
            "batch_size": sampling.get("batch_size"),
            "count": (sampling.get("samples") or {}).get("count"),
        }
        if values != common:
            raise ValueError(f"study set {name} is not aligned by seed, batch size and count: {values} != {common}")

    baseline_data = None
    baseline_title = None
    if baseline is not None:
        baseline = Path(baseline).resolve()
        baseline_sampling, baseline_entries, _ = _sample_entries(baseline, require_eval=False)
        baseline_common = {
            "seed": baseline_sampling.get("seed"),
            "batch_size": baseline_sampling.get("batch_size"),
            "count": (baseline_sampling.get("samples") or {}).get("count"),
        }
        if baseline_common != common:
            raise ValueError(f"baseline is not matched by seed, batch size and count: {baseline_common} != {common}")
        baseline_data = (baseline, baseline_entries)
        baseline_step = baseline_sampling.get("global_step", "unknown")
        baseline_title = f"v2.1 baseline at step {baseline_step}"

    columns: list[str] = []
    if baseline_data is not None:
        columns.append(f'<th scope="col">{html.escape(baseline_title or "v2.1 baseline")}</th>')
    columns.extend(f'<th scope="col">{html.escape(title)}</th>' for _, title in _V22_COLUMNS)

    rows: list[str] = []
    for index in range(64):
        sample_id = f"{index:04d}"
        row_cells = [f'<th scope="row">{sample_id}</th>']
        if baseline_data is not None:
            base_dir, base_entries = baseline_data
            row_cells.append(_baseline_cell(base_dir, base_entries[index], baseline_title or "v2.1 baseline"))
        for name, title in _V22_COLUMNS:
            directory = directories[name]
            _, entries, eval_entries = loaded[name]
            row_cells.append(_v22_cell(directory, entries[index], eval_entries[index], title))
        rows.append(f'<tr id="sample-{sample_id}">' + "".join(row_cells) + "</tr>")

    focus_links = " ".join(
        f'<a href="#sample-{index:04d}">{index:04d}</a>' for index in _FOCUS_IDS
    )
    comparison_note = (
        f"Matched seed {html.escape(str(common['seed']))}, batch size "
        f"{html.escape(str(common['batch_size']))}, and {html.escape(str(common['count']))} samples. "
        "Each row keeps the same sample index across checkpoints and CFG settings."
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>v2.2 matched-noise comparison</title>
<style>
:root {{ color-scheme: light; font-family: system-ui, sans-serif; }}
body {{ margin: 1rem; color: #202124; background: #fff; }}
h1 {{ font-size: 1.4rem; margin-bottom: .35rem; }}
.note {{ max-width: 70rem; line-height: 1.45; }}
.focus {{ margin: .8rem 0 1rem; }}
.focus a {{ margin-right: .5rem; }}
.table-wrap {{ overflow: auto; max-height: 88vh; border: 1px solid #bbb; }}
table {{ border-collapse: separate; border-spacing: 0; table-layout: fixed; min-width: 960px; }}
th, td {{ border-right: 1px solid #ddd; border-bottom: 1px solid #ddd; padding: .4rem; vertical-align: top; }}
thead th {{ position: sticky; top: 0; z-index: 3; background: #f1f3f4; min-width: 164px; text-align: left; }}
thead th:first-child {{ left: 0; z-index: 5; min-width: 3.5rem; }}
tbody th {{ position: sticky; left: 0; z-index: 2; background: #f8f9fa; text-align: right; }}
tbody tr {{ scroll-margin-top: 7rem; }}
tbody tr:target {{ outline: 3px solid #1769aa; outline-offset: -3px; }}
figure {{ margin: 0; width: 152px; }}
img {{ display: block; width: 144px; height: 144px; object-fit: contain; background: #fafafa; }}
figcaption {{ margin-top: .3rem; font-size: .72rem; line-height: 1.4; color: #444; }}
</style>
</head>
<body>
<h1>v2.2 matched-noise visual comparison</h1>
<p class="note">{comparison_note} SVGs are embedded in this file. Each v2.2 cell reports its target stroke count, boundary-edge count, and raw shallow-gradient share.</p>
<nav class="focus" aria-label="Focus sample links"><strong>Inspect draws</strong> {focus_links} <span>(invented components and dense examples from v2.1)</span></nav>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Sample ID</th>{''.join(columns)}</tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div>
</body>
</html>
"""
    output = root / "comparison.html"
    output.write_text(document, encoding="utf-8")
    return output
