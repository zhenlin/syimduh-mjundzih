"""Compare the four matched structural-reader arms and apply gate G-SR (v3c, WP 2a).

Arms are passed in the order A, B, C, D: dino/full, dino/mixed, random/full, random/mixed.
Each run directory needs ``config.json``, ``training_summary.json``, ``best.pt`` and
``latest.pt``. Checkpoints carry ``model``, ``config`` and ``epoch``. Every arm is
checked against the structural data manifest before any checkpoint is loaded.

Outputs under the run directory ($SDMD_RUN_DIR when set, otherwise --out-dir):
``comparison.json``, ``selection.json`` and a self-contained ``report.html``. Pass
``--mmah-dictionary`` and ``--mmah-graphics`` to measure localisation. Without them that
diagnostic is reported as unmeasured. Nothing here trains a model or downloads weights.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch

from sdmd.eval import structural as S
from sdmd.eval.component_masks import load_mmah
from sdmd.flow_data import sha256_file
from sdmd.glyph.cache import DEFAULT_CACHE_PREFIX, SDFCacheReader, cache_paths
from sdmd.model.device import DEFAULT_SEED, default_output_dir, resolve_device
from sdmd.model.structural_reader import DINO_MODEL_NAME, ENCODER_IMG_SIZE, StructuralReader
from sdmd.structural_data import SPLITS, VALIDATION_SPLITS, StructuralData, load_structural_data
from sdmd.types import MMAH_DICTIONARY_PATH, MMAH_GRAPHICS_PATH

ARM_SPECS: dict[str, tuple[str, str]] = {
    "A": ("dino", "full"),
    "B": ("dino", "mixed"),
    "C": ("random", "full"),
    "D": ("random", "mixed"),
}
COMPARISONS: tuple[tuple[str, str], ...] = (("B", "A"), ("D", "C"), ("A", "C"), ("B", "D"))
BOOTSTRAP_METRICS: tuple[str, ...] = ("layout", "P", "F", "pairwise_P")
PAIRED_KEYS = ("seed", "epochs", "batch_size", "microbatch")
BACKBONE_KEY = "initial_backbone_sha256"
HEAD_KEY = "initial_head_sha256"
ROW_ORDER_KEYS = ("row_order_sha256", "validation_row_order_sha256")
SDF_META_KEY = "sdf_128_shs_tc_regular.meta.json"
DEFAULT_OUT = Path("runs/structural-compare")


class ComparisonError(ValueError):
    """An arm, checkpoint or data input does not match the comparison contract."""


@dataclass(frozen=True)
class ArmRun:
    letter: str
    init: str
    objective: str
    run_dir: Path
    config: dict[str, Any]
    summary: dict[str, Any]
    best_path: Path
    latest_path: Path
    best_sha256: str
    latest_sha256: str


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ComparisonError(f"missing {path.name}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def row_order_sha256(data: StructuralData) -> str:
    """Hash of the ordered ``(split, codepoint, cache index)`` rows, the basis of every metric."""
    payload = [[row["split"], row["codepoint"], row["cache_index"]] for row in data.rows]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_sdf_cache(prefix: Path, data: StructuralData) -> SDFCacheReader:
    """Verify the SDF metadata against the data manifest and the row codepoints against the cache."""
    _, meta_path = cache_paths(prefix)
    recorded = data.manifest["sources"]["flow_inputs_sha256"].get(SDF_META_KEY)
    if recorded is None:
        raise ComparisonError("the structural data manifest does not record the SDF metadata hash")
    if sha256_file(meta_path) != recorded:
        raise ComparisonError("SDF cache metadata does not match the structural data manifest")
    cache = SDFCacheReader(prefix)
    codepoints = [int(cp) for cp in cache.metadata["codepoints"]]
    for row in data.rows:
        if not 0 <= row["cache_index"] < len(codepoints) or codepoints[row["cache_index"]] != row["codepoint"]:
            raise ComparisonError(f"SDF cache index {row['cache_index']} does not hold U+{row['codepoint']:04X}")
    return cache


def make_sdf_lookup(cache: SDFCacheReader) -> Callable[[Sequence[int]], np.ndarray]:
    def lookup(indices: Sequence[int]) -> np.ndarray:
        index = np.asarray(list(indices), dtype=np.int64)
        if index.size == 0:
            return np.zeros((0, 1, S.GLYPH_SIZE, S.GLYPH_SIZE), dtype=np.float32)
        return np.asarray(cache.array[index], dtype=np.float32).reshape(-1, 1, S.GLYPH_SIZE, S.GLYPH_SIZE)

    return lookup


def load_arm(letter: str, run_dir: Path, *, data_sha256: str, row_sha256: str) -> ArmRun:
    """Read and check one arm's run directory. Checkpoints are not loaded here."""
    if letter not in ARM_SPECS:
        raise ComparisonError(f"unknown arm {letter!r}")
    init, objective = ARM_SPECS[letter]
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ComparisonError(f"arm {letter}: {run_dir.name} is not a run directory")
    config = _read_json(run_dir / "config.json")
    summary = _read_json(run_dir / "training_summary.json")
    for label, payload in (("config", config), ("training summary", summary)):
        if "init" in payload and payload["init"] != init:
            raise ComparisonError(f"arm {letter}: {label} init {payload['init']!r}, expected {init!r}")
        if "objective" in payload and payload["objective"] != objective:
            raise ComparisonError(f"arm {letter}: {label} objective {payload['objective']!r}, expected {objective!r}")
        if "data_manifest_sha256" in payload and payload["data_manifest_sha256"] != data_sha256:
            raise ComparisonError(f"arm {letter}: data manifest hash does not match {label}")
        if "splits" in payload and list(payload["splits"]) != list(SPLITS):
            raise ComparisonError(f"arm {letter}: splits {payload['splits']} differ from {list(SPLITS)}")
        for key in ROW_ORDER_KEYS:
            if key in payload and payload[key] != row_sha256:
                raise ComparisonError(f"arm {letter}: {label} row ordering differs from the structural data")
    if config.get("data_manifest_sha256") != data_sha256:
        raise ComparisonError(f"arm {letter}: data manifest hash does not match the structural data")
    best_path, latest_path = run_dir / "best.pt", run_dir / "latest.pt"
    for path in (best_path, latest_path):
        if not path.is_file():
            raise ComparisonError(f"arm {letter}: missing {path.name}")
    return ArmRun(letter, init, objective, run_dir, config, summary, best_path, latest_path,
                  sha256_file(best_path), sha256_file(latest_path))


def check_arm_set(arms: Mapping[str, ArmRun]) -> None:
    """Reject duplicated run directories and arm pairs whose starting weights or schedule differ."""
    directories = [arm.run_dir.resolve() for arm in arms.values()]
    if len(set(directories)) != len(directories):
        raise ComparisonError("the four arms must be distinct run directories")
    for first, second in (("A", "B"), ("C", "D")):
        for key in (BACKBONE_KEY, HEAD_KEY):
            left = arms[first].summary.get(key, arms[first].config.get(key))
            right = arms[second].summary.get(key, arms[second].config.get(key))
            if left is not None and right is not None and left != right:
                raise ComparisonError(f"arms {first} and {second} do not start from the same {key}")
    if arms["A"].summary.get(BACKBONE_KEY) is not None and arms["A"].summary.get(BACKBONE_KEY) == \
            arms["C"].summary.get(BACKBONE_KEY):
        raise ComparisonError("the pretrained and random arms share an initial backbone")
    for key in PAIRED_KEYS:
        values = {arm.config[key] for arm in arms.values() if key in arm.config}
        if len(values) > 1:
            raise ComparisonError(f"arms disagree on {key}: {sorted(values)}")


def load_checkpoint(arm: ArmRun, which: str, *, data_sha256: str) -> dict[str, Any]:
    """Load ``best`` or ``latest`` and check its keys and configuration.

    Checkpoints are local outputs of this project's trainer, so full unpickling is
    allowed (``weights_only=False``). The trainer stores RNG state as NumPy arrays.
    """
    path = arm.best_path if which == "best" else arm.latest_path
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not {"model", "config", "epoch"} <= set(payload):
        raise ComparisonError(f"arm {arm.letter}: {path.name} lacks model, config and epoch")
    config = payload["config"]
    if config.get("data_manifest_sha256") != data_sha256:
        raise ComparisonError(f"arm {arm.letter}: {path.name} was trained on other data")
    if config.get("init") != arm.init or config.get("objective") != arm.objective:
        raise ComparisonError(f"arm {arm.letter}: {path.name} has the wrong init or objective")
    return payload


def build_reader(data: StructuralData, payload: Mapping[str, Any], device: torch.device) -> StructuralReader:
    """Build the reader around an untrained timm ViT-S/14 and load the checkpoint weights."""
    backbone = timm.create_model(DINO_MODEL_NAME, pretrained=False, num_classes=0, img_size=ENCODER_IMG_SIZE)
    reader = StructuralReader(
        operators=data.vocab["operators"],
        arity=data.vocab["arity"],
        query_table=[(root, int(position)) for root, position in data.vocab["query_table"]],
        num_children=len(data.vocab["children"]),
        backbone=backbone,
        init=payload["config"]["init"],
    )
    reader.load_state_dict(payload["model"], strict=True)
    return reader.to(device).eval()


def _clean(value: Any) -> Any:
    """Make a structure JSON-safe: NumPy scalars to Python, and NaN or infinity to ``None``."""
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _points(result: Mapping[str, Any]) -> dict[str, Any]:
    def pp(value: float | None) -> float | None:
        return None if value is None else 100.0 * value

    return {
        "estimate_pp": pp(result["estimate"]),
        "ci_low_pp": pp(result["ci_low"]),
        "ci_high_pp": pp(result["ci_high"]),
        "valid_draws": result["valid_draws"],
        "draws": result["draws"],
    }


def paired_comparisons(units: Mapping[str, Mapping[str, Mapping[str, S.Units]]], *,
                       draws: int, seed: int) -> dict[str, Any]:
    """Paired cluster bootstrap for B-A, D-C, A-C and B-D on each split, in percentage points."""
    output: dict[str, Any] = {}
    for later, earlier in COMPARISONS:
        block: dict[str, Any] = {}
        for split in VALIDATION_SPLITS:
            block[split] = {
                name: _points(S.paired_cluster_bootstrap(
                    units[earlier][split][name], units[later][split][name], draws=draws, seed=seed))
                for name in BOOTSTRAP_METRICS
            }
        output[f"{later}-{earlier}"] = block
    return output


def decide(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the provisional rules: prefer mixed within each initialisation, then the larger selection score."""
    dino_rule = S.mixed_vs_full(metrics["A"], metrics["B"])
    random_rule = S.mixed_vs_full(metrics["C"], metrics["D"])
    dino_letter = "B" if dino_rule["retained"] == "mixed" else "A"
    random_letter = "D" if random_rule["retained"] == "mixed" else "C"
    selection = S.choose_selected((dino_letter, metrics[dino_letter]), (random_letter, metrics[random_letter]))
    return {
        "dino_rule": dino_rule,
        "random_rule": random_rule,
        "retained": {"dino": dino_letter, "random": random_letter},
        "selection": selection,
    }


def _gate_input(split: str, summary: Mapping[str, Any], image_free: Mapping[str, Any],
                retrieval: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "layout": summary["layout"],
        "P": summary["P"]["score"],
        "F": summary["F"]["score"],
        "pairwise": summary["P"]["pairwise"],
        "image_free_P": image_free[split]["P"]["score"]["value"],
        "retrieval_P": retrieval[split]["P"]["score"]["value"],
    }


def _arm_entry(arm: ArmRun, best_epoch: int, final_epoch: int, best: Mapping[str, Any],
               final: Mapping[str, Any], localisation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run": arm.run_dir.name,
        "init": arm.init,
        "objective": arm.objective,
        "best": {"epoch": best_epoch, "checkpoint_sha256": arm.best_sha256, "metrics": best},
        "final": {"epoch": final_epoch, "checkpoint_sha256": arm.latest_sha256, "metrics": final},
        "localisation": localisation,
    }


def _mmah_characters(data: StructuralData) -> set[str]:
    return {
        chr(row["codepoint"]) for row in data.rows
        if row["split"] in VALIDATION_SPLITS and row["representative"] and len(row["alternatives"]) == 1
    }


def load_localisation_reference(data: StructuralData, dictionary: Path | None,
                                graphics: Path | None) -> dict[str, tuple[dict, dict]] | None:
    """MMAH records for validation characters, or ``None`` when either file is absent."""
    if dictionary is None or graphics is None or not Path(dictionary).is_file() or not Path(graphics).is_file():
        return None
    return load_mmah(dictionary, graphics, _mmah_characters(data))


def _evaluate(reader: StructuralReader, data: StructuralData, lookup: Callable[[Sequence[int]], np.ndarray],
              half: np.ndarray, device: torch.device, batch_size: int) -> tuple[dict[str, Any], dict[str, Any]]:
    predictions = S.predict_rows(reader, data, lookup, device=device, batch_size=batch_size)
    metrics, units = S.evaluate_predictions(data, predictions, half_children=half)
    return metrics, {split: units[split].units for split in VALIDATION_SPLITS}


def _baseline_metrics(predictions: S.Predictions, data: StructuralData, half: np.ndarray) -> dict[str, Any]:
    metrics, _ = S.evaluate_predictions(data, predictions, half_children=half)
    return metrics


def _fmt(stat: Mapping[str, Any] | None) -> str:
    if not stat or stat.get("value") is None:
        count = 0 if not stat else stat.get("eligible", stat.get("roots", 0))
        return f"n/a (n={count})"
    count = stat.get("eligible", stat.get("roots", stat.get("n", 0)))
    return f"{100.0 * stat['value']:.1f}% (n={count})"


_REPORT_METRICS: tuple[tuple[str, Callable[[Mapping[str, Any]], Mapping[str, Any] | None]], ...] = (
    ("Layout accuracy", lambda s: s["layout"]),
    ("P, root and child", lambda s: s["P"]["score"]),
    ("P, child only", lambda s: s["P"]["child_only"]),
    ("P pairwise wins", lambda s: s["P"]["pairwise"]),
    ("F exact match", lambda s: s["F"]["score"]),
    ("F pairwise wins", lambda s: s["F"]["pairwise"]),
    ("Exact, all unique composites", lambda s: s["F"]["exact_all_unique"]),
    ("Anywhere recall@1", lambda s: s["anywhere"]["recall_at_1"]),
    ("Anywhere recall@5", lambda s: s["anywhere"]["recall_at_5"]),
    ("ATOM recall", lambda s: s["atom_recall"]),
    ("Macro recall", lambda s: s["macro_recall"]),
    ("Reader position given layout", lambda s: s.get("fixed_half", {}).get("reader_position")),
    ("Fixed-half position", lambda s: s.get("fixed_half", {}).get("position")),
)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report(payload: Mapping[str, Any]) -> str:
    """A self-contained HTML report. It has no scripts and no external assets."""
    arms = payload["arms"]
    sections: list[str] = []
    for which in ("best", "final"):
        for split in VALIDATION_SPLITS:
            rows = []
            for label, getter in _REPORT_METRICS:
                row = [label]
                for letter in ARM_SPECS:
                    summary = arms[letter][which]["metrics"][split]
                    try:
                        stat = getter(summary)
                    except (KeyError, TypeError):
                        stat = None
                    row.append(_fmt(stat))
                rows.append(row)
            sections.append(f"<h3>{html.escape(split)}, {html.escape(which)} checkpoint</h3>"
                            + _table(["Metric", *ARM_SPECS], rows))
    comparison_rows = []
    for key, block in payload["comparisons"].items():
        for split in VALIDATION_SPLITS:
            for name in BOOTSTRAP_METRICS:
                point = block[split][name]
                estimate = point["estimate_pp"]
                interval = (f"[{point['ci_low_pp']:+.1f}, {point['ci_high_pp']:+.1f}]"
                            if point["ci_low_pp"] is not None else "n/a")
                text = "n/a" if estimate is None else f"{estimate:+.1f} pp"
                comparison_rows.append([key, split, name, text, interval])
    gate = payload["gate"]
    gate_rows = [[split, check["check"], _format_observed(check["observed"]),
                  _format_observed(check["threshold"]), check["n"], check["outcome"]]
                 for split, checks in gate["splits"].items() for check in checks]
    localisation_html = _localisation_section(payload["localisation"])
    flags = payload.get("fixed_half_flags", [])
    selection = payload["decision"]["selection"]
    return "\n".join([
        "<!DOCTYPE html>",
        "<html lang=\"en-GB\"><head><meta charset=\"utf-8\">",
        "<title>Structural reader comparison</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px;color:#1b1b1b}"
        "table{border-collapse:collapse;margin:0.5rem 0 1.5rem}td,th{border:1px solid #bbb;"
        "padding:4px 8px;text-align:left;font-size:0.9rem}th{background:#f2f2f2}"
        "h1{font-size:1.5rem}h2{font-size:1.2rem;margin-top:2rem}h3{font-size:1rem}"
        ".note{color:#555;font-size:0.9rem}</style></head><body>",
        "<h1>Structural reader comparison (v3c, WP 2a)</h1>",
        f"<p class=\"note\">Data manifest SHA-256 <code>{html.escape(payload['data_manifest_sha256'])}</code>. "
        f"Row order SHA-256 <code>{html.escape(payload['row_order_sha256'])}</code>. "
        f"Bootstrap: {payload['bootstrap']['draws']} paired cluster resamples, seed {payload['bootstrap']['seed']}.</p>",
        f"<p><strong>Selected arm:</strong> {html.escape(str(selection.get('selected')))}. "
        f"<strong>Gate G-SR:</strong> {html.escape(gate['outcome'])}.</p>",
        "<h2>Arms</h2>",
        *sections,
        "<h2>Paired differences, best checkpoints</h2>",
        "<p class=\"note\">Differences are in percentage points with paired 95% cluster bootstrap intervals. "
        "They are conditional on one training run.</p>",
        _table(["Comparison", "Split", "Metric", "Estimate", "95% interval"], comparison_rows),
        "<h2>Baselines</h2>",
        _table(["Baseline", "Split", "P", "F", "Layout"], [
            [name, split, _fmt(payload["baselines"][name][split]["P"]["score"]),
             _fmt(payload["baselines"][name][split]["F"]["score"]),
             _fmt(payload["baselines"][name][split]["layout"])]
            for name in ("image_free", "retrieval") for split in VALIDATION_SPLITS
        ]),
        "<h2>Decision and gate G-SR</h2>",
        f"<p>Retained: dino {html.escape(payload['decision']['retained']['dino'])}, random "
        f"{html.escape(payload['decision']['retained']['random'])}. Fixed-half advantage flagged on: "
        f"{html.escape(', '.join(flags) or 'none')}.</p>",
        _table(["Split", "Check", "Observed", "Threshold", "n", "Outcome"], gate_rows),
        "<h2>Localisation (diagnostic, not used for selection)</h2>",
        localisation_html,
        "<p class=\"note\">Human plausibility is unmeasured. Attention maps and MMAH references are "
        "diagnostic only. A passing gate justifies only the small transfer study in the plan.</p>",
        "</body></html>",
    ])


def _format_observed(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{100.0 * value:.1f}%"
    return str(value)


def _localisation_section(localisation: Mapping[str, Any]) -> str:
    """Localisation tables per arm and split, or the reason it was not measured."""
    unmeasured = [letter for letter, block in localisation.items() if block.get("status") == "unmeasured"]
    if len(unmeasured) == len(localisation):
        reason = next(iter(localisation.values())).get("reason", "no input") if localisation else "no input"
        return f"<p>Unmeasured: {html.escape(reason)}.</p>"
    rows = []
    for letter, per_split in localisation.items():
        if letter in unmeasured:
            continue
        for split in VALIDATION_SPLITS:
            block = per_split[split]
            for method in ("attention", "fixed_halves", "movable_vertical", "movable_vertical_or_horizontal"):
                rows.append([letter, split, method, _fmt(block[method]["fg_ari"]), _fmt(block[method]["mbo"]),
                             block["included"]])
    return _table(["Arm", "Split", "Method", "FG-ARI", "mBO", "Included glyphs"], rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if len(args.arms) != 4:
        raise ComparisonError("--arms needs exactly four run directories in the order A B C D")
    device = resolve_device(args.device)
    out_dir = default_output_dir(args.out_dir)
    data = load_structural_data(args.data)
    data_sha = sha256_file(args.data)
    row_sha = row_order_sha256(data)
    cache = check_sdf_cache(args.sdf_cache, data)
    lookup = make_sdf_lookup(cache)
    arms = {letter: load_arm(letter, Path(path), data_sha256=data_sha, row_sha256=row_sha)
            for letter, path in zip("ABCD", args.arms, strict=True)}
    check_arm_set(arms)
    mmah = load_localisation_reference(data, args.mmah_dictionary, args.mmah_graphics)
    half = S.fixed_half_children(data, lookup, batch_size=args.batch_size)
    modal = S.modal_predictions(data)
    copy = S.nearest_copy_predictions(data, lookup, batch_size=args.batch_size)
    image_free = _baseline_metrics(modal, data, half)
    retrieval = _baseline_metrics(copy, data, half)

    best_metrics: dict[str, Any] = {}
    final_metrics: dict[str, Any] = {}
    best_units: dict[str, Any] = {}
    localisation: dict[str, Any] = {}
    entries: dict[str, Any] = {}
    for letter in "ABCD":
        arm = arms[letter]
        best = load_checkpoint(arm, "best", data_sha256=data_sha)
        reader = build_reader(data, best, device)
        best_metrics[letter], best_units[letter] = _evaluate(reader, data, lookup, half, device, args.batch_size)
        if mmah is None:
            localisation[letter] = {"status": "unmeasured",
                                    "reason": "MMAH dictionary and graphics files were not both found"}
        else:
            localisation[letter] = S.localisation_metrics(reader, data, lookup, mmah, device=device,
                                                          batch_size=args.batch_size)
        del reader
        final = load_checkpoint(arm, "final", data_sha256=data_sha)
        reader = build_reader(data, final, device)
        final_metrics[letter], _ = _evaluate(reader, data, lookup, half, device, args.batch_size)
        del reader
        entries[letter] = _arm_entry(arm, int(best["epoch"]), int(final["epoch"]), best_metrics[letter],
                                     final_metrics[letter], localisation[letter])

    comparisons = paired_comparisons(best_units, draws=S.BOOTSTRAP_DRAWS, seed=args.seed)
    decision = decide(best_metrics)
    selected = decision["selection"]["selected"]
    if selected is None:
        gate: dict[str, Any] = {"outcome": "unmeasured", "splits": {}}
        flags: list[str] = []
    else:
        gate_splits = {split: _gate_input(split, best_metrics[selected][split], image_free, retrieval)
                       for split in VALIDATION_SPLITS}
        gate = S.gate_g_sr(gate_splits)
        flags = S.fixed_half_flags({split: best_metrics[selected][split]["fixed_half"]
                                    for split in VALIDATION_SPLITS if "fixed_half" in best_metrics[selected][split]})
    fixed_baseline = {split: best_metrics["A"][split].get("fixed_half") for split in VALIDATION_SPLITS}

    payload = _clean({
        "objective_version": data.manifest["objective_version"],
        "data_manifest_sha256": data_sha,
        "row_order_sha256": row_sha,
        "seed": args.seed,
        "bootstrap": {"draws": S.BOOTSTRAP_DRAWS, "seed": args.seed, "metrics": list(BOOTSTRAP_METRICS),
                      "unit": "representative cluster"},
        "arms": entries,
        "baselines": {"image_free": image_free, "retrieval": retrieval},
        "fixed_half_baseline": fixed_baseline,
        "comparisons": comparisons,
        "decision": decision,
        "gate": gate,
        "fixed_half_flags": flags,
        "localisation": {letter: localisation[letter] for letter in "ABCD"},
    })
    selection = _clean(_selection_payload(payload, arms, selected))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "report.html").write_text(render_report(payload), encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "selected_arm": selected,
        "gate_outcome": gate["outcome"],
        "data_manifest_sha256": data_sha,
    }


def _selection_payload(payload: Mapping[str, Any], arms: Mapping[str, ArmRun], selected: str | None) -> dict[str, Any]:
    base: dict[str, Any] = {
        "objective_version": payload["objective_version"],
        "data_manifest_sha256": payload["data_manifest_sha256"],
        "row_order_sha256": payload["row_order_sha256"],
        "seed": payload["seed"],
        "selected_arm": selected,
        "gate_outcome": payload["gate"]["outcome"],
        "decision": payload["decision"],
        "gate": payload["gate"],
    }
    if selected is None:
        base["selected_checkpoint"] = None
        base["status"] = "no_selection"
        return base
    arm = arms[selected]
    base["selected_init"] = arm.init
    base["selected_objective"] = arm.objective
    base["selected_checkpoint"] = {
        "path": f"{arm.run_dir.name}/best.pt",
        "sha256": arm.best_sha256,
        "epoch": payload["arms"][selected]["best"]["epoch"],
    }
    base["status"] = f"gate_{payload['gate']['outcome']}"
    return base


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="structural data manifest.json")
    parser.add_argument("--arms", nargs=4, type=Path, required=True, metavar=("A", "B", "C", "D"),
                        help="run directories for dino/full, dino/mixed, random/full, random/mixed")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; defaults to the best available")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_CACHE_PREFIX)
    parser.add_argument("--mmah-dictionary", type=Path, default=MMAH_DICTIONARY_PATH)
    parser.add_argument("--mmah-graphics", type=Path, default=MMAH_GRAPHICS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
