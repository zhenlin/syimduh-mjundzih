"""Evaluate generated flow samples on re-rendered SVGs, novelty, and the frozen G1 reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sdmd.curation.filter import (
    ShapeBounds,
    calibrate_contour_coherence_thresholds,
    evaluate_contour_coherence,
    evaluate_shape,
    rerender_svg_to_sdf,
)
from sdmd.curation.novelty import (
    calibrate_novelty_threshold,
    deduplicate_batch,
    majority_pool_64,
    robust_iou_against_reference,
)
from sdmd.eval.reader_protocol import read_frozen_manifest, sha256_file
from sdmd.glyph.cache import SDFCacheReader
from sdmd.glyph.sdf import DEFAULT_FONT
from sdmd.model.device import configure_cuda_fast_paths, default_output_dir, resolve_device
from sdmd.phonology.inventory import load_inventory
from sdmd.phonology.script import SCRIPT_ID_TO_NAME, classify_codepoints, load_unihan
from tools.train_reader import _model


DEFAULT_ROUNDTRIP_REPORT = Path("runs/20261212-162434-s1-glyph-review/roundtrip_report.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--g0-manifest", type=Path, default=Path("runs/20261212-180038-g0-freeze/g0_manifest.json"))
    parser.add_argument("--g1-manifest", type=Path, default=Path("runs/20261214-105530-g1-freeze/manifest.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    parser.add_argument("--unihan", type=Path, default=Path("data/unihan.p"))
    parser.add_argument("--roundtrip-report", type=Path, default=DEFAULT_ROUNDTRIP_REPORT)
    parser.add_argument("--novelty-threshold", type=float, default=None,
                        help="optional pre-calibrated 99th-percentile robust IoU threshold")
    parser.add_argument("--calibration-samples", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--orientation-match", action="store_true",
                        help="add diagnostic Source Han Sans stroke-orientation nearest neighbours")
    return parser


def _load_frozen_reader(manifest_path: Path, data_dir: Path, device: torch.device):
    manifest = read_frozen_manifest(manifest_path)
    selected = manifest["selected_model"]
    record = manifest["checkpoints"][selected]
    ckpt_path = Path(record["path"])
    if sha256_file(ckpt_path) != record["sha256"]:
        raise ValueError(f"frozen reader checkpoint hash mismatch for {selected}: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = state["config"]
    inv_man = load_inventory(data_dir / "inventory_mandarin.parquet")
    model_args = argparse.Namespace(
        model=config["model"],
        grad_checkpoint=False,
        supervision=config.get("supervision", "reading-only"),
        mandarin_embedding=config.get("mandarin_embedding", "learned"),
        max_temperature=config.get("max_temperature", 50.0),
        post_pool_mlp=config.get("post_pool_mlp", False),
        exemplar=config.get("exemplar"),
    )
    model = _model(model_args, {"mandarin": inv_man}, 0).to(device)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    cutoff = float(manifest["locked_thresholds"]["top5_mass"])
    return model, inv_man, selected, cutoff


@torch.no_grad()
def _score_reader(
    reader,
    inv_man,
    sdfs: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    syls = list(inv_man.syllables)
    rime_col = inv_man.feature_names.index("rime_idx")
    rime_ids = inv_man.feature_table[:, rime_col].to(device=device, dtype=torch.long)
    num_rimes = int(inv_man.feature_cardinalities[rime_col])
    log_rimes = float(np.log(max(2, num_rimes)))

    centroids = F.normalize(reader.exemplar_centroids.float(), dim=-1, eps=1e-8)
    m5_list, smax_list, rime_ent_list, top5_preds = [], [], [], []

    for start in range(0, len(sdfs), batch_size):
        batch = sdfs[start:start + batch_size].to(device=device, dtype=torch.float32)
        base_out = reader.base_reader(batch)
        z = F.normalize(base_out.z_phon.float(), dim=-1, eps=1e-8)
        smax = (z @ centroids.T).max(dim=-1).values
        probs = torch.softmax(reader(batch).logits["mandarin"].float(), dim=-1)
        top_p, top_i = probs.topk(5, dim=-1)
        m5 = top_p.sum(dim=-1)

        rime_probs = torch.zeros((len(batch), num_rimes), device=device, dtype=torch.float32)
        rime_probs.scatter_add_(1, rime_ids[None].expand(len(batch), -1), probs)
        ent = -(rime_probs * rime_probs.clamp_min(1e-30).log()).sum(dim=-1) / log_rimes

        m5_list.extend(m5.cpu().tolist())
        smax_list.extend(smax.cpu().tolist())
        rime_ent_list.extend(ent.cpu().tolist())
        for i in range(len(batch)):
            top5_preds.append([
                {"syllable": syls[int(top_i[i, k])], "prob": float(top_p[i, k])}
                for k in range(5)
            ])

    return {
        "top5_mass": m5_list,
        "s_max": smax_list,
        "normalised_rime_entropy": rime_ent_list,
        "top5": top5_preds,
    }


def _render_eval_sheet(
    sdfs: np.ndarray,
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    max_items: int = 64,
    cutoff: float = 0.7940495014190674,
) -> None:
    count = min(len(records), max_items)
    if count == 0:
        return
    cols = min(8, count)
    rows = (count + cols - 1) // cols
    cw, ch = 152, 186
    sheet = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(DEFAULT_FONT), 14) if DEFAULT_FONT.exists() else ImageFont.load_default()
    font_sm = ImageFont.truetype(str(DEFAULT_FONT), 12) if DEFAULT_FONT.exists() else ImageFont.load_default()

    for i in range(count):
        rec = records[i]
        r, c = divmod(i, cols)
        x0, y0 = c * cw, r * ch
        pixels = np.clip(0.5 - 8.0 * sdfs[i], 0.0, 1.0)
        tile = Image.fromarray((pixels * 255).astype(np.uint8), mode="L").convert("RGB")
        sheet.paste(tile, (x0 + 12, y0 + 6))

        top1 = rec["reader"]["top5"][0]
        m5 = rec["reader"]["top5_mass"]
        nn_ch = rec["novelty"]["nearest_char"]
        nn_iou = rec["novelty"]["max_iou"]
        nn_sc = "S" if rec["novelty"]["nearest_script"] == "simplified" else "T"
        if m5 >= cutoff and rec["well_formed"] and rec["novelty"]["is_novel"]:
            col = (0, 120, 40)
        elif not rec["novelty"]["is_novel"]:
            col = (180, 40, 40)
        elif m5 >= 0.35:
            col = (15, 70, 170)
        else:
            col = (50, 50, 50)
        draw.text((x0 + 8, y0 + 136), f"{rec['index']:04d} {top1['syllable']} ({m5:.2f})", fill=col, font=font)
        draw.text((x0 + 8, y0 + 156), f"nn:{nn_ch}[{nn_sc}] {nn_iou:.2f}", fill=(100, 100, 100), font=font_sm)

    sheet.save(out_path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    out_dir = default_output_dir(args.out_dir or (args.samples_dir / "eval"))
    out_dir.mkdir(parents=True, exist_ok=True)

    sampling_meta = json.loads((args.samples_dir / "sampling.json").read_text(encoding="utf-8"))
    samples_meta = sampling_meta["samples"]
    sample_entries = samples_meta["samples"]
    if not isinstance(sample_entries, list):
        raise ValueError("sampling.json must contain a list of samples")
    raw_sdfs = torch.empty((0, 1, 128, 128), dtype=torch.float32)
    raw_name = samples_meta.get("raw_sdf")
    if raw_name:
        raw_sdf_path = args.samples_dir / raw_name
        if raw_sdf_path.is_file():
            raw_sdfs = torch.load(raw_sdf_path, map_location="cpu", weights_only=True).float()
            if raw_sdfs.ndim == 3:
                raw_sdfs = raw_sdfs.unsqueeze(1)
            if raw_sdfs.shape != (len(sample_entries), 1, 128, 128):
                raise ValueError("raw fields must match the samples in sampling.json")

    cache = SDFCacheReader(args.sdf_cache)
    bounds = (
        ShapeBounds.from_roundtrip_report(args.roundtrip_report)
        if args.roundtrip_report.exists()
        else ShapeBounds.from_cache(cache)
    )
    coherence_thresholds = calibrate_contour_coherence_thresholds(cache.array)

    # Re-render every SVG to 128² SDF so all downstream checks evaluate visible contours.
    rerendered_sdfs: list[np.ndarray] = []
    shape_results = []
    for i, entry in enumerate(sample_entries):
        svg_relpath = entry.get("svg")
        svg_path = args.samples_dir / svg_relpath if svg_relpath else Path("__missing_svg__")
        raw_arr = raw_sdfs[i, 0].numpy() if i < len(raw_sdfs) else None
        if not entry.get("valid") or not svg_path.exists():
            sdf_128 = np.full((128, 128), -1.0, dtype=np.float32)
            shape = evaluate_shape(sdf_128, bounds, renderable=False, raw_sdf_for_specks=raw_arr)
        else:
            try:
                _, sdf_128 = rerender_svg_to_sdf(svg_path.read_text(encoding="utf-8"))
                shape = evaluate_shape(sdf_128, bounds, renderable=True, raw_sdf_for_specks=raw_arr)
            except Exception:
                sdf_128 = np.full((128, 128), -1.0, dtype=np.float32)
                shape = evaluate_shape(sdf_128, bounds, renderable=False, raw_sdf_for_specks=raw_arr)
        rerendered_sdfs.append(sdf_128)
        shape_results.append(shape)

    sdf_tensor = (
        torch.from_numpy(np.stack(rerendered_sdfs)[:, None, :, :])
        if rerendered_sdfs else torch.empty((0, 1, 128, 128), dtype=torch.float32)
    )

    # Visual novelty against the full 29,868-glyph reference cache.
    g0_manifest = json.loads(args.g0_manifest.read_text(encoding="utf-8"))
    table_path = args.data_dir / "characters_v2.parquet"
    if sha256_file(table_path) != g0_manifest["split_sha256"]:
        raise ValueError("characters_v2.parquet hash does not match frozen G0 manifest")
    rows = pq.read_table(
        table_path, columns=["codepoint", "variant_cluster_id", "split", "glyph_cache_idx"],
    ).to_pylist()
    by_cp = {int(r["codepoint"]): r for r in rows}
    ref_cps = [int(cp) for cp in cache.metadata["codepoints"]]
    ref_clusters = [int(by_cp[cp]["variant_cluster_id"]) for cp in ref_cps]
    ref_splits = [str(by_cp[cp]["split"]) for cp in ref_cps]
    unihan = load_unihan(args.unihan)
    ref_scripts = [SCRIPT_ID_TO_NAME[t] for t in classify_codepoints(unihan, ref_cps)]

    refs_64 = majority_pool_64((torch.from_numpy(np.array(cache.array[:, 0], copy=True)) > 0).to(device))
    queries_64 = majority_pool_64((sdf_tensor[:, 0] > 0).to(device))
    tau_99 = (
        float(args.novelty_threshold)
        if args.novelty_threshold is not None
        else calibrate_novelty_threshold(
            refs_64, ref_clusters, sample_size=args.calibration_samples,
        )
    )
    if sample_entries:
        max_iou, nn_idx = robust_iou_against_reference(queries_64, refs_64)
    else:
        max_iou = torch.empty(0, dtype=torch.float32, device=device)
        nn_idx = torch.empty(0, dtype=torch.long, device=device)
    unique_flags = deduplicate_batch(queries_64, tau_99)

    # Frozen G1 Mandarin reader scoring on re-rendered SVGs (and raw SDF diagnostic).
    reader, inv_man, reader_name, cutoff = _load_frozen_reader(args.g1_manifest, args.data_dir, device)
    svg_scores = _score_reader(reader, inv_man, sdf_tensor, device)
    raw_valid = torch.isfinite(raw_sdfs).flatten(1).all(1)
    raw_scores = _score_reader(reader, inv_man, raw_sdfs[raw_valid], device)
    raw_mass = dict(zip(raw_valid.nonzero().flatten().tolist(), raw_scores["top5_mass"], strict=True))

    orientation_matches = None
    if args.orientation_match and sample_entries:
        from sdmd.curation.orientation import nearest_orientation

        orientation_matches = nearest_orientation(sdf_tensor, cache, device)

    records: list[dict[str, Any]] = []
    for i, shape in enumerate(shape_results):
        ref_i = int(nn_idx[i].item())
        iou_val = float(max_iou[i].item())
        is_novel = shape.renderable and (not shape.blank) and (iou_val <= tau_99)
        is_inventive = shape.well_formed and is_novel and unique_flags[i]
        m5 = svg_scores["top5_mass"][i]
        is_readable = is_inventive and (m5 >= cutoff)
        raw_arr = raw_sdfs[i, 0].numpy() if i < len(raw_sdfs) else None
        coherence = evaluate_contour_coherence(
            rerendered_sdfs[i], raw_arr, band_thresholds=coherence_thresholds,
        )
        entry = sample_entries[i]
        target_strokes = entry.get("target_strokes")
        if target_strokes is None:
            possible_targets = sampling_meta.get("target_strokes")
            if isinstance(possible_targets, list) and i < len(possible_targets):
                target_strokes = possible_targets[i]
        try:
            target_strokes = int(target_strokes) if target_strokes is not None else None
        except (TypeError, ValueError):
            target_strokes = None
        record = {
            "index": i,
            "svg": entry.get("svg"),
            "target_strokes": target_strokes,
            "well_formed": shape.well_formed,
            "shape": shape.as_dict(),
            "coherence": coherence.as_dict(),
            "novelty": {
                "max_iou": iou_val,
                "nearest_codepoint": ref_cps[ref_i],
                "nearest_char": chr(ref_cps[ref_i]),
                "nearest_split": ref_splits[ref_i],
                "nearest_script": ref_scripts[ref_i],
                "is_novel": is_novel,
                "is_unique": unique_flags[i],
            },
            "reader": {
                "top5_mass": m5,
                "raw_sdf_top5_mass": raw_mass.get(i),
                "s_max": svg_scores["s_max"][i],
                "normalised_rime_entropy": svg_scores["normalised_rime_entropy"][i],
                "passes_cutoff": m5 >= cutoff,
                "top5": svg_scores["top5"][i],
            },
            "inventive": is_inventive,
            "readable": is_readable,
        }
        if orientation_matches is not None and shape.renderable and not shape.blank:
            record["orientation"] = orientation_matches[i]
        records.append(record)

    n = len(records)
    ink_vals = [r["shape"]["ink_fraction"] for r in records if r["shape"]["renderable"]]
    hole_vals = [r["shape"]["enclosed_spaces_4"] for r in records if r["shape"]["renderable"]]
    comp_vals = [r["shape"]["components_ge_4px"] for r in records if r["shape"]["renderable"]]
    iou_vals = [r["novelty"]["max_iou"] for r in records]
    m5_vals = [r["reader"]["top5_mass"] for r in records]
    smax_vals = [r["reader"]["s_max"] for r in records]
    rime_entropy_vals = [r["reader"]["normalised_rime_entropy"] for r in records]

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    def band_summary(band_records):
        coherence_values = [r["coherence"] for r in band_records]
        return {
            "sample_count": len(band_records),
            "mean_edge_px": mean([c["edge_px"] for c in coherence_values]),
            "well_formed": sum(r["well_formed"] for r in band_records),
            "novel": sum(r["novelty"]["is_novel"] for r in band_records),
            "coherent": sum(c["is_coherent"] is True for c in coherence_values),
            "coherent_measured": sum(c["is_coherent"] is not None for c in coherence_values),
            "mean_raw_low_grad_frac": mean([c["raw_low_grad_frac"] for c in coherence_values if c["raw_low_grad_frac"] is not None]),
            "mean_rerender_low_grad_frac": mean([c["rerender_low_grad_frac"] for c in coherence_values if c["rerender_low_grad_frac"] is not None]),
            "mean_top5_mass": mean([r["reader"]["top5_mass"] for r in band_records]),
            "mean_s_max": mean([r["reader"]["s_max"] for r in band_records]),
            "mean_normalised_rime_entropy": mean([r["reader"]["normalised_rime_entropy"] for r in band_records]),
        }

    by_complexity_band = {
        name: band_summary([r for r in records if r["coherence"]["complexity_band"] == name])
        for name in ("low", "medium", "long_tail")
    }
    # Keep requested budgets separate from the perimeter of the resulting glyph.
    # The two measures differ even for well-formed characters.
    labelled = [r for r in records if r["target_strokes"] is not None]
    by_target_strokes = {
        "1-11": band_summary([r for r in labelled if r["target_strokes"] <= 11]),
        "12-16": band_summary([r for r in labelled if 12 <= r["target_strokes"] <= 16]),
        "17+": band_summary([r for r in labelled if r["target_strokes"] >= 17]),
    } if labelled else None
    coherence_records = [r["coherence"] for r in records]

    funnel = {
        "attempted": n,
        "renderable": sum(r["shape"]["renderable"] and not r["shape"]["blank"] for r in records),
        "well_formed": sum(r["well_formed"] for r in records),
        "novel": sum(r["novelty"]["is_novel"] for r in records),
        "well_formed_and_novel": sum(r["well_formed"] and r["novelty"]["is_novel"] for r in records),
        "inventive_deduped": sum(r["inventive"] for r in records),
        "readable_all": sum(r["reader"]["passes_cutoff"] for r in records),
        "readable_inventive": sum(r["readable"] for r in records),
    }
    summary = {
        "samples_dir": str(args.samples_dir),
        "checkpoint": sampling_meta.get("checkpoint"),
        "global_step": sampling_meta.get("global_step"),
        "seed": sampling_meta.get("seed"),
        "script": sampling_meta.get("script"),
        "strokes_spec": sampling_meta.get("strokes_spec"),
        "noise_sha256": sampling_meta.get("noise_sha256"),
        "cfg_scale": sampling_meta.get("cfg_scale"),
        "reader_model": reader_name,
        "readability_cutoff": cutoff,
        "novelty_threshold_tau99": tau_99,
        "shape_bounds": bounds.as_dict(),
        "coherence_thresholds": coherence_thresholds,
        "coherence": {
            "sample_count": len(records),
            "coherent": sum(c["is_coherent"] is True for c in coherence_records),
            "coherent_measured": sum(c["is_coherent"] is not None for c in coherence_records),
            "overall_p99": coherence_thresholds["overall"],
            "mean_raw_contour_grad": mean([c["raw_contour_grad_mean"] for c in coherence_records if c["raw_contour_grad_mean"] is not None]),
            "mean_raw_low_grad_frac": mean([c["raw_low_grad_frac"] for c in coherence_records if c["raw_low_grad_frac"] is not None]),
            "mean_rerender_low_grad_frac": mean([c["rerender_low_grad_frac"] for c in coherence_records if c["rerender_low_grad_frac"] is not None]),
        },
        "by_complexity_band": by_complexity_band,
        "by_target_strokes": by_target_strokes,
        "funnel": funnel,
        "metrics": {
            "ink_fraction_mean": float(np.mean(ink_vals)) if ink_vals else 0.0,
            "ink_fraction_std": float(np.std(ink_vals)) if ink_vals else 0.0,
            "components_ge_4px_mean": float(np.mean(comp_vals)) if comp_vals else 0.0,
            "enclosed_spaces_4_mean": float(np.mean(hole_vals)) if hole_vals else 0.0,
            "glyphs_with_excess_specks": sum(r["shape"]["micro_specks_lt_4px"] > bounds.max_specks for r in records),
            "robust_nn_iou_mean": float(np.mean(iou_vals)) if iou_vals else 0.0,
            "robust_nn_iou_max": float(np.max(iou_vals)) if iou_vals else 0.0,
            "nearest_simplified_count": sum(r["novelty"]["nearest_script"] == "simplified" for r in records),
            "nearest_simplified_rate": float(np.mean([r["novelty"]["nearest_script"] == "simplified" for r in records])) if records else 0.0,
            "top5_mass_mean": float(np.mean(m5_vals)) if m5_vals else 0.0,
            "top5_mass_median": float(np.median(m5_vals)) if m5_vals else 0.0,
            "top5_mass_max": float(np.max(m5_vals)) if m5_vals else 0.0,
            "raw_sdf_top5_mass_mean": mean(raw_scores["top5_mass"]),
            "s_max_mean": float(np.mean(smax_vals)) if smax_vals else 0.0,
            "s_max_median": float(np.median(smax_vals)) if smax_vals else 0.0,
            "normalised_rime_entropy_mean": mean(rime_entropy_vals) or 0.0,
        },
        "samples": records,
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if rerendered_sdfs:
        _render_eval_sheet(np.stack(rerendered_sdfs), records, out_dir / "eval_sheet.png", cutoff=cutoff)
    return summary


def main() -> None:
    args = _parser().parse_args()
    summary = run(args)
    print(json.dumps({"funnel": summary["funnel"], "metrics": summary["metrics"], "tau99": summary["novelty_threshold_tau99"]}, sort_keys=True))


if __name__ == "__main__":
    main()
