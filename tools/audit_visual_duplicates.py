"""Audit train/evaluation glyphs for exact and near visual duplicates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import default_output_dir, resolve_device
from sdmd.types import SPLIT_NAMES


PAIR_COLUMNS = (
    "query_codepoint", "train_codepoint", "query_cluster_id", "train_cluster_id",
    "split", "train_split", "iou", "dx", "dy", "exact_unshifted",
)
EVALUATION_EXCLUDED = {"train", "quarantine"}


def _read_split_table(path: Path) -> list[dict[str, int | str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["codepoint", "glyph_cache_idx", "split", "variant_cluster_id"])
    return [
        {
            "codepoint": int(row["codepoint"]),
            "glyph_cache_idx": int(row["glyph_cache_idx"]),
            "split": str(row["split"]),
            "variant_cluster_id": int(row["variant_cluster_id"]),
        }
        for row in table.to_pylist()
    ]


def _validate_rows(rows: list[dict[str, int | str]], codepoints: list[int]) -> None:
    if not rows:
        raise ValueError("split table is empty")
    cps = [int(row["codepoint"]) for row in rows]
    indexes = [int(row["glyph_cache_idx"]) for row in rows]
    if len(set(cps)) != len(cps):
        raise ValueError("split table contains duplicate codepoints")
    if len(set(indexes)) != len(indexes):
        raise ValueError("split table contains duplicate glyph_cache_idx values")
    unknown_splits = sorted({str(row["split"]) for row in rows} - set(SPLIT_NAMES))
    if unknown_splits:
        raise ValueError(f"split table contains missing or unknown split names: {unknown_splits}")
    if set(indexes) != set(range(len(codepoints))):
        raise ValueError("split table glyph_cache_idx values do not cover the SDF cache")
    for row in rows:
        index = int(row["glyph_cache_idx"])
        if int(row["codepoint"]) != int(codepoints[index]):
            raise ValueError(f"SDF cache alignment mismatch at glyph_cache_idx {index}")
        if int(row["variant_cluster_id"]) < 0:
            raise ValueError("variant_cluster_id values must be non-negative")
    splits_by_cluster: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        splits_by_cluster[int(row["variant_cluster_id"])].add(str(row["split"]))
    spanning = [cluster for cluster, splits in splits_by_cluster.items() if len(splits) > 1]
    if spanning:
        raise ValueError(f"variant clusters span multiple splits: {spanning[:5]}")
    train_clusters = {int(row["variant_cluster_id"]) for row in rows if row["split"] == "train"}
    pilot_clusters = {int(row["variant_cluster_id"]) for row in rows if row["split"] == "pilot_heldout"}
    if train_clusters & pilot_clusters:
        raise ValueError("pilot_heldout clusters are present in train")


def _contact_sheets(pairs: list[dict], masks: np.ndarray, output: Path, per_sheet: int = 16) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    sheet_paths = []
    cell_w, cell_h, pad = 450, 210, 12
    columns, rows_per_sheet = 4, per_sheet // 4
    for offset in range(0, len(pairs), per_sheet):
        group = pairs[offset:offset + per_sheet]
        canvas = Image.new("RGB", (columns * cell_w, rows_per_sheet * cell_h), "white")
        draw = ImageDraw.Draw(canvas)
        for local_index, pair in enumerate(group):
            col, row = local_index % columns, local_index // columns
            x, y = col * cell_w, row * cell_h
            qidx, tidx = pair["query_index"], pair["train_index"]
            qimg = Image.fromarray(np.where(masks[qidx], 0, 255).astype(np.uint8)).convert("RGB")
            timg = Image.fromarray(np.where(masks[tidx], 0, 255).astype(np.uint8)).convert("RGB")
            canvas.paste(qimg, (x + pad, y + 26))
            canvas.paste(timg, (x + pad + 136, y + 26))
            draw.text((x + pad, y + 4), f"U+{pair['query_codepoint']:04X}", fill="black", font=font)
            draw.text((x + pad + 136, y + 4), f"U+{pair['train_codepoint']:04X}", fill="black", font=font)
            draw.text((x + pad, y + 160), f"{pair['split']} IoU {pair['iou']:.4f}", fill="black", font=font)
            draw.text((x + pad, y + 177), f"dx={pair['dx']} dy={pair['dy']} exact={pair['exact_unshifted']}", fill="black", font=font)
            shifted = np.zeros_like(masks[qidx])
            dy, dx = pair["dy"], pair["dx"]
            src_y0, src_y1 = max(0, -dy), min(masks.shape[1], masks.shape[1] - dy)
            src_x0, src_x1 = max(0, -dx), min(masks.shape[2], masks.shape[2] - dx)
            if src_y0 < src_y1 and src_x0 < src_x1:
                shifted[src_y0 + dy:src_y1 + dy, src_x0 + dx:src_x1 + dx] = masks[qidx, src_y0:src_y1, src_x0:src_x1]
            diff = np.logical_xor(shifted, masks[tidx])
            diff_img = Image.fromarray(np.where(diff, 0, 255).astype(np.uint8)).convert("RGB")
            canvas.paste(diff_img, (x + pad + 272, y + 26))
            draw.text((x + pad + 272, y + 4), "shifted XOR", fill="black", font=font)
        filename = f"duplicates_{offset // per_sheet + 1:03d}.png"
        canvas.save(output / filename, optimize=True)
        sheet_paths.append(str(Path("visual_review") / filename))
    return sheet_paths


def audit_visual_duplicates(
    sdf_cache: str | Path,
    split_table: str | Path,
    *,
    neighbours: int = 16,
    shift: int = 4,
    batch_size: int = 128,
    review_iou: float = 0.90,
    device: str | torch.device | None = None,
    out_dir: str | Path | None = None,
    search_fn: Callable | None = None,
) -> dict:
    """Run a bounded visual-neighbour search and write a reviewable report."""
    if neighbours < 1 or shift < 0 or shift >= 128 or batch_size < 1:
        raise ValueError("neighbours/batch_size must be positive and shift must be in [0, 128)")
    if not 0.0 <= review_iou <= 1.0:
        raise ValueError("review_iou must be in [0, 1]")
    cache_path, table_path = Path(sdf_cache), Path(split_table)
    selected_device = resolve_device(device)
    if search_fn is None:
        from sdmd.eval.visual_duplicates import search_duplicates
        search_fn = search_duplicates

    cache = SDFCacheReader(cache_path)
    cache_codepoints = [int(cp) for cp in cache.metadata["codepoints"]]
    if tuple(cache.shape[1:]) != (1, 128, 128):
        raise ValueError(f"expected a 128×128 one-channel SDF cache, got {cache.shape}")
    rows = _read_split_table(table_path)
    _validate_rows(rows, cache_codepoints)
    # Search receives original ink masks at the cache's native 128×128 size.
    masks = np.asarray(cache.array[:, 0] > 0, dtype=np.bool_)
    train_rows = [row for row in rows if row["split"] == "train"]
    query_rows = [row for row in rows if row["split"] not in EVALUATION_EXCLUDED]
    train_indices = [int(row["glyph_cache_idx"]) for row in train_rows]
    query_indices = [int(row["glyph_cache_idx"]) for row in query_rows]
    if not train_indices or not query_indices:
        raise ValueError("split table must contain both train rows and evaluation rows")
    raw = search_fn(
        masks, train_indices, query_indices, device=selected_device,
        neighbours=neighbours, shift=shift, batch_size=batch_size,
    )

    by_index = {int(row["glyph_cache_idx"]): row for row in rows}
    results = []
    seen_pairs = set()
    for result in raw:
        if len(result) != 6:
            raise ValueError("search_duplicates results must contain six values")
        query_index, train_index, iou, dy, dx, exact = result
        query_index, train_index = int(query_index), int(train_index)
        if query_index not in by_index or train_index not in by_index:
            raise ValueError("search_duplicates returned an index absent from the split table")
        query, train = by_index[query_index], by_index[train_index]
        if train["split"] != "train" or query["split"] in EVALUATION_EXCLUDED:
            raise ValueError("search_duplicates returned a pair outside the requested search scope")
        key = (query_index, train_index)
        if key in seen_pairs:
            raise ValueError(f"search_duplicates returned duplicate pair {key}")
        seen_pairs.add(key)
        results.append({
            "query_index": query_index,
            "train_index": train_index,
            "query_codepoint": int(query["codepoint"]),
            "train_codepoint": int(train["codepoint"]),
            "query_cluster_id": int(query["variant_cluster_id"]),
            "train_cluster_id": int(train["variant_cluster_id"]),
            "split": str(query["split"]), "train_split": "train",
            "iou": float(iou), "dy": int(dy), "dx": int(dx),
            "exact_unshifted": bool(exact),
        })
    results.sort(key=lambda pair: (pair["split"], -pair["iou"], pair["query_codepoint"], pair["train_codepoint"]))
    returned_by_query = Counter(pair["query_index"] for pair in results)
    minimum_neighbours = min(neighbours, len(train_indices))
    incomplete = {
        query: returned_by_query[query]
        for query in query_indices
        if returned_by_query[query] < minimum_neighbours
    }
    if incomplete:
        raise ValueError(f"search_duplicates returned incomplete per-query coverage: {incomplete}")
    flagged = [pair for pair in results if pair["iou"] >= review_iou]
    best_by_query: dict[int, float] = {}
    best_by_split: dict[str, float] = {}
    for pair in results:
        query = pair["query_index"]
        best_by_query[query] = max(best_by_query.get(query, -1.0), pair["iou"])
        split = pair["split"]
        best_by_split[split] = max(best_by_split.get(split, -1.0), pair["iou"])

    per_split = {}
    split_counts = Counter(str(row["split"]) for row in rows)
    result_counts = Counter(pair["split"] for pair in results)
    flagged_counts = Counter(pair["split"] for pair in flagged)
    exact_counts = Counter(pair["split"] for pair in results if pair["exact_unshifted"])
    for split in sorted(split_counts):
        per_split[split] = {
            "rows": split_counts[split],
            "searched_queries": sum(1 for row in query_rows if row["split"] == split),
            "queries_with_results": sum(1 for row in query_rows if row["split"] == split and int(row["glyph_cache_idx"]) in best_by_query),
            "returned_pairs": result_counts[split],
            "exact_unshifted_pairs": exact_counts[split],
            "pairs_at_or_above_review_iou": flagged_counts[split],
            "best_iou": best_by_split.get(split),
        }

    split_hash = hashlib.sha256(table_path.read_bytes()).hexdigest()
    summary = {
        "scope": {
            "train_split": "train",
            "query_splits": sorted({str(row["split"]) for row in query_rows}),
            "excluded_splits": sorted(EVALUATION_EXCLUDED),
            "method": "bounded top-neighbour search over unshifted 32x32 pooled masks plus all exact unshifted hashes; returned pairs verified by shift-robust 128x128 IoU",
            "search_neighbours": neighbours,
            "maximum_shift_px": shift,
            "batch_size": batch_size,
            "review_iou": review_iou,
        },
        "inputs": {
            "split_table": str(table_path), "split_table_sha256": split_hash,
            "sdf_cache": str(cache_path), "cache_rows": len(cache_codepoints),
        },
        "coverage": {
            "split_table_rows": len(rows), "train_rows": len(train_rows),
            "evaluation_rows_including_pilot": len(query_rows),
            "searched_queries": len(query_indices),
            "queries_with_results": len(best_by_query),
            "min_results_per_query": min(returned_by_query.values(), default=0),
            "max_results_per_query": max(returned_by_query.values(), default=0),
            "per_split": per_split,
        },
        "pairs": {
            "returned_before_threshold": len(results),
            "exact_unshifted_before_threshold": sum(bool(pair["exact_unshifted"]) for pair in results),
            "at_or_above_review_iou": len(flagged),
            "best_iou": max((pair["iou"] for pair in results), default=None),
            "best_iou_by_split": {split: best_by_split.get(split) for split in sorted(split_counts)},
            "by_split": {
                split: {"returned": result_counts[split], "exact_unshifted": exact_counts[split], "flagged": flagged_counts[split]}
                for split in sorted(split_counts)
            },
        },
        "review_sheets": [],
    }
    output = Path(out_dir) if out_dir is not None else default_output_dir(Path("data/processed/visual_duplicate_audit"))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "visual_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS)
        writer.writeheader()
        for pair in flagged:
            row = {key: pair[key] for key in PAIR_COLUMNS}
            row["query_codepoint"] = f"U+{pair['query_codepoint']:04X}"
            row["train_codepoint"] = f"U+{pair['train_codepoint']:04X}"
            writer.writerow(row)
    summary["review_sheets"] = _contact_sheets(flagged, masks, output / "visual_review")
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (output / "visual_summary.json").write_text(summary_text, encoding="utf-8")
    run_dir = os.environ.get("SDMD_RUN_DIR")
    if run_dir and Path(run_dir).resolve() != output.resolve():
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / "visual_summary.json", Path(run_dir) / "visual_summary.json")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    parser.add_argument("--split-table", type=Path, default=Path("data/processed/characters_v2.parquet"))
    parser.add_argument("--neighbours", type=int, default=16)
    parser.add_argument("--shift", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--review-iou", type=float, default=0.90)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    audit_visual_duplicates(
        args.sdf_cache, args.split_table, neighbours=args.neighbours,
        shift=args.shift, batch_size=args.batch_size, review_iou=args.review_iou,
        device=args.device, out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
