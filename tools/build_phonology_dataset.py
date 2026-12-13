"""Build the character table, inventories and split summary."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from sdmd.glyph.sdf import DEFAULT_FONT
from sdmd.ids.parser import component_sets, direct_component_sets, load_ids, load_mmah_etymologies
from sdmd.types import CHISE_IDS_PATH, MMAH_DICTIONARY_PATH, SPLIT_NAMES, is_ideograph
from sdmd.phonology.splits import build_split_assignments, variant_clusters


DEFAULT_UNIHAN = Path("data/unihan.p")
DEFAULT_OUTPUT = Path("data/processed")
DEFAULT_QIEYUN = Path("data/external/qieyun_mc.csv")


def font_population(font_path: Path) -> set[int]:
    """Return ideographs in the exact §2.5 ranges present in the font cmap."""
    from fontTools.ttLib import TTFont

    font = TTFont(font_path, lazy=True)
    try:
        return {cp for cp in font.getBestCmap() if is_ideograph(cp)}
    finally:
        font.close()


def cache_population(meta_path: Path) -> list[int]:
    """Read the cache's ordered codepoint list, preserving cache row indices."""
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    codepoints = metadata.get("codepoints")
    if not isinstance(codepoints, list):
        raise ValueError(f"{meta_path} has no ordered 'codepoints' list")
    result = [int(cp) for cp in codepoints]
    if not result or not all(is_ideograph(cp) for cp in result):
        raise ValueError("SDF metadata must contain only supported unified ideographs")
    if len(result) != len(set(result)):
        raise ValueError("SDF metadata codepoints must be unique")
    return result


def _load_pickle(path: Path) -> dict[int, dict[str, Any]]:
    with path.open("rb") as stream:
        return pickle.load(stream)


def _radical_fields(entry: dict[str, Any]) -> tuple[int, bool, int]:
    values = entry.get("kRSUnicode", ())
    if isinstance(values, str):
        values = values.split()
    if not values:
        return -1, False, -1
    match = re.match(r"^(\d+)(['′]?)[.](-?[0-9]+)$", values[0])
    if not match:
        return -1, False, -1
    radical = int(match.group(1))
    return radical - 1, bool(match.group(2)), int(match.group(3))


def build_dataset(
    unihan: dict[int, dict[str, Any]],
    population,
    *,
    output_dir: Path = DEFAULT_OUTPUT,
    qieyun_path: Path = DEFAULT_QIEYUN,
    ids_path: Path = CHISE_IDS_PATH,
    mmah_path: Path = MMAH_DICTIONARY_PATH,
    pilot_path: Path | None = Path("data/processed/pilot_heldout.txt"),
    audited_path: Path | None = Path("data/families_audited.csv"),
    visual_duplicates: Iterable[tuple[int, int]] = (),
) -> dict[str, Any]:
    """Build parquet and summary outputs from local inputs and optional annotations."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sdmd.phonology.inventory import (
        build_inventories,
        cantonese_readings,
        mandarin_readings,
        write_inventories,
    )
    from sdmd.phonology.middle_chinese.qieyun import load_readings
    if isinstance(population, (set, frozenset)):
        population_order = sorted(cp for cp in population if is_ideograph(cp))
    else:
        population_order = list(dict.fromkeys(cp for cp in population if is_ideograph(cp)))
    population = set(population_order)
    # Queries use the full lexicon, including readings absent from this font.
    mc_by_cp, mc_status = load_readings(qieyun_path, unihan, unihan if qieyun_path.is_file() else ())
    inventories = build_inventories(unihan, mc_by_cp)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_inventories(inventories, output_dir)

    variant_ids = variant_clusters(unihan, population)
    ids_by_cp: dict[int, set[int]] = {}
    ids_direct_by_cp: dict[int, set[int]] = {}
    if ids_path.is_file():
        ids = load_ids(ids_path)
        ids_by_cp = component_sets(ids, variant_ids)
        ids_direct_by_cp = direct_component_sets(ids, variant_ids)

    mmah = load_mmah_etymologies(mmah_path)
    splits = build_split_assignments(
        unihan,
        population,
        mm_phonetic={cp: record["phonetic"] for cp, record in mmah.items() if record["phonetic"]},
        mm_semantic={cp: record["semantic"] for cp, record in mmah.items() if record["semantic"]},
        ids_components=ids_by_cp,
        ids_direct_components=ids_direct_by_cp,
        pilot_path=pilot_path,
        audited_path=audited_path,
        visual_duplicates=visual_duplicates,
    )

    syllable_indexes = {
        variety: {syllable: index for index, syllable in enumerate(spec.syllables)}
        for variety, spec in inventories.items()
    }
    records = []
    for cp in population_order:
        entry = unihan.get(cp, {})
        mandarin = mandarin_readings(entry)
        # The inventory pass has already logged the audited corrections.
        cantonese = cantonese_readings(entry, log_corrections=False)
        mandarin_ids = [syllable_indexes["mandarin"][s] for s in mandarin]
        cantonese_ids = [syllable_indexes["cantonese"][s] for s in cantonese]
        mc_ids = list(dict.fromkeys(
            syllable_indexes["middle_chinese"][reading.position_label]
            for reading in mc_by_cp.get(cp, ())
        ))
        radical_idx, radical_simpl, residual_strokes = _radical_fields(entry)
        try:
            total_strokes = int((entry.get("kTotalStrokes") or ("",))[0])
        except (ValueError, TypeError, IndexError):
            total_strokes = None
        cluster_id = splits.variant_cluster_ids[cp]
        cluster = splits.clusters[cluster_id]
        records.append({
            "codepoint": cp,
            "char": chr(cp),
            "glyph_cache_idx": len(records),
            "variant_cluster_id": cluster_id,
            "family_key": cluster.family_key,
            "family_tags": sorted(cluster.family_tags),
            "split": splits.assignments[cluster_id],
            "radical_idx": radical_idx,
            "radical_simpl": radical_simpl,
            "residual_strokes": residual_strokes,
            "total_strokes": total_strokes,
            "mandarin_syll_idxs": mandarin_ids,
            "mandarin_primary_idx": mandarin_ids[0] if entry.get("kMandarin") else -1,
            "cantonese_syll_idxs": cantonese_ids,
            "mc_syll_idxs": mc_ids,
            "mc_status": mc_status.get(cp, "missing"),
            "mmah_type": mmah.get(cp, {}).get("type"),
            "mmah_semantic": mmah.get(cp, {}).get("semantic"),
            "mmah_phonetic": mmah.get(cp, {}).get("phonetic"),
            "ids_components": sorted(cluster.ids_components),
        })

    schema = pa.schema([
        ("codepoint", pa.int32()), ("char", pa.string()), ("glyph_cache_idx", pa.int32()),
        ("variant_cluster_id", pa.int32()), ("family_key", pa.string()),
        ("family_tags", pa.list_(pa.string())), ("split", pa.string()),
        ("radical_idx", pa.int16()), ("radical_simpl", pa.bool_()),
        ("residual_strokes", pa.int16()), ("total_strokes", pa.int16()),
        ("mandarin_syll_idxs", pa.list_(pa.int32())), ("mandarin_primary_idx", pa.int32()),
        ("cantonese_syll_idxs", pa.list_(pa.int32())), ("mc_syll_idxs", pa.list_(pa.int32())),
        ("mc_status", pa.string()), ("mmah_type", pa.string()),
        ("mmah_semantic", pa.string()), ("mmah_phonetic", pa.string()),
        ("ids_components", pa.list_(pa.int32())),
    ])
    table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(table, output_dir / "characters_v2.parquet")
    summary = _build_summary(records, splits, population)
    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return summary


def _build_summary(records, splits, population: set[int]) -> dict[str, Any]:
    split_counts = Counter(row["split"] for row in records)
    cluster_sets = {split: set() for split in SPLIT_NAMES}
    for row in records:
        cluster_sets[row["split"]].add(row["variant_cluster_id"])
    cluster_counts = {split: len(cluster_sets[split]) for split in SPLIT_NAMES}
    codepoint_counts = {split: int(split_counts.get(split, 0)) for split in SPLIT_NAMES}
    label_coverage = {}
    for split in SPLIT_NAMES:
        subset = [row for row in records if row["split"] == split]
        label_coverage[split] = {
            "mandarin": sum(bool(row["mandarin_syll_idxs"]) for row in subset),
            "mandarin_primary": sum(row["mandarin_primary_idx"] >= 0 for row in subset),
            "radical": sum(row["radical_idx"] >= 0 for row in subset),
            "strokes": sum(row["total_strokes"] is not None for row in subset),
            "semantic": sum(bool(row["mmah_semantic"]) for row in subset),
            "cantonese": sum(bool(row["cantonese_syll_idxs"]) for row in subset),
            "middle_chinese": sum(bool(row["mc_syll_idxs"]) for row in subset),
        }
    mc_status_counts = {
        split: dict(Counter(row["mc_status"] for row in records if row["split"] == split))
        for split in SPLIT_NAMES
    }
    demo_splits = {}
    demo_path = Path("data/mandarin-demo.csv")
    if demo_path.is_file():
        with demo_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            expected_columns = ["codepoint", "reading", "initial", "medial", "nucleus", "coda", "tone"]
            if reader.fieldnames != expected_columns:
                raise ValueError(f"Unexpected mandarin-demo.csv columns: {reader.fieldnames!r}")
            split_by_cp = {int(row["codepoint"]): row["split"] for row in records}
            for row in reader:
                cp = int(row["codepoint"])
                if cp in population:
                    demo_splits[chr(cp)] = split_by_cp[cp]
    return {
        "codepoints": len(population),
        "variant_clusters": len(splits.clusters),
        "clusters_per_split": cluster_counts,
        "codepoints_per_split": codepoint_counts,
        "label_coverage": label_coverage,
        "middle_chinese_status_per_split": mc_status_counts,
        "quarantine_clusters": cluster_counts["quarantine"],
        "quarantine": splits.quarantine_summary,
        "residual_ids_overlap_clusters": list(splits.residual_ids_overlap),
        "residual_ids_overlap_count": len(splits.residual_ids_overlap),
        "demo_splits": demo_splits,
    }


def _parse_visual_duplicate(value: str) -> tuple[int, int]:
    """Parse one reviewed pair written as two U+XXXX codepoints."""
    match = re.fullmatch(r"U\+([0-9A-Fa-f]{4,6}),U\+([0-9A-Fa-f]{4,6})", value)
    if match is None:
        raise argparse.ArgumentTypeError(
            "expected U+TRAIN,U+EVAL with 4–6 hexadecimal digits per codepoint"
        )
    train_cp, eval_cp = (int(part, 16) for part in match.groups())
    if any(cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF for cp in (train_cp, eval_cp)):
        raise argparse.ArgumentTypeError("codepoints must be Unicode scalar values")
    return train_cp, eval_cp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unihan", type=Path, default=DEFAULT_UNIHAN)
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--sdf-meta", type=Path)
    parser.add_argument("--external-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pilot-heldout", type=Path, default=Path("data/processed/pilot_heldout.txt"))
    parser.add_argument("--audited", type=Path, default=Path("data/families_audited.csv"))
    parser.add_argument(
        "--visual-duplicate", type=_parse_visual_duplicate, action="append", default=[],
        metavar="U+TRAIN,U+EVAL",
        help="reviewed train/evaluation visual duplicate pair; may be repeated",
    )
    args = parser.parse_args()
    population = cache_population(args.sdf_meta) if args.sdf_meta else font_population(args.font)
    external_dir = args.external_dir
    summary = build_dataset(
        _load_pickle(args.unihan),
        population,
        output_dir=args.out_dir,
        qieyun_path=external_dir / "qieyun_mc.csv",
        ids_path=external_dir / "chise_ids.tsv",
        mmah_path=external_dir / "makemeahanzi_dictionary.jsonl",
        pilot_path=args.pilot_heldout,
        audited_path=args.audited,
        visual_duplicates=args.visual_duplicate,
    )
    run_dir = os.environ.get("SDMD_RUN_DIR")
    if run_dir:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        summary_path = args.out_dir / "split_summary.json"
        if summary_path.parent.resolve() != run_path.resolve():
            shutil.copy2(summary_path, run_path / summary_path.name)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
