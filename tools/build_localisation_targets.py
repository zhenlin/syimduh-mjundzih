"""Build split-isolated Make Me a Hanzi role occupancy targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from sdmd.ids.regions import localisation_targets
from sdmd.ids.parser import annotate_roles, load_ids, load_mmah_etymologies, parse_ids
from sdmd.types import CHISE_IDS_PATH, MMAH_DICTIONARY_PATH, MMAH_GRAPHICS_PATH


def build_targets(records, dictionaries, graphics, annotations, *, split_name: str, split_hash: str):
    selected = [r for r in records if r["split"] == split_name]
    codepoints, targets, masks = [], [], []
    for row in selected:
        cp = int(row["codepoint"])
        if cp not in dictionaries or cp not in graphics:
            continue
        annotation = annotations.get(cp)
        if annotation is None or not _direct_decomposition_agrees(dictionaries[cp], annotation):
            continue
        if len(dictionaries[cp].get("matches") or []) != len(graphics[cp].get("strokes") or []):
            continue
        target, mask = localisation_targets(
            dictionaries[cp], graphics[cp], semantic_side=annotation.semantic_side,
            phonetic_side=annotation.phonetic_side,
        )
        if mask.all():
            codepoints.append(cp); targets.append(target); masks.append(mask)
    return (np.asarray(codepoints, dtype=np.int32),
            np.asarray(targets, dtype=np.float32).reshape(-1, 2, 16, 16),
            np.asarray(masks, dtype=np.bool_).reshape(-1, 2), split_hash)


def _direct_decomposition_agrees(record, annotation):
    try:
        tree = parse_ids(record.get("decomposition", ""))
    except ValueError:
        return False
    etymology = record.get("etymology") or {}
    if tree.token != "⿰" or len(tree.children) != 2:
        return False
    children = [child.token for child in tree.children]
    sem_side = annotation.semantic_side
    phon_side = annotation.phonetic_side
    return children[sem_side] == etymology.get("semantic") and children[phon_side] == etymology.get("phonetic")


def _jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if isinstance(row.get("character"), str) and len(row["character"]) == 1:
                    yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("data/processed/characters_v2.parquet"))
    parser.add_argument("--ids", type=Path, default=CHISE_IDS_PATH)
    parser.add_argument("--dictionary", type=Path, default=MMAH_DICTIONARY_PATH)
    parser.add_argument("--graphics", type=Path, default=MMAH_GRAPHICS_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    import pyarrow.parquet as pq

    records = pq.read_table(args.table, columns=["codepoint", "split"]).to_pylist()
    dictionaries = {ord(row["character"]): row for row in _jsonl(args.dictionary)}
    graphics = {ord(row["character"]): row for row in _jsonl(args.graphics)}
    ids = load_ids(args.ids)
    etymologies = load_mmah_etymologies(args.dictionary)
    annotations = annotate_roles(ids, etymologies)
    digest = hashlib.sha256(args.table.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train"] + sorted({row["split"] for row in records if row["split"].startswith(("val_", "test_"))})
    written = {}
    for split in splits:
        cp, target, mask, _ = build_targets(records, dictionaries, graphics, annotations,
                                             split_name=split, split_hash=digest)
        name = "loc_targets.npz" if split == "train" else f"loc_targets_{split}.npz"
        np.savez_compressed(args.out_dir / name, codepoints=cp, targets=target, mask=mask,
                            split_sha256=np.asarray(digest))
        written[split] = int(len(cp))
    summary = {"split_sha256": digest, "rows": written}
    summary_path = args.out_dir / "localisation_targets_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    run_dir = os.environ.get("SDMD_RUN_DIR")
    if run_dir:
        target = Path(run_dir) / summary_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != summary_path.resolve():
            shutil.copy2(summary_path, target)
    return summary


if __name__ == "__main__":
    main()
