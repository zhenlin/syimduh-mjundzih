"""Select held-out and novel semantic–phonetic pilot combinations."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from sdmd.model.device import default_output_dir
from sdmd.types import CHISE_IDS_PATH, MMAH_DICTIONARY_PATH
from sdmd.phonology.splits import variant_clusters
from sdmd.ids.parser import annotate_roles, load_ids, load_mmah_etymologies
from sdmd.ids.pairs import (
    build_pilot_candidates,
    heldout_codepoints,
    novel_combinations,
    pilot_split_audit,
    select_heldout_clusters,
    write_pilot_heldout,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, default=CHISE_IDS_PATH)
    parser.add_argument("--mmah", type=Path, default=MMAH_DICTIONARY_PATH)
    parser.add_argument("--unihan", type=Path, default=Path("data/unihan.p"))
    parser.add_argument("--sdf-meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/pilot_heldout.txt"))
    parser.add_argument("--split-table", type=Path, help="characters_v2.parquet for train-only novel pairs")
    parser.add_argument("--novel-out", type=Path, help="optional JSON output for novel role pairs")
    parser.add_argument("--max-semantics", type=int, default=20, help="maximum semantic components to sample (default: 20)")
    parser.add_argument("--per-semantic", type=int, default=5, help="maximum novel pairs per semantic component (default: 5)")
    args = parser.parse_args()
    if args.max_semantics <= 0:
        parser.error("--max-semantics must be positive")
    if args.per_semantic <= 0:
        parser.error("--per-semantic must be positive")
    if args.novel_out and not args.split_table:
        parser.error("--novel-out requires --split-table to identify training examples")
    for source in (args.ids, args.mmah):
        if not source.is_file():
            parser.error(f"Missing pilot source {source}")

    metadata = json.loads(args.sdf_meta.read_text(encoding="utf-8"))
    codepoints = metadata.get("codepoints")
    if not isinstance(codepoints, list):
        parser.error("SDF metadata must include its ordered codepoints list")
    population = {int(cp) for cp in codepoints}
    with args.unihan.open("rb") as stream:
        unihan = pickle.load(stream)
    representatives = variant_clusters(unihan, population)
    ids = load_ids(args.ids)
    etymologies = load_mmah_etymologies(args.mmah)
    annotations = annotate_roles(ids, etymologies)
    candidates = build_pilot_candidates(ids, annotations, population, representatives)
    cluster_splits = None
    if args.split_table:
        import pyarrow.parquet as pq

        # After the split is built, honour its exclusions and never regenerate
        # the original hold-out file while requesting new combinations.
        table = pq.read_table(args.split_table, columns=["variant_cluster_id", "split"])
        cluster_splits = {}
        for cid, split in zip(*[col.to_pylist() for col in table.columns], strict=True):
            if cluster_splits.setdefault(cid, split) != split:
                parser.error("a variant cluster occurs in multiple splits")
        if cluster_splits.keys() != set(representatives.values()):
            parser.error("split table and glyph cache have different variant clusters")
        held_clusters = {cid for cid in cluster_splits if cluster_splits[cid] == "pilot_heldout"}
    else:
        held_clusters = select_heldout_clusters(candidates)
    held_codepoints = heldout_codepoints(held_clusters, representatives)
    if cluster_splits is None:
        write_pilot_heldout(args.out, held_codepoints)
    unseen = []
    split_audit = {}
    if cluster_splits is not None:
        unseen = novel_combinations(
            candidates,
            ids,
            representatives,
            cluster_splits=cluster_splits,
            heldout_clusters=held_clusters,
            max_semantics=args.max_semantics,
            per_semantic=args.per_semantic,
        )
        split_audit = pilot_split_audit(candidates, cluster_splits, unseen)
        if args.novel_out:
            args.novel_out.parent.mkdir(parents=True, exist_ok=True)
            args.novel_out.write_text(json.dumps([
                {
                    "semantic_component": chr(semantic),
                    "phonetic_component": chr(phonetic),
                    "semantic_side": semantic_side,
                    "phonetic_side": phonetic_side,
                }
                for semantic, phonetic, semantic_side, phonetic_side in unseen
            ], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_data = {
        "parsed_characters": len(ids),
        "role_annotated_characters": len(annotations),
        "pilot_candidates": len(candidates),
        "distinct_role_pairs": len({candidate.pair for candidate in candidates}),
        "heldout_variant_clusters": len(held_clusters),
        "heldout_codepoints": len(held_codepoints),
        "novel_combinations": len(unseen),
        "novel_combinations_requires_split_table": cluster_splits is None,
    }
    if cluster_splits is not None:
        summary_data.update(split_audit)
        summary_data["novel_selection"] = {
            "requested_ceiling": {
                "max_semantics": args.max_semantics,
                "per_semantic": args.per_semantic,
            },
            "actual": {
                "semantic_components": len({row[0] for row in unseen}),
                "combinations": len(unseen),
            },
        }
    summary = json.dumps(summary_data, ensure_ascii=False, indent=2, sort_keys=True)
    output_dir = default_output_dir(args.novel_out.parent if args.novel_out else args.out.parent)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pilot_summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
