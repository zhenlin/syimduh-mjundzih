"""Evaluate the frozen-split reading baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from sdmd.eval.baselines import evaluate_baselines
from sdmd.eval.reader_protocol import TEST_SPLITS, sha256_file, validate_split_hash
from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import default_output_dir, resolve_device
from sdmd.phonology.inventory import load_inventory
from sdmd.types import SPLIT_NAMES


def run_baselines(*, data_dir, table_path, sdf_cache, splits, languages, device):
    records = pq.read_table(
        table_path, filters=[("split", "in", ["train", *splits])],
    ).to_pylist()
    cache = SDFCacheReader(sdf_cache)
    for row in records:
        index = row["glyph_cache_idx"]
        if not 0 <= index < len(cache) or cache.metadata["codepoints"][index] != row["codepoint"]:
            raise ValueError("SDF cache and character table disagree")
    inventories = {name: load_inventory(data_dir / f"inventory_{name}.parquet") for name in languages}
    return evaluate_baselines(
        records=records, cache=cache, inventories=inventories, splits=splits,
        split_sha256=sha256_file(table_path), languages=languages,
        device=resolve_device(None if device == "auto" else device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split-table", type=Path)
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    parser.add_argument("--splits", nargs="+", choices=SPLIT_NAMES, default=["val_in", "val_ood"])
    parser.add_argument("--languages", nargs="+", choices=("mandarin", "cantonese", "middle_chinese"), default=["mandarin"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path)
    args = parser.parse_args()
    table_path = args.split_table or args.data_dir / "characters_v2.parquet"
    if set(args.splits) & TEST_SPLITS:
        parser.error("test baselines are part of tools.eval_reader --final --manifest")
    if any(not split.startswith("val_") for split in args.splits):
        parser.error("baseline development is restricted to validation splits")
    if args.split_manifest:
        validate_split_hash(json.loads(args.split_manifest.read_text(encoding="utf-8")), table_path)
    result = run_baselines(data_dir=args.data_dir, table_path=table_path, sdf_cache=args.sdf_cache,
                           splits=args.splits, languages=args.languages, device=args.device)
    out = args.out or default_output_dir("runs") / "baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
