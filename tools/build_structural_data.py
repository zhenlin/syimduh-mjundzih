"""Freeze the v3c structural data contract (SR-0) from the G0 split, CHISE IDS and the SDF cache.

Writes manifest.json, rows.jsonl, vocab.json, queries.jsonl and audit.json under the run
directory ($SDMD_RUN_DIR when set, otherwise --out-dir). Audit checks against the plan's
expected counts are recorded, not enforced, so a mismatch can be investigated first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sdmd.model.device import DEFAULT_SEED, default_output_dir
from sdmd.structural_data import build_structural_data
from sdmd.types import CHISE_IDS_PATH


DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")
DEFAULT_UNIHAN = Path("data/unihan.p")
DEFAULT_OUT = Path("runs/structural-data")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--ids", type=Path, default=CHISE_IDS_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--unihan", type=Path, default=DEFAULT_UNIHAN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    return build_structural_data(
        split_manifest=args.split_manifest,
        ids_path=args.ids,
        data_dir=args.data_dir,
        sdf_cache=args.sdf_cache,
        unihan=args.unihan,
        seed=args.seed,
        out_dir=default_output_dir(args.out_dir),
    )


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
