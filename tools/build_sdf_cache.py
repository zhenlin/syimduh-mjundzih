"""Build the local Source Han Sans Traditional Chinese SDF cache."""

from __future__ import annotations

import argparse
import json

from sdmd.glyph.cache import DEFAULT_CACHE_PREFIX, build_sdf_cache
from sdmd.glyph.sdf import DEFAULT_FONT
from sdmd.model.device import default_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default=str(DEFAULT_FONT))
    parser.add_argument("--out", default=str(DEFAULT_CACHE_PREFIX))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sample-size", type=int)
    args = parser.parse_args()
    data_path, meta_path = build_sdf_cache(
        args.font, args.out, workers=args.workers, sample_size=args.sample_size
    )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = {
        "glyphs": len(metadata["codepoints"]),
        "size_bytes": data_path.stat().st_size,
        "shape": metadata["shape"],
        "dtype": metadata["dtype"],
        "font_sha256": metadata["font_sha256"],
    }
    run_dir = default_output_dir(data_path.parent)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {data_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
