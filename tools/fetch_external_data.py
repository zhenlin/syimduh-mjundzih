"""Fetch pinned, licensed linguistic sources and record their provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Callable
from urllib.parse import quote
from urllib.request import urlopen

logger = logging.getLogger(__name__)

BASE = Path("data/external")
TSHET_COMMIT = "21585e22c8a730ca2fd175112f4d18e16d5ce578"
CHISE_COMMIT = "705448fa48702f98de8a23bd69349028270c9814"
MMAH_COMMIT = "bddc96d41bef78427ed0e034e9f7e31d71fd1b92"
TSHET_LICENSE = "CC0 1.0"
CHISE_LICENSE = "GPL v2 or later"
MMAH_LICENSES = {
    "dictionary.txt": "LGPL v3 or later",
    "graphics.txt": "Arphic Public License",
}

QIEYUN_FILES = {
    "qieyun_guangyun.csv": "韻書/廣韻.csv",
    "qieyun_sbgy_crosswalk.csv": "src/字序表.csv",
}
CHISE_FILES = (
    "IDS-UCS-Basic.txt", "IDS-UCS-Ext-A.txt",
    *(f"IDS-UCS-Ext-B-{number}.txt" for number in range(1, 7)),
    *(f"IDS-UCS-Ext-{letter}.txt" for letter in "CDEFG"),
)
MMAH_FILES = {
    "makemeahanzi_dictionary.jsonl": "dictionary.txt",
    "makemeahanzi_graphics.jsonl": "graphics.txt",
}


def _url(repository: str, commit: str, source_path: str) -> str:
    encoded_path = quote(source_path, safe="/")
    return f"https://raw.githubusercontent.com/{repository}/{commit}/{encoded_path}"


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_text(path: Path, text: str) -> None:
    _atomic_bytes(path, text.encode("utf-8"))


def _download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def _row_count(name: str, payload: bytes) -> int:
    text = payload.decode("utf-8-sig")
    if name.endswith(".csv"):
        return max(0, sum(1 for row in csv.reader(text.splitlines()) if row) - 1)
    if name.startswith("IDS-"):
        return sum(1 for line in text.splitlines() if line.strip() and not line.lstrip().startswith(";;"))
    if name.endswith(".jsonl") or name in {"dictionary.txt", "graphics.txt"}:
        return sum(1 for line in text.splitlines() if line.strip())
    return sum(1 for line in text.splitlines() if line.strip())


def _fetch_one(
    *, repository: str, commit: str, source_path: str, output: Path, licence: str,
    downloader: Callable[[str], bytes],
) -> dict[str, object]:
    url = _url(repository, commit, source_path)
    payload = downloader(url)
    _atomic_bytes(output, payload)
    return {
        "url": url,
        "version": commit,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "licence": licence,
        "row_count": _row_count(source_path, payload),
    }


def _normalise_ids(raw_files: list[Path], output: Path) -> int:
    records: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for path in raw_files:
        text = path.read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith(";;"):
                continue
            columns = line.split("\t")
            if len(columns) < 3:
                continue
            cp_token, char = columns[0].strip(), columns[1].strip()
            match = re.fullmatch(r"U\+([0-9A-Fa-f]{1,6})|U-([0-9A-Fa-f]{8})", cp_token)
            if match is None:
                continue
            try:
                codepoint = int(match.group(1) or match.group(2), 16)
                if not 0 <= codepoint <= 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                    continue
            except ValueError:
                continue
            canonical_cp = f"U+{codepoint:04X}"
            for alternative in columns[2:]:
                expression = alternative.strip()
                if expression in {"", "?"}:
                    continue
                if expression.startswith("@apparent="):
                    expression = expression.removeprefix("@apparent=").strip()
                elif expression.startswith("apparent="):
                    expression = expression.removeprefix("apparent=").strip()
                if expression in {"", "?"}:
                    continue
                record = (canonical_cp, char, expression)
                if record not in seen:
                    seen.add(record)
                    records.append(record)
    lines = ["codepoint\tchar\tids\n"]
    lines.extend("\t".join(record) + "\n" for record in records)
    _atomic_text(output, "".join(lines))
    return len(records)


def _load_existing_sources(path: Path) -> dict:
    if not path.is_file():
        return {"files": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid provenance file: {path}")
    value.setdefault("files", {})
    if not isinstance(value["files"], dict):
        raise ValueError(f"Invalid 'files' mapping in {path}")
    return value


def fetch_external_data(
    only: str = "all", *, root: str | Path = ".", downloader: Callable[[str], bytes] = _download,
) -> dict[str, object]:
    """Fetch selected source groups under *root* and merge provenance records."""
    if only not in {"qieyun", "ids", "mmah", "all"}:
        raise ValueError("only must be one of qieyun, ids, mmah or all")
    root = Path(root)
    external = root / BASE
    external.mkdir(parents=True, exist_ok=True)
    sources_path = external / "SOURCES.json"
    provenance = _load_existing_sources(sources_path)
    files: dict[str, dict[str, object]] = provenance["files"]
    selected = {"qieyun", "ids", "mmah"} if only == "all" else {only}
    summary: dict[str, object] = {"only": only, "files": {}}
    fetched_summary: dict[str, dict[str, object]] = summary["files"]

    if "qieyun" in selected:
        for output_name, source_path in QIEYUN_FILES.items():
            record = _fetch_one(
                repository="nk2028/tshet-uinh-data", commit=TSHET_COMMIT,
                source_path=source_path, output=external / output_name,
                licence=TSHET_LICENSE, downloader=downloader,
            )
            files[output_name] = record
            fetched_summary[output_name] = record
        unihan_path = root / "data/unihan.p"
        with unihan_path.open("rb") as stream:
            unihan = pickle.load(stream)
        from sdmd.phonology.middle_chinese.qieyun import build_concordance
        output_path = external / "qieyun_mc.csv"
        fd, temp_name = tempfile.mkstemp(prefix=".qieyun_mc.", suffix=".tmp", dir=external)
        os.close(fd)
        temporary = Path(temp_name)
        try:
            build_concordance(external / "qieyun_guangyun.csv", external / "qieyun_sbgy_crosswalk.csv", unihan, temporary)
            os.replace(temporary, output_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        result = output_path.read_bytes()
        derived = {
            "derived_from": ["qieyun_guangyun.csv", "qieyun_sbgy_crosswalk.csv"],
            "version": TSHET_COMMIT,
            "sha256": hashlib.sha256(result).hexdigest(),
            "licence": TSHET_LICENSE,
            "row_count": _row_count("qieyun_mc.csv", result),
        }
        files["qieyun_mc.csv"] = derived
        fetched_summary["qieyun_mc.csv"] = derived

    if "ids" in selected:
        raw_paths = []
        for source_path in CHISE_FILES:
            raw_name = source_path
            record = _fetch_one(
                repository="chise/ids", commit=CHISE_COMMIT,
                source_path=source_path, output=external / raw_name,
                licence=CHISE_LICENSE, downloader=downloader,
            )
            files[raw_name] = record
            fetched_summary[raw_name] = record
            raw_paths.append(external / raw_name)
        derived_rows = _normalise_ids(raw_paths, external / "chise_ids.tsv")
        result = (external / "chise_ids.tsv").read_bytes()
        derived = {
            "derived_from": list(CHISE_FILES), "version": CHISE_COMMIT,
            "sha256": hashlib.sha256(result).hexdigest(), "licence": CHISE_LICENSE,
            "row_count": derived_rows,
        }
        files["chise_ids.tsv"] = derived
        fetched_summary["chise_ids.tsv"] = derived

    if "mmah" in selected:
        for output_name, source_path in MMAH_FILES.items():
            record = _fetch_one(
                repository="skishore/makemeahanzi", commit=MMAH_COMMIT,
                source_path=source_path, output=external / output_name,
                licence=MMAH_LICENSES[source_path], downloader=downloader,
            )
            files[output_name] = record
            fetched_summary[output_name] = record

    _atomic_text(sources_path, json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_text(external / "fetch_summary.json", summary_text)
    run_dir = os.environ.get("SDMD_RUN_DIR")
    if run_dir:
        _atomic_text(Path(run_dir) / "fetch_summary.json", summary_text)
    for filename, info in fetched_summary.items():
        logger.info("Fetched %s: %s rows, sha256=%s", filename, info.get("row_count"), info.get("sha256"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("qieyun", "ids", "mmah", "all"), default="all")
    parser.add_argument("--root", type=Path, default=Path("."), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fetch_external_data(args.only, root=args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
