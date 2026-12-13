"""Mocked, offline tests for pinned external-data fetching."""

from __future__ import annotations

import hashlib
import json
import pickle
from urllib.parse import unquote

from tools import fetch_external_data as fetcher


def test_ids_fetch_normalises_metadata_and_preserves_source_provenance(tmp_path, monkeypatch):
    calls = []

    def download(url):
        calls.append(url)
        return (
            ";; hand-written fixture\n"
            "U+6CB3\t河\t⿰氵可\t@apparent=⿰氵可\tapparent=河\t?\t\n"
        ).encode()

    external = tmp_path / "data/external"
    external.mkdir(parents=True)
    (external / "SOURCES.json").write_text(json.dumps({"files": {"old": {"version": "keep"}}}), encoding="utf-8")
    run_dir = tmp_path / "run"
    monkeypatch.setenv("SDMD_RUN_DIR", str(run_dir))

    summary = fetcher.fetch_external_data("ids", root=tmp_path, downloader=download)
    assert len(calls) == 13
    assert any("IDS-UCS-Basic.txt" in url for url in calls)
    assert (tmp_path / "data/external/IDS-UCS-Basic.txt").is_file()
    assert (tmp_path / "data/external/chise_ids.tsv").read_text(encoding="utf-8") == (
        "codepoint\tchar\tids\nU+6CB3\t河\t⿰氵可\nU+6CB3\t河\t河\n"
    )
    assert summary["files"]["chise_ids.tsv"]["row_count"] == 2
    source = json.loads((external / "SOURCES.json").read_text(encoding="utf-8"))
    assert source["files"]["old"] == {"version": "keep"}
    assert source["files"]["IDS-UCS-Basic.txt"]["licence"] == "GPL v2 or later"
    assert source["files"]["IDS-UCS-Basic.txt"]["sha256"] == hashlib.sha256(download(calls[0])).hexdigest()
    assert (run_dir / "fetch_summary.json").read_bytes() == (external / "fetch_summary.json").read_bytes()


def test_ids_normaliser_accepts_u_dash_supplementary_codepoints_and_rejects_non_scalars(tmp_path):
    raw = tmp_path / "ids.txt"
    output = tmp_path / "chise_ids.tsv"
    raw.write_text(
        ";; hand-written identifier fixture\n"
        "U+6CB3\t河\t⿰氵可\n"
        "U-00020000\t𠀀\t⿰亻乙\n"
        "U-0000D800\tinvalid\t⿰一二\n"
        "U-00110000\tinvalid\t⿰一二\n"
        "U-0002GG00\tinvalid\t⿰一二\n",
        encoding="utf-8",
    )
    rows = fetcher._normalise_ids([raw], output)
    assert rows == 2
    assert output.read_text(encoding="utf-8") == (
        "codepoint\tchar\tids\n"
        "U+6CB3\t河\t⿰氵可\n"
        "U+20000\t𠀀\t⿰亻乙\n"
    )


def test_qieyun_files_stay_separate_and_concordance_is_atomic(tmp_path, monkeypatch):
    payloads = {
        "廣韻.csv": "字頭,小韻號\n東,22\n".encode(),
        "字序表.csv": "原書小韻號,小韻字號,sbgy_id\n22,1a1,022.01\n".encode(),
    }
    calls = []

    def download(url):
        calls.append(url)
        decoded = unquote(url)
        for marker, payload in payloads.items():
            if marker in decoded:
                return payload
        raise AssertionError(url)

    data = tmp_path / "data"
    data.mkdir()
    with (data / "unihan.p").open("wb") as stream:
        pickle.dump({ord("東"): {"kSBGY": ("022.01",)}}, stream)

    def fake_builder(guangyun, crosswalk, unihan, output):
        assert guangyun.read_bytes() == payloads["廣韻.csv"]
        assert crosswalk.read_bytes() == payloads["字序表.csv"]
        assert unihan[ord("東")]["kSBGY"] == ("022.01",)
        output.write_text("codepoint,sbgy_position\n26481,022.01\n", encoding="utf-8")

    monkeypatch.setattr("sdmd.phonology.middle_chinese.qieyun.build_concordance", fake_builder)
    summary = fetcher.fetch_external_data("qieyun", root=tmp_path, downloader=download)
    assert len(calls) == 2
    assert "%E9%9F%BB%E6%9B%B8/%E5%BB%A3%E9%9F%BB.csv" in calls[0]
    assert (data / "external/qieyun_guangyun.csv").read_bytes() == payloads["廣韻.csv"]
    assert (data / "external/qieyun_sbgy_crosswalk.csv").read_bytes() == payloads["字序表.csv"]
    assert (data / "external/qieyun_mc.csv").read_text(encoding="utf-8").count("\n") == 2
    assert summary["files"]["qieyun_mc.csv"]["row_count"] == 1


def test_mmah_raw_files_are_preserved_and_only_selected_sources_fetch(tmp_path):
    payloads = {
        "dictionary.txt": '{"character":"河"}\n'.encode(),
        "graphics.txt": '{"character":"河","strokes":[]}\n'.encode(),
    }
    calls = []

    def download(url):
        calls.append(url)
        return payloads[next(name for name in payloads if name in url)]

    summary = fetcher.fetch_external_data("mmah", root=tmp_path, downloader=download)
    assert len(calls) == 2
    external = tmp_path / "data/external"
    assert (external / "makemeahanzi_dictionary.jsonl").read_bytes() == payloads["dictionary.txt"]
    assert (external / "makemeahanzi_graphics.jsonl").read_bytes() == payloads["graphics.txt"]
    assert summary["files"]["makemeahanzi_dictionary.jsonl"]["licence"] == "LGPL v3 or later"
    assert summary["files"]["makemeahanzi_graphics.jsonl"]["licence"] == "Arphic Public License"
