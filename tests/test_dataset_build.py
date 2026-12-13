"""Offline end-to-end tests for the phonology dataset builder."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from sdmd.glyph.cache import font_codepoints
from sdmd.glyph.sdf import DEFAULT_FONT
from sdmd.phonology.splits import build_split_assignments
from tools import build_phonology_dataset


def test_cli_builds_ordered_dataset_and_copies_summary_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Synthetic entries deliberately include a variant edge and a Hanyu-only
    # reading, while omitting every optional external-data file.
    wang, gua, wang_variant, hanyu_only, unannotated = map(
        ord, ("王", "咼", "玊", "兀", "丂")
    )
    unihan = {
        wang: {
            "kRSUnicode": ("96.-1",),
            "kTotalStrokes": ("4",),
            "kMandarin": ("wáng",),
            "kCantonese": ("wong4",),
            "kPhonetic": ("700",),
            "kSimplifiedVariant": (f"U+{wang_variant:04X}<T",),
        },
        gua: {
            "kRSUnicode": ("30.6",),
            "kMandarin": ("guō",),
            "kCantonese": ("wo1",),
            "kPhonetic": ("700",),
        },
        wang_variant: {
            "kRSUnicode": ("96.0",),
            "kTotalStrokes": ("5",),
            "kMandarin": ("sù",),
        },
        hanyu_only: {
            "kRSUnicode": ("5.1",),
            "kTotalStrokes": ("3",),
            "kHanyuPinyin": ("00001.010:wù",),
        },
        unannotated: {"kRSUnicode": ("5.1",)},
    }
    unihan_path = tmp_path / "unihan.p"
    unihan_path.write_bytes(pickle.dumps(unihan))
    # Intentionally unsorted: glyph_cache_idx must follow cache metadata order.
    cache_order = [gua, wang, wang_variant, hanyu_only, unannotated]
    metadata_path = tmp_path / "sdf.meta.json"
    metadata_path.write_text(
        json.dumps({"codepoints": cache_order}), encoding="utf-8"
    )
    output_dir = tmp_path / "processed"
    run_dir = tmp_path / "run"
    missing_external = tmp_path / "no-external-data"

    monkeypatch.setenv("SDMD_RUN_DIR", str(run_dir))
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_phonology_dataset",
            "--unihan", str(unihan_path),
            "--sdf-meta", str(metadata_path),
            "--external-dir", str(missing_external),
            "--out-dir", str(output_dir),
            "--pilot-heldout", str(tmp_path / "absent-pilot.txt"),
            "--audited", str(tmp_path / "absent-audited.csv"),
        ],
    )
    build_phonology_dataset.main()

    import pyarrow.parquet as pq

    table = pq.read_table(output_dir / "characters_v2.parquet")
    rows = table.to_pylist()
    assert [row["codepoint"] for row in rows] == cache_order
    assert [row["glyph_cache_idx"] for row in rows] == list(range(len(cache_order)))

    rows_by_cp = {row["codepoint"]: row for row in rows}
    wang_row = rows_by_cp[wang]
    variant_row = rows_by_cp[wang_variant]
    assert wang_row["variant_cluster_id"] == variant_row["variant_cluster_id"]
    assert wang_row["split"] == variant_row["split"]
    assert wang_row["radical_idx"] == 95
    assert wang_row["residual_strokes"] == -1
    assert wang_row["total_strokes"] == 4
    assert wang_row["mandarin_syll_idxs"]
    assert wang_row["mandarin_primary_idx"] == wang_row["mandarin_syll_idxs"][0]
    assert wang_row["cantonese_syll_idxs"]

    hanyu_row = rows_by_cp[hanyu_only]
    assert len(hanyu_row["mandarin_syll_idxs"]) == 1
    assert hanyu_row["mandarin_primary_idx"] == -1
    assert hanyu_row["total_strokes"] == 3
    assert rows_by_cp[gua]["total_strokes"] is None
    assert rows_by_cp[unannotated]["mandarin_syll_idxs"] == []
    assert rows_by_cp[unannotated]["mandarin_primary_idx"] == -1
    assert rows_by_cp[unannotated]["cantonese_syll_idxs"] == []

    # The absent Qieyun file is an ordinary offline path, not an error.
    assert all(row["mc_syll_idxs"] == [] for row in rows)
    assert all(row["mc_status"] == "missing" for row in rows)

    summary_path = output_dir / "split_summary.json"
    copied_summary = run_dir / "split_summary.json"
    assert copied_summary.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert json.loads(copied_summary.read_text(encoding="utf-8")) == summary
    assert summary["codepoints"] == len(cache_order)
    assert "咼" in summary["demo_splits"]
    assert summary["demo_splits"]["咼"] == rows_by_cp[gua]["split"]


def test_local_population_split_assignments_have_expected_coverage() -> None:
    unihan_path = Path("data/unihan.p")
    font_path = Path(DEFAULT_FONT)
    if not unihan_path.is_file() or not font_path.is_file():
        pytest.skip("local Unihan pickle or Source Han Sans font is not present")
    with unihan_path.open("rb") as stream:
        unihan = pickle.load(stream)
    population = set(font_codepoints(font_path))
    assert len(population) == 29_868

    result = build_split_assignments(
        unihan,
        population,
        pilot_path=None,
        audited_path=None,
    )
    assert len(result.variant_cluster_ids) == 29_868
    assert len(result.clusters) == 25_303
    for traditional, simplified in ((ord("爲"), ord("為")), (ord("峯"), ord("峰")), (ord("裏"), ord("裡"))):
        assert traditional in population and simplified in population
        assert result.variant_cluster_ids[traditional] == result.variant_cluster_ids[simplified]

    out_of_family = {
        cluster_id
        for cluster_id, split in result.assignments.items()
        if split in {"val_ood", "test_ood"}
    }
    out_tags = set().union(*(result.clusters[cid].family_tags for cid in out_of_family))
    assert all(
        not cluster.family_tags.intersection(out_tags)
        for cluster_id, cluster in result.clusters.items()
        if result.assignments[cluster_id] == "train"
    )


def test_cli_parses_repeated_visual_duplicate_pairs(tmp_path, monkeypatch, capsys) -> None:
    unihan_path = tmp_path / "unihan.p"
    unihan_path.write_bytes(pickle.dumps({}))
    metadata_path = tmp_path / "sdf.meta.json"
    metadata_path.write_text(json.dumps({"codepoints": [0x4E00]}), encoding="utf-8")
    received = {}

    def fake_build_dataset(unihan, population, **kwargs):
        received.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(build_phonology_dataset, "build_dataset", fake_build_dataset)
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_phonology_dataset",
            "--unihan", str(unihan_path),
            "--sdf-meta", str(metadata_path),
            "--visual-duplicate", "U+4E00,U+4E01",
            "--visual-duplicate", "U+4E02,U+4E03",
        ],
    )
    build_phonology_dataset.main()
    assert received["visual_duplicates"] == [(0x4E00, 0x4E01), (0x4E02, 0x4E03)]
    assert json.loads(capsys.readouterr().out) == {"ok": True}


@pytest.mark.parametrize(
    "value",
    ["4E00,U+4E01", "U+4E00, U+4E01", "U+110000,U+4E01", "U+D800,U+4E01"],
)
def test_visual_duplicate_cli_rejects_malformed_unicode(value, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["build_phonology_dataset", "--visual-duplicate", value]
    )
    with pytest.raises(SystemExit) as error:
        build_phonology_dataset.main()
    assert error.value.code == 2
