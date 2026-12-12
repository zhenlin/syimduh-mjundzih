"""Offline checks for Mandarin, Cantonese and canonical inventories."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import pytest

from sdmd.phonology.cantonese.jyutping import (
    CantoneseCoda, CantoneseInitial, CantoneseNucleus, parse_jyutping_syllable,
)
from sdmd.phonology.inventory import (
    STANDARD_PINYIN_SEGMENTS, build_inventories, cantonese_readings, gap_rows, is_standard_pinyin, load_inventory,
    mandarin_feature_indices, mandarin_readings, write_inventories,
)
from sdmd.phonology.middle_chinese.qieyun import parse_position
from sdmd.phonology.mandarin.pinyin import parse_gap_pinyin, parse_pinyin_syllable, render_pinyin
from sdmd.phonology.mandarin.syllable import (
    MandarinCoda, MandarinInitial, MandarinNucleus, PLACE_MAP, MANNER_MAP,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def unihan():
    path = ROOT / "data/unihan.p"
    if not path.exists():
        pytest.skip("local Unihan pickle is not installed")
    with path.open("rb") as handle:
        return pickle.load(handle)


def test_all_unihan_mandarin_readings_and_nasal_forms(unihan):
    readings = {reading for entry in unihan.values() for reading in mandarin_readings(entry)}
    assert len(readings) == 1540
    for reading in readings:
        assert render_pinyin(parse_pinyin_syllable(reading)) == reading
    for reading, coda, tone in (
        ("m̄", MandarinCoda.M, 1), ("ḿ", MandarinCoda.M, 2),
        ("m̀", MandarinCoda.M, 4), ("hm", MandarinCoda.M, 0),
        ("ń", MandarinCoda.N, 2), ("ň", MandarinCoda.N, 3),
        ("ǹ", MandarinCoda.N, 4), ("ńg", MandarinCoda.NG, 2),
        ("ňg", MandarinCoda.NG, 3), ("ǹg", MandarinCoda.NG, 4),
        ("ng", MandarinCoda.NG, 0),
    ):
        syllable = parse_pinyin_syllable(reading)
        assert syllable.initial is (MandarinInitial.H if reading == "hm" else MandarinInitial._)
        assert syllable.nucleus is MandarinNucleus._
        assert syllable.coda is coda
        assert syllable.tone.value == tone


def test_pinyin_gap_parser_and_articulatory_maps():
    duang = parse_gap_pinyin("duāng")
    assert (duang.initial.value, duang.medial.value, duang.nucleus.value, duang.coda.value, duang.tone.value) == ("d", "u", "a", "ng", 1)
    assert parse_gap_pinyin("fō").tone.value == 1
    assert PLACE_MAP[MandarinInitial.J] == "alveolo_palatal"
    assert MANNER_MAP[MandarinInitial.Q] == "aspirated_affricate"
    for reading in ("ruá", "kēi", "biáng", "duāng", "fō"):
        assert render_pinyin(parse_pinyin_syllable(reading)) == reading
    assert "ju" in STANDARD_PINYIN_SEGMENTS
    assert not is_standard_pinyin(duang)
    for spelling in ("liú", "guǐ", "jué", "wòng"):
        assert render_pinyin(parse_pinyin_syllable(spelling)) == spelling


def test_all_unihan_cantonese_readings_and_strict_rimes(unihan, caplog):
    raw_readings = {reading for entry in unihan.values() for reading in entry.get("kCantonese", ())}
    readings = {reading for entry in unihan.values() for reading in cantonese_readings(entry)}
    assert len(raw_readings) == 2325
    assert len(readings) == 2324
    assert caplog.text.count("normalised non-standard Jyutping") == 1
    assert "jung2" in readings and "yung2" not in readings
    for reading in readings:
        parse_jyutping_syllable(reading)
    syllable = parse_jyutping_syllable("eoi3")
    assert (syllable.nucleus, syllable.coda) == (CantoneseNucleus.EO, CantoneseCoda.I)
    assert parse_jyutping_syllable("m2").initial is CantoneseInitial._
    assert parse_jyutping_syllable("hm1").initial is CantoneseInitial.H
    with pytest.raises(ValueError):
        parse_jyutping_syllable("yung2", correct=False)
    with caplog.at_level(logging.WARNING):
        parse_jyutping_syllable("yung2")
    assert "yung2" in caplog.text
    with pytest.raises(ValueError):
        parse_jyutping_syllable("aa7")


def test_inventory_build_gaps_and_parquet_roundtrip(tmp_path):
    unihan = {
        1: {"kMandarin": ("fó",), "kHanyuPinyin": ("10000.010:fó",), "kCantonese": ("fok3",)},
        2: {"kMandarin": ("dāng",), "kCantonese": ("dung1",)},
        3: {"kMandarin": ("ruá",), "kCantonese": ("m2",)},
        4: {"kMandarin": ("kēi",), "kCantonese": ("ng1",)},
        5: {"kMandarin": ("biáng",), "kCantonese": ("jung2",)},
    }
    mc = {1: [parse_position("端一東平")]}
    inventories = build_inventories(unihan, mc)
    assert inventories["mandarin"].feature_table.shape[1] == 8
    assert inventories["cantonese"].feature_table.shape[1] == 7
    assert inventories["middle_chinese"].feature_table.shape[1] == 10
    gaps = gap_rows(inventories["mandarin"])
    gap_map = {row["syllable"]: row for row in gaps}
    assert "ruá" not in gap_map and "kēi" not in gap_map and "biáng" not in gap_map
    write_inventories(inventories, tmp_path)
    for variety, spec in inventories.items():
        loaded = load_inventory(tmp_path / f"inventory_{variety}.parquet")
        assert loaded.syllables == spec.syllables
        assert loaded.feature_names == spec.feature_names
        assert loaded.feature_cardinalities == spec.feature_cardinalities
        assert (loaded.feature_table == spec.feature_table).all()
    assert (tmp_path / "gaps_mandarin.csv").exists()
    assert (tmp_path / "heldout_syllables_mandarin.txt").exists()


def test_full_inventory_has_requested_gaps_and_reversible_features(unihan, tmp_path):
    inventories = build_inventories(unihan, {})
    mandarin = inventories["mandarin"]
    assert mandarin.feature_table.shape == (1540, 8)
    assert inventories["cantonese"].feature_table.shape == (2324, 7)
    assert "middle_chinese" not in inventories
    assert parse_gap_pinyin("duang1") == parse_gap_pinyin("duāng")
    gaps = {row["syllable"]: row for row in gap_rows(mandarin)}
    assert gaps["duāng"]["gap_type"] == "segmental"
    assert gaps["duāng"]["standard_table"] is False
    assert gaps["fō"]["gap_type"] == "tonal"
    assert "ruá" not in gaps and "kēi" not in gaps and "biáng" not in gaps
    assert set(gaps).isdisjoint(mandarin.syllables)
    for spelling in gaps:
        assert render_pinyin(parse_gap_pinyin(spelling)) == spelling
        assert all(0 <= i < card for i, card in zip(
            mandarin_feature_indices(mandarin, spelling), mandarin.feature_cardinalities, strict=True
        ))
    for name, features in zip(mandarin.syllables, mandarin.feature_table.tolist(), strict=True):
        assert list(mandarin_feature_indices(mandarin, name)) == features
    write_inventories(inventories, tmp_path)
    heldout = (tmp_path / "heldout_syllables_mandarin.txt").read_text().splitlines()
    assert len(set(heldout)) == len(heldout) == 77
    assert set(heldout) <= set(mandarin.syllables)


def test_reading_helpers_preserve_primary_and_deduplicate():
    entry = {"kMandarin": ("dì", "dì"), "kHanyuPinyin": ("001.010:dì,di", "002.010:di")}
    assert mandarin_readings(entry) == ("dì", "di")
    assert cantonese_readings({"kCantonese": ("yung2", "jung2")}) == ("jung2",)
