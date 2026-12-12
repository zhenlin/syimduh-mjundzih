"""Offline checks against hand-verified Guangyun positions."""

import csv
from pathlib import Path

import pytest

from sdmd.phonology.middle_chinese.qieyun import (
    build_concordance, load_readings, parse_position,
)

FIXTURES = Path(__file__).with_name("fixtures")


def test_known_positions_and_reading_sets(tmp_path):
    with (FIXTURES / "mc_known_entries.csv").open(encoding="utf-8") as stream:
        expected = list(csv.DictReader(stream))
    unihan = {}
    for row in expected:
        entry = unihan.setdefault(ord(row["char"]), {"kSBGY": []})
        entry["kSBGY"].append(row["sbgy_position"])

    crosswalk = tmp_path / "crosswalk.csv"
    crosswalk.write_text(
        "原書小韻號,小韻字號,sbgy_id\n"
        "1,1,w107b0601\n93,1,w117b0601\n122,1,w120b0704\n739,2,w216a1002\n"
        "852,4,w226b0702\n887,1,w229a0502\n1054,1,w244b0503\n2837,1,w441b0201\n"
        "2927,2,w445a0804\n2957,1,w446a1003\n3103,1,w452a0703\n",
        encoding="utf-8",
    )
    output = tmp_path / "qieyun_mc.csv"
    build_concordance(FIXTURES / "qieyun_sample.csv", crosswalk, unihan, output)
    readings, statuses = load_readings(output, unihan, unihan)
    for cp, syllables in readings.items():
        wanted = [row for row in expected if ord(row["char"]) == cp]
        assert [(s.position_label, s.baxter) for s in syllables] == [
            (row["position_label"], row["baxter"]) for row in wanted
        ]
        assert statuses[cp] == ("ambiguous" if len(wanted) > 1 else "matched")
    assert readings[ord("東")][0].xiaoyun_id == "1"
    assert readings[ord("行")][1].source_row_id == "w229a0502"
    assert len(readings[ord("行")]) == 4
    assert readings[ord("糜")][0].class_ == "B"
    assert readings[ord("彌")][0].class_ == "A"

    # A missing position must not turn a polyphonic character into a singleton.
    remaining = output.read_text(encoding="utf-8").splitlines()[:-1]
    output.write_text("\n".join(remaining), encoding="utf-8")
    readings, statuses = load_readings(output, unihan, [ord("深")])
    assert readings[ord("深")] == [] and statuses[ord("深")] == "missing"

    displaced = crosswalk.read_text(encoding="utf-8").splitlines()
    displaced[1], displaced[2] = displaced[2], displaced[1]
    crosswalk.write_text("\n".join(displaced), encoding="utf-8")
    with pytest.raises(ValueError, match="東"):
        build_concordance(FIXTURES / "qieyun_sample.csv", crosswalk, unihan, output)


def test_crosswalk_uses_keys_and_withholds_all_conflicting_positions(tmp_path):
    guangyun = tmp_path / "groups.csv"
    guangyun.write_text(
        "小韻號,小韻字號,音韻地位,字頭\n"
        "2b,2,見合一登入,國\n961,1a1,端一東平,東\n"
        "2a,1,端一東平,东〈東〉\n3,1,明三A支平,彌\n",
        encoding="utf-8",
    )
    crosswalk = tmp_path / "crosswalk.csv"
    crosswalk.write_text(
        "原書小韻號,小韻字號,sbgy_id\n2,1,x\n961,1a1,extra\n2,2,y\n3,1,z\n",
        encoding="utf-8",
    )
    unihan = {
        ord("東"): {"kSBGY": ("001.01", "001.03")},
        ord("國"): {"kSimplifiedVariant": ("U+56FD",)},
        ord("国"): {"kSBGY": ("001.02",)},
    }
    output = tmp_path / "qieyun_mc.csv"
    build_concordance(guangyun, crosswalk, unihan, output)
    readings, statuses = load_readings(output, unihan, unihan)
    assert statuses == {ord("東"): "conflicting", ord("国"): "matched", ord("國"): "missing"}
    assert readings[ord("東")] == []
    assert readings[ord("国")][0].xiaoyun_id == "2b"
    assert readings[ord("国")][0].baxter == "kwok"


def test_missing_table(tmp_path):
    cp = ord("東")
    assert load_readings(tmp_path / "missing.csv", {cp: {"kSBGY": ("022.01",)}}, [cp]) == (
        {cp: []}, {cp: "missing"},
    )


@pytest.mark.parametrize(("position", "baxter", "group"), [
    ("見合一登入", "kwok", "曾"), ("書開三侵入", "syip", "深"),
    ("心合三仙入", "sjwet", "山"), ("知三東平", "trjuwng", "通"),
    ("明三C文平", "mjun", "臻"), ("來三鍾平", "ljowng", "通"),
])
def test_transcription(position, baxter, group):
    syllable = parse_position(position)
    assert syllable.position_label == position
    assert syllable.baxter == baxter
    assert syllable.rhyme_group == group


def test_reject_unknown_positions():
    with pytest.raises(ValueError):
        parse_position("明三D支平")
    with pytest.raises(ValueError):
        parse_position("見合一歌入").baxter
