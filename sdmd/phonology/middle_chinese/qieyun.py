"""Guangyun positions, Baxter transcription and the Unicode 13 concordance."""

import csv
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path


# The same initials determine the transcription and articulatory features.
# Columns are plain, aspirated and voiced obstruents, then the sonorant.
_INITIALS = {}
for _place, _series, _stops, _fricatives in (
    ("labial", "幫滂並明", ("p", "ph", "b", "m"), ()),
    ("dental", "端透定泥", ("t", "th", "d", "n"), ()),
    ("retroflex", "知徹澄孃", ("tr", "trh", "dr", "nr"), ()),
    ("alveolar", "精清從", ("ts", "tsh", "dz"), (("心", "s"), ("邪", "z"))),
    ("retroflex", "莊初崇", ("tsr", "tsrh", "dzr"), (("生", "sr"), ("俟", "zr"))),
    ("palatal", "章昌常日", ("tsy", "tsyh", "dzy", "ny"), (("書", "sy"), ("船", "zy"))),
    ("velar", "見溪羣疑", ("k", "kh", "g", "ng"), (("曉", "x"), ("匣", "h"))),
):
    for _index, (_initial, _text) in enumerate(zip(_series, _stops, strict=True)):
        _kind = "affricate" if _series[0] in "精莊章" else "stop"
        _voice = ("plain", "aspirated", "voiced", "sonorant")[_index]
        _INITIALS[_initial] = (_text, _place, "nasal" if _index == 3 else _kind, _voice)
    for _initial, _text in _fricatives:
        _voice = "plain" if _initial in "心生書曉" else "voiced"
        _INITIALS[_initial] = (_text, _place, "fricative", _voice)
_INITIALS.update({
    "來": ("l", "dental", "lateral", "sonorant"),
    "影": ("'", "glottal", "stop", "plain"),
    "云": ("h", "laryngeal", "approximant", "sonorant"),
    "以": ("y", "palatal", "approximant", "sonorant"),
})

# Each row groups the neutral rimes by 攝. 入聲 is derived from the nasal coda.
_RIMES = {
    rime: (group, final)
    for group, names, finals in (
        ("通", "東冬鍾", "uwng owng jowng"),
        ("江", "江", "aewng"),
        ("止", "支脂之微", "je ij i j+j"),
        ("遇", "魚虞模", "jo ju u"),
        ("蟹", "齊祭泰佳皆夬灰咍廢", "ej jej aj ea eaj aej oj oj joj"),
        ("臻", "真臻文殷魂痕", "in in jun j+n on on"),
        ("山", "元寒刪山先仙", "jon an aen ean en jen"),
        ("效", "蕭宵肴豪", "ew jew aew aw"),
        ("果", "歌", "a"),
        ("假", "麻", "ae"),
        ("宕", "陽唐", "jang ang"),
        ("梗", "庚耕清青", "aeng eang jeng eng"),
        ("曾", "蒸登", "ing ong"),
        ("流", "尤侯幽", "juw uw jiw"),
        ("深", "侵", "im"),
        ("咸", "覃談鹽添咸銜嚴凡", "om am jem em eam aem jaem jom"),
    )
    for rime, final in zip(names, finals.split(), strict=True)
}
_POSITION = re.compile(r"(.)([開合]?)([一二三四])([ABC]?)(.)([平上去入])")
_FIELDS = (
    "codepoint", "sbgy_position", "xiaoyun_id", "source_row_id", "initial",
    "rounding", "division", "class", "rime", "tone", "position_label", "baxter", "status",
)
# Independent anchors across the two printed editions. In particular, an
# off-by-one alignment can otherwise survive long stretches of homophones.
_ANCHORS = {
    "022.01": ("東", "tuwng"),
    "042.25": ("糜", "mje"),
    "048.36": ("彌", "mjie"),
    "161.39": ("過", "kwa"),
    "187.23": ("行", "haeng"),
    "218.22": ("深", "syim"),
    "420.06": ("過", "kwaH"),
    "429.36": ("行", "haengH"),
    "441.31": ("深", "syimH"),
}


@dataclass(frozen=True)
class MiddleChineseSyllable:
    initial: str
    rounding: str
    division: str
    class_: str
    rime: str
    tone: str
    xiaoyun_id: str
    source_row_id: str

    @property
    def position_label(self) -> str:
        return self.initial + self.rounding + self.division + self.class_ + self.rime + self.tone

    @property
    def place(self) -> str:
        return _INITIALS[self.initial][1]

    @property
    def manner(self) -> str:
        return _INITIALS[self.initial][2]

    @property
    def voicing(self) -> str:
        return _INITIALS[self.initial][3]

    @property
    def rhyme_group(self) -> str:
        return _RIMES[self.rime][0]

    @property
    def baxter(self) -> str:
        """Baxter–Sagart (2014) ASCII notation, preserving the A/B contrast."""
        onset = _INITIALS[self.initial][0]
        final = _RIMES[self.rime][1]
        if self.rime in "東歌麻庚" and self.division in "三四":
            final = "j" + final
        if self.initial in "章昌常書船日以":
            final = final.removeprefix("j")
        if self.class_ == "A" and self.rime not in "麻幽陽":
            final = "ji" + final[1:] if final.startswith("j") else "j" + final
        if (self.rounding == "合" or self.rime in "灰魂") and self.rime not in "虞文凡":
            final = "jw" + final[1:] if final.startswith("j") else "w" + final
        if self.tone == "入":
            for nasal, stop in (("ng", "k"), ("m", "p"), ("n", "t")):
                if final.endswith(nasal):
                    return onset + final.removesuffix(nasal) + stop
            raise ValueError(f"Invalid checked rime in {self.position_label}")
        return onset + final + {"上": "X", "去": "H"}.get(self.tone, "")


def parse_position(label: str, xiaoyun_id: str = "", source_row_id: str = "") -> MiddleChineseSyllable:
    match = _POSITION.fullmatch(label)
    if not match or match[1] not in _INITIALS or match[5] not in _RIMES:
        raise ValueError(f"Unrecognised phonological position {label!r}")
    return MiddleChineseSyllable(*match.groups(), xiaoyun_id, source_row_id)


def _source_rows(guangyun: Path, crosswalk: Path):
    """Join by original group and ordinal, retaining split group suffixes."""
    with guangyun.open(encoding="utf-8-sig", newline="") as stream:
        entries = {}
        for row in csv.DictReader(stream):
            key = (row["小韻號"].rstrip("abc"), row["小韻字號"])
            if key in entries:
                raise ValueError(f"Duplicate Guangyun row {key}")
            entries[key] = row

    with crosswalk.open(encoding="utf-8-sig", newline="") as stream:
        for ref in csv.DictReader(stream):
            key = (ref["原書小韻號"], ref["小韻字號"])
            row = entries.pop(key, None)
            if row is None:
                raise ValueError(f"Unmatched Guangyun crosswalk row {key}")
            # The pinned edition restores two entries absent from the Song text.
            if key in {("961", "1a1"), ("3113", "1a1")}:
                continue
            reading = parse_position(row["音韻地位"], row["小韻號"], ref["sbgy_id"])
            yield row["字頭"], reading
    if entries:
        raise ValueError(f"Unmapped Guangyun rows ({len(entries)})")


def build_concordance(guangyun: Path, crosswalk: Path, unihan: Mapping, output: Path) -> None:
    """Map the ordered Song edition to the distinct Unihan page positions.

    The source's folio codes and Unihan page numbers are different identifiers.
    Preserve both. Shared positions map to multiple codepoints. A mismatch is
    withheld unless one of the five variant links explains the spelling.
    """
    from sdmd.phonology.splits import variant_clusters

    clusters = variant_clusters(unihan, set(unihan))
    by_position = defaultdict(list)
    for cp, entry in unihan.items():
        for position in entry.get("kSBGY", ()):
            by_position[position].append(cp)

    records = []
    matches = 0
    for position, (headword, reading) in zip(
        sorted(by_position), _source_rows(guangyun, crosswalk), strict=True
    ):
        # A corrected headword has the form old〈new〉. Deletions and IDS
        # spellings cannot substantiate an unambiguous codepoint match.
        correction = re.fullmatch(r".〈(.)〉", headword)
        char = correction[1] if correction else headword
        source_cp = ord(char) if len(char) == 1 else None
        if position in _ANCHORS:
            expected, transcription = _ANCHORS[position]
            if (ord(expected) not in by_position[position] or char != expected
                    or reading.baxter != transcription):
                raise ValueError(f"Failed Guangyun check for {expected} at {position}")
        for cp in sorted(by_position[position]):
            agrees = clusters.get(source_cp) == clusters[cp]
            matches += agrees
            records.append((cp, position, reading, agrees))
    if not records or (len(records) >= 100 and matches < 0.95 * len(records)):
        raise ValueError("Guangyun and Unihan orders disagree. Check the source versions.")
    conflicting = {cp for cp, _, _, agrees in records if not agrees}
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_FIELDS)
        for cp, position, reading, _ in records:
            status = "ambiguous" if len(unihan[cp]["kSBGY"]) > 1 else "matched"
            writer.writerow((
                cp, position, reading.xiaoyun_id, reading.source_row_id,
                reading.initial, reading.rounding, reading.division, reading.class_,
                reading.rime, reading.tone, reading.position_label, reading.baxter,
                "conflicting" if cp in conflicting else status,
            ))


def load_readings(
    path: Path, unihan: Mapping, population: Iterable[int],
) -> tuple[dict[int, list[MiddleChineseSyllable]], dict[int, str]]:
    """Return usable reading sets and one audit status per requested codepoint."""
    path = Path(path)
    statuses = dict.fromkeys(population, "missing")
    readings = {cp: [] for cp in statuses}
    if not path.is_file():
        return readings, statuses
    positions = defaultdict(set)
    conflicts = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(_FIELDS).issubset(rows.fieldnames or ()):
            raise ValueError("Incomplete Guangyun concordance schema")
        for row in rows:
            cp = int(row["codepoint"])
            if cp not in statuses:
                continue
            label = row["position_label"]
            syllable = parse_position(label, row["xiaoyun_id"], row["source_row_id"])
            if syllable.baxter != row["baxter"] or label != "".join(row[k] for k in _FIELDS[4:10]):
                raise ValueError(f"Inconsistent Guangyun transcription for {chr(cp)}")
            if (row["status"] not in {"matched", "ambiguous"}
                    or row["sbgy_position"] in positions[cp]):
                conflicts.add(cp)
            positions[cp].add(row["sbgy_position"])
            readings[cp].append(syllable)

    for cp, found in positions.items():
        expected = set(unihan.get(cp, {}).get("kSBGY", ()))
        if cp in conflicts or found - expected:
            readings[cp].clear()
            statuses[cp] = "conflicting"
        elif expected - found:
            readings[cp].clear()
        else:
            statuses[cp] = "ambiguous" if len(found) > 1 else "matched"
    return readings, statuses
