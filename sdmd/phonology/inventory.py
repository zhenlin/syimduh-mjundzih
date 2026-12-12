"""Deterministic phonological inventories and derived syllable queries."""

from __future__ import annotations

import csv
import itertools
import json
import random
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from sdmd.types import SyllableInventorySpec
from .cantonese.jyutping import normalise_jyutping, parse_jyutping_syllable
from .mandarin.pinyin import parse_gap_pinyin, parse_pinyin_syllable, render_pinyin
from .mandarin.syllable import MandarinTone
from .middle_chinese.qieyun import parse_position


FEATURES = {
    "mandarin": ("initial_idx", "place_idx", "manner_idx", "medial_idx", "nucleus_idx", "coda_idx", "rime_idx", "tone_idx"),
    "cantonese": ("initial_idx", "place_idx", "manner_idx", "nucleus_idx", "coda_idx", "rime_idx", "tone_idx"),
    "middle_chinese": ("initial_idx", "place_idx", "manner_idx", "voicing_idx", "rounding_idx", "division_idx", "class_idx", "rime_idx", "rhyme_group_idx", "tone_idx"),
}


def mandarin_readings(entry: Mapping) -> tuple[str, ...]:
    """Return distinct readings with the primary kMandarin value first."""
    primary = tuple(str(value).strip() for value in entry.get("kMandarin", ()) if str(value).strip())
    readings = list(dict.fromkeys(primary))
    for raw in entry.get("kHanyuPinyin", ()):
        value = str(raw).split(":", 1)[-1]
        readings.extend(part.strip() for part in value.split(",") if part.strip())
    return tuple(dict.fromkeys(readings))


def cantonese_readings(entry: Mapping, *, log_corrections: bool = True) -> tuple[str, ...]:
    """Return canonical Jyutping spellings, applying the one audited correction."""
    return tuple(dict.fromkeys(
        normalise_jyutping(str(raw), log_corrections=log_corrections)
        for raw in entry.get("kCantonese", ())
    ))


def _value(syllable, name: str) -> str:
    value = getattr(syllable, name)
    return str(value.value) if hasattr(value, "value") else str(value)


def _canonical_row(variety: str, syllable):
    if variety == "mandarin":
        rime = tuple(syllable.rime)
        return (render_pinyin(syllable), (
            _value(syllable, "initial"), syllable.place, syllable.manner,
            _value(syllable, "medial"), _value(syllable, "nucleus"),
            _value(syllable, "coda"), "|".join(rime), str(syllable.tone.value),
        ))
    if variety == "cantonese":
        return (str(syllable), (
            _value(syllable, "initial"), _cantonese_place(syllable.initial.value),
            _cantonese_manner(syllable.initial.value), _value(syllable, "nucleus"),
            _value(syllable, "coda"), "|".join(syllable.rime), str(syllable.tone.value),
        ))
    label = str(syllable.position_label)
    return (label, (
        _value(syllable, "initial"), str(syllable.place), str(syllable.manner),
        str(syllable.voicing), str(syllable.rounding), str(syllable.division),
        str(syllable.class_), str(syllable.rime), str(syllable.rhyme_group), str(syllable.tone),
    ))


def _cantonese_place(initial: str) -> str:
    if initial in {"b", "p", "m", "f"}:
        return "labial"
    if initial in {"d", "t", "n", "l", "z", "c", "s"}:
        return "alveolar"
    if initial == "j":
        return "palatal"
    if initial in {"gw", "kw", "ng", "g", "k", "h"}:
        return "velar"
    if initial == "w":
        return "labial"
    return "zero"


def _cantonese_manner(initial: str) -> str:
    return {
        "b": "unaspirated_stop", "d": "unaspirated_stop", "g": "unaspirated_stop",
        "p": "aspirated_stop", "t": "aspirated_stop", "k": "aspirated_stop",
        "z": "unaspirated_affricate", "j": "approximant",
        "c": "aspirated_affricate", "m": "nasal", "n": "nasal", "ng": "nasal",
        "gw": "unaspirated_stop", "kw": "aspirated_stop",
        "f": "fricative", "h": "fricative", "s": "fricative",
        "l": "approximant", "w": "approximant", "": "zero",
    }[initial]


def _spec(variety: str, rowmap: dict[str, tuple[str, ...]]) -> SyllableInventorySpec:
    syllables = tuple(sorted(rowmap))
    raw_rows = [rowmap[name] for name in syllables]
    names = FEATURES[variety]
    # The rime column indexes observed finals. Inventing IDs for every
    # Cartesian combination would leave untrained embeddings and distort entropy.
    categories = [sorted({row[i] for row in raw_rows}) for i in range(len(names))]
    lookup = [{value: i for i, value in enumerate(values)} for values in categories]
    matrix = [[lookup[i][row[i]] for i in range(len(categories))] for row in raw_rows]
    return SyllableInventorySpec(
        variety=variety,
        syllables=syllables,
        feature_names=names,
        feature_cardinalities=tuple(len(values) for values in categories),
        feature_table=torch.tensor(matrix, dtype=torch.int64).reshape(len(syllables), len(names)),
    )


def build_inventories(unihan: Mapping[int, Mapping], mc_readings: Mapping[int, list] | None = None) -> dict[str, SyllableInventorySpec]:
    """Build sorted feature tables for all three varieties from local Unihan data."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {name: {} for name in FEATURES}
    for variety, extract, parse in (
        ("mandarin", mandarin_readings, parse_pinyin_syllable),
        ("cantonese", cantonese_readings, parse_jyutping_syllable),
    ):
        spellings = {s for entry in unihan.values() for s in extract(entry)}
        for spelling in spellings:
            key, features = _canonical_row(variety, parse(spelling))
            if key != spelling:
                raise ValueError(f"{variety} spelling changed from {spelling!r} to {key!r}")
            rows[variety][key] = features
    for readings in (mc_readings or {}).values():
        for syllable in readings:
            key, features = _canonical_row("middle_chinese", syllable)
            rows["middle_chinese"][key] = features
    return {variety: _spec(variety, rowmap) for variety, rowmap in rows.items() if rowmap}


def _pinyin_standard_table() -> frozenset[str]:
    """Small, code-owned standard Hanyu Pinyin segment table for gap flags."""
    # Orthographic finals per onset, following standard Hanyu Pinyin spellings.
    rows = {
        "": "a ai an ang ao e ei en eng er o ou",
        "b": "ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu",
        "p": "pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu",
        "m": "ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu",
        "f": "fa fan fang fei fen feng fo fou fu",
        "d": "da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan dui dun duo",
        "t": "ta tai tan tang tao te teng ti tian tiao tie ting tong tou tu tuan tui tun tuo",
        "n": "na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nuo nü nüe",
        "l": "la lai lan lang lao le lei leng li lia lian liang liao lie lin ling liu long lou lu luan lun luo lü lüe",
        "g": "ga gai gan gang gao ge gei gen geng gong gou gu gua guai guan guang gui gun guo",
        "k": "ka kai kan kang kao ke ken keng kong kou ku kua kuai kuan kuang kui kun kuo",
        "h": "ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui hun huo",
        "j": "ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun",
        "q": "qi qia qian qiang qiao qie qin qing qiong qiu qu quan que qun",
        "x": "xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun",
        "zh": "zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo",
        "ch": "cha chai chan chang chao che chen cheng chi chong chou chu chua chuai chuan chuang chui chun chuo",
        "sh": "sha shai shan shang shao she shei shen sheng shi shou shu shua shuai shuan shuang shui shun shuo",
        "r": "ran rang rao re ren reng ri rong rou ru ruan rui run ruo",
        "z": "za zai zan zang zao ze zei zen zeng zi zong zou zu zuan zui zun zuo",
        "c": "ca cai can cang cao ce cen ceng ci cong cou cu cuan cui cun cuo",
        "s": "sa sai san sang sao se sen seng si song sou su suan sui sun suo",
        "y": "ya yan yang yao ye yi yin ying yo yong you yu yuan yue yun",
        "w": "wa wai wan wang wei wen weng wo wu",
    }
    return frozenset(spelling for spellings in rows.values() for spelling in spellings.split())


STANDARD_PINYIN_SEGMENTS = _pinyin_standard_table()


def is_standard_pinyin(syllable) -> bool:
    """Whether a segmental syllable's canonical spelling is in the standard table."""
    return render_pinyin(syllable, tone_mark=False) in STANDARD_PINYIN_SEGMENTS


@lru_cache(maxsize=4)
def _mandarin_lookup(spellings: tuple[str, ...]) -> list[dict[str, int]]:
    """Reconstruct the same sorted categories after a parquet round trip."""
    rows = [_canonical_row("mandarin", parse_pinyin_syllable(s))[1] for s in spellings]
    return [{v: i for i, v in enumerate(sorted(set(col)))} for col in zip(*rows, strict=True)]


def mandarin_feature_indices(spec: SyllableInventorySpec, pinyin: str) -> tuple[int, ...]:
    """Encode an inventory member or a query with an observed onset and rime."""
    if spec.variety != "mandarin":
        raise ValueError("Mandarin feature indices require a Mandarin inventory")
    _, features = _canonical_row("mandarin", parse_gap_pinyin(pinyin))
    lookup = _mandarin_lookup(spec.syllables)
    try:
        return tuple(index[value] for index, value in zip(lookup, features, strict=True))
    except KeyError as error:
        raise ValueError(f"Unseen Mandarin feature in {pinyin!r}") from error


def _mandarin_gaps(spellings: tuple[str, ...]):
    # Rime is itself a feature, so require an observed complete rime even
    # when the initial–rime combination has never occurred.
    readings = [parse_pinyin_syllable(s) for s in spellings]
    observed = {(s.initial, s.rime) for s in readings}
    rimes = {s.rime: s for s in readings}
    initials = {s.initial for s in readings}
    tones = {s.tone for s in readings} - {MandarinTone._0}
    for onset, rime in itertools.product(initials, rimes):
        # Syllabic nasals and the apical vowels lack an ordinary nucleus.
        if not rime[0] and not rime[1] and (onset, rime) not in observed:
            continue
        for tone in tones:
            candidate = replace(rimes[rime], initial=onset, tone=tone)
            spelling = render_pinyin(candidate)
            # Contractions such as ju and zhi can otherwise alias a different
            # feature tuple when an onset is substituted.
            try:
                if parse_gap_pinyin(spelling) != candidate:
                    continue
            except ValueError:
                continue
            kind = "tonal" if (onset, rime) in observed else "segmental"
            yield spelling, kind, is_standard_pinyin(candidate)


def _other_gaps(spec: SyllableInventorySpec):
    if spec.variety == "cantonese":
        readings = [parse_jyutping_syllable(s) for s in spec.syllables]
        observed = {(s.initial, s.rime) for s in readings}
        rimes = {s.rime: s for s in readings}
        tones = {s.tone for s in readings}
        for onset, rime in itertools.product({s.initial for s in readings}, rimes):
            if not rime[0] and onset.value not in {"", "h"}:
                continue
            for tone in tones:
                if rimes[rime].checked and tone.value not in (1, 3, 6):
                    continue
                candidate = str(replace(rimes[rime], initial=onset, tone=tone))
                kind = "tonal" if (onset, rime) in observed else "segmental"
                yield candidate, kind, None
    elif spec.variety == "middle_chinese":
        # Only vary the tone within a documented position. Introducing new
        # combinations of class, division and rounding requires a separate
        # historical phonotactics model.
        positions = [parse_position(s) for s in spec.syllables]
        tones = defaultdict(set)
        for s in positions:
            tones[s.rime].add(s.tone)
        for s in positions:
            for tone in tones[s.rime]:
                yield replace(s, tone=tone).position_label, "tonal", None


def gap_rows(spec: SyllableInventorySpec) -> list[dict[str, object]]:
    """Return unattested combinations, with the Pinyin flag where applicable."""
    attested = set(spec.syllables)
    candidates = _mandarin_gaps(spec.syllables) if spec.variety == "mandarin" else _other_gaps(spec)
    rows = {
        spelling: {"syllable": spelling, "gap_type": kind, "standard_table": standard}
        for spelling, kind, standard in candidates if spelling not in attested
    }
    return [rows[key] for key in sorted(rows)]


def _write_spec(spec: SyllableInventorySpec, path: Path) -> None:
    arrays = {"syllable": pa.array(spec.syllables, type=pa.string())}
    for column, name in enumerate(spec.feature_names):
        arrays[name] = pa.array(spec.feature_table[:, column].tolist(), type=pa.int64())
    table = pa.table(arrays)
    metadata = dict(table.schema.metadata or {})
    metadata[b"sdmd.inventory"] = json.dumps({
        "variety": spec.variety,
        "feature_names": spec.feature_names,
        "feature_cardinalities": spec.feature_cardinalities,
    }).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)


def load_inventory(path: str | Path) -> SyllableInventorySpec:
    """Load an inventory parquet written by :func:`write_inventories`."""
    table = pq.read_table(path)
    try:
        meta = json.loads(table.schema.metadata[b"sdmd.inventory"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is missing SDMD inventory metadata") from error
    names = tuple(meta["feature_names"])
    matrix = torch.tensor([table[name].to_pylist() for name in names], dtype=torch.int64).T.contiguous()
    return SyllableInventorySpec(
        variety=meta["variety"], syllables=tuple(table["syllable"].to_pylist()),
        feature_names=names, feature_cardinalities=tuple(meta["feature_cardinalities"]),
        feature_table=matrix.reshape(len(table), len(names)),
    )


def _heldout_mandarin(spec: SyllableInventorySpec) -> list[str]:
    parsed = {name: parse_pinyin_syllable(name) for name in spec.syllables}
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for name, syllable in parsed.items():
        groups[syllable.rime].append(name)
    rng = random.Random(20261212)
    # Largest-remainder apportionment keeps the total at exactly rounded 5%.
    keys = sorted(groups)
    rng.shuffle(keys)
    counts = {key: len(groups[key]) // 20 for key in keys}
    extra = round(len(parsed) / 20) - sum(counts.values())
    for key in sorted(keys, key=lambda k: -(len(groups[k]) % 20))[:extra]:
        counts[key] += 1
    return sorted(s for key in keys for s in rng.sample(groups[key], counts[key]))


def write_inventories(inventories: Mapping[str, SyllableInventorySpec], out_dir: str | Path) -> None:
    """Write parquet inventories, gap lists and held-out Mandarin queries."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in inventories.items():
        if name != spec.variety:
            raise ValueError(f"inventory key {name!r} does not match variety {spec.variety!r}")
        _write_spec(spec, out / f"inventory_{name}.parquet")
        with (out / f"gaps_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("syllable", "gap_type", "standard_table"))
            writer.writeheader()
            writer.writerows(gap_rows(spec))
    if "mandarin" in inventories:
        heldout = _heldout_mandarin(inventories["mandarin"])
        (out / "heldout_syllables_mandarin.txt").write_text(
            "".join(s + "\n" for s in heldout), encoding="utf-8",
        )
