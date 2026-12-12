import csv
from pathlib import Path

import pytest

from sdmd.phonology.splits import build_split_assignments, variant_clusters


def test_variant_clusters_use_all_five_fields_and_transitive_edges() -> None:
    population = {0x4E00, 0x4E01, 0x4E02, 0x4E03}
    unihan = {
        0x4E00: {"kSemanticVariant": ("U+4E01<G",)},
        0x4E01: {"kSpecializedSemanticVariant": ("U+4E02<G",)},
        0x4E02: {"kZVariant": ("U+4E03",)},
        0x4E03: {"kTraditionalVariant": ("U+FFFF<G",)},
    }
    clusters = variant_clusters(unihan, population)
    assert set(clusters.values()) == {0x4E00}
    assert clusters[0x4E03] == 0x4E00


def test_pilot_strict_quarantine_and_ids_overlap(tmp_path) -> None:
    # Forty keyed families make both 5% out-of-family selections deterministic
    # and non-empty. The first half overlaps on a secondary tag; the second half
    # remains eligible to train.
    population: set[int] = set()
    unihan: dict[int, dict[str, tuple[str, ...]]] = {}
    for index in range(40):
        first = 0x4E00 + index * 4
        second = first + 1
        alternate = first + 2
        population.update((first, second, alternate))
        unihan[first] = {
            "kPhonetic": (f"{1000 + index}",),
            "kGSR": (("7777A",) if index < 20 else (f"{8000 + index}A",)),
            "kSimplifiedVariant": (f"U+{second:04X}<G",),
        }
        unihan[second] = {"kGSR": (("7777B",) if index < 20 else (f"{8000 + index}B",))}
        unihan[alternate] = {
            "kPhonetic": (f"{1000 + index}",),
            "kGSR": (("7777C",) if index < 20 else (f"{8000 + index}C",)),
        }

    pilot_cp = 0x4E00
    pilot_path = tmp_path / "pilot_heldout.txt"
    pilot_path.write_text(f"U+{pilot_cp:04X}\n", encoding="utf-8")
    strict_cp = 0x4E00 + 39 * 4
    phonetic_cp = 0x4E00 + 25 * 4
    audited_path = tmp_path / "families.csv"
    with audited_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("family_id", "phonetic_char", "member_codepoints", "source", "notes"))
        writer.writerow(("audited-1", chr(phonetic_cp), f"U+{strict_cp:04X}", "hand", "fixture"))

    plain = build_split_assignments(
        unihan, population, pilot_path=pilot_path, audited_path=audited_path, seed=20261212,
    )
    assert plain.assignments[plain.variant_cluster_ids[pilot_cp]] == "pilot_heldout"
    strict_id = plain.variant_cluster_ids[strict_cp]
    assert plain.assignments[strict_id] == "test_strict"
    assert plain.assignments[plain.variant_cluster_ids[phonetic_cp]] == "quarantine"
    ood_ids = {
        cluster_id for cluster_id, split in plain.assignments.items()
        if split in {"val_ood", "test_ood"}
    }
    assert ood_ids
    ood_tags = set().union(*(plain.clusters[cid].family_tags for cid in ood_ids))
    assert any(split == "quarantine" for split in plain.assignments.values())
    assert all(
        not plain.clusters[cid].family_tags.intersection(ood_tags)
        for cid, split in plain.assignments.items()
        if split == "train"
    )
    for cid, cluster in plain.clusters.items():
        for oid in ood_ids:
            if cluster.family_key == plain.clusters[oid].family_key:
                assert plain.assignments[cid] == plain.assignments[oid]
        if cid not in ood_ids and plain.assignments[cid] not in {"test_strict", "pilot_heldout"}:
            if cluster.family_tags & ood_tags:
                assert plain.assignments[cid] == "quarantine"
    assert sum(plain.quarantine_summary["clusters_by_cause"].values()) == sum(
        split == "quarantine" for split in plain.assignments.values()
    )

    # All-depth components alone neither quarantine nor make a residual, because
    # residual overlap is defined over held-out Make Me a Hanzi phonetics.
    ood = min(ood_ids)
    train = next(cid for cid, split in plain.assignments.items() if split == "train")
    ids = {cp: set() for cp in population}
    ids[plain.clusters[ood].codepoints[0]] = {0x4E00}
    ids[plain.clusters[train].codepoints[0]] = {0x4E00}
    with_ids = build_split_assignments(
        unihan, population, ids_components=ids, pilot_path=pilot_path,
        audited_path=audited_path, seed=20261212,
    )
    assert with_ids.assignments == plain.assignments
    assert with_ids.residual_ids_overlap == ()


def test_missing_optional_files_are_supported(tmp_path) -> None:
    population = {0x4E00, 0x4E01, 0x4E02}
    unihan = {cp: {} for cp in population}
    result = build_split_assignments(
        unihan,
        population,
        pilot_path=tmp_path / "absent-pilot.txt",
        audited_path=tmp_path / "absent-audited.csv",
    )
    assert set(result.assignments.values()) <= {"train", "val_untagged", "test_untagged"}


def _paired_population() -> tuple[set[int], dict[int, str]]:
    """Forty pairs of codepoints, each pair sharing one Make Me a Hanzi phonetic.

    The phonetics are not population members, so each pair forms one tag-keyed
    family and the out-of-family selection is deterministic for the default seed.
    """
    population = set(range(0x4E00, 0x4E50))
    phonetics = {cp: chr(0x6000 + (cp - 0x4E00) // 2) for cp in population}
    return population, phonetics


def _write_audited(path, phonetic_char: str, member: int) -> Path:
    """Write one hand-made audited family whose phonetic and strict member are given."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("family_id", "phonetic_char", "member_codepoints", "source", "notes"))
        writer.writerow(("audited-1", phonetic_char, f"U+{member:04X}", "hand", "fixture"))
    return path


def test_ids_quarantine_excludes_held_out_phonetic_even_without_a_tag():
    population, phonetics = _paired_population()
    other = 0x7000
    population.add(other)
    options = dict(mm_phonetic=phonetics, pilot_path=None, audited_path=None)
    initial = build_split_assignments({}, population, **options)
    held = next(cp for cp, split in initial.assignments.items() if split == "test_ood")
    component = ord(phonetics[held])
    result = build_split_assignments(
        {}, population, ids_direct_components={other: {component}}, **options,
    )
    assert not result.clusters[other].family_tags
    assert result.assignments[other] == "quarantine"
    assert result.quarantine_summary["clusters_by_cause"] == {"ids_component": 1}
    assert result.quarantine_summary["clusters_by_ids_component"] == {f"U+{component:04X}": 1}


def test_deep_only_phonetic_is_residual_not_quarantined():
    population, phonetics = _paired_population()
    other = 0x7000
    population.add(other)
    options = dict(mm_phonetic=phonetics, pilot_path=None, audited_path=None)
    held = next(
        cp for cp, split in build_split_assignments({}, population, **options).assignments.items()
        if split == "test_ood"
    )
    component = ord(phonetics[held])
    # The phonetic occurs only at a deeper decomposition depth of `other`.
    result = build_split_assignments(
        {},
        population,
        ids_components={other: {component}},
        ids_direct_components={other: set()},
        **options,
    )
    assert result.clusters[other].quarantine_components == frozenset()
    assert result.assignments[other] == "train"
    assert result.quarantine_summary["clusters_by_cause"] == {}
    assert held in result.residual_ids_overlap
    assert result.quarantine_summary["residual_by_phonetic"] == {f"U+{component:04X}": 1}


@pytest.mark.parametrize(
    ("semantic", "phonetic_char", "exempt_direct", "control_direct"),
    [
        # A plain semantic equal to the held-out phonetic is exempt for its member.
        ("可", "可", {"可"}, {"可"}),
        # A positional allograph semantic exempts both 氵 and its base 水.
        ("氵", "水", {"氵", "水"}, {"水"}),
    ],
)
def test_semantic_role_exempts_own_component(
    tmp_path, semantic, phonetic_char, exempt_direct, control_direct
):
    strict, exempt, control = 0x4E00, 0x4E01, 0x4E02
    population = {strict, exempt, control}
    audited = _write_audited(tmp_path / "families.csv", phonetic_char, strict)
    ids_direct = {
        exempt: {ord(c) for c in exempt_direct},
        control: {ord(c) for c in control_direct},
    }
    result = build_split_assignments(
        {},
        population,
        ids_direct_components=ids_direct,
        mm_semantic={exempt: semantic},
        pilot_path=None,
        audited_path=audited,
    )
    assert result.assignments[result.variant_cluster_ids[strict]] == "test_strict"
    # The exempt member keeps its training status and is not quarantined by the IDS rule.
    assert result.clusters[exempt].quarantine_components == frozenset()
    assert result.assignments[exempt] != "quarantine"
    assert result.assignments[control] == "quarantine"
    assert result.quarantine_summary["clusters_by_cause"] == {"ids_component": 1}
    assert result.quarantine_summary["clusters_by_ids_component"] == {
        f"U+{ord(phonetic_char):04X}": 1
    }


def test_held_out_phonetic_character_cluster_is_quarantined_as_phonetic_character(tmp_path):
    strict, phonetic_cluster = 0x4E00, 0x4E01
    population = {strict, phonetic_cluster}
    audited = _write_audited(tmp_path / "families.csv", chr(phonetic_cluster), strict)
    result = build_split_assignments(
        {}, population, pilot_path=None, audited_path=audited,
    )
    assert not result.clusters[phonetic_cluster].family_tags
    assert result.assignments[phonetic_cluster] == "quarantine"
    assert result.quarantine_summary["clusters_by_cause"] == {"phonetic_character": 1}


def test_mm_held_out_phonetic_character_cluster_is_quarantined_as_phonetic_character():
    population, phonetics = _paired_population()
    options = dict(mm_phonetic=phonetics, pilot_path=None, audited_path=None)
    held = next(
        cp for cp, split in build_split_assignments({}, population, **options).assignments.items()
        if split == "test_ood"
    )
    # Add the held-out phonetic character as an untagged population member. Untagged
    # clusters do not alter the out-of-family selection.
    phonetic_cp = ord(phonetics[held])
    population.add(phonetic_cp)
    result = build_split_assignments({}, population, **options)
    assert result.assignments[phonetic_cp] == "quarantine"
    assert result.clusters[phonetic_cp].family_tags == frozenset()
    assert result.quarantine_summary["clusters_by_cause"] == {"phonetic_character": 1}
