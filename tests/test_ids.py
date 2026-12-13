import json
import pickle
from pathlib import Path

import pytest

from sdmd.ids.parser import (
    IDSParseError,
    annotate_roles,
    canonical_codepoints,
    canonicalise,
    component_sets,
    decomposition_levels,
    direct_component_sets,
    load_ids,
    load_mmah_etymologies,
    parse_ids,
    serialise_ids,
)
from sdmd.ids.pairs import (
    PilotCandidate,
    build_pilot_candidates,
    heldout_codepoints,
    novel_combinations,
    pilot_split_audit,
    select_heldout_clusters,
    write_pilot_heldout,
)


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "expression",
    ("⿰氵可", "⿲一丨丿", "⿱⿰木冖⿰火火", "⿰[G]氵可", "⿰&CDP-TEST;一"),
)
def test_parse_serialize_round_trip(expression: str) -> None:
    tree = parse_ids(expression)
    assert parse_ids(serialise_ids(tree)) == tree


@pytest.mark.parametrize("expression", ("", "⿰氵", "⿲一丨", "⿿一一", "⿰一丨三"))
def test_strict_parser_rejects_incomplete_unsupported_and_trailing_data(expression: str) -> None:
    with pytest.raises(IDSParseError):
        parse_ids(expression)


def test_depths_variants_and_positional_allograph_link() -> None:
    tree = parse_ids("⿱⿰氵峰⿰可⿰木火")
    levels = decomposition_levels(tree)
    assert len(levels) == 3
    representatives = {ord("峰"): ord("峯"), ord("水"): ord("水")}
    canonical = canonicalise(tree, representatives)
    left_water = canonical.children[0].children[0]
    assert left_water.token == "氵"
    assert left_water.base_component == "水"
    assert canonical.children[0].children[1].token == "峯"
    components = component_sets({0x9B31: [tree]}, representatives)[0x9B31]
    assert {ord("氵"), ord("水"), ord("峯"), ord("可"), ord("木"), ord("火")} <= components


def test_component_sets_follow_indirect_references_and_cycles() -> None:
    ids = {
        ord("甲"): [parse_ids("⿰乙丙"), parse_ids("⿱己庚")],
        ord("乙"): [parse_ids("⿰丁戊")],
        ord("丁"): [parse_ids("⿰木火")],
        ord("戊"): [parse_ids("⿰乙丙")],
    }
    components = component_sets(ids, {})[ord("甲")]
    assert {ord(c) for c in "乙丙己庚丁戊木火"} <= components


def test_variant_equivalence_does_not_invent_nested_components():
    ids = {
        ord("甲"): [parse_ids("⿰乙丙")],
        ord("乙"): [parse_ids("⿱木火")],
        ord("丁"): [parse_ids("⿰日月")],
    }
    components = component_sets(ids, {ord("乙"): ord("丁")})[ord("甲")]
    assert components == set(map(ord, "丁丙木火"))


def test_direct_component_sets_keep_nested_leaves_and_skip_own_decomposition():
    ids = {
        ord("甲"): [parse_ids("⿱⿰木火⿰乙丙")],
        ord("乙"): [parse_ids("⿰丁戊")],
    }
    direct = direct_component_sets(ids, {})
    # Leaves under nested operators count, but 乙's own components do not.
    assert direct[ord("甲")] == set(map(ord, "木火乙丙"))
    assert direct[ord("乙")] == set(map(ord, "丁戊"))


def test_direct_component_sets_union_alternatives_and_skip_self_and_entities():
    ids = {
        ord("甲"): [parse_ids("⿰乙丙"), parse_ids("⿱丁⿰甲戊")],
        ord("己"): [parse_ids("⿰&CDP-TEST;庚")],
    }
    direct = direct_component_sets(ids, {})
    # Alternatives are unioned, and the codepoint itself is not a component of itself.
    assert direct[ord("甲")] == set(map(ord, "乙丙丁戊"))
    # An entity token is not a codepoint, so it contributes nothing.
    assert direct[ord("己")] == {ord("庚")}


def test_direct_component_sets_canonicalise_and_add_allograph_bases():
    ids = {ord("甲"): [parse_ids("⿰氵可")]}
    representatives = {ord("水"): ord("沝"), ord("可"): ord("哿")}
    direct = direct_component_sets(ids, representatives)
    # 氵 contributes its own codepoint and the representative of its base 水.
    assert direct[ord("甲")] == {ord("氵"), ord("沝"), ord("哿")}


def test_canonical_codepoints_matches_canonicalisation_of_one_character():
    assert canonical_codepoints("可", {ord("可"): ord("哿")}) == {ord("哿")}
    assert canonical_codepoints("水", {}) == {ord("水")}
    assert canonical_codepoints("氵", {}) == {ord("氵"), ord("水")}
    assert canonical_codepoints("氵", {ord("水"): ord("沝")}) == {ord("氵"), ord("沝")}


def test_load_ids_skips_bad_rows_and_retains_alternatives(caplog) -> None:
    ids = load_ids(FIXTURES / "ids_sample.tsv")
    assert len(ids[0x6CB3]) == 2
    assert serialise_ids(ids[0x6CB3][0]) == "⿰氵可"
    assert serialise_ids(ids[0x249DB][0]) == "⿰王帝"
    assert serialise_ids(ids[0x4E08][0]) == "⿼一丨"
    assert serialise_ids(ids[0x4E09][0]) == "⿽一丨"
    assert 0x4E04 not in ids and 0x4E05 not in ids and 0x4E06 not in ids
    assert "Skipped 3 malformed or unsupported IDS rows" in caplog.text


def test_roles_require_complete_matching_components() -> None:
    ids = load_ids(FIXTURES / "ids_sample.tsv")
    etymologies = load_mmah_etymologies(FIXTURES / "mmah_sample.jsonl")
    annotations = annotate_roles(ids, etymologies)
    assert annotations[0x6CB3].semantic_component == ord("氵")
    assert annotations[0x6CB3].phonetic_component == ord("可")
    assert 0x6E56 not in annotations  # semantic role is absent
    assert 0x6C5F not in annotations  # long phonetic field is invalid


def test_renderable_candidates_and_deterministic_variant_holdout(tmp_path) -> None:
    ids = load_ids(FIXTURES / "ids_sample.tsv")
    roles = annotate_roles(ids, load_mmah_etymologies(FIXTURES / "mmah_sample.jsonl"))
    population = {0x6CB3, ord("氵"), ord("可")}
    representatives = {0x6CB3: 0x6CB3}
    candidates = build_pilot_candidates(ids, roles, population, representatives)
    assert [(c.semantic_component, c.phonetic_component) for c in candidates] == [(ord("氵"), ord("可"))]

    sample = [PilotCandidate(i, i, 1000 + i, 2000 + i, 0, 1) for i in range(10)]
    held = select_heldout_clusters(sample, seed=20261212)
    assert len(held) == 1
    assert held == select_heldout_clusters(sample, seed=20261212)
    variants = {cp: cp for cp in range(10)} | {100: next(iter(held))}
    codepoints = heldout_codepoints(held, variants)
    assert held <= codepoints and 100 in codepoints
    out = tmp_path / "pilot_heldout.txt"
    write_pilot_heldout(out, codepoints)
    assert out.read_text(encoding="utf-8").splitlines() == [f"U+{cp:04X}" for cp in sorted(codepoints)]


def test_novel_pairs_are_absent_at_every_depth() -> None:
    s1, s2, p1, p2, p3 = map(ord, "甲乙可司工")
    refs = {
        1: [parse_ids("⿰甲可")],
        2: [parse_ids("⿰甲司")],
        3: [parse_ids("⿰乙司")],
        4: [parse_ids("⿰乙工")],
        # Nested depth still counts as co-occurrence.
        5: [parse_ids("⿱乙⿰可木")],
    }
    candidates = [
        PilotCandidate(1, 1, s1, p1, 0, 1),
        PilotCandidate(2, 2, s1, p2, 0, 1),
        PilotCandidate(3, 3, s2, p2, 0, 1),
        PilotCandidate(4, 4, s2, p3, 0, 1),
    ]
    splits = {candidate.variant_cluster_id: "train" for candidate in candidates}
    novel = novel_combinations(candidates, refs, {}, cluster_splits=splits, per_semantic=2)
    assert novel == [(s1, p3, 0, 1)]
    splits[4] = "test_in"
    train_only = novel_combinations(candidates, refs, {}, cluster_splits=splits, per_semantic=2)
    assert all(phonetic != p3 for _, phonetic, _, _ in train_only)
    existing_components = [set(map(ord, "甲可")), set(map(ord, "甲司")), set(map(ord, "乙司")), set(map(ord, "乙工")), set(map(ord, "乙可木"))]
    assert all(
        not {semantic, phonetic} <= components
        for semantic, phonetic, _semantic_side, _phonetic_side in novel
        for components in existing_components
    )


def test_pilot_split_audit_reports_orientation_and_train_only_familiarity() -> None:
    a, b, c, d, p, q, r, s, validation_only = map(ord, "甲乙丙丁可司工口文")
    candidates = [
        PilotCandidate(1, 1, a, p, 0, 1),  # train: A left, P right
        PilotCandidate(2, 2, b, q, 1, 0),  # train: B right, Q left
        PilotCandidate(3, 3, a, p, 0, 1),  # both familiar
        PilotCandidate(4, 4, a, r, 0, 1),  # semantic only
        PilotCandidate(5, 5, c, p, 0, 1),  # phonetic only
        PilotCandidate(6, 6, d, s, 1, 0),  # neither
        PilotCandidate(7, 7, validation_only, r, 0, 1),  # validation cannot provide support
        PilotCandidate(8, 8, b, q, 1, 0),  # repeated phonetic in both-supported left stratum
        PilotCandidate(9, 9, b, q, 1, 0),
    ]
    splits = {
        1: "train", 2: "train", 3: "pilot_heldout", 4: "pilot_heldout",
        5: "pilot_heldout", 6: "pilot_heldout", 7: "val_in",
        8: "pilot_heldout", 9: "pilot_heldout",
    }
    novel = [(a, r, 0, 1), (c, s, 0, 1), (d, p, 1, 0)]
    audit = pilot_split_audit(candidates, splits, novel)
    assert audit["eligible_training_candidates_by_phonetic_side"] == {"left": 1, "right": 1}
    assert audit["heldout_annotated_compounds_by_phonetic_side"] == {"left": 3, "right": 3}
    assert audit["heldout_familiarity"] == {
        "both": 3, "semantic_only": 1, "phonetic_only": 1, "neither": 1,
    }
    assert audit["heldout_familiarity_by_phonetic_side"] == {
        "both": {"left": 2, "right": 1},
        "semantic_only": {"left": 0, "right": 1},
        "phonetic_only": {"left": 0, "right": 1},
        "neither": {"left": 1, "right": 0},
    }
    assert audit["distinct_heldout_phonetics_by_familiarity_and_side"] == {
        "both": {"left": 1, "right": 1},
        "semantic_only": {"left": 0, "right": 1},
        "phonetic_only": {"left": 0, "right": 1},
        "neither": {"left": 1, "right": 0},
    }
    assert audit["novel_combinations_by_phonetic_side"] == {"left": 1, "right": 2}
    assert audit["distinct_novel_phonetic_components_by_side"] == {"left": 1, "right": 2}
    assert audit["distinct_novel_phonetic_components"] == 3


@pytest.mark.parametrize(
    ("selection_flags", "expected_pairs", "expected_ceiling"),
    [
        ([], {"木司", "火可"}, {"max_semantics": 20, "per_semantic": 5}),
        (["--max-semantics", "1", "--per-semantic", "1"], {"木司"},
         {"max_semantics": 1, "per_semantic": 1}),
    ],
)
def test_pilot_cli_honours_existing_exclusions(
    tmp_path, monkeypatch, selection_flags, expected_pairs, expected_ceiling,
):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools import select_pilot_pairs

    ids = tmp_path / "ids.tsv"
    ids.write_text("codepoint\tchar\tids\nU+7532\t甲\t⿰木可\nU+4E59\t乙\t⿰火司\n")
    roles = tmp_path / "roles.jsonl"
    roles.write_text(
        '{"character":"甲","etymology":{"type":"pictophonetic","semantic":"木","phonetic":"可"}}\n'
        '{"character":"乙","etymology":{"type":"pictophonetic","semantic":"火","phonetic":"司"}}\n'
    )
    population = list(map(ord, "甲乙木可火司"))
    meta = tmp_path / "sdf.meta.json"
    meta.write_text(json.dumps({"codepoints": population}))
    unihan = tmp_path / "unihan.p"
    unihan.write_bytes(pickle.dumps({cp: {} for cp in population}))
    splits = tmp_path / "characters.parquet"
    pq.write_table(pa.table({"variant_cluster_id": population, "split": ["train"] * 6}), splits)
    exclusions = tmp_path / "pilot_heldout.txt"
    exclusions.write_text("# original audit\n")
    novel = tmp_path / "novel.json"
    monkeypatch.setenv("SDMD_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr("sys.argv", [
        "select_pilot_pairs", "--ids", str(ids), "--mmah", str(roles),
        "--unihan", str(unihan), "--sdf-meta", str(meta), "--out", str(exclusions),
        "--split-table", str(splits), "--novel-out", str(novel),
    ] + selection_flags)
    select_pilot_pairs.main()
    assert exclusions.read_text() == "# original audit\n"
    assert {
        row["semantic_component"] + row["phonetic_component"]
        for row in json.loads(novel.read_text())
    } == expected_pairs
    summary = json.loads((tmp_path / "run/pilot_summary.json").read_text())
    assert summary["novel_combinations"] == len(expected_pairs)
    assert summary["novel_selection"] == {
        "requested_ceiling": expected_ceiling,
        "actual": {"semantic_components": len(expected_pairs), "combinations": len(expected_pairs)},
    }
    assert summary["eligible_training_candidates_by_phonetic_side"] == {"left": 0, "right": 2}
    assert summary["heldout_annotated_compounds_by_phonetic_side"] == {"left": 0, "right": 0}
    assert summary["heldout_familiarity"] == {
        "both": 0, "semantic_only": 0, "phonetic_only": 0, "neither": 0,
    }
    assert summary["heldout_familiarity_by_phonetic_side"] == {
        category: {"left": 0, "right": 0}
        for category in ("both", "semantic_only", "phonetic_only", "neither")
    }
    assert summary["distinct_heldout_phonetics_by_familiarity_and_side"] == {
        category: {"left": 0, "right": 0}
        for category in ("both", "semantic_only", "phonetic_only", "neither")
    }
    assert summary["distinct_novel_phonetic_components_by_side"] == {
        "left": 0, "right": len(expected_pairs),
    }
    assert summary["distinct_novel_phonetic_components"] == len(expected_pairs)


@pytest.mark.parametrize("flag", ("--max-semantics", "--per-semantic"))
def test_pilot_cli_requires_positive_selection_ceilings(monkeypatch, flag):
    from tools import select_pilot_pairs

    monkeypatch.setattr("sys.argv", ["select_pilot_pairs", "--sdf-meta", "unused.json", flag, "0"])
    with pytest.raises(SystemExit) as error:
        select_pilot_pairs.main()
    assert error.value.code == 2
