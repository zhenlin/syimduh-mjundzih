"""Offline tests for the v3c structural data contract, using invented glyphs and hand-written IDS rows."""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from sdmd import structural_data as sd
from sdmd.glyph.cache import cache_paths
from sdmd.ids.parser import IDSNode, parse_ids
from sdmd.phonology.inventory import _write_spec
from sdmd.types import SyllableInventorySpec
from tools import build_structural_data as cli

ATOM = "ATOM"
UNSEEN_CHILDREN = [chr(0x9F8D), chr(0x9F8E), chr(0x9F8F), chr(0x9F90), chr(0x9F91)]
SEED = 20261212


@dataclass(frozen=True)
class Glyph:
    codepoint: int
    split: str
    cluster: int
    ids: tuple[str, ...] = ()
    height: int = 80  # painted rows; ink fraction is height * 88 / 16384
    cached: bool = True


GLYPHS = [
    # Training: 口 and 木 each appear at the left of six composites, so both are familiar.
    *[Glyph(0x4E10 + i, "train", 1 + i, (f"⿰口{chr(0x4F00 + i)}",)) for i in range(6)],
    *[Glyph(0x4E18 + i, "train", 10 + i, (f"⿰木{chr(0x4F10 + i)}",)) for i in range(6)],
    Glyph(0x4E20, "train", 20, ("木",)),                              # atomic
    Glyph(0x4E21, "train", 21, ("⿰木口", "⿱木口")),                   # two projected labels
    Glyph(0x4E22, "train", 22, ("⿰木木", "⿰木木")),                    # repeated child, duplicate row
    Glyph(0x4E23, "train", 23, ("⿰氵⿰木口",)),                        # nested subtree child
    Glyph(0x4E24, "train", 24, ("⿲一二三",)),                         # three children
    Glyph(0x4E25, "train", 25, ("⿰&CDP-8AFC;口",)),                   # entity token
    Glyph(0x4E26, "train", 26, ("⿱凵︀木",)),                     # variation selector kept
    Glyph(0x4E27, "train", 27, ("⿰口",)),                             # malformed: missing operand
    Glyph(0x4E28, "train", 28, ()),                                   # no IDS row at all
    Glyph(0x4E29, "train", 29, (f"⿰口{chr(0x4E29)}",)),               # self-referential
    Glyph(0x4E2A, "train", 30, ("⿰氵水",)),                           # 氵 and 水 stay distinct
    Glyph(0x4E2B, "train", 31, ("⿰口木",)),                           # simplified only: excluded
    # Validation, val_in. Cluster 900 has a non-representative second member.
    Glyph(0x4E40, "val_in", 900, ("⿰口木", "⿰[G]口木"), height=40),  # F; region tag duplicate
    Glyph(0x4E41, "val_in", 901, ("⿰口" + UNSEEN_CHILDREN[0],), height=50),  # P, left
    Glyph(0x4E42, "val_in", 900, ("⿰口木",), height=70),
    Glyph(0x4E43, "val_in", 902, ("⿰木一",), height=60),              # other
    Glyph(0x4E44, "val_in", 903, ("⿰木口",), height=41),              # tuple seen in training
    Glyph(0x4E45, "val_in", 904, ("木",), height=20),                 # atomic
    Glyph(0x4E46, "val_in", 905, ("⿰木口", "⿱木口"), height=39),      # ambiguous
    Glyph(0x4E48, "val_in", 906, ("⿰木" + UNSEEN_CHILDREN[1],), height=30),  # P, left
    Glyph(0x4E49, "val_in", 907, ("⿱口" + UNSEEN_CHILDREN[2],), height=45),  # P, top
    Glyph(0x4E4A, "val_in", 908, ("⿰口木",), cached=False),           # no cache row
    # Validation, val_ood, a separate cluster space.
    Glyph(0x4E60, "val_ood", 950, ("⿰口木",), height=40),             # F
    Glyph(0x4E61, "val_ood", 951, ("⿰木口",), height=52),
    Glyph(0x4E62, "val_ood", 952, ("⿱口" + UNSEEN_CHILDREN[3],), height=10),  # P, top, no ⿱ peer
    Glyph(0x4E63, "val_ood", 953, ("⿰口" + UNSEEN_CHILDREN[4],), height=35),  # P, left
]
EXTRA_IDS_LINES = [
    f"U+4E99\t{chr(0x4E99)}\t⿿木口",   # unsupported operator
    "4E9A\t一\t⿰一丨",                  # no U+ prefix
]
SIMPLIFIED_UNIHAN = {f"U+{0x4E2B:04X}": {"kRSUnicode": ("9.4'",)}}


class Corpus:
    """A small invented G0-style corpus: processed tables, SDF cache, Unihan, IDS and split manifest."""

    def __init__(self, root: Path, glyphs: list[Glyph] | None = None) -> None:
        self.root = root
        self.glyphs = list(GLYPHS if glyphs is None else glyphs)
        self.data_dir = root / "processed"
        self.sdf = root / "cache" / "sdf"
        self.unihan = root / "unihan.p"
        self.ids = root / "chise_ids.tsv"
        self.split_manifest = root / "split_manifest.json"
        self.data_dir.mkdir()
        self.sdf.parent.mkdir()
        self.table = self.data_dir / "characters_v2.parquet"
        self._write_inventories_and_cache()
        with self.unihan.open("wb") as stream:
            pickle.dump(SIMPLIFIED_UNIHAN, stream)
        self.ids.write_text(self._ids_text(), encoding="utf-8")
        self.save_table(self.table_rows())
        self.write_split_manifest()

    def cache_order(self) -> list[Glyph]:
        return [glyph for glyph in reversed(self.glyphs) if glyph.cached]

    def table_rows(self) -> list[dict]:
        index = {glyph.codepoint: position for position, glyph in enumerate(self.cache_order())}
        return [{
            "codepoint": glyph.codepoint,
            "split": glyph.split,
            "glyph_cache_idx": index.get(glyph.codepoint),
            "variant_cluster_id": glyph.cluster,
        } for glyph in self.glyphs]

    def save_table(self, rows: list[dict]) -> None:
        schema = pa.schema([("codepoint", pa.int64()), ("split", pa.string()),
                            ("glyph_cache_idx", pa.int64()), ("variant_cluster_id", pa.int64())])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), self.table)

    def write_split_manifest(self, split_sha256: str | None = None) -> None:
        names = {path.name: _sha(path) for path in self._hashed_paths()}
        payload = {"split_sha256": split_sha256 or names[self.table.name], "files_sha256": names}
        self.split_manifest.write_text(json.dumps(payload), encoding="utf-8")

    def build(self, out_name: str = "out") -> dict:
        return sd.build_structural_data(
            split_manifest=self.split_manifest, ids_path=self.ids, data_dir=self.data_dir,
            sdf_cache=self.sdf, unihan=self.unihan, seed=SEED, out_dir=self.root / out_name,
        )

    def _hashed_paths(self) -> list[Path]:
        data, meta = cache_paths(self.sdf)
        return [self.table, data, meta, *self.data_dir.glob("inventory_*.parquet"),
                self.data_dir / "heldout_syllables_mandarin.txt", self.unihan]

    def _write_inventories_and_cache(self) -> None:
        for key in ("mandarin", "middle_chinese"):
            spec = SyllableInventorySpec(key, ("a", "b"), ("f",), (2,), torch.tensor([[0], [1]]))
            _write_spec(spec, self.data_dir / f"inventory_{key}.parquet")
        (self.data_dir / "heldout_syllables_mandarin.txt").write_text("", encoding="utf-8")
        order = self.cache_order()
        data, meta = cache_paths(self.sdf)
        mmap = np.memmap(data, dtype=np.float16, mode="w+", shape=(len(order), 1, 128, 128))
        mmap[:] = -1.0
        for position, glyph in enumerate(order):
            mmap[position, 0, 20:20 + glyph.height, 20:108] = 1.0
        mmap.flush()
        del mmap
        meta.write_text(json.dumps({
            "shape": [len(order), 1, 128, 128], "dtype": "float16",
            "codepoints": [glyph.codepoint for glyph in order],
        }), encoding="utf-8")

    def _ids_text(self) -> str:
        lines = ["codepoint\tcharacter\tids", "# invented fixture rows", ""]
        for glyph in self.glyphs:
            lines += [f"U+{glyph.codepoint:04X}\t{chr(glyph.codepoint)}\t{expression}" for expression in glyph.ids]
        lines += EXTRA_IDS_LINES
        return "\n".join(lines) + "\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _no_run_dir(monkeypatch):
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    return Corpus(tmp_path)


@pytest.fixture
def built(corpus):
    summary = corpus.build()
    return corpus, summary, sd.load_structural_data(corpus.root / "out" / "manifest.json")


def _by_codepoint(records: list[dict]) -> dict[int, dict]:
    return {record["codepoint"]: record for record in records}


def _audit(data: sd.StructuralData) -> dict:
    return json.loads((data.root / "audit.json").read_text(encoding="utf-8"))


# Projection

def test_projection_keeps_written_forms_distinct_and_deduplicates_after_projection():
    trees = [parse_ids("⿰氵水"), parse_ids("⿰[G]氵水"), parse_ids("⿰水氵")]
    assert sd.project_alternatives(trees) == (("⿰", ("水", "氵")), ("⿰", ("氵", "水")))


def test_projection_keeps_nested_three_child_repeated_entity_and_selector_tokens_verbatim():
    assert sd.project_alternatives([parse_ids("⿰氵⿰木口")]) == (("⿰", ("氵", "⿰木口")),)
    assert sd.project_alternatives([parse_ids("⿲一二三")]) == (("⿲", ("一", "二", "三")),)
    assert sd.project_alternatives([parse_ids("⿰木木")]) == (("⿰", ("木", "木")),)
    assert sd.project_alternatives([parse_ids("⿰&CDP-8AFC;口")]) == (("⿰", ("&CDP-8AFC;", "口")),)
    assert sd.project_alternatives([parse_ids("⿱凵︀木")]) == (("⿱", ("凵︀", "木")),)
    assert sd.project_alternatives([parse_ids("木")]) == ((ATOM, ()),)


def test_projection_rejects_wrong_arity_rather_than_guessing():
    with pytest.raises(ValueError, match="operands"):
        sd.project_alternatives([IDSNode("⿰", (IDSNode("木"),))])


# Vocabulary and statuses

def test_vocabulary_comes_from_training_rows_only(built):
    corpus, _, data = built
    vocab = data.vocab
    assert vocab["operators"] == [ATOM, "⿰", "⿱", "⿲"]
    assert vocab["arity"] == {ATOM: 0, "⿰": 2, "⿱": 2, "⿲": 3}
    assert vocab["query_table"] == [["⿰", 0], ["⿰", 1], ["⿱", 0], ["⿱", 1], ["⿲", 0], ["⿲", 1], ["⿲", 2]]
    assert vocab["children"] == sorted(vocab["children"])
    assert "木" in data.child_index and "口" in data.child_index
    for unseen in UNSEEN_CHILDREN:
        assert unseen not in data.child_index
        assert unseen not in vocab["support"]
    assert vocab["support"]["口"] == 9
    assert vocab["support"]["木"] == 9
    assert vocab["support"]["一"] == 1
    assert data.query_index[("⿰", 1)] == 1


def test_support_counts_each_training_codepoint_once_and_excludes_simplified_only(built):
    _, _, data = built
    # 0x4E2B has 口 and 木 in its IDS, but it is simplified only and must not count.
    assert data.vocab["support"]["口"] == 9
    assert data.vocab["support"]["木"] == 9
    assert all(row["codepoint"] != 0x4E2B for row in data.rows)


def test_modal_root_and_child_use_the_first_projected_tuple_for_ambiguous_glyphs(built):
    _, _, data = built
    assert data.vocab["modal_root"] == "⿰"
    assert data.vocab["modal_child"]["⿰"] == {"0": "木", "1": "口"}
    assert data.vocab["modal_child"]["⿲"]["0"] == "一"


def test_statuses_cover_each_training_path(built):
    _, _, data = built
    train = _by_codepoint(data.rows_for("train"))
    assert train[0x4E10]["status"] == "composite"
    assert train[0x4E20]["status"] == "atomic"
    assert train[0x4E20]["alternatives"] == [[ATOM, []]]
    assert train[0x4E21]["status"] == "ambiguous"
    assert train[0x4E21]["alternatives"] == [["⿰", ["木", "口"]], ["⿱", ["木", "口"]]]
    assert train[0x4E22]["alternatives"] == [["⿰", ["木", "木"]]]
    assert train[0x4E27]["status"] == "malformed"
    assert train[0x4E27]["alternatives"] == []
    assert train[0x4E28]["status"] == "missing"
    assert train[0x4E28]["alternatives"] == []
    assert train[0x4E29]["status"] == "self_referential"
    counts = {}
    for row in train.values():
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    assert counts == {"composite": 18, "atomic": 1, "ambiguous": 1, "malformed": 1, "missing": 1,
                      "self_referential": 1}
    assert len(train) == 23


def test_skipped_ids_rows_are_counted_and_recorded(built):
    _, _, data = built
    ids = _audit(data)["observed"]["ids"]
    assert ids["rows_skipped"] == 3  # malformed 0x4E27, unsupported operator, missing U+ prefix
    assert ids["skipped_codepoints_in_population"] == ["U+4E27"]


# Validation, representatives and groups

def test_representatives_are_lowest_codepoint_per_cluster_and_uncached_rows_are_excluded(built):
    _, _, data = built
    val_in = _by_codepoint(data.rows_for("val_in"))
    assert 0x4E4A not in val_in
    assert val_in[0x4E40]["representative"] is True
    assert val_in[0x4E42]["representative"] is False
    assert val_in[0x4E41]["representative"] is True
    assert sum(row["representative"] for row in data.rows_for("val_in")) == 8
    audit = _audit(data)
    assert audit["observed"]["validation"]["val_in"]["uncached_rows_excluded"] == 1
    assert audit["observed"]["validation"]["val_in"]["one_per_cluster"] == 8


def test_queries_group_by_familiar_children_and_record_prompt_roles(built):
    _, _, data = built
    queries = {query["codepoint"]: query for query in data.queries}
    assert set(queries) == {0x4E40, 0x4E41, 0x4E43, 0x4E48, 0x4E49, 0x4E60, 0x4E62, 0x4E63}
    assert queries[0x4E40]["group"] == "F"
    assert queries[0x4E40]["child_support"] == [9, 9]
    assert queries[0x4E40]["p_prompts"] == []
    assert queries[0x4E43]["group"] == "other"
    assert queries[0x4E41]["group"] == "P"
    assert queries[0x4E41]["child_support"] == [9, 0]
    assert queries[0x4E41]["p_prompts"] == [
        {"prompt_id": "U+4E41-0", "position": 0, "child": "口", "role": "left"},
    ]
    assert queries[0x4E49]["p_prompts"][0]["role"] == "top"
    assert queries[0x4E63]["p_prompts"][0]["role"] == "left"
    assert queries[0x4E62]["p_prompts"][0]["role"] == "top"
    audit = _audit(data)
    assert audit["observed"]["validation"]["val_in"]["F"] == 1
    assert audit["observed"]["validation"]["val_in"]["P"] == 3
    assert audit["observed"]["validation"]["val_in"]["other"] == 1
    assert audit["observed"]["validation"]["val_ood"]["P"] == 2


def test_tuples_seen_in_training_atomic_and_ambiguous_glyphs_are_not_queries(built):
    _, _, data = built
    queried = {query["codepoint"] for query in data.queries}
    assert 0x4E44 not in queried   # ⿰木口 occurs in training
    assert 0x4E45 not in queried   # atomic
    assert 0x4E46 not in queried   # ambiguous
    assert 0x4E42 not in queried   # not the cluster representative


def test_frozen_negatives_prefer_closest_ink_then_lowest_codepoint(built):
    _, _, data = built
    queries = {query["codepoint"]: query for query in data.queries}
    # Familiar 口 at left: 0x4E43 (ink 60) beats 0x4E48 (ink 30) for query ink 50.
    assert queries[0x4E41]["p_negatives"] == {"U+4E41-0": 0x4E43}
    # Familiar 木 at left: only 0x4E41 lacks 木 anywhere.
    assert queries[0x4E48]["p_negatives"] == {"U+4E48-0": 0x4E41}
    # Every ⿱ peer contains 口, so no negative exists.
    assert queries[0x4E49]["p_negatives"] == {"U+4E49-0": None}
    # 0x4E44 and 0x4E46 are equally close in ink; the lowest codepoint wins.
    assert queries[0x4E40]["f_negative"] == 0x4E44
    assert queries[0x4E43]["f_negative"] is None
    assert queries[0x4E60]["f_negative"] == 0x4E63
    assert queries[0x4E62]["p_negatives"] == {"U+4E62-0": None}
    assert queries[0x4E63]["p_negatives"] == {"U+4E63-0": None}


def test_audit_reports_expected_and_observed_counts_with_pass_flags(built):
    _, summary, data = built
    audit = _audit(data)
    assert audit["expected"]["training"]["training_glyphs"] == 16_535
    assert audit["expected"]["validation"]["val_ood"]["P"] == 254
    assert audit["observed"]["training"]["training_glyphs"] == 23
    checks = {check["name"]: check for check in audit["checks"]}
    assert checks["training.training_glyphs"]["pass"] is False
    assert all(isinstance(check["pass"], bool) for check in audit["checks"])
    assert summary["checks"]["failed"] > 0
    manifest = json.loads((data.root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["objective_version"] == "v3c-1"
    assert manifest["seed"] == SEED


# Loader and integrity

def test_loader_round_trip_and_split_views(built):
    _, _, data = built
    assert len(data.rows_for("train")) == 23
    assert len(data.rows_for("val_in")) == 9
    assert len(data.rows_for("val_ood")) == 4
    assert data.operator_index == {ATOM: 0, "⿰": 1, "⿱": 2, "⿲": 3}
    with pytest.raises(ValueError):
        data.rows_for("test_in")


def test_loader_rejects_a_tampered_output(built):
    corpus, _, data = built
    rows_path = corpus.root / "out" / "rows.jsonl"
    rows_path.write_text(rows_path.read_text(encoding="utf-8") + " \n", encoding="utf-8")
    with pytest.raises(ValueError, match="rows.jsonl"):
        sd.load_structural_data(corpus.root / "out" / "manifest.json")


def test_duplicate_codepoint_is_rejected(corpus):
    rows = corpus.table_rows()
    rows.append(dict(rows[0]))
    corpus.save_table(rows)
    corpus.write_split_manifest()
    with pytest.raises(ValueError, match="duplicate codepoint"):
        corpus.build()


def test_train_and_validation_clusters_must_be_disjoint(corpus):
    rows = corpus.table_rows()
    for row in rows:
        if row["codepoint"] == 0x4E40:
            row["variant_cluster_id"] = 1  # the training cluster of 0x4E10
    corpus.save_table(rows)
    corpus.write_split_manifest()
    with pytest.raises(ValueError, match="not disjoint"):
        corpus.build()


def test_cache_alignment_mismatch_aborts(corpus):
    rows = corpus.table_rows()
    for row in rows:
        if row["codepoint"] == 0x4E40:
            row["glyph_cache_idx"] = next(r["glyph_cache_idx"] for r in rows if r["codepoint"] == 0x4E41)
    corpus.save_table(rows)
    corpus.write_split_manifest()
    with pytest.raises(ValueError, match="alignment"):
        corpus.build()


def test_split_manifest_must_match_the_table(corpus):
    corpus.write_split_manifest(split_sha256="0" * 64)
    with pytest.raises(ValueError):
        corpus.build()


def test_missing_empty_and_unusable_ids_sources_abort(corpus):
    corpus.ids.unlink()
    with pytest.raises(FileNotFoundError, match="IDS"):
        corpus.build("out-missing")
    corpus.ids.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        corpus.build("out-empty")
    corpus.ids.write_text("# nothing usable\nU+4E10\t?\t⿰口\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable rows"):
        corpus.build("out-unusable")


def test_cli_writes_outputs_and_prints_a_short_summary(corpus, capsys):
    cli.main([
        "--split-manifest", str(corpus.split_manifest), "--ids", str(corpus.ids), "--seed", str(SEED),
        "--data-dir", str(corpus.data_dir), "--sdf-cache", str(corpus.sdf),
        "--unihan", str(corpus.unihan), "--out-dir", str(corpus.root / "cli"),
    ])
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["training_glyphs"] == 23
    assert summary["counts"]["validation_images"] == {"val_in": 9, "val_ood": 4}
    for name in ("rows.jsonl", "vocab.json", "queries.jsonl", "audit.json", "manifest.json"):
        assert (corpus.root / "cli" / name).is_file()
    sd.load_structural_data(corpus.root / "cli" / "manifest.json")
