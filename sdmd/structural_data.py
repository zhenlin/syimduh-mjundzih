"""Structural labels, vocabularies and frozen evaluation groups for the v3c reader (SR-0).

Each glyph in the FlowDataset training population, and each cache-backed validation
glyph, receives its distinct IDS alternatives projected to ``(root, direct children)``.
Vocabularies come only from training rows. Validation glyphs are grouped by how many
of their children are familiar, and their negatives are frozen before any model runs.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from sdmd.flow_data import FlowDataset, sha256_file
from sdmd.glyph.cache import SDFCacheReader, cache_paths
from sdmd.ids.parser import OPERATOR_ARITY, IDSNode, IDSParseError, load_ids, parse_ids, serialise_ids

ATOM = "ATOM"
OBJECTIVE_VERSION = "v3c-1"
TABLE_NAME = "characters_v2.parquet"
SPLITS = ("train", "val_in", "val_ood")
VALIDATION_SPLITS = ("val_in", "val_ood")
FAMILIAR_MIN_SUPPORT = 5
STATUSES = ("composite", "atomic", "ambiguous", "missing", "malformed", "self_referential")
REQUIRED_OUTPUTS = ("rows.jsonl", "vocab.json", "queries.jsonl", "audit.json")
_HEADER_TOKENS = frozenset({"codepoint", "unicode", "u+codepoint"})
_ROLE_NAMES = {"⿰": ("left", "right"), "⿱": ("top", "bottom")}

# Plan §2 values. They can only be checked against the GPU host's G0 table and CHISE file.
EXPECTED_SOURCES = {
    "g0_table_sha256": "46744efdaa6cdc65273f44513d53a0b3eee48706b88c438e2cb2a6c1df1d156b",
    "chise_ids_sha256": "8a202b577655257500e38858b25fbf5236052d2c236defde5a835ff2b982dce0",
}
EXPECTED_TRAINING = {
    "training_glyphs": 16_535,
    "training_clusters": 15_841,
    "unique_composite": 16_255,
    "unique_atomic": 224,
    "multiple_labels": 56,
    "roots_including_atom": 14,
    "child_strings": 3_644,
    "children_support_ge_5": 1_042,
    "skipped_ids_rows": 1,
    "operator_position_pairs": 28,
}
EXPECTED_VALIDATION = {
    "val_in": {
        "all_images": 634, "one_per_cluster": 450, "unique_composites_new_tuple": 437,
        "all_children_seen": 391, "F": 349, "P": 46, "P_left_right": 25, "P_top_bottom": 15,
    },
    "val_ood": {
        "all_images": 685, "one_per_cluster": 477, "unique_composites_new_tuple": 463,
        "all_children_seen": 198, "F": 146, "P": 254, "P_left_right": 188, "P_top_bottom": 49,
    },
}


@dataclass(frozen=True)
class StructuralData:
    """A verified structural data contract loaded from a manifest directory."""

    root: Path
    manifest: dict[str, Any]
    rows: list[dict[str, Any]]
    vocab: dict[str, Any]
    queries: list[dict[str, Any]]
    operator_index: dict[str, int]
    child_index: dict[str, int]
    query_index: dict[tuple[str, int], int]

    def rows_for(self, split: str) -> list[dict[str, Any]]:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        return [row for row in self.rows if row["split"] == split]


@dataclass
class _Entry:
    """One glyph before serialisation; labels are sorted, distinct, projected tuples."""

    split: str
    codepoint: int
    cluster: int
    cache_index: int
    status: str
    labels: tuple[tuple[str, tuple[str, ...]], ...]
    ink_fraction: float
    representative: bool = False

    def row(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "codepoint": self.codepoint,
            "cluster": self.cluster,
            "cache_index": self.cache_index,
            "status": self.status,
            "alternatives": [[root, list(children)] for root, children in self.labels],
            "ink_fraction": self.ink_fraction,
            "representative": self.representative,
        }


def project_alternatives(trees: Sequence[IDSNode]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Project parsed alternatives to distinct ``(root, direct children)`` labels.

    Nested children stay as serialised subtrees. A terminal component projects to
    ``(ATOM, ())``. Written forms such as 氵 and 水 remain distinct strings.
    """
    labels: set[tuple[str, tuple[str, ...]]] = set()
    for tree in trees:
        if tree.token in OPERATOR_ARITY:
            if len(tree.children) != OPERATOR_ARITY[tree.token]:
                raise ValueError(f"{tree.token} has the wrong number of operands")
            labels.add((tree.token, tuple(serialise_ids(child) for child in tree.children)))
        else:
            if tree.children:
                raise ValueError("a component node cannot have children")
            labels.add((ATOM, ()))
    return tuple(sorted(labels))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _require_source(label: str, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"empty {label}: {path}")


def _read_table(path: Path) -> list[dict[str, Any]]:
    """Read only the join columns and reject duplicate codepoints across all splits."""
    columns = ["codepoint", "split", "glyph_cache_idx", "variant_cluster_id"]
    records = pq.read_table(path, columns=columns).to_pylist()
    seen: set[int] = set()
    for record in records:
        codepoint = record["codepoint"]
        if codepoint in seen:
            raise ValueError(f"duplicate codepoint U+{codepoint:04X} in {path.name}")
        seen.add(codepoint)
    return records


def _check_record(record: dict[str, Any], cache_codepoints: Sequence[int]) -> None:
    codepoint = record["codepoint"]
    index = record["glyph_cache_idx"]
    if index is None or not 0 <= index < len(cache_codepoints) or cache_codepoints[index] != codepoint:
        raise ValueError(f"SDF cache alignment mismatch for U+{codepoint:04X}")
    if record["variant_cluster_id"] is None:
        raise ValueError(f"U+{codepoint:04X} has no variant cluster")


def _scan_ids(path: Path) -> tuple[int, Counter[int], int]:
    """Count accepted rows and skipped rows, following the loader's exact rules.

    ``load_ids`` reports no skip count, so this pass re-applies its rules to find
    which codepoints lost a row. The caller checks that both passes accept the
    same number of rows.
    """
    accepted = 0
    skipped_by_codepoint: Counter[int] = Counter()
    skipped_unkeyed = 0
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            columns = line.split("\t", 2)
            if len(columns) != 3:
                skipped_unkeyed += 1
                continue
            token, _character, expression = columns
            if token.lower() in _HEADER_TOKENS:
                continue
            try:
                if not token.startswith("U+"):
                    raise ValueError("expected U+ codepoint")
                codepoint = int(token[2:], 16)
            except ValueError:
                skipped_unkeyed += 1
                continue
            try:
                parse_ids(expression)
            except IDSParseError:
                skipped_by_codepoint[codepoint] += 1
                continue
            accepted += 1
    return accepted, skipped_by_codepoint, skipped_unkeyed


def _ink_fraction(cache: SDFCacheReader, index: int) -> float:
    pixels = np.asarray(cache.array[index])
    return float(np.count_nonzero(pixels > 0)) / pixels.size


def _status(codepoint: int, labels: tuple[tuple[str, tuple[str, ...]], ...], *, malformed: bool) -> str:
    if not labels:
        return "malformed" if malformed else "missing"
    character = chr(codepoint)
    if any(child == character for _, children in labels for child in children):
        return "self_referential"
    if len(labels) > 1:
        return "ambiguous"
    return "atomic" if labels[0][0] == ATOM else "composite"


def _first_mode(order: Sequence[str], counts: Mapping[str, int]) -> str | None:
    """Most frequent item, with ties broken by position in ``order``."""
    best: str | None = None
    for item in order:
        if counts.get(item, 0) and (best is None or counts[item] > counts[best]):
            best = item
    return best


def _vocabulary(train: Sequence[_Entry]) -> dict[str, Any]:
    roots: set[str] = set()
    arity: dict[str, int] = {}
    children: set[str] = set()
    support: Counter[str] = Counter()
    role_support: Counter[tuple[str, int, str]] = Counter()
    chosen_roots: Counter[str] = Counter()
    chosen_children: defaultdict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for entry in train:
        if not entry.labels:
            continue
        glyph_children: set[str] = set()
        triples: set[tuple[str, int, str]] = set()
        for root, kids in entry.labels:
            roots.add(root)
            arity[root] = 0 if root == ATOM else OPERATOR_ARITY[root]
            if len(kids) != arity[root]:
                raise ValueError(f"{root} label has {len(kids)} children")
            for position, child in enumerate(kids):
                children.add(child)
                glyph_children.add(child)
                triples.add((root, position, child))
        for child in glyph_children:
            support[child] += 1
        for triple in triples:
            role_support[triple] += 1
        # Baselines use the lexicographically first projected tuple for ambiguous glyphs.
        chosen_root, chosen_kids = entry.labels[0]
        chosen_roots[chosen_root] += 1
        for position, child in enumerate(chosen_kids):
            chosen_children[(chosen_root, position)][child] += 1

    if not roots:
        raise ValueError("the training population has no usable labels")
    operators = sorted(roots)
    vocabulary_children = sorted(children)
    query_table = [[root, position] for root in operators if root != ATOM for position in range(arity[root])]
    support_by_role: dict[str, dict[str, dict[str, int]]] = {}
    for (root, position, child), count in sorted(role_support.items()):
        support_by_role.setdefault(root, {}).setdefault(str(position), {})[child] = count
    modal_child = {
        root: {
            str(position): _first_mode(vocabulary_children, chosen_children[(root, position)])
            for position in range(arity[root])
        }
        for root in operators if root != ATOM
    }
    return {
        "operators": operators,
        "arity": {root: arity[root] for root in operators},
        "query_table": query_table,
        "children": vocabulary_children,
        "support": {child: support[child] for child in vocabulary_children},
        "support_by_role": support_by_role,
        "modal_root": _first_mode(operators, chosen_roots),
        "modal_child": modal_child,
    }


def _label_group(child_support: Sequence[int]) -> str:
    if all(count >= FAMILIAR_MIN_SUPPORT for count in child_support):
        return "F"
    familiar = any(count >= FAMILIAR_MIN_SUPPORT for count in child_support)
    if familiar and any(count == 0 for count in child_support):
        return "P"
    return "other"


def _role(root: str, position: int) -> str:
    names = _ROLE_NAMES.get(root)
    if names is None or position >= len(names):
        return "other"
    return names[position]


def _nearest(query: _Entry, pool: Sequence[_Entry], admits: Callable[[_Entry], bool]) -> int | None:
    """Closest ink fraction in the same split and another cluster, then lowest codepoint."""
    best: tuple[float, int] | None = None
    for candidate in pool:
        if candidate.split != query.split or candidate.cluster == query.cluster or not admits(candidate):
            continue
        key = (abs(candidate.ink_fraction - query.ink_fraction), candidate.codepoint)
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def _queries(validation: Sequence[_Entry], support: Mapping[str, int],
             training_labels: set[tuple[str, tuple[str, ...]]]) -> list[dict[str, Any]]:
    pool = [entry for entry in validation if entry.representative]
    queries: list[dict[str, Any]] = []
    for entry in validation:
        if not entry.representative or entry.status != "composite":
            continue
        root, children = entry.labels[0]
        if (root, children) in training_labels:
            continue
        child_support = [support.get(child, 0) for child in children]
        group = _label_group(child_support)
        prompts = []
        if group == "P":
            for position, child in enumerate(children):
                if support.get(child, 0) >= FAMILIAR_MIN_SUPPORT:
                    prompts.append({
                        "prompt_id": f"U+{entry.codepoint:04X}-{position}",
                        "position": position,
                        "child": child,
                        "role": _role(root, position),
                    })
        p_negatives = {
            prompt["prompt_id"]: _nearest(
                entry, pool,
                lambda c, root=root, child=prompt["child"]: (
                    any(r == root for r, _ in c.labels) and all(child not in kids for _, kids in c.labels)
                ),
            )
            for prompt in prompts
        }
        f_negative = None
        if group == "F":
            full = (root, children)
            f_negative = _nearest(
                entry, pool,
                lambda c, root=root, full=full: any(r == root for r, _ in c.labels) and full not in c.labels,
            )
        queries.append({
            "split": entry.split,
            "codepoint": entry.codepoint,
            "cluster": entry.cluster,
            "group": group,
            "label": [root, list(children)],
            "child_support": child_support,
            "p_prompts": prompts,
            "p_negatives": p_negatives,
            "f_negative": f_negative,
        })
    return queries


def _status_counts(entries: Sequence[_Entry]) -> dict[str, int]:
    counts = Counter(entry.status for entry in entries)
    return {status: counts.get(status, 0) for status in STATUSES}


def _validation_summary(entries: Sequence[_Entry], queries: Sequence[dict[str, Any]],
                        uncached: int) -> dict[str, Any]:
    groups = Counter(query["group"] for query in queries)
    return {
        "all_images": len(entries),
        "uncached_rows_excluded": uncached,
        "status": _status_counts(entries),
        "one_per_cluster": sum(entry.representative for entry in entries),
        "unique_composites_new_tuple": len(queries),
        "all_children_seen": sum(0 not in query["child_support"] for query in queries),
        "F": groups["F"],
        "P": groups["P"],
        "other": groups["other"],
        "P_left_right": sum(q["group"] == "P" and q["label"][0] == "⿰" for q in queries),
        "P_top_bottom": sum(q["group"] == "P" and q["label"][0] == "⿱" for q in queries),
    }


def _checks(training: Mapping[str, Any], validation: Mapping[str, Mapping[str, Any]],
            sources: Mapping[str, str]) -> list[dict[str, Any]]:
    checks = []
    for name, expected in EXPECTED_TRAINING.items():
        observed = training[name]
        checks.append({"name": f"training.{name}", "expected": expected, "observed": observed,
                       "pass": observed == expected})
    for split, expected_values in EXPECTED_VALIDATION.items():
        for name, expected in expected_values.items():
            observed = validation[split][name]
            checks.append({"name": f"{split}.{name}", "expected": expected, "observed": observed,
                           "pass": observed == expected})
    for name, expected in EXPECTED_SOURCES.items():
        observed = sources[name]
        checks.append({"name": f"source.{name}", "expected": expected, "observed": observed,
                       "pass": observed == expected})
    return checks


def build_structural_data(*, split_manifest: Path, ids_path: Path, data_dir: Path, sdf_cache: Path,
                          unihan: Path, seed: int, out_dir: Path) -> dict[str, Any]:
    """Write ``rows.jsonl``, ``vocab.json``, ``queries.jsonl``, ``audit.json`` and ``manifest.json``."""
    split_manifest, ids_path, data_dir = Path(split_manifest), Path(ids_path), Path(data_dir)
    sdf_cache, unihan, out_dir = Path(sdf_cache), Path(unihan), Path(out_dir)
    table_path = data_dir / TABLE_NAME
    cache_data, cache_meta = cache_paths(sdf_cache)
    for label, path in (("split manifest", split_manifest), ("G0 table", table_path),
                        ("SDF data", cache_data), ("SDF metadata", cache_meta),
                        ("IDS source", ids_path), ("Unihan pickle", unihan)):
        _require_source(label, path)

    split_info = _read_json(split_manifest)
    if "split_sha256" not in split_info:
        raise ValueError("split manifest has no split_sha256")
    dataset = FlowDataset(
        data_dir, sdf_cache, mode="unconditional", split_manifest=split_manifest, ids_path=ids_path,
        script_mode="filter-traditional", stroke_mode="none", unihan_path=unihan,
    )
    if split_info["split_sha256"] != dataset.split_sha256:
        raise ValueError("G0 table does not match the split manifest")

    cache = SDFCacheReader(sdf_cache)
    cache_codepoints = [int(cp) for cp in cache.metadata["codepoints"]]
    records = _read_table(table_path)
    by_codepoint = {record["codepoint"]: record for record in records}

    population = [int(cp) for cp in dataset.population["codepoints"]]
    train_records = []
    for codepoint, index in zip(population, dataset._indices.tolist(), strict=True):
        record = by_codepoint.get(codepoint)
        if record is None or record["split"] != "train" or record["glyph_cache_idx"] != index:
            raise ValueError(f"training row U+{codepoint:04X} is not aligned with the frozen population")
        train_records.append(record)

    validation_records: dict[str, list[dict[str, Any]]] = {split: [] for split in VALIDATION_SPLITS}
    uncached: Counter[str] = Counter()
    for record in records:
        split = record["split"]
        if split not in validation_records:
            continue
        if record["glyph_cache_idx"] is None:
            uncached[split] += 1
        else:
            validation_records[split].append(record)
    for split in VALIDATION_SPLITS:
        if not validation_records[split]:
            raise ValueError(f"no cache-backed {split} rows")
        validation_records[split].sort(key=lambda record: record["codepoint"])
    for record in [*train_records, *validation_records["val_in"], *validation_records["val_ood"]]:
        _check_record(record, cache_codepoints)

    train_clusters = {record["variant_cluster_id"] for record in train_records}
    val_clusters = {split: {record["variant_cluster_id"] for record in validation_records[split]}
                    for split in VALIDATION_SPLITS}
    if train_clusters & (val_clusters["val_in"] | val_clusters["val_ood"]):
        raise ValueError("training and validation variant clusters are not disjoint")
    if val_clusters["val_in"] & val_clusters["val_ood"]:
        raise ValueError("val_in and val_ood share a variant cluster")

    loaded = load_ids(ids_path)
    if not loaded:
        raise ValueError(f"IDS source has no usable rows: {ids_path}")
    accepted, skipped_by_codepoint, skipped_unkeyed = _scan_ids(ids_path)
    if accepted != sum(len(trees) for trees in loaded.values()):
        raise RuntimeError("row accounting disagrees with load_ids")
    skipped_rows = sum(skipped_by_codepoint.values()) + skipped_unkeyed

    def entry(record: dict[str, Any]) -> _Entry:
        codepoint = record["codepoint"]
        trees = loaded.get(codepoint, [])
        labels = project_alternatives(trees) if trees else ()
        status = _status(codepoint, labels, malformed=codepoint in skipped_by_codepoint)
        index = record["glyph_cache_idx"]
        return _Entry(
            split=record["split"], codepoint=codepoint, cluster=record["variant_cluster_id"],
            cache_index=index, status=status, labels=labels,
            ink_fraction=_ink_fraction(cache, index),
        )

    train = [entry(record) for record in train_records]
    val_in = [entry(record) for record in validation_records["val_in"]]
    val_ood = [entry(record) for record in validation_records["val_ood"]]
    validation = [*val_in, *val_ood]
    # The representative is the lowest codepoint per cluster, chosen before any filtering.
    lowest: dict[int, int] = {}
    for item in sorted(validation, key=lambda item: item.codepoint):
        lowest.setdefault(item.cluster, item.codepoint)
    for item in validation:
        item.representative = lowest[item.cluster] == item.codepoint

    vocab = _vocabulary(train)
    support = vocab["support"]
    training_labels = {label for item in train for label in item.labels}
    queries = _queries(validation, support, training_labels)
    rows = [item.row() for item in [*train, *validation]]

    queries_by_split = {split: [q for q in queries if q["split"] == split] for split in VALIDATION_SPLITS}
    val_entries = {"val_in": val_in, "val_ood": val_ood}
    validation_summary = {
        split: _validation_summary(val_entries[split], queries_by_split[split], uncached[split])
        for split in VALIDATION_SPLITS
    }
    train_status = _status_counts(train)
    training_summary = {
        "training_glyphs": len(train),
        "training_clusters": len(train_clusters),
        "status": train_status,
        "unique_composite": train_status["composite"],
        "unique_atomic": train_status["atomic"],
        "multiple_labels": train_status["ambiguous"],
        "roots_including_atom": len(vocab["operators"]),
        "child_strings": len(vocab["children"]),
        "children_support_ge_5": sum(count >= FAMILIAR_MIN_SUPPORT for count in support.values()),
        "skipped_ids_rows": skipped_rows,
        "operator_position_pairs": len(vocab["query_table"]),
    }
    sources = {
        "g0_table_sha256": dataset.split_sha256,
        "chise_ids_sha256": sha256_file(ids_path),
    }
    checks = _checks(training_summary, validation_summary, sources)

    negatives_p = [value for query in queries for value in query["p_negatives"].values()]
    negatives_f = [query["f_negative"] for query in queries if query["group"] == "F"]
    audit = {
        "objective_version": OBJECTIVE_VERSION,
        "expected": {"sources": EXPECTED_SOURCES, "training": EXPECTED_TRAINING,
                     "validation": EXPECTED_VALIDATION},
        "observed": {
            "training": training_summary,
            "validation": validation_summary,
            "ids": {
                "rows_accepted": accepted,
                "rows_skipped": skipped_rows,
                "skipped_unkeyed": skipped_unkeyed,
                "skipped_codepoints_in_population": [
                    f"U+{cp:04X}"
                    for cp in sorted(set(skipped_by_codepoint) & {entry.codepoint for entry in train + validation})
                ],
            },
            "negatives": {
                "p_prompts": len(negatives_p),
                "p_negatives_found": sum(value is not None for value in negatives_p),
                "p_negatives_null": sum(value is None for value in negatives_p),
                "f_queries": len(negatives_f),
                "f_negatives_found": sum(value is not None for value in negatives_f),
                "f_negatives_null": sum(value is None for value in negatives_f),
            },
            "queries_with_root_unseen_in_training": sum(
                query["label"][0] not in vocab["arity"] for query in queries
            ),
        },
        "checks": checks,
    }
    passed = sum(check["pass"] for check in checks)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    vocab_path = out_dir / "vocab.json"
    _write_json(vocab_path, vocab)
    queries_path = out_dir / "queries.jsonl"
    queries_path.write_text(
        "".join(json.dumps(query, ensure_ascii=False, allow_nan=False) + "\n" for query in queries),
        encoding="utf-8",
    )
    audit_path = out_dir / "audit.json"
    _write_json(audit_path, audit)
    counts = {
        "training_glyphs": len(train),
        "validation_images": {split: len(val_entries[split]) for split in VALIDATION_SPLITS},
        "queries": len(queries),
        "operators": len(vocab["operators"]),
        "children": len(vocab["children"]),
        "query_table": len(vocab["query_table"]),
    }
    manifest = {
        "objective_version": OBJECTIVE_VERSION,
        "seed": int(seed),
        "split_sha256": dataset.split_sha256,
        "sources": {
            **sources,
            "split_manifest_sha256": sha256_file(split_manifest),
            "ids_source_name": ids_path.name,
            "flow_inputs_sha256": dataset.population["files_sha256"],
        },
        "source_paths": {
            "split_manifest": str(split_manifest), "ids": str(ids_path), "data_dir": str(data_dir),
            "sdf_cache": str(sdf_cache), "unihan": str(unihan),
        },
        "files": {
            name: sha256_file(out_dir / name) for name in REQUIRED_OUTPUTS
        },
        "counts": counts,
        "checks": {"passed": passed, "failed": len(checks) - passed},
    }
    _write_json(out_dir / "manifest.json", manifest)
    return {
        "manifest": str(out_dir / "manifest.json"),
        "out_dir": str(out_dir),
        "counts": counts,
        "status": training_summary["status"],
        "checks": {"passed": passed, "failed": len(checks) - passed},
    }


def load_structural_data(manifest_path: Path) -> StructuralData:
    """Load the structural outputs after verifying each file against ``manifest.json``."""
    manifest_path = Path(manifest_path)
    directory = manifest_path.parent
    manifest = _read_json(manifest_path)
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(REQUIRED_OUTPUTS):
        raise ValueError("manifest must hash exactly the structural outputs")
    for name in REQUIRED_OUTPUTS:
        path = directory / name
        if not path.is_file() or sha256_file(path) != files[name]:
            raise ValueError(f"{name} does not match {manifest_path.name}")
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = [json.loads(line)
               for line in (directory / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    vocab = _read_json(directory / "vocab.json")
    return StructuralData(
        root=directory,
        manifest=manifest,
        rows=rows,
        vocab=vocab,
        queries=queries,
        operator_index={name: index for index, name in enumerate(vocab["operators"])},
        child_index={child: index for index, child in enumerate(vocab["children"])},
        query_index={(root, int(position)): index for index, (root, position) in enumerate(vocab["query_table"])},
    )


__all__ = [
    "ATOM", "EXPECTED_TRAINING", "EXPECTED_VALIDATION", "FAMILIAR_MIN_SUPPORT", "StructuralData",
    "build_structural_data", "load_structural_data", "project_alternatives",
]
