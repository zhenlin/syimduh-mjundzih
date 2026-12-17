"""Offline checks for the structural sample audit (v3c, WP 3 / SR-2).

Every sample, label, mask and checkpoint here is invented or seeded. A stub reader with a
closed-form response stands in for the trained network, and the archived digests are replaced
by digests of the invented files. No test reads the GPU host's data or downloads weights.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sdmd.eval import structural as S
from sdmd.flow_data import sha256_file
from sdmd.glyph.sdf import mask_to_sdf
from sdmd.model.structural_loss import PartialEvent
from sdmd.model.structural_reader import ReaderOutput
from sdmd.structural_data import StructuralData
from tools import audit_structural_samples as audit
from tools import compare_structural as cs

OPERATORS = ["ATOM", "⿰", "⿱"]
ARITY = {"ATOM": 0, "⿰": 2, "⿱": 2}
QUERY_TABLE = [["⿰", 0], ["⿰", 1], ["⿱", 0], ["⿱", 1]]
CHILDREN = ["A", "B", "C", "D"]
SUPPORT_BY_ROLE = {
    "⿰": {"0": {"A": 7, "B": 5, "C": 1}, "1": {"B": 9, "C": 2, "D": 2}},
    "⿱": {"0": {"A": 4, "B": 1, "D": 4}, "1": {"A": 3, "C": 3}},
}
EXPECTED_TEXTS = ["⿰A*", "⿰B*", "⿰*B", "⿰*C", "⿱A*", "⿱D*", "⿱*A", "⿱*C"]
LEFT_MASK = np.zeros((128, 128), dtype=bool)
LEFT_MASK[20:100, 10:52] = True
RIGHT_MASK = np.zeros((128, 128), dtype=bool)
RIGHT_MASK[20:100, 76:118] = True
TOP_MASK = np.zeros((128, 128), dtype=bool)
TOP_MASK[10:52, 20:100] = True
BOTTOM_MASK = np.zeros((128, 128), dtype=bool)
BOTTOM_MASK[76:118, 20:100] = True
#: Two clean binary F glyphs (⿰ and ⿱) keyed by cache index.
GLYPHS = {0: LEFT_MASK | RIGHT_MASK, 1: TOP_MASK | BOTTOM_MASK}


def make_data(rows=(), queries=(), *, children=tuple(CHILDREN), support_by_role=SUPPORT_BY_ROLE):
    vocab = {
        "operators": OPERATORS,
        "arity": ARITY,
        "query_table": QUERY_TABLE,
        "children": list(children),
        "support": {child: 1 for child in children},
        "support_by_role": support_by_role,
        "modal_root": "⿰",
        "modal_child": {},
    }
    return StructuralData(
        root=Path("."),
        manifest={"objective_version": "v3c-1", "sources": {"flow_inputs_sha256": {}}},
        rows=list(rows),
        vocab=vocab,
        queries=list(queries),
        operator_index={op: i for i, op in enumerate(OPERATORS)},
        child_index={child: i for i, child in enumerate(children)},
        query_index={(root, position): i for i, (root, position) in enumerate(QUERY_TABLE)},
    )


def f_row(codepoint, cache_index, root, children, split="val_in"):
    return {
        "split": split, "codepoint": codepoint, "cluster": codepoint, "cache_index": cache_index,
        "status": "composite", "alternatives": [[root, list(children)]], "ink_fraction": 0.3,
        "representative": True,
    }


def f_query(codepoint, root, children, split="val_in"):
    return {
        "split": split, "codepoint": codepoint, "cluster": codepoint, "group": "F",
        "label": [root, list(children)], "child_support": [1, 1], "p_prompts": [],
        "p_negatives": {}, "f_negative": None,
    }


def stress_data(children=tuple(CHILDREN)):
    rows = [f_row(0x4E01, 0, "⿰", ("A", "B")), f_row(0x4E02, 1, "⿱", ("C", "D"))]
    queries = [f_query(0x4E01, "⿰", ("A", "B")), f_query(0x4E02, "⿱", ("C", "D"))]
    return make_data(rows, queries, children=children)


def lookup(indices):
    """Binary glyphs as clamped SDFs: ink is positive."""
    array = np.stack([np.where(GLYPHS[int(i)], 1.0, -1.0) for i in indices])
    return array[:, None].astype(np.float32)


class StubReader(nn.Module):
    """Deterministic reader: root from left-right and top-bottom ink balance; children from ink share."""

    def __init__(self, data: StructuralData):
        super().__init__()
        self.operators = tuple(data.vocab["operators"])
        self.arity_by_root_index = tuple(int(data.vocab["arity"][op]) for op in self.operators)
        self.query_table = tuple((data.operator_index[r], int(p)) for r, p in data.vocab["query_table"])
        self.query_index = {key: i for i, key in enumerate(self.query_table)}
        self.num_children = len(data.vocab["children"])

    def forward(self, sdf, *, return_attention=False):
        ink = (sdf[:, 0] > 0).float()
        left = ink[:, :, :64].mean(dim=(1, 2))
        right = ink[:, :, 64:].mean(dim=(1, 2))
        top = ink[:, :64].mean(dim=(1, 2))
        bottom = ink[:, 64:].mean(dim=(1, 2))
        share = ink.mean(dim=(1, 2))
        batch = sdf.shape[0]
        root = torch.zeros(batch, len(self.operators))
        root[:, 1] = 4.0 * (left - right)
        root[:, 2] = 4.0 * (top - bottom)
        child = torch.zeros(batch, len(self.query_table), self.num_children)
        for c in range(self.num_children):
            child[:, :, c] = (c - 1.5) * 6.0 * share[:, None] + 0.05 * c
        return ReaderOutput(root_logits=root.float(), child_logits=child.float(), attention=None)


# ---------------------------------------------------------------------------------------------
# Invented sample directories
# ---------------------------------------------------------------------------------------------


def _rect_mask(x0, x1, y0, y1):
    mask = np.zeros((128, 128), dtype=bool)
    mask[y0 // 4 : y1 // 4, x0 // 4 : x1 // 4] = True
    return mask


def build_sample_dir(directory: Path, *, count: int = 13):
    """Invented samples: ten valid rectangles, an undecodable sample, a render error and a blank."""
    directory.mkdir(parents=True)
    entries, summaries, raws = [], [], []
    for index in range(count):
        svg_name = f"sample_{index:04d}.svg"
        if index == 10:
            entry = {"index": index, "blank": False, "valid": False, "svg": None,
                     "error": "decode failed", "target_strokes": 5}
            mask = np.zeros((128, 128), dtype=bool)
        elif index == 11:
            (directory / svg_name).write_text("<svg></svg>", encoding="utf-8")
            entry = {"index": index, "blank": False, "valid": True, "svg": svg_name, "error": None,
                     "target_strokes": 6}
            mask = np.zeros((128, 128), dtype=bool)
        elif index == 12:
            (directory / svg_name).write_text(
                '<svg viewBox="0 0 512 512"><path d="M 0 0 Z" fill-rule="evenodd"/></svg>', encoding="utf-8")
            entry = {"index": index, "blank": False, "valid": True, "svg": svg_name, "error": None,
                     "target_strokes": 7}
            mask = np.zeros((128, 128), dtype=bool)
        else:
            x0, x1, y0, y1 = 40 + 6 * index, 180 + 9 * index, 90, 420 - 2 * index
            (directory / svg_name).write_text(
                f'<svg viewBox="0 0 512 512"><path d="M {x0} {y0} L {x1} {y0} L {x1} {y1} L {x0} {y1} Z" '
                'fill="#111111" fill-rule="evenodd"/></svg>', encoding="utf-8")
            entry = {"index": index, "blank": False, "valid": True, "svg": svg_name, "error": None,
                     "target_strokes": 4 + index % 5}
            mask = _rect_mask(x0, x1, y0, y1)
        entries.append(entry)
        raws.append(np.where(mask, 1.0, -1.0).astype(np.float32))
        summaries.append({
            "index": index, "svg": entry["svg"], "well_formed": True, "readable": False, "inventive": True,
            "novelty": {"max_iou": 0.1 + 0.01 * index, "nearest_codepoint": 0x4E00 + index,
                        "nearest_char": chr(0x4E00 + index), "nearest_split": "train",
                        "nearest_script": "traditional", "is_novel": True, "is_unique": True},
        })
    sampling = {"checkpoint": "invented", "samples": {"count": count, "png": "samples.png",
                                                       "raw_sdf": "samples_sdf.pt", "samples": entries}}
    (directory / "sampling.json").write_text(json.dumps(sampling, ensure_ascii=False), encoding="utf-8")
    (directory / "eval_summary.json").write_text(json.dumps({"samples": summaries}, ensure_ascii=False),
                                                 encoding="utf-8")
    torch.save(torch.from_numpy(np.stack(raws)[:, None]), directory / "samples_sdf.pt")
    return sha256_file(directory / "sampling.json"), sha256_file(directory / "samples_sdf.pt")


def write_selection(path: Path, **overrides) -> Path:
    payload = {
        "objective_version": "v3c-1",
        "gate_outcome": "pass",
        "status": "gate_pass",
        "selected_arm": "A",
        "selected_init": "dino",
        "selected_objective": "full",
        "data_manifest_sha256": overrides.pop("data_manifest_sha256", "d" * 64),
        "row_order_sha256": overrides.pop("row_order_sha256", "r" * 64),
        "selected_checkpoint": {"path": "sr-a/best.pt", "sha256": overrides.pop("checkpoint_sha256", ""),
                                "epoch": 24},
    }
    payload.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """A complete invented run: data manifest, checkpoint, selection and a sample directory."""
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    data = stress_data()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    manifest = data_dir / "manifest.json"
    manifest.write_text('{"invented": true}\n', encoding="utf-8")
    checkpoint = tmp_path / "runs" / "sr-a" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"invented checkpoint bytes")
    samples = tmp_path / "samples"
    sampling_sha, raw_sha = build_sample_dir(samples)
    selection = write_selection(
        tmp_path / "runs" / "sr-compare" / "selection.json",
        data_manifest_sha256=sha256_file(manifest),
        row_order_sha256=cs.row_order_sha256(data),
        checkpoint_sha256=sha256_file(checkpoint),
    )
    monkeypatch.setattr(audit, "ARCHIVED_SAMPLING_SHA256", sampling_sha)
    monkeypatch.setattr(audit, "ARCHIVED_RAW_SHA256", raw_sha)
    monkeypatch.setattr(audit, "load_structural_data", lambda path: data)
    monkeypatch.setattr(cs, "check_sdf_cache", lambda prefix, data: None)
    monkeypatch.setattr(cs, "make_sdf_lookup", lambda cache: lookup)
    monkeypatch.setattr(audit, "load_reader", lambda data, selected, **kwargs: (StubReader(data), 24))
    return SimpleNamespace(
        data=data, manifest=manifest, checkpoint=checkpoint, samples=samples, selection=selection,
        tmp=tmp_path, sampling_sha=sampling_sha, raw_sha=raw_sha,
    )


def make_args(pipeline, out_dir: Path, **overrides) -> argparse.Namespace:
    values = dict(
        data=pipeline.manifest, selection=pipeline.selection, samples=pipeline.samples,
        device="cpu", seed=20261212, batch_size=4, sdf_cache=Path("unused"),
        mmah_dictionary=pipeline.tmp / "absent_dictionary.jsonl",
        mmah_graphics=pipeline.tmp / "absent_graphics.jsonl", out_dir=out_dir,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------


def test_prompts_are_the_two_most_frequent_children_per_role_with_vocabulary_ties():
    frozen = audit.build_prompts(make_data())
    assert [prompt["text"] for prompt in frozen["prompts"]] == EXPECTED_TEXTS
    left, right, top, bottom = (frozen["prompts"][i] for i in (0, 2, 4, 6))
    assert (left["support"], right["support"], top["support"], bottom["support"]) == (7, 9, 4, 3)
    # Right: C and D tie at 2, so C (earlier in vocabulary order) comes first.
    assert frozen["prompts"][3]["child"] == "C"
    # Top: A and D tie at 4, so A comes first.
    assert top["child"] == "A" and frozen["prompts"][5]["child"] == "D"
    assert frozen["tie_policy"] == audit.TIE_POLICY
    assert len(frozen["prompt_sha256"]) == 64


def test_prompt_hash_and_literals_are_fixed_before_any_sample_is_read():
    parameters = inspect.signature(audit.build_prompts).parameters
    assert set(parameters) == {"data", "data_manifest_sha256"}
    first = audit.build_prompts(make_data())
    second = audit.build_prompts(make_data())
    assert first["prompt_sha256"] == second["prompt_sha256"]
    assert first["prompts"][2]["literal"] == {"root": "⿰", "children": [None, "B"]}
    assert first["prompts"][0]["literal"] == {"root": "⿰", "children": ["A", None]}
    assert first["prompts"][0]["text"] == "⿰A*"


def test_prompt_events_specify_exactly_one_position_and_never_the_wildcard():
    data = make_data()
    for prompt in audit.build_prompts(data)["prompts"]:
        event = audit.prompt_event(data, prompt)
        assert isinstance(event, PartialEvent)
        specified = [position for position, child in enumerate(event.children) if child is not None]
        assert specified == [prompt["position"]]
        assert event.children[prompt["position"]] == data.child_index[prompt["child"]]


def test_prompts_need_two_children_per_role():
    thin = {"⿰": {"0": {"A": 3}, "1": {"B": 3, "C": 1}}, "⿱": {"0": {"A": 2, "B": 1}, "1": {"A": 1, "B": 1}}}
    with pytest.raises(audit.AuditError, match="fewer than"):
        audit.build_prompts(make_data(support_by_role=thin))


# ---------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------


def test_sampling_digest_mismatch_is_refused(pipeline):
    with pytest.raises(audit.AuditError, match="archived digest"):
        audit.load_samples(pipeline.samples, sampling_sha256="0" * 64, raw_sha256=pipeline.raw_sha)


def test_raw_tensor_digest_mismatch_is_refused(pipeline):
    with pytest.raises(audit.AuditError, match="raw SDF tensor"):
        audit.load_samples(pipeline.samples, sampling_sha256=pipeline.sampling_sha, raw_sha256="0" * 64)


@pytest.mark.parametrize("override", [
    {"gate_outcome": "fail"},
    {"gate_outcome": None},
    {"gate_outcome": "unmeasured"},
])
def test_gate_that_did_not_pass_is_refused(pipeline, override):
    selection = json.loads(pipeline.selection.read_text(encoding="utf-8"))
    selection.update(override)
    pipeline.selection.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(audit.AuditError, match="G-SR"):
        audit.load_selection(pipeline.selection, data_sha256=sha256_file(pipeline.manifest),
                             row_sha256=cs.row_order_sha256(pipeline.data))


def test_selection_refuses_other_data_row_order_and_checkpoint_bytes(pipeline):
    data_sha = sha256_file(pipeline.manifest)
    row_sha = cs.row_order_sha256(pipeline.data)
    with pytest.raises(audit.AuditError, match="data manifest"):
        audit.load_selection(pipeline.selection, data_sha256="f" * 64, row_sha256=row_sha)
    with pytest.raises(audit.AuditError, match="row order"):
        audit.load_selection(pipeline.selection, data_sha256=data_sha, row_sha256="f" * 64)
    pipeline.checkpoint.write_bytes(b"altered bytes")
    with pytest.raises(audit.AuditError, match="SHA-256"):
        audit.load_selection(pipeline.selection, data_sha256=data_sha, row_sha256=row_sha)


@pytest.mark.parametrize("path", ["/absolute/best.pt", "../escape/best.pt", ""])
def test_checkpoint_path_must_be_run_relative(pipeline, path):
    selection = json.loads(pipeline.selection.read_text(encoding="utf-8"))
    selection["selected_checkpoint"]["path"] = path
    pipeline.selection.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(audit.AuditError, match="run-relative"):
        audit.load_selection(pipeline.selection, data_sha256=sha256_file(pipeline.manifest),
                             row_sha256=cs.row_order_sha256(pipeline.data))


def test_selection_resolves_checkpoint_from_the_runs_directory(pipeline):
    selected = audit.load_selection(pipeline.selection, data_sha256=sha256_file(pipeline.manifest),
                                    row_sha256=cs.row_order_sha256(pipeline.data))
    assert selected.path == pipeline.tmp / "runs" / "sr-a" / "best.pt"
    assert selected.sha256 == sha256_file(pipeline.checkpoint)
    assert (selected.arm, selected.init, selected.objective) == ("A", "dino", "full")


def test_selection_without_a_checkpoint_is_refused(pipeline):
    selection = json.loads(pipeline.selection.read_text(encoding="utf-8"))
    selection["selected_checkpoint"] = None
    pipeline.selection.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(audit.AuditError, match="no selected checkpoint"):
        audit.load_selection(pipeline.selection, data_sha256=sha256_file(pipeline.manifest),
                             row_sha256=cs.row_order_sha256(pipeline.data))


# ---------------------------------------------------------------------------------------------
# Alignment and rendering
# ---------------------------------------------------------------------------------------------


def test_eval_summary_misalignment_is_refused(pipeline):
    summary_path = pipeline.samples / "eval_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["samples"][3]["index"] = 4
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(audit.AuditError, match="not aligned"):
        audit.load_samples(pipeline.samples, sampling_sha256=pipeline.sampling_sha, raw_sha256=pipeline.raw_sha)


def test_sampling_index_misalignment_is_refused(tmp_path):
    directory = tmp_path / "samples"
    sampling_sha, raw_sha = build_sample_dir(directory, count=3)
    payload = json.loads((directory / "sampling.json").read_text(encoding="utf-8"))
    payload["samples"]["samples"][1]["index"] = 2
    (directory / "sampling.json").write_text(json.dumps(payload), encoding="utf-8")
    new_sha = sha256_file(directory / "sampling.json")
    with pytest.raises(audit.AuditError, match="carries index"):
        audit.load_samples(directory, sampling_sha256=new_sha, raw_sha256=raw_sha)
    assert sampling_sha != new_sha


def test_render_statuses_are_logged_per_index(pipeline):
    samples = audit.load_samples(pipeline.samples, sampling_sha256=pipeline.sampling_sha,
                                 raw_sha256=pipeline.raw_sha)
    rendered = audit.render_samples(samples)
    assert [item.index for item in rendered] == list(range(13))
    statuses = [item.status for item in rendered]
    assert statuses == ["scored"] * 10 + ["invalid", "render_error", "blank"]
    assert rendered[11].error and "SVG" in rendered[11].error
    assert rendered[0].sdf.shape == (128, 128)


def test_svg_and_raw_scores_follow_the_index(pipeline):
    samples = audit.load_samples(pipeline.samples, sampling_sha256=pipeline.sampling_sha,
                                 raw_sha256=pipeline.raw_sha)
    rendered = audit.render_samples(samples)
    reader = StubReader(pipeline.data)
    events = [audit.prompt_event(pipeline.data, prompt)
              for prompt in audit.build_prompts(pipeline.data)["prompts"]]
    scored, svg_map, raw_map, predictions = audit._scored_maps(
        rendered, events, data=pipeline.data, reader=reader, raw=samples.raw,
        device=torch.device("cpu"), batch_size=3)
    assert scored == list(range(10))
    for index in scored:
        expected_svg, _ = audit.score_images(reader, pipeline.data, rendered[index].sdf[None, None], events,
                                             device=torch.device("cpu"), batch_size=1)
        expected_raw, _ = audit.score_images(reader, pipeline.data, samples.raw[index][None, None], events,
                                             device=torch.device("cpu"), batch_size=1)
        for p in range(len(events)):
            assert svg_map[p][index] == pytest.approx(expected_svg[0, p])
            assert raw_map[p][index] == pytest.approx(expected_raw[0, p])
        assert predictions[index]["root"] in OPERATORS
    assert set(predictions) == set(scored)


def test_predictions_are_probabilities_and_scores_are_log_probabilities(pipeline):
    reader = StubReader(pipeline.data)
    events = [audit.prompt_event(pipeline.data, prompt)
              for prompt in audit.build_prompts(pipeline.data)["prompts"]]
    images = np.stack([lookup([0]), lookup([1])])[:, 0]
    scores, predictions = audit.score_images(reader, pipeline.data, images, events,
                                             device=torch.device("cpu"), batch_size=2)
    assert scores.shape == (2, len(events))
    assert np.all(scores <= 0.0) and np.all(np.isfinite(scores))
    for prediction in predictions:
        assert 0.0 < prediction["root_probability"] <= 1.0
        assert len(prediction["children"]) == ARITY[prediction["root"]]
        for child in prediction["children"]:
            assert 0.0 < child["probability"] <= 1.0


def test_reader_mode_is_restored_after_scoring(pipeline):
    reader = StubReader(pipeline.data)
    reader.train()
    events = [audit.prompt_event(pipeline.data, audit.build_prompts(pipeline.data)["prompts"][0])]
    audit.score_images(reader, pipeline.data, lookup([0]), events, device=torch.device("cpu"), batch_size=1)
    assert reader.training


# ---------------------------------------------------------------------------------------------
# Ranking and seeded lists
# ---------------------------------------------------------------------------------------------


def test_rank_order_breaks_exact_ties_by_draw_index():
    assert audit.rank_order({5: -1.0, 2: -1.0, 9: -0.5}, [5, 2, 9]) == [9, 2, 5]
    assert audit.rank_order({3: -0.25, 1: -0.25}, [3, 1]) == [1, 3]


def test_top_eight_and_seeded_random_draws_with_flagged_duplicates():
    svg = {index: float(index) for index in range(12)}
    raw = {index: float(index) for index in range(12)}
    built = audit.build_lists("left-1", svg, raw, seed=20261212)
    assert [item["index"] for item in built["top"]] == [11, 10, 9, 8, 7, 6, 5, 4]
    assert [item["rank"] for item in built["top"]] == list(range(1, 9))
    assert len(built["random"]) == 8
    counts = Counter(item["index"] for item in built["random"])
    flagged = sum(1 for item in built["random"] if item["duplicate_in_random"])
    assert flagged == sum(count for count in counts.values() if count > 1)
    for item in built["random"]:
        assert item["also_in_top"] == (item["index"] in {11, 10, 9, 8, 7, 6, 5, 4})


def test_seeded_random_lists_repeat_for_a_seed_and_change_with_it():
    svg = {index: float(index) for index in range(12)}
    first = audit.build_lists("right-2", svg, svg, seed=7)
    again = audit.build_lists("right-2", svg, svg, seed=7)
    other = audit.build_lists("right-2", svg, svg, seed=8)
    assert [item["index"] for item in first["random"]] == [item["index"] for item in again["random"]]
    assert [item["index"] for item in first["random"]] != [item["index"] for item in other["random"]]


def test_raw_and_rerendered_rank_shift_beyond_threshold_is_unstable():
    svg = {index: float(index) for index in range(12)}
    raw = {index: float(-index) for index in range(12)}
    built = audit.build_lists("bottom-1", svg, raw, seed=1)
    assert any(item["unstable"] for item in built["top"])
    stable = audit.build_lists("bottom-1", svg, svg, seed=1)
    assert not any(item["unstable"] for item in stable["top"])


def test_empty_eligibility_gives_empty_lists_and_an_honest_blind_section():
    built = audit.build_lists("top-1", {}, {}, seed=1)
    assert built["top"] == [] and built["random"] == [] and built["eligible"] == 0
    page = audit.render_blind([{"prompt_id": "top-1", "text": "⿱A*"}], {"top-1": []}, [])
    assert "No eligible candidates" in page


def test_blind_order_is_seeded_and_contains_all_sixteen_items():
    svg = {index: float(index) for index in range(12)}
    built = audit.build_lists("left-2", svg, svg, seed=3)
    slots = audit.blind_slots("left-2", built, seed=3)
    assert len(slots) == 16
    assert sorted((item["membership"], item["index"]) for item in slots) == sorted(
        [("top", item["index"]) for item in built["top"]] +
        [("random", item["index"]) for item in built["random"]])
    again = audit.blind_slots("left-2", built, seed=3)
    assert [item["membership"] + str(item["index"]) for item in slots] == \
        [item["membership"] + str(item["index"]) for item in again]


# ---------------------------------------------------------------------------------------------
# Stress test
# ---------------------------------------------------------------------------------------------


def test_tile_permutation_is_seeded_non_identity_and_keeps_ink():
    permutation = audit.tile_permutation(20261212)
    assert sorted(permutation) == list(range(16))
    assert permutation != list(range(16))
    assert audit.tile_permutation(20261212) == permutation
    permuted = audit.permute_tiles(GLYPHS[0], permutation)
    assert permuted.sum() == GLYPHS[0].sum()
    assert np.array_equal(audit.permute_tiles(GLYPHS[0], list(range(16))), GLYPHS[0])


def test_central_erasure_removes_four_centre_columns():
    erased, start = audit.central_erasure(np.ones((128, 128), dtype=bool))
    assert start == 62
    assert not erased[:, 62:66].any()
    assert erased[:, :62].all() and erased[:, 66:].all()


def test_control_and_altered_masks_share_one_preprocessing(monkeypatch):
    data = stress_data()
    reader = StubReader(data)
    calls = []
    original = audit.binary_to_sdf

    def spy(mask):
        calls.append(np.asarray(mask).copy())
        return original(mask)

    monkeypatch.setattr(audit, "binary_to_sdf", spy)
    result = audit.run_stress(reader, data, lookup, None, seed=20261212, device=torch.device("cpu"),
                              batch_size=6)
    assert result["status"] == "measured" and result["examples"] == 2
    assert len(calls) == 2 * 3
    assert all(call.dtype == bool and call.shape == (128, 128) for call in calls)
    control = original(GLYPHS[0])
    np.testing.assert_array_equal(control, mask_to_sdf(S.expand_mask_4x(GLYPHS[0])))
    np.testing.assert_array_equal(original(audit.permute_tiles(GLYPHS[0], list(range(16)))), control)


def test_stress_is_reproducible_and_tie_and_median_summaries_are_consistent():
    data = stress_data()
    reader = StubReader(data)
    first = audit.run_stress(reader, data, lookup, None, seed=20261212, device=torch.device("cpu"), batch_size=4)
    again = audit.run_stress(reader, data, lookup, None, seed=20261212, device=torch.device("cpu"), batch_size=2)
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True)
    for position in ("0", "1"):
        summary = first["positions"][position]["tile_permutation"]
        assert summary["n"] == 2
        assert summary["ties"] + summary["decreased"] + summary["increased"] == 2
        assert summary["altered_above_median_control"] == sum(
            1 for record in first["records"] if record["scores"]["tile_permutation"][int(position)] >
            summary["median_control"])
    assert set(first["tile_permutation"]["permutation"]) == set(range(16))


def test_identical_tile_scores_count_as_ties():
    summary = audit._change_summary(np.array([0.5, 0.5, 0.2]), np.array([0.5, 0.1, 0.9]))
    assert summary["ties"] == 1 and summary["decreased"] == 1 and summary["increased"] == 1
    assert summary["median_control"] == 0.5
    assert summary["altered_above_median_control"] == 1


def test_group_erasure_is_unmeasured_without_the_mmah_files():
    data = stress_data()
    result = audit.run_stress(StubReader(data), data, lookup, None, seed=1, device=torch.device("cpu"),
                              batch_size=4)
    assert result["group_erasure"]["status"] == "unmeasured"
    assert result["examples_source"] == "all_binary_f"


def test_no_binary_f_examples_is_unmeasured_not_zero():
    data = make_data()
    result = audit.run_stress(StubReader(data), data, lookup, None, seed=1, device=torch.device("cpu"),
                              batch_size=4)
    assert result["status"] == "unmeasured" and result["examples"] == 0


MMAH_LEFT = "M 100 100 L 400 100 L 400 800 L 100 800 Z"
MMAH_RIGHT = "M 600 100 L 900 100 L 900 800 L 600 800 Z"
CJK_CHILDREN = ("丨", "口")


def _mmah_entry(decomposition, matches=((0,), (1,)), codepoint=0x4E01):
    char = chr(codepoint)
    dictionary = {"character": char, "decomposition": decomposition, "matches": [list(m) for m in matches]}
    graphics = {"character": char, "strokes": [MMAH_LEFT, MMAH_RIGHT]}
    return {char: (dictionary, graphics)}


def _cjk_data():
    rows = [f_row(0x4E01, 0, "⿰", CJK_CHILDREN)]
    queries = [f_query(0x4E01, "⿰", CJK_CHILDREN)]
    return make_data(rows, queries, children=tuple(sorted(CJK_CHILDREN)))


def _two_group_ink():
    ink = np.zeros((128, 128), dtype=bool)
    ink[14:101, 14:53] = True
    ink[14:101, 72:113] = True
    return ink


def _cjk_lookup(indices):
    return np.stack([np.where(_two_group_ink(), 1.0, -1.0) for _ in indices])[:, None].astype(np.float32)


def test_mmah_intersection_requires_matching_operator_children_and_groups():
    data = _cjk_data()
    matched, exclusions = audit._stress_candidates(data, _cjk_lookup, _mmah_entry("⿰丨口"))
    assert len(matched) == 1 and not exclusions
    assert matched[0]["labels"] is not None and set(np.unique(matched[0]["labels"])) == {0, 1, 2}
    wrong_root, root_exclusions = audit._stress_candidates(data, _cjk_lookup, _mmah_entry("⿱丨口"))
    assert wrong_root == [] and root_exclusions["operator_mismatch"] == 1
    reordered, order_exclusions = audit._stress_candidates(data, _cjk_lookup, _mmah_entry("⿰口丨"))
    assert reordered == [] and order_exclusions["child_mismatch"] == 1
    missing, missing_exclusions = audit._stress_candidates(data, _cjk_lookup, {})
    assert missing == [] and missing_exclusions["no_mmah_record"] == 1


def test_group_erasure_is_measured_with_mmah_groups_and_uses_the_sibling_as_control():
    data = _cjk_data()
    result = audit.run_stress(StubReader(data), data, _cjk_lookup, _mmah_entry("⿰丨口"), seed=5,
                              device=torch.device("cpu"), batch_size=4)
    assert result["examples_source"] == "make_me_a_hanzi_intersection"
    assert result["group_erasure"]["status"] == "measured"
    group = result["group_erasure"]["positions"]
    assert group["0"]["n"] == 1 and group["1"]["n"] == 1
    record = result["records"][0]
    assert set(record["scores"]) == {"control", "erase_group_1", "erase_group_2", "tile_permutation",
                                     "central_erasure"}


# ---------------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------------


def test_end_to_end_run_writes_every_output_and_is_reproducible(pipeline):
    out_a = pipeline.tmp / "out-a"
    result = audit.run(make_args(pipeline, out_a))
    assert result["scored"] == 10 and result["stress_status"] == "measured"
    names = sorted(path.name for path in out_a.iterdir())
    assert names == sorted(["prompts.json", "scores.jsonl", "stress.json", "audit_summary.json",
                            "blind.html", "key.html", "all.html", "review_form.html", "key.json"])
    out_b = pipeline.tmp / "out-b"
    audit.run(make_args(pipeline, out_b))
    for name in names:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_prompts_are_written_before_any_sample_is_scored(pipeline, monkeypatch):
    out = pipeline.tmp / "out"
    seen = []
    original = audit.score_images

    def spy(*args, **kwargs):
        seen.append((out / "prompts.json").is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(audit, "score_images", spy)
    audit.run(make_args(pipeline, out))
    assert seen and all(seen)
    prompts = json.loads((out / "prompts.json").read_text(encoding="utf-8"))
    assert [prompt["text"] for prompt in prompts["prompts"]] == EXPECTED_TEXTS


def test_summary_counts_and_unmeasured_human_review(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    summary = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary["human_review"] == "unmeasured"
    assert {key: summary["counts"][key] for key in summary["counts"] if key != "unstable_prompt_scores"} == {
        "samples": 13, "scored": 10, "blank": 1, "invalid": 1, "missing_svg": 0, "render_error": 1}
    assert summary["counts"]["unstable_prompt_scores"] >= 0
    assert summary["prompts"]["count"] == 8
    assert len(summary["per_prompt"]) == 8
    for row in summary["per_prompt"]:
        assert row["top_n"] == 8 and row["random_n"] == 8 and row["eligible"] == 10
    assert summary["stress"]["group_erasure"]["status"] == "unmeasured"
    assert summary["archive"]["sampling_sha256"] == pipeline.sampling_sha
    scores = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["index"] for record in scores] == list(range(13))
    assert scores[10]["status"] == "invalid" and scores[11]["status"] == "render_error"
    assert scores[12]["status"] == "blank" and scores[0]["status"] == "scored"
    assert scores[0]["archived"]["novelty"]["nearest_split"] == "train"
    assert scores[0]["target_strokes"] == 4


def test_blind_page_carries_no_rank_score_index_or_filenames(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    page = (out / "blind.html").read_text(encoding="utf-8")
    body = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", page)
    body = re.sub(r"<style>.*?</style>", "", body, flags=re.S)
    forbidden = (r"\b(rank|score|index|draw|random|top|list|sample|duplicate|nearest|novel|membership|"
                 r"prediction|probability|unstable|shift|flag|eligible)\w*", r"\.svg", r"\.png", r"\.pt\b")
    for pattern in forbidden:
        assert re.search(pattern, body, flags=re.I) is None, pattern
    assert body.count("<img") == 8 * 16
    assert "data-" not in page


def test_key_maps_every_slot_and_leaves_reviewer_columns_empty(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    key = (out / "key.html").read_text(encoding="utf-8")
    for heading in audit.REVIEW_COLUMNS:
        assert heading in key
    assert key.count("<tr>") == 8 * (1 + 16)
    assert len(re.findall(r"<td></td><td></td><td></td></tr>", key)) == 8 * 16
    assert "Index" in key and "Score (re-rendered)" in key


def test_all_html_is_unfiltered_and_shows_every_index(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    contact = (out / "all.html").read_text(encoding="utf-8")
    for index in range(13):
        assert f"index {index:04d}" in contact
    assert "render_error" in contact and "blank" in contact and "invalid" in contact


def test_mmah_absence_is_reported_as_unmeasured_in_the_stress_file(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    stress = json.loads((out / "stress.json").read_text(encoding="utf-8"))
    assert stress["group_erasure"]["status"] == "unmeasured"
    assert stress["tile_permutation"]["seed"] == 20261212
    assert stress["central_erasure"] == {"start_column": 62, "width": 4}


def test_review_form_is_blind_and_has_three_questions_per_glyph(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    page = (out / "review_form.html").read_text(encoding="utf-8")
    body = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", page)
    body = re.sub(r"<style>.*?</style>", "", body, flags=re.S)
    forbidden = (r"\b(rank|score|index|draw|random|top|list|sample|duplicate|nearest|novel|membership|"
                 r"prediction|probability|unstable|shift|flag|eligible)\w*", r"\.svg", r"\.pt\b")
    for pattern in forbidden:
        assert re.search(pattern, body, flags=re.I) is None, pattern
    assert "data-" not in page
    assert body.count("<img") == 8 * 16
    for name, _, options in audit.FORM_QUESTIONS:
        assert len(re.findall(rf'name="p\d/\d+/{name}"', body)) == 8 * 16 * len(options)
    assert len(re.findall(r'name="p\d/\d+/real_char"', body)) == 8 * 16


def test_review_key_matches_the_blind_slots(pipeline):
    out = pipeline.tmp / "out"
    audit.run(make_args(pipeline, out))
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    prompts = json.loads((out / "prompts.json").read_text(encoding="utf-8"))
    assert key["prompt_sha256"] == prompts["prompt_sha256"]
    assert [entry["form_key"] for entry in key["prompts"]] == [f"p{n}" for n in range(1, 9)]
    for entry in key["prompts"]:
        memberships = [row["membership"] for row in entry["slots"]]
        assert [row["slot"] for row in entry["slots"]] == list(range(1, 17))
        assert memberships.count("top") == 8 and memberships.count("random") == 8


def test_repeat_pool_requires_both_pinned_digests(pipeline):
    out = pipeline.tmp / "repeat"
    for overrides in ({"sampling_sha256": pipeline.sampling_sha}, {"raw_sha256": pipeline.raw_sha}):
        with pytest.raises(audit.AuditError, match="supply both"):
            audit.run(make_args(pipeline, out, **overrides))
    with pytest.raises(audit.AuditError, match="raw SDF tensor"):
        audit.run(make_args(pipeline, out, sampling_sha256=pipeline.sampling_sha, raw_sha256="0" * 64))
    with pytest.raises(argparse.ArgumentTypeError):
        audit._digest("not-a-digest")


def test_repeat_reviews_keep_prompts_but_isolate_storage_and_export(pipeline):
    original, repeat = pipeline.tmp / "original", pipeline.tmp / "repeat"
    audit.run(make_args(pipeline, original))
    folder = pipeline.tmp / "extra"
    sampling, raw = build_sample_dir(folder, count=17)
    with pytest.raises(audit.AuditError, match="sampling.json"):
        audit.run(make_args(pipeline, repeat, samples=folder))
    audit.run(make_args(pipeline, repeat, samples=folder, sampling_sha256=sampling, raw_sha256=raw))
    assert (original / "prompts.json").read_bytes() == (repeat / "prompts.json").read_bytes()
    old = json.loads((original / "key.json").read_text())
    key = json.loads((repeat / "key.json").read_text())
    assert "review_id" not in old
    summary = json.loads((repeat / "audit_summary.json").read_text())
    assert summary["review_id"] == key["review_id"]
    assert summary["blind_seed"] == audit.stable_seed(summary["seed"], "pool", sampling)
    assert summary["archive"] == {"sampling_sha256": sampling, "raw_sha256": raw}
    assert "17 draws" in summary["limitations"][0]
    page = (repeat / "review_form.html").read_text()
    meta = json.loads(re.search(r'id="form-meta">(.*?)</script>', page).group(1))
    assert meta["review_id"] == key["review_id"]
    assert re.fullmatch(r"17_[0-9a-f]{16}", meta["review_id"])
    assert meta["prompts"] == old["prompt_sha256"]
    assert "meta.review_id || meta.prompts" in page
    assert "out.review_id = meta.review_id" in page
    assert '"sr2_review_" + meta.review_id + "_answers.json"' in page
