"""Offline checks for the structural evaluation (WP 2a): metrics, baselines, bootstrap, gates and the CLI guards.

Every glyph, label and logit here is hand-written or seeded. No test downloads weights or reads
the GPU host's data. Stub readers return chosen logits, so denominators and ties can be
checked exactly.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from sdmd.eval import structural as S
from sdmd.model.structural_loss import AnywhereEvent, event_log_prob
from sdmd.model.structural_reader import ReaderOutput
from sdmd.structural_data import StructuralData
from tools import compare_structural as cs

OPERATORS = ["ATOM", "⿰", "⿱"]
ARITY = {"ATOM": 0, "⿰": 2, "⿱": 2}
QUERY_TABLE = [["⿰", 0], ["⿰", 1], ["⿱", 0], ["⿱", 1]]
CHILDREN = ["A", "B", "C"]
SUPPORT = {"A": 5, "B": 5, "C": 1}


def make_data(rows, queries, *, children=CHILDREN, support=SUPPORT, modal_child=None):
    vocab = {
        "operators": OPERATORS,
        "arity": ARITY,
        "query_table": QUERY_TABLE,
        "children": list(children),
        "support": dict(support),
        "support_by_role": {"⿰": {"0": {"A": 5}, "1": {"B": 5, "C": 1}}},
        "modal_root": "⿰",
        "modal_child": modal_child or {"⿰": {"0": "A", "1": "B"}, "⿱": {"0": "A", "1": "B"}},
    }
    return StructuralData(
        root=Path("."),
        manifest={"objective_version": "v3c-1", "sources": {"flow_inputs_sha256": {}}},
        rows=rows,
        vocab=vocab,
        queries=queries,
        operator_index={op: i for i, op in enumerate(OPERATORS)},
        child_index={child: i for i, child in enumerate(children)},
        query_index={(root, position): i for i, (root, position) in enumerate(QUERY_TABLE)},
    )


def val_row(codepoint, alternatives=(), *, split="val_in", cache=None, representative=True):
    return {
        "split": split,
        "codepoint": codepoint,
        "cluster": codepoint,
        "cache_index": codepoint if cache is None else cache,
        "status": "composite" if alternatives else "missing",
        "alternatives": [[root, list(kids)] for root, kids in alternatives],
        "ink_fraction": 0.25,
        "representative": representative,
    }


def make_query(codepoint, root, kids, group, *, split="val_in", prompts=(), negatives=None, f_negative=None):
    return {
        "split": split,
        "codepoint": codepoint,
        "cluster": codepoint,
        "group": group,
        "label": [root, list(kids)],
        "child_support": [SUPPORT.get(child, 0) for child in kids],
        "p_prompts": [
            {"prompt_id": f"U+{codepoint:04X}-{position}", "position": position, "child": child,
             "role": "left" if root == "⿰" and position == 0 else "other"}
            for position, child in prompts
        ],
        "p_negatives": negatives or {},
        "f_negative": f_negative,
    }


def toy_data():
    """Six validation representatives: P, other, F, ambiguous, unlabelled and ATOM glyphs."""
    rows = [
        val_row(1, [("⿰", ("A", "Z"))]),
        val_row(2, [("⿰", ("B", "C"))]),
        val_row(3, [("⿰", ("A", "B"))]),
        val_row(4, [("⿱", ("A", "B")), ("ATOM", ())]),
        val_row(5),
        val_row(6, [("ATOM", ())]),
    ]
    queries = [
        make_query(1, "⿰", ("A", "Z"), "P", prompts=[(0, "A")],
                   negatives={"U+0001-0": 2}),
        make_query(2, "⿰", ("B", "C"), "other"),
        make_query(3, "⿰", ("A", "B"), "F", f_negative=2),
    ]
    return make_data(rows, queries)


def toy_predictions(data, predicted, *, anywhere=None, scores=None):
    """Predictions from ``{codepoint: (root, kids)}`` with greedy query rankings."""
    rows = data.rows
    count = len(rows)
    root = np.full(count, -1, dtype=np.int64)
    children = [None] * count
    query_top = np.full((count, len(QUERY_TABLE), S.TOP_K), -1, dtype=np.int64)
    for index, row in enumerate(rows):
        if row["codepoint"] not in predicted:
            continue
        pred_root, pred_kids = predicted[row["codepoint"]]
        root[index] = data.operator_index[pred_root]
        kid_indices = tuple(-1 if child is None else data.child_index[child] for child in pred_kids)
        children[index] = kid_indices
        for query_row, (q_root, position) in enumerate(QUERY_TABLE):
            if q_root == pred_root and position < len(kid_indices):
                query_top[index, query_row, 0] = kid_indices[position]
    anywhere_top = None
    if anywhere is not None:
        anywhere_top = np.full((count, S.TOP_K), -1, dtype=np.int64)
        for index, row in enumerate(rows):
            if row["codepoint"] in anywhere:
                anywhere_top[index] = anywhere[row["codepoint"]]
    return S.Predictions("test", root, children, query_top, anywhere_top, scores)


PREDICTED = {
    1: ("⿰", ("A", "C")),  # P prompt hit (root and child A)
    2: ("⿱", ("A", "B")),  # wrong layout
    3: ("⿰", ("A", "B")),  # exact F
    4: ("⿱", ("A", "B")),  # any-alternative match
    5: ("⿰", ("A", "B")),  # unlabelled representative: scored, but has no label to match
    6: ("⿰", ("A", "B")),  # ATOM representative predicted as composite
}


def _scores(overrides=None):
    base = {
        ("P", "U+0001-0", "own"): -1.0,
        ("P", "U+0001-0", "neg"): -2.0,
        ("F", 3, "own"): -1.0,
        ("F", 3, "neg"): -1.0,
    }
    base.update(overrides or {})
    return base


def _summary(data, predictions):
    units = S.split_units(data, predictions, "val_in")
    return units, S.summarise_split(units)


def test_split_units_counts_denominators_and_matches():
    data = toy_data()
    units, summary = _summary(data, toy_predictions(data, PREDICTED, scores=_scores()))

    assert units.counts["representatives"] == 6
    assert units.counts["unique_labelled"] == 4
    assert units.counts["ambiguous"] == 1
    assert units.counts["unlabelled"] == 1
    assert units.counts["queries"] == 3
    assert units.counts["P_queries"] == 1
    assert units.counts["pairs_P"] == 1
    assert units.counts["pairs_F"] == 1

    # Layout: reps 1, 2, 3 and 6 are unique labels; 1 and 3 are correct.
    assert summary["layout"] == {"value": pytest.approx(0.5), "eligible": 4, "denominator": 4.0}
    # Exact match over the three queries: only query 3 is exact.
    assert summary["F"]["exact_all_unique"]["value"] == pytest.approx(1 / 3)
    assert summary["F"]["attainable_coverage"]["value"] == pytest.approx(2 / 3)
    # Unseen child positions: query 1 has Z, others none; unique reps have 2 positions each.
    assert summary["unseen_child_positions"] == {"value": pytest.approx(1 / 6), "eligible": 3,
                                                 "denominator": 6.0}
    # ATOM recall: the single ATOM representative is predicted as a composite.
    assert summary["atom_recall"] == {"value": 0.0, "eligible": 1, "denominator": 1.0}
    assert summary["layout_any_alternative"]["value"] == pytest.approx(1.0)
    assert summary["F"]["ambiguous_any_alternative"]["value"] == pytest.approx(1.0)


def test_p_score_and_child_only_and_role_strata_use_glyph_averages():
    data = toy_data()
    _, summary = _summary(data, toy_predictions(data, PREDICTED, scores=_scores()))
    assert summary["P"]["score"] == {"value": 1.0, "eligible": 1, "denominator": 1.0}
    assert summary["P"]["child_only"]["value"] == 1.0
    assert summary["P"]["by_role"]["left"]["value"] == 1.0
    assert summary["P"]["by_role"]["right"] == {"value": None, "eligible": 0, "denominator": 0.0}
    # Child A has same-role support 5, which falls in the 5-19 stratum.
    assert summary["P"]["by_support"]["5-19"]["value"] == 1.0
    assert summary["P"]["by_support"]["20+"] == {"value": None, "eligible": 0, "denominator": 0.0}


def test_p_root_requirement_separates_from_child_only():
    data = toy_data()
    predicted = dict(PREDICTED)
    predicted[1] = ("⿱", ("A", "C"))  # child A at position 0, but the wrong layout
    _, summary = _summary(data, toy_predictions(data, predicted, scores=_scores()))
    assert summary["P"]["score"]["value"] == 0.0
    assert summary["P"]["child_only"]["value"] == 1.0


def test_pairwise_matches_count_ties_and_unmatched_negatives():
    data = toy_data()
    predictions = toy_predictions(data, PREDICTED, scores=_scores({("P", "U+0001-0", "neg"): -1.0}))
    units, summary = _summary(data, predictions)
    # Equal scores on the P prompt and on the F pair count as half a win each.
    assert summary["P"]["pairwise"]["value"] == 0.5
    assert summary["F"]["pairwise"]["value"] == 0.5
    assert units.counts["ties_P"] == 1 and units.counts["ties_F"] == 1

    # Without a P negative the prompt is unmatched, and no pairwise value is reported.
    unmatched = dataclasses.replace(data, queries=[
        {**q, "p_negatives": {"U+0001-0": None}} if q["group"] == "P" else q
        for q in data.queries
    ])
    units_unmatched, summary_unmatched = _summary(unmatched, toy_predictions(unmatched, PREDICTED, scores=_scores()))
    assert units_unmatched.counts["unmatched_P"] == 1
    assert summary_unmatched["P"]["pairwise"] == {"value": None, "eligible": 0, "denominator": 0.0}


def test_impossible_events_are_counted_not_scored():
    data = toy_data()
    scores = _scores({("P", "U+0001-0", "own"): None})
    units, summary = _summary(data, toy_predictions(data, PREDICTED, scores=scores))
    assert units.counts["impossible_P"] == 1
    assert summary["P"]["pairwise"]["value"] is None


def test_baselines_without_scores_have_no_pairwise_or_anywhere():
    data = toy_data()
    units, summary = _summary(data, toy_predictions(data, PREDICTED))
    assert summary["P"]["pairwise"]["value"] is None
    assert summary["anywhere"]["recall_at_1"] == {"value": None, "eligible": 0, "denominator": 0.0}


def test_anywhere_recall_averages_within_glyph_then_over_glyphs():
    data = toy_data()
    # Familiar children: rep 1 {A}, rep 2 {B}, rep 3 {A, B}, rep 4 (ambiguous) {A, B}; rep 6 has none.
    anywhere = {
        1: [0, 2, 1, 2, 2],  # A at rank 1: hit@1 and hit@5 -> 1.0
        2: [0, 1, 2, 2, 2],  # B at rank 2: miss@1, hit@5 -> 0.0 and 1.0
        3: [1, 0, 2, 2, 2],  # B first, A second: @1 1/2, @5 2/2
        4: [2, 2, 2, 2, 2],  # neither in the top-5 -> 0.0
    }
    _, summary = _summary(data, toy_predictions(data, PREDICTED, anywhere=anywhere, scores=_scores()))
    assert summary["anywhere"]["recall_at_1"]["eligible"] == 4
    assert summary["anywhere"]["recall_at_1"]["value"] == pytest.approx((1.0 + 0.0 + 0.5 + 0.0) / 4)
    assert summary["anywhere"]["recall_at_5"]["value"] == pytest.approx((1.0 + 1.0 + 1.0 + 0.0) / 4)


def test_empty_groups_report_none_with_zero_count():
    data = toy_data()
    no_p = dataclasses.replace(data, queries=[q for q in data.queries if q["group"] != "P"])
    units, summary = _summary(no_p, toy_predictions(no_p, PREDICTED, scores=_scores()))
    assert summary["P"]["score"] == {"value": None, "eligible": 0, "denominator": 0.0}
    assert summary["P"]["pairwise"]["value"] is None


def test_glyph_and_pooled_aggregators_differ():
    pooled = S.Units(np.array([1.0, 0.0, 0.0]), np.array([1.0, 3.0, 0.0]), "pooled")
    glyph = S.Units(np.array([1.0, 0.0, 0.0]), np.array([1.0, 3.0, 0.0]), "glyph")
    assert S._value(pooled)["value"] == pytest.approx(0.25)
    assert S._value(glyph)["value"] == pytest.approx((1.0 + 0.0) / 2)
    assert S._value(S.Units(np.zeros(2), np.zeros(2), "glyph")) == {
        "value": None, "eligible": 0, "denominator": 0.0}


def test_selection_key_orders_score_then_f_then_earlier_epoch():
    better = {"selection_score": 0.6, "F": 0.4}
    worse_f = {"selection_score": 0.6, "F": 0.3}
    none = {"selection_score": None, "F": None}
    assert S.selection_key(better, 4) > S.selection_key(worse_f, 4)
    assert S.selection_key(better, 4) > S.selection_key(better, 8)  # earlier epoch wins the tie
    assert S.selection_key(none, 1) == (-math.inf, -math.inf, -1)


def test_mixed_supervision_rule_boundaries():
    full = {"P": 0.50, "F": 0.40}
    assert S.mixed_vs_full(full, {"P": 0.53, "F": 0.38})["retained"] == "mixed"
    assert S.mixed_vs_full(full, {"P": 0.529, "F": 0.40})["retained"] == "full"
    assert S.mixed_vs_full(full, {"P": 0.60, "F": 0.379})["retained"] == "full"
    assert S.mixed_vs_full(full, {"P": 0.60, "F": None})["outcome"] == "unmeasured"


def test_choose_selected_prefers_larger_score_and_random_on_tie():
    dino = ("B", {"selection_score": 0.5})
    rand = ("D", {"selection_score": 0.5})
    assert S.choose_selected(dino, rand)["init"] == "random"
    assert S.choose_selected(("A", {"selection_score": 0.6}), ("C", {"selection_score": 0.5}))["init"] == "dino"
    assert S.choose_selected(("A", {"selection_score": None}), ("C", {"selection_score": 0.5}))["init"] == "random"
    assert S.choose_selected(("A", {"selection_score": None}), ("C", {"selection_score": None}))["outcome"] == \
        "unmeasured"


def _gate_split(layout=0.8, p=0.6, f=0.3, pairwise=0.8, pairs=40, image_free=0.1, retrieval=0.2):
    return {
        "layout": {"value": layout, "eligible": 100},
        "P": {"value": p, "eligible": 50},
        "F": {"value": f, "eligible": 100},
        "pairwise": {"value": pairwise, "eligible": pairs},
        "image_free_P": image_free,
        "retrieval_P": retrieval,
    }


def test_gate_passes_only_when_every_check_passes():
    result = S.gate_g_sr({"val_in": _gate_split(), "val_ood": _gate_split()})
    assert result["outcome"] == "pass"
    assert {c["outcome"] for checks in result["splits"].values() for c in checks} == {"pass"}


def test_gate_fails_on_any_threshold_and_names_the_check():
    result = S.gate_g_sr({"val_in": _gate_split(layout=0.69), "val_ood": _gate_split()})
    assert result["outcome"] == "fail"
    failing = [c["check"] for c in result["splits"]["val_in"] if c["outcome"] == "fail"]
    assert failing == ["layout_accuracy"]


def test_gate_requires_p_above_both_baselines_strictly():
    result = S.gate_g_sr({"val_in": _gate_split(p=0.6, retrieval=0.6), "val_ood": _gate_split()})
    assert result["outcome"] == "fail"
    assert [c["check"] for c in result["splits"]["val_in"] if c["outcome"] == "fail"] == ["P_above_retrieval"]


def test_gate_is_unmeasured_with_too_few_paired_glyphs_or_no_eligible_rows():
    few_pairs = S.gate_g_sr({"val_in": _gate_split(pairs=29), "val_ood": _gate_split()})
    assert few_pairs["outcome"] == "unmeasured"
    empty = S.gate_g_sr({"val_in": _gate_split(), "val_ood": _gate_split(p=None)})
    assert empty["outcome"] == "unmeasured"


def test_gate_fail_outranks_unmeasured():
    result = S.gate_g_sr({"val_in": _gate_split(layout=0.1), "val_ood": _gate_split(pairs=0)})
    assert result["outcome"] == "fail"


def test_fixed_half_flag_when_retrieval_beats_reader():
    flags = S.fixed_half_flags({
        "val_in": {"position": {"value": 0.7}, "reader_position": {"value": 0.6}},
        "val_ood": {"position": {"value": 0.5}, "reader_position": {"value": 0.6}},
    })
    assert flags == ["val_in"]


def test_paired_bootstrap_is_reproducible_and_seed_dependent():
    rng = np.random.default_rng(1)
    num_a = rng.integers(0, 2, 40).astype(float)
    num_b = rng.integers(0, 2, 40).astype(float)
    den = np.ones(40)
    a = S.Units(num_a, den, "pooled")
    b = S.Units(num_b, den, "pooled")
    first = S.paired_cluster_bootstrap(a, b, draws=300, seed=20261212)
    again = S.paired_cluster_bootstrap(a, b, draws=300, seed=20261212)
    other = S.paired_cluster_bootstrap(a, b, draws=300, seed=7)
    assert first == again
    assert (first["ci_low"], first["ci_high"]) != (other["ci_low"], other["ci_high"])
    assert first["estimate"] == pytest.approx(num_b.mean() - num_a.mean())
    assert first["ci_low"] is not None and first["valid_draws"] == 300


def test_paired_bootstrap_of_identical_arms_is_zero_and_drops_empty_draws():
    units = S.Units(np.array([1.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0]), "pooled")
    result = S.paired_cluster_bootstrap(units, units, draws=50, seed=1)
    assert result["estimate"] == 0.0
    assert (result["ci_low"], result["ci_high"]) == (0.0, 0.0)
    empty = S.Units(np.zeros(3), np.zeros(3), "pooled")
    none = S.paired_cluster_bootstrap(empty, empty, draws=20, seed=1)
    assert none["estimate"] is None and none["valid_draws"] == 0 and none["ci_low"] is None


def test_movable_cut_picks_the_gap_between_two_blocks():
    ink = np.zeros((128, 128), dtype=bool)
    ink[20:100, 10:40] = True
    ink[20:100, 60:110] = True
    labels = S.movable_cut_labels(ink, allow_horizontal=False)
    assert labels is not None
    assert set(np.unique(labels)) == {1, 2}
    assert labels[50, 20] == 1 and labels[50, 80] == 2
    # Top and bottom blocks are better split horizontally when horizontal cuts are allowed.
    stacked = np.zeros((128, 128), dtype=bool)
    stacked[10:50, 30:100] = True
    stacked[80:120, 30:100] = True
    horizontal = S.movable_cut_labels(stacked, allow_horizontal=True)
    assert horizontal[30, 60] == 1 and horizontal[100, 60] == 2
    assert S.movable_cut_labels(np.zeros((128, 128), dtype=bool), allow_horizontal=True) is None


def test_expand_mask_4x_repeats_pixels():
    mask = np.zeros((128, 128), dtype=bool)
    mask[0, 0] = True
    expanded = S.expand_mask_4x(mask)
    assert expanded.shape == (512, 512)
    assert expanded[:4, :4].all() and not expanded[4:, :].any()


def test_support_bucket_and_role_helpers():
    assert [S.support_bucket(n) for n in (0, 1, 4, 5, 19, 20)] == ["0", "1-4", "1-4", "5-19", "5-19", "20+"]
    assert S.role_of("⿰", 1) == "right"
    assert S.role_of("⿱", 0) == "top"
    assert S.role_of("⿳", 0) == "other"


class StubReader(nn.Module):
    """A reader that returns fixed logits for the image identified by its first pixel."""

    def __init__(self, data, root_logits, child_logits):
        super().__init__()
        self.operators = tuple(data.vocab["operators"])
        self.arity_by_root_index = tuple(int(data.vocab["arity"][op]) for op in self.operators)
        self.query_table = tuple((data.operator_index[r], int(p)) for r, p in data.vocab["query_table"])
        self.query_index = {key: i for i, key in enumerate(self.query_table)}
        self.num_children = len(data.vocab["children"])
        self._root = root_logits
        self._child = child_logits
        self.marker = nn.Parameter(torch.zeros(1))

    def forward(self, sdf, *, return_attention=False):
        ids = [int(round(float(value))) for value in sdf[:, 0, 0, 0].tolist()]
        root = torch.tensor(np.stack([self._root[i] for i in ids]), dtype=torch.float32)
        child = torch.tensor(np.stack([self._child[i] for i in ids]), dtype=torch.float32)
        return ReaderOutput(root_logits=root + 0 * self.marker, child_logits=child + 0 * self.marker,
                            attention=None)


def _sdf_lookup(indices):
    array = np.zeros((len(indices), 1, 128, 128), dtype=np.float32)
    for position, index in enumerate(indices):
        array[position, 0, 0, 0] = index
    return array


def test_check_reader_rejects_a_different_vocabulary():
    data = toy_data()
    good = StubReader(data, {}, {})
    S.check_reader(good, data)
    bad_children = dataclasses.replace(data, vocab={**data.vocab, "children": ["A", "B"]})
    with pytest.raises(ValueError):
        S.check_reader(good, bad_children)


def test_anywhere_log_probs_matches_brute_force_and_event_loss():
    rng = np.random.default_rng(3)
    data = toy_data()
    reader = StubReader(data, {}, {})
    root_logits = rng.normal(size=(2, len(OPERATORS))).astype(np.float32)
    child_logits = rng.normal(size=(2, len(QUERY_TABLE), len(CHILDREN))).astype(np.float32)
    output = ReaderOutput(torch.tensor(root_logits), torch.tensor(child_logits), None)
    got = S.anywhere_log_probs(output, reader).numpy()

    def softmax(values):
        shifted = values - values.max()
        exp = np.exp(shifted)
        return exp / exp.sum()

    for batch in range(2):
        roots = softmax(root_logits[batch].astype(np.float64))
        q = np.stack([softmax(child_logits[batch, row].astype(np.float64)) for row in range(len(QUERY_TABLE))])
        for child in range(len(CHILDREN)):
            total = 0.0
            for root, arity in ((1, 2), (2, 2)):
                rows = [reader.query_index[(root, position)] for position in range(arity)]
                none = np.prod([1.0 - q[row, child] for row in rows])
                total += roots[root] * (1.0 - none)
            assert got[batch, child] == pytest.approx(math.log(total), rel=1e-4, abs=1e-5)
            loss_value = event_log_prob(
                output, [[AnywhereEvent(child)], [AnywhereEvent(child)]],
                query_index=reader.query_index, arity_by_root_index=reader.arity_by_root_index,
            )[batch].item()
            assert loss_value == pytest.approx(got[batch, child], rel=1e-4, abs=1e-5)


def test_predict_rows_greedy_ties_go_to_vocabulary_order_and_scores_match_events():
    data = toy_data()
    cache = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
    rng = np.random.default_rng(0)
    root_logits = {index: np.zeros(len(OPERATORS)) for index in cache.values()}
    child_logits = {index: rng.normal(size=(len(QUERY_TABLE), len(CHILDREN))) for index in cache.values()}
    for index in cache.values():
        root_logits[index] = np.array([0.0, 1.0, 1.0])  # tie between ⿰ and ⿱ goes to ⿰
        child_logits[index][0, 0] = child_logits[index][0, 2] = 2.0  # tie between A and C goes to A
    reader = StubReader(data, root_logits, child_logits)
    predictions = S.predict_rows(reader, data, _sdf_lookup, batch_size=4)
    index_of_one = next(i for i, row in enumerate(data.rows) if row["codepoint"] == 1)
    assert predictions.root[index_of_one] == data.operator_index["⿰"]
    # Tied root logits pick ⿰ (lower index). Child 0 ties between A and C, so A is chosen.
    assert predictions.children[index_of_one][0] == data.child_index["A"]
    second = reader.query_index[(1, 1)]
    assert predictions.children[index_of_one][1] == int(np.argmax(child_logits[1][second]))

    # The complete F event for glyph 3 must equal log r(⿰) + log q(⿰,0,A) + log q(⿰,1,B).
    own = predictions.scores[("F", 3, "own")]
    roots = torch.log_softmax(torch.tensor(root_logits[3], dtype=torch.float32), dim=0)
    first = torch.log_softmax(torch.tensor(child_logits[3][reader.query_index[(1, 0)]], dtype=torch.float32), dim=0)
    kids_one = torch.log_softmax(torch.tensor(child_logits[3][second], dtype=torch.float32), dim=0)
    expected = float(roots[1] + first[data.child_index["A"]] + kids_one[data.child_index["B"]])
    assert own == pytest.approx(expected, rel=1e-5)
    assert all(value is None or math.isfinite(value) for value in predictions.scores.values())


def test_predict_rows_restores_training_mode_and_rejects_bad_sdf_shape():
    data = toy_data()
    reader = StubReader(data, {i: np.zeros(3) for i in range(1, 7)},
                        {i: np.zeros((4, 3)) for i in range(1, 7)})
    reader.train(True)
    S.predict_rows(reader, data, _sdf_lookup, batch_size=6)
    assert reader.training is True

    def wrong(indices):
        return np.zeros((len(indices), 128, 128), dtype=np.float32)

    with pytest.raises(ValueError):
        S.predict_rows(reader, data, wrong, batch_size=6)


def test_modal_baseline_is_constant_and_nearest_copy_breaks_ties_by_codepoint():
    data = toy_data()
    modal = S.modal_predictions(data)
    validation = [i for i, row in enumerate(data.rows) if row["split"] in ("val_in", "val_ood")]
    assert all(modal.root[i] == data.operator_index["⿰"] for i in validation)
    assert all(modal.children[i] == (data.child_index["A"], data.child_index["B"]) for i in validation)
    assert modal.query_top[validation[0], data.query_index[("⿱", 0)], 0] == data.child_index["A"]

    train = [
        dict(val_row(10, [("⿰", ("B", "C"))], split="train", cache=10), representative=False),
        dict(val_row(11, [("⿰", ("C", "A"))], split="train", cache=11), representative=False),
    ]
    rows = data.rows + train
    images = {1: 0.0, 10: 1.0, 11: 1.0}  # cache index -> ink amount; both training glyphs identical
    lookup = _ink_lookup(images)
    tie_data = dataclasses.replace(data, rows=rows)
    copy = S.nearest_copy_predictions(tie_data, lookup, batch_size=4)
    query_index = next(i for i, row in enumerate(tie_data.rows) if row["codepoint"] == 1)
    assert copy.children[query_index] == (data.child_index["B"], data.child_index["C"])  # lower codepoint wins
    blank = S.nearest_copy_predictions(tie_data, lambda idx: np.zeros((len(idx), 1, 128, 128), np.float32), batch_size=4)
    assert blank.children[query_index] == (data.child_index["B"], data.child_index["C"])


def _ink_lookup(amounts):
    """Images with a filled box whose size is controlled by ``amounts``; 0 means blank."""
    def lookup(indices):
        array = np.zeros((len(indices), 1, 128, 128), dtype=np.float32)
        for position, index in enumerate(indices):
            if amounts.get(index, 0.0):
                array[position, 0, 10:110, 10:110] = 1.0
        return array
    return lookup


def test_fixed_half_retrieval_abstains_on_blank_halves_and_breaks_ties_by_codepoint():
    data = toy_data()
    train_row = dict(val_row(20, [("⿰", ("B", "C"))], split="train", cache=20), representative=False)
    train_row_two = dict(val_row(21, [("⿰", ("C", "A"))], split="train", cache=21), representative=False)
    query_row = val_row(1, [("⿰", ("A", "Z"))], cache=1)
    rows = [*data.rows, train_row, train_row_two, query_row]
    data = dataclasses.replace(data, rows=rows)

    def lookup(indices):
        array = np.zeros((len(indices), 1, 128, 128), dtype=np.float32)
        for position, index in enumerate(indices):
            if index in (20, 21, 1):
                array[position, 0, 20:60, 20:60] = 1.0  # ink in the left half only
        return array

    half = S.fixed_half_children(data, lookup, batch_size=8)
    query = next(i for i, row in enumerate(rows) if row["codepoint"] == 1 and row["split"] == "val_in")
    # Left half: both training glyphs are identical, so the lowest codepoint (20) supplies B.
    assert half[query, 0] == data.child_index["B"]
    # Right half is blank for the query, so it abstains.
    assert half[query, 1] == -1


def test_fixed_half_metrics_count_abstentions_as_misses():
    data = toy_data()
    half = np.full((len(data.rows), 2), -1, dtype=np.int64)
    rep = next(i for i, row in enumerate(data.rows) if row["codepoint"] == 1)
    half[rep, 0] = data.child_index["A"]  # correct left child for rep 1, right abstains
    predictions = toy_predictions(data, PREDICTED, scores=_scores())
    units = S.split_units(data, predictions, "val_in", half_children=half)
    fixed = S.summarise_split(units)["fixed_half"]
    # Three unique ⿰ representatives (1, 2, 3), two positions each. Only rep 1's left child is
    # supplied, so five of six positions abstain.
    assert fixed["abstain"]["value"] == pytest.approx(5 / 6)
    assert fixed["position"]["value"] == pytest.approx((0.5 + 0.0 + 0.0) / 3)
    assert fixed["tuple"]["eligible"] == 3
    # The reader given the true layout: rep 1 gets A right and C wrong for Z; rep 3 gets both right.
    assert fixed["reader_position"]["value"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)


def test_localisation_helpers_handle_absent_inputs():
    data = toy_data()
    assert cs.load_localisation_reference(data, None, None) is None
    assert cs.load_localisation_reference(data, Path("/nonexistent/dictionary.jsonl"),
                                          Path("/nonexistent/graphics.jsonl")) is None


def test_localisation_section_reports_unmeasured():
    text = cs._localisation_section({"A": {"status": "unmeasured", "reason": "absent"}})
    assert "Unmeasured" in text


def test_row_order_hash_is_stable_and_order_sensitive():
    data = toy_data()
    reversed_rows = dataclasses.replace(data, rows=list(reversed(data.rows)))
    assert cs.row_order_sha256(data) == cs.row_order_sha256(data)
    assert cs.row_order_sha256(data) != cs.row_order_sha256(reversed_rows)


def _write_arm(directory: Path, *, init="dino", objective="full", data_sha="a" * 64, extra=None):
    directory.mkdir(parents=True)
    config = {"init": init, "objective": objective, "data_manifest_sha256": data_sha, "seed": 20261212}
    config.update(extra or {})
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "training_summary.json").write_text("{}", encoding="utf-8")
    (directory / "best.pt").write_bytes(b"best")
    (directory / "latest.pt").write_bytes(b"latest")
    return directory


def test_load_arm_rejects_mismatched_data_hash(tmp_path):
    run = _write_arm(tmp_path / "arm-a", data_sha="b" * 64)
    with pytest.raises(cs.ComparisonError, match="data manifest hash"):
        cs.load_arm("A", run, data_sha256="a" * 64, row_sha256="r" * 64)


def test_load_arm_rejects_wrong_init_or_objective_for_its_slot(tmp_path):
    run = _write_arm(tmp_path / "arm-c", init="dino", objective="full", data_sha="a" * 64)
    with pytest.raises(cs.ComparisonError, match="init"):
        cs.load_arm("C", run, data_sha256="a" * 64, row_sha256="r" * 64)
    run_b = _write_arm(tmp_path / "arm-b", init="dino", objective="full", data_sha="a" * 64)
    with pytest.raises(cs.ComparisonError, match="objective"):
        cs.load_arm("B", run_b, data_sha256="a" * 64, row_sha256="r" * 64)


def test_load_arm_rejects_row_order_and_split_mismatches(tmp_path):
    run = _write_arm(tmp_path / "arm-a", extra={"row_order_sha256": "x" * 64})
    with pytest.raises(cs.ComparisonError, match="row ordering"):
        cs.load_arm("A", run, data_sha256="a" * 64, row_sha256="r" * 64)
    run_splits = _write_arm(tmp_path / "arm-b2", init="dino", objective="mixed", data_sha="a" * 64,
                            extra={"splits": ["val_in", "val_ood"]})
    with pytest.raises(cs.ComparisonError, match="splits"):
        cs.load_arm("B", run_splits, data_sha256="a" * 64, row_sha256="r" * 64)


def test_check_arm_set_rejects_duplicates_and_mismatched_pairs(tmp_path):
    same = _write_arm(tmp_path / "shared")
    base = cs.load_arm("A", same, data_sha256="a" * 64, row_sha256="r" * 64)
    duplicated = {letter: dataclasses.replace(base, letter=letter) for letter in "ABCD"}
    with pytest.raises(cs.ComparisonError, match="distinct"):
        cs.check_arm_set(duplicated)

    a = cs.load_arm("A", _write_arm(tmp_path / "a", extra={"seed": 1}), data_sha256="a" * 64, row_sha256="r" * 64)
    b = cs.load_arm("B", _write_arm(tmp_path / "b", init="dino", objective="mixed", extra={"seed": 2}),
                    data_sha256="a" * 64, row_sha256="r" * 64)
    c = cs.load_arm("C", _write_arm(tmp_path / "c", init="random", objective="full"),
                    data_sha256="a" * 64, row_sha256="r" * 64)
    d = cs.load_arm("D", _write_arm(tmp_path / "d", init="random", objective="mixed"),
                    data_sha256="a" * 64, row_sha256="r" * 64)
    with pytest.raises(cs.ComparisonError, match="seed"):
        cs.check_arm_set({"A": a, "B": b, "C": c, "D": d})


def test_load_checkpoint_rejects_other_data_and_missing_keys(tmp_path):
    run = _write_arm(tmp_path / "arm-a", data_sha="a" * 64)
    arm = cs.load_arm("A", run, data_sha256="a" * 64, row_sha256="r" * 64)
    torch.save({"model": {}, "config": {"init": "dino", "objective": "full",
                                       "data_manifest_sha256": "b" * 64}, "epoch": 1}, arm.best_path)
    with pytest.raises(cs.ComparisonError, match="other data"):
        cs.load_checkpoint(arm, "best", data_sha256="a" * 64)
    torch.save({"model": {}}, arm.best_path)
    with pytest.raises(cs.ComparisonError, match="lacks"):
        cs.load_checkpoint(arm, "best", data_sha256="a" * 64)


def test_selection_payload_refuses_to_name_a_checkpoint_without_selection():
    payload = {
        "objective_version": "v3c-1", "data_manifest_sha256": "a" * 64, "row_order_sha256": "r" * 64,
        "seed": 1, "gate": {"outcome": "unmeasured", "splits": {}}, "decision": {}, "arms": {},
    }
    selection = cs._selection_payload(payload, {}, None)
    assert selection["selected_checkpoint"] is None and selection["status"] == "no_selection"
    assert selection["gate_outcome"] == "unmeasured"


def test_clean_replaces_non_finite_values_and_numpy_scalars():
    cleaned = cs._clean({"a": float("nan"), "b": np.float64(0.5), "c": [float("inf"), np.int64(3)]})
    assert cleaned == {"a": None, "b": 0.5, "c": [None, 3]}


def test_bootstrap_points_are_in_percentage_points():
    result = {"estimate": 0.02, "ci_low": -0.01, "ci_high": 0.05, "valid_draws": 10, "draws": 10}
    points = cs._points(result)
    assert points["estimate_pp"] == pytest.approx(2.0)
    assert points["ci_low_pp"] == pytest.approx(-1.0)
    assert points["ci_high_pp"] == pytest.approx(5.0)
