"""Offline checks for the structural event scorer, label encoding and mask sampling.

The probabilities are checked against brute force over every complete tree of a
tiny space: roots ATOM (arity 0), ``⿰`` (arity 2) and ``⿳`` (arity 3), with a
three-child vocabulary. Brute force uses float64; the module works in float32.
"""

import itertools
import math
import random
from types import SimpleNamespace

import pytest
import torch

from sdmd.model.structural_loss import (
    AnywhereEvent,
    FullEvent,
    PartialEvent,
    RootEvent,
    encode_label,
    event_log_prob,
    log_event,
    sample_training_event,
    unspecified_events,
)
from sdmd.model.structural_reader import ReaderOutput, StructuralReader
from tests.test_structural_reader import TinyBackbone

OPERATORS = ["ATOM", "⿰", "⿳"]
ARITY_BY_INDEX = (0, 2, 3)
ARITY = {"ATOM": 0, "⿰": 2, "⿳": 3}
QUERY_TABLE = [("⿰", 0), ("⿰", 1), ("⿳", 0), ("⿳", 1), ("⿳", 2)]
QIDX = {(1, 0): 0, (1, 1): 1, (2, 0): 2, (2, 1): 3, (2, 2): 4}
NUM_OPS = len(OPERATORS)
NUM_Q = len(QUERY_TABLE)
V = 3
TREES = [
    (root, children)
    for root, count in enumerate(ARITY_BY_INDEX)
    for children in itertools.product(range(V), repeat=count)
]


def random_logits(seed: int, scale: float = 1.0):
    generator = torch.Generator().manual_seed(seed)
    root = torch.randn(NUM_OPS, generator=generator) * scale
    child = torch.randn(NUM_Q, V, generator=generator) * scale
    return root, child


def output_for(root: torch.Tensor, child: torch.Tensor, batch: int) -> ReaderOutput:
    return ReaderOutput(
        root_logits=root.expand(batch, -1),
        child_logits=child.expand(batch, -1, -1),
        attention=None,
    )


def score(events, root, child):
    """Log probabilities of ``events`` (one alternative each) through the module."""
    out = output_for(root, child, len(events))
    return event_log_prob(
        out,
        [[event] for event in events],
        query_index=QIDX,
        arity_by_root_index=ARITY_BY_INDEX,
    )


def brute_scores(root: torch.Tensor, child: torch.Tensor):
    """Log probability of every complete tree in float64, by explicit enumeration."""
    lr = torch.log_softmax(root.double(), dim=-1)
    lq = torch.log_softmax(child.double(), dim=-1)
    scored = []
    for root_index, children in TREES:
        total = lr[root_index]
        for position, codepoint in enumerate(children):
            total = total + lq[QIDX[(root_index, position)], codepoint]
        scored.append((root_index, children, total))
    return scored


def brute_event(event, scored) -> torch.Tensor:
    if isinstance(event, AnywhereEvent):
        picked = [lp for r, ch, lp in scored if ARITY_BY_INDEX[r] > 0 and event.child in ch]
    elif isinstance(event, RootEvent):
        picked = [lp for r, _, lp in scored if r == event.root]
    else:
        picked = [
            lp
            for r, ch, lp in scored
            if r == event.root
            and all(wanted is None or wanted == ch[j] for j, wanted in enumerate(event.children))
        ]
    if not picked:
        return torch.tensor(float("-inf"), dtype=torch.float64)
    return torch.logsumexp(torch.stack(picked), dim=0)


def all_events():
    events = [FullEvent(root, children) for root, children in TREES]
    for root, count in enumerate(ARITY_BY_INDEX):
        for children in itertools.product([None, *range(V)], repeat=count):
            events.append(PartialEvent(root, children))
        events.append(RootEvent(root))
    events.extend(AnywhereEvent(child) for child in range(V))
    return events


def test_every_event_matches_brute_force_probability():
    root, child = random_logits(0)
    events = all_events()
    got = score(events, root, child).double()
    scored = brute_scores(root, child)
    want = torch.stack([brute_event(event, scored) for event in events])
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_every_event_matches_brute_force_gradient():
    root = random_logits(1)[0].double().requires_grad_(True)
    child = random_logits(1)[1].double().requires_grad_(True)
    events = all_events()
    weights = torch.randn(len(events), generator=torch.Generator().manual_seed(2), dtype=torch.float64)

    got = score(events, root, child).double()
    scored = brute_scores(root, child)
    want = torch.stack([brute_event(event, scored) for event in events])

    grad_got = torch.autograd.grad((weights * got).sum(), [root, child])
    grad_want = torch.autograd.grad((weights * want).sum(), [root, child])
    assert torch.allclose(grad_got[0], grad_want[0], atol=1e-5)
    assert torch.allclose(grad_got[1], grad_want[1], atol=1e-5)


def test_anywhere_matches_closed_form_and_counts_repeats_once():
    root, child = random_logits(3)
    # ⿰ with a repeated child: its probability of containing child 0 must be
    # 1 - (1 - q0)(1 - q1) counted once, not summed over positions.
    prob = torch.softmax(child.double(), dim=-1)
    root_prob = torch.softmax(root.double(), dim=-1)
    for target in range(V):
        q_left = prob[QIDX[(1, 0)], target]
        q_right = prob[QIDX[(1, 1)], target]
        p_bin = root_prob[1] * (1 - (1 - q_left) * (1 - q_right))
        q_a = prob[QIDX[(2, 0)], target]
        q_b = prob[QIDX[(2, 1)], target]
        q_c = prob[QIDX[(2, 2)], target]
        p_ter = root_prob[2] * (1 - (1 - q_a) * (1 - q_b) * (1 - q_c))
        expected = torch.log(p_bin + p_ter)
        got = score([AnywhereEvent(target)], root, child)[0].double()
        assert abs(float(got) - float(expected)) < 1e-5


def test_all_wildcard_probability_is_one():
    root, child = random_logits(4)
    roots_only = unspecified_events(ARITY_BY_INDEX)
    out = output_for(root, child, 1)
    total = event_log_prob(out, [roots_only], query_index=QIDX, arity_by_root_index=ARITY_BY_INDEX)
    assert abs(float(total[0])) < 1e-6
    all_wild = score([PartialEvent(1, (None, None))], root, child)[0]
    assert abs(float(all_wild) - float(score([RootEvent(1)], root, child)[0])) < 1e-6
    complete = score([FullEvent(r, ch) for r, ch in TREES], root, child)
    assert abs(float(torch.logsumexp(complete.double(), 0))) < 1e-5


def test_unspecified_sibling_logits_receive_exactly_zero_gradient():
    root = random_logits(5)[0].requires_grad_(True)
    child = random_logits(5)[1].requires_grad_(True)
    cases = [
        (PartialEvent(1, (0, None)), {QIDX[(1, 1)]}),
        (PartialEvent(2, (None, 1, None)), {QIDX[(2, 0)], QIDX[(2, 2)]}),
        (RootEvent(2), {0, 1, 2, 3, 4}),
    ]
    for event, zero_rows in cases:
        grads = torch.autograd.grad(
            score([event], root, child)[0], [child], allow_unused=True
        )
        grad = grads[0] if grads[0] is not None else torch.zeros_like(child)
        for row in zero_rows:
            assert torch.count_nonzero(grad[row]) == 0, (event, row)
        if len(zero_rows) < NUM_Q:
            specified = [row for row in range(NUM_Q) if row not in zero_rows]
            assert any(torch.count_nonzero(grad[row]) > 0 for row in specified), event


def test_extreme_logits_stay_finite_and_match_brute_force():
    root, child = random_logits(6, scale=1e4)
    events = all_events()
    got = score(events, root, child).double()
    assert torch.isfinite(got).all()
    scored = brute_scores(root, child)
    want = torch.stack([brute_event(event, scored) for event in events])
    assert torch.allclose(got, want, atol=1e-2), (got - want).abs().max()


def test_saturated_child_gives_finite_anywhere_for_other_children():
    # Child 0 holds nearly all mass under the left query of ⿰.
    root = torch.tensor([0.0, 0.0, 0.0])
    child = torch.zeros(NUM_Q, V)
    child[QIDX[(1, 0)]] = torch.tensor([1e4, 0.0, 0.0])
    anywhere_one = score([AnywhereEvent(1)], root, child)[0]
    assert torch.isfinite(anywhere_one)
    want = brute_event(AnywhereEvent(1), brute_scores(root, child))
    assert abs(float(anywhere_one) - float(want)) < 1e-2


def test_alternatives_combine_whole_events_only():
    root, child = random_logits(7)
    ab, cd = FullEvent(1, (0, 1)), FullEvent(1, (2, 2))
    out = output_for(root, child, 1)
    got = event_log_prob(out, [[ab, cd]], query_index=QIDX, arity_by_root_index=ARITY_BY_INDEX)
    scored = brute_scores(root, child)
    expected = torch.logsumexp(
        torch.stack([brute_event(ab, scored), brute_event(cd, scored)]), 0
    )
    assert abs(float(got[0]) - float(expected)) < 1e-5
    # The positionwise union would also credit (0, 2) and (2, 1); it must not.
    lr = torch.log_softmax(root.double(), -1)
    lq = torch.log_softmax(child.double(), -1)
    union = lr[1] + torch.log(
        (lq[QIDX[(1, 0)], 0].exp() + lq[QIDX[(1, 0)], 2].exp())
        * (lq[QIDX[(1, 1)], 1].exp() + lq[QIDX[(1, 1)], 2].exp())
    )
    assert abs(float(got[0]) - float(union)) > 1e-3


def test_partial_description_probability_equals_sum_over_completions():
    root, child = random_logits(8)
    event = PartialEvent(2, (None, 1, 0))
    got = score([event], root, child)[0].double()
    scored = brute_scores(root, child)
    completions = [lp for r, ch, lp in scored if r == 2 and ch[1] == 1 and ch[2] == 0]
    assert abs(float(got) - float(torch.logsumexp(torch.stack(completions), 0))) < 1e-5


def test_empty_or_impossible_events_report_negative_infinity():
    root, child = random_logits(9)
    out = output_for(root, child, 2)
    got = event_log_prob(
        out,
        [[], [RootEvent(0)]],
        query_index=QIDX,
        arity_by_root_index=ARITY_BY_INDEX,
    )
    assert got[0].item() == float("-inf")
    assert math.isfinite(got[1].item())

    atom_only = ReaderOutput(
        root_logits=torch.zeros(1, 1),
        child_logits=torch.zeros(1, 0, V),
        attention=None,
    )
    anywhere = event_log_prob(
        atom_only,
        [[AnywhereEvent(0)]],
        query_index={},
        arity_by_root_index=(0,),
    )
    assert anywhere[0].item() == float("-inf")


@pytest.mark.parametrize(
    "event",
    [
        FullEvent(1, (0,)),
        FullEvent(5, ()),
        PartialEvent(1, (0, None, None)),
        FullEvent(1, (0, 3)),
        FullEvent(1, (0, None)),
        AnywhereEvent(3),
        RootEvent(7),
    ],
)
def test_malformed_events_raise_at_the_boundary(event):
    root, child = random_logits(10)
    with pytest.raises((ValueError, TypeError)):
        score([event], root, child)


def test_directed_query_changes_when_child_moves_role():
    torch.manual_seed(0)
    reader = StructuralReader(
        operators=OPERATORS,
        arity=ARITY,
        query_table=QUERY_TABLE,
        num_children=V,
        backbone=_tiny_backbone(),
        init="random",
        head_seed=4,
    ).eval()
    with torch.no_grad():
        out = reader(_glyph(2))
    left = event_log_prob(out, [[PartialEvent(1, (0, None))]] * 2, query_index=reader.query_index, arity_by_root_index=reader.arity_by_root_index)
    right = event_log_prob(out, [[PartialEvent(1, (None, 0))]] * 2, query_index=reader.query_index, arity_by_root_index=reader.arity_by_root_index)
    assert not torch.allclose(left, right, atol=1e-3)


def test_log_event_is_differentiable_with_frozen_reader():
    reader = StructuralReader(
        operators=OPERATORS,
        arity=ARITY,
        query_table=QUERY_TABLE,
        num_children=V,
        backbone=_tiny_backbone(),
        init="random",
        head_seed=4,
    )
    reader.requires_grad_(False)
    sdf = _glyph(2).requires_grad_(True)
    logp = log_event(reader, sdf, [[PartialEvent(1, (0, None))], [FullEvent(2, (0, 1, 2))]])
    logp.sum().backward()
    assert sdf.grad is not None
    assert torch.isfinite(sdf.grad).all()
    assert float(sdf.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in reader.parameters())


def _tiny_backbone():
    return TinyBackbone(seed=3)


def _glyph(batch: int):
    generator = torch.Generator().manual_seed(12)
    return 0.02 * torch.randn(batch, 1, 128, 128, generator=generator)


VOCAB = SimpleNamespace(
    operator_index={"ATOM": 0, "⿰": 1, "⿳": 2},
    child_index={"A": 0, "B": 1, "C": 2},
    arity={"ATOM": 0, "⿰": 2, "⿳": 3},
)


def test_encode_label_maps_indices_and_supports_mappings():
    assert encode_label(("⿰", ("A", "C")), VOCAB) == FullEvent(1, (0, 2))
    assert encode_label(("ATOM", ()), VOCAB) == FullEvent(0, ())
    as_mapping = {
        "operator_index": VOCAB.operator_index,
        "child_index": VOCAB.child_index,
        "arity": VOCAB.arity,
    }
    assert encode_label(("⿳", ("A", "B", "C")), as_mapping) == FullEvent(2, (0, 1, 2))
    wrapped = SimpleNamespace(
        operator_index=VOCAB.operator_index,
        child_index=VOCAB.child_index,
        vocab={"arity": VOCAB.arity},
    )
    assert encode_label(("⿰", ("B", "B")), wrapped) == FullEvent(1, (1, 1))


def test_encode_label_returns_none_for_unsupported_tokens_without_growing_vocabulary():
    before = dict(VOCAB.child_index)
    assert encode_label(("⿰", ("A", "Z")), VOCAB) is None
    assert encode_label(("⿱", ("A", "B")), VOCAB) is None
    assert VOCAB.child_index == before


def test_encode_label_rejects_arity_mismatch_and_wildcards():
    with pytest.raises(ValueError):
        encode_label(("⿰", ("A",)), VOCAB)
    with pytest.raises(TypeError):
        encode_label(("⿰", ("A", None)), VOCAB)


def test_sample_training_event_full_objective_and_non_composites_are_unmasked():
    full = FullEvent(1, (0, 1))
    assert sample_training_event([full], "composite", "full", seed=1, epoch=0, codepoint=9) == (
        [full],
        "full",
    )
    atomic = FullEvent(0, ())
    assert sample_training_event([atomic], "atomic", "mixed", seed=1, epoch=0, codepoint=9) == (
        [atomic],
        "full",
    )
    alternatives = [FullEvent(1, (0, 1)), FullEvent(1, (2, 2))]
    events, query = sample_training_event(
        alternatives, "ambiguous", "mixed", seed=1, epoch=0, codepoint=9
    )
    assert events == alternatives and query == "full"


def test_sample_training_event_frequencies_and_targets():
    composite = FullEvent(2, (0, 1, 1))
    counts = {"full": 0, "one": 0, "root": 0, "anywhere": 0}
    positions = {0: 0, 1: 0, 2: 0}
    n = 20000
    for codepoint in range(n):
        events, query = sample_training_event(
            [composite], "composite", "mixed", seed=20261212, epoch=0, codepoint=codepoint
        )
        counts[query] += 1
        event = events[0]
        if query == "full":
            assert event == composite
        elif query == "one":
            specified = [j for j, c in enumerate(event.children) if c is not None]
            assert len(specified) == 1
            positions[specified[0]] += 1
            assert event.children[specified[0]] == composite.children[specified[0]]
        elif query == "root":
            assert event == RootEvent(2)
        else:
            assert event.child in {0, 1}
    assert abs(counts["full"] / n - 0.5) < 0.01
    assert abs(counts["one"] / n - 0.25) < 0.01
    assert abs(counts["root"] / n - 0.125) < 0.01
    assert abs(counts["anywhere"] / n - 0.125) < 0.01
    one_total = counts["one"]
    for position in positions:
        assert abs(positions[position] / one_total - 1 / 3) < 0.02


def test_sample_training_event_is_deterministic_and_order_independent():
    composite = FullEvent(1, (2, 0))
    forward = [
        sample_training_event([composite], "composite", "mixed", seed=5, epoch=2, codepoint=cp)
        for cp in range(200)
    ]
    backward = [
        sample_training_event([composite], "composite", "mixed", seed=5, epoch=2, codepoint=cp)
        for cp in reversed(range(200))
    ]
    assert forward == list(reversed(backward))
    other_epoch = [
        sample_training_event([composite], "composite", "mixed", seed=5, epoch=3, codepoint=cp)
        for cp in range(200)
    ]
    assert other_epoch != forward


def test_mask_sampling_leaves_global_random_state_untouched():
    state = random.getstate()
    sample_training_event([FullEvent(1, (0, 1))], "composite", "mixed", seed=1, epoch=0, codepoint=3)
    assert random.getstate() == state


def test_sample_training_event_rejects_bad_arguments():
    with pytest.raises(ValueError):
        sample_training_event([FullEvent(1, (0, 1))], "composite", "partial", seed=1, epoch=0, codepoint=1)
    with pytest.raises(ValueError):
        sample_training_event([], "composite", "full", seed=1, epoch=0, codepoint=1)
