"""Exact event probabilities and training-target sampling for the structural reader.

Events are typed and use integer indices. With ``r`` the root softmax and
``q(o, j, .)`` the child softmax at position ``j`` of root ``o``, the
probability of each event follows the table in plan v3c section 3:

- full ordered tree: ``r(o) * prod_j q(o, j, c_j)``;
- partial description: the same product over specified positions only;
- root alone: ``r(o)``;
- child anywhere: ``sum_o r(o) * (1 - prod_j (1 - q(o, j, c)))`` over non-atomic roots.

Each example is a list of alternatives whose whole-event probabilities are
combined by logsumexp. Everything is evaluated in float32 in log space.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from sdmd.model.structural_reader import ReaderOutput, StructuralReader

_NEG_INF = float("-inf")
MASK_FULL_PROB = 0.5
MASK_ONE_PROB = 0.25
MASK_ROOT_PROB = 0.125
MASK_ANYWHERE_PROB = 0.125


@dataclass(frozen=True)
class FullEvent:
    root: int
    children: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "children", tuple(self.children))


@dataclass(frozen=True)
class PartialEvent:
    """Specified positions carry a child index; ``None`` marks a wildcard."""

    root: int
    children: tuple[int | None, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "children", tuple(self.children))


@dataclass(frozen=True)
class RootEvent:
    root: int


@dataclass(frozen=True)
class AnywhereEvent:
    child: int


Event = Union[FullEvent, PartialEvent, RootEvent, AnywhereEvent]


def _vocab_field(vocab: Any, name: str) -> Any:
    if isinstance(vocab, Mapping):
        if name in vocab:
            return vocab[name]
    elif hasattr(vocab, name):
        return getattr(vocab, name)
    inner = vocab.get("vocab") if isinstance(vocab, Mapping) else getattr(vocab, "vocab", None)
    if name == "arity" and isinstance(inner, Mapping) and "arity" in inner:
        return inner["arity"]
    raise KeyError(f"vocabulary has no {name!r}")


def encode_label(label: tuple[str, tuple[str, ...]], data_or_vocab: Any) -> FullEvent | None:
    """Map a ``(root, children)`` label to a :class:`FullEvent` of indices.

    ``data_or_vocab`` needs ``operator_index``, ``child_index`` and ``arity``,
    either as keys of a mapping or as attributes; a ``StructuralData``-like
    object with a ``vocab`` mapping also works. Returns ``None`` when the root
    or a child is not in the vocabulary. Raises ``ValueError`` when the number
    of children does not match the root's arity.
    """
    root, children = label
    operator_index = _vocab_field(data_or_vocab, "operator_index")
    child_index = _vocab_field(data_or_vocab, "child_index")
    arity = _vocab_field(data_or_vocab, "arity")
    if root not in operator_index:
        return None
    if root not in arity:
        raise ValueError(f"no arity recorded for root {root!r}")
    if len(children) != int(arity[root]):
        raise ValueError(
            f"root {root!r} has arity {arity[root]}, label has {len(children)} children"
        )
    indices = []
    for child in children:
        if not isinstance(child, str):
            raise TypeError("label children must be strings; use PartialEvent for wildcards")
        if child not in child_index:
            return None
        indices.append(int(child_index[child]))
    return FullEvent(int(operator_index[root]), tuple(indices))


def _check_index(value: Any, bound: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < bound:
        raise ValueError(f"{name} index {value!r} is outside [0, {bound})")


def _check_event(
    event: Event,
    *,
    num_operators: int,
    arity: Sequence[int],
    num_children: int,
    query_index: Mapping[tuple[int, int], int],
) -> None:
    """Raise ``ValueError`` or ``TypeError`` for events outside the model's spaces."""
    if isinstance(event, AnywhereEvent):
        _check_index(event.child, num_children, "child")
        return
    if isinstance(event, RootEvent):
        _check_index(event.root, num_operators, "root")
        return
    if not isinstance(event, (FullEvent, PartialEvent)):
        raise TypeError(f"unsupported event type {type(event).__name__}")
    _check_index(event.root, num_operators, "root")
    expected = arity[event.root]
    if len(event.children) != expected:
        raise ValueError(
            f"root {event.root} has arity {expected}, event has {len(event.children)} positions"
        )
    for position, child in enumerate(event.children):
        if child is None:
            if isinstance(event, FullEvent):
                raise TypeError("FullEvent cannot contain wildcards")
            continue
        _check_index(child, num_children, "child")
        if (event.root, position) not in query_index:
            raise ValueError(f"no query for root {event.root} at position {position}")


def _log_complement(z_rows: Tensor, lse_rows: Tensor, child: int) -> Tensor:
    """Stable ``log(1 - softmax(z)[child])`` for each row, from the other logits."""
    if z_rows.shape[-1] < 2:
        return lse_rows.new_full(lse_rows.shape, _NEG_INF)
    others = torch.cat([z_rows[:, :child], z_rows[:, child + 1 :]], dim=-1)
    return torch.logsumexp(others, dim=-1) - lse_rows


def _anywhere_term(
    child: int,
    log_root: Tensor,
    log_child: Tensor,
    logits: Tensor,
    lse: Tensor,
    arity: Sequence[int],
    query_index: Mapping[tuple[int, int], int],
) -> Tensor:
    """``log sum_o r(o) P(child among the direct children of o)`` over non-atomic roots.

    Positions are combined through the disjoint events "first occurrence at
    position j", so a repeated child is counted once.
    """
    terms = []
    for root, count in enumerate(arity):
        if count == 0:
            continue
        rows = torch.tensor(
            [query_index[(root, position)] for position in range(count)],
            device=logits.device,
        )
        log_q = log_child[rows, child]
        log_not = _log_complement(logits[rows], lse[rows], child)
        before = torch.cat([log_not.new_zeros(1), torch.cumsum(log_not, dim=0)[:-1]])
        log_first = torch.logsumexp(log_q + before, dim=0)
        terms.append(log_root[root] + log_first)
    if not terms:
        return log_root.new_full((), _NEG_INF)
    return torch.logsumexp(torch.stack(terms), dim=0)


def _event_term(
    event: Event,
    log_root: Tensor,
    log_child: Tensor,
    logits: Tensor,
    lse: Tensor,
    arity: Sequence[int],
    query_index: Mapping[tuple[int, int], int],
) -> Tensor:
    if isinstance(event, AnywhereEvent):
        return _anywhere_term(event.child, log_root, log_child, logits, lse, arity, query_index)
    total = log_root[event.root]
    if isinstance(event, RootEvent):
        return total
    for position, child in enumerate(event.children):
        if child is None:
            continue
        total = total + log_child[query_index[(event.root, position)], child]
    return total


def event_log_prob(
    output: ReaderOutput,
    events: Sequence[Sequence[Event]],
    *,
    query_index: Mapping[tuple[int, int], int],
    arity_by_root_index: Sequence[int],
) -> Tensor:
    """Log probability of each example's event, returned as a ``(B,)`` float32 tensor.

    ``events[b]`` lists the alternatives for example ``b``; their whole-event
    probabilities are summed by logsumexp. ``query_index`` maps
    ``(root index, position)`` to a query row, as in
    :attr:`StructuralReader.query_index`. An example with no alternatives, or
    whose alternatives all have zero probability, gets ``-inf``. Those values
    are reported to the caller and must not be used for training because their
    gradients are undefined.
    """
    root_logits = output.root_logits.float()
    child_logits = output.child_logits.float()
    batch = root_logits.shape[0]
    num_operators = root_logits.shape[-1]
    if len(arity_by_root_index) != num_operators:
        raise ValueError("arity_by_root_index must have one entry per root logit")
    if child_logits.shape[0] != batch or child_logits.ndim != 3:
        raise ValueError("child_logits must be (B, Q, V) aligned with root_logits")
    num_children = child_logits.shape[-1]
    if len(events) != batch:
        raise ValueError(f"expected {batch} event lists, got {len(events)}")

    log_roots = F.log_softmax(root_logits, dim=-1)
    log_children = F.log_softmax(child_logits, dim=-1)
    lse = torch.logsumexp(child_logits, dim=-1)

    rows = []
    for b, alternatives in enumerate(events):
        if not alternatives:
            rows.append(root_logits.new_full((), _NEG_INF))
            continue
        terms = []
        for event in alternatives:
            _check_event(
                event,
                num_operators=num_operators,
                arity=arity_by_root_index,
                num_children=num_children,
                query_index=query_index,
            )
            terms.append(
                _event_term(
                    event,
                    log_roots[b],
                    log_children[b],
                    child_logits[b],
                    lse[b],
                    arity_by_root_index,
                    query_index,
                )
            )
        rows.append(terms[0] if len(terms) == 1 else torch.logsumexp(torch.stack(terms), dim=0))
    if not rows:
        return root_logits.new_zeros((0,))
    return torch.stack(rows)


def log_event(reader: StructuralReader, sdf: Tensor, events: Sequence[Sequence[Event]]) -> Tensor:
    """Run ``reader`` on ``sdf`` and return the event log probabilities.

    The result is differentiable with respect to ``sdf`` even when the reader's
    parameters have ``requires_grad`` set to False.
    """
    output = reader(sdf)
    return event_log_prob(
        output,
        events,
        query_index=reader.query_index,
        arity_by_root_index=reader.arity_by_root_index,
    )


def unspecified_events(arity_by_root_index: Sequence[int]) -> list[Event]:
    """Alternatives for the entirely unspecified query: one root event per root.

    Their probabilities sum to one. Such examples carry no signal and are never
    sampled for training.
    """
    return [RootEvent(root) for root in range(len(arity_by_root_index))]


def _mask_rng(seed: int, epoch: int, codepoint: int) -> random.Random:
    key = f"structural-mask:{int(seed)}:{int(epoch)}:{int(codepoint)}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def sample_training_event(
    alternatives: list[FullEvent],
    status: str,
    objective: str,
    *,
    seed: int,
    epoch: int,
    codepoint: int,
) -> tuple[list[Event], str]:
    """Choose the training query for one example.

    ``objective == "full"`` always uses the complete event. ``"mixed"`` samples
    the query only for a uniquely labelled composite (``status == "composite"``
    with one alternative): 50% the complete tree, 25% the root and one uniformly
    chosen position, 12.5% the root alone, and 12.5% one uniformly chosen
    distinct child anywhere. Atomic and ambiguous examples always use their full
    alternatives.

    Returns the alternatives to sum and the query type, one of ``"full"``,
    ``"one"``, ``"root"`` or ``"anywhere"``. The draw depends only on
    ``(seed, epoch, codepoint)``.
    """
    if objective not in ("full", "mixed"):
        raise ValueError(f"objective must be 'full' or 'mixed', got {objective!r}")
    if not alternatives:
        raise ValueError("an example needs at least one alternative")
    for event in alternatives:
        if not isinstance(event, FullEvent):
            raise TypeError("alternatives must be FullEvent instances")
    full_events: list[Event] = list(alternatives)
    if objective == "full" or status != "composite" or len(alternatives) != 1:
        return full_events, "full"

    full = alternatives[0]
    rng = _mask_rng(seed, epoch, codepoint)
    draw = rng.random()
    if draw < MASK_FULL_PROB:
        return full_events, "full"
    if draw < MASK_FULL_PROB + MASK_ONE_PROB:
        if not full.children:
            raise ValueError("a composite must have at least one child")
        position = rng.randrange(len(full.children))
        children = tuple(
            child if index == position else None for index, child in enumerate(full.children)
        )
        return [PartialEvent(full.root, children)], "one"
    if draw < MASK_FULL_PROB + MASK_ONE_PROB + MASK_ROOT_PROB:
        return [RootEvent(full.root)], "root"
    distinct = sorted(set(full.children))
    if not distinct:
        raise ValueError("a composite must have at least one child")
    return [AnywhereEvent(distinct[rng.randrange(len(distinct))])], "anywhere"


__all__ = [
    "AnywhereEvent",
    "Event",
    "FullEvent",
    "PartialEvent",
    "RootEvent",
    "encode_label",
    "event_log_prob",
    "log_event",
    "sample_training_event",
    "unspecified_events",
]
