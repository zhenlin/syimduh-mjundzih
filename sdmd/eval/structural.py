"""Metrics, baselines, paired intervals and gate logic for the v3c structural reader (WP 2a).

The reader is scored on the frozen validation representatives of ``StructuralData``.
Greedy decoding takes the most probable root, then the most probable child at each of
its positions, with ties broken by vocabulary order. Event probabilities come from
``sdmd.model.structural_loss`` and never depend on the decoder.

Every metric is stored as per-representative numerators and denominators. Pooled
metrics divide the summed numerators by the summed denominators. Glyph metrics average
the per-representative ratios. The same arrays give point estimates and the paired
cluster bootstrap, which resamples representatives (one per variant cluster).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from sdmd.eval.component_masks import component_label_map, operator as mmah_operator, top_level_child_tokens
from sdmd.eval.segmentation import fixed_partition_labels, foreground_ari, mean_best_overlap
from sdmd.glyph.sdf import mask_to_sdf
from sdmd.model.structural_loss import FullEvent, PartialEvent, event_log_prob
from sdmd.model.structural_reader import ReaderOutput
from sdmd.structural_data import ATOM, FAMILIAR_MIN_SUPPORT, VALIDATION_SPLITS, StructuralData

TOP_K = 5
GLYPH_SIZE = 128
POOL_SIZE = 32
ROLES = ("left", "right", "top", "bottom", "other")
SUPPORT_BUCKETS = ("0", "1-4", "5-19", "20+")
HALF_LAYOUTS = ("⿰", "⿱")
LAYOUT_SUFFIX = {"⿰": "lr", "⿱": "tb"}
SELECTION_P_WEIGHT = 0.6
SELECTION_F_WEIGHT = 0.4
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261212
MIN_PAIRED_GLYPHS = 30
GATE_LAYOUT = 0.70
GATE_P = 0.50
GATE_F = 0.25
GATE_PAIRWISE = 0.75
MIXED_P_GAIN = 0.03
MIXED_F_LOSS = 0.02
_EPS = 1e-12
_ROLE_NAMES = {"⿰": ("left", "right"), "⿱": ("top", "bottom")}
_POOLED_NAMES = (
    "layout", "layout_any_alternative", "atom_recall", "unseen_child", "ambiguous_any_alternative",
    "exact_all_unique", "attainable", "F",
)
_GLYPH_NAMES = ("P", "P_child_only", "pairwise_P", "pairwise_F")
_HALF_GLYPH_NAMES = ("half_position", "reader_position")
_HALF_POOLED_NAMES = ("half_tuple", "reader_tuple", "half_abstain")


def role_of(root: str, position: int) -> str:
    """Role of a child position: left/right for ⿰, top/bottom for ⿱, otherwise ``other``."""
    names = _ROLE_NAMES.get(root)
    if names is None or position >= len(names):
        return "other"
    return names[position]


def support_bucket(count: int) -> str:
    """Stratum for a child's support within its own role."""
    if count <= 0:
        return "0"
    if count <= 4:
        return "1-4"
    if count <= 19:
        return "5-19"
    return "20+"


@dataclass
class Predictions:
    """Predictions aligned with ``data.rows``. Unscored rows keep ``-1`` or ``None``.

    ``root`` is an operator index. ``children`` holds the greedy child indices of that
    root, with ``-1`` for an absent child. ``query_top`` is ``(R, Q, K)`` child indices
    ranked by each query row, with ``-1`` for none. ``anywhere_top`` is ``(R, K)``
    ranking the vocabulary by anywhere probability, or ``None`` for methods without one.
    ``scores`` maps event keys to log probabilities, ``None`` for unscorable events, or
    is ``None`` when the method has no scores.
    """

    name: str
    root: np.ndarray
    children: list
    query_top: np.ndarray
    anywhere_top: np.ndarray | None = None
    scores: dict | None = None


@dataclass(frozen=True)
class Units:
    """Per-representative numerators and denominators for one metric."""

    num: np.ndarray
    den: np.ndarray
    kind: str  # "pooled" (sum numerators / sum denominators) or "glyph" (mean of ratios)


@dataclass
class SplitUnits:
    split: str
    units: dict[str, Units]
    counts: dict[str, int]
    confusion: np.ndarray
    operators: tuple[str, ...]


class _Accumulator:
    def __init__(self, size: int) -> None:
        self.size = size
        self._data: dict[str, list[Any]] = {}

    def ensure(self, name: str, kind: str = "pooled") -> None:
        if name not in self._data:
            self._data[name] = [np.zeros(self.size), np.zeros(self.size), kind]
        elif self._data[name][2] != kind:
            raise ValueError(f"metric {name!r} changed kind")

    def add(self, name: str, unit: int, num: float, den: float, kind: str = "pooled") -> None:
        self.ensure(name, kind)
        entry = self._data[name]
        entry[0][unit] += float(num)
        entry[1][unit] += float(den)

    def units(self) -> dict[str, Units]:
        return {name: Units(num.copy(), den.copy(), kind) for name, (num, den, kind) in self._data.items()}


def _row_index(data: StructuralData) -> dict[tuple[str, int], int]:
    return {(row["split"], row["codepoint"]): index for index, row in enumerate(data.rows)}


def check_reader(reader: nn.Module, data: StructuralData) -> None:
    """Raise ``ValueError`` unless the reader was built from exactly this vocabulary."""
    operators = tuple(data.vocab["operators"])
    if tuple(reader.operators) != operators:
        raise ValueError("reader operators differ from the structural data vocabulary")
    arity = tuple(int(data.vocab["arity"][op]) for op in operators)
    if tuple(int(a) for a in reader.arity_by_root_index) != arity:
        raise ValueError("reader arities differ from the structural data vocabulary")
    table = [(data.operator_index[root], int(position)) for root, position in data.vocab["query_table"]]
    if [(int(r), int(p)) for r, p in reader.query_table] != table:
        raise ValueError("reader query table differs from the structural data vocabulary")
    if int(reader.num_children) != len(data.vocab["children"]):
        raise ValueError("reader child count differs from the structural data vocabulary")


def _log1mexp(x: Tensor) -> Tensor:
    """Stable ``log(1 - exp(x))`` for ``x <= 0``."""
    small = x > -math.log(2.0)
    return torch.where(small, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def anywhere_log_probs(output: ReaderOutput, reader: nn.Module) -> Tensor:
    """``(B, V)`` log probability that each child appears among a root's direct children.

    This is the vectorised form of :class:`~sdmd.model.structural_loss.AnywhereEvent`:
    ``sum_o r(o) * P(child among the children of o)`` over non-atomic roots, with
    disjoint first-occurrence terms for each position.
    """
    root_logits = output.root_logits.float()
    child_logits = output.child_logits.float()
    log_root = torch.log_softmax(root_logits, dim=-1)
    log_q = torch.log_softmax(child_logits, dim=-1)
    log_not = _log1mexp(log_q)
    terms = []
    for root, count in enumerate(reader.arity_by_root_index):
        if count == 0:
            continue
        rows = [reader.query_index[(root, position)] for position in range(count)]
        lq = log_q[:, rows]
        ln = log_not[:, rows]
        before = torch.cat([torch.zeros_like(ln[:, :1]), torch.cumsum(ln, dim=1)[:, :-1]], dim=1)
        log_first = torch.logsumexp(lq + before, dim=1)
        terms.append(log_root[:, root : root + 1] + log_first)
    if not terms:
        return log_root.new_full((root_logits.shape[0], child_logits.shape[-1]), -math.inf)
    return torch.logsumexp(torch.stack(terms, dim=-1), dim=-1)


def _stable_top(values: np.ndarray, k: int) -> np.ndarray:
    """Top-``k`` indices along the last axis, ties broken by the lower index.

    A vocabulary smaller than ``k`` is padded with ``-1``, so the result always has width ``k``.
    """
    order = np.argsort(-values, axis=-1, kind="stable")[..., :k].astype(np.int64)
    if order.shape[-1] < k:
        pad = np.full(order.shape[:-1] + (k - order.shape[-1],), -1, dtype=np.int64)
        order = np.concatenate([order, pad], axis=-1)
    return order


def _partial_event(data: StructuralData, root: str, position: int, child: str) -> PartialEvent | None:
    root_index = data.operator_index.get(root)
    child_index = data.child_index.get(child)
    if root_index is None or child_index is None:
        return None
    arity = int(data.vocab["arity"][root])
    children = tuple(child_index if index == position else None for index in range(arity))
    return PartialEvent(root_index, children)


def _full_event(data: StructuralData, root: str, children: Sequence[str]) -> FullEvent | None:
    root_index = data.operator_index.get(root)
    indices = [data.child_index.get(child) for child in children]
    if root_index is None or any(index is None for index in indices):
        return None
    return FullEvent(root_index, tuple(int(index) for index in indices))


def _score_requests(data: StructuralData) -> tuple[dict[int, list[tuple[tuple, list]]], dict[tuple, None]]:
    """Event requests keyed by the row whose image they score, plus unscorable keys.

    Keys are ``("P", prompt_id, "own" | "neg")`` and ``("F", codepoint, "own" | "neg")``.
    A negative that does not exist is not requested. Its unmatched count is reported
    by the metrics instead.
    """
    index = _row_index(data)
    by_row: dict[int, list[tuple[tuple, list]]] = defaultdict(list)
    unscorable: dict[tuple, None] = {}
    for query in data.queries:
        split = query["split"]
        root, children = query["label"][0], query["label"][1]
        own_row = index[(split, query["codepoint"])]
        for prompt in query["p_prompts"]:
            prompt_id = prompt["prompt_id"]
            event = _partial_event(data, root, prompt["position"], prompt["child"])
            targets = [(("P", prompt_id, "own"), own_row)]
            negative = query["p_negatives"].get(prompt_id)
            if negative is not None:
                targets.append((("P", prompt_id, "neg"), index[(split, negative)]))
            for key, row in targets:
                if event is None:
                    unscorable[key] = None
                else:
                    by_row[row].append((key, [event]))
        if query["group"] == "F":
            event = _full_event(data, root, children)
            targets = [(("F", query["codepoint"], "own"), own_row)]
            negative = query["f_negative"]
            if negative is not None:
                targets.append((("F", query["codepoint"], "neg"), index[(split, negative)]))
            for key, row in targets:
                if event is None:
                    unscorable[key] = None
                else:
                    by_row[row].append((key, [event]))
    return by_row, unscorable


def _reader_device(reader: nn.Module) -> torch.device:
    for parameter in reader.parameters():
        return parameter.device
    return torch.device("cpu")


def _checked_sdf(sdf: np.ndarray, expected: int) -> np.ndarray:
    array = np.asarray(sdf, dtype=np.float32)
    if array.shape != (expected, 1, GLYPH_SIZE, GLYPH_SIZE):
        raise ValueError(f"sdf_lookup returned {array.shape}, expected {(expected, 1, GLYPH_SIZE, GLYPH_SIZE)}")
    return array


def _score_batch(reader: nn.Module, output: ReaderOutput, batch: Sequence[int],
                 by_row: Mapping[int, list], scores: dict[tuple, float | None]) -> None:
    """Score every request on the batch's images, one round per request slot."""
    pending = [by_row.get(row, []) for row in batch]
    rounds = max((len(requests) for requests in pending), default=0)
    for slot in range(rounds):
        events: list[list] = []
        keys: list[tuple[tuple, int]] = []
        for position, requests in enumerate(pending):
            if slot < len(requests):
                key, alternatives = requests[slot]
                events.append(alternatives)
                keys.append((key, position))
            else:
                events.append([])
        values = event_log_prob(
            output, events, query_index=reader.query_index,
            arity_by_root_index=reader.arity_by_root_index,
        ).detach().cpu().numpy()
        for key, position in keys:
            scores[key] = float(values[position])


def predict_rows(reader: nn.Module, data: StructuralData, sdf_lookup: Callable[[Sequence[int]], np.ndarray], *,
                 device: str | torch.device | None = None, batch_size: int = 128) -> Predictions:
    """Greedy predictions, query rankings, anywhere rankings and event scores for validation rows.

    ``sdf_lookup(cache_indices)`` returns a float32 ``(N, 1, 128, 128)`` array. The reader is
    put in evaluation mode for the call and its previous mode is restored afterwards.
    """
    check_reader(reader, data)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rows = data.rows
    num_rows = len(rows)
    num_queries = len(data.vocab["query_table"])
    root = np.full(num_rows, -1, dtype=np.int64)
    children: list[tuple[int, ...] | None] = [None] * num_rows
    query_top = np.full((num_rows, num_queries, TOP_K), -1, dtype=np.int64)
    anywhere_top = np.full((num_rows, TOP_K), -1, dtype=np.int64)
    scored = [index for index, row in enumerate(rows) if row["split"] in VALIDATION_SPLITS]
    if not scored:
        raise ValueError("the structural data has no validation rows")
    by_row, scores = _score_requests(data)
    scores = dict(scores)
    device = _reader_device(reader) if device is None else torch.device(device)
    was_training = reader.training
    reader.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(scored), batch_size):
                batch = scored[start : start + batch_size]
                sdf = _checked_sdf(sdf_lookup([rows[i]["cache_index"] for i in batch]), len(batch))
                output = reader(torch.as_tensor(sdf, device=device))
                root_logits = output.root_logits.float().cpu().numpy()
                child_logits = output.child_logits.float().cpu().numpy()
                if not (np.isfinite(root_logits).all() and np.isfinite(child_logits).all()):
                    raise ValueError("reader produced non-finite logits")
                anywhere = anywhere_log_probs(output, reader).cpu().numpy()
                top_children = _stable_top(child_logits, TOP_K)
                top_anywhere = _stable_top(anywhere, TOP_K)
                roots = np.argmax(root_logits, axis=1)
                for position, index in enumerate(batch):
                    chosen = int(roots[position])
                    root[index] = chosen
                    children[index] = tuple(
                        int(top_children[position, reader.query_index[(chosen, slot)], 0])
                        for slot in range(int(reader.arity_by_root_index[chosen]))
                    )
                query_top[batch] = top_children
                anywhere_top[batch] = top_anywhere
                _score_batch(reader, output, batch, by_row, scores)
    finally:
        reader.train(was_training)
    return Predictions("reader", root, children, query_top, anywhere_top, scores)


def _child_or_minus(name: str | None, data: StructuralData) -> int:
    return -1 if name is None else int(data.child_index[name])


def modal_predictions(data: StructuralData) -> Predictions:
    """Image-free baseline: the modal root and the modal child for each operator-position."""
    vocab = data.vocab
    rows = data.rows
    num_queries = len(vocab["query_table"])
    modal_root = vocab["modal_root"]
    root_index = int(data.operator_index[modal_root])
    kids = tuple(
        _child_or_minus(vocab["modal_child"].get(modal_root, {}).get(str(position)), data)
        for position in range(int(vocab["arity"][modal_root]))
    )
    query_top = np.full((len(rows), num_queries, 1), -1, dtype=np.int64)
    for query_row, (root, position) in enumerate(vocab["query_table"]):
        query_top[:, query_row, 0] = _child_or_minus(vocab["modal_child"].get(root, {}).get(str(position)), data)
    root = np.full(len(rows), -1, dtype=np.int64)
    children: list[tuple[int, ...] | None] = [None] * len(rows)
    for index, row in enumerate(rows):
        if row["split"] in VALIDATION_SPLITS:
            root[index] = root_index
            children[index] = kids
    return Predictions("modal", root, children, query_top, None, None)


def _pooled_ink(sdf_lookup: Callable[[Sequence[int]], np.ndarray], cache_indices: Sequence[int],
                batch_size: int) -> np.ndarray:
    """Area-pooled 32 x 32 binary ink, flattened, for each cache index."""
    cache_indices = list(cache_indices)
    out = np.zeros((len(cache_indices), POOL_SIZE * POOL_SIZE), dtype=np.float32)
    factor = GLYPH_SIZE // POOL_SIZE
    for start in range(0, len(cache_indices), batch_size):
        chunk = cache_indices[start : start + batch_size]
        sdf = _checked_sdf(sdf_lookup(chunk), len(chunk))
        ink = (sdf[:, 0] > 0).astype(np.float32)
        pooled = ink.reshape(len(chunk), POOL_SIZE, factor, POOL_SIZE, factor).mean(axis=(2, 4))
        out[start : start + len(chunk)] = pooled.reshape(len(chunk), -1)
    return out


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def nearest_copy_predictions(data: StructuralData, sdf_lookup: Callable[[Sequence[int]], np.ndarray], *,
                             batch_size: int = 512) -> Predictions:
    """Full-image retrieval baseline: copy the tuple of the nearest training glyph.

    Similarity is the cosine of 32 x 32 area-pooled binary ink. Ties go to the lowest
    codepoint. Ambiguous training rows use their lexicographically first alternative.
    A blank validation glyph has zero similarity to every training glyph, so it copies
    the lowest-codepoint training tuple.
    """
    rows = data.rows
    train = sorted(
        (index for index, row in enumerate(rows) if row["split"] == "train" and row["alternatives"]),
        key=lambda index: rows[index]["codepoint"],
    )
    pool = _normalise_rows(_pooled_ink(sdf_lookup, [rows[i]["cache_index"] for i in train], batch_size))
    pool_labels = [rows[i]["alternatives"][0] for i in train]
    validation = [index for index, row in enumerate(rows) if row["split"] in VALIDATION_SPLITS]
    num_queries = len(data.vocab["query_table"])
    root = np.full(len(rows), -1, dtype=np.int64)
    children: list[tuple[int, ...] | None] = [None] * len(rows)
    query_top = np.full((len(rows), num_queries, 1), -1, dtype=np.int64)
    for start in range(0, len(validation), batch_size):
        batch = validation[start : start + batch_size]
        vectors = _normalise_rows(_pooled_ink(sdf_lookup, [rows[i]["cache_index"] for i in batch], batch_size))
        best = np.argmax(vectors @ pool.T, axis=1)
        for position, index in enumerate(batch):
            label_root, label_kids = pool_labels[int(best[position])]
            root[index] = data.operator_index[label_root]
            children[index] = tuple(_child_or_minus(child, data) for child in label_kids)
            for query_row, (query_root, query_position) in enumerate(data.vocab["query_table"]):
                if query_root == label_root and query_position < len(label_kids):
                    query_top[index, query_row, 0] = data.child_index[label_kids[query_position]]
    return Predictions("nearest_copy", root, children, query_top, None, None)


def _half_slices(layout: str, position: int) -> tuple[slice, slice]:
    half = GLYPH_SIZE // 2
    if layout == "⿰":
        return (slice(0, GLYPH_SIZE), slice(0, half) if position == 0 else slice(half, GLYPH_SIZE))
    return (slice(0, half) if position == 0 else slice(half, GLYPH_SIZE), slice(0, GLYPH_SIZE))


def _tight_half_vector(ink: np.ndarray, layout: str, position: int) -> np.ndarray | None:
    """Unit-norm 32 x 32 area-pooled tight crop of one fixed half, or ``None`` when blank."""
    rows_slice, cols_slice = _half_slices(layout, position)
    part = ink[rows_slice, cols_slice]
    occupied_rows = np.flatnonzero(part.any(axis=1))
    occupied_cols = np.flatnonzero(part.any(axis=0))
    if occupied_rows.size == 0 or occupied_cols.size == 0:
        return None
    crop = np.ascontiguousarray(
        part[occupied_rows[0] : occupied_rows[-1] + 1, occupied_cols[0] : occupied_cols[-1] + 1],
        dtype=np.float32,
    )
    pooled = functional.adaptive_avg_pool2d(torch.from_numpy(crop)[None, None], (POOL_SIZE, POOL_SIZE))
    vector = pooled.reshape(-1).numpy().astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return None
    return vector / norm


def fixed_half_children(data: StructuralData, sdf_lookup: Callable[[Sequence[int]], np.ndarray], *,
                        batch_size: int = 256) -> np.ndarray:
    """Fixed-half retrieval given the true layout.

    For each ⿰/⿱ representative with a unique label, each position is retrieved from the
    same fixed half of the training glyphs with the same layout. The retrieved child is
    the child at that position in the glyph's first alternative with that layout. Blank
    crops abstain (``-1``). Ties go to the lowest codepoint. Returns ``(R, 2)`` child
    indices, with ``-1`` for rows that are not scored.
    """
    rows = data.rows
    train = sorted(
        (index for index, row in enumerate(rows) if row["split"] == "train" and row["alternatives"]),
        key=lambda index: rows[index]["codepoint"],
    )
    pool_vectors: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    pool_children: dict[tuple[str, int], list[int]] = defaultdict(list)
    for start in range(0, len(train), batch_size):
        chunk = train[start : start + batch_size]
        sdf = _checked_sdf(sdf_lookup([rows[i]["cache_index"] for i in chunk]), len(chunk))
        ink = sdf[:, 0] > 0
        for position_in_chunk, index in enumerate(chunk):
            alternatives = rows[index]["alternatives"]
            for layout in HALF_LAYOUTS:
                label = next((alt for alt in alternatives if alt[0] == layout), None)
                if label is None or len(label[1]) != 2:
                    continue
                for position in (0, 1):
                    vector = _tight_half_vector(ink[position_in_chunk], layout, position)
                    if vector is None:
                        continue
                    pool_vectors[(layout, position)].append(vector)
                    pool_children[(layout, position)].append(int(data.child_index[label[1][position]]))
    matrices = {key: np.stack(vectors) for key, vectors in pool_vectors.items() if vectors}
    result = np.full((len(rows), 2), -1, dtype=np.int64)
    queries = [
        index for index, row in enumerate(rows)
        if row["split"] in VALIDATION_SPLITS and row["representative"]
        and len(row["alternatives"]) == 1 and row["alternatives"][0][0] in HALF_LAYOUTS
    ]
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        sdf = _checked_sdf(sdf_lookup([rows[i]["cache_index"] for i in chunk]), len(chunk))
        ink = sdf[:, 0] > 0
        for position_in_chunk, index in enumerate(chunk):
            layout = rows[index]["alternatives"][0][0]
            for position in (0, 1):
                vector = _tight_half_vector(ink[position_in_chunk], layout, position)
                matrix = matrices.get((layout, position))
                if vector is None or matrix is None:
                    continue
                best = int(np.argmax(matrix @ vector))
                result[index, position] = pool_children[(layout, position)][best]
    return result


def _value(units: Units | None) -> dict[str, Any]:
    if units is None:
        return {"value": None, "eligible": 0, "denominator": 0.0}
    eligible = int(np.count_nonzero(units.den > 0))
    if eligible == 0:
        return {"value": None, "eligible": 0, "denominator": 0.0}
    if units.kind == "pooled":
        value = float(units.num.sum() / units.den.sum())
    else:
        mask = units.den > 0
        value = float(np.mean(units.num[mask] / units.den[mask]))
    return {"value": value, "eligible": eligible, "denominator": float(units.den.sum())}


def _ensure_core(acc: _Accumulator, predictions: Predictions, half: bool) -> None:
    for name in _POOLED_NAMES:
        acc.ensure(name, "pooled")
    for name in _GLYPH_NAMES:
        if name.startswith("pairwise") and predictions.scores is None:
            continue
        acc.ensure(name, "glyph")
    for role in ROLES:
        acc.ensure(f"P_role_{role}", "glyph")
        acc.ensure(f"role_top1_{role}", "pooled")
        acc.ensure(f"role_top5_{role}", "pooled")
        acc.ensure(f"role_unseen_{role}", "pooled")
    for bucket in SUPPORT_BUCKETS:
        acc.ensure(f"P_support_{bucket}", "glyph")
    if predictions.anywhere_top is not None:
        acc.ensure("anywhere_at1", "glyph")
        acc.ensure("anywhere_at5", "glyph")
    if half:
        for name in _HALF_GLYPH_NAMES:
            acc.ensure(name, "glyph")
            for layout in HALF_LAYOUTS:
                acc.ensure(f"{name}_{LAYOUT_SUFFIX[layout]}", "glyph")
        for name in _HALF_POOLED_NAMES:
            acc.ensure(name, "pooled")
            for layout in HALF_LAYOUTS:
                acc.ensure(f"{name}_{LAYOUT_SUFFIX[layout]}", "pooled")


def split_units(data: StructuralData, predictions: Predictions, split: str, *,
                half_children: np.ndarray | None = None) -> SplitUnits:
    """Per-representative metric units for one validation split."""
    if split not in VALIDATION_SPLITS:
        raise ValueError(f"unknown validation split {split!r}")
    rows = data.rows
    operators = tuple(data.vocab["operators"])
    vocab_children = data.vocab["children"]
    support = data.vocab["support"]
    support_by_role = data.vocab["support_by_role"]
    reps = [index for index, row in enumerate(rows) if row["split"] == split and row["representative"]]
    if not reps:
        raise ValueError(f"{split} has no representatives")
    queries = {query["codepoint"]: query for query in data.queries if query["split"] == split}
    scores = predictions.scores
    top_k = int(predictions.query_top.shape[-1])
    acc = _Accumulator(len(reps))
    _ensure_core(acc, predictions, half_children is not None)
    counts: Counter[str] = Counter()
    confusion = np.zeros((len(operators), len(operators)), dtype=np.int64)

    for unit, index in enumerate(reps):
        row = rows[index]
        if predictions.root[index] < 0 or predictions.children[index] is None:
            raise ValueError(f"representative U+{row['codepoint']:04X} has no prediction")
        pred_root = operators[int(predictions.root[index])]
        pred_kids = tuple(None if c < 0 else vocab_children[c] for c in predictions.children[index])
        alternatives = [(alt[0], tuple(alt[1])) for alt in row["alternatives"]]
        if not alternatives:
            counts["unlabelled"] += 1
            continue
        counts["labelled"] += 1

        if len(alternatives) == 1:
            counts["unique_labelled"] += 1
            true_root, true_kids = alternatives[0]
            acc.add("layout", unit, pred_root == true_root, 1)
            if true_root in data.operator_index:
                confusion[data.operator_index[true_root], data.operator_index[pred_root]] += 1
            else:
                counts["unseen_root"] += 1
            if true_root == ATOM:
                acc.add("atom_recall", unit, pred_root == ATOM, 1)
            unseen = sum(support.get(child, 0) == 0 for child in true_kids)
            if true_kids:
                acc.add("unseen_child", unit, unseen, len(true_kids))
        else:
            counts["ambiguous"] += 1
            acc.add("layout_any_alternative", unit, any(root == pred_root for root, _ in alternatives), 1)
            acc.add("ambiguous_any_alternative", unit,
                    any(root == pred_root and kids == pred_kids for root, kids in alternatives), 1)

        if predictions.anywhere_top is not None:
            familiar = sorted({child for _, kids in alternatives for child in kids
                               if support.get(child, 0) >= FAMILIAR_MIN_SUPPORT})
            if familiar:
                top = [int(value) for value in predictions.anywhere_top[index]]
                hits1 = sum(data.child_index[child] == top[0] for child in familiar)
                hits5 = sum(data.child_index[child] in top[:TOP_K] for child in familiar)
                acc.add("anywhere_at1", unit, hits1, len(familiar), "glyph")
                acc.add("anywhere_at5", unit, hits5, len(familiar), "glyph")
                counts["anywhere_glyphs"] += 1
                counts["anywhere_pairs"] += len(familiar)

        if half_children is not None and len(alternatives) == 1 and alternatives[0][0] in HALF_LAYOUTS:
            layout, kids = alternatives[0]
            suffix = LAYOUT_SUFFIX[layout]
            half_hits = reader_hits = abstain = 0
            both_half = both_reader = True
            for position, child in enumerate(kids):
                target = data.child_index.get(child, -2)
                half_value = int(half_children[index, position])
                hit_half = half_value == target
                query_row = data.query_index.get((layout, position))
                reader_value = int(predictions.query_top[index, query_row, 0]) if query_row is not None else -1
                hit_reader = reader_value == target
                half_hits += hit_half
                reader_hits += hit_reader
                abstain += half_value < 0
                both_half &= hit_half
                both_reader &= hit_reader
                counts["half_positions"] += 1
            for name, hits, value_tuple in (("half_position", half_hits, both_half),
                                            ("reader_position", reader_hits, both_reader)):
                acc.add(name, unit, hits, len(kids), "glyph")
                acc.add(f"{name}_{suffix}", unit, hits, len(kids), "glyph")
            acc.add("half_tuple", unit, both_half, 1)
            acc.add("reader_tuple", unit, both_reader, 1)
            acc.add(f"half_tuple_{suffix}", unit, both_half, 1)
            acc.add(f"reader_tuple_{suffix}", unit, both_reader, 1)
            acc.add("half_abstain", unit, abstain, len(kids))
            acc.add(f"half_abstain_{suffix}", unit, abstain, len(kids))

        query = queries.get(row["codepoint"])
        if query is None:
            continue
        counts["queries"] += 1
        q_root = query["label"][0]
        q_kids = tuple(query["label"][1])
        exact = pred_root == q_root and pred_kids == q_kids
        acc.add("exact_all_unique", unit, exact, 1)
        attainable = q_root in data.operator_index and all(child in data.child_index for child in q_kids)
        acc.add("attainable", unit, attainable, 1)
        group = query["group"]
        counts[f"queries_{group}"] += 1
        if group == "F":
            acc.add("F", unit, exact, 1)

        for position, child in enumerate(q_kids):
            role = role_of(q_root, position)
            child_index = data.child_index.get(child)
            query_row = data.query_index.get((q_root, position))
            if child_index is None:
                acc.add(f"role_unseen_{role}", unit, 1, 1)
            else:
                acc.add(f"role_unseen_{role}", unit, 0, 1)
            if query_row is None or child_index is None:
                acc.add(f"role_top1_{role}", unit, 0, 1)
                if top_k >= TOP_K:
                    acc.add(f"role_top5_{role}", unit, 0, 1)
                continue
            ranked = [int(value) for value in predictions.query_top[index, query_row]]
            acc.add(f"role_top1_{role}", unit, ranked[0] == child_index, 1)
            if top_k >= TOP_K:
                acc.add(f"role_top5_{role}", unit, child_index in ranked[:TOP_K], 1)

        if query["p_prompts"]:
            counts["P_queries"] += 1
            pieces = {"wr": [0.0, 0], "co": [0.0, 0]}
            roles: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
            buckets: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
            for prompt in query["p_prompts"]:
                position = int(prompt["position"])
                child = prompt["child"]
                child_hit = position < len(pred_kids) and pred_kids[position] == child
                root_hit = pred_root == q_root
                bucket = support_bucket(int(support_by_role.get(q_root, {}).get(str(position), {}).get(child, 0)))
                pieces["wr"][0] += float(root_hit and child_hit)
                pieces["wr"][1] += 1
                pieces["co"][0] += float(child_hit)
                pieces["co"][1] += 1
                roles[prompt["role"]][0] += float(root_hit and child_hit)
                roles[prompt["role"]][1] += 1
                buckets[bucket][0] += float(root_hit and child_hit)
                buckets[bucket][1] += 1
                counts["P_prompts"] += 1
            acc.add("P", unit, *pieces["wr"], "glyph")
            acc.add("P_child_only", unit, *pieces["co"], "glyph")
            for role, (num, den) in roles.items():
                acc.add(f"P_role_{role}", unit, num, den, "glyph")
            for bucket, (num, den) in buckets.items():
                acc.add(f"P_support_{bucket}", unit, num, den, "glyph")

            if scores is not None:
                pair_sum, pair_n = 0.0, 0
                for prompt in query["p_prompts"]:
                    prompt_id = prompt["prompt_id"]
                    if query["p_negatives"].get(prompt_id) is None:
                        counts["unmatched_P"] += 1
                        continue
                    own = scores[("P", prompt_id, "own")]
                    negative = scores[("P", prompt_id, "neg")]
                    if own is None or negative is None:
                        counts["impossible_P"] += 1
                        continue
                    if own == negative:
                        counts["ties_P"] += 1
                    pair_sum += 1.0 if own > negative else (0.5 if own == negative else 0.0)
                    pair_n += 1
                    counts["pairs_P"] += 1
                acc.add("pairwise_P", unit, pair_sum, pair_n, "glyph")

        if group == "F" and scores is not None:
            negative = query["f_negative"]
            if negative is None:
                counts["unmatched_F"] += 1
            else:
                own = scores[("F", query["codepoint"], "own")]
                other = scores[("F", query["codepoint"], "neg")]
                if own is None or other is None:
                    counts["impossible_F"] += 1
                else:
                    if own == other:
                        counts["ties_F"] += 1
                    value = 1.0 if own > other else (0.5 if own == other else 0.0)
                    acc.add("pairwise_F", unit, value, 1, "glyph")
                    counts["pairs_F"] += 1

    counts.setdefault("representatives", len(reps))
    return SplitUnits(split, acc.units(), dict(counts), confusion, operators)


def summarise_split(split_units_: SplitUnits) -> dict[str, Any]:
    """Point estimates, eligible counts and denominators for one split."""
    values = {name: _value(units) for name, units in split_units_.units.items()}

    def get(name: str) -> dict[str, Any]:
        return values.get(name, _value(None))

    operators = list(split_units_.operators)
    per_root: dict[str, dict[str, Any]] = {}
    recalls: list[float] = []
    for position, root in enumerate(operators):
        total = int(split_units_.confusion[position].sum())
        if total == 0:
            per_root[root] = {"value": None, "eligible": 0}
            continue
        recall = float(split_units_.confusion[position, position] / total)
        per_root[root] = {"value": recall, "eligible": total}
        recalls.append(recall)
    summary: dict[str, Any] = {
        "split": split_units_.split,
        "counts": dict(split_units_.counts),
        "layout": get("layout"),
        "layout_any_alternative": get("layout_any_alternative"),
        "macro_recall": {"value": float(np.mean(recalls)) if recalls else None,
                         "roots": len(recalls), "per_root": per_root},
        "confusion": {"labels": operators, "counts": split_units_.confusion.tolist()},
        "atom_recall": get("atom_recall"),
        "unseen_child_positions": get("unseen_child"),
        "P": {
            "score": get("P"),
            "child_only": get("P_child_only"),
            "by_role": {role: get(f"P_role_{role}") for role in ROLES},
            "by_support": {bucket: get(f"P_support_{bucket}") for bucket in SUPPORT_BUCKETS},
            "pairwise": get("pairwise_P"),
        },
        "F": {
            "score": get("F"),
            "pairwise": get("pairwise_F"),
            "exact_all_unique": get("exact_all_unique"),
            "attainable_coverage": get("attainable"),
            "role_top1": {role: get(f"role_top1_{role}") for role in ROLES},
            "role_top5": {role: get(f"role_top5_{role}") for role in ROLES},
            "role_unseen_child": {role: get(f"role_unseen_{role}") for role in ROLES},
            "ambiguous_any_alternative": get("ambiguous_any_alternative"),
        },
        "anywhere": {"recall_at_1": get("anywhere_at1"), "recall_at_5": get("anywhere_at5")},
    }
    if "half_position" in split_units_.units:
        summary["fixed_half"] = {
            "position": get("half_position"),
            "reader_position": get("reader_position"),
            "tuple": get("half_tuple"),
            "reader_tuple": get("reader_tuple"),
            "abstain": get("half_abstain"),
            "by_layout": {
                LAYOUT_SUFFIX[layout]: {
                    "position": get(f"half_position_{LAYOUT_SUFFIX[layout]}"),
                    "reader_position": get(f"reader_position_{LAYOUT_SUFFIX[layout]}"),
                    "tuple": get(f"half_tuple_{LAYOUT_SUFFIX[layout]}"),
                    "reader_tuple": get(f"reader_tuple_{LAYOUT_SUFFIX[layout]}"),
                    "abstain": get(f"half_abstain_{LAYOUT_SUFFIX[layout]}"),
                }
                for layout in HALF_LAYOUTS
            },
        }
    return summary


def aggregate_metrics(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Unweighted means of the split P and F scores, and the selection score.

    A value is ``None`` when no split measures it. When only some splits measure it, the
    mean is over the measured splits, and ``measured_splits`` records which.
    """
    def mean_of(values: list[float | None]) -> tuple[float | None, int]:
        measured = [value for value in values if value is not None]
        return (float(np.mean(measured)) if measured else None), len(measured)

    p_value, p_count = mean_of([s["P"]["score"]["value"] for s in summaries.values()])
    f_value, f_count = mean_of([s["F"]["score"]["value"] for s in summaries.values()])
    selection = None
    if p_value is not None and f_value is not None:
        selection = SELECTION_P_WEIGHT * p_value + SELECTION_F_WEIGHT * f_value
    return {
        "P": p_value,
        "F": f_value,
        "selection_score": selection,
        "measured_splits": {"P": p_count, "F": f_count},
    }


def evaluate_predictions(data: StructuralData, predictions: Predictions, *,
                         half_children: np.ndarray | None = None) -> tuple[dict[str, Any], dict[str, SplitUnits]]:
    """Summaries for both validation splits, the aggregate scores and the per-split units."""
    units = {split: split_units(data, predictions, split, half_children=half_children)
             for split in VALIDATION_SPLITS}
    summaries = {split: summarise_split(units[split]) for split in VALIDATION_SPLITS}
    metrics: dict[str, Any] = dict(summaries)
    metrics.update(aggregate_metrics(summaries))
    return metrics, units


def validation_metrics(reader: nn.Module, data: StructuralData,
                       sdf_lookup: Callable[[Sequence[int]], np.ndarray], *,
                       device: str | torch.device | None = None, batch_size: int = 128) -> dict[str, Any]:
    """Validation metrics for a reader. Keys: ``val_in``, ``val_ood``, ``P``, ``F``, ``selection_score``."""
    predictions = predict_rows(reader, data, sdf_lookup, device=device, batch_size=batch_size)
    metrics, _ = evaluate_predictions(data, predictions)
    return metrics


def selection_key(metrics: Mapping[str, Any], epoch: int) -> tuple[float, float, int]:
    """Sort key for checkpoints, larger is better: selection score, then F, then earlier epoch."""
    score = metrics.get("selection_score")
    f_score = metrics.get("F")
    return (
        float("-inf") if score is None else float(score),
        float("-inf") if f_score is None else float(f_score),
        -int(epoch),
    )


def _draw_values(units: Units, indices: np.ndarray) -> np.ndarray:
    num = units.num[indices]
    den = units.den[indices]
    if units.kind == "pooled":
        total = den.sum(axis=1)
        safe = np.where(total > 0, total, 1.0)
        return np.where(total > 0, num.sum(axis=1) / safe, np.nan)
    mask = den > 0
    ratios = np.where(mask, num / np.where(mask, den, 1.0), 0.0).sum(axis=1)
    count = mask.sum(axis=1)
    return np.where(count > 0, ratios / np.maximum(count, 1), np.nan)


def paired_cluster_bootstrap(units_a: Units, units_b: Units, *, draws: int = BOOTSTRAP_DRAWS,
                             seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Paired bootstrap of ``B - A``, resampling representatives with replacement.

    Both arms share the resampled indices. Draws in which either arm has no eligible
    representative are dropped. The estimate and interval are fractions in ``[-1, 1]``.
    """
    if units_a.num.shape != units_b.num.shape or units_a.kind != units_b.kind:
        raise ValueError("paired bootstrap needs identically shaped units")
    size = units_a.num.shape[0]
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, size, size=(draws, size))
    values_a = _draw_values(units_a, indices)
    values_b = _draw_values(units_b, indices)
    difference = values_b - values_a
    valid = difference[np.isfinite(difference)]
    point_a = _value(units_a)["value"]
    point_b = _value(units_b)["value"]
    estimate = None if point_a is None or point_b is None else point_b - point_a
    if valid.size >= 2:
        low, high = np.percentile(valid, [2.5, 97.5])
        low, high = float(low), float(high)
    else:
        low = high = None
    return {
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "valid_draws": int(valid.size),
        "draws": int(draws),
        "seed": int(seed),
    }


def mixed_vs_full(full_metrics: Mapping[str, Any], mixed_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Provisional rule: keep mixed supervision only if P gains at least 3 pp and F loses at most 2 pp."""
    p_full, p_mixed = full_metrics.get("P"), mixed_metrics.get("P")
    f_full, f_mixed = full_metrics.get("F"), mixed_metrics.get("F")
    if None in (p_full, p_mixed, f_full, f_mixed):
        return {"retained": "full", "outcome": "unmeasured", "P_gain_pp": None, "F_loss_pp": None,
                "rule": "P gain of at least 3 pp and F loss of at most 2 pp"}
    gain = p_mixed - p_full
    loss = f_full - f_mixed
    keep_mixed = gain >= MIXED_P_GAIN - _EPS and loss <= MIXED_F_LOSS + _EPS
    return {
        "retained": "mixed" if keep_mixed else "full",
        "outcome": "measured",
        "P_gain_pp": 100.0 * gain,
        "F_loss_pp": 100.0 * loss,
        "rule": "P gain of at least 3 pp and F loss of at most 2 pp",
    }


def choose_selected(dino: tuple[str, Mapping[str, Any]], random_init: tuple[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Pick the retained arm with the larger selection score. An exact tie goes to random initialisation."""
    dino_letter, dino_metrics = dino
    random_letter, random_metrics = random_init
    dino_score = dino_metrics.get("selection_score")
    random_score = random_metrics.get("selection_score")
    if dino_score is None and random_score is None:
        return {"selected": None, "outcome": "unmeasured"}
    if random_score is None or (dino_score is not None and dino_score > random_score):
        selected, init = dino_letter, "dino"
    else:
        selected, init = random_letter, "random"
    return {"selected": selected, "init": init, "outcome": "measured",
            "selection_scores": {dino_letter: dino_score, random_letter: random_score}}


def _check(name: str, observed: float | None, count: int, threshold: float | None, *,
           minimum: int, strict: bool = False) -> dict[str, Any]:
    """One gate check. ``observed >= threshold`` passes, or ``>`` when ``strict``.

    A missing observation, a missing threshold or too little support is unmeasured.
    """
    if observed is None or threshold is None or count < minimum:
        outcome = "unmeasured"
    elif strict:
        outcome = "pass" if observed > threshold else "fail"
    else:
        outcome = "pass" if observed >= threshold else "fail"
    return {"check": name, "observed": observed, "threshold": threshold, "n": count, "outcome": outcome}


def gate_g_sr(splits: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Gate G-SR on each validation split.

    ``splits[split]`` needs ``layout``, ``P``, ``F`` and ``pairwise`` as ``{"value", "eligible"}``,
    plus ``image_free_P`` and ``retrieval_P`` as the baseline P values. A missing value is
    unmeasured. Pairwise needs at least 30 paired glyphs. Any failure fails the gate.
    Otherwise any unmeasured check leaves it unmeasured.
    """
    report: dict[str, Any] = {}
    outcomes: list[str] = []
    for split, values in splits.items():
        p_value, p_count = values["P"]["value"], values["P"]["eligible"]
        checks = [
            _check("layout_accuracy", values["layout"]["value"], values["layout"]["eligible"],
                   GATE_LAYOUT, minimum=1),
            _check("P", p_value, p_count, GATE_P, minimum=1),
            _check("F", values["F"]["value"], values["F"]["eligible"], GATE_F, minimum=1),
            _check("pairwise_P", values["pairwise"]["value"], values["pairwise"]["eligible"],
                   GATE_PAIRWISE, minimum=MIN_PAIRED_GLYPHS),
            _check("P_above_image_free", p_value, p_count, values.get("image_free_P"),
                   minimum=1, strict=True),
            _check("P_above_retrieval", p_value, p_count, values.get("retrieval_P"),
                   minimum=1, strict=True),
        ]
        report[split] = checks
        outcomes.extend(check["outcome"] for check in checks)
    if any(outcome == "fail" for outcome in outcomes):
        overall = "fail"
    elif any(outcome == "unmeasured" for outcome in outcomes):
        overall = "unmeasured"
    else:
        overall = "pass"
    return {"outcome": overall, "splits": report}


def fixed_half_flags(fixed_half: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Splits where the fixed-half retrieval beats the reader on per-position accuracy."""
    flags = []
    for split, values in fixed_half.items():
        fixed = values["position"]["value"]
        reader = values["reader_position"]["value"]
        if fixed is not None and reader is not None and fixed > reader:
            flags.append(split)
    return flags


def movable_cut_labels(ink: np.ndarray, *, allow_horizontal: bool) -> np.ndarray | None:
    """Two-region straight cut of the raw glyph, minimising ``(1 + broken) / (p (1 - p))``.

    ``p`` is the ink share on the first side and ``broken`` counts ink adjacencies that
    the cut separates. Vertical cuts are considered first, so exact ties keep the vertical
    cut. Returns labels 1 and 2 over the whole glyph, or ``None`` for blank ink.
    """
    mask = np.asarray(ink, dtype=bool)
    if mask.shape != (GLYPH_SIZE, GLYPH_SIZE):
        raise ValueError(f"ink must have shape ({GLYPH_SIZE}, {GLYPH_SIZE})")
    total = int(mask.sum())
    if total == 0:
        return None
    best: tuple[float, str, int] | None = None
    for cut in range(1, GLYPH_SIZE):
        left = int(mask[:, :cut].sum())
        if left in (0, total):
            continue
        share = left / total
        broken = int(np.count_nonzero(mask[:, cut - 1] & mask[:, cut]))
        cost = (1 + broken) / (share * (1 - share))
        if best is None or cost < best[0]:
            best = (cost, "vertical", cut)
    if allow_horizontal:
        for cut in range(1, GLYPH_SIZE):
            top = int(mask[:cut].sum())
            if top in (0, total):
                continue
            share = top / total
            broken = int(np.count_nonzero(mask[cut - 1] & mask[cut]))
            cost = (1 + broken) / (share * (1 - share))
            if best is None or cost < best[0]:
                best = (cost, "horizontal", cut)
    if best is None:
        return None
    rows, cols = np.mgrid[0:GLYPH_SIZE, 0:GLYPH_SIZE]
    if best[1] == "vertical":
        return np.where(cols < best[2], 1, 2).astype(np.int64)
    return np.where(rows < best[2], 1, 2).astype(np.int64)


def expand_mask_4x(mask: np.ndarray) -> np.ndarray:
    """Nearest-neighbour 4x expansion of a 128 px binary mask to 512 px."""
    array = np.asarray(mask, dtype=bool)
    return np.repeat(np.repeat(array, 4, axis=0), 4, axis=1)


def _mean_stat(values: Sequence[float]) -> dict[str, Any]:
    return {"value": float(np.mean(values)) if values else None, "n": len(values)}


@dataclass
class _Entry:
    codepoint: int
    root: str
    children: list[str]
    ink: np.ndarray
    labels: np.ndarray
    image: np.ndarray


def _localisation_entries(data: StructuralData, sdf_lookup: Callable[[Sequence[int]], np.ndarray],
                          mmah: Mapping[str, tuple[dict, dict]], split: str, batch_size: int,
                          ) -> tuple[list[_Entry], Counter[str], int]:
    """Glyphs of one split whose MMAH operator, child strings and groups all match the label."""
    rows = data.rows
    reps = [index for index, row in enumerate(rows)
            if row["split"] == split and row["representative"] and len(row["alternatives"]) == 1]
    exclusions: Counter[str] = Counter()
    candidates = []
    for index in reps:
        row = rows[index]
        root, kids = row["alternatives"][0]
        char = chr(row["codepoint"])
        if char not in mmah:
            exclusions["no_mmah_record"] += 1
            continue
        record, graphic = mmah[char]
        tokens = top_level_child_tokens(record)
        if tokens is None:
            exclusions["no_operator_decomposition"] += 1
            continue
        if mmah_operator(record) != root:
            exclusions["operator_mismatch"] += 1
            continue
        if tokens != list(kids):
            exclusions["child_mismatch"] += 1
            continue
        if (root, 0) not in data.query_index:
            exclusions["root_unseen"] += 1
            continue
        candidates.append((index, record, graphic, root, list(kids)))
    entries: list[_Entry] = []
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        sdf = _checked_sdf(sdf_lookup([rows[c[0]]["cache_index"] for c in chunk]), len(chunk))
        for (index, record, graphic, root, kids), image in zip(chunk, sdf, strict=True):
            ink = image[0] > 0
            labels, keys = component_label_map(record, graphic, ink, return_keys=True)
            if labels is None or keys != list(range(len(kids))):
                exclusions["groups_missing"] += 1
                continue
            entries.append(_Entry(rows[index]["codepoint"], root, kids, ink,
                                  np.asarray(labels, dtype=np.int64), image[0].copy()))
    return entries, exclusions, len(reps)


def localisation_metrics(reader: nn.Module, data: StructuralData,
                         sdf_lookup: Callable[[Sequence[int]], np.ndarray],
                         mmah: Mapping[str, tuple[dict, dict]], *,
                         device: str | torch.device | None = None, batch_size: int = 32,
                         erasure: bool = True) -> dict[str, Any]:
    """Diagnostic localisation against Make Me a Hanzi groups. Never used for selection.

    Attention role maps are averaged over heads for the reference root's queries, upsampled
    to 128 px and assigned to ink by argmax. They are compared with the reference groups
    by foreground ARI and mean best overlap. Fixed halves (horizontal for ⿱, otherwise
    vertical) and movable cuts of the raw glyph are compared the same way.

    Erasure sensitivity runs on binary F queries. Each group is erased in turn, and the
    requested child's partial log probability is compared with the control. Control and
    erased masks use the same 4x expansion and ``mask_to_sdf``.
    """
    check_reader(reader, data)
    device = _reader_device(reader) if device is None else torch.device(device)
    grid = int(reader.grid)
    f_keys = {(query["split"], query["codepoint"]) for query in data.queries if query["group"] == "F"}
    results: dict[str, Any] = {}
    was_training = reader.training
    reader.eval()
    try:
        for split in VALIDATION_SPLITS:
            entries, exclusions, candidates = _localisation_entries(
                data, sdf_lookup, mmah, split, batch_size)
            methods: dict[str, list[tuple[float | None, float | None]]] = {
                "attention": [], "fixed_halves": [], "movable_vertical": [], "movable_vertical_or_horizontal": [],
            }
            with torch.no_grad():
                for start in range(0, len(entries), batch_size):
                    chunk = entries[start : start + batch_size]
                    sdf = np.stack([entry.image[None] for entry in chunk]).astype(np.float32)
                    output = reader(torch.as_tensor(sdf, device=device), return_attention=True)
                    attention = output.attention.float().mean(dim=1).cpu().numpy()
                    for position, entry in enumerate(chunk):
                        query_rows = [data.query_index[(entry.root, slot)] for slot in range(len(entry.children))]
                        maps = attention[position, query_rows].reshape(len(query_rows), grid, grid)
                        upsampled = functional.interpolate(
                            torch.from_numpy(maps)[None], size=(GLYPH_SIZE, GLYPH_SIZE),
                            mode="bilinear", align_corners=False,
                        )[0].numpy()
                        predicted = np.where(entry.ink, np.argmax(upsampled, axis=0) + 1, 0)
                        methods["attention"].append(_pair_scores(predicted, entry))
                        kind = "horizontal-halves" if entry.root == "⿱" else "vertical-halves"
                        fixed = np.where(entry.ink, fixed_partition_labels(kind, entry.ink), 0)
                        methods["fixed_halves"].append(_pair_scores(fixed, entry))
                        for name, allow in (("movable_vertical", False),
                                            ("movable_vertical_or_horizontal", True)):
                            cut = movable_cut_labels(entry.ink, allow_horizontal=allow)
                            if cut is None:
                                methods[name].append((None, None))
                            else:
                                methods[name].append(_pair_scores(np.where(entry.ink, cut, 0), entry))
            summary: dict[str, Any] = {
                "candidates": candidates,
                "included": len(entries),
                "exclusions": dict(exclusions),
            }
            for name, pairs in methods.items():
                summary[name] = {
                    "fg_ari": _mean_stat([p[0] for p in pairs if p[0] is not None]),
                    "mbo": _mean_stat([p[1] for p in pairs if p[1] is not None]),
                }
            summary["erasure"] = (_erasure(reader, data, entries, f_keys, split, device, batch_size)
                                  if erasure else {"status": "unmeasured", "reason": "disabled"})
            results[split] = summary
    finally:
        reader.train(was_training)
    return results


def _pair_scores(predicted: np.ndarray, entry: _Entry) -> tuple[float | None, float | None]:
    ari = foreground_ari(predicted, entry.labels, entry.ink)
    overlap = mean_best_overlap(predicted, entry.labels, entry.ink)
    return ari, overlap


def _erasure(reader: nn.Module, data: StructuralData, entries: Sequence[_Entry],
             f_keys: set[tuple[str, int]], split: str, device: torch.device, batch_size: int) -> dict[str, Any]:
    binary = [entry for entry in entries
              if len(entry.children) == 2 and (split, entry.codepoint) in f_keys]
    if not binary:
        return {"status": "unmeasured", "reason": "no binary F queries with a reference", "n": 0}
    per_position: dict[int, dict[str, list[float]]] = {0: {"self": [], "sibling": []},
                                                      1: {"self": [], "sibling": []}}
    chunk_size = max(1, batch_size // 3)
    with torch.no_grad():
        for start in range(0, len(binary), chunk_size):
            chunk = binary[start : start + chunk_size]
            sdfs = []
            for entry in chunk:
                masks = [entry.ink, entry.ink & (entry.labels != 1), entry.ink & (entry.labels != 2)]
                for mask in masks:
                    sdfs.append(mask_to_sdf(expand_mask_4x(mask))[None])
            batch = torch.as_tensor(np.stack(sdfs), device=device)
            output = reader(batch)
            scores = np.zeros((len(chunk), 2, 3))
            for position in (0, 1):
                events = []
                for entry in chunk:
                    root_index = data.operator_index[entry.root]
                    child = data.child_index.get(entry.children[position])
                    if child is None:
                        event = None
                    else:
                        event = PartialEvent(root_index, tuple(
                            child if slot == position else None for slot in range(2)))
                    events.extend([[event]] * 3 if event is not None else [[]] * 3)
                values = event_log_prob(output, events, query_index=reader.query_index,
                                        arity_by_root_index=reader.arity_by_root_index).cpu().numpy()
                scores[:, position, :] = values.reshape(len(chunk), 3)
            for item in range(len(chunk)):
                for position in (0, 1):
                    control = scores[item, position, 0]
                    self_drop = control - scores[item, position, position + 1]
                    sibling_drop = control - scores[item, position, (1 - position) + 1]
                    per_position[position]["self"].append(float(self_drop))
                    per_position[position]["sibling"].append(float(sibling_drop))
    summary: dict[str, Any] = {"status": "measured", "n": len(binary), "positions": {}}
    for position in (0, 1):
        selves = np.asarray(per_position[position]["self"])
        siblings = np.asarray(per_position[position]["sibling"])
        summary["positions"][str(position)] = {
            "n": int(selves.size),
            "mean_self_drop": float(selves.mean()) if selves.size else None,
            "mean_sibling_drop": float(siblings.mean()) if siblings.size else None,
            "self_drop_greater": float(np.mean(selves > siblings)) if selves.size else None,
        }
    return summary


__all__ = [
    "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED", "Predictions", "SplitUnits", "Units", "aggregate_metrics",
    "anywhere_log_probs", "check_reader", "choose_selected", "evaluate_predictions",
    "expand_mask_4x", "fixed_half_children", "fixed_half_flags", "gate_g_sr", "localisation_metrics",
    "mixed_vs_full", "modal_predictions", "movable_cut_labels", "nearest_copy_predictions",
    "paired_cluster_bootstrap", "predict_rows", "role_of", "selection_key", "split_units",
    "summarise_split", "support_bucket", "validation_metrics",
]
