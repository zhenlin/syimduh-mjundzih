"""Shift-robust visual duplicate search for binary glyph masks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F


_MASK_SIZE = 128
_PACKED_BYTES = _MASK_SIZE * _MASK_SIZE // 8
_POPCOUNT = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)


def _unique_indices(indices: Sequence[int], n: int, name: str) -> list[int]:
    result = []
    seen = set()
    for raw in indices:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"{name} must contain integer row positions")
        index = int(raw)
        if not 0 <= index < n:
            raise IndexError(f"{name} contains out-of-range row position {index}")
        if index not in seen:
            result.append(index)
            seen.add(index)
    return result


def _shift_slices(dy: int, dx: int) -> tuple[slice, slice, slice, slice]:
    """Return source-y, source-x, destination-y, destination-x slices."""
    if dy >= 0:
        source_y, dest_y = slice(0, _MASK_SIZE - dy), slice(dy, _MASK_SIZE)
    else:
        source_y, dest_y = slice(-dy, _MASK_SIZE), slice(0, _MASK_SIZE + dy)
    if dx >= 0:
        source_x, dest_x = slice(0, _MASK_SIZE - dx), slice(dx, _MASK_SIZE)
    else:
        source_x, dest_x = slice(-dx, _MASK_SIZE), slice(0, _MASK_SIZE + dx)
    return source_y, source_x, dest_y, dest_x


def _packed_shift_batch(masks: np.ndarray, shifts: list[tuple[int, int]]) -> np.ndarray:
    """Pack only a small chunk of query shifts, without wrapping ink."""
    packed = np.empty((len(shifts), len(masks), _PACKED_BYTES), dtype=np.uint8)
    for shift_index, (dy, dx) in enumerate(shifts):
        shifted = np.zeros_like(masks)
        sy, sx, ty, tx = _shift_slices(dy, dx)
        shifted[:, ty, tx] = masks[:, sy, sx]
        packed[shift_index] = np.packbits(
            shifted.reshape(len(masks), -1), axis=1, bitorder="little"
        )
    return packed


def _verify_pair_batch(
    query_masks: np.ndarray,
    query_areas: np.ndarray,
    train_packed: torch.Tensor,
    train_areas: torch.Tensor,
    train_local_indices: np.ndarray,
    *,
    device: torch.device,
    shift: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return maximum IoUs and offsets for query rows against candidate rows."""
    batch_size, candidate_count = train_local_indices.shape
    shifts = [(0, 0)] + [
        (dy, dx)
        for dy in range(-shift, shift + 1)
        for dx in range(-shift, shift + 1)
        if (dy, dx) != (0, 0)
    ]
    candidate_packed = train_packed[
        torch.as_tensor(train_local_indices, dtype=torch.long, device=device)
    ]
    candidate_areas = train_areas[
        torch.as_tensor(train_local_indices, dtype=torch.long, device=device)
    ]
    q_areas = torch.as_tensor(query_areas, dtype=torch.int64, device=device)[:, None]
    lookup = torch.as_tensor(_POPCOUNT, dtype=torch.uint8, device=device)
    best_intersection = torch.full(
        (batch_size, candidate_count), -1, dtype=torch.int64, device=device
    )
    best_shift = torch.zeros(
        (batch_size, candidate_count, 2), dtype=torch.int16, device=device
    )
    # Pack and verify only nine offsets at a time. Since query/train mass is
    # fixed over shifts, maximising exact integer intersection also maximises
    # IoU. Strict updates preserve the first offset on ties, with (0,0) first.
    for start in range(0, len(shifts), 9):
        end = min(start + 9, len(shifts))
        packed_shifts = _packed_shift_batch(query_masks, shifts[start:end])
        packed_shifts_t = torch.from_numpy(packed_shifts).to(device=device)
        query_chunk = packed_shifts_t[:, :, None, :]
        intersections = torch.bitwise_and(query_chunk, candidate_packed[None, :, :, :])
        intersection_counts = lookup[intersections.long()].sum(dim=-1, dtype=torch.int64)
        chunk_intersection, chunk_index = intersection_counts.max(dim=0)
        improve = chunk_intersection > best_intersection
        best_intersection = torch.where(improve, chunk_intersection, best_intersection)
        offsets = torch.as_tensor(shifts[start:end], dtype=torch.int16, device=device)
        chunk_shift = offsets[chunk_index]
        best_shift = torch.where(improve[..., None], chunk_shift, best_shift)
        del intersections, packed_shifts_t, intersection_counts
    union = q_areas + candidate_areas - best_intersection
    best_iou = best_intersection.to(torch.float32) / union.to(torch.float32)
    return (
        best_iou.cpu().numpy(),
        best_shift[..., 0].cpu().numpy(),
        best_shift[..., 1].cpu().numpy(),
    )


def search_duplicates(
    masks: np.ndarray,
    train_indices: Sequence[int],
    query_indices: Sequence[int],
    *,
    device: torch.device,
    neighbours: int = 16,
    shift: int = 4,
    batch_size: int = 128,
) -> list[tuple[int, int, float, int, int, bool]]:
    """Return robust nearest glyph pairs and every exact unshifted match.

    The first pass ranks candidates by cosine similarity between 32² area
    pooled soft masks. The second pass computes exact integer intersections
    on original 128² masks for each shift in the requested square window.
    Pair indices are row positions in ``masks``. Reported ``(dy, dx)`` is the
    offset applied to the query relative to the training mask.

    Empty ink masks are rejected because their cosine and IoU are undefined
    for a visual-neighbour search. Empty train/query index lists are valid and
    return no pairs.
    """
    array = np.asarray(masks)
    if array.dtype != np.bool_:
        raise TypeError("masks must have boolean dtype")
    if array.ndim != 3 or array.shape[1:] != (_MASK_SIZE, _MASK_SIZE):
        raise ValueError("masks must have shape (N, 128, 128)")
    if isinstance(neighbours, bool) or not isinstance(neighbours, int) or neighbours < 0:
        raise ValueError("neighbours must be a non-negative integer")
    if isinstance(shift, bool) or not isinstance(shift, int) or not 0 <= shift < _MASK_SIZE:
        raise ValueError("shift must be an integer in [0, 128)")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if selected_device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if selected_device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda or mps")

    n = len(array)
    train = _unique_indices(train_indices, n, "train_indices")
    queries = _unique_indices(query_indices, n, "query_indices")
    if not train or not queries:
        return []
    areas = np.count_nonzero(array, axis=(1, 2)).astype(np.int64)
    empty_indices = np.flatnonzero(areas == 0)
    if len(empty_indices):
        raise ValueError(f"masks must contain ink; empty mask at row {int(empty_indices[0])}")

    # Preserve soft occupancy for cosine screening; pooling is performed on
    # CPU in float32 and only the compact 32² features are sent to the device.
    pooled = array.reshape(n, 32, 4, 32, 4).mean(axis=(2, 4), dtype=np.float32)
    pooled_t = torch.from_numpy(pooled.reshape(n, -1).copy()).to(device=selected_device)
    pooled_t = F.normalize(pooled_t, p=2, dim=1, eps=1e-12)
    train_t = pooled_t[torch.as_tensor(train, dtype=torch.long, device=selected_device)]
    train_areas_t = torch.as_tensor(areas[train], dtype=torch.int64, device=selected_device)
    train_packed_np = np.packbits(
        array[np.asarray(train)].reshape(len(train), -1), axis=1, bitorder="little"
    )
    train_packed_t = torch.from_numpy(train_packed_np).to(device=selected_device)

    train_hashes: dict[bytes, list[int]] = defaultdict(list)
    for local_index, row_index in enumerate(train):
        train_hashes[train_packed_np[local_index].tobytes()].append(row_index)
    neighbours = min(neighbours, len(train))
    result: list[tuple[int, int, float, int, int, bool]] = []
    for batch_start in range(0, len(queries), batch_size):
        query_batch = queries[batch_start : batch_start + batch_size]
        query_t = pooled_t[torch.as_tensor(query_batch, dtype=torch.long, device=selected_device)]
        scores = (query_t @ train_t.T).float().cpu().numpy()
        top_local = np.argsort(-scores, axis=1, kind="stable")[:, :neighbours]

        exact_rows: list[list[int]] = []
        for query in query_batch:
            query_packed = np.packbits(array[query].reshape(-1), bitorder="little").tobytes()
            exact_train = train_hashes.get(query_packed, [])
            exact_rows.append(exact_train)

        if neighbours:
            local_matrix = top_local.astype(np.int64, copy=False)
            ious, dys, dxs = _verify_pair_batch(
                array[np.asarray(query_batch)],
                areas[np.asarray(query_batch)],
                train_packed_t,
                train_areas_t,
                local_matrix,
                device=selected_device,
                shift=shift,
            )
        else:
            ious = np.empty((len(query_batch), 0), dtype=np.float32)
            dys = dxs = np.empty_like(ious, dtype=np.int16)

        for row, query in enumerate(query_batch):
            top_train = [train[int(local)] for local in top_local[row]]
            top_set = set(top_train)
            exact_set = set(exact_rows[row])
            for column, train_index in enumerate(top_train):
                exact = train_index in exact_set
                if exact:
                    result.append((query, train_index, 1.0, 0, 0, True))
                else:
                    result.append(
                        (
                            query,
                            train_index,
                            float(ious[row, column]),
                            int(dys[row, column]),
                            int(dxs[row, column]),
                            False,
                        )
                    )
            for train_index in exact_rows[row]:
                if train_index not in top_set:
                    result.append((query, train_index, 1.0, 0, 0, True))
    return result
