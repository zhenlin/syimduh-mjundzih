"""Train the v3c structural reader on IDS descriptions (plan v3c, SR-1 and 2b).

The network input is a clamped SDF glyph and nothing else. Every training glyph
contributes one sampled query event: its full ordered tree, or in mixed mode a
partial description, its root, or one child anywhere. The loss is the mean
negative log probability of that event. Validation runs every few epochs and at
the end through :func:`sdmd.eval.structural.validation_metrics`; ``best.pt``
keeps the checkpoint with the largest ``selection_key``.

Two diagnostic modes never write training checkpoints. ``--profile-steps`` times
updates and memory and exits. ``--overfit`` trains on a few unambiguous
composites with the full objective and checks greedy recovery and input
gradients.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sdmd.glyph.cache import SDFCacheReader, cache_paths
from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_device,
    seed_everything,
)
from sdmd.model.structural_loss import (
    AnywhereEvent,
    Event,
    FullEvent,
    PartialEvent,
    encode_label,
    event_log_prob,
    sample_training_event,
)
from sdmd.model.structural_reader import StructuralReader
from sdmd.structural_data import FAMILIAR_MIN_SUPPORT, OBJECTIVE_VERSION, load_structural_data
from tools.train_dinosaur import (
    _digest,
    _glyph_sdf,
    _json_safe,
    _learning_rate,
    _reserved_peak,
    _sha256_file,
    _write_json,
)

DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")
DEFAULT_SEED = 20261212
INITS = ("dino", "random")
OBJECTIVES = ("full", "mixed")
EXCLUDED_STATUSES = ("missing", "malformed")
QUERY_TYPES = ("full", "one", "root", "anywhere")
BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.999)
GRAD_CLIP = 1.0
WARMUP_FRACTION = 0.05
MIN_LR_FRACTION = 0.05
EVAL_EVERY = 4
MEMORY_BUDGET_BYTES = 10_000_000_000
PROFILE_DISCARD = 10
OVERFIT_ALLOWED_MISSES = 2
OVERFIT_DEFAULT_STEPS = 400
#: Keys that must match between a checkpoint and a resumed run.
IDENTITY_KEYS = (
    "objective_version", "data_manifest_sha256", "input_hashes", "init", "objective", "seed",
    "epochs", "batch_size", "microbatch", "backbone_lr", "head_lr", "weight_decay", "betas",
    "grad_clip", "warmup_fraction", "min_lr_fraction", "eval_every",
)


@dataclass(frozen=True)
class TrainItem:
    """One training glyph with its alternatives encoded as indices."""

    codepoint: int
    cluster: int
    status: str
    cache_index: int
    alternatives: tuple[FullEvent, ...]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="structural data manifest.json")
    parser.add_argument("--init", choices=INITS, required=True,
                        help="dino loads pretrained DINOv2 ViT-S/14 weights; random a seeded random ViT-S/14")
    parser.add_argument("--objective", choices=OBJECTIVES, required=True,
                        help="full supervises the whole tree; mixed samples partial queries as well")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64, help="effective batch size")
    parser.add_argument("--microbatch", type=int, default=None,
                        help="examples per forward pass, with gradients accumulated; defaults to --batch-size")
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY, help="validate every this many epochs")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50, help="updates per metrics block")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="time this many updates plus one evaluation batch, write profile.json and exit")
    parser.add_argument("--overfit", type=int, default=0,
                        help="train on this many unambiguous composites with the full objective")
    parser.add_argument("--max-steps", type=int, default=None,
                        help=f"updates for --overfit (default {OVERFIT_DEFAULT_STEPS})")
    parser.add_argument("--resume", type=Path, default=None,
                        help="latest.pt of an earlier run with the same settings; continues at the next epoch")
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/structural"))
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "epochs": args.epochs, "batch_size": args.batch_size, "eval_every": args.eval_every,
        "eval_batch_size": args.eval_batch_size, "log_every": args.log_every,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.microbatch is None:
        args.microbatch = args.batch_size
    if not 1 <= args.microbatch <= args.batch_size:
        raise ValueError("--microbatch must lie in [1, --batch-size]")
    if args.profile_steps < 0 or args.overfit < 0:
        raise ValueError("--profile-steps and --overfit cannot be negative")
    if args.profile_steps and args.profile_steps <= PROFILE_DISCARD:
        raise ValueError(f"--profile-steps must exceed {PROFILE_DISCARD} so that speed can be measured")
    if args.profile_steps and (args.overfit or args.resume is not None):
        raise ValueError("--profile-steps cannot be combined with --overfit or --resume")
    if args.overfit and args.resume is not None:
        raise ValueError("--overfit cannot be combined with --resume")
    if args.max_steps is not None and not args.overfit:
        raise ValueError("--max-steps applies to --overfit only")
    if args.overfit:
        # The overfit check always uses the full objective, whatever the launch line says.
        args.objective_requested = args.objective
        args.objective = "full"
        if args.max_steps is None:
            args.max_steps = OVERFIT_DEFAULT_STEPS
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")


def _epoch_order(seed: int, epoch: int, size: int) -> np.ndarray:
    """A uniform permutation of ``range(size)`` from a generator keyed by seed and epoch only."""
    key = hashlib.sha256(f"structural-order:{int(seed)}:{int(epoch)}".encode("utf-8")).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(key[:8], "big") & ((1 << 63) - 1))
    return torch.randperm(size, generator=generator).numpy()


def _epoch_batches(order: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Consecutive batches of the epoch order; the last, shorter batch is kept."""
    return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]


def _warmup_updates(total_updates: int) -> int:
    return int(round(WARMUP_FRACTION * total_updates))


def _update_scale(update: int, total_updates: int) -> float:
    """Multiplier on the peak learning rate for a 1-based update: linear warm-up, then cosine to 5%."""
    return _learning_rate(
        update, base_lr=1.0, min_lr=MIN_LR_FRACTION,
        warmup_steps=_warmup_updates(total_updates), total_steps=total_updates,
    )


def _evaluation_count(epochs: int, eval_every: int) -> int:
    """Number of validation passes: every ``eval_every`` epochs plus the final epoch."""
    return len({epoch for epoch in range(1, epochs + 1) if epoch % eval_every == 0} | {epochs})


def _observed_children(event: Event) -> int:
    if isinstance(event, FullEvent):
        return len(event.children)
    if isinstance(event, PartialEvent):
        return sum(child is not None for child in event.children)
    if isinstance(event, AnywhereEvent):
        return 1
    return 0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash names, shapes, dtypes and bytes of a state dict in sorted key order."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _split_hashes(state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    backbone = {name: value for name, value in state.items() if name.startswith("backbone.")}
    head = {name: value for name, value in state.items() if not name.startswith("backbone.")}
    return {"backbone_sha256": _state_sha256(backbone), "head_sha256": _state_sha256(head)}


def _training_items(data) -> tuple[list[TrainItem], dict[str, int]]:
    """Every training row with alternatives, encoded; missing and malformed rows are counted and dropped."""
    items: list[TrainItem] = []
    excluded: Counter[str] = Counter()
    for row in data.rows_for("train"):
        if row["status"] in EXCLUDED_STATUSES:
            excluded[row["status"]] += 1
            continue
        items.append(_encode_row(row, data))
    return items, {status: excluded.get(status, 0) for status in EXCLUDED_STATUSES}


def _encode_row(row: Mapping[str, Any], data) -> TrainItem:
    alternatives = []
    for root, children in row["alternatives"]:
        event = encode_label((root, tuple(children)), data)
        if event is None:
            raise ValueError(f"U+{row['codepoint']:04X} uses a token outside the training vocabulary")
        alternatives.append(event)
    if not alternatives:
        raise ValueError(f"U+{row['codepoint']:04X} has no alternatives to train on")
    return TrainItem(
        codepoint=int(row["codepoint"]), cluster=int(row["cluster"]), status=str(row["status"]),
        cache_index=int(row["cache_index"]), alternatives=tuple(alternatives),
    )


def _overfit_items(data, count: int) -> list[TrainItem]:
    """The first ``count`` unambiguous composites by codepoint whose children all have support >= 5, from distinct clusters."""
    support = data.vocab["support"]
    chosen: list[Mapping[str, Any]] = []
    clusters: set[int] = set()
    for row in sorted(data.rows_for("train"), key=lambda record: record["codepoint"]):
        if row["status"] != "composite" or len(row["alternatives"]) != 1:
            continue
        _, children = row["alternatives"][0]
        if not children or any(support.get(child, 0) < FAMILIAR_MIN_SUPPORT for child in children):
            continue
        if row["cluster"] in clusters:
            continue
        clusters.add(row["cluster"])
        chosen.append(row)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        raise ValueError(f"--overfit {count} needs {count} eligible training composites, found {len(chosen)}")
    return [_encode_row(row, data) for row in chosen]


def _items_payload(items: Sequence[TrainItem]) -> list[Any]:
    return [
        [item.codepoint, item.cluster, item.cache_index, item.status,
         [[event.root, list(event.children)] for event in item.alternatives]]
        for item in items
    ]


def _build_reader(data, args: argparse.Namespace) -> StructuralReader:
    vocab = data.vocab
    return StructuralReader(
        operators=vocab["operators"],
        arity=vocab["arity"],
        query_table=[(root, int(position)) for root, position in vocab["query_table"]],
        num_children=len(vocab["children"]),
        init=args.init,
        head_seed=args.seed,
    )


def _no_decay_ids(reader: nn.Module) -> set[int]:
    """Biases, normalisation parameters and other one-dimensional scale vectors."""
    ids: set[int] = set()
    for module in reader.modules():
        if isinstance(module, nn.LayerNorm):
            ids.update(id(parameter) for parameter in module.parameters(recurse=False))
    for name, parameter in reader.named_parameters():
        if name.endswith("bias") or parameter.ndim <= 1:
            ids.add(id(parameter))
    return ids


def _optimizer(reader: nn.Module, device: torch.device) -> torch.optim.Optimizer:
    excluded = _no_decay_ids(reader)
    groups: list[dict[str, Any]] = []
    for name, lr, is_backbone in (("backbone", BACKBONE_LR, True), ("head", HEAD_LR, False)):
        parameters = [p for n, p in reader.named_parameters() if n.startswith("backbone.") == is_backbone]
        decayed = [p for p in parameters if id(p) not in excluded]
        plain = [p for p in parameters if id(p) in excluded]
        if decayed:
            groups.append({"params": decayed, "weight_decay": WEIGHT_DECAY, "name": name,
                           "base_lr": lr, "lr": lr})
        if plain:
            groups.append({"params": plain, "weight_decay": 0.0, "name": f"{name}-no-decay",
                           "base_lr": lr, "lr": lr})
    return torch.optim.AdamW(groups, betas=BETAS, fused=device.type == "cuda")


def _accumulate_gradients(reader: StructuralReader, sdf: torch.Tensor, events: Sequence[Sequence[Event]],
                          *, microbatch: int, device: torch.device) -> torch.Tensor:
    """Back-propagate the batch-mean negative log probability in microbatches.

    Each microbatch contributes its summed loss divided by the full batch size, so
    gradients are weighted by actual example counts, including a short last chunk.
    Returns the per-image negative log probabilities in float32.
    """
    count = int(sdf.shape[0])
    values = []
    for start in range(0, count, microbatch):
        stop = min(count, start + microbatch)
        with _autocast(device):
            output = reader(sdf[start:stop])
        logp = event_log_prob(
            output, events[start:stop],
            query_index=reader.query_index, arity_by_root_index=reader.arity_by_root_index,
        )
        if not bool(torch.isfinite(logp).all()):
            raise FloatingPointError("non-finite event log probability (an impossible training event)")
        nll = -logp
        (nll.sum() / count).backward()
        values.append(nll.detach())
    return torch.cat(values)


def _comparable(key: Sequence[Any]) -> tuple[float, ...]:
    """Map a selection key to floats for comparison; missing or non-finite entries rank last."""
    result = []
    for value in key:
        number = -math.inf if value is None else float(value)
        result.append(number if math.isfinite(number) else -math.inf)
    return tuple(result)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch": torch.get_rng_state(), "python": random.getstate(),
                             "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_save(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


class _MetricsLog:
    """Append-only JSON lines, also echoed to stdout."""

    def __init__(self, path: Path) -> None:
        self.handle = path.open("w", encoding="utf-8")

    def emit(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(_json_safe(record), ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.handle.write(line + "\n")
        self.handle.flush()
        print(line, flush=True)

    def close(self) -> None:
        self.handle.close()


class _Block:
    """Statistics for one block of updates, reported as a single metrics record."""

    def __init__(self) -> None:
        self.updates = 0
        self.examples = 0
        self.loss_sum = 0.0
        self.type_count: Counter[str] = Counter()
        self.type_loss: defaultdict[str, float] = defaultdict(float)
        self.observed = 0
        self.grad_norms: list[float] = []
        self.last: dict[str, Any] = {}

    def add(self, stats: Mapping[str, Any]) -> None:
        self.updates += 1
        for query, value in zip(stats["types"], stats["nll"], strict=True):
            self.type_count[query] += 1
            self.type_loss[query] += value
            self.loss_sum += value
        self.examples += len(stats["nll"])
        self.observed += sum(stats["observed"])
        self.grad_norms.append(stats["grad_norm"])
        self.last = dict(stats)

    def record(self, epoch: int) -> dict[str, Any]:
        examples = max(self.examples, 1)
        return {
            "event": "train", "epoch": epoch, "update": self.last["update"], "updates": self.updates,
            "examples": self.examples, "loss": self.loss_sum / examples,
            "loss_by_type": {q: (self.type_loss[q] / self.type_count[q] if self.type_count[q] else None)
                             for q in QUERY_TYPES},
            "query_counts": {q: self.type_count[q] for q in QUERY_TYPES},
            "query_frequencies": {q: self.type_count[q] / examples for q in QUERY_TYPES},
            "mean_observed_children": self.observed / examples,
            "grad_norm_mean": sum(self.grad_norms) / len(self.grad_norms),
            "grad_norm_max": max(self.grad_norms),
            "lr_backbone": self.last["lr_backbone"], "lr_head": self.last["lr_head"],
        }


class _Trainer:
    """Owns the reader, optimiser, schedule and checkpoints for one run directory."""

    def __init__(self, *, args, data, reader, items, cache, device, out, total_updates,
                 initial_hashes, input_hashes, identity, config) -> None:
        self.args = args
        self.data = data
        self.reader = reader
        self.items = items
        self.cache = cache
        self.device = device
        self.out = out
        self.objective = args.objective
        self.total_updates = total_updates
        self.warmup = _warmup_updates(total_updates)
        self.initial_hashes = initial_hashes
        self.input_hashes = input_hashes
        self.identity = identity
        self.config = config
        self.optimizer = _optimizer(reader, device)
        self.parameters = list(reader.parameters())
        self.update = 0
        self.best: dict[str, Any] | None = None
        self.evaluations: list[dict[str, Any]] = []

    def sdf_lookup(self, indices: Sequence[int]) -> np.ndarray:
        return _glyph_sdf(self.cache, indices)

    def update_step(self, rows: np.ndarray, epoch: int) -> dict[str, Any]:
        """One optimiser update on the training items at ``rows``."""
        self.update += 1
        scale = _update_scale(self.update, self.total_updates)
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        rates = {"lr_backbone": BACKBONE_LR * scale, "lr_head": HEAD_LR * scale}
        batch = [self.items[int(row)] for row in rows]
        events: list[list[Event]] = []
        types: list[str] = []
        for item in batch:
            chosen, query = sample_training_event(
                list(item.alternatives), item.status, self.objective,
                seed=self.args.seed, epoch=epoch, codepoint=item.codepoint,
            )
            events.append(chosen)
            types.append(query)
        sdf = torch.from_numpy(self.sdf_lookup([item.cache_index for item in batch])).to(self.device)

        self.optimizer.zero_grad(set_to_none=True)
        nll = _accumulate_gradients(self.reader, sdf, events, microbatch=self.args.microbatch,
                                    device=self.device)
        loss = nll.mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at update {self.update}")
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, GRAD_CLIP)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"non-finite gradient norm at update {self.update}")
        self.optimizer.step()
        peak = _reserved_peak(self.device)
        if peak > MEMORY_BUDGET_BYTES:
            raise RuntimeError(f"peak reserved memory {peak} exceeds the {MEMORY_BUDGET_BYTES} byte budget")
        return {
            "update": self.update, **rates, "types": types, "nll": nll.tolist(),
            "observed": [_observed_children(chosen[0]) for chosen in events],
            "grad_norm": float(norm), "loss": float(loss),
        }

    def train_epoch(self, epoch: int, log: _MetricsLog) -> None:
        started = time.perf_counter()
        order = _epoch_order(self.args.seed, epoch, len(self.items))
        log.emit({"event": "epoch_start", "epoch": epoch, "updates": -(-len(order) // self.args.batch_size),
                  "order_sha256": _digest([self.items[int(row)].codepoint for row in order])})
        block = _Block()
        for batch in _epoch_batches(order, self.args.batch_size):
            block.add(self.update_step(batch, epoch))
            if block.updates >= self.args.log_every:
                log.emit(block.record(epoch))
                block = _Block()
        if block.updates:
            log.emit(block.record(epoch))
        log.emit({"event": "epoch_end", "epoch": epoch, "update": self.update,
                  "seconds": time.perf_counter() - started})

    def evaluate(self, epoch: int) -> dict[str, Any]:
        """Run validation and keep ``best.pt`` when ``selection_key`` improves."""
        from sdmd.eval.structural import selection_key, validation_metrics

        self.reader.eval()
        try:
            metrics = validation_metrics(
                self.reader, self.data, self.sdf_lookup,
                device=self.device, batch_size=self.args.eval_batch_size,
            )
        finally:
            self.reader.train()
        key = tuple(selection_key(metrics, epoch))
        comparable = _comparable(key)
        improved = self.best is None or comparable > tuple(self.best["comparable"])
        record = {"epoch": epoch, "metrics": _json_safe(metrics), "selection_key": _json_safe(key),
                  "improved": improved}
        self.evaluations.append(record)
        if improved:
            self.best = {"epoch": epoch, "metrics": record["metrics"],
                         "selection_key": record["selection_key"], "comparable": list(comparable)}
            _atomic_save({
                "model": self.reader.state_dict(), "epoch": epoch, "metrics": record["metrics"],
                "selection_key": record["selection_key"], "objective_version": OBJECTIVE_VERSION,
                "identity": self.identity, "config": self.config,
            }, self.out / "best.pt")
        return record

    def save_latest(self, completed_epoch: int) -> None:
        _atomic_save({
            "objective_version": OBJECTIVE_VERSION,
            "completed_epoch": completed_epoch,
            "epoch": completed_epoch,
            "update": self.update,
            "model": self.reader.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": {"total_updates": self.total_updates, "warmup_updates": self.warmup,
                          "min_lr_fraction": MIN_LR_FRACTION, "update": self.update},
            "rng": _rng_state(),
            "identity": self.identity,
            "config": self.config,
            "initial_hashes": self.initial_hashes,
            "input_hashes": self.input_hashes,
            "data_manifest_sha256": self.config["data_manifest_sha256"],
            "evaluations": self.evaluations,
            "best": self.best,
        }, self.out / "latest.pt")


def _load_resume(path: Path, *, identity: Mapping[str, Any], initial_hashes: Mapping[str, Any]) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("objective_version") != OBJECTIVE_VERSION:
        raise ValueError(f"{path} has objective version {state.get('objective_version')!r}")
    saved = state.get("identity", {})
    if saved != dict(identity):
        differing = sorted(key for key in set(identity) | set(saved) if identity.get(key) != saved.get(key))
        raise ValueError(f"{path} was written with different settings: {differing}")
    if state.get("initial_hashes") != dict(initial_hashes):
        raise ValueError(f"{path} started from different initial weights")
    return state


def _profile(trainer: _Trainer, args, data, device, items, cache) -> dict[str, Any]:
    profiler = PeakMemoryProfiler(device).start()
    times: list[float] = []
    epoch = 1
    while len(times) < args.profile_steps:
        order = _epoch_order(args.seed, epoch, len(items))
        for batch in _epoch_batches(order, args.batch_size):
            if len(times) >= args.profile_steps:
                break
            _sync(device)
            started = time.perf_counter()
            trainer.update_step(batch, epoch)
            _sync(device)
            times.append(time.perf_counter() - started)
        epoch += 1
    measured = times[PROFILE_DISCARD:]
    seconds_per_update = sum(measured) / len(measured)

    # One evaluation batch, timed after an untimed warm-up forward of the same shape.
    eval_indices = {split: [row["cache_index"] for row in data.rows_for(split)]
                    for split in ("val_in", "val_ood")}
    first = eval_indices["val_in"][: args.eval_batch_size] or eval_indices["val_ood"][: args.eval_batch_size]
    sdf = torch.from_numpy(_glyph_sdf(cache, first)).to(device)
    trainer.reader.eval()
    with torch.no_grad(), _autocast(device):
        trainer.reader(sdf)
    _sync(device)
    started = time.perf_counter()
    with torch.no_grad(), _autocast(device):
        trainer.reader(sdf)
    _sync(device)
    seconds_per_batch = time.perf_counter() - started
    trainer.reader.train()
    batches_per_pass = sum(-(-len(rows) // args.eval_batch_size) for rows in eval_indices.values())
    seconds_per_pass = seconds_per_batch * batches_per_pass

    # Input gradients through the exact event scorer, on a few full-objective examples.
    check = items[: min(4, len(items))]
    check_sdf = torch.from_numpy(_glyph_sdf(cache, [item.cache_index for item in check])).to(device)
    check_sdf.requires_grad_(True)
    with _autocast(device):
        output = trainer.reader(check_sdf)
    logp = event_log_prob(output, [list(item.alternatives) for item in check],
                          query_index=trainer.reader.query_index,
                          arity_by_root_index=trainer.reader.arity_by_root_index)
    logp.sum().backward()
    grad = check_sdf.grad
    gradient = {
        "examples": len(check),
        "finite": bool(torch.isfinite(grad).all()),
        "nonzero_examples": int((grad.reshape(grad.shape[0], -1).abs().sum(dim=1) > 0).sum()),
    }
    trainer.reader.zero_grad(set_to_none=True)
    stats = profiler.stop()
    peak = max(int(stats["max_memory_reserved_bytes"]), _reserved_peak(device))
    evaluations = _evaluation_count(args.epochs, args.eval_every)
    estimate = trainer.total_updates * seconds_per_update + evaluations * seconds_per_pass
    profile = {
        "mode": "profile", "objective": args.objective, "init": args.init, "device": str(device),
        "batch_size": args.batch_size, "microbatch": args.microbatch,
        "profile_steps": args.profile_steps, "discarded_updates": PROFILE_DISCARD,
        "measured_updates": len(measured), "seconds_per_update": seconds_per_update,
        "total_updates": trainer.total_updates, "evaluations": evaluations,
        "validation": {"batch_size": args.eval_batch_size, "batches_per_pass": batches_per_pass,
                       "seconds_per_batch": seconds_per_batch, "seconds_per_pass": seconds_per_pass},
        "estimated_training_seconds": estimate, "estimated_gpu_hours": estimate / 3600.0,
        "peak_reserved_bytes": peak, "peak_allocated_bytes": int(stats["max_memory_allocated_bytes"]),
        "memory_budget_bytes": MEMORY_BUDGET_BYTES, "within_memory_budget": peak < MEMORY_BUDGET_BYTES,
        "input_gradient": gradient,
    }
    _write_json(trainer.out / "profile.json", profile)
    if not gradient["finite"]:
        raise FloatingPointError("non-finite input gradients in profiling")
    if peak >= MEMORY_BUDGET_BYTES:
        raise RuntimeError(f"peak reserved memory {peak} is not below the {MEMORY_BUDGET_BYTES} byte budget")
    return profile


def _greedy(reader: StructuralReader, output, vocab: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    """Most probable root, then the most probable child at each of its positions; ties go to the earliest index."""
    labels = []
    for row, root_index in enumerate(output.root_logits.argmax(dim=-1).tolist()):
        root = reader.operators[root_index]
        children = []
        for position in range(reader.arity_by_root_index[root_index]):
            query = reader.query_index[(root_index, position)]
            children.append(vocab["children"][int(output.child_logits[row, query].argmax())])
        labels.append((root, tuple(children)))
    return labels


def _overfit(trainer: _Trainer, args, items, device, out: Path, log: _MetricsLog) -> dict[str, Any]:
    total = trainer.total_updates
    epoch = 1
    block = _Block()
    last: dict[str, Any] = {}
    while trainer.update < total:
        order = _epoch_order(args.seed, epoch, len(items))
        for batch in _epoch_batches(order, args.batch_size):
            if trainer.update >= total:
                break
            last = trainer.update_step(batch, epoch)
            block.add(last)
            if block.updates >= args.log_every:
                log.emit(block.record(epoch))
                block = _Block()
        epoch += 1
    if block.updates:
        log.emit(block.record(epoch - 1))

    reader = trainer.reader
    vocab = trainer.data.vocab
    sdf = torch.from_numpy(_glyph_sdf(trainer.cache, [item.cache_index for item in items])).to(device)
    reader.eval()
    with torch.no_grad(), _autocast(device):
        output = reader(sdf)
    predicted = _greedy(reader, output, vocab)
    selected = []
    matches = 0
    for item, guess in zip(items, predicted, strict=True):
        event = item.alternatives[0]
        target = (reader.operators[event.root], tuple(vocab["children"][child] for child in event.children))
        match = guess == target
        matches += int(match)
        selected.append({"codepoint": item.codepoint, "cluster": item.cluster,
                         "label": [target[0], list(target[1])], "greedy": [guess[0], list(guess[1])],
                         "match": match})
    reader.train()

    sdf = torch.from_numpy(_glyph_sdf(trainer.cache, [item.cache_index for item in items])).to(device)
    sdf.requires_grad_(True)
    with _autocast(device):
        output = reader(sdf)
    logp = event_log_prob(output, [list(item.alternatives) for item in items],
                          query_index=reader.query_index, arity_by_root_index=reader.arity_by_root_index)
    logp.sum().backward()
    grad = sdf.grad
    nonzero = int((grad.reshape(grad.shape[0], -1).abs().sum(dim=1) > 0).sum())
    finite = bool(torch.isfinite(grad).all())
    reader.zero_grad(set_to_none=True)

    required = len(items) - OVERFIT_ALLOWED_MISSES
    passed = bool(matches >= required and finite and nonzero == len(items))
    result = {
        "mode": "overfit", "objective": "full", "requested": args.overfit, "examples": len(items),
        "steps": trainer.update, "max_steps": total, "final_loss": last.get("loss"),
        "matches": matches, "required_matches": required, "pass": passed,
        "input_gradients": {"examples": len(items), "finite": finite, "nonzero_examples": nonzero},
        "selected": selected, "device": str(device), "init": args.init,
    }
    _write_json(out / "overfit.json", result)
    return result


def _train(trainer: _Trainer, args, log: _MetricsLog, start_epoch: int) -> None:
    for epoch in range(start_epoch, args.epochs + 1):
        trainer.train_epoch(epoch, log)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            log.emit({"event": "validation", **trainer.evaluate(epoch)})
        trainer.save_latest(epoch)


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 autocast needs a CUDA device with bf16 support")
    out = default_output_dir(args.out_dir)
    if (out / "config.json").exists():
        raise FileExistsError(f"{out} already holds a run; choose a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    data = load_structural_data(args.data)
    data_sha = _sha256_file(args.data)
    all_items, excluded = _training_items(data)
    items = _overfit_items(data, args.overfit) if args.overfit else all_items
    cache = SDFCacheReader(args.sdf_cache)
    input_hashes = {
        "manifest_sha256": data_sha,
        "files_sha256": dict(data.manifest["files"]),
        "sdf_cache_metadata_sha256": _sha256_file(cache_paths(args.sdf_cache)[1]),
        "training_items": len(items),
        "training_items_sha256": _digest(_items_payload(items)),
    }
    updates_per_epoch = -(-len(items) // args.batch_size)
    total_updates = args.max_steps if args.overfit else args.epochs * updates_per_epoch
    config = {
        **_json_safe(vars(args)),
        "objective_version": OBJECTIVE_VERSION,
        "data_manifest_sha256": data_sha,
        "input_hashes": input_hashes,
        "backbone_lr": BACKBONE_LR, "head_lr": HEAD_LR, "weight_decay": WEIGHT_DECAY,
        "betas": list(BETAS), "grad_clip": GRAD_CLIP, "warmup_fraction": WARMUP_FRACTION,
        "min_lr_fraction": MIN_LR_FRACTION, "updates_per_epoch": updates_per_epoch,
        "total_updates": total_updates, "warmup_updates": _warmup_updates(total_updates),
        "resolved_device": str(device), "excluded_rows": excluded,
    }
    identity = {key: config[key] for key in IDENTITY_KEYS}

    reader = _build_reader(data, args).to(device)
    initial_hashes = {**_split_hashes(reader.state_dict()), "init": args.init}
    resume_state: dict[str, Any] | None = None
    start_epoch = 1
    if args.resume is not None:
        resume_state = _load_resume(args.resume, identity=identity, initial_hashes=initial_hashes)
        reader.load_state_dict(resume_state["model"])
        start_epoch = int(resume_state["completed_epoch"]) + 1
        if start_epoch - 1 > args.epochs:
            raise ValueError(f"checkpoint completed {start_epoch - 1} epochs, beyond --epochs {args.epochs}")
    else:
        # Reset the global generators after the weights exist, so paired arms start identically.
        seed_everything(args.seed)

    _write_json(out / "config.json", config)
    trainer = _Trainer(
        args=args, data=data, reader=reader, items=items, cache=cache, device=device, out=out,
        total_updates=total_updates, initial_hashes=initial_hashes, input_hashes=input_hashes,
        identity=identity, config=config,
    )

    if args.profile_steps:
        profile = _profile(trainer, args, data, device, items, cache)
        return {"mode": "profile", "output_dir": str(out), "profile": str(out / "profile.json"),
                "seconds_per_update": profile["seconds_per_update"],
                "estimated_gpu_hours": profile["estimated_gpu_hours"]}

    if args.overfit:
        log = _MetricsLog(out / "metrics.jsonl")
        try:
            result = _overfit(trainer, args, items, device, out, log)
        finally:
            log.close()
        return {"mode": "overfit", "output_dir": str(out), "overfit": str(out / "overfit.json"),
                "matches": result["matches"], "pass": result["pass"]}

    resumed_from = None
    if resume_state is not None:
        trainer.optimizer.load_state_dict(resume_state["optimizer"])
        trainer.update = int(resume_state["update"])
        trainer.best = resume_state["best"]
        trainer.evaluations = list(resume_state["evaluations"])
        _restore_rng(resume_state["rng"])
        if trainer.best is not None:
            source = args.resume.parent / "best.pt"
            if not source.is_file():
                raise FileNotFoundError(f"{args.resume} records a best checkpoint but {source} is missing")
            shutil.copy2(source, out / "best.pt")
        resumed_from = {"path": str(args.resume), "sha256": _sha256_file(args.resume),
                        "completed_epoch": int(resume_state["completed_epoch"])}

    log = _MetricsLog(out / "metrics.jsonl")
    try:
        _train(trainer, args, log, start_epoch)
    finally:
        log.close()

    summary = {
        "mode": "train", "objective_version": OBJECTIVE_VERSION, "objective": args.objective,
        "init": args.init, "seed": args.seed, "device": str(device),
        "data_manifest_sha256": data_sha, "input_hashes": input_hashes, "initial_hashes": initial_hashes,
        "initial_backbone_sha256": initial_hashes["backbone_sha256"],
        "initial_head_sha256": initial_hashes["head_sha256"],
        "training_rows": len(items), "excluded_rows": excluded,
        "updates_per_epoch": updates_per_epoch, "total_updates": total_updates,
        "warmup_updates": _warmup_updates(total_updates), "completed_epoch": args.epochs,
        "updates": trainer.update, "resumed_from": resumed_from,
        "evaluations": trainer.evaluations, "best": trainer.best,
        "best_sha256": _sha256_file(out / "best.pt") if (out / "best.pt").is_file() else None,
        "latest_sha256": _sha256_file(out / "latest.pt"),
        "peak_reserved_bytes": _reserved_peak(device), "memory_budget_bytes": MEMORY_BUDGET_BYTES,
        "within_memory_budget": _reserved_peak(device) < MEMORY_BUDGET_BYTES,
        "seconds": time.perf_counter() - started, "config": config,
    }
    _write_json(out / "training_summary.json", summary)
    return {"mode": "train", "output_dir": str(out), "summary": str(out / "training_summary.json"),
            "latest": str(out / "latest.pt"), "global_step": trainer.update}


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    result = run(args)
    print(json.dumps(_json_safe(result), ensure_ascii=False, sort_keys=True, allow_nan=False))
    if result.get("mode") == "overfit" and not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
