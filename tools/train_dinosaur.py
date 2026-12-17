"""Train the invariant slot encoder on frozen ViT patch features (DINOSAUR stage 1, S5-1).

Slot attention runs over frozen patch tokens of unaugmented glyphs, and a
feature decoder provides the self-supervised objective. The run then measures
unsupervised part discovery against the Make Me a Hanzi ruler (evaluation only),
trains a diagnostic SDF probe on the frozen slots, and optionally exports a slot
cache. No per-glyph label reaches the model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw, ImageFont

from sdmd.eval.component_masks import component_label_map, load_mmah, operator, top_level_children
from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
)
from sdmd.types import MMAH_DICTIONARY_PATH, MMAH_GRAPHICS_PATH


DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")
DEFAULT_UNIHAN = Path("data/unihan.p")
VALIDATION_SPLITS = ("val_in", "val_ood")
EXTRACT_BATCH = 64
FIGURE_GLYPHS = 24
# Sampling quotas for the figure: simple, ⿰, ⿱, enclosures, dense.
FIGURE_QUOTAS = (("simple", 4), ("⿰", 5), ("⿱", 5), ("enclosure", 5), ("dense", 5))
ENCLOSURE_RANGE = (0x2FF4, 0x2FFB)
OPERATOR_GROUPS = ("⿰", "⿱", "enclosure", "other")
PARTITION_KINDS = ("vertical-halves", "horizontal-halves", "quadrants")
# A foreground slot counts as owning a part when it wins the decoder-mask argmax
# on at least this many patches. The decoder can offset any gate value with its
# mask logit, so gate > 0.5 alone does not identify the slots in use.
OWNER_MIN_PATCHES = 4
METHODS = ("decoder", "encoder", *PARTITION_KINDS)
# Nine distinct colours for slots 1..9; the background slot is grey.
PALETTE = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128),
)
BACKGROUND_GREY = (150, 150, 150)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("dinov2-reg4-base", "random-reg4-base", "dinov2-base"),
                        default="dinov2-reg4-base")
    parser.add_argument("--img-size", type=int, choices=(224, 336, 448), default=336)
    parser.add_argument("--corpus", choices=("g0-train-traditional", "g0-train-all"), default="g0-train-traditional",
                        help="training population; the traditional corpus filters to Traditional-valid glyphs")
    parser.add_argument("--num-fg-slots", type=int, default=8)
    parser.add_argument("--content-dim", type=int, default=48)
    parser.add_argument("--num-iters", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15_000, help="stage 1 optimiser updates")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--gate-weight", type=float, default=1.5e-3)
    parser.add_argument("--entropy-weight", type=float, default=1e-3)
    parser.add_argument("--entropy-start", type=int, default=2_000,
                        help="first step at which the mask entropy term is applied")
    parser.add_argument("--probe-sdf-steps", type=int, default=4_000, help="diagnostic SDF probe updates; 0 skips")
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--export-slot-cache", action="store_true")
    parser.add_argument("--cache-repeats", type=int, default=4, help="slot encodings per training glyph in the cache")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="run this many stage 1 updates for throughput and memory, then exit")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--unihan", type=Path, default=DEFAULT_UNIHAN,
                        help="Unihan pickle used by the Traditional filter")
    parser.add_argument("--mmah-dictionary", type=Path, default=MMAH_DICTIONARY_PATH)
    parser.add_argument("--mmah-graphics", type=Path, default=MMAH_GRAPHICS_PATH)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--compile", action="store_true",
                        help="compile the slot encoder and feature decoder with torch.compile")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/dinosaur"))
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "steps": args.steps, "batch_size": args.batch_size, "num_fg_slots": args.num_fg_slots,
        "content_dim": args.content_dim, "num_iters": args.num_iters, "cache_repeats": args.cache_repeats,
        "eval_batch_size": args.eval_batch_size, "log_every": args.log_every,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name, value in {"warmup_steps": args.warmup_steps, "entropy_start": args.entropy_start,
                        "probe_sdf_steps": args.probe_sdf_steps, "profile_steps": args.profile_steps}.items():
        if value < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.min_lr <= args.lr:
        raise ValueError("--lr must be finite and positive, and --min-lr must lie in [0, --lr]")
    if not math.isfinite(args.probe_lr) or args.probe_lr <= 0:
        raise ValueError("--probe-lr must be finite and positive")
    if args.gate_weight < 0 or args.entropy_weight < 0:
        raise ValueError("loss weights cannot be negative")
    if args.profile_steps and args.export_slot_cache:
        raise ValueError("profiling exits before export; drop --export-slot-cache")


def _json_safe(value: Any) -> Any:
    """Convert paths, numpy scalars and non-finite floats into strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, torch.Tensor):
        return _json_safe(value.tolist())
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _digest(payload: Any) -> str:
    text = json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _mean(values: list[float]) -> float | None:
    return _finite(np.mean(values)) if values else None


def _count(module: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()))


def _cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def _reserved_peak(device: torch.device) -> int:
    return int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=resolve_amp_dtype(device),
                          enabled=device.type == "cuda")


def _config(args: argparse.Namespace) -> dict[str, Any]:
    return _json_safe(vars(args))


def _learning_rate(step: int, *, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to ``base_lr`` then cosine decay to ``min_lr``; ``step`` is 1-based."""
    warmup = min(warmup_steps, total_steps)
    if warmup > 0 and step <= warmup:
        return base_lr * step / warmup
    span = max(1, total_steps - warmup)
    progress = min(1.0, (step - warmup) / span)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _epoch_batches(size: int, batch_size: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    """Yield index batches from a fresh permutation per epoch, driven by a dedicated generator."""
    while True:
        order = torch.randperm(size, generator=generator)
        for start in range(0, size, batch_size):
            yield order[start:start + batch_size]


def _glyph_sdf(cache: Any, indices: Any) -> np.ndarray:
    """Return cached SDFs ``(N, 1, 128, 128)`` as float32 for the given cache rows."""
    return np.asarray(cache.array[np.asarray(indices, dtype=np.int64)], dtype=np.float32)


def _read_validation_rows(table_path: Path, cache: Any) -> list[dict[str, Any]]:
    columns = ["codepoint", "split", "glyph_cache_idx", "total_strokes"]
    rows = pq.read_table(table_path, columns=columns).to_pylist()
    selected = [row for row in rows if row["split"] in VALIDATION_SPLITS]
    codepoints = cache.metadata["codepoints"]
    for row in selected:
        index = row["glyph_cache_idx"]
        if index is None or not 0 <= index < len(codepoints) or codepoints[index] != row["codepoint"]:
            raise ValueError(f"SDF cache alignment mismatch for U+{row['codepoint']:04X}")
    return selected


def _build_extractor(args: argparse.Namespace):
    from sdmd.model.dino_features import FrozenViTPatchExtractor

    return FrozenViTPatchExtractor(args.backbone, img_size=args.img_size, seed=args.seed)


def _extract(extractor: Any, cache: Any, rows: Any, device: torch.device) -> torch.Tensor:
    from sdmd.model.dino_features import extract_patch_features

    return extract_patch_features(
        extractor, cache.array, np.asarray(rows, dtype=np.int64),
        batch_size=EXTRACT_BATCH, device=device,
    )


def _feature_shape(features: torch.Tensor, info: dict[str, Any]) -> tuple[int, int]:
    if features.ndim != 4 or features.shape[1] != features.shape[2]:
        raise ValueError(f"expected (N, grid, grid, C) features, got {tuple(features.shape)}")
    grid, channels = int(features.shape[1]), int(features.shape[3])
    if grid != info["grid"] or channels != info["embed_dim"]:
        raise ValueError("extracted features do not match the extractor's grid and width")
    return grid, channels


class _PinnedFeaturePrefetcher:
    """Overlap CPU gather and pinned PCIe transfer with GPU compute."""

    def __init__(
        self,
        features: torch.Tensor,
        batches: Iterator[torch.Tensor],
        *,
        batch_size: int,
        steps: int,
        device: torch.device,
        secondary: torch.Tensor | None = None,
    ) -> None:
        self._features = features
        self._secondary = secondary
        self._batches = batches
        self._steps = steps
        self._device = device
        self._is_cuda = device.type == "cuda"
        self._amp_dtype = resolve_amp_dtype(device) if self._is_cuda else torch.float32
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        if self._is_cuda:
            self._host_bufs = [
                torch.empty((batch_size, *features.shape[1:]), dtype=features.dtype, pin_memory=True)
                for _ in range(2)
            ]
            self._sec_bufs = (
                [
                    torch.empty((batch_size, *secondary.shape[1:]), dtype=secondary.dtype, pin_memory=True)
                    for _ in range(2)
                ]
                if secondary is not None
                else None
            )
            self._copy_stream = torch.cuda.Stream(device=device)
            self._slot_done: list[torch.cuda.Event | None] = [None, None]
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        else:
            self._thread = None

    def _worker(self) -> None:
        try:
            for step in range(self._steps):
                if self._stop.is_set():
                    break
                index = next(self._batches)
                n = int(index.shape[0])
                slot = step & 1
                prev = self._slot_done[slot]
                if prev is not None:
                    prev.synchronize()
                host_slice = self._host_bufs[slot][:n]
                torch.index_select(self._features, 0, index, out=host_slice)
                sec_slice = None
                if self._secondary is not None and self._sec_bufs is not None:
                    sec_slice = self._sec_bufs[slot][:n]
                    torch.index_select(self._secondary, 0, index, out=sec_slice)
                with torch.cuda.stream(self._copy_stream):
                    gpu_feat_raw = host_slice.to(self._device, non_blocking=True)
                    gpu_sec_raw = (
                        sec_slice.to(self._device, non_blocking=True)
                        if sec_slice is not None
                        else None
                    )
                    copied = torch.cuda.Event()
                    copied.record(self._copy_stream)
                    self._slot_done[slot] = copied
                    gpu_feat = gpu_feat_raw.to(dtype=self._amp_dtype)
                    gpu_sec = gpu_sec_raw.float() if gpu_sec_raw is not None else None
                    ready = torch.cuda.Event()
                    ready.record(self._copy_stream)
                self._queue.put((gpu_feat, gpu_sec, ready))
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            self._error = exc
            self._queue.put(None)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
        if not self._is_cuda:
            for _ in range(self._steps):
                index = next(self._batches)
                feat = torch.index_select(self._features, 0, index).to(self._device).float()
                sec = (
                    torch.index_select(self._secondary, 0, index).to(self._device).float()
                    if self._secondary is not None
                    else None
                )
                yield feat, sec
            return
        try:
            for _ in range(self._steps):
                item = self._queue.get()
                if item is None:
                    assert self._error is not None
                    raise self._error
                gpu_feat, gpu_sec, ready = item
                torch.cuda.current_stream(self._device).wait_event(ready)
                yield gpu_feat, gpu_sec
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._thread.join(timeout=5.0)


def _train_encoder(args, features, device, *, grid, channels, steps, log_path):
    """Stage 1: train slot attention and the feature decoder on unaugmented glyph features."""
    from sdmd.model.slot_attention import DINOSAURFeatureDecoder, InvariantSlotAttention, dinosaur_loss

    encoder = InvariantSlotAttention(
        in_dim=channels, num_fg_slots=args.num_fg_slots,
        content_dim=args.content_dim, num_iters=args.num_iters,
    ).to(device)
    decoder = DINOSAURFeatureDecoder(feat_dim=channels, content_dim=args.content_dim).to(device)
    parameters = [*encoder.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0, fused=device.type == "cuda")
    data_generator = torch.Generator().manual_seed(args.seed)
    noise_generator = (
        torch.Generator(device=device).manual_seed(args.seed + 1)
        if device.type == "cuda"
        else torch.Generator().manual_seed(args.seed + 1)
    )
    batches = _epoch_batches(len(features), args.batch_size, data_generator)
    forward_encoder = torch.compile(encoder) if args.compile else encoder
    forward_decoder = torch.compile(decoder) if args.compile else decoder
    profiler = PeakMemoryProfiler(device).start()
    encoder.train()
    decoder.train()
    last: dict[str, Any] = {}
    started = time.perf_counter()
    prefetcher = _PinnedFeaturePrefetcher(
        features, batches, batch_size=args.batch_size, steps=steps, device=device,
    )
    with log_path.open("w", encoding="utf-8") as log:
        for step, (batch, _) in enumerate(prefetcher, start=1):
            lr = _learning_rate(step, base_lr=args.lr, min_lr=args.min_lr,
                                warmup_steps=args.warmup_steps, total_steps=steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            count = batch.shape[0]
            target = batch.reshape(count, grid * grid, channels)
            entropy_weight = args.entropy_weight if step >= args.entropy_start else 0.0
            with _autocast(device):
                encoding = forward_encoder(batch, generator=noise_generator)
                recon, masks = forward_decoder(encoding, (grid, grid))
            losses = dinosaur_loss(
                target, recon.float(), masks.float(), encoding.gate.float(),
                gate_weight=args.gate_weight, entropy_weight=entropy_weight,
            )
            total = losses["total"]
            if not torch.isfinite(total):
                raise FloatingPointError("non-finite DINOSAUR loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            profiler.record(count)
            if step % args.log_every == 0 or step == steps:
                active = (encoding.gate.detach().float() > 0.5).sum(dim=1).float().mean()
                last = {
                    "step": step, "lr": lr, "total": float(total.detach()),
                    "mse": float(losses["mse"].detach()), "gate": float(losses["gate"].detach()),
                    "entropy": float(losses["entropy"].detach()),
                    "active_slots": float(active), "seconds": time.perf_counter() - started,
                }
                line = json.dumps(_json_safe(last), sort_keys=True, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
    stage_profile = profiler.stop()
    return encoder, decoder, stage_profile, last, time.perf_counter() - started


def _operator_group(op: str | None) -> str:
    if op == "⿰":
        return "⿰"
    if op == "⿱":
        return "⿱"
    if op is not None and ENCLOSURE_RANGE[0] <= ord(op) <= ENCLOSURE_RANGE[1]:
        return "enclosure"
    return "other"


def _method_means(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method in METHODS:
        aris = [r["scores"][method]["fg_ari"] for r in records if r["scores"][method]["fg_ari"] is not None]
        mbos = [r["scores"][method]["mbo"] for r in records if r["scores"][method]["mbo"] is not None]
        summary[method] = {
            "fg_ari": _mean(aris), "mbo": _mean(mbos),
            "fg_ari_count": len(aris), "mbo_count": len(mbos),
        }
    return summary


def _part_summary(records: list[dict[str, Any]], status: dict[str, Any]) -> dict[str, Any]:
    if status["status"] != "measured":
        return {**status, "scored_glyphs": 0}
    by_operator = {}
    for group in OPERATOR_GROUPS:
        subset = [r for r in records if r["operator"] == group]
        by_operator[group] = {"glyphs": len(subset), "methods": _method_means(subset)}
    return {**status, "scored_glyphs": len(records), "methods": _method_means(records),
            "by_operator": by_operator}


def _load_ruler(args, characters: set[str]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    missing = [str(path) for path in (args.mmah_dictionary, args.mmah_graphics) if not path.exists()]
    if missing:
        return None, {"status": "unmeasured",
                      "reason": "Make Me a Hanzi files not found: " + ", ".join(missing)}
    records = load_mmah(args.mmah_dictionary, args.mmah_graphics, characters=characters)
    return records, {"status": "measured", "reason": None, "characters_with_records": len(records)}


def _evaluate_split(split, rows, features, *, encoder, decoder, cache, grid, args, device, ruler, ruler_status):
    """Feature MSE, slot counts, stroke correlation and ruler-based part discovery for one split."""
    from sdmd.eval.segmentation import (
        fixed_partition_labels,
        foreground_ari,
        hard_labels_from_masks,
        mean_best_overlap,
        spearman_rho,
    )
    from sdmd.model.slot_attention import dinosaur_loss

    count = len(rows)
    generator = torch.Generator().manual_seed(args.seed + 1000)
    cache_indices = np.asarray([row["glyph_cache_idx"] for row in rows], dtype=np.int64)
    mse_total = 0.0
    active_all: list[int] = []
    owners_all: list[int] = []
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, count, args.eval_batch_size):
            stop = min(count, start + args.eval_batch_size)
            batch = features[start:stop].to(device).float()
            target = batch.reshape(batch.shape[0], grid * grid, batch.shape[-1])
            with _autocast(device):
                encoding = encoder(batch, generator=generator)
                recon, masks = decoder(encoding, (grid, grid))
            losses = dinosaur_loss(target, recon.float(), masks.float(), encoding.gate.float(),
                                   gate_weight=args.gate_weight, entropy_weight=0.0)
            mse_total += float(losses["mse"]) * (stop - start)
            gate = encoding.gate.float().cpu().numpy()
            decoder_masks = masks.float().cpu().numpy()
            attention = encoding.attn.float().cpu().numpy()
            active_all.extend(int(value) for value in (gate > 0.5).sum(axis=1))
            winners = decoder_masks.argmax(axis=1)
            for row_winners in winners:
                counts = np.bincount(row_winners, minlength=decoder_masks.shape[1])[1:]
                owners_all.append(int((counts >= OWNER_MIN_PATCHES).sum()))
            if ruler is None:
                continue
            sdf = _glyph_sdf(cache, cache_indices[start:stop])
            for j, row in enumerate(rows[start:stop]):
                char = chr(row["codepoint"])
                if char not in ruler:
                    continue
                dictionary_record, graphics_record = ruler[char]
                if top_level_children(dictionary_record) < 2:
                    continue
                ink = sdf[j, 0] > 0
                label = component_label_map(dictionary_record, graphics_record, ink)
                if label is None:
                    continue
                valid = label > 0
                slots = decoder_masks.shape[1]
                predictions = {
                    "decoder": hard_labels_from_masks(decoder_masks[j].reshape(slots, grid, grid)),
                    "encoder": hard_labels_from_masks(attention[j].reshape(slots, grid, grid)),
                }
                for kind in PARTITION_KINDS:
                    predictions[kind] = fixed_partition_labels(kind, ink)
                scores = {
                    method: {
                        "fg_ari": foreground_ari(pred, label, valid),
                        "mbo": mean_best_overlap(pred, label, valid, exclude_pred=(0,)),
                    }
                    for method, pred in predictions.items()
                }
                records.append({"operator": _operator_group(operator(dictionary_record)), "scores": scores})

    active = np.asarray(active_all, dtype=np.int64)
    histogram = np.bincount(active, minlength=args.num_fg_slots + 1) if active.size else np.zeros(
        args.num_fg_slots + 1, dtype=np.int64)
    paired = [(a, row["total_strokes"]) for a, row in zip(active_all, rows) if row["total_strokes"] is not None]
    rho = None
    if len(paired) >= 2:
        rho = _finite(spearman_rho(np.array([a for a, _ in paired]), np.array([s for _, s in paired])))
    owner_pairs = [(o, row["total_strokes"]) for o, row in zip(owners_all, rows) if row["total_strokes"] is not None]
    owner_rho = None
    if len(owner_pairs) >= 2:
        owner_rho = _finite(spearman_rho(np.array([o for o, _ in owner_pairs]), np.array([s for _, s in owner_pairs])))
    owners = np.asarray(owners_all, dtype=np.int64)
    owner_histogram = np.bincount(owners, minlength=args.num_fg_slots + 1) if owners.size else np.zeros(
        args.num_fg_slots + 1, dtype=np.int64)
    return {
        "glyphs": count,
        "feature_mse": _finite(mse_total / count) if count else None,
        "active_slots": {"mean": _mean(active_all),
                         "histogram": {str(k): int(v) for k, v in enumerate(histogram)}},
        "stroke_count_spearman": {"rho": rho, "rows": len(paired)},
        "owning_slots": {"mean": _mean(owners_all), "min_patches": OWNER_MIN_PATCHES,
                         "histogram": {str(k): int(v) for k, v in enumerate(owner_histogram)},
                         "stroke_count_spearman": {"rho": owner_rho, "rows": len(owner_pairs)}},
        "part_discovery": _part_summary(records, ruler_status),
    }


def _train_probe(args, *, encoder, train_features, train_rows, cache, device):
    """Diagnostic SDF probe on frozen slots; L1 loss against the cached SDF of training glyphs."""
    from sdmd.model.slot_attention import SlotConvProbeDecoder, probe_loss

    probe = SlotConvProbeDecoder(args.content_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.probe_lr, weight_decay=0.0,
                                  fused=device.type == "cuda")
    encoder.eval()
    data_generator = torch.Generator().manual_seed(args.seed + 3000)
    noise_generator = (
        torch.Generator(device=device).manual_seed(args.seed + 2000)
        if device.type == "cuda"
        else torch.Generator().manual_seed(args.seed + 2000)
    )
    batches = _epoch_batches(len(train_features), args.batch_size, data_generator)
    train_sdfs = torch.from_numpy(np.ascontiguousarray(cache.array[train_rows]))
    prefetcher = _PinnedFeaturePrefetcher(
        train_features, batches, batch_size=args.batch_size, steps=args.probe_sdf_steps,
        device=device, secondary=train_sdfs,
    )
    floor = min(args.min_lr, args.probe_lr)
    probe.train()
    started = time.perf_counter()
    last_loss = float("nan")
    for step, (features, target) in enumerate(prefetcher, start=1):
        assert target is not None
        lr = _learning_rate(step, base_lr=args.probe_lr, min_lr=floor, warmup_steps=0,
                            total_steps=args.probe_sdf_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.no_grad(), _autocast(device):
            encoding = encoder(features, generator=noise_generator)
        packed = encoding.packed().detach().float()
        with _autocast(device):
            prediction = probe(packed)
        loss = probe_loss(prediction.float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite probe loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
    probe.eval()
    return probe, {
        "steps": args.probe_sdf_steps, "probe_lr": args.probe_lr,
        "final_loss": _finite(last_loss), "parameter_count": _count(probe),
        "seconds": time.perf_counter() - started,
    }


def _evaluate_probe(probe, *, encoder, val_sets, cache, args, device) -> dict[str, Any]:
    """Mask IoU (pred > 0 against target > 0) and mean L1 on validation glyphs.

    Two glyphs with empty ink in both prediction and target score an IoU of 1.
    """
    probe.eval()
    encoder.eval()
    results: dict[str, Any] = {}
    with torch.no_grad():
        for split in VALIDATION_SPLITS:
            rows = val_sets[split]["rows"]
            features = val_sets[split]["features"]
            indices = np.asarray([row["glyph_cache_idx"] for row in rows], dtype=np.int64)
            generator = torch.Generator().manual_seed(args.seed + 1000)
            ious: list[float] = []
            l1s: list[float] = []
            for start in range(0, len(rows), args.eval_batch_size):
                stop = min(len(rows), start + args.eval_batch_size)
                batch = features[start:stop].to(device).float()
                with _autocast(device):
                    encoding = encoder(batch, generator=generator)
                    prediction = probe(encoding.packed().float())
                pred = prediction.float().cpu().numpy()
                target = _glyph_sdf(cache, indices[start:stop])
                pred_ink = pred[:, 0] > 0
                target_ink = target[:, 0] > 0
                intersection = np.logical_and(pred_ink, target_ink).sum(axis=(1, 2))
                union = np.logical_or(pred_ink, target_ink).sum(axis=(1, 2))
                iou = np.where(union > 0, intersection / np.maximum(union, 1), 1.0)
                ious.extend(float(v) for v in iou)
                l1s.extend(float(v) for v in np.abs(pred - target).mean(axis=(1, 2, 3)))
            results[split] = {"glyphs": len(rows), "mask_iou": _mean(ious), "l1": _mean(l1s)}
    return results


def _choose_figure_glyphs(entries: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """Pick up to ``FIGURE_GLYPHS`` validation glyphs by category quota, then fill from anywhere."""
    rng = np.random.default_rng(seed)
    order = sorted(range(len(entries)), key=lambda i: (entries[i]["codepoint"], entries[i]["split"]))
    predicates = {
        "simple": lambda e: e["strokes"] is not None and 4 <= e["strokes"] <= 7,
        "⿰": lambda e: e["operator"] == "⿰",
        "⿱": lambda e: e["operator"] == "⿱",
        "enclosure": lambda e: e["operator"] is not None
        and ENCLOSURE_RANGE[0] <= ord(e["operator"]) <= ENCLOSURE_RANGE[1],
        "dense": lambda e: e["strokes"] is not None and 20 <= e["strokes"] <= 28,
    }
    chosen: list[int] = []

    def pick(candidates: list[int], quota: int) -> None:
        pool = [i for i in candidates if i not in chosen]
        take = min(quota, len(pool))
        if take:
            chosen.extend(pool[k] for k in rng.choice(len(pool), size=take, replace=False))

    for name, quota in FIGURE_QUOTAS:
        pick([i for i in order if predicates[name](entries[i])], quota)
    pick(order, FIGURE_GLYPHS - len(chosen))
    return [entries[i] for i in chosen]


def _label_rgb(labels: np.ndarray, ink: np.ndarray) -> np.ndarray:
    table = np.array([BACKGROUND_GREY, *PALETTE], dtype=np.uint8)
    rgb = np.full((labels.shape[0], labels.shape[1], 3), 255, dtype=np.uint8)
    index = np.where(labels > 0, 1 + (labels - 1) % len(PALETTE), 0)
    rgb[ink] = table[index[ink]]
    return rgb


def _render_figure(path: Path, panels: list[dict[str, Any]]) -> None:
    tile, pad, label_height = 128, 6, 12
    width = 3 * tile + 4 * pad
    height = len(panels) * (label_height + tile + pad) + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for row, panel in enumerate(panels):
        top = pad + row * (label_height + tile + pad)
        for col, (title, pixels) in enumerate(zip(("glyph", "decoder", "encoder"), panel["tiles"])):
            left = pad + col * (tile + pad)
            draw.text((left, top), f"U+{panel['codepoint']:04X} k={panel['active']} {title}",
                      fill=(0, 0, 0), font=font)
            canvas.paste(Image.fromarray(pixels), (left, top + label_height))
    canvas.save(path)


def _write_segmentation_figure(args, *, encoder, decoder, cache, val_sets, ruler, grid, device, out) -> dict[str, Any]:
    """Render the three-panel figure for a seeded selection of validation glyphs."""
    from sdmd.eval.segmentation import hard_labels_from_masks

    entries = []
    for split in VALIDATION_SPLITS:
        for position, row in enumerate(val_sets[split]["rows"]):
            char = chr(row["codepoint"])
            op = operator(ruler[char][0]) if ruler is not None and char in ruler else None
            entries.append({"split": split, "position": position, "codepoint": row["codepoint"],
                            "strokes": row["total_strokes"], "operator": op,
                            "cache_index": row["glyph_cache_idx"]})
    if not entries:
        return {"path": None, "glyphs": 0}
    chosen = _choose_figure_glyphs(entries, seed=args.seed)
    features = torch.stack([val_sets[e["split"]]["features"][e["position"]] for e in chosen]).to(device).float()
    generator = torch.Generator().manual_seed(args.seed + 1000)
    slots = args.num_fg_slots + 1
    with torch.no_grad(), _autocast(device):
        encoding = encoder(features, generator=generator)
        _, masks = decoder(encoding, (grid, grid))
    gate = encoding.gate.float().cpu().numpy()
    attention = encoding.attn.float().cpu().numpy()
    decoder_masks = masks.float().cpu().numpy()
    sdf = _glyph_sdf(cache, [e["cache_index"] for e in chosen])
    panels = []
    selected = []
    for j, entry in enumerate(chosen):
        ink = sdf[j, 0] > 0
        glyph = np.full((128, 128, 3), 255, dtype=np.uint8)
        glyph[ink] = 0
        dec_labels = hard_labels_from_masks(decoder_masks[j].reshape(slots, grid, grid))
        enc_labels = hard_labels_from_masks(attention[j].reshape(slots, grid, grid))
        active = int((gate[j] > 0.5).sum())
        panels.append({"codepoint": entry["codepoint"], "active": active, "tiles": [
            glyph, _label_rgb(dec_labels, ink), _label_rgb(enc_labels, ink)]})
        selected.append({"codepoint": f"U+{entry['codepoint']:04X}", "split": entry["split"],
                         "active_slots": active, "total_strokes": entry["strokes"],
                         "operator": entry["operator"]})
    path = out / "segmentation_val.png"
    _render_figure(path, panels)
    return {"path": str(path), "glyphs": len(chosen), "selected": selected}


def _export_slot_cache(args, *, encoder, train_features, train_rows, train_codepoints, dataset, device, out,
                       config, dinosaur_sha, grid) -> dict[str, Any]:
    """Encode every training glyph several times with fixed noise seeds, in eval mode."""
    repeats = args.cache_repeats
    count = len(train_features)
    width = 5 + args.content_dim
    packed = torch.empty((count, repeats, args.num_fg_slots, width), dtype=torch.float16)
    encoder.eval()
    with torch.no_grad():
        for repeat in range(repeats):
            generator = torch.Generator().manual_seed(args.seed + 10_000 + repeat)
            for start in range(0, count, args.eval_batch_size):
                stop = min(count, start + args.eval_batch_size)
                batch = train_features[start:stop].to(device).float()
                with _autocast(device):
                    encoding = encoder(batch, generator=generator)
                packed[start:stop, repeat] = encoding.packed().float().cpu().half()
    path = out / "slots_cache.pt"
    torch.save({
        "packed": packed,
        "codepoints": list(train_codepoints),
        "cache_indices": torch.as_tensor(train_rows, dtype=torch.long),
        "config": config,
        "split_sha256": dataset.split_sha256,
        "backbone": args.backbone,
        "img_size": args.img_size,
        "dinosaur_sha256": dinosaur_sha,
        "grid": grid,
    }, path)
    return {"path": str(path), "glyphs": count, "repeats": repeats, "shape": list(packed.shape),
            "sha256": _sha256_file(path)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    args.out_dir = default_output_dir(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir
    config = _config(args)
    _write_json(out / "config.json", config)

    from sdmd.flow_data import FlowDataset

    script_mode = "filter-traditional" if args.corpus == "g0-train-traditional" else "none"
    dataset = FlowDataset(
        args.data_dir, args.sdf_cache, mode="unconditional", split_manifest=args.split_manifest,
        script_mode=script_mode, unihan_path=args.unihan,
    )
    if len(dataset) < 1:
        raise ValueError("DINOSAUR training population is empty")
    if args.split_manifest is not None:
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        if manifest["split_sha256"] != dataset.split_sha256:
            raise ValueError("glyph table does not match the frozen split manifest")
    population = dataset.population
    population_sha = _digest(population)
    _write_json(out / "population.json", population)
    cache = dataset.cache
    all_rows = dataset._indices.numpy().astype(np.int64)
    all_codepoints = list(population["codepoints"])
    take = len(all_rows) if not args.profile_steps else min(len(all_rows), args.profile_steps * args.batch_size)
    train_rows = all_rows[:take]
    train_codepoints = all_codepoints[:take]
    val_rows = _read_validation_rows(args.data_dir / "characters_v2.parquet", cache)

    extract_started = time.perf_counter()
    extractor = _build_extractor(args).to(device)
    info = {
        "backbone": args.backbone, "img_size": args.img_size, "grid": int(extractor.grid),
        "embed_dim": int(extractor.embed_dim), "num_prefix_tokens": int(extractor.num_prefix_tokens),
    }
    train_features = _extract(extractor, cache, train_rows, device)
    grid, channels = _feature_shape(train_features, info)
    val_sets: dict[str, dict[str, Any]] = {}
    if not args.profile_steps:
        for split in VALIDATION_SPLITS:
            rows = [row for row in val_rows if row["split"] == split]
            features = _extract(extractor, cache, [row["glyph_cache_idx"] for row in rows], device)
            val_sets[split] = {"rows": rows, "features": features}
    extraction_peak = _reserved_peak(device)
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    extraction_seconds = time.perf_counter() - extract_started

    steps = args.profile_steps or args.steps
    encoder, decoder, stage_profile, final_losses, stage1_seconds = _train_encoder(
        args, train_features, device, grid=grid, channels=channels, steps=steps,
        log_path=out / "log.jsonl",
    )
    parameter_counts = {"encoder": _count(encoder), "decoder": _count(decoder)}
    if args.profile_steps:
        profile = {
            **stage_profile,
            "steps": steps, "batch_size": args.batch_size, "device": str(device),
            "backbone": args.backbone, "img_size": args.img_size, "grid": grid,
            "feature_channels": channels, "population_size": len(all_rows),
            "profiled_glyphs": len(train_rows), "extraction_seconds": extraction_seconds,
            "parameter_counts": parameter_counts, "final_losses": final_losses, "config": config,
        }
        _write_json(out / "profile.json", profile)
        return profile

    dinosaur_path = out / "dinosaur.pt"
    torch.save({
        "encoder_state": _cpu_state(encoder), "decoder_state": _cpu_state(decoder),
        "config": config, "population_sha256": population_sha, "split_sha256": dataset.split_sha256,
        "backbone": args.backbone, "img_size": args.img_size, "grid": grid, "feat_dim": channels,
        "content_dim": args.content_dim, "num_fg_slots": args.num_fg_slots, "steps": args.steps,
    }, dinosaur_path)
    dinosaur_sha = _sha256_file(dinosaur_path)

    eval_started = time.perf_counter()
    encoder.eval()
    decoder.eval()
    characters = {chr(row["codepoint"]) for split in VALIDATION_SPLITS for row in val_sets[split]["rows"]}
    ruler, ruler_status = _load_ruler(args, characters)
    evaluation = {
        split: _evaluate_split(
            split, val_sets[split]["rows"], val_sets[split]["features"], encoder=encoder, decoder=decoder,
            cache=cache, grid=grid, args=args, device=device, ruler=ruler, ruler_status=ruler_status,
        )
        for split in VALIDATION_SPLITS
    }
    eval_seconds = time.perf_counter() - eval_started

    probe_started = time.perf_counter()
    if args.probe_sdf_steps:
        probe, probe_info = _train_probe(args, encoder=encoder, train_features=train_features,
                                         train_rows=train_rows, cache=cache, device=device)
        probe_results: dict[str, Any] = {
            **probe_info,
            **_evaluate_probe(probe, encoder=encoder, val_sets=val_sets, cache=cache, args=args, device=device),
        }
        parameter_counts["probe"] = _count(probe)
        del probe
    else:
        probe_results = {"skipped": True, "reason": "--probe-sdf-steps is 0"}
    probe_seconds = time.perf_counter() - probe_started

    figure_started = time.perf_counter()
    figure = _write_segmentation_figure(
        args, encoder=encoder, decoder=decoder, cache=cache, val_sets=val_sets, ruler=ruler,
        grid=grid, device=device, out=out,
    )
    figure_seconds = time.perf_counter() - figure_started

    export_started = time.perf_counter()
    slot_cache = None
    if args.export_slot_cache:
        slot_cache = _export_slot_cache(
            args, encoder=encoder, train_features=train_features, train_rows=train_rows,
            train_codepoints=train_codepoints, dataset=dataset, device=device, out=out,
            config=config, dinosaur_sha=dinosaur_sha, grid=grid,
        )
    export_seconds = time.perf_counter() - export_started

    summary = {
        "config": config,
        "population_size": len(dataset),
        "population_sha256": population_sha,
        "split_sha256": dataset.split_sha256,
        "extractor": info,
        "grid": grid,
        "feature_channels": channels,
        "validation_glyphs": {split: len(val_sets[split]["rows"]) for split in VALIDATION_SPLITS},
        "parameter_counts": parameter_counts,
        "timings_seconds": {
            "extraction": extraction_seconds, "stage1": stage1_seconds, "evaluation": eval_seconds,
            "probe": probe_seconds, "figure": figure_seconds, "export": export_seconds,
        },
        "stage1_throughput": stage_profile,
        "peak_reserved_bytes": max(extraction_peak, _reserved_peak(device)),
        "final_losses": final_losses,
        "evaluation": evaluation,
        "probe": probe_results,
        "segmentation_figure": figure,
        "slot_cache": slot_cache,
    }
    _write_json(out / "training_summary.json", summary)
    return {"output_dir": str(out), "dinosaur": str(dinosaur_path),
            "summary": str(out / "training_summary.json"), "global_step": steps}


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    print(json.dumps(_json_safe(run(args)), ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
