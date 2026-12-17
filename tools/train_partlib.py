"""Train the part-library autoencoder (PL-1, plan v3b) and measure part discovery.

Every glyph is explained as the hard-max union of a few boxed prototypes drawn
from one shared library. The only training signal is reconstruction, with
k-means pulls, leave-one-out presence, absent-slot proposals and an overlap
penalty. No per-glyph label, IDS, Make Me a Hanzi data or layout template
reaches the model. The Make Me a Hanzi ruler is used only after training, to
measure part discovery and purity.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sdmd.eval.component_masks import (
    component_label_map,
    operator,
    top_level_child_tokens,
    top_level_children,
)
from sdmd.eval.part_purity import (
    component_counts,
    component_identity,
    match_slots,
    owning_slot_count,
    purity_report,
)
from sdmd.eval.segmentation import fixed_partition_labels, foreground_ari, mean_best_overlap, spearman_rho
from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_device,
    seed_everything,
)
from sdmd.model.part_library import (
    PartLibraryAutoencoder,
    part_library_loss,
    restart_prototypes,
)
from sdmd.types import MMAH_DICTIONARY_PATH, MMAH_GRAPHICS_PATH
from tools.train_dinosaur import (
    DEFAULT_DATA,
    DEFAULT_SDF,
    DEFAULT_UNIHAN,
    OPERATOR_GROUPS,
    PALETTE,
    PARTITION_KINDS,
    VALIDATION_SPLITS,
    _choose_figure_glyphs,
    _config,
    _count,
    _cpu_state,
    _digest,
    _epoch_batches,
    _finite,
    _glyph_sdf,
    _json_safe,
    _label_rgb,
    _learning_rate,
    _load_ruler,
    _mean,
    _operator_group,
    _read_validation_rows,
    _reserved_peak,
    _sha256_file,
    _write_json,
)

METHODS = ("library", *PARTITION_KINDS)
GATE_RECONSTRUCTION_IOU = 0.80
GATE_PURITY = 0.5
GATE_NMI_MARGIN = 0.1
GATE_RECALL = 0.5
GATE_STROKE_RHO = 0.35
FIGURE_GLYPHS = 24
FIGURE_PROTOTYPES = 128
FIGURE_CELLS = 16
EXAMPLE_PROTOTYPES = 24
EXAMPLES_PER_PROTOTYPE = 6
EXAMPLE_TILE = 128
USED_THRESHOLD = 10
VALIDATION_SUBSET = 512
SLOT_COLOUR = PALETTE[0]
INK_GREY = (200, 200, 200)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("g0-train-traditional", "g0-train-all"), default="g0-train-traditional",
                        help="training population; the traditional corpus filters to Traditional-valid glyphs")
    parser.add_argument("--num-prototypes", type=int, default=1024)
    parser.add_argument("--prototype-size", type=int, default=64)
    parser.add_argument("--num-slots", type=int, default=6)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4, help="encoder learning rate")
    parser.add_argument("--library-lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01, help="encoder weight decay; the library has none")
    parser.add_argument("--min-lr", type=float, default=1e-5,
                        help="cosine floor for the encoder; the library is scaled in proportion")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--presence-warmup", type=int, default=2_000,
                        help="steps with every slot present; the presence head trains throughout")
    parser.add_argument("--presence-threshold", type=float, default=3e-3,
                        help="minimum per-glyph reconstruction gain for a slot to be present")
    parser.add_argument("--presence-loss-weight", type=float, default=0.1)
    parser.add_argument("--proposal-weight", type=float, default=0.5,
                        help="weight of the absent-slot proposal loss")
    parser.add_argument("--codebook-weight", type=float, default=0.1)
    parser.add_argument("--commit-weight", type=float, default=0.05)
    parser.add_argument("--overlap-weight", type=float, default=0.05)
    parser.add_argument("--pool-weight", type=float, default=0.5)
    parser.add_argument("--restart-interval", type=int, default=250)
    parser.add_argument("--restart-idle", type=int, default=1_000,
                        help="prototypes unused for this many steps are eligible for restart")
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="run this many updates for throughput and memory, then exit")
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
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/partlib"))
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "steps": args.steps, "batch_size": args.batch_size, "num_prototypes": args.num_prototypes,
        "prototype_size": args.prototype_size, "num_slots": args.num_slots,
        "eval_batch_size": args.eval_batch_size, "log_every": args.log_every,
        "restart_interval": args.restart_interval, "restart_idle": args.restart_idle,
        "eval_every": args.eval_every,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    non_negative = {
        "warmup_steps": args.warmup_steps, "presence_warmup": args.presence_warmup,
        "profile_steps": args.profile_steps, "weight_decay": args.weight_decay,
        "presence_threshold": args.presence_threshold, "presence_loss_weight": args.presence_loss_weight,
        "proposal_weight": args.proposal_weight,
        "codebook_weight": args.codebook_weight, "commit_weight": args.commit_weight,
        "overlap_weight": args.overlap_weight, "pool_weight": args.pool_weight,
    }
    for name, value in non_negative.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.min_lr <= args.lr:
        raise ValueError("--lr must be finite and positive, and --min-lr must lie in [0, --lr]")
    if not math.isfinite(args.library_lr) or args.library_lr <= 0:
        raise ValueError("--library-lr must be finite and positive")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("--grad-clip must be finite and positive")


def _forward_sdf(model, sdf: torch.Tensor, device: torch.device, batch_size: int, presence: str = "hard"):
    """Yield ``(start, stop, batch, output)`` over a CPU SDF tensor, with no gradients."""
    for start in range(0, sdf.shape[0], batch_size):
        stop = min(sdf.shape[0], start + batch_size)
        batch = sdf[start:stop].to(device).float()
        with torch.no_grad():
            output = model(batch, presence=presence)
        yield start, stop, batch, output


def _glyph_scores(recon: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-glyph mean absolute error and ink IoU (``pred > 0`` against ``x > 0``; empty pairs score 1)."""
    l1 = (recon - target).abs().mean(dim=(1, 2, 3)).cpu().numpy()
    pred = recon[:, 0] > 0
    truth = target[:, 0] > 0
    intersection = (pred & truth).sum(dim=(1, 2)).double()
    union = (pred | truth).sum(dim=(1, 2)).double()
    iou = torch.where(union > 0, intersection / union.clamp_min(1.0), torch.ones_like(union))
    return l1, iou.cpu().numpy()


def _quick_validation(model, sdf: torch.Tensor, device: torch.device, batch_size: int) -> dict[str, Any]:
    l1s: list[float] = []
    ious: list[float] = []
    for _, _, batch, output in _forward_sdf(model, sdf, device, batch_size):
        l1, iou = _glyph_scores(output.recon, batch)
        l1s.extend(float(v) for v in l1)
        ious.extend(float(v) for v in iou)
    return {"glyphs": len(l1s), "l1": _mean(l1s), "ink_iou": _mean(ious)}


def _restart_idle(model, optimizer, output, last_used: torch.Tensor, step: int, idle: int) -> list[int]:
    """Replace idle prototypes with the worst-explained present crops of this batch."""
    unused = torch.nonzero(step - last_used >= idle).flatten()
    if unused.numel() == 0:
        return []
    present = output.present.reshape(-1) > 0.5
    available = int(present.sum())
    count = min(int(unused.numel()), available)
    if count == 0:
        return []
    unused = unused[torch.argsort(last_used[unused], stable=True)][:count]
    distance = output.distance.reshape(-1).masked_fill(~present, -math.inf)
    worst = torch.topk(distance, count).indices
    crops = output.crops.detach().reshape(-1, 1, output.crops.shape[-2], output.crops.shape[-1])[worst]
    restart_prototypes(model.library, optimizer, unused, crops)
    last_used[unused] = step
    return [int(row) for row in unused.tolist()]


def _train(args, model, glyphs: torch.Tensor, device: torch.device, *, steps: int, log_path: Path,
           quick_sdf: torch.Tensor | None) -> dict[str, Any]:
    """Train the encoder and the library; restarts and validation are logged to ``log_path``."""
    encoder_parameters = list(model.encoder.parameters())
    library_parameters = list(model.library.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": library_parameters, "lr": args.library_lr, "weight_decay": 0.0},
        ],
        fused=device.type == "cuda",
    )
    parameters = [*encoder_parameters, *library_parameters]
    data_generator = torch.Generator().manual_seed(args.seed + 1)
    batches = _epoch_batches(glyphs.shape[0], args.batch_size, data_generator)
    last_used = torch.zeros(model.library.num_prototypes, dtype=torch.long, device=device)
    floor = args.min_lr / args.lr
    restarts: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    final: dict[str, float] = {}
    profiler = PeakMemoryProfiler(device).start()
    started = time.perf_counter()
    model.train()
    with log_path.open("w", encoding="utf-8") as log:
        def emit(record: dict[str, Any]) -> None:
            line = json.dumps(_json_safe(record), sort_keys=True, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

        for step in range(1, steps + 1):
            scale = _learning_rate(step, base_lr=1.0, min_lr=floor, warmup_steps=args.warmup_steps,
                                   total_steps=steps)
            optimizer.param_groups[0]["lr"] = args.lr * scale
            optimizer.param_groups[1]["lr"] = args.library_lr * scale
            index = next(batches).to(device)
            batch = glyphs[index].float()
            warm = step <= args.presence_warmup
            mode = "all" if warm else "hard"
            output = model(batch, presence=mode)
            losses = part_library_loss(
                output, batch, codebook_weight=args.codebook_weight, commit_weight=args.commit_weight,
                presence_threshold=args.presence_threshold, presence_loss_weight=args.presence_loss_weight,
                proposal_weight=args.proposal_weight, overlap_weight=args.overlap_weight,
                pool_weight=args.pool_weight,
            )
            total = losses["total"]
            if not torch.isfinite(total):
                raise FloatingPointError("non-finite part-library loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            profiler.record(batch.shape[0])
            with torch.no_grad():
                hits = torch.zeros(model.library.num_prototypes, device=device)
                hits.index_add_(0, output.choice.reshape(-1), output.present.reshape(-1).float())
                last_used.masked_fill_(hits > 0, step)
            if step % args.restart_interval == 0:
                replaced = _restart_idle(model, optimizer, output, last_used, step, args.restart_idle)
                if replaced:
                    record = {"event": "restart", "step": step, "replaced": len(replaced), "rows": replaced}
                    restarts.append({"step": step, "replaced": len(replaced)})
                    emit(record)
            if step % args.log_every == 0 or step == steps:
                final = {
                    "step": step, "lr_encoder": args.lr * scale, "lr_library": args.library_lr * scale,
                    "presence_mode": mode, "presence_probability": float(output.presence.detach().mean()),
                    "present_mean": float(output.present.sum(dim=1).mean()),
                    "seconds": time.perf_counter() - started,
                    **{name: float(value.detach()) for name, value in losses.items()},
                }
                emit({"event": "train", **final})
            if quick_sdf is not None and not args.profile_steps and step % args.eval_every == 0:
                model.eval()
                quick = _quick_validation(model, quick_sdf, device, args.eval_batch_size)
                model.train()
                validations.append({"step": step, **quick})
                emit({"event": "validation", "step": step, "split": "val_in", "subset": quick["glyphs"],
                      "l1": quick["l1"], "ink_iou": quick["ink_iou"]})
    stage_profile = profiler.stop()
    return {
        "profile": stage_profile, "final_losses": final, "restarts": restarts, "validations": validations,
        "seconds": time.perf_counter() - started,
    }


def _usage_pass(model, glyphs: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    """Count hard selections by present slots over one pass of the training glyphs."""
    counts = torch.zeros(model.library.num_prototypes, device=device)
    model.eval()
    with torch.no_grad():
        for start in range(0, glyphs.shape[0], batch_size):
            batch = glyphs[start:start + batch_size].to(device).float()
            output = model(batch, presence="hard")
            counts.index_add_(0, output.choice.reshape(-1), output.present.reshape(-1).float())
    return counts.cpu().numpy().astype(np.int64)


def _method_means(records: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method in methods:
        aris = [r["scores"][method]["fg_ari"] for r in records if r["scores"][method]["fg_ari"] is not None]
        mbos = [r["scores"][method]["mbo"] for r in records if r["scores"][method]["mbo"] is not None]
        summary[method] = {"fg_ari": _mean(aris), "mbo": _mean(mbos),
                           "fg_ari_count": len(aris), "mbo_count": len(mbos)}
    return summary


def _part_discovery_summary(records: list[dict[str, Any]], status: dict[str, Any]) -> dict[str, Any]:
    if status["status"] != "measured":
        return {**status, "scored_glyphs": 0}
    by_operator = {}
    for group in OPERATOR_GROUPS:
        subset = [r for r in records if r["operator"] == group]
        by_operator[group] = {"glyphs": len(subset), "methods": _method_means(subset, METHODS)}
    uncovered = sum(r["uncovered"] for r in records)
    valid = sum(r["valid"] for r in records)
    return {
        **status, "scored_glyphs": len(records), "methods": _method_means(records, METHODS),
        "by_operator": by_operator,
        "uncovered_ink_fraction": uncovered / valid if valid else None,
    }


def _purity_summary(status: dict[str, Any], *, instances: tuple[list[int], list[str]], matched: int,
                    owning: int, recall: tuple[int, int], usage: dict[int, int], seed: int) -> dict[str, Any]:
    if status["status"] != "measured":
        return {**status, "instances": 0}
    prototypes, identities = instances
    matched_fraction = matched / owning if owning else None
    recall_matched, recall_total = recall
    return {
        **status,
        "matched_slots": matched,
        "owning_slots": owning,
        "matched_fraction": matched_fraction,
        "component_recall": {
            "matched": recall_matched, "total": recall_total,
            "value": recall_matched / recall_total if recall_total else None,
        },
        **purity_report(prototypes, identities, usage=usage, seed=seed),
    }


def _evaluate_split(model, split: str, data: dict[str, Any], *, args, device, ruler, ruler_status,
                    usage: dict[int, int], example_slots: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """Reconstruction, present parts, part discovery and purity for one validation split."""
    rows = data["rows"]
    sdf = data["sdf"]
    slots = args.num_slots
    l1s: list[float] = []
    ious: list[float] = []
    present_counts: list[int] = []
    records: list[dict[str, Any]] = []
    instance_prototypes: list[int] = []
    instance_identities: list[str] = []
    matched_slots = 0
    owning_slots = 0
    recall_matched = 0
    recall_total = 0
    for start, stop, batch, output in _forward_sdf(model, sdf, device, args.eval_batch_size):
        l1, iou = _glyph_scores(output.recon, batch)
        l1s.extend(float(v) for v in l1)
        ious.extend(float(v) for v in iou)
        present = output.present.cpu().numpy() > 0.5
        choice = output.choice.cpu().numpy()
        parts = output.parts.cpu().numpy()
        boxes = output.boxes.cpu().numpy()
        present_counts.extend(int(v) for v in present.sum(axis=1))
        assigned = parts.argmax(axis=1)
        for j in range(stop - start):
            position = start + j
            for k in range(slots):
                prototype = int(choice[j, k])
                bucket = example_slots.get(prototype)
                if present[j, k] and bucket is not None and len(bucket) < EXAMPLES_PER_PROTOTYPE:
                    bucket.append({"split": split, "position": position, "slot": k, "box": boxes[j, k].tolist()})
        if ruler is None:
            continue
        ink_batch = batch[:, 0].cpu().numpy() > 0
        for j in range(stop - start):
            row = rows[start + j]
            char = chr(row["codepoint"])
            if char not in ruler:
                continue
            dictionary_record, graphic_record = ruler[char]
            if top_level_children(dictionary_record) < 2:
                continue
            ink = ink_batch[j]
            labels, keys = component_label_map(dictionary_record, graphic_record, ink, return_keys=True)
            if labels is None:
                continue
            valid = labels > 0
            library_labels = np.where(ink, 1 + assigned[j], 0).astype(np.int64)
            predictions = {"library": library_labels}
            for kind in PARTITION_KINDS:
                predictions[kind] = fixed_partition_labels(kind, ink)
            scores = {
                method: {
                    "fg_ari": foreground_ari(pred, labels, valid),
                    "mbo": mean_best_overlap(pred, labels, valid, exclude_pred=(0,)),
                }
                for method, pred in predictions.items()
            }
            uncovered = int(((parts[j].max(axis=0) <= 0) & valid).sum())
            records.append({"operator": _operator_group(operator(dictionary_record)), "scores": scores,
                            "uncovered": uncovered, "valid": int(valid.sum())})
            tokens = top_level_child_tokens(dictionary_record)
            if tokens is None:
                continue
            masks = np.stack([(library_labels == k + 1) & ink & present[j, k] for k in range(slots)])
            owning_slots += owning_slot_count(masks)
            matches = match_slots(masks, labels)
            matched_slots += len(matches)
            found, total = component_counts(labels, [m["component"] for m in matches])
            recall_matched += found
            recall_total += total
            op = operator(dictionary_record) or ""
            for match in matches:
                key = keys[match["component"] - 1]
                if key >= len(tokens):
                    continue
                instance_prototypes.append(int(choice[j, match["slot"]]))
                instance_identities.append(component_identity(op, key, tokens[key]))
    active = np.asarray(present_counts, dtype=np.int64)
    histogram = np.bincount(active, minlength=slots + 1) if active.size else np.zeros(slots + 1, dtype=np.int64)
    paired = [(a, row["total_strokes"]) for a, row in zip(present_counts, rows) if row["total_strokes"] is not None]
    rho = None
    if len(paired) >= 2:
        rho = _finite(spearman_rho(np.array([a for a, _ in paired]), np.array([s for _, s in paired])))
    status = ruler_status
    return {
        "glyphs": len(rows),
        "reconstruction": {"l1": _mean(l1s), "ink_iou": _mean(ious)},
        "present_parts": {
            "mean": _mean(present_counts),
            "histogram": {str(k): int(v) for k, v in enumerate(histogram)},
            "stroke_count_spearman": {"rho": rho, "rows": len(paired)},
        },
        "part_discovery": _part_discovery_summary(records, status),
        "purity": _purity_summary(
            status, instances=(instance_prototypes, instance_identities), matched=matched_slots,
            owning=owning_slots, recall=(recall_matched, recall_total), usage=usage,
            seed=args.seed + 5000,
        ),
    }


def _gate_split(split_summary: dict[str, Any], *, status_measured: bool) -> dict[str, Any]:
    """Evaluate the four pre-registered criteria for one split; ``None`` means unmeasured."""
    iou = split_summary["reconstruction"]["ink_iou"]
    reconstruction = {"value": iou, "threshold": GATE_RECONSTRUCTION_IOU,
                      "passed": None if iou is None else bool(iou >= GATE_RECONSTRUCTION_IOU)}

    part = split_summary["part_discovery"]
    beats = None
    if part.get("status") == "measured" and part.get("methods"):
        library = part["methods"]["library"]
        fixed = [part["methods"][kind] for kind in PARTITION_KINDS]
        comparisons = {}
        for metric in ("fg_ari", "mbo"):
            best_fixed = max((m[metric] for m in fixed if m[metric] is not None), default=None)
            value = library[metric]
            comparisons[metric] = {
                "library": value, "best_fixed": best_fixed,
                "passed": None if value is None or best_fixed is None else bool(value > best_fixed),
            }
        passed = [c["passed"] for c in comparisons.values()]
        beats = {**comparisons, "passed": None if None in passed else all(passed)}
    else:
        beats = {"passed": None}

    purity = split_summary["purity"]
    if purity.get("status") == "measured":
        weighted = purity["weighted_majority_purity"]["purity"]
        nmi = purity["nmi"]
        shuffled = purity["nmi_shuffled"]["mean"]
        recall = purity["component_recall"]["value"]
        margin = None if nmi is None or shuffled is None else nmi - shuffled
        checks = {
            "purity": {"value": weighted, "threshold": GATE_PURITY,
                       "passed": None if weighted is None else bool(weighted >= GATE_PURITY)},
            "nmi_margin": {"value": margin, "threshold": GATE_NMI_MARGIN,
                           "passed": None if margin is None else bool(margin >= GATE_NMI_MARGIN)},
            "recall": {"value": recall, "threshold": GATE_RECALL,
                       "passed": None if recall is None else bool(recall >= GATE_RECALL)},
        }
        values = [c["passed"] for c in checks.values()]
        checks["passed"] = None if None in values else all(values)
        purity_gate: dict[str, Any] = checks
    else:
        purity_gate = {"passed": None}

    rho = split_summary["present_parts"]["stroke_count_spearman"]["rho"]
    stroke = {"value": rho, "threshold": GATE_STROKE_RHO,
              "passed": None if rho is None else bool(rho > GATE_STROKE_RHO)}
    outcomes = [reconstruction["passed"], beats["passed"], purity_gate["passed"], stroke["passed"]]
    return {
        "reconstruction_iou": reconstruction,
        "part_labels_beat_fixed_splits": beats,
        "purity_recall_nmi": purity_gate,
        "stroke_count_spearman": stroke,
        "passed": None if None in outcomes else all(outcomes),
        "measured": status_measured,
    }


def _gate(evaluation: dict[str, Any], ruler_status: dict[str, Any]) -> dict[str, Any]:
    per_split = {
        split: _gate_split(evaluation[split], status_measured=ruler_status["status"] == "measured")
        for split in VALIDATION_SPLITS
    }
    outcomes = [per_split[split]["passed"] for split in VALIDATION_SPLITS]
    return {"per_split": per_split, "passed": None if None in outcomes else all(outcomes),
            "criteria": ["reconstruction_iou", "part_labels_beat_fixed_splits", "purity_recall_nmi",
                         "stroke_count_spearman"]}


def _library_summary(usage: np.ndarray, *, glyphs: int, restarts: list[dict[str, Any]], prototypes: int) -> dict:
    total = int(usage.sum())
    perplexity = None
    if total > 0:
        probs = usage[usage > 0] / total
        perplexity = float(math.exp(-float((probs * np.log(probs)).sum())))
    return {
        "glyphs": glyphs, "prototypes": prototypes,
        "used": int((usage > 0).sum()), "used_at_least_10": int((usage >= USED_THRESHOLD).sum()),
        "perplexity": perplexity, "selections": total,
        "restart_events": len(restarts), "restarted_prototypes": int(sum(r["replaced"] for r in restarts)),
    }


def _render_panels(path: Path, panels: list[dict[str, Any]], titles: tuple[str, ...]) -> None:
    tile, pad, label_height = 128, 6, 12
    width = len(titles) * tile + (len(titles) + 1) * pad
    height = len(panels) * (label_height + tile + pad) + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for row, panel in enumerate(panels):
        top = pad + row * (label_height + tile + pad)
        for col, (title, pixels) in enumerate(zip(titles, panel["tiles"])):
            left = pad + col * (tile + pad)
            draw.text((left, top), f"U+{panel['codepoint']:04X} k={panel['active']} {title}",
                      fill=(0, 0, 0), font=font)
            canvas.paste(Image.fromarray(pixels), (left, top + label_height))
    canvas.save(path)


def _write_segmentation_figure(args, *, model, val_sets, ruler, device, out: Path) -> dict[str, Any]:
    """Glyph, reconstruction and part labels for a seeded selection of validation glyphs."""
    entries = []
    for split in VALIDATION_SPLITS:
        for position, row in enumerate(val_sets[split]["rows"]):
            char = chr(row["codepoint"])
            op = operator(ruler[char][0]) if ruler is not None and char in ruler else None
            entries.append({"split": split, "position": position, "codepoint": row["codepoint"],
                            "strokes": row["total_strokes"], "operator": op})
    if not entries:
        return {"path": None, "glyphs": 0}
    chosen = _choose_figure_glyphs(entries, seed=args.seed)
    panels = []
    selected = []
    for entry in chosen:
        sdf = val_sets[entry["split"]]["sdf"][entry["position"]][None]
        with torch.no_grad():
            output = model(sdf.to(device).float(), presence="hard")
        recon = output.recon[0, 0].cpu().numpy() > 0
        ink = sdf[0, 0].numpy() > 0
        assigned = output.parts[0].argmax(dim=0).cpu().numpy().astype(np.int64)
        glyph = np.full((128, 128, 3), 255, dtype=np.uint8)
        glyph[ink] = 0
        reconstruction = np.full((128, 128, 3), 255, dtype=np.uint8)
        reconstruction[recon] = 0
        active = int(output.present.sum().item())
        panels.append({"codepoint": entry["codepoint"], "active": active, "tiles": [
            glyph, reconstruction, _label_rgb(np.where(ink, 1 + assigned, 0), ink)]})
        selected.append({"codepoint": f"U+{entry['codepoint']:04X}", "split": entry["split"],
                         "present_parts": active, "total_strokes": entry["strokes"],
                         "operator": entry["operator"]})
    path = out / "segmentation_val.png"
    _render_panels(path, panels, ("glyph", "reconstruction", "parts"))
    return {"path": str(path), "glyphs": len(chosen), "selected": selected}


def _prototype_pixels(prototype: np.ndarray) -> np.ndarray:
    """Greyscale image with ink dark: ``255 * (1 - (P + 1) / 2)``."""
    return np.clip((1.0 - (prototype + 1.0) / 2.0) * 255.0, 0, 255).astype(np.uint8)


def _write_library_figure(model, order: list[int], out: Path) -> dict[str, Any]:
    """The most used prototypes, in a grid of ``FIGURE_CELLS`` columns."""
    prototypes = model.library.prototypes().detach().cpu().numpy()[:, 0]
    size = prototypes.shape[-1]
    chosen = order[:FIGURE_PROTOTYPES] or [0]
    pad, label = 2, 10
    columns = min(FIGURE_CELLS, len(chosen))
    rows = math.ceil(len(chosen) / columns)
    canvas = Image.new("RGB", (columns * (size + pad) + pad, rows * (size + pad + label) + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, prototype in enumerate(chosen):
        top = pad + (index // columns) * (size + pad + label)
        left = pad + (index % columns) * (size + pad)
        canvas.paste(Image.fromarray(_prototype_pixels(prototypes[prototype])).convert("RGB"), (left, top))
        draw.text((left, top + size), str(prototype), fill=(0, 0, 0), font=font)
    path = out / "library.png"
    canvas.save(path)
    return {"path": str(path), "prototypes": len(chosen)}


def _write_examples_figure(model, examples: list[tuple[int, list[dict[str, Any]]]], val_sets, device,
                           out: Path) -> dict:
    """Each row: a prototype, then validation glyphs where a slot used it, with its ink and box."""
    tile, pad, caption = EXAMPLE_TILE, 4, 12
    width = (1 + EXAMPLES_PER_PROTOTYPE) * (tile + pad) + pad
    height = max(1, len(examples)) * (tile + pad + caption) + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    prototypes = model.library.prototypes().detach().cpu()
    shown = 0
    for row, (prototype, entries) in enumerate(examples):
        top = pad + row * (tile + pad + caption)
        proto_image = F.interpolate(prototypes[prototype][None], size=tile, mode="bilinear", align_corners=False)
        canvas.paste(Image.fromarray(_prototype_pixels(proto_image[0, 0].numpy())).convert("RGB"), (pad, top))
        draw.text((pad, top + tile), f"prototype {prototype}", fill=(0, 0, 0), font=font)
        for col, entry in enumerate(entries[:EXAMPLES_PER_PROTOTYPE]):
            sdf = val_sets[entry["split"]]["sdf"][entry["position"]][None]
            with torch.no_grad():
                output = model(sdf.to(device).float(), presence="hard")
            base = np.full((tile, tile, 3), 255, dtype=np.uint8)
            ink = sdf[0, 0].numpy() > 0
            base[ink] = INK_GREY
            slot_ink = output.parts[0, entry["slot"]].cpu().numpy() > 0
            base[slot_ink] = SLOT_COLOUR
            left = pad + (col + 1) * (tile + pad)
            canvas.paste(Image.fromarray(base), (left, top))
            cx, cy, sx, sy = entry["box"]
            x0 = (cx - sx + 1.0) / 2.0 * tile
            x1 = (cx + sx + 1.0) / 2.0 * tile
            y0 = (cy - sy + 1.0) / 2.0 * tile
            y1 = (cy + sy + 1.0) / 2.0 * tile
            draw.rectangle([left + x0, top + y0, left + x1, top + y1], outline=SLOT_COLOUR, width=2)
            draw.text((left, top + tile), f"{entry['split']} {entry['position']}", fill=(0, 0, 0), font=font)
        shown += 1
    path = out / "library_examples.png"
    canvas.save(path)
    return {"path": str(path), "prototypes": shown}


def _write_figures(args, *, model, val_sets, ruler, device, out: Path, order: list[int],
                   example_slots: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    started = time.perf_counter()
    segmentation = _write_segmentation_figure(args, model=model, val_sets=val_sets, ruler=ruler, device=device,
                                              out=out)
    library = _write_library_figure(model, order, out)
    examples_rows = [(p, example_slots[p]) for p in order[:EXAMPLE_PROTOTYPES] if example_slots.get(p)]
    examples = _write_examples_figure(model, examples_rows, val_sets, device, out)
    return {"segmentation": segmentation, "library": library, "examples": examples,
            "seconds": time.perf_counter() - started}


def _save_checkpoint(args, *, model, out: Path, config: dict[str, Any], population_sha: str,
                     split_sha: str, steps: int) -> Path:
    path = out / "partlib.pt"
    torch.save({
        "model_state": _cpu_state(model), "config": config, "population_sha256": population_sha,
        "split_sha256": split_sha, "num_prototypes": args.num_prototypes, "prototype_size": args.prototype_size,
        "num_slots": args.num_slots, "steps": steps,
    }, path)
    return path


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
        raise ValueError("part-library training population is empty")
    if args.split_manifest is not None:
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        if manifest["split_sha256"] != dataset.split_sha256:
            raise ValueError("glyph table does not match the frozen split manifest")
    population = dataset.population
    population_sha = _digest(population)
    _write_json(out / "population.json", population)
    cache = dataset.cache
    train_rows = dataset._indices.numpy().astype(np.int64)
    steps = args.profile_steps or args.steps
    glyphs = torch.from_numpy(np.asarray(cache.array[train_rows], dtype=np.float16)).to(device)

    model = PartLibraryAutoencoder(
        args.num_prototypes, args.prototype_size, args.num_slots, seed=args.seed,
    ).to(device)
    model.initialise_library(glyphs, torch.Generator().manual_seed(args.seed + 2))
    parameter_counts = {"encoder": _count(model.encoder), "library": _count(model.library)}

    val_sets: dict[str, dict[str, Any]] = {}
    quick_sdf = None
    if not args.profile_steps:
        val_rows = _read_validation_rows(args.data_dir / "characters_v2.parquet", cache)
        for split in VALIDATION_SPLITS:
            rows = [row for row in val_rows if row["split"] == split]
            sdf = torch.from_numpy(_glyph_sdf(cache, [row["glyph_cache_idx"] for row in rows]))
            val_sets[split] = {"rows": rows, "sdf": sdf}
        val_in = val_sets["val_in"]["sdf"]
        subset = np.sort(np.random.default_rng(args.seed + 4000).choice(
            val_in.shape[0], size=min(VALIDATION_SUBSET, val_in.shape[0]), replace=False))
        quick_sdf = val_in[torch.as_tensor(subset, dtype=torch.long)] if val_in.shape[0] else None

    training = _train(args, model, glyphs, device, steps=steps, log_path=out / "log.jsonl", quick_sdf=quick_sdf)
    if args.profile_steps:
        stage_profile = training["profile"]
        profile = {
            **stage_profile,
            "glyphs_per_second": stage_profile["samples_per_second"],
            "peak_reserved_bytes": stage_profile["max_memory_reserved_bytes"],
            "steps": steps, "batch_size": args.batch_size, "device": str(device),
            "num_prototypes": args.num_prototypes, "num_slots": args.num_slots,
            "prototype_size": args.prototype_size, "population_size": len(train_rows),
            "parameter_counts": parameter_counts, "final_losses": training["final_losses"], "config": config,
        }
        _write_json(out / "profile.json", profile)
        return profile

    checkpoint = _save_checkpoint(args, model=model, out=out, config=config, population_sha=population_sha,
                                  split_sha=dataset.split_sha256, steps=steps)
    checkpoint_sha = _sha256_file(checkpoint)

    eval_started = time.perf_counter()
    model.eval()
    usage = _usage_pass(model, glyphs, device, args.eval_batch_size)
    order = [int(p) for p in np.argsort(-usage, kind="stable") if usage[p] > 0]
    usage_map = {int(p): int(usage[p]) for p in range(usage.shape[0])}
    example_slots: dict[int, list[dict[str, Any]]] = {p: [] for p in order[:EXAMPLE_PROTOTYPES]}
    characters = {chr(row["codepoint"]) for split in VALIDATION_SPLITS for row in val_sets[split]["rows"]}
    ruler, ruler_status = _load_ruler(args, characters)
    evaluation = {
        split: _evaluate_split(model, split, val_sets[split], args=args, device=device, ruler=ruler,
                               ruler_status=ruler_status, usage=usage_map, example_slots=example_slots)
        for split in VALIDATION_SPLITS
    }
    eval_seconds = time.perf_counter() - eval_started

    figure_started = time.perf_counter()
    figures = _write_figures(args, model=model, val_sets=val_sets, ruler=ruler, device=device, out=out,
                             order=order, example_slots=example_slots)
    figure_seconds = time.perf_counter() - figure_started

    summary = {
        "config": config,
        "population_size": len(dataset),
        "population_sha256": population_sha,
        "split_sha256": dataset.split_sha256,
        "validation_glyphs": {split: len(val_sets[split]["rows"]) for split in VALIDATION_SPLITS},
        "parameter_counts": parameter_counts,
        "timings_seconds": {"training": training["seconds"], "evaluation": eval_seconds,
                            "figures": figure_seconds},
        "throughput": training["profile"],
        "peak_reserved_bytes": max(_reserved_peak(device), training["profile"]["max_memory_reserved_bytes"]),
        "final_losses": training["final_losses"],
        "validation_during_training": training["validations"],
        "library": _library_summary(usage, glyphs=len(train_rows), restarts=training["restarts"],
                                    prototypes=args.num_prototypes),
        "evaluation": evaluation,
        "ruler": ruler_status,
        "gate": _gate(evaluation, ruler_status),
        "figures": figures,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha},
    }
    _write_json(out / "training_summary.json", summary)
    return {"output_dir": str(out), "partlib": str(checkpoint), "summary": str(out / "training_summary.json"),
            "global_step": steps}


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    print(json.dumps(_json_safe(run(args)), ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
