"""Train a pooled or spatial phonology reader on the frozen character splits."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from sdmd.eval.reader_protocol import evaluate_reader_batches, validate_reader_data
from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_device,
    seed_everything,
)


DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pooled", "slot"), default="slot")
    parser.add_argument("--languages", nargs="+", choices=("mandarin", "cantonese", "middle_chinese"), default=["mandarin"])
    parser.add_argument("--supervision", choices=("reading-only", "structured"), default="reading-only")
    parser.add_argument("--reading-loss", choices=("set", "membership", "hierarchical", "primary-set"), default="set")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="exponential weight averaging after optimiser steps for validation and inference (0 disables)")
    parser.add_argument("--max-temperature", type=float, default=50.0,
                        help="upper bound on the learned cosine logit scale (at least 10)")
    parser.add_argument("--post-pool-mlp", action="store_true",
                        help="project pooled features through LayerNorm, Linear, GELU and 20%% dropout")
    parser.add_argument(
        "--mandarin-embedding", choices=("learned", "compact"), default="learned",
        help="use learned Mandarin vectors (default) or fixed 32-dimensional phonological vectors",
    )
    parser.add_argument("--no-localisation", action="store_true")
    parser.add_argument(
        "--experimental-structured", action="store_true",
        help="allow the disabled structured reader; see specification §4.2",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/reader"))
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--component-scale-px", type=float, nargs="+", default=0.0,
        help=(
            "optional maximum centre offset in pixels: one value applies equally to both axes, "
            "or give X Y separately; applied with 50%% probability independently per axis; "
            "each value must be in [0, 16] for 128px glyphs; zero keeps the baseline"
        ),
    )
    parser.add_argument(
        "--glyph-squeeze", action="store_true",
        help=(
            "training augmentation with 25%% probability: retain 60–90%% of glyph width, "
            "use fixed anchors x=116 (80%% probability) or x=12 (20%% probability) on a 128px canvas, "
            "and keep height fixed; "
            "independent of component-scale warping"
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    return parser


def _uses_localisation(args):
    return args.model == "slot" and args.supervision == "structured" and not args.no_localisation


def _component_scale(args):
    value = getattr(args, "component_scale_px", 0.0)
    if isinstance(value, list):
        if len(value) == 1:
            value = value[0]
        elif len(value) == 2:
            value = tuple(value)
    from sdmd.data_v2 import normalise_component_scale

    return normalise_component_scale(value)


def _config(args):
    config = {
        "model": args.model, "languages": tuple(args.languages), "seed": args.seed,
        "supervision": args.supervision, "reading_loss": args.reading_loss,
        "mandarin_embedding": getattr(args, "mandarin_embedding", "learned"),
        "localisation": _uses_localisation(args),
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "grad_accum": args.grad_accum,
        "grad_checkpoint": args.grad_checkpoint, "compile": args.compile,
        "component_scale_px": _component_scale(args),
        "glyph_squeeze": getattr(args, "glyph_squeeze", False),
        "ema_decay": getattr(args, "ema_decay", 0.0),
        "max_temperature": getattr(args, "max_temperature", 50.0),
        "post_pool_mlp": getattr(args, "post_pool_mlp", False),
    }
    if args.reading_loss == "hierarchical":
        from sdmd.model.phonology_head import HIERARCHICAL_WEIGHTS

        config["hierarchical_weights"] = dict(HIERARCHICAL_WEIGHTS)
    return config


def _iterator(args, split: str, device: torch.device):
    from sdmd.data_v2 import GlyphBatchIterator

    return GlyphBatchIterator(
        data_dir=args.data_dir,
        sdf_cache=args.sdf_cache,
        split=split,
        languages=tuple(args.languages),
        batch_size=args.batch_size,
        device=str(device),
        seed=args.seed,
        supervision=args.supervision,
        localisation=_uses_localisation(args),
        augment=(split == "train"),
        component_scale_px=_component_scale(args) if split == "train" else 0.0,
        glyph_squeeze=getattr(args, "glyph_squeeze", False) if split == "train" else False,
    )


def _validate_resume_config(args, saved_config: dict) -> None:
    legacy_defaults = {"component_scale_px": 0.0, "glyph_squeeze": False, "mandarin_embedding": "learned",
                       "ema_decay": 0.0, "max_temperature": 50.0, "post_pool_mlp": False}
    for key, current in _config(args).items():
        # Older checkpoints imply the original augmentation and learned embedding.
        expected = saved_config.get(key, legacy_defaults.get(key))
        if key == "component_scale_px":
            from sdmd.data_v2 import normalise_component_scale

            expected = normalise_component_scale(expected)
        if expected != current:
            raise ValueError(f"resume checkpoint {key} does not match current run")


def _model(args, inventories, num_semantics: int) -> torch.nn.Module:
    post_pool = getattr(args, "post_pool_mlp", False)
    cap = getattr(args, "max_temperature", 50.0)
    if not math.isfinite(cap) or cap < 10:
        raise ValueError("max_temperature must be finite and at least 10")
    if post_pool and args.model != "pooled":
        raise ValueError("--post-pool-mlp requires --model pooled")
    if args.model == "pooled":
        from sdmd.model.pooled_reader import PooledPhonologyReader

        model = PooledPhonologyReader(
            inventories, num_semantics=num_semantics, supervision=args.supervision,
            mandarin_embedding=getattr(args, "mandarin_embedding", "learned"),
            post_pool_mlp=post_pool,
        )
    else:
        from sdmd.model.reader import SpatialPhonologyReader

        model = SpatialPhonologyReader(
            inventories, num_semantics=num_semantics, supervision=args.supervision,
            mandarin_embedding=getattr(args, "mandarin_embedding", "learned"),
        )
    for head in model.heads.values():
        head.max_temperature = cap
    model.backbone.grad_checkpoint = getattr(args, "grad_checkpoint", False)
    exemplar = getattr(args, "exemplar", None)
    if exemplar is not None:
        if not isinstance(exemplar, dict):
            raise ValueError("exemplar configuration must be a mapping")
        if "num_clusters" not in exemplar:
            raise ValueError("exemplar configuration must specify num_clusters")
        variety = exemplar.get("variety", "mandarin")
        if variety not in inventories:
            raise ValueError(f"exemplar variety {variety!r} is missing from inventories")
        from sdmd.model.exemplar_reader import ExemplarAugmentedReader

        model = ExemplarAugmentedReader(
            model,
            num_clusters=int(exemplar["num_clusters"]),
            num_syllables=len(inventories[variety].syllables),
            variety=variety,
        )
    return model


def _optimiser(model: torch.nn.Module, lr: float, weight_decay: float, device: torch.device):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("membership_bias") or name.endswith("log_temperature") or parameter.ndim < 2:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    kwargs = {"lr": lr, "betas": (0.9, 0.99), "fused": device.type == "cuda"}
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        **kwargs,
    )


def _autocast(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)


def _loss(model, batch, args):
    from sdmd.model.reader import reader_loss

    sdf = batch.sdf.to(memory_format=torch.channels_last)
    output = model(sdf)
    loss_items = reader_loss(
        model, output, batch, reading_loss=args.reading_loss,
        localisation=_uses_localisation(args),
    )
    return output, loss_items


def _evaluate(model, iterator, inventories, languages, epoch: int, *, structured: bool) -> dict[str, Any]:
    metrics, _ = evaluate_reader_batches(
        model, iterator, inventories, languages, epoch=epoch, structured=structured,
    )
    return metrics


def _checkpoint(model, optimizer, *, args, iterator, epoch, batch_index, global_step, best_score, metrics,
                ema: AveragedModel | None = None):
    from sdmd.model.reader import loss_weights

    inventories = {
        name: {
            "syllables": spec.syllables,
            "feature_names": spec.feature_names,
            "feature_cardinalities": spec.feature_cardinalities,
            "feature_table": spec.feature_table.cpu(),
        }
        for name, spec in iterator.inventories.items()
    }
    return {
        # Every inference consumer loads model_state. The optimiser must resume
        # with the live parameters that produced its moments.
        "model_state": (ema.module if ema is not None else model).state_dict(),
        **({"online_model_state": model.state_dict()} if ema is not None else {}),
        "optimizer_state": optimizer.state_dict(),
        "config": _config(args),
        "inventories": inventories,
        "split_sha256": iterator.split_sha256,
        "seed": args.seed,
        "epoch": epoch, "batch_index": batch_index, "global_step": global_step,
        "best_val_in": best_score, "validation_metrics": metrics,
        "loss_weights": loss_weights(model, localisation=_uses_localisation(args)),
        "semantic_vocab": iterator.semantic_vocab,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def run(args) -> dict[str, Any]:
    decay = getattr(args, "ema_decay", 0.0)
    if not 0.0 <= decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1)")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.profile_steps < 0:
        raise ValueError("epochs, batch size and gradient accumulation must be positive; profile steps cannot be negative")
    if len(set(args.languages)) != len(args.languages):
        raise ValueError("languages must be unique")
    if "mandarin" in args.languages:
        score_language, score_metric = "mandarin", "primary_top5"
    elif len(args.languages) == 1:
        # Neither Cantonese nor Middle Chinese has a designated primary.
        # This local diagnostic checkpoint is ineligible for G1 selection.
        score_language, score_metric = args.languages[0], "any_attested_top5"
        if args.reading_loss in {"hierarchical", "primary-set"}:
            raise ValueError("this loss requires Mandarin supervision")
    else:
        raise ValueError("multi-variety checkpoint selection requires Mandarin")
    if args.supervision == "reading-only" and args.no_localisation:
        raise ValueError("--no-localisation is only meaningful with structured supervision")
    if args.supervision == "structured" and not getattr(args, "experimental_structured", False):
        raise ValueError(
            "structured supervision is disabled: its Make Me a Hanzi role targets are drawn from "
            "a Kaiti typeface and do not match the Source Han Sans glyphs (specification §4.2); "
            "pass --experimental-structured to run it anyway"
        )
    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    args.out_dir = default_output_dir(args.out_dir)
    train_iter = _iterator(args, "train", device)
    if len(train_iter) < 1:
        raise ValueError("training split produced no batches")
    if args.split_manifest:
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        expected = manifest.get("split_sha256", manifest.get("split_table_sha256"))
        if not isinstance(expected, str) or train_iter.split_sha256 != expected:
            raise ValueError("iterator split SHA-256 does not match --split-manifest")
    inventories = train_iter.inventories
    model = _model(args, inventories, train_iter.num_semantics).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = _optimiser(model, args.learning_rate, args.weight_decay, device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay)) if decay else None
    forward_model = torch.compile(model) if args.compile else model
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or not {"model_state", "optimizer_state", "config", "epoch", "batch_index", "global_step"} <= set(state):
            raise ValueError("resume checkpoint is missing required reader training state")
        if state.get("split_sha256") != train_iter.split_sha256:
            raise ValueError("resume checkpoint split hash does not match current data")
        validate_reader_data(state, train_iter)
        _validate_resume_config(args, state.get("config", {}))
        if state.get("seed") != args.seed:
            raise ValueError("resume checkpoint seed does not match its configuration")
        start_epoch = int(state["epoch"])
        resume_batch = int(state["batch_index"])
        global_step = int(state["global_step"])
        if start_epoch < 0 or start_epoch > args.epochs or not 0 <= resume_batch <= len(train_iter) or global_step < 0:
            raise ValueError("resume checkpoint has invalid epoch, batch or optimiser step")
        if ema is not None:
            if "online_model_state" not in state:
                raise ValueError("EMA resume requires online_model_state")
            ema.module.load_state_dict(state["model_state"])
            ema.n_averaged.fill_(global_step)
            model.load_state_dict(state["online_model_state"])
        else:
            model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        rng_state = state.get("rng_state", {})
        if rng_state:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        best_score = float(state["best_val_in"])
    else:
        start_epoch = resume_batch = global_step = 0
        best_score = -math.inf

    if args.profile_steps:
        model.train()
        profiler = PeakMemoryProfiler(device).start()
        measured = []
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(islice(train_iter.batches(epoch=0), args.profile_steps)):
            with _autocast(device):
                _, losses = _loss(forward_model, batch, args)
                loss = losses["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite reader loss during profiling")
            window = min(args.grad_accum, args.profile_steps - (step // args.grad_accum) * args.grad_accum)
            (loss / window).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == args.profile_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                optimizer.zero_grad(set_to_none=True)
            measured.append(float(loss.detach()))
            profiler.record(batch.sdf.shape[0])
        if len(measured) < args.profile_steps:
            raise ValueError(f"profile requested {args.profile_steps} steps but iterator supplied {len(measured)}")
        summary = {
            **profiler.stop(), "profile_steps": len(measured), "config": _config(args),
            "mean_loss": sum(measured) / len(measured), "device": str(device),
            "split_sha256": train_iter.split_sha256, "selection_changed": False,
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "profile.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    validation = {split: _iterator(args, split, device) for split in ("val_in", "val_ood")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best_val_in.pt"
    if args.resume and math.isfinite(best_score):
        # A remote resume has a fresh output directory. Preserve the previous
        # best even if no subsequent epoch beats it.
        previous = args.resume.with_name("best_val_in.pt")
        if previous.resolve() != best_path.resolve() and previous.is_file():
            shutil.copyfile(previous, best_path)
    training_history = []
    profiler = PeakMemoryProfiler(device).start()
    steps_per_epoch = len(train_iter)
    optimizer_steps_per_epoch = math.ceil(steps_per_epoch / args.grad_accum)
    total_steps = max(1, args.epochs * optimizer_steps_per_epoch)
    warmup_steps = max(1, 2 * optimizer_steps_per_epoch)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_iter.batches(epoch=epoch)):
            if epoch == start_epoch and batch_index < resume_batch:
                continue
            if global_step < warmup_steps:
                lr_scale = (global_step + 1) / warmup_steps
            else:
                progress = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = 1e-5 + (args.learning_rate - 1e-5) * lr_scale
            for group in optimizer.param_groups:
                group["lr"] = lr
            with _autocast(device):
                _, losses = _loss(forward_model, batch, args)
                if not torch.isfinite(losses["total"]):
                    raise FloatingPointError("non-finite reader loss")
                remaining = steps_per_epoch - batch_index
                window_size = min(args.grad_accum, remaining + (batch_index % args.grad_accum))
                scaled_loss = losses["total"] / window_size
            scaled_loss.backward()
            profiler.record(len(batch.sdf))
            step_boundary = (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == steps_per_epoch
            if step_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if global_step and global_step % 2000 == 0 and step_boundary:
                payload = _checkpoint(model, optimizer, args=args, iterator=train_iter, epoch=epoch,
                                      batch_index=batch_index + 1, global_step=global_step,
                                      best_score=best_score, metrics={}, ema=ema)
                torch.save(payload, latest_path)
        resume_batch = 0
        val_metrics = {
            split: _evaluate(
                ema.module if ema is not None else model, iterator, inventories, args.languages, epoch=epoch,
                structured=args.supervision == "structured",
            )
            for split, iterator in validation.items()
        }
        score = val_metrics["val_in"][score_language].get(score_metric)
        score = float(score) if score is not None else -math.inf
        payload = _checkpoint(model, optimizer, args=args, iterator=train_iter, epoch=epoch + 1,
                              batch_index=0, global_step=global_step, best_score=max(best_score, score),
                              metrics=val_metrics, ema=ema)
        torch.save(payload, latest_path)
        if score > best_score:
            best_score = score
            payload["best_val_in"] = best_score
            torch.save(payload, args.out_dir / "best_val_in.pt")
        epoch_result = {"epoch": epoch + 1, "global_step": global_step,
                        f"val_in_{score_metric}": score if math.isfinite(score) else None,
                        f"val_ood_{score_metric}": val_metrics["val_ood"][score_language].get(score_metric)}
        training_history.append(epoch_result)
        print(json.dumps(epoch_result, sort_keys=True), flush=True)
    profile = profiler.stop()
    summary = {**profile, "config": _config(args),
               "gpu_hours": profile["elapsed_seconds"] / 3600 if device.type == "cuda" else 0,
               "split_sha256": train_iter.split_sha256, "epochs": training_history,
               "score_language": score_language, "score_metric": score_metric,
               f"best_val_in_{score_metric}": best_score if math.isfinite(best_score) else None,
               "global_step": global_step, "device": str(device)}
    (args.out_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"best_val_in": summary[f"best_val_in_{score_metric}"], "global_step": global_step,
            "latest": str(latest_path), "best": str(best_path) if best_path.exists() else None,
            "summary": str(args.out_dir / "training_summary.json")}


def main() -> None:
    args = _parser().parse_args()
    result = run(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
