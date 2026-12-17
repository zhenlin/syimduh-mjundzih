"""Train the SDF rectified-flow model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
)


DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("v2", "v2_1", "v2_2"), default="v2")
    parser.add_argument("--mode", choices=("unconditional", "layout_refiner", "conditional"), default="unconditional")
    parser.add_argument("--script-mode", choices=("none", "condition", "filter-traditional"), default="none")
    parser.add_argument("--stroke-mode", choices=("none", "condition"), default="none")
    parser.add_argument("--unihan", type=Path, default=Path("data/unihan.p"))
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--steps", type=int, default=120_000, help="number of optimiser updates")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--lr-steps", type=int, default=None,
                        help="total steps for cosine decay (defaults to --steps)")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--ema-warmup", action="store_true",
                        help="use power-law EMA warmup min(0.9995, (1+t)/(10+t))")
    parser.add_argument("--t-late-frac", type=float, default=0.0,
                        help="fraction of timesteps drawn from Uniform(t_late_min, 1)")
    parser.add_argument("--t-late-min", type=float, default=0.75)
    parser.add_argument("--loss", choices=("mse", "boundary_weighted"), default="mse")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/flow"))
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=0, help="measure this many actual optimiser updates")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--sample-every", type=int, default=2_000, help="optimiser steps between previews; 0 disables")
    parser.add_argument("--save-every", type=int, default=2_000, help="checkpoint interval (maximum 2000)")
    parser.add_argument("--keep-every", type=int, default=0,
                        help="optional milestone checkpoint interval (e.g. 20000); 0 disables")
    return parser


def _config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "mode": args.mode, "pairs": str(args.pairs) if args.pairs else None,
        "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
        "loss": args.loss, "seed": args.seed, "grad_accum": args.grad_accum,
        "grad_checkpoint": args.grad_checkpoint, "compile": args.compile,
        "sample_every": args.sample_every, "save_every": args.save_every,
    }
    if args.arch != "v2":
        cfg["arch"] = args.arch
    if args.script_mode != "none":
        cfg["script_mode"] = args.script_mode
    if args.stroke_mode != "none":
        cfg["stroke_mode"] = args.stroke_mode
    if args.lr_schedule != "constant":
        cfg["lr_schedule"] = args.lr_schedule
        cfg["lr_steps"] = args.lr_steps or args.steps
        cfg["min_lr"] = args.min_lr
    if args.ema_warmup:
        cfg["ema_warmup"] = True
    if args.t_late_frac > 0.0:
        cfg["t_late_frac"] = args.t_late_frac
        cfg["t_late_min"] = args.t_late_min
    if args.keep_every > 0:
        cfg["keep_every"] = args.keep_every
    return cfg


def _validate_args(args: argparse.Namespace) -> None:
    if args.mode == "layout_refiner" and args.pairs is None:
        raise ValueError("--pairs is required when --mode layout_refiner")
    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("steps, batch size and gradient accumulation must be positive")
    if args.lr <= 0 or not math.isfinite(args.lr):
        raise ValueError("--lr must be finite and positive")
    if args.min_lr < 0 or args.min_lr > args.lr or not math.isfinite(args.min_lr):
        raise ValueError("--min-lr must be finite and in [0, --lr]")
    if args.lr_steps is not None and args.lr_steps < args.steps:
        raise ValueError("--lr-steps must be at least --steps")
    if not 0.0 <= args.t_late_frac <= 0.5:
        raise ValueError("--t-late-frac must be in [0.0, 0.5]")
    if not 0.5 <= args.t_late_min < 1.0:
        raise ValueError("--t-late-min must be in [0.5, 1.0)")
    if args.profile_steps < 0:
        raise ValueError("--profile-steps cannot be negative")
    if args.sample_every < 0:
        raise ValueError("--sample-every must be zero or positive")
    if args.keep_every < 0:
        raise ValueError("--keep-every must be zero or positive")
    if not 1 <= args.save_every <= 2_000:
        raise ValueError("--save-every must be in [1, 2000]")
    if args.profile_steps and args.resume:
        raise ValueError("profiling cannot be combined with --resume")


def _learning_rate(
    optimizer_step: int,
    *,
    base_lr: float,
    min_lr: float,
    schedule: str,
    total_steps: int,
    warmup_steps: int = 2_000,
) -> float:
    if optimizer_step <= warmup_steps:
        return base_lr * (optimizer_step / warmup_steps)
    if schedule == "constant" or total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (optimizer_step - warmup_steps) / (total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _sample_timesteps(
    batch_size: int,
    device: torch.device,
    *,
    late_frac: float = 0.0,
    late_min: float = 0.75,
) -> torch.Tensor:
    t = torch.randn((batch_size,), device=device).sigmoid()
    if late_frac > 0.0:
        t_late = late_min + (1.0 - late_min) * torch.rand((batch_size,), device=device)
        use_late = torch.rand((batch_size,), device=device) < late_frac
        t = torch.where(use_late, t_late, t)
    return t.clamp_(1e-5, 1.0 - 1e-5)


@torch.no_grad()
def _update_ema_warmup(ema: AveragedModel, model: torch.nn.Module, step: int, base_decay: float = 0.9995) -> None:
    if step <= 1 or int(ema.n_averaged.item()) == 0:
        ema.module.load_state_dict(model.state_dict())
        ema.n_averaged.fill_(1)
        return
    decay = min(base_decay, (1.0 + step) / (10.0 + step))
    for p_ema, p_online in zip(ema.module.parameters(), model.parameters(), strict=True):
        if p_ema.is_floating_point():
            p_ema.lerp_(p_online.detach(), 1.0 - decay)
        else:
            p_ema.copy_(p_online.detach())
    for b_ema, b_online in zip(ema.module.buffers(), model.buffers(), strict=True):
        b_ema.copy_(b_online.detach())
    ema.n_averaged.add_(1)


def _rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    mps = getattr(torch, "mps", None)
    if mps is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        state["mps"] = mps.get_rng_state()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    mps = getattr(torch, "mps", None)
    if (mps is not None and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available() and state.get("mps") is not None):
        mps.set_rng_state(state["mps"])


@lru_cache(maxsize=1)
def _permutation(size: int, seed: int, epoch: int) -> list[int]:
    # Isolated from model/noise RNG so checkpointing and previews cannot alter ordering.
    generator = random.Random((seed << 32) ^ epoch)
    indices = list(range(size))
    generator.shuffle(indices)
    return indices


def _next_indices(dataset_size: int, batch_size: int, seed: int, epoch: int, cursor: int) -> tuple[list[int], int, int]:
    """Return a full batch, crossing epoch boundaries when necessary."""
    chosen: list[int] = []
    while len(chosen) < batch_size:
        order = _permutation(dataset_size, seed, epoch)
        take = min(batch_size - len(chosen), dataset_size - cursor)
        chosen.extend(order[cursor:cursor + take])
        cursor += take
        if cursor == dataset_size:
            epoch += 1
            cursor = 0
    return chosen, epoch, cursor


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=resolve_amp_dtype(device),
                          enabled=device.type == "cuda")


def _checkpoint(*, model, ema, optimizer, dataset, args, global_step, sampler_epoch,
                sampler_cursor, loss_value) -> dict[str, Any]:
    return {
        "model_state": (ema.module if ema is not None else model).state_dict(),
        "online_model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "inventories": dataset.inventories,
        "heldout_syllables": dataset.heldout_syllables,
        "population": dataset.population,
        "split_sha256": dataset.split_sha256,
        "config": _config(args), "global_step": global_step,
        "sampler_epoch": sampler_epoch, "sampler_cursor": sampler_cursor,
        "rng_state": _rng_state(), "ema_decay": 0.9995,
        "last_loss": loss_value, "seed": args.seed,
        "examples_seen": global_step * args.batch_size * args.grad_accum,
    }


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_resume(state: dict[str, Any], args, dataset) -> None:
    required = {"model_state", "online_model_state", "optimizer_state", "config", "global_step",
                "sampler_epoch", "sampler_cursor", "rng_state", "population", "split_sha256"}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError("resume checkpoint is missing required flow training state")
    saved_config = state["config"]
    current_config = _config(args)
    mutable_resume_settings = {"steps", "sample_every", "save_every", "keep_every"}
    keys = set(saved_config.keys()) | set(current_config.keys())
    if any(saved_config.get(key) != current_config.get(key) for key in keys
           if key not in mutable_resume_settings):
        raise ValueError("resume checkpoint configuration does not match current arguments")
    if state["split_sha256"] != dataset.split_sha256:
        raise ValueError("resume checkpoint split hash does not match current data")
    if state["population"] != dataset.population:
        raise ValueError("resume checkpoint training population does not match current data")
    step = int(state["global_step"])
    epoch, cursor = int(state["sampler_epoch"]), int(state["sampler_cursor"])
    if not 0 <= step < args.steps or epoch < 0 or not 0 <= cursor < len(dataset):
        raise ValueError("resume checkpoint has invalid step or sampler position")


def _preview(model, dataset, args, device, global_step, out_dir):
    from sdmd.model.flow_sampler import sample_flow, save_samples

    count = min(args.batch_size, len(dataset), 8)
    # Preview randomness uses a private generator and cannot perturb the training RNG stream.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    noise_cpu = torch.randn((count, 1, 128, 128), generator=generator)
    noise_sha256 = hashlib.sha256(noise_cpu.numpy().tobytes()).hexdigest()
    noise = noise_cpu.to(device)
    indices = list(range(count))
    _, conditions = dataset.batch(indices, device)
    if args.script_mode == "condition":
        conditions = dict(conditions)
        conditions["script_tag"] = torch.zeros(count, dtype=torch.long, device=device)
    preview_strokes: tuple[int, ...] = ()
    if args.stroke_mode == "condition":
        preview_strokes = (6, 9, 11, 13, 15, 18, 21, 25)[:count]
        conditions = dict(conditions)
        conditions["stroke_bucket"] = torch.tensor(
            [strokes - 1 for strokes in preview_strokes], dtype=torch.long, device=device,
        )
    model_was_training = model.training
    model.eval()
    with torch.no_grad(), _autocast(device):
        sdfs = sample_flow(model, noise, conditions=conditions, steps=32, method="heun", cfg_scale=1.0)
    if model_was_training:
        model.train()
    preview_dir = out_dir / f"samples-{global_step:08d}"
    save_samples(sdfs.float(), preview_dir)
    metadata = {
        "seed": args.seed,
        "global_step": global_step,
        "steps": 32,
        "method": "heun",
        "cfg_scale": 1.0,
        "script": "traditional" if args.script_mode == "condition" else None,
        "noise_sha256": noise_sha256,
        "count": count,
    }
    if args.stroke_mode == "condition":
        metadata["strokes"] = list(preview_strokes)
    (preview_dir / "preview.json").write_text(
        json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    args.out_dir = default_output_dir(args.out_dir)

    from sdmd.flow_data import FlowDataset
    from sdmd.model.flow_unet import SDFRectifiedFlowUNet, flow_loss

    dataset_kwargs: dict[str, Any] = {
        "mode": args.mode, "pairs": args.pairs, "split_manifest": args.split_manifest,
    }
    if args.script_mode != "none":
        dataset_kwargs["script_mode"] = args.script_mode
        dataset_kwargs["unihan_path"] = args.unihan
    if args.stroke_mode != "none":
        dataset_kwargs["stroke_mode"] = args.stroke_mode
    dataset = FlowDataset(args.data_dir, args.sdf_cache, **dataset_kwargs)
    if len(dataset) < 1:
        raise ValueError("flow training dataset is empty")
    model_kwargs: dict[str, Any] = {
        "heldout_syllables": dataset.heldout_syllables,
        "grad_checkpoint": args.grad_checkpoint,
    }
    if args.arch != "v2" or args.script_mode == "condition" or args.stroke_mode == "condition":
        model_kwargs["arch"] = args.arch
        model_kwargs["mode"] = args.mode
        model_kwargs["use_script_condition"] = args.script_mode == "condition"
        model_kwargs["use_stroke_condition"] = args.stroke_mode == "condition"
    model = SDFRectifiedFlowUNet(dataset.inventories, **model_kwargs).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99),
                                  weight_decay=1e-2, fused=device.type == "cuda")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9995))
    forward_model = torch.compile(model) if args.compile else model
    global_step = sampler_epoch = sampler_cursor = 0
    examples_seen = 0
    last_loss = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        _validate_resume(state, args, dataset)
        model.load_state_dict(state["online_model_state"])
        ema.module.load_state_dict(state["model_state"])
        ema.n_averaged.fill_(int(state["global_step"]))
        optimizer.load_state_dict(state["optimizer_state"])
        global_step = int(state["global_step"])
        examples_seen = int(state.get("examples_seen", global_step * args.batch_size * args.grad_accum))
        sampler_epoch, sampler_cursor = int(state["sampler_epoch"]), int(state["sampler_cursor"])
        last_loss = state.get("last_loss")
        _restore_rng(state["rng_state"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total_updates = args.profile_steps or args.steps
    target_step = global_step + total_updates if args.profile_steps else args.steps
    starting_step = global_step
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    profiler = PeakMemoryProfiler(device).start()
    window_losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    lr_total_steps = args.lr_steps or args.steps
    while global_step < target_step:
        optimizer_step = global_step + 1
        lr = _learning_rate(
            optimizer_step,
            base_lr=args.lr,
            min_lr=args.min_lr,
            schedule=args.lr_schedule,
            total_steps=lr_total_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch_losses = []
        for _micro in range(args.grad_accum):
            indices, sampler_epoch, sampler_cursor = _next_indices(
                len(dataset), args.batch_size, args.seed, sampler_epoch, sampler_cursor)
            x1, conditions = dataset.batch(indices, device)
            if x1.dtype != torch.float32 or x1.ndim != 4 or x1.shape[1:] != (1, 128, 128):
                raise ValueError("FlowDataset.batch must return float32 SDFs shaped (B,1,128,128)")
            x0 = torch.randn_like(x1)
            # Logit-normal (plus optional late-t uniform mixture); clamped for finite endpoints.
            t = _sample_timesteps(
                len(x1), device, late_frac=args.t_late_frac, late_min=args.t_late_min,
            )
            t_view = t[:, None, None, None]
            xt = (1.0 - t_view) * x0 + t_view * x1
            target_velocity = x1 - x0
            with _autocast(device):
                prediction = forward_model(xt, t, **conditions)
                loss = flow_loss(prediction, target_velocity, x1, loss=args.loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite flow loss")
            (loss / args.grad_accum).backward()
            batch_losses.append(float(loss.detach()))
            profiler.record(len(x1))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if args.ema_warmup:
            _update_ema_warmup(ema, model, optimizer_step)
        else:
            ema.update_parameters(model)
        global_step += 1
        examples_seen += args.batch_size * args.grad_accum
        last_loss = sum(batch_losses) / len(batch_losses)
        window_losses.append(last_loss)

        if args.profile_steps and global_step == target_step:
            break
        need_save = not args.profile_steps and (global_step % args.save_every == 0 or global_step == target_step)
        need_keep = not args.profile_steps and args.keep_every > 0 and global_step % args.keep_every == 0
        if need_save or need_keep:
            payload = _checkpoint(model=model, ema=ema, optimizer=optimizer, dataset=dataset,
                                  args=args, global_step=global_step, sampler_epoch=sampler_epoch,
                                  sampler_cursor=sampler_cursor, loss_value=last_loss)
            if need_save:
                _save_checkpoint(args.out_dir / "latest.pt", payload)
            if need_keep:
                _save_checkpoint(args.out_dir / f"step_{global_step:08d}.pt", payload)
        if args.sample_every and global_step % args.sample_every == 0 and not args.profile_steps:
            _preview(ema.module, dataset, args, device, global_step, args.out_dir)
        if global_step % 100 == 0 or global_step == target_step:
            print(json.dumps({"step": global_step, "loss": last_loss, "lr": lr}, sort_keys=True), flush=True)

    profile = profiler.stop()
    result = {
        **profile, "mode": args.mode, "config": _config(args), "global_step": global_step,
        "mean_loss": sum(window_losses) / len(window_losses), "last_loss": last_loss,
        "device": str(device), "split_sha256": dataset.split_sha256,
        "profile_steps": args.profile_steps,
        "parameter_count": parameter_count, "population_size": len(dataset),
        "optimizer_updates": global_step - starting_step,
        "examples_processed": examples_seen - starting_step * args.batch_size * args.grad_accum,
        "examples_seen": examples_seen,
        "gpu_hours": profile["elapsed_seconds"] / 3600 if device.type == "cuda" else 0.0,
    }
    if args.profile_steps:
        (args.out_dir / "profile.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    (args.out_dir / "population.json").write_text(
        json.dumps(dataset.population, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "training_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"global_step": global_step, "latest": str(args.out_dir / "latest.pt"),
            "summary": str(args.out_dir / "training_summary.json")}


def main() -> None:
    args = _parser().parse_args()
    print(json.dumps(run(args), sort_keys=True))


if __name__ == "__main__":
    main()
