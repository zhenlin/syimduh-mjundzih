"""Sample, refine, invert or morph glyphs with a trained flow checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from sdmd.flow_data import load_glyphs, load_layouts, sha256_file
from sdmd.glyph.metrics import mask_metrics
from sdmd.model.device import configure_cuda_fast_paths, default_output_dir, resolve_device, seed_everything
from sdmd.model.flow_sampler import invert_flow, sample_flow, save_samples, slerp
from sdmd.model.flow_unet import SDFRectifiedFlowUNet
from sdmd.phonology.inventory import mandarin_feature_indices
from sdmd.phonology.script import SCRIPT_NAME_TO_ID
from sdmd.phonology.strokes import MAX_STROKE_COUNT, parse_stroke_spec


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--method", choices=("euler", "heun"), default="heun")
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--unconditional", action="store_true")
    modes.add_argument("--refine", type=Path, metavar="PAIRS", help="refine layouts from an NPZ pairs file")
    modes.add_argument("--invert-check", nargs="?", type=int, const=64, metavar="N",
                       help="run the inversion check (64 held-out examples by default)")
    modes.add_argument("--morph", nargs=2, metavar=("A", "B"), help="morph between two characters")
    modes.add_argument("--morph-seeds", nargs=2, type=int, metavar=("SEED_A", "SEED_B"),
                       help="morph between two seeded Gaussian latents")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--pinyin", help="feature-only Mandarin query, e.g. duang1")
    parser.add_argument("--radical", type=int, help="Kangxi radical number (1 to 214)")
    parser.add_argument("--script", choices=("auto", "traditional", "simplified", "none"), default="auto",
                        help="script condition for checkpoints trained with --script-mode condition")
    parser.add_argument("--strokes", default="auto",
                        help="stroke budget: auto, empirical, none, N, LO:HI, or uniform:LO:HI")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    return parser


def _codepoint(value: str) -> int:
    text = value.strip()
    if text.upper().startswith("U+"):
        return int(text[2:], 16)
    if text.lower().startswith("0x"):
        return int(text, 16)
    if len(text) == 1:
        return ord(text)
    try:
        return int(text, 16)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a character or U+XXXX codepoint: {value!r}") from exc


def _resolve_script(args, checkpoint: dict) -> str | None:
    has_script = checkpoint["config"].get("script_mode", "none") == "condition"
    if not has_script:
        if args.script in {"traditional", "simplified"}:
            raise ValueError("--script traditional/simplified requires a checkpoint trained with --script-mode condition")
        return None
    return "traditional" if args.script == "auto" else args.script


def _conditions(args, checkpoint: dict, batch: int, device: torch.device) -> dict[str, torch.Tensor]:
    conditions: dict[str, torch.Tensor] = {}
    if args.pinyin:
        features = mandarin_feature_indices(checkpoint["inventories"]["mandarin"], args.pinyin)
        conditions["mandarin_features"] = torch.tensor(features, dtype=torch.long, device=device).expand(batch, -1)
    if args.radical is not None:
        if not 1 <= args.radical <= 214:
            raise ValueError("Kangxi radical number must be in [1, 214]")
        conditions["radical_idx"] = torch.full((batch,), args.radical - 1, dtype=torch.long, device=device)
    script = _resolve_script(args, checkpoint)
    if script is not None and script != "none":
        conditions["script_tag"] = torch.full((batch,), SCRIPT_NAME_TO_ID[script], dtype=torch.long, device=device)
    return conditions


def _stroke_histogram(args, checkpoint: dict) -> list[int]:
    """Return labelled population counts for the requested script."""
    population = checkpoint.get("population", {})
    all_hist = population.get("stroke_histogram_all")
    traditional_hist = population.get("stroke_histogram_traditional")
    if not isinstance(all_hist, list) or len(all_hist) != MAX_STROKE_COUNT + 1:
        raise ValueError("stroke-conditioned checkpoint is missing its 33-bin stroke histogram")
    if not isinstance(traditional_hist, list) or len(traditional_hist) != MAX_STROKE_COUNT:
        raise ValueError("stroke-conditioned checkpoint is missing its 32-bin Traditional histogram")

    script = _resolve_script(args, checkpoint)
    if script == "none":
        histogram = all_hist[:MAX_STROKE_COUNT]
    elif script == "simplified":
        histogram = [all_hist[i] - traditional_hist[i] for i in range(MAX_STROKE_COUNT)]
        if any(value < 0 for value in histogram):
            raise ValueError("Traditional stroke histogram exceeds the all-script histogram")
    else:
        # Traditional checkpoints use the matching script stratum. With no
        # script conditioning, the saved Traditional histogram is the fallback.
        histogram = traditional_hist

    return histogram


def _stroke_targets(
    args, checkpoint: dict, count: int,
) -> tuple[dict[str, Any] | None, torch.Tensor | None, list[int | None] | None]:
    """Resolve stroke specs and draw a budget vector independently of latent noise."""
    stroke_enabled = checkpoint["config"].get("stroke_mode", "none") == "condition"
    parsed = parse_stroke_spec(args.strokes)
    if not stroke_enabled:
        if parsed["mode"] not in {"auto", "none"}:
            raise ValueError("--strokes requires a checkpoint trained with --stroke-mode condition")
        return None, None, None
    resolved = {"mode": "empirical"} if parsed["mode"] == "auto" else parsed
    if resolved["mode"] == "none":
        return resolved, None, [None] * count

    if resolved["mode"] == "exact":
        target = resolved["count"]
        return resolved, torch.full((count,), target - 1, dtype=torch.long), [target] * count

    start = resolved.get("lo", 1) - 1
    stop = resolved.get("hi", MAX_STROKE_COUNT)
    if resolved["mode"] == "uniform":
        weights = torch.ones(stop - start, dtype=torch.float64)
    else:
        weights = torch.tensor(_stroke_histogram(args, checkpoint)[start:stop], dtype=torch.float64)
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(f"stroke selection {resolved!r} has no empirical mass in this stratum")
    rng = torch.Generator(device="cpu").manual_seed((args.seed ^ 0x5354524B) & 0xFFFFFFFF)
    buckets = start + torch.multinomial(weights, count, replacement=True, generator=rng)
    return resolved, buckets, (buckets + 1).tolist()


def _load_glyphs(args, checkpoint, codepoints=None):
    population = checkpoint["population"]
    return load_glyphs(
        args.data_dir, args.sdf_cache, split_sha256=checkpoint["split_sha256"],
        codepoints=codepoints, exclude=population["codepoints"] if codepoints is None else (),
        count=args.invert_check or 64, seed=args.seed, files_sha256=population["files_sha256"],
    )


def _run_inversion_check(model, args, checkpoint, device) -> dict[str, Any]:
    ids, originals = _load_glyphs(args, checkpoint)
    reconstructed_batches = []
    errors, ious, enclosed_changes = [], [], []
    for start in range(0, len(ids), args.batch_size):
        original_batch = originals[start:start + args.batch_size].to(device=device, dtype=torch.float32)
        latent = invert_flow(model, original_batch, steps=args.steps, method=args.method)
        generated_batch = sample_flow(model, latent, steps=args.steps, method=args.method)
        reconstructed_batches.append(generated_batch.cpu())
        for original, generated in zip(originals[start:start + args.batch_size, 0],
                                       reconstructed_batches[-1][:, 0], strict=True):
            a, b = original.numpy(), generated.numpy()
            errors.append(float(((a - b) ** 2).mean()))
            ma, mb = a > 0, b > 0
            union = int((ma | mb).sum())
            ious.append(float((ma & mb).sum() / union) if union else 1.0)
            enclosed_changes.append(mask_metrics(ma).enclosed_spaces_4 != mask_metrics(mb).enclosed_spaces_4)
    reconstructed = torch.cat(reconstructed_batches, dim=0)
    save_samples(reconstructed, args.out_dir / "inversion_reconstructions")
    return {"n": len(ids), "codepoints": ids, "sdf_mse_mean": sum(errors) / len(ids),
            "mask_iou_mean": sum(ious) / len(ids),
            "enclosed_space_mismatches": sum(enclosed_changes),
            "enclosed_space_mismatch_rate": sum(enclosed_changes) / len(ids)}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.batch_size < 1 or args.count < 1 or args.frames < 2:
        raise SystemExit("batch-size/count must be positive and frames must be at least 2")
    if args.invert_check is not None and args.invert_check < 1:
        raise ValueError("--invert-check needs a positive sample size")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    configure_cuda_fast_paths(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mode = checkpoint["config"]["mode"]
    if (args.morph or args.morph_seeds or args.invert_check is not None) and args.strokes not in {"auto", "none"}:
        raise ValueError("explicit --strokes budgets are not supported for morph or inversion")
    if args.pinyin or args.radical is not None:
        if mode != "conditional":
            raise ValueError("conditional options require a conditional checkpoint")
        if (args.morph or args.morph_seeds or args.refine is not None or args.unconditional
                or args.invert_check is not None):
            raise ValueError("pinyin and radical conditions are for conditional sampling only")
    if args.refine is not None and mode != "layout_refiner":
        raise ValueError("--refine requires a layout_refiner checkpoint")

    arch = checkpoint["config"].get("arch", "v2")
    use_script = checkpoint["config"].get("script_mode", "none") == "condition"
    use_stroke = checkpoint["config"].get("stroke_mode", "none") == "condition"
    model = SDFRectifiedFlowUNet(
        checkpoint["inventories"],
        heldout_syllables=checkpoint["heldout_syllables"],
        arch=arch,
        mode=mode,
        use_script_condition=use_script,
        use_stroke_condition=use_stroke,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    args.out_dir = default_output_dir(args.out_dir or Path("outputs/flow-samples"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    resolved_script = _resolve_script(args, checkpoint)
    result = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "split_sha256": checkpoint["split_sha256"], "global_step": checkpoint["global_step"],
        "arch": arch, "training_mode": mode, "script": resolved_script,
        "seed": args.seed, "batch_size": args.batch_size,
        "steps": args.steps, "method": args.method, "cfg_scale": args.cfg_scale,
        "mode": "unconditional",
    }

    if args.invert_check is not None:
        result["mode"] = "invert_check"
        result["query"] = {"n": args.invert_check}
        result["inversion"] = _run_inversion_check(model, args, checkpoint, device)
    elif args.morph or args.morph_seeds:
        result["mode"] = "morph"
        if args.morph_seeds:
            endpoints = []
            for endpoint_seed in args.morph_seeds:
                generator = torch.Generator().manual_seed(endpoint_seed)
                endpoints.append(torch.randn((1, 1, 128, 128), generator=generator).to(device))
            latents = endpoints
            result["endpoint_seeds"] = list(args.morph_seeds)
        else:
            cps = [_codepoint(v) for v in args.morph]
            ids, glyphs = _load_glyphs(args, checkpoint, cps)
            latents = invert_flow(model, glyphs.to(device), steps=args.steps, method=args.method).chunk(2)
            result["provenance_ids"] = ids
            result["morph_note"] = "Check inversion for this checkpoint and solver before interpreting the frames."
        frames = []
        for frame, amount in enumerate(torch.linspace(0, 1, args.frames).tolist()):
            latent = slerp(latents[0], latents[1], amount)
            sdf = sample_flow(model, latent, steps=args.steps, method=args.method)
            frame_dir = args.out_dir / "morph_frames" / f"frame_{frame:03d}"
            save_samples(sdf, frame_dir)
            frames.append({"frame": frame, "amount": amount, "svg": str((frame_dir / "sample_0000.svg").relative_to(args.out_dir))})
        result["frames"] = frames
    else:
        layouts = None
        count = args.count
        if args.refine is not None:
            ids, layouts = load_layouts(args.refine, checkpoint["split_sha256"])
            count = len(ids)
            result.update(mode="refine", provenance_ids=ids, pairs_sha256=sha256_file(args.refine))
        elif args.pinyin or args.radical is not None:
            result.update(mode="conditional", query={"pinyin": args.pinyin, "radical": args.radical})

        stroke_spec, stroke_buckets, target_strokes = _stroke_targets(args, checkpoint, count)
        conditions = _conditions(args, checkpoint, min(args.batch_size, count), device)
        generator = torch.Generator().manual_seed(args.seed)
        noise_digest = hashlib.sha256()
        draws = []
        for start in range(0, count, args.batch_size):
            n = min(args.batch_size, count - start)
            noise_cpu = torch.randn((n, 1, 128, 128), generator=generator)
            noise_digest.update(noise_cpu.numpy().tobytes())
            noise = noise_cpu.to(device)
            batch_conditions = {k: v[:n] for k, v in conditions.items()}
            if layouts is not None:
                layout = layouts[start:start + n].to(device)
                batch_conditions.update(layout_sdf=layout, layout_mask=torch.ones_like(layout))
            if stroke_buckets is not None:
                batch_conditions["stroke_bucket"] = stroke_buckets[start:start + n].to(device)
            generated = sample_flow(model, noise, conditions=batch_conditions, steps=args.steps,
                                    method=args.method, cfg_scale=args.cfg_scale)
            draws.append(generated.cpu())
        result["samples"] = save_samples(torch.cat(draws), args.out_dir)
        result["noise_sha256"] = noise_digest.hexdigest()
        if use_stroke:
            result["strokes_spec"] = stroke_spec
            result["target_strokes"] = target_strokes
            for record, strokes in zip(result["samples"]["samples"], target_strokes, strict=True):
                record["target_strokes"] = strokes
    (args.out_dir / "sampling.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
