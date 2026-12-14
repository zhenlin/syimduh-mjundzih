"""Probe phonetic families on the frozen Mandarin reader validation splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from sdmd.eval.family_contrast import component_contrast
from sdmd.eval.family_features import build_reader, extract_features, make_tail
from sdmd.eval.family_probe import family_scores, prototype_logits, unseen_retrieval
from sdmd.eval.family_readout import fit_readout
from sdmd.eval.reader_protocol import validate_split_hash
from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import (
    DEFAULT_SEED, PeakMemoryProfiler, configure_cuda_fast_paths, default_output_dir, resolve_device,
)
from sdmd.phonology.inventory import load_inventory

SPLITS = ("train", "val_in", "val_ood")
READERS = {"pooled-hierarchical": "hierarchical", "pooled": "set"}
RESERVED_READER_NAMES = frozenset({*READERS, "random", "ink", "frequency", "uniform"})
COLUMNS = [
    "codepoint", "variant_cluster_id", "glyph_cache_idx", "split", "family_key", "family_tags",
    "mandarin_syll_idxs", "mmah_type", "mmah_phonetic", "mmah_semantic",
]


def load_splits(table: Path, comparison: dict) -> tuple[list, list, list]:
    """Keep tagged glyphs only, including those with no Mandarin label."""
    if set(comparison["splits"]) != {"val_in", "val_ood"}:
        raise ValueError("a validation-only comparison is required")
    validate_split_hash(comparison, table)
    rows = pq.read_table(table, filters=[("split", "in", list(SPLITS))], columns=COLUMNS)
    groups = {s: [] for s in SPLITS}
    clusters, tags = {}, {s: set() for s in SPLITS}
    for row in rows.to_pylist():
        split, cluster = row["split"], row["variant_cluster_id"]
        if clusters.setdefault(cluster, split) != split:
            raise ValueError("variant cluster crosses splits")
        if not row["family_tags"]:
            continue
        if row["family_key"] not in row["family_tags"]:
            raise ValueError("primary family missing from candidate tags")
        groups[split].append(row)
        tags[split].update(row["family_tags"])
    if tags["val_ood"] & (tags["train"] | tags["val_in"]):
        raise ValueError("held-out family tag overlaps a familiar split")
    train, known, unseen = (sorted(groups[s], key=lambda r: r["codepoint"]) for s in SPLITS)
    if not train or not known or not unseen:
        raise ValueError("each split needs tagged glyphs")
    if {r["family_key"] for r in known} - {r["family_key"] for r in train}:
        raise ValueError("unsupported within-family target")
    return train, known, unseen


def load_glyphs(cache: SDFCacheReader, rows: list, device: torch.device) -> torch.Tensor:
    codepoints = cache.metadata["codepoints"]
    indices = [r["glyph_cache_idx"] for r in rows]
    if any(i < 0 or i >= len(codepoints) or codepoints[i] != r["codepoint"]
           for i, r in zip(indices, rows)):
        raise ValueError("glyph cache and character table disagree")
    return torch.from_numpy(cache.array[indices]).to(device)


def homophone_scores(rows: list, predictions: list) -> dict:
    """Exchange predictions between monophonic glyphs from different families."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if len(row["mandarin_syll_idxs"]) == 1:
            groups[row["mandarin_syll_idxs"][0]].append(i)
    scores = defaultdict(list)
    for group in groups.values():
        for i in group:
            target = rows[i]["family_key"]
            others = [j for j in group if rows[j]["family_key"] != target]
            if not others:
                continue
            for k in (1, 5):
                scores[f"own_top{k}"].append(target in predictions[i][:k])
                scores[f"swapped_top{k}"].append(fmean(target in predictions[j][:k] for j in others))
    return {"n": len(scores.get("own_top1", [])), **{k: fmean(v) for k, v in scores.items()}}


def known_reading_features(rows, inventory):
    """Oracle cue only. Give each of the four observed Mandarin levels equal weight."""
    names = inventory.feature_names
    initial, place, rime = (names.index(k) for k in ("initial_idx", "place_idx", "rime_idx"))
    levels = [defaultdict(set) for _ in range(4)]
    for i, row in enumerate(rows):
        for syllable in row["mandarin_syll_idxs"]:
            f = inventory.feature_table[syllable].tolist()
            keys = (syllable, (f[initial], f[rime]), (f[place], f[rime]), f[rime])
            for level, key in zip(levels, keys):
                level[key].add(i)
    parts = []
    for level in levels:
        part = torch.zeros(len(rows), len(level))
        for j, indices in enumerate(level.values()):
            part[list(indices), j] = 1
        parts.append(F.normalize(part, dim=1))
    return F.normalize(torch.cat(parts, dim=1), dim=1)


def _describe(rows):
    return {"glyphs": len(rows), "clusters": len({r["variant_cluster_id"] for r in rows}),
            "families": len({r["family_key"] for r in rows}),
            "with_reading": sum(bool(r["mandarin_syll_idxs"]) for r in rows)}


def _validate_extra_set_readers(names, checkpoint_records) -> list[str]:
    """Validate extra checkpoint names before loading data or model state."""
    result = list(names or ())
    if len(result) != len(set(result)):
        raise ValueError("--extra-set-reader names must be unique")
    for name in result:
        if (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or "/" in name
            or name in RESERVED_READER_NAMES
        ):
            raise ValueError(f"invalid or reserved extra set-reader name: {name!r}")
        record = checkpoint_records.get(name) if isinstance(checkpoint_records, dict) else None
        if not isinstance(record, dict) or not isinstance(record.get("path"), str) or not isinstance(record.get("sha256"), str):
            raise ValueError(f"extra set reader {name!r} must have a checkpoint path and SHA-256 in the validation report")
    return result


def run(args):
    if args.batch_size < 1 or args.epochs < 1 or args.profile_steps < 0:
        raise ValueError("epochs and batch size must be positive and profile steps non-negative")
    device = resolve_device(args.device)
    configure_cuda_fast_paths(device)
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    extra_names = _validate_extra_set_readers(
        getattr(args, "extra_set_reader", ()), comparison.get("checkpoints")
    )
    splits = load_splits(args.data_dir / "characters_v2.parquet", comparison)
    train, known, unseen = splits
    inventory = load_inventory(args.data_dir / "inventory_mandarin.parquet")
    profiler = PeakMemoryProfiler(device).start()
    sdf = load_glyphs(SDFCacheReader(args.sdf_cache), train + known + unseen, device)
    t, v = len(train), len(train) + len(known)
    classes = sorted({r["family_key"] for r in train})
    indices = {key: i for i, key in enumerate(classes)}
    targets = torch.tensor([indices[r["family_key"]] for r in train], device=device)
    counts = Counter(r["variant_cluster_id"] for r in train)
    weights = torch.tensor([1 / counts[r["variant_cluster_id"]] for r in train], device=device)
    weights /= weights.mean()
    checkpoints = {name: comparison["checkpoints"][name] for name in READERS}
    checkpoints.update({name: comparison["checkpoints"][name] for name in extra_names})
    report = {
        "split_sha256": comparison["split_sha256"], "checkpoints": checkpoints,
        "support": {name: _describe(rows) for name, rows in zip(SPLITS, splits)},
        "seed": args.seed, "profile_steps": args.profile_steps, "selection_changed": False,
        "val_in": {}, "val_ood": {}, "contrast": {}, "fits": {},
    }
    predictions = {"val_in_codepoints": [r["codepoint"] for r in known],
                   "val_in": {}, "val_ood": {}, "contrast": {}}

    def save(section, name, result):
        predictions[section][name] = result.pop("predictions")
        report[section][name] = result

    def score_known(name, logits):
        result = family_scores(logits, known, classes)
        result["homophones"] = homophone_scores(known, result["predictions"])
        save("val_in", name, result)

    def score_features(name, x):
        for method in ("centroid", "nearest"):
            scores = prototype_logits(x[:t], train, x[t:v], classes, nearest=method == "nearest")
            score_known(f"{name}/{method}", scores)
        save("val_ood", name, unseen_retrieval(x[v:], unseen))
        save("contrast", name, component_contrast(x[v:], unseen))

    def fit(name, x, kind, tail=None):
        logits, stats = fit_readout(
            x[:t], targets, weights, x[t:v], len(classes), kind=kind, seed=args.seed,
            epochs=args.epochs, batch_size=args.batch_size, profile_steps=args.profile_steps, tail=tail,
        )
        profiler.record(stats["samples"])
        report["fits"][name] = stats
        if logits is not None:
            score_known(name, logits)
        print(name, stats["steps"], "steps", round(stats["elapsed_seconds"], 2), "s", flush=True)

    if not args.profile_steps:
        cluster_keys = {r["variant_cluster_id"]: r["family_key"] for r in train}
        frequencies = Counter(cluster_keys.values())
        frequency = torch.tensor([frequencies[key] for key in classes])
        score_known("frequency", frequency.expand(len(known), -1))
        report["uniform"] = {f"top{k}": min(k / len(classes), 1) for k in (1, 5)}

    reader_specs = [("random", None)]
    reader_specs.extend((name, READERS[name]) for name in READERS)
    reader_specs.extend((name, "set") for name in extra_names)
    for name, reading_loss in reader_specs:
        restore = {}
        if reading_loss is not None:
            record = checkpoints[name]
            restore = dict(checkpoint=Path(record["path"]), sha256=record["sha256"],
                           split_sha256=comparison["split_sha256"], reading_loss=reading_loss)
        reader = build_reader(inventory, args.seed, **restore).to(device)
        if device.type == "cuda":
            reader.to(memory_format=torch.channels_last)
        adapt = args.adapt and name == "pooled"
        features = extract_features(reader, sdf, batch_size=args.batch_size,
                                    include_ink=name == "random", include_spatial=adapt)
        if not args.profile_steps:
            for tap in ("early", "late", "pooled"):
                score_features(f"{name}/{tap}", features[tap].cpu())
            if "ink" in features:
                ink = features["ink"].cpu()
                score_features("ink", ink)
                # These controls receive the answers. Never pass them to a reader or readout.
                labelled = [i for i, r in enumerate(unseen) if r["mandarin_syll_idxs"]]
                rows = [unseen[i] for i in labelled]
                sound = known_reading_features(rows, inventory)
                shape = F.normalize(ink[v:][labelled], dim=1)
                for cue, values in (("ink", shape), ("sound", sound),
                                    ("sound+ink", torch.cat([sound, shape], dim=1))):
                    save("contrast", f"labelled/{cue}", component_contrast(values, rows))
        for kind in ("linear", "mlp"):
            fit(f"{name}/{kind}", features["pooled"], kind)
        if adapt:
            fit("pooled/adapt", features["spatial"], "linear", tail=make_tail(reader))
        del features, reader

    report["profile"] = profiler.stop()
    out = default_output_dir(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not args.profile_steps:
        (out / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    target = out / ("profile.json" if args.profile_steps else "family_probe.json")
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["profile"])
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="validation.json with both pooled readers")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sdf-cache", type=Path, default=Path("data/cache/sdf_128_shs_tc_regular"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/families"))
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--adapt", action="store_true", help="also fit a copy of the set reader's last stage")
    parser.add_argument(
        "--extra-set-reader", action="append", default=[], metavar="NAME",
        help="also probe a recorded pooled set-loss reader from validation.json (repeatable)",
    )
    return parser


def main(argv=None):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    run(_parser().parse_args(argv))


if __name__ == "__main__":
    main()
