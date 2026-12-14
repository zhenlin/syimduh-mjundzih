"""Probe whether frozen pretrained encoders predict Mandarin readings.

Only the train, val_in and val_ood splits are read. Each feature set gets two
readouts: a training-free neighbour vote over the training pool, and a
structured syllable head trained on the pool. Results are written to
``probe.json`` in the output directory and summarised on stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.eval.reader_protocol import TEST_SPLITS, sha256_file
from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import (
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_device,
    seed_everything,
)
from sdmd.model.phonology_head import StructuredSyllableHead, SyllableInventoryEmbedder
from sdmd.phonology.inventory import load_inventory
from sdmd.types import SyllableInventorySpec
from tools.train_reader import _model


LOADED_SPLITS = ("train", "val_in", "val_ood")
COLUMNS = [
    "codepoint", "glyph_cache_idx", "split", "variant_cluster_id",
    "mandarin_syll_idxs", "mandarin_primary_idx",
]
# name -> (timm model name, load pretrained weights)
TIMM_ENCODERS = {
    "dinov2-small": ("vit_small_patch14_dinov2.lvd142m", True),
    "dinov2-base": ("vit_base_patch14_dinov2.lvd142m", True),
    "random-small": ("vit_small_patch14_dinov2.lvd142m", False),
}
MONKEYOCR_ENCODERS = {"monkeyocrv2-s", "random-monkeyocrv2-s", "monkeyocrv2-b"}
MONKEYOCR_S_SHA256 = "8c8c2e50e0adabc0a91fc6699b3ec0cbbdc16a0a2dc5dbb8232d2eae268949f0"
MONKEYOCR_B_SHA256 = "a9f059fc5a7afb6e9d2ad64b5db02dfc8e846d4b713460f4b3c0b2468a4d52e1"
ENCODER_CHOICES = set(TIMM_ENCODERS) | MONKEYOCR_ENCODERS
DEFAULT_ENCODERS = ("dinov2-small", "dinov2-base", "random-small")
ENCODER_SIZE = 224
CLAMP_PX = 8.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NEIGHBOURS = 5
TOP_K = 5
HEAD_DIM = 256
HEAD_BATCH = 512
HEAD_LEARNING_RATE = 1e-3
HEAD_WEIGHT_DECAY = 0.05
DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")


@dataclass(frozen=True)
class ProbeRow:
    codepoint: int
    cache_index: int
    cluster: int | None
    syllables: tuple[int, ...]
    primary: int
    split: str


@dataclass(frozen=True)
class ProbeTable:
    pool: tuple[ProbeRow, ...]
    val_in: tuple[ProbeRow, ...]
    val_ood: tuple[ProbeRow, ...]
    split_sha256: str


@dataclass(frozen=True)
class Partition:
    """Row layout of the feature matrix: pool rows first, then val_in, then val_ood."""

    pool_size: int
    indices: np.ndarray
    pool_codepoints: list[int]
    pool_clusters: list[int]
    pool_syllables: list[tuple[int, ...]]
    pool_targets: Tensor
    evaluation: dict[str, tuple[slice, Tensor, Tensor]]


def load_probe_table(
    data_dir: Path,
    cache: SDFCacheReader,
    *,
    num_syllables: int,
    split_manifest: Path | None = None,
) -> ProbeTable:
    """Read the labelled training pool and the validation rows, never test rows."""
    import pyarrow.parquet as pq

    table_path = data_dir / "characters_v2.parquet"
    split_sha256 = sha256_file(table_path)
    if split_manifest is not None:
        manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or "split_sha256" not in manifest:
            raise ValueError(f"{split_manifest} must contain split_sha256")
        if manifest["split_sha256"] != split_sha256:
            raise ValueError("split table SHA-256 does not match --split-manifest")

    records = pq.read_table(
        table_path, columns=COLUMNS, filters=[("split", "in", list(LOADED_SPLITS))],
    ).to_pylist()
    splits = {row["split"] for row in records}
    if splits & TEST_SPLITS or not splits <= set(LOADED_SPLITS):
        raise RuntimeError(f"probe loaded unexpected splits: {sorted(splits)}")

    cache_codepoints = [int(cp) for cp in cache.metadata["codepoints"]]
    cache_index = {cp: i for i, cp in enumerate(cache_codepoints)}
    if len(cache_index) != len(cache_codepoints):
        raise ValueError("SDF cache codepoints must be unique")

    seen: set[int] = set()
    pool: list[ProbeRow] = []
    val_in: list[ProbeRow] = []
    val_ood: list[ProbeRow] = []
    for raw in sorted(records, key=lambda row: int(row["codepoint"])):
        codepoint, index = int(raw["codepoint"]), int(raw["glyph_cache_idx"])
        if codepoint in seen:
            raise ValueError(f"duplicate codepoint U+{codepoint:04X}")
        seen.add(codepoint)
        if cache_index.get(codepoint) != index:
            raise ValueError(f"SDF cache alignment mismatch for U+{codepoint:04X}")
        syllables = tuple(int(value) for value in (raw["mandarin_syll_idxs"] or ()))
        if any(not 0 <= value < num_syllables for value in syllables):
            raise ValueError(f"mandarin_syll_idxs for U+{codepoint:04X} outside the inventory")
        primary = -1 if raw["mandarin_primary_idx"] is None else int(raw["mandarin_primary_idx"])
        if primary >= num_syllables:
            raise ValueError(f"mandarin primary index for U+{codepoint:04X} outside the inventory")
        cluster = None if raw["variant_cluster_id"] is None else int(raw["variant_cluster_id"])
        row = ProbeRow(codepoint, index, cluster, syllables, primary, raw["split"])
        if row.split == "train":
            if syllables:
                if cluster is None:
                    raise ValueError(f"training row U+{codepoint:04X} has no variant_cluster_id")
                pool.append(row)
        elif primary >= 0:
            (val_in if row.split == "val_in" else val_ood).append(row)

    return ProbeTable(tuple(pool), tuple(val_in), tuple(val_ood), split_sha256)


def render_for_encoder(
    sdf: Tensor, *, size: int = ENCODER_SIZE, clamp_px: float = CLAMP_PX,
    imagenet_normalise: bool = True,
) -> Tensor:
    """Render clamped SDFs as black-on-white RGB images for an encoder.

    ``sdf`` has shape ``(B, 1, H, W)`` with values in [-1, 1] and ink where the
    value is positive. The clamp distance is ``clamp_px`` pixels at the source
    resolution, so it is scaled by ``size / H`` after upsampling. When
    ``imagenet_normalise`` is false, return RGB values in [0, 1].
    """
    if sdf.ndim != 4 or sdf.shape[1] != 1:
        raise ValueError("expected an SDF batch of shape (B, 1, H, W)")
    scale = size / sdf.shape[-1]
    upsampled = F.interpolate(sdf.float(), size=(size, size), mode="bilinear", align_corners=False)
    coverage = (0.5 + upsampled * clamp_px * scale).clamp(0.0, 1.0)
    image = (1.0 - coverage).repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    return (image - mean) / std if imagenet_normalise else image


def pad_targets(lists: Sequence[Sequence[int]]) -> Tensor:
    """Pad syllable index lists with -1 to a dense ``(N, R)`` tensor."""
    width = max([len(values) for values in lists] + [1])
    out = torch.full((len(lists), width), -1, dtype=torch.long)
    for row, values in enumerate(lists):
        if values:
            out[row, : len(values)] = torch.tensor(list(values), dtype=torch.long)
    return out


def _iter_ranked(ranking_row: Tensor, chunk: int = 256) -> Iterator[int]:
    # Convert lazily: most queries stop after a handful of neighbours.
    for start in range(0, ranking_row.shape[0], chunk):
        yield from ranking_row[start:start + chunk].tolist()


def neighbour_scores(
    query: Tensor,
    reference: Tensor,
    *,
    codepoints: Sequence[int],
    clusters: Sequence[int],
    syllables: Sequence[Sequence[int]],
    num_syllables: int,
    neighbours: int = NEIGHBOURS,
) -> Tensor:
    """Vote over the nearest training glyphs from distinct variant clusters.

    Reference rows are ranked by cosine similarity, with exact ties broken by
    ascending codepoint. The first ``neighbours`` rows with distinct clusters
    each cast one vote per distinct reading. Syllables without votes get -inf.
    """
    order = sorted(range(len(reference)), key=lambda i: codepoints[i])
    ordered = torch.as_tensor(order, dtype=torch.long)
    ref = F.normalize(reference[ordered].float(), dim=1)
    qry = F.normalize(query.float(), dim=1)
    ranking = torch.argsort(qry @ ref.T, dim=1, descending=True, stable=True)
    ordered_clusters = [clusters[i] for i in order]
    ordered_syllables = [syllables[i] for i in order]

    votes = torch.zeros((len(query), num_syllables), dtype=torch.float32)
    for q in range(len(query)):
        chosen: list[int] = []
        seen: set[int] = set()
        for j in _iter_ranked(ranking[q]):
            if ordered_clusters[j] in seen:
                continue
            seen.add(ordered_clusters[j])
            chosen.append(j)
            if len(chosen) == neighbours:
                break
        for j in chosen:
            for syllable in sorted(set(ordered_syllables[j])):
                votes[q, syllable] += 1
    return votes.masked_fill(votes == 0, float("-inf"))


def top5_metrics(scores: Tensor, primary: Tensor, targets: Tensor, *, k: int = TOP_K) -> dict[str, Any]:
    """Count hits among the top-k finite predictions.

    ``primary`` has shape ``(N,)`` and ``targets`` shape ``(N, R)`` with -1
    padding. Non-finite scores never count as predictions.
    """
    rows = scores.shape[0]
    if rows == 0:
        return {"n": 0, "primary_hits": 0, "primary_top5": None, "any_hits": 0,
                "any_top5": None, "set_recall_at_5": None}
    scores = scores.float()
    width = min(k, scores.shape[1])
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :width]
    finite = torch.isfinite(scores.gather(1, order))
    primary_hit = ((order == primary[:, None]) & finite).any(dim=1)
    targets = targets.sort(dim=1).values
    valid = targets >= 0
    valid[:, 1:] &= targets[:, 1:] != targets[:, :-1]
    matches = (order[:, :, None] == targets[:, None, :]) & valid[:, None, :] & finite[:, :, None]
    recalled = matches.any(dim=1).sum(dim=1)
    any_hit = recalled > 0
    primary_hits, any_hits = int(primary_hit.sum()), int(any_hit.sum())
    labelled = valid.any(dim=1)
    recall = float((recalled[labelled] / valid.sum(dim=1)[labelled]).mean()) if labelled.any() else None
    return {
        "n": rows,
        "primary_hits": primary_hits,
        "primary_top5": primary_hits / rows,
        "any_hits": any_hits,
        "any_top5": any_hits / rows,
        "set_recall_at_5": recall,
    }


def train_structured_head(
    features: Tensor,
    targets: Tensor,
    inventory: SyllableInventorySpec,
    evaluation: Mapping[str, tuple[Tensor, Tensor, Tensor]],
    *,
    epochs: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Train a LayerNorm projection and structured syllable head on frozen features.

    ``evaluation`` maps split names to ``(features, primary, targets)``. The
    returned history holds one record per epoch with the training loss and
    the top-5 metrics for every evaluation split.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    dim = features.shape[1]
    projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, HEAD_DIM)).to(device)
    head = StructuredSyllableHead(
        SyllableInventoryEmbedder.from_inventory(inventory, dim=HEAD_DIM)
    ).to(device)
    optimiser = torch.optim.AdamW(
        [*projection.parameters(), *head.parameters()],
        lr=HEAD_LEARNING_RATE, weight_decay=HEAD_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    x, y = features.to(device), targets.to(device)
    has_label = torch.ones(len(x), dtype=torch.bool, device=device)
    generator = torch.Generator().manual_seed(seed)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        projection.train()
        head.train()
        order = torch.randperm(len(x), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(x), HEAD_BATCH):
            index = order[start:start + HEAD_BATCH]
            logits = head(projection(x[index]))
            loss = head.loss(logits, y[index], has_label[index], mode="set")
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite head loss")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)
        scheduler.step()
        record: dict[str, Any] = {"epoch": epoch, "loss": total / len(x)}
        projection.eval()
        head.eval()
        with torch.no_grad():
            for name, (split_features, primary, split_targets) in evaluation.items():
                logits = head(projection(split_features.to(device))).float().cpu()
                record[name] = top5_metrics(logits, primary, split_targets)
        history.append(record)
    return history


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_encoder(
    name: str, *, seed: int, device: torch.device, monkeyocr_weights: Path | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a frozen visual encoder using verified or seeded random weights."""
    if name in MONKEYOCR_ENCODERS:
        from sdmd.model.monkeyocr import MONKEYOCR_REVISIONS, MonkeyOCRv2Encoder

        variant = "b" if name == "monkeyocrv2-b" else "s"
        pretrained = name != "random-monkeyocrv2-s"
        digest = None
        if pretrained:
            if monkeyocr_weights is None:
                raise ValueError(f"--monkeyocr-weights is required for {name}")
            digest = sha256_file(monkeyocr_weights)
            expected_digest = MONKEYOCR_B_SHA256 if variant == "b" else MONKEYOCR_S_SHA256
            if digest != expected_digest:
                raise ValueError(
                    f"MonkeyOCRv2-{variant.upper()} weight SHA-256 differs from the pinned release"
                )
        else:
            torch.manual_seed(seed)
        model = MonkeyOCRv2Encoder(variant=variant, weights=monkeyocr_weights if pretrained else None)
        model.eval().requires_grad_(False).to(device)
        revision = MONKEYOCR_REVISIONS[variant]
        return model, {
            "kind": "monkeyocrv2", "variant": variant, "pretrained": pretrained,
            "revision": revision, "weights": str(monkeyocr_weights) if pretrained else None,
            "weights_sha256": digest, "parameters": sum(p.numel() for p in model.parameters()),
            "embedding_dim": int(model.feature_dim),
        }

    import timm

    model_name, pretrained = TIMM_ENCODERS[name]
    if not pretrained:
        torch.manual_seed(seed)
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=ENCODER_SIZE)
    model.eval().requires_grad_(False)
    model.to(device)
    cfg = getattr(model, "pretrained_cfg", None) or {}
    metadata = {
        "kind": "timm",
        "timm_name": model_name,
        "pretrained": pretrained,
        "pretrained_hub_id": cfg.get("hf_hub_id"),
        "pretrained_tag": cfg.get("tag"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "embedding_dim": int(model.num_features),
        "num_prefix_tokens": int(model.num_prefix_tokens),
    }
    return model, metadata


def monkeyocr_features(
    model: nn.Module, sdf_batches: Iterator[Tensor], device: torch.device,
) -> dict[str, Tensor]:
    """Extract mean and flattened 2×2 pooled spatial MonkeyOCR features."""
    mean_parts: list[Tensor] = []
    spatial_parts: list[Tensor] = []
    with torch.inference_mode():
        for sdf in sdf_batches:
            images = render_for_encoder(sdf.to(device), imagenet_normalise=False)
            with _autocast(device):
                features = model(images)
            if features.ndim != 4 or features.shape[-1] != model.feature_dim:
                raise ValueError("MonkeyOCRv2Encoder must return (B, Hf, Wf, C) features")
            channels_first = features.float().permute(0, 3, 1, 2)
            mean_parts.append(channels_first.mean(dim=(2, 3)).cpu())
            pooled = F.adaptive_avg_pool2d(channels_first, (2, 2))
            spatial_parts.append(pooled.flatten(1).cpu())
        mean = torch.cat(mean_parts)
        spatial = torch.cat(spatial_parts)
    return {"patch-mean": mean.clone(), "spatial-2x2": spatial.clone()}


def _sdf_batches(cache: SDFCacheReader, indices: np.ndarray, batch_size: int) -> Iterator[Tensor]:
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        yield torch.from_numpy(np.array(cache.array[chunk], copy=True)).float()


def timm_features(model: nn.Module, sdf_batches: Iterator[Tensor], device: torch.device) -> dict[str, Tensor]:
    """Return CLS and mean-of-patch-token features for rendered glyphs."""
    cls_parts: list[Tensor] = []
    patch_parts: list[Tensor] = []
    with torch.inference_mode():
        for sdf in sdf_batches:
            images = render_for_encoder(sdf.to(device))
            with _autocast(device):
                tokens = model.forward_features(images)
            tokens = tokens.float()
            cls_parts.append(tokens[:, 0].cpu())
            patch_parts.append(tokens[:, model.num_prefix_tokens:].mean(dim=1).cpu())
        cls = torch.cat(cls_parts)
        patch = torch.cat(patch_parts)
    # Leave inference mode before the tensors reach autograd in the head.
    return {"cls": cls.clone(), "patch-mean": patch.clone()}


def reader_features(model: nn.Module, sdf_batches: Iterator[Tensor], device: torch.device) -> Tensor:
    """Return the reader's ``z_phon`` embedding for raw 128-pixel SDFs."""
    parts: list[Tensor] = []
    with torch.inference_mode():
        for sdf in sdf_batches:
            batch = sdf.to(device)
            if device.type == "cuda":
                batch = batch.to(memory_format=torch.channels_last)
            with _autocast(device):
                output = model(batch)
            parts.append(output.z_phon.float().cpu())
        features = torch.cat(parts)
    return features.clone()


def load_reader(
    path: Path, *, data_dir: Path, split_sha256: str, device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore a reader checkpoint with the inventories it was trained on."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not {"model_state", "config", "inventories"} <= set(state):
        raise ValueError(f"{path} is not a reader checkpoint")
    if state.get("split_sha256") != split_sha256:
        raise ValueError(f"{path} was trained on a different split table")
    config = dict(state["config"])
    languages = tuple(config.get("languages", ("mandarin",)))
    inventories: dict[str, SyllableInventorySpec] = {}
    for language in languages:
        spec = load_inventory(data_dir / f"inventory_{language}.parquet")
        saved = state["inventories"].get(language)
        if (saved is None or tuple(saved["syllables"]) != spec.syllables
                or not torch.equal(saved["feature_table"].cpu(), spec.feature_table.cpu())):
            raise ValueError(f"checkpoint inventory for {language} does not match current data")
        inventories[language] = spec
    # Match tools/train_reader.py, which passes the training vocabulary size.
    num_semantics = len(state.get("semantic_vocab", {}))
    model = _model(SimpleNamespace(**config), inventories, num_semantics)
    model.load_state_dict(state["model_state"], strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    metadata = {
        "kind": "reader",
        "checkpoint": str(path),
        "checkpoint_sha256": sha256_file(path),
        "model": config.get("model"),
        "supervision": config.get("supervision"),
        "languages": list(languages),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, metadata


def neighbour_readout(features: Tensor, partition: Partition, inventory: SyllableInventorySpec) -> dict[str, Any]:
    reference = features[: partition.pool_size]
    results = {}
    for split, (rows, primary, targets) in partition.evaluation.items():
        scores = neighbour_scores(
            features[rows], reference,
            codepoints=partition.pool_codepoints, clusters=partition.pool_clusters,
            syllables=partition.pool_syllables, num_syllables=len(inventory.syllables),
        )
        results[split] = top5_metrics(scores, primary, targets)
    return results


def head_readout(
    features: Tensor, partition: Partition, inventory: SyllableInventorySpec,
    *, epochs: int, seed: int, device: torch.device,
) -> dict[str, Any]:
    evaluation = {
        split: (features[rows], primary, targets)
        for split, (rows, primary, targets) in partition.evaluation.items()
    }
    history = train_structured_head(
        features[: partition.pool_size], partition.pool_targets, inventory, evaluation,
        epochs=epochs, seed=seed, device=device,
    )

    def pick(record: dict[str, Any] | None) -> dict[str, Any] | None:
        if record is None:
            return None
        return {"epoch": record["epoch"], "val_in": record["val_in"], "val_ood": record["val_ood"]}

    best = None
    for record in history:
        score = record["val_in"]["primary_top5"]
        if score is not None and (best is None or score > best["val_in"]["primary_top5"]):
            best = record
    return {"final": pick(history[-1]), "best_val_in": pick(best), "history": history}


def _partition(table: ProbeTable, num_syllables: int) -> Partition:
    rows = [*table.pool, *table.val_in, *table.val_ood]
    evaluation: dict[str, tuple[slice, Tensor, Tensor]] = {}
    start = len(table.pool)
    for split, split_rows in (("val_in", table.val_in), ("val_ood", table.val_ood)):
        stop = start + len(split_rows)
        evaluation[split] = (
            slice(start, stop),
            torch.tensor([row.primary for row in split_rows], dtype=torch.long),
            pad_targets([row.syllables for row in split_rows]),
        )
        start = stop
    return Partition(
        pool_size=len(table.pool),
        indices=np.array([row.cache_index for row in rows], dtype=np.int64),
        pool_codepoints=[row.codepoint for row in table.pool],
        pool_clusters=[int(row.cluster) for row in table.pool],
        pool_syllables=[row.syllables for row in table.pool],
        pool_targets=pad_targets([row.syllables for row in table.pool]),
        evaluation=evaluation,
    )


def _parse_readers(values: Sequence[str] | None) -> list[tuple[str, Path]]:
    readers: list[tuple[str, Path]] = []
    for value in values or []:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"reader checkpoint must be NAME=PATH, got {value!r}")
        if name in ENCODER_CHOICES or name in {existing for existing, _ in readers}:
            raise ValueError(f"reader name {name!r} is duplicated or reserved")
        readers.append((name, Path(path)))
    return readers


def _format_table(document: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "-" if value is None else f"{value:.3f}"

    lines = [
        f"{'encoder':<23} {'features':<14} {'readout':<16} {'split':<8} {'n':>5} {'primary@5':>10} {'any@5':>8} {'set-recall@5':>13}",
    ]
    for encoder, feature_sets in document["results"].items():
        for feature_set, readouts in feature_sets.items():
            rows: list[tuple[str, str, dict[str, Any]]] = []
            if "neighbour" in readouts:
                rows += [("neighbour", split, readouts["neighbour"][split]) for split in ("val_in", "val_ood")]
            if "head" in readouts:
                head = readouts["head"]
                for label, key in (("head-final", "final"), ("head-best-in", "best_val_in")):
                    record = head[key]
                    if record is None:
                        continue
                    tag = f"{label}@{record['epoch']}"
                    rows += [(tag, split, record[split]) for split in ("val_in", "val_ood")]
            for readout, split, metrics in rows:
                lines.append(
                    f"{encoder:<23} {feature_set:<14} {readout:<16} {split:<8} {metrics['n']:>5} "
                    f"{fmt(metrics['primary_top5']):>10} {fmt(metrics['any_top5']):>8} "
                    f"{fmt(metrics['set_recall_at_5']):>13}"
                )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    readers = _parse_readers(args.reader_checkpoint)
    pretrained_monkeyocr = set(args.encoders) & {"monkeyocrv2-s", "monkeyocrv2-b"}
    if len(pretrained_monkeyocr) > 1:
        raise ValueError(
            "--monkeyocr-weights accepts one checkpoint; run MonkeyOCRv2-S and -B separately"
        )
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.head_epochs < 1:
        raise ValueError("--head-epochs must be positive")
    if len(set(args.encoders)) != len(args.encoders):
        raise ValueError("--encoders must be unique")
    if not args.encoders and not readers:
        raise ValueError("nothing to probe: pass --encoders or --reader-checkpoint")

    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    out_dir = default_output_dir(args.out_dir)

    inventory = load_inventory(args.data_dir / "inventory_mandarin.parquet")
    cache = SDFCacheReader(args.sdf_cache)
    table = load_probe_table(
        args.data_dir, cache, num_syllables=len(inventory.syllables),
        split_manifest=args.split_manifest,
    )
    if not table.pool:
        raise ValueError("the training pool has no labelled Mandarin rows")
    partition = _partition(table, len(inventory.syllables))
    print(f"train pool (labelled): {len(table.pool)}")
    print(f"val_in (primary-labelled): {len(table.val_in)}")
    print(f"val_ood (primary-labelled): {len(table.val_ood)}")
    print(f"Mandarin syllables: {len(inventory.syllables)}; device: {device}")

    results: dict[str, dict[str, Any]] = {}
    encoders_meta: dict[str, dict[str, Any]] = {}
    timings: dict[str, dict[str, float]] = {}

    for name in args.encoders:
        model, metadata = build_encoder(
            name, seed=args.seed, device=device, monkeyocr_weights=args.monkeyocr_weights,
        )
        started = time.perf_counter()
        if name in MONKEYOCR_ENCODERS:
            features = monkeyocr_features(model, _sdf_batches(cache, partition.indices, args.batch_size), device)
        else:
            features = timm_features(model, _sdf_batches(cache, partition.indices, args.batch_size), device)
        timing = {"features": time.perf_counter() - started}
        del model
        encoders_meta[name] = metadata
        results[name] = {}
        if name in MONKEYOCR_ENCODERS:
            for feature_set, matrix in features.items():
                started = time.perf_counter()
                readouts: dict[str, Any] = {"head": head_readout(
                    matrix, partition, inventory, epochs=args.head_epochs,
                    seed=args.seed, device=device,
                )}
                timing[f"{feature_set}/head"] = time.perf_counter() - started
                if feature_set == "patch-mean":
                    started = time.perf_counter()
                    readouts["neighbour"] = neighbour_readout(matrix, partition, inventory)
                    timing[f"{feature_set}/neighbour"] = time.perf_counter() - started
                results[name][feature_set] = readouts
        else:
            combined = torch.cat([features["cls"], features["patch-mean"]], dim=1)
            for feature_set, matrix in (("cls", features["cls"]), ("patch-mean", features["patch-mean"])):
                started = time.perf_counter()
                results[name][feature_set] = {
                    "neighbour": neighbour_readout(matrix, partition, inventory),
                }
                timing[f"{feature_set}/neighbour"] = time.perf_counter() - started
            started = time.perf_counter()
            results[name]["cls+patch-mean"] = {
                "head": head_readout(combined, partition, inventory, epochs=args.head_epochs,
                                     seed=args.seed, device=device),
            }
            timing["cls+patch-mean/head"] = time.perf_counter() - started
        timings[name] = timing
        print(f"done {name}", flush=True)

    for name, path in readers:
        model, metadata = load_reader(
            path, data_dir=args.data_dir, split_sha256=table.split_sha256, device=device,
        )
        encoders_meta[name] = metadata
        timing: dict[str, float] = {}
        started = time.perf_counter()
        features = reader_features(model, _sdf_batches(cache, partition.indices, args.batch_size), device)
        timing["features"] = time.perf_counter() - started
        del model
        started = time.perf_counter()
        results[name] = {"reader": {
            "neighbour": neighbour_readout(features, partition, inventory),
        }}
        timing["reader/neighbour"] = time.perf_counter() - started
        started = time.perf_counter()
        results[name]["reader"]["head"] = head_readout(
            features, partition, inventory, epochs=args.head_epochs, seed=args.seed, device=device,
        )
        timing["reader/head"] = time.perf_counter() - started
        timings[name] = timing
        print(f"done {name}", flush=True)

    peak = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    document = {
        "split_sha256": table.split_sha256,
        "split_manifest_verified": args.split_manifest is not None,
        "loaded_splits": list(LOADED_SPLITS),
        "data_dir": str(args.data_dir),
        "sdf_cache": str(args.sdf_cache),
        "device": str(device),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "head_epochs": args.head_epochs,
        "neighbours": NEIGHBOURS,
        "top_k": TOP_K,
        "encoder_size": ENCODER_SIZE,
        "clamp_px": CLAMP_PX,
        "inventory": {"variety": inventory.variety, "syllables": len(inventory.syllables)},
        "row_counts": {"train_pool": len(table.pool), "val_in": len(table.val_in), "val_ood": len(table.val_ood)},
        "encoders": encoders_meta,
        "results": results,
        "timings_seconds": timings,
        "cuda_max_memory_reserved_bytes": peak,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(_format_table(document))
    print(f"wrote {out_dir / 'probe.json'}")
    return document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--split-manifest", type=Path, help="JSON with split_sha256 to verify against")
    parser.add_argument(
        "--encoders", nargs="+", choices=sorted(ENCODER_CHOICES), default=list(DEFAULT_ENCODERS),
    )
    parser.add_argument("--monkeyocr-weights", type=Path, help="local pinned MonkeyOCRv2 weights file")
    parser.add_argument(
        "--reader-checkpoint", action="append", metavar="NAME=PATH",
        help="probe a trained reader's z_phon; repeatable",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--head-epochs", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/probe"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
