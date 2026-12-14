"""Fit a training-only LOCO/LOFO-calibrated exemplar readout over a frozen reader."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import Tensor

from sdmd.eval.reader_protocol import sha256_file, validate_reader_data
from sdmd.eval.reading import _topk
from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import (
    PeakMemoryProfiler,
    configure_cuda_fast_paths,
    default_output_dir,
    resolve_device,
    seed_everything,
)
from sdmd.model.exemplar_reader import ExemplarAugmentedReader
from sdmd.phonology.inventory import load_inventory
from tools.train_reader import _model

DEFAULT_DATA = Path("data/processed")
DEFAULT_SDF = Path("data/cache/sdf_128_shs_tc_regular")

MEM_TEMPERATURE_GRID = (12.0, 18.0, 25.0, 35.0, 50.0)
BETA_GRID = (0.15, 0.30, 0.50, 0.75, 1.0)
TOP_K_GRID = (5, 10, 20, 50, 128)
READING_FIELDS = {"mandarin": "mandarin_syll_idxs", "cantonese": "cantonese_syll_idxs",
                  "middle_chinese": "mc_syll_idxs"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exemplar_reader"))
    parser.add_argument("--variety", choices=tuple(READING_FIELDS), default="mandarin")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    return parser


def _load_train_context(
    *,
    state: dict[str, Any],
    data_dir: Path,
    sdf_cache: Path,
    split_manifest: Path | None,
    variety: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int], str, SDFCacheReader]:
    table_path = data_dir / "characters_v2.parquet"
    split_sha256 = sha256_file(table_path)
    if split_manifest is not None:
        manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
        expected = manifest.get("split_sha256", manifest.get("split_table_sha256"))
        if not isinstance(expected, str) or split_sha256 != expected:
            raise ValueError("character split SHA-256 does not match --split-manifest")

    config = state.get("config")
    if not isinstance(config, dict) or "model" not in config:
        raise ValueError("checkpoint is missing a valid model configuration")
    if config.get("exemplar") is not None:
        raise ValueError("checkpoint already contains an exemplar configuration")

    supervision = config.get("supervision", "reading-only")
    field = READING_FIELDS[variety]
    columns = [
        "codepoint",
        "glyph_cache_idx",
        "split",
        "variant_cluster_id",
        "family_key",
        "family_tags",
        field,
    ]
    if variety == "mandarin":
        columns.append("mandarin_primary_idx")
    if supervision == "structured":
        columns.append("mmah_semantic")

    table = pq.read_table(table_path, columns=columns, filters=[("split", "==", "train")])
    rows = table.to_pylist()
    assert all(row["split"] == "train" for row in rows), "non-training rows leaked into exemplar fitting"
    if any(row["split"] != "train" for row in rows):
        raise ValueError("exemplar fitting requires strictly training rows")

    languages = tuple(config.get("languages", ("mandarin",)))
    if variety not in languages:
        raise ValueError(f"checkpoint languages {languages!r} do not include {variety!r}")
    inventories = {lang: load_inventory(data_dir / f"inventory_{lang}.parquet") for lang in languages}

    if supervision == "structured":
        counts = Counter(row["mmah_semantic"] for row in rows if row.get("mmah_semantic"))
        semantic_vocab = {token: i for i, token in enumerate(sorted(k for k, n in counts.items() if n >= 5))}
    else:
        semantic_vocab = {}

    validate_reader_data(
        state,
        SimpleNamespace(split_sha256=split_sha256, inventories=inventories, semantic_vocab=semantic_vocab),
    )

    cache = SDFCacheReader(sdf_cache)
    cache_cps = [int(cp) for cp in cache.metadata["codepoints"]]
    if len(cache_cps) != len(set(cache_cps)):
        raise ValueError("SDF cache codepoints must be unique")
    train_cps = [int(row["codepoint"]) for row in rows]
    if len(train_cps) != len(set(train_cps)):
        raise ValueError("training character codepoints must be unique")
    cache_index = {cp: idx for idx, cp in enumerate(cache_cps)}
    for row in rows:
        cp = int(row["codepoint"])
        idx = int(row["glyph_cache_idx"])
        if idx < 0 or idx >= len(cache) or cache_index.get(cp) != idx:
            raise ValueError(f"SDF cache alignment mismatch for U+{cp:04X}")

    num_syllables = len(inventories[variety].syllables)
    labelled_rows = sorted(
        (row for row in rows if row.get(field)),
        key=lambda row: int(row["codepoint"]),
    )
    if not labelled_rows:
        raise ValueError(f"training split has no {variety}-labelled rows for exemplar fitting")
    for row in labelled_rows:
        sylls = list(dict.fromkeys(int(s) for s in row[field]))
        row["readings"] = sylls
        if any(s < 0 or s >= num_syllables for s in sylls):
            raise ValueError(f"{field} contains an invalid inventory index")
        primary = row.get("mandarin_primary_idx")
        if primary is not None and int(primary) >= num_syllables:
            raise ValueError("mandarin_primary_idx is outside the Mandarin inventory")

    return labelled_rows, inventories, semantic_vocab, split_sha256, cache


@torch.inference_mode()
def _extract_pass(
    base_model: torch.nn.Module,
    rows: list[dict[str, Any]],
    cache: SDFCacheReader,
    *,
    variety: str,
    device: torch.device,
    batch_size: int,
    profiler: PeakMemoryProfiler,
) -> tuple[Tensor, Tensor]:
    """Extract L2-normalised ``z_phon`` and raw logits for one clean pass over *rows*."""
    z_chunks: list[Tensor] = []
    logit_chunks: list[Tensor] = []
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        indices = np.array([int(row["glyph_cache_idx"]) for row in batch_rows], dtype=np.int64)
        sdf = torch.from_numpy(np.array(cache.array[indices], copy=True)).float().to(device)
        with autocast_ctx:
            output = base_model(sdf.to(memory_format=torch.channels_last))
        z_chunks.append(F.normalize(output.z_phon.float(), dim=-1, eps=1e-8).cpu())
        logit_chunks.append(output.logits[variety].float().cpu())
        profiler.record(len(batch_rows))
    return torch.cat(z_chunks, dim=0), torch.cat(logit_chunks, dim=0)


def _build_cluster_bank(
    rows: list[dict[str, Any]],
    z_clean: Tensor,
    num_syllables: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, list[list[int]]]:
    """Aggregate labelled training rows into cluster centroids and reading distributions."""
    cluster_ids = sorted({row["variant_cluster_id"] for row in rows})
    num_clusters = len(cluster_ids)
    cluster_to_idx = {cid: idx for idx, cid in enumerate(cluster_ids)}
    cluster_of = torch.tensor(
        [cluster_to_idx[row["variant_cluster_id"]] for row in rows],
        dtype=torch.long,
    )

    centroids = torch.zeros((num_clusters, 256), dtype=torch.float32)
    cluster_primary = torch.zeros((num_clusters, num_syllables), dtype=torch.float32)
    cluster_uniform = torch.zeros((num_clusters, num_syllables), dtype=torch.float32)
    counts = torch.zeros((num_clusters,), dtype=torch.float32)

    cluster_real_keys: list[set[str]] = [set() for _ in range(num_clusters)]
    cluster_tags: list[set[str]] = [set() for _ in range(num_clusters)]
    key_to_clusters: dict[str, set[int]] = {}
    tag_to_clusters: dict[str, set[int]] = {}

    for i, row in enumerate(rows):
        c = int(cluster_of[i])
        centroids[c] += z_clean[i]

        readings = row["readings"]
        uniform_row = torch.zeros((num_syllables,), dtype=torch.float32)
        uniform_row[readings] = 1.0 / len(readings)

        primary = row.get("mandarin_primary_idx")
        primary_idx = int(primary) if primary is not None else -1
        if primary_idx >= 0:
            primary_row = torch.zeros((num_syllables,), dtype=torch.float32)
            primary_row[primary_idx] = 1.0
        else:
            primary_row = uniform_row

        cluster_primary[c] += primary_row
        cluster_uniform[c] += uniform_row
        counts[c] += 1.0

        fk = row.get("family_key")
        if isinstance(fk, str) and fk and not fk.startswith("none:"):
            cluster_real_keys[c].add(fk)
            key_to_clusters.setdefault(fk, set()).add(c)
        for tag in row.get("family_tags") or ():
            if isinstance(tag, str) and tag:
                cluster_tags[c].add(tag)
                tag_to_clusters.setdefault(tag, set()).add(c)

    centroids = F.normalize(centroids, dim=-1, eps=1e-8)
    cluster_primary = cluster_primary / counts.unsqueeze(-1).clamp_min(1.0)
    cluster_uniform = cluster_uniform / counts.unsqueeze(-1).clamp_min(1.0)

    lofo_excluded: list[list[int]] = []
    for c in range(num_clusters):
        excluded = {c}
        for fk in cluster_real_keys[c]:
            excluded.update(key_to_clusters[fk])
        for tag in cluster_tags[c]:
            excluded.update(tag_to_clusters[tag])
        lofo_excluded.append(sorted(excluded))

    return centroids, cluster_primary, cluster_uniform, cluster_of, lofo_excluded


def _compute_masked_retrieval(
    z: Tensor,
    centroids: Tensor,
    cluster_of: Tensor,
    lofo_excluded: list[list[int]],
    *,
    k_loco: int,
    k_lofo: int,
    device: torch.device,
    chunk_size: int = 512,
) -> dict[str, Tensor]:
    """Compute chunked LOCO and LOFO top-k similarities, indices and eligibility."""
    num_rows = z.shape[0]
    num_clusters = centroids.shape[0]
    centroids_dev = centroids.to(device)
    k_loco_eff = min(k_loco, num_clusters)
    k_lofo_eff = min(k_lofo, num_clusters)

    loco_top_sims = torch.empty((num_rows, k_loco_eff), dtype=torch.float32)
    loco_top_idx = torch.empty((num_rows, k_loco_eff), dtype=torch.int64)
    lofo_top_sims = torch.empty((num_rows, k_lofo_eff), dtype=torch.float32)
    lofo_top_idx = torch.empty((num_rows, k_lofo_eff), dtype=torch.int64)
    has_same_family_other_all = torch.zeros((num_rows,), dtype=torch.bool)
    eligible = torch.zeros((num_rows,), dtype=torch.bool)

    for start in range(0, num_rows, chunk_size):
        end = min(start + chunk_size, num_rows)
        b = end - start
        c_chunk = cluster_of[start:end]

        loco_mask = torch.zeros((b, num_clusters), dtype=torch.bool)
        loco_mask[torch.arange(b), c_chunk] = True
        lofo_mask = torch.zeros((b, num_clusters), dtype=torch.bool)
        for local_i, cluster_idx in enumerate(c_chunk.tolist()):
            lofo_mask[local_i, lofo_excluded[cluster_idx]] = True

        has_same_family_other = (~loco_mask & lofo_mask).any(dim=1)
        has_non_family = (~lofo_mask).any(dim=1)
        has_same_family_other_all[start:end] = has_same_family_other
        eligible[start:end] = has_same_family_other & has_non_family

        sims = z[start:end].to(device) @ centroids_dev.T
        loco_sims, loco_idx = torch.topk(sims.masked_fill(loco_mask.to(device), float("-inf")), k=k_loco_eff, dim=-1)
        lofo_sims, lofo_idx = torch.topk(sims.masked_fill(lofo_mask.to(device), float("-inf")), k=k_lofo_eff, dim=-1)

        loco_top_sims[start:end] = loco_sims.cpu()
        loco_top_idx[start:end] = loco_idx.cpu()
        lofo_top_sims[start:end] = lofo_sims.cpu()
        lofo_top_idx[start:end] = lofo_idx.cpu()

    return {
        "loco_top_sims": loco_top_sims,
        "loco_top_idx": loco_top_idx,
        "lofo_top_sims": lofo_top_sims,
        "lofo_top_idx": lofo_top_idx,
        "s_in": loco_top_sims[:, 0],
        "s_ood": lofo_top_sims[:, 0],
        "has_same_family_other": has_same_family_other_all,
        "eligible": eligible,
    }


def _aggregate_neighbour_probs(
    top_sims: Tensor,
    top_idx: Tensor,
    cluster_probs: Tensor,
    *,
    mem_temperature: float,
    device: torch.device,
    chunk_size: int = 256,
) -> Tensor:
    """Compute exemplar memory distributions in chunks, falling back to uniform if all masked."""
    num_rows = top_sims.shape[0]
    num_syllables = cluster_probs.shape[1]
    out = torch.empty((num_rows, num_syllables), dtype=torch.float32)
    probs_dev = cluster_probs.to(device)
    uniform_row = torch.full((1, num_syllables), 1.0 / num_syllables, dtype=torch.float32, device=device)

    for start in range(0, num_rows, chunk_size):
        end = min(start + chunk_size, num_rows)
        sims_c = top_sims[start:end].to(device)
        idx_c = top_idx[start:end].to(device)
        has_cand = torch.isfinite(sims_c[:, 0])
        safe_sims = torch.where(has_cand.unsqueeze(-1), sims_c, torch.zeros_like(sims_c))
        weights = F.softmax(mem_temperature * safe_sims, dim=-1)
        neighbour_probs = probs_dev[idx_c]
        p_mem = torch.einsum("bk,bks->bs", weights, neighbour_probs)
        if not bool(has_cand.all()):
            p_mem = torch.where(has_cand.unsqueeze(-1), p_mem, uniform_row)
        out[start:end] = p_mem.cpu()
    return out


def _score_reading_probs(
    probs: Tensor,
    targets: Tensor,
    *,
    device: torch.device,
    chunk_size: int = 2048,
) -> dict[str, float | int | None]:
    """Score one primary per row or a padded set of equally valid readings."""
    n = int(targets.shape[0])
    if n == 0:
        return {"n": 0, "top1_hits": 0, "top5_hits": 0, "top1": None, "top5": None, "nll": None}
    top1_hits = 0
    top5_hits = 0
    nll_sum = 0.0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        p_c = probs[start:end].to(device)
        t_c = targets[start:end].to(device)
        top5 = _topk(p_c, 5)
        if t_c.ndim == 1:
            t_c = t_c[:, None]
        hits = (top5[:, :, None] == t_c[:, None, :]).any(dim=2)
        hits &= p_c.gather(1, top5) > 0
        top1_hits += int(hits[:, 0].sum().item())
        top5_hits += int(hits.any(dim=1).sum().item())
        mass = p_c.gather(1, t_c.clamp_min(0)).masked_fill(t_c < 0, 0).sum(dim=1)
        nll_sum += float(-mass.clamp_min(1e-12).log().sum().item())
    return {
        "n": n,
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "top1": top1_hits / n,
        "top5": top5_hits / n,
        "nll": nll_sum / n,
    }


def _fit_step_a_exemplar(
    loco_top_sims: Tensor,
    loco_top_idx: Tensor,
    cluster_primary: Tensor,
    cluster_uniform: Tensor,
    targets: Tensor,
    step_a_mask: Tensor,
    *,
    num_clusters: int,
    device: torch.device,
) -> tuple[float, float, int]:
    """Grid-search (mem_temperature, beta, top_k) on clean LOCO retrieval."""
    # For varieties without primaries, every labelled glyph votes uniformly
    # over its attested readings. Only the scale and neighbourhood size vary.
    betas = BETA_GRID if targets.ndim == 1 else (1.0,)
    if num_clusters <= 1:
        return 25.0, 0.3 if targets.ndim == 1 else 1.0, 1
    if not bool(step_a_mask.any()):
        return 25.0, 0.3 if targets.ndim == 1 else 1.0, min(32, num_clusters - 1)

    sims_v = loco_top_sims[step_a_mask]
    idx_v = loco_top_idx[step_a_mask]
    targets_v = targets[step_a_mask]

    top_k_candidates = tuple(dict.fromkeys(min(k, max(1, num_clusters - 1)) for k in TOP_K_GRID))
    best_score: tuple[int, float] | None = None
    best_params = (25.0, 0.3, top_k_candidates[0])

    for k in top_k_candidates:
        sims_k = sims_v[:, :k]
        idx_k = idx_v[:, :k]
        for mem_temp in MEM_TEMPERATURE_GRID:
            p_unif = _aggregate_neighbour_probs(
                sims_k, idx_k, cluster_uniform, mem_temperature=mem_temp, device=device,
            )
            p_prim = _aggregate_neighbour_probs(
                sims_k, idx_k, cluster_primary, mem_temperature=mem_temp, device=device,
            ) if targets.ndim == 1 else p_unif
            for beta in betas:
                p_mem = (1.0 - beta) * p_prim + beta * p_unif
                metrics = _score_reading_probs(p_mem, targets_v, device=device)
                score = (int(metrics["top5_hits"]), -float(metrics["nll"]))
                if best_score is None or score > best_score:
                    best_score = score
                    best_params = (float(mem_temp), float(beta), int(k))
    return best_params


def _fit_step_b_gate(
    s_in: Tensor,
    s_ood: Tensor,
    eligible: Tensor,
) -> tuple[float, float, dict[str, Any]]:
    """Fit (gate_threshold, gate_slope) from LOCO vs LOFO max-cosine separation."""
    eligible_count = int(eligible.sum().item())
    quantiles_doc: dict[str, Any] = {"eligible_rows": eligible_count, "s_in": None, "s_ood": None}
    if eligible_count > 0:
        s_in_el = s_in[eligible].float()
        s_ood_el = s_ood[eligible].float()
        probs = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], dtype=torch.float32)
        names = ("min", "p10", "p25", "p50", "p75", "p90", "max")
        quantiles_doc["s_in"] = {
            name: float(val) for name, val in zip(names, torch.quantile(s_in_el, probs).tolist())
        }
        quantiles_doc["s_ood"] = {
            name: float(val) for name, val in zip(names, torch.quantile(s_ood_el, probs).tolist())
        }

    if eligible_count < 4:
        return 0.65, 15.0, quantiles_doc

    s_in_el = s_in[eligible].float()
    s_ood_el = s_ood[eligible].float()
    gate_threshold = float((0.5 * (s_in_el.median() + s_ood_el.median())).item())
    scores = torch.cat((s_in_el, s_ood_el), dim=0)
    labels = torch.cat((torch.ones_like(s_in_el), torch.zeros_like(s_ood_el)), dim=0)

    raw_slope = torch.tensor(15.0, dtype=torch.float32, requires_grad=True)
    optimiser = torch.optim.Adam([raw_slope], lr=0.5)
    for _ in range(100):
        optimiser.zero_grad()
        loss = F.binary_cross_entropy_with_logits(raw_slope * (scores - gate_threshold), labels)
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            raw_slope.clamp_(5.0, 40.0)
    gate_slope = float(raw_slope.clamp(5.0, 40.0).item())
    return gate_threshold, gate_slope, quantiles_doc


def _mean_prob_entropy(probs: Tensor) -> float:
    """Return mean Shannon entropy in nats across rows of a probability matrix."""
    p = probs.float()
    return float(-(p * p.clamp_min(1e-30).log()).sum(dim=-1).mean().item())


def _head_entropy(logits: Tensor, temp: float) -> float:
    """Return mean Shannon entropy in nats of ``softmax(logits / temp)``."""
    log_p = F.log_softmax(logits.float() / temp, dim=-1)
    return float(-(log_p.exp() * log_p).sum(dim=-1).mean().item())


def _fit_head_temperature_entropy_match(
    logits: Tensor,
    target_entropy: float,
    *,
    min_temp: float = 1.0,
    max_temp: float = 10.0,
    steps: int = 40,
) -> float:
    """Find temperature in ``[min_temp, max_temp]`` matching mean head entropy to *target_entropy*."""
    if _head_entropy(logits, min_temp) >= target_entropy:
        return float(min_temp)
    if _head_entropy(logits, max_temp) <= target_entropy:
        return float(max_temp)
    low, high = float(min_temp), float(max_temp)
    for _ in range(steps):
        mid = 0.5 * (low + high)
        if _head_entropy(logits, mid) < target_entropy:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _combine_probs(
    p_head: Tensor,
    p_mem: Tensor,
    s_max: Tensor,
    *,
    gate_threshold: float,
    gate_slope: float,
    alpha_min: float,
    alpha_max: float,
) -> tuple[Tensor, Tensor]:
    """Mix parametric head probabilities with exemplar memory probabilities."""
    has_cand = torch.isfinite(s_max)
    gate = torch.where(
        has_cand,
        torch.sigmoid(gate_slope * (s_max - gate_threshold)),
        torch.zeros_like(s_max),
    )
    alpha = (alpha_min + (alpha_max - alpha_min) * gate).unsqueeze(-1)
    p_comb = (1.0 - alpha) * p_head + alpha * p_mem
    p_comb = p_comb / p_comb.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return p_comb, alpha.squeeze(-1)


def _evaluate_summary_block(
    *,
    logits: Tensor,
    p_mem_loco: Tensor,
    p_mem_lofo: Tensor,
    s_in: Tensor,
    s_ood: Tensor,
    targets: Tensor,
    valid: Tensor,
    cal_mask: Tensor,
    target_loco_entropy_nats: float,
    hyperparams: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Compute before (alpha=0) and after LOCO/LOFO metrics on clean training rows."""
    p_raw = F.softmax(logits, dim=-1)
    p_cal = F.softmax(logits / max(hyperparams["head_temperature"], 1e-4), dim=-1)
    p_comb_loco, alpha_loco = _combine_probs(
        p_cal,
        p_mem_loco,
        s_in,
        gate_threshold=hyperparams["gate_threshold"],
        gate_slope=hyperparams["gate_slope"],
        alpha_min=hyperparams["alpha_min"],
        alpha_max=hyperparams["alpha_max"],
    )
    p_comb_lofo, alpha_lofo = _combine_probs(
        p_cal,
        p_mem_lofo,
        s_ood,
        gate_threshold=hyperparams["gate_threshold"],
        gate_slope=hyperparams["gate_slope"],
        alpha_min=hyperparams["alpha_min"],
        alpha_max=hyperparams["alpha_max"],
    )

    def _clean_metrics(probs: Tensor, alpha_vec: Tensor | None = None) -> dict[str, Any]:
        scored = _score_reading_probs(probs[valid], targets[valid], device=device)
        prefix = "primary" if targets.ndim == 1 else "any_attested"
        out: dict[str, Any] = {
            f"{prefix}_n": scored["n"],
            f"{prefix}_top1": scored["top1"],
            f"{prefix}_top5": scored["top5"],
            "primary_nll" if targets.ndim == 1 else "set_nll": scored["nll"],
        }
        if alpha_vec is not None:
            out["mean_alpha"] = float(alpha_vec[valid].mean().item()) if bool(valid.any()) else None
        return out

    return {
        "before_raw": _clean_metrics(p_raw),
        "before_calibrated": _clean_metrics(p_cal),
        "loco_after": _clean_metrics(p_comb_loco, alpha_loco),
        "lofo_after": _clean_metrics(p_comb_lofo, alpha_lofo),
        "target_loco_entropy_nats": float(target_loco_entropy_nats),
        "calibrated_head_entropy_nats": _head_entropy(logits[cal_mask], hyperparams["head_temperature"]),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not (0.0 <= args.alpha_min <= args.alpha_max <= 1.0):
        raise ValueError("alpha_min and alpha_max must satisfy 0.0 <= alpha_min <= alpha_max <= 1.0")

    seed_everything(args.seed)
    device = resolve_device(None if args.device == "auto" else args.device)
    configure_cuda_fast_paths(device)
    args.out_dir = default_output_dir(args.out_dir)

    parent_sha = sha256_file(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model_state" not in state:
        raise ValueError("checkpoint is missing model_state")

    labelled_rows, inventories, semantic_vocab, split_sha256, cache = _load_train_context(
        state=state,
        data_dir=args.data_dir,
        sdf_cache=args.sdf_cache,
        split_manifest=args.split_manifest,
        variety=args.variety,
    )

    config = dict(state["config"])
    model_args = argparse.Namespace(
        model=config["model"],
        grad_checkpoint=False,
        supervision=config.get("supervision", "reading-only"),
        mandarin_embedding=config.get("mandarin_embedding", "learned"),
        max_temperature=config.get("max_temperature", 50.0),
        post_pool_mlp=config.get("post_pool_mlp", False),
    )
    base_model = _model(model_args, inventories, len(semantic_vocab)).to(device)
    if device.type == "cuda":
        base_model = base_model.to(memory_format=torch.channels_last)
    base_model.load_state_dict(state["model_state"], strict=True)
    base_model.eval()

    num_syllables = len(inventories[args.variety].syllables)
    if args.variety == "mandarin":
        targets = torch.tensor([
            int(r["mandarin_primary_idx"]) if r.get("mandarin_primary_idx") is not None else -1
            for r in labelled_rows
        ], dtype=torch.long)
        valid = targets >= 0
    else:
        targets = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(r["readings"], dtype=torch.long) for r in labelled_rows],
            batch_first=True, padding_value=-1,
        )
        valid = (targets >= 0).any(dim=1)

    profiler = PeakMemoryProfiler(device).start()

    # 1. Clean training pass.
    z_clean, logits_clean = _extract_pass(
        base_model,
        labelled_rows,
        cache,
        variety=args.variety,
        device=device,
        batch_size=args.batch_size,
        profiler=profiler,
    )

    # 2. Cluster bank and 3. LOCO/LOFO exclusion masks.
    centroids, cluster_primary, cluster_uniform, cluster_of, lofo_excluded = _build_cluster_bank(
        labelled_rows, z_clean, num_syllables,
    )
    num_clusters = centroids.shape[0]
    k_max = min(max(TOP_K_GRID), max(1, num_clusters))
    clean_retrieval = _compute_masked_retrieval(
        z_clean,
        centroids,
        cluster_of,
        lofo_excluded,
        k_loco=k_max,
        k_lofo=k_max,
        device=device,
    )

    # 4. Step A: fit (mem_temperature, beta, top_k) on in-family-supported LOCO rows.
    in_family_valid = valid & clean_retrieval["has_same_family_other"]
    step_a_mask = in_family_valid if int(in_family_valid.sum().item()) >= 4 else valid
    mem_temperature, beta, top_k = _fit_step_a_exemplar(
        clean_retrieval["loco_top_sims"],
        clean_retrieval["loco_top_idx"],
        cluster_primary,
        cluster_uniform,
        targets,
        step_a_mask,
        num_clusters=num_clusters,
        device=device,
    )
    cluster_probs = (1.0 - beta) * cluster_primary + beta * cluster_uniform

    # 5. Step B: Bayesian posterior gate from LOCO vs LOFO max-cosine separation.
    gate_threshold, gate_slope, similarity_quantiles = _fit_step_b_gate(
        clean_retrieval["s_in"],
        clean_retrieval["s_ood"],
        clean_retrieval["eligible"],
    )
    alpha_min = float(args.alpha_min)
    alpha_max = float(args.alpha_max)

    # 6. Step C: memorisation-free temperature calibration by LOCO entropy matching.
    p_mem_loco = _aggregate_neighbour_probs(
        clean_retrieval["loco_top_sims"][:, :top_k],
        clean_retrieval["loco_top_idx"][:, :top_k],
        cluster_probs,
        mem_temperature=mem_temperature,
        device=device,
    )
    p_mem_lofo = _aggregate_neighbour_probs(
        clean_retrieval["lofo_top_sims"][:, :top_k],
        clean_retrieval["lofo_top_idx"][:, :top_k],
        cluster_probs,
        mem_temperature=mem_temperature,
        device=device,
    )
    cal_mask = step_a_mask if int(step_a_mask.sum().item()) >= 1 else torch.ones(len(logits_clean), dtype=torch.bool)
    target_loco_entropy_nats = _mean_prob_entropy(p_mem_loco[cal_mask])
    head_temperature = _fit_head_temperature_entropy_match(
        logits_clean[cal_mask].to(device),
        target_loco_entropy_nats,
    )

    fitted_hyperparameters = {
        "variety": args.variety,
        "num_clusters": int(num_clusters),
        "num_syllables": int(num_syllables),
        "head_temperature": float(head_temperature),
        "mem_temperature": float(mem_temperature),
        "beta": float(beta),
        "top_k": int(top_k),
        "gate_threshold": float(gate_threshold),
        "gate_slope": float(gate_slope),
        "alpha_min": alpha_min,
        "alpha_max": alpha_max,
    }

    clean_summary = _evaluate_summary_block(
        logits=logits_clean,
        p_mem_loco=p_mem_loco,
        p_mem_lofo=p_mem_lofo,
        s_in=clean_retrieval["s_in"],
        s_ood=clean_retrieval["s_ood"],
        targets=targets,
        valid=valid,
        cal_mask=cal_mask,
        target_loco_entropy_nats=target_loco_entropy_nats,
        hyperparams=fitted_hyperparameters,
        device=device,
    )

    # 7. Package ExemplarAugmentedReader checkpoint and summary.
    exemplar_model = ExemplarAugmentedReader(
        base_model,
        num_clusters=num_clusters,
        num_syllables=num_syllables,
        variety=args.variety,
    ).to(device)
    with torch.no_grad():
        exemplar_model.exemplar_centroids.copy_(centroids.to(device))
        exemplar_model.exemplar_probs.copy_(cluster_probs.to(device))
        exemplar_model.head_temperature.fill_(head_temperature)
        exemplar_model.mem_temperature.fill_(mem_temperature)
        exemplar_model.gate_threshold.fill_(gate_threshold)
        exemplar_model.gate_slope.fill_(gate_slope)
        exemplar_model.alpha_min.fill_(alpha_min)
        exemplar_model.alpha_max.fill_(alpha_max)
        exemplar_model.top_k.fill_(top_k)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "exemplar_checkpoint.pt"
    summary_path = args.out_dir / "fit_summary.json"

    updated_config = dict(config)
    updated_config["exemplar"] = {
        "variety": args.variety,
        "num_clusters": int(num_clusters),
        "parent_checkpoint_sha256": parent_sha,
    }
    saved_inventories = {
        name: {
            "syllables": spec.syllables,
            "feature_names": spec.feature_names,
            "feature_cardinalities": spec.feature_cardinalities,
            "feature_table": spec.feature_table.cpu(),
        }
        for name, spec in inventories.items()
    }
    checkpoint_payload = {
        "model_state": {k: v.cpu() for k, v in exemplar_model.state_dict().items()},
        "config": updated_config,
        "inventories": saved_inventories,
        "split_sha256": split_sha256,
        "seed": args.seed,
        "semantic_vocab": semantic_vocab,
        "fitted_hyperparameters": fitted_hyperparameters,
    }
    torch.save(checkpoint_payload, checkpoint_path)

    profile = profiler.stop()
    summary = {
        "checkpoint": str(args.checkpoint),
        "parent_checkpoint_sha256": parent_sha,
        "exemplar_checkpoint": str(checkpoint_path),
        "split_sha256": split_sha256,
        "variety": args.variety,
        "device": str(device),
        "seed": args.seed,
        "train_rows_labelled": len(labelled_rows),
        "train_rows_primary_valid": int(valid.sum().item()) if args.variety == "mandarin" else 0,
        "fit_metric": "primary_top5" if args.variety == "mandarin" else "any_attested_top5",
        "num_clusters": int(num_clusters),
        "num_syllables": int(num_syllables),
        "fitted_hyperparameters": fitted_hyperparameters,
        "similarity_quantiles": similarity_quantiles,
        "metrics": {"clean": clean_summary},
        "profiler": profile,
        "elapsed_seconds": profile["elapsed_seconds"],
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = _parser().parse_args()
    summary = run(args)
    print(
        json.dumps(
            {
                "exemplar_checkpoint": summary["exemplar_checkpoint"],
                "fit_summary": str(Path(summary["exemplar_checkpoint"]).with_name("fit_summary.json")),
                "fitted_hyperparameters": summary["fitted_hyperparameters"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
