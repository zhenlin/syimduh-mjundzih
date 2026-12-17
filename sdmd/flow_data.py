"""Unaugmented G0 glyphs and rough layouts for rectified flow."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import Tensor

from sdmd.glyph.cache import SDFCacheReader
from sdmd.ids.parser import annotate_roles, load_ids
from sdmd.phonology.inventory import load_inventory
from sdmd.phonology.script import (
    SCRIPT_SIMPLIFIED_ONLY,
    SCRIPT_TRADITIONAL_VALID,
    classify_codepoints,
    load_unihan,
)
from sdmd.phonology.strokes import (
    MAX_STROKE_COUNT,
    NUM_STROKE_TOKENS,
    stroke_count_to_bucket,
)
from sdmd.types import CHISE_IDS_PATH


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cache_indices(cache: SDFCacheReader, rows: list[dict]) -> Tensor:
    if cache.shape[1:] != (1, 128, 128) or cache.array.dtype != np.float16:
        raise ValueError("expected a 128×128 float16 SDF cache")
    cps = cache.metadata["codepoints"]
    if len(set(cps)) != len(cps):
        raise ValueError("duplicate codepoints in SDF cache")
    for row in rows:
        i = row["glyph_cache_idx"]
        if not 0 <= i < len(cps) or cps[i] != row["codepoint"]:
            raise ValueError(f"SDF cache alignment mismatch for U+{row['codepoint']:04X}")
    return torch.tensor([r["glyph_cache_idx"] for r in rows], dtype=torch.long)


def _read_pairs(path: Path, split_sha256: str, *, training: bool):
    with np.load(path, allow_pickle=False) as pairs:
        required = {"split_sha256", "pair_ids", "layout_sdf"}
        if training:
            required.add("codepoints")
        if missing := required.difference(pairs.files):
            raise ValueError(f"missing pair fields: {sorted(missing)}")
        if pairs["split_sha256"].item() != split_sha256:
            raise ValueError("layout pairs belong to a different split")
        ids, layout = pairs["pair_ids"], pairs["layout_sdf"]
        if ids.ndim != 1 or ids.dtype.kind != "U" or not ids.size:
            raise ValueError("pair_ids must be a non-empty vector of strings")
        names = ids.tolist()
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("expected unique non-empty pair IDs")
        if layout.shape != (len(names), 1, 128, 128) or layout.dtype.kind != "f":
            raise ValueError("expected floating layout_sdf of shape (N,1,128,128)")
        if not (-1 <= layout.min() and layout.max() <= 1):
            raise ValueError("layout_sdf values must be finite and in [-1, 1]")
        targets = []
        if training:
            cps = pairs["codepoints"]
            if cps.shape != ids.shape or cps.dtype.kind not in "iu":
                raise ValueError("expected one integer target codepoint per layout")
            targets = cps.tolist()
    return names, torch.from_numpy(layout.astype(np.float32, copy=False)), targets


def load_layouts(path: Path, split_sha256: str) -> tuple[list[str], Tensor]:
    """Inference layouts may be inventions with no target codepoint."""
    names, layouts, _ = _read_pairs(path, split_sha256, training=False)
    return names, layouts


def load_glyphs(data_dir: Path, sdf_cache: Path, *, split_sha256: str,
                codepoints: list[int] | None = None, exclude: Sequence[int] = (),
                count: int = 64, seed: int = 20261212,
                files_sha256: Mapping[str, str] | None = None) -> tuple[list[int], Tensor]:
    """Read explicit morph endpoints or sample one validation glyph per unseen cluster."""
    path = data_dir / "characters_v2.parquet"
    if sha256_file(path) != split_sha256:
        raise ValueError("glyph table belongs to a different split")
    columns = ["codepoint", "variant_cluster_id", "glyph_cache_idx", "split"]
    rows = pq.read_table(path, columns=columns).to_pylist()
    by_cp = {row["codepoint"]: row for row in rows}
    seen = {by_cp[cp]["variant_cluster_id"] for cp in exclude}
    if codepoints is None:
        if count < 1:
            raise ValueError("count must be positive")
        candidates = [r for r in rows if r["split"] in {"val_in", "val_ood", "val_untagged"}]
        np.random.default_rng(seed).shuffle(candidates)
        codepoints = []
        for row in candidates:
            if row["variant_cluster_id"] not in seen:
                seen.add(row["variant_cluster_id"])
                codepoints.append(row["codepoint"])
                if len(codepoints) == count:
                    break
        if len(codepoints) != count:
            raise ValueError(f"only {len(codepoints)} unseen validation clusters available")
    elif any(cp not in by_cp or by_cp[cp]["variant_cluster_id"] in seen for cp in codepoints):
        raise ValueError("unknown or excluded morph endpoint")
    cache = SDFCacheReader(sdf_cache)
    if files_sha256 is not None:
        for source in (cache.data_path, cache.metadata_path):
            if files_sha256.get(source.name) != sha256_file(source):
                raise ValueError(f"{source.name} differs from the training cache")
    indices = _cache_indices(cache, [by_cp[cp] for cp in codepoints])
    return codepoints, torch.from_numpy(cache.array[indices.numpy()]).float()


class FlowDataset:
    """Index targets by the frozen table, even when pair order differs from cache order."""

    def __init__(self, data_dir: Path, sdf_cache: Path, *, mode: str,
                 pairs: Path | None = None, split_manifest: Path | None = None,
                 ids_path: Path = CHISE_IDS_PATH, script_mode: str = "none",
                 stroke_mode: str = "none",
                 unihan_path: Path = Path("data/unihan.p")):
        if mode not in {"unconditional", "conditional", "layout_refiner"}:
            raise ValueError(f"unknown generator mode {mode!r}")
        if (mode == "layout_refiner") != (pairs is not None):
            raise ValueError("supply --pairs exactly for layout_refiner mode")
        if script_mode not in {"none", "condition", "filter-traditional"}:
            raise ValueError(f"unknown script_mode {script_mode!r}")
        if stroke_mode not in {"none", "condition"}:
            raise ValueError(f"unknown stroke_mode {stroke_mode!r}")
        table = data_dir / "characters_v2.parquet"
        self.cache = SDFCacheReader(sdf_cache)
        self._pinned = None
        inventories = {key: data_dir / f"inventory_{key}.parquet"
                       for key in ("mandarin", "middle_chinese")}
        heldout = data_dir / "heldout_syllables_mandarin.txt"
        sources = [table, self.cache.data_path, self.cache.metadata_path, *inventories.values(), heldout]
        if script_mode != "none":
            sources.append(Path(unihan_path))
        hashes = {p.name: sha256_file(p) for p in sources}
        self.split_sha256 = hashes[table.name]
        if split_manifest is not None:
            manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
            if manifest["split_sha256"] != self.split_sha256:
                raise ValueError("training table does not match the frozen split")
            expected = {Path(p).name: h for p, h in manifest["files_sha256"].items()}
            for name, digest in hashes.items():
                if expected.get(name) != digest:
                    raise ValueError(f"{name} does not match the frozen manifest")

        self.inventories = {k: load_inventory(p) for k, p in inventories.items()}
        if any(k != v.variety for k, v in self.inventories.items()):
            raise ValueError("incorrect inventory variety")
        mandarin = self.inventories["mandarin"].syllables
        self.heldout_syllables = tuple(mandarin.index(s) for s in heldout.read_text(encoding="utf-8").split())
        columns = ["codepoint", "glyph_cache_idx"]
        if mode == "conditional":
            columns.extend(["mandarin_primary_idx", "mc_syll_idxs", "radical_idx"])
        if stroke_mode == "condition":
            columns.append("total_strokes")
        if pairs is not None:
            columns.extend(["mmah_type", "mmah_semantic", "mmah_phonetic"])
        rows = pq.read_table(table, columns=columns, filters=[("split", "=", "train")]).to_pylist()
        self.population = {"split": "train", "files_sha256": hashes}
        self._conditions = {}
        if pairs is not None:
            ids, layouts, targets = _read_pairs(pairs, self.split_sha256, training=True)
            # Raw etymology fields alone do not establish the two component roles.
            by_cp = {r["codepoint"]: r for r in rows}
            roles = {cp: {k: r["mmah_" + k] for k in ("type", "semantic", "phonetic")}
                     for cp, r in by_cp.items()}
            self.population["ids_sha256"] = sha256_file(ids_path)
            annotated = annotate_roles(load_ids(ids_path), roles)
            renderable = set(self.cache.metadata["codepoints"])
            eligible = {cp for cp, role in annotated.items() if role.semantic_component in renderable
                        and role.phonetic_component in renderable}
            if any(cp not in eligible for cp in targets):
                raise ValueError("every refiner target must be an annotated training glyph")
            rows = [by_cp[cp] for cp in targets]
            self._conditions["layout_sdf"] = layouts
            self.population.update(pair_ids=ids, pairs_sha256=sha256_file(pairs))
        script_tags: list[int] | None = None
        if script_mode != "none":
            unihan = load_unihan(unihan_path)
            raw_tags = classify_codepoints(unihan, (r["codepoint"] for r in rows))
            n_trad = sum(tag == SCRIPT_TRADITIONAL_VALID for tag in raw_tags)
            n_simp = sum(tag == SCRIPT_SIMPLIFIED_ONLY for tag in raw_tags)
            self.population["script_mode"] = script_mode
            self.population["script_counts"] = {
                "traditional_valid": n_trad,
                "simplified_only": n_simp,
            }
            if script_mode == "filter-traditional":
                keep_indices = [i for i, tag in enumerate(raw_tags) if tag == SCRIPT_TRADITIONAL_VALID]
                rows = [rows[i] for i in keep_indices]
                if "layout_sdf" in self._conditions:
                    self._conditions["layout_sdf"] = self._conditions["layout_sdf"][keep_indices]
                if "pair_ids" in self.population:
                    self.population["pair_ids"] = [self.population["pair_ids"][i] for i in keep_indices]
            else:
                script_tags = raw_tags
        if not rows:
            raise ValueError("empty flow training population")
        self.population["codepoints"] = [r["codepoint"] for r in rows]
        self._indices = _cache_indices(self.cache, rows)
        if mode == "conditional":
            n_mc = len(self.inventories["middle_chinese"].syllables)
            for row in rows:
                if (not -1 <= row["mandarin_primary_idx"] < len(mandarin)
                        or not -1 <= row["radical_idx"] < 214
                        or any(not 0 <= i < n_mc for i in row["mc_syll_idxs"])):
                    raise ValueError("conditioning label outside inventory")
            mc = [torch.tensor(r["mc_syll_idxs"] or [-1]) for r in rows]
            self._conditions = {
                "mandarin_primary": torch.tensor([r["mandarin_primary_idx"] for r in rows]),
                "radical_idx": torch.tensor([r["radical_idx"] for r in rows]),
                "mc_targets": torch.nn.utils.rnn.pad_sequence(mc, batch_first=True, padding_value=-1),
            }
        if script_tags is not None:
            self._conditions["script_tag"] = torch.tensor(script_tags, dtype=torch.long)
        if stroke_mode == "condition":
            buckets = [stroke_count_to_bucket(row["total_strokes"]) for row in rows]
            self._conditions["stroke_bucket"] = torch.tensor(buckets, dtype=torch.long)
            all_histogram = torch.bincount(
                self._conditions["stroke_bucket"], minlength=NUM_STROKE_TOKENS
            ).tolist()
            if script_tags is None:
                # No tags, or the population is already Traditional-only.
                traditional_histogram = all_histogram[:MAX_STROKE_COUNT]
            else:
                traditional = self._conditions["script_tag"] == SCRIPT_TRADITIONAL_VALID
                traditional_histogram = torch.bincount(
                    self._conditions["stroke_bucket"][traditional], minlength=NUM_STROKE_TOKENS
                )[:MAX_STROKE_COUNT].tolist()
            self.population.update(
                stroke_mode="condition",
                stroke_histogram_all=all_histogram,
                stroke_histogram_traditional=traditional_histogram,
            )

    def __len__(self) -> int:
        return len(self._indices)

    def batch(self, indices: list[int], device: torch.device) -> tuple[Tensor, dict[str, Tensor]]:
        selection = torch.tensor(indices, dtype=torch.long)
        cache_rows = self._indices.index_select(0, selection)
        if device.type == "cuda":
            if self._pinned is None:
                self._pinned = self.cache.as_pinned_tensor()
            host = torch.empty((len(indices), 1, 128, 128), dtype=torch.float16, pin_memory=True)
            torch.index_select(self._pinned, 0, cache_rows, out=host)
        else:
            host = torch.from_numpy(self.cache.array[cache_rows.numpy()])
        x1 = host.to(device, non_blocking=True).float()
        conditions = {key: value.index_select(0, selection).to(device, non_blocking=True)
                      for key, value in self._conditions.items()}
        if "layout_sdf" in conditions:
            conditions["layout_mask"] = torch.ones_like(x1)
        return x1, conditions
