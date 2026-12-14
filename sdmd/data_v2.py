"""Deterministic, index-based batches for the v2 glyph reader."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Iterator, Sequence
from weakref import WeakValueDictionary

import numpy as np
import torch
import torch.nn.functional as F

from sdmd.glyph.cache import SDFCacheReader
from sdmd.model.device import resolve_device
from sdmd.phonology.inventory import load_inventory
from sdmd.types import GlyphBatch, SPLIT_NAMES


_PINNED: WeakValueDictionary[tuple, torch.Tensor] = WeakValueDictionary()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _list(value) -> list[int]:
    return [int(item) for item in (value or [])]


def normalise_component_scale(value: float | tuple[float, float] | list[float]) -> float | tuple[float, float]:
    """Validate component centre-shift limits and canonicalise equal axis limits."""
    if isinstance(value, bool):
        raise ValueError("component_scale_px must be a finite scalar or pair in [0, 16]")
    if isinstance(value, (int, float)):
        values = (value,)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        values = tuple(value)
    else:
        raise ValueError("component_scale_px must be a finite scalar or pair in [0, 16]")
    if any(isinstance(item, bool) or not isinstance(item, (int, float))
           or not math.isfinite(item) or not 0 <= item <= 16 for item in values):
        raise ValueError("component_scale_px must be a finite scalar or pair in [0, 16]")
    limits = tuple(float(item) for item in values)
    if len(limits) == 1:
        return limits[0]
    return limits[0] if limits[0] == limits[1] else limits


def _component_grid(grid: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Warp normalised grid coordinates around one shifted split per axis."""
    if grid.ndim != 4 or grid.shape[-1] != 2 or offsets.shape != (grid.shape[0], 2):
        raise ValueError("grid must be [B,H,W,2] and offsets must be [B,2]")
    offset = offsets[:, None, None, :]
    mapped = torch.where(grid < offset, (grid - offset) / (1 + offset),
                         (grid - offset) / (1 - offset))
    return torch.where(grid.abs() <= 1, mapped, grid)


def _inverse_squeeze_grid(
    grid: torch.Tensor, widths: torch.Tensor, anchors: torch.Tensor, active: torch.Tensor,
) -> torch.Tensor:
    """Apply an inverse horizontal squeeze around each glyph's fixed x anchor."""
    batch = grid.shape[0]
    if (grid.ndim != 4 or grid.shape[-1] != 2 or widths.shape != (batch,)
            or anchors.shape != (batch,) or active.shape != (batch,)):
        raise ValueError("expected grid [B,H,W,2] and per-glyph width, anchor and active vectors")
    widths = widths[:, None, None]
    anchors = anchors[:, None, None]
    squeezed_x = anchors + (grid[..., 0] - anchors) / widths
    x = torch.where(active[:, None, None], squeezed_x, grid[..., 0])
    return torch.stack((x, grid[..., 1]), dim=-1)


class GlyphBatchIterator:
    """Load the split table and yield deterministic, optionally augmented batches."""

    def __init__(self, *, data_dir: Path = Path("data/processed"),
                 sdf_cache: Path = Path("data/cache/sdf_128_shs_tc_regular"),
                 split: str = "train", languages: Sequence[str] = ("mandarin",),
                 batch_size: int = 256, device: str | torch.device = "cpu",
                 seed: int = 20261212, supervision: str = "reading-only",
                 localisation: bool = True, augment=None,
                 component_scale_px: float | tuple[float, float] | list[float] = 0.0,
                 glyph_squeeze: bool = False):
        import pyarrow.parquet as pq

        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split {split!r}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if supervision not in {"reading-only", "structured"}:
            raise ValueError("supervision must be 'reading-only' or 'structured'")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an integer")
        component_scale_px = normalise_component_scale(component_scale_px)
        if not isinstance(glyph_squeeze, bool):
            raise ValueError("glyph_squeeze must be a bool")
        self.data_dir, self.sdf_cache, self.split = Path(data_dir), Path(sdf_cache), split
        self.batch_size, self.seed = batch_size, seed
        self.component_scale_px = component_scale_px
        self.glyph_squeeze = glyph_squeeze
        limits = (component_scale_px, component_scale_px) if isinstance(component_scale_px, float) else component_scale_px
        self._component_scale_axes = torch.tensor(limits, dtype=torch.float32) / 64
        self.device = resolve_device(device)
        self.supervision, self.localisation = supervision, bool(localisation)
        self.augment = (split == "train") if augment is None else bool(augment)
        if split != "train":
            self.augment = False

        table_path = self.data_dir / "characters_v2.parquet"
        self.split_sha256 = _sha256(table_path)
        columns = ["codepoint", "glyph_cache_idx", "split", "mandarin_syll_idxs",
                   "mandarin_primary_idx", "cantonese_syll_idxs", "mc_syll_idxs"]
        if supervision == "structured":
            columns.extend(("radical_idx", "total_strokes", "mmah_semantic"))
        table = pq.read_table(table_path, columns=columns, filters=[("split", "in", ["train", split])])
        self.records = table.to_pylist()
        cps = [int(row["codepoint"]) for row in self.records]
        cache = SDFCacheReader(self.sdf_cache)
        cache_cps = [int(cp) for cp in cache.metadata["codepoints"]]
        if len(cps) != len(set(cps)) or len(cache_cps) != len(set(cache_cps)):
            raise ValueError("character codepoints must be unique")
        cache_index = {cp: i for i, cp in enumerate(cache_cps)}
        for row in self.records:
            cp, idx = int(row["codepoint"]), int(row["glyph_cache_idx"])
            if cp not in cache_index or cache_index[cp] != idx:
                raise ValueError(f"SDF cache alignment mismatch for U+{cp:04X}")
        if any(int(row["glyph_cache_idx"]) < 0 or int(row["glyph_cache_idx"]) >= len(cache) for row in self.records):
            raise ValueError("glyph_cache_idx outside the SDF cache")
        self.cache_reader = cache
        if self.device.type == "cuda":
            stat = cache.data_path.stat()
            key = (cache.data_path.resolve(), stat.st_ino, stat.st_mtime_ns)
            self._cache_tensor = _PINNED.get(key)
            if self._cache_tensor is None:
                self._cache_tensor = cache.as_pinned_tensor()
                _PINNED[key] = self._cache_tensor
        else:
            self._cache_tensor = None

        self.inventories = {}
        for language in languages:
            if language not in {"mandarin", "cantonese", "middle_chinese"}:
                raise ValueError(f"unknown language {language!r}")
            path = self.data_dir / f"inventory_{language}.parquet"
            self.inventories[language] = load_inventory(path)
        self._inventory_sizes = {name: len(spec.syllables) for name, spec in self.inventories.items()}
        self.rows = [row for row in self.records if row["split"] == split]
        self._validate_labels()
        train = [row for row in self.records if row["split"] == "train"]
        counts = Counter(row["mmah_semantic"] for row in train if row.get("mmah_semantic"))
        self.semantic_vocab = {token: i for i, token in enumerate(sorted(k for k, n in counts.items() if n >= 5))}
        self.num_semantics = len(self.semantic_vocab)
        self.loc_targets = self.loc_mask_table = None
        loc_file = "loc_targets.npz" if split == "train" else f"loc_targets_{split}.npz"
        loc_path = self.data_dir / loc_file
        if supervision == "structured" and localisation and (split == "train" or loc_path.exists()):
            if not loc_path.exists():
                raise FileNotFoundError(f"structured training with localisation requires {loc_path}; disable localisation explicitly to proceed")
            with np.load(loc_path, allow_pickle=False) as data:
                required = {"codepoints", "targets", "mask", "split_sha256"}
                if not required <= set(data.files):
                    raise ValueError(f"{loc_file} is missing required arrays")
                loc_cps = data["codepoints"]
                targets, masks = data["targets"], data["mask"]
                loc_hash = data["split_sha256"].item()
                if isinstance(loc_hash, bytes):
                    loc_hash = loc_hash.decode("ascii")
                if loc_hash != self.split_sha256:
                    raise ValueError("localisation split hash does not match character table")
                if targets.shape != (len(loc_cps), 2, 16, 16) or masks.shape != (len(loc_cps), 2):
                    raise ValueError("invalid localisation target shapes")
                if not np.isfinite(targets).all() or (targets < 0).any() or (targets > 1).any():
                    raise ValueError("localisation targets must be probabilities")
                if len(set(map(int, loc_cps))) != len(loc_cps):
                    raise ValueError("localisation codepoints must be unique")
                split_cps = {int(row["codepoint"]) for row in self.rows}
                if not set(map(int, loc_cps)) <= split_cps:
                    raise ValueError(f"{loc_file} includes codepoints outside {split}")
                self.loc_targets = {int(cp): np.asarray(targets[i], dtype=np.float32) for i, cp in enumerate(loc_cps)}
                self.loc_mask_table = {int(cp): np.asarray(masks[i], dtype=np.bool_) for i, cp in enumerate(loc_cps)}

    def _validate_labels(self) -> None:
        for row in self.records:
            for lang, field in (("mandarin", "mandarin_syll_idxs"), ("cantonese", "cantonese_syll_idxs"),
                                ("middle_chinese", "mc_syll_idxs")):
                if lang not in self.inventories:
                    continue
                values = _list(row.get(field))
                size = self._inventory_sizes[lang]
                if any(v < 0 or v >= size for v in values):
                    raise ValueError(f"{field} contains an invalid inventory index")
            if row.get("mandarin_primary_idx", -1) >= self._inventory_sizes.get("mandarin", 0) and "mandarin" in self.inventories:
                raise ValueError("mandarin primary index outside inventory")

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.batch_size)

    def batches(self, epoch: int = 0) -> Iterator[GlyphBatch]:
        if not isinstance(epoch, int) or isinstance(epoch, bool):
            raise TypeError("epoch must be an integer")
        order = np.arange(len(self.rows))
        if self.split == "train":
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
            rng.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            selected = [self.rows[i] for i in order[start:start + self.batch_size]]
            yield self._make_batch(selected, epoch, start)

    def _make_batch(self, rows, epoch: int, batch_start: int) -> GlyphBatch:
        indices = torch.tensor([int(r["glyph_cache_idx"]) for r in rows], dtype=torch.long)
        if self.device.type == "cuda":
            host = torch.empty((len(rows), 1, 128, 128), dtype=self._cache_tensor.dtype, pin_memory=True)
            torch.index_select(self._cache_tensor, 0, indices, out=host)
            sdf = host.to(self.device, non_blocking=True).float()
        else:
            sdf = torch.from_numpy(np.array(self.cache_reader.array[indices.numpy()], copy=True)).float().to(self.device)
        loc_targets = None
        loc_mask = torch.zeros((len(rows), 2), dtype=torch.bool)
        if self.loc_targets is not None:
            loc_targets = torch.zeros((len(rows), 2, 16, 16), dtype=torch.float32)
            for i, row in enumerate(rows):
                cp = int(row["codepoint"])
                if cp in self.loc_targets:
                    loc_targets[i] = torch.from_numpy(self.loc_targets[cp])
                    loc_mask[i] = torch.from_numpy(self.loc_mask_table[cp])
        if self.augment:
            gen = torch.Generator(device="cpu").manual_seed(self.seed + epoch * 1_000_003 + batch_start)
            trans = (torch.rand((len(rows), 2), generator=gen) * 12 - 6) / 64
            scale = .93 + torch.rand((len(rows), 1), generator=gen) * .12
            theta = torch.zeros((len(rows), 2, 3))
            theta[:, 0, 0] = theta[:, 1, 1] = scale[:, 0]
            theta[:, :, 2] = trans
            theta = theta.to(sdf.device)
            jitter = (torch.rand((len(rows), 1, 1, 1), generator=gen) * .08 - .04).to(sdf.device)
            grid = F.affine_grid(theta, sdf.shape, align_corners=False)
            component_offsets = None
            if self.component_scale_px != 0.0:
                unit_offsets = torch.rand((len(rows), 2), generator=gen) * 2 - 1
                offsets = unit_offsets * self._component_scale_axes
                enabled = torch.rand((len(rows), 2), generator=gen) < .5
                component_offsets = torch.where(enabled, offsets, torch.zeros_like(offsets)).to(sdf.device)
            squeeze_widths = squeeze_anchors = squeeze_active = None
            if self.glyph_squeeze:
                squeeze_active = torch.rand((len(rows),), generator=gen) < .25
                squeeze_widths = .60 + torch.rand((len(rows),), generator=gen) * .30
                right_anchored = torch.rand((len(rows),), generator=gen) < .8
                right = 2 * (116 / 128) - 1
                left = 2 * (12 / 128) - 1
                squeeze_anchors = torch.where(right_anchored, right, left)
                squeeze_widths = squeeze_widths.to(sdf.device)
                squeeze_anchors = squeeze_anchors.to(sdf.device)
                squeeze_active = squeeze_active.to(sdf.device)
                grid = _inverse_squeeze_grid(grid, squeeze_widths, squeeze_anchors, squeeze_active)
            if component_offsets is not None:
                grid = _component_grid(grid, component_offsets)
            sdf = (F.grid_sample((sdf + jitter).clamp(-1, 1) + 1, grid, mode="bilinear", padding_mode="zeros", align_corners=False) - 1).clamp(-1, 1)
            if loc_targets is not None:
                grid16 = F.affine_grid(theta, (len(rows), 2, 16, 16), align_corners=False)
                if squeeze_widths is not None:
                    grid16 = _inverse_squeeze_grid(grid16, squeeze_widths, squeeze_anchors, squeeze_active)
                if component_offsets is not None:
                    grid16 = _component_grid(grid16, component_offsets)
                loc_targets = F.grid_sample(loc_targets.to(sdf.device), grid16, mode="bilinear", padding_mode="zeros", align_corners=False)

        def padded(field, lang):
            vals = [_list(r.get(field)) if lang in self.inventories else [] for r in rows]
            width = max(map(len, vals), default=0)
            return torch.tensor(
                [v + [-1] * (width - len(v)) for v in vals], dtype=torch.long, device=self.device,
            )

        m = padded("mandarin_syll_idxs", "mandarin")
        c = padded("cantonese_syll_idxs", "cantonese")
        mc = padded("mc_syll_idxs", "middle_chinese")
        semantic = torch.tensor(
            [self.semantic_vocab.get(r.get("mmah_semantic"), -1) for r in rows],
            dtype=torch.long, device=self.device,
        )
        radicals = torch.tensor(
            [r["radical_idx"] if r.get("radical_idx") is not None else -1 for r in rows],
            dtype=torch.long, device=self.device,
        )
        if loc_targets is not None:
            loc_targets = loc_targets.to(self.device)
        return GlyphBatch(
            sdf=sdf, codepoint=torch.tensor([r["codepoint"] for r in rows], dtype=torch.long, device=self.device),
            radical_idx=radicals, radical_mask=radicals >= 0,
            total_strokes=torch.tensor([r.get("total_strokes") or 0 for r in rows], dtype=torch.float32, device=self.device),
            strokes_mask=torch.tensor([r.get("total_strokes") is not None for r in rows], dtype=torch.bool, device=self.device),
            mandarin_targets=m, mandarin_mask=(m >= 0).any(1),
            mandarin_primary=torch.tensor([r.get("mandarin_primary_idx", -1) if "mandarin" in self.inventories else -1 for r in rows], dtype=torch.long, device=self.device),
            cantonese_targets=c, cantonese_mask=(c >= 0).any(1), mc_targets=mc, mc_mask=(mc >= 0).any(1),
            semantic_idx=semantic, semantic_mask=semantic >= 0,
            loc_targets=loc_targets,
            loc_mask=loc_mask.to(self.device), layout_sdf=None, layout_mask=None,
        )
