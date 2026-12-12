"""Deterministic memory-mapped storage for glyph SDF arrays."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import uuid
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from sdmd.glyph.sdf import DEFAULT_FONT, GlyphSDFRenderer
from sdmd.types import SDFConfig, is_ideograph


DEFAULT_CACHE_PREFIX = Path("data/cache/sdf_128_shs_tc_regular")
_WORKER_RENDERER: GlyphSDFRenderer | None = None


def cache_paths(prefix: str | Path) -> tuple[Path, Path]:
    value = str(prefix)
    if value.endswith(".meta.json"):
        value = value[: -len(".meta.json")]
    elif value.endswith(".fp16.mmap"):
        value = value[: -len(".fp16.mmap")]
    elif value.endswith(".npy"):
        value = value[: -len(".npy")]
    prefix = Path(value)
    return Path(f"{prefix}.fp16.mmap"), Path(f"{prefix}.meta.json")


def font_codepoints(font_path: str | Path) -> list[int]:
    """Return sorted unified ideographs covered by the font cmap."""
    renderer = GlyphSDFRenderer(font_path)
    return sorted(cp for cp in renderer.codepoints if is_ideograph(cp))


def _init_worker(font_path: str, config: SDFConfig) -> None:
    global _WORKER_RENDERER
    _WORKER_RENDERER = GlyphSDFRenderer(font_path, config)


def _render_worker(codepoint: int) -> np.ndarray:
    if _WORKER_RENDERER is None:
        raise RuntimeError("SDF worker was not initialised")
    return _WORKER_RENDERER.render_codepoint(codepoint)


def build_sdf_cache(
    font_path: str | Path = DEFAULT_FONT,
    out: str | Path = DEFAULT_CACHE_PREFIX,
    *,
    codepoints: Iterable[int] | None = None,
    sample_size: int | None = None,
    workers: int = 1,
    config: SDFConfig | None = None,
    chunksize: int = 8,
) -> tuple[Path, Path]:
    """Render selected font ideographs to an fp16 mmap and JSON metadata.

    Codepoints are always sorted before writing, including caller-supplied
    subsets, so output ordering is deterministic across worker counts.
    """
    config = config or SDFConfig()
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be positive when supplied")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1")
    font_path = Path(font_path)
    # Load and check the font before opening output files or starting workers.
    # Besides avoiding wasted workers, this catches unsupported characters
    # before an existing cache can be touched.
    renderer = GlyphSDFRenderer(font_path, config)
    if codepoints is None:
        codepoints = sorted(cp for cp in renderer.codepoints if is_ideograph(cp))
    ordered = sorted(set(int(cp) for cp in codepoints))
    if any(not is_ideograph(cp) for cp in ordered):
        raise ValueError("all codepoints must be unified ideographs in the project population")
    if sample_size is not None:
        ordered = ordered[:sample_size]
    if not ordered:
        raise ValueError("no codepoints selected")
    missing = [cp for cp in ordered if cp not in renderer.codepoints]
    if missing:
        raise ValueError(f"font does not cover selected codepoint U+{missing[0]:04X}")

    data_path, metadata_path = cache_paths(out)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(ordered), 1, config.size, config.size)
    token = uuid.uuid4().hex
    temporary_data = data_path.with_name(f".{data_path.name}.{token}.tmp")
    temporary_metadata = metadata_path.with_name(f".{metadata_path.name}.{token}.tmp")
    mmap = np.memmap(temporary_data, dtype=np.float16, mode="w+", shape=shape)
    try:
        if workers == 1:
            results: Iterator[np.ndarray] = (
                renderer.render_codepoint(cp) for cp in ordered
            )
            for i, sdf in enumerate(results):
                mmap[i, 0] = sdf
        else:
            # Explicit spawn context avoids inheriting font/render state from
            # a parent process and behaves consistently across platforms.
            with mp.get_context("spawn").Pool(
                workers,
                initializer=_init_worker,
                initargs=(str(font_path), config),
            ) as pool:
                for i, sdf in enumerate(pool.imap(_render_worker, ordered, chunksize)):
                    mmap[i, 0] = sdf
        mmap.flush()
    except BaseException:
        mmap.flush()
        del mmap
        temporary_data.unlink(missing_ok=True)
        raise
    del mmap

    digest = hashlib.sha256(font_path.read_bytes()).hexdigest()
    metadata = {
        "shape": list(shape),
        "dtype": "float16",
        "font_path": str(font_path),
        "font_sha256": digest,
        "size": config.size,
        "supersample": config.supersample,
        "clamp_px": config.clamp_px,
        "margin_px": config.margin_px,
        "codepoints": ordered,
    }
    temporary_metadata.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Publish only complete data and metadata. A failed render leaves an
    # already-existing cache pair untouched.
    temporary_data.replace(data_path)
    temporary_metadata.replace(metadata_path)
    return data_path, metadata_path


class SDFCacheReader:
    """Read an SDF mmap and expose it as a tensor when needed."""

    def __init__(self, prefix: str | Path, *, mode: str = "r") -> None:
        self.data_path, self.metadata_path = cache_paths(prefix)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.shape = tuple(int(x) for x in self.metadata["shape"])
        if len(self.shape) != 4 or self.shape[1] != 1:
            raise ValueError("SDF cache metadata must describe shape (N, 1, H, W)")
        if len(self.metadata.get("codepoints", [])) != self.shape[0]:
            raise ValueError("cache codepoint count does not match its shape")
        self.array = np.memmap(
            self.data_path,
            dtype=np.dtype(self.metadata["dtype"]),
            mode=mode,
            shape=self.shape,
        )

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: int | slice) -> np.ndarray:
        return self.array[index]

    def as_tensor(self, *, device: str | torch.device = "cpu") -> torch.Tensor:
        """Copy the mmap to a tensor on *device*."""
        return torch.from_numpy(np.array(self.array, copy=True)).to(device)

    def as_pinned_tensor(self) -> torch.Tensor:
        """Copy the cache into pinned host memory for asynchronous CUDA copies."""
        tensor = torch.from_numpy(np.array(self.array, copy=True))
        if not torch.cuda.is_available():
            return tensor
        return tensor.pin_memory()
