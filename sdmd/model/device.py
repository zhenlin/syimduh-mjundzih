"""Portable device selection, reproducibility and lightweight profiling helpers."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


DEFAULT_SEED = 20261212


def resolve_device(requested: str | torch.device | None = None) -> torch.device:
    """Choose an available accelerator, falling back to CPU when necessary.

    With no request, CUDA is preferred, followed by Apple MPS and CPU.
    An explicitly requested but unavailable accelerator raises an error so
    training cannot silently move to a different device. An unknown device
    name is also an error.
    """
    if requested is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid device {requested!r}") from exc

    if device.type == "cuda":
        if torch.cuda.is_available():
            return device
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "mps":
        if _mps_is_available():
            return device
        raise RuntimeError("MPS was requested but is not available")
    if device.type == "cpu":
        return device
    raise ValueError(f"Unsupported device type {device.type!r}; use cuda, mps or cpu")


def _mps_is_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def resolve_amp_dtype(device: str | torch.device) -> torch.dtype:
    """Return the default autocast dtype for a device."""
    resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy and PyTorch random number generators."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def configure_cuda_fast_paths(device: str | torch.device | None = None) -> bool:
    """Enable TF32 and cuDNN autotuning when the selected device is CUDA.

    Returns whether CUDA fast paths were enabled. This is a no-op on CPU and
    MPS, keeping imports and light local inspection portable.
    """
    selected = resolve_device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        return False
    # PyTorch 2.15's fp32_precision controls supersede the legacy allow_tf32
    # flags. Set one API only to avoid the mixed-API warning/error.
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    torch.backends.cudnn.benchmark = True
    return True


def default_output_dir(fallback: str | Path) -> Path:
    """Return ``$SDMD_RUN_DIR`` when set, otherwise ``fallback``.

    The caller owns directory creation so selecting an output path has no
    filesystem side effects.
    """
    run_dir = os.environ.get("SDMD_RUN_DIR")
    return Path(run_dir) if run_dir else Path(fallback)


class PeakMemoryProfiler:
    """Measure throughput and peak CUDA memory over a short profiling window.

    Call ``start()``, then ``record(samples)`` for each measured batch, and
    finally ``stop()``. The returned mapping reports samples per second and
    peak allocated/reserved CUDA memory in bytes. Memory values are zero on
    non-CUDA devices.
    """

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = resolve_device(device)
        self._started_at: float | None = None
        self._samples = 0
        self._result: dict[str, Any] | None = None

    @property
    def result(self) -> dict[str, Any] | None:
        """Return the most recent result, if a profiling window has stopped."""
        return self._result.copy() if self._result is not None else None

    def start(self) -> PeakMemoryProfiler:
        """Start a fresh measurement window."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._samples = 0
        self._result = None
        self._started_at = time.perf_counter()
        return self

    def record(self, samples: int) -> None:
        """Add the number of examples processed in a measured batch."""
        if self._started_at is None:
            raise RuntimeError("Call start() before recording samples")
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
            raise ValueError("samples must be a non-negative integer")
        self._samples += samples

    def stop(self) -> dict[str, Any]:
        """Stop the window and return throughput and peak-memory metrics."""
        if self._started_at is None:
            raise RuntimeError("Call start() before stopping the profiler")
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            allocated = int(torch.cuda.max_memory_allocated(self.device))
            reserved = int(torch.cuda.max_memory_reserved(self.device))
        else:
            allocated = reserved = 0
        elapsed = max(time.perf_counter() - self._started_at, 0.0)
        self._result = {
            "samples": self._samples,
            "elapsed_seconds": elapsed,
            "samples_per_second": self._samples / elapsed if elapsed > 0 else 0.0,
            "max_memory_allocated_bytes": allocated,
            "max_memory_reserved_bytes": reserved,
        }
        self._started_at = None
        return self._result.copy()

    def __enter__(self) -> PeakMemoryProfiler:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._started_at is not None:
            self.stop()
