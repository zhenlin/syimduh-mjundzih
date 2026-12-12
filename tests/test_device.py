"""Tests for portable device and profiling helpers."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sdmd.model import device as device_helpers


def test_resolve_device_prefers_cuda_then_mps_then_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_helpers, "_mps_is_available", lambda: True)
    assert device_helpers.resolve_device() == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device_helpers.resolve_device() == torch.device("mps")

    monkeypatch.setattr(device_helpers, "_mps_is_available", lambda: False)
    assert device_helpers.resolve_device() == torch.device("cpu")


def test_resolve_device_raises_for_unavailable_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_helpers, "_mps_is_available", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        device_helpers.resolve_device("cuda")

    monkeypatch.setattr(device_helpers, "_mps_is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        device_helpers.resolve_device("cuda:0")
    with pytest.raises(RuntimeError, match="MPS was requested"):
        device_helpers.resolve_device("mps")
    assert device_helpers.resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unsupported device type"):
        device_helpers.resolve_device("xpu")
    with pytest.raises(ValueError, match="Invalid device"):
        device_helpers.resolve_device("not-a-device")


def test_resolve_amp_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert device_helpers.resolve_amp_dtype("cuda") is torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert device_helpers.resolve_amp_dtype("cuda") is torch.float16
    assert device_helpers.resolve_amp_dtype("cpu") is torch.float32
    assert device_helpers.resolve_amp_dtype("mps") is torch.float32


def test_resolve_amp_dtype_avoids_unavailable_cuda_bf16_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def fail_probe() -> bool:
        raise AssertionError("bf16 support should not be queried without CUDA")

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fail_probe)
    assert device_helpers.resolve_amp_dtype("cuda") is torch.float32


def test_seed_everything_repeats_python_numpy_and_torch_streams() -> None:
    assert device_helpers.seed_everything(17) == 17
    first = (random.random(), np.random.random(), torch.rand(3))
    device_helpers.seed_everything(17)
    second = (random.random(), np.random.random(), torch.rand(3))
    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2])


@pytest.mark.parametrize("bad_seed", [True, 1.5, "12"])
def test_seed_everything_requires_integer(bad_seed: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        device_helpers.seed_everything(bad_seed)  # type: ignore[arg-type]


def test_default_output_dir_uses_run_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)
    assert device_helpers.default_output_dir("outputs/fallback") == Path("outputs/fallback")

    monkeypatch.setenv("SDMD_RUN_DIR", "/tmp/sdmd-run")
    assert device_helpers.default_output_dir(Path("ignored")) == Path("/tmp/sdmd-run")


def test_configure_cuda_fast_paths_is_noop_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_helpers, "_mps_is_available", lambda: False)
    assert device_helpers.configure_cuda_fast_paths() is False
    assert device_helpers.configure_cuda_fast_paths("cpu") is False


def test_configure_cuda_fast_paths_enables_tf32_and_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matmul = SimpleNamespace(fp32_precision="ieee")
    conv = SimpleNamespace(fp32_precision="ieee")
    cudnn = SimpleNamespace(conv=conv, benchmark=False)
    fake_torch = SimpleNamespace(
        device=torch.device,
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn),
    )
    monkeypatch.setattr(device_helpers, "torch", fake_torch)
    assert device_helpers.configure_cuda_fast_paths() is True
    assert matmul.fp32_precision == "tf32"
    assert conv.fp32_precision == "tf32"
    assert cudnn.benchmark


def test_peak_memory_profiler_reports_cpu_throughput() -> None:
    profiler = device_helpers.PeakMemoryProfiler("cpu")
    with profiler:
        profiler.record(8)
        profiler.record(4)
    result = profiler.result
    assert result is not None
    assert result["samples"] == 12
    assert result["elapsed_seconds"] >= 0
    assert result["samples_per_second"] >= 0
    assert result["max_memory_allocated_bytes"] == 0
    assert result["max_memory_reserved_bytes"] == 0


def test_peak_memory_profiler_reports_mocked_cuda_peaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_args: 1234)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_args: 5678)
    profiler = device_helpers.PeakMemoryProfiler("cuda").start()
    profiler.record(2)
    result = profiler.stop()
    assert result["samples"] == 2
    assert result["max_memory_allocated_bytes"] == 1234
    assert result["max_memory_reserved_bytes"] == 5678
    result["samples"] = -1
    assert profiler.result is not None
    assert profiler.result["samples"] == 2


def test_peak_memory_profiler_requires_active_window() -> None:
    profiler = device_helpers.PeakMemoryProfiler("cpu")
    with pytest.raises(RuntimeError, match="start"):
        profiler.record(1)
    with pytest.raises(RuntimeError, match="start"):
        profiler.stop()


@pytest.mark.parametrize("bad_samples", [-1, True, 1.5])
def test_peak_memory_profiler_rejects_invalid_sample_counts(bad_samples: object) -> None:
    profiler = device_helpers.PeakMemoryProfiler("cpu").start()
    with pytest.raises(ValueError, match="non-negative integer"):
        profiler.record(bad_samples)  # type: ignore[arg-type]
