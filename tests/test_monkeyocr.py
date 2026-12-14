"""Offline contract tests for the local MonkeyOCRv2 encoder and probe metrics."""

from __future__ import annotations

import math

import pytest
import torch

from sdmd.model.monkeyocr import MONKEYOCR_REVISIONS, MonkeyOCRv2Encoder
from tools import probe_frozen_encoder as probe
from tools.probe_frozen_encoder import pad_targets, top5_metrics


@pytest.fixture(scope="module")
def encoder() -> MonkeyOCRv2Encoder:
    # No pretrained weights are needed: this exercises the native PyTorch path.
    model = MonkeyOCRv2Encoder(variant="s")
    model.eval()
    return model


def test_encoder_returns_finite_deterministic_spatial_features(encoder):
    images = torch.rand((2, 3, 56, 84), generator=torch.Generator().manual_seed(17))
    with torch.inference_mode():
        first = encoder(images)
        second = encoder(images)

    assert first.ndim == 4
    assert first.shape[0] == 2
    assert first.shape == (2, 4, 6, 384)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_encoder_preserves_batch_independence(encoder):
    generator = torch.Generator().manual_seed(29)
    image_a = torch.rand((1, 3, 56, 84), generator=generator)
    image_b = torch.rand((1, 3, 56, 84), generator=generator)
    with torch.inference_mode():
        alone = encoder(image_a)
        batched = encoder(torch.cat((image_a, image_b), dim=0))
    torch.testing.assert_close(alone[0], batched[0], rtol=1e-5, atol=1e-6)


def test_encoder_feature_axes_follow_input_height_then_width(encoder):
    # Non-square, patch-aligned inputs expose accidental H/W swaps and flattening.
    with torch.inference_mode():
        landscape = encoder(torch.rand(1, 3, 56, 84, generator=torch.Generator().manual_seed(4)))
        portrait = encoder(torch.rand(1, 3, 84, 56, generator=torch.Generator().manual_seed(5)))
    assert landscape.ndim == 4 and portrait.ndim == 4
    assert landscape.shape[1] < landscape.shape[2]
    assert portrait.shape[1] > portrait.shape[2]
    assert landscape.shape[1:3] == portrait.shape[2:0:-1]


def test_revisions_pin_supported_upstream_sources():
    assert MONKEYOCR_REVISIONS
    assert all(name in {"s", "b"} for name in MONKEYOCR_REVISIONS)
    assert all(len(revision) == 40 and all(char in "0123456789abcdef" for char in revision)
               for revision in MONKEYOCR_REVISIONS.values())


def test_probe_routes_pinned_monkeyocr_b_to_native_b_adapter(monkeypatch, tmp_path):
    class StubEncoder(torch.nn.Module):
        def __init__(self, *, variant, weights):
            super().__init__()
            self.variant = variant
            self.weights = weights
            self.feature_dim = 768
            self.weight = torch.nn.Parameter(torch.zeros(1))

    monkeypatch.setattr("sdmd.model.monkeyocr.MonkeyOCRv2Encoder", StubEncoder)
    monkeypatch.setattr(probe, "sha256_file", lambda _: probe.MONKEYOCR_B_SHA256)
    weights = tmp_path / "model.safetensors"
    model, metadata = probe.build_encoder(
        "monkeyocrv2-b", seed=3, device=torch.device("cpu"), monkeyocr_weights=weights,
    )

    assert model.variant == "b"
    assert model.weights == weights
    assert metadata["variant"] == "b"
    assert metadata["pretrained"] is True
    assert metadata["revision"] == MONKEYOCR_REVISIONS["b"]
    assert metadata["weights_sha256"] == probe.MONKEYOCR_B_SHA256
    assert "monkeyocrv2-b" in probe._parser().format_help()


def test_probe_requires_pretrained_monkeyocr_variants_to_run_separately():
    args = probe._parser().parse_args([
        "--encoders", "monkeyocrv2-s", "monkeyocrv2-b", "--monkeyocr-weights", "weights.safetensors",
    ])
    with pytest.raises(ValueError, match="run MonkeyOCRv2-S and -B separately"):
        probe.run(args)


def test_safetensors_roundtrip_loads_strictly_and_preserves_output(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    torch.manual_seed(71)
    original = MonkeyOCRv2Encoder(variant="s")
    original.eval()
    checkpoint = tmp_path / "encoder.safetensors"
    # Published safetensors contain the vision encoder keys directly; the
    # adapter wraps that module as ``encoder`` for the task-facing API.
    safetensors.save_file(original.encoder.state_dict(), checkpoint)

    restored = MonkeyOCRv2Encoder(variant="s", weights=checkpoint)
    restored.eval()
    assert set(restored.state_dict()) == set(original.state_dict())
    sample = torch.rand((1, 3, 56, 84), generator=torch.Generator().manual_seed(72))
    with torch.inference_mode():
        torch.testing.assert_close(original(sample), restored(sample), rtol=0, atol=0)


def test_set_recall_at_5_deduplicates_targets_and_ignores_unrankable_labels():
    # The only finite target retrieved is class 0. Its duplicate must count once;
    # targets 1 and 2 have -inf scores and cannot count as retrieved.
    scores = torch.tensor([[10.0, -math.inf, -math.inf, 9.0, 8.0, 7.0, 6.0, 5.0]])
    metrics = top5_metrics(scores, torch.tensor([0]), pad_targets([[0, 0, 1, 2]]))
    assert metrics["set_recall_at_5"] == pytest.approx(1 / 3)


def test_set_recall_at_5_averages_rows_with_different_target_set_sizes():
    scores = torch.tensor([
        [10.0, -math.inf, 9.0, 8.0, 7.0, 6.0],
        [10.0, 9.0, 8.0, 7.0, 6.0, -math.inf],
    ])
    metrics = top5_metrics(
        scores,
        torch.tensor([0, 1]),
        pad_targets([[0, 0, 1], [5]]),
    )
    # Row recalls are 1/2 and 0; the metric macro-averages rows.
    assert metrics["set_recall_at_5"] == pytest.approx(1 / 4)
