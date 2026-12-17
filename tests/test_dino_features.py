"""Offline checks for frozen DINO patch extraction.

No pretrained weights are downloaded: timm models are created with
``pretrained=False`` and a tiny ``vit_small`` configuration, or replaced by a
hand-written stub.
"""

import numpy as np
import pytest
import timm
import torch
import torch.nn.functional as F
from torch import nn

from sdmd.model import dino_features as dino
from sdmd.model.dino_features import (
    BACKBONE_SPECS,
    FrozenViTPatchExtractor,
    extract_patch_features,
    sdf_to_imagenet_rgb,
)

TINY_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class StubViT(nn.Module):
    """Stand-in ViT. Patch token ``c`` of cell ``(i, j)`` is ``(c + 1)`` times the pooled first channel.

    Prefix tokens hold a sentinel value, so any leakage into the output is visible.
    """

    def __init__(self, prefix=5, embed=7, *, wrong_count=False):
        super().__init__()
        self.num_prefix_tokens = prefix
        self.embed_dim = embed
        self.wrong_count = wrong_count
        self.proj = nn.Parameter(torch.ones(1))

    def forward_features(self, x):
        batch, _, size, _ = x.shape
        grid = size // 14
        pooled = F.adaptive_avg_pool2d(x[:, :1], (grid, grid)).flatten(2).transpose(1, 2)
        channels = torch.arange(1, self.embed_dim + 1, dtype=x.dtype).view(1, 1, -1)
        patches = pooled * channels
        prefix = torch.full((batch, self.num_prefix_tokens, self.embed_dim), 1e6, dtype=x.dtype)
        tokens = torch.cat([prefix, patches], dim=1)
        return tokens[:, :-1] if self.wrong_count else tokens


def _random_sdf(batch, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 1, 128, 128, generator=generator) * 2.0 - 1.0


def test_backbone_specs_match_the_specification():
    assert BACKBONE_SPECS == {
        "dinov2-reg4-base": ("vit_base_patch14_reg4_dinov2.lvd142m", True),
        "random-reg4-base": ("vit_base_patch14_reg4_dinov2.lvd142m", False),
        "dinov2-base": ("vit_base_patch14_dinov2.lvd142m", True),
    }


def test_sdf_rgb_shape_dtype_and_range():
    rgb = sdf_to_imagenet_rgb(_random_sdf(3), img_size=56)
    assert rgb.shape == (3, 3, 56, 56)
    assert rgb.dtype == torch.float32
    assert torch.isfinite(rgb).all()
    # Extreme ink (black) and paper (white) bound the normalised range.
    low = (0.0 - MEAN) / STD
    high = (1.0 - MEAN) / STD
    assert float(rgb.min()) >= float(low.min()) - 1e-5
    assert float(rgb.max()) <= float(high.max()) + 1e-5


def test_ink_is_black_background_is_white_and_zero_is_mid_grey():
    ink = sdf_to_imagenet_rgb(torch.ones(1, 1, 128, 128), img_size=56)
    paper = sdf_to_imagenet_rgb(-torch.ones(1, 1, 128, 128), img_size=56)
    mid = sdf_to_imagenet_rgb(torch.zeros(1, 1, 128, 128), img_size=56)
    assert torch.allclose(ink, ((0.0 - MEAN) / STD).expand_as(ink), atol=1e-5)
    assert torch.allclose(paper, ((1.0 - MEAN) / STD).expand_as(paper), atol=1e-5)
    assert torch.allclose(mid, ((0.5 - MEAN) / STD).expand_as(mid), atol=1e-5)


def test_sdf_rgb_rejects_bad_shapes_and_sizes():
    with pytest.raises(ValueError):
        sdf_to_imagenet_rgb(torch.zeros(2, 3, 128, 128))
    with pytest.raises(ValueError):
        sdf_to_imagenet_rgb(torch.zeros(2, 1, 64, 64))
    with pytest.raises(ValueError):
        sdf_to_imagenet_rgb(torch.zeros(2, 1, 128, 128), img_size=100)


def test_extractor_strips_prefix_and_reshapes_to_grid():
    model = StubViT(prefix=5, embed=7)
    extractor = FrozenViTPatchExtractor(img_size=56, model=model)
    assert extractor.grid == 4
    assert extractor.embed_dim == 7
    assert extractor.num_prefix_tokens == 5

    sdf = _random_sdf(3, seed=2)
    out = extractor(sdf)
    assert out.shape == (3, 4, 4, 7)
    assert out.dtype == torch.float32
    assert float(out.abs().max()) < 1e5  # the sentinel prefix never leaks

    rgb = sdf_to_imagenet_rgb(sdf, img_size=56)
    pooled = F.adaptive_avg_pool2d(rgb[:, :1], (4, 4))[:, 0]  # (B, 4, 4)
    channels = torch.arange(1, 8, dtype=torch.float32)
    expected = pooled[..., None] * channels
    assert torch.allclose(out, expected, atol=1e-5)


def test_extractor_is_frozen_and_stays_in_eval_mode():
    extractor = FrozenViTPatchExtractor(img_size=56, model=StubViT())
    assert not extractor.training
    extractor.train(True)
    assert not extractor.training
    assert not extractor.model.training
    assert all(not p.requires_grad for p in extractor.model.parameters())
    assert not extractor(_random_sdf(1)).requires_grad


def test_extractor_rejects_wrong_token_count():
    extractor = FrozenViTPatchExtractor(img_size=56, model=StubViT(wrong_count=True))
    with pytest.raises(ValueError, match="tokens"):
        extractor(_random_sdf(1))


def test_extract_patch_features_preserves_order_and_dtype(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.uniform(-1.0, 1.0, size=(10, 1, 128, 128)).astype(np.float32)
    path = tmp_path / "sdf.dat"
    memmap = np.memmap(path, dtype=np.float32, mode="w+", shape=data.shape)
    memmap[:] = data
    memmap.flush()
    source = np.memmap(path, dtype=np.float32, mode="r", shape=data.shape)

    extractor = FrozenViTPatchExtractor(img_size=56, model=StubViT())
    indices = [7, 2, 5, 2, 0]
    out = extract_patch_features(
        extractor, source, indices, batch_size=2, device="cpu"
    )
    assert out.shape == (5, 4, 4, 7)
    assert out.dtype == torch.float16
    assert out.device.type == "cpu"

    for position, index in enumerate(indices):
        single = extractor(torch.from_numpy(data[index : index + 1]))[0]
        assert torch.allclose(out[position].float(), single.half().float(), atol=1e-3)


def test_extract_patch_features_empty_and_invalid_inputs():
    extractor = FrozenViTPatchExtractor(img_size=56, model=StubViT())
    data = np.zeros((4, 1, 128, 128), dtype=np.float32)
    empty = extract_patch_features(extractor, data, [], device="cpu")
    assert empty.shape == (0, 4, 4, 7)
    with pytest.raises(ValueError):
        extract_patch_features(extractor, data, [[0, 1]], device="cpu")
    with pytest.raises(ValueError):
        extract_patch_features(extractor, data, [0], batch_size=0, device="cpu")


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError, match="unknown backbone"):
        FrozenViTPatchExtractor("not-a-backbone", img_size=56)


def test_named_backbones_use_their_pretrained_flag_and_fixed_seed(monkeypatch):
    original = dino.timm.create_model
    calls = []

    def recording_create(name, *, pretrained, num_classes, img_size):
        calls.append({"name": name, "pretrained": pretrained, "seed": torch.initial_seed()})
        # Never download: build the tiny configuration with pretrained weights off.
        return original(TINY_NAME, pretrained=False, num_classes=num_classes, img_size=56)

    monkeypatch.setattr(dino.timm, "create_model", recording_create)
    random_control = FrozenViTPatchExtractor("random-reg4-base", img_size=56, seed=123)
    assert calls[-1] == {
        "name": "vit_base_patch14_reg4_dinov2.lvd142m",
        "pretrained": False,
        "seed": 123,
    }
    FrozenViTPatchExtractor("dinov2-reg4-base", img_size=56, seed=123)
    assert calls[-1]["pretrained"] is True

    twin = FrozenViTPatchExtractor("random-reg4-base", img_size=56, seed=123)
    for (name, a), (_, b) in zip(
        random_control.model.state_dict().items(), twin.model.state_dict().items()
    ):
        assert torch.equal(a, b), name


def test_real_tiny_timm_vit_produces_grid_features():
    model = timm.create_model(TINY_NAME, pretrained=False, num_classes=0, img_size=56)
    extractor = FrozenViTPatchExtractor(img_size=56, model=model)
    sdf = _random_sdf(2, seed=5)
    out = extractor(sdf)
    assert out.shape == (2, 4, 4, extractor.embed_dim)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, extractor(sdf))
