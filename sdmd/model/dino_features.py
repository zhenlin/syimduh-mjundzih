"""Frozen DINOv2 patch features for clamped SDF glyphs.

Glyphs are clamped signed distance fields of shape ``(B, 1, 128, 128)`` with
ink where the value is positive. They are rendered to ImageNet-normalised RGB
(black ink on white) at a ViT-friendly resolution and passed through a frozen
timm backbone. Only the patch tokens are kept, reshaped to a spatial grid.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor

#: Named backbones: ``name -> (timm model id, load pretrained weights)``.
BACKBONE_SPECS: dict[str, tuple[str, bool]] = {
    "dinov2-reg4-base": ("vit_base_patch14_reg4_dinov2.lvd142m", True),
    "random-reg4-base": ("vit_base_patch14_reg4_dinov2.lvd142m", False),
    "dinov2-base": ("vit_base_patch14_dinov2.lvd142m", True),
}

_GLYPH_SIZE = 128
_PATCH = 14
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _check_sdf(sdf: Tensor) -> None:
    if sdf.ndim != 4 or sdf.shape[1] != 1 or tuple(sdf.shape[-2:]) != (_GLYPH_SIZE, _GLYPH_SIZE):
        raise ValueError(
            f"expected SDF of shape (B, 1, {_GLYPH_SIZE}, {_GLYPH_SIZE}), got {tuple(sdf.shape)}"
        )


def _check_img_size(img_size: int) -> None:
    if img_size <= 0 or img_size % _PATCH != 0:
        raise ValueError(f"img_size must be a positive multiple of {_PATCH}, got {img_size}")


def sdf_to_imagenet_rgb(sdf: Tensor, *, img_size: int = 336, clamp_px: float = 8.0) -> Tensor:
    """Render clamped SDFs as ImageNet-normalised RGB images.

    The SDF is bilinearly upsampled from 128 to ``img_size`` pixels. One SDF
    unit corresponds to ``clamp_px`` pixels at 128 px, so the coverage ramp is
    ``0.5 + sdf * clamp_px * img_size / 128`` clipped to ``[0, 1]``. Ink
    (positive SDF) is black and the background is white before ImageNet
    normalisation.

    Returns a float32 tensor of shape ``(B, 3, img_size, img_size)``.
    """
    _check_sdf(sdf)
    _check_img_size(img_size)
    up = F.interpolate(
        sdf.to(torch.float32),
        size=(img_size, img_size),
        mode="bilinear",
        align_corners=False,
    )
    scale = img_size / _GLYPH_SIZE
    coverage = (0.5 + up * clamp_px * scale).clamp(0.0, 1.0)
    rgb = (1.0 - coverage).expand(-1, 3, -1, -1)
    mean = torch.tensor(_IMAGENET_MEAN, device=sdf.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=sdf.device, dtype=torch.float32).view(1, 3, 1, 1)
    return ((rgb - mean) / std).contiguous()


class FrozenViTPatchExtractor(nn.Module):
    """Frozen ViT that maps SDF glyphs to a grid of patch tokens.

    Parameters
    ----------
    backbone:
        Key of :data:`BACKBONE_SPECS`. Ignored when ``model`` is supplied.
    img_size:
        Input resolution of the ViT, a multiple of 14.
    seed:
        Seed applied immediately before the timm model is created, so that the
        randomly initialised control backbone is reproducible.
    model:
        Optional ready-made module exposing ``forward_features``,
        ``num_prefix_tokens`` and ``embed_dim`` or ``num_features``. Intended
        for tests; no weights are downloaded in that case.
    """

    def __init__(
        self,
        backbone: str = "dinov2-reg4-base",
        *,
        img_size: int = 336,
        seed: int = 20261212,
        model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        _check_img_size(img_size)
        if model is None:
            if backbone not in BACKBONE_SPECS:
                raise ValueError(
                    f"unknown backbone {backbone!r}; choose from {sorted(BACKBONE_SPECS)}"
                )
            name, pretrained = BACKBONE_SPECS[backbone]
            torch.manual_seed(seed)
            model = timm.create_model(
                name, pretrained=pretrained, num_classes=0, img_size=img_size
            )
        self.backbone = backbone
        self.img_size = int(img_size)
        self.grid = self.img_size // _PATCH
        self.model = model
        self.num_prefix_tokens = int(model.num_prefix_tokens)
        self.embed_dim = int(getattr(model, "embed_dim", None) or model.num_features)
        self.model.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> FrozenViTPatchExtractor:
        """Keep the wrapped backbone in evaluation mode regardless of ``mode``."""
        super().train(False)
        return self

    def _compute_device(self, fallback: Tensor) -> torch.device:
        for param in self.model.parameters():
            return param.device
        return fallback.device

    @torch.no_grad()
    def forward(self, sdf: Tensor) -> Tensor:
        """Return patch features of shape ``(B, grid, grid, C)`` in float32."""
        device = self._compute_device(sdf)
        rgb = sdf_to_imagenet_rgb(sdf, img_size=self.img_size).to(device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with autocast:
            tokens = self.model.forward_features(rgb)
        expected = self.num_prefix_tokens + self.grid * self.grid
        if tokens.ndim != 3 or tokens.shape[1] != expected:
            raise ValueError(
                f"expected (B, {expected}, C) tokens ({self.num_prefix_tokens} prefix + "
                f"{self.grid}x{self.grid} patches), got {tuple(tokens.shape)}"
            )
        patches = tokens[:, self.num_prefix_tokens :, :]
        batch = tokens.shape[0]
        return patches.reshape(batch, self.grid, self.grid, tokens.shape[-1]).float()


@torch.no_grad()
def extract_patch_features(
    extractor: FrozenViTPatchExtractor,
    sdf_source: Any,
    indices: Any,
    *,
    batch_size: int = 64,
    device: str | torch.device,
    dtype: torch.dtype = torch.float16,
) -> Tensor:
    """Extract patch features for the glyphs at ``indices``, in the given order.

    ``sdf_source`` must support numpy fancy indexing that returns an array of
    shape ``(N, 1, 128, 128)``, for example the ``array`` memmap of an
    :class:`sdmd.glyph.cache.SDFCacheReader`. The result is a CPU tensor of
    shape ``(len(indices), grid, grid, C)`` in ``dtype``, pinned when CUDA is
    available. Inputs are moved to ``device``; the extractor runs on its own
    device.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    target = torch.device(device)
    count = idx.shape[0]
    out = torch.empty(
        (count, extractor.grid, extractor.grid, extractor.embed_dim),
        dtype=dtype,
        pin_memory=torch.cuda.is_available(),
    )
    for start in range(0, count, batch_size):
        chunk = idx[start : start + batch_size]
        batch = np.asarray(sdf_source[chunk], dtype=np.float32)
        if batch.ndim != 4 or batch.shape[1:] != (1, _GLYPH_SIZE, _GLYPH_SIZE):
            raise ValueError(
                f"sdf_source must return (N, 1, {_GLYPH_SIZE}, {_GLYPH_SIZE}) arrays, "
                f"got {batch.shape}"
            )
        sdf = torch.from_numpy(np.ascontiguousarray(batch)).to(target)
        features = extractor(sdf)
        out[start : start + chunk.shape[0]] = features.to(dtype=dtype).cpu()
    return out
