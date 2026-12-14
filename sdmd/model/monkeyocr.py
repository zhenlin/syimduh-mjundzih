"""Native PyTorch feature adapter for the MonkeyOCRv2 vision encoders.

The module implements the released encoder layers locally and reads only the
official safetensors weights. It does not import or execute Hub code. The
published encoder weights and architecture are Apache-2.0; this adapter is an
independent implementation of the documented tensor operations.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MONKEYOCR_REVISIONS: dict[str, str] = {
    "s": "8f10bf04773e5690f64b44137340910929996918",
    "b": "aa2385cb1c8c4d2e84c3cf816f428ab19afd7261",
}

_CONFIGS = {
    "s": {"dim": 384, "depth": 12, "heads": 6, "mlp_dim": 1536},
    "b": {"dim": 768, "depth": 12, "heads": 12, "mlp_dim": 3072},
}
_PATCH = 14
_MERGE = 2
_RMS_EPS = 1e-5
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class RMSNorm(nn.Module):
    """RMS normalisation using fp32 accumulation, matching the release."""

    def __init__(self, dim: int, eps: float = _RMS_EPS) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Keep the normalisation calculation in fp32, then cast before scale.
        x32 = x.float()
        y = (x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return y * self.weight


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    @staticmethod
    def _rotary(x: Tensor, freqs: Tensor) -> Tensor:
        # x has shape (batch, heads, sequence, head_dim).
        original_dtype = x.dtype
        x = x.float()
        # Upstream tiles the frequency vector for the split-half rotation.
        cos = freqs.cos().repeat(1, 2)[None, None]
        sin = freqs.sin().repeat(1, 2)[None, None]
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x * cos + rotated * sin).to(original_dtype)

    def forward(self, x: Tensor, freqs: Tensor) -> Tensor:
        # A sample is attended independently: no glyph can attend to another.
        b, n, _ = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self._rotary(q, freqs), self._rotary(k, freqs)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(y.transpose(1, 2).reshape(b, n, -1))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.fc3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.silu(self.fc1(x)) * self.fc3(x))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.attn = _Attention(dim, heads)
        self.norm1 = RMSNorm(dim)
        self.mlp = _SwiGLU(dim, mlp_dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, freqs: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), freqs)
        return x + self.mlp(self.norm2(x))


class _MonkeyVisionTransformer(nn.Module):
    def __init__(self, variant: str) -> None:
        super().__init__()
        cfg = _CONFIGS[variant]
        self.dim = cfg["dim"]
        self.patch_embed = nn.Module()
        self.patch_embed.patchifier = nn.Module()
        self.patch_embed.patchifier.proj = nn.Conv2d(3, self.dim, _PATCH, stride=_PATCH, bias=True)
        self.patch_embed.patchifier.norm = RMSNorm(self.dim)
        self.rotary_pos_emb = _VisionRotaryEmbedding(self.dim // cfg["heads"] // 2)
        self.blocks = nn.ModuleList(
            _Block(self.dim, cfg["heads"], cfg["mlp_dim"]) for _ in range(cfg["depth"])
        )
        self.post_trunk_norm = RMSNorm(self.dim)

    def forward(self, images: Tensor) -> Tensor:
        b, _, height, width = images.shape
        gh, gw = height // _PATCH, width // _PATCH
        patches = self.patch_embed.patchifier.proj(images)
        # The upstream loader orders patches by 2x2 merge groups before its
        # interleaved (h,w) RoPE. Reproduce that sequence and invert it below.
        x = patches.permute(0, 2, 3, 1).reshape(b, gh // 2, 2, gw // 2, 2, self.dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, gh * gw, self.dim)
        x = self.patch_embed.patchifier.norm(x)
        coords = _interleaved_grid_positions(gh, gw, x.device)
        freqs = self.rotary_pos_emb(max(gh, gw))[coords]
        # Interleave axes by frequency: h0,w0,h1,w1,...
        freqs = freqs.transpose(1, 2).reshape(gh * gw, -1)
        for block in self.blocks:
            x = block(x, freqs)
        x = self.post_trunk_norm(x)
        # Undo the merge-group order, returning a regular feature map.
        x = x.reshape(b, gh // 2, gw // 2, 2, 2, self.dim)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(b, gh, gw, self.dim)


class _VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, size: int) -> Tensor:
        seq = torch.arange(size, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)


def _interleaved_grid_positions(height: int, width: int, device: torch.device) -> Tensor:
    # Flatten spatial locations in 2x2 merge-group order, matching the release.
    h = torch.arange(height, device=device).view(height, 1).expand(height, width)
    w = torch.arange(width, device=device).view(1, width).expand(height, width)
    h = h.reshape(height // 2, 2, width // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    w = w.reshape(height // 2, 2, width // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    return torch.stack((h, w), dim=-1)


class MonkeyOCRv2Encoder(nn.Module):
    """Extract a spatial feature map from batched RGB glyphs.

    Parameters
    ----------
    variant:
        ``"s"`` (28M) or ``"b"`` (113M) official encoder architecture.
    weights:
        Local path to the official ``model.safetensors`` file. ``None`` leaves
        the architecture randomly initialised, for a matched random control.
    """

    def __init__(self, variant: str = "s", weights: str | Path | None = None) -> None:
        super().__init__()
        variant = variant.lower()
        if variant not in _CONFIGS:
            raise ValueError(f"variant must be one of {tuple(_CONFIGS)}, got {variant!r}")
        self.variant = variant
        self.encoder = _MonkeyVisionTransformer(variant)
        self.register_buffer("image_mean", torch.tensor(_CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(_CLIP_STD).view(1, 3, 1, 1), persistent=False)
        if weights is not None:
            self.load_weights(weights)

    @property
    def feature_dim(self) -> int:
        return self.encoder.dim

    def load_weights(self, weights: str | Path) -> None:
        path = Path(weights)
        if path.is_dir():
            path = path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"MonkeyOCRv2 safetensors checkpoint not found: {path}")
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Loading MonkeyOCRv2 weights requires the 'safetensors' package") from exc
        state = load_file(str(path), device="cpu")
        try:
            self.encoder.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Checkpoint does not match MonkeyOCRv2-{self.variant.upper()}") from exc

    def forward(self, images: Tensor) -> Tensor:
        """Return ``(B, H/14, W/14, C)`` features from RGB images in [0, 1]."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected RGB tensor (B,3,H,W), got {tuple(images.shape)}")
        if not images.is_floating_point():
            images = images.float().div(255.0)
        if not torch.isfinite(images).all():
            raise ValueError("images contain non-finite values")
        if images.numel() and (images.min() < 0 or images.max() > 1):
            raise ValueError("floating point RGB images must be in [0, 1]")
        h, w = images.shape[-2:]
        if h % (_PATCH * _MERGE) or w % (_PATCH * _MERGE):
            raise ValueError(f"height and width must be divisible by {_PATCH * _MERGE} (28)")
        x = (images.to(dtype=self.encoder.patch_embed.patchifier.proj.weight.dtype)
             - self.image_mean.to(images)) / self.image_std.to(images)
        x = x.to(dtype=self.encoder.patch_embed.patchifier.proj.weight.dtype)
        return self.encoder(x)
