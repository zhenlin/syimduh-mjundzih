"""Fixed 2D positions and Fourier embeddings for diffusion time."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def sinusoidal_2d(
    height: int,
    width: int,
    dim: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Create flattened row-major 2D sinusoidal positions ``(H*W, dim)``."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")
    if dim < 4 or dim % 4:
        raise ValueError("dim must be a positive multiple of four")
    axis_dim = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32)
        / axis_dim
    )
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )

    def encode(position: Tensor) -> Tensor:
        phase = position[..., None] * frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=-1)

    y_embedding = encode(y)
    x_embedding = encode(x)
    return torch.cat((y_embedding, x_embedding), dim=-1).reshape(height * width, dim).to(dtype)


class SinusoidalPositionEmbedding2D(nn.Module):
    """Generate deterministic row-major 2D position embeddings."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 4:
            raise ValueError("dim must be a positive multiple of four")
        self.dim = dim

    def forward(self, height: int, width: int, *, device=None, dtype=None) -> Tensor:
        return sinusoidal_2d(
            height, width, self.dim, device=device, dtype=dtype or torch.float32
        )


class FourierTimeEmbedding(nn.Module):
    """Sinusoidal Fourier embedding of a batch of continuous timesteps."""

    def __init__(self, dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError("dim must be a positive even integer")
        if max_period <= 1:
            raise ValueError("max_period must be greater than one")
        self.dim = dim
        self.max_period = float(max_period)

    def forward(self, timesteps: Tensor) -> Tensor:
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape (B,)")
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        phase = timesteps.float()[:, None] * frequencies[None, :]
        return torch.cat((phase.sin(), phase.cos()), dim=-1).to(timesteps.dtype)
