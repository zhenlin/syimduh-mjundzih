"""Supersampled Source Han Sans rendering and signed distance fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from sdmd.types import SDFConfig


DEFAULT_FONT = Path(
    "data/SourceHanSans/OTF/TraditionalChinese/SourceHanSansTC-Regular.otf"
)


def mask_to_sdf(mask: np.ndarray, config: SDFConfig | None = None) -> np.ndarray:
    """Convert a binary supersampled mask to a normalised row-major SDF."""
    config = config or SDFConfig()
    binary = np.asarray(mask, dtype=bool)
    expected = config.size * config.supersample
    if binary.shape != (expected, expected):
        raise ValueError(f"mask must have shape ({expected}, {expected})")
    if not binary.any():
        return np.full((config.size, config.size), -1.0, dtype=np.float32)
    if binary.all():
        return np.full((config.size, config.size), 1.0, dtype=np.float32)

    # scipy's EDT gives distance from each non-zero pixel to the nearest zero.
    d = (
        (ndimage.distance_transform_edt(binary) - 0.5) * binary
        - (ndimage.distance_transform_edt(~binary) - 0.5) * (~binary)
    ).astype(np.float32)
    k = config.supersample
    # Average in target-pixel units, then normalise by the target-pixel clamp.
    pooled = d.reshape(config.size, k, config.size, k).mean(axis=(1, 3)) / k
    return np.clip(pooled / config.clamp_px, -1.0, 1.0).astype(np.float32)


class GlyphSDFRenderer:
    """Render one ideograph into a 128² SDF on a supersampled em square."""

    def __init__(
        self,
        font_path: str | Path = DEFAULT_FONT,
        config: SDFConfig | None = None,
    ) -> None:
        self.font_path = Path(font_path)
        self.config = config or SDFConfig()
        with TTFont(self.font_path, lazy=True) as font:
            self.units_per_em = int(font["head"].unitsPerEm)
            self.ascender = int(font["OS/2"].sTypoAscender)
            self.codepoints = frozenset(font.getBestCmap())
        k = self.config.supersample
        self.canvas_size = self.config.size * k
        em_size = (self.config.size - 2 * self.config.margin_px) * k
        self.baseline = (
            self.config.margin_px * k,
            self.config.margin_px * k
            + round(em_size * self.ascender / self.units_per_em),
        )
        self._font = ImageFont.truetype(str(self.font_path), size=em_size)

    def render_mask(self, char: str) -> np.ndarray:
        """Return the thresholded supersampled mask (True means ink)."""
        if len(char) != 1:
            raise ValueError("char must contain exactly one Unicode character")
        image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        ImageDraw.Draw(image).text(
            self.baseline,
            char,
            fill=255,
            font=self._font,
            anchor="ls",
        )
        return np.asarray(image, dtype=np.uint8) >= 128

    def render(self, char: str) -> np.ndarray:
        """Render *char* as a ``(size, size)`` float32 SDF."""
        return mask_to_sdf(self.render_mask(char), self.config)

    def render_codepoint(self, codepoint: int) -> np.ndarray:
        """Render a font-covered codepoint as an SDF."""
        if codepoint not in self.codepoints:
            raise ValueError(f"U+{codepoint:04X} is not covered by {self.font_path}")
        return self.render(chr(codepoint))
