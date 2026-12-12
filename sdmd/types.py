"""Shared data contracts for the v2 glyph and phonology pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor


CHISE_IDS_PATH = Path("data/external/chise_ids.tsv")
CHISE_IDS_COLUMNS = ("codepoint", "char", "ids")
MMAH_DICTIONARY_PATH = Path("data/external/makemeahanzi_dictionary.jsonl")
MMAH_GRAPHICS_PATH = Path("data/external/makemeahanzi_graphics.jsonl")

SPLIT_NAMES = (
    "train",
    "val_in",
    "test_in",
    "val_ood",
    "test_ood",
    "val_untagged",
    "test_untagged",
    "test_strict",
    "quarantine",
    "pilot_heldout",
)


def is_ideograph(codepoint: int) -> bool:
    """Return whether *codepoint* is in the §2.5 CJK unified ranges."""
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0x20000 <= codepoint <= 0x2EBEF
        or 0x30000 <= codepoint <= 0x3134F
    )


@dataclass(frozen=True)
class SDFConfig:
    size: int = 128
    margin_px: int = 8
    supersample: int = 4
    clamp_px: float = 8.0

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.margin_px < 0:
            raise ValueError("margin_px cannot be negative")
        if self.supersample <= 0:
            raise ValueError("supersample must be positive")
        if not isfinite(self.clamp_px) or self.clamp_px <= 0:
            raise ValueError("clamp_px must be finite and positive")
        if 2 * self.margin_px >= self.size:
            raise ValueError("margin_px must leave a non-empty em square")


@dataclass(frozen=True)
class SyllableInventorySpec:
    variety: str
    syllables: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_cardinalities: tuple[int, ...]
    feature_table: Tensor

    def __post_init__(self) -> None:
        if not self.variety:
            raise ValueError("variety must be a non-empty string")
        if not isinstance(self.syllables, tuple):
            raise TypeError("syllables must be a tuple of strings")
        if not all(isinstance(value, str) and value for value in self.syllables):
            raise TypeError("syllables must contain non-empty string identifiers")
        if len(set(self.syllables)) != len(self.syllables):
            raise ValueError("syllables must be unique")
        if not isinstance(self.feature_names, tuple):
            raise TypeError("feature_names must be a tuple of strings")
        if not self.feature_names:
            raise ValueError("at least one feature column is required")
        if not all(isinstance(value, str) and value for value in self.feature_names):
            raise TypeError("feature_names must contain non-empty strings")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        if not isinstance(self.feature_cardinalities, tuple):
            raise TypeError("feature_cardinalities must be a tuple of integers")
        if len(self.feature_names) != len(self.feature_cardinalities):
            raise ValueError("feature names and cardinalities must have equal length")
        if not all(isinstance(value, int) and value > 0 for value in self.feature_cardinalities):
            raise ValueError("feature cardinalities must be positive integers")
        if not isinstance(self.feature_table, Tensor):
            raise TypeError("feature_table must be a torch.Tensor")
        if self.feature_table.dtype != torch.int64:
            raise TypeError("feature_table must have dtype torch.int64")
        expected_shape = (len(self.syllables), len(self.feature_names))
        if tuple(self.feature_table.shape) != expected_shape:
            raise ValueError(f"feature_table must have shape {expected_shape}")
        if self.feature_table.numel():
            if bool((self.feature_table < 0).any()):
                raise ValueError("feature indices cannot be negative")
            for column, cardinality in enumerate(self.feature_cardinalities):
                if bool((self.feature_table[:, column] >= cardinality).any()):
                    raise ValueError(f"feature index in {self.feature_names[column]!r} exceeds cardinality")


@dataclass
class GlyphBatch:
    """Batched inputs and labels with -1 for target padding.

    ``loc_mask`` has shape ``(B, 2)`` for semantic and phonetic targets.
    ``layout_sdf`` and ``layout_mask`` are optional and must be supplied together.
    """

    sdf: Tensor
    codepoint: Tensor
    radical_idx: Tensor
    radical_mask: Tensor
    total_strokes: Tensor
    strokes_mask: Tensor
    mandarin_targets: Tensor
    mandarin_mask: Tensor
    mandarin_primary: Tensor
    cantonese_targets: Tensor
    cantonese_mask: Tensor
    mc_targets: Tensor
    mc_mask: Tensor
    semantic_idx: Tensor
    semantic_mask: Tensor
    loc_targets: Tensor | None
    loc_mask: Tensor
    layout_sdf: Tensor | None
    layout_mask: Tensor | None

    def __post_init__(self) -> None:
        if self.sdf.ndim != 4 or self.sdf.shape[1:] != (1, 128, 128):
            raise ValueError("sdf must have shape (B, 1, 128, 128)")
        batch_size = self.sdf.shape[0]
        if not self.sdf.is_floating_point():
            raise TypeError("sdf must be a floating-point tensor")
        vectors = (
            "codepoint", "radical_idx", "radical_mask", "total_strokes", "strokes_mask",
            "mandarin_mask", "mandarin_primary", "cantonese_mask", "mc_mask",
            "semantic_idx", "semantic_mask",
        )
        for name in vectors:
            value = getattr(self, name)
            if value.ndim != 1 or value.shape[0] != batch_size:
                raise ValueError(f"{name} must have shape (B,)")
        for name in ("radical_mask", "strokes_mask", "mandarin_mask", "cantonese_mask", "mc_mask", "semantic_mask"):
            if getattr(self, name).dtype != torch.bool:
                raise TypeError(f"{name} must have dtype torch.bool")
        if self.loc_targets is not None and tuple(self.loc_targets.shape) != (batch_size, 2, 16, 16):
            raise ValueError("loc_targets must have shape (B, 2, 16, 16)")
        if tuple(self.loc_mask.shape) != (batch_size, 2) or self.loc_mask.dtype != torch.bool:
            raise ValueError("loc_mask must be a boolean tensor with shape (B, 2)")
        for name in ("mandarin_targets", "cantonese_targets", "mc_targets"):
            value = getattr(self, name)
            if value.ndim != 2 or value.shape[0] != batch_size:
                raise ValueError(f"{name} must have shape (B, R)")
        if (self.layout_sdf is None) != (self.layout_mask is None):
            raise ValueError("layout_sdf and layout_mask must either both be present or both be None")
        if self.layout_sdf is not None:
            expected = (batch_size, 1, 128, 128)
            if tuple(self.layout_sdf.shape) != expected or tuple(self.layout_mask.shape) != expected:
                raise ValueError("layout_sdf and layout_mask must have shape (B, 1, 128, 128)")


@dataclass
class ReaderOutput:
    """Reader embeddings, optional spatial maps, and per-task logits."""

    z_phon: Tensor
    z_sem: Tensor | None
    pooled: Tensor
    attn_maps: Tensor | None
    logits: dict[str, Tensor]
    strokes: Tensor

    def __post_init__(self) -> None:
        if self.z_phon.ndim != 2 or self.z_phon.shape[1] != 256:
            raise ValueError("z_phon must have shape (B, 256)")
        batch_size = self.z_phon.shape[0]
        if self.z_sem is not None and tuple(self.z_sem.shape) != (batch_size, 256):
            raise ValueError("z_sem must have shape (B, 256)")
        if tuple(self.pooled.shape) != (batch_size, 256):
            raise ValueError("pooled must have shape (B, 256)")
        if self.attn_maps is not None and tuple(self.attn_maps.shape) != (batch_size, 3, 16, 16):
            raise ValueError("attn_maps must have shape (B, 3, 16, 16)")
        if not isinstance(self.logits, dict) or not all(
            isinstance(name, str)
            and isinstance(value, Tensor)
            and value.ndim >= 1
            and value.shape[0] == batch_size
            for name, value in self.logits.items()
        ):
            raise ValueError("logits must map string names to batched tensors")
        if tuple(self.strokes.shape) != (batch_size,):
            raise ValueError("strokes must have shape (B,)")
