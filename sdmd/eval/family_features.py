"""Frozen glyph feature extraction for the family probe."""

from __future__ import annotations

import copy
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.eval.reader_protocol import sha256_file
from sdmd.model.device import seed_everything
from sdmd.model.pooled_reader import PooledPhonologyReader
from sdmd.types import SyllableInventorySpec


def _inventory_matches(saved: object, inventory: SyllableInventorySpec) -> bool:
    if not isinstance(saved, Mapping):
        return False
    try:
        return (
            tuple(saved["syllables"]) == inventory.syllables
            and tuple(saved["feature_names"]) == inventory.feature_names
            and tuple(saved["feature_cardinalities"]) == inventory.feature_cardinalities
            and torch.equal(torch.as_tensor(saved["feature_table"]).cpu(), inventory.feature_table.cpu())
        )
    except (KeyError, TypeError, ValueError):
        return False


def build_reader(
    inventory: SyllableInventorySpec,
    seed: int,
    *,
    checkpoint: Path | None = None,
    sha256: str | None = None,
    split_sha256: str | None = None,
    reading_loss: str | None = None,
    mandarin_embedding: str | None = None,
) -> PooledPhonologyReader:
    """Build a frozen CPU pooled reader, optionally restoring a guarded checkpoint."""
    if inventory.variety != "mandarin":
        raise ValueError("family features require a Mandarin inventory")
    if reading_loss is not None and reading_loss not in {"set", "hierarchical"}:
        raise ValueError("reading_loss must be 'set' or 'hierarchical'")
    if mandarin_embedding is not None and mandarin_embedding not in {"learned", "compact"}:
        raise ValueError("mandarin_embedding must be 'learned' or 'compact'")
    seed_everything(seed)
    selected_embedding = mandarin_embedding or "learned"
    state = None
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if sha256 is None or split_sha256 is None:
            raise ValueError("checkpoint loading requires expected checkpoint and split SHA-256 values")
        actual_hash = sha256_file(checkpoint)
        if actual_hash != sha256:
            raise ValueError("checkpoint SHA-256 does not match expected value")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            raise ValueError("checkpoint must contain a mapping")
        if state.get("split_sha256") != split_sha256:
            raise ValueError("checkpoint split SHA-256 does not match expected value")
        config = state.get("config", {})
        saved_loss = config.get("reading_loss", "set") if isinstance(config, Mapping) else None
        saved_embedding = config.get("mandarin_embedding", "learned") if isinstance(config, Mapping) else None
        if saved_embedding not in {"learned", "compact"}:
            raise ValueError("checkpoint has an invalid mandarin_embedding setting")
        if mandarin_embedding is not None and saved_embedding != mandarin_embedding:
            raise ValueError("checkpoint mandarin_embedding does not match requested embedding")
        if (not isinstance(config, Mapping) or config.get("model") != "pooled"
                or tuple(config.get("languages", ())) != ("mandarin",)
                or config.get("supervision") != "reading-only"
                or saved_loss not in {"set", "hierarchical"}
                or (reading_loss is not None and saved_loss != reading_loss)):
            raise ValueError("checkpoint must be a pooled, reading-only Mandarin reader")
        selected_embedding = saved_embedding
        if not _inventory_matches(state.get("inventories", {}).get("mandarin"), inventory):
            raise ValueError("checkpoint Mandarin inventory does not match supplied inventory")
        if not isinstance(state.get("model_state"), Mapping):
            raise ValueError("checkpoint is missing model weights")
    reader = PooledPhonologyReader({"mandarin": inventory}, mandarin_embedding=selected_embedding)
    if state is not None:
        reader.load_state_dict(state["model_state"], strict=True)
    reader.eval()
    reader.requires_grad_(False)
    return reader


class _ReaderTail(nn.Module):
    """Independent trainable deep-stage copy mapping stride-eight maps to pooled vectors."""

    def __init__(self, reader: PooledPhonologyReader):
        super().__init__()
        self.stage2 = copy.deepcopy(reader.backbone.stage2)
        self.projection = copy.deepcopy(reader.backbone.projection)
        self.requires_grad_(True)

    def forward(self, spatial: Tensor) -> Tensor:
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if spatial.device.type == "cuda" else nullcontext()
        with amp:
            x = spatial
            for block in self.stage2:
                x = block(x)
            tokens = self.projection(x.flatten(2).transpose(1, 2))
            return tokens.float().mean(dim=1)


def make_tail(reader: PooledPhonologyReader) -> nn.Module:
    """Return a trainable independent copy of the reader's final feature stages."""
    return _ReaderTail(reader)


def extract_features(
    reader: PooledPhonologyReader,
    sdf: Tensor,
    *,
    batch_size: int = 256,
    include_spatial: bool = False,
    include_ink: bool = False,
) -> dict[str, Tensor]:
    """Extract frozen pooled, spatial, and image-derived features."""
    if sdf.ndim != 4 or tuple(sdf.shape[1:]) != (1, 128, 128):
        raise ValueError("sdf must have shape [N, 1, 128, 128]")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = next(reader.parameters()).device
    if sdf.device != device:
        raise ValueError("reader and sdf must be on the same device")

    pooled_parts: list[Tensor] = []
    early_parts: list[Tensor] = []
    late_parts: list[Tensor] = []
    spatial_parts: list[Tensor] = []
    ink_parts: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, len(sdf), batch_size):
            batch = sdf[start:start + batch_size].float()
            if device.type == "cuda":
                batch = batch.contiguous(memory_format=torch.channels_last)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
            with amp:
                x = reader.backbone.stem(batch)
                x = reader.backbone._run(reader.backbone.stage1, x)
                early = F.adaptive_avg_pool2d(x.float(), (2, 2)).flatten(1)
                stride8 = reader.backbone.downsample(x)
                tail_x = reader.backbone._run(reader.backbone.stage2, stride8)
                tokens = reader.backbone.projection(tail_x.flatten(2).transpose(1, 2)).float()
                pooled = tokens.mean(dim=1)
            pooled_parts.append(pooled.float())
            early_parts.append(early.float())
            projected_map = tokens.transpose(1, 2).reshape(-1, 256, 16, 16)
            late_parts.append(F.adaptive_avg_pool2d(projected_map, (2, 2)).flatten(1))
            if include_spatial:
                spatial = stride8.float()
                if device.type == "cuda":
                    spatial = spatial.contiguous(memory_format=torch.channels_last)
                spatial_parts.append(spatial)
            if include_ink:
                ink_parts.append(F.adaptive_avg_pool2d((batch > 0).float(), (32, 32)).flatten(1))

    result = {
        "pooled": torch.cat(pooled_parts) if pooled_parts else sdf.new_empty((0, 256), dtype=torch.float32),
        "early": torch.cat(early_parts) if early_parts else sdf.new_empty((0, 256), dtype=torch.float32),
        "late": torch.cat(late_parts) if late_parts else sdf.new_empty((0, 1024), dtype=torch.float32),
    }
    if include_spatial:
        result["spatial"] = (
            torch.cat(spatial_parts) if spatial_parts
            else sdf.new_empty((0, 192, 16, 16), dtype=torch.float32)
        )
    if include_ink:
        result["ink"] = torch.cat(ink_parts) if ink_parts else sdf.new_empty((0, 1024), dtype=torch.float32)
    return result
