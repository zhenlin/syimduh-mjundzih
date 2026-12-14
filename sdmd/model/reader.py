"""Spatial phonology reader and shared reader objectives."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from sdmd.model.compact_mandarin import CompactMandarinEmbedder
from sdmd.model.phonology_head import SyllableInventoryEmbedder, StructuredSyllableHead
from sdmd.model.positional import SinusoidalPositionEmbedding2D
from sdmd.types import GlyphBatch, ReaderOutput, SyllableInventorySpec

LANGUAGE_WEIGHTS = {"mandarin": 1.0, "cantonese": 0.7, "middle_chinese": 1.0}


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0):
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * x.new_empty(shape).bernoulli_(keep) / keep


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, channels * 4, 1)
        self.contract = nn.Conv2d(channels * 4, channels, 1)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        y = self.contract(F.gelu(self.expand(self.norm(self.depthwise(x)))))
        return x + self.drop_path(y)


class GlyphBackbone(nn.Module):
    """Shared stride-four ConvNeXt backbone yielding 256 spatial tokens."""

    def __init__(self):
        super().__init__()
        self.grad_checkpoint = False
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 3, stride=2, padding=1), LayerNorm2d(64))
        self.stage1 = nn.ModuleList(ConvNeXtBlock(64, 0.05) for _ in range(2))
        self.downsample = nn.Sequential(LayerNorm2d(64), nn.Conv2d(64, 192, 2, stride=2))
        self.stage2 = nn.ModuleList(ConvNeXtBlock(192, p) for p in torch.linspace(0, .1, 6).tolist())
        self.projection = nn.Linear(192, 256)

    def _run(self, blocks, x):
        for block in blocks:
            if self.grad_checkpoint and self.training and blocks is self.stage1:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x

    def forward(self, sdf: Tensor) -> Tensor:
        x = self._run(self.stage1, self.stem(sdf))
        x = self._run(self.stage2, self.downsample(x))
        return self.projection(x.flatten(2).transpose(1, 2))


class TransformerBlock(nn.Module):
    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 1024), nn.GELU(), nn.Linear(1024, dim))
        self.heads = heads

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


class CompetitiveSlots(nn.Module):
    def __init__(self, dim=256, heads=4, iterations=2):
        super().__init__()
        self.dim, self.heads, self.iterations = dim, heads, iterations
        self.queries = nn.Parameter(torch.randn(1, 3, dim) * .02)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.query = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm_tokens, self.norm_slots = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        b, n, d = x.shape
        h, dh = self.heads, d // self.heads
        keys = self.key(self.norm_tokens(x)).view(b, n, h, dh).transpose(1, 2)
        vals = self.value(x).view(b, n, h, dh).transpose(1, 2)
        slots = self.queries.expand(b, -1, -1)
        for _ in range(self.iterations):
            q = self.query(self.norm_slots(slots)).view(b, 3, h, dh).permute(0, 2, 1, 3)
            affinities = torch.einsum('bhkd,bhnd->bhkn', q, keys) / (dh ** .5)
            weights = affinities.softmax(dim=2)
            updates = torch.einsum('bhkn,bhnd->bhkd', weights / (weights.sum(dim=-1, keepdim=True) + 1e-8), vals)
            updates = updates.permute(0, 2, 1, 3).reshape(b, 3, d)
            slots = self.gru(updates.reshape(-1, d), slots.reshape(-1, d)).reshape(b, 3, d)
            slots = slots + self.mlp(slots)
        q = self.query(self.norm_slots(slots)).view(b, 3, h, dh).permute(0, 2, 1, 3)
        weights = (torch.einsum('bhkd,bhnd->bhkn', q, keys) / (dh ** .5)).softmax(dim=2)
        maps = weights.mean(dim=1)
        pooled = torch.einsum('bkn,bnd->bkd', maps, x) / maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return slots + pooled, maps


def _validate_inventories(inventories: Mapping[str, SyllableInventorySpec]) -> None:
    if not inventories:
        raise ValueError("at least one syllable inventory is required")
    unknown = set(inventories) - set(LANGUAGE_WEIGHTS)
    if unknown:
        raise ValueError(f"unsupported language keys: {sorted(unknown)}")
    for language, inventory in inventories.items():
        if inventory.variety != language:
            raise ValueError(f"inventory {language!r} has variety {inventory.variety!r}")


class _ReaderHeads(nn.Module):
    def __init__(self, inventories, supervision, *, mandarin_embedding: str = "learned"):
        super().__init__()
        _validate_inventories(inventories)
        if supervision not in {"reading-only", "structured"}:
            raise ValueError("supervision must be 'reading-only' or 'structured'")
        if mandarin_embedding not in {"learned", "compact"}:
            raise ValueError("mandarin_embedding must be 'learned' or 'compact'")
        if mandarin_embedding == "compact" and "mandarin" not in inventories:
            raise ValueError("compact Mandarin embedding requires a Mandarin inventory")
        self.backbone = GlyphBackbone()
        self.supervision = supervision
        self.heads = nn.ModuleDict()
        for name, inventory in inventories.items():
            if name == "mandarin" and mandarin_embedding == "compact":
                embedder = CompactMandarinEmbedder(inventory)
            else:
                embedder = SyllableInventoryEmbedder.from_inventory(inventory, dim=256)
            self.heads[name] = StructuredSyllableHead(embedder, input_dim=256)

    def _init_structural_heads(self, num_semantics):
        # Initialise after shared layers so matched runs start from the same weights.
        self.semantic_head = self.radical_head = self.stroke_head = None
        if self.supervision == "structured":
            if num_semantics > 0:
                self.semantic_head = nn.Linear(256, num_semantics)
            self.radical_head = nn.Linear(256, 214)
            self.stroke_head = nn.Linear(256, 1)

    def add_logits(self, logits, z_sem, pooled):
        if self.supervision == "structured":
            if self.semantic_head is not None and z_sem is not None:
                logits["semantic"] = self.semantic_head(z_sem)
            logits["radical"] = self.radical_head(pooled)
            strokes = self.stroke_head(pooled).squeeze(-1)
        else:
            strokes = pooled.new_zeros(pooled.shape[0])
        return logits, strokes


class SpatialPhonologyReader(_ReaderHeads):
    def __init__(self, inventories: Mapping[str, SyllableInventorySpec], *, num_semantics: int = 0,
                 supervision: str = "reading-only", mandarin_embedding: str = "learned"):
        super().__init__(inventories, supervision, mandarin_embedding=mandarin_embedding)
        self.spatial = True
        self.position = SinusoidalPositionEmbedding2D(256)
        self.transformer = nn.ModuleList(TransformerBlock() for _ in range(2))
        self.slots = CompetitiveSlots()
        self._init_structural_heads(num_semantics)

    def forward(self, sdf: Tensor) -> ReaderOutput:
        tokens = self.backbone(sdf)
        tokens = tokens + self.position(16, 16, device=tokens.device, dtype=tokens.dtype)[None]
        for block in self.transformer:
            tokens = block(tokens)
        slots, maps = self.slots(tokens)
        z_sem, z_phon = slots[:, 0], slots[:, 1]
        pooled = tokens.mean(dim=1)
        logits = {name: head(z_phon) for name, head in self.heads.items()}
        logits, strokes = self.add_logits(logits, z_sem, pooled)
        return ReaderOutput(z_phon, z_sem if self.supervision == "structured" else None, pooled,
                            maps.reshape(-1, 3, 16, 16), logits, strokes)


def loss_weights(model: nn.Module, *, localisation: bool = True) -> dict[str, float]:
    weights = {name: LANGUAGE_WEIGHTS[name] for name in model.heads}
    if getattr(model, "supervision", "reading-only") == "structured":
        weights.update(radical=.5, strokes=.05)
        if model.semantic_head is not None:
            weights["semantic"] = .3
        if getattr(model, "spatial", False):
            weights["occupancy"] = .1
            if localisation:
                weights["localisation"] = .2
    return weights


def reader_loss(model: nn.Module, output: ReaderOutput, batch: GlyphBatch, *,
                reading_loss: str = "set", localisation: bool = True) -> dict[str, Tensor]:
    weights = loss_weights(model, localisation=localisation)
    losses: dict[str, Tensor] = {}
    for name, head in model.heads.items():
        field = "mc" if name == "middle_chinese" else name
        mode = reading_loss
        if name != "mandarin" and mode in {"hierarchical", "primary-set"}:
            mode = "set"
        losses[name] = head.loss(
            output.logits[name], getattr(batch, f"{field}_targets"),
            getattr(batch, f"{field}_mask"),
            mode=mode, primary_targets=batch.mandarin_primary if mode == "primary-set" else None,
        )
    if getattr(model, "supervision", "reading-only") == "structured":
        if "semantic" in output.logits:
            mask = batch.semantic_mask
            safe = batch.semantic_idx.masked_fill(~mask, 0)
            per_row = F.cross_entropy(output.logits["semantic"], safe, reduction="none")
            losses["semantic"] = (per_row * mask).sum() / mask.sum().clamp_min(1)
        mask = batch.radical_mask
        safe = batch.radical_idx.masked_fill(~mask, 0)
        per_row = F.cross_entropy(output.logits["radical"], safe, reduction="none")
        losses["radical"] = (per_row * mask).sum() / mask.sum().clamp_min(1)
        mask = batch.strokes_mask
        per_row = F.smooth_l1_loss(output.strokes, batch.total_strokes.float(), reduction="none")
        losses["strokes"] = (per_row * mask).sum() / mask.sum().clamp_min(1)
        if output.attn_maps is not None:
            occupancy = F.avg_pool2d((batch.sdf > 0).float(), 8).squeeze(1)
            predicted = output.attn_maps[:, 0].float() + output.attn_maps[:, 1].float()
            with torch.autocast(device_type=predicted.device.type, enabled=False):
                losses["occupancy"] = F.binary_cross_entropy(predicted.clamp(1e-6, 1 - 1e-6), occupancy.float())
            if localisation and batch.loc_targets is not None:
                locmask = batch.loc_mask
                loc_pred = output.attn_maps[:, :2].float()
                with torch.autocast(device_type=loc_pred.device.type, enabled=False):
                    per_slot = F.binary_cross_entropy(loc_pred.clamp(1e-6, 1 - 1e-6), batch.loc_targets.to(loc_pred).float(), reduction="none").mean(dim=(-1, -2))
                    losses["localisation"] = (per_slot * locmask).sum() / locmask.sum().clamp_min(1)
    losses["total"] = sum(weights[name] * value for name, value in losses.items())
    return losses
