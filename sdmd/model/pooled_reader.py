"""Global-average-pooled baseline sharing the spatial reader backbone."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn

from sdmd.model.reader import _ReaderHeads
from sdmd.types import ReaderOutput, SyllableInventorySpec


class PooledPhonologyReader(_ReaderHeads):
    def __init__(self, inventories: Mapping[str, SyllableInventorySpec], *, num_semantics: int = 0,
                 supervision: str = "reading-only", mandarin_embedding: str = "learned",
                 post_pool_mlp: bool = False):
        super().__init__(inventories, supervision, mandarin_embedding=mandarin_embedding)
        self.spatial = False
        self._init_structural_heads(num_semantics)
        self.reading_projection = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.2),
        ) if post_pool_mlp else nn.Identity()

    def forward(self, sdf: Tensor) -> ReaderOutput:
        features = self.backbone(sdf)
        pooled = features.mean(dim=1)
        z_phon = self.reading_projection(pooled)
        logits = {name: head(z_phon) for name, head in self.heads.items()}
        z_sem = pooled if self.supervision == "structured" else None
        logits, strokes = self.add_logits(logits, z_sem, pooled)
        return ReaderOutput(z_phon, z_sem, pooled, None, logits, strokes)
