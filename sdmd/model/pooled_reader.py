"""Global-average-pooled baseline sharing the spatial reader backbone."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from sdmd.model.reader import _ReaderHeads
from sdmd.types import ReaderOutput, SyllableInventorySpec


class PooledPhonologyReader(_ReaderHeads):
    def __init__(self, inventories: Mapping[str, SyllableInventorySpec], *, num_semantics: int = 0,
                 supervision: str = "reading-only", mandarin_embedding: str = "learned"):
        super().__init__(inventories, supervision, mandarin_embedding=mandarin_embedding)
        self.spatial = False
        self._init_structural_heads(num_semantics)

    def forward(self, sdf: Tensor) -> ReaderOutput:
        features = self.backbone(sdf)
        pooled = features.mean(dim=1)
        logits = {name: head(pooled) for name, head in self.heads.items()}
        z_sem = pooled if self.supervision == "structured" else None
        logits, strokes = self.add_logits(logits, z_sem, pooled)
        return ReaderOutput(pooled, z_sem, pooled, None, logits, strokes)
