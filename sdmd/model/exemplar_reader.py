"""Exemplar-augmented reader wrapping a frozen parametric phonology reader."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.types import ReaderOutput


class ExemplarAugmentedReader(nn.Module):
    """Combine a parametric syllable head with training-cluster exemplar memory."""

    def __init__(
        self,
        base_reader: nn.Module,
        *,
        num_clusters: int,
        num_syllables: int,
        variety: str = "mandarin",
    ) -> None:
        super().__init__()
        if isinstance(num_clusters, bool) or not isinstance(num_clusters, int) or num_clusters < 0:
            raise ValueError("num_clusters must be a non-negative integer")
        if isinstance(num_syllables, bool) or not isinstance(num_syllables, int) or num_syllables < 1:
            raise ValueError("num_syllables must be a positive integer")
        if not hasattr(base_reader, "heads") or variety not in base_reader.heads:
            raise ValueError(f"variety {variety!r} is not present in base_reader.heads")

        self.base_reader = base_reader
        self.variety = variety
        self.num_clusters = int(num_clusters)
        self.num_syllables = int(num_syllables)
        self.spatial = getattr(base_reader, "spatial", False)
        self.supervision = getattr(base_reader, "supervision", "reading-only")

        self.register_buffer(
            "exemplar_centroids",
            torch.zeros((self.num_clusters, 256), dtype=torch.float32),
        )
        self.register_buffer(
            "exemplar_probs",
            torch.full((self.num_clusters, self.num_syllables), 1.0 / self.num_syllables, dtype=torch.float32),
        )
        self.register_buffer("head_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("mem_temperature", torch.tensor(25.0, dtype=torch.float32))
        self.register_buffer("gate_threshold", torch.tensor(0.65, dtype=torch.float32))
        self.register_buffer("gate_slope", torch.tensor(15.0, dtype=torch.float32))
        self.register_buffer("alpha_min", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("alpha_max", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("top_k", torch.tensor(32, dtype=torch.int64))

    @property
    def heads(self):
        return self.base_reader.heads

    @property
    def backbone(self):
        return self.base_reader.backbone

    def forward(self, sdf: Tensor) -> ReaderOutput:
        base_out = self.base_reader(sdf)
        raw_logits = base_out.logits[self.variety].float()
        p_head = F.softmax(raw_logits / self.head_temperature.float().clamp_min(1e-4), dim=-1)
        if self.num_clusters == 0 or (float(self.alpha_max) <= 0.0 and float(self.alpha_min) <= 0.0):
            p_comb = p_head
        else:
            z_hat = F.normalize(base_out.z_phon.float(), dim=-1, eps=1e-8)
            centroids = F.normalize(self.exemplar_centroids.float(), dim=-1, eps=1e-8)
            sims = z_hat @ centroids.T
            k = max(1, min(int(self.top_k.item()), self.num_clusters))
            top_sims, top_idx = torch.topk(sims, k=k, dim=-1)
            weights = F.softmax(self.mem_temperature.float() * top_sims, dim=-1)
            neighbour_probs = self.exemplar_probs.float()[top_idx]
            p_mem = torch.einsum("bk,bks->bs", weights, neighbour_probs)
            s_max = top_sims[:, 0]
            gate = torch.sigmoid(self.gate_slope.float() * (s_max - self.gate_threshold.float()))
            a_min = self.alpha_min.float().clamp(0.0, 1.0)
            a_max = torch.maximum(a_min, self.alpha_max.float().clamp(0.0, 1.0))
            alpha = (a_min + (a_max - a_min) * gate).unsqueeze(-1)
            p_comb = (1.0 - alpha) * p_head + alpha * p_mem
            p_comb = p_comb / p_comb.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        logits = dict(base_out.logits)
        logits[self.variety] = p_comb.clamp_min(1e-30).log()
        return ReaderOutput(
            base_out.z_phon,
            base_out.z_sem,
            base_out.pooled,
            base_out.attn_maps,
            logits,
            base_out.strokes,
        )
