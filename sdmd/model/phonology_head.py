"""Structured syllable embeddings and open-vocabulary scoring heads."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.model.compact_mandarin import CompactMandarinEmbedder
from sdmd.types import SyllableInventorySpec


HIERARCHICAL_WEIGHTS = {"exact": 1.0, "toneless": 0.5, "place_rime": 0.25, "rime": 0.125}


def feature_marginals(probabilities: Tensor, feature_ids: Tensor, cardinality: int) -> Tensor:
    """Sum syllable probabilities by feature, e.g. by rime for readability."""
    if probabilities.ndim != 2 or feature_ids.shape != (probabilities.shape[1],):
        raise ValueError("expected probabilities (B, S) and feature IDs (S,)")
    indices = feature_ids.to(device=probabilities.device, dtype=torch.long)
    mass = probabilities.new_zeros((len(probabilities), cardinality))
    return mass.scatter_add_(1, indices.expand_as(probabilities), probabilities)


def normalised_entropy(probabilities: Tensor) -> Tensor:
    """Return H(p) / log(K) along the final axis, including zero-mass bins."""
    k = probabilities.shape[-1]
    if k <= 1:
        return probabilities.new_zeros(probabilities.shape[:-1])
    p = probabilities.float()
    return -(p * p.clamp_min(1e-30).log()).sum(dim=-1) / math.log(k)


class SyllableInventoryEmbedder(nn.Module):
    """Compose phonological feature embeddings with a learned syllable residual."""

    def __init__(
        self,
        num_syllables: int,
        feature_cardinalities: Sequence[int],
        dim: int = 256,
        residual_dropout: float = 0.2,
        residual_drop_prob: float = 0.0,
        feature_table: Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_syllables < 0:
            raise ValueError("num_syllables cannot be negative")
        if not feature_cardinalities or any(cardinality < 1 for cardinality in feature_cardinalities):
            raise ValueError("feature_cardinalities must contain positive sizes")
        if dim < 1:
            raise ValueError("dim must be positive")
        if not 0 <= residual_dropout < 1 or not 0 <= residual_drop_prob <= 1:
            raise ValueError("residual_dropout must be in [0, 1) and residual_drop_prob in [0, 1]")
        self.num_syllables = num_syllables
        self.variety: str | None = None
        self.feature_names: tuple[str, ...] = ()
        self.feature_cardinalities = tuple(int(c) for c in feature_cardinalities)
        self.dim = dim
        self.residual_drop_prob = float(residual_drop_prob)
        self.feature_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, dim) for cardinality in self.feature_cardinalities
        )
        self.E_syll = nn.Embedding(num_syllables, dim) if num_syllables else None
        self.residual_dropout = nn.Dropout(residual_dropout)
        self.norm = nn.LayerNorm(dim)
        if feature_table is not None:
            self.set_feature_table(feature_table)
        else:
            self.register_buffer("feature_table", None, persistent=False)

    @classmethod
    def from_inventory(
        cls,
        inventory: SyllableInventorySpec,
        *,
        dim: int = 256,
        residual_dropout: float = 0.2,
        residual_drop_prob: float = 0.0,
    ) -> SyllableInventoryEmbedder:
        embedder = cls(
            len(inventory.syllables),
            inventory.feature_cardinalities,
            dim=dim,
            residual_dropout=residual_dropout,
            residual_drop_prob=residual_drop_prob,
            feature_table=inventory.feature_table,
        )
        embedder.variety = inventory.variety
        embedder.feature_names = inventory.feature_names
        return embedder

    def set_feature_table(self, feature_table: Tensor) -> None:
        if feature_table.dtype != torch.int64:
            raise TypeError("feature_table must have dtype torch.int64")
        if tuple(feature_table.shape) != (self.num_syllables, len(self.feature_cardinalities)):
            raise ValueError("feature_table shape does not match the inventory")
        if feature_table.numel():
            for column, cardinality in enumerate(self.feature_cardinalities):
                if bool((feature_table[:, column] < 0).any()) or bool(
                    (feature_table[:, column] >= cardinality).any()
                ):
                    raise ValueError(f"feature index in column {column} is out of range")
        self.register_buffer("feature_table", feature_table.detach().clone(), persistent=True)

    def _feature_sum(self, features: Tensor) -> Tensor:
        if features.shape[-1] != len(self.feature_embeddings):
            raise ValueError(f"feature tuples must end with {len(self.feature_embeddings)} values")
        device = self.feature_embeddings[0].weight.device
        features = features.to(device=device, dtype=torch.long)
        result = None
        for column, embedding in enumerate(self.feature_embeddings):
            indices = features[..., column]
            value = embedding(indices)
            result = value if result is None else result + value
        assert result is not None
        return result

    def _add_residual(self, composed: Tensor, indices: Tensor | None, known_mask: Tensor | None = None) -> Tensor:
        if self.E_syll is None or indices is None:
            return composed
        indices = indices.to(device=self.E_syll.weight.device, dtype=torch.long)
        residual = self.residual_dropout(self.E_syll(indices))
        if self.training and self.residual_drop_prob:
            keep = torch.rand((*indices.shape, 1), device=residual.device) >= self.residual_drop_prob
            residual = residual * keep
        if known_mask is not None:
            residual = residual * known_mask.to(device=residual.device, dtype=residual.dtype).unsqueeze(-1)
        return composed + residual

    def forward(self, feature_table: Tensor | None = None) -> Tensor:
        """Return embeddings for all inventory entries in table order."""
        table = feature_table if feature_table is not None else self.feature_table
        if table is None:
            raise ValueError("provide a feature_table at construction or call time")
        table = table.to(device=self.feature_embeddings[0].weight.device, dtype=torch.long)
        if table.shape != (self.num_syllables, len(self.feature_embeddings)):
            raise ValueError("feature_table shape does not match the inventory")
        composed = self._feature_sum(table)
        indices = torch.arange(self.num_syllables, device=composed.device)
        composed = self._add_residual(composed, indices)
        return self.norm(composed)

    def embed_from_features(
        self,
        feature_tuple: Sequence[int] | Tensor,
        *,
        syllable_indices: Tensor | None = None,
        known_mask: Tensor | None = None,
    ) -> Tensor:
        """Embed arbitrary feature tuples; unknown syllables have zero residual.

        ``syllable_indices`` may identify inventory members. When omitted, or
        where ``known_mask`` is false, the per-syllable residual is zero.
        """
        features = torch.as_tensor(feature_tuple, dtype=torch.long)
        if features.ndim == 1:
            features = features.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        composed = self._feature_sum(features)
        if syllable_indices is not None:
            indices = torch.as_tensor(syllable_indices, device=composed.device, dtype=torch.long)
            if indices.shape != composed.shape[:-1]:
                raise ValueError("syllable_indices must match the feature tuple batch dimensions")
            if known_mask is not None:
                if known_mask.shape != indices.shape:
                    raise ValueError("known_mask and syllable_indices must have the same shape")
                indices = indices.masked_fill(~known_mask.to(device=indices.device, dtype=torch.bool), 0)
            composed = self._add_residual(composed, indices, known_mask)
        elif known_mask is not None:
            raise ValueError("known_mask requires syllable_indices")
        embedded = self.norm(composed)
        return embedded.squeeze(0) if squeeze else embedded

    @property
    def residual_penalty(self) -> Tensor:
        """Mean squared residual, suitable for the specified 1e-2 decay."""
        if self.E_syll is None:
            return self.norm.weight.new_zeros(())
        return self.E_syll.weight.square().mean()


class StructuredSyllableHead(nn.Module):
    """Temperature-scaled cosine scores, marginal loss and open-vocabulary queries."""

    def __init__(
        self,
        embedder: SyllableInventoryEmbedder | CompactMandarinEmbedder,
        *,
        input_dim: int | None = None,
        initial_temperature: float = 10.0,
        max_temperature: float = 50.0,
    ) -> None:
        super().__init__()
        if initial_temperature <= 0 or max_temperature < initial_temperature:
            raise ValueError("temperature bounds must be positive and ordered")
        self.embedder = embedder
        self.input_dim = embedder.dim if input_dim is None else input_dim
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive")
        self.input_projection = (
            nn.Linear(self.input_dim, embedder.dim)
            if self.input_dim != embedder.dim
            else None
        )
        self.log_temperature = nn.Parameter(torch.tensor(math.log(initial_temperature)))
        self.membership_bias = nn.Parameter(
            torch.tensor(-math.log(max(1, embedder.num_syllables)), dtype=torch.float32)
        )
        self.max_temperature = float(max_temperature)

    @property
    def temperature(self) -> Tensor:
        return self.log_temperature.clamp(max=math.log(self.max_temperature)).exp().clamp(max=self.max_temperature)

    def score_embeddings(self, z_phon: Tensor, embeddings: Tensor) -> Tensor:
        if z_phon.ndim != 2 or z_phon.shape[-1] != self.input_dim:
            raise ValueError(f"z_phon must have shape (B, {self.input_dim})")
        if embeddings.ndim != 2 or embeddings.shape[-1] != self.embedder.dim:
            raise ValueError(f"embeddings must have shape (K, {self.embedder.dim})")
        if self.input_projection is not None:
            z_phon = self.input_projection(z_phon)
        queries = F.normalize(z_phon, dim=-1, eps=1e-8)
        candidates = F.normalize(embeddings, dim=-1, eps=1e-8)
        return self.temperature * queries @ candidates.T

    def forward(self, z_phon: Tensor) -> Tensor:
        return self.score_embeddings(z_phon, self.embedder())

    def score_candidates(self, z_phon: Tensor, feature_tuples: Sequence[Sequence[int]] | Tensor) -> Tensor:
        features = torch.as_tensor(feature_tuples, dtype=torch.long)
        if features.ndim == 1:
            features = features.unsqueeze(0)
        embeddings = self.embedder.embed_from_features(features)
        return self.score_embeddings(z_phon, embeddings)

    def membership_logits(self, logits: Tensor) -> Tensor:
        """Apply the learnable prior correction used only by membership BCE."""
        # Promote before adding: rounding a small learned bias down to bf16 can
        # erase it, especially as optimisation approaches cancellation.
        return logits.float() + self.membership_bias.float().to(device=logits.device)

    @staticmethod
    def marginal_nll(logits: Tensor, targets: Tensor, has_label: Tensor, *,
                     primary_targets: Tensor | None = None) -> Tensor:
        """Set NLL, optionally averaged with primary NLL on rows with a primary."""
        if logits.ndim != 2 or targets.ndim != 2 or targets.shape[0] != logits.shape[0]:
            raise ValueError("logits and targets must have shapes (B,K) and (B,R)")
        if has_label.shape != (logits.shape[0],) or has_label.dtype != torch.bool:
            raise ValueError("has_label must be a boolean tensor with shape (B,)")
        targets = targets.to(device=logits.device, dtype=torch.long)
        has_label = has_label.to(device=logits.device)
        valid = targets >= 0
        if primary_targets is not None:
            if primary_targets.shape != has_label.shape:
                raise ValueError("primary_targets must have shape (B,)")
            if logits.dtype in (torch.float16, torch.bfloat16):
                logits = logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        safe_targets = targets.clamp_min(0)
        selected = log_probs.gather(1, safe_targets)
        # Keep the logsumexp derivative defined even for fully padded rows.
        selected = selected.masked_fill(~valid, -torch.inf).masked_fill(~has_label[:, None], 0)
        row_nll = -torch.logsumexp(selected, dim=1).masked_fill(~has_label, 0)
        if primary_targets is not None:
            # Combine before reduction so a missing primary leaves the row's
            # weight and its full set objective unchanged.
            primary = primary_targets.to(device=logits.device, dtype=torch.long)
            use_primary = has_label & (primary >= 0)
            index = primary.masked_fill(~use_primary, 0)
            primary_nll = -log_probs.gather(1, index[:, None]).squeeze(1)
            row_nll = torch.where(use_primary, 0.5 * (row_nll + primary_nll), row_nll)
        return row_nll.sum() / has_label.sum().clamp_min(1)

    @staticmethod
    def membership_loss(logits: Tensor, targets: Tensor, has_label: Tensor) -> Tensor:
        """Sum independent per-syllable BCE, averaged over labelled rows.

        The supplied logits may already contain a learned membership bias.
        Labels are float32 and duplicate target indices count as one positive.
        """
        if logits.ndim != 2 or targets.ndim != 2 or targets.shape[0] != logits.shape[0]:
            raise ValueError("logits and targets must have shapes (B,K) and (B,R)")
        if has_label.shape != (logits.shape[0],) or has_label.dtype != torch.bool:
            raise ValueError("has_label must be a boolean tensor with shape (B,)")
        has_label = has_label.to(device=logits.device)
        targets = targets.to(device=logits.device, dtype=torch.long)
        valid = targets >= 0
        scores = logits.float()
        labels = torch.zeros_like(scores)
        labels.scatter_add_(1, targets.clamp_min(0), valid.to(dtype=torch.float32))
        labels.clamp_(max=1.0)
        per_element = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
        per_row = per_element.sum(dim=1)
        mask = has_label.to(dtype=torch.float32)
        return (per_row * mask).sum() / mask.sum().clamp_min(1)

    def hierarchical_loss(self, logits: Tensor, targets: Tensor, has_label: Tensor) -> Tensor:
        """Weighted union-mass NLL over Mandarin phonological abstractions."""
        table = self.embedder.feature_table
        names = self.embedder.feature_names
        if self.embedder.variety != "mandarin" or table is None:
            raise ValueError("hierarchical loss requires a Mandarin inventory")
        required = ("initial_idx", "place_idx", "rime_idx")
        if not all(name in names for name in required):
            raise ValueError("Mandarin hierarchy requires initial_idx, place_idx and rime_idx")
        if logits.ndim != 2 or logits.shape[1] != self.embedder.num_syllables:
            raise ValueError("hierarchical logits must have shape (B, inventory syllables)")
        if targets.ndim != 2 or targets.shape[0] != logits.shape[0]:
            raise ValueError("targets must have shape (B, R) matching logits")
        if has_label.shape != (logits.shape[0],) or has_label.dtype != torch.bool:
            raise ValueError("has_label must be a boolean tensor with shape (B,)")

        targets = targets.to(device=logits.device, dtype=torch.long)
        valid = targets >= 0
        labelled = has_label.to(logits.device) & valid.any(dim=1)
        safe_targets = targets.clamp_min(0)
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        log_probs = F.log_softmax(logits, dim=1, dtype=dtype)

        # Pack each joint feature tuple into one ID. Only syllables in the
        # inventory can contribute probability, even for polyphonic targets.
        initial, place, rime = (names.index(name) for name in required)
        sizes = self.embedder.feature_cardinalities
        table = table.to(logits.device)
        finals = table[:, rime]
        levels = (
            ("exact", torch.arange(len(table), device=logits.device), len(table)),
            ("toneless", table[:, initial] * sizes[rime] + finals, sizes[initial] * sizes[rime]),
            ("place_rime", table[:, place] * sizes[rime] + finals, sizes[place] * sizes[rime]),
            ("rime", finals, sizes[rime]),
        )
        per_row = log_probs.new_zeros(logits.shape[0])
        for name, groups, count in levels:
            hits = torch.zeros((len(logits), count), device=logits.device, dtype=torch.int32)
            hits.scatter_add_(1, groups[safe_targets], valid.int())
            # Include every syllable on unlabelled rows so logsumexp has a
            # defined gradient even when the target tensor has zero columns.
            compatible = (hits.index_select(1, groups) > 0) | ~labelled[:, None]
            mass = torch.logsumexp(log_probs.masked_fill(~compatible, -torch.inf), dim=1)
            per_row = per_row - HIERARCHICAL_WEIGHTS[name] * mass
        return per_row.masked_fill(~labelled, 0).sum() / labelled.sum().clamp_min(1)

    def loss(
        self,
        logits: Tensor,
        targets: Tensor,
        has_label: Tensor,
        *,
        mode: str = "set",
        primary_targets: Tensor | None = None,
        residual_weight_decay: float = 1e-2,
    ) -> Tensor:
        if mode == "set":
            data_loss = self.marginal_nll(logits, targets, has_label)
        elif mode == "primary-set":
            data_loss = self.marginal_nll(logits, targets, has_label, primary_targets=primary_targets)
        elif mode == "membership":
            data_loss = self.membership_loss(self.membership_logits(logits), targets, has_label)
        elif mode == "hierarchical":
            data_loss = self.hierarchical_loss(logits, targets, has_label)
        else:
            raise ValueError("mode must be 'set', 'primary-set', 'membership' or 'hierarchical'")
        return data_loss + residual_weight_decay * self.embedder.residual_penalty
