"""Fixed low-dimensional phonological embeddings for Mandarin syllables."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from sdmd.types import SyllableInventorySpec


_WEIGHTS = {
    "place_idx": 3 / 16,
    "manner_idx": 3 / 16,
    "medial_idx": 1 / 6,
    "nucleus_idx": 1 / 6,
    "coda_idx": 1 / 6,
    "tone_idx": 1 / 8,
}


def _helmert(cardinality: int) -> Tensor:
    """Return an orthonormal basis for the zero-sum subspace of R^k."""
    result = torch.zeros((cardinality, cardinality - 1), dtype=torch.float32)
    for column in range(cardinality - 1):
        width = column + 1
        scale = 1 / math.sqrt(width * (width + 1))
        result[:width, column] = scale
        result[width, column] = -width * scale
    return result


class CompactMandarinEmbedder(nn.Module):
    """Unit vectors whose cosine distance is the sum of mismatched feature weights.

    Each contrast block has row dot products w * (same_category - 1/k).
    One shared coordinate restores the missing sum of w/k for every pair.
    """

    dim = 32

    def __init__(self, inventory: SyllableInventorySpec) -> None:
        super().__init__()
        if not isinstance(inventory, SyllableInventorySpec):
            raise TypeError("inventory must be a SyllableInventorySpec")
        if inventory.variety != "mandarin":
            raise ValueError("CompactMandarinEmbedder only supports Mandarin inventories")
        if set(inventory.feature_names) != _WEIGHTS.keys() | {"initial_idx", "rime_idx"}:
            raise ValueError("inventory must use the full Mandarin feature schema")

        self.feature_names = inventory.feature_names
        self.feature_cardinalities = inventory.feature_cardinalities
        self.num_syllables = len(inventory.syllables)
        self.variety = inventory.variety
        columns = [self.feature_names.index(name) for name in _WEIGHTS]
        coordinate_count = 1 + sum(self.feature_cardinalities[i] - 1 for i in columns)
        if coordinate_count > self.dim:
            raise ValueError(f"compact feature representation needs {coordinate_count} dimensions")
        table = inventory.feature_table.detach().cpu().clone()
        if torch.unique(table[:, columns], dim=0).shape[0] != self.num_syllables:
            raise ValueError("selected Mandarin features do not distinguish every inventory syllable")

        self.register_buffer("feature_table", table)
        self.register_buffer("_limits", torch.tensor(self.feature_cardinalities), persistent=False)
        self._contrasts = {}
        shared = 0.0
        for index, (name, weight) in zip(columns, _WEIGHTS.items(), strict=True):
            cardinality = self.feature_cardinalities[index]
            shared += weight / cardinality
            buffer_name = f"contrast_{name.removesuffix('_idx')}"
            self.register_buffer(buffer_name, _helmert(cardinality) * math.sqrt(weight))
            self._contrasts[buffer_name] = index
        self.register_buffer("shared_coordinate", torch.tensor(math.sqrt(shared), dtype=torch.float32))
        self.register_buffer("inventory_vectors", self._encode(table))

    def _encode(self, features: Tensor) -> Tensor:
        parts = [self.shared_coordinate.expand(*features.shape[:-1], 1)]
        for buffer_name, index in self._contrasts.items():
            parts.append(getattr(self, buffer_name)[features[..., index]])
        encoded = torch.cat(parts, dim=-1)
        return torch.nn.functional.pad(encoded, (0, self.dim - encoded.shape[-1]))

    def forward(self, feature_table: Tensor | None = None) -> Tensor:
        """Return fixed vectors in inventory order, or encode a supplied full table."""
        if feature_table is None:
            return self.inventory_vectors
        return self.embed_from_features(feature_table)

    def embed_from_features(self, feature_tuple: Sequence[int] | Tensor) -> Tensor:
        """Embed one full-schema tuple or a batch with arbitrary leading dimensions."""
        features = torch.as_tensor(feature_tuple)
        if features.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("feature tuples must contain integer indices")
        if features.ndim < 1 or features.shape[-1] != len(self.feature_names):
            raise ValueError(f"feature tuples must end with {len(self.feature_names)} full-schema values")
        features = features.to(device=self.feature_table.device, dtype=torch.long)
        if ((features < 0) | (features >= self._limits)).any():
            raise ValueError("feature values are out of range")
        return self._encode(features)

    @property
    def residual_penalty(self) -> Tensor:
        """Scalar zero for compatibility with learned-residual phonology heads."""
        return self.shared_coordinate.new_zeros(())
