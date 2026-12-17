"""Part-library autoencoder: every glyph is a union of boxed prototypes from one shared library (PL-1).

A glyph ``x`` is an SDF over ``128 x 128`` with values in ``[-1, 1]``: ink is
positive and the background is ``-1``. ``K`` slots each carry a box in glyph
coordinates, select one of ``M`` learned ``S x S`` prototypes from a shared
library, and render it into the box. The gated slots are combined by a hard
max. Nothing here reads IDS, Make Me a Hanzi or layout templates.

Coordinates are normalised to ``[-1, 1]`` with ``align_corners=False``. A box is
``(cx, cy, sx, sy)``: the canonical point ``v`` in ``[-1, 1]^2`` is read from
glyph point ``c + s * v``, so ``s = 1`` covers the whole canvas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.model.device import resolve_amp_dtype

GLYPH_SIZE = 128
BOX_MIN_SIZE = 0.12
BOX_MAX_SIZE = 1.0
PRESENCE_MODES = ("all", "hard")
# Prototype initialisation and restart clamp, so atanh stays finite.
_CLAMP = 0.97
_FOURIER_FREQUENCIES = (1.0, 2.0, 4.0, 8.0)


def _affine_crop(boxes: Tensor) -> Tensor:
    """Return the ``theta`` that maps canonical coordinates into the glyph: ``u = c + s v``."""
    cx, cy, sx, sy = boxes.unbind(-1)
    zero = torch.zeros_like(cx)
    return torch.stack([torch.stack([sx, zero, cx], -1), torch.stack([zero, sy, cy], -1)], -2)


def _affine_render(boxes: Tensor) -> Tensor:
    """Return the ``theta`` that maps glyph coordinates back to canonical: ``v = (u - c) / s``."""
    cx, cy, sx, sy = boxes.unbind(-1)
    zero = torch.zeros_like(cx)
    return torch.stack(
        [torch.stack([1.0 / sx, zero, -cx / sx], -1), torch.stack([zero, 1.0 / sy, -cy / sy], -1)], -2
    )


def boxes_from_raw(raw: Tensor, *, min_size: float = BOX_MIN_SIZE, max_size: float = BOX_MAX_SIZE) -> Tensor:
    """Map raw ``(..., 4)`` logits to boxes: centres ``tanh``, sizes ``min + (max - min) sigmoid``."""
    centre = torch.tanh(raw[..., :2])
    size = min_size + (max_size - min_size) * torch.sigmoid(raw[..., 2:])
    return torch.cat([centre, size], dim=-1)


def crop_glyph(sdf: Tensor, boxes: Tensor, size: int) -> Tensor:
    """Sample each box of ``boxes`` ``(B, K, 4)`` from ``sdf`` ``(B, 1, H, W)`` into a ``size`` square frame.

    Returns ``(B, K, 1, size, size)``. Samples outside the canvas take the
    background value ``-1``, because the glyph is shifted by one before the
    zero-padded sampling and shifted back afterwards.
    """
    if sdf.ndim != 4 or sdf.shape[1] != 1:
        raise ValueError(f"sdf must have shape (B, 1, H, W), got {tuple(sdf.shape)}")
    if boxes.ndim != 3 or boxes.shape[-1] != 4 or boxes.shape[0] != sdf.shape[0]:
        raise ValueError(f"boxes must have shape (B, K, 4) matching sdf, got {tuple(boxes.shape)}")
    batch, slots = boxes.shape[:2]
    height, width = sdf.shape[-2:]
    grid = F.affine_grid(_affine_crop(boxes.reshape(batch * slots, 4).float()),
                         (batch * slots, 1, size, size), align_corners=False)
    source = (sdf.float() + 1.0)[:, None].expand(batch, slots, 1, height, width)
    source = source.reshape(batch * slots, 1, height, width)
    sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (sampled - 1.0).reshape(batch, slots, 1, size, size)


def render_parts(prototypes: Tensor, boxes: Tensor, out_size: int = GLYPH_SIZE) -> Tensor:
    """Render prototypes ``(B, K, 1, S, S)`` into their boxes; returns ``(B, K, 1, out, out)``.

    Outside the box the output is exactly ``-1``. Gradients reach the boxes and
    the prototypes.
    """
    batch, slots = boxes.shape[:2]
    size = prototypes.shape[-1]
    grid = F.affine_grid(_affine_render(boxes.reshape(batch * slots, 4).float()),
                         (batch * slots, 1, out_size, out_size), align_corners=False)
    source = prototypes.reshape(batch * slots, 1, size, size).float() + 1.0
    rendered = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False) - 1.0
    return rendered.reshape(batch, slots, 1, out_size, out_size)


def select_prototypes(crops: Tensor, prototypes: Tensor) -> tuple[Tensor, Tensor]:
    """Return the nearest prototype per crop and its mean squared distance.

    ``crops`` is ``(B, K, ...)`` and ``prototypes`` is ``(M, 1, S, S)``. Both are
    detached and computed in float32 as ``(||C||^2 - 2 C.P + ||P||^2) / S^2``,
    clamped at zero. Returns ``choice`` ``(B, K)`` int64 and ``distance`` ``(B, K)``.
    """
    crop_flat = crops.detach().float().reshape(crops.shape[0], crops.shape[1], -1)
    proto_flat = prototypes.detach().float().reshape(prototypes.shape[0], -1)
    pixels = crop_flat.shape[-1]
    crop_norm = (crop_flat * crop_flat).sum(dim=-1)
    proto_norm = (proto_flat * proto_flat).sum(dim=-1)
    cross = crop_flat @ proto_flat.t()
    distances = ((crop_norm[..., None] - 2.0 * cross + proto_norm) / pixels).clamp_min(0.0)
    distance, choice = distances.min(dim=-1)
    return choice.long(), distance


class _ResidualBlock(nn.Module):
    """GroupNorm(8), SiLU, conv3x3, twice, with an identity skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


def _logit(p: Tensor) -> Tensor:
    return torch.log(p) - torch.log1p(-p)


def _fourier_features(grid: int) -> Tensor:
    """Fixed 2D Fourier features ``(grid*grid, 16)`` of the token centres in ``[-1, 1]^2``."""
    centres = -1.0 + (2.0 * torch.arange(grid, dtype=torch.float32) + 1.0) / grid
    rows, cols = torch.meshgrid(centres, centres, indexing="ij")
    features = []
    for coordinate in (rows.reshape(-1), cols.reshape(-1)):
        for frequency in _FOURIER_FREQUENCIES:
            angle = math.pi * frequency * coordinate
            features.append(torch.sin(angle))
            features.append(torch.cos(angle))
    return torch.stack(features, dim=-1)


class BoxEncoder(nn.Module):
    """Convolutional encoder with ``K`` learned queries that predicts boxes and presence logits."""

    def __init__(
        self,
        num_slots: int,
        *,
        dim: int = 256,
        heads: int = 8,
        ffn: int = 1024,
        layers: int = 3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.conv_in = nn.Conv2d(4, 64, 3, padding=1)
        self.stage64 = nn.Sequential(_ResidualBlock(64), _ResidualBlock(64))
        self.down32 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.stage32 = nn.Sequential(_ResidualBlock(128), _ResidualBlock(128))
        self.down16 = nn.Conv2d(128, dim, 3, stride=2, padding=1)
        self.stage16 = nn.Sequential(_ResidualBlock(dim), _ResidualBlock(dim))
        self.register_buffer("fourier", _fourier_features(16), persistent=False)
        self.position = nn.Linear(self.fourier.shape[-1], dim)
        self.queries = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.decoder = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(dim, heads, ffn, dropout=0.0, batch_first=True, norm_first=True)
                for _ in range(layers)
            ]
        )
        self.box_head = nn.Linear(dim, 4)
        self.presence_head = nn.Linear(dim, 1)
        # Raw base boxes: centres tanh(raw) ~ U(-0.5, 0.5), sizes ~ U(0.35, 0.8), seeded.
        generator = torch.Generator().manual_seed(seed)
        centres = torch.rand((num_slots, 2), generator=generator) - 0.5
        sizes = 0.35 + 0.45 * torch.rand((num_slots, 2), generator=generator)
        base = torch.cat([torch.atanh(centres), _logit((sizes - BOX_MIN_SIZE) / (BOX_MAX_SIZE - BOX_MIN_SIZE))],
                         dim=-1)
        self.base_boxes = nn.Parameter(base)
        with torch.no_grad():
            nn.init.zeros_(self.box_head.weight)
            nn.init.zeros_(self.box_head.bias)
            self.presence_head.weight.mul_(0.01)
            self.presence_head.bias.fill_(2.0)

    def forward(self, sdf: Tensor) -> tuple[Tensor, Tensor]:
        """Return raw boxes ``(B, K, 4)`` and presence logits ``(B, K)``."""
        h = self.conv_in(F.pixel_unshuffle(sdf, 2))
        h = self.stage64(h)
        h = self.stage32(self.down32(h))
        h = self.stage16(self.down16(h))
        tokens = h.flatten(2).transpose(1, 2) + self.position(self.fourier)
        queries = self.queries.unsqueeze(0).expand(sdf.shape[0], -1, -1)
        for layer in self.decoder:
            queries = layer(queries, tokens)
        raw = self.base_boxes.unsqueeze(0) + self.box_head(queries)
        return raw, self.presence_head(queries).squeeze(-1)


class PrototypeLibrary(nn.Module):
    """``M`` prototypes ``P = tanh(W)`` with ``W`` of shape ``(M, 1, S, S)``."""

    def __init__(self, num_prototypes: int = 1024, size: int = 64) -> None:
        super().__init__()
        self.size = size
        self.weight = nn.Parameter(torch.zeros(num_prototypes, 1, size, size))

    @property
    def num_prototypes(self) -> int:
        return int(self.weight.shape[0])

    def prototypes(self) -> Tensor:
        return torch.tanh(self.weight)

    @torch.no_grad()
    def initialise(self, glyphs: Tensor, generator: torch.Generator) -> None:
        """Seed each prototype from a random training glyph at a random box (centre and size uniform)."""
        count = self.num_prototypes
        index = torch.randint(0, glyphs.shape[0], (count,), generator=generator)
        centres = torch.rand((count, 2), generator=generator) * 1.2 - 0.6
        sizes = 0.3 + 0.7 * torch.rand((count, 2), generator=generator)
        boxes = torch.cat([centres, sizes], dim=-1).to(glyphs.device)
        sdf = glyphs[index.to(glyphs.device)].float()
        crops = crop_glyph(sdf, boxes[:, None], self.size).reshape(count, 1, self.size, self.size)
        self.weight.copy_(torch.atanh(crops.clamp(-_CLAMP, _CLAMP)))


@dataclass
class PartLibraryOutput:
    """Forward results. ``z`` is the gating value; ``present`` is its detached hard counterpart."""

    recon: Tensor  # (B, 1, 128, 128)
    parts: Tensor  # (B, K, 128, 128), gated slot renderings
    rendered: Tensor  # (B, K, 128, 128), ungated slot renderings
    boxes: Tensor  # (B, K, 4)
    presence: Tensor  # (B, K) probability sigmoid(logit)
    presence_logits: Tensor  # (B, K)
    z: Tensor  # (B, K) gating value used in the union (equal to ``present``)
    present: Tensor  # (B, K) hard presence, no gradient (all ones during warm-up)
    choice: Tensor  # (B, K) int64 prototype index
    crops: Tensor  # (B, K, 1, S, S) glyph crops (carry gradient to the boxes)
    selected: Tensor  # (B, K, 1, S, S) selected prototypes (carry gradient to the library)
    distance: Tensor  # (B, K) detached selection distance


class PartLibraryAutoencoder(nn.Module):
    """Explain a glyph as the hard-max union of ``K`` boxed prototypes from a shared library."""

    def __init__(self, num_prototypes: int = 1024, prototype_size: int = 64, num_slots: int = 6,
                 *, seed: int = 0) -> None:
        super().__init__()
        self.library = PrototypeLibrary(num_prototypes, prototype_size)
        self.encoder = BoxEncoder(num_slots, seed=seed)

    @torch.no_grad()
    def initialise_library(self, glyphs: Tensor, generator: torch.Generator) -> None:
        self.library.initialise(glyphs, generator)

    def forward(self, sdf: Tensor, *, presence: str = "hard") -> PartLibraryOutput:
        """Run the model. ``presence`` is ``all`` (warm-up, every slot present) or ``hard`` (``p > 0.5``).

        Presence carries no gradient through the union. The presence head is
        trained by :func:`part_library_loss` to predict each slot's exact
        leave-one-out value instead.
        """
        if presence not in PRESENCE_MODES:
            raise ValueError(f"presence must be one of {PRESENCE_MODES}, got {presence!r}")
        device = sdf.device
        with torch.autocast(device_type=device.type, dtype=resolve_amp_dtype(device),
                            enabled=device.type == "cuda"):
            raw, logits = self.encoder(sdf)
        raw = raw.float()
        logits = logits.float()
        boxes = boxes_from_raw(raw)
        prototypes = self.library.prototypes()
        crops = crop_glyph(sdf, boxes, self.library.size)
        choice, distance = select_prototypes(crops, prototypes)
        selected = prototypes[choice]
        rendered = render_parts(selected, boxes, GLYPH_SIZE)[:, :, 0]

        probability = torch.sigmoid(logits)
        if presence == "all":
            present = torch.ones_like(probability)
        else:
            present = (probability > 0.5).float()
        present = present.detach()
        parts = present[..., None, None] * (rendered + 1.0) - 1.0
        recon = parts.max(dim=1, keepdim=True).values
        return PartLibraryOutput(
            recon=recon, parts=parts, rendered=rendered, boxes=boxes, presence=probability,
            presence_logits=logits, z=present, present=present, choice=choice, crops=crops,
            selected=selected, distance=distance.detach(),
        )


def _present_mean(values: Tensor, present: Tensor) -> Tensor:
    return (values * present).sum() / present.sum().clamp_min(1.0)


def glyph_reconstruction_error(recon: Tensor, target: Tensor, *, pool_weight: float = 0.5) -> Tensor:
    """Per-image error ``mean|Y - x| + c (mean|pool4| + mean|pool8|)`` for ``(N, 1, H, W)`` inputs; returns ``(N,)``."""
    recon = recon.float()
    target = target.float()
    l1 = (recon - target).abs().mean(dim=(1, 2, 3))
    pool4 = (F.avg_pool2d(recon, 4) - F.avg_pool2d(target, 4)).abs().mean(dim=(1, 2, 3))
    pool8 = (F.avg_pool2d(recon, 8) - F.avg_pool2d(target, 8)).abs().mean(dim=(1, 2, 3))
    return l1 + pool_weight * (pool4 + pool8)


@torch.no_grad()
def leave_one_out_values(output: PartLibraryOutput, target: Tensor, *, pool_weight: float = 0.5) -> Tensor:
    """Exact reconstruction gain of each slot given the others' current presence; returns ``(B, K)``.

    For a present slot this is the error of the union without it minus the error
    with it. For an absent slot it is the error now minus the error with it added.
    """
    rendered = output.rendered.float()
    present = output.present.float()
    batch, slots = present.shape
    target = target.float()
    base = glyph_reconstruction_error(output.recon, target, pool_weight=pool_weight)
    masked = torch.where(present[..., None, None] > 0, rendered, torch.full_like(rendered, -1.0))
    if slots >= 2:
        top = masked.topk(2, dim=1)
        first, second, winner = top.values[:, 0], top.values[:, 1], top.indices[:, 0]
    else:
        first, winner = masked[:, 0], torch.zeros_like(masked[:, 0], dtype=torch.long)
        second = torch.full_like(first, -1.0)
    values = torch.empty(batch, slots, device=rendered.device, dtype=torch.float32)
    for k in range(slots):
        without = torch.where(winner == k, second, first)
        with_slot = torch.maximum(first, rendered[:, k])
        alternative = torch.where(present[:, k, None, None] > 0, without, with_slot)
        error = glyph_reconstruction_error(alternative[:, None], target, pool_weight=pool_weight)
        values[:, k] = torch.where(present[:, k] > 0, error - base, base - error)
    return values


def part_library_loss(
    output: PartLibraryOutput,
    target: Tensor,
    *,
    codebook_weight: float = 0.1,
    commit_weight: float = 0.05,
    presence_threshold: float = 0.003,
    presence_loss_weight: float = 0.1,
    proposal_weight: float = 0.5,
    overlap_weight: float = 0.05,
    pool_weight: float = 0.5,
) -> dict[str, Tensor]:
    """Named float32 loss terms and ``total``.

    The presence head is trained by binary cross-entropy to predict whether each
    slot's exact leave-one-out gain exceeds ``presence_threshold``. Absent slots
    get a proposal loss: the error of the detached union with that slot added,
    so they learn to cover ink the present slots miss. "Present" weights use the
    hard presence. ``presence_target`` is a diagnostic and not part of ``total``.
    """
    recon = output.recon.float()
    target = target.float()
    rec_l1 = (recon - target).abs().mean()
    rec_pool4 = (F.avg_pool2d(recon, 4) - F.avg_pool2d(target, 4)).abs().mean()
    rec_pool8 = (F.avg_pool2d(recon, 8) - F.avg_pool2d(target, 8)).abs().mean()
    reconstruction = rec_l1 + pool_weight * (rec_pool4 + rec_pool8)

    present = output.present.detach().float()
    absent = 1.0 - present
    selected = output.selected
    crops = output.crops
    codebook_per_slot = (crops.detach() - selected).pow(2).flatten(2).mean(dim=-1)
    commit_per_slot = (crops - selected.detach()).pow(2).flatten(2).mean(dim=-1)
    codebook = codebook_weight * _present_mean(codebook_per_slot, present)
    commit = commit_weight * _present_mean(commit_per_slot, present)

    values = leave_one_out_values(output, target, pool_weight=pool_weight)
    presence_target = (values > presence_threshold).float()
    presence = presence_loss_weight * F.binary_cross_entropy_with_logits(
        output.presence_logits.float(), presence_target)

    # Zero when every slot is present (the weights are all zero); computed anyway to avoid a device sync.
    batch, slots = present.shape
    rendered = output.rendered.float()
    proposal_union = torch.maximum(recon.detach(), rendered).reshape(batch * slots, 1, *rendered.shape[-2:])
    repeated = target.expand(batch, slots, *target.shape[-2:]).reshape(batch * slots, 1, *target.shape[-2:])
    proposal_error = glyph_reconstruction_error(proposal_union, repeated, pool_weight=pool_weight)
    proposal = proposal_weight * _present_mean(proposal_error.reshape(batch, slots), absent)

    overlap = overlap_weight * torch.relu(torch.sigmoid(8.0 * output.parts).sum(dim=1) - 1.0).mean()
    total = reconstruction + codebook + commit + presence + proposal + overlap
    terms = {
        "reconstruction": reconstruction, "rec_l1": rec_l1, "rec_pool4": rec_pool4, "rec_pool8": rec_pool8,
        "codebook": codebook, "commit": commit, "presence": presence, "proposal": proposal,
        "overlap": overlap, "total": total, "presence_target": presence_target.mean(),
    }
    return {name: value.float() for name, value in terms.items()}


@torch.no_grad()
def restart_prototypes(library: PrototypeLibrary, optimizer: torch.optim.Optimizer,
                       rows: Tensor, crops: Tensor) -> int:
    """Replace library ``rows`` with clamped atanh of ``crops`` and zero their AdamW moments.

    ``crops`` is ``(R, ...)`` with ``R`` equal to the number of rows. Returns the
    number of rows replaced.
    """
    device = library.weight.device
    rows = torch.as_tensor(rows, dtype=torch.long, device=device).reshape(-1)
    if rows.numel() == 0:
        return 0
    values = torch.atanh(crops.detach().float().reshape(rows.numel(), *library.weight.shape[1:])
                         .clamp(-_CLAMP, _CLAMP)).to(device)
    library.weight[rows] = values
    state = optimizer.state.get(library.weight, {})
    for key in ("exp_avg", "exp_avg_sq"):
        moment = state.get(key)
        if moment is not None:
            moment[rows] = 0.0
    return int(rows.numel())
