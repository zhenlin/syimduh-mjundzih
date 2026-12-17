"""Invariant slot attention with a figure-ground split, plus DINOSAUR-style decoders.

The encoder takes patch tokens on a spatial grid and produces one background
slot and ``K`` foreground slots. Each foreground slot carries a soft Gaussian
footprint (``mu``, ``sigma``) over the patch coordinates, a gate in ``(0, 1)``
and a small content code. Position enters attention only through
slot-relative coordinates, which keeps the foreground decomposition invariant
to translation of the glyph.

Two decoders consume the encoding: a DINOSAUR feature decoder that
reconstructs frozen ViT patch features, and a convolutional SDF probe used as
a diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_REL_CLAMP = 4.0
_INIT_SIGMA = 0.35
_INIT_MU_RANGE = 0.65
_GATE_FLOOR = 1e-5


def patch_coords(h: int, w: int, device: torch.device | str | None = None) -> Tensor:
    """Return ``(h*w, 2)`` patch-centre coordinates ``(x, y)`` in ``[-1, 1]``.

    Coordinates are row-major, with ``y`` the outer and ``x`` the inner index.
    """
    if h <= 0 or w <= 0:
        raise ValueError("grid dimensions must be positive")
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (2.0 / h) - 1.0
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (2.0 / w) - 1.0
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x, grid_y], dim=-1).reshape(h * w, 2)


@dataclass
class SlotEncoding:
    """Output of :class:`InvariantSlotAttention`.

    Shapes with ``B`` batch, ``K`` foreground slots, ``N`` patches and
    ``Dc`` content dimensions: ``gate`` and ``gate_logit`` are ``(B, K)``,
    ``mu`` is ``(B, K, 2)``, ``log_sigma`` is ``(B, K, 2)``, ``content`` is
    ``(B, K, Dc)``, ``slots`` is ``(B, K+1, S)`` with index 0 the background,
    and ``attn`` is ``(B, K+1, N)`` with a softmax over slots for each patch.
    """

    gate: Tensor
    gate_logit: Tensor
    mu: Tensor
    log_sigma: Tensor
    content: Tensor
    slots: Tensor
    attn: Tensor

    def packed(self) -> Tensor:
        """Return ``(B, K, 5 + Dc)``: ``[gate, mu_x, mu_y, log_sigma_x, log_sigma_y, content]``."""
        return torch.cat(
            [self.gate.unsqueeze(-1), self.mu, self.log_sigma, self.content], dim=-1
        )


def _draw(
    shape: tuple[int, ...],
    generator: torch.Generator | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    uniform: bool = False,
) -> Tensor:
    """Sample using ``generator`` on its own device, transferring only if needed."""
    sampler = torch.rand if uniform else torch.randn
    if generator is None:
        return sampler(shape, device=device, dtype=dtype)
    sample = sampler(shape, generator=generator, device=generator.device, dtype=dtype)
    if sample.device != device:
        sample = sample.to(device, non_blocking=True)
    return sample


class InvariantSlotAttention(nn.Module):
    """Invariant slot attention with one background slot and ``num_fg_slots`` foreground slots.

    The positional terms ``W_Kpos`` and ``W_Vpos`` are applied to slot-relative
    coordinates. They are evaluated in factorised form, so the per-slot
    ``(B, K, N, S)`` key and value tensors are never materialised. The result
    matches the explicit computation.
    """

    def __init__(
        self,
        in_dim: int = 768,
        *,
        num_fg_slots: int = 8,
        slot_dim: int = 256,
        content_dim: int = 48,
        num_iters: int = 4,
        sigma_min: float = 0.08,
        vib_noise: float = 0.05,
        mlp_hidden: int = 512,
    ) -> None:
        super().__init__()
        if num_fg_slots < 1:
            raise ValueError("num_fg_slots must be at least one")
        if num_iters < 1:
            raise ValueError("num_iters must be at least one")
        self.num_fg_slots = int(num_fg_slots)
        self.slot_dim = int(slot_dim)
        self.content_dim = int(content_dim)
        self.num_iters = int(num_iters)
        self.sigma_min = float(sigma_min)
        self.vib_noise = float(vib_noise)
        self.scale = slot_dim**-0.5

        self.token_norm = nn.LayerNorm(in_dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(in_dim, slot_dim), nn.SiLU(), nn.Linear(slot_dim, slot_dim)
        )
        self.input_norm = nn.LayerNorm(slot_dim)
        self.w_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.w_v = nn.Linear(slot_dim, slot_dim, bias=False)
        self.w_k_pos = nn.Linear(2, slot_dim)
        self.w_v_pos = nn.Linear(2, slot_dim)
        self.w_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.query_norm = nn.LayerNorm(slot_dim)

        self.bg_init = nn.Parameter(torch.randn(slot_dim) * 0.02)
        self.fg_mean = nn.Parameter(torch.randn(slot_dim) * 0.02)
        self.fg_log_std = nn.Parameter(torch.zeros(slot_dim))

        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.update_norm = nn.LayerNorm(slot_dim)
        self.update_mlp = nn.Sequential(
            nn.Linear(slot_dim, mlp_hidden), nn.SiLU(), nn.Linear(mlp_hidden, slot_dim)
        )

        self.out_norm = nn.LayerNorm(slot_dim)
        self.gate_head = nn.Linear(slot_dim, 1)
        nn.init.constant_(self.gate_head.bias, 1.5)
        self.content_head = nn.Linear(slot_dim, content_dim)

    def _flatten(self, features: Tensor) -> tuple[Tensor, tuple[int, int]]:
        if features.ndim == 4:
            batch, height, width, channels = features.shape
            tokens = features.reshape(batch, height * width, channels)
            grid = (height, width)
        elif features.ndim == 3:
            tokens = features
            count = tokens.shape[1]
            side = math.isqrt(count)
            if side * side != count:
                raise ValueError(
                    "(B, N, C) features need a square patch count; pass (B, H, W, C) otherwise"
                )
            grid = (side, side)
        else:
            raise ValueError("features must be (B, H, W, C) or (B, N, C)")
        if tokens.shape[-1] != self.token_norm.normalized_shape[0]:
            raise ValueError(
                f"expected {self.token_norm.normalized_shape[0]} feature channels, "
                f"got {tokens.shape[-1]}"
            )
        return tokens, grid

    def _initial_state(
        self, batch: int, generator: torch.Generator | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        device = self.fg_mean.device
        dtype = self.fg_mean.dtype
        slots_dim = self.slot_dim
        noise = _draw(
            (batch, self.num_fg_slots, slots_dim), generator, device=device, dtype=dtype
        )
        mu = (
            _draw((batch, self.num_fg_slots, 2), generator, device=device, dtype=dtype, uniform=True)
            * (2.0 * _INIT_MU_RANGE)
            - _INIT_MU_RANGE
        )
        fg = self.fg_mean + self.fg_log_std.exp() * noise
        bg = self.bg_init.expand(batch, 1, slots_dim)
        slots = torch.cat([bg, fg], dim=1)
        sigma = torch.full((batch, self.num_fg_slots, 2), _INIT_SIGMA, device=device, dtype=dtype)
        return slots, mu, sigma

    def _relative(self, coords: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        """Slot-relative coordinates ``(B, K, N, 2)``, clamped to ``[-4, 4]``."""
        scale = sigma.clamp_min(self.sigma_min)
        rel = (coords[None, None] - mu[:, :, None, :]) / scale[:, :, None, :]
        return rel.clamp(-_REL_CLAMP, _REL_CLAMP)

    def _logits(self, query: Tensor, base_key: Tensor, rel: Tensor) -> Tensor:
        """Scaled attention logits ``(B, K+1, N)``.

        ``base_key`` is ``W_K X`` with shape ``(B, N, S)``. Using
        ``W_Kpos(r) = r W^T + b``, the foreground position term reduces to
        ``r . (W^T q) + q . b``, which avoids a ``(B, K, N, S)`` tensor.
        """
        base = torch.einsum("bls,bns->bln", query, base_key)
        q_fg = query[:, 1:]
        q_pos = torch.einsum("bks,sd->bkd", q_fg, self.w_k_pos.weight)
        pos_bias = torch.einsum("bks,s->bk", q_fg, self.w_k_pos.bias)
        pos = torch.einsum("bknd,bkd->bkn", rel, q_pos) + pos_bias[..., None]
        logits = torch.cat([base[:, :1], base[:, 1:] + pos], dim=1)
        return logits * self.scale

    def _readout(self, weights: Tensor, base_value: Tensor, rel: Tensor) -> Tensor:
        """Weighted values ``(B, K+1, S)``, with ``W_Vpos`` applied to ``rel``."""
        readout = torch.einsum("bln,bns->bls", weights, base_value)
        w_fg = weights[:, 1:]
        mean_rel = torch.einsum("bkn,bknd->bkd", w_fg, rel)
        mass = w_fg.sum(dim=-1, keepdim=True)
        pos = mean_rel @ self.w_v_pos.weight.T + mass * self.w_v_pos.bias
        return torch.cat([readout[:, :1], readout[:, 1:] + pos], dim=1)

    def _update(self, slots: Tensor, readout: Tensor) -> Tensor:
        batch, count, dim = slots.shape
        updated = self.gru(readout.reshape(-1, dim), slots.reshape(-1, dim)).reshape(batch, count, dim)
        return updated + self.update_mlp(self.update_norm(updated))

    def _moments(self, weights_fg: Tensor, coords: Tensor) -> tuple[Tensor, Tensor]:
        mu = torch.einsum("bkn,nd->bkd", weights_fg, coords)
        diff = coords[None, None] - mu[:, :, None, :]
        var = torch.einsum("bkn,bknd->bkd", weights_fg, diff * diff)
        sigma = (var + 1e-6).sqrt().clamp(self.sigma_min, 1.0)
        return mu, sigma

    def forward(self, features: Tensor, *, generator: torch.Generator | None = None) -> SlotEncoding:
        """Encode ``features`` of shape ``(B, H, W, C)`` or ``(B, N, C)``.

        A ``generator`` makes the initial slot states reproducible. Without
        one, the global RNG is used. Content noise is added only in training
        mode.
        """
        tokens, (height, width) = self._flatten(features)
        batch = tokens.shape[0]
        dtype = self.fg_mean.dtype
        coords = patch_coords(height, width, device=tokens.device).to(dtype)

        inputs = self.input_norm(self.token_mlp(self.token_norm(tokens)))
        base_key = self.w_k(inputs)
        base_value = self.w_v(inputs)

        slots, mu, sigma = self._initial_state(batch, generator)
        attn = None
        for step in range(self.num_iters):
            last = step == self.num_iters - 1
            rel = self._relative(coords, mu, sigma)
            query = self.w_q(self.query_norm(slots))
            attn = self._logits(query, base_key, rel).softmax(dim=1)
            weights = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
            readout = self._readout(weights, base_value, rel)
            slots = self._update(slots, readout)
            mu, sigma = self._moments(weights[:, 1:], coords)
            if not last:
                mu = mu.detach()
                sigma = sigma.detach()

        fg = slots[:, 1:]
        normed = self.out_norm(fg)
        gate_logit = self.gate_head(normed).squeeze(-1)
        content = torch.tanh(self.content_head(normed))
        if self.training and self.vib_noise > 0:
            content = content + torch.randn_like(content) * self.vib_noise
        return SlotEncoding(
            gate=torch.sigmoid(gate_logit),
            gate_logit=gate_logit,
            mu=mu,
            log_sigma=sigma.log(),
            content=content,
            slots=slots,
            attn=attn,
        )


def fourier_2d(coords: Tensor, num_bands: int = 8) -> Tensor:
    """Fourier features ``(..., 4 * num_bands)`` of 2-D coordinates ``(..., 2)``.

    For each axis and frequency ``pi * 2^j`` (``j`` from 0 to ``num_bands - 1``)
    the output holds ``sin`` and then ``cos``, grouped by axis.
    """
    if coords.shape[-1] != 2:
        raise ValueError("coords must end with a dimension of size 2")
    freqs = math.pi * (2.0 ** torch.arange(num_bands, device=coords.device, dtype=coords.dtype))
    angles = coords.unsqueeze(-1) * freqs
    features = torch.cat([angles.sin(), angles.cos()], dim=-1)
    return features.flatten(-2)


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class DINOSAURFeatureDecoder(nn.Module):
    """Reconstruct patch features from a slot encoding, with per-slot masks.

    The foreground MLP acts point-wise on ``[content, rel, fourier(rel)]``,
    where ``rel`` is the slot-relative position of each patch, and it never
    mixes information across patches. The background slot is decoded by a
    separate MLP and is constant over patches.
    """

    def __init__(
        self,
        *,
        feat_dim: int = 768,
        content_dim: int = 48,
        slot_dim: int = 256,
        hidden: int = 512,
        num_bands: int = 8,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_bands = int(num_bands)
        fg_in = content_dim + 2 + 4 * num_bands
        self.fg_mlp = _mlp(fg_in, hidden, feat_dim + 1)
        self.bg_mlp = _mlp(slot_dim, hidden, feat_dim + 1)

    def forward(self, enc: SlotEncoding, grid: tuple[int, int]) -> tuple[Tensor, Tensor]:
        """Return ``(recon, masks)`` with shapes ``(B, N, feat_dim)`` and ``(B, K+1, N)``."""
        height, width = grid
        num_patches = height * width
        mu = enc.mu
        batch, fg_count = mu.shape[:2]
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if mu.device.type == "cuda" and torch.is_autocast_enabled("cuda")
            else mu.dtype
        )
        coords = patch_coords(height, width, device=mu.device).to(compute_dtype)

        rel = (coords[None, None] - mu.to(compute_dtype)[:, :, None, :]) / enc.log_sigma.exp().to(compute_dtype)[:, :, None, :]
        rel = rel.clamp(-_REL_CLAMP, _REL_CLAMP)
        content = enc.content.to(compute_dtype)[:, :, None, :].expand(-1, -1, num_patches, -1)
        fourier = fourier_2d(rel, self.num_bands)
        point_in = torch.cat([content, rel, fourier], dim=-1)
        fg_out = self.fg_mlp(point_in.reshape(batch * fg_count * num_patches, -1))
        fg_out = fg_out.reshape(batch, fg_count, num_patches, -1)
        feats_fg = fg_out[..., : self.feat_dim]
        alpha_fg = fg_out[..., self.feat_dim]

        bg_out = self.bg_mlp(enc.slots[:, 0])
        feat_bg = bg_out[:, : self.feat_dim]
        alpha_bg = bg_out[:, self.feat_dim]

        # Multiplicative gating after softmax prevents alpha bias from offsetting small gates:
        # w_k = g_k * p_k <= g_k, with unused mass returning to the constant background slot.
        logits = torch.cat([alpha_bg[:, None, None].expand(batch, 1, num_patches), alpha_fg], dim=1)
        raw_probs = logits.float().softmax(dim=1)
        fg_masks = enc.gate.float()[:, :, None] * raw_probs[:, 1:]
        bg_mask = (1.0 - fg_masks.sum(dim=1, keepdim=True)).clamp_min(0.0)
        masks = torch.cat([bg_mask, fg_masks], dim=1)

        fg_w = fg_masks.to(feats_fg.dtype)
        bg_w = bg_mask.to(feat_bg.dtype)
        recon = (fg_w.unsqueeze(-1) * feats_fg).sum(dim=1) + bg_w.transpose(1, 2) * feat_bg[:, None, :]
        return recon, masks


def dinosaur_loss(
    target: Tensor,
    recon: Tensor,
    masks: Tensor,
    gate: Tensor,
    *,
    gate_weight: float = 1.5e-3,
    entropy_weight: float = 1e-3,
) -> dict[str, Tensor]:
    """DINOSAUR objective on layer-normalised target features.

    ``target`` is ``(B, N, C)``. The mean squared error is the mean over all
    elements, computed as the squared L2 error summed over channels and divided
    by ``C``. The gate term is the mean gate activation, and the entropy term is
    the mean per-patch entropy of the masks.
    """
    channels = target.shape[-1]
    normed = F.layer_norm(target.float(), (channels,))
    mse = ((recon.float() - normed) ** 2).sum(dim=-1).div(channels).mean()
    gate_term = gate.mean()
    log_masks = masks.clamp_min(1e-8).log()
    entropy = -(masks * log_masks).sum(dim=1).mean()
    total = mse + gate_weight * gate_term + entropy_weight * entropy
    return {"total": total, "mse": mse, "gate": gate_term, "entropy": entropy}


class SlotConvProbeDecoder(nn.Module):
    """Diagnostic SDF decoder from a packed slot tensor.

    Each foreground slot is spatially broadcast onto a 16x16 grid together with
    the slot-relative coordinates of every grid cell. A point-wise MLP produces
    64 features and one alpha logit per slot and cell. The alpha logits are
    shifted by the log gate, and a learned constant background competes in the
    softmax over slots. The mixed 16x16 map is then upsampled three times to
    128x128 and projected to one tanh-bounded channel. The network has roughly
    1.4 million parameters.
    """

    _GRID = 16
    _FEATS = 64

    def __init__(self, content_dim: int = 48, *, num_bands: int = 8, hidden: int = 768) -> None:
        super().__init__()
        self.content_dim = int(content_dim)
        self.num_bands = int(num_bands)
        self.register_buffer("grid_coords", patch_coords(self._GRID, self._GRID), persistent=False)
        in_dim = content_dim + 2 + 4 * num_bands
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self._FEATS + 1),
        )
        self.bg_alpha = nn.Parameter(torch.zeros(()))
        self.bg_feat = nn.Parameter(torch.zeros(self._FEATS))

        def stage(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.GroupNorm(8, c_out),
                nn.SiLU(),
            )

        self.upsample = nn.Sequential(
            stage(self._FEATS, self._FEATS),
            stage(self._FEATS, 48),
            stage(48, 32),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, packed: Tensor) -> Tensor:
        """Map ``(B, K, 5 + Dc)`` packed slots to an SDF ``(B, 1, 128, 128)`` in ``[-1, 1]``."""
        if packed.ndim != 3 or packed.shape[-1] != 5 + self.content_dim:
            raise ValueError(f"expected (B, K, {5 + self.content_dim}) packed slots")
        gate = packed[..., 0]
        mu = packed[..., 1:3]
        log_sigma = packed[..., 3:5]
        content = packed[..., 5:]
        batch, count = gate.shape
        cells = self._GRID * self._GRID

        coords = self.grid_coords.to(packed.dtype)
        rel = (coords[None, None] - mu[:, :, None, :]) / log_sigma.exp()[:, :, None, :]
        rel = rel.clamp(-_REL_CLAMP, _REL_CLAMP)
        content_e = content[:, :, None, :].expand(-1, -1, cells, -1)
        point_in = torch.cat([content_e, rel, fourier_2d(rel, self.num_bands)], dim=-1)
        out = self.point_mlp(point_in)
        feats = out[..., : self._FEATS]
        alpha = out[..., self._FEATS]

        alpha_bg = self.bg_alpha.to(alpha.dtype).expand(batch, 1, cells)
        raw_probs = torch.cat([alpha_bg, alpha], dim=1).float().softmax(dim=1)
        fg_weights = gate.float()[:, :, None] * raw_probs[:, 1:]
        bg_weight = (1.0 - fg_weights.sum(dim=1, keepdim=True)).clamp_min(0.0)
        mixed = (fg_weights.to(feats.dtype).unsqueeze(-1) * feats).sum(dim=1)
        mixed = mixed + bg_weight.to(feats.dtype).transpose(1, 2) * self.bg_feat.to(feats.dtype)
        grid_map = mixed.permute(0, 2, 1).reshape(batch, self._FEATS, self._GRID, self._GRID)
        return torch.tanh(self.upsample(grid_map))


def probe_loss(pred: Tensor, target: Tensor) -> Tensor:
    """L1 loss for the SDF probe."""
    return F.l1_loss(pred, target)
