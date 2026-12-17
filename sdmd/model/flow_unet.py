"""Conditional SDF rectified-flow U-Net and training objective."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from sdmd.model.phonology_head import SyllableInventoryEmbedder
from sdmd.model.positional import FourierTimeEmbedding, sinusoidal_2d
from sdmd.phonology.script import NUM_SCRIPT_TOKENS, SCRIPT_NULL
from sdmd.phonology.strokes import NUM_STROKE_TOKENS, STROKE_NULL
from sdmd.types import SyllableInventorySpec


def flow_loss(
    prediction: Tensor,
    target_velocity: Tensor,
    x1: Tensor,
    *,
    loss: str = "mse",
) -> Tensor:
    """Rectified-flow loss, reduced per example before batch averaging."""
    if prediction.shape != target_velocity.shape or prediction.ndim != 4:
        raise ValueError("prediction and target_velocity must have equal (B,C,H,W) shapes")
    if x1.shape != prediction.shape:
        raise ValueError("x1 must have the same shape as prediction")
    if loss == "mse":
        return (prediction.float() - target_velocity.float()).square().flatten(1).mean(1).mean()
    if loss != "boundary_weighted":
        raise ValueError("loss must be 'mse' or 'boundary_weighted'")
    weight = 1.0 + 2.0 * (x1.float().abs() < 0.95).to(torch.float32)
    weight = weight / weight.flatten(1).mean(1).view(-1, 1, 1, 1)
    per_example = ((prediction.float() - target_velocity.float()).square() * weight).flatten(1).mean(1)
    return per_example.mean()


class _ResBlock(nn.Module):
    """AdaLN-Zero with group normalisation on the spatial features."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.modulation = nn.Linear(256, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        scale, shift, gate = self.modulation(condition)[:, :, None, None].chunk(3, dim=1)
        h = self.norm(x) * (1 + scale) + shift
        return x + gate * self.conv(F.silu(h))


class _ResBlockV21(nn.Module):
    """Two-convolution residual block with AdaLN-Zero modulation."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.modulation = nn.Linear(256, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift, gate = self.modulation(condition)[:, :, None, None].chunk(3, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return x + gate * self.conv2(F.silu(h))


class _Level(nn.Module):
    def __init__(self, width: int, *, decode: bool = False, block_cls: type[nn.Module] = _ResBlock):
        super().__init__()
        self.merge = nn.Conv2d(2 * width, width, 1) if decode else nn.Identity()
        self.first = block_cls(width)
        self.second = block_cls(width)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        return self.second(self.first(self.merge(x), condition), condition)


class _SpatialAttention(nn.Module):
    """Self-attention across positions, then cross-attention to three context tokens."""

    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(32, 256)
        self.qkv = nn.Linear(256, 3 * 256)
        self.proj = nn.Linear(256, 256)
        self.cross_q = nn.Linear(256, 256)
        self.context = nn.Linear(256, 2 * 256)
        self.cross_out = nn.Linear(256, 256)
        for layer in (self.proj, self.cross_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Contiguous head dimensions allow the fused CUDA SDPA kernels.
        heads = [a.unflatten(-1, (4, 64)).transpose(1, 2) for a in (q, k, v)]
        return F.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        y = self._attend(*self.qkv(tokens).chunk(3, dim=-1))
        x = x + self.proj(y).transpose(1, 2).unflatten(-1, (h, w))
        q = self.cross_q(self.norm(x).flatten(2).transpose(1, 2))
        y = self._attend(q, *self.context(context).chunk(2, dim=-1))
        return x + self.cross_out(y).transpose(1, 2).unflatten(-1, (h, w))


class _SpatialAttentionV21(nn.Module):
    """Self-attention, optional cross-attention, and post-attention FFN."""

    def __init__(self, width: int = 256, *, ffn_mult: int = 2, has_cross: bool = False):
        super().__init__()
        self.has_cross = has_cross
        self.heads = width // 64
        self.norm = nn.GroupNorm(32, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        if has_cross:
            self.cross_norm = nn.GroupNorm(32, width)
            self.cross_q = nn.Linear(width, width)
            self.context = nn.Linear(width, 2 * width)
            self.cross_out = nn.Linear(width, width)
            nn.init.zeros_(self.cross_out.weight)
            nn.init.zeros_(self.cross_out.bias)
        self.ffn_norm = nn.GroupNorm(32, width)
        self.ffn_in = nn.Linear(width, width * ffn_mult)
        self.ffn_out = nn.Linear(width * ffn_mult, width)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

    def _attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        heads = [a.unflatten(-1, (self.heads, 64)).transpose(1, 2) for a in (q, k, v)]
        return F.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        h, w = x.shape[-2:]
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        y = self._attend(*self.qkv(tokens).chunk(3, dim=-1))
        x = x + self.proj(y).transpose(1, 2).unflatten(-1, (h, w))
        if self.has_cross and context is not None:
            q = self.cross_q(self.cross_norm(x).flatten(2).transpose(1, 2))
            y = self._attend(q, *self.context(context).chunk(2, dim=-1))
            x = x + self.cross_out(y).transpose(1, 2).unflatten(-1, (h, w))
        f = self.ffn_norm(x).flatten(2).transpose(1, 2)
        f = self.ffn_out(F.silu(self.ffn_in(f)))
        return x + f.transpose(1, 2).unflatten(-1, (h, w))


class _SpatialAttentionV22(nn.Module):
    """V2.1 attention with deterministic 2D positions in the query/key path."""

    def __init__(self, width: int, *, ffn_mult: int = 2, has_cross: bool = False):
        super().__init__()
        self.has_cross = has_cross
        self.head_dim = 64 if width % 64 == 0 else 32
        if width % self.head_dim:
            raise ValueError(f"attention width {width} has no supported head dimension")
        self.heads = width // self.head_dim
        self.norm = nn.GroupNorm(32, width)
        self.qk = nn.Linear(width, 2 * width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        if has_cross:
            self.cross_norm = nn.GroupNorm(32, width)
            self.cross_q = nn.Linear(width, width)
            self.context = nn.Linear(256, 2 * width)
            self.cross_out = nn.Linear(width, width)
            nn.init.zeros_(self.cross_out.weight)
            nn.init.zeros_(self.cross_out.bias)
        self.ffn_norm = nn.GroupNorm(32, width)
        self.ffn_in = nn.Linear(width, width * ffn_mult)
        self.ffn_out = nn.Linear(width * ffn_mult, width)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

    def _attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        heads = [a.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                 for a in (q, k, v)]
        return F.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        h, w = x.shape[-2:]
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        pos = sinusoidal_2d(h, w, tokens.shape[-1], device=x.device, dtype=tokens.dtype)
        q, k = self.qk(tokens + pos[None]).chunk(2, dim=-1)
        y = self._attend(q, k, self.v(tokens))
        x = x + self.proj(y).transpose(1, 2).unflatten(-1, (h, w))
        if self.has_cross and context is not None:
            q = self.cross_q(self.cross_norm(x).flatten(2).transpose(1, 2))
            y = self._attend(q, *self.context(context).chunk(2, dim=-1))
            x = x + self.cross_out(y).transpose(1, 2).unflatten(-1, (h, w))
        f = self.ffn_norm(x).flatten(2).transpose(1, 2)
        f = self.ffn_out(F.silu(self.ffn_in(f)))
        return x + f.transpose(1, 2).unflatten(-1, (h, w))


class SDFRectifiedFlowUNet(nn.Module):
    """Three-channel 128² SDF flow model with optional phonology, script, and layout."""

    def __init__(
        self,
        inventories: Mapping[str, SyllableInventorySpec] | None = None,
        *,
        heldout_syllables: Sequence[int] = (),
        grad_checkpoint: bool = False,
        arch: str = "v2",
        mode: str = "conditional",
        use_script_condition: bool = False,
        use_stroke_condition: bool = False,
    ) -> None:
        super().__init__()
        if arch not in {"v2", "v2_1", "v2_2"}:
            raise ValueError(f"unknown flow architecture {arch!r}")
        if mode not in {"unconditional", "layout_refiner", "conditional"}:
            raise ValueError(f"unknown flow mode {mode!r}")
        self.arch = arch
        self.mode = mode
        self.grad_checkpoint = grad_checkpoint
        self.use_script_condition = bool(use_script_condition)
        self.use_stroke_condition = bool(use_stroke_condition)
        self.script_drop_prob = 0.15
        self.stroke_drop_prob = 0.20
        self._has_phonology_cond = (arch == "v2") or (mode == "conditional")

        inventories = inventories or {}
        n = len(inventories["mandarin"].syllables) if "mandarin" in inventories else 0
        if any(i < 0 or i >= n for i in heldout_syllables):
            raise ValueError("held-out index outside Mandarin inventory")
        heldout_mask = torch.zeros(n, dtype=torch.bool)
        heldout_mask[list(heldout_syllables)] = True
        self.register_buffer("heldout_mask", heldout_mask)

        def embedder(key):
            if key in inventories:
                return SyllableInventoryEmbedder.from_inventory(
                    inventories[key], dim=256, residual_dropout=0.2, residual_drop_prob=0.3
                )
            return None

        if self._has_phonology_cond:
            self.mandarin_embedder = embedder("mandarin")
            self.mc_embedder = embedder("middle_chinese")
            self.null_phonology = nn.Parameter(torch.zeros(256))
            self.radical_embedding = nn.Embedding(215, 256)
            self.time_context = nn.Linear(256, 256)
        else:
            self.mandarin_embedder = None
            self.mc_embedder = None
            self.null_phonology = None
            self.radical_embedding = None
            self.time_context = None

        if self.use_script_condition:
            self.script_embedding = nn.Embedding(NUM_SCRIPT_TOKENS, 256)
        else:
            self.script_embedding = None

        if self.use_stroke_condition:
            self.stroke_embedding = nn.Embedding(NUM_STROKE_TOKENS, 256)
        else:
            self.stroke_embedding = None

        self.time_embedding = FourierTimeEmbedding(256)
        self.time_mlp = nn.Sequential(nn.Linear(256, 1024), nn.SiLU(), nn.Linear(1024, 256))

        # Pixel unshuffle keeps all input information while avoiding a 128² conv.
        self.unshuffle = nn.PixelUnshuffle(2)
        if arch == "v2":
            widths = (64, 128, 256, 256)
            block_cls: type[nn.Module] = _ResBlock
        else:
            widths = (96, 160, 256, 256)
            block_cls = _ResBlockV21

        self.stem = nn.Conv2d(12, widths[0], 3, padding=1)
        with torch.no_grad():
            self.stem.weight[:, 4:].zero_()  # layout cannot bypass zero-init conditioning
        self.encoder = nn.ModuleList(_Level(c, block_cls=block_cls) for c in widths)
        self.decoder = nn.ModuleList(_Level(c, decode=True, block_cls=block_cls) for c in reversed(widths))
        self.down = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1)
                                  for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(nn.Conv2d(b, a, 3, padding=1)
                                for a, b in zip(reversed(widths[:-1]), reversed(widths)))
        if arch == "v2":
            self.attention = nn.ModuleList([_SpatialAttention(), _SpatialAttention()])
            self.decoder_attention = None
        elif arch == "v2_1":
            has_cross = self._has_phonology_cond
            self.attention = nn.ModuleList([
                _SpatialAttentionV21(256, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV21(256, ffn_mult=2, has_cross=has_cross),
            ])
            self.decoder_attention = nn.ModuleList([
                _SpatialAttentionV21(256, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV21(256, ffn_mult=2, has_cross=has_cross),
            ])
        else:
            has_cross = self._has_phonology_cond
            self.attention = nn.ModuleList([
                _SpatialAttentionV22(160, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV22(256, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV22(256, ffn_mult=2, has_cross=has_cross),
            ])
            self.decoder_attention = nn.ModuleList([
                _SpatialAttentionV22(256, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV22(256, ffn_mult=2, has_cross=has_cross),
                _SpatialAttentionV22(160, ffn_mult=2, has_cross=has_cross),
            ])
        self.head = nn.Sequential(nn.GroupNorm(32, widths[0]), nn.SiLU(),
                                  nn.Conv2d(widths[0], 4, 3, padding=1), nn.PixelShuffle(2))

    def _phonology(self, primary, mc, features, batch, device) -> tuple[Tensor, Tensor]:
        null = self.null_phonology[None].expand(batch, -1)
        if primary is None and features is None:
            return null, torch.zeros(batch, dtype=torch.bool, device=device)
        mandarin = self.mandarin_embedder
        if mandarin is None:
            raise ValueError("Mandarin conditioning requires an inventory")
        if primary is None:
            # Feature-only queries are for inference. Training needs the ID to mask holdouts.
            if self.training:
                raise ValueError("training conditions require primary indices")
            return mandarin.embed_from_features(features), torch.ones(batch, dtype=torch.bool, device=device)

        primary = primary.to(device=device, dtype=torch.long).reshape(batch)
        safe = primary.clamp_min(0)
        known = (primary >= 0) & ~self.heldout_mask[safe]
        present = known if self.training else primary >= 0
        if features is None:
            features = mandarin.feature_table[safe]
        phon = mandarin.embed_from_features(features, syllable_indices=safe, known_mask=known)
        if mc is not None and self.mc_embedder is not None:
            # Preserve every attested MC reading. No MC label can reveal a masked primary.
            mc = mc.to(device=device, dtype=torch.long)
            if mc.ndim == 1:
                mc = mc[:, None]
            valid = (mc >= 0) & known[:, None]
            indices = mc.clamp_min(0)
            values = self.mc_embedder.embed_from_features(
                self.mc_embedder.feature_table[indices], syllable_indices=indices, known_mask=valid
            )
            phon = phon + (values * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return torch.where(present[:, None], phon, null), present

    def forward(self, x_t: Tensor, t: Tensor, *, layout_sdf: Tensor | None = None,
                layout_mask: Tensor | None = None, mandarin_primary: Tensor | None = None,
                mc_targets: Tensor | None = None, radical_idx: Tensor | None = None,
                mandarin_features: Tensor | None = None,
                script_tag: Tensor | None = None,
                stroke_bucket: Tensor | None = None) -> Tensor:
        if x_t.ndim != 4 or tuple(x_t.shape[1:]) != (1, 128, 128):
            raise ValueError("x_t must have shape (B,1,128,128)")
        b = x_t.shape[0]
        if t.shape != (b,):
            raise ValueError("t must have shape (B,)")
        if (layout_sdf is None) != (layout_mask is None):
            raise ValueError("layout_sdf and layout_mask must be supplied together")
        if layout_sdf is None:
            layout_sdf = torch.zeros_like(x_t)
            layout_mask = -torch.ones_like(x_t)
        elif layout_sdf.shape != x_t.shape or layout_mask.shape != x_t.shape:
            raise ValueError("layout tensors must match x_t shape")
        elif self.training:
            drop = torch.rand((b, 1, 1, 1), device=x_t.device) < 0.15
            layout_sdf = layout_sdf.masked_fill(drop, 0.0)
            layout_mask = layout_mask.masked_fill(drop, -1.0)

        # Scale unit-interval times to span the Fourier frequency bank.
        te = self.time_embedding(t.float() * 1000.0)
        cond = self.time_mlp(te)
        context: Tensor | None = None

        if self._has_phonology_cond:
            phon, _ = self._phonology(mandarin_primary, mc_targets, mandarin_features, b, x_t.device)
            if radical_idx is None:
                radical = torch.full((b,), 214, device=x_t.device, dtype=torch.long)
            else:
                radical = radical_idx.to(x_t.device, torch.long).reshape(b)
                radical = torch.where((radical >= 0) & (radical < 214), radical, 214)
            rad = self.radical_embedding(radical)
            if self.training:
                drop_both = torch.rand(b, device=x_t.device) < 0.10
                drop_phon = (torch.rand(b, device=x_t.device) < 0.20) | drop_both
                drop_rad = (torch.rand(b, device=x_t.device) < 0.20) | drop_both
                phon = torch.where(drop_phon[:, None], self.null_phonology[None], phon)
                rad = torch.where(drop_rad[:, None], self.radical_embedding.weight[214][None], rad)
            cond = cond + phon + rad
            context = torch.stack((self.time_context(te), phon, rad), dim=1)
        elif any(arg is not None for arg in (mandarin_primary, mc_targets, radical_idx, mandarin_features)):
            raise ValueError("phonology or radical conditions require a conditional flow model")

        if self.use_script_condition:
            if script_tag is None:
                script = torch.full((b,), SCRIPT_NULL, device=x_t.device, dtype=torch.long)
            else:
                script = script_tag.to(device=x_t.device, dtype=torch.long).reshape(b)
                if ((script < 0) | (script >= NUM_SCRIPT_TOKENS)).any():
                    raise ValueError(f"script_tag entries must be in [0, {NUM_SCRIPT_TOKENS - 1}]")
            if self.training and self.use_stroke_condition:
                drop_joint = torch.rand(b, device=x_t.device) < 0.10
                drop_script = (torch.rand(b, device=x_t.device) < 0.10) | drop_joint
            elif self.training and self.script_drop_prob > 0.0:
                drop_script = torch.rand(b, device=x_t.device) < self.script_drop_prob
            else:
                drop_script = None
            if drop_script is not None:
                script = torch.where(drop_script, torch.full_like(script, SCRIPT_NULL), script)
            script_vec = self.script_embedding(script)
            cond = cond + script_vec
            if context is not None:
                context = torch.cat((context, script_vec[:, None, :]), dim=1)
        elif script_tag is not None:
            raise ValueError("script_tag was supplied to a model without script conditioning")

        if self.use_stroke_condition:
            if stroke_bucket is None:
                stroke = torch.full((b,), STROKE_NULL, device=x_t.device, dtype=torch.long)
            else:
                stroke = stroke_bucket.to(device=x_t.device, dtype=torch.long).reshape(b)
                if ((stroke < 0) | (stroke >= NUM_STROKE_TOKENS)).any():
                    raise ValueError(
                        f"stroke_bucket entries must be in [0, {NUM_STROKE_TOKENS - 1}]"
                    )
            if self.training:
                if self.use_script_condition:
                    drop_stroke = (torch.rand(b, device=x_t.device) < 0.15) | drop_joint
                else:
                    drop_stroke = torch.rand(b, device=x_t.device) < self.stroke_drop_prob
                stroke = torch.where(drop_stroke, torch.full_like(stroke, STROKE_NULL), stroke)
            stroke_vec = self.stroke_embedding(stroke)
            cond = cond + stroke_vec
            if context is not None:
                context = torch.cat((context, stroke_vec[:, None, :]), dim=1)
        elif stroke_bucket is not None:
            raise ValueError("stroke_bucket was supplied to a model without stroke conditioning")

        min_ckpt_res = 32 if self.arch in {"v2_1", "v2_2"} else 64

        def level(module, x):
            if self.grad_checkpoint and self.training and x.shape[-1] >= min_ckpt_res:
                return checkpoint(module, x, cond, use_reentrant=False)
            return module(x, cond)

        x = self.stem(self.unshuffle(torch.cat((x_t, layout_sdf, layout_mask), dim=1)))
        skips = []
        for i, encoder in enumerate(self.encoder):
            if i:
                x = self.down[i - 1](x)
            x = level(encoder, x)
            skips.append(x)
            if self.arch == "v2_2":
                if i >= 1:
                    attention = self.attention[i - 1]
                    if self.grad_checkpoint and self.training and x.shape[-1] >= 32:
                        x = checkpoint(attention, x, context, use_reentrant=False)
                    else:
                        x = attention(x, context)
            elif i >= 2:
                x = self.attention[i - 2](x, context)
        for i, decoder in enumerate(self.decoder):
            if i:
                x = self.up[i - 1](F.interpolate(x, scale_factor=2, mode="nearest"))
            x = level(decoder, torch.cat((x, skips.pop()), dim=1))
            if self.decoder_attention is not None and i < len(self.decoder_attention):
                attention = self.decoder_attention[i]
                if (self.arch == "v2_2" and self.grad_checkpoint and self.training
                        and x.shape[-1] >= 32):
                    x = checkpoint(attention, x, context, use_reentrant=False)
                else:
                    x = attention(x, context)
        return self.head(x)
