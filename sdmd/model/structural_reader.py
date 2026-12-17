"""Visual reader for structural IDS descriptions (v3c).

A clamped SDF glyph is rendered at 224 px and encoded by a ViT whose blocks
all remain trainable. The class token predicts the root operator, including
ATOM. The 256 patch tokens are projected to a 256-wide memory with a fixed 2D
sine/cosine position encoding on the keys. One four-head cross-attention block
answers a learned query for each (root, position) pair of the query table and
a shared classifier scores every training child at that position.

Event probabilities are computed by :mod:`sdmd.model.structural_loss` from the
returned log-softmax-ready logits.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdmd.model.dino_features import sdf_to_imagenet_rgb

DINO_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
INITS = ("dino", "random")
ENCODER_IMG_SIZE = 224
PATCH_SIZE = 14
CLAMP_PX = 8.0
MODEL_DIM = 256
NUM_HEADS = 4
MLP_DIM = 512
EMBED_INIT_STD = 0.02
#: Seed for the random ViT-S initialisation when no backbone is supplied.
RANDOM_BACKBONE_SEED = 20261212


@dataclass
class ReaderOutput:
    """Logits for a batch of glyphs.

    ``root_logits`` is ``(B, O)`` and ``child_logits`` is ``(B, Q, V)``, both
    float32. ``attention`` is ``(B, heads, Q, 256)`` and is ``None`` unless the
    reader was called with ``return_attention=True``.
    """

    root_logits: Tensor
    child_logits: Tensor
    attention: Tensor | None


def _sincos_2d(grid: int, dim: int) -> Tensor:
    """Fixed 2D sine/cosine encoding ``(grid*grid, dim)``, row-major patches."""
    if dim % 4 != 0:
        raise ValueError("position encoding width must be divisible by four")
    quarter = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float64) / quarter))
    positions = torch.arange(grid, dtype=torch.float64)
    rows, cols = torch.meshgrid(positions, positions, indexing="ij")

    def axis(values: Tensor) -> Tensor:
        angles = values.reshape(-1, 1) * omega
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    return torch.cat([axis(rows), axis(cols)], dim=1).to(torch.float32)


def _split_heads(x: Tensor) -> Tensor:
    """``(B, L, D)`` to ``(B, H, L, D/H)``."""
    batch, length, width = x.shape
    return x.reshape(batch, length, NUM_HEADS, width // NUM_HEADS).transpose(1, 2)


class StructuralReader(nn.Module):
    """ViT reader predicting a root operator and one child per (root, position).

    Parameters
    ----------
    operators:
        Root strings, ATOM included, in vocabulary order. Root indices are
        positions in this list.
    arity:
        ``{root: number of direct children}`` covering every operator.
    query_table:
        ``(root, position)`` pairs, one query per pair. Positions are zero-based
        and must be smaller than the root's arity.
    num_children:
        Size ``V`` of the training child vocabulary.
    backbone:
        Optional encoder exposing ``forward_features(x)`` that returns
        ``(B, prefix + grid*grid, C)``, plus ``num_prefix_tokens`` and
        ``embed_dim``. When ``None`` a timm ViT-S/14 is created.
    init:
        ``"dino"`` loads the pretrained DINOv2 weights; ``"random"`` creates a
        deterministically seeded random initialisation. Only used when
        ``backbone`` is ``None``.
    img_size:
        Encoder input resolution, a multiple of 14.
    head_seed:
        Seed for a private generator that initialises every non-backbone
        parameter, so readers with equal backbones and seeds are identical.

    Construction does not change the global torch random state.
    """

    def __init__(
        self,
        *,
        operators: Sequence[str],
        arity: Mapping[str, int],
        query_table: Sequence[tuple[str, int]],
        num_children: int,
        backbone: nn.Module | None = None,
        init: str = "dino",
        img_size: int = ENCODER_IMG_SIZE,
        head_seed: int = 0,
    ) -> None:
        super().__init__()
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        if img_size <= 0 or img_size % PATCH_SIZE != 0:
            raise ValueError(f"img_size must be a positive multiple of {PATCH_SIZE}")
        if num_children < 1:
            raise ValueError("num_children must be positive")

        ops = list(operators)
        if not ops or len(set(ops)) != len(ops):
            raise ValueError("operators must be a non-empty list of distinct roots")
        for op in ops:
            if op not in arity or int(arity[op]) < 0:
                raise ValueError(f"operator {op!r} needs a non-negative arity")
        op_index = {op: i for i, op in enumerate(ops)}

        table: list[tuple[int, int]] = []
        for root, position in query_table:
            if root not in op_index:
                raise ValueError(f"query root {root!r} is not an operator")
            if arity[root] == 0 or not 0 <= int(position) < int(arity[root]):
                raise ValueError(f"query ({root!r}, {position}) is outside the root's arity")
            key = (op_index[root], int(position))
            if key in table:
                raise ValueError(f"duplicate query ({root!r}, {position})")
            table.append(key)
        if not table:
            raise ValueError("query_table must not be empty")

        self.operators = tuple(ops)
        self.operator_index = op_index
        self.arity_by_root_index = tuple(int(arity[op]) for op in ops)
        self.query_table = tuple(table)
        #: ``(root index, position) -> query row``, as used by the event scorer.
        self.query_index = {key: row for row, key in enumerate(table)}
        self.num_children = int(num_children)
        self.img_size = int(img_size)
        self.grid = self.img_size // PATCH_SIZE

        with torch.random.fork_rng(devices=[]):
            if backbone is None:
                torch.manual_seed(RANDOM_BACKBONE_SEED)
                backbone = timm.create_model(
                    DINO_MODEL_NAME,
                    pretrained=(init == "dino"),
                    num_classes=0,
                    img_size=self.img_size,
                )
        self.init = init
        self.backbone = backbone
        self.num_prefix_tokens = int(backbone.num_prefix_tokens)
        self.embed_dim = int(getattr(backbone, "embed_dim", None) or backbone.num_features)

        max_position = max(position for _, position in table) + 1
        with torch.random.fork_rng(devices=[]):
            self.root_norm = nn.LayerNorm(self.embed_dim)
            self.root_head = nn.Linear(self.embed_dim, len(ops))
            self.patch_proj = nn.Linear(self.embed_dim, MODEL_DIM)
            self.key_proj = nn.Linear(MODEL_DIM, MODEL_DIM)
            self.value_proj = nn.Linear(MODEL_DIM, MODEL_DIM)
            self.op_embed = nn.Embedding(len(ops), MODEL_DIM)
            self.ord_embed = nn.Embedding(max_position, MODEL_DIM)
            self.attn_out = nn.Linear(MODEL_DIM, MODEL_DIM)
            self.attn_norm = nn.LayerNorm(MODEL_DIM)
            self.mlp = nn.Sequential(
                nn.Linear(MODEL_DIM, MLP_DIM), nn.GELU(), nn.Linear(MLP_DIM, MODEL_DIM)
            )
            self.classifier = nn.Linear(MODEL_DIM, self.num_children)
        self._init_head(head_seed)

        self.register_buffer(
            "pos_embed", _sincos_2d(self.grid, MODEL_DIM), persistent=False
        )
        self.register_buffer(
            "_query_root",
            torch.tensor([root for root, _ in table], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_query_pos",
            torch.tensor([pos for _, pos in table], dtype=torch.long),
            persistent=False,
        )

    @property
    def num_queries(self) -> int:
        return len(self.query_table)

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.named_parameters() if name.startswith("backbone.")]

    def head_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.named_parameters() if not name.startswith("backbone.")]

    def _init_head(self, seed: int) -> None:
        """Overwrite every head parameter with draws from a generator seeded by ``seed``."""
        generator = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for name, module in self.named_modules():
                if name == "backbone" or name.startswith("backbone."):
                    continue
                if isinstance(module, nn.Linear):
                    bound = 1.0 / math.sqrt(module.in_features)
                    module.weight.copy_(
                        torch.empty_like(module.weight).uniform_(-bound, bound, generator=generator)
                    )
                    if module.bias is not None:
                        module.bias.copy_(
                            torch.empty_like(module.bias).uniform_(-bound, bound, generator=generator)
                        )
                elif isinstance(module, nn.Embedding):
                    module.weight.copy_(
                        torch.empty_like(module.weight).normal_(
                            0.0, EMBED_INIT_STD, generator=generator
                        )
                    )

    def forward(self, sdf: Tensor, *, return_attention: bool = False) -> ReaderOutput:
        """Return root and child logits for clamped SDFs ``(B, 1, 128, 128)``.

        The graph is kept for every parameter and for ``sdf``, so the outputs
        can be differentiated with respect to the input glyph.
        """
        rgb = sdf_to_imagenet_rgb(sdf, img_size=self.img_size, clamp_px=CLAMP_PX)
        tokens = self.backbone.forward_features(rgb)
        expected = self.num_prefix_tokens + self.grid * self.grid
        if tokens.ndim != 3 or tokens.shape[1] != expected or tokens.shape[2] != self.embed_dim:
            raise ValueError(
                f"expected (B, {expected}, {self.embed_dim}) backbone tokens "
                f"({self.num_prefix_tokens} prefix + {self.grid}x{self.grid} patches), "
                f"got {tuple(tokens.shape)}"
            )
        batch = tokens.shape[0]
        cls_token = tokens[:, 0]
        patches = tokens[:, self.num_prefix_tokens :]

        root_logits = self.root_head(self.root_norm(cls_token))

        features = self.patch_proj(patches)
        keys = self.key_proj(features) + self.pos_embed
        values = self.value_proj(features)
        queries = self.op_embed(self._query_root) + self.ord_embed(self._query_pos)
        queries = queries.unsqueeze(0).expand(batch, -1, -1)
        num_queries = queries.shape[1]

        q = _split_heads(queries)
        k = _split_heads(keys)
        v = _split_heads(values)
        attention: Tensor | None = None
        if return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
            attention = scores.softmax(dim=-1)
            attended = torch.matmul(attention, v)
        else:
            attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, num_queries, MODEL_DIM)

        hidden = self.attn_norm(queries + self.attn_out(attended))
        hidden = hidden + self.mlp(hidden)
        child_logits = self.classifier(hidden)
        return ReaderOutput(
            root_logits=root_logits.float(),
            child_logits=child_logits.float(),
            attention=attention,
        )
