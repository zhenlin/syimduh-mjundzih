"""Offline checks for the structural reader: shapes, heads, trainability and gradients.

No test downloads weights. Tiny stub backbones stand in for the ViT, except one
randomly initialised timm ViT-S check that builds the architecture offline.
"""

import copy

import pytest
import torch
from torch import nn

from sdmd.model.structural_reader import MODEL_DIM, NUM_HEADS, StructuralReader

OPERATORS = ["ATOM", "⿰", "⿳"]
ARITY = {"ATOM": 0, "⿰": 2, "⿳": 3}
QUERY_TABLE = [("⿰", 0), ("⿰", 1), ("⿳", 0), ("⿳", 1), ("⿳", 2)]
NUM_CHILDREN = 3
EMBED = 12
GRID = 16


class TinyBackbone(nn.Module):
    """Patch embedding with a 14-pixel stride, a class token and ``prefix - 1`` extra tokens."""

    def __init__(self, *, embed_dim: int = EMBED, prefix: int = 1, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.embed_dim = embed_dim
        self.num_prefix_tokens = prefix
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=14, stride=14)
        self.cls = nn.Parameter(torch.randn(1, prefix, embed_dim) * 0.1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.proj(x).flatten(2).transpose(1, 2)
        prefix = self.cls.expand(x.shape[0], -1, -1) + patches.mean(dim=1, keepdim=True)
        return torch.cat([prefix, patches], dim=1)


class BrokenBackbone(TinyBackbone):
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward_features(x)[:, :-1]


def make_reader(backbone=None, head_seed: int = 3, **overrides) -> StructuralReader:
    config = dict(
        operators=OPERATORS,
        arity=ARITY,
        query_table=QUERY_TABLE,
        num_children=NUM_CHILDREN,
        backbone=backbone if backbone is not None else TinyBackbone(),
        init="random",
        head_seed=head_seed,
    )
    config.update(overrides)
    return StructuralReader(**config)


def glyphs(batch: int = 2, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    # Small values keep most pixels inside the linear part of the 8 px ramp.
    return 0.02 * torch.randn(batch, 1, 128, 128, generator=generator)


def test_output_shapes_and_dtypes():
    reader = make_reader().eval()
    with torch.no_grad():
        out = reader(glyphs(3))
    assert out.root_logits.shape == (3, len(OPERATORS))
    assert out.child_logits.shape == (3, len(QUERY_TABLE), NUM_CHILDREN)
    assert out.root_logits.dtype == torch.float32
    assert out.child_logits.dtype == torch.float32
    assert out.attention is None


def test_query_index_and_arity_follow_the_operator_order():
    reader = make_reader()
    assert reader.operators == tuple(OPERATORS)
    assert reader.arity_by_root_index == (0, 2, 3)
    assert reader.query_index == {(1, 0): 0, (1, 1): 1, (2, 0): 2, (2, 1): 3, (2, 2): 4}
    assert reader.num_queries == len(QUERY_TABLE)


def test_return_attention_shapes_and_normalisation():
    reader = make_reader().eval()
    with torch.no_grad():
        plain = reader(glyphs(2))
        out = reader(glyphs(2), return_attention=True)
    assert out.attention is not None
    assert out.attention.shape == (2, NUM_HEADS, len(QUERY_TABLE), GRID * GRID)
    assert torch.allclose(out.attention.sum(dim=-1), torch.ones(2, NUM_HEADS, len(QUERY_TABLE)), atol=1e-5)
    # The explicit softmax path must agree with scaled dot-product attention.
    assert torch.allclose(plain.child_logits, out.child_logits, atol=1e-5)
    assert torch.allclose(plain.root_logits, out.root_logits, atol=1e-6)


def test_wrong_backbone_token_count_is_rejected():
    reader = make_reader(backbone=BrokenBackbone())
    with pytest.raises(ValueError, match="backbone tokens"):
        reader(glyphs(1))


def test_wrong_sdf_shape_is_rejected():
    reader = make_reader()
    with pytest.raises(ValueError):
        reader(torch.zeros(1, 1, 64, 64))


def test_prefix_tokens_are_stripped_and_class_token_is_used():
    reader = make_reader(backbone=TinyBackbone(prefix=2)).eval()
    with torch.no_grad():
        base = reader(glyphs(2)).root_logits
        # Changing the class token must change the root logits.
        # A non-constant shift survives LayerNorm, unlike a uniform one.
        reader.backbone.cls.add_(torch.linspace(-1.0, 1.0, EMBED))
        changed = reader(glyphs(2)).root_logits
    assert not torch.allclose(base, changed)


def test_identical_backbone_and_head_seed_give_identical_readers():
    backbone = TinyBackbone(seed=5)
    first = make_reader(backbone=backbone, head_seed=11)
    second = make_reader(backbone=copy.deepcopy(backbone), head_seed=11)
    assert first.state_dict().keys() == second.state_dict().keys()
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name]), name


def test_head_seed_changes_head_and_global_rng_is_untouched():
    backbone = TinyBackbone(seed=5)
    torch.manual_seed(1)
    before = torch.get_rng_state()
    first = make_reader(backbone=copy.deepcopy(backbone), head_seed=11)
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(2)  # global state must not influence the head
    second = make_reader(backbone=copy.deepcopy(backbone), head_seed=11)
    third = make_reader(backbone=copy.deepcopy(backbone), head_seed=12)
    for name, tensor in first.state_dict().items():
        if name.startswith("backbone."):
            continue
        assert torch.equal(tensor, second.state_dict()[name]), name
    assert not torch.equal(first.classifier.weight, third.classifier.weight)


def test_all_backbone_parameters_are_trainable():
    reader = make_reader()
    params = reader.backbone_parameters()
    assert params
    assert all(p.requires_grad for p in params)
    assert all(p.requires_grad for p in reader.head_parameters())


def test_input_gradients_are_finite_and_nonzero():
    reader = make_reader()
    sdf = glyphs(2).requires_grad_(True)
    out = reader(sdf)
    (out.root_logits.sum() + out.child_logits.sum()).backward()
    assert sdf.grad is not None
    assert torch.isfinite(sdf.grad).all()
    assert float(sdf.grad.abs().sum()) > 0.0


def test_random_timm_backbone_builds_offline_with_expected_geometry():
    reader = StructuralReader(
        operators=OPERATORS,
        arity=ARITY,
        query_table=QUERY_TABLE,
        num_children=NUM_CHILDREN,
        init="random",
        head_seed=0,
    )
    assert reader.embed_dim == 384
    assert reader.num_prefix_tokens == 1
    assert reader.backbone_parameters() and all(
        p.requires_grad for p in reader.backbone_parameters()
    )
    twin = StructuralReader(
        operators=OPERATORS,
        arity=ARITY,
        query_table=QUERY_TABLE,
        num_children=NUM_CHILDREN,
        init="random",
        head_seed=0,
    )
    for name, tensor in reader.state_dict().items():
        assert torch.equal(tensor, twin.state_dict()[name]), name
    with torch.no_grad():
        out = reader.eval()(glyphs(1))
    assert out.child_logits.shape == (1, len(QUERY_TABLE), NUM_CHILDREN)


@pytest.mark.parametrize(
    "overrides",
    [
        {"init": "pretend"},
        {"img_size": 225},
        {"query_table": [("ATOM", 0)]},
        {"query_table": [("⿰", 2)]},
        {"query_table": [("⿰", 0), ("⿰", 0)]},
        {"query_table": [("奇", 0)]},
        {"query_table": []},
        {"num_children": 0},
        {"operators": ["ATOM", "ATOM", "⿰"]},
    ],
)
def test_invalid_configurations_are_rejected(overrides):
    with pytest.raises(ValueError):
        make_reader(**overrides)
