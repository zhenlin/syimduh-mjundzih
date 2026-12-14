import hashlib

import pytest
import torch

from sdmd.eval.family_features import build_reader, extract_features, make_tail
from sdmd.types import SyllableInventorySpec


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def inventory():
    return SyllableInventorySpec(
        variety="mandarin", syllables=("ma1", "ma2", "ba1"),
        feature_names=("initial", "tone"), feature_cardinalities=(2, 2),
        feature_table=torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int64),
    )


def test_seeded_reader_is_frozen_and_deterministic():
    first = build_reader(inventory(), 22)
    second = build_reader(inventory(), 22)
    assert not first.training
    assert all(not parameter.requires_grad for parameter in first.parameters())
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


def test_features_shapes_parity_and_no_gradients():
    reader = build_reader(inventory(), 7)
    sdf = torch.randn(3, 1, 128, 128)
    features = extract_features(reader, sdf, batch_size=2, include_spatial=True, include_ink=True)
    assert features["pooled"].shape == (3, 256)
    assert features["early"].shape == (3, 256)
    assert features["late"].shape == (3, 1024)
    assert features["spatial"].shape == (3, 192, 16, 16)
    assert features["ink"].shape == (3, 1024)
    assert all(value.dtype == torch.float32 and value.device == sdf.device for value in features.values())
    expected_ink = torch.nn.functional.adaptive_avg_pool2d((sdf.float() > 0).float(), (32, 32)).flatten(1)
    torch.testing.assert_close(features["ink"], expected_ink)
    with torch.no_grad():
        expected = reader(sdf).z_phon
    assert torch.equal(features["pooled"], expected)
    assert all(value.grad_fn is None for value in features.values())
    assert all(parameter.grad is None for parameter in reader.parameters())


def test_tail_is_independent_trainable_copy_and_matches_reader():
    reader = build_reader(inventory(), 9)
    sdf = torch.randn(2, 1, 128, 128)
    features = extract_features(reader, sdf, include_spatial=True)
    tail = make_tail(reader).eval()
    torch.testing.assert_close(tail(features["spatial"]), features["pooled"], rtol=1e-5, atol=1e-6)
    assert any(parameter.requires_grad for parameter in tail.parameters())
    assert all(parameter.grad is None for parameter in reader.parameters())
    assert tail.stage2[0].depthwise.weight.data_ptr() != reader.backbone.stage2[0].depthwise.weight.data_ptr()


def _write_checkpoint(path, inv, *, split="b" * 64, config=None):
    model = build_reader(inv, 11)
    torch.save({
        "model_state": model.state_dict(),
        "config": config or {"model": "pooled", "languages": ("mandarin",),
                             "supervision": "reading-only", "reading_loss": "set"},
        "inventories": {"mandarin": {
            "syllables": inv.syllables, "feature_names": inv.feature_names,
            "feature_cardinalities": inv.feature_cardinalities, "feature_table": inv.feature_table,
        }},
        "split_sha256": split,
    }, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_checkpoint_load_and_guards(tmp_path):
    inv = inventory()
    path = tmp_path / "reader.pt"
    digest = _write_checkpoint(path, inv)
    reader = build_reader(inv, 99, checkpoint=path, sha256=digest, split_sha256="b" * 64)
    assert not reader.training and all(not p.requires_grad for p in reader.parameters())
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        build_reader(inv, 99, checkpoint=path, sha256="0" * 64, split_sha256="b" * 64)
    with pytest.raises(ValueError, match="split SHA-256"):
        build_reader(inv, 99, checkpoint=path, sha256=digest, split_sha256="c" * 64)
    with pytest.raises(ValueError, match="inventory"):
        build_reader(SyllableInventorySpec(
            variety="mandarin", syllables=("ma1", "ma2"), feature_names=inv.feature_names,
            feature_cardinalities=inv.feature_cardinalities, feature_table=inv.feature_table[:2],
        ), 99, checkpoint=path, sha256=digest, split_sha256="b" * 64)


def test_checkpoint_requires_supported_pooled_config(tmp_path):
    path = tmp_path / "bad.pt"
    digest = _write_checkpoint(path, inventory(), config={
        "model": "slot", "languages": ("mandarin",), "supervision": "reading-only", "reading_loss": "set",
    })
    with pytest.raises(ValueError, match="pooled, reading-only"):
        build_reader(inventory(), 11, checkpoint=path, sha256=digest, split_sha256="b" * 64)


def test_checkpoint_reading_loss_can_be_locked_and_legacy_defaults_to_set(tmp_path):
    path = tmp_path / "legacy.pt"
    digest = _write_checkpoint(path, inventory(), config={
        "model": "pooled", "languages": ("mandarin",), "supervision": "reading-only",
    })
    build_reader(inventory(), 11, checkpoint=path, sha256=digest, split_sha256="b" * 64, reading_loss="set")
    with pytest.raises(ValueError, match="pooled, reading-only"):
        build_reader(inventory(), 11, checkpoint=path, sha256=digest, split_sha256="b" * 64,
                     reading_loss="hierarchical")
    with pytest.raises(ValueError, match="reading_loss"):
        build_reader(inventory(), 11, reading_loss="other")
