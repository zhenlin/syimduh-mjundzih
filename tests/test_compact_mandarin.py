from dataclasses import replace

import pytest
import torch

from sdmd.model.compact_mandarin import CompactMandarinEmbedder
from sdmd.types import SyllableInventorySpec


NAMES = ("initial_idx", "place_idx", "manner_idx", "medial_idx",
         "nucleus_idx", "coda_idx", "rime_idx", "tone_idx")
CARDINALITIES = (3, 2, 2, 2, 2, 2, 3, 2)


def inventory(*, variety="mandarin", names=NAMES, table=None):
    if table is None:
        table = torch.tensor([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 1, 1],
            [2, 1, 0, 0, 0, 1, 2, 0],
            [0, 0, 1, 1, 0, 0, 0, 1],
        ], dtype=torch.int64)
    return SyllableInventorySpec(
        variety=variety, syllables=tuple(f"s{i}" for i in range(len(table))),
        feature_names=tuple(names), feature_cardinalities=CARDINALITIES,
        feature_table=table,
    )


def test_fixed_inventory_vectors_are_unit_norm_distinct_and_parameter_free():
    model = CompactMandarinEmbedder(inventory())
    vectors = model()
    assert vectors.shape == (4, 32)
    torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(4), atol=2e-6, rtol=0)
    assert torch.unique(vectors, dim=0).shape[0] == 4
    assert not list(model.parameters())
    assert model.dim == 32 and model.num_syllables == 4 and model.variety == "mandarin"
    assert model.feature_names == NAMES and model.feature_cardinalities == CARDINALITIES
    assert model.residual_penalty.shape == () and model.residual_penalty.item() == 0
    assert torch.equal(model(), model.embed_from_features(model.feature_table))


def test_named_feature_weights_preserve_exact_categorical_cosines():
    spec = inventory()
    model = CompactMandarinEmbedder(spec)
    vectors = model()
    weights = {
        "place_idx": 3 / 16, "manner_idx": 3 / 16,
        "medial_idx": 1 / 6, "nucleus_idx": 1 / 6,
        "coda_idx": 1 / 6, "tone_idx": 1 / 8,
    }
    for i in range(len(spec.syllables)):
        for j in range(len(spec.syllables)):
            expected = sum(weight for name, weight in weights.items()
                           if spec.feature_table[i, spec.feature_names.index(name)] ==
                           spec.feature_table[j, spec.feature_names.index(name)])
            torch.testing.assert_close(vectors[i] @ vectors[j], torch.tensor(expected), atol=2e-6, rtol=0)


def test_ignored_initial_and_rime_do_not_change_single_or_batched_candidates():
    model = CompactMandarinEmbedder(inventory())
    first = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0])
    changed_ignored = torch.tensor([2, 0, 0, 0, 0, 0, 2, 0])
    one = model.embed_from_features(first)
    other = model.embed_from_features(changed_ignored)
    assert one.shape == (32,) and torch.equal(one, other)
    batch = model.embed_from_features(torch.stack((first, changed_ignored)))
    assert batch.shape == (2, 32) and torch.equal(batch[0], batch[1])
    assert torch.equal(one, batch[0])


def test_arbitrary_gap_candidates_and_leading_batch_dimensions():
    model = CompactMandarinEmbedder(inventory())
    gaps = torch.tensor([
        [[2, 1, 1, 0, 1, 1, 2, 0], [0, 1, 0, 1, 1, 0, 1, 1]],
        [[1, 0, 1, 1, 0, 1, 1, 0], [2, 1, 0, 0, 1, 0, 2, 1]],
    ])
    vectors = model.embed_from_features(gaps)
    assert vectors.shape == (2, 2, 32)
    torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(2, 2), atol=2e-6, rtol=0)


@pytest.mark.parametrize("features", [
    [0, 0], [0.0] * 8, [3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3],
    [0, -1, 0, 0, 0, 0, 0, 0],
])
def test_candidate_inputs_are_shape_dtype_and_range_checked(features):
    model = CompactMandarinEmbedder(inventory())
    expected_error = TypeError if any(isinstance(x, float) for x in features) else ValueError
    with pytest.raises(expected_error):
        model.embed_from_features(features)


def test_schema_variety_and_inventory_distinguishability_guards():
    with pytest.raises(ValueError, match="Mandarin"):
        CompactMandarinEmbedder(inventory(variety="cantonese"))
    bad_names = (*NAMES[:-1], "wrong_tone")
    with pytest.raises(ValueError, match="schema"):
        CompactMandarinEmbedder(inventory(names=bad_names))
    table = torch.tensor([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 2, 0],
    ], dtype=torch.int64)
    with pytest.raises(ValueError, match="distinguish"):
        CompactMandarinEmbedder(inventory(table=table))


def test_column_order_is_irrelevant_and_oversized_tables_are_rejected():
    spec = inventory()
    reversed_spec = replace(
        spec, feature_names=NAMES[::-1], feature_cardinalities=CARDINALITIES[::-1],
        feature_table=spec.feature_table.flip(-1),
    )
    torch.testing.assert_close(CompactMandarinEmbedder(spec)(), CompactMandarinEmbedder(reversed_spec)())
    too_wide = replace(spec, feature_cardinalities=(*CARDINALITIES[:-1], 32))
    with pytest.raises(ValueError, match="dimensions"):
        CompactMandarinEmbedder(too_wide)
