import pytest
import torch

from sdmd.eval.family_contrast import component_contrast


def row(cluster, codepoint, phonetic, semantic):
    return {
        "variant_cluster_id": cluster,
        "codepoint": codepoint,
        "mmah_type": "pictophonetic",
        "mmah_phonetic": phonetic,
        "mmah_semantic": semantic,
        "family_key": f"mmah:{phonetic}",
    }


def test_component_contrast_collapses_variants_and_skips_ambiguous_clusters():
    rows = [
        row(1, 20, "A", "X"), row(1, 10, "A", "X"),  # use row at codepoint 10
        row(2, 30, "A", "Y"),
        row(3, 40, "B", "X"),
        row(4, 50, "A", "Z"), row(4, 51, "A", "W"),  # excluded: conflicting pair
        row(5, 60, "C", "Q"),  # eligible cluster, but no contrast partners
    ]
    features = torch.tensor([
        [0., 1.], [1., 0.], [1., 0.], [0., 1.],
        [1., 0.], [1., 0.], [1., 0.],
    ])
    result = component_contrast(features, rows)
    assert result["eligible_clusters"] == 4
    assert result["anchors"] == 1
    assert result["families"] == 1
    assert result["triplets"] == 1
    # Cluster 1's selected vector is the row for codepoint 10, which prefers
    # the shared-phonetic candidate over the shared-semantic candidate.
    assert result["predictions"] == [
        {"cluster": 1, "family": "mmah:A", "win_rate": 1.0},
    ]
    assert result["win_rate"] == pytest.approx(1.)
    assert result["macro_win_rate"] == pytest.approx(1.)


def test_component_contrast_counts_ties_as_half_and_empty_is_safe():
    rows = [row(1, 1, "A", "X"), row(2, 2, "A", "Y"), row(3, 3, "B", "X")]
    features = torch.tensor([[1., 0.], [0., 1.], [0., 1.]])
    result = component_contrast(features, rows)
    assert result["predictions"][0]["win_rate"] == pytest.approx(.5)
    assert result["win_rate"] == pytest.approx(.5)

    empty = component_contrast(torch.empty((0, 2)), [])
    assert empty == {
        "eligible_clusters": 0, "anchors": 0, "families": 0, "triplets": 0,
        "win_rate": None, "triplet_win_rate": None, "macro_win_rate": None, "predictions": [],
    }


def test_win_rate_gives_each_anchor_equal_weight_despite_unequal_triplets():
    rows = [
        row(1, 1, "A", "X"), row(2, 2, "A", "Y"), row(3, 3, "A", "Z"),
        row(4, 4, "B", "X"),
        row(5, 5, "C", "W"), row(6, 6, "C", "V"), row(7, 7, "D", "W"),
    ]
    features = torch.tensor([
        [1., 0.], [1., 0.], [1., 0.], [0., 1.],
        [1., 0.], [0., 1.], [1., 0.],
    ])
    result = component_contrast(features, rows)
    assert result["triplets"] == 3
    assert result["predictions"] == [
        {"cluster": 1, "family": "mmah:A", "win_rate": 1.0},
        {"cluster": 5, "family": "mmah:C", "win_rate": 0.0},
    ]
    assert result["win_rate"] == pytest.approx(.5)
    assert result["macro_win_rate"] == pytest.approx(.5)
    assert result["triplet_win_rate"] == pytest.approx(2 / 3)


def test_component_contrast_eligibility_requires_pictophonetic_matching_family():
    rows = [row(1, 1, "A", "X"), row(2, 2, "A", "Y"), row(3, 3, "B", "X")]
    rows[1]["family_key"] = "other"
    rows[2]["mmah_type"] = "ideographic"
    result = component_contrast(torch.eye(3), rows)
    assert result["eligible_clusters"] == 1
    assert result["anchors"] == 0
    assert result["win_rate"] is None
