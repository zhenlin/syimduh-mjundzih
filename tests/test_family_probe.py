import pytest
import torch

from sdmd.eval.family_probe import family_scores, prototype_logits, unseen_retrieval


def row(cluster, family):
    return {"codepoint": cluster, "family_key": family, "variant_cluster_id": cluster, "family_tags": []}


def test_family_scores_macro_weights_clusters_and_preserves_stable_ties():
    rows = [row(1, "a:x"), row(1, "a:x"), row(2, "a:x"), row(3, "b:y")]
    logits = torch.tensor([[1., 1., 0.], [0., 2., 0.], [0., 1., 2.], [0., 2., 0.]])
    result = family_scores(logits, rows, ["a:x", "b:y", "c:z"])
    assert result["n"] == 4 and result["clusters"] == 3 and result["families"] == 2
    assert result["predictions"] == [["a:x", "b:y", "c:z"], ["b:y", "a:x", "c:z"],
                                     ["c:z", "b:y", "a:x"], ["b:y", "a:x", "c:z"]]
    assert result["top1"] == pytest.approx(.5)
    assert result["macro_top1"] == pytest.approx(.625)
    assert result["by_source"]["a"]["n"] == 3


def test_family_scores_rejects_unknown_target():
    with pytest.raises(ValueError, match="unknown target"):
        family_scores(torch.zeros(1, 1), [row(1, "missing")], ["known"])


def test_prototypes_vote_once_per_training_cluster_and_nearest_is_distinct():
    train = [row(1, "a:x"), row(1, "a:x"), row(2, "b:y")]
    features = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    query = torch.tensor([[1., 0.]])
    averaged = prototype_logits(features, train, query, ["a:x", "b:y"])
    nearest = prototype_logits(features, train, query, ["a:x", "b:y"], nearest=True)
    assert averaged.shape == (1, 2)
    assert averaged[0, 0] > averaged[0, 1]
    assert nearest[0, 0] == pytest.approx(1.)
    assert nearest[0, 1] == pytest.approx(0.)


def test_unseen_retrieval_singletons_are_unsupported_and_chance_is_exact():
    rows = [row(1, "a:x"), row(2, "a:x"), row(3, "b:y")]
    features = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    result = unseen_retrieval(features, rows)
    assert result["n_clusters"] == 3
    assert result["eligible"] == 2
    assert result["predictions"][2]["rank"] is None
    assert result["chance_top1"] == pytest.approx(1 / 2)
    assert result["chance_top5"] == pytest.approx(1.)
    assert result["top1"] == pytest.approx(1.)


def test_unseen_retrieval_ties_order_neighbours_by_cluster_id():
    rows = [row(9, "a:x"), row(2, "a:x"), row(4, "b:y")]
    features = torch.tensor([[1., 0.], [1., 0.], [1., 0.]])
    result = unseen_retrieval(features, rows)
    assert result["predictions"][0]["cluster"] == 2
    assert result["predictions"][0]["neighbours"] == [4, 9]
