import pytest
import torch

from sdmd.curation.novelty import deduplicate_batch, robust_iou_against_reference


def test_query_chunks_match_single_pass_with_exclusions_and_ties():
    generator = torch.Generator().manual_seed(7)
    refs = (torch.rand((13, 16, 16), generator=generator) > 0.7).float()
    refs[4] = refs[3]
    queries = refs[[3, 1, 5, 8, 3, 9, 0]]
    clusters = list(range(len(refs)))
    excluded = ([12, 1, 5, 8, 3, 9, 0], clusters)
    kwargs = dict(max_shift=1, chunk_size=5, exclude_clusters=excluded)
    expected = robust_iou_against_reference(queries, refs, query_batch_size=100, **kwargs)
    actual = robust_iou_against_reference(queries, refs, query_batch_size=2, **kwargs)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


def test_query_batch_size_must_be_positive():
    masks = torch.ones((1, 8, 8))
    with pytest.raises(ValueError, match="positive"):
        robust_iou_against_reference(masks, masks, query_batch_size=0)


def test_dedup_retains_first_duplicate():
    masks = torch.zeros((4, 16, 16))
    masks[0, 3:7, 3:7] = 1
    masks[1] = masks[0]
    masks[2, 2:14, 8:14] = 1
    masks[3] = masks[2]
    assert deduplicate_batch(masks, 0.9, max_shift=1) == [True, False, True, False]
