"""Offline tests for the MMAH component ruler, using hand-made rectangles and records."""

from __future__ import annotations

import json

import numpy as np

from sdmd.eval.component_masks import (
    component_label_map,
    load_mmah,
    operator,
    top_level_child_tokens,
    top_level_children,
)

LEFT = "M 100 100 L 400 100 L 400 800 L 100 800 Z"
RIGHT = "M 600 100 L 900 100 L 900 800 L 600 800 Z"
HUGE = "M 0 0 L 1024 0 L 1024 1024 L 0 1024 Z"


def _ink_two_rectangles() -> np.ndarray:
    """Two slightly larger rectangles placed at a different offset from the strokes."""
    ink = np.zeros((128, 128), dtype=bool)
    ink[14:101, 14:53] = True
    ink[14:101, 72:113] = True
    return ink


def _two_group_record(extra_unmatched: bool = False) -> tuple[dict, dict]:
    matches: list = [[0], [1]]
    strokes = [LEFT, RIGHT]
    if extra_unmatched:
        matches += [None, []]
        strokes += [HUGE, HUGE]
    return {"character": "甲", "decomposition": "⿰丨丨", "matches": matches}, {
        "character": "甲", "strokes": strokes,
    }


def test_two_groups_split_left_and_right_after_bbox_alignment():
    dictionary, graphics = _two_group_record()
    ink = _ink_two_rectangles()
    labels = component_label_map(dictionary, graphics, ink)
    assert labels is not None
    assert labels.shape == (128, 128) and labels.dtype == np.int64
    assert (labels[~ink] == 0).all()
    assert (labels[ink] > 0).all()
    assert (labels[:, :60][ink[:, :60]] == 1).all()
    assert (labels[:, 60:][ink[:, 60:]] == 2).all()
    assert labels[50, 30] == 1 and labels[50, 90] == 2


def test_unmatched_strokes_are_ignored():
    ink = _ink_two_rectangles()
    plain = component_label_map(*_two_group_record(), ink)
    with_extra = component_label_map(*_two_group_record(extra_unmatched=True), ink)
    assert plain is not None and with_extra is not None
    np.testing.assert_array_equal(plain, with_extra)


def test_single_group_returns_none():
    dictionary = {"character": "甲", "matches": [[0], [0]]}
    graphics = {"character": "甲", "strokes": [LEFT, RIGHT]}
    assert component_label_map(dictionary, graphics, _ink_two_rectangles()) is None
    unmatched = {"character": "甲", "matches": [[0], None]}
    assert component_label_map(unmatched, graphics, _ink_two_rectangles()) is None


def test_empty_ink_returns_none():
    dictionary, graphics = _two_group_record()
    assert component_label_map(dictionary, graphics, np.zeros((128, 128), dtype=bool)) is None


def test_operator_parsing():
    assert operator({"decomposition": "⿰氵方"}) == "⿰"
    assert operator({"decomposition": "⿴囗口"}) == "⿴"
    assert operator({"decomposition": "⿻丨一"}) == "⿻"
    assert operator({"decomposition": "丿乀"}) is None
    assert operator({"decomposition": ""}) is None
    assert operator({}) is None


def test_top_level_children_counts_distinct_non_negative_first_elements():
    record = {"matches": [[0], [1, 2], [0], None, [], [2], [-1], [3, 0]]}
    assert top_level_children(record) == 4
    assert top_level_children({"matches": [None, []]}) == 0
    assert top_level_children({}) == 0


def test_load_mmah_keeps_characters_present_in_both_files(tmp_path):
    dictionary_path = tmp_path / "dictionary.jsonl"
    graphics_path = tmp_path / "graphics.jsonl"
    dictionary_lines = [
        {"character": "甲", "decomposition": "⿰丨丨", "matches": [[0], [1]]},
        {"character": "乙", "decomposition": "⿱一一", "matches": [[0]]},
    ]
    graphics_lines = [
        {"character": "乙", "strokes": [LEFT]},
        {"character": "丙", "strokes": [RIGHT]},
    ]
    dictionary_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dictionary_lines), encoding="utf-8")
    graphics_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graphics_lines), encoding="utf-8")

    loaded = load_mmah(dictionary_path, graphics_path)
    assert sorted(loaded) == ["乙"]
    assert loaded["乙"][0]["decomposition"] == "⿱一一"
    assert loaded["乙"][1]["strokes"] == [LEFT]
    assert load_mmah(dictionary_path, graphics_path, characters={"甲"}) == {}
    assert sorted(load_mmah(dictionary_path, graphics_path, characters={"乙", "丙"})) == ["乙"]


def test_return_keys_maps_each_label_to_its_top_level_child():
    # LEFT matches child 1 and RIGHT matches child 0, so the sorted keys are [0, 1].
    dictionary = {"character": "甲", "decomposition": "⿰丨丨", "matches": [[1], [0]]}
    graphics = {"character": "甲", "strokes": [LEFT, RIGHT]}
    labels, keys = component_label_map(dictionary, graphics, _ink_two_rectangles(), return_keys=True)
    assert labels is not None and keys == [0, 1]
    assert labels[50, 30] == 2 and keys[labels[50, 30] - 1] == 1
    assert labels[50, 90] == 1 and keys[labels[50, 90] - 1] == 0
    np.testing.assert_array_equal(labels, component_label_map(dictionary, graphics, _ink_two_rectangles()))


def test_return_keys_on_missing_map_is_none_and_empty_keys():
    dictionary = {"character": "甲", "matches": [[0], [0]]}
    graphics = {"character": "甲", "strokes": [LEFT, RIGHT]}
    assert component_label_map(dictionary, graphics, _ink_two_rectangles(), return_keys=True) == (None, [])
    empty = np.zeros((128, 128), dtype=bool)
    assert component_label_map(*_two_group_record(), empty, return_keys=True) == (None, [])


def test_top_level_child_tokens_serialises_each_child():
    assert top_level_child_tokens({"decomposition": "⿰丨丨"}) == ["丨", "丨"]
    assert top_level_child_tokens({"decomposition": "⿰口⿱口口"}) == ["口", "⿱口口"]
    assert top_level_child_tokens({"decomposition": "丿乀"}) is None
    assert top_level_child_tokens({"decomposition": "⿰丨"}) is None
    assert top_level_child_tokens({"decomposition": ""}) is None
    assert top_level_child_tokens({}) is None
