"""CLI, checkpoint and iterator checks for optional glyph squeeze."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch

from sdmd.data_v2 import normalise_component_scale
from tools import train_reader


def _args(*extra):
    return train_reader._parser().parse_args([*extra])


def test_glyph_squeeze_flag_defaults_off_and_documents_augmentation(capsys):
    assert _args().glyph_squeeze is False
    assert _args("--glyph-squeeze").glyph_squeeze is True
    with pytest.raises(SystemExit):
        train_reader._parser().parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "25% probability" in help_text
    assert "60–90%" in help_text
    assert "x=116 (80% probability)" in help_text
    assert "x=12 (20% probability)" in help_text
    assert "128px canvas" in help_text
    assert "height fixed" in help_text
    assert "independent of component-scale warping" in help_text


def test_glyph_squeeze_is_in_config_and_missing_programmatic_arg_defaults_off():
    off = _args()
    assert train_reader._config(off)["glyph_squeeze"] is False
    del off.glyph_squeeze
    assert train_reader._config(off)["glyph_squeeze"] is False
    assert train_reader._config(_args("--glyph-squeeze"))["glyph_squeeze"] is True


@pytest.mark.parametrize(
    "split,expected",
    [("train", True), ("val_in", False), ("val_ood", False)],
)
def test_glyph_squeeze_only_reaches_training_iterator(monkeypatch, split, expected):
    captured = {}

    class StubIterator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = ModuleType("sdmd.data_v2")
    module.GlyphBatchIterator = StubIterator
    module.normalise_component_scale = normalise_component_scale
    monkeypatch.setitem(sys.modules, "sdmd.data_v2", module)
    args = _args("--glyph-squeeze")

    result = train_reader._iterator(args, split, torch.device("cpu"))

    assert isinstance(result, StubIterator)
    assert captured["glyph_squeeze"] is expected
    assert captured["augment"] is (split == "train")


def test_legacy_resume_defaults_missing_glyph_squeeze_to_false():
    current = _args()
    saved = train_reader._config(current)
    del saved["glyph_squeeze"]
    train_reader._validate_resume_config(current, saved)

    enabled = _args("--glyph-squeeze")
    with pytest.raises(ValueError, match="glyph_squeeze"):
        train_reader._validate_resume_config(enabled, saved)


def test_resume_rejects_changed_glyph_squeeze_setting():
    enabled = _args("--glyph-squeeze")
    disabled = _args()
    with pytest.raises(ValueError, match="glyph_squeeze"):
        train_reader._validate_resume_config(enabled, train_reader._config(disabled))
    with pytest.raises(ValueError, match="glyph_squeeze"):
        train_reader._validate_resume_config(disabled, train_reader._config(enabled))
