"""CLI and resume checks for optional component-scale augmentation."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch

from sdmd.data_v2 import normalise_component_scale
from tools import train_reader


def _args(*extra):
    return train_reader._parser().parse_args([*extra])


def test_component_scale_cli_defaults_to_zero_and_exposes_policy(capsys):
    args = _args()
    assert args.component_scale_px == 0.0
    with pytest.raises(SystemExit):
        train_reader._parser().parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "50% probability independently per axis" in help_text
    assert "zero keeps the baseline" in help_text


@pytest.mark.parametrize(
    "argv,expected",
    [
        (("--component-scale-px", "12"), 12.0),
        (("--component-scale-px", "12", "8"), (12.0, 8.0)),
        (("--component-scale-px", "7", "7"), 7.0),
    ],
)
def test_component_scale_arguments_are_canonical_in_config(argv, expected):
    args = _args(*argv)
    assert train_reader._config(args)["component_scale_px"] == expected


@pytest.mark.parametrize(
    "argv",
    [
        ("--component-scale-px", "-0.01"),
        ("--component-scale-px", "16.01"),
        ("--component-scale-px", "nan"),
        ("--component-scale-px", "inf"),
        ("--component-scale-px", "1", "2", "3"),
    ],
)
def test_component_scale_rejects_malformed_values(argv):
    args = _args(*argv)
    with pytest.raises(ValueError, match="component_scale_px"):
        train_reader._config(args)


def test_programmatic_args_without_component_scale_use_zero():
    args = _args()
    del args.component_scale_px
    assert train_reader._config(args)["component_scale_px"] == 0.0


@pytest.mark.parametrize(
    "split,expected",
    [("train", (12.0, 8.0)), ("val_in", 0.0), ("val_ood", 0.0)],
)
def test_iterator_enables_component_scaling_only_for_training(monkeypatch, split, expected):
    captured = {}

    class StubIterator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = ModuleType("sdmd.data_v2")
    module.GlyphBatchIterator = StubIterator
    module.normalise_component_scale = normalise_component_scale
    monkeypatch.setitem(sys.modules, "sdmd.data_v2", module)
    args = _args("--component-scale-px", "12", "8")

    result = train_reader._iterator(args, split, torch.device("cpu"))

    assert isinstance(result, StubIterator)
    assert captured["component_scale_px"] == expected
    assert captured["augment"] is (split == "train")


def test_resume_allows_legacy_missing_scale_only_when_current_scale_is_zero():
    args = _args()
    saved = train_reader._config(args)
    del saved["component_scale_px"]
    train_reader._validate_resume_config(args, saved)

    changed = _args("--component-scale-px", "1")
    with pytest.raises(ValueError, match="component_scale_px"):
        train_reader._validate_resume_config(changed, saved)


def test_resume_rejects_different_saved_component_scale():
    args = _args("--component-scale-px", "1")
    saved = train_reader._config(args)
    saved["component_scale_px"] = 2.0
    with pytest.raises(ValueError, match="component_scale_px"):
        train_reader._validate_resume_config(args, saved)


def test_resume_accepts_scalar_and_equal_pair_as_same_configuration():
    scalar = _args("--component-scale-px", "12")
    equal_pair = _args("--component-scale-px", "12", "12")
    scalar_config = train_reader._config(scalar)
    pair_config = train_reader._config(equal_pair)
    assert scalar_config["component_scale_px"] == pair_config["component_scale_px"] == 12.0
    train_reader._validate_resume_config(scalar, {**pair_config, "component_scale_px": [12, 12]})
    train_reader._validate_resume_config(equal_pair, scalar_config)


def test_resume_rejects_swapped_axis_offsets():
    xy = _args("--component-scale-px", "12", "8")
    yx = _args("--component-scale-px", "8", "12")
    with pytest.raises(ValueError, match="component_scale_px"):
        train_reader._validate_resume_config(xy, train_reader._config(yx))
