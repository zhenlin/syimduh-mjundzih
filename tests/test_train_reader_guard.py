"""Opt-in guard for the disabled structured reader in the training CLI."""

from __future__ import annotations

import pytest

from tools import train_reader


class _Sentinel(Exception):
    pass


def _structured_argv(tmp_path, model: str, *extra: str) -> list[str]:
    return [
        "--device", "cpu", "--model", model, "--supervision", "structured",
        "--data-dir", str(tmp_path / "absent-data"),
        "--sdf-cache", str(tmp_path / "absent-cache"),
        "--out-dir", str(tmp_path / "run"),
        *extra,
    ]


@pytest.mark.parametrize("model", ["slot", "pooled"])
@pytest.mark.parametrize("extra", [(), ("--no-localisation",)])
def test_structured_supervision_is_refused_before_touching_data(tmp_path, model, extra):
    args = train_reader._parser().parse_args(_structured_argv(tmp_path, model, *extra))
    with pytest.raises(ValueError, match="--experimental-structured"):
        train_reader.run(args)
    assert not (tmp_path / "run").exists()


def test_guard_refuses_resumed_structured_runs_before_loading_checkpoint(tmp_path):
    args = train_reader._parser().parse_args(
        _structured_argv(tmp_path, "slot", "--resume", str(tmp_path / "absent.pt"))
    )
    with pytest.raises(ValueError, match="--experimental-structured"):
        train_reader.run(args)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("model", ["slot", "pooled"])
@pytest.mark.parametrize("extra", [(), ("--no-localisation",)])
def test_experimental_flag_lets_structured_supervision_proceed(monkeypatch, tmp_path, model, extra):
    def stop_after_guard(seed):
        raise _Sentinel

    monkeypatch.setattr(train_reader, "seed_everything", stop_after_guard)
    args = train_reader._parser().parse_args(
        _structured_argv(tmp_path, model, "--experimental-structured", *extra)
    )
    with pytest.raises(_Sentinel):
        train_reader.run(args)


def test_missing_flag_attribute_is_treated_as_disabled(tmp_path):
    args = train_reader._parser().parse_args(_structured_argv(tmp_path, "slot"))
    del args.experimental_structured
    with pytest.raises(ValueError, match="--experimental-structured"):
        train_reader.run(args)


def test_experimental_flag_is_not_part_of_the_resume_config():
    args = train_reader._parser().parse_args(
        ["--supervision", "structured", "--experimental-structured"]
    )
    assert args.experimental_structured is True
    assert "experimental_structured" not in train_reader._config(args)
