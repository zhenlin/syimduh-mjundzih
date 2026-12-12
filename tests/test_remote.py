"""Unit tests for tools/remote.py. No network, no real ssh or rsync, no real config file."""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_PATH = REPO_ROOT / "tools" / "remote.py"
EXAMPLE_DIR = "work/example-project"


def _load_remote():
    spec = importlib.util.spec_from_file_location("sdmd_tools_remote", REMOTE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: dataclasses look the module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


remote = _load_remote()
RemoteError = remote.RemoteError


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """A temporary repository with a commit, an ignored file and an untracked file."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test Author")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")

    (repo / "tools").mkdir()
    (repo / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (repo / "README.md").write_text("readme\n", encoding="utf-8")
    (repo / "tools" / "a.py").write_text("print('a')\n", encoding="utf-8")
    (repo / "gone.txt").write_text("soon deleted\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")

    (repo / "gone.txt").unlink()  # Tracked, but removed from disk.
    (repo / "notes.txt").write_text("untracked but not ignored\n", encoding="utf-8")
    (repo / "debug.log").write_text("ignored\n", encoding="utf-8")
    (repo / ".sync").mkdir()
    (repo / ".sync" / "manifest.txt").write_text("stale metadata\n", encoding="utf-8")
    return repo


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """Path of a config file in a temporary directory. The file is not created."""
    return tmp_path / ".sdmd-remote.toml"


# list_sync_files


def test_list_sync_files_keeps_tracked_and_untracked_only(git_repo: Path) -> None:
    files = remote.list_sync_files(git_repo)
    assert files == [".gitignore", "README.md", "notes.txt", "tools/a.py"]


def test_list_sync_files_excludes_ignored_sync_and_deleted(git_repo: Path) -> None:
    files = remote.list_sync_files(git_repo)
    assert "debug.log" not in files
    assert "gone.txt" not in files
    assert not any(path.startswith(".sync/") for path in files)


# Pure helpers


def test_stale_paths_is_previous_minus_current_sorted() -> None:
    assert remote.stale_paths(["c.py", "a.py", "b.py"], ["b.py", "d.py"]) == ["a.py", "c.py"]
    assert remote.stale_paths([], ["x.py"]) == []


def test_parse_manifest_ignores_blank_lines() -> None:
    assert remote.parse_manifest("a.py\n\nb/c.py\n") == ["a.py", "b/c.py"]


@pytest.mark.parametrize("good", ["tools/remote.py", "a", "a.b/c-d_e"])
def test_validate_relative_path_accepts_plain_paths(good: str) -> None:
    remote.validate_relative_path(good)


@pytest.mark.parametrize(
    "bad",
    ["/abs/path", "a/../b", "..", "../escape", "", "bad\nname", "bad\rname", "x\0y"],
)
def test_validate_relative_path_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(RemoteError):
        remote.validate_relative_path(bad)


def test_validate_run_name_accepts_and_rejects() -> None:
    remote.validate_run_name("pilot-1.a")
    remote.validate_run_name("x" * 48)
    for bad in ["bad name", "a/b", "x" * 49, "", "naïve"]:
        with pytest.raises(RemoteError):
            remote.validate_run_name(bad)


def test_validate_run_id_requires_timestamp_prefix() -> None:
    remote.validate_run_id("20260101-120000-pilot-1.a")
    for bad in ["pilot-1", "20260101-120000-", "20260101-120000-a/b", "../20260101-120000-x"]:
        with pytest.raises(RemoteError):
            remote.validate_run_id(bad)


def test_session_name_replaces_dots() -> None:
    assert remote.session_name("20260101-120000-pilot-1.a") == "sdmd-20260101-120000-pilot-1_a"


def test_make_run_id_uses_utc_timestamp() -> None:
    now = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc)
    assert remote.make_run_id("demo", now) == "20260102-030405-demo"


def test_parse_sdmd_sessions_filters_prefix() -> None:
    text = "other\nsdmd-20260101-000000-a\n  sdmd-20260101-000001-b  \n"
    assert remote.parse_sdmd_sessions(text) == [
        "sdmd-20260101-000000-a",
        "sdmd-20260101-000001-b",
    ]
    assert remote.parse_sdmd_sessions("") == []


def test_remote_dir_expr_relative_and_absolute() -> None:
    assert remote.remote_dir_expr(EXAMPLE_DIR) == '"$HOME"/work/example-project'
    assert remote.remote_dir_expr("/srv/work") == "/srv/work"
    assert remote.remote_dir_expr("a b") == '"$HOME"/\'a b\''
    with pytest.raises(RemoteError):
        remote.remote_dir_expr("  ")


def test_snippet_has_path_export_and_cd() -> None:
    text = remote.snippet("echo hi", remote_dir=EXAMPLE_DIR, create_dir=True)
    lines = text.splitlines()
    assert lines[0] == remote.PATH_EXPORT
    assert lines[1] == "set -euo pipefail"
    assert lines[2] == f'mkdir -p "$HOME"/{EXAMPLE_DIR}'
    assert lines[3] == f'cd "$HOME"/{EXAMPLE_DIR} || exit 1'
    assert lines[4] == "echo hi"


# Settings resolution (pure, no real environment or config file)


def test_resolve_settings_precedence(config_file: Path) -> None:
    config_file.write_text('host = "file-host"\nremote_dir = "file/dir"\n', encoding="utf-8")
    env = {"SDMD_REMOTE_HOST": "env-host", "SDMD_REMOTE_DIR": "env/dir"}
    resolve = remote.resolve_settings

    # The command line beats everything else.
    assert resolve("cli-host", "cli/dir", env, config_file) == ("cli-host", "cli/dir")
    # The environment beats the config file.
    assert resolve(None, None, env, config_file) == ("env-host", "env/dir")
    # The config file beats the built-in default.
    assert resolve(None, None, {}, config_file) == ("file-host", "file/dir")
    # Each setting is resolved on its own.
    assert resolve("cli-host", None, env, config_file) == ("cli-host", "env/dir")
    assert resolve("cli-host", None, {}, config_file) == ("cli-host", "file/dir")
    assert resolve(None, "cli/dir", {"SDMD_REMOTE_HOST": "env-host"}, config_file) == (
        "env-host",
        "cli/dir",
    )


def test_empty_environment_values_count_as_unset(config_file: Path) -> None:
    config_file.write_text('host = "file-host"\n', encoding="utf-8")
    env = {"SDMD_REMOTE_HOST": "", "SDMD_REMOTE_DIR": ""}
    assert remote.resolve_settings(None, None, env, config_file) == (
        "file-host",
        "syimduh-mjundzih",
    )


def test_remote_dir_defaults_to_project_name(config_file: Path) -> None:
    assert remote.DEFAULT_REMOTE_DIR == "syimduh-mjundzih"
    assert remote.resolve_settings("gpu-test", None, {}, config_file) == (
        "gpu-test",
        "syimduh-mjundzih",
    )


def test_missing_config_file_gives_defaults(tmp_path: Path) -> None:
    absent = tmp_path / "absent" / ".sdmd-remote.toml"
    assert remote.load_config_file(absent) == {}
    assert remote.resolve_settings("gpu-test", None, {}, absent) == (
        "gpu-test",
        "syimduh-mjundzih",
    )


def test_default_config_path_is_at_repository_root() -> None:
    assert remote.DEFAULT_CONFIG_PATH == REPO_ROOT / ".sdmd-remote.toml"


def test_missing_host_names_every_source(config_file: Path) -> None:
    with pytest.raises(RemoteError) as info:
        remote.resolve_settings(None, None, {}, config_file)
    message = str(info.value)
    assert message.startswith("no remote host configured:")
    assert "--host" in message
    assert "SDMD_REMOTE_HOST" in message
    assert ".sdmd-remote.toml" in message
    assert "\n" not in message


def test_config_file_with_only_remote_dir(config_file: Path) -> None:
    config_file.write_text(f'remote_dir = "{EXAMPLE_DIR}"\n', encoding="utf-8")
    assert remote.resolve_settings("gpu-test", None, {}, config_file) == ("gpu-test", EXAMPLE_DIR)
    # A remote directory alone does not supply a host.
    with pytest.raises(RemoteError, match="no remote host configured"):
        remote.resolve_settings(None, None, {}, config_file)


def test_config_file_with_only_host(config_file: Path) -> None:
    config_file.write_text('host = "gpu-test"\n', encoding="utf-8")
    assert remote.resolve_settings(None, None, {}, config_file) == (
        "gpu-test",
        "syimduh-mjundzih",
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('port = 22\nhost = "gpu-test"\n', "unknown key 'port'"),
        ('[gpu]\nhost = "gpu-test"\n', "unknown key 'gpu'"),
        ('host = 5\n', "'host' must be a string"),
        ('host = "gpu-test"\nremote_dir = ["a"]\n', "'remote_dir' must be a string"),
        ('host = ""\n', "'host' must not be empty"),
        ('host = "gpu-test"\nremote_dir = "   "\n', "'remote_dir' must not be empty"),
        ('host = "gpu-test\n', "invalid TOML"),
    ],
)
def test_bad_config_file_is_a_one_line_error_naming_the_file(
    config_file: Path, text: str, problem: str
) -> None:
    config_file.write_text(text, encoding="utf-8")
    with pytest.raises(RemoteError) as info:
        remote.resolve_settings(None, None, {}, config_file)
    message = str(info.value)
    assert problem in message
    assert str(config_file) in message
    assert "\n" not in message


@pytest.mark.parametrize("bad", ["bad dir", "work;rm -rf x", "~/work", "$HOME/x", "work//x"])
def test_invalid_remote_dir_in_config_file_is_rejected(config_file: Path, bad: str) -> None:
    config_file.write_text(f'host = "gpu-test"\nremote_dir = "{bad}"\n', encoding="utf-8")
    with pytest.raises(RemoteError) as info:
        remote.resolve_settings(None, None, {}, config_file)
    assert "invalid remote directory" in str(info.value)
    assert str(config_file) in str(info.value)


def test_remote_dir_is_validated_for_command_line_and_environment(config_file: Path) -> None:
    with pytest.raises(RemoteError, match="invalid remote directory 'a b' from --remote-dir"):
        remote.resolve_settings("gpu-test", "a b", {}, config_file)
    with pytest.raises(RemoteError, match=r"from \$SDMD_REMOTE_DIR"):
        remote.resolve_settings("gpu-test", None, {"SDMD_REMOTE_DIR": "a;b"}, config_file)


@pytest.mark.parametrize("bad", ["-oProxyCommand=evil", "gpu box"])
def test_invalid_host_is_rejected(config_file: Path, bad: str) -> None:
    with pytest.raises(RemoteError, match="invalid host"):
        remote.resolve_settings(bad, None, {}, config_file)


# Run construction and quoting


def test_inner_command_contains_required_pieces() -> None:
    inner = remote.build_run_inner_command(
        remote_dir=EXAMPLE_DIR,
        run_id="20260101-000000-demo",
        command=["python", "-c", "print('a b')"],
    )
    assert "SDMD_RUN_DIR" in inner
    assert "tee" in inner
    assert "PIPESTATUS" in inner


def test_inner_command_round_trips_through_shlex() -> None:
    command = ["python", "-c", "print('a b')"]
    inner = remote.build_run_inner_command(
        remote_dir=EXAMPLE_DIR,
        run_id="20260101-000000-demo",
        command=command,
    )
    outer = shlex.join(["bash", "-lc", inner])
    assert shlex.split(outer) == ["bash", "-lc", inner]

    uv_line = next(line for line in inner.splitlines() if line.startswith("uv "))
    words = shlex.split(uv_line)
    assert words[:6] == ["uv", "run", "--locked", "python", "-c", "print('a b')"]


def test_run_body_tmux_argument_round_trips() -> None:
    command = ["python", "-c", 'print("it\'s a test")']
    run_id = "20260101-000000-pilot-1.a"
    body = remote.build_run_body(remote_dir=EXAMPLE_DIR, run_id=run_id, command=command)
    inner = remote.build_run_inner_command(remote_dir=EXAMPLE_DIR, run_id=run_id, command=command)

    # The quoted script spans several lines, so take the tmux command from the body
    # as a whole string rather than line by line.
    assert body.count("tmux new-session") == 1
    words = shlex.split(body[body.index("tmux new-session") :])
    assert words[:5] == ["tmux", "new-session", "-d", "-s", "sdmd-20260101-000000-pilot-1_a"]
    assert len(words) == 6
    assert words[-1] == shlex.join(["bash", "-lc", inner])


def test_run_body_writes_provenance_and_tolerates_missing_nvidia_smi() -> None:
    body = remote.build_run_body(
        remote_dir=EXAMPLE_DIR,
        run_id="20260101-000000-demo",
        command=["python", "-V"],
    )
    assert "source.json" in body
    assert "source.diff" in body
    assert "command.txt" in body
    assert "nvidia-smi.txt" in body
    assert "|| true" in body


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_inner_command_runs_under_bash_with_fake_uv(tmp_path: Path) -> None:
    home = tmp_path / "home"
    run_id = "20260101-000000-demo"
    project = home / EXAMPLE_DIR
    run_dir = project / "runs" / run_id
    run_dir.mkdir(parents=True)
    fake_bin = home / ".local" / "bin"
    fake_bin.mkdir(parents=True)
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$HOME/argv.txt"\necho "hello from fake uv"\nexit 3\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    inner = remote.build_run_inner_command(
        remote_dir=EXAMPLE_DIR,
        run_id=run_id,
        command=["python", "-c", "print('a b')"],
    )
    completed = subprocess.run(
        ["bash", "-c", inner],
        env={"HOME": str(home), "PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert (run_dir / "exit_code").read_text().strip() == "3"
    assert "hello from fake uv" in (run_dir / "log.txt").read_text()
    argv = (home / "argv.txt").read_text().splitlines()
    assert argv == ["run", "--locked", "python", "-c", "print('a b')"]


# main() in dry-run mode


@pytest.fixture
def no_network_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow git subprocesses only. Anything else (ssh, rsync, tmux) fails the test."""
    real_run = subprocess.run

    def guarded_run(argv, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not argv or argv[0] != "git":
            raise AssertionError(f"dry-run must not execute {argv!r}")
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded_run)


def test_dry_run_push_prints_rsync_without_network(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    monkeypatch.chdir(git_repo)
    argv = ["--host", "gpu-test", "--dry-run", "push"]
    assert remote.main(argv, env={}, config_path=config_file) == 0
    out = capsys.readouterr().out
    assert "rsync" in out
    assert "--files-from=" in out
    assert "ssh -o BatchMode=yes" in out
    assert "4 files synced" in out


def test_dry_run_push_uses_remote_dir_from_config_file(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    config_file.write_text(f'host = "gpu-test"\nremote_dir = "{EXAMPLE_DIR}"\n', encoding="utf-8")
    monkeypatch.chdir(git_repo)
    assert remote.main(["--dry-run", "push"], env={}, config_path=config_file) == 0
    assert f"gpu-test:{EXAMPLE_DIR}/" in capsys.readouterr().out


def test_dry_run_push_uses_environment_when_no_option_given(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    env = {"SDMD_REMOTE_HOST": "env-host", "SDMD_REMOTE_DIR": "env/dir"}
    monkeypatch.chdir(git_repo)
    assert remote.main(["--dry-run", "push"], env=env, config_path=config_file) == 0
    assert "env-host:env/dir/" in capsys.readouterr().out


def test_dry_run_run_prints_tmux_without_network(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    monkeypatch.chdir(git_repo)
    argv = ["--host", "gpu-test", "--dry-run", "run", "demo", "--", "python", "-V"]
    assert remote.main(argv, env={}, config_path=config_file) == 0
    out = capsys.readouterr().out
    assert "--files-from=" in out
    assert "tmux new-session" in out
    assert "started run" in out


def test_dry_run_run_rejects_bad_name_before_anything(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    monkeypatch.chdir(git_repo)
    argv = ["--host", "gpu-test", "--dry-run", "run", "bad name", "--", "python", "-V"]
    assert remote.main(argv, env={}, config_path=config_file) == 1
    assert "invalid run name" in capsys.readouterr().err


def test_exec_without_command_is_an_error(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
) -> None:
    monkeypatch.chdir(git_repo)
    argv = ["--host", "gpu-test", "--dry-run", "exec", "--"]
    assert remote.main(argv, env={}, config_path=config_file) == 1
    assert "needs a command" in capsys.readouterr().err


@pytest.mark.parametrize(
    "subcommand",
    [
        ["push"],
        ["setup"],
        ["exec", "--", "python", "-V"],
        ["run", "demo", "--", "python", "-V"],
        ["status"],
        ["logs"],
        ["stop", "20260101-000000-demo"],
        ["pull"],
        ["shell"],
    ],
)
def test_every_subcommand_fails_without_a_host(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_network_subprocess: None,
    config_file: Path,
    subcommand: list[str],
) -> None:
    monkeypatch.chdir(git_repo)
    assert remote.main(["--dry-run", *subcommand], env={}, config_path=config_file) == 1
    assert "no remote host configured" in capsys.readouterr().err


def test_help_lists_subcommands() -> None:
    completed = subprocess.run(
        [sys.executable, str(REMOTE_PATH), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0
    for word in ("push", "setup", "exec", "run", "status", "logs", "stop", "pull", "shell"):
        assert word in completed.stdout
