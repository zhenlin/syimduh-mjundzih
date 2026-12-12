"""Synchronise the working tree to a Linux GPU host and drive jobs there.

The project is edited on the local machine, while heavy jobs (GPU training,
bulk precomputation) run on a Linux GPU host reached over SSH. This tool
pushes the tracked and untracked (non-ignored) files, runs commands there
through ``uv``, launches long jobs in detached tmux sessions with provenance,
and pulls the results back.

Examples, from the repository root::

    uv run python -m tools.remote --dry-run push
    uv run python -m tools.remote setup
    uv run python -m tools.remote exec -- python -V
    uv run python -m tools.remote run pilot-1 -- python -m tools.some_job --epochs 3
    uv run python -m tools.remote status
    uv run python -m tools.remote logs -f
    uv run python -m tools.remote pull --checkpoints
    uv run python -m tools.remote stop RUN_ID

Global options (``--host``, ``--remote-dir``, ``--dry-run``) go before the
subcommand. Commands after ``--`` are split off before argument parsing, so
their own options are never mistaken for ours.

Configuration. Each setting comes from the first of these sources that sets it:

1. the command-line option (``--host``, ``--remote-dir``);
2. the environment variable (``SDMD_REMOTE_HOST``, ``SDMD_REMOTE_DIR``);
3. the optional file ``.sdmd-remote.toml`` at the repository root;
4. the built-in default. The host has none, so one of the first three must
   set it.

The config file takes two string keys. It is local to this checkout and
should not be committed::

    host = "gpu-box"                 # SSH host or alias from ~/.ssh/config
    remote_dir = "syimduh-mjundzih"  # relative to the remote home directory

The remote directory defaults to ``syimduh-mjundzih``, relative to the remote
home directory. Names may use only letters, digits, ``.``, ``_``, ``-`` and
``/``, because rsync passes that path through the remote shell.

Quoting is built in layers. Each remote snippet is a shell script built from
``shlex.quote``d words. The detached job is a ``bash -lc`` string whose
single argument is itself a quoted script, and that string is quoted again
as the ``tmux new-session`` shell command. Every layer is produced by
``shlex.join`` or ``shlex.quote`` and unit-tested with ``shlex.split``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

HOST_ENV_VAR = "SDMD_REMOTE_HOST"
REMOTE_DIR_ENV_VAR = "SDMD_REMOTE_DIR"
CONFIG_FILE_NAME = ".sdmd-remote.toml"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / CONFIG_FILE_NAME
DEFAULT_REMOTE_DIR = "syimduh-mjundzih"
CONFIG_KEYS = ("host", "remote_dir")

SYNC_DIR = ".sync"
MANIFEST_NAME = "manifest.txt"
RUNS_DIR = "runs"
SESSION_PREFIX = "sdmd-"
CHECKPOINT_PATTERNS = ("*.pt", "*.pth", "*.safetensors")
DEFAULT_LOG_LINES = 50
STATUS_RUN_COUNT = 5
GPU_QUERY = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"
PATH_EXPORT = 'export PATH="$HOME/.local/bin:$PATH"'

_RUN_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,48}")
_RUN_ID_RE = re.compile(r"[0-9]{8}-[0-9]{6}-[A-Za-z0-9._-]{1,48}")


class RemoteError(Exception):
    """A problem to report to the user as a single line."""


@dataclass(frozen=True)
class RemoteConfig:
    """Where the remote box is and whether commands should only be printed."""

    host: str
    remote_dir: str
    dry_run: bool = False


@dataclass(frozen=True)
class SourceState:
    """Git provenance of the working tree at push time."""

    commit: str | None
    branch: str | None
    dirty: bool
    untracked: list[str]
    diff: bytes


# Configuration (pure functions, plus one read of the config file)

_REMOTE_DIR_RE = re.compile(r"/?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/?")
NO_HOST_MESSAGE = (
    f"no remote host configured: pass --host, set {HOST_ENV_VAR}, "
    f'or set "host" in {CONFIG_FILE_NAME} (see docs/development-environment.md)'
)


def _one_line(text: str) -> str:
    """Collapse whitespace so that an error message stays on one line."""
    return " ".join(text.split())


def validate_host(host: str, *, source: str) -> None:
    """Reject a host that ssh would read as an option or that cannot form an rsync target."""
    if host.startswith("-") or any(ch.isspace() for ch in host):
        raise RemoteError(
            f"invalid host {host!r} from {source}: it must not start with '-' or contain spaces"
        )


def validate_remote_dir(remote_dir: str, *, source: str) -> None:
    """Reject remote directory names that the remote shell or rsync could misread."""
    if not _REMOTE_DIR_RE.fullmatch(remote_dir):
        raise RemoteError(
            f"invalid remote directory {remote_dir!r} from {source}: "
            "use only letters, digits, '.', '_', '-' and '/'"
        )


def load_config_file(path: Path) -> dict[str, str]:
    """Return the settings in the config file at ``path``. A missing file means none."""
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RemoteError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise RemoteError(f"{path} is not valid UTF-8") from exc
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RemoteError(f"{path}: invalid TOML: {_one_line(str(exc))}") from exc

    settings: dict[str, str] = {}
    for key, value in data.items():
        if key not in CONFIG_KEYS:
            raise RemoteError(f"{path}: unknown key {key!r} (allowed keys: {', '.join(CONFIG_KEYS)})")
        if not isinstance(value, str):
            raise RemoteError(f"{path}: {key!r} must be a string, not {type(value).__name__}")
        if not value.strip():
            raise RemoteError(f"{path}: {key!r} must not be empty")
        settings[key] = value
    return settings


def _first_set(*candidates: tuple[str | None, str]) -> tuple[str, str] | None:
    """Return ``(value, source)`` for the first candidate with a non-empty value."""
    for value, source in candidates:
        if value:
            return value, source
    return None


def resolve_settings(
    cli_host: str | None,
    cli_remote_dir: str | None,
    env: Mapping[str, str],
    config_path: Path,
) -> tuple[str, str]:
    """Return ``(host, remote_dir)`` from the first source that sets each one.

    Precedence is the command-line option, then the environment variable, then
    the config file, then the built-in default. An empty command-line or
    environment value counts as unset. The host has no default, so if no source
    sets it this raises ``RemoteError``. Every value is validated, whatever its
    source.
    """
    file_settings = load_config_file(config_path)
    file_source = str(config_path)

    host_choice = _first_set(
        (cli_host, "--host"),
        (env.get(HOST_ENV_VAR), f"${HOST_ENV_VAR}"),
        (file_settings.get("host"), file_source),
    )
    if host_choice is None:
        raise RemoteError(NO_HOST_MESSAGE)
    host, host_source = host_choice
    validate_host(host, source=host_source)

    remote_dir, dir_source = _first_set(
        (cli_remote_dir, "--remote-dir"),
        (env.get(REMOTE_DIR_ENV_VAR), f"${REMOTE_DIR_ENV_VAR}"),
        (file_settings.get("remote_dir"), file_source),
    ) or (DEFAULT_REMOTE_DIR, "the built-in default")
    validate_remote_dir(remote_dir, source=dir_source)
    return host, remote_dir


# Validation and naming (pure functions)


def validate_relative_path(path: str) -> None:
    """Reject paths that could escape the remote directory or break line-based lists."""
    if not path:
        raise RemoteError("empty path in file list")
    if "\n" in path or "\r" in path or "\0" in path:
        raise RemoteError(f"path contains a line break or NUL: {path!r}")
    if path.startswith("/"):
        raise RemoteError(f"absolute path not allowed: {path!r}")
    if ".." in path.split("/"):
        raise RemoteError(f"parent-directory component not allowed: {path!r}")


def validate_run_name(name: str) -> None:
    """Check a user-chosen run name: 1 to 48 characters from ``A-Z a-z 0-9 . _ -``."""
    if not _RUN_NAME_RE.fullmatch(name):
        raise RemoteError(
            f"invalid run name {name!r}: use 1 to 48 of A-Z, a-z, 0-9, '.', '_' or '-'"
        )


def validate_run_id(run_id: str) -> None:
    """Check a full run id such as ``20260101-120000-demo``."""
    if not _RUN_ID_RE.fullmatch(run_id):
        raise RemoteError(f"invalid run id {run_id!r}")


def make_run_id(name: str, now: dt.datetime) -> str:
    """Return ``<UTC timestamp>-<name>``, which sorts chronologically by name."""
    return f"{now.astimezone(dt.timezone.utc):%Y%m%d-%H%M%S}-{name}"


def session_name(run_id: str) -> str:
    """Return the tmux session name for a run; tmux forbids dots in names."""
    return SESSION_PREFIX + run_id.replace(".", "_")


def stale_paths(previous: Sequence[str], current: Sequence[str]) -> list[str]:
    """Return paths present in the previous manifest but no longer synced."""
    return sorted(set(previous) - set(current))


def parse_manifest(text: str) -> list[str]:
    """Parse a newline-separated manifest, ignoring blank lines."""
    return [line for line in text.splitlines() if line]


def parse_sdmd_sessions(text: str) -> list[str]:
    """Return the names of tmux sessions that belong to this tool."""
    names = (line.strip() for line in text.splitlines())
    return [name for name in names if name.startswith(SESSION_PREFIX)]


def build_source_metadata(state: SourceState, *, file_count: int, pushed_at: str) -> dict[str, object]:
    """Return the JSON document written to ``.sync/source.json``."""
    return {
        "commit": state.commit,
        "branch": state.branch,
        "dirty": state.dirty,
        "untracked": list(state.untracked),
        "pushed_at": pushed_at,
        "file_count": file_count,
    }


def _is_sync_path(path: str) -> bool:
    return path == SYNC_DIR or path.startswith(SYNC_DIR + "/")


def _count_lines(data: bytes) -> int:
    return len(data.splitlines())


# Shell quoting helpers (pure functions)


def remote_dir_expr(remote_dir: str) -> str:
    """Return a remote shell word for the project directory.

    A relative directory is resolved against ``$HOME`` by the remote shell.
    """
    if not remote_dir.strip():
        raise RemoteError("the remote directory must not be empty")
    if remote_dir.startswith("/"):
        return shlex.quote(remote_dir)
    return '"$HOME"/' + shlex.quote(remote_dir)


def remote_path_expr(remote_dir: str, relative: str) -> str:
    """Return a remote shell word for a path inside the project directory."""
    return f"{remote_dir_expr(remote_dir)}/{shlex.quote(relative)}"


def snippet(body: str, *, remote_dir: str, strict: bool = True, create_dir: bool = False) -> str:
    """Wrap ``body`` in the preamble every remote script needs.

    The preamble puts uv on PATH (non-interactive ssh shells skip ~/.profile)
    and changes into the project directory. ``create_dir`` runs ``mkdir -p``
    first, for the initial push before the directory exists.
    """
    expr = remote_dir_expr(remote_dir)
    lines = [PATH_EXPORT]
    if strict:
        lines.append("set -euo pipefail")
    if create_dir:
        lines.append(f"mkdir -p {expr}")
    lines.append(f"cd {expr} || exit 1")
    if body:
        lines.append(body)
    return "\n".join(lines) + "\n"


def build_run_inner_command(*, remote_dir: str, run_id: str, command: Sequence[str]) -> str:
    """Return the script that ``bash -lc`` runs inside the tmux session.

    The script exports the run directory, changes into the project, runs the
    job through ``tee`` so the log is kept, and records the job's own exit
    status (``PIPESTATUS[0]``, not the status of ``tee``).
    """
    run_dir = remote_path_expr(remote_dir, f"{RUNS_DIR}/{run_id}")
    uv_line = " ".join(shlex.quote(word) for word in ["uv", "run", "--locked", *command])
    return "\n".join(
        [
            f"export SDMD_RUN_DIR={run_dir}",
            PATH_EXPORT,
            f'cd {remote_dir_expr(remote_dir)} || {{ echo 1 > "$SDMD_RUN_DIR"/exit_code; exit 1; }}',
            f'{uv_line} 2>&1 | tee "$SDMD_RUN_DIR"/log.txt',
            'printf "%s\\n" "${PIPESTATUS[0]}" > "$SDMD_RUN_DIR"/exit_code',
        ]
    )


def build_run_body(*, remote_dir: str, run_id: str, command: Sequence[str]) -> str:
    """Return the remote script that creates a run directory and starts it in tmux."""
    run_rel = shlex.quote(f"{RUNS_DIR}/{run_id}")
    command_line = shlex.join(["uv", "run", "--locked", *command])
    inner = build_run_inner_command(remote_dir=remote_dir, run_id=run_id, command=command)
    tmux_command = shlex.join(["bash", "-lc", inner])
    return "\n".join(
        [
            f"mkdir -p {run_rel}",
            f"if [ -f {SYNC_DIR}/source.json ]; then cp {SYNC_DIR}/source.json {run_rel}/; fi",
            f"if [ -f {SYNC_DIR}/source.diff ]; then cp {SYNC_DIR}/source.diff {run_rel}/; fi",
            f"printf '%s\\n' {shlex.quote(command_line)} > {run_rel}/command.txt",
            f"{{ nvidia-smi; }} > {run_rel}/nvidia-smi.txt 2>&1 || true",
            f"tmux new-session -d -s {shlex.quote(session_name(run_id))} {shlex.quote(tmux_command)}",
        ]
    )


def status_body() -> str:
    """Return the remote script behind ``status``. It must not abort on a missing tool."""
    return "\n".join(
        [
            'echo "== tmux sessions =="',
            f"tmux ls -F '#S' 2>/dev/null | grep '^{SESSION_PREFIX}' || echo '  (none)'",
            'echo "== recent runs =="',
            f"if [ -d {RUNS_DIR} ]; then",
            f"  for d in $(ls -1 {RUNS_DIR} | sort | tail -n {STATUS_RUN_COUNT}); do",
            f'    if [ -f {RUNS_DIR}/"$d"/exit_code ]; then state="exit $(cat {RUNS_DIR}/"$d"/exit_code)"; else state=running; fi',
            '    echo "$d  [$state]"',
            f'    tail -n 2 {RUNS_DIR}/"$d"/log.txt 2>/dev/null | sed "s/^/    /" || true',
            "  done",
            "else",
            '  echo "  (no runs yet)"',
            "fi",
            'echo "== gpu =="',
            f'nvidia-smi --query-gpu={GPU_QUERY} --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"',
        ]
    )


# Local process helpers


def run_local(
    argv: Sequence[str],
    *,
    dry_run: bool = False,
    input_data: bytes | None = None,
    capture: bool = False,
    cwd: Path | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``argv`` locally, or only print it when ``dry_run`` is set.

    In dry-run mode nothing runs and the result has empty output, which is how
    remote reads are treated as empty. With ``capture`` the stdout is returned
    as bytes; otherwise output streams to the terminal.
    """
    if dry_run:
        print(shlex.join(argv))
        if input_data is not None:
            print(f"# stdin: {_count_lines(input_data)} lines")
        return subprocess.CompletedProcess(list(argv), 0, b"", b"")
    stdin = subprocess.DEVNULL if capture and input_data is None else None
    completed = subprocess.run(
        list(argv),
        cwd=cwd,
        input=input_data,
        stdin=stdin,
        stdout=subprocess.PIPE if capture else None,
    )
    if check and completed.returncode != 0:
        raise RemoteError(f"{argv[0]} exited with status {completed.returncode}")
    return completed


def ssh_argv(host: str, remote_command: str, *, tty: bool = False) -> list[str]:
    """Return the ssh argv. Non-interactive calls use BatchMode so they never prompt."""
    if tty:
        return ["ssh", "-t", host, remote_command]
    return ["ssh", "-o", "BatchMode=yes", host, remote_command]


def remote_exec(
    cfg: RemoteConfig,
    body: str,
    *,
    strict: bool = True,
    create_dir: bool = False,
    tty: bool = False,
    input_data: bytes | None = None,
    capture: bool = False,
    check: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    """Run a remote script over ssh in the project directory."""
    text = snippet(body, remote_dir=cfg.remote_dir, strict=strict, create_dir=create_dir)
    return run_local(
        ssh_argv(cfg.host, text, tty=tty),
        dry_run=cfg.dry_run,
        input_data=input_data,
        capture=capture,
        check=check,
    )


def find_repo_root() -> Path:
    """Return the Git repository root of the current directory."""
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        raise RemoteError("not inside a Git repository")
    return Path(completed.stdout.decode().strip())


def _git_output(root: Path, *args: str) -> bytes | None:
    """Return the stdout of a git command, or None if it fails."""
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout if completed.returncode == 0 else None


def _git_text(root: Path, *args: str) -> str | None:
    output = _git_output(root, *args)
    return output.decode().strip() if output is not None else None


def _git_paths(root: Path, *args: str) -> list[str]:
    """Return NUL-separated paths from a git command (pass ``-z``)."""
    output = _git_output(root, *args)
    if output is None:
        raise RemoteError(f"git {' '.join(args)} failed")
    return [path for path in output.decode().split("\0") if path]


# Push


def list_sync_files(repo_root: Path) -> list[str]:
    """Return the sorted files to synchronise.

    Tracked and untracked files that Git does not ignore are included. Files
    under ``.sync/`` are excluded, and so are tracked files deleted from disk.
    Symbolic links are skipped, since only regular files are transferred.
    """
    candidates = _git_paths(repo_root, "ls-files", "-z", "-c", "-o", "--exclude-standard")
    kept: set[str] = set()
    for rel in candidates:
        if _is_sync_path(rel):
            continue
        full = repo_root / rel
        if full.is_symlink() or not full.is_file():
            continue
        kept.add(rel)
    return sorted(kept)


def read_source_state(root: Path) -> SourceState:
    """Collect commit, branch, dirty state, untracked files and the diff against HEAD."""
    commit = _git_text(root, "rev-parse", "HEAD")
    branch = _git_text(root, "rev-parse", "--abbrev-ref", "HEAD") or _git_text(
        root, "symbolic-ref", "--short", "-q", "HEAD"
    )
    status = _git_output(root, "status", "--porcelain", "--untracked-files=no") or b""
    untracked = [
        path
        for path in _git_paths(root, "ls-files", "-z", "-o", "--exclude-standard")
        if not _is_sync_path(path)
    ]
    diff = (_git_output(root, "diff", "HEAD", "--binary") or b"") if commit else b""
    return SourceState(
        commit=commit,
        branch=branch,
        dirty=bool(status.strip()),
        untracked=untracked,
        diff=diff,
    )


def write_remote_file(cfg: RemoteConfig, name: str, data: bytes) -> None:
    """Write ``.sync/<name>`` on the remote from ``data`` sent over stdin."""
    body = f"mkdir -p {SYNC_DIR}\ncat > {SYNC_DIR}/{shlex.quote(name)}"
    remote_exec(cfg, body, input_data=data, check=True)


def push(cfg: RemoteConfig, root: Path, *, now: dt.datetime | None = None) -> None:
    """Synchronise the working tree to the remote and record provenance."""
    now = now or dt.datetime.now(dt.timezone.utc)
    files = list_sync_files(root)
    for path in files:
        validate_relative_path(path)
    state = read_source_state(root)

    remote_exec(cfg, "", create_dir=True, check=True)
    previous_text = remote_exec(
        cfg,
        f"cat {SYNC_DIR}/{MANIFEST_NAME} 2>/dev/null || true",
        strict=False,
        capture=True,
    ).stdout.decode()
    stale = stale_paths(parse_manifest(previous_text), files)
    for path in stale:
        validate_relative_path(path)

    file_list = "".join(f"{path}\n" for path in files)
    with tempfile.TemporaryDirectory(prefix="sdmd-push-") as tmp:
        list_file = Path(tmp) / "files.txt"
        list_file.write_text(file_list, encoding="utf-8")
        run_local(
            [
                "rsync",
                "-a",
                f"--files-from={list_file}",
                "-e",
                "ssh",
                "./",
                f"{cfg.host}:{cfg.remote_dir}/",
            ],
            dry_run=cfg.dry_run,
            cwd=root,
            check=True,
        )

    if stale:
        remote_exec(
            cfg,
            "xargs -r -d '\\n' rm -f --",
            input_data="".join(f"{path}\n" for path in stale).encode(),
            check=True,
        )

    metadata = build_source_metadata(
        state,
        file_count=len(files),
        pushed_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    write_remote_file(cfg, MANIFEST_NAME, file_list.encode())
    write_remote_file(cfg, "source.json", (json.dumps(metadata, indent=2) + "\n").encode())
    write_remote_file(cfg, "source.diff", state.diff)

    short = state.commit[:7] if state.commit else "none"
    dirty = "yes" if state.dirty else "no"
    print(
        f"push: {len(files)} files synced, {len(stale)} removed, "
        f"commit {short}, dirty {dirty}"
    )


# Remote queries


def running_sessions(cfg: RemoteConfig) -> list[str]:
    """Return running ``sdmd-`` tmux sessions. No tmux server means none."""
    text = remote_exec(
        cfg,
        "tmux ls -F '#S' 2>/dev/null || true",
        strict=False,
        capture=True,
    ).stdout.decode(errors="replace")
    return parse_sdmd_sessions(text)


def resolve_run(cfg: RemoteConfig, run_id: str | None) -> str:
    """Return ``run_id`` if given, else the most recent run on the remote."""
    if run_id is not None:
        validate_run_id(run_id)
        return run_id
    latest = remote_exec(
        cfg,
        f"ls -1 {RUNS_DIR} 2>/dev/null | sort | tail -n 1",
        strict=False,
        capture=True,
    ).stdout.decode().strip()
    if latest:
        validate_run_id(latest)
        return latest
    if cfg.dry_run:
        return "<latest>"
    raise RemoteError("no runs found on the remote")


# Subcommands


def cmd_setup(cfg: RemoteConfig, root: Path, *, no_push: bool) -> int:
    if not no_push:
        push(cfg, root)
    return remote_exec(cfg, "uv sync --locked", check=False).returncode


def cmd_exec(cfg: RemoteConfig, root: Path, *, command: Sequence[str], no_push: bool) -> int:
    if not command:
        raise RemoteError("exec needs a command after --")
    if not no_push:
        push(cfg, root)
    return remote_exec(cfg, shlex.join(["uv", "run", "--locked", *command]), check=False).returncode


def cmd_run(
    cfg: RemoteConfig,
    root: Path,
    *,
    name: str,
    command: Sequence[str],
    no_push: bool,
    force: bool,
    now: dt.datetime,
) -> int:
    validate_run_name(name)
    if not command:
        raise RemoteError("run needs a command after --")
    if not force:
        running = running_sessions(cfg)
        if running:
            raise RemoteError(
                "sdmd jobs are already running ("
                + ", ".join(running)
                + "); wait for them, stop them, or pass --force"
            )
    if not no_push:
        push(cfg, root, now=now)
    run_id = make_run_id(name, now)
    remote_exec(
        cfg,
        build_run_body(remote_dir=cfg.remote_dir, run_id=run_id, command=command),
        check=True,
    )
    tool = "uv run python -m tools.remote"
    print(f"started run {run_id} in tmux session {session_name(run_id)}")
    print(f"  logs:   {tool} logs -f {run_id}")
    print(f"  status: {tool} status")
    print(f"  pull:   {tool} pull {run_id}")
    print(f"  stop:   {tool} stop {run_id}")
    return 0


def cmd_status(cfg: RemoteConfig) -> int:
    return remote_exec(cfg, status_body(), strict=False).returncode


def cmd_logs(cfg: RemoteConfig, *, run_id: str | None, follow: bool, lines: int) -> int:
    if lines < 0:
        raise RemoteError("-n must be zero or positive")
    rid = resolve_run(cfg, run_id)
    flags = f"-n {lines}" + (" -f" if follow else "")
    body = f"tail {flags} {shlex.quote(f'{RUNS_DIR}/{rid}/log.txt')}"
    return remote_exec(cfg, body, strict=False, tty=follow).returncode


def cmd_stop(cfg: RemoteConfig, *, run_id: str, kill: bool) -> int:
    validate_run_id(run_id)
    session = shlex.quote(session_name(run_id))
    if kill:
        body = f"tmux kill-session -t {session}"
    else:
        body = f"tmux send-keys -t {session} C-c"
    return remote_exec(cfg, body).returncode


def cmd_pull(
    cfg: RemoteConfig,
    root: Path,
    *,
    run_id: str | None,
    all_runs: bool,
    checkpoints: bool,
) -> int:
    excludes = [] if checkpoints else [f"--exclude={pattern}" for pattern in CHECKPOINT_PATTERNS]
    label = RUNS_DIR if all_runs else f"{RUNS_DIR}/{resolve_run(cfg, run_id)}"
    if not cfg.dry_run:
        (root / label).mkdir(parents=True, exist_ok=True)
    argv = [
        "rsync",
        "-a",
        *excludes,
        "-e",
        "ssh",
        f"{cfg.host}:{cfg.remote_dir}/{label}/",
        f"{label}/",
    ]
    return run_local(argv, dry_run=cfg.dry_run, cwd=root).returncode


def cmd_shell(cfg: RemoteConfig) -> int:
    body = 'exec "${SHELL:-/bin/bash}" -l'
    return remote_exec(cfg, body, strict=False, tty=True).returncode


# Command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.remote",
        description="Synchronise the working tree to a Linux GPU host and run jobs there.",
    )
    parser.add_argument(
        "--host",
        help=f"SSH host or alias (default: ${HOST_ENV_VAR}, then host in {CONFIG_FILE_NAME}; "
        "there is no built-in default)",
    )
    parser.add_argument(
        "--remote-dir",
        help=f"project directory on the remote, relative to its home (default: ${REMOTE_DIR_ENV_VAR}, "
        f"then remote_dir in {CONFIG_FILE_NAME}, else {DEFAULT_REMOTE_DIR})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands that would run without executing them",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True, metavar="COMMAND")

    subparsers.add_parser("push", help="synchronise the working tree to the remote")

    setup = subparsers.add_parser("setup", help="push, then run uv sync --locked on the remote")
    setup.add_argument("--no-push", action="store_true", help="skip the push")

    exec_parser = subparsers.add_parser(
        "exec", help="push, then run a command under uv in the foreground (CMD after --)"
    )
    exec_parser.add_argument("--no-push", action="store_true", help="skip the push")

    run = subparsers.add_parser(
        "run", help="push, then start a detached tmux job with provenance (CMD after --)"
    )
    run.add_argument("name", help="short run name: 1 to 48 of A-Z, a-z, 0-9, '.', '_' or '-'")
    run.add_argument("--no-push", action="store_true", help="skip the push")
    run.add_argument(
        "--force",
        action="store_true",
        help="start even if another sdmd- job is running",
    )

    subparsers.add_parser("status", help="show tmux sessions, recent runs and GPU state")

    logs = subparsers.add_parser("logs", help="show a run's log")
    logs.add_argument("run_id", nargs="?", help="run id (default: the latest run)")
    logs.add_argument("-f", "--follow", action="store_true", help="follow the log (Ctrl-C to stop)")
    logs.add_argument(
        "-n", "--lines", type=int, default=DEFAULT_LOG_LINES, help="lines to show (default: %(default)s)"
    )

    stop = subparsers.add_parser("stop", help="interrupt a run (Ctrl-C) or kill its session")
    stop.add_argument("run_id", help="run id")
    stop.add_argument("--kill", action="store_true", help="kill the tmux session instead of sending Ctrl-C")

    pull = subparsers.add_parser("pull", help="copy run outputs back into runs/")
    pull.add_argument("run_id", nargs="?", help="run id (default: the latest run)")
    pull.add_argument("--all", action="store_true", help="pull every run instead of one")
    pull.add_argument(
        "--checkpoints",
        action="store_true",
        help="include checkpoint files (*.pt, *.pth, *.safetensors), which are skipped by default",
    )

    subparsers.add_parser("shell", help="open an interactive login shell in the remote directory")
    return parser


def _dispatch(
    args: argparse.Namespace,
    command_tail: list[str] | None,
    *,
    host: str,
    remote_dir: str,
) -> int:
    cfg = RemoteConfig(host=host, remote_dir=remote_dir, dry_run=args.dry_run)
    sub = args.subcommand
    now = dt.datetime.now(dt.timezone.utc)

    if sub == "status":
        return cmd_status(cfg)
    if sub == "logs":
        return cmd_logs(cfg, run_id=args.run_id, follow=args.follow, lines=args.lines)
    if sub == "stop":
        return cmd_stop(cfg, run_id=args.run_id, kill=args.kill)
    if sub == "shell":
        return cmd_shell(cfg)
    if sub == "pull" and args.all and args.run_id is not None:
        raise RemoteError("pull takes either a run id or --all, not both")

    root = find_repo_root()
    if sub == "push":
        push(cfg, root, now=now)
        return 0
    if sub == "setup":
        return cmd_setup(cfg, root, no_push=args.no_push)
    if sub == "exec":
        return cmd_exec(cfg, root, command=command_tail or [], no_push=args.no_push)
    if sub == "run":
        return cmd_run(
            cfg,
            root,
            name=args.name,
            command=command_tail or [],
            no_push=args.no_push,
            force=args.force,
            now=now,
        )
    if sub == "pull":
        return cmd_pull(
            cfg,
            root,
            run_id=args.run_id,
            all_runs=args.all,
            checkpoints=args.checkpoints,
        )
    raise RemoteError(f"unknown subcommand {sub!r}")


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> int:
    """Entry point. Returns the process exit status.

    ``env`` defaults to ``os.environ`` and ``config_path`` to the repository's
    ``.sdmd-remote.toml``. Tests pass their own, so they never read the real ones.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    tail: list[str] | None = None
    if "--" in raw:
        split = raw.index("--")
        raw, tail = raw[:split], raw[split + 1 :]

    parser = build_parser()
    args = parser.parse_args(raw)
    if tail is not None and args.subcommand not in ("exec", "run"):
        parser.error("only exec and run accept a command after --")
    try:
        host, remote_dir = resolve_settings(
            args.host,
            args.remote_dir,
            os.environ if env is None else env,
            DEFAULT_CONFIG_PATH if config_path is None else config_path,
        )
        return _dispatch(args, tail, host=host, remote_dir=remote_dir)
    except RemoteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
