# Development environment and remote execution

## 1. Machines and roles

| Machine | Role | Requirements |
| :--- | :--- | :--- |
| Local machine (macOS on Apple silicon, or any platform uv supports) | Editing, unit tests, light inspection and plotting (`mps` or `cpu`) | uv, Git, rsync, an SSH client |
| GPU host (Linux, reached over SSH) | SDF cache builds, training, large evaluations (`cuda`) | NVIDIA GPU with at least 12 GB (the budgets in the technical specification §1.3 assume an RTX 3060, `sm_86`, 12 GB), NVIDIA driver 580 or later, uv, tmux, rsync; ideally headless |

Measured on the reference RTX 3060 with `torch 2.15.0+cu132` (12 December 2026): 11.65 GiB visible to PyTorch with ~11.1 GiB free at idle on a headless host; 8192³ matmul at 27.4 TFLOPS in `bfloat16` and 14.0 TFLOPS in TF32; a generator-like `3×3` convolution (64 channels, `64×64`, batch 64, forward and backward, `bfloat16`, `channels_last`) at 12.1 TFLOPS. Flash SDPA, fused AdamW and `torch.compile` work.

Code flows one way: it is edited on the local machine and pushed to the GPU host with `tools/remote.py`. The checkout on the GPU host is a mirror. Do not edit files there, because the next push overwrites them. Results come back with `tools/remote.py pull`.

## 2. Python environment (uv)

- `pyproject.toml` is the single source of dependencies. `uv.lock` is a cross-platform lock file and is committed. `.python-version` pins Python 3.14, which uv uses on both machines.
- PyTorch comes from PyPI on both machines. The macOS `arm64` wheel provides `mps`. The Linux `x86_64` wheel bundles CUDA 13 user-space libraries, so no separate CUDA toolkit or PyTorch index is needed, but it requires an NVIDIA kernel driver of version 580 or later.
- Installing uv: `brew install uv` on macOS; on Linux, the checksum-verified release binary from `github.com/astral-sh/uv/releases` in `~/.local/bin`. Keep both at the same minor version (`[tool.uv] required-version` in `pyproject.toml`).

Common commands, run from the repository root:

| Task | Command |
| :--- | :--- |
| Create or update `.venv` from the lock file | `uv sync` |
| Run the tests | `uv run pytest` |
| Run a tool | `uv run python -m tools.<name> …` |
| Add or remove a dependency | `uv add <package>` / `uv remove <package>` (updates `pyproject.toml` and `uv.lock`) |
| Upgrade one package | `uv lock --upgrade-package <package>` |
| Jupyter (optional group) | `uv sync --group notebook`, then `uv run jupyter lab` |
| Export a requirements file for a tool that needs one | `uv export --format requirements-txt --no-hashes` (not committed) |

Commit `pyproject.toml` and `uv.lock` together. The remote side runs `uv sync --locked` and `uv run --locked`, which fail rather than silently re-resolving when the two disagree.

## 3. Data

- Raw third-party data (`data/SourceHanSans/`, `data/Unihan/`, their zip files, and the pickles `data/*.p`) is placed on both machines by hand, is git-ignored and is not synchronised. `data/setup.sh` downloads the Source Han Sans release.
- The only checked-in data are small Unihan-derived files described in `data/README.md`, which also gives the commands that regenerate the larger Unihan extracts (`data/mandarin*.csv`, `data/rs-unicode*.csv`); those extracts are git-ignored.
- Generated data (`data/cache/`, `data/processed/`, `data/external/`), model weights (`checkpoints/`), run directories (`runs/`) and `outputs/` are git-ignored. They are produced on the GPU host; only what is pulled explicitly comes back to the local machine.

## 4. Remote workflow (`tools/remote.py`)

All commands run on the local machine as `uv run python -m tools.remote <command>`. `--dry-run` prints commands without running them.

**Configuration.** The tool has no built-in host. Each setting is taken from the first of: the command-line option (`--host`, `--remote-dir`), the environment variable (`SDMD_REMOTE_HOST`, `SDMD_REMOTE_DIR`), or `.sdmd-remote.toml` at the repository root. That file is git-ignored, so personal host names stay out of the repository:

```toml
host = "gpu-box"                 # SSH host or alias from ~/.ssh/config
remote_dir = "syimduh-mjundzih"  # relative to the remote home directory (the default)
```

Use an SSH alias with key-based authentication, so that no user names, addresses or credentials appear in the file. Remote directory names must not contain spaces or shell metacharacters.

| Command | Effect |
| :--- | :--- |
| `push` | Synchronises every file Git considers part of the working tree (tracked plus untracked, minus ignored), removes files deleted or newly ignored since the previous push, and records provenance in `.sync/` |
| `setup` | `push`, then `uv sync --locked` on the remote |
| `exec -- <cmd …>` | `push`, then runs `uv run --locked <cmd …>` in the foreground (for tests and short checks) |
| `run <name> -- <cmd …>` | `push`, then starts the command in a detached tmux session as run `runs/<UTC timestamp>-<name>/` |
| `status` | Running jobs, recent runs with exit codes, GPU memory and utilisation |
| `logs [<run>] [-f]` | Tails a run's log (latest by default) |
| `stop <run> [--kill]` | Interrupts (or kills) a run's tmux session |
| `pull [<run> \| --all] [--checkpoints]` | Copies run directories back to the local machine; weight files are skipped unless requested |
| `shell` | Interactive login shell in the remote checkout |

Each run directory records `source.json` (commit, dirty flag, untracked files, push time), `source.diff` (uncommitted changes), `command.txt`, `nvidia-smi.txt`, `log.txt` and `exit_code`, so every result can be traced to the exact code that produced it without committing each experiment. The command sees `SDMD_RUN_DIR` set to the absolute run directory; training scripts should write checkpoints, metrics and samples there.

Only one job runs at a time on the single GPU: `run` refuses to start while another `sdmd-` tmux session is active unless `--force` is given. Jobs keep running if the local machine sleeps or disconnects.

## 5. Building the v2 datasets

Run `uv run --locked pytest` locally first. The suite uses hand-written fixtures and checks the full Unihan inventory and font population when the local assets are available. It needs no network access.

The following jobs use the GPU host's existing Unihan pickle and TC Regular font. Launch each from the local checkout after the previous job has exited successfully. Check progress with `uv run python -m tools.remote status` and retrieve each report with `uv run python -m tools.remote pull`.

| Step | Command |
| :--- | :--- |
| Fetch pinned sources | `uv run python -m tools.remote run fetch -- python -m tools.fetch_external_data --only all` |
| Render the glyph cache | `uv run python -m tools.remote run sdf-cache -- python -m tools.build_sdf_cache --workers 14` |
| Compare font and SVG masks | `uv run python -m tools.remote run sdf-report -- python -m tools.sdf_roundtrip_report --workers 4` |
| Reserve pilot combinations | `uv run python -m tools.remote run pilot-pairs -- python -m tools.select_pilot_pairs --sdf-meta data/cache/sdf_128_shs_tc_regular.meta.json` |
| Build inventories and splits | `uv run python -m tools.remote run phonology -- python -m tools.build_phonology_dataset --sdf-meta data/cache/sdf_128_shs_tc_regular.meta.json` |

The pilot exclusions must precede split assignment. Review `roundtrip_report.json`, `worst_cases.png` and `split_summary.json` before freezing the splits. The summary distinguishes clusters excluded for a family tag, an IDS component or both. A header-only [audited family list](../data/families_audited.csv) leaves `test_strict` empty. After updating that list, rerun the phonology job.

Once the splits are fixed, pass `--split-table data/processed/characters_v2.parquet --novel-out data/processed/novel_pairs.json` to the pilot job to select new combinations from components observed in training. This mode preserves the original exclusions.

## 6. Maintenance

- The NVIDIA driver on the GPU host is a system package. A distribution upgrade can remove or break it: if `tools/remote.py status` reports `nvidia-smi unavailable`, reinstall the driver, reboot, and check with `uv run python -m tools.remote exec -- python -c "import torch; print(torch.cuda.get_device_name())"`.
