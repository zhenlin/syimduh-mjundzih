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

The pilot exclusions must precede split assignment. Reuse a completed cache and report when the font, renderer and settings match. Check `roundtrip_report.json`, `worst_cases.png` and `split_summary.json`. Inspect quarantine by tag, direct component and phonetic character, and record residual exposure. A header-only [audited family list](../data/families_audited.csv) leaves `test_strict` empty.

After each split build, run the following audit before freezing the splits. It preserves the original exclusions.

```bash
uv run python -m tools.remote run pilot-audit -- python -m tools.select_pilot_pairs \
  --sdf-meta data/cache/sdf_128_shs_tc_regular.meta.json \
  --split-table data/processed/characters_v2.parquet \
  --max-semantics 20 --per-semantic 5 --novel-out data/processed/novel_pairs.json
```

Read `pilot_summary.json` in the pulled run. Check the number of both-familiar compounds and distinct phonetics on each side. The defaults allow up to 100 new pairs. If one side is scarce, a separate `--max-semantics 32 --per-semantic 8` run with a different `--novel-out` path can supply extra swap controls without generating more glyphs. After updating the audited family list, rerun the phonology build and this audit. See the [technical specification](./technical-specification-v2.md) for the remaining leakage checks and freeze procedure.

### Checking for visual leakage

Run the image audit on the provisional split and again after any change.

```bash
uv run python -m tools.remote run visual-audit -- python -m tools.audit_visual_duplicates \
  --sdf-cache data/cache/sdf_128_shs_tc_regular \
  --split-table data/processed/characters_v2.parquet \
  --neighbours 16 --shift 4 --review-iou 0.90
```

Pull the run and check `visual_summary.json`, `visual_pairs.csv` and the contact sheets under `visual_review/`. Review the differing strokes before classifying a pair. For each confirmed duplicate, append `--visual-duplicate U+TRAIN,U+EVAL` to the phonology build command, substituting the two hexadecimal codepoints in **training, evaluation** order. Pass the complete list on every rebuild of that version. Omitting the flags regenerates the provisional assignments.

Check that only the approved training clusters moved to quarantine and that every within-family evaluation key still has training support. Repeat both the pilot and image audits. Preserve the reviewed command, input hashes, final character table SHA-256 and audit summaries with the split version. A header-only family list leaves strict performance unmeasured.

## 6. Training the readers

The [Mandarin reader guide](./mandarin-reader.md) describes the selected architecture. To rebuild it, use the frozen data and [160-epoch recipe](#reproducing-the-selected-mandarin-reader). The original pooled and spatial runs provide the comparison checkpoints.

Keep the split manifest, character table, inventories and matching SDF cache together on the GPU host. The manifest's `split_sha256` is the SHA-256 of `characters_v2.parquet`. Replace `<freeze>` below with the run directory name containing the frozen manifest.

Run each job separately and check its exit code before starting the next one.

```bash
uv run python -m tools.remote run baselines -- python -m tools.eval_baselines --device cuda \
  --split-manifest 'runs/<freeze>/g0_manifest.json'
```

### Original matched comparison

Use the following command for each row in the table, replacing the run name and the two model flags. Keep the same seed, batch size, learning rate and budget across the runs.

```bash
uv run python -m tools.remote run profile-pooled -- python -m tools.train_reader \
  --model pooled --supervision reading-only --languages mandarin --reading-loss set \
  --split-manifest 'runs/<freeze>/g0_manifest.json' --device cuda --profile-steps 50
```

| Run | Model flags |
| :--- | :--- |
| `pooled` | `--model pooled --supervision reading-only` |
| `slot-reading` | `--model slot --supervision reading-only` |

The structured reader (`--model slot --supervision structured`) is disabled, because its role targets come from a different typeface and do not match the glyphs ([specification §4.2](./technical-specification-v2.md#42-visual-encoders-and-reader-training)). `tools.train_reader` refuses structured supervision unless `--experimental-structured` is passed. Such an experiment also needs the role targets from `tools.build_localisation_targets`, of which only `data/processed/loc_targets.npz` is used by the optimiser.

Check throughput and peak reserved memory against the 10 GB budget. For full training, remove `--profile-steps 50` and the `profile-` prefix. Each run writes `latest.pt` for resuming and `best_val_in.pt` for comparison. Resume with the same flags and `--resume 'runs/<run>/latest.pt'`. The optional `--reading-loss membership` comparison learns a bias per language.

### Reproducing the selected Mandarin reader

To use the existing model, see the [selected checkpoint and hashes](./mandarin-reader.md#reader-chosen-for-the-pilot). To reproduce the training, use the final checkpoint of the second seed. Profile the command below first by adding `--profile-steps 50` and using a separate run name. For the full run use the full 160-epoch schedule from the outset.

```bash
uv run python -m tools.remote run squeeze160-s2 -- python -m tools.train_reader \
  --model pooled --supervision reading-only --languages mandarin \
  --reading-loss set --mandarin-embedding learned --seed 20261213 \
  --component-scale-px 12 8 --glyph-squeeze --epochs 160 \
  --split-manifest 'runs/<freeze>/g0_manifest.json' --device cuda
```

Check that training completed all 160 epochs. Replace `<squeeze160-s2>` with that run's directory name. The selected [exemplar readout](./technical-specification-v2.md#exemplar-augmented-readout) was fitted to `latest.pt`. The classifier's `best_val_in.pt` comes from a different epoch.

```bash
uv run python -m tools.remote run exemplar-s2-latest -- python -m tools.fit_exemplar_readout \
  --checkpoint 'runs/<squeeze160-s2>/latest.pt' \
  --split-manifest 'runs/<freeze>/g0_manifest.json' --device cuda
```

The fit writes `exemplar_checkpoint.pt` and `fit_summary.json`. Check the split and parent hashes in the summary. For this split, expect 16,226 labelled training glyphs and 14,130 clusters. The fitter has its own seed. The visual training seed is in `training_summary.json`.

### Other reader experiments

For the language comparisons, repeat the pooled 160-epoch profile and training recipe with seed `20261212`. Replace `--languages mandarin` with `--languages cantonese`, `--languages middle_chinese` or `--languages mandarin cantonese middle_chinese`. Keep `--reading-loss set`. Fit a separate exemplar checkpoint for each requested head with `--variety` and the corresponding language name. All fits use the same frozen split manifest.

Run `tools.eval_baselines` with `--languages mandarin cantonese middle_chinese` to obtain the corresponding validation baselines. Use the resulting file in `tools.eval_reader --compare`. Add `--diagnostic-only` for comparisons containing non-Mandarin monolingual checkpoints. Those comparisons report each reader on its own labelled rows and skip the Mandarin selector.

For the regularised Mandarin comparison, keep the same seed and 160-epoch augmentation recipe. Replace the set loss with `--reading-loss primary-set` or `--reading-loss membership` and add `--ema-decay 0.995 --max-temperature 25 --post-pool-mlp` to both runs. Use the same flags when resuming. The [training specification](./technical-specification-v2.md#42-visual-encoders-and-reader-training) describes which weights are evaluated.

For the hierarchical Mandarin comparison, repeat the pooled profile and full run with `--reading-loss hierarchical` and distinct run names. Keep the seed, data order, augmentation and optimiser schedule fixed. The [loss weights](./technical-specification-v2.md#41-structured-syllable-energy-head-sdmdmodelphonology_headpy) are recorded in the run configuration. The ordinary set likelihood remains the default.

For the component scaling comparison, add `--component-scale-px 8` to the pooled set-loss profile and training commands. The iterator generates one fresh view per glyph per epoch, so the epoch length stays fixed. The default of zero reproduces the original augmentation. Resume with the same value. Checkpoints predating this option imply zero. To compare training budgets, profile and train a fresh run with `--epochs 120`. Its cosine schedule spans the longer run from the start.

For the wider horizontal comparison, use `--component-scale-px 12 8 --epochs 120` in both the profile and training commands. The two numbers give maximum horizontal and vertical centre shifts in pixels, respectively. A single value of `8` and the pair `8 8` give the same configuration. Each limit can range from 0 to 16. Use `pooled-xy120` as the name for this checkpoint in the validation comparison and pass `--extra-set-reader pooled-xy120` to include it in the family probe.

For a whole-glyph squeeze, profile and train with `--component-scale-px 12 8 --glyph-squeeze --epochs 160`. This gives an expected 40 compressed views and 120 ordinary views per glyph. The latter retain the component warp. Use `pooled-squeeze160` in validation. Omit only `--glyph-squeeze` for a duration-matched control. Resume with the same augmentation flags. Older checkpoints imply squeezing is disabled.

To try [fixed 32-dimensional Mandarin vectors](./technical-specification-v2.md#41-structured-syllable-energy-head-sdmdmodelphonology_headpy), add `--mandarin-embedding compact` to the pooled or slot profile and training commands. Include `mandarin` among the requested languages. Start a fresh run when changing the embedding and use the same flag on resume. Evaluation reads the choice from the checkpoint. Older checkpoints and new runs without the flag use `learned`.

### Comparing checkpoints

This comparison includes the original two readers, the selected base and its fitted memory. Substitute the directory names for the corresponding runs. The default comparison covers `val_in` and `val_ood`. Each named reader is also scored on the rows where phonetic copy has support.

```bash
uv run python -m tools.remote run comparison -- python -m tools.eval_reader \
  --device cuda --baseline-results 'runs/<baselines>/baselines.json' --compare \
  'pooled=runs/<pooled>/best_val_in.pt' \
  'slot-reading=runs/<slot-reading>/best_val_in.pt' \
  'pooled-squeeze160-s2-latest=runs/<squeeze160-s2>/latest.pt' \
  'exemplar-s2-latest=runs/<exemplar-s2-latest>/exemplar_checkpoint.pt'
```

To include the hierarchical run in the same comparison, append `'pooled-hierarchical=runs/<hierarchical>/best_val_in.pt'`. Keep the original `pooled` entry as the reference.

For the component scaling comparison, also append `'pooled-scale=runs/<scale60>/best_val_in.pt'`, `'pooled-scale120=runs/<scale120>/best_val_in.pt'` and `'pooled-control120=runs/<control120>/best_val_in.pt'`. The control uses `--epochs 120` with the default zero centre offset.

For the ten-reader comparison, repeat the 160-epoch run with training seed `20261212` for the first seed. Fit the memory independently to both `best_val_in.pt` and `latest.pt` for each seed, reusing the fit above. Keep the original `pooled` and `slot-reading` entries. Include all four base checkpoints under the names `pooled-squeeze160-{s1,s2}-{best,latest}` and their four fitted counterparts under `exemplar-{s1,s2}-{best,latest}`. Use a separate `name=path` argument for each checkpoint.

The 22-checkpoint comparison also includes the three-language, primary-set and membership runs described above. For each, include the final and best validation classifiers and both corresponding Mandarin exemplar fits. Use the three-language baselines. The auxiliary-language fits are separate diagnostics.

The resulting `validation.json` contains per-split metrics, the primary Mandarin top-five scores used for selection, the selected model, checkpoint paths and SHA-256 hashes, baseline results and inference settings. A null `selected_model` stops the comparison at validation. See [§4.4 of the specification](./technical-specification-v2.md#44-reading-evaluation-and-baselines-sdmdeval-toolseval_baselinespy-toolseval_readerpy) for the decision rule.

### Freezing and evaluating a reader

The pilot has used its one final pass. Use the saved [G1 results](./reader-evaluation.md) for this split. The procedure below describes how to run a new evaluation with fresh confirmation data.

Choose the target any-attested top-five accuracy before calculating the cutoff. The pilot used 0.90. Supply the expected validation winner and the independently recorded SHA-256 of the complete validation report.

```bash
uv run python -m tools.remote run freeze-reader -- python -m tools.freeze_reader \
  --validation 'runs/<comparison>/validation.json' --validation-sha256 '<sha256>' \
  --expected-model '<selected-model>' --target-accuracy 0.90
```

The tool checks the selection, split and all checkpoint hashes. It saves the complete validation comparison with the chosen `locked_thresholds` in a new `manifest.json`. Keep this separate from the G0 split manifest. Verify the chosen reader, cutoff and retained counts in the pulled file. Record its SHA-256 before scoring.

For the single final pass, use the same code on the host.

```bash
uv run python -m tools.remote run final-reader --no-push -- python -m tools.eval_reader \
  --final --manifest 'runs/<freeze-reader>/manifest.json'
```

Check `final.json` against the recorded manifest hash. It contains the complete unfiltered comparison. For each test split, the selected reader's Mandarin `metrics.readability` also gives the number retained, coverage, hits and any-attested top-five accuracy at the locked cutoff. Empty test splits have zero support and null accuracy. Preserve the original choice regardless of the results.

### Probing phonetic families

Use a validation comparison containing both `pooled` and `pooled-hierarchical`. The diagnostic checks the checkpoint, split and inventory identities. It leaves the original readers, selection and test splits untouched.

```bash
uv run python -m tools.remote run profile-family -- python -m tools.probe_families \
  --device cuda --comparison 'runs/<comparison>/validation.json' --adapt --profile-steps 50
```

Check the peak reserved memory and throughput in `profile.json`. Then repeat with a fresh run name and omit `--profile-steps 50`. The default fit uses 40 epochs. Omit `--adapt` from both commands to skip the separate supervised fine-tuning control.

Use `--extra-set-reader pooled-scale --extra-set-reader pooled-scale120 --extra-set-reader pooled-control120` in both commands to include the component scaling and matched control checkpoints from the comparison. Each receives the same frozen readouts. The optional fine-tuning control still applies only to a copy of the original `pooled` reader.

The full run writes `family_probe.json` and per-query `predictions.json`. Use `val_ood` to assess spontaneous grouping of unseen families. Use `val_in` to measure how easily a labelled reference set or a fitted classifier can recover a familiar family. The component comparison under `contrast` is observational. Only its `labelled/sound` and `labelled/sound+ink` controls receive the actual readings as input. See [the family diagnostic](./technical-specification-v2.md#phonetic-family-diagnostic) for the scoring rules.

## 7. Maintenance

- The NVIDIA driver on the GPU host is a system package. A distribution upgrade can remove or break it: if `tools/remote.py status` reports `nvidia-smi unavailable`, reinstall the driver, reboot, and check with `uv run python -m tools.remote exec -- python -c "import torch; print(torch.cuda.get_device_name())"`.
