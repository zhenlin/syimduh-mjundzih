# AGENTS.md — `syimduh-mjundzih` (深度文字)

## Project overview

`syimduh-mjundzih` (深度文字) is a deep-learning and computational phonology project to **deliberately hallucinate novel Chinese characters** with crisp typographic and structural validity and **assign linguistically plausible Sinitic readings**.

Before modifying models or data pipelines, read:
1. `agent-notes/checkpoint.md` — Live status of completed work, open decisions, and planned milestones.
2. `agent-notes/execution-plan-v2.md` — Phased work-package plan (`WP-0`–`WP-11`, GPU-host stages `S1`–`S5`, optional blinded review rounds `R1`–`R3`, gates `G0`–`G3`), write-lock boundaries for sub-agents, acceptance tests, and launch commands.
3. `docs/2021-prototype-retrospective.md` — Post-mortem of the June–July 2021 v0 prototype (`sdmd` v0) and pitfalls to avoid.
4. `docs/architecture-v2.md` — Target v2 design (Middle Chinese and multi-dialect phonological hub, `128×128` clamped SDF flow matching and IDS priors, 2D spatial cross-attention reading model, and closed-loop curation).
5. `docs/technical-specification-v2.md` — Authoritative v2 schemas, tensor/SDF conventions, module interfaces, loss functions, and CLI specifications.
6. `docs/development-environment.md` — uv environment, the Linux GPU host, and the remote sync and run workflow (`tools/remote.py`).

---

## Language and style conventions

- **British English**: Use British English spelling and usage.
- **Sentence case**: Use sentence case for all titles, section headings, table/diagram headings, and milestone titles—capitalise only the first word and proper nouns or established acronyms (e.g., `Chinese`, `Sinitic`, `Middle Chinese`, `Mandarin`, `Cantonese`, `Qieyun`, `Baxter`, `Unihan`, `Source Han Sans`, `IDS`, `SDF`, `CUDA`, `Git`).

---

## Agent roles and delegation

- **Main agent responsibilities**: The main agent is always directly responsible for **planning** and **documentation** (including `docs/`, `agent-notes/`, and `AGENTS.md`). Do not delegate planning or documentation to sub-agents.
- **Sub-agent delegation**: Delegate routine engineering work—such as coding, refactoring, data-processing scripts, and testing—to `luna`, `haiku`, or `hydrogen` sub-agents at `high` reasoning effort, whichever the harness provides (in Claude Code: a `general-purpose` agent with model `haiku` and effort `high`). The main agent reviews and tests the result before accepting it. However, if delegation overhead outweighs the actual work to be done, delegation may be skipped.

---

## Documentation and checkpoint workflow

Follow this strict separation for all Markdown output:

- **`docs/` (checked into Git)**:
  - Use for durable technical documentation: architecture designs, phonological specifications, dataset schemas, and milestone retrospectives.
  - Keep prose concise, accurate, and self-contained for version control.
- **`agent-notes/` (git-ignored — not for checking in)**:
  - Use for working notes, scratch investigations, hyperparameter logs, intermediate evaluations, and session handoffs.
  - Never force-add or commit `agent-notes/` (it is excluded in `.gitignore`).
- **Maintain `agent-notes/checkpoint.md`**:
  - Treat `agent-notes/checkpoint.md` as the single source of truth for work planned and work done.
  - Read it at the start of new work and update it whenever a milestone or subtask finishes, an architectural decision is resolved, or a session wraps up.

---

## Repository structure

- `pyproject.toml`, `uv.lock`, `.python-version` — uv-managed environment (Python 3.14, PyTorch from PyPI); commit `pyproject.toml` and `uv.lock` together.
- `sdmd/` — Core Python package:
  - `sdmd/phonology/` — Phonological representations and parsers (e.g., underlying Mandarin syllable decomposition in `sdmd/phonology/mandarin/`).
  - `sdmd/model/` — Neural architectures, losses, and glyph/SDF dataset loaders.
  - `sdmd/config/` & `sdmd/util/` — Dataset/fontset configuration loaders and path utilities.
- `tools/` — CLI scripts for Unihan extraction (`convert_unihan.py`, `extract_unihan_data.py`), training, evaluation, and sampling, plus `remote.py` for driving the GPU host.
- `tests/` — Fast offline `pytest` suite (`uv run pytest`).
- `data/` — Local linguistic and typographic data (`Unihan/`, `unihan.p`, `SourceHanSans/`, extracted CSVs, and dataset JSON configs).
- `checkpoints/`, `runs/`, `outputs/` — Model weights, per-run directories and generated artefacts (git-ignored).
- `docs/` — Version-controlled technical documentation.
- `agent-notes/` — Git-ignored working notes and `checkpoint.md`.

---

## Compute, data, and domain conventions

1. **Compute target (Linux GPU host — NVIDIA RTX 3060 LHR)**:
   - Heavy calculations—model training, bulk SDF precomputation, and large-scale evaluation—run on the user's **Linux GPU host with an NVIDIA GeForce RTX 3060 (LHR, Ampere `sm_86`)**. (Note: LHR only throttles cryptocurrency mining, not CUDA/Tensor-Core workloads, but consumer Ampere throughput and the card's 12 GB of VRAM must be respected.)
   - Size all training runs to stay under **10 GB peak reserved VRAM** (`torch.cuda.max_memory_reserved()`; the GPU host is headless, and the remaining ~1.5 GB covers the CUDA context and fragmentation), enable Ampere hardware fast-paths (`bfloat16` autocast, `TF32` matmul/cuDNN, PyTorch `F.scaled_dot_product_attention`, `fused=True` AdamW, and optional `torch.compile`), and avoid memory-bandwidth-heavy high-channel blocks at full `128×128` resolution.
   - Keep `torch.device` selection cleanly portable (`cuda`, `mps`, `cpu`) so light inspection, unit tests, and notebook visualisation also work locally on macOS.
   - Drive the GPU host only from the local machine through `uv run python -m tools.remote …` (`push`, `setup`, `exec`, `run`, `status`, `logs`, `pull`). The host is configured outside the repository (git-ignored `.sdmd-remote.toml` or `SDMD_REMOTE_HOST`); never write host names, addresses or user names into checked-in files. Its checkout is a mirror: never edit files there. Run one GPU job at a time, and have jobs write checkpoints and outputs under `$SDMD_RUN_DIR`.
   - Legacy 2021 v0 `.pt` checkpoint files on the GPU host (`checkpoints/`, about 8.7 GB) are superseded by the v2 architecture and are no longer needed.
2. **Large data and checkpoints**:
   - Full `Unihan` tables and `SourceHanSans` OTF fonts are already unpacked locally under `data/`. Reuse them directly rather than re-downloading.
   - Never commit model checkpoints (`checkpoints/`), large binary caches (e.g., precomputed SDF tensors), or `agent-notes/` to Git; add new generated cache paths to `.gitignore` immediately.
   - Check in no third-party data and nothing generated from it beyond the small Unihan-derived files listed in `data/README.md`. Content from CHISE IDS (GPL) or Make Me a Hanzi (LGPL and Arphic Public License) must never enter checked-in files, test fixtures included: write fixtures by hand (specification §1.4).
3. **Phonology and linguistic modelling**:
   - Separate **underlying phonological structure** from surface orthography (as in `sdmd/phonology/mandarin/pinyin.py`).
   - Model distributions over **phonotactically valid syllable inventories** (via structured phonological feature embeddings) rather than conditionally independent marginal heads, and handle polyphony (`多音字`) explicitly.
   - When evaluating reading prediction, account for **character variants** (all of `kSimplifiedVariant`, `kTraditionalVariant`, `kZVariant`, `kSemanticVariant` and `kSpecializedSemanticVariant`) and ***xiesheng* (諧聲) phonetic families** (keep every candidate family tag with its source, and quarantine training clusters that share any tag with a held-out family) so splits measure genuine compositional transfer rather than leakage.
   - Report primary-reading accuracy, any-attested accuracy and set recall separately, and always against the baselines in the specification (§4.4). Select readers on `val_in` and `val_ood` only. Treat attention maps as diagnostic until the role-swap test passes for both phonetic positions.
   - Human elicitation is optional throughout. Report missing human judgements as unmeasured and distinguish computational proxies from evidence about readers. [Tentative v3](docs/research-programme-v3.md) describes research options outside the v2 execution plan.
