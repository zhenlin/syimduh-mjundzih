# syimduh-mjundzih (深度文字)

A deep-learning and computational-phonology project that deliberately invents new Chinese characters. The glyphs should be typographically clean and structurally plausible, yet absent from the Unicode ideographs they are checked against. Each comes with suggested Sinitic readings: Mandarin first, with Cantonese and Middle Chinese as extensions.

## Approach

- **Glyphs** are represented as `128×128` clamped signed distance fields, generated with rectified flow matching and vectorised to SVG.
- **Invention is staged.** A controlled pilot first combines known semantic and phonetic components in new ways (Regime A); end-to-end generation of unfamiliar shapes (Regime B) follows if the pilot succeeds.
- **Readings** come from a [Mandarin reader](docs/mandarin-reader.md) that learns from glyphs and their pronunciations. It combines a syllable classifier with a weighted vote from similar training characters. Both use the same visual representation.
- **Evaluation** is automatic during development. It uses variant and phonetic-family holdouts, balanced component swaps, reconstruction of real compounds and fixed sampling budgets, and only validation data guide reader selection. Novelty is reported against the searched inventory, because a character missing there may still be attested elsewhere. Human judgement of the inventions waits until there is something substantial to show.

See the [v2 architecture](docs/architecture-v2.md) and [technical specification](docs/technical-specification-v2.md) for the active design. The [tentative v3 research programme](docs/research-programme-v3.md) sets out possible follow-up experiments and their resource requirements.

## Status

We chose [`exemplar-s2-latest`](docs/mandarin-reader.md#reader-chosen-for-the-pilot) on validation and completed the [locked reader evaluation](docs/reader-evaluation.md). Its top five included the primary Mandarin reading for 401 of 597 test characters from familiar phonetic families, 121 of 546 from held-out families and 622 of 1,103 without a family tag. The hand-audited split is empty. The v2.2 [flow generator](docs/development-environment.md#7-training-and-sampling-the-flow-generator) draws new glyphs from noise. A [structural reader](docs/structural-reader.md) trained on IDS labels then ranks them by a requested component in a requested position, such as 氵 on the left. In blind reviews by one reviewer, the reader's top eight glyphs met the request in 37 and 61 of 64 cases, for pools of 256 and 4,096 draws, against 0 and 2 of 64 random draws. Ranking did not make the glyphs more plausible as characters, and several were redraws of real characters. A signal for quality and copying comes next. The controlled pilot (Regime A) still needs the component compositor and role tests.

The code of the 2021 prototype remains in the repository for reference. The [2021 prototype retrospective](docs/2021-prototype-retrospective.md) explains why it fell short.

## Getting started

The environment is managed with [uv](https://docs.astral.sh/uv/), which also installs the pinned Python version:

```bash
uv sync
uv run pytest
```

Tests that need the local data below are skipped when it is missing.

Third-party data is not included. To reproduce the data pipeline, download:

- the Unicode 13.0.0 Unihan database ([`Unihan.zip`](https://www.unicode.org/Public/13.0.0/ucd/Unihan.zip)), unpacked into `data/Unihan/`, then build the pickle with `uv run python -m tools.convert_unihan -o data/unihan.p data/Unihan/*.txt`;
- the Source Han Sans fonts, with `cd data && sh setup.sh`.

Further open datasets used by v2 are fetched into the git-ignored `data/external/` by `tools/fetch_external_data.py`. Heavy jobs (SDF caches, training) run on a Linux GPU host; [development environment](docs/development-environment.md) describes the hardware assumptions and the remote workflow.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `sdmd/` | Python package: phonology, glyph SDFs, models, evaluation, curation and IDS composition |
| `tools/` | Command-line tools for data building, training, evaluation and remote runs |
| `tests/` | Offline `pytest` suite |
| `data/` | Small Unihan-derived files and configurations ([data README](data/README.md)) |
| `docs/` | Design documents ([index](docs/README.md)) |
| `AGENTS.md` | Conventions for coding agents working on the repository |

## Licences

Files derived from Unihan are distributed under the Unicode License v3 ([`data/LICENSE-Unicode.txt`](data/LICENSE-Unicode.txt)). Other datasets keep their own licences and are not redistributed here; see [data licences](docs/technical-specification-v2.md#14-data-licences-and-what-is-checked-in). The project's own code does not have a licence yet.
