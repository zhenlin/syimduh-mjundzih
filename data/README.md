# Data

This directory contains the small Unicode 13.0 Unihan extracts used by the 2021 prototype, project configuration and a hand-audited family list. Raw datasets and generated v2 tables stay local and are git-ignored. See [the data conventions](../docs/technical-specification-v2.md#14-data-licences-and-what-is-checked-in).

## Checked-in files

The 2021 character sets are closed under `kSimplifiedVariant` and `kTraditionalVariant`.

| File | Contents |
| :--- | :--- |
| `standard-set.csv` | Training characters of the 2021 prototype: codepoints with `kGB0`, `kBigFive` (up to `0xC67E`), `kJis0`, `kKSC0` or `kKSC1`. |
| `frequency-set.csv` | Codepoints with `kFrequency`. |
| `grade-level-set.csv` | Codepoints with `kGradeLevel`. |
| `hanyu-pinlu-set.csv` | Codepoints with `kHanyuPinlu`. |
| `mandarin-demo.csv` | The Mandarin readings of 26 characters in the `咼` phonetic series, taken from the full Mandarin extract. |
| `*.json` | Dataset and font-set configurations used by the 2021 code. |
| `setup.sh` | Downloads and unpacks the Source Han Sans 2.004R release. |
| `families_audited.csv` | Hand-audited phonetic families for the v2 strict test split. |

Each audited family has a unique `family_id`, a single `phonetic_char`, a space-separated list of `U+XXXX` values in `member_codepoints`, a `source` reference and optional `notes`. The header alone gives an empty strict split until the first audit. The builder expands members to their variant clusters and keeps pilot exclusions intact.

## Generated locally

The configurations also refer to Unihan extracts that are regenerated rather than checked in:

```bash
uv run python -m tools.convert_unihan -o data/unihan.p data/Unihan/*.txt
uv run python -m tools.extract_unihan_data -l mandarin -o data/mandarin.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l mandarin -p -o data/mandarin-primary.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l rs-unicode -o data/rs-unicode.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l rs-unicode -p -o data/rs-unicode-primary.csv data/unihan.p
```

The updated Mandarin parser also retains the syllabic nasals that the 2021 prototype skipped.

## Licence

The Unihan extracts are derived from Unihan data, © Unicode, Inc., and are distributed under the Unicode License v3. The full copyright and permission notice is in [`LICENSE-Unicode.txt`](./LICENSE-Unicode.txt).
