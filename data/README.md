# Data

Only small files derived from the Unicode 13.0 Unihan database are checked in here. Raw third-party data and everything generated from it stay local and are git-ignored; see `docs/development-environment.md` (§3) and `docs/technical-specification-v2.md` (§1.4).

## Checked-in files

These are the 2021 prototype's dataset definitions. All character sets are closed under `kSimplifiedVariant` and `kTraditionalVariant`.

| File | Contents |
| :--- | :--- |
| `standard-set.csv` | Training characters of the 2021 prototype: codepoints with `kGB0`, `kBigFive` (up to `0xC67E`), `kJis0`, `kKSC0` or `kKSC1`. |
| `frequency-set.csv` | Codepoints with `kFrequency`. |
| `grade-level-set.csv` | Codepoints with `kGradeLevel`. |
| `hanyu-pinlu-set.csv` | Codepoints with `kHanyuPinlu`. |
| `mandarin-demo.csv` | The Mandarin readings of 26 characters in the `咼` phonetic series, taken from the full Mandarin extract. |
| `*.json` | Dataset and font-set configurations used by the 2021 code. |
| `setup.sh` | Downloads and unpacks the Source Han Sans 2.004R release. |

## Generated locally

The configurations also refer to Unihan extracts that are regenerated rather than checked in:

```bash
uv run python -m tools.convert_unihan -o data/unihan.p data/Unihan/*.txt
uv run python -m tools.extract_unihan_data -l mandarin -o data/mandarin.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l mandarin -p -o data/mandarin-primary.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l rs-unicode -o data/rs-unicode.csv data/unihan.p
uv run python -m tools.extract_unihan_data -l rs-unicode -p -o data/rs-unicode-primary.csv data/unihan.p
```

The Mandarin extracts reproduce the 2021 rows, possibly in a different order.

## Licence

The files above are derived from Unihan data, © Unicode, Inc., and are distributed under the Unicode License v3. The full copyright and permission notice is in [`LICENSE-Unicode.txt`](./LICENSE-Unicode.txt).
