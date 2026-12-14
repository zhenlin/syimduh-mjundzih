# G1 reader evaluation

**The pilot will use [`exemplar-s2-latest`](./mandarin-reader.md#reader-chosen-for-the-pilot).** We selected the reader on validation, froze the comparison and ran it once on 14 December 2026. For characters in familiar phonetic families, the reader recovered the primary Mandarin reading in its top five on 401 of 597 glyphs. A baseline given the family key recovered 355. On held-out families the reader recovered 121 of 546, compared with 31 for the nearest ink mask and 77 for the original pooled classifier.

## What the selected reader recovered

| Test group | Labelled glyphs | Primary at 1 | Primary at 5 | Any at 1 | Any at 5 | Set recall at 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar families | 597 | 37.35% | 67.17% | 45.23% | 73.37% | 64.37% |
| Held-out families | 546 | 9.16% | 22.16% | 11.17% | 25.64% | 21.11% |
| No family tag | 1,103 | 28.56% | 56.39% | 31.73% | 60.20% | 55.71% |
| Hand-audited families | 0 | — | — | — | — | — |

Primary means the first Unihan `kMandarin` reading. Any counts a glyph once if at least one attested reading appears. Set recall averages the fraction of readings recovered for each glyph. The predictions include tone. The hand-audited split is empty for every variety. Untagged characters can have training relatives. Even a held-out family can share written components with training characters.

**What memory adds.** Compared with the same epoch-160 classifier alone, the fitted mixture gained 40 primary top-five hits on familiar families, 18 on held-out families and 86 on untagged glyphs. On held-out families it gained just one primary top-one hit (49 to 50). The main benefit there is a better shortlist.

**Where other readers did better.** The first seed's final mixture scored 409, 126 and 641 primary top-five hits. The joint reader with a Mandarin memory scored 408, 128 and 629. Both exceeded the selected reader on all three counts. The two Mandarin training seeds had differed by only one familiar-family validation hit. The test results leave the [validation decision](./technical-specification-v2.md#selection-and-final-evaluation) unchanged.

## Confidence and coverage

Before test scoring, we set a pilot target of 90% any-attested top-five accuracy. We took the widest qualifying point on the selected reader's recorded 101-point familiar-family validation curve. A glyph passes when the probabilities of its five most likely syllables sum to **at least `0.7940495014190674`**. The cutoff includes ties. We used it unchanged on every split.

| Split | Retained / labelled | Coverage | Correct shortlists / retained | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Familiar validation | 165 / 630 | 26.19% | 149 / 165 | 90.30% |
| Familiar test | 173 / 597 | 28.98% | 158 / 173 | 91.33% |
| Held-out test | 24 / 546 | 4.40% | 20 / 24 | 83.33% |
| Untagged test | 239 / 1,103 | 21.67% | 203 / 239 | 84.94% |

The target held on familiar families. The filter retained only 24 glyphs from held-out families, so the estimate for that group is particularly uncertain. Keep the unfiltered inventions alongside the model-selected subset. These figures measure recovery of dictionary readings for real characters. Human readings of inventions and the balanced role-swap intervention remain unmeasured.

## Locked comparisons

Each triple gives **familiar / held-out / untagged** test results, in that order. The first four rows in each table are baselines. Primary and any columns count correct glyphs at ranks one and five. Set 5 is the mean set recall at five. ECE measures calibration of top-one confidence against any-attested correctness. Both are percentages. All tables use the full labelled splits except for phonetic copy, which abstains without support. Dashes denote unmeasured results.

The family baseline uses the annotated key and falls back to training frequencies. Phonetic copy uses a supplied phonetic component. In the Mandarin comparison it covered 184 of 597 familiar glyphs (30.8%). On those same 184 glyphs the selected reader recovered 128 primary readings and 144 attested readings in the top five, compared with 87 and 105 for copy. For Cantonese and Middle Chinese, copy covered 30.9% and 29.8% of familiar glyphs. On these subsets the final joint reader scored 119 and 67 any-attested hits against 74 and 38 for copy.

`pooled` and `slot-reading` are the 60-epoch controls. The other runs use a 160-epoch schedule. `best` means the checkpoint with the highest familiar-family validation score for the classifier, and `latest` means the final epoch. `s1` and `s2` denote the original two training seeds. `joint` uses all three languages. `anchor` and `member` use the regularised primary-set and membership recipes respectively. For these last three runs, an omitted epoch suffix denotes the final epoch. `exemplar` and the suffix `-ex` indicate a fitted Mandarin memory. This leaves the joint reader's other two heads unchanged. Neither auxiliary variety has a designated primary reading.

### Mandarin

Labelled glyph counts are 597 / 546 / 1,103. Phonetic copy covers 184 / 0 / 0 of these.

| Reader | Primary 1 | Primary 5 | Any 1 | Any 5 | Set 5 (%) | ECE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `marginal` | 4 / 4 / 15 | 21 / 15 / 44 | 8 / 6 / 16 | 29 / 21 / 47 | 3.3 / 2.9 / 3.9 | 0.5 / 0.2 / 0.6 |
| `neighbour` | 124 / 29 / 210 | 150 / 31 / 245 | 153 / 39 / 227 | 181 / 41 / 261 | 24.3 / 5.5 / 21.4 | 63.1 / 85.5 / 70.1 |
| `family` | 197 / 4 / 15 | 355 / 15 / 44 | 247 / 6 / 16 | 403 / 21 / 47 | 58.3 / 2.9 / 3.9 | 9.1 / 0.2 / 0.6 |
| `phonetic_copy` | 60 / — / — | 87 / — / — | 75 / — / — | 105 / — / — | 46.1 / — / — | 39.4 / — / — |
| `pooled` | 191 / 38 / 262 | 322 / 77 / 467 | 234 / 49 / 294 | 359 / 92 / 505 | 50.9 / 13.1 / 42.5 | 12.0 / 19.9 / 19.1 |
| `slot-reading` | 165 / 31 / 253 | 308 / 73 / 455 | 205 / 40 / 287 | 346 / 84 / 488 | 48.9 / 12.7 / 41.1 | 11.9 / 21.2 / 16.6 |
| `pooled-squeeze160-s1-best` | 202 / 37 / 280 | 347 / 90 / 530 | 248 / 46 / 315 | 388 / 105 / 574 | 55.9 / 16.1 / 47.8 | 28.1 / 38.6 / 36.9 |
| `exemplar-s1-best` | 226 / 46 / 328 | 400 / 114 / 631 | 278 / 58 / 368 | 443 / 133 / 669 | 64.8 / 20.1 / 56.5 | 14.0 / 4.5 / 5.0 |
| `pooled-squeeze160-s1-latest` | 212 / 46 / 309 | 355 / 98 / 555 | 258 / 62 / 345 | 401 / 119 / 596 | 57.1 / 18.0 / 49.8 | 33.6 / 42.4 / 42.4 |
| `exemplar-s1-latest` | 224 / 54 / 338 | 409 / 126 / 641 | 273 / 72 / 376 | 446 / 145 / 682 | 65.6 / 22.3 / 57.6 | 9.2 / 5.7 / 4.7 |
| `pooled-squeeze160-s2-best` | 206 / 48 / 290 | 363 / 103 / 531 | 251 / 58 / 320 | 404 / 116 / 569 | 57.5 / 17.4 / 47.3 | 33.8 / 41.9 / 43.3 |
| `exemplar-s2-best` | 227 / 50 / 313 | 401 / 120 / 620 | 274 / 62 / 348 | 438 / 138 / 661 | 64.1 / 20.9 / 55.6 | 8.6 / 6.2 / 4.9 |
| `pooled-squeeze160-s2-latest` | 205 / 49 / 286 | 361 / 103 / 536 | 251 / 58 / 317 | 402 / 116 / 576 | 56.9 / 17.6 / 47.6 | 34.0 / 42.1 / 43.8 |
| **`exemplar-s2-latest`** | 223 / 50 / 315 | 401 / 121 / 622 | 270 / 61 / 350 | 438 / 140 / 664 | 64.4 / 21.1 / 55.7 | 7.5 / 6.5 / 4.9 |
| `joint` | 216 / 44 / 308 | 362 / 99 / 549 | 264 / 60 / 343 | 396 / 117 / 590 | 56.8 / 17.3 / 49.6 | 26.2 / 34.6 / 35.7 |
| `joint-ex` | 235 / 52 / 349 | 408 / 128 / 629 | 286 / 68 / 386 | 439 / 148 / 666 | 65.1 / 22.1 / 56.3 | 8.9 / 6.6 / 4.4 |
| `joint-best` | 208 / 38 / 298 | 348 / 86 / 545 | 249 / 50 / 331 | 399 / 103 / 584 | 56.7 / 15.1 / 48.8 | 17.9 / 27.9 / 24.1 |
| `joint-best-ex` | 228 / 46 / 340 | 406 / 118 / 626 | 275 / 64 / 379 | 447 / 140 / 666 | 65.2 / 20.8 / 56.1 | 8.1 / 8.4 / 5.8 |
| `anchor` | 224 / 38 / 293 | 337 / 91 / 515 | 261 / 56 / 328 | 383 / 111 / 552 | 53.8 / 16.2 / 46.2 | 19.0 / 25.2 / 27.0 |
| `anchor-ex` | 226 / 45 / 310 | 359 / 103 / 541 | 262 / 64 / 346 | 407 / 124 / 579 | 57.7 / 18.4 / 48.6 | 21.3 / 27.1 / 29.0 |
| `anchor-best` | 215 / 43 / 303 | 354 / 101 / 534 | 258 / 62 / 336 | 398 / 121 / 566 | 56.7 / 18.1 / 47.9 | 10.2 / 18.2 / 17.7 |
| `anchor-best-ex` | 221 / 45 / 312 | 382 / 103 / 574 | 268 / 66 / 343 | 422 / 127 / 609 | 61.0 / 18.7 / 51.4 | 3.1 / 11.0 / 8.7 |
| `member` | 208 / 48 / 303 | 361 / 103 / 554 | 258 / 57 / 338 | 408 / 117 / 595 | 58.0 / 18.1 / 49.8 | 14.6 / 20.2 / 22.4 |
| `member-ex` | 218 / 47 / 316 | 390 / 106 / 594 | 268 / 60 / 352 | 428 / 124 / 634 | 62.7 / 19.0 / 53.2 | 8.1 / 15.7 / 15.3 |
| `member-best` | 211 / 45 / 299 | 367 / 99 / 563 | 257 / 58 / 336 | 408 / 115 / 604 | 59.2 / 17.4 / 50.8 | 7.9 / 15.4 / 16.0 |
| `member-best-ex` | 224 / 47 / 315 | 393 / 109 / 598 | 270 / 61 / 350 | 431 / 123 / 647 | 63.3 / 19.2 / 54.3 | 5.6 / 11.3 / 7.9 |

### Cantonese

Labelled glyph counts are 566 / 517 / 823. Phonetic copy covers 175 / 0 / 0 of these.

| Reader | Any 1 | Any 5 | Set 5 (%) | ECE (%) |
| --- | ---: | ---: | ---: | ---: |
| `marginal` | 5 / 0 / 6 | 22 / 15 / 27 | 2.9 / 2.4 / 3.2 | 0.3 / 0.6 / 0.2 |
| `neighbour` | 134 / 20 / 150 | 152 / 21 / 160 | 24.0 / 3.4 / 17.9 | 67.9 / 89.5 / 73.9 |
| `family` | 228 / 0 / 6 | 356 / 15 / 27 | 57.6 / 2.4 / 3.2 | 14.8 / 0.6 / 0.2 |
| `phonetic_copy` | 67 / — / — | 74 / — / — | 38.4 / — / — | 54.3 / — / — |
| `joint` | 223 / 35 / 229 | 351 / 90 / 385 | 57.4 / 14.6 / 42.6 | 28.1 / 34.6 / 33.0 |
| `joint-ex` | 223 / 35 / 229 | 351 / 90 / 385 | 57.4 / 14.6 / 42.6 | 28.1 / 34.6 / 33.0 |
| `joint-best` | 204 / 34 / 209 | 328 / 76 / 377 | 53.3 / 12.3 / 41.8 | 19.5 / 26.0 / 23.6 |
| `joint-best-ex` | 204 / 34 / 209 | 328 / 76 / 377 | 53.3 / 12.3 / 41.8 | 19.5 / 26.0 / 23.6 |

### Middle Chinese

Labelled glyph counts are 403 / 363 / 501. Phonetic copy covers 120 / 0 / 0 of these.

| Reader | Any 1 | Any 5 | Set 5 (%) | ECE (%) |
| --- | ---: | ---: | ---: | ---: |
| `marginal` | 3 / 0 / 6 | 5 / 3 / 16 | 1.0 / 0.4 / 2.7 | 0.3 / 0.4 / 0.8 |
| `neighbour` | 75 / 14 / 76 | 93 / 17 / 92 | 20.0 / 3.3 / 15.6 | 69.9 / 86.6 / 74.7 |
| `family` | 129 / 0 / 6 | 208 / 3 / 16 | 45.6 / 0.4 / 2.7 | 19.3 / 0.4 / 0.8 |
| `phonetic_copy` | 34 / — / — | 38 / — / — | 25.7 / — / — | 60.9 / — / — |
| `joint` | 141 / 27 / 149 | 235 / 56 / 246 | 51.9 / 12.6 / 43.8 | 32.2 / 35.5 / 29.5 |
| `joint-ex` | 141 / 27 / 149 | 235 / 56 / 246 | 51.9 / 12.6 / 43.8 | 32.2 / 35.5 / 29.5 |
| `joint-best` | 131 / 21 / 125 | 226 / 51 / 235 | 50.3 / 11.5 / 41.6 | 24.9 / 29.1 / 25.8 |
| `joint-best-ex` | 131 / 21 / 125 | 226 / 51 / 235 | 50.3 / 11.5 / 41.6 | 24.9 / 29.1 / 25.8 |

## Reproducibility and scope

The [reader record](./mandarin-reader.md#reader-chosen-for-the-pilot) identifies the chosen weights, parent, validation comparison and G0 split. The manifest retains all 22 checkpoint paths and hashes, the four baselines, validation metrics, inference settings and calibration. The final report also contains feature accuracies, risk–coverage curves and matched phonetic-copy comparisons. Paths are relative to the project root on the GPU host.

| Artefact | Path | SHA-256 |
| --- | --- | --- |
| Frozen manifest | `runs/20261214-105530-g1-freeze/manifest.json` | `9e26d9eb1abb853159b973e99139a7ec1c235f89c5c110d2659ce9aaae473826` |
| Final results | `runs/20261214-105603-g1-final/final.json` | `15c2f781855cfe73a2e547569874c23095342080b3ffc56a2a04e74bf984f5c7` |

The comparison used CUDA with batch size 256 and the same inference code for all readers. Use these saved results for this split. Any subsequent design informed by these scores is exploratory until evaluated on fresh confirmation data.
