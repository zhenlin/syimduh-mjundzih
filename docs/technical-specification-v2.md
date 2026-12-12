# Technical specification v2

This document specifies the data schemas, tensor conventions, module interfaces, loss functions, hyperparameters, and CLI tools for `syimduh-mjundzih` v2, complementing the high-level design in [architecture-v2.md](./architecture-v2.md).

---

## 1. Conventions and repository layout

### 1.1 Coordinate, tensor, and device conventions
- **Spatial axis order**: All v2 image and signed distance field (SDF) tensors use standard row-major PyTorch `(B, C, H, W)` (`(row, col) = (y, x)`) layout, where `y = 0` is the top edge and `x = 0` is the left edge. (Note: v0 `sdmd/model/dataset.py` used Fortran column-major `(W, H)` tensors requiring `.T` when plotting; v2 eliminates this transpose.)
- **SDF sign and clamping convention**:
  - $\phi(y, x) > 0$: interior of glyph ink.
  - $\phi(y, x) = 0$: exact glyph outline contour.
  - $\phi(y, x) < 0$: exterior background whitespace.
  - Distances are measured in `128×128` pixel units, divided by clamp radius $\tau = 8.0\text{ px}$, and clamped to $[-1.0, +1.0]$. Stored on disk as `float16` and cast to `float32` / `bfloat16` on device.
- **Device selection**: `sdmd.model.device.resolve_device(requested: str | None = None) -> torch.device` selects `cuda` if available, else `mps` if available, else `cpu` when `requested is None`. Mixed precision defaults to `bfloat16` on Ampere+ CUDA GPUs (`torch.cuda.is_bf16_supported()`, true on the RTX 3060), `float16` on older CUDA GPUs, and `float32` on CPU. `configure_cuda_fast_paths()` enables TF32 matmul/cuDNN and `cudnn.benchmark` (see §1.3).

### 1.2 Target v2 module layout

```text
syimduh-mjundzih/
├── pyproject.toml                  # Python >= 3.13 (pinned 3.14), PyTorch >= 2.15; uv-managed
├── uv.lock                         # Cross-platform lock file (macOS MPS, Linux CUDA 13)
├── sdmd/
│   ├── types.py                    # Shared dataclasses, enums, and batch schemas
│   ├── data_v2.py                  # Batch iterator joining the SDF cache and phonology tables
│   ├── phonology/
│   │   ├── mandarin/               # Underlying Mandarin parser + articulatory features
│   │   ├── cantonese/              # Jyutping parser + articulatory features
│   │   ├── middle_chinese/         # Qieyun phonological positions, SBGY join and audit
│   │   ├── inventory.py            # Valid-syllable tables, feature index tensors, gap lists
│   │   └── splits.py               # Variant clusters, family tags, quarantine, split builder
│   ├── glyph/
│   │   ├── sdf.py                  # Supersampled em-box renderer -> 128x128 clamped SDF
│   │   ├── cache.py                # Memory-mapped bulk SDF cache reader and writer
│   │   ├── metrics.py              # Topology, component and boundary-displacement metrics
│   │   └── vectorise.py            # Marching-squares zero-contour extraction -> SVG
│   ├── model/
│   │   ├── device.py               # Portable cuda/mps/cpu, AMP and profiling helpers
│   │   ├── positional.py           # 2D sinusoidal and timestep Fourier embeddings
│   │   ├── phonology_head.py       # SyllableInventoryEmbedder & StructuredSyllableHead
│   │   ├── pooled_reader.py        # Baseline: same backbone, global pooling, same head
│   │   ├── reader.py               # SpatialPhonologyReader (ConvNeXt + 3-slot cross-attn)
│   │   ├── flow_unet.py            # 3-channel conditional SDFRectifiedFlowUNet + EMA
│   │   └── flow_sampler.py         # Euler/Heun ODE solver, CFG, inversion, slerp morphing
│   ├── eval/
│   │   ├── reading.py              # Reading metrics, calibration, risk-coverage curves
│   │   ├── baselines.py            # Marginal, family-retrieval and glyph-neighbour baselines
│   │   └── role_swap.py            # Phonetic- vs semantic-side swap test for the reader
│   ├── curation/
│   │   ├── novelty.py              # Shift- and weight-robust visual and IDS novelty, dedup
│   │   ├── filter.py               # Calibrated well-formedness bounds
│   │   ├── readability.py          # Risk-coverage readability gate and galleries
│   │   ├── cards.py                # SVG + attention overlay + per-variety suggestion cards
│   │   └── review.py               # Blinded review batches and scoring
│   └── ids/
│       ├── parser.py               # CHISE IDS parser, canonicalisation, role annotation
│       ├── pairs.py                # Regime A pilot: compounds, held-out and new combinations
│       ├── regions.py              # Make Me a Hanzi component regions -> 16x16 targets
│       ├── compositor.py           # Mask-based naive paste -> SDF
│       └── tree_lm.py              # Causal IDS tree language model (after the pilot)
├── tools/
│   ├── fetch_external_data.py      # Fetches Qieyun, CHISE IDS, and Make Me a Hanzi tables
│   ├── select_pilot_pairs.py       # Selects Regime A pilot compounds and held-out combinations
│   ├── build_phonology_dataset.py  # Builds inventories, character table, and splits
│   ├── build_sdf_cache.py          # Precomputes the 128x128 float16 SDF cache
│   ├── sdf_roundtrip_report.py     # Topology and boundary report for the SDF round trip
│   ├── eval_baselines.py           # Runs the reading baselines on the frozen splits
│   ├── build_localisation_targets.py  # Builds 16x16 component localisation targets
│   ├── train_reader.py             # Trains the pooled baseline or SpatialPhonologyReader
│   ├── eval_reader.py              # Evaluates readers by split and ablation
│   ├── eval_role_swap.py           # Runs the role-swap test on a frozen reader
│   ├── build_refiner_pairs.py      # Builds (naive paste SDF, true SDF) pairs (Regime A)
│   ├── train_flow.py               # Trains SDFRectifiedFlowUNet (refiner, unconditional, conditional)
│   ├── sample_flow.py              # Sampling, inversion check, and slerp morph GIF/SVG
│   ├── hallucinate.py              # Curation galleries and gap coinage
│   ├── build_review_batch.py       # Assembles blinded review batches and answer keys
│   ├── train_ids_lm.py             # Trains the IDS tree language model (after the pilot)
│   └── remote.py                   # Syncs, runs and pulls jobs on the GPU host
└── tests/                          # Fast CPU/MPS pytest unit test suite (< 15 s total)
```

Generated caches under `data/cache/`, `data/processed/`, `data/external/`, and `outputs/` must be listed in `.gitignore` and never committed.

### 1.3 Hardware budget (NVIDIA RTX 3060 LHR)

All training is sized for a single consumer **RTX 3060** (Ampere `GA106`, `sm_86`; 12 GB GDDR6 on the reference machine, confirmed 2026-12-12; 360 GB/s memory bandwidth; roughly 13 TFLOPS FP32 and ~25 TFLOPS dense BF16/FP16 Tensor-Core throughput with FP32 accumulation). The LHR limiter only targets Ethash mining and does not affect PyTorch workloads; the binding constraints are memory bandwidth, VRAM, and modest Tensor-Core throughput.

**Mandatory settings**:

| Item | Setting |
| :--- | :--- |
| Peak VRAM budget | ≤ 10 GB reserved (`torch.cuda.max_memory_reserved()`) per training run; the headless 12 GB card exposes 11.65 GiB, and the rest covers the CUDA context and allocator fragmentation |
| Precision | `torch.autocast('cuda', dtype=torch.bfloat16)`; TF32 enabled for residual FP32 matmuls and convolutions |
| Kernels | `F.scaled_dot_product_attention`; `channels_last` memory format for convolutional models; `torch.backends.cudnn.benchmark = True` |
| Optimiser | `torch.optim.AdamW(..., fused=True)` |
| Data path | Whole SDF cache (~0.98 GB `float16` for 29,868 glyphs) held as a pinned host tensor (or directly on the GPU, which has room); batches indexed directly and augmented on the GPU (no per-item `Dataset.__getitem__` or multi-worker `DataLoader`) |
| Full-resolution rule | No convolutional block wider than 32 channels may run at `128×128`; the generator operates at `64×64` and below after a pixel-unshuffle stem |
| Memory fallbacks | `--grad-accum N`, `--grad-checkpoint` (highest-resolution level only), smaller `--batch-size` |
| `torch.compile` | Optional (`--compile`); off by default |
| Profiling | Every training CLI supports `--profile-steps N`, printing samples/s, `torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()`; run it before any long job and adjust batch size accordingly |

**Estimated run budgets** (derived from FLOP counts of ~1.2 GFLOP per reader forward pass and ~11 GFLOP per generator forward pass per sample, assuming 5–9 TFLOPS achieved; to be confirmed with `--profile-steps`). Measured on the reference card: 27.4 TFLOPS for large `bfloat16` matmuls and 12.1 TFLOPS for a generator-like `3×3` convolution at `64×64`, so these estimates are probably pessimistic. Runs are listed in execution order:

| Run | Parameters | Batch | Length | Est. peak VRAM | Est. wall clock |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SDF cache build (CPU-bound) | — | — | 29,868 glyphs | — | 5–20 min |
| Pooled reading baseline | ~5M | 256 | 60 epochs | < 2 GB | 0.3–1 h |
| Reading predictor | ~6M | 256 | 60 epochs | 2–3 GB | 0.5–1.5 h |
| Layout refiner (Regime A pilot, from scratch) | ~12M | 64 | 30k steps | 3–5 GB | 2–4 h |
| Unconditional generator pilot (Regime B) | ~12M | 64 | 20k steps | 3–5 GB | 1.5–3 h |
| Unconditional generator full run | ~12M | 64 | 120k steps | 3–5 GB | 8–14 h (overnight) |
| Conditional generator (phonology and radical) | ~12M | 64 | 120k steps | 3–5 GB | 8–14 h (overnight) |
| IDS tree LM (after the pilot) | ~3.5M | 256 | 30 epochs | < 1.5 GB | < 0.5 h |
| Gallery sampling (256 candidates, 32 Heun steps, CFG) | — | 64 | — | < 2 GB | 1–5 min |

### 1.4 Data licences and what is checked in
- **Checked in**: code, documentation, configurations, hand-written test fixtures, and the small Unihan-derived files described in `data/README.md`, with the Unicode License v3 notice in `data/LICENSE-Unicode.txt`.
- **Never checked in**: raw sources, external datasets, and anything generated from them (extracts, caches, processed tables, localisation targets, model checkpoints and run outputs). They live in git-ignored directories (`data/Unihan/`, `data/SourceHanSans/`, `data/external/`, `data/cache/`, `data/processed/`, `checkpoints/`, `runs/`, `outputs/`).

| Source | Licence | Consequence here |
| :--- | :--- | :--- |
| Unihan (Unicode 13.0) | Unicode License v3 | The notice must accompany copies or their documentation; `data/LICENSE-Unicode.txt` covers the checked-in derivatives. |
| Source Han Sans | SIL Open Font License 1.1 | Font files are not redistributed; "Source" is a reserved font name for modified fonts. The SDF cache stays local. |
| `tshet-uinh-data` | CC0 1.0 | No obligations. |
| CHISE IDS | GPL v2 or later | No rows in checked-in files. |
| Make Me a Hanzi | `dictionary.txt`: LGPL v3 or later; `graphics.txt`: Arphic Public License | No entries, strokes or targets derived from them in checked-in files. |

- **Test fixtures**: tests may use Unihan values (covered by the notice) and `tshet-uinh-data` rows. Fixtures in the CHISE IDS and Make Me a Hanzi formats are written by hand: they may describe real characters (`河 = ⿰氵可`, semantic `氵`, phonetic `可`) but are never copied or sampled from those datasets. Tests that need the real data are skipped when `data/external/` is absent.
- **Provenance**: `tools/fetch_external_data.py` writes `data/external/SOURCES.json` with each file's URL, pinned version, SHA-256 and licence.
- **Hand-audited lists** such as `data/families_audited.csv` are written by the project; they may cite sources but do not copy CHISE IDS or Make Me a Hanzi content.

---

## 2. Phonological specifications and dataset schemas

### 2.1 Mandarin underlying phonology (`sdmd/phonology/mandarin/`)
Extend `parse_pinyin_syllable` in `sdmd/phonology/mandarin/pinyin.py` to cover syllabic nasals currently skipped in Unihan (`m̄, ḿ, m̀, hm, ń, ň, ǹ, ńg, ňg, ǹg, ng`):
- Uncomment the syllabic nasal entries in `pinyin_tone_dict` (`m̄, ḿ, m̀, ń, ň, ǹ`) and handle two-character `ńg, ňg, ǹg` by extracting the tone mark from `ń/ň/ǹ` before parsing `ng`.
- Represent standalone syllabic nasals with `nucleus = MandarinNucleus._` (`''`), `initial ∈ {_, H}`, and `coda ∈ {M, N, NG}` (adding `M = 'm'` to `MandarinCoda`).
- After the fix, every Unihan Mandarin reading parses (1,540 distinct tonal syllables in the union of `kMandarin` and `kHanyuPinyin`).
- Attach fixed articulatory feature lookups to `MandarinInitial`:
  - `place ∈ {labial, alveolar, retroflex, alveolo_palatal, velar, zero}`
  - `manner ∈ {unaspirated_stop, aspirated_stop, unaspirated_affricate, aspirated_affricate, nasal, fricative, approximant, zero}`

### 2.2 Cantonese Jyutping phonology (`sdmd/phonology/cantonese/`)
Parse all 2,325 distinct `kCantonese` strings in `data/unihan.p` (format `^[a-z]+[1-6]$`) into `CantoneseSyllable(initial, nucleus, coda, tone)`:
- `CantoneseInitial` (20 values, matched longest-first): `gw, kw, ng, b, p, m, f, d, t, n, l, g, k, h, w, z, c, s, j, ''` (noting standalone `m` and `ng` with no following vowel have `initial = ''`, `nucleus = ''`, `coda ∈ {'m', 'ng'}`; `hm` and `hng` have `initial = 'h'`, `nucleus = ''`, `coda ∈ {'m', 'ng'}`).
- `CantoneseNucleus` (10 values, matched longest-first): `aa, eo, oe, yu, a, e, o, i, u, ''`. (Note: Jyutping `eoi` parses as `nucleus = 'eo'`, `coda = 'i'`.)
- `CantoneseCoda` (9 values, matched longest-first): `ng, i, u, m, n, p, t, k, ''`.
- `CantoneseTone` (6 values): `1..6` (plus articulatory entering-tone flag `checked = coda in {'p', 't', 'k'}`).
- Strict rime check: every parsed `(nucleus, coda)` must belong to the standard Jyutping rime table (59 rimes occur in the local data, plus syllabic `m` and `ng`). The one non-standard spelling in the local data, 冗 `yung2`, would otherwise parse silently as nucleus `yu` plus coda `ng`; normalise it to `jung2` through an explicit, logged correction table, and reject any other out-of-table spelling.

### 2.3 Middle Chinese Qieyun phonology (`sdmd/phonology/middle_chinese/`)
Support a two-tier pipeline so local unit tests and offline runs never block on network access:
1. **Source**: `tools/fetch_external_data.py` downloads `tshet-uinh-data` (nk2028) at a pinned commit, records its SHA-256, and keeps the published Guangyun homophone-group (小韻) rows separate from the SBGY position crosswalk, as the source's own build does. It writes `data/external/qieyun_mc.csv` with one row per (codepoint, reading): `codepoint, sbgy_position` (Unihan `kSBGY` `page.char`, e.g. `'093.24'`), `xiaoyun_id, source_row_id, initial, rounding, division, class, rime, tone, position_label` (e.g. `明三A支平`), `baxter`, `status`.
2. **Schema (`MiddleChineseSyllable`)** follows the source's phonological position (音韻地位):
   - `initial` (母): the source's initials, including the 莊 series and 俟, annotated with `(place, manner, voicing)`.
   - `rounding` (呼): 開, 合, or unspecified where the source leaves it open.
   - `division` (等): 一, 二, 三, 四.
   - `class` (類): A, B, C, or unspecified. Keeps 重紐 distinctions that a bare rime collapses: 彌 `明三A支平` vs 糜 `明三B支平`.
   - `rime` (韻): the source's rime label, plus a derived tone-neutral `rhyme_group` that pairs entering-tone `-p/-t/-k` rimes with their nasal counterparts.
   - `tone` (聲): 平, 上, 去, 入.
   - `xiaoyun_id`, `source_row_id`: identifiers back into the source.
   - `baxter`: derived transcription (e.g. 東 `tuwng`, 深 `syim`), produced by a converter checked against a hand-verified fixture.
3. **Join and audit**: join Unihan `kSBGY` positions (19,588 codepoints; 15,571 in the font population) to source rows. Give every codepoint one status: `matched` (one position), `ambiguous` (several positions, kept as a reading set), `conflicting` (the source row's character differs from the codepoint and no Unihan variant link explains it), or `missing`. Only `matched` and `ambiguous` supply labels. Verify the join and the Baxter conversion on a fixture of known entries (at least 東, 深, 彌, 糜, 行, 過) before reporting coverage, and report status counts per split. When `data/external/qieyun_mc.csv` is absent, the loader returns empty reading lists so offline runs still succeed.

### 2.4 Canonical syllable inventory tables (`data/processed/inventory_*.parquet`)
For each variety $L \in \{\text{mandarin}, \text{cantonese}, \text{middle\_chinese}\}$, `sdmd/phonology/inventory.py` builds a deterministic table of all attested syllables $\mathcal{S}_L = \{s_0, \dots, s_{|\mathcal{S}_L|-1}\}$ sorted canonically, storing integer feature indices as a `(|\mathcal{S}_L|, F_L)` `int64` tensor:
- **Mandarin** (`F = 8`): `(initial_idx, place_idx, manner_idx, medial_idx, nucleus_idx, coda_idx, rime_idx, tone_idx)`, where `rime_idx` indexes unique `(medial, nucleus, coda)` combinations.
- **Cantonese** (`F = 7`): `(initial_idx, place_idx, manner_idx, nucleus_idx, coda_idx, rime_idx, tone_idx)`, where `rime_idx` indexes unique `(nucleus, coda)` combinations.
- **Middle Chinese** (`F = 10`): `(initial_idx, place_idx, manner_idx, voicing_idx, rounding_idx, division_idx, class_idx, rime_idx, rhyme_group_idx, tone_idx)`.

It also writes **gap lists** `data/processed/gaps_<variety>.csv`, generated from the inventory rather than written by hand, each row tagged with a `gap_type`:
- `tonal`: the toneless syllable is attested but not in this tone (Mandarin `fō`: only `fó` is attested);
- `segmental`: every feature value is attested but the combination is not, in any tone (Mandarin `duāng`). Segmental gaps include combinations that Mandarin phonotactics systematically excludes (alveolar initials do not combine with `-uang`), so they are not all accidental; each row records whether the initial–final combination occurs in the standard Pinyin table.

Attested syllables such as `ruá`, `kēi` and `biáng` never appear in a gap list. Finally, a held-out conditioning list `data/processed/heldout_syllables_mandarin.txt` (5% of attested tonal Mandarin syllables, stratified by rime, `seed = 20261212`) is written for the generator (§4.3).

### 2.5 Variant-aware, family-aware dataset splits (`data/processed/characters_v2.parquet`)
**Population**: CJK unified ideographs present in `SourceHanSansTC-Regular.otf` within `U+3400..U+4DBF`, `U+4E00..U+9FFF`, `U+20000..U+2EBEF` and `U+30000..U+3134F` (29,868 codepoints). Compatibility ideographs (`U+F900..U+FAFF`, `U+2F800..U+2FA1F`) are excluded. v0's filter that discarded Extensions B–G is removed.

1. **Variant clustering**:
   - Build an undirected graph over the population with an edge `(u, v)` whenever `v` appears in `u`'s `kSimplifiedVariant`, `kTraditionalVariant`, `kZVariant`, `kSemanticVariant` or `kSpecializedSemanticVariant` (parsing `"U+XXXX<source"` via `int(token.split('<', 1)[0][2:], 16)`). Without the two semantic-variant fields, 1,737 linked pairs in BMP and Extension A (爲/為, 峯/峰, 綫/線, 裏/裡, 衆/眾, 羣/群, …) would fall in different clusters.
   - Connected components give `variant_cluster_id = min(component)` (25,303 clusters; the largest has 11 codepoints). All members of a cluster share a split.
2. **Family tags and keys**:
   - For each codepoint collect every candidate family tag with its source: `mmah:{phonetic char}` (Make Me a Hanzi `etymology.phonetic`, when `data/external/makemeahanzi_dictionary.jsonl` is present), `kPhon:{stem}` for every `kPhonetic` value (`re.match(r'^(\d+)', val)`), `kGSR:{val[:4]}` for every `kGSR` value, and `kFenn:{stem}` for every `kFenn` value except `0`. A cluster's `family_tags` is the union over its members.
   - **Primary key** `family_key`: the first available source in the order mmah, kPhon, kGSR, kFenn (smallest codepoint breaks ties within a source), else `none:{variant_cluster_id}`. The primary key fragments families (the 26 `咼` demonstration characters fall into 14 under `kPhon:700`, 3 under `kPhon:745` and 9 with no key, although `kGSR:0018` links 薖 with 咼), and the transitive closure over all tags merges about 9,100 clusters into one family. Neither is used alone; the quarantine below handles the overlap.
   - Once CHISE IDS is available, record two component sets (after canonicalisation, §6.1). A codepoint's **direct components** are those written in its own IDS alternatives, without expanding the components' own decompositions. A cluster's `ids_components` contains every component at every decomposition depth.
3. **Split assignment** (`seed = 20261212`, over variant clusters):
   - **Pilot exclusions (`pilot_heldout`)**: clusters listed in `data/processed/pilot_heldout.txt` (the held-out Regime A combinations, §6.3) are excluded from training of every model.
   - **Out-of-family (`val_ood`, `test_ood`)**: 5% and 5% of the family keys with at least 2 clusters, each taken whole.
   - **Quarantine (`quarantine`)**: a remaining cluster is used for neither training nor evaluation if any of the following holds:
     - it shares any element of `family_tags` with an out-of-family cluster (cause `family_tag`);
     - a member's direct components include an out-of-family cluster's Make Me a Hanzi phonetic, unless Make Me a Hanzi gives that component as the member's own semantic (cause `ids_component`); a positional allograph such as `氵` also exempts its base `水`;
     - it is the variant cluster of such a phonetic character (cause `phonetic_character`).

     Without quarantine, 83% of out-of-family clusters share a tag with some training cluster. In the provisional build (basic IDS and the dictionary), tags quarantine 10.3% of clusters and the whole rule 15.2%, leaving 65% for training. Matching components at every depth instead quarantined 23.8%, mostly through common semantic components such as `心`, `宀` and `貝`.

     The builder reports the residual exposure: out-of-family clusters whose phonetic still occurs in some training cluster at a greater depth or in the semantic role (373 of 945 in the provisional build). Read out-of-family results with this exposure in mind.
   - **Within-family (`val_in`, `test_in`)**: within each remaining key with $k \ge 3$ clusters, hold out $\lfloor 0.10 k \rfloor$ clusters (or 1 cluster with probability $0.10 k$ when $3 \le k < 10$) for `val_in` and similarly for `test_in`, keeping at least 1 cluster in `train`.
   - **Unannotated (`val_untagged`, `test_untagged`)**: 10% and 10% of clusters with no family tag. They are reported separately and are not described as out-of-family, because many share phonetics with training characters.
   - **Strict out-of-family (`test_strict`)**: whole families from a checked-in, hand-audited list `data/families_audited.csv` (`family_id, phonetic_char, member_codepoints, source, notes`), under the same quarantine rule. It starts small (about 50 families) and grows over time.
   - All remaining clusters are `train`.
4. **Row schema (`characters_v2.parquet`)**:
   - `codepoint: int32`, `char: str`, `glyph_cache_idx: int32`
   - `variant_cluster_id: int32`, `family_key: str`, `family_tags: list[str]`, `split: str`
   - `radical_idx: int16` (`0..213` for Kangxi radicals `1..214` from the first `kRSUnicode` value), `radical_simpl: bool`, `residual_strokes: int16`, `total_strokes: int16 | null` (21 codepoints in the population lack `kTotalStrokes`)
   - `mandarin_syll_idxs: list[int32]` (all readings from `kMandarin` $\cup$ `kHanyuPinyin`), `mandarin_primary_idx: int32` (first `kMandarin` reading, `-1` if none)
   - `cantonese_syll_idxs: list[int32]`, `mc_syll_idxs: list[int32]`, `mc_status: str` (§2.3)
   - `mmah_type: str | null`, `mmah_semantic: str | null`, `mmah_phonetic: str | null`
   - Every task has its own mask in the batch (`*_mask`); partially labelled rows are kept, never dropped.
5. **Summary (`data/processed/split_summary.json`)**: clusters and codepoints per split; label coverage per task and split; Middle Chinese status counts per split; quarantine size and causes; residual exposure by phonetic; and the split of every `咼` demonstration character.

---

## 3. Glyph SDF pipeline and vectorisation (`sdmd/glyph/`)

### 3.1 Supersampled em-square SDF computation (`sdmd/glyph/sdf.py`)
Given an OTF font path (default `data/SourceHanSans/OTF/TraditionalChinese/SourceHanSansTC-Regular.otf`):
1. Read `units_per_em` (`1000`) and `sTypoAscender` (`880`) via `fontTools.ttLib.TTFont`.
2. Target grid size $S = 128$, margin $m = 8\text{ px}$ (em-square size $E = S - 2m = 112\text{ px}$), supersampling factor $K = 4$ (canvas $512 \times 512$, supersampled em-square $K E = 448\text{ px}$, supersampled margin $K m = 32\text{ px}$).
3. Render character `char` onto a `512×512` `PIL.Image` (`mode='L'`, thresholded at `128` to binary mask $M \in \{0, 1\}^{512 \times 512}$) using `PIL.ImageFont.truetype(font_path, size=448)` and `draw.text((x_base, y_base), char, fill=255, font=font, anchor='ls')`, where:
   $$x_{\text{base}} = K m = 32, \qquad y_{\text{base}} = K m + \operatorname{round}\!\left(K E \cdot \frac{\text{sTypoAscender}}{\text{unitsPerEm}}\right) = 32 + 394 = 426$$
4. Compute exact sub-pixel signed Euclidean distance on the `512×512` grid via `scipy.ndimage.distance_transform_edt`:
   $$d_{512} = \big(\operatorname{EDT}(M) - 0.5\big)\,\mathbb{I}[M = 1] - \big(\operatorname{EDT}(1 - M) - 0.5\big)\,\mathbb{I}[M = 0]$$
5. Convert to `128×128` pixel units, box-downsample $4 \times 4$, normalise by clamp radius $\tau = 8.0\text{ px}$, and clamp:
   $$\phi = \operatorname{clip}\!\left(\frac{\operatorname{AvgPool}_{4\times 4}(d_{512} / K)}{\tau},\ -1.0,\ +1.0\right) \in [-1, +1]^{128 \times 128}$$

### 3.2 Bulk SDF cache (`sdmd/glyph/cache.py`, `tools/build_sdf_cache.py`)
- Multi-process worker pool (`multiprocessing.Pool`) renders the population of §2.5 (29,868 codepoints; compatibility ideographs excluded).
- Writes `data/cache/sdf_128_shs_tc_regular.fp16.mmap` (raw binary `float16` array of shape `(N, 1, 128, 128)`) accompanied by `data/cache/sdf_128_shs_tc_regular.meta.json` (`shape`, `dtype`, `font_sha256`, `clamp_px`, `margin_px`, and `codepoints` list). At `N = 29,868` the cache is about 0.98 GB (933 MiB) and memory-maps instantaneously with `np.memmap(..., mode='r')`.
- `SDFCacheReader.as_pinned_tensor() -> torch.Tensor` returns the whole cache as a pinned `float16` host tensor `(N, 1, 128, 128)` so training loops can gather batches by index and transfer with `non_blocking=True` (§1.3).

### 3.3 Zero-level contour vectorisation to SVG (`sdmd/glyph/vectorise.py`)
Given any `128×128` SDF tensor $\hat{\phi} \in [-1, +1]^{128 \times 128}$:
1. Upsample $\hat{\phi}$ `4×` to `512×512` via bicubic interpolation (`torch.nn.functional.interpolate(..., mode='bicubic', align_corners=False)`) and apply a slight Gaussian smoothing ($\sigma = 0.75\text{ px}$ at `512×512`) to suppress grid staircase artefacts without rounding sharp stroke corners.
2. Extract closed iso-contours at level `0.0` using marching squares (implement a self-contained ~60-line vectorised NumPy marching-squares + segment stitcher so no extra C dependencies beyond NumPy/SciPy are required).
3. Simplify each closed contour polyline with Ramer–Douglas–Peucker ($\varepsilon = 0.6\text{ px}$ in `512×512` coordinates) and fit smooth cubic Bézier segments (or emit clean SVG `<path>` commands with corner preservation wherever turning angle $> 35^\circ$).
4. Emit a single `<path d="..." fill="#111111" fill-rule="evenodd"/>` inside `<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg">`. Using `fill-rule="evenodd"` automatically renders interior holes (`口, 日, 田, 缶`) as transparent cutouts regardless of loop winding order.

### 3.4 Round-trip quality metrics (`sdmd/glyph/metrics.py`, `tools/sdf_roundtrip_report.py`)
Over all 29,868 glyphs of the population, a `128²` round trip keeps the median mask IoU between 99.3% and 99.6% in every stroke band (5th percentile 99.0–99.2%), and the 95th-percentile boundary displacement is 0.25 px. Exact component or enclosed-space counts change in 16% of glyphs, and in 29% of glyphs with 16 or more strokes. Almost all of these changes occur where strokes nearly touch: merged components were separated by at most 1 px at `128²`, a gap the grid cannot sample. Exact counts do not settle as resolution increases: in a 4,000-glyph sample, `512²` and `1024²` renderings of the same font differed in about a fifth of dense glyphs. Typefaces also differ in where strokes touch. Exact topology counts are therefore diagnostic, not an acceptance test.
- **Metrics on `512²` binary masks**: enclosed-space count (4-connected background components not connected to the border), ink component count (8-connected), ink fraction, and boundary displacement between two masks (symmetric mean and 95th-percentile distance between their boundaries, in `128²` pixel units, from distance transforms).
- **Round-trip report**: for every glyph in the cache (or a stratified sample during development), compare the original font mask with the mask rasterised from the SVG that §3.3 produces from the `128²` SDF. Report IoU, the fraction of glyphs whose enclosed-space or component counts change, and boundary displacement, stratified by total strokes (1–5, 6–10, 11–15, 16–20, 21+). Inspect the worst cases at display size.
- **Resolution**: `128²` SDFs are kept, a decision taken after the first full report. The worst cases look the same as the font at display size. Inspect the worst-case sheet when the font, the SDF parameters or the vectoriser change, rather than gating on exact topology counts.
- **Calibration**: the same pass records the distributions of ink fraction and component count over real glyphs, which set the curation bounds (§5.2).

---

## 4. Neural architectures and training specifications (`sdmd/model/`)

### 4.1 Structured syllable energy head (`sdmd/model/phonology_head.py`)
For a target language $L$ with inventory tensor `feat_table` of shape `(|\mathcal{S}_L|, F_L)` and embedding dimension $d = 256$:
- `SyllableInventoryEmbedder(num_syllables, feature_cardinalities, dim=256, residual_dropout=0.2)`:
  - Maintains an `nn.Embedding(card_f, dim)` for each phonological feature $f \in \{1, \dots, F_L\}$ plus a residual per-syllable `nn.Embedding(num_syllables, dim)` (`E_syll`).
  - Forward returns `E_all` of shape `(|\mathcal{S}_L|, dim)`:
    $$e(s) = \operatorname{LayerNorm}\!\left(\sum_{f=1}^{F_L} E_f[\text{feat}_{s, f}] + \operatorname{Dropout}_{p=0.2}\big(E_{\text{syll}}[s]\big)\right)$$
  - Also exposes `embed_from_features(feature_tuple) -> Tensor[dim]` with $E_{\text{syll}} = 0$ for syllables outside the inventory $s^* \notin \mathcal{S}_L$ and for held-out syllables.
  - `residual_drop_prob` (default `0.0` in the reader, `0.3` in the generator's conditioner): per example, drop the whole $E_{\text{syll}}$ term (not element-wise), so feature-only embeddings stay in distribution.
- `StructuredSyllableHead`:
  - Computes scaled cosine / bilinear logits with learnable log-temperature $\log \kappa$ (initialised to $\log 10.0$, clamped to $\kappa \le 50$):
    $$\operatorname{logit}(s \mid x) = \kappa \cdot \frac{z_{\text{phon}}(x)}{\|z_{\text{phon}}(x)\|_2} \cdot \frac{e(s)}{\|e(s)\|_2}$$
  - **Multi-reading marginal NLL loss**: Given padded target reading index tensor `targets` of shape `(B, R_max)` (padded with `-1`) and boolean `has_label` mask `(B,)`:
    $$\mathcal{L}_L(x) = -\log \sum_{s \in R(x)} P(s \mid x) = -\operatorname{logsumexp}_{s \in R(x)}\!\big(\log P(s \mid x)\big)$$
    averaged over annotated examples (`has_label == True`), plus weight decay `1e-2` on `E_syll`. This set likelihood is satisfied by any distribution of mass within $R(x)$: it proposes a plausible reading but neither learns reading frequencies nor guarantees recall of all readings.
  - **Optional membership loss** (ablation, `--reading-loss membership`): independent per-syllable logits with binary cross-entropy against the attested set, for when recall of every reading matters. Optional per-reading weights (e.g. from `kHanyuPinlu` frequencies) replace uniform weighting only where justified.
  - **Open-vocabulary scoring**: `score_candidates(z_phon, feature_tuples) -> FloatTensor[B, K]` scores arbitrary feature tuples with the same temperature, so a query outside the inventory and its foils can be ranked together with, or instead of, the inventory (§5.4).

### 4.2 Spatial cross-attention reading predictor (`sdmd/model/reader.py`)
`SpatialPhonologyReader` (~6M parameters, ~1.2 GFLOP per forward pass; sized for the RTX 3060 per §1.3):
1. **Backbone**:
   - Stem: `Conv2d(1, 32, kernel_size=3, stride=2, padding=1)` + GELU + `Conv2d(32, 64, kernel_size=3, stride=2, padding=1)` + LayerNorm (`128×128 → 32×32`). The stride-4 stem trades resolution for cost; if reading accuracy saturates early, compare a stride-2 stem in the pooled baseline before enlarging the reader.
   - Stage 1: 2 ConvNeXt blocks at `C = 64, 32×32` (`7×7` depthwise conv → LayerNorm → `64 → 256 → 64` inverted bottleneck with GELU + DropPath `0.05`).
   - Downsample: LayerNorm + `Conv2d(64, 192, kernel_size=2, stride=2)` (`32×32 → 16×16`).
   - Stage 2: 6 ConvNeXt blocks at `C = 192, 16×16` (DropPath linearly increasing to `0.1`).
   - Token projection: `Linear(192, 256)`.
   - The pooled baseline (`sdmd/model/pooled_reader.py`) shares this backbone and replaces everything below with global average pooling into the same heads.
2. **2D position-aware 3-slot competitive cross-attention**:
   - Add fixed 2D sinusoidal positional embeddings (`dim = 256`) to the flattened `N = 256` (`16×16`) spatial tokens $F \in \mathbb{R}^{B \times 256 \times 256}$, followed by a 2-layer Transformer self-attention block (`d_model = 256`, `4` heads, MLP width `1024`, `F.scaled_dot_product_attention`) over the 256 spatial tokens so global structural context (`⿰` vs `⿱` vs `⿴`) is integrated before slot pooling.
   - Define 3 learned query vectors $Q = [q_{\text{sem}}, q_{\text{phon}}, q_{\text{bg}}] \in \mathbb{R}^{3 \times 256}$ (`4` heads, head dim `64`).
   - **Competitive slot attention**: compute dot-product affinities $A \in \mathbb{R}^{B \times H \times 3 \times 256}$, normalise with softmax *across the 3 slots* at each spatial location so `semantic`, `phonetic` and `background` partition the `16×16` canvas, then weight-normalise along the 256 tokens (standard Slot Attention update, 2 refinement iterations with GRU and residual MLP). The maps $W_{\text{sem}}, W_{\text{phon}}, W_{\text{bg}} \in [0, 1]^{16 \times 16}$ (averaged over heads) sum to 1 at every location.
3. **Output heads and multi-task loss**:
   - $z_{\text{phon}} \in \mathbb{R}^{B \times 256}$ feeds `StructuredSyllableHead` instances for Mandarin ($\lambda_{\text{mand}} = 1.0$), Cantonese ($\lambda_{\text{cant}} = 0.7$) and Middle Chinese ($\lambda_{\text{mc}} = 1.0$), each masked to examples with labels. Cantonese and Middle Chinese are auxiliary; their effect is measured by ablation (§4.4).
   - $z_{\text{sem}} \in \mathbb{R}^{B \times 256}$ feeds a semantic-component classifier over Make Me a Hanzi semantic components with at least 5 training examples ($\lambda_{\text{sem}} = 0.3$, masked to examples with `mmah_semantic`).
   - The **indexing radical** (214-way, from `kRSUnicode`, $\lambda_{\text{rad}} = 0.5$) and total strokes (`SmoothL1Loss`, $\lambda_{\text{stroke}} = 0.05$, masked where missing) are predicted from the mean of all 256 tokens, not from $z_{\text{sem}}$: the indexing radical is a dictionary convention, not necessarily the semantic component (錦 is indexed under 金, which is its phonetic).
   - **Occupancy loss** ($\lambda_{\text{slot}} = 0.1$): binary cross-entropy between $W_{\text{sem}} + W_{\text{phon}}$ and the `16×16` ink occupancy $m_{\text{ink}}$ of $\mathbb{I}[\phi > 0]$. It only constrains the *sum* of the two foreground slots, so it cannot by itself make them identify roles.
   - **Localisation loss** ($\lambda_{\text{loc}} = 0.2$, training split only): where Make Me a Hanzi stroke-to-component matches give the strokes of the semantic and phonetic components, rasterise each set in Make Me a Hanzi's 1024-unit frame, map it to the em box and downsample to `16×16` soft occupancy targets for $W_{\text{sem}}$ and $W_{\text{phon}}$ (binary cross-entropy). Make Me a Hanzi glyphs come from a different font, so the targets are coarse. Localisation is evaluated on evaluation-split characters with targets, never trained on.
4. **Optimisation (`tools/train_reader.py`)**:
   - Data augmentation (training only, applied batch-wise on the GPU via `F.affine_grid` / `F.grid_sample`): random translation `±6 px` (padded with `-1.0`), random isotropic scale `[0.93, 1.05]`, and mild SDF threshold jitter `±0.04` (simulating slight font-weight variation).
   - Optimiser: `AdamW(lr=6e-4, betas=(0.9, 0.99), weight_decay=5e-2, fused=True)`, batch size `256`, `60` epochs, linear warmup `2` epochs + cosine decay to `1e-5`, gradient clip `1.0`, `bfloat16` autocast, `channels_last`.
   - Model selection on `val_in` (primary-reading top-5); checkpoints `best_val_in.pt` and `latest.pt` store the model configuration, inventories, split file hash and metrics.
   - Budget: est. 0.5–1.5 h and 2–3 GB peak VRAM on the RTX 3060 (§1.3).

### 4.3 `128×128` SDF rectified flow-matching generator (`sdmd/model/flow_unet.py`)
`SDFRectifiedFlowUNet` (~12M parameters, ~11 GFLOP per forward pass; sized for the RTX 3060 per §1.3) unifies **Regime B** (end-to-end unconditional and phonology-conditioned generation) and **Regime A** (IDS rough-paste typographic refinement):
1. **3-channel input interface**:
   - Input tensor shape: `(B, 3, 128, 128)` consisting of `[x_t, layout_sdf, layout_mask]`.
   - `layout_mask` is a per-pixel map: `+1` where a layout is given, `-1` where the model is free.
   - In **Regime B** (no structural paste prior): `layout_sdf = 0`, `layout_mask = -1` everywhere.
   - In the **Regime A pilot** (layout refinement): `layout_sdf = naive_paste_sdf`, `layout_mask = +1` everywhere (dropped to Regime B values 15% of the time for layout CFG).
   - In **stage A2** (later): `layout_mask = +1` on the phonetic component's box and `-1` on the semantic side, so the model invents that component; this needs training with random box masks.
2. **U-Net backbone**:
   - **Pixel-unshuffle stem**: `PixelUnshuffle(2)` maps `(B, 3, 128, 128) → (B, 12, 64, 64)`, followed by `Conv3x3(12 → 64)`. No convolution runs at full `128×128` resolution, cutting compute and activation memory roughly fourfold versus a full-resolution first level (`PixelUnshuffle` is a lossless rearrangement, so no input information is discarded; the first convolution then sees `2×2` blocks as channels).
   - Resolutions: `64 → 32 → 16 → 8` with channel widths `(64, 128, 256, 256)`; 2 ResBlocks per encoder level and 2 per decoder level with skip concatenation (`GroupNorm(32)` + `SiLU` + `Conv3x3` + AdaLN-Zero modulation); `2×` downsample/upsample with `3×3` conv.
   - 2D multi-head self-attention + cross-attention to the conditioning token sequence at `16×16` and `8×8` (`4` heads, head dim `64`, `F.scaled_dot_product_attention`).
   - **Pixel-shuffle head**: `Conv3x3(64 → 4)` + `PixelShuffle(2)` → velocity `(B, 1, 128, 128)`.
3. **Conditioning & classifier-free guidance (CFG)**:
   - Conditioning tokens:
     - Global AdaLN-Zero vector: $c = \operatorname{MLP}(e_{\text{time}}(t)) + e_{\text{phon}} + e_{\text{rad}} \in \mathbb{R}^{B \times 256}$, where $e_{\text{time}}(t) \in \mathbb{R}^{256}$ is a sinusoidal Fourier embedding and the MLP is `Linear(256, 1024)` + SiLU + `Linear(1024, 256)`. Every condition has width 256, so no extra projection is needed; each ResBlock maps $c$ to its own scale, shift and gate with a zero-initialised linear layer.
     - Cross-attention context sequence `(B, 3, 256)`: `[proj_time(t), e_phon, e_rad]`, allowing `16×16` and `8×8` spatial blocks to route the radical embedding and the syllable embedding to different 2D regions; `proj_time` is a `Linear(256, 256)` on $e_{\text{time}}(t)$.
   - $e_{\text{phon}} \in \mathbb{R}^{256}$ comes from the generator's **own** `SyllableInventoryEmbedder` (§4.1): the same feature schema as the reader but separate parameters, never initialised from, shared with or trained through the reader. It embeds the primary Mandarin syllable (plus the Middle Chinese embedding when available), with whole-residual drop `p = 0.3`, and a learned null embedding $e_{\emptyset,\text{phon}}$ when dropped. Syllables in `heldout_syllables_mandarin.txt` (§2.4) are always replaced by the null condition during training.
   - $e_{\text{rad}}$ embeds the Unihan indexing radical (215 entries including a null index). It usually, but not always, coincides with the semantic component, so requested radicals are evaluated separately (§5.4).
   - Condition dropout during training: independently drop phonology (`p = 0.20`) and radical (`p = 0.20`), plus simultaneous drop of both (`p = 0.10`) so unconditional, phonology-only, radical-only, and joint generation are all calibrated.
4. **Rectified flow objective**:
   - Sample $x_0 \sim \mathcal{N}(0, I)$, target SDF $x_1 = \phi \in [-1, +1]^{1 \times 128 \times 128}$.
   - Sample timestep $t = \sigma(u)$ with $u \sim \mathcal{N}(0, 1)$ (logit-normal schedule).
   - Interpolate $x_t = (1 - t) x_0 + t x_1$, target velocity $v^* = x_1 - x_0$.
   - **Default loss**: plain mean squared error $\mathcal{L}_{\text{flow}} = \mathbb{E}_{t, x_0, x_1}\big[\operatorname{mean}_{y,x}\,(v_\theta(x_t, t, c)_{y,x} - v^*_{y,x})^2\big]$, whose minimiser is the conditional mean velocity that rectified flow requires.
   - **Weighted ablation only** (`--loss boundary_weighted`): $w(y, x) = 1 + 2\,\mathbb{I}(|x_1(y, x)| < 0.95)$, normalised per sample. Because the weights depend on the unknown target, the per-pixel minimiser becomes $\mathbb{E}[a_i u_i \mid x_t, t, c] / \mathbb{E}[a_i \mid x_t, t, c]$ (with $a_i = w_i / \sum_j w_j$, $u = x_1 - x_0$) rather than the conditional mean, which biases the ODE. The band also covers everything within 7.6 px of an outline, nearly all ink in dense glyphs. Compare against the default on the same budget before adopting it.
5. **Optimisation & sampling (`tools/train_flow.py`, `sdmd/model/flow_sampler.py`)**:
   - Train on the 29,868 SDFs of the §2.5 population, excluding `pilot_heldout` clusters (single font by default for typographic consistency; adding `SC`/`JP`/`HC` regional variants with a `region_emb` token multiplies training cost and is deferred).
   - `AdamW(lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-2, fused=True)`, batch size `64`, `bfloat16` autocast, `channels_last`, linear warmup `2,000` steps then constant LR, EMA decay `0.9995`. Training length is specified in optimiser steps rather than epochs:
     - **Pilot**: `20,000` steps (~43 epochs), est. 1.5–3 h, to verify crisp samples and stable loss before committing to an overnight run.
     - **Full run**: `120,000` steps (~257 epochs over 29,868 glyphs), est. 8–14 h overnight, 3–5 GB peak VRAM, resumable from `latest.pt` at any point.
   - If `--profile-steps` reports peak reserved VRAM above 10 GB, enable `--grad-checkpoint` on the `64×64` level or use `--batch-size 32 --grad-accum 2`.
   - **Sampling**: `32`-step Heun (2nd-order Runge–Kutta) ODE integration from $t = 0 \to 1$ with CFG scale $\gamma \in [1.0, 4.0]$:
     $$v_{\text{cfg}}(x_t, t, c) = v_\theta(x_t, t, \emptyset) + \gamma\,\big(v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset)\big)$$
   - **Morphing**: Given two noise seeds $x_0^{(A)}, x_0^{(B)}$ (or ODE-inverted latents of real characters `A` and `B` obtained by integrating $t = 1 \to 0$ with $c = \emptyset$), interpolate via spherical linear interpolation $\operatorname{slerp}(x_0^{(A)}, x_0^{(B)}, \lambda)$ for $\lambda \in [0, 1]$, decode through the forward ODE, and render either vectorised SVG frames or animated GIF/WebM.
   - **Inversion check** (before interpreting any morph of real characters): invert 64 held-out real glyphs, regenerate them from the inverted latents, and report SDF MSE, mask IoU and enclosed-space mismatches against the originals.

### 4.4 Reading evaluation and baselines (`sdmd/eval/`, `tools/eval_baselines.py`, `tools/eval_reader.py`)
- **Metrics**, per split and variety: primary-reading top-1 and top-5; any-attested top-1 and top-5; set recall@5 (fraction of a character's attested readings in its top 5); initial, rime and tone top-1; indexing-radical and semantic-component accuracy; expected calibration error; and risk–coverage curves (accuracy against the fraction retained when thresholding on top-5 mass or rime entropy).
- **Baselines**, on the same frozen splits: (a) constant marginal; (b) family retrieval: rank readings by frequency among the other training clusters with the same `family_key`, falling back to the marginal (it uses information an image-only reader must infer, and gave 38.3% top-1 and 69.0% top-5 tonal Mandarin syllables in a leave-one-cluster-out diagnostic); (c) glyph nearest neighbour: transfer readings from the most similar training glyphs by shift-robust ink IoU at `64²`; (d) the pooled CNN with the same structured heads.
- **Ablations**: Mandarin-only vs Mandarin + Cantonese vs all three; pooled vs slot reader; with vs without localisation loss; set likelihood vs membership loss.
- **Role-swap test** (`--role-swap`, after the Regime A compositor exists): for matched left–right compounds with verified roles, build pastes that replace only the phonetic side or only the semantic side with another component of the same role, and measure the change in the Mandarin reading distribution (Jensen–Shannon divergence). The reader passes if phonetic swaps change it clearly more than semantic swaps across matched examples; until then, attention maps are diagnostic only.
- The demonstration set is reported but not used as evidence: always offering `uo` and `ua` already covers 24 of the 26 `咼` rows.

---

## 5. Curation, coinage and human evaluation (`sdmd/curation/`)

Every check below runs on the SDF re-rendered from the final SVG (§3.3 then §3.1 steps 4–5 on the rasterised path), so nothing depends on SDF values that the output does not show. The reader is always a frozen checkpoint trained on the `train` split (§4.2); it shares no parameters with the generator.

### 5.1 Novelty (`sdmd/curation/novelty.py`)
- **Reference corpus**, stated in every report: the 29,868 Unicode 13.0 ideographs of §2.5 rendered in `SourceHanSansTC-Regular`.
- **Visual novelty**: robust IoU between `64×64` ink masks, taken as the maximum over shifts of up to ±2 px and over 1 px dilation or erosion of the candidate (small alignment and weight changes). `max_iou` and `nearest_codepoint` are computed against every reference glyph on the GPU.
- **Threshold**: reject a candidate whose `max_iou` exceeds the 99th percentile of robust nearest-neighbour IoU between distinct real characters that are not in the same variant cluster, computed once from the cache.
- **Structural novelty (Regime A)**: canonicalised IDS (§6.1) compared with the corpus at decomposition depths 1–3; a new combination must not match any reference character at any depth.
- **Deduplication**: within a generated set, keep one candidate from any pair whose robust IoU exceeds the same threshold.
- Visual similarity is kept separate from sound similarity: no reading-based embedding is used for novelty, so a new character may share a phonetic with an existing one.

### 5.2 Well-formedness (`sdmd/curation/filter.py`)
- Ink fraction and connected-component count must lie within the 0.5th–99.5th percentile range of real glyphs recorded by the round-trip report (§3.4); fixed hand-set bounds would reject real characters (a real `一` has 5.6% ink at `128²`).
- Micro-specks (components under 4 px² at `128²`) are pruned before vectorisation; candidates with more than 2 specks are rejected.

### 5.3 Readability and galleries
- From the frozen reader: normalised rime entropy $\tilde{H}_{\text{rime}} = H(P(\text{rime} \mid \hat{\phi})) / \log |\mathcal{R}|$ with $P(\text{rime} = r \mid \hat{\phi}) = \sum_{s : \text{rime}(s)=r} P(s \mid \hat{\phi})$, and top-5 syllable mass.
- **Thresholds** are chosen on the `val_in` risk–coverage curve to reach a stated any-attested top-5 accuracy, reported together with the fraction of real glyphs retained, then rechecked against human judgements (§5.6). Low entropy can also select familiar-looking copies or confident mistakes, so these thresholds are never treated as evidence of readability by themselves.
- **Two galleries**: *readable* (novel, well-formed and passing the readability gate) and *inventive* (novel and well-formed, regardless of reader agreement). Regime B is reported on both.

### 5.4 Phonology-conditioned coinage (`tools/hallucinate.py --mode gap`)
- **Query types** (from §2.4): (1) attested syllables; (2) attested syllables held out from conditioning; (3) gap-list entries (`tonal` or `segmental`). Each query also names a radical, e.g. `--pinyin duang1 --radical 167`.
- **Generation**: compute $e(s^*)$ from features with $E_{\text{syll}} = 0$, sample $K = 32$ candidates at CFG $\gamma = 2.5$, and apply §5.1–5.2.
- **Scoring**: build a candidate set of the query and matched foils from the inventory: 3 with the same rime and a different initial, 3 with the same initial and a different rime, and every attested tone of the same segments. For `duāng`, for example: `guāng`, `huáng`, `zhuāng`, `duān`, `dāng`, …. Score each with the frozen reader's open-vocabulary scoring (§4.1) on the full syllable. A candidate succeeds if the query ranks first; report the distribution of the query's rank by query type. Rime agreement alone is not success.
- **Radical**: report separately whether the requested radical is among the reader's top-5 indexing radicals and, where applicable, its semantic-component prediction.

### 5.5 Dictionary cards (`sdmd/curation/cards.py`)
Each card shows the SVG glyph, the $W_{\text{sem}}$ / $W_{\text{phon}}$ overlay (marked as diagnostic unless the role-swap test has passed, §4.4), the nearest reference glyph with its `max_iou`, and the top-3 suggestions for each variety as independent lists. The Middle Chinese suggestion is labelled as a historical analogue; no cross-variety tuple is implied.

### 5.6 Blinded review batches (`sdmd/curation/review.py`, `tools/build_review_batch.py`)
- **Batch composition** (default 100 items, shuffled, with a separate answer key): 15 real controls (rare characters), 15 naive recombinations (pastes without refinement), 10 malformed controls (deleted strokes, misaligned pastes), 30 unfiltered samples and 30 selected samples. Each model under comparison contributes the same number of raw draws.
- **Reviewer form**, per item: (1) does this look like a real character (yes / unsure / no); (2) a likely reading in Pinyin, or "no clear cue", given before any suggestion is shown; (3) only then, a forced choice between the proposed reading and its matched foils (§5.4).
- **Metrics**, by regime, stage and item type: visual acceptance rate, phonetic agreement (free response and forced choice), duplicate rate, and the fraction of all proposals passing all three. Filtering is judged useful only if selected samples beat unfiltered ones on these metrics at equal draws.

---

## 6. Regime A: controlled pilot and compositional extension (`sdmd/ids/`)

### 6.1 IDS parsing and canonicalisation (`sdmd/ids/parser.py`)
- Parse Unicode IDS with strict arity: binary `⿰, ⿱, ⿸, ⿹, ⿺, ⿷, ⿵, ⿶, ⿴, ⿻`; ternary `⿲, ⿳`. Strip CHISE region tags (`[GHTJKPV…]`).
- **Canonicalise** components by mapping Unihan variants (the five fields of §2.5) to a cluster representative; positional allographs (`氵`/`水`, `扌`/`手`, `忄`/`心`, …) stay distinct tokens but carry a link to their base form.
- Expose decompositions at depths 1–3 for novelty checks and for `ids_components` (§2.5).

### 6.2 Role annotation
Make Me a Hanzi `etymology` (type `pictophonetic`, `semantic`, `phonetic`) is matched to the depth-1 CHISE decomposition. Roles are assigned only when both sources agree on the components; otherwise the character is left unannotated. The indexing radical is kept separate from the semantic role throughout.

### 6.3 Pilot pairs (`sdmd/ids/pairs.py`)
- **Candidates**: characters whose depth-1 IDS is `⿰` with two components that are themselves renderable in the font and have annotated roles (semantic left and phonetic right, or the reverse).
- **Held-out combinations**: 10% of the distinct (semantic component, phonetic component) pairs, chosen at random with `seed = 20261212`, together with every member of their variant clusters, are written to `data/processed/pilot_heldout.txt` before the split build (§2.5) and excluded from training of every model.
- **New combinations**: (semantic, phonetic) pairs whose components each occur in training in the same position, but which never co-occur in any reference character after canonicalisation (§6.1). Sample equal numbers per semantic component, preferring components with many training examples.

### 6.4 Naive compositor (`sdmd/ids/compositor.py`)
- Child boxes per `(operator, child index)` are the medians, over real decompositions, of each component's stroke bounding box (from Make Me a Hanzi graphics and matches, mapped to the em box), with defaults where data are sparse: `⿰` left `[0.0, 0.42] × [0.0, 1.0]`, right `[0.40, 1.0] × [0.0, 1.0]`; `⿱` top `[0.0, 1.0] × [0.0, 0.45]`, bottom `[0.0, 1.0] × [0.43, 1.0]`.
- Render each component's binary mask on the `512²` canvas, crop it to its ink bounding box, resample it into the child box (area resampling), take the union of the masks, and compute the SDF of the composite once with §3.1 steps 4–5. SDF values are never warped or scaled directly: clamped background values would drift away from −1.

### 6.5 Refiner and evaluation (`tools/build_refiner_pairs.py`, `tools/train_flow.py --mode layout_refiner`)
- Build `(naive_paste_sdf, true_sdf)` pairs for all training candidates and train `SDFRectifiedFlowUNet` from scratch in layout-refiner mode (§4.3, layout dropout 15%).
- **Held-out existing compounds**: generate from each paste and compare both the paste and the refined output with the true glyph: IoU, enclosed-space and component mismatches, and boundary displacement (§3.4). The refiner must beat the paste.
- **New combinations**: generate glyphs, keep the intended semantic and phonetic roles with each one, apply §5.1–5.2, and send them to blinded review (§5.6) together with the role-swap test of the reader (§4.4).

### 6.6 Extensions after the pilot
- **Stage A2**: a known phonetic with an invented semantic-side component, using a per-pixel layout mask that fixes the phonetic side and leaves the semantic side free (§4.3); requires training with random box masks.
- **Stage A3**: two unfamiliar components (Regime B samples, assessed with the same tools).
- **IDS tree language model** (`sdmd/ids/tree_lm.py`, `tools/train_ids_lm.py`): a 4-layer causal Transformer (`d_model = 256`, `4` heads, ~3.5M parameters) over prefix-serialised trees with role tokens (`<bos> ⿰ [SEM] 氵 [PHON] ⿱ 艹 句 <eos>`), with stack-tracked arity masking so every sample is a complete tree, rejecting any tree that matches a canonicalised reference IDS. Built only if the pilot shows that refined new combinations are accepted and read.
