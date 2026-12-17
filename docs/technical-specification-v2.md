# Technical specification v2

This document specifies the data schemas, tensor conventions, module interfaces, loss functions, hyperparameters, and CLI tools for `syimduh-mjundzih` v2, complementing the high-level design in [architecture-v2.md](./architecture-v2.md).

---

For a worked explanation of the selected model, see [How the Mandarin reader works](./mandarin-reader.md). The [visual encoder](#42-visual-encoders-and-reader-training), [syllable head](#41-structured-syllable-energy-head-sdmdmodelphonology_headpy) and [exemplar readout](#exemplar-augmented-readout) together define the pilot reader.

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
│   ├── flow_data.py                # Unaugmented training glyphs, layouts and inversion holdouts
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
│   │   ├── pooled_reader.py        # Global pooling for the selected reader and pooled baseline
│   │   ├── reader.py               # Shared ConvNeXt backbone, losses and spatial alternative
│   │   ├── exemplar_reader.py      # Weighted training examples and classifier mixture
│   │   ├── flow_unet.py            # 3-channel conditional SDFRectifiedFlowUNet and loss
│   │   └── flow_sampler.py         # Euler/Heun ODE solver, CFG, inversion, slerp morphing
│   ├── eval/
│   │   ├── reading.py              # Reading metrics, calibration, risk-coverage curves
│   │   ├── baselines.py            # Marginal, family, phonetic-copy and visual neighbours
│   │   ├── visual_duplicates.py    # Cross-split ink-mask search before training
│   │   ├── selection.py            # Validation-only reader choice
│   │   ├── reader_protocol.py      # Split and checkpoint verification before scoring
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
│   ├── audit_visual_duplicates.py  # Reviews training neighbours of evaluation glyphs
│   ├── build_sdf_cache.py          # Precomputes the 128x128 float16 SDF cache
│   ├── sdf_roundtrip_report.py     # Topology and boundary report for the SDF round trip
│   ├── eval_baselines.py           # Runs the reading baselines on the frozen splits
│   ├── build_localisation_targets.py  # Builds 16x16 component localisation targets
│   ├── train_reader.py             # Trains a pooled or spatial reader
│   ├── fit_exemplar_readout.py     # Fits a training-only memory to a fixed checkpoint
│   ├── eval_reader.py              # Evaluates readers by split and ablation
│   ├── eval_role_swap.py           # Runs the role-swap test on a frozen reader
│   ├── build_refiner_pairs.py      # Builds (naive paste SDF, true SDF) pairs (Regime A)
│   ├── train_flow.py               # Trains SDFRectifiedFlowUNet (refiner, unconditional, conditional)
│   ├── sample_flow.py              # Sampling, inversion check and slerp morph SVG frames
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
| Pooled reading baseline | ~2.5M | 256 | 60 epochs | ~3.5 GB | 0.3–1 h |
| Spatial reader comparison | ~5M | 256 | 60 epochs | ~5 GB | 0.5–1.5 h |
| Layout refiner (Regime A pilot, from scratch) | ~13M | 64 | 30k steps | 3–5 GB | 2–4 h |
| Unconditional generator pilot (Regime B) | ~13M | 64 | 20k steps | 3–5 GB | 1.5–3 h |
| Unconditional generator full run | ~13M | 64 | 120k steps | 3–5 GB | 8–14 h (overnight) |
| Conditional generator (phonology and radical) | ~13M | 64 | 120k steps | 3–5 GB | 8–14 h (overnight) |
| IDS tree LM (after the pilot) | ~3.5M | 256 | 30 epochs | < 1.5 GB | < 0.5 h |
| Gallery sampling (256 candidates, 32 Heun steps, CFG) | — | 64 | — | < 2 GB | 1–5 min |

**Reader budget.** The two 60-epoch runs above give the original matched comparison. The selected reader uses a separate 160-epoch pooled run with stronger augmentation followed by a training-only exemplar fit. On the reference GPU these steps took about 27 minutes and 13 seconds respectively, peaking at 3.44 GB and 0.85 GB reserved. The [run guide](./development-environment.md#reproducing-the-selected-mandarin-reader) gives the commands.

**Generator profile.** On the reference RTX 3060, 50 conditional updates with G0, plain MSE, batch 64 and no compilation or gradient checkpointing processed 3,200 examples in 12.05 s (266 glyphs/s). Peak reserved memory was 3.20 GB. This includes initial batch preparation and excludes previews and checkpoint writes. Profile the refiner separately once real layouts are available.

**Minimum pilot.** Reuse the cache and compatible checkpoints. Profile 50 steps per new training configuration and run one job at a time. The structured reader is disabled (§4.2). After validation selection and the reader freeze, use the matched controls for interventions, train one layout refiner (up to 30k steps) and evaluate up to 100 new pairs. Log examples seen, steps, throughput, peak reserved memory, GPU-hours and seed. A single seed supports an exploratory result only.

Longer runs are ceilings. Extend one comparison at a time when it answers a remaining question and measured resources permit. Resume a pilot towards its total step limit. Avoid a grid of languages, auxiliary losses, model sizes and seeds. The full unconditional and conditional runs, IDS model and human studies are optional.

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
   - **Strict out-of-family (`test_strict`)**: whole families from a checked-in, hand-audited list `data/families_audited.csv` (`family_id, phonetic_char, member_codepoints, source, notes`), under the same quarantine rule. The current list contains only the header. Report zero support and leave strict accuracy unmeasured.
   - All remaining clusters are `train`.
4. **Row schema (`characters_v2.parquet`)**:
   - `codepoint: int32`, `char: str`, `glyph_cache_idx: int32`
   - `variant_cluster_id: int32`, `family_key: str`, `family_tags: list[str]`, `split: str`
   - `radical_idx: int16` (`0..213` for Kangxi radicals `1..214` from the first `kRSUnicode` value), `radical_simpl: bool`, `residual_strokes: int16`, `total_strokes: int16 | null` (21 codepoints in the population lack `kTotalStrokes`)
   - `mandarin_syll_idxs: list[int32]` (all readings from `kMandarin` $\cup$ `kHanyuPinyin`), `mandarin_primary_idx: int32` (first `kMandarin` reading, `-1` if none)
   - `cantonese_syll_idxs: list[int32]`, `mc_syll_idxs: list[int32]`, `mc_status: str` (§2.3)
   - `mmah_type: str | null`, `mmah_semantic: str | null`, `mmah_phonetic: str | null`
   - `ids_components: list[int32]` (union of component codepoints over all decomposition depths in the cluster)
   - Every task has its own mask in the batch (`*_mask`); partially labelled rows are kept, never dropped.
5. **Summary (`data/processed/split_summary.json`)**: clusters and codepoints per split; label coverage per task and split; Middle Chinese status counts per split; quarantine size and causes; residual exposure by phonetic; and the split of every `咼` demonstration character.
6. **Pre-freeze audit.** Check variant and family exclusions. Keep test labels and test performance out of these decisions.
   - Search every evaluation glyph, including `pilot_heldout`, against `train`. Compare packed 128² ink masks ($\phi>0$) for exact matches. Separately rank training masks by cosine similarity after area pooling to 32². Retain the nearest 16 per query and all exact matches. This bounds the near-duplicate search.
   - Verify candidates at 128² by maximising binary IoU over integer shifts of up to four pixels per axis. Count ink beyond the frame in the union. Inspect pairs at or above 0.90 for identical forms. A shared component or a high score alone is insufficient.
   - For confirmed duplicates, quarantine the entire training variant cluster after the seeded assignment. Preserve all other assignments and recompute exposure. Record the reviewed pairs with the build command. Repeat the visual and pilot audits (§6.3) after any split change. Record the final split and input hashes, seed, search coverage, exposure counts and unresolved issues. Later changes to the audited family list require a new split version.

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
Each language $L$ has an inventory tensor `feat_table` of shape `(|\mathcal{S}_L|, F_L)`. The default embedding dimension is $d = 256$.
- `SyllableInventoryEmbedder(num_syllables, feature_cardinalities, dim=256, residual_dropout=0.2)`:
  - Maintains an `nn.Embedding(card_f, dim)` for each phonological feature $f \in \{1, \dots, F_L\}$ plus a residual per-syllable `nn.Embedding(num_syllables, dim)` (`E_syll`).
  - Forward returns `E_all` of shape `(|\mathcal{S}_L|, dim)`:
    $$e(s) = \operatorname{LayerNorm}\!\left(\sum_{f=1}^{F_L} E_f[\text{feat}_{s, f}] + \operatorname{Dropout}_{p=0.2}\big(E_{\text{syll}}[s]\big)\right)$$
  - Also exposes `embed_from_features(feature_tuple) -> Tensor[dim]` with $E_{\text{syll}} = 0$ for syllables outside the inventory $s^* \notin \mathcal{S}_L$ and for held-out syllables.
  - `residual_drop_prob` (default `0.0` in the reader, `0.3` in the generator's conditioner): per example, drop the whole $E_{\text{syll}}$ term (not element-wise), so feature-only embeddings stay in distribution.
- **Optional compact Mandarin embedding** (`--mandarin-embedding compact`). `CompactMandarinEmbedder(inventory)` in `sdmd/model/compact_mandarin.py` maps a full Mandarin feature tuple to a fixed 32-dimensional unit vector. It uses place and manner (3/16 each), medial, nucleus and coda (1/6 each), and tone (1/8). The initial and rime identifiers remain available to losses and metrics. Reject inventories with collisions on the six selected fields.
  - For a field with $k$ categories and weight $w$, scale the $k-1$ orthonormal Helmert contrasts by $\sqrt{w}$. Add one shared coordinate $\sqrt{\sum_f w_f/k_f}$ and pad with zeros to width 32. Reject wider encodings. The resulting cosine distance is $\sum_f w_f\,\mathbf{1}[s_f\ne t_f]$.
  - Use the same mapping for inventory entries and explicit queries. There is no learned identity residual or frequency term. Ordinary prediction stays within the attested inventory. Other languages keep their learned embeddings.
- `StructuredSyllableHead`:
  - When the visual and embedding widths differ, replace $z_{\text{phon}}$ in the score below with a learned affine projection (256 to 32 for compact Mandarin). Inventory and candidate scores share the projection. The reader still returns the original 256-dimensional visual features.
  - Computes scaled cosine logits with learnable log-scale $\log \kappa$ (initialised to $\log 10.0$, clamped to $\kappa \le 50$):
    $$\operatorname{logit}(s \mid x) = \kappa \cdot \frac{z_{\text{phon}}(x)}{\|z_{\text{phon}}(x)\|_2} \cdot \frac{e(s)}{\|e(s)\|_2}$$
  - **Multi-reading marginal NLL loss**: Given padded target reading index tensor `targets` of shape `(B, R_max)` (padded with `-1`) and boolean `has_label` mask `(B,)`:
    $$\mathcal{L}_L(x) = -\log \sum_{s \in R(x)} P(s \mid x) = -\operatorname{logsumexp}_{s \in R(x)}\!\big(\log P(s \mid x)\big)$$
    averaged over annotated examples (`has_label == True`), plus `1e-2` times the mean of the squared entries of `E_syll`. The optimiser also applies its usual weight decay. This set likelihood is satisfied by any distribution of mass within $R(x)$: it proposes a plausible reading but neither learns reading frequencies nor guarantees recall of all readings.
  - **Optional primary-anchored set loss** (`--reading-loss primary-set`). For a Mandarin row with primary reading $p$, use $0.5\,\mathcal L_{\mathrm{set}}(x)-0.5\log P(p\mid x)$. For a Mandarin row without a primary and for all Cantonese and Middle Chinese rows, use the full set loss. Combine terms per character before averaging over labelled rows. Apply the residual penalty once.
  - **Optional hierarchical Mandarin loss** (`--reading-loss hierarchical`). The same distribution over valid tonal syllables supplies four nested matching criteria. For a projection $g$, define
    $$A_g(x)=\{s\in\mathcal S_{\mathrm{mand}}:\exists r\in R(x),\ g(s)=g(r)\},\qquad
    L_g(x)=-\log\sum_{s\in A_g(x)} P(s\mid x).$$
    Use the syllable index for exact matches, $(\mathrm{initial},\mathrm{rime})$ for toneless matches, $(\mathrm{place},\mathrm{rime})$ for matches by initial place of articulation and rime, and the rime alone for the broadest group. Rime includes the medial, nucleus and coda. Average the weighted loss over labelled characters.
    $$L_{\mathrm{exact}} + 0.5 L_{\mathrm{toneless}} + 0.25 L_{\mathrm{place,rime}} + 0.125 L_{\mathrm{rime}}.$$
    Each successively broader term has half the preceding weight. Form a union at each level so repeated or overlapping targets count once. Joint matches must come from one attested reading. Ignore padding and unlabelled rows, compute log masses in float32 or higher precision and apply the residual penalty once. Other requested varieties retain the set likelihood. No family labels enter the loss. Checkpoint selection and evaluation still use exact tonal syllables.
  - **Optional membership loss** (`--reading-loss membership`). Each language head learns one scalar bias $b_L$, initialised to $-\log K$ for an inventory of $K$ syllables. Apply it only to the binary classification scores. For the labelled examples $A$ in a batch, use
    $$\mathcal{L}_{\mathrm{member}} = \frac{1}{\max(1,|A|)}\sum_{x\in A}\sum_{s=1}^K \mathrm{BCEWithLogits}\!\left(\operatorname{logit}(s\mid x)+b_L,\ \mathbb{I}[s\in R(x)]\right).$$
    At zero cosine similarity the initial expected number of positive readings is $K/(K+1)$. Summing over the inventory keeps a positive reading's gradient from shrinking by a factor of $K$. Compute the bias addition and loss in float32. Ignore padding and count repeated indices once. Apply the same residual penalty as for set likelihood. The default set objective, raw cosine scores and open-vocabulary ranking remain unchanged.
  - **Open-vocabulary scoring**: `score_candidates(z_phon, feature_tuples) -> FloatTensor[B, K]` scores arbitrary feature tuples with the same temperature, so a query outside the inventory and its foils can be ranked together with, or instead of, the inventory (§5.4).

### 4.2 Visual encoders and reader training

**Selected configuration.** The base model is `PooledPhonologyReader` with reading-only supervision, learned 256-dimensional Mandarin embeddings and the set likelihood (§4.1). Train for 160 epochs with `--component-scale-px 12 8 --glyph-squeeze`. Use the final epoch of seed `20261213` as the parent of the [exemplar readout](#exemplar-augmented-readout). This configuration has no Transformer, slot attention or auxiliary heads.

1. **Shared backbone** (`GlyphBackbone` in `sdmd/model/reader.py`)
   - Stem: `Conv2d(1, 32, kernel_size=3, stride=2, padding=1)` + GELU + `Conv2d(32, 64, kernel_size=3, stride=2, padding=1)` + LayerNorm (`128×128 → 32×32`). The stride-4 stem trades resolution for cost; if reading accuracy saturates early, compare a stride-2 stem in the pooled baseline before enlarging the reader.
   - Stage 1: 2 ConvNeXt blocks at `C = 64, 32×32` (`7×7` depthwise conv → LayerNorm → `64 → 256 → 64` inverted bottleneck with GELU + DropPath `0.05`).
   - Downsample: LayerNorm + `Conv2d(64, 192, kernel_size=2, stride=2)` (`32×32 → 16×16`).
   - Stage 2: 6 ConvNeXt blocks at `C = 192, 16×16` (DropPath linearly increasing to `0.1`).
   - Token projection: `Linear(192, 256)`.
   - For input `[B,1,128,128]` the projected tokens have shape `[B,256,256]`. The pooled reader (`sdmd/model/pooled_reader.py`) takes the mean along the token axis. The resulting `[B,256]` tensor is both `pooled` and `z_phon`. Both the classifier and the exemplar search use this vector.
   - With the optional `--post-pool-mlp`, apply LayerNorm, a 256-to-256 affine map, GELU and dropout with probability 0.2 to the pooled vector. The result replaces `z_phon` for both classification and retrieval. The original mean remains available as `pooled`.
2. **Spatial alternative** (`SpatialPhonologyReader` in `sdmd/model/reader.py`)
   - Add fixed 2D sinusoidal positional embeddings (`dim = 256`) to the flattened `N = 256` (`16×16`) spatial tokens $F \in \mathbb{R}^{B \times 256 \times 256}$, followed by a 2-layer Transformer self-attention block (`d_model = 256`, `4` heads, MLP width `1024`, `F.scaled_dot_product_attention`) over the 256 spatial tokens so global structural context (`⿰` vs `⿱` vs `⿴`) is integrated before slot pooling.
   - Define 3 learned query vectors $Q = [q_{\text{sem}}, q_{\text{phon}}, q_{\text{bg}}] \in \mathbb{R}^{3 \times 256}$ (`4` heads, head dim `64`).
   - **Competitive slot attention**: compute dot-product affinities $A \in \mathbb{R}^{B \times H \times 3 \times 256}$, normalise with softmax *across the 3 slots* at each spatial location so `semantic`, `phonetic` and `background` partition the `16×16` canvas, then weight-normalise along the 256 tokens (standard Slot Attention update, 2 refinement iterations with GRU and residual MLP). The maps $W_{\text{sem}}, W_{\text{phon}}, W_{\text{bg}} \in [0, 1]^{16 \times 16}$ (averaged over heads) sum to 1 at every location.
3. **Supervision.** `--supervision {reading-only,structured}` is independent of `--languages`. In both modes `forward(sdf)` takes the glyph alone. Codepoints, IDS, labels, file names and family tags stay outside the forward pass. The reading-only loss includes only the requested varieties' reading losses and their regularisation. Skip semantic, radical, stroke, occupancy and localisation losses entirely. Do not load role targets or select examples by their availability. Any unused outputs required by `ReaderOutput` are ignored for training, reporting and curation. The slot architecture still assigns one query to the reading head. Its other queries have no assigned linguistic interpretation.

   **Structured mode is disabled for now.** Its localisation targets are drawn from Make Me a Hanzi outlines, which come from a Kaiti typeface, while the training glyphs are Source Han Sans, a gothic design. Over the 2,062 training targets, Source Han Sans glyphs are about 10% taller and 5% wider than the source outlines and sit 1 px lower (medians). About 15% of target mass falls on cells without ink, and only 19% of targets fit best unshifted. Rescaling each outline to the glyph's ink box would correct extent and position, but not the different stroke shapes and component proportions of the two designs. `tools.train_reader` therefore refuses `--supervision structured` unless `--experimental-structured` is passed, and the comparison in §4.4 omits the structured reader. The rest of this item is kept for a later revision.

   In structured mode use the following targets. `--no-localisation` disables only the last loss and is a separate ablation.
   - $z_{\text{phon}} \in \mathbb{R}^{B \times 256}$ feeds `StructuredSyllableHead` instances for Mandarin ($\lambda_{\text{mand}} = 1.0$), Cantonese ($\lambda_{\text{cant}} = 0.7$) and Middle Chinese ($\lambda_{\text{mc}} = 1.0$), each masked to examples with labels. Cantonese and Middle Chinese are auxiliary; their effect is measured by ablation (§4.4).
   - $z_{\text{sem}} \in \mathbb{R}^{B \times 256}$ feeds a semantic-component classifier over Make Me a Hanzi semantic components with at least 5 training examples ($\lambda_{\text{sem}} = 0.3$, masked to examples with `mmah_semantic`).
   - The **indexing radical** (214-way, from `kRSUnicode`, $\lambda_{\text{rad}} = 0.5$) and total strokes (`SmoothL1Loss`, $\lambda_{\text{stroke}} = 0.05$, masked where missing) are predicted from the mean of all 256 tokens, not from $z_{\text{sem}}$: the indexing radical is a dictionary convention, not necessarily the semantic component (錦 is indexed under 金, which is its phonetic).
   - **Occupancy loss** ($\lambda_{\text{slot}} = 0.1$): binary cross-entropy between $W_{\text{sem}} + W_{\text{phon}}$ and the `16×16` ink occupancy $m_{\text{ink}}$ of $\mathbb{I}[\phi > 0]$. It only constrains the *sum* of the two foreground slots, so it cannot by itself make them identify roles.
   - **Localisation loss** ($\lambda_{\text{loc}} = 0.2$, training split only). Require agreement on the direct components and their sides between the role annotation (§6.2) and the Make Me a Hanzi decomposition. The first index of each stroke's match path selects its direct child. Fill the corresponding stroke outlines in the em box, mapping source coordinates $(x,y)$ to $(8,8) + (112/1024)(x,900-y)$ in the 128² frame. Downsample the two masks to 16² for binary cross-entropy against $W_{\text{sem}}$ and $W_{\text{phon}}$. The source uses a different typeface, so this is coarse supervision.
   - `tools.build_localisation_targets` saves training annotations in `loc_targets.npz` and evaluation annotations in separate `loc_targets_<split>.npz` files. Each contains `codepoints`, `targets` of shape `(N,2,16,16)` in semantic, phonetic order, a boolean `mask` of shape `(N,2)` and `split_sha256` for the character table. Missing annotations never remove an example from the reading task. For a structured slot reader with localisation enabled, report held-out binary cross-entropy and support per role where a matching evaluation file exists. These diagnostics do not enter model selection.
4. **Optimisation (`tools/train_reader.py`)**:
   - Training augmentation uses `F.affine_grid` and `F.grid_sample` on batches. Draw random translations of up to six pixels per axis, isotropic scale in `[0.93, 1.05]` and SDF threshold jitter of up to 0.04. Apply the same spatial transform to the role targets. Pad the SDF with −1 and the role targets with zero. Keep ordering and augmentation draws independent of model initialisation and dropout.
   - Optional component scaling (`--component-scale-px`, default 0, range 0–16 per axis) approximates changes in component proportions without using structural annotations. One value sets both limits. Two values specify horizontal and vertical limits in that order. On each axis independently, keep the midpoint fixed with probability ½ or move it by a uniform offset within that axis's limit in pixels. Stretch the two halves linearly with fixed outer edges. For an affine sampling coordinate $v$ in $[-1,1]$ and normalised offset $d$ (pixels divided by 64), sample at $(v-d)/(1+d)$ for $v<d$ and $(v-d)/(1-d)$ otherwise. Keep out-of-bounds coordinates unchanged. Compose the grids before interpolation and use the same normalised offsets for any role masks. Draw offsets after the original augmentation parameters. Generate one view per training glyph per epoch, retaining the batch count. Validation and test glyphs receive no augmentation.
   - Optional whole-glyph compression (`--glyph-squeeze`, off by default) retains a uniformly sampled fraction $w$ between 0.60 and 0.90 of the width, with height unchanged, on 25% of training views. The fixed horizontal anchor is $x=116$ with probability 0.8 and $x=12$ otherwise, in pixel-edge coordinates on the 128-pixel canvas. Draw independently after the other augmentation parameters. In forward order, warp component proportions, compress the whole glyph and then apply the global affine transform. For inverse sampling, transform the affine grid coordinate $v_x$ to $a+(v_x-a)/w$ with $a=(x-64)/64$ before applying the inverse component warp. Use the same grid mapping for role masks and interpolate each tensor once. Labels are unchanged.
   - Optimiser: `AdamW(lr=6e-4, betas=(0.9, 0.99), weight_decay=5e-2, fused=True)`, batch size `256`, `60` epochs by default or `160` for the selected model, linear warmup `2` epochs + cosine decay to `1e-5`, gradient clip `1.0`, `bfloat16` autocast, `channels_last`.
   - The optional `--max-temperature` bounds each head's cosine scale (default 50, minimum 10). The optional `--ema-decay` averages weights once per optimiser step. Zero disables averaging. Initialise the average after the first step and update it with the specified fraction of the old average and the remaining fraction of the new weights. At validation and inference use the averaged `model_state`. Resume the optimiser with `online_model_state` and restore the average separately.
   - Save `best_val_in.pt` by highest primary Mandarin top-five on `val_in` and `latest.pt` by training progress. A Cantonese-only or Middle Chinese-only run ranks its own epochs by any-attested top-five on `val_in` and cannot enter Mandarin selection. Include configuration, inventories, supervision, active loss weights, seed, split hash and validation metrics. The validation comparison (§4.4) can enter both checkpoints under distinct names. Fit each memory to its own parent.
   - Budget on the RTX 3060 is about 0.5–1.5 h and 5 GB peak reserved VRAM (§1.3). Use the 50-step profile for each configuration.

<a id="flow-generator"></a>

### 4.3 `128×128` SDF rectified flow-matching generator (`sdmd/model/flow_unet.py`)
The original `SDFRectifiedFlowUNet` (`v2`) has 12,991,684 parameters with the frozen G0 inventories. The same architecture serves **Regime B** (end-to-end unconditional or phonology-conditioned generation) and **Regime A** (IDS rough-paste typographic refinement). Each mode trains its own weights. See the [run guide](./development-environment.md#7-training-and-sampling-the-flow-generator).
1. **3-channel input interface**:
   - Input tensor shape: `(B, 3, 128, 128)` consisting of `[x_t, layout_sdf, layout_mask]`.
   - `layout_mask` is a per-pixel map: `+1` where a layout is given, `-1` where the model is free.
   - In **Regime B** (no structural paste prior): `layout_sdf = 0`, `layout_mask = -1` everywhere.
   - In the **Regime A pilot** (layout refinement): `layout_sdf = naive_paste_sdf`, `layout_mask = +1` everywhere (dropped to Regime B values 15% of the time for layout CFG).
   - In **stage A2** (later): `layout_mask = +1` on the phonetic component's box and `-1` on the semantic side, so the model invents that component; this needs training with random box masks.
2. **U-Net backbone**:
   - **Pixel-unshuffle stem**: `PixelUnshuffle(2)` maps `(B, 3, 128, 128) → (B, 12, 64, 64)`, followed by `Conv3x3(12 → 64)`. No convolution runs at full `128×128` resolution, cutting compute and activation memory roughly fourfold versus a full-resolution first level (`PixelUnshuffle` is a lossless rearrangement, so no input information is discarded; the first convolution then sees `2×2` blocks as channels).
   - Resolutions: `64 → 32 → 16 → 8` with channel widths `(64, 128, 256, 256)`; 2 ResBlocks per encoder level and 2 per decoder level with skip concatenation (`GroupNorm(32)` + `SiLU` + `Conv3x3` + AdaLN-Zero modulation); `2×` downsample/upsample with `3×3` conv.
   - At `16×16` and `8×8` the encoder saves its skip, attends over spatial positions and then attends to the conditioning tokens (4 heads of width 64, `F.scaled_dot_product_attention`). Each decoder level projects the concatenated features and skip back to the level width with a `1×1` convolution before its two residual blocks.
   - The residual gates, attention output projections and stem weights on the two layout channels start at zero. For a fixed noisy field the initial output is identical across all conditions. The time embedding uses the Fourier basis at `1000 t` to span several periods over the unit interval.
   - **Pixel-shuffle head**: `Conv3x3(64 → 4)` + `PixelShuffle(2)` → velocity `(B, 1, 128, 128)`.
3. **Conditioning & classifier-free guidance (CFG)**:
   - Conditioning tokens:
     - Global AdaLN-Zero vector: $c = \operatorname{MLP}(e_{\text{time}}(t)) + e_{\text{phon}} + e_{\text{rad}} \in \mathbb{R}^{B \times 256}$, where $e_{\text{time}}(t) \in \mathbb{R}^{256}$ is a sinusoidal Fourier embedding and the MLP is `Linear(256, 1024)` + SiLU + `Linear(1024, 256)`. Every condition has width 256, so no extra projection is needed; each ResBlock maps $c$ to its own scale, shift and gate with a zero-initialised linear layer.
     - Cross-attention context sequence `(B, 3, 256)`: `[proj_time(t), e_phon, e_rad]`, allowing `16×16` and `8×8` spatial blocks to route the radical embedding and the syllable embedding to different 2D regions; `proj_time` is a `Linear(256, 256)` on $e_{\text{time}}(t)$.
   - $e_{\text{phon}} \in \mathbb{R}^{256}$ comes from the generator's **own** `SyllableInventoryEmbedder` (§4.1): the same feature schema as the reader but separate parameters, never initialised from, shared with or trained through the reader. It embeds the primary Mandarin syllable (plus the Middle Chinese embedding when available), with whole-residual drop `p = 0.3`, and a learned null embedding $e_{\emptyset,\text{phon}}$ when dropped. Syllables in `heldout_syllables_mandarin.txt` (§2.4) are always replaced by the null condition during training.
   - $e_{\text{rad}}$ embeds the Unihan indexing radical (215 entries including a null index). It usually, but not always, coincides with the semantic component, so requested radicals are evaluated separately (§5.4).
   - Condition dropout during training: independently drop phonology (`p = 0.20`) and radical (`p = 0.20`), plus simultaneous drop of both (`p = 0.10`) so unconditional, phonology-only, radical-only, and joint generation are all calibrated.
   - Average the available Middle Chinese embeddings for a character and add the mean to its Mandarin embedding. A missing or withheld primary Mandarin reading suppresses the entire phonological condition during training. At sampling time `--pinyin` uses features alone for every query, including held-out syllables and gaps (§5.4). The learned radical null has index 214.
4. **Rectified flow objective**:
   - Sample $x_0 \sim \mathcal{N}(0, I)$, target SDF $x_1 = \phi \in [-1, +1]^{1 \times 128 \times 128}$.
   - Sample timestep $t = \sigma(u)$ with $u \sim \mathcal{N}(0, 1)$ (logit-normal schedule).
   - Interpolate $x_t = (1 - t) x_0 + t x_1$, target velocity $v^* = x_1 - x_0$.
   - **Default loss**: plain mean squared error $\mathcal{L}_{\text{flow}} = \mathbb{E}_{t, x_0, x_1}\big[\operatorname{mean}_{y,x}\,(v_\theta(x_t, t, c)_{y,x} - v^*_{y,x})^2\big]$, whose minimiser is the conditional mean velocity that rectified flow requires.
   - **Weighted ablation only** (`--loss boundary_weighted`): $w(y, x) = 1 + 2\,\mathbb{I}(|x_1(y, x)| < 0.95)$, normalised per sample. Because the weights depend on the unknown target, the per-pixel minimiser becomes $\mathbb{E}[a_i u_i \mid x_t, t, c] / \mathbb{E}[a_i \mid x_t, t, c]$ (with $a_i = w_i / \sum_j w_j$, $u = x_1 - x_0$) rather than the conditional mean, which biases the ODE. The band also covers everything within 7.6 px of an outline, nearly all ink in dense glyphs. Compare against the default on the same budget before adopting it.
5. **Optimisation & sampling (`tools/train_flow.py`, `sdmd/model/flow_sampler.py`)**:
   - The refiner uses only annotated `train` pairs (§6.5). Both end-to-end modes use all 18,063 G0 `train` glyphs, including incompletely labelled rows. All modes use the original unaugmented SDF targets. The checkpoint records the ordered population and input hashes. No generator output or parameter may train the evaluated reader.
   - `AdamW(lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-2, fused=True)`, batch size `64`, `bfloat16` autocast, `channels_last`, linear warmup `2,000` steps then constant LR, EMA decay `0.9995`. Training length is specified in optimiser steps rather than epochs:
     - **Layout pilot** up to `30,000` steps after preparing the annotated pairs and the role diagnostic.
     - **Optional unconditional pilot** of `20,000` steps (about 71 passes over the training glyphs with batch 64).
     - **Optional full run** of `120,000` steps (about 425 passes), resumable from `latest.pt`. The target counts all optimiser steps, including any already completed.
   - If `--profile-steps` reports peak reserved VRAM above 10 GB, enable `--grad-checkpoint` on the `64×64` level or use `--batch-size 32 --grad-accum 2`.
   - **Sampling**: `32`-step Heun (2nd-order Runge–Kutta) ODE integration from $t = 0 \to 1$ with CFG scale $\gamma \in [1.0, 4.0]$:
     $$v_{\text{cfg}}(x_t, t, c) = v_\theta(x_t, t, \emptyset) + \gamma\,\big(v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset)\big)$$
   - **Morphing**: Given two noise seeds $x_0^{(A)}, x_0^{(B)}$ (or ODE-inverted latents of real characters `A` and `B` obtained by integrating $t = 1 \to 0$ with $c = \emptyset$), interpolate via spherical linear interpolation $\operatorname{slerp}(x_0^{(A)}, x_0^{(B)}, \lambda)$ for $\lambda \in [0, 1]$, decode through the forward ODE, and render either vectorised SVG frames or animated GIF/WebM.
   - **Inversion check** before interpreting any morph of real characters. Draw 64 glyphs without repeating a variant cluster from `val_in`, `val_ood` and `val_untagged`, excluding clusters in the checkpoint's training population. Integrate backwards and then forwards unconditionally. Report SDF MSE, ink IoU at the zero contour and changes in enclosed-space count on the 128² grid. This measures numerical reconstruction, independently of sample quality.

#### Script and stroke conditioning

For the Regime B experiments, `unconditional` means generation without a layout, pronunciation or radical prompt. Both `v2_1` and `v2_2` use widths 96, 160, 256 and 256, two convolutions per residual block and symmetric attention with a feed-forward residual in each direction. The v2.1 script-conditioned model has 19,506,884 parameters. It attends at 16² and 8². Version 2.2 adds two 32² attention blocks of 206,560 parameters each and a 33×256 stroke table for a total of 19,928,452 parameters with both conditions enabled.

At each of the six v2.2 attention sites, add row-major 2D sinusoidal positions to normalised tokens before projecting the queries and keys. Project values from the normalised tokens alone. Use five heads of dimension 32 at 32² and four of dimension 64 at 16² and 8². The attention and feed-forward output projections start at zero. With activation checkpointing, recompute the 64² and 32² levels and the two 32² attention blocks during backward.

The script token is Traditional-valid, Simplified-only or null. The stroke token maps counts 1–31 to indices 0–30, all counts ≥32 to index 31, and missing or invalid counts to index 32. Keep every training glyph. Store the training histogram including null and the non-null Traditional histogram with the checkpoint. Add each enabled embedding to the global conditioning vector and, for models with cross-attention, append it to the context. When both are enabled, drop both with probability 0.10 and independently drop script with probability 0.10 and strokes with probability 0.15. Single-condition dropout is 0.15 for script or 0.20 for strokes. Guidance uses the joint null as its baseline.

The 40k experiment uses the same unweighted loss as the baseline. Sample 25% of times uniformly from [0.75, 1] and the remainder from the logit-normal distribution. After the 2,000-step warmup, anneal the learning rate to 0.00001 by cosine decay. Warm up the moving average with decay capped at 0.9995. Draw stroke targets on a private CPU random stream seeded by `(seed ^ 0x5354524B) & 0xFFFFFFFF`. The separate Gaussian stream retains the original seed. Compare the recorded noise hashes on the same host and PyTorch build.

### 4.4 Reading evaluation and baselines (`sdmd/eval/`, `tools/eval_baselines.py`, `tools/eval_reader.py`)
- **Metrics**, per split and variety: primary-reading top-1 and top-5; any-attested top-1 and top-5; set recall@5 (fraction of a character's attested readings in its top 5); initial, rime and tone top-1; indexing-radical and semantic-component accuracy; expected calibration error; and risk–coverage curves (accuracy against the fraction retained when thresholding on top-5 mass or rime entropy).
- **Baselines**, on the same frozen splits: (a) constant marginal; (b) family retrieval: rank readings by frequency among the other training clusters with the same `family_key`, falling back to the marginal (it uses information an image-only reader must infer, and gave 38.3% top-1 and 69.0% top-5 tonal Mandarin syllables in a leave-one-cluster-out diagnostic); (c) glyph nearest neighbour: transfer readings from the most similar training glyphs by shift-robust ink IoU at `64²`; (d) the pooled CNN with the same structured heads.
- **Phonetic copy** (`phonetic_copy`). Where an annotated phonetic has attested training readings, rank them by training frequency, breaking ties by inventory index. Abstain elsewhere. Report coverage and compare on the same supported rows. This and family retrieval have privileged information. Keep this partial baseline out of model selection.
- **Ranking conventions.** For family retrieval, each training variant cluster contributes at most one vote per attested syllable. For the visual baseline, take a majority ink mask over each 2×2 block. Search all labelled training glyphs by maximum IoU over shifts of up to two 64² cells per axis with zero padding. Transfer the readings of the nearest glyph, breaking equal IoU by ascending codepoint. Rank its readings and the phonetic character’s readings by global training frequency. Use inventory order for tied counts. A prediction with fewer than five supported syllables receives no additional guesses. Report phonetic-copy coverage as a fraction of labelled rows for that variety and leave accuracy unmeasured at zero support.
- The `咼` demonstration is descriptive. Always offering `uo` and `ua` already covers 24 of its 26 rows.

#### Matched comparisons

| Model key | `--model` | `--supervision` | `--languages` |
| --- | --- | --- | --- |
| `pooled` | `pooled` | `reading-only` | `mandarin` |
| `slot-reading` | `slot` | `reading-only` | `mandarin` |
| `slot-structured` (disabled, §4.2) | `slot` | `structured` | `mandarin` |

Keep data order, training examples, augmentation draws, backbone, syllable head, set loss, seed and optimisation budget matched. The first contrast changes spatial processing, including the Transformer. The second would change structural supervision, but the structured reader is disabled until its role targets match the glyphs (§4.2), so the minimum comparison has two readers. Use the same role interventions for the selected reader and the original comparison readers. The selected reader’s exact pooled parent provides a control if the effect of retrieval is of interest.

For the [language comparison](./mandarin-reader.md#what-other-supervision-changed), train each variety separately and all three together. Compare each joint head with its monolingual counterpart on the same labelled glyphs. The Mandarin plus Cantonese pair alone remains unmeasured. For the regularised Mandarin comparison, hold the projection, weight averaging and cosine scale cap fixed between primary-set and membership losses. Comparing either with the original set loss changes several factors together. Report missing outcomes as unmeasured.

#### Exemplar-augmented readout

[`tools.fit_exemplar_readout`](../tools/fit_exemplar_readout.py) wraps a fixed reader in [`ExemplarAugmentedReader`](../sdmd/model/exemplar_reader.py). The selected Mandarin configuration uses 16,226 labelled training glyphs, 14,130 variant clusters and 1,540 syllables. The table gives the fitted values from the selected checkpoint, `exemplar-s2-latest`.

**Build the memory.** In evaluation mode, pass each labelled training glyph through the base reader once without augmentation. Within each variant cluster $c$, average the unit vectors obtained from $z_{\text{phon}}$ and normalise the result to obtain $u_c$. For glyph $i$, let $U_i$ be uniform over its distinct attested readings and $D_i$ put all mass on its primary reading. Use $D_i=U_i$ if it lacks a primary. Average the glyph distributions within each cluster with equal weights.

$$q_c = \frac{1}{|c|}\sum_{i\in c}\big[(1-\beta)D_i+\beta U_i\big]$$

Only labelled members enter these averages. Store the centroids and distributions as fixed buffers of shape `[14130,256]` and `[14130,1540]`.

**Predict.** Let $\ell(x)$ be the base classifier logits from §4.1, $s_c=\cos(z_{\text{phon}}(x),u_c)$ and $N_k$ the $k$ clusters with highest similarity. The memory scale $\lambda$ multiplies cosine similarity, whereas the head temperature $T$ divides logits.

$$P_{\text{head}}=\operatorname{softmax}(\ell(x)/T),\qquad
P_{\text{mem}}=\sum_{c\in N_k}\frac{\exp(\lambda s_c)}{\sum_{j\in N_k}\exp(\lambda s_j)}q_c$$

$$\alpha=\alpha_{\min}+(\alpha_{\max}-\alpha_{\min})\,\sigma\!\left(a\left(\max_c s_c-b\right)\right),\qquad
P=(1-\alpha)P_{\text{head}}+\alpha P_{\text{mem}}$$

Here $\sigma$ is the logistic function. The wrapper renormalises $P$ and returns its log, flooring probabilities at $10^{-30}$ before the logarithm, in `ReaderOutput.logits["mandarin"]`. Other fields pass through unchanged. The mixture is defined over the stored inventory only.

| Quantity | Field in `fitted_hyperparameters` | Selected value |
| --- | --- | ---: |
| Neighbours $k$ | `top_k` | 50 |
| Uniform share $\beta$ | `beta` | 0.75 |
| Memory scale $\lambda$ | `mem_temperature` | 12 |
| Head temperature $T$ | `head_temperature` | 2.47225 |
| Gate slope $a$ | `gate_slope` | 5 |
| Gate midpoint $b$ | `gate_threshold` | 0.707265 |
| Weight limits | `alpha_min`, `alpha_max` | 0, 1 |

**Fit on training rows only.** A leave-one-cluster-out search excludes the query's own variant cluster. A leave-one-family-out search also excludes all clusters sharing a real family key or any family tag with that cluster. These exclusions apply to retrieval. The base network has already learnt on the training glyphs.

1. On primary-labelled queries with another training cluster in their annotated family, maximise primary top-five hits in the first search, breaking ties by lower primary negative log likelihood. Search $k$ in {5, 10, 20, 50, 128}, $\lambda$ in {12, 18, 25, 35, 50} and $\beta$ in {0.15, 0.30, 0.50, 0.75, 1}.
2. On queries with both a relative and an unrelated cluster available, set $b$ halfway between the median best similarities of the two searches. Fit $a$ by binary cross-entropy to distinguish the searches and clamp it to [5, 40].
3. On the first step's queries, match the mean entropy of the softened classifier to that of the leave-one-cluster-out memory by searching $T$ in [1, 10].

The fit uses training family metadata to construct these comparisons. Neither validation nor test glyphs enter the fit. At inference, `forward(sdf)` uses only the image and the stored checkpoint. Curation thresholds are a separate validation decision (§5.3).

**Other varieties.** Each fit augments one head and preserves the other heads of a joint reader. Cantonese and Middle Chinese have no designated primary. For either, fix $\beta=1$, use all labelled queries with family support for the search and maximise any-attested top-five, breaking ties by lower set negative log likelihood. A candidate with zero vote mass cannot count as a hit. Report primary accuracy as unmeasured. Use `--diagnostic-only` when comparing models without a Mandarin head.

#### Selection and final evaluation

1. `tools.eval_baselines` and `tools.eval_reader` default to validation. For the curation decision pass only `val_in` and `val_ood` primary Mandarin top-5 values to `sdmd.eval.selection.select_reader`. Both mappings must contain the same model keys, including `marginal`, `family`, `neighbour` and `pooled`. Exclude test scores, demonstration items and human responses from selection.
2. Require a strict gain over marginal and glyph neighbour on each validation split and over family retrieval on `val_in`. Every candidate other than `pooled` must also beat `pooled` on `val_in`. Choose by highest `val_in`, then highest `val_ood`, then ascending model key. Missing required scores cannot substantiate a gain. If none qualifies, revisit the reader on validation data and leave the tests closed.
3. Use [`tools.freeze_reader`](../tools/freeze_reader.py) to check the validation report hash, reproduce the selection, verify the split and every checkpoint and save the report with its readability cutoff (§5.3). The [run guide](./development-environment.md#freezing-and-evaluating-a-reader) describes the frozen manifest and final command.
4. Only an explicit final evaluation with that manifest may score `test_in`, `test_ood`, `test_untagged` and supported `test_strict`. Report all locked comparisons in one pass, including negative results. Never reselect on test performance. If a later experiment uses these results for design, reserve fresh confirmation data or mark it exploratory.

#### Phonetic family diagnostic

`tools.probe_families` uses tagged training and validation glyphs, including those without Mandarin labels. Check all candidate tags across the unseen-family boundary and score the primary key. Compare the two frozen reading-only pooled readers with the same architecture at random initialisation and a 32² area-averaged ink mask. Inspect the vector passed to the reading head and 2×2 spatial averages before downsampling and after the final projection. Use cosine similarity. For a variant cluster, average the unit vectors of its glyphs and normalise again.

- **Unseen families**. For each `val_ood` cluster, rank the other clusters in that split. Report retrieval of a relative at ranks one and five, family means and chance given the number of relatives. Exclude queries without relatives from accuracy. No family labels enter the feature extraction or ranking.
- **Component roles**. Within `val_ood`, keep pictophonetic annotations whose phonetic agrees with the primary key. When the eligible variants agree on both components, take the lowest codepoint. Compare every same-phonetic, different-semantic relative against every same-semantic, different-phonetic alternative. Average wins per query (ties count half), then across queries and separately across families. As a privileged control on labelled glyphs, concatenate unit vectors of the attested sets at each of the four Mandarin levels in §4.1. Compare this cue alone, ink alone and their equally weighted cosine similarities. Positions and component sizes are uncontrolled. This observation cannot establish role sensitivity under the interventions below.
- **Familiar families**. On `val_in`, rank all training keys by nearest training cluster and by normalised family centroid. Fit linear and one-hidden-layer classifiers on the frozen global vectors, giving each training cluster equal total weight. Report glyph and family-macro top-one and top-five hits, averaging variants within cluster before computing family means. For single-reading homophones with different family keys, compare the true image with predictions exchanged across those keys. The optional `--adapt` control updates an independent copy of the set-loss reader's final stage and projection with family supervision. Only the diagnostic uses these classifiers. No family score enters reader selection.

#### Balanced role swaps

- Before seeing predictions, build matched triples of pastes with verified roles. Keep the operator, boxes and unchanged component fixed. Replace just the phonetic or just the semantic with a training-supported alternative in the same role and position. Match the two interventions on changed ink (mask XOR area) and component area. Fix tolerances on development examples and record them, all exclusions and residual differences. Keep separate results by familiarity (§6.3) and source. Use matched left- and right-phonetic counts where possible. Do not manufacture support by duplicating rare cases.
- For base, phonetic-swap and semantic-swap distributions `P`, `Pp` and `Ps`, compute `D = JS(P,Pp) − JS(P,Ps)` in nats. `sdmd.eval.role_swap.role_swap_metrics` takes the three Mandarin logit matrices and the original phonetic side (0 left, 1 right). Report counts, mean D and win fraction (positive D wins, ties count half) for each side, the observed mix and an equal-weight average of the sides. Always-left and always-right rules score their respective prevalences in the observed mix and 50% when balanced. Where the replacement has training readings, also report the change in mass assigned to those readings and coverage.
- Use the support audit to designate the primary intervention set before scoring. The pilot requires ten distinct original phonetics per side for interpretation. This is a provisional safeguard against drawing conclusions from a few repeated components. It does not establish statistical power. Resample whole phonetic groups within side for paired 95% bootstrap intervals. Require the lower bound for mean D to exceed zero on **each** side and the balanced win fraction to exceed 50%. Missing or sparse orientations give an inconclusive test. Until a reader passes, label its maps diagnostic. Passing establishes sensitivity on these interventions. Only reading-only runs address emergence without structural labels.

---

## 5. Curation, coinage and optional human evaluation (`sdmd/curation/`)

Score the visible output of each stage by re-rendering its SVG (§3.3 then §3.1 steps 4–5 on the rasterised path). Retain the raw sample separately for diagnosing conversion losses. The reader is always a frozen checkpoint trained on the `train` split (§§4.1–4.2) with its fitted readout (§4.4). It shares no parameters with the generator.

### 5.1 Novelty (`sdmd/curation/novelty.py`)
- **Reference corpus.** State the versions and coverage of the search, starting with the 29,868 Unicode 13.0 ideographs of §2.5 in `SourceHanSansTC-Regular`. Record training-set absence, reference matches, structural matches where assessable and unresolved cases separately. Say “no match found in the searched resources”. An unrecognised variant or missing decomposition leaves uncertainty.
- **Visual novelty**: robust IoU between `64×64` ink masks, taken as the maximum over shifts of up to ±2 px and over 1 px dilation or erosion of the candidate (small alignment and weight changes). `max_iou` and `nearest_codepoint` are computed against every reference glyph on the GPU.
- **Threshold**: reject a candidate whose `max_iou` exceeds the 99th percentile of robust nearest-neighbour IoU between distinct real characters that are not in the same variant cluster, computed once from the cache.
- **Structural novelty (Regime A)**: canonicalised IDS (§6.1) compared with the corpus at decomposition depths 1–3; a new combination must not match any reference character at any depth.
- **Deduplication**: within a generated set, keep one candidate from any pair whose robust IoU exceeds the same threshold.
- Visual similarity is kept separate from sound similarity: no reading-based embedding is used for novelty, so a new character may share a phonetic with an existing one.

### 5.2 Well-formedness (`sdmd/curation/filter.py`)
- Ink fraction and connected-component count must lie within the 0.5th–99.5th percentile range of real glyphs recorded by the round-trip report (§3.4); fixed hand-set bounds would reject real characters (a real `一` has 5.6% ink at `128²`).
- Micro-specks (components under 4 px² at `128²`) are pruned before vectorisation; candidates with more than 2 specks are rejected.

#### Contour diagnostics

Count horizontal and vertical transitions between ink and background in the 128² re-rendering. Group by perimeter, with low complexity up to 1,050 edges, medium up to 1,350 and long tail above 1,350. Record the requested stroke count separately. Compute central differences at interior pixels in the normalised SDF. For the raw field, measure the mean gradient magnitude and the fraction below 0.035 where the absolute field is below 0.20. For the re-rendered field the corresponding limits are 0.045 and 0.25. Calibrate both fractions against the 99th percentiles of cached real glyphs within each band. A sample passes this diagnostic when both fractions are within their limits. Report missing measurements as unmeasured. Neither perimeter nor coherence excludes a sample from the galleries.

The requested stroke bands (1–11, 12–16 and 17+) and observed perimeter bands have separate denominators. Compare the mean perimeter within each requested band to check whether the model responds to the prompt. A gradient check can miss a sharply drawn tangle of strokes. Inspect matched glyphs when judging legibility.

The optional orientation search compares two scales of local unsigned gradient histograms and pooled ink density with weights 0.45, 0.25 and 0.30. It takes the highest cosine across shifts of −3, 0 or 3 pixels on each axis. It supplies a second visual neighbour for inspection. The robust IoU in §5.1 still determines visual novelty.

### 5.3 Readability and galleries
- From the frozen reader: normalised rime entropy $\tilde{H}_{\text{rime}} = H(P(\text{rime} \mid \hat{\phi})) / \log |\mathcal{R}|$ with $P(\text{rime} = r \mid \hat{\phi}) = \sum_{s : \text{rime}(s)=r} P(s \mid \hat{\phi})$, and top-5 syllable mass.
- Choose the point with the highest coverage on the selected reader’s recorded Mandarin `val_in` top-five mass curve that meets the prespecified any-attested top-five accuracy. The stored curve has at most 101 points and keeps tied scores together. Recover integer counts from the stored proportions before comparing accuracy with the target. Retain glyphs whose top-five probability mass is at least the recorded cutoff. If the target is unattainable, record a disabled filter and null cutoff. Rime entropy remains diagnostic.
- Report coverage and accuracy at the frozen cutoff separately from the full comparison. Denominators are the labelled glyphs for coverage and the retained labelled glyphs for accuracy. Report a null fraction when its denominator is zero. The target is a validation criterion. It does not guarantee accuracy on a new family or an invented glyph.
- The *inventive* gallery passes the novelty and shape filters. Its *readable* subset also passes the confidence filter. Mark the latter as model-selected. Report both separately and preserve unfiltered examples.

### 5.4 Phonology-conditioned coinage (`tools/hallucinate.py --mode gap`)
- **Query types** (from §2.4): (1) attested syllables; (2) attested syllables held out from conditioning; (3) gap-list entries (`tonal` or `segmental`). Each query also names a radical, e.g. `--pinyin duang1 --radical 167`.
- **Generation**: compute $e(s^*)$ from features with $E_{\text{syll}} = 0$, sample $K = 32$ candidates at CFG $\gamma = 2.5$, and apply §5.1–5.2.
- **Scoring**: build a candidate set of the query and matched foils from the inventory: 3 with the same rime and a different initial, 3 with the same initial and a different rime, and every attested tone of the same segments. For `duāng`, for example: `guāng`, `huáng`, `zhuāng`, `duān`, `dāng`, …. Use the frozen classifier’s `score_candidates` (§4.1) for the query and all foils. Report this separately from the inventory-only mixture (§4.4). A candidate succeeds if the query ranks first; report the distribution of the query's rank by query type. Rime agreement alone is not success.
- **Radical.** Use top-5 indexing radicals and report semantic-component scores separately, only where the corresponding heads were trained. If absent, record unmeasured. An untrained head cannot verify a request.

### 5.5 Dictionary cards (`sdmd/curation/cards.py`)
Label each invention and reading as hypothetical. Show its SVG, nearest reference glyph with `max_iou`, search scope, provenance ID and independent top-three lists for trained varieties only. Label Middle Chinese a historical analogue. Include attention overlays only for slot readers, marked diagnostic until §4.4 passes. Omit unavailable heads.

### 5.6 Evaluation with or without responses (`sdmd/curation/review.py`)

**Default evaluation requires no participants.** For a fixed draw budget per method, log the seed, checkpoint, split, query or pair, raw output, refinement, final SVG and each rejection reason. Compare pastes and refinements on the same inputs. Report the number attempted, renderable, reference-distinct, structurally screened where possible, deduplicated, within shape bounds and selected by confidence, each as counts and fractions of all draws. Include a seeded random sample and failures. Track duplicate and unresolved rates separately. Report held-out reconstruction (§6.5), reading prediction (§4.4) and query ranks (§5.4) on their respective tasks. Neither the selecting reader's confidence nor a filter survival rate measures human acceptance.

**Optional blinded review** (`tools/build_review_batch.py`). Use an offline form with a hidden key, shuffled order and CSV export. A small block can sample rare real glyphs, independently prepared pseudocharacters, malformed controls matched for ink and complexity, naive pastes, refinements, unfiltered draws and selected samples. Keep development items separate. Counterbalance raw and refined versions across blocks so a reviewer does not see both versions of an item. Record unavailable strata and the actual sample sizes.

1. Ask separately about structural acceptability in the target tradition, typographic quality in the target style and prior familiarity. Use graded ratings with an unsure option. Documentary attestation is checked separately.
2. Collect an unaided reading with tone, optional alternatives and confidence, or an explicit abstention. Save free responses for the entire block before showing any suggested reading or matched foils. Record prompted choices separately. Skip naming for purely visual items.
3. Report ratings, unaided agreement, abstention, prompted choices and uncertainty separately by source and stage. Keep missing responses distinct from abstentions. With no responses, mark all behavioural measures unmeasured and continue. An individual inspection is descriptive. Population or distributional claims require multiple independent readers per item and evidence of reliability. See [tentative v3](./research-programme-v3.md) for the study design.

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
- **Exposure audit.** After split assignment, rerun `tools.select_pilot_pairs` with `--split-table`. Preserve the exclusion file. Classify every annotated held-out glyph by whether its canonical semantic and phonetic components appear in the same roles and positions among annotated `train` candidates (both, semantic only, phonetic only, neither). `pilot_summary.json` reports support and distinct phonetics by side. Count variants as glyphs for coverage and group them for uncertainty. Component occurrence elsewhere in a glyph is a separate exposure.
- **New combinations.** Use only pairs whose components each occur in training in the same role and position and never co-occur in the canonical reference decompositions. Prefer frequent semantic roles and use equal numbers per selected role. `--max-semantics 20 --per-semantic 5` gives at most 100 pairs. Record actual counts, distinct phonetics and orientation. The selection distribution should be preserved for yield. Draw a separate, orientation-balanced subset for the role diagnostic. If scarce, expand the candidate pool using `--max-semantics 32 --per-semantic 8` for up to 256 metadata pairs, without generating extra refined glyphs. Keep held-out real and invented interventions separate.

### 6.4 Naive compositor (`sdmd/ids/compositor.py`)
- Child boxes per `(operator, child index)` are the medians, over training decompositions, of each component's stroke bounding box (from Make Me a Hanzi graphics and matches, mapped to the em box). These boxes inherit the typeface mismatch described in §4.2, so check them against Source Han Sans before WP-7. Defaults where data are sparse: `⿰` left `[0.0, 0.42] × [0.0, 1.0]`, right `[0.40, 1.0] × [0.0, 1.0]`; `⿱` top `[0.0, 1.0] × [0.0, 0.45]`, bottom `[0.0, 1.0] × [0.43, 1.0]`.
- Render each component's binary mask on the `512²` canvas, crop it to its ink bounding box, resample it into the child box (area resampling), take the union of the masks, and compute the SDF of the composite once with §3.1 steps 4–5. SDF values are never warped or scaled directly: clamped background values would drift away from −1.

<a id="refiner-pairs"></a>

### 6.5 Refiner and evaluation (`tools/build_refiner_pairs.py`, `tools/train_flow.py --mode layout_refiner`)
- **Pair files** use NumPy `.npz` archives without pickled objects. Each file contains the character table's `split_sha256` (scalar Unicode string), unique non-empty `pair_ids` (Unicode vector of length `N`) and floating `layout_sdf` of shape `(N,1,128,128)` in `[-1,1]`. Training also requires an integer `codepoints` vector in the same order. The loader checks the split and the agreement of both roles with a renderable left–right decomposition (§6.2). It reads the true targets directly from the aligned glyph cache. Inference keeps the file order and works without target codepoints. The compositor and pair builder are still pending.
- Train on annotated `train` pairs only, using layout dropout of 15%. Use validation examples for development. Freeze the refiner, sampling settings, test triples and analysis before scoring `pilot_heldout`.
- **Existing compounds.** Compare paste and refinement against the true glyph on exactly the same cases. Primary analysis uses the both-familiar stratum. Give each variant cluster equal weight. Report paired changes in mask IoU and mean boundary displacement with 95% intervals resampling clusters. Report all other familiarity strata and exact topology differences as diagnostics (§3.4). Report failures in the denominator, assigning zero IoU for an unrenderable output.
- **New combinations.** Keep the same pair IDs across stages. Compare the paste and refinement by the automatic report (§5.6). Record matched role swaps separately (§4.4). For an invention there is no ground-truth glyph or unique reading.
- **Continuation.** A positive mean paired IoU gain, no increase in mean boundary displacement on renderable pairs or in render failure rate, and at least one distinct new refinement within the shape bounds justify a small unconditional pilot. Report uncertainty even when this engineering rule passes. Missing support or a failed comparison calls for diagnosis before scaling. A role-test failure limits claims about the reader. It does not invalidate a shape-only result. Require a passing role test on the chosen reader and usable validation calibration before spending compute on phonology-conditioned coinage. Each extension also needs a profiled cost estimate. No decision depends on elicitation.

### 6.6 Extensions after the pilot
- **Stage A2**: a known phonetic with an invented semantic-side component, using a per-pixel layout mask that fixes the phonetic side and leaves the semantic side free (§4.3); requires training with random box masks.
- **Stage A3**: two unfamiliar components (Regime B samples, assessed with the same tools).
- **IDS tree language model** (`sdmd/ids/tree_lm.py`, `tools/train_ids_lm.py`): a 4-layer causal Transformer (`d_model = 256`, `4` heads, ~3.5M parameters) over prefix-serialised trees with role tokens (`<bos> ⿰ [SEM] 氵 [PHON] ⿱ 艹 句 <eos>`), with stack-tracked arity masking so every sample is a complete tree, rejecting any tree that matches a canonicalised reference IDS. Consider only after the refinement and role checks pass and a wider range of layouts is needed.
