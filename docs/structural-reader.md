# Structural reader and ranking of generated glyphs

This page records the first v3 experiments on [constituents and acceptability](./research-programme-v3.md#a-visual-learning-and-orthographic-structure-h1h3). Two attempts to discover components without labels failed their gates. A supervised structural reader then passed its gate. It now ranks raw samples from the v2.2 flow generator by a requested component in a requested position. In two blind reviews by one reviewer, ranked glyphs met the request far more often than random draws. Ranking did not make the glyphs more convincing as characters. Commands are in [development environment §8](./development-environment.md#8-structural-reader-and-sample-ranking).

The G0 split, the G1 pronunciation reader and the v2.2 generator (step 40,000) stayed frozen throughout. No experiment on this page used the test splits.

## 1. Unsupervised parts

Neither attempt beat a fixed straight cut through the glyph. Both scored part labels against an evaluation-only ruler built from Make Me a Hanzi stroke groups, aligned to the Source Han Sans ink box. The ruler covers 393 `val_in` and 414 `val_ood` glyphs with at least two top-level components. Make Me a Hanzi data is used only at evaluation time.

| Experiment | Idea | Held-out FG-ARI / mBO | Fixed left–right halves | Gate |
| :--- | :--- | ---: | ---: | :--- |
| S5-1 | Eight slots with feature-reconstruction grouping on frozen DINOv2-B/14 features | 0.29 / 0.30 | 0.41 / 0.65 | Failed all three criteria |
| PL-1 | Glyph as the union of a few placed prototypes from a shared library of 1,024, trained by SDF reconstruction | 0.34 / 0.50 | 0.41 / 0.65 | Failed three of four criteria |

- **S5-1:** the slots tiled the glyph into stroke fragments, the background slot absorbed much of the ink, and all eight slots stayed active regardless of stroke count.
- **PL-1:** reached 0.67–0.70 ink IoU. Reusable prototypes for components such as 目, 貝, 日, 月, 女 and 山 recurred in the right places, including in held-out families. Frequent left-side radicals were split into fragments.
- **A later audit of PL-1:** grouping its fragments by ink connectivity raised held-out mBO to 0.77, still below a movable straight cut at 0.80.

The likely reason is that components are touching ink of one colour and texture. A grouping objective has no object boundary to find, and the dominant layout is already captured by straight cuts. The implementations remain for reproduction (`tools/train_dinosaur.py`, `tools/train_partlib.py`).

## 2. The structural reader

The reader is supervised structural recognition. Its only input is the rendered glyph. CHISE IDS supplies the training target and defines the questions that can be asked of the output. The reader never receives a character, a prompt, a layout, a crop, a reading or a component mask.

**Labels.** `tools.build_structural_data` joins the 16,535 Traditional G0 training glyphs to CHISE IDS. Each label is projected to its root operator and ordered direct children; a nested child stays as one serialised subtree. All distinct alternatives are kept, and the child vocabulary (3,644 strings) comes from training rows only. Validation uses one representative per variant cluster whose complete tuple never occurs in training. Two evaluation groups are disjoint:

- **F:** every child is familiar (support at least 5) in a new combination; 349 `val_in` and 146 `val_ood`.
- **P:** at least one familiar child beside a child unseen in training; 46 `val_in` and 254 `val_ood`. P is the main test.

**Model.** A ViT-S/14 reads the SDF converted to a 224 px image, and all its blocks are fine-tuned.
- **Layout:** the class token predicts the root, including an atomic layout.
- **Children:** one cross-attention block with 28 learned (operator, position) queries over position-encoded patch features feeds a shared child classifier.

Siblings are conditionally independent given the image and root, which makes partial descriptions exact:

| Query | Probability |
| :--- | :--- |
| Complete tree | `r(o) × Π_j q(o, j, c_j)` |
| Specified positions only, such as `⿰氵*` | `r(o) × Π_{j∈S} q(o, j, c_j)` |
| Layout only | `r(o)` |
| Child anywhere | `Σ_o r(o) × [1 − Π_j (1 − q(o, j, c))]` |

Here `r` is the root softmax and `q` the child softmax. A wildcard is marginalised and never scored. Code lives in `sdmd/structural_data.py`, `sdmd/model/structural_reader.py`, `sdmd/model/structural_loss.py` and `sdmd/eval/structural.py`.

## 3. Matched comparison and gate G-SR

Four arms crossed initialisation with supervision:
- **Initialisation:** DINOv2 or random weights.
- **Supervision:** "full" always trains on the complete tree; "mixed" samples the complete tree 50% of the time, root and one position 25%, root alone 12.5% and one child anywhere 12.5%.

Each arm trained for 24 epochs (6,216 updates at batch 64) with seed 20261212. Each took 24–29 minutes at 4.5 GB peak reserved memory. Checkpoints were chosen within arm by `0.6 P + 0.4 F` on validation.

| Arm | Initialisation | Supervision | Mean P | Mean F |
| :--- | :--- | :--- | ---: | ---: |
| A | DINOv2 | Full | 0.962 | 0.931 |
| B | DINOv2 | Mixed | 0.944 | 0.921 |
| C | Random | Full | 0.819 | 0.460 |
| D | Random | Mixed | 0.797 | 0.413 |

The pre-registered rule kept full supervision for both initialisations, and the comparison selected A (epoch 24). On `val_in` / `val_ood` it scored:

| Measure | `val_in` | `val_ood` |
| :--- | ---: | ---: |
| Layout accuracy | 0.973 | 0.960 |
| P | 0.978 | 0.945 |
| F | 0.951 | 0.911 |
| Pairwise wins of a P prompt on its own glyph | 1.000 | 0.996 |

The gate G-SR passed on both splits.

- **Baselines:** an image-free modal guess reached P 0.106, and copying the tuple of the nearest training glyph reached 0.814.
- **Paired bootstrap (95%):** pretraining gained 17.4 [7.1, 28.9] and 11.0 [7.0, 15.3] percentage points on P, and 45.0 and 49.3 on F. Mixed supervision gave no reliable gain with either initialisation.
- **Against half-glyph retrieval:** given the true layout, a nearest-neighbour search over the matching half of training glyphs placed components less accurately than the reader. The reader's figures are 0.923 against 0.834 on `val_in` and 0.665 against 0.604 on `val_ood`.
- **Localisation (a diagnostic only):** attention maps matched the ruler at FG-ARI / mBO 0.84–0.86 / 0.91–0.92, against 0.64–0.74 / 0.80–0.85 for the best movable straight cut. Erasing a requested component lowered its score more than erasing its sibling in 94–100% of cases.

These results come from one run per arm at a fixed budget. Single-component characters remain weak (atom recall 0.40–0.55).

## 4. Ranking generated glyphs

`tools.audit_structural_samples` ranks a pool of raw v2.2 samples with the selected reader, after verifying the gate, checkpoint and pool hashes.

**Prompts.** Eight prompts were frozen from training support before any sample was scored: the two most frequent children in each role, with a wildcard sibling (⿰氵*, ⿰木*, ⿰*鳥, ⿰*⻏, ⿱艹*, ⿱竹*, ⿱*心 and ⿱*土).

**Lists.** For each prompt the tool ranks every draw by the joint root-and-child log probability of its re-rendered SVG. It sets the top eight beside eight seeded random draws from the same pool and shuffles all 16 for blind review. Glyphs are shown from their smooth SVG outlines.

**Review form.** One reviewer answered three questions per slot, without seeing ranks or list membership:
- is the requested component in the stated place;
- is the glyph plausible as a character;
- does it look like a real character?

Counts are per slot, ranked against random, out of 64 each.

| Outcome | 256-draw pool | 4,096-draw pool |
| :--- | ---: | ---: |
| Requested component in place | 37 vs 0 | 61 vs 2 |
| Plausible (yes) | 9 vs 12 | 6 vs 5 |
| Plausible (yes or maybe) | 22 vs 21 | 20 vs 11 |
| Looks like a real character | 3 vs 6 | 6 vs 3 |
| Component in place, plausible or maybe, not recognised | 15 vs 0 | 14 vs 1 |

**Component in place.** Ranked glyphs beat random ones on every prompt in both pools (Fisher's exact test p < 10⁻¹⁴ overall).
- **The reader's confidence was informative:** in the first pool, glyphs scoring above −1 nats had the component in 35 of 36 cases, and those below in 2 of 92.
- **The weak prompts had a supply problem:** in the small pool, the right and bottom prompts lacked good candidates. With 4,096 draws, every prompt had seven or eight ranked matches.

**Plausibility.** Ranking by component did not raise the share of convincing characters. The 4,096-pool difference in "yes or maybe" (p ≈ 0.10) is not reliable.
- **Every definite yes was recognised:** all six ranked glyphs judged definitely plausible were recognised as real characters.
- **Unfamiliar candidates appear only with "maybe":** combining a correct component, at least possible plausibility and no recognition gives the joint count above.

**Recognition.** Every recognised glyph had passed the earlier automated novelty filter. Recognition may reflect copying or coincidental convergence. In one case the reader predicted ⿱天土 for a ranked ⿱*土 glyph that the reviewer identified as 𰉛 (U+3025B). That codepoint is absent from the generator's training codepoints and the reader's labels, so this agreement is coincidental, not copying.

**Stress tests on 187 clean real glyphs.**
- **Tile permutation:** permuting a 4×4 grid of tiles lowered every requested score by about 21 nats on average.
- **Central erasure:** a central 4 px strip changed scores little.

These results justify using the reader as a structural analyser and selector. They do not make it a quality signal. All human outcomes come from one reviewer, so agreement between reviewers is unmeasured.

## 5. Next questions

- **A quality and copy signal.** Distinguish plausible unfamiliar glyphs from malformed ones and from redraws, holding structural compliance fixed. A recognition check is needed because overlap with the nearest character alone is crude.
- **Weak late guidance.** Steer the flow sampler towards a requested structure on predicted clean endpoints, and compare it with the same noise unguided. This would replace large pools with targeted sampling.

Neither has been planned or run.
