# Architecture v2: hallucinating Chinese characters and plausible readings

For a complete account of the reader selected for the pilot, see [How the Mandarin reader works](./mandarin-reader.md). This document also describes the longer-term design for generation and other language varieties.

## 1. Design principles and two creative regimes

An authentic-feeling hallucinated Chinese character requires two properties simultaneously:
1. **Visual and structural grammaticality**: Crisp stroke geometry (terminations, hooks, optical weight balance, clean intersections) organised according to CJK 2D spatial composition.
2. **Phono-semantic grounding (形聲)**: Most Chinese characters are phono-semantic compounds in which a **semantic component (意符)** occupies a canonical structural slot whilst a **phonetic component (聲符)** licenses a narrow distribution over Sinitic syllables.

V2 asks whether a visual reader can use a familiar sound cue in a new combination and whether a generator can render that combination convincingly. We can measure performance on withheld real characters and the effect of altering one component without recruiting participants. Whether people recognise the same cue in an invention remains an open empirical question unless independent responses are available.

Two target regimes share the same phonological feature schema.

- **Regime A — Unattested structural coinage ("*xiesheng* / Xu Bing 天書 mode")**:
  Real (or subtly mutated) components combined into *unattested* Ideographic Description Sequence (IDS) trees (`⿰`, `⿱`, `⿸`, `⿺`, `⿴`, …) and typographically harmonised so components squash, stretch, and balance stroke weight natively.
- **Regime B — Continuous sub-component hallucination ("dreamed radical mode")**:
  End-to-end generative synthesis in signed distance field (SDF) space where even individual components can be newly dreamed pseudo-components obeying CJK stroke grammar.

Work proceeds from the most controlled setting to the least, so that it is clear where the phonological evidence runs out:

1. **A1**: a known phonetic and a known semantic component in a new combination, in familiar positions.
2. **A2**: a known phonetic with an invented semantic-side component.
3. **A3**: two unfamiliar components (full Regime B).

Regime B is also scored separately for inventive, well-formed shapes, even when readers disagree about the sound; otherwise a readability filter would discard exactly the unfamiliar components it is meant to produce.

---

## 2. System overview

```mermaid
flowchart LR
    subgraph Phonology["Pillar 1: Sinitic phonological feature schema"]
        MC["Middle Chinese (Qieyun)\n(initial, rounding, division, class, rime, tone)"]
        Mand["Mandarin · onset, rime and tone features"]
        Cant["Cantonese\n(Jyutping)"]
        SX["Sino-Xenic (future)"]
    end

    subgraph Gen["Pillar 2: glyph hallucination"]
        IDS["Regime A: role-annotated\ncomponent layouts"]
        Flow["128x128 clamped SDF\nrectified flow"]
        Vec["Zero-level contour\nSVG glyph"]
        IDS -.->|"naive paste"| Flow
        Flow --> Vec
    end

    subgraph Read["Pillar 3 · Mandarin reader selected for the pilot"]
        Enc["ConvNeXt and global average pooling"]
        Head["Learned syllable classifier"]
        Memory["Training exemplars"]
        Vote["Weighted vote of 50 neighbours"]
        Rank["Mix probabilities and rank syllables"]
        Enc --> Head --> Rank
        Enc --> Vote
        Vote -->|"votes and nearest similarity"| Rank
        Memory --> Vote
    end

    Phonology -.->|"optional conditioning"| Flow
    Mand -.->|"inventory and features"| Head
    Vec -->|"render outline as SDF"| Enc
```

The diagram shows the [flow generator](./development-environment.md#7-training-and-sampling-the-flow-generator) and the selected reader. Only inventories, feature definitions and indices are shared. Before curation, freeze the reader and its thresholds. The generator never shares trainable parameters with the reader. The reader's scores can guide curation. An independent test of the reader uses attested characters and controlled interventions. A separate test of the generator compares refinements with actual font glyphs.

---

## 3. Pillar 1: phonological feature schema and structured syllable scores

### 3.1 Middle Chinese and multi-variety supervision
Modern Mandarin mergers and palatalisations obscure regular *xiesheng* relationships (`工 gōng` vs `江 jiāng`; `各 gè` vs `客 kè` vs `洛 luò` vs `略 lüè`). Linking Unihan codepoints (`kSBGY`, `kMandarin`, `kHanyuPinyin`, `kCantonese`, all present in `data/Unihan/`) with the open Qieyun tables of `tshet-uinh-data` gives many characters a **Middle Chinese phonological position (音韻地位)**:

$$(\text{initial 母}, \text{rounding 呼}, \text{division 等}, \text{class 類}, \text{rime 韻}, \text{tone 聲})$$

The class field keeps distinctions such as 重紐 (彌 `明三A支平` vs 糜 `明三B支平`) that a bare rime would collapse. The source's position and homophone-group (小韻) identifiers are retained, and the join through `kSBGY` is verified on known entries before coverage is counted.

- The selected reader uses Mandarin alone. A matched run added Cantonese and Middle Chinese supervision together. The shared encoder produced useful neighbours, but combining their votes with the classifier gave no clear gain on the same Mandarin validation glyphs. See the [reader comparison](./mandarin-reader.md#what-other-supervision-changed).
- **At inference**: The reader produces a separate ranked list for each trained variety. These lists are presented as independent suggestions; nothing links a particular Middle Chinese reading to its Mandarin or Cantonese reflex (行 has five Mandarin readings, four Cantonese readings and four Guangyun positions in the local data, with no alignment between them). A coherent multi-variety entry would need a correspondence model learned on aligned readings that allows exceptions and missing reflexes, and is evaluated on whole tuples; this is an extension, not part of the core design. For a modern invention, a Middle Chinese reading is a historical analogue, not a claim about history.
- Sino-Japanese, Sino-Korean and Sino-Vietnamese readings are a possible future extension and have no task in the current specification.

### 3.2 Structured scores over valid syllables (replacing independent marginals)
Instead of five independent softmax heads, probability mass is restricted to the finite inventory $\mathcal{S}_L$ of syllables attested in variety $L$ (about 1,540 tonal Mandarin syllables in the local Unihan readings, including syllabic nasals, or roughly 3,800 Middle Chinese homophone groups).

The **classifier branch** compares the visual representation $z_{\text{phon}}(x)$ with one learned vector $e(s)$ per syllable. The Mandarin features $F$ are the initial, its place and manner, the medial, nucleus, coda, complete rime and tone. A learned syllable-specific correction captures patterns that the shared terms miss.

$$e(s) = \operatorname{LayerNorm}\left(\sum_{f \in F} E_f[f(s)] + E_{\text{syll}}[s]\right)$$

$$P_{\text{base}}(s \mid x) = \operatorname{softmax}_{s \in \mathcal{S}_L}\big(\kappa \cos(z_{\text{phon}}(x), e(s))\big)$$

This is the distribution used to train the visual network. The [selected reader](#5-reading-by-classification-and-analogy) softens these scores and combines them with an exemplar vote at inference.

1. **Sharing across *xiesheng* alternations**: The additive feature terms share statistical strength across related syllables (such as `咼`: `guō / guā / huò / wō`).
2. **Phonotactic validity and multimodality**: A single softmax over $\mathcal{S}_L$ only ever proposes syllables attested in the inventory, and it represents competing readings (e.g. 55% `dì`, 30% `tì`, 15% `shì`) without averaging their parts into an impossible syllable.
3. **Open-vocabulary scoring.** The classifier can separately score an explicit feature tuple outside the inventory by omitting the syllable correction. The exemplar memory has no entry for such a syllable. The proposed gap experiment in §6 therefore needs a separate classifier comparison.
4. **Polyphonic characters (`多音字`)**: For a character with attested readings $R(x) \subset \mathcal{S}_L$, the default loss is the set likelihood $-\log \sum_{s \in R(x)} P_{\text{base}}(s \mid x)$. It is satisfied equally by putting all mass on one attested reading or by spreading it over all of them, so it suits proposing *a* plausible reading but cannot learn usage frequencies or guarantee recall of alternatives. Evaluation therefore reports primary-reading accuracy, any-attested accuracy and set recall separately. If recall of all readings matters, a membership objective (independent per-syllable probabilities) or explicit reading weights (e.g. from `kHanyuPinlu` where available) can be trained instead; uniform weighting is a modelling assumption, not a fact about the data.

5. **Phonological near misses.** An optional Mandarin experiment adds credit for matching the syllable without tone, then the initial's place of articulation and the full rime, then the rime alone. Each term sums probabilities from the original syllable distribution. This alternative loss uses no family annotations. The selected reader uses the ordinary set likelihood.

6. **Fixed Mandarin distances.** The optional compact reader projects the visual representation into 32 dimensions. Its syllable vectors are fixed. Cosine distance counts differences in onset, rime and tone with total weights of 3/8, 4/8 and 1/8 respectively. This tests whether an explicit phonological similarity measure helps the reader. The weights are modelling choices. They encode neither perceived similarity ratings nor how often speakers use a syllable.

---

## 4. Pillar 2: character hallucination via clamped SDFs and flow matching

### 4.1 Representation: `128×128` clamped signed distance fields
Replace `384×384` 1-bit pixel masks with `128×128` **clamped signed distance fields** $\phi \in [-1, +1]^{1 \times 128 \times 128}$ computed from supersampled renderings of `SourceHanSansTC-Regular`:
- `128×128` has nine times fewer grid points than `384×384`. Over the whole population, a round trip through `128²` keeps the median mask IoU above 99.3% in every stroke band, with boundaries within a quarter of a pixel. Where strokes nearly touch, gaps narrower than one pixel can close, so exact component and enclosed-space counts change in about 29% of dense glyphs. The changes cannot be seen at display size, and exact counts vary between typefaces and between rendering resolutions anyway. `128²` is therefore kept, with the round-trip report as a diagnostic (specification §3.4).
- Extracting the zero-level contour $\{p : \phi(p) = 0\}$ by marching squares yields sharp SVG outlines without greyscale halos. A sharp contour can still trace a malformed stroke, so well-formedness is judged on the rendered contour, not assumed from sharpness.

### 4.2 End-to-end generator (Regime B): rectified flow-matching U-Net
The original generator uses a 13-million-parameter U-Net. A lossless pixel unshuffle groups each 2×2 patch into channels, so convolutions start at 64×64. Residual blocks work down to 8×8 and back up, with spatial self-attention and cross-attention to the conditioning tokens at 16×16 and 8×8. A final pixel shuffle restores the 128×128 grid. The two end-to-end modes use the 18,063 training glyphs from the 29,868 ideographs in the Source Han Sans TC Regular cache.

The [v2.2 experiment](./development-environment.md#stroke-conditioned-generation) asks whether dense characters benefit from finer spatial attention and an explicit stroke budget. It builds on v2.1's wider encoder and decoder and script condition. At 32×32, 16×16 and 8×8 the attention queries and keys include the location of each token. The values carry its visual features. The model can learn where to place parallel strokes while remaining free to invent new components. The stroke budget is a learned cue. Its effect on the number and arrangement of visible strokes needs to be measured.
- Linearly interpolate $x_t = (1 - t) x_0 + t x_1$ between Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ and ground-truth SDF $x_1 = \phi$, predicting velocity $v_\theta(x_t, t, c) \approx x_1 - x_0$ with the plain (unweighted) mean squared error. Boundary-weighted losses change the optimal velocity field and are tested only as a separate ablation.
- **Why flow matching should help with v0's blur**: iterative ODE integration (25–40 Euler or Heun steps) can commit to one discrete layout rather than averaging modes, unlike a factorised pixel likelihood. This is a hypothesis tested by the pilot.
- **Morphing**: spherical linear interpolation $\operatorname{slerp}(x_0^{(A)}, x_0^{(B)}, \lambda)$ between noise seeds, or between ODE-inverted latents of real characters. Inversion is verified first by regenerating real glyphs from their inverted latents and measuring the reconstruction error; morphs are only interpreted once that error is small.

### 4.3 Compositional generation (Regime A): controlled pilot first
Regime A starts with a controlled pilot rather than a tree language model:
1. **Controlled pairs**: Select renderable left–right (`⿰`) compounds whose components have role annotations (semantic or phonetic, from Make Me a Hanzi). Hold out whole component combinations, together with their variants, from every trained stage.
2. **Naive paste**: Render each component's mask on the supersampled canvas, warp it into the operator's child box (box statistics from training decompositions), take the union of the masks and compute the SDF once from the composite mask. Warping SDF values directly is avoided because clamped background values drift away from −1 under scaling.
3. **Typographic refiner**: Train the flow U-Net conditioned on the naive paste, $v_\theta(x_t, t \mid \tilde{\phi})$, on real `(naive paste → true SourceHanSans SDF)` pairs, so it learns optical adjustments (`木 → ⽊` narrowing, `竹 → ⺮` flattening, `辶` cradle kerning, uniform stroke weight).
4. **Evaluation.** Compare each paste and its refinement with the withheld real glyph. Separate compounds whose two components occur in the same roles and positions in training from those with weaker support. Then generate new, supported pairs. Record both versions, the intended roles and every filtering decision. The layout is supplied in this experiment.

A successful refinement pilot justifies a small Regime B trial without the layout input. Longer training, phonological conditioning and an IDS tree model each need a separate decision based on measured cost and the relevant results (§6).

---

## 5. Reading by classification and analogy

The reader selected on validation for Regime A is a **pooled convolutional network with an exemplar memory**. It takes the glyph alone and returns a distribution over 1,540 tonal Mandarin syllables. [How the Mandarin reader works](./mandarin-reader.md) follows one prediction through the entire model and reports the validation comparison.

1. **Learn a visual representation.** Train a ConvNeXt-style encoder and the syllable classifier in §3.2 together on attested reading sets. Vary component proportions and sometimes squeeze the whole glyph horizontally. After 160 epochs, keep the final weights fixed. Global average pooling of the projected 16 × 16 feature grid yields one 256-dimensional vector per glyph.
2. **Store examples.** Run the encoder on clean training glyphs. Each labelled variant cluster contributes one visual vector and one distribution over its members' readings. Distinct families can support the same syllable in different parts of the visual space.
3. **Combine the evidence.** Compare a query vector with the training vectors and let the 50 closest vote, weighted by cosine similarity. Mix this vote with the softened classifier distribution. The closest match sets the memory weight. The [fitting procedure](./technical-specification-v2.md#exemplar-augmented-readout) uses training family annotations to form comparison groups. Prediction uses no annotations.
4. **Select and evaluate.** Use primary Mandarin top-five accuracy on validation, with familiar families taking priority. Lock the comparison, thresholds and settings before testing. See [specification §4.4](./technical-specification-v2.md#selection-and-final-evaluation).

The original matched experiment compared global pooling with a Transformer and three competitive attention slots. The pooled model performed better on both validation splits. The slot reader remains available for comparison. Structural supervision is disabled because its component regions come from a different typeface. The selected reader has no attention maps, component classifier or auxiliary language heads.

To test whether the reader recognises the phonetic role, use [matched component swaps](./technical-specification-v2.md#balanced-role-swaps). Change just the phonetic or just the semantic component and match the amount of altered ink. Evaluate each orientation separately and give them equal weight. A preference for one side can otherwise look like sensitivity to the phonetic role.

### 5.1 Splits that measure transfer rather than leakage
- **Variant clusters**: characters linked by `kSimplifiedVariant`, `kTraditionalVariant`, `kZVariant`, `kSemanticVariant` or `kSpecializedSemanticVariant` are locked to the same split. Omitting the semantic-variant fields leaves 1,737 cross-cluster pairs in BMP and Extension A, including 爲/為, 峯/峰, 裏/裡 and 衆/眾.
- **Phonetic families**: every candidate family tag (Make Me a Hanzi phonetic, `kPhonetic`, `kGSR`, `kFenn`) is kept with its source. A single primary key fragments families (the 26 characters of the `咼` demonstration fall into 14 under one key, 3 under another and 9 with no key), while the transitive closure over all tags merges about 9,100 clusters into one giant family, so neither is used alone.
  - **Automatic out-of-family split**: held out by primary key, with *quarantine*: training excludes any cluster that shares any tag with a held-out cluster, that is the held-out phonetic character itself, or whose own decomposition writes the held-out phonetic outside its semantic role. Without quarantine, 83% of held-out clusters share a tag with training clusters. Quarantine costs about 15% of clusters.
  - **Strict out-of-family split.** The same exclusion rule applies to hand-audited families. This list is currently empty, so strict performance is unmeasured.
  - **Within-family split**: unseen characters of families seen in training, the main regime for new coinages.
  - **Unannotated characters.** Separate validation and test samples cover clusters without family tags. Other untagged clusters can enter training and memory. Even with quarantine, a glyph from a held-out family can share a written component with a training example. The automatic split measures transfer across recorded family boundaries.

---

## 6. Pillar 4: generation, curation and evaluation

### Workflow 1: unconditional hallucination, curation and dictionary entry
1. Sample candidate SDFs $\hat{\phi}$ (from noise in Regime B, or from new combinations in Regime A) and vectorise their zero-level contours. Use the SDF re-rendered from each SVG for visual matching and reading. Keep the raw field to check for pruned specks and diagnose shallow gradients around strokes. Compare gradient measurements within bands of similar contour length. These diagnostics leave the gallery criteria unchanged.
2. **Novelty**: compare against the reference corpus (stated explicitly: the Unicode 13.0 ideographs in `SourceHanSansTC-Regular`) with canonicalised, region-aware IDS at several decomposition depths (Regime A) and with visual nearest neighbours that are robust to small shifts and weight changes; deduplicate the generated set. Visual similarity is kept separate from sound similarity, so a new character may legitimately share a phonetic with an existing one.
3. **Well-formedness**: ink fraction and connected-component bounds calibrated on the distribution of real glyphs, not fixed by hand (a real `一` has only 5.6% ink at `128²`).
4. **Model confidence.** Calibrate top-five syllable mass and rime entropy on within-family validation glyphs. Even a confident suggestion can be wrong.
5. **Output.** The *inventive* gallery contains candidates that clear the reference and shape checks. The *readable* subset also clears the reader-confidence thresholds. Label this subset as model-selected. Show only available reading heads and overlays.

### Workflow 2: proposed phonology-conditioned coinage (accidental gaps)
Train the flow model with **classifier-free guidance** on `(e(s), radical)`, dropping the phonological condition with probability 0.20, the radical with probability 0.20, and both together with probability 0.10. The generator's embedding of $e(s)$ is its own; it shares only the feature schema with the reader.
- **Query types**, defined per variety, inventory and tone and generated from the computed inventory rather than written by hand:
  1. attested syllables in the inventory;
  2. attested syllables held out from conditioning during training (their characters are trained with the null condition);
  3. unattested combinations of known features, i.e. accidental gaps such as Mandarin `duāng` (absent in every tone locally) or the tonal gap `fō` (only `fó` is attested). `ruá`, `kēi` and `biáng` are attested and are not gaps.
  During training the whole per-syllable residual $E_{\text{syll}}$ is sometimes removed, so feature-only embeddings are in distribution.
- **Evaluation.** Use the frozen classifier's feature-based scores separately from the inventory-only mixture. Rank the full query syllable against matched foils, including same-rime competitors (for `duāng`: `guāng`, `huáng`, `duān`, …). Rime agreement alone does not count as success. Test the requested radical separately when the selected reader has a trained radical head.

### Success criteria

The minimum experiment ends with the controlled Regime A pilot. On withheld real glyphs, report reader performance against baselines, the balanced role intervention and paired changes in outline fidelity. On inventions, report how many raw draws survive rendering, novelty and shape checks, then how many also meet the reader threshold. Keep raw examples and failures. The [technical specification](./technical-specification-v2.md) gives the decision rules for spending more compute.

Human review is optional. Where feasible, reviewers rate structure, drawing quality and familiarity separately and give an unaided reading or abstain before seeing alternatives. Report human results separately. With no responses, human judgements remain unmeasured. A useful refiner can coexist with an inconclusive role test, and a visually inventive glyph can lack a clear sound cue.
