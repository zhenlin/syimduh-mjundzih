# Architecture v2: hallucinating Chinese characters and plausible readings

## 1. Design principles and two creative regimes

An authentic-feeling hallucinated Chinese character requires two properties simultaneously:
1. **Visual and structural grammaticality**: Crisp stroke geometry (terminations, hooks, optical weight balance, clean intersections) organised according to CJK 2D spatial composition.
2. **Phono-semantic grounding (形聲)**: Most Chinese characters are phono-semantic compounds in which a **semantic component (意符)** occupies a canonical structural slot whilst a **phonetic component (聲符)** licenses a narrow distribution over Sinitic syllables.

The central empirical question is whether people can recognise a sound cue in a new, well-drawn character. Two target regimes share the same phonological backbone:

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
        Mand["Mandarin\n(I, M, N, C, T)"]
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

    subgraph Read["Pillar 3: spatial-attention reader (frozen for curation)"]
        Enc["ConvNeXt backbone\n+ 2D positional encoding"]
        Slots["Slots: q_sem, q_phon, q_bg"]
        Energy["Structured scores\nover syllables per variety"]
        Enc --> Slots --> Energy
    end

    Phonology -.->|"feature schema only"| Flow
    Phonology -.->|"feature schema only"| Energy
    Vec --> Enc
```

The reader and the generator share the phonological feature schema (inventories, feature definitions and indices) but never trainable parameters. The reader used for curation and evaluation is a frozen checkpoint trained on the training split only, so generator training on all glyphs cannot leak held-out reading labels into it.

---

## 3. Pillar 1: phonological feature schema and structured syllable scores

### 3.1 Middle Chinese and multi-variety supervision
Modern Mandarin mergers and palatalisations obscure regular *xiesheng* relationships (`工 gōng` vs `江 jiāng`; `各 gè` vs `客 kè` vs `洛 luò` vs `略 lüè`). Linking Unihan codepoints (`kSBGY`, `kMandarin`, `kHanyuPinyin`, `kCantonese`, all present in `data/Unihan/`) with the open Qieyun tables of `tshet-uinh-data` gives many characters a **Middle Chinese phonological position (音韻地位)**:

$$(\text{initial 母}, \text{rounding 呼}, \text{division 等}, \text{class 類}, \text{rime 韻}, \text{tone 聲})$$

The class field keeps distinctions such as 重紐 (彌 `明三A支平` vs 糜 `明三B支平`) that a bare rime would collapse. The source's position and homophone-group (小韻) identifiers are retained, and the join through `kSBGY` is verified on known entries before coverage is counted.

- **During training**: Middle Chinese and Cantonese are auxiliary tasks alongside Mandarin. They may break Mandarin homophony and expose entering-tone codas (`-p, -t, -k`), voicing, and velar vs sibilant series. Their benefit is measured against a Mandarin-only reader rather than assumed.
- **At inference**: The reader produces a separate ranked list per variety. These lists are presented as independent suggestions; nothing links a particular Middle Chinese reading to its Mandarin or Cantonese reflex (行 has five Mandarin readings, four Cantonese readings and four Guangyun positions in the local data, with no alignment between them). A coherent multi-variety entry would need a correspondence model learned on aligned readings that allows exceptions and missing reflexes, and is evaluated on whole tuples; this is an extension, not part of the core design. For a modern invention, a Middle Chinese reading is a historical analogue, not a claim about history.
- Sino-Japanese, Sino-Korean and Sino-Vietnamese readings are a possible future extension and have no task in the current specification.

### 3.2 Structured scores over valid syllables (replacing independent marginals)
Instead of five independent softmax heads, probability mass is restricted to the finite inventory $\mathcal{S}_L$ of syllables attested in variety $L$ (about 1,540 tonal Mandarin syllables in the local Unihan readings, including syllabic nasals, or roughly 3,800 Middle Chinese homophone groups).

Each syllable $s$ is scored against the visual phonetic representation $z_{\text{phon}}(x)$ through a structured phonological embedding $e(s)$:

$$e(s) = \operatorname{LayerNorm}\Big(E_{\text{init}}[I_s] + E_{\text{med}}[M_s] + E_{\text{nuc}}[N_s] + E_{\text{coda}}[C_s] + E_{\text{tone}}[T_s] + E_{\text{rime}}[M_s, N_s, C_s] + E_{\text{syll}}[s]\Big)$$

$$P(s \mid x) = \operatorname{softmax}_{s \in \mathcal{S}_L}\big(\kappa \cos(z_{\text{phon}}(x), e(s))\big)$$

Properties:
1. **Sharing across *xiesheng* alternations**: The additive feature terms (optionally decomposed further by place and manner) share statistical strength across related syllables (such as `咼`: `guō / guā / huò / wō`).
2. **Phonotactic validity and multimodality**: A single softmax over $\mathcal{S}_L$ only ever proposes syllables attested in the inventory, and it represents competing readings (e.g. 55% `dì`, 30% `tì`, 15% `shì`) without averaging their parts into an impossible syllable.
3. **Open-vocabulary scoring**: Because $e(s)$ is built from features, any feature tuple can be scored, including syllables outside the inventory (§6, workflow 2), by setting $E_{\text{syll}} = 0$ and adding the query and its foils to the candidate set.
4. **Polyphonic characters (`多音字`)**: For a character with attested readings $R(x) \subset \mathcal{S}_L$, the default loss is the set likelihood $-\log \sum_{s \in R(x)} P(s \mid x)$. It is satisfied equally by putting all mass on one attested reading or by spreading it over all of them, so it suits proposing *a* plausible reading but cannot learn usage frequencies or guarantee recall of alternatives. Evaluation therefore reports primary-reading accuracy, any-attested accuracy and set recall separately. If recall of all readings matters, a membership objective (independent per-syllable probabilities) or explicit reading weights (e.g. from `kHanyuPinlu` where available) can be trained instead; uniform weighting is a modelling assumption, not a fact about the data.

---

## 4. Pillar 2: character hallucination via clamped SDFs and flow matching

### 4.1 Representation: `128×128` clamped signed distance fields
Replace `384×384` 1-bit pixel masks with `128×128` **clamped signed distance fields** $\phi \in [-1, +1]^{1 \times 128 \times 128}$ computed from supersampled renderings of `SourceHanSansTC-Regular`:
- `128×128` has nine times fewer grid points than `384×384`. Over the whole population, a round trip through `128²` keeps the median mask IoU above 99.3% in every stroke band, with boundaries within a quarter of a pixel. Where strokes nearly touch, gaps narrower than one pixel can close, so exact component and enclosed-space counts change in about 29% of dense glyphs. The changes cannot be seen at display size, and exact counts vary between typefaces and between rendering resolutions anyway. `128²` is therefore kept, with the round-trip report as a diagnostic (specification §3.4).
- Extracting the zero-level contour $\{p : \phi(p) = 0\}$ by marching squares yields sharp SVG outlines without greyscale halos. A sharp contour can still trace a malformed stroke, so well-formedness is judged on the rendered contour, not assumed from sharpness.

### 4.2 End-to-end generator (Regime B): rectified flow-matching U-Net
Train a compact ~12M parameter U-Net (`2×2` pixel-unshuffle stem so no convolution runs at full `128×128` resolution, residual blocks at `64×64` down to `8×8`, and 2D self-attention at `16×16` and `8×8`), sized to train overnight on the RTX 3060, on the 29,868 CJK unified ideographs covered by `SourceHanSansTC-Regular` (BMP, Extension A and the supplementary ranges, excluding compatibility ideographs) using **rectified flow matching**:
- Linearly interpolate $x_t = (1 - t) x_0 + t x_1$ between Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ and ground-truth SDF $x_1 = \phi$, predicting velocity $v_\theta(x_t, t, c) \approx x_1 - x_0$ with the plain (unweighted) mean squared error. Boundary-weighted losses change the optimal velocity field and are tested only as a separate ablation.
- **Why flow matching should help with v0's blur**: iterative ODE integration (25–40 Euler or Heun steps) can commit to one discrete layout rather than averaging modes, unlike a factorised pixel likelihood. This is a hypothesis tested by the pilot.
- **Morphing**: spherical linear interpolation $\operatorname{slerp}(x_0^{(A)}, x_0^{(B)}, \lambda)$ between noise seeds, or between ODE-inverted latents of real characters. Inversion is verified first by regenerating real glyphs from their inverted latents and measuring the reconstruction error; morphs are only interpreted once that error is small.

### 4.3 Compositional generation (Regime A): controlled pilot first
Regime A starts with a controlled pilot rather than a tree language model:
1. **Controlled pairs**: Select renderable left–right (`⿰`) compounds whose components have role annotations (semantic or phonetic, from Make Me a Hanzi). Hold out whole component combinations, together with their variants, from every trained stage.
2. **Naive paste**: Render each component's mask on the supersampled canvas, warp it into the operator's child box (box statistics from real decompositions), take the union of the masks and compute the SDF once from the composite mask. Warping SDF values directly is avoided because clamped background values drift away from −1 under scaling.
3. **Typographic refiner**: Train the flow U-Net conditioned on the naive paste, $v_\theta(x_t, t \mid \tilde{\phi})$, on real `(naive paste → true SourceHanSans SDF)` pairs, so it learns optical adjustments (`木 → ⽊` narrowing, `竹 → ⺮` flattening, `辶` cradle kerning, uniform stroke weight).
4. **Evaluation**: First predict the *existing* held-out compounds from their pastes and compare the simple paste with the refiner against the true glyphs. Then form *new* combinations of the same components in familiar positions, keeping the intended semantic and phonetic roles alongside each glyph for human review.

Only if the pilot succeeds is the pipeline extended to stages A2 and A3 and to an IDS tree language model over CHISE IDS sequences (with role tokens from Make Me a Hanzi) for sampling unattested trees.

---

## 5. Pillar 3: 2D spatial cross-attention reading predictor

To read both held-out real characters and newly hallucinated ones:

1. **Backbone and training regimen**:
   - A compact ~6M-parameter ConvNeXt-style backbone (stride-4 stem, stages at `32×32` and `16×16`) operating on `128×128` SDFs, retaining a `16×16` spatial feature map, with 2D positional encodings and a small Transformer over the 256 tokens.
   - Standard initialisation, LayerNorm, AdamW (fused, cosine annealing, `bfloat16` autocast), and no premature rank-rollback check.
2. **Three competitive slots**: Learned queries $q_{\text{sem}}$ (semantic component), $q_{\text{phon}}$ (phonetic component) and $q_{\text{bg}}$ (background sink) compete for the `16×16` tokens with Slot-Attention normalisation across slots.
   - $z_{\text{phon}}$ feeds the structured syllable scores for each variety.
   - $z_{\text{sem}}$ is supervised with the semantic component identity where Make Me a Hanzi provides one.
   - The Unihan indexing radical (`kRSUnicode`) and total strokes are predicted from globally pooled features, not from $q_{\text{sem}}$: the indexing radical is a dictionary convention, not necessarily the semantic component. In 錦, Unihan indexes radical 167 (金), whereas the traditional analysis treats 金 as phonetic and 帛 as semantic.
   - Where Make Me a Hanzi stroke-to-component matches give component regions, they supervise slot localisation on part of the data and evaluate it on the rest.
3. **Attention is diagnostic until tested**: Nothing in the occupancy loss forces the semantic and phonetic slots apart, so attention maps are not evidence of role identification by themselves. The test is a **role swap**: in matched compounds, replace only the semantic side or only the phonetic side; the reading distribution should change much more under the phonetic swap.
4. **Baselines**: The reader must beat (a) the constant marginal, (b) phonetic-family retrieval given the family key (38.3% top-1 and 69.0% top-5 tonal Mandarin syllables in a leave-one-cluster-out diagnostic), (c) glyph nearest-neighbour reading transfer, and (d) a plain pooled CNN with the same structured head.

### 5.1 Splits that measure transfer rather than leakage
- **Variant clusters**: characters linked by `kSimplifiedVariant`, `kTraditionalVariant`, `kZVariant`, `kSemanticVariant` or `kSpecializedSemanticVariant` are locked to the same split. Omitting the semantic-variant fields leaves 1,737 cross-cluster pairs in BMP and Extension A, including 爲/為, 峯/峰, 裏/裡 and 衆/眾.
- **Phonetic families**: every candidate family tag (Make Me a Hanzi phonetic, `kPhonetic`, `kGSR`, `kFenn`) is kept with its source. A single primary key fragments families (the 26 characters of the `咼` demonstration fall into 14 under one key, 3 under another and 9 with no key), while the transitive closure over all tags merges about 9,100 clusters into one giant family, so neither is used alone.
  - **Automatic out-of-family split**: held out by primary key, with *quarantine*: training excludes any cluster that shares any tag with a held-out cluster, that is the held-out phonetic character itself, or whose own decomposition writes the held-out phonetic outside its semantic role. Without quarantine, 83% of held-out clusters share a tag with training clusters. Quarantine costs about 15% of clusters.
  - **Strict out-of-family split**: audited families with verified membership, under the same exclusion rule.
  - **Within-family split**: unseen characters of families seen in training, the main regime for new coinages.
  - **Unannotated characters** (no family tag) form their own split and are not described as out-of-family, since many share phonetics with training characters.

---

## 6. Pillar 4: generation, curation and evaluation

### Workflow 1: unconditional hallucination, curation and dictionary entry
1. Sample candidate SDFs $\hat{\phi}$ (unconditionally in Regime B, or from new combinations in Regime A) and vectorise their zero-level contours. All later checks run on the SDF re-rendered from the final contour, so nothing depends on SDF values invisible in the output.
2. **Novelty**: compare against the reference corpus (stated explicitly: the Unicode 13.0 ideographs in `SourceHanSansTC-Regular`) with canonicalised, region-aware IDS at several decomposition depths (Regime A) and with visual nearest neighbours that are robust to small shifts and weight changes; deduplicate the generated set. Visual similarity is kept separate from sound similarity, so a new character may legitimately share a phonetic with an existing one.
3. **Well-formedness**: ink fraction and connected-component bounds calibrated on the distribution of real glyphs, not fixed by hand (a real `一` has only 5.6% ink at `128²`).
4. **Readability**: the frozen reader's rime entropy and top-5 syllable mass. Thresholds are set from risk–coverage curves on held-out real glyphs (accuracy against the fraction retained) and rechecked against human judgements, because low entropy can also select familiar-looking copies or confident mistakes.
5. **Output**: two galleries, *readable* (passes all checks) and *inventive* (novel and well-formed, regardless of reader agreement), each with attention overlays and per-variety reading suggestions.

### Workflow 2: phonology-conditioned coinage (accidental gaps)
Train the flow model with **classifier-free guidance** on `(e(s), radical)`, dropping the phonological condition with probability 0.20, the radical with probability 0.20, and both together with probability 0.10. The generator's embedding of $e(s)$ is its own; it shares only the feature schema with the reader.
- **Query types**, defined per variety, inventory and tone and generated from the computed inventory rather than written by hand:
  1. attested syllables in the inventory;
  2. attested syllables held out from conditioning during training (their characters are trained with the null condition);
  3. unattested combinations of known features, i.e. accidental gaps such as Mandarin `duāng` (absent in every tone locally) or the tonal gap `fō` (only `fó` is attested). `ruá`, `kēi` and `biáng` are attested and are not gaps.
  During training the whole per-syllable residual $E_{\text{syll}}$ is sometimes removed, so feature-only embeddings are in distribution.
- **Evaluation**: the frozen reader scores each candidate on the full syllable, with the query added to the candidate set by open-vocabulary scoring, and ranks it against matched foils, including same-rime competitors (for `duāng`: `guāng`, `huáng`, `duān`, …). Rime agreement alone does not count as success. The requested radical is tested separately.

### Success criteria
Success is measured per batch in a blinded review that mixes real controls, naive recombinations, deliberately malformed controls, unfiltered samples and selected samples. Reviewers give a likely reading, or "no clear cue", before seeing any suggestion, and separately compare the proposed reading with matched foils. Each batch records visual acceptance, phonetic agreement, duplicate rate and the fraction of all proposals that pass all three, by regime and stage, with the same number of draws per model. Only then is it judged whether filtering or unconstrained synthesis improves the yield.
