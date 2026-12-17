# Tentative v3 research programme

**Status — options after the v2 pilot.** First results on constituents and the ranking of generated glyphs are in [the structural reader page](./structural-reader.md). [V2](./architecture-v2.md) asks whether a model can assign a plausible reading to a new combination of known components and render it well. V3 would ask which regularities it learnt from visual experience, which depended on supplied structure, and whether people make similar judgements. Each comparison stands on its own. There is no fixed timetable, recruitment commitment or requirement to complete every package.

## 1. Where to start

Start with a **frozen-feature experiment** on the readers trained in the v2 pilot. Compare representations of the same compound before and after a matched component substitution. Change type weight without changing the character, then change a constituent while holding the style fixed. Does the representation preserve the character across weight changes while remaining sensitive to the component change? Repeat with random features, pixels and ink statistics. This can give a useful negative result without training another large model.

| Order of preference | Reuse | Additional cost and decision |
| --- | --- | --- |
| Existing outputs | V2 splits, cached glyphs, reader checkpoints, matched triples and raw samples | Run small probes, retrieval, error analysis and novelty checks. Stop if the stimuli or split cannot support the contrast. |
| One bounded comparison | One more rendering condition or a small frozen external encoder, if available | Cache features once for a seeded subset. Profile extraction and record coverage. Expand only if an effect survives the simple controls. |
| One new training question | A compact backbone, a matched control and v2 evaluation tools | Estimate GPU-hours from a short profile. Choose one comparison and fix the exposure budget. Replicate a material finding before adding factors. |
| Independent collaborations | New corpora, aligned lexical data, readers or specialists | Pursue only where the data, permissions, people and compute exist. Leave the corresponding question open otherwise. |

Keep the [v2 hardware and data rules](./technical-specification-v2.md). Use one GPU job at a time, at most 10 GB peak reserved memory and a 50-step profile before long training. Count parameters, resolution, examples seen, optimisation steps, GPU-hours and seeds. Reuse the 128² representation unless a measured failure requires a targeted comparison. Large general-vision pretraining, a full matrix of model conditions and a large new corpus are outside the default budget.

## 2. Evidence shared across experiments

Separate identity, documentary attestation, familiarity, structural acceptability, typographic quality, spontaneous naming and historical coherence. A rare documented form may look unfamiliar. A convincing invention may have several plausible readings. These outcomes need different evidence.

- **Provenance.** Link character, glyph instance, locale, typeface, rendering pipeline, source version and reading record with stable identifiers. Preserve alternative readings, transcription, stratum, uncertainty and lexical context where known. Keep metadata out of visual inputs. Use structural sources to design interventions and evaluate models. Record every use of those sources as training targets.
- **Holdouts.** Retain v2 variant clusters, family tags, quarantine and composition exclusions. Test unseen typefaces on known identities separately from unseen identities across all renderings. Reserve independent pseudocharacters and, where possible, regional forms and historical strata. Audit near-duplicates across image sources and exposure during self-supervised adaptation. Old v2 tests inspected during design become exploratory data. Freeze fresh confirmation items before new model selection.
- **Analysis.** After a pilot, fix the main contrasts, exclusions, sample budget, uncertainty estimates and handling of multiple comparisons. Compare methods on the same items. Report coverage, effects by complexity and source, and variation across seeds where observed. Resample related items together. Distinguish estimates from a single run from evidence of reproducibility.

## 3. Research questions

H1–H7 number the research hypotheses.

### A. Visual learning and orthographic structure (H1–H3)

**General visual transfer.** Compare a small public self-supervised encoder with a frozen random counterpart and the v2 features. Prior exposure to Han glyphs in public checkpoints may be unknown. Treat this as exploratory. A small frozen DINO-style encoder is one candidate. A stronger test requires a documented, screened pretraining corpus and the same backbone and masked-image objective for randomly initialised and pretrained models during equal Han exposure. Record total pretraining cost separately. If feasible, compare identity supervision or explicit structure as a single additional condition. Measure identity recognition on known forms, rejection of unknown identities and transfer to unseen typefaces separately from composition judgements. Continuous text, scans and handwriting introduce context and source differences and belong in later comparisons.

**Constituents and acceptability.** Use linear probes for component identity, location, positional allographs, enclosure and arrangement. Test whether masking, replacement or mispositioning affects predictions beyond changes in ink, bounding box and stroke density. Compare familiar, rare, independently invented and malformed pairs. A probe shows that information is available. Interventions test whether a prediction depends on it. Compare masked-region error, embedding distances or image-token surprisal with simple graphical controls. Without independent ratings, report discrimination of controlled contrasts and leave human acceptability unmeasured.

### B. Traditions and comparative scripts (H4)

Start with shared identities in available traditional, simplified and Japanese renderings. Reuse local Source Han Sans weights before considering an independent font family such as Source Han Serif. Separate locale-specific drawings from orthographic substitutions and region-specific characters, including Japanese kokuji. Compare matched exposures and, later, mixed exposure. A change of font alone cannot simulate a reader's education.

Tangut, Khitan large script, Khitan small script and Jurchen could test transfer once reliable, comparable material exists. Define the comparison unit for grouped forms and flag uncertain identifications across sources. Match complexity, density, scale, weight and source artefacts and repeat across renderers. Test transfer without explicit negative-script examples first. Add distant scripts and random stroke controls to detect trivial discrimination. If an effect disappears, report the confound. Distinct scripts are legitimate systems in their own right. Their classification is a separate task from judging Han structure.

### C. How glyphs suggest readings (H5)

Use the v2 reading-only and supervised contrasts, balanced swaps and within- and out-of-family results. Examine consistency, regularity, neighbourhood size, frequency and confidence. Where justified, contrast uniform and frequency-weighted exposure without changing the test distribution. Compare frozen features with fine-tuning before considering joint training. A whole-syllable classifier can test the benefit of structured sharing. Any sequence model must be checked against valid syllable inventories and retain polyphony.

Keep dictionary prediction separate from spontaneous naming. Set likelihood rewards the total mass on attested alternatives and cannot identify how often people would choose each one. The optional naming comparison below requires independent responses.

### D. Comparative and historical profiles (H6)

First assess the incremental benefit of Cantonese and Middle Chinese for held-out Mandarin prediction. Reuse the v2 Qieyun join and audit candidate resources such as WikiHan, PHONO-ML and historical formation graphs for overlap, sources, alignment and reuse terms. Pilot only on lexical readings that can be linked across varieties and strata. Combining every reading of a polyphonic character with every other reading would create unsupported correspondences.

Compare independent v2 suggestions, a simple correspondence baseline and a shared latent phonological state with variety-specific decoders, with and without historical supervision. Mask missing reflexes. Evaluate entire held-out profiles, predictive log loss and calibration, with missing or disputed alignments reported. Further varieties such as Min, Hakka and Wu require appropriate evidence for borrowing, strata and innovations. Treat Old Chinese reconstructions as uncertain and Sino-Xenic traditions as borrowings. If alignment is insufficient, retain independent lists. A proposed historical analogue for an invention remains hypothetical even when it differs from a reader's modern analogy.

### E. Generation and typography (H7)

Compare v2 raw samples, completion from partial glyphs, analogy, interpolation and layout- or reading-conditioned synthesis at fixed budgets. Changing a selecting reader alone changes the gallery. To test whether representation quality predicts generation, vary the encoder actually used for synthesis while matching decoder capacity, training exposure and sampling. Several independent model conditions are needed for a correlation. With only one generator, report its yield and failure modes.

A small autoregressive image-token model, masked generator or latent diffusion model is worth considering only for a documented limitation of the SDF model. Check tokeniser or autoencoder fidelity on thin strokes, joins and counters first. Use an IDS-conditioned renderer or a rule-based compositor as an explicit-structure comparator. Compare staged generation and reading with a joint model only if independent evaluation is available. A later mixed-script experiment could compare script conditioning with unconstrained interpolation. Treat hybrid outputs as inventions. Keep raw and refined outputs, nearest references, diversity, rejected draws and uncertain matches. Extend the reference search to other inventories, variants, outlines and specialist sources as available.

A specimen catalogue can start with SVGs and stable identifiers. Check contours, intersections, joins, spacing and rendering at several sizes, including whether refinement changes structure. An OpenType export with a documented private-use allocation is optional. Mark all hypothetical forms and readings clearly.

## 4. Behavioural evidence, if available

Prefer existing, permitted stimuli and response data whose task matches the question. For example, lexical decisions from the Simplified Chinese Lexicon Project could test perceived lexicality. They do not supply spontaneous pronunciations or graded typographic judgements. A model's confidence cannot fill a missing human response.

If elicitation becomes feasible, obtain the appropriate review or exemption and consent before recruitment. Begin with a small workload pilot. Use counterbalanced incomplete blocks and independent stimuli. Use anonymous participant identifiers and record actual literacy and mixed exposure. Relevant comparisons could include traditional, simplified and Japanese literacy, readers unfamiliar with Han writing and Mandarin or Cantonese naming groups. Keep familiarity, structural ratings, typography, script attribution and open naming separate. Collect alternatives, tone, confidence and abstentions before any choices. Obtain separate consent for recordings.

Estimate inter-reader and split-half reliability first. For ratings, compare paired preferences and ordinal predictions with participant and item effects. For naming, specify treatment of sparse responses, alternatives and abstention before comparing full response distributions using Jensen–Shannon divergence, phonological distance and calibration. Size any confirmatory study using pilot variability. Without sufficient data, report descriptive results only.

## 5. Data and deliverables

Treat additional sources as candidates. Check versions, rights, provenance, coverage and compatibility before use. Compare CJKVI and CHISE decompositions on disputed examples. Keep graphical decompositions separate from historical analyses such as Hill–List formation graphs. Consider Baxter–Sagart evidence only for a separately scoped Old Chinese question. For comparative scripts record the edition, transcription and unit of analysis alongside any Unicode identifier.

A reproducible controlled contrast, including a null finding, is a complete outcome. Possible reports cover visual transfer, phonetic analogy and historical profiles, or generation and typography. Preserve versioned manifests, source and split hashes, protocols, resource use, representative failures and hypothetical specimen cards. Share only permitted artefacts under the repository's data rules. Where redistribution is restricted, provide code and acquisition instructions. Each subsequent experiment needs a specific question that the existing results cannot answer.
