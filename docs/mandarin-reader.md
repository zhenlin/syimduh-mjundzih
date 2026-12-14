# How the Mandarin reader works

Give the reader a picture of a single character. It ranks **1,540 attested Mandarin syllables, including tone**. The character itself can be new. It needs no Unicode codepoint, decomposition, phonetic family label or hint about which side to read.

The reader makes two predictions from the same picture. A **syllable classifier** compares the glyph with a learned representation of each possible reading. An **exemplar memory** finds similar training characters and lets them vote for their readings, giving closer matches more weight. The reader combines the two probability distributions before ranking the syllables.

We chose [`exemplar-s2-latest`](#reader-chosen-for-the-pilot) for the first pilot with new combinations of familiar components.

## From a glyph to a shortlist

```mermaid
flowchart TD
    X["One glyph · 128 × 128 signed distance field"] --> C["Convolutional encoder"]
    C --> Z["Average over 16 × 16 locations · one 256-dimensional vector"]
    Z --> H["Compare with 1,540 learned syllable vectors"]
    Z --> K["Find the 50 closest training clusters"]
    K --> M["Weight their readings by similarity"]
    K --> A["Use the closest match to set the memory weight"]
    H --> P["Mix the two probability distributions"]
    M --> P
    A -.-> P
    P --> R["Rank whole syllables with tone"]
```

### 1. Encode the shape

The input is a signed distance field. Each pixel records how far it lies inside or outside the ink boundary, with distances capped at eight pixels. For an invention, the pilot will measure this from the rendered final outline, so the reader sees the same shape as the viewer.

A ConvNeXt-style convolutional network reduces the image to a grid of 16 × 16 locations. At each location it projects 192 features to 256, then averages the 256 vectors to get a single vector for the glyph, called `z_phon`. Convolutions can capture arrangements of strokes before the average is taken. The reader never explicitly segments the character into phonetic and semantic parts.

### 2. Score the possible sounds

Each syllable has a learned vector of the same width. It combines eight features of the underlying pronunciation with a correction specific to that syllable.

| Part of the sound | Features |
| --- | --- |
| Onset | Initial, place and manner of articulation |
| Rime | Medial, nucleus, coda and the complete rime |
| Tone | Tone category |

The classifier scores each complete syllable by the cosine similarity of its vector to the glyph vector. A softmax converts the scores to probabilities. Related sounds share parameters, while the correction lets individual syllables depart from the pattern. All these vectors are learnt jointly with the visual network. There is no separately trained model of spoken Mandarin.

### 3. Read by analogy

The memory contains one entry per **variant cluster** of labelled training characters. Each entry stores a representative visual vector and a distribution over readings. Clustering prevents several written variants from each getting a separate vote. A **phonetic family** is different. Several distinct characters in a family can each contribute evidence.

The reader compares the new glyph vector with all 14,130 entries, takes the 50 closest by cosine similarity and averages their reading distributions with larger weights for closer matches. The search uses visual features learnt by predicting readings. For example, if a new compound contains a compressed 林, a close match to 淋 could give *lín* extra support. The reader would have to find that resemblance in the picture itself.

This gives a syllable several ways to win. Unrelated components can suggest the same sound in different parts of the visual space. Conversely, a globally uncommon reading can have strong support among the few characters that most resemble this particular glyph.

### 4. Combine the predictions

The closest match sets the memory's share of the vote. At a cosine similarity of about 0.707 the two predictions have equal weight. Closer matches favour memory and more distant ones favour the classifier. Dividing the classifier's scores by about 2.47 before applying softmax leaves more room for alternatives without changing their order.

For example, suppose the classifier gives a syllable 4% probability and the neighbours give it 20%. With equal weights it receives 12%. The reader does this for **every** syllable and only then takes the top five. Several neighbours can put a reading on the shortlist even if neither the classifier's first guess nor the closest neighbour suggests it.

## How the reader learns

**First train the encoder and classifier together.** Render the training characters in Source Han Sans TC Regular. For each labelled glyph, reward the total probability assigned to its set of attested readings. For a character with two readings, assigning 60% to one and 20% to the other earns the same loss as assigning 40% to each. The loss rewards any attested reading and places no requirement on the model to recover all of them.

Training lasts 160 epochs with one fresh view per glyph per epoch. Alongside small changes in position, size and stroke weight, the two halves of a glyph can expand or contract relative to one another. A quarter of views on average also compress the whole glyph horizontally. This exposes the reader to changes in proportion such as those between a standalone character and the same shape inside a compound. No component boxes or family labels supervise the network.

**Then freeze the network and build the memory.** Encode the 16,226 labelled training glyphs again without augmentation. Within each variant cluster, average their unit vectors and normalise the result. For each glyph, assign 25% of the vote to its primary reading and divide the remaining 75% equally among all its readings, including the primary. With two readings this gives 62.5% and 37.5%. If the primary is missing, divide the full vote equally. Average these distributions within the cluster.

**Finally fit the voting and mixing rules on training data.** When using a training glyph as a query, exclude its entire variant cluster from retrieval. Use these trials to choose how many neighbours vote, how strongly to favour close matches and how much weight to give alternative readings. Repeat with all recorded relatives excluded as well. Comparing the closest matches in the two searches helps set the memory weight. Family annotations enter these fitting comparisons. At prediction time the checkpoint needs only the glyph. The [technical specification](./technical-specification-v2.md#exemplar-augmented-readout) gives the exact fit and equations.

## What the validation results establish

The key comparison uses the same epoch-160 encoder and classifier in both cases. Adding the memory and mixing rule puts the primary reading in the top five for **54 more of 630** glyphs from familiar families and **38 more of 683** from held-out families, net of losses.

Each cell gives percentages for **familiar / held-out** families. Primary means the first Unihan `kMandarin` reading. Any counts a hit on at least one listed reading. Set recall measures the fraction of each character's listed readings recovered, averaged over characters.

| Reader | Primary at 1 | Primary at 5 | Any at 5 | Set recall at 5 |
| --- | ---: | ---: | ---: | ---: |
| Training frequencies | 0.48 / 0.15 | 2.70 / 2.93 | 4.44 / 4.10 | 2.70 / 3.07 |
| Closest ink mask | 19.37 / 5.56 | 23.02 / 6.15 | 28.89 / 7.47 | 22.21 / 6.52 |
| Given the family key | 37.30 / 0.15 | 62.06 / 2.93 | 70.95 / 4.10 | 61.02 / 3.07 |
| Copy the annotated phonetic, supported cases only | 26.11 / — | 43.84 / — | 55.67 / — | 45.29 / — |
| Original pooled reader, 60 epochs | 29.21 / 9.96 | 53.49 / 19.03 | 61.59 / 21.52 | 52.19 / 18.21 |
| Spatial attention reader, 60 epochs | 26.98 / 7.91 | 50.79 / 16.54 | 58.89 / 18.30 | 50.42 / 16.14 |
| Selected reader before adding memory | 33.81 / 12.45 | 60.48 / 20.94 | 68.25 / 23.13 | 57.63 / 19.51 |
| **Selected reader with memory** | **37.14 / 13.76** | **69.05 / 26.50** | **74.76 / 28.84** | **66.28 / 24.26** |

The family baseline falls back to training frequencies when its key has no support. Phonetic copy covers only 203 familiar-family glyphs and no held-out ones. The [selection rule](./technical-specification-v2.md#selection-and-final-evaluation) gives priority to primary top-five accuracy within familiar families. A second training seed gives very similar results. The gain over family lookup is clearest in the shortlist. At rank one the two are almost tied within familiar families.

For both Mandarin-only training seeds, the weighted vote on its own gives a similar shortlist. On held-out families, combining it with the classifier improves how closely confidence in the first guess tracks the chance that it is an attested reading.

**Held-out families can still share written components with training characters.** Family annotations are incomplete. Removing training neighbours that share uncommon written components largely removes the gain on this split. A separate [balanced role-swap test](./technical-specification-v2.md#balanced-role-swaps) is needed to tell whether the reader follows the phonetic when it appears on either side. The strict hand-audited split is empty. Human judgements remain unmeasured.

## What other supervision changed

We trained the same visual network on Cantonese alone, Middle Chinese alone and all three varieties together. Each variety has its own syllable inventory and classifier. Each head learns from the glyphs with readings for that variety. The heads share the visual encoder. We fitted each memory separately on training examples.

The table compares 160-epoch readers with the **same training seed**. Each cell counts top-five hits on familiar / held-out families. Mandarin uses the primary reading. Cantonese and Middle Chinese have no designated primary, so any listed reading counts. Compare across a row, since the labelled glyphs and inventories differ by language.

| Variety | Glyphs | Single language | Single language with memory | Joint with memory |
| --- | ---: | ---: | ---: | ---: |
| Mandarin | 630 / 683 | 373 / 146 | 434 / 188 | 421 / 178 |
| Cantonese | 585 / 634 | 354 / 111 | 389 / 147 | 404 / 156 |
| Middle Chinese | 408 / 431 | 227 / 53 | 259 / 68 | 255 / 80 |

Retrieval helped all three monolingual readers. Joint training produced strong Mandarin neighbours. Their fitted vote alone gave **446 / 187**. Adding the classifier reduced this to **421 / 178**. The vote alone had higher held-out calibration error than the selected Mandarin reader (13.6% against 3.4%). Its top-five advantage over that reader was uncertain on both splits when resampling whole families. The vote alone was a diagnostic outside model selection.

We also tried two Mandarin losses with the same extra projection, weight averaging and lower cosine scale cap. With memory, the primary-anchored loss gave 376 / 152 and membership loss gave 402 / 145. Both models retrieved fewer close phonetic relatives than the original model. This comparison cannot tell us which of the shared changes accounts for the difference. The pilot retains the original Mandarin set likelihood and exemplar mixture.

## Reader chosen for the pilot

On 14 December 2026 we chose **`exemplar-s2-latest`** from 22 checkpoints. Use the fitted Mandarin reader below for the pilot. Its parent is the final epoch of the 160-epoch pooled Mandarin run with seed `20261213`, whole-glyph compression and set likelihood. The fitted checkpoint contains both the classifier and the exemplar memory.

The [selection rule](./technical-specification-v2.md#selection-and-final-evaluation) ranks eligible checkpoints first by familiar-family primary top-five accuracy. The chosen checkpoint scored 435/630 on that split and 181/683 on held-out families. The first seed scored 434/630 and 188/683. The one-hit margin decided the choice under the rule. It gives little evidence of a real difference between the seeds.

The following paths are relative to the project root on the GPU host. The weights and validation report stay outside Git.

| Artefact | Path | SHA-256 |
| --- | --- | --- |
| Reader for inference | `runs/20261214-034343-s2b1-fit-seed2-latest160/exemplar_checkpoint.pt` | `442a53ea01919a765b743141199a9bd99a0e210b885bbd7079503e7b827ef985` |
| Parent classifier | `runs/20261214-031352-s2-squeeze160-seed2/latest.pt` | `5ea71c8d10bcadc35d0aa4b83163c1e648c1b7afc5a6aa7bd1aaaa92bb1f9e9f` |
| Validation comparison | `runs/20261214-072715-s2b2-comparison/validation.json` | `ad87fb59e0f1aaa4f2ba821df7ee3a0ff51d5979a9230fe94db0588feada51f1` |

The comparison used the automatic split `g0-auto-1` with character table SHA-256 `46744efdaa6cdc65273f44513d53a0b3eee48706b88c438e2cb2a6c1df1d156b`. We froze the reader, comparison and curation rule before the [single G1 test evaluation](./reader-evaluation.md). The chosen reader recovered 67.17% of primary readings in its top five on familiar families, 22.16% on held-out families and 56.39% on untagged glyphs.

For the model-selected gallery, add the probabilities of the five highest-ranked syllables. Retain the glyph if their sum is at least `0.7940495014190674`. On familiar test families this retained 173 of 597 labelled glyphs, with at least one attested reading among the five for 158. [Coverage fell sharply on held-out families](./reader-evaluation.md#confidence-and-coverage). Keep unfiltered examples for comparison.

## Scope and implementation

The pilot uses Mandarin only. Spatial attention, the fixed 32-dimensional syllable embedding, hierarchical loss and additional language heads are separate experiments. The current mixture ranks its fixed inventory. Scoring an unattested syllable would require a separate use of the classifier. The generator and reader share no learned weights.

See the [training and fitting commands](./development-environment.md#reproducing-the-selected-mandarin-reader), [pooled encoder](../sdmd/model/pooled_reader.py), [shared backbone](../sdmd/model/reader.py), [syllable classifier](../sdmd/model/phonology_head.py), [memory fitting](../tools/fit_exemplar_readout.py) and [prediction code](../sdmd/model/exemplar_reader.py).
