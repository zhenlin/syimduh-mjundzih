# 2021 prototype retrospective (`sdmd` v0)

## 1. Original goal and scope

The June–July 2021 prototype set out to perform two coupled tasks:

1. **Character hallucination**: Train a generative latent-variable model over Chinese character glyphs capable of synthesising novel, visually convincing pseudo-characters.
2. **Linguistically plausible reading assignment**: Train a reading predictor mapping any glyph—including unseen or hallucinated glyphs—to a plausible Sinitic phonological reading.

In practice, the prototype yielded a working latent-space glyph interpolator (`morph.gif`, morphing `文 → 女`, alongside later notebook runs such as `男 → 女`), whereas unconditional character sampling produced blurry "stroke soup" and reading prediction on held-out characters collapsed to near-uniform marginal distributions.

Notebook references below are 0-based cell indices in `Untitled-1.ipynb` (the order of `cells` in the file), not execution counts. The notebook and `morph.gif` were temporary work files and are not checked in.

---

## 2. What was built

### Data and phonology (`data/`, `tools/`, `sdmd/phonology/`)
- **Glyph rendering**: On-the-fly `384×384` 1-bit binary rasterisation (`PIL` `mode='1'`) from `SourceHanSansTC-Regular.otf` via `sdmd.model.dataset.TextRenderer`, with random translation (`±8 px`) and random square masking (`p = 0.5`, up to `96×96 px`) in `AugmentingDataset`.
- **Unihan extraction**: `tools/convert_unihan.py` and `tools/extract_unihan_data.py` parsed Unihan readings (`kMandarin`, `kHanyuPinyin`) and radical-stroke indices (`kRSUnicode`, `kRSKangXi`), with stubs prepared for Cantonese, Sino-Japanese, Sino-Korean, and Sino-Vietnamese.
- **Underlying Mandarin syllable parser**: `sdmd/phonology/mandarin/pinyin.py` normalised surface Pinyin spellings into underlying phonological representations (e.g., `ju → jü`, `iong → üong`, `ing → ieng`, `ong → ueng`, `iu → iou`, `ui → uei`, `un → uen`) decomposed across five categorical slots:
  - `initial` (22 classes: 21 consonant initials + zero initial)
  - `medial` (4 classes: `i`, `u`, `ü`, `∅`)
  - `nucleus` (5 classes: `a`, `e`, `ê`, `o`, `∅`)
  - `coda` (6 classes: `i`, `u`, `n`, `ng`, `r`, `∅`)
  - `tone` (5 classes: `0`–`4`)
- ***Xiesheng* motivation**: `data/mandarin-demo.csv` isolated 26 characters from the `咼` phonetic series (`剮, 咼, 喎, 堝, 媧, 楇, 撾, 歄, 渦, 煱, 瘑, 碢, 禍, 窩, 簻, 緺, 腡, 膼, 萵, 薖, 蝸, 諣, 過, 鍋, 鐹, 騧`), illustrating why syllable slots were factored: across a phonetic series, `medial` (`u`), `nucleus` (`o`/`a`), and `coda` (`∅`) remain nearly invariant even when `initial` (`g, k, h, ∅, zh, t, l`) and `tone` vary.

### Models (`sdmd/model/`, `tools/train_*.py`)
- **Generative model (`tools/train_autoencoder.py`)**: `SDMDAlexNetEncoder` (`384×384 → 256×6×6`) → `VAEEncoder` (`9216 → 512 → 256` Gaussian latent) → `VAEDecoder` (`256 → 512 → 9216` with output `ReLU`) → `SDMDAlexNetDecoder` (`256×6×6 → 384×384`), trained on `rs-unicode-primary.json` with `MultiScale2dELBoLoss` (pixel BCE summed across average-pooling scales `(1, 5, 17, 128, 192, 384)`), feature-matching MSE, and a denoising/inpainting consistency KL term.
- **Reading classifier (`tools/train_classifier.py`)**: `SDMDAlexNetEncoder` + `SDMDAlexNetClassifier` (`9216 → 4096 → 4096` MLP feeding 5 independent `LogSoftmax` heads trained with `MultiNLLLoss` on `mandarin-primary.json`, using `frequency-set.csv`'s 5,315 characters as the training split).

---

## 3. Root causes of failure

### A. Generative half: why sampling produced blurred stroke soup while morphing worked

1. **Pixel-wise BCE averages discrete structural uncertainty**:
   Chinese characters have discrete combinatorial topology (a box contains either 2 or 3 horizontal strokes; a vertical stroke sits at a sharp coordinate). Under factorised pixel-level BCE (even pooled across scales), any posterior or prior uncertainty over stroke count or stroke placement resolves to the *spatial expectation*—producing blurred ink clouds. Even reconstructing dense real characters (such as the central `缶` of `鬱` in `Untitled-1.ipynb` Cell 34) exhibits heavy interior smearing.
2. **Posterior collapse and non-Gaussian active latent manifold**:
   Inspecting `sample_latent_log_sigma` across the 256 latent dimensions (`Untitled-1.ipynb` Cells 32 and 39) shows classic bimodal collapse: roughly half of the dimensions collapse near the prior (`σ ≈ 0.75–0.90`), whilst active dimensions concentrate tightly (`σ ≈ 0.05`) with strong inter-coordinate correlations. Sampling coordinates independently from $\mathcal{N}(0, I)$—or even bootstrapping coordinates independently from the empirical marginal `sample_latent_mu.flatten()` (Cell 40)—breaks inter-coordinate structure and lands off the character manifold (Cell 42). By contrast, convex combinations of two real character latents (such as `文 → 女` in `morph.gif`, or `男 → 女` in `Untitled-1.ipynb` Cells 43–44) stay close enough to the manifold to produce smooth ink-field transitions.
3. **Spatial bottleneck and skipped unpooling**:
   - `SDMDAlexNetEncoder` downsamples `384×384` with a coarse `11×11, stride=4` first layer and three max-pooling stages into `6×6`, then passes through a narrow `512`-unit dense hidden layer (`VAEEncoder` / `VAEDecoder`), discarding fine stroke geometry.
   - `VAEDecoder` ends with `nn.ReLU(inplace=True)` (`sdmd/model/vae.py:47`), truncating negative pre-activations.
   - `SDMDAlexNetDecoder` defines `self.unpool` (`6×6 → 10×10` transposed convolution, `sdmd/model/alexnet.py:54-58`) but omits it in `forward` (`alexnet.py:75-77`), jumping straight from `6×6` to `22×22` via nearest-neighbour `nn.Upsample`.

### B. Linguistic half: why the reading classifier stalled

1. **Truncated-identity initialisation bottleneck**:
   In `SDMDAlexNetClassifier` (`sdmd/model/alexnet.py:84-96`), rectangular linear layers `(9216 → 4096)` and `(4096 → num_classes)` are initialised with `nn.init.eye_`. On a `(num_classes, 4096)` matrix where `num_classes ≤ 22`, `eye_` sets columns `22..4095` identically to zero (and columns `4096..9215` of the first layer to zero). At initialisation, gradients can only flow through the first ~22 of 9,216 spatial-channel encoder outputs, compounded by `Dropout2d(0.5)`, `ReLU`, no normalisation layers, and aggressive `lr = 0.1, momentum = 0.9` SGD.
2. **Premature emergency-rollback criterion**:
   Both `tools/train_classifier.py:325-333` and `tools/train_autoencoder.py:291-299` trigger an emergency stop once `len(est_losses) >= 20` whenever `4 * est_loss_rank >= len(est_losses)`, where `est_loss_rank` counts prior epochs with lower loss than the current epoch. Any noisy epoch worse than just 25% of historical epochs (for example, 5 recent epochs out of 20) immediately aborts training, preventing `ReduceLROnPlateau(patience=8)` from decaying the learning rate.
3. **Conditionally independent marginal heads cannot represent multimodal readings or phonotactics**:
   Predicting $P(I \mid x) P(M \mid x) P(N \mid x) P(C \mid x) P(T \mid x)$ via five separate heads has two structural flaws:
   - **Phonotactic invalidity**: Independent argmax or sampling permits illegal Mandarin syllables (`*ging`, `*fuang`, `*jua`).
   - **Mode averaging**: Most unseen characters (e.g., `𤧛 = ⿰王帝` in Cell 23) contain at least two recognisable components with distinct standalone readings (`王 wáng` vs `帝 dì`), or belong to a phonetic series with discrete alternations (`guō` vs `zhuā`). Independent marginals average probability mass across competing syllables instead of outputting a coherent distribution over complete valid syllables.
4. **Global spatial pooling obscures semantic vs phonetic roles**:
   Flattening the `6×6` grid into an MLP without 2D positional attention treats components symmetrically regardless of layout, whereas whether a component acts as semantic radical (意符) or phonetic (聲符) is strongly determined by its 2D structural position (`⿰`, `⿱`, `⿸`, `⿴`).
5. **Small high-frequency training split and Modern Mandarin sound changes**:
   - Training on `frequency-set.csv` (5,315 characters) starves the model of *xiesheng* series density: frequent characters disproportionately include ancient pictographs and ideographs (象形/指事/會意), leaving only ~3–4 training examples per phonetic component on average.
   - Modern Mandarin alone obscures regular phonetic series behind conditioned historical splits and mergers (velar and alveolar palatalisation before high front vowels, loss of `-p/-t/-k` entering-tone codas, and voiced-initial devoicing).

### C. Missing bridge between the two halves

In v0, the autoencoder (`rs-unicode-primary.json`) and reading classifier (`mandarin-primary.json`) were trained independently with no shared phonological latent space, and feeding blurred VAE samples into a brittle pixel classifier could not yield calibrated readings.
