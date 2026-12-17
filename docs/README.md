# `syimduh-mjundzih` (深度文字) documentation

Technical design documents and historical retrospectives for `syimduh-mjundzih`, an experiment in using deep learning to hallucinate novel Chinese characters and assign linguistically plausible Sinitic readings.

## Index

- [How the Mandarin reader works](./mandarin-reader.md) follows a glyph through the selected reader, explains how it learns from examples and summarises the validation evidence and its limits.
- [G1 reader evaluation](./reader-evaluation.md) reports the frozen confidence cutoff, test performance, coverage and all locked reader comparisons.
- [2021 prototype retrospective](./2021-prototype-retrospective.md) — Post-mortem diagnosis of the original June–July 2021 prototype (`sdmd` v0): dataset construction, phonological decomposition, why the convolutional pixel-BCE VAE produced smooth morphs (`morph.gif`, morphing `文 → 女`) rather than crisp novel characters, and why the 5-head marginal reading classifier failed to generalise.
- [Architecture v2](./architecture-v2.md) explains controlled recombination, image generation, structured syllable scores and the experiments that distinguish learnt phonetic cues from supplied annotations.
- [Technical specification v2](./technical-specification-v2.md) defines the data, interfaces, resource budget, validation-only model selection, balanced role swaps, automatic evaluation and optional blinded review.
- [Structural reader and ranking of generated glyphs](./structural-reader.md) records the failed attempts to discover components without labels, the IDS-trained reader that passed its gate and the blind reviews of glyphs it ranked.
- [Tentative v3 research programme](./research-programme-v3.md) sets out resource-limited studies of visual learning, comparative orthography, naming, historical correspondences and generation. It adds no prerequisites to v2.
- [Development environment and remote execution](./development-environment.md) — uv-managed Python environment shared by the local machine and a Linux GPU host, data placement, and the `tools/remote.py` workflow for synchronising code, running GPU jobs with provenance, and pulling results back.
