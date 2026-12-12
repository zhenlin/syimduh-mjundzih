# `syimduh-mjundzih` (深度文字) documentation

Technical design documents and historical retrospectives for `syimduh-mjundzih`, an experiment in using deep learning to hallucinate novel Chinese characters and assign linguistically plausible Sinitic readings.

## Index

- [2021 prototype retrospective](./2021-prototype-retrospective.md) — Post-mortem diagnosis of the original June–July 2021 prototype (`sdmd` v0): dataset construction, phonological decomposition, why the convolutional pixel-BCE VAE produced smooth morphs (`morph.gif`, morphing `文 → 女`) rather than crisp novel characters, and why the 5-head marginal reading classifier failed to generalise.
- [Architecture v2: hallucinating Chinese characters and plausible readings](./architecture-v2.md) — Design and rationale: staged regimes from controlled recombination (Regime A pilot) to dreamed components (Regime B), a shared phonological feature schema with structured scores over attested syllables, `128×128` signed distance field (SDF) flow matching, a three-slot spatial reader with role-swap testing, leakage-aware splits, and evaluation by blinded human review.
- [Technical specification v2](./technical-specification-v2.md) — Implementation specification: tensor and SDF conventions, module layout, hardware budget, data licences, Mandarin/Cantonese/Middle Chinese schemas with the Qieyun join audit, variant- and family-aware splits with quarantine, SDF round-trip metrics, model architectures and losses, reading baselines and ablations, curation and coinage evaluation, blinded review protocol, and the Regime A pilot.
- [Development environment and remote execution](./development-environment.md) — uv-managed Python environment shared by the local machine and a Linux GPU host, data placement, and the `tools/remote.py` workflow for synchronising code, running GPU jobs with provenance, and pulling results back.
