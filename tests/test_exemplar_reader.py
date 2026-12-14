"""Unit and synthetic pipeline tests for the exemplar-augmented reader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from sdmd.model.exemplar_reader import ExemplarAugmentedReader
from sdmd.phonology.inventory import write_inventories
from sdmd.types import ReaderOutput, SyllableInventorySpec
from tools import eval_baselines, eval_reader, fit_exemplar_readout, train_reader


class _StubBaseReader(nn.Module):
    """Minimal deterministic reader exposing fixed embeddings and logits."""

    def __init__(self, z_phon: torch.Tensor, raw_logits: torch.Tensor) -> None:
        super().__init__()
        self.backbone = nn.Identity()
        self.heads = nn.ModuleDict({"mandarin": nn.Linear(256, raw_logits.shape[-1])})
        self.spatial = False
        self.supervision = "reading-only"
        self.register_buffer("_z", z_phon.clone())
        self.register_buffer("_logits", raw_logits.clone())

    def forward(self, sdf: torch.Tensor) -> ReaderOutput:
        b = sdf.shape[0]
        z = self._z[:b]
        logits = self._logits[:b]
        return ReaderOutput(
            z_phon=z,
            z_sem=None,
            pooled=z,
            attn_maps=None,
            logits={"mandarin": logits},
            strokes=torch.zeros((b,), dtype=torch.float32, device=sdf.device),
        )


def _synthetic_dataset(root: Path, *, corrupt_val: bool = False) -> tuple[Path, Path]:
    data_dir = root / "processed"
    data_dir.mkdir(parents=True)
    inventory = SyllableInventorySpec(
        variety="mandarin",
        syllables=("mā", "bā", "dā", "gā"),
        feature_names=("initial_idx", "rime_idx", "tone_idx"),
        feature_cardinalities=(4, 1, 1),
        feature_table=torch.tensor(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
            dtype=torch.int64,
        ),
    )
    write_inventories({"mandarin": inventory}, data_dir)

    # Create 8 training rows across 6 clusters and 2 families (plus 1 unlabelled
    # training row), 2 val_in rows, and 2 val_ood rows with distinct clusters.
    specs = [
        # (cp, cluster_id, family_key, family_tags, split, sylls, primary)
        (0x4E00, 100, "fam_a", ["fam_a"], "train", [0], 0),
        (0x4E01, 100, "fam_a", ["fam_a"], "train", [0, 1], 0),
        (0x4E02, 101, "fam_a", ["fam_a"], "train", [0], 0),
        (0x4E03, 102, "fam_a", ["fam_a"], "train", [0], -1),
        (0x4E04, 103, "fam_b", ["fam_b"], "train", [1], 1),
        (0x4E05, 104, "fam_b", ["fam_b"], "train", [1], 1),
        (0x4E06, 105, "fam_b", ["fam_b"], "train", [2], 2),
        (0x4E07, 106, "none:106", [], "train", [], -1),
        (0x4E10, 200, "fam_a", ["fam_a"], "val_in", [0], 0),
        (0x4E11, 201, "fam_b", ["fam_b"], "val_in", [1], 1),
        (0x4E20, 300, "fam_c", ["fam_c"], "val_ood", [2], 2),
        (0x4E21, 301, "fam_d", ["fam_d"], "val_ood", [3], 3),
    ]
    rows = []
    for index, (cp, cid, fkey, ftags, split, sylls, primary) in enumerate(specs):
        cache_idx = index
        row_sylls = sylls
        if corrupt_val and split != "train":
            cache_idx = -999
            row_sylls = [999]
        rows.append({
            "codepoint": cp,
            "char": chr(cp),
            "glyph_cache_idx": cache_idx,
            "variant_cluster_id": cid,
            "family_key": fkey,
            "family_tags": ftags,
            "split": split,
            "radical_idx": -1,
            "total_strokes": None,
            "mandarin_syll_idxs": row_sylls,
            "mandarin_primary_idx": primary,
            "cantonese_syll_idxs": [],
            "mc_syll_idxs": [],
            "mmah_semantic": None,
            "mmah_phonetic": None,
        })
    pq.write_table(pa.Table.from_pylist(rows), data_dir / "characters_v2.parquet")

    sdf_cache = root / "sdf"
    sdf = np.full((len(rows), 1, 128, 128), -1.0, dtype=np.float16)
    for index in range(len(rows)):
        y = 24 + (index % 6) * 10
        x = 24 + (index // 6) * 25
        sdf[index, 0, y : y + 18, x : x + 30] = 1.0
    sdf.tofile(f"{sdf_cache}.fp16.mmap")
    Path(f"{sdf_cache}.meta.json").write_text(
        json.dumps({
            "shape": list(sdf.shape),
            "dtype": "float16",
            "codepoints": [row["codepoint"] for row in rows],
        }),
        encoding="utf-8",
    )
    return data_dir, sdf_cache


def _train_pooled_checkpoint(data_dir: Path, sdf_cache: Path, out_dir: Path) -> Path:
    args = train_reader._parser().parse_args([
        "--model", "pooled",
        "--languages", "mandarin",
        "--supervision", "reading-only",
        "--reading-loss", "set",
        "--data-dir", str(data_dir),
        "--sdf-cache", str(sdf_cache),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--seed", "407",
        "--epochs", "1",
        "--batch-size", "4",
        "--learning-rate", "0.0003",
        "--weight-decay", "0.02",
    ])
    trained = train_reader.run(args)
    return Path(trained["best"])


@pytest.mark.parametrize("variety,joint", [("cantonese", False), ("middle_chinese", False), ("mandarin", True)])
def test_monolingual_and_joint_memory_validation(tmp_path, variety, joint):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        data, sdf = _synthetic_dataset(tmp_path)
        extra = {}
        for language, labels in {
            "cantonese": ("maa1", "baa1", "daa1", "gaa1"),
            "middle_chinese": ("明三C文平", "端一東平", "知三東平", "來三鍾平"),
        }.items():
            extra[language] = SyllableInventorySpec(
                variety=language, syllables=labels, feature_names=("initial_idx", "tone_idx"),
                feature_cardinalities=(4, 1), feature_table=torch.tensor([[i, 0] for i in range(4)]),
            )
        write_inventories(extra, data)
        table = data / "characters_v2.parquet"
        rows = pq.read_table(table).to_pylist()
        for row in rows:
            row["cantonese_syll_idxs"] = [3, 1]
            row["mc_syll_idxs"] = [0, 2]
        pq.write_table(pa.Table.from_pylist(rows), table)
        languages = ["mandarin", *extra] if joint else [variety]
        common = ["--data-dir", str(data), "--sdf-cache", str(sdf), "--device", "cpu", "--batch-size", "4"]
        train = train_reader._parser().parse_args([
            *common, "--out-dir", str(tmp_path / "base"), "--languages", *languages,
            "--model", "pooled", "--epochs", "1", "--max-temperature", "25", "--post-pool-mlp",
        ])
        result = train_reader.run(train)
        info = json.loads(Path(result["summary"]).read_text())
        assert info["score_language"] == variety
        assert info["score_metric"] == ("primary_top5" if joint else "any_attested_top5")
        fit = fit_exemplar_readout._parser().parse_args([
            *common, "--out-dir", str(tmp_path / "fit"), "--checkpoint", result["latest"], "--variety", variety,
        ])
        summary = fit_exemplar_readout.run(fit)
        assert summary["fit_metric"] == info["score_metric"]
        checkpoint = Path(summary["exemplar_checkpoint"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert set(state["inventories"]) == set(languages)
        if not joint:
            assert summary["train_rows_primary_valid"] == 0
            assert "any_attested_top5" in summary["metrics"]["clean"]["loco_after"]
            assert summary["fitted_hyperparameters"]["beta"] == 1
            vote = state["model_state"]["exemplar_probs"][0]
            torch.testing.assert_close(vote, torch.tensor([.0, .5, .0, .5] if variety == "cantonese"
                                                         else [.5, .0, .5, .0]))
        baselines = eval_baselines.run_baselines(
            data_dir=data, table_path=table, sdf_cache=sdf, splits=("val_in", "val_ood"),
            languages=languages, device="cpu",
        )
        baseline_path = tmp_path / "baselines.json"
        baseline_path.write_text(json.dumps(baselines))
        args = eval_reader._parser().parse_args([
            *common, "--baseline-results", str(baseline_path), "--diagnostic-only",
            "--compare", f"base={result['latest']}", f"exemplar={checkpoint}",
        ])
        report = eval_reader._comparison(args)
        assert "selected_model" not in report
        for split in ("val_in", "val_ood"):
            for lang in languages:
                metrics = report["splits"][split][lang]["exemplar"]["metrics"]
                assert metrics["n"] == 2
                if lang != "mandarin":
                    assert metrics["primary_n"] == 0 and metrics["primary_top5"] is None
                if lang != variety:
                    assert metrics == report["splits"][split][lang]["base"]["metrics"]
        args.diagnostic_only = False
        if not joint:
            with pytest.raises(ValueError, match="selection requires Mandarin"):
                eval_reader._comparison(args)
    finally:
        torch.set_num_threads(old_threads)


def test_set_scoring_ignores_zero_support_and_padding():
    probs = torch.tensor([[.75, .25, 0.], [.25, .25, .5]])
    targets = torch.tensor([[2, -1], [0, 2]])
    metrics = fit_exemplar_readout._score_reading_probs(probs, targets, device=torch.device("cpu"))
    assert metrics["top1_hits"] == metrics["top5_hits"] == 1
    assert metrics["nll"] == pytest.approx(-(np.log(1e-12) + np.log(.75)) / 2)


def test_exemplar_reader_contract_and_convex_mixture():
    z = torch.zeros((2, 256), dtype=torch.float32)
    z[0, 0] = 1.0
    z[1, 1] = 1.0
    raw_logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
    base = _StubBaseReader(z, raw_logits)
    reader = ExemplarAugmentedReader(base, num_clusters=2, num_syllables=3, variety="mandarin")
    assert reader.heads is base.heads
    assert reader.backbone is base.backbone
    assert reader.spatial is False
    assert reader.supervision == "reading-only"

    with torch.no_grad():
        c0 = torch.zeros(256)
        c0[0] = 1.0
        c1 = torch.zeros(256)
        c1[1] = 1.0
        reader.exemplar_centroids.copy_(torch.stack([c0, c1]))
        reader.exemplar_probs.copy_(torch.tensor([[0.0, 0.8, 0.2], [0.5, 0.0, 0.5]]))
        reader.head_temperature.fill_(1.5)
        reader.mem_temperature.fill_(10.0)
        reader.gate_threshold.fill_(0.5)
        reader.gate_slope.fill_(8.0)
        reader.alpha_min.fill_(0.1)
        reader.alpha_max.fill_(0.7)
        reader.top_k.fill_(2)

    sdf = torch.zeros((2, 1, 128, 128), dtype=torch.float32)
    out = reader(sdf)
    assert isinstance(out, ReaderOutput)
    assert out.z_phon.shape == (2, 256)
    assert out.pooled.shape == (2, 256)
    assert out.logits["mandarin"].shape == (2, 3)

    probs = F.softmax(out.logits["mandarin"], dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)

    p_head = F.softmax(raw_logits / 1.5, dim=-1)
    sims = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    weights = F.softmax(10.0 * sims, dim=-1)
    p_mem = weights @ reader.exemplar_probs
    gate = torch.sigmoid(8.0 * (torch.tensor([1.0, 1.0]) - 0.5))
    alpha = (0.1 + 0.6 * gate).unsqueeze(-1)
    expected = (1.0 - alpha) * p_head + alpha * p_mem
    assert torch.allclose(probs, expected, atol=1e-6)


def test_exemplar_reader_identity_fallbacks_and_validation():
    z = torch.randn((2, 256), dtype=torch.float32)
    raw_logits = torch.tensor([[1.5, -0.5, 0.2], [-1.0, 0.4, 2.1]], dtype=torch.float32)
    base = _StubBaseReader(z, raw_logits)
    sdf = torch.zeros((2, 1, 128, 128), dtype=torch.float32)

    with pytest.raises(ValueError, match="num_clusters"):
        ExemplarAugmentedReader(base, num_clusters=-1, num_syllables=3)
    with pytest.raises(ValueError, match="num_syllables"):
        ExemplarAugmentedReader(base, num_clusters=1, num_syllables=0)
    with pytest.raises(ValueError, match="variety"):
        ExemplarAugmentedReader(base, num_clusters=1, num_syllables=3, variety="cantonese")

    zero_clusters = ExemplarAugmentedReader(base, num_clusters=0, num_syllables=3)
    out_zero_c = zero_clusters(sdf)
    assert torch.allclose(
        F.softmax(out_zero_c.logits["mandarin"], dim=-1),
        F.softmax(raw_logits, dim=-1),
        atol=1e-6,
    )

    zero_alpha = ExemplarAugmentedReader(base, num_clusters=2, num_syllables=3)
    with torch.no_grad():
        zero_alpha.alpha_min.fill_(0.0)
        zero_alpha.alpha_max.fill_(0.0)
    out_zero_a = zero_alpha(sdf)
    assert torch.allclose(
        F.softmax(out_zero_a.logits["mandarin"], dim=-1),
        F.softmax(raw_logits, dim=-1),
        atol=1e-6,
    )


def test_exemplar_reader_similarity_gate_monotonicity():
    c0 = torch.zeros(256)
    c0[0] = 1.0
    c1 = torch.zeros(256)
    c1[1] = 1.0

    # Sweep query angle from orthogonal (cos=0) to aligned with c0 (cos=1).
    thetas = torch.linspace(torch.pi / 2, 0.0, steps=5)
    queries = torch.zeros((5, 256))
    queries[:, 0] = torch.cos(thetas)
    queries[:, 2] = torch.sin(thetas)

    raw_logits = torch.tensor([[3.0, -2.0]] * 5, dtype=torch.float32)
    base = _StubBaseReader(queries, raw_logits)
    reader = ExemplarAugmentedReader(base, num_clusters=2, num_syllables=2)
    with torch.no_grad():
        reader.exemplar_centroids.copy_(torch.stack([c0, c1]))
        reader.exemplar_probs.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        reader.mem_temperature.fill_(20.0)
        reader.gate_threshold.fill_(0.5)
        reader.gate_slope.fill_(10.0)
        reader.alpha_min.fill_(0.0)
        reader.alpha_max.fill_(0.8)
        reader.top_k.fill_(2)

    probs = F.softmax(reader(torch.zeros((5, 1, 128, 128))).logits["mandarin"], dim=-1)
    # Cluster 0 places all mass on syllable 1; moving closer to c0 increases p(syllable 1).
    assert torch.all(probs[1:, 1] > probs[:-1, 1])


def test_head_temperature_entropy_match():
    # Sharp logits have lower entropy at T=1.0 than target_entropy, so bisection finds T > 1.
    sharp_logits = torch.tensor([[6.0, 0.0, -2.0, -3.0], [5.0, 1.0, -1.0, -2.0]], dtype=torch.float32)
    target_entropy = 1.0
    t_sharp = fit_exemplar_readout._fit_head_temperature_entropy_match(sharp_logits, target_entropy)
    assert 1.0 < t_sharp < 10.0
    matched_entropy = fit_exemplar_readout._head_entropy(sharp_logits, t_sharp)
    assert abs(matched_entropy - target_entropy) < 1e-4

    # High-entropy (flat) logits already exceed target_entropy at T=1.0, clamping to 1.0.
    flat_logits = torch.zeros((2, 4), dtype=torch.float32)
    t_flat = fit_exemplar_readout._fit_head_temperature_entropy_match(flat_logits, 0.5)
    assert t_flat == 1.0


def test_fit_exemplar_readout_pipeline_and_eval_compare(tmp_path, monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        data_dir, sdf_cache = _synthetic_dataset(tmp_path)
        base_ckpt = _train_pooled_checkpoint(data_dir, sdf_cache, tmp_path / "base_run")

        # Spy on pq.read_table to guarantee only split == "train" is queried on the split table.
        seen_table_filters = []
        real_read_table = pq.read_table

        def _guarded_read_table(source, *args, **kwargs):
            if Path(source).name == "characters_v2.parquet":
                seen_table_filters.append(kwargs.get("filters"))
            return real_read_table(source, *args, **kwargs)

        monkeypatch.setattr(fit_exemplar_readout.pq, "read_table", _guarded_read_table)

        fit_dir = tmp_path / "exemplar_run"
        fit_args = fit_exemplar_readout._parser().parse_args([
            "--checkpoint", str(base_ckpt),
            "--data-dir", str(data_dir),
            "--sdf-cache", str(sdf_cache),
            "--out-dir", str(fit_dir),
            "--device", "cpu",
            "--batch-size", "4",
            "--seed", "407",
        ])
        summary = fit_exemplar_readout.run(fit_args)

        assert seen_table_filters == [[("split", "==", "train")]]
        exemplar_ckpt = fit_dir / "exemplar_checkpoint.pt"
        summary_path = fit_dir / "fit_summary.json"
        assert exemplar_ckpt.is_file()
        assert summary_path.is_file()

        summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        assert set(summary_doc["metrics"]) == {"clean"}
        assert set(summary_doc["metrics"]["clean"]) == {
            "before_raw",
            "before_calibrated",
            "loco_after",
            "lofo_after",
            "target_loco_entropy_nats",
            "calibrated_head_entropy_nats",
        }
        assert summary_doc["fitted_hyperparameters"]["alpha_min"] == 0.0
        assert summary_doc["fitted_hyperparameters"]["alpha_max"] == 1.0
        assert summary_doc["similarity_quantiles"]["eligible_rows"] == 7
        assert summary_doc["similarity_quantiles"]["s_in"] is not None
        assert summary_doc["similarity_quantiles"]["s_ood"] is not None
        assert summary_doc["elapsed_seconds"] >= 0.0

        # Only the 6 labelled train clusters (100..105) must enter the bank;
        # val_in (200, 201), val_ood (300, 301), and unlabelled train (106) are excluded.
        assert summary["num_clusters"] == 6
        saved = torch.load(exemplar_ckpt, map_location="cpu", weights_only=False)
        assert saved["config"]["exemplar"]["variety"] == "mandarin"
        assert saved["config"]["exemplar"]["num_clusters"] == 6
        assert saved["config"]["exemplar"]["parent_checkpoint_sha256"] == hashlib.sha256(base_ckpt.read_bytes()).hexdigest()

        # Evaluate exemplar checkpoint via evaluate_checkpoint on val_in and val_ood.
        val_in_res = eval_reader.evaluate_checkpoint(
            exemplar_ckpt, split="val_in", data_dir=data_dir, sdf_cache=sdf_cache,
            device="cpu", batch_size=4, seed=407,
        )
        assert val_in_res["metrics"]["mandarin"]["n"] == 2
        assert val_in_res["metrics"]["mandarin"]["primary_n"] == 2
        val_ood_res = eval_reader.evaluate_checkpoint(
            exemplar_ckpt, split="val_ood", data_dir=data_dir, sdf_cache=sdf_cache,
            device="cpu", batch_size=4, seed=407,
        )
        assert val_ood_res["metrics"]["mandarin"]["n"] == 2

        # Run baselines and eval_reader --compare with base and exemplar checkpoints.
        baselines = eval_baselines.run_baselines(
            data_dir=data_dir,
            table_path=data_dir / "characters_v2.parquet",
            sdf_cache=sdf_cache,
            splits=("val_in", "val_ood"),
            languages=("mandarin",),
            device="cpu",
        )
        baselines_path = tmp_path / "baselines.json"
        baselines_path.write_text(json.dumps(baselines), encoding="utf-8")

        compare_out = tmp_path / "compare.json"
        compare_args = eval_reader._parser().parse_args([
            "--compare",
            f"pooled={base_ckpt}",
            f"exemplar={exemplar_ckpt}",
            "--baseline-results", str(baselines_path),
            "--data-dir", str(data_dir),
            "--sdf-cache", str(sdf_cache),
            "--device", "cpu",
            "--batch-size", "4",
            "--out", str(compare_out),
        ])
        comparison = eval_reader._comparison(compare_args)
        assert "exemplar" in comparison["splits"]["val_in"]["mandarin"]
        assert "exemplar" in comparison["splits"]["val_ood"]["mandarin"]
        assert "selected_model" in comparison
        assert comparison["selection_results"]["val_in"]["exemplar"] is not None
        assert comparison["selection_results"]["val_ood"]["exemplar"] is not None
        assert comparison["checkpoints"]["exemplar"]["sha256"] == hashlib.sha256(exemplar_ckpt.read_bytes()).hexdigest()
    finally:
        torch.set_num_threads(old_threads)


def test_fit_exemplar_never_touches_val_rows_even_if_poisoned(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        clean_dir, clean_sdf = _synthetic_dataset(tmp_path / "clean", corrupt_val=False)
        base_ckpt = _train_pooled_checkpoint(clean_dir, clean_sdf, tmp_path / "base_run")

        # Build an identical split table except val_in/val_ood have invalid sentinel values,
        # and update the checkpoint split_sha256 to match that table's hash.
        poison_dir, poison_sdf = _synthetic_dataset(tmp_path / "poison", corrupt_val=True)
        poison_hash = hashlib.sha256((poison_dir / "characters_v2.parquet").read_bytes()).hexdigest()
        state = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        state["split_sha256"] = poison_hash
        poison_ckpt = tmp_path / "poison_base.pt"
        torch.save(state, poison_ckpt)

        fit_clean = fit_exemplar_readout.run(fit_exemplar_readout._parser().parse_args([
            "--checkpoint", str(base_ckpt),
            "--data-dir", str(clean_dir),
            "--sdf-cache", str(clean_sdf),
            "--out-dir", str(tmp_path / "out_clean"),
            "--device", "cpu",
            "--batch-size", "4",
            "--seed", "407",
        ]))
        fit_poison = fit_exemplar_readout.run(fit_exemplar_readout._parser().parse_args([
            "--checkpoint", str(poison_ckpt),
            "--data-dir", str(poison_dir),
            "--sdf-cache", str(poison_sdf),
            "--out-dir", str(tmp_path / "out_poison"),
            "--device", "cpu",
            "--batch-size", "4",
            "--seed", "407",
        ]))
        assert fit_clean["fitted_hyperparameters"] == fit_poison["fitted_hyperparameters"]
    finally:
        torch.set_num_threads(old_threads)


def test_fit_exemplar_rejects_mismatched_split_sha256(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        data_dir, sdf_cache = _synthetic_dataset(tmp_path)
        base_ckpt = _train_pooled_checkpoint(data_dir, sdf_cache, tmp_path / "base_run")

        # 1. Manifest split_sha256 mismatch.
        bad_manifest = tmp_path / "bad_manifest.json"
        bad_manifest.write_text(json.dumps({"split_sha256": "0" * 64}), encoding="utf-8")
        with pytest.raises(ValueError, match="split SHA-256"):
            fit_exemplar_readout.run(fit_exemplar_readout._parser().parse_args([
                "--checkpoint", str(base_ckpt),
                "--data-dir", str(data_dir),
                "--sdf-cache", str(sdf_cache),
                "--split-manifest", str(bad_manifest),
                "--out-dir", str(tmp_path / "out_manifest"),
                "--device", "cpu",
            ]))

        # 2. Checkpoint split_sha256 mismatch.
        state = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        state["split_sha256"] = "f" * 64
        bad_ckpt = tmp_path / "bad_ckpt.pt"
        torch.save(state, bad_ckpt)
        with pytest.raises(ValueError, match="split hash"):
            fit_exemplar_readout.run(fit_exemplar_readout._parser().parse_args([
                "--checkpoint", str(bad_ckpt),
                "--data-dir", str(data_dir),
                "--sdf-cache", str(sdf_cache),
                "--out-dir", str(tmp_path / "out_ckpt"),
                "--device", "cpu",
            ]))
    finally:
        torch.set_num_threads(old_threads)
