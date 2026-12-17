"""Offline CPU tests for the structural reader trainer.

The reader's timm ViT is replaced by a tiny stub through ``timm.create_model``, the
corpus is the invented fixture from ``test_structural_data``, and the evaluator is a
stub module, so nothing touches the network or the real validation code.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sdmd.glyph.cache import SDFCacheReader
from sdmd.model import structural_reader
from sdmd.structural_data import load_structural_data
from test_structural_data import Corpus, Glyph
from tools import train_structural as ts

SEED = 20261212
TINY_DIM = 12


class TinyBackbone(nn.Module):
    """A 14-pixel patch embedding with one class token, standing in for ViT-S/14."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed_dim = TINY_DIM
            self.num_prefix_tokens = 1
            self.proj = nn.Conv2d(3, TINY_DIM, kernel_size=14, stride=14)
            self.cls = nn.Parameter(torch.randn(1, 1, TINY_DIM) * 0.1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.proj(x).flatten(2).transpose(1, 2)
        prefix = self.cls.expand(x.shape[0], -1, -1) + patches.mean(dim=1, keepdim=True)
        return torch.cat([prefix, patches], dim=1)


@pytest.fixture(autouse=True)
def _no_run_dir(monkeypatch):
    monkeypatch.delenv("SDMD_RUN_DIR", raising=False)


@pytest.fixture(autouse=True)
def _unsaturated_sdf(monkeypatch):
    """The invented cache stores +-1, which saturates the 8 px coverage ramp and zeroes input gradients.

    Real SDFs are in units of 8 px and sit inside the ramp, so the fixture is scaled down
    to the same regime. This keeps the input-gradient checks meaningful.
    """
    original = ts._glyph_sdf
    monkeypatch.setattr(ts, "_glyph_sdf", lambda cache, indices: 0.02 * original(cache, indices))


@pytest.fixture
def stub_backbone(monkeypatch):
    """Pretrained and random initialisations get different stub weights, as the real ones do."""

    def create_model(name, *, pretrained, num_classes, img_size):
        return TinyBackbone(seed=1 if pretrained else 2)

    monkeypatch.setattr(structural_reader.timm, "create_model", create_model)


@pytest.fixture
def stub_eval(monkeypatch):
    """A stand-in for sdmd.eval.structural whose score follows the classifier weights."""
    module = ModuleType("sdmd.eval.structural")

    def validation_metrics(reader, data, sdf_lookup, *, device, batch_size=128):
        score = float(torch.tanh(reader.classifier.weight.detach().abs().mean()))
        return {"val_in": {"rows": len(data.rows_for("val_in"))}, "val_ood": {},
                "P": score, "F": score / 2, "selection_score": 0.6 * score + 0.4 * score / 2}

    def selection_key(metrics, epoch):
        return (metrics["selection_score"], metrics["F"], -epoch)

    module.validation_metrics = validation_metrics
    module.selection_key = selection_key
    monkeypatch.setitem(sys.modules, "sdmd.eval.structural", module)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    built = Corpus(tmp_path_factory.mktemp("structural_corpus"))
    built.build()
    return built


@pytest.fixture(scope="module")
def manifest(corpus) -> Path:
    return corpus.root / "out" / "manifest.json"


@pytest.fixture(scope="module")
def data(manifest):
    return load_structural_data(manifest)


def _args(corpus: Corpus, manifest: Path, out: Path, *extra: str):
    argv = ["--data", str(manifest), "--sdf-cache", str(corpus.sdf), "--device", "cpu",
            "--out-dir", str(out), *extra]
    return ts._parser().parse_args(argv)


def _run(corpus, manifest, out, *extra: str) -> dict:
    ts.run(_args(corpus, manifest, out, *extra))
    return out


def _summary(out: Path) -> dict:
    return json.loads((out / "training_summary.json").read_text(encoding="utf-8"))


def _metrics(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _assert_nested_equal(left, right, path: str = "") -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            _assert_nested_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _assert_nested_equal(a, b, f"{path}[{index}]")
    else:
        assert left == right, path


# Schedules, ordering and optimiser groups


def test_epoch_order_is_a_permutation_keyed_by_seed_and_epoch():
    first = ts._epoch_order(SEED, 1, 50)
    assert sorted(first.tolist()) == list(range(50))
    assert np.array_equal(first, ts._epoch_order(SEED, 1, 50))
    assert not np.array_equal(first, ts._epoch_order(SEED, 2, 50))
    assert not np.array_equal(first, ts._epoch_order(SEED + 1, 1, 50))


def test_batches_keep_the_last_short_batch():
    sizes = [len(batch) for batch in ts._epoch_batches(np.arange(10), 4)]
    assert sizes == [4, 4, 2]


def test_learning_rate_schedule_warms_up_then_decays_to_five_percent():
    total = 6216
    assert ts._warmup_updates(total) == 311
    assert ts._update_scale(1, total) == pytest.approx(1 / 311)
    assert ts._update_scale(311, total) == pytest.approx(1.0)
    assert ts._update_scale(total, total) == pytest.approx(0.05)
    decay = [ts._update_scale(step, total) for step in range(311, total + 1)]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(decay, decay[1:]))


def test_optimiser_groups_use_the_recipe_learning_rates_and_decay_rules(data):
    reader = ts._build_reader(data, SimpleNamespace(init="random", seed=SEED))
    optimizer = ts._optimizer(reader, torch.device("cpu"))
    betas = optimizer.param_groups[0]["betas"]
    assert tuple(betas) == (0.9, 0.999)
    by_name = {group["name"]: group for group in optimizer.param_groups}
    assert by_name["backbone"]["base_lr"] == pytest.approx(1e-4)
    assert by_name["head"]["base_lr"] == pytest.approx(5e-4)
    assert by_name["backbone"]["weight_decay"] == pytest.approx(0.05)
    no_decay = [group for group in optimizer.param_groups if group["name"].endswith("no-decay")]
    assert no_decay and all(group["weight_decay"] == 0.0 for group in no_decay)
    names = {id(p): n for n, p in reader.named_parameters()}
    for group in no_decay:
        for parameter in group["params"]:
            assert names[id(parameter)].endswith("bias") or parameter.ndim <= 1
    for group in optimizer.param_groups:
        if group not in no_decay:
            assert all(parameter.ndim > 1 for parameter in group["params"])


@pytest.mark.parametrize("argv", [
    ["--profile-steps", "5"],
    ["--max-steps", "3"],
    ["--microbatch", "65"],
    ["--overfit", "4", "--resume", "run/latest.pt"],
    ["--profile-steps", "20", "--overfit", "4"],
])
def test_invalid_flag_combinations_are_rejected(argv):
    base = ["--data", "m.json", "--init", "dino", "--objective", "full"]
    with pytest.raises(ValueError):
        ts._validate_args(ts._parser().parse_args(base + argv))


def test_overfit_defaults_to_the_full_objective_and_400_steps():
    args = ts._parser().parse_args(["--data", "m.json", "--init", "random", "--objective", "mixed",
                                    "--overfit", "32"])
    ts._validate_args(args)
    assert args.objective == "full"
    assert args.objective_requested == "mixed"
    assert args.max_steps == 400


# Starting weights, data and trainability


def test_arms_share_initial_weights_and_random_init_differs(corpus, manifest, stub_backbone, stub_eval,
                                                            tmp_path):
    runs = {}
    for name, init, objective in [("A", "dino", "full"), ("B", "dino", "mixed"),
                                  ("C", "random", "full"), ("D", "random", "mixed")]:
        out = _run(corpus, manifest, tmp_path / name, "--init", init, "--objective", objective,
                   "--epochs", "2")
        runs[name] = _summary(out)
    assert runs["A"]["initial_hashes"] == runs["B"]["initial_hashes"]
    assert runs["C"]["initial_hashes"] == runs["D"]["initial_hashes"]
    assert runs["A"]["initial_hashes"]["backbone_sha256"] != runs["C"]["initial_hashes"]["backbone_sha256"]
    assert runs["A"]["initial_hashes"]["head_sha256"] == runs["C"]["initial_hashes"]["head_sha256"]
    # Same glyphs in the same order, whatever the objective.
    order = lambda out: [r["order_sha256"] for r in _metrics(out) if r["event"] == "epoch_start"]  # noqa: E731
    assert order(tmp_path / "A") == order(tmp_path / "B")
    assert len(set(order(tmp_path / "A"))) == 2


def test_backbone_is_trained_with_the_reader(corpus, manifest, stub_backbone, stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "train", "--init", "dino", "--objective", "full", "--epochs", "1")
    summary = _summary(out)
    state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)["model"]
    backbone = {k: v for k, v in state.items() if k.startswith("backbone.")}
    assert ts._state_sha256(backbone) != summary["initial_hashes"]["backbone_sha256"]


def test_excluded_rows_are_counted_and_missing_or_malformed_skipped(corpus, manifest, stub_backbone,
                                                                    stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "count", "--init", "dino", "--objective", "mixed", "--epochs", "1")
    summary = _summary(out)
    assert summary["excluded_rows"] == {"missing": 1, "malformed": 1}
    assert summary["training_rows"] == 21


def test_mixed_objective_samples_partial_queries_and_full_keeps_full_trees(corpus, manifest, stub_backbone,
                                                                           stub_eval, tmp_path):
    full = _run(corpus, manifest, tmp_path / "full", "--init", "dino", "--objective", "full", "--epochs", "2")
    mixed = _run(corpus, manifest, tmp_path / "mixed", "--init", "dino", "--objective", "mixed",
                 "--epochs", "2")
    totals = lambda out: {  # noqa: E731
        q: sum(r["query_counts"][q] for r in _metrics(out) if r["event"] == "train")
        for q in ts.QUERY_TYPES
    }
    assert totals(full) == {"full": 42, "one": 0, "root": 0, "anywhere": 0}
    counts = totals(mixed)
    assert sum(counts.values()) == 42
    assert counts["full"] < 42


def test_trainer_logs_loss_by_type_and_observed_children(corpus, manifest, stub_backbone, stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "log", "--init", "dino", "--objective", "mixed", "--epochs", "1",
               "--log-every", "1")
    train = [r for r in _metrics(out) if r["event"] == "train"]
    assert train and all(math.isfinite(r["loss"]) for r in train)
    assert set(train[0]["loss_by_type"]) == set(ts.QUERY_TYPES)
    assert math.isclose(sum(train[0]["query_frequencies"].values()), 1.0)
    assert train[0]["mean_observed_children"] >= 0.0


def test_gradient_accumulation_over_microbatches_equals_the_full_batch(corpus, data, stub_backbone):
    args = SimpleNamespace(init="random", seed=SEED)
    reader = ts._build_reader(data, args)
    items, _ = ts._training_items(data)
    batch = items[:10]
    events = [list(item.alternatives) for item in batch]
    cache = SDFCacheReader(corpus.sdf)
    sdf = torch.from_numpy(ts._glyph_sdf(cache, [item.cache_index for item in batch]))
    device = torch.device("cpu")
    reference = None
    for microbatch in (10, 3):
        reader.zero_grad(set_to_none=True)
        nll = ts._accumulate_gradients(reader, sdf, events, microbatch=microbatch, device=device)
        grads = [p.grad.detach().clone() for p in reader.parameters()]
        if reference is None:
            reference = (nll.detach().clone(), grads)
            continue
        assert torch.allclose(nll, reference[0], atol=1e-6)
        for mine, theirs in zip(grads, reference[1], strict=True):
            assert torch.allclose(mine, theirs, atol=1e-6, rtol=1e-4)


def test_nonfinite_event_probability_aborts_training(corpus, manifest, stub_backbone, stub_eval, tmp_path,
                                                     monkeypatch):
    def poisoned(output, events, **kwargs):
        return torch.full((output.root_logits.shape[0],), float("nan"))

    monkeypatch.setattr(ts, "event_log_prob", poisoned)
    with pytest.raises(FloatingPointError):
        ts.run(_args(corpus, manifest, tmp_path / "nan", "--init", "dino", "--objective", "full",
                     "--epochs", "1"))


def test_resume_refuses_an_existing_run_directory(corpus, manifest, stub_backbone, stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "once", "--init", "dino", "--objective", "full", "--epochs", "1")
    with pytest.raises(FileExistsError):
        _run(corpus, manifest, out, "--init", "dino", "--objective", "full", "--epochs", "1")


# Profiling and overfitting


def test_profile_mode_times_updates_and_writes_no_training_checkpoints(corpus, manifest, stub_backbone,
                                                                       stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "profile", "--init", "dino", "--objective", "mixed",
               "--epochs", "24", "--profile-steps", "12")
    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert profile["discarded_updates"] == 10
    assert profile["measured_updates"] == 2
    assert profile["total_updates"] == 24
    assert profile["evaluations"] == 6
    expected = profile["total_updates"] * profile["seconds_per_update"] \
        + profile["evaluations"] * profile["validation"]["seconds_per_pass"]
    assert profile["estimated_training_seconds"] == pytest.approx(expected)
    assert profile["estimated_gpu_hours"] == pytest.approx(expected / 3600)
    assert profile["input_gradient"]["finite"] and profile["input_gradient"]["nonzero_examples"] == 4
    for name in ("latest.pt", "best.pt", "metrics.jsonl", "training_summary.json", "overfit.json"):
        assert not (out / name).exists(), name


def _overfit_corpus(tmp_path_factory) -> tuple[Corpus, Path]:
    left = [chr(0x6100 + k) for k in range(6)]
    right = [chr(0x6200 + k) for k in range(7)]
    glyphs = [Glyph(0x5000 + i, "train", 2000 + i, (f"⿰{left[i % 6]}{right[i // 6]}",)) for i in range(42)]
    glyphs += [Glyph(0x5100 + k, split, 3000 + k, (f"⿰{left[k]}{right[k]}",))
               for k, split in enumerate(["val_in", "val_in", "val_ood", "val_ood"])]
    built = Corpus(tmp_path_factory.mktemp("overfit_corpus"), glyphs)
    built.build()
    return built, built.root / "out" / "manifest.json"


def test_overfit_mode_reports_greedy_matches_and_input_gradients(tmp_path_factory, stub_backbone, tmp_path):
    corpus_, manifest_ = _overfit_corpus(tmp_path_factory)
    out = _run(corpus_, manifest_, tmp_path / "overfit", "--init", "random", "--objective", "mixed",
               "--overfit", "32", "--max-steps", "3")
    report = json.loads((out / "overfit.json").read_text(encoding="utf-8"))
    assert report["requested"] == 32 and report["examples"] == 32
    assert report["objective"] == "full" and report["steps"] == 3
    assert len(report["selected"]) == 32
    assert report["input_gradients"] == {"examples": 32, "finite": True, "nonzero_examples": 32}
    assert 0 <= report["matches"] <= 32
    assert report["pass"] == (report["matches"] >= report["required_matches"])
    support = load_structural_data(manifest_).vocab["support"]
    clusters = [entry["cluster"] for entry in report["selected"]]
    assert len(set(clusters)) == 32
    for entry in report["selected"]:
        assert all(support[child] >= 5 for child in entry["label"][1])
    assert not (out / "latest.pt").exists() and not (out / "best.pt").exists()


def test_overfit_needs_enough_eligible_composites(tmp_path_factory, stub_backbone, tmp_path):
    corpus_, manifest_ = _overfit_corpus(tmp_path_factory)
    with pytest.raises(ValueError, match="eligible"):
        _run(corpus_, manifest_, tmp_path / "short", "--init", "random", "--objective", "full",
             "--overfit", "43", "--max-steps", "1")


# Checkpoints, selection and resume


def test_best_checkpoint_follows_the_selection_key(corpus, manifest, stub_backbone, stub_eval, tmp_path):
    out = _run(corpus, manifest, tmp_path / "select", "--init", "dino", "--objective", "full",
               "--epochs", "4", "--eval-every", "2")
    summary = _summary(out)
    assert [record["epoch"] for record in summary["evaluations"]] == [2, 4]
    expected = max(summary["evaluations"],
                   key=lambda r: (r["metrics"]["selection_score"], r["metrics"]["F"], -r["epoch"]))
    assert summary["best"]["epoch"] == expected["epoch"]
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert best["epoch"] == expected["epoch"]
    latest = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    assert latest["completed_epoch"] == 4 and latest["update"] == 4
    for key in ("model", "optimizer", "scheduler", "rng", "identity", "config", "initial_hashes",
                "input_hashes", "data_manifest_sha256", "objective_version"):
        assert key in latest
    assert latest["objective_version"] == "v3c-1"


def test_resume_reproduces_the_uninterrupted_run(corpus, manifest, stub_backbone, stub_eval, tmp_path,
                                                 monkeypatch):
    snapshot = tmp_path / "epoch1_latest.pt"
    original = ts._atomic_save

    def keep_epoch_one(payload, path):
        original(payload, path)
        if path.name == "latest.pt" and payload["completed_epoch"] == 1:
            shutil.copy2(path, snapshot)

    monkeypatch.setattr(ts, "_atomic_save", keep_epoch_one)
    full = _run(corpus, manifest, tmp_path / "uninterrupted", "--init", "dino", "--objective", "mixed",
                "--epochs", "2")
    monkeypatch.setattr(ts, "_atomic_save", original)
    assert snapshot.is_file()

    resumed = _run(corpus, manifest, tmp_path / "resumed", "--init", "dino", "--objective", "mixed",
                   "--epochs", "2", "--resume", str(snapshot))
    first = torch.load(full / "latest.pt", map_location="cpu", weights_only=False)
    second = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=False)
    _assert_nested_equal(first["model"], second["model"], "model")
    _assert_nested_equal(first["optimizer"]["state"], second["optimizer"]["state"], "optimizer")
    assert first["update"] == second["update"] == 2
    assert first["rng"]["numpy"][1].tolist() == second["rng"]["numpy"][1].tolist()
    assert _summary(resumed)["resumed_from"]["completed_epoch"] == 1

    def epoch_two(out: Path) -> list[dict]:
        return [r for r in _metrics(out) if r.get("epoch") == 2 and r["event"] != "epoch_end"]

    assert any(r["event"] == "train" for r in epoch_two(full))
    assert epoch_two(full) == epoch_two(resumed)


def test_resume_rejects_a_checkpoint_from_different_settings(corpus, manifest, stub_backbone, stub_eval,
                                                             tmp_path, monkeypatch):
    snapshot = tmp_path / "saved.pt"
    original = ts._atomic_save

    def keep_epoch_one(payload, path):
        original(payload, path)
        if path.name == "latest.pt" and payload["completed_epoch"] == 1:
            shutil.copy2(path, snapshot)

    monkeypatch.setattr(ts, "_atomic_save", keep_epoch_one)
    _run(corpus, manifest, tmp_path / "source", "--init", "dino", "--objective", "full", "--epochs", "2")
    monkeypatch.setattr(ts, "_atomic_save", original)
    with pytest.raises(ValueError, match="different settings"):
        _run(corpus, manifest, tmp_path / "other", "--init", "dino", "--objective", "full", "--epochs", "3",
             "--resume", str(snapshot))
    with pytest.raises(ValueError, match="different settings"):
        _run(corpus, manifest, tmp_path / "seed", "--init", "dino", "--objective", "full", "--epochs", "2",
             "--seed", "7", "--resume", str(snapshot))


# Small helpers


def test_selection_comparison_ranks_missing_scores_last():
    assert ts._comparable((None, 0.5, -2)) == (-math.inf, 0.5, -2.0)
    assert ts._comparable((float("nan"), 0.0, -1)) == (-math.inf, 0.0, -1.0)
    assert ts._comparable((0.7, 0.1, -3)) > ts._comparable((0.7, 0.1, -4))
