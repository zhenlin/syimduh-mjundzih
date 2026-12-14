"""Tiny CPU checkpoint round trip for deterministic reader resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from sdmd.phonology.inventory import build_inventories, write_inventories
from sdmd.types import SyllableInventorySpec
from tools.eval_reader import evaluate_checkpoint
from tools.train_reader import _parser, run


def _synthetic_data(root: Path) -> tuple[Path, Path]:
    data_dir = root / "processed"
    data_dir.mkdir()
    inventory = SyllableInventorySpec(
        variety="mandarin",
        syllables=("mā", "bā"),
        feature_names=("initial_idx", "rime_idx", "tone_idx"),
        feature_cardinalities=(2, 1, 1),
        feature_table=torch.tensor([[0, 0, 0], [1, 0, 0]], dtype=torch.int64),
    )
    write_inventories({"mandarin": inventory}, data_dir)
    splits = ("train", "train", "train", "val_in", "val_in", "val_ood", "val_ood")
    rows = []
    for index, split in enumerate(splits):
        cp = 0x4E00 + index
        rows.append({
            "codepoint": cp,
            "char": chr(cp),
            "glyph_cache_idx": index,
            "variant_cluster_id": cp,
            "family_key": f"family-{index}",
            "family_tags": [],
            "split": split,
            "radical_idx": -1,
            "total_strokes": None,
            "mandarin_syll_idxs": [0],
            "mandarin_primary_idx": 0,
            "cantonese_syll_idxs": [],
            "mc_syll_idxs": [],
            "mmah_semantic": None,
            "mmah_phonetic": None,
        })
    pq.write_table(pa.Table.from_pylist(rows), data_dir / "characters_v2.parquet")

    sdf_cache = root / "sdf"
    sdf = np.full((len(rows), 1, 128, 128), -1, dtype=np.float16)
    for index in range(len(rows)):
        y = 30 + index * 3
        sdf[index, 0, y:y + 20, 35:85] = 1
        sdf[index, 0, 63:67, 35:85] = -1
    sdf.tofile(f"{sdf_cache}.fp16.mmap")
    Path(f"{sdf_cache}.meta.json").write_text(
        json.dumps({
            "shape": list(sdf.shape), "dtype": "float16",
            "codepoints": [row["codepoint"] for row in rows],
        }),
        encoding="utf-8",
    )
    return data_dir, sdf_cache


def _args(data_dir: Path, sdf_cache: Path, out_dir: Path, *, epochs: int, resume=None):
    argv = [
        "--model", "pooled",
        "--languages", "mandarin",
        "--supervision", "reading-only",
        "--reading-loss", "membership",
        "--data-dir", str(data_dir),
        "--sdf-cache", str(sdf_cache),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--seed", "407",
        "--epochs", str(epochs),
        "--batch-size", "3",
        "--learning-rate", "0.0003",
        "--weight-decay", "0.02",
    ]
    if resume is not None:
        argv.extend(("--resume", str(resume)))
    return _parser().parse_args(argv)


def test_pooled_membership_checkpoint_resume_matches_uninterrupted(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        data_dir, sdf_cache = _synthetic_data(tmp_path)
        first_dir = tmp_path / "first"
        resumed_dir = tmp_path / "resumed"
        uninterrupted_dir = tmp_path / "uninterrupted"

        first = run(_args(data_dir, sdf_cache, first_dir, epochs=1))
        assert Path(first["latest"]).is_file()
        resumed = run(_args(
            data_dir, sdf_cache, resumed_dir, epochs=2,
            resume=first_dir / "latest.pt",
        ))
        uninterrupted = run(_args(data_dir, sdf_cache, uninterrupted_dir, epochs=2))

        resumed_state = torch.load(resumed["latest"], map_location="cpu", weights_only=False)
        uninterrupted_state = torch.load(uninterrupted["latest"], map_location="cpu", weights_only=False)
        assert resumed_state["global_step"] == uninterrupted_state["global_step"] == 2
        assert resumed_state["validation_metrics"] == uninterrupted_state["validation_metrics"]
        assert resumed_state["model_state"].keys() == uninterrupted_state["model_state"].keys()
        for name, tensor in uninterrupted_state["model_state"].items():
            assert torch.equal(resumed_state["model_state"][name], tensor), name

        bias = resumed_state["model_state"]["heads.mandarin.membership_bias"]
        assert abs(float(bias) + float(np.log(2.0))) > 1e-8
    finally:
        torch.set_num_threads(old_threads)


def test_compact_embedding_checkpoint_runs_and_evaluates(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        data_dir, sdf_cache = _synthetic_data(tmp_path)
        write_inventories(build_inventories({1: {"kMandarin": ["mā", "bā"]}}), data_dir)
        args = _args(data_dir, sdf_cache, tmp_path / "compact", epochs=1)
        args.mandarin_embedding = "compact"
        args.reading_loss = "set"
        trained = run(args)
        checkpoint = Path(trained["best"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["config"]["mandarin_embedding"] == "compact"
        result = evaluate_checkpoint(
            checkpoint, split="val_in", data_dir=data_dir, sdf_cache=sdf_cache,
            device="cpu", batch_size=2, seed=20261212,
        )
        assert result["mandarin_embedding"] == "compact"
        assert result["metrics"]["mandarin"]["primary_n"] == 2
        assert result["checkpoint_sha256"]
    finally:
        torch.set_num_threads(old_threads)


def test_ema_restores_live_weights_and_exports_the_validation_model(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        data_dir, sdf_cache = _synthetic_data(tmp_path)

        def train(dest, epochs, resume=None):
            args = _args(data_dir, sdf_cache, tmp_path / dest, epochs=epochs, resume=resume)
            args.ema_decay = 0.995
            args.post_pool_mlp = True
            args.max_temperature = 25.0
            args.reading_loss = "primary-set"
            args.batch_size = 2
            return run(args)

        initial = train("initial", 1)
        resumed = train("resumed", 2, initial["latest"])
        uninterrupted = train("uninterrupted", 2)
        after = torch.load(resumed["latest"], map_location="cpu", weights_only=False)
        full = torch.load(uninterrupted["latest"], map_location="cpu", weights_only=False)
        assert after["global_step"] == full["global_step"] == 4
        assert after["config"]["ema_decay"] == 0.995 and after["config"]["max_temperature"] == 25
        assert after["validation_metrics"] == full["validation_metrics"]
        assert not torch.equal(after["online_model_state"]["reading_projection.1.weight"],
                               after["model_state"]["reading_projection.1.weight"])
        for field in ("model_state", "online_model_state"):
            for name, tensor in full[field].items():
                assert torch.equal(after[field][name], tensor), name
        for key in ("latest", "best"):
            saved = torch.load(resumed[key], map_location="cpu", weights_only=False)
            evaluated = evaluate_checkpoint(Path(resumed[key]), split="val_in", data_dir=data_dir,
                                            sdf_cache=sdf_cache, device="cpu", batch_size=2, seed=407)
            assert evaluated["metrics"] == saved["validation_metrics"]["val_in"]
    finally:
        torch.set_num_threads(old_threads)
