import hashlib

import pytest
import torch

from sdmd.eval.family_features import build_reader
from sdmd.phonology.inventory import build_inventories
from tools.train_reader import _config, _parser, _validate_resume_config


def _args(*extra):
    return _parser().parse_args([
        "--model", "pooled", "--languages", "mandarin", "--device", "cpu",
        "--out-dir", "runs/test-compact", *extra,
    ])


def test_cli_defaults_to_learned_and_records_compact_choice():
    learned = _args()
    compact = _args("--mandarin-embedding", "compact")
    assert learned.mandarin_embedding == "learned"
    assert compact.mandarin_embedding == "compact"
    assert _config(learned)["mandarin_embedding"] == "learned"
    assert _config(compact)["mandarin_embedding"] == "compact"
    with pytest.raises(SystemExit):
        _args("--mandarin-embedding", "unknown")


def test_resume_locks_embedding_but_legacy_defaults_to_learned():
    learned = _args()
    learned_config = _config(learned)
    legacy = dict(learned_config)
    del legacy["mandarin_embedding"]
    _validate_resume_config(learned, legacy)

    compact = _args("--mandarin-embedding", "compact")
    compact_config = _config(compact)
    _validate_resume_config(compact, compact_config)
    with pytest.raises(ValueError, match="mandarin_embedding"):
        _validate_resume_config(compact, legacy)
    with pytest.raises(ValueError, match="mandarin_embedding"):
        _validate_resume_config(learned, compact_config)


def test_family_feature_loader_infers_compact_checkpoint_and_guards_override(tmp_path):
    inv = build_inventories({1: {"kMandarin": ["mā", "bā"]}})["mandarin"]
    source = build_reader(inv, 5, mandarin_embedding="compact")
    path = tmp_path / "compact.pt"
    torch.save({
        "model_state": source.state_dict(),
        "config": {"model": "pooled", "languages": ("mandarin",),
                   "supervision": "reading-only", "reading_loss": "set",
                   "mandarin_embedding": "compact"},
        "inventories": {"mandarin": {
            "syllables": inv.syllables, "feature_names": inv.feature_names,
            "feature_cardinalities": inv.feature_cardinalities, "feature_table": inv.feature_table,
        }},
        "split_sha256": "a" * 64,
    }, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = build_reader(inv, 9, checkpoint=path, sha256=digest, split_sha256="a" * 64)
    assert all(torch.equal(source.state_dict()[k], loaded.state_dict()[k]) for k in source.state_dict())
    with pytest.raises(ValueError, match="mandarin_embedding|embedding"):
        build_reader(inv, 9, checkpoint=path, sha256=digest, split_sha256="a" * 64,
                     mandarin_embedding="learned")
