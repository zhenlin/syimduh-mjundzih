"""Score the v2.2 hallucination samples with the frozen structural reader (v3c, WP 3, SR-2).

Runs only after gate G-SR has passed. ``selection.json`` must record ``gate_outcome`` "pass",
the structural data manifest hash and row order it was made on, and a checkpoint whose
SHA-256 matches. The sample directory must match the archived digests of ``sampling.json``
and ``samples_sdf.pt``. These default to the original 256 draws. For a fresh pool, supply
both digests from the sampling run. Any mismatch is refused before inference.

Order of work. Eight prompts are frozen from training support and written to ``prompts.json``
before any sample is read for scoring. Each valid sample is scored twice: on its SVG re-rendered
at 512 px and converted with ``mask_to_sdf`` (the existing curation pipeline), and on the original
128 px field. A prompt score is the joint log probability of a partial description with the
root, one requested child and a wildcard sibling. Each prompt compares the top eight by
re-rendered score with eight seeded random valid draws.

Outputs go under ``$SDMD_RUN_DIR`` when set, otherwise ``--out-dir``:

- ``prompts.json``, ``scores.jsonl``, ``stress.json`` and ``audit_summary.json``;
- ``blind.html``, a shuffled review sheet with no rank, score, list or index information;
- ``key.html``, the unblinding key, whose reviewer columns are left unmeasured;
- ``review_form.html``, the blind sheet as a fillable form that exports its answers as JSON;
- ``key.json``, the machine-readable key from prompt number and slot to list membership;
- ``all.html``, an unfiltered contact sheet of every sample with its index.

The stress test scores clean binary F glyphs under erasure and tile permutation without any
rejection training. Human judgements are unmeasured here. Nothing trains a model or downloads
weights.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from sdmd.curation.filter import rerender_svg_to_sdf
from sdmd.eval import structural as S
from sdmd.eval.component_masks import component_label_map, load_mmah
from sdmd.eval.component_masks import operator as mmah_operator
from sdmd.eval.component_masks import top_level_child_tokens
from sdmd.flow_data import sha256_file
from sdmd.glyph.cache import DEFAULT_CACHE_PREFIX
from sdmd.glyph.sdf import mask_to_sdf
from sdmd.model.device import DEFAULT_SEED, default_output_dir, resolve_device
from sdmd.model.structural_loss import PartialEvent, event_log_prob
from sdmd.structural_data import StructuralData, load_structural_data
from sdmd.types import MMAH_DICTIONARY_PATH, MMAH_GRAPHICS_PATH
from tools import compare_structural as cs

GLYPH_SIZE = S.GLYPH_SIZE
#: Archived digests of the 40k-empirical-256 sample directory (v2.2, step 40000).
ARCHIVED_SAMPLING_SHA256 = "bc730f985c516e63270b6c50a1a355d67cb57e26c92b405f09a1e86e6f94d2fb"
ARCHIVED_RAW_SHA256 = "252555c12e36cada7837b851853c4113da37abef70b83c56a72ca9edde70eb77"
SAMPLING_NAME = "sampling.json"
EVAL_NAME = "eval_summary.json"
#: (role, root, position) for the eight frozen prompts; two children per role.
PROMPT_ROLES: tuple[tuple[str, str, int], ...] = (
    ("left", "⿰", 0),
    ("right", "⿰", 1),
    ("top", "⿱", 0),
    ("bottom", "⿱", 1),
)
CHILDREN_PER_ROLE = 2
TIE_POLICY = (
    "Children are ranked by training support_by_role count, descending; ties keep vocabulary "
    "order (Python sorted order of the child strings)."
)
TOP_K = 8
RANDOM_DRAWS = 8
#: A candidate whose rank differs by more than this between raw and re-rendered scores is unstable.
RANK_SHIFT_THRESHOLD = 8
TIE_TOLERANCE = 1e-6
TILE_GRID = 4
ERASE_WIDTH = 4
BINARY_ROOTS = ("⿰", "⿱")
BLIND_SCALE = 2
REVIEW_COLUMNS = (
    "Target present in the right place",
    "Plausible overall drawing",
    "Apparent redraw",
)
HUMAN_REVIEW_FIELDS = {
    "correct_position_matches": "unmeasured",
    "plausibility": "unmeasured",
    "redraw_share": "unmeasured",
}
_CSS = (
    "body{font-family:system-ui,sans-serif;margin:1.5rem;color:#1b1b1b}"
    "table{border-collapse:collapse;margin:0.5rem 0 1.5rem}"
    "td,th{border:1px solid #bbb;padding:4px 6px;text-align:left;font-size:0.85rem;vertical-align:middle}"
    "th{background:#f2f2f2}h2{font-size:1.1rem;margin-top:1.8rem}"
    ".grid{display:flex;flex-wrap:wrap;gap:10px}"
    ".cell{width:260px;text-align:center}.cell img{width:256px;height:256px;border:1px solid #ccc;"
    "background:#fff;image-rendering:pixelated}.note{color:#555;font-size:0.9rem}"
)


class AuditError(ValueError):
    """The inputs do not satisfy the sample audit contract."""


@dataclass(frozen=True)
class SelectedCheckpoint:
    path: Path
    sha256: str
    arm: str
    init: str
    objective: str
    recorded_epoch: int | None


@dataclass(frozen=True)
class SampleSet:
    directory: Path
    entries: list[dict[str, Any]]
    summaries: list[dict[str, Any]]
    raw: np.ndarray
    sampling_sha256: str
    raw_sha256: str


@dataclass
class Rendered:
    index: int
    status: str
    sdf: np.ndarray | None
    error: str | None
    outline: np.ndarray | None = None  # 512 px mask of the SVG outline, used only for display


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_seed(seed: int, *parts: str) -> int:
    """A 64-bit seed keyed by the run seed and a label, independent of Python's hash salt."""
    key = "|".join([str(int(seed)), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise AuditError(f"missing {path.name}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _finite(value: float) -> float:
    if not np.isfinite(value):
        raise AuditError(f"non-finite value {value!r}")
    return float(value)


def _label(root: str, children: Sequence[str | None]) -> str:
    return root + "".join("*" if child is None else child for child in children)


# ---------------------------------------------------------------------------------------------
# Gate, checkpoint and archive checks
# ---------------------------------------------------------------------------------------------


def load_selection(selection_path: Path, *, data_sha256: str, row_sha256: str) -> SelectedCheckpoint:
    """Read ``selection.json`` and verify the gate, the data and the checkpoint digest.

    The checkpoint path is run-relative and resolves from the runs directory, the parent of
    the comparison directory that holds ``selection.json``.
    """
    selection_path = Path(selection_path)
    payload = _read_json(selection_path)
    outcome = payload.get("gate_outcome")
    if outcome != "pass":
        raise AuditError(f"gate G-SR outcome is {outcome!r}; the sample audit runs only after a pass")
    if payload.get("data_manifest_sha256") != data_sha256:
        raise AuditError("selection.json was made on a different structural data manifest")
    if payload.get("row_order_sha256") != row_sha256:
        raise AuditError("selection.json was made on a different structural row order")
    record = payload.get("selected_checkpoint")
    if not isinstance(record, Mapping):
        raise AuditError("selection.json names no selected checkpoint")
    relative = record.get("path")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() \
            or ".." in Path(relative).parts:
        raise AuditError(f"selected checkpoint path {relative!r} must be run-relative")
    checkpoint = selection_path.parent.parent / relative
    if not checkpoint.is_file():
        raise AuditError(f"selected checkpoint is missing: {checkpoint}")
    digest = sha256_file(checkpoint)
    if digest != record.get("sha256"):
        raise AuditError("selected checkpoint SHA-256 differs from selection.json")
    arm = payload.get("selected_arm")
    init = payload.get("selected_init")
    objective = payload.get("selected_objective")
    if arm not in cs.ARM_SPECS or cs.ARM_SPECS[arm] != (init, objective):
        raise AuditError(f"selected arm {arm!r} does not match init {init!r} and objective {objective!r}")
    return SelectedCheckpoint(checkpoint, digest, arm, init, objective, record.get("epoch"))


def load_reader(data: StructuralData, selected: SelectedCheckpoint, *, data_sha256: str,
                device: torch.device) -> tuple[torch.nn.Module, int]:
    """Build the selected reader from its checkpoint through the comparison tool's loader."""
    arm = cs.ArmRun(
        letter=selected.arm, init=selected.init, objective=selected.objective,
        run_dir=selected.path.parent, config={}, summary={},
        best_path=selected.path, latest_path=selected.path,
        best_sha256=selected.sha256, latest_sha256=selected.sha256,
    )
    payload = cs.load_checkpoint(arm, "best", data_sha256=data_sha256)
    reader = cs.build_reader(data, payload, device)
    S.check_reader(reader, data)
    return reader, int(payload["epoch"])


def verify_sampling_manifest(samples_dir: Path, *, sampling_sha256: str) -> None:
    path = Path(samples_dir) / SAMPLING_NAME
    if not path.is_file():
        raise AuditError(f"missing {SAMPLING_NAME} in {samples_dir}")
    if sha256_file(path) != sampling_sha256:
        raise AuditError(f"{SAMPLING_NAME} does not match the archived digest")


def load_samples(samples_dir: Path, *, sampling_sha256: str, raw_sha256: str) -> SampleSet:
    """Read and verify the sample directory before any inference.

    Entry ``i`` of ``sampling.json``, row ``i`` of the raw tensor and entry ``i`` of
    ``eval_summary.json`` must agree on index and SVG name.
    """
    samples_dir = Path(samples_dir)
    verify_sampling_manifest(samples_dir, sampling_sha256=sampling_sha256)
    meta = _read_json(samples_dir / SAMPLING_NAME)
    block = meta.get("samples")
    if not isinstance(block, Mapping) or not isinstance(block.get("samples"), list):
        raise AuditError("sampling.json has no samples list")
    entries = block["samples"]
    raw_name = block.get("raw_sdf")
    if not isinstance(raw_name, str) or not raw_name:
        raise AuditError("sampling.json names no raw field")
    raw_path = samples_dir / raw_name
    if not raw_path.is_file():
        raise AuditError(f"missing raw field {raw_name}")
    if sha256_file(raw_path) != raw_sha256:
        raise AuditError("raw SDF tensor does not match the archived digest")
    raw = torch.load(raw_path, map_location="cpu", weights_only=True).float()
    if raw.ndim == 3:
        raw = raw.unsqueeze(1)
    if tuple(raw.shape) != (len(entries), 1, GLYPH_SIZE, GLYPH_SIZE):
        raise AuditError(f"raw field shape {tuple(raw.shape)} does not match {len(entries)} samples")
    for position, entry in enumerate(entries):
        if entry.get("index") != position:
            raise AuditError(f"sampling entry {position} carries index {entry.get('index')!r}")
    summary_payload = _read_json(samples_dir / EVAL_NAME)
    summaries = summary_payload.get("samples")
    if not isinstance(summaries, list) or len(summaries) != len(entries):
        raise AuditError("eval_summary.json does not match sampling.json in length")
    for position, (entry, summary) in enumerate(zip(entries, summaries, strict=True)):
        if summary.get("index") != position or summary.get("svg") != entry.get("svg"):
            raise AuditError(f"eval_summary entry {position} is not aligned with sampling.json")
    return SampleSet(samples_dir, list(entries), list(summaries), raw.numpy()[:, 0].astype(np.float32),
                     sha256_file(samples_dir / SAMPLING_NAME), raw_sha256)


# ---------------------------------------------------------------------------------------------
# Prompts (frozen from training support, before any sample is read)
# ---------------------------------------------------------------------------------------------


def build_prompts(data: StructuralData, *, data_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Freeze the eight prompts from training support. Samples are not an input."""
    support_by_role = data.vocab["support_by_role"]
    prompts: list[dict[str, Any]] = []
    candidates: dict[str, list[list[Any]]] = {}
    for role, root, position in PROMPT_ROLES:
        if root not in data.operator_index:
            raise AuditError(f"root {root!r} is absent from the structural vocabulary")
        arity = int(data.vocab["arity"][root])
        if not 0 <= position < arity:
            raise AuditError(f"position {position} is outside the arity of {root!r}")
        counts = support_by_role.get(root, {}).get(str(position), {})
        ranked = sorted(counts.items(), key=lambda item: (-int(item[1]), data.child_index[item[0]]))
        if len(ranked) < CHILDREN_PER_ROLE:
            raise AuditError(f"role {role} has fewer than {CHILDREN_PER_ROLE} training children")
        candidates[role] = [[child, int(count)] for child, count in ranked[: CHILDREN_PER_ROLE + 2]]
        for rank, (child, count) in enumerate(ranked[:CHILDREN_PER_ROLE], start=1):
            children: list[str | None] = [child if slot == position else None for slot in range(arity)]
            prompts.append({
                "prompt_id": f"{role}-{rank}",
                "role": role,
                "root": root,
                "position": position,
                "child": child,
                "support": int(count),
                "rank_in_role": rank,
                "literal": {"root": root, "children": children},
                "text": _label(root, children),
            })
    prompt_sha = hashlib.sha256(canonical_json(prompts).encode("utf-8")).hexdigest()
    return {
        "objective_version": data.manifest.get("objective_version"),
        "data_manifest_sha256": data_manifest_sha256,
        "source": "training support_by_role (distinct training codepoints per child)",
        "tie_policy": TIE_POLICY,
        "prompt_sha256": prompt_sha,
        "prompts": prompts,
        "role_candidates": candidates,
    }


def prompt_event(data: StructuralData, prompt: Mapping[str, Any]) -> PartialEvent:
    """The partial event for one prompt. Exactly one position is specified, and the rest are wildcards."""
    root = data.operator_index[prompt["root"]]
    arity = int(data.vocab["arity"][prompt["root"]])
    child = data.child_index[prompt["child"]]
    children = tuple(child if slot == int(prompt["position"]) else None for slot in range(arity))
    event = PartialEvent(root, children)
    if sum(item is not None for item in event.children) != 1:
        raise AuditError("a prompt must specify exactly one child")
    return event


# ---------------------------------------------------------------------------------------------
# Rendering and scoring
# ---------------------------------------------------------------------------------------------


def render_samples(samples: SampleSet) -> list[Rendered]:
    """Classify each sample and, where valid, re-render its SVG at 512 px to a 128 px SDF."""
    rendered: list[Rendered] = []
    for position, entry in enumerate(samples.entries):
        if not entry.get("valid"):
            rendered.append(Rendered(position, "invalid", None, entry.get("error")))
            continue
        if entry.get("blank"):
            rendered.append(Rendered(position, "blank", None, None))
            continue
        svg_name = entry.get("svg")
        svg_path = samples.directory / svg_name if svg_name else None
        if svg_path is None or not svg_path.is_file():
            rendered.append(Rendered(position, "missing_svg", None, None))
            continue
        try:
            mask, sdf = rerender_svg_to_sdf(svg_path.read_text(encoding="utf-8"))
        except Exception as exc:  # the re-render failure is itself a logged outcome
            rendered.append(Rendered(position, "render_error", None, f"{type(exc).__name__}: {exc}"))
            continue
        if not np.asarray(mask, dtype=bool).any():
            rendered.append(Rendered(position, "blank", None, "re-rendered mask is empty"))
            continue
        rendered.append(Rendered(position, "scored", np.asarray(sdf, dtype=np.float32), None,
                                 np.asarray(mask, dtype=bool)))
    return rendered


def greedy_predictions(output: Any, reader: torch.nn.Module, operators: Sequence[str],
                       children: Sequence[str]) -> list[dict[str, Any]]:
    """Most probable root, then the most probable child at each of its positions, with probabilities."""
    root_probs = torch.softmax(output.root_logits.float(), dim=-1)
    child_probs = torch.softmax(output.child_logits.float(), dim=-1)
    roots = torch.argmax(root_probs, dim=-1)
    predictions = []
    for b in range(root_probs.shape[0]):
        root = int(roots[b])
        kids = []
        for position in range(int(reader.arity_by_root_index[root])):
            row = reader.query_index[(root, position)]
            chosen = int(torch.argmax(child_probs[b, row]))
            kids.append({"position": position, "child": children[chosen],
                         "probability": _finite(float(child_probs[b, row, chosen]))})
        predictions.append({"root": operators[root], "root_probability": _finite(float(root_probs[b, root])),
                            "children": kids})
    return predictions


@torch.no_grad()
def score_images(reader: torch.nn.Module, data: StructuralData, images: np.ndarray,
                 events: Sequence[PartialEvent], *, device: torch.device,
                 batch_size: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Joint log probability of each prompt event for each ``(N, 1, 128, 128)`` image.

    Returns ``(N, P)`` scores and the greedy predictions of every image. Predictions are
    computed from the same forward pass.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    images = np.asarray(images, dtype=np.float32)
    count = images.shape[0]
    scores = np.zeros((count, len(events)), dtype=np.float64)
    predictions: list[dict[str, Any]] = []
    was_training = reader.training
    reader.eval()
    try:
        for start in range(0, count, batch_size):
            chunk = images[start : start + batch_size]
            output = reader(torch.as_tensor(chunk, device=device))
            for column, event in enumerate(events):
                values = event_log_prob(
                    output, [[event]] * len(chunk), query_index=reader.query_index,
                    arity_by_root_index=reader.arity_by_root_index,
                ).detach().cpu().numpy()
                scores[start : start + len(chunk), column] = [_finite(v) for v in values]
            predictions.extend(greedy_predictions(output, reader, data.vocab["operators"], data.vocab["children"]))
    finally:
        reader.train(was_training)
    return scores, predictions


def rank_order(scores: Mapping[int, float], indices: Sequence[int]) -> list[int]:
    """Indices by descending score. Exact ties keep the lower draw index first."""
    return sorted(indices, key=lambda index: (-float(scores[index]), index))


def build_lists(prompt_id: str, svg: Mapping[int, float], raw: Mapping[int, float], *, seed: int) -> dict[str, Any]:
    """Top eight by re-rendered score, eight seeded random valid draws, and stability ranks."""
    svg_order = rank_order(svg, list(svg))
    raw_order = rank_order(raw, list(raw))
    svg_rank = {index: position + 1 for position, index in enumerate(svg_order)}
    raw_rank = {index: position + 1 for position, index in enumerate(raw_order)}
    top = svg_order[:TOP_K]
    eligible = sorted(svg)
    rng = random.Random(stable_seed(seed, "random", prompt_id))
    # Distinct draws within the random list; overlap with the top list is kept and flagged.
    draws = rng.sample(eligible, min(RANDOM_DRAWS, len(eligible)))
    counts = Counter(draws)
    return {
        "top": [{"membership": "top", "index": index, "rank": svg_rank[index], "score": svg[index],
                 "raw_score": raw[index], "raw_rank": raw_rank[index],
                 "rank_shift": svg_rank[index] - raw_rank[index],
                 "unstable": abs(svg_rank[index] - raw_rank[index]) > RANK_SHIFT_THRESHOLD}
                for index in top],
        "random": [{"membership": "random", "index": index, "draw": draw + 1, "score": svg[index],
                    "raw_score": raw[index], "raw_rank": raw_rank[index], "svg_rank": svg_rank[index],
                    "duplicate_in_random": counts[index] > 1, "also_in_top": index in top,
                    "unstable": abs(svg_rank[index] - raw_rank[index]) > RANK_SHIFT_THRESHOLD}
                   for draw, index in enumerate(draws)],
        "eligible": len(eligible),
        "svg_rank": svg_rank,
        "raw_rank": raw_rank,
    }


def blind_slots(prompt_id: str, lists: Mapping[str, Any], *, seed: int) -> list[dict[str, Any]]:
    """Shuffle the sixteen list items with a seed keyed by prompt. Items keep their membership fields."""
    items: list[dict[str, Any]] = [*lists["top"], *lists["random"]]
    order = list(range(len(items)))
    random.Random(stable_seed(seed, "blind", prompt_id)).shuffle(order)
    return [items[position] for position in order]


def _flags(item: Mapping[str, Any]) -> str:
    notes = []
    if item.get("membership") == "random" and item.get("duplicate_in_random"):
        notes.append("duplicate in random draws")
    if item.get("membership") == "random" and item.get("also_in_top"):
        notes.append("also in top eight")
    if item.get("unstable"):
        notes.append("rank unstable between raw and re-rendered")
    return "; ".join(notes)


DISPLAY_SIZE = 256


def outline_data_uri(outline: np.ndarray | None, *, size: int = DISPLAY_SIZE) -> str:
    """Anti-aliased black ink on white from the SVG outline mask, for review pages only.

    Display does not affect scores. Every glyph on a page is drawn the same way.
    """
    if outline is None:
        pixels = np.full((size, size), 255, dtype=np.uint8)
        image = Image.fromarray(pixels, mode="L")
    else:
        ink = np.asarray(outline, dtype=np.float32)
        image = Image.fromarray(np.round(255.0 * (1.0 - ink)).astype(np.uint8), mode="L")
        image = image.resize((size, size), Image.BOX)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def glyph_data_uri(sdf: np.ndarray | None, *, scale: int = BLIND_SCALE) -> str:
    """Black ink on white, from the sign of the 128 px SDF. A missing glyph is blank."""
    if sdf is None:
        pixels = np.full((GLYPH_SIZE, GLYPH_SIZE), 255, dtype=np.uint8)
    else:
        pixels = np.where(np.asarray(sdf) > 0, 0, 255).astype(np.uint8)
    image = Image.fromarray(pixels, mode="L").resize((GLYPH_SIZE * scale, GLYPH_SIZE * scale), Image.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _nearest(summary: Mapping[str, Any]) -> dict[str, Any]:
    novelty = summary.get("novelty") or {}
    codepoint = novelty.get("nearest_codepoint")
    return {
        "char": novelty.get("nearest_char"),
        "codepoint": None if codepoint is None else f"U+{int(codepoint):04X}",
        "split": novelty.get("nearest_split"),
        "max_iou": novelty.get("max_iou"),
        "is_novel": novelty.get("is_novel"),
        "is_unique": novelty.get("is_unique"),
    }


# ---------------------------------------------------------------------------------------------
# Review pages
# ---------------------------------------------------------------------------------------------


def _page(title: str, body: str) -> str:
    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en-GB"><head><meta charset="utf-8">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_CSS}</style></head><body>",
        body,
        "</body></html>",
    ])


def render_blind(prompts: Sequence[Mapping[str, Any]], slots: Mapping[str, list[dict[str, Any]]],
                 rendered: Sequence[Rendered]) -> str:
    """Blind review sheet. It holds prompt text and shuffled glyphs only, with no sample information."""
    sections = []
    for number, prompt in enumerate(prompts, start=1):
        cells = []
        for slot_number, item in enumerate(slots[prompt["prompt_id"]], start=1):
            outline = rendered[item["index"]].outline
            cells.append(f'<div class="cell"><img alt="" src="{outline_data_uri(outline)}">'
                         f"<div>{slot_number}</div></div>")
        if not slots[prompt["prompt_id"]]:
            cells.append('<p class="note">No eligible candidates for this prompt.</p>')
        sections.append(
            f"<h2>Prompt {number}: <code>{html.escape(prompt['text'])}</code></h2>"
            f'<div class="grid">{"".join(cells)}</div>'
        )
    body = "<h1>Structural prompt review sheet</h1>" \
           "<p class=\"note\">Judge each glyph against the prompt. Human judgements are unmeasured in this step.</p>" \
           + "".join(sections)
    return _page("Structural prompt review sheet", body)


def _membership_text(item: Mapping[str, Any]) -> str:
    if item["membership"] == "top":
        return f"top eight, rank {item['rank']}"
    return f"random draw {item['draw']}"


FORM_VERSION = "sr2-blind-review-v1"
FORM_QUESTIONS = (
    ("component", "Requested component in the stated place", ("yes", "no", "unsure")),
    ("plausible", "Plausible as a character overall", ("yes", "maybe", "no")),
    ("real", "Looks like a real character", ("yes", "no")),
)

_FORM_CSS = (
    "body{font-family:system-ui,'Source Han Sans TC','Source Han Sans','PingFang TC','Hiragino Sans',"
    "sans-serif;margin:1.5rem;color:#1b1b1b;max-width:1200px}"
    "h2{font-size:1.25rem;margin-top:2.2rem;border-bottom:1px solid #ccc;padding-bottom:4px}"
    ".prompt{font-size:1.6rem}.grid{display:flex;flex-wrap:wrap;gap:14px}"
    ".cell{width:272px;border:1px solid #ccc;border-radius:6px;padding:8px;box-sizing:border-box}"
    ".cell.done{border-color:#2e7d32;background:#f4fbf4}"
    ".cell img{width:256px;height:256px;display:block;background:#fff}"
    ".slot{font-weight:600;margin:4px 0}.q{margin:6px 0;font-size:0.85rem}"
    ".q span{display:block;color:#444}.q label{margin-right:10px;white-space:nowrap}"
    "input[type=text]{width:100%;box-sizing:border-box;font-size:0.85rem}"
    ".bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:1}"
    "button{font-size:0.95rem;margin-right:8px}textarea{width:100%;height:8rem;font-family:monospace}"
    ".note{color:#555;font-size:0.9rem}"
)

_FORM_SCRIPT = r"""
(function () {
  var meta = JSON.parse(document.getElementById("form-meta").textContent);
  var store = "sr2-review-" + (meta.review_id || meta.prompts), storage = null;
  try { storage = window.localStorage; storage.getItem(store); } catch (e) { storage = null; }
  if (!storage) {
    document.getElementById("storage").textContent =
      "This browser view cannot keep answers between visits: export before closing it.";
  }
  var form = document.getElementById("review");
  function collect() {
    var out = {form: meta.form, prompt_sha256: meta.prompts,
               reviewer: document.getElementById("reviewer").value,
               saved_at: new Date().toISOString(), answers: {}};
    if (meta.review_id) { out.review_id = meta.review_id; }
    var cells = form.querySelectorAll(".cell");
    for (var i = 0; i < cells.length; i++) {
      var cell = cells[i], p = cell.getAttribute("title").split("/"), rec = {}, complete = true;
      for (var k = 0; k < meta.questions.length; k++) {
        var q = meta.questions[k], hit = cell.querySelector("input[type=radio][name$='/" + q + "']:checked");
        rec[q] = hit ? hit.value : null;
        if (!hit) { complete = false; }
      }
      rec.real_char = cell.querySelector("input[name$='/real_char']").value;
      rec.note = cell.querySelector("input[name$='/note']").value;
      cell.className = complete ? "cell done" : "cell";
      (out.answers[p[0]] = out.answers[p[0]] || {})[p[1]] = rec;
    }
    return out;
  }
  function progress(out) {
    var done = 0, total = 0;
    for (var a in out.answers) { for (var b in out.answers[a]) {
      total++; var r = out.answers[a][b];
      if (r.component && r.plausible && r.real) { done++; } } }
    document.getElementById("progress").textContent = done + " of " + total + " glyphs answered";
  }
  function save() {
    var out = collect(); progress(out);
    if (storage) { try { storage.setItem(store, JSON.stringify(out)); } catch (e) { } }
  }
  function restore() {
    var saved = storage ? storage.getItem(store) : null; if (!saved) { return; }
    var data = JSON.parse(saved);
    document.getElementById("reviewer").value = data.reviewer || "";
    for (var a in data.answers) { for (var b in data.answers[a]) {
      var r = data.answers[a][b], base = a + "/" + b + "/";
      for (var k = 0; k < meta.questions.length; k++) {
        var q = meta.questions[k];
        if (r[q]) { var el = form.querySelector("input[name='" + base + q + "'][value='" + r[q] + "']");
                    if (el) { el.checked = true; } }
      }
      var c = form.querySelector("input[name='" + base + "real_char']"); if (c) { c.value = r.real_char || ""; }
      var n = form.querySelector("input[name='" + base + "note']"); if (n) { n.value = r.note || ""; }
    } }
  }
  form.addEventListener("change", save);
  form.addEventListener("input", save);
  document.getElementById("export").addEventListener("click", function () {
    var text = JSON.stringify(collect(), null, 1);
    document.getElementById("output").value = text;
    var blob = new Blob([text], {type: "application/json"});
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = meta.review_id ? "sr2_review_" + meta.review_id + "_answers.json" : "sr2_review_answers.json";
    document.body.appendChild(a); a.click(); a.remove();
  });
  document.getElementById("clear").addEventListener("click", function () {
    if (confirm("Clear every answer in this form?")) {
      if (storage) { storage.removeItem(store); }
      form.reset(); document.getElementById("output").value = ""; save();
    }
  });
  restore(); save();
})();
"""


_PLACE_WORDS = {(BINARY_ROOTS[0], 0): "on the left", (BINARY_ROOTS[0], 1): "on the right",
                (BINARY_ROOTS[1], 0): "above", (BINARY_ROOTS[1], 1): "below"}


def describe_prompt(prompt: Mapping[str, Any]) -> str:
    """Plain words for a prompt, e.g. '氵 on the left', for fonts that lack the IDS operators."""
    place = _PLACE_WORDS.get((prompt["root"], int(prompt["position"])))
    other = "on the other side" if prompt["root"] == BINARY_ROOTS[0] else "in the other part"
    return f"{prompt['child']} {place}, anything {other}" if place else prompt["text"]


def render_review_form(prompts: Sequence[Mapping[str, Any]], slots: Mapping[str, list[dict[str, Any]]],
                       rendered: Sequence[Rendered], *, prompt_sha256: str, review_id: str | None = None) -> str:
    """Blind review form: the blind sheet with three questions per glyph and a JSON export.

    Prompts are named ``p1`` to ``p8`` in page order, so no role or list name appears in field names.
    Repeat reviews have their own storage and export identifier, even with identical prompts.
    """
    sections = []
    for number, prompt in enumerate(prompts, start=1):
        key = f"p{number}"
        cells = []
        for slot_number, item in enumerate(slots[prompt["prompt_id"]], start=1):
            base = f"{key}/{slot_number}"
            outline = rendered[item["index"]].outline
            questions = []
            for name, label, options in FORM_QUESTIONS:
                radios = "".join(
                    f'<label><input type="radio" name="{base}/{name}" value="{option}"> {option}</label>'
                    for option in options)
                questions.append(f'<div class="q"><span>{html.escape(label)}</span>{radios}</div>')
            questions.append(f'<div class="q"><span>If real or nearly so, which character?</span>'
                             f'<input type="text" name="{base}/real_char"></div>')
            questions.append(f'<div class="q"><span>Note (optional)</span>'
                             f'<input type="text" name="{base}/note"></div>')
            cells.append(f'<div class="cell" title="{base}"><img alt="" src="{outline_data_uri(outline)}">'
                         f'<div class="slot">{html.escape(describe_prompt(prompt))} · glyph {slot_number}</div>'
                         + "".join(questions) + "</div>")
        if not slots[prompt["prompt_id"]]:
            cells.append('<p class="note">No eligible candidates for this prompt.</p>')
        sections.append(f'<h2>Prompt {number}: <span class="prompt">{html.escape(prompt["text"])}</span> '
                        f'({html.escape(describe_prompt(prompt))})</h2>'
                        f'<div class="grid">{"".join(cells)}</div>')
    meta = {"form": FORM_VERSION, "prompts": prompt_sha256, "questions": [name for name, _, _ in FORM_QUESTIONS]}
    title = "Structural prompt review"
    if review_id:
        meta["review_id"] = review_id
        title += f" ({len(rendered):,} glyph pool)"
    meta_json = json.dumps(meta, ensure_ascii=False).replace("</", "<\\/")
    intro = (
        f"<h1>{title}</h1>"
        '<p class="note">Each prompt is an IDS pattern: ⿰ means left and right, ⿱ means over and under, '
        "and * stands for any component; each prompt is also spelt out in words. ⿰氵* asks for 氵 on the left. "
        "For each glyph, answer: "
        "is the requested component present in the stated place; is the glyph plausible as a character "
        "(something you could accept in an unfamiliar dictionary); and does it look like a real character "
        "you recognise, possibly redrawn. Answers save in this browser as you go. "
        "When finished, press Export to download the answers as JSON and to show them below for copying.</p>"
    )
    bar = ('<div class="bar"><label>Reviewer <input type="text" id="reviewer" style="width:12rem"></label> '
           '<span id="progress"></span> <button type="button" id="export">Export</button>'
           '<button type="button" id="clear">Clear</button> <span id="storage" class="note"></span></div>')
    tail = ('<h2>Exported answers</h2><textarea id="output" readonly></textarea>'
            f'<script type="application/json" id="form-meta">{meta_json}</script>'
            f"<script>{_FORM_SCRIPT}</script>")
    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en-GB"><head><meta charset="utf-8">',
        f"<title>{title}</title>",
        f"<style>{_FORM_CSS}</style></head><body>",
        intro + bar + f'<form id="review">{"".join(sections)}</form>' + tail,
        "</body></html>",
    ])


def review_key(prompts: Sequence[Mapping[str, Any]], slots: Mapping[str, list[dict[str, Any]]], *,
               prompt_sha256: str) -> dict[str, Any]:
    """Machine-readable unblinding key for the review form."""
    entries = []
    for number, prompt in enumerate(prompts, start=1):
        rows = []
        for slot_number, item in enumerate(slots[prompt["prompt_id"]], start=1):
            rows.append({
                "slot": slot_number,
                "membership": item["membership"],
                "index": item["index"],
                "rank": item.get("rank", item.get("svg_rank")),
                "draw": item.get("draw"),
                "also_in_top": bool(item.get("also_in_top", False)),
                "duplicate_in_random": bool(item.get("duplicate_in_random", False)),
            })
        entries.append({"form_key": f"p{number}", "prompt_id": prompt["prompt_id"],
                        "text": prompt["text"], "slots": rows})
    return {"form": FORM_VERSION, "prompt_sha256": prompt_sha256, "prompts": entries}


def render_key(prompts: Sequence[Mapping[str, Any]], slots: Mapping[str, list[dict[str, Any]]],
               scores: Mapping[str, Mapping[int, Mapping[str, Any]]], samples: SampleSet) -> str:
    """Unblinding key with reviewer columns left empty and unmeasured."""
    sections = []
    for prompt in prompts:
        pid = prompt["prompt_id"]
        rows = []
        for slot_number, item in enumerate(slots[pid], start=1):
            index = item["index"]
            info = scores[pid][index]
            prediction = info.get("prediction") or {}
            kids = ", ".join(f"{k['position']}:{k['child']} ({k['probability']:.3f})"
                             for k in prediction.get("children", []))
            nearest = _nearest(samples.summaries[index])
            nearest_text = " ".join(part for part in (
                nearest["char"] or "", nearest["codepoint"] or "",
                f"[{nearest['split']}]" if nearest["split"] else "",
                f"IoU {nearest['max_iou']:.3f}" if nearest["max_iou"] is not None else "",
            ) if part)
            rows.append([
                str(slot_number),
                _membership_text(item),
                str(index),
                f"{info['svg_score']:.4f}",
                f"{info['raw_score']:.4f}",
                f"{prediction.get('root', '')} ({prediction.get('root_probability', 0.0):.3f})",
                kids,
                nearest_text,
                _flags(item),
                "", "", "",
            ])
        head = ["Slot", "List and position", "Index", "Score (re-rendered)", "Score (raw)", "Predicted root",
                "Predicted children", "Nearest real match", "Flags", *REVIEW_COLUMNS]
        sections.append(f"<h2>{html.escape(prompt['text'])} ({html.escape(pid)})</h2>{_table(head, rows)}")
    body = ("<h1>Structural prompt key</h1>"
            "<p class=\"note\">Reviewer columns are unmeasured and deliberately empty.</p>" + "".join(sections))
    return _page("Structural prompt key", body)


def render_all(samples: SampleSet, rendered: Sequence[Rendered]) -> str:
    """Unfiltered contact sheet: every raw sample with its index and status."""
    cells = []
    for position, entry in enumerate(samples.entries):
        status = rendered[position].status
        cells.append(
            f'<div class="cell"><img alt="" src="{outline_data_uri(rendered[position].outline)}">'
            f"<div>index {position:04d} | {html.escape(status)} | "
            f"target {html.escape(str(entry.get('target_strokes')))}</div></div>"
        )
    body = "<h1>All samples, unfiltered</h1><p class=\"note\">SVG outlines of every sample, all indices.</p>" \
           f'<div class="grid">{"".join(cells)}</div>'
    return _page("All samples, unfiltered", body)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# ---------------------------------------------------------------------------------------------
# Stress test (no rejection training)
# ---------------------------------------------------------------------------------------------


def tile_permutation(seed: int, grid: int = TILE_GRID) -> list[int]:
    """A seeded, non-identity permutation of the ``grid * grid`` tiles."""
    count = grid * grid
    rng = np.random.default_rng(stable_seed(seed, "tile-permutation") % (2**63))
    permutation = rng.permutation(count)
    while np.array_equal(permutation, np.arange(count)):
        permutation = rng.permutation(count)
    return [int(value) for value in permutation]


def permute_tiles(mask: np.ndarray, permutation: Sequence[int], grid: int = TILE_GRID) -> np.ndarray:
    array = np.asarray(mask, dtype=bool)
    size = array.shape[0]
    if size % grid != 0:
        raise ValueError("the mask side must be divisible by the tile grid")
    tile = size // grid
    out = np.zeros_like(array)
    for destination, source in enumerate(permutation):
        dr, dc = divmod(destination, grid)
        sr, sc = divmod(int(source), grid)
        out[dr * tile : (dr + 1) * tile, dc * tile : (dc + 1) * tile] = \
            array[sr * tile : (sr + 1) * tile, sc * tile : (sc + 1) * tile]
    return out


def central_erasure(mask: np.ndarray, width: int = ERASE_WIDTH) -> tuple[np.ndarray, int]:
    """Erase a vertical strip of ``width`` columns centred on the glyph's middle column line."""
    array = np.asarray(mask, dtype=bool).copy()
    start = (array.shape[1] - width) // 2
    array[:, start : start + width] = False
    return array, start


def binary_to_sdf(mask: np.ndarray) -> np.ndarray:
    """The one preprocessing used for every stress variant: 4x nearest-neighbour expansion, then ``mask_to_sdf``."""
    return mask_to_sdf(S.expand_mask_4x(mask))


def _stress_candidates(data: StructuralData, lookup: Callable[[Sequence[int]], np.ndarray],
                       mmah: Mapping[str, tuple[dict, dict]] | None) -> tuple[list[dict[str, Any]], Counter]:
    """Clean binary F queries (⿰ or ⿱), with Make Me a Hanzi groups when available."""
    rows = {(row["split"], row["codepoint"]): row for row in data.rows}
    exclusions: Counter[str] = Counter()
    candidates = []
    for query in data.queries:
        root, children = query["label"][0], list(query["label"][1])
        if query["group"] != "F" or root not in BINARY_ROOTS:
            continue
        row = rows[(query["split"], query["codepoint"])]
        ink = np.asarray(lookup([row["cache_index"]]))[0, 0] > 0
        labels = None
        if mmah is not None:
            char = chr(query["codepoint"])
            if char not in mmah:
                exclusions["no_mmah_record"] += 1
                continue
            record, graphic = mmah[char]
            if mmah_operator(record) != root:
                exclusions["operator_mismatch"] += 1
                continue
            if top_level_child_tokens(record) != children:
                exclusions["child_mismatch"] += 1
                continue
            label_map, keys = component_label_map(record, graphic, ink, return_keys=True)
            if label_map is None or keys != list(range(len(children))):
                exclusions["groups_missing"] += 1
                continue
            labels = np.asarray(label_map, dtype=np.int64)
        candidates.append({"split": query["split"], "codepoint": int(query["codepoint"]), "root": root,
                           "children": tuple(children), "ink": ink, "labels": labels})
    return candidates, exclusions


def _change_summary(control: np.ndarray, altered: np.ndarray) -> dict[str, Any]:
    change = altered - control
    median = float(np.median(control)) if control.size else None
    above = int(np.count_nonzero(altered > median)) if median is not None else 0
    return {
        "n": int(control.size),
        "mean_control": _mean(control),
        "mean_altered": _mean(altered),
        "mean_change": _mean(change),
        "ties": int(np.count_nonzero(np.abs(change) <= TIE_TOLERANCE)),
        "decreased": int(np.count_nonzero(change < -TIE_TOLERANCE)),
        "increased": int(np.count_nonzero(change > TIE_TOLERANCE)),
        "median_control": median,
        "altered_above_median_control": above,
        "altered_above_median_control_share": None if control.size == 0 else above / control.size,
    }


def _mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if values.size else None


def run_stress(reader: torch.nn.Module, data: StructuralData, lookup: Callable[[Sequence[int]], np.ndarray],
               mmah: Mapping[str, tuple[dict, dict]] | None, *, seed: int, device: torch.device,
               batch_size: int) -> dict[str, Any]:
    """Score the correct partial event at each position under erasure and tile permutation.

    Control and every altered mask use the same preprocessing (:func:`binary_to_sdf`). Erasure
    of the requested group versus its sibling needs the MMAH groups and is unmeasured without them.
    """
    candidates, exclusions = _stress_candidates(data, lookup, mmah)
    source = "make_me_a_hanzi_intersection" if mmah is not None else "all_binary_f"
    permutation = tile_permutation(seed)
    if not candidates:
        return {"status": "unmeasured", "reason": "no clean binary F examples",
                "examples_source": source, "examples": 0, "exclusions": dict(exclusions)}

    variants = ["control"]
    if mmah is not None:
        variants += ["erase_group_1", "erase_group_2"]
    variants += ["tile_permutation", "central_erasure"]

    scores = {name: np.zeros((len(candidates), 2)) for name in variants}
    start_column = None
    was_training = reader.training
    reader.eval()
    try:
        with torch.no_grad():
            step = max(1, batch_size // len(variants))
            for start in range(0, len(candidates), step):
                chunk = candidates[start : start + step]
                masks: list[np.ndarray] = []
                for candidate in chunk:
                    ink = candidate["ink"]
                    per_variant = {"control": ink, "tile_permutation": permute_tiles(ink, permutation)}
                    per_variant["central_erasure"], start_column = central_erasure(ink)
                    if mmah is not None:
                        labels = candidate["labels"]
                        per_variant["erase_group_1"] = ink & (labels != 1)
                        per_variant["erase_group_2"] = ink & (labels != 2)
                    masks.extend(per_variant[name] for name in variants)
                sdfs = np.stack([binary_to_sdf(mask)[None] for mask in masks]).astype(np.float32)
                output = reader(torch.as_tensor(sdfs, device=device))
                for position in range(2):
                    events = []
                    for candidate in chunk:
                        event = PartialEvent(data.operator_index[candidate["root"]], tuple(
                            data.child_index[candidate["children"][position]] if slot == position else None
                            for slot in range(2)))
                        events.extend([[event]] * len(variants))
                    values = event_log_prob(output, events, query_index=reader.query_index,
                                            arity_by_root_index=reader.arity_by_root_index)
                    values = values.detach().cpu().numpy().reshape(len(chunk), len(variants))
                    for offset in range(len(chunk)):
                        for column, name in enumerate(variants):
                            scores[name][start + offset, position] = _finite(values[offset, column])
    finally:
        reader.train(was_training)

    positions: dict[str, Any] = {}
    medians = {}
    for position in range(2):
        control = scores["control"][:, position]
        medians[position] = float(np.median(control))
        positions[str(position)] = {
            "tile_permutation": _change_summary(control, scores["tile_permutation"][:, position]),
            "central_erasure": _change_summary(control, scores["central_erasure"][:, position]),
        }
    records = []
    for item, candidate in enumerate(candidates):
        records.append({
            "split": candidate["split"],
            "codepoint": candidate["codepoint"],
            "root": candidate["root"],
            "children": list(candidate["children"]),
            "scores": {name: [float(scores[name][item, p]) for p in range(2)] for name in variants},
            # A tile-permuted glyph scoring above the clean median for its position is a confident malformed case.
            "tile_permutation_above_median_control": [
                bool(scores["tile_permutation"][item, p] > medians[p]) for p in range(2)
            ],
        })
    result: dict[str, Any] = {
        "status": "measured",
        "examples_source": source,
        "examples": len(candidates),
        "exclusions": dict(exclusions),
        "tie_tolerance": TIE_TOLERANCE,
        "preprocessing": "binary 128 px mask, nearest-neighbour 4x expansion, mask_to_sdf; "
                         "identical for control and altered masks",
        "tile_permutation": {"grid": TILE_GRID, "tile_px": GLYPH_SIZE // TILE_GRID, "seed": seed,
                             "permutation": permutation},
        "central_erasure": {"start_column": start_column, "width": ERASE_WIDTH},
        "positions": positions,
        "records": records,
    }
    if mmah is None:
        result["group_erasure"] = {"status": "unmeasured",
                                   "reason": "Make Me a Hanzi dictionary and graphics files were not both found"}
    else:
        group: dict[str, Any] = {"status": "measured", "positions": {}}
        for position in range(2):
            control = scores["control"][:, position]
            self_drop = control - scores[f"erase_group_{position + 1}"][:, position]
            sibling_drop = control - scores[f"erase_group_{2 - position}"][:, position]
            group["positions"][str(position)] = {
                "n": int(control.size),
                "mean_self_drop": _mean(self_drop),
                "mean_sibling_drop": _mean(sibling_drop),
                "self_drop_greater": int(np.count_nonzero(self_drop > sibling_drop + TIE_TOLERANCE)),
                "sibling_drop_greater": int(np.count_nonzero(sibling_drop > self_drop + TIE_TOLERANCE)),
                "ties": int(np.count_nonzero(np.abs(self_drop - sibling_drop) <= TIE_TOLERANCE)),
            }
        result["group_erasure"] = group
    return result


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------


def _mmah_reference(data: StructuralData, dictionary: Path | None, graphics: Path | None):
    if dictionary is None or graphics is None or not Path(dictionary).is_file() or not Path(graphics).is_file():
        return None
    chars = {chr(query["codepoint"]) for query in data.queries if query["group"] == "F"}
    return load_mmah(dictionary, graphics, chars)


def _scored_maps(rendered: Sequence[Rendered], prompt_events: Sequence[PartialEvent], *, data: StructuralData,
                 reader: torch.nn.Module, raw: np.ndarray, device: torch.device, batch_size: int):
    scored = [item.index for item in rendered if item.status == "scored"]
    if not scored:
        return [], {}, {}, {}
    svg_images = np.stack([rendered[index].sdf for index in scored])[:, None].astype(np.float32)
    raw_images = raw[scored][:, None].astype(np.float32)
    svg_scores, svg_predictions = score_images(reader, data, svg_images, prompt_events,
                                               device=device, batch_size=batch_size)
    raw_scores, _ = score_images(reader, data, raw_images, prompt_events, device=device, batch_size=batch_size)
    svg_map = {p: {index: float(svg_scores[k, p]) for k, index in enumerate(scored)}
               for p in range(len(prompt_events))}
    raw_map = {p: {index: float(raw_scores[k, p]) for k, index in enumerate(scored)}
               for p in range(len(prompt_events))}
    predictions = {index: svg_predictions[k] for k, index in enumerate(scored)}
    return scored, svg_map, raw_map, predictions


def run(args: argparse.Namespace) -> dict[str, Any]:
    sampling_sha = getattr(args, "sampling_sha256", None)
    raw_sha = getattr(args, "raw_sha256", None)
    if (sampling_sha is None) != (raw_sha is None):
        raise AuditError("supply both --sampling-sha256 and --raw-sha256 for another pool")
    repeat = sampling_sha is not None
    if not repeat:
        sampling_sha, raw_sha = ARCHIVED_SAMPLING_SHA256, ARCHIVED_RAW_SHA256
    device = resolve_device(args.device)
    out_dir = default_output_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_structural_data(args.data)
    data_sha = sha256_file(args.data)
    row_sha = cs.row_order_sha256(data)
    selected = load_selection(args.selection, data_sha256=data_sha, row_sha256=row_sha)

    frozen = build_prompts(data, data_manifest_sha256=data_sha)
    _write_json(out_dir / "prompts.json", frozen)
    prompts = frozen["prompts"]
    events = [prompt_event(data, prompt) for prompt in prompts]

    samples = load_samples(args.samples, sampling_sha256=sampling_sha, raw_sha256=raw_sha)
    # Identical prompts across pools must not put controls in the same positions.
    blind_seed = stable_seed(args.seed, "pool", samples.sampling_sha256) if repeat else args.seed
    reader, epoch = load_reader(data, selected, data_sha256=data_sha, device=device)
    rendered = render_samples(samples)
    scored, svg_map, raw_map, predictions = _scored_maps(
        rendered, events, data=data, reader=reader, raw=samples.raw, device=device, batch_size=args.batch_size)

    lists: dict[str, dict[str, Any]] = {}
    slots: dict[str, list[dict[str, Any]]] = {}
    key_scores: dict[str, dict[int, dict[str, Any]]] = {}
    for position, prompt in enumerate(prompts):
        pid = prompt["prompt_id"]
        built = build_lists(pid, svg_map.get(position, {}), raw_map.get(position, {}), seed=args.seed)
        lists[pid] = built
        slots[pid] = blind_slots(pid, built, seed=blind_seed)
        key_scores[pid] = {}
        for item in slots[pid]:
            index = item["index"]
            key_scores[pid].setdefault(index, {
                "svg_score": svg_map[position][index],
                "raw_score": raw_map[position][index],
                "prediction": predictions[index],
            })
    review_rows = _review_rows(prompts, lists)

    _write_text(out_dir / "blind.html", render_blind(prompts, slots, rendered))
    _write_text(out_dir / "key.html", render_key(prompts, slots, key_scores, samples))
    _write_text(out_dir / "all.html", render_all(samples, rendered))
    key = review_key(prompts, slots, prompt_sha256=frozen["prompt_sha256"])
    if repeat:
        # Bind saved answers to the pool, prompts and exact slot order without exposing the key.
        identity = canonical_json([samples.sampling_sha256, samples.raw_sha256, key])
        key["review_id"] = f"{len(rendered)}_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
    _write_text(out_dir / "review_form.html",
                render_review_form(prompts, slots, rendered, prompt_sha256=frozen["prompt_sha256"],
                                   review_id=key.get("review_id")))
    _write_json(out_dir / "key.json", key)
    records = _score_records(samples, rendered, prompts, svg_map, raw_map, predictions, lists)
    _write_jsonl(out_dir / "scores.jsonl", records)

    cache = cs.check_sdf_cache(args.sdf_cache, data)
    lookup = cs.make_sdf_lookup(cache)
    mmah = _mmah_reference(data, args.mmah_dictionary, args.mmah_graphics)
    stress = run_stress(reader, data, lookup, mmah, seed=args.seed, device=device, batch_size=args.batch_size)
    _write_json(out_dir / "stress.json", stress)

    summary = _audit_summary(samples, rendered, frozen, review_rows, stress, records,
                             selected=selected, epoch=epoch, data_sha=data_sha, seed=args.seed)
    if repeat:
        summary.update(review_id=key["review_id"], blind_seed=blind_seed)
    _write_json(out_dir / "audit_summary.json", summary)
    return {
        "out_dir": str(out_dir),
        "scored": len(scored),
        "prompt_sha256": frozen["prompt_sha256"],
        "stress_status": stress["status"],
        "data_manifest_sha256": data_sha,
    }


def _review_rows(prompts, lists) -> list[dict[str, Any]]:
    rows = []
    for prompt in prompts:
        built = lists[prompt["prompt_id"]]
        rows.append({
            "prompt_id": prompt["prompt_id"],
            "eligible": built["eligible"],
            "top_n": len(built["top"]),
            "random_n": len(built["random"]),
            "top_mean_score": _mean(np.array([item["score"] for item in built["top"]], dtype=np.float64)),
            "random_mean_score": _mean(np.array([item["score"] for item in built["random"]], dtype=np.float64)),
            "duplicate_draws": sum(item["duplicate_in_random"] for item in built["random"]),
            "random_also_in_top": sum(item["also_in_top"] for item in built["random"]),
            "unstable_top": sum(item["unstable"] for item in built["top"]),
        })
    return rows


def _score_records(samples, rendered, prompts, svg_map, raw_map, predictions, lists):
    records = []
    for position, entry in enumerate(samples.entries):
        item = rendered[position]
        scored = item.status == "scored"
        ranks = {}
        unstable = []
        for p, prompt in enumerate(prompts):
            built = lists[prompt["prompt_id"]]
            if scored:
                svg_rank = built["svg_rank"][position]
                raw_rank = built["raw_rank"][position]
                shift = svg_rank - raw_rank
                flag = abs(shift) > RANK_SHIFT_THRESHOLD
                ranks[prompt["prompt_id"]] = {"svg": svg_rank, "raw": raw_rank, "shift": shift, "unstable": flag}
                if flag:
                    unstable.append(prompt["prompt_id"])
        records.append({
            "index": position,
            "status": item.status,
            "error": item.error,
            "valid": bool(entry.get("valid")),
            "blank": bool(entry.get("blank")),
            "target_strokes": entry.get("target_strokes"),
            "svg_scores": {prompt["prompt_id"]: svg_map.get(p, {}).get(position) for p, prompt in enumerate(prompts)},
            "raw_scores": {prompt["prompt_id"]: raw_map.get(p, {}).get(position) for p, prompt in enumerate(prompts)},
            "ranks": ranks,
            "unstable_prompts": unstable,
            "prediction": predictions.get(position),
            "archived": {
                "novelty": samples.summaries[position].get("novelty"),
                "well_formed": samples.summaries[position].get("well_formed"),
                "readable": samples.summaries[position].get("readable"),
                "inventive": samples.summaries[position].get("inventive"),
            },
        })
    return records


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(canonical_json(record) + "\n" for record in records), encoding="utf-8")


def _audit_summary(samples, rendered, frozen, review_rows, stress, records, *, selected, epoch, data_sha, seed):
    statuses = Counter(item.status for item in rendered)
    return {
        "objective_version": frozen.get("objective_version"),
        "seed": seed,
        "data_manifest_sha256": data_sha,
        "checkpoint": {"path": f"{selected.path.parent.name}/{selected.path.name}", "sha256": selected.sha256,
                       "epoch": epoch,
                       "arm": selected.arm, "init": selected.init, "objective": selected.objective},
        "archive": {"sampling_sha256": samples.sampling_sha256, "raw_sha256": samples.raw_sha256},
        "rank_shift_threshold": RANK_SHIFT_THRESHOLD,
        "counts": {
            "samples": len(rendered),
            "scored": statuses.get("scored", 0),
            "blank": statuses.get("blank", 0),
            "invalid": statuses.get("invalid", 0),
            "missing_svg": statuses.get("missing_svg", 0),
            "render_error": statuses.get("render_error", 0),
            "unstable_prompt_scores": sum(len(record["unstable_prompts"]) for record in records),
        },
        "prompts": {
            "count": len(frozen["prompts"]),
            "prompt_sha256": frozen["prompt_sha256"],
            "ids": [prompt["prompt_id"] for prompt in frozen["prompts"]],
            "texts": [prompt["text"] for prompt in frozen["prompts"]],
            "tie_policy": frozen["tie_policy"],
        },
        "per_prompt": review_rows,
        "stress": {key: stress[key] for key in stress if key != "records"},
        "limitations": [
            f"The pool is one finite set of {len(rendered)} draws, so a requested shape may be absent.",
            "The earlier novelty filter admitted redraws, so redraw share is unmeasured here.",
            "Scores come from a reader that was trained on glyphs. They estimate structural compatibility, "
            "not human plausibility.",
        ],
        "human_review": "unmeasured",
        "human_review_fields": dict(HUMAN_REVIEW_FIELDS),
    }


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def _digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a 64-digit hexadecimal SHA-256 digest")
    return value.lower()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="structural data manifest.json")
    parser.add_argument("--selection", type=Path, required=True, help="selection.json from the comparison")
    parser.add_argument("--samples", type=Path, required=True, help="sample directory with sampling.json")
    parser.add_argument("--sampling-sha256", type=_digest, help="expected sampling.json digest for a repeat")
    parser.add_argument("--raw-sha256", type=_digest, help="expected raw SDF tensor digest for a repeat")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; defaults to the best available")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sdf-cache", type=Path, default=DEFAULT_CACHE_PREFIX)
    parser.add_argument("--mmah-dictionary", type=Path, default=MMAH_DICTIONARY_PATH)
    parser.add_argument("--mmah-graphics", type=Path, default=MMAH_GRAPHICS_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/structural-samples"))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
