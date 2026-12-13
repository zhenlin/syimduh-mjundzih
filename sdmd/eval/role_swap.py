"""Numerical metrics for matched phonetic and semantic role swaps."""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def _js_divergence(logits_a: Tensor, logits_b: Tensor) -> Tensor:
    """Per-row Jensen–Shannon divergence, evaluated in natural-log units."""
    def log_probs(logits: Tensor) -> Tensor:
        # Promote low-precision outputs before centring. Keep float64 inputs
        # in their source dtype until centred, then calculate in float32.
        values = logits
        if values.dtype != torch.float64:
            values = values.to(torch.float32)
        centred = values - values.max(dim=-1, keepdim=True).values
        return F.log_softmax(centred.clamp_min(-1e30).to(torch.float32), dim=-1)

    log_a = log_probs(logits_a)
    log_b = log_probs(logits_b)
    p, q = log_a.exp(), log_b.exp()
    log_mixture = torch.logaddexp(log_a, log_b) - 0.6931471805599453
    # logaddexp(a, a) - log(2) can differ from a by a few float32 ulps.
    # Preserve identical distributions exactly so their JS is exactly zero.
    log_mixture = torch.where(log_a == log_b, log_a, log_mixture)
    # log probabilities stay finite even when their exponentials underflow,
    # so zero-probability categories contribute exactly zero without NaNs.
    result = 0.5 * (
        (p * (log_a - log_mixture)).sum(dim=-1)
        + (q * (log_b - log_mixture)).sum(dim=-1)
    )
    # Round-off in the KL sums can produce tiny negative values.
    return result.clamp_min(0.0)


def _summary(values: Tensor) -> dict[str, int | float | None]:
    n = int(values.numel())
    if n == 0:
        return {"n": 0, "mean_d": None, "win_fraction": None}
    # Ties receive half credit. The comparison is exact by design: D is the
    # difference between two non-negative divergences from the same logits.
    positive = int((values > 0).sum())
    ties = int((values == 0).sum())
    return {
        "n": n,
        "mean_d": float(values.mean()),
        "win_fraction": (positive + 0.5 * ties) / n,
    }


@torch.no_grad()
def role_swap_metrics(
    original_logits: Tensor,
    phonetic_logits: Tensor,
    semantic_logits: Tensor,
    phonetic_side: Tensor,
) -> dict[str, object]:
    """Summarise whether phonetic swaps move Mandarin predictions more.

    Each row is a matched triple: original glyph, phonetic-only replacement,
    and semantic-only replacement. ``phonetic_side`` is 0 for left and 1 for
    right. Divergences are computed between Mandarin softmax distributions
    using natural logarithms. No sample-size threshold or pass decision is
    applied.

    The returned mapping is JSON-friendly. ``per_example`` contains both
    divergences and D for each matched triple. ``overall`` and ``by_side`` give
    the mean ``D = JS_phon - JS_sem`` and its win fraction (ties count half).
    ``macro`` gives the equally weighted side means when both orientations
    occur. ``fixed_side_baselines`` scores rules that always react more to
    phonetic changes on the named side, both at the observed side frequencies
    and with equal weight for the two sides.
    """
    logits = (original_logits, phonetic_logits, semantic_logits)
    names = ("original_logits", "phonetic_logits", "semantic_logits")
    for name, value in zip(names, logits, strict=True):
        if not isinstance(value, Tensor) or value.ndim != 2:
            raise ValueError(f"{name} must be a tensor with shape (B, K)")
        if not value.is_floating_point():
            raise ValueError(f"{name} must have a floating-point dtype")
        if value.shape[1] < 1:
            raise ValueError(f"{name} must have at least one logit class (K >= 1)")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")
    if not (original_logits.shape == phonetic_logits.shape == semantic_logits.shape):
        raise ValueError("all logit tensors must have the same shape (B, K)")
    if not (original_logits.device == phonetic_logits.device == semantic_logits.device):
        raise ValueError("all logit tensors must be on the same device")
    if not isinstance(phonetic_side, Tensor) or phonetic_side.shape != (original_logits.shape[0],):
        raise ValueError("phonetic_side must have shape (B,)")
    if phonetic_side.dtype == torch.bool or phonetic_side.is_floating_point() or phonetic_side.is_complex():
        raise ValueError("phonetic_side must have an integer dtype with values 0 or 1")
    if phonetic_side.device != original_logits.device:
        raise ValueError("phonetic_side must be on the same device as the logit tensors")
    if bool(((phonetic_side < 0) | (phonetic_side > 1)).any()):
        raise ValueError("phonetic_side values must be 0 (left) or 1 (right)")

    js_phon = _js_divergence(original_logits, phonetic_logits)
    js_sem = _js_divergence(original_logits, semantic_logits)
    d = js_phon - js_sem
    sides = phonetic_side.to(torch.long)
    left = _summary(d[sides == 0])
    right = _summary(d[sides == 1])
    overall = _summary(d)
    macro = None
    if left["mean_d"] is not None and right["mean_d"] is not None:
        macro = {
            "mean_d": (left["mean_d"] + right["mean_d"]) / 2,
            "win_fraction": (left["win_fraction"] + right["win_fraction"]) / 2,
        }

    def fixed_baseline(side: int) -> dict[str, float | None]:
        # This positional shortcut predicts the phonetic role solely from the
        # observed frequency of that side; its balanced score is exactly 1/2.
        if sides.numel() == 0:
            return {"observed_win_fraction": None, "balanced_win_fraction": None}
        observed = int((sides == side).sum()) / sides.numel()
        both_sides = bool((sides == 0).any()) and bool((sides == 1).any())
        return {
            "observed_win_fraction": observed,
            "balanced_win_fraction": 0.5 if both_sides else None,
        }

    return {
        "per_example": {
            "phonetic_side": sides.cpu().tolist(),
            "js_phon": js_phon.cpu().tolist(),
            "js_sem": js_sem.cpu().tolist(),
            "d": d.cpu().tolist(),
        },
        "overall": overall,
        "by_side": {"left": left, "right": right},
        "macro": macro,
        "fixed_side_baselines": {
            "always_left": fixed_baseline(0),
            "always_right": fixed_baseline(1),
        },
    }
