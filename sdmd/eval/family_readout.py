"""Small supervised readouts for cached representation family diagnostics."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _make_head(kind: str, num_classes: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(256, num_classes)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, num_classes))
    raise ValueError("kind must be 'linear' or 'mlp'")


def _check_finite_batched(values: Tensor, batch_size: int, name: str) -> None:
    """Check finiteness without allocating a full-cache boolean tensor."""
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            if not bool(torch.isfinite(values[start:start + batch_size]).all()):
                raise ValueError(f"{name} must be finite")


def _channels_last_if_cuda(values: Tensor, device: torch.device, tail: nn.Module | None) -> Tensor:
    if device.type == "cuda" and tail is not None and values.ndim == 4:
        return values.contiguous(memory_format=torch.channels_last)
    return values


def fit_readout(
    train_x: Tensor,
    train_y: Tensor,
    train_weight: Tensor,
    query_x: Tensor,
    num_classes: int,
    *,
    kind: str,
    seed: int,
    epochs: int = 40,
    batch_size: int = 256,
    profile_steps: int = 0,
    tail: nn.Module | None = None,
) -> tuple[Tensor | None, dict[str, Any]]:
    """Fit a linear or MLP readout, optionally training a supplied feature tail.

    Cached vectors have width 256. With ``tail``, inputs instead have shape
    ``(N, 192, 16, 16)`` and the module must return vectors of shape ``(N, 256)``.
    Profiling trains exactly ``profile_steps`` batches and skips query inference.
    """
    if kind not in {"linear", "mlp"}:
        raise ValueError("kind must be 'linear' or 'mlp'")
    if isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if epochs < 1 or batch_size < 1 or profile_steps < 0:
        raise ValueError("epochs and batch_size must be positive; profile_steps non-negative")
    if train_x.ndim < 2 or query_x.ndim != train_x.ndim:
        raise ValueError("train_x and query_x must have matching rank >= 2")
    if train_x.shape[0] == 0 or query_x.shape[0] == 0:
        raise ValueError("training and query inputs must be non-empty")
    if (
        train_x.device != train_y.device
        or train_x.device != train_weight.device
        or train_x.device != query_x.device
    ):
        raise ValueError("all input tensors must be on the same device")
    if (
        train_y.ndim != 1
        or train_weight.ndim != 1
        or len(train_y) != len(train_x)
        or len(train_weight) != len(train_x)
    ):
        raise ValueError("train_y and train_weight must have shape (N,) matching train_x")
    if train_y.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("train_y must contain integer class labels")
    if bool(((train_y < 0) | (train_y >= num_classes)).any()):
        raise ValueError("train_y contains a class outside [0, num_classes)")
    if not bool(torch.isfinite(train_weight).all()) or bool((train_weight < 0).any()):
        raise ValueError("train_weight must contain finite, non-negative weights")
    device = train_x.device
    expected_shape = (192, 16, 16) if tail is not None else (256,)
    if tuple(train_x.shape[1:]) != expected_shape or tuple(query_x.shape[1:]) != expected_shape:
        raise ValueError(f"input rows must have shape {expected_shape}")
    _check_finite_batched(train_x, batch_size, "train_x")
    _check_finite_batched(query_x, batch_size, "query_x")
    if tail is not None and any(
        parameter.device != train_x.device for parameter in tail.parameters()
    ):
        raise ValueError("tail parameters must be on the input device")
    if tail is not None and device.type == "cuda":
        tail.to(memory_format=torch.channels_last)

    # Isolate head initialisation from caller RNG state and keep deterministic
    # minibatch order on its own CPU generator.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        head = _make_head(kind, num_classes).to(device)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(seed ^ 0x5EED5EED)

    parameters: list[dict[str, Any]] = [{"params": head.parameters(), "lr": 3e-3}]
    if tail is not None:
        parameters.insert(0, {"params": tail.parameters(), "lr": 3e-5})
    optimizer_kwargs: dict[str, Any] = {"weight_decay": 0.01}
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(parameters, **optimizer_kwargs)

    batches_per_epoch = math.ceil(len(train_x) / batch_size)
    total_steps = profile_steps if profile_steps else epochs * batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1)
    )
    steps = 0
    samples = 0
    loss_sum = 0.0
    online_correct_weight = 0.0
    online_weight_sum = 0.0
    start_time = time.perf_counter()
    head.train()
    if tail is not None:
        tail.train()

    while steps < total_steps:
        order = torch.randperm(len(train_x), generator=shuffle_generator)
        for offset in range(0, len(order), batch_size):
            if steps >= total_steps:
                break
            cpu_indices = order[offset:offset + batch_size]
            indices = cpu_indices.to(device)
            x = train_x.index_select(0, indices)
            x = _channels_last_if_cuda(x, device, tail)
            y = train_y.index_select(0, indices).long()
            weight = train_weight.index_select(0, indices).float()
            optimizer.zero_grad(set_to_none=True)
            autocast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else torch.autocast("cpu", enabled=False)
            )
            with autocast:
                vectors = tail(x) if tail is not None else x
                if vectors.shape != (len(x), 256):
                    raise ValueError("tail must return vectors with shape (B, 256)")
                head_input = F.normalize(vectors.float(), dim=1) * math.sqrt(256)
                logits = head(head_input)
                per_item_loss = F.cross_entropy(logits.float(), y, reduction="none")
                loss = (per_item_loss * weight).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("readout training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for group in optimizer.param_groups for parameter in group["params"]],
                max_norm=1.0,
            )
            optimizer.step()
            scheduler.step()
            samples += len(x)
            loss_sum += float(loss.detach())
            online_correct_weight += float(
                ((logits.detach().argmax(dim=1) == y).float() * weight).sum()
            )
            online_weight_sum += float(weight.sum())
            steps += 1

    elapsed = max(time.perf_counter() - start_time, 0.0)
    stats: dict[str, Any] = {
        "kind": kind,
        "tail": tail is not None,
        "seed": seed,
        "steps": steps,
        "samples": samples,
        "epochs": epochs,
        "batch_size": batch_size,
        "mean_loss": loss_sum / steps if steps else None,
        "train_top1": None,
        "train_top1_online": (
            online_correct_weight / online_weight_sum if online_weight_sum > 0 else None
        ),
        "elapsed_seconds": elapsed,
        "samples_per_second": samples / elapsed if elapsed > 0 else 0.0,
        "profiled": profile_steps > 0,
    }
    if profile_steps:
        return None, stats

    head.eval()
    if tail is not None:
        tail.eval()
    logits_out: list[Tensor] = []
    train_correct_weight = 0.0
    train_weight_sum = 0.0
    with torch.inference_mode():
        for start in range(0, len(train_x), batch_size):
            x = train_x[start:start + batch_size]
            x = _channels_last_if_cuda(x, device, tail)
            y = train_y[start:start + batch_size].long()
            weight = train_weight[start:start + batch_size].float()
            vectors = tail(x) if tail is not None else x
            head_input = F.normalize(vectors.float(), dim=1) * math.sqrt(256)
            predictions = head(head_input).argmax(dim=1)
            train_correct_weight += float(((predictions == y).float() * weight).sum())
            train_weight_sum += float(weight.sum())

        for start in range(0, len(query_x), batch_size):
            x = query_x[start:start + batch_size]
            x = _channels_last_if_cuda(x, device, tail)
            vectors = tail(x) if tail is not None else x
            head_input = F.normalize(vectors.float(), dim=1) * math.sqrt(256)
            logits_out.append(head(head_input).float().cpu())
    query_logits = torch.cat(logits_out, dim=0).detach()
    stats["train_top1"] = (
        train_correct_weight / train_weight_sum if train_weight_sum > 0 else None
    )
    stats["query_samples"] = len(query_x)
    return query_logits, stats
