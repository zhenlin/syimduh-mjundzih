"""Numerically stable ODE sampling helpers for rectified-flow models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn

from sdmd.glyph.vectorise import sdf_to_svg


def _velocity(model: nn.Module, x: Tensor, t: Tensor,
              conditions: Mapping[str, Tensor] | None, cfg_scale: float) -> Tensor:
    kwargs = dict(conditions or {})
    with _autocast(x.device):
        if not kwargs or cfg_scale == 1.0:
            value = model(x, t, **kwargs)
        else:
            # The unconditional branch deliberately removes every condition,
            # including layout tensors, as required for classifier-free guidance.
            uncond = model(x, t)
            cond = model(x, t, **kwargs)
            value = uncond.float() + cfg_scale * (cond.float() - uncond.float())
    if not isinstance(value, Tensor) or value.shape != x.shape:
        raise ValueError(f"model must return velocity with shape {tuple(x.shape)}")
    if not torch.isfinite(value).all():
        raise FloatingPointError("model returned non-finite velocity")
    return value.float()


def _autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


def _integrate(model: nn.Module, state: Tensor, *, conditions: Mapping[str, Tensor] | None,
               steps: int, method: str, cfg_scale: float, reverse: bool) -> Tensor:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if method not in {"euler", "heun"}:
        raise ValueError("method must be 'euler' or 'heun'")
    if not np.isfinite(cfg_scale) or cfg_scale < 0:
        raise ValueError("cfg_scale must be finite and non-negative")
    if state.ndim != 4 or state.shape[1:] != (1, 128, 128):
        raise ValueError("state must have shape (B, 1, 128, 128)")
    if not torch.isfinite(state).all():
        raise ValueError("state must contain only finite values")
    batch = state.shape[0]
    sign = -1.0 if reverse else 1.0
    times = torch.linspace(1.0, 0.0, steps + 1, device=state.device) if reverse else torch.linspace(0.0, 1.0, steps + 1, device=state.device)
    result = state.float()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for index in range(steps):
                t0, t1 = times[index], times[index + 1]
                dt = sign / steps
                t_batch = t0.expand(batch)
                v0 = _velocity(model, result, t_batch, conditions, cfg_scale)
                proposal = result + dt * v0
                if method == "heun":
                    v1 = _velocity(model, proposal, t1.expand(batch), conditions, cfg_scale)
                    result = result + (dt * 0.5) * (v0 + v1)
                else:
                    result = proposal
                if not torch.isfinite(result).all():
                    raise FloatingPointError(f"non-finite flow state after step {index + 1}")
    finally:
        model.train(was_training)
    return result


def sample_flow(model: nn.Module, noise: Tensor, *, conditions: Mapping[str, Tensor] | None = None,
                steps: int = 32, method: str = "heun", cfg_scale: float = 1.0) -> Tensor:
    """Integrate the flow from Gaussian noise at t=0 to an SDF at t=1."""
    return _integrate(model, noise, conditions=conditions, steps=steps,
                      method=method, cfg_scale=cfg_scale, reverse=False)


def invert_flow(model: nn.Module, sdfs: Tensor, *, conditions: Mapping[str, Tensor] | None = None,
                steps: int = 32, method: str = "heun", cfg_scale: float = 1.0) -> Tensor:
    """Integrate an SDF backwards from t=1 to its latent at t=0."""
    return _integrate(model, sdfs, conditions=conditions, steps=steps,
                      method=method, cfg_scale=cfg_scale, reverse=True)


def slerp(a: Tensor, b: Tensor, amount: float | Tensor) -> Tensor:
    """Spherical interpolation of batched latents with safe linear fallbacks.

    Endpoints are returned exactly. Zero-length, nearly parallel and
    antipodal vectors use linear interpolation to avoid unstable divisions.
    """
    if a.shape != b.shape or a.ndim < 1:
        raise ValueError("a and b must have the same non-scalar shape")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("latents must contain only finite values")
    lam = torch.as_tensor(amount, dtype=torch.float32, device=a.device)
    if not torch.isfinite(lam).all() or (lam < 0).any() or (lam > 1).any():
        raise ValueError("amount must be finite and in [0, 1]")
    if lam.ndim == 0:
        lam = lam.expand(a.shape[0] if a.ndim > 1 else 1)
    if a.ndim > 1 and lam.numel() not in (1, a.shape[0]):
        raise ValueError("amount must be scalar or have one value per batch item")
    if a.ndim == 1:
        lam = lam.reshape(())
        expand_shape = (1,) * a.ndim
    else:
        lam = lam.reshape(-1)
        if lam.numel() == 1:
            lam = lam.expand(a.shape[0])
        expand_shape = (a.shape[0],) + (1,) * (a.ndim - 1)
    l = lam.reshape(expand_shape)
    af, bf = a.float(), b.float()
    dims = tuple(range(1, a.ndim)) if a.ndim > 1 else (0,)
    an, bn = torch.linalg.vector_norm(af, dim=dims, keepdim=True), torch.linalg.vector_norm(bf, dim=dims, keepdim=True)
    safe = (an > 1e-8) & (bn > 1e-8)
    au = af / an.clamp_min(1e-8)
    bu = bf / bn.clamp_min(1e-8)
    dot = (au * bu).sum(dim=dims, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    valid = safe & (sin_theta.abs() > 1e-5) & (dot.abs() < 0.9995)
    spherical = (torch.sin((1 - l) * theta) / sin_theta.clamp_min(1e-8)) * af + (torch.sin(l * theta) / sin_theta.clamp_min(1e-8)) * bf
    linear = (1 - l) * af + l * bf
    result = torch.where(valid, spherical, linear)
    result = torch.where(l == 0, af, torch.where(l == 1, bf, result))
    return result.to(dtype=a.dtype)


def save_samples(sdfs: Tensor, out_dir: Path) -> dict[str, Any]:
    """Save raw SDFs, a PNG contact sheet and an SVG for each sample.

    Invalid/non-finite and blank fields are recorded and represented by a
    valid empty SVG, so a batch can still be inspected in full.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sdfs.ndim == 4 and sdfs.shape[1] == 1:
        fields = sdfs[:, 0]
    elif sdfs.ndim == 3:
        fields = sdfs
    else:
        raise ValueError("sdfs must have shape (N, 1, H, W) or (N, H, W)")
    torch.save(sdfs.detach().cpu().float(), out_dir / "samples_sdf.pt")
    records = []
    tiles = []
    for index, tensor in enumerate(fields.detach().cpu()):
        array = tensor.float().numpy()
        valid = array.ndim == 2 and min(array.shape) > 1 and np.isfinite(array).all()
        blank = not valid or not np.any(array > 0)
        if valid:
            lo, hi = float(np.nanmin(array)), float(np.nanmax(array))
            if hi - lo < 1e-8:
                pixels = np.full(array.shape, 255 if hi <= 0 else 0, dtype=np.uint8)
            else:
                # The SDF clamp radius is 8px; map the zero contour to mid-grey
                # with a one-pixel transition instead of a broad grey interior.
                pixels = np.clip(0.5 - 8.0 * array, 0.0, 1.0)
                pixels = (pixels * 255).astype(np.uint8)
        else:
            pixels = np.full((128, 128), 220, dtype=np.uint8)
        tile = Image.fromarray(pixels, mode="L").resize((128, 128))
        canvas = Image.new("RGB", (144, 156), "white")
        canvas.paste(tile.convert("RGB"), (8, 8))
        ImageDraw.Draw(canvas).text((8, 138), f"{index:04d}" + (" blank" if blank else ""), fill="black")
        tiles.append(canvas)
        svg_path = out_dir / f"sample_{index:04d}.svg"
        try:
            if not valid:
                raise ValueError("non-finite or malformed SDF")
            svg = sdf_to_svg(array)
            svg_path.write_text(svg, encoding="utf-8")
            error = None
        except Exception as exc:  # malformed samples are reported, not fatal
            svg_path.write_text('<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg"><path d="" fill="#111111" fill-rule="evenodd"/></svg>', encoding="utf-8")
            error = f"{type(exc).__name__}: {exc}"
        records.append({"index": index, "blank": bool(blank), "valid": bool(valid), "svg": svg_path.name, "error": error})
    columns = min(8, max(1, len(tiles)))
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 144, max(1, rows) * 156), "#dddddd")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * 144, (i // columns) * 156))
    sheet.save(out_dir / "samples.png")
    return {"count": len(records), "png": "samples.png", "raw_sdf": "samples_sdf.pt", "samples": records}
