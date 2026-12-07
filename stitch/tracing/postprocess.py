"""Stage 3: post-processing of the traced strands.

The tracer returns strands of different lengths (root to tip, one vertex per
step). They are

1. resampled to a fixed number of vertices, evenly spaced in vertex index
   (:func:`resample`);
2. cut at their first turn sharper than ``kink_angle`` and resampled again
   (:func:`fix_kinks`);
3. smoothed with Taubin's λ|μ filter, ends fixed (:func:`smooth`).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

#: Defaults of the post-processing part of the ``tracing`` section.
DEFAULTS: Dict[str, Any] = {
    "points_per_strand": 100,
    "kink_angle": 60.0,  # degrees
    "smoothing_iterations": 50,
}

#: Taubin's shrink and inflate factors.
TAUBIN_LAMBDA = 0.5
TAUBIN_MU = -0.53


def resample(
    points: Float[Tensor, "P 3"], counts: Int[Tensor, "S"], n: int = 100
) -> Float[Tensor, "S n 3"]:
    """Strands of ``counts[i]`` consecutive ``points`` each, resampled to ``n`` vertices.

    Vertex ``k`` of the result interpolates linearly at the fractional vertex
    index ``k / (n - 1) * (count - 1)`` of its strand.
    """
    if len(counts) and int(counts.min()) < 2:
        raise ValueError("every strand needs at least two vertices")
    device = points.device
    counts = counts.to(device=device, dtype=torch.int32)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), counts.cumsum(0)[:-1]])
    steps = torch.linspace(0, 1, n, device=device)
    local = steps.view(1, -1) * (counts.view(-1, 1) - 1).float()
    low = local.long().clamp(min=0).clamp(max=(counts.view(-1, 1) - 2).clamp(min=0))
    alpha = (local - low.float()).clamp(0, 1).unsqueeze(-1)
    first = points[low + offsets.view(-1, 1)]
    second = points[low + 1 + offsets.view(-1, 1)]
    return (1.0 - alpha) * first + alpha * second


def fix_kinks(strands: Float[Tensor, "S V 3"], kink_angle: float = 60.0) -> Float[Tensor, "S V 3"]:
    """Strands cut at their first turn sharper than ``kink_angle`` (degrees).

    A strand is kept up to and including the vertex of its first such turn (at
    least its first two vertices) and resampled to its vertex count; strands
    without a kink are unchanged. A zero-length segment counts as a kink.
    """
    count = strands.shape[1]
    segments = torch.nn.functional.normalize(strands[:, 1:] - strands[:, :-1], dim=2)
    dots = (segments[:, :-1] * segments[:, 1:]).sum(dim=2)
    kinked = dots < np.cos(np.deg2rad(kink_angle))
    rows = kinked.any(dim=1).nonzero(as_tuple=True)[0]
    out = strands.clone()
    if len(rows) == 0:
        return out
    # dots[:, j] is the turn at vertex j + 1: keep vertices 0 .. j + 1
    keep = (torch.argmax(kinked[rows].int(), dim=1) + 2).clamp(min=2)
    steps = torch.linspace(0, 1, count, device=strands.device)
    position = steps.view(1, -1) * (keep.view(-1, 1) - 1)
    low = position.long()
    high = torch.minimum(low + 1, keep.view(-1, 1) - 1)
    alpha = (position - low.float()).unsqueeze(-1)
    r = rows.view(-1, 1)
    out[rows] = (1.0 - alpha) * strands[r, low] + alpha * strands[r, high]
    return out


def smooth(strands: Float[Tensor, "S V 3"], iterations: int = 50) -> Float[Tensor, "S V 3"]:
    """Taubin smoothing (``iterations`` pairs of a λ and a μ step); ends stay fixed."""
    out = strands.clone()
    for _ in range(iterations):
        for factor in (TAUBIN_LAMBDA, TAUBIN_MU):
            laplacian = (out[:, :-2] + out[:, 2:]) * 0.5 - out[:, 1:-1]
            out[:, 1:-1] += factor * laplacian
    return out


def postprocess(
    points: Float[Tensor, "P 3"], counts: Int[Tensor, "S"], cfg: Dict[str, Any] | None = None
) -> Float[Tensor, "S V 3"]:
    """Resampling, kink removal and smoothing (see the module documentation)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    strands = resample(points, counts, int(cfg["points_per_strand"]))
    strands = fix_kinks(strands, float(cfg["kink_angle"]))
    return smooth(strands, int(cfg["smoothing_iterations"]))
