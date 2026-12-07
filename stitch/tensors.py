"""Structure tensors and their Cholesky factors.

A structure tensor is a symmetric positive semi-definite 3x3 matrix ``S`` whose
main eigenvector is the (unsigned) strand direction. It is stored as six values
``(s11, s22, s33, s12, s13, s23)``. The optimisation works on the lower
triangular Cholesky factor ``L`` of ``S = L Lᵀ``,

    L = [[a, 0, 0],
         [b, d, 0],
         [c, e, f]],

stored as ``(a, b, c, d, e, f)``; ``|L|² = trace(S)``.
"""

from __future__ import annotations

from typing import Optional

import torch
from jaxtyping import Bool, Float
from torch import Tensor


def from_direction(dirs: Float[Tensor, "N 3"]) -> Float[Tensor, "N 6"]:
    """Structure tensors ``d dᵀ`` of unit directions."""
    x, y, z = dirs.unbind(-1)
    return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z], dim=-1)


@torch.no_grad()
def to_cholesky(s: Float[Tensor, "N 6"]) -> Float[Tensor, "N 6"]:
    """Cholesky factors of structure tensors.

    Diagonal entries are clamped to at least 1e-4 (their squares to 1e-8), so
    that singular tensors (``d dᵀ``, zero) have a factor.
    """
    s11, s22, s33 = s[:, 0], s[:, 1], s[:, 2]
    s12, s13, s23 = s[:, 3], s[:, 4], s[:, 5]
    a = torch.sqrt(torch.clamp(s11, min=1e-8))
    b = s12 / a
    c = s13 / a
    d = torch.sqrt(torch.clamp(s22 - b**2, min=1e-8))
    e = (s23 - b * c) / d
    f = torch.sqrt(torch.clamp(s33 - (c**2 + e**2), min=1e-8))
    return torch.stack([a, b, c, d, e, f], dim=-1)


def from_cholesky(l: Float[Tensor, "N 6"]) -> Float[Tensor, "N 6"]:
    """Structure tensors ``L Lᵀ`` of Cholesky factors (differentiable)."""
    a, b, c, d, e, f = l.unbind(-1)
    return torch.stack(
        [a * a, b * b + d * d, c * c + e * e + f * f, a * b, a * c, b * c + d * e], dim=-1
    )


def main_direction(
    s: Float[Tensor, "N 6"], start: Optional[Float[Tensor, "N 3"]] = None, iterations: int = 3
) -> Float[Tensor, "N 3"]:
    """Main eigenvector of structure tensors by power iteration (differentiable).

    Starts from ``start`` or from ``(1, 1, 1)``. The sign is arbitrary; the
    result is zero for a zero tensor. A few iterations only approximate the
    eigenvector for close eigenvalues.
    """
    xx, yy, zz, xy, xz, yz = s.unbind(-1)
    t = torch.stack(
        [
            torch.stack([xx, xy, xz], dim=-1),
            torch.stack([xy, yy, yz], dim=-1),
            torch.stack([xz, yz, zz], dim=-1),
        ],
        dim=-2,
    )
    v = torch.ones((t.shape[0], 3, 1), device=t.device) if start is None else start.unsqueeze(-1)
    for _ in range(iterations):
        v = torch.bmm(t, v)
        v = v / (torch.norm(v, dim=1, keepdim=True) + 1e-8)
    return v.squeeze(-1)


@torch.no_grad()
def trace_normalize_(l: Float[Tensor, "N 6"], mask: Bool[Tensor, "N"]) -> None:
    """Scales the factors where ``mask`` is set to unit norm (``trace(S) = 1``), in place."""
    rows = l[mask]
    l[mask] = rows / (torch.norm(rows, p=2, dim=-1, keepdim=True) + 1e-8)
