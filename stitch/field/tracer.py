"""Differentiable strand tracing in the coarse field (PyTorch).

Strands are grown from scalp roots by Euler steps along the main direction of
the interpolated structure tensor, oriented to continue the previous step (the
first step continues the root normal). A strand stays *active* while its
position is inside the octree (the parent cell exists), the direction is
defined, and it has made fewer than ``max_kinks`` sharp turns (``|cos| <
kink_threshold`` between consecutive directions). Inactive strands keep moving
along their last direction, without gradient, so that all trajectories have
the same length; their validity mask marks the inactive steps.

Used by the kinematic prior of the initialisation and by the optimisation,
which differentiates the trajectories with respect to the Cholesky factors.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from stitch import tensors
from stitch.grid import CornerGrid


def trace(  # pylint: disable=too-many-arguments
    grid: CornerGrid,
    factors: Float[Tensor, "C 6"],
    roots: Float[Tensor, "N 3"],
    root_normals: Float[Tensor, "N 3"],
    steps: int,
    step_size: float,
    kink_threshold: float = 0.8,
    max_kinks: int = 100,
    power_iterations: int = 3,
) -> tuple[Float[Tensor, "N S 3"], Float[Tensor, "N S 1"]]:
    """Traces strands from the roots through the field of Cholesky ``factors``.

    Returns the trajectories (roots plus ``steps`` positions) and per-position
    validity (1 while active).
    """
    pos = roots.clone()
    trajectories = [pos.clone()]
    n = roots.shape[0]
    device = roots.device
    active = torch.ones(n, 1, device=device)
    kinks = torch.zeros(n, 1, device=device)
    masks = [active.clone()]
    last_dir = torch.nn.functional.normalize(root_normals, dim=-1).clone()

    for _ in range(steps):
        s, parent_exists = grid.interpolate(tensors.from_cholesky(factors), pos)
        sampled = tensors.main_direction(s, iterations=power_iterations)
        # orientation: continue the previous step
        dot_prev = torch.sum(sampled * last_dir, dim=-1, keepdim=True)
        aligned = torch.where(dot_prev < 0, -sampled, sampled)
        aligned = torch.nn.functional.normalize(aligned, dim=-1)
        # sharp turns
        kinks = kinks + (dot_prev.abs() < kink_threshold).float() * active
        below_kink_limit = (kinks < max_kinks).float()
        length = torch.linalg.norm(aligned, dim=1, keepdim=True)  # pylint: disable=not-callable
        defined = (length > 1e-4).float()
        active = defined * parent_exists.float().unsqueeze(-1) * below_kink_limit
        step_dir = torch.where(active > 0.5, aligned, last_dir.detach())
        pos = pos + step_size * step_dir
        last_dir = step_dir
        trajectories.append(pos.clone())
        masks.append(active.clone())
    return torch.stack(trajectories, dim=1), torch.stack(masks, dim=1)
