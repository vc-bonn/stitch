"""Extrusion: growing the supervised field from the visible surface towards the scalp.

The traced strands reach the hair surface only after an unsupervised part near
the root (hidden under the visible hair). When the strand loss has stabilised,
the part of each strand around its first surface hit is extrapolated *towards
the root* for ``window`` steps, continuing its mean curvature (in the
parallel-transported frame) and bending into the scalp along the bent root
normal where it would sink too slowly. The extrapolated segments are written
into the field as thin pseudo-surfels and become part of the surface, so that
the supervision moves step by step towards the scalp.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor


class StabilityMonitor:
    """Decides when the strand loss has stabilised (or stalled) to extrude again.

    The loss is stable when the coefficient of variation (std / mean) over the
    last ``window`` iterations is below ``cv_threshold``; it has stalled after
    ``max_patience`` iterations without becoming stable. Each such event
    increments :attr:`events` (at most ``max_events`` times).
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        max_events: int,
        window: int = 50,
        cv_threshold: float = 0.001,
        min_iterations: int = 0,
        max_patience: int = 400,
    ):
        self.max_events = max_events
        self.events = 0
        self.window = window
        self.cv_threshold = cv_threshold
        self.min_iterations = min_iterations
        self.max_patience = max_patience
        self.history: List[float] = []
        self.patience = 0

    def reset(self) -> None:
        """Starts a new observation window."""
        self.history = []
        self.patience = 0

    def update(self, loss: float) -> int:
        """Adds one iteration's loss; returns the number of events so far."""
        self.history.append(loss)
        if len(self.history) > self.window:
            self.history.pop(0)
        self.patience += 1
        if len(self.history) < self.window or self.patience < self.min_iterations:
            return self.events
        history = torch.tensor(self.history)
        cv = torch.std(history) / (torch.mean(history) + 1e-8)
        stable = cv < self.cv_threshold
        stalled = self.patience >= self.max_patience
        if (stable or stalled) and self.events < self.max_events:
            self.events += 1
            self.patience = 0
            self.history = []
            print(f">> {'STABILIZED' if stable else 'FORCED (STALL)'} | CV: {cv:.4f}")
        return self.events


@torch.no_grad()
def extrude(  # pylint: disable=too-many-locals
    trajectories: Float[Tensor, "N S 3"],
    first_hits: Int[Tensor, "N"],
    root_normals: Float[Tensor, "N 3"],
    step_size: float,
    window: int = 8,
    min_sink: float = 0.5,
) -> Float[Tensor, "N W 3"]:
    """Root-ward extrapolation of the strands from their first surface hit.

    Returns ``2N`` short strands of ``window`` positions: the ``N`` extrapolated
    segments (root first), then the ``N`` windows from the first hit on. The two
    are concatenated along the strand axis, so the segment joining each
    extrapolation to its window is not part of any strand.
    """
    n, length, _ = trajectories.shape
    device = trajectories.device
    idx = (first_hits.view(n, 1) + torch.arange(window, device=device).view(1, window)).clamp(
        max=length - 1
    )
    window_traj = torch.gather(trajectories, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    tangents = F.normalize(window_traj[:, :-1] - window_traj[:, 1:], p=2, dim=-1)  # root-ward
    curr_t = tangents[:, -1]
    v_x = torch.tensor([1.0, 0.0, 0.0], device=device).expand(n, 3)
    v_y = torch.tensor([0.0, 1.0, 0.0], device=device).expand(n, 3)
    seed = torch.where((torch.abs(curr_t[:, 0]) > 0.9).unsqueeze(-1), v_y, v_x)
    u = F.normalize(torch.cross(curr_t, seed, dim=-1), p=2, dim=-1)
    v = torch.cross(curr_t, u, dim=-1)

    # mean curvature in the parallel-transported frame, from the tip side of the window
    k_mean = torch.zeros((n, 3), device=device)
    for i in range(tangents.shape[1] - 1, 0, -1):
        t_prev, t_curr = tangents[:, i], tangents[:, i - 1]
        bis = t_prev + t_curr
        bis_sq = torch.sum(bis * bis, dim=-1, keepdim=True) + 1e-8
        u = u - (2.0 * torch.sum(u * bis, dim=-1, keepdim=True) / bis_sq) * bis
        v = v - (2.0 * torch.sum(v * bis, dim=-1, keepdim=True) / bis_sq) * bis
        k_glob = t_curr - t_prev
        k_mean += torch.stack(
            [
                torch.sum(k_glob * t_curr, dim=-1),
                torch.sum(k_glob * u, dim=-1),
                torch.sum(k_glob * v, dim=-1),
            ],
            dim=-1,
        )
    k_mean /= tangents.shape[1] - 1

    # extrapolate towards the root
    positions = []
    p = window_traj[:, 0]
    curr_t = tangents[:, 0]
    for _ in range(window):
        sink = torch.sum(curr_t * (-root_normals), dim=-1, keepdim=True)
        k_global = k_mean[:, 0:1] * curr_t + k_mean[:, 1:2] * u + k_mean[:, 2:3] * v
        k_sink = torch.sum(k_global * (-root_normals), dim=-1, keepdim=True)
        shortfall = torch.relu((min_sink - sink) - k_sink)
        k_total = k_global + shortfall * (-root_normals)
        t_next = F.normalize(curr_t + k_total, p=2, dim=-1)
        p_next = p + t_next * step_size
        bis = curr_t + t_next
        bis_sq = torch.sum(bis * bis, dim=-1, keepdim=True) + 1e-8
        u = u - (2.0 * torch.sum(u * bis, dim=-1, keepdim=True) / bis_sq) * bis
        v = v - (2.0 * torch.sum(v * bis, dim=-1, keepdim=True) / bis_sq) * bis
        positions.append(p_next)
        p = p_next
        curr_t = t_next
    extrapolated = torch.stack(positions[::-1], dim=1)
    return torch.cat([extrapolated, window_traj], dim=0)
