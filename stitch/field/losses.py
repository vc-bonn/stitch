"""Losses of the field optimisation.

* **fidelity**: the field stays close to its target (the surfel tensors in the
  first round, the previous round's field afterwards) on the initialised corners.
* **strand losses** on the traced strands that are *supervised* (they pass
  through surface corners in a large enough share of their steps), weighted by
  a Gaussian pulse at each strand's first surface hit, on its tip side (the
  *leading edge*, where the hidden part of the strand meets the visible
  surface):

  - curvature: the curvature magnitude approaches the mean curvature of the
    strands where they pass through surface corners;
  - relay: the curvature vector, expressed in the strand's parallel-transported
    (Bishop) frame, stays constant along the strand (helices have constant
    curvature and torsion);
  - sink: walking from the tip towards the root, the strand must move into the
    scalp along its bent root normal at least at rate ``sink_rate``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from torch import Tensor

from stitch.grid import CornerGrid


def fidelity(
    factors: Float[Tensor, "C 6"], target: Float[Tensor, "C 6"], mask: Bool[Tensor, "C"]
) -> Tensor:
    """Mean Euclidean distance of the factors to the target on the masked corners."""
    diff = factors[mask] - target[mask]
    return torch.mean(torch.sqrt(torch.sum(diff**2, dim=1) + 1e-8))


@torch.no_grad()
def supervision(  # pylint: disable=too-many-arguments
    grid: CornerGrid,
    surface: Bool[Tensor, "C"],
    trajectories: Float[Tensor, "N S 3"],
    threshold: float,
    multiplier: float = 1000.0,
    sigma: float = 4.0,
) -> tuple[Bool[Tensor, "N"], Bool[Tensor, "N S"], Float[Tensor, "N S"]]:
    """Supervised strands, their surface hits and the leading-edge weights.

    A position *hits* the surface if its nearest corner is a surface corner. A
    strand is supervised if at least ``threshold`` of its positions hit. The
    weights are ``multiplier * exp(-d² / (2 sigma²))`` for the step distance d
    from the first hit, on the tip side of it (zero before it).
    """
    n, steps, _ = trajectories.shape
    corners = grid.find_corners(trajectories.view(-1, 3)).view(n, steps)
    hits = (corners != -1) & surface[corners.clamp(min=0)]
    supervised = (hits.sum(dim=1).float() / steps) >= threshold
    first_hit = torch.argmax(hits.float(), dim=1)
    step = torch.arange(steps, device=trajectories.device).unsqueeze(0)
    after_first_hit = step >= first_hit.unsqueeze(1)
    dist = (step - first_hit.clamp(min=0).unsqueeze(1)).float()
    pulse = multiplier * torch.exp(-(dist**2) / (2 * sigma**2))
    return supervised, hits, (1 * pulse) * after_first_hit.float()


def strand_losses(  # pylint: disable=too-many-locals
    trajectories: Float[Tensor, "N S 3"],
    root_normals: Float[Tensor, "N 3"],
    valid: Float[Tensor, "N S 1"],
    hits: Bool[Tensor, "N S"],
    weights: Float[Tensor, "N S"],
    sink_rate: float = 0.1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Curvature, relay and sink losses (see the module documentation)."""
    if valid.dim() == 3:
        valid = valid.squeeze(-1)

    # tangents pointing towards the root, curvature vectors and their magnitude
    tangents = F.normalize(trajectories[:, :-1] - trajectories[:, 1:], p=2, dim=-1)
    k_vec = tangents[:, :-1] - tangents[:, 1:].detach()
    kappa = torch.norm(k_vec, dim=-1)

    # validity of the 3-, 4- and 2-point stencils
    valid_k = valid[:, :-2] * valid[:, 1:-1] * valid[:, 2:]
    valid_4 = valid[:, :-3] * valid[:, 1:-2] * valid[:, 2:-1] * valid[:, 3:]
    valid_t = valid[:, :-1] * valid[:, 1:]

    with torch.no_grad():
        on_surface = hits[:, 1:-1] * valid_k.bool()
        target = (
            kappa[on_surface].mean().detach()
            if on_surface.any()
            else torch.tensor(0.0, device=kappa.device)
        )
    w_k = weights[:, 1:-1] * valid_k
    loss_kappa = torch.sum(w_k * torch.abs(kappa - target)) / (w_k.sum() + 1e-6)
    w_relay = weights[:, 1:-2] * valid_4

    # curvature vectors in the Bishop frame, transported from the tip to the root
    t_d = tangents.clone().detach()
    n, segments, _ = tangents.shape
    device = tangents.device
    v_x = torch.tensor([1.0, 0.0, 0.0], device=device).expand(n, 3)
    v_y = torch.tensor([0.0, 1.0, 0.0], device=device).expand(n, 3)
    seed = torch.where((torch.abs(t_d[:, -1, 0]) > 0.9).unsqueeze(-1), v_y, v_x)
    u = F.normalize(torch.cross(t_d[:, -1], seed, dim=-1), p=2, dim=-1)
    v = torch.cross(t_d[:, -1], u, dim=-1)
    local = [
        torch.stack(
            [
                torch.sum(k_vec[:, -1] * t_d[:, -1], dim=-1),
                torch.sum(k_vec[:, -1] * u, dim=-1),
                torch.sum(k_vec[:, -1] * v, dim=-1),
            ],
            dim=-1,
        )
    ]
    for i in range(segments - 1, 1, -1):
        t_prev, t_curr = t_d[:, i], t_d[:, i - 1]
        # parallel transport by a reflection across the bisector plane
        bis = t_prev + t_curr
        bis_sq = torch.sum(bis * bis, dim=-1, keepdim=True) + 1e-8
        u = u - (2.0 * torch.sum(u * bis, dim=-1, keepdim=True) / bis_sq) * bis
        v = v - (2.0 * torch.sum(v * bis, dim=-1, keepdim=True) / bis_sq) * bis
        k_glob = k_vec[:, i - 2]
        local.append(
            torch.stack(
                [
                    torch.sum(k_glob * t_curr, dim=-1),
                    torch.sum(k_glob * u, dim=-1),
                    torch.sum(k_glob * v, dim=-1),
                ],
                dim=-1,
            )
        )
    k_local = torch.stack(local[::-1], dim=1)
    steering = torch.norm(k_local[:, :-1] - k_local[:, 1:].detach(), p=1, dim=-1)
    loss_relay = (steering * w_relay).sum() / (w_relay.sum() + 1e-6)

    w_sink = weights[:, :-1] * valid_t
    sink_speed = torch.sum(tangents * (-root_normals.unsqueeze(1)), dim=-1)
    loss_sink = (torch.relu(sink_rate - sink_speed) * w_sink).sum() / (w_sink.sum() + 1e-6)
    return loss_kappa, loss_relay, loss_sink
