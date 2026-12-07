"""Stage 2c: the coarse grid and the initial structure-tensor field.

The grid is the octree level ``depth`` built from the hair volume's cells, the
scalp vertices and the hair roots (so that every root lies in a cell). Its
corners get Cholesky factors in three steps:

1. **surfels**: the structure tensors of the hair surfels
   (:func:`stitch.ops.splat_surfels`) on the corners they reach, normalised to
   unit trace. These corners form the *surface*: the fidelity target of the
   optimisation.
2. **kinematic prior**: strands traced from the roots (along the bent root
   normals at first) through this field; the strands that stay active for more
   than ``supervision_threshold`` of their steps are splatted as thin
   pseudo-surfels, and their directions fill corners that have none yet.
3. **geometric prior**: every corner still empty points away from its closest
   point on the scalp; with ``bend_geometric_prior`` these directions are bent
   like the root normals (:func:`stitch.head.bend_normals`).

The optional *scalp guard* blends the directions of the corners near the scalp
(within ``3 * scalp_guard_sigma``) that no surfel reaches closely towards the
bent normal of the closest scalp face, and removes them from the fidelity
target, so that strands lift off the scalp instead of lying flat on it.

The roots, their bent normals and these options are the ``scalp`` section of
the configuration (:data:`stitch.head.SCALP_DEFAULTS`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import kaolin as kal
import numpy as np
import torch
from jaxtyping import Bool, Float
from scipy.spatial.transform import Rotation
from strand_surfels.model import frames_from_directions
from strand_surfels.rendering import Surfels
from torch import Tensor

from stitch import head, ops, tensors
from stitch.field import tracer
from stitch.grid import CornerGrid

#: Defaults of the ``field`` section of the configuration (initialisation part).
DEFAULTS: Dict[str, Any] = {
    "depth": 8,  # octree level of the field
    "trace_steps": 200,  # steps of the strands traced in the field
    "supervision_threshold_init": 0.4,  # kinematic prior: strands active for more of their steps
    "strand_scale": 0.0001,  # standard deviation of the strand pseudo-surfels
}


def grid_frame(min_corner: np.ndarray, max_corner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half size (per axis) of the scene cube, from its float32 corners."""
    lo, hi = min_corner.astype(np.float32), max_corner.astype(np.float32)
    return (hi + lo) / 2.0, (hi - lo) / 2.0


# ---------------------------------------------------------------------------
# the field
# ---------------------------------------------------------------------------


@dataclass
class Field:
    """The field on the corners of a grid, with its masks."""

    grid: CornerGrid
    #: Cholesky factors per corner [C, 6]
    factors: Float[Tensor, "C 6"]
    #: corners reached by hair surfels or extruded strands (fidelity target)
    surface: Bool[Tensor, "C"]
    #: corners whose factors the strand splatting must not overwrite
    initialized: Bool[Tensor, "C"]
    #: factors of the fidelity target
    target: Optional[Float[Tensor, "C 6"]] = None
    #: corners whose gradients the solver passes (float [C, 1]; set by the initialisation)
    gradient_mask: Optional[Float[Tensor, "C 1"]] = None

    @classmethod
    def empty(cls, grid: CornerGrid) -> "Field":
        """All factors zero, no masks set."""
        n, dev = grid.num_corners, grid.device
        return cls(
            grid,
            torch.zeros((n, 6), device=dev).contiguous(),
            torch.zeros(n, device=dev, dtype=torch.bool).contiguous(),
            torch.zeros(n, device=dev, dtype=torch.bool).contiguous(),
        )

    @property
    def nonempty(self) -> Bool[Tensor, "C"]:
        """Corners with non-zero factors."""
        return torch.sum(torch.abs(self.factors), dim=1) > 1e-6

    def normalize_surface(self) -> None:
        """Unit trace on the surface corners."""
        tensors.trace_normalize_(self.factors, self.surface)

    def splat_strands(
        self, strands: Float[Tensor, "... 3"], scale: float = -1.0, extend_surface: bool = False
    ) -> Bool[Tensor, "C"]:
        """Writes strand directions as thin pseudo-surfels into the field.

        Each strand vertex becomes a surfel along the segment to the next vertex
        (the last vertex repeats the last segment), with standard deviation
        ``scale`` (default: one cell). Only corners not yet ``initialized`` are
        written. Returns those corners, or, with ``extend_surface`` (extrusion),
        adds every reached corner to the surface and returns all reached corners.
        """
        if strands.dim() == 3:
            dirs = torch.nn.functional.normalize(strands[:, 1:, :] - strands[:, :-1, :], dim=-1)
            dirs = torch.cat([dirs, dirs[:, -1:, :]], dim=1)
        else:
            dirs = torch.nn.functional.normalize(strands[1:, :] - strands[:-1, :], dim=-1)
            dirs = torch.cat([dirs, dirs[-1:, :]], dim=0)
        points, dirs = strands.reshape(-1, 3), dirs.reshape(-1, 3)
        quats = surfel_quaternions(dirs)
        if scale < 0:
            scale = self.grid.scale[0] / (2 ** (self.grid.level - 1))
        scales = torch.ones((len(points), 2), dtype=torch.float32, device=points.device) * scale
        opacities = torch.ones((len(points), 1), dtype=torch.float32, device=points.device)
        reached, s = ops.splat_surfels(
            points,
            scales,
            torch.nn.functional.normalize(quats),
            opacities,
            self.grid.center,
            self.grid.scale[0].item(),
            self.grid.level,
            self.grid.codes,
        )
        torch.cuda.empty_cache()
        factors = tensors.to_cholesky(s)
        new = (~self.initialized) & reached
        self.factors[new] = factors[new]
        if extend_surface:
            self.surface |= reached
            return reached
        return new


def surfel_quaternions(dirs: Float[Tensor, "N 3"]) -> Float[Tensor, "N 4"]:
    """Unit quaternions (w, x, y, z) of frames whose first axis is ``dirs``."""
    frames = frames_from_directions(dirs)
    q = Rotation.from_matrix(frames.cpu().numpy()).as_quat()  # (x, y, z, w)
    q = np.concatenate([q[:, 3:], q[:, :3]], axis=1)
    return torch.tensor(q).float().to(dirs.device)


def geometric_prior(
    grid: CornerGrid, scalp_vertices: Tensor, scalp_faces: Tensor
) -> tuple[Float[Tensor, "C 3"], Tensor, Tensor]:
    """Unit directions from the closest scalp point to every corner.

    Also returns the squared distance and the closest face per corner.
    """
    faces = kal.ops.mesh.index_vertices_by_faces(scalp_vertices.unsqueeze(0), scalp_faces)
    pts = grid.corner_positions().unsqueeze(0)
    pts.requires_grad_(True)
    dist_sq, face_idx, _ = kal.metrics.trianglemesh.point_to_mesh_distance(pts, faces)
    # grad |x - p|² = 2 (x - p): the closest point p is x - grad / 2
    grad = torch.autograd.grad(dist_sq, pts, torch.ones_like(dist_sq), create_graph=True)[0]
    closest = pts - 0.5 * grad
    pts.requires_grad_(False)
    dirs = torch.nn.functional.normalize((pts - closest.detach()).squeeze(0), dim=-1)
    return dirs, dist_sq, face_idx


def initialize_field(  # pylint: disable=too-many-arguments,too-many-locals
    grid: CornerGrid,
    hair_surfels: Surfels,
    roots: Float[Tensor, "N 3"],
    root_normals: Float[Tensor, "N 3"],
    scalp_vertices: Tensor,
    scalp_faces: Tensor,
    cfg: Optional[Dict[str, Any]] = None,
    scalp_cfg: Optional[Dict[str, Any]] = None,
) -> Field:
    """Stage 2c: the initial field (see the module documentation).

    ``root_normals`` are the bent normals (:func:`stitch.head.bend_normals`);
    ``cfg`` is the ``field`` section, ``scalp_cfg`` the ``scalp`` section.
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    scalp_cfg = dict(head.SCALP_DEFAULTS, **(scalp_cfg or {}))
    field = Field.empty(grid)
    means, scales = hair_surfels.means.detach(), hair_surfels.scales.detach()
    quats, opac = hair_surfels.quats.detach(), hair_surfels.opacities.detach()

    # 1. surfels
    if scalp_cfg["scalp_guard"]:
        tight, _ = ops.splat_surfels(
            means,
            scales,
            quats,
            opac,
            grid.center,
            grid.scale[0].item(),
            grid.level,
            grid.codes,
            tight=True,
        )
        torch.cuda.empty_cache()
        field.initialized |= tight
    reached, s = ops.splat_surfels(
        means, scales, quats, opac, grid.center, grid.scale[0].item(), grid.level, grid.codes
    )
    torch.cuda.empty_cache()
    factors = tensors.to_cholesky(s)
    field.surface |= reached
    if not scalp_cfg["scalp_guard"]:
        field.initialized |= reached
    field.factors[field.surface] = factors[field.surface]
    field.normalize_surface()
    field.target = field.factors.clone()

    # 2. kinematic prior
    with torch.no_grad():
        steps = cfg["trace_steps"]
        trajectories, valid = tracer.trace(
            grid, field.factors, roots, root_normals, steps, grid.cell_diagonal() * 0.3
        )
        supervised = (valid.sum(dim=1).squeeze(1) / steps) > cfg["supervision_threshold_init"]
        kinematic = field.splat_strands(trajectories[supervised], scale=cfg["strand_scale"])

    # 3. geometric prior on the corners still empty
    filled = reached | kinematic
    dirs, dist_sq, face_idx = geometric_prior(grid, scalp_vertices, scalp_faces)
    if scalp_cfg["bend_geometric_prior"]:
        dirs = head.bend_normals(dirs, scalp_cfg)
    field.factors[~filled] = tensors.to_cholesky(tensors.from_direction(dirs[~filled]))
    field.normalize_surface()

    # 4. scalp guard (optional)
    if scalp_cfg["scalp_guard"]:
        _scalp_guard(field, scalp_vertices, scalp_faces, dirs, dist_sq, face_idx, scalp_cfg)

    # the optimisation passes gradients only to the corners with an initial direction
    field.gradient_mask = field.nonempty.float().unsqueeze(1)
    return field


def _scalp_guard(  # pylint: disable=too-many-arguments
    field: Field,
    scalp_vertices: Tensor,
    scalp_faces: Tensor,
    scalp_dirs: Tensor,
    dist_sq: Tensor,
    face_idx: Tensor,
    cfg: Dict[str, Any],
) -> None:
    """Directions near the scalp lifted towards the scalp normal; those corners
    leave the fidelity target."""
    tri = kal.ops.mesh.index_vertices_by_faces(scalp_vertices.unsqueeze(0), scalp_faces)[0]
    normals = torch.nn.functional.normalize(
        torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1
    )
    normals = head.bend_normals(normals, cfg)
    closest = normals[face_idx.squeeze(0)]
    flip = torch.sum(closest * scalp_dirs, dim=-1) < 0
    closest[flip] = -closest[flip]
    sigma = cfg["scalp_guard_sigma"]
    weight = torch.exp(-(dist_sq.squeeze(0)) / (2 * sigma**2)).unsqueeze(-1)
    near = torch.sqrt(dist_sq.squeeze(0) + 1e-8) < (3 * sigma)
    near &= ~field.initialized
    current = tensors.main_direction(tensors.from_cholesky(field.factors))
    flip = torch.sum(closest * current, dim=-1) < 0
    current[flip] = -current[flip]
    lifted = torch.nn.functional.normalize(weight * closest + (1.0 - weight) * current, dim=-1)
    field.factors[near] = tensors.to_cholesky(tensors.from_direction(lifted[near]))
    field.normalize_surface()
    field.surface &= ~near
    field.initialized |= field.surface
