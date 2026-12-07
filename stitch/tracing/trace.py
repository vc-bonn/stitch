"""Stage 3: strands traced through the optimised field.

1. **Fine grid:** an octree of level ``depth`` over the scene cube, built from the
   cells of the hair volume (stage 2b), the scalp vertices and ``octree_roots``
   random scalp points (these only shape the grid near the scalp).
2. **Fine field:** the optimised coarse field (Cholesky factors) is interpolated
   trilinearly to the fine corners, looked up by corner code, scaled to unit
   norm (``trace(S) = 1``) and turned into structure tensors.
3. **Seeds:** the fine cells touched by a hair surfel (:func:`seed_cells`).

Step 3 uses only the hair surfels with ``scale_0 <= max_surfel_scale``
(:func:`tracing_surfels`; 0: all), as in the paper, where stage 2a removed the
longer ones. A surfel's seed cells reach ``3 scale_0`` along the strand, and the
seed cells are also where the tracer tests strands for overlap: the seed cells
of long surfels make it reject more strands, however well the surfels follow
the hair (straight hair, ``surface.long_max_anisotropy``).
4. **Corner flags:** the corners nearest to ``scalp_samples`` random scalp points
   are on the scalp, with the mean of the samples' bent normals (the ``scalp``
   section, :func:`stitch.head.bend_normals`); the corners in front of the head
   in no view are inside it (:func:`stitch.head.outside_head`; the background of
   the depth maps is far, and views in which a point is outside the image do not
   count).
5. **Tracing** (:func:`stitch.ops.trace_strands`): from the seeds towards the
   scalp, then from the remaining scalp corners outwards, with steps of
   ``0.6`` fine cell diagonals.
6. **Post-processing** (:mod:`stitch.tracing.postprocess`).

The random scalp points of steps 1 and 4 are drawn in this order from PyTorch's
global generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import kaolin as kal
import numpy as np
import torch
import trimesh
from jaxtyping import Bool, Float, Int, UInt8
from strand_surfels.data import Camera
from strand_surfels.rendering import Surfels
from torch import Tensor

from stitch import head, ops, tensors
from stitch.field.initialize import grid_frame
from stitch.field.volume import HairVolume
from stitch.grid import CornerGrid
from stitch.io import FieldFile
from stitch.tracing import postprocess

#: Defaults of the ``tracing`` section of the configuration.
DEFAULTS: Dict[str, Any] = {
    "depth": 10,  # octree level of the fine field
    "steps": 400,  # step limit of the strands traced from the hair surface
    "max_surfel_scale": 0.004,  # hair surfels used for the seeds: scale_0 at most this (0: all)
    "octree_roots": 100_000,  # random scalp points added to the fine octree
    "scalp_samples": 10_000_000,  # random scalp points that mark the scalp corners
    "check_directions": False,  # drop strands against the disambiguated coarse field
    "num_threads": ops.DEFAULT_TRACE_THREADS,  # threads of the tip-to-root pass
    "power_iterations": 3,
    **postprocess.DEFAULTS,
}

#: Tracing step, in fine cell diagonals.
STEP_FACTOR = 0.6


@dataclass
class FineField:  # pylint: disable=too-many-instance-attributes
    """Inputs of the tracer on the fine grid (GPU tensors)."""

    grid: CornerGrid
    #: structure tensors per corner
    tensors: Float[Tensor, "C 6"]
    # #: corners whose tensor comes from the hair surfels
    # surfel_mask: Bool[Tensor, "C"]
    #: Morton codes (sorted) of the seed cells
    seeds: Int[Tensor, "M"]
    #: :data:`stitch.ops.ON_SCALP` and :data:`stitch.ops.INSIDE_HEAD` per corner
    flags: UInt8[Tensor, "C"]
    #: mean bent scalp normal per scalp corner (zero elsewhere)
    normals: Float[Tensor, "C 3"]
    #: number of hair surfels used for the seeds
    n_surfels: int = 0


def tracing_surfels(surfels: Surfels, max_scale: float) -> Surfels:
    """The hair surfels with ``scale_0 <= max_scale`` (all if ``max_scale`` is 0)."""
    if max_scale <= 0:
        return surfels
    return surfels.select(~(surfels.scales[:, 0] > max_scale))


def fine_grid(  # pylint: disable=too-many-arguments
    cell_centres: Float[Tensor, "N 3"],
    scalp_vertices: Float[Tensor, "V 3"],
    scalp_faces: Int[Tensor, "F 3"],
    center: Float[Tensor, "3"],
    scale: Float[Tensor, "3"],
    depth: int,
    octree_roots: int,
) -> CornerGrid:
    """The fine grid (step 1; draws ``octree_roots`` random scalp points)."""
    roots, _ = head.sample_scalp(scalp_vertices, scalp_faces, octree_roots)
    return CornerGrid(torch.cat([cell_centres, scalp_vertices, roots]), center, scale, depth)


@torch.no_grad()
def fine_tensors(
    grid: CornerGrid,
    coarse_codes: Int[Tensor, "K"],
    coarse_factors: Float[Tensor, "K 6"],
    coarse_level: int,
    debug: Optional[bool] = None,
) -> Float[Tensor, "C 6"]:
    """Structure tensors of the fine corners (step 2).

    Every fine corner interpolates the coarse corners of its coarse cell by
    their codes; coarse corners missing from ``coarse_codes`` count as zero.
    """
    factors = ops.interpolate_coarse_to_fine(
        grid.codes, coarse_codes, coarse_factors, grid.level - coarse_level, debug
    )
    factors = factors / (torch.norm(factors, p=2, dim=-1, keepdim=True) + 1e-8)
    s = tensors.from_cholesky(factors)
    del factors
    # mask, splatted = ops.splat_surfels(
    #     surfels.means,
    #     surfels.scales,
    #     surfels.quats,
    #     surfels.opacities,
    #     grid.center,
    #     grid.scale[0].item(),
    #     grid.level,
    #     grid.codes,
    #     tight=False,
    #     debug=debug,
    # )
    # s[mask] = splatted[mask]
    # return s, mask
    return s


@torch.no_grad()
def seed_cells(
    grid: CornerGrid,
    surfels: Surfels,
    min_corner: Float[np.ndarray, "3"],
    cell_size: float,
    debug: Optional[bool] = None,
) -> Int[Tensor, "M"]:
    """Morton codes (sorted) of the fine cells touched by a hair surfel (step 3).

    A surfel touches a cell if its Gaussian exceeds 0.01 at the cell centre
    (:func:`stitch.ops.surfel_cells`); cells whose lower corner is not a grid
    corner are left out.
    """
    cells = ops.surfel_cells(
        surfels.means,
        surfels.scales,
        surfels.quats,
        surfels.opacities,
        min_corner,
        cell_size,
        debug,
    )
    codes = kal.ops.spc.points_to_morton(torch.unique(cells, dim=0).short())
    codes, _ = torch.sort(codes)
    idx = torch.searchsorted(grid.codes, codes).clamp(0, len(grid.codes) - 1)
    found = grid.codes[idx] == codes
    return torch.sort(grid.codes[idx[found]])[0]


@torch.no_grad()
def scalp_corners(
    grid: CornerGrid,
    scalp_vertices: Float[Tensor, "V 3"],
    scalp_faces: Int[Tensor, "F 3"],
    scalp_cfg: Dict[str, Any],
    samples: int,
) -> tuple[Bool[Tensor, "C"], Float[Tensor, "C 3"]]:
    """Scalp corners and their mean bent normals (step 4; draws ``samples`` scalp points).

    A corner is on the scalp if it is the nearest grid corner of a sample.
    """
    points, normals = head.sample_scalp(scalp_vertices, scalp_faces, samples)
    normals = head.bend_normals(normals, scalp_cfg)
    idx = grid.find_corners(points)
    hit = idx != -1
    idx, normals = idx[hit], normals[hit]
    on_scalp = torch.zeros(grid.num_corners, dtype=torch.bool, device=grid.device)
    on_scalp[idx] = True
    summed = torch.zeros((grid.num_corners, 3), device=grid.device).index_add_(0, idx, normals)
    return on_scalp, summed / (torch.norm(summed, dim=1, keepdim=True) + 1e-8)


def corner_flags(on_scalp: Bool[Tensor, "C"], inside_head: Bool[Tensor, "C"]) -> UInt8[Tensor, "C"]:
    """Tracer flags of the corners."""
    return on_scalp.to(torch.uint8) * ops.ON_SCALP + inside_head.to(torch.uint8) * ops.INSIDE_HEAD


def cube_corner(volume: HairVolume, depth: int) -> tuple[Float[np.ndarray, "3"], float]:
    """Lower corner of the scene cube and the fine cell size (float32, as the grid frame)."""
    lo, hi = volume.min_corner.astype(np.float32), volume.max_corner.astype(np.float32)
    return lo, float(((hi - lo) / 2**depth)[0])


def build_fine_field(  # pylint: disable=too-many-arguments,too-many-locals
    volume: HairVolume,
    field: FieldFile,
    surfels: Surfels,
    scalp: trimesh.Trimesh,
    cameras: Sequence[Camera],
    head_depth_dir: str,
    cfg: Optional[Dict[str, Any]] = None,
    scalp_cfg: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    progress: bool = True,
    debug: Optional[bool] = None,
) -> FineField:
    """Steps 1–4: the fine grid, its tensors, the seeds and the corner flags."""
    cfg = {**DEFAULTS, **(cfg or {})}
    depth = int(cfg["depth"])
    center, scale = grid_frame(volume.min_corner, volume.max_corner)
    if not (np.array_equal(center, field.center) and np.array_equal(scale, field.scale)):
        raise ValueError("the field and the hair volume have different scene cubes")
    surfels = tracing_surfels(surfels, float(cfg["max_surfel_scale"]))
    scalp_v = torch.from_numpy(np.asarray(scalp.vertices)).float().to(device)
    scalp_f = torch.from_numpy(np.asarray(scalp.faces)).to(torch.int64).to(device)
    grid = fine_grid(
        torch.from_numpy(volume.centres()).float().to(device),
        scalp_v,
        scalp_f,
        torch.from_numpy(center).to(device),
        torch.from_numpy(scale).to(device),
        depth,
        int(cfg["octree_roots"]),
    )
    s = fine_tensors(
        grid,
        torch.from_numpy(field.codes).to(device),
        torch.from_numpy(field.factors).float().to(device),
        field.level,
        debug=debug,
    )
    min_corner, cell_size = cube_corner(volume, depth)
    seeds = seed_cells(grid, surfels, min_corner, cell_size, debug)
    on_scalp, normals = scalp_corners(
        grid, scalp_v, scalp_f, scalp_cfg or {}, int(cfg["scalp_samples"])
    )
    inside = ~head.outside_head(grid.corner_positions(), cameras, head_depth_dir, progress=progress)
    return FineField(grid, s, seeds, corner_flags(on_scalp, inside), normals, len(surfels.means))


def trace(
    fine: FineField,
    cfg: Optional[Dict[str, Any]] = None,
    coarse: Optional[ops.CoarseDirections] = None,
    verbose: bool = False,
    debug: Optional[bool] = None,
) -> ops.Strands:
    """Step 5: the traced strands (root to tip, CPU tensors).

    With ``check_directions``, ``coarse`` (the disambiguated coarse field) drops
    the strands that run against it.
    """
    cfg = {**DEFAULTS, **(cfg or {})}
    grid = fine.grid
    return ops.trace_strands(
        grid.codes,
        fine.flags,
        fine.normals,
        fine.tensors,
        fine.seeds,
        grid.center,
        grid.scale[0].item(),
        grid.level,
        int(cfg["steps"]),
        grid.cell_diagonal() * STEP_FACTOR,
        coarse if cfg["check_directions"] else None,
        int(cfg["power_iterations"]),
        int(cfg["num_threads"]),
        verbose,
        debug,
    )


def coarse_directions(field: FieldFile) -> ops.CoarseDirections:
    """The disambiguated coarse field of a field file, for :func:`trace`."""
    if field.directions is None or field.confidences is None:
        raise ValueError("the field file has no disambiguated directions")
    return ops.CoarseDirections(
        torch.from_numpy(field.codes),
        torch.from_numpy(field.directions).float(),
        torch.from_numpy(field.confidences).float(),
        field.level,
    )
