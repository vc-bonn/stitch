"""Stage 2b: the hair volume, a set of fine cells around the hair.

The scene cube contains the hair surfels and the head mesh: the bounding box of
both, made a cube (largest extent, same centre) and padded by ``padding`` of its
size on every side. It is divided into ``resolution``³ coarse cells, each into
``sub_resolution``³ fine cells.

Depth tests (:mod:`stitch.visibility`, background far away, views where a point
is outside the image do not count), each with a tolerance of one coarse or one
fine cell:

* *outside the head*: in front of the head depth in at least one view;
* *inside the silhouette*: in no view more than one cell in front of the
  rendered median depth of the stage-1 surfels, or, for real captures, of the
  head scan depth;
* *on hair* (fine cells only): among the views where the cell is at most
  ``hair_tolerance`` behind the rendered median depth, the hair mask is set in
  at least as many as not.

A coarse cell is kept if it is outside the head and inside the silhouette, or
if it contains a hair surfel centre. Its fine cells are kept if they pass all
three tests. Fine cells touched by a hair surfel (Gaussian weight above 0.01 at
the cell centre, :func:`stitch.ops.surfel_cells`) are added, and finally the
fine cells inside the head are removed again.

The tests use the cells' lower corners, the volume stores the cells (and their
centres): the two are half a fine cell apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import trimesh
from jaxtyping import Float
from strand_surfels.data import Camera
from strand_surfels.rendering import Surfels
from torch import Tensor
from tqdm import tqdm

from stitch import head, ops
from stitch.field.surface import render_median_depth
from stitch.visibility import Projection, View, fill_background, in_front, project

#: Defaults of the ``volume`` section of the configuration.
DEFAULTS: Dict[str, Any] = {
    "resolution": 64,  # coarse cells per axis
    "sub_resolution": 16,  # fine cells per coarse cell and axis
    "padding": 0.1,  # of the cube size, on every side
    "hair_tolerance": 0.01,  # on hair: at most this far behind the rendered depth
}

Projector = Callable[[Tensor, Camera], Projection]


@dataclass
class HairVolume:  # pylint: disable=too-many-instance-attributes
    """Fine cells of the scene cube (integer indices on the fine grid)."""

    #: minimum corner of the padded scene cube (float64)
    min_corner: np.ndarray
    #: maximum corner of the padded scene cube (float64)
    max_corner: np.ndarray
    #: coarse cells per axis
    resolution: int
    #: fine cells per coarse cell and axis
    sub_resolution: int
    #: fine cells, sorted (x, then y, then z) [M, 3]
    cells: np.ndarray

    @property
    def cell_size(self) -> np.ndarray:
        """Coarse cell size per axis."""
        return (self.max_corner - self.min_corner) / self.resolution

    @property
    def fine_cell_size(self) -> float:
        """Fine cell size."""
        return float(self.cell_size[0] / self.sub_resolution)

    def centres(self) -> np.ndarray:
        """World positions of the cell centres [M, 3] (float64)."""
        cell = self.cell_size
        sub = self.sub_resolution
        return self.min_corner + (cell / (sub * 2)) + (self.cells * (cell / sub)).astype(float)

    def save(self, path: str) -> None:
        """Writes the volume to an ``.npz`` file."""
        np.savez_compressed(
            path,
            min_corner=self.min_corner,
            max_corner=self.max_corner,
            resolution=self.resolution,
            sub_resolution=self.sub_resolution,
            cells=self.cells.astype(np.int16),
        )

    @classmethod
    def load(cls, path: str) -> "HairVolume":
        """Reads a volume written by :meth:`save`."""
        d = np.load(path)
        return cls(
            d["min_corner"],
            d["max_corner"],
            int(d["resolution"]),
            int(d["sub_resolution"]),
            d["cells"].astype(np.int32),
        )


def scene_cube(
    head_mesh: trimesh.Trimesh, surfel_positions: np.ndarray, padding: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Padded cube around the hair surfels and the head mesh (min and max corner)."""
    # the head's extent from trimesh's bounding box (its corners can differ from the
    # exact bounds in the last bit)
    box = head_mesh.bounding_box.vertices
    lo = np.minimum(surfel_positions.min(axis=0), box.min(axis=0))
    hi = np.maximum(surfel_positions.max(axis=0), box.max(axis=0))
    side = np.max(hi - lo)
    centre = (lo + hi) / 2.0
    lo, hi = centre - (side / 2.0), centre + (side / 2.0)
    offset = (hi - lo) * padding
    return lo - offset, hi + offset


@dataclass
class ViewDepths:
    """Per-view depth maps of the volume tests (CPU tensors ``[H, W]``)."""

    view: View
    #: head mesh depth (head fit)
    head: Tensor
    #: rendered median depth of the stage-1 surfels
    surface: Tensor
    #: head scan depth (real captures) or None
    scan: Optional[Tensor] = None


def coarse_corners(min_corner: np.ndarray, cell: np.ndarray, res: int) -> np.ndarray:
    """Lower corners of all coarse cells, in (z, y, x) order [res³, 3]."""
    z, y, x = np.indices((res, res, res))
    return (min_corner + np.stack([x, y, z], axis=-1) * cell).reshape(-1, 3)


def fine_corners(
    coarse: np.ndarray, min_corner: np.ndarray, cell: np.ndarray, sub: int
) -> np.ndarray:
    """Lower corners of the fine cells of coarse cells ``coarse`` [K, 3].

    Positions are ``(min + I * cell) + a * cell / sub`` for coarse index ``I`` and
    fine offset ``a``; the order is per coarse cell, offsets y, x, z.
    """
    offsets = np.linspace(0, cell, sub, endpoint=False)
    sx, sy, sz = np.meshgrid(offsets[:, 0], offsets[:, 1], offsets[:, 2])
    local = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    corners = min_corner + coarse * cell
    return (corners[:, None, :] + local[None, :, :]).reshape(-1, 3)


def fine_indices(coarse: np.ndarray, sub: int) -> np.ndarray:
    """Fine cell indices of the fine cells of :func:`fine_corners` (same order)."""
    a = np.arange(sub)
    gy, gx, gz = np.meshgrid(a, a, a, indexing="ij")  # y outer, x, z inner as meshgrid 'xy'
    local = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    return (coarse[:, None, :] * sub + local[None, :, :]).reshape(-1, 3).astype(np.int32)


def _project_all(
    points: Tensor, camera: Camera, projector: Projector, chunk: int
) -> List[Projection]:
    return [projector(points[i : i + chunk], camera) for i in range(0, len(points), chunk)]


def carve(  # pylint: disable=too-many-arguments,too-many-locals
    points: Float[Tensor, "N 3"],
    depths: Sequence[ViewDepths],
    tolerance: float,
    hair_tolerance: Optional[float] = None,
    projector: Projector = project,
    chunk: int = 1 << 24,
    progress: bool = True,
    desc: str = "carving",
) -> Dict[str, Tensor]:
    """Depth tests of the points in all views (see the module documentation).

    Returns ``outside_head``, ``inside_silhouette`` and, with ``hair_tolerance``,
    ``on_hair`` (bool per point).
    """
    n, device = len(points), points.device
    outside_head = torch.zeros(n, dtype=torch.bool, device=device)
    outside_silhouette = torch.zeros_like(outside_head)
    if hair_tolerance is not None:
        votes_on = torch.zeros(n, dtype=torch.int16, device=device)
        votes_off = torch.zeros_like(votes_on)
    for d in tqdm(depths, desc=desc, disable=not progress):
        head_depth = fill_background(d.head.to(device))
        surface_depth = fill_background(d.surface.to(device))
        bound = fill_background(d.scan.to(device)) if d.scan is not None else surface_depth
        hair = d.view.hair_mask.to(device)
        for start, proj in zip(
            range(0, n, chunk), _project_all(points, d.view.camera, projector, chunk)
        ):
            sl = slice(start, start + chunk)
            outside_head[sl] |= in_front(proj, head_depth, tolerance)
            outside_silhouette[sl] |= in_front(proj, bound, -tolerance)
            if hair_tolerance is not None:
                on_surface = in_front(proj, surface_depth, hair_tolerance)
                on_hair = proj.sample(hair) & proj.inside
                votes_on[sl] += (on_surface & on_hair).short()
                votes_off[sl] += (on_surface & ~on_hair).short()
    out = {"outside_head": outside_head, "inside_silhouette": ~outside_silhouette}
    if hair_tolerance is not None:
        out["on_hair"] = votes_on >= votes_off
    return out


def build_volume(  # pylint: disable=too-many-arguments,too-many-locals
    hair_surfels: Surfels,
    head_mesh: trimesh.Trimesh,
    depths: Sequence[ViewDepths],
    cfg: Optional[Dict[str, Any]] = None,
    projector: Projector = project,
    progress: bool = True,
    stats: Optional[Dict[str, int]] = None,
    chunk: int = 1 << 24,
) -> HairVolume:
    """Stage 2b: the hair volume of the hair surfels (see the module documentation).

    ``projector`` can be replaced by another projection; ``stats`` (if given)
    receives the cell counts of every step.
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    stats = {} if stats is None else stats
    res, sub = int(cfg["resolution"]), int(cfg["sub_resolution"])
    device = hair_surfels.means.device
    positions = hair_surfels.means.detach().cpu().numpy()
    lo, hi = scene_cube(head_mesh, positions, cfg["padding"])
    cell = (hi - lo) / res
    fine = cell[0] / sub

    # coarse cells
    pts = torch.from_numpy(coarse_corners(lo, cell, res)).to(device)
    t = carve(pts, depths, float(cell[0]), None, projector, chunk, progress, "coarse cells")
    occupied = (t["outside_head"] & t["inside_silhouette"]).cpu().numpy().reshape(res, res, res)
    stats["coarse_outside_head"] = int(t["outside_head"].sum())
    stats["coarse_carved"] = int(occupied.sum())
    idx = ((positions - lo) / cell).astype(int)
    idx = idx[np.all((idx >= 0) & (idx < res), axis=1)]
    occupied[idx[:, 2], idx[:, 1], idx[:, 0]] = True
    z, y, x = np.nonzero(occupied)
    coarse = np.stack([x, y, z], axis=-1)
    stats["coarse_cells"] = len(coarse)

    # fine cells of the occupied coarse cells
    pts = torch.from_numpy(fine_corners(coarse, lo, cell, sub)).to(device)
    stats["fine_candidates"] = len(pts)
    t = carve(pts, depths, fine, cfg["hair_tolerance"], projector, chunk, progress, "fine cells")
    keep = t["outside_head"] & t["inside_silhouette"] & t["on_hair"]
    stats["fine_outside_head"] = int(t["outside_head"].sum())
    stats["fine_inside_silhouette"] = int(t["inside_silhouette"].sum())
    stats["fine_on_hair"] = int(t["on_hair"].sum())
    carved = torch.from_numpy(fine_indices(coarse, sub)).to(device)[keep]
    del pts, t, keep
    stats["fine_carved"] = len(carved)

    # cells touched by hair surfels
    touched = ops.surfel_cells(
        hair_surfels.means,
        hair_surfels.scales,
        hair_surfels.quats,
        hair_surfels.opacities,
        torch.from_numpy(lo).float(),
        fine,
    ).to(carved.dtype)
    stats["surfel_cells"] = len(touched)
    cells = torch.unique(torch.cat([carved, touched]), dim=0)
    stats["fine_cells_before_head"] = len(cells)

    # remove the cells inside the head (tested at the centres)
    volume = HairVolume(lo, hi, res, sub, cells.cpu().numpy())
    centres = torch.from_numpy(volume.centres()).to(device)
    t = carve(centres, depths, fine, None, projector, chunk, progress, "final head test")
    volume.cells = volume.cells[t["outside_head"].cpu().numpy()]
    stats["fine_cells"] = len(volume.cells)
    return volume


def view_depths(
    views: Sequence[View],
    stage1_surfels: Surfels,
    head_depth_dir: str,
    scan_depth_dir: str = "",
    progress: bool = True,
) -> List[ViewDepths]:
    """Depth maps of the volume tests for every view (kept on the CPU).

    Renders the median depth of all stage-1 surfels; reads the head depth and,
    if ``scan_depth_dir`` is given, the head scan depth.
    """
    out = []
    for view in tqdm(views, desc="depth maps", disable=not progress):
        uid = view.camera.uid
        scan = None
        if scan_depth_dir:
            scan = torch.from_numpy(head.load_depth_map(scan_depth_dir, uid))
        out.append(
            ViewDepths(
                view,
                torch.from_numpy(head.load_depth_map(head_depth_dir, uid)),
                render_median_depth(stage1_surfels, view.camera).cpu(),
                scan,
            )
        )
    return out
