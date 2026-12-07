"""Sparse octree grid of the structure-tensor field (kaolin structured point cloud).

The octree covers the cube ``center ± scale``; level ``L`` has ``2^L`` cells per
axis. Its cells are the cells of the octree's last level that contain one of the
input points; its corners (kaolin's dual octree) are the corners of those cells.
The field lives on the corners, stored in Morton order (``codes``, sorted), and
is interpolated trilinearly inside the cells.
"""

from __future__ import annotations

from functools import cached_property

import kaolin as kal
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor


class CornerGrid:  # pylint: disable=too-many-instance-attributes
    """The last level of an octree built from points, with its corners.

    Args:
        points: world positions whose cells make up the grid.
        center, scale: the cube ``center ± scale`` (per axis) the octree covers.
        level: octree level (2^level cells per axis).
    """

    def __init__(
        self,
        points: Float[Tensor, "N 3"],
        center: Float[Tensor, "3"],
        scale: Float[Tensor, "3"],
        level: int,
    ):
        self.center = center
        self.scale = scale
        self.level = level
        spc = kal.ops.conversions.pointcloud.unbatched_pointcloud_to_spc(
            pointcloud=(points - center) / scale, level=level
        )
        self.octree = spc.octrees
        self.point_hierarchy = spc.point_hierarchies
        self.pyramid = spc.pyramids[0]
        self.prefix = spc.exsum
        self.dual_hierarchy, self.dual_pyramid = kal.ops.spc.unbatched_make_dual(
            point_hierarchy=self.point_hierarchy, pyramid=self.pyramid
        )
        #: integer indices of the corners (int16 [C, 3]), in Morton order
        self.corners = kal.ops.spc.unbatched_get_level_points(
            self.dual_hierarchy, self.dual_pyramid, level
        )
        #: integer indices of the cells (int16 [M, 3])
        self.cells = kal.ops.spc.unbatched_get_level_points(
            self.point_hierarchy, self.pyramid, level
        )
        #: Morton codes of the corners (int64, sorted)
        self.codes = kal.ops.spc.points_to_morton(self.corners)
        self.num_corners = int(self.dual_pyramid[0, level])

    @cached_property
    def trinkets(self) -> Int[Tensor, "K 8"]:
        """Indices of the 8 corners of every octree node (for :meth:`interpolate`;
        built on first use, large for fine levels)."""
        trinkets, _ = kal.ops.spc.unbatched_make_trinkets(
            self.point_hierarchy, self.pyramid, self.dual_hierarchy, self.dual_pyramid
        )
        return trinkets

    def corner_codes_at(self, level: int) -> Int[Tensor, "K"]:
        """Morton codes (sorted) of the corners of the octree's cells at a coarser level."""
        return kal.ops.spc.points_to_morton(
            kal.ops.spc.unbatched_get_level_points(self.dual_hierarchy, self.dual_pyramid, level)
        )

    @property
    def device(self) -> torch.device:
        """Device of the grid tensors."""
        return self.corners.device

    def normalize(self, points: Float[Tensor, "N 3"]) -> Float[Tensor, "N 3"]:
        """World positions to the octree's ``[-1, 1]`` cube."""
        return (points - self.center) / self.scale

    def corner_positions(self) -> Float[Tensor, "C 3"]:
        """World positions of the corners."""
        normalized = (self.corners.float() / (2 ** (self.level - 1))) - 1.0
        return (normalized * self.scale) + self.center

    def cell_diagonal(self) -> float:
        """Length of a cell's diagonal (world units)."""
        return torch.norm(1 / (2 ** (self.level - 1)) * self.scale).cpu().item()

    def find_corners(self, points: Tensor) -> Int[Tensor, "N"]:
        """Indices of the corners nearest to world positions (float32), or of
        integer corner indices (int16); -1 where there is no such corner."""
        if points.dtype == torch.float32:
            res = 2**self.level
            points = torch.round((self.normalize(points) + 1.0) * (res / 2.0)).short()
        elif points.dtype != torch.int16:
            raise ValueError("points must be float32 world positions or int16 corner indices")
        query = kal.ops.spc.points_to_morton(points)
        idx = torch.searchsorted(self.codes, query).clamp(0, len(self.codes) - 1)
        found = self.codes[idx] == query
        idx = idx.clone()
        idx[~found] = -1
        return idx

    def interpolate(
        self, features: Float[Tensor, "C F"], points: Float[Tensor, "N 3"]
    ) -> tuple[Float[Tensor, "N F"], Bool[Tensor, "N"]]:
        """Trilinear interpolation of corner features at world positions.

        Points in a cell that is not in the grid but whose parent is use the
        parent's first child cell. Returns the
        values and whether the parent cell exists.
        """
        normalized = self.normalize(points)
        indices = kal.ops.spc.unbatched_query(
            self.octree, self.prefix, normalized, self.level, with_parents=True
        )
        leaf, parent = indices[:, -1], indices[:, -2]
        cell = torch.where((leaf == -1) & (parent != -1), self.prefix[parent].clamp(min=0), leaf)
        values = kal.ops.spc.unbatched_interpolate_trilinear(
            coords=normalized.unsqueeze(1),
            pidx=cell.int(),
            point_hierarchy=self.point_hierarchy,
            trinkets=self.trinkets,
            feats=features,
            level=self.level,
        )
        return values.squeeze(1), parent != -1

    def adjacency(self) -> tuple[Int[Tensor, "E"], Int[Tensor, "E"]]:
        """Pairs (i, j) of corners that are neighbours along an axis (both directions)."""
        offsets = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            device=self.device,
        )
        rows, cols = [], []
        n = len(self.codes)
        for off in offsets:
            neighbour = kal.ops.spc.points_to_morton((self.corners + off).short())
            idx = torch.searchsorted(self.codes, neighbour).clamp(0, n - 1)
            mask = self.codes[idx] == neighbour
            rows.append(torch.where(mask)[0])
            cols.append(idx[mask])
        return torch.cat(rows), torch.cat(cols)
