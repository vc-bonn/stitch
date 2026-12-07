"""Projection of world points into the cameras and lookups in per-view images.

Every stage projects with :func:`project`, in the conventions of stage 1
(:mod:`strand_surfels.data`): OpenCV cameras (``K`` and a world-to-camera
``viewmat``), and pixel ``(i, j)`` covers ``[j, j+1) x [i, i+1)`` in the
coordinates of ``K``. A point is inside a view if it is in front of the camera
and ``0 <= u < width``, ``0 <= v < height`` (tested on the unrounded
coordinates); it then reads pixel ``(floor(v), floor(u))``.

Views also carry the hair masks, read as in stage 1 (grey value above 0.01).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from PIL import Image
from strand_surfels.data import Camera, load_calibration
from torch import Tensor

#: Grey value (in [0, 1]) above which a mask pixel is set, as in stage 1.
MASK_THRESHOLD = 0.01


@dataclass
class Projection:
    """Points projected into one view."""

    #: flat pixel index ``row * width + column`` (0 where outside)
    pixel: Int[Tensor, "N"]
    #: in front of the camera and inside the image
    inside: Bool[Tensor, "N"]
    #: camera-space depth (z)
    depth: Float[Tensor, "N"]

    def sample(self, image: Tensor) -> Tensor:
        """Values of ``image`` (``[H, W]`` or ``[C, H, W]``) at the points' pixels.

        Points outside the view read pixel 0; mask them with :attr:`inside`.
        """
        if image.dim() == 2:
            return image.reshape(-1)[self.pixel]
        return image.reshape(image.shape[0], -1)[:, self.pixel]


def project(points: Float[Tensor, "N 3"], camera: Camera) -> Projection:
    """Projects world points into a camera (see the module documentation)."""
    device, dtype = points.device, points.dtype
    viewmat = torch.as_tensor(camera.viewmat, device=device, dtype=dtype)
    K = torch.as_tensor(camera.K, device=device, dtype=dtype)
    cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    uvw = cam @ K.T
    depth = cam[:, 2]
    u = uvw[:, 0] / uvw[:, 2]
    v = uvw[:, 1] / uvw[:, 2]
    inside = (depth > 0) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    col = torch.where(inside, torch.floor(u), torch.zeros_like(u)).long()
    row = torch.where(inside, torch.floor(v), torch.zeros_like(v)).long()
    return Projection(pixel=row * camera.width + col, inside=inside, depth=depth)


#: Depth given to background pixels (depth below 0.001) by the depth tests: far away.
FAR = 100.0


def fill_background(depth: Tensor) -> Tensor:
    """Depth map with the background (depth below 0.001) set to :data:`FAR`."""
    return torch.where(depth < 0.001, torch.full_like(depth, FAR), depth)


def in_front(proj: Projection, depth: Tensor, tolerance: float) -> Bool[Tensor, "N"]:
    """Inside the view and in front of ``depth`` plus ``tolerance``: ``z - d < tolerance``.

    ``depth`` should have its background filled (:func:`fill_background`), so
    that points seen against the background are in front. Views where a point
    is outside the image do not count.
    """
    return proj.inside & ((proj.depth - proj.sample(depth)) < tolerance)


@dataclass
class View:
    """A camera with its hair mask (``[H, W]`` bool, on the CPU)."""

    camera: Camera
    hair_mask: Bool[Tensor, "H W"]


def find_view_file(folder: str, uid: int, prefix: str = "img_", ext: str = ".png") -> Optional[str]:
    """File of camera ``uid`` in ``folder`` (6, 5 or 4 digit numbering), or None."""
    for digits in (6, 5, 4):
        path = os.path.join(folder, f"{prefix}{uid:0{digits}d}{ext}")
        if os.path.exists(path):
            return path
    return None


def read_mask(path: str) -> Bool[Tensor, "H W"]:
    """A mask image: grey value (in [0, 1]) above :data:`MASK_THRESHOLD`."""
    grey = np.asarray(Image.open(path).convert("L"), dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(grey > MASK_THRESHOLD)


def load_views(
    dataset_dir: str,
    calibration_file: str = "calibration.json",
    hair_dir: str = "hair",
    cameras: Optional[Sequence[Camera]] = None,
    num_workers: int = 8,
) -> List[View]:
    """Cameras of a dataset (full resolution) with their hair masks.

    A view without a hair mask file gets a mask that is set everywhere, as in
    stage 1.
    """
    if cameras is None:
        cameras = load_calibration(os.path.join(dataset_dir, calibration_file))

    def load(camera: Camera) -> View:
        path = find_view_file(os.path.join(dataset_dir, hair_dir), camera.uid)
        if path is None:
            mask = torch.ones(camera.height, camera.width, dtype=torch.bool)
        else:
            mask = read_mask(path)
        if tuple(mask.shape) != (camera.height, camera.width):
            raise ValueError(f"hair mask {path} does not match the camera resolution")
        return View(camera, mask)

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        return list(pool.map(load, cameras))
