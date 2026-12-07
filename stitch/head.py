"""Inputs from the head fit: head mesh, scalp and per-camera depth maps.

The head fit (a FLAME head fitted to the scene, separate repository) provides

* the head mesh (``.obj`` or ``.ply``) in world coordinates, with the FLAME
  vertex order;
* the scalp as FLAME vertex indices and faces
  (``flame_scalp_vertex_indices.npy``, ``flame_scalp_faces.npy``), derived from
  the FLAME masks and not distributed here;
* for every camera the depth of the head mesh, ``depth_XXXXXX.npy``, stored
  upside down, with 0 where the head is not seen; for real captures also the
  depth of the head scan in the same format.

Hair roots are sampled on the scalp. Their directions start from the scalp
normal, bent towards ``gravity`` and then towards ``backward`` (see
:func:`bend_normals` and the ``scalp`` section of the configuration).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Sequence

import kaolin as kal
import numpy as np
import torch
import trimesh
from jaxtyping import Bool, Float
from strand_surfels.data import Camera
from torch import Tensor
from tqdm import tqdm

from stitch.visibility import fill_background, in_front, project

#: Defaults of the ``scalp`` section of the configuration: the hair roots and the
#: directions at the scalp, shared by stages 2c, 2d and 3.
SCALP_DEFAULTS: Dict[str, Any] = {
    "roots": 100_000,  # hair roots sampled on the scalp (stage 2)
    "gravity": [0.0, 0.0, -1.0],  # gravity in world coordinates
    "backward": [0.0, -1.0, 0.0],  # towards the back of the head, world coordinates
    "gravity_bend": 0.4,  # strength of the bend towards gravity
    "backward_bend": 0.4,  # strength of the bend towards the back
    "bend_geometric_prior": False,  # bend the geometric prior like the root normals
    "scalp_guard": False,  # lift the directions near the scalp towards the scalp normals
    "scalp_guard_sigma": 0.005,  # width of the scalp guard's zone (it reaches 3 sigma)
}


def read_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (float64) and triangles (int32) of an OBJ file, in file order.

    Texture and normal indices of the faces are ignored, so vertices are never
    split or merged (unlike mesh loaders that weld or split at UV seams).
    """
    verts, faces = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def load_head_mesh(path: str) -> trimesh.Trimesh:
    """The head mesh, vertices in file order (OBJ or any format trimesh reads)."""
    if path.endswith(".obj"):
        verts, faces = read_obj(path)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh = trimesh.load(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path} is not a single triangle mesh")
    return mesh


def load_scalp(head: trimesh.Trimesh, scalp_dir: str) -> trimesh.Trimesh:
    """The scalp: the FLAME scalp vertices of the head mesh and their faces."""
    indices = np.load(os.path.join(scalp_dir, "flame_scalp_vertex_indices.npy"))
    faces = np.load(os.path.join(scalp_dir, "flame_scalp_faces.npy"))
    if int(indices.max()) >= len(head.vertices):
        raise ValueError("the scalp indices do not fit the head mesh (not a FLAME mesh?)")
    return trimesh.Trimesh(vertices=head.vertices[indices], faces=faces, process=False)


def load_depth_map(depth_dir: str, uid: int) -> np.ndarray:
    """Depth map ``[H, W]`` of camera ``uid``, upright (0 where nothing is seen)."""
    depth = np.load(os.path.join(depth_dir, f"depth_{uid:06d}.npy"))
    return np.ascontiguousarray(np.flip(depth, axis=0))


@torch.no_grad()
def outside_head(  # pylint: disable=too-many-arguments
    points: Float[Tensor, "N 3"],
    cameras: Sequence[Camera],
    depth_dir: str,
    tolerance: float = 0.0,
    chunk: int = 1 << 24,
    progress: bool = True,
) -> Bool[Tensor, "N"]:
    """Points in front of the head (its depth plus ``tolerance``) in at least one view.

    The background of the head depth maps counts as far away and views where a
    point falls outside the image do not count (:func:`stitch.visibility.in_front`),
    as in the volume carving. The other points are inside the head, or hidden
    behind it in every view.
    """
    outside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for camera in tqdm(cameras, desc="head test", disable=not progress):
        depth = torch.from_numpy(load_depth_map(depth_dir, camera.uid)).to(points.device)
        depth = fill_background(depth)
        for start in range(0, len(points), chunk):
            sl = slice(start, start + chunk)
            outside[sl] |= in_front(project(points[sl], camera), depth, tolerance)
    return outside


def sample_scalp(
    vertices: Float[Tensor, "V 3"], faces: Tensor, n: int
) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"]]:
    """``n`` points uniformly distributed on the scalp, with their face normals.

    Uses PyTorch's global random generator.
    """
    areas = kal.ops.mesh.face_areas(vertices.unsqueeze(0), faces).squeeze(0)
    face = torch.distributions.Categorical(probs=areas).sample((n,))
    u = torch.sqrt(torch.rand(n, device=vertices.device))
    v = torch.rand(n, device=vertices.device)
    w_a, w_b, w_c = 1 - u, u * (1 - v), u * v
    tri = vertices[faces[face]]
    points = (
        w_a.unsqueeze(-1) * tri[:, 0]
        + w_b.unsqueeze(-1) * tri[:, 1]
        + w_c.unsqueeze(-1) * tri[:, 2]
    )
    normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    return points, torch.nn.functional.normalize(normals, dim=-1)


def bend(
    directions: Float[Tensor, "N 3"], towards: Sequence[float], strength: float
) -> Float[Tensor, "N 3"]:
    """``normalize(d + strength * towards)``.

    For a unit ``towards`` and ``strength`` s < 1 the direction turns by
    ``atan2(s sin a, 1 + s cos a)`` for an angle ``a`` between the two: none if
    they are parallel or opposite, ``atan(s)`` if they are perpendicular, at most
    ``asin(s)`` (s = 0.4: 22°, at most 24°).
    """
    t = torch.tensor(towards, dtype=torch.float32, device=directions.device)
    return torch.nn.functional.normalize(directions + strength * t, dim=-1)


def bend_normals(normals: Float[Tensor, "N 3"], cfg: Dict[str, Any]) -> Float[Tensor, "N 3"]:
    """Directions bent towards gravity, then towards the back (``scalp`` section)."""
    cfg = dict(SCALP_DEFAULTS, **cfg)
    bent = bend(normals, cfg["gravity"], cfg["gravity_bend"])
    return bend(bent, cfg["backward"], cfg["backward_bend"])
