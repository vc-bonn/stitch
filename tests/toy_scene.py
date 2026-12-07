"""A small synthetic scene for the tests (no real data can be shipped with them).

* **Head:** a sphere of radius :data:`RADIUS` at the origin (an icosphere mesh in
  OBJ format); the scalp is the cap of the vertices above :data:`CAP_Z`, written
  as the two scalp files of the head fit.
* **Hair:** a closed coat of thin surfels on the sphere of radius
  ``RADIUS + COAT``, above the scalp cap, along the meridians (the strands are
  combed from the crown down) with their normals pointing outwards. The part of
  the strands between the scalp and the coat is hidden, as in a real capture.
* **Stage 1:** the hair surfels plus round surfels covering the head; written as a
  stage-1 point cloud (degree-0 colours).
* **Cameras:** a ring of :data:`N_CAMERAS` cameras around the head and above it
  (OpenCV convention), :data:`SIZE` x :data:`SIZE` pixels.
* **Per camera:** the hair mask (rays that hit the coat before the head) and the
  depth of the head sphere (stored upside down, 0 for the background), both
  computed analytically.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from strand_surfels.io import save_surfels_ply

RADIUS = 0.08  # head radius (m)
CAP_Z = 0.3 * RADIUS  # scalp: above this height
COAT = 0.008  # height of the hair coat above the scalp
SIZE = 256  # image width and height (pixels)
FOCAL = 500.0  # focal length (pixels)
DISTANCE = 0.5  # camera distance from the origin
N_CAMERAS = 12

HAIR_SPACING = 0.0012  # between the coat surfels
HAIR_SCALES = (0.0015, 0.0004)  # along the strand, across (anisotropy 0.27)
HEAD_SCALE = 0.002
OPACITY = 0.95


@dataclass
class ToyScene:
    """Paths of the scene's files."""

    root: str
    dataset: str  # calibration.json, hair/
    stage1_ply: str  # <root>/output/run/point_cloud/iteration_100/point_cloud.ply
    head_mesh: str
    depth_dir: str
    scalp_dir: str
    n_hair_surfels: int
    n_head_surfels: int

    def config(self) -> dict:
        """The ``data`` and ``head`` settings of the scene."""
        return {
            "data": {"dataset": self.dataset, "stage1_ply": self.stage1_ply},
            "head": {
                "mesh": self.head_mesh,
                "depth_dir": self.depth_dir,
                "scalp_dir": self.scalp_dir,
            },
        }


def icosphere(subdivisions: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (on the unit sphere) and faces of an icosphere."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]  # fmt: skip
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]  # fmt: skip
    v = [np.array(p, dtype=np.float64) / np.linalg.norm(p) for p in verts]
    for _ in range(subdivisions):
        cache: dict = {}
        new = []
        for a, b, c in faces:
            ab, bc, ca = (_middle(v, cache, a, b), _middle(v, cache, b, c),
                          _middle(v, cache, c, a))  # fmt: skip
            new += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        faces = new
    return np.array(v), np.array(faces, dtype=np.int64)


def _middle(v: list, cache: dict, a: int, b: int) -> int:
    """Index of the (new) vertex halfway between vertices a and b, on the unit sphere."""
    key = (min(a, b), max(a, b))
    if key not in cache:
        m = v[a] + v[b]
        v.append(m / np.linalg.norm(m))
        cache[key] = len(v) - 1
    return cache[key]


def write_obj(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    """A triangle mesh as an OBJ file."""
    with open(path, "w", encoding="utf-8") as f:
        for p in verts:
            f.write(f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
        for a, b, c in faces + 1:
            f.write(f"f {a} {b} {c}\n")


def look_at(center: np.ndarray) -> np.ndarray:
    """World-to-camera matrix (OpenCV: x right, y down, z forward) looking at the origin."""
    forward = -center / np.linalg.norm(center)
    up = np.array([0.0, 0.0, 1.0])
    if abs(forward @ up) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = R, -R @ center
    return view


def camera_centres() -> np.ndarray:
    """Eight cameras around the head, slightly above it, and four higher up."""
    centres = []
    for i in range(N_CAMERAS):
        ring, k = (0, i) if i < 8 else (1, i - 8)
        azimuth = 2 * math.pi * k / (8 if ring == 0 else 4) + 0.3 * ring
        elevation = math.radians(15.0 if ring == 0 else 60.0)
        centres.append(
            DISTANCE
            * np.array(
                [
                    math.cos(elevation) * math.cos(azimuth),
                    math.cos(elevation) * math.sin(azimuth),
                    math.sin(elevation),
                ]
            )
        )
    return np.array(centres)


def intrinsics() -> np.ndarray:
    """The cameras' K."""
    return np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]], dtype=np.float64)


def pixel_rays(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera centre and world directions (camera z = 1) of the pixel centres [H, W, 3]."""
    j, i = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    pix = np.stack([j, i, np.ones_like(j)], axis=-1)
    cam = pix @ np.linalg.inv(intrinsics()).T
    R, t = view[:3, :3], view[:3, 3]
    return -R.T @ t, cam @ R  # directions in world coordinates, z_cam = 1


def sphere_hit(origin: np.ndarray, dirs: np.ndarray, radius: float) -> np.ndarray:
    """Ray parameter of the first hit of a sphere at the origin (inf: no hit)."""
    a = np.sum(dirs * dirs, axis=-1)
    b = 2 * dirs @ origin
    c = origin @ origin - radius**2
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    return np.where((disc > 0) & (t > 0), t, np.inf)


def frames_to_quats(frames: np.ndarray) -> np.ndarray:
    """Quaternions (w, x, y, z) of rotation matrices whose columns are the surfel axes."""
    q = Rotation.from_matrix(frames).as_quat()  # (x, y, z, w)
    return np.concatenate([q[:, 3:], q[:, :3]], axis=1).astype(np.float32)


def fibonacci_sphere(n: int) -> np.ndarray:
    """``n`` nearly evenly spread unit vectors."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = math.pi * (1 + math.sqrt(5)) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def hair_surfels() -> tuple[np.ndarray, np.ndarray]:
    """Positions and frames (columns: strand direction, across, normal) of the coat."""
    radius = RADIUS + COAT
    area = 4 * math.pi * radius**2
    n = fibonacci_sphere(int(area / HAIR_SPACING**2))
    n = n[n[:, 2] * radius > CAP_Z + COAT]
    # combed from the crown down: along the meridian, away from the pole
    down = np.stack([n[:, 0] * n[:, 2], n[:, 1] * n[:, 2], n[:, 2] ** 2 - 1.0], axis=1)
    down = down / np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-9)
    down[np.linalg.norm(down, axis=1) < 0.5] = [1.0, 0.0, 0.0]  # at the pole
    across = np.cross(n, down)
    return n * radius, np.stack([down, across, n], axis=2)


def head_surfels() -> tuple[np.ndarray, np.ndarray]:
    """Positions and frames of round surfels covering the head sphere."""
    n = fibonacci_sphere(int(4 * math.pi * RADIUS**2 / (1.5 * HEAD_SCALE) ** 2))
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    return n * RADIUS, np.stack([t1, t2, n], axis=2)


def surfel_params(
    positions: np.ndarray, frames: np.ndarray, scales: tuple[float, float]
) -> dict[str, np.ndarray]:
    """Raw stage-1 parameters (log scales, opacity logits, degree-0 colours)."""
    m = len(positions)
    logit = math.log(OPACITY / (1 - OPACITY))
    return {
        "xyz": positions.astype(np.float32),
        "features_dc": np.full((m, 1, 3), 0.5, dtype=np.float32),
        "features_rest": np.zeros((m, 0, 3), dtype=np.float32),
        "opacity": np.full((m, 1), logit, dtype=np.float32),
        "scaling": np.log(np.tile(np.array(scales, dtype=np.float32), (m, 1))),
        "rotation": frames_to_quats(frames),
    }


def make_toy_scene(root: str) -> ToyScene:
    """Writes the scene's files below ``root``."""
    dataset = os.path.join(root, "data", "toy")
    hair_dir = os.path.join(dataset, "hair")
    head_dir = os.path.join(root, "head")
    depth_dir = os.path.join(head_dir, "depth")
    run_dir = os.path.join(root, "output", "toy", "run", "point_cloud", "iteration_100")
    for d in (hair_dir, depth_dir, run_dir):
        os.makedirs(d, exist_ok=True)

    # head mesh and scalp
    verts, faces = icosphere(4)
    verts = verts * RADIUS
    mesh = os.path.join(head_dir, "head.obj")
    write_obj(mesh, verts, faces)
    on_cap = verts[:, 2] > CAP_Z
    cap_faces = faces[on_cap[faces].all(axis=1)]
    indices = np.nonzero(on_cap)[0]
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[indices] = np.arange(len(indices))
    np.save(os.path.join(head_dir, "flame_scalp_vertex_indices.npy"), indices)
    np.save(os.path.join(head_dir, "flame_scalp_faces.npy"), remap[cap_faces])

    # stage 1
    hair_pos, hair_frames = hair_surfels()
    head_pos, head_frames = head_surfels()
    hair = surfel_params(hair_pos, hair_frames, HAIR_SCALES)
    head = surfel_params(head_pos, head_frames, (HEAD_SCALE, HEAD_SCALE))
    ply = os.path.join(run_dir, "point_cloud.ply")
    save_surfels_ply(ply, {k: np.concatenate([v, head[k]]) for k, v in hair.items()})

    # cameras, hair masks, head depth maps
    cameras = []
    K = intrinsics()
    for uid, centre in enumerate(camera_centres()):
        view = look_at(centre)
        cameras.append(
            {
                "camera_id": f"C{uid:06d}",
                "extrinsics": {"view_matrix": view.ravel().tolist()},
                "intrinsics": {"camera_matrix": K.ravel().tolist(), "resolution": [SIZE, SIZE]},
            }
        )
        origin, dirs = pixel_rays(view)
        t_head = sphere_hit(origin, dirs, RADIUS)
        t_coat = sphere_hit(origin, dirs, RADIUS + COAT)
        coat_z = origin[2] + np.where(np.isfinite(t_coat), t_coat, 0.0) * dirs[..., 2]
        hair_mask = np.isfinite(t_coat) & (coat_z > CAP_Z + COAT) & (t_coat < t_head)
        Image.fromarray(hair_mask.astype(np.uint8) * 255).save(
            os.path.join(hair_dir, f"img_{uid:06d}.png")
        )
        depth = np.where(np.isfinite(t_head), t_head, 0.0).astype(np.float32)  # z_cam = t
        np.save(os.path.join(depth_dir, f"depth_{uid:06d}.npy"), np.flip(depth, axis=0).copy())
    with open(os.path.join(dataset, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"cameras": cameras}, f)

    return ToyScene(root, dataset, ply, mesh, depth_dir, head_dir, len(hair_pos), len(head_pos))


def tiny_config() -> dict:
    """Settings that run the whole pipeline on the toy scene in seconds."""
    return {
        "volume": {"resolution": 16, "sub_resolution": 8},
        "scalp": {"roots": 400, "gravity_bend": 0.0, "backward_bend": 0.0},
        "field": {
            "depth": 6,
            "trace_steps": 40,
            "iterations": 6,
            "supervision_threshold_optim": 0.15,
            "stability_window": 3,
            "stability_patience": 3,
            "num_threads": 1,
        },
        "tracing": {
            "depth": 7,
            "steps": 100,
            "octree_roots": 2000,
            "scalp_samples": 200_000,
            "num_threads": 1,
            "points_per_strand": 20,
            "smoothing_iterations": 5,
        },
    }
