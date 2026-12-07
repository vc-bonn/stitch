"""Projection, depth tests, masks and the head-fit inputs (CPU)."""

# pylint: disable=missing-function-docstring

import json
import math
import os

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image
from strand_surfels.data import Camera

from stitch import head, visibility

W, H = 100, 80


def camera(uid: int = 0) -> Camera:
    """At the origin, looking along +z (OpenCV)."""
    K = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]], dtype=np.float32)
    return Camera(uid, f"img_{uid:06d}", K, np.eye(4, dtype=np.float32), W, H)


def at_pixel(u: float, v: float, depth: float) -> list:
    """World point that projects to (u, v) at ``depth``."""
    return [(u - 50.0) / 100.0 * depth, (v - 40.0) / 100.0 * depth, depth]


# ---------------------------------------------------------------- projection


def test_projection():
    pts = torch.tensor([at_pixel(53.0, 39.0, 1.0), at_pixel(53.9, 39.9, 2.0)])
    proj = visibility.project(pts, camera())
    assert proj.inside.all()
    assert proj.pixel.tolist() == [39 * W + 53, 39 * W + 53]
    torch.testing.assert_close(proj.depth, torch.tensor([1.0, 2.0]))


def test_pixel_convention():
    # pixel (i, j) covers [j, j+1) x [i, i+1): u = 10.3 is column 10
    proj = visibility.project(torch.tensor([at_pixel(10.3, 5.2, 1.0)]), camera())
    assert proj.pixel.item() == 5 * W + 10


@pytest.mark.parametrize(
    "u, v, depth, inside",
    [
        (-0.4, 10.0, 1.0, False),  # left of the image, not column 0
        (W - 1e-3, 10.0, 1.0, True),
        (W + 0.0, 10.0, 1.0, False),
        (10.0, H - 1e-3, 1.0, True),
        (10.0, -0.01, 1.0, False),
    ],
)
def test_image_bounds(u, v, depth, inside):
    proj = visibility.project(torch.tensor([at_pixel(u, v, depth)], dtype=torch.float64), camera())
    assert proj.inside.item() is inside


def test_points_behind_the_camera_are_outside():
    proj = visibility.project(torch.tensor([[0.0, 0.0, -1.0]]), camera())
    assert not proj.inside.item()


def test_sample_images_and_stacks():
    proj = visibility.project(torch.tensor([at_pixel(3.5, 2.5, 1.0)]), camera())
    image = torch.arange(H * W, dtype=torch.float32).reshape(H, W)
    assert proj.sample(image).item() == 2 * W + 3
    stack = torch.stack([image, -image])
    assert proj.sample(stack)[:, 0].tolist() == [2 * W + 3, -(2 * W + 3)]


def test_depth_tests():
    depth = torch.tensor([[0.0, 2.0]])
    filled = visibility.fill_background(depth)
    assert filled.tolist() == [[visibility.FAR, 2.0]]
    proj = visibility.Projection(
        pixel=torch.tensor([1, 1, 0, 1]),
        inside=torch.tensor([True, True, True, False]),
        depth=torch.tensor([1.9, 2.1, 50.0, 1.0]),
    )
    assert visibility.in_front(proj, filled, 0.05).tolist() == [True, False, True, False]
    assert visibility.in_front(proj, filled, 0.2).tolist() == [True, True, True, False]


# ---------------------------------------------------------------- masks and views


def test_find_view_file(tmp_path):
    (tmp_path / "img_0007.png").write_bytes(b"")
    (tmp_path / "img_000003.png").write_bytes(b"")
    assert visibility.find_view_file(str(tmp_path), 7).endswith("img_0007.png")
    assert visibility.find_view_file(str(tmp_path), 3).endswith("img_000003.png")
    assert visibility.find_view_file(str(tmp_path), 5) is None


def test_read_mask_threshold(tmp_path):
    grey = np.array([[0, 2, 3, 255]], dtype=np.uint8)  # 2/255 < 0.01 < 3/255
    Image.fromarray(grey).save(tmp_path / "m.png")
    assert visibility.read_mask(str(tmp_path / "m.png")).tolist() == [[False, False, True, True]]


def write_calibration(folder, cameras):
    entries = [
        {
            "camera_id": f"C{c.uid:06d}",
            "extrinsics": {"view_matrix": c.viewmat.ravel().tolist()},
            "intrinsics": {
                "camera_matrix": c.K.ravel().tolist(),
                "resolution": [c.height, c.width],
            },
        }
        for c in cameras
    ]
    with open(os.path.join(folder, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"cameras": entries}, f)


def test_load_views(tmp_path):
    os.makedirs(tmp_path / "hair")
    write_calibration(tmp_path, [camera(0), camera(1)])
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[10:20, 30:40] = 255
    Image.fromarray(mask).save(tmp_path / "hair" / "img_000000.png")
    views = visibility.load_views(str(tmp_path), num_workers=2)
    assert [v.camera.uid for v in views] == [0, 1]
    assert views[0].hair_mask.sum().item() == 100
    assert views[1].hair_mask.all()  # no mask file: hair everywhere, as in stage 1
    Image.fromarray(mask[:, :50]).save(tmp_path / "hair" / "img_000001.png")
    with pytest.raises(ValueError):
        visibility.load_views(str(tmp_path))


# ---------------------------------------------------------------- head inputs


def test_read_obj_keeps_the_file_order(tmp_path):
    path = tmp_path / "head.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 0\nvt 0 0\nf 1/1/1 2/1/1 3/1/1\nf 4//1 3//1 2//1\n"
    )
    verts, faces = head.read_obj(str(path))
    assert verts.dtype == np.float64 and verts.shape == (4, 3)
    assert faces.tolist() == [[0, 1, 2], [3, 2, 1]]
    mesh = head.load_head_mesh(str(path))
    assert len(mesh.vertices) == 4  # the duplicate vertex is not merged


def test_load_scalp(tmp_path):
    mesh = trimesh.Trimesh(
        vertices=np.random.default_rng(0).normal(size=(10, 3)), faces=[[0, 1, 2]], process=False
    )
    np.save(tmp_path / "flame_scalp_vertex_indices.npy", np.array([4, 7, 9]))
    np.save(tmp_path / "flame_scalp_faces.npy", np.array([[0, 1, 2]]))
    scalp = head.load_scalp(mesh, str(tmp_path))
    np.testing.assert_array_equal(scalp.vertices, mesh.vertices[[4, 7, 9]])
    np.save(tmp_path / "flame_scalp_vertex_indices.npy", np.array([4, 7, 10]))
    with pytest.raises(ValueError):
        head.load_scalp(mesh, str(tmp_path))


def test_depth_maps_are_stored_upside_down(tmp_path):
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.save(tmp_path / "depth_000005.npy", np.flip(depth, axis=0))
    np.testing.assert_array_equal(head.load_depth_map(str(tmp_path), 5), depth)


def test_outside_head(tmp_path):
    """Background counts as far away, views where a point is outside the image don't
    count."""
    depth = np.full((H, W), 2.0, dtype=np.float32)
    depth[:, 60:80] = 0.0  # background
    np.save(tmp_path / "depth_000000.npy", np.flip(depth, axis=0))
    np.save(tmp_path / "depth_000001.npy", np.flip(np.full((H, W), 5.0, np.float32), axis=0))
    points = torch.tensor(
        [
            at_pixel(53.0, 40.0, 1.0),  # in front of the head
            at_pixel(53.0, 40.0, 3.0),  # behind it
            at_pixel(70.0, 40.0, 3.0),  # seen against the background
            at_pixel(150.0, 40.0, 1.0),  # outside the image (its border pixel has depth 2)
        ]
    )
    one = head.outside_head(points, [camera(0)], str(tmp_path), progress=False)
    assert one.tolist() == [True, False, True, False]
    # in front of the head in at least one view
    two = head.outside_head(points, [camera(0), camera(1)], str(tmp_path), progress=False)
    assert two.tolist() == [True, True, True, False]
    with_tolerance = head.outside_head(points, [camera(0)], str(tmp_path), 1.5, progress=False)
    assert with_tolerance.tolist() == [True, True, True, False]


def test_sample_scalp_on_a_triangle():
    verts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = torch.tensor([[0, 1, 2]])
    torch.manual_seed(0)
    points, normals = head.sample_scalp(verts, faces, 1000)
    assert torch.all(points[:, 2] == 0) and torch.all(points[:, :2] >= 0)
    assert torch.all(points[:, 0] + points[:, 1] <= 1 + 1e-6)
    assert torch.allclose(normals, torch.tensor([0.0, 0.0, 1.0]).expand(1000, 3))
    assert 0.25 < points[:, 0].mean() < 0.42  # uniform on the triangle: mean 1/3
    torch.manual_seed(0)
    again, _ = head.sample_scalp(verts, faces, 1000)
    assert torch.equal(points, again)


def angle(a: torch.Tensor, b: torch.Tensor) -> float:
    return math.degrees(math.acos(float((a * b).sum().clamp(-1, 1))))


def test_bend():
    up = torch.tensor([[0.0, 0.0, 1.0]])
    bent = head.bend(up, [1.0, 0.0, 0.0], 0.4)
    assert angle(bent[0], up[0]) == pytest.approx(math.degrees(math.atan(0.4)), abs=1e-4)
    assert torch.allclose(head.bend(up, [0.0, 0.0, 1.0], 0.4), up)
    assert torch.allclose(head.bend(up, [0.0, 0.0, -1.0], 0.4), up)


def test_bend_normals_order_and_defaults():
    up = torch.tensor([[0.0, 0.0, 1.0]])
    cfg = {"gravity": [0.0, 0.0, -1.0], "backward": [0.0, -1.0, 0.0]}
    expected = head.bend(head.bend(up, cfg["gravity"], 0.4), cfg["backward"], 0.4)
    assert torch.allclose(head.bend_normals(up, cfg), expected)
    assert torch.allclose(head.bend_normals(up, {}), expected)  # the defaults
    off = head.bend_normals(up, {"gravity_bend": 0.0, "backward_bend": 0.0})
    assert torch.allclose(off, up)
