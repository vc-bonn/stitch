"""Stage 2 pieces: hair surfels, hair volume, solver, tracer, losses, extrusion, rounds."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest
import torch
import trimesh
from strand_surfels.data import Camera
from strand_surfels.rendering import Surfels

from stitch import tensors
from stitch.field import extrusion, losses, optimize, solver, surface, tracer, volume
from stitch.field.initialize import Field
from stitch.grid import CornerGrid
from stitch.visibility import View

# ---------------------------------------------------------------- 2a


def make_surfels(scales, labels=None) -> Surfels:
    n = len(scales)
    return Surfels.from_raw(
        torch.zeros(n, 3),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        torch.log(torch.tensor(scales, dtype=torch.float32)),
        torch.zeros(n, 1),
        torch.zeros(n, 1, 3),
        torch.zeros(n, 0, 3),
        label=None if labels is None else torch.tensor(labels, dtype=torch.float32),
    )


def test_hair_by_votes():
    votes = surface.SurfaceVotes(torch.tensor([2, 1, 0, 0]), torch.tensor([1, 1, 0, 3]))
    assert votes.seen.tolist() == [True, True, False, True]
    assert surface.hair_by_votes(votes).tolist() == [True, True, False, False]  # ties keep


def test_thin():
    s = make_surfels([[1.0, 0.3], [1.0, 0.31], [0.1, 1.0]])
    assert surface.thin(s, 0.3).tolist() == [True, False, False]


def test_hair_surfel_mask_criteria():
    s = make_surfels([[0.002, 0.0002]] * 4, labels=[3.0, 3.0, -3.0, -3.0])
    votes = surface.SurfaceVotes(torch.tensor([1, 0, 1, 0]), torch.tensor([0, 0, 0, 0]))
    assert surface.hair_surfel_mask(s, votes).tolist() == [True, False, True, False]
    by_labels = surface.hair_surfel_mask(s, votes, criterion="labels")
    assert by_labels.tolist() == [True, False, False, False]
    anywhere = surface.hair_surfel_mask(s, None, criterion="labels", require_on_surface=False)
    assert anywhere.tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        surface.hair_surfel_mask(s, None)
    with pytest.raises(ValueError):
        surface.hair_surfel_mask(s, votes, criterion="colour")
    with pytest.raises(ValueError):  # no hair labels in the point cloud
        surface.hair_surfel_mask(make_surfels([[0.002, 0.0002]] * 4), votes, criterion="labels")


def test_length_limit():
    # 3 mm; 5 mm thin (ratio 0.06); 5 mm wider (0.08); 3.9 mm and wide
    s = make_surfels([[0.003, 0.0003], [0.005, 0.0003], [0.005, 0.0004], [0.0039, 0.001]])
    assert surface.longer_than(s, 0.004).tolist() == [False, True, True, False]
    assert surface.short(s).tolist() == [True, False, False, True]  # the paper: 4 mm
    assert surface.short(s, 0.0).all()  # no limit
    # later addition: long surfels thin enough are kept
    assert surface.short(s, 0.004, 0.07).tolist() == [True, True, False, True]
    votes = surface.SurfaceVotes(torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    assert surface.hair_surfel_mask(s, votes).tolist() == [True, False, False, True]
    kept = surface.hair_surfel_mask(s, votes, max_scale=0.004, long_max_anisotropy=0.07)
    assert kept.tolist() == [True, True, False, True]


# ---------------------------------------------------------------- 2b


def test_scene_cube():
    head = trimesh.creation.box(extents=[0.2, 0.3, 0.2])
    hair = np.array([[0.0, 0.0, 0.25], [0.05, 0.0, -0.1]])
    lo, hi = volume.scene_cube(head, hair, padding=0.1)
    side = hi - lo
    assert np.allclose(side, side[0])  # a cube
    assert np.allclose(side[0], 0.35 * 1.2)  # largest extent (z: -0.1 .. 0.25), padded
    assert np.all(lo < hair.min(0)) and np.all(hi > hair.max(0))
    assert np.allclose((lo + hi) / 2, [0.0, 0.0, 0.075])


def test_cell_layout():
    lo, cell, res, sub = np.array([0.1, -0.2, 0.3]), np.array([0.01] * 3), 4, 3
    coarse = volume.coarse_corners(lo, cell, res)
    k = 1 + 2 * res + 3 * res * res  # (z, y, x) order: x fastest
    assert np.allclose(coarse[k], lo + np.array([1, 2, 3]) * cell)
    cells = np.array([[0, 0, 0], [2, 1, 3]])
    corners = volume.fine_corners(cells, lo, cell, sub)
    indices = volume.fine_indices(cells, sub)
    assert len(corners) == len(indices) == 2 * sub**3
    assert np.allclose(corners, lo + indices * cell / sub)


def test_hair_volume_round_trip(tmp_path):
    v = volume.HairVolume(np.zeros(3), np.ones(3), 4, 2, np.array([[0, 0, 0], [7, 3, 1]]))
    assert v.fine_cell_size == pytest.approx(0.125)
    assert np.allclose(v.centres(), [[0.0625] * 3, [0.9375, 0.4375, 0.1875]])
    v.save(str(tmp_path / "v.npz"))
    w = volume.HairVolume.load(str(tmp_path / "v.npz"))
    assert np.array_equal(w.cells, v.cells) and w.resolution == 4 and w.sub_resolution == 2


def test_carve():
    W, H = 100, 80
    K = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]], dtype=np.float32)
    cam = Camera(0, "img_000000", K, np.eye(4, dtype=np.float32), W, H)
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[:, :50] = True  # hair on the left half

    def at(u, depth):
        return [(u - 50.0) / 100.0 * depth, 0.0, depth]

    points = torch.tensor([at(53, 1.0), at(20, 1.6), at(80, 1.6), at(53, 2.5)])
    depths = volume.ViewDepths(View(cam, mask), torch.full((H, W), 2.0), torch.full((H, W), 1.5))
    t = volume.carve(points, [depths], 0.01, 0.2, progress=False)
    assert t["outside_head"].tolist() == [True, True, True, False]
    assert t["inside_silhouette"].tolist() == [False, True, True, True]
    # at most hair_tolerance behind the surface (or in front of it) votes; no votes keep a cell
    assert t["on_hair"].tolist() == [False, True, False, True]
    depths.scan = torch.full((H, W), 1.0)  # real captures: the head scan bounds the silhouette
    t = volume.carve(points, [depths], 0.01, progress=False)
    assert t["inside_silhouette"].tolist() == [True, True, True, True]
    assert "on_hair" not in t


# ---------------------------------------------------------------- 2d: solver


def chain(n: int):
    i = torch.arange(n - 1)
    return torch.cat([i, i + 1]), torch.cat([i + 1, i])


def dense_system(rows, cols, n, sigma):
    A = torch.zeros(n, n, dtype=torch.float64)
    A[rows, cols] = -sigma
    A += torch.diag(1.0 + sigma * torch.bincount(rows, minlength=n).double())
    return A


def test_jacobi_solver_matches_the_dense_solve():
    n, sigma = 12, 0.2
    rows, cols = chain(n)
    x = torch.randn(n, 6, generator=torch.Generator().manual_seed(0))
    u = solver.differential_parameter(x, rows, cols, sigma)
    A = dense_system(rows, cols, n, sigma)
    torch.testing.assert_close(u.double(), A @ x.double(), atol=1e-6, rtol=1e-6)
    jacobi = solver.JacobiSolver(rows, cols, n, sigma, 40)
    torch.testing.assert_close(jacobi.solve(u), x, atol=1e-6, rtol=1e-5)


def test_solve_gradient_is_the_masked_solve():
    n, sigma = 12, 0.2
    rows, cols = chain(n)
    jacobi = solver.JacobiSolver(rows, cols, n, sigma, 60)
    mask = torch.ones(n, 1)
    mask[3] = 0.0
    u = torch.randn(n, 6, generator=torch.Generator().manual_seed(1), requires_grad=True)
    g = torch.randn(n, 6, generator=torch.Generator().manual_seed(2))
    g[5, 0] = float("nan")  # cleared before the solve
    solver.solve(u, jacobi, mask).backward(g)
    clean = torch.nan_to_num(g) * mask
    dense = dense_system(rows, cols, n, sigma)
    expected = torch.linalg.solve(dense, clean.double()) * mask  # pylint: disable=not-callable
    torch.testing.assert_close(u.grad.double(), expected, atol=1e-5, rtol=1e-5)
    assert torch.all(u.grad[3] == 0)


# ---------------------------------------------------------------- 2d: tracer


@pytest.mark.cuda
def test_tracer_follows_a_vertical_field():
    z = torch.linspace(-0.6, 0.6, 200)
    points = torch.stack([torch.full_like(z, 0.01), torch.full_like(z, 0.01), z], -1).cuda()
    grid = CornerGrid(points, torch.zeros(3).cuda(), torch.ones(3).cuda(), 5)
    up = torch.tensor([[0.0, 0.0, 1.0]])
    factors = tensors.to_cholesky(tensors.from_direction(up)).repeat(grid.num_corners, 1).cuda()
    factors.requires_grad_(True)
    roots = torch.tensor([[0.01, 0.01, -0.4], [0.01, 0.01, 0.4]]).cuda()
    normals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]).cuda()
    traj, valid = tracer.trace(grid, factors, roots, normals, 30, 0.02)
    assert traj.shape == (2, 31, 3) and valid.shape == (2, 31, 1)
    steps = torch.arange(31, device="cuda") * 0.02
    # oriented by the root normal, straight along the field
    torch.testing.assert_close(traj[0, :, 2], -0.4 + steps, atol=1e-5, rtol=0)
    torch.testing.assert_close(traj[1, :, 2], 0.4 - steps, atol=1e-5, rtol=0)
    torch.testing.assert_close(traj[:, :, :2], roots[:, None, :2].expand(2, 31, 2))
    assert torch.all(valid == 1)
    traj[:, :, 2].sum().backward()
    assert torch.isfinite(factors.grad).all()
    # leaving the grid: inactive, moving on along the last direction
    far, valid = tracer.trace(grid, factors.detach(), roots[:1], normals[:1], 80, 0.02)
    assert valid[0, -1, 0] == 0 and valid[0, 0, 0] == 1
    assert torch.all(far[0, 1:, 2] > far[0, :-1, 2])


# ---------------------------------------------------------------- 2d: losses


def test_fidelity():
    f = torch.zeros(3, 6)
    t = torch.zeros(3, 6)
    t[0, :2] = torch.tensor([3.0, 4.0])
    mask = torch.tensor([True, True, False])
    assert losses.fidelity(f, t, mask).item() == pytest.approx((5.0 + 1e-4) / 2, rel=1e-4)


def strand_inputs(traj, normal):
    n, s, _ = traj.shape
    return (
        traj,
        torch.tensor(normal, dtype=torch.float32).expand(n, 3),
        torch.ones(n, s, 1),
        torch.ones(n, s, dtype=torch.bool),
        torch.ones(n, s),
    )


def test_strand_losses_of_a_straight_strand_moving_out():
    z = torch.linspace(0.0, 0.1, 30)
    traj = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)[None]
    kappa, relay, sink = losses.strand_losses(*strand_inputs(traj, [0.0, 0.0, 1.0]), 0.4)
    assert kappa.item() < 1e-6 and relay.item() < 1e-6 and sink.item() < 1e-6


def test_strand_losses_of_a_circle():
    a = torch.linspace(0.0, 1.5, 40)
    traj = torch.stack([torch.cos(a), torch.sin(a), torch.zeros_like(a)], -1)[None] * 0.05
    kappa, relay, _ = losses.strand_losses(*strand_inputs(traj, [1.0, 0.0, 0.0]), 0.0)
    # constant curvature: equal to its mean, constant in the transported frame
    assert kappa.item() < 1e-5 and relay.item() < 1e-5
    kinked = traj.clone()
    kinked[0, 20:, 2] += torch.linspace(0.0, 0.03, 20)
    _, relay_kinked, _ = losses.strand_losses(*strand_inputs(kinked, [1.0, 0.0, 0.0]), 0.0)
    assert relay_kinked.item() > 100 * relay.item() + 1e-4


def test_sink_loss_of_a_strand_running_sideways():
    x = torch.linspace(0.0, 0.1, 30)
    traj = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)[None]
    _, _, sink = losses.strand_losses(*strand_inputs(traj, [0.0, 0.0, 1.0]), 0.4)
    assert sink.item() == pytest.approx(0.4, rel=1e-4)


@pytest.mark.cuda
def test_supervision_weights_from_the_first_hit():
    z = torch.linspace(-0.5, 0.5, 100)
    points = torch.stack([torch.full_like(z, 0.01), torch.full_like(z, 0.01), z], -1).cuda()
    grid = CornerGrid(points, torch.zeros(3).cuda(), torch.ones(3).cuda(), 4)
    pos = grid.corner_positions()
    surf = pos[:, 2] > 0.0
    column = pos[
        (pos[:, 0] < 0.05) & (pos[:, 0] > -0.05) & (pos[:, 1] < 0.05) & (pos[:, 1] > -0.05)
    ]
    column = column[torch.argsort(column[:, 2])]
    traj = torch.stack([column, column + torch.tensor([10.0, 0.0, 0.0]).cuda()])
    supervised, hits, weights = losses.supervision(grid, surf, traj, 0.3, 1000.0, 4.0)
    first = int(torch.argmax(hits[0].int()))
    assert supervised.tolist() == [True, False]
    assert not hits[1].any()
    assert torch.all(weights[0, :first] == 0) and weights[0, first].item() == pytest.approx(1000.0)
    expected = 1000.0 * np.exp(-(3**2) / (2 * 4.0**2))
    assert weights[0, first + 3].item() == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------- 2d: extrusion and rounds


def test_stability_monitor():
    m = extrusion.StabilityMonitor(max_events=2, window=5, cv_threshold=0.01, max_patience=8)
    assert [m.update(1.0) for _ in range(5)] == [0, 0, 0, 0, 1]  # stable
    noisy = [m.update(v) for v in [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]]
    assert noisy[-1] == 2 and noisy[-2] == 1  # stalled after 8 iterations
    assert [m.update(1.0) for _ in range(10)][-1] == 2  # at most max_events


def test_extrusion_continues_a_straight_strand():
    z = torch.arange(20) * 0.1
    traj = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)[None]
    out = extrusion.extrude(traj, torch.tensor([10]), torch.tensor([[0.0, 0.0, 1.0]]), 0.1, 4)
    assert out.shape == (2, 4, 3)
    torch.testing.assert_close(out[0, :, 2], torch.tensor([0.6, 0.7, 0.8, 0.9]))  # root first
    torch.testing.assert_close(out[1], traj[0, 10:14])  # the window from the first hit


def test_extrusion_bends_into_the_scalp():
    x = torch.arange(20) * 0.1
    traj = torch.stack([x, torch.zeros_like(x), torch.ones_like(x)], -1)[None]  # sideways
    out = extrusion.extrude(traj, torch.tensor([10]), torch.tensor([[0.0, 0.0, 1.0]]), 0.1, 4)
    z = out[0, :, 2]
    assert torch.all(z < 1.0) and torch.all(z[:-1] < z[1:])  # sinking towards the root


def test_round_thresholds():
    assert optimize.round_thresholds(0.4) == pytest.approx([0.4, 0.3, 0.2, 0.1])
    assert optimize.round_thresholds(0.15) == pytest.approx([0.15, 0.05])


def test_next_round_keeps_initialized_separate_from_surface():
    """Extrusions extend the surface only, so that they keep adding new corners from the
    second round on."""
    surface_mask = torch.tensor([True, False, False])
    field = Field(None, torch.randn(3, 6), surface_mask, torch.zeros(3, dtype=torch.bool))
    optimize.start_next_round(field)
    assert field.initialized.tolist() == [True, False, False]
    field.surface[1] = True  # an extrusion reaches corner 1
    assert not field.initialized[1]
    assert torch.equal(field.target, field.factors) and field.target is not field.factors
