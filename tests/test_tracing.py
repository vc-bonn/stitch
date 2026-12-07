"""Stage 3 pieces: post-processing, fine field, seeds, scalp corners, flags."""

# pylint: disable=missing-function-docstring

import kaolin as kal
import numpy as np
import pytest
import torch
import trimesh
from strand_surfels.rendering import Surfels
from test_ops import coarse_to_fine_reference

from stitch import ops, tensors
from stitch.field.volume import HairVolume
from stitch.grid import CornerGrid
from stitch.io import FieldFile
from stitch.tracing import postprocess, trace

# ---------------------------------------------------------------- post-processing


def test_resample():
    points = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [0, 1, 0]])
    out = postprocess.resample(points, torch.tensor([3, 2]), 5)
    assert out.shape == (2, 5, 3)
    torch.testing.assert_close(out[0, :, 0], torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0]))
    torch.testing.assert_close(out[1, :, 1], torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    with pytest.raises(ValueError):
        postprocess.resample(points[:4], torch.tensor([3, 1]), 5)


def test_fix_kinks():
    l_shape = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 2, 0]])
    straight = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0.5, 0], [4, 1.0, 0]])
    repeated = torch.tensor([[0.0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    out = postprocess.fix_kinks(torch.stack([l_shape, straight, repeated]), 60.0)
    # cut at the 90 degree turn (vertex 2), resampled over the kept part
    torch.testing.assert_close(out[0, :, 0], torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0]))
    assert torch.all(out[0, :, 1] == 0)
    assert torch.equal(out[1], straight)  # turns of 27 degrees: unchanged
    torch.testing.assert_close(out[2, :, 0], torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))


def test_smooth():
    line = torch.stack([torch.linspace(0, 1, 10), torch.zeros(10), torch.zeros(10)], -1)[None]
    torch.testing.assert_close(postprocess.smooth(line, 50), line)
    zigzag = line.clone()
    zigzag[0, 1::2, 1] = 0.05
    out = postprocess.smooth(zigzag, 20)
    assert torch.equal(out[0, [0, -1]], zigzag[0, [0, -1]])  # ends fixed

    def roughness(x):
        return ((x[0, :-2] + x[0, 2:]) / 2 - x[0, 1:-1]).norm(dim=-1).max()

    assert roughness(out) < 0.2 * roughness(zigzag)


def test_postprocess_shape():
    points = torch.rand(30, 3)
    out = postprocess.postprocess(points, torch.tensor([10, 20]), {"points_per_strand": 7})
    assert out.shape == (2, 7, 3) and torch.isfinite(out).all()


# ---------------------------------------------------------------- fine field


def one_surfel(position, direction, scales=(0.05, 0.01)) -> Surfels:
    frame = np.eye(3)
    d = np.asarray(direction, dtype=np.float64)
    frame[:, 0] = d / np.linalg.norm(d)
    frame[:, 1] = np.cross([0.0, 0.0, 1.0], frame[:, 0])
    frame[:, 1] /= np.linalg.norm(frame[:, 1])
    frame[:, 2] = np.cross(frame[:, 0], frame[:, 1])
    from toy_scene import frames_to_quats  # pylint: disable=import-outside-toplevel

    q = torch.from_numpy(frames_to_quats(frame[None]))
    return Surfels.from_raw(
        torch.tensor([position], dtype=torch.float32).cuda(),
        q.cuda(),
        torch.log(torch.tensor([scales])).cuda(),
        torch.full((1, 1), 5.0).cuda(),
        torch.zeros(1, 1, 3).cuda(),
        torch.zeros(1, 0, 3).cuda(),
    )


@pytest.mark.cuda
def test_fine_tensors_look_up_the_coarse_field_by_code():
    """The fine grid's own coarse corners differ from the stage-2 grid's corners, so the
    stage-2 rows are looked up by corner code."""
    center, scale = torch.zeros(3).cuda(), torch.ones(3).cuda()
    g = torch.Generator().manual_seed(0)
    points = torch.rand(80, 3, generator=g) * 1.6 - 0.8
    extra = torch.rand(40, 3, generator=g) * 1.6 - 0.8
    coarse = CornerGrid(points.cuda(), center, scale, 3)
    fine = CornerGrid(torch.cat([points, extra]).cuda(), center, scale, 5)
    assert not torch.equal(fine.corner_codes_at(3), coarse.codes)
    spd = torch.randn(coarse.num_corners, 3, 3, generator=g)
    spd = spd @ spd.transpose(1, 2) + 0.1 * torch.eye(3)
    s6 = torch.stack([spd[:, 0, 0], spd[:, 1, 1], spd[:, 2, 2], spd[:, 0, 1], spd[:, 0, 2],
                      spd[:, 1, 2]], -1)  # fmt: skip
    factors = tensors.to_cholesky(s6)
    s = trace.fine_tensors(fine, coarse.codes, factors.cuda(), 3)

    interpolated = coarse_to_fine_reference(fine.corners, coarse.corners, factors, 2)
    interpolated = interpolated / (interpolated.norm(dim=-1, keepdim=True) + 1e-8)
    # every corner: the interpolated coarse field
    torch.testing.assert_close(s.cpu(), tensors.from_cholesky(interpolated), atol=1e-5, rtol=1e-4)


@pytest.mark.cuda
def test_seed_cells():
    center, scale = torch.zeros(3).cuda(), torch.ones(3).cuda()
    g = torch.Generator().manual_seed(1)
    grid = CornerGrid((torch.rand(500, 3, generator=g) * 0.6 - 0.3).cuda(), center, scale, 5)
    surfel = one_surfel([0.0, 0.0, 0.0], [0.0, 1.0, 1.0], scales=(0.15, 0.06))
    lo, size = np.full(3, -1.0, dtype=np.float32), 2.0 / 32
    seeds = trace.seed_cells(grid, surfel, lo, size)
    cells = ops.surfel_cells(surfel.means, surfel.scales, surfel.quats, surfel.opacities, lo, size)
    codes = set(kal.ops.spc.points_to_morton(cells.short()).tolist())
    expected = sorted(codes & set(grid.codes.tolist()))
    assert len(expected) > 0
    assert seeds.tolist() == expected


@pytest.mark.cuda
def test_scalp_corners_on_a_flat_scalp():
    verts = torch.tensor([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    g = torch.Generator().manual_seed(2)
    around = torch.rand(2000, 3, generator=g) * torch.tensor([1.0, 1.0, 0.2]) - torch.tensor(
        [0.5, 0.5, 0.1]
    )
    grid = CornerGrid(around.cuda(), torch.zeros(3).cuda(), torch.ones(3).cuda(), 5)
    torch.manual_seed(0)
    on_scalp, normals = trace.scalp_corners(
        grid, verts.cuda(), faces.cuda(), {"gravity_bend": 0.0, "backward_bend": 0.0}, 20000
    )
    pos = grid.corner_positions()
    half = 1.0 / 32
    assert on_scalp.sum() > 100
    assert torch.all(pos[on_scalp, 2].abs() <= half + 1e-6)
    torch.testing.assert_close(normals[on_scalp], torch.tensor([0.0, 0.0, 1.0]).cuda().expand(
        int(on_scalp.sum()), 3))  # fmt: skip
    assert torch.all(normals[~on_scalp] == 0)


def test_tracing_surfels():
    n = 3
    s = Surfels.from_raw(
        torch.zeros(n, 3),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        torch.log(torch.tensor([[0.003, 0.0003], [0.005, 0.0002], [0.0039, 0.0003]])),
        torch.zeros(n, 1),
        torch.zeros(n, 1, 3),
        torch.zeros(n, 0, 3),
    )
    kept = trace.tracing_surfels(s, 0.004)
    torch.testing.assert_close(kept.scales[:, 0], torch.tensor([0.003, 0.0039]))
    assert trace.tracing_surfels(s, 0.0) is s
    assert trace.DEFAULTS["max_surfel_scale"] == 0.004  # the paper's stage 3


def test_corner_flags_and_cube_corner():
    flags = trace.corner_flags(torch.tensor([True, False, True]), torch.tensor([False, True, True]))
    assert flags.tolist() == [ops.ON_SCALP, ops.INSIDE_HEAD, ops.ON_SCALP | ops.INSIDE_HEAD]
    v = HairVolume(np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.6, 0.7]), 4, 2, np.zeros((0, 3)))
    lo, size = trace.cube_corner(v, 6)
    assert lo.dtype == np.float32 and size == pytest.approx(0.4 / 64)


def test_mismatched_inputs_are_rejected():
    v = HairVolume(np.zeros(3), np.ones(3), 4, 2, np.zeros((0, 3), dtype=np.int32))
    field = FieldFile(np.zeros(0, np.int64), np.zeros((0, 6)), np.zeros(0, bool),
                      np.full(3, 0.6), np.full(3, 0.5), 3)  # fmt: skip
    with pytest.raises(ValueError):
        trace.build_fine_field(v, field, None, trimesh.Trimesh(), [], "")
    with pytest.raises(ValueError):
        trace.coarse_directions(field)  # no disambiguated directions
