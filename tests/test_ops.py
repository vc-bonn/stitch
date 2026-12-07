"""Operations of the extension against small PyTorch references and known answers."""

# pylint: disable=missing-function-docstring

import itertools

import kaolin as kal
import pytest
import torch

from stitch import ops, tensors
from stitch.grid import CornerGrid

pytestmark = pytest.mark.cuda


# ---------------------------------------------------------------- helpers


def rotation_axes(quats: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (columns: the surfel axes) of quaternions (w, x, y, z)."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        dim=-2,
    )


def gaussian(points, mean, axes, sigma_along, sigma_across, opacity):
    """Weight of a surfel's 3D Gaussian (std (s0, s1, s1) along its axes) at points."""
    d = (points - mean) @ axes  # coordinates along the three axes
    q = (d[:, 0] / sigma_along) ** 2 + (d[:, 1] / sigma_across) ** 2 + (d[:, 2] / sigma_across) ** 2
    return opacity * torch.exp(-0.5 * q)


def random_surfels(n: int, seed: int, low: float, high: float, scales=(0.004, 0.001)):
    g = torch.Generator().manual_seed(seed)
    means = torch.rand(n, 3, generator=g) * (high - low) + low
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    s = torch.tensor(scales).repeat(n, 1) * (0.7 + 0.6 * torch.rand(n, 1, generator=g))
    opac = 0.5 + 0.5 * torch.rand(n, generator=g)
    return means, s, quats, opac


def as_set(idx) -> set:
    return {tuple(int(v) for v in row) for row in idx.cpu()}


# ---------------------------------------------------------------- surfels


def test_surfel_cells_match_the_gaussian():
    means, scales, quats, opac = random_surfels(20, 0, 0.05, 0.15)
    corner = torch.tensor([0.0, 0.0, 0.0])
    size = 0.002
    cells = ops.surfel_cells(means.cuda(), scales.cuda(), quats.cuda(), opac.cuda(), corner, size)
    assert cells.dtype == torch.int32
    got = as_set(cells)
    expected, ambiguous = set(), set()
    m64 = means.double()
    for i in range(len(means)):
        cutoff = torch.sqrt(torch.clamp(9 + 2 * torch.log(opac[i].double()), min=1e-6))
        r = scales[i, 0].double() * cutoff
        lo = ((m64[i] - r) / size).long()  # positive coordinates: truncation = floor
        hi = ((m64[i] + r) / size).long()
        idx = torch.stack(
            torch.meshgrid(
                *[torch.arange(int(a), int(b) + 1) for a, b in zip(lo, hi)], indexing="ij"
            ),
            -1,
        ).reshape(-1, 3)
        centres = (idx.double() + 0.5) * size
        w = gaussian(
            centres, m64[i], rotation_axes(quats[i : i + 1].double())[0], scales[i, 0].double(),
            scales[i, 1].double(), opac[i].double(),
        )  # fmt: skip
        expected |= as_set(idx[w > 0.01])
        ambiguous |= as_set(idx[(w - 0.01).abs() < 1e-6])
    assert expected  # the test exercises something
    assert (got ^ expected) <= ambiguous


def test_splat_surfels_weighted_mean_of_directions():
    level, center, scale = 6, torch.tensor([0.1, 0.1, 0.1]), 0.1
    cell = scale / 2 ** (level - 1)  # 3.1 mm
    means, scales, quats, opac = random_surfels(30, 1, 0.06, 0.14, scales=(0.006, 0.004))
    points = torch.cat([means, means + 0.004, means - 0.004])
    grid = CornerGrid(points.cuda(), center.cuda(), torch.full((3,), scale).cuda(), level)
    mask, s = ops.splat_surfels(
        means.cuda(), scales.cuda(), quats.cuda(), opac.cuda(), center, scale, level, grid.codes
    )
    pos = grid.corner_positions().cpu().double()
    corners = grid.corners.cpu().long()
    axes = rotation_axes(quats.double())
    num = torch.zeros(len(pos), 6, dtype=torch.float64)
    den = torch.zeros(len(pos), dtype=torch.float64)
    for i, mean in enumerate(means.double()):
        # corners in the search window: 3 standard deviations along the strand (less for
        # low opacity), widened to the enclosing grid corners
        cutoff = torch.sqrt(torch.clamp(9 + 2 * torch.log(opac[i].double()), min=1e-6))
        r = scales[i, 0].double() * cutoff
        lo = torch.floor(0.5 * 2**level * ((mean - r - center.double()) / scale + 1))
        hi = torch.ceil(0.5 * 2**level * ((mean + r - center.double()) / scale + 1))
        window = ((corners >= lo) & (corners <= hi)).all(-1)
        w = gaussian(
            pos, mean, axes[i], max(scales[i, 0].item(), cell),
            max(scales[i, 1].item(), cell), opac[i].double(),
        )  # fmt: skip
        w = torch.where(window & (w >= 0.1), w, torch.zeros_like(w))
        num += w[:, None] * tensors.from_direction(axes[i, :, 0].unsqueeze(0))
        den += w
    expected_mask = den > 0.001
    assert expected_mask.any()
    assert torch.equal(mask.cpu(), expected_mask)
    torch.testing.assert_close(
        s.cpu().double()[expected_mask], num[expected_mask] / den[expected_mask, None],
        atol=1e-5, rtol=1e-4,
    )  # fmt: skip
    assert torch.all(s.cpu()[~expected_mask] == 0)


# ---------------------------------------------------------------- coarse to fine


def coarse_to_fine_reference(fine_corners, coarse_corners, features, level_diff):
    """Trilinear interpolation by corner index; missing coarse corners count as zero."""
    table = dict(zip(as_set_list(coarse_corners), features.cpu()))
    scale = 2**level_diff
    out = torch.zeros(len(fine_corners), features.shape[1])
    for n, idx in enumerate(as_set_list(fine_corners)):
        base = [v // scale for v in idx]
        frac = [(v % scale) / scale for v in idx]
        for d in itertools.product((0, 1), repeat=3):
            key = tuple(b + o for b, o in zip(base, d))
            if key in table:
                w = 1.0
                for o, f in zip(d, frac):
                    w *= f if o else 1 - f
                out[n] += w * table[key]
    return out


def test_interpolate_coarse_to_fine():
    center, scale = torch.zeros(3), torch.ones(3)
    g = torch.Generator().manual_seed(2)
    points = torch.rand(100, 3, generator=g) * 1.6 - 0.8
    coarse = CornerGrid(points.cuda(), center.cuda(), scale.cuda(), 3)
    fine = CornerGrid(points.cuda(), center.cuda(), scale.cuda(), 5)
    features = torch.randn(coarse.num_corners, 6, generator=g)
    keep = torch.rand(coarse.num_corners, generator=g) > 0.2  # missing corners count as zero
    codes, feats = coarse.codes[keep.cuda()], features[keep]
    out = ops.interpolate_coarse_to_fine(fine.codes, codes, feats.cuda(), 2).cpu()
    expected = coarse_to_fine_reference(fine.corners, coarse.corners[keep.cuda()], feats, 2)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def as_set_list(idx) -> list:
    return [tuple(int(v) for v in row) for row in idx.cpu()]


# ---------------------------------------------------------------- directions


def line_grid():
    """A thin tube of corners along x with the field along x (level 5, unit cube)."""
    x = torch.linspace(-0.9, 0.9, 200)
    points = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)
    grid = CornerGrid(points.cuda(), torch.zeros(3).cuda(), torch.ones(3).cuda(), 5)
    s = tensors.from_direction(torch.tensor([[1.0, 0.0, 0.0]])).repeat(grid.num_corners, 1)
    return grid, s


def line_strand(reverse: bool = False):
    x = torch.linspace(-0.7, 0.7, 60)
    strand = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)
    if reverse:
        strand = strand.flip(0)
    return strand.unsqueeze(0), torch.ones(1, 60)


@pytest.mark.parametrize("reverse", [False, True])
def test_resolve_directions_follows_the_strands(reverse):
    grid, s = line_grid()
    surface = torch.ones(grid.num_corners, dtype=torch.bool)
    strands, valid = line_strand(reverse)
    out = ops.resolve_directions(
        grid.codes, surface, s, strands, valid, (0, 0, 0), 1.0, 5, 10, num_threads=1
    )
    voted = out.votes > 0
    assert voted.sum() > 10
    sign = -1.0 if reverse else 1.0
    assert torch.all(out.field[voted, 0] * sign > 0.99)
    assert torch.all(out.confidences[voted] > 0)
    assert torch.isnan(out.confidences[~voted & (out.field.norm(dim=1) == 0)]).all()


def test_invalid_direction_strands():
    grid, s = line_grid()
    n = grid.num_corners
    field = torch.nn.functional.normalize(s[:, :3] * 0 + torch.tensor([1.0, 0.0, 0.0]), dim=-1)
    surface = torch.ones(n, dtype=torch.bool)
    forward, valid = line_strand()
    backward, _ = line_strand(reverse=True)
    far = forward + torch.tensor([0.0, 0.5, 0.5])  # no corner nearby: no confidence weight
    strands = torch.cat([forward, backward, far])
    invalid = ops.invalid_direction_strands(
        field, torch.ones(n), grid.codes, surface, strands, valid.repeat(3, 1), (0, 0, 0), 1.0, 5,
        num_threads=1,
    )  # fmt: skip
    assert invalid.tolist() == [False, True, True]


# ---------------------------------------------------------------- tracing

LEVEL = 5  # 32 cells per axis
SCALE = 0.016  # 1 mm cells
SCALP_K = 8  # corners at this height are on the scalp, below inside the head


def slab(top: int = 28, seeds=(16, 26), top_scalp: int = 0, scalp: bool = True):
    """Vertical field in a slab of cells (x, y in [8, 24), z in [4, top)) above a flat scalp
    (corners at height SCALP_K, and at ``top_scalp`` if given)."""
    ijk = torch.stack(
        torch.meshgrid(
            torch.arange(8, 24), torch.arange(8, 24), torch.arange(4, top), indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)
    centres = ((ijk.float() + 0.5) / 2 ** (LEVEL - 1) - 1.0) * SCALE
    grid = CornerGrid(centres.cuda(), torch.zeros(3).cuda(), torch.full((3,), SCALE).cuda(), LEVEL)
    n = grid.num_corners
    i, j, k = grid.corners.cpu().long().unbind(-1)
    s = tensors.from_direction(torch.tensor([[0.0, 0.0, 1.0]])).repeat(n, 1)
    # scalp corners whose cell lies inside the slab (at its border the field is cut off)
    inside = (i >= 8) & (i < 24) & (j >= 8) & (j < 24)
    on_scalp = (k == SCALP_K) & inside & scalp
    if top_scalp:
        on_scalp |= (k == top_scalp) & inside
    flags = (
        on_scalp.to(torch.uint8) * ops.ON_SCALP + (k < SCALP_K).to(torch.uint8) * ops.INSIDE_HEAD
    )
    normals = torch.zeros(n, 3)
    normals[on_scalp] = torch.tensor([0.0, 0.0, 1.0])
    seed_cells = ijk[(ijk[:, 2] >= seeds[0]) & (ijk[:, 2] < seeds[1])]
    surface = torch.sort(kal.ops.spc.points_to_morton(seed_cells.short().cuda()))[0]
    return grid, s, flags, normals, surface


def trace(grid, s, flags, normals, surface, **kwargs):
    kwargs.setdefault("num_threads", 1)
    return ops.trace_strands(
        grid.codes, flags, normals, s, surface, (0, 0, 0), SCALE, LEVEL, 50,
        grid.cell_diagonal() * 0.6, **kwargs,
    )  # fmt: skip


def split(result):
    return torch.split(result.points, result.counts.tolist())


def test_tracing_a_vertical_field():
    grid, s, flags, normals, surface = slab()
    result = trace(grid, s, flags, normals, surface)
    strands = split(result)
    assert len(strands) > 0
    cell = SCALE / 2 ** (LEVEL - 1)
    scalp_z = (SCALP_K / 2 ** (LEVEL - 1) - 1.0) * SCALE
    step = grid.cell_diagonal() * 0.6
    top_z = (28 / 2 ** (LEVEL - 1) - 1.0) * SCALE
    for strand in strands:
        # rooted in the scalp cells, one step apart, at least 6 mm, going up
        assert scalp_z - 1e-6 <= strand[0, 2] <= scalp_z + cell + 1e-6
        torch.testing.assert_close(
            (strand[1:] - strand[:-1]).norm(dim=-1), torch.full((len(strand) - 1,), step),
            atol=1e-6, rtol=1e-5,
        )  # fmt: skip
        assert (len(strand) - 1) * step >= 0.006
        assert torch.all(strand[1:, 2] > strand[:-1, 2])
        # straight, except where the cone search looks for field near the top of the slab
        lateral = (strand[:, :2] - strand[:1, :2]).norm(dim=-1)
        assert torch.all(lateral[strand[:, 2] < top_z - 3 * cell] < 1e-6)
        assert torch.all(lateral < 0.5 * cell)
    # the accepted strands cover the seeds: far fewer strands than seed cells
    assert len(strands) < len(surface) / 4


def test_tracing_is_reproducible_on_one_thread():
    data = slab()
    a, b = trace(*data), trace(*data, debug=True)
    assert torch.equal(a.points, b.points) and torch.equal(a.counts, b.counts)


@pytest.mark.parametrize(
    "case",
    [
        {"scalp": False},  # no end on the scalp: stray strands
        {"top_scalp": 24, "seeds": (16, 22)},  # both ends on the scalp: loops
        {"top": 13, "seeds": (9, 13)},  # at most 5 mm of field above the scalp: too short
    ],
)
def test_tracing_rejects(case):
    result = trace(*slab(**case))
    assert len(result.counts) == 0


def test_debug_setting_is_the_default():
    data = slab(top=14, seeds=(10, 14))
    try:
        ops.set_debug(True)
        with_debug = trace(*data)
    finally:
        ops.set_debug(False)
    assert torch.equal(with_debug.points, trace(*data).points)
