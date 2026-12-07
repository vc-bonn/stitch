"""The sparse corner grid (kaolin octree) against brute-force references."""

# pylint: disable=missing-function-docstring,redefined-outer-name

import itertools

import pytest
import torch

from stitch.grid import CornerGrid

pytestmark = pytest.mark.cuda

CENTER = torch.tensor([0.1, -0.2, 0.3])
SCALE = torch.tensor([0.5, 0.5, 0.5])
LEVEL = 4


def as_set(idx: torch.Tensor) -> set:
    return {tuple(int(v) for v in row) for row in idx.cpu()}


@pytest.fixture(scope="module")
def grid_and_points():
    g = torch.Generator().manual_seed(0)
    points = (torch.rand(300, 3, generator=g) * 1.8 - 0.9) * SCALE + CENTER
    grid = CornerGrid(points.cuda(), CENTER.cuda(), SCALE.cuda(), LEVEL)
    return grid, points.cuda()


def brute_force_cells(points: torch.Tensor, level: int) -> torch.Tensor:
    normalized = (points.cpu() - CENTER) / SCALE
    return torch.floor((normalized + 1.0) / 2.0 * 2**level).long().clamp(0, 2**level - 1)


def corners_of(cells: torch.Tensor) -> set:
    return {
        (x + dx, y + dy, z + dz)
        for x, y, z in as_set(cells)
        for dx, dy, dz in itertools.product((0, 1), repeat=3)
    }


def test_cells_and_corners(grid_and_points):
    grid, points = grid_and_points
    cells = brute_force_cells(points, LEVEL)
    assert as_set(grid.cells) == as_set(cells)
    assert as_set(grid.corners) == corners_of(cells)
    assert grid.num_corners == len(grid.corners) == len(grid.codes)
    assert torch.all(grid.codes[1:] > grid.codes[:-1])  # sorted, unique


def test_corner_codes_at_a_coarser_level(grid_and_points):
    grid, points = grid_and_points
    parents = brute_force_cells(points, LEVEL - 1)
    codes = grid.corner_codes_at(LEVEL - 1)
    import kaolin as kal  # pylint: disable=import-outside-toplevel

    expected = kal.ops.spc.points_to_morton(
        torch.tensor(sorted(corners_of(parents)), dtype=torch.int16, device="cuda")
    )
    assert torch.equal(codes, torch.sort(expected)[0])


def test_corner_positions_and_lookup(grid_and_points):
    grid, _ = grid_and_points
    pos = grid.corner_positions()
    expected = (grid.corners.float() / 2 ** (LEVEL - 1) - 1.0) * SCALE.cuda() + CENTER.cuda()
    torch.testing.assert_close(pos, expected)
    n = grid.num_corners
    assert torch.equal(grid.find_corners(pos), torch.arange(n, device="cuda"))
    assert torch.equal(grid.find_corners(grid.corners), torch.arange(n, device="cuda"))
    # nearest corner: a small offset still finds the same corner
    shifted = pos + 0.2 * SCALE.cuda() / 2 ** (LEVEL - 1)
    assert torch.equal(grid.find_corners(shifted), torch.arange(n, device="cuda"))
    missing = torch.tensor([[2**LEVEL, 2**LEVEL, 2**LEVEL]], dtype=torch.int16, device="cuda")
    if tuple(missing[0].tolist()) not in as_set(grid.corners):
        assert grid.find_corners(missing).item() == -1
    with pytest.raises(ValueError):
        grid.find_corners(pos.double())


def test_cell_diagonal(grid_and_points):
    grid, _ = grid_and_points
    expected = float(torch.norm(SCALE) / 2 ** (LEVEL - 1))
    assert grid.cell_diagonal() == pytest.approx(expected, rel=1e-6)


def test_interpolation_is_exact_for_linear_features(grid_and_points):
    grid, points = grid_and_points
    g = torch.Generator().manual_seed(1)
    A = torch.randn(6, 3, generator=g).cuda()
    b = torch.randn(6, generator=g).cuda()
    features = grid.corner_positions() @ A.T + b
    values, parent = grid.interpolate(features, points)
    assert parent.all()
    torch.testing.assert_close(values, points @ A.T + b, atol=1e-5, rtol=1e-5)


def test_adjacency(grid_and_points):
    grid, _ = grid_and_points
    rows, cols = grid.adjacency()
    diff = (grid.corners[rows] - grid.corners[cols]).abs().sum(-1)
    assert torch.all(diff == 1)
    pairs = set(zip(rows.tolist(), cols.tolist()))
    assert pairs == {(j, i) for i, j in pairs}
    corners = as_set(grid.corners)
    expected = sum(
        (x + dx, y + dy, z + dz) in corners
        for x, y, z in corners
        for dx, dy, dz in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    )
    assert len(pairs) == expected
