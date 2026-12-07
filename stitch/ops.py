"""Operations of the compiled extension ``stitch._C``.

Grids are sparse octree levels described by sorted Morton codes (int64, the
codes of :func:`kaolin.ops.spc.points_to_morton`), a centre and a half size
``grid_scale``: level ``L`` has ``2^L`` cells per axis (cell size
``grid_scale / 2^(L-1)``), and corner ``(i, j, k)`` is the lower corner of cell
``(i, j, k)``. Structure tensors are
stored per corner as ``(xx, yy, zz, xy, xz, yz)``.

* GPU (CUDA tensors): :func:`surfel_cells`, :func:`splat_surfels`,
  :func:`interpolate_coarse_to_fine`.
* CPU (OpenMP; inputs are copied to the CPU if needed):
  :func:`resolve_directions`, :func:`invalid_direction_strands`,
  :func:`trace_strands`.

``debug=True`` checks the assertions inside the algorithms and synchronises the
device after every kernel, so that errors are reported where they happen. Its
default (``debug=None``) is set for all operations by :func:`set_debug` (the
``debug`` setting of the command line tools).
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Union

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from stitch._backend import _C

#: Bits of the fine-corner flags read by :func:`trace_strands`.
ON_SCALP = 1
INSIDE_HEAD = 16

#: Thread count of the tip-to-root tracing (the paper's results used 32).
DEFAULT_TRACE_THREADS = 32

Vector3 = Union[Tensor, Sequence[float]]


_STATE = {"debug": False}


def set_debug(enabled: bool) -> None:
    """Default of the ``debug`` argument of all operations."""
    _STATE["debug"] = bool(enabled)


def _debug(debug: Optional[bool]) -> bool:
    return _STATE["debug"] if debug is None else bool(debug)


def _vec3(v: Vector3) -> Tensor:
    return torch.as_tensor(v, dtype=torch.float32).detach().reshape(3).cpu().contiguous()


def _cpu(t: Tensor, dtype: torch.dtype) -> Tensor:
    return t.detach().to(device="cpu", dtype=dtype).contiguous()


def _surfel_args(
    means: Tensor, scales: Tensor, quats: Tensor, opacities: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        means.detach().float().contiguous(),
        scales.detach().float().contiguous(),
        quats.detach().float().contiguous(),
        opacities.detach().float().reshape(-1).contiguous(),
    )


def surfel_cells(
    means: Float[Tensor, "N 3"],
    scales: Float[Tensor, "N 2"],
    quats: Float[Tensor, "N 4"],
    opacities: Float[Tensor, "N"],
    min_corner: Vector3,
    cell_size: float,
    debug: Optional[bool] = None,
) -> Int[Tensor, "M 3"]:
    """Cells of a regular grid touched by each surfel.

    The grid has cubic cells of size ``cell_size`` with cell ``(0, 0, 0)``
    starting at ``min_corner``. A surfel touches a cell if its Gaussian (standard
    deviations ``(s0, s1, s1)`` along strand direction, second tangent and
    normal; opacity as amplitude) exceeds 0.01 at the cell centre. Cells are
    searched within ``3 s0`` (shrunk for opacities below 1) along each axis.

    Args:
        means, scales, quats, opacities: surfels on the GPU (activated values;
            quaternions ``(w, x, y, z)``, normalised here).
        min_corner: world position of the grid's minimum corner.
        cell_size: edge length of the cells.

    Returns:
        Integer cell indices (int32), one row per (surfel, cell) pair, in surfel
        order and within a surfel in z, y, x order; duplicates across surfels.
    """
    m, s, q, o = _surfel_args(means, scales, quats, opacities)
    corner = torch.as_tensor(min_corner, dtype=torch.float32).reshape(3)
    return _C.surfel_cells(m, s, q, o, corner, float(cell_size), _debug(debug))


def splat_surfels(
    means: Float[Tensor, "N 3"],
    scales: Float[Tensor, "N 2"],
    quats: Float[Tensor, "N 4"],
    opacities: Float[Tensor, "N"],
    grid_center: Vector3,
    grid_scale: float,
    level: int,
    corner_codes: Int[Tensor, "C"],
    tight: bool = False,
    debug: Optional[bool] = None,
) -> tuple[Bool[Tensor, "C"], Float[Tensor, "C 6"]]:
    """Structure tensors of the surfels on the corners of an octree level.

    Each corner gets the weighted mean of ``t tᵀ`` over the surfels whose
    Gaussian weight at the corner is at least 0.1 (``t`` = strand direction).
    The standard deviations are clamped from below to the cell size (to 0.4
    times the cell size with ``tight``) so that thin surfels still reach a
    corner.

    Args:
        means, scales, quats, opacities: surfels on the GPU.
        grid_center, grid_scale, level: the octree level.
        corner_codes: sorted Morton codes of the corners (int64, GPU).
        tight: smaller lower bound of the standard deviations.

    Returns:
        ``(mask, tensors)``: corners with a total weight above 0.001, and their
        tensors (zero elsewhere).
    """
    m, s, q, o = _surfel_args(means, scales, quats, opacities)
    mask, tensors = _C.splat_surfels(
        m,
        s,
        q,
        o,
        torch.as_tensor(grid_center, dtype=torch.float32).reshape(3),
        float(grid_scale),
        int(level),
        bool(tight),
        corner_codes.contiguous(),
        _debug(debug),
    )
    return mask.bool(), tensors


def interpolate_coarse_to_fine(
    fine_codes: Int[Tensor, "F"],
    coarse_codes: Int[Tensor, "C"],
    coarse_features: Float[Tensor, "C 6"],
    level_diff: int,
    debug: Optional[bool] = None,
) -> Float[Tensor, "F 6"]:
    """Trilinear interpolation of per-corner features to a finer level.

    Every fine corner interpolates the 8 corners of the coarse cell containing
    it (``level_diff`` levels up). Coarse corners missing from ``coarse_codes``
    contribute nothing; the remaining weights are not renormalised.

    Args:
        fine_codes, coarse_codes: sorted Morton codes (int64, GPU).
        coarse_features: features of the coarse corners (float32, GPU).
        level_diff: fine level minus coarse level.
    """
    return _C.interpolate_coarse_to_fine(
        fine_codes.contiguous(),
        coarse_codes.contiguous(),
        coarse_features.float(),
        level_diff,
        _debug(debug),
    )


class Directions(NamedTuple):
    """Result of :func:`resolve_directions` (CPU tensors)."""

    #: disambiguated direction per corner (zero where nothing voted)
    field: Float[Tensor, "N 3"]
    #: confidence per corner (NaN where nothing voted, see resolve_directions)
    confidences: Float[Tensor, "N"]
    #: number of votes per corner
    votes: Int[Tensor, "N"]
    #: propagation segments (only with keep_segments): vertices and counts
    segment_points: Float[Tensor, "P 3"]
    segment_counts: Int[Tensor, "S"]


def resolve_directions(
    corner_codes: Int[Tensor, "N"],
    surface: Bool[Tensor, "N"],
    s_grid: Float[Tensor, "N 6"],
    strands: Float[Tensor, "B V 3"],
    valid: Float[Tensor, "B V"],
    grid_center: Vector3,
    grid_scale: float,
    level: int,
    segment_steps: int,
    power_iterations: int = 3,
    keep_segments: bool = False,
    num_threads: int = 0,
    debug: Optional[bool] = None,
) -> Directions:
    """Signs of the field's directions from the traced strands.

    Voting: each strand segment between two valid vertices votes on the 8
    corners around its end vertex (surface corners only); the first vote sets a
    corner's reference direction, later ones count for or against it. The
    majority sets the sign, the confidence is ``|for - against| / votes``
    scaled by ``1 - exp(-votes / 20)`` (1 above 80 votes); corners without votes
    get NaN (0 / 0). Propagation: segments
    traced through the surface from every corner with confidence of at least
    0.1 (up to ``segment_steps`` cells each way) pass their confidence, decayed
    by 0.99 per step, to weaker aligned corners and flip those pointing
    backwards.

    The voting and propagation order depends on the threads; use
    ``num_threads=1`` for reproducible results.

    Args:
        corner_codes: sorted Morton codes of the corners.
        surface: corners taking part (surface and extruded corners).
        s_grid: structure tensors per corner.
        strands, valid: traced strands and per-vertex validity (>= 0.5).
        grid_center, grid_scale, level: the octree level.
        segment_steps: step limit of the propagation segments.
        power_iterations: of the main direction.
        keep_segments: also return the propagation segments (for viewing).
        num_threads: OpenMP threads (0: OpenMP's default).
    """
    out = _C.resolve_directions(
        _cpu(corner_codes, torch.int64),
        _cpu(surface, torch.uint8),
        _cpu(s_grid, torch.float32),
        _cpu(strands, torch.float32),
        _cpu(valid, torch.float32),
        _vec3(grid_center),
        float(grid_scale),
        int(level),
        int(segment_steps),
        int(power_iterations),
        bool(keep_segments),
        int(num_threads),
        _debug(debug),
    )
    return Directions(*out)


def invalid_direction_strands(
    field: Float[Tensor, "N 3"],
    confidences: Float[Tensor, "N"],
    corner_codes: Int[Tensor, "N"],
    surface: Bool[Tensor, "N"],
    strands: Float[Tensor, "B V 3"],
    valid: Float[Tensor, "B V"],
    grid_center: Vector3,
    grid_scale: float,
    level: int,
    num_threads: int = 0,
    debug: Optional[bool] = None,
) -> Bool[Tensor, "B"]:
    """Strands running against the disambiguated field.

    A strand is invalid if the confidence-weighted mean of ``cos(segment,
    field)`` over the surface corners around its valid vertices is below -0.2,
    or if it collects no confidence weight at all.
    """
    return _C.invalid_direction_strands(
        _cpu(field, torch.float32),
        _cpu(confidences, torch.float32),
        _cpu(corner_codes, torch.int64),
        _cpu(surface, torch.uint8),
        _cpu(strands, torch.float32),
        _cpu(valid, torch.float32),
        _vec3(grid_center),
        float(grid_scale),
        int(level),
        int(num_threads),
        _debug(debug),
    )


class Strands(NamedTuple):
    """Traced strands (CPU tensors), each from root to tip."""

    #: all vertices, strand after strand
    points: Float[Tensor, "P 3"]
    #: number of vertices per strand
    counts: Int[Tensor, "S"]


class CoarseDirections(NamedTuple):
    """The disambiguated coarse field for the direction check of :func:`trace_strands`."""

    codes: Int[Tensor, "C"]
    field: Float[Tensor, "C 3"]
    confidences: Float[Tensor, "C"]
    level: int


def trace_strands(
    corner_codes: Int[Tensor, "N"],
    corner_flags: Int[Tensor, "N"],
    corner_normals: Float[Tensor, "N 3"],
    s_grid: Float[Tensor, "N 6"],
    surface_codes: Int[Tensor, "M"],
    grid_center: Vector3,
    grid_scale: float,
    level: int,
    max_steps: int,
    step_size: float,
    coarse: Optional[CoarseDirections] = None,
    power_iterations: int = 3,
    num_threads: int = DEFAULT_TRACE_THREADS,
    verbose: bool = False,
    debug: Optional[bool] = None,
) -> Strands:
    """Traces the strands of the fine field (see ``stitch/csrc/tracing.cpp``).

    First tip to root from every surface cell (parallel; the accepted strands
    depend on the thread timing unless ``num_threads=1``), then root to tip
    from the scalp corners (one thread, ``2 * max_steps``). A strand is kept if
    exactly one end is on the scalp, it is at least 6 mm long after pruning its
    tip and cutting its part inside the head, and at most half of its surface
    cells are covered by earlier strands.

    Args:
        corner_codes: sorted Morton codes of the fine corners.
        corner_flags: per fine corner, :data:`ON_SCALP` and :data:`INSIDE_HEAD`.
        corner_normals: scalp normals per fine corner (used at scalp corners).
        s_grid: structure tensors per fine corner.
        surface_codes: sorted Morton codes of the surface cells (seeds).
        grid_center, grid_scale, level: the fine octree level.
        max_steps: step limit of the tip-to-root strands.
        step_size: Euler step length (world units).
        coarse: disambiguated coarse field; if given, strands disagreeing with
            it are dropped.
        power_iterations: of the main direction.
        num_threads: threads of the tip-to-root pass.
        verbose: print the progress.
    """
    if coarse is None:
        coarse = CoarseDirections(
            torch.zeros(0, dtype=torch.int64), torch.zeros(0, 3), torch.zeros(0), level
        )
    points, counts = _C.trace_strands(
        _cpu(corner_codes, torch.int64),
        _cpu(corner_flags, torch.uint8),
        _cpu(corner_normals, torch.float32),
        _cpu(s_grid, torch.float32),
        _cpu(surface_codes, torch.int64),
        _cpu(coarse.field, torch.float32),
        _cpu(coarse.confidences, torch.float32),
        _cpu(coarse.codes, torch.int64),
        _vec3(grid_center),
        float(grid_scale),
        int(level),
        int(coarse.level),
        int(max_steps),
        float(step_size),
        coarse.codes.numel() > 0,
        int(power_iterations),
        int(num_threads),
        verbose,
        _debug(debug),
    )
    return Strands(points, counts)


def openmp_max_threads() -> int:
    """OpenMP's default thread count in this process."""
    return int(_C.openmp_max_threads())
