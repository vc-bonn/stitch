"""Stage 2d: optimisation of the structure-tensor field.

The field is optimised in rounds. Each round runs ``iterations`` steps of:

1. the field ``x`` from its Sobolev parameter ``u`` (:mod:`stitch.field.solver`);
2. strands traced from the roots (:func:`stitch.field.tracer.trace`, at most
   ``max_kinks`` sharp turns);
3. supervision: strands with at least the round's share of their positions on
   surface corners, weighted around their first surface hit
   (:func:`stitch.field.losses.supervision`);
4. direction disambiguation (:func:`stitch.ops.resolve_directions`, at the
   start of the round and after every extrusion) and removal of the supervised
   strands that run against it (:func:`stitch.ops.invalid_direction_strands`);
5. loss ``fidelity_weight * fidelity + curvature + relay + sink`` and one
   ``AdamUniform`` step on ``u``;
6. when the strand loss has stabilised (:class:`StabilityMonitor`), extrusion of
   the strands whose first hit lies more than ``extrusion_window`` steps from
   the root: their root-ward extrapolations join the surface, the parameter and
   the optimiser state are reset on the new corners, and the round's
   supervision threshold rises by ``extrusion_window / 2 / trace_steps``.

The rounds start at ``supervision_threshold_optim`` and lower it by 0.1 while
it is positive (0.4, 0.3, 0.2, 0.1). After each round the field becomes the
fidelity target, on all surface corners including the extruded ones. An extrusion
is skipped when no strand has room for it. The TensorBoard events of all rounds
share one step counter.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

import torch
from jaxtyping import Float
from largesteps.optimize import AdamUniform
from torch import Tensor

from stitch import ops, tensors
from stitch.field import extrusion, losses, solver, tracer
from stitch.field.initialize import DEFAULTS as INIT_DEFAULTS
from stitch.field.initialize import Field

#: Defaults of the ``field`` section of the configuration (optimisation part).
DEFAULTS: Dict[str, Any] = {
    "supervision_threshold_optim": 0.4,  # first round; lowered by 0.1 per round
    "iterations": 1000,  # per round
    "learning_rate": 0.03,
    "fidelity_weight": 1.0,
    "smoothness": 0.2,  # sigma of the Sobolev parameterisation
    "solver_sweeps": 40,  # Jacobi sweeps per solve
    "max_kinks": 2,  # traced strands stop after this many sharp turns
    "sink_rate": 0.4,  # sink loss and extrusion: minimum rate towards the scalp
    "dilation_weight": 1000.0,  # height of the leading-edge pulse
    "dilation_sigma": 4.0,  # width of the leading-edge pulse (steps)
    "extrusion_window": 4,  # steps extrapolated per extrusion
    "stability_window": 50,  # iterations of the stability test
    "stability_cv": 0.001,  # stable below this coefficient of variation
    "stability_min_iterations": 0,
    "stability_patience": 400,  # extrude anyway after this many iterations
    "power_iterations": 3,  # main direction of a structure tensor
    "num_threads": 0,  # OpenMP threads of the direction disambiguation (0: default)
}

Hook = Callable[[Dict[str, Any]], None]


def round_thresholds(start: float) -> list[float]:
    """Supervision thresholds of the rounds: ``start`` lowered by 0.1 while positive."""
    thresholds = []
    while start > 0.0001:
        thresholds.append(start)
        start -= 0.1
    return thresholds


def start_next_round(field: Field) -> None:
    """The optimised field becomes the fidelity target on all surface corners."""
    field.initialized = field.surface.clone()  # a copy: extrusions extend only the surface
    field.target = field.factors.clone().detach()


def optimize_round(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    field: Field,
    roots: Float[Tensor, "N 3"],
    root_normals: Float[Tensor, "N 3"],
    threshold: float,
    cfg: Optional[Dict[str, Any]] = None,
    writer: Any = None,
    step: int = 0,
    hooks: Sequence[Hook] = (),
) -> tuple[ops.Directions, Dict[str, Any]]:
    """One round of the optimisation; updates ``field`` in place.

    Returns the last direction disambiguation and the round's statistics.
    """
    cfg = {**INIT_DEFAULTS, **DEFAULTS, **(cfg or {})}
    grid = field.grid
    steps = int(cfg["trace_steps"])
    window = int(cfg["extrusion_window"])
    sigma = cfg["smoothness"]
    if field.gradient_mask is None:
        field.gradient_mask = field.nonempty.float().unsqueeze(1)
    rows, cols = grid.adjacency()
    jacobi = solver.JacobiSolver(rows, cols, grid.num_corners, sigma, int(cfg["solver_sweeps"]))
    param = torch.nn.Parameter(solver.differential_parameter(field.factors, rows, cols, sigma))
    optimizer = AdamUniform([param], lr=cfg["learning_rate"])
    step_size = grid.cell_diagonal() * 0.3
    monitor = extrusion.StabilityMonitor(
        steps,
        cfg["stability_window"],
        cfg["stability_cv"],
        cfg["stability_min_iterations"],
        cfg["stability_patience"],
    )
    centre, scale = grid.center, grid.scale[0].item()
    events = 0
    disambiguate = True
    directions: Optional[ops.Directions] = None
    stats: Dict[str, Any] = {"extrusions": [], "thresholds": [threshold]}

    for i in range(int(cfg["iterations"])):
        smooth = solver.solve(param, jacobi, field.gradient_mask)
        trajectories, valid = tracer.trace(
            grid,
            smooth,
            roots,
            root_normals,
            steps,
            step_size,
            max_kinks=cfg["max_kinks"],
            power_iterations=cfg["power_iterations"],
        )
        supervised, hits, weights = losses.supervision(
            grid,
            field.surface,
            trajectories,
            threshold,
            cfg["dilation_weight"],
            cfg["dilation_sigma"],
        )
        if disambiguate:
            disambiguate = False
            directions = ops.resolve_directions(
                grid.codes,
                field.surface,
                tensors.from_cholesky(smooth),
                trajectories[supervised],
                valid[supervised],
                centre,
                scale,
                grid.level,
                steps,
                cfg["power_iterations"],
                num_threads=cfg["num_threads"],
            )
        invalid = ops.invalid_direction_strands(
            directions.field,
            directions.confidences,
            grid.codes,
            field.surface,
            trajectories[supervised],
            valid[supervised],
            centre,
            scale,
            grid.level,
            num_threads=cfg["num_threads"],
        )
        keep = torch.zeros_like(supervised).masked_scatter_(
            supervised, (~invalid).to(supervised.device)
        )
        s_traj, s_normals = trajectories[keep], root_normals[keep]
        s_valid, s_hits, s_weights = valid[keep], hits[keep], weights[keep]

        l_fidelity = losses.fidelity(smooth, field.target, field.initialized)
        l_kappa, l_relay, l_sink = losses.strand_losses(
            s_traj, s_normals, s_valid, s_hits, s_weights, cfg["sink_rate"]
        )
        l_strand = l_kappa + l_relay + l_sink
        total = cfg["fidelity_weight"] * l_fidelity + l_strand
        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        extruded = None
        with torch.no_grad():
            if monitor.update(l_strand.item()) != events:
                events = monitor.events
                first_hits = torch.argmax(s_hits.float(), dim=1)
                room = first_hits > window
                if room.any():
                    ghosts = extrusion.extrude(
                        s_traj[room],
                        first_hits[room],
                        s_normals[room],
                        step_size,
                        window,
                        cfg["sink_rate"],
                    )
                    reached = field.splat_strands(
                        ghosts, scale=cfg["strand_scale"], extend_surface=True
                    )
                    field.normalize_surface()
                    new = (~field.initialized) & reached
                    u_new = solver.differential_parameter(field.factors, rows, cols, sigma)
                    param[new] = u_new[new]
                    state = optimizer.state[param]
                    state["g1"][new] = 0.0
                    state["g2"][new] = 0.0
                    disambiguate = True
                    threshold += (window / 2) / steps
                    extruded = ghosts
                    stats["extrusions"].append(
                        {"iteration": i, "strands": int(room.sum()), "new_corners": int(new.sum())}
                    )
                    stats["thresholds"].append(threshold)
                else:
                    print("no strand has room to extrude")
                monitor.reset()

        if writer is not None:
            writer.add_scalar("Loss/Total", total.item(), step + i)
            writer.add_scalar("Loss/Fidelity", l_fidelity.item(), step + i)
            writer.add_scalar("Loss/Strand_Curvature", l_kappa.item(), step + i)
            writer.add_scalar("Loss/Strand_Steering", l_relay.item(), step + i)
            writer.add_scalar("Loss/Strand_Sink", l_sink.item(), step + i)
            writer.add_scalar("Loss/Grad mean", param.grad.mean(), step + i)
            writer.add_scalar("Loss/Grad max", param.grad.max(), step + i)
        for hook in hooks:
            hook(
                {
                    "iteration": i,
                    "step": step + i,
                    "field": field,
                    "smooth": smooth.detach(),
                    "trajectories": s_traj.detach(),
                    "valid": s_valid.detach(),
                    "extruded": extruded,
                    "directions": directions,
                    "losses": {
                        "total": total.item(),
                        "fidelity": l_fidelity.item(),
                        "curvature": l_kappa.item(),
                        "relay": l_relay.item(),
                        "sink": l_sink.item(),
                    },
                }
            )

    with torch.no_grad():
        field.factors = solver.solve(param, jacobi, field.gradient_mask).detach()
    stats["iterations"] = int(cfg["iterations"])
    return directions, stats


def optimize_field(  # pylint: disable=too-many-arguments
    field: Field,
    roots: Float[Tensor, "N 3"],
    root_normals: Float[Tensor, "N 3"],
    cfg: Optional[Dict[str, Any]] = None,
    writer: Any = None,
    hooks: Sequence[Hook] = (),
) -> tuple[ops.Directions, list[Dict[str, Any]]]:
    """Stage 2d: all rounds (see the module documentation); updates ``field``.

    Returns the direction disambiguation of the last round (computed at its
    start or after its last extrusion) and the statistics of every round.
    """
    cfg = {**INIT_DEFAULTS, **DEFAULTS, **(cfg or {})}
    rounds = []
    directions = None
    for k, threshold in enumerate(round_thresholds(cfg["supervision_threshold_optim"])):
        directions, stats = optimize_round(
            field, roots, root_normals, threshold, cfg, writer, k * int(cfg["iterations"]), hooks
        )
        rounds.append(stats)
        start_next_round(field)
    return directions, rounds
