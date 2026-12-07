"""Polyscope views of the stages (optional, needs a display).

The viewer only reads the results of the stages and never changes them. In
``stitch-field`` and ``stitch-trace`` it is switched on by the ``viewer`` settings
(``--viewer.enabled true``); ``stitch-view <run folder>`` shows a finished run.

Views:

* the head mesh and the scalp;
* 2a: the hair surfels (centres, strand directions scaled by the surfels' length);
* 2b: the scene cube and the cells of the hair volume (at most ``max_points``);
* 2c, 2d: the field on the surface corners with its main directions; during the
  optimisation the current and the initial directions, the supervised strands of
  the current iteration ("live strands") and of the round's first iteration
  ("initial strands"), and the extruded root segments; afterwards the
  disambiguated directions;
* 3: the final strands, coloured by length.

During the optimisation the window is redrawn every iteration and the scene every
``every`` iterations and after every extrusion. "Pause" holds the optimisation
until "Continue" or "Step"; "Pause at updates" pauses after every scene update.
The main window loop at the end of a
tool runs until the window is closed.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Any, Dict, Optional, Sequence

import kaolin as kal
import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import torch
import trimesh
import yaml
from jaxtyping import Bool, Float
from strand_surfels.io import load_surfels_ply
from strand_surfels.model import quaternion_to_rotmat
from strand_surfels.rendering import Surfels
from strand_surfels.viewer import display_available
from torch import Tensor

from stitch import head, tensors
from stitch.io import FieldFile, RunPaths

logger = logging.getLogger(__name__)

#: Radii and vector lengths (metres).
POINT_RADIUS = 0.0004
STRAND_RADIUS = 0.0002
VECTOR_LENGTH = 0.002
VECTOR_RADIUS = 0.0003


def _np(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def strand_edges(count: int, vertices: int) -> np.ndarray:
    """Edges of ``count`` strands of ``vertices`` consecutive points each."""
    first = np.arange(count)[:, None] * vertices + np.arange(vertices - 1)[None, :]
    first = first.reshape(-1)
    return np.stack([first, first + 1], axis=1)


class StitchViewer:
    """Polyscope views of the stages (see the module documentation).

    Args:
        enabled: ``False`` for a viewer that does nothing; without a display (and
            without ``backend``) the viewer disables itself.
        up_dir: Polyscope up direction, e.g. ``z_up`` or ``neg_y_up``.
        every: optimisation iterations between scene updates.
        max_points: at most this many volume cells are shown.
        backend: Polyscope backend (``openGL_mock`` for tests without a display).
    """

    def __init__(
        self,
        enabled: bool = True,
        up_dir: str = "z_up",
        every: int = 200,
        max_points: int = 1_000_000,
        title: str = "STITCH",
        backend: Optional[str] = None,
    ):
        self.every = max(1, int(every))
        self.max_points = int(max_points)
        self.status: Dict[str, Any] = {}
        self._paused = False
        self._step = False
        self._pause_on_update = False
        self._backend = backend
        self.enabled = bool(enabled) and (backend is not None or display_available())
        if enabled and not self.enabled:
            logger.warning("No display available, the viewer is disabled")
        if self.enabled:
            ps.set_program_name(title)
            ps.set_ground_plane_mode("none")
            ps.set_up_dir(up_dir)
            ps.init(backend or "")
            ps.set_open_imgui_window_for_user_callback(True)
            ps.set_user_callback(self._ui)

    # ------------------------------------------------------------------ scene

    def head(self, mesh: trimesh.Trimesh, scalp: Optional[trimesh.Trimesh] = None) -> None:
        """The head mesh and the scalp."""
        if not self.enabled:
            return
        m = ps.register_surface_mesh("head", _np(mesh.vertices), np.asarray(mesh.faces))
        m.set_color((0.85, 0.75, 0.68))
        if scalp is not None:
            s = ps.register_surface_mesh("scalp", _np(scalp.vertices), np.asarray(scalp.faces))
            s.set_color((0.55, 0.35, 0.3))
            s.set_enabled(False)

    def surfels(self, name: str, surfels: Surfels) -> None:
        """Surfel centres with their strand directions (scaled by the surfel length)."""
        if not self.enabled:
            return
        directions = quaternion_to_rotmat(surfels.quats)[:, :, 0] * surfels.scales[:, :1]
        pc = ps.register_point_cloud(name, _np(surfels.means), radius=POINT_RADIUS / 2)
        pc.add_vector_quantity(
            "strand direction", _np(directions), vectortype="ambient", enabled=True
        )

    def box(self, name: str, lo: Sequence[float], hi: Sequence[float]) -> None:
        """An axis-aligned box (the scene cube)."""
        if not self.enabled:
            return
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        corners = np.array([[(hi if (i >> a) & 1 else lo)[a] for a in range(3)] for i in range(8)])
        edges = [(i, i | (1 << a)) for i in range(8) for a in range(3) if not (i >> a) & 1]
        ps.register_curve_network(name, corners, np.array(edges), radius=0.0005)

    def points(self, name: str, positions: Any, **vectors: Any) -> None:
        """A point cloud (at most ``max_points``, evenly strided) with direction vectors."""
        if not self.enabled:
            return
        positions = _np(positions)
        stride = max(1, -(-len(positions) // self.max_points))
        pc = ps.register_point_cloud(name, positions[::stride], radius=POINT_RADIUS)
        for i, (label, v) in enumerate(vectors.items()):
            pc.add_vector_quantity(
                label.replace("_", " "),
                _np(v)[::stride] * VECTOR_LENGTH,
                vectortype="ambient",
                radius=VECTOR_RADIUS,
                enabled=i == 0,
            )

    def field(
        self,
        name: str,
        positions: Float[Tensor, "C 3"],
        factors: Float[Tensor, "C 6"],
        initial: Optional[Float[Tensor, "C 6"]] = None,
    ) -> None:
        """Corners with the main directions of their Cholesky factors."""
        if not self.enabled:
            return
        vectors = {"orientation": tensors.main_direction(tensors.from_cholesky(factors.float()))}
        if initial is not None:
            vectors["initial orientation"] = tensors.main_direction(
                tensors.from_cholesky(initial.float())
            )
        self.points(name, positions, **vectors)

    def strands(
        self,
        name: str,
        strands: Float[Tensor, "S V 3"],
        valid: Optional[Bool[Tensor, "S V"]] = None,
        color_by_length: bool = False,
    ) -> None:
        """Strands of equal vertex count; ``valid`` masks out vertices."""
        if not self.enabled or len(strands) == 0:
            return
        x = _np(strands)
        s, v = x.shape[:2]
        edges = strand_edges(s, v)
        nodes = x.reshape(-1, 3)
        if valid is not None:
            ok = _np(valid).reshape(-1) > 0.5
            edges = edges[ok[edges[:, 0]] & ok[edges[:, 1]]]
        net = ps.register_curve_network(name, nodes, edges, radius=STRAND_RADIUS)
        if color_by_length:
            length = np.linalg.norm(np.diff(x, axis=1), axis=2).sum(1) * 100.0
            net.add_scalar_quantity(
                "length (cm)", np.repeat(length, v), defined_on="nodes", enabled=True
            )

    # --------------------------------------------------------------- progress

    def stage(self, text: str) -> None:
        """Shows the current stage and redraws."""
        self.status["stage"] = text
        self.tick()

    def optimization_hook(self, state: Dict[str, Any]) -> None:
        """Hook of :func:`stitch.field.optimize.optimize_field`."""
        if not self.enabled:
            return
        self.status.update(stage="2d optimisation", iteration=state["step"], **state["losses"])
        i, extruded = state["iteration"], state["extruded"]
        updated = i % self.every == 0 or extruded is not None
        if updated:
            with torch.no_grad():
                field = state["field"]
                mask = field.surface
                positions = field.grid.corner_positions()[mask]
                self.field("field", positions, state["smooth"][mask], field.factors[mask])
                self.strands("live strands", state["trajectories"], state["valid"])
                if i == 0:
                    self.strands("initial strands", state["trajectories"], state["valid"])
                if extruded is not None:
                    self.strands("extruded root segments", extruded)
        self.tick(pause=updated and self._pause_on_update)

    def tick(self, pause: bool = False) -> None:
        """Redraws once; blocks while paused."""
        if not self.enabled:
            return
        if pause:
            self._paused = True
        ps.frame_tick()
        while self._paused and not self._step:
            if ps.window_requests_close():
                self._paused = False
                break
            ps.frame_tick()
            time.sleep(0.01)
        self._step = False

    def run(self) -> None:
        """Shows the window until it is closed."""
        if not self.enabled:
            return
        self.status["stage"] = f"{self.status.get('stage', '')} (done)"
        if self._backend == "openGL_mock":  # no window that could be closed
            ps.frame_tick()
        else:
            ps.show()

    def _ui(self) -> None:
        for key, value in self.status.items():
            text = f"{value:.5g}" if isinstance(value, float) else str(value)
            psim.TextUnformatted(f"{key}: {text}")
        if psim.Button("Continue" if self._paused else "Pause"):
            self._paused = not self._paused
        psim.SameLine()
        if psim.Button("Step"):
            self._step = True
        _, self._pause_on_update = psim.Checkbox("Pause at updates", self._pause_on_update)


def field_positions(field: FieldFile, device: str = "cuda") -> Tensor:
    """World positions of the corners of a field file."""
    codes = torch.from_numpy(field.codes).to(device)
    points = kal.ops.spc.morton_to_points(codes).float()
    normalized = points / (2 ** (field.level - 1)) - 1.0
    return normalized * torch.from_numpy(field.scale).to(device) + torch.from_numpy(
        field.center
    ).to(device)


def show_run(run_dir: str, viewer: StitchViewer, strand_stride: int = 1) -> None:
    """Registers everything a run folder contains."""
    paths = RunPaths(run_dir)
    cfg: Dict[str, Any] = {}
    if os.path.exists(paths.config):
        with open(paths.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    head_cfg = cfg.get("head", {})
    if head_cfg.get("mesh") and os.path.exists(head_cfg["mesh"]):
        mesh = head.load_head_mesh(head_cfg["mesh"])
        scalp = None
        if head_cfg.get("scalp_dir"):
            scalp = head.load_scalp(mesh, head_cfg["scalp_dir"])
        viewer.head(mesh, scalp)
    if os.path.exists(paths.hair_surfels):
        # pylint: disable-next=import-outside-toplevel
        from stitch.field.surface import surfels_from_params

        viewer.surfels("hair surfels", surfels_from_params(load_surfels_ply(paths.hair_surfels)))
    if os.path.exists(paths.volume):
        # pylint: disable-next=import-outside-toplevel
        from stitch.field.volume import HairVolume

        volume = HairVolume.load(paths.volume)
        viewer.box("scene cube", volume.min_corner, volume.max_corner)
        viewer.points("hair volume", volume.centres())
    if os.path.exists(paths.field):
        field = FieldFile.load(paths.field)
        positions = field_positions(field)
        surface = torch.from_numpy(field.surface).to(positions.device)
        factors = torch.from_numpy(field.factors).to(positions.device)
        viewer.field("field (surface corners)", positions[surface], factors[surface])
        if field.directions is not None:
            d = torch.from_numpy(field.directions).to(positions.device)
            has = torch.norm(d, dim=1) > 1e-3
            viewer.points("disambiguated directions", positions[has], direction=d[has])
    if os.path.exists(paths.strands):
        strands = np.load(paths.strands)[:: max(1, strand_stride)]
        viewer.strands("strands", strands, color_by_length=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line entry point (``stitch-view``)."""
    parser = argparse.ArgumentParser(description="Show the results of a STITCH run.")
    parser.add_argument("run", help="run folder (<stage-1 run>/stitch/<name>)")
    parser.add_argument("--up-dir", default=None, help="e.g. z_up, neg_y_up (default: config)")
    parser.add_argument("--every", type=int, default=1, help="show every n-th strand")
    parser.add_argument("--max-points", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    up_dir = args.up_dir
    paths = RunPaths(args.run)
    if up_dir is None and os.path.exists(paths.config):
        with open(paths.config, encoding="utf-8") as f:
            up_dir = (yaml.safe_load(f) or {}).get("viewer", {}).get("up_dir")
    viewer = StitchViewer(True, up_dir or "z_up", max_points=args.max_points)
    if not viewer.enabled:
        raise SystemExit("The viewer could not be started (no display?)")
    show_run(args.run, viewer, args.every)
    viewer.run()


if __name__ == "__main__":
    main()
