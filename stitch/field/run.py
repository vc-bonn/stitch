"""stitch-field: stage 2, from the stage-1 surfels to the optimised field.

Example (synthetic scene)::

    stitch-field --data.dataset data/jewfro \\
        --data.stage1_ply output/jewfro/run1/point_cloud/iteration_15000/point_cloud.ply \\
        --head.mesh <head fit>/mesh_final.obj --head.depth_dir <head fit>/depth \\
        --head.scalp_dir <head fit repository>/assets --name paper

The settings of the paper's scenes are added with ``--config configs/stitch.yaml
--config configs/scenes/<scene>.yaml``; real captures can add ``--head.scan_depth_dir``.
The results go to ``<stage-1 run>/stitch/<name>``
(``--run`` sets another folder); see :mod:`stitch.io` for the files. ``--from``
restarts from a later sub-stage and reuses the outputs of the earlier ones.

Sub-stages: 2a hair surfels (:mod:`stitch.field.surface`), 2b hair volume
(:mod:`stitch.field.volume`), 2c initial field (:mod:`stitch.field.initialize`), 2d
optimisation (:mod:`stitch.field.optimize`).
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from strand_surfels.config import save_config
from strand_surfels.io import load_surfels_ply
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from stitch import config, head, ops
from stitch.field import initialize, optimize, surface, volume
from stitch.grid import CornerGrid
from stitch.io import FieldFile, RunPaths, default_run_dir, write_json
from stitch.viewer import StitchViewer
from stitch.visibility import load_views

logger = logging.getLogger(__name__)

STAGES = ("surface", "volume", "field")


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_viewer(cfg: Dict[str, Any]) -> StitchViewer:
    """The viewer of the ``viewer`` settings (does nothing unless enabled)."""
    v = cfg["viewer"]
    return StitchViewer(v["enabled"], v["up_dir"], v["every"], v["max_points"])


class ProgressHook:
    """Progress bar of the optimisation (one per round)."""

    def __init__(self, iterations: int, rounds: int, enabled: bool = True):
        self.iterations = iterations
        self.rounds = rounds
        self.enabled = enabled
        self.progress: Optional[tqdm] = None
        self.round = 0

    def __call__(self, state: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        if state["iteration"] == 0:
            if self.progress is not None:
                self.progress.close()
            self.round += 1
            self.progress = tqdm(total=self.iterations, desc=f"2d round {self.round}/{self.rounds}")
        assert self.progress is not None
        losses = state["losses"]
        self.progress.set_postfix(
            total=f"{losses['total']:.4f}", fidelity=f"{losses['fidelity']:.4f}"
        )
        self.progress.update(1)
        if state["iteration"] == self.iterations - 1:
            self.progress.close()
            self.progress = None


def run_field(  # pylint: disable=too-many-branches
    cfg: Dict[str, Any],
    run_dir: str,
    start: str = "surface",
    viewer: Optional[StitchViewer] = None,
    progress: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Stage 2 into ``run_dir`` (see the module documentation); returns the statistics.

    Draws from PyTorch's global generator in 2c only (the roots), after the
    caller has seeded it.
    """
    viewer = viewer or StitchViewer(enabled=False)
    paths = RunPaths(run_dir)
    os.makedirs(paths.field_dir, exist_ok=True)
    data, head_cfg = cfg["data"], cfg["head"]
    stats: Dict[str, Any] = {"seconds": {}}
    mesh = head.load_head_mesh(head_cfg["mesh"])
    scalp = head.load_scalp(mesh, head_cfg["scalp_dir"])
    viewer.head(mesh, scalp)

    views = None
    if start in ("surface", "volume"):
        views = load_views(data["dataset"], data["calibration"], data["hair_dir"])
    t0 = time.perf_counter()
    if start == "surface":
        viewer.stage("2a hair surfels")
        stats["surface"] = surface.select_hair_surfels(
            data["stage1_ply"], views, paths.hair_surfels, cfg["surface"], device, progress
        )
        stats["seconds"]["surface"] = time.perf_counter() - t0
        logger.info("2a: %d hair surfels", stats["surface"]["kept"])
    hair = surface.surfels_from_params(load_surfels_ply(paths.hair_surfels), device)
    viewer.surfels("hair surfels", hair)

    t0 = time.perf_counter()
    if start in ("surface", "volume"):
        viewer.stage("2b hair volume")
        stage1 = surface.surfels_from_params(load_surfels_ply(data["stage1_ply"]), device)
        depths = volume.view_depths(
            views, stage1, head_cfg["depth_dir"], head_cfg["scan_depth_dir"], progress
        )
        del stage1, views
        torch.cuda.empty_cache()
        vstats: Dict[str, int] = {}
        hair_volume = volume.build_volume(hair, mesh, depths, cfg["volume"], progress=progress,
                                          stats=vstats)  # fmt: skip
        del depths
        hair_volume.save(paths.volume)
        stats["volume"] = vstats
        stats["seconds"]["volume"] = time.perf_counter() - t0
        logger.info("2b: %d fine cells", len(hair_volume.cells))
    hair_volume = volume.HairVolume.load(paths.volume)
    viewer.box("scene cube", hair_volume.min_corner, hair_volume.max_corner)
    viewer.points("hair volume", hair_volume.centres())

    # 2c
    t0 = time.perf_counter()
    viewer.stage("2c initial field")
    field_cfg = cfg["field"]
    scalp_v = torch.from_numpy(np.asarray(scalp.vertices)).float().to(device)
    scalp_f = torch.from_numpy(np.asarray(scalp.faces)).to(torch.int64).to(device)
    roots, normals = head.sample_scalp(scalp_v, scalp_f, int(cfg["scalp"]["roots"]))
    normals = head.bend_normals(normals, cfg["scalp"])
    center, scale = initialize.grid_frame(hair_volume.min_corner, hair_volume.max_corner)
    cells = torch.from_numpy(hair_volume.centres()).float().to(device)
    grid = CornerGrid(
        torch.cat([cells, scalp_v, roots]),
        torch.from_numpy(center).to(device),
        torch.from_numpy(scale).to(device),
        int(field_cfg["depth"]),
    )
    del cells
    field = initialize.initialize_field(
        grid, hair, roots, normals, scalp_v, scalp_f, field_cfg, cfg["scalp"]
    )
    stats["seconds"]["initialize"] = time.perf_counter() - t0
    stats["field"] = {"corners": grid.num_corners, "surface_corners": int(field.surface.sum())}
    logger.info("2c: %d corners, %d on the surface", grid.num_corners, int(field.surface.sum()))
    viewer.field(
        "initial field", grid.corner_positions()[field.surface], field.factors[field.surface]
    )

    # 2d
    t0 = time.perf_counter()
    viewer.stage("2d optimisation")
    rounds = len(optimize.round_thresholds(field_cfg["supervision_threshold_optim"]))
    hooks = [ProgressHook(int(field_cfg["iterations"]), rounds, progress)]
    if viewer.enabled:
        hooks.append(viewer.optimization_hook)
    writer = SummaryWriter(paths.field_dir)
    try:
        directions, round_stats = optimize.optimize_field(
            field, roots, normals, field_cfg, writer, hooks
        )
    finally:
        writer.close()
    stats["seconds"]["optimize"] = time.perf_counter() - t0
    stats["rounds"] = round_stats
    stats["field"]["surface_corners_final"] = int(field.surface.sum())
    FieldFile(
        grid.codes.cpu().numpy(),
        field.factors.cpu().numpy(),
        field.surface.cpu().numpy(),
        center,
        scale,
        grid.level,
        directions.field.numpy(),
        directions.confidences.numpy(),
    ).save(paths.field)
    write_json(paths.field_stats, stats)
    viewer.field("field", grid.corner_positions()[field.surface], field.factors[field.surface])
    viewer.stage("stage 2 done")
    return stats


def main(argv: Optional[List[str]] = None) -> None:
    """Command line entry point (``stitch-field``)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--config",
        action="append",
        help=f"settings file, repeatable, later ones override (default: {config.DEFAULT_CONFIG})",
    )
    known, _ = pre.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], parents=[pre])
    parser.add_argument("--name", default="default", help="run name (<stage-1 run>/stitch/<name>)")
    parser.add_argument("--run", help="run folder (instead of the one given by --name)")
    parser.add_argument(
        "--from",
        dest="start",
        choices=STAGES,
        default="surface",
        help="first sub-stage to run (the earlier outputs must exist)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", help="no progress bars")
    cfg, args = config.load_config(known.config or [config.DEFAULT_CONFIG], argv, parser)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.require(cfg, "data.stage1_ply", "head.mesh", "head.scalp_dir")
    if args.start in ("surface", "volume"):
        config.require(cfg, "data.dataset", "head.depth_dir")
    run_dir = args.run or default_run_dir(cfg["data"]["stage1_ply"], args.name)
    os.makedirs(run_dir, exist_ok=True)
    save_config(RunPaths(run_dir).config, cfg)
    logger.info("run folder %s", run_dir)
    ops.set_debug(cfg["debug"])
    seed_everything(args.seed)
    viewer = make_viewer(cfg)
    run_field(cfg, run_dir, args.start, viewer, not args.quiet)
    viewer.run()


if __name__ == "__main__":
    main()
