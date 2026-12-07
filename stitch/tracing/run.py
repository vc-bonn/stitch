"""stitch-trace: stage 3, strands traced through the optimised field of a run.

Example::

    stitch-trace --run output/jewfro/run1/stitch/paper

Reads the run's settings (``config.yaml`` of ``stitch-field``), applies the
command-line overrides (e.g. ``--tracing.steps 500``) and writes the strands to
``strands/`` (see :mod:`stitch.io`).
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from strand_surfels.config import add_config_arguments, apply_overrides, load_yaml, save_config
from strand_surfels.data import load_calibration
from strand_surfels.io import load_surfels_ply

from stitch import config, head, ops
from stitch.field.run import make_viewer, seed_everything
from stitch.field.surface import surfels_from_params
from stitch.field.volume import HairVolume
from stitch.io import FieldFile, RunPaths, write_json
from stitch.tracing import postprocess, trace
from stitch.viewer import StitchViewer

logger = logging.getLogger(__name__)


def run_trace(
    cfg: Dict[str, Any],
    run_dir: str,
    viewer: Optional[StitchViewer] = None,
    progress: bool = True,
    device: str = "cuda",
    save_raw: bool = False,
) -> Dict[str, Any]:
    """Stage 3 of a run folder; returns the statistics. ``save_raw`` also writes the
    traced strands before post-processing (large).

    Draws from PyTorch's global generator (the octree roots, then the scalp
    samples), after the caller has seeded it.
    """
    viewer = viewer or StitchViewer(enabled=False)
    paths = RunPaths(run_dir)
    os.makedirs(paths.strands_dir, exist_ok=True)
    data, head_cfg, tcfg = cfg["data"], cfg["head"], cfg["tracing"]
    stats: Dict[str, Any] = {"seconds": {}}
    mesh = head.load_head_mesh(head_cfg["mesh"])
    scalp = head.load_scalp(mesh, head_cfg["scalp_dir"])
    viewer.head(mesh, scalp)
    cameras = load_calibration(os.path.join(data["dataset"], data["calibration"]))

    t0 = time.perf_counter()
    viewer.stage("3 fine field")
    field = FieldFile.load(paths.field)
    fine = trace.build_fine_field(
        HairVolume.load(paths.volume),
        field,
        surfels_from_params(load_surfels_ply(paths.hair_surfels), device),
        scalp,
        cameras,
        head_cfg["depth_dir"],
        tcfg,
        cfg["scalp"],
        device,
        progress,
    )
    stats["tracing_surfels"] = fine.n_surfels
    stats["fine_corners"] = fine.grid.num_corners
    stats["seed_cells"] = len(fine.seeds)
    stats["scalp_corners"] = int(((fine.flags & ops.ON_SCALP) > 0).sum())
    stats["inside_head_corners"] = int(((fine.flags & ops.INSIDE_HEAD) > 0).sum())
    stats["seconds"]["fine_field"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    viewer.stage("3 tracing")
    coarse = trace.coarse_directions(field) if tcfg["check_directions"] else None
    traced = trace.trace(fine, tcfg, coarse, verbose=progress)
    del fine
    torch.cuda.empty_cache()
    stats["seconds"]["trace"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    strands = postprocess.postprocess(traced.points, traced.counts, tcfg)
    stats["seconds"]["postprocess"] = time.perf_counter() - t0
    np.save(paths.strands, strands.numpy())
    if save_raw:
        np.savez(paths.raw_strands, points=traced.points.numpy(), counts=traced.counts.numpy())
    length = np.linalg.norm(np.diff(strands.numpy(), axis=1), axis=2).sum(1) * 100.0
    stats["strands"] = int(len(strands))
    stats["traced_points"] = int(traced.counts.sum())
    stats["length_cm"] = {
        "median": float(np.median(length)) if len(length) else 0.0,
        "p90": float(np.percentile(length, 90)) if len(length) else 0.0,
        "max": float(length.max()) if len(length) else 0.0,
    }
    write_json(paths.strands_stats, stats)
    logger.info("3: %d strands, median length %.1f cm", len(strands), stats["length_cm"]["median"])
    viewer.strands("strands", strands, color_by_length=True)
    viewer.stage("stage 3 done")
    return stats


def main(argv: Optional[List[str]] = None) -> None:
    """Command line entry point (``stitch-trace``)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--run", required=True, help="run folder of stitch-field")
    known, _ = pre.parse_known_args(argv)
    paths = RunPaths(known.run)
    if not os.path.exists(paths.config):
        raise SystemExit(f"{paths.config} not found (run stitch-field first)")
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], parents=[pre])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", help="no progress output")
    parser.add_argument(
        "--save-raw", action="store_true", help="also save the strands before post-processing"
    )
    cfg = config.complete(load_yaml(paths.config))
    add_config_arguments(parser, cfg)
    args = parser.parse_args(argv)
    cfg = apply_overrides(cfg, args)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.require(cfg, "data.dataset", "head.mesh", "head.depth_dir", "head.scalp_dir")
    os.makedirs(paths.strands_dir, exist_ok=True)
    save_config(paths.strands_config, cfg)
    ops.set_debug(cfg["debug"])
    seed_everything(args.seed)
    viewer = make_viewer(cfg)
    run_trace(cfg, known.run, viewer, not args.quiet, save_raw=args.save_raw)
    viewer.run()


if __name__ == "__main__":
    main()
