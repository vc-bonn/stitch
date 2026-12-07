"""Settings of the command line tools.

The settings are read from one or more YAML files, later files overriding earlier ones
(e.g. ``configs/stitch.yaml``, then a scene file of ``configs/scenes/``), completed
with the defaults of the modules, and every entry can be overridden on the command line
by its dotted name, e.g. ``--field.iterations 500`` (:mod:`strand_surfels.config`).
Unknown entries are an error, so that a misspelt setting is not silently ignored.
"""

from __future__ import annotations

import argparse
import copy
import os
from typing import Any, Dict, List, Optional, Sequence

from strand_surfels.config import add_config_arguments, apply_overrides, load_yaml
from strand_surfels.config import merge_defaults as _merge_defaults

from stitch import head
from stitch.field import initialize, optimize, surface, volume
from stitch.tracing import trace

#: The settings of the paper (synthetic scenes).
DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "stitch.yaml"
)

#: Inputs (``data`` section).
DATA_DEFAULTS: Dict[str, Any] = {
    "dataset": "",  # data/<scene>: calibration and hair masks
    "stage1_ply": "",  # <stage-1 run>/point_cloud/iteration_<i>/point_cloud.ply
    "calibration": "calibration.json",  # in the dataset folder
    "hair_dir": "hair",  # hair masks, in the dataset folder
}

#: Outputs of the head fit (``head`` section).
HEAD_DEFAULTS: Dict[str, Any] = {
    "mesh": "",
    "depth_dir": "",
    "scan_depth_dir": "",
    "scalp_dir": "",
}

#: Polyscope views of the stages (``viewer`` section).
VIEWER_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "up_dir": "z_up",
    "every": 200,
    "max_points": 1_000_000,
}


def defaults() -> Dict[str, Any]:
    """All settings with their default values."""
    return copy.deepcopy(
        {
            "data": DATA_DEFAULTS,
            "head": HEAD_DEFAULTS,
            "surface": surface.DEFAULTS,
            "volume": volume.DEFAULTS,
            "scalp": head.SCALP_DEFAULTS,
            "field": {**initialize.DEFAULTS, **optimize.DEFAULTS},
            "tracing": trace.DEFAULTS,
            "viewer": VIEWER_DEFAULTS,
            "debug": False,
        }
    )


def update(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of ``base`` with the entries of ``other`` (recursively for sections)."""
    out = copy.deepcopy(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _unknown(cfg: Dict[str, Any], ref: Dict[str, Any], prefix: str = "") -> List[str]:
    found = []
    for key, value in cfg.items():
        if key not in ref:
            found.append(prefix + key)
        elif isinstance(value, dict) and isinstance(ref[key], dict):
            found += _unknown(value, ref[key], f"{prefix}{key}.")
    return found


def complete(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """``cfg`` completed with the defaults; raises on unknown entries."""
    ref = defaults()
    unknown = _unknown(cfg, ref)
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(unknown)}")
    return _merge_defaults(cfg, ref)


def load_config(
    paths: Sequence[str],
    argv: Optional[List[str]] = None,
    parser: Optional[argparse.ArgumentParser] = None,
) -> tuple[Dict[str, Any], argparse.Namespace]:
    """Settings of the YAML files ``paths`` (in order) with the command line overrides
    of ``argv``; also returns the parsed arguments of ``parser`` (to which the override
    options are added)."""
    cfg: Dict[str, Any] = {}
    for path in paths:
        cfg = update(cfg, load_yaml(path))
    cfg = complete(cfg)
    parser = parser or argparse.ArgumentParser()
    add_config_arguments(parser, cfg)
    args = parser.parse_args(argv)
    return apply_overrides(cfg, args), args


def require(cfg: Dict[str, Any], *keys: str) -> None:
    """Raises if one of the dotted settings ``keys`` is empty."""
    missing = []
    for key in keys:
        node: Any = cfg
        for part in key.split("."):
            node = node[part]
        if not node:
            missing.append(key)
    if missing:
        raise SystemExit(
            "missing settings: "
            + ", ".join(missing)
            + " (set them in the config file or with --<section>.<name> on the command line)"
        )
