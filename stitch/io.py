"""Files of a STITCH run.

A run lives inside the stage-1 run folder,
``<stage-1 run>/stitch/<name>/`` (:func:`default_run_dir`)::

    config.yaml           settings of stitch-field
    field/                stage 2
        hair_surfels.ply  2a: the hair surfels (stage-1 format)
        volume.npz        2b: the hair volume (HairVolume)
        field.npz         2c, 2d: the optimised field (FieldFile)
        stats.json        counts, per-round statistics, timings
        events.out.tfevents.*  TensorBoard logs of the optimisation
    strands/              stage 3
        config.yaml       settings of stitch-trace
        strands.npy       [S, V, 3] float32, root to tip
        raw.npz           traced strands before post-processing (points, counts;
                          only with stitch-trace --save-raw)
        stats.json

The optimised field is stored with the Morton codes of its corners, so that a
later stage can look the rows up by corner.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
from jaxtyping import Bool, Float, Int


@dataclass(frozen=True)
class RunPaths:
    """Paths of the files of a run folder (see the module documentation)."""

    root: str

    def _path(self, *parts: str) -> str:
        return os.path.join(self.root, *parts)

    @property
    def config(self) -> str:
        """Settings of stitch-field."""
        return self._path("config.yaml")

    @property
    def field_dir(self) -> str:
        """Stage-2 folder (also the TensorBoard log folder)."""
        return self._path("field")

    @property
    def hair_surfels(self) -> str:
        """Stage 2a output."""
        return self._path("field", "hair_surfels.ply")

    @property
    def volume(self) -> str:
        """Stage 2b output."""
        return self._path("field", "volume.npz")

    @property
    def field(self) -> str:
        """Stage 2c/2d output."""
        return self._path("field", "field.npz")

    @property
    def field_stats(self) -> str:
        """Statistics of stage 2."""
        return self._path("field", "stats.json")

    @property
    def strands_dir(self) -> str:
        """Stage-3 folder."""
        return self._path("strands")

    @property
    def strands_config(self) -> str:
        """Settings of stitch-trace."""
        return self._path("strands", "config.yaml")

    @property
    def strands(self) -> str:
        """Final strands."""
        return self._path("strands", "strands.npy")

    @property
    def raw_strands(self) -> str:
        """Traced strands before post-processing."""
        return self._path("strands", "raw.npz")

    @property
    def strands_stats(self) -> str:
        """Statistics of stage 3."""
        return self._path("strands", "stats.json")


def stage1_run_dir(stage1_ply: str) -> str:
    """The stage-1 run folder of a point cloud ``<run>/point_cloud/iteration_<i>/*.ply``
    (or the point cloud's folder if it is not laid out like that)."""
    folder = os.path.dirname(os.path.abspath(stage1_ply))
    parent = os.path.dirname(folder)
    if re.fullmatch(r"iteration_\d+", os.path.basename(folder)) and (
        os.path.basename(parent) == "point_cloud"
    ):
        return os.path.dirname(parent)
    return folder


def default_run_dir(stage1_ply: str, name: str) -> str:
    """``<stage-1 run>/stitch/<name>``."""
    return os.path.join(stage1_run_dir(stage1_ply), "stitch", name)


def write_json(path: str, data: Dict[str, Any]) -> None:
    """Writes a JSON file (indented)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


@dataclass
class FieldFile:
    """Contents of ``field/field.npz``."""

    #: Morton codes of the corners (sorted)
    codes: Int[np.ndarray, "C"]
    #: Cholesky factors of the structure tensors per corner
    factors: Float[np.ndarray, "C 6"]
    #: surface corners (surfels and extruded strands)
    surface: Bool[np.ndarray, "C"]
    #: octree frame: centre, half size per axis, level
    center: Float[np.ndarray, "3"]
    scale: Float[np.ndarray, "3"]
    level: int
    #: disambiguated directions and their confidences (last disambiguation)
    directions: Optional[Float[np.ndarray, "C 3"]] = None
    confidences: Optional[Float[np.ndarray, "C"]] = None

    def save(self, path: str) -> None:
        """Writes the field to an ``.npz`` file."""
        extra = {}
        if self.directions is not None:
            extra = {"directions": self.directions, "confidences": self.confidences}
        np.savez(
            path,
            codes=self.codes,
            factors=self.factors,
            surface=self.surface,
            center=self.center,
            scale=self.scale,
            level=self.level,
            **extra,
        )

    @classmethod
    def load(cls, path: str) -> "FieldFile":
        """Reads a field written by :meth:`save`."""
        d = np.load(path)
        return cls(
            d["codes"],
            d["factors"],
            d["surface"],
            d["center"],
            d["scale"],
            int(d["level"]),
            d["directions"] if "directions" in d else None,
            d["confidences"] if "confidences" in d else None,
        )

    def rows_of(self, codes: Int[np.ndarray, "K"]) -> Int[np.ndarray, "K"]:
        """Rows of the corners with the given codes, -1 for corners not in the field."""
        idx = np.searchsorted(self.codes, codes).clip(0, len(self.codes) - 1)
        return np.where(self.codes[idx] == codes, idx, -1)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    """A detached CPU copy of a tensor as a numpy array."""
    return t.detach().cpu().numpy()
