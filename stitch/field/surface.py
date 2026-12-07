"""Stage 2a: the hair surfels of the stage-1 reconstruction.

With the criterion ``"votes"`` (the published method, default), a stage-1
surfel is kept if

1. it lies on the visible surface in at least one view: its depth is at most
   ``depth_tolerance`` behind the rendered median depth at its pixel;
2. among those views, the hair mask is set in at least as many as not
   (ties keep the surfel);
3. it is thin: ``scale_1 / scale_0 <= max_anisotropy`` (``scale_0`` along the
   strand). Round surfels have no reliable direction, and surfels stretched
   along their second axis lie across the strands;
4. it is short: ``scale_0 <= max_scale`` (the paper: 4 mm; 0: no limit). Long
   surfels in curly hair are mostly wide and cross several strands.

With ``long_max_anisotropy`` > 0 (a later addition, not part of the published
method), a surfel longer than ``max_scale`` is kept anyway if
``scale_1 / scale_0 <= long_max_anisotropy``: in straight hair the long
surfels are thin and follow the strands closely. Stage 3 uses only the surfels
up to its own limit (``tracing.max_surfel_scale``).

The criterion ``"labels"`` is a later addition, not part of the published
method: it uses the hair labels that stage 1 optimises per surfel (also a later
addition) instead of the votes of 2. A surfel is hair if its hair probability
``sigmoid(label)`` exceeds ``label_threshold``; with ``require_on_surface`` it
must also satisfy 1. Conditions 3 and 4 apply to both criteria.

The kept surfels are written with all their stage-1 parameters (in stage-1
order), including the hair labels if the file has them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch
from jaxtyping import Bool, Int
from strand_surfels.data import Camera
from strand_surfels.io import load_surfels_ply, save_surfels_ply
from strand_surfels.rendering import AUX_CHANNELS, Surfels
from torch import Tensor
from tqdm import tqdm

from stitch.visibility import Projection, View, project

MEDIAN_DEPTH = AUX_CHANNELS.index("median_depth")

#: Defaults of the ``surface`` section of the configuration.
DEFAULTS: Dict[str, Any] = {
    "criterion": "votes",  # or "labels" (later addition, see the module documentation)
    "depth_tolerance": 0.001,
    "max_anisotropy": 0.3,
    "max_scale": 0.004,  # length limit on scale_0 (0: none)
    "long_max_anisotropy": 0.0,  # > 0: longer surfels thinner than this are kept (later addition)
    "label_threshold": 0.5,  # labels: hair probability above this
    "require_on_surface": True,  # labels: also on the visible surface in a view
}
CRITERIA = ("votes", "labels")


@dataclass
class SurfaceVotes:
    """Per-surfel counts of the views in which the surfel is on the visible surface."""

    #: ... and the hair mask is set at its pixel
    on_hair: Int[Tensor, "N"]
    #: ... and the hair mask is not set
    off_hair: Int[Tensor, "N"]

    @property
    def seen(self) -> Bool[Tensor, "N"]:
        """On the visible surface in at least one view."""
        return (self.on_hair + self.off_hair) > 0


def render_median_depth(surfels: Surfels, camera: Camera) -> Tensor:
    """Median depth ``[H, W]`` of the surfels seen from ``camera`` (0 in the background)."""
    viewmat, K = camera.tensors(surfels.means.device)
    with torch.no_grad():
        out = surfels.render(viewmat, K, camera.width, camera.height)
    return out.aux[MEDIAN_DEPTH]


def surface_votes(
    surfels: Surfels,
    views: Sequence[View],
    depth_tolerance: float = DEFAULTS["depth_tolerance"],
    projector: Callable[[Tensor, Camera], Projection] = project,
    median_depth: Callable[[Surfels, Camera], Tensor] = render_median_depth,
    progress: bool = True,
) -> SurfaceVotes:
    """Counts, per surfel, the views where it is on the visible hair or other surface.

    ``projector`` and ``median_depth`` can be replaced by another projection and
    other depth maps.
    """
    means = surfels.means.detach()
    device = means.device
    on_hair = torch.zeros(len(means), dtype=torch.int32, device=device)
    off_hair = torch.zeros_like(on_hair)
    for view in tqdm(views, desc="hair surfels", disable=not progress):
        depth = median_depth(surfels, view.camera).to(device)
        proj = projector(means, view.camera)
        on_surface = proj.inside & ((proj.depth - proj.sample(depth)) < depth_tolerance)
        hair = proj.sample(view.hair_mask.to(device))
        on_hair += (on_surface & hair).int()
        off_hair += (on_surface & ~hair).int()
    return SurfaceVotes(on_hair, off_hair)


def hair_by_votes(votes: SurfaceVotes) -> Bool[Tensor, "N"]:
    """On the visible surface, and on hair in at least as many views as not."""
    return votes.seen & (votes.off_hair <= votes.on_hair)


def hair_by_labels(
    surfels: Surfels, label_threshold: float = DEFAULTS["label_threshold"]
) -> Bool[Tensor, "N"]:
    """Hair probability of the stage-1 hair labels above the threshold (later addition)."""
    if surfels.labels is None:
        raise ValueError("the stage-1 point cloud has no hair labels (criterion 'labels')")
    return surfels.labels.detach() > label_threshold


def thin(surfels: Surfels, max_anisotropy: float = DEFAULTS["max_anisotropy"]) -> Bool[Tensor, "N"]:
    """``scale_1 / scale_0 <= max_anisotropy`` (``scale_0`` along the strand)."""
    scales = surfels.scales.detach()
    return ~((scales[:, 1] / scales[:, 0]) > max_anisotropy)


def longer_than(surfels: Surfels, max_scale: float) -> Bool[Tensor, "N"]:
    """``scale_0 > max_scale`` (none if ``max_scale`` is 0)."""
    scales = surfels.scales.detach()
    if max_scale <= 0:
        return torch.zeros(len(scales), dtype=torch.bool, device=scales.device)
    return scales[:, 0] > max_scale


def short(
    surfels: Surfels,
    max_scale: float = DEFAULTS["max_scale"],
    long_max_anisotropy: float = DEFAULTS["long_max_anisotropy"],
) -> Bool[Tensor, "N"]:
    """``scale_0 <= max_scale``, or with ``long_max_anisotropy`` > 0 also
    ``scale_1 / scale_0 <= long_max_anisotropy`` (later addition)."""
    keep = ~longer_than(surfels, max_scale)
    if long_max_anisotropy > 0:
        keep |= thin(surfels, long_max_anisotropy)
    return keep


def hair_surfel_mask(  # pylint: disable=too-many-arguments
    surfels: Surfels,
    votes: Optional[SurfaceVotes],
    max_anisotropy: float = DEFAULTS["max_anisotropy"],
    criterion: str = DEFAULTS["criterion"],
    label_threshold: float = DEFAULTS["label_threshold"],
    require_on_surface: bool = DEFAULTS["require_on_surface"],
    max_scale: float = DEFAULTS["max_scale"],
    long_max_anisotropy: float = DEFAULTS["long_max_anisotropy"],
) -> Bool[Tensor, "N"]:
    """The surfels kept as hair surfels (see the module documentation).

    ``votes`` may be None only for the criterion ``"labels"`` without
    ``require_on_surface``.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"unknown criterion {criterion!r}, expected one of {CRITERIA}")
    if criterion == "votes" or require_on_surface:
        if votes is None:
            raise ValueError("this selection needs the surface votes")
    if criterion == "votes":
        keep = hair_by_votes(votes)
    else:
        keep = hair_by_labels(surfels, label_threshold)
        if require_on_surface:
            keep &= votes.seen
    return keep & thin(surfels, max_anisotropy) & short(surfels, max_scale, long_max_anisotropy)


def surfels_from_params(params: Dict[str, np.ndarray], device: str = "cuda") -> Surfels:
    """Activated surfels of raw stage-1 parameters (:func:`load_surfels_ply`)."""

    def t(key: str) -> Tensor:
        return torch.from_numpy(params[key]).to(device)

    return Surfels.from_raw(
        t("xyz"),
        t("rotation"),
        t("scaling"),
        t("opacity"),
        t("features_dc"),
        t("features_rest"),
        label=t("label") if "label" in params else None,
    )


def select_hair_surfels(
    stage1_ply: str,
    views: Sequence[View],
    out_ply: Optional[str] = None,
    cfg: Optional[Dict[str, float]] = None,
    device: str = "cuda",
    progress: bool = True,
) -> Dict[str, int]:
    """Stage 2a: selects the hair surfels of a stage-1 point cloud.

    Writes the kept surfels to ``out_ply`` (if given) and returns the counts
    (``None`` for counts that the chosen criterion does not compute).
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    params = load_surfels_ply(stage1_ply)
    surfels = surfels_from_params(params, device)
    votes = None
    if cfg["criterion"] == "votes" or cfg["require_on_surface"]:
        votes = surface_votes(surfels, views, cfg["depth_tolerance"], progress=progress)
    shaped = hair_surfel_mask(
        surfels,
        votes,
        cfg["max_anisotropy"],
        cfg["criterion"],
        cfg["label_threshold"],
        cfg["require_on_surface"],
        max_scale=0.0,
    )
    keep = shaped & short(surfels, cfg["max_scale"], cfg["long_max_anisotropy"])
    long = longer_than(surfels, cfg["max_scale"])
    if out_ply is not None:
        mask = keep.cpu().numpy()
        save_surfels_ply(out_ply, {k: v[mask] for k, v in params.items()})

    def count(mask: Optional[Tensor]) -> Optional[int]:
        return None if mask is None else int(mask.sum())

    labelled = (
        hair_by_labels(surfels, cfg["label_threshold"]) if surfels.labels is not None else None
    )
    return {
        "criterion": cfg["criterion"],
        "stage1_surfels": len(keep),
        "on_surface": count(None if votes is None else votes.seen),
        "hair_by_votes": count(None if votes is None else hair_by_votes(votes)),
        "hair_by_labels": count(labelled),
        "long_removed": int((shaped & ~keep).sum()),  # hair surfels longer than max_scale
        "long_kept": int((keep & long).sum()),  # ... kept as thin enough (long_max_anisotropy)
        "kept": int(keep.sum()),
    }
