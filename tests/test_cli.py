"""stitch-field and stitch-trace on the toy scene: run folder, results, restart, viewer."""

# pylint: disable=missing-function-docstring,redefined-outer-name

import glob
import json
import os
import shutil

import numpy as np
import pytest
from conftest import write_config
from strand_surfels.io import load_surfels_ply
from toy_scene import CAP_Z, COAT, RADIUS

from stitch.config import DEFAULT_CONFIG
from stitch.field import run as field_run
from stitch.field.volume import HairVolume
from stitch.io import FieldFile, RunPaths
from stitch.tracing import run as trace_run
from stitch.viewer import StitchViewer

pytestmark = pytest.mark.cuda


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def copy_run(run: str, dest: str, parts=("config.yaml", "field")) -> str:
    os.makedirs(dest)
    for part in parts:
        src = os.path.join(run, part)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dest, part))
        else:
            shutil.copy(src, dest)
    return dest


def mock_viewer(cfg):
    return StitchViewer(cfg["viewer"]["enabled"], every=2, backend="openGL_mock")


def test_run_folder(toy_run):
    paths = RunPaths(toy_run)
    for path in (paths.config, paths.hair_surfels, paths.volume, paths.field, paths.field_stats,
                 paths.strands_config, paths.strands, paths.strands_stats):  # fmt: skip
        assert os.path.exists(path), path
    assert not os.path.exists(paths.raw_strands)  # only with --save-raw
    assert glob.glob(os.path.join(paths.field_dir, "events.out.tfevents.*"))


def test_stage2_results(toy_run, toy_scene):
    paths = RunPaths(toy_run)
    stats = read_json(paths.field_stats)
    # 2a: hair surfels of the coat only
    kept = load_surfels_ply(paths.hair_surfels)["xyz"]
    assert stats["surface"]["kept"] == len(kept) > 0.8 * toy_scene.n_hair_surfels
    assert stats["surface"]["long_removed"] == stats["surface"]["long_kept"] == 0  # 1.5 mm surfels
    assert np.all(np.linalg.norm(kept, axis=1) > RADIUS + COAT / 2)
    # 2b: cells between the scalp and the coat, outside the head (the head test of the
    # centres has a tolerance of one cell along the view rays)
    volume = HairVolume.load(paths.volume)
    r = np.linalg.norm(volume.centres(), axis=1)
    assert len(r) == stats["volume"]["fine_cells"] > 0
    assert np.all(r > RADIUS - 1.5 * volume.fine_cell_size)
    assert np.median(r) < RADIUS + COAT + volume.fine_cell_size
    # 2c / 2d: two rounds; extrusions add corners in the second round too
    field = FieldFile.load(paths.field)
    assert len(field.codes) == stats["field"]["corners"]
    assert np.all(np.diff(field.codes) > 0) and np.isfinite(field.factors).all()
    assert field.directions is not None
    rounds = stats["rounds"]
    assert len(rounds) == 2
    assert sum(e["new_corners"] for e in rounds[1]["extrusions"]) > 0
    assert stats["field"]["surface_corners_final"] > stats["field"]["surface_corners"]


def test_stage3_results(toy_run):
    paths = RunPaths(toy_run)
    stats = read_json(paths.strands_stats)
    strands = np.load(paths.strands)
    assert strands.shape == (stats["strands"], 20, 3) and len(strands) > 100
    assert stats["tracing_surfels"] == read_json(paths.field_stats)["surface"]["kept"]
    cell = HairVolume.load(paths.volume).max_corner - HairVolume.load(paths.volume).min_corner
    cell = cell[0] / 2**7
    roots = strands[:, 0]
    # rooted on the scalp, growing away from it
    assert np.all(np.abs(np.linalg.norm(roots, axis=1) - RADIUS) < 2 * cell)
    assert np.all(roots[:, 2] > CAP_Z - 2 * cell)
    tips = np.linalg.norm(strands[:, -1], axis=1)
    assert np.median(tips) > RADIUS + COAT / 2


def test_restart_from_the_field(toy_run, tmp_path):
    run = copy_run(toy_run, str(tmp_path / "restart"))
    before = read_json(os.path.join(toy_run, "field", "stats.json"))
    field_run.main(["--config", os.path.join(run, "config.yaml"), "--run", run, "--from", "field",
                    "--quiet", "--field.iterations", "2"])  # fmt: skip
    after = read_json(RunPaths(run).field_stats)
    assert "surface" not in after and "volume" not in after
    # the roots are the first random draws after the seed: same initial field
    assert after["field"]["corners"] == before["field"]["corners"]
    assert after["field"]["surface_corners"] == before["field"]["surface_corners"]
    assert after["rounds"][0]["iterations"] == 2


def test_viewer_does_not_change_the_results(toy_scene, toy_run, tmp_path, monkeypatch):
    ps = pytest.importorskip("polyscope")
    monkeypatch.setattr(field_run, "make_viewer", mock_viewer)
    monkeypatch.setattr(trace_run, "make_viewer", mock_viewer)
    tiny = write_config(str(tmp_path / "tiny.yaml"), toy_scene, viewer={"enabled": True})
    run = str(tmp_path / "viewed")
    field_run.main(["--config", DEFAULT_CONFIG, "--config", tiny, "--run", run, "--quiet"])
    ref, new = RunPaths(toy_run), RunPaths(run)
    with open(ref.hair_surfels, "rb") as a, open(new.hair_surfels, "rb") as b:
        assert a.read() == b.read()
    assert np.array_equal(HairVolume.load(ref.volume).cells, HairVolume.load(new.volume).cells)
    a, b = read_json(ref.field_stats), read_json(new.field_stats)
    assert a["field"]["corners"] == b["field"]["corners"]
    assert a["field"]["surface_corners"] == b["field"]["surface_corners"]
    # the optimisation hook drew the strands of the rounds
    assert ps.has_curve_network("live strands") and ps.has_curve_network("initial strands")
    assert ps.has_curve_network("extruded root segments")

    # stage 3 on the same field (one thread: reproducible), with the viewer and the raw strands
    traced = copy_run(toy_run, str(tmp_path / "traced"))
    trace_run.main(["--run", traced, "--quiet", "--save-raw", "--viewer.enabled", "true"])
    assert np.array_equal(np.load(ref.strands), np.load(RunPaths(traced).strands))
    raw = np.load(RunPaths(traced).raw_strands)
    assert raw["counts"].sum() == read_json(RunPaths(traced).strands_stats)["traced_points"]
    assert ps.has_curve_network("strands")
    ps.remove_all_structures()


def test_missing_and_unknown_settings(tmp_path):
    with pytest.raises(SystemExit, match="data.stage1_ply"):
        field_run.main(["--config", DEFAULT_CONFIG, "--run", str(tmp_path / "r")])
    with pytest.raises(SystemExit):  # misspelt setting: argparse error
        field_run.main(["--config", DEFAULT_CONFIG, "--field.iteration", "3"])
    with pytest.raises(SystemExit, match="stitch-field first"):
        trace_run.main(["--run", str(tmp_path / "empty")])
