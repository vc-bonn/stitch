"""Settings (layered files, defaults, overrides) and the files of a run folder."""

# pylint: disable=missing-function-docstring

import argparse
import json
import os

import numpy as np
import pytest
import torch
import yaml
from strand_surfels.config import load_yaml

from stitch import config, io

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_yaml(path, data) -> str:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return str(path)


# ---------------------------------------------------------------- settings


def test_complete_fills_the_defaults():
    cfg = config.complete({"field": {"iterations": 5}})
    assert cfg["field"]["iterations"] == 5
    defaults = config.defaults()
    assert cfg["field"]["learning_rate"] == defaults["field"]["learning_rate"]
    assert cfg["tracing"] == defaults["tracing"]
    assert set(cfg) == set(defaults)


def test_unknown_settings_are_an_error():
    with pytest.raises(ValueError, match="field.iteration"):
        config.complete({"field": {"iteration": 5}})
    with pytest.raises(ValueError, match="tracer"):
        config.complete({"tracer": {}})


def test_update_is_recursive_and_copies():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 2}
    out = config.update(base, {"a": {"b": 3}})
    assert out == {"a": {"b": 3, "c": [1, 2]}, "d": 2}
    out["a"]["c"].append(3)
    assert base["a"]["c"] == [1, 2]


def test_load_config_layers_files_and_overrides(tmp_path):
    first = write_yaml(tmp_path / "a.yaml", {"field": {"iterations": 10}, "data": {"dataset": "x"}})
    second = write_yaml(tmp_path / "b.yaml", {"field": {"iterations": 20}})
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="run")
    cfg, args = config.load_config(
        [first, second], ["--field.learning_rate", "0.5", "--name", "n"], parser
    )
    assert cfg["field"]["iterations"] == 20
    assert cfg["field"]["learning_rate"] == 0.5
    assert cfg["data"]["dataset"] == "x"
    assert args.name == "n"


def test_require():
    cfg = config.complete({"data": {"dataset": "d"}})
    config.require(cfg, "data.dataset")
    with pytest.raises(SystemExit, match="head.mesh"):
        config.require(cfg, "data.dataset", "head.mesh")


def _scene(name):
    path = os.path.join(REPO, "configs", "scenes", f"{name}.yaml")
    return config.complete(config.update(load_yaml(config.DEFAULT_CONFIG), load_yaml(path)))


def test_shipped_configs():
    paper = config.complete(load_yaml(os.path.join(REPO, "configs", "stitch.yaml")))
    assert paper == config.complete(load_yaml(config.DEFAULT_CONFIG))
    assert not paper["viewer"]["enabled"] and not paper["debug"]
    # jewfro: every listed value equals the default
    assert _scene("jewfro") == paper
    real = _scene("epp420_ava256")
    assert real["tracing"]["steps"] == 500 and real["field"]["trace_steps"] == 250
    assert real["surface"]["max_anisotropy"] == 0.5
    assert real["scalp"]["gravity"] == [0.0, 1.0, 0.0]
    assert real["scalp"]["backward_bend"] == 0.0
    assert real["viewer"]["up_dir"] == "neg_y_up"


# ---------------------------------------------------------------- run folders


def test_run_paths():
    p = io.RunPaths("/r")
    assert p.config == "/r/config.yaml"
    assert p.field == "/r/field/field.npz" and p.volume == "/r/field/volume.npz"
    assert p.hair_surfels == "/r/field/hair_surfels.ply" and p.field_stats == "/r/field/stats.json"
    assert p.strands == "/r/strands/strands.npy" and p.raw_strands == "/r/strands/raw.npz"
    assert p.strands_config == "/r/strands/config.yaml"
    assert p.strands_stats == "/r/strands/stats.json"


def test_stage1_run_dir(tmp_path):
    ply = tmp_path / "run" / "point_cloud" / "iteration_15000" / "point_cloud.ply"
    assert io.stage1_run_dir(str(ply)) == str(tmp_path / "run")
    assert io.default_run_dir(str(ply), "a") == str(tmp_path / "run" / "stitch" / "a")
    other = tmp_path / "somewhere" / "cloud.ply"
    assert io.stage1_run_dir(str(other)) == str(tmp_path / "somewhere")


def test_write_json(tmp_path):
    io.write_json(str(tmp_path / "s.json"), {"a": 1, "b": [1.5]})
    with open(tmp_path / "s.json", encoding="utf-8") as f:
        assert json.load(f) == {"a": 1, "b": [1.5]}


@pytest.mark.parametrize("with_directions", [False, True])
def test_field_file_round_trip(tmp_path, with_directions):
    rng = np.random.default_rng(0)
    field = io.FieldFile(
        np.array([3, 8, 20], dtype=np.int64),
        rng.normal(size=(3, 6)).astype(np.float32),
        np.array([True, False, True]),
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        np.array([0.5, 0.5, 0.5], dtype=np.float32),
        8,
        rng.normal(size=(3, 3)).astype(np.float32) if with_directions else None,
        rng.random(3).astype(np.float32) if with_directions else None,
    )
    path = str(tmp_path / "field.npz")
    field.save(path)
    back = io.FieldFile.load(path)
    for name in ("codes", "factors", "surface", "center", "scale"):
        assert np.array_equal(getattr(back, name), getattr(field, name))
    assert back.level == 8
    assert (back.directions is not None) == with_directions
    if with_directions:
        assert np.array_equal(back.directions, field.directions)
        assert np.array_equal(back.confidences, field.confidences)
    assert back.rows_of(np.array([8, 3, 4, 21, 20])).tolist() == [1, 0, -1, -1, 2]


def test_to_numpy():
    t = torch.ones(2, requires_grad=True) * 2
    assert np.array_equal(io.to_numpy(t), np.array([2.0, 2.0]))
