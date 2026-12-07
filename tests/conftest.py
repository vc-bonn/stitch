"""Shared fixtures: the toy scene, one run of both stages on it, headless Polyscope."""

# pylint: disable=redefined-outer-name

import os

import pytest
import torch
import yaml
from toy_scene import ToyScene, make_toy_scene, tiny_config


def pytest_collection_modifyitems(config, items):  # pylint: disable=unused-argument
    """Skips the tests marked ``cuda`` without a GPU."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA is required")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


def write_config(path: str, scene: ToyScene, **sections) -> str:
    """The tiny settings of the toy scene (plus ``sections``) as a YAML file."""
    cfg = tiny_config()
    cfg.update(scene.config())
    for name, values in sections.items():
        cfg.setdefault(name, {}).update(values)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return path


@pytest.fixture(scope="session")
def toy_scene(tmp_path_factory) -> ToyScene:
    """The files of the toy scene (built once)."""
    return make_toy_scene(str(tmp_path_factory.mktemp("toy")))


@pytest.fixture(scope="session")
def toy_run(toy_scene) -> str:
    """Run folder of ``stitch-field`` and ``stitch-trace`` on the toy scene (run once)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    # pylint: disable=import-outside-toplevel
    from stitch.config import DEFAULT_CONFIG
    from stitch.field.run import main as field_main
    from stitch.tracing.run import main as trace_main

    tiny = write_config(os.path.join(toy_scene.root, "tiny.yaml"), toy_scene)
    run = os.path.join(toy_scene.root, "runs", "default")
    field_main(["--config", DEFAULT_CONFIG, "--config", tiny, "--run", run, "--quiet"])
    trace_main(["--run", run, "--quiet"])
    return run


@pytest.fixture
def mock_polyscope():
    """Polyscope with the headless backend; removes all structures afterwards."""
    ps = pytest.importorskip("polyscope")
    ps.init("openGL_mock")
    yield ps
    ps.remove_all_structures()
