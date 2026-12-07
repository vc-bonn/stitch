"""The Polyscope viewer with the headless backend."""

# pylint: disable=missing-function-docstring,redefined-outer-name

import numpy as np
import pytest
import torch

from stitch import viewer as viewer_module
from stitch.io import FieldFile
from stitch.viewer import StitchViewer, field_positions, show_run, strand_edges

pytestmark = pytest.mark.cuda


def test_strand_edges():
    assert strand_edges(2, 3).tolist() == [[0, 1], [1, 2], [3, 4], [4, 5]]


def test_disabled_viewer_does_nothing(mock_polyscope):
    v = StitchViewer(enabled=False)
    v.head(None)
    v.points("p", np.zeros((3, 3)))
    v.strands("s", np.zeros((1, 3, 3)))
    v.stage("x")
    v.optimization_hook({})
    v.run()
    assert not mock_polyscope.has_point_cloud("p")
    assert not mock_polyscope.has_curve_network("s")


def test_points_strands_and_box(mock_polyscope):
    v = StitchViewer(max_points=10, backend="openGL_mock")
    v.points("p", np.random.default_rng(0).normal(size=(25, 3)), direction=np.ones((25, 3)))
    assert mock_polyscope.get_point_cloud("p").n_points() == 9  # every third point
    strands = torch.rand(2, 4, 3)
    valid = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)
    v.strands("s", strands, valid, color_by_length=True)
    assert mock_polyscope.get_curve_network("s").n_edges() == 3
    v.box("cube", [0, 0, 0], [1, 2, 3])
    assert mock_polyscope.get_curve_network("cube").n_edges() == 12
    v.stage("done")
    assert v.status["stage"] == "done"
    v.run()


def test_field_positions():
    field = FieldFile(
        np.array([0, 7], dtype=np.int64),
        np.zeros((2, 6), np.float32),
        np.ones(2, bool),
        np.zeros(3, np.float32),
        np.ones(3, np.float32),
        2,
    )
    # Morton code 7 is corner (1, 1, 1); level 2: corner i at i / 2 - 1
    pos = field_positions(field).cpu()
    torch.testing.assert_close(pos, torch.tensor([[-1.0, -1.0, -1.0], [-0.5, -0.5, -0.5]]))


def test_show_run(toy_run, mock_polyscope):
    v = StitchViewer(backend="openGL_mock")
    show_run(toy_run, v, strand_stride=2)
    ps = mock_polyscope
    assert ps.has_surface_mesh("head") and ps.has_surface_mesh("scalp")
    assert ps.has_point_cloud("hair surfels") and ps.has_point_cloud("hair volume")
    assert ps.has_curve_network("scene cube")
    assert ps.has_point_cloud("field (surface corners)")
    assert ps.has_point_cloud("disambiguated directions")
    strands = np.load(f"{toy_run}/strands/strands.npy")
    assert ps.get_curve_network("strands").n_nodes() == len(strands[::2]) * strands.shape[1]


def test_stitch_view(toy_run, mock_polyscope, monkeypatch):
    def headless(*args, **kwargs):
        return StitchViewer(*args, backend="openGL_mock", **kwargs)

    monkeypatch.setattr(viewer_module, "StitchViewer", headless)
    viewer_module.main([toy_run, "--every", "3"])
    assert mock_polyscope.has_curve_network("strands")


def test_stitch_view_without_a_display(toy_run, monkeypatch):
    monkeypatch.setattr(viewer_module, "display_available", lambda: False)
    with pytest.raises(SystemExit):
        viewer_module.main([toy_run])
